//! Encoding audit of the audited FEAT_SME and FEAT_SME2 surface.
//!
//! The decoder implements every allocated FEAT_SME (SME1) instruction form plus the optional
//! FEAT_SME_I16I64 and FEAT_SME_F64F64 forms, and a spec-pinned FEAT_SME2/SME2p1/SME2p3
//! subset: ZT0 movement, `ZERO {ZT0}`, the debug-only scalar MOVT encodings, FEAT_SME_LUTv2's
//! vector MOVT, consecutive and strided `LUTI2`/`LUTI4`, the LUTv2 two-source 8-bit form,
//! the two-way integer outer products, the multi-vector MOVA/MOVAZ groups, the LUTI6 table
//! forms and the integer MOP4 quarter-tile outer products. This test generates one assembler
//! line for each legal form binutils 2.42 can encode, assembles the lot and asserts that rox's
//! decoder reproduces the fields the assembler encoded. The generator is deliberately
//! independent of the decoder's masks: it emits the architectural operand combinations, and
//! binutils supplies the encodings.
//!
//! The vector MOVT form and the SME2p1/SME2p3/MOP4 rows are hand-encoded because binutils 2.42
//! does not know those features; the MOVA multi-vector and strided LUTI words were
//! cross-checked with clang 18.1.3, and the LUTI6 table/MOP4 words come from the Arm ARM
//! 2025-12 tables. The by-element FDOT/BFDOT classes are assembled (binutils 2.42 knows the
//! encoding) while the FEAT_SME_F8F16/F8F32 FP8 indexed classes are hand-encoded. The
//! remaining optional words (FP16 and non-widening bf16 outer products, the FP/BF MOP4
//! classes) and the reserved indexed field combinations are asserted to stay
//! `Op::Unallocated`: that is the other half of the audit, the documented remainder.
//!
//! The test skips with a note when the cross assembler is missing, matching the other
//! differential tests in this crate.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_a64::{
    Op, Persona, Sme2ClampOp, Sme2CvtOp, Sme2DotOp, Sme2PermuteOp, Sme2RshrOp, Sme2VecOp,
    Sme2WidenMacOp, Sme2ZaForm, Sme2ZaMlaOp, Sme2ZaOp, SmeOuter4FpKind, SmeOuterFpKind, SveAddr,
    SveSize, decode,
};

const ARCH: &str = "armv9.2-a+sme2+sme-f64f64+sme-i16i64";

fn size_of(esz: u32) -> SveSize {
    match esz {
        0 => SveSize::B,
        1 => SveSize::H,
        2 => SveSize::S,
        _ => SveSize::D,
    }
}

fn suffix(size: SveSize) -> char {
    size.suffix()
}

fn ld_mnemonic(size: SveSize) -> &'static str {
    match size {
        SveSize::B => "ld1b",
        SveSize::H => "ld1h",
        SveSize::S => "ld1w",
        SveSize::D => "ld1d",
    }
}

fn st_mnemonic(size: SveSize) -> &'static str {
    match size {
        SveSize::B => "st1b",
        SveSize::H => "st1h",
        SveSize::S => "st1w",
        SveSize::D => "st1d",
    }
}

fn horizontal(vertical: bool) -> char {
    if vertical { 'v' } else { 'h' }
}

/// The positive matrix: every allocated SME1 form with the exact Op it must decode to.
fn positive() -> Vec<(String, Op)> {
    let mut entries = Vec::new();

    // MOVA (vector to tile, tile to vector), B/H/S/D and the quadword .Q form.
    for esz in 0..4u32 {
        let size = size_of(esz);
        let t = suffix(size);
        let tiles = 1u32 << esz;
        let offs = 1u32 << (4 - esz);
        for vertical in [false, true] {
            let hv = horizontal(vertical);
            for tile in 0..tiles {
                for off in 0..offs {
                    for ws in 12..16u8 {
                        entries.push((
                            format!("mova za{tile}{hv}.{t}[w{ws}, {off}], p0/m, z1.{t}"),
                            Op::SmeMova {
                                size,
                                tile: tile as u8,
                                off: off as u8,
                                ws,
                                vertical,
                                pg: 0,
                                zr: 1,
                                to_vec: false,
                            },
                        ));
                        entries.push((
                            format!("mova z2.{t}, p0/m, za{tile}{hv}.{t}[w{ws}, {off}]"),
                            Op::SmeMova {
                                size,
                                tile: tile as u8,
                                off: off as u8,
                                ws,
                                vertical,
                                pg: 0,
                                zr: 2,
                                to_vec: true,
                            },
                        ));
                        let shift = if esz == 0 {
                            String::new()
                        } else {
                            format!(", lsl #{esz}")
                        };
                        let load = format!(
                            "{}{{za{tile}{hv}.{t}[w{ws}, {off}]}}, p0/z, [x0, x1{}]",
                            ld_mnemonic(size),
                            shift
                        );
                        let store = format!(
                            "{}{{za{tile}{hv}.{t}[w{ws}, {off}]}}, p0, [x0, x1{}]",
                            st_mnemonic(size),
                            shift
                        );
                        for (text, store) in [(load, false), (store, true)] {
                            entries.push((
                                text,
                                Op::SmeLdSt1 {
                                    size,
                                    tile: tile as u8,
                                    off: off as u8,
                                    ws,
                                    vertical,
                                    pg: 0,
                                    rn: 0,
                                    rm: 1,
                                    store,
                                },
                            ));
                        }
                    }
                }
            }
        }
    }
    for vertical in [false, true] {
        let hv = horizontal(vertical);
        for tile in 0..16u8 {
            for ws in 12..16u8 {
                entries.push((
                    format!("mova za{tile}{hv}.q[w{ws}, 0], p0/m, z1.q"),
                    Op::SmeMovaQ {
                        tile,
                        ws,
                        vertical,
                        pg: 0,
                        zr: 1,
                        to_vec: false,
                    },
                ));
                entries.push((
                    format!("mova z2.q, p0/m, za{tile}{hv}.q[w{ws}, 0]"),
                    Op::SmeMovaQ {
                        tile,
                        ws,
                        vertical,
                        pg: 0,
                        zr: 2,
                        to_vec: true,
                    },
                ));
                entries.push((
                    format!("ld1q {{za{tile}{hv}.q[w{ws}, 0]}}, p0/z, [x0, x1, lsl #4]"),
                    Op::SmeLdStQ {
                        tile,
                        ws,
                        vertical,
                        pg: 0,
                        rn: 0,
                        rm: 1,
                        store: false,
                    },
                ));
                entries.push((
                    format!("st1q {{za{tile}{hv}.q[w{ws}, 0]}}, p0, [x0, x1, lsl #4]"),
                    Op::SmeLdStQ {
                        tile,
                        ws,
                        vertical,
                        pg: 0,
                        rn: 0,
                        rm: 1,
                        store: true,
                    },
                ));
            }
        }
    }

    // LDR/STR ZA: every Wv and immediate.
    for rv in 12..16u8 {
        for imm in 0..16u8 {
            let address = if imm == 0 {
                "[x0]".to_string()
            } else {
                format!("[x0, #{imm}, mul vl]")
            };
            entries.push((
                format!("ldr za[w{rv}, {imm}], {address}"),
                Op::SmeZaMem {
                    store: false,
                    rv,
                    rn: 0,
                    imm,
                },
            ));
            entries.push((
                format!("str za[w{rv}, {imm}], {address}"),
                Op::SmeZaMem {
                    store: true,
                    rv,
                    rn: 0,
                    imm,
                },
            ));
        }
    }

    // ZERO and SMSTART/SMSTOP.
    entries.push(("zero {za}".to_string(), Op::SmeZero { mask: 0xff }));
    for start in [true, false] {
        let name = if start { "smstart" } else { "smstop" };
        for (suffix, sm, za) in [("", true, true), (" sm", true, false), (" za", false, true)] {
            entries.push((format!("{name}{suffix}"), Op::SmeSvcr { sm, za, start }));
        }
    }

    // ADDHA/ADDVA in both widths and every ZA tile.
    for va in [false, true] {
        let name = if va { "addva" } else { "addha" };
        for zad in 0..4u8 {
            entries.push((
                format!("{name} za{zad}.s, p1/m, p2/m, z4.s"),
                Op::SmeAddVec {
                    va,
                    size: SveSize::S,
                    zad,
                    zn: 4,
                    pn: 1,
                    pm: 2,
                },
            ));
        }
        for zad in 0..8u8 {
            entries.push((
                format!("{name} za{zad}.d, p1/m, p2/m, z4.d"),
                Op::SmeAddVec {
                    va,
                    size: SveSize::D,
                    zad,
                    zn: 4,
                    pn: 1,
                    pm: 2,
                },
            ));
        }
    }

    // Integer outer products: every signedness mix, both widths, every tile.
    for (name, unsigned_n, unsigned_m, sub) in [
        ("smopa", false, false, false),
        ("smops", false, false, true),
        ("umopa", true, true, false),
        ("umops", true, true, true),
        ("sumopa", false, true, false),
        ("sumops", false, true, true),
        ("usmopa", true, false, false),
        ("usmops", true, false, true),
    ] {
        for zad in 0..4u8 {
            entries.push((
                format!("{name} za{zad}.s, p1/m, p2/m, z4.b, z5.b"),
                Op::SmeOuterInt {
                    size: SveSize::B,
                    zad,
                    zn: 4,
                    zm: 5,
                    pn: 1,
                    pm: 2,
                    unsigned_n,
                    unsigned_m,
                    sub,
                },
            ));
        }
        for zad in 0..8u8 {
            entries.push((
                format!("{name} za{zad}.d, p1/m, p2/m, z4.h, z5.h"),
                Op::SmeOuterInt {
                    size: SveSize::H,
                    zad,
                    zn: 4,
                    zm: 5,
                    pn: 1,
                    pm: 2,
                    unsigned_n,
                    unsigned_m,
                    sub,
                },
            ));
        }
    }

    // bf16 widening and floating-point outer products.
    for sub in [false, true] {
        let name = if sub { "bfmops" } else { "bfmopa" };
        for zad in 0..4u8 {
            entries.push((
                format!("{name} za{zad}.s, p1/m, p2/m, z4.h, z5.h"),
                Op::SmeOuterBf {
                    zad,
                    zn: 4,
                    zm: 5,
                    pn: 1,
                    pm: 2,
                    sub,
                },
            ));
        }
        let name = if sub { "fmops" } else { "fmopa" };
        for zad in 0..4u8 {
            entries.push((
                format!("{name} za{zad}.s, p1/m, p2/m, z4.s, z5.s"),
                Op::SmeOuterFp {
                    size: SveSize::S,
                    zad,
                    zn: 4,
                    zm: 5,
                    pn: 1,
                    pm: 2,
                    sub,
                },
            ));
        }
        for zad in 0..8u8 {
            entries.push((
                format!("{name} za{zad}.d, p1/m, p2/m, z4.d, z5.d"),
                Op::SmeOuterFp {
                    size: SveSize::D,
                    zad,
                    zn: 4,
                    zm: 5,
                    pn: 1,
                    pm: 2,
                    sub,
                },
            ));
        }
    }

    // ------------------------------------------------------------------
    // FEAT_SME2: ZT0 movement, table lookup and two-way outer products.
    // ------------------------------------------------------------------

    // LDR/STR ZT0: the base register is encoded in bits 9:5, including SP.
    for rn in [0u8, 1, 30, 31] {
        let base = if rn == 31 {
            "sp".to_string()
        } else {
            format!("x{rn}")
        };
        entries.push((
            format!("ldr zt0, [{base}]"),
            Op::SmeZt0Mem { store: false, rn },
        ));
        entries.push((
            format!("str zt0, [{base}]"),
            Op::SmeZt0Mem { store: true, rn },
        ));
    }
    entries.push(("zero {zt0}".to_string(), Op::SmeZt0Zero));

    // The scalar MOVT forms are debug-only in the architecture but binutils still assembles
    // them; every off3 value and a few register numbers are covered.
    for off in 0..8u8 {
        for rt in [0u8, 1, 30] {
            entries.push((
                format!("movt zt0[{}], x{rt}", u16::from(off) * 8),
                Op::SmeZt0MovtScalar {
                    off,
                    rt,
                    to_gpr: false,
                },
            ));
            entries.push((
                format!("movt x{rt}, zt0[{}]", u16::from(off) * 8),
                Op::SmeZt0MovtScalar {
                    off,
                    rt,
                    to_gpr: true,
                },
            ));
        }
    }

    // LUTI2/LUTI4 consecutive destination groups, every element size and every index bit
    // width, with one representative source and a rotating destination base.
    for size in [SveSize::B, SveSize::H, SveSize::S] {
        let t = suffix(size);
        for imm in 0..16u8 {
            entries.push((
                format!("luti2 z5.{t}, zt0, z7[{imm}]"),
                Op::SmeLuti {
                    lut4: false,
                    size,
                    nreg: 1,
                    dstride: 1,
                    two_source: false,
                    imm,
                    zd: 5,
                    zn: 7,
                },
            ));
        }
        for imm in 0..8u8 {
            for zd in [0u8, 4, 8] {
                entries.push((
                    format!("luti2 {{z{zd}.{t}-z{}.{t}}}, zt0, z7[{imm}]", zd + 1),
                    Op::SmeLuti {
                        lut4: false,
                        size,
                        nreg: 2,
                        dstride: 1,
                        two_source: false,
                        imm,
                        zd,
                        zn: 7,
                    },
                ));
            }
        }
        for imm in 0..4u8 {
            for zd in [0u8, 8, 28] {
                entries.push((
                    format!("luti2 {{z{zd}.{t}-z{}.{t}}}, zt0, z7[{imm}]", zd + 3),
                    Op::SmeLuti {
                        lut4: false,
                        size,
                        nreg: 4,
                        dstride: 1,
                        two_source: false,
                        imm,
                        zd,
                        zn: 7,
                    },
                ));
            }
        }
        for imm in 0..8u8 {
            entries.push((
                format!("luti4 z5.{t}, zt0, z7[{imm}]"),
                Op::SmeLuti {
                    lut4: true,
                    size,
                    nreg: 1,
                    dstride: 1,
                    two_source: false,
                    imm,
                    zd: 5,
                    zn: 7,
                },
            ));
        }
        for imm in 0..4u8 {
            for zd in [0u8, 4, 8] {
                entries.push((
                    format!("luti4 {{z{zd}.{t}-z{}.{t}}}, zt0, z7[{imm}]", zd + 1),
                    Op::SmeLuti {
                        lut4: true,
                        size,
                        nreg: 2,
                        dstride: 1,
                        two_source: false,
                        imm,
                        zd,
                        zn: 7,
                    },
                ));
            }
        }
    }
    for size in [SveSize::H, SveSize::S] {
        let t = suffix(size);
        for imm in 0..2u8 {
            for zd in [0u8, 4, 28] {
                entries.push((
                    format!("luti4 {{z{zd}.{t}-z{}.{t}}}, zt0, z7[{imm}]", zd + 3),
                    Op::SmeLuti {
                        lut4: true,
                        size,
                        nreg: 4,
                        dstride: 1,
                        two_source: false,
                        imm,
                        zd,
                        zn: 7,
                    },
                ));
            }
        }
    }

    // SME2 multi-vector predicate-as-counter memory groups: contiguous and strided,
    // LD1/LDNT1/ST1/STNT1, two and four registers, scalar and immediate addressing.
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let t = suffix(size);
        let m = match size {
            SveSize::B => 'b',
            SveSize::H => 'h',
            SveSize::S => 'w',
            SveSize::D => 'd',
        };
        let shift = size.log2_bytes();
        let lsl = if shift == 0 {
            String::new()
        } else {
            format!(", lsl #{shift}")
        };
        for nregs in [2u8, 4] {
            for strided in [false, true] {
                for nontemporal in [false, true] {
                    for store in [false, true] {
                        let prefix = match (store, nontemporal) {
                            (false, false) => "ld1",
                            (true, false) => "st1",
                            (false, true) => "ldnt1",
                            (true, true) => "stnt1",
                        };
                        let (zt, regs) = if strided {
                            if nregs == 4 {
                                (16u8, format!("{{z16.{t}, z20.{t}, z24.{t}, z28.{t}}}"))
                            } else {
                                (16u8, format!("{{z16.{t}, z24.{t}}}"))
                            }
                        } else if nregs == 4 {
                            (8u8, format!("{{z8.{t}-z11.{t}}}"))
                        } else {
                            (4u8, format!("{{z4.{t}-z5.{t}}}"))
                        };
                        for pn in [8u8, 15] {
                            for (text, expected) in [
                                ("[x0]".to_string(), SveAddr::MulVl(0)),
                                (format!("[x0, #{nregs}, mul vl]"), SveAddr::MulVl(1)),
                                (format!("[x0, x1{lsl}]"), SveAddr::Scalar { rm: 1 }),
                            ] {
                                let predicate = if store {
                                    format!("pn{pn}")
                                } else {
                                    format!("pn{pn}/z")
                                };
                                entries.push((
                                    format!("{prefix}{m} {regs}, {predicate}, {text}"),
                                    Op::SveLdStConsecutive {
                                        zt,
                                        pn,
                                        rn: 0,
                                        msize: size,
                                        nregs,
                                        stride: if strided {
                                            if nregs == 4 { 4 } else { 8 }
                                        } else {
                                            1
                                        },
                                        nontemporal,
                                        addr: expected,
                                        store,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // SME2 multi-vector dot products: the 4-way .B to .S, 2-way .H to .S and 4-way .H to .D
    // integer classes in the single- and multiple-vectors shapes, the mixed-sign 4-way
    // single-vector forms, and the FP16/BFloat16 2-way forms.
    for (name, op) in [("sdot", Sme2DotOp::S), ("udot", Sme2DotOp::U)] {
        for (dest, src, ts, td) in [
            (SveSize::S, SveSize::B, "b", "s"),
            (SveSize::S, SveSize::H, "h", "s"),
            (SveSize::D, SveSize::H, "h", "d"),
        ] {
            for (multi, nreg) in [(false, 2u8), (false, 4), (true, 2), (true, 4)] {
                let (text, zn, zm) = if multi && nreg == 2 {
                    (
                        format!(
                            "{name} za.{td}[w8, 0, vgx2], {{z0.{ts}, z1.{ts}}}, {{z2.{ts}, z3.{ts}}}"
                        ),
                        0,
                        2,
                    )
                } else if multi {
                    (
                        format!(
                            "{name} za.{td}[w8, 0, vgx4], {{z0.{ts} - z3.{ts}}}, {{z4.{ts} - z7.{ts}}}"
                        ),
                        0,
                        4,
                    )
                } else if nreg == 2 {
                    (
                        format!("{name} za.{td}[w8, 0, vgx2], {{z0.{ts}, z1.{ts}}}, z2.{ts}"),
                        0,
                        2,
                    )
                } else {
                    (
                        format!("{name} za.{td}[w8, 0, vgx4], {{z0.{ts} - z3.{ts}}}, z2.{ts}"),
                        0,
                        2,
                    )
                };
                entries.push((
                    text,
                    Op::Sme2Dot {
                        op,
                        dest,
                        src,
                        nreg,
                        multi,
                        rv: 8,
                        off: 0,
                        zn,
                        zm,
                    },
                ));
            }
        }
    }
    for (name, op) in [("sudot", Sme2DotOp::SU), ("usdot", Sme2DotOp::US)] {
        for nreg in [2u8, 4] {
            let text = if nreg == 2 {
                format!("{name} za.s[w8, 0, vgx2], {{z0.b, z1.b}}, z2.b")
            } else {
                format!("{name} za.s[w8, 0, vgx4], {{z0.b - z3.b}}, z2.b")
            };
            entries.push((
                text,
                Op::Sme2Dot {
                    op,
                    dest: SveSize::S,
                    src: SveSize::B,
                    nreg,
                    multi: false,
                    rv: 8,
                    off: 0,
                    zn: 0,
                    zm: 2,
                },
            ));
        }
    }
    for (name, op) in [("fdot", Sme2DotOp::F), ("bfdot", Sme2DotOp::Bf)] {
        for (multi, nreg) in [(false, 2u8), (false, 4), (true, 2), (true, 4)] {
            let (text, zm) = if multi && nreg == 2 {
                (
                    format!("{name} za.s[w8, 0, vgx2], {{z0.h, z1.h}}, {{z2.h, z3.h}}"),
                    2,
                )
            } else if multi {
                (
                    format!("{name} za.s[w8, 0, vgx4], {{z0.h - z3.h}}, {{z4.h - z7.h}}"),
                    4,
                )
            } else if nreg == 2 {
                (format!("{name} za.s[w8, 0, vgx2], {{z0.h, z1.h}}, z2.h"), 2)
            } else {
                (
                    format!("{name} za.s[w8, 0, vgx4], {{z0.h - z3.h}}, z2.h"),
                    2,
                )
            };
            entries.push((
                text,
                Op::Sme2Dot {
                    op,
                    dest: SveSize::S,
                    src: SveSize::H,
                    nreg,
                    multi,
                    rv: 8,
                    off: 0,
                    zn: 0,
                    zm,
                },
            ));
        }
    }

    // SME2 by-element (indexed) FDOT/BFDOT: binutils 2.42 assembles every 2-way FP16 and
    // BFloat16 indexed form, so the assembler supplies the encoding. The FEAT_SME_F8F16/
    // F8F32 FP8 classes are hand-encoded below because binutils does not know the feature.
    for (name, op) in [("fdot", Sme2DotOp::F), ("bfdot", Sme2DotOp::Bf)] {
        for nreg in [2u8, 4] {
            for index in 0..4u8 {
                let (text, zn, zm, rv, off) = if nreg == 2 {
                    (
                        format!("{name} za.s[w9, 3, vgx2], {{z2.h, z3.h}}, z6.h[{index}]"),
                        2,
                        6,
                        9,
                        3,
                    )
                } else {
                    (
                        format!("{name} za.s[w11, 7, vgx4], {{z28.h - z31.h}}, z14.h[{index}]"),
                        28,
                        14,
                        11,
                        7,
                    )
                };
                entries.push((
                    text,
                    Op::Sme2DotIndexed {
                        op,
                        dest: SveSize::S,
                        src: SveSize::H,
                        nreg,
                        vertical: false,
                        rv,
                        off,
                        zn,
                        zm,
                        index,
                    },
                ));
            }
        }
    }

    // SME2 by-element (indexed) integer dot products: the horizontal SDOT/UDOT/SUDOT/
    // USDOT classes and the vertical SVDOT/UVDOT/SUVDOT/USVDOT families. binutils 2.42
    // assembles every form, so the assembler supplies the encoding while the expected Op
    // is built from the same loop variables.
    for (name, op) in [
        ("sdot", Sme2DotOp::S),
        ("udot", Sme2DotOp::U),
        ("sudot", Sme2DotOp::SU),
        ("usdot", Sme2DotOp::US),
    ] {
        for nreg in [2u8, 4] {
            for index in 0..4u8 {
                let (text, zn, zm, rv, off) = if nreg == 2 {
                    (
                        format!("{name} za.s[w8, 0, vgx2], {{z0.b, z1.b}}, z2.b[{index}]"),
                        0,
                        2,
                        8,
                        0,
                    )
                } else {
                    (
                        format!("{name} za.s[w11, 7, vgx4], {{z28.b - z31.b}}, z15.b[{index}]"),
                        28,
                        15,
                        11,
                        7,
                    )
                };
                entries.push((
                    text,
                    Op::Sme2DotIndexed {
                        op,
                        dest: SveSize::S,
                        src: SveSize::B,
                        nreg,
                        vertical: false,
                        rv,
                        off,
                        zn,
                        zm,
                        index,
                    },
                ));
            }
        }
    }
    for (name, op) in [("sdot", Sme2DotOp::S), ("udot", Sme2DotOp::U)] {
        for nreg in [2u8, 4] {
            for index in 0..4u8 {
                let (text, zn, zm, rv, off) = if nreg == 2 {
                    (
                        format!("{name} za.s[w9, 3, vgx2], {{z2.h, z3.h}}, z6.h[{index}]"),
                        2,
                        6,
                        9,
                        3,
                    )
                } else {
                    (
                        format!("{name} za.s[w10, 5, vgx4], {{z4.h - z7.h}}, z10.h[{index}]"),
                        4,
                        10,
                        10,
                        5,
                    )
                };
                entries.push((
                    text,
                    Op::Sme2DotIndexed {
                        op,
                        dest: SveSize::S,
                        src: SveSize::H,
                        nreg,
                        vertical: false,
                        rv,
                        off,
                        zn,
                        zm,
                        index,
                    },
                ));
            }
        }
    }
    for (name, op) in [("sdot", Sme2DotOp::S), ("udot", Sme2DotOp::U)] {
        for nreg in [2u8, 4] {
            for index in 0..2u8 {
                let (text, zn, zm, rv, off) = if nreg == 2 {
                    (
                        format!("{name} za.d[w8, 1, vgx2], {{z0.h, z1.h}}, z6.h[{index}]"),
                        0,
                        6,
                        8,
                        1,
                    )
                } else {
                    (
                        format!("{name} za.d[w9, 6, vgx4], {{z4.h - z7.h}}, z10.h[{index}]"),
                        4,
                        10,
                        9,
                        6,
                    )
                };
                entries.push((
                    text,
                    Op::Sme2DotIndexed {
                        op,
                        dest: SveSize::D,
                        src: SveSize::H,
                        nreg,
                        vertical: false,
                        rv,
                        off,
                        zn,
                        zm,
                        index,
                    },
                ));
            }
        }
    }
    for (name, op) in [
        ("svdot", Sme2DotOp::S),
        ("uvdot", Sme2DotOp::U),
        ("suvdot", Sme2DotOp::SU),
        ("usvdot", Sme2DotOp::US),
    ] {
        for index in 0..4u8 {
            entries.push((
                format!("{name} za.s[w8, 2, vgx4], {{z4.b - z7.b}}, z6.b[{index}]"),
                Op::Sme2DotIndexed {
                    op,
                    dest: SveSize::S,
                    src: SveSize::B,
                    nreg: 4,
                    vertical: true,
                    rv: 8,
                    off: 2,
                    zn: 4,
                    zm: 6,
                    index,
                },
            ));
        }
    }
    for (name, op) in [("svdot", Sme2DotOp::S), ("uvdot", Sme2DotOp::U)] {
        for index in 0..4u8 {
            entries.push((
                format!("{name} za.s[w10, 4, vgx2], {{z2.h, z3.h}}, z12.h[{index}]"),
                Op::Sme2DotIndexed {
                    op,
                    dest: SveSize::S,
                    src: SveSize::H,
                    nreg: 2,
                    vertical: true,
                    rv: 10,
                    off: 4,
                    zn: 2,
                    zm: 12,
                    index,
                },
            ));
        }
    }
    for (name, op) in [("svdot", Sme2DotOp::S), ("uvdot", Sme2DotOp::U)] {
        for index in 0..2u8 {
            entries.push((
                format!("{name} za.d[w11, 7, vgx4], {{z28.h - z31.h}}, z14.h[{index}]"),
                Op::Sme2DotIndexed {
                    op,
                    dest: SveSize::D,
                    src: SveSize::H,
                    nreg: 4,
                    vertical: true,
                    rv: 11,
                    off: 7,
                    zn: 28,
                    zm: 14,
                    index,
                },
            ));
        }
    }
    // SME2 widening multiply-accumulate long forms: the single-vector, "multiple and single
    // vector" and "multiple vectors" shapes for the integer and FP/BFloat16 classes. Every
    // row exercises a non-zero vector-select register, offset and register fields.
    for (name, op) in [
        ("smlal", Sme2WidenMacOp::Smlal),
        ("smlsl", Sme2WidenMacOp::Smlsl),
        ("umlal", Sme2WidenMacOp::Umlal),
        ("umlsl", Sme2WidenMacOp::Umlsl),
        ("fmlal", Sme2WidenMacOp::Fmlal),
        ("fmlsl", Sme2WidenMacOp::Fmlsl),
        ("bfmlal", Sme2WidenMacOp::Bfmlal),
        ("bfmlsl", Sme2WidenMacOp::Bfmlsl),
    ] {
        for (text, nreg, multi, rv, off, zn, zm) in [
            (
                format!("{name} za.s[w9, 2:3], z4.h, z7.h"),
                1u8,
                false,
                9,
                2,
                4,
                7,
            ),
            (
                format!("{name} za.s[w10, 4:5, vgx2], {{z6.h, z7.h}}, z3.h"),
                2,
                false,
                10,
                4,
                6,
                3,
            ),
            (
                format!("{name} za.s[w11, 6:7, vgx4], {{z8.h - z11.h}}, z3.h"),
                4,
                false,
                11,
                6,
                8,
                3,
            ),
            (
                format!("{name} za.s[w8, 0:1, vgx2], {{z6.h, z7.h}}, {{z10.h, z11.h}}"),
                2,
                true,
                8,
                0,
                6,
                10,
            ),
            (
                format!("{name} za.s[w9, 2:3, vgx4], {{z8.h - z11.h}}, {{z12.h - z15.h}}"),
                4,
                true,
                9,
                2,
                8,
                12,
            ),
        ] {
            entries.push((
                text,
                Op::Sme2WidenMac {
                    op,
                    dest: SveSize::S,
                    src: SveSize::H,
                    nreg,
                    multi,
                    indexed: false,
                    index: 0,
                    rv,
                    off,
                    zn,
                    zm,
                },
            ));
        }
    }
    // SME2 long-long widening forms: the 8-bit-to-32-bit and 16-bit-to-64-bit classes in
    // the single-, multiple-and-single- and multiple-vectors shapes.
    for (name, op) in [
        ("smlall", Sme2WidenMacOp::Smlall),
        ("smlsll", Sme2WidenMacOp::Smlsll),
        ("umlall", Sme2WidenMacOp::Umlall),
        ("umlsll", Sme2WidenMacOp::Umlsll),
    ] {
        for (text, dest, src, nreg, multi, rv, off, zn, zm) in [
            (
                format!("{name} za.s[w9, 4:7], z4.b, z7.b"),
                SveSize::S,
                SveSize::B,
                1u8,
                false,
                9,
                4,
                4,
                7,
            ),
            (
                format!("{name} za.d[w10, 8:11], z6.h, z3.h"),
                SveSize::D,
                SveSize::H,
                1,
                false,
                10,
                8,
                6,
                3,
            ),
            (
                format!("{name} za.s[w11, 4:7, vgx2], {{z6.b, z7.b}}, z3.b"),
                SveSize::S,
                SveSize::B,
                2,
                false,
                11,
                4,
                6,
                3,
            ),
            (
                format!("{name} za.d[w8, 0:3, vgx4], {{z8.h - z11.h}}, z3.h"),
                SveSize::D,
                SveSize::H,
                4,
                false,
                8,
                0,
                8,
                3,
            ),
            (
                format!("{name} za.s[w9, 4:7, vgx2], {{z6.b, z7.b}}, {{z10.b, z11.b}}"),
                SveSize::S,
                SveSize::B,
                2,
                true,
                9,
                4,
                6,
                10,
            ),
            (
                format!("{name} za.d[w10, 4:7, vgx4], {{z8.h - z11.h}}, {{z12.h - z15.h}}"),
                SveSize::D,
                SveSize::H,
                4,
                true,
                10,
                4,
                8,
                12,
            ),
        ] {
            entries.push((
                text,
                Op::Sme2WidenMac {
                    op,
                    dest,
                    src,
                    nreg,
                    multi,
                    indexed: false,
                    index: 0,
                    rv,
                    off,
                    zn,
                    zm,
                },
            ));
        }
    }
    // SME2 by-element (indexed) long-long forms: both element-size classes in the
    // single-vector, VGx2 and VGx4 shapes.
    for (name, op) in [
        ("smlall", Sme2WidenMacOp::Smlall),
        ("smlsll", Sme2WidenMacOp::Smlsll),
        ("umlall", Sme2WidenMacOp::Umlall),
        ("umlsll", Sme2WidenMacOp::Umlsll),
    ] {
        for (text, dest, src, nreg, rv, off, zn, zm, index) in [
            (
                format!("{name} za.s[w9, 4:7], z4.b, z7.b[7]"),
                SveSize::S,
                SveSize::B,
                1u8,
                9,
                4,
                4,
                7,
                7,
            ),
            (
                format!("{name} za.s[w10, 0:3, vgx2], {{z6.b, z7.b}}, z3.b[15]"),
                SveSize::S,
                SveSize::B,
                2,
                10,
                0,
                6,
                3,
                15,
            ),
            (
                format!("{name} za.s[w11, 4:7, vgx4], {{z8.b - z11.b}}, z3.b[9]"),
                SveSize::S,
                SveSize::B,
                4,
                11,
                4,
                8,
                3,
                9,
            ),
            (
                format!("{name} za.d[w9, 0:3], z4.h, z7.h[7]"),
                SveSize::D,
                SveSize::H,
                1,
                9,
                0,
                4,
                7,
                7,
            ),
            (
                format!("{name} za.d[w10, 4:7, vgx2], {{z6.h, z7.h}}, z3.h[5]"),
                SveSize::D,
                SveSize::H,
                2,
                10,
                4,
                6,
                3,
                5,
            ),
            (
                format!("{name} za.d[w11, 0:3, vgx4], {{z8.h - z11.h}}, z3.h[3]"),
                SveSize::D,
                SveSize::H,
                4,
                11,
                0,
                8,
                3,
                3,
            ),
        ] {
            entries.push((
                text,
                Op::Sme2WidenMac {
                    op,
                    dest,
                    src,
                    nreg,
                    multi: false,
                    indexed: true,
                    index,
                    rv,
                    off,
                    zn,
                    zm,
                },
            ));
        }
    }
    // SME2 by-element (indexed) widening long forms: single-vector, VGx2 and VGx4 with a
    // non-zero index, Wv, offset and register fields.
    for (name, op) in [
        ("smlal", Sme2WidenMacOp::Smlal),
        ("smlsl", Sme2WidenMacOp::Smlsl),
        ("umlal", Sme2WidenMacOp::Umlal),
        ("umlsl", Sme2WidenMacOp::Umlsl),
        ("fmlal", Sme2WidenMacOp::Fmlal),
        ("fmlsl", Sme2WidenMacOp::Fmlsl),
        ("bfmlal", Sme2WidenMacOp::Bfmlal),
        ("bfmlsl", Sme2WidenMacOp::Bfmlsl),
    ] {
        for (text, nreg, rv, off, zn, zm, index) in [
            (
                format!("{name} za.s[w9, 2:3], z4.h, z7.h[5]"),
                1u8,
                9,
                2,
                4,
                7,
                5,
            ),
            (
                format!("{name} za.s[w10, 4:5, vgx2], {{z6.h, z7.h}}, z3.h[5]"),
                2,
                10,
                4,
                6,
                3,
                5,
            ),
            (
                format!("{name} za.s[w11, 6:7, vgx4], {{z8.h - z11.h}}, z3.h[5]"),
                4,
                11,
                6,
                8,
                3,
                5,
            ),
        ] {
            entries.push((
                text,
                Op::Sme2WidenMac {
                    op,
                    dest: SveSize::S,
                    src: SveSize::H,
                    nreg,
                    multi: false,
                    indexed: true,
                    index,
                    rv,
                    off,
                    zn,
                    zm,
                },
            ));
        }
    }
    // SME2 two-way integer outer products: signed and unsigned, accumulate and subtract,
    // every 32-bit ZA tile.
    for (name, unsigned, sub) in [
        ("smopa", false, false),
        ("smops", false, true),
        ("umopa", true, false),
        ("umops", true, true),
    ] {
        for zad in 0..4u8 {
            entries.push((
                format!("{name} za{zad}.s, p1/m, p2/m, z4.h, z5.h"),
                Op::SmeOuterInt2 {
                    zad,
                    zn: 4,
                    zm: 5,
                    pn: 1,
                    pm: 2,
                    unsigned,
                    sub,
                },
            ));
        }
    }

    entries
}

/// Spec-pinned FEAT_SME2 widening multiply-accumulate long rows.
///
/// The words are the ones binutils 2.42 and clang 18.1.3 both produce from the Arm ARM
/// 2025-12 encoding diagrams; each row pins the decoded fields and the architectural
/// disassembly spelling. The rows cover the single-, multiple-and-single- and
/// multiple-vectors shapes with non-zero Wv/offset/register fields for the integer and
/// FP/BFloat16 classes.
#[test]
fn sme2_widening_multiply_accumulate_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc167_2c81,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 7,
            },
            "smlal za.s[w9, 2:3], z4.h, z7.h",
        ),
        (
            0xc163_48c2,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 10,
                off: 4,
                zn: 6,
                zm: 3,
            },
            "smlal za.s[w10, 4:5, vgx2], {z6.h, z7.h}, z3.h",
        ),
        (
            0xc173_6903,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 11,
                off: 6,
                zn: 8,
                zm: 3,
            },
            "smlal za.s[w11, 6:7, vgx4], {z8.h - z11.h}, z3.h",
        ),
        (
            0xc1ea_08c0,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: true,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 6,
                zm: 10,
            },
            "smlal za.s[w8, 0:1, vgx2], {z6.h, z7.h}, {z10.h, z11.h}",
        ),
        (
            0xc1ed_2901,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: true,
                indexed: false,
                index: 0,
                rv: 9,
                off: 2,
                zn: 8,
                zm: 12,
            },
            "smlal za.s[w9, 2:3, vgx4], {z8.h - z11.h}, {z12.h - z15.h}",
        ),
        (
            0xc127_2c91,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Bfmlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 7,
            },
            "bfmlal za.s[w9, 2:3], z4.h, z7.h",
        ),
        (
            0xc133_691b,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Bfmlsl,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 11,
                off: 6,
                zn: 8,
                zm: 3,
            },
            "bfmlsl za.s[w11, 6:7, vgx4], {z8.h - z11.h}, z3.h",
        ),
        (
            0xc1ad_2909,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlsl,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: true,
                indexed: false,
                index: 0,
                rv: 9,
                off: 2,
                zn: 8,
                zm: 12,
            },
            "fmlsl za.s[w9, 2:3, vgx4], {z8.h - z11.h}, {z12.h - z15.h}",
        ),
        (
            0xc1c7_b481,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 1,
                multi: false,
                indexed: true,
                index: 5,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 7,
            },
            "smlal za.s[w9, 2:3], z4.h, z7.h[5]",
        ),
        (
            0xc1d3_58c6,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 5,
                rv: 10,
                off: 4,
                zn: 6,
                zm: 3,
            },
            "smlal za.s[w10, 4:5, vgx2], {z6.h, z7.h}, z3.h[5]",
        ),
        (
            0xc1d3_f907,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 5,
                rv: 11,
                off: 6,
                zn: 8,
                zm: 3,
            },
            "smlal za.s[w11, 6:7, vgx4], {z8.h - z11.h}, z3.h[5]",
        ),
        (
            0xc187_b481,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 1,
                multi: false,
                indexed: true,
                index: 5,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 7,
            },
            "fmlal za.s[w9, 2:3], z4.h, z7.h[5]",
        ),
        (
            0xc193_f91f,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Bfmlsl,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 5,
                rv: 11,
                off: 6,
                zn: 8,
                zm: 3,
            },
            "bfmlsl za.s[w11, 6:7, vgx4], {z8.h - z11.h}, z3.h[5]",
        ),
        (
            0xc121_0400,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            },
            "smlall za.s[w8, 0:3], z0.b, z1.b",
        ),
        (
            0xc121_0408,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlsll,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            },
            "smlsll za.s[w8, 0:3], z0.b, z1.b",
        ),
        (
            0xc121_0410,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Umlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            },
            "umlall za.s[w8, 0:3], z0.b, z1.b",
        ),
        (
            0xc161_0400,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 1,
            },
            "smlall za.d[w8, 0:3], z0.h, z1.h",
        ),
        (
            0xc123_40c1,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 10,
                off: 4,
                zn: 6,
                zm: 3,
            },
            "smlall za.s[w10, 4:7, vgx2], {z6.b, z7.b}, z3.b",
        ),
        (
            0xc173_6100,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 11,
                off: 0,
                zn: 8,
                zm: 3,
            },
            "smlall za.d[w11, 0:3, vgx4], {z8.h - z11.h}, z3.h",
        ),
        (
            0xc1aa_20d1,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Umlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                indexed: false,
                index: 0,
                rv: 9,
                off: 4,
                zn: 6,
                zm: 10,
            },
            "umlall za.s[w9, 4:7, vgx2], {z6.b, z7.b}, {z10.b, z11.b}",
        ),
        (
            0xc1ed_4101,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                multi: true,
                indexed: false,
                index: 0,
                rv: 10,
                off: 4,
                zn: 8,
                zm: 12,
            },
            "smlall za.d[w10, 4:7, vgx4], {z8.h - z11.h}, {z12.h - z15.h}",
        ),
        (
            0xc107_3c81,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: true,
                index: 7,
                rv: 9,
                off: 4,
                zn: 4,
                zm: 7,
            },
            "smlall za.s[w9, 4:7], z4.b, z7.b[7]",
        ),
        (
            0xc113_4cc6,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 15,
                rv: 10,
                off: 0,
                zn: 6,
                zm: 3,
            },
            "smlall za.s[w10, 0:3, vgx2], {z6.b, z7.b}, z3.b[15]",
        ),
        (
            0xc113_e903,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 9,
                rv: 11,
                off: 4,
                zn: 8,
                zm: 3,
            },
            "smlall za.s[w11, 4:7, vgx4], {z8.b - z11.b}, z3.b[9]",
        ),
        (
            0xc187_ac80,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 1,
                multi: false,
                indexed: true,
                index: 7,
                rv: 9,
                off: 0,
                zn: 4,
                zm: 7,
            },
            "smlall za.d[w9, 0:3], z4.h, z7.h[7]",
        ),
        (
            0xc193_44c3,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 5,
                rv: 10,
                off: 4,
                zn: 6,
                zm: 3,
            },
            "smlall za.d[w10, 4:7, vgx2], {z6.h, z7.h}, z3.h[5]",
        ),
        (
            0xc193_e106,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Smlall,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 3,
                rv: 11,
                off: 0,
                zn: 8,
                zm: 3,
            },
            "smlall za.d[w11, 0:3, vgx4], {z8.h - z11.h}, z3.h[3]",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "widening word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
}

/// Words that must be hand-encoded because binutils 2.42 does not assemble their extension
/// (FEAT_SME_LUTv2). The Arm ARM 2025-12 encoding diagram is the source.
fn hand_encoded() -> Vec<(u32, Op)> {
    let mut entries = Vec::new();
    for off in 0..4u8 {
        for zt in [0u8, 3, 31] {
            entries.push((
                0xc04f_03e0 | (u32::from(off) << 12) | u32::from(zt),
                Op::SmeZt0MovtVector { off, zt },
            ));
        }
    }
    entries
}

/// SME2 / optional-extension words that remain outside this wave: all must stay unallocated.
fn sme2_boundary() -> Vec<(u32, &'static str)> {
    vec![
        (
            0xc1a4_1c10,
            "integer halfword array-vector add class, unallocated",
        ),
        (
            0xc1a1_1c50,
            "four-register array-vector group with the alignment bit set",
        ),
        (
            0x8020_000c,
            "unallocated FP8/BF16 quarter-tile class (bits 3:2 = 11)",
        ),
        (
            0xc150_9048,
            "by-element FDOT VGx4 group with the reserved bit 6 set",
        ),
        (
            0xc1d0_0030,
            "by-element FP8-to-FP16 FDOT VGx2 with the reserved bit 4 set",
        ),
    ]
}

fn test_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/difftest-tests")
        .join(format!("sme-audit-{}", std::process::id()))
}

fn run(command: &mut Command, what: &str) -> Result<std::process::Output, String> {
    command
        .output()
        .map_err(|error| format!("spawn {what}: {error}"))
}

#[test]
fn every_audited_sme_form_decodes_and_the_remainder_stays_unallocated() {
    let entries = positive();
    eprintln!(
        "SME encoding audit: {} assembled forms + {} hand-encoded forms",
        entries.len(),
        hand_encoded().len()
    );
    let dir = test_dir();
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("audit.s");
    let object = dir.join("audit.o");
    let binary = dir.join("audit.bin");
    let mut text = format!(".arch {ARCH}\n.text\n");
    for (line, _) in &entries {
        text.push_str(line);
        text.push('\n');
    }
    std::fs::write(&source, text).unwrap();

    let output = match run(
        Command::new("aarch64-linux-gnu-as")
            .arg(format!("-march={ARCH}"))
            .arg("-o")
            .arg(&object)
            .arg(&source),
        "aarch64-linux-gnu-as",
    ) {
        Ok(output) => output,
        Err(note) => {
            eprintln!("skipping: {note}");
            return;
        }
    };
    assert!(
        output.status.success(),
        "assembler rejected the SME matrix: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = match run(
        Command::new("aarch64-linux-gnu-objcopy")
            .args(["-O", "binary", "-j", ".text"])
            .arg(&object)
            .arg(&binary),
        "aarch64-linux-gnu-objcopy",
    ) {
        Ok(output) => output,
        Err(note) => {
            eprintln!("skipping: {note}");
            return;
        }
    };
    assert!(
        output.status.success(),
        "objcopy failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let bytes = std::fs::read(&binary).unwrap();
    assert_eq!(
        bytes.len(),
        entries.len() * 4,
        "every line must assemble to one instruction"
    );
    let mut failures = Vec::new();
    for (index, (line, expected)) in entries.iter().enumerate() {
        let word = u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        let got = decode(word, 0x1000, &Persona::MAX).op;
        if got != *expected {
            failures.push(format!(
                "{line}\n  word {word:#010x}\n  expected {expected:?}\n  got      {got:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} SME forms decoded incorrectly:\n{}",
        failures.len(),
        entries.len(),
        failures.join("\n")
    );

    for (word, expected) in hand_encoded() {
        assert_eq!(
            decode(word, 0x1000, &Persona::MAX).op,
            expected,
            "hand-encoded SME2 word {word:#010x}"
        );
    }

    for (word, what) in sme2_boundary() {
        assert_eq!(
            decode(word, 0x1000, &Persona::MAX).op,
            Op::Unallocated,
            "{what}: {word:#010x}"
        );
    }
}

/// FEAT_SME2p1/SME2p3/FEAT_SME_MOP4 rows that no local assembler can produce. The MOVA
/// multi-vector and strided LUTI words were assembled with clang 18.1.3
/// (-march=armv9.4-a+sme2p1); the LUTI6 table and MOP4 words come from the Arm ARM 2025-12
/// encoding tables (LLVM 18/19 and binutils 2.42 do not know either feature).
#[test]
fn sme2p1_sme2p3_and_mop4_spec_pinned_rows_decode() {
    let rows: Vec<(u32, Op)> = vec![
        // MOVA/MOVAZ multi-vector array forms.
        (
            0xc006_0c00,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc006_28e4,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 2,
                tile: 0,
                off: 7,
                ws: 9,
                vertical: false,
                zr: 4,
            },
        ),
        (
            0xc004_0c00,
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc004_2887,
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 2,
                tile: 0,
                off: 7,
                ws: 9,
                vertical: false,
                zr: 4,
            },
        ),
        // MOVA/MOVAZ multi-vector tile forms.
        (
            0xc006_0400,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc046_a0a0,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::H,
                nreg: 2,
                tile: 1,
                off: 2,
                ws: 13,
                vertical: true,
                zr: 0,
            },
        ),
        (
            0xc086_4440,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::S,
                nreg: 4,
                tile: 2,
                off: 0,
                ws: 14,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc0c6_e4e0,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 7,
                off: 0,
                ws: 15,
                vertical: true,
                zr: 0,
            },
        ),
        (
            0xc004_0400,
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc044_a005,
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::H,
                nreg: 2,
                tile: 1,
                off: 2,
                ws: 13,
                vertical: true,
                zr: 0,
            },
        ),
        (
            0xc084_4402,
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::S,
                nreg: 4,
                tile: 2,
                off: 0,
                ws: 14,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc0c4_e407,
            Op::SmeMovaMulti {
                to_vec: false,
                zero: false,
                array: false,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 7,
                off: 0,
                ws: 15,
                vertical: true,
                zr: 0,
            },
        ),
        // MOVAZ array, tile multi and tile single (including the quadword form).
        (
            0xc006_0e00,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: true,
                quad: false,
                size: SveSize::D,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 8,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc006_0600,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 4,
                tile: 0,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc002_02a0,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: false,
                size: SveSize::B,
                nreg: 1,
                tile: 0,
                off: 5,
                ws: 12,
                vertical: false,
                zr: 0,
            },
        ),
        (
            0xc0c3_03e0,
            Op::SmeMovaMulti {
                to_vec: true,
                zero: true,
                array: false,
                quad: true,
                size: SveSize::D,
                nreg: 1,
                tile: 15,
                off: 0,
                ws: 12,
                vertical: false,
                zr: 0,
            },
        ),
        // FEAT_SME2p1 strided LUTI2/LUTI4 groups.
        (
            0xc09c_80e0,
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            },
        ),
        (
            0xc09d_80f0,
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 1,
                zd: 16,
                zn: 7,
            },
        ),
        (
            0xc09c_40e0,
            Op::SmeLuti {
                lut4: false,
                size: SveSize::B,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            },
        ),
        (
            0xc09a_90e0,
            Op::SmeLuti {
                lut4: true,
                size: SveSize::H,
                nreg: 4,
                dstride: 4,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            },
        ),
        (
            0xc09a_40e0,
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 2,
                dstride: 8,
                two_source: false,
                imm: 0,
                zd: 0,
                zn: 7,
            },
        ),
        // FEAT_SME_LUTv2 four-register 8-bit forms.
        (
            0xc08b_0040,
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 4,
                dstride: 1,
                two_source: true,
                imm: 0,
                zd: 0,
                zn: 2,
            },
        ),
        (
            0xc09b_0040,
            Op::SmeLuti {
                lut4: true,
                size: SveSize::B,
                nreg: 4,
                dstride: 4,
                two_source: true,
                imm: 0,
                zd: 0,
                zn: 2,
            },
        ),
        // FEAT_SME2p3 LUTI6 table forms.
        (
            0xc0c8_4000,
            Op::SmeLuti6Table {
                nreg: 1,
                dstride: 1,
                zd: 0,
                zn: 0,
            },
        ),
        (
            0xc0c8_4125,
            Op::SmeLuti6Table {
                nreg: 1,
                dstride: 1,
                zd: 5,
                zn: 9,
            },
        ),
        (
            0xc08a_0184,
            Op::SmeLuti6Table {
                nreg: 4,
                dstride: 1,
                zd: 4,
                zn: 3,
            },
        ),
        (
            0xc09a_0113,
            Op::SmeLuti6Table {
                nreg: 4,
                dstride: 4,
                zd: 19,
                zn: 2,
            },
        ),
        // FEAT_SME_MOP4 integer quarter-tile outer products.
        (
            0x8000_4048,
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::S,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            },
        ),
        (
            0x8100_4048,
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::S,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: true,
                unsigned_m: true,
                sub: false,
            },
        ),
        (
            0x8000_4058,
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::S,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: true,
            },
        ),
        (
            0x8020_4040,
            Op::SmeOuter4 {
                size: SveSize::B,
                dest_size: SveSize::S,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: true,
                sub: false,
            },
        ),
        (
            0x8000_4040,
            Op::SmeOuter4 {
                size: SveSize::B,
                dest_size: SveSize::S,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            },
        ),
        (
            0xa0c0_0048,
            Op::SmeOuter4 {
                size: SveSize::H,
                dest_size: SveSize::D,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                unsigned_n: false,
                unsigned_m: false,
                sub: false,
            },
        ),
        // Optional FP/BF/FP8 outer products. Words assembled with clang 18.1.3
        // (-march=armv9.4-a+sme2p1+b16b16+sme-f16f16+sme-f8f16+sme-f8f32).
        (
            0x8183_2048,
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuterFpKind::F16F16,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            },
        ),
        (
            0x8185_6899,
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuterFpKind::F16F16,
                zad: 1,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                sub: true,
            },
        ),
        (
            0x81a3_2048,
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuterFpKind::Bf16B16,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            },
        ),
        (
            0x81a5_6899,
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuterFpKind::Bf16B16,
                zad: 1,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                sub: true,
            },
        ),
        (
            0x81a3_2040,
            Op::SmeOuterFp2 {
                dest: SveSize::S,
                src: SveSize::H,
                kind: SmeOuterFpKind::F16F32,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            },
        ),
        (
            0x81a5_6893,
            Op::SmeOuterFp2 {
                dest: SveSize::S,
                src: SveSize::H,
                kind: SmeOuterFpKind::F16F32,
                zad: 3,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                sub: true,
            },
        ),
        (
            0x80a3_2048,
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::B,
                kind: SmeOuterFpKind::F8F16,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            },
        ),
        (
            0x80a5_6889,
            Op::SmeOuterFp2 {
                dest: SveSize::H,
                src: SveSize::B,
                kind: SmeOuterFpKind::F8F16,
                zad: 1,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                sub: false,
            },
        ),
        (
            0x80a3_2040,
            Op::SmeOuterFp2 {
                dest: SveSize::S,
                src: SveSize::B,
                kind: SmeOuterFpKind::F8F32,
                zad: 0,
                zn: 2,
                zm: 3,
                pn: 0,
                pm: 1,
                sub: false,
            },
        ),
        (
            0x80a5_6883,
            Op::SmeOuterFp2 {
                dest: SveSize::S,
                src: SveSize::B,
                kind: SmeOuterFpKind::F8F32,
                zad: 3,
                zn: 4,
                zm: 5,
                pn: 2,
                pm: 3,
                sub: false,
            },
        ),
        // Optional FP/BF/FP8 MOP4 quarter-tile classes, from the 2025-12 encoding tables.
        (
            0x8000_0040,
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::S,
                kind: SmeOuter4FpKind::F32F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
        (
            0x8012_0293,
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::S,
                kind: SmeOuter4FpKind::F32F32,
                zad: 3,
                zn: 4,
                zm: 18,
                nreg_n: 2,
                nreg_m: 2,
                sub: true,
            },
        ),
        (
            0x80c0_000d,
            Op::SmeOuter4Fp {
                dest: SveSize::D,
                src: SveSize::D,
                kind: SmeOuter4FpKind::F64F64,
                zad: 5,
                zn: 0,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
        (
            0x8100_0048,
            Op::SmeOuter4Fp {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuter4FpKind::F16F16,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
        (
            0x8120_0048,
            Op::SmeOuter4Fp {
                dest: SveSize::H,
                src: SveSize::H,
                kind: SmeOuter4FpKind::Bf16B16,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
        (
            0x8120_0040,
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::H,
                kind: SmeOuter4FpKind::F16F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
        (
            0x8100_0040,
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::H,
                kind: SmeOuter4FpKind::Bf16F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
        (
            0x8020_0048,
            Op::SmeOuter4Fp {
                dest: SveSize::H,
                src: SveSize::B,
                kind: SmeOuter4FpKind::F8F16,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
        (
            0x8020_0040,
            Op::SmeOuter4Fp {
                dest: SveSize::S,
                src: SveSize::B,
                kind: SmeOuter4FpKind::F8F32,
                zad: 0,
                zn: 2,
                zm: 16,
                nreg_n: 1,
                nreg_m: 1,
                sub: false,
            },
        ),
    ];
    for (word, expected) in rows {
        assert_eq!(
            decode(word, 0x1000, &Persona::MAX).op,
            expected,
            "spec-pinned word {word:#010x}"
        );
    }
}

/// Spec-pinned FEAT_SME2 multi-vector arithmetic rows.
///
/// The words were produced with llvm-mc 19 from the Arm ARM 2025-12 encoding tables (binutils
/// 2.42 and clang 18.1.3 do not assemble these groups); each row pins both the decoded Op and
/// the architectural disassembly spelling. The rows cover the Z-register ADD group and the
/// three ZA-array source shapes, including the FEAT_SME_F16F16 and FEAT_SME_B16B16 forms.
#[test]
fn sme2_multi_vector_arithmetic_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc165_a314,
            Op::Sme2VecArith {
                op: Sme2VecOp::Add,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            },
            "add {z20.h, z21.h}, {z20.h, z21.h}, z5.h",
        ),
        (
            0xc1ad_ab04,
            Op::Sme2VecArith {
                op: Sme2VecOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                multi: false,
                zdn: 4,
                zm: 13,
            },
            "add {z4.s - z7.s}, {z4.s - z7.s}, z13.s",
        ),
        (
            0xc1a1_ab00,
            Op::Sme2VecArith {
                op: Sme2VecOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                multi: false,
                zdn: 0,
                zm: 1,
            },
            "add {z0.s - z3.s}, {z0.s - z3.s}, z1.s",
        ),
        (
            0xc1a0_1c10,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Group,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 0,
            },
            "add za.s[w8, 0, vgx2], {z0.s, z1.s}",
        ),
        (
            0xc1e1_7f97,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Add,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Group,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 0,
            },
            "add za.d[w11, 7, vgx4], {z28.d - z31.d}",
        ),
        (
            0xc1a1_1c18,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Group,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 0,
            },
            "sub za.s[w8, 0, vgx4], {z0.s - z3.s}",
        ),
        (
            0xc1a4_3cc3,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::FAdd,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Group,
                rv: 9,
                off: 3,
                zn: 6,
                zm: 0,
            },
            "fadd za.h[w9, 3, vgx2], {z6.h, z7.h}",
        ),
        (
            0xc1e5_5d8a,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::FSub,
                size: SveSize::H,
                bf16: true,
                nreg: 4,
                form: Sme2ZaForm::Group,
                rv: 10,
                off: 2,
                zn: 12,
                zm: 0,
            },
            "bfsub za.h[w10, 2, vgx4], {z12.h - z15.h}",
        ),
        (
            0xc122_1818,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Single,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "sub za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s",
        ),
        (
            0xc17d_7a7f,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Single,
                rv: 11,
                off: 7,
                zn: 19,
                zm: 13,
            },
            "sub za.d[w11, 7, vgx4], {z19.d - z22.d}, z13.d",
        ),
        (
            0xc1b0_5a95,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Add,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Multi,
                rv: 10,
                off: 5,
                zn: 20,
                zm: 16,
            },
            "add za.s[w10, 5, vgx2], {z20.s, z21.s}, {z16.s, z17.s}",
        ),
        (
            0xc1f9_7a9f,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::Sub,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                form: Sme2ZaForm::Multi,
                rv: 11,
                off: 7,
                zn: 20,
                zm: 24,
            },
            "sub za.d[w11, 7, vgx4], {z20.d - z23.d}, {z24.d - z27.d}",
        ),
        (
            0xc1e0_1fc9,
            Op::Sme2ZaArith {
                op: Sme2ZaOp::FSub,
                size: SveSize::D,
                bf16: false,
                nreg: 2,
                form: Sme2ZaForm::Group,
                rv: 8,
                off: 1,
                zn: 30,
                zm: 0,
            },
            "fsub za.d[w8, 1, vgx2], {z30.d, z31.d}",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "arithmetic word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
}

/// Spec-pinned FEAT_SME2 multi-vector min/max, shift and clamp rows.
///
/// The words were produced with llvm-mc 19 from the Arm ARM 2025-12 encoding tables; each row
/// pins the decoded Op and the architectural disassembly spelling. The clamp rows cover the
/// signed, unsigned, floating-point and BF16 (size code 00) forms.
/// FEAT_SME2 multi-vector permutes and conditional select.
///
/// The words are assembled with clang 18.1.3 (`-march=armv9.2-a+sme2`) and the field
/// placement is the Arm ARM 2025-12 two- and four-register encoding tables. Every row pins
/// the decoded op and the architectural spelling the disassembler must reproduce.
#[test]
fn sme2_sel_zip_uzp_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc164_8040,
            Op::Sme2Sel {
                pn: 8,
                size: SveSize::H,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 4,
            },
            "sel {z0.h, z1.h}, pn8, {z2.h, z3.h}, {z4.h, z5.h}",
        ),
        (
            0xc12c_9148,
            Op::Sme2Sel {
                pn: 12,
                size: SveSize::B,
                nreg: 2,
                zd: 8,
                zn: 10,
                zm: 12,
            },
            "sel {z8.b, z9.b}, pn12, {z10.b, z11.b}, {z12.b, z13.b}",
        ),
        (
            0xc169_8080,
            Op::Sme2Sel {
                pn: 8,
                size: SveSize::H,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 8,
            },
            "sel {z0.h - z3.h}, pn8, {z4.h - z7.h}, {z8.h - z11.h}",
        ),
        (
            0xc1ad_9d04,
            Op::Sme2Sel {
                pn: 15,
                size: SveSize::S,
                nreg: 4,
                zd: 4,
                zn: 8,
                zm: 12,
            },
            "sel {z4.s - z7.s}, pn15, {z8.s - z11.s}, {z12.s - z15.s}",
        ),
        (
            0xc123_d040,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: false,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 3,
            },
            "zip {z0.b, z1.b}, z2.b, z3.b",
        ),
        (
            0xc167_d0c4,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::H,
                quad: false,
                nreg: 2,
                zd: 4,
                zn: 6,
                zm: 7,
            },
            "zip {z4.h, z5.h}, z6.h, z7.h",
        ),
        (
            0xc123_d440,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: true,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 3,
            },
            "zip {z0.q, z1.q}, z2.q, z3.q",
        ),
        (
            0xc123_d041,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Uzp,
                size: SveSize::B,
                quad: false,
                nreg: 2,
                zd: 0,
                zn: 2,
                zm: 3,
            },
            "uzp {z0.b, z1.b}, z2.b, z3.b",
        ),
        (
            0xc167_d0c5,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Uzp,
                size: SveSize::H,
                quad: false,
                nreg: 2,
                zd: 4,
                zn: 6,
                zm: 7,
            },
            "uzp {z4.h, z5.h}, z6.h, z7.h",
        ),
        (
            0xc136_e080,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: false,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 0,
            },
            "zip {z0.b - z3.b}, {z4.b - z7.b}",
        ),
        (
            0xc1b6_e188,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::S,
                quad: false,
                nreg: 4,
                zd: 8,
                zn: 12,
                zm: 0,
            },
            "zip {z8.s - z11.s}, {z12.s - z15.s}",
        ),
        (
            0xc137_e080,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Zip,
                size: SveSize::B,
                quad: true,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 0,
            },
            "zip {z0.q - z3.q}, {z4.q - z7.q}",
        ),
        (
            0xc136_e082,
            Op::Sme2Permute {
                op: Sme2PermuteOp::Uzp,
                size: SveSize::B,
                quad: false,
                nreg: 4,
                zd: 0,
                zn: 4,
                zm: 0,
            },
            "uzp {z0.b - z3.b}, {z4.b - z7.b}",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "{text} ({word:#010x})");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "{word:#010x}");
    }
}

/// FEAT_SME2 bitwise XNOR population-count outer products (`BMOPA`/`BMOPS`).
///
/// Words assembled with clang 18.1.3 (`-march=armv9.2-a+sme2`).
#[test]
fn sme2_bmop_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0x8081_2008,
            Op::Sme2Bmop {
                sub: false,
                zad: 0,
                pn: 0,
                pm: 1,
                zn: 0,
                zm: 1,
            },
            "bmopa za0.s, p0/m, p1/m, z0.s, z1.s",
        ),
        (
            0x8081_2018,
            Op::Sme2Bmop {
                sub: true,
                zad: 0,
                pn: 0,
                pm: 1,
                zn: 0,
                zm: 1,
            },
            "bmops za0.s, p0/m, p1/m, z0.s, z1.s",
        ),
        (
            0x809e_dfeb,
            Op::Sme2Bmop {
                sub: false,
                zad: 3,
                pn: 7,
                pm: 6,
                zn: 31,
                zm: 30,
            },
            "bmopa za3.s, p7/m, p6/m, z31.s, z30.s",
        ),
        (
            0x8094_959a,
            Op::Sme2Bmop {
                sub: true,
                zad: 2,
                pn: 5,
                pm: 4,
                zn: 12,
                zm: 20,
            },
            "bmops za2.s, p5/m, p4/m, z12.s, z20.s",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "{text} ({word:#010x})");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "{word:#010x}");
    }
}

/// FEAT_SME2 vertical dot products (`FVDOT`/`BFVDOT`).
///
/// Words assembled with clang 18.1.3 (`-march=armv9.2-a+sme2`); the second source is a
/// single 16-bit register and the index selects a halfword pair inside each 128-bit segment.
#[test]
fn sme2_fvdot_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc152_0008,
            Op::Sme2Fvdot {
                bf16: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "fvdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]",
        ),
        (
            0xc156_288d,
            Op::Sme2Fvdot {
                bf16: false,
                rv: 9,
                off: 5,
                zn: 4,
                zm: 6,
                index: 2,
            },
            "fvdot za.s[w9, 5, vgx2], {z4.h, z5.h}, z6.h[2]",
        ),
        (
            0xc15e_6f8f,
            Op::Sme2Fvdot {
                bf16: false,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 14,
                index: 3,
            },
            "fvdot za.s[w11, 7, vgx2], {z28.h, z29.h}, z14.h[3]",
        ),
        (
            0xc152_0018,
            Op::Sme2Fvdot {
                bf16: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "bfvdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]",
        ),
        (
            0xc15a_451e,
            Op::Sme2Fvdot {
                bf16: true,
                rv: 10,
                off: 6,
                zn: 8,
                zm: 10,
                index: 1,
            },
            "bfvdot za.s[w10, 6, vgx2], {z8.h, z9.h}, z10.h[1]",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "{text} ({word:#010x})");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "{word:#010x}");
    }
}

/// FEAT_SME_F8F16/FEAT_SME_F8F32 FP8 vertical dot products
/// (`FVDOT` FP8 to FP16, `FVDOTB`/`FVDOTT` FP8 to FP32).
///
/// Words assembled with llvm-mc 19 (`-mattr=+all`) and checked against the Arm ARM
/// 2025-12 pages 3719-3724: `FVDOT ZA.H` is the 0xD class with the op bit (12) set, the
/// ZA.H selector bit 5 set and bit 4 clear; `FVDOTB/FVDOTT ZA.S` clear bit 12, set bit 11,
/// clear bit 5 and use bit 4 as the bottom/top selector.
#[test]
fn sme2_fvdot_fp8_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc1d2_1020,
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "fvdot za.h[w8, 0, vgx2], {z0.b, z1.b}, z2.b[0]",
        ),
        (
            0xc1d6_34ac,
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 9,
                off: 4,
                zn: 4,
                zm: 6,
                index: 3,
            },
            "fvdot za.h[w9, 4, vgx2], {z4.b, z5.b}, z6.b[3]",
        ),
        (
            0xc1de_7faf,
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 14,
                index: 7,
            },
            "fvdot za.h[w11, 7, vgx2], {z28.b, z29.b}, z14.b[7]",
        ),
        (
            0xc1d4_586d,
            Op::Sme2FvdotFp8 {
                dest: SveSize::H,
                top: false,
                rv: 10,
                off: 5,
                zn: 2,
                zm: 4,
                index: 5,
            },
            "fvdot za.h[w10, 5, vgx2], {z2.b, z3.b}, z4.b[5]",
        ),
        (
            0xc1d2_0800,
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "fvdotb za.s[w8, 0, vgx4], {z0.b, z1.b}, z2.b[0]",
        ),
        (
            0xc1da_4905,
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: false,
                rv: 10,
                off: 5,
                zn: 8,
                zm: 10,
                index: 0,
            },
            "fvdotb za.s[w10, 5, vgx4], {z8.b, z9.b}, z10.b[0]",
        ),
        (
            0xc1d6_2c9e,
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: true,
                rv: 9,
                off: 6,
                zn: 4,
                zm: 6,
                index: 3,
            },
            "fvdott za.s[w9, 6, vgx4], {z4.b, z5.b}, z6.b[3]",
        ),
        (
            0xc1de_6f97,
            Op::Sme2FvdotFp8 {
                dest: SveSize::S,
                top: true,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 14,
                index: 2,
            },
            "fvdott za.s[w11, 7, vgx4], {z28.b, z29.b}, z14.b[2]",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "{text} ({word:#010x})");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "{word:#010x}");
    }
}

/// FEAT_SME2 mixed-sign long-long widening multiply-accumulate classes.
///
/// Words assembled with clang 18.1.3 (`-march=armv9.2-a+sme2`): SUMLALL (signed Zn by
/// unsigned Zm) and USMLALL (the opposite) in the multiple-and-single, one-ZA-vector (USMLALL
/// only), multiple-vectors (USMLALL only) and indexed shapes.
#[test]
fn sme2_sumlall_usmlall_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc122_0014,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "sumlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b",
        ),
        (
            0xc136_0095,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 4,
                zn: 4,
                zm: 6,
            },
            "sumlall za.s[w8, 4:7, vgx4], {z4.b - z7.b}, z6.b",
        ),
        (
            0xc112_0030,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "sumlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b[0]",
        ),
        (
            0xc112_0436,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::SuMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 7,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "sumlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b[7]",
        ),
        (
            0xc122_0004,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "usmlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b",
        ),
        (
            0xc136_0085,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 4,
                zn: 4,
                zm: 6,
            },
            "usmlall za.s[w8, 4:7, vgx4], {z4.b - z7.b}, z6.b",
        ),
        (
            0xc1a2_0004,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "usmlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, {z2.b, z3.b}",
        ),
        (
            0xc112_0020,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "usmlall za.s[w8, 0:3, vgx2], {z0.b, z1.b}, z2.b[0]",
        ),
        (
            0xc116_8427,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 7,
                rv: 8,
                off: 4,
                zn: 0,
                zm: 6,
            },
            "usmlall za.s[w8, 4:7, vgx4], {z0.b - z3.b}, z6.b[7]",
        ),
        (
            0xc122_0404,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::UsMlall,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "usmlall za.s[w8, 0:3], z0.b, z2.b",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "{text} ({word:#010x})");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "{word:#010x}");
    }
}

/// FEAT_SME2 saturating rounding shift-right-narrow classes.
///
/// Words assembled with clang 18.1.3 (`-march=armv9.2-a+sme2`): the two-register .S-to-.H
/// class, the four-register .S-to-.B class, the two .D-to-.H shift ranges and the
/// interleaved `N` forms.
#[test]
fn sme2_rshr_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc1ed_d440,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: 3,
                zd: 0,
                zn: 2,
            },
            "sqrshr z0.h, {z2.s, z3.s}, #3",
        ),
        (
            0xc179_d905,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: false,
                shift: 7,
                zd: 5,
                zn: 8,
            },
            "sqrshr z5.b, {z8.s - z11.s}, #7",
        ),
        (
            0xc1b8_d906,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::D,
                nsrc: 4,
                interleaved: false,
                shift: 40,
                zd: 6,
                zn: 8,
            },
            "sqrshr z6.h, {z8.d - z11.d}, #40",
        ),
        (
            0xc1f7_d907,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::D,
                nsrc: 4,
                interleaved: false,
                shift: 9,
                zd: 7,
                zn: 8,
            },
            "sqrshr z7.h, {z8.d - z11.d}, #9",
        ),
        (
            0xc1e0_d568,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Uq,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: 16,
                zd: 8,
                zn: 10,
            },
            "uqrshr z8.h, {z10.s, z11.s}, #16",
        ),
        (
            0xc1fd_d58a,
            Op::Sme2Rshr {
                op: Sme2RshrOp::SqU,
                size: SveSize::H,
                src: SveSize::S,
                nsrc: 2,
                interleaved: false,
                shift: 3,
                zd: 10,
                zn: 12,
            },
            "sqrshru z10.h, {z12.s, z13.s}, #3",
        ),
        (
            0xc17b_de0c,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: true,
                shift: 5,
                zd: 12,
                zn: 16,
            },
            "sqrshrn z12.b, {z16.s - z19.s}, #5",
        ),
        (
            0xc17b_dead,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Uq,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: true,
                shift: 5,
                zd: 13,
                zn: 20,
            },
            "uqrshrn z13.b, {z20.s - z23.s}, #5",
        ),
        (
            0xc17b_df4e,
            Op::Sme2Rshr {
                op: Sme2RshrOp::SqU,
                size: SveSize::B,
                src: SveSize::S,
                nsrc: 4,
                interleaved: true,
                shift: 5,
                zd: 14,
                zn: 24,
            },
            "sqrshrun z14.b, {z24.s - z27.s}, #5",
        ),
        (
            0xc1b8_de0f,
            Op::Sme2Rshr {
                op: Sme2RshrOp::Sq,
                size: SveSize::H,
                src: SveSize::D,
                nsrc: 4,
                interleaved: true,
                shift: 40,
                zd: 15,
                zn: 16,
            },
            "sqrshrn z15.h, {z16.d - z19.d}, #40",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "{text} ({word:#010x})");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "{word:#010x}");
    }
}

/// FEAT_SME2 multi-vector unpack-and-extend (`SUNPK`/`UUNPK`).
///
/// Words assembled with clang 18.1.3 (`-march=armv9.2-a+sme2`); the two-register class
/// reads one source register and the four-register class a two-register `Zn` group.
#[test]
fn sme2_sunpk_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc165_e040,
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::H,
                nreg: 2,
                zd: 0,
                zn: 2,
            },
            "sunpk {z0.h, z1.h}, z2.b",
        ),
        (
            0xc1a5_e148,
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::S,
                nreg: 2,
                zd: 8,
                zn: 10,
            },
            "sunpk {z8.s, z9.s}, z10.h",
        ),
        (
            0xc165_e041,
            Op::Sme2Unpack {
                unsigned: true,
                size: SveSize::H,
                nreg: 2,
                zd: 0,
                zn: 2,
            },
            "uunpk {z0.h, z1.h}, z2.b",
        ),
        (
            0xc175_e040,
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::H,
                nreg: 4,
                zd: 0,
                zn: 2,
            },
            "sunpk {z0.h - z3.h}, {z2.b, z3.b}",
        ),
        (
            0xc1f5_e104,
            Op::Sme2Unpack {
                unsigned: false,
                size: SveSize::D,
                nreg: 4,
                zd: 4,
                zn: 8,
            },
            "sunpk {z4.d - z7.d}, {z8.s, z9.s}",
        ),
        (
            0xc1f5_e105,
            Op::Sme2Unpack {
                unsigned: true,
                size: SveSize::D,
                nreg: 4,
                zd: 4,
                zn: 8,
            },
            "uunpk {z4.d - z7.d}, {z8.s, z9.s}",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "{text} ({word:#010x})");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "{word:#010x}");
    }
}

#[test]
fn sme2_multi_vector_minmax_and_clamp_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc1a5_a014,
            Op::Sme2VecArith {
                op: Sme2VecOp::SMax,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            },
            "smax {z20.s, z21.s}, {z20.s, z21.s}, z5.s",
        ),
        (
            0xc1e0_b820,
            Op::Sme2VecArith {
                op: Sme2VecOp::SMin,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                multi: true,
                zdn: 0,
                zm: 0,
            },
            "smin {z0.d - z3.d}, {z0.d - z3.d}, {z0.d - z3.d}",
        ),
        (
            0xc16a_b005,
            Op::Sme2VecArith {
                op: Sme2VecOp::UMax,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: true,
                zdn: 4,
                zm: 10,
            },
            "umax {z4.h, z5.h}, {z4.h, z5.h}, {z10.h, z11.h}",
        ),
        (
            0xc165_a114,
            Op::Sme2VecArith {
                op: Sme2VecOp::FMax,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            },
            "fmax {z20.h, z21.h}, {z20.h, z21.h}, z5.h",
        ),
        (
            0xc125_a114,
            Op::Sme2VecArith {
                op: Sme2VecOp::FMax,
                size: SveSize::H,
                bf16: true,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            },
            "bfmax {z20.h, z21.h}, {z20.h, z21.h}, z5.h",
        ),
        (
            0xc1a8_b921,
            Op::Sme2VecArith {
                op: Sme2VecOp::FMinNm,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                multi: true,
                zdn: 0,
                zm: 8,
            },
            "fminnm {z0.s - z3.s}, {z0.s - z3.s}, {z8.s - z11.s}",
        ),
        (
            0xc1a5_a414,
            Op::Sme2VecArith {
                op: Sme2VecOp::Sqdmulh,
                size: SveSize::S,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            },
            "sqdmulh {z20.s, z21.s}, {z20.s, z21.s}, z5.s",
        ),
        (
            0xc165_a234,
            Op::Sme2VecArith {
                op: Sme2VecOp::Srshl,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                multi: false,
                zdn: 20,
                zm: 5,
            },
            "srshl {z20.h, z21.h}, {z20.h, z21.h}, z5.h",
        ),
        (
            0xc1e8_ba25,
            Op::Sme2VecArith {
                op: Sme2VecOp::Urshl,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                multi: true,
                zdn: 4,
                zm: 8,
            },
            "urshl {z4.d - z7.d}, {z4.d - z7.d}, {z8.d - z11.d}",
        ),
        (
            0xc168_c5b6,
            Op::Sme2Clamp {
                op: Sme2ClampOp::SClamp,
                size: SveSize::H,
                bf16: false,
                nreg: 2,
                zd: 22,
                zn: 13,
                zm: 8,
            },
            "sclamp {z22.h, z23.h}, z13.h, z8.h",
        ),
        (
            0xc1a6_cca1,
            Op::Sme2Clamp {
                op: Sme2ClampOp::UClamp,
                size: SveSize::S,
                bf16: false,
                nreg: 4,
                zd: 0,
                zn: 5,
                zm: 6,
            },
            "uclamp {z0.s - z3.s}, z5.s, z6.s",
        ),
        (
            0xc1e8_c9bc,
            Op::Sme2Clamp {
                op: Sme2ClampOp::FClamp,
                size: SveSize::D,
                bf16: false,
                nreg: 4,
                zd: 28,
                zn: 13,
                zm: 8,
            },
            "fclamp {z28.d - z31.d}, z13.d, z8.d",
        ),
        (
            0xc126_c8a0,
            Op::Sme2Clamp {
                op: Sme2ClampOp::FClamp,
                size: SveSize::H,
                bf16: true,
                nreg: 4,
                zd: 0,
                zn: 5,
                zm: 6,
            },
            "bfclamp {z0.h - z3.h}, z5.h, z6.h",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "arithmetic word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
}

/// Spec-pinned FEAT_SME2 multi-vector conversion rows.
///
/// The words were produced with llvm-mc 19 from the Arm ARM 2025-12 encoding tables (binutils
/// 2.42 and clang 18.1.3 do not assemble these groups); each row pins both the decoded Op and
/// the architectural disassembly spelling. The rows cover the two- and four-register
/// narrowing forms (consecutive and interleaved), the same-size SCVTF/UCVTF, FCVTZS/FCVTZU and
/// FRINT groups, and the widening FCVT.
#[test]
fn sme2_multi_vector_conversion_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc120_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "fcvt z0.h, {z0.s, z1.s}",
        ),
        (
            0xc120_e3df,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 31,
                zn: 30,
            },
            "fcvt z31.h, {z30.s, z31.s}",
        ),
        (
            0xc120_e020,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtN,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "fcvtn z0.h, {z0.s, z1.s}",
        ),
        (
            0xc160_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::BfCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "bfcvt z0.h, {z0.s, z1.s}",
        ),
        (
            0xc160_e020,
            Op::Sme2Cvt {
                op: Sme2CvtOp::BfCvtN,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "bfcvtn z0.h, {z0.s, z1.s}",
        ),
        (
            0xc123_e3df,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 31,
                zn: 30,
            },
            "sqcvt z31.h, {z30.s, z31.s}",
        ),
        (
            0xc123_e020,
            Op::Sme2Cvt {
                op: Sme2CvtOp::UqCvt,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "uqcvt z0.h, {z0.s, z1.s}",
        ),
        (
            0xc163_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvtU,
                to: SveSize::H,
                from: SveSize::S,
                nreg: 1,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "sqcvtu z0.h, {z0.s, z1.s}",
        ),
        (
            0xc133_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvt,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "sqcvt z0.b, {z0.s - z3.s}",
        ),
        (
            0xc133_e040,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvtN,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "sqcvtn z0.b, {z0.s - z3.s}",
        ),
        (
            0xc133_e060,
            Op::Sme2Cvt {
                op: Sme2CvtOp::UqCvtN,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "uqcvtn z0.b, {z0.s - z3.s}",
        ),
        (
            0xc173_e040,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvtUN,
                to: SveSize::B,
                from: SveSize::S,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "sqcvtun z0.b, {z0.s - z3.s}",
        ),
        (
            0xc1b3_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SqCvt,
                to: SveSize::H,
                from: SveSize::D,
                nreg: 1,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "sqcvt z0.h, {z0.d - z3.d}",
        ),
        (
            0xc122_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SCvtF,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "scvtf {z0.s, z1.s}, {z0.s, z1.s}",
        ),
        (
            0xc122_e020,
            Op::Sme2Cvt {
                op: Sme2CvtOp::UCvtF,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "ucvtf {z0.s, z1.s}, {z0.s, z1.s}",
        ),
        (
            0xc121_e3de,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtZs,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 30,
                zn: 30,
            },
            "fcvtzs {z30.s, z31.s}, {z30.s, z31.s}",
        ),
        (
            0xc121_e020,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtZu,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "fcvtzu {z0.s, z1.s}, {z0.s, z1.s}",
        ),
        (
            0xc1ac_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintA,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "frinta {z0.s, z1.s}, {z0.s, z1.s}",
        ),
        (
            0xc1a8_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintN,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "frintn {z0.s, z1.s}, {z0.s, z1.s}",
        ),
        (
            0xc1a9_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintP,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "frintp {z0.s, z1.s}, {z0.s, z1.s}",
        ),
        (
            0xc1aa_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintM,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 2,
                nsrc: 2,
                zd: 0,
                zn: 0,
            },
            "frintm {z0.s, z1.s}, {z0.s, z1.s}",
        ),
        (
            0xc132_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::SCvtF,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 4,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "scvtf {z0.s - z3.s}, {z0.s - z3.s}",
        ),
        (
            0xc131_e020,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtZu,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 4,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "fcvtzu {z0.s - z3.s}, {z0.s - z3.s}",
        ),
        (
            0xc1bc_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FrintA,
                to: SveSize::S,
                from: SveSize::S,
                nreg: 4,
                nsrc: 4,
                zd: 0,
                zn: 0,
            },
            "frinta {z0.s - z3.s}, {z0.s - z3.s}",
        ),
        (
            0xc1a0_e000,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtWiden,
                to: SveSize::S,
                from: SveSize::H,
                nreg: 2,
                nsrc: 1,
                zd: 0,
                zn: 0,
            },
            "fcvt {z0.s, z1.s}, z0.h",
        ),
        (
            0xc1a0_e3fe,
            Op::Sme2Cvt {
                op: Sme2CvtOp::FCvtWiden,
                to: SveSize::S,
                from: SveSize::H,
                nreg: 2,
                nsrc: 1,
                zd: 30,
                zn: 31,
            },
            "fcvt {z30.s, z31.s}, z31.h",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "conversion word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
    // The FP8 narrowing classes and the FCVTL selector are outside this wave.
    for word in [0xc124_e000u32, 0xc164_e000, 0xc1a0_e001] {
        assert_eq!(
            decode(word, 0x1000, &Persona::MAX).op,
            Op::Unallocated,
            "remainder word {word:#010x}"
        );
    }
}

/// Spec-pinned FEAT_SME2 ZA-array multiply-accumulate rows.
///
/// The words were produced with llvm-mc 19 from the Arm ARM 2025-12 encoding tables; each row
/// pins the decoded Op and the architectural disassembly spelling. The rows cover the .H
/// (FEAT_SME_F16F16), .S and .D FMLA/FMLS forms and the FEAT_SME_B16B16 BFMLA/BFMLS forms in
/// the two- and four-register destination shapes.
#[test]
fn sme2_za_multiply_accumulate_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc122_1800,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmla za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s",
        ),
        (
            0xc122_1840,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 2,
                zm: 2,
            },
            "fmla za.s[w8, 0, vgx2], {z2.s, z3.s}, z2.s",
        ),
        (
            0xc133_3803,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                multi: false,
                rv: 9,
                off: 3,
                zn: 0,
                zm: 3,
            },
            "fmla za.s[w9, 3, vgx4], {z0.s - z3.s}, z3.s",
        ),
        (
            0xc162_1800,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::D,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmla za.d[w8, 0, vgx2], {z0.d, z1.d}, z2.d",
        ),
        (
            0xc122_1808,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::S,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmls za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s",
        ),
        (
            0xc122_1c00,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmla za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h",
        ),
        (
            0xc122_1c08,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmls za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h",
        ),
        (
            0xc162_1c00,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::BfMla,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "bfmla za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h",
        ),
        (
            0xc162_1c08,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::BfMls,
                size: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "bfmls za.h[w8, 0, vgx2], {z0.h, z1.h}, z2.h",
        ),
        (
            0xc172_1c00,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::BfMla,
                size: SveSize::H,
                nreg: 4,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "bfmla za.h[w8, 0, vgx4], {z0.h - z3.h}, z2.h",
        ),
        (
            0xc1a2_1800,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmla za.s[w8, 0, vgx2], {z0.s, z1.s}, {z2.s, z3.s}",
        ),
        (
            0xc1a5_1800,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            },
            "fmla za.s[w8, 0, vgx4], {z0.s - z3.s}, {z4.s - z7.s}",
        ),
        (
            0xc1a2_1008,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmla za.h[w8, 0, vgx2], {z0.h, z1.h}, {z2.h, z3.h}",
        ),
        (
            0xc1e2_1008,
            Op::Sme2ZaMla {
                op: Sme2ZaMlaOp::BfMla,
                size: SveSize::H,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "bfmla za.h[w8, 0, vgx2], {z0.h, z1.h}, {z2.h, z3.h}",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "multiply word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
    // An unaligned four-register Zn group is not allocated.
    assert_eq!(
        decode(0xc132_1840, 0x1000, &Persona::MAX).op,
        Op::Unallocated
    );
}

/// Spec-pinned by-element (indexed) FEAT_SME2/SME2p1 ZA multiply-accumulate rows.
///
/// The words come from the Arm ARM 2025-12 by-element FMLA/FMLS encoding tables and were
/// assembled with llvm-mc 19 (`-mattr=+all`); each row pins the decoded Op and the rox
/// disassembly spelling. The rows cover the .S (FEAT_SME2), .H (FEAT_SME_F16F16), .D
/// (FEAT_SME_F64F64) and FEAT_SME_B16B16 BFMLA/BFMLS classes in the two- and four-register
/// shapes, including a VGx4 group whose Zn base is four.
#[test]
fn sme2_indexed_za_multiply_accumulate_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc152_0400,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 2,
                rv: 8,
                off: 0,
                index: 1,
                zn: 0,
                zm: 2,
            },
            "fmla za.s[w8, 0, vgx2], {z0.s, z1.s}, z2.s[1]",
        ),
        (
            0xc156_2853,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::S,
                nreg: 2,
                rv: 9,
                off: 3,
                index: 2,
                zn: 2,
                zm: 6,
            },
            "fmls za.s[w9, 3, vgx2], {z2.s, z3.s}, z6.s[2]",
        ),
        (
            0xc158_cc85,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                rv: 10,
                off: 5,
                index: 3,
                zn: 4,
                zm: 8,
            },
            "fmla za.s[w10, 5, vgx4], {z4.s - z7.s}, z8.s[3]",
        ),
        (
            0xc153_8c83,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::S,
                nreg: 4,
                rv: 8,
                off: 3,
                index: 3,
                zn: 4,
                zm: 3,
            },
            "fmla za.s[w8, 3, vgx4], {z4.s - z7.s}, z3.s[3]",
        ),
        (
            0xc112_180a,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::H,
                nreg: 2,
                rv: 8,
                off: 2,
                index: 5,
                zn: 0,
                zm: 2,
            },
            "fmla za.h[w8, 2, vgx2], {z0.h, z1.h}, z2.h[5]",
        ),
        (
            0xc116_7c99,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::H,
                nreg: 2,
                rv: 11,
                off: 1,
                index: 7,
                zn: 4,
                zm: 6,
            },
            "fmls za.h[w11, 1, vgx2], {z4.h, z5.h}, z6.h[7]",
        ),
        (
            0xc114_3068,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::BfMla,
                size: SveSize::H,
                nreg: 2,
                rv: 9,
                off: 0,
                index: 1,
                zn: 2,
                zm: 4,
            },
            "bfmla za.h[w9, 0, vgx2], {z2.h, z3.h}, z4.h[1]",
        ),
        (
            0xc11a_dd37,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::BfMls,
                size: SveSize::H,
                nreg: 4,
                rv: 10,
                off: 7,
                index: 6,
                zn: 8,
                zm: 10,
            },
            "bfmls za.h[w10, 7, vgx4], {z8.h - z11.h}, z10.h[6]",
        ),
        (
            0xc1d2_0401,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmla,
                size: SveSize::D,
                nreg: 2,
                rv: 8,
                off: 1,
                index: 1,
                zn: 0,
                zm: 2,
            },
            "fmla za.d[w8, 1, vgx2], {z0.d, z1.d}, z2.d[1]",
        ),
        (
            0xc1d6_e090,
            Op::Sme2ZaMlaIndexed {
                op: Sme2ZaMlaOp::Fmls,
                size: SveSize::D,
                nreg: 4,
                rv: 11,
                off: 0,
                index: 0,
                zn: 4,
                zm: 6,
            },
            "fmls za.d[w11, 0, vgx4], {z4.d - z7.d}, z6.d[0]",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "indexed multiply word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
    // The reserved sibling encodings stay outside the surface. The .D probe needs bit 5 and
    // bit 4 both set: with bit 4 clear the word is the FEAT_SME_F8F16 FP8-to-FP16 FDOT
    // by-element class.
    for word in [0xc112_9468u32, 0xc1d2_0431, 0xc152_0028] {
        assert_eq!(
            decode(word, 0x1000, &Persona::MAX).op,
            Op::Unallocated,
            "remainder word {word:#010x}"
        );
    }
}

/// Spec-pinned FEAT_SME_F8F16 FP8-to-FP16 FMLAL rows.
///
/// The words come from the Arm ARM 2025-12 tables and were assembled with llvm-mc 19
/// (-mattr=+all); each row pins the decoded Op and the rox disassembly spelling. The rows
/// cover the one-, two- and four-vector shapes, the multiple-vectors shape and the
/// by-element (indexed) one/VGx2/VGx4 shapes. The 2025-12 tables define no FP8 FMLSL, so
/// the reserved sibling encodings stay Op::Unallocated.
#[test]
fn sme2_f8f16_fp8_multiply_accumulate_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc132_0c00,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmlal za.h[w8, 0:1], z0.b, z2.b",
        ),
        (
            0xc132_0c01,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 2,
                zn: 0,
                zm: 2,
            },
            "fmlal za.h[w8, 2:3], z0.b, z2.b",
        ),
        (
            0xc136_2c83,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: false,
                index: 0,
                rv: 9,
                off: 6,
                zn: 4,
                zm: 6,
            },
            "fmlal za.h[w9, 6:7], z4.b, z6.b",
        ),
        (
            0xc122_0804,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmlal za.h[w8, 0:1, vgx2], {z0.b, z1.b}, z2.b",
        ),
        (
            0xc136_2885,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: false,
                index: 0,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 6,
            },
            "fmlal za.h[w9, 2:3, vgx4], {z4.b - z7.b}, z6.b",
        ),
        (
            0xc1a2_0821,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                indexed: false,
                index: 0,
                rv: 8,
                off: 2,
                zn: 0,
                zm: 2,
            },
            "fmlal za.h[w8, 2:3, vgx2], {z0.b, z1.b}, {z2.b, z3.b}",
        ),
        (
            0xc1a5_0820,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                indexed: false,
                index: 0,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            },
            "fmlal za.h[w8, 0:1, vgx4], {z0.b - z3.b}, {z4.b - z7.b}",
        ),
        (
            0xc1c2_0c08,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 1,
                multi: false,
                indexed: true,
                index: 7,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmlal za.h[w8, 0:1], z0.b, z2.b[7]",
        ),
        (
            0xc192_1c3c,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                indexed: true,
                index: 15,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fmlal za.h[w8, 0:1, vgx2], {z0.b, z1.b}, z2.b[15]",
        ),
        (
            0xc196_98a5,
            Op::Sme2WidenMac {
                op: Sme2WidenMacOp::Fmlal8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                indexed: true,
                index: 9,
                rv: 8,
                off: 2,
                zn: 4,
                zm: 6,
            },
            "fmlal za.h[w8, 2:3, vgx4], {z4.b - z7.b}, z6.b[9]",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "FP8 multiply word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
    for word in [0xc132_0c08u32, 0xc192_1020, 0xc1c2_0418] {
        assert_eq!(
            decode(word, 0x1000, &Persona::MAX).op,
            Op::Unallocated,
            "remainder word {word:#010x}"
        );
    }
}

/// Spec-pinned FEAT_SME2 dot-product rows that binutils 2.42 cannot assemble.
///
/// The FP8 FDOT pair and a set of field-variant integer/FP/BFloat16 words come from the
/// Arm ARM 2025-12 tables and clang 18.1.3; each row pins the decoded Op and the
/// architectural disassembly spelling. The indexed rows cover the by-element integer dot
/// products in both the horizontal and vertical families and the by-element FDOT/BFDOT and
/// FP8 FDOT classes; the reserved field combinations are asserted to stay unallocated.
#[test]
fn sme2_dot_product_spec_rows_decode() {
    let rows: Vec<(u32, Op, &'static str)> = vec![
        (
            0xc122_1008,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fdot za.h[w8, 0, vgx2], {z0.b, z1.b}, z2.b",
        ),
        (
            0xc132_1008,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fdot za.h[w8, 0, vgx4], {z0.b - z3.b}, z2.b",
        ),
        (
            0xc1a2_1020,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fdot za.h[w8, 0, vgx2], {z0.b, z1.b}, {z2.b, z3.b}",
        ),
        (
            0xc1a5_1020,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            },
            "fdot za.h[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}",
        ),
        (
            0xc122_1018,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b",
        ),
        (
            0xc132_1018,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fdot za.s[w8, 0, vgx4], {z0.b - z3.b}, z2.b",
        ),
        (
            0xc1a2_1030,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
            },
            "fdot za.s[w8, 0, vgx2], {z0.b, z1.b}, {z2.b, z3.b}",
        ),
        (
            0xc1a5_1030,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            },
            "fdot za.s[w8, 0, vgx4], {z0.b - z3.b}, {z4.b - z7.b}",
        ),
        (
            0xc126_308b,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                multi: false,
                rv: 9,
                off: 3,
                zn: 4,
                zm: 6,
            },
            "fdot za.h[w9, 3, vgx2], {z4.b, z5.b}, z6.b",
        ),
        (
            0xc1b5_5135,
            Op::Sme2Dot {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                multi: true,
                rv: 10,
                off: 5,
                zn: 8,
                zm: 20,
            },
            "fdot za.s[w10, 5, vgx4], {z8.b - z11.b}, {z20.b - z23.b}",
        ),
        (
            0xc13f_7397,
            Op::Sme2Dot {
                op: Sme2DotOp::Bf,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                multi: false,
                rv: 11,
                off: 7,
                zn: 28,
                zm: 15,
            },
            "bfdot za.s[w11, 7, vgx4], {z28.h - z31.h}, z15.h",
        ),
        (
            0xc126_3082,
            Op::Sme2Dot {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                multi: false,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 6,
            },
            "fdot za.s[w9, 2, vgx2], {z4.h, z5.h}, z6.h",
        ),
        (
            0xc1e5_1400,
            Op::Sme2Dot {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                multi: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 4,
            },
            "sdot za.d[w8, 0, vgx4], {z0.h - z3.h}, {z4.h - z7.h}",
        ),
        // By-element (indexed) integer dot products: the horizontal SDOT/UDOT/SUDOT/USDOT
        // classes and the vertical SVDOT/UVDOT/SUVDOT/USVDOT families, with VGx2/VGx4,
        // every index value and the FEAT_SME_I16I64 .H-to-.D class. Words assembled with
        // clang 18.1.3; the Arm ARM 2025-12 diagrams agree with the field placement.
        (
            0xc156_1c20,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 6,
                index: 3,
            },
            "sdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z6.b[3]",
        ),
        (
            0xc156_9420,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 6,
                index: 1,
            },
            "sdot za.s[w8, 0, vgx4], {z0.b - z3.b}, z6.b[1]",
        ),
        (
            0xc156_1830,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 6,
                index: 2,
            },
            "udot za.s[w8, 0, vgx2], {z0.b, z1.b}, z6.b[2]",
        ),
        (
            0xc156_1c38,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::SU,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 6,
                index: 3,
            },
            "sudot za.s[w8, 0, vgx2], {z0.b, z1.b}, z6.b[3]",
        ),
        (
            0xc156_1028,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::US,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 6,
                index: 0,
            },
            "usdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z6.b[0]",
        ),
        (
            0xc15e_f9bf,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::SU,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: false,
                rv: 11,
                off: 7,
                zn: 12,
                zm: 14,
                index: 2,
            },
            "sudot za.s[w11, 7, vgx4], {z12.b - z15.b}, z14.b[2]",
        ),
        (
            0xc152_1c29,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::US,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 1,
                zn: 0,
                zm: 2,
                index: 3,
            },
            "usdot za.s[w8, 1, vgx2], {z0.b, z1.b}, z2.b[3]",
        ),
        (
            0xc156_3c86,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                vertical: false,
                rv: 9,
                off: 6,
                zn: 4,
                zm: 6,
                index: 3,
            },
            "sdot za.s[w9, 6, vgx2], {z4.h, z5.h}, z6.h[3]",
        ),
        (
            0xc15a_dd14,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                vertical: false,
                rv: 10,
                off: 4,
                zn: 8,
                zm: 10,
                index: 3,
            },
            "udot za.s[w10, 4, vgx4], {z8.h - z11.h}, z10.h[3]",
        ),
        (
            0xc152_1413,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 3,
                zn: 0,
                zm: 2,
                index: 1,
            },
            "udot za.s[w8, 3, vgx2], {z0.h, z1.h}, z2.h[1]",
        ),
        (
            0xc1d6_2489,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 2,
                vertical: false,
                rv: 9,
                off: 1,
                zn: 4,
                zm: 6,
                index: 1,
            },
            "sdot za.d[w9, 1, vgx2], {z4.h, z5.h}, z6.h[1]",
        ),
        (
            0xc1d6_a48f,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                vertical: false,
                rv: 9,
                off: 7,
                zn: 4,
                zm: 6,
                index: 1,
            },
            "sdot za.d[w9, 7, vgx4], {z4.h - z7.h}, z6.h[1]",
        ),
        (
            0xc156_8822,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: true,
                rv: 8,
                off: 2,
                zn: 0,
                zm: 6,
                index: 2,
            },
            "svdot za.s[w8, 2, vgx4], {z0.b - z3.b}, z6.b[2]",
        ),
        (
            0xc156_a4b3,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: true,
                rv: 9,
                off: 3,
                zn: 4,
                zm: 6,
                index: 1,
            },
            "uvdot za.s[w9, 3, vgx4], {z4.b - z7.b}, z6.b[1]",
        ),
        (
            0xc15a_c93d,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::SU,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: true,
                rv: 10,
                off: 5,
                zn: 8,
                zm: 10,
                index: 2,
            },
            "suvdot za.s[w10, 5, vgx4], {z8.b - z11.b}, z10.b[2]",
        ),
        (
            0xc15e_edaf,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::US,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: true,
                rv: 11,
                off: 7,
                zn: 12,
                zm: 14,
                index: 3,
            },
            "usvdot za.s[w11, 7, vgx4], {z12.b - z15.b}, z14.b[3]",
        ),
        (
            0xc156_8438,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::SU,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 6,
                index: 1,
            },
            "suvdot za.s[w8, 0, vgx4], {z0.b - z3.b}, z6.b[1]",
        ),
        (
            0xc156_8c2b,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::US,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: true,
                rv: 8,
                off: 3,
                zn: 0,
                zm: 6,
                index: 3,
            },
            "usvdot za.s[w8, 3, vgx4], {z0.b - z3.b}, z6.b[3]",
        ),
        (
            0xc156_0431,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::U,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                vertical: true,
                rv: 8,
                off: 1,
                zn: 0,
                zm: 6,
                index: 1,
            },
            "uvdot za.s[w8, 1, vgx2], {z0.h, z1.h}, z6.h[1]",
        ),
        (
            0xc152_0020,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                vertical: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "svdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]",
        ),
        (
            0xc1d6_8c08,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::S,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                vertical: true,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 6,
                index: 1,
            },
            "svdot za.d[w8, 0, vgx4], {z0.h - z3.h}, z6.h[1]",
        ),
        (
            0xc1d6_ac9e,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::U,
                dest: SveSize::D,
                src: SveSize::H,
                nreg: 4,
                vertical: true,
                rv: 9,
                off: 6,
                zn: 4,
                zm: 6,
                index: 1,
            },
            "uvdot za.d[w9, 6, vgx4], {z4.h - z7.h}, z6.h[1]",
        ),
        // By-element (indexed) FDOT/BFDOT and the FEAT_SME_F8F16/F8F32 FP8 FDOT classes.
        // The FDOT/BFDOT words are binutils 2.42 output and also appear in the assembled
        // matrix; the FP8 words are clang 18.1.3 output and the Arm ARM 2025-12 diagrams
        // agree with the field placement (bits 23:20, bit 15, bit 12, the index split and
        // the VGx4 Zn field).
        (
            0xc152_1008,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "fdot za.s[w8, 0, vgx2], {z0.h, z1.h}, z2.h[0]",
        ),
        (
            0xc15e_fd8f,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                vertical: false,
                rv: 11,
                off: 7,
                zn: 12,
                zm: 14,
                index: 3,
            },
            "fdot za.s[w11, 7, vgx4], {z12.h - z15.h}, z14.h[3]",
        ),
        (
            0xc156_349a,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::Bf,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 2,
                vertical: false,
                rv: 9,
                off: 2,
                zn: 4,
                zm: 6,
                index: 1,
            },
            "bfdot za.s[w9, 2, vgx2], {z4.h, z5.h}, z6.h[1]",
        ),
        (
            0xc15f_db9d,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::Bf,
                dest: SveSize::S,
                src: SveSize::H,
                nreg: 4,
                vertical: false,
                rv: 10,
                off: 5,
                zn: 28,
                zm: 15,
                index: 2,
            },
            "bfdot za.s[w10, 5, vgx4], {z28.h - z31.h}, z15.h[2]",
        ),
        // FDOT (2-way, FP8 to FP16): the three-bit index is i3h (bits 11:10) with i3l (bit 3).
        (
            0xc1d2_0420,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 2,
            },
            "fdot za.h[w8, 0, vgx2], {z0.b, z1.b}, z2.b[2]",
        ),
        (
            0xc1df_2cab,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 9,
                off: 3,
                zn: 4,
                zm: 15,
                index: 7,
            },
            "fdot za.h[w9, 3, vgx2], {z4.b, z5.b}, z15.b[7]",
        ),
        (
            0xc112_9040,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "fdot za.h[w8, 0, vgx4], {z0.b - z3.b}, z2.b[0]",
        ),
        (
            0xc11f_f9cf,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::H,
                src: SveSize::B,
                nreg: 4,
                vertical: false,
                rv: 11,
                off: 7,
                zn: 12,
                zm: 15,
                index: 5,
            },
            "fdot za.h[w11, 7, vgx4], {z12.b - z15.b}, z15.b[5]",
        ),
        // FDOT (4-way, FP8 to FP32): the two-bit index is bits 11:10.
        (
            0xc152_0038,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 0,
            },
            "fdot za.s[w8, 0, vgx2], {z0.b, z1.b}, z2.b[0]",
        ),
        (
            0xc15f_4fbd,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 2,
                vertical: false,
                rv: 10,
                off: 5,
                zn: 28,
                zm: 15,
                index: 3,
            },
            "fdot za.s[w10, 5, vgx2], {z28.b, z29.b}, z15.b[3]",
        ),
        (
            0xc152_8408,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: false,
                rv: 8,
                off: 0,
                zn: 0,
                zm: 2,
                index: 1,
            },
            "fdot za.s[w8, 0, vgx4], {z0.b - z3.b}, z2.b[1]",
        ),
        (
            0xc15f_ed8f,
            Op::Sme2DotIndexed {
                op: Sme2DotOp::F8,
                dest: SveSize::S,
                src: SveSize::B,
                nreg: 4,
                vertical: false,
                rv: 11,
                off: 7,
                zn: 12,
                zm: 15,
                index: 3,
            },
            "fdot za.s[w11, 7, vgx4], {z12.b - z15.b}, z15.b[3]",
        ),
    ];
    for (word, expected, text) in rows {
        let inst = decode(word, 0x1000, &Persona::MAX);
        assert_eq!(inst.op, expected, "dot word {word:#010x}");
        let mut out = String::new();
        rox_a64::disasm::write_inst(&inst, &mut out).unwrap();
        assert_eq!(out, text, "disassembly of {word:#010x}");
    }
    // The reserved field combinations stay outside the allocation: a VGx4 half/bf16 or
    // FP8-to-FP32 group with bit 6 set and an FP8-to-FP16 VGx2 word with bit 4 set.
    for word in [0xc150_9048u32, 0xc1d0_0030] {
        assert_eq!(
            decode(word, 0x1000, &Persona::MAX).op,
            Op::Unallocated,
            "reserved indexed FP dot word {word:#010x}"
        );
    }
}
