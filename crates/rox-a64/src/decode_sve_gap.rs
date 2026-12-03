//! FEAT_SVE encodings the family decoders in `decode.rs` leave unallocated: the indexed
//! floating-point multiplies, the unsigned and wide-element compares, the full gather/scatter
//! address space, CLAST/LAST, CPY from a scalar, the unpacks, the saturating add/sub and
//! increment forms, the reversed predicated forms, the remaining predicate logical forms,
//! ADR and INSR.
//!
//! glibc's libmvec SVE variants and GCC/LLVM SVE auto-vectorisation use all of these, so a
//! guest on an SVE persona hit SIGILL in vectorised code without them. The decoder runs after
//! every other SVE family, so it cannot shadow an existing decode.

use crate::decode::{bits, make};
use crate::{
    Inst, Op, Reg, SveCmpUKind, SveCmpWideCond, SveFpBinaryOp, SveFpIndexedOp, SveGatherMode,
    SveLastDest, SvePattern, SvePredLogicOp, SvePredPermuteKind, SveRevOp, SveSatOp, SveSize,
};

#[inline]
fn r0(word: u32) -> Reg {
    (word & 0x1f) as Reg
}

#[inline]
fn r5(word: u32) -> Reg {
    ((word >> 5) & 0x1f) as Reg
}

#[inline]
fn r16(word: u32) -> Reg {
    ((word >> 16) & 0x1f) as Reg
}

#[inline]
fn pg3(word: u32) -> Reg {
    ((word >> 10) & 7) as Reg
}

#[inline]
fn size22(word: u32) -> SveSize {
    SveSize::from_bits(bits(word, 23, 22))
}

pub(crate) fn decode_sve_gap(word: u32, addr: u64) -> Option<Inst> {
    let op = fp_indexed(word)
        .or_else(|| fp_reversed(word))
        .or_else(|| compares(word))
        .or_else(|| gather(word))
        .or_else(|| last_and_cpy(word))
        .or_else(|| int_misc(word))
        .or_else(|| pred_logic(word))
        .or_else(|| sat_incdec(word))
        .or_else(|| ld1r(word))
        .or_else(|| pred_permute(word))
        .or_else(|| misc2(word))?;
    Some(make(word, addr, op))
}

/// `FMLA/FMLS/FMUL (indexed)`: `01100100 size:i Zm 0000 o op Zn Zd`.
fn fp_indexed(word: u32) -> Option<Op> {
    if word & 0xFF20_0000 != 0x6420_0000 {
        return None;
    }
    let op = match bits(word, 15, 10) {
        0b000000 => SveFpIndexedOp::Mla,
        0b000001 => SveFpIndexedOp::Mls,
        0b001000 => SveFpIndexedOp::Mul,
        _ => return None,
    };
    let (size, index, zm) = match bits(word, 23, 22) {
        0 | 1 => (
            SveSize::H,
            (bits(word, 22, 22) << 2) | bits(word, 20, 19),
            bits(word, 18, 16),
        ),
        2 => (SveSize::S, bits(word, 20, 19), bits(word, 18, 16)),
        _ => (SveSize::D, bits(word, 20, 20), bits(word, 19, 16)),
    };
    Some(Op::SveFpIndexed {
        zd: r0(word),
        zn: r5(word),
        zm: zm as Reg,
        index: index as u8,
        size,
        op,
    })
}

/// Predicated `FSUBR` and `FDIVR`.
fn fp_reversed(word: u32) -> Option<Op> {
    let op = match word & 0xFF3F_E000 {
        0x6503_8000 => SveFpBinaryOp::SubR,
        0x650C_8000 => SveFpBinaryOp::DivR,
        _ => return None,
    };
    if bits(word, 23, 22) == 0 {
        return None;
    }
    Some(Op::SveFpBinary {
        zdn: r0(word),
        pg: pg3(word),
        zm: r5(word),
        size: size22(word),
        op,
    })
}

/// The unsigned vector compares, the wide-element compares and the unsigned immediate
/// compares.
fn compares(word: u32) -> Option<Op> {
    let pd = (word & 0xf) as Reg;
    let ne = word & 0x10 != 0;
    if word & 0xFF20_0000 == 0x2400_0000 {
        let size = size22(word);
        let op = bits(word, 15, 13);
        if op == 0b000 {
            return Some(Op::SveCmpU {
                pd,
                pg: pg3(word),
                zn: r5(word),
                zm: r16(word),
                size,
                kind: if ne { SveCmpUKind::Hi } else { SveCmpUKind::Hs },
            });
        }
        let cond = match (op, ne) {
            (0b001, false) => SveCmpWideCond::Eq,
            (0b001, true) => SveCmpWideCond::Ne,
            (0b010, false) => SveCmpWideCond::Ge,
            (0b010, true) => SveCmpWideCond::Gt,
            (0b011, false) => SveCmpWideCond::Lt,
            (0b011, true) => SveCmpWideCond::Le,
            (0b110, false) => SveCmpWideCond::Hs,
            (0b110, true) => SveCmpWideCond::Hi,
            (0b111, false) => SveCmpWideCond::Lo,
            (0b111, true) => SveCmpWideCond::Ls,
            _ => return None,
        };
        if size == SveSize::D {
            return None;
        }
        return Some(Op::SveCmpWide {
            pd,
            pg: pg3(word),
            zn: r5(word),
            zm: r16(word),
            size,
            cond,
        });
    }
    if word & 0xFF20_0000 == 0x2420_0000 {
        let kind = match (word & 0x2000 != 0, ne) {
            (false, false) => SveCmpUKind::Hs,
            (false, true) => SveCmpUKind::Hi,
            (true, false) => SveCmpUKind::Lo,
            (true, true) => SveCmpUKind::Ls,
        };
        return Some(Op::SveCmpUImm {
            pd,
            pg: pg3(word),
            zn: r5(word),
            imm: bits(word, 20, 14) as u8,
            size: size22(word),
            kind,
        });
    }
    None
}

/// Gathers (`0x84`/`0xC4` groups), scatters (`0xE4` group) and the gather prefetches.
fn gather(word: u32) -> Option<Op> {
    let msz = bits(word, 24, 23);
    let msize = SveSize::from_bits(msz);
    let zt = r0(word);
    let pg = pg3(word);
    let rn = r5(word);
    let zm = r16(word);
    let b22 = word & (1 << 22) != 0;
    let b21 = word & (1 << 21) != 0;
    let b15 = word & (1 << 15) != 0;
    let b14 = word & (1 << 14) != 0;
    let b13 = word & (1 << 13) != 0;
    let load = |esize: SveSize, mode: SveGatherMode, scaled: bool, imm: u8| -> Option<Op> {
        // U = bit 14 (unsigned when set), ff = bit 13.
        let signed = !b14;
        if signed && msize.bytes() >= esize.bytes() {
            return None;
        }
        if msize.bytes() > esize.bytes() {
            return None;
        }
        Some(Op::SveGatherExt {
            zt,
            pg,
            rn,
            zm,
            imm,
            mode,
            scaled,
            msize,
            esize,
            store: false,
            signed,
            first_fault: b13,
        })
    };
    let nop_prefetch = word & 0x10 == 0;
    match word >> 25 {
        // 32-bit gathers: 1000010.
        0b100_0010 => {
            if !b15 {
                if msz == 0 && b21 {
                    // PRF* (scalar plus 32-bit scaled offsets).
                    return nop_prefetch.then_some(Op::Nop);
                }
                let mode = if b22 {
                    SveGatherMode::Sxtw
                } else {
                    SveGatherMode::Uxtw
                };
                return load(SveSize::S, mode, b21, 0);
            }
            // bit 15 set: vector plus immediate (bits 22:21 = 01) or the prefetch form
            // (bits 22:21 = 00, 15:13 = 111).
            match (b22, b21) {
                (false, true) => load(
                    SveSize::S,
                    SveGatherMode::VecImm,
                    false,
                    bits(word, 20, 16) as u8,
                ),
                (false, false) if b14 && b13 => nop_prefetch.then_some(Op::Nop),
                _ => None,
            }
        }
        // 64-bit gathers: 1100010.
        0b110_0010 => {
            if msz == 0 && b21 && (!b15 || b22) {
                // PRF* (scalar plus 64-bit scaled / unpacked 32-bit scaled offsets).
                return nop_prefetch.then_some(Op::Nop);
            }
            if !b15 {
                let mode = if b22 {
                    SveGatherMode::Sxtw
                } else {
                    SveGatherMode::Uxtw
                };
                return load(SveSize::D, mode, b21, 0);
            }
            match (b22, b21) {
                (true, scaled) => load(SveSize::D, SveGatherMode::Off64, scaled, 0),
                (false, true) => load(
                    SveSize::D,
                    SveGatherMode::VecImm,
                    false,
                    bits(word, 20, 16) as u8,
                ),
                (false, false) if b14 && b13 => nop_prefetch.then_some(Op::Nop),
                _ => None,
            }
        }
        // Scatters: 1110010.
        0b111_0010 => {
            let store =
                |esize: SveSize, mode: SveGatherMode, scaled: bool, imm: u8| -> Option<Op> {
                    if msize.bytes() > esize.bytes() || (scaled && msz == 0) {
                        return None;
                    }
                    Some(Op::SveGatherExt {
                        zt,
                        pg,
                        rn,
                        zm,
                        imm,
                        mode,
                        scaled,
                        msize,
                        esize,
                        store: true,
                        signed: false,
                        first_fault: false,
                    })
                };
            if b15 && !b14 && b13 {
                // 101: 64-bit offsets (bit 22 clear) or vector plus immediate.
                return if !b22 {
                    store(SveSize::D, SveGatherMode::Off64, b21, 0)
                } else {
                    let esize = if b21 { SveSize::S } else { SveSize::D };
                    store(
                        esize,
                        SveGatherMode::VecImm,
                        false,
                        bits(word, 20, 16) as u8,
                    )
                };
            }
            if b15 && !b13 {
                let mode = if b14 {
                    SveGatherMode::Sxtw
                } else {
                    SveGatherMode::Uxtw
                };
                let esize = if b22 { SveSize::S } else { SveSize::D };
                return store(esize, mode, b21, 0);
            }
            None
        }
        _ => None,
    }
}

/// CLASTA/CLASTB, LASTA/LASTB and CPY from a scalar register.
fn last_and_cpy(word: u32) -> Option<Op> {
    if word & 0xFF00_0000 != 0x0500_0000 {
        return None;
    }
    let size = size22(word);
    let after = word & 0x0001_0000 == 0;
    let pg = pg3(word);
    let last = |conditional: bool, dest: SveLastDest| Op::SveLast {
        rd: r0(word),
        pg,
        zn: r5(word),
        size,
        after,
        conditional,
        dest,
    };
    match word & 0xFF3E_E000 {
        0x0528_8000 => return Some(last(true, SveLastDest::Vector)),
        0x052A_8000 => return Some(last(true, SveLastDest::Simd)),
        0x0530_A000 => return Some(last(true, SveLastDest::Gpr)),
        0x0520_A000 => return Some(last(false, SveLastDest::Gpr)),
        0x0522_8000 => return Some(last(false, SveLastDest::Simd)),
        _ => {}
    }
    let cpy = |simd: bool| Op::SveCpyScalar {
        zd: r0(word),
        pg,
        rn: r5(word),
        size,
        simd,
    };
    match word & 0xFF3F_E000 {
        0x0520_8000 => Some(cpy(true)),
        0x0528_A000 => Some(cpy(false)),
        _ => None,
    }
}

/// Unpacks, saturating add/sub, reversed predicated forms, MSB, ADR and INSR.
fn int_misc(word: u32) -> Option<Op> {
    let size = size22(word);
    let size_bits = bits(word, 23, 22);
    // SUNPKLO/SUNPKHI/UUNPKLO/UUNPKHI: 00000101 size 1100 U H 001110 Zn Zd.
    if word & 0xFF3C_FC00 == 0x0530_3800 && size_bits != 0 {
        return Some(Op::SveUnpack {
            zd: r0(word),
            zn: r5(word),
            size,
            unsigned: word & 0x0002_0000 != 0,
            high: word & 0x0001_0000 != 0,
        });
    }
    // INSR Zdn.T, Rm / Vm.
    match word & 0xFF3F_FC00 {
        0x0524_3800 => {
            return Some(Op::SveInsr {
                zdn: r0(word),
                rm: r5(word),
                size,
                simd: false,
            });
        }
        0x0534_3800 => {
            return Some(Op::SveInsr {
                zdn: r0(word),
                rm: r5(word),
                size,
                simd: true,
            });
        }
        _ => {}
    }
    let sat = |opc: u32| match opc {
        0 => SveSatOp::Sqadd,
        1 => SveSatOp::Uqadd,
        2 => SveSatOp::Sqsub,
        _ => SveSatOp::Uqsub,
    };
    // Unpredicated saturating vectors: 00000100 size 1 Zm 0001 opc Zn Zd.
    if word & 0xFF20_F000 == 0x0420_1000 {
        return Some(Op::SveSatArith {
            zd: r0(word),
            zn: r5(word),
            zm: r16(word),
            size,
            op: sat(bits(word, 11, 10)),
        });
    }
    // Saturating immediates: 00100101 size 1001 opc 11 sh imm8 Zdn.
    if word & 0xFF3C_C000 == 0x2524_C000 {
        let sh = word & 0x2000 != 0;
        if sh && size_bits == 0 {
            return None;
        }
        let imm = bits(word, 12, 5) as u16;
        return Some(Op::SveSatImm {
            zdn: r0(word),
            imm: if sh { imm << 8 } else { imm },
            size,
            op: sat(bits(word, 17, 16)),
        });
    }
    let rev = |op: SveRevOp| Op::SvePredRev {
        zdn: r0(word),
        pg: pg3(word),
        zm: r5(word),
        za: 0,
        size,
        op,
    };
    // SUBR Zdn.T, Zdn.T, #imm{, LSL #8}: 00100101 size 100011 11 sh imm8 Zdn.
    if word & 0xFF3F_C000 == 0x2523_C000 {
        let sh = word & 0x2000 != 0;
        if sh && size_bits == 0 {
            return None;
        }
        let imm = bits(word, 12, 5) as u16;
        return Some(Op::SveSatImm {
            zdn: r0(word),
            imm: if sh { imm << 8 } else { imm },
            size,
            op: SveSatOp::Subr,
        });
    }
    // Unpredicated wide shifts: 00000100 size 1 Zm 1000 opc Zn Zd.
    if word & 0xFF20_F000 == 0x0420_8000 && size_bits != 3 {
        let op = match bits(word, 11, 10) {
            0 => SveRevOp::AsrWide,
            1 => SveRevOp::LsrWide,
            3 => SveRevOp::LslWide,
            _ => return None,
        };
        return Some(Op::SveShiftWide {
            zd: r0(word),
            zn: r5(word),
            zm: r16(word),
            size,
            op,
        });
    }
    match word & 0xFF3F_E000 {
        0x041B_0000 => return Some(rev(SveRevOp::Bic)),
        0x0412_0000 => return Some(rev(SveRevOp::Smulh)),
        0x0413_0000 => return Some(rev(SveRevOp::Umulh)),
        0x0418_8000 if size_bits != 3 => return Some(rev(SveRevOp::AsrWide)),
        0x0419_8000 if size_bits != 3 => return Some(rev(SveRevOp::LsrWide)),
        0x041B_8000 if size_bits != 3 => return Some(rev(SveRevOp::LslWide)),
        0x0403_0000 => return Some(rev(SveRevOp::Subr)),
        0x0414_8000 => return Some(rev(SveRevOp::Asrr)),
        0x0415_8000 => return Some(rev(SveRevOp::Lsrr)),
        0x0417_8000 => return Some(rev(SveRevOp::Lslr)),
        0x0416_0000 | 0x0417_0000 if size_bits >= 2 => {
            let op = if word & 0x0001_0000 != 0 {
                SveRevOp::Udivr
            } else {
                SveRevOp::Sdivr
            };
            return Some(rev(op));
        }
        _ => {}
    }
    // MSB Zdn.T, Pg/M, Zm.T, Za.T: 00000100 size 0 Zm 111 Pg Za Zdn.
    if word & 0xFF20_E000 == 0x0400_E000 {
        return Some(Op::SvePredRev {
            zdn: r0(word),
            pg: pg3(word),
            zm: r16(word),
            za: r5(word),
            size,
            op: SveRevOp::Msb,
        });
    }
    // ADR: 00000100 opc 1 Zm 1010 msz Zn Zd.
    if word & 0xFF20_F000 == 0x0420_A000 {
        let (size, extend) = match bits(word, 23, 22) {
            0 => (SveSize::D, Some(true)),
            1 => (SveSize::D, Some(false)),
            2 => (SveSize::S, None),
            _ => (SveSize::D, None),
        };
        return Some(Op::SveAdr {
            zd: r0(word),
            zn: r5(word),
            zm: r16(word),
            size,
            extend,
            shift: bits(word, 11, 10) as u8,
        });
    }
    None
}

/// `NAND/NOR` and the flag-setting predicate logical forms:
/// `00100101 op S 00 Pm 01 Pg o2 Pn o3 Pd`.
fn pred_logic(word: u32) -> Option<Op> {
    if word & 0xFF30_C000 != 0x2500_4000 {
        return None;
    }
    let op_bit = word & (1 << 23) != 0;
    let s = word & (1 << 22) != 0;
    let o2 = word & (1 << 9) != 0;
    let o3 = word & (1 << 4) != 0;
    let op = match (op_bit, o2, o3) {
        (false, false, false) => SvePredLogicOp::And,
        (false, false, true) => SvePredLogicOp::Bic,
        (false, true, false) => SvePredLogicOp::Eor,
        (false, true, true) => return None, // SEL / unallocated
        (true, false, false) => SvePredLogicOp::Orr,
        (true, false, true) => SvePredLogicOp::Orn,
        (true, true, false) => SvePredLogicOp::Nor,
        (true, true, true) => SvePredLogicOp::Nand,
    };
    if !s && !matches!(op, SvePredLogicOp::Nor | SvePredLogicOp::Nand) {
        return None;
    }
    Some(Op::SvePredLogicExt {
        pd: (word & 0xf) as Reg,
        pg: ((word >> 10) & 0xf) as Reg,
        pn: ((word >> 5) & 0xf) as Reg,
        pm: ((word >> 16) & 0xf) as Reg,
        op,
        flags: s,
    })
}

/// `SQINC*/UQINC*/SQDEC*/UQDEC*`, scalar (`0x0420_F000`) and vector (`0x0420_C000`).
fn sat_incdec(word: u32) -> Option<Op> {
    let scalar = word & 0xFF20_F000 == 0x0420_F000;
    let vector = word & 0xFF30_F000 == 0x0420_C000 && bits(word, 23, 22) != 0;
    if !scalar && !vector {
        return None;
    }
    Some(Op::SveSatIncDec {
        rd: r0(word),
        size: size22(word),
        dec: word & 0x800 != 0,
        unsigned: word & 0x400 != 0,
        is_64: word & (1 << 20) != 0,
        vector,
        pattern: SvePattern::from_bits(bits(word, 9, 5) as u8),
        mul: bits(word, 19, 16) as u8 + 1,
    })
}

/// `LD1R*` (`1000010 dtypeh 1 imm6 1 dtypel Pg Rn Zt`) and `LD1RQ*` scalar plus scalar
/// (`1010010 msz 00 Rm 000 Pg Rn Zt`).
fn ld1r(word: u32) -> Option<Op> {
    if word & 0xFE40_8000 == 0x8440_8000 {
        let dtype = (bits(word, 24, 23) << 2) | bits(word, 14, 13);
        let (msize, esize, signed) = match dtype {
            0b0000 => (SveSize::B, SveSize::B, false),
            0b0001 => (SveSize::B, SveSize::H, false),
            0b0010 => (SveSize::B, SveSize::S, false),
            0b0011 => (SveSize::B, SveSize::D, false),
            0b0100 => (SveSize::S, SveSize::D, true),
            0b0101 => (SveSize::H, SveSize::H, false),
            0b0110 => (SveSize::H, SveSize::S, false),
            0b0111 => (SveSize::H, SveSize::D, false),
            0b1000 => (SveSize::H, SveSize::D, true),
            0b1001 => (SveSize::H, SveSize::S, true),
            0b1010 => (SveSize::S, SveSize::S, false),
            0b1011 => (SveSize::S, SveSize::D, false),
            0b1100 => (SveSize::B, SveSize::D, true),
            0b1101 => (SveSize::B, SveSize::S, true),
            0b1110 => (SveSize::B, SveSize::H, true),
            _ => (SveSize::D, SveSize::D, false),
        };
        return Some(Op::SveLd1rExt {
            zt: r0(word),
            pg: pg3(word),
            rn: r5(word),
            rm: 31,
            imm: bits(word, 21, 16) as u8,
            msize,
            esize,
            signed,
            quad: false,
        });
    }
    if word & 0xFE60_E000 == 0xA400_0000 && r16(word) != 31 {
        let msize = SveSize::from_bits(bits(word, 24, 23));
        return Some(Op::SveLd1rExt {
            zt: r0(word),
            pg: pg3(word),
            rn: r5(word),
            rm: r16(word),
            imm: 0,
            msize,
            esize: msize,
            signed: false,
            quad: true,
        });
    }
    None
}

/// Sized predicate permutes, `REV Pd.T, Pn.T`, `PUNPKLO/PUNPKHI` and `BRKAS/BRKBS`.
fn pred_permute(word: u32) -> Option<Op> {
    let pd = (word & 0xf) as Reg;
    let pn = ((word >> 5) & 0xf) as Reg;
    let size = size22(word);
    // BRKAS/BRKBS: 00100101 B 1 010000 01 Pg 0 Pn 0 Pd.
    if word & 0xFF7F_C210 == 0x2550_4000 {
        return Some(Op::SveBrkFlags {
            pd,
            pg: ((word >> 10) & 0xf) as Reg,
            pn,
            pm: None,
            before: word & 0x0080_0000 != 0,
        });
    }
    // BRKPAS/BRKPBS: 00100101 0 1 00 Pm 11 Pg 0 Pn B Pd.
    if word & 0xFFF0_C200 == 0x2540_C000 {
        return Some(Op::SveBrkFlags {
            pd,
            pg: ((word >> 10) & 0xf) as Reg,
            pn,
            pm: Some(((word >> 16) & 0xf) as Reg),
            before: word & 0x10 != 0,
        });
    }
    // 00000101 size 10 Pm 010 opc H 0 Pn 0 Pd (ZIP/UZP/TRN), 00000101 size 110100 0100000 Pn
    // 0 Pd (REV) and 00000101 0011000 H 0100000 Pn 0 Pd (PUNPK*).
    if word & 0xFF30_E210 == 0x0520_4000 {
        let kind = match bits(word, 12, 10) {
            0 => SvePredPermuteKind::Zip1,
            1 => SvePredPermuteKind::Zip2,
            2 => SvePredPermuteKind::Uzp1,
            3 => SvePredPermuteKind::Uzp2,
            4 => SvePredPermuteKind::Trn1,
            5 => SvePredPermuteKind::Trn2,
            _ => return None,
        };
        return Some(Op::SvePredPermute {
            pd,
            pn,
            pm: ((word >> 16) & 0xf) as Reg,
            size,
            kind,
        });
    }
    if word & 0xFF3F_FE10 == 0x0534_4000 {
        return Some(Op::SvePredPermute {
            pd,
            pn,
            pm: 0,
            size,
            kind: SvePredPermuteKind::Rev,
        });
    }
    if word & 0xFFFE_FE10 == 0x0530_4000 {
        return Some(Op::SvePredPermute {
            pd,
            pn,
            pm: 0,
            size: SveSize::H,
            kind: if word & 0x0001_0000 != 0 {
                SvePredPermuteKind::PunpkHi
            } else {
                SvePredPermuteKind::PunpkLo
            },
        });
    }
    None
}

/// FADDV, destructive EXT, RDFFRS and the INCP/DECP family.
fn misc2(word: u32) -> Option<Op> {
    // FADDV Vd, Pg, Zn.T: 01100101 size 000000 001 Pg Zn Vd.
    if word & 0xFF3F_E000 == 0x6500_2000 && bits(word, 23, 22) != 0 {
        return Some(Op::SveFpReduce {
            vd: r0(word),
            pg: pg3(word),
            zn: r5(word),
            size: size22(word),
            op: crate::SveFpReduceOp::Add,
        });
    }
    // EXT Zdn.B, Zdn.B, Zm.B, #imm: 00000101 001 imm8h 000 imm8l Zm Zdn.
    if word & 0xFFE0_E000 == 0x0520_0000 {
        return Some(Op::SveExt {
            zdn: r0(word),
            zm: r5(word),
            imm: ((bits(word, 20, 16) << 3) | bits(word, 12, 10)) as u8,
        });
    }
    // RDFFRS Pd.B, Pg/Z: 0010010101011000 1111000 Pg 0 Pd.
    if word & 0xFFFF_FE10 == 0x2558_F000 {
        return Some(Op::SveRdffrs {
            pd: (word & 0xf) as Reg,
            pg: ((word >> 5) & 0xf) as Reg,
        });
    }
    // INCP/DECP: 00100101 size 101100 D 1000 S 00 Pm Rdn/Zdn (S set: scalar).
    if word & 0xFF3E_F600 == 0x252C_8000 {
        let vector = word & 0x800 == 0;
        if vector && bits(word, 23, 22) == 0 {
            return None;
        }
        return Some(Op::SveIncDecP {
            rd: r0(word),
            pm: ((word >> 5) & 0xf) as Reg,
            size: size22(word),
            dec: word & 0x0001_0000 != 0,
            sat: None,
            is_64: true,
            vector,
        });
    }
    // SQINCP/UQINCP/SQDECP/UQDECP: 00100101 size 1010 D U 1000 S sf 0 Pm Rdn/Zdn.
    if word & 0xFF3C_F200 == 0x2528_8000 {
        let vector = word & 0x800 == 0;
        let is_64 = word & 0x400 != 0;
        if vector && (is_64 || bits(word, 23, 22) == 0) {
            return None;
        }
        return Some(Op::SveIncDecP {
            rd: r0(word),
            pm: ((word >> 5) & 0xf) as Reg,
            size: size22(word),
            dec: word & 0x0002_0000 != 0,
            sat: Some(word & 0x0001_0000 != 0),
            is_64,
            vector,
        });
    }
    None
}
