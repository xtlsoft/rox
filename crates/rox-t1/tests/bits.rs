//! Differential coverage for the integer shift/count/reverse templates.
//!
//! `LSLV`/`LSRV`/`ASRV`/`RORV` and `CLZ`/`CLS`/`RBIT`/`REV16`/`REV32`/`REV64` were
//! whole-block refusals before their templates existed. Every case here runs the guest words on
//! T0 (the reference interpreter) and T1 and compares the whole register file, SP, PC, NZCV and
//! the guest memory image, so a template that disagrees on a single bit fails.
//!
//! Each case *stores* its result to its own data slot, so the memory comparison covers every
//! case in a batched program instead of only the last write to each register. The cases cover
//! the aliasing shapes a template can get wrong (destination equal to the shifted register, to
//! the count register, to both, and the zero register), every operand width, shift counts that
//! straddle the masking boundary (0, 31, 32, 63, 64) and a seeded register file so the
//! random-residue inputs are not all small.

mod common;

use common::{DATA_OFF, check_with_config};
use rox_a64::{CountOp, Op, Persona, ShiftType, decode};
use rox_state::CpuState;

const SEEDS: [u64; 3] = [0, 0xffff_ffff_ffff_ffff, 0x0123_4567_89ab_cdef];

fn setup(seed_index: usize) -> impl Fn(u64) -> CpuState {
    move |base| {
        let seed = SEEDS[seed_index];
        let mut state = CpuState::new();
        for reg in 0..29usize {
            state.x[reg] =
                seed ^ (reg as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (seed << (reg % 29));
        }
        // X29 points at the data area: every case stores its result into its own slot, so the
        // memory comparison sees each case and not just the final register file.
        state.x[29] = base.wrapping_add(DATA_OFF as u64);
        state
    }
}

const fn hlt() -> u32 {
    0xd440_0000
}

/// `MOVZ` at the requested width.
fn movz(sf: u32, rd: u32, imm16: u32) -> u32 {
    (sf << 31) | 0x5280_0000 | (imm16 << 5) | rd
}

/// `MOVN` at the requested width: the register becomes the bitwise inverse of the immediate.
fn movn(sf: u32, rd: u32, imm16: u32) -> u32 {
    (sf << 31) | 0x1280_0000 | (imm16 << 5) | rd
}

/// `MOV Xd, Xm` (the `ORR Xd, XZR, Xm` alias): funnel a result into a fixed register.
fn mov_reg(sf: u32, rd: u32, rm: u32) -> u32 {
    (sf << 31) | 0x2A00_0000 | (rm << 16) | (31 << 5) | rd
}

/// `STR X22, [X29, #slot * 8]`: store one case's result into its own data slot.
fn store_result(slot: u32) -> u32 {
    assert!(slot < 4096, "the unsigned-offset store field is 12 bits");
    0xF900_0000 | (slot << 10) | (29 << 5) | 22
}

/// `LSLV`/`LSRV`/`ASRV`/`RORV`.
fn var_shift(sf: u32, kind: ShiftType, rm: u32, rn: u32, rd: u32) -> u32 {
    let opcode = match kind {
        ShiftType::Lsl => 8u32,
        ShiftType::Lsr => 9,
        ShiftType::Asr => 10,
        ShiftType::Ror => 11,
    };
    (sf << 31) | 0x1AC0_0000 | (rm << 16) | (opcode << 10) | (rn << 5) | rd
}

/// The one-source count/reverse group.
fn count(sf: u32, op: CountOp, rn: u32, rd: u32) -> u32 {
    let opcode = match op {
        CountOp::Rbit => 0u32,
        CountOp::Rev16 => 1,
        CountOp::Rev32 => 2,
        CountOp::Rev64 => 3,
        CountOp::Clz => 4,
        CountOp::Cls => 5,
        // FEAT_CSSC.
        CountOp::Ctz => 6,
        CountOp::Cnt => 7,
        CountOp::Abs => 8,
    };
    (sf << 31) | 0x5AC0_0000 | (opcode << 10) | (rn << 5) | rd
}

/// FEAT_CSSC `SMAX/UMAX/SMIN/UMIN` (op 0..=3 in that encoding order), register form.
fn min_max(sf: u32, op: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31) | 0x1AC0_6000 | (rm << 16) | (op << 10) | (rn << 5) | rd
}

/// FEAT_CSSC `SMAX/UMAX/SMIN/UMIN` immediate form.
fn min_max_imm(sf: u32, op: u32, imm8: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31) | 0x11C0_0000 | (op << 18) | (imm8 << 10) | (rn << 5) | rd
}

/// `ADDS Xd, Xn, Xm` (shifted register): a flag producer.
fn adds(sf: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31) | 0x2B00_0000 | (rm << 16) | (rn << 5) | rd
}

/// `CSEL` on `EQ`: a flag consumer, which keeps NZCV live across the template.
fn csel_eq(sf: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31) | 0x1A80_0000 | (rm << 16) | (rn << 5) | rd
}

/// Decode one word and return its operation.
fn op_of(word: u32) -> Op {
    decode(word, 0x1000, &Persona::baseline()).op
}

/// The encoders above produce exactly the operations the tests believe they do.
#[test]
fn encodings_decode_as_expected() {
    for sf in [0u32, 1] {
        for (kind, expected) in [
            (ShiftType::Lsl, "LSLV"),
            (ShiftType::Lsr, "LSRV"),
            (ShiftType::Asr, "ASRV"),
            (ShiftType::Ror, "RORV"),
        ] {
            match op_of(var_shift(sf, kind, 3, 4, 5)) {
                Op::VarShift {
                    rd,
                    rn,
                    rm,
                    kind: decoded,
                    is_64,
                } => {
                    assert_eq!((rd, rn, rm), (5, 4, 3), "{expected}: operands");
                    assert_eq!(decoded, kind, "{expected}: shift kind");
                    assert_eq!(is_64, sf == 1, "{expected}: width");
                }
                other => panic!("{expected}: decoded {other:?}"),
            }
        }
        for (op, expected) in [
            (CountOp::Rbit, "RBIT"),
            (CountOp::Rev16, "REV16"),
            (CountOp::Rev32, "REV32"),
            (CountOp::Clz, "CLZ"),
            (CountOp::Cls, "CLS"),
        ] {
            match op_of(count(sf, op, 4, 5)) {
                Op::Count {
                    rd,
                    rn,
                    op: decoded,
                    is_64,
                } => {
                    assert_eq!((rd, rn), (5, 4), "{expected}: operands");
                    assert_eq!(decoded, op, "{expected}: operation");
                    assert_eq!(is_64, sf == 1, "{expected}: width");
                }
                other => panic!("{expected}: decoded {other:?}"),
            }
        }
    }
    // REV64 exists only in the 64-bit encoding.
    assert!(matches!(
        op_of(count(1, CountOp::Rev64, 4, 5)),
        Op::Count {
            op: CountOp::Rev64,
            is_64: true,
            ..
        }
    ));
    assert!(matches!(op_of(adds(1, 2, 1, 5)), Op::AddSubReg { .. }));
    assert!(matches!(op_of(csel_eq(1, 2, 1, 6)), Op::CondSelect { .. }));
    assert!(matches!(op_of(mov_reg(1, 22, 20)), Op::LogicalReg { .. }));
    assert!(matches!(
        op_of(store_result(3)),
        Op::LoadStore { size: 8, .. }
    ));
}

/// Every shift kind, at both widths, over the register-aliasing shapes and count edge cases.
#[test]
fn var_shift_matches_t0() {
    const SOURCES: [u16; 6] = [0x0000, 0x0001, 0x8000, 0xffff, 0x7fff, 0x1234];
    const COUNTS: [u16; 12] = [0, 1, 2, 15, 16, 31, 32, 33, 63, 64, 65, 255];
    // (rn, rm, rd): plain, destination aliases each source, the zero register, and the count
    // register aliasing the destination.
    const SHAPES: [(u32, u32, u32); 8] = [
        (20, 21, 22),
        (20, 21, 20),
        (20, 21, 21),
        (20, 21, 23),
        (21, 20, 21),
        (20, 21, 31),
        (31, 21, 22),
        (20, 21, 20),
    ];
    for seed_index in 0..SEEDS.len() {
        let mut cases: Vec<Vec<u32>> = Vec::new();
        for sf in [0u32, 1] {
            for kind in [
                ShiftType::Lsl,
                ShiftType::Lsr,
                ShiftType::Asr,
                ShiftType::Ror,
            ] {
                for source in SOURCES {
                    for count in COUNTS {
                        for (rn, rm, rd) in SHAPES {
                            let mut case = vec![
                                movz(sf, rn, u32::from(source)),
                                movz(sf, rm, u32::from(count)),
                                var_shift(sf, kind, rm, rn, rd),
                            ];
                            if rd != 22 {
                                case.push(mov_reg(sf, 22, rd));
                            }
                            cases.push(case);
                        }
                    }
                }
                // All-ones operands, and a count register that holds the seed residue.
                for (rn, rm, rd) in SHAPES {
                    let mut case = vec![
                        movn(sf, rn, 0),
                        movn(sf, rm, 0),
                        var_shift(sf, kind, rm, rn, rd),
                    ];
                    if rd != 22 {
                        case.push(mov_reg(sf, 22, rd));
                    }
                    cases.push(case);
                    cases.push(vec![var_shift(sf, kind, rm, rn, 22)]);
                }
            }
        }
        run_chunks("var_shift", cases, seed_index);
    }
}

/// Every count/reverse form, at both widths, over the aliasing shapes and value edge cases.
#[test]
fn count_matches_t0() {
    const VALUES: [u16; 9] = [0, 1, 2, 0x000f, 0x00ff, 0x8000, 0xffff, 0x7fff, 0x0100];
    // (rn, rd): plain, destination aliases the source, the zero register, and two seed slots.
    const SHAPES: [(u32, u32); 6] = [(20, 22), (20, 20), (21, 23), (20, 31), (21, 22), (25, 22)];
    for seed_index in 0..SEEDS.len() {
        let mut cases: Vec<Vec<u32>> = Vec::new();
        for sf in [0u32, 1] {
            for op in [
                CountOp::Clz,
                CountOp::Cls,
                CountOp::Rbit,
                CountOp::Rev16,
                CountOp::Rev32,
                CountOp::Rev64,
                CountOp::Ctz,
                CountOp::Cnt,
                CountOp::Abs,
            ] {
                // REV64 only exists in the 64-bit encoding.
                if op == CountOp::Rev64 && sf == 0 {
                    continue;
                }
                for value in VALUES {
                    for (rn, rd) in SHAPES {
                        let mut case = vec![movz(sf, rn, u32::from(value)), count(sf, op, rn, rd)];
                        if rd != 22 {
                            case.push(mov_reg(sf, 22, rd));
                        }
                        cases.push(case);
                    }
                }
                for (rn, rd) in SHAPES {
                    let mut case = vec![movn(sf, rn, 0), count(sf, op, rn, rd)];
                    if rd != 22 {
                        case.push(mov_reg(sf, 22, rd));
                    }
                    cases.push(case);
                    // The seeded register file supplies arbitrary residues.
                    cases.push(vec![count(sf, op, rn, 22)]);
                }
            }
        }
        run_chunks("count", cases, seed_index);
    }
}

/// FEAT_CSSC min/max, register and immediate, at both widths, against T0.
#[test]
fn min_max_matches_t0() {
    const VALUES: [(u32, bool); 6] = [
        (0, false),
        (1, false),
        (0x7fff, false),
        (0x8000, false),
        (0, true),
        (0x7f, true),
    ];
    const SHAPES: [(u32, u32, u32); 5] = [
        (20, 21, 22),
        (20, 21, 20),
        (20, 21, 21),
        (20, 20, 22),
        (20, 21, 31),
    ];
    for seed_index in 0..SEEDS.len() {
        let mut cases: Vec<Vec<u32>> = Vec::new();
        for sf in [0u32, 1] {
            for op in 0..4u32 {
                for (a, a_neg) in VALUES {
                    for (b, b_neg) in VALUES {
                        for (rn, rm, rd) in SHAPES {
                            let load = |reg, v, neg| {
                                if neg {
                                    movn(sf, reg, v)
                                } else {
                                    movz(sf, reg, v)
                                }
                            };
                            let mut case = vec![load(rn, a, a_neg), load(rm, b, b_neg)];
                            case.push(min_max(sf, op, rm, rn, rd));
                            if rd != 22 {
                                case.push(mov_reg(sf, 22, rd));
                            }
                            cases.push(case);
                        }
                    }
                    for imm in [0u32, 1, 0x7f, 0x80, 0xff] {
                        let load = if a_neg {
                            movn(sf, 20, a)
                        } else {
                            movz(sf, 20, a)
                        };
                        cases.push(vec![load, min_max_imm(sf, op, imm, 20, 22)]);
                    }
                }
                // Seed residues, and flags preserved across the template.
                cases.push(vec![min_max(sf, op, 21, 20, 22)]);
                cases.push(vec![min_max_imm(sf, op, 0x90, 25, 22)]);
                cases.push(vec![
                    adds(sf, 2, 1, 5),
                    min_max(sf, op, 21, 20, 22),
                    csel_eq(sf, 20, 21, 23),
                ]);
            }
        }
        run_chunks("min_max", cases, seed_index);
    }
}

/// The templates must leave the architectural flags exactly as the interpreter does when a
/// condition still reads the flags a producer before the template set.
#[test]
fn shift_and_count_preserve_guest_flags() {
    let mut cases: Vec<Vec<u32>> = Vec::new();
    for sf in [0u32, 1] {
        for kind in [
            ShiftType::Lsl,
            ShiftType::Lsr,
            ShiftType::Asr,
            ShiftType::Ror,
        ] {
            for source in [0x0000u32, 0x0001, 0xffff, 0x8000] {
                for count in [0u32, 1, 31, 63, 64] {
                    cases.push(vec![
                        movz(sf, 20, source),
                        movz(sf, 21, count),
                        adds(sf, 2, 1, 5),
                        var_shift(sf, kind, 21, 20, 22),
                        csel_eq(sf, 20, 21, 23),
                    ]);
                }
            }
        }
        for op in [
            CountOp::Clz,
            CountOp::Cls,
            CountOp::Rbit,
            CountOp::Rev16,
            CountOp::Rev32,
            CountOp::Rev64,
            CountOp::Ctz,
            CountOp::Cnt,
            CountOp::Abs,
        ] {
            if op == CountOp::Rev64 && sf == 0 {
                continue;
            }
            for value in [0x0000u32, 0x0001, 0x0003, 0x7fff, 0x8000, 0xffff] {
                cases.push(vec![
                    movz(sf, 20, value),
                    adds(sf, 2, 1, 5),
                    count(sf, op, 20, 22),
                    csel_eq(sf, 20, 21, 23),
                ]);
                cases.push(vec![
                    movz(sf, 20, value),
                    adds(sf, 2, 1, 5),
                    adds(sf, 3, 4, 6),
                    count(sf, op, 20, 22),
                    csel_eq(sf, 20, 21, 23),
                ]);
            }
        }
    }
    run_chunks("flags", cases, 2);
}

/// Instructions per differential program. The result stores stay far inside the 12-bit
/// unsigned-offset field and the programs stay inside the harness's code cache and step budget.
const WORDS_PER_PROGRAM: usize = 256;

fn run_chunks(label: &str, cases: Vec<Vec<u32>>, seed_index: usize) {
    let mut words: Vec<u32> = Vec::new();
    let mut slot = 0u32;
    let mut chunk = 0usize;
    for case in cases {
        if !words.is_empty() && words.len() + case.len() + 1 > WORDS_PER_PROGRAM {
            words.push(hlt());
            check_with_config(
                &format!("{label} chunk={chunk} seed={seed_index}"),
                &words,
                &[],
                &setup(seed_index),
                rox_t1::T1Config::default(),
            );
            words.clear();
            slot = 0;
            chunk += 1;
        }
        words.extend(case);
        words.push(store_result(slot));
        slot += 1;
    }
    if !words.is_empty() {
        words.push(hlt());
        check_with_config(
            &format!("{label} chunk={chunk} seed={seed_index}"),
            &words,
            &[],
            &setup(seed_index),
            rox_t1::T1Config::default(),
        );
    }
}
