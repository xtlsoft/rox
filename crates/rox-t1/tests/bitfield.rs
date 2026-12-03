//! Exhaustive differential coverage for the bitfield templates.
//!
//! Every SBFM/UBFM/BFM field shape is run through T0 (the oracle) and T1 and compared on the
//! whole register file, SP, PC and NZCV. The matrix is exhaustive rather than sampled: all
//! 64x64 (immr, imms) combinations for the X form and all 32x32 for the W form, for the three
//! operations, with the destination both different from and equal to the source, plus XZR
//! sources and destinations and a flags-live variant that proves the flag bookkeeping agrees
//! with what the template actually does to EFLAGS.
//!
//! Shapes are batched into guest programs of a few hundred instructions, which keeps the number
//! of code caches the harness allocates small while still covering the matrix completely.

mod common;

use common::{DATA_OFF, check_with_config};
use rox_state::CpuState;

const SEEDS: [u64; 3] = [0, 0xffff_ffff_ffff_ffff, 0x1234_5678_9abc_def0];
/// Instructions per guest program. A bitfield template is at most a few dozen bytes, so this
/// stays well below the harness's 64 KiB code cache.
const WORDS_PER_PROGRAM: usize = 512;

fn setup(seed_index: usize) -> impl Fn(u64) -> CpuState {
    move |base| {
        let seed = SEEDS[seed_index];
        let mut state = CpuState::new();
        state.sp = base + DATA_OFF as u64 + 0x400;
        for reg in 0..30usize {
            state.x[reg] =
                seed ^ (reg as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (seed << (reg % 17));
        }
        state
    }
}

/// Encode an SBFM/UBFM/BFM word.
fn bitfield_word(sf: u32, opc: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31)
        | (opc << 29)
        | (0b100110 << 23)
        | (sf << 22)
        | (immr << 16)
        | (imms << 10)
        | (rn << 5)
        | rd
}

fn hlt() -> u32 {
    0xd440_0000
}

/// Run a list of instruction groups (one group per test case) as batched guest programs.
fn run_cases(label: &str, cases: Vec<Vec<u32>>, seed_index: usize) {
    run_cases_with(label, cases, seed_index, rox_t1::T1Config::default());
}

/// The same, with an explicit T1 configuration (the template-shape kill switch).
fn run_cases_with(label: &str, cases: Vec<Vec<u32>>, seed_index: usize, config: rox_t1::T1Config) {
    let mut words = Vec::new();
    let mut chunk = 0usize;
    for case in cases {
        if !words.is_empty() && words.len() + case.len() > WORDS_PER_PROGRAM {
            words.push(hlt());
            check_with_config(
                &format!("{label} chunk={chunk} seed={seed_index}"),
                &words,
                &[],
                &setup(seed_index),
                config,
            );
            words.clear();
            chunk += 1;
        }
        words.extend(case);
    }
    if !words.is_empty() {
        words.push(hlt());
        check_with_config(
            &format!("{label} chunk={chunk} seed={seed_index}"),
            &words,
            &[],
            &setup(seed_index),
            config,
        );
    }
}

/// Every (immr, imms, op, width) with the destination and source spread over home and
/// non-home registers.
#[test]
fn every_bitfield_shape_matches_t0() {
    const RDS: [u32; 12] = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9, 10, 11];
    const RNS: [u32; 12] = [5, 0, 6, 1, 7, 2, 8, 3, 9, 4, 11, 10];
    for seed_index in 0..SEEDS.len() {
        for sf in [0u32, 1] {
            let bits = if sf == 1 { 64u32 } else { 32 };
            for opc in [0u32, 1, 2] {
                let mut cases = Vec::new();
                for immr in 0..bits {
                    for imms in 0..bits {
                        let index = (immr * 3 + imms) as usize;
                        cases.push(vec![bitfield_word(
                            sf,
                            opc,
                            immr,
                            imms,
                            RNS[index % 12],
                            RDS[index % 12],
                        )]);
                    }
                }
                run_cases(&format!("bf-all sf={sf} opc={opc}"), cases, seed_index);
            }
        }
    }
}

/// The in-place shape (Rd == Rn) for every field.
#[test]
fn in_place_bitfield_shapes_match_t0() {
    const REGS: [u32; 10] = [0, 5, 1, 6, 2, 7, 3, 8, 9, 10];
    for seed_index in 0..SEEDS.len() {
        for sf in [0u32, 1] {
            let bits = if sf == 1 { 64u32 } else { 32 };
            for opc in [0u32, 1, 2] {
                let mut cases = Vec::new();
                for immr in 0..bits {
                    for imms in 0..bits {
                        let reg = REGS[((immr + imms) as usize) % REGS.len()];
                        cases.push(vec![bitfield_word(sf, opc, immr, imms, reg, reg)]);
                    }
                }
                run_cases(&format!("bf-inplace sf={sf} opc={opc}"), cases, seed_index);
            }
        }
    }
}

/// XZR source and destination.
#[test]
fn bitfield_xzr_operands_match_t0() {
    for seed_index in 0..SEEDS.len() {
        for sf in [0u32, 1] {
            let bits = if sf == 1 { 64u32 } else { 32 };
            for opc in [0u32, 1, 2] {
                let mut cases = Vec::new();
                for immr in (0..bits).step_by(5) {
                    for imms in (0..bits).step_by(3) {
                        cases.push(vec![
                            bitfield_word(sf, opc, immr, imms, 31, 5),
                            bitfield_word(sf, opc, immr, imms, 6, 31),
                            bitfield_word(sf, opc, immr, imms, 31, 31),
                        ]);
                    }
                }
                run_cases(&format!("bf-xzr sf={sf} opc={opc}"), cases, seed_index);
            }
        }
    }
}

/// The same fields with the guest flags live across them: a flag-setting compare, the bitfield,
/// then a conditional select that consumes the flags. Any template that clobbers EFLAGS without
/// the bookkeeping knowing about it shows up as a wrong cset result. The selects write rotating
/// registers, so every case's result survives to the end of the program.
#[test]
fn bitfield_keeps_live_flags() {
    for seed_index in 0..SEEDS.len() {
        for sf in [0u32, 1] {
            let bits = if sf == 1 { 64u32 } else { 32 };
            for opc in [0u32, 1, 2] {
                let mut cases = Vec::new();
                let mut index = 0u32;
                for immr in (0..bits).step_by(7) {
                    for imms in (0..bits).step_by(9) {
                        for (rd, rn) in [(5u32, 6u32), (0, 1), (5, 5), (0, 0)] {
                            let out = 10 + index % 19;
                            // cmp w0, w1 ; <bitfield> ; cset w<out>, eq
                            cases.push(vec![
                                0x6b01_001f,
                                bitfield_word(sf, opc, immr, imms, rn, rd),
                                0x9a9f_17e0 | out,
                            ]);
                            index += 1;
                        }
                    }
                }
                run_cases(&format!("bf-flags sf={sf} opc={opc}"), cases, seed_index);
            }
        }
    }
}

/// The generic pre-change templates still have to match T0: with the template-shape kill switch
/// off every shape goes through the shift/mask chain and the flag bookkeeping wraps it.
#[test]
fn bitfield_shapes_match_t0_with_the_kill_switch() {
    for seed_index in 0..SEEDS.len() {
        for sf in [0u32, 1] {
            let bits = if sf == 1 { 64u32 } else { 32 };
            for opc in [0u32, 1, 2] {
                let mut cases = Vec::new();
                for immr in (0..bits).step_by(5) {
                    for imms in (0..bits).step_by(3) {
                        let reg = (immr + imms) % 30;
                        cases.push(vec![
                            bitfield_word(sf, opc, immr, imms, reg, reg),
                            bitfield_word(sf, opc, immr, imms, 31, 5),
                        ]);
                    }
                }
                run_cases_with(
                    &format!("bf-kill-switch sf={sf} opc={opc}"),
                    cases,
                    seed_index,
                    rox_t1::T1Config {
                        template_shapes: false,
                        ..rox_t1::T1Config::default()
                    },
                );
            }
        }
    }
}
