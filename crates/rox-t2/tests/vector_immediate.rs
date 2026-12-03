//! Advanced SIMD modified immediates: `MOVI`/`MVNI` and the `ORR`/`BIC` immediate forms.
//!
//! The `MOVI`/`MVNI` table (every even `cmode`, the `MSL` forms 12/13, the byte-replicate form
//! and the 2D bitmask) and the odd-`cmode` `ORR`/`BIC` forms are differential-tested against
//! rox-interp, which implements both. The expansion is additionally pinned against values
//! captured from qemu-aarch64, so a change in either implementation is caught independently.

mod common;

use common::*;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

/// Lifts one word plus the exit branch and runs it on the IR evaluator and on generated code.
fn run_word(word: u32, state: &mut rox_state::CpuState) -> u128 {
    let words = [word, exit_branch()];
    let mem = code_memory(&words);
    let region = lift_region(
        &mem,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("lift {word:08x}: {error}"));
    assert_eq!(
        region
            .blocks
            .iter()
            .map(|block| block.instruction_count)
            .sum::<usize>(),
        2,
        "the pair must lift completely: {}",
        region.function.to_text()
    );
    let mut ir_mem = mem.clone();
    let mut ir_state = *state;
    run_ir(&region, &mut ir_state, &mut ir_mem)
        .unwrap_or_else(|error| panic!("IR {word:08x}: {error}"));
    for alloc in ALLOCS {
        let compiled = compile_function(
            &region.function,
            &BackendConfig::from_lifted_region(&region).with_alloc(alloc),
        )
        .unwrap_or_else(|error| panic!("{} {word:08x}: {error}", alloc.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut compiled_mem = mem.clone();
        let mut compiled_state = *state;
        runner.run(&mut compiled_state, &mut compiled_mem.bytes);
        assert_eq!(
            ir_state.v[0],
            compiled_state.v[0],
            "{} disagrees with the IR evaluator on {word:08x}",
            alloc.name()
        );
        assert_eq!(
            ir_state.x[0],
            compiled_state.x[0],
            "{} clobbers x0 on {word:08x}",
            alloc.name()
        );
    }
    ir_state.v[0]
}

/// The `ORR`/`BIC` cases below start from this known destination, so the read-modify-write is
/// visible; the `MOVI`/`MVNI` cases ignore it.
const ORR_INITIAL: u128 = 0x5555_5555_5555_5555_5555_5555_5555_5555;

/// The qemu-aarch64-captured value of every selected encoding, with the initial V0 the probe
/// used. `(q, op, cmode, imm8, initial_v0, result)`.
///
/// The probe executed the raw words under `qemu-aarch64` and wrote V0 out, so these constants
/// pin the architecture independently of both rox-interp and this implementation.
const QEMU_PINNED: &[(bool, bool, u32, u32, u128, u128)] = &[
    // MOVI Vd.4S, #0xab, MSL #8: every 32-bit lane is 0x0000abff.
    (
        true,
        false,
        12,
        0xab,
        0,
        0x0000_abff_0000_abff_0000_abff_0000_abff,
    ),
    // MOVI Vd.2S, #0xab, MSL #16: the low two lanes are 0x00abffff, the high half is zero.
    (
        false,
        false,
        13,
        0xab,
        0,
        0x0000_0000_0000_0000_00ab_ffff_00ab_ffff,
    ),
    // ORR Vd.4S, #0xab (cmode 1) over an all-0x55 destination.
    (
        true,
        false,
        1,
        0xab,
        ORR_INITIAL,
        0x5555_55ff_5555_55ff_5555_55ff_5555_55ff,
    ),
    // BIC Vd.4S, #0xab (cmode 1, op = 1) over the same destination.
    (
        true,
        true,
        1,
        0xab,
        ORR_INITIAL,
        0x5555_5554_5555_5554_5555_5554_5555_5554,
    ),
    // ORR Vd.4H, #0xab (cmode 9) over the same destination.
    (
        false,
        false,
        9,
        0xab,
        ORR_INITIAL,
        0x0000_0000_0000_0000_55ff_55ff_55ff_55ff,
    ),
    // BIC Vd.8H, #0xab, LSL #8 (cmode 11) over the same destination.
    (
        true,
        true,
        11,
        0xab,
        ORR_INITIAL,
        0x5455_5455_5455_5455_5455_5455_5455_5455,
    ),
    // MOVI Vd.16B, #0xab and MOVI Vd.2D, #0xab (bitmask: bytes 0, 1, 3, 5, 7 set).
    (
        true,
        false,
        14,
        0xab,
        0,
        0xabab_abab_abab_abab_abab_abab_abab_abab,
    ),
    (
        true,
        true,
        14,
        0xab,
        0,
        0xff00_ff00_ff00_ffff_ff00_ff00_ff00_ffff,
    ),
    // MOVI Dd, #0x0f (Q = 0, bitmask in the low 64 bits only).
    (
        false,
        true,
        14,
        0x0f,
        0,
        0x0000_0000_0000_0000_0000_0000_ffff_ffff,
    ),
    // MVNI Vd.4S, #0xab (cmode 0, op = 1) and MVNI Vd.2S, #0x0f, LSL #16.
    (
        true,
        true,
        0,
        0xab,
        0,
        0xffff_ff54_ffff_ff54_ffff_ff54_ffff_ff54,
    ),
    (
        false,
        true,
        4,
        0x0f,
        0,
        0x0000_0000_0000_0000_fff0_ffff_fff0_ffff,
    ),
    // MOVI Vd.8H, #0xab, LSL #8 (cmode 10): every halfword is 0xab00.
    (
        true,
        false,
        10,
        0xab,
        0,
        0xab00_ab00_ab00_ab00_ab00_ab00_ab00_ab00,
    ),
];

#[test]
fn modified_immediates_match_the_values_qemu_produces() {
    for &(q, op, cmode, imm8, initial, expected) in QEMU_PINNED {
        let word = simd_modified_imm(q, op, cmode, imm8, 0);
        let mut state = rox_state::CpuState::new();
        state.v[0] = initial;
        let actual = run_word(word, &mut state);
        assert_eq!(
            actual, expected,
            "q={q} op={op} cmode={cmode} imm8={imm8:#04x} word={word:08x}"
        );
    }
}

#[test]
fn movi_and_mvni_match_the_interpreter_for_every_cmode_and_q() {
    // MOVI/MVNI cover the even cmode values, the MSL forms and the cmode-14 pair; rox-interp
    // implements exactly this expansion, so it is the differential oracle for all of them.
    let mut words = Vec::new();
    for q in [false, true] {
        for op in [false, true] {
            for cmode in [0u32, 2, 4, 6, 8, 10, 12, 13, 14] {
                for imm8 in [0x00u32, 0x01, 0x0f, 0x55, 0x80, 0xab, 0xff] {
                    words.push(simd_modified_imm(q, op, cmode, imm8, 0));
                }
            }
        }
    }
    words.push(exit_branch());
    for seed in 0..4u64 {
        differential_region(&words, seed, 1024).unwrap();
    }
}

#[test]
fn orr_and_bic_immediates_match_the_interpreter() {
    // The odd cmode values are read-modify-write ORR/BIC. rox-interp was changed to match this
    // architecture rule (commit e1bdbff), so the interpreter is the differential oracle here.
    let mut words = Vec::new();
    for q in [false, true] {
        for cmode in [1u32, 3, 5, 7, 9, 11] {
            for op in [false, true] {
                for imm8 in [0x00u32, 0x0f, 0x55, 0x80, 0xab, 0xff] {
                    words.push(simd_modified_imm(q, op, cmode, imm8, 0));
                    words.push(simd_modified_imm(q, op, cmode, imm8, 3));
                    words.push(simd_modified_imm(q, op, cmode, imm8, 1));
                }
            }
        }
    }
    words.push(exit_branch());
    for seed in 0..4u64 {
        differential_region(&words, seed, 1024).unwrap();
    }
}

#[test]
fn orr_and_bic_immediates_are_built_from_the_qemu_pinned_expansion() {
    // Every ORR/BIC encoding (odd cmode 1/3/5/7/9/11), both Q settings and both polarities, on a
    // destination whose bits make both the OR and the AND- NOT visible. The reference is the
    // expanded 32-bit pattern, which the qemu-pinned test above anchors.
    fn pattern32(cmode: u32, imm8: u32) -> u32 {
        match cmode {
            0 | 1 => imm8,
            2 | 3 => imm8 << 8,
            4 | 5 => imm8 << 16,
            6 | 7 => imm8 << 24,
            8 | 9 => imm8 | (imm8 << 16),
            10 | 11 => (imm8 << 8) | (imm8 << 24),
            _ => unreachable!(),
        }
    }
    fn replicate(word: u32) -> u128 {
        let wide = u128::from(word);
        wide | (wide << 32) | (wide << 64) | (wide << 96)
    }
    for q in [false, true] {
        for cmode in [1u32, 3, 5, 7, 9, 11] {
            for op in [false, true] {
                for imm8 in [0x00u32, 0x0f, 0x55, 0xab, 0xff] {
                    let mask = replicate(pattern32(cmode, imm8));
                    let mut expected = if op {
                        ORR_INITIAL & !mask
                    } else {
                        ORR_INITIAL | mask
                    };
                    if !q {
                        expected &= u128::from(u64::MAX);
                    }
                    let word = simd_modified_imm(q, op, cmode, imm8, 0);
                    let mut state = rox_state::CpuState::new();
                    state.v[0] = ORR_INITIAL;
                    assert_eq!(
                        run_word(word, &mut state),
                        expected,
                        "q={q} op={op} cmode={cmode} imm8={imm8:#04x}"
                    );
                }
            }
        }
    }
}
