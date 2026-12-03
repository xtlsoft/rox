//! FEAT_BF16 lifting and lowering tests for T2.
//!
//! Every instruction word is assembler-pinned (`aarch64-linux-gnu-as -march=armv8.6-a+bf16`).
//! Conversion, BFDOT and BFMMLA rows with a zero accumulator are captured from
//! `qemu-aarch64 -cpu max`; the two accumulation rows are pinned to the architecture because
//! qemu 8.2.2's helper discards the destination addend. Each case runs through the IR evaluator
//! and both T2 register allocators.

mod common;

use common::*;
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

const BFCVT: u32 = 0x1E63_4020;
const BFCVTN: u32 = 0x0EA1_6820;
const BFCVTN2: u32 = 0x4EA1_6820;
const BFDOT_4S: u32 = 0x6E42_FC20;
const BFDOT_2S: u32 = 0x2E42_FC20;
const BFDOT_4S_IDX3: u32 = 0x4F62_F820;
const BFDOT_2S_IDX1: u32 = 0x0F62_F020;
const BFMMLA: u32 = 0x6E42_EC20;

fn bf16_persona() -> Persona {
    let mut persona = Persona::BASELINE;
    persona.bf16 = true;
    persona
}

/// Lifts one instruction, runs the IR evaluator and both allocators, and checks V0.
fn check_v0(label: &str, word: u32, setup: impl Fn(&mut CpuState), expected: u128) {
    let words = [word, exit_branch()];
    let source = code_memory(&words);
    let region = lift_region(&source, CODE, bf16_persona(), RegionConfig::default())
        .unwrap_or_else(|error| panic!("{label}: lift failed: {error}\nword {word:#010x}"));
    let mut state = initial_state(17);
    setup(&mut state);
    let mut evaluated = source.clone();
    run_ir(&region, &mut state, &mut evaluated)
        .unwrap_or_else(|error| panic!("{label}: evaluation failed: {error}"));
    assert_eq!(state.v[0], expected, "{label}: evaluator");
    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = compile_function(&region.function, &config)
            .unwrap_or_else(|error| panic!("{label}: {} compile failed: {error}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual = initial_state(17);
        setup(&mut actual);
        let mut memory = source.clone();
        runner.run(&mut actual, &mut memory.bytes);
        assert_eq!(actual.v[0], expected, "{label}: {}", kind.name());
    }
}

fn f32x4(values: [u32; 4]) -> u128 {
    let mut out = 0u128;
    for (index, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (32 * index);
    }
    out
}

fn bf16x4(values: [u16; 4]) -> u128 {
    let mut out = 0u128;
    for (index, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (16 * index);
    }
    out
}

fn bf16x8(values: [u16; 8]) -> u128 {
    let mut out = 0u128;
    for (index, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (16 * index);
    }
    out
}

#[test]
fn bfcvt_scalar_rounds_to_nearest_even() {
    // (binary32 bits, BFloat16 bits) captured from qemu. The rows pin the exact half-way ties
    // (0x3F808000 and 0x3F818000), the BFloat16 subnormal boundary, overflow to infinity,
    // signed zero, quiet/signalling NaN canonicalisation and an input whose low bits are
    // discarded entirely.
    let rows: &[(u32, u16)] = &[
        (0x3F80_0000, 0x3F80),
        (0xBF80_0000, 0xBF80),
        (0x3F80_8000, 0x3F80),
        (0x3F81_8000, 0x3F82),
        (0x7F7F_FFFF, 0x7F80),
        (0x0000_0001, 0x0000),
        (0x0000_8000, 0x0000),
        (0x0001_8000, 0x0002),
        (0x7FC0_0001, 0x7FC0),
        (0x7F80_0001, 0x7FC0),
        (0x7F80_0000, 0x7F80),
        (0x8000_0000, 0x8000),
        (0x3F80_0001, 0x3F80),
        (0x0000_0080, 0x0000),
        (0x0080_0000, 0x0080),
        (0x7F00_0000, 0x7F00),
        (0x3780_0000, 0x3780),
        (0x0001_0000, 0x0001),
        (0x0003_0000, 0x0003),
    ];
    for &(source, expected) in rows {
        check_v0(
            "bfcvt",
            BFCVT,
            |state| state.v[1] = u128::from(source),
            u128::from(expected),
        );
    }
}

#[test]
fn bfcvtn_packs_four_lanes() {
    check_v0(
        "bfcvtn",
        BFCVTN,
        |state| state.v[1] = f32x4([0x3F80_0000, 0xBF80_0000, 0x3F80_8000, 0x7F7F_FFFF]),
        bf16x4([0x3F80, 0xBF80, 0x3F80, 0x7F80]),
    );
    // Q = 0 zeroes the upper 64 bits of the destination even when V0 was nonzero.
    check_v0(
        "bfcvtn q0 zeroes",
        BFCVTN,
        |state| {
            state.v[0] = u128::MAX;
            state.v[1] = f32x4([0x4000_0000, 0x4040_0000, 0x4080_0000, 0x40A0_0000]);
        },
        bf16x4([0x4000, 0x4040, 0x4080, 0x40A0]),
    );
}

#[test]
fn bfcvtn2_merges_the_high_half() {
    check_v0(
        "bfcvtn2",
        BFCVTN2,
        |state| {
            state.v[0] = bf16x4([0x1111, 0x2222, 0x3333, 0x4444]);
            state.v[1] = f32x4([0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000]);
        },
        bf16x4([0x1111, 0x2222, 0x3333, 0x4444]) | (bf16x4([0x3F80, 0x4000, 0x4040, 0x4080]) << 64),
    );
}

#[test]
fn bfdot_vector_matches_qemu() {
    // qemu capture: n = m = BFloat16 1..8, accumulator zero.
    let pairs = bf16x8([
        0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100,
    ]);
    check_v0(
        "bfdot 4s",
        BFDOT_4S,
        |state| {
            state.v[0] = 0;
            state.v[1] = pairs;
            state.v[2] = pairs;
        },
        f32x4([0x40A0_0000, 0x41C8_0000, 0x4274_0000, 0x42E2_0000]),
    );
    check_v0(
        "bfdot 2s",
        BFDOT_2S,
        |state| {
            // The low two lanes are the zero accumulator; the high half is garbage and must
            // be zeroed by the Q = 0 write rule.
            state.v[0] = u128::MAX << 64;
            state.v[1] = pairs;
            state.v[2] = pairs;
        },
        u128::from(0x40A0_0000u64) | (u128::from(0x41C8_0000u64) << 32),
    );
}

#[test]
fn bfdot_indexed_uses_the_selected_pair_for_every_lane() {
    let source = bf16x8([
        0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100,
    ]);
    let multiplier = bf16x8([
        0x4110, 0x4120, 0x4130, 0x4140, 0x4150, 0x4160, 0x4170, 0x4180,
    ]);
    check_v0(
        "bfdot 4s by element [3]",
        BFDOT_4S_IDX3,
        |state| {
            state.v[0] = 0;
            state.v[1] = source;
            state.v[2] = multiplier;
        },
        f32x4([0x423C_0000, 0x42DA_0000, 0x432B_0000, 0x4369_0000]),
    );
    let source = bf16x8([0x3F80, 0x4000, 0x4040, 0x4080, 0, 0, 0, 0]);
    let multiplier = bf16x8([0x4110, 0x4120, 0x4130, 0x4140, 0, 0, 0, 0]);
    check_v0(
        "bfdot 2s by element [1]",
        BFDOT_2S_IDX1,
        |state| {
            state.v[0] = u128::MAX << 64;
            state.v[1] = source;
            state.v[2] = multiplier;
        },
        u128::from(0x420C_0000u64) | (u128::from(0x42A2_0000u64) << 32),
    );
}

#[test]
fn bfmmla_matches_the_two_by_four_layout() {
    let source = bf16x8([
        0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100,
    ]);
    let multiplier = bf16x8([
        0x4110, 0x4120, 0x4130, 0x4140, 0x4150, 0x4160, 0x4170, 0x4180,
    ]);
    check_v0(
        "bfmmla",
        BFMMLA,
        |state| {
            state.v[0] = 0;
            state.v[1] = source;
            state.v[2] = multiplier;
        },
        f32x4([0x42DC_0000, 0x4316_0000, 0x438B_0000, 0x43BF_0000]),
    );
}

#[test]
fn bfdot_rounds_the_intermediate_sum_to_odd() {
    // qemu captures for two cases where the unfused round-to-odd sum differs from a
    // nearest-even binary32 evaluation. The first is a half-way tie (1 + 2^-7 + 2^-24), the
    // second is below binary64's precision relative to the leading term (1 + 2^-60).
    for (pairs, expected) in [
        ([0x3F81, 0x3380, 0, 0, 0, 0, 0, 0], 0x3F81_0001u32),
        ([0x3F80, 0x2180, 0, 0, 0, 0, 0, 0], 0x3F80_0001),
    ] {
        let source = bf16x8(pairs);
        let multiplier = bf16x8([0x3F80, 0x3F80, 0, 0, 0, 0, 0, 0]);
        check_v0(
            "bfdot round-to-odd",
            BFDOT_4S,
            |state| {
                state.v[0] = 0;
                state.v[1] = source;
                state.v[2] = multiplier;
            },
            f32x4([expected, 0, 0, 0]),
        );
    }
}

#[test]
fn bfdot_uses_flush_to_zero_and_the_default_nan() {
    // qemu captures for the non-IEEE environment FEAT_BF16 specifies: denormal inputs and
    // products are flushed, every NaN result is the positive default NaN, and infinity
    // propagates.
    let rows: &[([u16; 8], [u16; 8], u32)] = &[
        ([0x7F81, 0x3F80, 0, 0, 0, 0, 0, 0], [0x3F80; 8], 0x7FC0_0000),
        ([0x7FC1, 0x3F80, 0, 0, 0, 0, 0, 0], [0x3F80; 8], 0x7FC0_0000),
        ([0x0001, 0x3F80, 0, 0, 0, 0, 0, 0], [0x3F80; 8], 0x3F80_0000),
        // 2^-126 * 2^-126: the first product flushes, the second is the minimum normal.
        ([0x0080, 0x3F80, 0, 0, 0, 0, 0, 0], [0x0080; 8], 0x0080_0000),
        // Both products underflow, so the rounded-to-odd sum flushes to zero.
        ([0x0080, 0x0080, 0, 0, 0, 0, 0, 0], [0x0080; 8], 0x0000_0000),
        // Two finite products whose round-to-odd sum overflows binary32: BFDOT rounds that
        // to the appropriately signed infinity, not to the largest finite value.
        ([0x5F45, 0x5F45, 0, 0, 0, 0, 0, 0], [0x5F45; 8], 0x7F80_0000),
        ([0x7F80, 0x3F80, 0, 0, 0, 0, 0, 0], [0x3F80; 8], 0x7F80_0000),
        (
            [0x7F80, 0xFF80, 0, 0, 0, 0, 0, 0],
            [0x3F80, 0x3F80, 0, 0, 0, 0, 0, 0],
            0x7FC0_0000,
        ),
    ];
    for &(source, multiplier, expected) in rows {
        check_v0(
            "bfdot environment",
            BFDOT_4S,
            |state| {
                state.v[0] = 0;
                state.v[1] = bf16x8(source);
                state.v[2] = bf16x8(multiplier);
            },
            f32x4([expected, 0, 0, 0]),
        );
    }
}

#[test]
fn bfdot_accumulates_the_destination() {
    // The architecture accumulates into Vd. qemu 8.2's helper discards the addend in this
    // environment, so these rows are pinned to the architecture (and to rox-interp): 1*1 + 1*1
    // + 4 = 6, and zero products leave the accumulator untouched.
    let ones = bf16x8([0x3F80; 8]);
    check_v0(
        "bfdot accumulates",
        BFDOT_4S,
        |state| {
            state.v[0] = f32x4([0x4080_0000; 4]);
            state.v[1] = ones;
            state.v[2] = ones;
        },
        f32x4([0x40C0_0000; 4]),
    );
    let zero = bf16x8([0; 8]);
    check_v0(
        "bfmmla accumulates",
        BFMMLA,
        |state| {
            state.v[0] = f32x4([0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000]);
            state.v[1] = zero;
            state.v[2] = zero;
        },
        f32x4([0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000]),
    );
}

#[test]
fn bf16_forms_outside_the_exact_slice_are_refused() {
    // BFMLALB/BFMLALT are fused single-precision multiply-adds; their product and addend are
    // combined with one rounding, which no sequence of the exact binary32 operations the IR
    // models can reproduce. The SVE forms need SVE vector state, which T2 does not have.
    let unsupported = [
        ("bfmlalb", 0x2EC2_FC20u32),
        ("bfmlalt", 0x6EC2_FC20),
        ("sve bfdot", 0x6462_8020),
        ("sve bfdot indexed", 0x646A_4020),
        ("sve bfmmla", 0x6462_E420),
        ("sve bfcvt", 0x650A_A020),
        ("sve bfcvtnt", 0x640A_A020),
    ];
    // The SVE words are outside T2's native lift set; disable the interpreter helper so this
    // test keeps checking the refusal path rather than a Call { Helper } lift.
    let config = RegionConfig {
        sve_helpers: false,
        ..RegionConfig::default()
    };
    for (name, word) in unsupported {
        let source = code_memory(&[word, exit_branch()]);
        let error = lift_region(&source, CODE, bf16_persona(), config)
            .expect_err("bf16 form must stay unsupported");
        assert!(error.is_unsupported(), "{name}: got {error:?}");
    }
}

#[test]
fn bf16_forms_stay_unsupported_without_feat_bf16() {
    let source = code_memory(&[BFCVT, exit_branch()]);
    let error = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
        .expect_err("BFCVT must not lift without FEAT_BF16");
    assert!(error.is_unsupported(), "got {error:?}");
}
