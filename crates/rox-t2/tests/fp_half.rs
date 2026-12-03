//! Binary16 (FEAT_FP16) lifting and lowering tests for T2.
//!
//! The reference values below are **assembler-pinned**: every instruction word was produced by
//! `aarch64-linux-gnu-as -march=armv8.6-a+fp16`, and every expected value was captured from
//! `qemu-aarch64 -cpu max` running the same instruction on the same input lanes. rox-interp has
//! no scalar or packed binary16 execution yet, so the qemu capture is the external oracle; the
//! in-tree per-lane model (`common::fp`) is asserted against those captures and then used for
//! the wider lane sweep.
//!
//! Each case is lifted, evaluated by the IR interpreter and compiled with **both** register
//! allocators.

mod common;

use common::fp;
use common::*;
use rox_a64::Persona;
use rox_ir::{FpBinaryOp, FpCmpPred, FpConvertOp, FpUnaryOp, Type};
use rox_state::CpuState;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

// Scalar binary16 words (`aarch64-linux-gnu-as -march=armv8.6-a+fp16`).
const FADD_H: u32 = 0x1EE2_2820;
const FSUB_H: u32 = 0x1EE2_3820;
const FMUL_H: u32 = 0x1EE2_0820;
const FDIV_H: u32 = 0x1EE2_1820;
const FABS_H: u32 = 0x1EE0_C020;
const FNEG_H: u32 = 0x1EE1_4020;
const FSQRT_H: u32 = 0x1EE1_C020;
const FMOV_HH: u32 = 0x1EE0_4020;
const FMOV_HIMM: u32 = 0x1EEE_1000;
const FMOV_HW: u32 = 0x1EE7_0020;
const FMOV_WH: u32 = 0x1EE6_0020;
const FMOV_HX: u32 = 0x9EE7_0020;
const FMOV_XH: u32 = 0x9EE6_0020;
const FCVT_SH: u32 = 0x1EE2_4020;
const FCVT_DH: u32 = 0x1EE2_C020;
const FCVT_HS: u32 = 0x1E23_C020;
const FCVT_HD: u32 = 0x1E63_C020;

// Packed binary16 words.
const FADD_8H: u32 = 0x4E42_1420;
const FSUB_8H: u32 = 0x4EC2_1420;
const FMUL_8H: u32 = 0x6E42_1C20;
const FDIV_8H: u32 = 0x6E42_3C20;
const FADD_4H: u32 = 0x0E42_1420;
const FABS_8H: u32 = 0x4EF8_F820;
const FNEG_8H: u32 = 0x6EF8_F820;
const FSQRT_8H: u32 = 0x6EF9_F820;
const FABS_4H: u32 = 0x0EF8_F820;
const FSQRT_4H: u32 = 0x2EF9_F820;
const FCVTL: u32 = 0x0E21_7820;
const FCVTL2: u32 = 0x4E21_7820;
const FCVTN: u32 = 0x0E21_6820;
const FCVTN2: u32 = 0x4E21_6820;

/// A packed `.8h` container from eight lane patterns.
fn lanes8(values: [u16; 8]) -> u128 {
    let mut out = 0u128;
    for (index, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (16 * index);
    }
    out
}

/// Lifts one instruction, runs the IR evaluator and both allocators, and checks V0.
fn check_v0(label: &str, word: u32, setup: impl Fn(&mut CpuState), expected: u128) {
    let words = [word, exit_branch()];
    let source = code_memory(&words);
    let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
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

fn check_x0(label: &str, word: u32, setup: impl Fn(&mut CpuState), expected: u64) {
    let words = [word, exit_branch()];
    let source = code_memory(&words);
    let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
        .unwrap_or_else(|error| panic!("{label}: lift failed: {error}"));
    let mut state = initial_state(17);
    setup(&mut state);
    let mut evaluated = source.clone();
    run_ir(&region, &mut state, &mut evaluated)
        .unwrap_or_else(|error| panic!("{label}: evaluation failed: {error}"));
    assert_eq!(state.x[0], expected, "{label}: evaluator");
    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = compile_function(&region.function, &config)
            .unwrap_or_else(|error| panic!("{label}: {} compile failed: {error}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual = initial_state(17);
        setup(&mut actual);
        let mut memory = source.clone();
        runner.run(&mut actual, &mut memory.bytes);
        assert_eq!(actual.x[0], expected, "{label}: {}", kind.name());
    }
}

/// Runs one scalar binary case and returns the result to the model as well.
fn scalar_binary(label: &str, word: u32, op: FpBinaryOp, a: u16, b: u16, expected: u16) {
    let model = fp::binary(op, Type::F16, u64::from(a), u64::from(b));
    assert_eq!(
        model,
        u64::from(expected),
        "{label}: per-lane model disagrees with qemu"
    );
    check_v0(
        label,
        word,
        |state| {
            state.v[1] = u128::from(a);
            state.v[2] = u128::from(b);
        },
        u128::from(expected),
    );
}

#[test]
fn qemu_pinned_binary16_scalar_arithmetic() {
    // The `(a, b, expected)` rows are qemu captures; several rows pin the NaN priority the
    // binary32 promotion would otherwise lose (lhs quiet, rhs signalling) and the subnormal,
    // signed-zero and overflow rules.
    let adds: &[(u16, u16, u16)] = &[
        (0x3C00, 0x4000, 0x4200),
        (0x0001, 0x03FF, 0x0400),
        (0x7E01, 0x7C02, 0x7E02),
        (0x0001, 0x0001, 0x0002),
        (0x7BFF, 0x7BFF, 0x7C00),
        (0x8000, 0x0000, 0x0000),
        (0x7C00, 0xFC00, 0x7E00),
        (0x3C00, 0xFC00, 0xFC00),
        (0x7C01, 0x3C00, 0x7E01),
        (0x03FF, 0x4000, 0x4000),
        (0x0400, 0x0400, 0x0800),
    ];
    for &(a, b, expected) in adds {
        scalar_binary("fadd h", FADD_H, FpBinaryOp::Add, a, b, expected);
    }
    let subs: &[(u16, u16, u16)] = &[
        (0x3C00, 0x4000, 0xBC00),
        (0x0001, 0x03FF, 0x83FE),
        (0x7E01, 0x7C02, 0x7E02),
        (0x7BFF, 0x7BFF, 0x0000),
        (0x8000, 0x0000, 0x8000),
        (0x7C00, 0xFC00, 0x7C00),
        (0x7C00, 0x7C00, 0x7E00),
        (0x7C01, 0x3C00, 0x7E01),
    ];
    for &(a, b, expected) in subs {
        scalar_binary("fsub h", FSUB_H, FpBinaryOp::Sub, a, b, expected);
    }
    let muls: &[(u16, u16, u16)] = &[
        (0x3C00, 0x4000, 0x4000),
        (0x0001, 0x03FF, 0x0000),
        (0x7E01, 0x7C02, 0x7E02),
        (0x7BFF, 0x7BFF, 0x7C00),
        (0x8000, 0x0000, 0x8000),
        (0x7C00, 0xFC00, 0xFC00),
        (0xBC00, 0x0000, 0x8000),
        (0x7BFF, 0x0001, 0x1BFF),
        (0x0001, 0x3800, 0x0000),
        (0x0003, 0x3800, 0x0002),
        (0x03FF, 0x4000, 0x07FE),
        (0x0400, 0x0400, 0x0000),
    ];
    for &(a, b, expected) in muls {
        scalar_binary("fmul h", FMUL_H, FpBinaryOp::Mul, a, b, expected);
    }
    let divs: &[(u16, u16, u16)] = &[
        (0x3C00, 0x4000, 0x3800),
        (0x0001, 0x03FF, 0x1401),
        (0x7E01, 0x7C02, 0x7E02),
        (0x0001, 0x0001, 0x3C00),
        (0x8000, 0x0000, 0x7E00),
        (0x7C00, 0xFC00, 0x7E00),
        (0x3C00, 0x0000, 0x7C00),
        (0xBC00, 0x0000, 0xFC00),
        (0x7BFF, 0x0001, 0x7C00),
        (0x0001, 0x3800, 0x0002),
        (0x0003, 0x3800, 0x0006),
        (0x7BFF, 0x4000, 0x77FF),
        (0x03FF, 0x4000, 0x0200),
        (0x0400, 0x0400, 0x3C00),
    ];
    for &(a, b, expected) in divs {
        scalar_binary("fdiv h", FDIV_H, FpBinaryOp::Div, a, b, expected);
    }
}

#[test]
fn qemu_pinned_binary16_scalar_unary() {
    // FABS/FNEG must not quieten a NaN payload; FSQRT quietens and maps a negative finite
    // operand to the positive default NaN.
    let values: &[(u16, u16, u16, u16)] = &[
        // (input, fabs, fneg, fsqrt)
        (0x3C00, 0x3C00, 0xBC00, 0x3C00),
        (0x0400, 0x0400, 0x8400, 0x2000),
        (0x0001, 0x0001, 0x8001, 0x0C00),
        (0x03FF, 0x03FF, 0x83FF, 0x1FFF),
        (0x7BFF, 0x7BFF, 0xFBFF, 0x5BFF),
        (0xBC00, 0x3C00, 0x3C00, 0x7E00),
        (0x8000, 0x0000, 0x0000, 0x8000),
        (0x7E01, 0x7E01, 0xFE01, 0x7E01),
        (0x7C01, 0x7C01, 0xFC01, 0x7E01),
        (0x4000, 0x4000, 0xC000, 0x3DA8),
        (0xFC01, 0x7C01, 0x7C01, 0xFE01),
        (0x0002, 0x0002, 0x8002, 0x0DA8),
    ];
    for &(input, abs, neg, sqrt) in values {
        for (op, word, expected) in [
            (FpUnaryOp::Abs, FABS_H, abs),
            (FpUnaryOp::Neg, FNEG_H, neg),
            (FpUnaryOp::Sqrt, FSQRT_H, sqrt),
        ] {
            let model = fp::unary(op, Type::F16, u64::from(input));
            assert_eq!(
                model,
                u64::from(expected),
                "{} {input:#06x}: model",
                op.name()
            );
            check_v0(
                op.name(),
                word,
                |state| state.v[1] = u128::from(input),
                u128::from(expected),
            );
        }
    }
}

#[test]
fn qemu_pinned_binary16_scalar_moves() {
    // FMOV Hd,Hn, FMOV Hd,#1.0, FMOV Hd,Wn and FMOV Wd,Hn.
    for input in [0x3C00u16, 0x7E01, 0x8001, 0xFC01] {
        check_v0(
            "fmov h,h",
            FMOV_HH,
            |state| state.v[1] = u128::from(input),
            u128::from(input),
        );
    }
    check_v0("fmov h,#1.0", FMOV_HIMM, |_| {}, u128::from(0x3C00u16));
    for gpr in [0x1234_5678u64, 0xFFFF_FFFF, 0x0000_3C00] {
        check_v0(
            "fmov h,w",
            FMOV_HW,
            |state| state.x[1] = gpr,
            u128::from(gpr as u16),
        );
    }
    for input in [0x7E01u16, 0x8000, 0x3C00] {
        check_x0(
            "fmov w,h",
            FMOV_WH,
            |state| state.v[1] = u128::from(input),
            u64::from(input),
        );
    }
    // The 64-bit GPR forms take or produce the same low 16 bits (qemu-captured).
    for gpr in [0x1234_5678_9ABC_DEF0u64, u64::MAX, 0x0000_0000_0000_3C00] {
        check_v0(
            "fmov h,x",
            FMOV_HX,
            |state| state.x[1] = gpr,
            u128::from(gpr as u16),
        );
    }
    for input in [0x7E01u16, 0xFFFF, 0x0000] {
        check_x0(
            "fmov x,h",
            FMOV_XH,
            |state| state.v[1] = u128::from(input),
            u64::from(input),
        );
    }
}

#[test]
fn qemu_pinned_binary16_scalar_conversions() {
    // binary16 -> binary32 is exact; the NaN payload moves into the high fraction bits.
    let widen32: &[(u16, u32)] = &[
        (0x3C00, 0x3F80_0000),
        (0x0001, 0x3380_0000),
        (0x03FF, 0x387F_C000),
        (0x0400, 0x3880_0000),
        (0x7BFF, 0x477F_E000),
        (0x8001, 0xB380_0000),
        (0x7C00, 0x7F80_0000),
        (0xFC00, 0xFF80_0000),
        (0x7E00, 0x7FC0_0000),
        (0x7E01, 0x7FC0_2000),
        (0x7C01, 0x7FC0_2000),
    ];
    for &(input, expected) in widen32 {
        let model = fp::convert(
            FpConvertOp::WidenHalf,
            Type::F16,
            Type::F32,
            u64::from(input),
        );
        assert_eq!(model, u64::from(expected), "fcvt s,h {input:#06x}: model");
        check_v0(
            "fcvt s,h",
            FCVT_SH,
            |state| state.v[1] = u128::from(input),
            u128::from(expected),
        );
    }
    // binary16 -> binary64 is the same exact value; the captured NaN payloads are qemu's.
    let widen64: &[(u16, u64)] = &[
        (0x3C00, 0x3FF0_0000_0000_0000),
        (0x0001, 0x3E70_0000_0000_0000),
        (0x7E01, 0x7FF8_0400_0000_0000),
        (0x7C01, 0x7FF8_0400_0000_0000),
        (0x7E00, 0x7FF8_0000_0000_0000),
        (0xFC01, 0xFFF8_0400_0000_0000),
    ];
    for &(input, expected) in widen64 {
        let wide = fp::convert(
            FpConvertOp::WidenHalf,
            Type::F16,
            Type::F32,
            u64::from(input),
        );
        let model = fp::convert(FpConvertOp::Widen, Type::F32, Type::F64, wide);
        assert_eq!(model, expected, "fcvt d,h {input:#06x}: model");
        check_v0(
            "fcvt d,h",
            FCVT_DH,
            |state| state.v[1] = u128::from(input),
            u128::from(expected),
        );
    }
    // binary32 -> binary16, including the halfway ties-even cases, subnormal underflow and
    // overflow to infinity.
    let narrow32: &[(u32, u16)] = &[
        (0x3F80_0000, 0x3C00),
        (0x3F80_1000, 0x3C00),
        (0x3F80_0800, 0x3C00),
        (0x3F80_2000, 0x3C01),
        (0xBF80_2000, 0xBC01),
        (0x3380_0000, 0x0001),
        (0x3300_0000, 0x0000),
        (0x3300_0001, 0x0001),
        (0x477F_E000, 0x7BFF),
        (0x477F_F000, 0x7C00),
        (0x7FC0_2000, 0x7E01),
        (0x7F80_2000, 0x7E01),
        (0xBF80_2000, 0xBC01),
    ];
    for &(input, expected) in narrow32 {
        let model = fp::convert(
            FpConvertOp::NarrowHalf,
            Type::F32,
            Type::F16,
            u64::from(input),
        );
        assert_eq!(model, u64::from(expected), "fcvt h,s {input:#010x}: model");
        check_v0(
            "fcvt h,s",
            FCVT_HS,
            |state| state.v[1] = u128::from(input),
            u128::from(expected),
        );
    }
    // binary64 -> binary16: the two rows that a binary64 -> binary32 -> binary16 double
    // rounding would get wrong. The round-to-odd intermediate is what makes them exact.
    // The bit patterns are the qemu-captured inputs: 1.0, three values around the 1.0
    // half midpoint, 2^-25/2^-27 and two values just above 2^-25, the overflow threshold and
    // max finite, and a negative midpoint.
    let narrow64: &[(u64, u16)] = &[
        (0x3FF0_0000_0000_0000, 0x3C00),
        (0x3FF0_0200_0000_0000, 0x3C00),
        (0x3FF0_0200_0000_1000, 0x3C01),
        (0x3FF0_01FF_FFFF_F000, 0x3C00),
        (0x3E60_0000_0000_0000, 0x0000),
        (0x3E60_0000_0002_0000, 0x0001),
        (0x3E40_0000_0000_0000, 0x0000),
        (0x40EF_FE00_0000_0000, 0x7C00),
        (0x40EF_FC00_0000_0000, 0x7BFF),
        (0xBFF0_0200_0000_0000, 0xBC00),
        (0x3FF8_0000_0000_0000, 0x3E00),
    ];
    for &(input, expected) in narrow64 {
        let odd = fp::convert(FpConvertOp::NarrowOdd, Type::F64, Type::F32, input);
        let model = fp::convert(FpConvertOp::NarrowHalf, Type::F32, Type::F16, odd);
        assert_eq!(model, u64::from(expected), "fcvt h,d {input:#018x}: model");
        check_v0(
            "fcvt h,d",
            FCVT_HD,
            |state| state.v[1] = u128::from(input),
            u128::from(expected),
        );
    }
}
fn packed_binary_case(
    label: &str,
    word: u32,
    op: FpBinaryOp,
    lanes: u8,
    a: u128,
    b: u128,
    expected: u128,
) {
    let model = fp::packed_binary(op, 16, lanes, a, b);
    assert_eq!(
        model, expected,
        "{label}: per-lane model disagrees with qemu"
    );
    check_v0(
        label,
        word,
        |state| {
            state.v[1] = a;
            state.v[2] = b;
        },
        expected,
    );
}

fn packed_unary_case(label: &str, word: u32, op: FpUnaryOp, lanes: u8, a: u128, expected: u128) {
    let model = fp::packed_unary(op, 16, lanes, a);
    assert_eq!(
        model, expected,
        "{label}: per-lane model disagrees with qemu"
    );
    check_v0(label, word, |state| state.v[1] = a, expected);
}

#[test]
fn qemu_pinned_binary16_packed_arithmetic() {
    // Three qemu-captured lane vectors: ordinary values, subnormals/infinities, and the NaN
    // priority mixes.
    let a0 = lanes8([
        0x3C00, 0x4000, 0xC200, 0x3800, 0x7BFF, 0xFBFF, 0x0000, 0x8000,
    ]);
    let b0 = lanes8([
        0x3C00, 0x3C00, 0x3C00, 0x4000, 0x3C00, 0x3C00, 0x3C00, 0x3C00,
    ]);
    let a1 = lanes8([
        0x0001, 0x03FF, 0x0400, 0x8001, 0x7C00, 0xFC00, 0x7E00, 0x7C01,
    ]);
    let b1 = lanes8([
        0x3C00, 0x4000, 0x3800, 0xBC00, 0x3C00, 0x3C00, 0x3C00, 0x3C00,
    ]);
    let a2 = lanes8([
        0x7E01, 0x7C02, 0x7C03, 0x7E04, 0x3C00, 0x4000, 0x3800, 0x4200,
    ]);
    let b2 = lanes8([
        0x7C02, 0x7E01, 0x7C02, 0x7E01, 0x3C00, 0x4000, 0x3800, 0x4200,
    ]);
    let cases: &[(u32, FpBinaryOp, u128, u128, [u16; 8])] = &[
        (
            FADD_8H,
            FpBinaryOp::Add,
            a0,
            b0,
            [
                0x4000, 0x4200, 0xC000, 0x4100, 0x7BFF, 0xFBFF, 0x3C00, 0x3C00,
            ],
        ),
        (
            FADD_8H,
            FpBinaryOp::Add,
            a1,
            b1,
            [
                0x3C00, 0x4000, 0x3800, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0x7E01,
            ],
        ),
        (
            FADD_8H,
            FpBinaryOp::Add,
            a2,
            b2,
            [
                0x7E02, 0x7E02, 0x7E03, 0x7E04, 0x4000, 0x4400, 0x3C00, 0x4600,
            ],
        ),
        (
            FSUB_8H,
            FpBinaryOp::Sub,
            a0,
            b0,
            [
                0x0000, 0x3C00, 0xC400, 0xBE00, 0x7BFF, 0xFBFF, 0xBC00, 0xBC00,
            ],
        ),
        (
            FSUB_8H,
            FpBinaryOp::Sub,
            a1,
            b1,
            [
                0xBC00, 0xC000, 0xB800, 0x3C00, 0x7C00, 0xFC00, 0x7E00, 0x7E01,
            ],
        ),
        (
            FSUB_8H,
            FpBinaryOp::Sub,
            a2,
            b2,
            [
                0x7E02, 0x7E02, 0x7E03, 0x7E04, 0x0000, 0x0000, 0x0000, 0x0000,
            ],
        ),
        (
            FMUL_8H,
            FpBinaryOp::Mul,
            a0,
            b0,
            [
                0x3C00, 0x4000, 0xC200, 0x3C00, 0x7BFF, 0xFBFF, 0x0000, 0x8000,
            ],
        ),
        (
            FMUL_8H,
            FpBinaryOp::Mul,
            a1,
            b1,
            [
                0x0001, 0x07FE, 0x0200, 0x0001, 0x7C00, 0xFC00, 0x7E00, 0x7E01,
            ],
        ),
        (
            FMUL_8H,
            FpBinaryOp::Mul,
            a2,
            b2,
            [
                0x7E02, 0x7E02, 0x7E03, 0x7E04, 0x3C00, 0x4400, 0x3400, 0x4880,
            ],
        ),
        (
            FDIV_8H,
            FpBinaryOp::Div,
            a0,
            b0,
            [
                0x3C00, 0x4000, 0xC200, 0x3400, 0x7BFF, 0xFBFF, 0x0000, 0x8000,
            ],
        ),
        (
            FDIV_8H,
            FpBinaryOp::Div,
            a1,
            b1,
            [
                0x0001, 0x0200, 0x0800, 0x0001, 0x7C00, 0xFC00, 0x7E00, 0x7E01,
            ],
        ),
        (
            FDIV_8H,
            FpBinaryOp::Div,
            a2,
            b2,
            [
                0x7E02, 0x7E02, 0x7E03, 0x7E04, 0x3C00, 0x3C00, 0x3C00, 0x3C00,
            ],
        ),
    ];
    for &(word, op, a, b, expected) in cases {
        packed_binary_case(op.name(), word, op, 8, a, b, lanes8(expected));
    }
    // The `.4h` forms touch the low four lanes and zero the rest of the container.
    packed_binary_case(
        "fadd .4h",
        FADD_4H,
        FpBinaryOp::Add,
        4,
        a0,
        b0,
        lanes8([0x4000, 0x4200, 0xC000, 0x4100, 0, 0, 0, 0]),
    );
    packed_binary_case(
        "fadd .4h subnormals",
        FADD_4H,
        FpBinaryOp::Add,
        4,
        a1,
        b1,
        lanes8([0x3C00, 0x4000, 0x3800, 0xBC00, 0, 0, 0, 0]),
    );
}

#[test]
fn qemu_pinned_binary16_packed_unary() {
    let a0 = lanes8([
        0x3C00, 0x4000, 0xC200, 0x3800, 0x7BFF, 0xFBFF, 0x0000, 0x8000,
    ]);
    let a1 = lanes8([
        0x0001, 0x03FF, 0x0400, 0x8001, 0x7C00, 0xFC00, 0x7E00, 0x7C01,
    ]);
    let a2 = lanes8([
        0x7E01, 0x7C02, 0x7C03, 0x7E04, 0x3C00, 0x4000, 0x3800, 0x4200,
    ]);
    let cases: &[(u32, FpUnaryOp, u128, [u16; 8])] = &[
        (
            FABS_8H,
            FpUnaryOp::Abs,
            a0,
            [
                0x3C00, 0x4000, 0x4200, 0x3800, 0x7BFF, 0x7BFF, 0x0000, 0x0000,
            ],
        ),
        (
            FABS_8H,
            FpUnaryOp::Abs,
            a1,
            [
                0x0001, 0x03FF, 0x0400, 0x0001, 0x7C00, 0x7C00, 0x7E00, 0x7C01,
            ],
        ),
        (
            FABS_8H,
            FpUnaryOp::Abs,
            a2,
            [
                0x7E01, 0x7C02, 0x7C03, 0x7E04, 0x3C00, 0x4000, 0x3800, 0x4200,
            ],
        ),
        (
            FNEG_8H,
            FpUnaryOp::Neg,
            a0,
            [
                0xBC00, 0xC000, 0x4200, 0xB800, 0xFBFF, 0x7BFF, 0x8000, 0x0000,
            ],
        ),
        (
            FNEG_8H,
            FpUnaryOp::Neg,
            a1,
            [
                0x8001, 0x83FF, 0x8400, 0x0001, 0xFC00, 0x7C00, 0xFE00, 0xFC01,
            ],
        ),
        (
            FNEG_8H,
            FpUnaryOp::Neg,
            a2,
            [
                0xFE01, 0xFC02, 0xFC03, 0xFE04, 0xBC00, 0xC000, 0xB800, 0xC200,
            ],
        ),
        (
            FSQRT_8H,
            FpUnaryOp::Sqrt,
            a0,
            [
                0x3C00, 0x3DA8, 0x7E00, 0x39A8, 0x5BFF, 0x7E00, 0x0000, 0x8000,
            ],
        ),
        (
            FSQRT_8H,
            FpUnaryOp::Sqrt,
            a1,
            [
                0x0C00, 0x1FFF, 0x2000, 0x7E00, 0x7C00, 0x7E00, 0x7E00, 0x7E01,
            ],
        ),
        (
            FSQRT_8H,
            FpUnaryOp::Sqrt,
            a2,
            [
                0x7E01, 0x7E02, 0x7E03, 0x7E04, 0x3C00, 0x3DA8, 0x39A8, 0x3EEE,
            ],
        ),
    ];
    for &(word, op, a, expected) in cases {
        packed_unary_case(op.name(), word, op, 8, a, lanes8(expected));
    }
    packed_unary_case(
        "fsqrt .4h",
        FSQRT_4H,
        FpUnaryOp::Sqrt,
        4,
        a0,
        lanes8([0x3C00, 0x3DA8, 0x7E00, 0x39A8, 0, 0, 0, 0]),
    );
    packed_unary_case(
        "fabs .4h",
        FABS_4H,
        FpUnaryOp::Abs,
        4,
        a1,
        lanes8([0x0001, 0x03FF, 0x0400, 0x0001, 0, 0, 0, 0]),
    );
}

#[test]
fn qemu_pinned_binary16_packed_conversions() {
    // FCVTL widens the low four halfwords to four binary32 lanes.
    let a1 = lanes8([
        0x0001, 0x03FF, 0x0400, 0x8001, 0x7C00, 0xFC00, 0x7E00, 0x7C01,
    ]);
    let a2 = lanes8([
        0x7E01, 0x7C02, 0x7C03, 0x7E04, 0x3C00, 0x4000, 0x3800, 0x4200,
    ]);
    let wide1 = lanes8([
        0x0000, 0x3380, 0xC000, 0x387F, 0x0000, 0x3880, 0x0000, 0xB380,
    ]);
    let wide2 = lanes8([
        0x2000, 0x7FC0, 0x4000, 0x7FC0, 0x6000, 0x7FC0, 0x8000, 0x7FC0,
    ]);
    for &(label, word, input, expected) in &[
        ("fcvtl", FCVTL, a1, wide1),
        ("fcvtl nans", FCVTL, a2, wide2),
    ] {
        let model = fp::packed_convert(FpConvertOp::WidenHalf, 16, 32, 4, input);
        assert_eq!(model, expected, "{label}: model");
        check_v0(label, word, |state| state.v[1] = input, expected);
    }
    // FCVTL2 widens the high four halfwords.
    let wide_hi1 = lanes8([
        0x0000, 0x7F80, 0x0000, 0xFF80, 0x0000, 0x7FC0, 0x2000, 0x7FC0,
    ]);
    let wide_hi2 = lanes8([
        0x0000, 0x3F80, 0x0000, 0x4000, 0x0000, 0x3F00, 0x0000, 0x4040,
    ]);
    for &(label, input, expected) in &[("fcvtl2", a1, wide_hi1), ("fcvtl2 values", a2, wide_hi2)] {
        check_v0(label, FCVTL2, |state| state.v[1] = input, expected);
    }
    // FCVTN narrows four binary32 lanes into the low four halfwords and zeroes the rest.
    // The four binary32 lanes of the qemu case-0 input: 0x40003c00, 0x3800c200,
    // 0xfbff7bff and 0x80000000.
    let f32_case0 = u128::from(0x4000_3C00u32)
        | (u128::from(0x3800_C200u32) << 32)
        | (u128::from(0xFBFF_7BFFu32) << 64)
        | (u128::from(0x8000_0000u32) << 96);
    let narrow0 = lanes8([0x4002, 0x0203, 0xFC00, 0x8000, 0, 0, 0, 0]);
    let model = fp::packed_convert(FpConvertOp::NarrowHalf, 32, 16, 4, f32_case0);
    assert_eq!(model, narrow0, "fcvtn: model");
    check_v0("fcvtn", FCVTN, |state| state.v[1] = f32_case0, narrow0);
    // FCVTN2 writes the high four halfwords and preserves the low four of Vd.
    let f32_mid = u128::from(0x3F80_0000u32)
        | (u128::from(0x3F80_1000u32) << 32)
        | (u128::from(0x3300_0000u32) << 64)
        | (u128::from(0x5020_0000u32) << 96);
    let preset = lanes8([
        0x2211, 0x4433, 0x6655, 0x8877, 0xAA99, 0xCCBB, 0xEEDD, 0x00FF,
    ]);
    let expected = lanes8([
        0x2211, 0x4433, 0x6655, 0x8877, 0x3C00, 0x3C00, 0x0000, 0x7C00,
    ]);
    let converted = fp::packed_convert(FpConvertOp::NarrowHalf, 32, 16, 4, f32_mid);
    let mut model = preset;
    for index in 0..4u8 {
        let lane = fp::lane_get(converted, 16, index);
        fp::lane_put(&mut model, 16, index + 4, lane);
    }
    assert_eq!(model, expected, "fcvtn2: model");
    check_v0(
        "fcvtn2",
        FCVTN2,
        |state| {
            state.v[0] = preset;
            state.v[1] = f32_mid;
        },
        expected,
    );
}
/// A lane sweep: every operation runs over a set of edge lanes, and the backend result is
/// compared with the per-lane model (which the qemu-pinned tests above establish).
#[test]
fn binary16_packed_arithmetic_matches_the_per_lane_model() {
    let values: &[u16] = &[
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0x3C00, 0xBC00, 0x4000, 0x7BFF,
        0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7E01, 0x7C01, 0x0003, 0x0401, 0x4200,
    ];
    let operators: &[(FpBinaryOp, u32)] = &[
        (FpBinaryOp::Add, FADD_8H),
        (FpBinaryOp::Sub, FSUB_8H),
        (FpBinaryOp::Mul, FMUL_8H),
        (FpBinaryOp::Div, FDIV_8H),
    ];
    for &(op, word) in operators {
        for (index, &left) in values.iter().enumerate() {
            let right = values[(index + 1) % values.len()];
            let third = values[(index * 7 + 3) % values.len()];
            let fourth = values[(index * 5 + 11) % values.len()];
            let a = lanes8([left, right, third, fourth, left, fourth, third, right]);
            let b = lanes8([right, left, fourth, third, fourth, left, right, third]);
            let expected = fp::packed_binary(op, 16, 8, a, b);
            check_v0(
                op.name(),
                word,
                |state| {
                    state.v[1] = a;
                    state.v[2] = b;
                },
                expected,
            );
            // The .4h form is the low half of the same computation with the upper half zeroed.
            let expected4 = fp::packed_binary(op, 16, 4, a, b);
            check_v0(
                "packed .4h",
                FADD_4H + (word - FADD_8H),
                |state| {
                    state.v[1] = a;
                    state.v[2] = b;
                },
                expected4,
            );
        }
    }
}

#[test]
fn binary16_packed_unary_matches_the_per_lane_model() {
    let values: &[u16] = &[
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0x3C00, 0xBC00, 0x4000, 0x7BFF,
        0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7E01, 0x7C01, 0x0003, 0x0401, 0x4200,
    ];
    for &(op, word) in &[
        (FpUnaryOp::Abs, FABS_8H),
        (FpUnaryOp::Neg, FNEG_8H),
        (FpUnaryOp::Sqrt, FSQRT_8H),
    ] {
        for (index, &lane) in values.iter().enumerate() {
            let second = values[(index + 3) % values.len()];
            let third = values[(index + 7) % values.len()];
            let fourth = values[(index + 9) % values.len()];
            let a = lanes8([lane, second, third, fourth, lane, fourth, third, second]);
            let expected = fp::packed_unary(op, 16, 8, a);
            check_v0(op.name(), word, |state| state.v[1] = a, expected);
        }
    }
}

#[test]
fn binary16_packed_conversions_match_the_per_lane_model() {
    // Four lanes per lift: a spread of finite values, subnormals, infinities and NaNs.
    let words: &[u16] = &[
        0x0000, 0x0001, 0x03FF, 0x0400, 0x3800, 0x3BFF, 0x3C00, 0x3C01, 0x4000, 0x7BFF, 0x7C00,
        0xFC00, 0x7E00, 0x7E01, 0x7C01, 0x8000, 0x8001, 0xFBFF, 0x4200, 0x0401,
    ];
    for chunk in words.chunks(4) {
        let a = lanes8([chunk[0], chunk[1], chunk[2], chunk[3], 0, 0, 0, 0]);
        let expected = fp::packed_convert(FpConvertOp::WidenHalf, 16, 32, 4, a);
        check_v0("fcvtl sweep", FCVTL, |state| state.v[1] = a, expected);
        // FCVTL2 widens the high four lanes.
        let high = a << 64;
        check_v0("fcvtl2 sweep", FCVTL2, |state| state.v[1] = high, expected);
    }
    // binary32 -> binary16: a spread of finite, subnormal, infinity and NaN lanes.
    let f32_bits: &[u32] = &[
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x3380_0000,
        0x3300_0000,
        0x3F80_0000,
        0x3F80_1000,
        0x3F80_2000,
        0xBF80_2000,
        0x4000_0000,
        0x477F_E000,
        0x477F_F000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0x7FC0_2000,
        0x7F80_2000,
        0x4049_0FDB,
        0x4120_0000,
        0x0040_0000,
    ];
    for chunk in f32_bits.chunks(4) {
        let a = u128::from(chunk[0])
            | (u128::from(chunk[1]) << 32)
            | (u128::from(chunk[2]) << 64)
            | (u128::from(chunk[3]) << 96);
        let expected = fp::packed_convert(FpConvertOp::NarrowHalf, 32, 16, 4, a);
        check_v0("fcvtn sweep", FCVTN, |state| state.v[1] = a, expected);
    }
}

#[test]
fn binary16_regions_carry_the_fpcr_guard() {
    // Binary16 arithmetic depends on FPCR (rounding and FPCR.FZ16) exactly like the binary
    // forms, so a region that computes with it must decline a non-default environment instead
    // of running with the host's semantics.
    for word in [FADD_H, FADD_8H, FSQRT_H, FSQRT_8H, FCVT_SH] {
        let words = [word, exit_branch()];
        let source = code_memory(&words);
        let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
            .unwrap_or_else(|error| panic!("word {word:#010x}: lift failed: {error}"));
        region
            .exits
            .iter()
            .find(|exit| exit.pc.is_none() && exit.target_reg.is_none())
            .unwrap_or_else(|| panic!("word {word:#010x}: no guard exit"));
        for fpcr in [0x0040_0000u32, 0x0100_0000, 1, 0x0080_0000] {
            let mut state = initial_state(17);
            state.fpcr = fpcr;
            state.v[1] = lanes8([0x3C00; 8]);
            state.v[2] = lanes8([0x3C00; 8]);
            let mut mem = source.clone();
            let stop = run_ir_stop(&region, &mut state, &mut mem).unwrap();
            assert!(
                stop.target_reg.is_none(),
                "the guard exit has no target register"
            );
            for kind in ALLOCATORS {
                let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
                let compiled = compile_function(&region.function, &config).unwrap();
                let runner = CompiledRunner::new(&compiled).unwrap();
                let mut actual = initial_state(17);
                actual.fpcr = fpcr;
                actual.v[1] = lanes8([0x3C00; 8]);
                actual.v[2] = lanes8([0x3C00; 8]);
                let mut memory = source.clone();
                let exit = runner.run(&mut actual, &mut memory.bytes);
                let site = compiled.exits.get(exit.site as usize).unwrap();
                assert_eq!(
                    site.pc, None,
                    "word {word:#010x}: fpcr {fpcr:#x} must guard"
                );
            }
        }
    }
}
#[test]
fn qemu_pinned_binary16_vector_moves() {
    // FMOV Vd.4H/8H, #imm (FEAT_FP16): the scalar expansion replicated by Q; qemu-captured.
    check_v0(
        "fmov .4h #1.0",
        0x0F03_FE00,
        |_| {},
        lanes8([0x3C00, 0x3C00, 0x3C00, 0x3C00, 0, 0, 0, 0]),
    );
    check_v0("fmov .8h #2.0", 0x4F00_FC00, |_| {}, lanes8([0x4000; 8]));
    check_v0(
        "fmov .4h #-1.5",
        0x0F07_FF00,
        |_| {},
        lanes8([0xBE00, 0xBE00, 0xBE00, 0xBE00, 0, 0, 0, 0]),
    );
}

// Scalar binary16 min/max and compare words (-march=armv8.6-a+fp16).
const FMAX_H: u32 = 0x1EE2_4820;
const FMIN_H: u32 = 0x1EE2_5820;
const FMAXNM_H: u32 = 0x1EE2_6820;
const FMINNM_H: u32 = 0x1EE2_7820;
const FCMEQ_H: u32 = 0x5E42_2420;
const FCMGE_H: u32 = 0x7E42_2420;
const FCMGT_H: u32 = 0x7EC2_2420;
const FACGE_H: u32 = 0x7E42_2C20;
const FACGT_H: u32 = 0x7EC2_2C20;
const FCMGT0_H: u32 = 0x5EF8_C820;
const FCMGE0_H: u32 = 0x7EF8_C820;
const FCMEQ0_H: u32 = 0x5EF8_D820;
const FCMLE0_H: u32 = 0x7EF8_D820;
const FCMLT0_H: u32 = 0x5EF8_E820;
const FADDP_H: u32 = 0x5E30_D820;
const FABD_H: u32 = 0x7EC2_1420;
const FRINTN_H: u32 = 0x1EE4_4020;
const FRINTP_H: u32 = 0x1EE4_C020;
const FRINTM_H: u32 = 0x1EE5_4020;
const FRINTZ_H: u32 = 0x1EE5_C020;
const FRINTA_H: u32 = 0x1EE6_4020;
const FRINTX_H: u32 = 0x1EE7_4020;
const FRINTI_H: u32 = 0x1EE7_C020;

// Packed binary16 min/max, compare, pairwise and rounding words.
const FMAX_8H: u32 = 0x4E42_3420;
const FMIN_8H: u32 = 0x4EC2_3420;
const FMAXNM_8H: u32 = 0x4E42_0420;
const FMINNM_8H: u32 = 0x4EC2_0420;
const FCMEQ_8H: u32 = 0x4E42_2420;
const FCMGE_8H: u32 = 0x6E42_2420;
const FCMGT_8H: u32 = 0x6EC2_2420;
const FACGE_8H: u32 = 0x6E42_2C20;
const FACGT_8H: u32 = 0x6EC2_2C20;
const FCMGT0_8H: u32 = 0x4EF8_C820;
const FCMGE0_8H: u32 = 0x6EF8_C820;
const FCMEQ0_8H: u32 = 0x4EF8_D820;
const FCMLE0_8H: u32 = 0x6EF8_D820;
const FCMLT0_8H: u32 = 0x4EF8_E820;
const FADDP_8H: u32 = 0x6E42_1420;
const FADDP_4H: u32 = 0x2E42_1420;
const FABD_8H: u32 = 0x6EC2_1420;
const FRINTN_8H: u32 = 0x4E79_8820;
const FRINTP_8H: u32 = 0x4EF9_8820;
const FRINTM_8H: u32 = 0x4E79_9820;
const FRINTZ_8H: u32 = 0x4EF9_9820;
const FRINTA_8H: u32 = 0x6E79_8820;
const FRINTX_8H: u32 = 0x6E79_9820;
const FRINTI_8H: u32 = 0x6EF9_9820;
const FRINTN_4H: u32 = 0x0E79_8820;

// Scalar half <-> integer conversions.
const FCVTNS_W: u32 = 0x1EE0_0020;
const FCVTNU_W: u32 = 0x1EE1_0020;
const FCVTPS_W: u32 = 0x1EE8_0020;
const FCVTPU_W: u32 = 0x1EE9_0020;
const FCVTMS_W: u32 = 0x1EF0_0020;
const FCVTMU_W: u32 = 0x1EF1_0020;
const FCVTAS_W: u32 = 0x1EE4_0020;
const FCVTAU_W: u32 = 0x1EE5_0020;
const FCVTZS_W: u32 = 0x1EF8_0020;
const FCVTZU_W: u32 = 0x1EF9_0020;
const FCVTNS_X: u32 = 0x9EE0_0020;
const FCVTZS_X: u32 = 0x9EF8_0020;
const FCVTZU_X: u32 = 0x9EF9_0020;
const SCVTF_W: u32 = 0x1EE2_0020;
const UCVTF_W: u32 = 0x1EE3_0020;
const SCVTF_X: u32 = 0x9EE2_0020;
const UCVTF_X: u32 = 0x9EE3_0020;

// Packed half <-> 16-bit integer conversions.
const FCVTNS_8H: u32 = 0x4E79_A820;
const FCVTNU_8H: u32 = 0x6E79_A820;
const FCVTPS_8H: u32 = 0x4EF9_A820;
const FCVTPU_8H: u32 = 0x6EF9_A820;
const FCVTMS_8H: u32 = 0x4E79_B820;
const FCVTMU_8H: u32 = 0x6E79_B820;
const FCVTAS_8H: u32 = 0x4E79_C820;
const FCVTAU_8H: u32 = 0x6E79_C820;
const FCVTZS_8H: u32 = 0x4EF9_B820;
const FCVTZU_8H: u32 = 0x6EF9_B820;
const SCVTF_8H: u32 = 0x4E79_D820;
const UCVTF_8H: u32 = 0x6E79_D820;
const SCVTF_4H: u32 = 0x0E79_D820;

fn pack128(low: u64, high: u64) -> u128 {
    u128::from(low) | (u128::from(high) << 64)
}

fn scalar_half_to_int_model(
    round: Option<FpUnaryOp>,
    unsigned: bool,
    is_64: bool,
    input: u16,
) -> u64 {
    let wide = fp::convert(
        FpConvertOp::WidenHalf,
        Type::F16,
        Type::F32,
        u64::from(input),
    );
    let rounded = match round {
        Some(op) => fp::unary(op, Type::F32, wide),
        None => wide,
    };
    let value = fp::convert(
        if unsigned {
            FpConvertOp::FCvtzu
        } else {
            FpConvertOp::FCvtzs
        },
        Type::F32,
        if is_64 { Type::I64 } else { Type::I32 },
        rounded,
    );
    if is_64 { value } else { value & 0xffff_ffff }
}

fn packed_half_to_int_model(
    round: Option<FpUnaryOp>,
    unsigned: bool,
    lanes: u8,
    input: u128,
) -> u128 {
    let mut out = 0u128;
    for index in 0..lanes {
        let lane = fp::lane_get(input, 16, index) as u16;
        let wide = fp::convert(
            FpConvertOp::WidenHalf,
            Type::F16,
            Type::F32,
            u64::from(lane),
        );
        let rounded = match round {
            Some(op) => fp::unary(op, Type::F32, wide),
            None => wide,
        };
        let raw = fp::convert(
            if unsigned {
                FpConvertOp::FCvtzu
            } else {
                FpConvertOp::FCvtzs
            },
            Type::F32,
            Type::I32,
            rounded,
        );
        let clamped = if unsigned {
            (raw as u32).min(0xffff)
        } else {
            let converted = raw as u32 as i32;
            converted.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as u32
        };
        fp::lane_put(&mut out, 16, index, u64::from(clamped as u16));
    }
    out
}

fn packed_half_from_int_model(unsigned: bool, lanes: u8, input: u128) -> u128 {
    let mut out = 0u128;
    for index in 0..lanes {
        let lane = fp::lane_get(input, 16, index);
        let extended = if unsigned {
            u64::from(lane as u16)
        } else {
            u64::from(lane as u16 as i16 as i32 as u32)
        };
        let converted = fp::convert(
            if unsigned {
                FpConvertOp::UCvtf
            } else {
                FpConvertOp::SCvtf
            },
            Type::I32,
            Type::F16,
            extended,
        );
        fp::lane_put(&mut out, 16, index, converted);
    }
    out
}

fn packed_half_round_model(op: FpUnaryOp, lanes: u8, input: u128) -> u128 {
    fp::packed_unary(op, 16, lanes, input)
}

fn half_compare_mask(pred: FpCmpPred, a: u16, b: u16) -> u128 {
    if fp::compare(pred, Type::F16, u64::from(a), u64::from(b)) {
        0xffff
    } else {
        0
    }
}

#[test]
fn qemu_pinned_binary16_scalar_minmax() {
    // FMAX/FMIN follow the half-encoding NaN order and the signed-zero rule; the numeric forms
    // replace a lone quiet NaN with the identity. All rows are qemu captures.
    let cases: &[(u32, FpBinaryOp, u16, u16, u16)] = &[
        (FMAX_H, FpBinaryOp::Max, 0x0000, 0x8000, 0x0000),
        (FMAX_H, FpBinaryOp::Max, 0x8000, 0x0000, 0x0000),
        (FMIN_H, FpBinaryOp::Min, 0x0000, 0x8000, 0x8000),
        (FMIN_H, FpBinaryOp::Min, 0x8000, 0x0000, 0x8000),
        (FMAX_H, FpBinaryOp::Max, 0x3C00, 0xBC00, 0x3C00),
        (FMIN_H, FpBinaryOp::Min, 0x3C00, 0xBC00, 0xBC00),
        (FMAX_H, FpBinaryOp::Max, 0x7E01, 0x7C02, 0x7E02),
        (FMAX_H, FpBinaryOp::Max, 0x7C02, 0x7E01, 0x7E02),
        (FMAX_H, FpBinaryOp::Max, 0x3C00, 0x3C01, 0x3C01),
        (FMIN_H, FpBinaryOp::Min, 0x3C00, 0x3C01, 0x3C00),
        (FMAX_H, FpBinaryOp::Max, 0x7C00, 0x3C00, 0x7C00),
        (FMIN_H, FpBinaryOp::Min, 0x7C00, 0x3C00, 0x3C00),
        (FMAX_H, FpBinaryOp::Max, 0x0001, 0x8001, 0x0001),
        (FMIN_H, FpBinaryOp::Min, 0x0001, 0x8001, 0x8001),
        (FMAXNM_H, FpBinaryOp::MaxNum, 0x7E00, 0x3C00, 0x3C00),
        (FMINNM_H, FpBinaryOp::MinNum, 0x7E00, 0x3C00, 0x3C00),
        (FMAXNM_H, FpBinaryOp::MaxNum, 0x3C00, 0x7E01, 0x3C00),
        (FMINNM_H, FpBinaryOp::MinNum, 0x7E01, 0x3C00, 0x3C00),
        (FMAXNM_H, FpBinaryOp::MaxNum, 0x7C00, 0x3C00, 0x7C00),
        (FMINNM_H, FpBinaryOp::MinNum, 0x7C00, 0x3C00, 0x3C00),
    ];
    for &(word, op, a, b, expected) in cases {
        scalar_binary(op.name(), word, op, a, b, expected);
    }
}

#[test]
fn qemu_pinned_binary16_scalar_compares() {
    // Register compares produce a 16-bit all-ones mask; the compares against #0.0 include the
    // -0.0 == +0.0 row and the unordered rows.
    let register: &[(u32, FpCmpPred, bool, u16, u16, u16)] = &[
        (FCMEQ_H, FpCmpPred::Eq, false, 0x3C00, 0x3C00, 0xFFFF),
        (FCMEQ_H, FpCmpPred::Eq, false, 0x0000, 0x8000, 0xFFFF),
        (FCMEQ_H, FpCmpPred::Eq, false, 0x3C00, 0x4000, 0x0000),
        (FCMEQ_H, FpCmpPred::Eq, false, 0x7E00, 0x3C00, 0x0000),
        (FCMGE_H, FpCmpPred::Ge, false, 0x3C00, 0xBC00, 0xFFFF),
        (FCMGE_H, FpCmpPred::Ge, false, 0x3C00, 0x4000, 0x0000),
        (FCMGT_H, FpCmpPred::Gt, false, 0x3C00, 0xBC00, 0xFFFF),
        (FCMGT_H, FpCmpPred::Gt, false, 0x0000, 0x8000, 0x0000),
        (FACGE_H, FpCmpPred::Ge, true, 0x3C00, 0xBC00, 0xFFFF),
        (FACGE_H, FpCmpPred::Ge, true, 0x3C00, 0x4000, 0x0000),
        (FACGT_H, FpCmpPred::Gt, true, 0x3C00, 0xBC00, 0x0000),
        (FACGT_H, FpCmpPred::Gt, true, 0x4000, 0xBC00, 0xFFFF),
        (FACGT_H, FpCmpPred::Gt, true, 0x7C00, 0x3C00, 0xFFFF),
    ];
    for &(word, pred, absolute, a, b, expected) in register {
        let mut model_a = a;
        let mut model_b = b;
        if absolute {
            model_a &= 0x7fff;
            model_b &= 0x7fff;
        }
        let model = if fp::compare(pred, Type::F16, u64::from(model_a), u64::from(model_b)) {
            0xffff
        } else {
            0
        };
        assert_eq!(model, expected, "{pred:?} {a:#06x} {b:#06x}: model");
        check_v0(
            "scalar half compare",
            word,
            |state| {
                state.v[1] = u128::from(a);
                state.v[2] = u128::from(b);
            },
            u128::from(expected),
        );
    }
    let zero: &[(u32, FpCmpPred, u16, u16)] = &[
        (FCMGT0_H, FpCmpPred::Gt, 0x8000, 0x0000),
        (FCMGT0_H, FpCmpPred::Gt, 0x0000, 0x0000),
        (FCMGT0_H, FpCmpPred::Gt, 0x3C00, 0xFFFF),
        (FCMGE0_H, FpCmpPred::Ge, 0x8000, 0xFFFF),
        (FCMEQ0_H, FpCmpPred::Eq, 0x8000, 0xFFFF),
        (FCMEQ0_H, FpCmpPred::Eq, 0x3C00, 0x0000),
        (FCMLE0_H, FpCmpPred::Le, 0x8000, 0xFFFF),
        (FCMLE0_H, FpCmpPred::Le, 0x3C00, 0x0000),
        (FCMLT0_H, FpCmpPred::Lt, 0x8000, 0x0000),
        (FCMLT0_H, FpCmpPred::Lt, 0xBC00, 0xFFFF),
        (FCMLT0_H, FpCmpPred::Lt, 0x7E00, 0x0000),
        (FCMGT0_H, FpCmpPred::Gt, 0x7C00, 0xFFFF),
    ];
    for &(word, pred, input, expected) in zero {
        let model = half_compare_mask(pred, input, 0);
        assert_eq!(
            model,
            u128::from(expected),
            "zero compare {input:#06x}: model"
        );
        check_v0(
            "scalar half compare zero",
            word,
            |state| state.v[1] = u128::from(input),
            u128::from(expected),
        );
    }
}

#[test]
fn qemu_pinned_binary16_packed_minmax() {
    let a = pack128(0x7C02_7E01_BC00_3C00, 0x0001_7C00_8000_0000);
    let b = pack128(0x7E01_3C00_4000_3C00, 0x8001_3C00_0000_8000);
    let cases: &[(u32, FpBinaryOp, u128)] = &[
        (
            FMAX_8H,
            FpBinaryOp::Max,
            pack128(0x7E02_7E01_4000_3C00, 0x0001_7C00_0000_0000),
        ),
        (
            FMIN_8H,
            FpBinaryOp::Min,
            pack128(0x7E02_7E01_BC00_3C00, 0x8001_3C00_8000_8000),
        ),
        (
            FMAXNM_8H,
            FpBinaryOp::MaxNum,
            pack128(0x7E02_3C00_4000_3C00, 0x0001_7C00_0000_0000),
        ),
        (
            FMINNM_8H,
            FpBinaryOp::MinNum,
            pack128(0x7E02_3C00_BC00_3C00, 0x8001_3C00_8000_8000),
        ),
    ];
    for &(word, op, expected) in cases {
        packed_binary_case(op.name(), word, op, 8, a, b, expected);
    }
}

#[test]
fn qemu_pinned_binary16_packed_compares() {
    let a = pack128(0x7C02_7E01_BC00_3C00, 0x0001_7C00_8000_0000);
    let b = pack128(0x7E01_3C00_4000_3C00, 0x8001_3C00_0000_8000);
    let cases: &[(u32, FpCmpPred, bool, u128)] = &[
        (
            FCMEQ_8H,
            FpCmpPred::Eq,
            false,
            pack128(0x0000_0000_0000_FFFF, 0x0000_0000_FFFF_FFFF),
        ),
        (
            FCMGE_8H,
            FpCmpPred::Ge,
            false,
            pack128(0x0000_0000_0000_FFFF, 0xFFFF_FFFF_FFFF_FFFF),
        ),
        (
            FCMGT_8H,
            FpCmpPred::Gt,
            false,
            pack128(0x0000_0000_0000_0000, 0xFFFF_FFFF_0000_0000),
        ),
        (
            FACGE_8H,
            FpCmpPred::Ge,
            true,
            pack128(0x0000_0000_0000_FFFF, 0xFFFF_FFFF_FFFF_FFFF),
        ),
        (
            FACGT_8H,
            FpCmpPred::Gt,
            true,
            pack128(0x0000_0000_0000_0000, 0x0000_FFFF_0000_0000),
        ),
    ];
    for &(word, pred, absolute, expected) in cases {
        let model = fp::packed_cmp(pred, absolute, 16, 8, a, b);
        assert_eq!(model, expected, "{pred:?}: model");
        check_v0(
            "packed half compare",
            word,
            |state| {
                state.v[1] = a;
                state.v[2] = b;
            },
            expected,
        );
    }
    let source = pack128(0x0000_BC00_3C00_8000, 0x7E01_3C00_BE00_3E00);
    let zero_cases: &[(u32, FpCmpPred, u128)] = &[
        (FCMEQ0_8H, FpCmpPred::Eq, pack128(0xFFFF_0000_0000_FFFF, 0)),
        (
            FCMGE0_8H,
            FpCmpPred::Ge,
            pack128(0xFFFF_0000_FFFF_FFFF, 0x0000_FFFF_0000_FFFF),
        ),
        (
            FCMGT0_8H,
            FpCmpPred::Gt,
            pack128(0x0000_0000_FFFF_0000, 0x0000_FFFF_0000_FFFF),
        ),
        (
            FCMLE0_8H,
            FpCmpPred::Le,
            pack128(0xFFFF_FFFF_0000_FFFF, 0x0000_0000_FFFF_0000),
        ),
        (
            FCMLT0_8H,
            FpCmpPred::Lt,
            pack128(0x0000_FFFF_0000_0000, 0x0000_0000_FFFF_0000),
        ),
    ];
    for &(word, pred, expected) in zero_cases {
        let model = fp::packed_cmp(pred, false, 16, 8, source, 0);
        assert_eq!(model, expected, "{pred:?}: zero model");
        check_v0(
            "packed half compare zero",
            word,
            |state| state.v[1] = source,
            expected,
        );
    }
}

#[test]
fn qemu_pinned_binary16_pairwise_and_abd() {
    // Scalar FADDP halves: the pairwise sum is an ordinary half addition, and FABD is FSUB then
    // FABS on the half encodings.
    let scalar: &[(u32, u64, u64)] = &[
        (FADDP_H, 0x4000_3C00, 0x4200),
        (FADDP_H, 0xBC00_3C00, 0x0000),
        (FADDP_H, 0x7E01_3C00, 0x7E01),
        (FADDP_H, 0x7C02_7E01, 0x7E02),
        (FADDP_H, 0x8000_0000, 0x0000),
        (FABD_H, 0x4000_3C00, 0x3C00),
        (FABD_H, 0xBC00_3C00, 0x4000),
        (FABD_H, 0x7E01_3C00, 0x7E01),
        (FABD_H, 0x7C02_7E01, 0x7E02),
        (FABD_H, 0x8000_0000, 0x0000),
        (FABD_H, 0x7C00_7BFF, 0x7C00),
        (FABD_H, 0x3C01_3C00, 0x1400),
    ];
    for &(word, lanes, expected) in scalar {
        let a = (lanes & 0xffff) as u16;
        let b = (lanes >> 16) as u16;
        let model = if word == FADDP_H {
            fp::binary(FpBinaryOp::Add, Type::F16, u64::from(a), u64::from(b))
        } else {
            let difference = fp::binary(FpBinaryOp::Sub, Type::F16, u64::from(a), u64::from(b));
            fp::unary(FpUnaryOp::Abs, Type::F16, difference)
        };
        assert_eq!(model, expected, "scalar pairwise/abd model");
        if word == FADDP_H {
            check_v0(
                "scalar pairwise/abd",
                word,
                |state| state.v[1] = u128::from(lanes),
                u128::from(expected),
            );
        } else {
            check_v0(
                "scalar pairwise/abd",
                word,
                |state| {
                    state.v[1] = u128::from(a);
                    state.v[2] = u128::from(b);
                },
                u128::from(expected),
            );
        }
    }
    let a = pack128(0x7C02_7E01_BC00_3C00, 0x0001_7C00_8000_0000);
    let b = pack128(0x7E01_3C00_4000_3C00, 0x8001_3C00_0000_8000);
    let pairwise = pack128(0x7C00_0000_7E02_0000, 0x3C00_0000_7E01_4200);
    let pairwise4 = pack128(0x7E01_4200_7E02_0000, 0);
    let abd = pack128(0x7E02_7E01_4200_0000, 0x0002_7C00_0000_0000);
    let pairwise_model = fp::packed_pairwise_add(16, 8, a, b);
    assert_eq!(pairwise_model, pairwise, "packed FADDP model");
    let difference = fp::packed_binary(FpBinaryOp::Sub, 16, 8, a, b);
    let abd_model = fp::packed_unary(FpUnaryOp::Abs, 16, 8, difference);
    assert_eq!(abd_model, abd, "packed FABD model");
    check_v0(
        "faddp .8h",
        FADDP_8H,
        |state| {
            state.v[1] = a;
            state.v[2] = b;
        },
        pairwise,
    );
    check_v0(
        "faddp .4h",
        FADDP_4H,
        |state| {
            state.v[1] = a;
            state.v[2] = b;
        },
        pairwise4,
    );
    check_v0(
        "fabd .8h",
        FABD_8H,
        |state| {
            state.v[1] = a;
            state.v[2] = b;
        },
        abd,
    );
}

#[test]
fn qemu_pinned_binary16_rounding() {
    // Scalar FRINT*: the integral result, the signed-zero rules, NaN quietening (payload kept)
    // and the infinity passthrough; qemu-captured for twelve inputs.
    let inputs = [
        0x3E00u16, 0xBE00, 0x3800, 0xB800, 0x7E01, 0x7C01, 0x7C00, 0x8000, 0x0001, 0x7BFF, 0xFBFF,
        0x4200,
    ];
    let expected: &[(u32, FpUnaryOp, [u16; 12])] = &[
        (
            FRINTN_H,
            FpUnaryOp::RoundN,
            [
                0x4000, 0xC000, 0x0000, 0x8000, 0x7E01, 0x7E01, 0x7C00, 0x8000, 0x0000, 0x7BFF,
                0xFBFF, 0x4200,
            ],
        ),
        (
            FRINTP_H,
            FpUnaryOp::RoundP,
            [
                0x4000, 0xBC00, 0x3C00, 0x8000, 0x7E01, 0x7E01, 0x7C00, 0x8000, 0x3C00, 0x7BFF,
                0xFBFF, 0x4200,
            ],
        ),
        (
            FRINTM_H,
            FpUnaryOp::RoundM,
            [
                0x3C00, 0xC000, 0x0000, 0xBC00, 0x7E01, 0x7E01, 0x7C00, 0x8000, 0x0000, 0x7BFF,
                0xFBFF, 0x4200,
            ],
        ),
        (
            FRINTZ_H,
            FpUnaryOp::RoundZ,
            [
                0x3C00, 0xBC00, 0x0000, 0x8000, 0x7E01, 0x7E01, 0x7C00, 0x8000, 0x0000, 0x7BFF,
                0xFBFF, 0x4200,
            ],
        ),
        (
            FRINTA_H,
            FpUnaryOp::RoundA,
            [
                0x4000, 0xC000, 0x3C00, 0xBC00, 0x7E01, 0x7E01, 0x7C00, 0x8000, 0x0000, 0x7BFF,
                0xFBFF, 0x4200,
            ],
        ),
        (
            FRINTX_H,
            FpUnaryOp::RoundX,
            [
                0x4000, 0xC000, 0x0000, 0x8000, 0x7E01, 0x7E01, 0x7C00, 0x8000, 0x0000, 0x7BFF,
                0xFBFF, 0x4200,
            ],
        ),
        (
            FRINTI_H,
            FpUnaryOp::RoundI,
            [
                0x4000, 0xC000, 0x0000, 0x8000, 0x7E01, 0x7E01, 0x7C00, 0x8000, 0x0000, 0x7BFF,
                0xFBFF, 0x4200,
            ],
        ),
    ];
    for &(word, op, table) in expected {
        for (index, &input) in inputs.iter().enumerate() {
            let model = fp::unary(op, Type::F16, u64::from(input));
            assert_eq!(model, u64::from(table[index]), "{op:?} {input:#06x}: model");
            check_v0(
                op.name(),
                word,
                |state| state.v[1] = u128::from(input),
                u128::from(table[index]),
            );
        }
    }
    // Packed .8h FRINT*; the inputs are the same fractional values in every lane.
    let source = pack128(0xBE00_3800_B800_3E00, 0x8000_7C00_7C01_7E01);
    let packed: &[(u32, FpUnaryOp, u128)] = &[
        (
            FRINTN_8H,
            FpUnaryOp::RoundN,
            pack128(0xC000_0000_8000_4000, 0x8000_7C00_7E01_7E01),
        ),
        (
            FRINTP_8H,
            FpUnaryOp::RoundP,
            pack128(0xBC00_3C00_8000_4000, 0x8000_7C00_7E01_7E01),
        ),
        (
            FRINTM_8H,
            FpUnaryOp::RoundM,
            pack128(0xC000_0000_BC00_3C00, 0x8000_7C00_7E01_7E01),
        ),
        (
            FRINTZ_8H,
            FpUnaryOp::RoundZ,
            pack128(0xBC00_0000_8000_3C00, 0x8000_7C00_7E01_7E01),
        ),
        (
            FRINTA_8H,
            FpUnaryOp::RoundA,
            pack128(0xC000_3C00_BC00_4000, 0x8000_7C00_7E01_7E01),
        ),
        (
            FRINTX_8H,
            FpUnaryOp::RoundX,
            pack128(0xC000_0000_8000_4000, 0x8000_7C00_7E01_7E01),
        ),
        (
            FRINTI_8H,
            FpUnaryOp::RoundI,
            pack128(0xC000_0000_8000_4000, 0x8000_7C00_7E01_7E01),
        ),
    ];
    for &(word, op, expected) in packed {
        let model = packed_half_round_model(op, 8, source);
        assert_eq!(model, expected, "{op:?}: packed model");
        check_v0(op.name(), word, |state| state.v[1] = source, expected);
    }
    let narrow = pack128(0xC000_0000_8000_4000, 0);
    check_v0("frintn .4h", FRINTN_4H, |state| state.v[1] = source, narrow);
}

#[test]
#[allow(clippy::type_complexity)]
fn qemu_pinned_binary16_scalar_integer_conversions() {
    // Half -> integer: every rounding mode, the signed/unsigned pair, both destination widths,
    // and the saturation and NaN rules.
    let inputs = [
        0x3C00u16, 0x3E00, 0xBE00, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x3801, 0xB801, 0x0001,
    ];
    let expected: &[(u32, Option<FpUnaryOp>, bool, bool, [u64; 10])] = &[
        (
            FCVTNS_W,
            Some(FpUnaryOp::RoundN),
            false,
            false,
            [
                1,
                2,
                0xFFFF_FFFE,
                0xFFE0,
                0x7FFF_FFFF,
                0x8000_0000,
                0,
                1,
                0xFFFF_FFFF,
                0,
            ],
        ),
        (
            FCVTNU_W,
            Some(FpUnaryOp::RoundN),
            true,
            false,
            [1, 2, 0, 0xFFE0, 0xFFFF_FFFF, 0, 0, 1, 0, 0],
        ),
        (
            FCVTPS_W,
            Some(FpUnaryOp::RoundP),
            false,
            false,
            [
                1,
                2,
                0xFFFF_FFFF,
                0xFFE0,
                0x7FFF_FFFF,
                0x8000_0000,
                0,
                1,
                0,
                1,
            ],
        ),
        (
            FCVTPU_W,
            Some(FpUnaryOp::RoundP),
            true,
            false,
            [1, 2, 0, 0xFFE0, 0xFFFF_FFFF, 0, 0, 1, 0, 1],
        ),
        (
            FCVTMS_W,
            Some(FpUnaryOp::RoundM),
            false,
            false,
            [
                1,
                1,
                0xFFFF_FFFE,
                0xFFE0,
                0x7FFF_FFFF,
                0x8000_0000,
                0,
                0,
                0xFFFF_FFFF,
                0,
            ],
        ),
        (
            FCVTMU_W,
            Some(FpUnaryOp::RoundM),
            true,
            false,
            [1, 1, 0, 0xFFE0, 0xFFFF_FFFF, 0, 0, 0, 0, 0],
        ),
        (
            FCVTAS_W,
            Some(FpUnaryOp::RoundA),
            false,
            false,
            [
                1,
                2,
                0xFFFF_FFFE,
                0xFFE0,
                0x7FFF_FFFF,
                0x8000_0000,
                0,
                1,
                0xFFFF_FFFF,
                0,
            ],
        ),
        (
            FCVTAU_W,
            Some(FpUnaryOp::RoundA),
            true,
            false,
            [1, 2, 0, 0xFFE0, 0xFFFF_FFFF, 0, 0, 1, 0, 0],
        ),
        (
            FCVTZS_W,
            None,
            false,
            false,
            [
                1,
                1,
                0xFFFF_FFFF,
                0xFFE0,
                0x7FFF_FFFF,
                0x8000_0000,
                0,
                0,
                0,
                0,
            ],
        ),
        (
            FCVTZU_W,
            None,
            true,
            false,
            [1, 1, 0, 0xFFE0, 0xFFFF_FFFF, 0, 0, 0, 0, 0],
        ),
        (
            FCVTNS_X,
            Some(FpUnaryOp::RoundN),
            false,
            true,
            [
                1,
                2,
                0xFFFF_FFFF_FFFF_FFFE,
                0xFFE0,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0,
                1,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
            ],
        ),
        (
            FCVTZS_X,
            None,
            false,
            true,
            [
                1,
                1,
                0xFFFF_FFFF_FFFF_FFFF,
                0xFFE0,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0,
                0,
                0,
                0,
            ],
        ),
        (
            FCVTZU_X,
            None,
            true,
            true,
            [1, 1, 0, 0xFFE0, 0xFFFF_FFFF_FFFF_FFFF, 0, 0, 0, 0, 0],
        ),
    ];
    for &(word, round, unsigned, is_64, table) in expected {
        for (index, &input) in inputs.iter().enumerate() {
            let model = scalar_half_to_int_model(round, unsigned, is_64, input);
            assert_eq!(model, table[index], "half->int {input:#06x}: model");
            check_x0(
                "half to int",
                word,
                |state| state.v[1] = u128::from(input),
                table[index],
            );
        }
    }
    // Integer -> half: the source range is wider than the destination; qemu captures include
    // the values just above the half overflow threshold and both signed/unsigned extremes.
    let gprs = [
        0u64,
        1,
        0xFFFF_FFFF,
        0x1_0000,
        0x1_0001,
        0x7FFF_FFFF,
        0x8000_0000,
        u64::MAX,
        1u64 << 63,
        (1u64 << 63) + 1,
    ];
    let expected: &[(u32, bool, bool, [u16; 10])] = &[
        (
            SCVTF_W,
            false,
            false,
            [
                0x0000, 0x3C00, 0xBC00, 0x7C00, 0x7C00, 0x7C00, 0xFC00, 0xBC00, 0x0000, 0x3C00,
            ],
        ),
        (
            UCVTF_W,
            true,
            false,
            [
                0x0000, 0x3C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x0000, 0x3C00,
            ],
        ),
        (
            SCVTF_X,
            false,
            true,
            [
                0x0000, 0x3C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0xBC00, 0xFC00, 0xFC00,
            ],
        ),
        (
            UCVTF_X,
            true,
            true,
            [
                0x0000, 0x3C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00, 0x7C00,
            ],
        ),
    ];
    for &(word, unsigned, is_64, table) in expected {
        for (index, &gpr) in gprs.iter().enumerate() {
            let model = fp::convert(
                if unsigned {
                    FpConvertOp::UCvtf
                } else {
                    FpConvertOp::SCvtf
                },
                if is_64 { Type::I64 } else { Type::I32 },
                Type::F16,
                gpr,
            );
            assert_eq!(
                model,
                u64::from(table[index]),
                "int->half {gpr:#018x}: model"
            );
            check_v0(
                "int to half",
                word,
                |state| state.x[1] = gpr,
                u128::from(table[index]),
            );
        }
    }
}

#[test]
fn qemu_pinned_binary16_packed_integer_conversions() {
    // The packed forms narrow to 16-bit integer lanes, so out-of-range half values clamp to the
    // i16/u16 range rather than wrapping.
    let source = pack128(0xBE00_3E00_3C00_3C00, 0x7E00_FC00_7C00_7BFF);
    let cases: &[(u32, Option<FpUnaryOp>, bool, u128)] = &[
        (
            FCVTNS_8H,
            Some(FpUnaryOp::RoundN),
            false,
            pack128(0xFFFE_0002_0001_0001, 0x0000_8000_7FFF_7FFF),
        ),
        (
            FCVTNU_8H,
            Some(FpUnaryOp::RoundN),
            true,
            pack128(0x0000_0002_0001_0001, 0x0000_0000_FFFF_FFE0),
        ),
        (
            FCVTPS_8H,
            Some(FpUnaryOp::RoundP),
            false,
            pack128(0xFFFF_0002_0001_0001, 0x0000_8000_7FFF_7FFF),
        ),
        (
            FCVTPU_8H,
            Some(FpUnaryOp::RoundP),
            true,
            pack128(0x0000_0002_0001_0001, 0x0000_0000_FFFF_FFE0),
        ),
        (
            FCVTMS_8H,
            Some(FpUnaryOp::RoundM),
            false,
            pack128(0xFFFE_0001_0001_0001, 0x0000_8000_7FFF_7FFF),
        ),
        (
            FCVTMU_8H,
            Some(FpUnaryOp::RoundM),
            true,
            pack128(0x0000_0001_0001_0001, 0x0000_0000_FFFF_FFE0),
        ),
        (
            FCVTAS_8H,
            Some(FpUnaryOp::RoundA),
            false,
            pack128(0xFFFE_0002_0001_0001, 0x0000_8000_7FFF_7FFF),
        ),
        (
            FCVTAU_8H,
            Some(FpUnaryOp::RoundA),
            true,
            pack128(0x0000_0002_0001_0001, 0x0000_0000_FFFF_FFE0),
        ),
        (
            FCVTZS_8H,
            None,
            false,
            pack128(0xFFFF_0001_0001_0001, 0x0000_8000_7FFF_7FFF),
        ),
        (
            FCVTZU_8H,
            None,
            true,
            pack128(0x0000_0001_0001_0001, 0x0000_0000_FFFF_FFE0),
        ),
    ];
    for &(word, round, unsigned, expected) in cases {
        let model = packed_half_to_int_model(round, unsigned, 8, source);
        assert_eq!(model, expected, "packed half->int model");
        check_v0(
            "packed half to int",
            word,
            |state| state.v[1] = source,
            expected,
        );
    }
    let integers = pack128(0x8000_7FFF_0001_FFFF, 0x03E8_0190_0002_0000);
    let from_int: &[(u32, bool, u128)] = &[
        (
            SCVTF_8H,
            false,
            pack128(0xF800_7800_3C00_BC00, 0x63D0_5E40_4000_0000),
        ),
        (
            UCVTF_8H,
            true,
            pack128(0x7800_7800_3C00_7C00, 0x63D0_5E40_4000_0000),
        ),
    ];
    for &(word, unsigned, expected) in from_int {
        let model = packed_half_from_int_model(unsigned, 8, integers);
        assert_eq!(model, expected, "packed int->half model");
        check_v0(
            "packed int to half",
            word,
            |state| state.v[1] = integers,
            expected,
        );
    }
    let narrow = pack128(0xF800_7800_3C00_BC00, 0);
    check_v0("scvtf .4h", SCVTF_4H, |state| state.v[1] = integers, narrow);
}

#[test]
fn binary16_minmax_compare_round_and_conversion_sweeps_match_the_per_lane_model() {
    let values: &[u16] = &[
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0x3C00, 0xBC00, 0x4000, 0x7BFF,
        0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7E01, 0x7C01, 0x0003, 0x0401, 0x4200,
    ];
    for (index, &left) in values.iter().enumerate() {
        let right = values[(index + 1) % values.len()];
        let third = values[(index * 7 + 3) % values.len()];
        let fourth = values[(index * 5 + 11) % values.len()];
        let a = lanes8([left, right, third, fourth, left, fourth, third, right]);
        let b = lanes8([right, left, fourth, third, fourth, left, right, third]);
        for &(word, op) in &[
            (FMAX_8H, FpBinaryOp::Max),
            (FMIN_8H, FpBinaryOp::Min),
            (FMAXNM_8H, FpBinaryOp::MaxNum),
            (FMINNM_8H, FpBinaryOp::MinNum),
        ] {
            let expected = fp::packed_binary(op, 16, 8, a, b);
            check_v0(
                op.name(),
                word,
                |state| {
                    state.v[1] = a;
                    state.v[2] = b;
                },
                expected,
            );
        }
        for &(word, pred, absolute) in &[
            (FCMEQ_8H, FpCmpPred::Eq, false),
            (FCMGE_8H, FpCmpPred::Ge, false),
            (FCMGT_8H, FpCmpPred::Gt, false),
            (FACGE_8H, FpCmpPred::Ge, true),
            (FACGT_8H, FpCmpPred::Gt, true),
        ] {
            let expected = fp::packed_cmp(pred, absolute, 16, 8, a, b);
            check_v0(
                "packed compare",
                word,
                |state| {
                    state.v[1] = a;
                    state.v[2] = b;
                },
                expected,
            );
        }
        for &(word, op) in &[
            (FRINTN_8H, FpUnaryOp::RoundN),
            (FRINTP_8H, FpUnaryOp::RoundP),
            (FRINTM_8H, FpUnaryOp::RoundM),
            (FRINTZ_8H, FpUnaryOp::RoundZ),
            (FRINTA_8H, FpUnaryOp::RoundA),
        ] {
            let expected = packed_half_round_model(op, 8, a);
            check_v0(op.name(), word, |state| state.v[1] = a, expected);
        }
        // Scalar integer conversions over the same value set.
        for &(word, round, unsigned, is_64) in &[
            (FCVTNS_W, Some(FpUnaryOp::RoundN), false, false),
            (FCVTNU_W, Some(FpUnaryOp::RoundN), true, false),
            (FCVTPS_W, Some(FpUnaryOp::RoundP), false, false),
            (FCVTPU_W, Some(FpUnaryOp::RoundP), true, false),
            (FCVTMS_W, Some(FpUnaryOp::RoundM), false, false),
            (FCVTMU_W, Some(FpUnaryOp::RoundM), true, false),
            (FCVTAS_W, Some(FpUnaryOp::RoundA), false, false),
            (FCVTAU_W, Some(FpUnaryOp::RoundA), true, false),
            (FCVTZS_W, None, false, false),
            (FCVTZU_W, None, true, false),
        ] {
            let expected = scalar_half_to_int_model(round, unsigned, is_64, left);
            check_x0(
                "half to int sweep",
                word,
                |state| state.v[1] = u128::from(left),
                expected,
            );
        }
        // Packed half -> integer and the reverse direction, over four lanes per lift.
        let four = u128::from(
            u64::from(left)
                | (u64::from(right) << 16)
                | (u64::from(third) << 32)
                | (u64::from(fourth) << 48),
        );
        for &(word, round, unsigned) in &[
            (FCVTNS_8H, Some(FpUnaryOp::RoundN), false),
            (FCVTNU_8H, Some(FpUnaryOp::RoundN), true),
            (FCVTPS_8H, Some(FpUnaryOp::RoundP), false),
            (FCVTPU_8H, Some(FpUnaryOp::RoundP), true),
            (FCVTMS_8H, Some(FpUnaryOp::RoundM), false),
            (FCVTMU_8H, Some(FpUnaryOp::RoundM), true),
            (FCVTAS_8H, Some(FpUnaryOp::RoundA), false),
            (FCVTAU_8H, Some(FpUnaryOp::RoundA), true),
            (FCVTZS_8H, None, false),
            (FCVTZU_8H, None, true),
        ] {
            let expected = packed_half_to_int_model(round, unsigned, 4, four);
            check_v0(
                "packed half to int sweep",
                word,
                |state| state.v[1] = four,
                expected,
            );
        }
        for &(word, unsigned) in &[(SCVTF_8H, false), (UCVTF_8H, true)] {
            let expected = packed_half_from_int_model(unsigned, 4, four);
            check_v0(
                "packed int to half sweep",
                word,
                |state| state.v[1] = four,
                expected,
            );
        }
    }
}

// Scalar fixed-point half conversions.
const SCVTF_W_F5: u32 = 0x1EC2_EC20;
const UCVTF_W_F5: u32 = 0x1EC3_EC20;
const SCVTF_X_F5: u32 = 0x9EC2_EC20;
const UCVTF_X_F5: u32 = 0x9EC3_EC20;
const SCVTF_W_F16: u32 = 0x1EC2_C020;
const SCVTF_X_F16: u32 = 0x9EC2_C020;
const SCVTF_W_F32: u32 = 0x1EC2_8020;
const SCVTF_X_F32: u32 = 0x9EC2_8020;
const FCVTZS_W_F5: u32 = 0x1ED8_EC20;
const FCVTZU_W_F5: u32 = 0x1ED9_EC20;
const FCVTZS_X_F5: u32 = 0x9ED8_EC20;
const FCVTZU_X_F5: u32 = 0x9ED9_EC20;
const FCVTZS_X_F32: u32 = 0x9ED8_8020;
const FCVTZU_X_F32: u32 = 0x9ED9_8020;
const FCVTZS_X_F64: u32 = 0x9ED8_0020;
const FCVTZU_X_F64: u32 = 0x9ED9_0020;
const FCVTZS_W_F16: u32 = 0x1ED8_C020;

// Packed fixed-point half conversions.
const SCVTF_8H_F3: u32 = 0x4F1D_E420;
const UCVTF_8H_F3: u32 = 0x6F1D_E420;
const FCVTZS_8H_F3: u32 = 0x4F1D_FC20;
const FCVTZU_8H_F3: u32 = 0x6F1D_FC20;
const SCVTF_4H_F3: u32 = 0x0F1D_E420;
const FCVTZS_4H_F16: u32 = 0x0F10_FC20;
const SCVTF_8H_F16: u32 = 0x4F10_E420;
const FCVTZS_8H_F16: u32 = 0x4F10_FC20;

// MOV (scalar) / the half lane transfer.
const MOV_H_LANE3: u32 = 0x5E0E_0420;

fn scalar_fixed_model(op: FpConvertOp, from: Type, to: Type, fbits: u8, bits: u64) -> u64 {
    fp::fixed_convert(op, from, to, fbits, bits)
}

#[test]
fn qemu_pinned_binary16_fixed_point_scalar() {
    // Integer -> half, qemu-captured for the 32-bit and 64-bit sources at fbits 5, 16 and 32.
    let gprs = [
        0u64,
        1,
        0x15,
        0x21,
        0xFFFF_FFFF,
        0x1_0000,
        0x8000_0000,
        0x7FFF_FFFF,
        u64::MAX,
        0x1_0000_0000,
        0x1_0000_0001,
        0x100_0000_0000,
        1u64 << 63,
        (1u64 << 63) + 1,
    ];
    let int_to_half: &[(u32, FpConvertOp, bool, u8, [u16; 14])] = &[
        (
            SCVTF_W_F5,
            FpConvertOp::SCvtf,
            false,
            5,
            [
                0x0000, 0x2800, 0x3940, 0x3C20, 0xA800, 0x6800, 0xFC00, 0x7C00, 0xA800, 0x0000,
                0x2800, 0x0000, 0x0000, 0x2800,
            ],
        ),
        (
            UCVTF_W_F5,
            FpConvertOp::UCvtf,
            false,
            5,
            [
                0x0000, 0x2800, 0x3940, 0x3C20, 0x7C00, 0x6800, 0x7C00, 0x7C00, 0x7C00, 0x0000,
                0x2800, 0x0000, 0x0000, 0x2800,
            ],
        ),
        (
            SCVTF_X_F5,
            FpConvertOp::SCvtf,
            true,
            5,
            [
                0x0000, 0x2800, 0x3940, 0x3C20, 0x7C00, 0x6800, 0x7C00, 0x7C00, 0xA800, 0x7C00,
                0x7C00, 0x7C00, 0xFC00, 0xFC00,
            ],
        ),
        (
            UCVTF_X_F5,
            FpConvertOp::UCvtf,
            true,
            5,
            [
                0x0000, 0x2800, 0x3940, 0x3C20, 0x7C00, 0x6800, 0x7C00, 0x7C00, 0x7C00, 0x7C00,
                0x7C00, 0x7C00, 0x7C00, 0x7C00,
            ],
        ),
        (
            SCVTF_W_F16,
            FpConvertOp::SCvtf,
            false,
            16,
            [
                0x0000, 0x0100, 0x0D40, 0x1020, 0x8100, 0x3C00, 0xF800, 0x7800, 0x8100, 0x0000,
                0x0100, 0x0000, 0x0000, 0x0100,
            ],
        ),
        (
            SCVTF_X_F16,
            FpConvertOp::SCvtf,
            true,
            16,
            [
                0x0000, 0x0100, 0x0D40, 0x1020, 0x7C00, 0x3C00, 0x7800, 0x7800, 0x8100, 0x7C00,
                0x7C00, 0x7C00, 0xFC00, 0xFC00,
            ],
        ),
        (
            SCVTF_W_F32,
            FpConvertOp::SCvtf,
            false,
            32,
            [
                0x0000, 0x0000, 0x0000, 0x0000, 0x8000, 0x0100, 0xB800, 0x3800, 0x8000, 0x0000,
                0x0000, 0x0000, 0x0000, 0x0000,
            ],
        ),
        (
            SCVTF_X_F32,
            FpConvertOp::SCvtf,
            true,
            32,
            [
                0x0000, 0x0000, 0x0000, 0x0000, 0x3C00, 0x0100, 0x3800, 0x3800, 0x8000, 0x3C00,
                0x3C00, 0x5C00, 0xFC00, 0xFC00,
            ],
        ),
    ];
    for &(word, op, is_64, fbits, table) in int_to_half {
        for (index, &gpr) in gprs.iter().enumerate() {
            let model = scalar_fixed_model(
                op,
                if is_64 { Type::I64 } else { Type::I32 },
                Type::F16,
                fbits,
                gpr,
            );
            assert_eq!(
                model,
                u64::from(table[index]),
                "fixed int->half {gpr:#018x}: model"
            );
            check_v0(
                "fixed int to half",
                word,
                |state| state.x[1] = gpr,
                u128::from(table[index]),
            );
        }
    }
    // Half -> integer, qemu-captured over the subnormal/infinity/NaN/saturation space.
    let halves = [
        0x0000u16, 0x8000, 0x3C00, 0xBC00, 0x3E00, 0xBE00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00,
        0x0001, 0x8001, 0x6400, 0xE400,
    ];
    let half_to_int: &[(u32, FpConvertOp, bool, u8, [u64; 15])] = &[
        (
            FCVTZS_W_F5,
            FpConvertOp::FCvtzs,
            false,
            5,
            [
                0,
                0,
                0x20,
                0xFFFF_FFE0,
                0x30,
                0xFFFF_FFD0,
                0x1FFC00,
                0xFFE00400,
                0x7FFF_FFFF,
                0x8000_0000,
                0,
                0,
                0,
                0x8000,
                0xFFFF_8000,
            ],
        ),
        (
            FCVTZU_W_F5,
            FpConvertOp::FCvtzu,
            false,
            5,
            [
                0,
                0,
                0x20,
                0,
                0x30,
                0,
                0x1FFC00,
                0,
                0xFFFF_FFFF,
                0,
                0,
                0,
                0,
                0x8000,
                0,
            ],
        ),
        (
            FCVTZS_X_F5,
            FpConvertOp::FCvtzs,
            true,
            5,
            [
                0,
                0,
                0x20,
                0xFFFF_FFFF_FFFF_FFE0,
                0x30,
                0xFFFF_FFFF_FFFF_FFD0,
                0x1FFC00,
                0xFFFF_FFFF_FFE0_0400,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0,
                0,
                0,
                0x8000,
                0xFFFF_FFFF_FFFF_8000,
            ],
        ),
        (
            FCVTZU_X_F5,
            FpConvertOp::FCvtzu,
            true,
            5,
            [
                0,
                0,
                0x20,
                0,
                0x30,
                0,
                0x1FFC00,
                0,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
                0,
                0,
                0,
                0x8000,
                0,
            ],
        ),
        (
            FCVTZS_X_F32,
            FpConvertOp::FCvtzs,
            true,
            32,
            [
                0,
                0,
                0x1_0000_0000,
                0xFFFF_FFFF_0000_0000,
                0x1_8000_0000,
                0xFFFF_FFFE_8000_0000,
                0xFFE0_0000_0000,
                0xFFFF_0020_0000_0000,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0,
                0x100,
                0xFFFF_FFFF_FFFF_FF00,
                0x0400_0000_0000,
                0xFFFF_FC00_0000_0000,
            ],
        ),
        (
            FCVTZU_X_F32,
            FpConvertOp::FCvtzu,
            true,
            32,
            [
                0,
                0,
                0x1_0000_0000,
                0,
                0x1_8000_0000,
                0,
                0xFFE0_0000_0000,
                0,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
                0,
                0x100,
                0,
                0x0400_0000_0000,
                0,
            ],
        ),
        (
            FCVTZS_X_F64,
            FpConvertOp::FCvtzs,
            true,
            64,
            [
                0,
                0,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
                0,
                0x100_0000_0000,
                0xFFFF_FF00_0000_0000,
                0x7FFF_FFFF_FFFF_FFFF,
                0x8000_0000_0000_0000,
            ],
        ),
        (
            FCVTZU_X_F64,
            FpConvertOp::FCvtzu,
            true,
            64,
            [
                0,
                0,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
                0,
                0x100_0000_0000,
                0,
                0xFFFF_FFFF_FFFF_FFFF,
                0,
            ],
        ),
        (
            FCVTZS_W_F16,
            FpConvertOp::FCvtzs,
            false,
            16,
            [
                0,
                0,
                0x1_0000,
                0xFFFF_0000,
                0x1_8000,
                0xFFFE_8000,
                0x7FFF_FFFF,
                0x8000_0000,
                0x7FFF_FFFF,
                0x8000_0000,
                0,
                0,
                0,
                0x0400_0000,
                0xFC00_0000,
            ],
        ),
    ];
    for &(word, op, is_64, fbits, table) in half_to_int {
        for (index, &input) in halves.iter().enumerate() {
            let model = scalar_fixed_model(
                op,
                Type::F16,
                if is_64 { Type::I64 } else { Type::I32 },
                fbits,
                u64::from(input),
            );
            let expected = if is_64 {
                table[index]
            } else {
                table[index] & 0xffff_ffff
            };
            let model = if is_64 { model } else { model & 0xffff_ffff };
            assert_eq!(
                model, expected,
                "fixed half->int {input:#06x} word {word:#010x} fbits {fbits}: model"
            );
            check_x0(
                "fixed half to int",
                word,
                |state| state.v[1] = u128::from(input),
                expected,
            );
        }
    }
}

#[test]
fn qemu_pinned_binary16_fixed_point_packed() {
    let integers = [0x8000_7FFF_0001_FFFFu64, 0x03E8_0190_0002_0000u64];
    let a = pack128(integers[0], integers[1]);
    let halves = [0x0000_FC00_7C00_7BFFu64, 0x8001_7E00_BE00_3E00u64];
    let h = pack128(halves[0], halves[1]);
    let cases: &[(u32, FpConvertOp, u8, u128)] = &[
        (
            SCVTF_8H_F3,
            FpConvertOp::SCvtf,
            3,
            pack128(0xEC00_6C00_3000_B000, 0x57D0_5240_3400_0000),
        ),
        (
            UCVTF_8H_F3,
            FpConvertOp::UCvtf,
            3,
            pack128(0x6C00_6C00_3000_7000, 0x57D0_5240_3400_0000),
        ),
        (
            SCVTF_8H_F16,
            FpConvertOp::SCvtf,
            16,
            pack128(0xB800_3800_0100_8100, 0x23D0_1E40_0200_0000),
        ),
        (
            FCVTZS_8H_F3,
            FpConvertOp::FCvtzs,
            3,
            pack128(0x0000_8000_7FFF_7FFF, 0x0000_0000_FFF4_000C),
        ),
        (
            FCVTZU_8H_F3,
            FpConvertOp::FCvtzu,
            3,
            pack128(0x0000_0000_FFFF_FFFF, 0x0000_0000_0000_000C),
        ),
        (
            FCVTZS_8H_F16,
            FpConvertOp::FCvtzs,
            16,
            pack128(0x0000_8000_7FFF_7FFF, 0x0000_0000_8000_7FFF),
        ),
    ];
    for &(word, op, fbits, expected) in cases {
        let to_int = matches!(op, FpConvertOp::FCvtzs | FpConvertOp::FCvtzu);
        let model = fp::packed_fixed_convert(op, 16, 16, 8, fbits, if to_int { h } else { a });
        assert_eq!(model, expected, "{op:?}: packed fixed model");
        check_v0(
            "packed fixed",
            word,
            |state| state.v[1] = if to_int { h } else { a },
            expected,
        );
    }
    // The .4h forms zero the upper half.
    check_v0(
        "scvtf .4h fixed",
        SCVTF_4H_F3,
        |state| state.v[1] = a,
        pack128(0xEC00_6C00_3000_B000, 0),
    );
    check_v0(
        "fcvtzs .4h fixed",
        FCVTZS_4H_F16,
        |state| state.v[1] = h,
        pack128(0x0000_8000_7FFF_7FFF, 0),
    );
}

#[test]
fn qemu_pinned_binary16_lane_moves() {
    // MOV (scalar) is the half lane transfer: one H lane duplicated into the scalar half and
    // the rest of the container zeroed.
    let source = pack128(0x8877_6655_4433_2211, 0x00FF_EEDD_CCBB_AA99);
    for (word, index) in [(0x5E02_0420u32, 0u8), (0x5E0E_0420, 3), (0x5E1E_0420, 7)] {
        let expected = u128::from(fp::lane_get(source, 16, index));
        check_v0(
            "half lane move",
            word,
            |state| state.v[1] = source,
            expected,
        );
    }
    check_v0(
        "half lane move index 3",
        MOV_H_LANE3,
        |state| state.v[1] = 0x00FF_EEDD_CCBB_AA99,
        u128::from(0x00FFu16),
    );
}

#[test]
fn binary16_fixed_point_sweeps_match_the_per_lane_model() {
    let values = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0x3C00, 0xBC00, 0x4000, 0x7BFF,
        0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7E01, 0x7C01, 0x0003, 0x0401, 0x4200,
    ];
    for (index, &left) in values.iter().enumerate() {
        let right = values[(index + 1) % values.len()];
        let third = values[(index * 7 + 3) % values.len()];
        let fourth = values[(index * 5 + 11) % values.len()];
        let source = u128::from(
            u64::from(left)
                | (u64::from(right) << 16)
                | (u64::from(third) << 32)
                | (u64::from(fourth) << 48),
        );
        for &(word, op, fbits) in &[
            (SCVTF_8H_F3, FpConvertOp::SCvtf, 3),
            (UCVTF_8H_F3, FpConvertOp::UCvtf, 3),
            (SCVTF_8H_F16, FpConvertOp::SCvtf, 16),
        ] {
            let expected = fp::packed_fixed_convert(op, 16, 16, 4, fbits, source);
            check_v0(
                "packed fixed sweep",
                word,
                |state| state.v[1] = source,
                expected,
            );
        }
        for &(word, op, fbits) in &[
            (FCVTZS_8H_F3, FpConvertOp::FCvtzs, 3),
            (FCVTZU_8H_F3, FpConvertOp::FCvtzu, 3),
            (FCVTZS_8H_F16, FpConvertOp::FCvtzs, 16),
        ] {
            let expected = fp::packed_fixed_convert(op, 16, 16, 4, fbits, source);
            check_v0(
                "packed fixed sweep",
                word,
                |state| state.v[1] = source,
                expected,
            );
        }
        // Scalar fixed conversions over the same half value set.
        for &(word, op, is_64, fbits) in &[
            (FCVTZS_W_F5, FpConvertOp::FCvtzs, false, 5),
            (FCVTZU_W_F5, FpConvertOp::FCvtzu, false, 5),
            (FCVTZS_X_F32, FpConvertOp::FCvtzs, true, 32),
            (FCVTZU_X_F64, FpConvertOp::FCvtzu, true, 64),
        ] {
            let model = fp::fixed_convert(
                op,
                Type::F16,
                if is_64 { Type::I64 } else { Type::I32 },
                fbits,
                u64::from(left),
            );
            let expected = if is_64 { model } else { model & 0xffff_ffff };
            check_x0(
                "fixed half to int sweep",
                word,
                |state| state.v[1] = u128::from(left),
                expected,
            );
        }
    }
    // Integer -> half over a spread of 64-bit inputs and scale fields, including the
    // scales above 32 where the exact split conversion is required.
    let gprs = [
        0u64,
        1,
        0x21,
        0xFFFF_FFFF,
        0x1_0000_0000,
        u64::MAX,
        1u64 << 63,
        (1u64 << 63) + 1,
        0x8010_0000_0000_0001,
        0x7FEF_FFFF_FFFF_FFFF,
    ];
    for &(word, op, fbits) in &[
        (SCVTF_X_F5, FpConvertOp::SCvtf, 5),
        (UCVTF_X_F5, FpConvertOp::UCvtf, 5),
        (SCVTF_X_F32, FpConvertOp::SCvtf, 32),
    ] {
        for &gpr in &gprs {
            let model = fp::fixed_convert(op, Type::I64, Type::F16, fbits, gpr);
            check_v0(
                "fixed int to half sweep",
                word,
                |state| state.x[1] = gpr,
                u128::from(model),
            );
        }
    }
}
