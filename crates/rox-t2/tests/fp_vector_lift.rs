//! Lifted differential tests for the packed floating-point forms of the T2 lifter.
//!
//! Each case is one A64 instruction: the lifter turns it into packed IR, the IR evaluator and
//! both allocators execute that IR, and every one of them is compared against the per-lane
//! reference model in @@common::fp@@. rox-interp cannot execute these encodings yet (T0 has no
//! Advanced SIMD floating point at all), so there is no T0 oracle: the model is the reference,
//! and it is the same one the scalar differential pins against rox-interp. The FPCR guard test
//! and the loop test additionally pin the dispatcher-facing behaviour.

mod common;

use common::fp;
use common::*;
use rox_a64::Persona;
use rox_ir::{FpBinaryOp, FpCmpPred, FpConvertOp, FpFmaOp, FpUnaryOp};
use rox_state::CpuState;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, ExitReason, compile_function};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

const QNAN32: u32 = 0x7fc0_0001;
const SNAN32: u32 = 0x7f80_0001;
const QNAN64: u64 = 0x7ff8_0000_0000_0001;

fn lanes32(values: [u32; 4]) -> u128 {
    u128::from(values[0])
        | (u128::from(values[1]) << 32)
        | (u128::from(values[2]) << 64)
        | (u128::from(values[3]) << 96)
}

fn lanes64(values: [u64; 2]) -> u128 {
    u128::from(values[0]) | (u128::from(values[1]) << 64)
}

/// The three-same packed floating-point encoding: 0 Q U 01110 bit23 sz 1 Rm opcode 1 Rn Rd.
#[allow(clippy::too_many_arguments)]
fn fp_three_same(
    q: bool,
    u: bool,
    bit23: bool,
    double: bool,
    opcode: u32,
    rd: u32,
    rn: u32,
    rm: u32,
) -> u32 {
    0x0E20_0400
        | (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (u32::from(bit23) << 23)
        | (u32::from(double) << 22)
        | ((rm & 0x1f) << 16)
        | ((opcode & 0x1f) << 11)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// The two-register miscellaneous packed floating-point encoding.
fn fp_two_reg(q: bool, u: bool, bit23: bool, double: bool, opcode: u32, rd: u32, rn: u32) -> u32 {
    0x0E20_0800
        | (u32::from(q) << 30)
        | (u32::from(u) << 29)
        | (u32::from(bit23) << 23)
        | (u32::from(double) << 22)
        | ((opcode & 0x1f) << 12)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

/// Lifts one packed floating-point instruction, runs it through the IR evaluator and both
/// allocators, and checks the destination V register against the reference model.
fn lifted_case(label: &str, word: u32, inputs: &[(usize, u128)], out: usize, expected: u128) {
    let words = [word, exit_branch()];
    let source = code_memory(&words);
    let region = rox_t2::lifter::lift_region(
        &source,
        CODE,
        Persona::BASELINE,
        rox_t2::lifter::RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("{label}: lift failed: {error}\nword {word:#010x}"));

    // The evaluator first: it is the reference the compiled code is compared against.
    let mut state = initial_state(11);
    for (index, value) in inputs {
        state.v[*index] = *value;
    }
    let mut evaluated = source.clone();
    run_ir(&region, &mut state, &mut evaluated).unwrap_or_else(|error| {
        panic!(
            "{label}: evaluation failed: {error}\n{}",
            region.function.to_text()
        )
    });
    assert_eq!(
        state.v[out],
        expected,
        "{label}: evaluator produced {:#034x}, model wants {expected:#034x}\n{}",
        state.v[out],
        region.function.to_text()
    );

    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = compile_function(&region.function, &config)
            .unwrap_or_else(|error| panic!("{label}: {} compile failed: {error}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual = initial_state(11);
        for (index, value) in inputs {
            actual.v[*index] = *value;
        }
        let mut memory = source.clone();
        let exit = runner.run(&mut actual, &mut memory.bytes);
        assert_eq!(
            exit.reason,
            ExitReason::Dispatch,
            "{label}: {}",
            kind.name()
        );
        assert_eq!(
            actual.v[out],
            expected,
            "{label}: {} produced {:#034x}, model wants {expected:#034x}\n{}",
            kind.name(),
            actual.v[out],
            region.function.to_text()
        );
        for (index, value) in inputs {
            if *index == out {
                continue;
            }
            assert_eq!(
                actual.v[*index],
                *value,
                "{label}: {} must preserve the source V{index}",
                kind.name()
            );
        }
    }
}

/// Like [lifted_case] but the instruction writes a GPR (the scalar FP-to-integer forms).
fn lifted_gpr_case(label: &str, word: u32, inputs: &[(usize, u128)], out: usize, expected: u64) {
    let words = [word, exit_branch()];
    let source = code_memory(&words);
    let region = rox_t2::lifter::lift_region(
        &source,
        CODE,
        Persona::BASELINE,
        rox_t2::lifter::RegionConfig::default(),
    )
    .unwrap_or_else(|error| {
        panic!(
            "{label}: lift failed: {error}
word {word:#010x}"
        )
    });
    let mut state = initial_state(31);
    for (index, value) in inputs {
        state.v[*index] = *value;
    }
    let mut evaluated = source.clone();
    run_ir(&region, &mut state, &mut evaluated)
        .unwrap_or_else(|error| panic!("{label}: evaluation failed: {error}"));
    assert_eq!(state.x[out], expected, "{label}: evaluator");
    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = compile_function(&region.function, &config)
            .unwrap_or_else(|error| panic!("{label}: {} compile failed: {error}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual = initial_state(31);
        for (index, value) in inputs {
            actual.v[*index] = *value;
        }
        let mut memory = source.clone();
        runner.run(&mut actual, &mut memory.bytes);
        assert_eq!(actual.x[out], expected, "{label}: {}", kind.name());
    }
}

/// Like [lifted_case] but the instruction reads a GPR (the scalar fixed-point integer form).
fn lifted_int_to_fp_case(
    label: &str,
    word: u32,
    gpr: usize,
    gpr_value: u64,
    out: usize,
    expected: u128,
) {
    let words = [word, exit_branch()];
    let source = code_memory(&words);
    let region = rox_t2::lifter::lift_region(
        &source,
        CODE,
        Persona::BASELINE,
        rox_t2::lifter::RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("{label}: lift failed: {error}\nword {word:#010x}"));
    let seed = |state: &mut CpuState| {
        state.x[gpr] = gpr_value;
        state.v[1] = u128::from(0xdead_beef_ffff_ffffu64);
    };
    let mut state = initial_state(41);
    seed(&mut state);
    let mut evaluated = source.clone();
    run_ir(&region, &mut state, &mut evaluated)
        .unwrap_or_else(|error| panic!("{label}: evaluation failed: {error}"));
    assert_eq!(state.v[out], expected, "{label}: evaluator");
    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = compile_function(&region.function, &config)
            .unwrap_or_else(|error| panic!("{label}: {} compile failed: {error}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual = initial_state(41);
        seed(&mut actual);
        let mut memory = source.clone();
        runner.run(&mut actual, &mut memory.bytes);
        assert_eq!(actual.v[out], expected, "{label}: {}", kind.name());
    }
}

/// One three-same form: the operation, its opcode, the size bit 23 variant and U.
const FP_OPS: &[(FpBinaryOp, u32, bool, bool)] = &[
    (FpBinaryOp::Add, 0x1A, false, false),
    (FpBinaryOp::Sub, 0x1A, true, false),
    (FpBinaryOp::Mul, 0x1B, false, true),
    (FpBinaryOp::MulX, 0x1B, false, false),
    (FpBinaryOp::Div, 0x1F, false, true),
    (FpBinaryOp::Max, 0x1E, false, false),
    (FpBinaryOp::Min, 0x1E, true, false),
    (FpBinaryOp::MaxNum, 0x18, false, false),
    (FpBinaryOp::MinNum, 0x18, true, false),
];

#[test]
fn lifted_packed_binary_matches_the_model() {
    let pairs32 = [
        (1.5f32.to_bits(), 2.25f32.to_bits()),
        (0x8000_0000, 0.0f32.to_bits()),
        (QNAN32, 1.0f32.to_bits()),
        (1.0f32.to_bits(), SNAN32),
        (0x7f80_0000, 0.0f32.to_bits()),
        (0x0000_0001, 0x8000_0001),
    ];
    for &(op, opcode, variant, u) in FP_OPS {
        for double in [false, true] {
            for q in [false, true] {
                if double && !q {
                    continue;
                }
                let lanes = if double {
                    2
                } else if q {
                    4
                } else {
                    2
                };
                let lane_bits = if double { 64 } else { 32 };
                for &(a, b) in pairs32.iter() {
                    let av = if double {
                        lanes64([u64::from(a), u64::from(b)])
                    } else {
                        lanes32([a, b, b, a])
                    };
                    let bv = if double {
                        lanes64([u64::from(b), u64::from(a)])
                    } else {
                        lanes32([b, a, a, b])
                    };
                    let expected = fp::packed_binary(op, lane_bits, lanes, av, bv);
                    let word = fp_three_same(q, u, variant, double, opcode, 0, 1, 2);
                    lifted_case(
                        &format!("{}.{lanes}{}", op.name(), if double { "d" } else { "s" }),
                        word,
                        &[(1, av), (2, bv)],
                        0,
                        expected,
                    );
                }
            }
        }
    }
}

#[test]
fn lifted_packed_fma_and_unary_match_the_model() {
    for &(op, name, variant) in &[
        (FpFmaOp::Madd, "fmla", false),
        (FpFmaOp::Msub, "fmls", true),
    ] {
        let av = lanes32([1.0f32.to_bits(), QNAN32, 0.5f32.to_bits(), 2.0f32.to_bits()]);
        let bv = lanes32([2.0f32.to_bits(), 1.0f32.to_bits(), SNAN32, 3.0f32.to_bits()]);
        let cv = lanes32([
            0.25f32.to_bits(),
            2.0f32.to_bits(),
            1.0f32.to_bits(),
            0.5f32.to_bits(),
        ]);
        let expected = fp::packed_fma(op, 32, 4, av, bv, cv);
        lifted_case(
            name,
            fp_three_same(true, false, variant, false, 0x19, 0, 1, 2),
            &[(0, cv), (1, av), (2, bv)],
            0,
            expected,
        );
        // The 2D form.
        let av = lanes64([1.5f64.to_bits(), QNAN64]);
        let bv = lanes64([2.25f64.to_bits(), 1.0f64.to_bits()]);
        let cv = lanes64([0.125f64.to_bits(), 2.0f64.to_bits()]);
        let expected = fp::packed_fma(op, 64, 2, av, bv, cv);
        lifted_case(
            &format!("{name}.2d"),
            fp_three_same(true, false, variant, true, 0x19, 0, 1, 2),
            &[(0, cv), (1, av), (2, bv)],
            0,
            expected,
        );
    }
    // FABS/FNEG/FSQRT, and the compare-against-zero forms.
    let values = lanes32([QNAN32, 0x8000_0000, 0xbf80_0000, 1.5f32.to_bits()]);
    for &(op, unary, bit23, u) in &[
        (FpUnaryOp::Abs, "fabs", true, false),
        (FpUnaryOp::Neg, "fneg", true, true),
        (FpUnaryOp::Sqrt, "fsqrt", true, true),
    ] {
        let expected = fp::packed_unary(op, 32, 4, values);
        let word = fp_two_reg(
            true,
            u,
            bit23,
            false,
            if unary == "fsqrt" { 0x1F } else { 0x0F },
            0,
            1,
        );
        lifted_case(unary, word, &[(1, values)], 0, expected);
    }
    let zero = lanes32([0; 4]);
    for &(pred, opcode, u) in &[
        (FpCmpPred::Eq, 0x0D, false),
        (FpCmpPred::Ge, 0x0C, true),
        (FpCmpPred::Gt, 0x0C, false),
        (FpCmpPred::Le, 0x0D, true),
        (FpCmpPred::Lt, 0x0E, false),
    ] {
        let expected = fp::packed_cmp(pred, false, 32, 4, values, zero);
        lifted_case(
            &format!("fcmp.{} zero", pred.name()),
            fp_two_reg(true, u, true, false, opcode, 0, 1),
            &[(1, values)],
            0,
            expected,
        );
    }
}

#[test]
fn lifted_packed_compare_and_convert_match_the_model() {
    let av = lanes32([1.0f32.to_bits(), 2.0f32.to_bits(), QNAN32, 0xbf80_0000]);
    let bv = lanes32([
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        0x3f80_0000,
    ]);
    for &(pred, opcode, base_u, high) in &[
        (FpCmpPred::Eq, 0x1C, false, false),
        (FpCmpPred::Ge, 0x1C, true, false),
        (FpCmpPred::Gt, 0x1C, true, true),
        (FpCmpPred::Ge, 0x1D, true, false),
        (FpCmpPred::Gt, 0x1D, true, true),
    ] {
        let absolute = opcode == 0x1D;
        let expected = fp::packed_cmp(pred, absolute, 32, 4, av, bv);
        lifted_case(
            &format!("fcmp.{}.4s", pred.name()),
            fp_three_same(true, base_u, high, false, opcode, 0, 1, 2),
            &[(1, av), (2, bv)],
            0,
            expected,
        );
    }

    // SCVTF/UCVTF, FCVTZS/FCVTZU and FCVTL/FCVTN, at the arrangements the lifter accepts.
    let ints = lanes32([0x7fff_ffff, 0x8000_0000, 1, 0xffff_ffff]);
    for &(op, u) in &[(FpConvertOp::SCvtf, false), (FpConvertOp::UCvtf, true)] {
        let expected = fp::packed_convert(op, 32, 32, 4, ints);
        lifted_case(
            op.name(),
            fp_two_reg(true, u, false, false, 0x1D, 0, 1),
            &[(1, ints)],
            0,
            expected,
        );
    }
    let floats = lanes32([1.5f32.to_bits(), 0x4f00_0000, 0xcf00_0000, QNAN32]);
    for &(op, u) in &[(FpConvertOp::FCvtzs, false), (FpConvertOp::FCvtzu, true)] {
        let expected = fp::packed_convert(op, 32, 32, 4, floats);
        lifted_case(
            op.name(),
            fp_two_reg(true, u, true, false, 0x1B, 0, 1),
            &[(1, floats)],
            0,
            expected,
        );
    }
    let wide = lanes32([1.5f32.to_bits(), QNAN32, 0, 0]);
    let expected = fp::packed_convert(FpConvertOp::Widen, 32, 64, 2, wide);
    lifted_case(
        "fcvtl",
        fp_two_reg(false, false, false, true, 0x17, 0, 1),
        &[(1, wide)],
        0,
        expected,
    );
    let narrow = lanes64([1.000_000_1f64.to_bits(), QNAN64]);
    let expected = fp::packed_convert(FpConvertOp::Narrow, 64, 32, 2, narrow);
    lifted_case(
        "fcvtn",
        fp_two_reg(false, false, false, true, 0x16, 0, 1),
        &[(1, narrow)],
        0,
        expected,
    );
}

#[test]
fn lifted_packed_fpcr_guard_declines_a_non_default_environment() {
    // A region that computes with packed floating point depends on FPCR just as a scalar FP
    // region does, so it carries the entry guard. T0 cannot execute these vector forms at all
    // today, so the guard is what keeps a guest with a non-default FPCR from being run with the
    // wrong rounding or flush-to-zero behaviour: it declines and leaves the instruction to T0.
    let words = [
        fp_three_same(true, false, false, false, 0x1A, 0, 1, 2),
        exit_branch(),
    ];
    let source = code_memory(&words);
    let region = rox_t2::lifter::lift_region(
        &source,
        CODE,
        Persona::BASELINE,
        rox_t2::lifter::RegionConfig::default(),
    )
    .unwrap();
    let guard = region
        .exits
        .iter()
        .find(|exit| exit.pc.is_none() && exit.target_reg.is_none())
        .expect("a region with packed FP work has a guard exit");
    assert!(guard.block.is_none());

    let inputs = [
        (1, lanes32([1.0f32.to_bits(); 4])),
        (2, lanes32([2.0f32.to_bits(); 4])),
    ];
    for fpcr in [0x0040_0000u32, 0x0100_0000, 1] {
        let mut state = initial_state(17);
        state.fpcr = fpcr;
        for (index, value) in inputs {
            state.v[index] = value;
        }
        let mut mem = source.clone();
        let stop = run_ir_stop(&region, &mut state, &mut mem).unwrap();
        assert!(
            stop.target_reg.is_none(),
            "the guard exit names no target register"
        );
        for kind in ALLOCATORS {
            let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
            let compiled = compile_function(&region.function, &config).unwrap();
            let runner = CompiledRunner::new(&compiled).unwrap();
            let mut actual = initial_state(17);
            actual.fpcr = fpcr;
            for (index, value) in inputs {
                actual.v[index] = value;
            }
            let mut memory = source.clone();
            let exit = runner.run(&mut actual, &mut memory.bytes);
            let site = compiled.exits.get(exit.site as usize).unwrap();
            assert_eq!(
                site.pc,
                None,
                "{}: fpcr {fpcr:#x} must take the guard exit",
                kind.name()
            );
            assert_eq!(actual.fpcr, fpcr, "the guard must not write FPCR");
        }
    }
    // With the default environment the region runs and computes the addition.
    let expected = fp::packed_binary(FpBinaryOp::Add, 32, 4, inputs[0].1, inputs[1].1);
    lifted_case("guarded fadd", words[0], &inputs, 0, expected);
}

#[test]
fn lifted_packed_loop_runs_without_a_t0_step() {
    // A guest loop that accumulates with packed floating point. Every instruction is lifted, so
    // the whole region (including the back edge) is one compiled unit and the exit is bound: a
    // dispatcher needs no T0 step at all. The arithmetic is small enough to stay finite.
    let words = [
        movz(0, 16, 0, true),
        fp_three_same(true, false, false, false, 0x1A, 0, 1, 0),
        fp_three_same(true, true, false, false, 0x1B, 2, 2, 3),
        fp_three_same(true, false, false, false, 0x19, 4, 0, 1),
        addsub_imm(0, 0, 1, false, true, true, true),
        b_cond(1, -16),
        exit_branch(),
    ];
    let source = code_memory(&words);
    let region = rox_t2::lifter::lift_region(
        &source,
        CODE,
        Persona::BASELINE,
        rox_t2::lifter::RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("lift failed: {error}\nwords {words:08x?}"));

    // The reference: 16 iterations of the loop body over the model.
    let v0 = lanes32([0.0f32.to_bits(); 4]);
    let v1 = lanes32([1.5f32.to_bits(); 4]);
    let v2 = lanes32([1.0f32.to_bits(); 4]);
    let v3 = lanes32([1.25f32.to_bits(); 4]);
    let v4 = lanes32([0.0f32.to_bits(); 4]);
    let mut model0 = v0;
    let mut model2 = v2;
    let mut model4 = v4;
    for _ in 0..16 {
        model0 = fp::packed_binary(FpBinaryOp::Add, 32, 4, model0, v1);
        model2 = fp::packed_binary(FpBinaryOp::Mul, 32, 4, model2, v3);
        model4 = fp::packed_fma(FpFmaOp::Madd, 32, 4, model0, v1, model4);
    }

    let initial = {
        let mut state = initial_state(23);
        state.v[0] = v0;
        state.v[1] = v1;
        state.v[2] = v2;
        state.v[3] = v3;
        state.v[4] = v4;
        state
    };

    let mut state = initial;
    let mut mem = source.clone();
    let exit_pc = run_ir(&region, &mut state, &mut mem).unwrap();
    assert_eq!(exit_pc, CODE + 6 * 4 + 0x400);
    assert_eq!(state.v[0], model0, "evaluator: fadd accumulation");
    assert_eq!(state.v[2], model2, "evaluator: fmul chain");
    assert_eq!(state.v[4], model4, "evaluator: fmla accumulation");

    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = compile_function(&region.function, &config).unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual = initial;
        let mut memory = source.clone();
        let exit = runner.run(&mut actual, &mut memory.bytes);
        // The exit is bound: the dispatcher resumes at the branch target with no T0 step.
        let site = compiled.exits.get(exit.site as usize).unwrap();
        assert_eq!(site.pc, Some(CODE + 6 * 4 + 0x400), "{}", kind.name());
        assert_eq!(actual.v[0], model0, "{}: fadd accumulation", kind.name());
        assert_eq!(actual.v[2], model2, "{}: fmul chain", kind.name());
        assert_eq!(actual.v[4], model4, "{}: fmla accumulation", kind.name());
    }
}

/// The `FRINT*` vector encodings: operation, opcode bits 16:12, bit 23 and U.
const FRINT_OPS: &[(FpUnaryOp, u32, bool, bool)] = &[
    (FpUnaryOp::RoundN, 0x18, false, false),
    (FpUnaryOp::RoundP, 0x18, true, false),
    (FpUnaryOp::RoundM, 0x19, false, false),
    (FpUnaryOp::RoundZ, 0x19, true, false),
    (FpUnaryOp::RoundA, 0x18, false, true),
    (FpUnaryOp::RoundX, 0x19, false, true),
    (FpUnaryOp::RoundI, 0x19, true, true),
];

#[test]
fn lifted_packed_rounding_matches_the_model() {
    // Ties, signs, infinities, a NaN payload and the largest subnormal exercise every branch of
    // the ties-away emulation as well as the host rounding modes.
    let values32 = [
        1.5f32.to_bits(),
        (-1.5f32).to_bits(),
        2.5f32.to_bits(),
        (-2.5f32).to_bits(),
        0.5f32.to_bits(),
        (-0.5f32).to_bits(),
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        QNAN32,
        SNAN32,
        0x0000_0001,
    ];
    for &(op, opcode, high, u) in FRINT_OPS {
        for chunk in values32.chunks(4) {
            let av = lanes32([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let expected = fp::packed_unary(op, 32, 4, av);
            lifted_case(
                &format!("{}.4s", op.name()),
                fp_two_reg(true, u, high, false, opcode, 0, 1),
                &[(1, av)],
                0,
                expected,
            );
            // The 2S form zeroes bits 127:64 and computes only the low two lanes.
            let expected = fp::packed_unary(op, 32, 2, av);
            lifted_case(
                &format!("{}.2s", op.name()),
                fp_two_reg(false, u, high, false, opcode, 0, 1),
                &[(1, av)],
                0,
                expected,
            );
        }
        let values64 = [
            1.5f64.to_bits(),
            (-2.5f64).to_bits(),
            0x8000_0000_0000_0000,
            0x7ff0_0000_0000_0000,
            QNAN64,
            0x0000_0000_0000_0001,
        ];
        for chunk in values64.chunks(2) {
            let av = lanes64([chunk[0], chunk[1]]);
            let expected = fp::packed_unary(op, 64, 2, av);
            lifted_case(
                &format!("{}.2d", op.name()),
                fp_two_reg(true, u, high, true, opcode, 0, 1),
                &[(1, av)],
                0,
                expected,
            );
        }
    }
    // Scalar FRINT: the result occupies the low lane and the rest of the container is zero.
    let scalar = [
        (FpUnaryOp::RoundN, 0x1E24_4020u32),
        (FpUnaryOp::RoundP, 0x1E24_C020),
        (FpUnaryOp::RoundM, 0x1E25_4020),
        (FpUnaryOp::RoundZ, 0x1E25_C020),
        (FpUnaryOp::RoundA, 0x1E26_4020),
        (FpUnaryOp::RoundX, 0x1E27_4020),
        (FpUnaryOp::RoundI, 0x1E27_C020),
    ];
    for (op, word) in scalar {
        for bits in [1.5f32.to_bits(), (-2.5f32).to_bits(), 0x8000_0000, QNAN32] {
            let expected = u128::from(fp::unary(op, rox_ir::Type::F32, u64::from(bits)));
            lifted_case(
                &format!("scalar {}", op.name()),
                word,
                &[(1, u128::from(bits))],
                0,
                expected,
            );
        }
    }
}

#[test]
fn lifted_packed_estimates_match_the_model() {
    // The reference vectors are the ones the softfloat crate pins against qemu-aarch64 8.2.2.
    let values = lanes32([
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        3.0f32.to_bits(),
        0.5f32.to_bits(),
    ]);
    let special = lanes32([0x0080_0000, 0x0000_0001, 0x7f80_0000, 0x7fc0_0000]);
    for op in [FpUnaryOp::Recpe, FpUnaryOp::Rsqrte] {
        let u = op == FpUnaryOp::Rsqrte;
        for input in [values, special] {
            let expected = fp::packed_unary(op, 32, 4, input);
            lifted_case(
                &format!("{}.4s", op.name()),
                fp_two_reg(true, u, true, false, 0x1D, 0, 1),
                &[(1, input)],
                0,
                expected,
            );
            let expected = fp::packed_unary(op, 32, 2, input);
            lifted_case(
                &format!("{}.2s", op.name()),
                fp_two_reg(false, u, true, false, 0x1D, 0, 1),
                &[(1, input)],
                0,
                expected,
            );
        }
        let input64 = lanes64([1.0f64.to_bits(), 0x0010_0000_0000_0000]);
        let expected = fp::packed_unary(op, 64, 2, input64);
        lifted_case(
            &format!("{}.2d", op.name()),
            fp_two_reg(true, u, true, true, 0x1D, 0, 1),
            &[(1, input64)],
            0,
            expected,
        );
    }
    // The scalar encodings, with the qemu-pinned bit patterns.
    let scalar: &[(FpUnaryOp, u32, bool, u64, u64)] = &[
        (
            FpUnaryOp::Recpe,
            0x5EA1_D820,
            false,
            1.0f32.to_bits().into(),
            0x3f7f_8000,
        ),
        (
            FpUnaryOp::Recpe,
            0x5EE1_D820,
            true,
            3.0f64.to_bits(),
            0x3fd5_5000_0000_0000,
        ),
        (
            FpUnaryOp::Rsqrte,
            0x7EA1_D820,
            false,
            2.0f32.to_bits().into(),
            0x3f34_8000,
        ),
        (
            FpUnaryOp::Rsqrte,
            0x7EE1_D820,
            true,
            0x0010_0000_0000_0000,
            0x5fdf_f000_0000_0000,
        ),
    ];
    for &(op, word, double, input, expected) in scalar {
        let ty = if double {
            rox_ir::Type::F64
        } else {
            rox_ir::Type::F32
        };
        assert_eq!(
            fp::unary(op, ty, input),
            expected,
            "the model agrees with the pinned qemu vector"
        );
        lifted_case(
            &format!("scalar {}", op.name()),
            word,
            &[(1, u128::from(input))],
            0,
            u128::from(expected),
        );
    }
}

#[test]
fn lifted_pairwise_abd_and_recip_steps_match_the_model() {
    let a32 = lanes32([
        1.5f32.to_bits(),
        (-2.0f32).to_bits(),
        0x8000_0000,
        3.25f32.to_bits(),
    ]);
    let b32 = lanes32([
        QNAN32,
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        (-0.5f32).to_bits(),
    ]);
    let a64 = lanes64([1.5f64.to_bits(), QNAN64]);
    let b64 = lanes64([(-2.0f64).to_bits(), 0x7ff0_0000_0000_0000]);
    // FADDP.
    for (word, lane_bits, lanes, a, b) in [
        (0x6E22_D420u32, 32u16, 4u8, a32, b32),
        (0x2E22_D420, 32, 2, a32, b32),
        (0x6E62_D420, 64, 2, a64, b64),
    ] {
        let expected = fp::packed_pairwise_add(lane_bits, lanes, a, b);
        lifted_case(
            &format!("faddp.{lanes}"),
            word,
            &[(1, a), (2, b)],
            0,
            expected,
        );
    }
    // FABD = |a - b|.
    for (word, lane_bits, lanes, a, b) in [
        (0x6EA2_D420u32, 32u16, 4u8, a32, b32),
        (0x2EA2_D420, 32, 2, a32, b32),
        (0x6EE2_D420, 64, 2, a64, b64),
    ] {
        let difference = fp::packed_binary(FpBinaryOp::Sub, lane_bits, lanes, a, b);
        let expected = fp::packed_unary(FpUnaryOp::Abs, lane_bits, lanes, difference);
        lifted_case(
            &format!("fabd.{lanes}"),
            word,
            &[(1, a), (2, b)],
            0,
            expected,
        );
    }
    // FRECPS = 2 - a*b (fused); FRSQRTS = (3 - a*b)/2 (fused, then an exact halving).
    for (word, rsqrt, lane_bits, lanes, a, b) in [
        (0x4E22_FC20u32, false, 32u16, 4u8, a32, b32),
        (0x4EA2_FC20, true, 32, 4, a32, b32),
        (0x4E62_FC20, false, 64, 2, a64, b64),
        (0x4EE2_FC20, true, 64, 2, a64, b64),
    ] {
        let constant = if rsqrt {
            if lane_bits == 64 {
                lanes64([3.0f64.to_bits(); 2])
            } else {
                lanes32([3.0f32.to_bits(); 4])
            }
        } else if lane_bits == 64 {
            lanes64([2.0f64.to_bits(); 2])
        } else {
            lanes32([2.0f32.to_bits(); 4])
        };
        let step = fp::packed_fma(FpFmaOp::Msub, lane_bits, lanes, a, b, constant);
        let expected = if rsqrt {
            let half = if lane_bits == 64 {
                lanes64([0.5f64.to_bits(); 2])
            } else {
                lanes32([0.5f32.to_bits(); 4])
            };
            fp::packed_binary(FpBinaryOp::Mul, lane_bits, lanes, step, half)
        } else {
            step
        };
        lifted_case(
            if rsqrt { "frsqrts" } else { "frecps" },
            word,
            &[(1, a), (2, b)],
            0,
            expected,
        );
    }
    // The scalar forms use the same two-lane source layout.
    let scalar_pair = lanes32([1.5f32.to_bits(), (-2.0f32).to_bits(), 0, 0]);
    let expected = u128::from(fp::binary(
        FpBinaryOp::Add,
        rox_ir::Type::F32,
        u64::from(1.5f32.to_bits()),
        u64::from((-2.0f32).to_bits()),
    ));
    lifted_case(
        "scalar faddp",
        0x7E30_D820,
        &[(1, scalar_pair)],
        0,
        expected,
    );
    let expected = u128::from(fp::unary(
        FpUnaryOp::Abs,
        rox_ir::Type::F32,
        fp::binary(
            FpBinaryOp::Sub,
            rox_ir::Type::F32,
            u64::from(1.5f32.to_bits()),
            u64::from((-2.0f32).to_bits()),
        ),
    ));
    lifted_case(
        "scalar fabd",
        0x7EA2_D420,
        &[
            (1, u128::from(1.5f32.to_bits())),
            (2, u128::from((-2.0f32).to_bits())),
        ],
        0,
        expected,
    );
}

#[test]
fn lifted_high_half_and_rounded_conversions_match_the_model() {
    // FCVTL2 widens the high two binary32 lanes.
    let wide_source = lanes32([1.5f32.to_bits(), 2.5f32.to_bits(), QNAN32, 3.5f32.to_bits()]);
    let high = lanes32([QNAN32, 3.5f32.to_bits(), 0, 0]);
    let expected = fp::packed_convert(FpConvertOp::Widen, 32, 64, 2, high);
    lifted_case("fcvtl2", 0x4E61_7820, &[(1, wide_source)], 0, expected);
    // FCVTN2 narrows the low two binary64 lanes into the high half and preserves the low half.
    let narrow_source = lanes64([1.000_000_1f64.to_bits(), QNAN64]);
    let low_dest = 0x1111_2222_3333_4444u128;
    let narrowed = fp::packed_convert(FpConvertOp::Narrow, 64, 32, 2, narrow_source);
    let expected = (low_dest & u128::from(u64::MAX)) | (narrowed << 64);
    lifted_case(
        "fcvtn2",
        0x4E61_6820,
        &[(0, low_dest), (1, narrow_source)],
        0,
        expected,
    );
    // FCVTXN / FCVTXN2 round to odd.
    let odd_source = lanes64([1.000_000_1f64.to_bits(), 0x0010_0000_0000_0000]);
    let expected = fp::packed_convert(FpConvertOp::NarrowOdd, 64, 32, 2, odd_source);
    lifted_case("fcvtxn", 0x2E61_6820, &[(1, odd_source)], 0, expected);
    let expected = (low_dest & u128::from(u64::MAX)) | (expected << 64);
    lifted_case(
        "fcvtxn2",
        0x6E61_6820,
        &[(0, low_dest), (1, odd_source)],
        0,
        expected,
    );
    // Words captured from qemu-aarch64, including the overflow-to-max-finite, NaN payload and
    // subnormal cases.
    let pinned = [
        (
            0x3ff0_0000_1000_0000u64,
            0x0000_0000_0000_0001u64,
            0x3f80_0001u32,
            0x0000_0001u32,
        ),
        (
            0x7ff0_0000_0000_0001,
            0x7ff8_0000_0000_0001,
            0x7fc0_0000,
            0x7fc0_0000,
        ),
        (
            0x7fef_ffff_ffff_ffff,
            0xbff0_0000_0000_0000,
            0x7f7f_ffff,
            0xbf80_0000,
        ),
        (
            0x47ef_ffff_e000_0000,
            0xc7ef_ffff_e000_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
        ),
        (
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7f80_0000,
            0xff80_0000,
        ),
        (
            0x36a0_0000_0000_0000,
            0x3690_0000_0000_0000,
            0x0000_0001,
            0x0000_0001,
        ),
        (
            0x7ff8_1234_5678_9abc,
            0xfff8_0000_0000_0001,
            0x7fc0_91a2,
            0xffc0_0000,
        ),
    ];
    for (a, b, out0, out1) in pinned {
        lifted_case(
            "fcvtxn qemu-pinned",
            0x2E61_6820,
            &[(1, lanes64([a, b]))],
            0,
            lanes32([out0, out1, 0, 0]),
        );
    }

    // The non-truncating conversions: round with the named mode, then truncate.
    let values = lanes32([1.5f32.to_bits(), (-1.5f32).to_bits(), 0x4f00_0000, QNAN32]);
    let conversions = [
        (0x4E21_A820u32, FpUnaryOp::RoundN, false),
        (0x6E21_A820, FpUnaryOp::RoundN, true),
        (0x4E21_C820, FpUnaryOp::RoundA, false),
        (0x6E21_C820, FpUnaryOp::RoundA, true),
        (0x4EA1_A820, FpUnaryOp::RoundP, false),
        (0x6EA1_A820, FpUnaryOp::RoundP, true),
        (0x4E21_B820, FpUnaryOp::RoundM, false),
        (0x6E21_B820, FpUnaryOp::RoundM, true),
    ];
    for (word, round, unsigned) in conversions {
        let rounded = fp::packed_unary(round, 32, 4, values);
        let expected = fp::packed_convert(
            if unsigned {
                FpConvertOp::FCvtzu
            } else {
                FpConvertOp::FCvtzs
            },
            32,
            32,
            4,
            rounded,
        );
        lifted_case(
            &format!("conversion {word:#010x}"),
            word,
            &[(1, values)],
            0,
            expected,
        );
    }
    // A binary64 FCVTNS and the scalar forms.
    let values64 = lanes64([1.5f64.to_bits(), (-1.5f64).to_bits()]);
    let rounded = fp::packed_unary(FpUnaryOp::RoundN, 64, 2, values64);
    let expected = fp::packed_convert(FpConvertOp::FCvtzs, 64, 64, 2, rounded);
    lifted_case("fcvtns.2d", 0x4E61_A820, &[(1, values64)], 0, expected);
    for (word, round, unsigned, double) in [
        (0x5E21_A820u32, FpUnaryOp::RoundN, false, false),
        (0x5E61_C820, FpUnaryOp::RoundA, false, true),
        (0x5EA1_A820, FpUnaryOp::RoundP, false, false),
    ] {
        let (input, ty, dst) = if double {
            (1.5f64.to_bits(), rox_ir::Type::F64, rox_ir::Type::I64)
        } else {
            (
                u64::from(1.5f32.to_bits()),
                rox_ir::Type::F32,
                rox_ir::Type::I32,
            )
        };
        let rounded = fp::unary(round, ty, input);
        let expected = fp::convert(
            if unsigned {
                FpConvertOp::FCvtzu
            } else {
                FpConvertOp::FCvtzs
            },
            ty,
            dst,
            rounded,
        ) & if double { u64::MAX } else { 0xffff_ffff };
        // The SIMD&FP scalar form writes V0 (zero-extended), never X0.
        lifted_case(
            &format!("scalar conversion {word:#010x}"),
            word,
            &[(1, u128::from(input))],
            0,
            u128::from(expected),
        );
    }

    // Fixed-point VCVT: the integer side is scaled by 2^-fbits or 2^fbits.
    let integers = lanes32([0x7fff_ffff, 0x8000_0000, 3, 0xffff_ffff]);
    for (word, op) in [
        (0x4F39_E420u32, FpConvertOp::SCvtf),
        (0x6F39_E420, FpConvertOp::UCvtf),
    ] {
        let expected = fp::packed_fixed_convert(op, 32, 32, 4, 7, integers);
        lifted_case(
            &format!("fixed {word:#010x}"),
            word,
            &[(1, integers)],
            0,
            expected,
        );
    }
    let floats = lanes32([1.5f32.to_bits(), 0x4f00_0000, 0xcf00_0000, QNAN32]);
    for (word, op) in [
        (0x4F39_FC20u32, FpConvertOp::FCvtzs),
        (0x6F39_FC20, FpConvertOp::FCvtzu),
    ] {
        let expected = fp::packed_fixed_convert(op, 32, 32, 4, 7, floats);
        lifted_case(
            &format!("fixed {word:#010x}"),
            word,
            &[(1, floats)],
            0,
            expected,
        );
    }
    let integers64 = lanes64([3, 0x8000_0000_0000_0000]);
    let expected = fp::packed_fixed_convert(FpConvertOp::UCvtf, 64, 64, 2, 3, integers64);
    lifted_case(
        "ucvtf fixed .2d",
        0x6F7D_E420,
        &[(1, integers64)],
        0,
        expected,
    );
}

#[test]
fn lifted_estimates_match_the_model_over_random_lanes() {
    // A deterministic sweep over the whole binary32 and binary64 bit space: this is what
    // exercises the lane-serial RecipEstimate/RecipSqrtEstimate arithmetic on subnormal,
    // overflow, NaN and signed inputs, not just the qemu-pinned vectors above.
    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..32 {
        let value = lanes32([next() as u32, next() as u32, next() as u32, next() as u32]);
        for op in [FpUnaryOp::Recpe, FpUnaryOp::Rsqrte] {
            let expected = fp::packed_unary(op, 32, 4, value);
            lifted_case(
                &format!("{}.4s random", op.name()),
                fp_two_reg(true, op == FpUnaryOp::Rsqrte, true, false, 0x1D, 0, 1),
                &[(1, value)],
                0,
                expected,
            );
        }
    }
    for _ in 0..16 {
        let value = lanes64([next(), next()]);
        for op in [FpUnaryOp::Recpe, FpUnaryOp::Rsqrte] {
            let expected = fp::packed_unary(op, 64, 2, value);
            lifted_case(
                &format!("{}.2d random", op.name()),
                fp_two_reg(true, op == FpUnaryOp::Rsqrte, true, true, 0x1D, 0, 1),
                &[(1, value)],
                0,
                expected,
            );
        }
    }
}

#[test]
fn lifted_narrow_odd_matches_the_model_over_random_lanes() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..32 {
        let value = lanes64([next(), next()]);
        let expected = fp::packed_convert(FpConvertOp::NarrowOdd, 64, 32, 2, value);
        lifted_case("fcvtxn random", 0x2E61_6820, &[(1, value)], 0, expected);
    }
}

#[test]
fn lifted_packed_frecpx_and_fmov_immediate_match_the_model() {
    // FRECPX exists only in the scalar encoding, which arrives as a raw Simd word. Its special
    // cases (zero and denormals map to the largest normal exponent, an infinity to zero, a NaN is quietened
    // with its payload preserved) are covered by the per-lane model below.
    for (word, double) in [(0x5EA1_F820u32, false), (0x5EE1_F820, true)] {
        let lane_bits = if double { 64 } else { 32 };
        for bits in if double {
            vec![1.0f64.to_bits(), (-2.0f64).to_bits(), 0x7ff0_0000_0000_0000]
        } else {
            vec![
                u64::from(1.0f32.to_bits()),
                u64::from(0x8000_0000u32),
                u64::from(QNAN32),
            ]
        } {
            let ty = if double {
                rox_ir::Type::F64
            } else {
                rox_ir::Type::F32
            };
            let expected = u128::from(fp::unary(FpUnaryOp::Recpx, ty, bits));
            lifted_case(
                &format!("scalar frecpx {lane_bits}"),
                word,
                &[(1, u128::from(bits))],
                0,
                expected,
            );
        }
    }

    // FMOV (vector, immediate): the VFPExpandImm value replicated into every lane.
    for &(word, expected) in &[
        (
            0x4F03_F700u32, // fmov v0.4s, #1.5
            lanes32([0x3fc0_0000; 4]),
        ),
        (
            0x6F03_F700u32, // fmov v0.2d, #1.5
            lanes64([0x3ff8_0000_0000_0000; 2]),
        ),
        (
            0x0F03_F700u32, // fmov v0.2s, #1.5
            u128::from(0x3fc0_0000_3fc0_0000u64),
        ),
        (
            0x4F03_F600u32, // fmov v0.4s, #1.0
            lanes32([0x3f80_0000; 4]),
        ),
        (
            0x6F04_F400u32, // fmov v0.2d, #-2.0
            lanes64([0xc000_0000_0000_0000; 2]),
        ),
    ] {
        lifted_case(
            &format!("fmov immediate {word:#010x}"),
            word,
            &[],
            0,
            expected,
        );
    }
}

#[test]
fn lifted_scalar_fixed_point_vcvt_matches_the_model() {
    // Integer -> FP. The scale is 2^-fbits; the model computes the exact rational and rounds
    // once, which is what the convert-then-scale lowering must reproduce for every integer.
    let int_cases = [
        (
            0x1E02E420u32,
            FpConvertOp::SCvtf,
            false,
            rox_ir::Type::F32,
            7,
        ),
        (0x1E42E420, FpConvertOp::SCvtf, false, rox_ir::Type::F64, 7),
        (0x9E02E420, FpConvertOp::SCvtf, true, rox_ir::Type::F32, 7),
        (0x9E42E420, FpConvertOp::SCvtf, true, rox_ir::Type::F64, 7),
        (0x1E03E420, FpConvertOp::UCvtf, false, rox_ir::Type::F32, 7),
        (0x1E43E420, FpConvertOp::UCvtf, false, rox_ir::Type::F64, 7),
        (0x9E03E420, FpConvertOp::UCvtf, true, rox_ir::Type::F32, 7),
        (0x9E43E420, FpConvertOp::UCvtf, true, rox_ir::Type::F64, 7),
        (0x1E02FC20, FpConvertOp::SCvtf, false, rox_ir::Type::F32, 1),
        (0x1E028020, FpConvertOp::SCvtf, false, rox_ir::Type::F32, 32),
        (0x9E420020, FpConvertOp::SCvtf, true, rox_ir::Type::F64, 64),
    ];
    for (word, op, is_64, dst, fbits) in int_cases {
        let src = if is_64 {
            rox_ir::Type::I64
        } else {
            rox_ir::Type::I32
        };
        let values: &[u64] = if is_64 {
            &[0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, u64::MAX, 3, 0]
        } else {
            &[0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 1, 0]
        };
        for &value in values {
            // The high half is garbage so a W read that fails to truncate is visible.
            let gpr = if is_64 {
                value
            } else {
                0xdead_beef_0000_0000 | value
            };
            let bits = if is_64 {
                value
            } else {
                u64::from(value as u32)
            };
            let expected = u128::from(fp::fixed_convert(op, src, dst, fbits, bits));
            lifted_int_to_fp_case(
                &format!("fixed {word:#010x} gpr {gpr:#x}"),
                word,
                1,
                gpr,
                0,
                expected,
            );
        }
    }

    // FP -> integer. The scale is 2^fbits; an out-of-range or infinite product saturates and a
    // NaN converts to zero, exactly like the truncating conversion the lowering ends with.
    let fp_cases = [
        (
            0x1E18E420u32,
            FpConvertOp::FCvtzs,
            false,
            rox_ir::Type::F32,
            7,
        ),
        (0x1E19E420, FpConvertOp::FCvtzu, false, rox_ir::Type::F32, 7),
        (0x1E58E420, FpConvertOp::FCvtzs, false, rox_ir::Type::F64, 7),
        (0x1E59E420, FpConvertOp::FCvtzu, false, rox_ir::Type::F64, 7),
        (0x9E18E420, FpConvertOp::FCvtzs, true, rox_ir::Type::F32, 7),
        (0x9E19E420, FpConvertOp::FCvtzu, true, rox_ir::Type::F32, 7),
        (0x9E58E420, FpConvertOp::FCvtzs, true, rox_ir::Type::F64, 7),
        (0x9E59E420, FpConvertOp::FCvtzu, true, rox_ir::Type::F64, 7),
        (
            0x1E188020,
            FpConvertOp::FCvtzs,
            false,
            rox_ir::Type::F32,
            32,
        ),
        (0x9E580020, FpConvertOp::FCvtzs, true, rox_ir::Type::F64, 64),
    ];
    for (word, op, is_64, src, fbits) in fp_cases {
        let dst = if is_64 {
            rox_ir::Type::I64
        } else {
            rox_ir::Type::I32
        };
        let values: &[u64] = if src == rox_ir::Type::F32 {
            &[
                u64::from(1.5f32.to_bits()),
                u64::from((-1.5f32).to_bits()),
                u64::from(0x7f80_0000u32),
                u64::from(0xff80_0000u32),
                u64::from(QNAN32),
                u64::from(1.0e30f32.to_bits()),
                u64::from((-1.0e30f32).to_bits()),
                0,
            ]
        } else {
            &[
                1.5f64.to_bits(),
                (-1.5f64).to_bits(),
                0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000,
                QNAN64,
                1.0e300f64.to_bits(),
                (-1.0e300f64).to_bits(),
                0,
            ]
        };
        for &bits in values {
            let expected = fp::fixed_convert(op, src, dst, fbits, bits)
                & if is_64 { u64::MAX } else { 0xffff_ffff };
            lifted_gpr_case(
                &format!("fixed {word:#010x} bits {bits:#x}"),
                word,
                &[(1, u128::from(bits))],
                0,
                expected,
            );
        }
    }
}

#[test]
fn lifted_scalar_fmulx_and_recip_steps_match_the_model() {
    let pairs = [
        (1.5f32.to_bits(), 2.25f32.to_bits()),
        (0x8000_0000, 0x7f80_0000),
        (0x0000_0001, 0x8000_0001),
        (QNAN32, 1.0f32.to_bits()),
        (1.0f32.to_bits(), SNAN32),
    ];
    for (word, is_double) in [(0x5E22DC20u32, false), (0x5E62DC20, true)] {
        let ty = if is_double {
            rox_ir::Type::F64
        } else {
            rox_ir::Type::F32
        };
        for &(a32, b32) in &pairs {
            let (av, bv) = if is_double {
                (
                    lanes64([u64::from(a32) | (u64::from(b32) << 32), u64::from(b32)]),
                    lanes64([u64::from(b32) | (u64::from(a32) << 32), u64::from(a32)]),
                )
            } else {
                (lanes32([a32, b32, b32, a32]), lanes32([b32, a32, a32, b32]))
            };
            let (first, second) = if is_double {
                (
                    u64::from(a32) | (u64::from(b32) << 32),
                    u64::from(b32) | (u64::from(a32) << 32),
                )
            } else {
                (u64::from(a32), u64::from(b32))
            };
            let expected = u128::from(fp::binary(FpBinaryOp::MulX, ty, first, second));
            lifted_case(
                &format!("fmulx {word:#010x}"),
                word,
                &[(1, av), (2, bv)],
                0,
                expected,
            );
        }
    }
    for (word, is_double, rsqrt) in [
        (0x5E22FC20u32, false, false),
        (0x5EA2FC20, false, true),
        (0x5E62FC20, true, false),
        (0x5EE2FC20, true, true),
    ] {
        let ty = if is_double {
            rox_ir::Type::F64
        } else {
            rox_ir::Type::F32
        };
        let values: [u64; 2] = if is_double {
            [1.5f64.to_bits(), 2.0f64.to_bits()]
        } else {
            [u64::from(1.5f32.to_bits()), u64::from(2.0f32.to_bits())]
        };
        for i in 0..2 {
            let j = (i + 1) % 2;
            let a = values[i];
            let b = values[j];
            let (av, bv) = if is_double {
                (lanes64([a, b]), lanes64([b, a]))
            } else {
                (
                    lanes32([a as u32, b as u32, 0, 0]),
                    lanes32([b as u32, a as u32, 0, 0]),
                )
            };
            let constant = |value: f64| {
                if is_double {
                    value.to_bits()
                } else {
                    u64::from((value as f32).to_bits())
                }
            };
            let step = fp::fma(
                FpFmaOp::Msub,
                ty,
                a,
                b,
                constant(if rsqrt { 3.0 } else { 2.0 }),
            );
            let expected = if rsqrt {
                u128::from(fp::binary(FpBinaryOp::Mul, ty, step, constant(0.5)))
            } else {
                u128::from(step)
            };
            lifted_case(
                &format!("{} {word:#010x}", if rsqrt { "frsqrts" } else { "frecps" }),
                word,
                &[(1, av), (2, bv)],
                0,
                expected,
            );
        }
    }
}

#[test]
fn lifted_scalar_fma_indexed_matches_the_model() {
    let cases = [
        (
            0x5F821020u32,
            false,
            FpFmaOp::Madd,
            0u8,
            1usize,
            2usize,
            0usize,
        ),
        (0x5FA21020, false, FpFmaOp::Madd, 1, 1, 2, 0),
        (0x5F821820, false, FpFmaOp::Madd, 2, 1, 2, 0),
        (0x5FA21820, false, FpFmaOp::Madd, 3, 1, 2, 0),
        (0x5F825020, false, FpFmaOp::Msub, 0, 1, 2, 0),
        (0x5FC21020, true, FpFmaOp::Madd, 0, 1, 2, 0),
        (0x5FC21820, true, FpFmaOp::Madd, 1, 1, 2, 0),
        (0x5FC25020, true, FpFmaOp::Msub, 0, 1, 2, 0),
        (0x5FA91107, false, FpFmaOp::Madd, 1, 8, 9, 7),
        (0x5FC95907, true, FpFmaOp::Msub, 1, 8, 9, 7),
    ];
    for (word, is_double, op, index, rn, rm, rd) in cases {
        let ty = if is_double {
            rox_ir::Type::F64
        } else {
            rox_ir::Type::F32
        };
        let addend = if is_double {
            1.25f64.to_bits()
        } else {
            u64::from(1.25f32.to_bits())
        };
        let multiplicand = if is_double {
            2.5f64.to_bits()
        } else {
            u64::from(2.5f32.to_bits())
        };
        let multiplier = if is_double {
            3.5f64.to_bits()
        } else {
            u64::from(3.5f32.to_bits())
        };
        let source = if is_double {
            let mut lanes = [0u64; 2];
            lanes[usize::from(index)] = multiplier;
            lanes64(lanes)
        } else {
            let mut lanes = [0u32; 4];
            lanes[usize::from(index)] = multiplier as u32;
            lanes32(lanes)
        };
        let expected = u128::from(fp::fma(op, ty, multiplicand, multiplier, addend));
        lifted_case(
            &format!("scalar fma {word:#010x}"),
            word,
            &[
                (rn, u128::from(multiplicand)),
                (rm, source),
                (rd, u128::from(addend)),
            ],
            rd,
            expected,
        );
    }
}

#[test]
fn lifted_scalar_indexed_multiply_matches_the_model() {
    let cases = [
        (0x5F829020u32, false, FpBinaryOp::Mul, 0u8),
        (0x5FC29020, true, FpBinaryOp::Mul, 0),
        (0x7F829020, false, FpBinaryOp::MulX, 0),
        (0x7FC29020, true, FpBinaryOp::MulX, 0),
        (0x7FA29820, false, FpBinaryOp::MulX, 3),
        (0x5FA29820, false, FpBinaryOp::Mul, 3),
    ];
    for (word, is_double, op, index) in cases {
        let ty = if is_double {
            rox_ir::Type::F64
        } else {
            rox_ir::Type::F32
        };
        let multiplicand = if is_double {
            2.5f64.to_bits()
        } else {
            u64::from(2.5f32.to_bits())
        };
        let multiplier = if is_double {
            3.5f64.to_bits()
        } else {
            u64::from(3.5f32.to_bits())
        };
        let source = if is_double {
            let mut lanes = [0u64; 2];
            lanes[usize::from(index)] = multiplier;
            lanes64(lanes)
        } else {
            let mut lanes = [0u32; 4];
            lanes[usize::from(index)] = multiplier as u32;
            lanes32(lanes)
        };
        let expected = u128::from(fp::binary(op, ty, multiplicand, multiplier));
        lifted_case(
            &format!("scalar indexed {word:#010x}"),
            word,
            &[(1, u128::from(multiplicand)), (2, source)],
            0,
            expected,
        );
    }
}

#[test]
fn lifted_scalar_compares_match_the_model() {
    let ty32 = rox_ir::Type::F32;
    let ty64 = rox_ir::Type::F64;
    let mask_value = |ty: rox_ir::Type, true_case: bool| -> u128 {
        let bits = if ty == ty32 {
            u64::from(0xffff_ffffu32)
        } else {
            u64::MAX
        };
        u128::from(if true_case { bits } else { 0 })
    };
    let values32: [u64; 5] = [
        u64::from(1.5f32.to_bits()),
        u64::from((-2.0f32).to_bits()),
        u64::from(0x7f80_0000u32),
        u64::from(QNAN32),
        0x0000_0001,
    ];
    let values64 = [
        1.5f64.to_bits(),
        (-2.0f64).to_bits(),
        0x7ff0_0000_0000_0000,
        QNAN64,
        0x0000_0000_0000_0001,
    ];
    let register_cases = [
        (0x5E22E420u32, false, FpCmpPred::Eq, false),
        (0x7E22E420, false, FpCmpPred::Ge, false),
        (0x7EA2E420, false, FpCmpPred::Gt, false),
        (0x7E22EC20, false, FpCmpPred::Ge, true),
        (0x7EA2EC20, false, FpCmpPred::Gt, true),
        (0x5E62E420, true, FpCmpPred::Eq, false),
        (0x7E62E420, true, FpCmpPred::Ge, false),
        (0x7EE2E420, true, FpCmpPred::Gt, false),
        (0x7E62EC20, true, FpCmpPred::Ge, true),
        (0x7EE2EC20, true, FpCmpPred::Gt, true),
    ];
    for (word, is_double, pred, absolute) in register_cases {
        let ty = if is_double { ty64 } else { ty32 };
        let values: &[u64] = if is_double { &values64 } else { &values32 };
        for i in 0..values.len() {
            let j = (i + 1) % values.len();
            let mut a = values[i];
            let mut b = values[j];
            if absolute {
                a = fp::unary(FpUnaryOp::Abs, ty, a);
                b = fp::unary(FpUnaryOp::Abs, ty, b);
            }
            let (av, bv) = if is_double {
                (
                    lanes64([values[i], values[j]]),
                    lanes64([values[j], values[i]]),
                )
            } else {
                (
                    lanes32([values[i] as u32, values[j] as u32, 0, 0]),
                    lanes32([values[j] as u32, values[i] as u32, 0, 0]),
                )
            };
            let expected = mask_value(ty, fp::compare(pred, ty, a, b));
            lifted_case(
                &format!("scalar compare {word:#010x}"),
                word,
                &[(1, av), (2, bv)],
                0,
                expected,
            );
        }
    }
    let zero_cases = [
        (0x5EA0D820u32, false, FpCmpPred::Eq),
        (0x5EA0C820, false, FpCmpPred::Gt),
        (0x7EA0C820, false, FpCmpPred::Ge),
        (0x7EA0D820, false, FpCmpPred::Le),
        (0x5EA0E820, false, FpCmpPred::Lt),
        (0x5EE0D820, true, FpCmpPred::Eq),
        (0x5EE0C820, true, FpCmpPred::Gt),
        (0x7EE0C820, true, FpCmpPred::Ge),
        (0x7EE0D820, true, FpCmpPred::Le),
        (0x5EE0E820, true, FpCmpPred::Lt),
    ];
    for (word, is_double, pred) in zero_cases {
        let ty = if is_double { ty64 } else { ty32 };
        let values: &[u64] = if is_double { &values64 } else { &values32 };
        for &value in values {
            let av = if is_double {
                lanes64([value, 0])
            } else {
                lanes32([value as u32, 0, 0, 0])
            };
            let expected = mask_value(ty, fp::compare(pred, ty, value, 0));
            lifted_case(
                &format!("scalar compare zero {word:#010x}"),
                word,
                &[(1, av)],
                0,
                expected,
            );
        }
    }
}

#[test]
fn lifted_scalar_fcvtxn_matches_the_model() {
    for bits in [
        1.5f64.to_bits(),
        (-1.5f64).to_bits(),
        1.0e300f64.to_bits(),
        (-1.0e300f64).to_bits(),
        0x7ff0_0000_0000_0000,
        QNAN64,
        0x0000_0000_0000_0001,
    ] {
        let expected = u128::from(fp::convert(
            FpConvertOp::NarrowOdd,
            rox_ir::Type::F64,
            rox_ir::Type::F32,
            bits,
        ));
        lifted_case(
            &format!("scalar fcvtxn {bits:#x}"),
            0x7E61_6820,
            &[(1, u128::from(bits))],
            0,
            expected,
        );
    }
}

#[test]
fn lifted_floating_point_accumulates_fpsr_like_the_interpreter() {
    // Generated code accumulates the cumulative FPSR flags exactly (the host MXCSR flags
    // raised by the run are folded into FPSR when it returns, and the lowerings whose host
    // instructions differ raise the Arm flags themselves). Scalar, packed, estimate and
    // fixed-point work must leave FPSR as rox-interp does, from a clear FPSR and from a
    // sticky one.
    let words = [
        0x5E22DC20u32, // fmulx s0, s1, s2
        0x4E22D420,    // fadd v0.4s, v1.4s, v2.4s
        0x1E61C083,    // fsqrt d3, d4
        0x1E02E4C5,    // scvtf s5, w6, #7
        0x4EE1D820,    // frecpe v0.2d, v1.2d
        0x1E221827,    // fdiv s7, s1, s2
        exit_branch(),
    ];
    let source = code_memory(&words);
    let region = rox_t2::lifter::lift_region(
        &source,
        CODE,
        Persona::BASELINE,
        rox_t2::lifter::RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("fpsr region lift failed: {error}"));
    for (fpsr, v2) in [
        (0u32, lanes64([0.5f64.to_bits(), (-1.0f64).to_bits()])),
        (0x8000_0080, lanes64([3.0f64.to_bits(), 0])),
        (0, lanes32([0, 0x7f80_0000, 0x7fa0_0000, 3])),
    ] {
        let seed = |state: &mut CpuState| {
            state.fpsr = fpsr;
            state.fpcr = 0;
            state.v[1] = lanes64([1.5f64.to_bits(), 2.25f64.to_bits()]);
            state.v[2] = v2;
            state.v[4] = u128::from(2.0f64.to_bits());
            state.x[6] = 0x1234_5679;
        };
        let mut reference = initial_state(7);
        seed(&mut reference);
        let mut reference_mem = source.clone();
        for _ in 0..words.len() - 1 {
            rox_interp::step(&mut reference, &mut reference_mem).unwrap();
        }
        // FSQRT d3 of 2.0 is inexact, so every case raises something.
        assert_ne!(reference.fpsr & 0x1f, 0, "the sequence raises flags");
        for kind in ALLOCATORS {
            let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
            let compiled = compile_function(&region.function, &config)
                .unwrap_or_else(|error| panic!("{} compile failed: {error}", kind.name()));
            let runner = CompiledRunner::new(&compiled).unwrap();
            let mut actual = initial_state(7);
            seed(&mut actual);
            let mut memory = source.clone();
            runner.run(&mut actual, &mut memory.bytes);
            assert_eq!(
                actual.fpsr,
                reference.fpsr,
                "{} from FPSR {fpsr:#x}: {:#x} vs rox-interp {:#x}",
                kind.name(),
                actual.fpsr,
                reference.fpsr
            );
            for reg in [0, 3, 5, 7] {
                assert_eq!(actual.v[reg], reference.v[reg], "{} v{reg}", kind.name());
            }
        }
    }
}

#[test]
fn lifted_fcsel_selects_on_the_condition_flags() {
    // FCSEL Sd, Sn, Sm, cond selects Sn when cond holds and Sm otherwise; the scalar write
    // zeroes the rest of the container.
    let cases = [
        (0x1E22_0C20u32, 0x4000_0000u32, true), // eq, Z set -> true
        (0x1E22_0C20, 0x0000_0000, false),      // eq, Z clear -> false
        (0x1E22_1C20, 0x0000_0000, true),       // ne, Z clear -> true
        (0x1E22_1C20, 0x4000_0000, false),      // ne, Z set -> false
        (0x1E22_4C20, 0x8000_0000, true),       // mi, N set -> true
        (0x1E22_4C20, 0x0000_0000, false),      // mi, N clear -> false
    ];
    let then_bits = 1.5f32.to_bits();
    let else_bits = (-2.25f32).to_bits();
    for (word, nzcv, then_selected) in cases {
        let source = code_memory(&[word, exit_branch()]);
        let region = rox_t2::lifter::lift_region(
            &source,
            CODE,
            Persona::BASELINE,
            rox_t2::lifter::RegionConfig::default(),
        )
        .unwrap_or_else(|error| panic!("fcsel lift failed: {error}"));
        let expected = if then_selected { then_bits } else { else_bits };
        let initial = {
            let mut state = initial_state(29);
            state.nzcv = nzcv;
            state.v[1] = u128::from(then_bits);
            state.v[2] = u128::from(else_bits);
            state
        };
        let mut state = initial;
        let mut mem = source.clone();
        run_ir(&region, &mut state, &mut mem).unwrap();
        assert_eq!(state.v[0], u128::from(expected), "evaluator {word:#010x}");
        for kind in ALLOCATORS {
            let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
            let compiled = compile_function(&region.function, &config).unwrap();
            let runner = CompiledRunner::new(&compiled).unwrap();
            let mut actual = initial;
            let mut memory = source.clone();
            runner.run(&mut actual, &mut memory.bytes);
            assert_eq!(
                actual.v[0],
                u128::from(expected),
                "{} {word:#010x}",
                kind.name()
            );
        }
    }
}

#[test]
fn packed_fp_encoders_match_the_architecture() {
    // Every word in this table was produced by aarch64-linux-gnu-as and confirmed by objdump, so
    // it pins the test encoders (and therefore the decoder field layout) against the real
    // architecture instead of against each other. rd = 0, rn = 1, rm = 2.
    let table: &[(&str, u32, u32)] = &[
        (
            "fadd.4s",
            fp_three_same(true, false, false, false, 0x1A, 0, 1, 2),
            0x4E22_D420,
        ),
        (
            "fadd.2d",
            fp_three_same(true, false, false, true, 0x1A, 0, 1, 2),
            0x4E62_D420,
        ),
        (
            "fsub.4s",
            fp_three_same(true, false, true, false, 0x1A, 0, 1, 2),
            0x4EA2_D420,
        ),
        (
            "fsub.2d",
            fp_three_same(true, false, true, true, 0x1A, 0, 1, 2),
            0x4EE2_D420,
        ),
        (
            "fmul.4s",
            fp_three_same(true, true, false, false, 0x1B, 0, 1, 2),
            0x6E22_DC20,
        ),
        (
            "fmul.2d",
            fp_three_same(true, true, false, true, 0x1B, 0, 1, 2),
            0x6E62_DC20,
        ),
        (
            "fmulx.4s",
            fp_three_same(true, false, false, false, 0x1B, 0, 1, 2),
            0x4E22_DC20,
        ),
        (
            "fmulx.2d",
            fp_three_same(true, false, false, true, 0x1B, 0, 1, 2),
            0x4E62_DC20,
        ),
        (
            "fdiv.4s",
            fp_three_same(true, true, false, false, 0x1F, 0, 1, 2),
            0x6E22_FC20,
        ),
        (
            "fdiv.2d",
            fp_three_same(true, true, false, true, 0x1F, 0, 1, 2),
            0x6E62_FC20,
        ),
        (
            "fmax.4s",
            fp_three_same(true, false, false, false, 0x1E, 0, 1, 2),
            0x4E22_F420,
        ),
        (
            "fmax.2d",
            fp_three_same(true, false, false, true, 0x1E, 0, 1, 2),
            0x4E62_F420,
        ),
        (
            "fmin.4s",
            fp_three_same(true, false, true, false, 0x1E, 0, 1, 2),
            0x4EA2_F420,
        ),
        (
            "fmin.2d",
            fp_three_same(true, false, true, true, 0x1E, 0, 1, 2),
            0x4EE2_F420,
        ),
        (
            "fmaxnm.4s",
            fp_three_same(true, false, false, false, 0x18, 0, 1, 2),
            0x4E22_C420,
        ),
        (
            "fmaxnm.2d",
            fp_three_same(true, false, false, true, 0x18, 0, 1, 2),
            0x4E62_C420,
        ),
        (
            "fminnm.4s",
            fp_three_same(true, false, true, false, 0x18, 0, 1, 2),
            0x4EA2_C420,
        ),
        (
            "fminnm.2d",
            fp_three_same(true, false, true, true, 0x18, 0, 1, 2),
            0x4EE2_C420,
        ),
        (
            "fmla.4s",
            fp_three_same(true, false, false, false, 0x19, 0, 1, 2),
            0x4E22_CC20,
        ),
        (
            "fmla.2d",
            fp_three_same(true, false, false, true, 0x19, 0, 1, 2),
            0x4E62_CC20,
        ),
        (
            "fmls.4s",
            fp_three_same(true, false, true, false, 0x19, 0, 1, 2),
            0x4EA2_CC20,
        ),
        (
            "fmls.2d",
            fp_three_same(true, false, true, true, 0x19, 0, 1, 2),
            0x4EE2_CC20,
        ),
        (
            "fcmeq.4s",
            fp_three_same(true, false, false, false, 0x1C, 0, 1, 2),
            0x4E22_E420,
        ),
        (
            "fcmeq.2d",
            fp_three_same(true, false, false, true, 0x1C, 0, 1, 2),
            0x4E62_E420,
        ),
        (
            "fcmge.4s",
            fp_three_same(true, true, false, false, 0x1C, 0, 1, 2),
            0x6E22_E420,
        ),
        (
            "fcmge.2d",
            fp_three_same(true, true, false, true, 0x1C, 0, 1, 2),
            0x6E62_E420,
        ),
        (
            "fcmgt.4s",
            fp_three_same(true, true, true, false, 0x1C, 0, 1, 2),
            0x6EA2_E420,
        ),
        (
            "fcmgt.2d",
            fp_three_same(true, true, true, true, 0x1C, 0, 1, 2),
            0x6EE2_E420,
        ),
        (
            "facge.4s",
            fp_three_same(true, true, false, false, 0x1D, 0, 1, 2),
            0x6E22_EC20,
        ),
        (
            "facge.2d",
            fp_three_same(true, true, false, true, 0x1D, 0, 1, 2),
            0x6E62_EC20,
        ),
        (
            "facgt.4s",
            fp_three_same(true, true, true, false, 0x1D, 0, 1, 2),
            0x6EA2_EC20,
        ),
        (
            "facgt.2d",
            fp_three_same(true, true, true, true, 0x1D, 0, 1, 2),
            0x6EE2_EC20,
        ),
        (
            "fabs.4s",
            fp_two_reg(true, false, true, false, 0x0F, 0, 1),
            0x4EA0_F820,
        ),
        (
            "fneg.4s",
            fp_two_reg(true, true, true, false, 0x0F, 0, 1),
            0x6EA0_F820,
        ),
        (
            "fabs.2d",
            fp_two_reg(true, false, true, true, 0x0F, 0, 1),
            0x4EE0_F820,
        ),
        (
            "fsqrt.4s",
            fp_two_reg(true, true, true, false, 0x1F, 0, 1),
            0x6EA1_F820,
        ),
        (
            "fsqrt.2d",
            fp_two_reg(true, true, true, true, 0x1F, 0, 1),
            0x6EE1_F820,
        ),
        (
            "fcmeq#0.4s",
            fp_two_reg(true, false, true, false, 0x0D, 0, 1),
            0x4EA0_D820,
        ),
        (
            "fcmge#0.4s",
            fp_two_reg(true, true, true, false, 0x0C, 0, 1),
            0x6EA0_C820,
        ),
        (
            "fcmgt#0.4s",
            fp_two_reg(true, false, true, false, 0x0C, 0, 1),
            0x4EA0_C820,
        ),
        (
            "fcmle#0.4s",
            fp_two_reg(true, true, true, false, 0x0D, 0, 1),
            0x6EA0_D820,
        ),
        (
            "fcmlt#0.4s",
            fp_two_reg(true, false, true, false, 0x0E, 0, 1),
            0x4EA0_E820,
        ),
        (
            "fcmeq#0.2d",
            fp_two_reg(true, false, true, true, 0x0D, 0, 1),
            0x4EE0_D820,
        ),
        (
            "fcmle#0.2d",
            fp_two_reg(true, true, true, true, 0x0D, 0, 1),
            0x6EE0_D820,
        ),
        (
            "fcmlt#0.2d",
            fp_two_reg(true, false, true, true, 0x0E, 0, 1),
            0x4EE0_E820,
        ),
        (
            "scvtf.4s",
            fp_two_reg(true, false, false, false, 0x1D, 0, 1),
            0x4E21_D820,
        ),
        (
            "ucvtf.4s",
            fp_two_reg(true, true, false, false, 0x1D, 0, 1),
            0x6E21_D820,
        ),
        (
            "scvtf.2d",
            fp_two_reg(true, false, false, true, 0x1D, 0, 1),
            0x4E61_D820,
        ),
        (
            "ucvtf.2d",
            fp_two_reg(true, true, false, true, 0x1D, 0, 1),
            0x6E61_D820,
        ),
        (
            "fcvtzs.4s",
            fp_two_reg(true, false, true, false, 0x1B, 0, 1),
            0x4EA1_B820,
        ),
        (
            "fcvtzu.4s",
            fp_two_reg(true, true, true, false, 0x1B, 0, 1),
            0x6EA1_B820,
        ),
        (
            "fcvtzs.2d",
            fp_two_reg(true, false, true, true, 0x1B, 0, 1),
            0x4EE1_B820,
        ),
        (
            "fcvtzu.2d",
            fp_two_reg(true, true, true, true, 0x1B, 0, 1),
            0x6EE1_B820,
        ),
        (
            "fcvtl",
            fp_two_reg(false, false, false, true, 0x17, 0, 1),
            0x0E61_7820,
        ),
        (
            "fcvtn",
            fp_two_reg(false, false, false, true, 0x16, 0, 1),
            0x0E61_6820,
        ),
        (
            "fcvtl2",
            fp_two_reg(true, false, false, true, 0x17, 0, 1),
            0x4E61_7820,
        ),
        (
            "fcvtn2",
            fp_two_reg(true, false, false, true, 0x16, 0, 1),
            0x4E61_6820,
        ),
        (
            "faddp.4s",
            fp_three_same(true, true, false, false, 0x1A, 0, 1, 2),
            0x6E22_D420,
        ),
        (
            "fabd.4s",
            fp_three_same(true, true, true, false, 0x1A, 0, 1, 2),
            0x6EA2_D420,
        ),
        (
            "frecps.4s",
            fp_three_same(true, false, false, false, 0x1F, 0, 1, 2),
            0x4E22_FC20,
        ),
        (
            "frsqrts.4s",
            fp_three_same(true, false, true, false, 0x1F, 0, 1, 2),
            0x4EA2_FC20,
        ),
        (
            "frintn.4s",
            fp_two_reg(true, false, false, false, 0x18, 0, 1),
            0x4E21_8820,
        ),
        (
            "frinta.4s",
            fp_two_reg(true, true, false, false, 0x18, 0, 1),
            0x6E21_8820,
        ),
        (
            "frecpe.4s",
            fp_two_reg(true, false, true, false, 0x1D, 0, 1),
            0x4EA1_D820,
        ),
        (
            "frsqrte.4s",
            fp_two_reg(true, true, true, false, 0x1D, 0, 1),
            0x6EA1_D820,
        ),
        (
            "fcvtns.4s",
            fp_two_reg(true, false, false, false, 0x1A, 0, 1),
            0x4E21_A820,
        ),
        (
            "fcvtms.4s",
            fp_two_reg(true, false, false, false, 0x1B, 0, 1),
            0x4E21_B820,
        ),
        (
            "fcvtas.4s",
            fp_two_reg(true, false, false, false, 0x1C, 0, 1),
            0x4E21_C820,
        ),
        (
            "fcvtxn",
            fp_two_reg(false, true, false, true, 0x16, 0, 1),
            0x2E61_6820,
        ),
        (
            "fcvtxn2",
            fp_two_reg(true, true, false, true, 0x16, 0, 1),
            0x6E61_6820,
        ),
    ];
    for (name, actual, expected) in table {
        assert_eq!(
            actual, expected,
            "{name}: encoder produced {actual:#010x}, the architecture encodes {expected:#010x}"
        );
    }
    // The high-half conversions now lift.
    for word in [0x4E61_7820u32, 0x4E61_6820] {
        let mem = code_memory(&[word, exit_branch()]);
        rox_t2::lifter::lift_region(
            &mem,
            CODE,
            Persona::BASELINE,
            rox_t2::lifter::RegionConfig::default(),
        )
        .unwrap_or_else(|error| panic!("{word:#010x} must lift: {error}"));
    }
}
