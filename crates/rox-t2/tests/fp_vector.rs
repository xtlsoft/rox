//! Hand-built IR tests for the packed floating-point backend slice.
//!
//! Every case is compiled with both allocation strategies and executed against the reference
//! model in `common::fp` (the same per-lane semantics the scalar tests pin against the host and
//! rox-interp). The hand-built layer exists to pin the *encoding* of each lowering: operand
//! order, the lane arrangement, the Q = 0 high-half zeroing, the AArch64 NaN selection and the
//! saturating integer conversions.

mod common;

use common::fp;
use rox_ir::{
    Builder, FpBinaryOp, FpCmpPred, FpConvertOp, FpFmaOp, FpUnaryOp, Function, LiveSet, StateKey,
    Type, ValueId,
};
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledRunner, Exit, ExitReason, compile_function,
};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

/// The V register a hand-built case writes its result into.
const OUT: u8 = 31;

fn compile(function: &Function, alloc: AllocKind) -> rox_t2::backend::CompiledFunction {
    let config = BackendConfig::new().with_alloc(alloc);
    compile_function(function, &config).unwrap_or_else(|error| {
        panic!(
            "{} compile failed: {error}\n{}",
            alloc.name(),
            function.to_text()
        )
    })
}

fn run(function: &Function, alloc: AllocKind, state: &mut rox_state::CpuState) -> Exit {
    let compiled = compile(function, alloc);
    let runner = CompiledRunner::new(&compiled).unwrap();
    runner.run(state, &mut [0u8; 64])
}

/// Reads the V register `index` of the guest state.
fn vreg(state: &rox_state::CpuState, index: u8) -> u128 {
    state.v[usize::from(index)]
}

/// Builds a function from `build`, writes its result into V[OUT] and checks every allocator.
fn check_packed(
    label: &str,
    inputs: &[(usize, u128)],
    expected: u128,
    build: impl FnOnce(&mut Builder) -> ValueId,
) {
    let mut builder = Builder::new("packed-fp", LiveSet::empty(), &[]);
    let value = build(&mut builder);
    let bits = builder.bitcast(value, Type::I128).unwrap();
    builder.set_state(StateKey::V(OUT), bits).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();

    let mut observed = None;
    for alloc in ALLOCATORS {
        let mut cpu = rox_state::CpuState::new();
        for (index, value) in inputs {
            cpu.v[*index] = *value;
        }
        let exit = run(&function, alloc, &mut cpu);
        assert_eq!(
            exit.reason,
            ExitReason::Dispatch,
            "{label}: {}",
            alloc.name()
        );
        for (index, value) in inputs {
            assert_eq!(
                vreg(&cpu, *index as u8),
                *value,
                "{label}: the source V{index} must be preserved ({})",
                alloc.name()
            );
        }
        let got = vreg(&cpu, OUT);
        assert_eq!(
            got,
            expected,
            "{label}: {got:#034x} != {expected:#034x} ({})\n{}",
            alloc.name(),
            function.to_text()
        );
        if let Some(previous) = observed {
            assert_eq!(previous, got, "{label}: the allocators disagree");
        }
        observed = Some(got);
    }
}

fn lanes32(values: [u32; 4]) -> u128 {
    u128::from(values[0])
        | (u128::from(values[1]) << 32)
        | (u128::from(values[2]) << 64)
        | (u128::from(values[3]) << 96)
}

fn lanes64(values: [u64; 2]) -> u128 {
    u128::from(values[0]) | (u128::from(values[1]) << 64)
}

fn splat32(value: u32) -> u128 {
    lanes32([value; 4])
}

fn splat64(value: u64) -> u128 {
    lanes64([value; 2])
}

/// The IR constant of a packed container of the given floating-point vector type.
fn packed(builder: &mut Builder, ty: Type, value: u128) -> ValueId {
    let bits = builder.constant_int(Type::I128, value).unwrap();
    builder.bitcast(bits, ty).unwrap()
}

const QNAN32: u32 = 0x7fc0_0001;
const SNAN32: u32 = 0x7f80_0001;
const QNAN64: u64 = 0x7ff8_0000_0000_0001;
const SNAN64: u64 = 0x7ff0_0000_0000_0001;

const F32_PAIRS: &[(u32, u32)] = &[
    (1.5f32.to_bits(), 2.25f32.to_bits()),
    (0.0f32.to_bits(), 0.0f32.to_bits()),
    (0x8000_0000, 0.0f32.to_bits()),
    (1.0f32.to_bits(), 3.0f32.to_bits()),
    (f32::INFINITY.to_bits(), 0.0f32.to_bits()),
    (f32::MAX.to_bits(), f32::MAX.to_bits()),
    (QNAN32, 1.0f32.to_bits()),
    (1.0f32.to_bits(), QNAN32),
    (SNAN32, QNAN32),
    (QNAN32, SNAN32),
    (0x0000_0001, 0x0000_0001),
];

const F64_PAIRS: &[(u64, u64)] = &[
    (1.5f64.to_bits(), 2.25f64.to_bits()),
    (0.0f64.to_bits(), 0x8000_0000_0000_0000),
    (1.0f64.to_bits(), 3.0f64.to_bits()),
    (f64::INFINITY.to_bits(), f64::INFINITY.to_bits()),
    (QNAN64, 1.0f64.to_bits()),
    (1.0f64.to_bits(), QNAN64),
    (SNAN64, QNAN64),
    (QNAN64, SNAN64),
];

#[test]
fn packed_binary_matches_the_reference() {
    for op in [
        FpBinaryOp::Add,
        FpBinaryOp::Sub,
        FpBinaryOp::Mul,
        FpBinaryOp::Div,
        FpBinaryOp::MulX,
    ] {
        for &(a, b) in F32_PAIRS {
            for lanes in [2u8, 4] {
                // Above the active lanes the container holds a NaN, so a lowering that forgets
                // the Q = 0 zeroing would leak it instead of producing zero.
                let (av, bv) = if lanes == 2 {
                    (
                        lanes32([a, 1.0f32.to_bits(), QNAN32, QNAN32]),
                        lanes32([b, 2.0f32.to_bits(), QNAN32, QNAN32]),
                    )
                } else {
                    (lanes32([a, b, a, b]), lanes32([b, a, b, a]))
                };
                let expected = fp::packed_binary(op, 32, lanes, av, bv);
                check_packed(
                    &format!("{}.{lanes}s {a:#010x} {b:#010x}", op.name()),
                    &[(1, av), (2, bv)],
                    expected,
                    |builder| {
                        let lhs = packed(builder, Type::V128_F32, av);
                        let rhs = packed(builder, Type::V128_F32, bv);
                        builder.fp_vector_binary(op, lanes, lhs, rhs).unwrap()
                    },
                );
            }
        }
        for &(a, b) in F64_PAIRS {
            let av = lanes64([a, b]);
            let bv = lanes64([b, a]);
            let expected = fp::packed_binary(op, 64, 2, av, bv);
            check_packed(
                &format!("{}.2d {a:#018x} {b:#018x}", op.name()),
                &[(3, av), (4, bv)],
                expected,
                |builder| {
                    let lhs = packed(builder, Type::V128_F64, av);
                    let rhs = packed(builder, Type::V128_F64, bv);
                    builder.fp_vector_binary(op, 2, lhs, rhs).unwrap()
                },
            );
        }
    }
}

#[test]
fn packed_minmax_follows_the_architecture() {
    // Pairs that separate FMIN/FMAX from FMINNM/FMAXNM and from the host min/max: a lone quiet
    // NaN, a signalling NaN against a quiet one, and the two zero signs.
    let pairs: &[(u32, u32)] = &[
        (1.0f32.to_bits(), 2.0f32.to_bits()),
        (2.0f32.to_bits(), 1.0f32.to_bits()),
        (0.0f32.to_bits(), 0x8000_0000),
        (0x8000_0000, 0.0f32.to_bits()),
        (QNAN32, 1.0f32.to_bits()),
        (1.0f32.to_bits(), QNAN32),
        (QNAN32, QNAN32),
        (SNAN32, 1.0f32.to_bits()),
        (1.0f32.to_bits(), SNAN32),
        (SNAN32, QNAN32),
        (QNAN32, SNAN32),
        (0x7f80_0000, 1.0f32.to_bits()),
        (0xffff_ffff, 0x8000_0000),
    ];
    for op in [
        FpBinaryOp::Min,
        FpBinaryOp::Max,
        FpBinaryOp::MinNum,
        FpBinaryOp::MaxNum,
    ] {
        for &(a, b) in pairs {
            let av = lanes32([a, b, b, a]);
            let bv = lanes32([b, a, a, b]);
            let expected = fp::packed_binary(op, 32, 4, av, bv);
            check_packed(
                &format!("{}.4s {a:#010x} {b:#010x}", op.name()),
                &[(5, av), (6, bv)],
                expected,
                |builder| {
                    let lhs = packed(builder, Type::V128_F32, av);
                    let rhs = packed(builder, Type::V128_F32, bv);
                    builder.fp_vector_binary(op, 4, lhs, rhs).unwrap()
                },
            );
        }
        // The same rules at two binary64 lanes, including the zero-sign maximum.
        let av = lanes64([0.0f64.to_bits(), QNAN64]);
        let bv = lanes64([0x8000_0000_0000_0000, SNAN64]);
        let expected = fp::packed_binary(op, 64, 2, av, bv);
        check_packed(
            &format!("{}.2d", op.name()),
            &[(7, av), (8, bv)],
            expected,
            |builder| {
                let lhs = packed(builder, Type::V128_F64, av);
                let rhs = packed(builder, Type::V128_F64, bv);
                builder.fp_vector_binary(op, 2, lhs, rhs).unwrap()
            },
        );
    }
}

#[test]
fn packed_unary_matches_the_reference() {
    let values: &[(u32, u8)] = &[
        (1.5f32.to_bits(), 4),
        (0x8000_0000, 4),
        (0.0f32.to_bits(), 4),
        (QNAN32, 4),
        (SNAN32, 4),
        (0xbf80_0000, 4),
        (0x7f80_0000, 4),
        (1.5f32.to_bits(), 2),
        (QNAN32, 2),
        (0xbf80_0000, 2),
    ];
    for op in [FpUnaryOp::Abs, FpUnaryOp::Neg, FpUnaryOp::Sqrt] {
        for &(value, lanes) in values {
            let av = splat32(value);
            let expected = fp::packed_unary(op, 32, lanes, av);
            check_packed(
                &format!("{}.{lanes}s {value:#010x}", op.name()),
                &[(9, av)],
                expected,
                |builder| {
                    let input = packed(builder, Type::V128_F32, av);
                    builder.fp_vector_unary(op, lanes, input).unwrap()
                },
            );
        }
        for value in [
            1.5f64.to_bits(),
            0x8000_0000_0000_0000,
            QNAN64,
            SNAN64,
            0x3ff0_0000_0000_0000,
        ] {
            let av = splat64(value);
            let expected = fp::packed_unary(op, 64, 2, av);
            check_packed(
                &format!("{}.2d {value:#018x}", op.name()),
                &[(10, av)],
                expected,
                |builder| {
                    let input = packed(builder, Type::V128_F64, av);
                    builder.fp_vector_unary(op, 2, input).unwrap()
                },
            );
        }
    }
}

#[test]
fn packed_fma_matches_the_reference() {
    // The first triple is the interesting one: 1.0 * (1.0 + 2^-23) + 2^-24 rounds differently when
    // the product is rounded before the add, so a non-fused lowering is caught here.
    let triples: &[(u32, u32, u32)] = &[
        (0x3f80_0000, 0x3f80_0001, 0x3380_0000),
        (1.5f32.to_bits(), 2.25f32.to_bits(), 0.125f32.to_bits()),
        (QNAN32, 1.0f32.to_bits(), 2.0f32.to_bits()),
        (1.0f32.to_bits(), SNAN32, 2.0f32.to_bits()),
        (1.0f32.to_bits(), 2.0f32.to_bits(), QNAN32),
        (0.0f32.to_bits(), 0x7f80_0000, 1.0f32.to_bits()),
        (0x8000_0000, 1.0f32.to_bits(), 0.0f32.to_bits()),
    ];
    for op in [FpFmaOp::Madd, FpFmaOp::Msub, FpFmaOp::Nmadd, FpFmaOp::Nmsub] {
        for &(a, b, c) in triples {
            let av = lanes32([a, b, c, a]);
            let bv = lanes32([b, c, a, b]);
            let cv = lanes32([c, a, b, c]);
            let expected = fp::packed_fma(op, 32, 4, av, bv, cv);
            check_packed(
                &format!("{}.4s", op.name()),
                &[(11, av), (12, bv), (13, cv)],
                expected,
                |builder| {
                    let a = packed(builder, Type::V128_F32, av);
                    let b = packed(builder, Type::V128_F32, bv);
                    let c = packed(builder, Type::V128_F32, cv);
                    builder.fp_vector_fma(op, 4, a, b, c).unwrap()
                },
            );
        }
        let av = lanes64([1.5f64.to_bits(), QNAN64]);
        let bv = lanes64([2.25f64.to_bits(), 1.0f64.to_bits()]);
        let cv = lanes64([0.125f64.to_bits(), 2.0f64.to_bits()]);
        let expected = fp::packed_fma(op, 64, 2, av, bv, cv);
        check_packed(
            &format!("{}.2d", op.name()),
            &[(14, av), (15, bv), (16, cv)],
            expected,
            |builder| {
                let a = packed(builder, Type::V128_F64, av);
                let b = packed(builder, Type::V128_F64, bv);
                let c = packed(builder, Type::V128_F64, cv);
                builder.fp_vector_fma(op, 2, a, b, c).unwrap()
            },
        );
    }
}

#[test]
fn packed_compare_produces_lane_masks() {
    let pairs: &[(u32, u32)] = &[
        (1.0f32.to_bits(), 2.0f32.to_bits()),
        (2.0f32.to_bits(), 1.0f32.to_bits()),
        (1.0f32.to_bits(), 1.0f32.to_bits()),
        (0.0f32.to_bits(), 0x8000_0000),
        (QNAN32, 1.0f32.to_bits()),
        (1.0f32.to_bits(), QNAN32),
        (0xbf80_0000, 0x3f80_0000),
        (0x7fc0_0000, 0x7fc0_0000),
    ];
    for pred in [
        FpCmpPred::Eq,
        FpCmpPred::Ne,
        FpCmpPred::Lt,
        FpCmpPred::Le,
        FpCmpPred::Gt,
        FpCmpPred::Ge,
        FpCmpPred::Ord,
        FpCmpPred::Unord,
    ] {
        for absolute in [false, true] {
            for &(a, b) in pairs {
                let av = lanes32([a, b, a, b]);
                let bv = lanes32([b, a, b, a]);
                let expected = fp::packed_cmp(pred, absolute, 32, 4, av, bv);
                check_packed(
                    &format!(
                        "{}cmp.{}.4s",
                        if absolute { "abs" } else { "" },
                        pred.name()
                    ),
                    &[(17, av), (18, bv)],
                    expected,
                    |builder| {
                        let lhs = packed(builder, Type::V128_F32, av);
                        let rhs = packed(builder, Type::V128_F32, bv);
                        builder.fp_vector_cmp(pred, absolute, 4, lhs, rhs).unwrap()
                    },
                );
            }
        }
    }
    // The 2D form produces 64-bit masks, and the 2S form zeroes the upper half.
    let av = lanes64([0.0f64.to_bits(), QNAN64]);
    let bv = lanes64([0x8000_0000_0000_0000, 1.0f64.to_bits()]);
    for pred in [FpCmpPred::Eq, FpCmpPred::Lt, FpCmpPred::Unord] {
        let expected = fp::packed_cmp(pred, false, 64, 2, av, bv);
        check_packed(
            &format!("cmp.{}.2d", pred.name()),
            &[(19, av), (20, bv)],
            expected,
            |builder| {
                let lhs = packed(builder, Type::V128_F64, av);
                let rhs = packed(builder, Type::V128_F64, bv);
                builder.fp_vector_cmp(pred, false, 2, lhs, rhs).unwrap()
            },
        );
    }
    let av = lanes32([1.0f32.to_bits(), QNAN32, QNAN32, QNAN32]);
    let bv = lanes32([1.0f32.to_bits(), 1.0f32.to_bits(), QNAN32, QNAN32]);
    let expected = fp::packed_cmp(FpCmpPred::Eq, false, 32, 2, av, bv);
    check_packed("cmp.eq.2s", &[(21, av), (22, bv)], expected, |builder| {
        let lhs = packed(builder, Type::V128_F32, av);
        let rhs = packed(builder, Type::V128_F32, bv);
        builder
            .fp_vector_cmp(FpCmpPred::Eq, false, 2, lhs, rhs)
            .unwrap()
    });
}

#[test]
fn packed_integer_conversions_saturate_exactly() {
    let ints = [
        0u32,
        1,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        16_777_217,
        16_777_216,
        3,
    ];
    // Signed integer to binary32, and unsigned: every unsigned top-bit value exercises the
    // 2^31 add-back, and 16777217 exercises the rounding.
    for op in [FpConvertOp::SCvtf, FpConvertOp::UCvtf] {
        let av = lanes32([ints[0], ints[1], ints[2], ints[3]]);
        let expected = fp::packed_convert(op, 32, 32, 4, av);
        check_packed(
            &format!("{}.4s", op.name()),
            &[(23, av)],
            expected,
            |builder| {
                let input = packed(builder, Type::V128_I32, av);
                builder
                    .fp_vector_convert(op, 4, input, Type::V128_F32)
                    .unwrap()
            },
        );
        // The 2S form reads only the low pair of lanes.
        let expected = fp::packed_convert(op, 32, 32, 2, av);
        check_packed(
            &format!("{}.2s", op.name()),
            &[(23, av)],
            expected,
            |builder| {
                let input = packed(builder, Type::V128_I32, av);
                builder
                    .fp_vector_convert(op, 2, input, Type::V128_F32)
                    .unwrap()
            },
        );
    }

    // Floating point to integer: truncation, saturation at both ends, NaN to zero.
    let floats = [
        1.5f32.to_bits(),
        0x4f80_0000,
        0x4f00_0000,
        0xcf00_0000,
        3.0e9f32.to_bits(),
        0xff80_0000,
        QNAN32,
        0xbf00_0000,
    ];
    for op in [FpConvertOp::FCvtzs, FpConvertOp::FCvtzu] {
        let av = lanes32([floats[0], floats[1], floats[2], floats[3]]);
        let expected = fp::packed_convert(op, 32, 32, 4, av);
        check_packed(
            &format!("{}.4s", op.name()),
            &[(24, av)],
            expected,
            |builder| {
                let input = packed(builder, Type::V128_F32, av);
                builder
                    .fp_vector_convert(op, 4, input, Type::V128_I32)
                    .unwrap()
            },
        );
    }

    // The 2D forms convert two 64-bit lanes, signed and unsigned, including the 2^63 split.
    let ints64 = [
        0x7fff_ffff_ffff_ffffu64,
        1u64 << 63,
        0xffff_ffff_ffff_ffff,
        0x0000_0000_8000_0001,
    ];
    for op in [FpConvertOp::SCvtf, FpConvertOp::UCvtf] {
        for pair in 0..2 {
            let av = lanes64([ints64[pair * 2], ints64[pair * 2 + 1]]);
            let expected = fp::packed_convert(op, 64, 64, 2, av);
            check_packed(
                &format!("{}.2d", op.name()),
                &[(25, av)],
                expected,
                |builder| {
                    let input = packed(builder, Type::V128_I64, av);
                    builder
                        .fp_vector_convert(op, 2, input, Type::V128_F64)
                        .unwrap()
                },
            );
        }
    }
    let floats64 = [1.5f64.to_bits(), 0x43e0_0000_0000_0000];
    for op in [FpConvertOp::FCvtzs, FpConvertOp::FCvtzu] {
        let av = lanes64(floats64);
        let expected = fp::packed_convert(op, 64, 64, 2, av);
        check_packed(
            &format!("{}.2d", op.name()),
            &[(26, av)],
            expected,
            |builder| {
                let input = packed(builder, Type::V128_F64, av);
                builder
                    .fp_vector_convert(op, 2, input, Type::V128_I64)
                    .unwrap()
            },
        );
    }

    // FCVTL/FCVTN: two lanes each way, including a NaN and a value that rounds when narrowed.
    let av = lanes32([1.000_000_1f32.to_bits(), QNAN32, 0x3f80_0000, 0xbf80_0000]);
    let expected = fp::packed_convert(FpConvertOp::Widen, 32, 64, 2, av);
    check_packed("fcvtl.2d", &[(27, av)], expected, |builder| {
        let input = packed(builder, Type::V128_F32, av);
        builder
            .fp_vector_convert(FpConvertOp::Widen, 2, input, Type::V128_F64)
            .unwrap()
    });
    let av = lanes64([1.000_000_1f64.to_bits(), QNAN64]);
    let expected = fp::packed_convert(FpConvertOp::Narrow, 64, 32, 2, av);
    check_packed("fcvtn.2s", &[(28, av)], expected, |builder| {
        let input = packed(builder, Type::V128_F64, av);
        builder
            .fp_vector_convert(FpConvertOp::Narrow, 2, input, Type::V128_F32)
            .unwrap()
    });
}
