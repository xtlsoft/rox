//! Scalar floating-point differential tests for the T2 backend.
//!
//! Two layers:
//!
//! * **Hand-built IR**: a function built straight through [rox_ir::Builder] computes one
//!   floating-point operation and stores its result bits to guest memory. Both register
//!   allocators compile it and the stored pattern is compared against the same operation
//!   evaluated on the host, which pins the *encoding* of every lowering (operand order, the
//!   `W`/prefix bits, the saturating conversions) independently of the lifter.
//! * **Lifted differential**: an A64 instruction sequence is lifted, compiled and run, and its
//!   architectural state is compared against rox-interp, which is the reference implementation
//!   (it executes the same operations through rox-softfloat). This is what pins the *semantics*:
//!   NaN propagation, the zero-sign rules of FMIN/FMAX, the floating-point conversions'
//!   saturation and the FPCR/FPSR policy.

mod common;

use common::*;
use rox_a64::Persona;
use rox_ir::{
    Builder, CastOp, FpBinaryOp, FpCmpPred, FpConvertOp, FpFmaOp, FpUnaryOp, Function, LiveSet,
    MemAttrs, StateKey, Type, ValueId,
};
use rox_state::CpuState;
use rox_t2::backend::compile_function as _compile;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

/// Guest address the hand-built cases store their result at.
const OUT: u64 = DATA;

/// Builds a function that computes `body` and stores the low 8 bytes of `result` at [OUT].
fn hand_function(name: &str, build: impl FnOnce(&mut Builder) -> (ValueId, u8)) -> Function {
    let live = LiveSet::empty();
    let mut builder = Builder::new(name, live, &[]);
    let (value, size) = build(&mut builder);
    let addr = builder.constant_int(Type::I64, u128::from(OUT)).unwrap();
    let recovery = builder.recovery_map(0x1000);
    let mem = MemAttrs::new(size, recovery);
    builder.store(addr, value, mem).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    builder.finish_verified().unwrap()
}

/// Compiles a hand-built function with both allocators and returns the 8 bytes it stored.
fn run_hand(function: &Function, state: &mut CpuState) -> Vec<(AllocKind, [u8; 8])> {
    let mut results = Vec::new();
    for kind in ALLOCATORS {
        let config = BackendConfig::new().with_alloc(kind);
        let compiled = compile_function(function, &config).unwrap_or_else(|error| {
            panic!(
                "{} compile failed: {error}\n{}",
                kind.name(),
                function.to_text()
            )
        });
        let runner = CompiledRunner::new(&compiled)
            .unwrap_or_else(|error| panic!("{} runner: {error}", kind.name()));
        let mut mem = vec![0u8; MEM_SIZE];
        let mut local = *state;
        runner.run(&mut local, &mut mem);
        let bytes: [u8; 8] = mem[OUT as usize..OUT as usize + 8].try_into().unwrap();
        results.push((kind, bytes));
    }
    assert_eq!(
        results[0].1,
        results[1].1,
        "allocators disagree on {}",
        function.to_text()
    );
    results
}

/// One hand-built floating-point binary case: returns the stored result bits.
fn hand_binary(op: FpBinaryOp, ty: Type, a_bits: u64, b_bits: u64) -> u64 {
    let size = if ty == Type::F32 { 4 } else { 8 };
    let function = hand_function("fp-binary", |builder| {
        let a = builder.constant_float(ty, a_bits).unwrap();
        let b = builder.constant_float(ty, b_bits).unwrap();
        let sum = builder.fp_binary(op, a, b).unwrap();
        let int_ty = if ty == Type::F32 {
            Type::I32
        } else {
            Type::I64
        };
        let bits = builder.bitcast(sum, int_ty).unwrap();
        (bits, size)
    });
    let mut state = CpuState::new();
    let results = run_hand(&function, &mut state);
    let bytes = results[0].1;
    if size == 4 {
        u64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    } else {
        u64::from_le_bytes(bytes)
    }
}

fn f64_bits(value: f64) -> u64 {
    value.to_bits()
}

fn f32_bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

const QNAN64: u64 = 0x7ff8_0000_0000_0001;
const SNAN64: u64 = 0x7ff0_0000_0000_0001;
const QNAN32: u64 = 0x7fc0_0001;
#[allow(dead_code)]
const SNAN32: u64 = 0x7f80_0001;

#[test]
fn hand_built_arithmetic_matches_the_host() {
    let cases64 = [
        (FpBinaryOp::Add, 1.5, 2.25),
        (FpBinaryOp::Sub, 1.5, 2.25),
        (FpBinaryOp::Mul, 1.5, 2.25),
        (FpBinaryOp::Div, 1.0, 3.0),
        (FpBinaryOp::Add, -0.0, 0.0),
        (FpBinaryOp::Mul, -0.0, 0.0),
        (FpBinaryOp::Div, 1.0, 0.0),
        (FpBinaryOp::Div, -1.0, 0.0),
        (FpBinaryOp::Div, 1.0, f64::INFINITY),
        (FpBinaryOp::Add, f64::MAX, f64::MAX),
    ];
    for (op, a, b) in cases64 {
        let expected = match op {
            FpBinaryOp::Add => (a + b).to_bits(),
            FpBinaryOp::Sub => (a - b).to_bits(),
            FpBinaryOp::Mul => (a * b).to_bits(),
            FpBinaryOp::Div => (a / b).to_bits(),
            _ => unreachable!(),
        };
        let actual = hand_binary(op, Type::F64, f64_bits(a), f64_bits(b));
        assert_eq!(
            actual.to_be_bytes(),
            expected.to_be_bytes(),
            "{op:?} {a} {b}: got {actual:#018x} want {expected:#018x}"
        );
    }
    // The only divergence from the host: AArch64's default NaN is positive.
    let invalid = hand_binary(
        FpBinaryOp::Mul,
        Type::F64,
        f64_bits(f64::INFINITY),
        f64_bits(0.0),
    );
    assert_eq!(invalid, 0x7ff8_0000_0000_0000, "invalid operation NaN");
    let single = hand_binary(FpBinaryOp::Div, Type::F32, f32_bits(0.0), f32_bits(0.0));
    assert_eq!(single, 0x7fc0_0000, "f32 invalid operation NaN");

    let cases32 = [
        (FpBinaryOp::Add, 1.5f32, 2.25f32),
        (FpBinaryOp::Sub, 1.5, 2.25),
        (FpBinaryOp::Mul, 1.5, 2.25),
        (FpBinaryOp::Div, 1.0, 3.0),
        (FpBinaryOp::Mul, f32::INFINITY, 0.0),
    ];
    for (op, a, b) in cases32 {
        let expected = match op {
            FpBinaryOp::Add => a + b,
            FpBinaryOp::Sub => a - b,
            FpBinaryOp::Mul => a * b,
            FpBinaryOp::Div => a / b,
            _ => unreachable!(),
        };
        let actual = hand_binary(op, Type::F32, f32_bits(a), f32_bits(b));
        let want = if expected.is_nan() {
            0x7fc0_0000
        } else {
            u64::from(expected.to_bits())
        };
        assert_eq!(actual, want, "{op:?} {a} {b}");
    }
}

#[test]
fn hand_built_unary_and_sqrt() {
    for (op, value) in [
        (FpUnaryOp::Abs, -1.5f64),
        (FpUnaryOp::Neg, 1.5),
        (FpUnaryOp::Sqrt, 2.0),
        (FpUnaryOp::Sqrt, 0.0),
        (FpUnaryOp::Sqrt, -0.0),
        (FpUnaryOp::Neg, -0.0),
    ] {
        let function = hand_function("fp-unary", |builder| {
            let input = builder.constant_float(Type::F64, value.to_bits()).unwrap();
            let out = builder.fp_unary(op, input).unwrap();
            let bits = builder.bitcast(out, Type::I64).unwrap();
            (bits, 8)
        });
        let mut state = CpuState::new();
        let bytes = run_hand(&function, &mut state)[0].1;
        let got = u64::from_le_bytes(bytes);
        let want = match op {
            FpUnaryOp::Abs => value.abs().to_bits(),
            FpUnaryOp::Neg => (-value).to_bits(),
            FpUnaryOp::Sqrt => value.sqrt().to_bits(),
            _ => unreachable!("this table only names the sign and square-root forms"),
        };
        assert_eq!(got, want, "{op:?} {value}");
    }
    // The sign of a negated NaN flips and sqrt of a negative value is the default NaN.
    let function = hand_function("fp-unary-nan", |builder| {
        let input = builder.constant_float(Type::F64, QNAN64).unwrap();
        let out = builder.fp_unary(FpUnaryOp::Neg, input).unwrap();
        let bits = builder.bitcast(out, Type::I64).unwrap();
        (bits, 8)
    });
    let mut state = CpuState::new();
    assert_eq!(
        u64::from_le_bytes(run_hand(&function, &mut state)[0].1),
        QNAN64 | 0x8000_0000_0000_0000
    );
}

#[test]
fn hand_built_minmax_nan_and_zero_rules() {
    // Ordered values.
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F64, f64_bits(1.0), f64_bits(2.0)),
        f64_bits(2.0)
    );
    assert_eq!(
        hand_binary(FpBinaryOp::Min, Type::F64, f64_bits(1.0), f64_bits(2.0)),
        f64_bits(1.0)
    );
    // Equal zeros: FMAX takes the most positive sign, FMIN the most negative.
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F64, f64_bits(-0.0), f64_bits(0.0)),
        f64_bits(0.0)
    );
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F64, f64_bits(0.0), f64_bits(-0.0)),
        f64_bits(0.0)
    );
    assert_eq!(
        hand_binary(FpBinaryOp::Min, Type::F64, f64_bits(-0.0), f64_bits(0.0)),
        f64_bits(-0.0)
    );
    assert_eq!(
        hand_binary(FpBinaryOp::Min, Type::F64, f64_bits(0.0), f64_bits(-0.0)),
        f64_bits(-0.0)
    );
    // NaN propagation: FMAX/FMIN return the NaN, quietened, whatever the order.
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F64, QNAN64, f64_bits(1.0)),
        QNAN64
    );
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F64, f64_bits(1.0), QNAN64),
        QNAN64
    );
    assert_eq!(
        hand_binary(FpBinaryOp::Min, Type::F64, SNAN64, f64_bits(1.0)),
        SNAN64 | 0x0008_0000_0000_0000
    );
    // A quiet NaN *after* a signalling one still loses to the signalling NaN.
    let quiet = 0x7ff8_0000_0000_0002;
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F64, quiet, SNAN64),
        SNAN64 | 0x0008_0000_0000_0000
    );
    // A lone quiet NaN loses to the number in the numeric forms.
    assert_eq!(
        hand_binary(FpBinaryOp::MaxNum, Type::F64, QNAN64, f64_bits(1.0)),
        f64_bits(1.0)
    );
    assert_eq!(
        hand_binary(FpBinaryOp::MinNum, Type::F64, QNAN64, f64_bits(1.0)),
        f64_bits(1.0)
    );
    assert_eq!(
        hand_binary(FpBinaryOp::MaxNum, Type::F64, f64_bits(1.0), QNAN64),
        f64_bits(1.0)
    );
    // ... but a signalling NaN still propagates through the numeric forms.
    assert_eq!(
        hand_binary(FpBinaryOp::MaxNum, Type::F64, SNAN64, f64_bits(1.0)),
        SNAN64 | 0x0008_0000_0000_0000
    );
    // Two quiet NaNs: the first one wins.
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F64, QNAN64, quiet),
        QNAN64
    );
    // A signalling NaN beats a quiet one in the numeric forms too: the identity substitution
    // only replaces a *lone* quiet NaN, so the surviving signalling NaN is propagated and
    // quietened. Both operand orders must agree.
    let quietened_snan64 = SNAN64 | 0x0008_0000_0000_0000;
    for op in [FpBinaryOp::MaxNum, FpBinaryOp::MinNum] {
        assert_eq!(
            hand_binary(op, Type::F64, SNAN64, QNAN64),
            quietened_snan64,
            "{op:?} sNaN, qNaN"
        );
        assert_eq!(
            hand_binary(op, Type::F64, QNAN64, SNAN64),
            quietened_snan64,
            "{op:?} qNaN, sNaN"
        );
    }
    assert_eq!(
        hand_binary(FpBinaryOp::MaxNum, Type::F32, SNAN32, QNAN32),
        SNAN32 | 0x0040_0000,
    );
    // f32 forms behave the same way.
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F32, QNAN32, f32_bits(1.0)),
        QNAN32
    );
    assert_eq!(
        hand_binary(FpBinaryOp::MinNum, Type::F32, QNAN32, f32_bits(1.0)),
        f32_bits(1.0)
    );
    assert_eq!(
        hand_binary(FpBinaryOp::Max, Type::F32, f32_bits(-0.0), f32_bits(0.0)),
        f32_bits(0.0)
    );
}

#[test]
fn hand_built_fma_matches_the_fused_result() {
    let a = 1.0 + f64::EPSILON;
    let b = 1.0 + f64::EPSILON;
    let c = -(a * b);
    let fused = a.mul_add(b, c);
    let function = hand_function("fp-fma", |builder| {
        let av = builder.constant_float(Type::F64, a.to_bits()).unwrap();
        let bv = builder.constant_float(Type::F64, b.to_bits()).unwrap();
        let cv = builder.constant_float(Type::F64, c.to_bits()).unwrap();
        let out = builder.fp_fma(FpFmaOp::Madd, av, bv, cv).unwrap();
        let bits = builder.bitcast(out, Type::I64).unwrap();
        (bits, 8)
    });
    let mut state = CpuState::new();
    let got = u64::from_le_bytes(run_hand(&function, &mut state)[0].1);
    assert_eq!(
        got,
        fused.to_bits(),
        "fused multiply-add must not round twice"
    );
    assert_ne!(
        got,
        (a * b + c).to_bits(),
        "the result must differ from the split form"
    );

    // FMSUB negates the multiplicand, FNMADD the addend, FNMSUB both (AArch64's FPMulAdd
    // parameterisation).
    for (op, expected) in [
        (FpFmaOp::Msub, (-a).mul_add(b, c)),
        (FpFmaOp::Nmadd, a.mul_add(b, -c)),
        (FpFmaOp::Nmsub, (-a).mul_add(b, -c)),
    ] {
        let function = hand_function("fp-fma-forms", |builder| {
            let av = builder.constant_float(Type::F64, a.to_bits()).unwrap();
            let bv = builder.constant_float(Type::F64, b.to_bits()).unwrap();
            let cv = builder.constant_float(Type::F64, c.to_bits()).unwrap();
            let out = builder.fp_fma(op, av, bv, cv).unwrap();
            let bits = builder.bitcast(out, Type::I64).unwrap();
            (bits, 8)
        });
        let mut state = CpuState::new();
        assert_eq!(
            u64::from_le_bytes(run_hand(&function, &mut state)[0].1),
            expected.to_bits(),
            "{op:?}"
        );
    }
}

#[test]
fn hand_built_compare_flags() {
    // Every ordered/unordered predicate, including a NaN pair, in both formats.
    let cases = [
        (1.0f64, 2.0f64),
        (2.0, 1.0),
        (2.0, 2.0),
        (-0.0, 0.0),
        (f64::NAN, 2.0),
        (2.0, f64::NAN),
        (f64::INFINITY, f64::MAX),
    ];
    for (a, b) in cases {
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
            let function = hand_function("fp-cmp", |builder| {
                let av = builder.constant_float(Type::F64, a.to_bits()).unwrap();
                let bv = builder.constant_float(Type::F64, b.to_bits()).unwrap();
                let flag = builder.fp_cmp(pred, false, av, bv).unwrap();
                let wide = builder.cast(CastOp::Zext, flag, Type::I64).unwrap();
                (wide, 8)
            });
            let mut state = CpuState::new();
            let got = u64::from_le_bytes(run_hand(&function, &mut state)[0].1);
            let want = match pred {
                FpCmpPred::Eq => a == b,
                FpCmpPred::Ne => a != b,
                FpCmpPred::Lt => a < b,
                FpCmpPred::Le => a <= b,
                FpCmpPred::Gt => a > b,
                FpCmpPred::Ge => a >= b,
                FpCmpPred::Ord => !a.is_nan() && !b.is_nan(),
                FpCmpPred::Unord => a.is_nan() || b.is_nan(),
            };
            assert_eq!(got, u64::from(want), "{pred:?} {a} {b}");
        }
    }
}

#[test]
fn hand_built_conversions_saturate_like_aarch64() {
    /// Runs one conversion and returns the low 8 bytes of the result.
    fn convert(op: FpConvertOp, from: Type, to: Type, bits: u64) -> u64 {
        let function = hand_function("fp-convert", |builder| {
            let value = if from.is_float() {
                builder.constant_float(from, bits).unwrap()
            } else {
                builder.constant_int(from, u128::from(bits)).unwrap()
            };
            let out = builder.fp_convert(op, value, to).unwrap();
            let store_ty = if to.is_float() {
                builder
                    .bitcast(
                        out,
                        if to == Type::F32 {
                            Type::I32
                        } else {
                            Type::I64
                        },
                    )
                    .unwrap()
            } else {
                out
            };
            let size = if to == Type::F32 || (to.is_int() && to.int_bits() == Some(32)) {
                4
            } else {
                8
            };
            (store_ty, size)
        });
        let mut state = CpuState::new();
        let bytes = run_hand(&function, &mut state)[0].1;
        u64::from_le_bytes(bytes)
    }

    // Integer to float.
    assert_eq!(
        convert(FpConvertOp::SCvtf, Type::I64, Type::F64, (-7i64) as u64),
        f64_bits(-7.0)
    );
    assert_eq!(
        convert(FpConvertOp::SCvtf, Type::I32, Type::F32, 13),
        f32_bits(13.0)
    );
    assert_eq!(
        convert(FpConvertOp::UCvtf, Type::I32, Type::F64, 0xffff_ffff),
        f64_bits(4_294_967_295.0)
    );
    assert_eq!(
        convert(FpConvertOp::UCvtf, Type::I64, Type::F64, u64::MAX),
        f64_bits(18_446_744_073_709_551_616.0)
    );
    assert_eq!(
        convert(FpConvertOp::UCvtf, Type::I64, Type::F64, (1u64 << 63) + 1),
        f64_bits(9_223_372_036_854_775_808.0)
    );

    // Float to integer: round toward zero, saturating, NaN to zero.
    assert_eq!(
        convert(FpConvertOp::FCvtzs, Type::F64, Type::I64, f64_bits(3.75)),
        3
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzs, Type::F64, Type::I64, f64_bits(-3.75)),
        (-3i64) as u64
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzs, Type::F64, Type::I64, f64_bits(1e300)),
        0x7fff_ffff_ffff_ffff
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzs, Type::F64, Type::I64, f64_bits(-1e300)),
        0x8000_0000_0000_0000
    );
    assert_eq!(
        convert(
            FpConvertOp::FCvtzs,
            Type::F64,
            Type::I64,
            f64_bits(f64::NAN)
        ),
        0
    );
    assert_eq!(
        convert(
            FpConvertOp::FCvtzs,
            Type::F64,
            Type::I64,
            f64_bits(f64::INFINITY)
        ),
        0x7fff_ffff_ffff_ffff
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzs, Type::F64, Type::I32, f64_bits(3e9)),
        0x7fff_ffff
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzs, Type::F64, Type::I32, f64_bits(-3e9)),
        0x8000_0000
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzs, Type::F32, Type::I32, f32_bits(7.9)),
        7
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzu, Type::F64, Type::I32, f64_bits(-1.0)),
        0
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzu, Type::F64, Type::I32, f64_bits(5e9)),
        0xffff_ffff
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzu, Type::F64, Type::I64, f64_bits(1.5e19)),
        15_000_000_000_000_000_000
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzu, Type::F64, Type::I64, f64_bits(1e20)),
        0xffff_ffff_ffff_ffff
    );
    assert_eq!(
        convert(FpConvertOp::FCvtzu, Type::F64, Type::I64, f64_bits(9.3e18)),
        9_300_000_000_000_000_000u64
    );

    // Format changes.
    assert_eq!(
        convert(FpConvertOp::Widen, Type::F32, Type::F64, f32_bits(1.5)),
        f64_bits(1.5)
    );
    assert_eq!(
        convert(FpConvertOp::Narrow, Type::F64, Type::F32, f64_bits(1.5)),
        f32_bits(1.5)
    );
    assert_eq!(
        convert(
            FpConvertOp::Narrow,
            Type::F64,
            Type::F32,
            f64_bits(f64::NAN)
        ),
        0x7fc0_0000
    );
}

#[test]
fn hand_built_flag_assembly_and_fpcr_state() {
    // NzcvFromBits must produce the architectural tuple, and FPCR/FPSR reads and writes must
    // round-trip through CpuState exactly.
    let live = LiveSet::empty()
        .with(StateKey::Nzcv)
        .with(StateKey::Fpcr)
        .with(StateKey::Fpsr);
    let mut builder = Builder::new("flags", live, &[]);
    let one = builder.constant_int(Type::I1, 1).unwrap();
    let zero = builder.constant_int(Type::I1, 0).unwrap();
    let nzcv = builder.nzcv_from_bits(one, zero, one, zero).unwrap();
    builder.set_state(StateKey::Nzcv, nzcv).unwrap();
    let fpcr = builder.get_state(StateKey::Fpcr).unwrap();
    let doubled = builder.binary(rox_ir::BinOp::Add, fpcr, fpcr).unwrap();
    builder.set_state(StateKey::Fpsr, doubled).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let function = builder.finish_verified().unwrap();
    for kind in ALLOCATORS {
        let compiled = compile_function(&function, &BackendConfig::new().with_alloc(kind)).unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = CpuState::new();
        state.fpcr = 0x0040_0000;
        let mut mem = vec![0u8; 0x100];
        runner.run(&mut state, &mut mem);
        assert_eq!(state.nzcv, 0xa000_0000, "{}: N=1 Z=0 C=1 V=0", kind.name());
        assert_eq!(state.fpsr, 0x0080_0000, "{}: fpsr = 2 * fpcr", kind.name());
        assert_eq!(state.fpcr, 0x0040_0000, "{}: fpcr unchanged", kind.name());
    }
}

// ---------------------------------------------------------------------------
// Lifted differential: A64 scalar FP sequences against rox-interp
// ---------------------------------------------------------------------------

// Hand encoders for the scalar FP data-processing forms, all in the shape the rox-a64 decoder
// accepts. The base words are the single-precision encodings; bit 22 selects binary64.

/// A two-source FP operation: `op Sd, Sn, Sm`.
const fn fp2(base: u32, double: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    base | ((double as u32) << 22) | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

/// A one-source FP operation: `op Sd, Sn`.
const fn fp1(base: u32, double: bool, rd: u32, rn: u32) -> u32 {
    base | ((double as u32) << 22) | ((rn & 31) << 5) | (rd & 31)
}

const FADD: u32 = 0x1E20_2800;
const FSUB: u32 = 0x1E20_3800;
const FMUL: u32 = 0x1E20_0800;
const FDIV: u32 = 0x1E20_1800;
const FMAX: u32 = 0x1E20_4800;
const FMIN: u32 = 0x1E20_5800;
const FMAXNM: u32 = 0x1E20_6800;
const FMINNM: u32 = 0x1E20_7800;
const FMOV_REG: u32 = 0x1E20_4000;
const FABS: u32 = 0x1E20_C000;
const FNEG: u32 = 0x1E21_4000;
const FSQRT: u32 = 0x1E21_C000;

/// `FCMP/FCMPE Sn, Sm`: bit 4 is the signalling form.
fn fcmp(rn: u32, rm: u32, double: bool, signal: bool) -> u32 {
    0x1E20_2000
        | ((double as u32) << 22)
        | (u32::from(signal) << 4)
        | ((rm & 31) << 16)
        | ((rn & 31) << 5)
}

/// `FCMP/FCMPE Sn, #0.0`.
fn fcmp_zero(rn: u32, double: bool, signal: bool) -> u32 {
    0x1E20_2000 | ((double as u32) << 22) | (u32::from(signal) << 4) | (1 << 3) | ((rn & 31) << 5)
}

/// `FMADD/FMSUB/FNMADD/FNMSUB Sd, Sn, Sm, Sa`: op bit 0 is o0 (bit 15) and bit 1 is o1
/// (bit 21), the two negate controls of the fused operation.
///
/// The two negated forms are checked against rox-interp like everything else; note that
/// rox-interp's `FpTernaryOp::Nmadd` computes -(Sa + Sn*Sm) and its `Nmsub` computes
/// Sn*Sm - Sa, i.e. the two names are swapped relative to the ARM ARM. The T2 lift matches
/// rox-interp, so a guest sees the same value whichever tier executes the instruction; the
/// lifter's documentation records the discrepancy.
fn fmadd(op: u32, double: bool, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x1F00_0000
        | ((double as u32) << 22)
        | ((op & 2) << 20)
        | ((op & 1) << 15)
        | ((rm & 31) << 16)
        | ((ra & 31) << 10)
        | ((rn & 31) << 5)
        | (rd & 31)
}

/// `FCVTZS/FCVTZU Wd/Xd, Sn/Dn`; `signed` selects FCVTZS.
fn fp_to_int(signed: bool, wide: bool, double: bool, rd: u32, rn: u32) -> u32 {
    let base = if signed { 0x1E38_0000 } else { 0x1E39_0000 };
    base | ((wide as u32) << 31) | ((double as u32) << 22) | ((rn & 31) << 5) | (rd & 31)
}

/// `SCVTF/UCVTF Sd/Dd, Wn/Xn`.
fn int_to_fp(signed: bool, wide: bool, double: bool, rd: u32, rn: u32) -> u32 {
    let base = if signed { 0x1E22_0000 } else { 0x1E23_0000 };
    base | ((wide as u32) << 31) | ((double as u32) << 22) | ((rn & 31) << 5) | (rd & 31)
}

/// `FCVT d, s` / `FCVT s, d`.
const FCVT_S_TO_D: u32 = 0x1E22_C000;
const FCVT_D_TO_S: u32 = 0x1E62_4000;

/// The FP immediate form `FMOV Dd/Sd, #imm8`.
fn fmov_imm(imm8: u8, double: bool, rd: u32) -> u32 {
    0x1E20_1000 | ((double as u32) << 22) | (u32::from(imm8) << 13) | (rd & 31)
}

/// Compares two states the way the FP tests need.
///
/// Everything except FPSR must match; FPSR is the one documented policy difference, because the
/// T2 FP lowerings do not accumulate exception flags (rox-interp, running through rox-softfloat,
/// does). The caller asserts separately that the T2 side left FPSR untouched, so the divergence
/// stays explicit instead of being papered over.
fn assert_same_fp_state(
    expected: &CpuState,
    actual: &CpuState,
    expected_pc: u64,
    actual_pc: u64,
    context: &str,
) {
    let mut expected = *expected;
    expected.fpsr = actual.fpsr;
    assert_same_state(&expected, actual, expected_pc, actual_pc, context);
}

/// Runs a lifted region and returns the state after it, cross-checking the IR evaluator, both
/// allocators and rox-interp.
fn fp_differential(words: &[u32], state: CpuState) -> CpuState {
    let source = code_memory(words);
    let region = match lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default()) {
        Ok(region) => region,
        Err(error) => panic!("lift failed: {error}\nwords {words:08x?}"),
    };
    // A straight-line region covers every word exactly once; a region with a branch target
    // decodes the target block twice (as a fall-through and as a branch target).
    let lifted: usize = region
        .blocks
        .iter()
        .filter(|block| block.guest_bytes != 0)
        .map(|block| block.instruction_count)
        .sum();
    assert!(lifted >= words.len(), "{}", region.function.to_text());

    // Reference 1: the IR evaluator.
    let mut evaluated_state = state;
    let mut evaluated_mem = source.clone();
    let exit_pc =
        run_ir(&region, &mut evaluated_state, &mut evaluated_mem).unwrap_or_else(|error| {
            panic!(
                "IR evaluation failed: {error}\n{}",
                region.function.to_text()
            )
        });

    // Reference 2: rox-interp, stepped to the same guest PC.
    let mut interp_state = state;
    let mut interp_mem = source.clone();
    let mut steps = 0usize;
    while interp_state.pc != exit_pc {
        assert!(steps < 4096, "interp did not reach {exit_pc:#x}");
        rox_interp::step(&mut interp_state, &mut interp_mem).unwrap_or_else(|trap| {
            panic!("interp trap at step {steps}: {trap:?} words {words:08x?}")
        });
        steps += 1;
    }

    let context = format!("words {words:08x?}\n{}", region.function.to_text());
    assert_eq!(
        evaluated_state.fpsr, state.fpsr,
        "the IR evaluator must not write FPSR\n{context}"
    );
    assert_same_fp_state(&interp_state, &evaluated_state, exit_pc, exit_pc, &context);
    assert_same_memory(&interp_mem, &evaluated_mem, &context);

    // The compiled backend, under both allocators. Every engine starts from the *same* initial
    // state: feeding one engine's result into the next would re-enter the region with a spent
    // loop counter.
    let initial = state;
    let mut final_state = state;
    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = _compile(&region.function, &config)
            .unwrap_or_else(|error| panic!("{} compile failed: {error}\n{context}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual_state = initial;
        let mut actual_mem = source.clone();
        let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);
        let site = compiled.exits.get(exit.site as usize).unwrap();
        assert_eq!(
            site.pc,
            Some(exit_pc),
            "{}: exit site bound {:?}, expected {exit_pc:#x}\n{context}",
            kind.name(),
            site.pc
        );
        assert_eq!(
            actual_state.fpsr,
            interp_state.fpsr,
            "{}: generated code accumulates FPSR exactly like rox-interp\n{context}",
            kind.name()
        );
        assert_same_fp_state(
            &interp_state,
            &actual_state,
            exit_pc,
            actual_state.pc,
            &format!("{} {context}", kind.name()),
        );
        assert_same_memory(&interp_mem, &actual_mem, &context);
        final_state = actual_state;
    }
    final_state
}

/// Builds a three-instruction FP case: load both operands from GPRs into the FPU, apply `op`,
/// and read the result back into x2 as raw bits.
fn fp_case(op: u32, double: bool, a: u64, b: u64) -> CpuState {
    let words = [
        fmov_gpr(false, double, 0, 0),
        fmov_gpr(false, double, 1, 1),
        op,
        fmov_gpr(true, double, 2, 2),
        exit_branch(),
    ];
    let mut state = initial_state(7);
    state.x[0] = a;
    state.x[1] = b;
    let result = fp_differential(&words, state);
    // The result's low lane must be in x2, and the rest of the architectural V register (the
    // lane above it) must be zero after a scalar write.
    let bits = if double {
        result.x[2]
    } else {
        u64::from(result.x[2] as u32)
    };
    assert_eq!(
        result.v[2]
            & !(if double {
                u64::MAX as u128
            } else {
                u64::from(u32::MAX) as u128
            }),
        0,
        "high lane not zeroed"
    );
    state.x[0] = bits;
    state
}

#[test]
fn lifted_fp_arithmetic_and_minmax_match_interp() {
    let interesting = [
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        1.5,
        2.25,
        3.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        f64::MIN_POSITIVE,
        5e-324,
        0x7ff8_0000_0000_0001u64 as f64, // quiet NaN with a payload
        f64::from_bits(0x7ff0_0000_0000_0001), // signalling NaN
    ];
    let ops = [
        ("fadd", FADD),
        ("fsub", FSUB),
        ("fmul", FMUL),
        ("fdiv", FDIV),
        ("fmax", FMAX),
        ("fmin", FMIN),
        ("fmaxnm", FMAXNM),
        ("fminnm", FMINNM),
    ];
    for double in [false, true] {
        for (name, base) in ops {
            for a in interesting {
                for b in [
                    interesting[2],
                    interesting[6],
                    interesting[12],
                    interesting[13],
                ] {
                    let (abits, bbits) = if double {
                        (a.to_bits(), b.to_bits())
                    } else {
                        (
                            u64::from((a as f32).to_bits()),
                            u64::from((b as f32).to_bits()),
                        )
                    };
                    let op = fp2(base, double, 2, 0, 1);
                    let state = fp_case(op, double, abits, bbits);
                    let _ = (name, state);
                }
            }
        }
    }
}

#[test]
fn lifted_fp_unary_sqrt_and_fma_match_interp() {
    for double in [false, true] {
        for base in [FABS, FNEG, FSQRT] {
            for a in [
                1.0f64,
                -1.0,
                0.0,
                -0.0,
                2.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ] {
                let bits = if double {
                    a.to_bits()
                } else {
                    u64::from((a as f32).to_bits())
                };
                let words = [
                    fmov_gpr(false, double, 0, 0),
                    fp1(base, double, 1, 0),
                    fmov_gpr(true, double, 1, 2),
                    exit_branch(),
                ];
                let mut state = initial_state(11);
                state.x[0] = bits;
                fp_differential(&words, state);
            }
        }
        // The four fused forms: A64 encodes them as op bits 14:15 with bit 21 as the second bit.
        for (op_bits, label) in [(0u32, "madd"), (1, "msub"), (2, "nmadd"), (3, "nmsub")] {
            let words = [
                fmov_gpr(false, double, 0, 0),
                fmov_gpr(false, double, 1, 1),
                fmov_gpr(false, double, 2, 2),
                fmadd(op_bits, double, 3, 0, 1, 2),
                fmov_gpr(true, double, 3, 4),
                exit_branch(),
            ];
            for (a, b, c) in [
                (1.5f64, 2.25f64, 0.125f64),
                (-1.5, 2.25, 0.125),
                (1.5, -2.25, -0.125),
                (1.0 + f64::EPSILON, 1.0 + f64::EPSILON, -1.0),
            ] {
                let mut state = initial_state(13);
                state.x[0] = if double {
                    a.to_bits()
                } else {
                    u64::from((a as f32).to_bits())
                };
                state.x[1] = if double {
                    b.to_bits()
                } else {
                    u64::from((b as f32).to_bits())
                };
                state.x[2] = if double {
                    c.to_bits()
                } else {
                    u64::from((c as f32).to_bits())
                };
                let result = fp_differential(&words, state);
                assert_ne!(result.x[0], 0, "{label}");
            }
        }
    }
}

#[test]
fn lifted_fp_compare_sets_nzcv_like_interp() {
    for double in [false, true] {
        for signal in [false, true] {
            for (a, b) in [
                (1.0f64, 2.0),
                (2.0, 1.0),
                (2.0, 2.0),
                (f64::NAN, 1.0),
                (1.0, f64::NAN),
                (-0.0, 0.0),
                (f64::INFINITY, f64::MAX),
            ] {
                let words = [
                    fmov_gpr(false, double, 0, 0),
                    fmov_gpr(false, double, 1, 1),
                    fcmp(0, 1, double, signal),
                    exit_branch(),
                ];
                let mut state = initial_state(17);
                state.x[0] = if double {
                    a.to_bits()
                } else {
                    u64::from((a as f32).to_bits())
                };
                state.x[1] = if double {
                    b.to_bits()
                } else {
                    u64::from((b as f32).to_bits())
                };
                fp_differential(&words, state);
                // The compare-against-zero form.
                let words = [
                    fmov_gpr(false, double, 0, 0),
                    fcmp_zero(0, double, signal),
                    exit_branch(),
                ];
                let mut state = initial_state(19);
                state.x[0] = if double {
                    a.to_bits()
                } else {
                    u64::from((a as f32).to_bits())
                };
                fp_differential(&words, state);
            }
        }
    }
}

#[test]
fn lifted_fp_conversions_match_interp() {
    for double in [false, true] {
        for wide in [false, true] {
            for signed in [false, true] {
                // Integer to float.
                let words = [
                    int_to_fp(signed, wide, double, 1, 0),
                    fmov_gpr(true, double, 1, 2),
                    exit_branch(),
                ];
                for value in [
                    0u64,
                    1,
                    0xffff_ffff,
                    0x8000_0000_0000_0000,
                    0x7fff_ffff_ffff_ffff,
                    u64::MAX,
                    12_345,
                ] {
                    let mut state = initial_state(23);
                    state.x[0] = value;
                    fp_differential(&words, state);
                }
                // Float to integer.
                let words = [
                    fmov_gpr(false, double, 0, 0),
                    fp_to_int(signed, wide, double, 1, 0),
                    exit_branch(),
                ];
                for value in [
                    0.0f64,
                    -0.0,
                    3.75,
                    -3.75,
                    1e18,
                    -1e18,
                    1e300,
                    -1e300,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NAN,
                    9.3e18,
                ] {
                    let mut state = initial_state(29);
                    state.x[0] = if double {
                        value.to_bits()
                    } else {
                        u64::from((value as f32).to_bits())
                    };
                    fp_differential(&words, state);
                }
            }
        }
        // Format conversion, both directions.
        let words = [
            fmov_gpr(false, false, 0, 0),
            FCVT_S_TO_D,
            fmov_gpr(true, true, 1, 1),
            exit_branch(),
        ];
        let mut state = initial_state(31);
        state.x[0] = u64::from(1.5f32.to_bits());
        fp_differential(&words, state);
        let words = [
            fmov_gpr(false, true, 0, 0),
            FCVT_D_TO_S,
            fmov_gpr(true, false, 1, 1),
            exit_branch(),
        ];
        let mut state = initial_state(37);
        state.x[0] = 1.5f64.to_bits();
        fp_differential(&words, state);
    }
}

#[test]
fn lifted_fp_register_moves_match_interp() {
    for double in [false, true] {
        // FMOV reg, FMOV (immediate), and the lane-zeroing rule for both widths.
        for imm8 in [0x00u8, 0x0f, 0x30, 0x70, 0x7f, 0x80, 0xf0] {
            let words = [
                fmov_imm(imm8, double, 1),
                fmov_gpr(true, double, 1, 2),
                exit_branch(),
            ];
            let state = initial_state(41);
            fp_differential(&words, state);
        }
        let words = [
            fmov_gpr(false, double, 0, 0),
            fp1(FMOV_REG, double, 3, 0),
            fmov_gpr(true, double, 3, 4),
            exit_branch(),
        ];
        let state = initial_state(43);
        fp_differential(&words, state);
    }
}

#[test]
fn lifted_fp_loop_matches_interp() {
    // A guest FP loop: x0 counts down, d0 accumulates x1 * 1.5 each iteration and the loop exits
    // when the counter reaches zero.
    let words = [
        fmov_gpr(false, true, 2, 0), // fmov d0, x2   (the accumulator)
        fmov_gpr(false, true, 1, 1), // fmov d1, x1   (the multiplicand)
        fmov_imm(0x78, true, 2),     // fmov d2, #1.5
        fp2(FMUL, true, 3, 1, 2),    // fmul d3, d1, d2
        fp2(FADD, true, 0, 0, 3),    // fadd d0, d0, d3
        addsub_imm(0, 0, 1, false, true, false, true), // sub x0, x0, #1
        addsub_imm(31, 0, 0, false, false, true, true), // cmp x0, #0
        b_cond(1, -16),              // b.ne to the fmul
        fmov_gpr(true, true, 0, 4),  // fmov x4, d0
        exit_branch(),
    ];
    let mut state = initial_state(47);
    state.x[0] = 5;
    state.x[1] = 2.0f64.to_bits();
    state.x[2] = 5.0f64.to_bits();
    let result = fp_differential(&words, state);
    // Five iterations of 2.0 * 1.5 = 3.0 added to 5.0: 20.0.
    assert_eq!(f64::from_bits(result.x[4]), 20.0);
}

#[test]
fn fp_environment_guard_falls_back_when_fpcr_is_not_default() {
    // A region that computes with floating point carries an entry guard on FPCR. With a default
    // FPCR the guard passes and the region runs; with a non-zero FPCR the generated code leaves
    // through the guard pad, whose exit has no bound PC so the dispatcher finishes one
    // instruction in T0.
    let words = [
        fmov_gpr(false, true, 0, 0),
        fp2(FADD, true, 2, 0, 1),
        fmov_gpr(true, true, 2, 2),
        exit_branch(),
    ];
    let source = code_memory(&words);
    let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default()).unwrap();
    // The exit contract the dispatcher consumes: the guard exit has no bound PC and no target
    // register, and the block it names is described as a one-instruction region block at the
    // entry PC (so the dispatcher's "re-execute this instruction in T0" source PC is the entry).
    let guard = region
        .exits
        .iter()
        .find(|exit| exit.pc.is_none() && exit.target_reg.is_none())
        .expect("a region with FP work has a guard exit");
    assert!(matches!(guard.kind, rox_t2::lifter::ExitKind::Indirect));
    assert!(guard.block.is_none());
    let pad_block = region
        .blocks
        .iter()
        .find(|block| block.block == guard.from)
        .expect("the guard pad is described as a region block");
    assert_eq!(pad_block.pc, region.entry_pc);
    assert_eq!(pad_block.instruction_count, 1);

    // The IR evaluator takes the guard path too, and reports a stop with no bound PC.
    let mut state = initial_state(53);
    state.fpcr = 0x0040_0000; // a non-default rounding mode
    let mut mem = source.clone();
    let stop = run_ir_stop(&region, &mut state, &mut mem).unwrap();
    assert!(
        stop.target_reg.is_none(),
        "guard exit names no target register"
    );

    // The compiled code must take the same path: a Dispatch exit with no bound PC.
    for kind in ALLOCATORS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = _compile(&region.function, &config).unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        for fpcr in [0x0040_0000u32, 0x0100_0000, 1] {
            let mut actual = initial_state(53);
            actual.fpcr = fpcr;
            let mut memory = source.clone();
            let exit = runner.run(&mut actual, &mut memory.bytes);
            let site = compiled.exits.get(exit.site as usize).unwrap();
            assert_eq!(
                site.pc,
                None,
                "{}: non-default fpcr {fpcr:#x} must take the guard exit",
                kind.name()
            );
            assert_eq!(
                actual.fpcr,
                fpcr,
                "{}: the guard must not write FPCR",
                kind.name()
            );
        }
        // ... and with the default environment the region runs to its bound exit.
        let mut actual = initial_state(53);
        actual.fpcr = 0;
        let mut memory = source.clone();
        let exit = runner.run(&mut actual, &mut memory.bytes);
        let site = compiled.exits.get(exit.site as usize).unwrap();
        // The region ends at the b in its last-but-one word.
        let branch_pc = CODE + 3 * 4;
        assert_eq!(site.pc, Some(branch_pc + 0x400), "{}", kind.name());
        // The cumulative FPSR flags match rox-interp's for the same three instructions.
        let mut reference = initial_state(53);
        reference.fpcr = 0;
        let mut reference_mem = source.clone();
        for _ in 0..3 {
            rox_interp::step(&mut reference, &mut reference_mem).unwrap();
        }
        assert_eq!(actual.fpsr, reference.fpsr, "{}: FPSR", kind.name());
    }
}
