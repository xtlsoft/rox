//! Hand-built IR tests for the lane-wise vector integer backend slice.
//!
//! Every case is compiled with both allocation strategies and executed against a scalar reference
//! model of the IR semantics, because the whole point of these operations is the lane structure:
//! VectorBin wraps inside each lane, VectorDup replicates one scalar, VectorCmpZero yields
//! all-ones or all-zero lanes, and a Q = 0 operation must zero the upper half of the 128-bit
//! container (the architectural D-register write rule) instead of leaving stale bits behind.

mod common;

use rox_ir::{
    Builder, CmpPred, Function, InstKind, LiveSet, StateKey, Type, VectorBinOp, VectorLane,
};
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, Exit, compile_function};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

const LANES: [VectorLane; 4] = [VectorLane::B, VectorLane::H, VectorLane::S, VectorLane::D];

const BF_OPS: [VectorBinOp; 5] = [
    VectorBinOp::Add,
    VectorBinOp::Sub,
    VectorBinOp::And,
    VectorBinOp::Orr,
    VectorBinOp::Eor,
];

/// A64 encodes the vector multiply only at 8-, 16- and 32-bit lanes.
const MUL_LANES: [VectorLane; 3] = [VectorLane::B, VectorLane::H, VectorLane::S];

const PREDS: [CmpPred; 10] = [
    CmpPred::Eq,
    CmpPred::Ne,
    CmpPred::Slt,
    CmpPred::Sle,
    CmpPred::Sgt,
    CmpPred::Sge,
    CmpPred::Ult,
    CmpPred::Ule,
    CmpPred::Ugt,
    CmpPred::Uge,
];

// ---------------------------------------------------------------------------
// reference model
// ---------------------------------------------------------------------------

fn lane_mask(lane: VectorLane) -> u128 {
    let bits = lane.bits();
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn apply_q(q: bool, value: u128) -> u128 {
    if q {
        value
    } else {
        value & u128::from(u64::MAX)
    }
}

fn reference_bin(op: VectorBinOp, lane: VectorLane, q: bool, a: u128, b: u128) -> u128 {
    // The authoritative reference model lives in the shared test helpers so that the
    // hand-built and lifted suites cannot disagree about a lane's edge cases.
    common::eval_vector_bin(op, lane, q, a, b)
}

fn reference_dup(lane: VectorLane, q: bool, scalar: u128) -> u128 {
    let element = lane_mask(lane);
    let value = scalar & element;
    let mut out = 0u128;
    for index in 0..lane.lanes() {
        out |= value << (u32::from(index) * u32::from(lane.bits()));
    }
    apply_q(q, out)
}

fn reference_cmp(pred: CmpPred, lane: VectorLane, q: bool, a: u128) -> u128 {
    let element = lane_mask(lane);
    let bits = lane.bits();
    let signed = |value: u128| -> i128 {
        let shift = 128 - bits;
        ((value << shift) as i128) >> shift
    };
    let mut out = 0u128;
    for index in 0..lane.lanes() {
        let shift = u32::from(index) * u32::from(bits);
        let value = (a >> shift) & element;
        let set = match pred {
            CmpPred::Eq => value == 0,
            CmpPred::Ne => value != 0,
            CmpPred::Sgt => signed(value) > 0,
            CmpPred::Sge => signed(value) >= 0,
            CmpPred::Slt => signed(value) < 0,
            CmpPred::Sle => signed(value) <= 0,
            CmpPred::Ugt => value != 0,
            CmpPred::Uge => true,
            CmpPred::Ult => false,
            CmpPred::Ule => value == 0,
        };
        if set {
            out |= element << shift;
        }
    }
    apply_q(q, out)
}

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

fn compile(function: &Function, alloc: AllocKind) -> rox_t2::backend::CompiledFunction {
    let config = BackendConfig::new().with_alloc(alloc);
    compile_function(function, &config).unwrap_or_else(|error| {
        panic!(
            "{} did not compile with {}: {error}\n{}",
            function.name(),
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

/// Builds v2 = v0 <op> v1 and runs one operand pair through both allocators.
fn check_bin(op: VectorBinOp, lane: VectorLane, q: bool, a: u128, b: u128) {
    let mut builder = Builder::new("vector-bin", LiveSet::empty(), &[]);
    let lhs = builder.get_state(StateKey::V(0)).unwrap();
    let rhs = builder.get_state(StateKey::V(1)).unwrap();
    let value = builder.vector_bin(op, lane, q, lhs, rhs).unwrap();
    builder.set_state(StateKey::V(2), value).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();

    let expected = reference_bin(op, lane, q, a, b);
    for alloc in ALLOCS {
        let mut cpu = rox_state::CpuState::new();
        cpu.v[0] = a;
        cpu.v[1] = b;
        let exit = run(&function, alloc, &mut cpu);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(
            cpu.v[2],
            expected,
            "{}: {} len {} q={q} of {a:#034x}, {b:#034x}",
            alloc.name(),
            op.name(),
            lane.name()
        );
        assert_eq!(
            cpu.v[0],
            a,
            "{}: the left operand must be preserved",
            alloc.name()
        );
        assert_eq!(
            cpu.v[1],
            b,
            "{}: the right operand must be preserved",
            alloc.name()
        );
    }
}

fn check_dup(lane: VectorLane, q: bool, scalar: u128) {
    let mut builder = Builder::new("vector-dup", LiveSet::empty(), &[]);
    let gpr = builder.get_state(StateKey::Reg(0)).unwrap();
    let source = if lane.int_type() == Type::I64 {
        gpr
    } else {
        builder
            .cast(rox_ir::CastOp::Trunc, gpr, lane.int_type())
            .unwrap()
    };
    let value = builder.vector_dup(lane, q, source).unwrap();
    builder.set_state(StateKey::V(3), value).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();

    let expected = reference_dup(lane, q, scalar);
    for alloc in ALLOCS {
        let mut cpu = rox_state::CpuState::new();
        cpu.x[0] = scalar as u64;
        let exit = run(&function, alloc, &mut cpu);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(
            cpu.v[3],
            expected,
            "{}: dup len {} q={q} of {scalar:#x}",
            alloc.name(),
            lane.name()
        );
    }
}

fn check_cmp(pred: CmpPred, lane: VectorLane, q: bool, a: u128) {
    let mut builder = Builder::new("vector-cmp", LiveSet::empty(), &[]);
    let value = builder.get_state(StateKey::V(0)).unwrap();
    let result = builder.vector_cmp_zero(pred, lane, q, value).unwrap();
    builder.set_state(StateKey::V(4), result).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();

    let expected = reference_cmp(pred, lane, q, a);
    for alloc in ALLOCS {
        let mut cpu = rox_state::CpuState::new();
        cpu.v[0] = a;
        let exit = run(&function, alloc, &mut cpu);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(
            cpu.v[4],
            expected,
            "{}: cmp.{} len {} q={q} of {a:#034x}",
            alloc.name(),
            pred.name(),
            lane.name()
        );
    }
}

/// A deterministic spread of lane patterns: zero, one, all-ones, sign bits, alternating lanes and
/// pseudorandom values, so carries, borrows and lane boundaries are all exercised.
fn patterns(lane: VectorLane, seed: u64) -> Vec<u128> {
    let bits = u32::from(lane.bits());
    let lanes = u32::from(lane.lanes());
    let element = |index: u32, fill: u128| -> u128 { fill << (index * bits) };
    let mut all_ones = 0u128;
    let mut sign_bits = 0u128;
    let mut alternating = 0u128;
    for index in 0..lanes {
        all_ones |= element(index, lane_mask(lane));
        sign_bits |= element(index, 1u128 << (bits - 1));
        alternating |= element(index, if index % 2 == 0 { lane_mask(lane) } else { 0 });
    }
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut random = 0u128;
    for index in 0..lanes {
        random |= element(index, u128::from(next()));
    }
    vec![0, 1, all_ones, sign_bits, alternating, random, u128::MAX]
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn every_lane_size_binary_op_matches_the_reference() {
    for lane in LANES {
        for q in [false, true] {
            for op in BF_OPS {
                for (index, a) in patterns(lane, 0x1234 + u64::from(lane.bits()))
                    .iter()
                    .enumerate()
                {
                    for b in patterns(lane, 0x5678 + index as u64) {
                        check_bin(op, lane, q, *a, b);
                    }
                }
            }
        }
    }
}

#[test]
fn every_multiply_lane_size_matches_the_reference() {
    // The multiply keeps the low half of each lane product; the byte-lane lowering goes through
    // a 16-bit product and must mask it back to a byte, so the boundary patterns below are
    // exactly where a missed mask would show up.
    for lane in MUL_LANES {
        for q in [false, true] {
            for (index, a) in patterns(lane, 0x2f1d + u64::from(lane.bits()))
                .iter()
                .enumerate()
            {
                for b in patterns(lane, 0x71c3 + index as u64) {
                    check_bin(VectorBinOp::Mul, lane, q, *a, b);
                }
            }
        }
    }
}

#[test]
fn a_64_bit_lane_multiply_is_rejected() {
    // A64 encodes no .2d MUL, so the IR must not name it: both the verifier and the backend
    // refuse it instead of emulating an operation the architecture cannot express.
    let mut builder = Builder::new("bad-mul", LiveSet::empty(), &[]);
    let lhs = builder.get_state(StateKey::V(0)).unwrap();
    let rhs = builder.get_state(StateKey::V(1)).unwrap();
    let value = builder
        .append_value(
            InstKind::VectorBin {
                op: VectorBinOp::Mul,
                lane: VectorLane::D,
                q: true,
                lhs,
                rhs,
            },
            Type::I128,
        )
        .unwrap();
    builder.set_state(StateKey::V(2), value).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    assert!(
        function.verify().is_err(),
        "a 64-bit lane multiply must fail verification"
    );
    assert!(compile_function(&function, &BackendConfig::new()).is_err());
}

#[test]
fn a_narrow_q_zero_operation_clears_the_upper_half() {
    // The architectural D-register rule: Q = 0 writes 64 bits and zeroes bits 127:64, so a stale
    // high half in the source must not survive.
    for lane in LANES {
        for op in BF_OPS {
            let a = 0xffff_ffff_ffff_ffff_dead_beef_cafe_babeu128;
            let b = 0xffff_ffff_ffff_ffff_0123_4567_89ab_cdefu128;
            check_bin(op, lane, false, a, b);
            let expected = reference_bin(op, lane, false, a, b);
            assert_eq!(
                expected >> 64,
                0,
                "the reference model itself must zero the high half"
            );
        }
    }
}

#[test]
fn every_lane_size_broadcast_matches_the_reference() {
    for lane in LANES {
        for q in [false, true] {
            for scalar in [
                0u128,
                1,
                0xab,
                0xabcd,
                0xdead_beef,
                0x0123_4567_89ab_cdef,
                u128::MAX,
            ] {
                check_dup(lane, q, scalar);
            }
        }
    }
}

#[test]
fn every_compare_predicate_matches_the_reference() {
    for lane in LANES {
        for q in [false, true] {
            for pred in PREDS {
                for a in patterns(lane, 0x9e37 + u64::from(lane.bits())) {
                    check_cmp(pred, lane, q, a);
                }
            }
        }
    }
}

#[test]
fn chained_vector_operations_flow_through_state() {
    // Two vector ALU operations, a broadcast and a compare in one region: they share the XMM
    // scratch registers, and the values travel through the architectural V registers.
    let mut builder = Builder::new("vector-chain", LiveSet::empty(), &[]);
    let v0 = builder.get_state(StateKey::V(0)).unwrap();
    let v1 = builder.get_state(StateKey::V(1)).unwrap();
    let sum = builder
        .vector_bin(VectorBinOp::Add, VectorLane::S, true, v0, v1)
        .unwrap();
    builder.set_state(StateKey::V(2), sum).unwrap();
    let masked = builder
        .vector_bin(VectorBinOp::And, VectorLane::B, true, sum, v1)
        .unwrap();
    builder.set_state(StateKey::V(3), masked).unwrap();
    let source = builder.get_state(StateKey::Reg(1)).unwrap();
    let splat = builder.vector_dup(VectorLane::D, true, source).unwrap();
    builder.set_state(StateKey::V(4), splat).unwrap();
    let cmp = builder
        .vector_cmp_zero(CmpPred::Eq, VectorLane::S, true, splat)
        .unwrap();
    builder.set_state(StateKey::V(5), cmp).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut cpu = rox_state::CpuState::new();
        cpu.v[0] = 0x0000_0001_0000_0002_7fff_ffff_ffff_ffff;
        cpu.v[1] = 0x0000_0001_0000_0002_0000_0001_0000_0001;
        cpu.x[1] = 0x1122_3344_5566_7788;
        let exit = run(&function, alloc, &mut cpu);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        let sum = reference_bin(
            VectorBinOp::Add,
            VectorLane::S,
            true,
            0x0000_0001_0000_0002_7fff_ffff_ffff_ffff,
            0x0000_0001_0000_0002_0000_0001_0000_0001,
        );
        assert_eq!(cpu.v[2], sum, "{}: chained add", alloc.name());
        let masked = reference_bin(
            VectorBinOp::And,
            VectorLane::B,
            true,
            sum,
            0x0000_0001_0000_0002_0000_0001_0000_0001,
        );
        assert_eq!(cpu.v[3], masked, "{}: chained and", alloc.name());
        let splat = reference_dup(VectorLane::D, true, 0x1122_3344_5566_7788);
        assert_eq!(cpu.v[4], splat, "{}: chained dup", alloc.name());
        assert_eq!(
            cpu.v[5],
            reference_cmp(CmpPred::Eq, VectorLane::S, true, splat),
            "{}: chained compare",
            alloc.name()
        );
    }
}

#[test]
fn a_broadcast_of_the_wrong_width_is_rejected() {
    // DUP names its lane, so the source must be exactly one lane wide: an i32 source for a byte
    // broadcast is a malformed function, not a silent truncation.
    let mut builder = Builder::new("bad-dup", LiveSet::empty(), &[]);
    let gpr = builder.get_state(StateKey::Reg(0)).unwrap();
    let value = builder
        .append_value(
            InstKind::VectorDup {
                lane: VectorLane::B,
                q: true,
                value: gpr,
            },
            Type::I128,
        )
        .unwrap();
    builder.set_state(StateKey::V(0), value).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    assert!(function.verify().is_err());
}

#[test]
fn a_vector_binary_result_must_be_i128() {
    let mut builder = Builder::new("bad-bin", LiveSet::empty(), &[]);
    let lhs = builder.get_state(StateKey::V(0)).unwrap();
    let rhs = builder.get_state(StateKey::V(1)).unwrap();
    let value = builder
        .append_value(
            InstKind::VectorBin {
                op: VectorBinOp::Add,
                lane: VectorLane::S,
                q: true,
                lhs,
                rhs,
            },
            Type::I64,
        )
        .unwrap();
    builder.set_state(StateKey::Reg(2), value).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    assert!(function.verify().is_err());
}
// ---------------------------------------------------------------------------
// extended lane-wise arithmetic
// ---------------------------------------------------------------------------

/// The saturating add/subtract forms, which A64 encodes at every lane size.
const SATURATING_OPS: [VectorBinOp; 4] = [
    VectorBinOp::Sqadd,
    VectorBinOp::Uqadd,
    VectorBinOp::Sqsub,
    VectorBinOp::Uqsub,
];

/// The signed/unsigned extremes, the absolute differences and the halving forms, which A64
/// encodes only at 8-, 16- and 32-bit lanes.
const NARROW_LANE_OPS: [VectorBinOp; 13] = [
    VectorBinOp::Smax,
    VectorBinOp::Umax,
    VectorBinOp::Smin,
    VectorBinOp::Umin,
    VectorBinOp::Sabd,
    VectorBinOp::Uabd,
    VectorBinOp::Shadd,
    VectorBinOp::Uhadd,
    VectorBinOp::Shsub,
    VectorBinOp::Uhsub,
    VectorBinOp::Srhadd,
    VectorBinOp::Urhadd,
    VectorBinOp::Mul,
];

#[test]
fn every_saturating_lane_matches_the_reference() {
    // Saturation is where the signed and unsigned bounds differ, so the boundary patterns
    // (all-ones, sign bits and the full range) are the ones that fail if a bound is wrong.
    for lane in LANES {
        for q in [false, true] {
            for op in SATURATING_OPS {
                assert!(op.supports_lane(lane), "{op:?} at {}", lane.name());
                for (index, a) in patterns(lane, 0x51ef + u64::from(lane.bits()))
                    .iter()
                    .enumerate()
                {
                    for b in patterns(lane, 0x7a13 + index as u64) {
                        check_bin(op, lane, q, *a, b);
                    }
                }
            }
        }
    }
}

#[test]
fn every_extreme_difference_and_halving_lane_matches_the_reference() {
    for lane in MUL_LANES {
        for q in [false, true] {
            for op in NARROW_LANE_OPS {
                assert!(op.supports_lane(lane), "{op:?} at {}", lane.name());
                for (index, a) in patterns(lane, 0x2c4b + u64::from(lane.bits()))
                    .iter()
                    .enumerate()
                {
                    for b in patterns(lane, 0x3d95 + index as u64) {
                        check_bin(op, lane, q, *a, b);
                    }
                }
            }
        }
    }
}

#[test]
fn a_64_bit_lane_extreme_or_halving_op_is_rejected() {
    // A64 encodes the extreme, absolute-difference and halving forms only at 8-, 16- and 32-bit
    // lanes, so the verifier and the backend must refuse a 64-bit lane operation.
    for op in [
        VectorBinOp::Smax,
        VectorBinOp::Umin,
        VectorBinOp::Sabd,
        VectorBinOp::Uabd,
        VectorBinOp::Shadd,
        VectorBinOp::Urhadd,
    ] {
        let mut builder = Builder::new("bad-extreme", LiveSet::empty(), &[]);
        let lhs = builder.get_state(StateKey::V(0)).unwrap();
        let rhs = builder.get_state(StateKey::V(1)).unwrap();
        let value = builder
            .append_value(
                InstKind::VectorBin {
                    op,
                    lane: VectorLane::D,
                    q: true,
                    lhs,
                    rhs,
                },
                Type::I128,
            )
            .unwrap();
        builder.set_state(StateKey::V(2), value).unwrap();
        let state = builder.all_home_state_map();
        builder.unreachable(state).unwrap();
        let function = builder.finish();
        assert!(function.verify().is_err(), "{op:?} must not verify");
        assert!(
            compile_function(&function, &BackendConfig::new()).is_err(),
            "{op:?} must not compile"
        );
    }
}
