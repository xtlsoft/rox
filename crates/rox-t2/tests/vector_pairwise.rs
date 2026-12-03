//! Hand-built IR tests for the pairwise (horizontal) vector reduction.
//!
//! These pin the IR contract and the backend lowering independently of the A64 lifter: one
//! function per (operation, lane, Q) builds a single `VectorPairwise`, compiles it with both
//! allocation strategies and compares the architectural V register with a reference that pairs
//! adjacent lanes exactly. The lifted differential tests in `backend.rs` exercise the same
//! operations through real A64 words.

use rox_ir::{Builder, LiveSet, StateKey, VectorLane, VectorPairwiseOp};
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, Exit, compile_function};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

fn run(function: &rox_ir::Function, alloc: AllocKind, state: &mut rox_state::CpuState) -> Exit {
    let compiled = compile_function(function, &BackendConfig::new().with_alloc(alloc))
        .unwrap_or_else(|error| panic!("{}: {error}", alloc.name()));
    let runner = CompiledRunner::new(&compiled).unwrap();
    runner.run(state, &mut [0u8; 16])
}

fn sign_extend(value: u128, bits: u16) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

fn lane_mask(lane: VectorLane) -> u128 {
    let bits = u32::from(lane.bits());
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Reference semantics for `VectorPairwise`: the low half reduces adjacent pairs of `lhs`, the
/// high half adjacent pairs of `rhs`, and `q = false` keeps the low 64 bits.
fn pairwise_reference(op: VectorPairwiseOp, lane: VectorLane, q: bool, a: u128, b: u128) -> u128 {
    let bits = u32::from(lane.bits());
    let element = lane_mask(lane);
    let lanes: u32 = if q { 128 / bits } else { 64 / bits };
    let half = lanes / 2;
    let mut out = 0u128;
    for index in 0..lanes {
        let source = if index < half { a } else { b };
        let shift = (index % half) * 2 * bits;
        let x = (source >> shift) & element;
        let y = (source >> (shift + bits)) & element;
        let value = match op {
            VectorPairwiseOp::Add => x.wrapping_add(y) & element,
            VectorPairwiseOp::Umax => x.max(y),
            VectorPairwiseOp::Umin => x.min(y),
            VectorPairwiseOp::Smax => {
                if sign_extend(x, lane.bits()) >= sign_extend(y, lane.bits()) {
                    x
                } else {
                    y
                }
            }
            VectorPairwiseOp::Smin => {
                if sign_extend(x, lane.bits()) <= sign_extend(y, lane.bits()) {
                    x
                } else {
                    y
                }
            }
        };
        out |= (value & element) << (index * bits);
    }
    if q { out } else { out & u64::MAX as u128 }
}

/// Boundary containers per lane width: unsigned max, signed min, signed max with a low bit,
/// alternating sign bits and a mixed pattern. Every maximum/minimum order and the equality case
/// appear; `Add` wraps on the same values.
fn boundary_containers(lane: VectorLane) -> [u128; 5] {
    let bits = u32::from(lane.bits());
    let element = lane_mask(lane);
    let sign = 1u128 << (bits - 1);
    let mut alternating = 0u128;
    let mut mixed = 0u128;
    for index in 0..u32::from(lane.lanes()) {
        let shift = index * bits;
        alternating |= (if index % 2 == 0 {
            sign
        } else {
            element & !sign
        }) << shift;
        let value = (index as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        mixed |= (value & element) << shift;
    }
    [0, element, sign, sign | 1, alternating ^ mixed]
}

#[test]
fn pairwise_matches_the_reference_pairing_at_every_lane_and_q() {
    for op in [
        VectorPairwiseOp::Add,
        VectorPairwiseOp::Smax,
        VectorPairwiseOp::Umax,
        VectorPairwiseOp::Smin,
        VectorPairwiseOp::Umin,
    ] {
        for lane in [VectorLane::B, VectorLane::H, VectorLane::S, VectorLane::D] {
            if lane == VectorLane::D && op != VectorPairwiseOp::Add {
                continue;
            }
            for q in [false, true] {
                if lane == VectorLane::D && !q {
                    continue;
                }
                let mut b = Builder::new("vpair", LiveSet::empty(), &[]);
                let lhs = b.get_state(StateKey::V(0)).unwrap();
                let rhs = b.get_state(StateKey::V(1)).unwrap();
                let value = b.vector_pairwise(op, lane, q, lhs, rhs).unwrap();
                b.set_state(StateKey::V(2), value).unwrap();
                let state = b.state_map(Vec::new());
                b.unreachable(state).unwrap();
                let function = b.finish();
                function.verify().unwrap();

                let containers = boundary_containers(lane);
                for a in containers {
                    for c in containers {
                        for alloc in ALLOCS {
                            let mut state = rox_state::CpuState::new();
                            state.v[0] = a;
                            state.v[1] = c;
                            let exit = run(&function, alloc, &mut state);
                            assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
                            assert_eq!(
                                state.v[2],
                                pairwise_reference(op, lane, q, a, c),
                                "{} {op:?} {lane:?} q={q} lhs={a:#x} rhs={c:#x}",
                                alloc.name()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_64_bit_pairwise_maximum_is_rejected_by_the_verifier() {
    // A64 has no .2d SMAXP/UMAXP/SMINP/UMINP and AVX2 has no 64-bit lane minimum/maximum, so the
    // IR refuses the shape instead of lowering it approximately or picking one lane.
    let mut b = Builder::new("vpair-d-extreme", LiveSet::empty(), &[]);
    let lhs = b.get_state(StateKey::V(0)).unwrap();
    let rhs = b.get_state(StateKey::V(1)).unwrap();
    let value = b
        .vector_pairwise(VectorPairwiseOp::Umax, VectorLane::D, true, lhs, rhs)
        .unwrap();
    b.set_state(StateKey::V(2), value).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    assert!(
        function.verify().is_err(),
        "the verifier must reject .2d UMAXP"
    );
}
