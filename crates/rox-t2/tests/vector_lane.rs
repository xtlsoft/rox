//! Hand-built IR tests for the lane, alignment, permutation, shift and multiply-add operations.
//!
//! These pin the IR contract and the backend lowering independently of the A64 lifter: every case
//! builds one function, compiles it with both allocation strategies and checks the architectural
//! result. The lifted differential tests in `backend.rs` exercise the same operations through real
//! A64 words, so between the two the IR shape and the encoding are covered separately.

use rox_ir::{
    Builder, CastOp, CmpPred, LiveSet, StateKey, Type, VectorLane, VectorPermuteOp, VectorShiftOp,
};

/// Sign-extend a lane-sized value, for the reference computations in this file.
fn sign_extend(value: u128, bits: u16) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}
use rox_t2::backend::{
    AllocKind, BackendConfig, BackendError, CompiledRunner, Exit, compile_function,
};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

fn run(function: &rox_ir::Function, alloc: AllocKind, state: &mut rox_state::CpuState) -> Exit {
    let compiled = compile_function(function, &BackendConfig::new().with_alloc(alloc))
        .unwrap_or_else(|error| panic!("{}: {error}", alloc.name()));
    let runner = CompiledRunner::new(&compiled).unwrap();
    runner.run(state, &mut [0u8; 16])
}

#[test]
fn lane_extract_returns_the_lane_and_a_cast_sign_extends_it() {
    let mut b = Builder::new("lane-extract", LiveSet::empty(), &[]);
    let vector = b.get_state(StateKey::V(0)).unwrap();
    let high = b.vector_lane_extract(VectorLane::D, 1, vector).unwrap();
    b.set_state(StateKey::Reg(1), high).unwrap();
    let byte = b.vector_lane_extract(VectorLane::B, 7, vector).unwrap();
    let signed = b.cast(CastOp::Sext, byte, Type::I64).unwrap();
    b.set_state(StateKey::Reg(2), signed).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        state.v[0] = 0x8877_6655_4433_2211_80ff_7f01_0203_04f5;
        let exit = run(&function, alloc, &mut state);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(
            state.x[1],
            0x8877_6655_4433_2211,
            "{} high lane",
            alloc.name()
        );
        assert_eq!(
            state.x[2],
            0xffff_ffff_ffff_ff80,
            "{} sign-extended byte",
            alloc.name()
        );
    }
}

#[test]
fn lane_insert_preserves_other_lanes_and_q_zeroes_the_high_half() {
    let mut b = Builder::new("lane-insert", LiveSet::empty(), &[]);
    let vector = b.get_state(StateKey::V(0)).unwrap();
    let byte = b.constant_int(Type::I8, 0xab).unwrap();
    let wide = b
        .vector_lane_insert(VectorLane::B, 5, true, vector, byte)
        .unwrap();
    b.set_state(StateKey::V(1), wide).unwrap();
    let narrow = b
        .vector_lane_insert(VectorLane::B, 5, false, vector, byte)
        .unwrap();
    b.set_state(StateKey::V(2), narrow).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        let original = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128;
        state.v[0] = original;
        let exit = run(&function, alloc, &mut state);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        let mut expected = original;
        expected &= !(0xffu128 << (5 * 8));
        expected |= 0xabu128 << (5 * 8);
        assert_eq!(state.v[1], expected, "{} Q = 1", alloc.name());
        assert_eq!(
            state.v[2],
            expected & u64::MAX as u128,
            "{} Q = 0",
            alloc.name()
        );
    }
}

#[test]
fn ext_takes_the_low_bytes_of_rhs_above_lhs() {
    let mut b = Builder::new("ext", LiveSet::empty(), &[]);
    let lhs = b.get_state(StateKey::V(0)).unwrap();
    let rhs = b.get_state(StateKey::V(1)).unwrap();
    let wide = b.vector_ext(true, 7, lhs, rhs).unwrap();
    b.set_state(StateKey::V(2), wide).unwrap();
    let narrow = b.vector_ext(false, 7, lhs, rhs).unwrap();
    b.set_state(StateKey::V(3), narrow).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        let lhs = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128;
        let rhs = 0xffeeddccbbaa99887766554433221100u128;
        state.v[0] = lhs;
        state.v[1] = rhs;
        let exit = run(&function, alloc, &mut state);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        let wide = (lhs >> 56) | (rhs << 72);
        assert_eq!(state.v[2], wide, "{} 128-bit EXT", alloc.name());
        let combined = (lhs & u64::MAX as u128) | ((rhs & u64::MAX as u128) << 64);
        let narrow = (combined >> 56) & u64::MAX as u128;
        assert_eq!(state.v[3], narrow, "{} 64-bit EXT", alloc.name());
    }
}

#[test]
fn permute_zip1_and_shift_sshr_match_the_architecture() {
    // ZIP1 Vd.16B, Vn.16B, Vm.16B interleaves the low halves: n0, m0, n1, m1, ...
    let mut b = Builder::new("permute", LiveSet::empty(), &[]);
    let lhs = b.get_state(StateKey::V(0)).unwrap();
    let rhs = b.get_state(StateKey::V(1)).unwrap();
    let zipped = b
        .vector_permute(VectorPermuteOp::Zip1, VectorLane::B, true, lhs, rhs)
        .unwrap();
    b.set_state(StateKey::V(2), zipped).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        state.v[0] = u128::from_le_bytes([
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ]);
        state.v[1] = u128::from_le_bytes([
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f,
        ]);
        let exit = run(&function, alloc, &mut state);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        let expected = u128::from_le_bytes([
            0x00, 0x80, 0x01, 0x81, 0x02, 0x82, 0x03, 0x83, 0x04, 0x84, 0x05, 0x85, 0x06, 0x86,
            0x07, 0x87,
        ]);
        assert_eq!(state.v[2], expected, "{} zip1", alloc.name());
    }

    // SSHR Vd.4S, Vn.4S, #4 shifts every signed 32-bit lane arithmetically.
    let mut b = Builder::new("sshr", LiveSet::empty(), &[]);
    let value = b.get_state(StateKey::V(0)).unwrap();
    let shifted = b
        .vector_shift_imm(VectorShiftOp::Sshr, VectorLane::S, true, value, None, 4)
        .unwrap();
    b.set_state(StateKey::V(2), shifted).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        let lanes = [0x8000_0000u32, 0x0000_0010, 0xffff_fff0, 0x7fff_ffff];
        let mut value = 0u128;
        for (index, lane) in lanes.iter().enumerate() {
            value |= u128::from(*lane) << (index * 32);
        }
        state.v[0] = value;
        let exit = run(&function, alloc, &mut state);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        let expected_lanes = [0xf800_0000u32, 0x0000_0001, 0xffff_ffff, 0x07ff_ffff];
        let mut expected = 0u128;
        for (index, lane) in expected_lanes.iter().enumerate() {
            expected |= u128::from(*lane) << (index * 32);
        }
        assert_eq!(state.v[2], expected, "{} sshr", alloc.name());
    }
}

#[test]
fn multiply_add_supports_the_exact_lane_widths_only() {
    fn build(lane: VectorLane) -> rox_ir::Function {
        let mut b = Builder::new("mla", LiveSet::empty(), &[]);
        let addend = b.get_state(StateKey::V(0)).unwrap();
        let lhs = b.get_state(StateKey::V(1)).unwrap();
        let rhs = b.get_state(StateKey::V(2)).unwrap();
        let result = b
            .vector_mul_add(lane, true, false, addend, lhs, rhs)
            .unwrap();
        b.set_state(StateKey::V(3), result).unwrap();
        let state = b.state_map(Vec::new());
        b.unreachable(state).unwrap();
        b.finish()
    }

    for alloc in ALLOCS {
        let function = build(VectorLane::S);
        function.verify().unwrap();
        let mut state = rox_state::CpuState::new();
        state.v[0] = 0x0000_0003_0000_0002_0000_0001_0000_0000;
        state.v[1] = 0x0000_0004_0000_0003_0000_0002_0000_0001;
        state.v[2] = 0x0000_0005_0000_0004_0000_0003_0000_0002;
        let exit = run(&function, alloc, &mut state);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        let expected = [2u32, 7, 14, 23];
        let mut wide = 0u128;
        for (index, lane) in expected.iter().enumerate() {
            wide |= u128::from(*lane) << (index * 32);
        }
        assert_eq!(state.v[3], wide, "{} mla .4s", alloc.name());
    }

    // 64-bit lanes have no exact lane-wise host multiply, so the backend refuses them.
    let function = build(VectorLane::D);
    function.verify().unwrap();
    assert!(matches!(
        compile_function(&function, &BackendConfig::new()),
        Err(BackendError::Unsupported(_))
    ));
}

#[test]
fn malformed_lane_operations_are_rejected_by_the_verifier() {
    // Index 16 does not exist in a .16b container.
    let mut b = Builder::new("bad-extract", LiveSet::empty(), &[]);
    let vector = b.get_state(StateKey::V(0)).unwrap();
    let extracted = b.vector_lane_extract(VectorLane::B, 16, vector).unwrap();
    b.set_state(StateKey::Reg(1), extracted).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    assert!(function.verify().is_err());

    // SRI must name its destination container.
    let mut b = Builder::new("bad-sri", LiveSet::empty(), &[]);
    let value = b.get_state(StateKey::V(0)).unwrap();
    let shifted = b
        .vector_shift_imm(VectorShiftOp::Sri, VectorLane::S, true, value, None, 4)
        .unwrap();
    b.set_state(StateKey::V(1), shifted).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    assert!(function.verify().is_err());

    // A lane insert value must have exactly the lane's type.
    let mut b = Builder::new("bad-insert", LiveSet::empty(), &[]);
    let vector = b.get_state(StateKey::V(0)).unwrap();
    let wrong = b.constant_int(Type::I32, 1).unwrap();
    let inserted = b
        .vector_lane_insert(VectorLane::B, 0, true, vector, wrong)
        .unwrap();
    b.set_state(StateKey::V(1), inserted).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    assert!(function.verify().is_err());
}

#[test]
fn byte_lane_multiply_accumulate_is_exact() {
    let mut b = Builder::new("vmla-byte", LiveSet::empty(), &[]);
    let addend = b.get_state(StateKey::V(0)).unwrap();
    let lhs = b.get_state(StateKey::V(1)).unwrap();
    let rhs = b.get_state(StateKey::V(2)).unwrap();
    for (index, sub) in [(1u8, false), (2, true), (3, false)] {
        let value = b
            .vector_mul_add(VectorLane::B, true, sub, addend, lhs, rhs)
            .unwrap();
        b.set_state(StateKey::V(index), value).unwrap();
    }
    let value = b
        .vector_mul_add(VectorLane::B, false, false, addend, lhs, rhs)
        .unwrap();
    b.set_state(StateKey::V(4), value).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    let a = 0x817f_3c00_ff10_8021_55aa_00ff_7e81_0102u128;
    let x = 0x0f_f0_11_ee_22_dd_33_cc_44_bb_55_aa_66_99_77_88u128;
    let y = 0x80_81_7f_10_02_40_fe_01_aa_bb_cc_dd_ee_ff_00_55u128;
    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        state.v[0] = a;
        state.v[1] = x;
        state.v[2] = y;
        let exit = run(&function, alloc, &mut state);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        for (index, sub) in [(1usize, false), (2, true), (3, false)] {
            let mut expected = 0u128;
            for lane in 0..16 {
                let shift = lane * 8;
                let av = (a >> shift) & 0xff;
                let xv = (x >> shift) & 0xff;
                let yv = (y >> shift) & 0xff;
                let product = xv.wrapping_mul(yv) & 0xff;
                let value = if sub {
                    av.wrapping_sub(product)
                } else {
                    av.wrapping_add(product)
                } & 0xff;
                expected |= value << shift;
            }
            assert_eq!(state.v[index], expected, "{} lane {index}", alloc.name());
        }
        assert_eq!(
            state.v[4],
            {
                let mut out = 0u128;
                for lane in 0..8 {
                    let shift = lane * 8;
                    let av = (a >> shift) & 0xff;
                    let xv = (x >> shift) & 0xff;
                    let yv = (y >> shift) & 0xff;
                    let value = av.wrapping_add(xv.wrapping_mul(yv) & 0xff) & 0xff;
                    out |= value << shift;
                }
                out
            },
            "{} Q = 0",
            alloc.name()
        );
    }
}

#[test]
fn register_compare_covers_every_predicate_and_q() {
    let preds = [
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
    let lanes = [VectorLane::B, VectorLane::H, VectorLane::S, VectorLane::D];
    for lane in lanes {
        for q in [true, false] {
            let mut b = Builder::new("vcmp", LiveSet::empty(), &[]);
            let lhs = b.get_state(StateKey::V(0)).unwrap();
            let rhs = b.get_state(StateKey::V(1)).unwrap();
            for (index, pred) in preds.iter().enumerate() {
                let value = b.vector_cmp(*pred, lane, q, lhs, rhs).unwrap();
                b.set_state(StateKey::V(2 + index as u8), value).unwrap();
            }
            let state = b.state_map(Vec::new());
            b.unreachable(state).unwrap();
            let function = b.finish();
            function.verify().unwrap();

            let a = 0x817f_3c00_ff10_8021_55aa_00ff_7e81_0102u128;
            let c = 0x0f_f0_11_ee_22_dd_33_cc_44_bb_55_aa_66_99_77_88u128
                ^ 0x7000_0000_0000_0000_0000_0000_0000_0001u128;
            for alloc in ALLOCS {
                let mut state = rox_state::CpuState::new();
                state.v[0] = a;
                state.v[1] = c;
                let exit = run(&function, alloc, &mut state);
                assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
                let bits = u32::from(lane.bits());
                let element = if bits == 128 {
                    u128::MAX
                } else {
                    (1u128 << bits) - 1
                };
                let signed = |value: u128| -> i128 {
                    let shift = 128 - bits;
                    ((value << shift) as i128) >> shift
                };
                let count: u32 = if q {
                    u32::from(lane.lanes())
                } else {
                    u32::from(lane.lanes()) / 2
                };
                for (index, pred) in preds.iter().enumerate() {
                    let mut expected = 0u128;
                    for lane_index in 0..count {
                        let shift = lane_index * bits;
                        let x = (a >> shift) & element;
                        let y = (c >> shift) & element;
                        let set = match pred {
                            CmpPred::Eq => x == y,
                            CmpPred::Ne => x != y,
                            CmpPred::Slt => signed(x) < signed(y),
                            CmpPred::Sle => signed(x) <= signed(y),
                            CmpPred::Sgt => signed(x) > signed(y),
                            CmpPred::Sge => signed(x) >= signed(y),
                            CmpPred::Ult => x < y,
                            CmpPred::Ule => x <= y,
                            CmpPred::Ugt => x > y,
                            CmpPred::Uge => x >= y,
                        };
                        if set {
                            expected |= element << shift;
                        }
                    }
                    assert_eq!(
                        state.v[2 + index],
                        expected,
                        "{} {lane:?} q={q} {pred:?}",
                        alloc.name()
                    );
                }
            }
        }
    }
}

#[test]
fn widening_multiply_covers_low_and_high_halves() {
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S] {
        for high in [false, true] {
            for signed in [false, true] {
                let mut b = Builder::new("vmull", LiveSet::empty(), &[]);
                let lhs = b.get_state(StateKey::V(0)).unwrap();
                let rhs = b.get_state(StateKey::V(1)).unwrap();
                let value = b.vector_mul_long(lane, high, signed, lhs, rhs).unwrap();
                b.set_state(StateKey::V(2), value).unwrap();
                let state = b.state_map(Vec::new());
                b.unreachable(state).unwrap();
                let function = b.finish();
                function.verify().unwrap();

                let a = 0x81ff_7f3c_00ff_1080_2155_aa00_ff7e_81f0u128;
                let c = 0x0f01_f011_ee22_dd33_cc44_bb55_aa66_9988u128;
                for alloc in ALLOCS {
                    let mut state = rox_state::CpuState::new();
                    state.v[0] = a;
                    state.v[1] = c;
                    let exit = run(&function, alloc, &mut state);
                    assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
                    let source_bits = u32::from(lane.bits());
                    let result_bits = source_bits * 2;
                    let source_mask = (1u128 << source_bits) - 1;
                    let result_mask = (1u128 << result_bits) - 1;
                    let bias = if high { 64 } else { 0 };
                    let mut expected = 0u128;
                    for index in 0..(64 / source_bits) {
                        let shift = index * source_bits + bias;
                        let x = (a >> shift) & source_mask;
                        let y = (c >> shift) & source_mask;
                        let product = if signed {
                            (sign_extend(x, lane.bits()) * sign_extend(y, lane.bits())) as u128
                        } else {
                            x * y
                        };
                        expected |= (product & result_mask) << (index * result_bits);
                    }
                    assert_eq!(
                        state.v[2],
                        expected,
                        "{} {lane:?} high={high} signed={signed}",
                        alloc.name()
                    );
                }
            }
        }
    }
}
