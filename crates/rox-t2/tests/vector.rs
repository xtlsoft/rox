//! Hand-built IR tests for the 128-bit vector-state backend slice.
//!
//! These exercise the contract explicitly: V registers are `i128` state keys; an `i128` value
//! can cross a block edge, be loaded from/stored to guest memory as 16 little-endian bytes, be
//! produced and consumed by the widening/narrowing casts the SIMD lifter uses, and be materialised
//! by an exit state map. Every case runs through both allocation strategies, because an I128 value
//! must be stack-resident no matter what the linear-scan allocator decides.

use rox_ir::{Builder, CastOp, CmpPred, Function, LiveSet, MemAttrs, StateEntry, StateKey, Type};
use rox_t2::backend::{
    AllocKind, BackendConfig, BackendError, CompiledRunner, Exit, compile_function,
};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

fn compile(function: &Function, alloc: AllocKind) -> rox_t2::backend::CompiledFunction {
    let config = BackendConfig::new().with_alloc(alloc);
    compile_function(function, &config).unwrap_or_else(|error| {
        panic!(
            "{} did not compile with {}: {error}",
            function.name(),
            alloc.name()
        )
    })
}

fn run(
    function: &Function,
    alloc: AllocKind,
    state: &mut rox_state::CpuState,
    mem: &mut [u8],
) -> Exit {
    let compiled = compile(function, alloc);
    let runner = CompiledRunner::new(&compiled).unwrap();
    runner.run(state, mem)
}

#[test]
fn i128_block_parameters_cross_an_edge() {
    let mut b = Builder::new("wide-param", LiveSet::empty(), &[]);
    let next = b.create_block(&[Type::I128]);
    let value = b.get_state(StateKey::V(0)).unwrap();
    assert_eq!(b.function().value_type(value), Some(Type::I128));
    let state = b.state_map(Vec::new());
    b.br(next, vec![value], state).unwrap();
    b.switch_to(next).unwrap();
    let param = b.function().block_params(next).unwrap()[0];
    b.set_state(StateKey::V(1), param).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        let value = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        state.v[0] = value;
        let exit = run(&function, alloc, &mut state, &mut [0u8; 8]);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(state.v[1], value, "{} wide parameter", alloc.name());
        assert_eq!(state.v[0], value, "{} source register", alloc.name());
    }
}

#[test]
fn a_swap_through_i128_parameters_uses_the_edge_copy() {
    // bb0(v0, v1) -> bb1(v1, v0): the two 16-byte values swap, which exercises a cycle in the
    // parallel copy where every value is a slot pair.
    let mut b = Builder::new("wide-swap", LiveSet::empty(), &[]);
    let next = b.create_block(&[Type::I128, Type::I128]);
    let first = b.get_state(StateKey::V(0)).unwrap();
    let second = b.get_state(StateKey::V(1)).unwrap();
    let state = b.state_map(Vec::new());
    b.br(next, vec![second, first], state).unwrap();
    b.switch_to(next).unwrap();
    let params = b.function().block_params(next).unwrap().to_vec();
    b.set_state(StateKey::V(0), params[0]).unwrap();
    b.set_state(StateKey::V(1), params[1]).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        state.v[0] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        state.v[1] = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000;
        let exit = run(&function, alloc, &mut state, &mut [0u8; 8]);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(state.v[0], 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000);
        assert_eq!(state.v[1], 0x1111_2222_3333_4444_5555_6666_7777_8888);
    }
}

#[test]
fn a_16_byte_load_and_store_are_little_endian() {
    let mut b = Builder::new("wide-memory", LiveSet::empty(), &[]);
    let source = b.constant_int(Type::I64, 0x10).unwrap();
    let target = b.constant_int(Type::I64, 0x30).unwrap();
    let store_recovery = b.recovery_map(0x1000);
    let load_recovery = b.recovery_map(0x1004);
    let value = b.get_state(StateKey::V(0)).unwrap();
    b.store(source, value, MemAttrs::new(16, store_recovery))
        .unwrap();
    let loaded = b
        .load(Type::I128, target, MemAttrs::new(16, load_recovery))
        .unwrap();
    b.set_state(StateKey::V(1), loaded).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        let value = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128;
        state.v[0] = value;
        let mut mem = [0u8; 0x100];
        let guest = 0xdead_beef_cafe_babe_0123_4567_89ab_cdefu128;
        mem[0x30..0x40].copy_from_slice(&guest.to_le_bytes());
        let exit = run(&function, alloc, &mut state, &mut mem);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(
            &mem[0x10..0x20],
            &value.to_le_bytes(),
            "{}: the store must write the low word first",
            alloc.name()
        );
        assert_eq!(state.v[1], guest, "{}: loaded bytes", alloc.name());
        assert_eq!(state.v[0], value, "{}: source register", alloc.name());
    }
}

#[test]
fn the_low_word_casts_both_ways() {
    // Trunc i128 -> i64 is the low word; Zext i64 -> i128 zeroes the high word. Together they are
    // the pair of operations the D/S/H/B SIMD load/store lowering uses.
    let mut b = Builder::new("wide-cast", LiveSet::empty(), &[]);
    let value = b.get_state(StateKey::V(0)).unwrap();
    let low = b.cast(CastOp::Trunc, value, Type::I64).unwrap();
    b.set_state(StateKey::Reg(1), low).unwrap();
    let gpr = b.get_state(StateKey::Reg(2)).unwrap();
    let wide = b.cast(CastOp::Zext, gpr, Type::I128).unwrap();
    b.set_state(StateKey::V(2), wide).unwrap();
    let signed = b.cast(CastOp::Sext, gpr, Type::I128).unwrap();
    b.set_state(StateKey::V(3), signed).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        state.v[0] = 0xaaaa_bbbb_cccc_dddd_1111_2222_3333_4444;
        state.x[2] = 0xfedc_ba98_7654_3210;
        let exit = run(&function, alloc, &mut state, &mut [0u8; 8]);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(
            state.x[1],
            0x1111_2222_3333_4444,
            "{} low word",
            alloc.name()
        );
        assert_eq!(
            state.v[2],
            u128::from(0xfedc_ba98_7654_3210u64),
            "{} Zext",
            alloc.name()
        );
        assert_eq!(
            state.v[3],
            0xffff_ffff_ffff_ffff_fedc_ba98_7654_3210u128,
            "{} Sext",
            alloc.name()
        );
    }
}

#[test]
fn an_exit_state_map_materialises_a_v_value() {
    let live = LiveSet::empty().with(StateKey::V(2));
    let mut b = Builder::new("wide-state-map", live, &[]);
    let value = b.get_state(StateKey::V(0)).unwrap();
    let map = b.state_map(vec![StateEntry::value(StateKey::V(2), value)]);
    b.unreachable(map).unwrap();
    let function = b.finish();
    function.verify().unwrap();

    for alloc in ALLOCS {
        let mut state = rox_state::CpuState::new();
        let value = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128;
        state.v[0] = value;
        state.v[2] = 0;
        let exit = run(&function, alloc, &mut state, &mut [0u8; 8]);
        assert_eq!(exit.reason, rox_t2::backend::ExitReason::Dispatch);
        assert_eq!(state.v[2], value, "{} exit map", alloc.name());
        assert_eq!(state.v[0], value, "{} source register", alloc.name());
    }
}

#[test]
fn i128_compares_and_selects_are_rejected() {
    // A compare of two I128 values is valid IR but unsupported by this backend slice.
    let mut b = Builder::new("wide-cmp", LiveSet::empty(), &[]);
    let lhs = b.get_state(StateKey::V(0)).unwrap();
    let rhs = b.get_state(StateKey::V(1)).unwrap();
    let cmp = b.compare(CmpPred::Eq, lhs, rhs).unwrap();
    let state = b.state_map(Vec::new());
    let zero = b.create_block(&[]);
    b.cond_br(cmp, zero, Vec::new(), zero, Vec::new(), state)
        .unwrap();
    b.switch_to(zero).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    assert!(matches!(
        compile_function(&function, &BackendConfig::new()),
        Err(BackendError::Unsupported(_))
    ));
}
