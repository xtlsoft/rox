//! API, rejection and ABI tests for the T2 stack-slot backend.
//!
//! These cover the contract that matters most for the next team: valid-but-unsupported IR is
//! rejected (never miscompiled), malformed IR is rejected by the verifier, exit bindings are
//! validated, empty functions work, and generated code preserves the SysV callee-saved registers
//! and the stack pointer.

use rox_ir::{
    BinOp, BlockId, Builder, CallTarget, CastOp, Function, LiveSet, MemAttrs, MemoryOrder,
    RotateOp, StateKey, StateMap, StateMapId, Terminator, Type,
};
use rox_t2::backend::{
    AllocKind, BackendConfig, BackendError, CompiledFunction, CompiledRunner, ExitReason,
    compile_function,
};

fn empty_function(name: &str) -> Function {
    let mut b = Builder::new(name, LiveSet::empty(), &[]);
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    b.finish()
}

fn finish(b: Builder) -> Function {
    let function = b.finish();
    function.verify().unwrap();
    function
}

#[test]
fn empty_function_compiles_runs_and_returns_dispatch() {
    let function = empty_function("empty");
    let compiled = compile_function(&function, &BackendConfig::default()).unwrap();
    assert!(!compiled.code.is_empty());
    assert_eq!(compiled.entry_offset, 0);
    assert_eq!(compiled.exits.len(), 1);
    let runner = CompiledRunner::new(&compiled).unwrap();
    assert_eq!(runner.exit_count(), 1);
    let mut state = rox_state::CpuState::new();
    state.pc = 0x1234;
    let mut mem = [0u8; 8];
    let exit = runner.run(&mut state, &mut mem);
    assert_eq!(exit.reason, ExitReason::Dispatch);
    assert_eq!(exit.site, 0);
    assert_eq!(state.pc, 0x1234, "an unbound exit must not change the pc");
}

#[test]
fn ret_without_values_is_an_exit_with_the_bound_pc() {
    let mut b = Builder::new("ret", LiveSet::empty(), &[]);
    let state = b.state_map(Vec::new());
    b.ret(Vec::new(), state).unwrap();
    let function = finish(b);
    let config =
        BackendConfig::new().with_exit(BlockId::from_raw(0), ExitReason::Syscall, Some(0xfeed));
    let compiled = compile_function(&function, &config).unwrap();
    assert_eq!(compiled.exits[0].pc, Some(0xfeed));
    assert_eq!(compiled.exits[0].reason, ExitReason::Syscall);
    let runner = CompiledRunner::new(&compiled).unwrap();
    let mut state = rox_state::CpuState::new();
    let exit = runner.run(&mut state, &mut [0u8; 8]);
    assert_eq!(exit.reason, ExitReason::Syscall);
    assert_eq!(state.pc, 0xfeed);
}

#[test]
fn missing_terminator_is_rejected_by_the_verifier() {
    let function = Function::new("no-term", LiveSet::empty(), Vec::new());
    match compile_function(&function, &BackendConfig::default()) {
        Err(BackendError::InvalidIr(errors)) => {
            assert!(!errors.errors().is_empty());
        }
        other => panic!("expected InvalidIr, got {other:?}"),
    }
}

#[test]
fn missing_state_map_is_rejected_by_the_verifier() {
    let mut function = Function::new("bad-map", LiveSet::empty(), Vec::new());
    function
        .set_terminator(
            function.entry(),
            Terminator::Unreachable {
                state: StateMapId::from_raw(99),
            },
        )
        .unwrap();
    assert!(matches!(
        compile_function(&function, &BackendConfig::default()),
        Err(BackendError::InvalidIr(_))
    ));
}

#[test]
fn branch_arity_mismatch_is_rejected_by_the_verifier() {
    let mut function = Function::new("bad-arity", LiveSet::empty(), Vec::new());
    let state = function.add_state_map(StateMap::new());
    let target = function.add_block(&[Type::I64]);
    function
        .set_terminator(
            function.entry(),
            Terminator::Br {
                target,
                args: Vec::new(),
                state,
            },
        )
        .unwrap();
    assert!(matches!(
        compile_function(&function, &BackendConfig::default()),
        Err(BackendError::InvalidIr(_))
    ));
}

/// The IR the lifter emits for a constant `MRS`, built by hand: one `i64` constant committed to a
/// GPR home. Every value in the table must survive the backend unchanged under both allocators.
#[test]
fn a_hand_built_constant_mrs_sequence_commits_every_value() {
    for (name, value) in [
        ("midr", 0x410f_d0c0u64),
        ("ctr", 0x8444_c004),
        ("dczid", 0x4),
        ("cntfrq", 1_000_000_000),
        ("pfr0", 0x22),
        ("isar0", 0x1_1120),
        ("mmfr0", 0x1124),
    ] {
        for kind in [AllocKind::StackSlots, AllocKind::LinearScan] {
            let mut b = Builder::new(name, LiveSet::empty(), &[]);
            let constant = b.constant_int(Type::I64, u128::from(value)).unwrap();
            b.set_state(StateKey::Reg(0), constant).unwrap();
            let state = b.state_map(Vec::new());
            b.unreachable(state).unwrap();
            let function = finish(b);
            let config = BackendConfig::default().with_alloc(kind);
            let compiled = compile_function(&function, &config)
                .unwrap_or_else(|error| panic!("{name} in {}: {error}", kind.name()));
            let runner = CompiledRunner::new(&compiled).unwrap();
            let mut cpu = rox_state::CpuState::new();
            let exit = runner.run(&mut cpu, &mut [0u8; 8]);
            assert_eq!(exit.reason, ExitReason::Dispatch);
            assert_eq!(cpu.x[0], value, "{name} in {}", kind.name());
        }
    }
}

/// The IR shape the `DC ZVA` lowering relies on, built by hand: a zero `i128` constant stored as
/// 16 bytes at an address derived from a guest register, four times, unaligned. This is the widest
/// access the IR and the x86 backend share, and it must work for both allocators independently of
/// the lifter.
#[test]
fn a_hand_built_16_byte_zero_store_clears_exactly_its_chunk() {
    for kind in [AllocKind::StackSlots, AllocKind::LinearScan] {
        let mut b = Builder::new("zero-block", LiveSet::empty(), &[]);
        let base = b.get_state(StateKey::Reg(0)).unwrap();
        let zero = b.constant_int(Type::I128, 0).unwrap();
        for index in 0..4u64 {
            let address = if index == 0 {
                base
            } else {
                let offset = b.constant_int(Type::I64, u128::from(index * 16)).unwrap();
                b.binary(BinOp::Add, base, offset).unwrap()
            };
            let attrs = MemAttrs::new(16, b.recovery_map(0x1000));
            b.store(address, zero, attrs).unwrap();
        }
        let state = b.state_map(Vec::new());
        b.unreachable(state).unwrap();
        let function = finish(b);
        let config = BackendConfig::default().with_alloc(kind);
        let compiled = compile_function(&function, &config)
            .unwrap_or_else(|error| panic!("{}: {error}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut mem = [0x5au8; 96];
        let mut cpu = rox_state::CpuState::new();
        // Unaligned on purpose: the block starts at byte 7 of the buffer.
        cpu.x[0] = 7;
        let exit = runner.run(&mut cpu, &mut mem);
        assert_eq!(exit.reason, ExitReason::Dispatch);
        assert_eq!(&mem[7..71], &[0u8; 64], "{}", kind.name());
        assert_eq!(mem[6], 0x5a, "{} wrote before the block", kind.name());
        assert_eq!(mem[71], 0x5a, "{} wrote after the block", kind.name());
    }
}

#[test]
fn division_compiles_and_follows_the_ir_semantics() {
    for (op, lhs, rhs, expected) in [
        (BinOp::SDiv, (-7i64) as u64, 3, (-2i64) as u64),
        (BinOp::UDiv, 7, 3, 2),
        (BinOp::SRem, (-7i64) as u64, 3, (-1i64) as u64),
        (BinOp::URem, 7, 3, 1),
        (BinOp::SDiv, i64::MIN as u64, -1i64 as u64, i64::MIN as u64),
        (BinOp::SDiv, 5, 0, 0),
        (BinOp::URem, 5, 0, 0),
    ] {
        let mut b = Builder::new("div", LiveSet::empty(), &[]);
        let x0 = b.get_state(StateKey::Reg(0)).unwrap();
        let x1 = b.get_state(StateKey::Reg(1)).unwrap();
        let result = b.binary(op, x0, x1).unwrap();
        b.set_state(StateKey::Reg(2), result).unwrap();
        let state = b.state_map(Vec::new());
        b.unreachable(state).unwrap();
        let function = finish(b);
        let compiled = compile_function(&function, &BackendConfig::default())
            .unwrap_or_else(|error| panic!("{} did not compile: {error}", op.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = rox_state::CpuState::new();
        state.x[0] = lhs;
        state.x[1] = rhs;
        let exit = runner.run(&mut state, &mut [0u8; 8]);
        assert_eq!(exit.reason, ExitReason::Dispatch);
        assert_eq!(state.x[2], expected, "{} {lhs:#x} {rhs:#x}", op.name());
    }
}

#[test]
fn calls_are_rejected_as_unsupported() {
    let mut b = Builder::new("call", LiveSet::empty(), &[]);
    let next = b.create_block(&[]);
    let state = b.state_map(Vec::new());
    b.call(
        CallTarget::Direct { pc: 0x1000 },
        Vec::new(),
        next,
        Vec::new(),
        state,
    )
    .unwrap();
    let state = b.state_map(Vec::new());
    b.switch_to(next).unwrap();
    b.unreachable(state).unwrap();
    let function = finish(b);
    match compile_function(&function, &BackendConfig::default()) {
        Err(BackendError::Unsupported(message)) => assert!(message.contains("call"), "{message}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn vector_state_get_and_set_round_trip() {
    let mut b = Builder::new("vec", LiveSet::empty(), &[]);
    let v = b.get_state(StateKey::V(0)).unwrap();
    b.set_state(StateKey::V(3), v).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    let compiled = compile_function(&function, &BackendConfig::default()).unwrap();
    let runner = CompiledRunner::new(&compiled).unwrap();
    let mut state = rox_state::CpuState::new();
    let value = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
    state.v[0] = value;
    state.v[3] = 0x5555_5555_5555_5555_5555_5555_5555_5555;
    let exit = runner.run(&mut state, &mut [0u8; 8]);
    assert_eq!(exit.reason, ExitReason::Dispatch);
    assert_eq!(state.v[3], value);
    assert_eq!(state.v[0], value);
}

#[test]
fn i128_is_a_storage_type_but_arithmetic_is_rejected() {
    // A dead i128 constant is valid IR and now compiles: i128 is a storage type.
    let mut b = Builder::new("i128", LiveSet::empty(), &[]);
    let _unused = b.constant_int(Type::I128, 1).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    compile_function(&function, &BackendConfig::default()).unwrap();

    // Arithmetic on i128 is still refused before any code is emitted.
    for op in [BinOp::Add, BinOp::Sub, BinOp::And, BinOp::Xor] {
        let mut b = Builder::new("i128-add", LiveSet::empty(), &[]);
        let lhs = b.constant_int(Type::I128, 1).unwrap();
        let rhs = b.constant_int(Type::I128, 2).unwrap();
        let result = b.binary(op, lhs, rhs).unwrap();
        b.set_state(StateKey::V(0), result).unwrap();
        let state = b.state_map(Vec::new());
        b.unreachable(state).unwrap();
        let function = b.finish();
        function.verify().unwrap();
        match compile_function(&function, &BackendConfig::default()) {
            Err(BackendError::Unsupported(message)) => {
                assert!(message.contains("128-bit"), "{message}")
            }
            _ => panic!("expected Unsupported for {}", op.name()),
        }
    }
}

#[test]
fn non_relaxed_memory_is_rejected_as_unsupported() {
    let mut b = Builder::new("release", LiveSet::empty(), &[]);
    let address = b.get_state(StateKey::Reg(0)).unwrap();
    let recovery = b.recovery_map(0x1000);
    let attrs = MemAttrs::new(8, recovery).order(MemoryOrder::Release);
    let value = b.load(Type::I64, address, attrs).unwrap();
    b.set_state(StateKey::Reg(1), value).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    match compile_function(&function, &BackendConfig::default()) {
        Err(BackendError::Unsupported(message)) => assert!(message.contains("order"), "{message}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn ret_values_are_rejected_as_unsupported() {
    let mut b = Builder::new("ret-values", LiveSet::empty(), &[Type::I64]);
    let value = b.constant_int(Type::I64, 7).unwrap();
    let state = b.state_map(Vec::new());
    b.ret(vec![value], state).unwrap();
    let function = finish(b);
    assert!(matches!(
        compile_function(&function, &BackendConfig::default()),
        Err(BackendError::Unsupported(_))
    ));
}

#[test]
fn rotate_at_an_unusual_width_is_rejected_at_emission() {
    let mut b = Builder::new("rotate7", LiveSet::empty(), &[]);
    let value = b.get_state(StateKey::Reg(0)).unwrap();
    let value = b.cast(CastOp::Trunc, value, Type::int(7).unwrap()).unwrap();
    let amount = b.constant_int(Type::int(7).unwrap(), 1).unwrap();
    let result = b.rotate(RotateOp::Rotl, value, amount).unwrap();
    let result = b.cast(CastOp::Zext, result, Type::I64).unwrap();
    b.set_state(StateKey::Reg(1), result).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    match compile_function(&function, &BackendConfig::default()) {
        Err(BackendError::Unsupported(message)) => assert!(message.contains("rotate"), "{message}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn entry_parameters_are_rejected_as_unsupported() {
    let mut function = Function::new("args", LiveSet::empty(), Vec::new());
    function
        .add_block_param(function.entry(), Type::I64)
        .unwrap();
    let state = function.add_state_map(StateMap::new());
    function
        .set_terminator(function.entry(), Terminator::Unreachable { state })
        .unwrap();
    match compile_function(&function, &BackendConfig::default()) {
        Err(BackendError::Unsupported(message)) => assert!(message.contains("entry"), "{message}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn exit_binding_on_a_branch_block_is_rejected() {
    let mut b = Builder::new("bind", LiveSet::empty(), &[]);
    let target = b.create_block(&[]);
    let state = b.state_map(Vec::new());
    b.br(target, Vec::new(), state).unwrap();
    b.switch_to(target).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    let config = BackendConfig::new().with_exit(function.entry(), ExitReason::Dispatch, None);
    match compile_function(&function, &config) {
        Err(BackendError::InvalidExitBinding(message)) => {
            assert!(message.contains("not an exit"), "{message}");
        }
        other => panic!("expected InvalidExitBinding, got {other:?}"),
    }
}

#[test]
fn duplicate_and_unknown_exit_bindings_are_rejected() {
    let function = empty_function("bindings");
    let duplicate = BackendConfig::new()
        .with_exit(BlockId::from_raw(0), ExitReason::Dispatch, None)
        .with_exit(BlockId::from_raw(0), ExitReason::Halt, None);
    assert!(matches!(
        compile_function(&function, &duplicate),
        Err(BackendError::InvalidExitBinding(_))
    ));
    let unknown = BackendConfig::new().with_exit(BlockId::from_raw(99), ExitReason::Dispatch, None);
    assert!(matches!(
        compile_function(&function, &unknown),
        Err(BackendError::InvalidExitBinding(_))
    ));
}

#[test]
fn runner_rejects_a_bad_entry_offset() {
    let compiled = CompiledFunction {
        code: vec![0xc3],
        entry_offset: 1,
        chain_entry_offset: 0,
        exits: Vec::new(),
        homes: Vec::new(),
        alloc: rox_t2::backend::AllocStats::default(),
        guarded: false,
    };
    match CompiledRunner::new(&compiled) {
        Err(BackendError::Memory(message)) => {
            assert!(message.contains("entry offset"), "{message}")
        }
        other => panic!("expected Memory error, got {other:?}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn callee_saved_registers_and_the_stack_pointer_survive() {
    use core::arch::asm;

    let function = empty_function("abi");
    let compiled = compile_function(&function, &BackendConfig::default()).unwrap();
    let runner = CompiledRunner::new(&compiled).unwrap();
    let entry = runner.entry_address() as usize;
    let mut state = rox_state::CpuState::new();
    let mut mem = [0u8; 8];
    let state_ptr = &mut state as *mut rox_state::CpuState;
    let mem_ptr = mem.as_mut_ptr();

    let (r12, r13, r14, stack_ok): (u64, u64, u64, u64);
    // SAFETY: the asm block only calls the compiled entry point with the documented ABI. It
    // saves the compiler's callee-saved registers by declaring them as late outputs, and the
    // stack pointer is captured before the call and compared afterwards. (LLVM reserves rbx for
    // its own use in inline asm, so the test uses r12-r14 and r15.)
    unsafe {
        asm!(
            "mov r12, 0x2222222222222222",
            "mov r13, 0x3333333333333333",
            "mov r14, 0x4444444444444444",
            "mov r15, rsp",
            "call r10",
            "cmp r15, rsp",
            "sete al",
            "movzx rax, al",
            in("r10") entry,
            inlateout("rdi") state_ptr => _,
            inlateout("rsi") mem_ptr => _,
            lateout("r12") r12,
            lateout("r13") r13,
            lateout("r14") r14,
            lateout("r15") _,
            lateout("rax") stack_ok,
            lateout("rcx") _,
            lateout("rdx") _,
            lateout("r8") _,
            lateout("r9") _,
            lateout("r10") _,
            lateout("r11") _,
        );
    }
    assert_eq!(r12, 0x2222_2222_2222_2222);
    assert_eq!(r13, 0x3333_3333_3333_3333);
    assert_eq!(r14, 0x4444_4444_4444_4444);
    assert_eq!(stack_ok, 1, "rsp must be balanced across the call");
}

#[test]
fn unsupported_constant_kinds_are_rejected() {
    // A vector constant is valid IR but unsupported: build it through the raw API because the
    // builder's canonicalisation still accepts a v128 constant.
    let mut b = Builder::new("vec-const", LiveSet::empty(), &[]);
    let constant = rox_ir::Constant::Vector([1u8; 64]);
    let value = b.constant(Type::V128_I8, constant).unwrap();
    let _ = value;
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    assert!(matches!(
        compile_function(&function, &BackendConfig::default()),
        Err(BackendError::Unsupported(_))
    ));
}

#[test]
fn a_store_through_an_aliased_class_is_rejected() {
    let mut b = Builder::new("ctx-store", LiveSet::empty(), &[]);
    let address = b.get_state(StateKey::Reg(0)).unwrap();
    let value = b.get_state(StateKey::Reg(1)).unwrap();
    let recovery = b.recovery_map(0x1000);
    let attrs = MemAttrs::new(8, recovery).alias(rox_ir::AliasClass::GuestContext);
    b.store(address, value, attrs).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    match compile_function(&function, &BackendConfig::default()) {
        Err(BackendError::Unsupported(message)) => assert!(message.contains("alias"), "{message}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn dead_but_supported_values_compile() {
    let mut b = Builder::new("dead-value", LiveSet::empty(), &[]);
    let value = b.constant_int(Type::I64, 1).unwrap();
    let bitcast = b.bitcast(value, Type::I64).unwrap();
    let _unused = b.binary(BinOp::Add, value, bitcast).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    assert!(compile_function(&function, &BackendConfig::default()).is_ok());
}

#[test]
fn multiple_exits_report_distinct_sites_reasons_and_pcs() {
    let mut b = Builder::new("two-exits", LiveSet::empty(), &[]);
    let left = b.create_block(&[]);
    let right = b.create_block(&[]);
    let condition = b.get_state(StateKey::Reg(0)).unwrap();
    let condition = b.cast(CastOp::Trunc, condition, Type::I1).unwrap();
    let state = b.state_map(Vec::new());
    b.cond_br(condition, left, Vec::new(), right, Vec::new(), state)
        .unwrap();
    b.switch_to(left).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    b.switch_to(right).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = finish(b);
    let config = BackendConfig::new()
        .with_exit(left, ExitReason::Syscall, Some(0x1111))
        .with_exit(right, ExitReason::Halt, Some(0x2222));
    let compiled = compile_function(&function, &config).unwrap();
    assert_eq!(compiled.exits.len(), 2);
    assert_eq!(compiled.exits[0].block, left);
    assert_eq!(compiled.exits[1].block, right);
    let runner = CompiledRunner::new(&compiled).unwrap();
    for (input, reason, site, pc) in [
        (1u64, ExitReason::Syscall, 0u32, 0x1111u64),
        (0, ExitReason::Halt, 1, 0x2222),
    ] {
        let mut state = rox_state::CpuState::new();
        state.x[0] = input;
        let exit = runner.run(&mut state, &mut [0u8; 8]);
        assert_eq!(exit.reason, reason);
        assert_eq!(exit.site, site);
        assert_eq!(compiled.exits[exit.site as usize].pc, Some(pc));
        assert_eq!(state.pc, pc);
    }
}
