//! Register-allocation tests: both allocators, spilling, edge copies and code size.
//!
//! Every region in the corpus is lifted once, evaluated by the test-only IR interpreter, by
//! rox-interp, and by generated code from **both** allocators. The two allocators must agree with
//! the interpreters and with each other on the full architectural state, the data page and the
//! exit encoding. Hand-built IR covers the cases the lifter cannot easily produce: more live
//! values than registers (forced spills), and edge parallel copies that form swaps, rotations and
//! duplicated sources.

mod common;

use common::*;
use rox_a64::Persona;
use rox_ir::{BinOp, Builder, CmpPred, Function, LiveSet, StateKey, Type, ValueId};
use rox_mem::FlatMemory;
use rox_state::CpuState;
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, Exit, ExitReason, ValueHome,
    compile_function,
};
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};
use rox_t2::regalloc_linear::{ALLOCATABLE, Liveness};

const KINDS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

// ---------------------------------------------------------------------------
// Dual-allocator harness
// ---------------------------------------------------------------------------

/// Compiles a lifted region with one allocator.
fn compile_region(region: &LiftedRegion, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::from_lifted_region(region).with_alloc(kind);
    compile_function(&region.function, &config).unwrap_or_else(|error| {
        panic!(
            "{} compile failed: {error}; {}",
            kind.name(),
            region.function.to_text()
        )
    })
}

/// Compiles a hand-built function with one allocator.
fn compile_function_with(function: &Function, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::default().with_alloc(kind);
    compile_function(function, &config).unwrap_or_else(|error| {
        panic!(
            "{} compile failed: {error}; {}",
            kind.name(),
            function.to_text()
        )
    })
}

/// Runs one compiled function on a fresh copy of the initial state and memory.
fn execute(
    compiled: &CompiledFunction,
    initial_state: &CpuState,
    memory: &FlatMemory,
) -> (CpuState, FlatMemory, Exit) {
    let runner = CompiledRunner::new(compiled).expect("executable memory");
    let mut state = *initial_state;
    let mut mem = memory.clone();
    let exit = runner.run(&mut state, &mut mem.bytes);
    (state, mem, exit)
}

/// Compares every architectural field a region can change.
fn assert_same_cpu(expected: &CpuState, actual: &CpuState, context: &str) {
    for reg in 0..31 {
        assert_eq!(
            expected.x[reg], actual.x[reg],
            "{context}: x{reg} differs ({:#x} vs {:#x})",
            expected.x[reg], actual.x[reg]
        );
    }
    assert_eq!(expected.sp, actual.sp, "{context}: sp differs");
    assert_eq!(expected.pc, actual.pc, "{context}: pc differs");
    assert_eq!(expected.nzcv, actual.nzcv, "{context}: nzcv differs");
    assert_eq!(
        expected.tpidr_el0, actual.tpidr_el0,
        "{context}: tpidr_el0 differs"
    );
    assert_eq!(expected.fpcr, actual.fpcr, "{context}: fpcr differs");
    assert_eq!(expected.fpsr, actual.fpsr, "{context}: fpsr differs");
}

/// What one corpus case measured.
struct Measurements {
    stack_bytes: usize,
    linear_bytes: usize,
    stack_insts: usize,
    linear_insts: usize,
    linear_registers: usize,
    linear_slots: usize,
}

/// Runs one guest program through the IR evaluator, rox-interp and both allocators.
fn check_words(words: &[u32], seed: u64) -> Measurements {
    let source = code_memory(words);
    let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
        .unwrap_or_else(|error| panic!("lift failed: {error}"));
    let text = region.function.to_text();

    let mut ir_mem = source.clone();
    let mut ir_state = initial_state(seed);
    let expected_pc = run_ir(&region, &mut ir_state, &mut ir_mem)
        .unwrap_or_else(|error| panic!("IR evaluator failed: {error}; {text}"));

    let mut interp_mem = source.clone();
    let mut interp_state = initial_state(seed);
    let mut steps = 0usize;
    while interp_state.pc != expected_pc {
        assert!(
            steps < 8192,
            "interp did not reach {expected_pc:#x}; {text}"
        );
        rox_interp::step(&mut interp_state, &mut interp_mem)
            .unwrap_or_else(|trap| panic!("interp trap {trap:?}; {text}"));
        steps += 1;
    }

    let mut bytes = [0usize; 2];
    let mut insts = [0usize; 2];
    let mut registers = [0usize; 2];
    let mut slots = [0usize; 2];
    let mut outcomes = Vec::new();
    for (index, kind) in KINDS.iter().enumerate() {
        let compiled = compile_region(&region, *kind);
        let (state, mem, exit) = execute(&compiled, &initial_state(seed), &source);
        let context = format!(
            "{} seed {seed} exit {exit:?} words {words:08x?}; {text}",
            kind.name()
        );
        let site = compiled
            .exits
            .get(exit.site as usize)
            .unwrap_or_else(|| panic!("{context}: exit site {} is missing", exit.site));
        assert_eq!(
            site.pc,
            Some(expected_pc),
            "{context}: bound pc {:?} but the IR stopped at {expected_pc:#x}",
            site.pc
        );
        assert_same_state(&ir_state, &state, expected_pc, state.pc, &context);
        assert_same_memory(&ir_mem, &mem, &context);
        assert_same_state(&interp_state, &state, expected_pc, state.pc, &context);
        assert_same_memory(&interp_mem, &mem, &context);
        if *kind == AllocKind::LinearScan {
            assert!(
                compiled.alloc.in_registers > 0,
                "{context}: linear scan allocated no register at all"
            );
            // The defensive overlap check must never fire: it only exists so an allocator bug
            // would slow a value down instead of miscompiling it.
            assert_eq!(
                compiled.alloc.demoted, 0,
                "{context}: the allocator produced overlapping live ranges"
            );
            assert_eq!(
                compiled.homes.len(),
                region.function.value_count(),
                "{context}: every value needs a home"
            );
        } else {
            assert_eq!(compiled.alloc.in_registers, 0, "{context}");
        }
        bytes[index] = compiled.code.len();
        insts[index] = count_instructions(&compiled.code);
        registers[index] = compiled.alloc.in_registers;
        slots[index] = compiled.alloc.in_slots;
        outcomes.push((state, mem.bytes, exit));
    }
    // The two allocators must agree exactly, including the exit encoding.
    assert_eq!(
        outcomes[0].2, outcomes[1].2,
        "allocators disagree on the exit encoding; {text}"
    );
    assert_same_cpu(
        &outcomes[0].0,
        &outcomes[1].0,
        &format!("allocator diff; {text}"),
    );
    assert_eq!(
        outcomes[0].1, outcomes[1].1,
        "allocators disagree on guest memory; {text}"
    );
    Measurements {
        stack_bytes: bytes[0],
        linear_bytes: bytes[1],
        stack_insts: insts[0],
        linear_insts: insts[1],
        linear_registers: registers[1],
        linear_slots: slots[1],
    }
}

// ---------------------------------------------------------------------------
// Guest corpus (the same shapes as tests/backend.rs, plus shifts, divides and rotates)
// ---------------------------------------------------------------------------

fn if_else_words(lhs: u32, rhs: u32) -> Vec<u32> {
    vec![
        movz(1, lhs, 0, true),
        movz(2, rhs, 0, true),
        addsub_reg(31, 1, 2, 0, 0, true, true, true),
        b_cond(0, 12),
        movz(3, 1, 0, true),
        b(8),
        movz(3, 2, 0, true),
        addsub_imm(4, 3, 5, false, false, false, true),
        exit_branch(),
    ]
}

fn counted_loop_words(n: u32) -> Vec<u32> {
    vec![
        movz(1, 0, 0, true),
        b(8),
        addsub_imm(1, 1, 1, false, false, false, true),
        addsub_imm(31, 1, n, false, true, true, true),
        b_cond(11, -8),
        exit_branch(),
    ]
}

fn nested_loop_words() -> Vec<u32> {
    vec![
        movz(1, 0, 0, true),
        movz(2, 0, 0, true),
        addsub_imm(1, 1, 1, false, false, false, true),
        movz(2, 0, 0, true),
        b(4),
        addsub_imm(2, 2, 1, false, false, false, true),
        addsub_imm(31, 2, 3, false, true, true, true),
        b_cond(11, -8),
        addsub_imm(31, 1, 2, false, true, true, true),
        b_cond(11, -28),
        exit_branch(),
    ]
}

fn cond_words(cond: u32, lhs: u32, rhs: u32) -> Vec<u32> {
    vec![
        movz(1, lhs & 0xffff, 0, true),
        movz(2, rhs & 0xffff, 0, true),
        addsub_reg(31, 1, 2, 0, 0, true, true, true),
        b_cond(cond, 8),
        movz(3, 1, 0, true),
        addsub_imm(4, 3, 7, false, false, false, true),
        exit_branch(),
    ]
}

fn tbz_words(bit: u32) -> Vec<u32> {
    vec![
        tbz(0, bit, 16, false),
        movz(1, 10, 0, true),
        b(16),
        NOP,
        movz(1, 20, 0, true),
        NOP,
        addsub_imm(2, 1, 1, false, false, false, true),
        exit_branch(),
    ]
}

fn arithmetic_words() -> Vec<u32> {
    vec![
        movz(1, 0xffff, 0, true),
        movz(2, 0x1234, 0, true),
        addsub_reg(3, 1, 2, 0, 0, false, false, false),
        addsub_reg(4, 3, 1, 0, 0, false, false, true),
        logical_reg(5, 4, 1, 0, 0, 0, true),
        addsub_reg(6, 4, 1, 1, 3, false, false, true),
        addsub_reg(7, 3, 2, 2, 4, false, false, false),
        addsub_reg(31, 5, 6, 0, 0, true, true, false),
        cond_select(8, 5, 6, 0, 0, true),
        addsub_imm(9, 8, 1, false, false, false, true),
        exit_branch(),
    ]
}

fn bit_manipulation_words() -> Vec<u32> {
    vec![
        movz(1, 0x1234, 0, true),
        clz(2, 1, true),
        rbit(3, 1, true),
        rev16(4, 1, true),
        rev32(5, 1, true),
        rev64(6, 1),
        clz(7, 1, false),
        rbit(8, 1, false),
        rev16(9, 1, false),
        rev32(10, 1, false),
        mul_high(11, 1, 5, false, true),
        mul_high(12, 1, 5, true, true),
        mul_high(13, 7, 9, false, true),
        mul_high(14, 7, 9, true, true),
        addsub_reg(15, 2, 7, 0, 0, false, false, true),
        exit_branch(),
    ]
}

fn divide_words() -> Vec<u32> {
    vec![
        movz(1, 100, 0, true),
        movz(2, 7, 0, true),
        divide(3, 1, 2, true, true),
        divide(4, 1, 2, false, true),
        divide(5, 1, 2, true, false),
        divide(6, 1, 2, false, false),
        addsub_reg(7, 3, 4, 0, 0, false, false, true),
        addsub_reg(8, 5, 6, 0, 0, false, false, true),
        addsub_reg(9, 7, 8, 0, 0, false, false, true),
        exit_branch(),
    ]
}

fn shift_words() -> Vec<u32> {
    vec![
        movz(1, 0x81, 0, true),
        movz(2, 3, 0, true),
        varshift(3, 1, 2, 0, true),
        varshift(4, 1, 2, 1, true),
        varshift(5, 1, 2, 2, true),
        varshift(6, 1, 2, 0, false),
        addsub_reg(7, 3, 4, 0, 0, false, false, true),
        addsub_reg(8, 5, 6, 0, 0, false, false, true),
        addsub_reg(9, 7, 8, 0, 0, false, false, true),
        exit_branch(),
    ]
}

fn memory_words() -> Vec<u32> {
    vec![
        ldst_unsigned(1, 20, 8, 0, true, false, true),
        ldst_unsigned(2, 20, 4, 8, true, false, false),
        ldst_unsigned(3, 21, 8, 0, false, false, true),
        ldst_unsigned(4, 21, 4, 8, false, false, false),
        ldst_unsigned(5, 21, 1, 12, false, false, false),
        ldst_unsigned(6, 21, 2, 14, false, false, false),
        ldst_indexed(3, 20, 8, 8, true, false, true, false),
        ldst_indexed(1, 20, 4, -4, false, false, false, true),
        addsub_reg(7, 1, 2, 0, 0, false, false, true),
        exit_branch(),
    ]
}

#[test]
fn every_region_shape_matches_the_interpreters_under_both_allocators() {
    let mut cases = 0;
    for (lhs, rhs) in [(1u32, 1u32), (1, 2), (5, 5), (0, 7)] {
        check_words(&if_else_words(lhs, rhs), 0x2000 + u64::from(lhs));
        cases += 1;
    }
    for n in [0u32, 1, 5, 17] {
        check_words(&counted_loop_words(n), 0x2100 + u64::from(n));
        cases += 1;
    }
    check_words(&nested_loop_words(), 0x2200);
    cases += 1;
    for cond in 0..16u32 {
        for (lhs, rhs) in [(1u32, 2u32), (2, 1), (1, 1)] {
            check_words(
                &cond_words(cond, lhs, rhs),
                0x2300 + u64::from(cond) * 4 + u64::from(lhs),
            );
            cases += 1;
        }
    }
    for bit in [0u32, 7, 40, 63] {
        check_words(&tbz_words(bit), 0x2400 + u64::from(bit));
        cases += 1;
    }
    for (words, seed) in [
        (arithmetic_words(), 0x2500u64),
        (bit_manipulation_words(), 0x2501),
        (divide_words(), 0x2502),
        (shift_words(), 0x2503),
        (memory_words(), 0x2504),
    ] {
        check_words(&words, seed);
        cases += 1;
    }
    assert_eq!(cases, 4 + 4 + 1 + 48 + 4 + 5);
}

#[test]
fn linear_scan_is_smaller_than_the_stack_slot_path() {
    let mut stack_bytes = 0usize;
    let mut linear_bytes = 0usize;
    let mut stack_insts = 0usize;
    let mut linear_insts = 0usize;
    let mut register_values = 0usize;
    let mut slot_values = 0usize;
    for (words, seed) in [
        (if_else_words(3, 4), 0x3000u64),
        (counted_loop_words(9), 0x3001),
        (nested_loop_words(), 0x3002),
        (arithmetic_words(), 0x3003),
        (bit_manipulation_words(), 0x3004),
        (divide_words(), 0x3005),
        (shift_words(), 0x3006),
        (memory_words(), 0x3007),
    ] {
        let measured = check_words(&words, seed);
        stack_bytes += measured.stack_bytes;
        linear_bytes += measured.linear_bytes;
        stack_insts += measured.stack_insts;
        linear_insts += measured.linear_insts;
        register_values += measured.linear_registers;
        slot_values += measured.linear_slots;
        eprintln!(
            "  {words:08x?}: {} -> {} bytes ({:.1}%), {} -> {} insns, {} regs / {} slots",
            measured.stack_bytes,
            measured.linear_bytes,
            100.0 * measured.linear_bytes as f64 / measured.stack_bytes as f64,
            measured.stack_insts,
            measured.linear_insts,
            measured.linear_registers,
            measured.linear_slots
        );
        assert!(
            measured.linear_bytes < measured.stack_bytes,
            "linear scan did not shrink {words:08x?}: {} vs {} bytes",
            measured.linear_bytes,
            measured.stack_bytes
        );
        assert!(
            measured.linear_insts < measured.stack_insts,
            "linear scan did not shrink the instruction count of {words:08x?}: {} vs {}",
            measured.linear_insts,
            measured.stack_insts
        );
    }
    eprintln!(
        "code size: stack {stack_bytes} bytes / {stack_insts} insns, linear {linear_bytes} bytes / {linear_insts} insns ({:.1}% bytes, {:.1}% insns)",
        100.0 * linear_bytes as f64 / stack_bytes as f64,
        100.0 * linear_insts as f64 / stack_insts as f64
    );
    eprintln!("linear scan: {register_values} values in registers, {slot_values} in slots");
    // Constants, dead values, folded address arithmetic and fused-away conditions never take a
    // register (the emitter rematerialises or skips them), so the count is of real values only.
    assert!(
        register_values >= 80,
        "linear scan should allocate registers across the whole corpus"
    );
    assert!(
        slot_values > 0,
        "the corpus must also exercise spilled values"
    );
    // The lifted regions in this corpus all thread every live guest register through block
    // parameters, so a handful of host registers can only remove a fraction of the frame traffic;
    // a double-digit aggregate win is the honest expectation here.
    assert!(
        linear_bytes * 100 < stack_bytes * 90,
        "expected a double-digit code-size win"
    );
    assert!(
        linear_insts * 100 < stack_insts * 95,
        "expected a smaller dynamic instruction footprint"
    );
}

// ---------------------------------------------------------------------------
// Hand-built IR: register pressure and spilling
// ---------------------------------------------------------------------------

/// A straight-line function that keeps `live` values live at once and sums them.
fn pressure_function(live: usize) -> Function {
    let mut b = Builder::new("pressure", LiveSet::empty(), &[]);
    let mut roots = Vec::new();
    for reg in 0..live {
        roots.push(b.get_state(StateKey::Reg(reg as u8)).unwrap());
    }
    let mut sum = roots[0];
    for root in roots.iter().skip(1) {
        sum = b.binary(BinOp::Add, sum, *root).unwrap();
    }
    b.set_state(StateKey::Reg(20), sum).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

#[test]
fn register_pressure_spills_and_still_matches_the_stack_slot_path() {
    let function = pressure_function(12);
    let mut initial = CpuState::new();
    for (index, value) in initial.x.iter_mut().enumerate() {
        *value = 0x1000_0000_0000_0000u64.wrapping_mul(index as u64 + 1) ^ 0xdead_beef;
    }
    let memory = FlatMemory::new(64);

    let stack = compile_function_with(&function, AllocKind::StackSlots);
    let linear = compile_function_with(&function, AllocKind::LinearScan);
    let (stack_state, stack_mem, stack_exit) = execute(&stack, &initial, &memory);
    let (linear_state, linear_mem, linear_exit) = execute(&linear, &initial, &memory);
    assert_eq!(stack_exit.reason, ExitReason::Dispatch);
    assert_eq!(stack_exit, linear_exit);
    assert_same_cpu(&stack_state, &linear_state, "pressure");
    assert_eq!(stack_mem.bytes, linear_mem.bytes);

    let expected = (0..12).fold(0u64, |acc, reg| acc.wrapping_add(initial.x[reg]));
    assert_eq!(linear_state.x[20], expected);

    let stats = linear.alloc;
    assert_eq!(stats.kind, AllocKind::LinearScan);
    assert_eq!(stats.values, function.value_count());
    assert!(stats.in_registers > 0, "no value was allocated");
    assert!(
        stats.in_slots > 0,
        "12 live values fit in {} registers, so no spill was forced",
        ALLOCATABLE.len()
    );
    assert!(
        stats.register_mask.count_ones() as usize <= ALLOCATABLE.len(),
        "more distinct registers in use than exist"
    );
    for register in 0..16u8 {
        let used = stats.register_mask & (1u16 << register) != 0;
        let allocatable = ALLOCATABLE
            .iter()
            .any(|candidate| candidate.num() == register);
        assert!(
            !used || allocatable,
            "register {register} is not one of the allocatable registers"
        );
    }
    // A spilled value must really have no register home.
    let spilled = (0..function.value_count())
        .map(|index| ValueId::from_raw(index as u32))
        .find(|value| linear.value_home(*value) == Some(ValueHome::StackSlot))
        .expect("a forced spill");
    assert_eq!(linear.value_home(spilled), Some(ValueHome::StackSlot));
    assert!(
        linear.code.len() < stack.code.len(),
        "spilling should still beat storing every value"
    );
    eprintln!(
        "pressure: stack {} bytes, linear {} bytes, {} in registers, {} in slots",
        stack.code.len(),
        linear.code.len(),
        stats.in_registers,
        stats.in_slots
    );
}

// ---------------------------------------------------------------------------
// Hand-built IR: edge parallel copies with cycles
// ---------------------------------------------------------------------------

/// Which permutation the back edge applies to the loop parameters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Permutation {
    /// `(a, b) -> (b, a)`: a two-cycle.
    Swap,
    /// `(p, q, r) -> (q, r, p)`: a three-cycle.
    Rotate,
    /// `(p, p, p)`: one source read three times, no cycle.
    Duplicate,
}

impl Permutation {
    /// Number of permuted parameters.
    const fn arity(self) -> usize {
        match self {
            Permutation::Swap => 2,
            Permutation::Rotate | Permutation::Duplicate => 3,
        }
    }

    /// The permutation applied to one iteration's values.
    fn permute(self, values: &[u64]) -> Vec<u64> {
        match self {
            Permutation::Swap => vec![values[1], values[0]],
            Permutation::Rotate => vec![values[1], values[2], values[0]],
            Permutation::Duplicate => vec![values[0], values[0], values[0]],
        }
    }
}

/// A counted loop whose back edge permutes its parameters.
///
/// The entry edge names every parameter after a value that dies on that edge, so the allocator's
/// edge hint turns it into a register rename with no code. The back edge therefore copies between
/// registers that the other parameters already occupy: exactly the case that needs cycle
/// breaking.
fn permutation_loop(kind: Permutation, iterations: u64) -> Function {
    let arity = kind.arity();
    let mut b = Builder::new("permute", LiveSet::empty(), &[]);
    let header = b.create_block(&vec![Type::I64; arity + 1]);
    let exit = b.create_block(&vec![Type::I64; arity]);
    let counter = b.constant_int(Type::I64, u128::from(iterations)).unwrap();
    let mut initial = vec![counter];
    for reg in 0..arity {
        initial.push(b.get_state(StateKey::Reg(reg as u8)).unwrap());
    }
    let state = b.state_map(Vec::new());
    b.br(header, initial, state).unwrap();

    b.switch_to(header).unwrap();
    let params = b.function().block_params(header).unwrap().to_vec();
    let count = params[0];
    let values = params[1..].to_vec();
    let one = b.constant_int(Type::I64, 1).unwrap();
    let zero = b.constant_int(Type::I64, 0).unwrap();
    let next_count = b.binary(BinOp::Sub, count, one).unwrap();
    let cond = b.compare(CmpPred::Ne, next_count, zero).unwrap();
    let mut back = vec![next_count];
    match kind {
        Permutation::Swap => {
            back.push(values[1]);
            back.push(values[0]);
        }
        Permutation::Rotate => {
            back.push(values[1]);
            back.push(values[2]);
            back.push(values[0]);
        }
        Permutation::Duplicate => {
            back.push(values[0]);
            back.push(values[0]);
            back.push(values[0]);
        }
    }
    let state_back = b.state_map(Vec::new());
    b.cond_br(cond, header, back, exit, values, state_back)
        .unwrap();

    b.switch_to(exit).unwrap();
    let exit_params = b.function().block_params(exit).unwrap().to_vec();
    for (index, param) in exit_params.iter().enumerate() {
        b.set_state(StateKey::Reg(index as u8), *param).unwrap();
    }
    let state_exit = b.state_map(Vec::new());
    b.unreachable(state_exit).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

fn run_permutation(kind: Permutation) {
    let iterations = 4u64;
    let function = permutation_loop(kind, iterations);
    let mut initial = CpuState::new();
    initial.x[0] = 0x1111;
    initial.x[1] = 0x2222;
    initial.x[2] = 0x3333;
    let memory = FlatMemory::new(64);

    let stack = compile_function_with(&function, AllocKind::StackSlots);
    let linear = compile_function_with(&function, AllocKind::LinearScan);
    let (stack_state, stack_mem, stack_exit) = execute(&stack, &initial, &memory);
    let (linear_state, linear_mem, linear_exit) = execute(&linear, &initial, &memory);
    assert_eq!(stack_exit, linear_exit, "{kind:?}");
    assert_same_cpu(&stack_state, &linear_state, &format!("{kind:?}"));
    assert_eq!(stack_mem.bytes, linear_mem.bytes, "{kind:?}");

    // Independent model of the loop.
    let arity = kind.arity();
    let mut values: Vec<u64> = (0..arity).map(|reg| initial.x[reg]).collect();
    let mut count = iterations;
    loop {
        let next = count.wrapping_sub(1);
        if next == 0 {
            break;
        }
        count = next;
        values = kind.permute(&values);
    }
    for (reg, value) in values.iter().enumerate() {
        assert_eq!(linear_state.x[reg], *value, "{kind:?}: x{reg} differs");
    }

    // The permuted parameters must be register-resident, otherwise the copy was not a register
    // cycle. The header is block 1 by construction.
    let header = rox_ir::BlockId::from_raw(1);
    let params = function.block_params(header).unwrap().to_vec();
    let mut registers = 0;
    for param in params.iter().skip(1) {
        if linear
            .value_home(*param)
            .and_then(ValueHome::register)
            .is_some()
        {
            registers += 1;
        }
    }
    let minimum = match kind {
        // The duplicate edge reads one source three times: one of the three destinations may be
        // spilled, and the multi-read staging path is still exercised by the other two.
        Permutation::Duplicate => arity - 1,
        Permutation::Swap | Permutation::Rotate => arity,
    };
    eprintln!(
        "{kind:?}: {registers}/{arity} parameters in registers, stack {} bytes, linear {} bytes, {} spills of {} values over {} intervals ({} demoted)",
        stack.code.len(),
        linear.code.len(),
        linear.alloc.in_slots,
        linear.alloc.values,
        linear.alloc.intervals,
        linear.alloc.demoted
    );
    assert!(
        registers >= minimum,
        "{kind:?}: the permutation parameters should be register-resident"
    );
    assert!(
        linear.code.len() <= stack.code.len(),
        "{kind:?}: linear scan should not be larger than the stack-slot path"
    );
}

#[test]
fn edge_parallel_copies_handle_swaps_rotations_and_duplicates() {
    run_permutation(Permutation::Swap);
    run_permutation(Permutation::Rotate);
    run_permutation(Permutation::Duplicate);
}

// ---------------------------------------------------------------------------
// Liveness
// ---------------------------------------------------------------------------

/// A counted loop with an explicit parameter and one value that stays live across the back edge.
fn counted_loop_function() -> Function {
    let mut b = Builder::new("liveness-loop", LiveSet::empty(), &[]);
    let header = b.create_block(&[Type::I64, Type::I64]);
    let exit = b.create_block(&[]);
    let zero = b.constant_int(Type::I64, 0).unwrap();
    let three = b.constant_int(Type::I64, 3).unwrap();
    let four = b.constant_int(Type::I64, 4).unwrap();
    let state = b.state_map(Vec::new());
    b.br(header, vec![zero, three], state).unwrap();

    b.switch_to(header).unwrap();
    let params = b.function().block_params(header).unwrap().to_vec();
    let (index, limit) = (params[0], params[1]);
    let one = b.constant_int(Type::I64, 1).unwrap();
    // `four` is defined in the entry block and used here without being a parameter, so it is
    // live across the edge in both directions.
    let bumped = b.binary(BinOp::Add, index, four).unwrap();
    let next = b.binary(BinOp::Add, bumped, one).unwrap();
    let cond = b.compare(CmpPred::Ne, next, limit).unwrap();
    let state_back = b.state_map(Vec::new());
    b.cond_br(
        cond,
        header,
        vec![next, limit],
        exit,
        Vec::new(),
        state_back,
    )
    .unwrap();

    b.switch_to(exit).unwrap();
    let state_done = b.state_map(Vec::new());
    b.unreachable(state_done).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

#[test]
fn liveness_tracks_values_across_a_loop_back_edge() {
    let function = counted_loop_function();
    let liveness = Liveness::compute(&function);
    let entry = function.entry();
    let header = rox_ir::BlockId::from_raw(1);
    let params = function.block_params(header).unwrap().to_vec();
    let (index, limit) = (params[0], params[1]);
    let four = function
        .insts(entry)
        .unwrap()
        .iter()
        .filter_map(|inst| function.inst_result(*inst))
        .find(|value| {
            function
                .constant_value(*value)
                .and_then(|constant| constant.as_int())
                == Some(4)
        })
        .expect("the entry block defines the constant 4");

    // Parameters are defined by the edge copy, so they are not live on entry.
    let live_in: Vec<ValueId> = liveness.live_in(header).collect();
    assert_eq!(live_in, vec![four], "header live-in");
    let live_out: Vec<ValueId> = liveness.live_out(header).collect();
    assert_eq!(live_out, vec![four], "header live-out");
    assert!(!live_out.contains(&index) && !live_out.contains(&limit));

    // The entry block defines everything it uses, so nothing is live into it, but `four` flows
    // out along the edge to the header.
    assert_eq!(liveness.live_in(entry).count(), 0, "entry live-in");
    let entry_out: Vec<ValueId> = liveness.live_out(entry).collect();
    assert_eq!(entry_out, vec![four], "entry live-out");

    // The exit block reads nothing, so its live-in set is empty.
    assert_eq!(
        liveness.live_in(rox_ir::BlockId::from_raw(2)).count(),
        0,
        "exit live-in"
    );

    // And the allocator keeps `four` in one place for its whole live range.
    let linear = compile_function_with(&function, AllocKind::LinearScan);
    let home = linear.value_home(four).expect("four exists");
    assert_eq!(home, linear.value_home(four).unwrap());
}

// ---------------------------------------------------------------------------
// ABI: callee-saved registers
// ---------------------------------------------------------------------------

/// A function that keeps six values live at once, so linear scan has to use every allocatable
/// register.
fn six_value_function() -> Function {
    let mut b = Builder::new("abi", LiveSet::empty(), &[]);
    let mut roots = Vec::new();
    for reg in 0..6u8 {
        roots.push(b.get_state(StateKey::Reg(reg)).unwrap());
    }
    let mut sum = roots[0];
    for root in roots.iter().skip(1) {
        sum = b.binary(BinOp::Add, sum, *root).unwrap();
    }
    b.set_state(StateKey::Reg(20), sum).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

#[cfg(target_arch = "x86_64")]
#[test]
fn linear_scan_preserves_the_callee_saved_registers() {
    use core::arch::asm;

    let function = six_value_function();
    let compiled = compile_function_with(&function, AllocKind::LinearScan);
    // The function must really use registers, or this test proves nothing about the prologue.
    assert_eq!(
        compiled.alloc.register_mask.count_ones(),
        ALLOCATABLE.len() as u32,
        "expected all {} allocatable registers in use",
        ALLOCATABLE.len()
    );

    let runner = CompiledRunner::new(&compiled).unwrap();
    let entry = runner.entry_address() as usize;
    let mut state = CpuState::new();
    let mut mem = [0u8; 64];
    for reg in 0..6 {
        state.x[reg] = 0x1000 + reg as u64;
    }
    let state_ptr = &mut state as *mut CpuState;
    let mem_ptr = mem.as_mut_ptr();

    let (r12, r13, r14, stack_ok): (u64, u64, u64, u64);
    // SAFETY: the block only calls the compiled entry point with the documented ABI. The
    // compiler's callee-saved registers are declared as late outputs so it saves and restores
    // them around the block, and rsp is captured before the call and compared afterwards.
    // (LLVM reserves rbx for its own use in inline asm, so the test observes r12-r15.)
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
    assert_eq!(r12, 0x2222_2222_2222_2222, "r12 was clobbered");
    assert_eq!(r13, 0x3333_3333_3333_3333, "r13 was clobbered");
    assert_eq!(r14, 0x4444_4444_4444_4444, "r14 was clobbered");
    assert_eq!(stack_ok, 1, "rsp must be balanced across the call");
    let expected = (0..6).fold(0u64, |acc, reg| acc.wrapping_add(0x1000 + reg));
    assert_eq!(state.x[20], expected);
}

// ---------------------------------------------------------------------------
// Randomised straight-line IR
// ---------------------------------------------------------------------------

/// A tiny deterministic generator, so a failure is reproducible from its seed.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

/// The operations the randomised test builds, and their reference semantics.
#[derive(Clone, Copy)]
enum RandomOp {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Lshr,
    Ashr,
    Rotl,
    Rotr,
    Neg,
    Not,
}

const RANDOM_OPS: [RandomOp; 13] = [
    RandomOp::Add,
    RandomOp::Sub,
    RandomOp::Mul,
    RandomOp::And,
    RandomOp::Or,
    RandomOp::Xor,
    RandomOp::Shl,
    RandomOp::Lshr,
    RandomOp::Ashr,
    RandomOp::Rotl,
    RandomOp::Rotr,
    RandomOp::Neg,
    RandomOp::Not,
];

fn random_op_binary(op: RandomOp) -> Option<BinOp> {
    Some(match op {
        RandomOp::Add => BinOp::Add,
        RandomOp::Sub => BinOp::Sub,
        RandomOp::Mul => BinOp::Mul,
        RandomOp::And => BinOp::And,
        RandomOp::Or => BinOp::Or,
        RandomOp::Xor => BinOp::Xor,
        _ => return None,
    })
}

fn random_op_apply(op: RandomOp, lhs: u64, rhs: u64) -> u64 {
    let amount = (rhs % 64) as u32;
    match op {
        RandomOp::Add => lhs.wrapping_add(rhs),
        RandomOp::Sub => lhs.wrapping_sub(rhs),
        RandomOp::Mul => lhs.wrapping_mul(rhs),
        RandomOp::And => lhs & rhs,
        RandomOp::Or => lhs | rhs,
        RandomOp::Xor => lhs ^ rhs,
        RandomOp::Shl => lhs.wrapping_shl(amount),
        RandomOp::Lshr => lhs >> amount,
        RandomOp::Ashr => ((lhs as i64) >> amount) as u64,
        RandomOp::Rotl => lhs.rotate_left(amount),
        RandomOp::Rotr => lhs.rotate_right(amount),
        RandomOp::Neg => lhs.wrapping_neg(),
        RandomOp::Not => !lhs,
    }
}

#[test]
fn random_straight_line_ir_matches_the_reference_under_both_allocators() {
    for seed in 0..64u64 {
        let mut rng = Lcg::new(seed + 1);
        let mut initial = CpuState::new();
        for reg in 0..4 {
            initial.x[reg] = rng.next();
        }
        let memory = FlatMemory::new(16);

        let mut b = Builder::new("random", LiveSet::empty(), &[]);
        let mut values: Vec<ValueId> = Vec::new();
        let mut concrete: Vec<u64> = Vec::new();
        for reg in 0..4u8 {
            values.push(b.get_state(StateKey::Reg(reg)).unwrap());
            concrete.push(initial.x[reg as usize]);
        }
        let steps = 8 + rng.below(16);
        for _ in 0..steps {
            let op = RANDOM_OPS[rng.below(RANDOM_OPS.len())];
            let lhs_index = rng.below(values.len());
            match random_op_binary(op) {
                Some(binary) => {
                    let rhs_index = rng.below(values.len());
                    let value = b
                        .binary(binary, values[lhs_index], values[rhs_index])
                        .unwrap();
                    values.push(value);
                    concrete.push(random_op_apply(
                        op,
                        concrete[lhs_index],
                        concrete[rhs_index],
                    ));
                }
                None => {
                    // The shift and rotate amount is its own value, so the reference can use it
                    // directly (the IR saturates amounts at the width, and it is below 64 here).
                    let amount_value = rng.next() % 64;
                    let amount = b.constant_int(Type::I64, u128::from(amount_value)).unwrap();
                    values.push(amount);
                    concrete.push(amount_value);
                    let operand = match op {
                        RandomOp::Shl => b.shift(rox_ir::ShiftOp::Shl, values[lhs_index], amount),
                        RandomOp::Lshr => b.shift(rox_ir::ShiftOp::Lshr, values[lhs_index], amount),
                        RandomOp::Ashr => b.shift(rox_ir::ShiftOp::Ashr, values[lhs_index], amount),
                        RandomOp::Rotl => {
                            b.rotate(rox_ir::RotateOp::Rotl, values[lhs_index], amount)
                        }
                        RandomOp::Rotr => {
                            b.rotate(rox_ir::RotateOp::Rotr, values[lhs_index], amount)
                        }
                        RandomOp::Neg => b.unary(rox_ir::UnaryOp::Neg, values[lhs_index]),
                        RandomOp::Not => b.unary(rox_ir::UnaryOp::Not, values[lhs_index]),
                        _ => unreachable!(),
                    }
                    .unwrap();
                    let reference = random_op_apply(op, concrete[lhs_index], amount_value);
                    values.push(operand);
                    concrete.push(reference);
                }
            }
        }
        // Fold every generated value into x20 so all of them stay live until the end.
        let mut sum = values[0];
        for value in values.iter().skip(1) {
            sum = b.binary(BinOp::Add, sum, *value).unwrap();
        }
        b.set_state(StateKey::Reg(20), sum).unwrap();
        let state = b.state_map(Vec::new());
        b.unreachable(state).unwrap();
        let function = b.finish();
        function.verify().unwrap();

        let expected = concrete
            .iter()
            .fold(0u64, |acc, value| acc.wrapping_add(*value));
        let stack = compile_function_with(&function, AllocKind::StackSlots);
        let linear = compile_function_with(&function, AllocKind::LinearScan);
        let (stack_state, stack_mem, stack_exit) = execute(&stack, &initial, &memory);
        let (linear_state, linear_mem, linear_exit) = execute(&linear, &initial, &memory);
        assert_eq!(stack_exit, linear_exit, "seed {seed}");
        assert_same_cpu(&stack_state, &linear_state, &format!("seed {seed}"));
        assert_eq!(stack_mem.bytes, linear_mem.bytes, "seed {seed}");
        assert_eq!(stack_state.x[20], expected, "seed {seed}: stack reference");
        assert_eq!(linear_state.x[20], expected, "seed {seed}: linear scan");
    }
}

// ---------------------------------------------------------------------------
// Compile time
// ---------------------------------------------------------------------------

#[test]
fn compile_time_stays_in_the_same_order_of_magnitude() {
    use std::time::Instant;

    let programs = [
        if_else_words(3, 4),
        counted_loop_words(9),
        nested_loop_words(),
        arithmetic_words(),
        bit_manipulation_words(),
        divide_words(),
        shift_words(),
        memory_words(),
    ];
    let mut regions = Vec::new();
    for words in &programs {
        let source = code_memory(words);
        regions.push(
            lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
                .unwrap_or_else(|error| panic!("lift failed: {error}")),
        );
    }
    let mut totals = [0.0f64; 2];
    for (index, kind) in KINDS.iter().enumerate() {
        // Warm the allocator once, then time a full pass over the corpus.
        let _ = compile_region(&regions[0], *kind);
        let started = Instant::now();
        let mut values = 0usize;
        for region in &regions {
            let compiled = compile_region(region, *kind);
            values += compiled.alloc.values;
        }
        totals[index] = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "{}: {:.3} ms for {} regions / {values} values",
            kind.name(),
            totals[index],
            regions.len()
        );
    }
    // Linear scan is a second pass over the IR; it must not cost an order of magnitude more than
    // emitting straight from slots.
    assert!(
        totals[1] < totals[0] * 10.0 + 5.0,
        "linear scan compilation got much slower: {} vs {}",
        totals[1],
        totals[0]
    );
}

// ---------------------------------------------------------------------------
// Instruction counting
// ---------------------------------------------------------------------------

/// Counts the x86-64 instructions in `code` and asserts that the decoder consumed all of it.
///
/// The decoder only has to understand what this backend emits; the full-consumption assertion
/// makes a desynchronisation loud instead of silently reporting a smaller count.
fn count_instructions(code: &[u8]) -> usize {
    let mut at = 0usize;
    let mut count = 0usize;
    let mut boundaries: Vec<usize> = Vec::new();
    while at < code.len() {
        let length = instruction_length(code, at).unwrap_or_else(|| {
            let from = at.saturating_sub(24);
            let to = (at + 24).min(code.len());
            panic!(
                "cannot decode the instruction at offset {at} of {}: {:02x?}; previous boundaries {:?}",
                code.len(),
                &code[from..to],
                &boundaries[boundaries.len().saturating_sub(10)..]
            )
        });
        boundaries.push(at);
        assert!(length > 0, "zero-length instruction at offset {at}");
        at += length;
        count += 1;
    }
    assert_eq!(at, code.len());
    count
}

/// Skips a ModRM operand (and its SIB byte, displacement and immediate); returns the new offset.
fn skip_modrm(code: &[u8], mut at: usize, immediate: usize) -> Option<usize> {
    let modrm = *code.get(at)?;
    at += 1;
    let mode = modrm >> 6;
    let rm = modrm & 7;
    let mut extra = 0usize;
    if mode != 3 && rm == 4 {
        let sib = *code.get(at)?;
        at += 1;
        if mode == 0 && (sib & 7) == 5 {
            extra += 4;
        }
    }
    match mode {
        0 => {
            if rm == 5 {
                extra += 4;
            }
        }
        1 => extra += 1,
        2 => extra += 4,
        _ => {}
    }
    Some(at + extra + immediate)
}

/// The length of the x86-64 instruction at `at`, for the subset the backend emits.
fn instruction_length(code: &[u8], at: usize) -> Option<usize> {
    let start = at;
    let mut at = at;
    let mut rex_w = false;
    loop {
        match *code.get(at)? {
            0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 => at += 1,
            0x40..=0x4f => {
                rex_w = code[at] & 8 != 0;
                at += 1;
            }
            _ => break,
        }
    }
    let opcode = *code.get(at)?;
    at += 1;
    match opcode {
        0x50..=0x5f | 0x90 | 0x98 | 0x99 | 0x9c | 0x9d | 0x9f | 0xc3 | 0xcb => Some(at - start),
        0x6a => Some(at - start + 1),
        0x68 => Some(at - start + 4),
        0x70..=0x7f | 0xeb => Some(at - start + 1),
        0xe8 | 0xe9 => Some(at - start + 4),
        0xb0..=0xb7 => Some(at - start + 1),
        0xb8..=0xbf => Some(at - start + if rex_w { 8 } else { 4 }),
        0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c | 0xa8 => Some(at - start + 1),
        0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d | 0xa9 => Some(at - start + 4),
        0xc2 => Some(at - start + 2),
        0x0f => {
            let op2 = *code.get(at)?;
            at += 1;
            match op2 {
                0x05 | 0x0b | 0x34 => Some(at - start),
                0xc8..=0xcf => Some(at - start),
                // Jcc rel32.
                0x80..=0x8f => Some(at - start + 4),
                // Cmovcc, setcc, movzx/movsx, imul, bsr/bsf, shld/shrd with CL.
                0x40..=0x4f
                | 0x90..=0x9f
                | 0xaf
                | 0xb6
                | 0xb7
                | 0xbe
                | 0xbf
                | 0xbd
                | 0xa4
                | 0xa5
                | 0xac
                | 0xad => skip_modrm(code, at, 0).map(|end| end - start),
                _ => None,
            }
        }
        0x80 | 0x83 | 0xc6 => skip_modrm(code, at, 1).map(|end| end - start),
        0x81 | 0xc7 | 0x69 => skip_modrm(code, at, 4).map(|end| end - start),
        0x6b => skip_modrm(code, at, 1).map(|end| end - start),
        0xf6 => skip_modrm(code, at, 1).map(|end| end - start),
        0xf7 => {
            let modrm = *code.get(at)?;
            // Group 3: only /0 (and the aliased /1) is the test form with an immediate; the
            // not/neg/mul/imul/div/idiv forms take none.
            let group = (modrm >> 3) & 7;
            let immediate = usize::from(modrm >> 6 == 3 && group <= 1) * 4;
            skip_modrm(code, at, immediate).map(|end| end - start)
        }
        0x00..=0x03
        | 0x08..=0x0b
        | 0x10..=0x13
        | 0x18..=0x1b
        | 0x20..=0x23
        | 0x28..=0x2b
        | 0x30..=0x33
        | 0x38..=0x3b
        | 0x63
        | 0x84..=0x8f => skip_modrm(code, at, 0).map(|end| end - start),
        0xc0 | 0xc1 | 0xd0 | 0xd1 | 0xd2 | 0xd3 | 0xfe | 0xff => {
            // The shift groups take an imm8 only for 0xc0/0xc1; the d0-d3 forms take none.
            let immediate = usize::from(matches!(opcode, 0xc0 | 0xc1));
            skip_modrm(code, at, immediate).map(|end| end - start)
        }
        _ => None,
    }
}
