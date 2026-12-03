//! Indirect-branch exits: BR/BLR/RET compute their architectural target at the region exit.
//!
//! The region compiler ends a region at a BR, a BLR or a RET. Those exits have no statically
//! bound PC, but they do have an architectural one: the value of Rn at the exit (x30 for the
//! common RET). These tests pin the contract down end to end:
//!
//! * the exit record reports [ExitReason::Indirect] and the register the target came from, and
//!   the generated code writes that register's value to `state.pc`;
//! * a dispatcher that follows the exit never re-executes the branch under T0, so a BR/BLR/RET
//!   costs no T0 step and the target becomes an ordinary region cache key;
//! * the computed target is exact against rox-interp (T0) for x0..x30, SP, NZCV and PC, through
//!   nested calls, an indirect call through a register, and a return into a region that starts
//!   at a different PC;
//! * the two genuinely unknown cases still fall back: `BLR x30` (the link write destroys the
//!   target) keeps a no-target exit, and a branch to a PC that T2 cannot lift falls back to T0
//!   for that *target instruction*, not for the branch.

mod common;

use std::collections::{HashMap, HashSet};

use common::*;
use rox_a64::Persona;
use rox_mem::FlatMemory;
use rox_state::CpuState;
use rox_t2::backend::{
    BackendConfig, BackendError, CompiledExit, CompiledFunction, CompiledRunner, EXIT_ABI_VERSION,
    Exit, ExitBinding, ExitReason, ExitTarget, compile_function,
};
use rox_t2::lifter::{ExitKind, LiftedRegion, RegionConfig, lift_region};

// ---------------------------------------------------------------------------
// A dispatcher that models the CLI's T2 loop exactly
// ---------------------------------------------------------------------------

/// One compiled region plus the metadata the dispatcher needs.
struct Region {
    runner: CompiledRunner,
    exits: Vec<CompiledExit>,
    /// Guest PC of the terminator for exits with no target at all (`BLR x30`), keyed by block.
    no_pc_source: HashMap<u32, u64>,
}

/// What the dispatcher does after one region returns.
enum Action {
    /// `state.pc` is already the next guest PC (a bound PC, or a computed indirect target).
    Continue,
    /// The computed-target BR/BLR/RET exit.
    Indirect,
    /// Finish a no-target exit by executing its terminator in T0 at this PC.
    FallbackPc(u64),
    /// The guest halted.
    Halt,
}

impl Region {
    fn new(lifted: &LiftedRegion, compiled: CompiledFunction) -> Result<Self, BackendError> {
        let runner = CompiledRunner::new(&compiled)?;
        let mut no_pc_source = HashMap::new();
        for exit in &lifted.exits {
            if exit.block.is_some() || exit.pc.is_some() || exit.target_reg.is_some() {
                continue;
            }
            if !matches!(exit.kind, ExitKind::Indirect | ExitKind::Return) {
                continue;
            }
            if let Some(block) = lifted.blocks.iter().find(|block| block.block == exit.from) {
                let last = block.instruction_count.saturating_sub(1) as u64;
                no_pc_source.insert(exit.from.raw(), block.pc.wrapping_add(last * 4));
            }
        }
        Ok(Region {
            runner,
            exits: compiled.exits,
            no_pc_source,
        })
    }

    fn classify(&self, exit: Exit) -> Action {
        let site = &self.exits[exit.site as usize];
        match exit.reason {
            ExitReason::Dispatch => {
                if site.pc.is_some() {
                    Action::Continue
                } else {
                    let source = *self
                        .no_pc_source
                        .get(&site.block.raw())
                        .unwrap_or_else(|| panic!("no dynamic source for block {}", site.block));
                    Action::FallbackPc(source)
                }
            }
            ExitReason::Indirect => {
                assert!(
                    site.target_reg.is_some(),
                    "an indirect exit must name its target register"
                );
                Action::Indirect
            }
            ExitReason::Halt => Action::Halt,
            ExitReason::Syscall => panic!("unexpected syscall exit in an indirect-branch test"),
        }
    }
}

/// One dispatcher run's counters, mirroring the CLI's T2Stats for the paths under test.
#[derive(Debug, Default)]
struct Dispatched {
    /// Region entry PCs that were lifted, in order (the cache keys).
    lifted: Vec<u64>,
    /// Entry PCs the lifter or the backend refused.
    refused: Vec<u64>,
    /// T0 fallback instructions.
    t0_steps: u64,
    /// BR/BLR/RET exits continued from a computed target with no T0 step.
    indirect_exits: u64,
    /// No-target exits finished by one T0 step.
    no_pc_exits: u64,
}

/// Lifts, compiles and runs regions until the guest reaches `until_pc`, applying the CLI's exit
/// policy: a computed target is continued at `state.pc`, a no-target exit steps T0 once, and a
/// PC whose region is refused steps T0 once and is remembered.
fn dispatch(
    state: &mut CpuState,
    mem: &mut FlatMemory,
    until_pc: u64,
) -> Result<Dispatched, String> {
    let persona = Persona::BASELINE;
    let mut regions: HashMap<u64, Region> = HashMap::new();
    let mut refused: HashSet<u64> = HashSet::new();
    let mut out = Dispatched::default();
    let mut rounds = 0usize;
    while state.pc != until_pc {
        rounds += 1;
        if rounds > 4096 {
            return Err(format!(
                "dispatcher did not reach {until_pc:#x} in 4096 rounds (pc {:#x})",
                state.pc
            ));
        }
        let pc = state.pc;
        if let Some(region) = regions.get(&pc) {
            let exit = region.runner.run(state, &mut mem.bytes);
            match region.classify(exit) {
                Action::Continue => {}
                Action::Indirect => out.indirect_exits += 1,
                Action::Halt => return Ok(out),
                Action::FallbackPc(source) => {
                    out.no_pc_exits += 1;
                    out.t0_steps += 1;
                    state.pc = source;
                    step_t0(state, mem)?;
                }
            }
            continue;
        }
        if refused.contains(&pc) {
            out.t0_steps += 1;
            step_t0(state, mem)?;
            continue;
        }
        let lifted = match lift_region(mem, pc, persona, RegionConfig::default()) {
            Ok(lifted) => lifted,
            Err(_) => {
                refused.insert(pc);
                out.refused.push(pc);
                out.t0_steps += 1;
                step_t0(state, mem)?;
                continue;
            }
        };
        let config = BackendConfig::from_lifted_region(&lifted);
        match compile_function(&lifted.function, &config) {
            Ok(compiled) => {
                let region = Region::new(&lifted, compiled).map_err(|error| error.to_string())?;
                out.lifted.push(pc);
                regions.insert(pc, region);
            }
            Err(BackendError::Unsupported(_)) => {
                refused.insert(pc);
                out.refused.push(pc);
                out.t0_steps += 1;
                step_t0(state, mem)?;
            }
            Err(error) => return Err(format!("T2 compile at {pc:#x}: {error}")),
        }
    }
    Ok(out)
}

fn step_t0(state: &mut CpuState, mem: &mut FlatMemory) -> Result<(), String> {
    rox_interp::step(state, mem).map_err(|trap| format!("T0 step at {:#x}: {trap:?}", state.pc))
}

/// Runs the interpreter until the guest reaches `until_pc`.
fn run_t0(
    state: &mut CpuState,
    mem: &mut FlatMemory,
    until_pc: u64,
    limit: usize,
) -> Result<(), String> {
    let mut steps = 0usize;
    while state.pc != until_pc {
        if steps >= limit {
            return Err(format!(
                "interpreter did not reach {until_pc:#x} in {limit} steps (pc {:#x})",
                state.pc
            ));
        }
        rox_interp::step(state, mem).map_err(|trap| {
            format!(
                "interpreter trap at step {steps} (pc={:#x}): {trap:?}",
                state.pc
            )
        })?;
        steps += 1;
    }
    Ok(())
}

/// The instruction words of a program, placed at explicit word indices inside a NOP-filled page.
fn program(entries: &[(usize, u32)], words: usize) -> Vec<u32> {
    let mut code = vec![NOP; words];
    for (index, word) in entries {
        code[*index] = *word;
    }
    code
}

/// Compiles the region lifted at `pc` with the dispatcher's configuration.
fn compile_at(words: &[u32], pc: u64) -> (LiftedRegion, CompiledFunction) {
    let mem = code_memory(words);
    let lifted = lift_region(&mem, pc, Persona::BASELINE, RegionConfig::default())
        .unwrap_or_else(|error| panic!("lift at {pc:#x}: {error}"));
    let config = BackendConfig::from_lifted_region(&lifted);
    let compiled = compile_function(&lifted.function, &config)
        .unwrap_or_else(|error| panic!("compile at {pc:#x}: {error}"));
    (lifted, compiled)
}

// ---------------------------------------------------------------------------
// Exit contract per terminator
// ---------------------------------------------------------------------------

/// `BR x2` exits with the architectural x2 as its target and writes it to `state.pc`.
#[test]
fn br_exit_reports_and_writes_the_architectural_target() {
    let words = vec![movz(1, 0x1234, 0, true), br(2)];
    let (_, compiled) = compile_at(&words, CODE);
    assert_eq!(compiled.exits.len(), 1);
    let site = compiled.exits[0];
    assert_eq!(site.reason, ExitReason::Indirect);
    assert_eq!(site.target_reg, Some(2));
    assert_eq!(site.pc, None);

    let runner = CompiledRunner::new(&compiled).unwrap();
    let mut state = initial_state(0x51);
    let mut expected = state;
    let mut mem = code_memory(&words);
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Indirect);
    assert_eq!(exit.site, 0);
    assert_eq!(
        state.pc, expected.x[2],
        "BR must target the architectural x2"
    );
    expected.x[1] = 0x1234;
    expected.pc = state.pc;
    assert_same_state(&expected, &state, expected.pc, state.pc, "br");
}

/// `BLR x1` writes the link register (pc + 4) *and* reports x1 as the target.
#[test]
fn blr_exit_writes_the_link_and_reports_the_target() {
    let target = CODE + 0x10;
    let words = program(&[(0, adr(1, 0x10)), (1, blr(1)), (4, ret(30))], 8);
    let (_, compiled) = compile_at(&words, CODE);
    let site = compiled.exits[0];
    assert_eq!(site.reason, ExitReason::Indirect);
    assert_eq!(site.target_reg, Some(1));

    let runner = CompiledRunner::new(&compiled).unwrap();
    let mut state = initial_state(0x52);
    let mut mem = code_memory(&words);
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Indirect);
    assert_eq!(state.pc, target);
    assert_eq!(state.x[1], target, "the indirect register holds the target");
    assert_eq!(state.x[30], CODE + 8, "BLR links to the next instruction");
}

/// `BLR x30` cannot report a target: the link write overwrites the only copy of it.
#[test]
fn blr_x30_keeps_a_no_target_exit() {
    let words = vec![blr(30)];
    let (lifted, compiled) = compile_at(&words, CODE);
    assert_eq!(lifted.exits.len(), 1);
    assert_eq!(lifted.exits[0].target_reg, None);
    let site = compiled.exits[0];
    assert_eq!(site.reason, ExitReason::Dispatch);
    assert_eq!(site.target_reg, None);
    assert_eq!(site.pc, None);

    let runner = CompiledRunner::new(&compiled).unwrap();
    let mut state = initial_state(0x53);
    state.x[30] = CODE + 0x40;
    let mut mem = code_memory(&words);
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Dispatch);
    assert_eq!(
        state.pc, CODE,
        "a no-target exit must leave state.pc for the dispatcher's T0 fallback"
    );
    assert_eq!(state.x[30], CODE + 4, "the link is still written");
}

/// RET reads the register it names: x30 for `RET`, and any GPR for `RET xN`.
#[test]
fn ret_exits_read_the_named_register() {
    for (reg, link) in [(30u32, 0x1010u64), (5, 0x1020)] {
        let words = vec![ret(reg)];
        let (built, compiled) = compile_at(&words, CODE);
        assert_eq!(built.exits[0].kind, ExitKind::Return);
        assert_eq!(built.exits[0].target_reg, Some(reg as u8));
        let site = compiled.exits[0];
        assert_eq!(site.reason, ExitReason::Indirect);
        assert_eq!(site.target_reg, Some(reg as u8));

        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = initial_state(0x54);
        for value in state.x.iter_mut() {
            *value = 0;
        }
        state.x[reg as usize] = link;
        let mut mem = code_memory(&words);
        let exit = runner.run(&mut state, &mut mem.bytes);
        assert_eq!(exit.reason, ExitReason::Indirect);
        assert_eq!(state.pc, link, "RET x{reg} must target x{reg}");
    }
}

/// The exit ABI version and the encoding of the new reason are pinned.
#[test]
fn the_exit_encoding_is_versioned() {
    assert_eq!(EXIT_ABI_VERSION, 4);
    assert_eq!(
        Exit::decode((7 << 8) | 3),
        Exit {
            reason: ExitReason::Indirect,
            site: 7,
            region: 0,
        }
    );
    assert_eq!(ExitReason::Indirect.as_u64(), 3);
    assert_eq!(ExitReason::from_raw(3), Some(ExitReason::Indirect));
    // A v1 decoder sees an unknown reason as Dispatch, which is the safe (slower) fallback.
    assert_eq!(ExitReason::from_raw(4), None);
}

/// The binding contract is enforced: a register target and the Indirect reason imply each other.
#[test]
fn the_exit_binding_rejects_inconsistent_targets() {
    let words = vec![exit_branch()];
    let (lifted, _) = compile_at(&words, CODE);
    let pad = lifted.exits[0].block.expect("a branch exit has a pad");
    let function = &lifted.function;

    let cases = [
        // Indirect with no register at all.
        BackendConfig::new().with_exit(pad, ExitReason::Indirect, None),
        // A constant PC with the Indirect reason.
        BackendConfig::new().with_exit(pad, ExitReason::Indirect, Some(CODE + 8)),
        // A register target with a reason that promises something else.
        BackendConfig {
            exits: vec![ExitBinding {
                block: pad,
                reason: ExitReason::Dispatch,
                target: Some(ExitTarget::Register(7)),
            }],
            alloc: Default::default(),
            region_id: 0,
            chain_table: None,
            chain_direct: false,
            identity_base: false,
            zero_z_upper: true,
            memory_guard: None,
        },
        // x31 is SP, not a GPR.
        BackendConfig::new().with_indirect(pad, 31),
    ];
    for config in cases {
        match compile_function(function, &config) {
            Err(BackendError::InvalidExitBinding(_)) => {}
            other => panic!("expected InvalidExitBinding, got {other:?}"),
        }
    }

    // The consistent form compiles and reports the register it read.
    let compiled = compile_function(function, &BackendConfig::new().with_indirect(pad, 7)).unwrap();
    assert_eq!(compiled.exits[0].reason, ExitReason::Indirect);
    assert_eq!(compiled.exits[0].target_reg, Some(7));
    assert_eq!(compiled.exits[0].pc, None);
    // The historical constant-PC constructors keep working.
    assert_eq!(
        ExitBinding::new(pad, ExitReason::Syscall, Some(0xfeed)).pc(),
        Some(0xfeed)
    );
    assert_eq!(
        ExitBinding::indirect(pad, 3).target_reg(),
        Some(3),
        "a register binding exposes its register"
    );
}

// ---------------------------------------------------------------------------
// Dispatcher-level differential tests against rox-interp
// ---------------------------------------------------------------------------

/// A nested-call program that exercises every indirect exit shape.
///
/// ```text
/// 0x1000 main:      ADR x8, func3; BL func1
/// 0x1008 after:     MOVZ x5, #0x77; ADR x6, tail; BR x6
/// 0x1040 func1:     STP x29, x30, [sp, #-16]!; BL func2; LDP x29, x30, [sp], #16; RET
/// 0x1050 func2:     STP x29, x30, [sp, #-16]!; BLR x8; LDP x29, x30, [sp], #16; RET
/// 0x1060 tail:      MOVZ x9, #0x5a; ADD x9, x9, #1; B exit
/// 0x1080 func3:     MOVZ x0, #0x99; RET
/// ```
///
/// Every return lands in a region that starts at a different PC, and the BR jumps out of the
/// main region into `tail`. Nothing here needs a T0 step, and the whole run must match T0.
fn calls_program() -> Vec<u32> {
    let until = CODE + 0x400;
    program(
        &[
            (0, adr(8, 0x80)),
            (1, bl(0x3c)),
            (2, movz(5, 0x77, 0, true)),
            (3, adr(6, 0x54)),
            (4, br(6)),
            // func1
            (16, ldst_pair(29, 30, 31, 8, -16, false, 2)),
            (17, bl(0xc)),
            (18, ldst_pair(29, 30, 31, 8, 16, true, 1)),
            (19, ret(30)),
            // func2
            (20, ldst_pair(29, 30, 31, 8, -16, false, 2)),
            (21, blr(8)),
            (22, ldst_pair(29, 30, 31, 8, 16, true, 1)),
            (23, ret(30)),
            // tail
            (24, movz(9, 0x5a, 0, true)),
            (25, addsub_imm(9, 9, 1, false, false, false, true)),
            (26, b(until as i64 - (CODE as i64 + 0x68))),
            // func3
            (32, movz(0, 0x99, 0, true)),
            (33, ret(30)),
        ],
        0x100,
    )
}

#[test]
fn nested_calls_and_indirect_branches_chain_without_a_t0_step() {
    let words = calls_program();
    let until = CODE + 0x400;
    let mut mem = code_memory(&words);
    let mut state = initial_state(0x61);

    // Reference: the interpreter runs the same program to the same PC.
    let mut expected_mem = mem.clone();
    let mut expected = state;
    run_t0(&mut expected, &mut expected_mem, until, 4096).unwrap();

    let dispatched = dispatch(&mut state, &mut mem, until).unwrap();
    assert_same_state(&expected, &state, until, until, "calls program");
    assert_same_memory(&expected_mem, &mem, "calls program");

    // No branch, call or return cost a T0 step: every one of them was resolved by T2.
    assert_eq!(dispatched.t0_steps, 0, "{dispatched:?}");
    assert_eq!(dispatched.no_pc_exits, 0, "{dispatched:?}");
    // Five indirect exits: the BLR, the three RETs and the BR.
    assert_eq!(dispatched.indirect_exits, 5, "{dispatched:?}");

    // Each target became its own region cache key, including the callee of the indirect call and
    // the continuation a RET returned to.
    let lifted = &dispatched.lifted;
    assert_eq!(lifted.len(), 8, "{dispatched:?}");
    for target in [
        CODE + 0x40,
        CODE + 0x50,
        CODE + 0x80,
        CODE + 0x58,
        CODE + 0x48,
    ] {
        assert!(
            lifted.contains(&target),
            "region at {target:#x} was never lifted: {dispatched:?}"
        );
    }
    // The return into main's continuation is a region of its own, not the entry region.
    assert!(lifted.contains(&(CODE + 0x08)), "{dispatched:?}");

    // Spot-check the architectural effects the calls produced.
    assert_eq!(state.x[0], 0x99, "func3's return value");
    assert_eq!(state.x[5], 0x77);
    assert_eq!(state.x[9], 0x5b);
    assert_eq!(state.sp, 0x9000, "the callees balanced the stack");
    assert_eq!(state.x[30], CODE + 8, "main's continuation");
}

/// A branch to a PC that T2 cannot lift falls back to T0 for the target instruction only.
#[test]
fn a_branch_to_an_untranslatable_target_falls_back() {
    // 0x1400 is one past the NOP-filled page: the branch target is a region exit there.
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            // CLS is not lifted by T2 and is executed by T0.
            (4, cls(2, 3, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let mut mem = code_memory(&words);
    let mut state = initial_state(0x62);

    let mut expected_mem = mem.clone();
    let mut expected = state;
    run_t0(&mut expected, &mut expected_mem, until, 64).unwrap();

    let dispatched = dispatch(&mut state, &mut mem, until).unwrap();
    assert_same_state(&expected, &state, until, until, "untranslatable target");
    assert_same_memory(&expected_mem, &mem, "untranslatable target");

    // The branch itself was a computed-target exit, so it did not fall back.
    assert_eq!(dispatched.indirect_exits, 1, "{dispatched:?}");
    assert_eq!(dispatched.no_pc_exits, 0, "{dispatched:?}");
    // Exactly one T0 step, for the untranslatable target instruction.
    assert_eq!(dispatched.t0_steps, 1, "{dispatched:?}");
    assert_eq!(dispatched.refused, vec![CODE + 0x10], "{dispatched:?}");
    // The PC after the refused instruction was lifted again.
    assert_eq!(dispatched.lifted, vec![CODE, CODE + 0x14], "{dispatched:?}");
}

/// `BLR x30` is the one dynamic exit with no target: it costs one T0 step and stays exact.
#[test]
fn blr_x30_falls_back_for_its_single_instruction() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, blr(30)),
            (4, movz(3, 0x21, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let mut mem = code_memory(&words);
    let mut state = initial_state(0x63);
    state.x[30] = CODE + 0x10;

    let mut expected_mem = mem.clone();
    let mut expected = state;
    run_t0(&mut expected, &mut expected_mem, until, 64).unwrap();

    let dispatched = dispatch(&mut state, &mut mem, until).unwrap();
    assert_same_state(&expected, &state, until, until, "blr x30");
    assert_eq!(dispatched.indirect_exits, 0, "{dispatched:?}");
    assert_eq!(dispatched.no_pc_exits, 1, "{dispatched:?}");
    assert_eq!(dispatched.t0_steps, 1, "{dispatched:?}");
    assert_eq!(
        state.x[30],
        CODE + 4,
        "the link write is the architectural one"
    );
    assert_eq!(state.x[3], 0x21);
    assert_eq!(state.pc, until);
}

/// A bounded byte jump table (`cmp; b.ls; ldrb; adr; add sxtb #2; br`) whose base the entry
/// block sets with `adrp/add` becomes an in-region compare chain: the handlers run in the same
/// region (their bound exit is taken, not the indirect one), each matches rox-interp, and a
/// table changed after lifting still leaves through the exact indirect exit.
#[test]
fn bounded_jump_table_dispatches_inside_the_region() {
    let mut words = vec![
        0x9000_0008, // adrp x8, CODE
        0x9104_0108, // add  x8, x8, #0x100
        0x7100_08bf, // cmp  w5, #2
        0x5400_0049, // b.ls +8
        0x1400_00fc, // b    CODE + 0x400
        0x3865_4906, // ldrb w6, [x8, w5, uxtw]
        0x1000_0069, // adr  x9, CODE + 0x24
        0x8b26_8926, // add  x6, x9, w6, sxtb #2
        0xd61f_00c0, // br   x6
        0x9100_0400, // CODE + 0x24: add x0, x0, #1
        0x1400_00f6, // b    CODE + 0x400
        0x9100_0800, // CODE + 0x2c: add x0, x0, #2
        0x1400_00f4, // b    CODE + 0x400
        0x9100_0c00, // CODE + 0x34: add x0, x0, #3
        0x1400_00f2, // b    CODE + 0x400
        0x9100_1000, // CODE + 0x3c: add x0, x0, #4
        0x1400_00f0, // b    CODE + 0x400
    ];
    words.resize(0x100 / 4, NOP);
    words.push(0x0004_0200); // the table at CODE + 0x100: offsets 0, 2, 4 (words)
    let (lifted, compiled) = compile_at(&words, CODE);
    let handlers: Vec<u64> = lifted.blocks.iter().map(|block| block.pc).collect();
    for pc in [CODE + 0x24, CODE + 0x2c, CODE + 0x34] {
        assert!(handlers.contains(&pc), "handler {pc:#x} is a region block");
    }
    let runner = CompiledRunner::new(&compiled).unwrap();
    for (index, table_byte) in [
        (0u64, None),
        (1, None),
        (2, None),
        (3, None),
        (2, Some(6u8)),
    ] {
        let mut mem = code_memory(&words);
        if let Some(byte) = table_byte {
            // Retarget entry 2 at the fourth handler, which the region never saw.
            mem.bytes[(CODE + 0x102) as usize] = byte;
        }
        let mut state = initial_state(0x77);
        state.x[5] = index;
        let mut reference = state;
        let mut reference_mem = mem.clone();
        let exit = runner.run(&mut state, &mut mem.bytes);
        let site = compiled.exits[exit.site as usize];
        if table_byte.is_some() {
            assert_eq!(exit.reason, ExitReason::Indirect, "unknown target leaves");
            assert_eq!(state.pc, CODE + 0x3c, "the computed target");
            run_t0(&mut reference, &mut reference_mem, CODE + 0x3c, 64).unwrap();
        } else {
            assert_eq!(
                site.pc,
                Some(CODE + 0x400),
                "index {index} stays in the region"
            );
            state.pc = CODE + 0x400;
            run_t0(&mut reference, &mut reference_mem, CODE + 0x400, 64).unwrap();
        }
        assert_same_state(&reference, &state, reference.pc, state.pc, "jump table");
    }
}
