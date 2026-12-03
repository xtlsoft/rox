//! Direct chaining of indirect exits between compiled T2 regions.
//!
//! A BR/BLR/RET exit computes its architectural target from `CpuState`. With a
//! [DispatchTable] configured, the generated exit also hashes that target into a 64 Ki-slot,
//! direct-mapped table, checks the **full 64-bit PC** tag, and jumps straight into the target
//! region's body prologue on a hit. A miss returns the computed target to the dispatcher, which
//! compiles it and retries (the next visit hits). These tests pin down:
//!
//! * BR, BLR and RET chains hit compiled target bodies and return the target region's exit;
//! * nested calls/returns chain through several bodies inside one dispatcher call;
//! * a target compiled *after* the branch is a miss then a hit;
//! * clearing/rebinding the table drops every chain, and live code stays bound to the table whose
//!   base it embedded;
//! * the kill switch (a configuration without a table) keeps the old indirect-exit contract;
//! * a full dispatcher run against rox-interp matches x0..x30, SP, V, NZCV and the data page;
//! * the probe's exact tag check survives a hash collision.

mod common;

use std::collections::{HashMap, HashSet};

use common::*;
use rox_a64::Persona;
use rox_mem::FlatMemory;
use rox_state::CpuState;
use rox_t2::backend::{
    BackendConfig, BackendError, CompiledExit, CompiledFunction, CompiledRunner, DispatchTable,
    Exit, ExitReason, chain_index, compile_function,
};
use rox_t2::lifter::{ExitKind, LiftedRegion, RegionConfig, lift_region};

// ---------------------------------------------------------------------------
// The CLI's region wrapper and exit policy, factored out for the tests
// ---------------------------------------------------------------------------

/// One compiled region plus the metadata its dispatcher needs.
struct Region {
    runner: CompiledRunner,
    exits: Vec<CompiledExit>,
    /// Guest PC of the terminator for exits with no target at all (`BLR x30`), keyed by block.
    no_pc_source: HashMap<u32, u64>,
}

/// What the dispatcher does after one region returns.
enum Action {
    Continue,
    Indirect,
    FallbackPc(u64),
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

    fn run(&self, state: &mut CpuState, mem: &mut FlatMemory) -> Exit {
        self.runner.run(state, &mut mem.bytes)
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
            ExitReason::Indirect => Action::Indirect,
            ExitReason::Halt => Action::Halt,
            ExitReason::Syscall => panic!("unexpected syscall exit in a chaining test"),
        }
    }
}

/// Lifts and compiles the region at `pc` with the given table (or without chaining) and tag.
fn compile_at(
    words: &[u32],
    pc: u64,
    table: Option<&DispatchTable>,
    region_id: u32,
) -> (LiftedRegion, CompiledFunction) {
    let mem = code_memory(words);
    let lifted = lift_region(&mem, pc, Persona::BASELINE, RegionConfig::default())
        .unwrap_or_else(|error| panic!("lift at {pc:#x}: {error}"));
    let mut config = BackendConfig::from_lifted_region(&lifted);
    config.set_region_id(region_id);
    if let Some(table) = table {
        config.set_chain_table(table);
    }
    let compiled = compile_function(&lifted.function, &config)
        .unwrap_or_else(|error| panic!("compile at {pc:#x}: {error}"));
    (lifted, compiled)
}

fn runner(compiled: &CompiledFunction) -> CompiledRunner {
    CompiledRunner::new(compiled).unwrap_or_else(|error| panic!("executable memory: {error}"))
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

/// The exit encoding carries the region tag without changing the low 32 bits of region 0.
#[test]
fn the_exit_encoding_carries_the_region_tag() {
    let exit = Exit {
        reason: ExitReason::Indirect,
        site: 7,
        region: 0x1234_5678,
    };
    assert_eq!(Exit::decode(exit.encode()), exit);
    assert_eq!(
        exit.encode() & 0xffff_ffff,
        (7 << 8) | 3,
        "the version-2 low half is unchanged"
    );
    let untagged = Exit {
        reason: ExitReason::Indirect,
        site: 7,
        region: 0,
    };
    assert_eq!(untagged.encode(), (7 << 8) | 3);
}

/// The table keys on the full 64-bit PC, not a truncated or hashed form.
#[test]
fn the_table_tag_is_the_full_pc() {
    let mut table = DispatchTable::new();
    let high = 0x0000_0001_2345_6789u64;
    table.publish(high, 0xdead_beef);
    assert_eq!(table.entry(high), Some(0xdead_beef));
    assert_eq!(
        table.entry(high & 0xffff_ffff),
        None,
        "the low word of the PC is a different tag"
    );
    assert_eq!(table.entries(), 1);
}

// ---------------------------------------------------------------------------
// Single-chain tests
// ---------------------------------------------------------------------------

/// `BR x1` into a region that is already compiled enters its body directly.
#[test]
fn br_chain_enters_the_compiled_target_body() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            // target
            (4, movz(2, 0x42, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let mut table = DispatchTable::new();
    let (_, a_compiled) = compile_at(&words, CODE, Some(&table), 1);
    let (_, b_compiled) = compile_at(&words, CODE + 0x10, Some(&table), 2);
    let a = runner(&a_compiled);
    let b = runner(&b_compiled);
    table.publish(CODE + 0x10, b.chain_entry_address() as u64);

    let mut expected = initial_state(0x71);
    let mut expected_mem = code_memory(&words);
    run_t0(&mut expected, &mut expected_mem, until, 64).unwrap();

    let mut state = initial_state(0x71);
    let mut mem = code_memory(&words);
    let exit = a.run(&mut state, &mut mem.bytes);

    assert_eq!(exit.region, 2, "the BR chained into region 2");
    assert_eq!(exit.reason, ExitReason::Dispatch);
    assert_eq!(exit.site, 0, "region 2's own exit site");
    assert_eq!(state.pc, until);
    assert_eq!(state.x[2], 0x42);
    assert_eq!(table.hits(), 1);
    assert_eq!(table.misses(), 0);
    assert_same_state(&expected, &state, until, until, "BR chain");
    assert_same_memory(&expected_mem, &mem, "BR chain");
}

/// `BLR` into a function whose `RET` chains back into the continuation: two bodies execute
/// inside one `CompiledRunner::run` call, and the returned exit belongs to the last one.
#[test]
fn blr_and_ret_chain_across_a_nested_call() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x20)),
            (1, blr(1)),
            // continuation after the call returns
            (2, movz(4, 0x11, 0, true)),
            (3, b(until as i64 - (CODE as i64 + 0x0c))),
            // callee
            (8, movz(2, 0x22, 0, true)),
            (9, ret(30)),
        ],
        0x100,
    );
    let mut table = DispatchTable::new();
    let (_, main) = compile_at(&words, CODE, Some(&table), 1);
    let (_, callee) = compile_at(&words, CODE + 0x20, Some(&table), 2);
    let (_, cont) = compile_at(&words, CODE + 0x08, Some(&table), 3);
    let main = runner(&main);
    let callee = runner(&callee);
    let cont = runner(&cont);
    table.publish(CODE + 0x20, callee.chain_entry_address() as u64);
    table.publish(CODE + 0x08, cont.chain_entry_address() as u64);

    let mut expected = initial_state(0x72);
    let mut expected_mem = code_memory(&words);
    run_t0(&mut expected, &mut expected_mem, until, 64).unwrap();

    let mut state = initial_state(0x72);
    let mut mem = code_memory(&words);
    let exit = main.run(&mut state, &mut mem.bytes);

    assert_eq!(exit.region, 3, "the last region of the chain returned");
    assert_eq!(exit.reason, ExitReason::Dispatch);
    assert_eq!(state.pc, until);
    assert_eq!(state.x[30], CODE + 8, "the call link survives the chain");
    assert_eq!(state.x[2], 0x22);
    assert_eq!(state.x[4], 0x11);
    assert_eq!(table.hits(), 2, "BLR and RET both chained");
    assert_same_state(&expected, &state, until, until, "BLR/RET chain");
    assert_same_memory(&expected_mem, &mem, "BLR/RET chain");
}

// ---------------------------------------------------------------------------
// Late targets, reset and the kill switch
// ---------------------------------------------------------------------------

/// A branch whose target is not compiled yet misses, then hits after the target is published.
#[test]
fn a_target_compiled_later_misses_then_hits() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            (4, movz(2, 0x42, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let mut table = DispatchTable::new();
    let (_, a_compiled) = compile_at(&words, CODE, Some(&table), 1);
    let a = runner(&a_compiled);

    let mut state = initial_state(0x73);
    let mut mem = code_memory(&words);
    let miss = a.run(&mut state, &mut mem.bytes);
    assert_eq!(miss.reason, ExitReason::Indirect);
    assert_eq!(miss.region, 1);
    assert_eq!(state.pc, CODE + 0x10, "the miss still computed the target");
    assert_eq!(table.hits(), 0);
    assert_eq!(table.misses(), 1, "the generated probe counted the miss");

    // Compile the target only now, with the same table base already baked into region 1.
    let (_, b_compiled) = compile_at(&words, CODE + 0x10, Some(&table), 2);
    let b = runner(&b_compiled);
    table.publish(CODE + 0x10, b.chain_entry_address() as u64);

    let mut state = initial_state(0x73);
    let mut mem = code_memory(&words);
    let hit = a.run(&mut state, &mut mem.bytes);
    assert_eq!(hit.reason, ExitReason::Dispatch);
    assert_eq!(hit.region, 2);
    assert_eq!(state.pc, until);
    assert_eq!(state.x[2], 0x42);
    assert_eq!(table.hits(), 1);
    assert_eq!(table.misses(), 1);
}

/// Clearing the table in place drops every chain; republishing restores it without recompiling.
#[test]
fn clearing_the_table_invalidates_every_chain() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            (4, movz(2, 0x42, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let mut table = DispatchTable::new();
    let (_, a_compiled) = compile_at(&words, CODE, Some(&table), 1);
    let (_, b_compiled) = compile_at(&words, CODE + 0x10, Some(&table), 2);
    let a = runner(&a_compiled);
    let b = runner(&b_compiled);
    table.publish(CODE + 0x10, b.chain_entry_address() as u64);

    let mut state = initial_state(0x74);
    let mut mem = code_memory(&words);
    let hit = a.run(&mut state, &mut mem.bytes);
    assert_eq!(hit.region, 2);
    assert_eq!(table.entries(), 1);
    assert_eq!(table.hits(), 1);

    table.clear();
    assert_eq!(table.entries(), 0);
    assert_eq!(table.hits(), 0);
    assert_eq!(table.misses(), 0);

    let mut state = initial_state(0x74);
    let mut mem = code_memory(&words);
    let miss = a.run(&mut state, &mut mem.bytes);
    assert_eq!(miss.reason, ExitReason::Indirect);
    assert_eq!(miss.region, 1);
    assert_eq!(table.hits(), 0);
    assert_eq!(table.misses(), 1);

    table.publish(CODE + 0x10, b.chain_entry_address() as u64);
    let mut state = initial_state(0x74);
    let mut mem = code_memory(&words);
    let hit = a.run(&mut state, &mut mem.bytes);
    assert_eq!(hit.region, 2);
    assert_eq!(table.hits(), 1);
}

/// Live code probes the table whose base it embedded, not whichever table is current.
#[test]
fn rebinding_to_a_different_table_requires_recompiling() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            (4, movz(2, 0x42, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let mut first = DispatchTable::new();
    let mut second = DispatchTable::new();
    let (_, old_a) = compile_at(&words, CODE, Some(&first), 1);
    let (_, old_b) = compile_at(&words, CODE + 0x10, Some(&first), 2);
    let (_, new_a) = compile_at(&words, CODE, Some(&second), 3);
    let (_, new_b) = compile_at(&words, CODE + 0x10, Some(&second), 4);
    let old_a = runner(&old_a);
    let old_b = runner(&old_b);
    let new_a = runner(&new_a);
    let new_b = runner(&new_b);

    // The second table has the target, but old_a embeds the first table's base.
    second.publish(CODE + 0x10, new_b.chain_entry_address() as u64);
    let mut state = initial_state(0x75);
    let mut mem = code_memory(&words);
    let exit = old_a.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Indirect, "bound to the old table");
    assert_eq!(first.hits(), 0);
    assert_eq!(second.hits(), 0);

    // Republish into the first table: the old code now hits.
    first.publish(CODE + 0x10, old_b.chain_entry_address() as u64);
    let mut state = initial_state(0x75);
    let mut mem = code_memory(&words);
    let exit = old_a.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.region, 2);
    assert_eq!(first.hits(), 1);
    assert_eq!(second.hits(), 0);

    // Code compiled against the new table hits its own entry.
    let mut state = initial_state(0x75);
    let mut mem = code_memory(&words);
    let exit = new_a.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.region, 4);
    assert_eq!(second.hits(), 1);
}

/// Without a table the generated code keeps the version-2 contract: compute, write state.pc and
/// return, so the dispatcher can compile the target and retry.
#[test]
fn the_kill_switch_keeps_the_plain_indirect_exit() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            (4, movz(2, 0x42, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let (_, a_compiled) = compile_at(&words, CODE, None, 1);
    let (_, b_compiled) = compile_at(&words, CODE + 0x10, None, 2);
    let a = runner(&a_compiled);
    let b = runner(&b_compiled);

    let mut expected = initial_state(0x76);
    let mut expected_mem = code_memory(&words);
    run_t0(&mut expected, &mut expected_mem, until, 64).unwrap();

    let mut state = initial_state(0x76);
    let mut mem = code_memory(&words);
    let exit = a.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Indirect);
    assert_eq!(exit.region, 1);
    assert_eq!(state.pc, CODE + 0x10);

    // The dispatcher continues at the computed target and runs the target region separately.
    let exit = b.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Dispatch);
    assert_eq!(exit.region, 2);
    assert_same_state(&expected, &state, until, until, "kill switch");
    assert_same_memory(&expected_mem, &mem, "kill switch");
}

// ---------------------------------------------------------------------------
// Target already occupied by a colliding PC
// ---------------------------------------------------------------------------

/// A colliding slot whose tag is another PC must miss; publishing the real target replaces it.
#[test]
fn a_hash_collision_cannot_misdirect_the_probe() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            (4, movz(2, 0x42, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let target = CODE + 0x10;
    let index = chain_index(target);
    let colliding = (1u64..0x10_0000)
        .step_by(4)
        .find(|pc| *pc != target && chain_index(*pc) == index)
        .expect("a colliding guest PC in the first 1 MiB");

    let mut table = DispatchTable::new();
    let (_, a_compiled) = compile_at(&words, CODE, Some(&table), 1);
    let (_, b_compiled) = compile_at(&words, target, Some(&table), 2);
    let a = runner(&a_compiled);
    let b = runner(&b_compiled);
    // The slot owns a different PC, so the probe's exact tag check must reject it.
    table.publish(colliding, b.chain_entry_address() as u64);

    let mut state = initial_state(0x77);
    let mut mem = code_memory(&words);
    let miss = a.run(&mut state, &mut mem.bytes);
    assert_eq!(miss.reason, ExitReason::Indirect);
    assert_eq!(table.hits(), 0);
    assert_eq!(table.misses(), 1);

    table.publish(target, b.chain_entry_address() as u64);
    let mut state = initial_state(0x77);
    let mut mem = code_memory(&words);
    let hit = a.run(&mut state, &mut mem.bytes);
    assert_eq!(hit.region, 2);
    assert_eq!(table.hits(), 1);
    assert_eq!(state.pc, until);
}

/// A miss republishes a cached target whose slot a colliding PC had replaced, so the next
/// visit chains instead of missing forever.
#[test]
fn a_miss_republishes_a_cached_target_evicted_by_a_collision() {
    let until = CODE + 0x400;
    let words = program(
        &[
            (0, adr(1, 0x10)),
            (1, br(1)),
            (4, movz(2, 0x42, 0, true)),
            (5, b(until as i64 - (CODE as i64 + 0x14))),
        ],
        0x100,
    );
    let target = CODE + 0x10;
    let mut dispatcher = Dispatcher::new(true);
    let mem = code_memory(&words);
    assert!(dispatcher.compile(&mem, target).unwrap());

    // Replace the target's slot with a colliding PC, as a later publication would.
    let index = chain_index(target);
    let colliding = (1u64..0x10_0000)
        .step_by(4)
        .find(|pc| *pc != target && chain_index(*pc) == index)
        .expect("a colliding guest PC");
    let table = dispatcher.table.as_mut().unwrap();
    table.publish(colliding, 0xdead_beef);
    assert_eq!(table.entry(target), None);

    let mut state = initial_state(0x79);
    let mut run_mem = code_memory(&words);
    let first = dispatcher.run(&mut state, &mut run_mem, until).unwrap();
    assert_eq!(first.indirect, 1, "the first BR missed: {first:?}");
    assert_eq!(state.pc, until);
    assert_eq!(
        dispatcher.table.as_ref().unwrap().entry(target),
        Some(
            dispatcher
                .regions
                .get(&target)
                .unwrap()
                .runner
                .chain_entry_address() as u64
        ),
        "the miss republished the cached target"
    );

    let mut state = initial_state(0x79);
    let mut run_mem = code_memory(&words);
    let second = dispatcher.run(&mut state, &mut run_mem, until).unwrap();
    assert_eq!(second.chain_hits, 1, "the retry chained: {second:?}");
    assert_eq!(second.indirect, 0, "no second miss: {second:?}");
}

// ---------------------------------------------------------------------------
// Full dispatcher differential against rox-interp
// ---------------------------------------------------------------------------

/// One dispatcher run's counters.
#[derive(Debug, Default)]
struct Dispatched {
    runs: u64,
    t0_steps: u64,
    indirect: u64,
    chain_hits: u64,
}

/// A dispatcher that mirrors the CLI: per-PC region cache, region-tagged exits, optional chaining,
/// T0 fallback for refused entries and no-target exits.
struct Dispatcher {
    table: Option<DispatchTable>,
    regions: HashMap<u64, Region>,
    by_id: HashMap<u32, u64>,
    refused: HashSet<u64>,
    next_id: u32,
}

impl Dispatcher {
    fn new(chain: bool) -> Dispatcher {
        Dispatcher {
            table: chain.then(DispatchTable::new),
            regions: HashMap::new(),
            by_id: HashMap::new(),
            refused: HashSet::new(),
            next_id: 1,
        }
    }

    fn compile(&mut self, mem: &FlatMemory, pc: u64) -> Result<bool, String> {
        let lifted = match lift_region(mem, pc, Persona::BASELINE, RegionConfig::default()) {
            Ok(lifted) => lifted,
            Err(_) => {
                self.refused.insert(pc);
                return Ok(false);
            }
        };
        let id = self.next_id;
        self.next_id += 1;
        let mut config = BackendConfig::from_lifted_region(&lifted);
        config.set_region_id(id);
        if let Some(table) = self.table.as_ref() {
            config.set_chain_table(table);
        }
        match compile_function(&lifted.function, &config) {
            Ok(compiled) => {
                let region = Region::new(&lifted, compiled).map_err(|e| e.to_string())?;
                let entry = region.runner.chain_entry_address() as u64;
                self.regions.insert(pc, region);
                self.by_id.insert(id, pc);
                if let Some(table) = self.table.as_mut() {
                    table.publish(pc, entry);
                }
                Ok(true)
            }
            Err(BackendError::Unsupported(_)) => {
                self.refused.insert(pc);
                Ok(false)
            }
            Err(error) => Err(format!("compile at {pc:#x}: {error}")),
        }
    }

    fn run(
        &mut self,
        state: &mut CpuState,
        mem: &mut FlatMemory,
        until_pc: u64,
    ) -> Result<Dispatched, String> {
        let mut out = Dispatched::default();
        let mut rounds = 0usize;
        while state.pc != until_pc {
            rounds += 1;
            if rounds > 100_000 {
                return Err(format!(
                    "dispatcher did not reach {until_pc:#x} (pc {:#x})",
                    state.pc
                ));
            }
            let pc = state.pc;
            if self.regions.contains_key(&pc) {
                let exit = self.regions[&pc].run(state, mem);
                let exit_pc = *self
                    .by_id
                    .get(&exit.region)
                    .ok_or_else(|| format!("exit from unknown region {}", exit.region))?;
                let Some(exit_region) = self.regions.get(&exit_pc) else {
                    return Err(format!("exit region {} is not cached", exit.region));
                };
                out.runs += 1;
                match exit_region.classify(exit) {
                    Action::Continue => {}
                    Action::Indirect => {
                        out.indirect += 1;
                        // Mirror the CLI: if the target is cached but its slot was replaced by a
                        // colliding PC, put it back so the next visit chains.
                        if let Some(target) = self.regions.get(&state.pc)
                            && let Some(table) = self.table.as_mut()
                        {
                            table.publish(state.pc, target.runner.chain_entry_address() as u64);
                        }
                    }
                    Action::Halt => break,
                    Action::FallbackPc(source) => {
                        out.t0_steps += 1;
                        state.pc = source;
                        rox_interp::step(state, mem)
                            .map_err(|trap| format!("T0 step at {source:#x}: {trap:?}"))?;
                    }
                }
                continue;
            }
            if self.refused.contains(&pc) {
                out.t0_steps += 1;
                rox_interp::step(state, mem)
                    .map_err(|trap| format!("T0 step at {pc:#x}: {trap:?}"))?;
                continue;
            }
            if !self.compile(mem, pc)? {
                out.t0_steps += 1;
                rox_interp::step(state, mem)
                    .map_err(|trap| format!("T0 step at {pc:#x}: {trap:?}"))?;
            }
        }
        out.chain_hits = self.table.as_ref().map(DispatchTable::hits).unwrap_or(0);
        Ok(out)
    }
}

/// A nested-call program with stack traffic and data-page stores: direct BL calls, an indirect
/// BLR, three RETs into different continuation regions, and a BR into a tail region.
fn calls_program() -> Vec<u32> {
    let until = CODE + 0x400;
    program(
        &[
            (0, adr(8, 0x80)),
            (1, bl(0x3c)),
            // The first call has returned; call func1 again through x1 so its body is a chain hit.
            (2, adr(1, 0x38)),
            (3, blr(1)),
            (4, movz(5, 0x77, 0, true)),
            (5, adr(6, 0x4c)),
            (6, br(6)),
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
            (26, ldst_unsigned(9, 20, 8, 0, false, false, true)),
            (27, ldst_unsigned(10, 20, 8, 0, true, false, true)),
            (28, b(until as i64 - (CODE as i64 + 0x70))),
            // func3
            (32, movz(0, 0x99, 0, true)),
            (33, ldst_unsigned(0, 20, 8, 8, false, false, true)),
            (34, ret(30)),
        ],
        0x100,
    )
}

#[test]
fn chained_dispatch_matches_t0_through_calls_and_memory() {
    let words = calls_program();
    let until = CODE + 0x400;

    let mut expected = initial_state(0x78);
    let mut expected_mem = code_memory(&words);
    run_t0(&mut expected, &mut expected_mem, until, 4096).unwrap();

    let mut state = initial_state(0x78);
    let mut mem = code_memory(&words);
    let mut dispatcher = Dispatcher::new(true);
    let stats = dispatcher.run(&mut state, &mut mem, until).unwrap();

    assert_same_state(&expected, &state, until, until, "chained calls");
    assert_same_memory(&expected_mem, &mem, "chained calls");
    assert_eq!(stats.t0_steps, 0, "{stats:?}");
    assert!(stats.chain_hits > 0, "no indirect exit chained: {stats:?}");
    // The second BLR, the second call's BLR-to-func3, the RETs into continuations that the
    // first call compiled, and the BR into the tail region all chain.
    assert!(
        stats.chain_hits >= 4,
        "expected several chained exits: {stats:?}"
    );
    assert!(
        stats.chain_hits + stats.indirect > 0,
        "every indirect exit is either a hit or a miss: {stats:?}"
    );
    // The data-page stores of func3 and tail are visible in both engines.
    assert_eq!(
        &mem.bytes[DATA as usize..DATA as usize + 8],
        &0x5bu64.to_le_bytes()
    );
    assert_eq!(
        &mem.bytes[DATA as usize + 8..DATA as usize + 16],
        &0x99u64.to_le_bytes()
    );

    // The same program without chaining must be equally exact, with no hits.
    let mut plain = Dispatcher::new(false);
    let mut plain_state = initial_state(0x78);
    let mut plain_mem = code_memory(&words);
    let plain_stats = plain.run(&mut plain_state, &mut plain_mem, until).unwrap();
    assert_eq!(plain_stats.chain_hits, 0);
    assert!(plain_stats.indirect > 0, "{plain_stats:?}");
    assert_same_state(&expected, &plain_state, until, until, "plain calls");
    assert_same_memory(&expected_mem, &plain_mem, "plain calls");
}
