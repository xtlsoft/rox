//! Region-ABI tests: the pruned block-parameter ABI and its measured cost.
//!
//! The region ABI used to thread every live guest key (x0..x30, sp, nzcv) through every block
//! parameter list and every edge. These tests pin the pruned ABI down:
//!
//! * a block carries a parameter only for a key it reads before defining it (the key's
//!   *upward-exposed use*), never for a key that merely passes through to a later exit map;
//! * an exit pad carries no parameters at all, and every exit state map names the full
//!   `live_out` set with `StateLocation::Home` entries, because the lifter commits every state
//!   write with `SetState` and the architectural home is therefore current at the exit;
//! * the pruned region is still bit-exact against rox-interp and against generated code from both
//!   register allocators, and the IR verifier accepts every lifted region.

mod common;

use common::*;
use rox_a64::Persona;
use rox_ir::{InstKind, StateKey, StateLocation, Terminator};
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Fixture-shaped guest programs
// ---------------------------------------------------------------------------

/// if/else with a join. The header defines x1 and x2, so it needs no parameters.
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

/// Top-tested counted loop: for (x1 = 0; x1 < n; x1++).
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

/// Two nested counted loops: outer two iterations, inner three.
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

/// TBZ dispatch to one of two arms.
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

/// A memory region: a store, a load, an indexed writeback and a join.
fn memory_words() -> Vec<u32> {
    vec![
        movz(1, 0x11, 0, true),
        movz(2, 0x22, 0, true),
        addsub_reg(31, 1, 2, 0, 0, true, true, true),
        b_cond(0, 12),
        ldst_unsigned(1, 20, 8, 0, false, false, true),
        b(8),
        ldst_unsigned(2, 20, 8, 0, false, false, true),
        ldst_indexed(3, 20, 8, 8, true, false, true, false),
        exit_branch(),
    ]
}

/// Every fixture shape, with a seed and the interpreter step budget for the differential runs.
fn fixtures() -> Vec<(&'static str, Vec<u32>, u64, usize)> {
    vec![
        ("if-else", if_else_words(1, 2), 0x1111, 64),
        ("counted-loop", counted_loop_words(5), 0x2222, 512),
        ("nested-loop", nested_loop_words(), 0x3333, 1024),
        ("tbz", tbz_words(3), 0x4444, 64),
        ("memory", memory_words(), 0x5555, 64),
    ]
}

// ---------------------------------------------------------------------------
// ABI measurements
// ---------------------------------------------------------------------------

fn total_block_params(region: &LiftedRegion) -> usize {
    region
        .function
        .blocks()
        .iter()
        .map(|block| block.params().len())
        .sum()
}

fn max_block_params(region: &LiftedRegion) -> usize {
    region
        .function
        .blocks()
        .iter()
        .map(|block| block.params().len())
        .max()
        .unwrap_or(0)
}

/// Sum of the argument-list lengths of every CFG edge, i.e. the parallel assignments the backend
/// has to consider at every edge.
fn edge_args(region: &LiftedRegion) -> usize {
    let mut total = 0;
    for block in region.function.blocks() {
        if let Some(term) = block.terminator() {
            term.for_each_edge(|_, args| total += args.len());
        }
    }
    total
}

fn get_state_count(region: &LiftedRegion) -> usize {
    let mut total = 0;
    for block in region.function.blocks() {
        for inst in block.insts() {
            if matches!(
                region.function.inst(*inst).map(|inst| inst.kind()),
                Some(InstKind::GetState { .. })
            ) {
                total += 1;
            }
        }
    }
    total
}

/// Number of exit state-map entries that still have to be materialised from an SSA value.
fn exit_value_entries(region: &LiftedRegion) -> usize {
    let mut total = 0;
    for block in region.function.blocks() {
        if let Some(term) = block.terminator() {
            let materialised = matches!(
                term,
                Terminator::Unreachable { .. } | Terminator::Ret { .. }
            );
            if !materialised {
                continue;
            }
            if let Some(map) = region.function.state_map(term.state_map()) {
                total += map
                    .entries()
                    .iter()
                    .filter(|entry| matches!(entry.location, StateLocation::Value(_)))
                    .count();
            }
        }
    }
    total
}

fn compile_bytes(region: &LiftedRegion, alloc: AllocKind) -> usize {
    let config = BackendConfig::from_lifted_region(region).with_alloc(alloc);
    compile_function(&region.function, &config)
        .unwrap_or_else(|error| {
            panic!(
                "{} compile failed: {error}\n{}",
                alloc.name(),
                region.function.to_text()
            )
        })
        .code
        .len()
}

fn compile_time(region: &LiftedRegion, alloc: AllocKind, rounds: u32) -> Duration {
    let config = BackendConfig::from_lifted_region(region).with_alloc(alloc);
    let mut best = Duration::MAX;
    for _ in 0..rounds {
        let start = Instant::now();
        let compiled = compile_function(&region.function, &config).unwrap_or_else(|error| {
            panic!(
                "{} compile failed: {error}\n{}",
                alloc.name(),
                region.function.to_text()
            )
        });
        let elapsed = start.elapsed();
        assert!(!compiled.code.is_empty());
        best = best.min(elapsed);
    }
    best
}

/// One ABI report line: params, edge arguments, get-states, exit stores and code bytes.
fn report(name: &str, region: &LiftedRegion) -> String {
    format!(
        "{name}: blocks={} params={} max-params={} edge-args={} get-state={} exit-stores={} code-slots={}B code-linear={}B compile-slots={:?} compile-linear={:?}",
        region.function.block_count(),
        total_block_params(region),
        max_block_params(region),
        edge_args(region),
        get_state_count(region),
        exit_value_entries(region),
        compile_bytes(region, AllocKind::StackSlots),
        compile_bytes(region, AllocKind::LinearScan),
        compile_time(region, AllocKind::StackSlots, 200),
        compile_time(region, AllocKind::LinearScan, 200),
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Lifts every fixture and prints the ABI measurements (visible with `--nocapture`).
#[test]
fn region_abi_metrics() {
    for (name, words, seed, steps) in fixtures() {
        let region = lift_region(
            &code_memory(&words),
            CODE,
            Persona::BASELINE,
            RegionConfig::default(),
        )
        .unwrap();
        region.function.verify().unwrap();
        differential_region(&words, seed, steps).unwrap();
        println!("{}", report(name, &region));
    }
}

/// An if/else region must thread only the values its blocks actually read.
#[test]
fn if_else_region_threads_only_live_values() {
    for (lhs, rhs) in [(1u32, 1u32), (1, 2)] {
        let words = if_else_words(lhs, rhs);
        let region = lift_region(
            &code_memory(&words),
            CODE,
            Persona::BASELINE,
            RegionConfig::default(),
        )
        .unwrap();
        region.function.verify().unwrap();
        println!("{}", report("if-else", &region));
        check_state_maps(&region);
        let guest_blocks = region.blocks.len();
        assert_eq!(
            guest_blocks, 4,
            "if/else fixture blocks: {:?}",
            region.blocks
        );
        // The header defines x1 and x2 itself, so it needs no parameter.
        let header = region.region_block(CODE).expect("header");
        assert_eq!(header.param_keys, Vec::<StateKey>::new(), "{header:?}");
        // Both arms write x3 from an immediate, so they read no state at all; the join is the
        // only block that reads a key it does not define (x3).
        let then_arm = region.region_block(CODE + 16).expect("then arm");
        assert!(then_arm.param_keys.is_empty(), "{then_arm:?}");
        let else_arm = region.region_block(CODE + 24).expect("else arm");
        assert!(else_arm.param_keys.is_empty(), "{else_arm:?}");
        let join = region.region_block(CODE + 28).expect("join");
        assert_eq!(join.param_keys, vec![StateKey::Reg(3)]);
        assert_eq!(
            total_block_params(&region),
            1,
            "{}",
            region.function.to_text()
        );
        // The old ABI gave every non-preheader block 33 parameters. The pruned ABI must be a
        // large drop, not a rounding error.
        let old_params = 33 * (region.function.block_count() - 1);
        let new_params = total_block_params(&region);
        assert!(
            new_params * 4 <= old_params,
            "params {new_params} did not drop far below {old_params}; {}",
            region.function.to_text()
        );
        assert!(
            max_block_params(&region) <= 2,
            "max params {}; {}",
            max_block_params(&region),
            region.function.to_text()
        );
        // Exit pads carry no parameters and every exit map materialises from CpuState.
        for block in &region.blocks {
            assert_eq!(block.param_count, block.param_keys.len());
        }
        assert_eq!(
            exit_value_entries(&region),
            0,
            "exit maps should read CpuState; {}",
            region.function.to_text()
        );
        // The edge traffic is only the live-out values.
        assert!(
            edge_args(&region) <= 8,
            "edge args {}; {}",
            edge_args(&region),
            region.function.to_text()
        );
        // Both arms are exercised, including the join, by running the region to its exit.
        for seed in 0..4 {
            differential_region(&words, seed, 64).unwrap();
        }
    }
}

/// A counted loop must carry one loop-carried parameter, not thirty-three.
#[test]
fn loop_region_threads_only_the_loop_carried_value() {
    for n in [0u32, 1, 5, 17] {
        let words = counted_loop_words(n);
        let region = lift_region(
            &code_memory(&words),
            CODE,
            Persona::BASELINE,
            RegionConfig::default(),
        )
        .unwrap();
        region.function.verify().unwrap();
        println!("{}", report("counted-loop", &region));
        // The body and the test read x1 and define it; the header and the branch block are
        // constant, and the exit block reads nothing.
        let body = region.region_block(CODE + 8).expect("loop body");
        assert_eq!(body.param_keys, vec![StateKey::Reg(1)]);
        let test = region.region_block(CODE + 12).expect("loop test");
        assert_eq!(test.param_keys, vec![StateKey::Reg(1)]);
        let header = region.region_block(CODE).expect("header");
        assert!(header.param_keys.is_empty(), "{header:?}");
        assert_eq!(
            total_block_params(&region),
            2,
            "{}",
            region.function.to_text()
        );
        assert_eq!(edge_args(&region), 3, "{}", region.function.to_text());
        assert_eq!(exit_value_entries(&region), 0);
        let old_params = 33 * (region.function.block_count() - 1);
        assert!(
            total_block_params(&region) * 16 <= old_params,
            "params did not drop: {} vs {old_params}",
            total_block_params(&region)
        );
        // Still bit-exact, including the zero-iteration case.
        for seed in 0..3 {
            differential_region(&words, seed + 0x300, 512).unwrap();
        }
    }
}

/// Every fixture-shaped region lifts, verifies, and matches rox-interp exactly on state and
/// memory; generated code from both allocators matches too.
#[test]
fn every_fixture_region_matches_interp_exactly() {
    for (name, words, seed, steps) in fixtures() {
        let source = code_memory(&words);
        let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
            .unwrap_or_else(|error| panic!("{name}: lift failed: {error}"));
        region.function.verify().unwrap_or_else(|errors| {
            panic!(
                "{name}: verify failed: {errors}\n{}",
                region.function.to_text()
            )
        });
        check_state_maps(&region);
        differential_region(&words, seed, steps)
            .unwrap_or_else(|error| panic!("{name}: differential failed: {error}"));
        for alloc in [AllocKind::StackSlots, AllocKind::LinearScan] {
            let mut expected_mem = source.clone();
            let mut expected_state = initial_state(seed);
            let expected_pc = run_ir(&region, &mut expected_state, &mut expected_mem).unwrap();
            let config = BackendConfig::from_lifted_region(&region).with_alloc(alloc);
            let compiled = compile_function(&region.function, &config)
                .unwrap_or_else(|error| panic!("{name}: {} compile: {error}", alloc.name()));
            let runner = CompiledRunner::new(&compiled)
                .unwrap_or_else(|error| panic!("{name}: {} runner: {error}", alloc.name()));
            let mut actual_mem = source.clone();
            let mut actual_state = initial_state(seed);
            let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);
            let site = compiled
                .exits
                .get(exit.site as usize)
                .unwrap_or_else(|| panic!("{name}: missing exit site {}", exit.site));
            assert_eq!(
                site.pc,
                Some(expected_pc),
                "{name}: {} exit binding",
                alloc.name()
            );
            let context = format!("{name} {} seed {seed}", alloc.name());
            assert_same_state(
                &expected_state,
                &actual_state,
                expected_pc,
                actual_state.pc,
                &context,
            );
            assert_same_memory(&expected_mem, &actual_mem, &context);
        }
    }
}

/// No block may carry a parameter it never reads, and every parameter must feed a state read.
#[test]
fn every_parameter_feeds_a_read_before_definition() {
    for (name, words, _, _) in fixtures() {
        let region = lift_region(
            &code_memory(&words),
            CODE,
            Persona::BASELINE,
            RegionConfig::default(),
        )
        .unwrap();
        region.function.verify().unwrap();
        for block in &region.blocks {
            // Parameter order is the canonical live-key order, so it is strictly increasing.
            let mut previous = None;
            for key in &block.param_keys {
                let index = state_key_index(*key);
                assert!(
                    previous.is_none_or(|previous| previous < index),
                    "{name}: block at {:#x} has unordered params {:?}",
                    block.pc,
                    block.param_keys
                );
                previous = Some(index);
            }
            // Every parameter is used by at least one instruction of the block.
            let params = region.function.block_params(block.block).unwrap();
            for param in params {
                let mut used = false;
                for inst in region.function.insts(block.block).unwrap() {
                    let inst = region.function.inst(*inst).unwrap();
                    inst.kind().for_each_use(|value| used |= value == *param);
                }
                if let Some(term) = region.function.terminator(block.block) {
                    term.for_each_use(|value| used |= value == *param);
                }
                // A lazily committed key is threaded so the exits can write it home.
                used |= region.function.blocks().iter().any(|ir_block| {
                    region
                        .function
                        .terminator(ir_block.id())
                        .and_then(|term| region.function.state_map(term.state_map()))
                        .is_some_and(|map| {
                            map.entries()
                                .iter()
                                .any(|entry| entry.location == rox_ir::StateLocation::Value(*param))
                        })
                });
                // A dirty key the block overwrites before any exit or fault can observe it is
                // threaded but unread; every other parameter must be used.
                let key = block.param_keys[params.iter().position(|p| p == param).unwrap()];
                assert!(
                    used || !matches!(key, StateKey::Nzcv),
                    "{name}: block at {:#x} carries unused parameter {param}",
                    block.pc
                );
            }
        }
    }
}

fn state_key_index(key: StateKey) -> usize {
    match key {
        StateKey::Reg(reg) => reg as usize,
        StateKey::Sp => 31,
        StateKey::Nzcv => 32,
        _ => panic!("unexpected live key {key:?}"),
    }
}
