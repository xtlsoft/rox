//! The T2 SVE helper-call node: a guest block ends at an SVE instruction, the region keeps
//! going, and both allocators execute the helper call.
//!
//! Every test compares the compiled region against T0 from identical state: the complete
//! architectural state (including `z`, `p` and `ffr`) and the guest memory image.

mod common;

use std::time::{Duration, Instant};

use common::{CODE, DATA};
use rox_a64::{Persona, SveSize};
use rox_interp::{Trap, step_with};
use rox_ir::{CallTarget, Terminator};
use rox_mem::{FlatMemory, Memory};
use rox_state::CpuState;
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, ExitReason, compile_function,
};
use rox_t2::lifter::{LiftError, LiftedRegion, RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];
const PERSONA: Persona = Persona::MAX;

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn add_imm_word(size: SveSize, zdn: u32, imm: u32) -> u32 {
    0x2520_C000 | (size.log2_bytes() << 22) | (imm << 5) | zdn
}

fn ldst_imm_word(store: bool, pg: u32, rn: u32, zt: u32) -> u32 {
    (0xA540 << 16)
        | if store { 0x4000_0000 } else { 0 }
        | if store { 0xE000 } else { 0xA000 }
        | (pg << 10)
        | (rn << 5)
        | zt
}

/// `ptrue` / `ld1w` / `add z` / `st1w` / `add x0` / `add x1` / `cmp x0, #limit` / `b.ne` /
/// `svc #0`, with `limit` encoded as an imm12.
fn loop_words(limit: u32) -> Vec<u32> {
    // `cmp x0, #imm` is `subs xzr, x0, #imm`; the 12-bit immediate sits in bits 21:10.
    let cmp = 0xF100_001F | ((limit & 0xfff) << 10);
    vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        ldst_imm_word(false, 0, 1, 0),
        add_imm_word(SveSize::S, 0, 1),
        ldst_imm_word(true, 0, 1, 0),
        0x9100_0400, // add x0, x0, #1
        0x9100_4021, // add x1, x1, #16
        cmp,         // cmp x0, #limit
        0x54FF_FF21, // b.ne 0
        0xD400_0001, // svc #0
    ]
}

fn test_memory() -> FlatMemory {
    // The cost loop walks 64 KiB of data, so the address space is larger than the shared
    // harness default.
    let mut mem = FlatMemory::new(0x3_0000);
    for i in 0..64u32 {
        mem.write_u32(DATA + 4 * u64::from(i), i * 3 + 1).unwrap();
    }
    mem
}

fn install(mem: &mut FlatMemory, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        mem.write_u32(CODE + 4 * index as u64, *word).unwrap();
    }
}

fn seed(x1: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = x1;
    state.pc = CODE;
    state
}

fn t0_run(mem: &mut FlatMemory) -> CpuState {
    let mut state = seed(DATA);
    let mut steps = 0;
    loop {
        match step_with(&mut state, mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 100_000, "T0 did not stop");
    }
    state
}

fn lift(mem: &FlatMemory, config: RegionConfig) -> Result<LiftedRegion, LiftError> {
    lift_region(mem, CODE, PERSONA, config)
}

fn compile(region: &LiftedRegion, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::from_lifted_region(region).with_alloc(kind);
    compile_function(&region.function, &config)
        .unwrap_or_else(|error| panic!("{} compile failed: {error}", kind.name()))
}

fn helper_blocks(region: &LiftedRegion) -> usize {
    (0..region.function.block_count())
        .filter(|index| {
            let block = rox_ir::BlockId::from_raw(*index as u32);
            matches!(
                region.function.terminator(block),
                Some(Terminator::Call {
                    target: CallTarget::Helper { .. },
                    ..
                })
            )
        })
        .count()
}

fn assert_same(label: &str, t0: &CpuState, t2: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t2.x[reg], "{label}: x{reg} differs");
    }
    assert_eq!(t0.sp, t2.sp, "{label}: sp");
    // A Syscall exit reports the *resumption* PC (the instruction after the SVC), while T0
    // leaves the SVC's own address in `CpuState::pc`.
    assert_eq!(t2.pc, t0.pc + 4, "{label}: pc");
    assert_eq!(t0.nzcv, t2.nzcv, "{label}: nzcv");
    assert_eq!(t0.z, t2.z, "{label}: z registers");
    assert_eq!(t0.p, t2.p, "{label}: p registers");
    assert_eq!(t0.ffr, t2.ffr, "{label}: ffr");
    assert_eq!(t0.zcr_el1, t2.zcr_el1, "{label}: zcr_el1");
    assert_eq!(mem0, mem1, "{label}: guest memory");
}

#[test]
fn sve_loop_runs_in_one_region_with_helper_calls() {
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);

    let mut t0_mem = source.clone();
    let t0 = t0_run(&mut t0_mem);
    assert_eq!(t0.x[0], 4, "the loop ran four times");

    let region = lift(
        &source,
        RegionConfig {
            sve_helpers: true,
            ..RegionConfig::default()
        },
    )
    .expect("the SVE loop lifts with the helper node");
    region
        .function
        .verify()
        .expect("the lifted region verifies");
    let helpers = helper_blocks(&region);
    assert!(
        helpers >= 4,
        "ptrue, ld1w, add z and st1w are helper blocks, got {helpers}"
    );

    for kind in ALLOCATORS {
        let compiled = compile(&region, kind);
        let runner = CompiledRunner::new(&compiled)
            .unwrap_or_else(|error| panic!("{} runner: {error}", kind.name()));
        let mut mem = source.clone();
        let mut state = seed(DATA);
        let exit = runner.run(&mut state, &mut mem.bytes);
        assert_eq!(
            exit.reason,
            ExitReason::Syscall,
            "{}: the region stops on the SVC",
            kind.name()
        );
        assert_same(kind.name(), &t0, &state, &t0_mem.bytes, &mem.bytes);
    }
}

#[test]
fn new_sve_divide_and_compare_lift_and_match_t0() {
    // SDIV/UDIV and the predicate compares have no native descriptor: the lifter must keep
    // them as interpreter helper calls, and the compare's PredTest NZCV image must survive
    // the helper boundary.
    let words = [
        0x5280_0122, // mov w2, #9
        0x5280_0063, // mov w3, #3
        0x2598_e3e0, // ptrue p0.s, all
        0x05a0_3841, // dup z1.s, w2
        0x05a0_3862, // dup z2.s, w3
        0x0494_0041, // sdiv z1.s, p0/m, z1.s, z2.s
        0x2482_a031, // cmpne p1.s, p0/z, z1.s, z2.s
        0xD400_0001, // svc #0
    ];
    let mut source = test_memory();
    install(&mut source, &words);

    let mut t0_mem = source.clone();
    let t0 = t0_run(&mut t0_mem);

    let region = lift(
        &source,
        RegionConfig {
            sve_helpers: true,
            ..RegionConfig::default()
        },
    )
    .expect("the SVE block lifts with the helper node");
    region.function.verify().expect("the region verifies");
    assert!(
        helper_blocks(&region) >= 4,
        "ptrue, both dups, sdiv and cmpne are helper blocks"
    );

    for kind in ALLOCATORS {
        let compiled = compile(&region, kind);
        let runner = CompiledRunner::new(&compiled)
            .unwrap_or_else(|error| panic!("{} runner: {error}", kind.name()));
        let mut mem = source.clone();
        let mut state = seed(DATA);
        let exit = runner.run(&mut state, &mut mem.bytes);
        assert_eq!(exit.reason, ExitReason::Syscall, "{}", kind.name());
        assert_same(kind.name(), &t0, &state, &t0_mem.bytes, &mem.bytes);
    }
}

#[test]
fn the_default_lifter_still_refuses_sve() {
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);
    let config = RegionConfig {
        sve_helpers: false,
        ..RegionConfig::default()
    };
    let error = lift(&source, config).expect_err("SVE is refused when the helper switch is off");
    assert!(
        matches!(error, LiftError::Unsupported { .. }),
        "expected Unsupported, got {error}"
    );
}

#[test]
fn a_mixed_scalar_and_sve_block_stays_one_region_block() {
    // `add x2, x2, #1` followed by `ptrue`: the guest block keeps the scalar instruction and
    // ends at the SVE one, which the helper executes. The region therefore contains one block
    // that is neither scalar-only nor SVE-only, and it ends with the helper call.
    let words = [
        0x9100_0442,                        // add x2, x2, #1
        ptrue_word(SveSize::S, 0, 0b11111), // ptrue p0.s, all
        0xD400_0001,                        // svc #0
    ];
    let mut source = test_memory();
    install(&mut source, &words);
    let region = lift(
        &source,
        RegionConfig {
            sve_helpers: true,
            ..RegionConfig::default()
        },
    )
    .expect("the mixed block lifts");
    region.function.verify().expect("the region verifies");
    let mixed = region
        .blocks
        .iter()
        .find(|block| block.pc == CODE)
        .expect("the entry block is a region block");
    assert_eq!(mixed.guest_bytes, 8, "the block holds both instructions");
    assert!(
        matches!(
            region.function.terminator(mixed.block),
            Some(Terminator::Call {
                target: CallTarget::Helper { .. },
                ..
            })
        ),
        "the mixed block ends with the helper call"
    );
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut mem = source.clone();
    let mut state = seed(DATA);
    state.x[2] = 41;
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Syscall);
    assert_eq!(state.x[2], 42, "the scalar half of the block ran");
    assert_ne!(state.p[0].low_u32(), 0, "the SVE half of the block ran");
}

#[test]
fn every_helper_block_has_an_unbound_dispatch_exit() {
    // A trapped helper instruction exits through the *unbound* dispatch site, so the
    // dispatcher's no-PC fallback (which names the block's last guest instruction) re-executes
    // exactly that instruction in T0. A bound site would re-enter the same region instead.
    //
    // The exit cannot be exercised here: T2 has no recovery maps, so an out-of-range guest
    // address is a host fault in the helper's identity memory exactly as it is for a generated
    // load. The structural shape is what this test pins.
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);
    let region = lift(
        &source,
        RegionConfig {
            sve_helpers: true,
            ..RegionConfig::default()
        },
    )
    .expect("the region lifts");
    let compiled = compile(&region, AllocKind::LinearScan);
    let unbound_dispatch: Vec<_> = compiled
        .exits
        .iter()
        .filter(|exit| exit.reason == ExitReason::Dispatch && exit.pc.is_none())
        .collect();
    assert!(
        unbound_dispatch.len() >= 4,
        "one unbound fault exit per helper block, got {}",
        unbound_dispatch.len()
    );
    for exit in unbound_dispatch {
        let block = exit.block;
        let record = region
            .blocks
            .iter()
            .find(|record| record.block == block)
            .expect("the fault exit belongs to a region block");
        assert_eq!(
            record.guest_bytes, 4,
            "the block ends at the single SVE instruction the fallback re-executes"
        );
    }
}

#[test]
fn the_optimiser_passes_keep_the_helper_call() {
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);
    let region = lift(
        &source,
        RegionConfig {
            sve_helpers: true,
            ..RegionConfig::default()
        },
    )
    .expect("the region lifts");
    let mut function = region.function.clone();
    let report = rox_t2::PassManager::new(100_000)
        .run(&mut function)
        .expect("the pipeline runs on a region with helper calls");
    assert!(!report.is_empty());
    function.verify().expect("the optimised region verifies");
    let compiled = compile_function(
        &function,
        &BackendConfig::from_lifted_region(&region).with_alloc(AllocKind::LinearScan),
    )
    .expect("the optimised region compiles");
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut mem = source.clone();
    let mut t0_mem = source.clone();
    let t0 = t0_run(&mut t0_mem);
    let mut state = seed(DATA);
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Syscall);
    assert_same("optimised", &t0, &state, &t0_mem.bytes, &mem.bytes);
}

#[test]
fn sve_region_cost_versus_t0() {
    let words = loop_words(4000);
    let mut source = test_memory();
    install(&mut source, &words);
    let region = lift(
        &source,
        RegionConfig {
            sve_helpers: true,
            ..RegionConfig::default()
        },
    )
    .expect("the region lifts");
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut best_t0 = Duration::MAX;
    let mut best_t2 = Duration::MAX;
    let mut instructions = 0u64;
    for _ in 0..20 {
        let mut mem = source.clone();
        let start = Instant::now();
        let state = t0_run(&mut mem);
        best_t0 = best_t0.min(start.elapsed());
        instructions = state.x[0] as u64 * 9;

        let mut mem = source.clone();
        let mut state = seed(DATA);
        let start = Instant::now();
        let exit = runner.run(&mut state, &mut mem.bytes);
        best_t2 = best_t2.min(start.elapsed());
        assert_eq!(exit.reason, ExitReason::Syscall);
        assert_eq!(state.x[0], 4000);
    }
    let t0_ns = best_t0.as_nanos() as f64 / instructions as f64;
    let t2_ns = best_t2.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "SVE region cost ({instructions} guest instructions, 4 helper calls per iteration):\n  \
         T0           {t0_ns:>9.2} ns/instr  ({best_t0:?})\n  \
         T2 helper    {t2_ns:>9.2} ns/instr  ({best_t2:?})\n  \
         speedup      {:.2}x",
        t0_ns / t2_ns
    );
    assert!(
        best_t2 < best_t0,
        "the helper region ({best_t2:?}) must beat T0 ({best_t0:?})"
    );
}
