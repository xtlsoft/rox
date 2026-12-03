//! Native T1 SVE templates: differential equivalence and the helper fallback.
//!
//! Every case runs the same guest program on T0 (the reference interpreter), on T1 with the
//! native template and on T1 with [T1Config::native_sve] off (the single-instruction helper).
//! The complete architectural state and the guest memory image must match in all three, and
//! the counters prove which path was actually emitted: a native run must report
//! `native_sve_sites` and no helper site for the covered instruction, the helper run must report
//! a helper site and no native one.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::{Persona, SveSize};
use rox_interp::Trap;
use rox_state::CpuState;
use rox_t1::{T1, T1Config, TranslatedBlock};

/// SVE and SME must both be decodable, so the tests use the maximum persona.
const PERSONA: Persona = Persona::MAX;
const DATA_BYTES: usize = 0x400;

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn dup_word(size: SveSize, zdn: u32, rn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

/// ADD/SUB/AND/ORR/EOR Zdn.T, Pg/M, Zdn.T, Zm.T.
fn pred_word(size: SveSize, op: u32, pg: u32, zm: u32, zdn: u32) -> u32 {
    op | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

const PRED_ADD: u32 = 0x0400_0000;
const PRED_SUB: u32 = 0x0401_0000;
const PRED_ORR: u32 = 0x0418_0000;
const PRED_EOR: u32 = 0x0419_0000;
const PRED_AND: u32 = 0x041A_0000;

/// The LD1/ST1 top encoding for the same-size contiguous forms.
fn ldst_top(size: SveSize) -> u32 {
    match size {
        SveSize::B => 0xA400,
        SveSize::H => 0xA4A0,
        SveSize::S => 0xA540,
        SveSize::D => 0xA5E0,
    }
}

/// LD1/ST1 Zt.T, Pg/Z, [Xn, #imm, MUL VL] (immediate form).
fn ldst_imm_word(size: SveSize, store: bool, pg: u32, rn: u32, zt: u32, imm: i32) -> u32 {
    let base = (ldst_top(size) << 16) | if store { 0x4000_0000 } else { 0 };
    let mode = if store { 0xE000 } else { 0xA000 };
    let offset = (imm as u32 & 0xf) << 16;
    base | mode | offset | (pg << 10) | (rn << 5) | zt
}

/// LD1/ST1 Zt.T, Pg/Z, [Xn, Xm, LSL #log2(T)] (scalar index form).
fn ldst_scalar_word(size: SveSize, store: bool, pg: u32, rn: u32, zt: u32, rm: u32) -> u32 {
    let base = (ldst_top(size) << 16) | if store { 0x4000_0000 } else { 0 };
    base | 0x4000 | (rm << 16) | (pg << 10) | (rn << 5) | zt
}

const SVC0: u32 = 0xD400_0001;

struct Outcome {
    state: CpuState,
    mem: Vec<u8>,
    native: u64,
    helpers: u64,
    native_fallbacks: u64,
    refused: usize,
}

/// One identity-mapped guest memory used by all tiers of a case, so an absolute pointer held in
/// a guest register has the same value on T0 and T1.
/// Establish the V/Z alias for a state whose setup assigned `CpuState::z` directly: Vn is the
/// low 128 bits of Zn, which is the invariant every engine keeps and the 128-bit fast paths
/// (which read the V file) rely on.
fn alias_v(mut state: CpuState) -> CpuState {
    for reg in 0..32 {
        state.v[reg] = state.z[reg].low_u128();
    }
    state
}

fn prepare(words: &[u32], data: &[u8]) -> (GuestMem, Vec<u8>) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    let initial = mem.snapshot();
    (mem, initial)
}

fn run_t0(mem: &mut GuestMem, setup: &dyn Fn(u64) -> CpuState) -> (CpuState, Vec<u8>) {
    let mut state = alias_v(setup(mem.base()));
    state.pc = mem.addr(CODE_OFF);
    let mut steps = 0;
    loop {
        match rox_interp::step_with(&mut state, mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 100_000, "T0 did not stop");
    }
    let image = mem.snapshot();
    (state, image)
}

fn run_t1(mem: &mut GuestMem, setup: &dyn Fn(u64) -> CpuState, config: T1Config) -> Outcome {
    let mut state = alias_v(setup(mem.base()));
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut compiled = 0usize;
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &*mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("T1 refused a block at {pc:#x}: {error}"));
                compiled += 1;
                assert!(compiled < 10_000, "T1 did not stop");
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut *mem)
            .unwrap_or_else(|error| panic!("block at {pc:#x} failed: {error}"));
        if !exit.is_continue() {
            break;
        }
    }
    let stats = jit.stats();
    Outcome {
        state,
        mem: mem.snapshot(),
        native: stats.native_sve_sites,
        helpers: stats.helper_sites,
        native_fallbacks: stats.native_sve_fallbacks,
        refused: jit.refused_pcs(),
    }
}

/// Run T0, then the native configuration and the helper configuration on the same memory image.
fn compare_tiers(
    label: &str,
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
) -> (Outcome, Outcome) {
    let (mut mem, initial) = prepare(words, data);
    let (t0, mem0) = run_t0(&mut mem, setup);
    mem.restore(&initial);
    let native = run_t1(&mut mem, setup, native_config());
    assert_same(label, &t0, &native.state, &mem0, &native.mem);
    mem.restore(&initial);
    let helper = run_t1(&mut mem, setup, helper_config());
    assert_same(
        &format!("{label} helper"),
        &t0,
        &helper.state,
        &mem0,
        &helper.mem,
    );
    (native, helper)
}

/// Run T0 and one T1 configuration on the same memory image.
fn compare_native(
    label: &str,
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> Outcome {
    let (mut mem, initial) = prepare(words, data);
    let (t0, mem0) = run_t0(&mut mem, setup);
    mem.restore(&initial);
    let outcome = run_t1(&mut mem, setup, config);
    assert_same(label, &t0, &outcome.state, &mem0, &outcome.mem);
    outcome
}

fn assert_same(label: &str, t0: &CpuState, t1: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t1.x[reg], "{label}: x{reg} differs");
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp differs");
    assert_eq!(t0.pc, t1.pc, "{label}: pc differs");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv differs");
    assert_eq!(t0.fpcr, t1.fpcr, "{label}: fpcr differs");
    assert_eq!(t0.fpsr, t1.fpsr, "{label}: fpsr differs");
    assert_eq!(t0.z, t1.z, "{label}: z registers differ");
    for reg in 0..32 {
        assert_eq!(
            t0.v[reg], t1.v[reg],
            "{label}: v{reg} differs (a Z write must refresh the low V view)"
        );
    }
    assert_eq!(t0.p, t1.p, "{label}: p registers differ");
    assert_eq!(t0.ffr, t1.ffr, "{label}: ffr differs");
    assert_eq!(t0.zcr_el1, t1.zcr_el1, "{label}: zcr_el1 differs");
    assert_eq!(t0.svcr, t1.svcr, "{label}: svcr differs");
    assert_eq!(t0.za, t1.za, "{label}: ZA differs");
    assert_eq!(t0.smcr_el1, t1.smcr_el1, "{label}: smcr_el1 differs");
    assert_eq!(t0.smcr_el3, t1.smcr_el3, "{label}: smcr_el3 differs");
    assert_eq!(mem0, mem1, "{label}: guest memory differs");
}

/// The helper-only configuration: every covered instruction takes a helper call.
fn helper_config() -> T1Config {
    T1Config {
        native_sve: false,
        helper_memory: true,
        ..T1Config::default()
    }
}

/// The native configuration with the helper as the fallback for everything else.
fn native_config() -> T1Config {
    T1Config {
        helper_memory: true,
        ..T1Config::default()
    }
}

fn seed(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = base + DATA_OFF as u64;
    state.x[2] = 0x1020_3040_5060_7080;
    state.x[3] = 0x8877_6655_4433_2211;
    state.x[4] = base + DATA_OFF as u64 + 0x100;
    state.x[5] = 2;
    state
}

/// One program per (op, size): seed z0/z1 with dup, then the predicated op.
fn pred_words(size: SveSize, op: u32) -> Vec<u32> {
    vec![
        ptrue_word(size, 0, 0b11111),
        dup_word(size, 0, 2),
        dup_word(size, 1, 3),
        pred_word(size, op, 0, 1, 0),
        SVC0,
    ]
}

#[test]
fn native_sve_write_refreshes_the_low_v_view() {
    // An unpredicated SVE write replaces Zn; Vn is its low 128 bits, so the native template
    // must refresh the V slot as well. Seed a junk V0 first: a template that only touched Z
    // storage would leave it behind.
    let word = 0x0420_0000u32 | (2 << 22) | (2 << 16) | (1 << 5);
    let words = [word, SVC0];
    let setup = |_base: u64| {
        let mut state = seed(_base);
        state.set_zr(
            1,
            rox_state::ZReg::from_bytes(&[0x11; rox_state::ZREG_BYTES]),
        );
        state.set_zr(
            2,
            rox_state::ZReg::from_bytes(&[0x22; rox_state::ZREG_BYTES]),
        );
        state.set_vr(0, u128::MAX);
        state
    };
    let (native, helper) = compare_tiers("sve v alias", &words, &[], &setup);
    assert_eq!(native.native, 1, "the add is a native template");
    assert_eq!(native.helpers, 0);
    assert_eq!(helper.native, 0, "the kill switch keeps the helper");
    for (label, state) in [("native", &native.state), ("helper", &helper.state)] {
        assert_eq!(
            state.vr(0),
            state.zr(0).low_u128(),
            "{label}: the SVE write must update the V view"
        );
        let live = state.vl_bytes() as usize / 8;
        assert!(
            state.zr(0).words[live..].iter().all(|word| *word == 0),
            "{label}: an unpredicated Z write zeroes the storage above the live VL"
        );
        state.assert_vz_alias();
    }
}

#[test]
fn predicated_native_matches_t0_and_helper_per_op() {
    let ops = [
        ("add", PRED_ADD),
        ("sub", PRED_SUB),
        ("and", PRED_AND),
        ("orr", PRED_ORR),
        ("eor", PRED_EOR),
    ];
    let sizes = [SveSize::B, SveSize::H, SveSize::S, SveSize::D];
    for (name, op) in ops {
        for size in sizes {
            let label = format!("{name}.{}", size.suffix());
            let words = pred_words(size, op);
            let (native, helper) = compare_tiers(&label, &words, &[], &|base| seed(base));
            assert_eq!(
                native.native, 4,
                "{label}: ptrue, both dups and the arithmetic are native"
            );
            assert_eq!(native.helpers, 0, "{label}: no helper is needed");
            assert_eq!(
                helper.native, 0,
                "{label}: helper run emitted no native template"
            );
            assert_eq!(
                helper.helpers, 4,
                "{label}: every SVE instruction is a helper"
            );
        }
    }
}

#[test]
fn ptrue_patterns_match_t0_at_every_implemented_vl() {
    let patterns: &[(&str, u32)] = &[
        ("pow2", 0b00000),
        ("vl1", 0b00001),
        ("vl3", 0b00011),
        ("vl8", 0b01000),
        ("vl16", 0b01001),
        ("mul4", 0b11101),
        ("mul3", 0b11110),
        ("all", 0b11111),
        ("imm17", 0b10001),
    ];
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        for (name, pattern) in patterns {
            for bits in [128u32, 256, 512, 1024, 2048] {
                let label = format!("ptrue {name}.{} at {bits}", size.suffix());
                let words = vec![ptrue_word(size, 0, *pattern), SVC0];
                let setup = |base: u64| {
                    let mut state = seed(base);
                    state.zcr_el1 = bits / 128 - 1;
                    state
                };
                let native = compare_native(&label, &words, &[], &setup, native_config());
                assert_eq!(native.native, 1, "{label}: ptrue is native");
                assert_eq!(native.helpers, 0, "{label}: no helper needed");
            }
        }
    }
}

fn data_image() -> Vec<u8> {
    (0..DATA_BYTES)
        .map(|i| (i as u8).wrapping_mul(37))
        .collect()
}

/// LD1 then ST1 at the same element size, with a full predicate and with a partial one.
fn ldst_words(size: SveSize, predicate: u32, scalar_index: bool) -> Vec<u32> {
    let load = if scalar_index {
        ldst_scalar_word(size, false, 0, 1, 0, 5)
    } else {
        ldst_imm_word(size, false, 0, 1, 0, 0)
    };
    let store = if scalar_index {
        ldst_scalar_word(size, true, 0, 4, 0, 5)
    } else {
        ldst_imm_word(size, true, 0, 4, 0, 0)
    };
    vec![ptrue_word(size, 0, predicate), load, store, SVC0]
}

#[test]
fn contiguous_ld1_st1_matches_t0_per_size_and_predicate() {
    let data = data_image();
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        for (name, predicate) in [("all", 0b11111), ("vl3", 0b00011), ("vl1", 0b00001)] {
            for scalar_index in [false, true] {
                let label = format!(
                    "ld1/st1 {}.{name}{}",
                    size.suffix(),
                    if scalar_index { " scalar" } else { "" }
                );
                let words = ldst_words(size, predicate, scalar_index);
                // Junk z0 so the zeroing load is observable.
                let setup = |base: u64| {
                    let mut state = seed(base);
                    state.z[0] = rox_state::ZReg::from_bytes(&[0xA5; 256]);
                    state
                };
                let (native, helper) = compare_tiers(&label, &words, &data, &setup);
                assert_eq!(native.native, 3, "{label}: ptrue/ld1/st1 are native");
                assert_eq!(native.helpers, 0, "{label}: no helper needed");
                assert_eq!(helper.native, 0, "{label}: helper run is helper-only");
                assert_eq!(helper.helpers, 3, "{label}: three helper sites");
            }
        }
    }
}

#[test]
fn streaming_vl_uses_svl_not_zcr() {
    // PSTATE.SM selects the streaming vector length; the two lengths differ so a template that
    // read ZCR_EL1 in streaming mode would produce a different predicate and vector.
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        dup_word(SveSize::S, 0, 2),
        pred_word(SveSize::S, PRED_ADD, 0, 1, 0),
        SVC0,
    ];
    let setup = |base: u64| {
        let mut state = seed(base);
        state.svcr = rox_state::SVCR_SM;
        state.svl_bits = 512;
        state.zcr_el1 = 15; // 2048 bits if wrongly used
        state
    };
    let native = compare_native("streaming", &words, &[], &setup, native_config());
    assert_eq!(native.native, 3, "ptrue, dup and add are native");
    assert_eq!(native.helpers, 0);
}

#[test]
fn mixed_scalar_and_native_block_matches_t0() {
    let words = vec![
        0x9100_0400, // add x0, x0, #1
        ptrue_word(SveSize::S, 0, 0b11111),
        dup_word(SveSize::S, 0, 2),
        pred_word(SveSize::S, PRED_ADD, 0, 1, 0),
        ldst_imm_word(SveSize::S, true, 0, 4, 0, 0),
        0x9100_0400, // add x0, x0, #1
        SVC0,
    ];
    let data = data_image();
    let native = compare_native("mixed", &words, &data, &|base| seed(base), native_config());
    assert_eq!(native.state.x[0], 2);
    assert_eq!(native.native, 4, "ptrue, dup, add and st1 are native");
    assert_eq!(native.helpers, 0);
}

#[test]
fn kill_switches_fall_back_and_refuse() {
    let words = pred_words(SveSize::S, PRED_ADD);

    // Native off: the helper covers every instruction.
    let (mut mem, _initial) = prepare(&words, &[]);
    let helper = run_t1(&mut mem, &|base| seed(base), helper_config());
    assert_eq!(helper.native, 0);
    assert_eq!(helper.helpers, 4);
    assert_eq!(helper.refused, 0);

    // Helper off as well: the block must be refused, not silently mis-executed.
    let refused_config = T1Config {
        native_sve: false,
        helper_calls: false,
        helper_memory: false,
        ..T1Config::default()
    };
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(refused_config);
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect_err("both switches off must refuse the SVE block");
    assert!(matches!(error, rox_t1::T1Error::Unsupported { .. }));

    // Native on with the helper off: a register-only native sequence still translates and
    // runs. The memory templates are the exception: without helper_memory there is no probe and
    // no helper to report a fault, so the block keeps the whole-block refusal.
    let native_only_words = vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        dup_word(SveSize::S, 0, 2),
        pred_word(SveSize::S, PRED_ADD, 0, 1, 0),
        SVC0,
    ];
    let config = T1Config {
        helper_calls: false,
        helper_memory: false,
        ..T1Config::default()
    };
    let native = compare_native(
        "native only",
        &native_only_words,
        &[],
        &|base| seed(base),
        config,
    );
    assert_eq!(native.native, 3);
    assert_eq!(native.helpers, 0);
    assert_eq!(native.refused, 0);

    // A native memory template without helper_memory is refused rather than run unprobed.
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &ldst_words(SveSize::S, 0b11111, false));
    let mut state = seed(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut jit = T1::new(T1Config {
        helper_memory: false,
        ..T1Config::default()
    });
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect_err("a native memory template needs helper_memory");
    assert!(matches!(error, rox_t1::T1Error::Unsupported { .. }));
}

// ---------------------------------------------------------------------------
// Cost: the native loop against the helper loop on the same guest program.
// ---------------------------------------------------------------------------

const ITERATIONS: u64 = 3000;
const REPEATS: usize = 12;
const INSTRUCTIONS_PER_ITERATION: u64 = 7;

/// ptrue / ld1w z0 / add z0, z1 / st1w z0 / add x0 / cmp / b.ne / svc.
fn cost_words() -> Vec<u32> {
    vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        ldst_imm_word(SveSize::S, false, 0, 1, 0, 0),
        arith_word(SveSize::S, false, 0, 0, 1),
        ldst_imm_word(SveSize::S, true, 0, 4, 0, 0),
        0x9100_0400, // add x0, x0, #1
        0xF13E_801F, // cmp x0, #ITERATIONS (patched below)
        0x54FF_FF41, // b.ne 0
        SVC0,
    ]
}

fn cost_words_patched() -> Vec<u32> {
    let mut words = cost_words();
    // cmp x0, #imm: 0xF100_001F | (imm << 5) for the 12-bit immediate.
    words[5] = 0xF100_001F | ((ITERATIONS as u32) << 10);
    words
}

fn cost_seed(base: u64) -> CpuState {
    let mut state = seed(base);
    state.pc = base + CODE_OFF as u64;
    // z1 = a different constant than the loaded data, so add changes every lane.
    state.z[1] = rox_state::ZReg::from_bytes(&[3u8; 256]);
    state
}

fn t0_once(mem: &mut GuestMem) -> (u64, Duration) {
    let start = Instant::now();
    let mut state = cost_seed(mem.base());
    let mut steps = 0u64;
    loop {
        match rox_interp::step_with(&mut state, mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 10_000_000, "T0 did not stop");
    }
    (steps, start.elapsed())
}

struct CostRun {
    native: u64,
    helpers: u64,
    blocks: usize,
    code_bytes: u64,
    elapsed: Duration,
}

fn t1_once(mem: &mut GuestMem, config: T1Config) -> CostRun {
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut state = cost_seed(mem.base());
    let start = Instant::now();
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("compile: {error}"));
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, mem)
            .unwrap_or_else(|error| panic!("run: {error}"));
        if !exit.is_continue() {
            break;
        }
    }
    let stats = jit.stats();
    CostRun {
        native: stats.native_sve_sites,
        helpers: stats.helper_sites,
        blocks: blocks.len(),
        code_bytes: stats.code_bytes,
        elapsed: start.elapsed(),
    }
}

fn best_of(mut run: impl FnMut() -> (u64, Duration)) -> (u64, Duration) {
    let mut best = Duration::MAX;
    let mut counter = 0;
    for _ in 0..REPEATS {
        let (value, elapsed) = run();
        counter = value;
        best = best.min(elapsed);
    }
    (counter, best)
}

#[test]
fn sve_loop_native_cost_versus_helper() {
    let words = cost_words_patched();
    let data = data_image();
    let instructions = ITERATIONS * INSTRUCTIONS_PER_ITERATION;

    let mut mem0 = GuestMem::new();
    mem0.install_words(CODE_OFF, &words);
    mem0.install_bytes(DATA_OFF, &data);
    let (t0_steps, t0_time) = best_of(|| t0_once(&mut mem0));

    let native = best_of(|| {
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, &words);
        mem.install_bytes(DATA_OFF, &data);
        let run = t1_once(&mut mem, native_config());
        (run.blocks as u64, run.elapsed)
    });
    let mut mem1 = GuestMem::new();
    mem1.install_words(CODE_OFF, &words);
    mem1.install_bytes(DATA_OFF, &data);
    let native_run = t1_once(&mut mem1, native_config());

    let helper = best_of(|| {
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, &words);
        mem.install_bytes(DATA_OFF, &data);
        let run = t1_once(&mut mem, helper_config());
        (run.blocks as u64, run.elapsed)
    });
    let mut mem2 = GuestMem::new();
    mem2.install_words(CODE_OFF, &words);
    mem2.install_bytes(DATA_OFF, &data);
    let helper_run = t1_once(&mut mem2, helper_config());

    assert_eq!(native_run.native, 4, "ptrue, ld1, add, st1 are native");
    assert_eq!(native_run.helpers, 0, "the native loop uses no helper");
    assert_eq!(helper_run.native, 0);
    assert_eq!(helper_run.helpers, 4, "the helper loop uses four helpers");
    assert_eq!(
        native_run.blocks, 2,
        "the loop block and the trailing svc block"
    );
    assert!(native_run.code_bytes > 0);
    assert!(
        native.1 < helper.1,
        "native loop must beat the helper loop: {:?} vs {:?}",
        native.1,
        helper.1
    );
    let t0_ns = t0_time.as_nanos() as f64 / t0_steps as f64;
    let native_ns = native.1.as_nanos() as f64 / instructions as f64;
    let helper_ns = helper.1.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "native SVE loop ({ITERATIONS} iterations, {instructions} guest instructions):\n           T0            {:>6.2} ns/insn  ({:?})\n           T1 native     {:>6.2} ns/insn  ({:?})  {} bytes, {} native sites\n           T1 helper     {:>6.2} ns/insn  ({:?})  {} bytes, {} helper sites\n           native/T0 {:.2}x  helper/T0 {:.2}x  helper/native {:.2}x",
        t0_ns,
        t0_time,
        native_ns,
        native.1,
        native_run.code_bytes,
        native_run.native,
        helper_ns,
        helper.1,
        helper_run.code_bytes,
        helper_run.helpers,
        t0_ns / native_ns,
        t0_ns / helper_ns,
        helper_ns / native_ns,
    );
}

#[test]
fn sve_logical_loop_native_cost_versus_helper() {
    // The unpredicated logical group in a hot loop: and/orr/eor/bic plus the three immediate
    // forms, one scalar counter and the branch. This is the shape a byte/word copy loop uses.
    const LOGICAL_ITERATIONS: u64 = 4000;
    const LOGICAL_INSTRUCTIONS_PER_ITERATION: u64 = 10;
    let words = vec![
        0x0422_3020, // and z0.d, z1.d, z2.d
        0x0464_3062, // orr z2.d, z3.d, z4.d
        0x04a6_30a4, // eor z4.d, z5.d, z6.d
        0x04e8_30e6, // bic z6.d, z7.d, z8.d
        0x0582_00e8, // and z8.d, z8.d, #0xff
        0x0503_c6e9, // orr z9.d, z9.d, #0xffffffffffffff00
        0x0542_00ea, // eor z10.d, z10.d, #0xff
        0x9100_0400, // add x0, x0, #1
        0xF13E_801F, // cmp x0, #4000
        0x54FF_FEE1, // b.ne 0
        SVC0,
    ];
    let instructions = LOGICAL_ITERATIONS * LOGICAL_INSTRUCTIONS_PER_ITERATION;

    let mut mem0 = GuestMem::new();
    mem0.install_words(CODE_OFF, &words);
    let (t0_steps, t0_time) = best_of(|| t0_once(&mut mem0));

    let mut t0_mem = GuestMem::new();
    t0_mem.install_words(CODE_OFF, &words);
    let (t0_steps2, _) = t0_once(&mut t0_mem);
    assert_eq!(t0_steps, t0_steps2);
    assert!(t0_steps >= instructions, "T0 executed {t0_steps} steps");

    let native = best_of(|| {
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, &words);
        let run = t1_once(&mut mem, native_config());
        (run.blocks as u64, run.elapsed)
    });
    let mut mem1 = GuestMem::new();
    mem1.install_words(CODE_OFF, &words);
    let native_run = t1_once(&mut mem1, native_config());
    assert_eq!(
        native_run.native, 7,
        "the seven logical instructions are native"
    );
    assert_eq!(native_run.helpers, 0, "the native loop uses no helper");

    let helper = best_of(|| {
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, &words);
        let run = t1_once(&mut mem, helper_config());
        (run.blocks as u64, run.elapsed)
    });
    let mut mem2 = GuestMem::new();
    mem2.install_words(CODE_OFF, &words);
    let helper_run = t1_once(&mut mem2, helper_config());
    assert_eq!(helper_run.native, 0);
    assert_eq!(helper_run.helpers, 7, "the helper loop uses seven helpers");

    assert!(
        native.1 < helper.1,
        "the native logical loop must beat the helper loop: {:?} vs {:?}",
        native.1,
        helper.1
    );
    let t0_ns = t0_time.as_nanos() as f64 / t0_steps as f64;
    let native_ns = native.1.as_nanos() as f64 / instructions as f64;
    let helper_ns = helper.1.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "native SVE logical loop ({LOGICAL_ITERATIONS} iterations, {instructions} guest instructions):
           T0            {:>6.2} ns/insn  ({:?})
           T1 native     {:>6.2} ns/insn  ({:?})  {} bytes, {} native sites
           T1 helper     {:>6.2} ns/insn  ({:?})  {} bytes, {} helper sites
           native/T0 {:.2}x  helper/T0 {:.2}x  helper/native {:.2}x",
        t0_ns,
        t0_time,
        native_ns,
        native.1,
        native_run.code_bytes,
        native_run.native,
        helper_ns,
        helper.1,
        helper_run.code_bytes,
        helper_run.helpers,
        t0_ns / native_ns,
        t0_ns / helper_ns,
        helper_ns / native_ns,
    );
}

// ---------------------------------------------------------------------------
// Extended native set: unpredicated arith, SEL/DUP/CMP, FP, SME and fault recovery.
// ---------------------------------------------------------------------------

/// AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D (unpredicated; op 0 = AND, 1 = ORR, 2 = EOR, 3 = BIC).
fn logical_word(op: u32, zd: u32, zn: u32, zm: u32) -> u32 {
    0x0420_3000 | (op << 22) | (zm << 16) | (zn << 5) | zd
}

/// AND/ORR/EOR Zdn.T, Zdn.T, #imm from the raw N:immr:imms field (op 0 = ORR, 1 = EOR, 2 = AND).
fn logical_imm_word(op: u32, n: u32, immr: u32, imms: u32, zdn: u32) -> u32 {
    (0x0500_0000 | (op << 22)) | (n << 17) | (immr << 11) | (imms << 5) | zdn
}

fn arith_word(size: SveSize, sub: bool, zd: u32, zn: u32, zm: u32) -> u32 {
    0x0420_0000 | (u32::from(sub) << 10) | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | zd
}

fn sel_word(size: SveSize, zdn: u32, pg: u32, zn: u32, zm: u32) -> u32 {
    0x0520_C000 | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | (pg << 10) | zdn
}

fn cmp_word(size: SveSize, kind: rox_a64::SveCmpKind, pd: u32, pg: u32, zn: u32, zm: u32) -> u32 {
    let base = match kind {
        rox_a64::SveCmpKind::Eq => 0x2400_A000u32,
        rox_a64::SveCmpKind::Ne => 0x2400_A010,
        rox_a64::SveCmpKind::Gt => 0x2400_8010,
        rox_a64::SveCmpKind::Ge => 0x2400_8000,
        _ => unreachable!(),
    };
    base | (size.log2_bytes() << 22) | (zm << 16) | (pg << 10) | (zn << 5) | pd
}

fn fp_binary_word(size: SveSize, op_sel: u32, zdn: u32, pg: u32, zm: u32) -> u32 {
    0x6500_8000 | (op_sel << 16) | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

fn fma_word(size: SveSize, mls: bool, zdn: u32, pg: u32, zm: u32, za: u32) -> u32 {
    0x6520_0000
        | (u32::from(mls) << 13)
        | (size.log2_bytes() << 22)
        | (zm << 16)
        | (pg << 10)
        | (za << 5)
        | zdn
}

fn zero_word(mask: u8) -> u32 {
    0xC008_0000 | u32::from(mask)
}

#[allow(clippy::too_many_arguments)]
fn mova_word(
    size: SveSize,
    tile: u32,
    off: u32,
    ws: u32,
    vertical: bool,
    pg: u32,
    zr: u32,
    to_vec: bool,
) -> u32 {
    let esz = size.log2_bytes();
    let slot = (tile << (4 - esz)) | off;
    let common = (esz << 22) | (u32::from(vertical) << 15) | ((ws - 12) << 13) | (pg << 10);
    if to_vec {
        0xC002_0000 | common | (slot << 5) | zr
    } else {
        0xC000_0000 | common | (zr << 5) | slot
    }
}

fn every_vl() -> impl Iterator<Item = u32> {
    (128..=2048).step_by(128)
}

fn vl_seed(mut state: CpuState, bits: u32) -> CpuState {
    state.zcr_el1 = bits / 128 - 1;
    state
}

fn z_pattern(size: SveSize, lane: impl Fn(u32) -> u64) -> rox_state::ZReg {
    let mut z = rox_state::ZReg::ZERO;
    let count = 2048 / size.bits();
    for e in 0..count {
        z.set_lane(size, e, lane(e));
    }
    z
}

fn fp32_pattern(lane: impl Fn(u32) -> f32) -> rox_state::ZReg {
    let mut z = rox_state::ZReg::ZERO;
    for e in 0..64 {
        z.set_lane(SveSize::S, e, u64::from(lane(e).to_bits()));
    }
    z
}

fn fp64_pattern(lane: impl Fn(u32) -> f64) -> rox_state::ZReg {
    let mut z = rox_state::ZReg::ZERO;
    for e in 0..32 {
        z.set_lane(SveSize::D, e, lane(e).to_bits());
    }
    z
}

#[test]
fn unpredicated_arith_matches_t0_at_every_vl() {
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        for sub in [false, true] {
            for bits in every_vl() {
                let words = vec![
                    ptrue_word(size, 0, 0b11111),
                    dup_word(size, 0, 2),
                    dup_word(size, 1, 3),
                    arith_word(size, sub, 2, 0, 1),
                    SVC0,
                ];
                let label = format!("arith sub={sub} {} at {bits}", size.suffix());
                let setup = |base: u64| {
                    let mut state = seed(base);
                    // Wrapping operands in every element width.
                    state.x[2] = u64::MAX;
                    state.x[3] = 2;
                    vl_seed(state, bits)
                };
                let native = compare_native(&label, &words, &[], &setup, native_config());
                assert_eq!(
                    native.native, 4,
                    "{label}: ptrue, dups and arith are native"
                );
                assert_eq!(native.helpers, 0, "{label}: no helper needed");
            }
        }
    }
}

/// SDIV/UDIV Zdn.T, Pg/M, Zdn.T, Zm.T (FEAT_SVE2, .S and .D only).
fn div_word(size: SveSize, unsigned: bool, pg: u32, zm: u32, zdn: u32) -> u32 {
    (if unsigned { 0x0495_0000 } else { 0x0494_0000 })
        | (size.log2_bytes() << 22)
        | (pg << 10)
        | (zm << 5)
        | zdn
}

#[test]
fn sve2_divide_uses_the_helper_and_matches_t0() {
    // SDIV/UDIV have no native template yet; the block keeps the single-instruction helper and
    // the interpreter's division semantics (zero divisor, INT_MIN / -1) must match T0.
    for size in [SveSize::S, SveSize::D] {
        for (unsigned, name) in [(false, "sdiv"), (true, "udiv")] {
            for bits in every_vl() {
                let words = vec![
                    ptrue_word(size, 0, 0b11111),
                    div_word(size, unsigned, 0, 3, 1),
                    SVC0,
                ];
                let label = format!("{name}.{} at {bits}", size.suffix());
                let setup = |base: u64| {
                    let mut state = seed(base);
                    state.z[1] = z_pattern(size, |e| {
                        let values = [
                            u64::MAX,
                            0x8000_0000_0000_0000,
                            7,
                            1,
                            0,
                            0xffff_ffff_ffff_fff9,
                            100,
                            0x7fff_ffff_ffff_ffff,
                        ];
                        values[e as usize % values.len()]
                    });
                    state.z[3] = z_pattern(size, |e| {
                        let values = [0u64, u64::MAX, 2, 0, 5, 3, 7, 1];
                        values[e as usize % values.len()]
                    });
                    vl_seed(state, bits)
                };
                let native = compare_native(&label, &words, &[], &setup, native_config());
                assert_eq!(native.native, 1, "{label}: only ptrue is native");
                assert_eq!(native.helpers, 1, "{label}: the divide is a helper");
            }
        }
    }
}

#[test]
fn unpredicated_logical_matches_t0_at_every_vl() {
    // AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D: the class has no predicate and no element size, so the
    // template must replace all 2048 bits of storage below the live VL and zero the rest.
    for bits in every_vl() {
        for (op, name) in [(0u32, "and"), (1, "orr"), (2, "eor"), (3, "bic")] {
            let words = vec![logical_word(op, 0, 1, 2), SVC0];
            let setup = |base: u64| {
                let mut state = seed(base);
                state.z[1] = z_pattern(SveSize::D, |e| {
                    0x00ff_00ff_00ff_00ffu64.wrapping_add(u64::from(e))
                });
                state.z[2] = z_pattern(SveSize::D, |e| 0x0f0f_0f0f_0f0f_0f0fu64 ^ u64::from(e));
                vl_seed(state, bits)
            };
            let label = format!("{name}.d at {bits}");
            let native = compare_native(&label, &words, &[], &setup, native_config());
            assert_eq!(native.native, 1, "{label}: the logical op is native");
            assert_eq!(native.helpers, 0, "{label}: no helper needed");
        }
    }

    // Aliasing shapes and the MOV alias (ORR Zd, Zn, Zn) at every VL.
    for bits in every_vl() {
        for (word, label) in [
            (logical_word(0, 2, 1, 2), "and alias"),
            (logical_word(3, 3, 2, 3), "bic alias"),
            (logical_word(1, 4, 3, 3), "mov alias"),
        ] {
            let words = vec![word, SVC0];
            let setup = |base: u64| {
                let mut state = seed(base);
                state.z[1] = z_pattern(SveSize::D, |e| 0xdead_0000_0000_0001 ^ u64::from(e));
                state.z[2] = z_pattern(SveSize::D, |e| {
                    0x00ff_00ff_00ff_00ffu64.wrapping_add(u64::from(e))
                });
                state.z[3] = z_pattern(SveSize::D, |e| {
                    0xffff_0000_ffff_0000u64.wrapping_mul(e as u64 + 1)
                });
                state.z[4] = z_pattern(SveSize::D, |e| {
                    0x0123_4567_89ab_cdefu64 ^ (u64::from(e) << 32)
                });
                vl_seed(state, bits)
            };
            let label = format!("{label} at {bits}");
            let native = compare_native(&label, &words, &[], &setup, native_config());
            assert_eq!(native.native, 1, "{label}: native");
            assert_eq!(native.helpers, 0);
        }
    }
}

#[test]
fn unpredicated_logical_immediate_matches_t0_at_every_vl() {
    // (op, n, immr, imms, mnemonic, element suffix)
    let immediates = [
        (2u32, 1, 0, 7, "and.d #0xff"),
        (0, 1, 0, 7, "orr.d #0xff"),
        (1, 1, 0, 7, "eor.d #0xff"),
        // .S: the same field with N clear repeats the byte every 32 bits.
        (2, 0, 0, 7, "and.s #0xff"),
        // .B pattern 0x55 (repeat narrower than a byte).
        (2, 0, 0, 0x3c, "and.b #0x55"),
        // .H pattern 0xff.
        (2, 0, 0, 0x27, "and.h #0xff"),
        // 0xfffffffffffffffe (all ones with bit 0 clear).
        (2, 1, 63, 62, "and.d ~1"),
        // ORN/EON are ORR/EOR with the inverted immediate 0xffffffffffffff00.
        (0, 1, 56, 55, "orn.d #0xff"),
        (1, 1, 56, 55, "eon.d #0xff"),
    ];
    for bits in every_vl() {
        for (op, n, immr, imms, name) in immediates {
            let word = logical_imm_word(op, n, immr, imms, 0);
            let words = vec![word, SVC0];
            let setup = |base: u64| {
                let mut state = seed(base);
                state.z[0] = z_pattern(SveSize::D, |e| {
                    0xffff_ffff_ffff_ffffu64 ^ (u64::from(e) << 17)
                });
                vl_seed(state, bits)
            };
            let label = format!("{name} at {bits}");
            let native = compare_native(&label, &words, &[], &setup, native_config());
            assert_eq!(native.native, 1, "{label}: the immediate op is native");
            assert_eq!(native.helpers, 0, "{label}: no helper needed");
        }
    }
}

#[test]
fn sel_dup_and_cmp_match_t0_at_every_vl() {
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        for bits in every_vl() {
            let words = vec![
                ptrue_word(size, 0, 0b00011),
                dup_word(size, 0, 2),
                dup_word(size, 1, 3),
                sel_word(size, 2, 0, 0, 1),
                SVC0,
            ];
            let label = format!("sel {} at {bits}", size.suffix());
            let setup = |base: u64| {
                let mut state = seed(base);
                state.z[2] = rox_state::ZReg::from_bytes(&[0xA5; 256]);
                vl_seed(state, bits)
            };
            let native = compare_native(&label, &words, &[], &setup, native_config());
            assert_eq!(native.native, 4, "{label}: ptrue, dups and sel are native");
            assert_eq!(native.helpers, 0);

            for kind in [
                rox_a64::SveCmpKind::Eq,
                rox_a64::SveCmpKind::Gt,
                rox_a64::SveCmpKind::Ge,
            ] {
                let words = vec![
                    ptrue_word(size, 0, 0b00011),
                    dup_word(size, 0, 2),
                    dup_word(size, 1, 3),
                    cmp_word(size, kind, 1, 0, 0, 1),
                    SVC0,
                ];
                let label = format!("cmp {kind:?} {} at {bits}", size.suffix());
                let setup = |base: u64| {
                    let mut state = seed(base);
                    state.x[2] = (-2i64) as u64;
                    state.x[3] = 3;
                    // Junk predicate bits must be zeroed by Pg/Z.
                    state.p[1] = rox_state::PReg::ALL;
                    vl_seed(state, bits)
                };
                let native = compare_native(&label, &words, &[], &setup, native_config());
                assert_eq!(native.native, 4, "{label}: ptrue, dups and cmp are native");
                assert_eq!(native.helpers, 0);
            }
        }
    }

    // DUP on its own at every VL and size.
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        for bits in every_vl() {
            let words = vec![ptrue_word(size, 0, 0b11111), dup_word(size, 0, 2), SVC0];
            let label = format!("dup {} at {bits}", size.suffix());
            let setup = |base: u64| {
                let mut state = seed(base);
                state.x[2] = 0xDEAD_BEEF_1234_5678;
                vl_seed(state, bits)
            };
            let native = compare_native(&label, &words, &[], &setup, native_config());
            assert_eq!(native.native, 2);
            assert_eq!(native.helpers, 0);
        }
    }
}

#[test]
fn compare_native_writes_the_same_nzcv_as_t0() {
    // SVE predicate compares set PSTATE.NZCV through PredTest(Ones, result, esize); the native
    // template has to compute the same image, and a pre-seeded non-zero NZCV makes a missing
    // update visible.
    use rox_a64::SveCmpKind;
    let cases = [
        (SveCmpKind::Eq, 5u64, 5u64, 0x8000_0000u32, "cmpeq true"),
        (SveCmpKind::Ne, 5, 5, 0x6000_0000, "cmpne false"),
        (SveCmpKind::Gt, 5, 5, 0x6000_0000, "cmpgt false"),
        (SveCmpKind::Ge, 5, 5, 0x8000_0000, "cmpge true"),
        (SveCmpKind::Ne, 5, 6, 0x8000_0000, "cmpne true"),
        (SveCmpKind::Gt, 7, 6, 0x8000_0000, "cmpgt true"),
    ];
    for bits in every_vl() {
        for &(kind, a, b, want, name) in &cases {
            let words = vec![
                ptrue_word(SveSize::S, 0, 0b11111),
                cmp_word(SveSize::S, kind, 1, 0, 2, 3),
                SVC0,
            ];
            let setup = |base: u64| {
                let mut state = seed(base);
                state.nzcv = 0xF000_0000;
                state.z[2] = z_pattern(SveSize::S, |_| a);
                state.z[3] = z_pattern(SveSize::S, |_| b);
                vl_seed(state, bits)
            };
            let label = format!("{name} at {bits}");
            let native = compare_native(&label, &words, &[], &setup, native_config());
            assert_eq!(native.native, 2, "{label}: ptrue and cmp are native");
            assert_eq!(native.helpers, 0, "{label}: no helper needed");
            assert_eq!(native.state.nzcv, want, "{label}: NZCV");
        }
    }
}

#[test]
fn dup_reads_a_dirty_scalar_home() {
    // mov w0, #7 ; dup z0.s, w0 ; dup z1.d, x1 ; svc
    // The scalar write leaves the x0/x1 homes dirty; DUP must broadcast the host home value,
    // not the stale CpuState slot (this is what broke the CLI benchmark before the fix).
    let words = vec![
        0x5280_00E0,
        dup_word(SveSize::S, 0, 0),
        0xD280_0021,
        dup_word(SveSize::D, 1, 1),
        SVC0,
    ];
    let native = compare_native(
        "dup dirty home",
        &words,
        &[],
        &|_base| CpuState::new(),
        native_config(),
    );
    assert_eq!(native.native, 2);
    assert_eq!(native.helpers, 0);
    assert_eq!(native.state.z[0].lane(SveSize::S, 0), 7);
    assert_eq!(native.state.z[1].lane(SveSize::D, 0), 1);
}

#[test]
fn fp_binary_and_fma_fast_path_matches_t0_at_every_vl() {
    for bits in every_vl() {
        // .S values: exact arithmetic, so the fast path must be used.
        let words = vec![
            ptrue_word(SveSize::S, 0, 0b11111),
            fp_binary_word(SveSize::S, 0, 0, 0, 1),
            SVC0,
        ];
        let setup = |base: u64| {
            let mut state = seed(base);
            state.z[0] = fp32_pattern(|e| [1.5f32, -2.25, 3.0, 0.5][(e % 4) as usize]);
            state.z[1] = fp32_pattern(|e| [2.0f32, 0.5, -1.5, 4.0][(e % 4) as usize]);
            vl_seed(state, bits)
        };
        let native = compare_native("fadd.s", &words, &[], &setup, native_config());
        assert_eq!(native.native, 2);
        assert_eq!(native.helpers, 0);
        assert_eq!(
            native.native_fallbacks, 1,
            "one cold fallback site per FP template"
        );

        for (name, sel) in [("fsub", 1u32), ("fmul", 2), ("fdiv", 0xd)] {
            let words = vec![
                ptrue_word(SveSize::S, 0, 0b11111),
                fp_binary_word(SveSize::S, sel, 0, 0, 1),
                SVC0,
            ];
            let setup = |base: u64| {
                let mut state = seed(base);
                state.z[0] = fp32_pattern(|e| [1.5f32, -2.25, 3.0, 0.5][(e % 4) as usize]);
                state.z[1] = fp32_pattern(|e| [2.0f32, 0.5, -1.5, 2.0][(e % 4) as usize]);
                vl_seed(state, bits)
            };
            let native = compare_native(name, &words, &[], &setup, native_config());
            assert_eq!(native.native, 2, "{name}");
            assert_eq!(native.native_fallbacks, 1, "{name}");
        }

        // .D FADD/FMUL.
        for (name, sel) in [("fadd.d", 0u32), ("fmul.d", 2)] {
            let words = vec![
                ptrue_word(SveSize::D, 0, 0b11111),
                fp_binary_word(SveSize::D, sel, 0, 0, 1),
                SVC0,
            ];
            let setup = |base: u64| {
                let mut state = seed(base);
                state.z[0] = fp64_pattern(|e| [1.5f64, -2.25, 3.0, 0.5][(e % 4) as usize]);
                state.z[1] = fp64_pattern(|e| [2.0f64, 0.5, -1.5, 2.0][(e % 4) as usize]);
                vl_seed(state, bits)
            };
            let native = compare_native(name, &words, &[], &setup, native_config());
            assert_eq!(native.native, 2, "{name}");
            assert_eq!(native.native_fallbacks, 1, "{name}");
        }

        // FMLA and FMLS: z0 is the addend, z1 the first multiplicand, z2 the second.
        for (name, mls) in [("fmla", false), ("fmls", true)] {
            let words = vec![
                ptrue_word(SveSize::S, 0, 0b11111),
                fma_word(SveSize::S, mls, 0, 0, 2, 1),
                SVC0,
            ];
            let setup = |base: u64| {
                let mut state = seed(base);
                state.z[0] = fp32_pattern(|e| [0.5f32, 1.25, -2.0, 4.0][(e % 4) as usize]);
                state.z[1] = fp32_pattern(|e| [2.0f32, 0.5, -1.5, 4.0][(e % 4) as usize]);
                state.z[2] = fp32_pattern(|e| [3.0f32, 2.5, 0.25, 0.5][(e % 4) as usize]);
                vl_seed(state, bits)
            };
            let native = compare_native(name, &words, &[], &setup, native_config());
            assert_eq!(native.native, 2, "{name}");
            assert_eq!(native.native_fallbacks, 1, "{name}");
        }
    }
}

#[test]
fn fp_special_values_take_the_helper_and_match_t0() {
    let cases: &[(&str, u32, u32)] = &[
        // (name, f32 binary selector, expected operands)
        ("nan", 0, 0),
        ("div00", 0xd, 0),
        ("overflow", 2, 0),
    ];
    for (name, sel, _) in cases {
        let words = vec![
            ptrue_word(SveSize::S, 0, 0b11111),
            fp_binary_word(SveSize::S, *sel, 0, 0, 1),
            SVC0,
        ];
        let setup = |base: u64| {
            let mut state = seed(base);
            state.z[0] = fp32_pattern(|e| match e % 4 {
                0 => f32::from_bits(0x7FC0_0001), // qNaN
                1 => f32::from_bits(0x7F80_0000), // +inf
                2 => 0.0,
                _ => 3.0,
            });
            state.z[1] = fp32_pattern(|e| match e % 4 {
                0 => 1.0,
                1 => 2.0,
                2 => 0.0,
                _ => f32::from_bits(0x7F80_0000),
            });
            vl_seed(state, 256)
        };
        let native = compare_native(name, &words, &[], &setup, native_config());
        assert_eq!(native.native, 2, "{name}");
        assert!(
            native.native_fallbacks >= 1,
            "{name}: special operands fall back"
        );
    }

    // The non-default FPCR must also take the helper and produce T0's FPSR/rounding.
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        fp_binary_word(SveSize::S, 0, 0, 0, 1),
        SVC0,
    ];
    let setup = |base: u64| {
        let mut state = seed(base);
        state.fpcr = 0x0040_0000; // FZ
        state.z[0] = fp32_pattern(|e| 1.0 + e as f32 * 0.5);
        state.z[1] = fp32_pattern(|_| 3.0);
        vl_seed(state, 256)
    };
    let native = compare_native("fpcr", &words, &[], &setup, native_config());
    assert_eq!(native.native, 2);
    assert!(native.native_fallbacks >= 1);
}

fn sme_seed() -> CpuState {
    let mut state = CpuState::new();
    state.svcr = rox_state::SVCR_SM | rox_state::SVCR_ZA;
    state.svl_bits = 512;
    state.zcr_el1 = 1;
    state
}

#[test]
fn sme_zero_masks_match_t0() {
    for mask in [0x00u8, 0x02, 0x11, 0x55, 0xaa, 0xff] {
        let words = vec![zero_word(mask), SVC0];
        let label = format!("zero {mask:#04x}");
        let setup = |_base: u64| {
            let mut state = sme_seed();
            state.za.bytes.fill(0x5a);
            state
        };
        let native = compare_native(&label, &words, &[], &setup, native_config());
        assert_eq!(native.native, 1, "{label}: zero is native");
        assert_eq!(native.helpers, 0);
    }

    // ZERO with PSTATE.ZA clear traps through the helper, not silently.
    let words = vec![zero_word(0xff), SVC0];
    let setup = |_base: u64| {
        let mut state = CpuState::new();
        state.za.bytes.fill(0x5a);
        state
    };
    let (error, _stats) = run_t1_error(&words, &[], setup, native_config());
    assert!(
        matches!(error, rox_t1::T1Error::HelperFault { .. }),
        "{error:?}"
    );
}

#[test]
fn sme_mova_matches_t0_across_sizes_slices_and_directions() {
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let esz = size.log2_bytes();
        let rows_per_tile = 64u32 >> esz;
        for vertical in [false, true] {
            for ws in [12u32, 13, 14] {
                for index in [0u32, 1] {
                    let off = index % rows_per_tile.min(2);
                    let to_vec_words = vec![
                        ptrue_word(size, 0, 0b01010),
                        mova_word(size, 0, off, ws, vertical, 0, 1, true),
                        SVC0,
                    ];
                    let from_vec_words = vec![
                        ptrue_word(size, 0, 0b10101),
                        mova_word(size, 0, off, ws, vertical, 0, 0, false),
                        SVC0,
                    ];
                    let label = format!(
                        "mova {} vertical={vertical} ws={ws} off={off}",
                        size.suffix()
                    );
                    let setup = |_base: u64| {
                        let mut state = sme_seed();
                        state.za.bytes.fill(0x11);
                        state.x[12] = index as u64;
                        state.x[13] = index as u64;
                        state.x[14] = index as u64;
                        state.x[15] = index as u64;
                        state.z[0] = z_pattern(size, |e| 0x1000 + u64::from(e));
                        state.z[1] = z_pattern(size, |e| 0xDEAD_0000 + u64::from(e));
                        state.z[2] = z_pattern(size, |e| 0x2000 + u64::from(e));
                        state.p[0] = rox_state::PReg::ALL;
                        state
                    };
                    let native =
                        compare_native(&label, &to_vec_words, &[], &setup, native_config());
                    assert_eq!(native.native, 2, "{label}: ptrue and mova are native");
                    assert_eq!(native.helpers, 0);

                    let native =
                        compare_native(&label, &from_vec_words, &[], &setup, native_config());
                    assert_eq!(native.native, 2, "{label}: ptrue and mova are native");
                    assert_eq!(native.helpers, 0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sign-extending contiguous loads and LD1R: the page probe covers these forms too.
// ---------------------------------------------------------------------------

/// Sign-extending contiguous load key: (msize, esize) -> opcode.
fn signed_ld1_key(msize: SveSize, esize: SveSize) -> u32 {
    match (msize, esize) {
        (SveSize::B, SveSize::S) => 0xA5A0_0000,
        (SveSize::B, SveSize::D) => 0xA580_0000,
        (SveSize::H, SveSize::S) => 0xA520_0000,
        (SveSize::H, SveSize::D) => 0xA500_0000,
        (SveSize::S, SveSize::D) => 0xA480_0000,
        _ => panic!("no sign-extending form {msize:?}->{esize:?}"),
    }
}

/// LD1SB/SH/SW {Zt.T}, Pg/Z, [Xn, #imm, MUL VL].
fn signed_ld1_imm_word(msize: SveSize, esize: SveSize, pg: u32, rn: u32, zt: u32, imm: i32) -> u32 {
    signed_ld1_key(msize, esize) | ((imm as u32 & 0xf) << 16) | 0xA000 | (pg << 10) | (rn << 5) | zt
}

/// LD1SB/SH/SW {Zt.T}, Pg/Z, [Xn, Xm].
fn signed_ld1_scalar_word(
    msize: SveSize,
    esize: SveSize,
    pg: u32,
    rn: u32,
    zt: u32,
    rm: u32,
) -> u32 {
    signed_ld1_key(msize, esize) | (rm << 16) | 0x4000 | (pg << 10) | (rn << 5) | zt
}

/// LD1RB/H/W/D {Zt.T}, Pg/Z, [Xn, #imm].
fn ld1r_word(msize: SveSize, pg: u32, rn: u32, zt: u32, imm: u32) -> u32 {
    let base = match msize {
        SveSize::B => 0x8440_8000,
        SveSize::H => 0x84C0_A000,
        SveSize::S => 0x8540_C000,
        SveSize::D => 0x85C0_E000,
    };
    base | (imm << 16) | (pg << 10) | (rn << 5) | zt
}

fn signed_data_image() -> Vec<u8> {
    // Alternating high-bit-set bytes so a missing sign extension is visible.
    (0..DATA_BYTES)
        .map(|i| {
            let base = (i as u8).wrapping_mul(37);
            if i % 3 == 0 { base | 0x80 } else { base }
        })
        .collect()
}

#[test]
fn sign_extending_ld1_matches_t0_at_every_vl() {
    let pairs = [
        (SveSize::B, SveSize::S),
        (SveSize::B, SveSize::D),
        (SveSize::H, SveSize::S),
        (SveSize::H, SveSize::D),
        (SveSize::S, SveSize::D),
    ];
    let data = signed_data_image();
    for bits in every_vl() {
        for (msize, esize) in pairs {
            for (name, predicate) in [("all", 0b11111u32), ("vl3", 0b00011)] {
                for scalar_index in [false, true] {
                    let load = if scalar_index {
                        signed_ld1_scalar_word(msize, esize, 0, 1, 0, 5)
                    } else {
                        signed_ld1_imm_word(msize, esize, 0, 1, 0, 2)
                    };
                    let words = vec![ptrue_word(esize, 0, predicate), load, SVC0];
                    let label =
                        format!("ld1s {msize:?}->{esize:?} {name} scalar={scalar_index} at {bits}");
                    let setup = |base: u64| {
                        let mut state = seed(base);
                        // The scalar offset register points at the start (Xm << log2(msize)).
                        state.x[5] = 0;
                        state.z[0] = rox_state::ZReg::from_bytes(&[0xA5; 256]);
                        vl_seed(state, bits)
                    };
                    let native = compare_native(&label, &words, &data, &setup, native_config());
                    assert_eq!(native.native, 2, "{label}: ptrue and ld1s are native");
                    assert_eq!(native.helpers, 0, "{label}: no helper needed");
                }
            }
        }
    }
}

#[test]
fn ld1r_matches_t0_at_every_vl_and_predicate() {
    let data = signed_data_image();
    for bits in every_vl() {
        for msize in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            for (name, predicate) in [
                ("all", 0b11111u32),
                ("vl3", 0b00011),
                ("vl1", 0b00001),
                ("none", 0b00000),
            ] {
                let words = vec![
                    ptrue_word(msize, 0, predicate),
                    ld1r_word(msize, 0, 1, 0, 3),
                    SVC0,
                ];
                let label = format!("ld1r {msize:?} {name} at {bits}");
                let setup = |base: u64| {
                    let mut state = seed(base);
                    state.z[0] = rox_state::ZReg::from_bytes(&[0xA5; 256]);
                    vl_seed(state, bits)
                };
                let native = compare_native(&label, &words, &data, &setup, native_config());
                assert_eq!(native.native, 2, "{label}: ptrue and ld1r are native");
                assert_eq!(native.helpers, 0, "{label}: no helper needed");
            }
        }
    }
}

#[test]
fn ld1r_empty_predicate_does_not_touch_an_unmapped_page() {
    // The architectural access only happens when at least one lane is active, so a fully
    // masked LD1R over an unmapped page must complete natively without probing.
    let mut mem = GuestMem::new();
    let words = vec![ld1r_word(SveSize::S, 0, 1, 0, 0), SVC0];
    mem.install_words(CODE_OFF, &words);
    let mut state = seed(mem.base());
    state.x[1] = mem.base() + common::MEM_SIZE as u64;
    state.z[0] = rox_state::ZReg::from_bytes(&[0xA5; 256]);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(native_config());
    let mut blocks = HashMap::new();
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("compile at {pc:#x}: {error}"));
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("the empty-predicate load must not fault");
        if !exit.is_continue() {
            break;
        }
    }
    let stats = jit.stats();
    assert_eq!(stats.native_sve_sites, 1, "ld1r is native");
    // The template has one cold fallback site (compile-time count); the empty predicate run
    // never takes it.
    assert_eq!(stats.native_sve_fallbacks, 1);
    assert_eq!(
        state.z[0].to_bytes(),
        [0u8; 256],
        "the destination is zeroed"
    );

    // The same address with one active lane is a real access and must fault through the
    // helper, not the host.
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b00001),
        ld1r_word(SveSize::S, 0, 1, 0, 0),
        SVC0,
    ];
    let setup = |base: u64| {
        let mut state = seed(base);
        state.x[1] = base + common::MEM_SIZE as u64;
        state
    };
    let (error, stats) = run_t1_error(&words, &[], setup, native_config());
    assert!(
        matches!(error, rox_t1::T1Error::HelperFault { .. }),
        "{error:?}"
    );
    assert!(stats.native_sve_fallbacks >= 1);
}

#[test]
fn sign_extending_and_ld1r_faults_become_helper_faults() {
    // LD1SB with every lane active over the end of the mapping: the probe fails before the
    // first host access and the helper reports the interpreter's trap.
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        signed_ld1_imm_word(SveSize::B, SveSize::S, 0, 1, 0, 0),
        SVC0,
    ];
    let setup = |base: u64| {
        let mut state = seed(base);
        state.x[1] = base + common::MEM_SIZE as u64;
        state
    };
    let (error, stats) = run_t1_error(&words, &[], setup, native_config());
    assert!(
        matches!(error, rox_t1::T1Error::HelperFault { .. }),
        "{error:?}"
    );
    assert_eq!(stats.native_sve_sites, 2, "ptrue and ld1sb are native");
    assert!(stats.native_sve_fallbacks >= 1);

    // A partial predicate that only covers mapped bytes succeeds natively even though the
    // full VL range would cross the end of the mapping: the probe reads VL bytes, so this is
    // the conservative case and the result must still match T0.
    let data = signed_data_image();
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b00001),
        signed_ld1_imm_word(SveSize::B, SveSize::S, 0, 1, 0, 0),
        SVC0,
    ];
    let native = compare_native(
        "ld1sb partial",
        &words,
        &data,
        &|base| seed(base),
        native_config(),
    );
    assert_eq!(native.native, 2);
}

#[test]
fn mixed_logical_and_memory_native_block_matches_t0() {
    let data = signed_data_image();
    let words = vec![
        0x9100_0400, // add x0, x0, #1
        ptrue_word(SveSize::D, 0, 0b11111),
        logical_word(0, 0, 1, 2),
        ld1r_word(SveSize::D, 0, 1, 3, 1),
        logical_imm_word(2, 1, 0, 7, 0),
        signed_ld1_imm_word(SveSize::B, SveSize::S, 0, 1, 4, 0),
        0x04e2_3020, // bic z0.d, z1.d, z2.d
        logical_imm_word(0, 1, 56, 55, 3),
        0x9100_0400, // add x0, x0, #1
        SVC0,
    ];
    let setup = |base: u64| {
        let mut state = seed(base);
        state.z[1] = z_pattern(SveSize::D, |e| {
            0x00ff_00ff_00ff_00ffu64.wrapping_add(u64::from(e))
        });
        state.z[2] = z_pattern(SveSize::D, |e| 0x0f0f_0f0f_0f0f_0f0fu64 ^ u64::from(e));
        vl_seed(state, 256)
    };
    let native = compare_native(
        "mixed logical/memory",
        &words,
        &data,
        &setup,
        native_config(),
    );
    assert_eq!(native.state.x[0], 2);
    assert_eq!(
        native.native, 7,
        "ptrue, the three logical ops, ld1r, ld1sb and bic are native"
    );
    assert_eq!(native.helpers, 0);
}
// ---------------------------------------------------------------------------
// Page-probe recovery: an unmapped guest page must become HelperFault, not SIGSEGV.
// ---------------------------------------------------------------------------

fn run_t1_error(
    words: &[u32],
    data: &[u8],
    setup: impl Fn(u64) -> CpuState,
    config: T1Config,
) -> (rox_t1::T1Error, rox_t1::T1Stats) {
    let (mut mem, _initial) = prepare(words, data);
    let mut state = alias_v(setup(mem.base()));
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the block must translate");
    let error = jit
        .run_block_with_mem(&block, &mut state, &mut mem)
        .expect_err("an unmapped page must fault");
    (error, jit.stats())
}

#[test]
fn contiguous_ld1_st1_fault_becomes_helper_fault() {
    for store in [false, true] {
        let words = vec![
            ptrue_word(SveSize::S, 0, 0b11111),
            ldst_imm_word(SveSize::S, store, 0, 1, 0, 0),
            SVC0,
        ];
        let label = if store { "st1 fault" } else { "ld1 fault" };
        let setup = |base: u64| {
            let mut state = seed(base);
            // One byte past the end of the identity-mapped test memory: reads and writes are
            // both out of range, and no host instruction may touch the address.
            state.x[1] = base + common::MEM_SIZE as u64;
            state
        };
        let (error, stats) = run_t1_error(&words, &[], setup, native_config());
        match error {
            rox_t1::T1Error::HelperFault { pc, trap } => {
                assert!(pc != 0, "{label}: fault pc");
                assert!(
                    trap.is_some(),
                    "{label}: the interpreter records a memory trap"
                );
            }
            other => panic!("{label}: expected HelperFault, got {other:?}"),
        }
        assert_eq!(
            stats.native_sve_sites, 2,
            "{label}: ptrue and ld/st are native"
        );
        assert!(
            stats.native_sve_fallbacks >= 1,
            "{label}: the probe took the fallback"
        );
    }

    // The helper-only configuration reports the same fault; this is the reference behaviour
    // the native probe has to preserve.
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        ldst_imm_word(SveSize::S, false, 0, 1, 0, 0),
        SVC0,
    ];
    let setup = |base: u64| {
        let mut state = seed(base);
        state.x[1] = base + common::MEM_SIZE as u64;
        state
    };
    let (error, _stats) = run_t1_error(&words, &[], setup, helper_config());
    assert!(
        matches!(error, rox_t1::T1Error::HelperFault { .. }),
        "{error:?}"
    );
}

#[test]
fn mixed_scalar_native_fp_and_memory_block_matches_t0() {
    let words = vec![
        0x9100_0400, // add x0, x0, #1
        ptrue_word(SveSize::S, 0, 0b11111),
        dup_word(SveSize::S, 0, 2),
        dup_word(SveSize::S, 1, 3),
        arith_word(SveSize::S, false, 2, 0, 1),
        sel_word(SveSize::S, 3, 0, 1, 2),
        fp_binary_word(SveSize::S, 0, 3, 0, 2),
        ldst_imm_word(SveSize::S, true, 0, 4, 3, 0),
        0x9100_0400, // add x0, x0, #1
        SVC0,
    ];
    let data = data_image();
    let setup = |base: u64| {
        let mut state = seed(base);
        state.z[0] = fp32_pattern(|_| 1.5);
        state.z[1] = fp32_pattern(|_| 2.25);
        state.z[2] = fp32_pattern(|_| 3.0);
        state.z[3] = fp32_pattern(|_| 4.5);
        vl_seed(state, 256)
    };
    let native = compare_native("mixed fp", &words, &data, &setup, native_config());
    assert_eq!(native.state.x[0], 2);
    assert_eq!(
        native.native, 7,
        "ptrue, dups, arith, sel, fadd and st1 are native"
    );
    assert_eq!(native.helpers, 0);
    assert!(native.native_fallbacks >= 1);
}

/// The single instructions with an AVX2 fast path at the 256-bit VL ([rox_t1] `sve_fast`).
const FAST_CASES: &[(u32, &str)] = &[
    (0x25a7_1cc1, "whilelo p1.s, x6, x7"),
    (0x2567_0cc2, "whilelo p2.h, w6, w7"),
    (0x25e7_14c3, "whilelt p3.d, x6, x7"),
    (0x2527_0cd1, "whilels p1.b, w6, w7"),
    (0x25a7_14d2, "whilele p2.s, x6, x7"),
    (0x0480_0020, "add z0.s, p0/m, z0.s, z1.s"),
    (0x0441_0462, "sub z2.h, p1/m, z2.h, z3.h"),
    (0x04da_08a4, "and z4.d, p2/m, z4.d, z5.d"),
    (0x0418_0ce6, "orr z6.b, p3/m, z6.b, z7.b"),
    (0x04d9_0041, "eor z1.d, p0/m, z1.d, z2.d"),
    (0x0488_0483, "smax z3.s, p1/m, z3.s, z4.s"),
    (0x044a_08c5, "smin z5.h, p2/m, z5.h, z6.h"),
    (0x0409_0c07, "umax z7.b, p3/m, z7.b, z0.b"),
    (0x048b_0020, "umin z0.s, p0/m, z0.s, z1.s"),
    (0x0490_0462, "mul z2.s, p1/m, z2.s, z3.s"),
    (0x0450_08a4, "mul z4.h, p2/m, z4.h, z5.h"),
    (0x04e0_00e6, "add z6.d, z7.d, z0.d"),
    (0x0423_0441, "sub z1.b, z2.b, z3.b"),
    (0x0426_30a4, "and z4.d, z5.d, z6.d"),
    (0x0461_3007, "orr z7.d, z0.d, z1.d"),
    (0x04a4_3062, "eor z2.d, z3.d, z4.d"),
    (0x04e7_30c5, "bic z5.d, z6.d, z7.d"),
    (0x0580_00e0, "and z0.s, z0.s, #0xff"),
    (0x0500_0c01, "orr z1.h, z1.h, #0x8000"),
    (0x0540_0782, "eor z2.b, z2.b, #0x55"),
    (0x0485_4083, "mla z3.s, p0/m, z4.s, z5.s"),
    (0x0440_64e6, "mls z6.h, p1/m, z7.h, z0.h"),
    (0x0482_c861, "mad z1.s, p2/m, z2.s, z3.s"),
    (0x0463_9ca4, "lsl z4.s, z5.s, #3"),
    (0x0431_94e6, "lsr z6.h, z7.h, #15"),
    (0x0461_9020, "asr z0.s, z1.s, #31"),
    (0x04a0_9462, "lsr z2.d, z3.d, #64"),
    (0x04a7_9c83, "lsl z3.d, z4.d, #7"),
    (0x0420_bcc5, "movprfx z5, z6"),
    (
        0x2481_a001,
        "cmpeq p1.s, p0/z, z0.s, z1.s  // note: SVE `movprfx' compatible instruction expected",
    ),
    (0x2443_8452, "cmpgt p2.h, p1/z, z2.h, z3.h"),
    (0x24c5_8883, "cmpge p3.d, p2/z, z4.d, z5.d"),
    (0x2500_8cd1, "cmpne p1.b, p3/z, z6.b, #0"),
    (0x259d_20e2, "cmplt p2.s, p0/z, z7.s, #-3"),
    (0x2545_2413, "cmple p3.h, p1/z, z0.h, #5"),
    (0x25df_8821, "cmpeq p1.d, p2/z, z1.d, #-1"),
    (0x05a4_c062, "sel z2.s, p0, z3.s, z4.s"),
    (0x0565_c4c5, "mov z5.h, p1/m, z6.h"),
    (0xa545_4020, "ld1w {z0.s}, p0/z, [x1, x5, lsl #2]"),
    (0xa5e1_a421, "ld1d {z1.d}, p1/z, [x1, #1, mul vl]"),
    (0xa405_4022, "ld1b {z2.b}, p0/z, [x1, x5]"),
    (0xa4af_a023, "ld1h {z3.h}, p0/z, [x1, #-1, mul vl]"),
    (0xa425_4024, "ld1b {z4.h}, p0/z, [x1, x5]"),
    (0xa5a2_a025, "ld1sb {z5.s}, p0/z, [x1, #2, mul vl]"),
    (0xa505_4026, "ld1sh {z6.d}, p0/z, [x1, x5, lsl #1]"),
    (0xa481_a087, "ld1sw {z7.d}, p0/z, [x4, #1, mul vl]"),
    (0xa560_a080, "ld1w {z0.d}, p0/z, [x4]"),
    (0xe545_4480, "st1w {z0.s}, p1, [x4, x5, lsl #2]"),
    (0xe5e1_e881, "st1d {z1.d}, p2, [x4, #1, mul vl]"),
    (0xe405_4082, "st1b {z2.b}, p0, [x4, x5]"),
    (0xe421_e083, "st1b {z3.h}, p0, [x4, #1, mul vl]"),
    (0xe4c5_4084, "st1h {z4.s}, p0, [x4, x5, lsl #1]"),
    (0xe560_e085, "st1w {z5.d}, p0, [x4]"),
    (0x6580_8020, "fadd z0.s, p0/m, z0.s, z1.s"),
    (0x65c1_8462, "fsub z2.d, p1/m, z2.d, z3.d"),
    (0x6582_88a4, "fmul z4.s, p2/m, z4.s, z5.s"),
    (0x65cd_80e6, "fdiv z6.d, p0/m, z6.d, z7.d"),
    (0x65da_8000, "fmul z0.d, p0/m, z0.d, #0.5"),
    (0x6598_8421, "fadd z1.s, p1/m, z1.s, #1.0"),
    (0x65db_8002, "fsubr z2.d, p0/m, z2.d, #0.5"),
    (0x6599_8023, "fsub z3.s, p0/m, z3.s, #1.0"),
    (0x659a_8024, "fmul z4.s, p0/m, z4.s, #2.0"),
    (0x65a7_00c5, "fmla z5.s, p0/m, z6.s, z7.s"),
    (0x65e2_2420, "fmls z0.d, p1/m, z1.d, z2.d"),
    (0x65a5_8083, "fmad z3.s, p0/m, z4.s, z5.s"),
    (0x65e0_a8e6, "fmsb z6.d, p2/m, z7.d, z0.d"),
];

/// A small deterministic generator for the fast-path cases.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random element of `bits` width: mostly finite normal values of moderate magnitude, with
/// zeros, infinities, NaNs, subnormals and the smallest normal mixed in.
fn random_fp(rng: &mut Rng, bits: u32) -> u64 {
    let (exp_bits, man_bits) = if bits == 64 { (11, 52) } else { (8, 23) };
    let bias = (1u64 << (exp_bits - 1)) - 1;
    let sign = rng.below(2) << (bits - 1);
    let man = rng.next() & ((1u64 << man_bits) - 1);
    match rng.below(40) {
        0 => sign,                                                           // zero
        1 => sign | (((1u64 << exp_bits) - 1) << man_bits),                  // infinity
        2 => sign | (((1u64 << exp_bits) - 1) << man_bits) | 1 | (man >> 1), // NaN
        3 => sign | (man >> 3),                                              // subnormal
        4 => sign | (1u64 << man_bits),                                      // smallest normal
        _ => {
            let exp = bias - 8 + rng.below(16);
            sign | (exp << man_bits) | man
        }
    }
}

fn random_state(rng: &mut Rng, base: u64, fp: Option<u32>, bits: u32) -> CpuState {
    let mut state = seed(base);
    for z in 0..8 {
        let mut reg = rox_state::ZReg::ZERO;
        match fp {
            Some(width) => {
                let size = if width == 64 { SveSize::D } else { SveSize::S };
                for e in 0..2048 / width {
                    reg.set_lane(size, e, random_fp(rng, width));
                }
            }
            None => {
                for e in 0..32 {
                    // Small values now and then, so the compares and min/max see ties.
                    let value = if rng.below(4) == 0 {
                        rng.below(7).wrapping_sub(3)
                    } else {
                        rng.next()
                    };
                    reg.set_lane(SveSize::D, e, value);
                }
            }
        }
        state.z[z] = reg;
    }
    for p in 0..4 {
        let mut reg = rox_state::PReg::ZERO;
        let kind = rng.below(3);
        let prefix = rng.below(u64::from(bits / 8) + 1) as u32;
        for bit in 0..256 {
            let on = match kind {
                0 => true,
                1 => rng.below(2) == 1,
                _ => bit < prefix,
            };
            reg.set_bit(bit, on);
        }
        state.p[p] = reg;
    }
    state.x[5] = rng.below(16);
    let limits = [
        0u64,
        1,
        5,
        7,
        8,
        31,
        u64::from(u32::MAX),
        u64::from(u32::MAX) - 3,
        i32::MAX as u64,
        i64::MAX as u64,
        u64::MAX,
        u64::MAX - 2,
        (-5i64) as u64,
    ];
    state.x[6] = limits[rng.below(limits.len() as u64) as usize];
    state.x[7] = if rng.below(2) == 0 {
        limits[rng.below(limits.len() as u64) as usize]
    } else {
        state.x[6].wrapping_add(rng.below(40))
    };
    state.fpsr = if rng.below(4) == 0 { 0 } else { 0x10 };
    state.fpcr = if rng.below(8) == 0 { 1 << 24 } else { 0 };
    vl_seed(state, bits)
}

#[test]
fn avx2_fast_paths_match_t0_on_random_state() {
    let config = T1Config {
        sve_fast_memory: true,
        ..native_config()
    };
    let mut data = vec![0u8; 0x800];
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for byte in data.iter_mut() {
        *byte = rng.next() as u8;
    }
    for &(word, name) in FAST_CASES {
        let fp = if name.starts_with('f') {
            Some(if name.contains(".d") { 64 } else { 32 })
        } else {
            None
        };
        // (VL bits, streaming): the three specialised lengths, the generic path at 1024, and
        // streaming mode at the 512-bit SVL.
        for (bits, streaming) in [
            (128, false),
            (256, false),
            (512, false),
            (1024, false),
            (512, true),
        ] {
            for round in 0..12 {
                let words = [word, SVC0];
                let rng_seed = u64::from(word) ^ (u64::from(bits) << 40) ^ (round << 52) | 1;
                let setup = |base: u64| {
                    let mut state = random_state(&mut Rng(rng_seed), base, fp, bits);
                    if streaming {
                        state.zcr_el1 = 0;
                        state.svcr = rox_state::SVCR_SM;
                        state.svl_bits = bits;
                    }
                    state
                };
                let label = format!("{name} vl={bits} streaming={streaming} round={round}");
                let outcome = compare_native(&label, &words, &data, &setup, config);
                assert_eq!(outcome.refused, 0, "{label}: refused");
            }
        }
    }
}

#[test]
fn smopa_d_fast_path_matches_t0_on_random_state() {
    let cases: &[(u32, &str)] = &[
        (0xa0c1_2000, "smopa za0.d, p0/m, p1/m, z0.h, z1.h"),
        (0xa0c7_6895, "smops za5.d, p2/m, p3/m, z4.h, z7.h"),
        (0xa0c6_00c7, "smopa za7.d, p0/m, p0/m, z6.h, z6.h"),
    ];
    let config = T1Config {
        sve_fast_memory: true,
        ..native_config()
    };
    for &(word, name) in cases {
        for round in 0..24u64 {
            let words = [word, SVC0];
            let setup = |base: u64| {
                let mut rng = Rng(u64::from(word) ^ (round << 40) | 1);
                let mut state = random_state(&mut rng, base, None, 512);
                // Halfword extremes, -32768 in about one Zn in three.
                for z in 0..8 {
                    for e in 0..128 {
                        let lane = match rng.below(100) {
                            0 => 0x8000,
                            1 => 0x7FFF,
                            _ => rng.next() & 0xFFFF,
                        };
                        state.z[z].set_lane(SveSize::H, e, lane);
                    }
                }
                state.svcr = rox_state::SVCR_SM | rox_state::SVCR_ZA;
                for (i, byte) in state.za.bytes.iter_mut().enumerate() {
                    *byte = (i as u64).wrapping_mul(0x9E37_79B9) as u8 ^ rng.next() as u8;
                }
                state
            };
            let label = format!("{name} round={round}");
            let outcome = compare_native(&label, &words, &[], &setup, config);
            assert_eq!(outcome.refused, 0, "{label}: refused");
        }
    }
}

// ------------------------------------------------------------------ modern-persona fast paths

/// The vector lengths the personas' string routines run at, plus a generic one and streaming
/// mode: (VL bits, streaming).
const STRING_VLS: [(u32, bool); 5] = [
    (128, false),
    (256, false),
    (512, false),
    (1024, false),
    (512, true),
];

fn string_state(rng: &mut Rng, base: u64, bits: u32, streaming: bool) -> CpuState {
    let mut state = random_state(rng, base, None, bits);
    if streaming {
        state.zcr_el1 = 0;
        state.svcr = rox_state::SVCR_SM;
        state.svl_bits = bits;
    }
    state
}

fn random_data(seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed | 1);
    (0..0x1000).map(|_| rng.next() as u8).collect()
}

/// NEON writes mark their Z register stale instead of rewriting it (the lazy V/Z alias); an
/// SVE instruction that follows must see the NEON value with zeros above bit 127, a NEON
/// *read* must leave a live upper Z half alone, and the state the block leaves behind must be
/// the interpreter's bit for bit, storage above the vector length included.
#[test]
fn lazy_v_z_alias_matches_t0_on_random_state() {
    let words = [
        0x4e08_0c44, // dup v4.2d, x2
        0x04e3_0084, // add z4.d, z4.d, z3.d
        0x4ea4_1c85, // mov v5.16b, v4.16b
        0x04e5_00a5, // add z5.d, z5.d, z5.d
        0x9e67_0063, // fmov d3, x3
        0x04a3_30c6, // eor z6.d, z6.d, z3.d
        0x4e22_8427, // add v7.16b, v1.16b, v2.16b
        0x0467_3021, // orr z1.d, z1.d, z7.d
        0x3dc0_0022, // ldr q2, [x1]
        0x0420_0442, // sub z2.b, z2.b, z0.b
        0xe400_e082, // st1b {z2.b}, p0, [x4]
        SVC0,
    ];
    let data = random_data(0x51CE);
    for cache in [true, false] {
        let config = T1Config {
            sve_fast_memory: true,
            neon_vreg_cache: cache,
            ..native_config()
        };
        for (bits, streaming) in STRING_VLS {
            for round in 0..16u64 {
                let setup = |base: u64| {
                    let mut rng = Rng((round << 32) ^ u64::from(bits) | 1);
                    string_state(&mut rng, base, bits, streaming)
                };
                let label = format!("alias vl={bits} sm={streaming} cache={cache} #{round}");
                let outcome = compare_native(&label, &words, &data, &setup, config);
                assert_eq!(outcome.refused, 0, "{label}: refused");
            }
        }
    }
}

/// The WHILELO-governed byte loads and stores of an SVE memcpy/memset tail, for every length
/// from nothing to past two vectors: a partial predicate takes the fast paths (a masked
/// whole-vector load, an exact-length overlapping store) instead of the element loop.
#[test]
fn partial_byte_loads_and_stores_match_t0() {
    let words = [
        0x0420_e3e6, // cntb x6
        0x2522_1fe0, // whilelo p0.b, xzr, x2
        0x2522_1cc1, // whilelo p1.b, x6, x2
        0xe400_e082, // st1b {z2.b}, p0, [x4]
        0xa401_a423, // ld1b {z3.b}, p1/z, [x1, #1, mul vl]
        0xe401_e483, // st1b {z3.b}, p1, [x4, #1, mul vl]
        0xa400_a423, // ld1b {z3.b}, p1/z, [x1]
        0xa4a0_a825, // ld1h {z5.h}, p2/z, [x1]
        0xe4a0_e885, // st1h {z5.h}, p2, [x4]
        SVC0,
    ];
    let data = random_data(0xB17E);
    let config = T1Config {
        sve_fast_memory: true,
        ..native_config()
    };
    for (bits, streaming) in STRING_VLS {
        for length in 0..=u64::from(bits / 4) + 3 {
            for round in 0..2u64 {
                let setup = |base: u64| {
                    let mut rng = Rng((length << 20) ^ (round << 40) ^ u64::from(bits) | 1);
                    let mut state = string_state(&mut rng, base, bits, streaming);
                    state.x[2] = length;
                    // An odd address now and then, and a base without a host home.
                    state.x[1] += rng.below(9);
                    state.x[4] += rng.below(9);
                    state
                };
                let label = format!("tail vl={bits} sm={streaming} len={length} #{round}");
                let outcome = compare_native(&label, &words, &data, &setup, config);
                assert_eq!(outcome.refused, 0, "{label}: refused");
                if bits <= 512 {
                    assert_eq!(
                        outcome.helpers, 0,
                        "{label}: every instruction has a template"
                    );
                }
            }
        }
    }
}

/// CNTx/INCx/DECx with the ALL pattern are inline (the helper only in streaming mode).
#[test]
fn element_counts_are_inline_and_match_t0() {
    let words = [
        0x0420_e3e6, // cntb x6
        0x04e2_e3e3, // cntd x3, all, mul #3
        0x0460_e3e7, // cnth x7
        0x0430_e3e5, // incb x5
        0x04b1_e7e5, // decw x5, all, mul #2
        0x04f0_e3e6, // incd x6
        0x8b06_00e8, // add x8, x7, x6
        SVC0,
    ];
    for bits in every_vl() {
        for streaming in [false, true] {
            if streaming && !bits.is_power_of_two() {
                continue;
            }
            let setup = |base: u64| {
                let mut state = vl_seed(seed(base), bits);
                state.nzcv = 0x9000_0000;
                if streaming {
                    state.zcr_el1 = 1;
                    state.svcr = rox_state::SVCR_SM;
                    state.svl_bits = bits;
                }
                state
            };
            let label = format!("counts vl={bits} sm={streaming}");
            let outcome = compare_native(&label, &words, &[], &setup, native_config());
            assert_eq!(outcome.refused, 0, "{label}: refused");
            assert_eq!(outcome.helpers, 0, "{label}: inline templates");
            assert_eq!(
                outcome.state.x[3],
                u64::from(bits / 64) * 3,
                "{label}: cntd x3, all, mul #3"
            );
        }
    }
}

/// The FEAT_MOPS sequences: every length across the inline thresholds, disjoint buffers at odd
/// alignments and overlapping ones in both directions, against the interpreter's memory,
/// option A registers and NZCV.
#[test]
fn mops_sequences_match_t0() {
    const CPYF: [u32; 3] = [0x1901_0440, 0x1941_0440, 0x1981_0440];
    const CPY: [u32; 3] = [0x1d01_0440, 0x1d41_0440, 0x1d81_0440];
    const SET: [u32; 3] = [0x19c3_0440, 0x19c3_4440, 0x19c3_8440];
    let data = random_data(0x0705);
    let lengths = [
        0u64, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 63, 64, 65, 95, 96, 97, 127, 128,
        129, 255, 256, 300, 777,
    ];
    // Destination minus source: disjoint either way, and overlaps of every flavour.
    let distances: [i64; 15] = [
        0x900, -0x900, 0, 1, -1, 3, -3, 8, -8, 16, -17, 31, -32, 33, -64,
    ];
    for (name, sequence) in [("cpyf", CPYF), ("cpy", CPY), ("set", SET)] {
        // The whole sequence, and the prologue alone (its intermediate registers).
        for count in [3usize, 1] {
            let mut words = sequence[..count].to_vec();
            words.push(SVC0);
            for &length in &lengths {
                for &distance in &distances {
                    for align in [0u64, 1, 13] {
                        let setup = |base: u64| {
                            let mut state = seed(base);
                            let source = base + DATA_OFF as u64 + 0xA00 + align;
                            state.x[1] = source;
                            state.x[0] = source.wrapping_add(distance as u64);
                            state.x[2] = length;
                            state.x[3] = 0xFFFF_FF00 | (length ^ align);
                            state.nzcv = 0xF000_0000;
                            state
                        };
                        let label = format!("{name}x{count} n={length} d={distance} a={align}");
                        let outcome =
                            compare_native(&label, &words, &data, &setup, native_config());
                        assert_eq!(outcome.refused, 0, "{label}: refused");
                        assert_eq!(outcome.helpers, 0, "{label}: inline templates");
                        assert_eq!(outcome.state.x[2], 0, "{label}: Xn");
                        assert_eq!(outcome.state.nzcv, 0, "{label}: NZCV");
                    }
                }
            }
        }
    }
}

/// A sequence resumed in its main or epilogue instruction (after a signal, say) still has
/// work to do: the inline `Xn == 0` test must send it to the helper.
#[test]
fn mops_main_and_epilogue_finish_a_resumed_sequence() {
    let data = random_data(0xE910);
    for word in [
        0x1941_0440u32, // cpyfm [x0]!, [x1]!, x2!
        0x1981_0440,    // cpyfe
        0x1d41_0440,    // cpym
        0x1d81_0440,    // cpye
        0x19c3_4440,    // setm [x0]!, x2!, x3
        0x19c3_8440,    // sete
    ] {
        for remaining in [0u64, 1, 9, 40, 300] {
            for backward in [false, true] {
                // Only a move (CPYM/CPYE) has a backward form.
                if backward && word >> 24 != 0x1d {
                    continue;
                }
                let words = [word, SVC0];
                let setup = |base: u64| {
                    let mut state = seed(base);
                    let source = base + DATA_OFF as u64 + 0x200;
                    let destination = base + DATA_OFF as u64 + 0x900;
                    if backward {
                        // Option A backward form: the pointers at the start, Xn bytes left.
                        state.x[0] = destination;
                        state.x[1] = source;
                        state.x[2] = remaining;
                    } else {
                        // Forward form: the pointers at the end, Xn = -remaining.
                        state.x[0] = destination + remaining;
                        state.x[1] = source + remaining;
                        state.x[2] = remaining.wrapping_neg();
                    }
                    state.x[3] = 0x5A;
                    state.nzcv = 0x2000_0000;
                    state
                };
                let label = format!("{word:#010x} remaining={remaining} backward={backward}");
                let outcome = compare_native(&label, &words, &data, &setup, native_config());
                assert_eq!(outcome.refused, 0, "{label}: refused");
            }
        }
    }
}

/// The first-fault register as a predicate (SETFFR, WRFFR, RDFFR, RDFFRS) and the LDFF1 loads
/// of an SVE string loop, with random predicates and a random FFR (bits above the vector
/// length included: every write goes through the live length).
#[test]
fn first_fault_fast_paths_match_t0() {
    let words = [
        0xa405_6022, // ldff1b {z2.b}, p0/z, [x1, x5]
        0x2558_f001, // rdffrs p1.b, p0/z
        0x2528_9060, // wrffr p3.b
        0xa4a5_6823, // ldff1h {z3.h}, p2/z, [x1, x5, lsl #1]
        0x2519_f002, // rdffr p2.b
        0x2518_f023, // rdffr p3.b, p1/z
        0xa545_6024, // ldff1w {z4.s}, p0/z, [x1, x5, lsl #2]
        0xa5e5_6485, // ldff1d {z5.d}, p1/z, [x4, x5, lsl #3]
        0x252c_9000, // setffr
        0xa41f_6c86, // ldff1b {z6.b}, p3/z, [x4, xzr]
        0x2558_f001, // rdffrs p1.b, p0/z
        SVC0,
    ];
    let data = random_data(0xFF12);
    let config = T1Config {
        sve_fast_memory: true,
        ..native_config()
    };
    for (bits, streaming) in STRING_VLS {
        for round in 0..24u64 {
            let setup = |base: u64| {
                let mut rng = Rng((round << 24) ^ u64::from(bits) ^ 0xF0F0 | 1);
                let mut state = string_state(&mut rng, base, bits, streaming);
                for bit in 0..256 {
                    state.ffr.set_bit(bit, rng.below(3) != 0);
                }
                // Now and then a vector that crosses a page boundary (the generic path).
                if rng.below(4) == 0 {
                    state.x[1] = (state.x[1] | 0xFFF) - rng.below(40);
                }
                state.nzcv = 0x6000_0000;
                state
            };
            let label = format!("ldff vl={bits} sm={streaming} #{round}");
            let outcome = compare_native(&label, &words, &data, &setup, config);
            assert_eq!(outcome.refused, 0, "{label}: refused");
        }
    }
}
