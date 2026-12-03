//! The per-PC decoded-block cache: reuse, invalidation, the kill switch and SMC visibility.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache, run_with_config};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config};

/// movz x0,#1
const MOVZ_ONE: u32 = 0xd280_0020;
/// movz x0,#2
const MOVZ_TWO: u32 = 0xd280_0040;
/// hlt #0
const HLT: u32 = 0xd440_0000;
/// add x0,x0,#1 ; cmp x0,#3 ; b.ne -4 ; hlt (a flag-carrying self loop).
const LOOP: &[u32] = &[0x91000400, 0xf1000c1f, 0x54ffffc1, 0xd4400000];

fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

/// A translator with chaining off, so one compile produces exactly one block and no eager
/// callee translation perturbs the decode counters.
fn unchained() -> T1Config {
    T1Config {
        chain: false,
        ..T1Config::default()
    }
}

fn compile_one(words: &[u32], config: T1Config) -> (GuestMem, rox_cache::Cache, CpuState, T1) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    (mem, new_cache(), state, T1::new(config))
}

#[test]
fn a_second_compile_of_the_same_pc_hits_the_cache() {
    let (mem, mut cache, state, mut jit) = compile_one(&[MOVZ_ONE, HLT], unchained());
    let first = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("first compile");
    let stats = jit.decode_cache_stats();
    assert_eq!(stats.misses, 1, "the first compile decodes the block once");
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.entries, 1);

    let second = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("second compile");
    let stats = jit.decode_cache_stats();
    assert_eq!(stats.misses, 1, "the second compile must not decode again");
    assert_eq!(
        stats.hits, 0,
        "the block is resident, so the second compile hands it back without a lookup"
    );
    assert_eq!(stats.entries, 1);
    assert_eq!(first.entry, second.entry, "the same translated block");
    assert_eq!(first.guest_bytes, second.guest_bytes);
}

#[test]
fn reset_chains_clears_the_decode_cache() {
    let (mem, mut cache, state, mut jit) = compile_one(&[MOVZ_ONE, HLT], unchained());
    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("compile");
    assert_eq!(jit.decode_cache_stats().entries, 1);

    jit.reset_chains();
    let stats = jit.decode_cache_stats();
    assert_eq!(stats.entries, 0, "reset must drop every decoded block");
    assert_eq!(stats.hits, 0, "reset must also clear the counters");
    assert_eq!(stats.misses, 0);

    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("compile after reset");
    let stats = jit.decode_cache_stats();
    assert_eq!(stats.misses, 1, "the block is decoded again after reset");
    assert_eq!(stats.entries, 1);
}

#[test]
fn a_different_code_cache_invalidates_the_entries() {
    let (mem, mut cache_a, state, mut jit) = compile_one(&[MOVZ_ONE, HLT], unchained());
    jit.compile(&mut cache_a, &state, &mem, state.pc, Persona::baseline())
        .expect("compile into cache A");
    assert_eq!(jit.decode_cache_stats().entries, 1);

    let mut cache_b = new_cache();
    jit.compile(&mut cache_b, &state, &mem, state.pc, Persona::baseline())
        .expect("compile into cache B");
    let stats = jit.decode_cache_stats();
    assert_eq!(
        stats.entries, 1,
        "the rebind drops the old entry and stores the new decode"
    );
    assert_eq!(
        stats.misses, 2,
        "the first compile against cache B is a miss"
    );
    assert_eq!(stats.hits, 0, "the old cache's entry must not be reused");
}

#[test]
fn decode_caches_do_not_cross_translator_instances() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &[MOVZ_ONE, HLT]);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut first = T1::new(unchained());
    let mut second = T1::new(unchained());
    first
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("first translator compiles");
    second
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("second translator compiles");
    assert_eq!(first.decode_cache_stats().misses, 1);
    assert_eq!(first.decode_cache_stats().hits, 0);
    assert_eq!(second.decode_cache_stats().misses, 1);
    assert_eq!(second.decode_cache_stats().hits, 0);
}

#[test]
fn a_changed_guest_word_is_seen_after_reset() {
    let (mut mem, mut cache, state, mut jit) = compile_one(&[MOVZ_ONE, HLT], unchained());
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("first compile");
    let mut run = state;
    jit.run_block(&block, &mut run).expect("first run");
    assert_eq!(run.x[0], 1);

    // The guest rewrites its own code. The contract is that SMC is unsupported until the
    // caller resets: without reset, the cached decode still speaks for the old word.
    mem.install_words(CODE_OFF, &[MOVZ_TWO, HLT]);
    let stale = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("second compile");
    // The resident block is handed back: no decode lookup at all.
    assert_eq!(jit.decode_cache_stats().hits, 0);
    let mut run = state;
    jit.run_block(&stale, &mut run).expect("stale run");
    assert_eq!(run.x[0], 1, "without reset the cached words are used");

    jit.reset_chains();
    let fresh = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("compile after reset");
    assert_eq!(
        jit.decode_cache_stats().misses,
        1,
        "reset clears the counters too, so the next compile is a fresh miss"
    );
    let mut run = state;
    jit.run_block(&fresh, &mut run).expect("fresh run");
    assert_eq!(run.x[0], 2, "after reset the rewritten word is translated");
}

#[test]
fn kill_switch_still_translates_correctly() {
    let config = T1Config {
        decode_cache: false,
        ..T1Config::default()
    };
    let outcome = check_with_config(
        "decode_cache_off_loop",
        LOOP,
        &[],
        &|base| state(base),
        config,
    );
    assert_eq!(outcome.t1.x[0], 3, "the loop still runs three times");
    assert_eq!(outcome.t1.nzcv & (1 << 30), 1 << 30, "Z is set on exit");
}

#[test]
fn kill_switch_disables_reuse_but_not_generated_code() {
    let mut on = T1Config {
        chain: false,
        ..T1Config::default()
    };
    on.decode_cache = true;
    let (mem, mut cache, state, mut jit) = compile_one(LOOP, on);
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("cache on compile");
    let on_stats = jit.stats();
    let on_bytes = cache.used();
    let on_lookups = jit.decode_cache_stats();

    let mut off = on;
    off.decode_cache = false;
    let mut cache_off = new_cache();
    let mut jit_off = T1::new(off);
    let block_off = jit_off
        .compile(&mut cache_off, &state, &mem, state.pc, Persona::baseline())
        .expect("cache off compile");
    assert_eq!(
        jit_off.stats(),
        on_stats,
        "the kill switch must not change translation stats or code shape"
    );
    assert_eq!(cache_off.used(), on_bytes, "same generated code size");
    assert_eq!(block.kind, block_off.kind);
    assert_eq!(block.guest_bytes, block_off.guest_bytes);
    // The loop block itself and its flag-analysis successor (the HLT fallthrough) are decoded
    // once each. The self edge of the B.cond is answered from the summary just recorded for the
    // compiled block, so it needs no cache probe at all.
    assert_eq!(on_lookups.entries, 2);
    assert_eq!(on_lookups.misses, 2);
    assert_eq!(on_lookups.hits, 0);

    // The disabled cache decodes per lookup and retains nothing.
    jit_off
        .compile(&mut cache_off, &state, &mem, state.pc, Persona::baseline())
        .expect("second compile with the cache off");
    let off_lookups = jit_off.decode_cache_stats();
    assert_eq!(off_lookups.hits, 0, "nothing is ever served from the cache");
    assert_eq!(
        off_lookups.misses, 2,
        "the first compile decodes the loop block and its HLT successor; the second compile \
         returns the resident block without decoding"
    );
    assert_eq!(off_lookups.entries, 0, "nothing is retained");
}

#[test]
fn a_run_through_the_dispatcher_matches_t0_with_the_default_cache() {
    // The same program with the default (cache on) configuration: translation, flag summaries
    // and chaining all consume the cached decode without changing the result.
    let outcome = run_with_config(LOOP, &[], &|base| state(base), T1Config::default());
    common::assert_same("decode_cache_on_loop", &outcome);
    assert!(matches!(outcome.t1_exit, BlockExit::Stop { .. }));
}
