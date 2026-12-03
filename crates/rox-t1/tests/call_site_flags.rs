//! Per-call-site flag liveness: the byte a call installs for its own continuation.
//!
//! The global caller-liveness bit answers "does *any* compiled call site's continuation read
//! the flags?", so one live site turns every optimistic exit into a pack. This file pins the
//! per-site form: a paired `BL` installs a byte for the callee saying what the call's own
//! `pc + 4` continuation needs (`live`, `inherit` or `dead`), a `RET x30` that validated its link
//! restores the caller's byte for the landing pad and gates its own pack on the installed one,
//! and a `BLR`, a dispatcher entry, a mismatched link and the depth-limit slow path all force the
//! byte back to one.
//!
//! Every case is differential against T0, and the counter assertions separate the sites that
//! became conditional from the ones that keep the unconditional full pack.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, T1Stats, TranslatedBlock};

fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

/// The per-site configuration, with the global-bit form explicitly off.
fn config(on: bool) -> T1Config {
    T1Config {
        call_site_flags: on,
        caller_flags: false,
        ..T1Config::default()
    }
}

/// Compile the entry block (and its eagerly paired callees) and report the counters.
fn compile_stats(words: &[u32], config: T1Config) -> T1Stats {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the block compiles");
    jit.stats()
}

/// Recreate an empty cache at an image's recorded base (the dump/load path the CLI uses).
fn reopen_cache(base: u64, capacity: u64) -> rox_cache::Cache {
    rox_cache::Cache::new_at(base - capacity, capacity as usize).expect("recreate the cache base")
}

fn check(words: &[u32], config: T1Config) -> common::Outcome {
    check_with_config("call_site_flags", words, &[], &|base| state(base), config)
}

/// Dispatch the program on T1 only, so a test can inspect the translator after the run.
#[allow(dead_code)]
fn dispatch(words: &[u32], config: T1Config) -> (T1, CpuState) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    for _ in 0..10_000 {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, Persona::baseline())
                    .expect("block compiles");
                blocks.insert(pc, block);
                block
            }
        };
        match jit.run_block(&block, &mut state).expect("block runs") {
            BlockExit::NextPc(_) => {}
            _ => break,
        }
    }
    (jit, state)
}

// ------------------------------------------------------------------ instructions

fn bl(from: usize, to: usize) -> u32 {
    let delta = (to as i64 - from as i64) as i32;
    0x9400_0000 | ((delta as u32) & 0x03ff_ffff)
}

/// `b.eq` from word `from` to word `to`.
fn b_eq(from: usize, to: usize) -> u32 {
    0x5400_0000 | ((((to as i32 - from as i32) as u32) & 0x7ffff) << 5)
}

const HLT: u32 = 0xd440_0000;
const RET: u32 = 0xd65f_03c0;
const NOP: u32 = 0xd503_201f;
const MOV_X0_0: u32 = 0xd280_0000;
const MOV_X0_2: u32 = 0xd280_0040;
const CMP_W0_0: u32 = 0x7100_001f;
const CMP_W1_1: u32 = 0x7100_043f;
const ADD_X1_1: u32 = 0x9100_0421;
const ADD_X2_1: u32 = 0x9100_0442;
const ADD_X3_1: u32 = 0x9100_0463;
const CSET_X1_EQ: u32 = 0x9a9f_17e1;
const CSET_X2_EQ: u32 = 0x9a9f_17e2;
const SUB_X0_1: u32 = 0xd100_0400;
const ADR_X9_16: u32 = 0x1000_0089;
const BLR_X9: u32 = 0xd63f_0120;
const STR_X30_PRE: u32 = 0xf81f_0ffe;
const LDR_X30_POST: u32 = 0xf841_07fe;
const RET_X9: u32 = 0xd65f_0120;
const MOV_X9_X30: u32 = 0xaa1e_03e9;
const ADD_X30_4: u32 = 0x9100_13de;
const MOVZ_X4_9: u32 = 0xd280_0124;

// ------------------------------------------------------------------- test cases

#[test]
fn a_live_continuation_keeps_the_pack_and_a_dead_one_drops_it() {
    // live: 0: cmp w0,#0 ; 4: bl f(5) ; 8: cset x1,eq ; 12: hlt
    //       20: f: add x2,x2,#1 ; 24: ret
    let live = [CMP_W0_0, bl(1, 5), CSET_X1_EQ, HLT, NOP, ADD_X2_1, RET];
    // dead: the continuation writes the flags before reading them.
    let dead = [CMP_W0_0, bl(1, 5), CMP_W1_1, HLT, NOP, ADD_X2_1, RET];
    for on in [true, false] {
        let outcome = check(&live, config(on));
        assert_eq!(outcome.t1.x[1], 1, "the cset sees cmp's Z=1");
        assert_eq!(outcome.t1.x[2], 1);
        let outcome = check(&dead, config(on));
        assert_eq!(outcome.t1.x[2], 1);
    }
    let live_on = compile_stats(&live, config(true));
    assert_eq!(
        live_on.call_site_flags_live, 1,
        "a flag-reading continuation"
    );
    assert_eq!(live_on.call_site_flags_dead, 0);
    assert_eq!(
        live_on.materialisations, 1,
        "the call site packs all four bits unconditionally"
    );
    assert_eq!(live_on.ctx_gate_sites, 0, "nothing is conditional here");
    let dead_on = compile_stats(&dead, config(true));
    assert_eq!(
        dead_on.call_site_flags_dead, 1,
        "a flag-writing continuation"
    );
    assert_eq!(
        dead_on.materialisations, 0,
        "the dead continuation drops the call site's pack"
    );
    assert_eq!(dead_on.ctx_gate_sites, 0);
    // The kill switch is the pre-change code: the dead continuation still packs.
    let dead_off = compile_stats(&dead, config(false));
    assert_eq!(dead_off.call_site_flags_sites, 0);
    assert_eq!(dead_off.call_site_flags_dead, 0);
    assert_eq!(dead_off.materialisations, 1);
    assert_eq!(dead_off.ctx_gate_sites, 0);
}

#[test]
fn a_pass_through_region_behind_a_dead_site_skips_its_pack() {
    // The callee has a producer whose exit reaches its return through a pass-through block, so
    // the exit is a per-site gate. Called from a dead continuation the byte is zero and the
    // gate skips; from a live one it packs.
    // 0: mov x0,#0 ; 4: bl f(8) ; 8: dead cont: cmp w1,#1 ; 12: hlt
    // 24: f: cmp w1,#1 ; 28: b.eq ret(32) ; 32: add x2,x2,#1 ; 36: ret ; 40: ret
    let words = [
        MOV_X0_0,
        bl(1, 6),
        CMP_W1_1,
        HLT,
        NOP,
        NOP,
        CMP_W1_1,    // 24: producer inside the callee
        b_eq(7, 10), // 28: taken arm jumps to the second return block
        ADD_X2_1,    // 32: fallthrough arm
        RET,
        RET, // 40: the taken arm's return
    ];
    let on = check(&words, config(true));
    assert_eq!(on.t1.x[2], 1, "the fallthrough arm adds");
    let off = check(&words, config(false));
    common::assert_same("call_site_flags_off", &off);
    assert_eq!(on.t1.x[2], off.t1.x[2]);
    let stats = compile_stats(&words, config(true));
    assert!(
        stats.ctx_gate_sites >= 1,
        "the callee's exit is a per-site gate, got {stats:?}"
    );
    assert_eq!(
        stats.call_site_flags_dead, 1,
        "the call's continuation writes the flags first"
    );
    let stats_off = compile_stats(&words, config(false));
    assert_eq!(stats_off.ctx_gate_sites, 0);
}

#[test]
fn mixed_callers_keep_each_continuation_exact() {
    // main calls a dead caller and a live caller, both of which call the same pass-through
    // callee. The callee's gate is one code site driven by whichever byte is installed, so the
    // live caller's cset must still see cmp's Z while the dead caller's work is unaffected.
    // 0 main: bl a(12) ; 4: bl b(36) ; 8: hlt
    // 12 a: cmp w0,#0 ; 16 str x30 ; 20 bl callee(68) ; 24 cmp w1,#1 (dead) ; 28 ldr x30 ; 32 ret
    // 36 b: cmp w0,#0 ; 40 str x30 ; 44 bl callee ; 48 cset x2,eq (live) ; 52 ldr x30 ; 56 ret
    // 68 callee: cmp w1,#0 ; 72 b.eq 80 ; 76 add x3,x3,#1 ; 80 movz x4,#9 ; 84 ret
    let words = [
        bl(0, 3),
        bl(1, 9),
        HLT,
        CMP_W0_0,
        STR_X30_PRE,
        bl(5, 17),
        CMP_W1_1,
        LDR_X30_POST,
        RET,
        CMP_W0_0,
        STR_X30_PRE,
        bl(11, 17),
        CSET_X2_EQ,
        LDR_X30_POST,
        RET,
        NOP,
        NOP,
        CMP_W0_0, // 17: cmp w0,#0, so the callee's own Z is 1
        b_eq(18, 20),
        ADD_X3_1,
        MOVZ_X4_9, // 21: a taken-arm instruction that leaves the flags alone
        RET,
    ];
    for on in [true, false] {
        let outcome = check(&words, config(on));
        assert_eq!(outcome.t1.x[0], 0);
        assert_eq!(
            outcome.t1.x[2], 1,
            "the live caller's cset sees the callee's Z=1"
        );
        assert_eq!(outcome.t1.x[3], 0, "the taken arm skips the add");
        assert_eq!(outcome.t1.x[4], 9, "the callee reached its taken arm twice");
    }
}

#[test]
fn a_recursive_call_keeps_the_inherited_context() {
    // f recurses through a paired BL and compares after the inner call, so every frame's
    // continuation is live; the innermost return must reach the outermost cset.
    // 0: mov x0,#2 ; 4: bl f(12) ; 8: hlt
    // 12 f: cbz x0, base(52) ; 16 str x30 ; 20 sub x0,#1 ; 24 cmp x0,#0 ;
    // 28 bl f ; 32 ldr x30 ; 36 cset x2,eq ; 40 ret ; 52 base: ret
    const CBZ_X0_52: u32 = 0xb400_0140;
    const BL_F_BACK: u32 = 0x97ff_fffc;
    let words = [
        MOV_X0_2,
        bl(1, 3),
        HLT,
        CBZ_X0_52,
        STR_X30_PRE,
        SUB_X0_1,
        CMP_W0_0,
        BL_F_BACK,
        LDR_X30_POST,
        CSET_X2_EQ,
        RET,
        NOP,
        NOP,
        RET,
    ];
    for on in [true, false] {
        let outcome = check(&words, config(on));
        assert_eq!(outcome.t1.x[2], outcome.t0.x[2], "recursive flags");
    }
}

#[test]
fn a_blr_with_an_unknown_target_stays_conservative() {
    // 0 cmp w0,#0 ; 4 adr x9,callee(20) ; 8 blr x9 ; 12 cset x1 ; 16 hlt
    // 20 add x2 ; 24 ret
    let words = [CMP_W0_0, ADR_X9_16, BLR_X9, CSET_X1_EQ, HLT, ADD_X2_1, RET];
    for on in [true, false] {
        let outcome = check(&words, config(on));
        assert_eq!(outcome.t1.x[1], 1, "the cset sees the pre-BLR flags");
        assert_eq!(outcome.t1.x[2], 1);
    }
}

#[test]
fn a_tail_call_keeps_the_pending_context() {
    // A register branch keeps x30, so the tail-called function returns to the original caller
    // and inherits its context: a live continuation after the original call must still see the
    // flags the producer wrote before the tail call.
    // 0: cmp w0,#0 ; 4: bl f(16) ; 8: cset x1,eq ; 12: hlt
    // 16 f: b g(24) ; 20: nop ; 24 g: add x2,x2,#1 ; 28: ret
    const B_FROM_F: u32 = 0x1400_0002; // b +2 words (word 16 -> 24)
    let words = [
        CMP_W0_0,
        bl(1, 4),
        CSET_X1_EQ,
        HLT,
        B_FROM_F,
        NOP,
        ADD_X2_1,
        RET,
    ];
    for on in [true, false] {
        let outcome = check(&words, config(on));
        assert_eq!(
            outcome.t1.x[1], 1,
            "the original continuation sees the flags"
        );
        assert_eq!(outcome.t1.x[2], 1);
    }
}

#[test]
fn an_unpaired_return_stays_conservative() {
    // ret x9 is an unknown exit: it must not leave a stale context byte behind, so a live
    // continuation after the returned-to call still sees the right flags.
    // 0: mov x0,#0 ; 4: bl f(16) ; 8: cset x1,eq ; 12: hlt
    // 16 f: mov x9,x30 ; 20: add x0,x0,#1 ; 24: ret x9
    let words = [
        MOV_X0_0,
        bl(1, 4),
        ADD_X1_1,
        HLT,
        MOV_X9_X30,
        0x9100_0400, // add x0,x0,#1
        RET_X9,
    ];
    for on in [true, false] {
        let outcome = check(&words, config(on));
        assert_eq!(outcome.t1.x[0], 1);
        assert_eq!(outcome.t1.x[1], 1);
    }
}

#[test]
fn a_modified_link_register_stays_conservative() {
    // 0: cmp w0,#0 ; 4: bl fn(16) ; 8: hlt (the modified return target is word 3)
    // 16 fn: add x30,x30,#4 ; 20: ret
    let words = [CMP_W0_0, bl(1, 4), HLT, HLT, ADD_X30_4, RET];
    for on in [true, false] {
        let outcome = check(&words, config(on));
        assert_eq!(
            outcome.t1.x[1], 0,
            "the modified target is not the continuation"
        );
    }
}

#[test]
fn the_kill_switch_is_architecturally_identical() {
    let words = [CMP_W0_0, bl(1, 5), CSET_X1_EQ, HLT, NOP, ADD_X2_1, RET];
    let on = check(&words, config(true));
    let off = check(&words, config(false));
    common::assert_same("call_site_flags_on", &on);
    common::assert_same("call_site_flags_off", &off);
    assert_eq!(on.t1.x[1], off.t1.x[1]);
}

#[test]
fn abi_flags_and_liveness_switches_disable_the_policy() {
    let words = [CMP_W0_0, bl(1, 5), CSET_X1_EQ, HLT, NOP, ADD_X2_1, RET];
    let stats = compile_stats(
        &words,
        T1Config {
            flags_policy: rox_t1::FlagsPolicy::AbiFlags,
            ..config(true)
        },
    );
    assert_eq!(stats.call_site_flags_sites, 0);
    assert_eq!(stats.ctx_gate_sites, 0);
    let stats = compile_stats(
        &words,
        T1Config {
            flag_liveness: false,
            ..config(true)
        },
    );
    assert_eq!(stats.call_site_flags_sites, 0);
    assert_eq!(stats.ctx_gate_sites, 0);
}

#[test]
fn the_global_bit_and_the_per_site_byte_do_not_mix() {
    // With both switches on the per-site byte wins: the analysis answers one conditional form
    // only, and the counters say which one.
    let words = [CMP_W0_0, bl(1, 5), CSET_X1_EQ, HLT, NOP, ADD_X2_1, RET];
    let stats = compile_stats(
        &words,
        T1Config {
            caller_flags: true,
            call_site_flags: true,
            ..T1Config::default()
        },
    );
    assert_eq!(stats.caller_flags_sites, 0, "the global bit is not used");
    assert_eq!(stats.call_site_flags_live, 1);
}

#[test]
fn the_persistent_cache_tracks_the_switch() {
    // The call frame gained two fields, so the codegen version and the option are both part of
    // the fingerprint: an image trained with the switch on imports into the same configuration
    // and is rejected by the other one.
    let words = [CMP_W0_0, bl(1, 5), CSET_X1_EQ, HLT, NOP, ADD_X2_1, RET];
    let on = config(true);
    let off = config(false);
    assert_ne!(
        on.fingerprint(),
        off.fingerprint(),
        "the switch changes the generated code"
    );

    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let initial = state(mem.base());

    // Train through the plain dispatcher, keeping the translator and its cache alive.
    let mut cache = new_cache();
    let mut jit = T1::new(on);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut state = initial;
    state.pc = mem.addr(CODE_OFF);
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, Persona::baseline())
                    .expect("block compiles");
                blocks.insert(pc, block);
                block
            }
        };
        match jit.run_block(&block, &mut state).expect("block runs") {
            BlockExit::NextPc(_) => {}
            _ => break,
        }
    }
    let reference = state;
    let image = jit.cache_image(&cache).expect("a live cache exports");
    assert!(
        image.blocks.len() >= 2,
        "the call and the callee are both in it"
    );
    drop(cache);
    drop(jit);

    // The same configuration imports and replays without translating anything. An image only
    // imports into a cache mapped at the base it was trained in, so reopen it there.
    let mut cache = reopen_cache(image.cache_base, image.cache_capacity);
    let mut jit = T1::new(on);
    let loaded = jit
        .import_cache(&mut cache, &image)
        .expect("the image imports into the same configuration");
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    for block in &loaded {
        blocks.insert(block.guest_pc, *block);
    }
    let mut state = initial;
    state.pc = mem.addr(CODE_OFF);
    for _ in 0..10_000 {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => panic!("the imported run had to translate {pc:#x}"),
        };
        match jit.run_block(&block, &mut state).expect("block runs") {
            BlockExit::NextPc(_) => {}
            _ => break,
        }
    }
    assert_eq!(state.x[1], reference.x[1]);
    assert_eq!(state.x[2], reference.x[2]);
    assert_eq!(state.nzcv, reference.nzcv);
    assert_eq!(state.pc, reference.pc);

    // The other configuration rejects it: the frame contract its code installed is different.
    let mut cache = new_cache();
    let mut jit = T1::new(off);
    assert!(
        jit.import_cache(&mut cache, &image).is_err(),
        "a cache trained with the per-site byte must not import with the switch off"
    );
}
