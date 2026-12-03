//! Caller-continuation flag liveness.
//!
//! A `RET x30` is an unknown exit to the old analysis, so every pack on a path to a return was
//! paid conservatively. These tests pin the replacement: the return follows the `pc + 4`
//! continuations of its known `BL` call sites, an all-dead continuation skips the pack, an
//! all-live one keeps it, a late caller flips the monotone caller-liveness bit without
//! recompiling anything, and an unknown caller (a `BLR` target, a modified link register, a
//! `BR`) stays conservative. Every case is differential against T0, and the counter assertions
//! separate the conditional sites from the unconditional packs.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, T1Stats, TranslatedBlock};

fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

/// The global-bit configuration: this file pins the *monotone* form, so the per-call-site
/// byte (which is strictly more precise and would win over it) is switched off.
fn config(caller_flags: bool) -> T1Config {
    T1Config {
        caller_flags,
        call_site_flags: false,
        ..T1Config::default()
    }
}

/// Compile the block at CODE_OFF (and its eagerly paired callees) and report the counters.
fn compile_stats(words: &[u32], config: T1Config) -> (T1Stats, bool, u64) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the block compiles");
    (jit.stats(), jit.caller_flags_live(), jit.late_callers())
}

fn check(words: &[u32], config: T1Config) -> common::Outcome {
    check_with_config("caller_flags", words, &[], &|base| state(base), config)
}

/// Dispatch the program on T1 only, so a test can inspect the translator after the run.
fn dispatch(words: &[u32], config: T1Config) -> (T1, CpuState) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: std::collections::HashMap<u64, TranslatedBlock> =
        std::collections::HashMap::new();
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

/// `bl` from word index `from` to word index `to`.
fn bl(from: usize, to: usize) -> u32 {
    let delta = (to as i64 - from as i64) as i32;
    0x9400_0000 | ((delta as u32) & 0x03ff_ffff)
}

const HLT: u32 = 0xd440_0000;
const RET: u32 = 0xd65f_03c0;
const MOV_X0_2: u32 = 0xd280_0040;
const CMP_W0_0: u32 = 0x7100_001f;
const ADD_X1_1: u32 = 0x9100_0421;
const ADD_X2_1: u32 = 0x9100_0442;
const ADD_X3_1: u32 = 0x9100_0463;
const CSET_X1_EQ: u32 = 0x9a9f_17e1;
const CSET_X2_EQ: u32 = 0x9a9f_17e2;
const SUB_X0_1: u32 = 0xd100_0400;
const ADR_X9_16: u32 = 0x1000_0089;
const BLR_X9: u32 = 0xd63f_0120;

// ------------------------------------------------------------------- test cases

#[test]
fn live_caller_continuation_keeps_the_flags() {
    // 0: cmp w0,#0 ; 4: bl callee(16) ; 8: cset x1,eq ; 12: hlt
    // 16: add x2,x2,#1 ; 20: ret
    let words = [CMP_W0_0, bl(1, 4), CSET_X1_EQ, HLT, ADD_X2_1, RET];
    for caller_flags in [true, false] {
        for chain in [true, false] {
            for pairing in [true, false] {
                let outcome = check_with_config(
                    "live_caller",
                    &words,
                    &[],
                    &|base| state(base),
                    T1Config {
                        caller_flags,
                        call_site_flags: false,
                        chain,
                        call_pairing: pairing,
                        ..T1Config::default()
                    },
                );
                assert_eq!(outcome.t1.x[1], 1, "the cset must see cmp's Z=1");
                assert_eq!(outcome.t1.x[2], 1);
            }
        }
    }
    let (stats, live, _) = compile_stats(&words, config(true));
    assert!(stats.caller_flags_sites > 0, "the return is optimistic");
    assert!(live, "a flag-reading continuation must turn the bit on");
    assert_eq!(stats.caller_flags_bumps, 1);
    let (stats, _, _) = compile_stats(&words, config(false));
    assert_eq!(
        stats.caller_flags_sites, 0,
        "the kill switch removes the site"
    );
}

#[test]
fn dead_caller_continuation_skips_the_pack() {
    // 0: cmp w0,#0 ; 4: bl callee(20) ; 8: add x1,x1,#1 ; 12: cmp w0,#0 ; 16: hlt
    // 20: add x2,x2,#1 ; 24: ret
    let words = [CMP_W0_0, bl(1, 5), ADD_X1_1, CMP_W0_0, HLT, ADD_X2_1, RET];
    let outcome = check(&words, config(true));
    assert_eq!(outcome.t1.x[1], 1);
    assert_eq!(outcome.t1.x[2], 1);
    let (stats, live, _) = compile_stats(&words, config(true));
    assert_eq!(
        stats.caller_flags_sites, 1,
        "the return is a conditional site"
    );
    assert_eq!(
        stats.materialisations, 0,
        "the bit is off, so no pack is emitted"
    );
    assert!(!live);
}

#[test]
fn mixed_callers_keep_the_live_one_exact() {
    // main calls two callers; both call the same pass-through callee. The first caller's
    // continuation is flag-dead, the second reads Z. The second call site turns the bit on, so
    // the callee's already-compiled conditional exits take their pack path.
    // 0 main: bl a(12) ; 4: bl b(36) ; 8: hlt
    // 12 a: cmp ; 16 str x30,[sp,#-16]! ; 20 bl callee(68) ; 24 add x1 ; 28 ldr x30,[sp],#16 ; 32 ret
    // 36 b: cmp ; 40 str x30 ; 44 bl callee ; 48 cset x2 ; 52 ldr x30 ; 56 ret
    // 68 callee: add x3 ; 72 ret
    let words = [
        bl(0, 3),
        bl(1, 9),
        HLT,
        CMP_W0_0,
        0xf81f_0ffe, // str x30, [sp, #-16]!
        bl(5, 17),
        ADD_X1_1,
        0xf841_07fe, // ldr x30, [sp], #16
        RET,
        CMP_W0_0,
        0xf81f_0ffe,
        bl(11, 17),
        CSET_X2_EQ,
        0xf841_07fe,
        RET,
        0xd503_201f, // nop
        0xd503_201f, // nop
        ADD_X3_1,
        RET,
    ];
    let outcome = check(&words, config(true));
    assert_eq!(outcome.t1.x[1], 1, "dead caller still computes");
    assert_eq!(outcome.t1.x[2], 1, "live caller sees the flags");
    assert_eq!(outcome.t1.x[3], 2, "callee ran twice");
    let (stats, _live, _) = compile_stats(&words, config(true));
    assert!(stats.caller_flags_sites >= 1);
    // The bit turns on when b's block is compiled during the run; see the late-caller test.
}

#[test]
fn a_late_live_caller_fixes_an_already_compiled_callee() {
    // Same shape as mixed_callers, but the assertion is about order: main's first block is
    // compiled first, which eagerly compiles the dead caller and the callee while the bit is
    // off. The live caller block (and its cset continuation) is only reached after the first
    // call, so it compiles later. The callee code must not need recompilation: its conditional
    // pack sites observe the bit at run time.
    let words = [
        bl(0, 3),
        bl(1, 9),
        HLT,
        CMP_W0_0,
        0xf81f_0ffe,
        bl(5, 17),
        ADD_X1_1,
        0xf841_07fe,
        RET,
        CMP_W0_0,
        0xf81f_0ffe,
        bl(11, 17),
        CSET_X2_EQ,
        0xf841_07fe,
        RET,
        0xd503_201f,
        0xd503_201f,
        ADD_X3_1,
        RET,
    ];
    let outcome = check(&words, config(true));
    assert_eq!(outcome.t1.x[2], 1);
    let (jit, state) = dispatch(&words, config(true));
    assert_eq!(state.x[2], 1);
    assert!(jit.caller_flags_live());
}

#[test]
fn a_late_call_site_is_counted_and_turns_the_bit_on() {
    // A at 0: cmp ; bl callee(32) ; add x1 ; ret
    // B at 16: cmp ; bl callee ; cset x2 ; ret
    // callee at 32: add x3 ; ret
    // A is compiled first, which eagerly compiles the callee. B is an independent block, so
    // its call site only appears when the test compiles it afterwards.
    let words = [
        CMP_W0_0,
        bl(1, 16),
        ADD_X1_1,
        RET,
        0xd503_201f, // filler
        0xd503_201f,
        0xd503_201f,
        0xd503_201f,
        CMP_W0_0,
        bl(9, 16),
        CSET_X2_EQ,
        RET,
        0xd503_201f,
        0xd503_201f,
        0xd503_201f,
        0xd503_201f,
        ADD_X3_1,
        RET,
    ];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let state = state(mem.base());
    let mut cache = new_cache();
    let mut jit = T1::new(config(true));
    jit.compile(
        &mut cache,
        &state,
        &mem,
        mem.addr(CODE_OFF),
        Persona::baseline(),
    )
    .expect("A compiles");
    assert!(!jit.caller_flags_live(), "A's continuation is flag-dead");
    jit.compile(
        &mut cache,
        &state,
        &mem,
        mem.addr(CODE_OFF + 8 * 4),
        Persona::baseline(),
    )
    .expect("B compiles");
    assert_eq!(jit.late_callers(), 1, "B's call site is late");
    assert!(
        jit.caller_flags_live(),
        "B's cset continuation turns the bit on"
    );
}

#[test]
fn blr_with_an_unknown_target_stays_conservative() {
    // 0 cmp ; 4 adr x9,callee(20) ; 8 blr x9 ; 12 cset x1 ; 16 hlt
    // 20 add x2 ; 24 ret
    let words = [CMP_W0_0, ADR_X9_16, BLR_X9, CSET_X1_EQ, HLT, ADD_X2_1, RET];
    let outcome = check(&words, config(true));
    assert_eq!(outcome.t1.x[1], 1);
    assert_eq!(outcome.t1.x[2], 1);
}

#[test]
fn a_recursive_self_call_is_differential() {
    // 0 mov x0,#2 ; 4 bl f(12) ; 8 hlt
    // 12 cbz x0, base(48) ; 16 str x30 ; 20 sub x0,#1 ; 24 cmp x0,#0 ;
    // 28 bl f ; 32 ldr x30 ; 36 cset x2 ; 40 ret ; 48 base: ret
    const CBZ_X0_48: u32 = 0xb400_0120;
    const BL_F_BACK: u32 = 0x97ff_fffc;
    let words = [
        MOV_X0_2,
        bl(1, 3),
        HLT,
        CBZ_X0_48,
        0xf81f_0ffe, // str x30, [sp, #-16]!
        SUB_X0_1,
        0xf100_001f, // cmp x0, #0
        BL_F_BACK,
        0xf841_07fe, // ldr x30, [sp], #16
        CSET_X2_EQ,
        RET,
        0xd503_201f, // nop
        RET,
    ];
    for caller_flags in [true, false] {
        let outcome = check(&words, config(caller_flags));
        assert_eq!(outcome.t1.x[2], outcome.t0.x[2], "recursive flags");
    }
}

#[test]
fn a_modified_link_register_stays_conservative() {
    // 0 cmp ; 4 bl fn(12) ; 8 cset x1 (the modified return target) ; 12 hlt
    // 16 fn: add x30,x30,#8 ; 20 ret
    // The callee returns to word 3 (the second hlt), not to the continuation after the BL.
    const ADD_X30_4: u32 = 0x9100_13de;
    let words = [
        CMP_W0_0,
        bl(1, 4),
        0xd440_0000, // second hlt, target of the modified link
        HLT,
        ADD_X30_4,
        RET,
    ];
    let outcome = check(&words, config(true));
    assert_eq!(outcome.t1.x[1], 0, "the cset after the call never runs");
}

#[test]
fn a_ret_through_another_register_stays_conservative() {
    // 0 mov x0,#1 ; 4 bl fn ; 8 add x1,x1,#1 ; 12 hlt
    // 16 fn: mov x9,x30 ; 20 add x0,x0,#1 ; 24 ret x9
    const MOV_X9_X30: u32 = 0xaa1e_03e9;
    const RET_X9: u32 = 0xd65f_0120;
    let words = [
        0xd280_0000, // mov x0, #0
        bl(1, 4),
        ADD_X1_1,
        HLT,
        MOV_X9_X30,
        0x9100_0400, // add x0,x0,#1
        RET_X9,
    ];
    let outcome = check(&words, config(true));
    assert_eq!(outcome.t1.x[0], 1);
    assert_eq!(outcome.t1.x[1], 1);
}

#[test]
fn the_kill_switch_is_architecturally_identical() {
    // The same live-continuation program with the switch on and off: both must match T0.
    let words = [CMP_W0_0, bl(1, 4), CSET_X1_EQ, HLT, ADD_X2_1, RET];
    let on = check(&words, config(true));
    let off = check(&words, config(false));
    common::assert_same("caller_flags_on", &on);
    common::assert_same("caller_flags_off", &off);
    assert_eq!(on.t1.x[1], off.t1.x[1]);
}

#[test]
fn abi_flags_and_liveness_switches_disable_the_policy() {
    let words = [CMP_W0_0, bl(1, 4), CSET_X1_EQ, HLT, ADD_X2_1, RET];
    let (stats, live, _) = compile_stats(
        &words,
        T1Config {
            flags_policy: rox_t1::FlagsPolicy::AbiFlags,
            ..T1Config::default()
        },
    );
    assert_eq!(stats.caller_flags_sites, 0);
    assert!(!live);
    let (stats, live, _) = compile_stats(
        &words,
        T1Config {
            flag_liveness: false,
            ..T1Config::default()
        },
    );
    assert_eq!(stats.caller_flags_sites, 0);
    assert!(!live);
}

#[test]
fn a_neutral_block_between_the_call_and_the_reader() {
    // cmp ; bl callee ; nop ; cset x1,eq ; hlt ; callee: nop ; ret
    let words = [
        CMP_W0_0,
        bl(1, 5),
        0xd503_201f, // nop
        CSET_X1_EQ,
        HLT,
        0xd503_201f, // callee: nop
        RET,
    ];
    let outcome = check(&words, config(true));
    assert_eq!(outcome.t1.x[1], 1);
}
