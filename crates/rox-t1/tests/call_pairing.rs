//! Direct `BL`/`RET x30` pairing through the host stack.
//!
//! Every case is differential against T0; the pairing-specific assertions only look at what the
//! dispatcher observes (block calls and the T1 counters), never at a T1-only result.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check, check_with_config, new_cache, run_with_config};
use rox_a64::Persona;
use rox_cache::Cache;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config};

/// A state with a valid guest stack above the data area.
fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

/// Install a program and hand back the memory, cache, state and JIT.
fn setup(words: &[u32], config: T1Config) -> (GuestMem, Cache, CpuState, T1) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let cache = new_cache();
    let jit = T1::new(config);
    (mem, cache, state, jit)
}

#[test]
fn a_paired_call_runs_the_callee_and_returns_to_the_pad() {
    // bl +12 ; hlt ; nop ; add x0,x0,#1 ; ret
    const WORDS: &[u32] = &[0x94000003, 0xd4400000, 0xd503201f, 0x91000400, 0xd65f03c0];
    let (mem, mut cache, mut state, mut jit) = setup(WORDS, T1Config::default());
    let call = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("call block compiles");
    assert_eq!(jit.stats().call_sites, 1, "the BL must be paired");
    assert_eq!(
        jit.stats().call_returns,
        1,
        "the callee's RET x30 must be pairable"
    );

    let return_pc = mem.addr(CODE_OFF + 4);
    let exit = jit.run_block(&call, &mut state).expect("paired call runs");
    assert_eq!(state.x[0], 1, "the callee ran inside the caller's call");
    assert_eq!(
        exit,
        BlockExit::NextPc(return_pc),
        "the host return must land on the pad at pc + 4"
    );

    // Once the continuation exists the pad chains into it, still inside one host call.
    jit.compile(&mut cache, &state, &mem, return_pc, Persona::baseline())
        .expect("hlt compiles");
    let exit = jit.run_block(&call, &mut state).expect("second call runs");
    assert_eq!(state.x[0], 2);
    assert!(matches!(exit, BlockExit::Stop { .. }), "got {exit:?}");
}

#[test]
fn nested_pairs_use_the_shadow_stack() {
    // bl f1 ; add x0,x0,#1 ; hlt ; nop
    // f1: mov x9,x30 ; bl f2 ; add x0,x0,#2 ; ret x9
    // f2: add x0,x0,#4 ; ret
    // f1 clobbers x30 (that is what a non-leaf function does) and restores it from x9 before
    // returning, so the dynamic link check must still match at both levels.
    const WORDS: &[u32] = &[
        0x94000004, 0x91000400, 0xd4400000, 0xd503201f, 0xaa1e03e9, 0x94000003, 0x91000800,
        0xd65f0120, 0x91001000, 0xd65f03c0,
    ];
    let outcome = check("nested_pairs", WORDS, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], 7, "1 + 2 + 4");
    assert_eq!(outcome.t1.x[30], outcome.t0.x[30]);
}

#[test]
fn a_modified_link_register_falls_back_to_the_dispatcher() {
    // movz x0,#1 ; bl fn ; hlt ; nop ; hlt ; fn: add x30,x30,#8 ; ret
    // The callee returns to the second halt (BL+12), not to pc + 4. Pairing must notice the
    // mismatch, abandon the host frame and resume through the dispatcher at that PC.
    const WORDS: &[u32] = &[
        0xd2800020, 0x94000004, 0xd4400000, 0xd503201f, 0xd4400000, 0x910023de, 0xd65f03c0,
    ];
    let outcome = check("modified_lr", WORDS, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], 1);
    assert_eq!(
        outcome.t1.pc, outcome.t0.pc,
        "the guest return target must win"
    );
}

#[test]
fn a_syscall_in_a_paired_callee_unwinds_the_host_frames() {
    // bl +8 ; hlt ; svc #0
    const WORDS: &[u32] = &[0x94000002, 0xd4400000, 0xd4000001];
    let outcome = check("paired_syscall", WORDS, &[], &|base| state(base));
    match outcome.t1_exit {
        BlockExit::Syscall { pc } => assert_eq!(pc, outcome.t0.pc),
        other => panic!("expected a syscall exit, got {other:?}"),
    }
}

#[test]
fn a_tail_call_keeps_the_pending_link() {
    // bl f ; hlt ; nop ; f: b g ; nop ; g: add x0,x0,#3 ; ret
    // The tail call does not push a new shadow entry, so g's RET x30 matches the link from
    // main's BL and returns through the host stack as if f had returned itself.
    const WORDS: &[u32] = &[
        0x94000002, 0xd4400000, 0xd503201f, 0x14000002, 0xd503201f, 0x91000c00, 0xd65f03c0,
    ];
    let (mem, mut cache, mut state, mut jit) = setup(WORDS, T1Config::default());
    let persona = Persona::baseline();
    for offset in [20, 4] {
        jit.compile(
            &mut cache,
            &state,
            &mem,
            mem.addr(CODE_OFF + offset),
            persona,
        )
        .expect("successor compiles");
    }
    let call = jit
        .compile(&mut cache, &state, &mem, state.pc, persona)
        .expect("call block compiles");
    let exit = jit.run_block(&call, &mut state).expect("runs");
    assert_eq!(state.x[0], 3);
    assert!(matches!(exit, BlockExit::Stop { .. }), "got {exit:?}");
}

#[test]
fn pairing_is_bound_to_the_cache_it_translates_into() {
    // bl +12 ; hlt ; nop ; add x0,x0,#1 ; ret
    const WORDS: &[u32] = &[0x94000003, 0xd4400000, 0xd503201f, 0x91000400, 0xd65f03c0];
    let (mem, mut cache_a, state, mut jit) = setup(WORDS, T1Config::default());
    jit.compile(&mut cache_a, &state, &mem, state.pc, Persona::baseline())
        .expect("compiles into cache A");

    let mut cache_b = new_cache();
    let mut state_b = state;
    let block = jit
        .compile(
            &mut cache_b,
            &state_b,
            &mem,
            state_b.pc,
            Persona::baseline(),
        )
        .expect("compiles into cache B");
    assert!(
        block.entry_addr() >= cache_b.rx_addr(),
        "the new block and its callee must live in cache B"
    );
    let exit = jit.run_block(&block, &mut state_b).expect("runs");
    assert_eq!(state_b.x[0], 1);
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF + 4)));
}

#[test]
fn bl_to_the_next_instruction_is_pc_materialisation() {
    // bl .+4 ; add x0,x0,#1 ; hlt
    const WORDS: &[u32] = &[0x94000001, 0x91000400, 0xd4400000];
    let (mem, mut cache, mut state, mut jit) = setup(WORDS, T1Config::default());
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("compiles");
    assert_eq!(jit.stats().call_sites, 0, "bl .+4 is not a function call");
    let exit = jit.run_block(&block, &mut state).expect("runs");
    assert_eq!(state.x[30], mem.addr(CODE_OFF + 4));
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF + 4)));
}

#[test]
fn a_return_without_a_pending_call_takes_the_dispatcher_path() {
    // ret x30 (entered directly by the dispatcher) ; hlt
    const WORDS: &[u32] = &[0xd65f03c0, 0xd4400000];
    let outcome = check("bare_ret", WORDS, &[], &|base| {
        let mut state = state(base);
        state.x[30] = base + (CODE_OFF + 4) as u64;
        state
    });
    assert_eq!(outcome.t1.pc, outcome.t0.pc);
    assert_eq!(outcome.t1.x[0], outcome.t0.x[0]);
}

#[test]
fn a_return_to_the_root_link_leaves_through_the_root_pad() {
    // movz x0,#7 ; movz x30,#0 ; ret
    // No paired call is pending, so the RET compares x30 with the link of the root frame the
    // prologue pushed. That link is 0, which is exactly where this guest returns: the host
    // `ret` lands on the root pad, which must report the guest PC like any other indirect
    // exit instead of returning into the dispatcher's own frame.
    const WORDS: &[u32] = &[0xd28000e0, 0xd280001e, 0xd65f03c0];
    for shared in [true, false] {
        let config = T1Config {
            shared_home_sequences: shared,
            ..T1Config::default()
        };
        let (mem, mut cache, mut state, mut jit) = setup(WORDS, config);
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("the block compiles");
        assert_eq!(
            jit.stats().call_returns,
            1,
            "the RET x30 is a paired return"
        );
        for round in 0..2 {
            state.x[0] = 0;
            let exit = jit.run_block(&block, &mut state).expect("runs");
            assert_eq!(
                exit,
                BlockExit::NextPc(0),
                "shared={shared} round={round}: the guest returned to PC 0"
            );
            assert_eq!(state.x[0], 7);
            assert_eq!(state.x[30], 0);
            assert_eq!(state.pc, 0);
        }
    }
}

#[test]
fn the_kill_switch_restores_the_dispatcher_round_trip() {
    // bl +12 ; hlt ; nop ; add x0,x0,#1 ; ret
    const WORDS: &[u32] = &[0x94000003, 0xd4400000, 0xd503201f, 0x91000400, 0xd65f03c0];
    let run = |call_pairing: bool| {
        run_with_config(
            WORDS,
            &[],
            &|base| state(base),
            T1Config {
                call_pairing,
                ..T1Config::default()
            },
        )
    };
    let paired = run(true);
    let plain = run(false);
    common::assert_same("pairing_on", &paired);
    common::assert_same("pairing_off", &plain);
    assert!(
        paired.blocks < plain.blocks,
        "pairing must remove dispatcher blocks ({} vs {})",
        paired.blocks,
        plain.blocks
    );

    let (mem, mut cache, state, mut jit) = setup(
        WORDS,
        T1Config {
            call_pairing: false,
            ..T1Config::default()
        },
    );
    jit.compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("compiles");
    assert_eq!(jit.stats().call_sites, 0);
    assert_eq!(jit.stats().call_returns, 0);
}

#[test]
fn mutual_recursion_falls_back_when_the_shadow_stack_is_full() {
    // f and g decrement x0, call each other and restore their own link through x9/x10. Starting
    // at 100 forces several shadow-stack overflows, each of which must unwind to the dispatcher
    // and continue architecturally unchanged.
    const BASE: usize = 0x100;
    const G_BASE: usize = 0x200;
    let mut words = vec![0u32; G_BASE / 4 + 7];
    words[0] = 0xd2800c80; // movz x0,#100
    words[1] = 0x9400003f; // bl f (at CODE_OFF + 0x100)
    words[2] = 0xd4400000; // hlt
    let f = BASE / 4;
    words[f] = 0xb40000c0; // cbz x0, base
    words[f + 1] = 0xf81f0ffe; // str x30, [sp, #-16]!
    words[f + 2] = 0xd1000400; // sub x0,x0,#1
    words[f + 3] = 0x9400003d; // bl g
    words[f + 4] = 0xf84107fe; // ldr x30, [sp], #16
    words[f + 5] = 0xd65f03c0; // ret
    words[f + 6] = 0xd65f03c0; // base: ret
    let g = G_BASE / 4;
    words[g] = 0xb40000c0; // cbz x0, base
    words[g + 1] = 0xf81f0ffe; // str x30, [sp, #-16]!
    words[g + 2] = 0xd1000400; // sub x0,x0,#1
    words[g + 3] = 0x97ffffbd; // bl f
    words[g + 4] = 0xf84107fe; // ldr x30, [sp], #16
    words[g + 5] = 0xd65f03c0; // ret
    words[g + 6] = 0xd65f03c0; // base: ret
    let outcome = check_with_config(
        "mutual_recursion",
        &words,
        &[],
        &|base| state(base),
        T1Config::default(),
    );
    assert_eq!(outcome.t1.x[0], 0);
}
