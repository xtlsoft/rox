//! Block chaining: patched exits, late-compiled successors, self-loops and the promise that a
//! chain is invisible in the architectural state.
//!
//! Every test here compares against T0 (directly or by running the same program with chaining
//! off and on), because chaining changes *when* control returns to Rust, not what the guest
//! computes.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache, run_with_config};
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

/// Install a program, point the state at it and hand back the memory, the cache and the JIT.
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
fn compiling_a_successor_patches_its_predecessor() {
    // b +8 ; nop ; add x0,x0,#1 ; hlt
    const WORDS: &[u32] = &[0x14000002, 0xd503201f, 0x91000400, 0xd4400000];
    let (mem, mut cache, mut state, mut jit) = setup(WORDS, T1Config::default());

    // The branch block compiles first; its target has no block yet, so the exit stays cold.
    let head = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("head compiles");
    assert_eq!(head.guest_bytes, 4, "the block is the lone B");
    assert_eq!(jit.chained_blocks(), 1);
    let before = jit.chain_stats().patches;
    let exit = jit.run_block(&head, &mut state).expect("head runs");
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF + 8)));
    assert_eq!(state.x[0], 0, "the target did not run");

    // Compiling the target patches every waiting exit.
    let target_pc = mem.addr(CODE_OFF + 8);
    let target = jit
        .compile(&mut cache, &state, &mem, target_pc, Persona::baseline())
        .expect("target compiles");
    assert_eq!(
        jit.chain_stats().patches,
        before + 1,
        "the pending exit must be patched when its target appears"
    );

    // Running the head again now executes the target inside the same call: add and hlt both run.
    let exit = jit.run_block(&head, &mut state).expect("chained head runs");
    assert_eq!(exit, BlockExit::Stop { pc: state.pc });
    assert_eq!(state.x[0], 1, "the successor ran inside the head's call");
    assert_eq!(target.guest_pc, target_pc);
}

#[test]
fn a_back_edge_runs_inside_one_call() {
    // add x0,x0,#1 ; cmp x0,#5 ; b.ne loop ; hlt
    const WORDS: &[u32] = &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000];
    let (mem, mut cache, mut state, mut jit) = setup(WORDS, T1Config::default());

    let head = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("loop head compiles");
    // The back edge is a self-reference, so it is patched as soon as the block is published.
    assert_eq!(jit.chain_stats().patches, 1);

    let exit = jit.run_block(&head, &mut state).expect("loop runs");
    assert_eq!(state.x[0], 5, "the whole loop ran in one call");
    assert_eq!(
        exit,
        BlockExit::NextPc(mem.addr(CODE_OFF + 12)),
        "it left through the not-yet-translated fallthrough"
    );

    // Compiling the exit block patches the fallthrough of the loop and the next call runs to HLT.
    jit.compile(
        &mut cache,
        &state,
        &mem,
        mem.addr(CODE_OFF + 12),
        Persona::baseline(),
    )
    .expect("halt block compiles");
    state.x[0] = 0;
    let exit = jit.run_block(&head, &mut state).expect("loop runs again");
    assert_eq!(exit, BlockExit::Stop { pc: state.pc });
    assert_eq!(state.x[0], 5);
    assert_eq!(jit.chain_stats().patches, 2);
}

#[test]
fn a_chained_call_runs_the_callee_and_returns() {
    // bl +12 ; hlt ; nop ; add x0,x0,#1 ; ret  -- the block after the nop is the callee.
    const WORDS: &[u32] = &[0x94000003, 0xd4400000, 0xd503201f, 0x91000400, 0xd65f03c0];
    // Dispatcher semantics: call pairing has its own tests, and would fold the return into the
    // caller's invocation, which is exactly what this test is *not* about.
    let (mem, mut cache, mut state, mut jit) = setup(
        WORDS,
        T1Config {
            call_pairing: false,
            ..T1Config::default()
        },
    );
    let call = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("call block compiles");
    let exit = jit.run_block(&call, &mut state).expect("call runs");
    let callee_pc = mem.addr(CODE_OFF + 12);
    assert_eq!(exit, BlockExit::NextPc(callee_pc));
    assert_eq!(
        state.x[30],
        mem.addr(CODE_OFF + 4),
        "BL wrote the return address"
    );

    let callee = jit
        .compile(&mut cache, &state, &mem, callee_pc, Persona::baseline())
        .expect("callee compiles");
    let exit = jit.run_block(&call, &mut state).expect("chained call runs");
    // The callee ran (it added one) and its RET left through the cold indirect exit.
    assert_eq!(state.x[0], 1);
    assert_eq!(
        exit,
        BlockExit::NextPc(mem.addr(CODE_OFF + 4)),
        "the chain ends at the callee's return, with pc = LR"
    );
    assert_eq!(callee.kind, rox_t1::BlockKind::Indirect);
}

#[test]
fn chained_and_unchained_produce_the_same_state() {
    // b.cond loop, CBZ, TBZ, BL/RET, flags across a boundary, and a load/store pair.
    let programs: &[(&str, &[u32])] = &[
        (
            "backloop",
            &[0x91000400, 0xf100141f, 0x54ffffc1, 0xd4400000],
        ),
        (
            "cbz",
            &[0xb4000061, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000],
        ),
        (
            "tbz",
            &[0x36280061, 0xd2800020, 0x14000002, 0xd2800040, 0xd4400000],
        ),
        (
            "bl_ret",
            &[
                0xd2800020, 0x94000004, 0x91000401, 0xd4400000, 0xd503201f, 0x91002800, 0xd65f03c0,
            ],
        ),
        (
            "flags_cross",
            &[
                0xeb02003f, 0x54000061, 0x9a9f17e0, 0x14000002, 0x9a9f07e3, 0xd4400000,
            ],
        ),
        (
            "pairs",
            &[0xa9000861, 0xa9401464, 0xa9011c66, 0xa9412468, 0xd4400000],
        ),
    ];
    for (name, words) in programs {
        let run = |chain: bool| {
            run_with_config(
                words,
                &[],
                &|base| {
                    let mut state = state(base);
                    state.x[1] = 7;
                    state.x[2] = 7;
                    state.x[3] = base + (DATA_OFF + 0x100) as u64;
                    state
                },
                T1Config {
                    chain,
                    ..T1Config::default()
                },
            )
        };
        let unchained = run(false);
        let chained = run(true);
        common::assert_same(name, &unchained);
        common::assert_same(name, &chained);
        // Both runs already matched T0 above (which is the real check); the run with chaining
        // must also have needed no more block returns than the one without.
        assert_eq!(
            unchained.mem1, chained.mem1,
            "{name}: chaining changed memory"
        );
        assert!(
            chained.blocks <= unchained.blocks,
            "{name}: chaining should not add block returns"
        );
    }
}

#[test]
fn the_chain_map_is_bound_to_one_cache() {
    // b +8 ; nop ; add x0,x0,#1 ; hlt
    const WORDS: &[u32] = &[0x14000002, 0xd503201f, 0x91000400, 0xd4400000];
    let (mem, mut cache_a, state, mut jit) = setup(WORDS, T1Config::default());
    let head = jit
        .compile(&mut cache_a, &state, &mem, state.pc, Persona::baseline())
        .expect("head compiles");
    assert_eq!(jit.chained_blocks(), 1);

    // A different cache means the published entries and pending sites cannot be trusted.
    let mut cache_b = new_cache();
    jit.compile(
        &mut cache_b,
        &state,
        &mem,
        mem.addr(CODE_OFF + 8),
        Persona::baseline(),
    )
    .expect("target compiles into the other cache");
    assert_eq!(
        jit.chained_blocks(),
        1,
        "the old cache's blocks were dropped"
    );

    // Reset forgets everything and is what an invalidating caller must call.
    jit.reset_chains();
    assert_eq!(jit.chained_blocks(), 0);
    let _ = head;
}

#[test]
fn chained_entry_still_returns_through_rust() {
    // A chain must leave the host stack balanced so the last block's ret reaches the caller.
    // Four blocks in a row, each one falling through to the next.
    // add x0,x0,#1 ; add x0,x0,#1 ; add x0,x0,#1 ; hlt
    const WORDS: &[u32] = &[0x91000400, 0x91000400, 0x91000400, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, WORDS);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    // One instruction per block, so every block chains to the next.
    let mut jit = T1::new(T1Config {
        max_insns: 1,
        ..T1Config::default()
    });
    // Compile all four blocks first, so every exit can be patched and one call runs the chain.
    for index in 0..WORDS.len() {
        jit.compile(
            &mut cache,
            &state,
            &mem,
            mem.addr(CODE_OFF + 4 * index),
            Persona::baseline(),
        )
        .expect("block compiles");
    }
    let head = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("head compiles");
    let canary = [0x5au8; 128];
    let canary_ptr = core::hint::black_box(canary.as_ptr());
    let rsp_before: u64;
    // SAFETY: reading RSP has no side effects.
    unsafe {
        core::arch::asm!("mov {}, rsp", out(reg) rsp_before, options(nomem, nostack, preserves_flags))
    };
    let exit = jit.run_block(&head, &mut state).expect("the chain runs");
    assert!(matches!(exit, BlockExit::Stop { .. }), "got {exit:?}");
    let rsp_after: u64;
    // SAFETY: reading RSP has no side effects.
    unsafe {
        core::arch::asm!("mov {}, rsp", out(reg) rsp_after, options(nomem, nostack, preserves_flags))
    };
    assert_eq!(
        rsp_before, rsp_after,
        "a chain moved the host stack pointer"
    );
    assert_eq!(state.x[0], 3, "every block ran exactly once");
    // SAFETY: canary is alive and the pointer is its first byte.
    let canary_again = unsafe { core::slice::from_raw_parts(canary_ptr, canary.len()) };
    assert_eq!(canary_again, &canary[..], "generated code wrote below RSP");
}

#[test]
fn flags_are_correct_across_chained_boundaries() {
    // cmp x1,x2 ; b.ne L ; cset x0,eq ; b E ; L: cset x3,ne ; E: hlt
    // Every one of these blocks reads flags on entry, so this exercises the conservative path
    // (materialise at the exit, restore at the entry) with chaining enabled.
    const WORDS: &[u32] = &[
        0xeb02003f, 0x54000061, 0x9a9f17e0, 0x14000002, 0x9a9f07e3, 0xd4400000,
    ];
    for &(a, b) in &[(3u64, 3u64), (3, 4)] {
        let outcome = check_with_config(
            "chained_flags",
            WORDS,
            &[],
            &|base| {
                let mut state = state(base);
                state.x[1] = a;
                state.x[2] = b;
                state
            },
            T1Config::default(),
        );
        // "b.ne L" sends the not-equal case to L, which sets x3; the equal case falls through
        // to "cset x0,eq".
        let eq = a == b;
        assert_eq!(outcome.t1.x[0], u64::from(eq));
        assert_eq!(outcome.t1.x[3], u64::from(!eq));
    }
}

/// An unpatch restores the pooled cold half, not a fall-through into nothing.
///
/// The site of a pooled exit is only the five-byte jump, so dropping the target has to
/// re-point it at the per-PC pool entry; the unpooled form writes the zero displacement that
/// falls through to the inline cold half instead. Both must write the guest PC and return
/// `NextPc` without running the dropped block.
#[test]
fn unpatching_a_dropped_target_returns_to_the_cold_half() {
    // b +8 ; nop ; add x0,x0,#1 ; hlt
    const WORDS: &[u32] = &[0x14000002, 0xd503201f, 0x91000400, 0xd4400000];
    for pool in [true, false] {
        let config = T1Config {
            stub_pool: pool,
            ..T1Config::default()
        };
        let (mem, mut cache, mut state, mut jit) = setup(WORDS, config);
        let head = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("head compiles");
        let target_pc = mem.addr(CODE_OFF + 8);
        jit.compile(&mut cache, &state, &mem, target_pc, Persona::baseline())
            .expect("target compiles");
        assert_eq!(jit.chained_blocks(), 2);
        assert_eq!(jit.chain_stats().patches, 1, "the exit is now a chain");
        let entries = jit.pool_entries();

        // Dropping the target unpatches the exit, which must go back to its cold half.
        let dropped = jit
            .invalidate_blocks(&cache, &[target_pc])
            .expect("the target drops");
        assert_eq!(dropped.guest_pcs, vec![target_pc]);
        assert_eq!(jit.pool_entries(), entries, "unpatching needs no new entry");
        // The target is unlinked in place: one block is left, and the patch counter (which
        // counts patches made, not live ones) does not move.
        assert_eq!(jit.chained_blocks(), 1);
        assert_eq!(jit.chain_stats().patches, 1);
        let exit = jit.run_block(&head, &mut state).expect("head runs");
        assert_eq!(
            exit,
            BlockExit::NextPc(target_pc),
            "pool={pool}: the cold half must return the target PC"
        );
        assert_eq!(state.pc, target_pc);
        assert_eq!(state.x[0], 0, "pool={pool}: the dropped block must not run");

        // The same holds after a whole-world reset followed by a fresh translation: the site
        // has to be rebuilt from the new block, not from a stale pool entry.
        jit.reset_chains();
        assert_eq!(jit.pool_entries(), 0, "a reset drops the pool");
        let head = jit
            .compile(
                &mut cache,
                &state,
                &mem,
                mem.addr(CODE_OFF),
                Persona::baseline(),
            )
            .expect("head recompiles");
        let exit = jit
            .run_block(&head, &mut state)
            .expect("recompiled head runs");
        assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF + 8)));
    }
}
