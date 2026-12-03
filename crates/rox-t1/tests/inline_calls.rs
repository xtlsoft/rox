//! Small leaf callees translated in line at their direct call sites
//! ([`T1Config::inline_calls`]).
//!
//! Every program is differential against T0. The structural tests look only at what a
//! dispatcher observes: the translator's counters, the handles `compile` returns and the
//! invalidation reports.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache};
use rox_a64::Persona;
use rox_cache::Cache;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config};

fn inline() -> T1Config {
    T1Config {
        inline_calls: true,
        ..T1Config::default()
    }
}

/// A state with a valid guest stack above the data area.
fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x4000;
    state
}

fn setup(words: &[u32], config: T1Config) -> (GuestMem, Cache, CpuState, T1) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    (mem, new_cache(), state, T1::new(config))
}

/// Run from the current PC through a plain dispatcher until the guest halts.
fn run(jit: &mut T1, cache: &mut Cache, mem: &GuestMem, state: &mut CpuState) -> BlockExit {
    for _ in 0..100_000 {
        let block = jit
            .compile(cache, state, mem, state.pc, Persona::baseline())
            .expect("translates");
        let exit = jit.run_block(&block, state).expect("runs");
        if !exit.is_continue() {
            return exit;
        }
    }
    panic!("T1 did not halt");
}

/// A straight-line leaf: the call disappears, the caller's flags survive the callee (which
/// does not touch them) and the callee's results are visible after it.
const LEAF: &[u32] = &[
    0xd28000a0, // mov x0, #5
    0xd2800061, // mov x1, #3
    0xeb01001f, // cmp x0, x1
    0x94000004, // bl f
    0x9a9f97e2, // cset x2, hi
    0x91000400, // add x0, x0, #1
    0xd4400000, // hlt
    0x8b010000, // f: add x0, x0, x1
    0xca010003, // eor x3, x0, x1
    0xd65f03c0, // ret
];

#[test]
fn a_leaf_call_is_inlined() {
    let outcome = check_with_config("leaf", LEAF, &[], &|base| state(base), inline());
    assert_eq!(outcome.t1.x[0], 9);
    assert_eq!(outcome.t1.x[2], 1, "the caller's compare survives the callee");
    assert_eq!(outcome.stats.inlined_calls, 1);
    assert_eq!(outcome.stats.call_sites, 0, "no paired call is left");
    assert_eq!(
        outcome.t1.x[30], outcome.t0.x[30],
        "the link register is still written"
    );
}

#[test]
fn the_kill_switch_keeps_the_paired_call() {
    let outcome = check_with_config(
        "leaf_off",
        LEAF,
        &[],
        &|base| state(base),
        T1Config::default(),
    );
    assert_eq!(outcome.t1.x[0], 9);
    assert_eq!(outcome.stats.inlined_calls, 0);
    assert_eq!(outcome.stats.call_sites, 1);
}

/// A callee with a branch to its own return and two ways out of the inlined path. The loop
/// calls it with every combination: the fall-through path, the in-line skip, and the side
/// exit (which reaches a second return, and a third one behind another branch).
const SIDE_EXITS: &[u32] = &[
    0xd2800013, // mov x19, #0
    0xd2800014, // mov x20, #0
    0xd2800515, // mov x21, #40
    0x92400661, // loop: and x1, x19, #3
    0xd1000421, // sub x1, x1, #1
    0x92400262, // and x2, x19, #1
    0xaa1403e0, // mov x0, x20
    0x94000006, // bl f
    0x8b000294, // add x20, x20, x0
    0x91000673, // add x19, x19, #1
    0xeb15027f, // cmp x19, x21
    0x54ffff01, // b.ne loop
    0xd4400000, // hlt
    0xf100003f, // f: cmp x1, #0
    0x540000ad, // b.le slow
    0x8b010000, // add x0, x0, x1
    0xb4000042, // cbz x2, out
    0x91001400, // add x0, x0, #5
    0xd65f03c0, // out: ret
    0xd1001c00, // slow: sub x0, x0, #7
    0xb4000041, // cbz x1, zero
    0xd65f03c0, // ret
    0x91002c00, // zero: add x0, x0, #11
    0xd65f03c0, // ret
];

#[test]
fn side_exits_of_an_inlined_callee_return_to_the_call_site() {
    let outcome = check_with_config(
        "side_exits",
        SIDE_EXITS,
        &[],
        &|base| state(base),
        inline(),
    );
    assert!(outcome.stats.inlined_calls >= 1);
    // The side exit is made as a paired call of the block it reaches, so that block's
    // `RET x30` finds a frame.
    assert!(
        outcome.stats.call_sites >= 1,
        "the side exit is a paired call"
    );
}

#[test]
fn a_callee_that_changes_the_link_returns_where_it_says() {
    // f returns to BL + 12, not to BL + 4: the inlined return is a guard, and it must miss.
    const WORDS: &[u32] = &[
        0xd2800020, // mov x0, #1
        0x94000005, // bl f
        0xd4400000, // hlt
        0xd503201f, // nop
        0x91004000, // add x0, x0, #16
        0xd4400000, // hlt
        0x91000800, // f: add x0, x0, #2
        0x910023de, // add x30, x30, #8
        0xd65f03c0, // ret
    ];
    let outcome = check_with_config("lr_modified", WORDS, &[], &|base| state(base), inline());
    assert_eq!(outcome.t1.x[0], 19);
    assert_eq!(outcome.t1.pc, outcome.t0.pc);
}

#[test]
fn a_callee_that_saves_and_restores_the_link_returns_to_the_call_site() {
    // x30 is written inside the callee, so the return cannot be proven; the guard matches.
    const WORDS: &[u32] = &[
        0xd2800020, // mov x0, #1
        0x94000003, // bl f
        0x91008000, // add x0, x0, #32
        0xd4400000, // hlt
        0xaa1e03e9, // f: mov x9, x30
        0xd280001e, // mov x30, #0
        0x91000800, // add x0, x0, #2
        0xaa0903fe, // mov x30, x9
        0xd65f03c0, // ret
    ];
    let outcome = check_with_config("lr_saved", WORDS, &[], &|base| state(base), inline());
    assert_eq!(outcome.t1.x[0], 35);
    assert_eq!(outcome.stats.inlined_calls, 1);
}

#[test]
fn flags_cross_an_inlined_call_in_both_directions() {
    // f returns a result in the flags (not AAPCS64, but exact under the strict policy); g
    // leaves the caller's flags alone.
    const WORDS: &[u32] = &[
        0xd28000e0, // mov x0, #7
        0xd28000e1, // mov x1, #7
        0x94000007, // bl f
        0x9a9f17e2, // cset x2, eq
        0x9a9f37e3, // cset x3, cs
        0xf101901f, // cmp x0, #100
        0x94000005, // bl g
        0x9a9f27e4, // cset x4, lo
        0xd4400000, // hlt
        0xeb01001f, // f: cmp x0, x1
        0xd65f03c0, // ret
        0x91000405, // g: add x5, x0, #1
        0xd65f03c0, // ret
    ];
    let outcome = check_with_config("flags", WORDS, &[], &|base| state(base), inline());
    assert_eq!(
        (outcome.t1.x[2], outcome.t1.x[3], outcome.t1.x[4]),
        (1, 1, 1)
    );
    assert_eq!(outcome.stats.inlined_calls, 2);
}

#[test]
fn an_inlining_function_is_still_a_paired_callee() {
    // main calls g in a loop; g's body inlines f, whose odd path is a side exit.
    const WORDS: &[u32] = &[
        0xd2800000, // mov x0, #0
        0xd2800653, // mov x19, #50
        0x94000004, // loop: bl g
        0xf1000673, // subs x19, x19, #1
        0x54ffffc1, // b.ne loop
        0xd4400000, // hlt
        0xa9bf7bfd, // g: stp x29, x30, [sp, #-16]!
        0x910003fd, // mov x29, sp
        0xaa1303e1, // mov x1, x19
        0x94000004, // bl f
        0x91000400, // add x0, x0, #1
        0xa8c17bfd, // ldp x29, x30, [sp], #16
        0xd65f03c0, // ret
        0x37000061, // f: tbnz w1, #0, odd
        0x8b010000, // add x0, x0, x1
        0xd65f03c0, // ret
        0xd1000c00, // odd: sub x0, x0, #3
        0xd65f03c0, // ret
    ];
    let outcome = check_with_config("nested", WORDS, &[], &|base| state(base), inline());
    assert!(outcome.stats.inlined_calls >= 1);
}

#[test]
fn side_exit_calls_survive_a_full_return_stack() {
    // 150 nested frames, each calling a leaf whose alternate path is a side exit: the
    // paired side call has to fall back to the plain exit once the frame limit is reached.
    const WORDS: &[u32] = &[
        0xd2800000, // mov x0, #0
        0xd28012c1, // mov x1, #150
        0x94000002, // bl rec
        0xd4400000, // hlt
        0xb4000121, // rec: cbz x1, base
        0xa9be7bfd, // stp x29, x30, [sp, #-32]!
        0xf9000be1, // str x1, [sp, #16]
        0x94000007, // bl f
        0xf9400be1, // ldr x1, [sp, #16]
        0xd1000421, // sub x1, x1, #1
        0x97fffffa, // bl rec
        0xa8c27bfd, // ldp x29, x30, [sp], #32
        0xd65f03c0, // ret
        0xd65f03c0, // base: ret
        0x37080061, // f: tbnz w1, #1, alt
        0x8b010000, // add x0, x0, x1
        0xd65f03c0, // ret
        0xca010000, // alt: eor x0, x0, x1
        0xd65f03c0, // ret
    ];
    let outcome = check_with_config("deep", WORDS, &[], &|base| state(base), inline());
    assert!(outcome.stats.inlined_calls >= 1);
}

#[test]
fn compiling_an_inlined_block_again_returns_the_same_block() {
    // A dispatcher asks for a block the translator already made (here: twice; in a real run,
    // after an eager translation). A second translation would displace the first and unlink
    // its callers behind the dispatcher's back.
    let (mem, mut cache, state, mut jit) = setup(LEAF, inline());
    let first = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("translates");
    let translated = jit.stats().blocks;
    let second = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("translates");
    assert_eq!(first.entry, second.entry);
    assert_eq!(first.guest_bytes, second.guest_bytes);
    assert_eq!(jit.stats().blocks, translated, "nothing was translated again");
    assert_eq!(jit.stats().inlined_calls, 1);
    assert_eq!(
        first.guest_bytes, 16,
        "the handle covers the whole calling block"
    );
}

#[test]
fn rewriting_the_callee_drops_the_block_that_inlined_it() {
    let (mut mem, mut cache, mut state, mut jit) = setup(LEAF, inline());
    let entry = state.pc;
    let exit = run(&mut jit, &mut cache, &mem, &mut state);
    assert!(matches!(exit, BlockExit::Stop { .. }), "got {exit:?}");
    assert_eq!(state.x[0], 9);
    assert_eq!(jit.stats().inlined_calls, 1);

    // f: add x0, x0, x1  ->  sub x0, x0, x1. The dispatcher watches the callee's own block
    // and reports its PC; the caller's region must go with it.
    let callee = mem.addr(CODE_OFF + 7 * 4);
    mem.install_words(CODE_OFF + 7 * 4, &[0xcb010000]);
    let report = jit
        .invalidate_blocks(&cache, &[callee])
        .expect("invalidates");
    assert!(
        report.guest_pcs.contains(&entry),
        "the inlining block depends on its callee: {:x?}",
        report.guest_pcs
    );
    let mut again = self::state(mem.base());
    again.pc = entry;
    let exit = run(&mut jit, &mut cache, &mem, &mut again);
    assert!(matches!(exit, BlockExit::Stop { .. }), "got {exit:?}");
    assert_eq!(again.x[0], 3, "5 - 3 + 1 with the rewritten callee");
}

#[test]
fn a_write_into_the_inlined_range_invalidates_the_block() {
    let (mut mem, mut cache, mut state, mut jit) = setup(LEAF, inline());
    let entry = state.pc;
    run(&mut jit, &mut cache, &mem, &mut state);
    // f + 4: eor x3, x0, x1  ->  orr x3, x0, x1, reported as a written range.
    let word = mem.addr(CODE_OFF + 8 * 4);
    mem.install_words(CODE_OFF + 8 * 4, &[0xaa010003]);
    let report = jit
        .invalidate_range(&cache, word, word + 4)
        .expect("invalidates");
    assert!(
        report.guest_pcs.contains(&entry),
        "the region covers the callee's words: {:x?}",
        report.guest_pcs
    );
    let mut again = self::state(mem.base());
    again.pc = entry;
    run(&mut jit, &mut cache, &mem, &mut again);
    assert_eq!(again.x[3], 8 | 3);
}

#[test]
fn nothing_is_inlined_while_an_entry_profile_window_is_open() {
    // The tier-up reads the window's per-block entry counts, and an inlined callee would
    // never be entered: inside a window every call stays a paired call and every block
    // counts. After the window the blocks it drops are translated again, with the callee in.
    let (mem, mut cache, mut state, mut jit) = setup(SIDE_EXITS, inline());
    jit.enable_entry_profile(1_000_000);
    let exit = run(&mut jit, &mut cache, &mem, &mut state);
    assert!(matches!(exit, BlockExit::Stop { .. }), "got {exit:?}");
    assert_eq!(jit.stats().inlined_calls, 0);
    let head = mem.addr(CODE_OFF + 3 * 4);
    let callee = mem.addr(CODE_OFF + 13 * 4);
    let counts = jit.entry_profile_counts();
    let count = |pc: u64| {
        counts
            .iter()
            .find(|&&(at, _)| at == pc)
            .map(|&(_, count)| count)
    };
    assert_eq!(count(head), Some(39), "counts: {counts:x?}");
    assert_eq!(count(callee), Some(40), "counts: {counts:x?}");
    jit.end_entry_profile(&mut cache).expect("patches");
    // What a dispatcher does with the window's hot blocks: drop them and run on.
    jit.invalidate_blocks(&cache, &[head]).expect("invalidates");
    let mut again = self::state(mem.base());
    again.pc = mem.addr(CODE_OFF);
    run(&mut jit, &mut cache, &mem, &mut again);
    assert_eq!(again.x[20], state.x[20]);
    assert!(jit.stats().inlined_calls >= 1, "the retranslated block inlines");
}
