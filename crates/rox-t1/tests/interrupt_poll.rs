//! `T1Config::poll_interrupt`: the body-entry poll of `CpuState::interrupt` that lets another
//! host thread stop a chained run (docs/design/PARALLEL-THREADS.md, the interruption spike).

mod common;

use core::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config};

/// `add x0, x0, #1`
const ADD_X0: u32 = 0x9100_0400;
/// `b .-4` (back to the add)
const B_BACK: u32 = 0x17ff_ffff;
/// `sub x1, x1, #1`
const SUB_X1: u32 = 0xd100_0421;
/// `cbnz x1, .-8` (back to the add)
const CBNZ_X1_BACK2: u32 = 0xb5ff_ffc1;
/// `hlt #0`
const HLT: u32 = 0xd440_0000;

fn poll_config() -> T1Config {
    T1Config {
        poll_interrupt: true,
        ..T1Config::default()
    }
}

/// A self-loop that never leaves on its own: without the poll a chained `run_block` would never
/// return. A second host thread sets the interrupt byte and the run comes back at the loop head.
#[test]
fn a_sibling_thread_stops_an_endless_chained_loop() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &[ADD_X0, B_BACK]);
    let mut state = CpuState::new();
    state.sp = mem.addr(DATA_OFF + 0x400);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(poll_config());
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the loop compiles");

    // The flag is only ever touched through this atomic view, as the parallel runtime will.
    let flag = core::ptr::addr_of_mut!(state.interrupt) as usize;
    let setter = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        // SAFETY: the byte lives in `state`, which outlives the join below; the generated code
        // only loads it.
        unsafe { AtomicU8::from_ptr(flag as *mut u8) }.store(1, Ordering::Relaxed);
    });
    let exit = jit
        .run_block_with_mem(&block, &mut state, &mut mem)
        .expect("runs");
    setter.join().expect("setter thread");
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF)));
    assert_eq!(state.pc, mem.addr(CODE_OFF), "stops at the loop head");
    assert!(state.x[0] > 0, "the loop ran before the interrupt");
}

/// A pending interrupt stops the block before any of its instructions retire, so the
/// dispatcher can re-enter it later with nothing executed twice.
#[test]
fn a_pending_interrupt_exits_before_the_first_instruction() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &[ADD_X0, B_BACK]);
    let mut state = CpuState::new();
    state.sp = mem.addr(DATA_OFF + 0x400);
    state.pc = mem.addr(CODE_OFF);
    state.interrupt = 1;
    let mut cache = new_cache();
    let mut jit = T1::new(poll_config());
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the loop compiles");
    let exit = jit
        .run_block_with_mem(&block, &mut state, &mut mem)
        .expect("runs");
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF)));
    assert_eq!(state.x[0], 0, "nothing retired");
    assert_eq!(state.interrupt, 1, "only the owner clears the request");
}

/// With the byte clear the poll is invisible: a counted loop matches T0 exactly.
#[test]
fn the_poll_does_not_change_architectural_results() {
    let outcome = check_with_config(
        "poll counted loop",
        &[ADD_X0, SUB_X1, CBNZ_X1_BACK2, HLT],
        &[],
        &|base| {
            let mut state = CpuState::new();
            state.sp = base + DATA_OFF as u64 + 0x400;
            state.x[1] = 1000;
            state
        },
        poll_config(),
    );
    assert_eq!(outcome.t1.x[0], 1000);
}

// ---------------------------------------------------------------------------------------------
// M2a: `T1Config::poll_backedges` polls only where a guest cycle can close.

/// Counted loop with loop homes (`add x5; add x6, x6, x5; sub x1; cbnz x1`).
const LOOP_HOMES: &[u32] = &[0x910004a5, 0x8b0500c6, 0xd1000421, 0xb5ffffa1, HLT];
/// Flag-carrying self-loop (`adds x5; subs x1; b.ne`).
const FLAG_LOOP: &[u32] = &[0xb10004a5, 0xf1000421, 0x54ffffc1, HLT];
/// Two blocks that branch to each other (`add x0; b B; nop; B: sub x1; cbnz x1, A`).
const TWO_BLOCKS: &[u32] = &[
    0x91000400, 0x14000002, 0xd503201f, 0xd1000421, 0xb5ffff81, HLT,
];
/// An indirect loop (`adr x2, L; L: add x0; sub x1; cbz x1, out; br x2; out: hlt`).
const INDIRECT: &[u32] = &[
    0x10000022, 0x91000400, 0xd1000421, 0xb4000041, 0xd61f0040, HLT,
];
/// A call/return loop (`L: bl f; sub x1; cbnz x1, L; hlt; f: add x0; ret`).
const CALL_RET: &[u32] = &[
    0x94000004, 0xd1000421, 0xb5ffffc1, HLT, 0x91000400, 0xd65f03c0,
];

/// A backward call loop (`b L; f: add x0; ret; L: bl f; sub x1; cbnz x1, L; hlt`).
const BACK_CALL: &[u32] = &[
    0x14000003, 0x91000400, 0xd65f03c0, 0x97fffffe, 0xd1000421, 0xb5ffffc1, HLT,
];

const SHAPES: [(&str, &[u32]); 6] = [
    ("loop homes", LOOP_HOMES),
    ("flag loop", FLAG_LOOP),
    ("two blocks", TWO_BLOCKS),
    ("indirect", INDIRECT),
    ("call/ret", CALL_RET),
    ("backward call", BACK_CALL),
];

fn backedge_config() -> T1Config {
    T1Config {
        poll_backedges: true,
        ..T1Config::default()
    }
}

/// M2b: backward edges enter their target's poll entry, indirect probes read the swappable
/// table base.
fn entry_config() -> T1Config {
    T1Config {
        poll_backedges: true,
        poll_entry: true,
        poll_indirect_base: true,
        ..T1Config::default()
    }
}

/// M2b with exit-site polls at direct back edges and the table base for indirect exits.
fn indirect_base_config() -> T1Config {
    T1Config {
        poll_backedges: true,
        poll_indirect_base: true,
        ..T1Config::default()
    }
}

/// Every placement, for the tests that hold for each.
/// A named poll placement.
type Placement = (&'static str, fn() -> T1Config);
/// A named guest code shape.
type Shape = (&'static str, &'static [u32]);

const PLACEMENTS: [Placement; 3] = [
    ("backedge", backedge_config),
    ("entry", entry_config),
    ("indirect base", indirect_base_config),
];

/// With the byte clear the back-edge polls are invisible: every shape matches T0.
#[test]
fn backedge_polls_do_not_change_architectural_results() {
    for ((name, words), (placement, config)) in shapes_by_placement() {
        let name = &format!("{placement}: {name}");
        let outcome = check_with_config(
            name,
            words,
            &[],
            &|base| {
                let mut state = CpuState::new();
                state.sp = base + DATA_OFF as u64 + 0x400;
                state.x[1] = 1000;
                state
            },
            config(),
        );
        // Under the table-base form a cycle closed by an indirect branch has no poll at all.
        let polled = config().poll_entries() || !std::ptr::eq(words, INDIRECT);
        assert!(
            outcome.stats.poll_sites > 0 || !polled,
            "{name}: no poll was emitted"
        );
    }
}

/// Every shape is an endless chained cycle once its blocks are linked; a sibling thread's
/// store to the interrupt byte must bring the run back to the dispatcher.
#[test]
fn a_sibling_thread_stops_every_cycle_shape() {
    for ((name, words), (placement, config)) in shapes_by_placement() {
        let name = &format!("{placement}: {name}");
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, words);
        let mut state = CpuState::new();
        state.sp = mem.addr(DATA_OFF + 0x400);
        state.pc = mem.addr(CODE_OFF);
        state.x[1] = u64::MAX;
        let mut cache = new_cache();
        let mut jit = T1::new(config());
        let flag = core::ptr::addr_of_mut!(state.interrupt) as usize;
        let target = core::ptr::addr_of_mut!(state) as usize;
        let setter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            // SAFETY: `state` outlives the join; generated code only loads the two fields
            // `kick` stores.
            unsafe { rox_t1::kick(target as *mut CpuState) };
        });
        // Re-enter until a run comes back after the request. The first runs publish and chain
        // the cycle's blocks, after which a run only returns through a poll.
        let mut runs = 0u64;
        loop {
            let block = jit
                .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
                .expect("compiles");
            let exit = jit
                .run_block_with_mem(&block, &mut state, &mut mem)
                .expect("runs");
            runs += 1;
            assert!(exit.is_continue(), "{name}: unexpected exit {exit:?}");
            // SAFETY: as above.
            if unsafe { AtomicU8::from_ptr(flag as *mut u8) }.load(Ordering::Relaxed) != 0 {
                break;
            }
        }
        setter.join().expect("setter thread");
        // A linked cycle runs for the whole 20 ms inside one call; an unlinked one would come
        // back here hundreds of thousands of times.
        assert!(
            runs < 200,
            "{name}: the cycle was not chained ({runs} runs)"
        );
    }
}

/// A request pending at every block entry makes every poll leave; re-entering from the
/// reported PC must still reach exactly T0's result (the exits are precise).
#[test]
fn every_poll_exit_is_precise_and_re_enterable() {
    for ((name, words), (placement, config)) in shapes_by_placement() {
        let name = &format!("{placement}: {name}");
        let reference = check_with_config(
            name,
            words,
            &[],
            &|base| {
                let mut state = CpuState::new();
                state.sp = base + DATA_OFF as u64 + 0x400;
                state.x[1] = 50;
                state
            },
            config(),
        );
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, words);
        let mut state = CpuState::new();
        state.sp = mem.addr(DATA_OFF + 0x400);
        state.pc = mem.addr(CODE_OFF);
        state.x[1] = 50;
        let mut cache = new_cache();
        let mut jit = T1::new(config());
        let mut runs = 0;
        loop {
            // Interrupt every other entry: polls fire both at once and after some progress.
            state.interrupt = (runs % 2) as u8;
            let block = jit
                .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
                .expect("compiles");
            let exit = jit
                .run_block_with_mem(&block, &mut state, &mut mem)
                .expect("runs");
            runs += 1;
            assert!(
                runs < 100_000,
                "{name}: no progress under pending interrupts"
            );
            if !exit.is_continue() {
                break;
            }
        }
        for reg in [0usize, 1, 5, 6] {
            assert_eq!(
                state.x[reg], reference.t0.x[reg],
                "{name}: x{reg} differs from T0 after interrupted runs"
            );
        }
    }
}

/// Every shape under every placement.
fn shapes_by_placement() -> impl Iterator<Item = (Shape, Placement)> {
    PLACEMENTS
        .into_iter()
        .flat_map(|placement| SHAPES.into_iter().map(move |shape| (shape, placement)))
}

/// M2b: a cycle closed only by an indirect branch has no poll in its code at all. A store to
/// the interrupt byte alone does not stop it; `kick` also swaps the probe's table base, and
/// that stops it at the next probe.
#[test]
fn the_kick_stops_an_indirect_cycle_through_the_table_base() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, INDIRECT);
    let mut state = CpuState::new();
    state.sp = mem.addr(DATA_OFF + 0x400);
    state.pc = mem.addr(CODE_OFF);
    state.x[1] = u64::MAX;
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        count_indirect_hits: true,
        ..entry_config()
    });
    let target = core::ptr::addr_of_mut!(state) as usize;
    let kicker = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        // SAFETY: `state` outlives the join.
        unsafe { rox_t1::kick(target as *mut CpuState) };
    });
    let mut runs = 0u64;
    loop {
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("compiles");
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("runs");
        runs += 1;
        assert!(exit.is_continue());
        // SAFETY: as above.
        if unsafe { AtomicU8::from_ptr(core::ptr::addr_of_mut!(state.interrupt)) }
            .load(Ordering::Relaxed)
            != 0
        {
            break;
        }
    }
    kicker.join().expect("kicker thread");
    assert!(
        runs < 200,
        "the indirect cycle was not chained ({runs} runs)"
    );
    // The owner acknowledges the request; the next entry re-arms the real table.
    state.interrupt = 0;
    state.x[1] = 3;
    loop {
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("compiles");
        if !jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("runs")
            .is_continue()
        {
            break;
        }
    }
    assert_eq!(
        state.x[1], 0,
        "the loop finished after the request was handled"
    );
    let stats = jit.indirect_stats();
    assert!(
        stats.hits > 0,
        "the probe hit the real table again: {stats:?}"
    );
}
