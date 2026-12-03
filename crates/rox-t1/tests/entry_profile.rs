//! The block-entry profile ([`T1::enable_entry_profile`]) and translator reconfiguration
//! ([`T1::reconfigure`]).
//!
//! A program runs on T0 and, through a small dispatcher, on T1: the profile budget runs out in
//! the middle of the run, the dispatcher reads the register weights, ends the profile (which
//! patches the counters out) and optionally reconfigures the translator with another register
//! map, and the run must still finish with exactly T0's state.

mod common;

use common::{CODE_OFF, GuestMem};
use rox_a64::Persona;
use rox_asm::Reg;
use rox_interp::{Trap, step};
use rox_state::CpuState;
use rox_t1::{RegisterMap, T1, T1Config};

/// mov x8, #0 ; mov x6, #0
/// 1: bl f ; add w8, w8, #1 ; cmp w8, #200 ; b.ne 1b ; hlt
/// f: add x6, x6, x8 ; eor x5, x6, x8 ; add x5, x5, x6 ; add x9, x5, x6 ; ret
const CALLS: &[u32] = &[
    0xd2800008, 0xd2800006, 0x94000005, 0x11000508, 0x7103211f, 0x54ffffa1, 0xd4400000, 0x8b0800c6,
    0xca0800c5, 0x8b0600a5, 0x8b0600a9, 0xd65f03c0,
];

fn t0_result(mem: &mut GuestMem) -> CpuState {
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    loop {
        match step(&mut state, mem) {
            Ok(()) => {}
            Err(Trap::Halt) => return state,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
    }
}

/// Run `CALLS` on T1 with a profile of `budget` entries; at expiry, end the profile and, when
/// `remap` is given, reconfigure with that map. Returns the final state and the weights.
fn t1_result(budget: u64, remap: Option<RegisterMap>) -> (CpuState, [u64; 32], bool) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, CALLS);
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config::default());
    jit.enable_entry_profile(budget);
    let mut weights = [0u64; 32];
    let mut expired = false;
    for _ in 0..10_000 {
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("translates");
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("runs");
        if jit.entry_profile_expired() {
            assert!(!expired, "the profile expired twice");
            expired = true;
            weights = jit.entry_profile_register_weights(&mem, Persona::baseline());
            jit.end_entry_profile(&mut cache).expect("patches");
            if let Some(map) = remap {
                let config = T1Config {
                    register_map: map,
                    ..*jit.config()
                };
                jit.reconfigure(config);
            }
        }
        if !exit.is_continue() {
            return (state, weights, expired);
        }
    }
    panic!("T1 did not halt");
}

fn expected() -> CpuState {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, CALLS);
    t0_result(&mut mem)
}

fn assert_regs(label: &str, t0: &CpuState, t1: &CpuState) {
    for reg in 0..31 {
        assert_eq!(t0.xr(reg), t1.xr(reg), "{label}: x{reg}");
    }
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv");
    assert_eq!(t0.pc, t1.pc, "{label}: pc");
}

#[test]
fn the_profile_expires_counts_and_patches_out() {
    let t0 = expected();
    let (t1, weights, expired) = t1_result(50, None);
    assert!(expired, "a 50-entry budget must run out in a 200-call loop");
    assert_regs("profile", &t0, &t1);
    // The callee body touches x5, x6, x8 and x9 on every entry; x7 is never used.
    for reg in [5, 6, 8, 9] {
        assert!(weights[reg] > 0, "x{reg} has no weight: {weights:?}");
    }
    assert_eq!(weights[7], 0);
    assert!(weights[6] >= weights[9], "{weights:?}");
}

#[test]
fn a_budget_that_never_runs_out_changes_nothing() {
    let t0 = expected();
    let (t1, _, expired) = t1_result(1 << 40, None);
    assert!(!expired);
    assert_regs("long budget", &t0, &t1);
}

#[test]
fn reconfiguring_with_another_map_mid_run_keeps_the_result() {
    let t0 = expected();
    let homes = [
        (0, Reg::RBX),
        (5, Reg::R12),
        (6, Reg::R13),
        (8, Reg::R14),
        (9, Reg::R15),
        (30, Reg::R8),
        (1, Reg::R9),
    ];
    let map = RegisterMap::from_homes(&homes, Some(Reg::RBP)).expect("supported map");
    let (t1, _, expired) = t1_result(50, Some(map));
    assert!(expired);
    assert_regs("remapped", &t0, &t1);
}

/// The shared form of the profile ([`T1::share_entry_profile`], for a dispatcher whose
/// threads all run the counters): the counter table never moves, so run parameters read
/// before a window stay valid through every later window and a reconfiguration; ending a
/// window rewrites nothing but the head of each counter region (one atomic store of a short
/// jump over it), after which the window's blocks no longer count; and a second window
/// counts, and expires, in the blocks translated again for it. The result is still T0's.
#[test]
fn a_shared_profile_keeps_its_table_and_skips_finished_counters() {
    let t0 = expected();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, CALLS);
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config::default());
    jit.share_entry_profile();
    jit.enable_entry_profile(50);
    let params = jit.run_params();
    let total = |jit: &T1| -> u64 { jit.entry_profile_counts().iter().map(|&(_, n)| n).sum() };
    let mut windows = 0;
    let mut reconfigured = false;
    let mut halted = false;
    for _ in 0..10_000 {
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("translates");
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("runs");
        // SAFETY: the translator is alive and its profile is shared.
        let expired = unsafe { params.profile_expired() };
        assert_eq!(expired, jit.entry_profile_expired());
        if expired {
            windows += 1;
            let counted = total(&jit);
            if windows == 1 {
                assert!(counted >= 40, "the window counted {counted} entries");
            } else {
                assert!(counted >= 1, "the second window counted nothing");
            }
            let profiled: Vec<u64> = jit
                .entry_profile_counts()
                .iter()
                .map(|&(pc, _)| pc)
                .collect();
            jit.end_entry_profile(&mut cache).expect("ends");
            // SAFETY: as above.
            assert!(!unsafe { params.profile_expired() });
            assert_eq!(jit.run_params(), params, "ending a window moved the table");
            if windows == 1 {
                // Run on: the counters of the finished window are jumped over.
                let block = jit
                    .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
                    .expect("translates");
                let exit = jit
                    .run_block_with_mem(&block, &mut state, &mut mem)
                    .expect("runs");
                assert!(exit.is_continue());
                assert_eq!(
                    total(&jit),
                    counted,
                    "a finished window's counters still count"
                );
                // The next window starts from zero and counts through the same table, in
                // the blocks that are translated again for it (as the tier-up does with
                // the blocks of a new program phase). Translated again with everything
                // decoded, the loop closes inside one block, so one entry is all it gets.
                jit.enable_entry_profile(0);
                assert_eq!(total(&jit), 0);
                assert_eq!(jit.run_params(), params, "a new window moved the table");
                jit.invalidate_blocks(&cache, &profiled).expect("drops");
            } else if !reconfigured {
                reconfigured = true;
                let config = *jit.config();
                jit.reconfigure(config);
                assert_eq!(
                    jit.run_params(),
                    params,
                    "a reconfiguration moved the table"
                );
                assert_eq!(total(&jit), 0);
            }
            continue;
        }
        if !exit.is_continue() {
            halted = true;
            break;
        }
    }
    assert!(halted, "T1 did not halt");
    assert_eq!(windows, 2, "both windows must expire");
    assert!(reconfigured);
    assert_regs("shared profile", &t0, &state);
}

/// A thread that runs a shared profile on its own runner ([`T1::new_runner`],
/// [`rox_t1::T1Runner::run_detached`]) never writes the window's budget from generated code:
/// its blocks charge a private allowance, and when that is spent they leave at their own PC
/// until the dispatcher takes the next batch out of the budget
/// ([`rox_t1::RunParams::profile_take`]). The batches add up to the window's budget, the take
/// that finds it empty expires the window, and the program still computes T0's result.
#[test]
fn a_detached_runner_charges_a_shared_window_in_batches() {
    const BUDGET: u64 = 64;
    const BATCH: u32 = 8;
    let t0 = expected();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, CALLS);
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config::default());
    jit.share_entry_profile();
    jit.enable_entry_profile(BUDGET);
    let params = jit.run_params();
    let runner = jit.new_runner();
    let total = |jit: &T1| -> u64 { jit.entry_profile_counts().iter().map(|&(_, n)| n).sum() };
    // Nothing granted yet: a profiled block leaves at its own PC without running.
    runner.grant_profile(-1);
    let first = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("translates");
    let before = (state.pc, state.x);
    let exit = runner
        .run_detached(params, &first, &mut state, &mut mem)
        .expect("runs");
    assert!(exit.is_continue());
    assert_eq!(
        (state.pc, state.x),
        before,
        "a block ran without an allowance"
    );
    assert!(runner.profile_spent());
    let mut batches = 0u64;
    let mut ended = false;
    let mut halted = false;
    for _ in 0..100_000 {
        if runner.profile_spent() {
            // SAFETY: the translator is alive and its profile is shared.
            if !ended && unsafe { params.profile_take(BATCH) } {
                batches += 1;
                runner.grant_profile(i64::from(BATCH) - 1);
            } else {
                assert!(!ended, "an unlimited allowance was spent");
                // SAFETY: as above.
                assert!(unsafe { params.profile_expired() });
                assert!(jit.entry_profile_expired());
                jit.end_entry_profile(&mut cache).expect("ends");
                ended = true;
                runner.grant_profile(i64::MAX);
            }
        }
        // SAFETY: as above.
        assert!(!unsafe { params.profile_expired() });
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("translates");
        let before = (state.pc, state.x);
        let exit = runner
            .run_detached(params, &block, &mut state, &mut mem)
            .expect("runs");
        if !exit.is_continue() {
            halted = true;
            break;
        }
        if (state.pc, state.x) == before {
            // The entered block left at its own PC: only a spent allowance does that.
            assert!(runner.profile_spent(), "a block made no progress");
        }
    }
    assert!(halted, "T1 did not halt");
    assert!(ended, "the window never expired");
    assert_eq!(batches, BUDGET / u64::from(BATCH));
    let counted = total(&jit);
    assert!(
        (BUDGET..=BUDGET + 2 * batches + 4).contains(&counted),
        "the window counted {counted} entries"
    );
    assert_regs("detached shared profile", &t0, &state);
}

/// Lingering counters ([`T1::end_entry_profile_lingering`]): the window's cold blocks keep
/// counting after it ends, into the same table, without stopping anything; settling them
/// patches out the ones that counted; a later window reuses the table and ends as usual.
/// The result is still T0's.
#[test]
fn lingering_counters_keep_counting_until_settled() {
    let t0 = expected();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, CALLS);
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    let mut cache = common::new_cache();
    let mut jit = T1::new(T1Config::default());
    jit.enable_entry_profile(50);
    // 0: profile on; 1: lingering; 2: settled; 4: second window over.
    let mut phase = 0;
    let mut entries_seen = 0u64;
    for _ in 0..10_000 {
        let block = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect("translates");
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("runs");
        match phase {
            0 if jit.entry_profile_expired() => {
                // Every counter lingers.
                jit.end_entry_profile_lingering(&mut cache, u64::MAX)
                    .expect("ends");
                assert!(!jit.entry_profile_expired());
                phase = 1;
            }
            1 => {
                entries_seen = jit.lingering_entries();
                if entries_seen >= 40 {
                    let counts = jit.lingering_counts();
                    assert!(!counts.is_empty());
                    assert_eq!(counts.iter().map(|c| c.1).sum::<u64>(), entries_seen);
                    jit.settle_lingering(&mut cache).expect("settles");
                    assert_eq!(jit.lingering_entries(), 0);
                    phase = 2;
                }
            }
            2 => {
                // Every block that counted is patched out; nothing counts any more. A new
                // window reuses the table the lingering counters count through.
                assert_eq!(jit.lingering_entries(), 0);
                jit.enable_entry_profile(30);
                assert!(!jit.entry_profile_expired());
                jit.end_entry_profile(&mut cache).expect("ends");
                phase = 4;
            }
            _ => {}
        }
        if !exit.is_continue() {
            assert!(entries_seen >= 40, "the lingering counters did not count");
            assert_eq!(phase, 4, "the run ended before the second window");
            assert_regs("lingering", &t0, &state);
            return;
        }
    }
    panic!("T1 did not halt");
}
