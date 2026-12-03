//! `T1Runner`: the per-thread half of the translator (milestone M3 of
//! docs/design/PARALLEL-THREADS.md). Blocks are shared; each runner has its own indirect
//! table, refilled by its own thread and flushed when the translator drops blocks.

mod common;

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, T1Runner, TranslatedBlock};

/// `hlt #0`
const HLT: u32 = 0xd440_0000;
/// An indirect loop (`adr x2, L; L: add x0; sub x1; cbz x1, out; br x2; out: hlt`): every
/// iteration takes the `br`, so the probe decides between a hit and a dispatcher round trip.
const INDIRECT: &[u32] = &[
    0x10000022, 0x91000400, 0xd1000421, 0xb4000041, 0xd61f0040, HLT,
];

fn config() -> T1Config {
    T1Config {
        count_indirect_hits: true,
        ..T1Config::default()
    }
}

fn fresh_state(mem: &GuestMem, iterations: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = mem.addr(DATA_OFF + 0x400);
    state.pc = mem.addr(CODE_OFF);
    state.x[1] = iterations;
    state
}

/// Translate every block of the loop with the primary runner, returning them by PC.
fn translate_all(
    jit: &mut T1,
    cache: &mut rox_cache::Cache,
    mem: &mut GuestMem,
) -> Vec<TranslatedBlock> {
    let mut state = fresh_state(mem, 3);
    let mut blocks = Vec::new();
    loop {
        let block = jit
            .compile(cache, &state, mem, state.pc, Persona::baseline())
            .expect("compiles");
        if !blocks
            .iter()
            .any(|b: &TranslatedBlock| b.guest_pc == block.guest_pc)
        {
            blocks.push(block);
        }
        if !jit
            .run_block_with_mem(&block, &mut state, mem)
            .expect("runs")
            .is_continue()
        {
            return blocks;
        }
    }
}

/// Run the loop to its `hlt` on `runner`, refilling the runner's table on every return to
/// this "dispatcher", and return the final state and the number of dispatcher iterations.
fn run_on(
    jit: &T1,
    runner: &mut T1Runner,
    cache: &rox_cache::Cache,
    blocks: &[TranslatedBlock],
    mut state: CpuState,
) -> (CpuState, u64) {
    let mut dispatches = 0;
    loop {
        let block = *blocks
            .iter()
            .find(|block| block.guest_pc == state.pc)
            .expect("every PC of the loop is translated");
        dispatches += 1;
        let exit = jit.run_block_on(runner, &block, &mut state).expect("runs");
        match exit {
            BlockExit::NextPc(pc) => {
                jit.refill_runner(runner, cache, pc);
            }
            BlockExit::Stop { .. } => return (state, dispatches),
            other => panic!("unexpected exit {other:?}"),
        }
    }
}

/// A second runner starts empty: its first indirect branches miss and come back to the
/// dispatcher, which refills that runner only. Afterwards it runs the loop chained, with the
/// same result as the primary runner, and the primary runner's table is untouched.
#[test]
fn a_new_runner_fills_its_own_table_and_matches_the_primary() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, INDIRECT);
    let mut cache = new_cache();
    let mut jit = T1::new(config());
    let blocks = translate_all(&mut jit, &mut cache, &mut mem);
    let primary_entries = jit.dispatch_entries();
    let primary_probes = jit.indirect_stats();

    let mut runner = jit.new_runner();
    assert_eq!(runner.dispatch_entries(), 0, "a new runner starts empty");
    let (state, dispatches) = run_on(&jit, &mut runner, &cache, &blocks, fresh_state(&mem, 1000));
    assert_eq!(state.x[0], 1000);
    assert_eq!(state.x[1], 0);
    assert!(
        dispatches < 10,
        "after one refill the loop stays in generated code ({dispatches} dispatches)"
    );
    let (hits, misses) = runner.probe_counts();
    assert!(
        hits >= 990,
        "the runner's own table served the loop: {hits} hits"
    );
    assert!(misses >= 1, "the first probe missed the empty table");
    assert_eq!(
        jit.dispatch_entries(),
        primary_entries,
        "the primary table is untouched"
    );
    assert_eq!(jit.indirect_stats().hits, primary_probes.hits);

    // The primary runner computes the same thing.
    let mut state = fresh_state(&mem, 1000);
    loop {
        let block = *blocks.iter().find(|b| b.guest_pc == state.pc).unwrap();
        if !jit
            .run_block(&block, &mut state)
            .expect("runs")
            .is_continue()
        {
            break;
        }
    }
    assert_eq!(state.x[0], 1000);
}

/// Dropping blocks bumps the translator epoch; a runner that synchronises afterwards flushes
/// its whole table instead of keeping entries into dropped blocks.
#[test]
fn an_invalidation_flushes_other_runners_at_their_next_sync() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, INDIRECT);
    let mut cache = new_cache();
    let mut jit = T1::new(config());
    let blocks = translate_all(&mut jit, &mut cache, &mut mem);
    let mut runner = jit.new_runner();
    let _ = run_on(&jit, &mut runner, &cache, &blocks, fresh_state(&mem, 10));
    assert!(runner.dispatch_entries() > 0);
    let epoch = jit.code_epoch();
    // Publishing does not move the epoch, dropping does.
    let start = mem.addr(CODE_OFF);
    let report = jit
        .invalidate_range(&cache, start, start + 4 * INDIRECT.len() as u64)
        .expect("invalidates");
    assert!(!report.guest_pcs.is_empty());
    assert!(jit.code_epoch() > epoch, "dropping blocks bumps the epoch");
    jit.sync_runner(&mut runner);
    assert_eq!(runner.dispatch_entries(), 0, "the stale table was flushed");
    // A runner created after the drop is already current and keeps its entries.
    let mut fresh = jit.new_runner();
    let blocks = translate_all(&mut jit, &mut cache, &mut mem);
    let (state, _) = run_on(&jit, &mut fresh, &cache, &blocks, fresh_state(&mem, 10));
    assert_eq!(state.x[0], 10);
    jit.sync_runner(&mut fresh);
    assert!(
        fresh.dispatch_entries() > 0,
        "no drop since: nothing flushed"
    );
}

/// The translator is shared, the runners are not: two host threads run the same translated
/// blocks at once, each with its own runner and `CpuState`, and both get the exact result.
#[test]
fn two_host_threads_run_shared_blocks_with_their_own_runners() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, INDIRECT);
    let mut cache = new_cache();
    let mut jit = T1::new(config());
    let blocks = translate_all(&mut jit, &mut cache, &mut mem);

    /// Shares the translator read-only for the duration of the scope. Running takes `&T1`
    /// and touches only the runner passed in, the frame on the running stack and the state;
    /// the M4 runtime puts the translator behind its lock instead.
    struct Shared<'a>(&'a T1, &'a rox_cache::Cache, &'a [TranslatedBlock]);
    // SAFETY: nothing mutates the translator, the cache or the block handles while the scope
    // runs (no compile, no invalidation), and the per-thread run-time state is in each
    // thread's own runner.
    unsafe impl Sync for Shared<'_> {}
    let shared = Shared(&jit, &cache, &blocks);
    let iterations = [200_000u64, 300_000];
    std::thread::scope(|scope| {
        let handles: Vec<_> = iterations
            .iter()
            .map(|&n| {
                let shared = &shared;
                let state = fresh_state(&mem, n);
                scope.spawn(move || {
                    let mut runner = shared.0.new_runner();
                    let (state, dispatches) =
                        run_on(shared.0, &mut runner, shared.1, shared.2, state);
                    (state, dispatches, runner.probe_counts())
                })
            })
            .collect();
        for (handle, n) in handles.into_iter().zip(iterations) {
            let (state, dispatches, (hits, _)) = handle.join().expect("runner thread");
            assert_eq!(state.x[0], n, "thread with {n} iterations");
            assert_eq!(state.x[1], 0);
            assert!(dispatches < 10, "{dispatches} dispatches");
            assert!(hits + 10 >= n, "{hits} probe hits for {n} iterations");
        }
    });
}
