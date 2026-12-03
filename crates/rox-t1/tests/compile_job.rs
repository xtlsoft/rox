//! The three-step translation (`T1::compile_prepare`, `CompileJob::emit`,
//! `T1::compile_finish`) that lets a dispatcher emit a block without its translator lock:
//! it must publish exactly what `T1::compile` publishes, and a job that was prepared against
//! something that is gone meanwhile must publish nothing.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_cache::Cache;
use rox_state::CpuState;
use rox_t1::{Prepared, T1, T1Config, TranslatedBlock};

/// A loop that calls a function five times: a paired call, a conditional back edge, a
/// return and a halt.
const PROGRAM: &[u32] = &[
    0xd28000a1, // 00: movz x1, #5
    0xd2800000, // 04: movz x0, #0
    0x94000004, // 08: bl 0x18
    0xf1000421, // 0c: subs x1, x1, #1
    0x54ffffc1, // 10: b.ne 0x08
    0xd4400000, // 14: hlt
    0x91000c00, // 18: add x0, x0, #3
    0xd65f03c0, // 1c: ret
];

fn start(pc: u64) -> CpuState {
    let mut state = CpuState::new();
    state.pc = pc;
    state
}

fn translate(
    jit: &mut T1,
    cache: &mut Cache,
    mem: &GuestMem,
    state: &CpuState,
    pc: u64,
    steps: bool,
) -> TranslatedBlock {
    if !steps {
        return jit
            .compile(cache, state, mem, pc, Persona::baseline())
            .expect("translatable");
    }
    match jit
        .compile_prepare(cache, state, mem, pc, Persona::baseline())
        .expect("translatable")
    {
        Prepared::Done(block) => block,
        Prepared::Job(job) => {
            assert_eq!(job.entry_pc(), pc);
            let emitted = job.emit();
            jit.compile_finish(cache, mem, emitted, Persona::baseline())
                .expect("publishes")
                .expect("nothing changed between the steps")
        }
    }
}

/// Run the program to its halt, translating on demand; returns `x0`.
fn run(jit: &mut T1, cache: &mut Cache, mem: &GuestMem, steps: bool) -> u64 {
    let mut state = start(mem.addr(CODE_OFF));
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    for _ in 0..10_000 {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = translate(jit, cache, mem, &state, pc, steps);
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit.run_block(&block, &mut state).expect("block runs");
        if !exit.is_continue() {
            return state.x[0];
        }
    }
    panic!("guest did not halt");
}

fn configs() -> Vec<(&'static str, T1Config)> {
    let polled = T1Config {
        poll_backedges: true,
        ..T1Config::default()
    };
    vec![("default", T1Config::default()), ("polled", polled)]
}

#[test]
fn the_three_steps_publish_what_compile_publishes() {
    for (label, config) in configs() {
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, PROGRAM);
        let mut cache = new_cache();
        let (base, capacity) = (cache.rx_addr(), cache.capacity());
        let mut jit = T1::new(config);
        assert_eq!(run(&mut jit, &mut cache, &mem, false), 15, "{label}");
        let whole = jit.cache_image(&cache).expect("export");
        let used = cache.used();
        drop(cache);

        // The same cache addresses, so every embedded address agrees byte for byte.
        let mut cache = Cache::new_at(base - capacity as u64, capacity).expect("reopen the cache");
        assert_eq!(cache.rx_addr(), base);
        let mut jit = T1::new(config);
        assert_eq!(run(&mut jit, &mut cache, &mem, true), 15, "{label}");
        let stepped = jit.cache_image(&cache).expect("export");
        assert_eq!(cache.used(), used, "{label}: the same bytes were allocated");
        assert_eq!(stepped.blocks, whole.blocks, "{label}: identical blocks");
        assert_eq!(
            stepped.dispatch, whole.dispatch,
            "{label}: identical dispatch slots"
        );
    }
}

#[test]
fn a_job_is_stale_once_a_block_was_dropped() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, PROGRAM);
    let head = mem.addr(CODE_OFF);
    let call = mem.addr(CODE_OFF + 8);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    let state = start(head);
    translate(&mut jit, &mut cache, &mem, &state, head, true);
    let Prepared::Job(job) = jit
        .compile_prepare(&mut cache, &state, &mem, call, Persona::baseline())
        .expect("prepares")
    else {
        panic!("the call block is not resident yet");
    };
    let emitted = job.emit();
    // Another thread drops a block while this one emits.
    let report = jit
        .invalidate_range(&cache, head, head + 4)
        .expect("invalidate");
    assert_eq!(report.guest_pcs, vec![head]);
    let blocks = jit.guest_blocks().count();
    let used = cache.used();
    let published = jit
        .compile_finish(&mut cache, &mem, emitted, Persona::baseline())
        .expect("a stale job is not an error");
    assert!(published.is_none(), "the job was prepared before the drop");
    assert_eq!(jit.guest_blocks().count(), blocks, "nothing was published");
    assert_eq!(cache.used(), used, "nothing was allocated");
    // The retry translates as usual, and the program still runs.
    translate(&mut jit, &mut cache, &mem, &state, call, true);
    let mut jit = T1::new(T1Config::default());
    let mut cache = new_cache();
    assert_eq!(run(&mut jit, &mut cache, &mem, true), 15);
}

#[test]
fn the_second_of_two_jobs_for_one_pc_returns_the_first_block() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, PROGRAM);
    let head = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    let state = start(head);
    let mut jobs = Vec::new();
    for _ in 0..2 {
        match jit
            .compile_prepare(&mut cache, &state, &mem, head, Persona::baseline())
            .expect("prepares")
        {
            Prepared::Job(job) => jobs.push(job.emit()),
            Prepared::Done(_) => panic!("nothing is resident yet"),
        }
    }
    let second = jobs.pop().unwrap();
    let first = jobs.pop().unwrap();
    let block = jit
        .compile_finish(&mut cache, &mem, first, Persona::baseline())
        .expect("publishes")
        .expect("fresh");
    let used = cache.used();
    let blocks = jit.guest_blocks().count();
    let again = jit
        .compile_finish(&mut cache, &mem, second, Persona::baseline())
        .expect("publishes")
        .expect("the resident block");
    assert_eq!(again.entry, block.entry, "the block a sibling published");
    assert_eq!(
        cache.used(),
        used,
        "the duplicate emitted nothing into the cache"
    );
    assert_eq!(jit.guest_blocks().count(), blocks, "and published nothing");
}

#[test]
fn an_untranslatable_block_is_refused_by_either_path() {
    let mut mem = GuestMem::new();
    // An unallocated encoding.
    mem.install_words(CODE_OFF, &[0x0000_0000, 0xd4400000]);
    let pc = mem.addr(CODE_OFF);
    let state = start(pc);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    let whole = jit
        .compile(&mut cache, &state, &mem, pc, Persona::baseline())
        .map(|_| ());
    let mut jit = T1::new(T1Config::default());
    let stepped = match jit.compile_prepare(&mut cache, &state, &mem, pc, Persona::baseline()) {
        Ok(Prepared::Done(_)) => Ok(()),
        Ok(Prepared::Job(job)) => jit
            .compile_finish(&mut cache, &mem, job.emit(), Persona::baseline())
            .map(|_| ()),
        Err(error) => Err(error),
    };
    assert_eq!(format!("{whole:?}"), format!("{stepped:?}"));
}
