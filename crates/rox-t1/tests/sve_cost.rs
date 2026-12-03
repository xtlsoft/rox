//! Cost of the helper-call template against the whole-block T0 fallback, on an SVE loop.
//!
//! The measurement is a 4000-iteration loop whose body is ptrue + ld1w + add z + st1w + three
//! scalar instructions: one block, four of its nine instructions SVE. Three tiers are timed
//! from identical state:
//!
//! * **T0** - the reference interpreter, one instruction per step;
//! * **T1 helper** - the same block translated, with the SVE instructions executed by the
//!   single-instruction helper inside the block (`helper_calls` + `helper_memory`);
//! * **T1 fallback** - the same block refused, so the dispatcher runs the whole block under T0
//!   (the pre-template behaviour, one refusal lookup plus one T0 step per instruction).
//!
//! The numbers are printed (run with `--nocapture`); the assertions are structural, so the
//! test is not a flaky timing gate: the helper path must translate the loop block and execute
//! zero T0 fallback steps, the fallback path must execute one step per instruction, and the
//! helper path must cost far fewer dispatcher round trips (each one a block lookup plus a host
//! call or a T0 step) than either T0 or the fallback. Round trips are a deterministic proxy
//! for the speed claim: wall-clock ordering failed under machine load, while the helper path's
//! advantage is two orders of magnitude in round trips.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::{Persona, SveSize};
use rox_interp::{Trap, step_with};
use rox_state::CpuState;
use rox_t1::{T1, T1Config};

const PERSONA: Persona = Persona::MAX;
const ITERATIONS: u64 = 4000;
const REPEATS: usize = 20;
/// Guest instructions per loop iteration, branch included.
const INSTRUCTIONS_PER_ITERATION: u64 = 9;

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn add_imm_word(size: SveSize, zdn: u32, imm: u32) -> u32 {
    0x2520_C000 | (size.log2_bytes() << 22) | (imm << 5) | zdn
}

fn ldst_imm_word(store: bool, pg: u32, rn: u32, zt: u32) -> u32 {
    (0xA540 << 16)
        | if store { 0x4000_0000 } else { 0 }
        | if store { 0xE000 } else { 0xA000 }
        | (pg << 10)
        | (rn << 5)
        | zt
}

/// ptrue p0.s, all / ld1w / add z0.s, z0.s, #1 / st1w / add x0 / add x1 / cmp x0, #4000 /
/// b.ne / svc #0.
fn loop_words() -> Vec<u32> {
    vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        ldst_imm_word(false, 0, 1, 0),
        add_imm_word(SveSize::S, 0, 1),
        ldst_imm_word(true, 0, 1, 0),
        0x9100_0400, // add x0, x0, #1
        0x9100_4021, // add x1, x1, #16
        0xF13E_801F, // cmp x0, #4000
        0x54FF_FF21, // b.ne 0
        0xD400_0001, // svc #0
    ]
}

fn data_image() -> Vec<u8> {
    let mut data = Vec::new();
    for i in 0..64u32 {
        data.extend_from_slice(&(i + 1).to_le_bytes());
    }
    data
}

fn seed(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = base + DATA_OFF as u64;
    state.pc = base + CODE_OFF as u64;
    state
}

fn setup_mem(words: &[u32], data: &[u8]) -> GuestMem {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    mem
}

/// One T0 run of the whole program: (instructions executed, elapsed).
fn t0_once(mem: &mut GuestMem) -> (u64, Duration) {
    let start = Instant::now();
    let mut state = seed(mem.base());
    let mut steps = 0u64;
    loop {
        match step_with(&mut state, mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 10_000_000, "T0 did not stop");
    }
    (steps, start.elapsed())
}

/// What one T1 dispatch run did.
struct T1Run {
    helper_sites: u64,
    memory_sites: u64,
    blocks: usize,
    /// T0 fallback steps the dispatcher had to take (one per refused block execution).
    fallbacks: u64,
    /// Dispatcher round trips: translated-block runs plus T0 fallback steps.
    dispatches: u64,
    elapsed: Duration,
}

/// One T1 run, compiling on demand like the CLI dispatcher, falling back per refused block.
fn t1_once(mem: &mut GuestMem, config: T1Config) -> T1Run {
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, rox_t1::TranslatedBlock> = HashMap::new();
    let start = Instant::now();
    let mut state = seed(mem.base());
    let mut fallbacks = 0u64;
    let mut dispatches = 0u64;
    loop {
        dispatches += 1;
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => Some(*block),
            None => match jit.compile(&mut cache, &state, mem, pc, PERSONA) {
                Ok(block) => {
                    blocks.insert(pc, block);
                    Some(block)
                }
                Err(rox_t1::T1Error::Unsupported { .. }) => None,
                Err(other) => panic!("T1 compile failed: {other}"),
            },
        };
        match block {
            Some(block) => {
                let exit = jit
                    .run_block_with_mem(&block, &mut state, mem)
                    .unwrap_or_else(|error| panic!("block failed: {error}"));
                if !exit.is_continue() {
                    break;
                }
            }
            None => {
                fallbacks += 1;
                match step_with(&mut state, mem, &PERSONA) {
                    Ok(()) => {}
                    Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
                    Err(other) => panic!("fallback trapped: {other:?}"),
                }
            }
        }
    }
    let stats = jit.stats();
    T1Run {
        helper_sites: stats.helper_sites,
        memory_sites: stats.helper_memory_sites,
        blocks: blocks.len(),
        fallbacks,
        dispatches,
        elapsed: start.elapsed(),
    }
}

/// Run `run` `REPEATS` times and keep the fastest wall time, with the counter from that run.
fn best_of(mut run: impl FnMut() -> (u64, Duration)) -> (u64, Duration) {
    let mut best = Duration::MAX;
    let mut counter = 0;
    for _ in 0..REPEATS {
        let (value, elapsed) = run();
        counter = value;
        best = best.min(elapsed);
    }
    (counter, best)
}

fn ns_per_instruction(instructions: u64, elapsed: Duration) -> f64 {
    elapsed.as_nanos() as f64 / instructions as f64
}

#[test]
fn sve_loop_helper_cost_versus_whole_block_fallback() {
    let words = loop_words();
    let data = data_image();
    let instructions = ITERATIONS * INSTRUCTIONS_PER_ITERATION;

    // T0: the reference cost of the same program.
    let mut mem0 = setup_mem(&words, &data);
    let (t0_steps, t0_time) = best_of(|| t0_once(&mut mem0));

    // T1 with the helper template.
    let mut mem1 = setup_mem(&words, &data);
    let helper_config = T1Config {
        helper_memory: true,
        native_sve: false,
        ..T1Config::default()
    };
    let (_, helper_time) = best_of(|| {
        let run = t1_once(&mut mem1, helper_config);
        (run.fallbacks, run.elapsed)
    });
    let helper_run = t1_once(&mut mem1, helper_config);

    // T1 with the whole-block refusal (the pre-template behaviour).
    let mut mem2 = setup_mem(&words, &data);
    let refused = T1Config {
        helper_calls: false,
        native_sve: false,
        ..T1Config::default()
    };
    let (fallback_steps, fallback_time) = best_of(|| {
        let run = t1_once(&mut mem2, refused);
        (run.fallbacks, run.elapsed)
    });
    let fallback_run = t1_once(&mut mem2, refused);

    let t0_ns = ns_per_instruction(t0_steps, t0_time);
    let helper_ns = ns_per_instruction(instructions, helper_time);
    let fallback_ns = ns_per_instruction(fallback_steps, fallback_time);
    eprintln!(
        "SVE loop cost ({ITERATIONS} iterations, {instructions} guest instructions):\n  \
         T0          {t0_ns:>9.2} ns/instr   ({t0_time:?}, {t0_steps} steps)\n  \
         T1 helper   {helper_ns:>9.2} ns/instr   ({helper_time:?}, {} helper sites \
         ({} memory), {} block(s), {} fallback step(s), {} dispatch(es))\n  \
         T1 fallback {fallback_ns:>9.2} ns/instr   ({fallback_time:?}, {fallback_steps} refused-block T0 steps)\n  \
         speedup     {:.2}x over T0, {:.2}x over the whole-block fallback",
        helper_run.helper_sites,
        helper_run.memory_sites,
        helper_run.blocks,
        helper_run.fallbacks,
        helper_run.dispatches,
        t0_ns / helper_ns,
        fallback_ns / helper_ns,
    );

    assert!(t0_steps > 0);
    assert!(
        helper_run.helper_sites >= 2,
        "the L/S pair are helper sites, got {}",
        helper_run.helper_sites
    );
    assert_eq!(
        helper_run.fallbacks, 0,
        "the helper path takes no whole-block fallback"
    );
    assert!(
        helper_run.blocks <= 3,
        "one body block plus the exit block, got {}",
        helper_run.blocks
    );
    assert!(
        fallback_steps >= ITERATIONS,
        "the refused blocks run under T0 one step per iteration at least, got {fallback_steps}"
    );
    // The speed claim, without the wall clock: the helper path keeps the loop inside one
    // chained translated block, so it returns to the dispatcher a handful of times, while the
    // fallback pays a round trip (a refusal lookup plus a T0 step) per guest instruction and T0
    // a step per instruction.
    assert!(
        helper_run.dispatches * 100 < fallback_run.dispatches,
        "the helper path ({} dispatches) must need far fewer round trips than the whole-block \
         fallback ({} dispatches)",
        helper_run.dispatches,
        fallback_run.dispatches
    );
    assert!(
        helper_run.dispatches * 100 < t0_steps,
        "the helper path ({} dispatches) must need far fewer round trips than T0 ({t0_steps} steps)",
        helper_run.dispatches
    );
}
