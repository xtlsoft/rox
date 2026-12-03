//! Cost of the native NEON templates against the whole-block T0 fallback.
//!
//! The measurement is a 5000-iteration loop shaped like the `advsimd` benchmark kernel: twelve
//! AdvSIMD instructions and two scalar instructions per iteration, one translated block. Three
//! tiers are timed from identical state:
//!
//! * **T0** - the reference interpreter, one instruction per step;
//! * **T1 native** - the same block translated, with the twelve NEON instructions emitted as
//!   inline SSE templates;
//! * **T1 fallback** - the same block refused (`native_neon` and `helper_calls` off), so the
//!   dispatcher runs it under T0: the pre-template behaviour.
//!
//! The numbers are printed (`--nocapture`); the assertions are structural so the test is not a
//! flaky timing gate: the native path must translate the loop and take no fallback step, the
//! refused path must take at least one T0 step per iteration, and the native path must be
//! faster than both alternatives.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_interp::{Trap, step_with};
use rox_state::CpuState;
use rox_t1::{T1, T1Config, T1Stats};

const ITERATIONS: u64 = 5000;
const REPEATS: usize = 20;
/// Guest instructions per loop iteration, branch included.
const INSTRUCTIONS_PER_ITERATION: u64 = 14;

/// The benchmark kernel's vector instructions, all covered by the native templates.
const BODY: &[u32] = &[
    0x4E22_8420, // add v0.4s, v0.4s, v1.4s
    0x6EA2_8420, // sub v1.4s, v1.4s, v2.4s
    0x6E22_1C20, // eor v2.16b, v2.16b, v0.16b
    0x4E22_1C20, // and v3.16b, v3.16b, v1.16b
    0x4EA2_1C20, // orr v4.16b, v4.16b, v2.16b
    0x4EA2_3420, // cmgt v5.4s, v5.4s, v6.4s
    0x4E22_8420, // add v6.4s, v6.4s, v3.4s
    0x6EA2_8420, // sub v7.4s, v7.4s, v4.4s
    0x6E22_1C20, // eor v8.16b, v8.16b, v5.16b
    0x4E22_1C20, // and v9.16b, v9.16b, v6.16b
    0x4F27_5420, // shl v10.4s, v10.4s, #7
    0x6EA0_B820, // neg v11.4s, v11.4s
];

/// The vector body plus `subs x0, x0, #1` and `b.ne`.
fn loop_words() -> Vec<u32> {
    let mut words = BODY.to_vec();
    words.push(0xF100_0400); // subs x0, x0, #1
    words.push(0x54FF_FE61); // b.ne, back to the first instruction (-13 instructions)
    words.push(0xD400_0001); // svc #0
    words
}

fn seed(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[0] = ITERATIONS;
    state.pc = base + CODE_OFF as u64;
    for reg in 0..12 {
        state.v[reg] = 0x0101_0101_0101_0101_0202_0202_0202_0202u128.rotate_left(reg as u32 * 7)
            | 0x0000_0001_0000_0001;
    }
    state
}

fn setup_mem(words: &[u32]) -> GuestMem {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem
}

/// One T0 run of the whole program: (instructions executed, elapsed).
fn t0_once(mem: &mut GuestMem) -> (u64, Duration) {
    let start = Instant::now();
    let mut state = seed(mem.base());
    let mut steps = 0u64;
    loop {
        match step_with(&mut state, mem, &Persona::MAX) {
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
    stats: T1Stats,
    /// T0 fallback steps the dispatcher had to take (one per refused block execution).
    fallbacks: u64,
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
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => Some(*block),
            None => match jit.compile(&mut cache, &state, mem, pc, Persona::MAX) {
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
                match step_with(&mut state, mem, &Persona::MAX) {
                    Ok(()) => {}
                    Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
                    Err(other) => panic!("fallback trapped: {other:?}"),
                }
            }
        }
    }
    T1Run {
        stats: jit.stats(),
        fallbacks,
        elapsed: start.elapsed(),
    }
}

/// Run `run` `REPEATS` times and keep the fastest wall time.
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
fn neon_loop_native_cost_versus_whole_block_fallback() {
    let words = loop_words();
    let instructions = ITERATIONS * INSTRUCTIONS_PER_ITERATION;

    let mut mem0 = setup_mem(&words);
    let (t0_steps, t0_time) = best_of(|| t0_once(&mut mem0));

    let native_config = T1Config::default();
    let mut mem1 = setup_mem(&words);
    let (_, native_time) = best_of(|| {
        let run = t1_once(&mut mem1, native_config);
        (run.fallbacks, run.elapsed)
    });
    let native_run = t1_once(&mut mem1, native_config);

    let refused = T1Config {
        helper_calls: false,
        native_neon: false,
        ..T1Config::default()
    };
    let mut mem2 = setup_mem(&words);
    let (fallback_steps, fallback_time) = best_of(|| {
        let run = t1_once(&mut mem2, refused);
        (run.fallbacks, run.elapsed)
    });

    let t0_ns = ns_per_instruction(t0_steps, t0_time);
    let native_ns = ns_per_instruction(instructions, native_time);
    let fallback_ns = ns_per_instruction(fallback_steps, fallback_time);
    eprintln!(
        "NEON loop cost ({ITERATIONS} iterations, {instructions} guest instructions):\n  \
         T0          {t0_ns:>9.2} ns/instr   ({t0_time:?}, {t0_steps} steps)\n  \
         T1 native   {native_ns:>9.2} ns/instr   ({native_time:?}, {} native NEON sites, \
         {} fallback step(s))\n  \
         T1 fallback {fallback_ns:>9.2} ns/instr   ({fallback_time:?}, {fallback_steps} \
         refused-block T0 steps)\n  \
         speedup     {:.2}x over T0, {:.2}x over the whole-block fallback",
        native_run.stats.native_neon_sites,
        native_run.fallbacks,
        t0_ns / native_ns,
        fallback_ns / native_ns,
    );

    assert!(t0_steps > 0);
    assert_eq!(
        native_run.stats.native_neon_sites,
        BODY.len() as u64,
        "every vector instruction is a native template"
    );
    assert_eq!(
        native_run.stats.native_neon_fallbacks, 0,
        "integer templates need no fallback"
    );
    assert_eq!(
        native_run.fallbacks, 0,
        "the native path takes no whole-block fallback"
    );
    assert!(
        fallback_steps >= ITERATIONS,
        "the refused block runs under T0 one step per instruction at least, got {fallback_steps}"
    );
    assert!(
        native_time < fallback_time,
        "the native path ({native_time:?}) must beat the whole-block fallback ({fallback_time:?})"
    );
    assert!(
        native_time < t0_time,
        "the native path ({native_time:?}) must beat T0 ({t0_time:?})"
    );
}
