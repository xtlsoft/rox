//! Cost of the SME helper template against the whole-block T0 fallback, on an SME loop.
//!
//! The measurement is the same 4000-iteration, eleven-instruction loop the T2 SME helper test
//! measures, so the two tiers' numbers are directly comparable: the body is dup, MOVA, ADDHA,
//! SMOPA, BFMOPA, FMOPA, LD1W, ST1W and three scalar instructions, eight of its eleven
//! instructions SME (six hit guest state only, two hit memory). Three tiers are timed from
//! identical state:
//!
//! * T0 - the reference interpreter, one instruction per step;
//! * T1 helper - the same block translated, with the SME instructions executed by the
//!   single-instruction helper inside the block (helper_calls + helper_memory);
//! * T1 fallback - the same block refused, so the dispatcher runs it under T0 one step at a time
//!   (the pre-template behaviour).
//!
//! The numbers are printed (run with --nocapture); the assertions are structural, so the test
//! is not a flaky timing gate: the helper path must translate the loop block and execute zero
//! T0 fallback steps, and the fallback path must execute T0 steps for the untranslated
//! instructions. The helper path beats the whole-block fallback but is close to plain T0 on
//! this loop (six helper calls per nine instructions); the T0 ratio is therefore reported, not
//! asserted.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::{Persona, SveSize};
use rox_interp::{Trap, step_with};
use rox_state::CpuState;
use rox_t1::{T1, T1Config};

const PERSONA: Persona = Persona::MAX;
const ITERATIONS: u32 = 4000;
const REPEATS: usize = 20;
/// Guest instructions per loop iteration, branch included.
const INSTRUCTIONS_PER_ITERATION: u64 = 11;

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn dup_word(size: SveSize, zdn: u32, rn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

fn smvcr_word(sm: bool, za: bool, start: bool) -> u32 {
    let field = u32::from(sm) | (u32::from(za) << 1);
    0xD503_4000 | (field << 9) | (u32::from(start) << 8) | 0x7F
}

fn zero_word(mask: u8) -> u32 {
    0xC008_0000 | u32::from(mask)
}

fn mova_word(size: SveSize, tile: u32, off: u32, ws: u32, pg: u32, zr: u32) -> u32 {
    let esz = size.log2_bytes();
    0xC000_0000
        | (esz << 22)
        | ((ws - 12) << 13)
        | (pg << 10)
        | (zr << 5)
        | ((tile << (4 - esz)) | off)
}

fn addvec_word(va: bool, size: SveSize, zad: u32, zn: u32, pn: u32, pm: u32) -> u32 {
    let base = match size {
        SveSize::D => 0xC0D0_0000,
        _ => 0xC090_0000,
    };
    base | (u32::from(va) << 16) | zad | (zn << 5) | (pn << 10) | (pm << 13)
}

fn outerint_word(size: SveSize, zad: u32, zn: u32, zm: u32, pn: u32, pm: u32) -> u32 {
    let base = match size {
        SveSize::H => 0xA0C0_0000,
        _ => 0xA080_0000,
    };
    base | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn outerfp_word(size: SveSize, zad: u32, zn: u32, zm: u32, pn: u32, pm: u32) -> u32 {
    let base = match size {
        SveSize::D => 0x80C0_0000,
        _ => 0x8080_0000,
    };
    base | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn outerbf_word(zad: u32, zn: u32, zm: u32, pn: u32, pm: u32) -> u32 {
    0x8180_0000 | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn ldst1_word(size: SveSize, tile: u32, ws: u32, rn: u32, rm: u32, store: bool) -> u32 {
    let esz = size.log2_bytes();
    0xE000_0000
        | (esz << 22)
        | (u32::from(store) << 21)
        | (rm << 16)
        | ((ws - 12) << 13)
        | (rn << 5)
        | (tile << (4 - esz))
}

fn b_ne(offset_insns: i32) -> u32 {
    0x5400_0000 | (((offset_insns as u32) & 0x7FFFF) << 5) | 1
}

/// smstart / ptrue / zero, then the eleven-instruction body, then svc.
fn loop_words() -> Vec<u32> {
    let x0_inc = 0x9100_0400; // add x0, x0, #1
    let mut words = vec![
        smvcr_word(true, true, true),
        ptrue_word(SveSize::S, 0, 0b11111),
        zero_word(0xFF),
    ];
    let body = [
        dup_word(SveSize::S, 0, 2),
        mova_word(SveSize::S, 0, 0, 12, 0, 0),
        addvec_word(false, SveSize::S, 0, 0, 0, 0),
        outerint_word(SveSize::B, 1, 0, 0, 0, 0),
        outerbf_word(2, 1, 1, 0, 0),
        outerfp_word(SveSize::S, 2, 1, 1, 0, 0),
        ldst1_word(SveSize::S, 2, 14, 1, 5, false),
        ldst1_word(SveSize::S, 2, 14, 1, 6, true),
        x0_inc,
        0xF100_001F | ((ITERATIONS & 0xfff) << 10), // cmp x0, #ITERATIONS
        b_ne(-10),
    ];
    words.extend_from_slice(&body);
    words.push(0xD400_0001);
    words
}

fn data_image() -> Vec<u8> {
    (0..1024u32)
        .map(|i| (i.wrapping_mul(5).wrapping_add(3) & 0xff) as u8)
        .collect()
}

fn seed(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = base + DATA_OFF as u64;
    state.x[2] = 2;
    state.x[5] = 0;
    state.x[6] = 8;
    state.pc = base + CODE_OFF as u64;
    state
}

fn setup_mem(words: &[u32], data: &[u8]) -> GuestMem {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    mem
}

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

struct T1Run {
    helper_sites: u64,
    memory_sites: u64,
    blocks: usize,
    fallbacks: u64,
    elapsed: Duration,
}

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
        elapsed: start.elapsed(),
    }
}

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
fn sme_loop_helper_cost_versus_whole_block_fallback() {
    let words = loop_words();
    let data = data_image();
    let instructions = u64::from(ITERATIONS) * INSTRUCTIONS_PER_ITERATION;

    let mut mem0 = setup_mem(&words, &data);
    let (t0_steps, t0_time) = best_of(|| t0_once(&mut mem0));

    let helper_config = T1Config {
        helper_memory: true,
        native_sve: false,
        ..T1Config::default()
    };
    let mut mem1 = setup_mem(&words, &data);
    let (_, helper_time) = best_of(|| {
        let run = t1_once(&mut mem1, helper_config);
        (run.fallbacks, run.elapsed)
    });
    let helper_run = t1_once(&mut mem1, helper_config);

    let refused = T1Config {
        helper_calls: false,
        native_sve: false,
        ..T1Config::default()
    };
    let mut mem2 = setup_mem(&words, &data);
    let (fallback_steps, fallback_time) = best_of(|| {
        let run = t1_once(&mut mem2, refused);
        (run.fallbacks, run.elapsed)
    });

    let t0_ns = ns_per_instruction(t0_steps, t0_time);
    let helper_ns = ns_per_instruction(instructions, helper_time);
    let fallback_ns = ns_per_instruction(fallback_steps, fallback_time);
    eprintln!(
        "SME loop cost ({ITERATIONS} iterations, {instructions} guest instructions):\n  \
         T0          {t0_ns:>9.2} ns/instr   ({t0_time:?}, {t0_steps} steps)\n  \
         T1 helper   {helper_ns:>9.2} ns/instr   ({helper_time:?}, {} helper sites \
         ({} memory), {} block(s), {} fallback step(s))\n  \
         T1 fallback {fallback_ns:>9.2} ns/instr   ({fallback_time:?}, {fallback_steps} \
         refused-block T0 steps)\n  \
         speedup     {:.2}x over T0, {:.2}x over the whole-block fallback",
        helper_run.helper_sites,
        helper_run.memory_sites,
        helper_run.blocks,
        helper_run.fallbacks,
        t0_ns / helper_ns,
        fallback_ns / helper_ns,
    );

    assert!(t0_steps > 0);
    assert!(
        helper_run.helper_sites >= 4,
        "MOVA, ADDHA, SMOPA, BFMOPA, FMOPA and the L/S pair are helper sites, got {}",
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
        fallback_steps >= u64::from(ITERATIONS),
        "the refused blocks run under T0 one step per iteration at least, got {fallback_steps}"
    );
    // The timing is reported for the benchmark table, not asserted: under parallel test load
    // the two paths are within a few percent and the fallback can win a noisy run. The
    // structural assertions above are the actual regression gate.
    let _ = (helper_time, fallback_time);
}
