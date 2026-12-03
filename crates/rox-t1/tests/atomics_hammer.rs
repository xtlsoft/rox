//! Host-thread hammer harness for the native atomics (docs/design/PARALLEL-THREADS.md, M1).
//!
//! Several host threads run guest code against one shared, identity-mapped data word at the
//! same time: each thread owns its translator, code cache, `CpuState` and code copy, exactly
//! as the parallel runtime will give each guest thread its own runner. Every program is a
//! counted loop around one atomic idiom (LSE, CAS, LL/SC single and pair, CASP, a SWP spinlock
//! released by STLR), so the final memory value is exact only if every update was atomic.
//! T0 threads run the same programs through `rox_interp::step` on a memory whose
//! compare-and-exchange is the host atomic, and the mixed test runs T0 and T1 threads against
//! the same word.

mod common;

use std::sync::{Arc, Barrier};

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_interp::{Trap, step};
use rox_mem::{GuestAddr, MemError, Memory};
use rox_state::CpuState;
use rox_t1::{T1, T1Config};

/// `ldaddal x1, x2, [x0]` loop.
const LDADD: &[u32] = &[0xf8e10002, 0xf1000463, 0x54ffffc1, 0xd4400000];
/// `ldr; add; casal` retry loop (x0 += 1).
const CAS: &[u32] = &[
    0xf9400002, 0x91000444, 0xaa0203e5, 0xc8e5fc04, 0xeb0200bf, 0x54ffff61, 0xf1000463, 0x54ffff21,
    0xd4400000,
];
/// `ldaxr; add; stlxr; cbnz` loop.
const LLSC: &[u32] = &[
    0xc85ffc02, 0x91000442, 0xc804fc02, 0x35ffffa4, 0xf1000463, 0x54ffff61, 0xd4400000,
];
/// `ldaxp x2, x5; add #1 / #2; stlxp` loop.
const LLSC_PAIR: &[u32] = &[
    0xc87f9402, 0x91000442, 0x910008a5, 0xc8249402, 0x35ffff84, 0xf1000463, 0x54ffff41, 0xd4400000,
];
/// `ldp; add #1 / #2; caspal` retry loop.
const CASP: &[u32] = &[
    0xa9401c06, 0xaa0603ea, 0xaa0703eb, 0x910004c8, 0x910008e9, 0x4866fc08, 0xeb0a00df, 0xfa4b00e0,
    0x54ffff01, 0xf1000463, 0x54fffec1, 0xd4400000,
];
/// SWPA spinlock around a plain increment of `[x0, #8]`, released with `stlr wzr`.
const SPINLOCK: &[u32] = &[
    0xb8a18002, 0x35ffffe2, 0xf9400405, 0x910004a5, 0xf9000405, 0x889ffc1f, 0xf1000463, 0x54ffff21,
    0xd4400000,
];
/// `ldaddh w1, w2, [x0]` loop.
const LDADDH: &[u32] = &[0x78210002, 0xf1000463, 0x54ffffc1, 0xd4400000];
/// `stadd w1, [x0]` loop.
const STADD: &[u32] = &[0xb821001f, 0xf1000463, 0x54ffffc1, 0xd4400000];
/// `ldxp w2, w5; add #1 / #3; stxp; dmb ish` loop.
const LLSC_PAIR32: &[u32] = &[
    0x887f1402, 0x11000442, 0x11000ca5, 0x88241402, 0x35ffff84, 0xd5033bbf, 0xf1000463, 0x54ffff21,
    0xd4400000,
];
/// 32-bit `casp` retry loop (low += 1, high += 5).
const CASP32: &[u32] = &[
    0xb9400006, 0xb9400407, 0x2a0603ea, 0x2a0703eb, 0x110004c8, 0x110014e9, 0x08267c08, 0x6b0a00df,
    0x7a4b00e0, 0x54fffee1, 0xf1000463, 0x54fffea1, 0xd4400000,
];

/// The shared data: 16-byte aligned, on its own cache line.
#[repr(C, align(64))]
struct Shared([u64; 8]);

/// Identity-mapped guest memory for T0 threads: every guest address is the host address.
/// Code lives in the thread's own [`GuestMem`], data in the shared block; both outlive the run.
struct RawMem;

impl Memory for RawMem {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        // SAFETY: the test only hands T0 addresses inside live code or shared-data buffers.
        unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, buf.as_mut_ptr(), buf.len()) };
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        // SAFETY: as above.
        unsafe { core::ptr::copy_nonoverlapping(buf.as_ptr(), addr as *mut u8, buf.len()) };
        Ok(())
    }

    fn compare_exchange(
        &mut self,
        addr: GuestAddr,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<u64, MemError> {
        // SAFETY: an aligned location inside the shared block (T0 checked the alignment).
        Ok(unsafe { rox_mem::atomic::compare_exchange(addr as *mut u8, size, expected, new) })
    }

    fn compare_exchange_u128(
        &mut self,
        addr: GuestAddr,
        expected: u128,
        new: u128,
    ) -> Result<u128, MemError> {
        // SAFETY: as above, 16-byte aligned.
        Ok(unsafe { rox_mem::atomic::compare_exchange_u128(addr as *mut u8, expected, new) })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tier {
    T0,
    T1,
}

fn initial_state(code: &GuestMem, data: u64, thread: usize, iterations: u64) -> CpuState {
    let mut state = CpuState::new();
    state.pc = code.addr(CODE_OFF);
    state.sp = code.addr(0x1_0000);
    state.x[0] = data;
    state.x[1] = 1;
    state.x[3] = iterations;
    // The LDEOR-style programs use a per-thread bit; the others ignore x6.
    state.x[6] = 1 << thread;
    state
}

fn run_t1(words: &[u32], data: u64, thread: usize, iterations: u64, start: &Barrier) {
    let mut code = GuestMem::new();
    code.install_words(CODE_OFF, words);
    let mut state = initial_state(&code, data, thread, iterations);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config::default());
    // Translate every block before the start line so the threads overlap in the loop.
    let mut blocks = Vec::new();
    for offset in 0..words.len() {
        let pc = code.addr(CODE_OFF + 4 * offset);
        if let Ok(block) = jit.compile(&mut cache, &state, &code, pc, Persona::baseline()) {
            blocks.push(block);
        }
    }
    start.wait();
    loop {
        let block = jit
            .compile(&mut cache, &state, &code, state.pc, Persona::baseline())
            .unwrap_or_else(|e| panic!("T1 refused {:#x}: {e}", state.pc));
        let exit = jit.run_block(&block, &mut state).expect("block runs");
        if !exit.is_continue() {
            break;
        }
    }
    assert_eq!(state.x[3], 0, "thread {thread} finished its iterations");
    drop(blocks);
}

fn run_t0(words: &[u32], data: u64, thread: usize, iterations: u64, start: &Barrier) {
    let mut code = GuestMem::new();
    code.install_words(CODE_OFF, words);
    let mut state = initial_state(&code, data, thread, iterations);
    let mut mem = RawMem;
    start.wait();
    loop {
        match step(&mut state, &mut mem) {
            Ok(()) => {}
            Err(Trap::Halt) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
    }
    assert_eq!(state.x[3], 0, "thread {thread} finished its iterations");
}

/// Run `words` on one host thread per entry of `tiers`, each for its iteration count, against
/// one shared block, and return the final block.
fn hammer(words: &'static [u32], tiers: &[(Tier, u64)]) -> [u64; 8] {
    let shared = Arc::new(Shared([0; 8]));
    let data = shared.0.as_ptr() as u64;
    let start = Arc::new(Barrier::new(tiers.len()));
    let handles: Vec<_> = tiers
        .iter()
        .enumerate()
        .map(|(thread, &(tier, iterations))| {
            let start = Arc::clone(&start);
            std::thread::Builder::new()
                .stack_size(8 << 20)
                .spawn(move || match tier {
                    Tier::T0 => run_t0(words, data, thread, iterations, &start),
                    Tier::T1 => run_t1(words, data, thread, iterations, &start),
                })
                .expect("spawn")
        })
        .collect();
    for handle in handles {
        handle.join().expect("hammer thread");
    }
    // SAFETY: every writer has been joined.
    unsafe { core::ptr::read_volatile(&shared.0) }
}

const T1_ITERS: u64 = 200_000;
const T0_ITERS: u64 = 20_000;
const THREADS: usize = 4;

fn t1_threads() -> Vec<(Tier, u64)> {
    vec![(Tier::T1, T1_ITERS); THREADS]
}

fn mixed_threads() -> Vec<(Tier, u64)> {
    vec![
        (Tier::T1, T1_ITERS),
        (Tier::T0, T0_ITERS),
        (Tier::T1, T1_ITERS),
        (Tier::T0, T0_ITERS),
    ]
}

fn total(tiers: &[(Tier, u64)]) -> u64 {
    tiers.iter().map(|&(_, n)| n).sum()
}

#[test]
fn ldadd_counts_exactly() {
    for tiers in [t1_threads(), mixed_threads()] {
        assert_eq!(hammer(LDADD, &tiers)[0], total(&tiers), "{tiers:?}");
    }
}

#[test]
fn stadd_counts_exactly() {
    for tiers in [t1_threads(), mixed_threads()] {
        assert_eq!(
            hammer(STADD, &tiers)[0] as u32 as u64,
            total(&tiers),
            "{tiers:?}"
        );
    }
}

#[test]
fn ldaddh_counts_exactly_in_sixteen_bits() {
    let tiers = vec![(Tier::T1, 10_000); THREADS];
    let out = hammer(LDADDH, &tiers);
    assert_eq!(out[0] & 0xffff, total(&tiers));
    assert_eq!(out[0] >> 16, 0, "nothing spilled past the halfword");
}

#[test]
fn cas_retry_loop_counts_exactly() {
    for tiers in [t1_threads(), mixed_threads()] {
        assert_eq!(hammer(CAS, &tiers)[0], total(&tiers), "{tiers:?}");
    }
}

#[test]
fn ldxr_stxr_loop_counts_exactly() {
    for tiers in [t1_threads(), mixed_threads()] {
        assert_eq!(hammer(LLSC, &tiers)[0], total(&tiers), "{tiers:?}");
    }
}

#[test]
fn ldxp_stxp_pairs_update_both_halves_atomically() {
    for tiers in [t1_threads(), mixed_threads()] {
        let out = hammer(LLSC_PAIR, &tiers);
        assert_eq!(out[0], total(&tiers), "{tiers:?}");
        assert_eq!(out[1], 2 * total(&tiers), "{tiers:?}");
    }
    for tiers in [t1_threads(), mixed_threads()] {
        let out = hammer(LLSC_PAIR32, &tiers);
        assert_eq!(out[0] & 0xffff_ffff, total(&tiers), "{tiers:?}");
        assert_eq!(out[0] >> 32, 3 * total(&tiers), "{tiers:?}");
    }
}

#[test]
fn casp_updates_both_halves_atomically() {
    for tiers in [t1_threads(), mixed_threads()] {
        let out = hammer(CASP, &tiers);
        assert_eq!(out[0], total(&tiers), "{tiers:?}");
        assert_eq!(out[1], 2 * total(&tiers), "{tiers:?}");
    }
    for tiers in [t1_threads(), mixed_threads()] {
        let out = hammer(CASP32, &tiers);
        assert_eq!(out[0] & 0xffff_ffff, total(&tiers), "{tiers:?}");
        assert_eq!(out[0] >> 32, 5 * total(&tiers), "{tiers:?}");
    }
}

#[test]
fn a_swp_spinlock_released_by_stlr_is_mutually_exclusive() {
    for tiers in [t1_threads(), mixed_threads()] {
        let out = hammer(SPINLOCK, &tiers);
        assert_eq!(out[0], 0, "the lock is free at the end");
        assert_eq!(out[1], total(&tiers), "{tiers:?}: no increment was lost");
    }
}
