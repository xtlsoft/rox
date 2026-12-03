//! Strict exclusives (`ROX_STRICT_EXCLUSIVE=1`, docs/design/PARALLEL-THREADS.md section 25).
//!
//! By default a store-exclusive is a compare-and-exchange against the value its
//! load-exclusive read, which cannot see that the word went A, B, A in between (the ABA
//! difference from a hardware reservation). In strict mode every exclusive and every LSE
//! atomic runs here in T0 (the translators hand them over), and a table of write generations,
//! indexed by a hash of the 16-byte reservation granule, stands in for the monitor:
//!
//! * a load-exclusive samples its granule's generation into `CpuState::exclusive_gen`;
//! * a store-exclusive locks the granule's entry, fails when the generation has moved, and
//!   otherwise does its compare-and-exchange and, when that stored, moves the generation;
//! * every LSE atomic (CAS, SWP, LDADD, ...) does its access under the entry's lock and moves
//!   the generation.
//!
//! So a store-exclusive fails whenever any atomic or exclusive store (from any thread, with
//! any value) reached its granule since the load-exclusive. Two granules that share an entry
//! only cause a spurious failure, which an LL/SC loop retries. A plain store (`STR`) from
//! another thread is not seen by the table (translated plain stores are raw host stores); it
//! is still caught by the compare-and-exchange unless it restored the old value.
//!
//! The lock is the low bit of the entry. It is held for one guest instruction and never
//! across a fault return, a syscall or a safe point.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

const ENTRIES: usize = 4096;
static GENERATIONS: [AtomicU32; ENTRIES] = [const { AtomicU32::new(0) }; ENTRIES];

/// Turn strict exclusives on or off for the whole process. The translators must be
/// configured to hand exclusives and atomics to T0 at the same time
/// (`T1Config::strict_exclusive`).
pub fn set_strict_exclusive(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether strict exclusives are on.
pub fn strict_exclusive() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

fn entry(addr: u64) -> &'static AtomicU32 {
    let granule = addr >> 4;
    let hash = granule ^ (granule >> 12) ^ (granule >> 24);
    &GENERATIONS[hash as usize % ENTRIES]
}

/// The generation of `addr`'s granule for a load-exclusive (zero when strict mode is off).
/// Sampled before the load reads memory, so a store between the two already counts.
pub(crate) fn sample(addr: u64) -> u32 {
    if !strict_exclusive() {
        return 0;
    }
    let cell = entry(addr);
    loop {
        let generation = cell.load(Ordering::Acquire);
        if generation & 1 == 0 {
            return generation;
        }
        core::hint::spin_loop();
    }
}

/// The lock on one granule's entry; dropping it publishes the new generation.
pub(crate) struct Guard {
    cell: &'static AtomicU32,
    generation: u32,
    /// Whether the holder stored to the granule.
    pub(crate) wrote: bool,
}

impl Guard {
    /// The generation the granule had when the lock was taken.
    pub(crate) fn generation(&self) -> u32 {
        self.generation
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let next = if self.wrote {
            self.generation.wrapping_add(2)
        } else {
            self.generation
        };
        self.cell.store(next, Ordering::Release);
    }
}

/// Lock `addr`'s granule (None when strict mode is off). `wrote` starts as given.
pub(crate) fn lock(addr: u64, wrote: bool) -> Option<Guard> {
    if !strict_exclusive() {
        return None;
    }
    let cell = entry(addr);
    loop {
        let generation = cell.load(Ordering::Relaxed);
        if generation & 1 == 0
            && cell
                .compare_exchange_weak(
                    generation,
                    generation | 1,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            return Some(Guard {
                cell,
                generation,
                wrote,
            });
        }
        core::hint::spin_loop();
    }
}
