//! `ROX_THREADS_SHUFFLE=1`: a debug knob that widens race windows in the thread runtime
//! (docs/design/PARALLEL-THREADS.md §9 item 5 and §24).
//!
//! With the knob on, [point], [warm] and [hot] yield the CPU or sleep for up to 200 µs at random, at
//! the places where the runtime's threads meet: dispatcher safe points, shared locks, thread
//! start and exit, the window before a blocking call, and the stop-the-world paths. Off (the
//! default), each is one relaxed load of a static byte.
//!
//! `ROX_THREADS_SHUFFLE_SEED=<n>` seeds the generator (default 1). Every host thread draws
//! from its own stream, seeded by the seed and the order in which threads first reach a
//! point, so a seed reproduces the decisions of each thread but not the host's scheduling.
//! `ROX_THREADS_SHUFFLE=<n>` with n > 1 makes the dispatcher points n times denser.
//!
//! Neither function may be called from a signal handler.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);
static SEED: AtomicU64 = AtomicU64::new(1);
static ORDINAL: AtomicU64 = AtomicU64::new(0);
/// One dispatcher point in this many acts (the others return at once).
static HOT_PERIOD: AtomicU32 = AtomicU32::new(HOT_PERIOD_DEFAULT);

const HOT_PERIOD_DEFAULT: u32 = 256;
const MAX_SLEEP_US: u64 = 200;

thread_local! {
    static STREAM: Cell<u64> = const { Cell::new(0) };
}

/// Read the knob from the environment. Called once, early in `main`, before any guest thread
/// exists; a forked child inherits the setting and its thread's stream.
pub fn init_from_env() {
    let Some(value) = std::env::var_os("ROX_THREADS_SHUFFLE") else {
        return;
    };
    let density = match value.to_str().map(str::trim) {
        Some("" | "0" | "off" | "false" | "no") | None => return,
        Some(text) => text.parse::<u32>().unwrap_or(1).max(1),
    };
    let seed = std::env::var("ROX_THREADS_SHUFFLE_SEED")
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok())
        .unwrap_or(1);
    enable(seed, density);
}

/// Turn the knob on (tests, and [init_from_env]).
pub fn enable(seed: u64, density: u32) {
    SEED.store(seed, Ordering::Relaxed);
    HOT_PERIOD.store(
        (HOT_PERIOD_DEFAULT / density.max(1)).max(1),
        Ordering::Relaxed,
    );
    ENABLED.store(true, Ordering::Relaxed);
}

/// Whether the knob is on.
#[inline(always)]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// A rare point: lock hand-over, thread start and exit, the window before a blocking call, a
/// stop-the-world step. Acts once in 4.
#[inline(always)]
pub fn point() {
    if enabled() {
        act(4);
    }
}

/// A point of middling frequency (after a syscall, which released the process lock). Acts
/// once in 16.
#[inline(always)]
pub fn warm() {
    if enabled() {
        act(16);
    }
}

/// A frequent point (the dispatcher loop). Acts once in 256 by default.
#[inline(always)]
pub fn hot() {
    if enabled() {
        act(HOT_PERIOD.load(Ordering::Relaxed));
    }
}

fn next() -> u64 {
    STREAM.with(|stream| {
        let mut x = stream.get();
        if x == 0 {
            // splitmix64 of (seed, pid, arrival order): a non-zero start for xorshift.
            let ordinal = ORDINAL.fetch_add(1, Ordering::Relaxed);
            let mut z = SEED
                .load(Ordering::Relaxed)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(ordinal.wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .wrapping_add(u64::from(std::process::id()) << 32);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x = (z ^ (z >> 31)) | 1;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        stream.set(x);
        x
    })
}

#[cold]
#[inline(never)]
fn act(period: u32) {
    let draw = next();
    if !(draw >> 8).is_multiple_of(u64::from(period.max(1))) {
        return;
    }
    // errno belongs to the code around the point (a host call's result may be read after it).
    // SAFETY: the thread's own errno slot.
    let errno = unsafe { *libc_errno() };
    if draw & 1 == 0 {
        // SAFETY: no arguments.
        unsafe { sched_yield() };
    } else {
        let micros = (draw >> 40) % (MAX_SLEEP_US + 1);
        let request = Timespec {
            tv_sec: 0,
            tv_nsec: (micros * 1000) as i64,
        };
        // A kick or a guest signal ends the sleep early: the code after the point re-reads
        // whatever the signal announced, as it would without the sleep.
        // SAFETY: a valid request and no remainder.
        unsafe { nanosleep(&raw const request, std::ptr::null_mut()) };
    }
    // SAFETY: as above.
    unsafe { *libc_errno() = errno };
}

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

unsafe extern "C" {
    fn sched_yield() -> i32;
    fn nanosleep(request: *const Timespec, remain: *mut Timespec) -> i32;
    #[link_name = "__errno_location"]
    fn libc_errno() -> *mut i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_by_default_and_streams_follow_the_seed() {
        // Not enabled in this process unless a test turns it on: the points return at once.
        let start = std::time::Instant::now();
        if !enabled() {
            for _ in 0..1_000_000 {
                hot();
                point();
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(1));
        }
        // Two threads that arrive in the same order under the same seed draw the same numbers.
        let draw = |seed: u64, ordinal: u64| {
            SEED.store(seed, Ordering::Relaxed);
            ORDINAL.store(ordinal, Ordering::Relaxed);
            std::thread::spawn(|| (0..8).map(|_| next()).collect::<Vec<_>>())
                .join()
                .unwrap()
        };
        let (a, b, c) = (draw(7, 3), draw(7, 3), draw(8, 3));
        assert_eq!(a, b);
        assert_ne!(a, c);
        SEED.store(1, Ordering::Relaxed);
    }
}
