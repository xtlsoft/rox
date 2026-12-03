//! The guest-visible clocks.
//!
//! Wall clocks are the host's clocks plus a per-run virtual offset. The offset starts at zero,
//! so a guest that reads a clock sees real elapsed time while it executes, and grows when the
//! scheduler fast-forwards a dead interval: if every guest is blocked until some deadline and no
//! other work can run, the runner advances the clock to that deadline instead of waiting for the
//! host. That is the same determinism the futex timeout path has always had, and it now covers
//! nanosleep, clock_nanosleep and every clock-based timer, because they all read this module
//! instead of calling the host directly.
//!
//! The offset is thread-local on purpose: one run_loaded call owns one host thread, so two tests
//! (or two emulator instances) that run concurrently cannot advance each other's clocks.
//!
//! Fast-forwarding is opt-in (`ROX_FAST_CLOCK=1`, or [`set_fast_forward`]). By default a
//! blocked guest waits in real time, exactly like the kernel and qemu-user: a guest `sleep 1`
//! takes one second, and a timed wait for an external event (a DNS reply, a child process, a
//! peer on a socket) is not cut short by a jump of the guest clock. Jumping is only sound when
//! nothing outside the emulator can produce the event a guest waits for, which a real program
//! talking to the network or to other host processes cannot promise; it also desynchronises the
//! clocks of guest processes, which are separate host processes with their own offsets.
//!
//! CPU-time clocks (CLOCK_PROCESS_CPUTIME_ID, CLOCK_THREAD_CPUTIME_ID) are forwarded to the host
//! and are never advanced by the scheduler: they measure execution, not elapsed time.

use std::cell::Cell;

use crate::host;

/// CLOCK_REALTIME: wall-clock time.
pub const CLOCK_REALTIME: i32 = 0;
/// CLOCK_MONOTONIC: time since an unspecified past instant, not affected by clock changes.
pub const CLOCK_MONOTONIC: i32 = 1;
/// CLOCK_PROCESS_CPUTIME_ID: CPU time consumed by the process.
pub const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
/// CLOCK_THREAD_CPUTIME_ID: CPU time consumed by the calling thread.
pub const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
/// CLOCK_MONOTONIC_RAW: monotonic time without NTP adjustment.
pub const CLOCK_MONOTONIC_RAW: i32 = 4;
/// CLOCK_REALTIME_COARSE: low-resolution realtime.
pub const CLOCK_REALTIME_COARSE: i32 = 5;
/// CLOCK_MONOTONIC_COARSE: low-resolution monotonic.
pub const CLOCK_MONOTONIC_COARSE: i32 = 6;
/// CLOCK_BOOTTIME: monotonic time including suspension.
pub const CLOCK_BOOTTIME: i32 = 7;
/// CLOCK_REALTIME_ALARM: realtime clock that can wake a suspended system.
pub const CLOCK_REALTIME_ALARM: i32 = 8;
/// CLOCK_BOOTTIME_ALARM: boottime clock that can wake a suspended system.
pub const CLOCK_BOOTTIME_ALARM: i32 = 9;

/// TIMER_ABSTIME: clock_nanosleep and timer_settime take an absolute time.
pub const TIMER_ABSTIME: i32 = 1;

/// The last clock id the kernel's generic clock interface knows.
const CLOCK_MAX: i32 = CLOCK_BOOTTIME_ALARM;

thread_local! {
    /// Nanoseconds added to every wall clock by scheduler fast-forwards.
    static OFFSET_NS: Cell<u128> = const { Cell::new(0) };
}

thread_local! {
    /// Per-thread override of the fast-forward policy, used by tests and embedders.
    static FAST_FORWARD: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the scheduler may fast-forward the guest clock over a dead interval.
///
/// Off by default: blocked guests wait in real time. `ROX_FAST_CLOCK=1` (or a
/// [`set_fast_forward`] override on this host thread) restores the deterministic jump, which is
/// faster for test suites whose guests sleep but unsound for programs that wait on the outside
/// world.
pub fn fast_forward() -> bool {
    if let Some(value) = FAST_FORWARD.with(Cell::get) {
        return value;
    }
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var_os("ROX_FAST_CLOCK").is_some_and(|value| !value.is_empty() && value != "0")
    })
}

/// Override the fast-forward policy for runs on this host thread (`None` restores the
/// environment default).
pub fn set_fast_forward(value: Option<bool>) {
    FAST_FORWARD.with(|cell| cell.set(value));
}

/// Let guest time reach `target`, waiting at most `slice` nanoseconds of host time.
///
/// With fast-forwarding enabled the clock jumps straight to `target`. Otherwise the host thread
/// sleeps for `min(target - now, slice)`; the caller loops, re-checking whatever else could end
/// the wait (signals, children, descriptors) between slices.
pub fn wait_toward(target: u128, slice: u128) {
    if fast_forward() {
        advance_to(target);
        return;
    }
    let now = monotonic_ns();
    if target <= now {
        return;
    }
    let ns = (target - now).min(slice);
    std::thread::sleep(std::time::Duration::from_nanos(
        u64::try_from(ns).unwrap_or(u64::MAX),
    ));
}

/// Let guest time reach `target`, sleeping in real time unless fast-forwarding is enabled.
pub fn wait_until(target: u128) {
    while monotonic_ns() < target {
        wait_toward(target, u128::MAX);
    }
}

/// Whether clockid is one of the clocks this module models.
pub const fn is_guest_clock(clockid: i32) -> bool {
    clockid >= CLOCK_REALTIME && clockid <= CLOCK_MAX
}

/// Whether clockid is a CPU-time clock (host-backed, never fast-forwarded).
pub const fn is_cpu_clock(clockid: i32) -> bool {
    clockid == CLOCK_PROCESS_CPUTIME_ID || clockid == CLOCK_THREAD_CPUTIME_ID
}

/// Whether clockid is a dynamic CPU-time clock of a process or a thread: what
/// `clock_getcpuclockid` and `pthread_getcpuclockid` hand out, `(~id << 3) | kind` with bit 2
/// set for a thread. Guest pids are host pids, and so are guest tids when every guest thread
/// has its own host thread, so the host answers for them; for a thread id the host does not
/// know (the cooperative scheduler's) it reports the error the guest then sees. A clock that
/// names a descriptor (kind 3) is not one of these.
pub const fn is_dynamic_cpu_clock(clockid: i32) -> bool {
    clockid < 0 && clockid & 3 != 3
}

/// Whether clockid measures elapsed wall time (and therefore follows the virtual offset).
pub const fn is_wall_clock(clockid: i32) -> bool {
    is_guest_clock(clockid) && !is_cpu_clock(clockid)
}

/// Read the host clock behind a guest clock id, without the virtual offset.
fn host_ns(clockid: i32) -> Result<u128, i32> {
    let host_clock = match clockid {
        CLOCK_REALTIME | CLOCK_REALTIME_COARSE | CLOCK_REALTIME_ALARM => host::CLOCK_REALTIME,
        CLOCK_MONOTONIC | CLOCK_MONOTONIC_RAW | CLOCK_MONOTONIC_COARSE => host::CLOCK_MONOTONIC,
        // The host exposes CLOCK_BOOTTIME as clock id 7 on Linux; reading it never sleeps.
        CLOCK_BOOTTIME | CLOCK_BOOTTIME_ALARM => 7,
        CLOCK_PROCESS_CPUTIME_ID | CLOCK_THREAD_CPUTIME_ID => clockid,
        _ if is_dynamic_cpu_clock(clockid) => clockid,
        _ => return Err(host::EINVAL),
    };
    let ts = host::clock_gettime_host(host_clock)?;
    if ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return Ok(0);
    }
    Ok((ts.tv_sec as u128) * 1_000_000_000 + ts.tv_nsec as u128)
}

/// The virtual offset the scheduler has accumulated, in nanoseconds.
pub fn offset_ns() -> u128 {
    OFFSET_NS.with(Cell::get)
}

/// The current time of clockid in nanoseconds, including any fast-forward.
pub fn now_ns(clockid: i32) -> Result<u128, i32> {
    let base = host_ns(clockid)?;
    if is_wall_clock(clockid) {
        Ok(base.saturating_add(offset_ns()))
    } else {
        Ok(base)
    }
}

/// The current CLOCK_MONOTONIC time, which is the scheduler's timeline.
///
/// Falls back to zero if the host clock is unavailable, matching the old helper.
pub fn monotonic_ns() -> u128 {
    now_ns(CLOCK_MONOTONIC).unwrap_or(0)
}

/// The current CLOCK_REALTIME time in signed nanoseconds, for deadline conversion.
pub fn realtime_ns() -> i128 {
    match now_ns(CLOCK_REALTIME) {
        Ok(ns) => i128::try_from(ns).unwrap_or(i128::MAX),
        Err(_) => 0,
    }
}

/// The resolution of clockid in nanoseconds.
///
/// Every clock this module models has a one-nanosecond resolution on arm64; the host's coarse
/// clocks report the same value through clock_getres, which is what glibc and qemu expose.
pub fn resolution_ns(clockid: i32) -> Result<u128, i32> {
    if is_guest_clock(clockid) {
        Ok(1)
    } else if is_dynamic_cpu_clock(clockid) {
        // Only a clock the host can read exists.
        host_ns(clockid).map(|_| 1)
    } else {
        Err(host::EINVAL)
    }
}

/// Advance every wall clock to at least target nanoseconds on the scheduler timeline.
///
/// A target that is already in the past leaves the clock alone, so a late scheduler pass can
/// never move guest time backwards.
pub fn advance_to(target: u128) {
    let now = monotonic_ns();
    if target > now {
        let delta = target - now;
        OFFSET_NS.with(|offset| offset.set(offset.get().saturating_add(delta)));
    }
}

/// Forget every fast-forward, returning the wall clocks to the host's current time.
///
/// Called once when a run starts, so a reused host thread cannot leak a previous run's offset
/// into a new guest.
pub fn reset() {
    OFFSET_NS.with(|offset| offset.set(0));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_cpu_clocks_read_the_host_process_and_refuse_descriptors() {
        // clock_getcpuclockid(getpid()): (~pid << 3) | CPUCLOCK_SCHED.
        let own = (!(std::process::id() as i32) << 3) | 2;
        assert!(is_dynamic_cpu_clock(own));
        assert!(now_ns(own).is_ok());
        assert_eq!(resolution_ns(own), Ok(1));
        // A descriptor clock (kind 3) and a positive unknown id stay invalid.
        assert!(!is_dynamic_cpu_clock((!5 << 3) | 3));
        assert_eq!(now_ns((!5 << 3) | 3), Err(host::EINVAL));
        assert_eq!(now_ns(1234), Err(host::EINVAL));
    }

    #[test]
    fn an_advanced_clock_never_goes_backwards() {
        let before = monotonic_ns();
        let target = before + 5_000_000_000;
        advance_to(target);
        let after = monotonic_ns();
        assert!(after >= target);
        assert!(realtime_ns() > 0);
        // A target that has already elapsed must not move the clock backwards.
        advance_to(0);
        assert!(monotonic_ns() >= after);
        reset();
    }

    #[test]
    fn cpu_clocks_are_not_advanced() {
        let before = now_ns(CLOCK_PROCESS_CPUTIME_ID).unwrap();
        advance_to(monotonic_ns() + 1_000_000_000);
        let after = now_ns(CLOCK_PROCESS_CPUTIME_ID).unwrap();
        // CPU time may grow by the test's own execution, but not by the virtual second.
        assert!(after < before + 1_000_000_000);
        reset();
    }

    #[test]
    fn every_guest_clock_has_a_resolution_and_an_unknown_one_is_einval() {
        for clockid in CLOCK_REALTIME..=CLOCK_BOOTTIME_ALARM {
            assert!(resolution_ns(clockid).is_ok());
            assert!(now_ns(clockid).is_ok());
        }
        assert_eq!(resolution_ns(42), Err(host::EINVAL));
        assert_eq!(now_ns(-1), Err(host::EINVAL));
    }
}
