//! Real-time idle pacing for interactive front ends (`rox system`).
//!
//! The architectural counter normally advances with retired instructions, which keeps runs
//! deterministic but makes an idle guest spin: Linux's idle loop executes `WFI` over and over
//! and guest time races ahead of (or lags behind) the wall clock. With pacing enabled
//! ([`Machine::set_realtime_idle`](super::Machine::set_realtime_idle)) a `WFI` that finds
//! every online vCPU idle, no interrupt pending and the devices quiet does not spin. It moves
//! the counter forward to the wall clock, or to the next timer deadline when the wall clock
//! already passed it, and otherwise ends the run early and reports how long the front end may
//! sleep ([`Machine::idle_until`](super::Machine::idle_until)) before the earliest deadline.
//! Busy guests are unaffected: time only jumps while the machine is idle, so guest time tracks
//! the wall clock on average and an idle shell costs no host CPU.
//!
//! In *warp* mode ([`Machine::set_idle_warp`](super::Machine::set_idle_warp)) an idle
//! machine never sleeps for a timer: the counter jumps straight to the next deadline, so idle
//! time costs nothing (qemu's `-icount sleep=off`). Guest time then runs ahead of the wall
//! clock; a front end uses it while the guest boots (or for scripted runs) and switches to real
//! time when a person starts typing. Switching rebases the clock so the guest does not stall
//! while the wall clock catches up.
//!
//! Only the cooperative backend paces; the host-thread backend keeps its own loop.

use std::time::{Duration, Instant};

use crate::machine::MAX_VCPUS;
use crate::sysreg::DEFAULT_CNTFRQ;

/// Longest single idle sleep: bounds the latency of host events that have no wakeup path
/// into the front end (a TCP peer of the user-mode network, for example).
pub(crate) const MAX_IDLE_SLEEP: Duration = Duration::from_millis(10);

/// The pacing state.
#[derive(Debug)]
pub(crate) struct Pacer {
    /// Wall clock at the counter value `base`.
    start: Instant,
    base: u64,
    /// The machine's `executed` count at each vCPU's latest `WFI`/`WFE`.
    last_wait: [u64; MAX_VCPUS],
    /// Set by an idle `WFI` that ends the run early.
    pub(crate) idle_until: Option<Instant>,
    /// Ask the run loop to return at the next instruction boundary.
    pub(crate) stop: bool,
    /// Jump to timer deadlines instead of waiting for them.
    pub(crate) warp: bool,
}

impl Pacer {
    pub(crate) fn new(counter: u64) -> Pacer {
        Pacer {
            start: Instant::now(),
            base: counter,
            last_wait: [0; MAX_VCPUS],
            idle_until: None,
            stop: false,
            warp: false,
        }
    }

    /// Make the wall clock now correspond to `counter`.
    pub(crate) fn rebase(&mut self, counter: u64) {
        self.start = Instant::now();
        self.base = counter;
    }

    /// The counter value that corresponds to the wall clock now.
    pub(crate) fn real_ticks(&self, now: Instant) -> u64 {
        let nanos = now.saturating_duration_since(self.start).as_nanos();
        self.base
            .wrapping_add((nanos * u128::from(DEFAULT_CNTFRQ) / 1_000_000_000) as u64)
    }

    /// Wall time for `ticks` counter ticks.
    pub(crate) fn ticks_to_duration(ticks: u64) -> Duration {
        let nanos = u128::from(ticks) * 1_000_000_000 / u128::from(DEFAULT_CNTFRQ);
        Duration::from_nanos(nanos.min(u128::from(u64::MAX)) as u64)
    }

    pub(crate) fn note_wait(&mut self, index: usize, executed: u64) {
        self.last_wait[index] = executed;
    }

    /// Whether vCPU `index` waited within the last `window` retired instructions.
    pub(crate) fn waited_recently(&self, index: usize, executed: u64, window: u64) -> bool {
        executed.wrapping_sub(self.last_wait[index]) <= window
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_and_durations_round_trip() {
        assert_eq!(
            Pacer::ticks_to_duration(DEFAULT_CNTFRQ),
            Duration::from_secs(1)
        );
        let pacer = Pacer::new(1000);
        let later = pacer.start + Duration::from_millis(2);
        assert_eq!(pacer.real_ticks(later), 1000 + DEFAULT_CNTFRQ / 500);
    }
}
