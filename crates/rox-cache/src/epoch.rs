//! The reclamation clock that decides when invalidated code may be reused.
//!
//! docs/design/01 section 3: freed code is not reused until every thread has passed a
//! safepoint since the invalidation. A thread publishes a safepoint by calling
//! [EpochClock::safepoint]; the invalidator records the epoch at which it retired a range,
//! and [EpochClock::is_reclaimable] is true once every registered participant has
//! published an epoch at or after that one.
//!
//! The clock is lock-free: participants are claimed with compare-and-swap and observation
//! is a monotonic atomic max, so a safepoint can never move a thread backwards.

use alloc::boxed::Box;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// A reclamation epoch. Epochs are created by [EpochClock::advance] and never reused.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct Epoch(pub u64);

/// A registered thread's slot in the clock.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Participant {
    index: usize,
}

impl Participant {
    /// The slot index, useful for diagnostics.
    #[inline]
    pub const fn index(self) -> usize {
        self.index
    }
}

/// Tracks how far each participating thread has observed the invalidation stream.
#[derive(Debug)]
pub struct EpochClock {
    current: AtomicU64,
    registered: AtomicUsize,
    observed: Box<[AtomicU64]>,
}

impl EpochClock {
    /// Create a clock with room for at most max_participants threads.
    ///
    /// # Panics
    ///
    /// Panics when max_participants is zero: a clock nobody can register with is useless
    /// and almost certainly a bug.
    pub fn new(max_participants: usize) -> Self {
        assert!(
            max_participants > 0,
            "epoch clock needs at least one participant slot"
        );
        let mut observed = alloc::vec::Vec::with_capacity(max_participants);
        for _ in 0..max_participants {
            observed.push(AtomicU64::new(0));
        }
        EpochClock {
            current: AtomicU64::new(0),
            registered: AtomicUsize::new(0),
            observed: observed.into_boxed_slice(),
        }
    }

    /// Claim a participant slot, or None when the clock is full.
    pub fn register(&self) -> Option<Participant> {
        loop {
            let index = self.registered.load(Ordering::Relaxed);
            if index >= self.observed.len() {
                return None;
            }
            if self
                .registered
                .compare_exchange(index, index + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                self.observed[index].store(self.current.load(Ordering::Acquire), Ordering::Release);
                return Some(Participant { index });
            }
        }
    }

    /// The latest epoch handed out by [EpochClock::advance].
    #[inline]
    pub fn current(&self) -> Epoch {
        Epoch(self.current.load(Ordering::Acquire))
    }

    /// Start a new epoch and return it.
    ///
    /// Every invalidation batch gets its own epoch, so a grace period that starts after
    /// the batch can never be confused with one that started before it.
    pub fn advance(&self) -> Epoch {
        Epoch(self.current.fetch_add(1, Ordering::AcqRel) + 1)
    }

    /// Publish that this participant has reached a safepoint at the current epoch.
    ///
    /// Returns the epoch that was published (the clock's current epoch).
    pub fn safepoint(&self, participant: Participant) -> Epoch {
        let current = self.current();
        self.observed[participant.index].fetch_max(current.0, Ordering::AcqRel);
        current
    }

    /// The epoch this participant last published.
    pub fn observed(&self, participant: Participant) -> Epoch {
        Epoch(self.observed[participant.index].load(Ordering::Acquire))
    }

    /// Number of registered participants.
    #[inline]
    pub fn participants(&self) -> usize {
        self.registered.load(Ordering::Acquire)
    }

    /// True when every registered participant has observed epoch or a later one.
    ///
    /// A clock with no registered participants is vacuously reclaimable: if no thread is
    /// registered, no thread can be executing generated code.
    pub fn is_reclaimable(&self, epoch: Epoch) -> bool {
        let count = self.participants();
        for index in 0..count {
            if self.observed[index].load(Ordering::Acquire) < epoch.0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_clock_is_reclaimable() {
        let clock = EpochClock::new(2);
        let epoch = clock.advance();
        assert_eq!(epoch, Epoch(1));
        assert!(clock.is_reclaimable(epoch));
    }

    #[test]
    fn safepoint_advances_the_grace_period() {
        let clock = EpochClock::new(4);
        let participant = clock.register().expect("slot");
        let retirement = clock.advance();
        assert!(
            !clock.is_reclaimable(retirement),
            "a fresh epoch must not be reclaimable before the thread reaches a safepoint"
        );
        let published = clock.safepoint(participant);
        assert_eq!(published, retirement);
        assert!(clock.is_reclaimable(retirement));

        // A later epoch is still blocked until the thread passes another safepoint.
        let later = clock.advance();
        assert!(!clock.is_reclaimable(later));
        clock.safepoint(participant);
        assert!(clock.is_reclaimable(later));
    }

    #[test]
    fn every_participant_must_observe() {
        let clock = EpochClock::new(2);
        let one = clock.register().unwrap();
        let two = clock.register().unwrap();
        let retirement = clock.advance();
        clock.safepoint(one);
        assert!(!clock.is_reclaimable(retirement));
        clock.safepoint(two);
        assert!(clock.is_reclaimable(retirement));
        assert!(clock.register().is_none(), "clock must report a full table");
    }

    #[test]
    fn safepoint_is_monotonic() {
        let clock = EpochClock::new(1);
        let participant = clock.register().unwrap();
        let first = clock.advance();
        clock.safepoint(participant);
        assert_eq!(clock.observed(participant), first);
        let second = clock.advance();
        clock.safepoint(participant);
        assert_eq!(clock.observed(participant), second);
        // Both grace periods are satisfied: observation never moves backwards.
        assert!(clock.is_reclaimable(first));
        assert!(clock.is_reclaimable(second));
    }
}
