//! The safepoint stop flag.
//!
//! docs/design/01 section 6: asynchronous signals and interrupts are delivered only at
//! safepoints. A signal handler, the timer thread or a kick from another guest thread only
//! sets this flag; the guest thread polls it between instructions (or, later, at patched
//! back-edges) and parks. No guest state is touched by the setter, so setting it is safe
//! from a signal handler.
//!
//! The flag is shared through an Arc, which is the only piece of runtime state that is
//! genuinely shared between a guest thread and its kicker.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};

/// The stop flag owned by a dispatcher or execution context.
#[derive(Clone, Debug, Default)]
pub struct Safepoint {
    flag: Arc<AtomicBool>,
}

impl Safepoint {
    /// A cleared safepoint flag.
    pub fn new() -> Self {
        Safepoint {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Ask the executing thread to stop at its next poll.
    ///
    /// Safe to call from any thread or signal handler; never blocks and never allocates.
    #[inline]
    pub fn request(&self) {
        self.flag.store(true, Ordering::Release);
    }

    /// True when a stop has been requested and not yet handled.
    #[inline]
    pub fn is_requested(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// Clear the flag. The thread that handles the request owns the clear so that two
    /// kickers cannot swallow each other's request.
    #[inline]
    pub fn clear(&self) {
        self.flag.store(false, Ordering::Release);
    }

    /// A handle that can only request, for signal handlers and other threads.
    #[inline]
    pub fn handle(&self) -> SafepointHandle {
        SafepointHandle {
            flag: Arc::clone(&self.flag),
        }
    }
}

/// The requester side of a [Safepoint].
#[derive(Clone, Debug)]
pub struct SafepointHandle {
    flag: Arc<AtomicBool>,
}

impl SafepointHandle {
    /// Ask the owner to stop at its next poll.
    #[inline]
    pub fn request(&self) {
        self.flag.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_is_visible_through_the_handle() {
        let safepoint = Safepoint::new();
        let handle = safepoint.handle();
        assert!(!safepoint.is_requested());
        handle.request();
        assert!(safepoint.is_requested());
        safepoint.clear();
        assert!(!safepoint.is_requested());
    }

    #[test]
    fn a_handle_outlives_its_owner_handle() {
        let safepoint = Safepoint::new();
        let handle = safepoint.handle();
        drop(safepoint);
        // The flag stays alive through the handle; this must not use freed memory.
        handle.request();
    }
}
