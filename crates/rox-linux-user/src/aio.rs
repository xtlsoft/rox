//! Legacy POSIX AIO: `io_setup`, `io_destroy`, `io_submit`, `io_getevents` and `io_cancel`.
//!
//! The context is an emulated instance: [`AioContext`] holds the ring size the kernel would have
//! published, an identifier the guest passes back to the other four calls, and the completion
//! events a reaping `io_getevents` drains in submission order. The guest never maps the kernel's
//! aio ring, so the identifier is this layer's own handle rather than the address of a mapped
//! ring; libaio and glibc treat it as opaque and only ever hand it back unchanged.
//!
//! # Completion model
//!
//! Guest memory is sparse and not host-addressable, so there is no kernel worker that could
//! write into the guest buffer behind the syscall layer's back. A submission is therefore
//! *validated and executed* inside `io_submit`: a pread, pwrite, fsync or fdatasync runs on the
//! host descriptor, the buffer is copied through the guest address space, and the completion is
//! queued in the context before the call returns. That keeps the observable contract of the
//! synchronous drivers glibc and libaio actually use, and it keeps the emulator single-threaded:
//! no guest can observe a request that is "in flight".
//!
//! Consequences, all deliberate:
//!
//! * `io_cancel` can never find an outstanding request, so after validating its arguments it
//!   reports `EINVAL` exactly as the kernel does for a request that already completed. A caller
//!   that races a cancel against a submission still sees the kernel's error for a request the
//!   ring no longer owns.
//! * `io_getevents` normally has the events it was asked for and returns without waiting. When
//!   it must wait (a positive `min_nr` and an empty queue), it yields cooperatively so another
//!   guest thread can submit, and it honours the caller's timeout on the guest clock; a timeout
//!   that expires returns the events that are queued by then (possibly none), and a signal
//!   interrupts the wait with `EINTR`. A request that no guest can produce is not fabricated, so
//!   an infinite wait with nothing left to run returns zero events instead of deadlocking the
//!   emulator, mirroring the documented signalfd compromise.
//!
//! # What is implemented
//!
//! * `io_setup` with the kernel's argument rules: `*ctxp` must be zero, `nr_events` must be
//!   positive and at most [`MAX_EVENTS`], and the process-wide budget of [`MAX_EVENTS`] ring
//!   slots is shared by every live context (`EAGAIN` when it is exhausted).
//! * `io_submit` for `IOCB_CMD_PREAD`, `IOCB_CMD_PWRITE`, `IOCB_CMD_FSYNC` and
//!   `IOCB_CMD_FDSYNC` on host-backed, seekable descriptors, with the kernel's per-iocb argument
//!   validation (`EINVAL` for an unknown opcode, a bad offset, a negative request priority or a
//!   non-eventfd `aio_resfd`; `EBADF` for a missing descriptor or the wrong access mode) and its
//!   partial-submission return value: the number of requests accepted before the first failure,
//!   or the failure itself when it was the first request.
//! * `IOCB_FLAG_RESFD` eventfd notification: every completion writes one to the eventfd named by
//!   `aio_resfd`, so a program can poll one descriptor instead of the ring itself.
//! * `io_getevents` with the kernel's validation (`EINVAL` for a bad context, a negative count,
//!   `min_nr > nr` or a malformed timeout; `EFAULT` for an unreadable event or iocb array),
//!   draining up to `nr` events and honouring `min_nr` cooperatively.
//! * `io_destroy` releases the context and its budget; `io_cancel` validates and reports
//!   `EINVAL`, because no request is ever outstanding.
//!
//! # Deliberate limits
//!
//! * `IOCB_CMD_POLL`, `IOCB_CMD_PREADV`/`PWRITEV` and `IOCB_CMD_NOOP` are refused with
//!   `EINVAL` (the reference kernel refuses NOOP too). Readv and writev would need the
//!   emulator's own gather/scatter path and are not part of this surface yet.
//! * A transfer is capped at one mebibyte, the syscall layer's transfer bound, so a larger
//!   request completes as a short transfer. A descriptor that is not seekable (a pipe or a
//!   socket) is refused with `EINVAL`: legacy AIO on those objects waits for data inside the
//!   kernel and cannot be modelled synchronously.
//! * An emulated descriptor (procfs file, signalfd, epoll, pidfd, io_uring) is not a host file,
//!   so `io_submit` refuses it with `EINVAL` rather than pretending to submit it.
//! * A queued event is dropped by `io_destroy` and never inherited by `fork` or kept across
//!   `execve`, matching the kernel's per-mm lifetime for the context. The completion queue is
//!   bounded by [`MAX_EVENTS`] events per context; a submit that would overflow it fails with
//!   `EAGAIN`, the kernel's error when its ring has no room.

use std::collections::VecDeque;

use crate::host;

/// `IOCB_CMD_PREAD`.
pub const IOCB_CMD_PREAD: u16 = 0;
/// `IOCB_CMD_PWRITE`.
pub const IOCB_CMD_PWRITE: u16 = 1;
/// `IOCB_CMD_FSYNC`.
pub const IOCB_CMD_FSYNC: u16 = 2;
/// `IOCB_CMD_FDSYNC`.
pub const IOCB_CMD_FDSYNC: u16 = 3;
/// `IOCB_CMD_POLL`, unsupported.
pub const IOCB_CMD_POLL: u16 = 5;
/// `IOCB_CMD_NOOP`, unsupported (the reference kernel refuses it too).
pub const IOCB_CMD_NOOP: u16 = 6;
/// `IOCB_CMD_PREADV`, unsupported.
pub const IOCB_CMD_PREADV: u16 = 7;
/// `IOCB_CMD_PWRITEV`, unsupported.
pub const IOCB_CMD_PWRITEV: u16 = 8;

/// `IOCB_FLAG_RESFD`: `aio_resfd` names an eventfd to signal at completion.
pub const IOCB_FLAG_RESFD: u32 = 1 << 0;
/// `IOCB_FLAG_IOPRIO`: `aio_reqprio` selects a request priority.
pub const IOCB_FLAG_IOPRIO: u32 = 1 << 1;
/// Highest valid `aio_reqprio` (`IOPRIO_BE_NR - 1`).
pub const IOPRIO_MAX: i16 = 7;

/// Size of `struct iocb` in guest memory.
pub const IOCB_SIZE: u64 = 64;
/// Size of `struct io_event` in guest memory.
pub const EVENT_SIZE: u64 = 32;
/// Largest ring the kernel accepts (`/proc/sys/fs/aio-max-nr`'s default).
pub const MAX_EVENTS: u32 = 65_536;

/// One legacy-AIO request as the guest wrote it, at the UAPI offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Iocb {
    /// `aio_data`, echoed in the completion event.
    pub data: u64,
    /// `aio_key`, the kernel's request number (unused here).
    pub key: u32,
    /// `aio_rw_flags`, the `RWF_*` word (only zero is accepted).
    pub rw_flags: u32,
    /// `aio_lio_opcode`, one of the `IOCB_CMD_*` operations.
    pub opcode: u16,
    /// `aio_reqprio`, meaningful with `IOCB_FLAG_IOPRIO`.
    pub reqprio: i16,
    /// `aio_fildes`, the guest descriptor to operate on.
    pub fildes: i32,
    /// `aio_buf`, the guest buffer for a read or write.
    pub buf: u64,
    /// `aio_nbytes`, the transfer length.
    pub nbytes: u64,
    /// `aio_offset`, the file position (never the current position: that is io_uring's `-1`).
    pub offset: i64,
    /// `aio_reserved2`, unused.
    pub reserved2: u64,
    /// `aio_flags`, `IOCB_FLAG_*`.
    pub flags: u32,
    /// `aio_resfd`, the eventfd to signal when `IOCB_FLAG_RESFD` is set.
    pub resfd: u32,
}

impl Iocb {
    /// Parse one 64-byte `struct iocb`.
    pub fn parse(bytes: &[u8]) -> Iocb {
        let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let i16_at = |at: usize| i16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let i32_at = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let i64_at = |at: usize| i64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        Iocb {
            data: u64_at(0),
            key: u32_at(8),
            rw_flags: u32_at(12),
            opcode: u16_at(16),
            reqprio: i16_at(18),
            fildes: i32_at(20),
            buf: u64_at(24),
            nbytes: u64_at(32),
            offset: i64_at(40),
            reserved2: u64_at(48),
            flags: u32_at(56),
            resfd: u32_at(60),
        }
    }

    /// Whether the completion must signal `aio_resfd`.
    pub fn signals_eventfd(&self) -> bool {
        self.flags & IOCB_FLAG_RESFD != 0
    }

    /// The eventfd descriptor to signal, if the request asked for one.
    pub fn eventfd(&self) -> Option<i32> {
        if self.signals_eventfd() {
            Some(self.resfd as i32)
        } else {
            None
        }
    }

    /// The request priority, if `IOCB_FLAG_IOPRIO` is set.
    pub fn requested_priority(&self) -> Option<i16> {
        if self.flags & IOCB_FLAG_IOPRIO != 0 {
            Some(self.reqprio)
        } else {
            None
        }
    }

    /// Whether the operation's transfers carry no buffer, offset or `RWF_*` word.
    ///
    /// `IOCB_CMD_FSYNC`/`FDSYNC` are pure flushes: the kernel rejects a request that also names
    /// a buffer or an offset, and that is the shape this predicate checks before dispatching a
    /// flush.
    pub fn flush_shape(&self) -> bool {
        self.buf == 0 && self.nbytes == 0 && self.offset == 0 && self.rw_flags == 0
    }
}

/// One completion event, written into the guest's `struct io_event` array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoEvent {
    /// The submitting iocb's `aio_data`.
    pub data: u64,
    /// The guest address of the submitting iocb.
    pub obj: u64,
    /// The result: bytes transferred, zero for a flush, or a negative errno.
    pub res: i64,
    /// The secondary result; always zero for these operations.
    pub res2: i64,
}

impl IoEvent {
    /// A successful transfer or flush.
    pub fn done(obj: u64, data: u64, res: i64) -> IoEvent {
        IoEvent {
            data,
            obj,
            res,
            res2: 0,
        }
    }

    /// A failed operation with this positive errno.
    pub fn failed(obj: u64, data: u64, errno: i32) -> IoEvent {
        IoEvent::done(obj, data, -i64::from(errno))
    }

    /// The 32 bytes written into the guest's event array.
    pub fn to_bytes(self) -> [u8; EVENT_SIZE as usize] {
        let mut out = [0u8; EVENT_SIZE as usize];
        out[0..8].copy_from_slice(&self.data.to_le_bytes());
        out[8..16].copy_from_slice(&self.obj.to_le_bytes());
        out[16..24].copy_from_slice(&self.res.to_le_bytes());
        out[24..32].copy_from_slice(&self.res2.to_le_bytes());
        out
    }
}

/// One live AIO context.
#[derive(Clone, Debug)]
pub struct AioContext {
    /// The handle `io_setup` returned and the other calls name.
    pub id: u64,
    /// The ring size the guest asked for, which bounds its event budget.
    pub nr_events: u32,
    /// Completions the guest has not reaped yet, in submission order.
    pub events: VecDeque<IoEvent>,
}

impl AioContext {
    /// A fresh context with no completions.
    pub fn new(id: u64, nr_events: u32) -> AioContext {
        AioContext {
            id,
            nr_events,
            events: VecDeque::new(),
        }
    }

    /// Whether the context has a completion for the guest to reap.
    pub fn has_events(&self) -> bool {
        !self.events.is_empty()
    }
}

/// Every legacy-AIO context of one process.
#[derive(Clone, Debug, Default)]
pub struct AioState {
    contexts: Vec<AioContext>,
    next_id: u64,
}

impl AioState {
    /// An empty state with no contexts.
    pub fn new() -> AioState {
        AioState::default()
    }

    /// `io_setup`: install a context of `nr_events` ring slots and return its handle.
    ///
    /// The kernel refuses a zero size with `EINVAL`, reports `EAGAIN` when the requested ring
    /// does not fit in the system-wide `aio-max-nr` budget, and shares that budget between every
    /// live context. Both rules are modelled with [`MAX_EVENTS`] as the budget.
    pub fn setup(&mut self, nr_events: u32) -> Result<u64, i32> {
        if nr_events == 0 {
            return Err(host::EINVAL);
        }
        if nr_events > MAX_EVENTS || self.total_events().saturating_add(nr_events) > MAX_EVENTS {
            return Err(host::EAGAIN);
        }
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let id = self.next_id;
        self.contexts.push(AioContext::new(id, nr_events));
        Ok(id)
    }

    /// `io_destroy`: drop the context and return its budget.
    pub fn destroy(&mut self, id: u64) -> Result<(), i32> {
        let index = self
            .contexts
            .iter()
            .position(|context| context.id == id)
            .ok_or(host::EINVAL)?;
        self.contexts.remove(index);
        Ok(())
    }

    /// The context named by a handle, if it is live.
    pub fn context(&self, id: u64) -> Option<&AioContext> {
        self.contexts.iter().find(|context| context.id == id)
    }

    /// The mutable context named by a handle, if it is live.
    pub fn context_mut(&mut self, id: u64) -> Option<&mut AioContext> {
        self.contexts.iter_mut().find(|context| context.id == id)
    }

    /// Whether any context is live.
    pub fn is_empty(&self) -> bool {
        self.contexts.is_empty()
    }

    /// The sum of the ring sizes of every live context.
    pub fn total_events(&self) -> u32 {
        self.contexts
            .iter()
            .fold(0u32, |sum, context| sum.saturating_add(context.nr_events))
    }

    /// Queue one completion, reporting `EAGAIN` when the queue is full.
    pub fn post(&mut self, id: u64, event: IoEvent) -> Result<(), i32> {
        let context = self.context_mut(id).ok_or(host::EINVAL)?;
        if context.events.len() >= MAX_EVENTS as usize {
            return Err(host::EAGAIN);
        }
        context.events.push_back(event);
        Ok(())
    }

    /// Remove and return up to `max` completions, oldest first.
    pub fn drain(&mut self, id: u64, max: usize) -> Vec<IoEvent> {
        let Some(context) = self.context_mut(id) else {
            return Vec::new();
        };
        let count = max.min(context.events.len());
        context.events.drain(..count).collect()
    }

    /// Put events that could not be copied to the guest back at the head of the queue.
    pub fn requeue_front(&mut self, id: u64, events: Vec<IoEvent>) {
        let Some(context) = self.context_mut(id) else {
            return;
        };
        for event in events.into_iter().rev() {
            context.events.push_front(event);
        }
    }

    /// The number of queued completions in a context, zero when it is not live.
    pub fn queued(&self, id: u64) -> usize {
        self.context(id).map_or(0, |context| context.events.len())
    }

    /// Drop every context, as `execve` and `fork` do for the old address space.
    pub fn clear(&mut self) {
        self.contexts.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iocb_bytes() -> [u8; IOCB_SIZE as usize] {
        let mut bytes = [0u8; IOCB_SIZE as usize];
        bytes[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        bytes[8..12].copy_from_slice(&7u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&0x10u32.to_le_bytes());
        bytes[16..18].copy_from_slice(&IOCB_CMD_PWRITE.to_le_bytes());
        bytes[18..20].copy_from_slice(&3i16.to_le_bytes());
        bytes[20..24].copy_from_slice(&9i32.to_le_bytes());
        bytes[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
        bytes[32..40].copy_from_slice(&512u64.to_le_bytes());
        bytes[40..48].copy_from_slice(&(-1i64).to_le_bytes());
        bytes[48..56].copy_from_slice(&0xaau64.to_le_bytes());
        bytes[56..60].copy_from_slice(&IOCB_FLAG_RESFD.to_le_bytes());
        bytes[60..64].copy_from_slice(&11u32.to_le_bytes());
        bytes
    }

    #[test]
    fn iocb_fields_are_parsed_at_the_uapi_offsets() {
        let iocb = Iocb::parse(&iocb_bytes());
        assert_eq!(iocb.data, 0x1122_3344_5566_7788);
        assert_eq!(iocb.key, 7);
        assert_eq!(iocb.rw_flags, 0x10);
        assert_eq!(iocb.opcode, IOCB_CMD_PWRITE);
        assert_eq!(iocb.reqprio, 3);
        assert_eq!(iocb.fildes, 9);
        assert_eq!(iocb.buf, 0x4000);
        assert_eq!(iocb.nbytes, 512);
        assert_eq!(iocb.offset, -1);
        assert_eq!(iocb.reserved2, 0xaa);
        // Only the eventfd bit is set, so the priority flag is not requested.
        assert!(iocb.signals_eventfd());
        assert_eq!(iocb.eventfd(), Some(11));
        assert_eq!(iocb.requested_priority(), None);
        assert!(!iocb.flush_shape());
    }

    #[test]
    fn a_flush_shape_rejects_every_field_the_kernel_rejects() {
        let mut iocb = Iocb {
            opcode: IOCB_CMD_FSYNC,
            fildes: 3,
            ..Iocb::default()
        };
        assert!(iocb.flush_shape());
        iocb.buf = 1;
        assert!(!iocb.flush_shape());
        iocb.buf = 0;
        iocb.nbytes = 1;
        assert!(!iocb.flush_shape());
        iocb.nbytes = 0;
        iocb.offset = 1;
        assert!(!iocb.flush_shape());
        iocb.offset = 0;
        iocb.rw_flags = 1;
        assert!(!iocb.flush_shape());
    }

    #[test]
    fn events_are_thirty_two_bytes_with_the_result_sign_preserved() {
        let bytes = IoEvent::done(0x1000, 0xdead, -9).to_bytes();
        assert_eq!(bytes.len(), 32);
        assert_eq!(u64::from_le_bytes(bytes[0..8].try_into().unwrap()), 0xdead);
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 0x1000);
        assert_eq!(i64::from_le_bytes(bytes[16..24].try_into().unwrap()), -9);
        assert_eq!(i64::from_le_bytes(bytes[24..32].try_into().unwrap()), 0);
        assert_eq!(IoEvent::failed(1, 2, host::EINVAL).res, -22);
    }

    #[test]
    fn setup_and_destroy_follow_the_kernels_argument_rules() {
        let mut state = AioState::new();
        assert_eq!(state.setup(0), Err(host::EINVAL));
        assert_eq!(state.setup(MAX_EVENTS + 1), Err(host::EAGAIN));
        let id = state.setup(8).unwrap();
        assert_ne!(id, 0);
        assert_eq!(state.context(id).map(|context| context.nr_events), Some(8));
        assert_eq!(state.destroy(id), Ok(()));
        assert_eq!(state.destroy(id), Err(host::EINVAL));
        assert!(state.is_empty());
    }

    #[test]
    fn the_ring_budget_is_shared_and_released_by_destroy() {
        let mut state = AioState::new();
        let first = state.setup(MAX_EVENTS).unwrap();
        assert_eq!(state.setup(1), Err(host::EAGAIN));
        assert_eq!(state.destroy(first), Ok(()));
        assert!(state.setup(1).is_ok());
    }

    #[test]
    fn events_drain_in_submission_order_and_can_be_requeued() {
        let mut state = AioState::new();
        let id = state.setup(4).unwrap();
        for value in 1..=3 {
            state
                .post(id, IoEvent::done(0x1000 + value, value, value as i64))
                .unwrap();
        }
        assert_eq!(state.queued(id), 3);
        let drained = state.drain(id, 2);
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].data, 1);
        assert_eq!(drained[1].data, 2);
        state.requeue_front(id, drained);
        let again = state.drain(id, 8);
        assert_eq!(
            again.iter().map(|event| event.data).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn an_unknown_context_accepts_nothing() {
        let mut state = AioState::new();
        assert_eq!(state.post(9, IoEvent::default()), Err(host::EINVAL));
        assert!(state.drain(9, 4).is_empty());
        assert_eq!(state.queued(9), 0);
    }
}
