//! A minimal but real io_uring for the Linux user-mode layer.
//!
//! The ring is an emulated instance: [`Object::IoUring`](crate::vfs::Object::IoUring) holds the
//! geometry the kernel would have published, the registered-file table and the operations that
//! could not complete yet. The guest maps the three kernel regions (SQ ring, CQ ring and the SQE
//! array) through `mmap` on the ring descriptor; the syscall layer maps anonymous guest pages for
//! them and initialises the ring header fields at the kernel's own offsets, so a guest built
//! against the real UAPI (or liburing) reads and writes exactly the fields it expects.
//!
//! `io_uring_enter` is where all the work happens, because guest memory is sparse and not
//! host-addressable: the SQEs the guest published are read there, the operations execute, and
//! completions are written into the CQ ring. An operation that would block does not freeze the
//! emulator: it becomes a [`PendingOp`] and is retried on the next enter after the syscall layer
//! parks the calling thread on the descriptor (cooperative I/O). With `RWF_NOWAIT` the operation
//! completes with `-EAGAIN` immediately instead, which is the kernel's own contract for a
//! non-waiting submission.
//!
//! # What is implemented
//!
//! * `io_uring_setup`, including `IORING_SETUP_CQSIZE` and `IORING_SETUP_CLAMP`; the SQ ring,
//!   CQ ring and SQE mappings; the feature bits `IORING_FEAT_NODROP` (CQ overflow is kept and
//!   replayed) and `IORING_FEAT_RW_CUR_POS` (`off == -1` uses the file position).
//! * `io_uring_enter` with submission, `IORING_ENTER_GETEVENTS` and the kernel's return value
//!   (the number of SQEs consumed). `to_submit` larger than the published tail consumes only
//!   what is there, exactly like the kernel.
//! * `io_uring_register` for `IORING_REGISTER_FILES`, `IORING_REGISTER_FILES_UPDATE` and
//!   `IORING_UNREGISTER_FILES`. A registered host descriptor is duplicated, so closing the
//!   guest's descriptor does not invalidate the registration. `IOSQE_FIXED_FILE` selects the
//!   registered table by `sqe.fd`.
//! * `IORING_OP_NOP`, `IORING_OP_READ`, `IORING_OP_WRITE`, `IORING_OP_READV`,
//!   `IORING_OP_WRITEV`, `IORING_OP_FSYNC` and one-shot `IORING_OP_POLL_ADD`, on host-backed
//!   and emulated guest descriptors.
//! * Socket operations `IORING_OP_ACCEPT` (including `IORING_ACCEPT_MULTISHOT`),
//!   `IORING_OP_CONNECT`, `IORING_OP_SEND`, `IORING_OP_RECV` (including `MSG_WAITALL`),
//!   `IORING_OP_SENDMSG` and `IORING_OP_RECVMSG`. The descriptors are real host sockets, so
//!   protocol, buffer and SIGPIPE semantics are the kernel's; a queued request is retried when
//!   the descriptor becomes ready.
//! * `IORING_OP_TIMEOUT` (relative, absolute, and counted), `IORING_OP_TIMEOUT_REMOVE`,
//!   `IORING_OP_ASYNC_CANCEL` (by `user_data`, descriptor, `ALL` and `ANY`) and
//!   `IORING_OP_LINK_TIMEOUT` on the following SQE. Timeouts use the guest clock, so the
//!   deterministic scheduler can fast-forward to an expiry.
//! * `IORING_REGISTER_BUFFERS` / `IORING_UNREGISTER_BUFFERS` plus `IORING_OP_READ_FIXED`
//!   and `IORING_OP_WRITE_FIXED`.
//! * `IORING_SETUP_SQE128`: 128-byte submission entries and the matching paged SQE mapping.
//! * `IOSQE_ASYNC` (every operation is already asynchronous here) and
//!   `IOSQE_CQE_SKIP_SUCCESS`; `IOSQE_IO_LINK` is accepted only on a `LINK_TIMEOUT` SQE,
//!   and `IOSQE_IO_HARDLINK`, `IOSQE_IO_DRAIN` and `IOSQE_BUFFER_SELECT` are refused per
//!   SQE with `-EINVAL`, as an operation this emulator cannot order or buffer.
//!
//! # Deliberate limits
//!
//! * `IORING_SETUP_SQPOLL`, `IORING_SETUP_IOPOLL`, `IORING_SETUP_ATTACH_WQ`,
//!   `IORING_SETUP_R_DISABLED` and the extended-argument enter form are reported as `ENOSYS`,
//!   and `sq_thread_cpu`/`sq_thread_idle` are ignored. There is no kernel worker; a pending
//!   operation is retried when the guest enters the ring again, which is where it waits for
//!   completions. A guest that only busy-polls the CQ ring for an operation that is still
//!   pending will not see it progress, because no other host thread runs on its behalf.
//! * The enter argument's temporary signal mask is validated (`sigsz` must be the kernel's
//!   `sizeof(sigset_t)`) and then ignored; a signal still interrupts a parked wait through the
//!   scheduler's signal checkpoint.
//! * An enter that asks for more `min_complete` completions than the ring can produce returns
//!   immediately instead of blocking forever, because nothing in this model can complete them.
//! * Passing the ring descriptor over `SCM_RIGHTS` carries the geometry but not the mappings,
//!   registered files, pending operations or unread completions.
//! * `io_uring` mmap records the latest base address for each of the three regions; remapping a
//!   region a second time makes the new mapping authoritative rather than aliasing both.
//! * The enter path requires the SQ ring, CQ ring and SQE array to be mapped first, because guest
//!   memory is the only place this ring lives; an enter without them reports EFAULT.
//! * A forked child copies the ring state (geometry, registrations and queued operations) and
//!   owns its own copy of the ring pages, so parent and child advance independent SQ/CQ state.
//! * A read or write is bounded by the layer's 1 MiB transfer cap, so a larger request becomes a
//!   short transfer. A registered host descriptor is duplicated and survives the guest close; a
//!   registered emulated descriptor keeps its guest number and reports EBADF after close.
//! * The ring keeps at most `MAX_PENDING_OPS` queued requests and `MAX_OVERFLOW` unread CQEs.
//!   A request beyond the queue bound completes with `-EBUSY`; a completion beyond the overflow
//!   bound is dropped and counted in the public `cq.overflow` field. Both bounds keep a guest
//!   that never reaps or never supplies data from growing the emulator without limit.
//! * A `SENDMSG`/`RECVMSG` control buffer is accepted on receive (`SCM_RIGHTS` and
//!   `SCM_CREDENTIALS` are translated like the syscall), but a `SENDMSG` with a non-empty
//!   control buffer is `-EINVAL`: passing guest descriptors through an asynchronously executed
//!   message would need the carrier lifecycle to outlive the ring, which this ring does not own.

use std::collections::VecDeque;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::Arc;

/// `mmap` offset of the SQ ring.
pub const OFF_SQ_RING: u64 = 0;
/// `mmap` offset of the CQ ring.
pub const OFF_CQ_RING: u64 = 0x0800_0000;
/// `mmap` offset of the SQE array.
pub const OFF_SQES: u64 = 0x1000_0000;

/// Size of `struct io_uring_params` in guest memory.
pub const PARAMS_SIZE: u64 = 120;
/// Size of one `struct io_uring_sqe`.
pub const SQE_SIZE: u64 = 64;
/// Size of one `struct io_uring_cqe`.
pub const CQE_SIZE: u64 = 16;
/// Largest submission queue the kernel accepts (`IORING_MAX_ENTRIES`).
pub const MAX_ENTRIES: u32 = 1 << 15;
/// Largest iovec count a readv/writev SQE may carry (`UIO_MAXIOV`).
pub const IOV_MAX: usize = 1024;

/// `io_uring_setup` flag: poll for completions in the caller (unsupported).
pub const SETUP_IOPOLL: u32 = 1 << 0;
/// `io_uring_setup` flag: kernel submission queue polling (unsupported).
pub const SETUP_SQPOLL: u32 = 1 << 1;
/// `io_uring_setup` flag: bind the SQPOLL thread to `sq_thread_cpu` (needs SQPOLL).
pub const SETUP_SQ_AFF: u32 = 1 << 2;
/// `io_uring_setup` flag: honour `params.cq_entries`.
pub const SETUP_CQSIZE: u32 = 1 << 3;
/// `io_uring_setup` flag: clamp an oversized entry count instead of reporting `EINVAL`.
pub const SETUP_CLAMP: u32 = 1 << 4;
/// `io_uring_setup` flag: share a kernel worker with another ring (unsupported).
pub const SETUP_ATTACH_WQ: u32 = 1 << 5;
/// `io_uring_setup` flag: start with submissions disabled (unsupported).
pub const SETUP_R_DISABLED: u32 = 1 << 6;
/// `io_uring_setup` flag: 128-byte submission entries (`IORING_SETUP_SQE128`).
pub const SETUP_SQE128: u32 = 1 << 7;
/// `io_uring_setup` flag: 32-byte completion entries (unsupported).
pub const SETUP_CQE32: u32 = 1 << 8;

/// `IORING_FEAT_NODROP`: overflowed CQEs are kept instead of dropped.
pub const FEAT_NODROP: u32 = 1 << 1;
/// `IORING_FEAT_RW_CUR_POS`: `off == -1` reads or writes at the file position.
pub const FEAT_RW_CUR_POS: u32 = 1 << 3;
/// The feature bits this ring publishes.
pub const FEATURES: u32 = FEAT_NODROP | FEAT_RW_CUR_POS;

/// `io_uring_enter` flag: wait for completions.
pub const ENTER_GETEVENTS: u32 = 1 << 0;
/// `io_uring_enter` flag: wake the SQPOLL thread (a no-op without SQPOLL).
pub const ENTER_SQ_WAKEUP: u32 = 1 << 1;
/// `io_uring_enter` flag: wait for SQ space (a no-op without SQPOLL).
pub const ENTER_SQ_WAIT: u32 = 1 << 2;
/// `io_uring_enter` flag: the pointer argument is a `struct io_uring_getevents_arg`.
pub const ENTER_EXT_ARG: u32 = 1 << 3;
/// `io_uring_enter` flag: the descriptor is a registered ring (unsupported).
pub const ENTER_REGISTERED_RING: u32 = 1 << 4;

/// Every `io_uring_enter` flag the ring accepts (EXT_ARG and REGISTERED_RING are refused with
/// `ENOSYS` and `EINVAL` respectively before this set is consulted).
pub const ENTER_KNOWN: u32 = ENTER_GETEVENTS | ENTER_SQ_WAKEUP | ENTER_SQ_WAIT;

/// `io_uring_register` opcode: register the fixed-buffer table.
pub const REGISTER_BUFFERS: u32 = 0;
/// `io_uring_register` opcode: unregister the fixed-buffer table.
pub const UNREGISTER_BUFFERS: u32 = 1;
/// `io_uring_register` opcode: register the file table.
pub const REGISTER_FILES: u32 = 2;
/// `io_uring_register` opcode: unregister the file table.
pub const UNREGISTER_FILES: u32 = 3;
/// `io_uring_register` opcode: update part of the file table.
pub const REGISTER_FILES_UPDATE: u32 = 6;

/// `IORING_OP_NOP`.
pub const OP_NOP: u8 = 0;
/// `IORING_OP_READV`.
pub const OP_READV: u8 = 1;
/// `IORING_OP_WRITEV`.
pub const OP_WRITEV: u8 = 2;
/// `IORING_OP_FSYNC`.
pub const OP_FSYNC: u8 = 3;
/// `IORING_OP_READ_FIXED`: a read into a registered buffer.
pub const OP_READ_FIXED: u8 = 4;
/// `IORING_OP_WRITE_FIXED`: a write from a registered buffer.
pub const OP_WRITE_FIXED: u8 = 5;
/// `IORING_OP_POLL_ADD`.
pub const OP_POLL_ADD: u8 = 6;
/// `IORING_OP_TIMEOUT`.
pub const OP_TIMEOUT: u8 = 11;
/// `IORING_OP_TIMEOUT_REMOVE`.
pub const OP_TIMEOUT_REMOVE: u8 = 12;
/// `IORING_OP_ACCEPT`.
pub const OP_ACCEPT: u8 = 13;
/// `IORING_OP_ASYNC_CANCEL`.
pub const OP_ASYNC_CANCEL: u8 = 14;
/// `IORING_OP_LINK_TIMEOUT`.
pub const OP_LINK_TIMEOUT: u8 = 15;
/// `IORING_OP_CONNECT`.
pub const OP_CONNECT: u8 = 16;
/// `IORING_OP_SENDMSG`.
pub const OP_SENDMSG: u8 = 19;
/// `IORING_OP_RECVMSG`.
pub const OP_RECVMSG: u8 = 20;
/// `IORING_OP_READ`: a single buffer.
pub const OP_READ: u8 = 22;
/// `IORING_OP_WRITE`: a single buffer.
pub const OP_WRITE: u8 = 23;
/// `IORING_OP_SEND`: send on a socket.
pub const OP_SEND: u8 = 26;
/// `IORING_OP_RECV`: receive from a socket.
pub const OP_RECV: u8 = 27;

/// SQE flag: `sqe.fd` is an index into the registered file table.
pub const SQE_FIXED_FILE: u8 = 1 << 0;
/// SQE flag: order after previous submissions (unsupported).
pub const SQE_IO_DRAIN: u8 = 1 << 1;
/// SQE flag: link the next SQE; only meaningful on a `LINK_TIMEOUT`.
pub const SQE_IO_LINK: u8 = 1 << 2;
/// SQE flag: hard link (unsupported).
pub const SQE_IO_HARDLINK: u8 = 1 << 3;
/// SQE flag: force asynchronous execution (already the only mode here).
pub const SQE_ASYNC: u8 = 1 << 4;
/// SQE flag: select a buffer group (unsupported).
pub const SQE_BUFFER_SELECT: u8 = 1 << 5;
/// SQE flag: do not post a CQE for a successful operation.
pub const SQE_CQE_SKIP_SUCCESS: u8 = 1 << 6;

/// `RWF_NOWAIT`: complete with `-EAGAIN` instead of waiting.
pub const RWF_NOWAIT: u32 = 0x8;
/// `IORING_FSYNC_DATASYNC`: `fdatasync` instead of `fsync`.
pub const FSYNC_DATASYNC: u32 = 1;

/// The event bits `IORING_OP_POLL_ADD` accepts in `sqe.poll_events`.
pub const POLL_VALID_EVENTS: u32 = 0x0000_27df;

/// `IORING_ACCEPT_MULTISHOT`: keep the accept armed and post one CQE per connection.
pub const ACCEPT_MULTISHOT: u32 = 1;
/// CQE flag: the CQE carries a selected buffer id in its upper 16 result bits.
pub const CQE_F_BUFFER: u32 = 1;
/// CQE flag: more completions will follow for this request (multishot accept).
pub const CQE_F_MORE: u32 = 2;
/// CQE flag: a multishot accept has more connections queued on the listener.
pub const CQE_F_SOCK_NONEMPTY: u32 = 4;

/// `IORING_TIMEOUT_ABS`: the timespec is an absolute clock value.
pub const TIMEOUT_ABS: u32 = 1;
/// `IORING_TIMEOUT_UPDATE`: update an existing timeout instead of arming a new one.
pub const TIMEOUT_UPDATE: u32 = 2;
/// `IORING_TIMEOUT_BOOTTIME`: use `CLOCK_BOOTTIME`.
pub const TIMEOUT_BOOTTIME: u32 = 4;
/// `IORING_TIMEOUT_REALTIME`: use `CLOCK_REALTIME`.
pub const TIMEOUT_REALTIME: u32 = 8;
/// `IORING_TIMEOUT_ETIME_SUCCESS`: report an expired timeout as 0 rather than `-ETIME`.
pub const TIMEOUT_ETIME_SUCCESS: u32 = 32;
/// `IORING_TIMEOUT_MULTISHOT`: rearm the timeout after each expiry (unsupported).
pub const TIMEOUT_MULTISHOT: u32 = 64;
/// The timeout flag bits this ring understands.
pub const TIMEOUT_FLAGS_KNOWN: u32 = TIMEOUT_ABS
    | TIMEOUT_UPDATE
    | TIMEOUT_BOOTTIME
    | TIMEOUT_REALTIME
    | TIMEOUT_ETIME_SUCCESS
    | TIMEOUT_MULTISHOT;

/// `IORING_ASYNC_CANCEL_ALL`: cancel every matching request.
pub const CANCEL_ALL: u32 = 1;
/// `IORING_ASYNC_CANCEL_FD`: match the request descriptor rather than `user_data`.
pub const CANCEL_FD: u32 = 2;
/// `IORING_ASYNC_CANCEL_ANY`: cancel any pending request.
pub const CANCEL_ANY: u32 = 4;
/// `IORING_ASYNC_CANCEL_FD_FIXED`: `sqe.fd` is a registered-file index.
pub const CANCEL_FD_FIXED: u32 = 8;
/// The cancel flag bits this ring understands.
pub const CANCEL_FLAGS_KNOWN: u32 = CANCEL_ALL | CANCEL_FD | CANCEL_ANY | CANCEL_FD_FIXED;

/// Largest number of fixed buffers one ring registers.
pub const MAX_REGISTERED_BUFFERS: usize = 1024;
/// Largest number of operations the ring keeps queued for readiness.
pub const MAX_PENDING_OPS: usize = 4096;
/// Largest number of completions kept in the software overflow queue.
///
/// The kernel stores overflowed CQEs without a hard limit; this ring keeps the same
/// `IORING_FEAT_NODROP` promise for any realistic backlog but refuses to grow a guest's
/// unread queue without bound. A completion beyond the bound is still counted in the public
/// `cq.overflow` field and dropped, which is the kernel's non-NODROP behaviour.
pub const MAX_OVERFLOW: usize = 16384;

/// CQ ring field offsets, relative to the CQ ring mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CqOffsets {
    /// Offset of `cq.head`.
    pub head: u32,
    /// Offset of `cq.tail`.
    pub tail: u32,
    /// Offset of `cq.ring_mask`.
    pub ring_mask: u32,
    /// Offset of `cq.ring_entries`.
    pub ring_entries: u32,
    /// Offset of `cq.overflow`.
    pub overflow: u32,
    /// Offset of the first `struct io_uring_cqe`.
    pub cqes: u32,
    /// Offset of `cq.flags`.
    pub flags: u32,
}

/// SQ ring field offsets, relative to the SQ ring mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SqOffsets {
    /// Offset of `sq.head`.
    pub head: u32,
    /// Offset of `sq.tail`.
    pub tail: u32,
    /// Offset of `sq.ring_mask`.
    pub ring_mask: u32,
    /// Offset of `sq.ring_entries`.
    pub ring_entries: u32,
    /// Offset of `sq.flags`.
    pub flags: u32,
    /// Offset of `sq.dropped`.
    pub dropped: u32,
    /// Offset of the `sq.array` of SQE indices.
    pub array: u32,
}

/// The geometry of one ring, as `io_uring_setup` publishes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingLayout {
    /// Submission queue entries (a power of two).
    pub sq_entries: u32,
    /// Completion queue entries (a power of two, at least twice `sq_entries`).
    pub cq_entries: u32,
    /// The `IORING_FEAT_*` bits the ring publishes.
    pub features: u32,
    /// The `IORING_SETUP_*` flags the ring was created with that change its geometry.
    pub flags: u32,
    /// The stride of one submission entry (64, or 128 with `IORING_SETUP_SQE128`).
    pub sqe_size: u32,
    /// SQ ring offsets.
    pub sq_off: SqOffsets,
    /// CQ ring offsets.
    pub cq_off: CqOffsets,
}

/// One of the three `mmap` regions of a ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mapping {
    /// The submission queue header and index array.
    SqRing,
    /// The completion queue header and CQE array.
    CqRing,
    /// The SQE array.
    Sqes,
}

impl Mapping {
    /// The `mmap` offset that selects this region.
    pub fn offset(self) -> u64 {
        match self {
            Mapping::SqRing => OFF_SQ_RING,
            Mapping::CqRing => OFF_CQ_RING,
            Mapping::Sqes => OFF_SQES,
        }
    }

    /// The region `offset` names, if it is one of the three kernel offsets.
    pub fn from_offset(offset: u64) -> Option<Mapping> {
        match offset {
            OFF_SQ_RING => Some(Mapping::SqRing),
            OFF_CQ_RING => Some(Mapping::CqRing),
            OFF_SQES => Some(Mapping::Sqes),
            _ => None,
        }
    }
}

fn round_up_pow2(value: u32) -> u32 {
    if value <= 1 {
        return 1;
    }
    1u32 << (32 - (value - 1).leading_zeros())
}

fn align_up(value: u32, align: u32) -> u32 {
    value.div_ceil(align) * align
}

impl RingLayout {
    /// Build the layout the kernel would publish for `entries` submission entries.
    ///
    /// `cq_entries` is zero for the default (twice the submission entries); a nonzero value is
    /// the `IORING_SETUP_CQSIZE` request and must be at least `entries`. Both counts are rounded
    /// up to a power of two, exactly as the kernel does.
    pub fn new(entries: u32, cq_entries: u32) -> RingLayout {
        RingLayout::with_flags(entries, cq_entries, 0)
    }

    /// Build a layout with geometry-changing setup flags.
    ///
    /// Only `IORING_SETUP_SQE128` changes the published layout: the SQE array stride becomes
    /// 128 bytes, while the SQ ring header and index array keep the kernel's offsets. The flag
    /// is echoed in `params.flags`, which is what a liburing-style guest uses to size its
    /// submission entries.
    pub fn with_flags(entries: u32, cq_entries: u32, setup_flags: u32) -> RingLayout {
        let sq_entries = round_up_pow2(entries.max(1));
        let cq_entries = if cq_entries == 0 {
            sq_entries * 2
        } else {
            round_up_pow2(cq_entries.max(1))
        };
        // Echo the geometry flags the guest asked for, exactly as `params.flags` does; the
        // unsupported setup flags were already refused before the layout is built.
        let flags = setup_flags;
        let sqe_size = if flags & SETUP_SQE128 != 0 {
            SQE_SIZE as u32 * 2
        } else {
            SQE_SIZE as u32
        };
        let cqes = 64u32;
        let array = align_up(cqes + cq_entries * CQE_SIZE as u32, 64);
        RingLayout {
            sq_entries,
            cq_entries,
            features: FEATURES,
            flags,
            sqe_size,
            sq_off: SqOffsets {
                head: 0,
                tail: 4,
                ring_mask: 16,
                ring_entries: 24,
                flags: 36,
                dropped: 32,
                array,
            },
            cq_off: CqOffsets {
                head: 8,
                tail: 12,
                ring_mask: 20,
                ring_entries: 28,
                overflow: 44,
                cqes,
                flags: 40,
            },
        }
    }

    /// Size of the SQ ring mapping.
    pub fn sq_ring_size(&self) -> u64 {
        u64::from(self.sq_off.array) + u64::from(self.sq_entries) * 4
    }

    /// Size of the CQ ring mapping.
    pub fn cq_ring_size(&self) -> u64 {
        u64::from(self.cq_off.cqes) + u64::from(self.cq_entries) * CQE_SIZE
    }

    /// Size of the SQE array mapping.
    pub fn sqes_size(&self) -> u64 {
        u64::from(self.sq_entries) * u64::from(self.sqe_size)
    }

    /// The mapping size a guest must map at least for `region`.
    pub fn mapping_size(&self, region: Mapping) -> u64 {
        match region {
            Mapping::SqRing => self.sq_ring_size(),
            Mapping::CqRing => self.cq_ring_size(),
            Mapping::Sqes => self.sqes_size(),
        }
    }

    /// The `struct io_uring_params` bytes the setup call copies to the guest.
    pub fn params_bytes(self) -> [u8; PARAMS_SIZE as usize] {
        let mut out = [0u8; PARAMS_SIZE as usize];
        let put32 = |out: &mut [u8; PARAMS_SIZE as usize], at: usize, value: u32| {
            out[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        put32(&mut out, 0, self.sq_entries);
        put32(&mut out, 4, self.cq_entries);
        // The geometry flags the ring was created with; the SQPOLL tuning fields stay zero
        // because there is no kernel thread.
        put32(&mut out, 8, self.flags);
        put32(&mut out, 20, self.features);
        // The SQ ring offsets start at byte 40, the CQ ring offsets at byte 80.
        put32(&mut out, 40, self.sq_off.head);
        put32(&mut out, 44, self.sq_off.tail);
        put32(&mut out, 48, self.sq_off.ring_mask);
        put32(&mut out, 52, self.sq_off.ring_entries);
        put32(&mut out, 56, self.sq_off.flags);
        put32(&mut out, 60, self.sq_off.dropped);
        put32(&mut out, 64, self.sq_off.array);
        put32(&mut out, 80, self.cq_off.head);
        put32(&mut out, 84, self.cq_off.tail);
        put32(&mut out, 88, self.cq_off.ring_mask);
        put32(&mut out, 92, self.cq_off.ring_entries);
        put32(&mut out, 96, self.cq_off.overflow);
        put32(&mut out, 100, self.cq_off.cqes);
        put32(&mut out, 104, self.cq_off.flags);
        out
    }
}

/// One submission entry as the guest wrote it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sqe {
    /// The operation to run.
    pub opcode: u8,
    /// `IOSQE_*` flags.
    pub flags: u8,
    /// The guest descriptor or registered-file index.
    pub fd: i32,
    /// File offset, or `u64::MAX` for the current position.
    pub off: u64,
    /// Buffer address, or the first iovec of a vectored operation.
    pub addr: u64,
    /// Buffer length or iovec count.
    pub len: u32,
    /// The operation-specific flags word at offset 28.
    pub op_flags: u32,
    /// Opaque value echoed in the completion.
    pub user_data: u64,
    /// Buffer-group index for `IOSQE_BUFFER_SELECT`.
    pub buf_index: u16,
    /// Direct-descriptor index (not used without `IOSQE_FIXED_FILE`).
    pub file_index: u32,
    /// The third address field (`addr3`).
    pub addr3: u64,
}

impl Sqe {
    /// Parse one 64-byte SQE.
    pub fn parse(bytes: &[u8]) -> Sqe {
        let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        Sqe {
            opcode: bytes[0],
            flags: bytes[1],
            fd: u32_at(4) as i32,
            off: u64_at(8),
            addr: u64_at(16),
            len: u32_at(24),
            op_flags: u32_at(28),
            user_data: u64_at(32),
            buf_index: u16_at(40),
            file_index: u32_at(44),
            addr3: u64_at(48),
        }
    }

    /// Whether `sqe.fd` selects the registered file table.
    pub fn fixed_file(&self) -> bool {
        self.flags & SQE_FIXED_FILE != 0
    }

    /// Whether a successful completion must be suppressed.
    pub fn skip_success(&self) -> bool {
        self.flags & SQE_CQE_SKIP_SUCCESS != 0
    }

    /// The poll event mask of an `IORING_OP_POLL_ADD` (the low half of the flags word).
    pub fn poll_events(&self) -> u32 {
        self.op_flags & 0xffff
    }
}

/// One completion entry as it is written into the CQ ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cqe {
    /// The SQE's `user_data`.
    pub user_data: u64,
    /// The result: bytes, the poll mask, zero, or a negative errno.
    pub res: i32,
    /// `IORING_CQE_F_*` flags; none are produced by this ring.
    pub flags: u32,
}

impl Cqe {
    /// The 16 bytes written into the CQ ring.
    pub fn to_bytes(self) -> [u8; CQE_SIZE as usize] {
        let mut out = [0u8; CQE_SIZE as usize];
        out[0..8].copy_from_slice(&self.user_data.to_le_bytes());
        out[8..12].copy_from_slice(&self.res.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out
    }
}

/// A file in the registered file table.
///
/// A host-backed descriptor is duplicated when it is registered, so the registration keeps the
/// open file description alive after the guest closes its own descriptor; the duplicate is an
/// `Arc` so cloning the ring (a `dup` of the ring descriptor) shares it safely. An emulated
/// descriptor has no host descriptor to duplicate and keeps its guest number instead.
#[derive(Clone, Debug)]
pub struct RegisteredFile {
    /// The guest descriptor the file was registered from.
    pub guest_fd: i32,
    /// The owned duplicate of a host descriptor, if the file is host-backed.
    pub host: Option<Arc<OwnedFd>>,
}

impl RegisteredFile {
    /// The host descriptor to operate on, if any.
    pub fn host_fd(&self) -> Option<RawFd> {
        self.host.as_ref().map(|fd| fd.as_raw_fd())
    }
}

/// A linked timeout armed alongside a pending operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkTimeout {
    /// Absolute guest-monotonic deadline.
    pub deadline: u128,
    /// `user_data` of the `IORING_OP_LINK_TIMEOUT` SQE.
    pub user_data: u64,
    /// `IORING_TIMEOUT_ETIME_SUCCESS`: report the expiry as 0 rather than `-ETIME`.
    pub etime_success: bool,
}

/// An operation that was submitted successfully but cannot complete yet.
///
/// The operation is retried on every later `io_uring_enter`; the calling thread is parked on the
/// descriptor it waits for so the emulator keeps running other guests. A linked timeout keeps its
/// deadline here, because the timer is disarmed when the request completes and fires only while
/// the request is still queued.
#[derive(Clone, Debug)]
pub struct PendingOp {
    /// The SQE's `user_data`.
    pub user_data: u64,
    /// Whether a successful completion is suppressed.
    pub skip_success: bool,
    /// The registered-file index for a fixed-file operation.
    pub fixed: Option<usize>,
    /// The guest descriptor (or the registered file's original guest descriptor).
    pub guest_fd: i32,
    /// The operation to retry.
    pub op: PendingOpKind,
    /// A linked timeout attached by a preceding `IORING_OP_LINK_TIMEOUT`.
    pub link: Option<LinkTimeout>,
}

/// Metadata a receive records so its completion can fill in a guest `struct msghdr`.
#[derive(Clone, Debug, Default)]
pub struct RecvMeta {
    /// Guest `struct msghdr` address, or 0 for a plain `IORING_OP_RECV`.
    pub msg_addr: u64,
    /// Guest `msg_name` buffer, or 0.
    pub name: u64,
    /// Capacity of `msg_name`.
    pub name_cap: u32,
    /// Guest `msg_control` buffer, or 0.
    pub control: u64,
    /// Capacity of `msg_control`.
    pub control_cap: usize,
    /// Source address the kernel wrote, already translated to the guest's view.
    pub source: Vec<u8>,
    /// Length the kernel reported for the source address.
    pub source_len: u32,
    /// Raw ancillary data the host returned.
    pub control_data: Vec<u8>,
    /// Output `MSG_*` flags the host reported.
    pub out_flags: i32,
}

/// The retryable part of an operation.
#[derive(Clone, Debug)]
pub enum PendingOpKind {
    /// Read into one or more guest buffers (`off == u64::MAX` means the file position).
    Read {
        /// Destination buffers.
        bufs: Vec<(u64, u32)>,
        /// File offset, or `u64::MAX`.
        off: u64,
        /// `RWF_NOWAIT`: report `-EAGAIN` instead of waiting.
        nowait: bool,
    },
    /// Write bytes gathered at submission time.
    Write {
        /// The bytes to write.
        data: Vec<u8>,
        /// File offset, or `u64::MAX`.
        off: u64,
        /// `RWF_NOWAIT`: report `-EAGAIN` instead of waiting.
        nowait: bool,
    },
    /// Poll for readiness.
    Poll {
        /// The requested `EPOLL*` mask.
        events: u32,
    },
    /// Accept one connection, or keep accepting with `IORING_ACCEPT_MULTISHOT`.
    Accept {
        /// Guest sockaddr buffer, or 0.
        addr: u64,
        /// Guest `socklen_t` pointer, or 0.
        addr_len_at: u64,
        /// Capacity read from `addr_len_at`.
        addr_cap: u32,
        /// `accept4(2)` flags.
        flags: i32,
        /// Whether every accepted connection keeps the request armed.
        multishot: bool,
    },
    /// Complete a non-blocking connect and report its socket error.
    Connect {
        /// Guest sockaddr bytes, already translated.
        addr: Vec<u8>,
    },
    /// Send a datagram or stream segment.
    Send {
        /// The bytes to send.
        data: Vec<u8>,
        /// Optional destination address.
        addr: Option<Vec<u8>>,
        /// `MSG_*` flags.
        flags: i32,
    },
    /// Receive into the guest buffers, accumulating under `MSG_WAITALL`.
    Recv {
        /// Destination buffers.
        bufs: Vec<(u64, u32)>,
        /// `MSG_*` flags.
        flags: i32,
        /// Bytes accumulated across retries.
        data: Vec<u8>,
        /// Output metadata for a `recvmsg` completion.
        meta: RecvMeta,
    },
    /// A timeout waiting on the guest clock.
    Timeout {
        /// Absolute guest-monotonic deadline.
        deadline: u128,
        /// Ring completion counter when the timeout was armed.
        base: u64,
        /// Number of completions that satisfy the timeout (0 means a plain timer).
        count: u32,
        /// `IORING_TIMEOUT_*` flags.
        flags: u32,
    },
}

impl PendingOp {
    /// Whether the wait for this operation is for writability.
    pub fn waits_for_write(&self) -> bool {
        match &self.op {
            PendingOpKind::Write { .. } => true,
            PendingOpKind::Send { .. } | PendingOpKind::Connect { .. } => true,
            PendingOpKind::Poll { events } => events & 0x4 != 0 && events & (0x1 | 0x40 | 0x2) == 0,
            PendingOpKind::Read { .. }
            | PendingOpKind::Accept { .. }
            | PendingOpKind::Recv { .. }
            | PendingOpKind::Timeout { .. } => false,
        }
    }

    /// The earliest deadline this operation waits for, including its linked timeout.
    pub fn deadline(&self) -> Option<u128> {
        let own = match &self.op {
            PendingOpKind::Timeout { deadline, .. } => Some(*deadline),
            _ => None,
        };
        let linked = self.link.as_ref().map(|link| link.deadline);
        match (own, linked) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (deadline, None) | (None, deadline) => deadline,
        }
    }
}

/// One validated submission, ready to run once.
#[derive(Clone, Debug)]
pub enum PreparedOp {
    /// A no-op.
    Nop,
    /// Read into one or more guest buffers.
    Read {
        /// Destination buffers.
        bufs: Vec<(u64, u32)>,
        /// File offset, or `u64::MAX` for the current position.
        off: u64,
        /// `RWF_NOWAIT`: report `-EAGAIN` instead of waiting.
        nowait: bool,
    },
    /// Write bytes gathered at submission time.
    Write {
        /// The bytes to write.
        data: Vec<u8>,
        /// File offset, or `u64::MAX`.
        off: u64,
        /// `RWF_NOWAIT`.
        nowait: bool,
    },
    /// Flush a descriptor.
    Fsync {
        /// Use `fdatasync` rather than `fsync`.
        datasync: bool,
    },
    /// Poll for readiness once.
    Poll {
        /// The requested `EPOLL*` mask.
        events: u32,
    },
    /// Accept one or more queued connections.
    Accept {
        /// Guest sockaddr buffer, or 0.
        addr: u64,
        /// Guest `socklen_t` pointer, or 0.
        addr_len_at: u64,
        /// Capacity read from `addr_len_at`.
        addr_cap: u32,
        /// `accept4(2)` flags.
        flags: i32,
        /// Whether every accepted connection keeps the request armed.
        multishot: bool,
    },
    /// Finish a non-blocking connect.
    Connect {
        /// Guest sockaddr bytes.
        addr: Vec<u8>,
    },
    /// Send bytes on a socket.
    Send {
        /// The bytes to send.
        data: Vec<u8>,
        /// Optional destination address.
        addr: Option<Vec<u8>>,
        /// `MSG_*` flags.
        flags: i32,
    },
    /// Receive from a socket.
    Recv {
        /// Destination buffers.
        bufs: Vec<(u64, u32)>,
        /// `MSG_*` flags.
        flags: i32,
        /// Bytes accumulated across retries.
        data: Vec<u8>,
        /// Output metadata for a `recvmsg` completion.
        meta: RecvMeta,
    },
    /// A timer checked against the guest clock.
    Timeout {
        /// Absolute guest-monotonic deadline.
        deadline: u128,
        /// Ring completion counter when the timeout was armed.
        base: u64,
        /// Number of completions that satisfy the timeout.
        count: u32,
        /// `IORING_TIMEOUT_*` flags.
        flags: u32,
    },
    /// Cancel queued requests.
    Cancel {
        /// Target `user_data`, or 0 with `CANCEL_ANY`.
        target: u64,
        /// `IORING_ASYNC_CANCEL_*` flags.
        flags: u32,
        /// Target descriptor for `CANCEL_FD`, resolved to a guest fd.
        fd: Option<i32>,
    },
    /// Remove queued timeouts.
    TimeoutRemove {
        /// Target timeout `user_data`, or 0 to remove every timeout.
        target: u64,
        /// `IORING_TIMEOUT_*` flags.
        flags: u32,
    },
}

impl PreparedOp {
    /// The retryable form of this operation, or `None` when it cannot wait.
    pub fn pending(&self) -> Option<PendingOpKind> {
        match self {
            PreparedOp::Read { bufs, off, nowait } => Some(PendingOpKind::Read {
                bufs: bufs.clone(),
                off: *off,
                nowait: *nowait,
            }),
            PreparedOp::Write { data, off, nowait } => Some(PendingOpKind::Write {
                data: data.clone(),
                off: *off,
                nowait: *nowait,
            }),
            PreparedOp::Poll { events } => Some(PendingOpKind::Poll { events: *events }),
            PreparedOp::Accept {
                addr,
                addr_len_at,
                addr_cap,
                flags,
                multishot,
            } => Some(PendingOpKind::Accept {
                addr: *addr,
                addr_len_at: *addr_len_at,
                addr_cap: *addr_cap,
                flags: *flags,
                multishot: *multishot,
            }),
            PreparedOp::Connect { addr } => Some(PendingOpKind::Connect { addr: addr.clone() }),
            PreparedOp::Send { data, addr, flags } => Some(PendingOpKind::Send {
                data: data.clone(),
                addr: addr.clone(),
                flags: *flags,
            }),
            PreparedOp::Recv {
                bufs,
                flags,
                data,
                meta,
            } => Some(PendingOpKind::Recv {
                bufs: bufs.clone(),
                flags: *flags,
                data: data.clone(),
                meta: meta.clone(),
            }),
            PreparedOp::Timeout {
                deadline,
                base,
                count,
                flags,
            } => Some(PendingOpKind::Timeout {
                deadline: *deadline,
                base: *base,
                count: *count,
                flags: *flags,
            }),
            PreparedOp::Nop
            | PreparedOp::Fsync { .. }
            | PreparedOp::Cancel { .. }
            | PreparedOp::TimeoutRemove { .. } => None,
        }
    }
}

impl PendingOpKind {
    /// The runnable form of a queued operation.
    pub fn prepared(&self) -> PreparedOp {
        match self {
            PendingOpKind::Read { bufs, off, nowait } => PreparedOp::Read {
                bufs: bufs.clone(),
                off: *off,
                nowait: *nowait,
            },
            PendingOpKind::Write { data, off, nowait } => PreparedOp::Write {
                data: data.clone(),
                off: *off,
                nowait: *nowait,
            },
            PendingOpKind::Poll { events } => PreparedOp::Poll { events: *events },
            PendingOpKind::Accept {
                addr,
                addr_len_at,
                addr_cap,
                flags,
                multishot,
            } => PreparedOp::Accept {
                addr: *addr,
                addr_len_at: *addr_len_at,
                addr_cap: *addr_cap,
                flags: *flags,
                multishot: *multishot,
            },
            PendingOpKind::Connect { addr } => PreparedOp::Connect { addr: addr.clone() },
            PendingOpKind::Send { data, addr, flags } => PreparedOp::Send {
                data: data.clone(),
                addr: addr.clone(),
                flags: *flags,
            },
            PendingOpKind::Recv {
                bufs,
                flags,
                data,
                meta,
            } => PreparedOp::Recv {
                bufs: bufs.clone(),
                flags: *flags,
                data: data.clone(),
                meta: meta.clone(),
            },
            PendingOpKind::Timeout {
                deadline,
                base,
                count,
                flags,
            } => PreparedOp::Timeout {
                deadline: *deadline,
                base: *base,
                count: *count,
                flags: *flags,
            },
        }
    }
}

/// The state behind an `io_uring_setup` descriptor.
#[derive(Clone, Debug)]
pub struct IoUring {
    /// The published ring geometry.
    pub layout: RingLayout,
    /// Guest base address of the SQ ring mapping.
    pub sq_ring: Option<u64>,
    /// Guest base address of the CQ ring mapping.
    pub cq_ring: Option<u64>,
    /// Guest base address of the SQE array mapping.
    pub sqes: Option<u64>,
    /// Registered files; `None` entries are sparse slots.
    pub registered: Vec<Option<RegisteredFile>>,
    /// Registered fixed buffers, as `(guest address, length)` pairs.
    pub buffers: Vec<(u64, u32)>,
    /// Operations still waiting for the descriptor to become ready, in submission order.
    pub pending: Vec<PendingOp>,
    /// Completions the CQ ring could not accept (`IORING_FEAT_NODROP`).
    pub overflow: VecDeque<Cqe>,
    /// Completions posted since the ring was created, including overflowed ones.
    ///
    /// A counted `IORING_OP_TIMEOUT` is satisfied by this many new completions, so the count
    /// survives CQ reaping and overflow replay.
    pub posted: u64,
}

impl IoUring {
    /// A fresh ring with no mappings, registrations or pending work.
    pub fn new(layout: RingLayout) -> IoUring {
        IoUring {
            layout,
            sq_ring: None,
            cq_ring: None,
            sqes: None,
            registered: Vec::new(),
            buffers: Vec::new(),
            pending: Vec::new(),
            overflow: VecDeque::new(),
            posted: 0,
        }
    }

    /// The guest base address of one mapping, if the guest mapped it.
    pub fn base(&self, region: Mapping) -> Option<u64> {
        match region {
            Mapping::SqRing => self.sq_ring,
            Mapping::CqRing => self.cq_ring,
            Mapping::Sqes => self.sqes,
        }
    }

    /// Record the guest base address of a mapping.
    pub fn set_base(&mut self, region: Mapping, addr: u64) {
        match region {
            Mapping::SqRing => self.sq_ring = Some(addr),
            Mapping::CqRing => self.cq_ring = Some(addr),
            Mapping::Sqes => self.sqes = Some(addr),
        }
    }

    /// Queue one completion the CQ ring had no room for.
    ///
    /// Returns whether the completion was kept. The queue is capped at `MAX_OVERFLOW` so a
    /// guest that never reaps cannot grow it without bound; the caller counts the loss in the
    /// public `cq.overflow` field either way.
    pub fn push_overflow(&mut self, cqe: Cqe) -> bool {
        if self.overflow.len() >= MAX_OVERFLOW {
            return false;
        }
        self.overflow.push_back(cqe);
        true
    }
}

/// The stable tag a serialized ring carries in [`Object::encode`](crate::vfs::Object::encode).
pub const SERIAL_TAG: u8 = 6;

/// Build a fresh ring from the geometry carried by a serialized object.
///
/// A carrier could name a completion ring smaller than the submission ring, which the kernel
/// layout never allows; such a request falls back to the default completion size.
pub fn from_serialized(entries: u32, cq_entries: u32, features: u32) -> IoUring {
    let cq_entries = if cq_entries < entries { 0 } else { cq_entries };
    let mut layout = RingLayout::new(entries, cq_entries);
    layout.features = features;
    IoUring::new(layout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_the_kernel_offsets() {
        let layout = RingLayout::new(8, 0);
        assert_eq!(layout.sq_entries, 8);
        assert_eq!(layout.cq_entries, 16);
        assert_eq!(layout.sq_off.array, 320);
        assert_eq!(layout.cq_off.cqes, 64);
        assert_eq!(layout.sq_ring_size(), 352);
        assert_eq!(layout.cq_ring_size(), 320);
        assert_eq!(layout.sqes_size(), 512);

        let one = RingLayout::new(1, 0);
        assert_eq!((one.sq_entries, one.cq_entries), (1, 2));
        assert_eq!(one.sq_off.array, 128);

        let three = RingLayout::new(3, 0);
        assert_eq!((three.sq_entries, three.cq_entries), (4, 8));
        assert_eq!(three.sq_off.array, 192);

        let big = RingLayout::new(64, 0);
        assert_eq!(big.sq_off.array, 2112);
    }

    #[test]
    fn params_bytes_publish_every_offset() {
        let layout = RingLayout::new(8, 0);
        let bytes = layout.params_bytes();
        let at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        assert_eq!(at(0), 8);
        assert_eq!(at(4), 16);
        assert_eq!(at(8), 0);
        assert_eq!(at(20), FEATURES);
        assert_eq!(at(40), 0);
        assert_eq!(at(44), 4);
        assert_eq!(at(48), 16);
        assert_eq!(at(52), 24);
        assert_eq!(at(64), 320);
        assert_eq!(at(80), 8);
        assert_eq!(at(84), 12);
        assert_eq!(at(88), 20);
        assert_eq!(at(92), 28);
        assert_eq!(at(96), 44);
        assert_eq!(at(100), 64);
        assert_eq!(at(104), 40);
    }

    #[test]
    fn sqe_fields_are_parsed_at_the_uapi_offsets() {
        let mut bytes = [0u8; 64];
        bytes[0] = OP_READ;
        bytes[1] = SQE_FIXED_FILE | SQE_CQE_SKIP_SUCCESS;
        bytes[4..8].copy_from_slice(&7i32.to_le_bytes());
        bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        bytes[16..24].copy_from_slice(&0x1234_5678u64.to_le_bytes());
        bytes[24..28].copy_from_slice(&4096u32.to_le_bytes());
        bytes[28..32].copy_from_slice(&RWF_NOWAIT.to_le_bytes());
        bytes[32..40].copy_from_slice(&0xdead_beefu64.to_le_bytes());
        bytes[44..48].copy_from_slice(&3u32.to_le_bytes());
        let sqe = Sqe::parse(&bytes);
        assert_eq!(sqe.opcode, OP_READ);
        assert!(sqe.fixed_file());
        assert!(sqe.skip_success());
        assert_eq!(sqe.fd, 7);
        assert_eq!(sqe.off, u64::MAX);
        assert_eq!(sqe.addr, 0x1234_5678);
        assert_eq!(sqe.len, 4096);
        assert_eq!(sqe.op_flags, RWF_NOWAIT);
        assert_eq!(sqe.user_data, 0xdead_beef);
        assert_eq!(sqe.file_index, 3);
    }

    #[test]
    fn cqe_is_sixteen_bytes_with_the_result_sign_preserved() {
        let bytes = Cqe {
            user_data: 0x0102_0304_0506_0708,
            res: -11,
            flags: 0,
        }
        .to_bytes();
        assert_eq!(bytes.len(), 16);
        assert_eq!(i32::from_le_bytes(bytes[8..12].try_into().unwrap()), -11);
        assert_eq!(
            u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            0x0102_0304_0506_0708
        );
    }

    #[test]
    fn poll_direction_follows_the_requested_bits() {
        let read = PendingOp {
            user_data: 0,
            skip_success: false,
            fixed: None,
            guest_fd: 0,
            op: PendingOpKind::Poll { events: 1 },
            link: None,
        };
        assert!(!read.waits_for_write());
        let write = PendingOp {
            op: PendingOpKind::Poll { events: 4 },
            ..read.clone()
        };
        assert!(write.waits_for_write());
        let both = PendingOp {
            op: PendingOpKind::Poll { events: 5 },
            ..read.clone()
        };
        assert!(!both.waits_for_write());
    }
}
