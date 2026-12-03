//! Guest threads: the clone ABI, per-thread state and the cooperative scheduler.
//!
//! Linux-user mode models a thread group as a [`ThreadTable`] of [`Thread`] records that all
//! share the process address space. The runner owns the currently executing thread's
//! [`CpuState`] (copied out of the table) and writes it back at every scheduling safe point,
//! so a context switch costs one `CpuState` copy plus the per-thread syscall fields that
//! [`ProcessState`](crate::syscall::ProcessState) swaps in and out.
//!
//! Scheduling is cooperative round-robin: a switch is decided at a syscall return and after a
//! small instruction quantum, never in the middle of an instruction. A thread blocked in
//! `futex(FUTEX_WAIT)`, `nanosleep` or `clock_nanosleep` is skipped until it is woken, its
//! deadline expires or a deliverable signal interrupts it. When nothing can run and some waiter
//! has a deadline, the scheduler advances the guest clock to the earliest deadline instead of
//! sleeping, which makes timed waits deterministic and fast in tests; a real kernel would sleep
//! for the same interval and observe the same `-ETIMEDOUT`, `-EINTR` or successful return.
//!
//! Job-control stops are process-wide. A runnable thread becomes [`ThreadStatus::Stopped`] when
//! its process receives `SIGSTOP`/`SIGTSTP`/`SIGTTIN`/`SIGTTOU`; a thread already blocked in a
//! futex, a sleep or a child wait keeps that state, because a stop suspends the process rather
//! than interrupting its syscalls. `SIGCONT` makes the stopped threads runnable again and the
//! waiter is resumed exactly where it was.
//!
//! # Clone ABI
//!
//! `clone(flags, stack, parent_tid, tls, child_tid)` on arm64 follows the kernel contract:
//!
//! * the child returns from the `svc` with `x0 = 0` and the parent with the new tid;
//! * every other register is inherited, so libc's `__clone` wrapper can pop its function
//!   pointer and argument from the new stack;
//! * `stack` becomes the child's `sp` (a NULL stack keeps the parent's `sp`);
//! * `CLONE_SETTLS` writes `tls` to `TPIDR_EL0`, otherwise the child inherits it;
//! * `CLONE_PARENT_SETTID` and `CLONE_CHILD_SETTID` store the tid at `parent_tid`/`child_tid`;
//! * `CLONE_CHILD_CLEARTID` records `child_tid` as the child's clear-child-tid address.
//!
//! `clone3` is accepted for the same flag set. Its `stack`/`stack_size` pair names the base and
//! the size of the child stack, so the child's `sp` is `stack + stack_size` as in the kernel.
//!
//! # Deliberate limits
//!
//! * `clone` without `CLONE_VM` (the fork-like cases, including busybox `sh` pipelines) is
//!   intercepted by the runner and becomes a new process. In the T1/T2 CLI dispatchers, which
//!   schedule threads but have no process table, it is refused with `ENOSYS`; use T0 for fork
//!   and shell pipelines.
//! * Namespace, pidfd, vfork and clone ptrace flags are refused; there is no parent/child
//!   relationship to report and no way to attach.
//! * `set_robust_list`/`get_robust_list` are implemented and a thread exit walks the list: a
//!   dying owner marks `FUTEX_OWNER_DIED` and wakes a waiter, and a PI entry hands the lock
//!   word to the first queued PI waiter. This is what glibc robust mutexes need.

use rox_state::CpuState;

use crate::host;
use crate::signal::{self, AltStack, ThreadSignals};

/// `clone` flag: share the address space. Required for a thread; refused without it.
pub const CLONE_VM: u64 = 0x0000_0100;
/// `clone` flag: share the current working directory (accepted, always shared).
pub const CLONE_FS: u64 = 0x0000_0200;
/// `clone` flag: share the descriptor table (accepted, always shared).
pub const CLONE_FILES: u64 = 0x0000_0400;
/// `clone` flag: share signal dispositions (always shared here; required by `CLONE_THREAD`).
pub const CLONE_SIGHAND: u64 = 0x0000_0800;
/// `clone` flag: allocate a pidfd (refused: no pidfd support).
pub const CLONE_PIDFD: u64 = 0x0000_1000;
/// `clone` flag: let a debugger trace the child (refused).
pub const CLONE_PTRACE: u64 = 0x0000_2000;
/// `clone` flag: suspend the parent until the child execs (refused: no exec).
pub const CLONE_VFORK: u64 = 0x0000_4000;
/// `clone` flag: make the child a sibling rather than a child (refused).
pub const CLONE_PARENT: u64 = 0x0000_8000;
/// `clone` flag: put the child in the same thread group.
pub const CLONE_THREAD: u64 = 0x0001_0000;
/// `clone` flag: new mount namespace (refused).
pub const CLONE_NEWNS: u64 = 0x0002_0000;
/// `clone` flag: share System V semaphore undo lists (accepted, always shared).
pub const CLONE_SYSVSEM: u64 = 0x0004_0000;
/// `clone` flag: set `TPIDR_EL0` from the `tls` argument.
pub const CLONE_SETTLS: u64 = 0x0008_0000;
/// `clone` flag: store the child tid at `parent_tid` before returning.
pub const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
/// `clone` flag: clear `child_tid` and futex-wake it when the child exits.
pub const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
/// `clone` flag: historical no-op, accepted and ignored as by the kernel.
pub const CLONE_DETACHED: u64 = 0x0040_0000;
/// `clone` flag: never trace the child (refused).
pub const CLONE_UNTRACED: u64 = 0x0080_0000;
/// `clone` flag: store the child tid at `child_tid` in the child.
pub const CLONE_CHILD_SETTID: u64 = 0x0100_0000;
/// `clone` flag: new cgroup namespace (refused).
pub const CLONE_NEWCGROUP: u64 = 0x0200_0000;
/// `clone` flag: new UTS namespace (refused).
pub const CLONE_NEWUTS: u64 = 0x0400_0000;
/// `clone` flag: new IPC namespace (refused).
pub const CLONE_NEWIPC: u64 = 0x0800_0000;
/// `clone` flag: new user namespace (refused).
pub const CLONE_NEWUSER: u64 = 0x1000_0000;
/// `clone` flag: new pid namespace (refused).
pub const CLONE_NEWPID: u64 = 0x2000_0000;
/// `clone` flag: new network namespace (refused).
pub const CLONE_NEWNET: u64 = 0x4000_0000;
/// `clone` flag: share the I/O context (refused).
pub const CLONE_IO: u64 = 0x8000_0000;

/// Every namespace-creating flag; refused with `EINVAL`, as the kernel does for an
/// unprivileged caller that does not name one of them.
pub const CLONE_NAMESPACES: u64 = CLONE_NEWNS
    | CLONE_NEWCGROUP
    | CLONE_NEWUTS
    | CLONE_NEWIPC
    | CLONE_NEWUSER
    | CLONE_NEWPID
    | CLONE_NEWNET;

/// The flags a thread creation may carry.
pub const CLONE_THREAD_FLAGS: u64 = CLONE_VM
    | CLONE_FS
    | CLONE_FILES
    | CLONE_SIGHAND
    | CLONE_THREAD
    | CLONE_SYSVSEM
    | CLONE_SETTLS
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID
    | CLONE_CHILD_SETTID
    | CLONE_DETACHED;

/// The flags a fork-like `clone` may carry.
///
/// `CLONE_VM` is absent (or present only together with `CLONE_VFORK`, which the runner turns
/// into a fork with a suspended parent). `CLONE_SIGHAND` without `CLONE_VM` and
/// `CLONE_THREAD` are rejected by the kernel and by this validation.
pub const CLONE_FORK_FLAGS: u64 = CLONE_FS
    | CLONE_FILES
    | CLONE_SYSVSEM
    | CLONE_SETTLS
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID
    | CLONE_CHILD_SETTID
    | CLONE_DETACHED
    | CLONE_VFORK;

/// The futex bitset that matches every waiter (`FUTEX_BITSET_MATCH_ANY`).
pub const FUTEX_BITSET_MATCH_ANY: u32 = 0xffff_ffff;

/// `sizeof(struct robust_list_head)` for the 64-bit ABI: `list.next`, `futex_offset` and
/// `list_op_pending`.
pub const ROBUST_LIST_HEAD_SIZE: u64 = 24;
/// The kernel's bound on a single robust-list walk (`ROBUST_LIST_LIMIT`).
pub const ROBUST_LIST_LIMIT: usize = 2048;

/// Validate a `clone`/`clone3` flag word for the contained thread model.
///
/// Returns `EINVAL` for flags the kernel itself rejects and `ENOSYS` for well-formed requests
/// this emulator cannot honour (fork-like clones, pidfds, vfork).
pub fn validate_clone_flags(flags: u64) -> Result<(), i32> {
    if flags & CLONE_NAMESPACES != 0 {
        return Err(host::EINVAL);
    }
    if flags & CLONE_THREAD != 0 && flags & CLONE_SIGHAND == 0 {
        return Err(host::EINVAL);
    }
    if flags & CLONE_SIGHAND != 0 && flags & CLONE_VM == 0 {
        return Err(host::EINVAL);
    }
    if flags & (CLONE_PTRACE | CLONE_UNTRACED | CLONE_IO) != 0 {
        return Err(host::EINVAL);
    }
    if flags & CLONE_VM == 0 {
        // A fork-like clone needs a second address space and a wait4 parent/child
        // relationship; neither exists, so say so instead of silently aliasing memory.
        return Err(host::ENOSYS);
    }
    if flags & (CLONE_PIDFD | CLONE_VFORK | CLONE_PARENT) != 0 {
        return Err(host::ENOSYS);
    }
    if flags & !CLONE_THREAD_FLAGS != 0 {
        return Err(host::EINVAL);
    }
    Ok(())
}

/// Validate a fork-like `clone` flag word.
///
/// A fork-like clone carries no `CLONE_VM` (or carries it only with `CLONE_VFORK`, which is
/// how libc spells `vfork`). Namespaces, clone ptrace flags and an attempt to create a thread without
/// sharing memory are rejected as `EINVAL`, like the kernel; a pidfd or `CLONE_PARENT` is a
/// well-formed request this model cannot honour and reports `ENOSYS`.
pub fn validate_fork_flags(flags: u64) -> Result<(), i32> {
    if flags & CLONE_NAMESPACES != 0 {
        return Err(host::EINVAL);
    }
    if flags & (CLONE_THREAD | CLONE_SIGHAND) != 0 {
        return Err(host::EINVAL);
    }
    if flags & (CLONE_PTRACE | CLONE_UNTRACED | CLONE_IO) != 0 {
        return Err(host::EINVAL);
    }
    if flags & (CLONE_PIDFD | CLONE_PARENT) != 0 {
        return Err(host::ENOSYS);
    }
    // CLONE_VM is carried by the vfork spelling of a fork (glibc passes
    // CLONE_VM|CLONE_VFORK|SIGCHLD), so it is allowed here and rejected below when it appears
    // without CLONE_VFORK.
    if flags & !(CLONE_FORK_FLAGS | CLONE_VM) != 0 {
        return Err(host::EINVAL);
    }
    if flags & CLONE_VM != 0 && flags & CLONE_VFORK == 0 {
        return Err(host::EINVAL);
    }
    Ok(())
}

/// Why a thread is not running.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThreadStatus {
    /// Ready to execute (or currently executing).
    Runnable,
    /// Blocked in `futex(FUTEX_WAIT)`. The SVC has not returned yet.
    Futex(FutexWait),
    /// Blocked in `nanosleep` or `clock_nanosleep`. The SVC has not returned yet.
    Sleep(SleepWait),
    /// Blocked in `wait4`/`waitid`, or a `vfork` parent waiting for its child.
    WaitChild(WaitChild),
    /// A host read or write would have blocked the whole emulator, so the thread yielded and
    /// has to re-execute its `svc` once another guest process (or thread) made progress.
    Retry,
    /// Stopped by job control together with its whole process. A runnable thread becomes
    /// stopped when the process receives `SIGSTOP`/`SIGTSTP`/`SIGTTIN`/`SIGTTOU` and is
    /// runnable again after `SIGCONT`; a thread that was already blocked in a futex, a sleep
    /// or a child wait keeps that blocked state and simply is not scheduled while the process
    /// is stopped.
    Stopped {
        /// The stop signal that stopped the process.
        signal: i32,
    },
    /// The thread called `exit` and its record is kept until the process ends.
    Exited,
}

/// What a completed child wait still has to write into guest memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WaitKind {
    /// `wait4(2)`: write the status word at `status_addr` and the rusage at `rusage_addr`
    /// (zero means no rusage was requested).
    Wait4 {
        /// Address of the `int` status, or zero.
        status_addr: u64,
        /// Address of the `struct rusage`, or zero.
        rusage_addr: u64,
    },
    /// `waitid(2)`: write a `siginfo_t` at `infop` and the rusage at `rusage_addr`.
    WaitId {
        /// Address of the `siginfo_t`.
        infop: u64,
        /// Address of the `struct rusage`, or zero.
        rusage_addr: u64,
    },
    /// The parent of a `vfork` child: resume with the child's pid once it execs or exits.
    Vfork,
}

/// One blocked wait for a child process.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WaitChild {
    /// The `wait4` pid selector: a specific child when positive, any child otherwise.
    pub spec: i32,
    /// The wait options. `WNOHANG` never blocks, so it is already handled before blocking.
    pub options: i32,
    /// What the caller asked the wait to report.
    pub kind: WaitKind,
}

/// A completed wait whose result still has to be written into the resuming process's memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WaitCompletion {
    /// The child that changed state.
    pub child: crate::process::ReapedChild,
    /// Where to write it.
    pub kind: WaitKind,
}

/// One blocked sleep.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SleepWait {
    /// Guest monotonic deadline of the sleep.
    pub deadline: u128,
    /// Guest address that receives the remaining time when a signal interrupts the sleep, or
    /// zero for none.
    pub rem_addr: u64,
    /// Whether the relative remaining time is written to `rem_addr` on interruption. An
    /// absolute `clock_nanosleep` leaves the rem pointer untouched, as Linux does.
    pub report_remaining: bool,
}

/// What kind of futex wait parked a thread.
///
/// Ordinary waits are hash-queue waiters that `FUTEX_WAKE` can resume directly. A
/// priority-inheritance waiter is owned by the kernel's rt-mutex state instead: only
/// `FUTEX_UNLOCK_PI` (or the robust-list handover at owner death) may transfer the lock to it.
/// A requeue wait is an ordinary wait that `FUTEX_CMP_REQUEUE_PI` can move onto a PI futex.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FutexWaitKind {
    /// `FUTEX_WAIT`, `FUTEX_WAIT_BITSET` or `futex_waitv(2)`.
    Normal,
    /// `FUTEX_LOCK_PI`/`FUTEX_LOCK_PI2`: owns a place on the PI wait queue for `uaddr`.
    PiLock,
    /// `FUTEX_WAIT_REQUEUE_PI`: waits on `uaddr` until requeued onto `target`.
    PiRequeue {
        /// The PI futex the caller pre-registered for the requeue.
        target: u64,
    },
}

/// One blocked futex wait.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FutexWait {
    /// The word the thread is waiting on.
    ///
    /// A `futex_waitv(2)` wait registers the sentinel address 0 here and keeps the real word
    /// list in [`Thread::waitv`]; a wake on any listed word resumes that call with its index.
    pub uaddr: u64,
    /// Deterministic deadline in nanoseconds on the futex clock, or `None` for no timeout.
    pub deadline: Option<u128>,
    /// The `FUTEX_WAIT_BITSET` bitset; `FUTEX_BITSET_MATCH_ANY` for a plain wait.
    pub bitset: u32,
    /// Whether this is an ordinary, PI-lock or requeue-PI wait.
    pub kind: FutexWaitKind,
}

/// The per-thread fields that [`ProcessState`](crate::syscall::ProcessState) swaps in and out.
///
/// A thread has its own tid, clear-child-tid address, robust list, name, SVE configuration and
/// signal mask/pending set/alternate stack. Everything else in `ProcessState` (the pid, the
/// credentials, the sysroot, the dispositions and the process timer) is shared by the group.
#[derive(Clone, Debug, Default)]
pub struct ThreadContext {
    /// Guest thread id, as `gettid` reports it.
    pub tid: u32,
    /// Address cleared to zero when the thread exits (`CLONE_CHILD_CLEARTID`).
    pub clear_child_tid: u64,
    /// Address passed to `set_robust_list`.
    pub robust_list: u64,
    /// Registered `struct rseq` address, 0 when this thread has none.
    pub rseq: u64,
    /// Length in bytes of the registered `struct rseq`.
    pub rseq_len: u32,
    /// Restartable-sequence signature word the thread registered.
    pub rseq_sig: u32,
    /// `PR_SET_NAME`/`PR_GET_NAME` buffer, NUL padded.
    pub name: [u8; 16],
    /// The SVE vector length reported to the guest, in bytes.
    pub sve_vl: u16,
    /// Whether `PR_SVE_VL_INHERIT` is set in this thread's SVE configuration.
    pub sve_vl_inherit: bool,
    /// A `PR_SVE_SET_VL_ONEXEC` configuration waiting for an `execve`.
    pub sve_vl_pending: Option<(u16, bool)>,
    /// The SME streaming vector length reported to the guest, in bytes.
    pub sme_vl: u16,
    /// Whether `PR_SVE_VL_INHERIT` is set in this thread's SME configuration.
    pub sme_vl_inherit: bool,
    /// A `PR_SME_SET_VL_ONEXEC` configuration waiting for an `execve`.
    pub sme_vl_pending: Option<(u16, bool)>,
    /// Blocked mask, queued signals and the alternate stack.
    pub signals: ThreadSignals,
    /// Set by `rt_sigreturn`; the next signal checkpoint restores the frame at the guest sp.
    pub pending_sigreturn: bool,
}

/// A host descriptor operation a yielded guest thread is waiting to become ready.
///
/// The syscall layer records this when a cooperative `read`/`write`/`accept` would have
/// blocked, so a dispatcher can park the thread and poll the descriptor instead of spinning on
/// `EAGAIN`. A thread woken by readiness re-executes the `svc`; the descriptor is resolved
/// through the guest table again, which keeps a close/dup by another thread from turning a stale
/// host number into a wait on an unrelated descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoWait {
    /// Guest descriptor the syscall names.
    pub guest_fd: i32,
    /// Host descriptor it mapped to when the call yielded.
    pub host_fd: i32,
    /// True for a write that needs `POLLOUT`; false for a read that needs `POLLIN`.
    pub write: bool,
    /// Explicit poll(2) event bits for a `poll`/`select`/`epoll` wait, or 0 to derive them
    /// from `write`.
    pub events: i16,
    /// Absolute guest-monotonic deadline of a socket timeout, or `None` for an unbounded wait.
    ///
    /// SO_RCVTIMEO/SO_SNDTIMEO are enforced by the syscall layer once a cooperative attempt has
    /// switched the descriptor to non-blocking, because the host no longer performs the timed
    /// wait. The scheduler treats this deadline like any other blocked-wait deadline, so the
    /// guest clock reaches it deterministically instead of waiting in real time.
    pub deadline: Option<u128>,
}

impl IoWait {
    /// The poll(2) events that make this wait ready.
    pub fn poll_events(&self) -> i16 {
        if self.events != 0 {
            self.events
        } else if self.write {
            host::POLLOUT
        } else {
            host::POLLIN
        }
    }
}

/// A cooperative MSG_WAITALL receive that ran out of data before the request was satisfied.
///
/// The host descriptor is switched to non-blocking for a cooperative receive, so a stream read
/// that asks for more bytes than are queued returns a short count. The syscall layer accumulates
/// the bytes here across the retries (they are written to guest memory only when the receive
/// completes) so MSG_WAITALL keeps the kernel's "full request or EOF" contract even though the
/// scheduler, not the host, performs the wait.
#[derive(Clone, Debug, Default)]
pub struct RecvProgress {
    /// Fingerprint of the receive arguments, so a re-executed svc resumes the same operation.
    pub key: u64,
    /// Guest descriptor the operation names.
    pub guest_fd: i32,
    /// Host descriptor it maps to.
    pub host_fd: i32,
    /// Bytes the operation still wants.
    pub want: usize,
    /// Bytes received so far, not yet written to guest memory.
    pub data: Vec<u8>,
    /// Raw source sockaddr of the last received segment.
    pub source: Vec<u8>,
    /// Its length as the kernel reported it.
    pub source_len: u32,
    /// Raw host ancillary data of the first segment that carried any.
    pub control: Vec<u8>,
    /// Output MSG_* flags accumulated across the segments.
    pub flags: i32,
}

/// The scheduler's record for one guest thread.
#[derive(Clone, Debug)]
pub struct Thread {
    /// Guest thread id.
    pub tid: u32,
    /// Architectural state while the thread is not the running one.
    pub cpu: CpuState,
    /// What the thread is doing.
    pub status: ThreadStatus,
    /// The per-thread syscall fields.
    pub context: ThreadContext,
    /// The `x0` value a blocked syscall returns when the thread is resumed.
    pub resume_value: Option<i64>,
    /// The result of a completed child wait, written when the thread resumes.
    pub pending_wait: Option<WaitCompletion>,
    /// A timespec to write when the thread resumes, used to report the remaining time of an
    /// interrupted sleep. The initial thread starts with none.
    pub pending_timespec: Option<(u64, u128)>,
    /// Whether the retry this thread was woken for may block the host.
    ///
    /// Only set when every yielded I/O thread was already retried without blocking, so no guest
    /// can produce the data the thread is waiting for.
    pub blocking_io: bool,
    /// What host descriptor a `ThreadStatus::Retry` thread is waiting on, when the yield came
    /// from a single-descriptor `read`/`write`/`accept` rather than from an emulated object
    /// such as a signalfd.
    pub io_wait: Option<IoWait>,
    /// Further descriptors of a multi-descriptor wait (`poll`, `select`, `epoll_wait`): any
    /// of them, or `io_wait`, becoming ready wakes the thread. Only meaningful while `io_wait`
    /// is set; [`ThreadTable::set_current_io_wait`] clears it.
    pub io_wait_more: Vec<IoWait>,
    /// Signals whose arrival wakes this thread's `Retry` (an `rt_sigtimedwait` set, which the
    /// thread keeps blocked, so the ordinary unblocked-signal wakeups do not see it).
    pub sigwait_set: u64,
    /// Absolute deadline of the socket operation this thread is retrying.
    ///
    /// It outlives `io_wait` so the retried syscall can tell that its SO_RCVTIMEO/SO_SNDTIMEO
    /// elapsed and report EAGAIN; the syscall layer consumes it when the operation completes.
    pub io_deadline: Option<u128>,
    /// Partial data of a cooperative MSG_WAITALL receive.
    pub recv_progress: Option<RecvProgress>,
    /// Whether the parked wait is one Linux never restarts after a signal handler (`poll`,
    /// `select`, `epoll_wait`): any deliverable signal ends it with `EINTR`, whatever the
    /// handler's SA_RESTART.
    pub io_eintr: bool,
    /// Whether a deliverable signal ended the parked I/O wait, so the resumed syscall reports
    /// `EINTR` instead of retrying.
    pub io_interrupted: bool,
    /// The word list a `futex_waitv(2)` call parked this thread on.
    ///
    /// A `futex_waitv` wait is registered in the ordinary futex status (so the shared timeout,
    /// signal and wake paths keep working) with the sentinel `uaddr` 0; the addresses the
    /// thread actually waits on live here and the wake path reports the index of the word that
    /// was woken. A plain futex wait leaves this `None`.
    pub waitv: Option<Box<[u64]>>,
    /// The expected word of a futex wait that another *process* may end.
    ///
    /// A futex without `FUTEX_PRIVATE_FLAG` on a `MAP_SHARED` (or System V) page can be woken
    /// by a different guest process, whose wake never reaches this thread table. The scheduler
    /// therefore watches such a waiter: it wakes it when the word no longer holds this value,
    /// when the host kernel reports a wake on the identity-mapped word, or (as a liveness
    /// backstop allowed by the futex contract) spuriously after an idle slice. Only meaningful
    /// while `status` is a [`FutexWaitKind::Normal`] futex wait.
    pub shared_futex: Option<u32>,
    /// The code passed to `exit` once the thread has exited.
    pub exit_code: i32,
}

impl Thread {
    /// A runnable thread with `cpu` and `context`.
    pub fn new(tid: u32, cpu: CpuState, context: ThreadContext) -> Self {
        Thread {
            tid,
            cpu,
            status: ThreadStatus::Runnable,
            context,
            resume_value: None,
            pending_wait: None,
            pending_timespec: None,
            blocking_io: false,
            io_wait: None,
            io_wait_more: Vec::new(),
            sigwait_set: 0,
            io_deadline: None,
            recv_progress: None,
            io_interrupted: false,
            io_eintr: false,
            waitv: None,
            shared_futex: None,
            exit_code: 0,
        }
    }

    /// Whether the thread can be scheduled.
    pub fn is_runnable(&self) -> bool {
        matches!(self.status, ThreadStatus::Runnable)
    }
}

/// Every thread in one guest process, and the scheduler's cursor.
#[derive(Clone, Debug, Default)]
pub struct ThreadTable {
    threads: Vec<Thread>,
    current: usize,
    next_tid: u32,
    active: bool,
    last_exit: Option<i32>,
    /// The tid the next [ThreadTable::allocate_tid] hands out ([ThreadTable::force_next_tid]).
    forced_tid: Option<u32>,
    /// Indices of exited threads' records, which [ThreadTable::spawn] reuses: a process that
    /// creates and joins threads for its whole life keeps a table the size of its largest
    /// number of live threads, not one record (a `CpuState` each) per thread it ever had.
    free: Vec<usize>,
    /// Threads ever created in this table, the initial one included.
    created: u64,
}

impl ThreadTable {
    /// An inactive table: no thread installed, so `clone` is `ENOSYS`.
    pub fn new() -> Self {
        ThreadTable::default()
    }

    /// Whether the runner installed its initial thread.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Install the initial thread of a run.
    ///
    /// `context` is normally built by [`ProcessState`](crate::syscall::ProcessState) from its
    /// live fields, so a later [`ThreadTable::current`] reports them unchanged.
    pub fn install(&mut self, tid: u32, cpu: CpuState, context: ThreadContext) {
        self.threads.clear();
        self.threads.push(Thread::new(tid, cpu, context));
        self.current = 0;
        self.next_tid = tid.wrapping_add(1).max(1);
        self.active = true;
        self.last_exit = None;
        self.free.clear();
        self.created = 1;
    }

    /// The number of threads ever created, the initial one included. [ThreadTable::len] does
    /// not count them: an exited thread's record is reused.
    pub fn created(&self) -> u64 {
        self.created
    }

    /// The number of thread records, including exited ones: the largest number of threads
    /// that were alive at once, since an exited thread's record is reused.
    pub fn len(&self) -> usize {
        self.threads.len()
    }

    /// Whether the table has no records.
    pub fn is_empty(&self) -> bool {
        self.threads.is_empty()
    }

    /// The live (not exited) thread count.
    pub fn live(&self) -> usize {
        self.threads
            .iter()
            .filter(|thread| !matches!(thread.status, ThreadStatus::Exited))
            .count()
    }

    /// The live thread ids, in table order.
    pub fn live_tids(&self) -> Vec<u32> {
        self.threads
            .iter()
            .filter(|thread| !matches!(thread.status, ThreadStatus::Exited))
            .map(|thread| thread.tid)
            .collect()
    }

    /// The live thread ids and their PR_SET_NAME buffers.
    pub fn live_thread_names(&self) -> Vec<(u32, [u8; 16])> {
        self.threads
            .iter()
            .filter(|thread| !matches!(thread.status, ThreadStatus::Exited))
            .map(|thread| (thread.tid, thread.context.name))
            .collect()
    }

    /// Whether a wait could ever be woken: another live thread exists.
    pub fn can_block(&self) -> bool {
        self.live() > 1
    }

    /// Index of the running thread.
    pub fn current_index(&self) -> usize {
        self.current
    }

    /// The running thread's record.
    pub fn current(&self) -> &Thread {
        &self.threads[self.current]
    }

    /// The running thread's record, mutably.
    pub fn current_mut(&mut self) -> &mut Thread {
        &mut self.threads[self.current]
    }

    /// Every thread record, including exited ones, in thread-group order.
    ///
    /// A core dump uses this to snapshot the live threads: the thread group order puts the
    /// initial thread first, matching the kernel's note order.
    pub fn records(&self) -> &[Thread] {
        &self.threads
    }

    /// The running thread's CPU state.
    pub fn current_cpu(&self) -> CpuState {
        self.threads[self.current].cpu
    }

    /// Store the runner's live CPU state for the running thread.
    pub fn set_current_cpu(&mut self, cpu: CpuState) {
        self.threads[self.current].cpu = cpu;
    }

    /// Record by index.
    pub fn thread(&self, index: usize) -> &Thread {
        &self.threads[index]
    }

    /// Record by index, mutably.
    pub fn thread_mut(&mut self, index: usize) -> &mut Thread {
        &mut self.threads[index]
    }

    /// Index of the thread with this tid.
    pub fn find(&self, tid: u32) -> Option<usize> {
        self.threads.iter().position(|thread| thread.tid == tid)
    }

    /// Reserve a thread id.
    ///
    /// Tids come from a counter starting just above the initial thread's, so every thread of
    /// the group has a distinct, non-zero id.
    pub fn allocate_tid(&mut self) -> u32 {
        if let Some(tid) = self.forced_tid.take() {
            return tid;
        }
        let tid = self.next_tid.max(1);
        self.next_tid = tid.wrapping_add(1).max(1);
        tid
    }

    /// Make the next [ThreadTable::allocate_tid] return `tid`: the parallel runtime gives a
    /// guest thread the tid of the host thread that will run it. `None` withdraws it.
    pub fn force_next_tid(&mut self, tid: Option<u32>) {
        self.forced_tid = tid;
    }

    /// Add a thread record, in the place of an exited thread's when there is one.
    ///
    /// Indices of live threads never change. The running thread's record is never replaced,
    /// even when that thread has exited: the scheduler still saves its fields there when it
    /// switches away.
    pub fn spawn(&mut self, thread: Thread) {
        self.created += 1;
        let current = self.current;
        match self.free.iter().rposition(|&index| index != current) {
            Some(at) => {
                let index = self.free.swap_remove(at);
                debug_assert!(matches!(self.threads[index].status, ThreadStatus::Exited));
                self.threads[index] = thread;
            }
            None => self.threads.push(thread),
        }
    }

    /// Make `index` the running thread.
    pub fn set_current(&mut self, index: usize) {
        debug_assert!(index < self.threads.len());
        self.current = index;
    }

    /// Pick the next runnable thread, round-robin from the one after the current.
    ///
    /// The current thread is considered last, so a switch only happens when another thread can
    /// run. `None` means every thread is blocked or has exited.
    pub fn pick_next(&self) -> Option<usize> {
        let len = self.threads.len();
        if len == 0 {
            return None;
        }
        for offset in 1..=len {
            let index = (self.current + offset) % len;
            if self.threads[index].is_runnable() {
                return Some(index);
            }
        }
        None
    }

    /// Block the running thread on a futex.
    pub fn block_current(&mut self, uaddr: u64, deadline: Option<u128>, bitset: u32) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::Futex(FutexWait {
            uaddr,
            deadline,
            bitset,
            kind: FutexWaitKind::Normal,
        });
        thread.waitv = None;
        thread.shared_futex = None;
        thread.resume_value = None;
    }

    /// Block the running thread on a futex word that another process may wake.
    ///
    /// `expected` is the value the wait compared against; see [`Thread::shared_futex`].
    pub fn block_current_shared(
        &mut self,
        uaddr: u64,
        deadline: Option<u128>,
        bitset: u32,
        expected: u32,
    ) {
        self.block_current(uaddr, deadline, bitset);
        self.threads[self.current].shared_futex = Some(expected);
    }

    /// The expected value of thread `thread`'s cross-process futex wait, if it is in one.
    fn shared_wait(thread: &Thread) -> Option<(u64, u32)> {
        match (thread.status, thread.shared_futex) {
            (
                ThreadStatus::Futex(FutexWait {
                    uaddr,
                    kind: FutexWaitKind::Normal,
                    ..
                }),
                Some(expected),
            ) if thread.waitv.is_none() => Some((uaddr, expected)),
            _ => None,
        }
    }

    /// The threads parked on a cross-process futex: `(index, uaddr, expected value)`.
    pub fn shared_futex_waits(&self) -> Vec<(usize, u64, u32)> {
        self.threads
            .iter()
            .enumerate()
            .filter_map(|(index, thread)| {
                Self::shared_wait(thread).map(|(uaddr, expected)| (index, uaddr, expected))
            })
            .collect()
    }

    /// Whether any thread is parked on a cross-process futex.
    pub fn has_shared_futex_waits(&self) -> bool {
        self.threads
            .iter()
            .any(|thread| Self::shared_wait(thread).is_some())
    }

    /// End a cross-process futex wait with 0 (a wake, or a permitted spurious wake-up).
    pub fn wake_shared_futex(&mut self, index: usize) -> bool {
        let parked = self
            .threads
            .get(index)
            .is_some_and(|thread| Self::shared_wait(thread).is_some());
        if parked {
            self.complete(index, 0);
        }
        parked
    }

    /// Block the running thread in `FUTEX_LOCK_PI`/`FUTEX_LOCK_PI2` on `uaddr`.
    ///
    /// The waiter stays on the PI queue until `FUTEX_UNLOCK_PI` hands it the lock: a plain
    /// `FUTEX_WAKE` never resumes it.
    pub fn block_current_pi(&mut self, uaddr: u64, deadline: Option<u128>) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::Futex(FutexWait {
            uaddr,
            deadline,
            bitset: host::FUTEX_BITSET_MATCH_ANY,
            kind: FutexWaitKind::PiLock,
        });
        thread.waitv = None;
        thread.resume_value = None;
    }

    /// Block the running thread in `FUTEX_WAIT_REQUEUE_PI` on `uaddr`, pre-registering `target`.
    pub fn block_current_requeue_pi(&mut self, uaddr: u64, target: u64, deadline: Option<u128>) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::Futex(FutexWait {
            uaddr,
            deadline,
            bitset: host::FUTEX_BITSET_MATCH_ANY,
            kind: FutexWaitKind::PiRequeue { target },
        });
        thread.waitv = None;
        thread.resume_value = None;
    }

    /// Block the running thread in `futex_waitv(2)` on any of `addrs`.
    ///
    /// The record uses the ordinary `Futex` status with the sentinel address 0, so the shared
    /// timeout and signal-interruption paths see the deadline; the address list is kept
    /// alongside it and a wake on any listed word resumes the call with that word's index.
    pub fn block_current_waitv(&mut self, addrs: &[u64], deadline: Option<u128>) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::Futex(FutexWait {
            uaddr: 0,
            deadline,
            bitset: host::FUTEX_BITSET_MATCH_ANY,
            kind: FutexWaitKind::Normal,
        });
        thread.waitv = Some(addrs.into());
        thread.resume_value = None;
    }

    /// Block the running thread in `nanosleep`/`clock_nanosleep`.
    pub fn block_current_sleep(&mut self, wait: SleepWait) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::Sleep(wait);
        thread.resume_value = None;
        thread.pending_timespec = None;
    }

    /// Take the running thread's pending remaining-time write.
    pub fn take_timespec(&mut self) -> Option<(u64, u128)> {
        self.threads[self.current].pending_timespec.take()
    }

    /// Complete a blocked syscall with `value` for thread `index`.
    ///
    /// A thread that is not blocked is left alone, which keeps a duplicate wake harmless.
    pub fn complete(&mut self, index: usize, value: i64) {
        if let Some(thread) = self.threads.get_mut(index)
            && matches!(thread.status, ThreadStatus::Futex(_))
        {
            thread.status = ThreadStatus::Runnable;
            thread.waitv = None;
            thread.shared_futex = None;
            thread.resume_value = Some(value);
        }
    }

    /// Take the running thread's pending syscall result.
    pub fn take_resume(&mut self) -> Option<i64> {
        self.threads[self.current].resume_value.take()
    }

    /// Block the running thread on a cooperating host I/O call that would have blocked.
    ///
    /// The runner rewinds the guest pc to the `svc`, so resuming the thread re-executes the
    /// syscall; no state has to be saved beyond that.
    pub fn block_current_retry(&mut self) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::Retry;
        thread.resume_value = None;
        thread.pending_wait = None;
        thread.io_interrupted = false;
    }

    /// Record that the running thread's cooperative host I/O is waiting for `wait`.
    ///
    /// The syscall layer calls this just before reporting `Retry`, so the dispatcher can poll
    /// the descriptor instead of repeatedly re-executing the `svc` on a timer. A later
    /// [`ThreadTable::block_current_retry`] keeps the registration.
    pub fn set_current_io_wait(&mut self, wait: IoWait) {
        let Some(thread) = self.threads.get_mut(self.current) else {
            return;
        };
        thread.io_deadline = wait.deadline;
        thread.io_wait = Some(wait);
        thread.io_wait_more.clear();
        thread.io_eintr = false;
    }

    /// Add one more descriptor to the running thread's I/O wait.
    ///
    /// The first call of a wait behaves like [`ThreadTable::set_current_io_wait`]; later calls
    /// register further descriptors, so readiness of any of them wakes the thread. The caller
    /// starts a new multi-descriptor wait with `first` set.
    pub fn add_current_io_wait(&mut self, wait: IoWait, first: bool) {
        if first {
            self.set_current_io_wait(wait);
            return;
        }
        let Some(thread) = self.threads.get_mut(self.current) else {
            return;
        };
        if thread.io_wait.is_none() {
            thread.io_deadline = wait.deadline;
            thread.io_wait = Some(wait);
            thread.io_wait_more.clear();
        } else {
            thread.io_wait_more.push(wait);
        }
    }

    /// Record a deadline for the running thread's retry without a host descriptor to poll.
    pub fn set_current_io_deadline(&mut self, deadline: Option<u128>) {
        if let Some(thread) = self.threads.get_mut(self.current) {
            thread.io_deadline = deadline;
            thread.io_wait = None;
            thread.io_wait_more.clear();
            thread.io_eintr = false;
        }
    }

    /// Mark the running thread's coming poll-family `Retry` as ended by any deliverable signal.
    pub fn set_current_io_eintr(&mut self) {
        if let Some(thread) = self.threads.get_mut(self.current) {
            thread.io_eintr = true;
        }
    }

    /// Whether thread `index` is parked in a poll-family wait (see [`Thread::io_eintr`]).
    pub fn io_eintr(&self, index: usize) -> bool {
        self.threads
            .get(index)
            .is_some_and(|thread| matches!(thread.status, ThreadStatus::Retry) && thread.io_eintr)
    }

    /// Wake the running thread's coming `Retry` when a signal in `set` is queued for it.
    pub fn set_current_sigwait(&mut self, set: u64) {
        if let Some(thread) = self.threads.get_mut(self.current) {
            thread.sigwait_set = set;
        }
    }

    /// Take the running thread's pending socket-timeout deadline.
    ///
    /// The I/O syscalls call this once per attempt: an expired deadline becomes `EAGAIN`, and a
    /// live one is re-armed on the operation so a retry does not restart the timeout. A table
    /// with no installed thread (the single-threaded syscall unit tests) has no deadline.
    pub fn take_current_io_deadline(&mut self) -> Option<u128> {
        self.threads
            .get_mut(self.current)
            .and_then(|thread| thread.io_deadline.take())
    }

    /// Take the running thread's partial MSG_WAITALL receive, if any.
    pub fn take_recv_progress(&mut self) -> Option<RecvProgress> {
        self.threads
            .get_mut(self.current)
            .and_then(|thread| thread.recv_progress.take())
    }

    /// Fingerprint of the running thread's partial MSG_WAITALL receive, if it has one.
    pub fn recv_progress_key(&self) -> Option<u64> {
        self.threads
            .get(self.current)
            .and_then(|thread| thread.recv_progress.as_ref().map(|progress| progress.key))
    }

    /// Save the running thread's partial MSG_WAITALL receive across a yield.
    pub fn set_recv_progress(&mut self, progress: RecvProgress) {
        if let Some(thread) = self.threads.get_mut(self.current) {
            thread.recv_progress = Some(progress);
        }
    }

    /// Forget a completed (or failed) MSG_WAITALL receive.
    pub fn clear_recv_progress(&mut self) {
        if let Some(thread) = self.threads.get_mut(self.current) {
            thread.recv_progress = None;
        }
    }

    /// Whether some `Retry` thread is waiting on a host descriptor.
    pub fn has_parked_io(&self) -> bool {
        self.threads
            .iter()
            .any(|thread| matches!(thread.status, ThreadStatus::Retry) && thread.io_wait.is_some())
    }

    /// Whether some `Retry` thread yielded without a host descriptor to poll (an emulated
    /// object such as a signalfd), so only a retry can tell whether it may proceed.
    pub fn has_unparked_retry(&self) -> bool {
        self.threads.iter().any(|thread| {
            matches!(thread.status, ThreadStatus::Retry)
                && thread.io_wait.is_none()
                && thread.sigwait_set == 0
        })
    }

    /// The host descriptors parked `Retry` threads are waiting on.
    pub fn parked_io(&self) -> Vec<(usize, IoWait)> {
        self.threads
            .iter()
            .enumerate()
            .filter_map(|(index, thread)| {
                if matches!(thread.status, ThreadStatus::Retry) {
                    thread.io_wait.map(|wait| {
                        core::iter::once((index, wait))
                            .chain(thread.io_wait_more.iter().map(move |more| (index, *more)))
                    })
                } else {
                    None
                }
            })
            .flatten()
            .collect()
    }

    /// Make a parked I/O thread runnable, optionally reporting `EINTR` on resume.
    ///
    /// Returns false when the thread is not parked in a retry, which keeps a stale wake from
    /// disturbing a thread that already resumed.
    pub fn wake_io(&mut self, index: usize, interrupted: bool) -> bool {
        match self.threads.get_mut(index) {
            Some(thread) if matches!(thread.status, ThreadStatus::Retry) => {
                thread.status = ThreadStatus::Runnable;
                thread.io_wait = None;
                thread.blocking_io = false;
                thread.io_interrupted = interrupted;
                thread.io_eintr = false;
                if interrupted {
                    // The resumed syscall reports EINTR and never re-arms the socket timeout or
                    // resumes the partial MSG_WAITALL data it had already received.
                    thread.io_deadline = None;
                    thread.recv_progress = None;
                }
                true
            }
            _ => false,
        }
    }

    /// Take the running thread's "the parked I/O wait was interrupted" flag.
    pub fn take_io_interrupted(&mut self) -> bool {
        core::mem::take(&mut self.threads[self.current].io_interrupted)
    }

    /// Whether some thread yielded on a host I/O call and is waiting for a retry.
    ///
    /// An `rt_sigtimedwait` retry does not count: only its signal or deadline can end it, and
    /// [`ThreadTable::service_waiters`] wakes it for those.
    pub fn has_retry(&self) -> bool {
        self.threads
            .iter()
            .any(|thread| matches!(thread.status, ThreadStatus::Retry) && thread.sigwait_set == 0)
    }

    /// Whether some thread waits only for a signal (rt_sigsuspend, pause, or an
    /// rt_sigtimedwait without a timeout). Another process can always send one, so such a
    /// thread group is idle rather than deadlocked.
    pub fn waits_for_signal(&self) -> bool {
        self.threads.iter().any(|thread| match thread.status {
            ThreadStatus::Sleep(wait) => wait.deadline == u128::MAX,
            ThreadStatus::Retry => thread.sigwait_set != 0 && thread.io_deadline.is_none(),
            _ => false,
        })
    }

    /// Stop every runnable thread of a stopped process.
    ///
    /// Only `Runnable` threads change: a thread blocked in a futex, a sleep, a child wait or a
    /// cooperative I/O retry keeps its blocked state, because job-control stop suspends the
    /// process rather than interrupting those waits. Returns how many threads were stopped.
    pub fn stop_runnable(&mut self, signal: i32) -> usize {
        let mut stopped = 0;
        for thread in &mut self.threads {
            if matches!(thread.status, ThreadStatus::Runnable) {
                thread.status = ThreadStatus::Stopped { signal };
                stopped += 1;
            }
        }
        stopped
    }

    /// Make every job-control stopped thread runnable again; returns how many there were.
    pub fn resume_stopped(&mut self) -> usize {
        let mut resumed = 0;
        for thread in &mut self.threads {
            if matches!(thread.status, ThreadStatus::Stopped { .. }) {
                thread.status = ThreadStatus::Runnable;
                resumed += 1;
            }
        }
        resumed
    }

    /// Whether some thread of this table is stopped by job control.
    pub fn has_stopped(&self) -> bool {
        self.threads
            .iter()
            .any(|thread| matches!(thread.status, ThreadStatus::Stopped { .. }))
    }

    /// Make every yielded I/O thread runnable again; returns how many were woken.
    ///
    /// `blocking` marks the retries as allowed to block the host, which is only correct once a
    /// non-blocking pass has proved that no guest can make progress.
    pub fn wake_retries(&mut self, blocking: bool) -> usize {
        let mut woken = 0;
        for thread in &mut self.threads {
            if matches!(thread.status, ThreadStatus::Retry) && thread.sigwait_set == 0 {
                thread.status = ThreadStatus::Runnable;
                thread.blocking_io = blocking;
                thread.io_wait = None;
                thread.io_interrupted = false;
                woken += 1;
            }
        }
        woken
    }

    /// Wake the first yielded I/O thread, allowing its retry to block the host.
    pub fn wake_first_retry(&mut self, blocking: bool) -> usize {
        for thread in &mut self.threads {
            if matches!(thread.status, ThreadStatus::Retry) && thread.sigwait_set == 0 {
                thread.status = ThreadStatus::Runnable;
                thread.blocking_io = blocking;
                thread.io_wait = None;
                thread.io_interrupted = false;
                return 1;
            }
        }
        0
    }

    /// Take the running thread's "this retry may block" flag.
    pub fn take_blocking_io(&mut self) -> bool {
        core::mem::take(&mut self.threads[self.current].blocking_io)
    }

    /// Block the running thread until one of its children changes state.
    pub fn block_current_child(&mut self, wait: WaitChild) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::WaitChild(wait);
        thread.resume_value = None;
        thread.pending_wait = None;
    }

    /// Complete a blocked child wait for thread `index`.
    ///
    /// A `wait4` resumes with the child's pid in `x0`; a `waitid` returns zero on success (the
    /// child is identified through the written `siginfo_t`). The status, siginfo and rusage are
    /// written by the runner when the thread's process is running again, because the write has
    /// to go into that process's address space.
    pub fn complete_child(&mut self, index: usize, completion: WaitCompletion) {
        if let Some(thread) = self.threads.get_mut(index)
            && matches!(thread.status, ThreadStatus::WaitChild(_))
        {
            thread.status = ThreadStatus::Runnable;
            thread.resume_value = Some(match completion.kind {
                WaitKind::WaitId { .. } => 0,
                WaitKind::Wait4 { .. } | WaitKind::Vfork => i64::from(completion.child.pid),
            });
            thread.pending_wait = Some(completion);
        }
    }

    /// Fail a blocked child wait for thread `index` with `errno` (an `ECHILD` after the last
    /// matching child was reaped automatically because the parent ignores `SIGCHLD`).
    pub fn fail_child(&mut self, index: usize, errno: i32) {
        if let Some(thread) = self.threads.get_mut(index)
            && matches!(thread.status, ThreadStatus::WaitChild(_))
        {
            thread.status = ThreadStatus::Runnable;
            thread.resume_value = Some(-i64::from(errno));
            thread.pending_wait = None;
        }
    }

    /// Take the running thread's pending child-wait result.
    pub fn take_wait(&mut self) -> Option<WaitCompletion> {
        self.threads[self.current].pending_wait.take()
    }

    /// Whether any thread is blocked waiting for a child.
    pub fn has_child_waiter(&self) -> bool {
        self.threads
            .iter()
            .any(|thread| matches!(thread.status, ThreadStatus::WaitChild(_)))
    }

    /// The earliest deadline among blocked waiters.
    pub fn earliest_deadline(&self) -> Option<u128> {
        self.threads
            .iter()
            .filter_map(|thread| match thread.status {
                ThreadStatus::Futex(wait) => wait.deadline,
                // rt_sigsuspend sleeps until a signal, with no deadline.
                ThreadStatus::Sleep(wait) if wait.deadline == u128::MAX => None,
                ThreadStatus::Sleep(wait) => Some(wait.deadline),
                // A parked socket wait with SO_RCVTIMEO/SO_SNDTIMEO is a real deadline: the
                // scheduler may fast-forward to it and the retried syscall then reports EAGAIN.
                ThreadStatus::Retry => thread.io_deadline,
                _ => None,
            })
            .min()
    }

    /// Expire timed-out waits and interrupt waits whose thread has a deliverable signal.
    ///
    /// Returns whether any waiter became runnable.
    pub fn service_waiters(&mut self, now: u128) -> bool {
        let mut changed = false;
        for index in 0..self.threads.len() {
            match self.threads[index].status {
                ThreadStatus::Futex(wait) => {
                    if wait.deadline.is_some_and(|deadline| now >= deadline) {
                        self.complete(index, -i64::from(host::ETIMEDOUT));
                        changed = true;
                    } else if self.threads[index].context.signals.has_unblocked_pending() {
                        self.complete(index, -i64::from(host::EINTR));
                        changed = true;
                    }
                }
                ThreadStatus::Retry => {
                    // A socket timeout elapsed: make the thread runnable so it re-executes the
                    // `svc`; the syscall layer sees the expired deadline and reports EAGAIN.
                    // An rt_sigtimedwait retry also wakes when a signal it waits for arrives,
                    // or when an unblocked one would interrupt it.
                    let thread = &self.threads[index];
                    // A poll-family wait ends with EINTR on any deliverable signal.
                    if thread.io_eintr && thread.context.signals.has_unblocked_pending() {
                        self.wake_io(index, true);
                        changed = true;
                        continue;
                    }
                    let sigwait = thread.sigwait_set != 0
                        && (thread.context.signals.pending_mask() & thread.sigwait_set != 0
                            || thread.context.signals.has_unblocked_pending());
                    if sigwait || thread.io_deadline.is_some_and(|deadline| now >= deadline) {
                        self.threads[index].sigwait_set = 0;
                        self.threads[index].status = ThreadStatus::Runnable;
                        self.threads[index].io_wait = None;
                        self.threads[index].blocking_io = false;
                        changed = true;
                    }
                }
                ThreadStatus::Sleep(wait) => {
                    if now >= wait.deadline {
                        self.complete_sleep(index, 0);
                        changed = true;
                    } else if self.threads[index].context.signals.has_unblocked_pending() {
                        // Both nanosleep and clock_nanosleep return -EINTR from the raw
                        // syscall; libc turns it into -1/errno or a positive error number.
                        self.complete_sleep(index, -i64::from(host::EINTR));
                        if wait.report_remaining && wait.rem_addr != 0 {
                            self.threads[index].pending_timespec =
                                Some((wait.rem_addr, wait.deadline.saturating_sub(now)));
                        }
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        changed
    }

    /// Complete a blocked sleep for thread `index` with `value`.
    fn complete_sleep(&mut self, index: usize, value: i64) {
        if let Some(thread) = self.threads.get_mut(index)
            && matches!(thread.status, ThreadStatus::Sleep(_))
        {
            thread.status = ThreadStatus::Runnable;
            thread.resume_value = Some(value);
        }
    }

    /// Wake up to `count` waiters on `uaddr` whose bitset intersects `bitset`.
    ///
    /// Waiters are woken in the order they blocked. A waiter whose deadline has already passed
    /// times out instead of being woken. The return value counts the threads that were actually
    /// woken, as `FUTEX_WAKE` reports. A `futex_waitv` waiter matches when `uaddr` is any of
    /// its words, and its syscall return value is the index of the matched word.
    pub fn wake(&mut self, uaddr: u64, count: u32, bitset: u32, now: u128) -> u32 {
        let mut woken = 0;
        for index in 0..self.threads.len() {
            if woken >= count {
                break;
            }
            let wait = match self.threads[index].status {
                ThreadStatus::Futex(wait) => wait,
                _ => continue,
            };
            // PI waiters live on the kernel's rt-mutex queue, not the futex hash queue. A
            // plain FUTEX_WAKE on a word with one queued is EINVAL (checked by the caller),
            // and the internal wakes (clear-child-tid, robust death) simply skip them.
            if !matches!(wait.kind, FutexWaitKind::Normal) {
                continue;
            }
            if wait.bitset & bitset == 0 {
                continue;
            }
            // A futex_waitv waiter is registered with the sentinel address 0 and the real word
            // list beside it; a wake on any listed word resumes the call with that index.
            let reported = match &self.threads[index].waitv {
                Some(addrs) => match addrs.iter().position(|&addr| addr == uaddr) {
                    Some(position) => position as i64,
                    None => continue,
                },
                None if wait.uaddr == uaddr => 0,
                None => continue,
            };
            if wait.deadline.is_some_and(|deadline| now >= deadline) {
                self.complete(index, -i64::from(host::ETIMEDOUT));
            } else {
                self.complete(index, reported);
                woken += 1;
            }
        }
        woken
    }

    /// Wake up to `nr_wake` waiters on `uaddr`, then move up to `nr_requeue` of the rest to
    /// `uaddr2` without waking them (`FUTEX_REQUEUE`/`FUTEX_CMP_REQUEUE`).
    ///
    /// Returns the number of waiters woken plus the number requeued, as the kernel reports.
    pub fn requeue(
        &mut self,
        uaddr: u64,
        uaddr2: u64,
        nr_wake: u32,
        nr_requeue: u32,
        bitset: u32,
        now: u128,
    ) -> u32 {
        let mut woken = 0;
        let mut requeued = 0;
        for index in 0..self.threads.len() {
            if woken >= nr_wake && requeued >= nr_requeue {
                break;
            }
            let wait = match self.threads[index].status {
                ThreadStatus::Futex(wait) => wait,
                _ => continue,
            };
            // Requeuing a futex_waitv waiter would split its vector across hash buckets; the
            // kernel keeps the vector coherent, so leave those waiters in place here. PI and
            // requeue-PI waiters have an rt_waiter attached, which the non-PI requeue path
            // deliberately does not touch.
            if self.threads[index].waitv.is_some() || !matches!(wait.kind, FutexWaitKind::Normal) {
                continue;
            }
            if wait.uaddr != uaddr || wait.bitset & bitset == 0 {
                continue;
            }
            if woken < nr_wake {
                if wait.deadline.is_some_and(|deadline| now >= deadline) {
                    self.complete(index, -i64::from(host::ETIMEDOUT));
                } else {
                    self.complete(index, 0);
                    woken += 1;
                }
            } else if let ThreadStatus::Futex(wait) = &mut self.threads[index].status {
                wait.uaddr = uaddr2;
                requeued += 1;
            }
        }
        woken + requeued
    }

    /// Whether a PI-lock or requeue-PI waiter is queued on `uaddr`.
    ///
    /// The kernel's `FUTEX_WAKE` refuses such a word with `EINVAL`: those waiters are owned
    /// by the rt-mutex state and can only be resumed by the PI operations.
    pub fn has_pi_waiters(&self, uaddr: u64) -> bool {
        self.threads.iter().any(|thread| match thread.status {
            ThreadStatus::Futex(FutexWait {
                uaddr: wait_uaddr,
                kind,
                ..
            }) => wait_uaddr == uaddr && !matches!(kind, FutexWaitKind::Normal),
            _ => false,
        })
    }

    /// The thread indices of PI-lock waiters queued on `uaddr`, in blocking order.
    pub fn pi_waiters(&self, uaddr: u64) -> Vec<usize> {
        self.threads
            .iter()
            .enumerate()
            .filter_map(|(index, thread)| match thread.status {
                ThreadStatus::Futex(FutexWait {
                    uaddr: wait_uaddr,
                    kind: FutexWaitKind::PiLock,
                    ..
                }) if wait_uaddr == uaddr => Some(index),
                _ => None,
            })
            .collect()
    }

    /// Move up to `limit` `FUTEX_WAIT_REQUEUE_PI` waiters on `source` onto the PI futex
    /// `target`, turning them into ordinary PI-lock waiters.
    ///
    /// Returns their indices in blocking order. The syscall layer decides whether the first
    /// one can take the lock now (the target word is free) or has to keep waiting behind the
    /// current owner; a plain `FUTEX_WAKE` on the source word is a different path and reports
    /// `EAGAIN` instead, because the requeue never happened.
    pub fn requeue_pi_waiters(&mut self, source: u64, target: u64, limit: u32) -> Vec<usize> {
        let mut moved = Vec::new();
        for index in 0..self.threads.len() {
            if moved.len() >= limit as usize {
                break;
            }
            let ThreadStatus::Futex(wait) = self.threads[index].status else {
                continue;
            };
            if wait.uaddr != source || wait.kind != (FutexWaitKind::PiRequeue { target }) {
                continue;
            }
            if let ThreadStatus::Futex(wait) = &mut self.threads[index].status {
                wait.uaddr = target;
                wait.kind = FutexWaitKind::PiLock;
                wait.bitset = host::FUTEX_BITSET_MATCH_ANY;
            }
            moved.push(index);
        }
        moved
    }

    /// Mark the running thread as exited and remember its status.
    pub fn mark_current_exited(&mut self, code: i32) {
        let thread = &mut self.threads[self.current];
        thread.status = ThreadStatus::Exited;
        thread.resume_value = None;
        thread.pending_wait = None;
        thread.pending_timespec = None;
        thread.exit_code = code;
        self.last_exit = Some(code);
        self.free.push(self.current);
    }

    /// Whether every thread has exited.
    pub fn all_exited(&self) -> bool {
        !self.threads.is_empty()
            && self
                .threads
                .iter()
                .all(|thread| matches!(thread.status, ThreadStatus::Exited))
    }

    /// The status of the most recently exited thread, which becomes the process status.
    pub fn last_exit_code(&self) -> Option<i32> {
        self.last_exit
    }
}

/// The signal state a freshly cloned thread starts with.
///
/// The mask is inherited; queued signals and the alternate stack are not.
pub fn clone_signals(parent: &ThreadSignals) -> ThreadSignals {
    ThreadSignals {
        mask: parent.mask,
        pending: [None; signal::NSIG + 1],
        forced: [None; signal::NSIG + 1],
        altstack: AltStack::DISABLED,
        on_altstack: false,
        restore_mask: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(count: usize) -> ThreadTable {
        let mut table = ThreadTable::new();
        table.install(100, CpuState::new(), ThreadContext::default());
        for index in 1..count {
            let tid = table.allocate_tid();
            table.spawn(Thread::new(tid, CpuState::new(), ThreadContext::default()));
            debug_assert_eq!(tid, 100 + index as u32);
        }
        table
    }

    #[test]
    fn a_cross_process_futex_wait_is_listed_until_any_completion() {
        let mut table = table(2);
        table.block_current_shared(0x5000, None, host::FUTEX_BITSET_MATCH_ANY, 3);
        assert_eq!(table.shared_futex_waits(), vec![(0, 0x5000, 3)]);
        assert!(table.has_shared_futex_waits());
        // A local wake ends it like any futex wait and forgets the shared registration.
        assert_eq!(table.wake(0x5000, 1, host::FUTEX_BITSET_MATCH_ANY, 0), 1);
        assert!(!table.has_shared_futex_waits());
        assert_eq!(table.take_resume(), Some(0));
        // A private wait afterwards is not mistaken for a shared one.
        table.block_current(0x5000, None, host::FUTEX_BITSET_MATCH_ANY);
        assert!(!table.has_shared_futex_waits());
        assert!(!table.wake_shared_futex(0));
        table.complete(0, 0);
        // The scheduler's wake (changed word, host wake or backstop) resumes it with 0.
        table.block_current_shared(0x6000, Some(10), host::FUTEX_BITSET_MATCH_ANY, 1);
        assert!(table.wake_shared_futex(0));
        assert!(table.thread(0).is_runnable());
        assert_eq!(table.take_resume(), Some(0));
        assert!(!table.wake_shared_futex(0));
    }

    #[test]
    fn round_robin_visits_every_runnable_thread() {
        let mut table = table(3);
        let first = table.pick_next().unwrap();
        assert_eq!(first, 1);
        table.set_current(first);
        assert_eq!(table.pick_next(), Some(2));
        table.set_current(2);
        assert_eq!(table.pick_next(), Some(0));
        table.set_current(0);
        assert_eq!(table.pick_next(), Some(1));
    }

    #[test]
    fn a_single_runnable_thread_is_picked_again() {
        let table = table(1);
        assert_eq!(table.pick_next(), Some(0));
        assert!(!table.can_block());
    }

    #[test]
    fn blocked_threads_are_skipped_until_woken() {
        let mut table = table(2);
        table.block_current(0x4000, None, FUTEX_BITSET_MATCH_ANY);
        assert_eq!(table.pick_next(), Some(1));
        table.set_current(1);
        assert_eq!(table.wake(0x4000, 1, FUTEX_BITSET_MATCH_ANY, 0), 1);
        assert_eq!(table.pick_next(), Some(0));
        table.set_current(0);
        assert_eq!(table.take_resume(), Some(0));
        assert!(table.current().is_runnable());
    }

    #[test]
    fn a_parked_io_wait_is_registered_and_woken_with_or_without_eintr() {
        let wait = IoWait {
            guest_fd: 4,
            host_fd: 11,
            write: false,
            events: 0,
            deadline: None,
        };
        let mut table = table(2);
        table.set_current(0);
        table.set_current_io_wait(wait);
        table.block_current_retry();
        assert_eq!(table.parked_io(), vec![(0, wait)]);

        assert!(table.wake_io(0, true));
        assert!(table.current().is_runnable());
        assert!(table.parked_io().is_empty());
        assert!(table.take_io_interrupted());
        assert!(!table.take_io_interrupted());

        // A stale wake after the thread resumed must not change its state.
        assert!(!table.wake_io(0, true));
        // The T0 retry path also clears a registration when it wakes a thread.
        table.block_current_retry();
        table.set_current_io_wait(IoWait {
            guest_fd: 5,
            host_fd: 12,
            write: true,
            events: 0,
            deadline: None,
        });
        assert_eq!(table.wake_retries(false), 1);
        assert!(table.parked_io().is_empty());
        assert!(!table.take_io_interrupted());
    }

    #[test]
    fn a_retry_deadline_wakes_the_waiter_and_survives_for_the_retried_syscall() {
        let mut table = table(1);
        table.set_current(0);
        table.set_current_io_wait(IoWait {
            guest_fd: 6,
            host_fd: 13,
            write: false,
            events: 0,
            deadline: Some(500),
        });
        table.block_current_retry();
        assert_eq!(table.earliest_deadline(), Some(500));
        assert!(!table.service_waiters(499));
        assert_eq!(table.earliest_deadline(), Some(500));
        assert!(table.service_waiters(500));
        assert!(table.current().is_runnable());
        // The syscall layer still has to observe the elapsed deadline to report EAGAIN.
        assert_eq!(table.take_current_io_deadline(), Some(500));
        assert_eq!(table.earliest_deadline(), None);
    }

    #[test]
    fn wake_is_scoped_by_address_count_and_bitset() {
        let mut table = table(3);
        table.set_current(0);
        table.block_current(0x1000, None, 0b0010);
        table.set_current(1);
        table.block_current(0x1000, None, 0b0100);
        table.set_current(2);
        assert_eq!(table.wake(0x2000, u32::MAX, FUTEX_BITSET_MATCH_ANY, 0), 0);
        assert_eq!(table.wake(0x1000, u32::MAX, 0b0010, 0), 1);
        assert_eq!(table.wake(0x1000, 1, FUTEX_BITSET_MATCH_ANY, 0), 1);
        assert_eq!(table.wake(0x1000, 1, FUTEX_BITSET_MATCH_ANY, 0), 0);
    }

    #[test]
    fn a_deadline_times_out_instead_of_waking() {
        let mut table = table(2);
        table.block_current(0x1000, Some(50), FUTEX_BITSET_MATCH_ANY);
        assert!(!table.service_waiters(49));
        assert!(table.service_waiters(50));
        table.set_current(0);
        assert_eq!(table.take_resume(), Some(-i64::from(host::ETIMEDOUT)));
    }

    #[test]
    fn a_sleep_times_out_and_a_signal_interrupts_it_with_the_remaining_time() {
        let mut table = table(2);
        table.block_current_sleep(SleepWait {
            deadline: 100,
            rem_addr: 0x5000,
            report_remaining: true,
        });
        assert!(!table.service_waiters(99));
        assert!(table.service_waiters(100));
        assert_eq!(table.take_resume(), Some(0));

        table.set_current(1);
        table.block_current_sleep(SleepWait {
            deadline: 200,
            rem_addr: 0x5000,
            report_remaining: true,
        });
        table
            .thread_mut(1)
            .context
            .signals
            .queue(signal::SigInfo::user(signal::SIGUSR1, 1, 0));
        assert!(table.service_waiters(150));
        table.set_current(1);
        assert_eq!(table.take_resume(), Some(-i64::from(host::EINTR)));
        assert_eq!(table.take_timespec(), Some((0x5000, 50)));
        assert!(table.current().is_runnable());
    }

    #[test]
    fn requeue_moves_waiters_without_waking_them() {
        let mut table = table(3);
        table.set_current(0);
        table.block_current(0x1000, None, FUTEX_BITSET_MATCH_ANY);
        table.set_current(1);
        table.block_current(0x1000, None, FUTEX_BITSET_MATCH_ANY);
        table.set_current(2);
        assert_eq!(
            table.requeue(0x1000, 0x2000, 0, 2, FUTEX_BITSET_MATCH_ANY, 0),
            2
        );
        assert_eq!(table.wake(0x1000, u32::MAX, FUTEX_BITSET_MATCH_ANY, 0), 0);
        assert_eq!(table.wake(0x2000, u32::MAX, FUTEX_BITSET_MATCH_ANY, 0), 2);
    }

    #[test]
    fn stopping_a_process_stops_runnable_threads_and_leaves_waiters_blocked() {
        let mut table = table(3);
        table.set_current(0);
        table.block_current_sleep(SleepWait {
            deadline: 50,
            rem_addr: 0,
            report_remaining: false,
        });
        table.set_current(1);
        table.block_current(0x4000, None, FUTEX_BITSET_MATCH_ANY);
        table.set_current(2);
        assert_eq!(table.stop_runnable(signal::SIGTSTP), 1);
        assert!(table.has_stopped());
        assert_eq!(table.stop_runnable(signal::SIGSTOP), 0);
        assert!(matches!(table.thread(0).status, ThreadStatus::Sleep(_)));
        assert!(matches!(table.thread(1).status, ThreadStatus::Futex(_)));
        assert_eq!(table.resume_stopped(), 1);
        assert!(!table.has_stopped());
        assert!(table.thread(2).is_runnable());
    }

    #[test]
    fn a_completed_waitid_resumes_with_zero_and_a_wait4_with_the_pid() {
        let mut table = table(1);
        table.block_current_child(WaitChild {
            spec: -1,
            options: crate::process::wait::WNOHANG,
            kind: WaitKind::WaitId {
                infop: 0x1000,
                rusage_addr: 0,
            },
        });
        let child = crate::process::ReapedChild {
            pid: 77,
            status: 7 << 8,
            si_status: 7,
            si_code: crate::process::CLD_EXITED,
            rusage: crate::process::Rusage::default(),
        };
        table.complete_child(
            0,
            WaitCompletion {
                child,
                kind: WaitKind::WaitId {
                    infop: 0x1000,
                    rusage_addr: 0,
                },
            },
        );
        assert_eq!(table.take_resume(), Some(0));

        table.block_current_child(WaitChild {
            spec: -1,
            options: 0,
            kind: WaitKind::Wait4 {
                status_addr: 0x2000,
                rusage_addr: 0,
            },
        });
        table.complete_child(
            0,
            WaitCompletion {
                child,
                kind: WaitKind::Wait4 {
                    status_addr: 0x2000,
                    rusage_addr: 0,
                },
            },
        );
        assert_eq!(table.take_resume(), Some(77));
    }

    /// A process that creates and joins threads without end keeps a table as large as its
    /// peak of live threads: an exited thread's record is reused, the live threads keep their
    /// indices, and the running thread's record is left alone even after it exited. (With
    /// one record per thread ever created, every scan of the table and every fork grew with
    /// the process's age: 20 000 create/join rounds took 68 s.)
    #[test]
    fn an_exited_threads_record_is_reused() {
        let mut table = table(3);
        assert_eq!((table.len(), table.created()), (3, 3));
        for round in 0..1000u32 {
            // Thread 1 exits; the initial thread creates another.
            table.set_current(1);
            table.mark_current_exited(0);
            assert_eq!(table.live(), 2);
            table.set_current(0);
            let tid = table.allocate_tid();
            table.spawn(Thread::new(tid, CpuState::new(), ThreadContext::default()));
            assert_eq!(table.len(), 3, "round {round}");
            assert_eq!(table.find(tid), Some(1));
            assert!(table.thread(1).is_runnable());
            assert_eq!(table.thread(0).tid, 100);
            assert_eq!(table.thread(2).tid, 102);
        }
        assert_eq!(table.created(), 1003);
        // A record is not replaced while its exited thread is still the running one.
        table.set_current(2);
        table.mark_current_exited(0);
        let tid = table.allocate_tid();
        table.spawn(Thread::new(tid, CpuState::new(), ThreadContext::default()));
        assert_eq!(table.len(), 4);
        assert_eq!(table.find(tid), Some(3));
        assert!(matches!(table.thread(2).status, ThreadStatus::Exited));
        // ... and is reused once another thread runs.
        table.set_current(0);
        let tid = table.allocate_tid();
        table.spawn(Thread::new(tid, CpuState::new(), ThreadContext::default()));
        assert_eq!((table.len(), table.find(tid)), (4, Some(2)));
        // A new run starts from one record.
        table.install(7, CpuState::new(), ThreadContext::default());
        let tid = table.allocate_tid();
        table.spawn(Thread::new(tid, CpuState::new(), ThreadContext::default()));
        assert_eq!((table.len(), table.created(), table.find(tid)), (2, 2, Some(1)));
    }

    #[test]
    fn a_new_thread_starts_without_queued_signals_or_an_altstack() {
        let mut parent = ThreadSignals {
            mask: 0x10,
            altstack: AltStack {
                sp: 0x8000,
                size: 0x4000,
                disabled: false,
            },
            ..ThreadSignals::default()
        };
        parent.queue(signal::SigInfo::user(2, 1, 0));
        let child = clone_signals(&parent);
        assert_eq!(child.mask, 0x10);
        assert_eq!(child.pending_mask(), 0);
        assert!(!child.altstack.enabled());
    }

    #[test]
    fn clone_flags_are_validated_like_the_kernel() {
        let thread = CLONE_VM | CLONE_SIGHAND | CLONE_THREAD | CLONE_SETTLS;
        assert_eq!(validate_clone_flags(thread), Ok(()));
        assert_eq!(
            validate_clone_flags(CLONE_VM | CLONE_THREAD),
            Err(host::EINVAL)
        );
        assert_eq!(
            validate_clone_flags(CLONE_SIGHAND | CLONE_THREAD),
            Err(host::EINVAL)
        );
        // CLONE_SIGHAND requires CLONE_VM; a fork-like clone without either is ENOSYS.
        assert_eq!(validate_clone_flags(CLONE_SIGHAND), Err(host::EINVAL));
        assert_eq!(validate_clone_flags(0), Err(host::ENOSYS));
        assert_eq!(
            validate_clone_flags(CLONE_VM | CLONE_SIGHAND | CLONE_THREAD | CLONE_NEWPID),
            Err(host::EINVAL)
        );
    }
}
