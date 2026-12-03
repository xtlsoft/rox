//! Host-process bridge for the T1/T2 dispatchers.
//!
//! The T1 and T2 CLI dispatchers execute one guest process in one host process against an
//! identity-mapped [`rox_mem::HostSpace`]. That model cannot host two guest address spaces at
//! once: the identity mapping puts the guest's pages at the guest's own virtual addresses, so a
//! second process would have to replace the first one rather than live beside it. The bridge in
//! this module therefore gives a forked guest a *real* host process: `fork(2)` copies the
//! emulator's address space copy-on-write, which is exactly the per-process address space the
//! guest asked for, and the guest pid is the host pid.
//!
//! The primitives here are thin, `unsafe`-contained wrappers over the host libc entry points the
//! bridge needs. Everything guest-visible (the process table, wait status encoding, signal
//! queues) stays in this crate's portable layers; the CLI composes them.
//!
//! # Limits
//!
//! * `fork` is the host's `fork`: it must be called from a single-threaded host process. The
//!   T1/T2 dispatchers are single-threaded (guest threads are cooperative), so this holds.
//! * A signal sent to another guest process is delivered with the host `kill(2)`. The target
//!   mirrors its guest dispositions onto the host process ([`mirror_signal_action`]): a caught
//!   signal gets a host handler that queues it for the guest dispatcher instead of running the
//!   host default action, so the guest handler runs exactly as it does under T0. `SIG_IGN` and
//!   `SIG_DFL` keep their host meaning, which is what makes a default-action death and a
//!   job-control stop visible to the sender's `wait4`. Signalling the calling process itself
//!   stays on the emulated path.
//! * `SIGCHLD` is not mirrored because the bridge derives it from the host child table, and
//!   `SIGPIPE` is not mirrored because the emulator blocks that host signal and raises the
//!   guest's `SIGPIPE` from the write path; a cross-process `kill` of either signal therefore
//!   keeps its host-level behaviour.
//! * Job-control stops and continues are the host kernel's: [`waitpid`] with
//!   [`wait::WUNTRACED`]/[`wait::WCONTINUED`] reports the same `WIFSTOPPED`/`WIFCONTINUED`
//!   words the guest `wait4` expects, and [`stop_self`] puts the calling process into a real
//!   stop that a parent's `SIGCONT` resumes.

use core::ffi::c_int;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::host;
use crate::process::{ProcStatus, Rusage};

/// Host errno values the bridge passes through.
///
/// Linux numbers the common errors identically on x86-64 and AArch64, so the host's value is
/// the guest's value for every error this bridge reports.
pub mod errno {
    pub use crate::host::{
        E2BIG, EACCES, EBADF, ECHILD, EFAULT, EINTR, EINVAL, EIO, ELOOP, EMFILE, ENAMETOOLONG,
        ENOENT, ENOEXEC, ENOMEM, ENOSYS, ENOTTY, ENXIO, EPERM, ESRCH,
    };
}

/// Flags for `waitpid`.
pub mod wait {
    /// Do not block.
    pub const WNOHANG: i32 = 1;
    /// Also report stopped children.
    pub const WUNTRACED: i32 = 2;
    /// Also report children that continued after a stop.
    pub const WCONTINUED: i32 = 8;
}

/// What `fork(2)` returned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Forked {
    /// The caller is the parent and this is the new child's host (and guest) pid.
    Parent(u32),
    /// The caller is the child.
    Child,
}

/// One child reaped from the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostExit {
    /// The child's host (and guest) pid.
    pub pid: u32,
    /// Raw `waitpid` status word.
    pub wait_status: i32,
    /// The same state in the portable process model. A continue is reported as
    /// [`ProcStatus::Running`] with [`HostExit::continued`] set.
    pub status: ProcStatus,
    /// Whether this is a `WCONTINUED` notification rather than an exit or a stop.
    pub continued: bool,
    /// Resource usage (always zero: the host does not expose a child's rusage here).
    pub rusage: Rusage,
}

impl HostExit {
    /// Decode a raw host wait status.
    ///
    /// The three encodings are the ones `wait4(2)` documents: `(code << 8)` for an exit, the
    /// signal number for a signal death, `(stop_signal << 8) | 0x7f` for a job-control stop and
    /// `0xffff` for a continue. The stop and continue words are what the bridge forwards to a
    /// guest `wait4`/`waitid` without re-encoding them.
    pub fn decode(pid: u32, raw: i32) -> HostExit {
        if raw == 0xffff {
            return HostExit {
                pid,
                wait_status: raw,
                status: ProcStatus::Running,
                continued: true,
                rusage: Rusage::default(),
            };
        }
        let signal = raw & 0x7f;
        let status = if signal == 0 {
            ProcStatus::Exited {
                code: (raw >> 8) & 0xff,
                signal: None,
            }
        } else if signal == 0x7f {
            ProcStatus::Stopped {
                signal: (raw >> 8) & 0xff,
            }
        } else {
            ProcStatus::Exited {
                code: 128 + (signal & 0x7f),
                signal: Some(signal & 0x7f),
            }
        };
        HostExit {
            pid,
            wait_status: raw,
            status,
            continued: false,
            rusage: Rusage::default(),
        }
    }
}

mod sys {
    use core::ffi::c_int;

    /// glibc's `pthread_attr_t` on x86_64 Linux: 56 bytes, 8-byte aligned.
    #[repr(C)]
    pub struct PthreadAttr {
        pub _opaque: [u64; 7],
    }

    unsafe extern "C" {
        pub fn pthread_attr_init(attr: *mut PthreadAttr) -> c_int;
        pub fn pthread_attr_destroy(attr: *mut PthreadAttr) -> c_int;
        pub fn pthread_attr_setstacksize(attr: *mut PthreadAttr, size: usize) -> c_int;
        pub fn pthread_attr_setdetachstate(attr: *mut PthreadAttr, state: c_int) -> c_int;
        pub fn pthread_create(
            thread: *mut core::ffi::c_ulong,
            attr: *const PthreadAttr,
            start: extern "C" fn(*mut core::ffi::c_void) -> *mut core::ffi::c_void,
            arg: *mut core::ffi::c_void,
        ) -> c_int;
        pub fn prctl(option: c_int, ...) -> c_int;
        pub fn fork() -> c_int;
        pub fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
        pub fn kill(pid: c_int, sig: c_int) -> c_int;
        pub fn setpgid(pid: c_int, pgid: c_int) -> c_int;
        pub fn setsid() -> c_int;
        pub fn getsid(pid: c_int) -> c_int;
        pub fn signal(signo: c_int, handler: usize) -> usize;
        pub fn raise(signo: c_int) -> c_int;
        pub fn pthread_sigmask(how: c_int, set: *const SigSet, old: *mut SigSet) -> c_int;
        pub fn sigemptyset(set: *mut SigSet) -> c_int;
        pub fn sigaddset(set: *mut SigSet, signo: c_int) -> c_int;
        pub fn sigaction(signo: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
        pub fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut core::ffi::c_void;
    }

    /// Linux sigset_t on 64-bit glibc: 1024 bits, 128 bytes.
    #[repr(C)]
    pub struct SigSet {
        pub bits: [u64; 16],
    }

    /// glibc's `struct sigaction` on 64-bit Linux: handler, mask, flags, restorer.
    ///
    /// The kernel's own layout is handler/flags/restorer/mask; `sigaction(3)` is the libc
    /// wrapper, so the field order here has to be glibc's, not the kernel's.
    #[repr(C)]
    pub struct SigAction {
        pub handler: usize,
        pub mask: [u64; 16],
        pub flags: c_int,
        pub restorer: usize,
    }

    /// The part of the host `siginfo_t` a forwarding handler reads.
    ///
    /// The kernel's `siginfo_t` is 128 bytes; `si_pid`/`si_uid` start at offset 16 on every
    /// 64-bit Linux ABI because the `_sifields` union is 8-byte aligned after three ints.
    #[repr(C)]
    pub struct SigInfo {
        pub signo: c_int,
        pub errno: c_int,
        pub code: c_int,
        pub _pad: c_int,
        pub pid: c_int,
        pub uid: core::ffi::c_uint,
        pub _rest: [u8; 104],
    }
}

/// The body of a host thread started by [spawn_thread].
type ThreadBody = Box<dyn FnOnce() + Send + 'static>;

extern "C" fn thread_entry(arg: *mut core::ffi::c_void) -> *mut core::ffi::c_void {
    // SAFETY: `arg` is the `Box<(name, body)>` that `spawn_thread` leaked for this thread
    // alone.
    let (name, body) = *unsafe { Box::from_raw(arg.cast::<([u8; 16], ThreadBody)>()) };
    const PR_SET_NAME: c_int = 15;
    // SAFETY: the name is a live NUL-terminated buffer of at most 16 bytes.
    unsafe { sys::prctl(PR_SET_NAME, name.as_ptr() as usize, 0usize, 0usize, 0usize) };
    // A panic must not unwind into libc's thread start: the hook has printed it, the thread
    // ends, as a `std::thread` would.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
    core::ptr::null_mut()
}

/// Start a detached host thread that runs `body` on a stack of `stack_size` bytes, named
/// `name` (at most 15 bytes are kept). An error is the `pthread_create` error number.
///
/// This is `pthread_create`, on purpose not `std::thread`: std registers every thread it
/// starts in a table for its stack-overflow handler, under a private mutex that it takes when
/// the thread starts, when it ends, and in `std::process::exit`. A guest `fork` from a
/// sibling thread ([fork]) cannot wait for host threads that are starting or ending (they are
/// not running guest code), so it could copy that mutex while one of them held it, and the
/// child then blocked for good the first time it started a thread or exited. Threads made
/// here never touch that table; what libc itself locks around thread start and exit, its
/// `fork` puts back in order in the child.
pub fn spawn_thread(stack_size: usize, name: &str, body: ThreadBody) -> Result<(), i32> {
    let mut short = [0u8; 16];
    let len = name.len().min(15);
    short[..len].copy_from_slice(&name.as_bytes()[..len]);
    let arg = Box::into_raw(Box::new((short, body)));
    const PTHREAD_CREATE_DETACHED: c_int = 1;
    let mut attr = sys::PthreadAttr { _opaque: [0; 7] };
    let mut thread: core::ffi::c_ulong = 0;
    // SAFETY: `attr` is initialised before use and destroyed after; the start routine takes
    // ownership of `arg` only when the thread was created.
    let result = unsafe {
        sys::pthread_attr_init(&mut attr);
        sys::pthread_attr_setstacksize(&mut attr, stack_size);
        sys::pthread_attr_setdetachstate(&mut attr, PTHREAD_CREATE_DETACHED);
        let result = sys::pthread_create(&mut thread, &attr, thread_entry, arg.cast());
        sys::pthread_attr_destroy(&mut attr);
        result
    };
    if result != 0 {
        // SAFETY: no thread was created, so the argument is still this function's.
        drop(unsafe { Box::from_raw(arg) });
        return Err(result);
    }
    Ok(())
}

/// Fork the emulator process.
///
/// The child gets a copy-on-write copy of the whole address space, including the guest's
/// [`HostSpace`](rox_mem::HostSpace) mappings and the translated code. Callers must reset any
/// shared, executable state (the JIT code cache is a shared memfd mapping) before it runs guest
/// code in the child; the CLI does so at the fork syscall boundary.
pub fn fork() -> Result<Forked, i32> {
    // SAFETY: fork has no preconditions beyond the single-threaded requirement documented on
    // the module. The call is the definition of the operation being wrapped.
    let result = unsafe { sys::fork() };
    if result < 0 {
        Err(host::errno())
    } else if result == 0 {
        Ok(Forked::Child)
    } else {
        Ok(Forked::Parent(result as u32))
    }
}

/// Reap one child, or report that none is ready.
///
/// `pid` follows `waitpid`'s selectors: a positive pid names one child, `-1` any child, `0`
/// children in the caller's process group and a negative value names a process group. With
/// [`wait::WUNTRACED`] a stopped child is reported too, and with [`wait::WCONTINUED`] a child
/// that continued after a stop. Returns `Ok(None)` when `options & WNOHANG` is set and nothing
/// is ready.
pub fn waitpid(pid: i32, options: i32) -> Result<Option<HostExit>, i32> {
    let mut status: c_int = 0;
    // SAFETY: status is a live, correctly sized output buffer for waitpid, which either writes
    // it or reports an error.
    let result = unsafe { sys::waitpid(pid, &mut status, options) };
    if result < 0 {
        Err(host::errno())
    } else if result == 0 {
        Ok(None)
    } else {
        Ok(Some(HostExit::decode(result as u32, status)))
    }
}

/// Send a host signal.
pub fn kill(pid: i32, sig: i32) -> Result<(), i32> {
    // SAFETY: kill only inspects its arguments; the signal number is validated by the caller.
    let result = unsafe { sys::kill(pid, sig) };
    if result < 0 {
        Err(host::errno())
    } else {
        Ok(())
    }
}

/// Move a process into a process group.
pub fn setpgid(pid: i32, pgid: i32) -> Result<(), i32> {
    // SAFETY: setpgid has no preconditions beyond valid ids, which the kernel checks.
    let result = unsafe { sys::setpgid(pid, pgid) };
    if result < 0 {
        Err(host::errno())
    } else {
        Ok(())
    }
}

/// Start a new session; the calling process becomes its leader.
pub fn setsid() -> Result<u32, i32> {
    // SAFETY: setsid has no preconditions; the kernel reports an error for a group leader.
    let result = unsafe { sys::setsid() };
    if result < 0 {
        Err(host::errno())
    } else {
        Ok(result as u32)
    }
}

/// Terminate the emulator process with `signo`, the way the guest process ended.
///
/// A forked guest process that dies from a signal must be reported to its parent as a signal
/// death (`WIFSIGNALED`), not as an exit with `128 + signo`. Resetting the disposition and
/// unblocking the signal first matters for `SIGPIPE`, which the emulator blocks so a guest pipe
/// write can report `EPIPE` instead of killing the host.
pub fn die_by_signal(signo: i32) -> ! {
    // SAFETY: the signal number is a validated guest signal and the sigset is a correctly sized
    // value. The calls only change this process's disposition and mask before raising.
    unsafe {
        let default: usize = 0; // SIG_DFL
        sys::signal(signo, default);
        let mut set = sys::SigSet { bits: [0u64; 16] };
        sys::sigemptyset(&mut set);
        const SIG_SETMASK: i32 = 2;
        sys::pthread_sigmask(SIG_SETMASK, &set, core::ptr::null_mut());
        sys::raise(signo);
    }
    std::process::exit(128 + (signo & 0x7f))
}

/// Stop the calling process with `signo` until a `SIGCONT` arrives.
///
/// The signal is reset to its default action and unblocked first, so a guest job-control stop
/// is observed by the parent exactly as the kernel stopped child would be: `WIFSTOPPED` with
/// `WSTOPSIG` equal to `signo`, and a later `WCONTINUED` when it resumes. Returning from this
/// function means a `SIGCONT` has resumed the host process.
pub fn stop_self(signo: i32) {
    // SAFETY: the signal number is a validated job-control signal, the sigset is correctly
    // sized, and the calls only change this process's disposition and mask before raising.
    unsafe {
        let default: usize = 0; // SIG_DFL
        sys::signal(signo, default);
        let mut set = sys::SigSet { bits: [0u64; 16] };
        sys::sigemptyset(&mut set);
        sys::sigaddset(&mut set, signo);
        const SIG_UNBLOCK: i32 = 1;
        let _ = sys::pthread_sigmask(SIG_UNBLOCK, &set, core::ptr::null_mut());
        let _ = sys::raise(signo);
    }
}

/// Make `pgrp` the host foreground process group of the terminal behind `fd`.
///
/// The guest model has already applied Linux's `tty_check_change` (a background caller was
/// stopped or got `EIO` before getting here), so the host's own `SIGTTOU` for a background
/// caller is blocked around the call. This is the host half of a guest `TIOCSPGRP`: the
/// kernel's line discipline sends `SIGINT`/`SIGTSTP`/`SIGWINCH` for Ctrl-C, Ctrl-Z and a
/// resize to the *host* foreground group, so it must name the guest's foreground job.
/// Errors (the terminal is not the host session's controlling terminal) are returned and
/// normally ignored by the caller.
pub fn tcsetpgrp_host(fd: i32, pgrp: i32) -> Result<(), i32> {
    const TIOCSPGRP: core::ffi::c_long = 0x5410;
    const SIG_BLOCK: i32 = 0;
    const SIG_SETMASK: i32 = 2;
    let mut value = pgrp;
    // SAFETY: the sigsets are correctly sized values owned by this frame, and the ioctl
    // argument is a valid pointer to an int as TIOCSPGRP requires.
    unsafe {
        let mut set = sys::SigSet { bits: [0u64; 16] };
        let mut old = sys::SigSet { bits: [0u64; 16] };
        sys::sigemptyset(&mut set);
        sys::sigaddset(&mut set, crate::signal::SIGTTOU);
        let _ = sys::pthread_sigmask(SIG_BLOCK, &set, &mut old);
        let result = host::ioctl_ptr(fd, TIOCSPGRP, (&mut value as *mut i32).cast());
        let _ = sys::pthread_sigmask(SIG_SETMASK, &old, core::ptr::null_mut());
        result.map(|_| ())
    }
}

/// Make the terminal behind `fd` the host controlling terminal of the calling session leader.
///
/// The host half of a guest `TIOCSCTTY` (guest `setsid` is mirrored with a host `setsid`), so
/// that the kernel's job-control signals for this terminal reach the guest's session.
pub fn tiocsctty_host(fd: i32) -> Result<(), i32> {
    const TIOCSCTTY: core::ffi::c_long = 0x540E;
    host::ioctl_ptr(fd, TIOCSCTTY, core::ptr::null_mut()).map(|_| ())
}

/// `O_CLOEXEC`/`O_NONBLOCK` in the guest ABI this bridge installs descriptors for.
pub const O_CLOEXEC: i32 = 0o2000000;
/// Non-blocking mode, identical on the host and the guest.
pub const O_NONBLOCK: i32 = 0o4000;

/// Duplicate a host descriptor, optionally with `FD_CLOEXEC`.
pub fn dup_fd(fd: i32, cloexec: bool) -> Result<i32, i32> {
    if cloexec {
        host::fcntl_fd(fd, host::F_DUPFD_CLOEXEC, 3)
    } else {
        host::dup_fd(fd)
    }
}

/// Set or clear `O_NONBLOCK` on a host descriptor.
pub fn set_nonblock(fd: i32, enable: bool) -> Result<(), i32> {
    let status = host::fcntl_fd(fd, host::F_GETFL, 0)?;
    let status = if enable {
        status | host::O_NONBLOCK
    } else {
        status & !host::O_NONBLOCK
    };
    host::fcntl_fd(fd, host::F_SETFL, i64::from(status)).map(|_| ())
}

/// Map one anonymous `MAP_SHARED` region, zeroed, that a forked child inherits.
///
/// The bridge keeps its per-session terminal state (which session owns a terminal and which
/// process group is in the foreground) here. A plain heap allocation would be copied by
/// `fork`, so a foreground-group change in the parent would never reach a child that was
/// already running. The region lives for the rest of the process; callers never unmap it,
/// which also keeps the pointer valid in every fork child.
pub fn map_shared_zeroed(len: usize) -> Result<*mut u8, i32> {
    const PROT_READ_WRITE: i32 = 1 | 2;
    const MAP_SHARED_ANONYMOUS: i32 = 1 | 0x20;
    // SAFETY: mmap with MAP_ANONYMOUS ignores the descriptor and offset; the returned pointer
    // is checked against MAP_FAILED and is owned by the caller for the process lifetime.
    let pointer = unsafe {
        sys::mmap(
            core::ptr::null_mut(),
            len,
            PROT_READ_WRITE,
            MAP_SHARED_ANONYMOUS,
            -1,
            0,
        )
    };
    if pointer as isize == -1 {
        Err(host::errno())
    } else {
        Ok(pointer as *mut u8)
    }
}

/// The calling process's host pid, which is also its guest pid in the bridge.
pub fn pid() -> u32 {
    host::pid() as u32
}

/// The calling process's host parent pid, which is also the guest parent pid in the bridge.
pub fn ppid() -> u32 {
    host::ppid() as u32
}

/// Create a pipe whose ends are owned by the caller; the write end is inherited across a fork.
pub fn pipe() -> Result<(i32, i32), i32> {
    host::pipe2_fds(0)
}

/// Read from a host descriptor.
pub fn read(fd: i32, buf: &mut [u8]) -> Result<usize, i32> {
    host::read_fd(fd, buf)
}

/// Write to a host descriptor.
pub fn write(fd: i32, buf: &[u8]) -> Result<usize, i32> {
    host::write_fd(fd, buf)
}

/// Close a host descriptor, ignoring an error (the fd is gone either way).
pub fn close(fd: i32) {
    let _ = host::close_fd(fd);
}

// ---------------------------------------------------------------------------
// Guest signal forwarding
// ---------------------------------------------------------------------------

/// Whether a guest signal's disposition is mirrored onto the host process.
///
/// SIGCHLD comes from the bridge's own child table and SIGPIPE is both blocked in the
/// emulator and raised by the write path, so mirroring either would duplicate the delivery.
/// SIGKILL/SIGSTOP can never carry a handler and are rejected by rt_sigaction anyway.
const fn mirrored(signo: i32) -> bool {
    signo >= 1
        && signo <= crate::signal::NSIG as i32
        && signo != crate::signal::SIGCHLD
        && signo != crate::signal::SIGPIPE
        && signo != crate::signal::SIGKILL
        && signo != crate::signal::SIGSTOP
}

/// Bits of the packed record that carry the sender pid; Linux caps pids at 2^22.
const PID_BITS: u32 = 22;
const PID_MASK: u64 = (1 << PID_BITS) - 1;

/// Pack the sender identity of one forwarded signal into a single atomic word.
///
/// A standard signal coalesces while it is pending, so one record per signal number is enough;
/// a zero word means "nothing pending". The sender pid is never zero for kill(2), so zero is
/// unambiguous. si_code is stored as its signed-byte bit pattern.
const fn pack(pid: u32, uid: u32, code: i32) -> u64 {
    (pid as u64 & PID_MASK)
        | ((uid as u64) << PID_BITS)
        | (((code as u8) as u64) << (PID_BITS + 32))
}

/// Unpack a record written by pack into (pid, uid, code).
const fn unpack(packed: u64) -> (u32, u32, i32) {
    (
        (packed & PID_MASK) as u32,
        ((packed >> PID_BITS) & 0xFFFF_FFFF) as u32,
        ((packed >> (PID_BITS + 32)) as u8) as i8 as i32,
    )
}

/// One forwarded signal, as the guest dispatcher receives it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Forwarded {
    /// The guest signal number.
    pub signo: i32,
    /// si_pid: the host (and therefore guest) pid that called kill(2).
    pub pid: u32,
    /// si_uid: the sender's real uid.
    pub uid: u32,
    /// si_code: SI_USER, SI_TKILL or SI_KERNEL.
    pub code: i32,
}

/// Pending forwarded records, indexed by signal number.
static FORWARDED: [AtomicU64; crate::signal::NSIG + 1] =
    [const { AtomicU64::new(0) }; crate::signal::NSIG + 1];

/// Bit signo - 1 is set when FORWARDED holds a record for that signal.
static FORWARDED_MASK: AtomicU64 = AtomicU64::new(0);

/// Bit signo - 1 is set when this process installed a host disposition for that signal.
///
/// Only those dispositions are ever restored, so the bridge never clobbers a handler that the
/// host program embedding rox installed for itself.
static MIRRORED: AtomicU64 = AtomicU64::new(0);

/// Host-side handler for a signal the guest catches.
///
/// It runs asynchronously on the dispatcher thread. Everything it touches is a lock-free
/// atomic, which is the only kind of shared state a signal handler may use; the guest signal
/// itself is then queued by the dispatcher at its next checkpoint. If the host delivers a
/// *synchronous* fault code instead of a kill(2) code, the fault belongs to the emulator
/// rather than to another guest process: the default action is restored and re-raised so a
/// rox bug still terminates the process instead of turning into a guest signal.
extern "C" fn forward(signo: c_int, info: *mut sys::SigInfo, context: *mut core::ffi::c_void) {
    if !mirrored(signo) {
        return;
    }
    let (pid, uid, code) = if info.is_null() {
        (0, 0, crate::signal::SI_KERNEL)
    } else {
        // SAFETY: the kernel passes a valid siginfo_t to a SA_SIGINFO handler; the struct only
        // reads the leading fields, which are identical for every siginfo union member.
        let info = unsafe { &*info };
        (info.pid.max(0) as u32, info.uid, info.code)
    };
    if is_emulator_fault(signo, code) {
        if run_fault_hook(signo, context) {
            return;
        }
        // SAFETY: sigaction and raise are async-signal-safe; restoring the default action for
        // this one signal makes a real host fault terminate the emulator as it would without
        // this handler. A guest handler for the same number would otherwise swallow it.
        unsafe {
            let default = sys::SigAction {
                handler: 0,
                mask: [0u64; 16],
                flags: 0,
                restorer: 0,
            };
            let _ = sys::sigaction(signo, &default, core::ptr::null_mut());
            let _ = sys::raise(signo);
        }
        return;
    }
    let slot = &FORWARDED[signo as usize];
    // A standard signal coalesces while pending, so keep the first sender and only record a
    // later one when nothing is queued. Release publishes the record before the mask bit.
    let _ = slot.compare_exchange(
        0,
        pack(pid, uid, code),
        Ordering::Release,
        Ordering::Relaxed,
    );
    FORWARDED_MASK.fetch_or(1u64 << (signo - 1), Ordering::Release);
    let notify = FORWARD_NOTIFY.load(Ordering::Relaxed);
    if notify != 0 {
        // SAFETY: only [set_forward_notify] stores here, and it stores a `fn()`.
        let notify: fn() = unsafe { core::mem::transmute(notify) };
        notify();
    }
    // A thread that was about to block (or that the kernel is about to restart, for a guest
    // handler with SA_RESTART) comes back with EINTR instead, so its dispatcher sees the
    // record now and not when the call ends on its own.
    // SAFETY: the kernel passes the interrupted thread's ucontext_t to a SA_SIGINFO handler.
    unsafe { safe_syscall_rewind(context) };
}

// ---------------------------------------------------------------------------
// The safe-syscall stub and the kick signal (parallel threads)
// ---------------------------------------------------------------------------

// `rox_safe_syscall(flag, number, a0..a5)`: one host system call that a signal handler can
// always turn into an `EINTR` return. Between `rox_safe_syscall_start` and
// `rox_safe_syscall_end` the call has not completed: either the `syscall` instruction was
// not reached yet, or the kernel backed the instruction pointer up to it to restart the
// call after the handler. A handler that finds the interrupted RIP in that range moves it to
// `rox_safe_syscall_eintr` ([safe_syscall_rewind]). The stub also tests `*flag` itself, for
// a request that was posted before it was entered. Nothing is pushed, so every RIP in the
// range has the return address at the top of the stack.
core::arch::global_asm!(
    ".pushsection .text.rox_safe_syscall,\"ax\",@progbits",
    ".globl rox_safe_syscall",
    ".hidden rox_safe_syscall",
    ".type rox_safe_syscall,@function",
    ".globl rox_safe_syscall_start",
    ".hidden rox_safe_syscall_start",
    ".globl rox_safe_syscall_end",
    ".hidden rox_safe_syscall_end",
    ".globl rox_safe_syscall_eintr",
    ".hidden rox_safe_syscall_eintr",
    "rox_safe_syscall:",
    "rox_safe_syscall_start:",
    "cmp byte ptr [rdi], 0",
    "jne rox_safe_syscall_eintr",
    "mov rax, rsi",
    "mov rdi, rdx",
    "mov rsi, rcx",
    "mov rdx, r8",
    "mov r10, r9",
    "mov r8, qword ptr [rsp + 8]",
    "mov r9, qword ptr [rsp + 16]",
    "syscall",
    "rox_safe_syscall_end:",
    "ret",
    "rox_safe_syscall_eintr:",
    "mov rax, -4",
    "ret",
    ".size rox_safe_syscall, . - rox_safe_syscall",
    ".popsection",
);

unsafe extern "C" {
    fn rox_safe_syscall(
        flag: *const u8,
        number: i64,
        a0: u64,
        a1: u64,
        a2: u64,
        a3: u64,
        a4: u64,
        a5: u64,
    ) -> i64;
    static rox_safe_syscall_start: u8;
    static rox_safe_syscall_end: u8;
    static rox_safe_syscall_eintr: u8;
}

/// Offset of the saved RIP in the kernel's x86-64 `ucontext_t` (`uc_mcontext.gregs[REG_RIP]`).
const UCONTEXT_RIP: usize = 40 + 16 * 8;

/// The host signal that brings a thread of the parallel runtime out of a blocking host call.
///
/// Its handler does nothing but the stub rewind, it is installed without `SA_RESTART`, and no
/// host thread ever blocks it. Guest signals between threads of one process never reach the
/// host, so the guest keeps its own signal 64; only a signal 64 from *another* process has to
/// share the host number, and [kick_entry] tells the two apart by the sender.
pub const SIG_KICK: i32 = 64;

/// Whether [install_kick] ran in this process (or an ancestor it was forked from).
static KICK_INSTALLED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Whether the guest catches signal 64 itself (see [SIG_KICK]).
static KICK_GUEST_CAUGHT: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Make one host system call through the safe-syscall stub.
///
/// Returns the kernel's result (a negative errno on failure). The result is `-EINTR` without
/// the call having had any effect when `*flag` was non-zero on entry, or when a [SIG_KICK] or
/// a forwarded guest signal arrived before the kernel completed the call; a call that already
/// completed keeps its result.
///
/// # Safety
///
/// `flag` must point to a byte that stays readable for the call (other threads and signal
/// handlers may write it atomically). The caller answers for the system call's arguments and
/// effects as with [crate::raw_syscall].
pub unsafe fn safe_syscall(flag: *const u8, number: i64, args: [u64; 6]) -> i64 {
    // SAFETY: forwarded to the caller; the stub follows the C calling convention.
    unsafe {
        rox_safe_syscall(
            flag, number, args[0], args[1], args[2], args[3], args[4], args[5],
        )
    }
}

/// The signal-handler half of [safe_syscall]: when the interrupted thread is inside the stub
/// and its call has not completed, make it return `-EINTR`. Async-signal-safe.
///
/// # Safety
///
/// `context` is null or the `ucontext_t` the kernel passed to a `SA_SIGINFO` handler.
pub unsafe fn safe_syscall_rewind(context: *mut core::ffi::c_void) {
    if context.is_null() {
        return;
    }
    // SAFETY: the kernel's ucontext_t holds the saved general registers at this offset, and
    // restores RIP from the slot when the handler returns.
    unsafe {
        let rip = context.cast::<u8>().add(UCONTEXT_RIP).cast::<u64>();
        let at = rip.read_unaligned();
        let start = &raw const rox_safe_syscall_start as u64;
        let end = &raw const rox_safe_syscall_end as u64;
        if at >= start && at < end {
            rip.write_unaligned(&raw const rox_safe_syscall_eintr as u64);
        }
    }
}

/// Host handler of [SIG_KICK].
extern "C" fn kick_entry(signo: c_int, info: *mut sys::SigInfo, context: *mut core::ffi::c_void) {
    // SAFETY: the kernel passes the interrupted thread's ucontext_t.
    unsafe { safe_syscall_rewind(context) };
    if info.is_null() {
        return;
    }
    // SAFETY: the kernel passes a valid siginfo_t to a SA_SIGINFO handler.
    let (code, sender) = unsafe { ((*info).code, (*info).pid) };
    if code == SI_TIMER {
        // The host timer behind the guest's timers ([arm_kick_timer]) expired: whichever
        // thread took the signal goes to its dispatcher, which queues the guest's signals.
        TIMER_DUE.store(true, Ordering::SeqCst);
        let notify = FORWARD_NOTIFY.load(Ordering::Relaxed);
        if notify != 0 {
            // SAFETY: only [set_forward_notify] stores here, and it stores a `fn()`.
            let notify: fn() = unsafe { core::mem::transmute(notify) };
            notify();
        }
        return;
    }
    if !KICK_GUEST_CAUGHT.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: getpid takes no arguments (the cached pid may be stale in a signal handler
    // that runs between a fork and the cache's refresh).
    let own = unsafe { crate::raw_syscall(39, [0; 6]) } as c_int;
    if code == crate::signal::SI_TKILL && sender == own {
        return;
    }
    // Another process sent the guest's signal 64.
    forward(signo, info, context);
}

/// Install the [SIG_KICK] handler (idempotent; a fork child inherits it).
pub fn install_kick() {
    let action = sys::SigAction {
        handler: kick_entry as usize,
        mask: [0u64; 16],
        flags: crate::signal::SA_SIGINFO as c_int,
        restorer: 0,
    };
    // SAFETY: action is a correctly sized, fully initialised glibc sigaction.
    let _ = unsafe { sys::sigaction(SIG_KICK, &action, core::ptr::null_mut()) };
    KICK_INSTALLED.store(true, Ordering::SeqCst);
}

/// Install the [SIG_KICK] handler for the cooperative scheduler's preemption tick
/// (idempotent; a fork child inherits it).
///
/// The cooperative runtime has one host thread, which makes ordinary host calls outside the
/// safe-syscall stub, so unlike [install_kick] the handler restarts an interrupted call
/// (`SA_RESTART`): the tick only has to reach generated code. A handler the guest already
/// mirrored onto host signal 64 is kept reachable through [kick_entry]'s forwarding.
pub fn install_tick() {
    if KICK_INSTALLED.load(Ordering::SeqCst) {
        return;
    }
    let bit = 1u64 << (SIG_KICK - 1);
    // The host disposition is the tick's from here on: it must not be restored to the default
    // (which terminates) by [reset_signal_forwarding] while the timer can still fire.
    if MIRRORED.fetch_and(!bit, Ordering::Relaxed) & bit != 0 {
        KICK_GUEST_CAUGHT.store(true, Ordering::Relaxed);
    }
    let action = sys::SigAction {
        handler: kick_entry as usize,
        mask: [0u64; 16],
        flags: (crate::signal::SA_SIGINFO | crate::signal::SA_RESTART) as c_int,
        restorer: 0,
    };
    // SAFETY: action is a correctly sized, fully initialised glibc sigaction.
    let _ = unsafe { sys::sigaction(SIG_KICK, &action, core::ptr::null_mut()) };
    KICK_INSTALLED.store(true, Ordering::SeqCst);
}

/// Set by [child_entry] when a child of this host process changed state.
static CHILD_DUE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Whether a host `SIGCHLD` arrived since the last [take_child_due].
pub fn child_due() -> bool {
    CHILD_DUE.load(Ordering::SeqCst)
}

/// Claim the child state change [child_due] reports.
pub fn take_child_due() -> bool {
    CHILD_DUE.swap(false, Ordering::SeqCst)
}

/// Host handler of `SIGCHLD` in the parallel runtime: the thread that takes it leaves
/// generated code or its blocking call and harvests the child, which is how a guest
/// `SIGCHLD` handler (or a sibling's `wait4`) learns of an exit while every thread sleeps.
extern "C" fn child_entry(
    _signo: c_int,
    _info: *mut sys::SigInfo,
    context: *mut core::ffi::c_void,
) {
    // SAFETY: the kernel passes the interrupted thread's ucontext_t.
    unsafe { safe_syscall_rewind(context) };
    CHILD_DUE.store(true, Ordering::SeqCst);
    let notify = FORWARD_NOTIFY.load(Ordering::Relaxed);
    if notify != 0 {
        // SAFETY: only [set_forward_notify] stores here, and it stores a `fn()`.
        let notify: fn() = unsafe { core::mem::transmute(notify) };
        notify();
    }
}

/// Install the host `SIGCHLD` handler of the parallel runtime (idempotent; a fork child
/// inherits it). The guest's own `SIGCHLD` disposition is not mirrored onto the host (the
/// bridge derives the guest signal from its child table), so the host default is what this
/// replaces; a host disposition somebody else set (`SIG_IGN`, a handler of an embedding
/// program) is left alone.
///
/// `SA_RESTART` keeps every ordinary host call of the emulator transparent to the signal. A
/// call made through the safe-syscall stub still ends: the kernel backs the interrupted RIP
/// up to the `syscall` instruction, which is inside the range the handler rewinds.
pub fn install_child_kick() {
    let mut old = sys::SigAction {
        handler: 0,
        mask: [0u64; 16],
        flags: 0,
        restorer: 0,
    };
    // SAFETY: old is a correctly sized glibc sigaction the call fills in.
    if unsafe { sys::sigaction(crate::signal::SIGCHLD, core::ptr::null(), &mut old) } != 0
        || old.handler != 0
    {
        return;
    }
    let action = sys::SigAction {
        handler: child_entry as usize,
        mask: [0u64; 16],
        flags: (crate::signal::SA_SIGINFO | crate::signal::SA_RESTART) as c_int,
        restorer: 0,
    };
    // SAFETY: action is a correctly sized, fully initialised glibc sigaction.
    let _ = unsafe { sys::sigaction(crate::signal::SIGCHLD, &action, core::ptr::null_mut()) };
}

/// `si_code` of a signal a POSIX timer sent.
const SI_TIMER: c_int = -2;

/// Set by [kick_entry] when the host timer of [arm_kick_timer] expired.
static TIMER_DUE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// The host timers of [arm_kick_timer] and [arm_cpu_kick_timer]: for each, the pid that
/// created it and its id plus one.
static KICK_TIMER: [[AtomicU64; 2]; 2] = [
    [AtomicU64::new(0), AtomicU64::new(0)],
    [AtomicU64::new(0), AtomicU64::new(0)],
];

/// Whether the host timer expired since the last [take_timer_due].
pub fn timer_due() -> bool {
    TIMER_DUE.load(Ordering::SeqCst)
}

/// Claim the expiry [timer_due] reports.
pub fn take_timer_due() -> bool {
    TIMER_DUE.swap(false, Ordering::SeqCst)
}

/// Arm the process's host timer to send [SIG_KICK] at `deadline_ns` on `CLOCK_MONOTONIC`
/// (`None` disarms it). The thread that takes the signal leaves generated code or its
/// blocking call, and [timer_due] tells its dispatcher why: this is how a guest timer
/// reaches a process whose threads all compute or sleep.
///
/// Not thread-safe: the parallel runtime calls it under its process lock. A fork child has
/// no timer (the kernel does not copy them) and creates its own on first use.
pub fn arm_kick_timer(deadline_ns: Option<u64>) {
    arm_kick_timer_on(0, 1, deadline_ns);
}

/// [arm_kick_timer] on the process's CPU-time clock (`CLOCK_PROCESS_CPUTIME_ID`), for the
/// guest's `ITIMER_PROF` and `ITIMER_VIRTUAL`: `deadline_ns` is CPU time consumed by this
/// host process, which in the parallel runtime is the guest process's.
pub fn arm_cpu_kick_timer(deadline_ns: Option<u64>) {
    arm_kick_timer_on(1, 2, deadline_ns);
}

fn arm_kick_timer_on(slot: usize, clock: u64, deadline_ns: Option<u64>) {
    const SYS_GETPID: i64 = 39;
    const SYS_TIMER_CREATE: i64 = 222;
    const SYS_TIMER_SETTIME: i64 = 223;
    const TIMER_ABSTIME: u64 = 1;
    // SAFETY: getpid takes no arguments.
    let pid = unsafe { crate::raw_syscall(SYS_GETPID, [0; 6]) } as u64;
    if KICK_TIMER[slot][0].load(Ordering::Relaxed) != pid {
        if deadline_ns.is_none() {
            return;
        }
        // struct sigevent: sigev_value (8 bytes), sigev_signo, sigev_notify (SIGEV_SIGNAL = 0).
        let mut event = [0u64; 8];
        event[1] = SIG_KICK as u64;
        let mut id: i32 = 0;
        // SAFETY: both pointers are live locals of the sizes the kernel reads and writes.
        let ret = unsafe {
            crate::raw_syscall(
                SYS_TIMER_CREATE,
                [clock, event.as_ptr() as u64, &raw mut id as u64, 0, 0, 0],
            )
        };
        if ret != 0 {
            return;
        }
        KICK_TIMER[slot][1].store(id as u64 + 1, Ordering::Relaxed);
        KICK_TIMER[slot][0].store(pid, Ordering::Relaxed);
    }
    let id = KICK_TIMER[slot][1].load(Ordering::Relaxed) - 1;
    // struct itimerspec: it_interval, it_value; a zero value disarms.
    let mut spec = [0i64; 4];
    if let Some(deadline) = deadline_ns {
        // An absolute time of zero would disarm instead of firing at once.
        let deadline = deadline.max(1);
        spec[2] = (deadline / 1_000_000_000) as i64;
        spec[3] = (deadline % 1_000_000_000) as i64;
    }
    // SAFETY: the itimerspec is a live local.
    unsafe {
        crate::raw_syscall(
            SYS_TIMER_SETTIME,
            [id, TIMER_ABSTIME, spec.as_ptr() as u64, 0, 0, 0],
        )
    };
}

/// Send [SIG_KICK] to the host thread `tid` of this process.
pub fn kick_thread(tid: u32) {
    const SYS_GETPID: i64 = 39;
    const SYS_TGKILL: i64 = 234;
    // SAFETY: getpid and tgkill take no pointers; a thread that is gone reports ESRCH.
    unsafe {
        let pid = crate::raw_syscall(SYS_GETPID, [0; 6]) as u64;
        crate::raw_syscall(SYS_TGKILL, [pid, u64::from(tid), SIG_KICK as u64, 0, 0, 0]);
    }
}

/// The installed forward-notify function as an address, or zero.
static FORWARD_NOTIFY: AtomicUsize = AtomicUsize::new(0);

/// Install (or remove) a function the forwarding handler calls after it recorded a signal.
///
/// It runs in the host signal handler, on whichever host thread took the signal, so it must
/// be async-signal-safe. The parallel runtime uses it to ask the interrupted thread to return
/// to its dispatcher, which then routes the signal.
pub fn set_forward_notify(notify: Option<fn()>) {
    FORWARD_NOTIFY.store(notify.map_or(0, |notify| notify as usize), Ordering::SeqCst);
}

/// Ask the interrupted thread to return to its dispatcher, as the forwarding handler does
/// after recording a signal ([set_forward_notify]). Async-signal-safe; for a fault hook that
/// wants the dispatcher's attention.
pub fn notify_dispatcher() {
    let notify = FORWARD_NOTIFY.load(Ordering::Acquire);
    if notify != 0 {
        // SAFETY: FORWARD_NOTIFY only ever holds zero or a `fn()` stored by
        // set_forward_notify.
        let notify: fn() = unsafe { core::mem::transmute::<usize, fn()>(notify) };
        notify();
    }
}

/// Whether (signo, code) is a host fault rather than a signal sent by a guest process.
///
/// kill(2), tgkill(2) and sigqueue(2) report SI_USER, SI_TKILL and SI_QUEUE; every other code
/// on a synchronous signal number comes from the CPU faulting inside the emulator.
const fn is_emulator_fault(signo: i32, code: i32) -> bool {
    let synchronous = matches!(
        signo,
        crate::signal::SIGSEGV
            | crate::signal::SIGBUS
            | crate::signal::SIGILL
            | crate::signal::SIGFPE
            | crate::signal::SIGTRAP
    );
    synchronous
        && !matches!(
            code,
            crate::signal::SI_USER | crate::signal::SI_TKILL | crate::signal::SI_QUEUE
        )
}

/// Mirror one guest disposition onto the host process.
///
/// A caught signal installs forward(), which queues it for the dispatcher; SIG_IGN installs the
/// host's ignore and SIG_DFL restores the host's default action. A guest handler with
/// SA_RESTART keeps that flag on the host handler, so a blocking host call that the signal
/// interrupts is restarted by the kernel exactly as the guest asked; without it the call
/// reports EINTR and the dispatcher runs the handler at its next checkpoint.
pub fn mirror_signal_action(signo: i32, handler: u64, flags: u32) {
    if !mirrored(signo) {
        return;
    }
    if signo == SIG_KICK && KICK_INSTALLED.load(Ordering::Relaxed) {
        // The host handler stays the kick's; it forwards another process's signal 64 when
        // the guest catches it.
        KICK_GUEST_CAUGHT.store(
            handler != crate::signal::SIG_DFL && handler != crate::signal::SIG_IGN,
            Ordering::Relaxed,
        );
        return;
    }
    let bit = 1u64 << (signo - 1);
    if hooked(signo)
        && FAULT_HOOK.load(Ordering::Relaxed) != 0
        && (handler == crate::signal::SIG_DFL || handler == crate::signal::SIG_IGN)
    {
        // The JIT's fault hook must stay reachable whatever the guest disposition is, so the
        // host keeps fault_entry, which applies the guest's SIG_DFL/SIG_IGN itself.
        MIRRORED.fetch_and(!bit, Ordering::Relaxed);
        if handler == crate::signal::SIG_IGN {
            IGNORED.fetch_or(bit, Ordering::Relaxed);
        } else {
            IGNORED.fetch_and(!bit, Ordering::Relaxed);
        }
        install_fault_entry(signo);
        return;
    }
    if handler == crate::signal::SIG_DFL {
        // The guest default is the host default, but only restore it when an earlier guest
        // disposition replaced it; otherwise a handler the host program installed would be
        // lost.
        if MIRRORED.fetch_and(!bit, Ordering::Relaxed) & bit == 0 {
            return;
        }
        set_host_default(signo);
        return;
    }
    let mut action = sys::SigAction {
        handler: 1, // SIG_IGN
        mask: [0u64; 16],
        flags: 0,
        restorer: 0,
    };
    if handler != crate::signal::SIG_IGN {
        action.handler = forward as usize;
        action.flags = crate::signal::SA_SIGINFO as c_int;
        if flags & crate::signal::SA_RESTART != 0 {
            action.flags |= crate::signal::SA_RESTART as c_int;
        }
    }
    MIRRORED.fetch_or(bit, Ordering::Relaxed);
    // SAFETY: action is a correctly sized, fully initialised glibc sigaction; the kernel
    // validates the signal number, and a failure only leaves the previous disposition.
    let _ = unsafe { sys::sigaction(signo, &action, core::ptr::null_mut()) };
}

// ---------------------------------------------------------------------------
// Host faults raised by generated code
// ---------------------------------------------------------------------------

/// A repair hook for a synchronous host fault (SIGSEGV/SIGBUS, or the SIGFPE/SIGTRAP of an FP
/// exception trap) raised by JIT-generated code.
///
/// It receives the signal number and the host `ucontext_t` of the faulting thread, runs inside
/// the signal handler (so it must be async-signal-safe), and returns true when it rewrote the
/// context so that returning from the handler resumes somewhere that handles the fault, such
/// as a T1 recovery stub that turns it into a precise guest fault.
pub type FaultHook = unsafe fn(signo: i32, context: *mut core::ffi::c_void) -> bool;

/// The installed [FaultHook] as an address, or zero.
static FAULT_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Bit signo - 1 is set when the guest disposition behind fault_entry is SIG_IGN.
static IGNORED: AtomicU64 = AtomicU64::new(0);

/// Signals the fault hook sees: the ones an access through the identity map raises, plus the
/// FP exception trap of generated code (SIGFPE) and the single step that follows a trap at an
/// unrecorded instruction (SIGTRAP); see rox-t1's `T1Config::fp_trap`.
const fn hooked(signo: i32) -> bool {
    matches!(
        signo,
        crate::signal::SIGSEGV
            | crate::signal::SIGBUS
            | crate::signal::SIGFPE
            | crate::signal::SIGTRAP
    )
}

/// The signals [set_fault_hook] routes to the hook.
const HOOKED: [i32; 4] = [
    crate::signal::SIGSEGV,
    crate::signal::SIGBUS,
    crate::signal::SIGFPE,
    crate::signal::SIGTRAP,
];

/// Install (or with None, remove) the JIT fault hook for SIGSEGV, SIGBUS, SIGFPE and SIGTRAP.
///
/// A guest that catches the signal already has forward() installed, which consults the hook
/// for an emulator fault before anything else. For a guest SIG_DFL/SIG_IGN disposition the
/// host gets fault_entry instead, which tries the hook and otherwise behaves like that
/// disposition. Call it after [reset_signal_forwarding].
pub fn set_fault_hook(hook: Option<FaultHook>) {
    FAULT_HOOK.store(hook.map_or(0, |hook| hook as usize), Ordering::SeqCst);
    for signo in HOOKED {
        let bit = 1u64 << (signo - 1);
        if MIRRORED.load(Ordering::Relaxed) & bit != 0 {
            continue;
        }
        if hook.is_some() {
            install_fault_entry(signo);
        } else {
            set_host_default(signo);
        }
    }
}

/// Run the fault hook for a host fault; true when it repaired the context.
fn run_fault_hook(signo: i32, context: *mut core::ffi::c_void) -> bool {
    if !hooked(signo) || context.is_null() {
        return false;
    }
    let hook = FAULT_HOOK.load(Ordering::Acquire);
    if hook == 0 {
        return false;
    }
    // SAFETY: FAULT_HOOK only ever holds zero or a FaultHook stored by set_fault_hook, and the
    // kernel passes the faulting thread's ucontext_t to a SA_SIGINFO handler.
    let hook: FaultHook = unsafe { core::mem::transmute::<usize, FaultHook>(hook) };
    // SAFETY: the hook's contract is exactly this call from a signal handler.
    unsafe { hook(signo, context) }
}

/// Host handler for SIGSEGV/SIGBUS while the guest disposition is SIG_DFL or SIG_IGN.
extern "C" fn fault_entry(signo: c_int, info: *mut sys::SigInfo, context: *mut core::ffi::c_void) {
    let code = if info.is_null() {
        crate::signal::SI_KERNEL
    } else {
        // SAFETY: the kernel passes a valid siginfo_t to a SA_SIGINFO handler.
        unsafe { (*info).code }
    };
    let fault = is_emulator_fault(signo, code);
    if fault && run_fault_hook(signo, context) {
        return;
    }
    if fault {
        report_unrepaired_fault(signo, info, context);
    }
    if !fault && IGNORED.load(Ordering::Relaxed) & (1u64 << (signo - 1)) != 0 {
        // kill(2) of a signal the guest ignores.
        return;
    }
    let default = sys::SigAction {
        handler: 0,
        mask: [0u64; 16],
        flags: 0,
        restorer: 0,
    };
    // SAFETY: sigaction and raise are async-signal-safe. A real host fault re-executes the
    // faulting instruction under the default action, which terminates the emulator exactly as
    // it would without this handler; a signal sent with kill(2) gets the guest's SIG_DFL.
    unsafe {
        let _ = sys::sigaction(signo, &default, core::ptr::null_mut());
        if !fault {
            let _ = sys::raise(signo);
        }
    }
}

/// With `ROX_FAULT_DIAG` set: one line on stderr for a host fault no hook repaired, before
/// the default action ends the emulator. Such a fault is not the guest's (a guest fault in
/// generated code is repaired and delivered as a guest signal): it is the emulator's own
/// crash, which otherwise leaves nothing but the exit status. Async-signal-safe: a buffer on
/// the stack and one `write`.
fn report_unrepaired_fault(signo: c_int, info: *mut sys::SigInfo, context: *mut core::ffi::c_void) {
    static WANTED: AtomicUsize = AtomicUsize::new(0);
    let wanted = match WANTED.load(Ordering::Relaxed) {
        0 => {
            // SAFETY: getenv only reads the environment; a racing setenv is not something
            // the emulator does after start-up.
            let set = !unsafe { getenv(c"ROX_FAULT_DIAG".as_ptr()) }.is_null();
            WANTED.store(if set { 1 } else { 2 }, Ordering::Relaxed);
            set
        }
        state => state == 1,
    };
    if !wanted {
        return;
    }
    unsafe extern "C" {
        fn getenv(name: *const core::ffi::c_char) -> *const core::ffi::c_char;
        fn gettid() -> c_int;
    }
    // SAFETY: the kernel passes a valid siginfo_t (the fault address is the `pid`/`uid`
    // pair's slot of the union) and ucontext_t to a SA_SIGINFO handler.
    let (address, pc) = unsafe {
        (
            if info.is_null() {
                0
            } else {
                info.cast::<u8>().add(16).cast::<u64>().read_unaligned()
            },
            if context.is_null() {
                0
            } else {
                context
                    .cast::<u8>()
                    .add(UCONTEXT_RIP)
                    .cast::<u64>()
                    .read_unaligned()
            },
        )
    };
    let mut line = [0u8; 160];
    let mut len = 0;
    let mut put = |bytes: &[u8]| {
        for &byte in bytes {
            if len < line.len() {
                line[len] = byte;
                len += 1;
            }
        }
    };
    let hex = |value: u64| {
        let mut digits = [0u8; 16];
        for (index, digit) in digits.iter_mut().enumerate() {
            *digit = b"0123456789abcdef"[((value >> (60 - 4 * index)) & 15) as usize];
        }
        digits
    };
    put(b"rox: unrepaired host fault: signal 0x");
    put(&hex(signo as u64)[14..]);
    put(b" address 0x");
    put(&hex(address));
    put(b" host pc 0x");
    put(&hex(pc));
    put(b" tid 0x");
    // SAFETY: gettid has no arguments.
    put(&hex(unsafe { gettid() } as u64)[8..]);
    put(b"\n");
    let _ = write(2, &line[..len]);
}

/// Make fault_entry the host handler for `signo`.
fn install_fault_entry(signo: i32) {
    let action = sys::SigAction {
        handler: fault_entry as usize,
        mask: [0u64; 16],
        flags: crate::signal::SA_SIGINFO as c_int,
        restorer: 0,
    };
    // SAFETY: action is a correctly sized, fully initialised glibc sigaction.
    let _ = unsafe { sys::sigaction(signo, &action, core::ptr::null_mut()) };
}

/// Restore the host default action for one signal.
fn set_host_default(signo: i32) {
    let action = sys::SigAction {
        handler: 0,
        mask: [0u64; 16],
        flags: 0,
        restorer: 0,
    };
    // SAFETY: action is a correctly sized, fully initialised glibc sigaction; the kernel
    // validates the signal number, and a failure only leaves the previous disposition.
    let _ = unsafe { sys::sigaction(signo, &action, core::ptr::null_mut()) };
}

// ---------------------------------------------------------------------------
// Terminal signals for the single-process (T0) runner
// ---------------------------------------------------------------------------

/// The signals a terminal's line discipline (and a resize) sends to its foreground group.
///
/// The T0 runner keeps every guest process inside one host process and never moves the host
/// terminal's foreground group, so the kernel sends these to the emulator itself; the runner
/// re-routes them to the guest's foreground process group.
pub const TTY_SIGNALS: [i32; 4] = [
    crate::signal::SIGINT,
    crate::signal::SIGQUIT,
    crate::signal::SIGTSTP,
    crate::signal::SIGWINCH,
];

/// Whether the terminal behind `fd` is this host process's controlling terminal.
///
/// Only then does the kernel send this process the terminal's job-control signals.
pub fn is_host_ctty(fd: i32) -> bool {
    const TIOCGSID: core::ffi::c_long = 0x5429;
    let mut sid: c_int = 0;
    if host::ioctl_ptr(fd, TIOCGSID, (&mut sid as *mut c_int).cast()).is_err() {
        return false;
    }
    // SAFETY: getsid(0) only reads the calling process's session id.
    sid > 0 && sid == unsafe { sys::getsid(0) }
}

/// Bit signo - 1 is set when a captured terminal signal is waiting to be routed.
static TTY_PENDING: AtomicU64 = AtomicU64::new(0);

/// Bit signo - 1 is set when [`capture_tty_signals`] installed the host handler.
static TTY_CAPTURED: AtomicU64 = AtomicU64::new(0);

extern "C" fn tty_capture(signo: c_int) {
    if (1..=64).contains(&signo) {
        TTY_PENDING.fetch_or(1u64 << (signo - 1), Ordering::Release);
    }
}

/// Catch the terminal signals in this host process so the T0 runner can route them.
///
/// Only a signal whose host disposition is still the default is captured: one the host parent
/// set to ignored (a non-interactive `&` job ignores SIGINT/SIGQUIT) stays ignored, and a
/// handler an embedding program installed is left alone. The handler has no `SA_RESTART`, so
/// a host `read` blocked on the terminal returns `EINTR` and the runner gets control back.
pub fn capture_tty_signals() {
    for signo in TTY_SIGNALS {
        let mut old = sys::SigAction {
            handler: 0,
            mask: [0u64; 16],
            flags: 0,
            restorer: 0,
        };
        // SAFETY: a null new action only queries the current disposition into `old`.
        if unsafe { sys::sigaction(signo, core::ptr::null(), &mut old) } != 0 || old.handler != 0 {
            continue;
        }
        let action = sys::SigAction {
            handler: tty_capture as usize,
            mask: [0u64; 16],
            flags: 0,
            restorer: 0,
        };
        // SAFETY: action is a correctly sized, fully initialised glibc sigaction.
        if unsafe { sys::sigaction(signo, &action, core::ptr::null_mut()) } == 0 {
            TTY_CAPTURED.fetch_or(1u64 << (signo - 1), Ordering::Relaxed);
        }
    }
}

/// Restore the defaults [`capture_tty_signals`] replaced and drop anything still pending.
pub fn release_tty_signals() {
    let bits = TTY_CAPTURED.swap(0, Ordering::Relaxed);
    for signo in TTY_SIGNALS {
        if bits & (1u64 << (signo - 1)) != 0 {
            set_host_default(signo);
        }
    }
    TTY_PENDING.store(0, Ordering::Relaxed);
}

/// Take the captured terminal signals (bit signo - 1 each); zero when none arrived.
#[inline]
pub fn take_tty_signals() -> u64 {
    if TTY_PENDING.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    TTY_PENDING.swap(0, Ordering::Acquire)
}

/// Mirror every disposition of a guest signal table onto the host process.
///
/// execve resets caught dispositions and keeps SIG_IGN, so the host view is refreshed from the
/// guest table after the reset instead of unconditionally restoring every default.
pub fn mirror_all(signals: &crate::signal::SignalState) {
    for signo in 1..=crate::signal::NSIG as i32 {
        let action = signals.action(signo);
        mirror_signal_action(signo, action.handler, action.flags);
    }
}

/// Clear every host disposition the bridge may have installed and any pending record.
///
/// Called when a host process starts a T1/T2 run, so a dispatcher embedded in a long-lived
/// host process cannot inherit handlers from an earlier run.
pub fn reset_signal_forwarding() {
    reset_forwarded();
    let bits = MIRRORED.swap(0, Ordering::Relaxed);
    for signo in 1..=crate::signal::NSIG as i32 {
        if bits & (1u64 << (signo - 1)) != 0 {
            set_host_default(signo);
        }
    }
}

/// Drop records inherited across fork.
///
/// Linux does not inherit pending signals, and a signal delivered to the parent belongs to the
/// parent alone; only the dispositions and the host handlers are inherited.
pub fn reset_forwarded() {
    FORWARDED_MASK.store(0, Ordering::Relaxed);
    for slot in &FORWARDED {
        slot.store(0, Ordering::Relaxed);
    }
}

/// Whether a forwarded signal is waiting for the dispatcher.
pub fn forwarded_pending() -> bool {
    FORWARDED_MASK.load(Ordering::Relaxed) != 0
}

/// Take one forwarded signal, or None when the queue is empty.
///
/// The mask bit is claimed first and then the record; a signal that arrives during the claim
/// sets its bit again and is picked up by the next call, while a signal that is still only in
/// the mask (its record already consumed by a concurrent claim) is skipped.
pub fn take_forwarded() -> Option<Forwarded> {
    loop {
        let bits = FORWARDED_MASK.swap(0, Ordering::AcqRel);
        if bits == 0 {
            return None;
        }
        let bit = 1u64 << bits.trailing_zeros();
        let rest = bits & !bit;
        if rest != 0 {
            FORWARDED_MASK.fetch_or(rest, Ordering::Release);
        }
        let signo = bits.trailing_zeros() as i32 + 1;
        let packed = FORWARDED[signo as usize].swap(0, Ordering::Acquire);
        if packed != 0 {
            let (pid, uid, code) = unpack(packed);
            return Some(Forwarded {
                signo,
                pid,
                uid,
                code,
            });
        }
    }
}

/// CPUs the guest sees: 1 for the cooperative runtime, the host's usable CPUs when guest
/// threads run on their own host threads (`--threads=parallel`).
static GUEST_CPUS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);

/// The number of CPUs `sched_getaffinity`, `/proc/cpuinfo` and the sysfs CPU lists report.
pub fn guest_cpus() -> u32 {
    GUEST_CPUS.load(Ordering::Relaxed).clamp(1, 64)
}

/// Set the guest-visible CPU count (see [guest_cpus]); the parallel runtime calls this before
/// the guest starts.
pub fn set_guest_cpus(count: u32) {
    GUEST_CPUS.store(count.clamp(1, 64), Ordering::Relaxed);
}

/// The CPUs this host process may run on (its affinity mask), at least 1.
pub fn host_cpus() -> u32 {
    let mut mask = [0u64; 16];
    // SAFETY: the mask is a live buffer of the size passed; pid 0 is the calling thread.
    let ret = unsafe {
        host::raw_syscall(
            204, // sched_getaffinity
            [
                0,
                core::mem::size_of_val(&mask) as u64,
                mask.as_mut_ptr() as u64,
                0,
                0,
                0,
            ],
        )
    };
    if ret <= 0 {
        return 1;
    }
    mask.iter()
        .map(|word| word.count_ones())
        .sum::<u32>()
        .max(1)
}

/// The CPU the calling host thread runs on.
pub fn host_cpu() -> u32 {
    let mut cpu = 0u32;
    // SAFETY: getcpu writes one u32 through the first pointer; the others may be null.
    unsafe { host::raw_syscall(309, [&raw mut cpu as u64, 0, 0, 0, 0, 0]) };
    cpu
}

/// ThreadSanitizer builds only (`--cfg rox_tsan`, tools/tsan/tsan.sh); nothing otherwise.
///
/// TSAN wraps every signal handler and holds an asynchronous signal back until the thread's
/// next intercepted libc call. rox blocks in raw syscalls and runs generated code, so a
/// recorded signal (a forwarded guest signal, SIGCHLD, a timer) could wait for ever. This
/// makes one cheap intercepted call, which runs the handlers TSAN is holding; the parallel
/// runtime calls it at its dispatcher's safe point and after every blocking call, and kicks
/// its threads there on a timer (`rox_cli::parallel`). A handler that runs late sees a stale
/// context, so the safe-syscall rewind is replaced by that timer's next kick.
#[inline(always)]
pub fn tsan_flush_signals() {
    #[cfg(rox_tsan)]
    {
        unsafe extern "C" {
            fn strlen(text: *const core::ffi::c_char) -> usize;
        }
        // SAFETY: a NUL-terminated string.
        let _ = unsafe { strlen(core::hint::black_box(c"".as_ptr())) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal;

    #[test]
    fn wait_statuses_decode_like_the_process_model() {
        let exited = HostExit::decode(7, 42 << 8);
        assert_eq!(
            exited.status,
            ProcStatus::Exited {
                code: 42,
                signal: None
            }
        );
        let killed = HostExit::decode(7, signal::SIGTERM);
        assert_eq!(
            killed.status,
            ProcStatus::Exited {
                code: 128 + signal::SIGTERM,
                signal: Some(signal::SIGTERM)
            }
        );
        let stopped = HostExit::decode(7, (signal::SIGSTOP << 8) | 0x7f);
        assert_eq!(
            stopped.status,
            ProcStatus::Stopped {
                signal: signal::SIGSTOP
            }
        );
        assert!(!stopped.continued);
        let continued = HostExit::decode(7, 0xffff);
        assert_eq!(continued.status, ProcStatus::Running);
        assert!(continued.continued);
        assert_eq!(continued.wait_status, 0xffff);
    }

    #[test]
    fn a_forwarded_record_round_trips_and_drains() {
        reset_forwarded();
        let signo = signal::SIGUSR1;
        FORWARDED[signo as usize].store(pack(4242, 1000, signal::SI_USER), Ordering::Relaxed);
        FORWARDED_MASK.fetch_or(1u64 << (signo - 1), Ordering::Relaxed);
        assert!(forwarded_pending());
        assert_eq!(
            take_forwarded(),
            Some(Forwarded {
                signo,
                pid: 4242,
                uid: 1000,
                code: signal::SI_USER,
            })
        );
        assert!(!forwarded_pending());
        assert_eq!(take_forwarded(), None);
    }

    #[test]
    fn packing_preserves_the_sender_and_code() {
        for (pid, uid, code) in [
            (1, 0, signal::SI_USER),
            (4_194_303, u32::MAX, signal::SI_TKILL),
        ] {
            assert_eq!(unpack(pack(pid, uid, code)), (pid, uid, code));
        }
        assert!(mirrored(signal::SIGUSR1));
        assert!(!mirrored(signal::SIGCHLD));
        assert!(!mirrored(signal::SIGPIPE));
    }

    #[test]
    fn a_pipe_carries_one_byte() {
        let (reader, writer) = pipe().expect("pipe");
        assert_eq!(write(writer, b"x"), Ok(1));
        let mut byte = [0u8; 1];
        assert_eq!(read(reader, &mut byte), Ok(1));
        assert_eq!(byte, [b'x']);
        close(reader);
        close(writer);
    }
}
