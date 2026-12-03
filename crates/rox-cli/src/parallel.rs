//! The parallel-threads runtime: every guest thread on its own host thread (milestones M4b
//! to M5 of docs/design/PARALLEL-THREADS.md; the default, `--threads=coop` /
//! `ROX_THREADS=coop` opts out).
//!
//! A process starts in the ordinary single-threaded dispatcher ("solo mode": no polls, no
//! locks). Its first thread-creating `clone` enters [run], which takes the dispatcher's state
//! over for the rest of the process's life:
//!
//! * **Threads.** Each `clone(CLONE_VM)` spawns a host thread; the guest tid is that thread's
//!   host tid. A thread owns its `CpuState`, its [T1Runner] (indirect table) and a small
//!   direct-mapped block cache, and runs generated code without holding any lock.
//! * **Locks.** `process` (the syscall layer, fd table, signals, thread records: one big
//!   lock, taken with the thread's per-thread fields switched in), `translator` (the `T1`,
//!   its cache and the dispatcher's block map) and `space` (the VMA table: written by
//!   syscalls, read by translation and by interpreter steps of other threads). The order is
//!   process, translator, space. Block lookup has its own read path (`lookup`, an `RwLock`ed
//!   mirror of the block map) so a thread that misses its private cache does not queue
//!   behind a compile.
//! * **Invalidation.** Whatever drops blocks under the translator lock bumps `epoch` and
//!   kicks every thread; a thread that sees a new epoch flushes its private cache and its
//!   indirect table before it runs anything else. Code bytes are only reused under a
//!   stop-the-world ([World]): a full code-cache flush, a fork and an exec.
//! * **Blocking (M4c).** Every host call a thread can block in goes through the safe-syscall
//!   stub ([hostproc::safe_syscall]) with the thread's interrupt byte as its flag. A kick
//!   ([Peer::kick]) stores that byte and, when the target says it is blocked, sends it
//!   [hostproc::SIG_KICK]; both sides use sequentially consistent stores, so the target
//!   either sees the byte before it enters the kernel or gets the signal, whose handler
//!   turns a call that has not completed into `EINTR`. A guest futex is a host futex on the
//!   same word with the guest's own timeout, outside every lock. Every other blocking call
//!   uses the syscall layer's cooperative records (a parked descriptor, a sleep, a child
//!   wait): the thread waits for its own record outside the lock, in a `ppoll` on the
//!   record's descriptors. A wait that a kick ends without a signal for this thread goes
//!   back to sleep against its original deadline.
//! * **Exit.** The thread that ends the process parks the others ([World::stop]) and the
//!   host main thread returns the exit status to the caller of [run], which flushes stats as
//!   in solo mode. A fork child continues on the forking host thread and exits from there.
//!
//! * **Tier-up (M6).** The translator keeps polls on every backward edge, regions included,
//!   so the region tier-up stays on: profile windows count through one table every thread
//!   shares, each thread charges its block entries to a private allowance that it refills
//!   from the window's budget a batch at a time ([Ctx::refill_profile]), the thread whose
//!   refill finds the budget spent promotes the window's hot loops under the translator
//!   lock ([Ctx::finish_window]), and a region reaches the other threads the way an
//!   invalidation does (the drop log and the epoch). `ROX_PARALLEL_REGIONS=0` turns it off.
//! * **Fork and exec (M5).** Both run under a stop of the world, begun before any lock is
//!   taken. A fork additionally holds every lock a host thread without a running guest
//!   thread could hold (translator, registry, world, exit, hand-over), so the child, which
//!   keeps only the forking thread, inherits none of them locked. An `execve` ends every
//!   sibling ([World::stop_evicting]) and the new image runs on the leader's host thread:
//!   a thread other than the leader hands its state over ([Ctx::hand_over]) and ends, so
//!   `gettid() == getpid()` holds for the host kernel too.
//! * **Child exits and CPU-time timers (M5).** A host `SIGCHLD` and the host timer behind
//!   `ITIMER_PROF`/`ITIMER_VIRTUAL` kick the thread they land on like the real-time timer
//!   does, so a `SIGCHLD` or `SIGPROF` handler runs while every thread sleeps or computes.
//!
//! A debugger (`-g`) selects the cooperative scheduler. What is not here yet is listed in
//! the design doc (§18): core dumps, a debugger on truly parallel threads.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, mpsc};

use rox_a64::Persona;
use rox_interp::{Trap, step_with};
use rox_linux_user::syscall::{SyscallOutcome, nr};
use rox_linux_user::thread::{self, ThreadStatus, WaitKind};
use rox_linux_user::{
    EINTR, HostSpace, POLLIN, PollFd, Syscalls, Timespec, clock, hostproc, raw_syscall, shuffle,
};
use rox_mem::{GuestAddr, MemError, Memory};
use rox_state::CpuState;
use rox_t1::{BlockExit, RunParams, T1Config, T1Runner, TranslatedBlock};

use crate::images::ImageTracker;
use crate::lockstat::{self, Lock};
use crate::process::{Intercept, ProcessBridge};
use crate::threading::{Step, Threading, io_signal_interrupt};
use crate::world::{Member, World};
use crate::{
    Flush, JitResetter, JitStats, PcBuildHasher, SYSCALLS, T1Jit, apply_flush, decode_flush,
    exec_in_place, intercept_process, invalidate_changed, invalidate_changed_in, raise_fault,
    sync_code_guard, syscall_may_change_code, syscall_may_make_code_writable, t1_config,
};

/// The longest a thread parked on a descriptor or a deadline waits before it services the
/// process again (child exits, signals from other processes), as the cooperative scheduler.
const WAIT_SLICE_NS: u128 = 10_000_000;

/// The slice of a wait only another process can end (a child wait, a vfork).
const CHILD_SLICE_NS: u128 = 2_000_000;

/// The slice of a retry with no descriptor to sleep on (an emulated object).
const RETRY_SLICE_NS: u128 = 1_000_000;

/// Profiled block entries a thread takes out of a window's budget at a time.
const PROFILE_BATCH: u32 = 4096;

/// Entries of a thread's private `pc -> block` cache.
const L1_ENTRIES: usize = 4096;

/// Host stack of a guest thread: paired calls and helper frames live on it.
const HOST_STACK: usize = 8 << 20;

const SYS_SCHED_YIELD: i64 = 24;
const SYS_GETTID: i64 = 186;
const SYS_FUTEX: i64 = 202;
const SYS_SET_ROBUST_LIST: i64 = 273;
const SYS_PPOLL: i64 = 271;
const SYS_FUTEX_WAITV: i64 = 449;

const FUTEX_WAIT: u32 = 0;
const FUTEX_WAKE: u32 = 1;
const FUTEX_REQUEUE: u32 = 3;
const FUTEX_CMP_REQUEUE: u32 = 4;
const FUTEX_WAKE_OP: u32 = 5;
const FUTEX_LOCK_PI: u32 = 6;
const FUTEX_UNLOCK_PI: u32 = 7;
const FUTEX_TRYLOCK_PI: u32 = 8;
const FUTEX_WAIT_BITSET: u32 = 9;
const FUTEX_WAKE_BITSET: u32 = 10;
const FUTEX_WAIT_REQUEUE_PI: u32 = 11;
const FUTEX_CMP_REQUEUE_PI: u32 = 12;
const FUTEX_LOCK_PI2: u32 = 13;
const FUTEX_PRIVATE_FLAG: u32 = 128;
const FUTEX_CLOCK_REALTIME: u32 = 256;
const FUTEX_CMD_MASK: u32 = !(FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME);
const FUTEX_BITSET_MATCH_ANY: u32 = u32::MAX;

const ENOSYS: i64 = 38;
const EFAULT: i64 = 14;
const EINVAL: i64 = 22;
const EAGAIN: i64 = 11;

/// Whether this run uses the parallel runtime: the default, unless `ROX_THREADS=coop` (which
/// `--threads=coop` sets) opts out. `run_guest` still falls back to the cooperative runtime
/// for an AOT cache, a debugger, the fast clock and the interpreter engine.
pub(crate) fn requested() -> bool {
    static REQUESTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUESTED.get_or_init(|| std::env::var("ROX_THREADS").map_or(true, |value| value != "coop"))
}

/// Whether the syscall about to run creates a thread (a `clone` that shares the address
/// space and is not a vfork).
pub(crate) fn creates_thread(number: u64, args: &[u64; 6], mem: &impl Memory) -> bool {
    clone_flags(number, args, mem)
        .is_some_and(|flags| flags & thread::CLONE_VM != 0 && flags & thread::CLONE_VFORK == 0)
}

/// The guest bytes a syscall can have written or replaced, for the calls where that is a
/// buffer or a fixed-size record behind an argument (`[start, end)` ranges; an empty range
/// is nothing). `result` is the call's return value. `None` is "anywhere": the caller
/// compares every watched block. A managed runtime reads the clock tens of thousands of
/// times a second and re-protects, maps and reads files thousands of times while it
/// compiles, and each call would otherwise cost a pass over all the code it has generated.
pub(crate) fn syscall_writes(number: u64, args: &[u64; 6], result: u64) -> Option<[(u64, u64); 2]> {
    let record = |addr: u64, len: u64| (addr, addr.saturating_add(len));
    const NOTHING: (u64, u64) = (0, 0);
    let one = |addr: u64, len: u64| Some([record(addr, len), NOTHING]);
    // Mappings are page granular (up to 64 KiB pages on the host side of a file mapping).
    let pages = |addr: u64, len: u64| {
        Some([
            (
                addr & !0xffff,
                addr.saturating_add(len).saturating_add(0xffff) & !0xffff,
            ),
            NOTHING,
        ])
    };
    match number {
        nr::CLOCK_GETTIME | nr::CLOCK_GETRES => one(args[1], 16),
        nr::GETTIMEOFDAY => Some([record(args[0], 16), record(args[1], 8)]),
        nr::GETPID
        | nr::GETTID
        | nr::GETPPID
        | nr::GETUID
        | nr::GETEUID
        | nr::GETGID
        | nr::GETEGID => Some([NOTHING, NOTHING]),
        // write, pwrite64, close, lseek, openat, faccessat, fsync, fdatasync, set_tid_address,
        // set_robust_list, sched_yield, kill, tkill, tgkill, rseq, mprotect (no contents
        // change), exit, exit_group, umask, dup, dup3, ftruncate, unlinkat, mkdirat.
        64 | 68 | 57 | 62 | 56 | 48 | 82 | 83 | 96 | 99 | 124 | 129 | 130 | 131 | 293 | 226
        | 93 | 94 | 166 | 23 | 24 | 46 | 35 | 34 => Some([NOTHING, NOTHING]),
        // read, pread64, getdents64: (fd, buf, count).
        63 | 67 | 61 => one(args[1], args[2]),
        // getrandom, getcwd: (buf, len).
        278 | 17 => one(args[0], args[1]),
        // readlinkat(dirfd, path, buf, len).
        78 => one(args[2], args[3]),
        // newfstatat(dirfd, path, statbuf), fstat(fd, statbuf).
        79 => one(args[2], 128),
        80 => one(args[1], 128),
        // statx(dirfd, path, flags, mask, statxbuf).
        291 => one(args[4], 256),
        // getrusage(who, usage).
        165 => one(args[1], 144),
        // sched_getaffinity(pid, len, mask).
        123 => one(args[2], args[1]),
        // sysinfo(info), uname(buf).
        179 => one(args[0], 112),
        160 => one(args[0], 390),
        // nanosleep(req, rem), clock_nanosleep(clock, flags, req, rem).
        101 => one(args[1], 16),
        115 => one(args[3], 16),
        // rt_sigprocmask(how, set, oldset, size), rt_sigaction(sig, act, oldact, size).
        135 => one(args[2], args[3].max(8)),
        134 => one(args[2], 32),
        // epoll_create1, epoll_ctl, flock, truncate, fallocate, chdir, fchdir, the chmod and
        // chown calls, sync, sched_setaffinity, socket, bind, listen, connect, sendto,
        // setsockopt, shutdown: nothing is written to guest memory.
        20
        | 21
        | 32
        | 45
        | 47
        | 49
        | 50
        | 52..=55
        | 81
        | 122
        | 198
        | 200
        | 201
        | 203
        | 206
        | 208
        | 210 => Some([NOTHING, NOTHING]),
        // rt_sigreturn restores registers and the mask from the frame; it writes no memory.
        139 => Some([NOTHING, NOTHING]),
        // epoll_pwait(epfd, events, maxevents): 16-byte events.
        22 => one(args[1], (args[2] & 0xffff_ffff).saturating_mul(16)),
        // ppoll(fds, nfds): 8-byte entries.
        73 => one(args[0], args[1].saturating_mul(8)),
        // pipe2(fds).
        59 => one(args[0], 8),
        // sigaltstack(ss, old).
        132 => one(args[1], 24),
        // wait4(pid, status, options, rusage).
        260 => Some([record(args[1], 4), record(args[3], 144)]),
        // recvfrom(fd, buf, len, flags, addr, addrlen) without an address.
        207 if args[4] == 0 => one(args[1], args[2]),
        // munmap, madvise: the range's contents can be gone or zero.
        215 | 233 => pages(args[0], args[1]),
        // mmap: the range it returned has new contents (nothing on failure).
        222 if (result as i64) < 0 && (result as i64) >= -4095 => Some([NOTHING, NOTHING]),
        222 => pages(result, args[1]),
        _ => None,
    }
}

/// The flag word of a `clone`/`clone3` call, when it can be read.
fn clone_flags(number: u64, args: &[u64; 6], mem: &impl Memory) -> Option<u64> {
    match number {
        nr::CLONE => Some(args[0]),
        nr::CLONE3 if args[1] >= 8 => mem.read_u64(args[0]).ok(),
        _ => None,
    }
}

/// How a store-release (`STLR`) keeps RCsc against a later load-acquire once a second thread
/// exists (`ROX_STLR`, docs/design/PARALLEL-THREADS.md section 25).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StoreRelease {
    /// The default: the lazy release barrier ([T1Config::lazy_release]).
    Lazy,
    /// `ROX_STLR=xchg`, the kill switch: every store-release is an `xchg`.
    Xchg,
    /// `ROX_STLR=mov`: no fence at all. Unsound (a `seq_cst` Dekker can see both loads miss
    /// both stores); it exists to measure the cost of the other two.
    Mov,
}

fn store_release() -> StoreRelease {
    static MODE: std::sync::OnceLock<StoreRelease> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("ROX_STLR").as_deref() {
        Ok("xchg") => StoreRelease::Xchg,
        Ok("mov") => StoreRelease::Mov,
        _ => StoreRelease::Lazy,
    })
}

/// The translator configuration once a second thread exists: polls where a cycle can close
/// (back edges, loop heads inside blocks and regions, the indirect table base) and the
/// store-load fence that `STLR` followed by `LDAR` needs on a TSO host.
fn parallel_config(jit: &T1Jit) -> T1Config {
    let stlr = store_release();
    T1Config {
        poll_backedges: true,
        poll_indirect_base: true,
        store_release_xchg: stlr == StoreRelease::Xchg,
        lazy_release: stlr == StoreRelease::Lazy,
        register_map: jit.register_map,
        ..t1_config(jit.persona)
    }
}

/// What [Ctx::fetch_cached] found.
enum Fetched {
    /// The block is published now.
    Hit(Hit),
    /// The transparent code cache does not have it.
    Miss,
    /// This thread no longer exists for the guest (an exec replaced the process).
    Dead,
}

/// A published block as a running thread needs it.
#[derive(Clone, Copy)]
struct Hit {
    block: TranslatedBlock,
    /// The body entry an indirect probe jumps to, or 0 when there is none.
    body: u32,
}

/// The lookup mirror of the dispatcher's block map, with the facts a detached run needs.
struct Lookup {
    map: HashMap<u64, Hit, PcBuildHasher>,
    params: RunParams,
    cache_base: u64,
    /// The guest PCs each recent epoch dropped, oldest first: a thread that is behind
    /// forgets exactly those blocks instead of everything it knows.
    drops: std::collections::VecDeque<(u64, Vec<u64>)>,
    /// A thread whose epoch is below this cannot catch up from `drops`: it flushes whole.
    drops_floor: u64,
}

/// Epochs of dropped PCs the lookup mirror remembers.
const DROP_LOG: usize = 256;

/// One guest thread as its siblings see it.
struct Peer {
    tid: AtomicU32,
    /// The thread's `CpuState`, for [rox_t1::kick]; null before it runs and after it ended.
    /// Only dereferenced under the registry lock, which the owner takes to clear it.
    cpu: AtomicPtr<CpuState>,
    /// Something was queued for this thread (a signal): run a checkpoint.
    attention: AtomicBool,
    /// 0 running, 1 waiting for its cooperative record (in `ppoll`), 2 in a host futex wait.
    /// Non-zero from before the thread's last look at its wake conditions until it is back
    /// from the kernel: a kick then has to send the signal.
    waiting: AtomicU8,
    /// An exec by a sibling ended this thread: leave without touching anything shared.
    dead: AtomicBool,
    member: Arc<Member>,
}

impl Peer {
    fn new(tid: u32, member: Arc<Member>) -> Arc<Peer> {
        Arc::new(Peer {
            tid: AtomicU32::new(tid),
            cpu: AtomicPtr::new(std::ptr::null_mut()),
            attention: AtomicBool::new(false),
            waiting: AtomicU8::new(0),
            dead: AtomicBool::new(false),
            member,
        })
    }

    /// Ask the thread to come back to its dispatcher, out of generated code or out of the
    /// host call it blocks in.
    ///
    /// The store of the interrupt byte and the load of `waiting` here pair with the target's
    /// store of `waiting` and the stub's test of the byte (all sequentially consistent):
    /// either the target finds the byte before it blocks, or this finds it waiting and the
    /// signal ends its call.
    ///
    /// The caller holds the registry lock.
    fn kick(&self) {
        let cpu = self.cpu.load(Ordering::SeqCst);
        if cpu.is_null() {
            return;
        }
        // SAFETY: the registry lock is held and the owner clears `cpu` under it before
        // its state is freed; `kick` stores two fields atomically.
        unsafe { rox_t1::kick(cpu) };
        if self.waiting.load(Ordering::SeqCst) != 0 {
            hostproc::kick_thread(self.tid.load(Ordering::SeqCst));
        }
    }
}

/// Visits in a row a thread interprets because the translator is busy, before it waits.
const BUSY_SKIPS: u32 = 64;
/// `ROX_BUSY_INTERPRET=0`: always wait for the translator.
static BUSY_INTERPRET: AtomicBool = AtomicBool::new(true);
/// `clock_gettime` calls answered without the process lock.
pub(crate) static FAST_CLOCK: AtomicU64 = AtomicU64::new(0);
/// Visits interpreted because the translator was busy.
pub(crate) static BUSY_INTERPRETED: AtomicU64 = AtomicU64::new(0);
/// `ROX_PAR_COMPILE=0`: translate with the translator lock held from start to end.
static PAR_COMPILE: AtomicBool = AtomicBool::new(true);
/// `ROX_PAR_COMPILE=always`: emit without the lock whether or not anybody waits (tests).
static PAR_ALWAYS: AtomicBool = AtomicBool::new(false);
/// Blocks emitted without the translator lock and published.
pub(crate) static PAR_COMPILED: AtomicU64 = AtomicU64::new(0);
/// Emissions thrown away because what they were prepared against changed meanwhile.
pub(crate) static PAR_STALE: AtomicU64 = AtomicU64::new(0);
/// Emissions thrown away because a sibling translated the same PC meanwhile.
pub(crate) static PAR_DUPLICATES: AtomicU64 = AtomicU64::new(0);
/// Lookups that waited for a sibling's emission of the same PC.
pub(crate) static PAR_AWAITED: AtomicU64 = AtomicU64::new(0);
/// Time spent in those waits (complete only with `ROX_LOCK_STATS`), and waits given up.
pub(crate) static PAR_AWAIT_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PAR_AWAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
/// How long a thread waits for a sibling's emission of the block it needs.
const EMISSION_WAIT: std::time::Duration = std::time::Duration::from_micros(100);
fn emission_wait() -> std::time::Duration {
    static WAIT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *WAIT.get_or_init(|| {
        std::env::var("ROX_EMISSION_WAIT_US")
            .ok()
            .and_then(|value| value.parse().ok())
            .map_or(EMISSION_WAIT, std::time::Duration::from_micros)
    })
}

/// Test hook, `ROX_TEST_SNAP_DELAY=<hex pc>:<ms>`: the translation of the block at that PC
/// pauses between the compile and the check of what it read, so a test can change the code
/// in exactly that window.
fn snap_test_delay() -> Option<(u64, std::time::Duration)> {
    static DELAY: std::sync::OnceLock<Option<(u64, std::time::Duration)>> =
        std::sync::OnceLock::new();
    *DELAY.get_or_init(|| {
        let value = std::env::var("ROX_TEST_SNAP_DELAY").ok()?;
        let (pc, ms) = value.split_once(':')?;
        let pc = u64::from_str_radix(pc.trim_start_matches("0x"), 16).ok()?;
        Some((pc, std::time::Duration::from_millis(ms.parse().ok()?)))
    })
}

/// How often a translation is repeated because the code changed while it compiled, before
/// it is made with the space lock held.
const SNAP_RETRIES: u32 = 2;

/// Translations discarded because guest memory changed while they compiled (for the tests
/// and `ROX_LOCK_STATS`).
pub(crate) static SNAP_DISCARDS: AtomicU64 = AtomicU64::new(0);

/// Everything the threads of one process share.
///
/// The raw pointers are the solo dispatcher's locals, which outlive every use: [run] only
/// returns after the world is stopped for good.
struct Shared {
    world: World,
    /// Guards `mem` (as `&mut`), `syscalls`, `threading`, `bridge` and `tracker`.
    process: Mutex<()>,
    /// Guards `jit` and `stats`.
    translator: Mutex<()>,
    /// The VMA table: written under `process` + this, read under this.
    space: RwLock<()>,
    lookup: RwLock<Lookup>,
    /// Bumped (after the lookup mirror is cleared) whenever blocks are dropped.
    epoch: AtomicU64,
    /// Whether the code guard watches anything (self-modifying or writable code).
    watched: AtomicBool,
    /// Whether the current generation may have a transparent code cache file: a thread
    /// without a block asks the file before it interprets or translates.
    cached: AtomicBool,
    /// A seccomp filter may be installed: every syscall goes through the syscall layer's
    /// gate, none takes a lock-free shortcut. Set for good by the first `prctl`/`seccomp`.
    gated: AtomicBool,
    /// Whether the translator has the parallel configuration (polls).
    polls: AtomicBool,
    /// A block-entry profile window is open (the tier-up is counting; M6).
    window: AtomicBool,
    /// Bumped whenever a window opens: a thread that sees a new value takes its first batch
    /// of the window's budget ([Ctx::refill_profile]).
    window_gen: AtomicU64,
    exiting: AtomicBool,
    exit: Mutex<Option<Result<i32, String>>>,
    /// This process is a fork child running on a spawned host thread: nobody returns to the
    /// caller of [run], the process exits from the thread that ends it.
    detached: AtomicBool,
    /// Host tid of the thread-group leader: the host thread whose tid is the process id. It
    /// returns to the caller of [run] unless the process is `detached`.
    leader: AtomicU32,
    /// The state a thread that executed a new image leaves for the leader's host thread,
    /// which runs the image from there on: after an `execve` the surviving thread has the
    /// leader's tid, and in this runtime a guest tid is a host tid (§14).
    handoff: Mutex<Option<Box<CpuState>>>,
    handoff_ready: Condvar,
    /// Counts the lookups that found the translator lock taken. A thread emits a block
    /// without the lock only when this moved since its last translation: with nobody
    /// waiting, the two extra lock operations and the copies a job needs are pure cost.
    contention: AtomicU64,
    /// The PCs whose blocks are being emitted without the translator lock ([Ctx::lookup]).
    /// Only locked with the translator lock held.
    emitting: Mutex<Vec<u64>>,
    peers: Mutex<Vec<Arc<Peer>>>,
    /// The deadline the host timer is armed for (0: disarmed), guarded by `process`.
    timer_armed: AtomicU64,
    /// The same for the CPU-time timer behind `ITIMER_PROF`/`ITIMER_VIRTUAL`.
    cpu_timer_armed: AtomicU64,
    mem: *mut HostSpace,
    syscalls: *mut Syscalls,
    threading: *mut Threading,
    bridge: *mut ProcessBridge,
    tracker: *mut ImageTracker,
    stats: *mut JitStats,
    jit: *mut T1Jit,
    persona: Persona,
}

// SAFETY: the raw pointers are only dereferenced under the locks named on the fields (see
// the accessors), and the lookup mirror's block handles are plain addresses of published
// code.
unsafe impl Sync for Shared {}
// SAFETY: as above.
unsafe impl Send for Shared {}

/// The process's [Shared], for the fault hook.
static SHARED: AtomicPtr<Shared> = AtomicPtr::new(std::ptr::null_mut());

thread_local! {
    /// This thread's runner, for the fault hook; null outside the parallel runtime.
    static RUNNER: Cell<*const T1Runner> = const { Cell::new(std::ptr::null()) };
    /// This thread's `CpuState`, for the forwarded-signal notification.
    static CPU: Cell<*mut CpuState> = const { Cell::new(std::ptr::null_mut()) };
}

/// [rox_linux_user::hostproc::FaultHook] of the parallel runtime: resume a host fault on a
/// guest access in generated code at the access's recovery stub.
///
/// The fault-site lookup reads translator metadata, so it takes the translator lock. The
/// faulting thread was in generated code and therefore holds no lock itself, and a thread
/// that holds the translator lock never waits for another thread, so this cannot deadlock.
///
/// # Safety
///
/// Called only from the host SIGSEGV/SIGBUS handler with the faulting thread's `ucontext_t`.
unsafe fn fault_hook(signo: i32, context: *mut std::ffi::c_void) -> bool {
    let runner = RUNNER.with(Cell::get);
    let shared = SHARED.load(Ordering::Relaxed);
    if runner.is_null() || shared.is_null() {
        // SAFETY: forwarded.
        return unsafe { crate::t1_fault_hook(signo, context) };
    }
    if signo == rox_linux_user::signal::SIGFPE || signo == rox_linux_user::signal::SIGTRAP {
        // SAFETY: the runner belongs to this thread; SHARED is leaked for the life of the
        // process; the translator lock is held around the read-only site lookup.
        return unsafe {
            let lookup = |pc: u64, leave: bool| {
                if !(*runner).in_code() {
                    return None;
                }
                let shared = &*shared;
                let guard = lockstat::mutex(Lock::Translator, &shared.translator);
                let t1 = &(*shared.jit).t1;
                let resume = if leave {
                    t1.fp_trap_leave_on(&*runner, pc)
                } else {
                    t1.fp_trap_resume(pc)
                };
                drop(guard);
                resume
            };
            crate::fp_trap_hook(signo, context, |pc| lookup(pc, false), |pc| lookup(pc, true))
        };
    }
    // SAFETY: the runner belongs to this thread and lives as long as it runs guest code.
    let runner = unsafe { &*runner };
    if context.is_null() || !runner.in_code() {
        return false;
    }
    // SAFETY: SHARED is leaked for the life of the process.
    let shared = unsafe { &*shared };
    // SAFETY: the kernel's ucontext_t holds the saved general registers at this offset.
    let rip = unsafe {
        context
            .cast::<u8>()
            .add(crate::UCONTEXT_RIP_OFFSET)
            .cast::<u64>()
    };
    let guard = lockstat::mutex(Lock::Translator, &shared.translator);
    // SAFETY: the translator lock is held.
    let resume = unsafe {
        (*shared.jit)
            .t1
            .fault_resume_on(runner, rip.read_unaligned())
    };
    drop(guard);
    match resume {
        Some(stub) => {
            // SAFETY: the kernel restores RIP from this slot on return.
            unsafe { rip.write_unaligned(stub) };
            true
        }
        None => false,
    }
}

/// Runs in the host signal handler that recorded a signal another process sent: ask the
/// interrupted thread to return to its dispatcher, which routes the signal.
fn forward_notify() {
    let cpu = CPU.with(Cell::get);
    if !cpu.is_null() {
        // SAFETY: the pointer is this thread's own live state; `kick` only stores atomically.
        unsafe { rox_t1::kick(cpu) };
    }
}

fn gettid() -> u32 {
    // SAFETY: gettid has no arguments.
    unsafe { raw_syscall(SYS_GETTID, [0; 6]) as u32 }
}

/// Guest memory for a thread that holds neither the process lock nor the space: every
/// access takes the space lock for reading, so the VMA table cannot change under it. The
/// bytes themselves are guest memory, which sibling threads may write concurrently exactly
/// as on hardware.
#[derive(Clone, Copy)]
struct ParMem {
    shared: &'static Shared,
    /// The caller holds the space read lock for as long as it uses this view (one T0
    /// step), so the accesses do not take it again.
    held: bool,
}

impl ParMem {
    /// The space read lock for one access, unless the caller already holds it.
    fn guard(&self) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
        (!self.held).then(|| lockstat::read(Lock::SpaceRead, &self.shared.space))
    }

    fn space(&self) -> &HostSpace {
        // SAFETY: only read-only methods are called through this reference, under the space
        // read lock; writers of the VMA table hold the write lock.
        unsafe { &*self.shared.mem }
    }
}

impl Memory for ParMem {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        let _space = self.guard();
        self.space().read(addr, buf)
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        let _space = self.guard();
        self.space().write_shared(addr, buf)
    }

    fn fetch(&self, pc: GuestAddr) -> Result<u32, MemError> {
        let _space = self.guard();
        self.space().fetch(pc)
    }

    fn compare_exchange(
        &mut self,
        addr: GuestAddr,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<u64, MemError> {
        let _space = self.guard();
        self.space()
            .compare_exchange_shared(addr, size, expected, new)
    }

    fn compare_exchange_u128(
        &mut self,
        addr: GuestAddr,
        expected: u128,
        new: u128,
    ) -> Result<u128, MemError> {
        let _space = self.guard();
        self.space()
            .compare_exchange_u128_shared(addr, expected, new)
    }
}

/// One run of guest bytes a translation read, as it was when it was read.
struct SnapChunk {
    addr: u64,
    bytes: Vec<u8>,
    /// Read as instructions (the execute permission was checked) or as data.
    code: bool,
    /// How many of `bytes` the translator was actually given.
    used: usize,
}

/// Guest memory for one translation that does not hold the space lock while it compiles:
/// every miss reads a run of words under a short read lock and keeps it, so the translator
/// sees one consistent copy of each word, and [SnapMem::still_valid] says afterwards whether
/// memory still holds what was translated. A `mmap`, `munmap` or `mprotect` on another
/// thread no longer waits for the compile (§26).
struct SnapMem {
    shared: &'static Shared,
    chunks: std::cell::RefCell<Vec<SnapChunk>>,
}

/// Instruction words a [SnapMem] miss reads ahead.
const SNAP_WORDS: usize = 32;

impl SnapMem {
    fn new(shared: &'static Shared) -> SnapMem {
        SnapMem {
            shared,
            chunks: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn space(&self) -> &HostSpace {
        // SAFETY: only read-only methods are called through this reference, under the space
        // read lock; writers of the VMA table hold the write lock.
        unsafe { &*self.shared.mem }
    }

    fn cached(&self, addr: u64, buf: &mut [u8], code: bool) -> bool {
        let mut chunks = self.chunks.borrow_mut();
        for chunk in chunks.iter_mut().rev() {
            if chunk.code == code
                && addr >= chunk.addr
                && addr - chunk.addr <= chunk.bytes.len() as u64
                && (addr - chunk.addr) as usize + buf.len() <= chunk.bytes.len()
            {
                let at = (addr - chunk.addr) as usize;
                buf.copy_from_slice(&chunk.bytes[at..at + buf.len()]);
                chunk.used = chunk.used.max(at + buf.len());
                return true;
            }
        }
        false
    }

    /// Whether guest memory still holds, with the same permissions, every byte the
    /// translation was given. The caller holds the space read lock.
    fn still_valid(&self) -> bool {
        let space = self.space();
        let mut live = Vec::new();
        self.chunks.borrow().iter().all(|chunk| {
            if chunk.code {
                chunk.bytes[..chunk.used]
                    .chunks_exact(4)
                    .enumerate()
                    .all(|(index, word)| {
                        space
                            .fetch(chunk.addr + index as u64 * 4)
                            .is_ok_and(|now| now.to_le_bytes() == word)
                    })
            } else {
                live.resize(chunk.used, 0);
                space.read(chunk.addr, &mut live).is_ok() && live == chunk.bytes[..chunk.used]
            }
        })
    }
}

impl Memory for SnapMem {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        if self.cached(addr, buf, false) {
            return Ok(());
        }
        {
            let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
            self.space().read(addr, buf)?;
        }
        self.chunks.borrow_mut().push(SnapChunk {
            addr,
            bytes: buf.to_vec(),
            code: false,
            used: buf.len(),
        });
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, _buf: &[u8]) -> Result<(), MemError> {
        // A translation only reads.
        Err(MemError::new(addr, rox_mem::MemErrorKind::Permission))
    }

    fn fetch(&self, pc: GuestAddr) -> Result<u32, MemError> {
        let mut word = [0u8; 4];
        if self.cached(pc, &mut word, true) {
            return Ok(u32::from_le_bytes(word));
        }
        let mut bytes = Vec::with_capacity(SNAP_WORDS * 4);
        {
            let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
            let space = self.space();
            let first = space.fetch(pc)?;
            bytes.extend_from_slice(&first.to_le_bytes());
            for index in 1..SNAP_WORDS as u64 {
                match space.fetch(pc.wrapping_add(index * 4)) {
                    Ok(next) => bytes.extend_from_slice(&next.to_le_bytes()),
                    Err(_) => break,
                }
            }
        }
        word.copy_from_slice(&bytes[..4]);
        self.chunks.borrow_mut().push(SnapChunk {
            addr: pc,
            bytes,
            code: true,
            used: 4,
        });
        Ok(u32::from_le_bytes(word))
    }
}

/// Whether the syscall layer's handler of `number` never changes the VMA table (no mapping,
/// unmapping or permission change), so it can run under the space lock taken for *reading*:
/// it does not wait for a sibling that reads guest memory (a compile, an interpreted block),
/// and they do not wait for it. Its guest memory accesses are plain copies, concurrent with
/// the siblings' as on hardware.
///
/// Only calls listed here take the shortcut; anything else (the mapping calls, `execve`,
/// `clone`, `prctl`, `ioctl`, `io_uring`, the SysV calls, anything new) keeps the write
/// lock. [SpaceGuard] checks the claim against [Memory::map_generation].
fn keeps_map(number: u64) -> bool {
    matches!(
        number,
        // getcwd, eventfd2, epoll_create1, epoll_ctl, epoll_pwait, dup, dup3, fcntl
        17 | 19..=25
        // flock, mknodat, mkdirat, unlinkat, symlinkat, linkat, renameat
        | 32..=38
        // statfs, fstatfs, truncate, ftruncate, fallocate, faccessat, chdir, fchdir
        | 43..=50
        // fchmod, fchmodat, fchownat, fchown, openat, close
        | 52..=57
        // pipe2, getdents64, lseek, read, write, readv, writev, pread64, pwrite64
        | 59 | 61..=68
        // sendfile, pselect6, ppoll, signalfd4
        | 71..=74
        // readlinkat, newfstatat, fstat, sync, fsync, fdatasync
        | 78..=83
        // timerfd_create, timerfd_settime, timerfd_gettime, utimensat
        | 85..=88
        // set_tid_address, set_robust_list, nanosleep, getitimer, setitimer
        | 96 | 99 | 101..=103
        // clock_settime, clock_gettime, clock_getres, clock_nanosleep
        | 112..=115
        // sched_setaffinity, sched_getaffinity, sched_yield
        | 122..=124
        // kill, tkill, tgkill, sigaltstack
        | 129..=132
        // rt_sigaction, rt_sigprocmask, rt_sigpending
        | 134..=136
        // times, uname, getrlimit, getrusage, umask, gettimeofday
        | 153 | 160 | 163 | 165 | 166 | 169
        // getpid, getppid, getuid, geteuid, getgid, getegid, gettid, sysinfo
        | 172..=179
        // socket .. shutdown, sendmsg, recvmsg (the socket calls)
        | 198..=212
        // accept4, wait4, prlimit64, renameat2, getrandom, statx, rseq
        | 242 | 260 | 261 | 276 | 278 | 291 | 293
    )
}

/// The space lock around one call into the syscall layer: for writing, or for reading when
/// the call cannot change the VMA table ([keeps_map], a checkpoint with nothing to deliver).
///
/// The shared form is checked: the map generation ([Memory::map_generation], bumped by every
/// VMA or permission change) must be the same when the guard is dropped. A handler that
/// broke the promise is reported once on stderr, so the tests that compare a guest's output
/// catch a wrong entry of [keeps_map].
struct SpaceGuard {
    _read: Option<std::sync::RwLockReadGuard<'static, ()>>,
    _write: Option<std::sync::RwLockWriteGuard<'static, ()>>,
    /// The generation word and its value when a shared guard was taken.
    promised: Option<(*const u64, u64)>,
    number: u64,
}

impl SpaceGuard {
    #[track_caller]
    fn take(shared: &'static Shared, exclusive: bool, mem: &HostSpace, number: u64) -> SpaceGuard {
        if exclusive || !SHARED_SPACE.load(Ordering::Relaxed) {
            return SpaceGuard {
                _read: None,
                _write: Some(lockstat::write(Lock::SpaceWrite, &shared.space)),
                promised: None,
                number,
            };
        }
        let guard = lockstat::read(Lock::SpaceRead, &shared.space);
        SpaceGuard {
            _read: Some(guard),
            _write: None,
            promised: mem
                .map_generation()
                .map(|generation| (std::ptr::from_ref(generation), *generation)),
            number,
        }
    }
}

impl Drop for SpaceGuard {
    fn drop(&mut self) {
        if let Some((generation, before)) = self.promised {
            // SAFETY: the word lives in the process's `HostSpace`, which outlives the guard;
            // the process lock is held by this thread, so nobody else writes it.
            let after = unsafe { generation.read() };
            if after != before && !MAP_PROMISE_BROKEN.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "rox: internal: syscall {} changed the memory map under the shared space \
                     lock (please report; ROX_SHARED_SPACE=0 avoids it)",
                    self.number
                );
            }
        }
    }
}

/// `ROX_SHARED_SPACE=0`: every syscall takes the space lock for writing, as before §26.
static SHARED_SPACE: AtomicBool = AtomicBool::new(true);
static MAP_PROMISE_BROKEN: AtomicBool = AtomicBool::new(false);

/// What the dispatcher does next.
enum Flow {
    Continue,
    /// The process ends with this status.
    Exit(i32),
    /// This guest thread ended; the process goes on.
    ThreadGone,
}

impl From<Step> for Flow {
    fn from(step: Step) -> Flow {
        match step {
            Step::Continue => Flow::Continue,
            Step::Exit(code) => Flow::Exit(code),
        }
    }
}

/// How a futex wait ended.
enum FutexEnd {
    /// The syscall returns this value.
    Value(i64),
    /// A signal with `SA_RESTART` (or a default action) interrupted it: deliver the signal,
    /// then execute the `svc` again.
    Restart,
}

#[allow(clippy::mut_from_ref)]
impl Shared {
    /// [World::lock], accounted.
    #[track_caller]
    fn world_lock<'a>(
        &self,
        lock: Lock,
        member: &Member,
        mutex: &'a Mutex<()>,
    ) -> MutexGuard<'a, ()> {
        if !lockstat::enabled() {
            return self.world.lock(member, mutex);
        }
        if let Ok(guard) = mutex.try_lock() {
            lockstat::hit(lock);
            return guard;
        }
        let started = std::time::Instant::now();
        let guard = self.world.lock(member, mutex);
        lockstat::waited(lock, started, std::panic::Location::caller());
        guard
    }

    /// # Safety
    ///
    /// The caller holds the process lock.
    unsafe fn sys(&self) -> &mut Syscalls {
        // SAFETY: guarded by the process lock.
        unsafe { &mut *self.syscalls }
    }

    /// # Safety
    ///
    /// The caller holds the process lock (and the space write lock around anything that
    /// changes the VMA table).
    unsafe fn mem(&self) -> &mut HostSpace {
        // SAFETY: guarded by the process lock.
        unsafe { &mut *self.mem }
    }

    /// # Safety
    ///
    /// The caller holds the process lock.
    unsafe fn threading(&self) -> &mut Threading {
        // SAFETY: guarded by the process lock.
        unsafe { &mut *self.threading }
    }

    /// # Safety
    ///
    /// The caller holds the process lock.
    unsafe fn bridge(&self) -> &mut ProcessBridge {
        // SAFETY: guarded by the process lock.
        unsafe { &mut *self.bridge }
    }

    /// Run `body` with the translator, then publish what it changed: when it dropped blocks
    /// (or `dropped` says so), the lookup mirror is cleared, the epoch moves and every
    /// thread is kicked so it flushes its private tables before it runs on.
    #[track_caller]
    fn with_translator<R>(
        &self,
        dropped: bool,
        body: impl FnOnce(&mut T1Jit, &mut JitStats) -> R,
    ) -> R {
        shuffle::point();
        let guard = lockstat::mutex(Lock::Translator, &self.translator);
        let held = lockstat::enabled().then(std::time::Instant::now);
        // SAFETY: the translator lock is held.
        let (jit, stats) = unsafe { (&mut *self.jit, &mut *self.stats) };
        let before = jit.t1.code_epoch();
        let result = body(jit, stats);
        if dropped || jit.t1.code_epoch() != before {
            self.publish_drop(jit, dropped);
        }
        self.watched.store(!jit.guard.is_empty(), Ordering::Relaxed);
        drop(guard);
        shuffle::point();
        if let Some(held) = held {
            lockstat::held(held, std::panic::Location::caller());
        }
        result
    }

    /// Blocks were dropped (the translator lock is held): clear the mirror, move the epoch,
    /// kick everyone.
    fn publish_drop(&self, jit: &mut T1Jit, everything: bool) {
        {
            let mut lookup = lockstat::write(Lock::LookupWrite, &self.lookup);
            lookup.params = jit.t1.run_params();
            lookup.cache_base = jit.cache.rx_addr();
            // The epoch moves under the mirror's lock, so a reader sees the log and the
            // epoch it belongs to together.
            let epoch = self.epoch.load(Ordering::SeqCst) + 1;
            match jit.t1.take_dropped() {
                Some(pcs) if !everything => {
                    for pc in &pcs {
                        lookup.map.remove(pc);
                    }
                    lookup.drops.push_back((epoch, pcs));
                    if lookup.drops.len() > DROP_LOG
                        && let Some((gone, _)) = lookup.drops.pop_front()
                    {
                        lookup.drops_floor = gone;
                    }
                }
                _ => {
                    lookup.map.clear();
                    lookup.drops.clear();
                    lookup.drops_floor = epoch;
                }
            }
            self.epoch.store(epoch, Ordering::SeqCst);
        }
        self.kick_all();
    }

    /// Ask every thread that is in generated code to return to its dispatcher at its next
    /// poll. A thread blocked in a host call is left there: it reads what changed when it
    /// comes back.
    fn kick_all(&self) {
        let peers = lockstat::mutex(Lock::Peers, &self.peers);
        for peer in peers.iter() {
            let cpu = peer.cpu.load(Ordering::SeqCst);
            if !cpu.is_null() {
                // SAFETY: as in [Peer::kick].
                unsafe { rox_t1::kick(cpu) };
            }
        }
    }

    /// Mark every thread for a signal checkpoint and kick it.
    fn attention_all(&self, except: Option<&Peer>) {
        let peers = lockstat::mutex(Lock::Peers, &self.peers);
        for peer in peers.iter() {
            if except.is_some_and(|me| std::ptr::eq(me, &**peer)) {
                continue;
            }
            peer.attention.store(true, Ordering::SeqCst);
            peer.kick();
        }
    }

    /// Queue the signals of the guest timers that expired and point the host timer at the
    /// next deadline, so that it reaches the process even when no thread makes a syscall
    /// (M4d). The caller holds the process lock.
    fn service_timers(&self, sys: &mut Syscalls) {
        if hostproc::timer_due() {
            hostproc::take_timer_due();
        }
        if let Some(deadline) = sys.process.next_timer_deadline() {
            let now = clock::monotonic_ns();
            if now >= deadline && sys.process.expire_timers(now) {
                self.attention_all(None);
            }
        }
        let next = sys.process.next_timer_deadline().map_or(0, |deadline| {
            u64::try_from(deadline).unwrap_or(u64::MAX).max(1)
        });
        if self.timer_armed.swap(next, Ordering::Relaxed) != next {
            hostproc::arm_kick_timer((next != 0).then_some(next));
        }
        // `ITIMER_PROF`/`ITIMER_VIRTUAL` (M5): the same on the process's CPU-time clock.
        if sys.process.signals.next_cpu_timer().is_some() {
            let cpu_now = clock::now_ns(clock::CLOCK_PROCESS_CPUTIME_ID).unwrap_or(0);
            if sys.process.expire_cpu_timers(cpu_now) {
                self.attention_all(None);
            }
        }
        let next = sys.process.signals.next_cpu_timer().map_or(0, |deadline| {
            u64::try_from(deadline).unwrap_or(u64::MAX).max(1)
        });
        if self.cpu_timer_armed.swap(next, Ordering::Relaxed) != next {
            hostproc::arm_cpu_kick_timer((next != 0).then_some(next));
        }
    }

    /// Harvest the children whose state change a host `SIGCHLD` announced: their records,
    /// the guest's `SIGCHLD` and the siblings that wait for a child (M5; without it a child's
    /// exit is only noticed by the next syscall, which never comes while every thread sits
    /// in a futex wait). The caller holds the process lock.
    fn service_children(&self, sys: &mut Syscalls) {
        if !hostproc::take_child_due() {
            return;
        }
        // SAFETY: the process lock is held.
        let bridge = unsafe { self.bridge() };
        if bridge.service_nonblocking(sys) {
            // The signal goes to whichever thread does not block it, and a `wait4` sleeper
            // looks at its record again.
            self.attention_all(None);
        }
    }

    /// Mark the thread with guest tid `tid` for a signal checkpoint and kick it; false when
    /// this process has no such thread.
    fn attention_tid(&self, tid: u32) -> bool {
        let peers = lockstat::mutex(Lock::Peers, &self.peers);
        let Some(peer) = peers
            .iter()
            .find(|peer| peer.tid.load(Ordering::SeqCst) == tid)
        else {
            return false;
        };
        peer.attention.store(true, Ordering::SeqCst);
        peer.kick();
        true
    }

    /// Kick the threads that wait for their records (which may have become runnable).
    fn kick_waiters(&self, except: &Peer) {
        let peers = lockstat::mutex(Lock::Peers, &self.peers);
        for peer in peers.iter() {
            if !std::ptr::eq(except, &**peer) && peer.waiting.load(Ordering::SeqCst) == 1 {
                peer.kick();
            }
        }
    }

    /// Give the translator the parallel configuration (the process lock is held and this is
    /// the process's only thread, so nothing runs generated code).
    fn ensure_polls(&self) {
        if self.polls.swap(true, Ordering::SeqCst) {
            return;
        }
        self.with_translator(true, |jit, _| {
            jit.discard_code();
            let config = parallel_config(jit);
            jit.t1.reconfigure(config);
            jit.blocks.clear();
            jit.guard.clear();
            jit.pending.clear();
            jit.published.clear();
            jit.refused.clear();
            jit.forget_regions();
            jit.unchained = false;
            // Regions carry polls on every backward edge under this configuration, so the
            // tier-up stays on: it starts over with a window that counts through a table
            // every thread can share.
            let window = jit.arm_parallel_tier();
            self.window.store(window, Ordering::SeqCst);
            self.window_gen.fetch_add(1, Ordering::SeqCst);
            self.cached.store(jit.xcache.active(), Ordering::Relaxed);
        });
    }
}

/// The per-thread tables of an ended guest thread ([Ctx::recycle]): its runner (the indirect
/// table), its block-cache keys and hits.
struct Spare(Box<T1Runner>, Box<[u64]>, Box<[std::mem::MaybeUninit<Hit>]>);

// SAFETY: the tables are plain memory that only their one owner touches; the code addresses
// in them are never used again (the runner is flushed and the keys cleared on reuse).
unsafe impl Send for Spare {}

/// Spare tables kept for the next guest threads. Taken with `try_lock` only: a fork child
/// may inherit the lock held by a thread that does not exist in it, and then simply
/// allocates.
static SPARES: Mutex<Vec<Spare>> = Mutex::new(Vec::new());
/// How many spares are kept (1.2 MiB of address space each, a few touched pages).
const SPARE_LIMIT: usize = 16;

/// The sender that hands a started host thread its guest thread ([Ctx::start_host_thread]).
type HostThreadStart = mpsc::Sender<Option<(Arc<Peer>, usize, Box<CpuState>)>>;

/// How a guest thread's dispatcher ended, for its host thread ([Ctx::finish]).
enum Finish {
    /// This host thread reports the process's result to the caller of [run].
    Exit(Result<i32, String>),
    /// The guest thread is gone and the host thread ends with it.
    Gone,
    /// A sibling executed a new image, which continues on this (the leader's) host thread
    /// from the given state.
    Adopt(Box<CpuState>),
}

/// One guest thread's dispatcher.
struct Ctx {
    shared: &'static Shared,
    peer: Arc<Peer>,
    /// Index of this thread's record in the thread table.
    index: usize,
    state: Box<CpuState>,
    runner: Box<T1Runner>,
    /// The epoch `runner` and `l1` are valid for.
    epoch: u64,
    /// The profile window ([Shared::window_gen]) this thread last took a batch for.
    window_gen: u64,
    params: RunParams,
    cache_base: u64,
    /// Private `pc -> block` cache: `l1_keys[slot]` is the complement of the PC whose hit
    /// `l1_hits[slot]` holds, so an untouched (zero) slot is empty and the tables cost no
    /// memory until a slot is used.
    l1_keys: Box<[u64]>,
    l1_hits: Box<[std::mem::MaybeUninit<Hit>]>,
    /// `translated` right after this thread's last code-cache flush: a compile that runs out
    /// of space while the count still stands there can never fit.
    flushed_at: Option<u64>,
    executed: u64,
    t0_steps: u64,
    /// Visits of entry PCs this thread found untranslated: a block is translated on its
    /// `cold_visits`-th visit and interpreted before that, as in the solo dispatcher.
    cold: HashMap<u64, u32, PcBuildHasher>,
    cold_visits: u32,
    /// [Ctx::lookup] answered "interpret this visit".
    cold_run: bool,
    /// Visits in a row interpreted because the translator was busy ([BUSY_SKIPS]).
    busy_skips: u32,
    /// [Shared::contention] at this thread's last translation.
    contention: u64,
    cold_steps: u64,
}

impl Ctx {
    /// The dispatcher of the guest thread at `index`, with a runner and block cache of its own.
    ///
    /// The state arrives boxed: a `CpuState` is 14 KiB, and every move of one by value
    /// through a channel slot or a fresh host stack touches four new pages.
    fn new(shared: &'static Shared, peer: Arc<Peer>, index: usize, cpu: Box<CpuState>) -> Ctx {
        // The tables of a guest thread that ended, when there are any: a megabyte of
        // indirect table and 200 KiB of block cache that need not be mapped, faulted in and
        // unmapped again for every `pthread_create`.
        let spare = SPARES.try_lock().ok().and_then(|mut spares| spares.pop());
        let (runner, params, cache_base) = {
            let _guard = lockstat::mutex(Lock::Translator, &shared.translator);
            // SAFETY: the translator lock is held.
            let jit = unsafe { &*shared.jit };
            (
                spare.is_none().then(|| Box::new(jit.t1.new_runner())),
                jit.t1.run_params(),
                jit.cache.rx_addr(),
            )
        };
        let (runner, l1_keys, l1_hits) = match (spare, runner) {
            (Some(Spare(mut runner, mut keys, hits)), _) => {
                // Empty, as a new one is: no entry, no profile allowance taken.
                runner.flush(0);
                runner.grant_profile(i64::MAX);
                keys.fill(0);
                (runner, keys, hits)
            }
            (None, Some(runner)) => (
                runner,
                vec![0u64; L1_ENTRIES].into_boxed_slice(),
                Box::new_uninit_slice(L1_ENTRIES),
            ),
            (None, None) => unreachable!("a runner was made when no spare was found"),
        };
        Ctx {
            shared,
            peer,
            index,
            state: cpu,
            runner,
            // Never a real epoch: the first iteration synchronises.
            epoch: u64::MAX,
            window_gen: u64::MAX,
            params,
            cache_base,
            l1_keys,
            l1_hits,
            flushed_at: None,
            executed: 0,
            t0_steps: 0,
            cold: HashMap::default(),
            cold_visits: if crate::TRANSLATE_AT_ONCE.load(Ordering::Relaxed) {
                1
            } else {
                crate::cold_visits()
            },
            cold_run: false,
            busy_skips: 0,
            contention: 0,
            cold_steps: 0,
        }
    }

    /// This guest thread ended and its host thread is about to: keep its tables for the
    /// next thread ([Ctx::new]). Only after [Ctx::retire], when nothing names the runner.
    fn recycle(self) {
        if self.peer.dead.load(Ordering::SeqCst) {
            // An exec ended this thread without a retire.
            return;
        }
        if let Ok(mut spares) = SPARES.try_lock()
            && spares.len() < SPARE_LIMIT
        {
            spares.push(Spare(self.runner, self.l1_keys, self.l1_hits));
        }
    }

    /// Publish this thread's state for kicks, the fault hook and the signal notification,
    /// and start counting as a running member.
    fn enter(&mut self) {
        let cpu: *mut CpuState = &raw mut *self.state;
        RUNNER.with(|slot| slot.set(&raw const *self.runner));
        CPU.with(|slot| slot.set(cpu));
        shuffle::point();
        {
            let _peers = lockstat::mutex(Lock::Peers, &self.shared.peers);
            self.peer.cpu.store(cpu, Ordering::SeqCst);
        }
        self.shared.world.set_cpu(&self.peer.member, cpu);
        self.shared.world.set_tid(&self.peer.member, gettid());
        self.shared.world.leave_blocked(&self.peer.member);
    }

    /// Withdraw this thread from its siblings' view (it ended, or the process is ending).
    fn retire(&mut self) {
        shuffle::point();
        {
            let mut peers = lockstat::mutex(Lock::Peers, &self.shared.peers);
            self.peer.cpu.store(std::ptr::null_mut(), Ordering::SeqCst);
            peers.retain(|peer| !Arc::ptr_eq(peer, &self.peer));
        }
        self.shared
            .world
            .set_cpu(&self.peer.member, std::ptr::null_mut());
        self.shared.world.leave(&self.peer.member);
        RUNNER.with(|slot| slot.set(std::ptr::null()));
        CPU.with(|slot| slot.set(std::ptr::null_mut()));
        let (executed, t0_steps, cold) = (self.executed, self.t0_steps, self.cold_steps);
        self.shared.with_translator(false, |_, stats| {
            stats.executed_blocks += executed;
            stats.t0_steps += t0_steps;
            stats.cold_steps += cold;
        });
    }

    fn mem(&self) -> ParMem {
        ParMem {
            shared: self.shared,
            held: false,
        }
    }

    /// Take the process lock (a safe point) and make this thread the syscall layer's
    /// current one.
    fn lock_process(&mut self) -> MutexGuard<'static, ()> {
        let guard = self
            .shared
            .world_lock(Lock::Process, &self.peer.member, &self.shared.process);
        // The wait for the lock is a safe point: a sibling's exec may have run meanwhile, and
        // then this thread's record is gone (the caller checks `dead` and leaves).
        if self.peer.dead.load(Ordering::SeqCst) {
            return guard;
        }
        // SAFETY: the process lock is held.
        let sys = unsafe { self.shared.sys() };
        if sys.process.threads.current_index() != self.index {
            sys.process.switch_to(self.index);
        }
        guard
    }

    /// The dispatcher loop of this thread.
    fn run(&mut self) -> Result<Flow, String> {
        let budget = crate::step_budget();
        let mut steps = 0u64;
        loop {
            hostproc::tsan_flush_signals();
            shuffle::hot();
            // Acknowledge any kick first: every condition a kick announces is re-read below,
            // so a kick that lands after this store is seen by the next poll.
            clear_interrupt(&mut self.state);
            // Park first: the stop this thread parks for may be the exec that ends it.
            self.shared.world.safe_point(&self.peer.member);
            if self.peer.dead.load(Ordering::SeqCst) {
                return Ok(Flow::ThreadGone);
            }
            if self.shared.exiting.load(Ordering::SeqCst) {
                return Ok(self.on_exiting());
            }
            // A load first: the flag is almost never set, and an unconditional swap is a
            // locked instruction on every dispatcher entry.
            if (self.peer.attention.load(Ordering::SeqCst)
                && self.peer.attention.swap(false, Ordering::SeqCst))
                || hostproc::forwarded_pending()
                || hostproc::timer_due()
                || hostproc::child_due()
            {
                match self.checkpoint()? {
                    Flow::Continue => {}
                    flow => return Ok(flow),
                }
            }
            self.sync_epoch();
            let window = self.shared.window_gen.load(Ordering::Relaxed);
            if window != self.window_gen || self.runner.profile_spent() {
                self.window_gen = window;
                self.refill_profile()?;
                if self.peer.dead.load(Ordering::SeqCst) {
                    // The wait for the translator was a safe point, and an exec ran
                    // in it: the blocks this thread remembers are gone with the cache.
                    return Ok(Flow::ThreadGone);
                }
            }
            steps += 1;
            if steps > budget {
                return Err(format!(
                    "instruction budget of {budget} exhausted at pc {:#x}",
                    self.state.pc
                ));
            }
            if crate::fp_trap_storm() {
                self.fp_trap_deopt();
            }
            let pc = self.state.pc;
            let slot = (pc >> 2) as usize & (L1_ENTRIES - 1);
            let hit = if self.l1_keys[slot] == !pc {
                // SAFETY: a slot's hit is written before its key.
                Some(unsafe { self.l1_hits[slot].assume_init() })
            } else {
                let hit = self.lookup(pc)?;
                if self.peer.dead.load(Ordering::SeqCst) {
                    // The wait for the translator was a safe point, and an exec ran in it.
                    return Ok(Flow::ThreadGone);
                }
                if let Some(hit) = hit {
                    self.l1_hits[slot].write(hit);
                    self.l1_keys[slot] = !pc;
                    if hit.body != 0 {
                        self.runner.publish(self.cache_base, pc, hit.body);
                    }
                }
                hit
            };
            let flow = match hit {
                Some(hit) => {
                    self.executed += 1;
                    let mut mem = self.mem();
                    match self.runner.run_detached(
                        self.params,
                        &hit.block,
                        &mut self.state,
                        &mut mem,
                    ) {
                        Ok(BlockExit::NextPc(_)) => Flow::Continue,
                        Ok(BlockExit::Syscall { pc }) => {
                            let flow = self.syscall(pc.wrapping_add(4))?;
                            shuffle::warm();
                            flow
                        }
                        Ok(BlockExit::Stop { .. }) => Flow::Exit(0),
                        Err(rox_t1::T1Error::HelperFault { pc, .. }) => {
                            self.state.pc = pc;
                            self.fallback()?
                        }
                        Err(error) => return Err(format!("T1 run at {pc:#x}: {error}")),
                    }
                }
                None if std::mem::take(&mut self.cold_run) => self.cold_block()?,
                None => self.fallback()?,
            };
            match flow {
                Flow::Continue => {}
                flow => return Ok(flow),
            }
        }
    }

    /// Adopt a new code epoch: flush everything this thread remembers about blocks.
    fn sync_epoch(&mut self) {
        let epoch = self.shared.epoch.load(Ordering::SeqCst);
        if epoch == self.epoch {
            return;
        }
        let lookup = lockstat::read(Lock::LookupRead, &self.shared.lookup);
        // The epoch only moves under the mirror's write lock: this is the current one.
        let epoch = self.shared.epoch.load(Ordering::SeqCst);
        if self.epoch < lookup.drops_floor
            || lookup.params != self.params
            || lookup.cache_base != self.cache_base
        {
            self.runner.flush(epoch);
            self.l1_keys.fill(0);
        } else {
            for (_, pcs) in lookup.drops.iter().filter(|(at, _)| *at > self.epoch) {
                for &pc in pcs {
                    let slot = (pc >> 2) as usize & (L1_ENTRIES - 1);
                    if self.l1_keys[slot] == !pc {
                        self.l1_keys[slot] = 0;
                    }
                    self.runner.forget(pc);
                }
            }
            self.runner.adopt(epoch);
        }
        self.params = lookup.params;
        self.cache_base = lookup.cache_base;
        self.epoch = epoch;
    }

    /// Find or translate the block at `pc`; `None` means T1 refuses its first instruction.
    fn lookup(&mut self, pc: u64) -> Result<Option<Hit>, String> {
        {
            let lookup = lockstat::read(Lock::LookupRead, &self.shared.lookup);
            if let Some(hit) = lookup.map.get(&pc) {
                return Ok(Some(*hit));
            }
        }
        // Most blocks of a start-up run a few times, and translating one costs far more
        // than interpreting it. With watched (writable) code every interpreted store would
        // cost a comparison of the watched words, so such a guest translates at once.
        //
        // The transparent code cache is asked on the PC's second visit (a block that runs
        // once is cheaper interpreted than replayed), and right before every translation.
        let mut ask_cache = self.shared.cached.load(Ordering::Relaxed);
        let mut cold_run = false;
        if self.cold_visits > 1 && !self.shared.watched.load(Ordering::Relaxed) {
            let visits = self.cold.entry(pc).or_insert(0);
            *visits += 1;
            if *visits < self.cold_visits {
                cold_run = true;
                ask_cache &= *visits == crate::xcache::REPLAY_VISIT;
            }
            // Otherwise the block is translated now, and a replay is far cheaper whether or
            // not the file was asked before: the visits may predate the generation (a fork
            // child, an `execve` of the same program) or the block was dropped.
        }
        if ask_cache {
            match self.fetch_cached(pc)? {
                Fetched::Hit(hit) => return Ok(Some(hit)),
                Fetched::Dead => return Ok(None),
                Fetched::Miss => {}
            }
        }
        if cold_run {
            self.cold_run = true;
            return Ok(None);
        }
        let mut snap_retries = 0;
        // A prepared translation went stale while it was emitted without the lock: the
        // next round translates with the lock held, so it cannot happen twice.
        let mut par_stale = false;
        'retry: loop {
            // A sibling is translating (a block takes tens of microseconds, a region
            // milliseconds): interpret this visit instead of sleeping on the lock, for a
            // bounded number of visits in a row. With watched code an interpreted store
            // costs a comparison under the same lock, so such a guest waits.
            let mut guard = match self.shared.translator.try_lock() {
                Ok(guard) => {
                    if lockstat::enabled() {
                        lockstat::hit(Lock::Translator);
                    }
                    self.busy_skips = 0;
                    guard
                }
                Err(std::sync::TryLockError::WouldBlock)
                    if {
                        self.shared.contention.fetch_add(1, Ordering::Relaxed);
                        self.busy_skips < BUSY_SKIPS
                    } && snap_retries == 0
                        && BUSY_INTERPRET.load(Ordering::Relaxed)
                        && !self.shared.watched.load(Ordering::Relaxed) =>
                {
                    self.busy_skips += 1;
                    BUSY_INTERPRETED.fetch_add(1, Ordering::Relaxed);
                    self.cold_run = true;
                    return Ok(None);
                }
                _ => {
                    self.busy_skips = 0;
                    self.shared.world_lock(
                        Lock::Translator,
                        &self.peer.member,
                        &self.shared.translator,
                    )
                }
            };
            if self.peer.dead.load(Ordering::SeqCst) {
                return Ok(None);
            }
            // SAFETY: the translator lock is held.
            let (mut jit, mut stats) = unsafe { (&mut *self.shared.jit, &mut *self.shared.stats) };
            if jit.refused.contains(&pc) {
                return Ok(None);
            }
            let block = match jit.blocks.get(&pc) {
                Some(block) => *block,
                None => 'translated: {
                    // A sibling is emitting this very block without the lock (threads that
                    // run the same code reach the same new PC together): wait for its
                    // block instead of emitting a second copy to throw away.
                    if !par_stale
                        && self
                            .shared
                            .emitting
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .contains(&pc)
                    {
                        drop(guard);
                        if BUSY_INTERPRET.load(Ordering::Relaxed)
                            && !self.shared.watched.load(Ordering::Relaxed)
                        {
                            // As when the translator is busy: interpreting this visit
                            // is progress, spinning until the block is there is not.
                            // (Not with watched code, see above.)
                            BUSY_INTERPRETED.fetch_add(1, Ordering::Relaxed);
                            self.cold_run = true;
                            return Ok(None);
                        }
                        if let Some(hit) = self.await_emission(pc) {
                            return Ok(Some(hit));
                        }
                        // It is taking long (descheduled, or it went stale): translate
                        // with the lock held; the sibling drops its copy when it is back.
                        par_stale = true;
                        continue 'retry;
                    }
                    let mut before = jit.t1.code_epoch();
                    // A new phase of the program opens the next profile window, which
                    // counts the blocks translated from here on.
                    let mut window = self.shared.window.load(Ordering::Relaxed);
                    if !window && jit.parallel_rearm(stats)? {
                        self.shared.window.store(true, Ordering::SeqCst);
                        // Every thread charges the new window from its next dispatcher
                        // entry on; a thread deep in a chain is asked to make one.
                        self.shared.window_gen.fetch_add(1, Ordering::SeqCst);
                        self.shared.kick_all();
                    }
                    let mut started = std::time::Instant::now();
                    let compiled = if snap_retries < SNAP_RETRIES {
                        // The translator reads guest code a run of words at a time, each
                        // under a short space read lock, and compiles without the lock, so
                        // a sibling's `mmap` does not wait for the compile. What it read
                        // is checked against memory before the block is used: a write, an
                        // unmap or a permission change that raced the compile discards
                        // everything this compile produced.
                        let snap = SnapMem::new(self.shared);
                        // The emission, most of a translation's time, needs none of the
                        // translator's tables: prepare under the lock, emit without it,
                        // publish under it again (`rox_t1::CompileJob`), so siblings
                        // translate at the same time.
                        let mut job = None;
                        let contention = self.shared.contention.load(Ordering::Relaxed);
                        let contended =
                            std::mem::replace(&mut self.contention, contention) != contention;
                        let mut compiled = if par_stale
                            || !(contended || PAR_ALWAYS.load(Ordering::Relaxed))
                            || !PAR_COMPILE.load(Ordering::Relaxed)
                        {
                            jit.t1.compile(
                                &mut jit.cache,
                                &self.state,
                                &snap,
                                pc,
                                self.shared.persona,
                            )
                        } else {
                            match jit.t1.compile_prepare(
                                &mut jit.cache,
                                &self.state,
                                &snap,
                                pc,
                                self.shared.persona,
                            ) {
                                Ok(rox_t1::Prepared::Done(block)) => Ok(block),
                                Ok(rox_t1::Prepared::Job(prepared)) => {
                                    job = Some(prepared);
                                    // Replaced below.
                                    Err(rox_t1::T1Error::UnsupportedRegisterMap)
                                }
                                Err(error) => Err(error),
                            }
                        };
                        let mut fresh = jit.t1.take_fresh_blocks();
                        if let Some(prepared) = job {
                            // The callees the preparation translated whole are published:
                            // watch and check them before the lock goes.
                            let valid = fresh.is_empty() || {
                                let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
                                // SAFETY: the space read lock is held; this only reads.
                                let mem = unsafe { &*self.shared.mem };
                                jit.guard.sync_blocks(mem, &fresh);
                                self.shared
                                    .watched
                                    .store(!jit.guard.is_empty(), Ordering::SeqCst);
                                snap.still_valid()
                            };
                            if !valid {
                                SNAP_DISCARDS.fetch_add(1, Ordering::Relaxed);
                                self.discard_fresh(jit, stats, &fresh, before)?;
                                stats.translate_ns += started.elapsed().as_nanos() as u64;
                                snap_retries += 1;
                                drop(guard);
                                continue 'retry;
                            }
                            if jit.t1.code_epoch() != before {
                                self.shared.publish_drop(jit, false);
                            }
                            let stamp = (jit.flushes, self.shared.epoch.load(Ordering::SeqCst));
                            if lockstat::enabled() {
                                lockstat::held(started, std::panic::Location::caller());
                            }
                            self.shared
                                .emitting
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(pc);
                            drop(guard);
                            shuffle::point();
                            let emitted = prepared.emit();
                            shuffle::point();
                            let emitted_at = std::time::Instant::now();
                            guard = self.shared.world_lock(
                                Lock::Translator,
                                &self.peer.member,
                                &self.shared.translator,
                            );
                            {
                                let mut emitting = self
                                    .shared
                                    .emitting
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                if let Some(at) = emitting.iter().position(|at| *at == pc) {
                                    emitting.swap_remove(at);
                                }
                            }
                            if self.peer.dead.load(Ordering::SeqCst) {
                                return Ok(None);
                            }
                            // SAFETY: the translator lock is held again (the references
                            // from before the emission are not used past this point).
                            (jit, stats) =
                                unsafe { (&mut *self.shared.jit, &mut *self.shared.stats) };
                            stats.translate_ns +=
                                emitted_at.duration_since(started).as_nanos() as u64;
                            started = std::time::Instant::now();
                            if let Some(block) = jit.blocks.get(&pc) {
                                // A sibling translated the same PC meanwhile.
                                PAR_DUPLICATES.fetch_add(1, Ordering::Relaxed);
                                break 'translated *block;
                            }
                            let finished = if stamp
                                == (jit.flushes, self.shared.epoch.load(Ordering::SeqCst))
                            {
                                before = jit.t1.code_epoch();
                                window = self.shared.window.load(Ordering::Relaxed);
                                jit.t1.compile_finish(
                                    &mut jit.cache,
                                    &snap,
                                    emitted,
                                    self.shared.persona,
                                )
                            } else {
                                Ok(None)
                            };
                            compiled = match finished {
                                Ok(Some(block)) => Ok(block),
                                Ok(None) => {
                                    PAR_STALE.fetch_add(1, Ordering::Relaxed);
                                    par_stale = true;
                                    drop(guard);
                                    continue 'retry;
                                }
                                Err(error) => Err(error),
                            };
                            fresh = jit.t1.take_fresh_blocks();
                            PAR_COMPILED.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some((at, pause)) = snap_test_delay()
                            && at == pc
                        {
                            std::thread::sleep(pause);
                        }
                        let valid = {
                            let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
                            // SAFETY: the space read lock is held; this only reads.
                            let mem = unsafe { &*self.shared.mem };
                            // The watch first (it marks the summary a writer consults
                            // without the translator), then the comparison: a write
                            // before the comparison fails it, a later one finds the watch.
                            jit.guard.sync_blocks(mem, &fresh);
                            self.shared
                                .watched
                                .store(!jit.guard.is_empty(), Ordering::SeqCst);
                            snap.still_valid()
                        };
                        if valid {
                            compiled
                        } else {
                            SNAP_DISCARDS.fetch_add(1, Ordering::Relaxed);
                            self.discard_fresh(jit, stats, &fresh, before)?;
                            stats.translate_ns += started.elapsed().as_nanos() as u64;
                            snap_retries += 1;
                            drop(guard);
                            continue 'retry;
                        }
                    } else {
                        // The code keeps changing under the compile: hold the lock.
                        let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
                        // SAFETY: the space read lock is held; translation only reads.
                        let mem = unsafe { &*self.shared.mem };
                        let compiled = jit.t1.compile(
                            &mut jit.cache,
                            &self.state,
                            mem,
                            pc,
                            self.shared.persona,
                        );
                        if compiled.is_ok() {
                            jit.guard.sync_fresh(&mut jit.t1, mem);
                        }
                        compiled
                    };
                    stats.translate_ns += started.elapsed().as_nanos() as u64;
                    if lockstat::enabled() {
                        lockstat::held(started, std::panic::Location::caller());
                    }
                    if jit.t1.code_epoch() != before {
                        self.shared.publish_drop(jit, false);
                    }
                    self.shared
                        .watched
                        .store(!jit.guard.is_empty(), Ordering::Relaxed);
                    match compiled {
                        Ok(block) => {
                            stats.translated += 1;
                            jit.note_translated(pc, window);
                            jit.blocks.insert(pc, block);
                            block
                        }
                        Err(rox_t1::T1Error::Unsupported { .. }) => {
                            jit.refused.insert(pc);
                            return Ok(None);
                        }
                        // The PC is not executable memory: T0 raises the guest's fault
                        // (the page may be mapped later, so this is not remembered).
                        Err(rox_t1::T1Error::Fetch { pc: at, .. }) if at == pc => {
                            return Ok(None);
                        }
                        Err(rox_t1::T1Error::Cache(rox_cache::CacheError::OutOfSpace {
                            ..
                        })) if self.flushed_at != Some(stats.translated) => {
                            // Reusing code bytes needs every thread out of generated code:
                            // drop the lock, stop the world, flush, and translate again.
                            // Siblings fill the new cache too, so this can come round more
                            // than once; it only fails for good when nothing at all was
                            // translated since this thread's own flush (the block does not
                            // fit into an empty cache).
                            let full = jit.flushes;
                            drop(guard);
                            if let Some(translated) = self.flush_cache(Some(full)) {
                                self.flushed_at = Some(translated);
                            }
                            if self.peer.dead.load(Ordering::SeqCst) {
                                return Ok(None);
                            }
                            continue 'retry;
                        }
                        Err(error) => return Err(format!("T1 compile at {pc:#x}: {error}")),
                    }
                }
            };
            let hit = Hit {
                block,
                body: jit.t1.body_entry(&jit.cache, pc).unwrap_or(0),
            };
            lockstat::write(Lock::LookupWrite, &self.shared.lookup)
                .map
                .insert(pc, hit);
            return Ok(Some(hit));
        }
    }

    /// Wait a little for the block at `pc` that a sibling is emitting ([Ctx::lookup]). An
    /// emission takes a few microseconds; `None` when the block is not there after
    /// [EMISSION_WAIT] (the caller then translates it itself).
    fn await_emission(&mut self, pc: u64) -> Option<Hit> {
        let started = std::time::Instant::now();
        PAR_AWAITED.fetch_add(1, Ordering::Relaxed);
        loop {
            for _ in 0..32 {
                std::hint::spin_loop();
            }
            // A stop (a fork, an exec, a cache flush) may be waiting for this thread.
            self.shared.world.safe_point(&self.peer.member);
            if self.peer.dead.load(Ordering::SeqCst) {
                return None;
            }
            if let Some(hit) = lockstat::read(Lock::LookupRead, &self.shared.lookup)
                .map
                .get(&pc)
            {
                if lockstat::enabled() {
                    PAR_AWAIT_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                return Some(*hit);
            }
            if started.elapsed() > emission_wait() {
                PAR_AWAIT_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                PAR_AWAIT_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
    }

    /// What a translation read changed under it: drop every block it published.
    fn discard_fresh(
        &self,
        jit: &mut T1Jit,
        stats: &mut JitStats,
        fresh: &[(u64, u32)],
        before: u64,
    ) -> Result<(), String> {
        let stale: Vec<u64> = fresh.iter().map(|(pc, _)| *pc).collect();
        let report = jit
            .t1
            .invalidate_blocks(&jit.cache, &stale)
            .map_err(|error| format!("T1 invalidation: {error}"))?;
        crate::forget_blocks(&report, jit, stats);
        for pc in &stale {
            jit.guard.unwatch(*pc);
        }
        if jit.t1.code_epoch() != before {
            self.shared.publish_drop(jit, false);
        }
        Ok(())
    }

    /// Look `pc` up in the transparent code cache (`xcache.rs`): replay its block from the
    /// generation's file, or the recorded tier-up window whose region starts there. Like a
    /// translation, this runs under the translator lock and writes only bytes no thread
    /// runs yet.
    fn fetch_cached(&mut self, pc: u64) -> Result<Fetched, String> {
        let guard =
            self.shared
                .world_lock(Lock::Translator, &self.peer.member, &self.shared.translator);
        if self.peer.dead.load(Ordering::SeqCst) {
            return Ok(Fetched::Dead);
        }
        // SAFETY: the translator lock is held.
        let (jit, stats) = unsafe { (&mut *self.shared.jit, &mut *self.shared.stats) };
        if !jit.xcache.active() {
            self.shared.cached.store(false, Ordering::Relaxed);
            return Ok(Fetched::Miss);
        }
        if !jit.blocks.contains_key(&pc) {
            let before = jit.t1.code_epoch();
            {
                let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
                // SAFETY: the space read lock is held; replaying only reads guest memory.
                let mem = unsafe { &*self.shared.mem };
                if jit.xcache.has_head(pc) {
                    jit.xcache_replay(pc, mem, stats);
                }
                if !jit.blocks.contains_key(&pc) {
                    jit.xcache_fetch(pc, mem, stats);
                }
            }
            let full = jit
                .tier
                .as_mut()
                .is_some_and(|tier| std::mem::take(&mut tier.cache_full));
            if jit.t1.code_epoch() != before {
                self.shared.publish_drop(jit, false);
            }
            self.shared
                .watched
                .store(!jit.guard.is_empty(), Ordering::Relaxed);
            if full {
                // A region compile ran out of space part-way: start from an empty cache.
                drop(guard);
                self.flush_cache(None);
                return Ok(Fetched::Miss);
            }
        }
        let Some(block) = jit.blocks.get(&pc).copied() else {
            return Ok(Fetched::Miss);
        };
        let hit = Hit {
            block,
            body: jit.t1.body_entry(&jit.cache, pc).unwrap_or(0),
        };
        lockstat::write(Lock::LookupWrite, &self.shared.lookup)
            .map
            .insert(pc, hit);
        Ok(Fetched::Hit(hit))
    }

    /// A trap storm ([crate::fp_trap_storm]): stop the world and fall back to checked FP
    /// ([crate::T1Jit::fp_trap_deopt]). Every thread then finds new run parameters at its
    /// next synchronisation and stops entering generated code with the traps armed.
    fn fp_trap_deopt(&mut self) {
        let stop = self.shared.world.stop(Some(&self.peer.member));
        if !self.peer.dead.load(Ordering::SeqCst) {
            self.shared.with_translator(true, |jit, _| {
                jit.fp_trap_deopt();
                self.shared.window.store(false, Ordering::SeqCst);
            });
        }
        drop(stop);
        self.sync_epoch();
    }

    /// The code cache is full: stop the world (reusing code bytes needs every thread out of
    /// generated code), drop every translation and start again from an empty cache.
    ///
    /// `full` is the flush count the caller saw when it ran out of space: a sibling that ran
    /// out at the same time may have flushed already while this thread waited for its turn
    /// to stop, and then the fresh cache is left alone. Returns the translation count right
    /// after a flush this thread did.
    fn flush_cache(&mut self, full: Option<u64>) -> Option<u64> {
        let stop = self.shared.world.stop(Some(&self.peer.member));
        let (guard, flushed) = {
            let guard = lockstat::mutex(Lock::Translator, &self.shared.translator);
            // SAFETY: the translator lock is held.
            let (jit, stats) = unsafe { (&mut *self.shared.jit, &*self.shared.stats) };
            let stale = full.is_some_and(|full| jit.flushes != full);
            (guard, (!stale).then_some(stats.translated))
        };
        drop(guard);
        if flushed.is_some() && !self.peer.dead.load(Ordering::SeqCst) {
            self.shared.with_translator(true, |jit, _| {
                jit.flush_code_cache();
                // An open window's counters went with the blocks; the next phase opens one.
                self.shared.window.store(false, Ordering::SeqCst);
            });
        }
        drop(stop);
        self.sync_epoch();
        flushed
    }

    /// This thread's allowance of profiled block entries is spent, or a window opened: take
    /// the next batch out of the open window's budget, finish the window when that is
    /// spent, and count without a limit while no window is open.
    ///
    /// The budget word of the counter table is shared by every thread, so generated code
    /// does not touch it: a profiled block charges its entry to a word of its own thread
    /// (a plain decrement), and only this refill, once per [PROFILE_BATCH] entries, is an
    /// atomic update of the shared word.
    fn refill_profile(&mut self) -> Result<(), String> {
        if self.shared.window.load(Ordering::SeqCst) {
            // SAFETY: `params` was synchronised by the caller and the profile table is
            // shared (it lives as long as the translator), so the budget word is live.
            if unsafe { self.params.profile_take(PROFILE_BATCH) } {
                self.runner.grant_profile(i64::from(PROFILE_BATCH) - 1);
                return Ok(());
            }
            self.finish_window()?;
        }
        // A window that is open again (or could not be finished) is charged at the next
        // refill; without one, the counters that are left never stop this thread.
        self.runner
            .grant_profile(if self.shared.window.load(Ordering::SeqCst) {
                i64::from(PROFILE_BATCH)
            } else {
                i64::MAX
            });
        Ok(())
    }

    /// The profile window's budget is spent (every thread's next refill finds it so):
    /// the first thread to get the translator promotes the window's hot loops to regions
    /// and retranslates its other hot blocks without counters; the rest find it done.
    ///
    /// Publication is what an invalidation is (design doc sections 7 and 14): a region
    /// displaces the T1 block at its head, the displaced blocks go through the drop log and
    /// the epoch, and their code stays valid for the threads still inside them, which leave
    /// at their next poll. Nothing rewrites code another thread may be executing except
    /// aligned chain displacements and the two-byte head of a finished window's counter
    /// regions (a short jump over the counter, stored atomically inside one cache line).
    fn finish_window(&mut self) -> Result<(), String> {
        let guard =
            self.shared
                .world_lock(Lock::Translator, &self.peer.member, &self.shared.translator);
        if self.peer.dead.load(Ordering::SeqCst) {
            // An exec ran in the wait for the lock, which was a safe point: this thread is
            // gone, and the translator and its window are the new image's.
            return Ok(());
        }
        // SAFETY: the translator lock is held.
        let (jit, stats) = unsafe { (&mut *self.shared.jit, &mut *self.shared.stats) };
        if !self.shared.window.load(Ordering::SeqCst) || !jit.t1.entry_profile_expired() {
            // A sibling finished the window, or stopped the world (a cache flush, a fork)
            // while this thread waited for the lock, which was a safe point: what this
            // thread remembers about blocks may be stale.
            drop(guard);
            self.sync_epoch();
            return Ok(());
        }
        let started = std::time::Instant::now();
        let before = jit.t1.code_epoch();
        let finished = {
            let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
            // SAFETY: the space read lock is held; planning and translation only read.
            let mem = unsafe { &*self.shared.mem };
            jit.finish_tier_window(mem, stats)
        };
        self.shared.window.store(false, Ordering::SeqCst);
        let full = jit
            .tier
            .as_mut()
            .is_some_and(|tier| std::mem::take(&mut tier.cache_full));
        if jit.t1.code_epoch() != before {
            self.shared.publish_drop(jit, false);
        }
        self.shared
            .watched
            .store(!jit.guard.is_empty(), Ordering::Relaxed);
        stats.tier_ns += started.elapsed().as_nanos() as u64;
        if lockstat::enabled() {
            lockstat::held(started, std::panic::Location::caller());
        }
        drop(guard);
        finished?;
        if full {
            // A region compile ran out of space part-way: start over from an empty cache.
            self.flush_cache(None);
        }
        self.sync_epoch();
        Ok(())
    }

    /// Interpret one cold visit of the block at the current PC: up to the first instruction
    /// that does not fall through, the first syscall, or a PC this thread has a block for.
    ///
    /// An ordinary instruction (not of the system class, not an `SVC`) cannot ask for a
    /// cache flush and needs nothing but guest memory, so a run of them is stepped under one
    /// space read lock: taking and releasing the lock for the fetch and again for every step
    /// was a third of this dispatcher's time on a start-up, which is mostly cold visits.
    /// Everything else, and every trap, goes through [Ctx::fallback] with the lock released.
    fn cold_block(&mut self) -> Result<Flow, String> {
        let mut space = None;
        for _ in 0..crate::COLD_BLOCK_INSNS {
            let pc = self.state.pc;
            let guard = space
                .take()
                .unwrap_or_else(|| lockstat::read(Lock::SpaceRead, &self.shared.space));
            let mut mem = ParMem {
                shared: self.shared,
                held: true,
            };
            let word = mem.read_u32(pc).ok();
            let syscall = word.is_some_and(|word| word & 0xffe0_001f == 0xd400_0001);
            let plain = word.is_some_and(|word| word & 0xffc0_0000 != 0xd500_0000) && !syscall;
            self.cold_steps += 1;
            let flow = if plain {
                match step_with(&mut self.state, &mut mem, &self.shared.persona) {
                    Ok(()) if !self.shared.watched.load(Ordering::Relaxed) => {
                        space = Some(guard);
                        Flow::Continue
                    }
                    Ok(()) => {
                        drop(guard);
                        self.check_watched()?;
                        Flow::Continue
                    }
                    Err(trap) => {
                        drop(guard);
                        let flow = self.trap(trap)?;
                        self.check_watched()?;
                        flow
                    }
                }
            } else {
                drop(guard);
                let flow = self.fallback()?;
                self.t0_steps -= 1;
                flow
            };
            match flow {
                Flow::Continue => {}
                flow => return Ok(flow),
            }
            let next = self.state.pc;
            if syscall
                || next != pc.wrapping_add(4)
                || self.l1_keys[(next >> 2) as usize & (L1_ENTRIES - 1)] == !next
            {
                break;
            }
        }
        Ok(Flow::Continue)
    }

    /// Execute one instruction in T0 (T1 refused it, or a helper needs the trap path).
    fn fallback(&mut self) -> Result<Flow, String> {
        self.t0_steps += 1;
        let pc = self.state.pc;
        // One read lock for the whole step instead of one per access; it is released
        // before anything below takes the translator, the process or the space for writing.
        let space = lockstat::read(Lock::SpaceRead, &self.shared.space);
        let mut mem = ParMem {
            shared: self.shared,
            held: true,
        };
        let word = mem.read_u32(pc).ok();
        let flush = word.map_or(Flush::None, |word| {
            decode_flush(word, pc, &self.state, &self.shared.persona)
        });
        // The system class stores to guest memory only through a `SYS` (`DC ZVA` and its
        // kin): a register move, a hint, a barrier or an `IC` cannot change watched code,
        // so the word check after it would be wasted (HotSpot issues an `IC IVAU` per
        // cache line of every method it installs).
        let mut stores = word.is_none_or(|word| {
            let system = word & 0xffc0_0000 == 0xd500_0000;
            let reads = word & (1 << 21) != 0;
            let sys = (word >> 19) & 3 == 1;
            let clean = crate::smc::is_cache_clean(word);
            !system || (sys && !reads && flush == Flush::None && !clean)
        });
        let mut flow = Flow::Continue;
        if flush == Flush::All {
            // IC IALLU: its only effect is the flush below.
            self.state.pc = pc.wrapping_add(4);
            drop(space);
        } else {
            let stepped = step_with(&mut self.state, &mut mem, &self.shared.persona);
            drop(space);
            match stepped {
                Ok(()) => {}
                Err(trap) => {
                    // A syscall or a signal frame may have written anywhere.
                    stores = true;
                    flow = self.trap(trap)?;
                }
            }
        }
        if flush != Flush::None {
            self.shared
                .with_translator(false, |jit, stats| apply_flush(flush, jit, stats))?;
        }
        if stores {
            self.check_watched()?;
        }
        Ok(flow)
    }

    /// Compare the watched guest words with memory and drop the blocks whose code changed.
    fn check_watched(&mut self) -> Result<(), String> {
        if !self.shared.watched.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.shared.with_translator(false, |jit, stats| {
            let _space = lockstat::read(Lock::SpaceRead, &self.shared.space);
            // SAFETY: the space read lock is held; the check only reads.
            let mem = unsafe { &*self.shared.mem };
            invalidate_changed(jit, mem, stats)
        })
    }

    /// Act on a T0 trap.
    fn trap(&mut self, trap: Trap) -> Result<Flow, String> {
        use rox_linux_user::signal::{self, SigInfo};
        let info = match trap {
            Trap::Syscall { pc, .. } => {
                let flow = self.syscall(pc.wrapping_add(4));
                shuffle::warm();
                return flow;
            }
            Trap::MemoryFault { error, .. } => signal::fault_info(error),
            Trap::Undefined { pc, word } => {
                eprintln!("rox: undefined instruction {word:#010x} at pc={pc:#x}");
                SigInfo::fault(signal::SIGILL, signal::ILL_ILLOPC, pc)
            }
            Trap::Unimplemented { pc, word } => {
                eprintln!("rox: unimplemented instruction {word:#010x} at pc={pc:#x}");
                SigInfo::fault(signal::SIGILL, signal::ILL_ILLOPC, pc)
            }
            Trap::Breakpoint { pc, imm } => {
                eprintln!("rox: breakpoint #{imm} at pc={pc:#x}");
                SigInfo::fault(signal::SIGTRAP, signal::TRAP_BRKPT, pc)
            }
            Trap::Halt => return Ok(Flow::Exit(0)),
            Trap::Wait => {
                // WFE/WFI at EL0 is a hint: retire it and let a sibling have the CPU.
                self.state.pc = self.state.pc.wrapping_add(4);
                // SAFETY: sched_yield has no arguments.
                unsafe { raw_syscall(SYS_SCHED_YIELD, [0; 6]) };
                return Ok(Flow::Continue);
            }
        };
        let guard = self.lock_process();
        if self.peer.dead.load(Ordering::SeqCst) {
            return Ok(Flow::ThreadGone);
        }
        // SAFETY: the process lock is held.
        let (mem, sys, bridge) =
            unsafe { (self.shared.mem(), self.shared.sys(), self.shared.bridge()) };
        // Delivering a signal can map the sigreturn trampoline page: a VMA change.
        let space = lockstat::write(Lock::SpaceWrite, &self.shared.space);
        let step = raise_fault(info, &mut self.state, mem, sys, bridge);
        drop(space);
        drop(guard);
        Ok(step.into())
    }

    /// Deliver what is queued for this thread (and move signals other processes sent into
    /// the guest queues).
    fn checkpoint(&mut self) -> Result<Flow, String> {
        let guard = self.lock_process();
        if self.peer.dead.load(Ordering::SeqCst) {
            return Ok(Flow::ThreadGone);
        }
        // SAFETY: the process lock is held.
        let (mem, sys, threading, bridge) = unsafe {
            (
                self.shared.mem(),
                self.shared.sys(),
                self.shared.threading(),
                self.shared.bridge(),
            )
        };
        if sys.host_signal_pending() {
            sys.drain_host_signals();
            // A process-directed signal goes to whichever thread does not block it.
            self.shared.attention_all(Some(&self.peer));
        }
        if hostproc::timer_due() {
            self.shared.service_timers(sys);
        }
        self.shared.service_children(sys);
        // Delivering a signal can map the sigreturn trampoline page: a VMA change.
        let space = lockstat::write(Lock::SpaceWrite, &self.shared.space);
        let step = threading.checkpoint(mem, sys, &mut self.state, bridge);
        drop(space);
        drop(guard);
        Ok(step?.into())
    }

    /// The process is ending (another thread said so).
    fn on_exiting(&mut self) -> Flow {
        let leader = self.shared.leader.load(Ordering::SeqCst) == gettid();
        if leader && !self.shared.detached.load(Ordering::SeqCst) {
            // The caller of [run] reports the status; see [Ctx::finish].
            return Flow::Exit(0);
        }
        // Somebody else ends the process: stay out of everything until it is gone.
        self.shared.world.enter_blocked(&self.peer.member);
        loop {
            std::thread::park();
        }
    }

    /// Execute the syscall the guest issued; it resumes at `resume_pc`.
    fn syscall(&mut self, resume_pc: u64) -> Result<Flow, String> {
        let number = self.state.xr(8);
        let args = [
            self.state.xr(0),
            self.state.xr(1),
            self.state.xr(2),
            self.state.xr(3),
            self.state.xr(4),
            self.state.xr(5),
        ];
        // `clock_gettime` needs nothing of the process: the host clock and a 16-byte store.
        // A Go or Java guest reads the clock a hundred thousand times a second, and each
        // call queued on the process lock behind whatever a sibling's syscall was doing
        // (§26). Signals are not looked at here: the dispatcher's own checks deliver them.
        let plain_clock = number == nr::CLOCK_GETTIME
            && !self.shared.gated.load(Ordering::Relaxed)
            && !rox_linux_user::strace::enabled();
        // A timespec stored over watched code takes the ordinary path and its comparison.
        let over_code = plain_clock
            && self.shared.watched.load(Ordering::Relaxed)
            && crate::smc::may_be_watched(args[1], args[1].saturating_add(16));
        if plain_clock && !over_code {
            SYSCALLS.fetch_add(1, Ordering::Relaxed);
            FAST_CLOCK.fetch_add(1, Ordering::Relaxed);
            self.state.exclusive_valid = false;
            self.state.pc = resume_pc;
            let result = match clock::now_ns(args[0] as i32) {
                Ok(ns) => {
                    let mut buf = [0u8; 16];
                    buf[..8].copy_from_slice(&((ns / 1_000_000_000) as u64).to_le_bytes());
                    buf[8..].copy_from_slice(&((ns % 1_000_000_000) as u64).to_le_bytes());
                    match self.mem().write(args[1], &buf) {
                        Ok(()) => 0,
                        Err(_) => -14, // EFAULT
                    }
                }
                Err(errno) => -i64::from(errno),
            };
            self.state.set_xr(0, result as u64);
            return Ok(Flow::Continue);
        }
        // The lock-free calls: a futex is a host futex on the same word, a yield is a yield.
        if matches!(number, nr::FUTEX | nr::FUTEX_WAITV | nr::SCHED_YIELD) {
            SYSCALLS.fetch_add(1, Ordering::Relaxed);
            // `--strace` prints under the process lock; the call itself still runs outside.
            let traced = rox_linux_user::strace::enabled();
            let pending = if traced {
                let guard = self.lock_process();
                // SAFETY: the process lock is held.
                let (mem, sys) = unsafe { (self.shared.mem(), self.shared.sys()) };
                let pending = rox_linux_user::strace::enter(sys.process.pid, number, args, mem);
                drop(guard);
                pending
            } else {
                None
            };
            self.state.exclusive_valid = false;
            let end = match number {
                nr::FUTEX => self.futex(args),
                nr::FUTEX_WAITV => self.futex_waitv(args),
                _ => {
                    // SAFETY: sched_yield has no arguments.
                    unsafe { raw_syscall(SYS_SCHED_YIELD, [0; 6]) };
                    FutexEnd::Value(0)
                }
            };
            match end {
                FutexEnd::Value(value) => {
                    self.state.pc = resume_pc;
                    self.state.set_xr(0, value as u64);
                }
                // The registers still hold the arguments: run the `svc` again once the
                // signal is delivered.
                FutexEnd::Restart => self.state.pc = resume_pc.wrapping_sub(4),
            }
            if traced {
                let guard = self.lock_process();
                // SAFETY: the process lock is held.
                let mem = unsafe { self.shared.mem() };
                match end {
                    FutexEnd::Value(value) => {
                        rox_linux_user::strace::exit_raw(pending, value as u64, mem);
                    }
                    FutexEnd::Restart => rox_linux_user::strace::exit_unknown(pending, mem),
                }
                drop(guard);
            }
            return Ok(Flow::Continue);
        }
        let new_thread = creates_thread(number, &args, &self.mem());
        // A fork copies this host process and an exec replaces the address space: both need
        // every other thread parked, and the stop has to begin before any lock is taken.
        let process_change =
            !new_thread && matches!(number, nr::CLONE | nr::CLONE3 | nr::EXECVE | nr::EXECVEAT);
        let (shared, peer) = (self.shared, self.peer.clone());
        // The process bridge suspends one vfork parent at a time. A second thread that vforks
        // meanwhile (Go starts several children at once) waits for the first child's exec.
        let vfork = process_change
            && clone_flags(number, &args, &self.mem())
                .is_some_and(|flags| flags & thread::CLONE_VFORK != 0);
        if vfork {
            let guard = self.lock_process();
            // SAFETY: the process lock is held.
            let (sys, bridge) = unsafe { (self.shared.sys(), self.shared.bridge()) };
            bridge.service_nonblocking(sys);
            let busy = bridge.vfork_pending();
            drop(guard);
            if busy {
                self.state.pc = resume_pc.wrapping_sub(4);
                self.shared.world.enter_blocked(&self.peer.member);
                std::thread::sleep(std::time::Duration::from_micros(200));
                self.shared.world.leave_blocked(&self.peer.member);
                return Ok(Flow::Continue);
            }
        }
        // An exec replaces the address space, which a sibling's blocked host call may still
        // name (a futex word, a waiter array): those calls are ended first.
        let exec = matches!(number, nr::EXECVE | nr::EXECVEAT);
        let stop = process_change.then(|| {
            if exec {
                shared.world.stop_evicting(Some(&peer.member))
            } else {
                shared.world.stop(Some(&peer.member))
            }
        });
        // A new thread's host thread is started outside the process lock.
        let host_thread = if new_thread {
            self.start_host_thread()
        } else {
            None
        };
        let guard = self.lock_process();
        if self.peer.dead.load(Ordering::SeqCst) {
            // A sibling's exec replaced the process while this thread waited for the lock.
            return Ok(Flow::ThreadGone);
        }
        let held = lockstat::enabled().then(std::time::Instant::now);
        // SAFETY: the process lock is held.
        if vfork && unsafe { self.shared.bridge() }.vfork_pending() {
            // Another thread's vfork won the race since the check above.
            drop(guard);
            drop(stop);
            self.state.pc = resume_pc.wrapping_sub(4);
            return Ok(Flow::Continue);
        }
        // SAFETY: the process lock is held.
        let (mem, sys, threading, bridge) = unsafe {
            (
                self.shared.mem(),
                self.shared.sys(),
                self.shared.threading(),
                self.shared.bridge(),
            )
        };
        SYSCALLS.fetch_add(1, Ordering::Relaxed);
        let pending = rox_linux_user::strace::enter(sys.process.pid, number, args, mem);
        self.state.pc = resume_pc;
        self.state.exclusive_valid = false;
        // SAFETY: the process lock is held.
        let tracker = unsafe { &mut *self.shared.tracker };
        if number == nr::MMAP {
            tracker.before_mmap(&sys.fds, args[4] as i64, args[5], args[3] as i32);
        }
        // A blocking host call would hold the process lock, so every call that can wait is
        // made cooperative: it records what it waits for and this thread waits outside.
        let _ = sys.process.threads.take_blocking_io();
        bridge.sync_tty_state(sys);
        let pid_before = hostproc::pid();
        let mut exec_done = false;
        let outcome = if new_thread {
            self.clone_thread(number, args, host_thread)
        } else {
            // A fork must not copy a registry or world lock that another thread holds.
            // The same goes for the translator lock: a thread that is starting ([Ctx::new])
            // or ending ([Ctx::retire]) takes it without being a running member, so the stop
            // does not wait for it, and a child that inherited it locked would wait forever.
            let fork_guards = process_change.then(|| {
                (
                    lockstat::mutex(Lock::Translator, &self.shared.translator),
                    lockstat::mutex(Lock::Peers, &self.shared.peers),
                    self.shared.world.fork_guards(),
                    // Taken by host threads that have no guest thread any more (one that
                    // is ending, the leader waiting for the process's end), which no stop
                    // waits for.
                    self.shared.exit.lock().unwrap_or_else(|e| e.into_inner()),
                    self.shared
                        .handoff
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                )
            });
            // A fork may rework the VMA table (private copies of shared ranges) while a
            // blocked sibling reads guest memory; the child inherits the lock held by its
            // only thread and releases it here like the parent.
            let space =
                process_change.then(|| lockstat::write(Lock::SpaceWrite, &self.shared.space));
            let intercepted =
                intercept_process(number, args, &mut self.state, mem, sys, threading, bridge);
            drop(space);
            let intercepted = intercepted?;
            drop(fork_guards);
            match intercepted {
                Some(Intercept::Done(outcome)) => outcome,
                Some(Intercept::Exec(request)) => {
                    // The old image's blocks go to the transparent code cache while its
                    // memory is still there. Siblings may run meanwhile: the translator
                    // lock keeps the block set still, and a chain patch they make is a
                    // displacement the importer rewrites anyway.
                    self.shared
                        .with_translator(false, |jit, _| jit.xcache_save(mem));
                    let _space = lockstat::write(Lock::SpaceWrite, &self.shared.space);
                    match exec_in_place(
                        request,
                        &mut self.state,
                        mem,
                        sys,
                        threading,
                        bridge,
                        self.shared.persona,
                        Some(tracker),
                    ) {
                        Ok(()) => {
                            exec_done = true;
                            SyscallOutcome::Value(0)
                        }
                        Err(errno) => SyscallOutcome::Errno(errno),
                    }
                }
                None => {
                    sys.process.cooperative_io = true;
                    if number == nr::SET_ROBUST_LIST {
                        // The host kernel walks the guest's list if this host thread dies
                        // without running the guest's exit path (exit_group, a fatal signal).
                        // SAFETY: the kernel validates the head when it walks it.
                        unsafe { raw_syscall(SYS_SET_ROBUST_LIST, [args[0], 24, 0, 0, 0, 0]) };
                    }
                    let _space = SpaceGuard::take(self.shared, !keeps_map(number), mem, number);
                    sys.dispatch_with_cpu_mut(mem, number, args, &mut self.state)
                }
            }
        };
        if matches!(number, nr::PRCTL | nr::SECCOMP) {
            self.shared.gated.store(true, Ordering::SeqCst);
        }
        if pending.is_some() {
            rox_linux_user::strace::exit(pending, &outcome, mem);
        }
        if number == nr::MMAP
            && let SyscallOutcome::Value(address) = outcome
        {
            tracker.after_mmap(address);
        }
        let forked_child = hostproc::pid() != pid_before;
        if forked_child || exec_done {
            self.become_only_thread(forked_child);
        }
        if bridge.take_reset() {
            self.shared.polls.store(false, Ordering::SeqCst);
            let reset = self.shared.with_translator(true, |jit, _| {
                if exec_done && let Some(tier) = jit.tier.as_mut() {
                    tier.restart();
                }
                jit.reset_for_process()
            });
            reset?;
            // This process stays in the parallel runtime: give its translator the polls
            // (a signal from another process must reach a loop) and the tier-up right away.
            self.shared.ensure_polls();
            self.sync_epoch();
        }
        drop(stop);
        // The comparison comes before the page refresh below: a watched block whose page was
        // just unmapped is dropped here (the refresh would only forget its watch and leave
        // the block running code that no longer exists).
        if self.shared.watched.load(Ordering::Relaxed) {
            let result = match outcome {
                SyscallOutcome::Value(value) => value,
                _ => u64::MAX,
            };
            let written = syscall_writes(number, &args, result);
            // A known range that holds no watched code needs no comparison and no
            // translator lock (`smc::may_be_watched` is a lock-free summary).
            if written.is_none_or(|ranges| {
                ranges
                    .iter()
                    .any(|(start, end)| crate::smc::may_be_watched(*start, *end))
            }) {
                self.shared.with_translator(false, |jit, stats| {
                    invalidate_changed_in(jit, mem, stats, written.as_ref().map(|r| &r[..]))
                })?;
            }
        }
        if syscall_may_change_code(number) {
            let writable = syscall_may_make_code_writable(number, args[3]);
            // The pages the call can have changed, when it names them: only the watched
            // blocks there are looked at again (a managed runtime re-protects pages
            // thousands of times with a hundred thousand blocks watched).
            let result = match outcome {
                SyscallOutcome::Value(value) => value,
                _ => u64::MAX,
            };
            const PROT_GROWS: u64 = 0x0300_0000;
            // Mappings are page granular (up to 64 KiB pages on the host side).
            let pages = |addr: u64, len: u64| {
                (
                    addr & !0xffff,
                    addr.saturating_add(len).saturating_add(0xffff) & !0xffff,
                )
            };
            let changed = match number {
                nr::MPROTECT if args[2] & PROT_GROWS != 0 => None,
                nr::MPROTECT | nr::MUNMAP | nr::MADVISE => Some(pages(args[0], args[1])),
                nr::MMAP if (result as i64) < 0 && (result as i64) >= -4095 => Some((0, 0)),
                nr::MMAP => Some(pages(result, args[1])),
                _ => None,
            };
            // Nothing mapped (a failed `mmap`): nothing to look at.
            if changed.is_none_or(|(start, end)| start < end) {
                self.shared.with_translator(false, |jit, _| {
                    match changed {
                        Some((start, end)) => jit.guard.refresh_pages_in(mem, start, end),
                        None => jit.guard.refresh_pages(mem),
                    }
                    if writable {
                        sync_code_guard(jit, mem, number, &args);
                    }
                });
            }
        }
        if number == nr::EPOLL_CTL && matches!(outcome, SyscallOutcome::Value(0)) {
            // A sibling parked in `epoll_pwait` waits on the members the set had when it
            // parked: run its call again so it sees the new interest list (the kernel's
            // epoll does this for a waiter; Go adds a child's pipe while its poller sleeps).
            if sys.process.threads.wake_retries(false) > 0 {
                self.shared.kick_waiters(&self.peer);
            }
        }
        // A signal this call queued may be for a sibling.
        let signals = matches!(
            number,
            nr::KILL | nr::TKILL | nr::TGKILL | nr::RT_SIGQUEUEINFO | nr::RT_TGSIGQUEUEINFO
        );
        if let Some(held) = held {
            lockstat::held_syscall(held, number);
        }
        self.shared.service_timers(sys);
        if signals {
            // A thread-directed signal concerns one sibling; a process-directed one goes to
            // whichever thread does not block it.
            let target = match number {
                nr::TKILL => Some(args[0] as u32),
                nr::TGKILL | nr::RT_TGSIGQUEUEINFO => Some(args[1] as u32),
                _ => None,
            };
            if !target.is_some_and(|tid| self.shared.attention_tid(tid)) {
                self.shared.attention_all(Some(&self.peer));
            }
        }
        match outcome {
            SyscallOutcome::Value(value) => {
                self.state.set_xr(0, value);
                // Delivering a signal can map the sigreturn trampoline page: a VMA change.
                let quiet = sys.checkpoint_is_quiet();
                let space = SpaceGuard::take(self.shared, !quiet, mem, 0);
                let step = if quiet {
                    Syscalls::quiet_checkpoint(|| {
                        threading.checkpoint(mem, sys, &mut self.state, bridge)
                    })
                } else {
                    threading.checkpoint(mem, sys, &mut self.state, bridge)
                };
                drop(space);
                drop(guard);
                let flow: Flow = step?.into();
                if exec_done
                    && matches!(flow, Flow::Continue)
                    && self.shared.leader.load(Ordering::SeqCst) != gettid()
                {
                    return Ok(self.hand_over());
                }
                Ok(flow)
            }
            SyscallOutcome::Errno(errno) => {
                self.state.set_xr(0, (-(errno as i64)) as u64);
                // Delivering a signal can map the sigreturn trampoline page: a VMA change.
                let quiet = sys.checkpoint_is_quiet();
                let space = SpaceGuard::take(self.shared, !quiet, mem, 0);
                let step = if quiet {
                    Syscalls::quiet_checkpoint(|| {
                        threading.checkpoint(mem, sys, &mut self.state, bridge)
                    })
                } else {
                    threading.checkpoint(mem, sys, &mut self.state, bridge)
                };
                drop(space);
                drop(guard);
                Ok(step?.into())
            }
            SyscallOutcome::Blocked => self.wait_blocked(guard),
            SyscallOutcome::Retry => {
                // The host call would have blocked: rewind to the `svc` and wait for the
                // descriptor the syscall layer recorded.
                self.state.pc = self.state.pc.wrapping_sub(4);
                sys.process.threads.block_current_retry();
                self.wait_blocked(guard)
            }
            SyscallOutcome::ThreadExit(code) => {
                let clear_child_tid = sys.process.clear_child_tid;
                let last = {
                    let _space = lockstat::write(Lock::SpaceWrite, &self.shared.space);
                    sys.exit_thread(mem, code)
                };
                // The record stays in the table; its tid may be reused by a later thread.
                sys.process.threads.thread_mut(self.index).tid = 0;
                if clear_child_tid != 0 {
                    futex_wake_all(clear_child_tid);
                }
                self.shared.kick_waiters(&self.peer);
                drop(guard);
                if last {
                    Ok(Flow::Exit(code & 0xff))
                } else {
                    Ok(Flow::ThreadGone)
                }
            }
            SyscallOutcome::ProcessExit(code) => {
                drop(guard);
                Ok(Flow::Exit(code & 0xff))
            }
        }
    }

    /// After a fork (in the child) or an exec: this is the process's only guest thread.
    ///
    /// The world is stopped by this thread and the process lock is held. In a fork child the
    /// other host threads do not exist; after an exec they are parked or blocked, and are
    /// told to leave without touching anything.
    fn become_only_thread(&mut self, forked_child: bool) {
        // SAFETY: the process lock is held.
        let sys = unsafe { self.shared.sys() };
        {
            let mut peers = lockstat::mutex(Lock::Peers, &self.shared.peers);
            for peer in peers.iter() {
                if !Arc::ptr_eq(peer, &self.peer) {
                    peer.dead.store(true, Ordering::SeqCst);
                    // The kick needs the state's interrupt byte (in a fork child, the copy
                    // of a thread that does not exist here: the signal finds nobody).
                    peer.kick();
                    peer.cpu.store(std::ptr::null_mut(), Ordering::SeqCst);
                }
            }
            peers.clear();
            peers.push(self.peer.clone());
        }
        // Whoever was emitting a block is gone, or dead and about to notice.
        self.shared
            .emitting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.shared.world.reset_to(&self.peer.member);
        #[cfg(rox_tsan)]
        if forked_child {
            tsan_ticker(self.shared);
        }
        let tid = gettid();
        let was_leader =
            self.shared.leader.load(Ordering::SeqCst) == self.peer.tid.load(Ordering::SeqCst);
        self.peer.tid.store(tid, Ordering::SeqCst);
        self.shared.world.set_tid(&self.peer.member, tid);
        if forked_child {
            // The forking thread is the new host process's only thread, and so its leader.
            self.shared.leader.store(tid, Ordering::SeqCst);
            if !was_leader {
                // No host thread of this process can return to the caller of [run] any more.
                self.shared.detached.store(true, Ordering::SeqCst);
            }
            // A state left for the parent's leader is the parent's.
            *self
                .shared
                .handoff
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        } else {
            // The old image's robust list is gone with its address space; the kernel must not
            // walk that address when this host thread ends. An exec from a thread other than
            // the leader goes on to hand the new image to the leader's host thread
            // ([Ctx::hand_over]), which is still there (dead as a guest thread, or waiting
            // after its guest thread ended).
            // SAFETY: a null head is an empty list.
            unsafe { raw_syscall(SYS_SET_ROBUST_LIST, [0, 24, 0, 0, 0, 0]) };
        }
        self.index = sys.process.threads.current_index();
        sys.process.host_futex = true;
        if forked_child {
            // The parent may have been ending (a sibling called exit_group while this thread
            // forked): that is not this process's exit.
            lockstat::reset();
            self.shared.exiting.store(false, Ordering::SeqCst);
            *self.shared.exit.lock().unwrap_or_else(|e| e.into_inner()) = None;
            self.peer.attention.store(false, Ordering::SeqCst);
            // The host timer is the parent's; this process creates its own on first use.
            self.shared.timer_armed.store(0, Ordering::Relaxed);
            self.shared.cpu_timer_armed.store(0, Ordering::Relaxed);
            // The kernel does not copy the robust-list registration to a fork child.
            // SAFETY: the kernel validates the head when it walks it.
            unsafe {
                raw_syscall(
                    SYS_SET_ROBUST_LIST,
                    [sys.process.robust_list, 24, 0, 0, 0, 0],
                )
            };
        }
    }

    /// After an `execve` on a thread that is not the leader: the new image continues on the
    /// leader's host thread, so that its `gettid()` is the process id for the host kernel too
    /// (PI and robust futexes carry host tids), and this host thread ends.
    ///
    /// No lock is held. Between this thread's withdrawal and the leader's adoption the
    /// process has no guest thread at all; signals from outside stay recorded meanwhile.
    fn hand_over(&mut self) -> Flow {
        self.retire();
        // `finish` must not withdraw this thread a second time.
        self.peer.dead.store(true, Ordering::SeqCst);
        shuffle::point();
        let state = Box::new(*self.state);
        *self
            .shared
            .handoff
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(state);
        self.shared.handoff_ready.notify_all();
        Flow::ThreadGone
    }

    /// The leader's host thread takes over the image a sibling executed: a new guest thread
    /// (the process's only one) on this host thread.
    fn adopt(shared: &'static Shared, cpu: Box<CpuState>) -> Ctx {
        // SAFETY: a null head is an empty list (the old image's is gone).
        unsafe { raw_syscall(SYS_SET_ROBUST_LIST, [0, 24, 0, 0, 0, 0]) };
        let member = shared.world.join(std::ptr::null_mut());
        let peer = Peer::new(gettid(), member);
        lockstat::mutex(Lock::Peers, &shared.peers).push(peer.clone());
        let index = {
            let _guard = lockstat::mutex(Lock::Process, &shared.process);
            // SAFETY: the process lock is held.
            unsafe { shared.sys() }.process.threads.current_index()
        };
        let mut ctx = Ctx::new(shared, peer, index, cpu);
        ctx.enter();
        ctx
    }

    /// The leader's host thread has no guest thread (it ended, or a sibling's exec ended
    /// it): wait until the process ends or a sibling hands over the image it executed.
    /// Meanwhile signals from other processes are routed to the threads that are left.
    fn wait_as_leader(shared: &'static Shared) -> Finish {
        loop {
            let mut slot = shared.handoff.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = slot.take() {
                return Finish::Adopt(state);
            }
            if shared.exiting.load(Ordering::SeqCst) {
                break;
            }
            slot = shared
                .handoff_ready
                .wait_timeout(slot, std::time::Duration::from_nanos(WAIT_SLICE_NS as u64))
                .unwrap_or_else(|e| e.into_inner())
                .0;
            drop(slot);
            if hostproc::forwarded_pending() || hostproc::timer_due() {
                shared.attention_all(None);
            }
            if hostproc::child_due() {
                // The signal landed on this host thread, which has no dispatcher to kick.
                let _guard = lockstat::mutex(Lock::Process, &shared.process);
                // SAFETY: the process lock is held.
                shared.service_children(unsafe { shared.sys() });
            }
        }
        if shared.detached.load(Ordering::SeqCst) {
            // The thread that ends a detached process exits it; stay out of its way.
            loop {
                std::thread::park();
            }
        }
        // Park the others before the caller flushes stats.
        std::mem::forget(shared.world.stop(None));
        match shared.exit.lock().unwrap_or_else(|e| e.into_inner()).take() {
            Some(result) => Finish::Exit(result),
            None => Finish::Exit(Ok(0)),
        }
    }

    /// Start the host thread of a guest thread that a `clone` is about to create, and learn
    /// its tid. Called **before** the process lock is taken: creating a host thread and
    /// waiting for it to report in takes a hundred microseconds or more, and under the lock
    /// that made every other thread's syscall (a fork and its `wait4` among them) queue
    /// behind each `pthread_create` of a sibling. The thread waits for its guest thread,
    /// and ends when the sender is dropped without one (the `clone` failed, or an exec ended
    /// the caller first). `None` when the host refused the thread.
    fn start_host_thread(&self) -> Option<(u32, HostThreadStart)> {
        let (tid_tx, tid_rx) = mpsc::channel::<u32>();
        let (go_tx, go_rx) = mpsc::channel::<Option<(Arc<Peer>, usize, Box<CpuState>)>>();
        let shared = self.shared;
        // Not a `std::thread`: a fork must not find std's thread table locked by a host
        // thread that is starting or ending (see [hostproc::spawn_thread]).
        let spawned = hostproc::spawn_thread(
            HOST_STACK,
            "rox-guest",
            Box::new(move || {
                let _ = tid_tx.send(gettid());
                if let Ok(Some((peer, index, cpu))) = go_rx.recv() {
                    thread_main(shared, peer, index, cpu);
                }
            }),
        );
        if spawned.is_err() {
            return None;
        }
        let tid = tid_rx.recv().ok()?;
        Some((tid, go_tx))
    }

    /// `clone`/`clone3` that creates a thread: spawn its host thread, give the guest thread
    /// that host tid, and let it run once the syscall layer created its record.
    fn clone_thread(
        &mut self,
        number: u64,
        args: [u64; 6],
        host: Option<(u32, HostThreadStart)>,
    ) -> SyscallOutcome {
        self.shared.ensure_polls();
        self.sync_epoch();
        // SAFETY: the process lock is held (by the caller).
        let (mem, sys) = unsafe { (self.shared.mem(), self.shared.sys()) };
        let Some((tid, go_tx)) = host else {
            return SyscallOutcome::Errno(EAGAIN as i32);
        };
        sys.process.threads.force_next_tid(Some(tid));
        sys.process.cooperative_io = true;
        let outcome = {
            let _space = lockstat::write(Lock::SpaceWrite, &self.shared.space);
            sys.dispatch_with_cpu_mut(mem, number, args, &mut self.state)
        };
        sys.process.threads.force_next_tid(None);
        let created = match outcome {
            SyscallOutcome::Value(value) if value == u64::from(tid) => {
                sys.process.threads.find(tid)
            }
            _ => None,
        };
        match created {
            Some(index) => {
                let cpu = Box::new(sys.process.threads.thread(index).cpu);
                // The member starts blocked, so a stop does not wait for a thread that has
                // not run yet; the child registers its state and leaves that state itself.
                let member = self.shared.world.join(std::ptr::null_mut());
                let peer = Peer::new(tid, member);
                lockstat::mutex(Lock::Peers, &self.shared.peers).push(peer.clone());
                let _ = go_tx.send(Some((peer, index, cpu)));
                shuffle::point();
            }
            None => {
                let _ = go_tx.send(None);
            }
        }
        outcome
    }

    /// Wait, outside the process lock, until this thread's record is runnable again.
    ///
    /// The syscall layer recorded what the thread waits for (parked descriptors, a deadline,
    /// a child). Each pass services the whole process the way the cooperative scheduler's
    /// idle loop does (deadlines, ready descriptors, child exits, signals), then sleeps in
    /// `ppoll` on this thread's own descriptors and its kick eventfd.
    fn wait_blocked(&mut self, mut guard: MutexGuard<'static, ()>) -> Result<Flow, String> {
        {
            // SAFETY: the process lock is held.
            let sys = unsafe { self.shared.sys() };
            sys.process.threads.set_current_cpu(*self.state);
        }
        loop {
            if self.peer.dead.load(Ordering::SeqCst) {
                // A sibling's exec replaced the process, and with it this thread's record.
                drop(guard);
                return Ok(Flow::Continue);
            }
            // SAFETY: the process lock is held.
            let (mem, sys, threading, bridge) = unsafe {
                (
                    self.shared.mem(),
                    self.shared.sys(),
                    self.shared.threading(),
                    self.shared.bridge(),
                )
            };
            // This pass looks at everything a kick can announce. A kick from here on leaves
            // the interrupt byte set (and, once `waiting` is stored below, sends the
            // signal), so the `ppoll` at the end of the pass does not sleep through it.
            clear_interrupt(&mut self.state);
            self.peer.attention.store(false, Ordering::SeqCst);
            let mut changed = false;
            if sys.host_signal_pending() {
                sys.drain_host_signals();
                self.shared.attention_all(Some(&self.peer));
                changed = true;
            }
            if hostproc::timer_due() {
                self.shared.service_timers(sys);
            }
            hostproc::take_child_due();
            changed |= bridge.service_nonblocking(sys);
            sys.process.save_live_thread();
            changed |= sys.process.threads.service_waiters(clock::monotonic_ns());
            changed |= threading.poll_io(sys, 0) > 0;
            if sys.process.threads.has_unparked_retry() {
                changed |= sys.process.threads.wake_retries(false) > 0;
            }
            if changed {
                self.shared.kick_waiters(&self.peer);
            }
            if sys.process.threads.thread(self.index).is_runnable() {
                *self.state = sys.process.threads.thread(self.index).cpu;
                // A resumed call or a delivered signal may change the VMA table.
                let space = lockstat::write(Lock::SpaceWrite, &self.shared.space);
                threading.apply_resume(mem, sys, &mut self.state);
                let step = threading.checkpoint(mem, sys, &mut self.state, bridge);
                drop(space);
                drop(guard);
                return Ok(step?.into());
            }
            if self.shared.exiting.load(Ordering::SeqCst) || self.peer.dead.load(Ordering::SeqCst) {
                drop(guard);
                return Ok(Flow::Continue);
            }
            // What to sleep on.
            let record = sys.process.threads.thread(self.index);
            let now = clock::monotonic_ns();
            let mut polls: Vec<PollFd> = Vec::with_capacity(4);
            let (deadline, slice) = match record.status {
                ThreadStatus::Retry => {
                    let mut parked = false;
                    for wait in record.io_wait.iter().chain(record.io_wait_more.iter()) {
                        if sys.fds.get(wait.guest_fd) == Some(wait.host_fd) {
                            parked = true;
                            polls.push(PollFd {
                                fd: wait.host_fd,
                                events: wait.poll_events(),
                                revents: 0,
                            });
                        }
                    }
                    let deadline = record
                        .io_wait
                        .as_ref()
                        .and_then(|wait| wait.deadline)
                        .or(record.io_deadline);
                    (
                        deadline,
                        if parked {
                            WAIT_SLICE_NS
                        } else {
                            RETRY_SLICE_NS
                        },
                    )
                }
                ThreadStatus::Sleep(wait) => (Some(wait.deadline), WAIT_SLICE_NS * 5),
                ThreadStatus::Futex(wait) => (wait.deadline, WAIT_SLICE_NS),
                ThreadStatus::WaitChild(wait) => {
                    if wait.kind == WaitKind::Vfork
                        && let Some(fd) = bridge.vfork_fd()
                    {
                        polls.push(PollFd {
                            fd,
                            events: POLLIN,
                            revents: 0,
                        });
                    }
                    (None, CHILD_SLICE_NS)
                }
                _ => (None, WAIT_SLICE_NS),
            };
            let timeout_ns =
                deadline.map_or(slice, |deadline| deadline.saturating_sub(now).min(slice));
            // Still under the lock: a sibling that changes a record after this pass finds
            // this thread waiting and kicks it.
            self.peer.waiting.store(1, Ordering::SeqCst);
            drop(guard);
            let timeout = Timespec {
                tv_sec: (timeout_ns / 1_000_000_000) as i64,
                tv_nsec: (timeout_ns % 1_000_000_000) as i64,
            };
            // SAFETY: the descriptor array and the timeout are live locals.
            let _ = unsafe {
                self.blocking(
                    SYS_PPOLL,
                    [
                        polls.as_mut_ptr() as u64,
                        polls.len() as u64,
                        &raw const timeout as u64,
                        0,
                        8,
                        0,
                    ],
                )
            };
            guard = self.lock_process();
        }
    }

    /// One host call this thread may block in, as a blocked member of the world and through
    /// the safe-syscall stub: a kick posted since the thread last cleared its interrupt byte
    /// makes it return `-EINTR`, before or during the call. The caller stored
    /// `Peer::waiting` before it last looked at the conditions a kick announces.
    ///
    /// # Safety
    ///
    /// As [hostproc::safe_syscall] for the call's arguments.
    unsafe fn blocking(&mut self, number: i64, args: [u64; 6]) -> i64 {
        self.shared.world.enter_call(&self.peer.member);
        // The window the stub closes: a kick from here on is seen by its flag test.
        shuffle::point();
        let flag = &raw const self.state.interrupt;
        // SAFETY: the flag is this thread's own interrupt byte; the rest is the caller's.
        let ret = unsafe { hostproc::safe_syscall(flag.cast::<u8>(), number, args) };
        hostproc::tsan_flush_signals();
        self.peer.waiting.store(0, Ordering::SeqCst);
        self.shared.world.leave_blocked(&self.peer.member);
        ret
    }

    /// Open a window in which this thread may block in a futex call: mark it waiting, forget
    /// earlier kicks, and look at everything a kick announces. `Some(true)` means the wait
    /// ends with `EINTR`, `Some(false)` that the thread has to run its dispatcher first (a
    /// signal to deliver and then the call again, an exit, an exec), `None` that it may
    /// block. `timed` says the wait has a timeout: the kernel does not restart such a wait
    /// after a handler ran, whatever `SA_RESTART` says.
    ///
    /// On `Some` the window is closed again.
    fn futex_window(&mut self, timed: bool) -> Option<bool> {
        self.peer.waiting.store(2, Ordering::SeqCst);
        shuffle::point();
        clear_interrupt(&mut self.state);
        let end = self.futex_interrupted(timed);
        shuffle::point();
        if end.is_some() {
            self.peer.waiting.store(0, Ordering::SeqCst);
        }
        end
    }

    fn futex_interrupted(&mut self, timed: bool) -> Option<bool> {
        if self.shared.exiting.load(Ordering::SeqCst) || self.peer.dead.load(Ordering::SeqCst) {
            return Some(false);
        }
        if !self.peer.attention.load(Ordering::SeqCst)
            && !hostproc::forwarded_pending()
            && !hostproc::timer_due()
            && !hostproc::child_due()
        {
            return None;
        }
        let guard = self.lock_process();
        if self.peer.dead.load(Ordering::SeqCst) {
            return Some(false);
        }
        // SAFETY: the process lock is held.
        let sys = unsafe { self.shared.sys() };
        if sys.host_signal_pending() {
            sys.drain_host_signals();
            self.shared.attention_all(Some(&self.peer));
        }
        if hostproc::timer_due() {
            self.shared.service_timers(sys);
        }
        self.shared.service_children(sys);
        sys.process.save_live_thread();
        let interrupt = wait_signal(sys, self.index, timed);
        drop(guard);
        if interrupt.is_none() {
            // Nothing this thread has to deliver: the kick was for a sibling's benefit.
            self.peer.attention.store(false, Ordering::SeqCst);
        } else {
            // The wait ends for a signal this thread takes: deliver it before the guest
            // runs on (the signal may have been noticed here, with nobody to flag us).
            self.peer.attention.store(true, Ordering::SeqCst);
        }
        interrupt
    }

    /// A host futex call that can block, made until it ends on its own or a signal for this
    /// thread ends it. `timed` as for [Ctx::futex_window]; the timeout the call carries is
    /// absolute, so going back to sleep after a kick keeps the guest's deadline.
    fn futex_blocking(&mut self, number: i64, args: [u64; 6], timed: bool) -> FutexEnd {
        loop {
            match self.futex_window(timed) {
                Some(true) => return FutexEnd::Value(-i64::from(EINTR)),
                Some(false) => return FutexEnd::Restart,
                None => {}
            }
            // SAFETY: the kernel validates the guest's pointers; a host timeout is a local
            // of the caller that outlives this call.
            let ret = unsafe { self.blocking(number, args) };
            if ret != -i64::from(EINTR) {
                return FutexEnd::Value(ret);
            }
        }
    }

    /// Read a guest `timespec` as nanoseconds.
    fn read_timespec(&self, addr: u64) -> Result<u64, i64> {
        let mem = self.mem();
        let sec = mem.read_u64(addr).map_err(|_| -EFAULT)? as i64;
        let nsec = mem.read_u64(addr + 8).map_err(|_| -EFAULT)? as i64;
        if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
            return Err(-EINVAL);
        }
        Ok((sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(nsec as u64))
    }

    /// `futex(2)` as a host futex on the same word.
    fn futex(&mut self, args: [u64; 6]) -> FutexEnd {
        let op = args[1] as u32;
        let flags = op & (FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME);
        match op & FUTEX_CMD_MASK {
            FUTEX_WAIT => {
                // A relative timeout becomes an absolute monotonic deadline, which the wait
                // keeps when a kick without a signal for this thread interrupts it.
                let deadline = if args[3] == 0 {
                    None
                } else {
                    match self.read_timespec(args[3]) {
                        Ok(ns) => Some(host_clock_ns(false).saturating_add(ns)),
                        Err(errno) => return FutexEnd::Value(errno),
                    }
                };
                self.futex_wait(
                    args[0],
                    flags & FUTEX_PRIVATE_FLAG,
                    args[2],
                    deadline,
                    FUTEX_BITSET_MATCH_ANY,
                )
            }
            FUTEX_WAIT_BITSET => {
                let deadline = if args[3] == 0 {
                    None
                } else {
                    match self.read_timespec(args[3]) {
                        Ok(ns) => Some(ns),
                        Err(errno) => return FutexEnd::Value(errno),
                    }
                };
                if args[5] as u32 == 0 {
                    return FutexEnd::Value(-EINVAL);
                }
                self.futex_wait(args[0], flags, args[2], deadline, args[5] as u32)
            }
            FUTEX_LOCK_PI | FUTEX_LOCK_PI2 => self.futex_lock_pi(args),
            FUTEX_WAIT_REQUEUE_PI => {
                // Not interruptible: a restart would have to undo a requeue. A signal or an
                // exit reaches this thread only when the wait ends on its own.
                self.shared.world.enter_blocked(&self.peer.member);
                // SAFETY: the kernel validates the guest's pointers.
                let ret = unsafe { raw_syscall(SYS_FUTEX, args) };
                self.shared.world.leave_blocked(&self.peer.member);
                FutexEnd::Value(ret)
            }
            FUTEX_WAKE | FUTEX_REQUEUE | FUTEX_CMP_REQUEUE | FUTEX_WAKE_OP | FUTEX_UNLOCK_PI
            | FUTEX_TRYLOCK_PI | FUTEX_WAKE_BITSET | FUTEX_CMP_REQUEUE_PI => {
                // SAFETY: the kernel validates the guest's pointers; these calls do not block.
                FutexEnd::Value(unsafe { raw_syscall(SYS_FUTEX, args) })
            }
            _ => FutexEnd::Value(-ENOSYS),
        }
    }

    /// A host `FUTEX_WAIT_BITSET` on `uaddr`. `deadline` is absolute, on the realtime clock
    /// when `flags` says so, otherwise monotonic.
    fn futex_wait(
        &mut self,
        uaddr: u64,
        flags: u32,
        value: u64,
        deadline: Option<u64>,
        bitset: u32,
    ) -> FutexEnd {
        let timeout = deadline.map(|deadline| Timespec {
            tv_sec: (deadline / 1_000_000_000) as i64,
            tv_nsec: (deadline % 1_000_000_000) as i64,
        });
        let timeout_ptr = timeout
            .as_ref()
            .map_or(0, |timeout| std::ptr::from_ref(timeout) as u64);
        self.futex_blocking(
            SYS_FUTEX,
            [
                uaddr,
                u64::from(FUTEX_WAIT_BITSET | flags),
                value,
                timeout_ptr,
                0,
                u64::from(bitset),
            ],
            deadline.is_some(),
        )
    }

    /// `FUTEX_LOCK_PI`: the host call; its timeout is absolute already. The kernel restarts
    /// an interrupted lock, so a signal never ends it with `EINTR`.
    fn futex_lock_pi(&mut self, args: [u64; 6]) -> FutexEnd {
        let timeout = if args[3] == 0 {
            None
        } else {
            match self.read_timespec(args[3]) {
                Ok(ns) => Some(Timespec {
                    tv_sec: (ns / 1_000_000_000) as i64,
                    tv_nsec: (ns % 1_000_000_000) as i64,
                }),
                Err(errno) => return FutexEnd::Value(errno),
            }
        };
        let timeout_ptr = timeout
            .as_ref()
            .map_or(0, |timeout| std::ptr::from_ref(timeout) as u64);
        match self.futex_blocking(
            SYS_FUTEX,
            [args[0], args[1], args[2], timeout_ptr, 0, 0],
            false,
        ) {
            FutexEnd::Value(value) if value == -i64::from(EINTR) => FutexEnd::Restart,
            end => end,
        }
    }

    /// `futex_waitv(2)`: the host call (the layouts match, and its timeout is absolute).
    fn futex_waitv(&mut self, args: [u64; 6]) -> FutexEnd {
        let timeout = if args[3] == 0 {
            None
        } else {
            match self.read_timespec(args[3]) {
                Ok(ns) => Some(Timespec {
                    tv_sec: (ns / 1_000_000_000) as i64,
                    tv_nsec: (ns % 1_000_000_000) as i64,
                }),
                Err(errno) => return FutexEnd::Value(errno),
            }
        };
        let timeout_ptr = timeout
            .as_ref()
            .map_or(0, |timeout| std::ptr::from_ref(timeout) as u64);
        self.futex_blocking(
            SYS_FUTEX_WAITV,
            [args[0], args[1], args[2], timeout_ptr, args[4], 0],
            timeout.is_some(),
        )
    }

    /// This thread's dispatcher returned: end the thread or the process.
    ///
    /// Returns the process's result when this host thread is the one that reports it to the
    /// caller of [run]; otherwise it does not return to the guest (the host thread ends, or
    /// waits for the process to end).
    fn finish(&mut self, flow: Result<Flow, String>) -> Finish {
        let shared = self.shared;
        shuffle::point();
        let is_leader = shared.leader.load(Ordering::SeqCst) == gettid();
        let detached = shared.detached.load(Ordering::SeqCst);
        let result = match flow {
            Ok(Flow::ThreadGone) | Ok(Flow::Continue) => None,
            Ok(Flow::Exit(code)) => Some(Ok(code)),
            Err(error) => Some(Err(error)),
        };
        if let Some(result) = result {
            let mut exit = shared.exit.lock().unwrap_or_else(|e| e.into_inner());
            if exit.is_none() && !shared.exiting.load(Ordering::SeqCst) {
                *exit = Some(result);
            }
            drop(exit);
            shared.exiting.store(true, Ordering::SeqCst);
            shuffle::point();
        } else if self.peer.dead.load(Ordering::SeqCst) {
            // An exec replaced the process: this thread no longer exists for the guest.
            RUNNER.with(|slot| slot.set(std::ptr::null()));
            CPU.with(|slot| slot.set(std::ptr::null_mut()));
            // Its robust list named the old address space.
            // SAFETY: a null head is an empty list.
            unsafe { raw_syscall(SYS_SET_ROBUST_LIST, [0, 24, 0, 0, 0, 0]) };
            if is_leader {
                // A sibling executed the new image; it continues on this host thread.
                return Ctx::wait_as_leader(shared);
            }
            return Finish::Gone;
        }
        if !shared.exiting.load(Ordering::SeqCst) {
            // Only this guest thread ended.
            self.retire();
            if !is_leader {
                return Finish::Gone;
            }
            // The leader's host thread has to stay: it reports the process's status, and an
            // exec by a sibling continues on it.
            return Ctx::wait_as_leader(shared);
        }
        // The process is ending.
        if is_leader && !detached {
            // Park the others before the caller flushes stats: they stay parked for good.
            std::mem::forget(shared.world.stop(Some(&self.peer.member)));
            let (executed, t0_steps, cold) = (self.executed, self.t0_steps, self.cold_steps);
            shared.with_translator(false, |_, stats| {
                stats.executed_blocks += executed;
                stats.t0_steps += t0_steps;
                stats.cold_steps += cold;
            });
            return Finish::Exit(
                shared
                    .exit
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .unwrap_or(Ok(0)),
            );
        }
        if detached {
            // A fork child on a spawned host thread: nobody can return to `main`, so the
            // process ends here, the way the solo dispatcher's caller would end it.
            std::mem::forget(shared.world.stop(Some(&self.peer.member)));
            let result = shared.exit.lock().unwrap_or_else(|e| e.into_inner()).take();
            let failed = matches!(result, Some(Err(_)));
            let code = match result {
                Some(Ok(code)) => code,
                Some(Err(error)) => {
                    eprintln!("rox: {error}");
                    1
                }
                None => 0,
            };
            if !failed {
                // SAFETY: the world is stopped for good; nothing else uses guest memory.
                shared.with_translator(false, |jit, _| jit.xcache_save(unsafe { &*shared.mem }));
            }
            // SAFETY: the world is stopped for good; nothing else uses the bridge.
            unsafe { (*shared.bridge).hangup_session() };
            lockstat::report();
            std::process::exit(code & 0xff);
        }
        // The leader reports the status: wake it, then stay out of everything.
        shared.handoff_ready.notify_all();
        {
            let peers = lockstat::mutex(Lock::Peers, &shared.peers);
            for peer in peers.iter() {
                peer.kick();
            }
        }
        shared.world.enter_blocked(&self.peer.member);
        loop {
            std::thread::park();
        }
    }
}

/// What a deliverable signal does to thread `index`'s blocking wait, as
/// [io_signal_interrupt]: `Some(true)` ends it with `EINTR`, `Some(false)` makes the thread
/// run (to deliver the signal and then make the call again, or to die), `None` leaves it
/// waiting. A wait with a timeout is not restarted after a handler.
fn wait_signal(syscalls: &Syscalls, index: usize, timed: bool) -> Option<bool> {
    use rox_linux_user::signal;
    let interrupt = io_signal_interrupt(syscalls, index)?;
    if interrupt || !timed {
        return Some(interrupt);
    }
    let signals = &syscalls.process.threads.thread(index).context.signals;
    let caught = (1..=signal::NSIG as i32)
        .find(|&signo| signals.pending(signo).is_some() && !signals.blocked(signo))
        .is_some_and(|signo| {
            let handler = syscalls.process.signals.action(signo).handler;
            handler != signal::SIG_DFL && handler != signal::SIG_IGN
        });
    Some(caught)
}

/// Clear the interrupt request of a thread's own state (a sibling may store it concurrently).
fn clear_interrupt(state: &mut CpuState) {
    // SAFETY: the byte is only ever accessed atomically while a sibling may kick.
    let interrupt = unsafe { &*(&raw mut state.interrupt as *const AtomicU8) };
    interrupt.store(0, Ordering::SeqCst);
}

/// The host clock a futex timeout is measured on, in nanoseconds.
fn host_clock_ns(realtime: bool) -> u64 {
    const CLOCK_REALTIME: u64 = 0;
    const CLOCK_MONOTONIC: u64 = 1;
    const SYS_CLOCK_GETTIME: i64 = 228;
    let mut now = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let clock = if realtime {
        CLOCK_REALTIME
    } else {
        CLOCK_MONOTONIC
    };
    // SAFETY: clock_gettime writes one timespec into a live local.
    unsafe { raw_syscall(SYS_CLOCK_GETTIME, [clock, &raw mut now as u64, 0, 0, 0, 0]) };
    (now.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(now.tv_nsec as u64)
}

/// Wake every host waiter on a guest futex word, whichever key flavour it waits with.
fn futex_wake_all(uaddr: u64) {
    for flags in [0, FUTEX_PRIVATE_FLAG] {
        // SAFETY: FUTEX_WAKE only resolves the address to a key.
        unsafe {
            raw_syscall(
                SYS_FUTEX,
                [
                    uaddr,
                    u64::from(FUTEX_WAKE | flags),
                    i32::MAX as u64,
                    0,
                    0,
                    0,
                ],
            )
        };
    }
}

/// Run a guest thread on this host thread until the host thread has nothing left to run:
/// the guest thread, and after it every image a sibling executed and handed to this (the
/// leader's) host thread. Returns the last context and, on the thread that reports it, the
/// process's result.
fn drive(shared: &'static Shared, mut ctx: Ctx) -> (Ctx, Option<Result<i32, String>>) {
    loop {
        let flow = ctx.run();
        match ctx.finish(flow) {
            Finish::Exit(result) => return (ctx, Some(result)),
            Finish::Gone => return (ctx, None),
            Finish::Adopt(state) => {
                // A sibling's tables may still name the old context's state and runner until
                // it has seen that it is dead: leave them in place.
                std::mem::forget(std::mem::replace(&mut ctx, Ctx::adopt(shared, state)));
            }
        }
    }
}

/// ThreadSanitizer builds only: kick every thread every few milliseconds, so each returns to
/// its dispatcher (or from its blocking call) and runs the signal handlers TSAN is holding
/// back ([hostproc::tsan_flush_signals]). Every kick is a spurious one, which the runtime must
/// tolerate anyway. The process lock keeps a fork from copying the registry lock held.
#[cfg(rox_tsan)]
fn tsan_ticker(shared: &'static Shared) {
    let _ = std::thread::Builder::new()
        .name("rox-tsan-tick".into())
        .spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(3));
                let Ok(_process) = shared.process.try_lock() else {
                    continue;
                };
                let peers = shared.peers.lock().unwrap_or_else(|e| e.into_inner());
                for peer in peers.iter() {
                    peer.kick();
                }
            }
        });
}

/// A spawned guest thread's host thread.
fn thread_main(shared: &'static Shared, peer: Arc<Peer>, index: usize, cpu: Box<CpuState>) {
    shuffle::point();
    let mut ctx = Ctx::new(shared, peer, index, cpu);
    ctx.enter();
    shuffle::point();
    // A spawned thread never reports the status: `finish` either ends the process itself
    // (a detached fork child) or does not return a result.
    let (ctx, _) = drive(shared, ctx);
    ctx.recycle();
}

/// Switch this process to the parallel runtime and run it to its end.
///
/// Called by the solo dispatcher when the guest is about to create its first thread; `state`
/// is at the `svc`. Returns the process's exit status, like the solo dispatcher's loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    jit: &mut T1Jit,
    tracker: &mut ImageTracker,
    stats: &mut JitStats,
    persona: Persona,
) -> Result<i32, String> {
    lockstat::init();
    if std::env::var_os("ROX_SHARED_SPACE").is_some_and(|value| value == "0") {
        SHARED_SPACE.store(false, Ordering::Relaxed);
    }
    if std::env::var_os("ROX_PAR_COMPILE").is_some_and(|value| value == "0") {
        PAR_COMPILE.store(false, Ordering::Relaxed);
    }
    if std::env::var_os("ROX_PAR_COMPILE").is_some_and(|value| value == "always") {
        PAR_ALWAYS.store(true, Ordering::Relaxed);
    }
    if std::env::var_os("ROX_BUSY_INTERPRET").is_some_and(|value| value == "0") {
        BUSY_INTERPRET.store(false, Ordering::Relaxed);
    }
    threading.clear_parallel_pending();
    syscalls.process.host_futex = true;
    // SAFETY: the kernel validates the head when it walks it.
    unsafe {
        raw_syscall(
            SYS_SET_ROBUST_LIST,
            [syscalls.process.robust_list, 24, 0, 0, 0, 0],
        )
    };
    let tid = gettid();
    let index = syscalls.process.threads.current_index();
    let lookup = Lookup {
        map: HashMap::default(),
        params: jit.t1.run_params(),
        cache_base: jit.cache.rx_addr(),
        drops: std::collections::VecDeque::new(),
        drops_floor: 0,
    };
    let shared: &'static Shared = Box::leak(Box::new(Shared {
        world: World::new(),
        process: Mutex::new(()),
        translator: Mutex::new(()),
        space: RwLock::new(()),
        lookup: RwLock::new(lookup),
        epoch: AtomicU64::new(0),
        watched: AtomicBool::new(!jit.guard.is_empty()),
        cached: AtomicBool::new(jit.xcache.usable_in_run()),
        gated: AtomicBool::new(syscalls.process.seccomp.mode() != 0),
        polls: AtomicBool::new(false),
        window: AtomicBool::new(false),
        window_gen: AtomicU64::new(0),
        exiting: AtomicBool::new(false),
        exit: Mutex::new(None),
        detached: AtomicBool::new(false),
        leader: AtomicU32::new(tid),
        handoff: Mutex::new(None),
        handoff_ready: Condvar::new(),
        contention: AtomicU64::new(0),
        emitting: Mutex::new(Vec::new()),
        peers: Mutex::new(Vec::new()),
        timer_armed: AtomicU64::new(0),
        cpu_timer_armed: AtomicU64::new(0),
        mem,
        syscalls,
        threading,
        bridge,
        tracker,
        stats,
        jit,
        persona,
    }));
    SHARED.store(std::ptr::from_ref(shared).cast_mut(), Ordering::SeqCst);
    hostproc::set_fault_hook(Some(fault_hook));
    hostproc::set_forward_notify(Some(forward_notify));
    hostproc::install_kick();
    hostproc::install_child_kick();
    // The translator gets its polls now: the solo blocks, regions and profile counters are
    // dropped while this is still the only thread (the solo phase's blocks go to the
    // transparent code cache first).
    // SAFETY: this is the process's only thread.
    unsafe { (*shared.jit).xcache_save(&*shared.mem) };
    shared.ensure_polls();
    let member = shared.world.join(std::ptr::null_mut());
    let peer = Peer::new(tid, member);
    lockstat::mutex(Lock::Peers, &shared.peers).push(peer.clone());
    let mut ctx = Ctx::new(shared, peer, index, Box::new(*state));
    ctx.enter();
    #[cfg(rox_tsan)]
    tsan_ticker(shared);
    let (ctx, result) = drive(shared, ctx);
    *state = *ctx.state;
    // The context's state and runner may still be named by a parked sibling's tables; the
    // process is about to exit, so they are left in place.
    std::mem::forget(ctx);
    lockstat::report();
    match result {
        Some(result) => result,
        // Not reachable for the leader of an attached process; park like a spawned thread.
        None => loop {
            std::thread::park();
        },
    }
}
