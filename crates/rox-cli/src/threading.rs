//! Cooperative guest-thread scheduling for the T1 and T2 dispatchers.
//!
//! The T0 runner owns a full process table and schedules threads inside
//! [`rox_linux_user::runner`]. The T1 and T2 CLI dispatchers are deliberately smaller: one
//! identity-mapped address space, one descriptor table and no process table. This module adds
//! exactly the thread half of the T0 model to those dispatchers:
//!
//! * the initial thread is installed in [`ProcessState::threads`](rox_linux_user::ProcessState),
//!   which activates `clone`/`clone3` and the contained futex implementation;
//! * the dispatcher keeps the running thread's [`CpuState`] in its own variable and this module
//!   writes it back into the table at every scheduling point;
//! * a scheduling point is a syscall return, a thread exit, a futex/sleep block, or a quantum
//!   expiry at a T1 block / T2 region boundary. Nothing is preempted in the middle of an
//!   instruction: the JIT generates code that reads and writes the whole guest state through
//!   the [`CpuState`] pointer, so a boundary between two translated units is a safe point.
//! * when every thread is blocked and some waiter has a deadline, the scheduler waits for it in
//!   real time (or, with the opt-in `ROX_FAST_CLOCK`, jumps the guest clock to it like the T0
//!   scheduler's fast mode); without a deadline the run reports a deadlock instead of hanging.
//!
//! The code caches stay shared. A T1 block and a T2 region are pure functions of the guest
//! state they are handed, so two threads can execute the same translated code as long as only
//! one of them runs at a time (which is what a cooperative scheduler guarantees). T2 regions are
//! therefore serialized rather than duplicated per thread.
//!
//! # Limits
//!
//! * Scheduling is cooperative: a thread yields between translated units, never in the middle of
//!   an instruction. One T1 `run_block` call may chain several blocks, and a T2 region may run a
//!   whole basic block; the quantum therefore bounds how long a compute-bound thread can starve
//!   its siblings, not a single instruction.
//! * Blocking host I/O is cooperative when another guest thread lives in this host process.
//!   `ProcessState::cooperative_io` is enabled for the generic dispatcher, the syscall layer
//!   switches a descriptor to non-blocking for the attempt, and a `read`/`write`/`accept4` that
//!   would block records an [`rox_linux_user::thread::IoWait`] on the calling thread and returns
//!   `Retry`. The scheduler parks the thread and, once no thread can run, polls every parked
//!   descriptor with `ppoll`, waking the threads whose descriptor is ready (or whose wait a
//!   signal ends). A guest that did not ask for `O_NONBLOCK` never observes `EAGAIN`; a guest
//!   that did keeps the kernel's `EAGAIN`. A single-threaded process still performs the ordinary
//!   blocking host call, which is what a blocking stdin read or a pty needs.
//! * Parked descriptors are resolved through the guest fd table on every poll, so a close or
//!   `dup3` by another thread wakes the waiter instead of leaving it on a stale host number.
//!   Guest processes are separate host processes, so they progress on their own; a blocking call
//!   is only made cooperative when a *thread* of the same process could otherwise starve.
//!
//! # Timer preemption (M2c)
//!
//! A dispatcher return is not guaranteed: chained T1 blocks and a T2 region can loop for as
//! long as the guest does. While more than one thread is alive the T1/T2 dispatcher therefore
//! compiles the interrupt polls of the parallel runtime (backward edges, loop heads and the
//! indirect table base, see docs/design/PARALLEL-THREADS.md) and this module arms a one-shot
//! host timer ([`hostproc::arm_kick_timer`], host signal 64) for each slice. Its handler stores
//! the running state's interrupt byte ([`rox_t1::kick`]); the next poll leaves generated code
//! and [`Threading::tick`] switches threads. No helper thread exists, so `fork` still sees one
//! host thread. With a single live thread and no armed guest timer nothing is armed.
//!
//! Guest processes are real host processes, one per guest process (`src/process.rs`). A fork
//! child inherits the host's copy-on-write view of the address space and drops the inherited T1
//! code cache before running any code; `execve` empties the identity-mapped space in place and
//! loads the new image. `wait4`/`waitid` block the calling thread only when no other guest
//! thread can run, and a host `waitpid(WNOHANG|WUNTRACED|WCONTINUED)` harvests exits, stops and
//! continues. A guest process that dies from a signal terminates its host process with that
//! signal, so its parent observes `WIFSIGNALED`. A job-control stop request recorded by the
//! syscall layer is serviced at the next checkpoint by stopping the whole host process; the
//! parent's `wait4(WUNTRACED)` sees the stop, and `SIGCONT` returns here with the interrupted
//! syscall reporting `EINTR`. Signals sent to *another* guest process are delivered with the
//! host `kill`, so only the default action is faithful; a guest handler in the target is not
//! invoked.

use rox_linux_user::clock;
use rox_linux_user::signal::{self, SIG_DFL, SIG_IGN};
use rox_linux_user::syscall::{SignalAction, SyscallOutcome, write_timespec_ns};
use rox_linux_user::{
    EINTR, HostSpace, PollFd, Syscalls, Timespec, hostproc, poll_host, ppoll_host, runner,
};
use rox_state::CpuState;
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering};

use crate::process::ProcessBridge;

/// How long a scheduler pass waits for a parked descriptor before rechecking guest signals,
/// deadlines and host children. Parked descriptors are woken immediately by readiness; this
/// only bounds how long an external event (a signal delivered by another host process, or a
/// child exit) can stay unnoticed while every guest thread is waiting on I/O.
const IO_POLL_SLICE_NS: u128 = 10_000_000;

/// The longest real-time sleep toward a guest deadline before the scheduler re-checks host
/// signals and child exits.
const SLEEP_SLICE_NS: u128 = 50_000_000;

/// The state the preemption tick's signal handler kicks: the dispatcher's one `CpuState`, which
/// every guest thread of a cooperative process is loaded into in turn.
static TICK_CPU: AtomicPtr<CpuState> = AtomicPtr::new(std::ptr::null_mut());

/// Runs in the host signal handler when the slice timer expired (or a signal from another
/// process was recorded): ask generated code to return to the dispatcher. Async-signal-safe.
fn tick_notify() {
    let cpu = TICK_CPU.load(Ordering::Relaxed);
    if !cpu.is_null() {
        // SAFETY: the dispatcher's state outlives every run of generated code (it is unset
        // before the dispatcher returns); `kick` only stores two fields atomically.
        unsafe { rox_t1::kick(cpu) };
    }
}

/// The slice of the timer preemption: how long a thread may stay inside generated code while a
/// sibling is runnable. It equals [`SLICE`], the bound the dispatcher-return quantum already
/// enforces, so a compute-bound thread is switched as often as before; `ROX_COOP_SLICE_US`
/// overrides it (measurement).
fn timer_slice_ns() -> u128 {
    static VALUE: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("ROX_COOP_SLICE_US")
            .ok()
            .and_then(|value| value.parse::<u128>().ok())
            .filter(|&us| us > 0)
            .map_or(SLICE.as_nanos(), |us| us * 1000)
    })
}

/// Whether the cooperative scheduler preempts generated code with the host timer and the
/// interrupt polls (the default). `ROX_COOP_PREEMPT=count` keeps the retired-instruction
/// budget, which is also what a deterministic run (`ROX_FAST_CLOCK`) uses: its schedule must
/// not depend on host time.
pub(crate) fn timer_preempt_enabled() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        !clock::fast_forward()
            && std::env::var("ROX_COOP_PREEMPT").map_or(true, |value| value != "count")
    })
}

/// The dispatcher action after a scheduling point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Step {
    /// Keep executing the current thread (or the thread the scheduler just loaded).
    Continue,
    /// The whole thread group exited with this guest status.
    Exit(i32),
}

/// Per-run thread scheduler state.
///
/// The thread table itself lives in `Syscalls::process.threads`; this only tracks the quantum
/// and the counters reported by the verbose stats line.
pub(crate) struct Threading {
    /// Translated units (T1 blocks / T2 regions) executed since the last scheduling offer.
    quantum: u64,
    /// When the running thread got the CPU, for the time-sliced quantum ([`TIME_SLICED`]).
    slice_began: std::time::Instant,
    /// `YIELD`s retired since the last context switch.
    yields: u32,
    /// The dispatcher's generated code polls the interrupt byte, so slices are bounded by the
    /// host timer ([`Threading::set_timed`]).
    timed: bool,
    /// The slice timer is armed and has not been seen to expire.
    armed: bool,
    /// The `CLOCK_MONOTONIC` time the slice timer is armed for (meaningful while `armed`).
    armed_for: u128,
    /// The slice timer expired and the running thread has not been offered for a switch yet.
    expired: bool,
    /// Slice-timer expiries that preempted a thread (for the verbose stats).
    preemptions: u64,
    /// Threads created by `clone`/`clone3`, including the initial one.
    spawned: u64,
    /// Threads the table had created at the last checkpoint, used to count spawns.
    seen: u64,
    /// Context switches performed by [`Threading::schedule`].
    switches: u64,
    /// Whether every yielded thread was already retried without blocking, so the next pass may
    /// let one of them block the host. Mirrors the T0 runner's `retries_tried`.
    retries_tried: bool,
    /// When cross-process futex waiters were last woken spuriously; see
    /// [`Threading::idle_shared_futexes`].
    shared_backstop: u128,
    /// `--threads=parallel`: the first thread-creating `clone` hands the run to
    /// [crate::parallel] instead of creating a cooperative thread.
    parallel: bool,
    /// The dispatcher met that first `clone` and must enter [crate::parallel] before it runs
    /// anything else (the `svc` was rewound and is executed there).
    go_parallel: bool,
}

/// The longest a cross-process futex waiter stays parked without a spurious wake-up while the
/// scheduler is idle. A wake from another process normally arrives as a host futex wake or a
/// changed word; this backstop only bounds a wake that left the word unchanged and raced the
/// host wait (or a requeue the host kernel could not see).
const SHARED_FUTEX_BACKSTOP_NS: u128 = 50_000_000;

/// Backstop for [`Threading::tick`]: a thread that kept the CPU this long is preempted even when it
/// made fewer dispatcher returns than the quantum. A preemptible T1 chain returns only after a
/// fixed instruction budget, so a thread spinning on an exclusive-load retry loop (no
/// `yield`/`wfe` hint) would otherwise starve its sibling for a whole quantum of budgets. The
/// count quantum stays the primary trigger: HotSpot-style runtimes depend on its fine grain.
const SLICE: std::time::Duration = std::time::Duration::from_millis(1);

/// Consecutive `YIELD`s (no switch in between) before one is taken as a spin-wait and offers the
/// CPU. Runtimes like HotSpot yield briefly inside locks; switching on each is far too costly.
const YIELDS_BEFORE_SWITCH: u32 = 32;

/// Dispatcher safe points between two polls of an armed guest timer.
const TIMER_POLL_TICKS: u64 = 8;

impl Threading {
    /// Install the initial thread and return the scheduler.
    ///
    /// Installing an initial thread is what makes `clone` legal and what gives `futex` a waiter
    /// table; before this change the dispatchers never called it, so both reported `ENOSYS`/
    /// spurious success. Every dispatcher installs exactly once, before the first instruction.
    pub(crate) fn install(syscalls: &mut Syscalls, cpu: CpuState) -> Threading {
        // Guest processes are host processes here, so a kill(2) between them is a host
        // kill(2). Mirroring the guest dispositions onto the host makes a handler the target
        // installed run instead of the host default action; see hostproc's forwarding section.
        hostproc::reset_signal_forwarding();
        syscalls.process.host_signals = true;
        syscalls.process.install_main_thread(cpu);
        Threading {
            quantum: 0,
            slice_began: std::time::Instant::now(),
            yields: 0,
            timed: false,
            armed: false,
            armed_for: 0,
            expired: false,
            preemptions: 0,
            spawned: 1,
            seen: 1,
            switches: 0,
            retries_tried: false,
            shared_backstop: 0,
            parallel: false,
            go_parallel: false,
        }
    }

    /// Let this run switch to the parallel runtime (the default, unless a fallback applies) at
    /// its first thread-creating `clone`.
    pub(crate) fn set_parallel(&mut self, parallel: bool) {
        self.parallel = parallel;
    }

    /// Whether a thread-creating `clone` must switch to the parallel runtime first.
    pub(crate) fn wants_parallel(&self) -> bool {
        self.parallel
    }

    /// The dispatcher is about to create its first sibling thread in a parallel run: stop
    /// before the `svc` and switch runtimes.
    pub(crate) fn request_parallel(&mut self) {
        self.parallel = false;
        self.go_parallel = true;
    }

    /// Whether [Threading::request_parallel] is pending (the dispatcher checks every
    /// iteration; one field load).
    pub(crate) fn parallel_pending(&self) -> bool {
        self.go_parallel
    }

    /// The parallel runtime took over.
    pub(crate) fn clear_parallel_pending(&mut self) {
        self.go_parallel = false;
    }

    /// The dispatcher's generated code does (or no longer does) poll the interrupt byte: bound
    /// each slice with the host timer instead of relying on dispatcher returns.
    pub(crate) fn set_timed(&mut self, timed: bool) {
        if self.timed == timed {
            return;
        }
        self.timed = timed;
        self.expired = false;
        if timed {
            hostproc::install_tick();
            hostproc::set_forward_notify(Some(tick_notify));
        } else {
            TICK_CPU.store(std::ptr::null_mut(), Ordering::Relaxed);
            if self.armed {
                hostproc::arm_kick_timer(None);
            }
        }
        self.armed = false;
    }

    /// Slice-timer expiries that preempted a running thread.
    pub(crate) fn preemptions(&self) -> u64 {
        self.preemptions
    }

    /// Take the request the tick's handler posted: clear the interrupt byte and note an expiry.
    fn take_kick(&mut self, state: &mut CpuState) {
        clear_interrupt(state);
        if hostproc::take_timer_due() {
            self.armed = false;
            self.expired = true;
        }
    }

    /// Arm the slice timer for the thread that is about to run, when something needs generated
    /// code back: a runnable sibling (one slice from now) or a guest timer (its deadline).
    fn arm(&mut self, syscalls: &Syscalls, state: &mut CpuState) {
        let slice = self
            .multi(syscalls)
            .then(|| clock::monotonic_ns() + timer_slice_ns());
        let deadline = match (slice, syscalls.process.next_timer_deadline()) {
            (Some(slice), Some(timer)) => slice.min(timer),
            (Some(deadline), None) | (None, Some(deadline)) => deadline,
            (None, None) => return,
        };
        TICK_CPU.store(std::ptr::from_mut(state), Ordering::Relaxed);
        hostproc::arm_kick_timer(Some(u64::try_from(deadline).unwrap_or(u64::MAX)));
        self.armed = true;
        self.armed_for = deadline;
    }

    /// Whether the slice timer has to be armed (again) before generated code runs: it is not
    /// armed, or the guest armed a timer that is due before it.
    fn arm_due(&self, syscalls: &Syscalls) -> bool {
        self.timed
            && (!self.armed
                || syscalls
                    .process
                    .next_timer_deadline()
                    .is_some_and(|deadline| deadline < self.armed_for))
    }

    /// Threads created during the run, including the initial one.
    pub(crate) fn spawned(&self) -> u64 {
        self.spawned
    }

    /// Context switches performed during the run.
    pub(crate) fn switches(&self) -> u64 {
        self.switches
    }

    /// Whether another live thread shares the address space.
    ///
    /// The dispatchers use this to skip every scheduling check for the common single-threaded
    /// run, keeping the T1/T2 fast path as cheap as it was.
    pub(crate) fn multi(&self, syscalls: &Syscalls) -> bool {
        let table = &syscalls.process.threads;
        // `len` is O(1) and stays 1 for every single-threaded run, which is the common case;
        // only a guest that actually cloned pays for the live-thread scan.
        table.len() > 1 && table.live() > 1
    }

    /// Charge one translated unit and schedule when the quantum expires.
    ///
    /// The unit is a T1 block or a T2 region. Both are bounded by the translator (a basic block /
    /// at most 16 blocks), so the quantum bounds how long a compute-bound thread can starve its
    /// siblings without needing an instruction-level counter.
    pub(crate) fn tick(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        state: &mut CpuState,
        quantum: u64,
        bridge: &mut ProcessBridge,
    ) -> Result<Step, String> {
        // A signal forwarded from another guest process is queued by the host handler at any
        // instruction. This boundary is the safe point that turns it into guest delivery, so
        // a compute-bound guest sees it without waiting for its next syscall.
        if self.timed {
            self.take_kick(state);
        }
        if syscalls.host_signal_pending() {
            return self.checkpoint(mem, syscalls, state, bridge);
        }
        self.quantum += 1;
        // An armed timer has no host signal behind it: it is polled here, at the same safe
        // point, so a compute-bound guest still gets its SIGALRM (the T0 runner polls from its
        // scheduling tick the same way). The clock is only read while a timer is armed.
        if (self.quantum.is_multiple_of(TIMER_POLL_TICKS) || self.expired)
            && let Some(deadline) = syscalls.process.next_timer_deadline()
        {
            let now = clock::monotonic_ns();
            if now >= deadline {
                syscalls.process.expire_timers(now);
                return self.checkpoint(mem, syscalls, state, bridge);
            }
        }
        if !self.multi(syscalls) {
            // Only an armed guest timer can need the tick here.
            self.expired = false;
            if self.arm_due(syscalls) {
                self.arm(syscalls, state);
            }
            return Ok(Step::Continue);
        }
        if self.expired {
            self.preemptions += 1;
        } else if self.quantum < quantum && self.slice_began.elapsed() < SLICE {
            if self.arm_due(syscalls) {
                self.arm(syscalls, state);
            }
            return Ok(Step::Continue);
        }
        self.schedule(mem, syscalls, state, bridge)
    }

    /// The guest retired a `YIELD`: offer the CPU once it has yielded [`YIELDS_BEFORE_SWITCH`]
    /// times since the last switch (a spin-wait), otherwise keep running.
    pub(crate) fn yield_point(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        state: &mut CpuState,
        bridge: &mut ProcessBridge,
    ) -> Result<Step, String> {
        self.yields += 1;
        if self.yields < YIELDS_BEFORE_SWITCH || !self.multi(syscalls) {
            return Ok(Step::Continue);
        }
        self.schedule(mem, syscalls, state, bridge)
    }

    /// Handle the outcome of one syscall on the running thread.
    pub(crate) fn after_syscall(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        state: &mut CpuState,
        outcome: SyscallOutcome,
        bridge: &mut ProcessBridge,
    ) -> Result<Step, String> {
        match outcome {
            SyscallOutcome::Value(value) => {
                state.set_xr(0, value);
                self.retries_tried = false;
                self.checkpoint(mem, syscalls, state, bridge)
            }
            SyscallOutcome::Errno(errno) => {
                state.set_xr(0, (-(errno as i64)) as u64);
                self.retries_tried = false;
                self.checkpoint(mem, syscalls, state, bridge)
            }
            SyscallOutcome::Blocked => self.schedule(mem, syscalls, state, bridge),
            SyscallOutcome::ThreadExit(code) => {
                let last = syscalls.exit_thread(mem, code);
                if last {
                    Ok(Step::Exit(code & 0xff))
                } else {
                    self.schedule(mem, syscalls, state, bridge)
                }
            }
            SyscallOutcome::ProcessExit(code) => Ok(Step::Exit(code & 0xff)),
            SyscallOutcome::Retry => {
                // The host call would have blocked. Rewind to the `svc` so the thread can be
                // resumed by readiness, park it (keeping the descriptor registration the syscall
                // layer just recorded) and schedule someone else. When the thread is woken it
                // either re-executes the syscall or, if a signal ended the wait, resumes with
                // `EINTR` through [`Threading::apply_resume`].
                state.pc = state.pc.wrapping_sub(4);
                syscalls.process.threads.block_current_retry();
                self.schedule(mem, syscalls, state, bridge)
            }
        }
    }

    /// Deliver ready signals to the running thread.
    ///
    /// This mirrors the runner's checkpoint: [`Syscalls::signal_checkpoint`] restores a pending
    /// `rt_sigreturn` frame and then delivers the lowest unblocked signal to the live thread's
    /// signal queue. The per-thread queues are swapped in by [`ProcessState::switch_to`], so
    /// calling this after every switch is what makes `tkill`/`tgkill` and process-directed
    /// signals reach the right thread.
    pub(crate) fn checkpoint(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        state: &mut CpuState,
        bridge: &mut ProcessBridge,
    ) -> Result<Step, String> {
        syscalls.process.save_live_thread();
        // Not the table's length: an exited thread's record is reused.
        let created = syscalls.process.threads.created();
        if created > self.seen {
            self.spawned += created - self.seen;
            self.seen = created;
        }
        let action = syscalls.signal_checkpoint(mem, state);
        // A stop signal whose default action is stop parks the whole host process; the stop
        // request is what the syscall layer recorded for a background terminal access or a
        // self-directed SIGSTOP/SIGTSTP. It must be serviced before a Terminate result is acted
        // on: the syscall layer reports a stop signal as Terminate so a driver without job
        // control is not left without any action, but here it is a resume point, not an exit.
        if bridge.service_job_stop(syscalls) {
            return Ok(Step::Continue);
        }
        match action {
            SignalAction::Continue => Ok(Step::Continue),
            SignalAction::Terminate(signo) => {
                // A forked guest process dies by the guest's signal so its parent's wait4
                // observes a signal death. The root process keeps the CLI's 128 + signo exit
                // convention, exactly like the T0 runner's entry point. A session leader hangs
                // its terminal up first, because dying by a signal does not unwind to `Drop`.
                if !bridge.is_root() {
                    bridge.hangup_session();
                    rox_linux_user::hostproc::die_by_signal(signo);
                }
                Ok(Step::Exit(128 + signo))
            }
        }
    }

    /// Save the running thread, pick another runnable one, and load its state.
    ///
    /// The clock is only advanced when nothing can run and some waiter has a deadline, which is
    /// the same deterministic fast-forward the T0 scheduler uses. A thread group in which every
    /// thread is blocked without a deadline is reported as a deadlock rather than hanging.
    pub(crate) fn schedule(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        state: &mut CpuState,
        bridge: &mut ProcessBridge,
    ) -> Result<Step, String> {
        syscalls.process.threads.set_current_cpu(*state);
        syscalls.process.save_live_thread();
        // A child may have exited since the last scheduling point. Harvesting it here wakes a
        // blocked wait even when another thread kept the CPU busy; with no children this is one
        // `waitpid(WNOHANG)` returning ECHILD.
        bridge.poll_children(syscalls);
        loop {
            // A signal forwarded from another guest process only lives in the host handler's
            // record until the dispatcher moves it into the guest queue. Do that before
            // deciding what can run: a futex, sleep or parked I/O wait whose thread has the
            // signal queued is woken by `service_waiters`/`poll_io` below, while leaving the
            // record in the host would make the scheduler report a deadlock.
            if syscalls.host_signal_pending() {
                syscalls.drain_host_signals();
            }
            // A child exit harvested by `poll_children`/`service_idle` queues its SIGCHLD in the
            // live signal state; store it into the current thread's saved context, which is
            // what `service_waiters` inspects, so an rt_sigsuspend waiting for that SIGCHLD
            // wakes instead of being reported as a deadlock.
            syscalls.process.save_live_thread();
            syscalls
                .process
                .threads
                .service_waiters(clock::monotonic_ns());
            // A parked descriptor may already be ready: check every registration without
            // sleeping before doing anything that could block the host. This is the first half
            // of the wakeup contract; a thread woken here re-executes its `svc` and either
            // proceeds or parks again.
            // A suspended vfork parent is waiting for its child's exec notification, not for
            // one of its own descriptors; service_idle reads that pipe below.
            let parked =
                !bridge.vfork_pending() && !syscalls.process.threads.parked_io().is_empty();
            if parked {
                self.poll_io(syscalls, 0);
            }
            if syscalls.process.threads.pick_next().is_some() {
                break;
            }
            // A child of this process may have exited while nothing was runnable: harvest it,
            // which also completes the blocked wait4/waitid that was waiting for it.
            bridge.poll_children(syscalls);
            if syscalls.process.threads.pick_next().is_some() {
                break;
            }
            // A thread waiting on a futex word another guest process may wake: wake it if the
            // word already changed.
            let shared = syscalls.process.threads.has_shared_futex_waits();
            if shared && self.idle_shared_futexes(mem, syscalls, 0) > 0 {
                break;
            }
            let now = clock::monotonic_ns();
            let deadline = syscalls.process.threads.earliest_deadline();
            if parked {
                // Some thread is waiting for a descriptor. Sleep in `poll` on every parked
                // descriptor, bounded by the earliest guest deadline, instead of advancing the
                // clock or blocking a single retry: a slow producer (another guest thread or
                // process) wakes exactly the readers/writers it makes ready, and a signal or a
                // child exit is noticed within one slice.
                let slice = match deadline {
                    Some(deadline) => deadline.saturating_sub(now).min(IO_POLL_SLICE_NS),
                    None => IO_POLL_SLICE_NS,
                };
                self.poll_io(syscalls, slice);
                if syscalls.process.threads.pick_next().is_some() {
                    break;
                }
                // The poll cannot also sleep on the cross-process futex words; the value check
                // above runs again after this slice, and the backstop bounds the rest.
                if shared && self.shared_backstop_due() {
                    self.wake_all_shared(syscalls);
                    break;
                }
                // The parked descriptor is fed by the outside world (a peer, a child process, the
                // network), so guest time must pass in real time: the next pass services the
                // deadline once it is reached. Only the opt-in fast clock jumps to it after one
                // poll slice, which is deterministic but cuts a real wait short.
                if let Some(deadline) = deadline
                    && clock::fast_forward()
                {
                    clock::advance_to(deadline);
                    syscalls.process.threads.service_waiters(deadline);
                }
                // Nothing is ready yet and there is no deadline. Loop: re-harvest children and
                // guest time, then poll again. A blocking read with no producer waits here until
                // data or a signal, which is exactly the guest's blocking semantics.
                continue;
            }
            // A yielded thread without a parked descriptor gets its retries first when time
            // passes in real time: sleeping toward an unrelated deadline would stall it.
            if let Some(deadline) = deadline
                && (clock::fast_forward() || !syscalls.process.threads.has_retry())
            {
                let target = deadline.max(clock::monotonic_ns());
                if shared && !clock::fast_forward() {
                    // Sleep on the shared words instead of the clock, so a wake from another
                    // process ends the sleep early.
                    let slice = target
                        .saturating_sub(clock::monotonic_ns())
                        .clamp(1, SLEEP_SLICE_NS);
                    if self.idle_shared_futexes(mem, syscalls, slice) > 0 {
                        break;
                    }
                    syscalls
                        .process
                        .threads
                        .service_waiters(clock::monotonic_ns());
                    continue;
                }
                if target > clock::monotonic_ns() {
                    clock::wait_toward(target, SLEEP_SLICE_NS);
                    syscalls
                        .process
                        .threads
                        .service_waiters(clock::monotonic_ns());
                    continue;
                }
                // The deadline passed while this iteration ran (a loaded host moves the clock
                // on between the check above and here): expire it now, or the bail-out below
                // would report a deadlock for a sleeper that is simply due.
                syscalls
                    .process
                    .threads
                    .service_waiters(clock::monotonic_ns());
                if syscalls.process.threads.pick_next().is_some() {
                    break;
                }
            }
            // No descriptor is parked. A yielded thread may still be waiting on an emulated
            // object (signalfd, eventfd through `poll`, a `ppoll` with no host descriptors).
            // Give every yielded thread one non-blocking retry; once all were retried and still
            // yielded, let the first one block the host, exactly like the T0 runner.
            if !syscalls.process.threads.has_retry() && shared {
                // Only another process can end these waits: sleep in the host kernel on the
                // words, bounded so children and signals are still noticed.
                self.idle_shared_futexes(mem, syscalls, IO_POLL_SLICE_NS);
                continue;
            }
            if !syscalls.process.threads.has_retry() {
                // Nothing in this process can run. If it has a host child, block the host until
                // the child exits (or a vfork child execs); that is the only progress left and
                // nothing inside this process could produce it.
                match bridge.service_idle(syscalls) {
                    Ok(true) => continue,
                    // Nothing inside this process can wake it, but another process can send a
                    // signal: a thread in sigsuspend/pause/sigwait, or any thread of a forked
                    // process (a daemon's master waiting for `nginx -s stop`), waits for it as
                    // Linux does. Only the root process with every thread in a futex wait is
                    // reported as a deadlock.
                    Ok(false)
                        if syscalls.process.threads.waits_for_signal() || !bridge.is_root() =>
                    {
                        std::thread::sleep(std::time::Duration::from_nanos(
                            IO_POLL_SLICE_NS as u64,
                        ));
                        continue;
                    }
                    Ok(false) => break,
                    Err(errno) => {
                        return Err(format!(
                            "guest process {} could not wait for its children: errno {errno}",
                            bridge.pid()
                        ));
                    }
                }
            }
            if !self.retries_tried {
                if syscalls.process.threads.wake_retries(false) > 0 {
                    self.retries_tried = true;
                    continue;
                }
            } else if syscalls.process.threads.wake_first_retry(true) > 0 {
                self.retries_tried = false;
                continue;
            }
            break;
        }
        let Some(next) = syscalls.process.threads.pick_next() else {
            return Err(if syscalls.process.threads.live() == 0 {
                "every guest thread has exited without a process exit".to_string()
            } else {
                "every guest thread is blocked and no futex wake or deadline can release it"
                    .to_string()
            });
        };
        if next != syscalls.process.threads.current_index() {
            syscalls.process.switch_to(next);
            self.switches += 1;
        }
        *state = syscalls.process.threads.current_cpu();
        self.apply_resume(mem, syscalls, state);
        self.quantum = 0;
        self.slice_began = std::time::Instant::now();
        self.yields = 0;
        if self.timed {
            // A fresh slice for whoever runs now. The old slice's request is dropped before
            // the new timer is armed, never after: on a loaded host this thread can lose the
            // CPU for longer than a slice right after the arming call, and clearing then
            // would discard the new slice's only expiry (the timer is one-shot and `armed`
            // stays set, so nothing would ever arm it again and a thread that never leaves
            // generated code would keep the CPU for good). An old expiry that is delivered
            // between the clearing and the arming only ends the new slice early.
            clear_interrupt(state);
            hostproc::take_timer_due();
            self.expired = false;
            self.armed = false;
            self.arm(syscalls, state);
        }
        self.checkpoint(mem, syscalls, state, bridge)
    }

    /// Service the threads parked on cross-process futex words; returns how many were woken.
    ///
    /// A waiter whose word no longer holds the value it compared against is woken first. With
    /// a non-zero `timeout_ns` and nothing woken, the scheduler then sleeps in the host kernel
    /// on every word (`futex_waitv`): the identity-mapped words are the host's, so a
    /// `FUTEX_WAKE` from another guest process (see `Syscalls::futex`) or a change of the word
    /// ends the sleep. A wake there resumes every shared waiter, which is a spurious wake-up
    /// for the ones it was not meant for; so is the periodic backstop.
    fn idle_shared_futexes(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        timeout_ns: u128,
    ) -> usize {
        let waits = syscalls.process.threads.shared_futex_waits();
        if waits.is_empty() {
            return 0;
        }
        let mut woken = 0;
        for &(index, uaddr, expected) in &waits {
            let changed = match rox_mem::Memory::read_u32(mem, uaddr) {
                Ok(value) => value != expected,
                Err(_) => true,
            };
            if changed && syscalls.process.threads.wake_shared_futex(index) {
                woken += 1;
            }
        }
        if woken > 0 || timeout_ns == 0 {
            return woken;
        }
        let words: Vec<(u64, u32)> = waits
            .iter()
            .map(|&(_, uaddr, expected)| (uaddr, expected))
            .collect();
        match rox_linux_user::futex_waitv_shared_host(&words, timeout_ns) {
            // A host signal: the caller's loop moves it into the guest queue first.
            Err(errno) if errno == EINTR => 0,
            Err(errno) if errno == rox_linux_user::ETIMEDOUT => {
                if self.shared_backstop_due() {
                    self.wake_all_shared(syscalls)
                } else {
                    0
                }
            }
            _ => self.wake_all_shared(syscalls),
        }
    }

    /// Whether the cross-process futex backstop interval has passed since the last one.
    fn shared_backstop_due(&self) -> bool {
        clock::monotonic_ns().saturating_sub(self.shared_backstop) >= SHARED_FUTEX_BACKSTOP_NS
    }

    /// Wake every cross-process futex waiter (a permitted spurious wake-up).
    fn wake_all_shared(&mut self, syscalls: &mut Syscalls) -> usize {
        self.shared_backstop = clock::monotonic_ns();
        let waits = syscalls.process.threads.shared_futex_waits();
        waits
            .iter()
            .filter(|&&(index, _, _)| syscalls.process.threads.wake_shared_futex(index))
            .count()
    }

    /// Poll every parked descriptor and wake the threads that can proceed.
    ///
    /// The registration records the guest descriptor, so it is resolved through the fd table
    /// again: a descriptor another thread closed (or replaced by `dup3`) wakes its waiter, which
    /// then reports `EBADF` instead of sleeping on a host number that may since name an
    /// unrelated file. A deliverable signal also wakes the waiter; a caught signal without
    /// `SA_RESTART` makes the resumed syscall return `EINTR`, while `SA_RESTART`, a default
    /// action or an ignored signal resumes it without one.
    pub(crate) fn poll_io(&mut self, syscalls: &mut Syscalls, timeout_ns: u128) -> usize {
        let waits = syscalls.process.threads.parked_io();
        if waits.is_empty() {
            return 0;
        }
        let mut polls = Vec::with_capacity(waits.len());
        for (_, wait) in &waits {
            let fd = match syscalls.fds.get(wait.guest_fd) {
                Some(host_fd) if host_fd == wait.host_fd => host_fd,
                // The guest descriptor changed under the waiter: wake it so the retry sees the
                // current table (usually EBADF) rather than waiting on a stale host number.
                _ => -1,
            };
            polls.push(PollFd {
                fd,
                events: wait.poll_events(),
                revents: 0,
            });
        }
        let result = if timeout_ns == 0 {
            poll_host(&mut polls, 0)
        } else {
            let timeout = Timespec {
                tv_sec: (timeout_ns / 1_000_000_000) as i64,
                tv_nsec: (timeout_ns % 1_000_000_000) as i64,
            };
            ppoll_host(&mut polls, Some(&timeout))
        };
        let interrupted = matches!(result, Err(errno) if errno == EINTR);
        let failed = result.is_err() && !interrupted;
        // The live thread's per-thread fields have to be in its record before its queued
        // signals can be inspected; the caller saved them, but a poll may follow a wake.
        syscalls.process.save_live_thread();
        let mut woken = 0;
        for (slot, (index, _)) in waits.iter().enumerate() {
            let ready = polls[slot].fd < 0 || polls[slot].revents != 0 || failed;
            let (wake, interrupt) = if ready {
                (true, false)
            } else {
                match io_signal_interrupt(syscalls, *index) {
                    Some(interrupt) => (true, interrupt),
                    None => (false, false),
                }
            };
            if wake && syscalls.process.threads.wake_io(*index, interrupt) {
                woken += 1;
            }
        }
        woken
    }

    /// Reset the scheduler counters after a fork child inherited a copy of the parent's table.
    pub(crate) fn after_fork_child(&mut self) {
        // Host timers are not inherited, and the child's translator starts without polls: the
        // dispatcher turns the timer on again if the child grows a second thread.
        self.timed = false;
        self.armed = false;
        self.expired = false;
        self.preemptions = 0;
        self.quantum = 0;
        self.spawned = 1;
        self.seen = 1;
        self.switches = 0;
        self.retries_tried = false;
    }

    /// Reset the scheduler after an exec replaced the thread group with one thread.
    pub(crate) fn after_exec(&mut self) {
        // The new image starts with one thread and a translator without polls.
        self.set_timed(false);
        self.quantum = 0;
        self.spawned = 1;
        self.seen = 1;
        self.switches = 0;
        self.retries_tried = false;
    }

    /// Apply a blocked syscall's saved result to a resumed thread.
    pub(crate) fn apply_resume(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        state: &mut CpuState,
    ) {
        let process = &mut syscalls.process;
        if process.threads.take_io_interrupted() {
            // The parked wait was ended by a caught signal without SA_RESTART. The pc was
            // rewound to the `svc` when the thread parked, so step over it and return EINTR;
            // the signal checkpoint below then enters the handler with this as its return pc.
            state.pc = state.pc.wrapping_add(4);
            state.set_xr(0, (-(EINTR as i64)) as u64);
        }
        if let Some(value) = process.threads.take_resume() {
            state.set_xr(0, value as u64);
        }
        if let Some((addr, remaining_ns)) = process.threads.take_timespec() {
            let _ = write_timespec_ns(mem, addr, remaining_ns);
        }
        // A completed child wait is written into the resuming process's address space, exactly
        // as the T0 runner does; the host-fork bridge produces these results.
        if let Some(completion) = process.threads.take_wait() {
            runner::write_wait_result(mem, completion.child, completion.kind, process.uid);
        }
    }
}

impl Drop for Threading {
    fn drop(&mut self) {
        // The dispatcher's state dies with the run: a late expiry must not kick it.
        if self.timed {
            TICK_CPU.store(std::ptr::null_mut(), Ordering::Relaxed);
            if self.armed {
                hostproc::arm_kick_timer(None);
            }
        }
    }
}

/// Clear the interrupt request of the dispatcher's state. The tick's handler stores it from a
/// signal on this thread, so the byte is accessed atomically.
fn clear_interrupt(state: &mut CpuState) {
    // SAFETY: an in-bounds, aligned byte of an exclusively borrowed state; the handler only
    // ever stores it atomically.
    let interrupt = unsafe { &*(&raw mut state.interrupt as *const AtomicU8) };
    interrupt.store(0, Ordering::Relaxed);
}

/// Whether a parked I/O thread has a deliverable signal.
///
/// `Some(true)` means the signal ends the wait with `EINTR` (a caught handler without
/// `SA_RESTART`); `Some(false)` means the thread still has to run to deliver a terminating,
/// stopping or restarting signal; `None` means no signal cares about this wait.
pub(crate) fn io_signal_interrupt(syscalls: &Syscalls, index: usize) -> Option<bool> {
    let signals = &syscalls.process.threads.thread(index).context.signals;
    let signo = (1..=signal::NSIG as i32)
        .find(|&signo| signals.pending(signo).is_some() && !signals.blocked(signo))?;
    let action = syscalls.process.signals.action(signo);
    if action.handler == SIG_IGN {
        return None;
    }
    let caught = action.handler != SIG_DFL;
    // poll/select/epoll_wait are never restarted after a handler, whatever SA_RESTART says.
    let restartable =
        action.flags & signal::SA_RESTART != 0 && !syscalls.process.threads.io_eintr(index);
    Some(caught && !restartable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_linux_user::{FdTable, ProcessState};

    fn syscalls() -> Syscalls {
        Syscalls {
            fds: FdTable::new(),
            process: ProcessState::default(),
        }
    }

    #[test]
    fn installing_a_main_thread_activates_the_table() {
        let mut syscalls = syscalls();
        let threading = Threading::install(&mut syscalls, CpuState::new());
        assert!(syscalls.process.threads.is_active());
        assert_eq!(syscalls.process.threads.live(), 1);
        assert!(!threading.multi(&syscalls));
        assert_eq!(threading.spawned(), 1);
    }
}
