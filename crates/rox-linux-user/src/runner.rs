//! The user-mode run loop: load, execute, dispatch syscalls, report an exit status.
//!
//! The runner is a small cooperative kernel. It owns a table of guest processes — each with an
//! address space, a descriptor table and a thread table — plus a CPU state and a quantum for the
//! thread that is currently executing. A process switch stores the running thread's state back
//! into its table and loads the next process's thread, exactly like the thread switch it is
//! built on.
//!
//! Syscalls that only make sense for one process are handled by Syscalls; the ones that cross
//! process boundaries are intercepted here, before dispatch:
//!
//! * clone without CLONE_VM (and vfork, which is a fork with a suspended parent): copy the
//!   address space and the descriptor table, allocate a pid and park the new process until the
//!   scheduler picks it;
//! * execve/execveat: load a new ELF into a fresh address space, rebuild the initial stack,
//!   reset caught dispositions and close FD_CLOEXEC descriptors;
//! * wait4/waitid: reap an exited child or block the calling thread until one exits;
//! * kill naming another process: queue a process-directed signal for it.
//!
//! T0 images are loaded into a copy-on-write [`crate::cow::CowSpace`], so fork shares pages;
//! process groups and sessions live in the process table and `ProcessState`. There is no pid
//! namespace; see the process module for the table and the limits.

use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use rox_a64::Persona;
use rox_interp::{Trap, step_with};
use rox_mem::Memory;
use rox_state::CpuState;

use crate::UserError;
use crate::clock;
use crate::host;
use crate::loader::{LoadConfig, LoadedImage};
use crate::process::{
    self, INIT_PID, ProcStatus, ProcessSpace, ProcessTable, ReapedChild, Rusage, WaitOutcome,
};
use crate::procfs::{self, ProcMemorySnapshot, ProcSnapshot, ProcView};
use crate::ptrace::{self, PendingSyscall, PtraceTable, ResumeMode};
use crate::seccomp::Gate;
use crate::signal::{self, ILL_ILLOPC, SIGILL, SigInfo, TRAP_BRKPT, TRAP_HWBKPT};
use crate::syscall::{FdTable, ProcessState, SignalAction, SyscallOutcome, Syscalls, nr};
use crate::thread::{self, ThreadStatus, WaitChild, WaitCompletion, WaitKind};
use crate::tty::{self, TtyId, TtyState};

/// Default instruction budget for one guest process (wave 1 safety net).
pub const DEFAULT_STEP_BUDGET: u64 = 50_000_000;

/// How many instructions may run between two timer checks.
///
/// There is no host timer signal, so an expired ITIMER_REAL is only noticed when the runner
/// looks at the clock. Checking on every iteration would cost more than the timer is worth;
/// checking every few thousand instructions keeps delivery latency well under a millisecond on
/// the interpreter.
const TIMER_POLL_STEPS: u64 = 4096;

/// Longest guest path the runner copies for execve.
const PATH_MAX: usize = 4096;

/// Most bytes of argument and environment strings one execve may carry.
const EXEC_STRING_MAX: usize = 1 << 20;

/// Bytes of a script's first line the shebang parser inspects (Linux BINPRM_BUF_SIZE).
const MAX_SHEBANG: usize = 256;

/// How many #! interpreters may chain before execve reports ELOOP.
const MAX_SCRIPT_DEPTH: u32 = 4;

/// AT_EMPTY_PATH, used by execveat.
const AT_EMPTY_PATH: i32 = host::AT_EMPTY_PATH;

/// How a guest process finished.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExitStatus {
    /// Wait-style status. Normal exits carry the low 8 bits of the guest exit code; fatal
    /// signals carry 128 + signal.
    pub code: i32,
    /// The fatal signal, if the process did not exit normally.
    pub signal: Option<i32>,
}

impl ExitStatus {
    /// Guest called exit/exit_group with this code.
    pub const fn exited(code: i32) -> Self {
        ExitStatus {
            code: code & 0xff,
            signal: None,
        }
    }

    /// Guest died from a host-observable fatal condition mapped to this signal.
    pub const fn signaled(signal: i32) -> Self {
        ExitStatus {
            code: 128 + signal,
            signal: Some(signal),
        }
    }

    /// Whether the process exited with status zero.
    pub const fn is_success(self) -> bool {
        self.code == 0
    }
}

/// Knobs for a run. The defaults run the baseline persona with inherited stdio.
#[derive(Debug)]
pub struct RunOptions {
    /// CPU persona advertised through auxv and used for decoding.
    pub persona: Persona,
    /// Maximum number of guest instructions before the runner gives up.
    pub step_budget: u64,
    /// Guest descriptor table, including stdin/stdout/stderr.
    pub fds: FdTable,
    /// Print every syscall to stderr (developer aid).
    pub trace: bool,
    /// Guest sysroot; None discovers ROX_SYSROOT or /usr/aarch64-linux-gnu.
    pub sysroot: Option<std::path::PathBuf>,
    /// Dynamic-loading mode (PT_INTERP by default, or eager).
    pub mode: crate::dynlink::LoadMode,
    /// Initial SVE vector length in bits; `None` honours `ROX_SVE_VL` and then defaults to
    /// 256 bits. See [`crate::loader::LoadConfig::sve_vl_bits`].
    pub sve_vl_bits: Option<u32>,
    /// The guest device table exposed through `/sys/class/{net,block,misc}` and `/sys/block`.
    ///
    /// The default is [`crate::sysfs::GuestDevices::user_mode`]: one loopback interface and no
    /// disks. A driver that attaches virtio devices records them here and the guest sees them
    /// in sysfs exactly as a kernel would describe them.
    pub devices: crate::sysfs::GuestDevices,
    /// Guest-visible /proc/sys/kernel/core_pattern for this run.
    ///
    /// None reads the host's core_pattern, which is what a guest on the host would see. A
    /// driver that needs a deterministic core location can set it explicitly; it names both the
    /// file a fatal signal writes and the bytes /proc/sys/kernel/core_pattern reports.
    pub core_pattern: Option<Vec<u8>>,
    /// Whether the initial process adopts the host terminal behind its stdin/stdout/stderr as
    /// the session's controlling terminal.
    ///
    /// This is on by default, which reproduces a login session: the loaded image is already a
    /// session leader, so `rox run /bin/sh` gives the shell a foreground process group and a
    /// working `/dev/tty` without an explicit `TIOCSCTTY`. Set it to false for a run that
    /// must start with no controlling terminal (tests of the acquisition rules, daemons).
    pub controlling_terminal: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        RunOptions {
            persona: Persona::baseline(),
            step_budget: std::env::var("ROX_STEP_BUDGET")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(DEFAULT_STEP_BUDGET),
            fds: FdTable::new(),
            trace: false,
            sysroot: None,
            mode: crate::dynlink::LoadMode::Interpreter,
            sve_vl_bits: None,
            devices: crate::sysfs::GuestDevices::user_mode(),
            core_pattern: None,
            controlling_terminal: true,
        }
    }
}

impl RunOptions {
    /// Default options with fresh stdio descriptors.
    pub fn new() -> Self {
        Self::default()
    }

    /// Options that advertise the SVE foundation at the default 256-bit vector length.
    ///
    /// This selects sve_persona (baseline features plus SVE), so AT_HWCAP carries HWCAP_SVE,
    /// PR_SVE_GET_VL reports 32 bytes and PR_SVE_SET_VL can select any architectural length.
    /// `ROX_SVE_VL` or [`RunOptions::sve_with_vl`] selects a different initial length.
    pub fn sve() -> Self {
        RunOptions {
            persona: crate::loader::sve_persona(),
            ..RunOptions::default()
        }
    }

    /// SVE options with an explicit initial vector length in bits.
    pub fn sve_with_vl(bits: u32) -> Self {
        RunOptions {
            persona: crate::loader::sve_persona(),
            sve_vl_bits: Some(bits),
            ..RunOptions::default()
        }
    }

    /// Options with an explicit CPU persona.
    pub fn with_persona(persona: Persona) -> Self {
        RunOptions {
            persona,
            ..RunOptions::default()
        }
    }
}

/// Load and run a static AArch64 ELF with inherited stdio.
///
/// This is the integration entry point for the CLI: guest writes to fd 1/2 reach the host
/// process's stdout/stderr through duplicated descriptors.
pub fn run_static(path: &str, argv: &[String], env: &[String]) -> Result<ExitStatus, UserError> {
    run_static_with(path, argv, env, RunOptions::default())
}

/// Load and run a static AArch64 ELF with explicit options.
pub fn run_static_with(
    path: &str,
    argv: &[String],
    env: &[String],
    options: RunOptions,
) -> Result<ExitStatus, UserError> {
    let bytes = crate::FileBytes::read(path).map_err(|err| UserError::io(path, err))?;
    let config = load_config(path, &options);
    // T0 images live in a copy-on-write space so fork shares pages instead of duplicating the
    // resident set. The identity-mapped T1/T2 entry points below keep using HostSpace.
    let image =
        crate::loader::load_elf_into(crate::cow::CowSpace::new(), &bytes, argv, env, &config)?;
    run_loaded(image, options, path)
}

/// Load and run an AArch64 ELF with identity-mapped host pages.
///
/// This is the entry point for tiers that dereference guest addresses directly (T1): guest
/// virtual addresses are host virtual addresses, so LoadedImage::mem is a HostSpace and
/// syscalls still go through the same dispatcher. Fork and execve need a private address space
/// and report ENOSYS on this space.
#[cfg(target_os = "linux")]
pub fn run_static_host(
    path: &str,
    argv: &[String],
    env: &[String],
    options: RunOptions,
) -> Result<ExitStatus, UserError> {
    let bytes = crate::FileBytes::read(path).map_err(|err| UserError::io(path, err))?;
    let config = load_config(path, &options);
    let image = crate::loader::load_elf_host_config(&bytes, argv, env, &config)?;
    run_loaded(image, options, path)
}

fn load_config(path: &str, options: &RunOptions) -> crate::loader::LoadConfig {
    crate::loader::LoadConfig {
        persona: options.persona,
        sysroot: options.sysroot.clone(),
        mode: options.mode,
        main_path: Some(std::path::PathBuf::from(path)),
        sve_vl_bits: options.sve_vl_bits,
    }
}

/// How many instructions a thread runs before the scheduler offers the CPU to another thread.
///
/// The quantum bounds how long a CPU-bound thread can starve its siblings: the pthread mutex
/// and condition-variable fast paths are plain loads/stores and exclusives with no syscall in
/// them, so preemption is what makes a two-thread counter test interleave under T0. It has the
/// same role between processes once a fork created a second one.
pub const QUANTUM_STEPS: u32 = 1024;

/// Run an already loaded image.
///
/// The initial thread is installed in the process table, and the runner owns the running
/// thread's CpuState (a plain copy) until the root process exits. Diagnostics go to stderr; the
/// function never calls process::exit.
pub fn run_loaded<S: ProcessSpace>(
    image: LoadedImage<S>,
    options: RunOptions,
    name: &str,
) -> Result<ExitStatus, UserError> {
    let mut machine = Machine::new(image, options, name);
    let result = machine.run();
    if machine.host_tty.is_some() {
        crate::hostproc::release_tty_signals();
    }
    result
}

/// One guest process: its address space, descriptor table and thread table.
struct Process<S> {
    /// Guest process id.
    pid: u32,
    /// Descriptor table and per-process syscall state (including the thread table).
    syscalls: Syscalls,
    /// Guest address space.
    mem: S,
    /// Monotonic time the process started, used for a basic rusage. Reset by execve.
    started_ns: u128,
}

/// How much of the guest process table one syscall needs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProcNeed {
    /// The syscall cannot reach procfs.
    None,
    /// Only the numeric /proc entries: the pid list, without process snapshots.
    Pids,
    /// A full snapshot of the named process, because the path may name another process or one
    /// of its threads.
    Process(u32),
}

/// What one syscall did.
enum Disposition {
    /// Keep executing the current thread.
    Continue,
    /// The thread blocked, exited, or the process was replaced: schedule again.
    Reschedule,
}

/// What a process-level syscall interception did.
enum Intercept {
    /// The syscall completed with this result.
    Done(Result<u64, i32>),
    /// The calling thread blocked; the scheduler has to pick another one.
    Block,
}

/// The cooperative multi-process machine behind run_loaded.
struct Machine<S> {
    /// Every live process, including the running one at current.
    procs: Vec<Process<S>>,
    /// Index of the running process in procs.
    current: usize,
    /// Whether state belongs to the running process's current thread.
    running: bool,
    /// Architectural state of the running thread.
    state: CpuState,
    /// Process ids, parent links and unreaped statuses.
    table: ProcessTable,
    /// Pid of the root process (the loaded image).
    root: u32,
    /// Decoder persona and auxv feature set.
    persona: Persona,
    /// Image name, for diagnostics.
    name: String,
    /// Whether to trace syscalls to stderr.
    trace: bool,
    /// Instruction budget for the whole run.
    budget: u64,
    /// Instructions executed so far.
    steps: u64,
    /// Instructions since the last scheduling offer.
    quantum: u32,
    /// Sysroot and loading mode inherited by execve.
    exec_config: LoadConfig,
    /// Set once the root process has exited; run returns this status.
    exit: Option<ExitStatus>,
    /// Controlling terminals, keyed by device identity (see [`crate::tty`]).
    ttys: tty::TtyTable,
    /// The adopted host terminal when it is the emulator's own controlling terminal: the
    /// kernel then sends Ctrl-C/Ctrl-Z/resize signals to this host process, and the runner
    /// routes them to the guest foreground group ([`Self::route_tty_signals`]).
    host_tty: Option<TtyId>,
    /// Whether every yielded I/O thread has already been retried without blocking.
    ///
    /// The scheduler first gives every waiter one non-blocking chance, because a waiter whose
    /// data is already there (an end-of-file pipe, say) must not be blocked first. Only when
    /// that whole round made no progress is a single retry allowed to block the host.
    retries_tried: bool,
    /// Guest monotonic time of the last preemptive retry of yielded I/O waiters (see
    /// [`Self::poll_io_waiters`]).
    last_io_poll: u128,
    /// Snapshots of exited processes whose parent has not reaped them yet.
    ///
    /// The scheduler drops a process as soon as it exits, but the process table keeps its record
    /// until wait4/waitid reaps it. Keeping the final name, argv and exit status here lets
    /// /proc/<pid> report the zombie the kernel would show in that window.
    zombies: Vec<ProcSnapshot>,
    /// Which guest processes are traced and what they should do on resume.
    ptrace: PtraceTable,
    /// A syscall that was stopped at entry and has not executed yet.
    ///
    /// The stop is reported with the tracee's PC already past the svc, like the kernel, so the
    /// syscall is executed directly when the tracer resumes it instead of re-running the
    /// instruction. It lives outside the ptrace table so PTRACE_DETACH does not lose it.
    pending_syscall: Option<PendingSyscall>,
    /// Set by execve when a traced process has loaded its new image.
    exec_stop_pending: bool,
    /// The PTRACE_EVENT_* stop a just-created fork/vfork/clone child owes its parent.
    clone_event: Option<CloneEvent>,
    /// The svc trap just handled is a retry of a syscall whose entry stop was already reported.
    ptrace_retry_dispatch: bool,
}

/// A fork/vfork/clone event the parent has to observe.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct CloneEvent {
    /// Pid of the parent the event is reported to.
    parent: u32,
    /// Pid of the new child, which is also the PTRACE_GETEVENTMSG value.
    child: u32,
    /// PTRACE_EVENT_FORK/VFORK/CLONE.
    event: u32,
}

impl<S: ProcessSpace> Machine<S> {
    /// Build a machine around an already loaded image.
    fn new(image: LoadedImage<S>, options: RunOptions, name: &str) -> Self {
        // The guest's SIGPIPE is emulated. A host write to a closed pipe would otherwise raise
        // the host's own SIGPIPE and kill the emulator before the syscall can report EPIPE.
        host::block_host_sigpipe();
        // A run owns this host thread's guest clock, so start it at the host's current time and
        // never inherit a fast-forward from an earlier run on the same thread.
        clock::reset();
        let LoadedImage {
            mem,
            state,
            phdr,
            phentsize,
            phnum,
            base,
            auxv,
            ..
        } = image;
        let persona = options.persona;
        let adopt_tty = options.controlling_terminal;
        let mut process = ProcessState::default();
        if persona.sve {
            // HWCAP_SVE was advertised through auxv, so the matching prctl surface must be
            // live and must report the same vector length the loaded image starts at.
            process.enable_sve();
            process.adopt_sve_vl(state.vl_bits());
        }
        if persona.sme {
            // HWCAP2_SME makes PR_SME_GET_VL/PR_SME_SET_VL available; the reported SVL must be
            // the one the loader installed in SMCR_EL1/SMCR_EL3.
            process.enable_sme();
            process.adopt_sme_vl(state.svl_bits());
        }
        // /proc/cpuinfo reports exactly the HWCAP bits the auxiliary vector carries.
        let (hwcap, hwcap2) = crate::loader::hwcap(&persona);
        process.hwcap = hwcap;
        process.hwcap2 = hwcap2;
        process.sysroot = options.sysroot.clone().or_else(|| {
            crate::dynlink::Sysroot::discover(None).map(|sysroot| sysroot.root().to_path_buf())
        });
        process.devices = options.devices;
        // The kernel's comm starts as the executable basename (up to TASK_COMM_LEN - 1 bytes).
        let mut comm = [0u8; 16];
        if let Some(base) = Path::new(name).file_name() {
            let bytes = base.as_bytes();
            let len = bytes.len().min(comm.len() - 1);
            comm[..len].copy_from_slice(&bytes[..len]);
        }
        if comm[0] == 0 {
            comm[..3].copy_from_slice(b"rox");
        }
        process.name = comm;
        // /proc/self/exe and /proc/self/cmdline report the image and the arguments the initial
        // stack already carries.
        process.exe_path = Some(absolute_image_path(name.as_bytes()));
        process.apply_launch_env();
        process.emulated_creds = true;
        process.argv = crate::procfs::initial_argv(&mem, state.sp);
        process.core_pattern = options
            .core_pattern
            .clone()
            .unwrap_or_else(crate::coredump::host_core_pattern);
        // The core notes describe the auxiliary vector and the image's writable file mappings,
        // both of which the loader has already placed in guest memory.
        process.auxv = crate::coredump::read_auxv(&mem, auxv);
        process.image_mappings = crate::coredump::image_mappings(
            &mem,
            phdr,
            phentsize,
            phnum,
            base,
            process.exe_path.as_deref().unwrap_or(b""),
        );
        // /proc/self/stat reports these string bounds; recover them from the stack the loader
        // just built, before the guest can reuse the argv area.
        let bounds = crate::procfs::initial_stack_bounds(&mem, state.sp);
        process.arg_start = bounds.arg_start;
        process.arg_end = bounds.arg_end;
        process.env_start = bounds.env_start;
        process.env_end = bounds.env_end;
        let root = process.pid;
        let root_ppid = process.ppid;
        let exec_config = LoadConfig {
            persona,
            sysroot: process.sysroot.clone(),
            mode: options.mode,
            main_path: None,
            sve_vl_bits: None,
        };
        let mut syscalls = Syscalls {
            fds: options.fds,
            process,
        };
        syscalls.process.install_main_thread(state);
        let cpu = syscalls.process.threads.current_cpu();
        if options.trace && !crate::strace::enabled() {
            let _ = crate::strace::init(None);
        }
        let mut machine = Machine {
            procs: vec![Process {
                pid: root,
                syscalls,
                mem,
                started_ns: signal::monotonic_ns(),
            }],
            current: 0,
            running: true,
            state: cpu,
            table: ProcessTable::new(root, root_ppid),
            root,
            persona,
            name: name.to_string(),
            trace: options.trace,
            budget: options.step_budget,
            steps: 0,
            quantum: 0,
            exec_config,
            exit: None,
            ttys: tty::TtyTable::default(),
            host_tty: None,
            retries_tried: false,
            last_io_poll: 0,
            zombies: Vec::new(),
            ptrace: PtraceTable::default(),
            pending_syscall: None,
            exec_stop_pending: false,
            clone_event: None,
            ptrace_retry_dispatch: false,
        };
        if adopt_tty {
            machine.adopt_host_terminal();
        }
        machine
    }

    /// Adopt the host terminal behind the initial process's stdio as its controlling terminal.
    ///
    /// A login session starts a shell as a session leader whose controlling terminal is
    /// already the terminal it will use. rox starts the loaded image as a session leader, so
    /// doing the same here gives `rox run /bin/sh` a foreground process group and a working
    /// `/dev/tty` without the shell having to call `TIOCSCTTY` (which a shell does not do).
    /// The first of stdin/stdout/stderr that is a terminal is used; the emulator duplicates it
    /// so the terminal stays usable after the guest closes its own descriptors.
    fn adopt_host_terminal(&mut self) {
        let pid = self.procs[self.current].pid;
        let sid = self.procs[self.current].syscalls.process.sid;
        let mut found = None;
        for fd in 0..3 {
            if let Some(host_fd) = self.procs[self.current].syscalls.fds.get(fd)
                && let Some(id) = tty::tty_id(host_fd)
            {
                found = Some((id, host_fd));
                break;
            }
        }
        let Some((id, host_fd)) = found else {
            return;
        };
        let Ok(owned) = host::fcntl_fd(host_fd, host::F_DUPFD_CLOEXEC, 3) else {
            return;
        };
        self.ttys.insert(
            id,
            TtyState {
                session: sid,
                fg_pgrp: pid,
                fd: owned,
            },
        );
        self.set_session_ctty(sid, Some(id));
        self.set_foreground_pgrp(sid, pid);
        if crate::hostproc::is_host_ctty(host_fd) {
            self.host_tty = Some(id);
            crate::hostproc::capture_tty_signals();
        }
    }

    /// Route the terminal signals the host kernel sent this process to the guest.
    ///
    /// All T0 guest processes live in one host process and the host terminal's foreground
    /// group never changes, so Ctrl-C, Ctrl-\\, Ctrl-Z and a window resize arrive here (see
    /// [`crate::hostproc::capture_tty_signals`]). Linux sends them to the terminal's foreground
    /// process group, so that is where they are queued, as kernel signals.
    ///
    /// A `SIGTSTP` that would stop the root process (default disposition, not blocked) stops
    /// the emulator itself instead, which is what the host shell that started rox expects to
    /// see; the foreground group gets `SIGCONT` when the host resumes it.
    fn route_tty_signals(&mut self) {
        let bits = crate::hostproc::take_tty_signals();
        if bits == 0 {
            return;
        }
        let Some(id) = self.host_tty else {
            return;
        };
        let root_pgid = self.table.pgid(self.root).unwrap_or(self.root);
        let fg_pgrp = self.ttys.get(id).map_or(root_pgid, |state| state.fg_pgrp);
        let targets: Vec<usize> = (0..self.procs.len())
            .filter(|&index| {
                self.procs[index].syscalls.process.pgid == fg_pgrp
                    && !self
                        .table
                        .status(self.procs[index].pid)
                        .is_none_or(|status| status.is_exited())
            })
            .collect();
        for signo in crate::hostproc::TTY_SIGNALS {
            if bits & (1u64 << (signo - 1)) == 0 {
                continue;
            }
            if signo == signal::SIGTSTP && self.tstp_stops_root(&targets) {
                crate::hostproc::stop_self(signal::SIGTSTP);
                crate::hostproc::capture_tty_signals();
                // The group was never stopped in the model, so only a caught SIGCONT has
                // anything to do; a default one must not interrupt a sleep with EINTR (Linux
                // restarts it).
                for &index in &targets {
                    let process = &mut self.procs[index].syscalls.process;
                    let handler = process.signals.action(signal::SIGCONT).handler;
                    if handler != signal::SIG_DFL && handler != signal::SIG_IGN {
                        process.queue_process_signal(SigInfo::kernel(signal::SIGCONT));
                    }
                }
                continue;
            }
            for &index in &targets {
                self.procs[index]
                    .syscalls
                    .process
                    .queue_process_signal(SigInfo::kernel(signo));
            }
        }
    }

    /// Stop the emulator when the root process is stopped and nothing else can run.
    ///
    /// The root's parent is the host program that started rox (an interactive shell, when the
    /// terminal was adopted), so a guest that stops itself (vim's Ctrl-Z does
    /// `kill(0, SIGTSTP)`) must look stopped to that shell, and its `fg` must resume it. When
    /// the host continues the emulator, the root's process group gets `SIGCONT`.
    fn stop_host_for_stopped_root(&mut self) -> bool {
        if self.host_tty.is_none() || self.table.is_traced(self.root) {
            return false;
        }
        let Some(signo) = self.table.stop_signal(self.root) else {
            return false;
        };
        crate::hostproc::stop_self(signo);
        crate::hostproc::capture_tty_signals();
        let pgid = self.table.pgid(self.root).unwrap_or(self.root);
        for proc in &mut self.procs {
            if proc.syscalls.process.pgid == pgid {
                proc.syscalls
                    .process
                    .queue_process_signal(SigInfo::kernel(signal::SIGCONT));
            }
        }
        true
    }

    /// Whether a terminal `SIGTSTP` to `targets` would stop the root process.
    fn tstp_stops_root(&self, targets: &[usize]) -> bool {
        targets.iter().any(|&index| {
            let process = &self.procs[index].syscalls.process;
            self.procs[index].pid == self.root
                && process.signals.action(signal::SIGTSTP).handler == signal::SIG_DFL
                && !process.signals.blocked(signal::SIGTSTP)
        })
    }

    /// Execute until the root process exits.
    fn run(&mut self) -> Result<ExitStatus, UserError> {
        loop {
            if let Some(status) = self.exit {
                return Ok(status);
            }
            if !self.running {
                self.schedule()?;
                continue;
            }
            if self
                .pending_syscall
                .is_some_and(|pending| pending.pid == self.procs[self.current].pid)
            {
                self.execute_pending_syscall()?;
                continue;
            }
            if self.steps >= self.budget {
                eprintln!(
                    "rox: {}: instruction budget exhausted after {} steps (pc={:#x})",
                    self.name, self.budget, self.state.pc
                );
                return Err(UserError::StepBudget(self.budget));
            }
            self.steps += 1;
            self.quantum += 1;
            if self.steps.is_multiple_of(TIMER_POLL_STEPS) {
                match self.poll_timers() {
                    SignalAction::Continue => {}
                    SignalAction::Terminate(signo) => {
                        self.finish_process(ExitStatus::signaled(signo));
                    }
                }
                continue;
            }
            if self.quantum >= QUANTUM_STEPS && self.shares_the_machine() {
                self.quantum = 0;
                self.poll_io_waiters();
                self.schedule()?;
                continue;
            }
            // Hardware breakpoints are checked before the instruction runs, and watchpoints
            // observe the data accesses of the step itself. A single step always disables both,
            // like the arm64 kernel does while stepping over a debug exception; suppress_hw is
            // the one-instruction suspension that lets a CONT resume past a breakpoint stop.
            let pid = self.procs[self.current].pid;
            let hw = self.ptrace.get(pid).map(|tracee| {
                (
                    tracee.mode != ResumeMode::Stopped
                        && tracee.mode != ResumeMode::SingleStep
                        && !tracee.suppress_hw,
                    tracee.suppress_hw,
                    tracee.watchpoint_slots(),
                )
            });
            let (hw_armed, hw_suppressed, hw_watches) = match hw {
                Some((armed, suppressed, watches)) => (armed, suppressed, watches),
                None => (
                    false,
                    false,
                    [ptrace::DbgReg::default(); ptrace::ARM_MAX_WRP],
                ),
            };
            let hw_watches = hw_armed && hw_watches.iter().any(|watch| watch.enabled());
            if hw_armed
                && self
                    .ptrace
                    .get(pid)
                    .is_some_and(|tracee| tracee.breakpoint_hit(self.state.pc))
            {
                self.ptrace_hw_stop(self.state.pc, true);
                continue;
            }
            let mut watch_hit = None;
            let trap = {
                let proc = &mut self.procs[self.current];
                if hw_watches {
                    let watches = self
                        .ptrace
                        .get(pid)
                        .map(|tracee| tracee.watchpoint_slots())
                        .unwrap_or_default();
                    let mut mem = ptrace::WatchMemory::new(&mut proc.mem, watches);
                    let trap = step_with(&mut self.state, &mut mem, &self.persona);
                    watch_hit = mem.hit();
                    trap
                } else {
                    step_with(&mut self.state, &mut proc.mem, &self.persona)
                }
            };
            if hw_suppressed && let Some(tracee) = self.ptrace.get_mut(pid) {
                tracee.suppress_hw = false;
            }
            match trap {
                Ok(()) => {
                    if let Some(hit) = watch_hit {
                        self.ptrace_hw_stop(hit.addr, false);
                    } else {
                        self.ptrace_step_stop();
                    }
                }
                Err(Trap::Syscall { pc, nr: number }) => {
                    let args = [
                        self.state.x[0],
                        self.state.x[1],
                        self.state.x[2],
                        self.state.x[3],
                        self.state.x[4],
                        self.state.x[5],
                    ];
                    let traced = crate::strace::enter(
                        self.procs[self.current].pid,
                        number,
                        args,
                        &self.procs[self.current].mem,
                    );
                    self.state.pc = pc.wrapping_add(4);
                    self.state.exclusive_valid = false;
                    if self.ptrace_syscall_entry(number, args) {
                        continue;
                    }
                    let retried = std::mem::take(&mut self.ptrace_retry_dispatch);
                    let disposition = self.dispatch(number, args);
                    if traced.is_some()
                        && let Some(proc) = self.procs.get(self.current)
                    {
                        let mem = &proc.mem;
                        match disposition {
                            Disposition::Continue => {
                                crate::strace::exit_raw(traced, self.state.x[0], mem)
                            }
                            Disposition::Reschedule => crate::strace::exit_unknown(traced, mem),
                        }
                    }
                    match disposition {
                        Disposition::Continue => {
                            if retried {
                                self.ptrace_syscall_exit_stop(true);
                            } else {
                                self.ptrace_step_stop();
                            }
                            self.checkpoint();
                        }
                        Disposition::Reschedule => {
                            if retried {
                                self.ptrace_note_syscall_reschedule();
                            }
                            self.quantum = 0;
                            if self.exit.is_none() {
                                self.schedule()?;
                            }
                        }
                    }
                }
                Err(Trap::MemoryFault { pc, error }) => {
                    let info = signal::fault_info(error);
                    if let SignalAction::Terminate(signo) = self.fault(info) {
                        eprintln!(
                            "rox: {}: memory fault at pc={pc:#x}: {error} (access {:#x})",
                            self.name, error.addr
                        );
                        self.finish_process(ExitStatus::signaled(signo));
                    }
                }
                Err(Trap::Undefined { pc, word }) => {
                    let info = SigInfo::fault(SIGILL, ILL_ILLOPC, pc);
                    if let SignalAction::Terminate(signo) = self.fault(info) {
                        eprintln!(
                            "rox: {}: undefined instruction {word:#010x} at pc={pc:#x}",
                            self.name
                        );
                        self.finish_process(ExitStatus::signaled(signo));
                    }
                }
                Err(Trap::Unimplemented { pc, word }) => {
                    let info = SigInfo::fault(SIGILL, ILL_ILLOPC, pc);
                    if let SignalAction::Terminate(signo) = self.fault(info) {
                        eprintln!(
                            "rox: {}: unimplemented instruction {word:#010x} at pc={pc:#x}",
                            self.name
                        );
                        self.finish_process(ExitStatus::signaled(signo));
                    }
                }
                Err(Trap::Breakpoint { pc, imm }) => {
                    let info = SigInfo::fault(signal::SIGTRAP, TRAP_BRKPT, pc);
                    if let SignalAction::Terminate(signo) = self.fault(info) {
                        eprintln!("rox: {}: breakpoint #{imm} at pc={pc:#x}", self.name);
                        self.finish_process(ExitStatus::signaled(signo));
                    }
                }
                Err(Trap::Halt) => self.finish_process(ExitStatus::exited(0)),
                Err(Trap::Wait) => {
                    if self.shares_the_machine() {
                        // WFE/WFI at EL0 is a hint. Yielding keeps a spin loop that waits for
                        // another thread (or process) from deadlocking the emulator.
                        self.state.pc = self.state.pc.wrapping_add(4);
                        self.quantum = 0;
                        self.schedule()?;
                    } else {
                        eprintln!(
                            "rox: {}: guest executed WFI/WFE with no scheduler (pc={:#x})",
                            self.name, self.state.pc
                        );
                        self.finish_process(ExitStatus::signaled(signal::SIGSTOP));
                    }
                }
            }
        }
    }

    /// Whether another thread or process could be scheduled at a quantum boundary.
    fn shares_the_machine(&self) -> bool {
        self.procs.len() > 1 || self.procs[self.current].syscalls.process.threads.len() > 1
    }

    /// Resolve a path a path-taking syscall names against a virtual procfs directory.
    fn resolve_proc_path(&self, dirfd: i32, raw: &[u8]) -> Vec<u8> {
        if raw.starts_with(b"/") || dirfd == host::AT_FDCWD {
            return raw.to_vec();
        }
        match self.procs[self.current].syscalls.fds.object(dirfd) {
            Some(crate::vfs::Object::ProcDir(dir)) => {
                let mut out = dir.path.clone();
                if !out.ends_with(b"/") {
                    out.push(b'/');
                }
                out.extend_from_slice(raw);
                out
            }
            _ => raw.to_vec(),
        }
    }

    /// How much of the process table a syscall needs for its /proc path.
    ///
    /// Most syscalls never look at procfs, and a /proc/self read needs no sibling snapshots.
    /// Taking the snapshots only for a path that may name another process keeps the common
    /// path free of address-space walks, while still giving ps/top a complete table.
    fn proc_need(&self, number: u64, args: [u64; 6]) -> ProcNeed {
        let (dirfd, path_addr) = match number {
            nr::OPENAT
            | nr::OPENAT2
            | nr::NEWFSTATAT
            | nr::STATX
            | nr::READLINKAT
            | nr::FACCESSAT
            | nr::FACCESSAT2 => (args[0] as i32, args[1]),
            nr::STATFS => (host::AT_FDCWD, args[0]),
            _ => return ProcNeed::None,
        };
        let Ok(raw) = read_cstr(&self.procs[self.current].mem, path_addr) else {
            return ProcNeed::None;
        };
        let resolved = self.resolve_proc_path(dirfd, &raw);
        let Some(rest) = resolved.strip_prefix(b"/proc") else {
            return ProcNeed::None;
        };
        if rest.is_empty() || rest == b"/" {
            return ProcNeed::Pids;
        }
        if !rest.starts_with(b"/") {
            return ProcNeed::None;
        }
        let rest = &rest[1..];
        let head = rest.split(|&byte| byte == b'/').next().unwrap_or(b"");
        let has_task = rest
            .split(|&byte| byte == b'/')
            .skip(1)
            .any(|component| component == b"task");
        if head == b"self" || head == b"thread-self" {
            return if has_task {
                ProcNeed::Process(self.procs[self.current].pid)
            } else {
                ProcNeed::Pids
            };
        }
        if head == b"net" || head == b"cpuinfo" || head == b"mounts" {
            return ProcNeed::Pids;
        }
        let pid: Option<u32> = std::str::from_utf8(head)
            .ok()
            .and_then(|text| text.parse().ok());
        match pid {
            Some(pid) if pid == self.procs[self.current].pid => {
                if has_task {
                    ProcNeed::Process(pid)
                } else {
                    ProcNeed::Pids
                }
            }
            Some(pid) => ProcNeed::Process(pid),
            None => ProcNeed::Pids,
        }
    }

    /// Snapshot one guest process for another process's /proc/<pid>.
    fn snapshot_process(&self, proc: &Process<S>) -> ProcSnapshot {
        let process = &proc.syscalls.process;
        let (state, exit_code) = match self.table.status(process.pid) {
            Some(ProcStatus::Stopped { .. }) => (b'T', 0),
            Some(ProcStatus::Exited { code, signal: None }) => (b'Z', (code & 0xff) << 8),
            Some(ProcStatus::Exited {
                code: _,
                signal: Some(signo),
            }) => (b'Z', signo & 0x7f),
            _ => (b'R', 0),
        };
        let (sig_ign, sig_cgt) = process.signals.disposition_masks();
        let mut tids = process.threads.live_thread_names();
        if tids.is_empty() {
            tids.push((process.tid, process.name));
        }
        // PR_SET_NAME updates the live fields immediately; the saved thread context catches up
        // at the next scheduling point, so the running thread's task entry needs the live name.
        if self
            .procs
            .get(self.current)
            .is_some_and(|running| running.pid == process.pid)
            && let Some(entry) = tids.iter_mut().find(|entry| entry.0 == process.tid)
        {
            entry.1 = process.name;
        }
        let threads = tids.len();
        // Every process tracks its own guest cwd; /proc/<pid>/cwd must report that, not the
        // emulator's host working directory.
        let cwd = process.cwd.clone();
        ProcSnapshot {
            pid: process.pid,
            tgid: process.pid,
            ppid: process.ppid,
            pgid: process.pgid,
            sid: process.sid,
            uid: process.uid,
            gid: process.gid,
            comm: process.name,
            state,
            threads,
            tids,
            exe: process.exe_path.clone(),
            cwd,
            argv: process.argv.clone(),
            sig_mask: process.signals.mask,
            sig_ign,
            sig_cgt,
            sig_pending: process.signals.pending_mask(),
            rsslim: process.limits[5].rlim_cur,
            core_pattern: process.core_pattern.clone(),
            coredump_filter: process.coredump_filter,
            starttime: process.starttime,
            arg_start: process.arg_start,
            arg_end: process.arg_end,
            env_start: process.env_start,
            env_end: process.env_end,
            hwcap: process.hwcap,
            hwcap2: process.hwcap2,
            no_new_privs: process.seccomp.no_new_privs(),
            seccomp: process.seccomp.mode(),
            exit_code,
            memory: ProcMemorySnapshot::of(&proc.mem),
            maps: procfs::maps_for(&proc.mem, process.exe_path.as_deref()),
            fds: proc
                .syscalls
                .fds
                .proc_fd_snapshots(process.uid, process.gid),
            creds: process
                .fake_creds
                .clone()
                .filter(|creds| creds.caps.is_some()),
        }
    }

    /// Build the procfs view a syscall may consult.
    fn build_proc_view(&self, need: ProcNeed) -> ProcView {
        let mut view = ProcView::new();
        view.add_pid(INIT_PID);
        for proc in &self.procs {
            view.add_pid(proc.pid);
        }
        // A finished process stays in the table (and therefore in /proc) until wait4/waitid
        // reaps it, exactly like a kernel zombie.
        for record in self.table.records() {
            view.add_pid(record.pid);
        }
        if let ProcNeed::Process(pid) = need {
            if let Some(proc) = self.procs.iter().find(|proc| proc.pid == pid) {
                view.add_snapshot(self.snapshot_process(proc));
            } else if pid == INIT_PID {
                view.add_snapshot(procfs::init_snapshot());
            } else if let Some(zombie) = self.zombies.iter().find(|zombie| {
                zombie.pid == pid
                    && self
                        .table
                        .get(zombie.pid)
                        .is_some_and(|record| record.status.is_exited())
            }) {
                view.add_snapshot(zombie.clone());
            }
        }
        view
    }

    /// Dispatch one syscall, intercepting the process-level calls first.
    fn dispatch(&mut self, number: u64, args: [u64; 6]) -> Disposition {
        self.dispatch_inner(number, args, false)
    }

    /// Dispatch one syscall; skip_seccomp means a PTRACE_EVENT_SECCOMP stop for it was already
    /// reported, so the filter chain must not stop the call a second time.
    fn dispatch_inner(&mut self, number: u64, args: [u64; 6], skip_seccomp: bool) -> Disposition {
        // Refresh the terminal foreground group and orphan status before any syscall that may
        // consult them (a terminal read/write, TIOCSPGRP, /dev/tty). A session without a
        // controlling terminal has nothing to refresh, which keeps the common case free.
        if !self.ttys.is_empty() {
            self.sync_tty_state();
        }
        // The seccomp gate covers the process-level calls this runner intercepts as well as the
        // ones the generic dispatcher serves, so it runs exactly once here; the generic call
        // below is the already-gated entry point.
        let instruction_pointer = self.state.pc.wrapping_sub(4);
        let gate = if skip_seccomp {
            Gate::Allow
        } else {
            let Machine { procs, current, .. } = self;
            procs[*current]
                .syscalls
                .seccomp_gate(number, args, instruction_pointer)
        };
        match gate {
            Gate::Allow => {}
            Gate::Errno(errno) => {
                self.state.x[0] = (-(i64::from(errno))) as u64;
                return Disposition::Continue;
            }
            Gate::Trap => {
                // The forced SIGSYS was queued by the gate; the caller's checkpoint delivers it
                // with the signal frame's x0 already holding the trapped call's ENOSYS result.
                self.state.x[0] = (-(i64::from(host::ENOSYS))) as u64;
                return Disposition::Continue;
            }
            Gate::Trace(data) => {
                // A tracer with PTRACE_O_TRACESECCOMP observes the filter's data word before the
                // call runs; without one the call reports ENOSYS exactly like the kernel does
                // when a RET_TRACE filter sees no tracer.
                if self.ptrace_seccomp_stop(data) {
                    let pid = self.procs[self.current].pid;
                    self.pending_syscall = Some(PendingSyscall {
                        pid,
                        number,
                        args,
                        seccomp_reported: true,
                    });
                    return Disposition::Reschedule;
                }
                self.state.x[0] = (-(i64::from(host::ENOSYS))) as u64;
                return Disposition::Continue;
            }
            Gate::KillThread(signo) => {
                self.procs[self.current].syscalls.take_exit_signal();
                let last = {
                    let Machine { procs, current, .. } = self;
                    let proc = &mut procs[*current];
                    proc.syscalls
                        .exit_thread(&mut proc.mem, (128 + signo) & 0xff)
                };
                if last {
                    self.finish_process(ExitStatus::signaled(signo));
                }
                return Disposition::Reschedule;
            }
            Gate::KillProcess(signo) => {
                self.procs[self.current].syscalls.take_exit_signal();
                self.finish_process(ExitStatus::signaled(signo));
                return Disposition::Reschedule;
            }
        }
        if let Some(result) = self.intercept(number, args) {
            return match result {
                Intercept::Done(Ok(value)) => {
                    self.state.x[0] = value;

                    // execve of a traced process stops after the new image is in place: a
                    // PTRACE_O_TRACEEXEC tracer sees PTRACE_EVENT_EXEC, everyone else the
                    // legacy SIGTRAP that is a TRACEME child's first stop.
                    if std::mem::take(&mut self.exec_stop_pending) {
                        let pid = self.procs[self.current].pid;
                        if self
                            .ptrace
                            .get(pid)
                            .is_some_and(|tracee| tracee.opted(ptrace::option::TRACEEXEC))
                        {
                            let signo = ptrace::event_stop(ptrace::event::EXEC);
                            self.ptrace_stop_current_event(signo, u64::from(pid));
                        } else {
                            self.ptrace_stop_current(signal::SIGTRAP);
                        }
                        return Disposition::Reschedule;
                    }
                    if let Some(event) = self.clone_event
                        && event.parent == self.procs[self.current].pid
                    {
                        self.clone_event = None;
                        let signo = ptrace::event_stop(event.event);
                        self.ptrace_stop_current_event(signo, u64::from(event.child));
                        return Disposition::Reschedule;
                    }
                    self.ptrace_step_stop();
                    Disposition::Continue
                }
                Intercept::Done(Err(errno)) => {
                    self.state.x[0] = (-(i64::from(errno))) as u64;
                    self.ptrace_step_stop();
                    Disposition::Continue
                }
                Intercept::Block => Disposition::Reschedule,
            };
        }
        // A syscall that may inspect procfs gets a snapshot of the guest process table first.
        // /proc/self needs only the pid list; a path that may name another process gets full
        // snapshots, so ps/top see the guest's processes and never the host's.
        let need = self.proc_need(number, args);
        if need != ProcNeed::None {
            let view = self.build_proc_view(need);
            self.procs[self.current].syscalls.process.proc_view = view;
        }
        let blocking = self.procs[self.current]
            .syscalls
            .process
            .threads
            .take_blocking_io();
        let cooperative = self.shares_the_machine() && !blocking;
        let outcome = {
            let Machine {
                procs,
                current,
                state,
                ..
            } = self;
            let proc = &mut procs[*current];
            proc.syscalls.process.cooperative_io = cooperative;
            proc.syscalls
                .dispatch_with_cpu_mut_gated(&mut proc.mem, number, args, state, true)
        };
        if !matches!(outcome, SyscallOutcome::Retry) {
            self.retries_tried = false;
        }
        match outcome {
            SyscallOutcome::Value(value) => {
                self.state.x[0] = value;
                Disposition::Continue
            }
            SyscallOutcome::Errno(errno) => {
                self.state.x[0] = (-(i64::from(errno))) as u64;
                Disposition::Continue
            }
            SyscallOutcome::ThreadExit(code) => {
                let last = {
                    let Machine { procs, current, .. } = self;
                    let proc = &mut procs[*current];
                    proc.syscalls.exit_thread(&mut proc.mem, code)
                };
                if last {
                    self.finish_process(ExitStatus::exited(code));
                }
                Disposition::Reschedule
            }
            SyscallOutcome::ProcessExit(code) => {
                self.finish_process(ExitStatus::exited(code));
                Disposition::Reschedule
            }
            SyscallOutcome::Blocked => Disposition::Reschedule,
            SyscallOutcome::Retry => {
                // The host call would have blocked every guest. Put the pc back on the svc so
                // resuming the thread re-executes it, and give the CPU to someone who can make
                // progress.
                self.retries_tried = false;
                self.state.pc = self.state.pc.wrapping_sub(4);
                let cur = self.current;
                self.procs[cur]
                    .syscalls
                    .process
                    .threads
                    .block_current_retry();
                Disposition::Reschedule
            }
        }
    }

    /// Handle the syscalls that need more than one process, or None to fall through.
    fn intercept(&mut self, number: u64, args: [u64; 6]) -> Option<Intercept> {
        match number {
            nr::CLONE => {
                // The low byte of a raw clone flag word is the exit signal, not a flag.
                let flags = args[0] & !0xff;
                if flags & thread::CLONE_VFORK != 0 {
                    Some(self.clone_process(flags, args[1], args[2], args[3], args[4], true))
                } else if flags & thread::CLONE_VM == 0 {
                    Some(self.clone_process(flags, args[1], args[2], args[3], args[4], false))
                } else {
                    None
                }
            }
            nr::CLONE3 => self.intercept_clone3(args),
            nr::EXECVE => Some(self.exec(args[0], args[1], args[2])),
            nr::EXECVEAT => self.intercept_execveat(args),
            nr::WAIT4 => Some(self.wait4(args[0] as i32, args[1], args[2] as i32, args[3])),
            nr::PTRACE => Some(self.ptrace_call(args)),
            nr::WAITID => Some(self.waitid(
                args[0] as i32,
                args[1] as i32,
                args[2],
                args[3] as i32,
                args[4],
            )),
            nr::KILL => self.kill_other(args[0] as i32, args[1]),
            nr::SETPGID => Some(self.setpgid(args[0] as i32, args[1] as i32)),
            nr::GETPGID => Some(self.getpgid(args[0] as i32)),
            nr::GETSID => Some(self.getsid(args[0] as i32)),
            nr::SETSID => Some(self.setsid()),
            nr::IOCTL => self.tty_ioctl(args[0] as i32, args[1], args[2]),
            nr::OPENAT => self.dev_tty_open(args[0] as i32, args[1], args[2] as i32),
            _ => None,
        }
    }

    /// clone3 for the fork-like flag sets; thread clones still go through the dispatcher.
    fn intercept_clone3(&mut self, args: [u64; 6]) -> Option<Intercept> {
        const CLONE_ARGS_SIZE: u64 = 88;
        let ptr = args[0];
        let size = args[1];
        if size < 8 {
            return Some(Intercept::Done(Err(host::EINVAL)));
        }
        let take = size.min(CLONE_ARGS_SIZE) as usize;
        let mut buf = [0u8; CLONE_ARGS_SIZE as usize];
        if let Err(errno) = read_into(&self.procs[self.current].mem, ptr, &mut buf[..take]) {
            return Some(Intercept::Done(Err(errno)));
        }
        if size > CLONE_ARGS_SIZE {
            let mut extra = [0u8; 8];
            if let Err(errno) = read_into(
                &self.procs[self.current].mem,
                ptr + CLONE_ARGS_SIZE,
                &mut extra,
            ) {
                return Some(Intercept::Done(Err(errno)));
            }
            if extra.iter().any(|&byte| byte != 0) {
                return Some(Intercept::Done(Err(host::E2BIG)));
            }
        }
        let field = |index: usize| -> u64 {
            let at = index * 8;
            if at + 8 <= take {
                u64::from_le_bytes(buf[at..at + 8].try_into().unwrap())
            } else {
                0
            }
        };
        let flags = field(0);
        let child_tid = field(2);
        let parent_tid = field(3);
        let exit_signal = field(4);
        let stack = field(5);
        let stack_size = field(6);
        let tls = field(7);
        let fork_like = flags & thread::CLONE_VFORK != 0 || flags & thread::CLONE_VM == 0;
        if !fork_like {
            return None;
        }
        if exit_signal > 0xff {
            return Some(Intercept::Done(Err(host::EINVAL)));
        }
        if field(1) != 0 || field(8) != 0 || field(9) != 0 || field(10) != 0 {
            // pidfd, set_tid and cgroup need kernel objects this model does not have.
            return Some(Intercept::Done(Err(host::ENOSYS)));
        }
        if (stack == 0) != (stack_size == 0) {
            return Some(Intercept::Done(Err(host::EINVAL)));
        }
        let child_stack = if stack == 0 {
            0
        } else {
            match stack.checked_add(stack_size) {
                Some(value) => value,
                None => return Some(Intercept::Done(Err(host::EINVAL))),
            }
        };
        Some(self.clone_process(
            flags,
            child_stack,
            parent_tid,
            tls,
            child_tid,
            flags & thread::CLONE_VFORK != 0,
        ))
    }

    /// Create a forked process: copy the address space and the descriptor table.
    fn clone_process(
        &mut self,
        flags: u64,
        stack: u64,
        parent_tid: u64,
        tls: u64,
        child_tid: u64,
        vfork: bool,
    ) -> Intercept {
        let flags = if vfork {
            flags | thread::CLONE_VFORK
        } else {
            flags
        };
        if let Err(errno) = thread::validate_fork_flags(flags) {
            return Intercept::Done(Err(errno));
        }
        if flags & thread::CLONE_PARENT_SETTID != 0 && parent_tid == 0 {
            return Intercept::Done(Err(host::EINVAL));
        }
        if flags & (thread::CLONE_CHILD_SETTID | thread::CLONE_CHILD_CLEARTID) != 0
            && child_tid == 0
        {
            return Intercept::Done(Err(host::EINVAL));
        }
        // A MAP_SHARED mapping must stay shared across the fork, so hand the recorded ranges
        // to the address space before it copies anything; CowSpace turns exactly those pages
        // into externally shared ones and shares them with the child.
        {
            let current = &mut self.procs[self.current];
            let ranges = std::mem::take(&mut current.syscalls.process.shared_ranges);
            current.mem.prepare_fork_sharing(&ranges);
            current.syscalls.process.shared_ranges = ranges;
        }
        // CowSpace shares the resident pages and copies on write; VmSpace, the API-compatible
        // fallback used by callers that load images through load_elf, still deep-copies.
        let Some(copied) = self.procs[self.current].mem.fork_copy() else {
            return Intercept::Done(Err(host::ENOSYS));
        };
        let mut child_mem = match copied {
            Ok(mem) => mem,
            // A copy failure is reported as ENOMEM, as the kernel reports a failed fork.
            Err(_) => return Intercept::Done(Err(host::ENOMEM)),
        };
        let child_fds = match self.procs[self.current].syscalls.fds.try_clone() {
            Ok(fds) => fds,
            Err(errno) => return Intercept::Done(Err(errno)),
        };

        // Registers, flags and the floating-point state are inherited verbatim; only the return
        // value, the stack, the thread pointer and the exclusive monitor differ.
        let mut cpu = self.state;
        cpu.x[0] = 0;
        if stack != 0 {
            cpu.sp = stack;
        }
        if flags & thread::CLONE_SETTLS != 0 {
            cpu.tpidr_el0 = tls;
            // copy_thread(): a new TLS area starts with TPIDR2_EL0 = 0 (no SME lazy-save
            // block); a plain fork keeps the parent's value.
            cpu.tpidr2_el0 = 0;
        }
        cpu.exclusive_valid = false;

        let parent_pid = self.procs[self.current].pid;
        let pid = self.table.insert_child(parent_pid);
        let state = self.procs[self.current]
            .syscalls
            .process
            .fork_child(pid, parent_pid, cpu);
        let mut child_syscalls = Syscalls {
            fds: child_fds,
            process: state,
        };
        if flags & thread::CLONE_CHILD_CLEARTID != 0 {
            child_syscalls
                .process
                .threads
                .thread_mut(0)
                .context
                .clear_child_tid = child_tid;
        }

        // The kernel reports EFAULT and creates nothing when a tid pointer is unusable.
        if flags & thread::CLONE_PARENT_SETTID != 0
            && self.procs[self.current]
                .mem
                .write_u32(parent_tid, pid)
                .is_err()
        {
            self.table.reap(pid);
            return Intercept::Done(Err(host::EFAULT));
        }
        if flags & thread::CLONE_CHILD_SETTID != 0 && child_mem.write_u32(child_tid, pid).is_err() {
            self.table.reap(pid);
            return Intercept::Done(Err(host::EFAULT));
        }

        self.procs.push(Process {
            pid,
            syscalls: child_syscalls,
            mem: child_mem,
            started_ns: signal::monotonic_ns(),
        });
        // A tracer that selected one of the TRACE* options observes the new child, and the
        // child itself is automatically traced and starts with a SIGSTOP stop, like the kernel
        // does for a fork/vfork/clone under ptrace.
        let mut parent_event = None;
        if let Some(parent) = self.ptrace.get(parent_pid).copied() {
            // The kernel selects the event by the fork flavour, not by the bookkeeping flags
            // (glibc's fork adds CLONE_CHILD_SETTID/CLEARTID): vfork reports VFORK and every
            // other process-creating clone reports FORK. TRACECLONE would need CLONE_THREAD,
            // which this process model does not create.
            let (event, wanted) = if vfork {
                (ptrace::event::VFORK, ptrace::option::TRACEVFORK)
            } else {
                (ptrace::event::FORK, ptrace::option::TRACEFORK)
            };
            if parent.opted(wanted) {
                self.ptrace.insert_with(pid, parent.tracer, parent.options);
                self.table.set_traced(pid, true);
                let child_index = self.procs.len() - 1;
                self.ptrace_stop_process(child_index, signal::SIGSTOP);
                parent_event = Some(CloneEvent {
                    parent: parent_pid,
                    child: pid,
                    event,
                });
            }
        }
        if vfork {
            // vfork is a fork whose parent is suspended until the child execs or exits.
            let wait = WaitChild {
                spec: pid as i32,
                options: 0,
                kind: WaitKind::Vfork,
            };
            self.procs[self.current]
                .syscalls
                .process
                .threads
                .block_current_child(wait);
            if let Some(event) = parent_event {
                let signo = ptrace::event_stop(event.event);
                self.ptrace_stop_current_event(signo, u64::from(event.child));
            }
            Intercept::Block
        } else {
            self.clone_event = parent_event;
            Intercept::Done(Ok(u64::from(pid)))
        }
    }

    /// Load a new image into the calling process (execve).
    fn exec(&mut self, path_addr: u64, argv_addr: u64, envp_addr: u64) -> Intercept {
        let sysroot = self.procs[self.current].syscalls.process.sysroot.clone();
        let (path, argv, env) = {
            let proc = &self.procs[self.current];
            // Rootfs mode keeps the guest path; load_exec_image resolves it inside the root.
            let path = if proc.syscalls.process.rootfs.is_some() {
                proc.syscalls.exec_guest_path(&proc.mem, path_addr)
            } else {
                proc.syscalls.path_at(&proc.mem, path_addr)
            };
            let path = match path {
                Ok(path) => path,
                Err(errno) => return Intercept::Done(Err(errno)),
            };
            let argv = match read_string_array(&proc.mem, argv_addr) {
                Ok(argv) => argv,
                Err(errno) => return Intercept::Done(Err(errno)),
            };
            let env = match read_string_array(&proc.mem, envp_addr) {
                Ok(env) => env,
                Err(errno) => return Intercept::Done(Err(errno)),
            };
            (path, argv, env)
        };
        let guest_path = Path::new(OsStr::from_bytes(&path)).to_path_buf();
        let mut argv = argv;
        if argv.is_empty() {
            argv.push(String::from_utf8_lossy(&path).into_owned());
        }
        let (image, image_path) = match self.load_exec_image(&guest_path, &argv, &env, 0, sysroot) {
            Ok(loaded) => loaded,
            Err(errno) => return Intercept::Done(Err(errno)),
        };
        let LoadedImage {
            mem,
            state,
            phdr,
            phentsize,
            phnum,
            base,
            auxv,
            ..
        } = image;
        let cur = self.current;
        let old = std::mem::replace(&mut self.procs[cur].mem, mem);
        drop(old);
        self.procs[cur].syscalls.fds.close_cloexec();
        let sp = state.sp;
        self.procs[cur].syscalls.process.exec_reset(state, &path);
        // /proc/self/exe names the image actually loaded: the interpreter for a #! script.
        // In rootfs mode the path is already the canonical guest path; resolving it on the host
        // would name a host file.
        let image_bytes = image_path.as_os_str().as_bytes();
        self.procs[cur].syscalls.process.exe_path =
            Some(if self.procs[cur].syscalls.process.rootfs.is_some() {
                image_bytes.to_vec()
            } else {
                absolute_image_path(image_bytes)
            });
        self.procs[cur].syscalls.process.argv =
            argv.iter().map(|arg| arg.as_bytes().to_vec()).collect();
        let bounds = crate::procfs::initial_stack_bounds(&self.procs[cur].mem, sp);
        let exe = self.procs[cur]
            .syscalls
            .process
            .exe_path
            .clone()
            .unwrap_or_default();
        let auxv = crate::coredump::read_auxv(&self.procs[cur].mem, auxv);
        let image_mappings = crate::coredump::image_mappings(
            &self.procs[cur].mem,
            phdr,
            phentsize,
            phnum,
            base,
            &exe,
        );
        let process = &mut self.procs[cur].syscalls.process;
        process.arg_start = bounds.arg_start;
        process.arg_end = bounds.arg_end;
        process.env_start = bounds.env_start;
        process.env_end = bounds.env_end;
        process.auxv = auxv;
        process.image_mappings = image_mappings;
        self.procs[cur].started_ns = signal::monotonic_ns();
        // exec_reset may have reset or preserved the SVE vector length; take the CPU it
        // installed rather than the loader's default state.
        self.state = self.procs[cur].syscalls.process.threads.current_cpu();
        let pid = self.procs[cur].pid;
        self.table.mark_exec(pid);
        // Hardware debug registers are per-thread architectural state, and exec resets them;
        // a tracer re-inserts its breakpoints after the exec event.
        if let Some(tracee) = self.ptrace.get_mut(pid) {
            tracee.breakpoints = [ptrace::DbgReg::default(); ptrace::HWDEBUG_REG_SLOTS];
            tracee.watchpoints = [ptrace::DbgReg::default(); ptrace::HWDEBUG_REG_SLOTS];
            tracee.suppress_hw = false;
        }
        self.wake_vfork(pid);
        // A traced process stops on exec after the new image is installed; the runner turns
        // this into SIGTRAP once the execve result has been written.
        if self.table.is_traced(pid) {
            self.exec_stop_pending = true;
        }
        Intercept::Done(Ok(0))
    }

    /// Resolve and load the image for execve, following a #! interpreter.
    ///
    /// Linux's script handler parses the first line, splits it into the interpreter path and
    /// one optional argument (which may contain spaces), and execs the interpreter with
    /// argv = [interpreter, optional-argument?, script-path, original argv[1..]]. A script whose
    /// interpreter is itself a script recurses, up to four levels, after which ELOOP is
    /// reported. The interpreter is resolved through the same sysroot overlay as the script.
    fn load_exec_image(
        &self,
        guest_path: &Path,
        argv: &[String],
        env: &[String],
        depth: u32,
        sysroot: Option<PathBuf>,
    ) -> Result<(LoadedImage<S>, PathBuf), i32> {
        let syscalls = &self.procs[self.current].syscalls;
        let host_path = match syscalls.rootfs_host_path(guest_path.as_os_str().as_bytes()) {
            Some(resolved) => PathBuf::from(OsStr::from_bytes(&resolved?)),
            None => exec_host_path(guest_path, sysroot.as_deref())?,
        };
        let bytes = crate::FileBytes::read(&host_path).map_err(|error| io_errno(&error))?;
        if bytes.starts_with(b"#!") {
            if depth >= MAX_SCRIPT_DEPTH {
                return Err(host::ELOOP);
            }
            let (interp, argument) = parse_shebang(&bytes).ok_or(host::ENOEXEC)?;
            let interp_path = Path::new(OsStr::from_bytes(&interp)).to_path_buf();
            let mut interp_argv = Vec::with_capacity(argv.len() + 2);
            interp_argv.push(String::from_utf8_lossy(&interp).into_owned());
            if let Some(argument) = argument {
                interp_argv.push(String::from_utf8_lossy(&argument).into_owned());
            }
            interp_argv.push(guest_path.to_string_lossy().into_owned());
            if argv.len() > 1 {
                interp_argv.extend_from_slice(&argv[1..]);
            }
            return self.load_exec_image(&interp_path, &interp_argv, env, depth + 1, sysroot);
        }
        let Some(space) = S::exec_space() else {
            return Err(host::ENOSYS);
        };
        let config = LoadConfig {
            persona: self.persona,
            sysroot,
            mode: self.exec_config.mode,
            main_path: Some(host_path.clone()),
            sve_vl_bits: None,
        };
        let image = crate::loader::load_elf_into(space, &bytes, argv, env, &config)
            .map_err(|error| exec_errno(&error))?;
        // In rootfs mode report the canonical guest path (symlinks resolved), as Linux does.
        let shown = self.procs[self.current]
            .syscalls
            .process
            .rootfs
            .as_ref()
            .and_then(|rootfs| rootfs.to_guest(host_path.as_os_str().as_bytes()))
            .map(|guest| PathBuf::from(OsStr::from_bytes(&guest)))
            .unwrap_or_else(|| guest_path.to_path_buf());
        Ok((image, shown))
    }

    /// execveat: only the AT_FDCWD form and a pathname argument are supported.
    fn intercept_execveat(&mut self, args: [u64; 6]) -> Option<Intercept> {
        let dirfd = args[0] as i32;
        let flags = args[4] as i32;
        if dirfd != host::AT_FDCWD {
            return Some(Intercept::Done(Err(host::EINVAL)));
        }
        if flags & !AT_EMPTY_PATH != 0 {
            return Some(Intercept::Done(Err(host::EINVAL)));
        }
        Some(self.exec(args[1], args[2], args[3]))
    }

    /// ptrace(2): the tracer-side operations.
    ///
    /// Only a guest process may trace its own children in this model. Attaching to an unrelated
    /// process would require the kernel's cross-process permission checks and a reparenting
    /// rule for wait4, neither of which this cooperative machine has.
    fn ptrace_call(&mut self, args: [u64; 6]) -> Intercept {
        let request = args[0];
        let pid = args[1] as i32;
        let addr = args[2];
        let data = args[3];
        match request {
            ptrace::request::TRACEME => {
                let current = self.current;
                let tracee = self.procs[current].pid;
                if self.ptrace.is_traced(tracee) {
                    return Intercept::Done(Err(host::EPERM));
                }
                let tracer = self.procs[current].syscalls.process.ppid;
                self.ptrace.insert(tracee, tracer);
                self.table.set_traced(tracee, true);
                Intercept::Done(Ok(0))
            }
            ptrace::request::ATTACH => {
                let tracer = self.procs[self.current].pid;
                if pid <= 0 {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let target = pid as u32;
                let Some(index) = self.procs.iter().position(|proc| proc.pid == target) else {
                    return Intercept::Done(Err(host::ESRCH));
                };
                if index == self.current || self.table.is_traced(target) {
                    return Intercept::Done(Err(host::EPERM));
                }
                let Some(record) = self.table.get(target) else {
                    return Intercept::Done(Err(host::ESRCH));
                };
                if record.status.is_exited() {
                    return Intercept::Done(Err(host::ESRCH));
                }
                if record.ppid != tracer {
                    return Intercept::Done(Err(host::EPERM));
                }
                self.ptrace.insert(target, tracer);
                self.table.set_traced(target, true);
                self.ptrace_stop_process(index, signal::SIGSTOP);
                Intercept::Done(Ok(0))
            }
            ptrace::request::DETACH => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let target = self.procs[index].pid;
                match self.ptrace_inject(index, data as i32) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.ptrace.remove(target);
                        self.table.set_traced(target, false);
                        return Intercept::Done(Ok(0));
                    }
                    Err(errno) => return Intercept::Done(Err(errno)),
                }
                self.ptrace.remove(target);
                self.table.set_traced(target, false);
                self.ptrace_resume(index, ResumeMode::Continue);
                Intercept::Done(Ok(0))
            }
            ptrace::request::CONT | ptrace::request::SINGLESTEP | ptrace::request::SYSCALL => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                match self.ptrace_inject(index, data as i32) {
                    Ok(true) => {}
                    Ok(false) => return Intercept::Done(Ok(0)),
                    Err(errno) => return Intercept::Done(Err(errno)),
                }
                let mode = match request {
                    ptrace::request::SINGLESTEP => ResumeMode::SingleStep,
                    ptrace::request::SYSCALL => ResumeMode::Syscall,
                    _ => ResumeMode::Continue,
                };
                self.ptrace_resume(index, mode);
                Intercept::Done(Ok(0))
            }
            ptrace::request::KILL => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                let tracer = self.procs[self.current].pid;
                let uid = self.procs[self.current].syscalls.process.uid;
                self.procs[index]
                    .syscalls
                    .process
                    .queue_process_signal(SigInfo::user(signal::SIGKILL, tracer, uid));
                if self.table.is_stopped(self.procs[index].pid) {
                    self.ptrace_resume(index, ResumeMode::Continue);
                }
                Intercept::Done(Ok(0))
            }
            ptrace::request::SETOPTIONS => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let options = data as u32;
                if options & !ptrace::option::SUPPORTED != 0 {
                    return Intercept::Done(Err(host::EINVAL));
                }
                let target = self.procs[index].pid;
                if let Some(tracee) = self.ptrace.get_mut(target) {
                    tracee.options = options;
                }
                Intercept::Done(Ok(0))
            }
            ptrace::request::GETOPTIONS => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let options = self
                    .ptrace
                    .get(self.procs[index].pid)
                    .map_or(0, |tracee| tracee.options);
                if data == 0 {
                    return Intercept::Done(Err(host::EFAULT));
                }
                match self.procs[self.current]
                    .mem
                    .write(data, &options.to_le_bytes())
                {
                    Ok(()) => Intercept::Done(Ok(0)),
                    Err(_) => Intercept::Done(Err(host::EFAULT)),
                }
            }
            ptrace::request::GETEVENTMSG => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let message = match self.ptrace.get(self.procs[index].pid) {
                    Some(tracee) if tracee.event_set => tracee.event,
                    _ => return Intercept::Done(Err(host::EINVAL)),
                };
                if data == 0 {
                    return Intercept::Done(Err(host::EFAULT));
                }
                match self.procs[self.current]
                    .mem
                    .write(data, &message.to_le_bytes())
                {
                    Ok(()) => Intercept::Done(Ok(0)),
                    Err(_) => Intercept::Done(Err(host::EFAULT)),
                }
            }
            ptrace::request::GETSIGINFO => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let info = match self.ptrace.get(self.procs[index].pid) {
                    Some(tracee) => match tracee.siginfo {
                        Some(info) => info,
                        None => return Intercept::Done(Err(host::EINVAL)),
                    },
                    None => return Intercept::Done(Err(host::ESRCH)),
                };
                let bytes = ptrace::encode_siginfo(&info);
                match self.procs[self.current].mem.write(addr, &bytes) {
                    Ok(()) => Intercept::Done(Ok(0)),
                    Err(_) => Intercept::Done(Err(host::EFAULT)),
                }
            }
            ptrace::request::SETSIGINFO => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let target = self.procs[index].pid;
                if self
                    .ptrace
                    .get(target)
                    .is_none_or(|tracee| tracee.pending_signal.is_none())
                {
                    return Intercept::Done(Err(host::EINVAL));
                }
                let mut bytes = [0u8; ptrace::SIGINFO_SIZE];
                if self.procs[self.current].mem.read(addr, &mut bytes).is_err() {
                    return Intercept::Done(Err(host::EFAULT));
                }
                let Some(mut info) = ptrace::decode_siginfo(&bytes) else {
                    return Intercept::Done(Err(host::EINVAL));
                };
                // The delivered signal number always comes from the PTRACE_CONT argument, so the
                // number in the siginfo only has to keep the shape the tracer wrote.
                if let Some(tracee) = self.ptrace.get_mut(target) {
                    if let Some(pending) = tracee.pending_signal.as_mut() {
                        info.signo = pending.signo;
                    }
                    tracee.pending_signal = Some(info);
                    tracee.siginfo = Some(info);
                }
                Intercept::Done(Ok(0))
            }
            ptrace::request::GETREGS => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let bytes = ptrace::encode_user_regs(&self.ptrace_cpu(index));
                match self.procs[self.current].mem.write(addr, &bytes) {
                    Ok(()) => Intercept::Done(Ok(0)),
                    Err(_) => Intercept::Done(Err(host::EIO)),
                }
            }
            ptrace::request::SETREGS => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                let mut bytes = [0u8; ptrace::USER_PT_REGS_SIZE];
                if self.procs[self.current].mem.read(addr, &mut bytes).is_err() {
                    return Intercept::Done(Err(host::EIO));
                }
                let mut cpu = self.ptrace_cpu(index);
                if !ptrace::decode_user_regs(&mut cpu, &bytes) {
                    return Intercept::Done(Err(host::EINVAL));
                }
                self.ptrace_set_cpu(index, cpu);
                Intercept::Done(Ok(0))
            }
            ptrace::request::GETREGSET | ptrace::request::SETREGSET => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                // For GETREGSET/SETREGSET the kernel reads the note in addr and the iovec in
                // data; the generic requests put the user pointer in addr.
                self.ptrace_regset(request, index, data, addr as i32)
            }
            ptrace::request::PEEKTEXT | ptrace::request::PEEKDATA => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                // arm64 uses generic_ptrace_peekdata: the word is copied to the data pointer
                // and the syscall returns zero. glibc's ptrace wrapper relies on that layout.
                let value = match self.procs[index].mem.read_u64(addr) {
                    Ok(value) => value,
                    Err(_) => return Intercept::Done(Err(host::EIO)),
                };
                if data == 0 {
                    return Intercept::Done(Err(host::EIO));
                }
                match self.procs[self.current].mem.write_u64(data, value) {
                    Ok(()) => Intercept::Done(Ok(0)),
                    Err(_) => Intercept::Done(Err(host::EIO)),
                }
            }
            ptrace::request::POKEDATA => {
                let index = match self.ptrace_tracee_index(pid) {
                    Ok(index) => index,
                    Err(errno) => return Intercept::Done(Err(errno)),
                };
                if !self.table.is_stopped(self.procs[index].pid) {
                    return Intercept::Done(Err(host::ESRCH));
                }
                match self.procs[index].mem.write_u64(addr, data) {
                    Ok(()) => Intercept::Done(Ok(0)),
                    Err(_) => Intercept::Done(Err(host::EIO)),
                }
            }
            _ => Intercept::Done(Err(host::EINVAL)),
        }
    }

    /// Resolve the tracee named by a ptrace pid, checking that the caller is its tracer.
    fn ptrace_tracee_index(&self, pid: i32) -> Result<usize, i32> {
        if pid <= 0 {
            return Err(host::ESRCH);
        }
        let target = pid as u32;
        let tracer = self.procs[self.current].pid;
        match self.ptrace.get(target) {
            Some(tracee) if tracee.tracer == tracer => {}
            _ => return Err(host::ESRCH),
        }
        self.procs
            .iter()
            .position(|proc| proc.pid == target)
            .ok_or(host::ESRCH)
    }

    /// The stopped tracee's architectural state.
    fn ptrace_cpu(&self, index: usize) -> CpuState {
        if index == self.current {
            self.state
        } else {
            self.procs[index].syscalls.process.threads.current_cpu()
        }
    }

    /// Replace the stopped tracee's architectural state.
    fn ptrace_set_cpu(&mut self, index: usize, cpu: CpuState) {
        if index == self.current {
            self.state = cpu;
        } else {
            self.procs[index]
                .syscalls
                .process
                .threads
                .set_current_cpu(cpu);
        }
    }

    /// Give the tracee the signal a PTRACE_CONT/DETACH/SINGLESTEP/SYSCALL carried.
    ///
    /// A signal-delivery-stop is resolved here: zero suppresses the queued signal, a non-zero
    /// number delivers it (with the siginfo the tracer may have replaced through
    /// PTRACE_SETSIGINFO), and an ordinary signal is delivered with an SI_USER siginfo. Returns
    /// whether the tracee is still alive afterwards; a default-action signal can end it.
    fn ptrace_inject(&mut self, index: usize, signo: i32) -> Result<bool, i32> {
        let pid = self.procs[index].pid;
        if signo == 0 {
            if let Some(tracee) = self.ptrace.get_mut(pid) {
                tracee.pending_signal = None;
                tracee.siginfo = None;
            }
            return Ok(true);
        }
        if !(1..=signal::NSIG as i32).contains(&signo) {
            return Err(host::EINVAL);
        }
        let tracer = self.procs[self.current].pid;
        let uid = self.procs[self.current].syscalls.process.uid;
        let pending = self
            .ptrace
            .get_mut(pid)
            .and_then(|tracee| tracee.pending_signal.take());
        let mut info = pending.unwrap_or_else(|| SigInfo::user(signo, tracer, uid));
        info.signo = signo;
        Ok(self.ptrace_apply_signal(index, info))
    }

    /// Deliver one signal to a stopped tracee's saved architectural state.
    fn ptrace_apply_signal(&mut self, index: usize, info: SigInfo) -> bool {
        let mut cpu = self.ptrace_cpu(index);
        let action = {
            let Machine { procs, .. } = self;
            let proc = &mut procs[index];
            proc.syscalls
                .deliver_injected(&mut proc.mem, &mut cpu, info)
        };
        match action {
            SignalAction::Continue => {
                self.ptrace_set_cpu(index, cpu);
                true
            }
            SignalAction::Terminate(signo) => {
                self.finish_process_at(index, ExitStatus::signaled(signo));
                false
            }
        }
    }

    /// Put one process into a ptrace stop and report it to its tracer.
    fn ptrace_stop_process(&mut self, index: usize, signo: i32) {
        self.ptrace_stop_process_with(index, signo, None, None);
    }

    /// Put one process into a ptrace stop, recording the siginfo or event message it reports.
    fn ptrace_stop_process_with(
        &mut self,
        index: usize,
        signo: i32,
        siginfo: Option<SigInfo>,
        event: Option<u64>,
    ) {
        if index == self.current {
            self.save_current();
        }
        let pid = self.procs[index].pid;
        if !self.table.mark_ptrace_stopped(pid, signo) {
            return;
        }
        self.procs[index].syscalls.process.save_live_thread();
        self.procs[index]
            .syscalls
            .process
            .threads
            .stop_runnable(signo);
        if let Some(tracee) = self.ptrace.get_mut(pid) {
            tracee.mode = ResumeMode::Stopped;
            tracee.siginfo = siginfo;
            tracee.event = event.unwrap_or(0);
            tracee.event_set = event.is_some();
        }
        self.notify_job_change(pid, signo, process::CLD_TRAPPED);
        if index == self.current {
            self.running = false;
            self.quantum = 0;
        }
    }

    /// Stop the running process for its tracer.
    fn ptrace_stop_current(&mut self, signo: i32) {
        self.ptrace_stop_process(self.current, signo);
    }

    /// Stop the running process with a PTRACE_EVENT_* stop and its event message.
    fn ptrace_stop_current_event(&mut self, signo: i32, message: u64) {
        self.ptrace_stop_process_with(self.current, signo, None, Some(message));
    }

    /// Stop the running process at a signal-delivery-stop.
    fn ptrace_stop_current_signal(&mut self, info: SigInfo) {
        self.ptrace_stop_process_with(self.current, info.signo, Some(info), None);
    }

    /// Report a hardware breakpoint or watchpoint as SIGTRAP/TRAP_HWBKPT.
    ///
    /// addr is the executed instruction for a breakpoint and the faulting data address for a
    /// watchpoint, which is what the kernel puts in si_addr. breakpoint marks the stop as one
    /// the next CONT has to step over with the debug registers disabled.
    fn ptrace_hw_stop(&mut self, addr: u64, breakpoint: bool) {
        let pid = self.procs[self.current].pid;
        let info = SigInfo::fault(signal::SIGTRAP, TRAP_HWBKPT, addr);
        self.ptrace_stop_current_signal(info);
        if breakpoint
            && let Some(tracee) = self.ptrace.get_mut(pid)
            && tracee.mode == ResumeMode::Stopped
        {
            tracee.suppress_hw = true;
        }
    }

    /// Stop the running tracee at a syscall exit.
    ///
    /// force stops the exit that belongs to a syscall reported at entry; otherwise only a
    /// blocking syscall that just resumed has an exit stop waiting.
    fn ptrace_syscall_exit_stop(&mut self, force: bool) {
        if !self.running {
            return;
        }
        let pid = self.procs[self.current].pid;
        let signo = {
            let Some(tracee) = self.ptrace.get_mut(pid) else {
                return;
            };
            if tracee.mode == ResumeMode::Stopped {
                return;
            }
            if force {
                if tracee.mode != ResumeMode::Syscall {
                    return;
                }
            } else if !tracee.syscall_exit {
                return;
            }
            tracee.syscall_exit = false;
            if tracee.opted(ptrace::option::TRACESYSGOOD) {
                ptrace::SYSCALL_STOP
            } else {
                signal::SIGTRAP
            }
        };
        self.ptrace_stop_current(signo);
    }

    /// Remember how a syscall that was reported at entry ended up blocking.
    ///
    /// A Retry re-executes the svc, so the next trap must not report the entry a second time.
    /// Every other block (futex, sleep, child wait, vfork) resumes after the svc, so the exit
    /// stop is owed once the result is applied.
    fn ptrace_note_syscall_reschedule(&mut self) {
        let pid = self.procs[self.current].pid;
        let current = self.procs[self.current]
            .syscalls
            .process
            .threads
            .current_index();
        let retry = matches!(
            self.procs[self.current]
                .syscalls
                .process
                .threads
                .thread(current)
                .status,
            ThreadStatus::Retry
        );
        if let Some(tracee) = self.ptrace.get_mut(pid)
            && tracee.mode == ResumeMode::Syscall
        {
            if retry {
                tracee.retry_entry = true;
            } else {
                tracee.syscall_exit = true;
            }
        }
    }

    /// Report a PTRACE_EVENT_SECCOMP stop when the tracee's tracer asked for one.
    fn ptrace_seccomp_stop(&mut self, data: i32) -> bool {
        let pid = self.procs[self.current].pid;
        let Some(tracee) = self.ptrace.get(pid) else {
            return false;
        };
        if !tracee.opted(ptrace::option::TRACESECCOMP) {
            return false;
        }
        let signo = ptrace::event_stop(ptrace::event::SECCOMP);
        self.ptrace_stop_current_event(signo, data as u32 as u64);
        true
    }

    /// Resume a stopped tracee with the requested stop mode.
    fn ptrace_resume(&mut self, index: usize, mode: ResumeMode) {
        let pid = self.procs[index].pid;
        if !self.table.resume_ptrace(pid) {
            return;
        }
        self.procs[index].syscalls.process.threads.resume_stopped();
        if let Some(tracee) = self.ptrace.get_mut(pid) {
            tracee.mode = mode;
            tracee.siginfo = None;
            tracee.event = 0;
            tracee.event_set = false;
        }
    }

    /// Stop a tracee at syscall entry, before the syscall executes.
    ///
    /// The PC has already been advanced past the svc, so the number and arguments are saved in
    /// pending_syscall and executed directly when the tracer resumes the process. A retry of an
    /// already-reported entry is let through and flagged for the exit stop instead.
    fn ptrace_syscall_entry(&mut self, number: u64, args: [u64; 6]) -> bool {
        let pid = self.procs[self.current].pid;
        let Some(tracee) = self.ptrace.get(pid) else {
            return false;
        };
        if tracee.retry_entry {
            if let Some(tracee) = self.ptrace.get_mut(pid) {
                tracee.retry_entry = false;
            }
            self.ptrace_retry_dispatch = true;
            return false;
        }
        if tracee.mode != ResumeMode::Syscall || self.pending_syscall.is_some() {
            return false;
        }
        let signo = if tracee.opted(ptrace::option::TRACESYSGOOD) {
            ptrace::SYSCALL_STOP
        } else {
            signal::SIGTRAP
        };
        self.pending_syscall = Some(PendingSyscall {
            pid,
            number,
            args,
            seccomp_reported: false,
        });
        self.ptrace_stop_current(signo);
        true
    }

    /// Stop the running process after one instruction when a tracer asked for a single step.
    fn ptrace_step_stop(&mut self) {
        if !self.running {
            return;
        }
        let pid = self.procs[self.current].pid;
        if self
            .ptrace
            .get(pid)
            .is_some_and(|tracee| tracee.mode == ResumeMode::SingleStep)
        {
            self.ptrace_stop_current(signal::SIGTRAP);
        }
    }

    /// Execute a syscall that was already reported at entry.
    fn execute_pending_syscall(&mut self) -> Result<(), UserError> {
        let Some(pending) = self.pending_syscall.take() else {
            return Ok(());
        };
        if pending.pid != self.procs[self.current].pid {
            self.pending_syscall = Some(pending);
            return Ok(());
        }
        let traced = crate::strace::enter(
            pending.pid,
            pending.number,
            pending.args,
            &self.procs[self.current].mem,
        );
        let exit_stop = self
            .ptrace
            .get(pending.pid)
            .is_some_and(|tracee| tracee.mode == ResumeMode::Syscall);
        let disposition =
            self.dispatch_inner(pending.number, pending.args, pending.seccomp_reported);
        if traced.is_some()
            && let Some(proc) = self.procs.get(self.current)
        {
            let mem = &proc.mem;
            match disposition {
                Disposition::Continue => crate::strace::exit_raw(traced, self.state.x[0], mem),
                Disposition::Reschedule => crate::strace::exit_unknown(traced, mem),
            }
        }
        match disposition {
            Disposition::Continue => {
                if exit_stop {
                    self.ptrace_syscall_exit_stop(true);
                } else if self.running {
                    self.ptrace_step_stop();
                }
                self.checkpoint();
            }
            Disposition::Reschedule => {
                if exit_stop {
                    self.ptrace_note_syscall_reschedule();
                }
                self.quantum = 0;
                if self.exit.is_none() {
                    self.schedule()?;
                }
            }
        }
        Ok(())
    }

    /// Read or write a register set through the tracer's iovec.
    fn ptrace_regset(
        &mut self,
        request: u64,
        index: usize,
        iov_addr: u64,
        which: i32,
    ) -> Intercept {
        let current = self.current;
        let base = match self.procs[current].mem.read_u64(iov_addr) {
            Ok(value) => value,
            Err(_) => return Intercept::Done(Err(host::EFAULT)),
        };
        let len = match self.procs[current].mem.read_u64(iov_addr + 8) {
            Ok(value) => value,
            Err(_) => return Intercept::Done(Err(host::EFAULT)),
        };
        let note_type = which as u64;
        if matches!(
            note_type,
            ptrace::note::NT_ARM_HW_BREAK | ptrace::note::NT_ARM_HW_WATCH
        ) {
            return self.ptrace_hwdebug_regset(request, index, iov_addr, base, len, note_type);
        }
        let cpu = self.ptrace_cpu(index);
        let bytes: Vec<u8> = match which as u64 {
            ptrace::note::NT_PRSTATUS => ptrace::encode_user_regs(&cpu).to_vec(),
            ptrace::note::NT_PRFPREG => ptrace::encode_fpsimd(&cpu).to_vec(),
            _ => return Intercept::Done(Err(host::EINVAL)),
        };
        if request == ptrace::request::GETREGSET {
            if len < bytes.len() as u64 {
                return Intercept::Done(Err(host::EINVAL));
            }
            if self.procs[current].mem.write(base, &bytes).is_err() {
                return Intercept::Done(Err(host::EFAULT));
            }
            let written = bytes.len() as u64;
            if self.procs[current]
                .mem
                .write_u64(iov_addr + 8, written)
                .is_err()
            {
                return Intercept::Done(Err(host::EFAULT));
            }
            return Intercept::Done(Ok(0));
        }
        if len < bytes.len() as u64 {
            return Intercept::Done(Err(host::EINVAL));
        }
        let mut image = bytes;
        if self.procs[current].mem.read(base, &mut image).is_err() {
            return Intercept::Done(Err(host::EFAULT));
        }
        let mut cpu = self.ptrace_cpu(index);
        let ok = match which as u64 {
            ptrace::note::NT_PRSTATUS => ptrace::decode_user_regs(&mut cpu, &image),
            ptrace::note::NT_PRFPREG => ptrace::decode_fpsimd(&mut cpu, &image),
            _ => false,
        };
        if !ok {
            return Intercept::Done(Err(host::EINVAL));
        }
        self.ptrace_set_cpu(index, cpu);
        let written = image.len() as u64;
        let _ = self.procs[current].mem.write_u64(iov_addr + 8, written);
        Intercept::Done(Ok(0))
    }

    /// Read or write NT_ARM_HW_BREAK/NT_ARM_HW_WATCH through struct user_hwdebug_state.
    ///
    /// The iovec is the ordinary one PTRACE_GETREGSET/SETREGSET uses. GET reports all 16 UAPI
    /// slots but advertises only the usable ones in dbg_info, so a tracer that sizes its request
    /// from the note sees the same 4 breakpoints and 2 watchpoints the hardware implements. SET
    /// accepts a short image the way the kernel does and updates only the complete pairs it
    /// carries; an enabled pair beyond the usable slots is refused with ENOSPC, and a control
    /// word that is not a valid arm64 breakpoint/watchpoint with EINVAL.
    fn ptrace_hwdebug_regset(
        &mut self,
        request: u64,
        index: usize,
        iov_addr: u64,
        base: u64,
        len: u64,
        note_type: u64,
    ) -> Intercept {
        let pid = self.procs[index].pid;
        let Some(tracee) = self.ptrace.get(pid) else {
            return Intercept::Done(Err(host::ESRCH));
        };
        let is_break = note_type == ptrace::note::NT_ARM_HW_BREAK;
        let capacity = if is_break {
            ptrace::ARM_MAX_BRP
        } else {
            ptrace::ARM_MAX_WRP
        };
        let mut regs = if is_break {
            tracee.breakpoints
        } else {
            tracee.watchpoints
        };
        if request == ptrace::request::GETREGSET {
            let bytes = ptrace::encode_hwdebug_state(&regs, capacity);
            let copy = (len as usize).min(bytes.len());
            let current = self.current;
            if copy > 0 && self.procs[current].mem.write(base, &bytes[..copy]).is_err() {
                return Intercept::Done(Err(host::EFAULT));
            }
            if self.procs[current]
                .mem
                .write_u64(iov_addr + 8, copy as u64)
                .is_err()
            {
                return Intercept::Done(Err(host::EFAULT));
            }
            return Intercept::Done(Ok(0));
        }
        if len < 8 {
            return Intercept::Done(Err(host::EINVAL));
        }
        let pairs = (((len - 8) / 16) as usize).min(ptrace::HWDEBUG_REG_SLOTS);
        let total = 8 + pairs * 16;
        let mut bytes = [0u8; ptrace::USER_HWDEBUG_STATE_SIZE];
        let current = self.current;
        if self.procs[current]
            .mem
            .read(base, &mut bytes[..total])
            .is_err()
        {
            return Intercept::Done(Err(host::EFAULT));
        }
        let Some((provided, count)) = ptrace::decode_hwdebug_state(&bytes[..total]) else {
            return Intercept::Done(Err(host::EINVAL));
        };
        for (slot, reg) in provided.iter().enumerate().take(count) {
            if slot >= capacity {
                if reg.enabled() {
                    return Intercept::Done(Err(host::ENOSPC));
                }
                regs[slot] = *reg;
            } else {
                match ptrace::normalize_hwdebug_reg(note_type, *reg) {
                    Some(normalized) => regs[slot] = normalized,
                    None => return Intercept::Done(Err(host::EINVAL)),
                }
            }
        }
        let Some(tracee) = self.ptrace.get_mut(pid) else {
            return Intercept::Done(Err(host::ESRCH));
        };
        if is_break {
            tracee.breakpoints = regs;
        } else {
            tracee.watchpoints = regs;
        }
        Intercept::Done(Ok(0))
    }

    /// wait4: reap one exited child, or block the calling thread until one exits.
    fn wait4(&mut self, spec: i32, status_addr: u64, options: i32, rusage_addr: u64) -> Intercept {
        // A stop or continue queued by another process is applied before the table is examined,
        // so a `WUNTRACED`/`WCONTINUED` wait observes it immediately.
        self.service_job_control();
        let parent = self.procs[self.current].pid;
        let reap = options & process::wait::WNOWAIT == 0;
        let tracees = self.ptrace.tracees_of(parent);
        match self
            .table
            .wait_tracing(parent, spec, options, reap, &tracees)
        {
            Ok(WaitOutcome::Reaped(child)) => {
                self.write_wait(
                    child,
                    WaitKind::Wait4 {
                        status_addr,
                        rusage_addr,
                    },
                );
                Intercept::Done(Ok(u64::from(child.pid)))
            }
            Ok(WaitOutcome::WouldBlock) => {
                if options & process::wait::WNOHANG != 0 {
                    return Intercept::Done(Ok(0));
                }
                let wait = WaitChild {
                    spec,
                    options,
                    kind: WaitKind::Wait4 {
                        status_addr,
                        rusage_addr,
                    },
                };
                self.procs[self.current]
                    .syscalls
                    .process
                    .threads
                    .block_current_child(wait);
                Intercept::Block
            }
            Err(errno) => Intercept::Done(Err(errno)),
        }
    }

    /// waitid: the same bookkeeping as wait4, reported through a siginfo_t.
    fn waitid(
        &mut self,
        idtype: i32,
        id: i32,
        infop: u64,
        options: i32,
        rusage_addr: u64,
    ) -> Intercept {
        if infop == 0 {
            return Intercept::Done(Err(host::EFAULT));
        }
        let spec = match idtype {
            process::idtype::P_ALL => -1,
            process::idtype::P_PID => id,
            process::idtype::P_PGID => {
                if id < 0 {
                    return Intercept::Done(Err(host::EINVAL));
                }
                // waitid(P_PGID, 0, ...) waits for the caller's own process group.
                if id == 0 { 0 } else { -id }
            }
            process::idtype::P_PIDFD => return Intercept::Done(Err(host::EINVAL)),
            _ => return Intercept::Done(Err(host::EINVAL)),
        };
        if options & (process::wait::WEXITED | process::wait::WUNTRACED | process::wait::WCONTINUED)
            == 0
        {
            return Intercept::Done(Err(host::EINVAL));
        }
        self.service_job_control();
        let parent = self.procs[self.current].pid;
        let reap = options & process::wait::WNOWAIT == 0;
        let tracees = self.ptrace.tracees_of(parent);
        match self
            .table
            .wait_tracing(parent, spec, options, reap, &tracees)
        {
            Ok(WaitOutcome::Reaped(child)) => {
                self.write_wait(child, WaitKind::WaitId { infop, rusage_addr });
                Intercept::Done(Ok(0))
            }
            Ok(WaitOutcome::WouldBlock) => {
                if options & process::wait::WNOHANG != 0 {
                    // No child changed state: the kernel still reports success with a zeroed
                    // siginfo, which is how a polling caller detects "nothing yet".
                    let _ = self.procs[self.current].mem.write(infop, &[0u8; 128]);
                    return Intercept::Done(Ok(0));
                }
                let wait = WaitChild {
                    spec,
                    options,
                    kind: WaitKind::WaitId { infop, rusage_addr },
                };
                self.procs[self.current]
                    .syscalls
                    .process
                    .threads
                    .block_current_child(wait);
                Intercept::Block
            }
            Err(errno) => Intercept::Done(Err(errno)),
        }
    }

    /// kill(2): a single process, or a process group/session-style broadcast.
    ///
    /// The caller's own positive pid stays on the normal syscall path, which knows about
    /// thread ids and the calling thread group. Every other form is resolved here:
    ///
    /// * pid > 0 names one process;
    /// * pid == 0 names every process in the caller's process group;
    /// * pid == -1 names every process except the synthetic init (pid 1);
    /// * pid < -1 names every process in process group -pid.
    ///
    /// A group that exists only as zombies still counts as existing (so kill reports success),
    /// but only live processes receive the signal. A signal number above _NSIG is EINVAL; zero
    /// only performs the existence/permission check.
    fn kill_other(&mut self, pid: i32, sig: u64) -> Option<Intercept> {
        if sig > signal::NSIG as u64 {
            return Some(Intercept::Done(Err(host::EINVAL)));
        }
        let current = self.current;
        let sender_pid = self.procs[current].pid;
        let sender_uid = self.procs[current].syscalls.process.uid;
        let sender_pgid = self.procs[current].syscalls.process.pgid;
        if pid > 0 {
            if pid as u32 == sender_pid {
                return None;
            }
            return Some(self.kill_one(pid as u32, sig as i32));
        }
        let group = pid.unsigned_abs();
        let targets: Vec<usize> = self
            .procs
            .iter()
            .enumerate()
            .filter(|(_, proc)| match pid {
                0 => proc.syscalls.process.pgid == sender_pgid,
                -1 => proc.pid != INIT_PID,
                _ => proc.syscalls.process.pgid == group,
            })
            .map(|(index, _)| index)
            .collect();
        let exists = !targets.is_empty()
            || match pid {
                -1 => true,
                0 => self.table.has_process_group(sender_pgid),
                _ => self.table.has_process_group(group),
            };
        if !exists {
            return Some(Intercept::Done(Err(host::ESRCH)));
        }
        if sig == 0 || targets.is_empty() {
            return Some(Intercept::Done(Ok(0)));
        }
        let signo = sig as i32;
        let mut permitted = false;
        for index in targets {
            if !self.may_signal(index) && signo != signal::SIGCONT {
                continue;
            }
            permitted = true;
            let info = SigInfo::user(signo, sender_pid, sender_uid);
            self.procs[index]
                .syscalls
                .process
                .queue_process_signal(info);
        }
        if !permitted {
            return Some(Intercept::Done(Err(host::EPERM)));
        }
        Some(Intercept::Done(Ok(0)))
    }

    /// kill(2)'s permission rule for the current process signalling process `index`: a
    /// privileged sender (effective uid 0) may signal anyone, anyone else needs its real or
    /// effective uid to match the target's real or effective uid (rox keeps no saved uid per
    /// process, so the effective uid stands in for it). An exact real-uid match was required
    /// before, so root's `nginx -s stop` got EPERM for a master whose ids differed.
    fn may_signal(&self, index: usize) -> bool {
        let sender = &self.procs[self.current].syscalls.process;
        let target = &self.procs[index].syscalls.process;
        sender.euid == 0
            || sender.uid == target.uid
            || sender.euid == target.uid
            || sender.uid == target.euid
            || sender.euid == target.euid
    }

    /// Deliver a signal to one live process, or report success for a zombie.
    fn kill_one(&mut self, pid: u32, sig: i32) -> Intercept {
        let sender_pid = self.procs[self.current].pid;
        let sender_uid = self.procs[self.current].syscalls.process.uid;
        let Some(index) = self.procs.iter().position(|proc| proc.pid == pid) else {
            // A zombie is not schedulable but still exists, and kill(2) succeeds for it.
            return if self.table.contains(pid) {
                Intercept::Done(Ok(0))
            } else {
                Intercept::Done(Err(host::ESRCH))
            };
        };
        if !self.may_signal(index) && sig != signal::SIGCONT {
            return Intercept::Done(Err(host::EPERM));
        }
        if sig != 0 {
            let info = SigInfo::user(sig, sender_pid, sender_uid);
            self.procs[index]
                .syscalls
                .process
                .queue_process_signal(info);
        }
        Intercept::Done(Ok(0))
    }

    /// getpgid(2): the process group of a pid, a thread id of the caller, or the caller.
    fn getpgid(&mut self, pid: i32) -> Intercept {
        if pid < 0 {
            return Intercept::Done(Err(host::ESRCH));
        }
        let caller = self.procs[self.current].pid;
        let target = if pid == 0 { caller } else { pid as u32 };
        if target == caller
            || self.procs[self.current]
                .syscalls
                .process
                .threads
                .find(target)
                .is_some()
        {
            return Intercept::Done(Ok(u64::from(
                self.procs[self.current].syscalls.process.pgid,
            )));
        }
        match self.table.get(target) {
            Some(record) if !record.status.is_exited() => {
                Intercept::Done(Ok(u64::from(record.pgid)))
            }
            _ => Intercept::Done(Err(host::ESRCH)),
        }
    }

    /// getsid(2): the session of a pid, a thread id of the caller, or the caller.
    fn getsid(&mut self, pid: i32) -> Intercept {
        if pid < 0 {
            return Intercept::Done(Err(host::ESRCH));
        }
        let caller = self.procs[self.current].pid;
        let target = if pid == 0 { caller } else { pid as u32 };
        if target == caller
            || self.procs[self.current]
                .syscalls
                .process
                .threads
                .find(target)
                .is_some()
        {
            return Intercept::Done(Ok(u64::from(self.procs[self.current].syscalls.process.sid)));
        }
        match self.table.get(target) {
            Some(record) if !record.status.is_exited() => {
                Intercept::Done(Ok(u64::from(record.sid)))
            }
            _ => Intercept::Done(Err(host::ESRCH)),
        }
    }

    /// setpgid(2): move the caller or one of its live children into a process group.
    ///
    /// The kernel's checks are reproduced: a negative pid/pgid is EINVAL, a target that is
    /// neither the caller nor its child is ESRCH, a child that has exec'd is EACCES, a session
    /// leader is EPERM, and a pgid that does not name a group in the target's session is EPERM.
    fn setpgid(&mut self, pid: i32, pgid: i32) -> Intercept {
        if pid < 0 || pgid < 0 {
            return Intercept::Done(Err(host::EINVAL));
        }
        let caller = self.procs[self.current].pid;
        let target = if pid == 0 { caller } else { pid as u32 };
        let Some(record) = self.table.get(target).copied() else {
            return Intercept::Done(Err(host::ESRCH));
        };
        if record.status.is_exited() {
            return Intercept::Done(Err(host::ESRCH));
        }
        let is_child = record.ppid == caller;
        if target != caller && !is_child {
            return Intercept::Done(Err(host::ESRCH));
        }
        if is_child && record.did_exec {
            return Intercept::Done(Err(host::EACCES));
        }
        if record.sid == target {
            // A session leader cannot change its process group.
            return Intercept::Done(Err(host::EPERM));
        }
        let caller_sid = self.procs[self.current].syscalls.process.sid;
        if record.sid != caller_sid {
            // The target left the caller's session (it called setsid), so it can no longer be
            // moved by this caller.
            return Intercept::Done(Err(host::EPERM));
        }
        let group = if pgid == 0 { target } else { pgid as u32 };
        if group != target && !self.table.group_in_session(group, caller_sid) {
            return Intercept::Done(Err(host::EPERM));
        }
        self.table.set_pgid(target, group);
        if let Some(index) = self.procs.iter().position(|proc| proc.pid == target) {
            self.procs[index].syscalls.process.pgid = group;
        }
        Intercept::Done(Ok(0))
    }

    /// setsid(2): make the caller the leader of a new session and process group.
    fn setsid(&mut self) -> Intercept {
        let pid = self.procs[self.current].pid;
        if self.table.pgid(pid) == Some(pid) {
            return Intercept::Done(Err(host::EPERM));
        }
        self.table.set_sid(pid);
        let process = &mut self.procs[self.current].syscalls.process;
        process.sid = pid;
        process.pgid = pid;
        // A new session starts without a controlling terminal; the old one stays with the
        // session the caller left.
        process.ctty = None;
        process.fg_pgrp = pid;
        Intercept::Done(Ok(u64::from(pid)))
    }

    /// Refresh every process's view of its session's controlling terminal.
    ///
    /// The authoritative state is the process record's `ctty` plus the [`tty::TtyTable`]; the
    /// syscall layer cannot see either, so it reads the mirrors on `ProcessState`. Called before
    /// every dispatch, which is also when `TIOCSPGRP` and `setsid` can change them.
    fn sync_tty_state(&mut self) {
        for index in 0..self.procs.len() {
            let pid = self.procs[index].pid;
            let pgid = self.procs[index].syscalls.process.pgid;
            let record = self.table.get(pid);
            let mut ctty = record.and_then(|record| record.ctty);
            let mut fg_pgrp = ctty
                .and_then(|id| self.ttys.get(id))
                .map(|state| state.fg_pgrp);
            if fg_pgrp.is_none() {
                // The terminal was detached (hangup, steal or TIOCNOTTY); drop the stale id.
                ctty = None;
            }
            if record.is_some_and(|record| record.ctty != ctty) {
                self.table.set_ctty(pid, ctty);
            }
            let orphaned = self.table.is_orphaned_group(pgid);
            let process = &mut self.procs[index].syscalls.process;
            process.ctty = ctty;
            process.fg_pgrp = fg_pgrp.take().unwrap_or(pgid);
            process.pgrp_orphaned = orphaned;
        }
    }

    /// Set or clear the controlling terminal of every live process in a session.
    fn set_session_ctty(&mut self, sid: u32, ctty: Option<TtyId>) {
        for index in 0..self.procs.len() {
            let pid = self.procs[index].pid;
            if self.table.get(pid).is_none_or(|record| record.sid != sid) {
                continue;
            }
            self.table.set_ctty(pid, ctty);
            let process = &mut self.procs[index].syscalls.process;
            process.ctty = ctty;
            if ctty.is_none() {
                process.fg_pgrp = process.pgid;
            }
        }
    }

    /// Set the foreground group of session `sid`'s terminal and mirror it into `ProcessState`.
    fn set_foreground_pgrp(&mut self, sid: u32, pgrp: u32) {
        if let Some((id, _)) = self.ttys.for_session(sid)
            && let Some(state) = self.ttys.get_mut(id)
        {
            state.fg_pgrp = pgrp;
        }
        for index in 0..self.procs.len() {
            let pid = self.procs[index].pid;
            if self.table.get(pid).is_some_and(|record| record.sid == sid) {
                self.procs[index].syscalls.process.fg_pgrp = pgrp;
            }
        }
    }

    /// Detach session `sid`'s terminal without signalling anyone (a steal or a replaced
    /// terminal). The session keeps running, it just has no controlling terminal any more.
    fn detach_session(&mut self, sid: u32) {
        if let Some((id, _)) = self.ttys.for_session(sid) {
            self.ttys.remove(id);
        }
        self.set_session_ctty(sid, None);
    }

    /// Hang up session `sid`'s terminal: `SIGHUP` then `SIGCONT` to the foreground group.
    ///
    /// This is what the kernel does when a session leader exits or calls `TIOCNOTTY`, and it
    /// is why a shell's foreground job dies when its terminal goes away. The terminal is
    /// detached from the whole session afterwards.
    fn hangup_session(&mut self, sid: u32) {
        let Some((id, state)) = self.ttys.for_session(sid) else {
            return;
        };
        let fg_pgrp = state.fg_pgrp;
        let targets: Vec<usize> = self
            .procs
            .iter()
            .enumerate()
            .filter(|(_, proc)| {
                proc.syscalls.process.pgid == fg_pgrp
                    && self
                        .table
                        .get(proc.pid)
                        .is_some_and(|record| record.sid == sid)
            })
            .map(|(index, _)| index)
            .collect();
        for index in targets {
            self.procs[index]
                .syscalls
                .process
                .queue_process_signal(SigInfo::kernel(signal::SIGHUP));
            self.procs[index]
                .syscalls
                .process
                .queue_process_signal(SigInfo::kernel(signal::SIGCONT));
        }
        self.ttys.remove(id);
        self.set_session_ctty(sid, None);
    }

    /// Handle the controlling-terminal ioctls that need the session table.
    ///
    /// Returns `None` for every other request so the generic dispatcher keeps handling
    /// `TCGETS`/`TCSETS`/`TIOCGWINSZ` and the rest.
    fn tty_ioctl(&mut self, fd: i32, request: u64, arg: u64) -> Option<Intercept> {
        let request = request as i64;
        if !matches!(
            request,
            tty::TIOCSCTTY | tty::TIOCGPGRP | tty::TIOCSPGRP | tty::TIOCNOTTY
        ) {
            return None;
        }
        Some(Intercept::Done(self.tty_ioctl_inner(fd, request, arg)))
    }

    fn tty_ioctl_inner(&mut self, fd: i32, request: i64, arg: u64) -> Result<u64, i32> {
        let pid = self.procs[self.current].pid;
        let sid = self.procs[self.current].syscalls.process.sid;
        let pgid = self.procs[self.current].syscalls.process.pgid;
        let euid = self.procs[self.current].syscalls.process.euid;
        let host_fd = self.procs[self.current]
            .syscalls
            .fds
            .get(fd)
            .ok_or(host::EBADF)?;
        let id = tty::tty_id(host_fd).ok_or(host::ENOTTY)?;
        match request {
            tty::TIOCSCTTY => {
                // arg 1 steals the terminal from another session and needs CAP_SYS_ADMIN;
                // without capabilities every other value is EPERM, as in tiocsctty.
                if arg == 1 && euid != 0 {
                    return Err(host::EPERM);
                }
                if arg > 1 {
                    return Err(host::EPERM);
                }
                if pid != sid {
                    return Err(host::EPERM);
                }
                let owner = self.ttys.get(id).map(|state| state.session);
                if let Some(owner) = owner {
                    if owner == sid {
                        // Already this session's terminal: Linux leaves the foreground group
                        // alone and reports success.
                        self.set_session_ctty(sid, Some(id));
                        return Ok(0);
                    }
                    if arg == 0 {
                        return Err(host::EPERM);
                    }
                    self.detach_session(owner);
                } else if self.ttys.for_session(sid).is_some() {
                    // Without CAP_SYS_ADMIN a session cannot replace its terminal either.
                    if arg == 0 {
                        return Err(host::EPERM);
                    }
                    self.detach_session(sid);
                }
                let owned = host::fcntl_fd(host_fd, host::F_DUPFD_CLOEXEC, 3)?;
                self.ttys.insert(
                    id,
                    TtyState {
                        session: sid,
                        fg_pgrp: pgid,
                        fd: owned,
                    },
                );
                self.set_session_ctty(sid, Some(id));
                self.set_foreground_pgrp(sid, pgid);
                Ok(0)
            }
            tty::TIOCGPGRP => {
                let fg = {
                    let state = self.ttys.get(id).ok_or(host::ENOTTY)?;
                    if state.session != sid {
                        return Err(host::ENOTTY);
                    }
                    state.fg_pgrp
                };
                if arg == 0 {
                    return Err(host::EFAULT);
                }
                self.procs[self.current]
                    .mem
                    .write(arg, &(fg as i32).to_le_bytes())
                    .map_err(|_| host::EFAULT)?;
                Ok(0)
            }
            tty::TIOCSPGRP => {
                if arg == 0 {
                    return Err(host::EFAULT);
                }
                let mut buf = [0u8; 4];
                read_into(&self.procs[self.current].mem, arg, &mut buf)?;
                let pgrp = i32::from_le_bytes(buf);
                if pgrp < 0 {
                    return Err(host::EINVAL);
                }
                {
                    let state = self.ttys.get(id).ok_or(host::ENOTTY)?;
                    if state.session != sid {
                        return Err(host::ENOTTY);
                    }
                }
                self.check_tty_change_here(id)?;
                // Linux's tiocspgrp only asks that the group exists in the caller's session; an
                // orphaned target group is fine (a session leader's own group always is one).
                if pgrp == 0 || !self.table.group_in_session(pgrp as u32, sid) {
                    return Err(host::EPERM);
                }
                self.set_foreground_pgrp(sid, pgrp as u32);
                Ok(0)
            }
            tty::TIOCNOTTY => {
                {
                    let state = self.ttys.get(id).ok_or(host::ENOTTY)?;
                    if state.session != sid {
                        return Err(host::ENOTTY);
                    }
                }
                if pid == sid {
                    // The session leader gives the terminal up for the whole session and the
                    // foreground group is hung up.
                    self.hangup_session(sid);
                } else {
                    self.table.set_ctty(pid, None);
                    self.procs[self.current].syscalls.process.ctty = None;
                }
                Ok(0)
            }
            _ => Err(host::ENOTTY),
        }
    }

    /// Linux's tty_check_change for TIOCSPGRP: a background caller is stopped by SIGTTOU.
    ///
    /// An ignored or blocked SIGTTOU lets the change proceed; an orphaned group gets EIO.
    fn check_tty_change_here(&mut self, id: TtyId) -> Result<(), i32> {
        let (ctty, pgid, fg_pgrp) = {
            let process = &self.procs[self.current].syscalls.process;
            (process.ctty, process.pgid, process.fg_pgrp)
        };
        if ctty != Some(id) || pgid == fg_pgrp {
            return Ok(());
        }
        let action = self.procs[self.current]
            .syscalls
            .process
            .signals
            .action(signal::SIGTTOU);
        let ignored = action.handler == signal::SIG_IGN;
        let caught = action.handler != signal::SIG_IGN && action.handler != signal::SIG_DFL;
        let blocked = self.procs[self.current]
            .syscalls
            .process
            .signals
            .blocked(signal::SIGTTOU);
        let orphaned = self.procs[self.current].syscalls.process.pgrp_orphaned;
        match tty::change_access(ignored || blocked, orphaned) {
            tty::TtyAccess::Foreground => Ok(()),
            tty::TtyAccess::Eio => Err(host::EIO),
            tty::TtyAccess::Stop(signo) => {
                let process = &mut self.procs[self.current].syscalls.process;
                if caught {
                    process.queue_process_signal(SigInfo::kernel(signo));
                } else {
                    process.request_job_stop(signo);
                }
                Err(host::EINTR)
            }
        }
    }

    /// Intercept `openat("/dev/tty", ...)` and resolve it to the session's terminal.
    ///
    /// Only the absolute guest path `/dev/tty` is special: a relative `tty` is an ordinary
    /// directory entry. Linux answers `ENXIO` when the caller's session has no controlling
    /// terminal, and the emulator keeps its own descriptor open so this keeps working after
    /// the guest closes the descriptor it called `TIOCSCTTY` on.
    fn dev_tty_open(&mut self, _dirfd: i32, path_addr: u64, flags: i32) -> Option<Intercept> {
        if !is_dev_tty_path(&self.procs[self.current].mem, path_addr) {
            return None;
        }
        Some(Intercept::Done(self.open_dev_tty(flags)))
    }

    fn open_dev_tty(&mut self, flags: i32) -> Result<u64, i32> {
        let ctty = self.procs[self.current]
            .syscalls
            .process
            .ctty
            .ok_or(host::ENXIO)?;
        let state = self.ttys.get(ctty).ok_or(host::ENXIO)?;
        let cloexec = flags & host::O_CLOEXEC != 0;
        let host_fd = if cloexec {
            host::fcntl_fd(state.fd, host::F_DUPFD_CLOEXEC, 3)?
        } else {
            host::dup_fd(state.fd)?
        };
        if flags & host::O_NONBLOCK != 0 {
            let status = host::fcntl_fd(host_fd, host::F_GETFL, 0)?;
            let _ = host::fcntl_fd(host_fd, host::F_SETFL, i64::from(status | host::O_NONBLOCK));
        }
        match self.procs[self.current]
            .syscalls
            .fds
            .install_with_flags(host_fd, 0, cloexec)
        {
            Ok(fd) => Ok(fd as u64),
            Err(errno) => {
                let _ = host::close_fd(host_fd);
                Err(errno)
            }
        }
    }

    /// Write a completed wait's status, rusage or siginfo into the current process's memory.
    fn write_wait(&mut self, child: ReapedChild, kind: WaitKind) {
        let uid = self.procs[self.current].syscalls.process.uid;
        let Machine { procs, current, .. } = self;
        let proc = &mut procs[*current];
        write_wait_result(&mut proc.mem, child, kind, uid);
    }

    /// Offer the CPU to another thread or process (a safe point).
    fn schedule(&mut self) -> Result<(), UserError> {
        if self.running {
            self.save_current();
        }
        loop {
            self.route_tty_signals();
            // Apply job-control stop/continue signals before choosing a thread. A process that
            // was just stopped must not be picked, and a `SIGCONT` must make it schedulable
            // again even though the signal was queued by another process.
            self.service_job_control();
            if self.running
                && self
                    .procs
                    .get(self.current)
                    .is_none_or(|proc| self.table.is_stopped(proc.pid))
            {
                self.running = false;
            }
            // Expire timers and wake timed waiters at the current guest time before deciding
            // which thread runs: a timer signal may have made a sleeper runnable, and an
            // expired futex or sleep must be completed exactly at its deadline.
            let now = clock::monotonic_ns();
            self.service_guest_time(now);
            if self.running {
                let current_thread = self.procs[self.current]
                    .syscalls
                    .process
                    .threads
                    .current_index();
                if let Some(next) = self.procs[self.current]
                    .syscalls
                    .process
                    .threads
                    .pick_next()
                    && next != current_thread
                {
                    self.switch_thread(next);
                    self.checkpoint();
                    return Ok(());
                }
            }
            if let Some(index) = self.next_runnable_process() {
                self.switch_process(index);
                self.checkpoint();
                return Ok(());
            }
            if self.running
                && self.procs[self.current]
                    .syscalls
                    .process
                    .threads
                    .pick_next()
                    .is_some()
            {
                // The running process is the only runnable one. It may be the thread that
                // just became runnable (a deadline expired or a signal interrupted its
                // sleep), in which case its blocked syscall result still has to be applied.
                self.procs[self.current].syscalls.process.save_live_thread();
                self.apply_resume();
                self.checkpoint();
                return Ok(());
            }
            if self.advance_to_deadline() {
                continue;
            }
            if self.stop_host_for_stopped_root() {
                continue;
            }
            // Threads parked on host descriptors wait for the outside world (a peer, a pipe
            // writer outside the emulator). Sleep in poll on all of them in slices instead of
            // cycling through retries: a blocking retry on a descriptor another guest's
            // cooperative attempt left non-blocking returned at once, so the runner spun at
            // full speed (an interp nginx case made 26 million read retries in two minutes).
            if self
                .procs
                .iter()
                .any(|proc| proc.syscalls.process.threads.has_parked_io())
                && !self
                    .procs
                    .iter()
                    .any(|proc| proc.syscalls.process.threads.has_unparked_retry())
            {
                if self.interrupt_parked_io() > 0 {
                    continue;
                }
                self.poll_parked_io(10_000_000);
                if self.first_runnable_process().is_none() {
                    // The poll slice doubles as the cross-process futex backstop.
                    self.wake_shared_futex_waiters();
                }
                continue;
            }
            // Only cross-process futex waiters are left (and no retry could feed them): their
            // words did not change, so give them a spurious wake-up after a short pause rather
            // than reporting a deadlock or spinning.
            if !self
                .procs
                .iter()
                .any(|proc| proc.syscalls.process.threads.has_retry())
                && self
                    .procs
                    .iter()
                    .any(|proc| proc.syscalls.process.threads.has_shared_futex_waits())
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
                if self.wake_shared_futex_waiters() > 0 {
                    continue;
                }
            }
            // Nothing ran and no timer can fire. Give every guest that yielded on host I/O one
            // non-blocking retry first: a waiter may already be satisfied (end of file), and
            // blocking on it would stop the guest that could produce the data.
            if !self.retries_tried {
                let woken: usize = self
                    .procs
                    .iter_mut()
                    .map(|proc| proc.syscalls.process.threads.wake_retries(false))
                    .sum();
                if woken > 0 {
                    self.retries_tried = true;
                    continue;
                }
            } else {
                // Every waiter was just retried without blocking and none could proceed, so no
                // guest can produce their data: a blocking retry is now the only option.
                let mut woken = 0;
                for proc in &mut self.procs {
                    if proc.syscalls.process.threads.wake_first_retry(true) > 0 {
                        woken = 1;
                        break;
                    }
                }
                if woken > 0 {
                    self.retries_tried = false;
                    continue;
                }
            }
            return Err(UserError::Deadlock);
        }
    }

    /// Give every thread parked on host I/O a non-blocking retry, at most once per millisecond.
    ///
    /// The scheduler otherwise retries yielded I/O only when nothing else can run, so a
    /// compute-bound process starved a sibling whose pipe already had data: a child blocked in
    /// `read` until its parent wrote, then stayed parked until the parent made a blocking call,
    /// and the signal it was to send arrived seconds late. A retry that still finds no data
    /// parks again.
    fn poll_io_waiters(&mut self) {
        const IO_POLL_NS: u128 = 1_000_000;
        let now = clock::monotonic_ns();
        if now.saturating_sub(self.last_io_poll) < IO_POLL_NS {
            return;
        }
        self.last_io_poll = now;
        for proc in &mut self.procs {
            proc.syscalls.process.threads.wake_retries(false);
        }
    }

    /// Store the running thread's state.
    fn save_current(&mut self) {
        let proc = &mut self.procs[self.current];
        proc.syscalls.process.threads.set_current_cpu(self.state);
        proc.syscalls.process.save_live_thread();
    }

    /// Expire every process timer and service every blocked waiter at `now`.
    ///
    /// The signal a timer produces is routed to a thread that does not block it, then the
    /// running thread's saved context is refreshed so a sleeper that has just received one is
    /// woken with EINTR. `now` is the guest monotonic clock, so a fast-forward reaches every
    /// process's timers and waiters, not just the running one.
    fn service_guest_time(&mut self, now: u128) {
        for proc in &mut self.procs {
            proc.syscalls.process.expire_timers(now);
            proc.syscalls.process.save_live_thread();
            proc.syscalls.process.threads.service_waiters(now);
            // A shared futex word that another process changed ends the wait: that process's
            // wake only reached its own thread table. See `Thread::shared_futex`.
            for (index, uaddr, expected) in proc.syscalls.process.threads.shared_futex_waits() {
                if !proc.mem.read_u32(uaddr).is_ok_and(|value| value == expected) {
                    proc.syscalls.process.threads.wake_shared_futex(index);
                }
            }
        }
    }

    /// Wake every cross-process futex waiter of every process (a permitted spurious wake-up).
    ///
    /// Only called when nothing else can run: a waiter whose word did not change re-checks its
    /// condition and waits again, so this bounds a lost cross-process wake instead of reporting
    /// a deadlock. Returns how many were woken.
    fn wake_shared_futex_waiters(&mut self) -> usize {
        let mut woken = 0;
        for proc in &mut self.procs {
            for (index, _, _) in proc.syscalls.process.threads.shared_futex_waits() {
                if proc.syscalls.process.threads.wake_shared_futex(index) {
                    woken += 1;
                }
            }
        }
        woken
    }

    /// Whether process `index` can run now: it has a runnable thread and is not stopped.
    fn process_runnable(&self, index: usize) -> bool {
        let proc = &self.procs[index];
        !self.table.is_stopped(proc.pid)
            && !matches!(self.table.status(proc.pid), Some(ProcStatus::Exited { .. }))
            && proc.syscalls.process.threads.pick_next().is_some()
    }

    /// Index of a runnable process, round robin from the one after the current.
    ///
    /// When nothing is running (the last process was just dropped), the process at `current`
    /// itself is a candidate; while a process is running it is considered last, so its own
    /// threads get another turn first. A stopped process is never runnable, even when one of
    /// its threads is marked runnable by a futex wake or a completed child wait.
    fn next_runnable_process(&self) -> Option<usize> {
        let len = self.procs.len();
        if len == 0 {
            return None;
        }
        if !self.running {
            return (0..len).find(|&index| self.process_runnable(index));
        }
        for offset in 1..=len {
            let index = (self.current + offset) % len;
            if index != self.current && self.process_runnable(index) {
                return Some(index);
            }
        }
        None
    }

    /// Index of any process with a runnable thread, starting from the first one.
    fn first_runnable_process(&self) -> Option<usize> {
        (0..self.procs.len()).find(|&index| self.process_runnable(index))
    }

    /// Make thread next of the current process the running thread.
    fn switch_thread(&mut self, next: usize) {
        let proc = &mut self.procs[self.current];
        proc.syscalls.process.switch_to(next);
        self.state = proc.syscalls.process.threads.current_cpu();
        self.apply_resume();
    }

    /// Park the current process and make process index the running one.
    fn switch_process(&mut self, index: usize) {
        if self.running {
            let proc = &mut self.procs[self.current];
            proc.syscalls.process.threads.set_current_cpu(self.state);
            proc.syscalls.process.save_live_thread();
        }
        self.current = index;
        self.running = true;
        let Some(next) = self.procs[index].syscalls.process.threads.pick_next() else {
            return;
        };
        let proc = &mut self.procs[index];
        proc.syscalls.process.switch_to(next);
        self.state = proc.syscalls.process.threads.current_cpu();
        self.apply_resume();
    }

    /// Enter the current process's first runnable thread after a switch.
    fn enter_process(&mut self) {
        if let Some(next) = self.procs[self.current]
            .syscalls
            .process
            .threads
            .pick_next()
        {
            self.switch_thread(next);
        }
    }

    /// Advance the guest clock to the earliest waiter or timer deadline, if there is one.
    ///
    /// This is the deterministic replacement for sleeping: when no guest can run, time jumps
    /// straight to the instant that can change that. A deadline that has already passed is not
    /// advanced again (the schedule loop has already serviced it), which keeps the loop finite.
    ///
    /// A guest timer is not such an instant while some thread is parked on host I/O: the host
    /// event may arrive at any time, and jumping to the timer would make the retried syscall
    /// observe a timeout or signal it never waited for. Only the parked wait's own deadline (a
    /// socket SO_RCVTIMEO/SO_SNDTIMEO) or an independent futex/sleep deadline may advance.
    fn advance_to_deadline(&mut self) -> bool {
        let now = clock::monotonic_ns();
        // A thread parked on host I/O is waiting for an event the scheduler cannot predict. A
        // guest timer is not evidence that the host call has finished, so jumping the clock to
        // it would skip the I/O and make the resumed syscall observe a timeout or a signal it
        // never waited for. Only the wait's own deadline (a socket SO_RCVTIMEO/SO_SNDTIMEO) may
        // fast-forward past it; otherwise the retry path below blocks on the host instead.
        let parked_io = self
            .procs
            .iter()
            .any(|proc| proc.syscalls.process.threads.has_parked_io());
        let deadline = self
            .procs
            .iter()
            .filter_map(|proc| {
                let thread = proc.syscalls.process.threads.earliest_deadline();
                let timer = if parked_io {
                    None
                } else {
                    proc.syscalls.process.next_timer_deadline()
                };
                match (thread, timer) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (deadline, None) | (None, deadline) => deadline,
                }
            })
            .min();
        let Some(deadline) = deadline else {
            return false;
        };
        let target = deadline.max(now);
        if target <= now {
            // The deadline passed after this iteration serviced guest time (the host clock
            // moved on while the scheduler decided what to run, which a loaded host makes
            // likely). Expire it now: reporting "nothing can run" would end the run with a
            // false deadlock.
            self.service_guest_time(now);
            return self
                .procs
                .iter()
                .any(|proc| proc.syscalls.process.threads.pick_next().is_some());
        }
        if clock::fast_forward() {
            clock::advance_to(target);
            self.service_guest_time(target);
            return true;
        }
        // Real time: wait for the deadline in the host. A parked descriptor may become ready
        // first (its producer is outside the emulator), so poll the parked descriptors with the
        // wait bounded by the deadline; otherwise sleep toward it in slices.
        if parked_io {
            self.poll_parked_io(target.saturating_sub(now).min(10_000_000));
        } else {
            clock::wait_toward(target, 50_000_000);
        }
        self.service_guest_time(clock::monotonic_ns());
        true
    }

    /// Wake every parked I/O thread that has a deliverable signal; returns how many woke.
    ///
    /// The thread has to run for the signal to be delivered (a terminal's Ctrl-C to a reader).
    /// A caught signal without `SA_RESTART` (or any caught signal for poll/select/epoll_wait,
    /// which Linux never restarts) ends the wait with `EINTR`; otherwise the syscall is
    /// re-executed after delivery, like the T1/T2 scheduler's `poll_io`.
    fn interrupt_parked_io(&mut self) -> usize {
        let mut woken = 0;
        for proc in &mut self.procs {
            let process = &mut proc.syscalls.process;
            process.save_live_thread();
            let mut parked: Vec<usize> = process
                .threads
                .parked_io()
                .into_iter()
                .map(|(index, _)| index)
                .collect();
            parked.dedup();
            for index in parked {
                let signals = &process.threads.thread(index).context.signals;
                let Some(signo) = (1..=signal::NSIG as i32)
                    .find(|&signo| signals.pending(signo).is_some() && !signals.blocked(signo))
                else {
                    continue;
                };
                let action = process.signals.action(signo);
                if action.handler == signal::SIG_IGN {
                    continue;
                }
                let caught = action.handler != signal::SIG_DFL;
                let restartable =
                    action.flags & signal::SA_RESTART != 0 && !process.threads.io_eintr(index);
                if process.threads.wake_io(index, caught && !restartable) {
                    woken += 1;
                }
            }
        }
        woken
    }

    /// Poll every descriptor a parked thread of any process waits on, for at most
    /// `timeout_ns`, and make the threads whose descriptor became ready runnable.
    fn poll_parked_io(&mut self, timeout_ns: u128) {
        let mut owners: Vec<(usize, usize)> = Vec::new();
        let mut polls: Vec<host::PollFd> = Vec::new();
        for (proc_index, proc) in self.procs.iter().enumerate() {
            for (thread_index, wait) in proc.syscalls.process.threads.parked_io() {
                let fd = match proc.syscalls.fds.get(wait.guest_fd) {
                    Some(host_fd) if host_fd == wait.host_fd => host_fd,
                    // The descriptor changed under the waiter: wake it so its retry sees the
                    // current table.
                    _ => -1,
                };
                owners.push((proc_index, thread_index));
                polls.push(host::PollFd {
                    fd,
                    events: wait.poll_events(),
                    revents: 0,
                });
            }
        }
        if polls.is_empty() {
            return;
        }
        let timeout = host::Timespec {
            tv_sec: (timeout_ns / 1_000_000_000) as i64,
            tv_nsec: (timeout_ns % 1_000_000_000) as i64,
        };
        let failed = matches!(host::ppoll_host(&mut polls, Some(&timeout)), Err(errno) if errno != host::EINTR);
        for (slot, &(proc_index, thread_index)) in owners.iter().enumerate() {
            if polls[slot].fd < 0 || polls[slot].revents != 0 || failed {
                self.procs[proc_index]
                    .syscalls
                    .process
                    .threads
                    .wake_io(thread_index, false);
            }
        }
    }

    /// Write a blocked syscall's result (and a completed child wait) into the resumed thread.
    fn apply_resume(&mut self) {
        let uid = self.procs[self.current].syscalls.process.uid;
        let proc = &mut self.procs[self.current];
        let mut resumed = false;
        if proc.syscalls.process.threads.take_io_interrupted() {
            // A signal ended the parked wait (a poll-family call, which is never restarted).
            // The pc was rewound to the `svc` when the thread parked: step over it and report
            // EINTR; the checkpoint then enters the handler with this as its return pc.
            self.state.pc = self.state.pc.wrapping_add(4);
            self.state.x[0] = (-i64::from(host::EINTR)) as u64;
            resumed = true;
        }
        if let Some(value) = proc.syscalls.process.threads.take_resume() {
            self.state.x[0] = value as u64;
            resumed = true;
        }
        if let Some((addr, remaining_ns)) = proc.syscalls.process.threads.take_timespec() {
            // The remainder of an interrupted sleep, written where nanosleep's rem argument
            // pointed when the thread blocked.
            let _ = crate::syscall::write_timespec_ns(&mut proc.mem, addr, remaining_ns);
        }
        if let Some(completion) = proc.syscalls.process.threads.take_wait() {
            write_wait_result(&mut proc.mem, completion.child, completion.kind, uid);
            resumed = true;
        }
        // A syscall that blocked after its entry stop still owes the tracer a syscall-exit
        // stop once its result is in place.
        if resumed {
            self.ptrace_syscall_exit_stop(false);
        }
    }

    /// Deliver ready signals to the running thread.
    ///
    /// Job-control signals are applied first: a stop parks the process (its PC and blocked
    /// syscall are already saved), and the normal checkpoint still runs for a process that was
    /// not stopped. A signal whose default action is stop is consumed by `service_job_control`
    /// first, so the `Delivery::Stop` arm here is only a fallback for a stop signal that became
    /// deliverable during the checkpoint itself (for example when a mask change unblocked one).
    fn checkpoint(&mut self) {
        if self.exit.is_some() || !self.running {
            return;
        }
        self.route_tty_signals();
        self.save_current();
        self.service_job_control();
        if self.exit.is_some() {
            return;
        }
        let Some(proc) = self.procs.get(self.current) else {
            self.running = false;
            return;
        };
        if self.table.is_stopped(proc.pid) {
            self.running = false;
            return;
        }
        // A traced process reports a queued signal as a signal-delivery-stop before its
        // disposition runs, which is how a tracer inspects, suppresses or injects it.
        if let Some(info) = self.ptrace_take_signal_stop(proc.pid) {
            self.ptrace_stop_current_signal(info);
            return;
        }
        let action = {
            let Machine {
                procs,
                current,
                state,
                ..
            } = self;
            let proc = &mut procs[*current];
            proc.syscalls.signal_checkpoint(&mut proc.mem, state)
        };
        if let Some(signo) = self.procs[self.current]
            .syscalls
            .process
            .take_job_stop_request()
        {
            self.stop_current(signo);
            return;
        }
        if let SignalAction::Terminate(signo) = action {
            self.finish_process(ExitStatus::signaled(signo));
        }
    }

    /// Take one signal-delivery-stop from the running tracee.
    ///
    /// The queued signal is removed from the tracee's signal state: the tracer now owns it and
    /// decides on PTRACE_CONT whether to deliver it (with the signal argument) or suppress it
    /// (zero), exactly like the kernel's signal-delivery-stop contract.
    fn ptrace_take_signal_stop(&mut self, pid: u32) -> Option<SigInfo> {
        let tracee = self.ptrace.get(pid)?;
        if tracee.mode == ResumeMode::Stopped {
            return None;
        }
        let info = self.procs[self.current].syscalls.take_ptrace_signal()?;
        if let Some(tracee) = self.ptrace.get_mut(pid) {
            tracee.pending_signal = Some(info);
            tracee.siginfo = Some(info);
        }
        Some(info)
    }

    /// Expire timers for every process and deliver what the running thread may receive.
    fn poll_timers(&mut self) -> SignalAction {
        self.route_tty_signals();
        let now = clock::monotonic_ns();
        self.service_guest_time(now);
        let action = {
            let Machine {
                procs,
                current,
                state,
                ..
            } = self;
            let proc = &mut procs[*current];
            proc.syscalls.poll_timer(&mut proc.mem, state)
        };
        if let Some(signo) = self.procs[self.current]
            .syscalls
            .process
            .take_job_stop_request()
        {
            self.stop_current(signo);
            return SignalAction::Continue;
        }
        action
    }

    /// Deliver a synchronous fault to the running process.
    fn fault(&mut self, info: SigInfo) -> SignalAction {
        let Machine {
            procs,
            current,
            state,
            ..
        } = self;
        let proc = &mut procs[*current];
        proc.syscalls.on_fault(&mut proc.mem, state, info)
    }

    /// Stop the running process until `SIGCONT`.
    ///
    /// The PC and the blocked-syscall state are saved first, so resuming continues exactly
    /// where the process stopped: after the `svc` that stopped it, or still blocked in a
    /// futex/sleep/child wait.
    fn stop_current(&mut self, signo: i32) {
        self.save_current();
        self.apply_stop(self.current, signo);
        self.running = false;
    }

    /// Apply pending job-control stop and continue signals to every live process.
    ///
    /// A stop signal with its default action (`SIGSTOP` is unblockable; `SIGTSTP`/`SIGTTIN`/
    /// `SIGTTOU` only when unblocked) stops the whole process: no thread runs, blocked waits
    /// stay blocked and the stop is reported to the parent as `CLD_STOPPED`. `SIGCONT` resumes a
    /// stopped process even when its disposition is `SIG_IGN` or it is blocked, discards pending
    /// stop signals and reports `CLD_CONTINUED`. A stopped process also consumes a pending
    /// fatal default-action signal here, because it would otherwise never reach a checkpoint.
    fn service_job_control(&mut self) {
        let mut killed: Vec<(u32, i32)> = Vec::new();
        for index in 0..self.procs.len() {
            let pid = self.procs[index].pid;
            let Some(status) = self.table.status(pid) else {
                continue;
            };
            if status.is_exited() {
                continue;
            }
            if status.is_stopped() {
                if let Some(signo) = self.procs[index].syscalls.process.take_pending_fatal() {
                    killed.push((pid, signo));
                } else if self.procs[index]
                    .syscalls
                    .process
                    .take_job_continue()
                    .is_some()
                {
                    self.resume_process(index);
                }
                continue;
            }
            if let Some(signo) = self.procs[index].syscalls.process.take_job_stop() {
                self.apply_stop(index, signo);
            }
        }
        for (pid, signo) in killed {
            if let Some(index) = self.procs.iter().position(|proc| proc.pid == pid) {
                self.finish_process_at(index, ExitStatus::signaled(signo));
            }
        }
        if self.running
            && self
                .procs
                .get(self.current)
                .is_none_or(|proc| self.table.is_stopped(proc.pid))
        {
            self.running = false;
        }
    }

    /// Put process `index` into a job-control stop.
    fn apply_stop(&mut self, index: usize, signo: i32) {
        let pid = self.procs[index].pid;
        if !self.table.mark_stopped(pid, signo) {
            // The process was already stopped: a second stop signal is not a new event.
            return;
        }
        // Once a tracer is attached, every stop it observes is a ptrace stop, so wait4
        // reports CLD_TRAPPED through siginfo.
        self.table.set_stop_code(
            pid,
            if self.table.is_traced(pid) {
                process::CLD_TRAPPED
            } else {
                process::CLD_STOPPED
            },
        );
        self.procs[index].syscalls.process.save_live_thread();
        self.procs[index]
            .syscalls
            .process
            .threads
            .stop_runnable(signo);
        self.notify_job_change(
            pid,
            signo,
            if self.table.is_traced(pid) {
                process::CLD_TRAPPED
            } else {
                process::CLD_STOPPED
            },
        );
    }

    /// Resume a stopped process after `SIGCONT`.
    fn resume_process(&mut self, index: usize) {
        let pid = self.procs[index].pid;
        if !self.table.mark_running(pid) {
            return;
        }
        self.procs[index].syscalls.process.job_stop_request = None;
        self.procs[index].syscalls.process.clear_pending_stops();
        self.procs[index].syscalls.process.save_live_thread();
        self.procs[index].syscalls.process.threads.resume_stopped();
        self.notify_job_change(pid, signal::SIGCONT, process::CLD_CONTINUED);
    }

    /// Report a stop or continue to the parent: a caught `SIGCHLD`, then any matching waiter.
    fn notify_job_change(&mut self, pid: u32, status: i32, code: i32) {
        let parent = self.table.get(pid).map(|record| record.ppid);
        if let Some(parent) = parent
            && parent != INIT_PID
            && let Some(index) = self.procs.iter().position(|proc| proc.pid == parent)
        {
            let action = self.procs[index]
                .syscalls
                .process
                .signals
                .action(signal::SIGCHLD);
            if action.handler != signal::SIG_DFL && action.handler != signal::SIG_IGN {
                let uid = self.procs[index].syscalls.process.uid;
                // si_status is the plain stop signal even when the wait status carries a
                // PTRACE_EVENT_* in its high byte.
                let info = SigInfo::child(pid, uid, status & 0x7f, code);
                self.procs[index]
                    .syscalls
                    .process
                    .queue_process_signal(info);
            }
        }
        self.wake_child_waiters();
    }

    /// End the running process, notify its parent and pick the next process.
    fn finish_process(&mut self, status: ExitStatus) {
        self.finish_process_at(self.current, status);
    }

    /// Write a core file when `index` is dying from a core-dumping signal.
    ///
    /// RLIMIT_CORE, core_pattern and coredump_filter are all consulted exactly as the kernel
    /// does; a suppressed or failed dump is silent above the trace flag. Every live thread is
    /// snapshotted, not only the one that took the fatal signal: the running thread contributes
    /// its live CPU state and live signal masks, and the others contribute the state the
    /// scheduler saved when they last yielded. A fatal signal injected into a stopped tracee
    /// therefore dumps the whole thread group too.
    fn write_core_dump(&self, index: usize, signo: i32) {
        if !signal::is_core_signal(signo) {
            return;
        }
        let proc = &self.procs[index];
        let process = &proc.syscalls.process;
        let limit = process.limits[crate::coredump::RLIMIT_CORE].rlim_cur;
        if limit == 0 {
            return;
        }
        let current_thread = process.threads.current_index();
        let mut threads = Vec::new();
        for (thread_index, thread) in process.threads.records().iter().enumerate() {
            if matches!(thread.status, ThreadStatus::Exited) {
                continue;
            }
            let live = index == self.current && thread_index == current_thread;
            let (pending, blocked) = if live {
                (process.signals.pending_mask(), process.signals.mask)
            } else {
                (
                    thread.context.signals.pending_mask(),
                    thread.context.signals.mask,
                )
            };
            threads.push(crate::coredump::CoreThread {
                tid: thread.tid,
                cpu: if live { self.state } else { thread.cpu },
                pending,
                blocked,
            });
        }
        if threads.is_empty() {
            // The thread table is always active while a guest runs; this keeps a core useful if
            // a driver ever writes one outside that invariant.
            threads.push(crate::coredump::CoreThread {
                tid: process.tid,
                cpu: self.state,
                pending: process.signals.pending_mask(),
                blocked: process.signals.mask,
            });
        }
        let core = crate::coredump::CoreProcess {
            pid: process.pid,
            ppid: process.ppid,
            pgrp: process.pgid,
            sid: process.sid,
            uid: process.uid,
            gid: process.gid,
            comm: &process.name,
            exe: process.exe_path.as_deref(),
            pattern: &process.core_pattern,
            limit,
            filter: process.coredump_filter,
            auxv: &process.auxv,
            files: &process.image_mappings,
            threads: &threads,
            sve: process.sve_enabled,
        };
        match crate::coredump::write_core(
            &proc.mem,
            &core,
            signo,
            signal::monotonic_ns(),
            proc.started_ns,
        ) {
            Ok(Some(path)) => {
                if self.trace {
                    eprintln!("rox: {}: core dumped to {}", self.name, path.display());
                }
            }
            Ok(None) => {}
            Err(error) => {
                if self.trace {
                    eprintln!("rox: {}: core dump failed: {error}", self.name);
                }
            }
        }
    }

    /// End process `index`, notify its parent and leave the scheduler in a consistent state.
    ///
    /// The ordinary exit path passes the running index; a stopped job killed by `SIGKILL` is
    /// removed from wherever it sits, without disturbing the running process.
    fn finish_process_at(&mut self, index: usize, status: ExitStatus) {
        if let Some(signo) = status.signal {
            self.write_core_dump(index, signo);
        }
        let pid = self.procs[index].pid;
        // A dying tracee has no tracer any more; a dying tracer detaches every tracee, which
        // resumes a stopped one instead of leaving the machine with nothing runnable.
        self.pending_syscall = self.pending_syscall.filter(|pending| pending.pid != pid);
        self.ptrace.remove(pid);
        self.table.set_traced(pid, false);
        for tracee in self.ptrace.tracees_of(pid) {
            let exit_kill = self
                .ptrace
                .get(tracee)
                .is_some_and(|state| state.opted(ptrace::option::EXITKILL));
            self.ptrace.remove(tracee);
            self.table.set_traced(tracee, false);
            let Some(target) = self.procs.iter().position(|proc| proc.pid == tracee) else {
                continue;
            };
            if exit_kill {
                // PTRACE_O_EXITKILL: a tracer that dies takes its tracees with it. A queued
                // SIGKILL ends a stopped tracee through the job-control fatal path and a
                // running one at its next checkpoint.
                let uid = self.procs[target].syscalls.process.uid;
                self.procs[target]
                    .syscalls
                    .process
                    .queue_process_signal(SigInfo::user(signal::SIGKILL, pid, uid));
                continue;
            }
            if self.table.is_stopped(tracee) {
                self.table.resume_ptrace(tracee);
                self.procs[target].syscalls.process.threads.resume_stopped();
            }
        }
        let sid = self.procs[index].syscalls.process.sid;
        let started = self.procs[index].started_ns;
        let mapped_kb = self.procs[index]
            .mem
            .vmas()
            .iter()
            .map(|vma| vma.len())
            .sum::<u64>()
            / 1024;
        let rusage = Rusage {
            utime_ns: signal::monotonic_ns().saturating_sub(started),
            stime_ns: 0,
            maxrss_kb: mapped_kb,
        };
        let proc_status = match status.signal {
            Some(signo) => ProcStatus::Exited {
                code: status.code,
                signal: Some(signo),
            },
            None => ProcStatus::Exited {
                code: status.code,
                signal: None,
            },
        };
        if pid == sid {
            // A session leader's exit hangs up the controlling terminal: SIGHUP and SIGCONT
            // go to the foreground group before the terminal is detached from the session.
            self.hangup_session(sid);
        }
        self.table.mark_exited(pid, proc_status, rusage);
        // Keep the final record for /proc/<pid> until the parent reaps it. A zombie has no
        // address space or descriptors left, so only the identity, argv and exit status stay.
        let mut zombie = self.snapshot_process(&self.procs[index]);
        zombie.memory = ProcMemorySnapshot::default();
        zombie.maps.clear();
        zombie.fds.clear();
        self.zombies.push(zombie);
        self.notify_exit(pid, proc_status, rusage);
        let was_current = index == self.current;
        self.procs.remove(index);
        if was_current {
            self.running = false;
            if self.current >= self.procs.len() {
                self.current = self.procs.len().saturating_sub(1);
            }
        } else if index < self.current {
            self.current -= 1;
        }
        // Orphans go to the synthetic init, which never waits for them, so their statuses are
        // dropped instead of accumulating as un-unreapable zombies. The live processes must see
        // the new parent through getppid, not just the table.
        self.table.reparent_children(pid, INIT_PID);
        for proc in &mut self.procs {
            if let Some(record) = self.table.get(proc.pid) {
                proc.syscalls.process.ppid = record.ppid;
            }
        }
        let orphans: Vec<u32> = self
            .table
            .records()
            .iter()
            .filter(|record| record.ppid == INIT_PID && record.status.is_exited())
            .map(|record| record.pid)
            .collect();
        for orphan in orphans {
            self.table.reap(orphan);
        }
        if pid == self.root {
            self.exit = Some(status);
            return;
        }
        if was_current && let Some(next) = self.first_runnable_process() {
            self.current = next;
            self.running = true;
            self.enter_process();
        }
    }

    /// Signal the parent and wake the waiters of a process that just exited.
    fn notify_exit(&mut self, pid: u32, status: ProcStatus, rusage: Rusage) {
        let parent = self.table.get(pid).map(|record| record.ppid);
        if let Some(parent) = parent
            && parent != INIT_PID
            && let Some(index) = self.procs.iter().position(|proc| proc.pid == parent)
        {
            // SIGCHLD is ignored by default; the kernel only interrupts a syscall for a caught
            // one, so queue it only when the parent installed a handler.
            let action = self.procs[index]
                .syscalls
                .process
                .signals
                .action(signal::SIGCHLD);
            if action.handler != signal::SIG_DFL && action.handler != signal::SIG_IGN {
                let uid = self.procs[index].syscalls.process.uid;
                let info = SigInfo::child(pid, uid, status.si_status(), status.si_code());
                self.procs[index]
                    .syscalls
                    .process
                    .queue_process_signal(info);
            }
            // An ignored SIGCHLD or SA_NOCLDWAIT: the child leaves no zombie, so a later (or
            // already blocked) wait reports ECHILD once no other child matches.
            if status.is_exited() && signal::auto_reaps_children(&action) {
                self.table.reap(pid);
                self.zombies.retain(|zombie| zombie.pid != pid);
            }
        }
        // A vfork parent is resumed only by the child's exec or exit; a stop is not a wakeup.
        for index in 0..self.procs.len() {
            let waiters: Vec<usize> = {
                let threads = &self.procs[index].syscalls.process.threads;
                (0..threads.len())
                    .filter(|&thread| {
                        matches!(
                            threads.thread(thread).status,
                            ThreadStatus::WaitChild(WaitChild {
                                spec,
                                kind: WaitKind::Vfork,
                                ..
                            }) if spec == pid as i32
                        )
                    })
                    .collect()
            };
            for thread in waiters {
                let child = ReapedChild {
                    pid,
                    status: status.wait_status(),
                    si_status: status.si_status(),
                    si_code: status.si_code(),
                    rusage,
                };
                self.procs[index].syscalls.process.threads.complete_child(
                    thread,
                    WaitCompletion {
                        child,
                        kind: WaitKind::Vfork,
                    },
                );
            }
        }
        self.wake_child_waiters();
    }

    /// Complete every blocked child wait that a `wait4`/`waitid` can now satisfy.
    ///
    /// The table's own matching rules decide: a plain wait ignores stops and continues, a
    /// `WUNTRACED` wait takes one stop, and a `WCONTINUED` wait takes one continue. A
    /// `WNOWAIT` waiter consumes nothing and stays ready for the same event.
    fn wake_child_waiters(&mut self) {
        for index in 0..self.procs.len() {
            let proc_pid = self.procs[index].pid;
            let waiters: Vec<(usize, WaitChild)> = {
                let threads = &self.procs[index].syscalls.process.threads;
                (0..threads.len())
                    .filter_map(|thread| match threads.thread(thread).status {
                        ThreadStatus::WaitChild(wait) if !matches!(wait.kind, WaitKind::Vfork) => {
                            Some((thread, wait))
                        }
                        _ => None,
                    })
                    .collect()
            };
            for (thread, wait) in waiters {
                let reap = wait.options & process::wait::WNOWAIT == 0;
                let tracees = self.ptrace.tracees_of(proc_pid);
                match self
                    .table
                    .wait_tracing(proc_pid, wait.spec, wait.options, reap, &tracees)
                {
                    Ok(WaitOutcome::Reaped(child)) => {
                        self.procs[index].syscalls.process.threads.complete_child(
                            thread,
                            WaitCompletion {
                                child,
                                kind: wait.kind,
                            },
                        );
                    }
                    // Every matching child is gone (reaped automatically): the wait fails.
                    Err(errno) => {
                        self.procs[index]
                            .syscalls
                            .process
                            .threads
                            .fail_child(thread, errno);
                    }
                    Ok(_) => {}
                }
            }
        }
    }

    /// Resume the parent of a vfork child that just exec'd.
    fn wake_vfork(&mut self, pid: u32) {
        for index in 0..self.procs.len() {
            let waiters: Vec<usize> = {
                let threads = &self.procs[index].syscalls.process.threads;
                (0..threads.len())
                    .filter(|&thread| {
                        matches!(
                            threads.thread(thread).status,
                            ThreadStatus::WaitChild(WaitChild {
                                spec,
                                kind: WaitKind::Vfork,
                                ..
                            }) if spec == pid as i32
                        )
                    })
                    .collect()
            };
            for thread in waiters {
                let child = ReapedChild {
                    pid,
                    status: 0,
                    si_status: 0,
                    si_code: process::CLD_EXITED,
                    rusage: Rusage::default(),
                };
                self.procs[index].syscalls.process.threads.complete_child(
                    thread,
                    WaitCompletion {
                        child,
                        kind: WaitKind::Vfork,
                    },
                );
            }
        }
    }
}

/// Write a completed child wait into guest memory.
pub fn write_wait_result(mem: &mut impl Memory, child: ReapedChild, kind: WaitKind, uid: u32) {
    match kind {
        WaitKind::Wait4 {
            status_addr,
            rusage_addr,
        } => {
            if status_addr != 0 {
                let _ = mem.write_u32(status_addr, child.status as u32);
            }
            if rusage_addr != 0 {
                let _ = mem.write(rusage_addr, &child.rusage.to_bytes());
            }
        }
        WaitKind::WaitId { infop, rusage_addr } => {
            if infop != 0 {
                let _ = mem.write(infop, &child_siginfo(&child, uid));
            }
            if rusage_addr != 0 {
                let _ = mem.write(rusage_addr, &child.rusage.to_bytes());
            }
        }
        WaitKind::Vfork => {}
    }
}

/// Encode the 128-byte arm64 siginfo_t a waitid reports for a child state change.
fn child_siginfo(child: &ReapedChild, uid: u32) -> [u8; 128] {
    let mut buf = [0u8; 128];
    buf[0..4].copy_from_slice(&(signal::SIGCHLD as u32).to_le_bytes());
    buf[8..12].copy_from_slice(&(child.si_code as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&child.pid.to_le_bytes());
    buf[20..24].copy_from_slice(&uid.to_le_bytes());
    buf[24..28].copy_from_slice(&(child.si_status as u32).to_le_bytes());
    // si_utime/si_stime are clock_t at USER_HZ (100).
    let ticks = (child.rusage.utime_ns / 10_000_000) as u64;
    buf[32..40].copy_from_slice(&ticks.to_le_bytes());
    buf
}

/// Parse the first line of a #! script.
///
/// Mirrors Linux fs/binfmt_script.c: skip spaces/tabs after "#!", take the interpreter up to the
/// next space, tab or newline, then skip spaces/tabs again and take the rest of the line as one
/// optional argument (spaces inside it are preserved). A line with no interpreter is invalid.
fn parse_shebang(bytes: &[u8]) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    let line = bytes.get(2..)?;
    let line = &line[..line.len().min(MAX_SHEBANG)];
    let end = line
        .iter()
        .position(|&byte| byte == b'\n')
        .unwrap_or(line.len());
    let line = &line[..end];
    let mut at = 0;
    while at < line.len() && matches!(line[at], b' ' | b'\t') {
        at += 1;
    }
    let start = at;
    while at < line.len() && !matches!(line[at], b' ' | b'\t' | b'\n') {
        at += 1;
    }
    if at == start {
        return None;
    }
    let interp = line[start..at].to_vec();
    while at < line.len() && matches!(line[at], b' ' | b'\t') {
        at += 1;
    }
    let argument = if at < line.len() {
        Some(line[at..].to_vec())
    } else {
        None
    };
    Some((interp, argument))
}

/// Read a NUL-terminated string from guest memory.
/// Whether the guest path at `addr` is exactly `/dev/tty`.
///
/// This runs for every `openat`, so it compares at most eight bytes and returns false on the
/// first mismatch (or on a fault, which the unmodified open then reports).
fn is_dev_tty_path(mem: &impl Memory, addr: u64) -> bool {
    const TARGET: &[u8] = b"/dev/tty";
    for (index, &expected) in TARGET.iter().enumerate() {
        let Ok(byte) = mem.read_u8(addr + index as u64) else {
            return false;
        };
        if byte != expected {
            return false;
        }
    }
    mem.read_u8(addr + TARGET.len() as u64)
        .is_ok_and(|byte| byte == 0)
}

fn read_cstr(mem: &impl Memory, addr: u64) -> Result<Vec<u8>, i32> {
    let mut bytes = Vec::new();
    let mut at = addr;
    loop {
        let byte = mem.read_u8(at).map_err(|_| host::EFAULT)?;
        if byte == 0 {
            return Ok(bytes);
        }
        bytes.push(byte);
        at = at.checked_add(1).ok_or(host::EFAULT)?;
        if bytes.len() > PATH_MAX {
            return Err(host::ENAMETOOLONG);
        }
    }
}

/// Read a NULL-terminated array of string pointers (argv or envp).
fn read_string_array(mem: &impl Memory, addr: u64) -> Result<Vec<String>, i32> {
    let mut strings = Vec::new();
    if addr == 0 {
        return Ok(strings);
    }
    let mut total = 0usize;
    let mut at = addr;
    loop {
        let pointer = mem.read_u64(at).map_err(|_| host::EFAULT)?;
        if pointer == 0 {
            return Ok(strings);
        }
        let value = read_cstr(mem, pointer)?;
        total = total.saturating_add(value.len() + 1);
        if total > EXEC_STRING_MAX {
            return Err(host::E2BIG);
        }
        strings.push(String::from_utf8_lossy(&value).into_owned());
        at = at.checked_add(8).ok_or(host::EFAULT)?;
    }
}

/// Copy exactly `out.len()` bytes from guest memory, reporting EFAULT on a fault.
fn read_into(mem: &impl Memory, addr: u64, out: &mut [u8]) -> Result<(), i32> {
    mem.read(addr, out).map_err(|_| host::EFAULT)
}

/// Resolve the host file behind a guest path for execve.
///
/// A path the sysroot overlay already translated is resolved as if the sysroot were the guest's
/// root: every symlink is followed *inside* the sysroot, so the absolute links a distribution
/// ships (`/bin/cat -> /bin/busybox`) reach the sysroot's busybox instead of the host's. Paths
/// outside the sysroot (the overlay's fallback for devices and temporary files) stay host paths.
fn exec_host_path(path: &Path, sysroot: Option<&Path>) -> Result<PathBuf, i32> {
    let Some(root) = sysroot else {
        return Ok(path.to_path_buf());
    };
    let Ok(guest) = path.strip_prefix(root) else {
        return Ok(path.to_path_buf());
    };
    resolve_in_root(root, guest)
}

/// Follow a guest-relative path inside the sysroot, resolving symlinks the way a chroot would.
fn resolve_in_root(root: &Path, guest: &Path) -> Result<PathBuf, i32> {
    use std::collections::VecDeque;
    use std::path::Component;

    fn parts(path: &Path) -> VecDeque<std::ffi::OsString> {
        path.components()
            .filter_map(|component| match component {
                Component::Normal(name) => Some(name.to_os_string()),
                Component::ParentDir => Some(std::ffi::OsString::from("..")),
                _ => None,
            })
            .collect()
    }

    let mut resolved: Vec<std::ffi::OsString> = Vec::new();
    let mut queue = parts(guest);
    let mut hops = 0u32;
    while let Some(name) = queue.pop_front() {
        if name == ".." {
            resolved.pop();
            continue;
        }
        resolved.push(name);
        let mut candidate = root.to_path_buf();
        for part in &resolved {
            candidate.push(part);
        }
        match std::fs::symlink_metadata(&candidate) {
            Ok(meta) if meta.file_type().is_symlink() => {
                hops += 1;
                if hops > 40 {
                    return Err(host::ELOOP);
                }
                let target = std::fs::read_link(&candidate).map_err(|_| host::EIO)?;
                resolved.pop();
                if target.is_absolute() {
                    resolved.clear();
                }
                let mut inner = parts(&target);
                while let Some(part) = inner.pop_back() {
                    queue.push_front(part);
                }
            }
            Ok(_) => {}
            Err(_) => {
                // A missing component cannot be a symlink; keep the path and let the read
                // report ENOENT.
                while let Some(part) = queue.pop_front() {
                    if part == ".." {
                        resolved.pop();
                    } else {
                        resolved.push(part);
                    }
                }
                break;
            }
        }
    }
    let mut out = root.to_path_buf();
    for part in resolved {
        out.push(part);
    }
    Ok(out)
}

/// Map an I/O failure to the errno execve reports.
/// The absolute path /proc/self/exe reports for a loaded image.
///
/// glibc's _dl_get_origin asserts that readlink("/proc/self/exe") starts with a slash and uses
/// the result for $ORIGIN expansion, so a relative runner path has to be made absolute exactly
/// as the kernel would report it. A canonical path is preferred because it also resolves
/// symlinks the way the kernel's d_path does.
fn absolute_image_path(path: &[u8]) -> Vec<u8> {
    // Like the kernel's /proc/self/exe: symlinks and `..` resolved when the file exists.
    let raw = Path::new(OsStr::from_bytes(path));
    std::fs::canonicalize(raw)
        .or_else(|_| std::path::absolute(raw))
        .map(|absolute| absolute.as_os_str().as_bytes().to_vec())
        .unwrap_or_else(|_| path.to_vec())
}

fn io_errno(error: &std::io::Error) -> i32 {
    match error.kind() {
        std::io::ErrorKind::NotFound => host::ENOENT,
        std::io::ErrorKind::PermissionDenied => host::EACCES,
        std::io::ErrorKind::OutOfMemory => host::ENOMEM,
        _ => host::EIO,
    }
}

/// Map a load failure to the errno execve reports.
///
/// A kernel reports ENOEXEC for a file whose format it does not recognise, which is exactly what
/// a shell needs to fall back to running the file through /bin/sh.
fn exec_errno(error: &UserError) -> i32 {
    match error {
        UserError::Io { source, .. } => io_errno(source),
        UserError::NotElf
        | UserError::Truncated
        | UserError::ElfClass(_)
        | UserError::ElfEndian(_)
        | UserError::ElfIdent(_)
        | UserError::ElfMachine(_)
        | UserError::ElfType(_)
        | UserError::Malformed(_)
        | UserError::UnsupportedRelocation(_)
        | UserError::DynamicUnsupported(_) => host::ENOEXEC,
        UserError::MissingSysroot(_) | UserError::MissingLibrary(_) | UserError::DynLink(_) => {
            host::ENOENT
        }
        UserError::Memory(_) => host::ENOMEM,
        UserError::StackOverflow => host::E2BIG,
        UserError::InvalidSveVl(_) => host::EINVAL,
        UserError::StepBudget(_) | UserError::Deadlock => host::EIO,
    }
}
#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use rox_mem::{FlatMemory, Memory};
    use rox_state::CpuState;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests")
    }

    fn interpreter_ready() -> bool {
        let mut mem = FlatMemory::new(0x1000);
        mem.write_u32(0, 0xd280_0540).unwrap(); // movz x0, #42
        mem.write_u32(4, 0xd400_0001).unwrap(); // svc #0
        let mut state = CpuState::new();
        state.pc = 0;
        let persona = Persona::baseline();
        if step_with(&mut state, &mut mem, &persona).is_err() {
            return false;
        }
        if state.x[0] != 42 || state.pc != 4 {
            return false;
        }
        matches!(
            step_with(&mut state, &mut mem, &persona),
            Err(Trap::Syscall { nr: 0, .. })
        )
    }

    fn fixture(name: &str) -> Option<String> {
        let path = fixtures().join(name);
        if path.is_file() {
            Some(path.to_string_lossy().into_owned())
        } else {
            eprintln!(
                "skipping: {} is missing; run cargo xtask guest-tests",
                path.display()
            );
            None
        }
    }

    #[test]
    fn runs_exit42() {
        if !interpreter_ready() {
            eprintln!("skipping end-to-end exit42: T0 interpreter is not functional yet");
            return;
        }
        let Some(path) = fixture("exit42") else {
            return;
        };
        let status = run_static(&path, &["exit42".to_string()], &[]).unwrap();
        assert_eq!(status.code, 42);
        assert_eq!(status.signal, None);
    }

    #[test]
    fn runs_hello_and_captures_stdout() {
        if !interpreter_ready() {
            eprintln!("skipping end-to-end hello: T0 interpreter is not functional yet");
            return;
        }
        let Some(path) = fixture("hello") else {
            return;
        };
        let out = std::env::temp_dir().join(format!("rox-hello-{}.out", std::process::id()));
        let file = std::fs::File::create(&out).unwrap();
        let mut options = RunOptions::default();
        options.fds.redirect_file(1, file);
        let status = run_static_with(&path, &["hello".to_string()], &[], options).unwrap();
        assert_eq!(status.code, 0);
        assert_eq!(status.signal, None);
        assert_eq!(std::fs::read(&out).unwrap(), b"hello\n");
        let _ = std::fs::remove_file(&out);
    }

    fn synthetic(words: &[u32]) -> LoadedImage {
        let mut data = Vec::new();
        for word in words {
            data.extend_from_slice(&word.to_le_bytes());
        }
        let seg = crate::test_support::Seg::load(
            crate::elf::PF_R | crate::elf::PF_X,
            0x40_0000,
            &data,
            0x1000,
        );
        let bytes = crate::test_support::executable(0x40_0000, &[seg]);
        crate::load_elf(&bytes, &["synthetic".to_string()], &[]).unwrap()
    }

    #[test]
    fn runs_a_synthetic_exit_image() {
        if !interpreter_ready() {
            eprintln!("skipping synthetic run: T0 interpreter is not functional yet");
            return;
        }
        let image = synthetic(&[0xd280_0540, 0xd280_0ba8, 0xd400_0001]);
        let status = run_loaded(image, RunOptions::default(), "synthetic").unwrap();
        assert_eq!(status.code, 42);
        assert_eq!(status.signal, None);
    }

    #[test]
    fn runs_images_with_a_bss_only_segment_to_exit_zero() {
        if !interpreter_ready() {
            eprintln!("skipping BSS-only run: T0 interpreter is not functional yet");
            return;
        }
        for (label, bytes, entry) in [
            ("bss-exec", crate::test_support::bss_only_exec(), 0x40_0000),
            ("bss-pie", crate::test_support::bss_only_pie(), 0x1_0000),
        ] {
            let image = crate::load_elf(&bytes, &[label.to_string()], &[]).unwrap();
            assert_eq!(image.entry, entry);
            let status = run_loaded(image, RunOptions::default(), label).unwrap();
            assert_eq!(status.code, 0, "{label} exits 0 after touching its BSS");
            assert_eq!(status.signal, None, "{label} must not fault");
        }
    }

    #[test]
    fn memory_fault_becomes_sigsegv_status() {
        if !interpreter_ready() {
            eprintln!("skipping synthetic fault run: T0 interpreter is not functional yet");
            return;
        }
        // ldr x0, [x0] with x0 = argc = 1 and nothing mapped at that address.
        let image = synthetic(&[0xf940_0000]);
        let status = run_loaded(image, RunOptions::default(), "synthetic").unwrap();
        assert_eq!(status.signal, Some(11));
        assert_eq!(status.code, 139);
    }

    #[test]
    fn undefined_instruction_becomes_sigill_status() {
        if !interpreter_ready() {
            eprintln!("skipping synthetic undefined run: T0 interpreter is not functional yet");
            return;
        }
        let image = synthetic(&[0x0000_0000]);
        let status = run_loaded(image, RunOptions::default(), "synthetic").unwrap();
        assert_eq!(status.signal, Some(4));
        assert_eq!(status.code, 132);
    }

    #[test]
    fn breakpoint_becomes_sigtrap_status() {
        if !interpreter_ready() {
            eprintln!("skipping synthetic breakpoint run: T0 interpreter is not functional yet");
            return;
        }
        let image = synthetic(&[0xd420_0020]);
        let status = run_loaded(image, RunOptions::default(), "synthetic").unwrap();
        assert_eq!(status.signal, Some(5));
        assert_eq!(status.code, 133);
    }

    #[test]
    fn missing_path_is_an_io_error() {
        let err = run_static("/nonexistent/rox/guest", &[], &[]).unwrap_err();
        assert!(matches!(err, UserError::Io { .. }));
        assert!(format!("{err}").contains("cannot read"));
    }

    #[test]
    fn sysroot_symlinks_resolve_inside_the_root() {
        let dir = std::env::temp_dir().join(format!("rox-sysroot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(dir.join("bin/busybox"), b"never loaded").unwrap();
        std::os::unix::fs::symlink("/bin/busybox", dir.join("bin/cat")).unwrap();
        std::os::unix::fs::symlink("cat", dir.join("bin/kitty")).unwrap();
        let cat = resolve_in_root(&dir, Path::new("/bin/cat")).unwrap();
        assert_eq!(cat, dir.join("bin/busybox"));
        let kitty = resolve_in_root(&dir, Path::new("/bin/kitty")).unwrap();
        assert_eq!(kitty, dir.join("bin/busybox"));
        // A path outside the sysroot is left alone so host paths keep working.
        let outside = exec_host_path(Path::new("/tmp/guest-hello"), Some(&dir)).unwrap();
        assert_eq!(outside, PathBuf::from("/tmp/guest-hello"));
        let missing = resolve_in_root(&dir, Path::new("/bin/nope")).unwrap();
        assert_eq!(missing, dir.join("bin/nope"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exit_status_encoding() {
        assert_eq!(ExitStatus::exited(42).code, 42);
        assert_eq!(ExitStatus::exited(300).code, 44);
        assert_eq!(ExitStatus::signaled(11).code, 139);
        assert!(!ExitStatus::signaled(11).is_success());
    }
}
