//! Guest processes: the process table, wait status encoding and the address-space operations
//! that `fork` and `execve` need.
//!
//! A guest *process* owns an address space, a descriptor table (see
//! [`FdTable`](crate::FdTable)) and a thread table (see [`crate::thread`]); guest *threads*
//! share the address space of their process. This module holds the bookkeeping the runner needs
//! to schedule several processes at once: pids, parent/child links, the exit status of children
//! that have not been reaped yet, job-control stop/continue state, and the
//! `wait4(2)`/`waitid(2)` matching rules (including `WUNTRACED` and `WCONTINUED`).
//!
//! `fork` uses a copy-on-write address space ([`crate::cow::CowSpace`]): the parent's resident
//! pages become shared reference-counted pages and either side gets a private copy only when it
//! writes. The identity-mapped [`HostSpace`] cannot copy itself (only one identity mapping can
//! exist per host process), so the T1/T2 dispatchers fork the host process instead; before they
//! do, `HostSpace::share_fork_ranges` backs the guest's `MAP_SHARED` ranges with `MAP_SHARED`
//! host pages and leaves every other page private, so the host fork aliases the shared ranges
//! and copies the private ones on write. [`VmSpace`] keeps a (correct but expensive) deep copy
//! for callers that load images through the older API.

use rox_mem::{AddressSpace, HostSpace, Memory, PAGE_SIZE, Perms, VmSpace};

use crate::UserError;
use crate::host;
use crate::signal;
use crate::tty::TtyId;

/// Pid of the synthetic init process. Orphans are reparented to it and their status is dropped
/// instead of being reaped, because no guest process can wait for init's children.
pub const INIT_PID: u32 = 1;

/// First pid handed to a forked process.
///
/// The root process keeps the host pid (so `getpid` is plausible and diagnostic output matches),
/// and forked processes are numbered from here. Tids of guest threads come from the thread
/// table's own counter, so a child pid can collide with an unrelated process's tid; the runner
/// resolves a `kill` target by pid before it looks for a tid, which makes the models coexist.
const FIRST_PID: u32 = 4096;

/// Linux `wait4`/`waitid` options.
pub mod wait {
    /// Do not block.
    pub const WNOHANG: i32 = 1;
    /// Also report children that have stopped (job control).
    pub const WUNTRACED: i32 = 2;
    /// Alias of `WUNTRACED`.
    pub const WSTOPPED: i32 = 2;
    /// `waitid`: report exited children.
    pub const WEXITED: i32 = 4;
    /// `waitid`: report children that have continued after a stop.
    pub const WCONTINUED: i32 = 8;
    /// Do not reap the child.
    pub const WNOWAIT: i32 = 0x0100_0000;
    /// Do not report children of other threads (accepted; the thread model already reports only
    /// children of this process).
    pub const __WNOTHREAD: i32 = 0x2000_0000;
    /// Wait for clone children too (the only kind there is; accepted).
    pub const __WCLONE: i32 = -0x8000_0000;
    /// Wait for all children regardless of clone flags (accepted).
    pub const __WALL: i32 = 0x4000_0000;
    /// Every option this implementation understands.
    pub const KNOWN: i32 =
        WNOHANG | WUNTRACED | WEXITED | WCONTINUED | WNOWAIT | __WNOTHREAD | __WCLONE | __WALL;
}

/// `idtype` values accepted by `waitid(2)`.
pub mod idtype {
    /// Wait for any child.
    pub const P_ALL: i32 = 0;
    /// Wait for the child with this pid.
    pub const P_PID: i32 = 1;
    /// Wait for children in this process group.
    pub const P_PGID: i32 = 2;
    /// Wait for the child behind a pidfd (not supported).
    pub const P_PIDFD: i32 = 3;
}

/// `si_code` for a normal child exit.
pub const CLD_EXITED: i32 = 1;
/// `si_code` for a child killed by a signal.
pub const CLD_KILLED: i32 = 2;
/// `si_code` for a child killed by a core-dumping signal.
pub const CLD_DUMPED: i32 = 3;
/// `si_code` for a stopped child.
pub const CLD_STOPPED: i32 = 5;
/// `si_code` for a child stopped by ptrace.
pub const CLD_TRAPPED: i32 = 4;
/// `si_code` for a continued child.
pub const CLD_CONTINUED: i32 = 6;

/// Low byte of a `wait4` status word that reports a stopped child (`WIFSTOPPED`).
pub const STOPPED_STATUS_MARKER: i32 = 0x7f;
/// The whole `wait4` status word of a continued child (`WIFCONTINUED`).
pub const CONTINUED_STATUS: i32 = 0xffff;

/// What a process is doing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProcStatus {
    /// The process is running (or was just created and has not been scheduled yet).
    Running,
    /// The process is stopped by a job-control signal and does not run, but is still waitable.
    Stopped {
        /// The stop signal that put it there (`WSTOPSIG`).
        signal: i32,
    },
    /// The process has exited and may still be waitable.
    Exited {
        /// Exit code, already truncated to its low eight bits.
        code: i32,
        /// The signal that killed the process, when it did not exit normally.
        signal: Option<i32>,
    },
}

impl ProcStatus {
    /// Whether the process has ended.
    pub const fn is_exited(self) -> bool {
        matches!(self, ProcStatus::Exited { .. })
    }

    /// Whether the process is stopped by job control.
    pub const fn is_stopped(self) -> bool {
        matches!(self, ProcStatus::Stopped { .. })
    }

    /// The stop signal, when the process is stopped.
    pub const fn stop_signal(self) -> Option<i32> {
        match self {
            ProcStatus::Stopped { signal } => Some(signal),
            _ => None,
        }
    }

    /// The `wait4` status word: `code << 8` for a normal exit, the signal number for a signal
    /// death, `(signo << 8) | 0x7f` for a stop and `0xffff` for a continue.
    /// `WIFEXITED`/`WEXITSTATUS`/`WIFSIGNALED`/`WTERMSIG`/`WIFSTOPPED`/`WSTOPSIG` decode
    /// it.
    pub const fn wait_status(self) -> i32 {
        match self {
            ProcStatus::Running => 0,
            // A ptrace event stop keeps its PTRACE_EVENT_* in bits 8..15, so the whole
            // composite signal has to survive the shift (WSTOPSIG masks it back to SIGTRAP).
            ProcStatus::Stopped { signal } => ((signal & 0xffff) << 8) | STOPPED_STATUS_MARKER,
            ProcStatus::Exited { code, signal: None } => (code & 0xff) << 8,
            ProcStatus::Exited {
                code: _,
                signal: Some(signo),
            } => signo & 0x7f,
        }
    }

    /// The `si_status` field of the `SIGCHLD` siginfo: the exit code, the fatal signal or the
    /// stop signal.
    pub const fn si_status(self) -> i32 {
        match self {
            ProcStatus::Running => 0,
            ProcStatus::Stopped { signal } => signal,
            ProcStatus::Exited { code, signal: None } => code & 0xff,
            ProcStatus::Exited {
                code: _,
                signal: Some(signo),
            } => signo,
        }
    }

    /// The `si_code` field of the `SIGCHLD` siginfo.
    pub const fn si_code(self) -> i32 {
        match self {
            ProcStatus::Stopped { .. } => CLD_STOPPED,
            ProcStatus::Running | ProcStatus::Exited { signal: None, .. } => CLD_EXITED,
            ProcStatus::Exited {
                signal: Some(signo),
                ..
            } => {
                if signal::is_core_signal(signo) {
                    CLD_DUMPED
                } else {
                    CLD_KILLED
                }
            }
        }
    }
}

/// CPU usage reported through `wait4`'s `rusage` and `waitid`'s `si_utime`/`si_stime`.
///
/// There is no kernel/user split here, so all accounted time is reported as user time. Counts
/// are zero except `ru_maxrss`, which is the guest's resident page count at exit.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Rusage {
    /// CPU time charged to the process, in nanoseconds.
    pub utime_ns: u128,
    /// CPU time charged to the system on the process's behalf, in nanoseconds (always zero).
    pub stime_ns: u128,
    /// Peak resident set size, in kilobytes.
    pub maxrss_kb: u64,
}

impl Rusage {
    /// Encode the arm64 `struct rusage` (144 bytes).
    ///
    /// The layout is the architecture-independent one: two `timeval` pairs followed by fourteen
    /// `long` counters, all 64-bit on arm64. Only `ru_utime` and `ru_maxrss` are filled in.
    pub fn to_bytes(self) -> [u8; 144] {
        let mut buf = [0u8; 144];
        let seconds = (self.utime_ns / 1_000_000_000) as u64;
        let micros = ((self.utime_ns % 1_000_000_000) / 1_000) as u64;
        buf[0..8].copy_from_slice(&seconds.to_le_bytes());
        buf[8..16].copy_from_slice(&micros.to_le_bytes());
        buf[32..40].copy_from_slice(&self.maxrss_kb.to_le_bytes());
        buf
    }
}

/// One process's table entry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ProcessRecord {
    /// Guest process id.
    pub pid: u32,
    /// Parent process id, or [`INIT_PID`] once the parent has gone.
    pub ppid: u32,
    /// Process group id.
    pub pgid: u32,
    /// Session id.
    pub sid: u32,
    /// Controlling terminal of the process's session, when it has one. The terminal itself
    /// (its foreground process group) lives in [`crate::tty::TtyTable`].
    pub ctty: Option<TtyId>,
    /// Whether this process has completed an `execve`. Linux forbids `setpgid` on a child that
    /// has exec'd, and the runner rejects that with `EACCES`.
    pub did_exec: bool,
    /// Whether a tracer is attached to this process (see `crate::ptrace`).
    pub traced: bool,
    /// The `si_code` of the current stop: `CLD_STOPPED` for job control, `CLD_TRAPPED`
    /// for a ptrace stop.
    pub stop_code: i32,
    /// Whether the process is running, stopped or exited.
    pub status: ProcStatus,
    /// Whether the current stop has already been reported to the parent by a `WUNTRACED`
    /// wait. A stop is reported once, like the kernel's group-stop notification.
    pub stop_reported: bool,
    /// Whether the process has continued since it was last stopped and the parent has not yet
    /// consumed that event with `WCONTINUED`.
    pub continued: bool,
    /// A stop that has not yet been reported to the parent with `WUNTRACED`.
    ///
    /// A stopped child that is continued before its parent waits would otherwise lose the stop
    /// event: the process is running again and `WCONTINUED` describes the newer event. Linux
    /// keeps both events queued, so this field remembers the older one until a wait consumes it.
    pub unreported_stop: Option<i32>,
    /// Resource usage when it exited.
    pub rusage: Rusage,
    /// Creation order; lower is older.
    pub seq: u64,
}

/// One reaped child, as `wait4`/`waitid` report it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReapedChild {
    /// The child's pid.
    pub pid: u32,
    /// The `wait4` status word.
    pub status: i32,
    /// The `si_status` a `SIGCHLD` siginfo reports: the exit code or fatal signal.
    pub si_status: i32,
    /// The `si_code` a `SIGCHLD` siginfo reports (CLD_EXITED/CLD_KILLED/CLD_DUMPED).
    pub si_code: i32,
    /// The child's resource usage.
    pub rusage: Rusage,
}

/// What [`ProcessTable::wait`] found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WaitOutcome {
    /// A child was ready (and reaped, unless `WNOWAIT` was set).
    Reaped(ReapedChild),
    /// The caller has children that have not exited yet.
    WouldBlock,
}

/// Every guest process: ids, parent links and unreaped exit statuses.
///
/// The runner pairs each live record with the process's address space, descriptor table and
/// thread table; the table itself holds no guest memory, which keeps it independent of the
/// address-space type and cheap to inspect from the scheduler.
#[derive(Clone, Debug)]
pub struct ProcessTable {
    records: Vec<ProcessRecord>,
    root: u32,
    next_pid: u32,
    next_seq: u64,
}

impl ProcessTable {
    /// Create a table holding the root process (the loaded image) as its only record.
    pub fn new(root_pid: u32, root_ppid: u32) -> Self {
        ProcessTable {
            records: vec![ProcessRecord {
                pid: root_pid,
                ppid: root_ppid,
                pgid: root_pid,
                sid: root_pid,
                ctty: None,
                did_exec: false,
                traced: false,
                stop_code: CLD_STOPPED,
                status: ProcStatus::Running,
                stop_reported: false,
                continued: false,
                unreported_stop: None,
                rusage: Rusage::default(),
                seq: 0,
            }],
            root: root_pid,
            next_pid: FIRST_PID,
            next_seq: 1,
        }
    }

    /// Create a table whose root record has an inherited process group and session.
    ///
    /// The T1/T2 host-fork bridge makes the guest pid the host pid, so a child created by
    /// `fork` cannot use [`ProcessTable::new`]: its root record has to keep the parent's
    /// process group and session, exactly like every other fork child in this table.
    pub fn with_root(root_pid: u32, root_ppid: u32, pgid: u32, sid: u32) -> Self {
        let mut table = ProcessTable::new(root_pid, root_ppid);
        if let Some(record) = table.get_mut(root_pid) {
            record.pgid = pgid;
            record.sid = sid;
        }
        table
    }

    /// Pid of the root process, whose exit ends the run.
    pub const fn root_pid(&self) -> u32 {
        self.root
    }

    /// Every record, in creation order.
    pub fn records(&self) -> &[ProcessRecord] {
        &self.records
    }

    /// The record for `pid`.
    pub fn get(&self, pid: u32) -> Option<&ProcessRecord> {
        self.records.iter().find(|record| record.pid == pid)
    }

    /// The mutable record for `pid`.
    pub fn get_mut(&mut self, pid: u32) -> Option<&mut ProcessRecord> {
        self.records.iter_mut().find(|record| record.pid == pid)
    }

    /// The status of `pid`.
    pub fn status(&self, pid: u32) -> Option<ProcStatus> {
        self.get(pid).map(|record| record.status)
    }

    /// Whether `pid` has a record (running, or exited and unreaped).
    pub fn contains(&self, pid: u32) -> bool {
        self.get(pid).is_some()
    }

    /// Allocate a pid and insert a running child of `ppid`.
    ///
    /// Pids increase monotonically from [`FIRST_PID`] and are never reused, so a stale pid in a
    /// guest cannot alias a new process.
    pub fn insert_child(&mut self, ppid: u32) -> u32 {
        let pid = self.next_pid;
        self.next_pid = self.next_pid.wrapping_add(1).max(FIRST_PID + 1);
        let seq = self.next_seq;
        self.next_seq += 1;
        // A child inherits its parent's process group, session and controlling terminal.
        let (pgid, sid, ctty) = self
            .get(ppid)
            .map(|parent| (parent.pgid, parent.sid, parent.ctty))
            .unwrap_or((ppid, ppid, None));
        self.records.push(ProcessRecord {
            pid,
            ppid,
            pgid,
            sid,
            ctty,
            did_exec: false,
            traced: false,
            stop_code: CLD_STOPPED,
            status: ProcStatus::Running,
            stop_reported: false,
            continued: false,
            unreported_stop: None,
            rusage: Rusage::default(),
            seq,
        });
        pid
    }

    /// Insert a running child of `ppid` with an explicit pid.
    ///
    /// The T1/T2 host-fork bridge makes the guest pid the host pid, so the pid cannot be
    /// allocated by this table. The record inherits its parent's process group, session and
    /// controlling terminal exactly like [`ProcessTable::insert_child`], and the allocator's
    /// cursor is advanced past the explicit pid so a later allocation cannot collide with it.
    pub fn insert_child_with_pid(&mut self, ppid: u32, pid: u32) -> u32 {
        let seq = self.next_seq;
        self.next_seq += 1;
        let (pgid, sid, ctty) = self
            .get(ppid)
            .map(|parent| (parent.pgid, parent.sid, parent.ctty))
            .unwrap_or((ppid, ppid, None));
        self.records.push(ProcessRecord {
            pid,
            ppid,
            pgid,
            sid,
            ctty,
            did_exec: false,
            traced: false,
            stop_code: CLD_STOPPED,
            status: ProcStatus::Running,
            stop_reported: false,
            continued: false,
            unreported_stop: None,
            rusage: Rusage::default(),
            seq,
        });
        self.next_pid = self.next_pid.max(pid.saturating_add(1).max(FIRST_PID + 1));
        pid
    }

    /// Process group id of `pid`.
    pub fn pgid(&self, pid: u32) -> Option<u32> {
        self.get(pid).map(|record| record.pgid)
    }

    /// Session id of `pid`.
    pub fn sid(&self, pid: u32) -> Option<u32> {
        self.get(pid).map(|record| record.sid)
    }

    /// Move `pid` into process group `pgid`.
    pub fn set_pgid(&mut self, pid: u32, pgid: u32) -> bool {
        match self.get_mut(pid) {
            Some(record) => {
                record.pgid = pgid;
                true
            }
            None => false,
        }
    }

    /// Put `pid` in a new session and process group named after it.
    ///
    /// A new session has no controlling terminal: the old one stays with the old session.
    pub fn set_sid(&mut self, pid: u32) -> bool {
        match self.get_mut(pid) {
            Some(record) => {
                record.sid = pid;
                record.pgid = pid;
                record.ctty = None;
                true
            }
            None => false,
        }
    }

    /// Set (or clear) the controlling terminal of one process.
    pub fn set_ctty(&mut self, pid: u32, ctty: Option<TtyId>) {
        if let Some(record) = self.get_mut(pid) {
            record.ctty = ctty;
        }
    }

    /// Whether process group `pgid` has no member whose parent is in a different process
    /// group of the same session.
    ///
    /// This is POSIX's orphaned-process-group test and it is what turns a background terminal
    /// access from a stop into `EIO`: an orphaned group could never receive a `SIGCONT` from a
    /// shell, so the kernel refuses rather than leaving an unkillable stopped job. A group with
    /// no live members counts as orphaned; a parent that is a zombie or lives in another
    /// session does not keep the group alive.
    pub fn is_orphaned_group(&self, pgid: u32) -> bool {
        for member in self
            .records
            .iter()
            .filter(|record| record.pgid == pgid && !record.status.is_exited())
        {
            if let Some(parent) = self.get(member.ppid)
                && !parent.status.is_exited()
                && parent.pgid != pgid
                && parent.sid == member.sid
            {
                return false;
            }
        }
        true
    }

    /// Record that `pid` has exec'd.
    pub fn mark_exec(&mut self, pid: u32) {
        if let Some(record) = self.get_mut(pid) {
            record.did_exec = true;
        }
    }

    /// Whether any record (live or zombie) is in process group `pgid`.
    pub fn has_process_group(&self, pgid: u32) -> bool {
        self.records.iter().any(|record| record.pgid == pgid)
    }

    /// Whether any record (live or zombie) is in session `sid`.
    pub fn has_session(&self, sid: u32) -> bool {
        self.records.iter().any(|record| record.sid == sid)
    }

    /// Whether `pgid` is a process group inside session `sid`.
    pub fn group_in_session(&self, pgid: u32, sid: u32) -> bool {
        self.records
            .iter()
            .any(|record| record.pgid == pgid && record.sid == sid)
    }

    /// Mark `pid` as exited and return its parent, if it has one.
    ///
    /// The record stays in the table so the parent can still wait for it; the runner drops the
    /// process's address space and descriptor table at the same time.
    pub fn mark_exited(&mut self, pid: u32, status: ProcStatus, rusage: Rusage) -> Option<u32> {
        let record = self.get_mut(pid)?;
        record.status = status;
        record.rusage = rusage;
        Some(record.ppid)
    }

    /// Remove an exited record, returning it; `None` when `pid` never existed.
    pub fn reap(&mut self, pid: u32) -> Option<ProcessRecord> {
        let index = self.records.iter().position(|record| record.pid == pid)?;
        Some(self.records.remove(index))
    }

    /// Reparent every live child of `from` to `to`.
    pub fn reparent_children(&mut self, from: u32, to: u32) {
        for record in &mut self.records {
            if record.ppid == from && record.pid != to {
                record.ppid = to;
            }
        }
    }

    /// Whether `ppid` has any child record at all (running or exited).
    pub fn has_children(&self, ppid: u32) -> bool {
        self.records.iter().any(|record| record.ppid == ppid)
    }

    /// Whether `ppid` has a child that has not exited yet.
    pub fn has_live_children(&self, ppid: u32) -> bool {
        self.records
            .iter()
            .any(|record| record.ppid == ppid && !record.status.is_exited())
    }

    /// Whether `pid` is stopped by job control.
    pub fn is_stopped(&self, pid: u32) -> bool {
        self.get(pid)
            .is_some_and(|record| record.status.is_stopped())
    }

    /// The stop signal of a stopped `pid`.
    pub fn stop_signal(&self, pid: u32) -> Option<i32> {
        self.get(pid).and_then(|record| record.status.stop_signal())
    }

    /// Mark `pid` stopped by `signal`.
    ///
    /// Returns whether this is a new stop: a stop signal sent to an already stopped process
    /// neither changes the reported stop signal nor produces another notification, exactly like
    /// the kernel's group-stop accounting.
    pub fn mark_stopped(&mut self, pid: u32, signal: i32) -> bool {
        let Some(record) = self.get_mut(pid) else {
            return false;
        };
        if record.status.is_exited() {
            return false;
        }
        if record.status.is_stopped() {
            return false;
        }
        record.status = ProcStatus::Stopped { signal };
        record.stop_reported = false;
        record.continued = false;
        record.stop_code = CLD_STOPPED;
        record.unreported_stop = Some(signal);
        true
    }

    /// Mark pid stopped for its tracer.
    ///
    /// Unlike ProcessTable::mark_stopped, a ptrace stop may replace an existing job-control
    /// stop: attaching to a stopped process turns that stop into the tracer's first stop. The
    /// reported WSTOPSIG may be the synthetic SIGTRAP|0x80 syscall stop, which does not fit
    /// in the usual SIG range.
    pub fn mark_ptrace_stopped(&mut self, pid: u32, signal: i32) -> bool {
        let Some(record) = self.get_mut(pid) else {
            return false;
        };
        if record.status.is_exited() {
            return false;
        }
        record.status = ProcStatus::Stopped { signal };
        record.stop_reported = false;
        record.continued = false;
        record.stop_code = CLD_TRAPPED;
        record.unreported_stop = Some(signal);
        true
    }

    /// Set whether pid is traced.
    pub fn set_traced(&mut self, pid: u32, traced: bool) {
        if let Some(record) = self.get_mut(pid) {
            record.traced = traced;
        }
    }

    /// Whether a tracer is attached to pid.
    pub fn is_traced(&self, pid: u32) -> bool {
        self.get(pid).is_some_and(|record| record.traced)
    }

    /// Set the si_code reported for the current stop.
    pub fn set_stop_code(&mut self, pid: u32, code: i32) {
        if let Some(record) = self.get_mut(pid) {
            record.stop_code = code;
        }
    }

    /// Resume a traced pid without producing a CLD_CONTINUED event.
    ///
    /// A ptrace resume is not a job-control continue: the tracer consumed the stop through
    /// wait4, so the pending stop and continue bookkeeping is cleared here. Blocked threads
    /// keep their blocked state; the runner resumes the Stopped ones.
    pub fn resume_ptrace(&mut self, pid: u32) -> bool {
        let Some(record) = self.get_mut(pid) else {
            return false;
        };
        if record.status.is_exited() {
            return false;
        }
        record.status = ProcStatus::Running;
        record.stop_reported = false;
        record.continued = false;
        record.unreported_stop = None;
        record.stop_code = CLD_STOPPED;
        true
    }

    /// Resume a stopped pid after SIGCONT.
    ///
    /// Returns whether it actually was stopped. A resume records one pending `CLD_CONTINUED`
    /// event for a `WCONTINUED` wait. An unreported stop stays queued, so a parent that waits
    /// only after the resume still observes the earlier `SIGSTOP`/`SIGTTIN` event first.
    pub fn mark_running(&mut self, pid: u32) -> bool {
        let Some(record) = self.get_mut(pid) else {
            return false;
        };
        if !record.status.is_stopped() {
            return false;
        }
        record.status = ProcStatus::Running;
        record.stop_reported = false;
        record.continued = true;
        true
    }

    /// Record a continue reported by the host when the stop itself was already consumed by an
    /// earlier wait (or was never observed). Returns whether the record was live.
    pub fn mark_continued(&mut self, pid: u32) -> bool {
        let Some(record) = self.get_mut(pid) else {
            return false;
        };
        if record.status.is_exited() {
            return false;
        }
        if record.status.is_stopped() {
            record.status = ProcStatus::Running;
            record.stop_reported = false;
            record.continued = true;
            return true;
        }
        if record.continued {
            return false;
        }
        record.continued = true;
        true
    }

    /// Reap or report one child of `parent` according to the `wait4` rules.
    ///
    /// Returns `ECHILD` when no child matches at all, [`WaitOutcome::WouldBlock`] when no
    /// matching child has a reportable state change, and [`WaitOutcome::Reaped`] with the lowest
    /// matching pid otherwise.
    ///
    /// An exit is always reportable. A stop is reportable with `WUNTRACED`, and every stop of
    /// a traced child is reportable without it because that is what a tracer's plain
    /// `waitpid` observes. An unreported stop (`unreported_stop`) stays reportable even after
    /// a `SIGCONT` has made the process run again, and a stop of a still-stopped process is
    /// reported once (`stop_reported`). A
    /// continue is reportable only with `WCONTINUED` and only once (`continued`). `reap` is
    /// false for `WNOWAIT`, which leaves the event for a later wait.
    pub fn wait(
        &mut self,
        parent: u32,
        spec: i32,
        options: i32,
        reap: bool,
    ) -> Result<WaitOutcome, i32> {
        self.wait_tracing(parent, spec, options, reap, &[])
    }

    /// Reap or report one child or auto-attached tracee of parent.
    ///
    /// tracees lists pids a tracer attached to indirectly (PTRACE_O_TRACEFORK/VFORK/CLONE).
    /// Those processes keep their real parent, but the kernel lets the tracer wait for their
    /// stops and exit, so they participate in this selector as well.
    pub fn wait_tracing(
        &mut self,
        parent: u32,
        spec: i32,
        options: i32,
        reap: bool,
        tracees: &[u32],
    ) -> Result<WaitOutcome, i32> {
        if options & !wait::KNOWN != 0 {
            return Err(host::EINVAL);
        }
        let report_stops = options & wait::WUNTRACED != 0;
        let report_continues = options & wait::WCONTINUED != 0;
        let parent_pgid = self.pgid(parent).unwrap_or(parent);
        let selected = |record: &&ProcessRecord| {
            (record.ppid == parent || tracees.contains(&record.pid))
                && pid_matches(record, parent_pgid, spec)
        };
        let ready = self
            .records
            .iter()
            .filter(selected)
            .filter_map(|record| {
                if let ProcStatus::Exited { .. } = record.status {
                    return Some(ReapedChild {
                        pid: record.pid,
                        status: record.status.wait_status(),
                        si_status: record.status.si_status(),
                        si_code: record.status.si_code(),
                        rusage: record.rusage,
                    });
                }
                // A traced child reports every stop to its tracer even without WUNTRACED,
                // which is how waitpid(tracee, ..., 0) sees ptrace stops.
                if report_stops || record.traced {
                    let stop = match record.unreported_stop {
                        Some(signal) => Some(signal),
                        None => match record.status {
                            ProcStatus::Stopped { signal } if !record.stop_reported => Some(signal),
                            _ => None,
                        },
                    };
                    if let Some(signal) = stop {
                        return Some(ReapedChild {
                            pid: record.pid,
                            status: ((signal & 0xffff) << 8) | STOPPED_STATUS_MARKER,
                            // A syscall stop reports SIGTRAP in si_status, not the 0x80 marker
                            // that distinguishes it in WSTOPSIG.
                            si_status: signal & 0x7f,
                            si_code: record.stop_code,
                            rusage: record.rusage,
                        });
                    }
                }
                if report_continues && record.continued {
                    return Some(ReapedChild {
                        pid: record.pid,
                        status: CONTINUED_STATUS,
                        si_status: signal::SIGCONT,
                        si_code: CLD_CONTINUED,
                        rusage: record.rusage,
                    });
                }
                None
            })
            .min_by_key(|child| child.pid);
        if let Some(child) = ready {
            if reap {
                if matches!(child.si_code, CLD_STOPPED | CLD_TRAPPED) {
                    if let Some(record) = self.get_mut(child.pid) {
                        record.stop_reported = true;
                        record.unreported_stop = None;
                    }
                } else if matches!(child.si_code, CLD_CONTINUED) {
                    if let Some(record) = self.get_mut(child.pid) {
                        record.continued = false;
                    }
                } else {
                    self.reap(child.pid);
                }
            }
            return Ok(WaitOutcome::Reaped(child));
        }
        if self.records.iter().any(|record| {
            (record.ppid == parent || tracees.contains(&record.pid))
                && pid_matches(record, parent_pgid, spec)
        }) {
            return Ok(WaitOutcome::WouldBlock);
        }
        Err(host::ECHILD)
    }

    /// Pids of every record, in creation order.
    pub fn pids(&self) -> Vec<u32> {
        self.records.iter().map(|record| record.pid).collect()
    }
}

/// Whether a child record matches a `wait4` pid argument.
///
/// Linux's selector rules are relative to the caller's process group: `spec > 0` names one
/// child, `0` selects children in the caller's group, `-1` selects any child, and `spec < -1`
/// selects children in process group `-spec`.
fn pid_matches(record: &ProcessRecord, parent_pgid: u32, spec: i32) -> bool {
    match spec {
        -1 => true,
        0 => record.pgid == parent_pgid,
        s if s < -1 => record.pgid == s.unsigned_abs(),
        s => record.pid == s as u32,
    }
}

/// Address-space operations a process needs.
///
/// [`VmSpace`] (the T0 space) can duplicate itself page by page and create a fresh empty space,
/// which is what `fork` and `execve` need. [`HostSpace`] (the identity-mapped T1/T2 space) can
/// do neither: only one instance may exist per host process, and its pages are host pages at
/// fixed addresses, so a copy would have to relocate the guest. The T1/T2 bridge therefore forks
/// the *host* process and only needs [`ProcessSpace::prepare_fork_sharing`], which makes the
/// guest's shared pages real host `MAP_SHARED` mappings first.
pub trait ProcessSpace: AddressSpace + Sized {
    /// A fresh empty space for `execve`, or `None` when this space cannot host a process.
    fn exec_space() -> Option<Self>;

    /// A copy of this space for `fork`, or `None` when it cannot be duplicated.
    ///
    /// A copy-on-write space converts its pages to shared pages in place, so the parameter is
    /// mutable. The `VmSpace` fallback still deep-copies.
    fn fork_copy(&mut self) -> Option<Result<Self, UserError>>;

    /// Prepare the ranges the guest mapped with `MAP_SHARED` for a fork.
    ///
    /// A MAP_SHARED mapping must stay shared after `fork`: a child's write has to be visible to
    /// the parent, unlike an ordinary copy-on-write page. The syscall layer records those
    /// ranges in [`crate::syscall::ProcessState::shared_ranges`], and the runner (or the T1/T2
    /// host-fork bridge) hands them to the address space immediately before it forks. The
    /// default is a no-op so a space that cannot model sharing still forks.
    ///
    /// [`crate::cow::CowSpace`] implements this for the T0 model by turning the pages into
    /// externally shared page-store entries. `HostSpace` implements it by remapping those
    /// ranges onto a private memfd with `MAP_SHARED`, so the host fork the T1/T2 dispatchers
    /// use aliases the pages; every page outside the recorded ranges keeps its private host
    /// mapping and therefore its per-process copy-on-write behaviour. The deep-copying
    /// `VmSpace` fallback keeps the no-op and its historical semantics.
    fn prepare_fork_sharing(&mut self, _ranges: &[(u64, u64)]) {}
}

impl ProcessSpace for VmSpace {
    fn exec_space() -> Option<Self> {
        Some(VmSpace::new())
    }

    fn fork_copy(&mut self) -> Option<Result<Self, UserError>> {
        Some(copy_space(self))
    }
}

impl ProcessSpace for HostSpace {
    fn exec_space() -> Option<Self> {
        None
    }

    fn fork_copy(&mut self) -> Option<Result<Self, UserError>> {
        None
    }

    fn prepare_fork_sharing(&mut self, ranges: &[(u64, u64)]) {
        self.share_fork_ranges(ranges);
    }
}

/// Deep-copy a [`VmSpace`]: every VMA, every resident page and the program break.
///
/// This is a full copy, not COW. The heap is recreated through `brk` so the destination's break
/// bookkeeping stays consistent, and then its resident pages are copied over.
fn copy_space(source: &VmSpace) -> Result<VmSpace, UserError> {
    let mut dest = VmSpace::with_zone(source.zone_start(), source.zone_end());
    // Recreate the program break first, while the destination is still empty: brk maps its whole
    // range in one go, so doing it after the VMAs would collide with a guest mapping that sits
    // inside the break range (glibc leaves PROT_NONE pages there). The VMA pass below replaces
    // those pages with the source's permissions and contents.
    let base = source.brk_base();
    let current = source.brk_current();
    dest.set_brk_base(base)?;
    if current > base {
        dest.brk(current);
    }
    for vma in source.vmas() {
        if vma.is_empty() {
            continue;
        }
        dest.map_fixed_replace_kind(vma.start, vma.len(), vma.perms | Perms::WRITE, vma.kind)?;
        copy_pages(source, &mut dest, vma.start, vma.end, vma.perms)?;
        if !vma.perms.contains(Perms::WRITE) {
            dest.mprotect(vma.start, vma.len(), vma.perms)?;
        }
    }
    Ok(dest)
}

/// Copy the resident pages in `[start, end)` from `source` to `dest`.
///
/// `perms` are the source VMA's permissions: an execute-only page cannot be read back through
/// [`AddressSpace`](rox_mem::AddressSpace), so it is copied word by word with `fetch`. A page
/// that is neither readable nor executable (PROT_NONE) has no guest-observable contents through
/// this API, so it is left zeroed; the destination still maps it with the source's permissions.
fn copy_pages(
    source: &VmSpace,
    dest: &mut VmSpace,
    start: u64,
    end: u64,
    perms: Perms,
) -> Result<(), UserError> {
    let mut page = start;
    while page < end {
        if source.is_mapped(page) {
            let mut bytes = [0u8; PAGE_SIZE as usize];
            match source.read(page, &mut bytes) {
                Ok(()) => {}
                Err(_) if perms.can_exec() => {
                    for word in 0..(PAGE_SIZE as usize / 4) {
                        let value = source.fetch(page + (word as u64) * 4)?;
                        bytes[word * 4..word * 4 + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                Err(_) => {
                    // PROT_NONE: unreadable by construction, so there is nothing to preserve.
                    page += PAGE_SIZE;
                    continue;
                }
            }
            dest.write(page, &bytes)?;
        }
        page += PAGE_SIZE;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_mem::Memory;

    fn table() -> ProcessTable {
        ProcessTable::new(100, 1)
    }

    #[test]
    fn pids_are_distinct_and_increase() {
        let mut table = table();
        assert_eq!(table.root_pid(), 100);
        let a = table.insert_child(100);
        let b = table.insert_child(100);
        assert_eq!(a, FIRST_PID);
        assert_ne!(a, b);
        assert!(table.has_children(100));
        assert!(table.has_live_children(100));
        assert_eq!(table.status(a), Some(ProcStatus::Running));
    }

    #[test]
    fn a_child_with_an_explicit_host_pid_inherits_the_group() {
        let mut table = ProcessTable::new(100, 1);
        table.set_pgid(100, 100);
        let child = table.insert_child_with_pid(100, 12_345);
        assert_eq!(child, 12_345);
        assert_eq!(table.pgid(child), Some(100));
        assert_eq!(table.sid(child), Some(100));
        // The allocator cursor must not hand out a later pid that collides with the host pid.
        let next = table.insert_child(100);
        assert_ne!(next, 12_345);
    }

    #[test]
    fn a_forked_root_keeps_the_parents_group_and_session() {
        let table = ProcessTable::with_root(12_345, 100, 555, 777);
        let record = table.get(12_345).expect("root record");
        assert_eq!((record.ppid, record.pgid, record.sid), (100, 555, 777));
        assert_eq!(table.root_pid(), 12_345);
    }

    #[test]
    fn a_running_child_blocks_a_wait_and_an_exited_one_reaps() {
        let mut table = table();
        let child = table.insert_child(100);
        assert_eq!(table.wait(100, -1, 0, true), Ok(WaitOutcome::WouldBlock));
        table.mark_exited(
            child,
            ProcStatus::Exited {
                code: 7,
                signal: None,
            },
            Rusage {
                utime_ns: 1_500_000_000,
                stime_ns: 0,
                maxrss_kb: 12,
            },
        );
        let Ok(WaitOutcome::Reaped(reaped)) = table.wait(100, -1, 0, true) else {
            panic!("expected a reaped child");
        };
        assert_eq!(reaped.pid, child);
        assert_eq!(reaped.status, 7 << 8);
        assert_eq!(reaped.rusage.maxrss_kb, 12);
        assert!(!table.contains(child));
        assert_eq!(table.wait(100, -1, 0, true), Err(host::ECHILD));
    }

    #[test]
    fn wait_nohang_does_not_block_and_wnowait_keeps_the_child() {
        let mut table = table();
        let child = table.insert_child(100);
        assert_eq!(
            table.wait(100, child as i32, wait::WNOHANG, true),
            Ok(WaitOutcome::WouldBlock)
        );
        table.mark_exited(
            child,
            ProcStatus::Exited {
                code: 3,
                signal: None,
            },
            Rusage::default(),
        );
        let Ok(WaitOutcome::Reaped(reaped)) = table.wait(100, -1, wait::WNOWAIT, false) else {
            panic!("expected a reaped child");
        };
        assert_eq!(reaped.pid, child);
        assert_eq!(
            table.status(child),
            Some(ProcStatus::Exited {
                code: 3,
                signal: None
            })
        );
    }

    #[test]
    fn a_negative_pid_still_matches_and_an_unknown_option_is_einval() {
        let mut table = table();
        let child = table.insert_child(100);
        table.mark_exited(
            child,
            ProcStatus::Exited {
                code: 0,
                signal: None,
            },
            Rusage::default(),
        );
        assert!(matches!(
            table.wait(100, -1, 0, true),
            Ok(WaitOutcome::Reaped(_))
        ));
        assert_eq!(table.wait(100, -1, 0x1000, true), Err(host::EINVAL));
    }

    #[test]
    fn a_stopped_child_is_reported_once_with_the_stop_encoding() {
        let mut table = table();
        let child = table.insert_child(100);
        assert_eq!(table.wait(100, -1, 0, true), Ok(WaitOutcome::WouldBlock));
        assert!(table.mark_stopped(child, signal::SIGSTOP));
        assert_eq!(table.wait(100, -1, 0, true), Ok(WaitOutcome::WouldBlock));
        assert_eq!(
            table.wait(100, -1, wait::WNOHANG, true),
            Ok(WaitOutcome::WouldBlock)
        );
        let Ok(WaitOutcome::Reaped(stop)) = table.wait(100, -1, wait::WUNTRACED, true) else {
            panic!("expected the stop");
        };
        assert_eq!(stop.pid, child);
        assert_eq!(stop.status & 0xff, STOPPED_STATUS_MARKER);
        assert_eq!((stop.status >> 8) & 0xff, signal::SIGSTOP);
        assert_eq!(stop.si_status, signal::SIGSTOP);
        assert_eq!(stop.si_code, CLD_STOPPED);
        assert_eq!(
            table.wait(100, -1, wait::WUNTRACED, true),
            Ok(WaitOutcome::WouldBlock)
        );
        assert!(table.is_stopped(child));
        assert!(!table.mark_stopped(child, signal::SIGTSTP));
        assert_eq!(table.stop_signal(child), Some(signal::SIGSTOP));
    }

    #[test]
    fn a_continue_is_reported_once_and_stops_remain_waitable() {
        let mut table = table();
        let child = table.insert_child(100);
        assert!(table.mark_stopped(child, signal::SIGTSTP));
        let Ok(WaitOutcome::Reaped(stop)) = table.wait(100, -1, wait::WUNTRACED, true) else {
            panic!("expected the stop");
        };
        assert_eq!(stop.si_status, signal::SIGTSTP);
        assert!(table.mark_running(child));
        assert!(!table.mark_running(child));
        let Ok(WaitOutcome::Reaped(cont)) = table.wait(100, -1, wait::WCONTINUED, true) else {
            panic!("expected the continue");
        };
        assert_eq!(cont.pid, child);
        assert_eq!(cont.status, CONTINUED_STATUS);
        assert_eq!(cont.si_status, signal::SIGCONT);
        assert_eq!(cont.si_code, CLD_CONTINUED);
        assert_eq!(
            table.wait(100, -1, wait::WCONTINUED, true),
            Ok(WaitOutcome::WouldBlock)
        );
        assert_eq!(table.wait(100, -1, 0, true), Ok(WaitOutcome::WouldBlock));
        assert!(table.contains(child));
    }

    #[test]
    fn wnowait_leaves_a_stop_event_for_a_later_wait() {
        let mut table = table();
        let child = table.insert_child(100);
        assert!(table.mark_stopped(child, signal::SIGSTOP));
        let Ok(WaitOutcome::Reaped(first)) = table.wait(100, -1, wait::WUNTRACED, false) else {
            panic!("expected the stop");
        };
        let Ok(WaitOutcome::Reaped(second)) = table.wait(100, -1, wait::WUNTRACED, true) else {
            panic!("expected the stop again");
        };
        assert_eq!(first, second);
    }

    #[test]
    fn signal_death_status_is_the_signal_number() {
        let status = ProcStatus::Exited {
            code: 143,
            signal: Some(15),
        };
        assert_eq!(status.wait_status(), 15);
        assert_eq!(status.si_status(), 15);
        assert_eq!(status.si_code(), CLD_KILLED);
        assert_eq!(
            ProcStatus::Exited {
                code: 9,
                signal: None
            }
            .si_code(),
            CLD_EXITED
        );
    }

    #[test]
    fn wait_selectors_use_process_groups() {
        let mut table = table();
        let a = table.insert_child(100);
        let b = table.insert_child(100);
        assert!(table.set_pgid(a, a));
        for child in [a, b] {
            table.mark_exited(
                child,
                ProcStatus::Exited {
                    code: child as i32 & 0xff,
                    signal: None,
                },
                Rusage::default(),
            );
        }
        // wait4(0) selects only children in the caller's group (100), so it reaps b first.
        let Ok(WaitOutcome::Reaped(reaped)) = table.wait(100, 0, 0, true) else {
            panic!("expected a same-group child");
        };
        assert_eq!(reaped.pid, b);
        // wait4(-pgid) selects the group we moved a into.
        let Ok(WaitOutcome::Reaped(reaped)) = table.wait(100, -(a as i32), 0, true) else {
            panic!("expected the moved child");
        };
        assert_eq!(reaped.pid, a);
        assert_eq!(table.wait(100, 0, 0, true), Err(host::ECHILD));
    }

    #[test]
    fn a_child_inherits_group_and_session_and_setpgid_moves_it() {
        let mut table = table();
        let child = table.insert_child(100);
        assert_eq!(table.pgid(child), Some(100));
        assert_eq!(table.sid(child), Some(100));
        assert!(table.set_pgid(child, child));
        assert_eq!(table.pgid(child), Some(child));
        // setsid names both ids after the process.
        assert!(table.set_sid(child));
        assert_eq!(table.sid(child), Some(child));
        assert_eq!(table.pgid(child), Some(child));
        assert!(table.group_in_session(child, child));
    }

    #[test]
    fn orphans_move_to_init() {
        let mut table = table();
        let child = table.insert_child(100);
        let grandchild = table.insert_child(child);
        table.reparent_children(child, INIT_PID);
        assert_eq!(table.get(grandchild).map(|r| r.ppid), Some(INIT_PID));
        assert!(!table.has_children(child));
    }

    #[test]
    fn rusage_is_the_arm64_layout() {
        let bytes = Rusage {
            utime_ns: 2_000_000_000 + 250_000,
            stime_ns: 0,
            maxrss_kb: 640,
        }
        .to_bytes();
        assert_eq!(u64::from_le_bytes(bytes[0..8].try_into().unwrap()), 2);
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 250);
        assert_eq!(u64::from_le_bytes(bytes[32..40].try_into().unwrap()), 640);
        assert_eq!(u64::from_le_bytes(bytes[136..144].try_into().unwrap()), 0);
    }

    #[test]
    fn a_stop_is_reported_even_after_the_child_continued() {
        let mut table = table();
        let child = table.insert_child(100);
        assert!(table.mark_stopped(child, signal::SIGTTIN));
        // SIGCONT arrives before the parent ever asked: the stop event must not be lost.
        assert!(table.mark_running(child));
        let Ok(WaitOutcome::Reaped(stop)) = table.wait(100, -1, wait::WUNTRACED, true) else {
            panic!("expected the queued stop");
        };
        assert_eq!(stop.status, (signal::SIGTTIN << 8) | STOPPED_STATUS_MARKER);
        assert_eq!(stop.si_code, CLD_STOPPED);
        let Ok(WaitOutcome::Reaped(cont)) =
            table.wait(100, -1, wait::WCONTINUED | wait::WUNTRACED, true)
        else {
            panic!("expected the queued continue");
        };
        assert_eq!(cont.status, CONTINUED_STATUS);
        assert_eq!(cont.si_code, CLD_CONTINUED);
        assert_eq!(
            table.wait(100, -1, wait::WUNTRACED, true),
            Ok(WaitOutcome::WouldBlock)
        );
    }

    #[test]
    fn a_continue_the_table_did_not_see_stopped_is_still_reported() {
        let mut table = table();
        let child = table.insert_child(100);
        assert!(table.mark_continued(child));
        let Ok(WaitOutcome::Reaped(cont)) = table.wait(100, -1, wait::WCONTINUED, true) else {
            panic!("expected the continue");
        };
        assert_eq!(cont.status, CONTINUED_STATUS);
        assert_eq!(
            table.wait(100, -1, wait::WCONTINUED, true),
            Ok(WaitOutcome::WouldBlock)
        );
    }

    #[test]
    fn a_forked_space_has_the_same_pages_and_break() {
        let mut source = VmSpace::new();
        source.map_fixed(0x40_0000, 0x2000, Perms::RW).unwrap();
        source.write(0x40_0000, &[0xaa, 0xbb, 0xcc, 0xdd]).unwrap();
        source.mprotect(0x40_0000, 0x2000, Perms::RX).unwrap();
        source.map_fixed(0x50_0000, 0x1000, Perms::RW).unwrap();
        source.set_brk_base(0x60_0000).unwrap();
        source.brk(0x60_2000);

        let mut copy = copy_space(&source).unwrap();
        let mut bytes = [0u8; 8];
        copy.read(0x40_0000, &mut bytes).unwrap();
        assert_eq!(&bytes[..4], &[0xaa, 0xbb, 0xcc, 0xdd]);
        assert_eq!(copy.brk_base(), 0x60_0000);
        assert_eq!(copy.brk_current(), 0x60_2000);
        assert_eq!(copy.find_vma(0x40_0000).map(|v| v.perms), Some(Perms::RX));
        assert_eq!(
            copy.write(0x40_0000, &[0]).unwrap_err().kind,
            rox_mem::MemErrorKind::Permission
        );
    }

    #[test]
    fn a_traced_child_reports_ptrace_stops_without_wuntraced() {
        let mut table = table();
        let child = table.insert_child(100);
        table.set_traced(child, true);
        assert!(table.mark_ptrace_stopped(child, signal::SIGTRAP | 0x80));
        assert_eq!(table.wait(100, -1, 0, true), {
            let signal = signal::SIGTRAP | 0x80;
            Ok(WaitOutcome::Reaped(ReapedChild {
                pid: child,
                status: ((signal & 0xff) << 8) | STOPPED_STATUS_MARKER,
                si_status: signal::SIGTRAP,
                si_code: CLD_TRAPPED,
                rusage: Rusage::default(),
            }))
        });
        // The stop is consumed once; the tracee stays stopped until the tracer resumes it.
        assert_eq!(table.wait(100, -1, 0, true), Ok(WaitOutcome::WouldBlock));
        assert!(table.resume_ptrace(child));
        assert_eq!(table.status(child), Some(ProcStatus::Running));
        assert_eq!(table.wait(100, -1, 0, true), Ok(WaitOutcome::WouldBlock));
        assert!(table.mark_ptrace_stopped(child, signal::SIGTRAP));
        let Ok(WaitOutcome::Reaped(step)) = table.wait(100, -1, 0, true) else {
            panic!("expected the single-step stop");
        };
        assert_eq!(step.status, (signal::SIGTRAP << 8) | STOPPED_STATUS_MARKER);
        assert_eq!(step.si_code, CLD_TRAPPED);
        table.set_traced(child, false);
    }

    #[test]
    fn an_event_stop_keeps_its_event_in_the_wait_status_high_byte() {
        let mut table = table();
        let child = table.insert_child(100);
        table.set_traced(child, true);
        // PTRACE_EVENT_EXEC is SIGTRAP | (4 << 8).
        let signal = signal::SIGTRAP | (crate::ptrace::event::EXEC as i32) << 8;
        assert!(table.mark_ptrace_stopped(child, signal));
        let Ok(WaitOutcome::Reaped(stop)) = table.wait(100, -1, 0, true) else {
            panic!("expected the exec event");
        };
        assert_eq!(stop.status & 0xff, STOPPED_STATUS_MARKER);
        // WSTOPSIG is still SIGTRAP; the event lives in the high byte of status >> 8.
        assert_eq!((stop.status >> 8) & 0xff, signal::SIGTRAP);
        assert_eq!(stop.status >> 8, signal);
        assert_eq!(stop.si_status, signal::SIGTRAP);
        assert_eq!(stop.si_code, CLD_TRAPPED);
    }

    #[test]
    fn an_auto_attached_tracee_is_waitable_without_being_a_child() {
        let mut table = table();
        // An automatically attached fork child keeps its real parent (200), which may not even
        // be the tracer; the tracer still waits for its stops and exit.
        let tracee = table.insert_child(200);
        table.set_traced(tracee, true);
        assert!(table.mark_ptrace_stopped(tracee, signal::SIGSTOP));
        assert_eq!(table.wait(100, tracee as i32, 0, true), Err(host::ECHILD));
        let Ok(WaitOutcome::Reaped(stop)) =
            table.wait_tracing(100, tracee as i32, 0, true, &[tracee])
        else {
            panic!("expected the auto-attached stop");
        };
        assert_eq!(stop.pid, tracee);
        assert_eq!((stop.status >> 8) & 0xff, signal::SIGSTOP);
        assert_eq!(
            table.wait_tracing(100, tracee as i32, wait::WNOHANG, true, &[tracee]),
            Ok(WaitOutcome::WouldBlock)
        );
        table.mark_exited(
            tracee,
            ProcStatus::Exited {
                code: 7,
                signal: None,
            },
            Rusage::default(),
        );
        let Ok(WaitOutcome::Reaped(exit)) =
            table.wait_tracing(100, tracee as i32, 0, true, &[tracee])
        else {
            panic!("expected the tracee exit");
        };
        assert_eq!(exit.status, 7 << 8);
        assert_eq!(
            table.wait_tracing(100, tracee as i32, 0, true, &[tracee]),
            Err(host::ECHILD)
        );
    }
}
