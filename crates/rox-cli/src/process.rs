//! Guest processes for the T1 and T2 dispatchers: the host-fork bridge.
//!
//! The T1/T2 dispatchers run the guest in the emulator's own host process against an
//! identity-mapped [`HostSpace`]. Two identity-mapped address spaces cannot coexist in one host
//! process, so a guest process created by `fork`/clone-without-`CLONE_VM` becomes a real host
//! process: [`rox_linux_user::hostproc::fork`] duplicates the emulator, which gives the child a
//! private copy-on-write address space, its own descriptor table, its own signal state and its
//! own JIT caches (the dispatcher drops the inherited, shared-memfd code cache in the child).
//! The guest pid is the host pid, so `wait4`/`waitid` map onto `waitpid(2)` and a signal sent to
//! another guest process is delivered with the host `kill(2)`.
//!
//! # What the bridge owns
//!
//! * a [`ProcessTable`] of direct children: fork records the host pid, reap records the exit
//!   status, and the table's own matching rules implement the `wait4`/`waitid` selectors,
//!   including the stopped (`WUNTRACED`) and continued (`WCONTINUED`) events;
//! * a controlling-terminal model (`TIOCSCTTY`/`TIOCGPGRP`/`TIOCSPGRP`/`TIOCNOTTY` and
//!   `/dev/tty`) with one foreground process group per terminal, the `SIGTTIN`/`SIGTTOU`
//!   stop rules and `SIGHUP`+`SIGCONT` on a session leader's exit;
//! * the vfork notification pipe: a vfork parent is suspended until its child execs (one byte on
//!   the pipe) or exits (end of file), exactly like the T0 runner's `WaitKind::Vfork`;
//! * counters reported by the verbose stats line.
//!
//! # Controlling terminals and job control
//!
//! The guest model owns sessions, process groups and the controlling terminal, and decides
//! every access rule. Because guest pids, groups and sessions *are* host ones under the
//! bridge, a successful guest `TIOCSPGRP` (and `TIOCSCTTY`) is then mirrored onto the host
//! terminal on a best-effort basis: the kernel's line discipline sends Ctrl-C, Ctrl-Z and
//! `SIGWINCH` to the host foreground group, which must be the guest's foreground job for an
//! interactive shell's job control to work. The mirror fails harmlessly when the terminal is
//! not the host session's controlling terminal (a pty that is merely the guest's stdin), and
//! a group that a sibling formed behind this process's table (a later pipeline stage joining
//! an earlier one) is accepted when the host kernel accepts it. A terminal is identified by the `rdev` of
//! the host character device behind the guest descriptor, exactly like
//! [`rox_linux_user::tty`] in the T0 runner. The bridge keeps a duplicate of the descriptor so
//! `/dev/tty` survives the guest closing its own descriptors.
//!
//! `fork` copies this model. Because the session's foreground group and owner can change after
//! a child has already forked, the root also maps one small `MAP_SHARED` block (inherited by
//! every fork child) holding each terminal's session and foreground group; a `TIOCSPGRP` in
//! the parent is therefore visible to a child at its next syscall. The descriptor duplicates
//! stay per-process.
//!
//! A background read (or a `TOSTOP` write) stops the calling *host* process with the guest's
//! `SIGTTIN`/`SIGTTOU` default action, so the parent sees a real `WIFSTOPPED` status with the
//! right `WSTOPSIG`; `SIGCONT` resumes it and the interrupted syscall returns `EINTR`, exactly
//! as in the T0 runner. A caught or blocked job-control signal follows the T0 rules instead:
//! a caught handler runs and an ignored/blocked signal or an orphaned group produces `EIO`.
//! The parent's `wait4`/`waitid` harvest the host's `WNOHANG|WUNTRACED|WCONTINUED` events and
//! re-encode them as `(SIGTTIN << 8) | 0x7f`, `0xffff`, and the matching `CLD_STOPPED` /
//! `CLD_CONTINUED` `siginfo` codes.
//!
//! A session leader's exit (normal return, `_exit`, a fatal signal or `TIOCNOTTY`) sends
//! `SIGHUP` and then `SIGCONT` to the foreground group before detaching the terminal.
//!
//! # Cost
//!
//! A fork is a real host `fork`: the kernel copies page tables copy-on-write and the child then
//! drops and rebuilds its JIT context. That is much cheaper than snapshotting the identity
//! mapping by hand but more expensive than a T0 `CowSpace` fork, because the child has to
//! re-translate the blocks it executes. `crates/rox-cli/tests/pipelines.rs` measures a
//! four-stage `sh -c 'true | true | true | true'` pipeline under T0, T1 and T2 and against
//! qemu-aarch64; the absolute numbers are host-dependent and are printed by that test rather
//! than asserted.
//!
//! # Limits
//!
//! * Process groups and sessions are modelled in the table and mirrored to the host on a
//!   best-effort basis; a group signal is delivered by iterating the table's live members rather
//!   than by a host group kill, so it never reaches a process outside this guest.
//! * A child that dies from a signal terminates its host process with that signal, so `wait4`
//!   reports `WIFSIGNALED` and the guest's signal number. `SIGSTOP`/`SIGTSTP`/`SIGTTIN`/
//!   `SIGTTOU` stop the host process, and `wait4(WUNTRACED)`/`waitid(WSTOPPED)` report that
//!   stop; `SIGCONT` resumes it and `WCONTINUED` reports the resume.
//! * A signal sent to *another* guest process is a host signal, so only the default action is
//!   faithful: a caught handler in the target guest does not run (and a catching process dies
//!   anyway). This is why the hangup test uses a default-disposition child, and why a shell
//!   running under T1/T2 should let its jobs use default signal dispositions for cross-process
//!   signals. Signals sent by a process to itself stay on the emulated path.
//! * The foreground-group and terminal-owner state is shared, but a `setpgid` that only the
//!   *child* performs is not reflected in the parent's table until the parent also calls
//!   `setpgid` (as a shell does). `TIOCSPGRP` validates the target group against the caller's
//!   table, so a group invented behind the parent's back is rejected.
//! * At most eight controlling terminals are tracked in the shared block. A run that opens more
//!   keeps working in the process that acquired the extra terminal, but a child that forked
//!   before the acquisition cannot learn about it.
//! * Orphan detection for a forked process uses the parent tuple recorded at fork and treats
//!   the parent as alive while `kill(ppid, 0)` succeeds. A grandchild whose parent stays in the
//!   same process group is conservatively treated as orphaned when no direct member has a parent
//!   outside the group; T0's full table is exact here.
//! * A stopped vfork child leaves the vfork parent waiting on the notification pipe until the
//!   child is continued and execs or exits; a stop is not forwarded through that pipe.
//! * `fork` requires a single-threaded host process. Guest threads are cooperative and run on
//!   one host thread, so this holds; a guest cannot fork from a host thread other than the one
//!   executing translated code.
//! * A child inherits the code cache's shared memfd mapping; the dispatcher resets its JIT
//!   context immediately after the fork so the child never patches a block the parent may also
//!   execute. The guest image itself is not reloaded: the host's copy-on-write pages are the
//!   child's private address space.
//! * A guest range mapped with `MAP_SHARED` is not private: before the fork it is remapped onto
//!   `MAP_SHARED` pages of a per-process memfd, so parent and child alias it and either side
//!   observes the other's stores. All other guest pages keep the host kernel's per-process
//!   copy-on-write behaviour. A shared mapping created after a fork is invisible to the child,
//!   exactly as on Linux.
//! * `vfork` copies the address space (like the T0 runner) instead of sharing it until exec; the
//!   suspended parent observes the child's exec through a pipe, not the child's stores.
//!   `CLONE_CHILD_CLEARTID` on a fork-like clone is accepted and ignored (a process exit does
//!   not clear a child-tid word).
//! * A blocked `wait4` can only be woken by a *direct* child: the host sleeps in one
//!   `waitpid(-1)` when no guest thread can run. That is enough for a shell pipeline, whose
//!   stages are direct children, but a guest that waits while a grandchild feeds a pipe can
//!   deadlock; run such a guest under T0.
//! * An exec whose ELF header is invalid fails with ENOEXEC before the old address space is
//!   touched, which is what a shell's script fallback relies on. A dynamic-loader failure after
//!   the new mappings replaced the old ones (a missing interpreter or library) reports its
//!   errno but leaves the process without a usable image; T0, which can load into a fresh space
//!   first, does not have that window.

use rox_linux_user::hostproc::{self, Forked, HostExit};
use rox_linux_user::process::{self, CLD_EXITED, ProcessTable, ReapedChild, Rusage, WaitOutcome};
use rox_linux_user::signal::{self, SIG_DFL, SIG_IGN, SigInfo};
use rox_linux_user::syscall::{SyscallOutcome, Syscalls};
use rox_linux_user::thread::{self, WaitChild, WaitCompletion, WaitKind};
use rox_linux_user::tty::{self, TtyId, TtyState, TtyTable};
use rox_linux_user::{HostSpace, runner};
use rox_mem::Memory;
use rox_state::CpuState;

use crate::threading::Threading;

/// Most bytes of argument and environment strings one execve may carry.
const EXEC_STRING_MAX: usize = 1 << 20;

/// Longest guest path the bridge copies for execve.
const PATH_MAX: usize = 4096;

/// What a process-level interception asks the dispatcher to do.
pub(crate) enum Intercept {
    /// The syscall is complete; the outcome is the generic dispatch result.
    Done(SyscallOutcome),
    /// Replace the calling process's image with this one (execve/execveat).
    Exec(ExecRequest),
}

/// The arguments of a successful `execve`, already copied out of guest memory.
pub(crate) struct ExecRequest {
    /// Host path of the image, with the sysroot overlay applied (in rootfs mode: the canonical
    /// guest path).
    pub path: Vec<u8>,
    /// argv, with argv[0] defaulted to the path.
    pub argv: Vec<String>,
    /// Environment strings.
    pub env: Vec<String>,
}

/// Number of controlling terminals one run can track across its host processes.
const SHARED_TTYS: usize = 8;

/// One controlling terminal in the shared block.
#[repr(C)]
#[derive(Clone, Copy)]
struct SharedTtyEntry {
    id: u64,
    session: u32,
    fg_pgrp: u32,
    valid: u32,
    reserved: u32,
}

/// The `MAP_SHARED` block every host process of one guest run maps.
///
/// A `fork` copies ordinary heap memory, so a foreground-group change made by the parent
/// after the fork would never reach a child that is already running. The bridge therefore
/// keeps the session and foreground group of each controlling terminal here: the root maps
/// the block once, every fork child inherits the mapping, and a `TIOCSPGRP`/`TIOCSCTTY` in
/// any process is immediately visible to the others. Descriptor duplication and `/dev/tty`
/// stay per-process in [`TtyTable`].
#[repr(C)]
struct SharedTtyHeader {
    entries: [SharedTtyEntry; SHARED_TTYS],
}

/// The mapped shared block and its volatile accessors.
struct SharedTtys {
    header: *mut SharedTtyHeader,
}

impl SharedTtys {
    /// Map and zero one block for this run, or `None` when the host refuses.
    fn new() -> Option<SharedTtys> {
        let bytes = core::mem::size_of::<SharedTtyHeader>();
        let header = hostproc::map_shared_zeroed(bytes).ok()? as *mut SharedTtyHeader;
        Some(SharedTtys { header })
    }

    fn entry(&self, index: usize) -> SharedTtyEntry {
        // SAFETY: index is bounded by SHARED_TTYS and the mapping holds a whole header.
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!((*self.header).entries[index])) }
    }

    fn set_entry(&self, index: usize, entry: SharedTtyEntry) {
        // SAFETY: as for `entry`; a volatile store keeps the writes out of a compiler cache
        // that the other host processes sharing the mapping cannot see.
        unsafe {
            core::ptr::write_volatile(
                core::ptr::addr_of_mut!((*self.header).entries[index]),
                entry,
            )
        }
    }

    /// The entry for terminal `id`, with its slot.
    fn get(&self, id: u64) -> Option<(usize, SharedTtyEntry)> {
        (0..SHARED_TTYS)
            .map(|index| (index, self.entry(index)))
            .find(|(_, entry)| entry.valid != 0 && entry.id == id)
    }

    /// The terminal owned by `session`, if any.
    fn for_session(&self, session: u32) -> Option<(u64, u32)> {
        (0..SHARED_TTYS)
            .map(|index| self.entry(index))
            .find(|entry| entry.valid != 0 && entry.session == session)
            .map(|entry| (entry.id, entry.fg_pgrp))
    }

    /// Insert or replace one terminal's state.
    fn upsert(&self, id: u64, session: u32, fg_pgrp: u32) {
        let mut slot = None;
        let mut empty = None;
        for index in 0..SHARED_TTYS {
            let entry = self.entry(index);
            if entry.valid != 0 && entry.id == id {
                slot = Some(index);
                break;
            }
            if entry.valid == 0 && empty.is_none() {
                empty = Some(index);
            }
        }
        let index = slot.or(empty);
        if let Some(index) = index {
            self.set_entry(
                index,
                SharedTtyEntry {
                    id,
                    session,
                    fg_pgrp,
                    valid: 1,
                    reserved: 0,
                },
            );
        }
    }

    /// Update the foreground group of an existing terminal.
    fn set_foreground(&self, id: u64, fg_pgrp: u32) {
        if let Some((index, mut entry)) = self.get(id) {
            entry.fg_pgrp = fg_pgrp;
            self.set_entry(index, entry);
        }
    }

    /// Remove a terminal from the shared block.
    fn remove(&self, id: u64) {
        if let Some((index, mut entry)) = self.get(id) {
            entry.valid = 0;
            self.set_entry(index, entry);
        }
    }
}

/// The process's parent as it was when this process was forked.
///
/// A forked host process has no record of its parent in its own table, but POSIX's
/// orphaned-process-group rule needs to know whether the parent lives in a different process
/// group of the same session. The bridge remembers that tuple at fork time and treats the
/// parent as alive while `kill(ppid, 0)` succeeds.
#[derive(Clone, Copy)]
struct ParentInfo {
    ppid: u32,
    pgid: u32,
    sid: u32,
}

/// A vfork parent waiting for its child's exec or exit.
struct VforkPending {
    child: u32,
    read_fd: i32,
}

/// Per-process state for the host-fork bridge.
pub(crate) struct ProcessBridge {
    /// Guest pid of this process, which is also its host pid.
    pid: u32,
    /// Direct children and unreaped exit statuses.
    table: ProcessTable,
    /// The vfork child this process is suspended for, when one is pending.
    vfork: Option<VforkPending>,
    /// In a vfork child, the pipe end that reports the exec to the parent.
    notify_fd: Option<i32>,
    /// Set when the child of a fork has to rebuild its JIT caches.
    reset_jit: bool,
    /// Whether this is the host process that started the run (only it dumps AOT caches).
    root: bool,
    /// Successful fork-like clones.
    forks: u64,
    /// Successful execve/execveat calls.
    execs: u64,
    /// Controlling terminals of this process's sessions, with a descriptor kept for /dev/tty.
    ttys: TtyTable,
    /// The block shared with every fork child, when the host could map it.
    shared: Option<SharedTtys>,
    /// This process's parent at fork time, for the orphaned-group test.
    parent: Option<ParentInfo>,
    /// Session id of this process, kept in the bridge so a `Drop` can hang the terminal up.
    sid: u32,
    /// Set by a non-leader `TIOCNOTTY`: this process stays detached even though its session
    /// still owns the terminal, so the next sync must not re-adopt it from the shared block.
    detached: bool,
}

impl ProcessBridge {
    /// The bridge for the process that started the run.
    pub(crate) fn new_root() -> ProcessBridge {
        let pid = hostproc::pid();
        let ppid = hostproc::ppid();
        ProcessBridge {
            pid,
            table: ProcessTable::new(pid, ppid),
            vfork: None,
            notify_fd: None,
            reset_jit: false,
            root: true,
            forks: 0,
            execs: 0,
            ttys: TtyTable::default(),
            shared: SharedTtys::new(),
            parent: None,
            sid: pid,
            detached: false,
        }
    }

    /// Guest pid of this process.
    pub(crate) fn pid(&self) -> u32 {
        self.pid
    }

    /// Whether this process is the run's original host process.
    pub(crate) fn is_root(&self) -> bool {
        self.root
    }

    /// Whether this process has a child that has not been reaped.
    pub(crate) fn has_live_children(&self) -> bool {
        self.table.has_live_children(self.pid)
    }

    /// Whether a vfork parent is suspended waiting for its child's exec or exit.
    pub(crate) fn vfork_pending(&self) -> bool {
        self.vfork.is_some()
    }

    /// Fork-like clones performed in this process.
    pub(crate) fn forks(&self) -> u64 {
        self.forks
    }

    /// Execs performed in this process.
    pub(crate) fn execs(&self) -> u64 {
        self.execs
    }

    /// Take the "the JIT context must be rebuilt" flag set by a fork child or an exec.
    pub(crate) fn take_reset(&mut self) -> bool {
        core::mem::take(&mut self.reset_jit)
    }

    /// Ask the dispatcher to rebuild its JIT context before the next translated unit.
    pub(crate) fn request_reset(&mut self) {
        self.reset_jit = true;
    }

    /// Adopt the host terminal behind the initial process's stdio as its controlling terminal.
    ///
    /// This reproduces a login session, exactly like the T0 runner: `rox run /bin/sh` starts
    /// the shell as a session leader with a foreground group and a working `/dev/tty`, without
    /// the shell calling `TIOCSCTTY` (which it does not). `ROX_NO_CTTY` skips the adoption for
    /// tests of the acquisition rules.
    pub(crate) fn adopt_host_terminal(&mut self, syscalls: &mut Syscalls) {
        if std::env::var_os("ROX_NO_CTTY").is_some() || syscalls.process.ctty.is_some() {
            return;
        }
        let sid = syscalls.process.sid;
        let pid = self.pid;
        let mut found = None;
        for fd in 0..3 {
            if let Some(host_fd) = syscalls.fds.get(fd)
                && let Some(id) = tty::tty_id(host_fd)
            {
                found = Some((host_fd, id));
                break;
            }
        }
        let Some((host_fd, id)) = found else {
            return;
        };
        let Ok(owned) = hostproc::dup_fd(host_fd, true) else {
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
        if let Some(shared) = &self.shared {
            shared.upsert(id, sid, pid);
        }
        self.table.set_ctty(pid, Some(id));
        syscalls.process.ctty = Some(id);
        syscalls.process.fg_pgrp = pid;
    }

    /// Refresh this process's view of its session's controlling terminal.
    ///
    /// The authoritative session/foreground state is the shared block (or, without one, this
    /// process's [`TtyTable`]); [`ProcessState`](rox_linux_user::ProcessState) only carries the
    /// mirrors the syscall layer reads. Called before every dispatch so a `TIOCSPGRP` in the
    /// parent, a `setsid` or a hangup is visible to a child that forked earlier.
    pub(crate) fn sync_tty_state(&mut self, syscalls: &mut Syscalls) {
        let pid = self.pid;
        let sid = syscalls.process.sid;
        let pgid = syscalls.process.pgid;
        let mut ctty = self
            .table
            .get(pid)
            .and_then(|record| record.ctty)
            .or(syscalls.process.ctty);
        let has_shared = self.shared.is_some();
        let mut fg_pgrp = None;
        if let Some(id) = ctty {
            let shared_entry = self
                .shared
                .as_ref()
                .and_then(|shared| shared.get(id))
                .map(|(_, entry)| entry);
            match shared_entry {
                Some(entry) if !has_shared || entry.session == sid => {
                    fg_pgrp = Some(entry.fg_pgrp);
                    if self.ttys.get(id).is_none() {
                        self.ensure_local_tty(id, syscalls);
                    }
                }
                Some(_) => {
                    // The terminal moved to another session.
                    ctty = None;
                }
                None if has_shared => {
                    // Hung up: drop the stale descriptor and the session binding.
                    self.ttys.remove(id);
                    ctty = None;
                }
                None => {
                    if let Some(state) = self.ttys.get(id) {
                        fg_pgrp = Some(state.fg_pgrp);
                    } else {
                        ctty = None;
                    }
                }
            }
        }
        let session_entry = if ctty.is_none() && has_shared && !self.detached {
            self.shared
                .as_ref()
                .and_then(|shared| shared.for_session(sid))
        } else {
            None
        };
        if let Some((id, shared_fg)) = session_entry
            && self.ensure_local_tty(id, syscalls)
        {
            ctty = Some(id);
            fg_pgrp = Some(shared_fg);
        }
        if let Some(id) = ctty
            && let Some(state) = self.ttys.get_mut(id)
        {
            if let Some(fg) = fg_pgrp {
                state.fg_pgrp = fg;
            }
            fg_pgrp = Some(state.fg_pgrp);
        }
        self.table.set_ctty(pid, ctty);
        let orphaned = self.orphaned_group(syscalls, pgid);
        let process = &mut syscalls.process;
        process.ctty = ctty;
        process.fg_pgrp = fg_pgrp.unwrap_or(pgid);
        process.pgrp_orphaned = orphaned;
    }

    /// Make sure this process owns a descriptor duplicate for terminal `id`.
    ///
    /// A fork child inherits its parent's [`TtyTable`], so this is only needed when the
    /// terminal was adopted after the fork: the child still has a descriptor for it (its
    /// stdin, normally), and the session sharing the terminal tells it which device to use.
    fn ensure_local_tty(&mut self, id: TtyId, syscalls: &Syscalls) -> bool {
        if self.ttys.get(id).is_some() {
            return true;
        }
        let Some((_, session, fg_pgrp)) = self
            .shared
            .as_ref()
            .and_then(|shared| shared.get(id))
            .map(|(_, entry)| (entry.id, entry.session, entry.fg_pgrp))
        else {
            return false;
        };
        let host_fd = syscalls
            .fds
            .host_fds()
            .find(|(_, host_fd)| tty::tty_id(*host_fd) == Some(id))
            .map(|(_, host_fd)| host_fd);
        let Some(host_fd) = host_fd else {
            return false;
        };
        let Ok(owned) = hostproc::dup_fd(host_fd, true) else {
            return false;
        };
        self.ttys.insert(
            id,
            TtyState {
                session,
                fg_pgrp,
                fd: owned,
            },
        );
        true
    }

    /// Set the foreground process group of terminal `id`.
    fn set_foreground_pgrp(&mut self, id: TtyId, pgrp: u32, syscalls: &mut Syscalls) {
        if let Some(state) = self.ttys.get_mut(id) {
            state.fg_pgrp = pgrp;
        }
        if let Some(shared) = &self.shared {
            shared.set_foreground(id, pgrp);
        }
        syscalls.process.fg_pgrp = pgrp;
    }

    /// Give up this process's controlling terminal without hanging the session up.
    fn clear_current_ctty(&mut self, syscalls: &mut Syscalls) {
        self.table.set_ctty(self.pid, None);
        self.detached = true;
        syscalls.process.ctty = None;
        syscalls.process.fg_pgrp = syscalls.process.pgid;
    }

    /// Hang the session's terminal up: `SIGHUP` then `SIGCONT` to the foreground group.
    ///
    /// This is what a session leader's exit or `TIOCNOTTY` does. Only direct children are
    /// visible in this process's table, so a foreground grandchild is signalled only when its
    /// own session leader (the one exiting) knows it. A `Drop` calls this for a leader that
    /// returns normally; the signal-death path calls it explicitly because a `Drop` never runs
    /// when the host process terminates itself with a signal.
    pub(crate) fn hangup_session(&mut self) {
        if self.pid != self.sid {
            return;
        }
        let sid = self.sid;
        let Some((id, fg_pgrp)) = self
            .shared
            .as_ref()
            .and_then(|shared| shared.for_session(sid))
            .or_else(|| {
                self.ttys
                    .for_session(sid)
                    .map(|(id, state)| (id, state.fg_pgrp))
            })
        else {
            return;
        };
        let targets: Vec<u32> = self
            .table
            .records()
            .iter()
            .filter(|record| {
                !record.status.is_exited() && record.pgid == fg_pgrp && record.pid != self.pid
            })
            .map(|record| record.pid)
            .collect();
        for target in targets {
            let _ = hostproc::kill(target as i32, signal::SIGHUP);
            let _ = hostproc::kill(target as i32, signal::SIGCONT);
        }
        if let Some(shared) = &self.shared {
            shared.remove(id);
        }
        self.ttys.remove(id);
        self.table.set_ctty(self.pid, None);
    }

    /// Whether process group `pgid` is orphaned in the POSIX sense.
    ///
    /// The bridge's table knows this process and its direct children. This process's own
    /// parent lives in another host process, so its group and session (recorded at fork) stand
    /// in for the missing parent record while `kill(ppid, 0)` shows it is still around.
    fn orphaned_group(&self, syscalls: &Syscalls, pgid: u32) -> bool {
        let sid = syscalls.process.sid;
        for record in self.table.records() {
            if record.pgid != pgid || record.status.is_exited() {
                continue;
            }
            if record.pid == self.pid {
                if let Some(parent) = self.parent
                    && parent.sid == sid
                    && parent.pgid != pgid
                    && hostproc::kill(parent.ppid as i32, 0).is_ok()
                {
                    return false;
                }
            } else if let Some(parent) = self.table.get(record.ppid)
                && !parent.status.is_exited()
                && parent.pgid != pgid
                && parent.sid == sid
            {
                return false;
            }
        }
        // No member keeps the group alive from outside it, so it is orphaned (POSIX also
        // treats an empty group as orphaned, since nobody could continue it).
        true
    }

    /// Linux's `tty_check_change` for `TIOCSPGRP` and terminal-mode changes.
    ///
    /// An ignored or blocked `SIGTTOU` lets the change proceed; an orphaned group gets `EIO`;
    /// otherwise the caller is stopped by `SIGTTOU` (or runs a caught handler and sees
    /// `EINTR`).
    fn check_tty_change(&mut self, id: TtyId, syscalls: &mut Syscalls) -> Result<(), i32> {
        let (ctty, pgid, fg_pgrp) = (
            syscalls.process.ctty,
            syscalls.process.pgid,
            syscalls.process.fg_pgrp,
        );
        if ctty != Some(id) || pgid == fg_pgrp {
            return Ok(());
        }
        let action = syscalls.process.signals.action(signal::SIGTTOU);
        let ignored = action.handler == signal::SIG_IGN;
        let caught = action.handler != signal::SIG_IGN && action.handler != signal::SIG_DFL;
        let blocked = syscalls.process.signals.blocked(signal::SIGTTOU);
        let orphaned = self.orphaned_group(syscalls, pgid);
        match tty::change_access(ignored || blocked, orphaned) {
            tty::TtyAccess::Foreground => Ok(()),
            tty::TtyAccess::Eio => Err(hostproc::errno::EIO),
            tty::TtyAccess::Stop(signo) => {
                if caught {
                    syscalls
                        .process
                        .queue_process_signal(SigInfo::kernel(signo));
                } else {
                    syscalls.process.request_job_stop(signo);
                }
                Err(hostproc::errno::EINTR)
            }
        }
    }

    /// Handle the controlling-terminal ioctls; `None` lets the generic dispatcher see the
    /// request (`TCGETS`, `TIOCGWINSZ` and the rest).
    pub(crate) fn tty_ioctl(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        fd: i32,
        request: u64,
        arg: u64,
    ) -> Option<Intercept> {
        let request = request as i64;
        if !matches!(
            request,
            tty::TIOCSCTTY | tty::TIOCGPGRP | tty::TIOCSPGRP | tty::TIOCNOTTY
        ) {
            return None;
        }
        Some(Intercept::Done(
            match self.tty_ioctl_inner(mem, syscalls, fd, request, arg) {
                Ok(value) => SyscallOutcome::Value(value),
                Err(errno) => SyscallOutcome::Errno(errno),
            },
        ))
    }

    fn tty_ioctl_inner(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        fd: i32,
        request: i64,
        arg: u64,
    ) -> Result<u64, i32> {
        use hostproc::errno as host_errno;
        let pid = self.pid;
        let sid = syscalls.process.sid;
        let pgid = syscalls.process.pgid;
        let euid = syscalls.process.euid;
        let host_fd = syscalls.fds.get(fd).ok_or(host_errno::EBADF)?;
        let id = tty::tty_id(host_fd).ok_or(host_errno::ENOTTY)?;
        let owner = self
            .shared
            .as_ref()
            .and_then(|shared| shared.get(id))
            .map(|(_, entry)| (entry.session, entry.fg_pgrp))
            .or_else(|| {
                self.ttys
                    .get(id)
                    .map(|state| (state.session, state.fg_pgrp))
            });
        match request {
            tty::TIOCSCTTY => {
                // arg 1 steals the terminal from another session and needs CAP_SYS_ADMIN;
                // without capabilities every other value is EPERM, as in tiocsctty.
                if (arg == 1 && euid != 0) || arg > 1 {
                    return Err(host_errno::EPERM);
                }
                if pid != sid {
                    return Err(host_errno::EPERM);
                }
                if let Some((owner_session, owner_fg)) = owner {
                    if owner_session == sid {
                        // Already this session's terminal: leave the foreground group alone.
                        if self.ttys.get(id).is_none() {
                            self.attach_terminal(id, host_fd, sid, owner_fg, syscalls)?;
                        } else {
                            self.table.set_ctty(pid, Some(id));
                            syscalls.process.ctty = Some(id);
                            syscalls.process.fg_pgrp = owner_fg;
                        }
                        return Ok(0);
                    }
                    if arg == 0 {
                        return Err(host_errno::EPERM);
                    }
                    self.detach_terminal(owner_session);
                } else if self
                    .shared
                    .as_ref()
                    .and_then(|shared| shared.for_session(sid))
                    .is_some()
                    || self.ttys.for_session(sid).is_some()
                {
                    // Without CAP_SYS_ADMIN a session cannot replace its terminal either.
                    if arg == 0 {
                        return Err(host_errno::EPERM);
                    }
                    self.detach_terminal(sid);
                }
                self.attach_terminal(id, host_fd, sid, pgid, syscalls)?;
                // Mirror it on the host (guest setsid is a host setsid), so the kernel sends
                // this terminal's job-control signals to the guest session.
                let _ = hostproc::tiocsctty_host(host_fd);
                Ok(0)
            }
            tty::TIOCGPGRP => {
                let Some((owner_session, fg_pgrp)) = owner else {
                    return Err(host_errno::ENOTTY);
                };
                if owner_session != sid {
                    return Err(host_errno::ENOTTY);
                }
                if arg == 0 {
                    return Err(host_errno::EFAULT);
                }
                mem.write(arg, &(fg_pgrp as i32).to_le_bytes())
                    .map_err(|_| host_errno::EFAULT)?;
                Ok(0)
            }
            tty::TIOCSPGRP => {
                if arg == 0 {
                    return Err(host_errno::EFAULT);
                }
                let mut buf = [0u8; 4];
                mem.read(arg, &mut buf).map_err(|_| host_errno::EFAULT)?;
                let pgrp = i32::from_le_bytes(buf);
                if pgrp < 0 {
                    return Err(host_errno::EINVAL);
                }
                let Some((owner_session, _)) = owner else {
                    return Err(host_errno::ENOTTY);
                };
                if owner_session != sid {
                    return Err(host_errno::ENOTTY);
                }
                self.check_tty_change(id, syscalls)?;
                // Linux's tiocspgrp only asks that the group exists in the caller's session; an
                // orphaned target group is fine (a session leader's own group always is one).
                if pgrp == 0 {
                    return Err(host_errno::EPERM);
                }
                // Guest pids, groups and sessions are host ones under the bridge, so the host
                // terminal follows: Ctrl-C/Ctrl-Z/SIGWINCH then reach the guest's job.
                let host = hostproc::tcsetpgrp_host(host_fd, pgrp);
                // This table only knows this process's own children, so a group a sibling
                // formed (the second stage of a shell pipeline joining the first stage's
                // group) is unknown here; the host kernel, which checked the group against
                // the session, is then the authority.
                if !self.table.group_in_session(pgrp as u32, sid) && host.is_err() {
                    return Err(host_errno::EPERM);
                }
                self.set_foreground_pgrp(id, pgrp as u32, syscalls);
                Ok(0)
            }
            tty::TIOCNOTTY => {
                let Some((owner_session, _)) = owner else {
                    return Err(host_errno::ENOTTY);
                };
                if owner_session != sid {
                    return Err(host_errno::ENOTTY);
                }
                if pid == sid {
                    self.hangup_session();
                    self.detached = true;
                    syscalls.process.ctty = None;
                    syscalls.process.fg_pgrp = pgid;
                } else {
                    self.clear_current_ctty(syscalls);
                }
                Ok(0)
            }
            _ => Err(host_errno::ENOTTY),
        }
    }

    /// Park the whole host process for a job-control stop, returning when `SIGCONT` resumes it.
    ///
    /// The stop is the host kernel's own stop: the parent observes it through
    /// `waitpid(WUNTRACED)`, and `WCONTINUED` reports the resume. After resuming, pending stop
    /// signals are discarded and a caught `SIGCONT` is queued, exactly like the T0 resumption.
    pub(crate) fn service_job_stop(&mut self, syscalls: &mut Syscalls) -> bool {
        let Some(signo) = syscalls.process.take_job_stop_request() else {
            return false;
        };
        hostproc::stop_self(signo);
        syscalls.process.clear_pending_stops();
        let action = syscalls.process.signals.action(signal::SIGCONT);
        if action.handler != SIG_DFL && action.handler != SIG_IGN {
            syscalls
                .process
                .queue_process_signal(SigInfo::kernel(signal::SIGCONT));
        }
        true
    }

    /// Install `id` as this session's controlling terminal.
    fn attach_terminal(
        &mut self,
        id: TtyId,
        host_fd: i32,
        sid: u32,
        fg_pgrp: u32,
        syscalls: &mut Syscalls,
    ) -> Result<(), i32> {
        let owned = hostproc::dup_fd(host_fd, true)?;
        self.ttys.insert(
            id,
            TtyState {
                session: sid,
                fg_pgrp,
                fd: owned,
            },
        );
        if let Some(shared) = &self.shared {
            shared.upsert(id, sid, fg_pgrp);
        }
        self.table.set_ctty(self.pid, Some(id));
        self.detached = false;
        syscalls.process.ctty = Some(id);
        syscalls.process.fg_pgrp = fg_pgrp;
        Ok(())
    }

    /// Remove terminal state for session `sid` without signalling anybody.
    fn detach_terminal(&mut self, sid: u32) {
        let id = self
            .shared
            .as_ref()
            .and_then(|shared| shared.for_session(sid))
            .map(|(id, _)| id)
            .or_else(|| self.ttys.for_session(sid).map(|(id, _)| id));
        if let Some(id) = id {
            if let Some(shared) = &self.shared {
                shared.remove(id);
            }
            self.ttys.remove(id);
        }
    }

    /// Resolve `openat("/dev/tty")` to the session's controlling terminal.
    pub(crate) fn open_dev_tty(&mut self, syscalls: &mut Syscalls, flags: i32) -> SyscallOutcome {
        use hostproc::errno as host_errno;
        let Some(ctty) = syscalls.process.ctty else {
            return SyscallOutcome::Errno(host_errno::ENXIO);
        };
        if self.ttys.get(ctty).is_none() && !self.ensure_local_tty(ctty, syscalls) {
            return SyscallOutcome::Errno(host_errno::ENXIO);
        }
        let Some(state) = self.ttys.get(ctty) else {
            return SyscallOutcome::Errno(host_errno::ENXIO);
        };
        let cloexec = flags & hostproc::O_CLOEXEC != 0;
        let Ok(host_fd) = hostproc::dup_fd(state.fd, cloexec) else {
            return SyscallOutcome::Errno(host_errno::EMFILE);
        };
        if flags & hostproc::O_NONBLOCK != 0
            && let Err(errno) = hostproc::set_nonblock(host_fd, true)
        {
            hostproc::close(host_fd);
            return SyscallOutcome::Errno(errno);
        }
        match syscalls.fds.install_with_flags(host_fd, 0, cloexec) {
            Ok(fd) => SyscallOutcome::Value(fd as u64),
            Err(errno) => {
                hostproc::close(host_fd);
                SyscallOutcome::Errno(errno)
            }
        }
    }

    /// Reset the bridge in a freshly forked child.
    ///
    /// The controlling-terminal table and the shared foreground-group block are inherited
    /// unchanged: a child belongs to the same session and may already be using the parent's
    /// terminal. Only the per-process bookkeeping is reset.
    fn reset_as_child(
        &mut self,
        pid: u32,
        ppid: u32,
        pgid: u32,
        sid: u32,
        ctty: Option<rox_linux_user::tty::TtyId>,
    ) {
        self.pid = pid;
        self.sid = sid;
        self.table = ProcessTable::with_root(pid, ppid, pgid, sid);
        self.table.set_ctty(pid, ctty);
        self.parent = Some(ParentInfo { ppid, pgid, sid });
        self.vfork = None;
        self.notify_fd = None;
        self.root = false;
        self.forks = 0;
        self.execs = 0;
    }

    /// Record a successful exec and notify a waiting vfork parent.
    pub(crate) fn after_exec(&mut self) {
        self.execs += 1;
        self.notify_vfork();
    }

    /// Report a successful exec through the vfork pipe, if this process is a vfork child.
    fn notify_vfork(&mut self) {
        if let Some(fd) = self.notify_fd.take() {
            let _ = hostproc::write(fd, &[1]);
            hostproc::close(fd);
        }
    }

    /// Clone/fork/vfork: create a child process.
    ///
    /// `flags` is the raw clone flag word with the exit-signal byte already cleared. `vfork`
    /// selects the suspended-parent spelling.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fork_like(
        &mut self,
        flags: u64,
        stack: u64,
        parent_tid: u64,
        tls: u64,
        child_tid: u64,
        vfork: bool,
        state: &mut CpuState,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        threading: &mut Threading,
    ) -> SyscallOutcome {
        // A clone that spells CLONE_VFORK is a vfork even when the caller did not use the
        // separate vfork syscall (glibc's posix_spawn uses CLONE_VM|CLONE_VFORK).
        let vfork = vfork || flags & thread::CLONE_VFORK != 0;
        let flags = if vfork {
            flags | thread::CLONE_VFORK
        } else {
            flags & !thread::CLONE_VFORK
        };
        if let Err(errno) = thread::validate_fork_flags(flags) {
            return SyscallOutcome::Errno(errno);
        }
        if flags & thread::CLONE_PARENT_SETTID != 0 && parent_tid == 0 {
            return SyscallOutcome::Errno(hostproc::errno::EINVAL);
        }
        if flags & (thread::CLONE_CHILD_SETTID | thread::CLONE_CHILD_CLEARTID) != 0
            && child_tid == 0
        {
            return SyscallOutcome::Errno(hostproc::errno::EINVAL);
        }
        if vfork && self.vfork.is_some() {
            // The first child may have exec'd or exited already: its notification is read
            // here, because a scheduler whose every thread waits on this retry never gets to
            // its idle service.
            self.service_nonblocking(syscalls);
        }
        if vfork && self.vfork.is_some() {
            // One suspended-parent vfork at a time (one notification pipe, one waiter to
            // resume). The caller is another thread of the process (the first vfork's parent
            // thread is suspended): it makes the call again once that child has exec'd or
            // exited, as a host call that would have blocked. Several threads calling
            // `posix_spawn` at once is ordinary (Go, a thread pool running subprocesses).
            // The short sleep keeps a process whose other threads all wait from spinning on
            // the retry; the wait is a child's exec away.
            std::thread::sleep(std::time::Duration::from_micros(100));
            return SyscallOutcome::Retry;
        }
        // The notification pipe must exist before the fork so the child inherits the write end.
        let notify = if vfork {
            match hostproc::pipe() {
                Ok((read, write)) => Some((read, write)),
                Err(errno) => return SyscallOutcome::Errno(errno),
            }
        } else {
            None
        };
        // A guest MAP_SHARED range must stay one mapping across the host fork. Guest pages are
        // private host mappings, and the host fork would copy them on write like any other, so
        // move exactly those ranges onto MAP_SHARED pages of the bridge's memfd first. Every
        // other page stays private and keeps the host kernel's copy-on-write semantics.
        mem.share_fork_ranges(&syscalls.process.shared_ranges);
        match hostproc::fork() {
            Err(errno) => {
                if let Some((read, write)) = notify {
                    hostproc::close(read);
                    hostproc::close(write);
                }
                SyscallOutcome::Errno(errno)
            }
            Ok(Forked::Parent(child)) => {
                let parent = self.pid;
                if std::env::var_os("ROX_PROC_TRACE").is_some() {
                    eprintln!("rox proc: {} forked {} ({vfork})", parent, child);
                }
                self.table.insert_child_with_pid(parent, child);
                self.table.set_ctty(child, syscalls.process.ctty);
                if flags & thread::CLONE_PARENT_SETTID != 0 && parent_tid != 0 {
                    // The child exists either way; Linux writes the tid into the parent before
                    // returning, so a fault here is not a reason to report failure.
                    let _ = mem.write_u32(parent_tid, child);
                }
                self.forks += 1;
                if let Some((read, write)) = notify {
                    hostproc::close(write);
                    self.vfork = Some(VforkPending {
                        child,
                        read_fd: read,
                    });
                    let wait = WaitChild {
                        spec: child as i32,
                        options: 0,
                        kind: WaitKind::Vfork,
                    };
                    syscalls.process.threads.block_current_child(wait);
                    SyscallOutcome::Blocked
                } else {
                    SyscallOutcome::Value(u64::from(child))
                }
            }
            Ok(Forked::Child) => {
                let child = hostproc::pid();
                let parent = hostproc::ppid();
                let (pgid, sid) = (syscalls.process.pgid.max(1), syscalls.process.sid.max(1));
                let ctty = syscalls.process.ctty;
                if std::env::var_os("ROX_PROC_TRACE").is_some() {
                    eprintln!("rox proc: {child} is the fork child of {parent} ({vfork})");
                }
                self.reset_as_child(child, parent, pgid, sid, ctty);
                // The inherited MAP_SHARED VMAs keep the parent's shared file alive, but new
                // shared ranges belong to an arena this process alone allocates from.
                mem.after_fork_child();
                if let Some((read, write)) = notify {
                    hostproc::close(read);
                    self.notify_fd = Some(write);
                }
                let mut cpu = *state;
                cpu.set_xr(0, 0);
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
                syscalls.process = syscalls.process.fork_child(child, parent, cpu);
                if flags & thread::CLONE_CHILD_SETTID != 0 && child_tid != 0 {
                    let _ = mem.write_u32(child_tid, child);
                }
                *state = cpu;
                threading.after_fork_child();
                self.reset_jit = true;
                self.forks += 1;
                SyscallOutcome::Value(0)
            }
        }
    }

    /// Copy and validate the arguments of execve/execveat.
    pub(crate) fn read_exec_args(
        &self,
        mem: &HostSpace,
        syscalls: &Syscalls,
        path_addr: u64,
        argv_addr: u64,
        envp_addr: u64,
    ) -> Result<ExecRequest, i32> {
        // In rootfs mode the request carries the guest path; the exec path resolves it (and any
        // `#!` interpreter) inside the rootfs.
        let path = if syscalls.process.rootfs.is_some() {
            syscalls.exec_guest_path(mem, path_addr)?
        } else {
            syscalls.exec_path_at(mem, path_addr)?
        };
        let argv = read_string_array(mem, argv_addr)?;
        let env = read_string_array(mem, envp_addr)?;
        let mut argv = argv;
        if argv.is_empty() {
            argv.push(String::from_utf8_lossy(&path).into_owned());
        }
        Ok(ExecRequest { path, argv, env })
    }

    /// wait4: reap one child, or block the calling thread until one changes state.
    pub(crate) fn wait4(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        spec: i32,
        status_addr: u64,
        options: i32,
        rusage_addr: u64,
    ) -> SyscallOutcome {
        self.poll_children(syscalls);
        let reap = options & process::wait::WNOWAIT == 0;
        match self.table.wait(self.pid, spec, options, reap) {
            Ok(WaitOutcome::Reaped(child)) => {
                let uid = syscalls.process.uid;
                runner::write_wait_result(
                    mem,
                    child,
                    WaitKind::Wait4 {
                        status_addr,
                        rusage_addr,
                    },
                    uid,
                );
                SyscallOutcome::Value(u64::from(child.pid))
            }
            Ok(WaitOutcome::WouldBlock) => {
                if options & process::wait::WNOHANG != 0 {
                    return SyscallOutcome::Value(0);
                }
                let wait = WaitChild {
                    spec,
                    options,
                    kind: WaitKind::Wait4 {
                        status_addr,
                        rusage_addr,
                    },
                };
                syscalls.process.threads.block_current_child(wait);
                SyscallOutcome::Blocked
            }
            Err(errno) => SyscallOutcome::Errno(errno),
        }
    }

    /// waitid: the same bookkeeping as wait4, reported through a siginfo_t.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn waitid(
        &mut self,
        mem: &mut HostSpace,
        syscalls: &mut Syscalls,
        idtype: i32,
        id: i32,
        infop: u64,
        options: i32,
        rusage_addr: u64,
    ) -> SyscallOutcome {
        if infop == 0 {
            return SyscallOutcome::Errno(hostproc::errno::EFAULT);
        }
        let spec = match idtype {
            process::idtype::P_ALL => -1,
            process::idtype::P_PID => id,
            process::idtype::P_PGID => {
                if id < 0 {
                    return SyscallOutcome::Errno(hostproc::errno::EINVAL);
                }
                if id == 0 { 0 } else { -id }
            }
            process::idtype::P_PIDFD => {
                return SyscallOutcome::Errno(hostproc::errno::EINVAL);
            }
            _ => return SyscallOutcome::Errno(hostproc::errno::EINVAL),
        };
        if options & (process::wait::WEXITED | process::wait::WUNTRACED | process::wait::WCONTINUED)
            == 0
        {
            return SyscallOutcome::Errno(hostproc::errno::EINVAL);
        }
        self.poll_children(syscalls);
        let reap = options & process::wait::WNOWAIT == 0;
        match self.table.wait(self.pid, spec, options, reap) {
            Ok(WaitOutcome::Reaped(child)) => {
                let uid = syscalls.process.uid;
                runner::write_wait_result(mem, child, WaitKind::WaitId { infop, rusage_addr }, uid);
                SyscallOutcome::Value(0)
            }
            Ok(WaitOutcome::WouldBlock) => {
                if options & process::wait::WNOHANG != 0 {
                    let _ = mem.write(infop, &[0u8; 128]);
                    return SyscallOutcome::Value(0);
                }
                let wait = WaitChild {
                    spec,
                    options,
                    kind: WaitKind::WaitId { infop, rusage_addr },
                };
                syscalls.process.threads.block_current_child(wait);
                SyscallOutcome::Blocked
            }
            Err(errno) => SyscallOutcome::Errno(errno),
        }
    }

    /// kill(2) for a target other than the calling process; None keeps the generic handling.
    pub(crate) fn kill(
        &mut self,
        pid: i32,
        sig: i32,
        syscalls: &mut Syscalls,
    ) -> Option<Intercept> {
        if sig > signal::NSIG as i32 {
            return Some(Intercept::Done(SyscallOutcome::Errno(
                hostproc::errno::EINVAL,
            )));
        }
        if pid > 0 && pid as u32 == self.pid {
            // The calling process itself: the syscall layer knows about its threads and its
            // emulated signal queue.
            return None;
        }
        if pid > 0 {
            if sig == 0 {
                return Some(Intercept::Done(
                    if self.table.contains(pid as u32) || hostproc::kill(pid, 0).is_ok() {
                        SyscallOutcome::Value(0)
                    } else {
                        SyscallOutcome::Errno(hostproc::errno::ESRCH)
                    },
                ));
            }
            return Some(Intercept::Done(match hostproc::kill(pid, sig) {
                Ok(()) => SyscallOutcome::Value(0),
                Err(errno) => SyscallOutcome::Errno(errno),
            }));
        }
        // Group and broadcast forms are resolved through the table so a signal can never escape
        // to a host process that is not part of this guest.
        let group = pid.unsigned_abs();
        let targets: Vec<u32> = self
            .table
            .records()
            .iter()
            .filter(|record| !record.status.is_exited())
            .filter(|record| match pid {
                -1 => true,
                0 => record.pgid == syscalls.process.pgid,
                _ => record.pgid == group,
            })
            .map(|record| record.pid)
            .collect();
        let exists = !targets.is_empty()
            || match pid {
                -1 => true,
                0 => self.table.has_process_group(syscalls.process.pgid),
                _ => self.table.has_process_group(group),
            };
        if !exists {
            return Some(Intercept::Done(SyscallOutcome::Errno(
                hostproc::errno::ESRCH,
            )));
        }
        if sig == 0 || targets.is_empty() {
            return Some(Intercept::Done(SyscallOutcome::Value(0)));
        }
        for target in targets {
            if let Err(errno) = hostproc::kill(target as i32, sig) {
                return Some(Intercept::Done(SyscallOutcome::Errno(errno)));
            }
        }
        Some(Intercept::Done(SyscallOutcome::Value(0)))
    }

    /// setpgid(2): update the table and mirror the change to the host where it is meaningful.
    pub(crate) fn setpgid(&mut self, pid: i32, pgid: i32, syscalls: &mut Syscalls) -> Intercept {
        use rox_linux_user::hostproc::errno as host;
        if pid < 0 || pgid < 0 {
            return Intercept::Done(SyscallOutcome::Errno(host::EINVAL));
        }
        let target = if pid == 0 { self.pid } else { pid as u32 };
        let Some(record) = self.table.get(target).copied() else {
            return Intercept::Done(SyscallOutcome::Errno(host::ESRCH));
        };
        if record.status.is_exited() {
            return Intercept::Done(SyscallOutcome::Errno(host::ESRCH));
        }
        let is_child = record.ppid == self.pid;
        if target != self.pid && !is_child {
            return Intercept::Done(SyscallOutcome::Errno(host::ESRCH));
        }
        if is_child && record.did_exec {
            return Intercept::Done(SyscallOutcome::Errno(host::EACCES));
        }
        if record.sid == target {
            return Intercept::Done(SyscallOutcome::Errno(host::EPERM));
        }
        let group = if pgid == 0 { target } else { pgid as u32 };
        let host_pid = if target == self.pid { 0 } else { target as i32 };
        let host = hostproc::setpgid(host_pid, group as i32);
        // A group formed by a sibling (an earlier pipeline stage) is not in this process's
        // table, which only records its own children; the host kernel checked that the group
        // exists in the caller's session, so its success is authoritative.
        if group != target && !self.table.group_in_session(group, record.sid) && host.is_err() {
            return Intercept::Done(SyscallOutcome::Errno(host::EPERM));
        }
        self.table.set_pgid(target, group);
        if target == self.pid {
            syscalls.process.pgid = group;
        }
        Intercept::Done(SyscallOutcome::Value(0))
    }

    /// setsid(2): the caller becomes a session and process-group leader.
    pub(crate) fn setsid(&mut self, syscalls: &mut Syscalls) -> Intercept {
        use rox_linux_user::hostproc::errno as host;
        if self.table.pgid(self.pid) == Some(self.pid) {
            return Intercept::Done(SyscallOutcome::Errno(host::EPERM));
        }
        self.table.set_sid(self.pid);
        self.sid = self.pid;
        let process = &mut syscalls.process;
        process.sid = self.pid;
        process.pgid = self.pid;
        process.ctty = None;
        process.fg_pgrp = self.pid;
        let _ = hostproc::setsid();
        Intercept::Done(SyscallOutcome::Value(u64::from(self.pid)))
    }

    /// getpgid(2)/getsid(2) for another guest process.
    pub(crate) fn getpgid(&self, pid: i32) -> Option<Intercept> {
        if pid <= 0 || pid as u32 == self.pid {
            return None;
        }
        Some(match self.table.get(pid as u32) {
            Some(record) if !record.status.is_exited() => {
                Intercept::Done(SyscallOutcome::Value(u64::from(record.pgid)))
            }
            _ => Intercept::Done(SyscallOutcome::Errno(hostproc::errno::ESRCH)),
        })
    }

    /// getsid(2) for another guest process.
    pub(crate) fn getsid(&self, pid: i32) -> Option<Intercept> {
        if pid <= 0 || pid as u32 == self.pid {
            return None;
        }
        Some(match self.table.get(pid as u32) {
            Some(record) if !record.status.is_exited() => {
                Intercept::Done(SyscallOutcome::Value(u64::from(record.sid)))
            }
            _ => Intercept::Done(SyscallOutcome::Errno(hostproc::errno::ESRCH)),
        })
    }

    /// Harvest every host child state change into the process table.
    ///
    /// Exits, job-control stops (`WUNTRACED`) and continues (`WCONTINUED`) all arrive through
    /// one `waitpid(-1, WNOHANG | WUNTRACED | WCONTINUED)` loop. The kernel's raw status word
    /// is decoded into the portable model, so `wait4`/`waitid` later re-encode the same stop and
    /// continue words a guest expects. A stopped or continued child keeps its record; only an
    /// exit is remembered as a zombie waiting for the parent to reap it.
    pub(crate) fn poll_children(&mut self, syscalls: &mut Syscalls) -> bool {
        let mut changed = false;
        while let Ok(Some(change)) = hostproc::waitpid(
            -1,
            hostproc::wait::WNOHANG | hostproc::wait::WUNTRACED | hostproc::wait::WCONTINUED,
        ) {
            changed = true;
            self.record_change(change, syscalls);
        }
        changed |= self.forget_auto_reaped(syscalls);
        if changed {
            self.wake_waiters(syscalls);
        }
        changed
    }

    /// Drop the children the host kernel reaped on its own.
    ///
    /// With the guest's `SIGCHLD` ignored (or `SA_NOCLDWAIT`) mirrored onto this host process,
    /// the host kernel reaps an exiting child itself and `waitpid` never reports it. Such a
    /// child no longer exists on the host; its record is removed so a guest wait reports
    /// `ECHILD`, as Linux does, instead of waiting forever for an exit it will never see.
    fn forget_auto_reaped(&mut self, syscalls: &Syscalls) -> bool {
        let action = syscalls.process.signals.action(signal::SIGCHLD);
        if !signal::auto_reaps_children(&action) {
            return false;
        }
        let gone: Vec<u32> = self
            .table
            .records()
            .iter()
            .filter(|record| record.ppid == self.pid && !record.status.is_exited())
            .filter(|record| hostproc::kill(record.pid as i32, 0) == Err(hostproc::errno::ESRCH))
            .map(|record| record.pid)
            .collect();
        for pid in &gone {
            self.table.reap(*pid);
        }
        !gone.is_empty()
    }

    /// Record one child state change, notifying a caught `SIGCHLD` where T0 does.
    fn record_change(&mut self, change: HostExit, syscalls: &mut Syscalls) {
        if let rox_linux_user::process::ProcStatus::Stopped { signal } = change.status {
            if self.table.mark_stopped(change.pid, signal) {
                self.notify_job_change(change.pid, signal, process::CLD_STOPPED, syscalls);
            }
            return;
        }
        if change.continued {
            if self.table.mark_continued(change.pid) {
                self.notify_job_change(
                    change.pid,
                    signal::SIGCONT,
                    process::CLD_CONTINUED,
                    syscalls,
                );
            }
            return;
        }
        let vfork = self
            .vfork
            .as_ref()
            .is_some_and(|pending| pending.child == change.pid);
        self.table
            .mark_exited(change.pid, change.status, change.rusage);
        self.notify_job_change(
            change.pid,
            change.status.si_status(),
            change.status.si_code(),
            syscalls,
        );
        // An ignored SIGCHLD or SA_NOCLDWAIT leaves no zombie behind.
        if signal::auto_reaps_children(&syscalls.process.signals.action(signal::SIGCHLD)) {
            self.table.reap(change.pid);
        }
        if vfork {
            self.finish_vfork(syscalls, Some(change));
        }
    }

    /// Queue a caught `SIGCHLD` for a stop or continue.
    fn notify_job_change(&mut self, pid: u32, status: i32, code: i32, syscalls: &mut Syscalls) {
        let action = syscalls.process.signals.action(signal::SIGCHLD);
        if action.handler != signal::SIG_DFL && action.handler != signal::SIG_IGN {
            let info = SigInfo::child(pid, syscalls.process.uid, status, code);
            syscalls.process.queue_process_signal(info);
        }
    }

    /// Complete every blocked `wait4`/`waitid` whose answer the table now holds.
    pub(crate) fn wake_waiters(&mut self, syscalls: &mut Syscalls) -> usize {
        let pid = self.pid;
        let waiters: Vec<(usize, WaitChild)> = {
            let threads = &syscalls.process.threads;
            (0..threads.len())
                .filter_map(|index| match threads.thread(index).status {
                    rox_linux_user::thread::ThreadStatus::WaitChild(wait)
                        if !matches!(wait.kind, WaitKind::Vfork) =>
                    {
                        Some((index, wait))
                    }
                    _ => None,
                })
                .collect()
        };
        let mut woken = 0;
        for (index, wait) in waiters {
            let reap = wait.options & process::wait::WNOWAIT == 0;
            match self.table.wait(pid, wait.spec, wait.options, reap) {
                Ok(WaitOutcome::Reaped(child)) => {
                    syscalls.process.threads.complete_child(
                        index,
                        WaitCompletion {
                            child,
                            kind: wait.kind,
                        },
                    );
                    woken += 1;
                }
                // Every matching child is gone (reaped automatically): the wait fails.
                Err(errno) => {
                    syscalls.process.threads.fail_child(index, errno);
                    woken += 1;
                }
                Ok(_) => {}
            }
        }
        woken
    }

    /// Complete the waiters of a vfork child after its exec or exit.
    fn finish_vfork(&mut self, syscalls: &mut Syscalls, exit: Option<HostExit>) {
        let Some(pending) = self.vfork.take() else {
            return;
        };
        hostproc::close(pending.read_fd);
        // A sibling thread whose own vfork had to wait for this one ([Self::fork_like]) makes
        // its call again now. Nothing else would wake it while other threads keep the
        // scheduler busy: it waits for no descriptor and no deadline.
        if syscalls.process.threads.has_unparked_retry() {
            syscalls.process.threads.wake_retries(false);
        }
        let child = match exit {
            Some(exit) => ReapedChild {
                pid: exit.pid,
                status: exit.status.wait_status(),
                si_status: exit.status.si_status(),
                si_code: exit.status.si_code(),
                rusage: exit.rusage,
            },
            None => ReapedChild {
                pid: pending.child,
                status: 0,
                si_status: 0,
                si_code: CLD_EXITED,
                rusage: Rusage::default(),
            },
        };
        let waiters: Vec<usize> = {
            let threads = &syscalls.process.threads;
            (0..threads.len())
                .filter(|&index| {
                    matches!(
                        threads.thread(index).status,
                        rox_linux_user::thread::ThreadStatus::WaitChild(WaitChild {
                            spec,
                            kind: WaitKind::Vfork,
                            ..
                        }) if spec == child.pid as i32
                    )
                })
                .collect()
        };
        for index in waiters {
            syscalls.process.threads.complete_child(
                index,
                WaitCompletion {
                    child,
                    kind: WaitKind::Vfork,
                },
            );
        }
    }

    /// The read end of a pending vfork's notification pipe (readable once the child execs,
    /// at end of file once it exits).
    pub(crate) fn vfork_fd(&self) -> Option<i32> {
        self.vfork.as_ref().map(|pending| pending.read_fd)
    }

    /// [ProcessBridge::service_idle] without blocking: harvest children, and complete a
    /// pending vfork when its pipe has news. For a caller that must not block the host (the
    /// parallel runtime holds the process lock here).
    pub(crate) fn service_nonblocking(&mut self, syscalls: &mut Syscalls) -> bool {
        let mut changed = self.poll_children(syscalls);
        if let Some(fd) = self.vfork_fd() {
            let mut polls = [rox_linux_user::PollFd {
                fd,
                events: rox_linux_user::POLLIN,
                revents: 0,
            }];
            if matches!(rox_linux_user::poll_host(&mut polls, 0), Ok(ready) if ready > 0) {
                // The pipe is readable or closed, so the read inside does not block.
                changed |= matches!(self.service_idle(syscalls), Ok(true));
            }
        }
        changed
    }

    /// Let the host block until a child changes state.
    ///
    /// Called only when no guest thread is runnable, so blocking this host process cannot starve
    /// a guest that could make progress. A pending vfork reads its notification pipe (exec writes
    /// one byte; exit closes it); otherwise a blocking `waitpid` collects the next exit.
    pub(crate) fn service_idle(&mut self, syscalls: &mut Syscalls) -> Result<bool, i32> {
        if self.poll_children(syscalls) {
            return Ok(true);
        }
        if self.vfork.is_some() {
            let Some(pending) = self.vfork.as_ref() else {
                return Ok(false);
            };
            let mut byte = [0u8; 1];
            match hostproc::read(pending.read_fd, &mut byte) {
                Ok(0) => {
                    // The child exited without execing; its write end closed with it.
                    self.poll_children(syscalls);
                    self.finish_vfork(syscalls, None);
                }
                Ok(_) => {
                    // Exec succeeded: the child stays alive and is waitable later.
                    self.finish_vfork(syscalls, None);
                }
                Err(errno) if errno == hostproc::errno::EINTR => {}
                Err(errno) => return Err(errno),
            }
            self.wake_waiters(syscalls);
            return Ok(true);
        }
        if self.table.has_live_children(self.pid) {
            // Stop and continue notifications have to wake a blocked WUNTRACED/WCONTINUED
            // waiter, so the blocking call asks for them as well as exits.
            match hostproc::waitpid(-1, hostproc::wait::WUNTRACED | hostproc::wait::WCONTINUED) {
                Ok(Some(change)) => {
                    self.record_change(change, syscalls);
                    self.wake_waiters(syscalls);
                    return Ok(true);
                }
                Ok(None) => return Ok(false),
                // A signal that another guest process sent is forwarded by the host handler
                // installed for the target's guest disposition, and that handler interrupts
                // this blocking wait. Linux restarts wait4 after the handler runs; the guest
                // handler is delivered at the next checkpoint, and the wait itself resumes
                // instead of failing with EINTR. Reporting EINTR here would turn a forwarded
                // signal into a spurious wait4 failure in the guest.
                Err(errno) if errno == hostproc::errno::EINTR => return Ok(true),
                Err(errno) => return Err(errno),
            }
        }
        Ok(false)
    }
}

impl Drop for ProcessBridge {
    fn drop(&mut self) {
        // A session leader that returns normally hangs its terminal up here. The signal-death
        // path calls `hangup_session` explicitly because a host process that kills itself with
        // a signal never unwinds.
        self.hangup_session();
    }
}

/// Read a NUL-terminated string from guest memory.
fn read_cstr(mem: &impl Memory, addr: u64) -> Result<Vec<u8>, i32> {
    let mut bytes = Vec::new();
    let mut at = addr;
    loop {
        let byte = mem.read_u8(at).map_err(|_| hostproc::errno::EFAULT)?;
        if byte == 0 {
            return Ok(bytes);
        }
        bytes.push(byte);
        at = at.checked_add(1).ok_or(hostproc::errno::EFAULT)?;
        if bytes.len() > PATH_MAX {
            return Err(hostproc::errno::ENAMETOOLONG);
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
        let pointer = mem.read_u64(at).map_err(|_| hostproc::errno::EFAULT)?;
        if pointer == 0 {
            return Ok(strings);
        }
        let value = read_cstr(mem, pointer)?;
        total = total.saturating_add(value.len() + 1);
        if total > EXEC_STRING_MAX {
            return Err(hostproc::errno::E2BIG);
        }
        strings.push(String::from_utf8_lossy(&value).into_owned());
        at = at.checked_add(8).ok_or(hostproc::errno::EFAULT)?;
    }
}
