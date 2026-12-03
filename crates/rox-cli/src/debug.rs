//! `rox -g PORT`: the glue between [rox_gdbstub] and the T1/T2 dispatcher.
//!
//! Breakpoints are never written into guest memory. Instead the dispatcher keeps translated
//! code away from them:
//!
//! * setting a breakpoint invalidates every translated block and region whose guest range
//!   covers it ([T1::invalidate_range]), which also unlinks the chains into them;
//! * a block compiled later that covers a breakpoint is dropped right away and its entry PC is
//!   remembered: from there the dispatcher steps the interpreter one instruction at a time, so
//!   it reaches the breakpoint PC at a dispatch boundary and stops before executing it;
//! * a single step, a resume from a breakpoint and every instruction while a watchpoint is set
//!   run through the interpreter. Watchpoints observe the step's data accesses through a
//!   [Memory] wrapper, the same technique the T0 runner uses for ptrace hardware watchpoints
//!   (`rox_linux_user::ptrace::WatchMemory`), but with gdb's arbitrary lengths.
//!
//! Synchronous faults (SIGSEGV, SIGILL, SIGBUS, SIGTRAP from BRK) stop in the debugger before
//! they are delivered; `continue` without a signal suppresses them like gdb's `signal 0`.
//! A forked guest process drops the session silently: gdb follows the parent.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use rox_gdbstub::{Resume, SIGINT, SIGTRAP, StopReason, Stub, Target, Watch, WatchKind};
use rox_mem::{MemError, Perms};

use super::*;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static SESSION: Mutex<Option<Session>> = Mutex::new(None);

/// Dispatcher iterations between two polls for the debugger's interrupt byte.
const POLL_INTERVAL: u32 = 1024;

#[derive(Debug)]
struct Session {
    stub: Stub,
    /// The host process the debugger is attached to; a forked child drops the session.
    host_pid: u32,
    exe: String,
    sve: bool,
    started: bool,
    /// The last resume was a single step.
    stepping: bool,
    /// Resume past the breakpoint at this PC without stopping on it again.
    skip_bp: Option<u64>,
    /// Entry PCs whose translation would cover a breakpoint: they run in T0.
    interp_pcs: HashSet<u64>,
    polls: u32,
    fatal_signal: Option<i32>,
}

/// Whether a debugger is attached. The only check on the undebugged path.
#[inline]
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Bind `address` and wait for gdb to connect; the guest then starts stopped.
pub fn listen(address: &str, exe: &str, persona: Persona) -> std::io::Result<()> {
    let stub = Stub::listen(address)?;
    let exe = std::fs::canonicalize(exe)
        .map(|path| path.display().to_string())
        .unwrap_or_else(|_| exe.to_string());
    *lock() = Some(Session {
        stub,
        host_pid: std::process::id(),
        exe,
        sve: persona.sve,
        started: false,
        stepping: false,
        skip_bp: None,
        interp_pcs: HashSet::new(),
        polls: 0,
        fatal_signal: None,
    });
    ACTIVE.store(true, Ordering::Relaxed);
    Ok(())
}

fn lock() -> std::sync::MutexGuard<'static, Option<Session>> {
    SESSION.lock().unwrap_or_else(|e| e.into_inner())
}

fn end_session(guard: &mut Option<Session>) {
    *guard = None;
    ACTIVE.store(false, Ordering::Relaxed);
}

/// What the dispatcher does after [before_dispatch].
pub(crate) enum Action {
    /// Run the block at the PC as usual.
    Run,
    /// The debugger glue executed (or redirected) the guest; start the next iteration.
    Handled,
    /// The guest exited with this status.
    Exit(i32),
}

/// The engine's view for the stub while the guest is stopped.
struct StopTarget<'a> {
    state: &'a mut CpuState,
    mem: &'a mut HostSpace,
    syscalls: &'a mut Syscalls,
    exe: &'a str,
    sve: bool,
    /// Guest ranges the debugger wrote; translations of them must go.
    written: Vec<(u64, u64)>,
}

impl Target for StopTarget<'_> {
    fn threads(&self) -> Vec<u32> {
        let threads = &self.syscalls.process.threads;
        if threads.is_active() {
            threads.live_tids()
        } else {
            vec![self.syscalls.process.pid]
        }
    }

    fn current_thread(&self) -> u32 {
        let threads = &self.syscalls.process.threads;
        if threads.is_active() {
            threads.current().tid
        } else {
            self.syscalls.process.pid
        }
    }

    fn cpu(&mut self, tid: u32) -> Option<&mut CpuState> {
        if tid == self.current_thread() {
            return Some(self.state);
        }
        let threads = &mut self.syscalls.process.threads;
        let index = threads.find(tid)?;
        Some(&mut threads.thread_mut(index).cpu)
    }

    fn read_memory(&mut self, addr: u64, buf: &mut [u8]) -> bool {
        self.mem.read(addr, buf).is_ok()
    }

    fn write_memory(&mut self, addr: u64, data: &[u8]) -> bool {
        let len = data.len() as u64;
        let ok = self.mem.write(addr, data).is_ok() || {
            // A debugger may write read-only code: open each page for the write.
            let page = addr & !0xfff;
            let end = (addr + len + 0xfff) & !0xfff;
            let mut restored = Vec::new();
            let mut opened = true;
            let mut at = page;
            while at < end {
                match self.mem.page_perms(at) {
                    Some(perms) => {
                        if self.mem.mprotect(at, 0x1000, perms | Perms::WRITE).is_err() {
                            opened = false;
                        }
                        restored.push((at, perms));
                    }
                    None => opened = false,
                }
                at += 0x1000;
            }
            let ok = opened && self.mem.write(addr, data).is_ok();
            for (at, perms) in restored {
                let _ = self.mem.mprotect(at, 0x1000, perms);
            }
            ok
        };
        if ok {
            self.written.push((addr, addr + len));
        }
        ok
    }

    fn auxv(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (key, value) in &self.syscalls.process.auxv {
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        if self
            .syscalls
            .process
            .auxv
            .last()
            .is_none_or(|(key, _)| *key != 0)
        {
            out.extend_from_slice(&[0u8; 16]);
        }
        out
    }

    fn exec_file(&self) -> String {
        self.exe.to_string()
    }

    fn sve_vl_bytes(&self) -> Option<u32> {
        self.sve.then(|| self.state.vl_bits() / 8)
    }
}

/// Stop in the debugger; returns how to resume. Invalidates what the debugger wrote.
fn serve(
    session: &mut Session,
    reason: StopReason,
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    jit: Option<(&mut T1Jit, &mut JitStats)>,
) -> Result<Resume, String> {
    let mut target = StopTarget {
        state,
        mem,
        syscalls,
        exe: &session.exe,
        sve: session.sve,
        written: Vec::new(),
    };
    let resume = session.stub.stop(reason, &mut target);
    let written = std::mem::take(&mut target.written);
    if let Some((jit, stats)) = jit {
        for (start, end) in written {
            let report = jit
                .t1
                .invalidate_range(&jit.cache, start, end)
                .map_err(|error| format!("T1 invalidation at {start:#x}: {error}"))?;
            forget_blocks(&report, jit, stats);
        }
    }
    match resume {
        Resume::Continue { .. } => session.stepping = false,
        Resume::Step { .. } => session.stepping = true,
        Resume::Detach | Resume::Kill => {}
    }
    Ok(resume)
}

/// Drop the translations covering breakpoints. With `pc`, returns whether the block entered at
/// `pc` was one of them (the caller then lets the next iteration step it in T0).
pub(crate) fn drop_breakpoint_blocks(
    jit: &mut T1Jit,
    stats: &mut JitStats,
    pc: Option<u64>,
) -> Result<bool, String> {
    let mut guard = lock();
    let Some(session) = guard.as_mut() else {
        return Ok(false);
    };
    if !session.stub.has_breakpoints() {
        return Ok(false);
    }
    let mut hit = false;
    let breakpoints: Vec<u64> = session.stub.breakpoints().collect();
    for bp in breakpoints {
        let report = jit
            .t1
            .invalidate_range(&jit.cache, bp, bp + 4)
            .map_err(|error| format!("T1 invalidation at {bp:#x}: {error}"))?;
        if let Some(pc) = pc
            && report.guest_pcs.contains(&pc)
        {
            hit = true;
        }
        forget_blocks(&report, jit, stats);
    }
    if hit && let Some(pc) = pc {
        session.interp_pcs.insert(pc);
    }
    Ok(hit)
}

/// Called at the top of every dispatcher iteration while a debugger is attached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn before_dispatch(
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    jit: &mut T1Jit,
    persona: Persona,
    tracker: &mut ImageTracker,
    stats: &mut JitStats,
) -> Result<Action, String> {
    let mut guard = lock();
    let Some(session) = guard.as_mut() else {
        ACTIVE.store(false, Ordering::Relaxed);
        return Ok(Action::Run);
    };
    if session.host_pid != std::process::id() {
        // A forked guest process: the debugger follows the parent.
        end_session(&mut guard);
        return Ok(Action::Run);
    }
    let mut reason = None;
    if !session.started {
        session.started = true;
        reason = Some(StopReason::Signal(SIGTRAP));
    } else {
        session.polls = session.polls.wrapping_add(1);
        if session.polls.is_multiple_of(POLL_INTERVAL) && session.stub.poll_interrupt() {
            reason = Some(StopReason::Signal(SIGINT));
        }
    }
    if reason.is_none() && session.skip_bp != Some(state.pc) {
        reason = session.stub.is_breakpoint(state.pc);
    }
    if let Some(reason) = reason {
        let stopped_at = state.pc;
        match serve(session, reason, state, mem, syscalls, Some((jit, stats)))? {
            Resume::Continue { .. } | Resume::Step { .. } => {}
            Resume::Detach => {
                end_session(&mut guard);
                return Ok(Action::Handled);
            }
            Resume::Kill => std::process::exit(137),
        }
        session.skip_bp = (state.pc == stopped_at
            && session.stub.is_breakpoint(stopped_at).is_some())
        .then_some(stopped_at);
    }
    let (added, changed) = session.stub.take_new_breakpoints();
    if changed {
        session.interp_pcs.clear();
    }
    for bp in added {
        let report = jit
            .t1
            .invalidate_range(&jit.cache, bp, bp + 4)
            .map_err(|error| format!("T1 invalidation at {bp:#x}: {error}"))?;
        forget_blocks(&report, jit, stats);
    }
    let pc = state.pc;
    let watches: Vec<Watch> = session.stub.watches().to_vec();
    let interp = session.stepping
        || !watches.is_empty()
        || session.skip_bp == Some(pc)
        || session.interp_pcs.contains(&pc);
    if !interp {
        return Ok(Action::Run);
    }
    session.skip_bp = None;
    let stepping = session.stepping;
    // The step may fault into the debugger (fault_stop), which takes the session lock.
    drop(guard);

    stats.t0_steps += 1;
    let (result, hit) = if watches.is_empty() {
        (step_with(state, mem, &persona), None)
    } else {
        let mut watched = WatchedMemory {
            inner: mem,
            watches: &watches,
            hit: Cell::new(None),
        };
        let result = step_with(state, &mut watched, &persona);
        (result, watched.hit.get())
    };
    let step = finish_step(
        result,
        state,
        mem,
        syscalls,
        threading,
        bridge,
        jit,
        Some(tracker),
    )?;
    invalidate_changed(jit, mem, stats)?;
    if let Step::Exit(code) = step {
        return Ok(Action::Exit(code));
    }
    let reason = match hit {
        Some((kind, addr)) => Some(StopReason::Watch { kind, addr }),
        None if stepping => Some(StopReason::Signal(SIGTRAP)),
        None => None,
    };
    if let Some(reason) = reason {
        let mut guard = lock();
        let Some(session) = guard.as_mut() else {
            return Ok(Action::Handled);
        };
        match serve(session, reason, state, mem, syscalls, Some((jit, stats)))? {
            Resume::Continue { .. } | Resume::Step { .. } => {}
            Resume::Detach => end_session(&mut guard),
            Resume::Kill => std::process::exit(137),
        }
        // Resuming from a breakpoint PC reached by the step runs it instead of stopping again.
        if let Some(session) = guard.as_mut()
            && session.stub.is_breakpoint(state.pc).is_some()
        {
            session.skip_bp = Some(state.pc);
        }
    }
    Ok(Action::Handled)
}

/// A synchronous fault of `signo` is about to be delivered: stop in the debugger first.
/// Returns whether to deliver it.
pub(crate) fn fault_stop(
    signo: i32,
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
) -> bool {
    let mut guard = lock();
    let Some(session) = guard.as_mut() else {
        return true;
    };
    if session.host_pid != std::process::id() {
        end_session(&mut guard);
        return true;
    }
    match serve(
        session,
        StopReason::Signal(signo),
        state,
        mem,
        syscalls,
        None,
    ) {
        Ok(Resume::Continue { signal } | Resume::Step { signal }) => signal.is_some(),
        Ok(Resume::Detach) | Err(_) => {
            end_session(&mut guard);
            true
        }
        Ok(Resume::Kill) => std::process::exit(137),
    }
}

/// The guest is being terminated by `signo`.
pub(crate) fn note_fatal_signal(signo: i32) {
    if let Some(session) = lock().as_mut() {
        session.fatal_signal = Some(signo);
    }
}

/// The dispatcher finished: report the exit to the debugger and end the session.
pub(crate) fn finish(result: &Result<i32, String>) {
    let mut guard = lock();
    if let Some(session) = guard.as_mut()
        && session.host_pid == std::process::id()
    {
        match (session.fatal_signal, result) {
            (Some(signo), _) => session.stub.signaled(signo),
            (None, Ok(code)) => session.stub.exited((*code & 0xff) as u8),
            (None, Err(_)) => session.stub.signaled(rox_linux_user::signal::SIGILL),
        }
    }
    end_session(&mut guard);
}

/// A [Memory] wrapper that records the first access matching a gdb watchpoint.
struct WatchedMemory<'a> {
    inner: &'a mut HostSpace,
    watches: &'a [Watch],
    hit: Cell<Option<(WatchKind, u64)>>,
}

impl WatchedMemory<'_> {
    fn note(&self, addr: u64, len: u64, write: bool) {
        if self.hit.get().is_some() {
            return;
        }
        if let Some(watch) = self.watches.iter().find(|w| w.hit(addr, len, write)) {
            // Report the watched address, as a hardware watchpoint does.
            self.hit.set(Some((watch.kind, watch.addr.max(addr))));
        }
    }
}

impl Memory for WatchedMemory<'_> {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.inner.read(addr, buf)?;
        self.note(addr, buf.len() as u64, false);
        Ok(())
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.inner.write(addr, buf)?;
        self.note(addr, buf.len() as u64, true);
        Ok(())
    }

    fn fetch(&self, pc: u64) -> Result<u32, MemError> {
        self.inner.fetch(pc)
    }
}
