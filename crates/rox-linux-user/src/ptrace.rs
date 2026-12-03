//! A minimal but real ptrace(2) for guest processes.
//!
//! The runner observes every guest process itself, so the traditional "debugger stops a
//! process and inspects its address space" contract can be modelled directly instead of being
//! forwarded to the host kernel:
//!
//! * a tracee is a guest process with a tracer recorded in [PtraceTable];
//! * every traced stop is reported through the normal wait4/waitid path as WIFSTOPPED,
//!   including the synthetic SIGTRAP|0x80 syscall stops and the SIGTRAP|(PTRACE_EVENT_*<<8)
//!   event stops;
//! * while a tracee is stopped it is removed from the scheduler, exactly like a job-control
//!   stop, so its registers and memory can be read and written safely;
//! * PTRACE_CONT, PTRACE_SINGLESTEP and PTRACE_SYSCALL resume it with the requested
//!   stop mode, and the signal argument injects a signal-delivery-stop;
//! * PTRACE_SETOPTIONS/GETOPTIONS select which kernel events are reported: syscall stops with
//!   the 0x80 marker, exec, fork/vfork/clone and seccomp traces, and EXITKILL.
//! * NT_ARM_HW_BREAK/NT_ARM_HW_WATCH expose the arm64 DBGBVR/DBGBCR and DBGWVR/DBGWCR
//!   registers as a struct user_hwdebug_state. Four breakpoint and two watchpoint slots are
//!   implemented. A matching breakpoint stops the tracee before its instruction executes; a
//!   matching load/store watchpoint stops it after the access. Both report SIGTRAP with
//!   si_code TRAP_HWBKPT and the faulting address, exactly like the arm64 kernel.
//!
//! The arm64 register layouts are the kernel's UAPI ones: struct user_pt_regs (272 bytes)
//! for NT_PRSTATUS and struct user_fpsimd_state (528 bytes) for NT_PRFPREG. The generic
//! PTRACE_GETREGS/PTRACE_SETREGS requests use the same user_pt_regs layout.
//!
//! Not implemented: PTRACE_SYSEMU, PTRACE_SEIZE and tracing a thread rather than a process.
//! Those are refused by the request table in the runner.

use std::cell::Cell;

use rox_mem::{GuestAddr, Memory};
use rox_state::CpuState;

use crate::signal;

/// PTRACE_* request numbers shared by the generic and arm64 ABIs.
pub mod request {
    /// Indicate that the caller wants to be traced by its parent.
    pub const TRACEME: u64 = 0;
    /// Read a word of the tracee's data space.
    pub const PEEKTEXT: u64 = 1;
    /// Read a word of the tracee's data space.
    pub const PEEKDATA: u64 = 2;
    /// Write a word of the tracee's data space.
    pub const POKEDATA: u64 = 5;
    /// Continue the tracee.
    pub const CONT: u64 = 7;
    /// Kill the tracee.
    pub const KILL: u64 = 8;
    /// Execute one instruction of the tracee.
    pub const SINGLESTEP: u64 = 9;
    /// Read the general-purpose registers into struct user_pt_regs.
    pub const GETREGS: u64 = 12;
    /// Write the general-purpose registers from struct user_pt_regs.
    pub const SETREGS: u64 = 13;
    /// Attach to an existing process.
    pub const ATTACH: u64 = 16;
    /// Detach from a process attached with ATTACH.
    pub const DETACH: u64 = 17;
    /// Continue and stop at the next syscall entry or exit.
    pub const SYSCALL: u64 = 24;
    /// Select the kernel events reported to the tracer.
    pub const SETOPTIONS: u64 = 0x4200;
    /// Read the event message of the current PTRACE_EVENT_* stop.
    pub const GETEVENTMSG: u64 = 0x4201;
    /// Read the siginfo_t of the current signal-delivery-stop.
    pub const GETSIGINFO: u64 = 0x4202;
    /// Replace the siginfo_t of the current signal-delivery-stop.
    pub const SETSIGINFO: u64 = 0x4203;
    /// Read a register set through an iovec.
    pub const GETREGSET: u64 = 0x4204;
    /// Write a register set through an iovec.
    pub const SETREGSET: u64 = 0x4205;
    /// Return the options selected with PTRACE_SETOPTIONS.
    pub const GETOPTIONS: u64 = 0x420d;
}

/// PTRACE_O_* options: the kernel events a tracer asked to observe.
pub mod option {
    /// Report syscall stops as SIGTRAP | 0x80.
    pub const TRACESYSGOOD: u32 = 0x0000_0001;
    /// Report a PTRACE_EVENT_FORK stop when the tracee forks.
    pub const TRACEFORK: u32 = 0x0000_0002;
    /// Report a PTRACE_EVENT_VFORK stop when the tracee calls vfork.
    pub const TRACEVFORK: u32 = 0x0000_0004;
    /// Report a PTRACE_EVENT_CLONE stop for a thread clone. This process model rejects
    /// CLONE_THREAD, so a process-creating clone reports TRACEFORK instead and this option is
    /// accepted without ever firing.
    pub const TRACECLONE: u32 = 0x0000_0008;
    /// Report a PTRACE_EVENT_EXEC stop after a successful execve.
    pub const TRACEEXEC: u32 = 0x0000_0010;
    /// Report a PTRACE_EVENT_SECCOMP stop on SECCOMP_RET_TRACE.
    pub const TRACESECCOMP: u32 = 0x0000_0080;
    /// Kill every tracee when the tracer exits.
    pub const EXITKILL: u32 = 0x0010_0000;

    /// Every option this implementation understands.
    pub const SUPPORTED: u32 =
        TRACESYSGOOD | TRACEFORK | TRACEVFORK | TRACECLONE | TRACEEXEC | TRACESECCOMP | EXITKILL;
}

/// PTRACE_EVENT_* values reported in the stop status as SIGTRAP | (event << 8).
pub mod event {
    /// A fork child was created; the event message is its pid.
    pub const FORK: u32 = 1;
    /// A vfork child was created; the event message is its pid.
    pub const VFORK: u32 = 2;
    /// A thread was cloned; the event message is its pid. Only reachable when the model starts
    /// supporting CLONE_THREAD.
    pub const CLONE: u32 = 3;
    /// The tracee completed an execve; the event message is its former tid.
    pub const EXEC: u32 = 4;
    /// A SECCOMP_RET_TRACE filter fired; the event message is the filter's data word.
    pub const SECCOMP: u32 = 7;
    /// A group-stop reported through PTRACE_SEIZE (unused here, kept for completeness).
    pub const STOP: u32 = 0x80;
}

/// NT_* register-set identifiers.
pub mod note {
    /// struct user_pt_regs.
    pub const NT_PRSTATUS: u64 = 1;
    /// struct user_fpsimd_state.
    pub const NT_PRFPREG: u64 = 2;
    /// struct user_hwdebug_state for DBGBVR/DBGBCR.
    pub const NT_ARM_HW_BREAK: u64 = 0x402;
    /// struct user_hwdebug_state for DBGWVR/DBGWCR.
    pub const NT_ARM_HW_WATCH: u64 = 0x403;
}

/// The WSTOPSIG of a syscall-entry/exit stop (SIGTRAP | 0x80).
pub const SYSCALL_STOP: i32 = signal::SIGTRAP | 0x80;

/// Size of arm64 struct user_pt_regs: 31 GPRs, SP, PC and PSTATE.
pub const USER_PT_REGS_SIZE: usize = 34 * 8;

/// Size of arm64 struct user_fpsimd_state: 32 128-bit V registers, FPSR and FPCR.
pub const USER_FPSIMD_SIZE: usize = 32 * 16 + 4 + 4 + 8;

/// Size of the arm64 siginfo_t a PTRACE_GETSIGINFO/SETSIGINFO request reads or writes.
pub const SIGINFO_SIZE: usize = 128;

/// Number of hardware breakpoint slots this implementation exposes (DBGBVR/DBGBCR pairs).
pub const ARM_MAX_BRP: usize = 4;

/// Number of hardware watchpoint slots this implementation exposes (DBGWVR/DBGWCR pairs).
pub const ARM_MAX_WRP: usize = 2;

/// Slots in the UAPI struct user_hwdebug_state, independent of how many are usable.
pub const HWDEBUG_REG_SLOTS: usize = 16;

/// Debug architecture version reported in the high byte of dbg_info.
///
/// The emulated CPU describes the Armv8.0 debug architecture (ID_AA64DFR0_EL1.DebugVer is 6),
/// which is the value GDB checks before it trusts the slot counts in the low byte.
pub const HWDEBUG_ARCH_V8: u32 = 6;

/// Size of arm64 struct user_hwdebug_state: dbg_info, pad, then 16 (addr, ctrl, pad) tuples.
pub const USER_HWDEBUG_STATE_SIZE: usize = 8 + HWDEBUG_REG_SLOTS * 16;

/// DBGBCR/DBGWCR bit 0: the slot is enabled.
pub const DBG_CTRL_ENABLE: u32 = 1;
/// DBGBCR/DBGWCR bits 2..1: privilege level (2 is EL0).
pub const DBG_CTRL_PRIVILEGE_SHIFT: u32 = 1;
/// DBGBCR/DBGWCR bits 4..3: breakpoint type or watchpoint load/store control.
pub const DBG_CTRL_TYPE_SHIFT: u32 = 3;
/// Mask of the type/load-store-control field.
pub const DBG_CTRL_TYPE_MASK: u32 = 0x3;
/// DBGBCR/DBGWCR bits 12..5: byte address select, also the length bitmask.
pub const DBG_CTRL_LEN_SHIFT: u32 = 5;
/// Mask of the byte-address-select/length field.
pub const DBG_CTRL_LEN_MASK: u32 = 0xff;

/// DBGBCR/DBGWCR type for an execute breakpoint.
pub const DBG_TYPE_EXECUTE: u32 = 0;
/// DBGWCR load/store control for a load watchpoint.
pub const DBG_TYPE_LOAD: u32 = 1;
/// DBGWCR load/store control for a store watchpoint.
pub const DBG_TYPE_STORE: u32 = 2;
/// DBGWCR load/store control for a load-or-store watchpoint.
pub const DBG_TYPE_LOAD_STORE: u32 = 3;

/// A length-1 byte-address-select value.
pub const DBG_LEN_1: u32 = 0x1;
/// A length-2 byte-address-select value.
pub const DBG_LEN_2: u32 = 0x3;
/// A length-4 byte-address-select value.
pub const DBG_LEN_4: u32 = 0xf;
/// A length-8 byte-address-select value.
pub const DBG_LEN_8: u32 = 0xff;

/// Build the stop signal a PTRACE_EVENT_* report uses.
///
/// The kernel encodes the event in bits 8..15 of the value returned by wait4, which is the same
/// value PTRACE_GETSIGINFO and waitid call the stop signal; WSTOPSIG still sees SIGTRAP.
pub const fn event_stop(event: u32) -> i32 {
    signal::SIGTRAP | (((event & 0xff) as i32) << 8)
}

/// The PTRACE_EVENT_* an event-stop signal carries, or zero for an ordinary stop.
pub const fn stop_event(signo: i32) -> u32 {
    if signo & 0xff == signal::SIGTRAP {
        ((signo >> 8) & 0xff) as u32
    } else {
        0
    }
}

/// One hardware breakpoint or watchpoint register pair (DBGBVR/DBGBCR or DBGWVR/DBGWCR).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DbgReg {
    /// The address register (DBGBVR or DBGWVR), already aligned the way the kernel stores it.
    pub addr: u64,
    /// The control register (DBGBCR or DBGWCR) in the Linux UAPI encoding.
    pub ctrl: u32,
}

impl DbgReg {
    /// Whether the E bit is set.
    pub const fn enabled(self) -> bool {
        self.ctrl & DBG_CTRL_ENABLE != 0
    }

    /// The type field: DBG_TYPE_EXECUTE for a breakpoint, DBG_TYPE_LOAD/STORE/LOAD_STORE for a
    /// watchpoint.
    pub const fn access(self) -> u32 {
        (self.ctrl >> DBG_CTRL_TYPE_SHIFT) & DBG_CTRL_TYPE_MASK
    }

    /// The byte-address-select field, which is the watched/executed byte bitmask.
    pub const fn len_bits(self) -> u32 {
        (self.ctrl >> DBG_CTRL_LEN_SHIFT) & DBG_CTRL_LEN_MASK
    }

    /// Whether an execute breakpoint in this slot matches pc.
    ///
    /// The kernel compares the aligned DBGBVR with the aligned PC and then checks that the
    /// byte-address-select bit for the PC's low bits is set, because an unaligned breakpoint
    /// keeps the offset in BAS instead of in the address.
    pub fn breakpoint_hit(self, pc: u64) -> bool {
        if !self.enabled() || self.access() != DBG_TYPE_EXECUTE {
            return false;
        }
        let aligned = pc & !0x3;
        if self.addr != aligned {
            return false;
        }
        self.len_bits() & (1u32 << (pc & 0x3)) != 0
    }

    /// Whether a data access of len bytes at addr matches this watchpoint.
    ///
    /// access_write selects the store direction, exactly like DBGWCR.LSC: a load watchpoint
    /// ignores stores, a store watchpoint ignores loads, and a load-or-store watchpoint accepts
    /// either. The range is the set of byte-address-select bits, so an unaligned address keeps
    /// its offset in the shifted length mask.
    pub fn watch_hit(self, addr: u64, len: u64, access_write: bool) -> bool {
        if !self.enabled() || len == 0 {
            return false;
        }
        let access = self.access();
        let wanted = if access_write {
            DBG_TYPE_STORE
        } else {
            DBG_TYPE_LOAD
        };
        if access != wanted && access != DBG_TYPE_LOAD_STORE {
            return false;
        }
        let bits = self.len_bits();
        if bits == 0 {
            return false;
        }
        let low = u64::from(bits.trailing_zeros());
        let high = u64::from(31 - bits.leading_zeros());
        let first = self.addr.saturating_add(low);
        let last = self.addr.saturating_add(high);
        let end = addr.saturating_add(len - 1);
        addr <= last && first <= end
    }
}

/// Validate one DBGBCR/DBGWCR pair the way hw_breakpoint_arch_parse does and return the pair the
/// hardware register would hold.
///
/// A disabled slot is kept verbatim so a tracer can stage an address before enabling it. An
/// enabled slot is aligned down (4 bytes for an execute breakpoint, 8 for a watchpoint) and its
/// length bitmask is shifted by the address's low bits, which is the arm64 register convention.
/// Returns None when the enabled control word is not a valid arm64 breakpoint/watchpoint.
pub fn normalize_hwdebug_reg(note_type: u64, reg: DbgReg) -> Option<DbgReg> {
    if !reg.enabled() {
        return Some(reg);
    }
    let len = reg.len_bits();
    let access = reg.access();
    let (align_mask, shifted) = match note_type {
        note::NT_ARM_HW_BREAK => {
            if access != DBG_TYPE_EXECUTE || len != DBG_LEN_4 {
                return None;
            }
            let offset = reg.addr & 0x3;
            (0x3, (len << offset) & DBG_CTRL_LEN_MASK)
        }
        note::NT_ARM_HW_WATCH => {
            if !matches!(access, DBG_TYPE_LOAD | DBG_TYPE_STORE | DBG_TYPE_LOAD_STORE) {
                return None;
            }
            if !matches!(len, DBG_LEN_1 | DBG_LEN_2 | DBG_LEN_4 | DBG_LEN_8) {
                return None;
            }
            let offset = reg.addr & 0x7;
            (0x7, (len << offset) & DBG_CTRL_LEN_MASK)
        }
        _ => return None,
    };
    if shifted == 0 {
        return None;
    }
    let ctrl =
        (reg.ctrl & !(DBG_CTRL_LEN_MASK << DBG_CTRL_LEN_SHIFT)) | (shifted << DBG_CTRL_LEN_SHIFT);
    Some(DbgReg {
        addr: reg.addr & !align_mask,
        ctrl,
    })
}

/// Encode a struct user_hwdebug_state image.
///
/// dbg_info carries the debug architecture version in its high byte and the number of usable
/// slots in its low byte (4 for NT_ARM_HW_BREAK, 2 for NT_ARM_HW_WATCH); all remaining UAPI slots
/// are written as zero.
pub fn encode_hwdebug_state(
    regs: &[DbgReg; HWDEBUG_REG_SLOTS],
    count: usize,
) -> [u8; USER_HWDEBUG_STATE_SIZE] {
    let mut buf = [0u8; USER_HWDEBUG_STATE_SIZE];
    let info = (HWDEBUG_ARCH_V8 << 8) | count as u32;
    buf[0..4].copy_from_slice(&info.to_le_bytes());
    for (index, reg) in regs.iter().enumerate() {
        let at = 8 + index * 16;
        buf[at..at + 8].copy_from_slice(&reg.addr.to_le_bytes());
        buf[at + 8..at + 12].copy_from_slice(&reg.ctrl.to_le_bytes());
    }
    buf
}

/// Decode a struct user_hwdebug_state image into the slots it carries.
///
/// The kernel accepts a short image and only updates the pairs it contains, so the caller gets
/// the number of complete (address, control) pairs back alongside the decoded values. A header
/// alone is valid and carries no registers; an image shorter than the header is not.
pub fn decode_hwdebug_state(bytes: &[u8]) -> Option<([DbgReg; HWDEBUG_REG_SLOTS], usize)> {
    if bytes.len() < 8 {
        return None;
    }
    let mut regs = [DbgReg::default(); HWDEBUG_REG_SLOTS];
    let count = ((bytes.len() - 8) / 16).min(HWDEBUG_REG_SLOTS);
    for (index, reg) in regs.iter_mut().enumerate().take(count) {
        let at = 8 + index * 16;
        *reg = DbgReg {
            addr: u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()),
            ctrl: u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap()),
        };
    }
    Some((regs, count))
}

/// One matching data access reported by [WatchMemory].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WatchHit {
    /// Address of the watched access.
    pub addr: u64,
    /// Whether the access was a store.
    pub write: bool,
}

/// A Memory wrapper that reports the first watched data access of one instruction.
///
/// The interpreter only knows Memory, so wrapping the tracee's address space for the duration of
/// a step is enough to observe every load and store without teaching the decoder about debug
/// registers. Instruction fetches go through Memory::fetch and are deliberately not data
/// watchpoint hits. The wrapper is only installed while the tracee has an enabled watchpoint,
/// keeping the common path free of per-access checks.
#[derive(Debug)]
pub struct WatchMemory<'a, M: Memory> {
    inner: &'a mut M,
    watches: [DbgReg; ARM_MAX_WRP],
    hit: Cell<Option<WatchHit>>,
}

impl<'a, M: Memory> WatchMemory<'a, M> {
    /// Wrap inner with the watchpoint slots that should fire during the next step.
    pub fn new(inner: &'a mut M, watches: [DbgReg; ARM_MAX_WRP]) -> Self {
        WatchMemory {
            inner,
            watches,
            hit: Cell::new(None),
        }
    }

    /// Take the first watched access of the step, if any.
    pub fn hit(&self) -> Option<WatchHit> {
        self.hit.take()
    }

    fn note(&self, addr: GuestAddr, len: u64, write: bool) {
        if len == 0 || self.hit.get().is_some() {
            return;
        }
        if self
            .watches
            .iter()
            .any(|watch| watch.watch_hit(addr, len, write))
        {
            self.hit.set(Some(WatchHit { addr, write }));
        }
    }
}

impl<M: Memory> Memory for WatchMemory<'_, M> {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), rox_mem::MemError> {
        let result = self.inner.read(addr, buf);
        if result.is_ok() {
            self.note(addr, buf.len() as u64, false);
        }
        result
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), rox_mem::MemError> {
        let result = self.inner.write(addr, buf);
        if result.is_ok() {
            self.note(addr, buf.len() as u64, true);
        }
        result
    }

    fn fetch(&self, pc: GuestAddr) -> Result<u32, rox_mem::MemError> {
        self.inner.fetch(pc)
    }
}

/// What the tracee should do after the tracer resumes it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ResumeMode {
    /// The tracee is stopped and must not be scheduled.
    #[default]
    Stopped,
    /// Run until the next signal or explicit stop.
    Continue,
    /// Execute one instruction and stop with SIGTRAP.
    SingleStep,
    /// Stop at the next syscall entry and exit with SIGTRAP|0x80 (or SIGTRAP).
    Syscall,
}

/// A syscall stopped at entry and not executed yet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PendingSyscall {
    /// Pid of the tracee that must execute it.
    pub pid: u32,
    /// Syscall number (x8 at the svc).
    pub number: u64,
    /// Syscall arguments (x0..x5 at the svc).
    pub args: [u64; 6],
    /// The seccomp RET_TRACE event for this call was already reported, so the gate must not
    /// stop on it a second time.
    pub seccomp_reported: bool,
}

/// One traced process.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Tracee {
    /// Pid of the tracer.
    pub tracer: u32,
    /// The resume request currently in effect.
    pub mode: ResumeMode,
    /// The PTRACE_O_* options selected by the tracer.
    pub options: u32,
    /// The PTRACE_GETEVENTMSG value of the current stop.
    pub event: u64,
    /// Whether the current stop has an event message.
    pub event_set: bool,
    /// The siginfo_t reported by PTRACE_GETSIGINFO for the current stop.
    pub siginfo: Option<signal::SigInfo>,
    /// The queued signal of a signal-delivery-stop, awaiting the tracer's decision.
    pub pending_signal: Option<signal::SigInfo>,
    /// A blocking syscall reported at entry has now resumed; its exit stop is still owed.
    pub syscall_exit: bool,
    /// The next svc trap is a retry of a syscall whose entry stop was already reported.
    pub retry_entry: bool,
    /// DBGBVR/DBGBCR pairs, including the UAPI slots beyond the four usable ones.
    pub breakpoints: [DbgReg; HWDEBUG_REG_SLOTS],
    /// DBGWVR/DBGWCR pairs, including the UAPI slots beyond the two usable ones.
    pub watchpoints: [DbgReg; HWDEBUG_REG_SLOTS],
    /// A hardware breakpoint stopped the tracee and the kernel owes one single-step over it.
    ///
    /// arm64 executes the instruction under the breakpoint with the debug registers disabled and
    /// only then lets the tracer observe the stop, so resuming a breakpoint stop with CONT must
    /// not immediately re-trigger the same breakpoint. This is that one-instruction suspension.
    pub suppress_hw: bool,
}

impl Tracee {
    /// A freshly attached tracee with no options and no pending event.
    pub const fn new(tracer: u32) -> Self {
        Tracee {
            tracer,
            mode: ResumeMode::Stopped,
            options: 0,
            event: 0,
            event_set: false,
            siginfo: None,
            pending_signal: None,
            syscall_exit: false,
            retry_entry: false,
            breakpoints: [DbgReg { addr: 0, ctrl: 0 }; HWDEBUG_REG_SLOTS],
            watchpoints: [DbgReg { addr: 0, ctrl: 0 }; HWDEBUG_REG_SLOTS],
            suppress_hw: false,
        }
    }

    /// Whether mask (one or more PTRACE_O_* bits) is selected.
    pub const fn opted(&self, mask: u32) -> bool {
        self.options & mask != 0
    }

    /// Clear the per-stop report fields; the resume mode and options stay.
    pub fn clear_stop(&mut self) {
        self.event = 0;
        self.event_set = false;
        self.siginfo = None;
    }

    /// Whether an execute breakpoint in the four usable slots matches pc.
    pub fn breakpoint_hit(&self, pc: u64) -> bool {
        self.breakpoints[..ARM_MAX_BRP]
            .iter()
            .any(|reg| reg.breakpoint_hit(pc))
    }

    /// The two usable watchpoint slots, copied so the runner can wrap memory without borrowing
    /// the tracee table.
    pub fn watchpoint_slots(&self) -> [DbgReg; ARM_MAX_WRP] {
        let mut slots = [DbgReg::default(); ARM_MAX_WRP];
        slots.copy_from_slice(&self.watchpoints[..ARM_MAX_WRP]);
        slots
    }

    /// Whether any usable watchpoint slot is enabled.
    pub fn has_enabled_watchpoints(&self) -> bool {
        self.watchpoints[..ARM_MAX_WRP]
            .iter()
            .any(|reg| reg.enabled())
    }
}

/// Every traced guest process.
#[derive(Clone, Debug, Default)]
pub struct PtraceTable {
    entries: Vec<(u32, Tracee)>,
}

impl PtraceTable {
    /// Start tracing tracee on behalf of tracer with no options selected.
    pub fn insert(&mut self, tracee: u32, tracer: u32) {
        self.insert_with(tracee, tracer, 0);
    }

    /// Start tracing tracee on behalf of tracer with an explicit option word.
    pub fn insert_with(&mut self, tracee: u32, tracer: u32, options: u32) {
        match self.entries.iter_mut().find(|(pid, _)| *pid == tracee) {
            Some((_, state)) => {
                *state = Tracee::new(tracer);
                state.options = options;
            }
            None => self.entries.push((
                tracee,
                Tracee {
                    options,
                    ..Tracee::new(tracer)
                },
            )),
        }
    }

    /// Stop tracing tracee; returns whether it was traced.
    pub fn remove(&mut self, tracee: u32) -> bool {
        match self.entries.iter().position(|(pid, _)| *pid == tracee) {
            Some(index) => {
                self.entries.remove(index);
                true
            }
            None => false,
        }
    }

    /// The tracee state, if pid is traced.
    pub fn get(&self, pid: u32) -> Option<&Tracee> {
        self.entries
            .iter()
            .find(|(tracee, _)| *tracee == pid)
            .map(|(_, state)| state)
    }

    /// The mutable tracee state, if pid is traced.
    pub fn get_mut(&mut self, pid: u32) -> Option<&mut Tracee> {
        self.entries
            .iter_mut()
            .find(|(tracee, _)| *tracee == pid)
            .map(|(_, state)| state)
    }

    /// Whether pid is traced.
    pub fn is_traced(&self, pid: u32) -> bool {
        self.get(pid).is_some()
    }

    /// Pids of every tracee currently traced by tracer.
    pub fn tracees_of(&self, tracer: u32) -> Vec<u32> {
        self.entries
            .iter()
            .filter(|(_, state)| state.tracer == tracer)
            .map(|(pid, _)| *pid)
            .collect()
    }
}

/// Encode struct user_pt_regs.
pub fn encode_user_regs(cpu: &CpuState) -> [u8; USER_PT_REGS_SIZE] {
    let mut buf = [0u8; USER_PT_REGS_SIZE];
    for (index, value) in cpu.x.iter().enumerate() {
        buf[index * 8..index * 8 + 8].copy_from_slice(&value.to_le_bytes());
    }
    buf[31 * 8..32 * 8].copy_from_slice(&cpu.sp.to_le_bytes());
    buf[32 * 8..33 * 8].copy_from_slice(&cpu.pc.to_le_bytes());
    // PSTATE carries the condition flags in bits 31..28, the same positions CpuState uses.
    buf[33 * 8..34 * 8].copy_from_slice(&(u64::from(cpu.nzcv) & 0xf000_0000).to_le_bytes());
    buf
}

/// Apply a struct user_pt_regs image to cpu.
///
/// Returns false when the image is too short to be one. Only the NZCV bits of PSTATE are
/// modelled; the DAIF and mode bits have no guest-visible meaning in user mode here.
pub fn decode_user_regs(cpu: &mut CpuState, bytes: &[u8]) -> bool {
    if bytes.len() < USER_PT_REGS_SIZE {
        return false;
    }
    for index in 0..31 {
        let at = index * 8;
        cpu.x[index] = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    }
    cpu.sp = u64::from_le_bytes(bytes[31 * 8..32 * 8].try_into().unwrap());
    cpu.pc = u64::from_le_bytes(bytes[32 * 8..33 * 8].try_into().unwrap());
    let pstate = u64::from_le_bytes(bytes[33 * 8..34 * 8].try_into().unwrap());
    cpu.nzcv = (pstate as u32) & 0xf000_0000;
    cpu.exclusive_valid = false;
    true
}

/// Encode struct user_fpsimd_state.
pub fn encode_fpsimd(cpu: &CpuState) -> [u8; USER_FPSIMD_SIZE] {
    let mut buf = [0u8; USER_FPSIMD_SIZE];
    for index in 0..32 {
        buf[index * 16..index * 16 + 16].copy_from_slice(&cpu.v[index].to_le_bytes());
    }
    buf[512..516].copy_from_slice(&cpu.fpsr.to_le_bytes());
    buf[516..520].copy_from_slice(&cpu.fpcr.to_le_bytes());
    buf
}

/// Apply a struct user_fpsimd_state image to cpu.
pub fn decode_fpsimd(cpu: &mut CpuState, bytes: &[u8]) -> bool {
    if bytes.len() < USER_FPSIMD_SIZE {
        return false;
    }
    for index in 0..32 {
        let at = index * 16;
        let value = u128::from_le_bytes(bytes[at..at + 16].try_into().unwrap());
        cpu.set_vr(index as u8, value);
    }
    cpu.fpsr = u32::from_le_bytes(bytes[512..516].try_into().unwrap());
    cpu.fpcr = u32::from_le_bytes(bytes[516..520].try_into().unwrap()) & rox_state::FPCR_WRITABLE;
    true
}

/// Encode one arm64 siginfo_t image from a queued signal.
///
/// The layout is the architecture-independent one: si_signo/si_errno/si_code at 0/4/8 and the
/// union at offset 16. This mirrors the siginfo a signal frame or waitid carries, and is what
/// PTRACE_GETSIGINFO returns for a signal-delivery-stop.
pub fn encode_siginfo(info: &signal::SigInfo) -> [u8; SIGINFO_SIZE] {
    let mut buf = [0u8; SIGINFO_SIZE];
    buf[0..4].copy_from_slice(&(info.signo as u32).to_le_bytes());
    buf[4..8].copy_from_slice(&(info.errno as u32).to_le_bytes());
    buf[8..12].copy_from_slice(&(info.code as u32).to_le_bytes());
    if info.signo == signal::SIGCHLD {
        buf[16..20].copy_from_slice(&info.pid.to_le_bytes());
        buf[20..24].copy_from_slice(&info.uid.to_le_bytes());
        buf[24..28].copy_from_slice(&(info.status as u32).to_le_bytes());
    } else if info.code == signal::SI_USER || info.code == signal::SI_TKILL {
        buf[16..20].copy_from_slice(&info.pid.to_le_bytes());
        buf[20..24].copy_from_slice(&info.uid.to_le_bytes());
    } else if info.code == signal::SI_TIMER {
        buf[16..20].copy_from_slice(&(info.timerid as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&(info.overrun as u32).to_le_bytes());
        buf[24..32].copy_from_slice(&info.value.to_le_bytes());
    } else {
        buf[16..24].copy_from_slice(&info.addr.to_le_bytes());
    }
    buf
}

/// Decode the fields of an arm64 siginfo_t image; None when si_signo is not a real signal.
///
/// This is the PTRACE_SETSIGINFO direction. A tracer usually changes si_code/si_pid/si_addr and
/// leaves si_signo alone, so the number is validated but the caller decides which one to deliver.
pub fn decode_siginfo(bytes: &[u8]) -> Option<signal::SigInfo> {
    if bytes.len() < SIGINFO_SIZE {
        return None;
    }
    let signo = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as i32;
    if !(1..=signal::NSIG as i32).contains(&signo) {
        return None;
    }
    let errno = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as i32;
    let code = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as i32;
    // The union is interpreted by the kind of signal, exactly like the frame encoder: a
    // SIGCHLD carries si_pid/si_uid/si_status, an SI_USER/SI_TKILL signal its sender, an
    // SI_TIMER signal the timer fields and a fault the address.
    let mut info = signal::SigInfo {
        signo,
        errno,
        code,
        pid: 0,
        uid: 0,
        addr: 0,
        status: 0,
        timerid: 0,
        overrun: 0,
        value: 0,
    };
    if signo == signal::SIGCHLD {
        info.pid = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        info.uid = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        info.status = i32::from_le_bytes(bytes[24..28].try_into().unwrap());
    } else if code == signal::SI_USER || code == signal::SI_TKILL {
        info.pid = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        info.uid = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    } else if code == signal::SI_TIMER {
        info.timerid = i32::from_le_bytes(bytes[16..20].try_into().unwrap());
        info.overrun = i32::from_le_bytes(bytes[20..24].try_into().unwrap());
        info.value = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    } else {
        info.addr = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    }
    Some(info)
}

#[cfg(test)]
mod tests {
    use rox_mem::FlatMemory;

    use super::*;

    fn bp(addr: u64) -> DbgReg {
        DbgReg {
            addr,
            ctrl: DBG_CTRL_ENABLE
                | (2 << DBG_CTRL_PRIVILEGE_SHIFT)
                | (DBG_TYPE_EXECUTE << DBG_CTRL_TYPE_SHIFT)
                | (DBG_LEN_4 << DBG_CTRL_LEN_SHIFT),
        }
    }

    fn wp(addr: u64, access: u32, len: u32) -> DbgReg {
        DbgReg {
            addr,
            ctrl: DBG_CTRL_ENABLE
                | (2 << DBG_CTRL_PRIVILEGE_SHIFT)
                | (access << DBG_CTRL_TYPE_SHIFT)
                | (len << DBG_CTRL_LEN_SHIFT),
        }
    }

    #[test]
    fn user_pt_regs_round_trip_preserves_gprs_sp_pc_and_nzcv() {
        let mut cpu = CpuState::new();
        for (index, value) in cpu.x.iter_mut().enumerate() {
            *value = 0x0100_0000_0000_0000u64 + index as u64;
        }
        cpu.sp = 0x7fff_ffff_f000;
        cpu.pc = 0x4000_0000;
        cpu.nzcv = 0xa000_0000;
        let bytes = encode_user_regs(&cpu);
        assert_eq!(bytes.len(), 272);
        assert_eq!(&bytes[248..256], &cpu.sp.to_le_bytes());
        assert_eq!(&bytes[256..264], &cpu.pc.to_le_bytes());
        let mut decoded = CpuState::new();
        assert!(decode_user_regs(&mut decoded, &bytes));
        assert_eq!(decoded.x, cpu.x);
        assert_eq!(decoded.sp, cpu.sp);
        assert_eq!(decoded.pc, cpu.pc);
        assert_eq!(decoded.nzcv, cpu.nzcv);
    }

    #[test]
    fn fpsimd_round_trip_preserves_vectors_and_control() {
        let mut cpu = CpuState::new();
        for index in 0..32 {
            cpu.set_vr(index, u128::from(index as u64) << 64 | 0xfeed_face);
        }
        cpu.fpsr = 0x0800_0000;
        cpu.fpcr = 0x0300_0000;
        let bytes = encode_fpsimd(&cpu);
        assert_eq!(bytes.len(), 528);
        let mut decoded = CpuState::new();
        assert!(decode_fpsimd(&mut decoded, &bytes));
        assert_eq!(decoded.v, cpu.v);
        assert_eq!(decoded.fpsr, cpu.fpsr);
        assert_eq!(decoded.fpcr, cpu.fpcr);
    }

    #[test]
    fn short_register_images_are_rejected() {
        let mut cpu = CpuState::new();
        assert!(!decode_user_regs(&mut cpu, &[0u8; 271]));
        assert!(!decode_fpsimd(&mut cpu, &[0u8; 527]));
    }

    #[test]
    fn tracing_table_tracks_and_removes_tracees() {
        let mut table = PtraceTable::default();
        table.insert(20, 10);
        table.insert(21, 10);
        assert!(table.is_traced(20));
        assert_eq!(table.tracees_of(10), vec![20, 21]);
        assert_eq!(table.get(20).unwrap().tracer, 10);
        table.get_mut(20).unwrap().mode = ResumeMode::Syscall;
        assert_eq!(table.get(20).unwrap().mode, ResumeMode::Syscall);
        assert!(table.remove(20));
        assert!(!table.is_traced(20));
        assert!(!table.remove(20));
    }

    #[test]
    fn options_are_per_tracee_and_limited_to_the_supported_mask() {
        let mut table = PtraceTable::default();
        table.insert_with(20, 10, option::TRACESYSGOOD | option::TRACEEXEC);
        let tracee = table.get(20).unwrap();
        assert!(tracee.opted(option::TRACESYSGOOD));
        assert!(tracee.opted(option::TRACEEXEC));
        assert!(!tracee.opted(option::TRACEFORK));
        assert_eq!(
            option::SUPPORTED,
            option::TRACESYSGOOD
                | option::TRACEFORK
                | option::TRACEVFORK
                | option::TRACECLONE
                | option::TRACEEXEC
                | option::TRACESECCOMP
                | option::EXITKILL
        );
        assert_eq!(option::SUPPORTED & 0x0020_0040, 0);
    }

    #[test]
    fn event_stops_encode_in_the_high_byte_and_keep_sigtrap_in_wstopsig() {
        let stop = event_stop(event::EXEC);
        assert_eq!(stop & 0xff, signal::SIGTRAP);
        assert_eq!(stop_event(stop), event::EXEC);
        assert_eq!(event_stop(event::FORK) >> 8, event::FORK as i32);
        // A plain SIGTRAP and a syscall stop are not event stops.
        assert_eq!(stop_event(signal::SIGTRAP), 0);
        assert_eq!(stop_event(SYSCALL_STOP), 0);
        assert_eq!(stop_event(signal::SIGUSR1), 0);
    }

    #[test]
    fn siginfo_round_trips_user_and_fault_payloads() {
        let user = signal::SigInfo::user(signal::SIGUSR1, 4242, 1000);
        let bytes = encode_siginfo(&user);
        assert_eq!(bytes.len(), SIGINFO_SIZE);
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 10);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 0);
        let decoded = decode_siginfo(&bytes).unwrap();
        assert_eq!(decoded, user);
        let fault = signal::SigInfo::fault(signal::SIGSEGV, signal::SEGV_MAPERR, 0x1234_5000);
        let decoded = decode_siginfo(&encode_siginfo(&fault)).unwrap();
        assert_eq!(decoded.addr, 0x1234_5000);
        assert_eq!(decoded.code, signal::SEGV_MAPERR);
        // A zeroed image is not a signal, and a short image is refused.
        assert!(decode_siginfo(&[0u8; SIGINFO_SIZE]).is_none());
        assert!(decode_siginfo(&[0u8; 16]).is_none());
    }

    #[test]
    fn a_new_tracee_starts_stopped_without_options_or_events() {
        let tracee = Tracee::new(7);
        assert_eq!(tracee.mode, ResumeMode::Stopped);
        assert_eq!(tracee.options, 0);
        assert!(!tracee.event_set);
        assert!(tracee.siginfo.is_none());
        assert!(tracee.pending_signal.is_none());
        assert!(!tracee.syscall_exit);
        let mut tracee = tracee;
        tracee.event = 9;
        tracee.event_set = true;
        tracee.siginfo = Some(signal::SigInfo::user(signal::SIGUSR2, 1, 2));
        tracee.clear_stop();
        assert_eq!(tracee.event, 0);
        assert!(!tracee.event_set);
        assert!(tracee.siginfo.is_none());
    }

    #[test]
    fn hwdebug_breakpoint_control_round_trips_and_matches_pc() {
        let reg = bp(0x4000_0000);
        assert_eq!(normalize_hwdebug_reg(note::NT_ARM_HW_BREAK, reg), Some(reg));
        assert!(reg.breakpoint_hit(0x4000_0000));
        assert!(!reg.breakpoint_hit(0x4000_0004));
        assert!(!reg.watch_hit(0x4000_0000, 4, false));

        // An unaligned breakpoint keeps its offset in BAS, exactly like DBGBCR.
        let unaligned = bp(0x4000_0002);
        let normalized = normalize_hwdebug_reg(note::NT_ARM_HW_BREAK, unaligned).unwrap();
        assert_eq!(normalized.addr, 0x4000_0000);
        assert_eq!(normalized.len_bits(), DBG_LEN_4 << 2);
        assert!(normalized.breakpoint_hit(0x4000_0002));
        assert!(!normalized.breakpoint_hit(0x4000_0000));

        // A disabled slot is stored verbatim so a tracer can stage it before enabling.
        let disabled = DbgReg {
            addr: 0x1002,
            ctrl: 0,
        };
        assert_eq!(
            normalize_hwdebug_reg(note::NT_ARM_HW_BREAK, disabled),
            Some(disabled)
        );
    }

    #[test]
    fn hwdebug_watchpoint_ranges_follow_the_byte_address_select() {
        // A store watchpoint for eight bytes at 0x8000.
        let store = wp(0x8000, DBG_TYPE_STORE, DBG_LEN_8);
        assert_eq!(
            normalize_hwdebug_reg(note::NT_ARM_HW_WATCH, store),
            Some(store)
        );
        assert!(store.watch_hit(0x8000, 8, true));
        assert!(store.watch_hit(0x8004, 4, true));
        assert!(!store.watch_hit(0x8008, 4, true));
        // A store watchpoint is not a load watchpoint.
        assert!(!store.watch_hit(0x8000, 8, false));
        assert!(!store.breakpoint_hit(0x8000));

        let load = wp(0x8000, DBG_TYPE_LOAD, DBG_LEN_4);
        assert!(load.watch_hit(0x8000, 4, false));
        assert!(!load.watch_hit(0x8000, 4, true));

        let either = wp(0x8000, DBG_TYPE_LOAD_STORE, DBG_LEN_2);
        assert!(either.watch_hit(0x8000, 1, false));
        assert!(either.watch_hit(0x8001, 1, true));

        // A four-byte watchpoint at 0x8004 is stored as base 0x8000 with BAS shifted by four.
        let unaligned =
            normalize_hwdebug_reg(note::NT_ARM_HW_WATCH, wp(0x8004, DBG_TYPE_STORE, DBG_LEN_4))
                .unwrap();
        assert_eq!(unaligned.addr, 0x8000);
        assert_eq!(unaligned.len_bits(), DBG_LEN_4 << 4);
        assert!(unaligned.watch_hit(0x8004, 4, true));
        assert!(!unaligned.watch_hit(0x8000, 4, true));
    }

    #[test]
    fn hwdebug_state_round_trips_the_uapi_layout() {
        let mut regs = [DbgReg::default(); HWDEBUG_REG_SLOTS];
        regs[0] = bp(0x4000_0000);
        regs[1] = wp(0x8000, DBG_TYPE_LOAD_STORE, DBG_LEN_8);
        regs[5] = DbgReg {
            addr: 0x1234_5678,
            ctrl: 0xdead_beef,
        };
        let bytes = encode_hwdebug_state(&regs, ARM_MAX_BRP);
        assert_eq!(bytes.len(), 264);
        let info = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(info & 0xff, 4);
        assert_eq!(info >> 8, HWDEBUG_ARCH_V8);
        let (decoded, count) = decode_hwdebug_state(&bytes).unwrap();
        assert_eq!(count, HWDEBUG_REG_SLOTS);
        assert_eq!(decoded, regs);

        // The kernel accepts a short image and decodes only the complete pairs it carries.
        let (short, count) = decode_hwdebug_state(&bytes[..8 + 2 * 16]).unwrap();
        assert_eq!(count, 2);
        assert_eq!(short[0], regs[0]);
        assert_eq!(short[1], regs[1]);
        assert_eq!(short[2], DbgReg::default());
        assert!(decode_hwdebug_state(&[0u8; 7]).is_none());
    }

    #[test]
    fn hwdebug_invalid_controls_are_rejected() {
        // Breakpoints are execute-only, four bytes and BAS 0xf.
        assert!(
            normalize_hwdebug_reg(note::NT_ARM_HW_BREAK, wp(0x4000, DBG_TYPE_STORE, DBG_LEN_4))
                .is_none()
        );
        assert!(normalize_hwdebug_reg(note::NT_ARM_HW_BREAK, bp(0x4000)).is_some());
        let mut eight = bp(0x4000);
        eight.ctrl = (eight.ctrl & !(DBG_CTRL_LEN_MASK << DBG_CTRL_LEN_SHIFT))
            | (DBG_LEN_8 << DBG_CTRL_LEN_SHIFT);
        assert_eq!(normalize_hwdebug_reg(note::NT_ARM_HW_BREAK, eight), None);

        // Watchpoints accept load, store and load-or-store, and 1/2/4/8 bytes only.
        assert!(
            normalize_hwdebug_reg(
                note::NT_ARM_HW_WATCH,
                wp(0x8000, DBG_TYPE_EXECUTE, DBG_LEN_4)
            )
            .is_none()
        );
        assert!(
            normalize_hwdebug_reg(note::NT_ARM_HW_WATCH, wp(0x8000, DBG_TYPE_STORE, 0x7)).is_none()
        );
        assert!(
            normalize_hwdebug_reg(note::NT_ARM_HW_WATCH, wp(0x8000, DBG_TYPE_STORE, DBG_LEN_4))
                .is_some()
        );
    }

    #[test]
    fn hwdebug_only_the_usable_slots_are_armed() {
        let mut tracee = Tracee::new(7);
        assert!(!tracee.breakpoint_hit(0x4000));
        assert!(!tracee.has_enabled_watchpoints());

        tracee.breakpoints[ARM_MAX_BRP - 1] = bp(0x4000);
        tracee.breakpoints[ARM_MAX_BRP] = bp(0x5000);
        assert!(tracee.breakpoint_hit(0x4000));
        assert!(!tracee.breakpoint_hit(0x5000));

        tracee.watchpoints[ARM_MAX_WRP - 1] = wp(0x8000, DBG_TYPE_STORE, DBG_LEN_8);
        tracee.watchpoints[ARM_MAX_WRP] = wp(0x9000, DBG_TYPE_STORE, DBG_LEN_8);
        assert!(tracee.has_enabled_watchpoints());
        assert_eq!(
            tracee.watchpoint_slots(),
            [DbgReg::default(), wp(0x8000, DBG_TYPE_STORE, DBG_LEN_8)]
        );
    }

    #[test]
    fn watch_memory_reports_the_first_matching_data_access() {
        let mut mem = FlatMemory::new(64);
        let watches = [
            wp(0x10, DBG_TYPE_STORE, DBG_LEN_8),
            wp(0x20, DBG_TYPE_LOAD, DBG_LEN_4),
        ];
        let mut watched = WatchMemory::new(&mut mem, watches);

        watched.write_u32(0x10, 0x1122_3344).unwrap();
        assert_eq!(
            watched.hit(),
            Some(WatchHit {
                addr: 0x10,
                write: true
            })
        );
        assert_eq!(watched.hit(), None);

        // A load does not match the store watchpoint and a store outside both ranges is quiet.
        assert_eq!(watched.read_u32(0x10).unwrap(), 0x1122_3344);
        assert_eq!(watched.hit(), None);
        watched.write_u32(0x18, 0).unwrap();
        assert_eq!(watched.hit(), None);

        watched.read_u32(0x20).unwrap();
        assert_eq!(
            watched.hit(),
            Some(WatchHit {
                addr: 0x20,
                write: false
            })
        );
        assert_eq!(watched.inner.read_u32(0x10).unwrap(), 0x1122_3344);
    }
}
