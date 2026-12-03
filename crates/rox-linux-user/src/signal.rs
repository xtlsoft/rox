//! Guest signal delivery for single-threaded arm64 linux-user processes.
//!
//! This module owns the process signal state (dispositions, blocked mask, alternate stack,
//! pending signals and the ITIMER_REAL deadline) and the arm64 rt_sigframe: it builds the
//! frame on the guest stack when a handler must run, and restores the context saved by
//! rt_sigreturn.
//!
//! # Frame layout
//!
//! The frame is the kernel's struct rt_sigframe for 64-bit arm64: a 128-byte siginfo_t
//! followed by a 4560-byte ucontext, 4688 bytes in total. The kernel lays out the ucontext as
//! uc_flags, uc_link, uc_stack, uc_sigmask (8 significant bytes followed by 120 bytes of
//! padding, because a userspace sigset_t is 128 bytes) and then the 16-byte aligned
//! sigcontext, whose __reserved[4096] array starts with an fpsimd_context record:
//!
//! | offset | size | field |
//! |--------|------|-------|
//! | 0      | 128  | siginfo_t: si_signo/si_errno/si_code at 0/4/8, union at 16 |
//! | 128    | 8    | uc_flags |
//! | 136    | 8    | uc_link |
//! | 144    | 24   | uc_stack: ss_sp 144, ss_flags 152, ss_size 160 |
//! | 168    | 128  | uc_sigmask (the kernel writes and reads the first 8 bytes) |
//! | 304    | 8    | sigcontext.fault_address |
//! | 312    | 248  | sigcontext.regs[31]: x0..x30 |
//! | 560    | 8    | sigcontext.sp |
//! | 568    | 8    | sigcontext.pc |
//! | 576    | 8    | sigcontext.pstate (NZCV in bits 31..28, EL0t mode) |
//! | 584    | 8    | padding before the 16-byte aligned __reserved |
//! | 592    | 4096 | __reserved: fpsimd_context at 592 (magic 0x4650_8001, size 528,
//! fpsr 600, fpcr 604, vregs[32] 608..1120) |
//!
//! When the process has SVE enabled, an sve_context record (magic 0x5356_4501, head.size
//! rounded up to 16 bytes, vl in bytes, flags 0 or SVE_SIG_FLAG_SM) follows fpsimd_context,
//! either inline at 1120 or, when it does not fit in the remaining 3560 bytes of
//! __reserved[], through an extra_context record that points at space appended after the
//! 4688-byte base frame. The payload is the UAPI order: 32 Z registers of `vl` bytes at +16,
//! 16 P registers of `vl / 8` bytes, then FFR of `vl / 8` bytes. While PSTATE.SM is set the
//! flags carry SVE_SIG_FLAG_SM and `vl` is the streaming SVL.
//!
//! On an SME persona two more records follow in the kernel order: a za_context (magic
//! 0x5436_6345, vl in bytes, then the `vl` x `vl` ZA square at +16) while PSTATE.ZA is live,
//! and a zt_context (magic 0x5a54_4e01, nregs = 1, then the 64-byte ZT0 at +16).  The kernel
//! always writes an sve_context and a za_context on an SME system; rox writes header-only
//! (size 16) forms when the corresponding register file is not live.  When the persona
//! advertises FEAT_FPMR (HWCAP2_FPMR), a fpmr_context (magic 0x4650_4d52, size 16, the 64-bit
//! FPMR at +8) follows the ZT record in the kernel's allocation order.  Once any record needs
//! the out-of-line block, every later record is written there too; the single extra_context
//! records its absolute datap and size.
//!
//! These offsets were checked against the aarch64 glibc and kernel headers
//! (sizeof(ucontext_t) == 4560, offsetof(ucontext_t, uc_mcontext) == 176,
//! offsetof(struct sigcontext, __reserved) == 288) and against qemu-aarch64.
//!
//! # Delivery policy
//!
//! * A signal with a handler is delivered immediately when it is unblocked. Faults
//!   (SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGTRAP) are forced: they are delivered even when the
//!   guest blocked them, exactly as the kernel does for synchronous signals.
//! * The handler runs with x0 = signo, x1 = &frame->info, x2 = &frame->uc,
//!   x30 = the restorer, sp = the frame and pc = the handler. Every other register keeps the
//!   interrupted value, which is also saved in the frame.
//! * The delivered signal is added to the blocked mask for the duration of the handler unless
//!   SA_NODEFER is set; SA_RESETHAND resets the disposition to SIG_DFL on entry;
//!   SA_ONSTACK switches to the alternate signal stack when one is installed and the guest is
//!   not already running on it.
//! * A signal with SIG_IGN, or with a default action of "ignore", is discarded. A default
//!   "terminate"/"stop" action ends the process with 128 + signo (there is no scheduler, so
//!   stopping is reported as termination; see DefaultAction).
//!
//! # What is not implemented
//!
//! Threads, fork and job control do not exist here, so only self-directed signals are
//! delivered, there is no SIGCHLD, and stop/continue is not modelled. SA_RESTART has no
//! meaning because syscalls are never interrupted. Mainline Linux and qemu-aarch64 8.2 require
//! sve_context.vl to equal the thread's current VL at rt_sigreturn; rox instead restores the
//! VL saved in the frame, which lets an SVE handler run at a different VL and return to the
//! interrupted one (see `sve_handler_can_change_the_vl_and_sigreturn_restores_it`).  The same
//! permissive rule applies to the streaming SVL and to entering or leaving streaming mode, and
//! an SVE-SM context and a live ZA context must still agree on the SVL.

use rox_mem::{AddressSpace, MemError, Memory, PAGE_SIZE, Perms, VmaKind};
use rox_state::{CpuState, PReg, SVCR_MASK, ZReg};

/// Number of signals the arm64 Linux ABI defines (_NSIG); valid signal numbers are 1..=64.
pub const NSIG: usize = 64;
/// sizeof(kernel sigset_t) on 64-bit arm64: one word.
pub const SIGSET_SIZE: usize = 8;
/// Smallest alternate signal stack the kernel accepts (MINSIGSTKSZ for arm64).
pub const MINSIGSTKSZ: u64 = 5120;

/// SIGHUP.
pub const SIGHUP: i32 = 1;
/// SIGINT.
pub const SIGINT: i32 = 2;
/// SIGQUIT.
pub const SIGQUIT: i32 = 3;
/// SIGILL: illegal instruction.
pub const SIGILL: i32 = 4;
/// SIGTRAP: breakpoint or trap.
pub const SIGTRAP: i32 = 5;
/// SIGABRT.
pub const SIGABRT: i32 = 6;
/// SIGBUS: bus error, including unaligned exclusive accesses.
pub const SIGBUS: i32 = 7;
/// SIGFPE: arithmetic exception.
pub const SIGFPE: i32 = 8;
/// SIGKILL: cannot be caught, blocked or ignored.
pub const SIGKILL: i32 = 9;
/// SIGUSR1.
pub const SIGUSR1: i32 = 10;
/// SIGSEGV: invalid memory reference.
pub const SIGSEGV: i32 = 11;
/// SIGUSR2.
pub const SIGUSR2: i32 = 12;
/// SIGPIPE.
pub const SIGPIPE: i32 = 13;
/// SIGALRM: interval timer expired.
pub const SIGALRM: i32 = 14;
/// SIGVTALRM: `ITIMER_VIRTUAL` expired.
pub const SIGVTALRM: i32 = 26;
/// SIGPROF: `ITIMER_PROF` expired.
pub const SIGPROF: i32 = 27;
/// SIGTERM.
pub const SIGTERM: i32 = 15;
/// SIGCHLD.
pub const SIGCHLD: i32 = 17;
/// SIGCONT.
pub const SIGCONT: i32 = 18;
/// SIGSTOP: cannot be caught, blocked or ignored.
pub const SIGSTOP: i32 = 19;
/// SIGTSTP.
pub const SIGTSTP: i32 = 20;
/// SIGTTIN.
pub const SIGTTIN: i32 = 21;
/// SIGTTOU.
pub const SIGTTOU: i32 = 22;
/// SIGURG.
pub const SIGURG: i32 = 23;
/// SIGXCPU: CPU time limit exceeded.
pub const SIGXCPU: i32 = 24;
/// SIGXFSZ: file size limit exceeded.
pub const SIGXFSZ: i32 = 25;
/// SIGWINCH.
pub const SIGWINCH: i32 = 28;
/// SIGSYS: bad system call, including a seccomp filter trap.
pub const SIGSYS: i32 = 31;

/// Handler value that selects the default action.
pub const SIG_DFL: u64 = 0;
/// Handler value that ignores the signal.
pub const SIG_IGN: u64 = 1;

/// SA_NOCLDSTOP: no SIGCHLD when a child stops (stored, never observed without threads).
pub const SA_NOCLDSTOP: u32 = 0x0000_0001;
/// SA_NOCLDWAIT: do not turn children into zombies.
pub const SA_NOCLDWAIT: u32 = 0x0000_0002;

/// Whether a parent with this `SIGCHLD` action has its children reaped automatically: an
/// ignored `SIGCHLD` or `SA_NOCLDWAIT` means an exiting child leaves no zombie, and a wait for
/// it reports `ECHILD` once no other child matches (POSIX.1-2001, Linux 2.6+).
pub fn auto_reaps_children(action: &SigAction) -> bool {
    action.handler == SIG_IGN || action.flags & SA_NOCLDWAIT != 0
}
/// SA_SIGINFO: the handler takes (int, siginfo_t *, void *).
pub const SA_SIGINFO: u32 = 0x0000_0004;
/// SA_RESTORER: sa_restorer is valid (the arm64 ABI always uses it).
pub const SA_RESTORER: u32 = 0x0400_0000;
/// SA_ONSTACK: run the handler on the alternate signal stack.
pub const SA_ONSTACK: u32 = 0x0800_0000;
/// SA_RESTART: restart interrupted syscalls (stored; syscalls are never interrupted here).
pub const SA_RESTART: u32 = 0x1000_0000;
/// SA_NODEFER: do not block the delivered signal inside its own handler.
pub const SA_NODEFER: u32 = 0x4000_0000;
/// SA_RESETHAND: reset the disposition to SIG_DFL before entering the handler.
pub const SA_RESETHAND: u32 = 0x8000_0000;

/// SIG_BLOCK for rt_sigprocmask.
pub const SIG_BLOCK: u32 = 0;
/// SIG_UNBLOCK for rt_sigprocmask.
pub const SIG_UNBLOCK: u32 = 1;
/// SIG_SETMASK for rt_sigprocmask.
pub const SIG_SETMASK: u32 = 2;

/// SS_ONSTACK: the process is running on its alternate signal stack.
pub const SS_ONSTACK: i32 = 1;
/// SS_DISABLE: the alternate signal stack is disabled.
pub const SS_DISABLE: i32 = 2;

/// si_code for a signal sent by kill(2)/raise(3).
pub const SI_USER: i32 = 0;
/// si_code for a kernel-generated signal such as an expired ITIMER_REAL.
pub const SI_KERNEL: i32 = 0x80;
/// si_code for a signal sent by tgkill(2)/tkill(2).
pub const SI_TKILL: i32 = -6;
/// si_code for a signal sent by sigqueue(2).
pub const SI_QUEUE: i32 = -1;
/// si_code for an expired POSIX timer (timer_create/timer_settime).
pub const SI_TIMER: i32 = -2;

/// SIGEV_SIGNAL: deliver the timer's signal.
pub const SIGEV_SIGNAL: i32 = 0;
/// SIGEV_NONE: a timer that expires without delivering a signal.
pub const SIGEV_NONE: i32 = 1;
/// SIGEV_THREAD: glibc implements this in userspace; the raw syscall never sees it.
pub const SIGEV_THREAD: i32 = 2;
/// SIGEV_THREAD_ID: deliver to one thread (`sigev_notify_thread_id`).
pub const SIGEV_THREAD_ID: i32 = 4;

/// SEGV_MAPERR: the faulting address is not mapped.
pub const SEGV_MAPERR: i32 = 1;
/// SEGV_ACCERR: the mapping does not allow the access.
pub const SEGV_ACCERR: i32 = 2;
/// BUS_ADRALN: invalid address alignment.
pub const BUS_ADRALN: i32 = 1;
/// ILL_ILLOPC: illegal opcode.
pub const ILL_ILLOPC: i32 = 1;
/// FPE_INTDIV: integer division by zero.
pub const FPE_INTDIV: i32 = 1;
/// TRAP_BRKPT: a BRK instruction.
pub const TRAP_BRKPT: i32 = 1;
/// TRAP_HWBKPT: a hardware breakpoint or watchpoint.
pub const TRAP_HWBKPT: i32 = 4;

/// Size of the arm64 struct rt_sigframe this module builds, in bytes.
pub const FRAME_SIZE: usize = 4688;
/// FPSIMD_MAGIC, the magic of the fpsimd_context record.
pub const FPSIMD_MAGIC: u32 = 0x4650_8001;
/// Size of an fpsimd_context record (head, fpsr, fpcr, 32 vector registers).
pub const FPSIMD_CONTEXT_SIZE: u32 = 528;
/// SVE_MAGIC, the magic of the sve_context record (UAPI `asm/sigcontext.h`).
pub const SVE_MAGIC: u32 = 0x5356_4501;
/// Size of the fixed sve_context header before the scalable payload starts.
pub const SVE_CONTEXT_HEADER_SIZE: u32 = 16;
/// `SVE_SIG_FLAG_SM`: the context describes streaming mode.
pub const SVE_SIG_FLAG_SM: u16 = 1;
/// ZA_MAGIC, the magic of the za_context record (UAPI `asm/sigcontext.h`).
pub const ZA_MAGIC: u32 = 0x5436_6345;
/// ZT_MAGIC, the magic of the zt_context record (UAPI `asm/sigcontext.h`).
pub const ZT_MAGIC: u32 = 0x5a54_4e01;
/// TPIDR2_MAGIC, the magic of the tpidr2_context record (UAPI `asm/sigcontext.h`).
pub const TPIDR2_MAGIC: u32 = 0x5450_4902;
/// Size of a tpidr2_context record: the 8-byte header followed by the 64-bit TPIDR2_EL0.
pub const TPIDR2_CONTEXT_SIZE: u32 = 16;
/// FPMR_MAGIC, the magic of the fpmr_context record (UAPI `asm/sigcontext.h`).
pub const FPMR_MAGIC: u32 = 0x4650_4d52;
/// Size of a fpmr_context record: the 8-byte header followed by the 64-bit FPMR image.
pub const FPMR_CONTEXT_SIZE: u32 = 16;
/// Architecturally defined FPMR bits (37:32, 31:24, 22:16, 15:14 and 8:0).
///
/// FPMR lives in the reserved scalar bytes of `CpuState`; this mask is the same one the
/// interpreter applies on MSR, so a restored frame cannot introduce RES0 bits that an MRS
/// would then report.
pub const FPMR_MASK: u64 = 0x3F_FF_7F_C1_FF;
/// Size of the fixed za_context header before the ZA square starts.
pub const ZA_CONTEXT_HEADER_SIZE: u32 = 16;
/// Size of the fixed zt_context header before the ZT0 payload starts.
pub const ZT_CONTEXT_HEADER_SIZE: u32 = 16;
/// Bytes in one ZT0 context register (ZT_SIG_REG_BYTES).
pub const ZT_SIG_REG_BYTES: u32 = 64;
/// EXTRA_MAGIC, the record that points at out-of-line context data.
pub const EXTRA_MAGIC: u32 = 0x4558_5401;
/// Size of `struct extra_context`.
pub const EXTRA_CONTEXT_SIZE: u32 = 32;
/// Largest out-of-line context this implementation accepts from a frame.
///
/// The widest SVE frame at 2048 bits is 8752 bytes, so this leaves ample room while rejecting
/// a corrupt `extra_context.size`.
const MAX_EXTRA_CONTEXT: u32 = 1 << 20;

/// Size of the sve_context record for a vector length in bytes, rounded up to 16 bytes.
///
/// The UAPI layout is the 16-byte header followed by 32 Z registers of `vl` bytes, 16 P
/// registers of `vl / 8` bytes and the FFR of `vl / 8` bytes:
/// `16 + 34 * vl + vl / 8`. The kernel and qemu store the padded size in `head.size`.
pub const fn sve_context_size(vl_bytes: u32) -> u32 {
    let raw = SVE_CONTEXT_HEADER_SIZE + 34 * vl_bytes + vl_bytes / 8;
    raw.div_ceil(16) * 16
}

/// Size of the za_context record for a streaming vector length in bytes, rounded up to 16.
///
/// The payload is the `vl` x `vl` ZA square after the 16-byte header, exactly
/// `ZA_SIG_CONTEXT_SIZE(vq)` from the UAPI with `vq = vl / 16`.
pub const fn za_context_size(vl_bytes: u32) -> u32 {
    (ZA_CONTEXT_HEADER_SIZE + vl_bytes * vl_bytes).div_ceil(16) * 16
}

/// Size of the zt_context record: header plus one 512-bit ZT0 register, rounded to 16.
pub const fn zt_context_size() -> u32 {
    (ZT_CONTEXT_HEADER_SIZE + ZT_SIG_REG_BYTES).div_ceil(16) * 16
}

/// The rt_sigframe size needed to save `cpu`, including the out-of-line scalable records.
///
/// Without SVE or SME this is the fixed 4688-byte kernel frame.  The sve, za, zt and fpmr
/// records go directly after fpsimd_context when they all fit in sigcontext.__reserved[];
/// otherwise an extra_context record points at the out-of-line space appended after the base
/// frame, exactly as the kernel's `setup_sigframe_layout` does.  FPMR is only present when the
/// persona advertises HWCAP2_FPMR, so this permissive form is used by callers without one.
pub fn frame_size_for(cpu: &CpuState, sve_enabled: bool) -> usize {
    frame_size_for_with(cpu, sve_enabled, false)
}

/// The rt_sigframe size for a persona that may also advertise FEAT_FPMR.
pub fn frame_size_for_with(cpu: &CpuState, sve_enabled: bool, fpmr_enabled: bool) -> usize {
    plan_frame(cpu, sve_enabled, fpmr_enabled).total
}

/// Where one built frame puts its scalable records.
///
/// Offsets are absolute inside the `total`-byte frame.  A record that does not fit in
/// sigcontext.__reserved[] is written after the fixed 4688-byte base frame and pointed at by
/// the single extra_context record, exactly as Linux's `setup_sigframe_layout()` does.
#[derive(Clone, Copy, Debug, Default)]
struct FramePlan {
    total: usize,
    sve: Option<(usize, u32)>,
    tpidr2: Option<(usize, u32)>,
    za: Option<(usize, u32)>,
    zt: Option<(usize, u32)>,
    fpmr: Option<(usize, u32)>,
    extra: Option<usize>,
}

fn plan_frame(cpu: &CpuState, sve_enabled: bool, fpmr_enabled: bool) -> FramePlan {
    // The kernel always writes an sve_context on an SVE or SME system; its payload is present
    // when SVE is live (sve_enabled) or streaming mode uses the SVE register file.  A
    // header-only record (size 16) is valid when neither applies but SME is present.
    let streaming = cpu.streaming();
    let sve_size = if sve_enabled || streaming {
        Some(sve_context_size(if streaming {
            cpu.svl_bytes()
        } else {
            cpu.vl_bytes()
        }))
    } else if cpu.sme_supported() {
        Some(SVE_CONTEXT_HEADER_SIZE)
    } else {
        None
    };
    // On an SME system a za_context is always present; it carries the ZA square only while
    // PSTATE.ZA is enabled.  ZT0 is live exactly when ZA is live.
    let za_size = if cpu.za_enabled() {
        Some(za_context_size(cpu.svl_bytes()))
    } else if cpu.sme_supported() {
        Some(ZA_CONTEXT_HEADER_SIZE)
    } else {
        None
    };
    let zt_size = if cpu.za_enabled() {
        Some(zt_context_size())
    } else {
        None
    };

    let mut plan = FramePlan::default();
    let mut cursor = frame::FPSIMD_END;
    let mut out_of_line = 0usize;
    let mut alloc = |size: u32| -> (usize, u32) {
        let size = size as usize;
        // The kernel's init_user_layout() reserves room for the extra_context and its 16-byte
        // terminator at the end of __reserved[] even before one is needed.
        let inline_end = frame::SC_RESERVED + 4096 - EXTRA_CONTEXT_SIZE as usize - 16;
        // Once an extra_context exists every later record belongs to the out-of-line block tied
        // to it; that block starts immediately after the extra_context and its terminator, as
        // the kernel's setup_sigframe() computes datap = extra + sizeof(extra) + TERMINATOR.
        if plan.extra.is_none() && cursor + size <= inline_end {
            let at = cursor;
            cursor += size;
            (at, size as u32)
        } else {
            if plan.extra.is_none() {
                plan.extra = Some(cursor);
                // extra_context (32 bytes) and the 16-byte null terminator after it.
                cursor += EXTRA_CONTEXT_SIZE as usize + 16;
            }
            let at = cursor + out_of_line;
            out_of_line += size;
            (at, size as u32)
        }
    };

    if let Some(size) = sve_size {
        let (at, size) = alloc(size);
        plan.sve = Some((at, size));
    }
    // On an SME system (where TPIDR2_EL0 exists) the kernel allocates the tpidr2_context
    // between the SVE and ZA records.
    if cpu.sme_supported() {
        let (at, size) = alloc(TPIDR2_CONTEXT_SIZE);
        plan.tpidr2 = Some((at, size));
    }
    if let Some(size) = za_size {
        let (at, size) = alloc(size);
        plan.za = Some((at, size));
    }
    if let Some(size) = zt_size {
        let (at, size) = alloc(size);
        plan.zt = Some((at, size));
    }
    // The kernel allocates FPMR after ZT and before POE, unconditionally on an FPMR system.
    if fpmr_enabled {
        let (at, size) = alloc(FPMR_CONTEXT_SIZE);
        plan.fpmr = Some((at, size));
    }

    plan.total = if plan.extra.is_some() {
        // The kernel's sigframe_size(): round_up(max(allocated size, sizeof(rt_sigframe)), 16).
        // The out-of-line block also ends with its own 16-byte null terminator, allocated by
        // sigframe_alloc_end() after the last record.
        (cursor + out_of_line + 16).max(FRAME_SIZE).div_ceil(16) * 16
    } else {
        FRAME_SIZE
    };
    plan
}

/// Byte offsets inside the FRAME_SIZE-byte rt_sigframe.
pub mod frame {
    use super::{FPSIMD_CONTEXT_SIZE, FRAME_SIZE};

    /// siginfo_t.
    pub const INFO: usize = 0;
    /// si_signo.
    pub const INFO_SIGNO: usize = INFO;
    /// si_errno.
    pub const INFO_ERRNO: usize = INFO + 4;
    /// si_code.
    pub const INFO_CODE: usize = INFO + 8;
    /// si_addr (fault signals) and si_pid (queued signals): start of the union.
    pub const INFO_ADDR: usize = INFO + 16;
    /// si_pid for queued signals (the low half of the union's first word).
    pub const INFO_PID: usize = INFO + 16;
    /// si_uid.
    pub const INFO_UID: usize = INFO + 20;
    /// si_status (SIGCHLD).
    pub const INFO_STATUS: usize = INFO + 24;

    /// ucontext.
    pub const UC: usize = 128;
    /// uc_flags.
    pub const UC_FLAGS: usize = UC;
    /// uc_link.
    pub const UC_LINK: usize = UC + 8;
    /// uc_stack (stack_t).
    pub const UC_STACK: usize = UC + 16;
    /// uc_stack.ss_sp.
    pub const UC_STACK_SP: usize = UC_STACK;
    /// uc_stack.ss_flags.
    pub const UC_STACK_FLAGS: usize = UC_STACK + 8;
    /// uc_stack.ss_size.
    pub const UC_STACK_SIZE: usize = UC_STACK + 16;
    /// uc_sigmask (128 bytes; only the first 8 are significant).
    pub const UC_SIGMASK: usize = UC + 40;
    /// uc_mcontext (struct sigcontext).
    pub const UC_MCONTEXT: usize = UC + 176;

    /// sigcontext.fault_address.
    pub const SC_FAULT_ADDRESS: usize = UC_MCONTEXT;
    /// sigcontext.regs[31]: x0..x30.
    pub const SC_REGS: usize = UC_MCONTEXT + 8;
    /// sigcontext.sp.
    pub const SC_SP: usize = UC_MCONTEXT + 256;
    /// sigcontext.pc.
    pub const SC_PC: usize = UC_MCONTEXT + 264;
    /// sigcontext.pstate.
    pub const SC_PSTATE: usize = UC_MCONTEXT + 272;
    /// sigcontext.__reserved.
    pub const SC_RESERVED: usize = UC_MCONTEXT + 288;
    /// fpsimd_context.head.magic.
    pub const FPSIMD_MAGIC: usize = SC_RESERVED;
    /// fpsimd_context.head.size.
    pub const FPSIMD_SIZE: usize = SC_RESERVED + 4;
    /// fpsimd_context.fpsr.
    pub const FPSIMD_FPSR: usize = SC_RESERVED + 8;
    /// fpsimd_context.fpcr.
    pub const FPSIMD_FPCR: usize = SC_RESERVED + 12;
    /// fpsimd_context.vregs[32].
    pub const FPSIMD_VREGS: usize = SC_RESERVED + 16;
    /// The null _aarch64_ctx terminator that follows the fpsimd_context record.
    pub const FPSIMD_END: usize = SC_RESERVED + FPSIMD_CONTEXT_SIZE as usize;
    /// End of the frame.
    pub const END: usize = FRAME_SIZE;
}

/// What a signal does when its disposition is SIG_DFL.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DefaultAction {
    /// The process terminates with 128 + signo.
    Terminate,
    /// The signal is discarded.
    Ignore,
    /// The process stops until `SIGCONT`.
    Stop,
}

/// The default action of a signal, matching the Linux arm64 table.
///
/// SIGCONT keeps its default-ignore action; the runner resumes a stopped process itself when
/// SIGCONT is pending, because `SIG_IGN` must not suppress that effect.
pub const fn default_action(signo: i32) -> DefaultAction {
    match signo {
        SIGCHLD | SIGURG | SIGWINCH | SIGCONT => DefaultAction::Ignore,
        SIGSTOP | SIGTSTP | SIGTTIN | SIGTTOU => DefaultAction::Stop,
        _ => DefaultAction::Terminate,
    }
}

/// Whether the kernel's default action for `signo` dumps core.
///
/// The set is the one Linux uses for AArch64: SIGQUIT, SIGILL, SIGTRAP, SIGABRT, SIGBUS,
/// SIGFPE, SIGSEGV, SIGXCPU, SIGXFSZ and SIGSYS. SIGKILL deliberately does not dump.
pub const fn is_core_signal(signo: i32) -> bool {
    matches!(
        signo,
        SIGQUIT
            | SIGILL
            | SIGTRAP
            | SIGABRT
            | SIGBUS
            | SIGFPE
            | SIGSEGV
            | SIGXCPU
            | SIGXFSZ
            | SIGSYS
    )
}

/// Whether `signo` is a job-control stop signal.
pub const fn is_stop_signal(signo: i32) -> bool {
    matches!(signo, SIGSTOP | SIGTSTP | SIGTTIN | SIGTTOU)
}

/// A stored signal disposition, in the arm64 kernel's struct sigaction layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SigAction {
    /// sa_handler or sa_sigaction (SIG_DFL = 0, SIG_IGN = 1).
    pub handler: u64,
    /// sa_flags.
    pub flags: u32,
    /// sa_restorer, used when SA_RESTORER is set.
    pub restorer: u64,
    /// Signals added to the mask while the handler runs.
    pub mask: u64,
}

impl SigAction {
    /// The default disposition: terminate (or ignore) with an empty mask.
    pub const DEFAULT: SigAction = SigAction {
        handler: SIG_DFL,
        flags: 0,
        restorer: 0,
        mask: 0,
    };
}

impl Default for SigAction {
    fn default() -> Self {
        SigAction::DEFAULT
    }
}

/// A queued signal and the siginfo_t fields it reports.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SigInfo {
    /// Signal number.
    pub signo: i32,
    /// si_errno (zero for the signals this module generates).
    pub errno: i32,
    /// si_code.
    pub code: i32,
    /// si_pid for SI_USER/SI_TKILL.
    pub pid: u32,
    /// si_uid for SI_USER/SI_TKILL.
    pub uid: u32,
    /// si_addr for fault signals.
    pub addr: u64,
    /// si_status for a SIGCHLD describing a child state change.
    pub status: i32,
    /// si_timerid for SI_TIMER.
    pub timerid: i32,
    /// si_overrun for SI_TIMER.
    pub overrun: i32,
    /// si_value (sigev_value) for SI_TIMER.
    pub value: u64,
}

impl SigInfo {
    /// A signal sent by kill(2) (SI_USER).
    pub const fn user(signo: i32, pid: u32, uid: u32) -> Self {
        SigInfo {
            signo,
            errno: 0,
            code: SI_USER,
            pid,
            uid,
            addr: 0,
            status: 0,
            timerid: 0,
            overrun: 0,
            value: 0,
        }
    }

    /// A signal sent by tgkill(2)/tkill(2) (SI_TKILL).
    pub const fn tkill(signo: i32, pid: u32, uid: u32) -> Self {
        SigInfo {
            signo,
            errno: 0,
            code: SI_TKILL,
            pid,
            uid,
            addr: 0,
            status: 0,
            timerid: 0,
            overrun: 0,
            value: 0,
        }
    }

    /// A synchronous fault: SIGSEGV, SIGBUS, SIGILL, SIGFPE or SIGTRAP.
    pub const fn fault(signo: i32, code: i32, addr: u64) -> Self {
        SigInfo {
            signo,
            errno: 0,
            code,
            pid: 0,
            uid: 0,
            addr,
            status: 0,
            timerid: 0,
            overrun: 0,
            value: 0,
        }
    }

    /// A kernel-generated signal, such as an expired ITIMER_REAL (SI_KERNEL).
    pub const fn kernel(signo: i32) -> Self {
        SigInfo {
            signo,
            errno: 0,
            code: SI_KERNEL,
            pid: 0,
            uid: 0,
            addr: 0,
            status: 0,
            timerid: 0,
            overrun: 0,
            value: 0,
        }
    }

    /// A SIGCHLD describing a child's state change.
    ///
    /// `code` is one of the CLD_* values, `pid`/`uid` identify the child and `status` is the
    /// child's exit code or fatal signal. The kernel reports these as process-directed signals,
    /// so a SIGCHLD handler that calls `waitpid` sees the same information twice.
    pub const fn child(pid: u32, uid: u32, status: i32, code: i32) -> Self {
        SigInfo {
            signo: SIGCHLD,
            errno: 0,
            code,
            pid,
            uid,
            addr: 0,
            status,
            timerid: 0,
            overrun: 0,
            value: 0,
        }
    }

    /// An expired POSIX timer (SI_TIMER).
    ///
    /// The kernel reports the timer id, the overrun count and the sigevent value in the
    /// siginfo's timer union, which is what a SA_SIGINFO handler reads.
    pub const fn timer(signo: i32, timerid: i32, overrun: i32, value: u64) -> Self {
        SigInfo {
            signo,
            errno: 0,
            code: SI_TIMER,
            pid: 0,
            uid: 0,
            addr: 0,
            status: 0,
            timerid,
            overrun,
            value,
        }
    }
}

/// The alternate signal stack installed by sigaltstack(2).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct AltStack {
    /// ss_sp: lowest address of the stack.
    pub sp: u64,
    /// ss_size: size in bytes.
    pub size: u64,
    /// Whether SS_DISABLE was requested (the default).
    pub disabled: bool,
}

impl AltStack {
    /// The disabled alternate stack every process starts with.
    pub const DISABLED: AltStack = AltStack {
        sp: 0,
        size: 0,
        disabled: true,
    };

    /// Whether the stack is usable for delivery.
    pub const fn enabled(&self) -> bool {
        !self.disabled && self.size != 0
    }
}

/// An armed ITIMER_REAL, measured against the guest monotonic clock.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RealTimer {
    /// Guest monotonic time of the next expiry, in nanoseconds.
    pub next_ns: u128,
    /// Interval between expiries in nanoseconds; zero for a one-shot timer.
    pub interval_ns: u128,
}

/// One POSIX interval timer created by timer_create(2).
///
/// The timer belongs to the process and is shared by its threads. Only SIGEV_SIGNAL and
/// SIGEV_NONE have a backend, and only elapsed-time clocks are accepted; a CPU-time timer is
/// deliberately not modelled (there is no per-thread CPU accounting).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PosixTimer {
    /// Guest timer id, as timer_create returned it.
    pub id: i32,
    /// The clock the timer was created on.
    pub clockid: i32,
    /// Signal delivered on expiry (SIGEV_SIGNAL/SIGEV_THREAD_ID).
    pub signo: i32,
    /// SIGEV_SIGNAL, SIGEV_NONE or SIGEV_THREAD_ID.
    pub notify: i32,
    /// Interval between expiries; zero for a one-shot timer.
    pub interval_ns: u128,
    /// Guest monotonic deadline of the next expiry, or None when disarmed.
    pub next_ns: Option<u128>,
    /// Expirations that could not be delivered because the previous signal was still pending.
    pub overrun: u32,
    /// The sigevent value reported through si_value.
    pub value: u64,
    /// SIGEV_THREAD_ID: the thread the signal is directed at; 0 for a process-directed one.
    pub thread: u32,
}

impl PosixTimer {
    /// Whether this timer delivers a signal at all (SIGEV_NONE does not).
    pub const fn signals(&self) -> bool {
        self.notify != SIGEV_NONE
    }
}

/// What happened to one signal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Delivery {
    /// A handler was entered; the CPU state now points at it.
    Handled,
    /// The signal was discarded (SIG_IGN or a default-ignore signal).
    Ignored,
    /// The default action ends the process with this signal.
    Terminate(i32),
    /// The signal is blocked and must stay queued.
    Blocked,
    /// The frame could not be written (for example the guest stack is not mapped).
    Faulted,
    /// The default action stops the process (`SIGSTOP`/`SIGTSTP`/`SIGTTIN`/`SIGTTOU`).
    Stop(i32),
}

/// Why rt_sigreturn rejected a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameError {
    /// The frame is not completely mapped and readable.
    Unmapped,
    /// sigcontext.__reserved does not start with an fpsimd_context record.
    MissingFpsimd,
    /// The saved pstate does not describe EL0t.
    BadPstate,
    /// An sve_context record is malformed, truncated, unsupported or inconsistent with
    /// extra_context.
    BadSve,
    /// A za_context or zt_context record is malformed, inconsistent with the SVE context or
    /// describes a streaming vector length this implementation does not support.
    BadSme,
    /// A fpmr_context is malformed or present on a persona that does not advertise FPMR.
    BadFpmr,
}

/// The per-thread part of the signal state.
///
/// A process shares one disposition table and one `ITIMER_REAL`, but the blocked mask, the
/// queued signals and the alternate signal stack belong to a thread. `clone(CLONE_THREAD)`
/// copies the caller's mask, starts the child with no queued signals and with a disabled
/// alternate stack, exactly as the kernel does.
///
/// A scheduler swaps the running thread's values in and out of [`SignalState`] with
/// [`SignalState::thread_state`] and [`SignalState::restore_thread`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadSignals {
    /// Blocked signal mask; bit signo - 1 is set when signo is blocked.
    pub mask: u64,
    /// Queued standard signals; a standard signal coalesces, so one slot per signal.
    pub pending: [Option<SigInfo>; NSIG + 1],
    /// Synchronous signals that must bypass the blocked mask (a seccomp trap).
    pub forced: [Option<SigInfo>; NSIG + 1],
    /// The alternate signal stack.
    pub altstack: AltStack,
    /// Whether the thread is currently running on the alternate signal stack.
    pub on_altstack: bool,
    /// The mask to restore after a mask-swapping wait (`rt_sigsuspend`, `ppoll`, `pselect6`,
    /// `epoll_pwait`) was interrupted; see [`SignalState::restore_mask`].
    pub restore_mask: Option<u64>,
}

impl Default for ThreadSignals {
    fn default() -> Self {
        ThreadSignals {
            mask: 0,
            pending: [None; NSIG + 1],
            forced: [None; NSIG + 1],
            altstack: AltStack::DISABLED,
            on_altstack: false,
            restore_mask: None,
        }
    }
}

impl ThreadSignals {
    /// Whether signo is blocked.
    pub fn blocked(&self, signo: i32) -> bool {
        self.mask & sigmask(signo) != 0
    }

    /// Queue a synchronous signal that bypasses the blocked mask.
    ///
    /// Seccomp's `SECCOMP_RET_TRAP` is delivered like a fault: it is forced even when the guest
    /// blocked `SIGSYS`, and a `SIG_IGN` disposition cannot suppress it.
    pub fn queue_forced(&mut self, info: SigInfo) {
        if info.signo >= 1 && info.signo <= NSIG as i32 {
            self.forced[info.signo as usize] = Some(info);
        }
    }

    /// Take the lowest-numbered forced signal, if any.
    pub fn take_forced(&mut self) -> Option<SigInfo> {
        (1..=NSIG).find_map(|signo| self.forced[signo].take())
    }

    /// Queue info, keeping a signal of the same number already queued.
    pub fn queue(&mut self, info: SigInfo) {
        if info.signo >= 1 && info.signo <= NSIG as i32 {
            let slot = &mut self.pending[info.signo as usize];
            if slot.is_none() {
                *slot = Some(info);
            }
        }
    }

    /// The queued instance of `signo`, if any.
    pub fn pending(&self, signo: i32) -> Option<SigInfo> {
        if signo >= 1 && signo <= NSIG as i32 {
            self.pending[signo as usize]
        } else {
            None
        }
    }

    /// Remove and return the queued instance of `signo`.
    pub fn take(&mut self, signo: i32) -> Option<SigInfo> {
        if signo >= 1 && signo <= NSIG as i32 {
            self.pending[signo as usize].take()
        } else {
            None
        }
    }

    /// The set of queued signals.
    pub fn pending_mask(&self) -> u64 {
        let mut mask = 0;
        for signo in 1..=NSIG {
            if self.pending[signo].is_some() {
                mask |= 1 << (signo - 1);
            }
        }
        mask
    }

    /// Whether some queued signal is deliverable right now.
    ///
    /// SIGKILL and SIGSTOP can never be blocked, so they count even if the mask names them.
    pub fn has_unblocked_pending(&self) -> bool {
        self.pending_mask() & !(self.mask & !UNBLOCKABLE) != 0
    }
}

/// All per-process signal state.
#[derive(Clone, Debug)]
pub struct SignalState {
    /// Blocked signal mask; bit signo - 1 is set when signo is blocked.
    pub mask: u64,
    /// Dispositions indexed by signal number; index 0 is unused.
    actions: [SigAction; NSIG + 1],
    /// Queued standard signals; a standard signal coalesces, so one slot per signal.
    pending: [Option<SigInfo>; NSIG + 1],
    /// Synchronous signals that must bypass the blocked mask (a seccomp trap).
    forced: [Option<SigInfo>; NSIG + 1],
    /// The alternate signal stack.
    pub altstack: AltStack,
    /// Whether the guest is currently running on the alternate signal stack.
    on_altstack: bool,
    /// The blocked mask a mask-swapping wait replaced, Linux's `saved_sigmask`.
    ///
    /// `rt_sigsuspend` (and `ppoll`/`pselect6`/`epoll_pwait` with a mask) that end with
    /// `EINTR` keep their temporary mask until the signal is delivered: the handler frame saves
    /// this mask, so `rt_sigreturn` returns to it, and the next checkpoint restores it when no
    /// handler ran. A signal that only the temporary mask unblocks is therefore delivered.
    pub restore_mask: Option<u64>,
    /// The armed ITIMER_REAL, if any.
    pub timer: Option<RealTimer>,
    /// `ITIMER_VIRTUAL` and `ITIMER_PROF`, measured against the process's CPU time. Only
    /// armed where the guest process's CPU time is the host process's (the parallel-threads
    /// runtime); like the real-time timer they are not inherited by a fork child.
    pub cpu_timers: [Option<RealTimer>; 2],
    /// Address of the lazily allocated rt_sigreturn trampoline page.
    restorer_page: Option<u64>,
}

impl Default for SignalState {
    fn default() -> Self {
        SignalState {
            mask: 0,
            actions: [SigAction::DEFAULT; NSIG + 1],
            pending: [None; NSIG + 1],
            forced: [None; NSIG + 1],
            altstack: AltStack::DISABLED,
            on_altstack: false,
            restore_mask: None,
            timer: None,
            cpu_timers: [None; 2],
            restorer_page: None,
        }
    }
}

/// The mask bit for signo, or zero when the number is invalid.
pub const fn sigmask(signo: i32) -> u64 {
    if signo >= 1 && signo <= NSIG as i32 {
        1u64 << (signo - 1)
    } else {
        0
    }
}

/// The mask bits of SIGKILL and SIGSTOP, which can never be blocked.
pub const UNBLOCKABLE: u64 = sigmask(SIGKILL) | sigmask(SIGSTOP);

impl SignalState {
    /// Fresh state: empty mask, every disposition default, no alternate stack.
    pub fn new() -> Self {
        SignalState::default()
    }

    /// Queue a synchronous signal that bypasses the blocked mask.
    ///
    /// Seccomp's `SECCOMP_RET_TRAP` is delivered like a fault: it is forced even when the guest
    /// blocked `SIGSYS`, and a `SIG_IGN` disposition cannot suppress it.
    pub fn queue_forced(&mut self, info: SigInfo) {
        if info.signo >= 1 && info.signo <= NSIG as i32 {
            self.forced[info.signo as usize] = Some(info);
        }
    }

    /// Take the lowest-numbered forced signal, if any.
    pub fn take_forced(&mut self) -> Option<SigInfo> {
        (1..=NSIG).find_map(|signo| self.forced[signo].take())
    }

    /// The values a context switch must save.
    pub fn thread_state(&self) -> ThreadSignals {
        ThreadSignals {
            mask: self.mask,
            pending: self.pending,
            forced: self.forced,
            altstack: self.altstack,
            on_altstack: self.on_altstack,
            restore_mask: self.restore_mask,
        }
    }

    /// Install another thread's values, keeping the shared dispositions and timer.
    pub fn restore_thread(&mut self, thread: &ThreadSignals) {
        self.mask = thread.mask & !UNBLOCKABLE;
        self.pending = thread.pending;
        self.forced = thread.forced;
        self.altstack = thread.altstack;
        self.on_altstack = thread.on_altstack;
        self.restore_mask = thread.restore_mask;
    }

    /// The signal state of a freshly forked child.
    ///
    /// A fork inherits the dispositions and the blocked mask, but starts with no pending
    /// signals, a disabled alternate stack and a disarmed `ITIMER_REAL`: timers are not
    /// inherited. The cached rt_sigreturn trampoline is kept because the parent's pages were
    /// copied at the same address.
    pub fn fork_child(&self) -> SignalState {
        SignalState {
            mask: self.mask,
            actions: self.actions,
            pending: [None; NSIG + 1],
            forced: [None; NSIG + 1],
            altstack: AltStack::DISABLED,
            on_altstack: false,
            restore_mask: None,
            timer: None,
            cpu_timers: [None; 2],
            restorer_page: self.restorer_page,
        }
    }

    /// Reset the dispositions an `execve` has to reset.
    ///
    /// Linux resets every *caught* signal to its default action and keeps SIG_IGN, keeps the
    /// blocked mask, discards queued signals, disables the alternate stack and forgets the
    /// rt_sigreturn trampoline page, which belonged to the replaced address space. The
    /// `ITIMER_REAL` is preserved.
    pub fn reset_for_exec(&mut self) {
        for signo in 1..=NSIG {
            let action = self.actions[signo];
            if action.handler != SIG_DFL && action.handler != SIG_IGN {
                self.actions[signo] = SigAction::DEFAULT;
            }
        }
        self.pending = [None; NSIG + 1];
        self.forced = [None; NSIG + 1];
        self.altstack = AltStack::DISABLED;
        self.on_altstack = false;
        self.restorer_page = None;
    }

    /// The disposition of signo.
    pub fn action(&self, signo: i32) -> SigAction {
        if signo >= 1 && signo <= NSIG as i32 {
            self.actions[signo as usize]
        } else {
            SigAction::DEFAULT
        }
    }

    /// Replace the disposition of signo, clearing bits that can never be masked.
    pub fn set_action(&mut self, signo: i32, action: SigAction) {
        if signo >= 1 && signo <= NSIG as i32 {
            let mut action = action;
            action.mask &= !UNBLOCKABLE;
            self.actions[signo as usize] = action;
        }
    }

    /// Whether signo is blocked.
    pub fn blocked(&self, signo: i32) -> bool {
        self.mask & sigmask(signo) != 0
    }

    /// Replace the blocked mask, silently dropping SIGKILL/SIGSTOP like the kernel does.
    pub fn set_mask(&mut self, mask: u64) {
        self.mask = mask & !UNBLOCKABLE;
    }

    /// Whether nothing at all is queued, forced or ordinary, blocked or not.
    pub fn is_idle(&self) -> bool {
        self.pending.iter().all(Option::is_none) && self.forced.iter().all(Option::is_none)
    }

    /// The set of queued signals.
    pub fn pending_mask(&self) -> u64 {
        let mut mask = 0;
        for signo in 1..=NSIG {
            if self.pending[signo].is_some() {
                mask |= 1 << (signo - 1);
            }
        }
        mask
    }

    /// Whether some queued signal could be delivered right now.
    ///
    /// SIGKILL and SIGSTOP can never be blocked, so they count even if the mask names them.
    pub fn has_unblocked_pending(&self) -> bool {
        self.pending_mask() & !(self.mask & !UNBLOCKABLE) != 0
    }

    /// Whether a signal is queued.
    pub fn is_pending(&self, signo: i32) -> bool {
        signo >= 1 && signo <= NSIG as i32 && self.pending[signo as usize].is_some()
    }

    /// The queued instance of `signo`, if any.
    pub fn pending(&self, signo: i32) -> Option<SigInfo> {
        if signo >= 1 && signo <= NSIG as i32 {
            self.pending[signo as usize]
        } else {
            None
        }
    }

    /// Queue info, keeping a signal of the same number already queued.
    ///
    /// Standard signals coalesce: the first queued instance is the one delivered.
    pub fn queue(&mut self, info: SigInfo) {
        if info.signo >= 1 && info.signo <= NSIG as i32 {
            let slot = &mut self.pending[info.signo as usize];
            if slot.is_none() {
                *slot = Some(info);
            }
        }
    }

    /// Take the lowest-numbered queued signal that is not blocked.
    pub fn take_deliverable(&mut self) -> Option<SigInfo> {
        for signo in 1..=NSIG {
            if self.pending[signo].is_some() && !self.blocked(signo as i32) {
                return self.pending[signo].take();
            }
        }
        None
    }

    /// Take the lowest-numbered deliverable signal whose number is not in skip.
    ///
    /// A tracer's signal-delivery-stop covers ordinary signals; the job-control signals keep
    /// their group-stop handling, so the runner passes their numbers here.
    pub fn take_deliverable_except(&mut self, skip: &[i32]) -> Option<SigInfo> {
        for signo in 1..=NSIG {
            let signo = signo as i32;
            if self.pending[signo as usize].is_some()
                && !self.blocked(signo)
                && !skip.contains(&signo)
            {
                return self.pending[signo as usize].take();
            }
        }
        None
    }

    /// Remove and return a specific queued signal, for signalfd reads.
    pub fn take(&mut self, signo: i32) -> Option<SigInfo> {
        if signo >= 1 && signo <= NSIG as i32 {
            self.pending[signo as usize].take()
        } else {
            None
        }
    }

    /// The masks of signals whose disposition is SIG_IGN and of signals with a handler.
    ///
    /// /proc/self/status reports these as SigIgn and SigCgt.
    pub fn disposition_masks(&self) -> (u64, u64) {
        let mut ignored = 0u64;
        let mut caught = 0u64;
        for signo in 1..=NSIG {
            let action = self.actions[signo];
            let bit = sigmask(signo as i32);
            if action.handler == SIG_IGN {
                ignored |= bit;
            } else if action.handler != SIG_DFL {
                caught |= bit;
            }
        }
        (ignored, caught)
    }

    /// Put a signal that turned out to be blocked back in the queue.
    pub fn requeue(&mut self, info: SigInfo) {
        self.queue(info);
    }

    /// Whether sp points into the alternate signal stack, as the kernel's on_sig_stack.
    pub fn on_altstack_at(&self, sp: u64) -> bool {
        self.altstack.enabled() && sp.wrapping_sub(self.altstack.sp) < self.altstack.size
    }

    /// Refresh the "running on the alternate stack" state from the guest stack pointer.
    ///
    /// The kernel derives `SS_ONSTACK` from the current sp every time it is asked, which is
    /// what makes the flag correct after a `siglongjmp` leaves a handler without executing
    /// `rt_sigreturn`. The runner calls this at each safe point with the live sp.
    pub fn observe_sp(&mut self, sp: u64) {
        self.on_altstack = self.on_altstack_at(sp);
    }

    /// The SS_* flags sigaltstack(2) reports for the current state.
    pub fn altstack_flags(&self) -> i32 {
        if !self.altstack.enabled() {
            SS_DISABLE
        } else if self.on_altstack {
            SS_ONSTACK
        } else {
            0
        }
    }

    /// Whether a handler is currently running on the alternate stack.
    pub fn is_on_altstack(&self) -> bool {
        self.on_altstack
    }

    /// Arm, re-arm or disarm ITIMER_REAL relative to now_ns.
    pub fn arm_timer(&mut self, now_ns: u128, value_ns: u128, interval_ns: u128) {
        if value_ns == 0 {
            self.timer = None;
        } else {
            self.timer = Some(RealTimer {
                next_ns: now_ns.saturating_add(value_ns),
                interval_ns,
            });
        }
    }

    /// Remaining time before the next expiry and the interval, or None when disarmed.
    pub fn timer_remaining(&self, now_ns: u128) -> Option<(u128, u128)> {
        self.timer
            .map(|timer| (timer.next_ns.saturating_sub(now_ns), timer.interval_ns))
    }

    /// Fire the real-time timer when it has expired, returning its SIGALRM.
    ///
    /// A zero interval disarms the timer. The caller queues the signal (through the thread
    /// that can receive it) so a sleeping thread is interrupted by it.
    pub fn fire_timer(&mut self, now_ns: u128) -> Option<SigInfo> {
        let mut timer = self.timer?;
        if now_ns < timer.next_ns {
            return None;
        }
        if timer.interval_ns == 0 {
            self.timer = None;
        } else {
            let missed = (now_ns - timer.next_ns) / timer.interval_ns + 1;
            timer.next_ns = timer
                .next_ns
                .saturating_add(timer.interval_ns.saturating_mul(missed));
            self.timer = Some(timer);
        }
        Some(SigInfo::kernel(SIGALRM))
    }

    /// Arm (or with a zero value disarm) `ITIMER_VIRTUAL` (`which` 0) or `ITIMER_PROF`
    /// (`which` 1) against the process CPU time `cpu_now_ns`.
    pub fn arm_cpu_timer(
        &mut self,
        which: usize,
        cpu_now_ns: u128,
        value_ns: u128,
        interval_ns: u128,
    ) {
        self.cpu_timers[which] = (value_ns != 0).then(|| RealTimer {
            next_ns: cpu_now_ns.saturating_add(value_ns),
            interval_ns,
        });
    }

    /// The earliest CPU-time expiry of an armed `ITIMER_VIRTUAL`/`ITIMER_PROF`.
    pub fn next_cpu_timer(&self) -> Option<u128> {
        self.cpu_timers
            .iter()
            .flatten()
            .map(|timer| timer.next_ns)
            .min()
    }

    /// Fire the CPU-time timers that expired at process CPU time `cpu_now_ns`, returning
    /// their signals (SIGVTALRM, SIGPROF) for the caller to queue.
    pub fn fire_cpu_timers(&mut self, cpu_now_ns: u128) -> Vec<SigInfo> {
        let mut fired = Vec::new();
        for (which, slot) in self.cpu_timers.iter_mut().enumerate() {
            let Some(mut timer) = *slot else {
                continue;
            };
            if cpu_now_ns < timer.next_ns {
                continue;
            }
            if timer.interval_ns == 0 {
                *slot = None;
            } else {
                let missed = (cpu_now_ns - timer.next_ns) / timer.interval_ns + 1;
                timer.next_ns = timer
                    .next_ns
                    .saturating_add(timer.interval_ns.saturating_mul(missed));
                *slot = Some(timer);
            }
            fired.push(SigInfo::kernel(if which == 0 {
                SIGVTALRM
            } else {
                SIGPROF
            }));
        }
        fired
    }

    /// Fire the real-time timer and keep the signal in the queued set.
    ///
    /// This is the single-threaded form; the scheduler uses fire_timer so the signal can be
    /// routed to a thread that does not block it.
    pub fn expire_timer(&mut self, now_ns: u128) -> bool {
        match self.fire_timer(now_ns) {
            Some(info) => {
                self.queue(info);
                true
            }
            None => false,
        }
    }
}

// ---------------------------------------------------------------- frame construction

fn put_u16(buf: &mut [u8], offset: usize, value: u16) {
    buf[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(buf: &mut [u8], offset: usize, value: u32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(buf: &mut [u8], offset: usize, value: u64) {
    buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn get_u16(buf: &[u8], offset: usize) -> u16 {
    let mut bytes = [0u8; 2];
    bytes.copy_from_slice(&buf[offset..offset + 2]);
    u16::from_le_bytes(bytes)
}

fn get_u32(buf: &[u8], offset: usize) -> u32 {
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&buf[offset..offset + 4]);
    u32::from_le_bytes(bytes)
}

fn get_u64(buf: &[u8], offset: usize) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&buf[offset..offset + 8]);
    u64::from_le_bytes(bytes)
}

/// The pstate an interrupted EL0 context saves: NZCV in the top nibble, EL0t mode.
pub const fn pstate_from_nzcv(nzcv: u32) -> u64 {
    (nzcv & 0xf000_0000) as u64
}

/// The NZCV bits of a restored pstate.
pub const fn nzcv_from_pstate(pstate: u64) -> u32 {
    (pstate & 0xf000_0000) as u32
}

/// Whether a pstate value from a frame is one the kernel would accept for EL0.
///
/// The mode field must be EL0t (0); the kernel's valid_user_regs rejects any other mode.
pub const fn valid_pstate(pstate: u64) -> bool {
    pstate & 0x1f == 0
}

/// The little-endian byte image of a predicate register (bit b is byte-lane bit b).
fn preg_bytes(p: PReg) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (index, word) in p.words.iter().enumerate() {
        out[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Build a predicate register from its little-endian byte image; missing bytes read as zero.
fn preg_from_bytes(bytes: &[u8]) -> PReg {
    let mut image = [0u8; 32];
    let take = bytes.len().min(image.len());
    image[..take].copy_from_slice(&bytes[..take]);
    let mut words = [0u64; 4];
    for (index, word) in words.iter_mut().enumerate() {
        let mut chunk = [0u8; 8];
        chunk.copy_from_slice(&image[index * 8..index * 8 + 8]);
        *word = u64::from_le_bytes(chunk);
    }
    PReg::from_words(words)
}

/// Write one sve_context record at `at`.
///
/// `vl` is the vector length in bytes, `size` the padded record size from the plan and
/// `flags` carries SVE_SIG_FLAG_SM while streaming.  A header-only record (size 16) has no
/// payload and is used on an SME system when neither SVE nor streaming mode is live.
fn write_sve_record(buf: &mut [u8], at: usize, cpu: &CpuState, vl: u32, size: usize, flags: u16) {
    put_u32(buf, at, SVE_MAGIC);
    put_u32(buf, at + 4, size as u32);
    put_u16(buf, at + 8, vl as u16);
    put_u16(buf, at + 10, flags);
    if size <= SVE_CONTEXT_HEADER_SIZE as usize {
        return;
    }
    let vl = vl as usize;
    for index in 0..32 {
        let bytes = cpu.z[index].to_bytes();
        let z = at + SVE_CONTEXT_HEADER_SIZE as usize + index * vl;
        buf[z..z + vl].copy_from_slice(&bytes[..vl]);
    }
    let pred_bytes = vl / 8;
    let pregs = at + SVE_CONTEXT_HEADER_SIZE as usize + 32 * vl;
    for index in 0..16 {
        let bytes = preg_bytes(cpu.p[index]);
        let p = pregs + index * pred_bytes;
        buf[p..p + pred_bytes].copy_from_slice(&bytes[..pred_bytes]);
    }
    let ffr = pregs + 16 * pred_bytes;
    let bytes = preg_bytes(cpu.ffr);
    buf[ffr..ffr + pred_bytes].copy_from_slice(&bytes[..pred_bytes]);
}

/// Write one za_context record at `at`.
///
/// The payload is the SVL-byte square in row-major order with an SVL-byte row stride; a
/// header-only record (size 16) records that PSTATE.ZA was disabled.
fn write_za_record(buf: &mut [u8], at: usize, cpu: &CpuState, size: usize) {
    let vl = cpu.svl_bytes();
    put_u32(buf, at, ZA_MAGIC);
    put_u32(buf, at + 4, size as u32);
    put_u16(buf, at + 8, vl as u16);
    if size <= ZA_CONTEXT_HEADER_SIZE as usize {
        return;
    }
    let stride = vl as usize;
    for row in 0..stride {
        let src = cpu.za.row(row as u32);
        let dst = at + ZA_CONTEXT_HEADER_SIZE as usize + row * stride;
        buf[dst..dst + stride].copy_from_slice(&src[..stride]);
    }
}

/// Write one zt_context record at `at` (one ZT0 register, nregs = 1).
fn write_zt_record(buf: &mut [u8], at: usize, cpu: &CpuState, size: usize) {
    put_u32(buf, at, ZT_MAGIC);
    put_u32(buf, at + 4, size as u32);
    put_u16(buf, at + 8, 1);
    let start = at + ZT_CONTEXT_HEADER_SIZE as usize;
    buf[start..start + ZT_SIG_REG_BYTES as usize].copy_from_slice(&cpu.zt0.bytes);
}

/// Read the FPMR image from the reserved scalar bytes of `CpuState`.
///
/// `rox-state` has no FPMR field; the interpreter keeps the register in `_reserved` (see
/// `rox-interp`'s `fpmr` module), so the signal layer shares that layout rather than
/// duplicating architectural state.
fn fpmr_of(cpu: &CpuState) -> u64 {
    let mut bytes = [0u8; 8];
    bytes[..5].copy_from_slice(&cpu._reserved);
    u64::from_le_bytes(bytes)
}

/// Write an FPMR image into the reserved scalar bytes, masking RES0 bits exactly as MSR does.
fn set_fpmr(cpu: &mut CpuState, value: u64) {
    let bytes = (value & FPMR_MASK).to_le_bytes();
    cpu._reserved.copy_from_slice(&bytes[..5]);
}

/// Write one fpmr_context record at `at`: head.magic, head.size, then the 64-bit FPMR.
fn write_fpmr_record(buf: &mut [u8], at: usize, cpu: &CpuState) {
    put_u32(buf, at, FPMR_MAGIC);
    put_u32(buf, at + 4, FPMR_CONTEXT_SIZE);
    put_u64(buf, at + 8, fpmr_of(cpu));
}

/// Build the rt_sigframe for info around the current cpu state.
///
/// saved_mask is the mask the handler returns to, and altstack describes the stack recorded in
/// uc_stack. The frame is 4688 bytes without SVE and grows by one sve_context record (and, for
/// a large VL, by the out-of-line space an extra_context points at).
/// The size of an arm64 `siginfo_t`.
pub const SIGINFO_SIZE: usize = 128;

/// Encode `info` as the arm64 `siginfo_t` a handler (or `rt_sigtimedwait`) receives.
pub fn siginfo_bytes(info: &SigInfo) -> [u8; SIGINFO_SIZE] {
    let mut storage = [0u8; SIGINFO_SIZE];
    let buf = &mut storage[..];
    put_u32(buf, frame::INFO_SIGNO, info.signo as u32);
    put_u32(buf, frame::INFO_ERRNO, info.errno as u32);
    put_u32(buf, frame::INFO_CODE, info.code as u32);
    // si_pid/si_uid and si_addr share the union: a queued signal reports its sender, a fault
    // reports the faulting address.
    if info.signo == SIGCHLD {
        put_u32(buf, frame::INFO_PID, info.pid);
        put_u32(buf, frame::INFO_UID, info.uid);
        put_u32(buf, frame::INFO_STATUS, info.status as u32);
    } else if info.code == SI_USER || info.code == SI_TKILL {
        put_u32(buf, frame::INFO_PID, info.pid);
        put_u32(buf, frame::INFO_UID, info.uid);
    } else if info.code == SI_TIMER {
        // siginfo_t._timer: si_timerid at 16, si_overrun at 20, si_value at 24.
        put_u32(buf, frame::INFO_PID, info.timerid as u32);
        put_u32(buf, frame::INFO_PID + 4, info.overrun as u32);
        put_u64(buf, frame::INFO_PID + 8, info.value);
    } else {
        put_u64(buf, frame::INFO_ADDR, info.addr);
    }
    storage
}

#[allow(clippy::too_many_arguments)]
fn build_frame(
    cpu: &CpuState,
    info: &SigInfo,
    saved_mask: u64,
    altstack: &AltStack,
    interrupted_on_altstack: bool,
    sve_enabled: bool,
    fpmr_enabled: bool,
    frame_addr: u64,
) -> Vec<u8> {
    let plan = plan_frame(cpu, sve_enabled, fpmr_enabled);
    let mut buf = vec![0u8; plan.total];

    // siginfo_t.
    buf[frame::INFO..frame::INFO + SIGINFO_SIZE].copy_from_slice(&siginfo_bytes(info));

    // ucontext.
    put_u64(&mut buf, frame::UC_FLAGS, 0);
    put_u64(&mut buf, frame::UC_LINK, 0);
    if altstack.enabled() {
        put_u64(&mut buf, frame::UC_STACK_SP, altstack.sp);
        // The kernel records whether the *interrupted* context was already on the alternate
        // stack (SS_ONSTACK), not whether this handler will run there.
        let flags = if interrupted_on_altstack {
            SS_ONSTACK as u32
        } else {
            0
        };
        put_u32(&mut buf, frame::UC_STACK_FLAGS, flags);
        put_u64(&mut buf, frame::UC_STACK_SIZE, altstack.size);
    } else {
        put_u32(&mut buf, frame::UC_STACK_FLAGS, SS_DISABLE as u32);
    }
    put_u64(&mut buf, frame::UC_SIGMASK, saved_mask);

    // sigcontext.
    put_u64(&mut buf, frame::SC_FAULT_ADDRESS, info.addr);
    for (index, value) in cpu.x.iter().enumerate() {
        put_u64(&mut buf, frame::SC_REGS + index * 8, *value);
    }
    put_u64(&mut buf, frame::SC_SP, cpu.sp);
    put_u64(&mut buf, frame::SC_PC, cpu.pc);
    put_u64(&mut buf, frame::SC_PSTATE, pstate_from_nzcv(cpu.nzcv));

    // The fpsimd_context record the kernel requires, then its null terminator (already zero).
    put_u32(&mut buf, frame::FPSIMD_MAGIC, FPSIMD_MAGIC);
    put_u32(&mut buf, frame::FPSIMD_SIZE, FPSIMD_CONTEXT_SIZE);
    put_u32(&mut buf, frame::FPSIMD_FPSR, cpu.fpsr);
    put_u32(&mut buf, frame::FPSIMD_FPCR, cpu.fpcr);
    for (index, value) in cpu.v.iter().enumerate() {
        let at = frame::FPSIMD_VREGS + index * 16;
        buf[at..at + 16].copy_from_slice(&value.to_le_bytes());
    }

    if let Some(extra) = plan.extra {
        // datap is contiguous with the terminator that follows extra_context, exactly as the
        // kernel's setup_sigframe() computes it; the copied context in a handler therefore
        // sees the records immediately after the terminator.
        let data = extra + EXTRA_CONTEXT_SIZE as usize + 16;
        put_u32(&mut buf, extra, EXTRA_MAGIC);
        put_u32(&mut buf, extra + 4, EXTRA_CONTEXT_SIZE);
        put_u64(&mut buf, extra + 8, frame_addr.wrapping_add(data as u64));
        put_u32(&mut buf, extra + 16, (plan.total - data) as u32);
    }
    if let Some((at, size)) = plan.sve {
        let (vl, flags) = if cpu.streaming() {
            (cpu.svl_bytes(), SVE_SIG_FLAG_SM)
        } else {
            (cpu.vl_bytes(), 0)
        };
        write_sve_record(&mut buf, at, cpu, vl, size as usize, flags);
    }
    if let Some((at, _)) = plan.tpidr2 {
        put_u32(&mut buf, at, TPIDR2_MAGIC);
        put_u32(&mut buf, at + 4, TPIDR2_CONTEXT_SIZE);
        put_u64(&mut buf, at + 8, cpu.tpidr2_el0);
    }
    if let Some((at, size)) = plan.za {
        write_za_record(&mut buf, at, cpu, size as usize);
    }
    if let Some((at, size)) = plan.zt {
        write_zt_record(&mut buf, at, cpu, size as usize);
    }
    if let Some((at, _)) = plan.fpmr {
        write_fpmr_record(&mut buf, at, cpu);
    }

    buf
}

/// Allocate (once) and return the page holding the fallback rt_sigreturn trampoline.
///
/// Guests that do not set SA_RESTORER still need executable code that performs rt_sigreturn
/// when the handler returns; the kernel supplies that from its vectors page. The trampoline is
/// two instructions (mov x8, #139; svc #0) in a read-write-execute anonymous page.
fn restorer_trampoline(
    state: &mut SignalState,
    mem: &mut impl AddressSpace,
) -> Result<u64, MemError> {
    if let Some(page) = state.restorer_page {
        return Ok(page);
    }
    // Keep the page next to the initial stack, where the kernel puts its vDSO: plain top-down
    // placement would drop it into the highest hole of the mmap area, which is often a page
    // the guest just unmapped and still expects to fault on.
    let page = mem.map_anon_hint_kind(
        Some(mem.stack_top()),
        PAGE_SIZE,
        Perms::RWX,
        VmaKind::Anonymous,
    )?;
    // movz x8, #139 (__NR_rt_sigreturn); svc #0
    mem.write(page, &0xd280_1168u32.to_le_bytes())?;
    mem.write(page + 4, &0xd400_0001u32.to_le_bytes())?;
    state.restorer_page = Some(page);
    Ok(page)
}

/// Signals that reached a disposition (handler, default action or ignore) in this process, for
/// `rox --stats`.
pub static DELIVERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Deliver info to the guest without an SVE context record.
///
/// forced marks a synchronous fault: such a signal is delivered even when the guest blocked it.
/// Synchronous faults are the only forced signals in linux-user mode. A process whose persona
/// advertises SVE uses [`deliver_with_sve`] instead.
pub fn deliver(
    state: &mut SignalState,
    cpu: &mut CpuState,
    mem: &mut impl AddressSpace,
    info: SigInfo,
    forced: bool,
) -> Delivery {
    deliver_with_sve(state, cpu, mem, info, false, forced)
}

/// Deliver info to the guest, adding a sized sve_context when `sve_enabled` is true.
///
/// This is the persona-independent form; a process whose `AT_HWCAP2` advertises FEAT_FPMR uses
/// [`deliver_with_features`] so the fpmr_context record is written too.
pub fn deliver_with_sve(
    state: &mut SignalState,
    cpu: &mut CpuState,
    mem: &mut impl AddressSpace,
    info: SigInfo,
    sve_enabled: bool,
    forced: bool,
) -> Delivery {
    deliver_with_features(state, cpu, mem, info, sve_enabled, false, forced)
}

/// Deliver info to the guest with the scalable records its persona advertises.
///
/// `sve_enabled` selects the sve_context; `fpmr_enabled` adds the fpmr_context in the kernel's
/// allocation order after ZT. Both records are planned before the frame address is chosen, so a
/// larger frame never overlaps the interrupted stack.
pub fn deliver_with_features(
    state: &mut SignalState,
    cpu: &mut CpuState,
    mem: &mut impl AddressSpace,
    info: SigInfo,
    sve_enabled: bool,
    fpmr_enabled: bool,
    forced: bool,
) -> Delivery {
    let signo = info.signo;
    if signo < 1 || signo > NSIG as i32 {
        return Delivery::Ignored;
    }
    // A blocked asynchronous signal has no effect until it is unblocked, whatever its
    // disposition; a synchronous fault is forced through the mask.
    if !forced && state.blocked(signo) {
        return Delivery::Blocked;
    }
    DELIVERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if crate::strace::enabled() {
        crate::strace::signal(signo, info.code);
    }
    let action = state.action(signo);
    if action.handler == SIG_DFL {
        return match default_action(signo) {
            DefaultAction::Ignore => Delivery::Ignored,
            DefaultAction::Stop => Delivery::Stop(signo),
            DefaultAction::Terminate => Delivery::Terminate(signo),
        };
    }
    if action.handler == SIG_IGN {
        // The kernel ignores an ignored synchronous fault and the instruction re-faults; in
        // linux-user mode that is an endless loop, so report the default termination instead.
        return if forced {
            Delivery::Terminate(signo)
        } else {
            Delivery::Ignored
        };
    }

    let restorer = if action.flags & SA_RESTORER != 0 {
        action.restorer
    } else {
        match restorer_trampoline(state, mem) {
            Ok(page) => page,
            Err(_) => return Delivery::Faulted,
        }
    };

    // Choose the stack: the kernel switches to the alternate stack when SA_ONSTACK is set and
    // the guest is not already running on it, then aligns the frame down to 16 bytes.
    let mut stack_top = cpu.sp;
    let mut used_altstack = state.on_altstack;
    if action.flags & SA_ONSTACK != 0
        && !state.on_altstack_at(stack_top)
        && state.altstack.enabled()
    {
        stack_top = state.altstack.sp.wrapping_add(state.altstack.size);
        used_altstack = true;
    }
    let frame_size = frame_size_for_with(cpu, sve_enabled, fpmr_enabled);
    let frame_addr = stack_top.wrapping_sub(frame_size as u64) & !15u64;

    // A handler entered from an interrupted mask-swapping wait returns to the mask the wait
    // replaced, not to the temporary one it ran under.
    let saved_mask = state.restore_mask.take().unwrap_or(state.mask);
    let mut new_mask = state.mask | action.mask;
    if action.flags & SA_NODEFER == 0 {
        new_mask |= sigmask(signo);
    }
    new_mask &= !UNBLOCKABLE;

    let interrupted_on_altstack = state.on_altstack_at(cpu.sp);
    let frame = build_frame(
        cpu,
        &info,
        saved_mask,
        &state.altstack,
        interrupted_on_altstack,
        sve_enabled,
        fpmr_enabled,
        frame_addr,
    );
    if mem.write(frame_addr, &frame).is_err() {
        return Delivery::Faulted;
    }

    // A handler always starts with a clear exclusive monitor: a handler that performs atomics
    // must not see the interrupted reservation.
    cpu.exclusive_valid = false;
    cpu.x[0] = signo as u64;
    cpu.x[1] = frame_addr + frame::INFO as u64;
    cpu.x[2] = frame_addr + frame::UC as u64;
    cpu.x[30] = restorer;
    cpu.sp = frame_addr;
    cpu.pc = action.handler;

    state.set_mask(new_mask);
    state.on_altstack = used_altstack && state.on_altstack_at(frame_addr);
    if action.flags & SA_RESETHAND != 0 {
        state.set_action(signo, SigAction::DEFAULT);
    }
    Delivery::Handled
}

/// The scalable context records found in an rt_sigframe.
#[derive(Default)]
struct FrameContexts {
    sve: Option<Vec<u8>>,
    za: Option<Vec<u8>>,
    zt: Option<Vec<u8>>,
    fpmr: Option<Vec<u8>>,
    tpidr2: Option<Vec<u8>>,
}

/// Walk one context block and keep the first record of each scalable kind.
///
/// Records are walked by `head.size`; a null header terminates the block. Unknown records are
/// skipped so a frame with a newer context does not break the legacy paths. `strict` is used
/// for the out-of-line block, where a malformed record is a frame error rather than a stop.
fn collect_contexts(buf: &[u8], strict: bool, out: &mut FrameContexts) -> Result<(), FrameError> {
    let mut offset = 0usize;
    while offset + 8 <= buf.len() {
        let magic = get_u32(buf, offset);
        let size = get_u32(buf, offset + 4) as usize;
        if magic == 0 {
            if size != 0 && strict {
                return Err(FrameError::BadSve);
            }
            break;
        }
        if size < 8 || offset + size > buf.len() {
            if strict {
                return Err(FrameError::BadSve);
            }
            break;
        }
        let record = buf[offset..offset + size].to_vec();
        match magic {
            SVE_MAGIC => {
                if out.sve.is_none() {
                    out.sve = Some(record);
                }
            }
            ZA_MAGIC => {
                if out.za.is_none() {
                    out.za = Some(record);
                }
            }
            ZT_MAGIC => {
                if out.zt.is_none() {
                    out.zt = Some(record);
                }
            }
            FPMR_MAGIC => {
                if out.fpmr.is_none() {
                    out.fpmr = Some(record);
                }
            }
            TPIDR2_MAGIC => {
                if out.tpidr2.is_none() {
                    out.tpidr2 = Some(record);
                }
            }
            _ => {}
        }
        offset += size;
    }
    Ok(())
}

/// Extract the scalable contexts from the frame, following extra_context when present.
fn frame_contexts(base: &[u8], mem: &impl Memory) -> Result<FrameContexts, FrameError> {
    let mut contexts = FrameContexts::default();
    collect_contexts(&base[frame::SC_RESERVED..], false, &mut contexts)?;
    let mut extra = None;
    let mut offset = frame::SC_RESERVED;
    while offset + 8 <= FRAME_SIZE {
        let magic = get_u32(base, offset);
        let size = get_u32(base, offset + 4) as usize;
        if magic == 0 || size < 8 || offset + size > FRAME_SIZE {
            break;
        }
        if magic == EXTRA_MAGIC {
            if size != EXTRA_CONTEXT_SIZE as usize || extra.is_some() {
                return Err(FrameError::BadSve);
            }
            let datap = get_u64(base, offset + 8);
            let extra_size = get_u32(base, offset + 16);
            if extra_size == 0 || extra_size > MAX_EXTRA_CONTEXT {
                return Err(FrameError::BadSve);
            }
            let mut buf = vec![0u8; extra_size as usize];
            mem.read(datap, &mut buf)
                .map_err(|_| FrameError::Unmapped)?;
            extra = Some(buf);
        }
        offset += size;
    }
    if let Some(extra) = extra {
        collect_contexts(&extra, true, &mut contexts)?;
    }
    Ok(contexts)
}

/// A validated sve_context.
#[derive(Clone, Copy)]
struct SveRecord {
    vl: u32,
    flags: u16,
    has_payload: bool,
}

/// Validate an sve_context, accepting the header-only form Linux writes when SVE is not live.
fn parse_sve(record: &[u8]) -> Result<SveRecord, FrameError> {
    if record.len() < SVE_CONTEXT_HEADER_SIZE as usize {
        return Err(FrameError::BadSve);
    }
    let size = get_u32(record, 4);
    if size < SVE_CONTEXT_HEADER_SIZE || size as usize > record.len() {
        return Err(FrameError::BadSve);
    }
    let vl = u32::from(get_u16(record, 8));
    let flags = get_u16(record, 10);
    if flags & !SVE_SIG_FLAG_SM != 0 {
        return Err(FrameError::BadSve);
    }
    if flags & SVE_SIG_FLAG_SM != 0 {
        if !CpuState::svl_bits_supported(vl * 8) {
            return Err(FrameError::BadSve);
        }
    } else if !rox_state::vl_bits_supported(vl * 8) {
        return Err(FrameError::BadSve);
    }
    let has_payload = size > SVE_CONTEXT_HEADER_SIZE;
    if has_payload {
        let required = SVE_CONTEXT_HEADER_SIZE + 34 * vl + vl / 8;
        if size < required {
            return Err(FrameError::BadSve);
        }
    }
    Ok(SveRecord {
        vl,
        flags,
        has_payload,
    })
}

/// A validated za_context and whether it carries the ZA square.
#[derive(Clone, Copy)]
struct ZaRecord {
    vl: u32,
    live: bool,
}

fn parse_za(record: &[u8]) -> Result<ZaRecord, FrameError> {
    if record.len() < ZA_CONTEXT_HEADER_SIZE as usize {
        return Err(FrameError::BadSme);
    }
    let size = get_u32(record, 4);
    if size < ZA_CONTEXT_HEADER_SIZE || size as usize > record.len() {
        return Err(FrameError::BadSme);
    }
    let vl = u32::from(get_u16(record, 8));
    if !CpuState::svl_bits_supported(vl * 8) {
        return Err(FrameError::BadSme);
    }
    let live = size > ZA_CONTEXT_HEADER_SIZE;
    if live {
        let required = ZA_CONTEXT_HEADER_SIZE + vl * vl;
        if size < required {
            return Err(FrameError::BadSme);
        }
    }
    Ok(ZaRecord { vl, live })
}

/// Validate a zt_context; it always describes exactly one 512-bit ZT0.
fn parse_zt(record: &[u8]) -> Result<(), FrameError> {
    if record.len() < ZT_CONTEXT_HEADER_SIZE as usize || get_u32(record, 4) != zt_context_size() {
        return Err(FrameError::BadSme);
    }
    if get_u16(record, 8) != 1 {
        return Err(FrameError::BadSme);
    }
    Ok(())
}

/// Validate a fpmr_context and return the saved register image.
///
/// The kernel's restore_fpmr_context() requires the record size to be exactly sizeof(struct
/// fpmr_context); a mismatch is EINVAL, which rt_sigreturn reports as a forced SIGSEGV.
fn parse_fpmr(record: &[u8]) -> Result<u64, FrameError> {
    if record.len() != FPMR_CONTEXT_SIZE as usize || get_u32(record, 4) != FPMR_CONTEXT_SIZE {
        return Err(FrameError::BadFpmr);
    }
    Ok(get_u64(record, 8))
}

/// Restore the payload of a validated sve_context at `vl` bytes per vector.
fn restore_sve_payload(cpu: &mut CpuState, record: &[u8], vl: u32) {
    let vl = vl as usize;
    for index in 0..32 {
        let at = SVE_CONTEXT_HEADER_SIZE as usize + index * vl;
        let mut bytes = [0u8; rox_state::ZREG_BYTES];
        bytes[..vl].copy_from_slice(&record[at..at + vl]);
        cpu.z[index] = ZReg::from_bytes(&bytes);
    }
    let pred_bytes = vl / 8;
    let pregs = SVE_CONTEXT_HEADER_SIZE as usize + 32 * vl;
    for index in 0..16 {
        let at = pregs + index * pred_bytes;
        cpu.p[index] = preg_from_bytes(&record[at..at + pred_bytes]);
    }
    let ffr = pregs + 16 * pred_bytes;
    cpu.ffr = preg_from_bytes(&record[ffr..ffr + pred_bytes]);
}

/// Restore the ZA square from a za_context payload.
fn restore_za_payload(cpu: &mut CpuState, record: &[u8], vl: u32) {
    let vl = vl as usize;
    cpu.za.clear();
    for row in 0..vl {
        let src = ZA_CONTEXT_HEADER_SIZE as usize + row * vl;
        let dst = cpu.za.row_mut(row as u32);
        dst[..vl].copy_from_slice(&record[src..src + vl]);
    }
}

/// Restore the context saved in the rt_sigframe at cpu.sp, as rt_sigreturn does.
///
/// The frame is validated the way the kernel validates it: the base 4688-byte frame must be
/// readable, sigcontext.__reserved must start with a well-formed fpsimd_context record, and the
/// saved pstate must describe EL0t. A following sve_context is optional; when present it
/// restores Z/P/FFR and the vector length (rox permits the handler to change the VL before it
/// returns, which the mainline kernel and qemu reject). Anything else fails with a FrameError,
/// which the caller turns into a forced SIGSEGV (the kernel's arm64_notify_segfault).
///
/// This form rejects an fpmr_context (a persona without FEAT_FPMR would SIGSEGV on one, as the
/// kernel's parse_user_sigframe does). A persona that advertises FPMR uses
/// [`restore_with_fpmr`].
pub fn restore(
    state: &mut SignalState,
    cpu: &mut CpuState,
    mem: &impl Memory,
) -> Result<(), FrameError> {
    restore_with_fpmr(state, cpu, mem, false)
}

/// Restore an rt_sigframe, accepting an fpmr_context when `fpmr_enabled` is true.
pub fn restore_with_fpmr(
    state: &mut SignalState,
    cpu: &mut CpuState,
    mem: &impl Memory,
    fpmr_enabled: bool,
) -> Result<(), FrameError> {
    let frame_addr = cpu.sp;
    let mut buf = [0u8; FRAME_SIZE];
    mem.read(frame_addr, &mut buf)
        .map_err(|_| FrameError::Unmapped)?;

    if get_u32(&buf, frame::FPSIMD_MAGIC) != FPSIMD_MAGIC
        || get_u32(&buf, frame::FPSIMD_SIZE) < FPSIMD_CONTEXT_SIZE
    {
        return Err(FrameError::MissingFpsimd);
    }
    let pstate = get_u64(&buf, frame::SC_PSTATE);
    if !valid_pstate(pstate) {
        return Err(FrameError::BadPstate);
    }
    let contexts = frame_contexts(&buf, mem)?;
    let sve = contexts.sve.as_deref().map(parse_sve).transpose()?;
    let za = contexts.za.as_deref().map(parse_za).transpose()?;
    let zt = contexts.zt.as_deref();
    if let Some(record) = zt {
        parse_zt(record)?;
    }
    // restore_tpidr2_context(): the record must be exactly sizeof(struct tpidr2_context).
    let tpidr2 = match contexts.tpidr2.as_deref() {
        Some(record) if record.len() != TPIDR2_CONTEXT_SIZE as usize => {
            return Err(FrameError::BadSme);
        }
        Some(record) => Some(get_u64(record, 8)),
        None => None,
    };
    let fpmr = contexts.fpmr.as_deref().map(parse_fpmr).transpose()?;
    if fpmr.is_some() && !fpmr_enabled {
        // The kernel's parse_user_sigframe treats FPMR_MAGIC as invalid on a system without
        // FEAT_FPMR, and rt_sigreturn turns that into a forced SIGSEGV.
        return Err(FrameError::BadFpmr);
    }
    if let (Some(sve), Some(za)) = (sve, za)
        && sve.flags & SVE_SIG_FLAG_SM != 0
        && sve.vl != za.vl
    {
        return Err(FrameError::BadSme);
    }
    let sm = sve.is_some_and(|record| record.flags & SVE_SIG_FLAG_SM != 0);
    let za_live = za.is_some_and(|record| record.live);
    if zt.is_some() && !za_live {
        // The kernel restores ZA before ZT and rejects a ZT context when ZA is not live.
        return Err(FrameError::BadSme);
    }
    // rox permits a handler to change the streaming vector length (the mainline kernel and
    // qemu require it to match the thread's current length).  The SVE-SM and ZA contexts must
    // still agree with each other, and every length has to be one this implementation supports.
    if let Some(vl) = if sm {
        sve.map(|record| record.vl)
    } else {
        za.map(|record| record.vl)
    } {
        cpu.set_svl_bits(vl * 8).map_err(|_| FrameError::BadSme)?;
    }
    cpu.write_svcr(
        u64::from(sm) | (u64::from(za_live) << 1),
        u64::from(SVCR_MASK),
    );

    let mut x = [0u64; 31];
    for (index, slot) in x.iter_mut().enumerate() {
        *slot = get_u64(&buf, frame::SC_REGS + index * 8);
    }
    let sp = get_u64(&buf, frame::SC_SP);
    let pc = get_u64(&buf, frame::SC_PC);

    cpu.x = x;
    cpu.sp = sp;
    cpu.pc = pc;
    cpu.nzcv = nzcv_from_pstate(pstate);
    cpu.fpcr = get_u32(&buf, frame::FPSIMD_FPCR) & rox_state::FPCR_WRITABLE;
    cpu.fpsr = get_u32(&buf, frame::FPSIMD_FPSR);
    for (index, slot) in cpu.v.iter_mut().enumerate() {
        let at = frame::FPSIMD_VREGS + index * 16;
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&buf[at..at + 16]);
        *slot = u128::from_le_bytes(bytes);
    }
    if let Some(record) = contexts.sve.as_deref()
        && let Some(sve) = sve
        && sve.has_payload
    {
        if !sm {
            cpu.set_vl_bits(sve.vl * 8)
                .map_err(|_| FrameError::BadSve)?;
        }
        restore_sve_payload(cpu, record, sve.vl);
    }
    if let Some(record) = contexts.za.as_deref()
        && let Some(za) = za
        && za.live
    {
        restore_za_payload(cpu, record, za.vl);
    }
    if let Some(record) = zt
        && za_live
    {
        let start = ZT_CONTEXT_HEADER_SIZE as usize;
        cpu.zt0
            .bytes
            .copy_from_slice(&record[start..start + ZT_SIG_REG_BYTES as usize]);
    }
    // V and Z alias one register file. The frame carries V in fpsimd_context and, when the
    // record has a payload, the whole Z register in sve_context; whichever was written last is
    // authoritative for the low 128 bits. A guest-crafted FPSIMD-only frame would otherwise
    // leave the Z low bits stale behind the V it restored, and an SVE frame (including the
    // streaming form under an SME persona) would leave V stale behind Z. A ZA record carries
    // the matrix, not the vectors, so it does not change which half is authoritative.
    if sve.is_some_and(|record| record.has_payload) {
        cpu.sync_v_from_z();
    } else {
        cpu.sync_z_from_v();
    }
    cpu.exclusive_valid = false;
    // An absent record leaves FPMR unchanged, matching restore_fpmr_context(): the kernel only
    // writes thread.uw.fpmr when user.fpmr is non-NULL.
    if let Some(value) = fpmr {
        set_fpmr(cpu, value);
    }
    if let Some(value) = tpidr2 {
        cpu.tpidr2_el0 = value;
    }

    let mask = get_u64(&buf, frame::UC_SIGMASK);
    state.set_mask(mask);
    state.on_altstack = state.on_altstack_at(sp);
    Ok(())
}

/// The siginfo_t a memory fault reports.
pub fn fault_info(error: MemError) -> SigInfo {
    use rox_mem::MemErrorKind;
    match error.kind {
        MemErrorKind::Permission => SigInfo::fault(SIGSEGV, SEGV_ACCERR, error.addr),
        MemErrorKind::Unaligned => SigInfo::fault(SIGBUS, BUS_ADRALN, error.addr),
        _ => SigInfo::fault(SIGSEGV, SEGV_MAPERR, error.addr),
    }
}

/// The guest monotonic time used by ITIMER_REAL, in nanoseconds.
///
/// This is the virtual clock in crate::clock, so a scheduler fast-forward moves timers
/// forward with the guests that waited for them.
pub fn monotonic_ns() -> u128 {
    crate::clock::monotonic_ns()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_mem::{Memory, VmSpace};
    use rox_state::{SVCR_SM, SVCR_ZA};

    /// A guest space with one 256 KiB read-write region; returns (space, base, top).
    fn space() -> (VmSpace, u64, u64) {
        let mut mem = VmSpace::new();
        let base = mem.map_anon(0x4_0000, Perms::RW).unwrap();
        (mem, base, base + 0x4_0000)
    }

    fn handler_state(signo: i32, flags: u32) -> SignalState {
        let mut state = SignalState::new();
        state.set_action(
            signo,
            SigAction {
                handler: 0x40_0000,
                flags,
                restorer: 0,
                mask: 0,
            },
        );
        state
    }

    fn cpu_at(sp: u64) -> CpuState {
        let mut cpu = CpuState::new();
        cpu.sp = sp;
        cpu.pc = 0x40_0100;
        cpu.nzcv = 0xa000_0000;
        cpu.fpcr = 0x0080_0000;
        cpu.fpsr = 0x0000_000f;
        for (index, value) in cpu.x.iter_mut().enumerate() {
            *value = 0x1000 + index as u64;
        }
        cpu.v[3] = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128;
        cpu
    }

    fn get(buf: &[u8], offset: usize) -> u64 {
        get_u64(buf, offset)
    }

    fn frame_of(mem: &VmSpace, addr: u64) -> Vec<u8> {
        frame_of_len(mem, addr, FRAME_SIZE)
    }

    fn frame_of_len(mem: &VmSpace, addr: u64, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        mem.read(addr, &mut buf).unwrap();
        buf
    }

    /// Fill the SVE register file with a recognisable, VL-independent pattern.
    fn fill_sve(cpu: &mut CpuState) {
        for (index, z) in cpu.z.iter_mut().enumerate() {
            let mut bytes = [0u8; rox_state::ZREG_BYTES];
            for (offset, byte) in bytes.iter_mut().enumerate() {
                *byte = (index as u8).wrapping_mul(3).wrapping_add(offset as u8);
            }
            *z = ZReg::from_bytes(&bytes);
        }
        for (index, p) in cpu.p.iter_mut().enumerate() {
            *p = PReg::from_words([
                0x0101_0101_0101_0101u64.wrapping_mul(index as u64 + 1),
                0x0202_0202_0202_0202,
                0x0303_0303_0303_0303,
                0x0404_0404_0404_0404,
            ]);
        }
        cpu.ffr = PReg::from_words([0xa5a5_a5a5_a5a5_a5a5, 0, 0, 0]);
    }

    /// Compare the architecturally visible part of the SVE file at `vl` bytes.
    fn assert_sve_matches(actual: &CpuState, expected: &CpuState, vl: u32) {
        for index in 0..rox_state::ZREGS {
            assert_eq!(
                &actual.z[index].to_bytes()[..vl as usize],
                &expected.z[index].to_bytes()[..vl as usize],
                "Z{index}"
            );
        }
        for index in 0..rox_state::PREGS {
            assert_eq!(
                actual.p[index].with_bits(vl),
                expected.p[index].with_bits(vl),
                "P{index}"
            );
        }
        assert_eq!(actual.ffr.with_bits(vl), expected.ffr.with_bits(vl));
    }

    #[test]
    fn frame_layout_matches_the_kernel_headers() {
        // Verified against the aarch64 headers and qemu-aarch64:
        //   sizeof(ucontext_t) == 4560, offsetof(ucontext_t, uc_mcontext) == 176,
        //   sizeof(struct sigcontext) == 4384, offsetof(sigcontext, __reserved) == 288.
        assert_eq!(frame::INFO, 0);
        assert_eq!(frame::UC, 128);
        assert_eq!(frame::UC_SIGMASK - frame::UC, 40);
        assert_eq!(frame::UC_MCONTEXT - frame::UC, 176);
        assert_eq!(frame::SC_FAULT_ADDRESS - frame::UC_MCONTEXT, 0);
        assert_eq!(frame::SC_REGS - frame::UC_MCONTEXT, 8);
        assert_eq!(frame::SC_SP - frame::UC_MCONTEXT, 256);
        assert_eq!(frame::SC_PC - frame::UC_MCONTEXT, 264);
        assert_eq!(frame::SC_PSTATE - frame::UC_MCONTEXT, 272);
        assert_eq!(frame::SC_RESERVED - frame::UC_MCONTEXT, 288);
        assert_eq!(FRAME_SIZE, 128 + 4560);
        assert_eq!(FRAME_SIZE - frame::UC_MCONTEXT, 4384);
        assert_eq!(FRAME_SIZE % 16, 0);
        assert_eq!(frame::FPSIMD_MAGIC - frame::SC_RESERVED, 0);
        assert_eq!(frame::FPSIMD_FPSR - frame::SC_RESERVED, 8);
        assert_eq!(frame::FPSIMD_FPCR - frame::SC_RESERVED, 12);
        assert_eq!(frame::FPSIMD_VREGS - frame::SC_RESERVED, 16);
        assert_eq!(frame::FPSIMD_END - frame::SC_RESERVED, 528);
        const _: () = assert!(frame::FPSIMD_END + 8 <= frame::SC_RESERVED + 4096);
        assert_eq!(frame::END, FRAME_SIZE);
    }

    #[test]
    fn delivery_builds_a_kernel_frame() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGSEGV, SA_SIGINFO);
        state.set_action(
            SIGSEGV,
            SigAction {
                handler: 0x40_0000,
                flags: SA_SIGINFO,
                restorer: 0,
                mask: sigmask(SIGUSR1),
            },
        );
        let mut cpu = cpu_at(sp);
        let saved_x = cpu.x;
        let info = SigInfo::fault(SIGSEGV, SEGV_MAPERR, 0xdead_0000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, true),
            Delivery::Handled
        );

        let frame_addr = (sp - FRAME_SIZE as u64) & !15;
        assert_eq!(cpu.sp, frame_addr);
        assert_eq!(cpu.pc, 0x40_0000);
        assert_eq!(cpu.x[0], SIGSEGV as u64);
        assert_eq!(cpu.x[1], frame_addr + frame::INFO as u64);
        assert_eq!(cpu.x[2], frame_addr + frame::UC as u64);
        // No SA_RESTORER: a trampoline page holds "mov x8, #139; svc #0".
        assert_ne!(cpu.x[30], 0);
        assert_eq!(mem.read_u32(cpu.x[30]).unwrap(), 0xd280_1168);
        assert_eq!(mem.read_u32(cpu.x[30] + 4).unwrap(), 0xd400_0001);
        assert!(mem.page_perms(cpu.x[30]).unwrap().can_exec());
        // The delivered signal and the action mask are blocked for the handler.
        assert!(state.blocked(SIGSEGV));
        assert!(state.blocked(SIGUSR1));

        let buf = frame_of(&mem, frame_addr);
        assert_eq!(get_u32(&buf, frame::INFO_SIGNO), SIGSEGV as u32);
        assert_eq!(get_u32(&buf, frame::INFO_ERRNO), 0);
        assert_eq!(get_u32(&buf, frame::INFO_CODE), SEGV_MAPERR as u32);
        assert_eq!(get(&buf, frame::INFO_ADDR), 0xdead_0000);
        assert_eq!(get(&buf, frame::UC_FLAGS), 0);
        assert_eq!(get(&buf, frame::UC_LINK), 0);
        assert_eq!(get(&buf, frame::UC_SIGMASK), 0);
        assert_eq!(
            get_u32(&buf, frame::UC_STACK_FLAGS),
            SS_DISABLE as u32,
            "no alternate stack is recorded when none is installed"
        );
        assert_eq!(get(&buf, frame::SC_FAULT_ADDRESS), 0xdead_0000);
        for (index, value) in saved_x.iter().enumerate() {
            assert_eq!(get(&buf, frame::SC_REGS + index * 8), *value);
        }
        assert_eq!(get(&buf, frame::SC_SP), sp);
        assert_eq!(get(&buf, frame::SC_PC), 0x40_0100);
        assert_eq!(get_u64(&buf, frame::SC_PSTATE) >> 28, 0xa);
        assert_eq!(get_u32(&buf, frame::FPSIMD_MAGIC), FPSIMD_MAGIC);
        assert_eq!(get_u32(&buf, frame::FPSIMD_SIZE), FPSIMD_CONTEXT_SIZE);
        assert_eq!(get_u32(&buf, frame::FPSIMD_FPSR), 0x0000_000f);
        assert_eq!(get_u32(&buf, frame::FPSIMD_FPCR), 0x0080_0000);
        let v3 = &buf[frame::FPSIMD_VREGS + 3 * 16..frame::FPSIMD_VREGS + 4 * 16];
        assert_eq!(
            v3,
            0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128.to_le_bytes()
        );
        assert_eq!(get(&buf, frame::FPSIMD_END), 0, "null terminator");
    }

    #[test]
    fn sve_frame_is_inline_at_the_default_vl_and_restores_the_register_file() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        cpu.set_vl_bits(256).unwrap();
        fill_sve(&mut cpu);
        let saved_cpu = cpu;
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver_with_sve(&mut state, &mut cpu, &mut mem, info, true, false),
            Delivery::Handled
        );
        assert_eq!(cpu.sp, (sp - FRAME_SIZE as u64) & !15);
        let frame_addr = cpu.sp;
        let buf = frame_of(&mem, frame_addr);

        let sve = frame::FPSIMD_END;
        assert_eq!(get_u32(&buf, sve), SVE_MAGIC);
        assert_eq!(get_u32(&buf, sve + 4), sve_context_size(32));
        assert_eq!(get_u16(&buf, sve + 8), 32);
        assert_eq!(get_u16(&buf, sve + 10), 0);
        assert_eq!(sve_context_size(32), 1120);
        assert_eq!(
            get_u32(&buf, sve + sve_context_size(32) as usize),
            0,
            "null terminator after the inline record"
        );
        let z0 = frame::FPSIMD_END + SVE_CONTEXT_HEADER_SIZE as usize;
        let z0_bytes = cpu.z[0].to_bytes();
        assert_eq!(&buf[z0..z0 + 32], &z0_bytes[..32]);
        let p0 = z0 + 32 * 32;
        assert_eq!(&buf[p0..p0 + 4], &preg_bytes(saved_cpu.p[0])[..4]);
        let ffr = p0 + 16 * 4;
        assert_eq!(&buf[ffr..ffr + 4], &preg_bytes(saved_cpu.ffr)[..4]);

        // A handler that runs SVE at a different VL and clobbers everything.
        cpu.set_vl_bits(1024).unwrap();
        cpu.z = [ZReg::ZERO; rox_state::ZREGS];
        cpu.p = [PReg::ZERO; rox_state::PREGS];
        cpu.ffr = PReg::ZERO;
        cpu.v[0] = 0;
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        assert_eq!(cpu.vl_bits(), 256, "rt_sigreturn restores the frame VL");
        assert_sve_matches(&cpu, &saved_cpu, 32);
    }

    #[test]
    fn sve_frame_uses_extra_context_past_the_reserved_space() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        cpu.set_vl_bits(1024).unwrap();
        fill_sve(&mut cpu);
        let saved_cpu = cpu;
        // The extra_context sits right after the last inline record, its terminator follows, and
        // the out-of-line records start immediately after that terminator, as on the kernel.
        let extra = frame::FPSIMD_END;
        let data = extra + EXTRA_CONTEXT_SIZE as usize + 16;
        // The out-of-line block carries a trailing null terminator, so extra.size includes it.
        let expected_size = (data + sve_context_size(128) as usize + 16)
            .max(FRAME_SIZE)
            .div_ceil(16)
            * 16;
        assert_eq!(frame_size_for(&cpu, true), expected_size);
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver_with_sve(&mut state, &mut cpu, &mut mem, info, true, false),
            Delivery::Handled
        );
        let frame_addr = cpu.sp;
        assert_eq!(frame_addr, (sp - expected_size as u64) & !15);
        let base = frame_of(&mem, frame_addr);

        assert_eq!(get_u32(&base, extra), EXTRA_MAGIC);
        assert_eq!(get_u32(&base, extra + 4), EXTRA_CONTEXT_SIZE);
        assert_eq!(get_u64(&base, extra + 8), frame_addr + data as u64);
        assert_eq!(
            get_u32(&base, extra + 16) as usize,
            expected_size - data,
            "extra.size covers the out-of-line records"
        );
        assert_eq!(
            get_u32(&base, extra + EXTRA_CONTEXT_SIZE as usize),
            0,
            "the terminator follows extra_context"
        );

        let payload = frame_of_len(&mem, frame_addr + data as u64, expected_size - data);
        assert_eq!(get_u32(&payload, 0), SVE_MAGIC);
        assert_eq!(get_u32(&payload, 4), sve_context_size(128));
        assert_eq!(get_u16(&payload, 8), 128);
        assert_eq!(sve_context_size(128), 4384);

        cpu.set_vl_bits(128).unwrap();
        cpu.z = [ZReg::ZERO; rox_state::ZREGS];
        cpu.p = [PReg::ZERO; rox_state::PREGS];
        cpu.ffr = PReg::ZERO;
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        assert_eq!(cpu.vl_bits(), 1024);
        assert_sve_matches(&cpu, &saved_cpu, 128);
    }

    #[test]
    fn sve_frame_rejects_an_unsupported_record() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        cpu.set_vl_bits(256).unwrap();
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver_with_sve(&mut state, &mut cpu, &mut mem, info, true, false),
            Delivery::Handled
        );
        let frame_addr = cpu.sp;
        let mut buf = frame_of(&mem, frame_addr);
        put_u16(&mut buf, frame::FPSIMD_END + 8, 0);
        mem.write(frame_addr, &buf).unwrap();
        assert_eq!(restore(&mut state, &mut cpu, &mem), Err(FrameError::BadSve));

        let mut buf = frame_of(&mem, frame_addr);
        put_u32(&mut buf, frame::FPSIMD_END + 4, 16);
        mem.write(frame_addr, &buf).unwrap();
        assert_eq!(restore(&mut state, &mut cpu, &mem), Err(FrameError::BadSve));
    }

    #[test]
    fn sme_signal_frame_round_trips_za_zt_and_streaming_mode() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        cpu.set_sme_persona(true);
        cpu.write_svcr(u64::from(SVCR_SM | SVCR_ZA), u64::from(SVCR_SM | SVCR_ZA));
        fill_sve(&mut cpu);
        for row in 0..rox_state::ZA_ROWS as u32 {
            for column in 0..rox_state::ZA_ROW_BYTES as u32 {
                cpu.za
                    .set_byte(row, column, (row.wrapping_mul(13) ^ column) as u8);
            }
        }
        for offset in 0..rox_state::ZT0_BYTES {
            cpu.zt0
                .set_byte(offset, (offset as u8).wrapping_mul(7) ^ 0x5a);
        }
        let saved = cpu;
        let frame_size = frame_size_for(&cpu, true);
        assert!(
            frame_size > FRAME_SIZE,
            "ZA at SVL 512 needs the out-of-line area"
        );

        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver_with_sve(&mut state, &mut cpu, &mut mem, info, true, false),
            Delivery::Handled
        );
        let frame_addr = cpu.sp;
        assert_eq!(frame_addr, (sp - frame_size as u64) & !15);
        let buf = frame_of_len(&mem, frame_addr, frame_size);
        let contexts = frame_contexts(&buf, &mem).unwrap();

        // Streaming mode is recorded by SVE_SIG_FLAG_SM and the streaming VL.
        let sve_bytes = contexts.sve.as_deref().unwrap();
        let sve = parse_sve(sve_bytes).unwrap();
        assert_eq!(sve.flags, SVE_SIG_FLAG_SM);
        assert_eq!(sve.vl, 64);
        assert!(sve.has_payload);
        assert_eq!(get_u32(sve_bytes, 0), SVE_MAGIC);
        assert_eq!(&sve_bytes[16..16 + 64], &saved.z[0].to_bytes()[..64]);

        // The ZA square and ZT0 travel in their own kernel records.
        let za_bytes = contexts.za.as_deref().unwrap();
        let za = parse_za(za_bytes).unwrap();
        assert_eq!(za.vl, 64);
        assert!(za.live);
        assert_eq!(get_u32(za_bytes, 0), ZA_MAGIC);
        assert_eq!(get_u32(za_bytes, 4), za_context_size(64));
        for row in 0..64usize {
            let at = ZA_CONTEXT_HEADER_SIZE as usize + row * 64;
            assert_eq!(
                &za_bytes[at..at + 64],
                saved.za.row(row as u32),
                "ZA row {row}"
            );
        }
        let zt_bytes = contexts.zt.as_deref().unwrap();
        parse_zt(zt_bytes).unwrap();
        assert_eq!(get_u32(zt_bytes, 0), ZT_MAGIC);
        assert_eq!(get_u32(zt_bytes, 4), zt_context_size());
        assert_eq!(
            &zt_bytes[ZT_CONTEXT_HEADER_SIZE as usize..ZT_CONTEXT_HEADER_SIZE as usize + 64],
            &saved.zt0.bytes
        );

        // The handler leaves streaming mode, changes the SVL and clobbers every SME register.
        cpu.write_svcr(0, u64::from(SVCR_MASK));
        cpu.set_svl_bits(128).unwrap();
        cpu.z = [ZReg::ZERO; rox_state::ZREGS];
        cpu.p = [PReg::ZERO; rox_state::PREGS];
        cpu.ffr = PReg::ZERO;
        cpu.za.clear();
        cpu.zt0.clear();
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        assert!(cpu.streaming(), "rt_sigreturn re-enters streaming mode");
        assert!(cpu.za_enabled());
        assert_eq!(cpu.svl_bits(), 512);
        assert_eq!(cpu.vl_bits(), 512);
        assert_sve_matches(&cpu, &saved, 64);
        assert_eq!(cpu.za.bytes, saved.za.bytes);
        assert_eq!(cpu.zt0.bytes, saved.zt0.bytes);
    }

    #[test]
    fn fpmr_record_is_inline_when_no_scalable_record_is_live() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        set_fpmr(&mut cpu, 0x0000_0000_0000_0001);
        assert_eq!(frame_size_for_with(&cpu, false, true), FRAME_SIZE);
        assert_eq!(
            deliver_with_features(
                &mut state,
                &mut cpu,
                &mut mem,
                SigInfo::user(SIGUSR1, 42, 1000),
                false,
                true,
                false
            ),
            Delivery::Handled
        );
        let buf = frame_of(&mem, cpu.sp);
        let contexts = frame_contexts(&buf, &mem).unwrap();
        let record = contexts.fpmr.as_deref().unwrap();
        assert_eq!(get_u32(record, 0), FPMR_MAGIC);
        assert_eq!(get_u32(record, 4), FPMR_CONTEXT_SIZE);
        assert_eq!(parse_fpmr(record), Ok(1));
        assert_eq!(get_u32(&buf, frame::FPSIMD_END), FPMR_MAGIC);
    }

    #[test]
    fn fpmr_signal_frame_round_trips_and_requires_the_capability() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        cpu.set_sme_persona(true);
        cpu.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        set_fpmr(&mut cpu, 0x0000_0000_0000_0021);
        let base = frame_size_for(&cpu, true);
        let with_fpmr = frame_size_for_with(&cpu, true, true);
        assert_eq!(with_fpmr, base + 16, "the FPMR record grows the frame");
        assert_eq!(
            deliver_with_features(
                &mut state,
                &mut cpu,
                &mut mem,
                SigInfo::user(SIGUSR1, 42, 1000),
                true,
                true,
                false
            ),
            Delivery::Handled
        );
        let buf = frame_of_len(&mem, cpu.sp, with_fpmr);
        let contexts = frame_contexts(&buf, &mem).unwrap();
        let record = contexts.fpmr.as_deref().unwrap();
        assert_eq!(parse_fpmr(record), Ok(0x21));

        // A persona without HWCAP2_FPMR rejects the record, as the kernel does; with the
        // capability the saved value is restored over whatever the handler left behind.
        set_fpmr(&mut cpu, 0x7f);
        assert_eq!(
            restore(&mut state, &mut cpu, &mem),
            Err(FrameError::BadFpmr)
        );
        assert_eq!(restore_with_fpmr(&mut state, &mut cpu, &mem, true), Ok(()));
        assert_eq!(fpmr_of(&cpu), 0x21);
    }

    #[test]
    fn absent_fpmr_record_leaves_the_register_alone() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        assert_eq!(
            deliver_with_features(
                &mut state,
                &mut cpu,
                &mut mem,
                SigInfo::user(SIGUSR1, 42, 1000),
                false,
                false,
                false
            ),
            Delivery::Handled
        );
        set_fpmr(&mut cpu, 0x7f);
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        assert_eq!(fpmr_of(&cpu), 0x7f);
    }

    #[test]
    fn guest_restorer_is_used_when_sa_restorer_is_set() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_RESTORER);
        state.set_action(
            SIGUSR1,
            SigAction {
                handler: 0x40_0000,
                flags: SA_RESTORER,
                restorer: 0x41_2345,
                mask: 0,
            },
        );
        let mut cpu = cpu_at(sp);
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Handled
        );
        assert_eq!(cpu.x[30], 0x41_2345);
    }

    #[test]
    fn missing_restorer_allocates_one_trampoline_for_all_signals() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, 0);
        state.set_action(
            SIGUSR2,
            SigAction {
                handler: 0x40_0000,
                flags: 0,
                restorer: 0,
                mask: 0,
            },
        );
        let mut cpu = cpu_at(sp);
        let first = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, first, false),
            Delivery::Handled
        );
        let page = cpu.x[30];
        let second = SigInfo::user(SIGUSR2, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, second, false),
            Delivery::Handled
        );
        assert_eq!(cpu.x[30], page, "the trampoline page is reused");
    }

    #[test]
    fn sa_nodefer_keeps_the_signal_unblocked_and_resethand_resets() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_NODEFER);
        let mut cpu = cpu_at(sp);
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Handled
        );
        assert!(!state.blocked(SIGUSR1));

        let mut state = handler_state(SIGUSR2, SA_RESETHAND);
        let mut cpu = cpu_at(sp);
        let info = SigInfo::user(SIGUSR2, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Handled
        );
        assert_eq!(state.action(SIGUSR2), SigAction::DEFAULT);
        assert!(state.blocked(SIGUSR2), "the signal is still masked");
    }

    #[test]
    fn blocked_signals_wait_but_forced_faults_do_not() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGSEGV, 0);
        state.set_mask(sigmask(SIGSEGV));
        let mut cpu = cpu_at(sp);
        let info = SigInfo::fault(SIGSEGV, SEGV_MAPERR, 0x10);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Blocked
        );
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, true),
            Delivery::Handled,
            "a synchronous fault is delivered even when blocked"
        );
        assert!(state.blocked(SIGSEGV));
    }

    #[test]
    fn default_and_ignored_dispositions() {
        let (mut mem, _, sp) = space();
        let mut state = SignalState::new();
        let mut cpu = cpu_at(sp);
        let mut try_deliver = |state: &mut SignalState, signo, forced| {
            let info = SigInfo::fault(signo, 0, 0);
            deliver(state, &mut cpu, &mut mem, info, forced)
        };
        assert_eq!(
            try_deliver(&mut state, SIGSEGV, true),
            Delivery::Terminate(SIGSEGV)
        );
        assert_eq!(try_deliver(&mut state, SIGCHLD, false), Delivery::Ignored);
        assert_eq!(try_deliver(&mut state, SIGWINCH, false), Delivery::Ignored);
        assert_eq!(
            try_deliver(&mut state, SIGSTOP, true),
            Delivery::Stop(SIGSTOP)
        );
        assert_eq!(
            try_deliver(&mut state, SIGTSTP, false),
            Delivery::Stop(SIGTSTP)
        );
        assert!(is_stop_signal(SIGTTOU) && is_stop_signal(SIGTTIN));
        assert!(!is_stop_signal(SIGCONT));
        state.set_action(
            SIGTERM,
            SigAction {
                handler: SIG_IGN,
                ..SigAction::DEFAULT
            },
        );
        assert_eq!(try_deliver(&mut state, SIGTERM, false), Delivery::Ignored);
        assert_eq!(
            try_deliver(&mut state, SIGTERM, true),
            Delivery::Terminate(SIGTERM),
            "ignoring a forced fault would loop forever"
        );
        assert_eq!(default_action(SIGCHLD), DefaultAction::Ignore);
        assert_eq!(default_action(SIGCONT), DefaultAction::Ignore);
        assert_eq!(default_action(SIGTSTP), DefaultAction::Stop);
        assert_eq!(default_action(SIGSEGV), DefaultAction::Terminate);
    }

    #[test]
    fn alternate_stack_delivery_and_return() {
        let (mut mem, base, sp) = space();
        let mut state = handler_state(SIGSEGV, SA_SIGINFO | SA_ONSTACK);
        state.altstack = AltStack {
            sp: base,
            size: 0x8000,
            disabled: false,
        };
        let mut cpu = cpu_at(sp);
        let info = SigInfo::fault(SIGSEGV, SEGV_MAPERR, 0);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, true),
            Delivery::Handled
        );
        let expected = (base + 0x8000 - FRAME_SIZE as u64) & !15;
        assert_eq!(cpu.sp, expected);
        assert!(state.on_altstack_at(cpu.sp));
        assert_eq!(state.altstack_flags(), SS_ONSTACK);

        // A nested delivery with SA_ONSTACK stays on the alternate stack.
        let mut nested = handler_state(SIGUSR1, SA_ONSTACK);
        nested.altstack = state.altstack;
        nested.on_altstack = true;
        let mut nested_cpu = cpu;
        let info = SigInfo::user(SIGUSR1, 1, 0);
        assert_eq!(
            deliver(&mut nested, &mut nested_cpu, &mut mem, info, false),
            Delivery::Handled
        );
        assert!(nested_cpu.sp < cpu.sp && nested.on_altstack_at(nested_cpu.sp));

        // Returning from the handler restores the interrupted stack and clears SS_ONSTACK.
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        assert_eq!(cpu.sp, sp);
        assert!(!state.on_altstack_at(cpu.sp));
        assert_eq!(state.altstack_flags(), 0);

        let buf = frame_of(&mem, expected);
        assert_eq!(get(&buf, frame::UC_STACK_SP), base);
        assert_eq!(get_u32(&buf, frame::UC_STACK_FLAGS), 0);
        assert_eq!(get(&buf, frame::UC_STACK_SIZE), 0x8000);
    }

    #[test]
    fn sigreturn_restores_the_saved_context() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR2, 0);
        let mut cpu = cpu_at(sp);
        let saved = cpu;
        let info = SigInfo::user(SIGUSR2, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Handled
        );
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        assert_eq!(cpu.x, saved.x);
        assert_eq!(cpu.sp, saved.sp);
        assert_eq!(cpu.pc, saved.pc);
        assert_eq!(cpu.nzcv, saved.nzcv);
        assert_eq!(cpu.fpcr, saved.fpcr);
        assert_eq!(cpu.fpsr, saved.fpsr);
        assert_eq!(cpu.v, saved.v);
        assert_eq!(state.mask, 0);
    }

    #[test]
    fn an_fpsimd_only_frame_refreshes_the_z_alias() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, 0);
        let mut cpu = cpu_at(sp);
        cpu.set_vl_bits(256).unwrap();
        fill_sve(&mut cpu);
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Handled
        );
        // The frame carries the FPSIMD V registers only; edit them so the restored values are
        // distinguishable from the Z pattern the interrupted context held.
        let frame_addr = cpu.sp;
        let mut expected = [0u128; 32];
        for (index, value) in expected.iter_mut().enumerate() {
            *value = 0xdead_0000_0000_0000u128 + index as u128;
            mem.write(
                frame_addr + (frame::FPSIMD_VREGS + index * 16) as u64,
                &value.to_le_bytes(),
            )
            .unwrap();
        }
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        for (index, want) in expected.iter().take(rox_state::VREGS).enumerate() {
            assert_eq!(cpu.v[index], *want, "V{index}");
            assert_eq!(cpu.z[index].low_u128(), *want, "Z{index}");
            // An Advanced SIMD write zeroes the SVE half of the alias.
            assert_eq!(
                &cpu.z[index].to_bytes()[16..],
                &[0u8; rox_state::ZREG_BYTES - 16],
                "Z{index} upper"
            );
        }
        assert!(cpu.vz_alias_consistent());
    }

    #[test]
    fn an_sve_frame_refreshes_the_v_alias_from_z() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, SA_SIGINFO);
        let mut cpu = cpu_at(sp);
        cpu.set_vl_bits(256).unwrap();
        fill_sve(&mut cpu);
        let saved = cpu;
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver_with_sve(&mut state, &mut cpu, &mut mem, info, true, false),
            Delivery::Handled
        );
        // The handler clobbers both halves of the alias; the SVE record is authoritative.
        for (index, slot) in cpu.v.iter_mut().enumerate() {
            *slot = 0x5555_0000 + index as u128;
        }
        for (index, z) in cpu.z.iter_mut().enumerate() {
            let mut bytes = [0xa5u8; rox_state::ZREG_BYTES];
            bytes[0] = index as u8;
            *z = ZReg::from_bytes(&bytes);
        }
        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        assert_sve_matches(&cpu, &saved, 32);
        for index in 0..rox_state::VREGS {
            assert_eq!(cpu.v[index], saved.z[index].low_u128(), "V{index}");
        }
        assert!(cpu.vz_alias_consistent());
    }

    #[test]
    fn sigreturn_applies_edited_frame_fields() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, 0);
        let mut cpu = cpu_at(sp);
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Handled
        );
        let frame_addr = cpu.sp;

        let mut buf = frame_of(&mem, frame_addr);
        for index in 0..31 {
            put_u64(&mut buf, frame::SC_REGS + index * 8, 0xabc0 + index as u64);
        }
        put_u64(&mut buf, frame::SC_SP, sp - 0x1000);
        put_u64(&mut buf, frame::SC_PC, 0x50_0000);
        put_u64(&mut buf, frame::SC_PSTATE, 0x7000_0000);
        put_u32(&mut buf, frame::FPSIMD_FPSR, 0x1f);
        put_u32(&mut buf, frame::FPSIMD_FPCR, 0x00c0_0000);
        put_u64(
            &mut buf,
            frame::UC_SIGMASK,
            sigmask(SIGUSR2) | sigmask(SIGKILL),
        );
        mem.write(frame_addr, &buf).unwrap();

        assert_eq!(restore(&mut state, &mut cpu, &mem), Ok(()));
        for (index, value) in cpu.x.iter().enumerate() {
            assert_eq!(*value, 0xabc0 + index as u64);
        }
        assert_eq!(cpu.sp, sp - 0x1000);
        assert_eq!(cpu.pc, 0x50_0000);
        assert_eq!(cpu.nzcv, 0x7000_0000);
        assert_eq!(cpu.fpsr, 0x1f);
        assert_eq!(cpu.fpcr, 0x00c0_0000);
        assert_eq!(state.mask, sigmask(SIGUSR2), "SIGKILL can never be blocked");
    }

    #[test]
    fn sigreturn_rejects_corrupt_frames() {
        let (mut mem, _, sp) = space();
        let mut state = handler_state(SIGUSR1, 0);
        let mut cpu = cpu_at(sp);

        cpu.sp = 0x1_0000_0000_0000;
        assert_eq!(
            restore(&mut state, &mut cpu, &mem),
            Err(FrameError::Unmapped)
        );

        let mut cpu = cpu_at(sp);
        let info = SigInfo::user(SIGUSR1, 42, 1000);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, false),
            Delivery::Handled
        );
        let frame_addr = cpu.sp;

        let mut buf = frame_of(&mem, frame_addr);
        put_u32(&mut buf, frame::FPSIMD_MAGIC, 0);
        mem.write(frame_addr, &buf).unwrap();
        assert_eq!(
            restore(&mut state, &mut cpu, &mem),
            Err(FrameError::MissingFpsimd)
        );

        let mut buf = frame_of(&mem, frame_addr);
        put_u32(&mut buf, frame::FPSIMD_MAGIC, FPSIMD_MAGIC);
        put_u64(&mut buf, frame::SC_PSTATE, 0x1);
        mem.write(frame_addr, &buf).unwrap();
        assert_eq!(
            restore(&mut state, &mut cpu, &mem),
            Err(FrameError::BadPstate)
        );
    }

    #[test]
    fn pending_signals_coalesce_and_deliver_lowest_first() {
        let mut state = SignalState::new();
        state.queue(SigInfo::user(SIGUSR2, 1, 0));
        state.queue(SigInfo::user(SIGUSR1, 1, 0));
        state.queue(SigInfo::user(SIGUSR1, 2, 0));
        assert_eq!(state.pending_mask(), sigmask(SIGUSR1) | sigmask(SIGUSR2));
        assert_eq!(state.take_deliverable().unwrap().signo, SIGUSR1);
        assert_eq!(
            state.take_deliverable().unwrap().signo,
            SIGUSR2,
            "the queued duplicate coalesced"
        );
        assert!(state.take_deliverable().is_none());

        state.set_mask(sigmask(SIGUSR1));
        state.queue(SigInfo::user(SIGUSR1, 1, 0));
        assert!(state.take_deliverable().is_none());
        state.set_mask(0);
        assert_eq!(state.take_deliverable().unwrap().signo, SIGUSR1);
    }

    #[test]
    fn a_ptrace_delivery_skips_job_control_signals_and_blocked_ones() {
        let mut state = SignalState::new();
        state.queue(SigInfo::user(SIGSTOP, 1, 0));
        state.queue(SigInfo::user(SIGUSR1, 1, 0));
        state.queue(SigInfo::user(SIGUSR2, 1, 0));
        // SIGSTOP stays queued for the job-control path; the lowest ordinary signal wins.
        assert_eq!(
            state
                .take_deliverable_except(&[SIGKILL, SIGSTOP])
                .unwrap()
                .signo,
            SIGUSR1
        );
        assert!(state.is_pending(SIGSTOP));
        state.set_mask(sigmask(SIGUSR2));
        assert!(state.take_deliverable_except(&[SIGSTOP]).is_none());
        state.set_mask(0);
        assert_eq!(state.take_deliverable_except(&[]).unwrap().signo, SIGUSR2);
        assert_eq!(state.take_deliverable_except(&[]).unwrap().signo, SIGSTOP);
    }

    #[test]
    fn real_timer_semantics() {
        let mut state = SignalState::new();
        state.arm_timer(1_000, 5_000, 0);
        assert_eq!(state.timer_remaining(1_000), Some((5_000, 0)));
        assert!(!state.expire_timer(5_999));
        assert!(!state.is_pending(SIGALRM));
        assert!(state.expire_timer(6_000));
        let info = state.take_deliverable().unwrap();
        assert_eq!(info.signo, SIGALRM);
        assert_eq!(info.code, SI_KERNEL);
        assert!(state.timer.is_none(), "a zero interval disarms the timer");

        state.arm_timer(0, 1_000, 2_000);
        assert!(state.expire_timer(1_000));
        assert_eq!(state.timer.unwrap().next_ns, 3_000);
        state.arm_timer(0, 0, 0);
        assert!(state.timer.is_none());
    }

    #[test]
    fn a_frame_that_cannot_be_written_is_reported_as_faulted() {
        let (mut mem, base, _) = space();
        let mut state = handler_state(SIGSEGV, 0);
        let mut cpu = cpu_at(base - 8);
        let info = SigInfo::fault(SIGSEGV, SEGV_MAPERR, 0);
        assert_eq!(
            deliver(&mut state, &mut cpu, &mut mem, info, true),
            Delivery::Faulted,
            "the frame would start below the only mapping"
        );
    }
}
