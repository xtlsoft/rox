//! Classic-BPF seccomp filters.
//!
//! Linux's filter mode evaluates a user-supplied classic BPF program for every system call.
//! The program reads a [`SeccompData`] record (syscall number, architecture, instruction
//! pointer and the six arguments) and returns a 32-bit action. Filters stack: installing a
//! second filter leaves the first in place, every filter runs on each call, and the numerically
//! lowest action wins (so `KILL_PROCESS` beats a newer, more permissive filter).
//!
//! This module owns the architecture-independent parts: validation of the classic BPF subset
//! the kernel accepts for seccomp, the interpreter, the action precedence rules, and the
//! [`SeccompState`] a guest process carries. [`crate::syscall`] owns the ABI entry points
//! (`prctl(PR_SET_SECCOMP)`, `prctl(PR_GET_SECCOMP)` and `seccomp(2)`) and maps a [`Gate`] to
//! the emulated process or thread exit, an errno, or a forced `SIGSYS`.
//!
//! # Contained threading
//!
//! Every guest thread of a rox process lives in one host process, and the syscall layer keeps
//! one [`SeccompState`] for it. A filter therefore applies to all guest threads at once instead
//! of only to the thread that installed it. That is exactly the state
//! `SECCOMP_FILTER_FLAG_TSYNC` asks for, so `TSYNC` is accepted and always finds the contained
//! threads synchronized; a plain `SECCOMP_SET_MODE_FILTER` is process-wide as well. KILL_THREAD
//! still ends only the calling guest thread.
//!
//! The state is inherited across `fork` (a copied [`SeccompState`]) and preserved across
//! `execve` (`PR_SET_NO_NEW_PRIVS` and the filter chain are not reset by an exec), matching the
//! kernel. Alternate dispatchers that intercept process-level syscalls themselves must call
//! [`crate::syscall::Syscalls::seccomp_gate`] before handling them; the T0 runner does.

use crate::host;

/// Secure computing mode: disabled.
pub const SECCOMP_MODE_DISABLED: u8 = 0;
/// Secure computing mode: the fixed strict whitelist.
pub const SECCOMP_MODE_STRICT: u8 = 1;
/// Secure computing mode: the installed classic-BPF filter chain.
pub const SECCOMP_MODE_FILTER: u8 = 2;

/// `seccomp(2)` operation: enable strict mode.
pub const SECCOMP_SET_MODE_STRICT: u32 = 0;
/// `seccomp(2)` operation: install a filter.
pub const SECCOMP_SET_MODE_FILTER: u32 = 1;
/// `seccomp(2)` operation: report whether an action is supported.
pub const SECCOMP_GET_ACTION_AVAIL: u32 = 2;
/// `seccomp(2)` operation: report the fixed user-notification structure sizes.
pub const SECCOMP_GET_NOTIF_SIZES: u32 = 3;

/// Synchronize the filter across every thread of the process.
pub const SECCOMP_FILTER_FLAG_TSYNC: u32 = 1 << 0;
/// Log every non-allow action of the filter.
pub const SECCOMP_FILTER_FLAG_LOG: u32 = 1 << 1;
/// Allow speculative execution past a filtered syscall.
pub const SECCOMP_FILTER_FLAG_SPEC_ALLOW: u32 = 1 << 2;
/// Install a user-notification listener (not supported here).
pub const SECCOMP_FILTER_FLAG_NEW_LISTENER: u32 = 1 << 3;
/// `TSYNC` variant: report an exited thread as `ESRCH`.
pub const SECCOMP_FILTER_FLAG_TSYNC_ESRCH: u32 = 1 << 4;
/// Make a notification receive killable (not supported here).
pub const SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV: u32 = 1 << 5;

/// Action: kill the whole process with `SIGSYS`.
pub const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
/// Action: kill the calling thread with `SIGSYS`.
pub const SECCOMP_RET_KILL_THREAD: u32 = 0x0000_0000;
/// Action: deliver a forced `SIGSYS` without running the syscall.
pub const SECCOMP_RET_TRAP: u32 = 0x0003_0000;
/// Action: return this value as an errno (clamped to `MAX_ERRNO`).
pub const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
/// Action: hand the syscall to a user-notification listener.
pub const SECCOMP_RET_USER_NOTIF: u32 = 0x7fc0_0000;
/// Action: hand the syscall to a ptrace tracer.
pub const SECCOMP_RET_TRACE: u32 = 0x7ff0_0000;
/// Action: log the syscall and allow it.
pub const SECCOMP_RET_LOG: u32 = 0x7ffc_0000;
/// Action: allow the syscall.
pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

/// The action field of a filter return value.
pub const SECCOMP_RET_ACTION_FULL: u32 = 0xffff_0000;
/// The data field of a filter return value.
pub const SECCOMP_RET_DATA: u32 = 0x0000_ffff;

/// `AUDIT_ARCH_AARCH64` as reported in `seccomp_data.arch`.
pub const AUDIT_ARCH_AARCH64: u32 = 0xc000_00b7;
/// `sizeof(struct seccomp_data)`.
pub const SECCOMP_DATA_SIZE: usize = 64;
/// `BPF_MAXINSNS`: the largest single filter program.
pub const SECCOMP_MAX_INSNS: usize = 4096;
/// `MAX_INSNS_PER_PATH`: the largest filter chain a process may build.
pub const SECCOMP_MAX_INSNS_PER_PATH: usize = 32768;
/// `sizeof(struct seccomp_notif)`.
pub const SECCOMP_NOTIF_SIZE: u16 = 80;
/// `sizeof(struct seccomp_notif_resp)`.
pub const SECCOMP_NOTIF_RESP_SIZE: u16 = 24;
/// `sizeof(struct seccomp_data)` as a user-notification size.
pub const SECCOMP_NOTIF_DATA_SIZE: u16 = 64;
/// `MAX_ERRNO`: `SECCOMP_RET_ERRNO` data is clamped to this value.
pub const SECCOMP_MAX_ERRNO: i32 = 4095;
/// `SYS_SECCOMP`, the `si_code` of a seccomp `SIGSYS`.
pub const SYS_SECCOMP: i32 = 1;

/// One classic-BPF instruction (`struct sock_filter`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SockFilter {
    /// Instruction opcode.
    pub code: u16,
    /// Jump offset when the condition is true.
    pub jt: u8,
    /// Jump offset when the condition is false.
    pub jf: u8,
    /// Immediate or memory-index field.
    pub k: u32,
}

/// The program input (`struct seccomp_data`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeccompData {
    /// Syscall number.
    pub nr: i32,
    /// `AUDIT_ARCH_*` of the calling ABI.
    pub arch: u32,
    /// Instruction pointer at the `svc`.
    pub instruction_pointer: u64,
    /// The six syscall arguments.
    pub args: [u64; 6],
}

impl SeccompData {
    /// Build the record for one syscall on the arm64 ABI.
    pub fn aarch64(number: u64, args: [u64; 6], instruction_pointer: u64) -> Self {
        SeccompData {
            nr: number as i32,
            arch: AUDIT_ARCH_AARCH64,
            instruction_pointer,
            args,
        }
    }

    /// Serialize to the kernel's 64-byte little-endian layout.
    fn to_bytes(self) -> [u8; SECCOMP_DATA_SIZE] {
        let mut out = [0u8; SECCOMP_DATA_SIZE];
        out[0..4].copy_from_slice(&self.nr.to_le_bytes());
        out[4..8].copy_from_slice(&self.arch.to_le_bytes());
        out[8..16].copy_from_slice(&self.instruction_pointer.to_le_bytes());
        for (index, arg) in self.args.iter().enumerate() {
            let at = 16 + index * 8;
            out[at..at + 8].copy_from_slice(&arg.to_le_bytes());
        }
        out
    }
}

/// The action a filter chain selected for one syscall.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    /// Run the syscall.
    Allow,
    /// Do not run it; return this errno.
    Errno(i32),
    /// Do not run it; deliver a forced `SIGSYS`.
    Trap,
    /// Hand the call to a tracer (SECCOMP_RET_TRACE) with the filter's 16-bit data word; a
    /// dispatcher with no matching tracer returns ENOSYS.
    Trace(i32),
    /// Kill the calling thread with `SIGSYS`.
    KillThread,
    /// Kill the whole process with `SIGSYS`.
    KillProcess,
}

/// The outcome of [`SeccompState`]'s pre-syscall check.
///
/// Unlike [`Decision`], this carries the signal number for the kill variants (strict mode kills
/// with `SIGKILL`, filters kill with `SIGSYS`) and is what a dispatcher has to act on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gate {
    /// No restriction; dispatch the syscall.
    Allow,
    /// Return this errno without dispatching.
    Errno(i32),
    /// A forced `SIGSYS` has been queued; do not dispatch.
    Trap,
    /// `SECCOMP_RET_TRACE` fired with this data word; a tracer may report a
    /// `PTRACE_EVENT_SECCOMP` stop. Without one the call reports `ENOSYS`.
    Trace(i32),
    /// End the calling thread with this signal.
    KillThread(i32),
    /// End the whole process with this signal.
    KillProcess(i32),
}

/// One validated classic-BPF filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filter {
    insns: Vec<SockFilter>,
    /// Whether `SECCOMP_FILTER_FLAG_LOG` asked for every non-allow action to be logged.
    log: bool,
}

impl Filter {
    /// Validate a program and build a filter.
    ///
    /// This reproduces the kernel's `bpf_check_classic`/`seccomp_check_filter` subset: only the
    /// instructions seccomp accepts, only whole-word absolute loads inside `seccomp_data`, only
    /// forward jumps inside the program, and only a scratch-store range that exists. Any other
    /// program reports `EINVAL`.
    pub fn new(insns: Vec<SockFilter>) -> Result<Self, i32> {
        validate(&insns)?;
        Ok(Filter { insns, log: false })
    }

    /// The instructions of the filter.
    pub fn insns(&self) -> &[SockFilter] {
        &self.insns
    }

    /// The number of instructions.
    pub fn len(&self) -> usize {
        self.insns.len()
    }

    /// Whether the filter is empty (never, after [`Filter::new`]).
    pub fn is_empty(&self) -> bool {
        self.insns.is_empty()
    }

    /// Run the program over one syscall record and return its raw action word.
    pub fn run(&self, data: &SeccompData) -> u32 {
        // Classic BPF works on 32-bit words. Only whole-word absolute loads are accepted
        // (validated above), so serializing once is enough for the whole run.
        let bytes = data.to_bytes();
        let mut a: u32 = 0;
        let mut x: u32 = 0;
        let mut scratch = [0u32; 16];
        let mut pc: usize = 0;
        loop {
            let Some(insn) = self.insns.get(pc) else {
                // Validated programs cannot fall off the end; a future caller that builds one
                // anyway gets the least-permissive action rather than a silent allow.
                return SECCOMP_RET_KILL_PROCESS;
            };
            let code = insn.code;
            match code {
                // LD/LDX immediate and length.
                0x00 => a = insn.k,
                0x80 => a = SECCOMP_DATA_SIZE as u32,
                0x01 => x = insn.k,
                0x81 => x = SECCOMP_DATA_SIZE as u32,
                // LD | W | ABS: a whole word of the little-endian seccomp_data.
                0x20 => a = word_at(&bytes, insn.k),
                // Scratch stores (no load form is accepted, matching seccomp_check_filter).
                0x02 => {
                    if let Some(slot) = scratch.get_mut(insn.k as usize) {
                        *slot = a;
                    }
                }
                0x03 => {
                    if let Some(slot) = scratch.get_mut(insn.k as usize) {
                        *slot = x;
                    }
                }
                // MISC.
                0x07 => x = a,
                0x87 => a = x,
                // RET.
                0x06 => return insn.k,
                0x16 => return a,
                // ALU, immediate source.
                0x04 => a = a.wrapping_add(insn.k),
                0x14 => a = a.wrapping_sub(insn.k),
                0x24 => a = a.wrapping_mul(insn.k),
                0x34 => {
                    if insn.k == 0 {
                        return 0;
                    }
                    a /= insn.k;
                }
                0x44 => a |= insn.k,
                0x54 => a &= insn.k,
                0x64 => a <<= insn.k & 31,
                0x74 => a >>= insn.k & 31,
                0xa4 => a ^= insn.k,
                0x84 => a = a.wrapping_neg(),
                // ALU, X source.
                0x0c => a = a.wrapping_add(x),
                0x1c => a = a.wrapping_sub(x),
                0x2c => a = a.wrapping_mul(x),
                0x3c => {
                    if x == 0 {
                        return 0;
                    }
                    a /= x;
                }
                0x4c => a |= x,
                0x5c => a &= x,
                0x6c => a <<= x & 31,
                0x7c => a >>= x & 31,
                0xac => a ^= x,
                // JMP.
                0x05 => {
                    pc += 1 + insn.k as usize;
                    continue;
                }
                0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d | 0x45 | 0x4d => {
                    let right = if code & 0x08 != 0 { x } else { insn.k };
                    let taken = match code & 0xf0 {
                        0x10 => a == right,
                        0x20 => a > right,
                        0x30 => a >= right,
                        0x40 => a & right != 0,
                        _ => false,
                    };
                    pc += 1 + if taken { insn.jt } else { insn.jf } as usize;
                    continue;
                }
                _ => return SECCOMP_RET_KILL_PROCESS,
            }
            pc += 1;
        }
    }
}

fn word_at(bytes: &[u8; SECCOMP_DATA_SIZE], offset: u32) -> u32 {
    let at = offset as usize;
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Validate the classic BPF subset seccomp accepts.
fn validate(insns: &[SockFilter]) -> Result<(), i32> {
    let flen = insns.len();
    if flen == 0 || flen > SECCOMP_MAX_INSNS {
        return Err(host::EINVAL);
    }
    // bpf_check_classic: the final instruction must be a return.
    if insns[flen - 1].code & 0x07 != 0x06 {
        return Err(host::EINVAL);
    }
    for (pc, insn) in insns.iter().enumerate() {
        let code = insn.code;
        match code {
            // seccomp_check_filter: LD W ABS becomes a context load and must be a whole word
            // inside seccomp_data.
            0x20 => {
                if insn.k as usize >= SECCOMP_DATA_SIZE || insn.k & 3 != 0 {
                    return Err(host::EINVAL);
                }
            }
            // LD W LEN and LDX W LEN load sizeof(seccomp_data).
            0x80 | 0x81 => {}
            // Immediate loads and the two register moves.
            0x00 | 0x01 | 0x07 | 0x87 => {}
            // Returns by immediate or accumulator.
            0x06 | 0x16 => {}
            // Scratch stores are accepted, but their index must exist.
            0x02 | 0x03 => {
                if insn.k >= 16 {
                    return Err(host::EINVAL);
                }
            }
            // ALU without a division by an immediate zero.
            0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x3c | 0x44 | 0x4c | 0x54 | 0x5c | 0x64
            | 0x6c | 0x74 | 0x7c | 0x84 | 0xa4 | 0xac => {}
            0x34 => {
                if insn.k == 0 {
                    return Err(host::EINVAL);
                }
            }
            // Jumps must stay inside the program (a target is never the end).
            0x05 => {
                if pc + insn.k as usize + 1 >= flen {
                    return Err(host::EINVAL);
                }
            }
            0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d | 0x45 | 0x4d => {
                if pc + insn.jt as usize + 1 >= flen || pc + insn.jf as usize + 1 >= flen {
                    return Err(host::EINVAL);
                }
            }
            // Everything else, including MOD, indirect loads, byte/halfword loads and LDX ABS,
            // is outside the seccomp subset.
            _ => return Err(host::EINVAL),
        }
    }
    Ok(())
}

/// The filtered action field, compared as a signed value so `KILL_PROCESS` sorts lowest.
const fn action_only(ret: u32) -> i32 {
    (ret & SECCOMP_RET_ACTION_FULL) as i32
}

/// Whether `seccomp(SECCOMP_GET_ACTION_AVAIL)` reports this exact action as available.
///
/// The kernel compares the whole action word, so any `SECCOMP_RET_DATA` bits make the query
/// report `EOPNOTSUPP`.
pub fn action_available(action: u32) -> bool {
    matches!(
        action,
        SECCOMP_RET_KILL_PROCESS
            | SECCOMP_RET_KILL_THREAD
            | SECCOMP_RET_TRAP
            | SECCOMP_RET_ERRNO
            | SECCOMP_RET_USER_NOTIF
            | SECCOMP_RET_TRACE
            | SECCOMP_RET_LOG
            | SECCOMP_RET_ALLOW
    )
}

/// Whether strict mode permits `number`.
///
/// The kernel's strict whitelist is `read`, `write`, `_exit` and `rt_sigreturn`; `exit_group` is
/// deliberately absent, so a glibc `_exit` that uses it dies with `SIGKILL` exactly as on the
/// host.
pub const fn strict_allows(number: u64) -> bool {
    matches!(
        number,
        crate::syscall::nr::READ
            | crate::syscall::nr::WRITE
            | crate::syscall::nr::EXIT
            | crate::syscall::nr::RT_SIGRETURN
    )
}

/// The seccomp state of one guest process.
#[derive(Clone, Debug, Default)]
pub struct SeccompState {
    mode: u8,
    no_new_privs: bool,
    filters: Vec<Filter>,
    instructions: usize,
    log_count: u64,
}

impl SeccompState {
    /// A process with seccomp disabled and no filters.
    pub fn new() -> Self {
        SeccompState::default()
    }

    /// The current `SECCOMP_MODE_*`.
    pub fn mode(&self) -> u8 {
        self.mode
    }

    /// Whether `PR_SET_NO_NEW_PRIVS` was set; it can never be cleared.
    pub fn no_new_privs(&self) -> bool {
        self.no_new_privs
    }

    /// Number of installed filters.
    pub fn filter_count(&self) -> usize {
        self.filters.len()
    }

    /// Total instructions across the filter chain.
    pub fn instruction_count(&self) -> usize {
        self.instructions
    }

    /// Number of syscalls logged by a `SECCOMP_RET_LOG` action or a filter installed with
    /// `SECCOMP_FILTER_FLAG_LOG`.
    pub fn log_count(&self) -> u64 {
        self.log_count
    }

    /// `prctl(PR_SET_NO_NEW_PRIVS, ...)`.
    ///
    /// A nonzero value sets the flag permanently; zero is a successful no-op. Any nonzero
    /// trailing argument is rejected, as in the kernel. The flag survives `fork` and `execve`.
    pub fn set_no_new_privs(
        &mut self,
        value: u64,
        arg2: u64,
        arg3: u64,
        arg4: u64,
    ) -> Result<(), i32> {
        if arg2 != 0 || arg3 != 0 || arg4 != 0 {
            return Err(host::EINVAL);
        }
        if value != 0 {
            self.no_new_privs = true;
        }
        Ok(())
    }

    /// Enter strict mode.
    ///
    /// Strict mode may only be selected while seccomp is disabled: a process that already has
    /// a filter cannot downgrade to the fixed whitelist.
    pub fn set_strict(&mut self) -> Result<(), i32> {
        if self.mode != SECCOMP_MODE_DISABLED {
            return Err(host::EINVAL);
        }
        self.mode = SECCOMP_MODE_STRICT;
        Ok(())
    }

    /// Append a filter to the chain and switch to filter mode.
    ///
    /// The newest filter is evaluated first, but every filter runs on every syscall and the
    /// numerically lowest action wins. The chain is capped at
    /// [`SECCOMP_MAX_INSNS_PER_PATH`] instructions.
    pub fn install(&mut self, filter: Filter, log: bool) -> Result<(), i32> {
        if self.mode == SECCOMP_MODE_STRICT {
            return Err(host::EINVAL);
        }
        if self.instructions + filter.len() > SECCOMP_MAX_INSNS_PER_PATH {
            return Err(host::ENOMEM);
        }
        self.instructions += filter.len();
        self.filters.push(Filter { log, ..filter });
        self.mode = SECCOMP_MODE_FILTER;
        Ok(())
    }

    /// Evaluate the chain for one syscall.
    ///
    /// `RET_ERRNO` data is clamped to `MAX_ERRNO`, `RET_TRACE` reports `ENOSYS` because no
    /// tracer is attached, and `RET_USER_NOTIF` reports `ENOSYS` because no listener can be
    /// installed here. Unknown actions are treated like `KILL_PROCESS`, matching the kernel's
    /// default arm.
    pub fn check(&mut self, data: &SeccompData) -> Decision {
        if self.mode != SECCOMP_MODE_FILTER {
            return Decision::Allow;
        }
        let mut best = SECCOMP_RET_ALLOW;
        let mut best_logged = false;
        for filter in self.filters.iter().rev() {
            let ret = filter.run(data);
            if action_only(ret) < action_only(best) {
                best = ret;
                best_logged = filter.log;
            }
        }
        let action = best & SECCOMP_RET_ACTION_FULL;
        let data = (best & SECCOMP_RET_DATA) as i32;
        if best_logged || action == SECCOMP_RET_LOG {
            self.log_count += 1;
        }
        match action {
            SECCOMP_RET_ALLOW => Decision::Allow,
            SECCOMP_RET_LOG => Decision::Allow,
            SECCOMP_RET_ERRNO => Decision::Errno(data.min(SECCOMP_MAX_ERRNO)),
            SECCOMP_RET_TRAP => Decision::Trap,
            SECCOMP_RET_TRACE => Decision::Trace(data),
            SECCOMP_RET_USER_NOTIF => Decision::Errno(host::ENOSYS),
            SECCOMP_RET_KILL_THREAD => Decision::KillThread,
            // `KILL_PROCESS`, and any action word the kernel does not know.
            _ => Decision::KillProcess,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ins(code: u16, k: u32) -> SockFilter {
        SockFilter {
            code,
            jt: 0,
            jf: 0,
            k,
        }
    }

    fn jump(code: u16, k: u32, jt: u8, jf: u8) -> SockFilter {
        SockFilter { code, jt, jf, k }
    }

    /// LD nr; JEQ target ? RET action : RET ALLOW
    fn match_nr(target: u32, action: u32) -> Filter {
        Filter::new(vec![
            ins(0x20, 0),
            jump(0x15, target, 0, 1),
            ins(0x06, action),
            ins(0x06, SECCOMP_RET_ALLOW),
        ])
        .unwrap()
    }

    fn data(nr: i32) -> SeccompData {
        SeccompData::aarch64(nr as u64, [0; 6], 0x1000)
    }

    fn assert_invalid(insns: Vec<SockFilter>) {
        assert_eq!(
            Filter::new(insns).unwrap_err(),
            crate::host::EINVAL,
            "program should be rejected"
        );
    }

    #[test]
    fn validates_the_minimal_allow_program() {
        for program in [
            vec![ins(0x06, SECCOMP_RET_ALLOW)],
            vec![ins(0x20, 0), ins(0x06, SECCOMP_RET_ALLOW)],
            vec![
                ins(0x20, 0),
                jump(0x15, 39, 0, 1),
                ins(0x06, SECCOMP_RET_ERRNO | 1),
                ins(0x06, SECCOMP_RET_ALLOW),
            ],
        ] {
            assert!(Filter::new(program).is_ok());
        }
    }

    #[test]
    fn rejects_the_instructions_outside_the_seccomp_subset() {
        // Empty and oversized programs.
        assert_invalid(Vec::new());
        assert_invalid(vec![ins(0x06, SECCOMP_RET_ALLOW); SECCOMP_MAX_INSNS + 1]);
        // The last instruction must be a return.
        assert_invalid(vec![ins(0x00, 0)]);
        // Absolute loads must be a whole word inside seccomp_data.
        assert_invalid(vec![ins(0x20, 3), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![ins(0x20, 64), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![ins(0x21, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![ins(0x08, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![ins(0x40, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        // Scratch loads, MOD, indirect loads and a return from X are not accepted.
        assert_invalid(vec![ins(0x60, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![ins(0x61, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![ins(0x94, 1), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![ins(0x0e, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        // A scratch store outside the 16-word array.
        assert_invalid(vec![ins(0x02, 16), ins(0x06, SECCOMP_RET_ALLOW)]);
        // A division by an immediate zero is rejected at load time.
        assert_invalid(vec![ins(0x34, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        // A jump may not land on the end of the program, and JA is always forward.
        assert_invalid(vec![jump(0x15, 0, 1, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
        assert_invalid(vec![jump(0x05, 1, 0, 0), ins(0x06, SECCOMP_RET_ALLOW)]);
    }

    #[test]
    fn accepts_the_instructions_the_host_kernel_accepts() {
        // ST/STX scratch stores are allowed by seccomp_check_filter even though no load form is.
        for code in [0x02, 0x03] {
            assert!(Filter::new(vec![ins(code, 0), ins(0x06, SECCOMP_RET_ALLOW)]).is_ok());
        }
        // LD/LDX LEN, LDX IMM and the two MISC moves.
        for code in [0x80, 0x81, 0x01, 0x07, 0x87, 0x84] {
            assert!(Filter::new(vec![ins(code, 0), ins(0x06, SECCOMP_RET_ALLOW)]).is_ok());
        }
        // A non-jump instruction's jt/jf bytes are ignored by bpf_check_classic.
        let mut store = ins(0x00, 0);
        store.jt = 7;
        store.jf = 9;
        assert!(Filter::new(vec![store, ins(0x06, SECCOMP_RET_ALLOW)]).is_ok());
        // A division by X is a runtime check, so it loads.
        assert!(Filter::new(vec![ins(0x3c, 0), ins(0x06, SECCOMP_RET_ALLOW)]).is_ok());
    }

    #[test]
    fn errno_and_allow_actions_follow_the_syscall_number() {
        let mut state = SeccompState::new();
        state
            .install(match_nr(39, SECCOMP_RET_ERRNO | 77), false)
            .unwrap();
        assert_eq!(state.mode(), SECCOMP_MODE_FILTER);
        assert_eq!(state.check(&data(39)), Decision::Errno(77));
        assert_eq!(state.check(&data(63)), Decision::Allow);
    }

    #[test]
    fn errno_data_is_clamped_and_zero_returns_zero() {
        let mut state = SeccompState::new();
        state
            .install(match_nr(1, SECCOMP_RET_ERRNO | 0xffff), false)
            .unwrap();
        assert_eq!(state.check(&data(1)), Decision::Errno(SECCOMP_MAX_ERRNO));
        let mut zero = SeccompState::new();
        zero.install(match_nr(1, SECCOMP_RET_ERRNO), false).unwrap();
        assert_eq!(zero.check(&data(1)), Decision::Errno(0));
    }

    #[test]
    fn every_filter_runs_and_the_lowest_action_wins() {
        let mut state = SeccompState::new();
        // Older filter says ERRNO 7 for getpid.
        state
            .install(match_nr(39, SECCOMP_RET_ERRNO | 7), false)
            .unwrap();
        // A newer, more permissive filter cannot override it.
        state
            .install(match_nr(39, SECCOMP_RET_ALLOW), false)
            .unwrap();
        assert_eq!(state.check(&data(39)), Decision::Errno(7));
        // A newer kill does override the errno: KILL_PROCESS sorts below ERRNO.
        state
            .install(match_nr(39, SECCOMP_RET_KILL_PROCESS), false)
            .unwrap();
        assert_eq!(state.check(&data(39)), Decision::KillProcess);
        // KILL_THREAD (0) is above KILL_PROCESS but below TRAP/ERRNO.
        let mut thread = SeccompState::new();
        thread
            .install(match_nr(39, SECCOMP_RET_KILL_THREAD), false)
            .unwrap();
        assert_eq!(thread.check(&data(39)), Decision::KillThread);
    }

    #[test]
    fn trap_trace_log_and_unknown_actions_map_to_the_interface() {
        let mut trap = SeccompState::new();
        trap.install(match_nr(1, SECCOMP_RET_TRAP), false).unwrap();
        assert_eq!(trap.check(&data(1)), Decision::Trap);
        let mut trace = SeccompState::new();
        trace
            .install(match_nr(1, SECCOMP_RET_TRACE | 0x42), false)
            .unwrap();
        assert_eq!(trace.check(&data(1)), Decision::Trace(0x42));
        let mut log = SeccompState::new();
        log.install(match_nr(1, SECCOMP_RET_LOG), false).unwrap();
        assert_eq!(log.check(&data(1)), Decision::Allow);
        assert_eq!(log.log_count(), 1);
        let mut unknown = SeccompState::new();
        unknown.install(match_nr(1, 0x1234_0000), false).unwrap();
        assert_eq!(unknown.check(&data(1)), Decision::KillProcess);
        let mut notif = SeccompState::new();
        notif
            .install(match_nr(1, SECCOMP_RET_USER_NOTIF), false)
            .unwrap();
        assert_eq!(notif.check(&data(1)), Decision::Errno(crate::host::ENOSYS));
    }

    #[test]
    fn the_log_flag_counts_non_allow_actions() {
        let mut state = SeccompState::new();
        state
            .install(match_nr(1, SECCOMP_RET_ERRNO | 2), true)
            .unwrap();
        assert_eq!(state.check(&data(1)), Decision::Errno(2));
        assert_eq!(state.log_count(), 1);
        // An allowed syscall does not produce a record.
        assert_eq!(state.check(&data(2)), Decision::Allow);
        assert_eq!(state.log_count(), 1);
    }

    #[test]
    fn strict_and_filter_modes_cannot_be_exchanged() {
        let mut strict = SeccompState::new();
        assert!(strict.set_strict().is_ok());
        assert_eq!(strict.mode(), SECCOMP_MODE_STRICT);
        assert_eq!(strict.set_strict().unwrap_err(), crate::host::EINVAL);
        assert_eq!(
            strict
                .install(
                    Filter::new(vec![ins(0x06, SECCOMP_RET_ALLOW)]).unwrap(),
                    false
                )
                .unwrap_err(),
            crate::host::EINVAL
        );
        assert_eq!(strict.check(&data(1)), Decision::Allow);

        let mut filter = SeccompState::new();
        filter
            .install(
                Filter::new(vec![ins(0x06, SECCOMP_RET_ALLOW)]).unwrap(),
                false,
            )
            .unwrap();
        assert_eq!(filter.set_strict().unwrap_err(), crate::host::EINVAL);
    }

    #[test]
    fn no_new_privs_sticks_and_validates_its_arguments() {
        let mut state = SeccompState::new();
        assert!(!state.no_new_privs());
        assert!(state.set_no_new_privs(0, 0, 0, 0).is_ok());
        assert!(!state.no_new_privs());
        assert_eq!(
            state.set_no_new_privs(1, 1, 0, 0).unwrap_err(),
            crate::host::EINVAL
        );
        assert!(state.set_no_new_privs(1, 0, 0, 0).is_ok());
        assert!(state.no_new_privs());
        // There is no way to clear it.
        assert!(state.set_no_new_privs(0, 0, 0, 0).is_ok());
        assert!(state.no_new_privs());
    }

    #[test]
    fn the_chain_is_capped_at_max_insns_per_path() {
        let mut program = vec![ins(0x00, 0); SECCOMP_MAX_INSNS - 1];
        program.push(ins(0x06, SECCOMP_RET_ALLOW));
        let filter = Filter::new(program).unwrap();
        let mut state = SeccompState::new();
        for _ in 0..8 {
            state.install(filter.clone(), false).unwrap();
        }
        assert_eq!(state.instruction_count(), SECCOMP_MAX_INSNS_PER_PATH);
        assert_eq!(
            state.install(filter, false).unwrap_err(),
            crate::host::ENOMEM
        );
    }

    #[test]
    fn the_interpreter_reads_arguments_arch_and_instruction_pointer() {
        // if arch != AUDIT_ARCH_AARCH64 -> KILL_THREAD; if arg0 == 42 -> ERRNO 5; else ALLOW.
        let program = vec![
            ins(0x20, 4),                         // A = arch
            jump(0x15, AUDIT_ARCH_AARCH64, 1, 0), // if equal skip the kill
            ins(0x06, SECCOMP_RET_KILL_THREAD),
            ins(0x20, 16), // A = args[0] low word
            jump(0x15, 42, 0, 1),
            ins(0x06, SECCOMP_RET_ERRNO | 5),
            ins(0x06, SECCOMP_RET_ALLOW),
        ];
        let filter = Filter::new(program).unwrap();
        let mut state = SeccompState::new();
        state.install(filter, false).unwrap();
        let mut record = SeccompData::aarch64(1, [42, 0, 0, 0, 0, 0], 0x2000);
        assert_eq!(state.check(&record), Decision::Errno(5));
        record.args[0] = 41;
        assert_eq!(state.check(&record), Decision::Allow);
        record.arch = 0;
        assert_eq!(state.check(&record), Decision::KillThread);
    }

    #[test]
    fn the_interpreter_implements_the_classic_alu_and_jump_forms() {
        // A = 1; A += 2; X = A; A -= X; if A == 0 -> ALLOW; KILL_THREAD.
        let program = vec![
            ins(0x00, 1),
            ins(0x04, 2),
            ins(0x07, 0), // TAX
            ins(0x1c, 0), // SUB X
            jump(0x15, 0, 1, 0),
            ins(0x06, SECCOMP_RET_KILL_THREAD),
            ins(0x06, SECCOMP_RET_ALLOW),
        ];
        assert_eq!(
            Filter::new(program).unwrap().run(&data(1)),
            SECCOMP_RET_ALLOW
        );
        // LD W LEN is sizeof(seccomp_data), and LDX/TXA round-trips.
        let length = vec![
            ins(0x80, 0),
            ins(0x81, 0),
            ins(0x87, 0), // TXA
            jump(0x15, SECCOMP_DATA_SIZE as u32, 1, 0),
            ins(0x06, SECCOMP_RET_KILL_THREAD),
            ins(0x06, SECCOMP_RET_ALLOW),
        ];
        assert_eq!(
            Filter::new(length).unwrap().run(&data(1)),
            SECCOMP_RET_ALLOW
        );
        // Scratch stores are inert but must not disturb the accumulator.
        let stores = vec![
            ins(0x00, 9),
            ins(0x02, 0),
            ins(0x03, 1),
            jump(0x15, 9, 1, 0),
            ins(0x06, SECCOMP_RET_KILL_THREAD),
            ins(0x06, SECCOMP_RET_ALLOW),
        ];
        assert_eq!(
            Filter::new(stores).unwrap().run(&data(1)),
            SECCOMP_RET_ALLOW
        );
    }

    #[test]
    fn action_availability_compares_the_whole_word() {
        for action in [
            SECCOMP_RET_KILL_PROCESS,
            SECCOMP_RET_KILL_THREAD,
            SECCOMP_RET_TRAP,
            SECCOMP_RET_ERRNO,
            SECCOMP_RET_USER_NOTIF,
            SECCOMP_RET_TRACE,
            SECCOMP_RET_LOG,
            SECCOMP_RET_ALLOW,
        ] {
            assert!(action_available(action));
        }
        assert!(!action_available(0x1234_0000));
        assert!(!action_available(SECCOMP_RET_ERRNO | 1));
    }

    #[test]
    fn strict_mode_whitelist_matches_the_kernel() {
        assert!(strict_allows(crate::syscall::nr::READ));
        assert!(strict_allows(crate::syscall::nr::WRITE));
        assert!(strict_allows(crate::syscall::nr::EXIT));
        assert!(strict_allows(crate::syscall::nr::RT_SIGRETURN));
        assert!(!strict_allows(crate::syscall::nr::EXIT_GROUP));
        assert!(!strict_allows(crate::syscall::nr::PRCTL));
        assert!(!strict_allows(crate::syscall::nr::GETPID));
    }
}
