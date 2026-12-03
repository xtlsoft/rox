//! Traps and outcomes reported by the system loop.
//!
//! The interpreter's [`rox_interp::Trap`] is a user-mode contract (SVC is a syscall, HVC and
//! SMC are unsupported). System mode needs a different view: SVC/HVC/SMC are reported with
//! their immediate, WFI/WFE stop the vCPU, and memory faults keep the guest PC.

use core::fmt;

use rox_mem::MemError;

/// A reason execution stopped inside [`crate::ArmCpu::step`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SystemTrap {
    /// Guest `SVC #imm`.
    Svc {
        /// Address of the `SVC`.
        pc: u64,
        /// The 16-bit exception immediate.
        imm: u16,
    },
    /// Guest `HVC #imm`.
    Hvc {
        /// Address of the `HVC`.
        pc: u64,
        /// The 16-bit exception immediate.
        imm: u16,
    },
    /// Guest `SMC #imm`.
    Smc {
        /// Address of the `SMC`.
        pc: u64,
        /// The 16-bit exception immediate.
        imm: u16,
    },
    /// Guest `BRK #imm`.
    Breakpoint {
        /// Address of the `BRK`.
        pc: u64,
        /// The 16-bit comment immediate.
        imm: u16,
    },
    /// Guest `HLT`.
    Halt {
        /// Address of the `HLT`.
        pc: u64,
    },
    /// Guest `WFI`/`WFE`; there are no interrupts to wake it yet.
    Wait {
        /// Address of the wait instruction.
        pc: u64,
    },
    /// The decoder rejected the encoding.
    Undefined {
        /// Address of the instruction.
        pc: u64,
        /// The raw instruction word.
        word: u32,
    },
    /// T0 recognises the instruction but does not implement it.
    Unimplemented {
        /// Address of the instruction.
        pc: u64,
        /// The raw instruction word.
        word: u32,
    },
    /// A data or instruction access failed before a translation fault was synthesised.
    MemoryFault {
        /// Address of the faulting instruction.
        pc: u64,
        /// The memory error.
        error: MemError,
    },
    /// A stage-1 data access fault, reported as a synchronous Data Abort.
    DataAbort {
        /// Address of the faulting instruction.
        pc: u64,
        /// Faulting virtual address (`FAR_EL1`).
        far: u64,
        /// Synthesised `ESR_EL1`.
        esr: u32,
    },
    /// A stage-1 instruction fetch fault, reported as a synchronous Instruction Abort.
    InstructionAbort {
        /// Address of the faulting instruction.
        pc: u64,
        /// Faulting virtual address (`FAR_EL1`).
        far: u64,
        /// Synthesised `ESR_EL1`.
        esr: u32,
    },
    /// A PSCI function other than VERSION/SYSTEM_OFF/SYSTEM_RESET was requested.
    PsciUnsupported {
        /// Address of the `HVC`/`SMC`.
        pc: u64,
        /// The PSCI function ID (`x0`).
        function: u32,
    },
}

impl SystemTrap {
    /// Guest PC associated with the trap.
    pub const fn pc(self) -> u64 {
        match self {
            SystemTrap::Svc { pc, .. }
            | SystemTrap::Hvc { pc, .. }
            | SystemTrap::Smc { pc, .. }
            | SystemTrap::Breakpoint { pc, .. }
            | SystemTrap::Halt { pc }
            | SystemTrap::Wait { pc }
            | SystemTrap::Undefined { pc, .. }
            | SystemTrap::Unimplemented { pc, .. }
            | SystemTrap::MemoryFault { pc, .. }
            | SystemTrap::DataAbort { pc, .. }
            | SystemTrap::InstructionAbort { pc, .. }
            | SystemTrap::PsciUnsupported { pc, .. } => pc,
        }
    }
}

impl fmt::Display for SystemTrap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SystemTrap::Svc { pc, imm } => write!(f, "SVC #{imm} at {pc:#x}"),
            SystemTrap::Hvc { pc, imm } => write!(f, "HVC #{imm} at {pc:#x}"),
            SystemTrap::Smc { pc, imm } => write!(f, "SMC #{imm} at {pc:#x}"),
            SystemTrap::Breakpoint { pc, imm } => write!(f, "BRK #{imm} at {pc:#x}"),
            SystemTrap::Halt { pc } => write!(f, "HLT at {pc:#x}"),
            SystemTrap::Wait { pc } => write!(f, "WFI/WFE at {pc:#x}"),
            SystemTrap::Undefined { pc, word } => write!(f, "undefined {word:#010x} at {pc:#x}"),
            SystemTrap::Unimplemented { pc, word } => {
                write!(f, "unimplemented {word:#010x} at {pc:#x}")
            }
            SystemTrap::MemoryFault { pc, error } => {
                write!(f, "{error} while executing at {pc:#x}")
            }
            SystemTrap::DataAbort { pc, far, esr } => {
                write!(f, "Data Abort at {pc:#x}, FAR={far:#x}, ESR={esr:#010x}")
            }
            SystemTrap::InstructionAbort { pc, far, esr } => {
                write!(
                    f,
                    "Instruction Abort at {pc:#x}, FAR={far:#x}, ESR={esr:#010x}"
                )
            }
            SystemTrap::PsciUnsupported { pc, function } => {
                write!(f, "unsupported PSCI function {function:#010x} at {pc:#x}")
            }
        }
    }
}

/// Why the machine shut down.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExitReason {
    /// PSCI `SYSTEM_OFF` (`0x8400_0008`).
    PsciSystemOff,
    /// PSCI `SYSTEM_RESET` (`0x8400_0009`).
    PsciSystemReset,
    /// Every vCPU powered itself off through PSCI `CPU_OFF` (`0x8400_0002`) or the scheduler
    /// found no online vCPU left to run.
    AllCpusOff,
}

impl fmt::Display for ExitReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExitReason::PsciSystemOff => f.write_str("PSCI SYSTEM_OFF"),
            ExitReason::PsciSystemReset => f.write_str("PSCI SYSTEM_RESET"),
            ExitReason::AllCpusOff => f.write_str("all vCPUs are off"),
        }
    }
}

/// Result of [`crate::Machine::run`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunOutcome {
    /// The guest requested a shut down through PSCI.
    Exit {
        /// Which PSCI call ended the run.
        reason: ExitReason,
        /// Number of instructions retired, including the PSCI call itself.
        executed: u64,
    },
    /// The step budget ran out.
    BudgetExhausted {
        /// Instructions retired.
        executed: u64,
    },
    /// Execution stopped on a trap the loop does not handle.
    Trap {
        /// The trap.
        trap: SystemTrap,
        /// Instructions retired before the trap.
        executed: u64,
    },
}

impl RunOutcome {
    /// Number of instructions retired.
    pub const fn executed(self) -> u64 {
        match self {
            RunOutcome::Exit { executed, .. }
            | RunOutcome::BudgetExhausted { executed }
            | RunOutcome::Trap { executed, .. } => executed,
        }
    }

    /// Whether the guest requested a clean shutdown.
    pub const fn is_exit(self) -> bool {
        matches!(self, RunOutcome::Exit { .. })
    }

    /// The trap, when the run stopped on one.
    pub const fn trap(self) -> Option<SystemTrap> {
        match self {
            RunOutcome::Trap { trap, .. } => Some(trap),
            _ => None,
        }
    }
}
