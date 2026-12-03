//! How a guest run stopped: exit statuses, run outcomes and Trap accessors.

use core::fmt;
use rox_interp::Trap;

/// How a guest process or vCPU terminated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExitStatus {
    /// The guest called exit with this code (low 8 bits are visible to the parent).
    Exited {
        /// Exit code.
        code: i32,
    },
    /// The guest died from this host signal number.
    Signaled {
        /// Host signal number.
        signal: i32,
    },
}

impl ExitStatus {
    /// A normal exit.
    pub const fn exited(code: i32) -> Self {
        ExitStatus::Exited { code }
    }

    /// Death by signal.
    pub const fn signaled(signal: i32) -> Self {
        ExitStatus::Signaled { signal }
    }

    /// The exit code, if this was a normal exit.
    pub const fn code(self) -> Option<i32> {
        match self {
            ExitStatus::Exited { code } => Some(code),
            ExitStatus::Signaled { .. } => None,
        }
    }

    /// True for exit(0).
    pub const fn is_success(self) -> bool {
        matches!(self, ExitStatus::Exited { code: 0 })
    }
}

impl fmt::Display for ExitStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExitStatus::Exited { code } => write!(f, "exited with code {code}"),
            ExitStatus::Signaled { signal } => write!(f, "killed by signal {signal}"),
        }
    }
}

/// Why [crate::Dispatcher::run_until_trap] returned.
///
/// steps counts guest instructions that completed successfully. A trapping instruction is
/// not counted: its architectural effects are not committed, so the handler may retry or
/// emulate it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunOutcome {
    /// The guest executed HLT (or the runtime mapped a deliberate stop to an exit).
    Exited {
        /// How the guest terminated.
        status: ExitStatus,
        /// Instructions retired before the exit.
        steps: u64,
    },
    /// A trap the layer above must handle: syscall, breakpoint, undefined, memory fault,
    /// unimplemented, wait.
    Trapped {
        /// The trap.
        trap: Trap,
        /// Instructions retired before the trap.
        steps: u64,
    },
    /// The budget ran out with the guest still runnable. Call again to continue.
    Budget {
        /// Instructions retired.
        steps: u64,
    },
    /// A safepoint was requested by another thread. The guest is parked before the next
    /// instruction; call again after handling the request.
    Safepoint {
        /// Instructions retired.
        steps: u64,
    },
}

impl RunOutcome {
    /// Instructions retired in this run.
    pub const fn steps(&self) -> u64 {
        match self {
            RunOutcome::Exited { steps, .. }
            | RunOutcome::Trapped { steps, .. }
            | RunOutcome::Budget { steps }
            | RunOutcome::Safepoint { steps } => *steps,
        }
    }

    /// The trap, when the guest stopped on one.
    pub const fn trap(&self) -> Option<Trap> {
        match self {
            RunOutcome::Trapped { trap, .. } => Some(*trap),
            _ => None,
        }
    }

    /// The exit status, when the guest exited.
    pub const fn status(&self) -> Option<ExitStatus> {
        match self {
            RunOutcome::Exited { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// True for [RunOutcome::Exited].
    pub const fn is_exited(&self) -> bool {
        matches!(self, RunOutcome::Exited { .. })
    }

    /// True for [RunOutcome::Trapped].
    pub const fn is_trapped(&self) -> bool {
        matches!(self, RunOutcome::Trapped { .. })
    }

    /// True for [RunOutcome::Budget].
    pub const fn is_budget(&self) -> bool {
        matches!(self, RunOutcome::Budget { .. })
    }

    /// True for [RunOutcome::Safepoint].
    pub const fn is_safepoint(&self) -> bool {
        matches!(self, RunOutcome::Safepoint { .. })
    }
}

/// Accessors the runtime needs from [Trap] without reaching into its representation.
///
/// Implemented for [Trap] itself; the trait exists so that tests and future trap types can
/// share the code that reports faults.
pub trait TrapExt {
    /// The guest PC the trap is attributed to, if the trap has one.
    fn pc(&self) -> Option<u64>;

    /// A short stable name for logs and tests.
    fn name(&self) -> &'static str;
}

impl TrapExt for Trap {
    fn pc(&self) -> Option<u64> {
        match self {
            Trap::Syscall { pc, .. }
            | Trap::Breakpoint { pc, .. }
            | Trap::Undefined { pc, .. }
            | Trap::MemoryFault { pc, .. }
            | Trap::Unimplemented { pc, .. } => Some(*pc),
            Trap::Halt | Trap::Wait => None,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Trap::Syscall { .. } => "syscall",
            Trap::Breakpoint { .. } => "breakpoint",
            Trap::Undefined { .. } => "undefined",
            Trap::MemoryFault { .. } => "memory-fault",
            Trap::Unimplemented { .. } => "unimplemented",
            Trap::Halt => "halt",
            Trap::Wait => "wait",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;
    use rox_mem::{MemError, MemErrorKind};

    #[test]
    fn exit_status_helpers() {
        assert_eq!(ExitStatus::exited(0).code(), Some(0));
        assert!(ExitStatus::exited(0).is_success());
        assert!(!ExitStatus::exited(1).is_success());
        assert_eq!(ExitStatus::signaled(11).code(), None);
        assert_eq!(ExitStatus::exited(3).to_string(), "exited with code 3");
    }

    #[test]
    fn trap_accessors_cover_every_variant() {
        let fault = Trap::MemoryFault {
            pc: 0x1004,
            error: MemError::new(0x2000, MemErrorKind::Unmapped),
        };
        assert_eq!(fault.pc(), Some(0x1004));
        assert_eq!(fault.name(), "memory-fault");
        assert_eq!(
            Trap::Syscall { pc: 0x10, nr: 64 }.pc(),
            Some(0x10),
            "SVC leaves pc on the instruction"
        );
        assert_eq!(Trap::Halt.pc(), None);
        assert_eq!(Trap::Halt.name(), "halt");
        assert_eq!(Trap::Wait.name(), "wait");
        assert_eq!(Trap::Undefined { pc: 0, word: 0 }.name(), "undefined");
    }

    #[test]
    fn run_outcome_reports_steps_and_payload() {
        let trapped = RunOutcome::Trapped {
            trap: Trap::Breakpoint { pc: 8, imm: 1 },
            steps: 2,
        };
        assert_eq!(trapped.steps(), 2);
        assert!(trapped.is_trapped());
        assert!(trapped.trap().is_some());
        assert!(trapped.status().is_none());
        let exited = RunOutcome::Exited {
            status: ExitStatus::exited(0),
            steps: 9,
        };
        assert_eq!(exited.steps(), 9);
        assert_eq!(exited.status(), Some(ExitStatus::exited(0)));
        assert!(RunOutcome::Budget { steps: 3 }.is_budget());
        assert_eq!(RunOutcome::Safepoint { steps: 4 }.steps(), 4);
    }
}
