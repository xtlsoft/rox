//! The execution dispatcher: one guest thread's state, memory and persona, driven one
//! instruction at a time or for a bounded slice.
//!
//! In wave 1 the dispatcher steps the T0 interpreter through [T0Interpreter], but the step
//! function is a trait ([Executor]) so tests can script behaviour and so T1 can be plugged
//! in without changing the control-flow, safepoint or trap-reporting logic.
//!
//! The dispatcher owns guest state. Nothing outside it mutates CpuState while a run is in
//! progress; the only shared signal is the [Safepoint] flag, which is polled between
//! instructions.

use rox_a64::Persona;
use rox_interp::{self, ExecResult, Trap};
use rox_mem::{MemError, Memory};
use rox_state::CpuState;

use crate::safepoint::Safepoint;
use crate::trap::{ExitStatus, RunOutcome};

/// One way to execute a guest instruction.
///
/// Implementations must honour the T0 execution contract used across the project: on
/// success pc points at the next instruction; on a trap pc still names the faulting
/// instruction and no guest-visible writeback has happened.
pub trait Executor<M: Memory> {
    /// Short name for logs and diagnostics.
    fn name(&self) -> &'static str;

    /// Execute exactly one instruction.
    fn step(&mut self, state: &mut CpuState, mem: &mut M, persona: &Persona) -> ExecResult;
}

/// The reference interpreter from rox-interp, the default executor.
#[derive(Clone, Copy, Debug, Default)]
pub struct T0Interpreter;

impl<M: Memory> Executor<M> for T0Interpreter {
    fn name(&self) -> &'static str {
        "t0"
    }

    fn step(&mut self, state: &mut CpuState, mem: &mut M, persona: &Persona) -> ExecResult {
        rox_interp::step_with(state, mem, persona)
    }
}

/// A [Memory] view over a borrowed, possibly unsized implementation.
///
/// Lets a caller that owns a `Box<dyn Memory>` or another trait object still drive a
/// [Dispatcher]: pass `DynMemory(&mut *object)`.
pub struct DynMemory<'a, M: Memory + ?Sized>(pub &'a mut M);

impl<M: Memory + ?Sized> core::fmt::Debug for DynMemory<'_, M> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DynMemory").finish_non_exhaustive()
    }
}

impl<M: Memory + ?Sized> Memory for DynMemory<'_, M> {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.0.read(addr, buf)
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.0.write(addr, buf)
    }

    fn compare_exchange(
        &mut self,
        addr: u64,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<u64, MemError> {
        self.0.compare_exchange(addr, size, expected, new)
    }

    fn compare_exchange_u128(
        &mut self,
        addr: u64,
        expected: u128,
        new: u128,
    ) -> Result<u128, MemError> {
        self.0.compare_exchange_u128(addr, expected, new)
    }

    fn barrier(&self) {
        self.0.barrier();
    }
}

/// Owns one guest thread's execution context and runs it.
pub struct Dispatcher<M: Memory, E: Executor<M> = T0Interpreter> {
    state: CpuState,
    mem: M,
    persona: Persona,
    executor: E,
    safepoint: Safepoint,
    halt: Option<ExitStatus>,
    total_steps: u64,
}

impl<M: Memory> Dispatcher<M, T0Interpreter> {
    /// A dispatcher that runs the T0 interpreter.
    pub fn new(mem: M, persona: Persona) -> Self {
        Dispatcher::with_executor(mem, persona, T0Interpreter)
    }
}

impl<M: Memory, E: Executor<M>> Dispatcher<M, E> {
    /// A dispatcher with an explicit executor.
    pub fn with_executor(mem: M, persona: Persona, executor: E) -> Self {
        Dispatcher {
            state: CpuState::new(),
            mem,
            persona,
            executor,
            safepoint: Safepoint::new(),
            halt: Some(ExitStatus::exited(0)),
            total_steps: 0,
        }
    }

    /// A dispatcher that starts from an already prepared CpuState (stack, argv, entry pc).
    pub fn with_state(state: CpuState, mem: M, persona: Persona, executor: E) -> Self {
        let mut dispatcher = Dispatcher::with_executor(mem, persona, executor);
        dispatcher.state = state;
        dispatcher
    }

    /// Guest architectural state.
    #[inline]
    pub fn state(&self) -> &CpuState {
        &self.state
    }

    /// Guest architectural state, mutable. Do not mutate it while a run is in progress.
    #[inline]
    pub fn state_mut(&mut self) -> &mut CpuState {
        &mut self.state
    }

    /// Guest memory.
    #[inline]
    pub fn mem(&self) -> &M {
        &self.mem
    }

    /// Guest memory, mutable.
    #[inline]
    pub fn mem_mut(&mut self) -> &mut M {
        &mut self.mem
    }

    /// The CPU persona this dispatcher decodes with.
    #[inline]
    pub fn persona(&self) -> &Persona {
        &self.persona
    }

    /// Replace the persona (for example after the guest changes a translation-relevant
    /// mode). Existing translations must be invalidated by the caller.
    #[inline]
    pub fn set_persona(&mut self, persona: Persona) {
        self.persona = persona;
    }

    /// The executor in use.
    #[inline]
    pub fn executor(&self) -> &E {
        &self.executor
    }

    /// The executor in use, mutable.
    #[inline]
    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }

    /// The safepoint flag. Clone it or take a handle before handing it to a signal handler.
    #[inline]
    pub fn safepoint(&self) -> &Safepoint {
        &self.safepoint
    }

    /// Instructions that completed successfully since construction.
    #[inline]
    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    /// Set what HLT means. Defaults to a clean exit(0); pass None to have HLT reported as a
    /// trap instead.
    pub fn set_halt_status(&mut self, status: Option<ExitStatus>) {
        self.halt = status;
    }

    /// Execute exactly one instruction.
    ///
    /// Errors are trap reports; the guest is left at the faulting instruction. This does
    /// not poll the safepoint flag: a caller driving its own loop must poll
    /// [Dispatcher::safepoint] itself, or use [Dispatcher::run_until_trap].
    pub fn step(&mut self) -> ExecResult {
        let result = self
            .executor
            .step(&mut self.state, &mut self.mem, &self.persona);
        if result.is_ok() {
            self.total_steps = self.total_steps.saturating_add(1);
        }
        result
    }

    /// Run at most budget instructions, stopping early on a trap, an exit or a safepoint.
    ///
    /// A budget of zero does nothing and reports [RunOutcome::Budget] unless a safepoint is
    /// already pending. The safepoint flag is polled before every instruction, so a request
    /// from another thread is observed within one instruction.
    pub fn run_until_trap(&mut self, budget: u64) -> RunOutcome {
        let mut steps = 0u64;
        while steps < budget {
            if self.safepoint.is_requested() {
                return RunOutcome::Safepoint { steps };
            }
            match self
                .executor
                .step(&mut self.state, &mut self.mem, &self.persona)
            {
                Ok(()) => {
                    steps += 1;
                    self.total_steps = self.total_steps.saturating_add(1);
                }
                Err(Trap::Halt) => {
                    return match self.halt {
                        Some(status) => RunOutcome::Exited { status, steps },
                        None => RunOutcome::Trapped {
                            trap: Trap::Halt,
                            steps,
                        },
                    };
                }
                Err(trap) => return RunOutcome::Trapped { trap, steps },
            }
        }
        if self.safepoint.is_requested() {
            // Report the park rather than the budget so the caller cannot postpone
            // handling the request.
            return RunOutcome::Safepoint { steps };
        }
        RunOutcome::Budget { steps }
    }
}

impl<M: Memory, E: Executor<M>> core::fmt::Debug for Dispatcher<M, E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Dispatcher")
            .field("executor", &self.executor.name())
            .field("pc", &self.state.pc)
            .field("sp", &self.state.sp)
            .field("total_steps", &self.total_steps)
            .field("safepoint", &self.safepoint.is_requested())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trap::TrapExt;
    use alloc::boxed::Box;
    use rox_mem::FlatMemory;

    const NOP: u32 = 0xD503_201F;
    const SVC0: u32 = 0xD400_0001;
    const HLT0: u32 = 0xD440_0000;
    const BRK0: u32 = 0xD420_0000;
    /// ADD X1, X1, X2
    const ADD_X1_X1_X2: u32 = 0x8B02_0021;

    /// A deliberately tiny interpreter used to test the dispatcher without depending on
    /// the progress of the T0 team: NOP, a shifted-register ADD, SVC, BRK and HLT.
    ///
    /// It also requests a safepoint after a configured number of steps, which makes the
    /// mid-run safepoint path deterministic.
    struct MiniT0 {
        steps: u64,
        stop_after: Option<u64>,
        safepoint: Safepoint,
    }

    impl MiniT0 {
        fn new() -> Self {
            MiniT0 {
                steps: 0,
                stop_after: None,
                safepoint: Safepoint::new(),
            }
        }

        fn stopping_after(safepoint: Safepoint, steps: u64) -> Self {
            MiniT0 {
                steps: 0,
                stop_after: Some(steps),
                safepoint,
            }
        }
    }

    impl<M: Memory> Executor<M> for MiniT0 {
        fn name(&self) -> &'static str {
            "mini-t0"
        }

        fn step(&mut self, state: &mut CpuState, mem: &mut M, _persona: &Persona) -> ExecResult {
            let pc = state.pc;
            let word = mem
                .fetch(pc)
                .map_err(|error| Trap::MemoryFault { pc, error })?;
            let next = match word {
                NOP => pc + 4,
                SVC0 => return Err(Trap::Syscall { pc, nr: 0 }),
                HLT0 => return Err(Trap::Halt),
                BRK0 => return Err(Trap::Breakpoint { pc, imm: 0 }),
                word if word & 0xFF20_FC00 == 0x8B00_0000 => {
                    let rd = (word & 0x1F) as u8;
                    let rn = ((word >> 5) & 0x1F) as u8;
                    let rm = ((word >> 16) & 0x1F) as u8;
                    let value = state.xr(rn).wrapping_add(state.xr(rm));
                    state.set_xr(rd, value);
                    pc + 4
                }
                word => {
                    return Err(Trap::Unimplemented { pc, word });
                }
            };
            state.pc = next;
            self.steps += 1;
            if self.stop_after == Some(self.steps) {
                self.safepoint.request();
            }
            Ok(())
        }
    }

    fn memory_with(words: &[u32]) -> FlatMemory {
        let mut mem = FlatMemory::new(0x2000);
        for (index, word) in words.iter().enumerate() {
            mem.write_u32(0x100 + 4 * index as u64, *word).unwrap();
        }
        mem
    }

    fn dispatcher(words: &[u32]) -> Dispatcher<FlatMemory, MiniT0> {
        let mut dispatcher =
            Dispatcher::with_executor(memory_with(words), Persona::baseline(), MiniT0::new());
        dispatcher.state_mut().pc = 0x100;
        dispatcher
    }

    #[test]
    fn nop_add_svc_sequence() {
        let mut d = dispatcher(&[NOP, ADD_X1_X1_X2, SVC0]);
        d.state_mut().x[1] = 5;
        d.state_mut().x[2] = 7;

        let outcome = d.run_until_trap(16);
        assert_eq!(
            outcome,
            RunOutcome::Trapped {
                trap: Trap::Syscall { pc: 0x108, nr: 0 },
                steps: 2,
            }
        );
        assert_eq!(d.state().x[1], 12);
        assert_eq!(
            d.state().pc,
            0x108,
            "the SVC's pc is not advanced by the runtime"
        );
        assert_eq!(d.total_steps(), 2);
    }

    #[test]
    fn budget_stops_without_trapping() {
        let mut d = dispatcher(&[NOP, NOP, NOP, NOP, NOP, NOP]);
        let outcome = d.run_until_trap(3);
        assert_eq!(outcome, RunOutcome::Budget { steps: 3 });
        assert_eq!(d.state().pc, 0x10C);
        // Continuing resumes exactly where it stopped.
        let outcome = d.run_until_trap(2);
        assert_eq!(outcome, RunOutcome::Budget { steps: 2 });
        assert_eq!(d.state().pc, 0x114);
        assert_eq!(d.total_steps(), 5);
    }

    #[test]
    fn zero_budget_does_nothing() {
        let mut d = dispatcher(&[NOP]);
        assert_eq!(d.run_until_trap(0), RunOutcome::Budget { steps: 0 });
        assert_eq!(d.state().pc, 0x100);
        assert_eq!(d.total_steps(), 0);
    }

    #[test]
    fn memory_fault_names_the_instruction() {
        let mut d = dispatcher(&[NOP, NOP]);
        d.state_mut().pc = 0x2000;
        let outcome = d.run_until_trap(16);
        let trap = outcome.trap().expect("a trap");
        assert_eq!(trap.name(), "memory-fault");
        assert_eq!(
            trap,
            Trap::MemoryFault {
                pc: 0x2000,
                error: MemError::new(0x2000, rox_mem::MemErrorKind::Unmapped),
            }
        );
        assert_eq!(outcome.steps(), 0);
    }

    #[test]
    fn unimplemented_word_is_reported_not_panicked() {
        let mut d = dispatcher(&[0x0000_0000]);
        let outcome = d.run_until_trap(4);
        assert!(outcome.is_trapped());
        assert_eq!(
            outcome.trap(),
            Some(Trap::Unimplemented { pc: 0x100, word: 0 })
        );
    }

    #[test]
    fn breakpoint_is_a_trap() {
        let mut d = dispatcher(&[NOP, BRK0]);
        let outcome = d.run_until_trap(8);
        assert_eq!(outcome.trap(), Some(Trap::Breakpoint { pc: 0x104, imm: 0 }));
        assert_eq!(outcome.steps(), 1);
    }

    #[test]
    fn halt_defaults_to_a_clean_exit_and_can_be_a_trap() {
        let mut d = dispatcher(&[NOP, HLT0]);
        assert_eq!(
            d.run_until_trap(8),
            RunOutcome::Exited {
                status: ExitStatus::exited(0),
                steps: 1,
            }
        );
        let mut d = dispatcher(&[HLT0]);
        d.set_halt_status(None);
        assert_eq!(
            d.run_until_trap(8),
            RunOutcome::Trapped {
                trap: Trap::Halt,
                steps: 0
            }
        );
        let mut d = dispatcher(&[NOP, HLT0]);
        d.set_halt_status(Some(ExitStatus::exited(42)));
        assert_eq!(d.run_until_trap(8).status(), Some(ExitStatus::exited(42)));
    }

    #[test]
    fn pending_safepoint_parks_before_the_first_instruction() {
        let mut d = dispatcher(&[NOP, NOP]);
        d.safepoint().request();
        assert_eq!(d.run_until_trap(8), RunOutcome::Safepoint { steps: 0 });
        assert_eq!(d.state().pc, 0x100);
        d.safepoint().clear();
        assert_eq!(d.run_until_trap(1), RunOutcome::Budget { steps: 1 });
    }

    #[test]
    fn safepoint_flag_shared_with_the_executor_stops_the_run() {
        // Construct the dispatcher first so the executor can share its flag.
        let mut d = dispatcher(&[NOP; 8]);
        let handle = d.safepoint().handle();
        let steps_before_request = 3;
        let executor = MiniT0::stopping_after(d.safepoint().clone(), steps_before_request);
        *d.executor_mut() = executor;
        let outcome = d.run_until_trap(8);
        assert_eq!(
            outcome,
            RunOutcome::Safepoint {
                steps: steps_before_request
            }
        );
        assert_eq!(d.state().pc, 0x100 + 4 * steps_before_request);
        assert!(d.safepoint().is_requested());
        d.safepoint().clear();
        handle.request();
        assert_eq!(d.run_until_trap(8), RunOutcome::Safepoint { steps: 0 });
    }

    #[test]
    fn dyn_memory_adapter_drives_the_dispatcher() {
        let mut mem: Box<dyn Memory> = Box::new(memory_with(&[NOP, NOP]));
        let mut d =
            Dispatcher::with_executor(DynMemory(&mut *mem), Persona::baseline(), MiniT0::new());
        d.state_mut().pc = 0x100;
        assert_eq!(d.run_until_trap(2), RunOutcome::Budget { steps: 2 });
        assert_eq!(d.state().pc, 0x108);
    }

    #[test]
    fn t0_runs_nop_add_svc_for_real() {
        let mut d = Dispatcher::new(memory_with(&[NOP, ADD_X1_X1_X2, SVC0]), Persona::baseline());
        d.state_mut().pc = 0x100;
        d.state_mut().x[1] = 5;
        d.state_mut().x[2] = 7;

        let outcome = d.run_until_trap(16);
        assert_eq!(
            outcome.trap(),
            Some(Trap::Syscall { pc: 0x108, nr: 0 }),
            "outcome: {outcome:?}"
        );
        assert_eq!(d.state().x[1], 12, "ADD X1, X1, X2 through the real T0");
        assert_eq!(d.state().pc, 0x108);
        assert_eq!(outcome.steps(), 2);
    }

    #[test]
    fn t0_executor_honours_the_interp_contract() {
        // The T0 crate is developed in parallel; this only asserts the runtime propagates
        // whatever T0 reports for a word nobody can decode, without panicking, and that
        // the trap (if any) names the fetched pc.
        let mut mem = FlatMemory::new(0x1000);
        mem.write_u32(0x800, 0x0000_0000).unwrap();
        let mut d = Dispatcher::new(mem, Persona::baseline());
        d.state_mut().pc = 0x800;
        let outcome = d.run_until_trap(4);
        assert!(
            outcome.is_trapped() || outcome.is_budget(),
            "T0 must report a trap or retire the instruction: {outcome:?}"
        );
        if let Some(trap) = outcome.trap() {
            assert_eq!(trap.pc(), Some(0x800));
        }
    }
}
