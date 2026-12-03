//! Per-thread run-time state of a translator: the split of [crate::T1] into a shared
//! translator and per-thread runners (milestone M3 of docs/design/PARALLEL-THREADS.md).
//!
//! Generated code is shared by every guest thread of a process: the code cache, the
//! `pc -> block` metadata and the chain map live in [crate::T1] and are only mutated by a
//! translation (`&mut T1`). What a *running* thread mutates lives in a [T1Runner]:
//!
//! * its shadow-map indirect table (§2.4: per thread, because a shared table has an ABA race
//!   between the tag and the entry load) and that table's probe counters;
//! * the call frame of the invocation it is running, for the fault hook
//!   ([crate::T1::fault_resume_on]);
//! * the translator epoch it last synchronised with.
//!
//! The rest of a thread's run-time state was already per thread: its `CpuState` is owned by
//! the dispatcher, and the paired-call stack and helper context live in the per-invocation
//! [crate::CallFrame] on the running host stack. The value cache is translation-time state of
//! one block and has no run-time part.
//!
//! The translator owns a *primary* runner, which every pre-existing entry point
//! ([crate::T1::run_block], [crate::T1::run_block_limited], ...) uses, and which translation
//! keeps current directly: a published block is entered into it and a dropped block removed.
//! A single-threaded dispatcher therefore behaves exactly as before the split. A further
//! runner ([crate::T1::new_runner]) starts empty, is filled by its own thread
//! ([crate::T1::refill_runner]) and flushes itself whole when it sees that the translator
//! dropped blocks since it last looked ([crate::T1::sync_runner]); no thread ever writes
//! another thread's table.

use core::cell::Cell;
use core::sync::atomic::AtomicPtr;

use rox_mem::Memory;
use rox_state::CpuState;

use crate::block::{BlockExit, TranslatedBlock};
use crate::call::CallFrame;
use crate::compiler::{EXIT_NEXT_PC, EXIT_STOP, EXIT_SYSCALL, SystemRun};
use crate::dispatch::IndirectMap;
use crate::error::T1Error;
use crate::helper::SystemHooks;

/// The translator facts a detached run needs ([crate::T1::run_params]): a copy, so a thread
/// can run generated code while another thread translates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunParams {
    /// Whether indirect probes read `CpuState::indirect_base` ([crate::T1Config::poll_indirect]).
    pub(crate) poll_indirect: bool,
    /// [crate::T1Config::fp_trap] is in effect: generated code is entered with
    /// [crate::FP_TRAP_MXCSR].
    pub(crate) fp_trap: bool,
    /// Whether generated code maintains `CallFrame::retired` ([crate::T1Config::count_retired]).
    pub(crate) count_retired: bool,
    /// Whether blocks are single-instruction single-step blocks ([crate::T1Config::single_step]).
    pub(crate) single_step: bool,
    /// Base of the entry-profile counters, or 0.
    pub(crate) profile: u64,
}

impl RunParams {
    /// Whether the translator's block-entry profile window has spent its budget
    /// ([crate::T1::entry_profile_expired], read without the translator): every profiled
    /// block now leaves at its own PC until the window is finished.
    ///
    /// # Safety
    ///
    /// The translator these parameters were read from must not have dropped its counter
    /// table since: it is alive, and either its profile is shared
    /// ([crate::T1::share_entry_profile]) or no window was opened after the snapshot.
    pub unsafe fn profile_expired(&self) -> bool {
        if self.profile == 0 {
            return false;
        }
        // SAFETY: per the contract the table is live; generated code on other threads
        // writes the word, so it is read atomically.
        let budget = unsafe { &*(self.profile as *const core::sync::atomic::AtomicU64) };
        (budget.load(core::sync::atomic::Ordering::Relaxed) as i64) < 0
    }

    /// Take `entries` block entries out of a shared profile window's budget for one
    /// thread's private allowance ([T1Runner::grant_profile]). Returns whether the budget
    /// had anything left before this call. The take that finds it empty leaves it negative,
    /// which is what marks the window expired ([RunParams::profile_expired]): the caller
    /// finishes the window instead of running on.
    ///
    /// # Safety
    ///
    /// As [RunParams::profile_expired].
    pub unsafe fn profile_take(&self, entries: u32) -> bool {
        if self.profile == 0 {
            return false;
        }
        // SAFETY: per the contract the table is live; every access to the word is atomic.
        let budget = unsafe { &*(self.profile as *const core::sync::atomic::AtomicI64) };
        budget.fetch_sub(i64::from(entries), core::sync::atomic::Ordering::SeqCst) > 0
    }
}

/// The per-thread half of a translator (see the [module docs](self)).
///
/// A runner belongs to one host thread at a time: it is `Send` but not `Sync` (its counters
/// are `Cell`s).
pub struct T1Runner {
    /// The shadow-map indirect dispatch table this thread's probes read, and its counters.
    pub(crate) dispatch: IndirectMap,
    /// The call frame of the invocation currently running generated code, or null.
    ///
    /// [crate::T1::fault_resume_on] records a guest-memory fault in it, so a recovery stub only
    /// has to make the guest state architectural and leave.
    pub(crate) active_frame: AtomicPtr<CallFrame>,
    /// The translator's [code epoch](crate::T1::code_epoch) this runner's table is valid for.
    pub(crate) epoch: Cell<u64>,
    /// Block entries this thread may still count in a shared profile before it has to ask
    /// for more ([T1Runner::grant_profile]). Generated code decrements it through
    /// [CallFrame::profile_budget] and leaves at the entered block's own PC once it is
    /// negative. Boxed so that the address in a frame stays valid if the runner moves.
    pub(crate) profile_budget: alloc::boxed::Box<Cell<i64>>,
}

impl T1Runner {
    /// A runner with an empty table (allocated when `indirect` is on) at `epoch`.
    pub(crate) fn new(indirect: bool, epoch: u64) -> T1Runner {
        T1Runner {
            dispatch: IndirectMap::new(indirect),
            active_frame: AtomicPtr::new(core::ptr::null_mut()),
            epoch: Cell::new(epoch),
            profile_budget: alloc::boxed::Box::new(Cell::new(i64::MAX)),
        }
    }

    /// Keep blocks below `pc` out of this runner's indirect table
    /// ([crate::T1Config::system_page_local_below]).
    pub(crate) fn with_min_dispatch_pc(mut self, pc: u64) -> T1Runner {
        self.dispatch.set_min_pc(pc);
        self
    }

    /// Let this thread count `entries` more block entries in a shared profile
    /// ([crate::T1::share_entry_profile]) before its profiled blocks leave at their own PC:
    /// a batch taken from the window ([RunParams::profile_take]), or `i64::MAX` while no
    /// window is open. Only [T1Runner::run_detached] uses the allowance; the translator's
    /// own runner counts straight against the window's budget.
    pub fn grant_profile(&self, entries: i64) {
        self.profile_budget.set(entries);
    }

    /// Whether this thread's allowance ([T1Runner::grant_profile]) is spent: its profiled
    /// blocks leave without running until it is granted more.
    pub fn profile_spent(&self) -> bool {
        self.profile_budget.get() < 0
    }

    /// Drop every entry of this runner's table and adopt `epoch` (the owner saw that blocks
    /// were dropped; the detached form of [crate::T1::sync_runner]).
    pub fn flush(&mut self, epoch: u64) {
        self.dispatch.reset();
        self.epoch.set(epoch);
    }

    /// Drop the entry for `pc` from this runner's table (the block at `pc` was dropped,
    /// [crate::T1::take_dropped]).
    pub fn forget(&mut self, pc: u64) {
        self.dispatch.remove(pc);
    }

    /// Adopt `epoch` after forgetting what was dropped up to it.
    pub fn adopt(&mut self, epoch: u64) {
        self.epoch.set(epoch);
    }

    /// The epoch this runner last adopted.
    pub fn epoch(&self) -> u64 {
        self.epoch.get()
    }

    /// Enter a block's body `entry` ([crate::T1::body_entry]) for `pc` into this runner's
    /// table. Only the owner calls this.
    /// `cache_base` is the executable-view base of the cache the entry lives in.
    pub fn publish(&mut self, cache_base: u64, pc: u64, entry: u32) {
        self.dispatch.publish_at(cache_base, pc, entry);
    }

    /// Whether this runner is inside generated code right now (its frame is published for
    /// the fault hook).
    pub fn in_code(&self) -> bool {
        !self
            .active_frame
            .load(core::sync::atomic::Ordering::Relaxed)
            .is_null()
    }

    /// Run `block` (and its chain) on this runner without touching the translator: the form
    /// of [crate::T1::run_block_limited_on] for a parallel dispatcher, where another thread
    /// may be translating meanwhile. `params` is a [crate::T1::run_params] snapshot of the
    /// translator that published the block, and the caller keeps the runner's table current
    /// itself ([T1Runner::flush], [T1Runner::publish]).
    ///
    /// The caller-liveness byte is always set (flags are materialised at trusted returns),
    /// which is the conservative answer when another thread may bump it during the run.
    pub fn run_detached<M: Memory>(
        &self,
        params: RunParams,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
    ) -> Result<BlockExit, T1Error> {
        use core::sync::atomic::Ordering;
        if block.entry.is_null() {
            return Err(T1Error::InvalidBlock);
        }
        // SAFETY: as in `T1::run_block`: `entry` is a complete published block implementing
        // the block ABI, and published code bytes stay valid while any thread can run them.
        let function: extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64 =
            unsafe { core::mem::transmute(block.entry) };
        let mut frame = CallFrame::new(self.dispatch.base(), true);
        frame.limit = u64::MAX;
        frame.profile = params.profile;
        frame.profile_budget = self.profile_budget.as_ptr() as u64;
        let mut context = crate::helper::HelperContext::new(mem, crate::compiler::helper_persona());
        frame.set_helper(&mut context as *mut crate::helper::HelperContext);
        if params.poll_indirect {
            crate::dispatch::arm_indirect_base(state, self.dispatch.base());
        }
        self.active_frame
            .store(&mut frame as *mut CallFrame, Ordering::Relaxed);
        let code = crate::compiler::call_block(function, state, &mut frame, params.fp_trap);
        self.active_frame
            .store(core::ptr::null_mut(), Ordering::Relaxed);
        self.dispatch.record(frame.hits(), frame.misses());
        let pc = state.pc;
        if let Some((pc, trap)) = frame.helper_failure() {
            return Err(T1Error::HelperFault { pc, trap });
        }
        match code {
            EXIT_NEXT_PC => Ok(BlockExit::NextPc(pc)),
            EXIT_SYSCALL => Ok(BlockExit::Syscall { pc }),
            EXIT_STOP => Ok(BlockExit::Stop { pc }),
            other => Err(T1Error::BadExitCode(other)),
        }
    }

    /// Run a system-mode block (and its chain) on this runner without touching the translator,
    /// using a caller-owned [CallFrame].
    ///
    /// This is the detached form of [crate::T1::run_block_system_with_frame] for a multi-core
    /// system dispatcher sharing kernel translations across vCPU threads while each thread keeps
    /// its own indirect-dispatch table, call frame, and inline TLB.
    #[allow(clippy::too_many_arguments)]
    pub fn run_detached_system_with_frame<M: Memory>(
        &self,
        params: RunParams,
        frame: &mut CallFrame,
        block: &TranslatedBlock,
        state: &mut CpuState,
        mem: &mut M,
        hooks: SystemHooks,
        limit: u64,
    ) -> SystemRun {
        use core::sync::atomic::Ordering;
        if block.entry.is_null() {
            return SystemRun {
                exit: Err(T1Error::InvalidBlock),
                retired: 0,
            };
        }
        // SAFETY: as in `run_detached`: `entry` is a complete published block implementing the
        // block ABI, published code bytes stay valid while any thread can run them, and `frame`
        // and `mem` outlive the call.
        let function: extern "sysv64" fn(*mut CpuState, *mut CallFrame) -> u64 =
            unsafe { core::mem::transmute(block.entry) };
        let single_step = params.single_step && !params.count_retired;
        if single_step {
            frame.begin_single_step();
        } else {
            frame.begin(self.dispatch.base(), true);
            frame.limit = limit;
            frame.profile = params.profile;
            frame.profile_budget = self.profile_budget.as_ptr() as u64;
        }
        let mut context = crate::helper::HelperContext::new(mem, crate::compiler::helper_persona());
        context.set_memory_op(hooks.memory_op);
        context.set_sysreg(hooks.sysreg, hooks.sysreg_ctx);
        context.set_exclusive(hooks.exclusive, hooks.exclusive_ctx);
        context.set_retired_slot(hooks.retired);
        frame.set_helper(&mut context as *mut crate::helper::HelperContext);
        if params.poll_indirect {
            crate::dispatch::arm_indirect_base(state, self.dispatch.base());
        }
        self.active_frame
            .store(frame as *mut CallFrame, Ordering::Relaxed);
        let code = crate::compiler::call_block(function, state, frame, params.fp_trap);
        self.active_frame
            .store(core::ptr::null_mut(), Ordering::Relaxed);
        if !single_step {
            self.dispatch.record(frame.hits(), frame.misses());
        }
        let pc = state.pc;
        let counts_in_frame = !single_step && frame.current_insns != 0;
        let cur_insns = if counts_in_frame {
            frame.current_insns
        } else {
            block.guest_bytes / 4
        };
        let cur_pc = if counts_in_frame {
            frame.current_pc
        } else {
            block.guest_pc
        };
        let counting = params.count_retired;
        if let Some((fault_pc, trap)) = frame.helper_failure() {
            let prefix = fault_pc.saturating_sub(cur_pc) / 4;
            let prefix = prefix.min(cur_insns);
            let retired = if counting {
                frame
                    .retired
                    .saturating_sub(cur_insns)
                    .saturating_add(prefix)
            } else {
                prefix
            };
            return SystemRun {
                exit: Err(T1Error::HelperFault { pc: fault_pc, trap }),
                retired,
            };
        }
        let exit = match code {
            EXIT_NEXT_PC => Ok(BlockExit::NextPc(pc)),
            EXIT_SYSCALL => Ok(BlockExit::Syscall { pc }),
            EXIT_STOP => Ok(BlockExit::Stop { pc }),
            other => Err(T1Error::BadExitCode(other)),
        };
        let retired = if counting {
            match code {
                EXIT_SYSCALL | EXIT_STOP => frame.retired.saturating_sub(1),
                _ => frame.retired,
            }
        } else {
            cur_insns.saturating_sub(u64::from(matches!(code, EXIT_SYSCALL | EXIT_STOP)))
        };
        SystemRun { exit, retired }
    }

    /// Number of populated slots in this runner's indirect table.
    pub fn dispatch_entries(&self) -> u64 {
        self.dispatch.entries()
    }

    /// Probes of this runner's table that hit and missed, over every invocation so far.
    pub fn probe_counts(&self) -> (u64, u64) {
        (self.dispatch.hits(), self.dispatch.misses())
    }
}

impl core::fmt::Debug for T1Runner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("T1Runner")
            .field("dispatch", &self.dispatch)
            .field("epoch", &self.epoch.get())
            .finish()
    }
}
