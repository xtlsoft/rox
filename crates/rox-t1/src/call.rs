//! The per-invocation frame used by BL/RET pairing and indirect dispatch.
//!
//! T1 pairs a direct `BL` with the callee's `RET x30` through the host stack: the call site
//! emits a host `call` into the translated callee block, and a `RET x30` whose target still
//! equals the link the call site recorded returns with a host `ret`. That lets the host
//! return-address predictor do the work and keeps the whole call/return pair inside a single
//! [crate::T1::run_block] call instead of bouncing through the Rust dispatcher twice.
//!
//! # Why the link is checked
//!
//! A guest return is only predictable when the value in `x30` is the link the matching call
//! site wrote. Hand-written assembly, `longjmp`, C++ unwinding, `swapcontext` and guests that
//! overwrite `x30` all return somewhere else. A return whose target does not match is *not* an
//! error: the RET template leaves through the ordinary indirect exit and the dispatcher
//! continues at the guest PC, exactly as before pairing existed.
//!
//! The expected links live on the host stack itself: a paired call pushes its link and then
//! `call`s, so every pending frame is `[link][host return address]` and a `RET x30` checks
//! `x30` against `[rsp + 8]`. The frames are deliberately *not* a function-return stack: a tail
//! call (`b` to another function) keeps the pending link and the callee's eventual `RET x30`
//! still matches it, which is exactly the architectural meaning of the guest link register.
//! The root prologue pushes one root frame under them, so a return that runs with no paired
//! call pending compares against a link as well (see the compiler's `emit_root_call_frame`).
//!
//! # Unwinding
//!
//! Any exit to the dispatcher discards the host call frames: the root prologue records the host
//! stack pointer in `CpuState::jit_host_sp` and the shared epilogue restores it before returning to Rust.
//! That makes a miss, a syscall in a called function, an indirect branch or a deep recursion
//! harmless — the dispatcher only needs the guest PC and `CpuState`, which are fully
//! materialised at every block boundary.
//!
//! The frame is allocated by [crate::T1::run_block] on its own stack; its address is installed
//! in `CpuState::jit_frame` for the duration of one call, and generated code loads it from
//! there into a scratch register wherever it needs a frame field. No host register is reserved
//! for it, so `rsi` is an ordinary guest home ([`crate::regmap`]).
//!
//! # Register homes
//!
//! A paired host `call` does not create a new [crate::T1::run_block] invocation, so the callee
//! body shares the caller's static guest homes. That is deliberate: both blocks use the same
//! [crate::RegisterMap::t1_default] assignment, so x0..x4, x19, x20 and SP stay live across the
//! call without a shuffle. The root prologue's saved host registers and the call frames are both
//! on the host stack; the shared epilogue drops the call frames first and pops the saved
//! registers second, and a paired `ret` unwinds neither because the parent body continues.

/// Maximum number of paired-call frames pending in one invocation.
///
/// A call site checks the host stack pointer against `CpuState::jit_host_limit` before pushing:
/// at the limit it takes the ordinary unpaired exit instead, so deeper recursion is slower but
/// never wrong (and never grows the host stack without bound).
pub(crate) const CAPACITY: u64 = 64;

/// The per-`run_block` call-pairing record plus the indirect dispatch context.
///
/// The generated code addresses it through `CpuState::jit_frame`; the fields are read with [`core::mem::offset_of!`]
/// in the compiler so the layout follows this definition. The frame is the natural place for
/// the dispatch table pointer and counters because it lives for the whole
/// invocation and is inherited by every chained block and host call, so the probe needs no
/// extra argument and no global.
///
/// # The return-context byte
///
/// [`CallFrame::ctx`] is the per-invocation *return context*: the liveness byte of the call site
/// whose continuation the function that is executing right now will return to. A paired `BL`
/// saves the caller's byte in `saved[depth]` and installs its own; a paired `RET x30` that
/// validates its link restores the saved byte, so the landing pad continues with the caller's
/// context. Zero means "that continuation provably reads no condition flags before writing them",
/// so a flag-pass-through region ending in that return may skip its NZCV pack; one means it may
/// read them, so the packs stay. The initial value is one: a function entered from the
/// dispatcher (or through a `BLR`, which has no shadow slot) returns through an unknown exit and
/// must stay conservative.
#[repr(C)]
pub struct CallFrame {
    /// The caller's return context saved by the call that pushed each entry.
    ///
    /// Only read by a paired return that matched its link, so a stale byte in a slot that no
    /// call pushed is never observed.
    saved: [u8; CAPACITY as usize],
    /// Base of the shadow-map dispatch table, or 0 when indirect dispatch is disabled.
    dispatch: u64,
    /// Indirect probes that jumped straight into a translated block.
    hits: u64,
    /// Indirect probes that fell back to the dispatcher.
    misses: u64,
    /// The monotone caller-liveness bit: 1 when a call site whose continuation reads flags has
    /// been translated, so a [crate::flags::FlagNeed::CallerLive] exit has to pack NZCV.
    caller_flags: u8,
    /// The return-context byte described above: 0 when the continuation this function returns to
    /// is flag-dead, 1 when it may read the flags or the entry path is not a known call site.
    ctx: u8,
    /// Entry point of the single-instruction helper trampoline, or 0 when this invocation
    /// cannot run one.
    ///
    /// Generated code loads it from the frame (`[frame + HELPER_STEP_OFF]`) instead of naming
    /// an absolute host address, so a translated block stays position-independent and a
    /// persistent cache image replays into another process. [`crate::helper`] documents the ABI.
    pub(crate) helper_step: u64,
    /// The helper context for this invocation, or null when the caller ran
    /// [`crate::T1::run_block`] without a memory object.
    pub(crate) helper: *mut crate::helper::HelperContext,
    /// Why the last helper call failed: 0 for none, otherwise a `FAULT_*` code.
    pub(crate) helper_fault: u64,
    /// Guest PC of the instruction a helper call failed on.
    pub(crate) helper_fault_pc: u64,
    /// Helper calls executed during this invocation.
    pub(crate) helper_calls: u64,
    /// The trap that ended a helper call, when `helper_fault` is the trap code.
    pub(crate) helper_trap: Option<rox_interp::Trap>,
    /// Guest instructions retired by this invocation's chained blocks.
    ///
    /// Only maintained when the translator was built with
    /// [crate::T1Config::count_retired]: every body entry adds its block's guest-instruction
    /// count, so a chained [crate::T1::run_block] call can report the whole chain's retired
    /// instructions to a system dispatcher.
    pub(crate) retired: u64,
    /// Retired-instruction ceiling for this invocation.
    ///
    /// A body entry whose running total would exceed it exits to the dispatcher at that
    /// block's own PC before executing it, so a chain never overshoots the caller's budget and
    /// never starves device polls or timer interrupts.
    pub(crate) limit: u64,
    /// Guest PC of the block whose body is executing.
    pub(crate) current_pc: u64,
    /// Guest instructions in that block (including a terminating `SVC`/`HLT`).
    pub(crate) current_insns: u64,
    /// The block-entry profile the translator is collecting ([crate::T1::enable_entry_profile]),
    /// or 0. Word 0 is the remaining entry budget, word `1 + slot` the count of block `slot`.
    pub(crate) profile: u64,
    /// The word a shared profile's counters charge their entry to
    /// ([crate::T1::share_entry_profile]): the budget word of the table for the translator's
    /// own runner, a detached runner's private allowance otherwise
    /// ([crate::T1Runner::grant_profile]). Only read by blocks translated with a shared
    /// profile on, which only run with it set.
    pub(crate) profile_budget: u64,
    /// Address of the NEON templates' floating-point lane constants
    /// (`crate::neon::fp_consts_addr`): loaded by the vector arithmetic result checks, so
    /// generated code stays position-independent.
    pub(crate) fp_consts: u64,
}

/// Byte offset of [`CallFrame::fp_consts`].
pub(crate) const FP_CONSTS_OFF: i32 = core::mem::offset_of!(CallFrame, fp_consts) as i32;

/// Byte offset of `CpuState::jit_frame`: the pointer to the running invocation's [`CallFrame`].
///
/// Generated code reaches the frame through the state pointer (`mov scratch, [rdi + this]`)
/// instead of keeping it in a host register, which leaves `rsi` free to be a guest home.
/// [`crate::compiler::call_block`] installs the pointer around every entry.
pub(crate) const FRAME_PTR_OFF: i32 = core::mem::offset_of!(rox_state::CpuState, jit_frame) as i32;

/// Byte offset of `CpuState::jit_host_sp`: the host stack pointer of this invocation's root
/// frame, which every exit to the dispatcher restores `rsp` to, discarding the pending
/// paired-call frames. Written by the root prologue. It lives in the state rather than the
/// frame so the epilogue needs no scratch register to reach it.
pub(crate) const HOST_SP_OFF: i32 = core::mem::offset_of!(rox_state::CpuState, jit_host_sp) as i32;

/// Byte offset of `CpuState::jit_host_limit`: the lowest host stack pointer a paired call may
/// push from ([`CAPACITY`] frames below the root frame). Written by the root prologue.
pub(crate) const HOST_LIMIT_OFF: i32 =
    core::mem::offset_of!(rox_state::CpuState, jit_host_limit) as i32;

/// Byte offset of `CpuState::jit_dispatch`: the invocation's copy of [`CallFrame::dispatch`],
/// which an indirect probe reads with one load off the state pointer.
/// [`crate::compiler::call_block`] installs it together with the frame pointer.
pub(crate) const DISPATCH_OFF: i32 =
    core::mem::offset_of!(rox_state::CpuState, jit_dispatch) as i32;

/// Byte offset of [`CallFrame::hits`].
pub(crate) const HITS_OFF: i32 = core::mem::offset_of!(CallFrame, hits) as i32;

/// Byte offset of [`CallFrame::misses`].
pub(crate) const MISSES_OFF: i32 = core::mem::offset_of!(CallFrame, misses) as i32;

/// Byte offset of [`CallFrame::helper_step`].
///
/// Generated code calls the trampoline through this slot, so the offset is part of the block
/// ABI exactly like the shadow-stack fields above.
pub(crate) const HELPER_STEP_OFF: i32 = core::mem::offset_of!(CallFrame, helper_step) as i32;

/// Byte offset of [`CallFrame::helper`].
pub(crate) const HELPER_OFF: i32 = core::mem::offset_of!(CallFrame, helper) as i32;

/// Byte offset of [`CallFrame::helper_fault`].
pub(crate) const HELPER_FAULT_OFF: i32 = core::mem::offset_of!(CallFrame, helper_fault) as i32;

/// Byte offset of [`CallFrame::helper_fault_pc`].
pub(crate) const HELPER_FAULT_PC_OFF: i32 =
    core::mem::offset_of!(CallFrame, helper_fault_pc) as i32;

/// Byte offset of [`CallFrame::retired`].
pub(crate) const RETIRED_OFF: i32 = core::mem::offset_of!(CallFrame, retired) as i32;

/// Byte offset of [`CallFrame::profile`].
pub(crate) const PROFILE_OFF: i32 = core::mem::offset_of!(CallFrame, profile) as i32;

/// Byte offset of [`CallFrame::profile_budget`].
pub(crate) const PROFILE_BUDGET_OFF: i32 = core::mem::offset_of!(CallFrame, profile_budget) as i32;

/// Byte offset of [`CallFrame::limit`].
pub(crate) const LIMIT_OFF: i32 = core::mem::offset_of!(CallFrame, limit) as i32;

/// Byte offset of [`CallFrame::current_pc`].
pub(crate) const CURRENT_PC_OFF: i32 = core::mem::offset_of!(CallFrame, current_pc) as i32;

/// Byte offset of [`CallFrame::current_insns`].
pub(crate) const CURRENT_INSNS_OFF: i32 = core::mem::offset_of!(CallFrame, current_insns) as i32;

impl core::fmt::Debug for CallFrame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CallFrame")
            .field("hits", &self.hits)
            .field("misses", &self.misses)
            .field("retired", &self.retired)
            .field("helper_calls", &self.helper_calls)
            .finish()
    }
}

impl CallFrame {
    /// A frame with no pending call, the given dispatch table base and the current
    /// caller-liveness bit.
    pub fn new(dispatch: u64, caller_flags: bool) -> CallFrame {
        CallFrame {
            saved: [0; CAPACITY as usize],
            dispatch,
            hits: 0,
            misses: 0,
            caller_flags: u8::from(caller_flags),
            // A dispatcher entry has no known call site above it, so its return must stay
            // conservative until a paired call installs a byte.
            ctx: 1,
            helper_step: crate::helper::step_trampoline as usize as u64,
            helper: core::ptr::null_mut(),
            helper_fault: crate::helper::FAULT_NONE,
            helper_fault_pc: 0,
            helper_calls: 0,
            helper_trap: None,
            retired: 0,
            limit: u64::MAX,
            current_pc: 0,
            current_insns: 0,
            profile: 0,
            profile_budget: 0,
            fp_consts: crate::neon::fp_consts_addr(),
        }
    }

    /// Reset this frame to the state [CallFrame::new] would give it.
    ///
    /// A dispatcher that runs one block per guest instruction reuses a single frame instead of
    /// building one per call: the host stack record and the return-context bytes are dead
    /// between invocations (the root prologue writes the former on every entry), so only the per-invocation fields have to be re-initialised.
    pub(crate) fn begin(&mut self, dispatch: u64, caller_flags: bool) {
        self.dispatch = dispatch;
        self.hits = 0;
        self.misses = 0;
        self.caller_flags = u8::from(caller_flags);
        // A dispatcher entry has no known call site above it, so its return must stay
        // conservative until a paired call installs a byte.
        self.ctx = 1;
        self.helper_step = crate::helper::step_trampoline as usize as u64;
        self.helper = core::ptr::null_mut();
        self.helper_fault = crate::helper::FAULT_NONE;
        self.helper_fault_pc = 0;
        self.helper_calls = 0;
        self.helper_trap = None;
        self.retired = 0;
        self.limit = u64::MAX;
        self.current_pc = 0;
        self.current_insns = 0;
        self.profile = 0;
        self.profile_budget = 0;
        self.fp_consts = crate::neon::fp_consts_addr();
    }

    /// Reset this frame for a single-step dispatch.
    ///
    /// A block compiled with [crate::T1Config::single_step] is entered at its root only: it has
    /// no chain site, no paired call and no shadow-map probe, and its retired counter is off.
    /// The generated code therefore never reads `host_sp`, `host_limit`, `saved`, `dispatch`, `hits`,
    /// `misses`, `retired`, `limit`, `current_pc` or `current_insns`, so a dispatcher that
    /// runs one such block per guest instruction only has to install the fields the helper
    /// call and the exit path do read. That turns a seventeen-field reset into eight.
    pub(crate) fn begin_single_step(&mut self) {
        // A dispatcher entry has no known call site above it, so its return must stay
        // conservative until a paired call installs a byte (there is none in a single-step
        // block, but the exit path still reads the byte).
        self.ctx = 1;
        self.helper_step = crate::helper::step_trampoline as usize as u64;
        self.helper = core::ptr::null_mut();
        self.helper_fault = crate::helper::FAULT_NONE;
        self.helper_fault_pc = 0;
        self.helper_calls = 0;
        self.helper_trap = None;
    }

    /// Install the helper context for this invocation.
    pub(crate) fn set_helper(&mut self, context: *mut crate::helper::HelperContext) {
        self.helper = context;
        self.helper_fault = crate::helper::FAULT_NONE;
        self.helper_fault_pc = 0;
        self.helper_trap = None;
    }

    /// The fault recorded by the last helper call, if one failed.
    ///
    /// `None` means every helper call of this invocation executed its instruction.
    pub(crate) fn helper_failure(&self) -> Option<(u64, Option<rox_interp::Trap>)> {
        match self.helper_fault {
            crate::helper::FAULT_NONE => None,
            crate::helper::FAULT_NO_CONTEXT => Some((self.helper_fault_pc, None)),
            _ => Some((self.helper_fault_pc, self.helper_trap)),
        }
    }

    /// Base of the shadow-map dispatch table this invocation probes (0 when disabled).
    pub(crate) fn dispatch_base(&self) -> u64 {
        self.dispatch
    }

    /// Indirect probes that hit during this invocation.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Indirect probes that missed during this invocation.
    pub fn misses(&self) -> u64 {
        self.misses
    }
}

impl Default for CallFrame {
    fn default() -> Self {
        CallFrame::new(0, false)
    }
}
