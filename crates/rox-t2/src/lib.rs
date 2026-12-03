//! T2: the optimising region compiler and AOT foundation.
//!
//! This crate currently contains the first T2 pass pipeline over `rox_ir`:
//!
//! * `ConstantFold` — integer folding and x86-relevant algebraic identities;
//! * `DeadCodeElimination` — removes unused pure instructions;
//! * `CoalesceBlockParams` — removes identical-value block parameters/copies;
//! * `FlagRematerialisation` — sinks a single-use `nzcv` producer next to its consumer;
//! * `PassManager` — ordered passes, kill switches, shared optimisation fuel and fixed-point
//!   rounds.
//!
//! It also fixes the boundary to the backend: `isel` documents the x86 instruction-selector
//! interface, `regalloc` documents the `regalloc2` interface, and `regalloc_linear` implements
//! the small linear-scan allocator the executable integer backend actually uses. Both are stubs in this slice and
//! return explicit errors; neither is on a correctness-critical path. `regalloc2` is deliberately
//! not a dependency yet (see the task: only adopt it when its API is stable and the freestanding
//! `no_std` build works).
//!
//! # Next integration step
//!
//! The T2 lifter will consume `rox-sem`, emit one verified `rox_ir::Function` per hot region, and
//! call:
//!
//! ```text
//! lift -> verify -> PassManager::run -> verify -> InstructionSelector::select
//!      -> RegisterAllocator::allocate -> rox-asm emission -> code cache / AOT
//! ```
//!
//! The differential test in this crate's unit tests drives random verified IR through the pass
//! manager with random fuel and checks both the verifier and a small test-only interpreter. That
//! is the correctness gate the lifter will inherit; it is why every pass has a kill switch and
//! every pass consumes fuel.

#![no_std]
// The backend's executable-memory runner needs mmap/mprotect and an indirect call. Everything
// else is safe code; the backend module opts back into unsafe locally.
#![deny(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod backend;
pub mod coalesce;
pub mod dce;
pub mod flags;
pub mod fold;
mod fuse;
pub mod guard;
mod helper;
pub mod isel;
pub mod lifter;
pub mod manager;
pub mod pass;
pub mod regalloc;
pub mod regalloc_linear;
pub mod region;
mod sve;

pub use coalesce::CoalesceBlockParams;
pub use dce::DeadCodeElimination;
pub use flags::FlagRematerialisation;
pub use fold::ConstantFold;
pub use guard::{MemoryGuard, ProbeThunk};
pub use isel::{
    HostTier, InstructionSelector, MachineInst, MachineOpcode, MachineOperand, RecoverySite,
    SelectError, SelectedRegion, SelectionOptions, StateSite,
};
pub use manager::{PassManager, PassReport, PassRun};
pub use pass::{Fuel, Pass, PassContext, PassError, PassKind, PassOutcome, PassSet, pipeline_text};
pub use regalloc::{
    ExitConstraint, FixedUse, LiveRange, RegAllocError, RegAllocInput, RegAllocOutput, RegClass,
    Regalloc2Stub, RegisterAllocator, SpillSlot,
};
pub use regalloc_linear::{ALLOCATABLE, AllocKind, AllocStats, Allocation, Liveness, ValueHome};
#[doc(hidden)]
pub use sve::step_descriptor as native_sve_step;

/// The helper id the lifter uses for a native SVE step (tests inspect it).
#[doc(hidden)]
pub const NATIVE_SVE_HELPER_ID: u32 = helper::NATIVE_SVE_HELPER_ID;

#[cfg(test)]
mod tests;
