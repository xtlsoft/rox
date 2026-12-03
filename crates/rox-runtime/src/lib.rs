//! Freestanding execution runtime: CpuState, entry/exit and helper stubs (asm), dispatcher,
//! tier-up, safepoints, precise-fault recovery and the platform trait (map memory, take
//! faults, time, cross-CPU kicks). The same runtime is used by Linux user mode, softmmu system
//! mode and the in-VM runtime.
//!
//! Wave 1 delivers four pieces:
//!
//! - [Platform]: the entire host interface (reserve/map/protect guest memory, monotonic
//!   time and counter, cross-CPU kick, fatal). StdPlatform (compiled for tests and with
//!   the std feature) is the test and command-line implementation; system mode and the
//!   in-VM runtime bring their own.
//! - [Dispatcher]: owns a CpuState, a Memory and a Persona, steps one instruction at a time
//!   or for a bounded slice, and reports [RunOutcome] (exit, trap, budget, safepoint).
//!   Wave 1 steps the T0 interpreter through [T0Interpreter]; the [Executor] trait is the
//!   seam where T1 plugs in.
//! - [Safepoint]: the flag that lets a signal handler or another thread park a running
//!   guest at its next instruction boundary.
//! - [HelperTable] and [Helper]: the runtime-helper ABI used by generated code, with the
//!   SysV calling convention (CpuState pointer in RDI, arguments in RSI/RDX/RCX/R8, result
//!   in RAX) written down in the module documentation.
//!
//! Nothing here is Linux-specific. The crate is no_std; enable the std feature (or run the
//! tests) to compile StdPlatform.

#![no_std]

extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

pub mod dispatcher;
pub mod helper;
pub mod platform;
pub mod safepoint;
#[cfg(any(test, feature = "std"))]
pub mod std_platform;
pub mod trap;

pub use dispatcher::{Dispatcher, DynMemory, Executor, T0Interpreter};
pub use helper::{Helper, HelperAbi, HelperFault, HelperFn, HelperResult, HelperTable};
pub use platform::{CpuId, Platform, PlatformError, Prot, Region};
pub use safepoint::{Safepoint, SafepointHandle};
#[cfg(any(test, feature = "std"))]
pub use std_platform::StdPlatform;
pub use trap::{ExitStatus, RunOutcome, TrapExt};

#[cfg(test)]
mod tests {
    /// The cache crate repeats the address-space layout so that it can build without the
    /// loader crate. If the contract ever moves, this test fails instead of the code cache
    /// silently mapping the wrong range.
    #[test]
    fn cache_layout_matches_the_memory_contract() {
        assert_eq!(rox_cache::layout::CODE_END, rox_mem::CODE_END);
        assert_eq!(rox_cache::layout::SHADOW_BASE, rox_mem::SHADOW_BASE);
        assert_eq!(rox_cache::layout::SHADOW_END, rox_mem::SHADOW_END);
        assert_eq!(rox_cache::layout::CACHE_BASE, rox_mem::CACHE_BASE);
        assert_eq!(rox_cache::layout::CACHE_END, rox_mem::CACHE_END);
    }
}
