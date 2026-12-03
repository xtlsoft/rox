//! Register allocation interface (stub; `regalloc2` not wired in yet).
//!
//! The design calls for `regalloc2` with fixed-register constraints and T1-map conformance at
//! region exits (docs/design/02 §2.1, docs/design/04 §3). This module documents and types the
//! boundary without adding the dependency: `regalloc2` is only adopted once its API is stable and
//! it builds in the freestanding `no_std` core on the pinned toolchain.
//!
//! Inputs are physical-register-aware live ranges over the selected machine instruction stream.
//! Outputs assign a physical register to each range or a spill slot. Pinned uses (RAX/RCX/RDX and
//! the T1 map at exits) are constraints, not hints. The post-allocation pass in `rox-t2` folds
//! spill reloads into memory operands, which is why spill slots are described by size/alignment
//! rather than by absolute stack offsets.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use rox_asm::Reg;

/// The register file a live range may use.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RegClass {
    /// General-purpose register.
    Gpr,
    /// Vector register (xmm/ymm/zmm).
    Vector,
}

/// A live range over machine-instruction indices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LiveRange {
    /// Register class.
    pub class: RegClass,
    /// First instruction index (inclusive).
    pub begin: u32,
    /// Last instruction index (exclusive).
    pub end: u32,
    /// Mandatory physical register, if any.
    pub fixed: Option<Reg>,
    /// Preferred physical register, if any.
    pub hint: Option<Reg>,
    /// Whether spilling this range is especially cheap.
    pub rematerialisable: bool,
}

/// A read or write at a fixed register.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FixedUse {
    /// Instruction index.
    pub inst: u32,
    /// Required register.
    pub reg: Reg,
    /// Whether the instruction reads it.
    pub read: bool,
    /// Whether the instruction writes it.
    pub write: bool,
}

/// A guest register that must live in a specific host register at a region exit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExitConstraint {
    /// Guest GPR index (0..30, or 31 for SP).
    pub guest: u8,
    /// Host register from the T1 map.
    pub host: Reg,
}

/// A spill slot description.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SpillSlot {
    /// Slot size in bytes.
    pub size: u8,
    /// Required alignment in bytes.
    pub align: u8,
}

/// Register-allocation input.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct RegAllocInput {
    /// Number of machine instructions.
    pub inst_count: u32,
    /// Live ranges.
    pub live_ranges: Vec<LiveRange>,
    /// Fixed-register uses.
    pub fixed_uses: Vec<FixedUse>,
    /// T1-map conformance at exits.
    pub exits: Vec<ExitConstraint>,
}

/// Register-allocation output.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct RegAllocOutput {
    /// One assignment per input live range; `None` means spilled.
    pub assignments: Vec<Option<Reg>>,
    /// Spill slots, indexed by the range's spill number.
    pub spills: Vec<SpillSlot>,
}

/// A register-allocation failure.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RegAllocError {
    /// The allocator is not implemented in this slice.
    Unimplemented,
    /// The input is internally inconsistent.
    InvalidInput(String),
}

impl fmt::Display for RegAllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegAllocError::Unimplemented => f.write_str("register allocator is not implemented"),
            RegAllocError::InvalidInput(message) => {
                write!(f, "invalid register-allocation input: {message}")
            }
        }
    }
}

impl core::error::Error for RegAllocError {}

/// The allocator boundary.
pub trait RegisterAllocator {
    /// Allocates registers for `input`.
    fn allocate(&mut self, input: &RegAllocInput) -> Result<RegAllocOutput, RegAllocError>;
}

/// Placeholder for the eventual `regalloc2` wrapper.
///
/// It exists so that the pipeline can name the boundary and so tests can assert the documented
/// `Unimplemented` behaviour. Do not replace this with a hand-written allocator: the design uses
/// `regalloc2` specifically to keep allocation quality high without owning the algorithm.
#[derive(Clone, Copy, Debug, Default)]
pub struct Regalloc2Stub;

impl RegisterAllocator for Regalloc2Stub {
    fn allocate(&mut self, _input: &RegAllocInput) -> Result<RegAllocOutput, RegAllocError> {
        Err(RegAllocError::Unimplemented)
    }
}
