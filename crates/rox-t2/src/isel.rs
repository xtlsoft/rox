//! x86-64 instruction selection interface (stub).
//!
//! This module fixes the interface the real selector will implement; it deliberately does not
//! select anything yet. The intended pipeline for one verified `rox_ir::Function` is:
//!
//! 1. Verify the function. Selection never runs on invalid IR.
//! 2. Walk blocks in order and select each instruction's DAG with x86 addressing-mode folding
//!    (load-op fusion, SIB for shifted/extended offsets), choosing flag-free forms while an
//!    `nzcv` value is live (docs/design/02 §3).
//! 3. Record a `RecoverySite` for every guest-memory operation and a `StateSite` for every exit.
//!    Code offsets are assigned by the emitter, after register allocation.
//! 4. Allow `rox-asm` to relax branch displacements and resolve helper relocations.
//!
//! Register allocation (see `crate::regalloc`) runs between selection and emission. The selected
//! region uses virtual registers or physical registers only where a constraint is mandatory
//! (RAX/RCX/RDX for `mul`/`div`/shifts/`cmov`-adjacent forms, and the T1 register map at exits).
//! The host tier is an input because AVX2/AVX-512/APX change both opcode choice and register count.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use rox_asm::Reg;
use rox_ir::{BlockId, Function, RecoveryMapId, StateMapId, VerifyErrors};

/// The x86 host feature tier the selector targets.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum HostTier {
    /// x86-64-v3 (AVX2, BMI2, AES-NI).
    #[default]
    V3,
    /// x86-64-v4 (AVX-512).
    V4,
    /// APX/AVX10 hosts with 32 GPRs and no-flags forms.
    Apx,
}

/// Selection options.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SelectionOptions {
    /// Host feature tier.
    pub host: HostTier,
    /// Prefer code size over latency.
    pub optimize_for_size: bool,
    /// Assume NZCV is dead across BL/BLR/RET (the `abi-flags` mode).
    pub abi_flags: bool,
}

/// One selected x86 opcode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MachineOpcode {
    /// Register or immediate move.
    Mov,
    /// Add.
    Add,
    /// Subtract.
    Sub,
    /// Bitwise and.
    And,
    /// Bitwise or.
    Or,
    /// Bitwise exclusive or.
    Xor,
    /// Compare.
    Cmp,
    /// Test.
    Test,
    /// Load effective address.
    Lea,
    /// Load from guest memory.
    Load,
    /// Store to guest memory.
    Store,
    /// Conditional jump.
    CondJump,
    /// Unconditional jump.
    Jump,
    /// Call a helper or guest target.
    Call,
    /// Return.
    Ret,
}

/// A selected machine operand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MachineOperand {
    /// A physical or virtual register.
    Reg(Reg),
    /// An immediate.
    Imm(i64),
    /// A guest-memory reference with a base register and displacement.
    GuestMem {
        /// Base register holding the guest address.
        base: Reg,
        /// Constant displacement.
        disp: i64,
        /// Access size in bytes.
        size: u8,
    },
    /// A target block within the region.
    Block(BlockId),
}

/// One selected x86 instruction.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MachineInst {
    /// Opcode.
    pub opcode: MachineOpcode,
    /// Operands in Intel order (destination first where applicable).
    pub operands: Vec<MachineOperand>,
}

/// A memory access that needs a recovery map at a code offset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RecoverySite {
    /// Byte offset in the emitted code, filled in by the emitter.
    pub offset: u32,
    /// Recovery map for the access.
    pub map: RecoveryMapId,
}

/// An exit that needs a state map at a code offset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StateSite {
    /// Byte offset in the emitted code, filled in by the emitter.
    pub offset: u32,
    /// State map for the exit.
    pub map: StateMapId,
}

/// The output of instruction selection, before register allocation and emission.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct SelectedRegion {
    /// Selected machine instructions in original block order.
    pub insts: Vec<MachineInst>,
    /// Recovery-map sites.
    pub recoveries: Vec<RecoverySite>,
    /// Exit state-map sites.
    pub states: Vec<StateSite>,
}

/// A selection failure.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SelectError {
    /// The selector is not implemented in this slice.
    Unimplemented,
    /// The input function failed verification.
    VerificationFailed(VerifyErrors),
    /// An IR operation has no selection for the chosen host tier.
    Unsupported(String),
}

impl fmt::Display for SelectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SelectError::Unimplemented => f.write_str("instruction selector is not implemented"),
            SelectError::VerificationFailed(errors) => write!(f, "invalid IR: {errors}"),
            SelectError::Unsupported(what) => write!(f, "unsupported operation: {what}"),
        }
    }
}

impl core::error::Error for SelectError {}

/// The instruction selector.
#[derive(Clone, Debug)]
pub struct InstructionSelector<'a> {
    function: &'a Function,
    options: SelectionOptions,
}

impl<'a> InstructionSelector<'a> {
    /// Creates a selector for a verified function.
    pub const fn new(function: &'a Function, options: SelectionOptions) -> Self {
        InstructionSelector { function, options }
    }

    /// The function being selected.
    pub const fn function(&self) -> &'a Function {
        self.function
    }

    /// The options.
    pub const fn options(&self) -> SelectionOptions {
        self.options
    }

    /// Selects the whole function.
    ///
    /// The real implementation will emit one `MachineInst` per IR instruction (or fewer after
    /// load-op folding), record recovery/state sites, and leave branch displacements to
    /// `rox-asm`. This slice only verifies the input and reports `Unimplemented`.
    pub fn select(&self) -> Result<SelectedRegion, SelectError> {
        self.function
            .verify()
            .map_err(SelectError::VerificationFailed)?;
        Err(SelectError::Unimplemented)
    }
}
