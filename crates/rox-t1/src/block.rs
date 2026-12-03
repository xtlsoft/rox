//! What `T1::compile` returns and how a translated block reports back.

/// Why a translated block stopped on its last guest instruction.
///
/// The kind is advisory: it describes the guest instruction the block ended on, so a
/// dispatcher can pick a fast path (chain a direct branch, call the syscall layer, stop the
/// thread) without decoding the last word again. It never affects correctness.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockKind {
    /// The block hit the instruction limit without meeting a terminator, so it falls through.
    FallThrough,
    /// The block ended on a direct branch: `B`, `B.cond`, `CBZ`, `CBNZ`, `TBZ` or `TBNZ`.
    Branch,
    /// The block ended on an indirect branch: `BR` or `RET`.
    Indirect,
    /// The block ended on a call: `BL` or `BLR` (the link register was written).
    Call,
    /// The block ended on `SVC`.
    Syscall,
    /// The block ended on `HLT` (a harness/hypervisor stop, not a guest instruction).
    Halt,
}

impl BlockKind {
    /// Stable one-byte encoding used by the persistent cache format.
    ///
    /// The values are part of the on-disk format: appending a kind is fine, changing an
    /// existing value is not.
    pub const fn as_u8(self) -> u8 {
        match self {
            BlockKind::FallThrough => 0,
            BlockKind::Branch => 1,
            BlockKind::Indirect => 2,
            BlockKind::Call => 3,
            BlockKind::Syscall => 4,
            BlockKind::Halt => 5,
        }
    }

    /// Decode a [`BlockKind::as_u8`] value, or `None` for an unknown tag.
    pub const fn from_u8(value: u8) -> Option<BlockKind> {
        match value {
            0 => Some(BlockKind::FallThrough),
            1 => Some(BlockKind::Branch),
            2 => Some(BlockKind::Indirect),
            3 => Some(BlockKind::Call),
            4 => Some(BlockKind::Syscall),
            5 => Some(BlockKind::Halt),
            _ => None,
        }
    }
}

/// How a block finished, decoded from the exit code it returns in `RAX`.
///
/// In all three cases the block has already written `CpuState::pc`; the value here is that
/// same `pc`, so a caller does not need to touch the state to know where to go next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockExit {
    /// Keep executing at this guest PC: a fall-through, a taken or not-taken direct branch, an
    /// indirect branch, a return, or a completed call.
    NextPc(u64),
    /// The guest executed `SVC`. `pc` is the address of the `SVC` itself (as in T0), so the
    /// syscall layer can emulate the call and then advance `pc` past it.
    Syscall {
        /// Guest address of the `SVC` instruction.
        pc: u64,
    },
    /// The guest executed `HLT`; `pc` is the address of the `HLT`.
    Stop {
        /// Guest address of the `HLT` instruction.
        pc: u64,
    },
}

impl BlockExit {
    /// The guest PC the block left in `CpuState::pc`, whatever the exit kind.
    pub const fn pc(self) -> u64 {
        match self {
            BlockExit::NextPc(pc) | BlockExit::Syscall { pc } | BlockExit::Stop { pc } => pc,
        }
    }

    /// Whether the dispatcher should run another block (`NextPc`).
    pub const fn is_continue(self) -> bool {
        matches!(self, BlockExit::NextPc(_))
    }
}

/// A translated guest block living in a [`rox_cache::Cache`].
///
/// The value is a handle: the bytes live in the cache and stay valid until the range is
/// invalidated and reclaimed. It is deliberately `Copy` but not `Send`: the code cache is
/// process-wide, but a block should be published to other threads through the dispatcher (or
/// the shadow map), not passed around as a raw pointer.
#[derive(Clone, Copy, Debug)]
pub struct TranslatedBlock {
    /// Host address of the first byte of generated code (the executable view of the cache).
    pub entry: *const u8,
    /// Guest address of the first translated instruction.
    pub guest_pc: u64,
    /// Number of guest bytes covered (always a multiple of four).
    pub guest_bytes: u64,
    /// Guest instruction the block ended on.
    pub kind: BlockKind,
}

impl TranslatedBlock {
    /// The entry point as an integer, for logging and for diagnostics.
    pub fn entry_addr(&self) -> u64 {
        self.entry as usize as u64
    }

    /// Number of guest instructions in the block.
    pub fn guest_insns(&self) -> u64 {
        self.guest_bytes / 4
    }
}
