//! Errors produced by the builder, the mutation API and the verifier.
//!
//! Every error carries a machine-checkable kind plus a human-readable message. The IR never
//! asserts or panics on malformed input: bad indices, impossible types and broken dominance are
//! reported as errors.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// The category of an IR error.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IrErrorKind {
    /// A block index does not name a block.
    InvalidBlock,
    /// A value index does not name a value.
    InvalidValue,
    /// An instruction index does not name a live instruction.
    InvalidInst,
    /// A state-map index does not name a map.
    InvalidStateMap,
    /// A recovery-map index does not name a map.
    InvalidRecoveryMap,
    /// A guest-state key is not architecturally valid.
    InvalidStateKey,
    /// A constant is not canonical for its type, or its kind does not match.
    InvalidConstant,
    /// An instruction kind has the wrong presence of a result value.
    ResultMismatch,
    /// Two types that must be equal are not.
    TypeMismatch,
    /// A terminator or branch argument list has the wrong length.
    ArityMismatch,
    /// An operand names a value that has not been defined.
    UndefinedValue,
    /// An operand names a value whose definition has been deleted.
    DeadValue,
    /// A value's definition does not dominate one of its uses.
    NotDominated,
    /// A value is defined twice, or an instruction appears in two blocks.
    DuplicateDefinition,
    /// A block has no terminator where one is required.
    MissingTerminator,
    /// A block already has a terminator.
    AlreadyTerminated,
    /// The selected block is already terminated and can no longer accept instructions.
    BlockTerminated,
    /// A state map names a key more than once.
    DuplicateStateEntry,
    /// A state map does not name every guest register that is live on exit.
    MissingLiveState,
    /// A memory operation has an invalid size, sign or alias attribute.
    InvalidMemoryAccess,
    /// A branch target or argument list is not well formed.
    InvalidTerminator,
    /// A block parameter cannot be removed while the block is the entry block.
    InvalidBlockParam,
    /// An instruction cannot be removed because its result still has uses.
    InstInUse,
    /// A mutation was attempted with an index that is out of range.
    OutOfRange,
    /// A pass reached a state it cannot handle without corrupting the IR.
    PassFailure,
    /// The pass pipeline was aborted because its optimisation fuel ran out.
    FuelExhausted,
}

impl IrErrorKind {
    /// A stable machine-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            IrErrorKind::InvalidBlock => "invalid-block",
            IrErrorKind::InvalidValue => "invalid-value",
            IrErrorKind::InvalidInst => "invalid-inst",
            IrErrorKind::InvalidStateMap => "invalid-state-map",
            IrErrorKind::InvalidRecoveryMap => "invalid-recovery-map",
            IrErrorKind::InvalidStateKey => "invalid-state-key",
            IrErrorKind::InvalidConstant => "invalid-constant",
            IrErrorKind::ResultMismatch => "result-mismatch",
            IrErrorKind::TypeMismatch => "type-mismatch",
            IrErrorKind::ArityMismatch => "arity-mismatch",
            IrErrorKind::UndefinedValue => "undefined-value",
            IrErrorKind::DeadValue => "dead-value",
            IrErrorKind::NotDominated => "not-dominated",
            IrErrorKind::DuplicateDefinition => "duplicate-definition",
            IrErrorKind::MissingTerminator => "missing-terminator",
            IrErrorKind::AlreadyTerminated => "already-terminated",
            IrErrorKind::BlockTerminated => "block-terminated",
            IrErrorKind::DuplicateStateEntry => "duplicate-state-entry",
            IrErrorKind::MissingLiveState => "missing-live-state",
            IrErrorKind::InvalidMemoryAccess => "invalid-memory-access",
            IrErrorKind::InvalidTerminator => "invalid-terminator",
            IrErrorKind::InvalidBlockParam => "invalid-block-param",
            IrErrorKind::InstInUse => "inst-in-use",
            IrErrorKind::OutOfRange => "out-of-range",
            IrErrorKind::PassFailure => "pass-failure",
            IrErrorKind::FuelExhausted => "fuel-exhausted",
        }
    }
}

/// One IR error.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IrError {
    kind: IrErrorKind,
    message: String,
}

impl IrError {
    /// Creates an error.
    pub fn new(kind: IrErrorKind, message: impl Into<String>) -> Self {
        IrError {
            kind,
            message: message.into(),
        }
    }

    /// The machine-checkable category.
    pub const fn kind(&self) -> IrErrorKind {
        self.kind
    }

    /// The human-readable message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}

impl core::error::Error for IrError {}

/// The complete set of verifier complaints for one function.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct VerifyErrors {
    errors: Vec<IrError>,
}

impl VerifyErrors {
    /// Builds a report from a list of errors.
    pub fn new(errors: Vec<IrError>) -> Self {
        VerifyErrors { errors }
    }

    /// The individual errors, in discovery order.
    pub fn errors(&self) -> &[IrError] {
        &self.errors
    }

    /// Whether verification succeeded.
    pub fn is_empty(&self) -> bool {
        self.errors.is_empty()
    }

    /// Number of errors.
    pub fn len(&self) -> usize {
        self.errors.len()
    }

    /// Iterates the errors.
    pub fn iter(&self) -> core::slice::Iter<'_, IrError> {
        self.errors.iter()
    }

    /// Whether any error has the given kind.
    pub fn contains_kind(&self, kind: IrErrorKind) -> bool {
        self.errors.iter().any(|error| error.kind == kind)
    }

    /// A compact `kind: message` rendering, one error per line.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for (index, error) in self.errors.iter().enumerate() {
            if index != 0 {
                out.push('\n');
            }
            out.push_str(&error.to_string());
        }
        out
    }
}

impl fmt::Display for VerifyErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} verification error(s)", self.errors.len())?;
        for error in &self.errors {
            write!(f, "\n  {error}")?;
        }
        Ok(())
    }
}

impl core::error::Error for VerifyErrors {}

impl From<IrError> for VerifyErrors {
    fn from(error: IrError) -> Self {
        VerifyErrors {
            errors: alloc::vec![error],
        }
    }
}
