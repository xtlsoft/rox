//! Pass infrastructure: the `Pass` trait, fuel, kill switches and outcomes.
//!
//! Every pass consumes optimisation fuel per IR unit it looks at. Fuel exhaustion is a normal
//! outcome, not an error: the pass stops at a unit boundary, reports `exhausted`, and the manager
//! stops the pipeline. This is what lets the differential fuzzer bisect a miscompile by shrinking
//! a per-pass budget instead of disabling whole passes.

use core::fmt;

use alloc::string::String;
use rox_ir::{Function, IrError};

/// The identity of a pass, used by kill switches and reports.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PassKind {
    /// Integer constant folding and algebraic identities.
    ConstantFold,
    /// Dead pure-instruction elimination.
    Dce,
    /// Copy and block-parameter coalescing.
    Coalesce,
    /// Sink a flag producer next to its single consumer.
    FlagSink,
}

impl PassKind {
    /// Stable name used in reports and command-line kill switches.
    pub const fn name(self) -> &'static str {
        match self {
            PassKind::ConstantFold => "const-fold",
            PassKind::Dce => "dce",
            PassKind::Coalesce => "coalesce",
            PassKind::FlagSink => "flag-sink",
        }
    }

    const fn bit(self) -> u8 {
        match self {
            PassKind::ConstantFold => 1 << 0,
            PassKind::Dce => 1 << 1,
            PassKind::Coalesce => 1 << 2,
            PassKind::FlagSink => 1 << 3,
        }
    }
}

impl fmt::Display for PassKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A set of enabled passes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PassSet(u8);

impl PassSet {
    /// The empty set.
    pub const fn none() -> Self {
        PassSet(0)
    }

    /// Every pass known to the manager.
    pub const fn all() -> Self {
        PassSet(0x0f)
    }

    /// Whether a pass is in the set.
    pub const fn contains(self, kind: PassKind) -> bool {
        self.0 & kind.bit() != 0
    }

    /// Returns the set with `kind` enabled.
    pub const fn with(mut self, kind: PassKind) -> Self {
        self.0 |= kind.bit();
        self
    }

    /// Returns the set with `kind` disabled.
    pub const fn without(mut self, kind: PassKind) -> Self {
        self.0 &= !kind.bit();
        self
    }

    /// Whether no pass is enabled.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// A fuel budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fuel {
    capacity: u64,
    remaining: u64,
}

impl Fuel {
    /// Creates a budget of `capacity` units.
    pub const fn new(capacity: u64) -> Self {
        Fuel {
            capacity,
            remaining: capacity,
        }
    }

    /// The original capacity.
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Units still available.
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Units consumed so far.
    pub const fn consumed(&self) -> u64 {
        self.capacity - self.remaining
    }

    /// Whether the budget is exhausted.
    pub const fn is_exhausted(&self) -> bool {
        self.remaining == 0
    }

    /// Charges `units`. Returns `false` and clamps to zero when the budget is insufficient.
    pub fn charge(&mut self, units: u64) -> bool {
        if units <= self.remaining {
            self.remaining -= units;
            true
        } else {
            self.remaining = 0;
            false
        }
    }
}

/// Per-pass execution context.
#[derive(Debug)]
pub struct PassContext<'a> {
    fuel: &'a mut Fuel,
}

impl<'a> PassContext<'a> {
    /// Creates a context over `fuel`.
    pub fn new(fuel: &'a mut Fuel) -> Self {
        PassContext { fuel }
    }

    /// Charges fuel. A pass must stop when this returns `false`.
    pub fn charge(&mut self, units: u64) -> bool {
        self.fuel.charge(units)
    }

    /// Fuel left in the shared budget.
    pub fn remaining(&self) -> u64 {
        self.fuel.remaining()
    }
}

/// What a pass did.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PassOutcome {
    /// Whether the pass changed the IR.
    pub changed: bool,
    /// Whether the pass ran out of fuel.
    pub exhausted: bool,
}

impl PassOutcome {
    /// A completed pass with no changes.
    pub const fn unchanged() -> Self {
        PassOutcome {
            changed: false,
            exhausted: false,
        }
    }

    /// A completed pass that changed the IR.
    pub const fn changed() -> Self {
        PassOutcome {
            changed: true,
            exhausted: false,
        }
    }

    /// A pass that stopped because fuel ran out.
    pub const fn exhausted(changed: bool) -> Self {
        PassOutcome {
            changed,
            exhausted: true,
        }
    }
}

/// A pass over one IR function.
pub trait Pass {
    /// The pass identity.
    fn kind(&self) -> PassKind;

    /// Runs the pass. The manager supplies the shared fuel context.
    fn run(
        &mut self,
        function: &mut Function,
        context: &mut PassContext<'_>,
    ) -> Result<PassOutcome, IrError>;
}

/// A pass failure, tagged with the pass that produced it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassError {
    kind: PassKind,
    error: IrError,
}

impl PassError {
    /// Creates a tagged error.
    pub fn new(kind: PassKind, error: IrError) -> Self {
        PassError { kind, error }
    }

    /// The failing pass.
    pub const fn kind(&self) -> PassKind {
        self.kind
    }

    /// The underlying IR error.
    pub const fn error(&self) -> &IrError {
        &self.error
    }
}

impl fmt::Display for PassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed: {}", self.kind, self.error)
    }
}

impl core::error::Error for PassError {}

/// A short human-readable description of a pass pipeline, for logs.
pub fn pipeline_text(set: PassSet) -> String {
    let mut out = String::new();
    for kind in [
        PassKind::ConstantFold,
        PassKind::Dce,
        PassKind::Coalesce,
        PassKind::FlagSink,
    ] {
        if set.contains(kind) {
            if !out.is_empty() {
                out.push(',');
            }
            out.push_str(kind.name());
        }
    }
    out
}
