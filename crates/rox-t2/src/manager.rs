//! The pass manager: ordered passes, kill switches, fuel and fixed-point rounds.
//!
//! The manager runs enabled passes in a stable order, repeating up to `max_rounds` while the
//! previous round changed something. Fuel is shared by all passes and rounds. A pass that reports
//! exhaustion stops the whole pipeline; the report says how far it got and how much fuel remains.
//!
//! Passes assume verified input and do not re-verify after every step. Callers must `verify`
//! before the first run and again after the last one; the differential test does exactly that.
//! This keeps verification out of the hot pipeline while still making the contract explicit.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use rox_ir::Function;

use crate::coalesce::CoalesceBlockParams;
use crate::dce::DeadCodeElimination;
use crate::flags::FlagRematerialisation;
use crate::fold::ConstantFold;
use crate::pass::{Fuel, Pass, PassContext, PassError, PassKind, PassSet};

/// One pass execution record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PassRun {
    /// The pass that ran.
    pub kind: PassKind,
    /// Whether it changed the IR.
    pub changed: bool,
    /// Whether it stopped because fuel ran out.
    pub exhausted: bool,
    /// Fuel remaining after the pass.
    pub fuel_remaining: u64,
}

/// The result of running a pipeline.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct PassReport {
    /// Every pass execution in order.
    pub runs: Vec<PassRun>,
    /// Number of completed fixed-point rounds.
    pub rounds: u32,
    /// Total fuel consumed.
    pub fuel_used: u64,
    /// Fuel remaining at the end.
    pub fuel_remaining: u64,
    /// Whether any pass changed the IR.
    pub changed: bool,
    /// Whether the pipeline stopped early because fuel ran out.
    pub fuel_exhausted: bool,
}

impl PassReport {
    /// Whether any pass ran.
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Number of pass executions.
    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    /// Whether a particular pass ran.
    pub fn ran(&self, kind: PassKind) -> bool {
        self.runs.iter().any(|run| run.kind == kind)
    }
}

impl fmt::Display for PassReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} pass run(s), {} round(s), {} fuel used, {} left{}",
            self.runs.len(),
            self.rounds,
            self.fuel_used,
            self.fuel_remaining,
            if self.fuel_exhausted {
                " (exhausted)"
            } else {
                ""
            }
        )
    }
}

/// The T2 pass manager.
pub struct PassManager {
    passes: Vec<Box<dyn Pass>>,
    enabled: PassSet,
    fuel: Fuel,
    max_rounds: u32,
}

impl PassManager {
    /// Creates a manager with the default pipeline and `fuel` units.
    pub fn new(fuel: u64) -> Self {
        let mut manager = PassManager {
            passes: Vec::new(),
            enabled: PassSet::all(),
            fuel: Fuel::new(fuel),
            max_rounds: 4,
        };
        manager.add(Box::new(ConstantFold));
        manager.add(Box::new(DeadCodeElimination));
        manager.add(Box::new(CoalesceBlockParams));
        manager.add(Box::new(FlagRematerialisation));
        manager
    }

    /// Appends a pass to the pipeline.
    pub fn add(&mut self, pass: Box<dyn Pass>) {
        self.passes.push(pass);
    }

    /// The enabled pass set.
    pub const fn enabled(&self) -> PassSet {
        self.enabled
    }

    /// Replaces the enabled pass set (the kill-switch API).
    pub fn set_enabled(&mut self, enabled: PassSet) {
        self.enabled = enabled;
    }

    /// Enables or disables one pass.
    pub fn set_pass_enabled(&mut self, kind: PassKind, enabled: bool) {
        self.enabled = if enabled {
            self.enabled.with(kind)
        } else {
            self.enabled.without(kind)
        };
    }

    /// The fuel budget.
    pub const fn fuel(&self) -> &Fuel {
        &self.fuel
    }

    /// Remaining fuel.
    pub const fn fuel_remaining(&self) -> u64 {
        self.fuel.remaining()
    }

    /// Replaces the fuel budget. Only sensible before a run.
    pub fn set_fuel(&mut self, fuel: u64) {
        self.fuel = Fuel::new(fuel);
    }

    /// Maximum number of fixed-point rounds.
    pub const fn max_rounds(&self) -> u32 {
        self.max_rounds
    }

    /// Sets the maximum number of fixed-point rounds.
    pub fn set_max_rounds(&mut self, rounds: u32) {
        self.max_rounds = rounds;
    }

    /// Runs the pipeline.
    pub fn run(&mut self, function: &mut Function) -> Result<PassReport, PassError> {
        let capacity = self.fuel.capacity();
        let mut report = PassReport::default();
        let mut changed = false;
        'rounds: for _ in 0..self.max_rounds {
            let mut round_changed = false;
            for pass in self.passes.iter_mut() {
                let kind = pass.kind();
                if !self.enabled.contains(kind) {
                    continue;
                }
                if self.fuel.is_exhausted() {
                    report.fuel_exhausted = true;
                    break 'rounds;
                }
                let mut context = PassContext::new(&mut self.fuel);
                let outcome = pass
                    .run(function, &mut context)
                    .map_err(|error| PassError::new(kind, error))?;
                report.runs.push(PassRun {
                    kind,
                    changed: outcome.changed,
                    exhausted: outcome.exhausted,
                    fuel_remaining: self.fuel.remaining(),
                });
                if outcome.changed {
                    round_changed = true;
                    changed = true;
                }
                if outcome.exhausted {
                    report.fuel_exhausted = true;
                    break 'rounds;
                }
            }
            report.rounds += 1;
            if !round_changed {
                break;
            }
        }
        report.changed = changed;
        report.fuel_used = capacity - self.fuel.remaining();
        report.fuel_remaining = self.fuel.remaining();
        Ok(report)
    }

    /// The pass kinds in pipeline order.
    pub fn pass_kinds(&self) -> Vec<PassKind> {
        self.passes.iter().map(|pass| pass.kind()).collect()
    }
}

impl fmt::Debug for PassManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PassManager")
            .field("passes", &self.pass_kinds())
            .field("enabled", &self.enabled)
            .field("fuel", &self.fuel)
            .field("max_rounds", &self.max_rounds)
            .finish()
    }
}
