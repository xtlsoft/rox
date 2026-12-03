//! Dead code elimination for pure, result-producing instructions.
//!
//! Loads are intentionally not removed: a dead guest load can still take a precise fault and must
//! stay ordered. Stores and `SetState` are effectful by definition. Everything else (arithmetic,
//! comparisons, casts, `GetState`, flag materialisation and condition tests) is a pure SSA value,
//! so an unused one is removable.
//!
//! The pass iterates to a fixed point because removing one instruction can make its operands dead.
//! It uses the computed uses table each round, which also counts state-map and recovery-map entries.

use alloc::vec::Vec;

use rox_ir::{Function, InstId};

use crate::pass::{Pass, PassContext, PassKind, PassOutcome};

/// Dead pure-instruction elimination.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeadCodeElimination;

impl Pass for DeadCodeElimination {
    fn kind(&self) -> PassKind {
        PassKind::Dce
    }

    fn run(
        &mut self,
        function: &mut Function,
        context: &mut PassContext<'_>,
    ) -> Result<PassOutcome, rox_ir::IrError> {
        let mut changed = false;
        loop {
            let uses = function.use_table();
            let blocks: Vec<rox_ir::BlockId> =
                function.blocks().iter().map(|block| block.id()).collect();
            let mut removed_any = false;
            for block in blocks {
                let insts: Vec<InstId> = function
                    .insts(block)
                    .map(|insts| insts.to_vec())
                    .unwrap_or_default();
                for inst in insts {
                    if !context.charge(1) {
                        return Ok(PassOutcome::exhausted(changed));
                    }
                    let Some(live) = function.inst(inst) else {
                        continue;
                    };
                    // A floating-point operation raises the guest's FPSR flags even when its
                    // value is dead (see `InstKind::raises_fp_exceptions`).
                    if !live.kind().is_pure() || live.kind().raises_fp_exceptions() {
                        continue;
                    }
                    let Some(result) = live.result() else {
                        continue;
                    };
                    if uses.count(result) == 0 {
                        function.remove_inst(inst)?;
                        removed_any = true;
                        changed = true;
                    }
                }
            }
            if !removed_any {
                break;
            }
        }
        Ok(PassOutcome {
            changed,
            exhausted: false,
        })
    }
}
