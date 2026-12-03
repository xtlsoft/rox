//! Flag rematerialisation skeleton.
//!
//! The full design (docs/design/02 §3) can duplicate or sink a compare to each consumer. This
//! first slice implements the highest-value case: when an `nzcv` producer has exactly one use and
//! that use is a `Cond`/`NzcvTest` instruction, move the producer immediately before the consumer
//! (into the consumer's block when the producer's block dominates it).
//!
//! This is semantics-preserving because `NzcvFromBin`/`NzcvFromLogic` are pure, their operands
//! dominate the producer and therefore the consumer, and IR flags are ordinary SSA values rather
//! than an implicit machine register. The TODO for the next revision is duplication across
//! multiple consumers plus rematerialisation across `SetState(Nzcv)` boundaries.

use alloc::vec::Vec;

use rox_ir::{Function, InstKind, UseSite, ValueId};

use crate::pass::{Pass, PassContext, PassKind, PassOutcome};

/// Sink a single-use flag producer next to its consumer.
#[derive(Clone, Copy, Debug, Default)]
pub struct FlagRematerialisation;

impl Pass for FlagRematerialisation {
    fn kind(&self) -> PassKind {
        PassKind::FlagSink
    }

    fn run(
        &mut self,
        function: &mut Function,
        context: &mut PassContext<'_>,
    ) -> Result<PassOutcome, rox_ir::IrError> {
        let mut changed = false;
        let blocks: Vec<rox_ir::BlockId> =
            function.blocks().iter().map(|block| block.id()).collect();
        for block in blocks {
            let insts: Vec<rox_ir::InstId> = function
                .insts(block)
                .map(|insts| insts.to_vec())
                .unwrap_or_default();
            for producer in insts {
                if !context.charge(1) {
                    return Ok(PassOutcome::exhausted(changed));
                }
                let Some(producer_inst) = function.inst(producer) else {
                    continue;
                };
                if !producer_inst.kind().is_nzcv_producer() {
                    continue;
                }
                let Some(flags) = producer_inst.result() else {
                    continue;
                };
                let uses = function.use_table();
                let sites = uses.sites(flags);
                let [UseSite::InstOperand { inst: consumer, .. }] = sites else {
                    continue;
                };
                let consumer = *consumer;
                let Some(consumer_kind) = function.inst(consumer).map(|inst| inst.kind()) else {
                    continue;
                };
                let consumed = match consumer_kind {
                    InstKind::Cond { nzcv, .. } | InstKind::NzcvTest { nzcv, .. } => nzcv,
                    _ => continue,
                };
                if consumed != flags {
                    continue;
                }
                let Some((producer_block, producer_index)) = function.inst_location(producer)
                else {
                    continue;
                };
                let Some((consumer_block, consumer_index)) = function.inst_location(consumer)
                else {
                    continue;
                };
                if producer_block == consumer_block {
                    if producer_index >= consumer_index {
                        continue;
                    }
                    if producer_index + 1 == consumer_index {
                        continue;
                    }
                } else if !function.dominates_block(producer_block, consumer_block) {
                    continue;
                }
                function.move_inst(producer, consumer_block, consumer_index)?;
                changed = true;
            }
        }
        Ok(PassOutcome {
            changed,
            exhausted: false,
        })
    }
}

/// A convenience wrapper for the single-use predicate used by the skeleton.
pub fn single_use(function: &Function, value: ValueId) -> bool {
    function.use_table().count(value) == 1
}
