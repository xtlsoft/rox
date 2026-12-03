//! Copy and block-parameter coalescing.
//!
//! A block parameter is coalescible when every incoming edge passes the same value and that value
//! is not the parameter itself. The parameter's uses are replaced with the incoming value and the
//! parameter (plus the corresponding edge argument) is removed. This removes the copies that
//! region formation leaves at merge points and at loop headers whose carried value is invariant.
//!
//! Identical-value coalescing is always safe: a value that dominates every incoming edge also
//! dominates the target block. Conflicting or self-referential parameters are left alone.

use alloc::vec::Vec;

use rox_ir::{BlockId, Function, ValueDef};

use crate::pass::{Pass, PassContext, PassKind, PassOutcome};

/// Block-parameter coalescing.
#[derive(Clone, Copy, Debug, Default)]
pub struct CoalesceBlockParams;

impl Pass for CoalesceBlockParams {
    fn kind(&self) -> PassKind {
        PassKind::Coalesce
    }

    fn run(
        &mut self,
        function: &mut Function,
        context: &mut PassContext<'_>,
    ) -> Result<PassOutcome, rox_ir::IrError> {
        let mut changed = false;
        loop {
            let mut action: Option<(BlockId, usize, rox_ir::ValueId)> = None;
            let blocks: Vec<BlockId> = function.blocks().iter().map(|block| block.id()).collect();
            'outer: for block in blocks {
                if block == function.entry() {
                    continue;
                }
                let params: Vec<rox_ir::ValueId> = function
                    .block_params(block)
                    .map(|params| params.to_vec())
                    .unwrap_or_default();
                for (index, param) in params.iter().enumerate() {
                    if !context.charge(1) {
                        return Ok(PassOutcome::exhausted(changed));
                    }
                    let incoming = function.incoming_args(block, index);
                    if incoming.is_empty() {
                        continue;
                    }
                    let mut common = None;
                    let mut ok = true;
                    for argument in incoming {
                        match argument {
                            Some(value) if value != *param => match common {
                                None => common = Some(value),
                                Some(existing) if existing == value => {}
                                Some(_) => {
                                    ok = false;
                                    break;
                                }
                            },
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let Some(value) = common else {
                        continue;
                    };
                    if function.value_def(value) == Some(ValueDef::Dead) {
                        continue;
                    }
                    action = Some((block, index, value));
                    break 'outer;
                }
            }
            let Some((block, index, value)) = action else {
                break;
            };
            let param = function
                .block_params(block)
                .and_then(|params| params.get(index))
                .copied();
            let Some(param) = param else {
                break;
            };
            function.replace_all_uses(param, value);
            function.remove_block_param(block, index)?;
            changed = true;
        }
        Ok(PassOutcome {
            changed,
            exhausted: false,
        })
    }
}
