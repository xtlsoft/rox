//! Dominator computation over the block CFG.
//!
//! The algorithm is iterative set intersection over a reverse post-order. It is deliberately
//! simple and allocation-heavy rather than clever: T2 regions are small, and the verifier must be
//! immune to hostile or accidental CFG shapes (deep chains, irreducible loops, unreachable
//! islands), so it must not recurse.

use alloc::vec::Vec;

use crate::id::BlockId;
use crate::ir::Function;

/// Dominator information for one function.
pub(crate) struct DomInfo {
    reachable: Vec<bool>,
    dom: Vec<Vec<u64>>,
}

impl DomInfo {
    /// Whether `block` is reachable from the entry.
    pub(crate) fn is_reachable(&self, block: BlockId) -> bool {
        self.reachable.get(block.index()).copied().unwrap_or(false)
    }

    /// Whether `a` dominates `b`. Unreachable blocks are never dominated.
    pub(crate) fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return false;
        }
        let Some(words) = self.dom.get(b.index()) else {
            return false;
        };
        let word = a.index() / 64;
        let bit = a.index() % 64;
        words
            .get(word)
            .map(|w| w & (1u64 << bit) != 0)
            .unwrap_or(false)
    }
}

/// Computes dominator information for `function`.
pub(crate) fn compute(function: &Function) -> DomInfo {
    let count = function.block_count();
    let mut successors: Vec<Vec<BlockId>> = (0..count).map(|_| Vec::new()).collect();
    let mut predecessors: Vec<Vec<BlockId>> = (0..count).map(|_| Vec::new()).collect();
    for index in 0..count {
        let block = BlockId::from_raw(index as u32);
        if let Some(term) = function.terminator(block) {
            term.for_each_edge(|successor, _| {
                if successor.index() < count {
                    if let Some(list) = successors.get_mut(index)
                        && !list.contains(&successor)
                    {
                        list.push(successor);
                    }
                    if let Some(list) = predecessors.get_mut(successor.index())
                        && !list.contains(&block)
                    {
                        list.push(block);
                    }
                }
            });
        }
    }

    let entry = function.entry();
    let mut reachable = alloc::vec![false; count];
    let mut postorder = Vec::with_capacity(count);
    if entry.index() < count {
        let mut state = alloc::vec![0u8; count];
        let mut stack: Vec<(BlockId, usize)> = Vec::new();
        state[entry.index()] = 1;
        stack.push((entry, 0));
        while let Some((block, cursor)) = stack.last_mut() {
            let edges = successors
                .get(block.index())
                .map(|list| list.as_slice())
                .unwrap_or(&[]);
            if *cursor < edges.len() {
                let successor = edges[*cursor];
                *cursor += 1;
                if let Some(mark) = state.get_mut(successor.index())
                    && *mark == 0
                {
                    *mark = 1;
                    stack.push((successor, 0));
                }
            } else {
                reachable[block.index()] = true;
                postorder.push(*block);
                stack.pop();
            }
        }
    }

    // Reverse post-order is the iteration order that converges fastest; the result is correct for
    // any order.
    postorder.reverse();

    let words = count.div_ceil(64);
    let mut dom: Vec<Vec<u64>> = (0..count).map(|_| alloc::vec![0u64; words]).collect();
    let set_bit = |words: &mut [u64], block: BlockId| {
        let word = block.index() / 64;
        let bit = block.index() % 64;
        if let Some(slot) = words.get_mut(word) {
            *slot |= 1u64 << bit;
        }
    };
    if entry.index() < count
        && let Some(words) = dom.get_mut(entry.index())
    {
        set_bit(words, entry);
    }
    let all_ones = if words == 0 {
        Vec::new()
    } else {
        let mut vec = alloc::vec![u64::MAX; words];
        let remainder = count % 64;
        if remainder != 0
            && let Some(last) = vec.last_mut()
        {
            *last = (1u64 << remainder) - 1;
        }
        vec
    };
    for block in &postorder {
        if *block == entry {
            continue;
        }
        if let Some(words) = dom.get_mut(block.index()) {
            words.clone_from(&all_ones);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for block in &postorder {
            if *block == entry {
                continue;
            }
            let preds = predecessors
                .get(block.index())
                .map(|list| list.as_slice())
                .unwrap_or(&[]);
            let mut next: Option<Vec<u64>> = None;
            for pred in preds {
                if !reachable.get(pred.index()).copied().unwrap_or(false) {
                    continue;
                }
                let Some(pred_dom) = dom.get(pred.index()) else {
                    continue;
                };
                match &mut next {
                    None => next = Some(pred_dom.clone()),
                    Some(acc) => {
                        for (dst, src) in acc.iter_mut().zip(pred_dom.iter()) {
                            *dst &= *src;
                        }
                    }
                }
            }
            let mut next = next.unwrap_or_else(|| alloc::vec![0u64; words]);
            set_bit(&mut next, *block);
            if dom.get(block.index()) != Some(&next)
                && let Some(slot) = dom.get_mut(block.index())
            {
                *slot = next;
                changed = true;
            }
        }
    }

    DomInfo { reachable, dom }
}
