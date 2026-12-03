//! Dataflow over a laid-out region: register liveness, flag liveness and predecessor counts.
//! The load and store sets come from `rox_t1::region::sync_facts`, which the verifier and the
//! emitter recompute, so a plan built from them is exactly as tight as both allow.

use alloc::vec::Vec;

use rox_t1::region::{
    BlockEnd, Edge, LeaveKind, RegionBlock, guest_effects, sets_flags, uses_flags,
};

/// Per-block facts.
#[derive(Debug)]
pub(crate) struct Facts {
    /// Guest registers live at block entry.
    pub live: Vec<u32>,
    /// Whether NZCV may be read (inside the region, or after any exit) before it is rewritten.
    pub flag_live: Vec<bool>,
    /// `(all predecessors, layout fall-through predecessors)` per block.
    pub preds: Vec<(u32, u32)>,
    /// Internal successors `(target, is layout fall-through)`.
    pub succs: Vec<Vec<(usize, bool)>>,
}

/// The outgoing edges of a block with whether each is in fall-through position.
pub(crate) fn edges(end: &BlockEnd) -> ([(Edge, bool); 2], usize) {
    let dummy = (Edge::Block(0), false);
    match *end {
        BlockEnd::Fall(e) | BlockEnd::Jump(e) => ([(e, true), dummy], 1),
        BlockEnd::Cond { taken, fallthrough } => ([(taken, false), (fallthrough, true)], 2),
        BlockEnd::Leave { .. } => ([dummy, dummy], 0),
    }
}

pub(crate) fn analyze(blocks: &[RegionBlock], leaves: &[(u16, LeaveKind)]) -> Facts {
    let n = blocks.len();
    let mut succs: Vec<Vec<(usize, bool)>> = Vec::with_capacity(n);
    let mut exits = alloc::vec![false; n]; // block has an exit edge or leaves
    let mut preds = alloc::vec![(0u32, 0u32); n];
    for (i, b) in blocks.iter().enumerate() {
        let (mut list, mut count) = edges(&b.end);
        // A refined leave continues in the region: after a call, at a guard's prediction, or
        // in the inlined callee.
        if let Some(&(_, kind)) = leaves.iter().find(|&&(at, _)| at as usize == i) {
            match kind {
                LeaveKind::Call { next } | LeaveKind::Guard { next } => {
                    list[0] = (next, true);
                    count = 1;
                }
                LeaveKind::Inline { callee } => {
                    list[0] = (Edge::Block(callee), true);
                    count = 1;
                }
            }
        }
        let mut s = Vec::new();
        for &(edge, falls) in &list[..count] {
            match edge {
                Edge::Block(t) => {
                    let t = t as usize;
                    let falls = falls && t == i + 1;
                    s.push((t, falls));
                    preds[t].0 += 1;
                    preds[t].1 += falls as u32;
                }
                Edge::Exit { .. } => exits[i] = true,
            }
        }
        exits[i] |= matches!(b.end, BlockEnd::Leave { .. });
        succs.push(s);
    }

    let (mut uses, mut kills) = (alloc::vec![0u32; n], alloc::vec![0u32; n]);
    // Flag behaviour of the block when it contains an event: Some(true) reads first.
    let mut flag_first: Vec<Option<bool>> = alloc::vec![None; n];
    for (i, b) in blocks.iter().enumerate() {
        for inst in &b.insts {
            let (r, w) = guest_effects(&inst.op);
            uses[i] |= r & !kills[i];
            if r != u32::MAX {
                kills[i] |= w;
            }
            if flag_first[i].is_none() {
                if uses_flags(&inst.op) {
                    flag_first[i] = Some(true);
                } else if sets_flags(&inst.op) {
                    flag_first[i] = Some(false);
                }
            }
        }
    }

    let mut live = alloc::vec![0u32; n];
    let mut flag_live = alloc::vec![false; n];
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            let out = succs[i].iter().fold(0, |m, &(t, _)| m | live[t]);
            let new = uses[i] | (out & !kills[i]);
            changed |= new != live[i];
            live[i] = new;
            let f = flag_first[i]
                .unwrap_or_else(|| exits[i] || succs[i].iter().any(|&(t, _)| flag_live[t]));
            changed |= f != flag_live[i];
            flag_live[i] = f;
        }
        if !changed {
            break;
        }
    }
    Facts {
        live,
        flag_live,
        preds,
        succs,
    }
}
