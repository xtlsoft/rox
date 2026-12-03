//! Region selection: which blocks, in which layout order. Pure over a [`Graph`].

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use rox_t1::region::{MAX_REGION_BLOCKS, MAX_REGION_INSNS};

use super::cfg::Graph;

/// R1: follow the hotter in-graph successor from `head` until the path returns to it.
/// Returns the block PCs in path (= layout) order.
pub(crate) fn trace(g: &Graph, head: u64) -> Option<Vec<u64>> {
    let mut path = alloc::vec![head];
    let mut insns = 0usize;
    let mut cur = head;
    loop {
        let block = g.blocks.get(&cur)?;
        insns += block.insts.len();
        let (succs, n) = g.ends.get(&cur)?.succs();
        // Hottest eligible successor; ties go to the later arm (the fall-through of a Cond).
        let mut best: Option<(u64, u64)> = None;
        for &s in &succs[..n] {
            let eligible = s == head || (g.blocks.contains_key(&s) && !path.contains(&s));
            if !eligible {
                continue;
            }
            let w = g.weight(cur, s);
            if best.is_none_or(|(_, bw)| w >= bw) {
                best = Some((s, w));
            }
        }
        let (next, w) = best?;
        if w == 0 {
            return None;
        }
        if next == head {
            return Some(path);
        }
        path.push(next);
        if path.len() > MAX_REGION_BLOCKS || insns > MAX_REGION_INSNS {
            return None;
        }
        cur = next;
    }
}

/// R2: every block on a cycle through `head` whose count is at least `1/min_frac_div` of the
/// head's, trimmed (coldest first) to the region limits, laid out hot-successor first.
pub(crate) fn cfg(g: &Graph, head: u64, min_frac_div: u64) -> Option<Vec<u64>> {
    let head_count = g.blocks.get(&head)?.count;
    let mut nodes: BTreeSet<u64> = g
        .blocks
        .values()
        .filter(|b| b.pc == head || b.count.saturating_mul(min_frac_div) >= head_count)
        .map(|b| b.pc)
        .collect();
    nodes.contains(&head).then_some(())?;
    let set = loop {
        let set = natural_loop(g, head, &nodes).or_else(|| cycle_closure(g, head, &nodes))?;
        let insns: usize = set.iter().map(|pc| g.blocks[pc].insts.len()).sum();
        if set.len() <= MAX_REGION_BLOCKS && insns <= MAX_REGION_INSNS {
            break set;
        }
        // Drop the coldest non-head block and recompute.
        let victim = *set
            .iter()
            .filter(|&&pc| pc != head)
            .min_by_key(|&&pc| (g.blocks[&pc].count, core::cmp::Reverse(pc)))?;
        nodes.remove(&victim);
    };
    Some(layout(g, head, &set))
}

/// Function shape: the blocks reachable from `entry` over in-graph edges whose count is at
/// least `1/min_frac_div` of the entry's and at most twice their predecessor's, grown hottest
/// first up to the region limits, laid out hot-successor first. Never fails for an entry that is in the graph.
pub(crate) fn func(g: &Graph, entry: u64, min_frac_div: u64) -> Option<Vec<u64>> {
    let entry_block = g.blocks.get(&entry)?;
    let entry_count = entry_block.count;
    let mut set = BTreeSet::from([entry]);
    let mut insns = entry_block.insts.len();
    if insns > MAX_REGION_INSNS {
        return None;
    }
    let mut frontier: Vec<u64> = Vec::new();
    // A block much hotter than the block that reaches it is a join other code runs through
    // (a shared tail, an enclosing loop's head): copying it into this region would move only
    // this entry's share of its executions, at this region's entry and exit cost.
    let push = |frontier: &mut Vec<u64>, set: &BTreeSet<u64>, pc: u64| {
        let (succs, n) = g.ends[&pc].succs();
        let from = g.blocks[&pc].count;
        for &s in &succs[..n] {
            if let Some(b) = g.blocks.get(&s)
                && !set.contains(&s)
                && !frontier.contains(&s)
                && b.count.saturating_mul(min_frac_div) >= entry_count
                && b.count != 0
                && b.count <= from.saturating_mul(2)
            {
                frontier.push(s);
            }
        }
    };
    push(&mut frontier, &set, entry);
    while !frontier.is_empty() && set.len() < MAX_REGION_BLOCKS {
        let at = (0..frontier.len()).max_by_key(|&i| {
            (
                g.blocks[&frontier[i]].count,
                core::cmp::Reverse(frontier[i]),
            )
        })?;
        let pc = frontier.swap_remove(at);
        let len = g.blocks[&pc].insts.len();
        if insns + len > MAX_REGION_INSNS {
            continue;
        }
        insns += len;
        set.insert(pc);
        push(&mut frontier, &set, pc);
    }
    Some(layout(g, entry, &set))
}

/// The natural loop of `head` among `nodes`: the head plus every node that reaches a latch
/// (a node with a *backward* edge to the head, `pc >= head`) without passing through the head,
/// and is reachable from it. Unlike [`cycle_closure`] this leaves out an enclosing loop whose
/// path re-enters the head through a forward edge (the preheader), so an inner head gets its
/// own loop and not the whole nest. `None` when no backward edge to the head exists.
fn natural_loop(g: &Graph, head: u64, nodes: &BTreeSet<u64>) -> Option<BTreeSet<u64>> {
    let succ = |pc: u64| {
        let (s, n) = g.ends[&pc].succs();
        (0..n).map(move |i| s[i]).filter(|s| nodes.contains(s))
    };
    let mut preds: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut fwd = BTreeSet::from([head]);
    let mut work = alloc::vec![head];
    while let Some(pc) = work.pop() {
        for s in succ(pc) {
            preds.entry(s).or_default().push(pc);
            if fwd.insert(s) {
                work.push(s);
            }
        }
    }
    let latches: Vec<u64> = preds
        .get(&head)
        .into_iter()
        .flatten()
        .copied()
        .filter(|&u| u >= head)
        .collect();
    if latches.is_empty() {
        return None;
    }
    let mut body = BTreeSet::from([head]);
    let mut work = Vec::new();
    for l in latches {
        if body.insert(l) {
            work.push(l);
        }
    }
    while let Some(pc) = work.pop() {
        for &p in preds.get(&pc).into_iter().flatten() {
            if p != head && fwd.contains(&p) && body.insert(p) {
                work.push(p);
            }
        }
    }
    Some(body)
}

fn cycle_closure(g: &Graph, head: u64, nodes: &BTreeSet<u64>) -> Option<BTreeSet<u64>> {
    let succ = |pc: u64| {
        let (s, n) = g.ends[&pc].succs();
        (0..n).map(move |i| s[i]).filter(|s| nodes.contains(s))
    };
    let mut fwd = BTreeSet::from([head]);
    let mut work = alloc::vec![head];
    let mut preds: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    while let Some(pc) = work.pop() {
        for s in succ(pc) {
            preds.entry(s).or_default().push(pc);
            if fwd.insert(s) {
                work.push(s);
            }
        }
    }
    let mut back = BTreeSet::from([head]);
    let mut work = alloc::vec![head];
    while let Some(pc) = work.pop() {
        for &p in preds.get(&pc).into_iter().flatten() {
            if back.insert(p) {
                work.push(p);
            }
        }
    }
    let set: BTreeSet<u64> = fwd.intersection(&back).copied().collect();
    // A real cycle needs an edge back to the head.
    set.iter()
        .any(|&pc| succ(pc).any(|s| s == head))
        .then_some(set)
}

/// Greedy hot-path layout: after a block place its hottest unplaced successor; when the chain
/// ends, continue with the hottest unplaced block that has a placed predecessor.
fn layout(g: &Graph, head: u64, set: &BTreeSet<u64>) -> Vec<u64> {
    let mut order = alloc::vec![head];
    let mut placed = BTreeSet::from([head]);
    let mut cur = head;
    while order.len() < set.len() {
        let (succs, n) = g.ends[&cur].succs();
        let next = succs[..n]
            .iter()
            .copied()
            .filter(|s| set.contains(s) && !placed.contains(s))
            .max_by_key(|&s| (g.weight(cur, s), s == succs[n - 1]));
        let next = next.or_else(|| {
            set.iter()
                .copied()
                .filter(|pc| !placed.contains(pc))
                .filter(|&pc| {
                    order.iter().any(|&p| {
                        let (s, n) = g.ends[&p].succs();
                        s[..n].contains(&pc)
                    })
                })
                .max_by_key(|&pc| g.blocks[&pc].count)
        });
        let Some(next) = next else { break };
        placed.insert(next);
        order.push(next);
        cur = next;
    }
    order
}
