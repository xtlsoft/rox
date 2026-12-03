//! The planner's input: decoded guest blocks with profile counts, and the graph view over them.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use rox_a64::{Inst, Op};
use rox_t1::region::{MAX_REGION_INSNS, is_terminator, region_op_supported};

/// One decoded guest basic block with its profile weight (block-entry count).
#[derive(Clone, Debug)]
pub struct GuestBlock {
    /// Guest PC of the first instruction.
    pub pc: u64,
    /// Decoded instructions, consecutive from `pc`; only the last may be a terminator.
    pub insts: Vec<Inst>,
    /// How often the block was entered in the profile window.
    pub count: u64,
}

/// An observed control-flow edge count (block `from` to the block at `to`). Optional: without
/// it the planner weighs a successor by that block's entry count.
#[derive(Clone, Copy, Debug)]
pub struct EdgeCount {
    /// PC of the source block.
    pub from: u64,
    /// PC of the destination.
    pub to: u64,
    /// Times the edge was taken.
    pub count: u64,
}

/// How a block ends, in successor PCs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Ends {
    Fall(u64),
    Jump(u64),
    Cond {
        taken: u64,
        fall: u64,
    },
    /// A direct `BL` executed as a real call; the region resumes at `next`.
    Call(u64),
    /// A direct `BL` whose callee (the block at `callee`) is inlined; its `RET` blocks are
    /// [`Ends::Ret`] back to `next`.
    Inline {
        callee: u64,
        next: u64,
    },
    /// The `RET x30` of an inlined callee, predicted to return to this PC.
    Ret(u64),
    /// A `BR` whose target is predicted (a PLT thunk inside an inlined callee).
    Guard(u64),
    /// The region ends here through the terminator's own T1 template (function regions only):
    /// a `RET`, an indirect branch or call, or a call of an untranslated callee.
    Leave,
}

impl Ends {
    /// Successor PCs, taken arm first.
    pub(crate) fn succs(self) -> ([u64; 2], usize) {
        match self {
            Ends::Fall(a) | Ends::Jump(a) | Ends::Call(a) | Ends::Ret(a) | Ends::Guard(a) => {
                ([a, 0], 1)
            }
            Ends::Inline { callee, .. } => ([callee, 0], 1),
            Ends::Leave => ([0, 0], 0),
            Ends::Cond { taken, fall } => ([taken, fall], 2),
        }
    }
}

/// Validated view over the input blocks: only blocks a region may contain are kept.
pub(crate) struct Graph<'a> {
    pub blocks: BTreeMap<u64, &'a GuestBlock>,
    pub ends: BTreeMap<u64, Ends>,
    edges: &'a [EdgeCount],
    callable: &'a [u64],
}

impl<'a> Graph<'a> {
    pub(crate) fn new(
        blocks: &'a [GuestBlock],
        edges: &'a [EdgeCount],
        callable: &'a [u64],
        inline: &Inline,
        leaves: bool,
    ) -> Graph<'a> {
        let mut map = BTreeMap::new();
        let mut raw: BTreeMap<u64, Raw> = BTreeMap::new();
        for block in blocks {
            if let Some(e) = raw_ends(block)
                && map.insert(block.pc, block).is_none()
            {
                raw.insert(block.pc, e);
            }
        }
        let mut ends: BTreeMap<u64, Ends> = BTreeMap::new();
        for (&pc, &e) in &raw {
            if let Raw::Plain(e) = e {
                ends.insert(pc, e);
            }
        }
        // Inlining: hottest call sites first; a callee body belongs to one call site (a region
        // holds each guest block once, so its `RET` predicts one continuation).
        let mut claimed: BTreeSet<u64> = BTreeSet::new();
        if inline.max_insts != 0 {
            let mut sites: Vec<(u64, u64, u64, u64)> = raw
                .iter()
                .filter_map(|(&pc, &e)| match e {
                    Raw::Bl { target, next } => Some((map[&pc].count, pc, target, next)),
                    _ => None,
                })
                .collect();
            // Counts are compared to five significant bits: a window that ends in the middle
            // of an iteration leaves the later call sites one entry ahead of the earlier
            // ones, and that must not decide which site gets the callee.
            let coarse = |count: u64| {
                let shift = (64 - count.leading_zeros()).saturating_sub(5);
                count >> shift << shift
            };
            sites.sort_by_key(|&(count, pc, ..)| (core::cmp::Reverse(coarse(count)), pc));
            for (_, pc, target, next) in sites {
                if claimed.contains(&pc) {
                    continue; // a call inside an inlined body: stays a real call
                }
                let Some(body) = callee_body(&map, &raw, &ends, target, callable, inline, &claimed)
                else {
                    continue;
                };
                if body.contains(&pc) {
                    continue;
                }
                ends.insert(
                    pc,
                    Ends::Inline {
                        callee: target,
                        next,
                    },
                );
                for &b in &body {
                    match raw[&b] {
                        Raw::Ret => {
                            ends.insert(b, Ends::Ret(next));
                        }
                        Raw::Br => {
                            if let Some(t) = inline.predicted_target(b) {
                                ends.insert(b, Ends::Guard(t));
                            }
                        }
                        _ => {}
                    }
                }
                claimed.extend(body);
            }
        }
        // What is left: a call to a translated callee is a real call; any other call, return
        // or indirect branch keeps its block out of the graph.
        for (&pc, &e) in &raw {
            if let Raw::Bl { target, next } = e
                && !ends.contains_key(&pc)
                && callable.binary_search(&target).is_ok()
            {
                ends.insert(pc, Ends::Call(next));
            }
        }
        // A function region may end at any of the others.
        if leaves {
            for (&pc, &e) in &raw {
                if !matches!(e, Raw::Plain(_)) && !ends.contains_key(&pc) {
                    ends.insert(pc, Ends::Leave);
                }
            }
        }
        map.retain(|pc, _| ends.contains_key(pc));
        Graph {
            blocks: map,
            ends,
            edges,
            callable,
        }
    }

    /// Whether `pc` is a translated block a region may call for real.
    pub(crate) fn callable(&self, pc: u64) -> bool {
        self.callable.binary_search(&pc).is_ok()
    }

    /// Weight of the edge `from -> to`: its counter if present, else the target's entry count.
    pub(crate) fn weight(&self, from: u64, to: u64) -> u64 {
        if let Some(e) = self.edges.iter().find(|e| e.from == from && e.to == to) {
            return e.count;
        }
        self.blocks.get(&to).map_or(0, |b| b.count)
    }
}

/// Why a block cannot be part of a region, for diagnostics: the first offending instruction.
pub fn block_blocker(block: &GuestBlock) -> Option<String> {
    let n = block.insts.len();
    if n == 0 || block.pc & 3 != 0 || n > MAX_REGION_INSNS {
        return Some("bad-run".into());
    }
    for (i, inst) in block.insts.iter().enumerate() {
        if inst.addr != block.pc + 4 * i as u64 {
            return Some("bad-run".into());
        }
        if !region_op_supported(&inst.op) || (i + 1 != n && is_terminator(&inst.op)) {
            return Some(op_name(&inst.op));
        }
    }
    match block.insts[n - 1].op {
        Op::Branch { .. }
        | Op::CondBranch { .. }
        | Op::CompareBranch { .. }
        | Op::TestBranch { .. } => None,
        ref op if is_terminator(op) => Some(op_name(op)),
        _ => None,
    }
}

/// Every distinct blocking instruction kind in the block (see [`op_name`]), in order.
pub fn block_blockers(block: &GuestBlock) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let n = block.insts.len();
    for (i, inst) in block.insts.iter().enumerate() {
        let bad = !region_op_supported(&inst.op) || (i + 1 != n && is_terminator(&inst.op));
        if bad {
            let name = op_name(&inst.op);
            if !out.contains(&name) {
                out.push(name);
            }
        }
    }
    if let Some(last) = block.insts.last()
        && is_terminator(&last.op)
        && !matches!(
            last.op,
            Op::Branch { .. }
                | Op::CondBranch { .. }
                | Op::CompareBranch { .. }
                | Op::TestBranch { .. }
        )
    {
        let name = op_name(&last.op);
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// The variant name of an operation, refined for the forms `region_op_supported` splits on
/// (`LoadStore(vec)`, `LoadStore(sizeN)`, `System:<kind>`).
pub fn op_name(op: &Op) -> String {
    let text = alloc::format!("{op:?}");
    let end = text.find([' ', '{', '(']).unwrap_or(text.len());
    let base = &text[..end];
    match op {
        Op::LoadStore { size, vector, .. } | Op::LoadStorePair { size, vector, .. } => {
            if *vector {
                alloc::format!("{base}(vec,size{size})")
            } else {
                alloc::format!("{base}(size{size})")
            }
        }
        Op::System { op } => {
            let t = alloc::format!("{op:?}");
            let e = t.find([' ', '{', '(']).unwrap_or(t.len());
            alloc::format!("System:{}", &t[..e])
        }
        _ => base.into(),
    }
}

/// Inlining knobs and inputs (see `PlanOptions`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Inline<'a> {
    /// Most guest instructions of one inlined callee body; 0 disables inlining.
    pub max_insts: usize,
    /// Most blocks of one inlined callee body.
    pub max_blocks: usize,
    /// `(pc of a block ending in BR, predicted target)`.
    pub predicted: &'a [(u64, u64)],
}

impl Inline<'_> {
    fn predicted_target(&self, block: u64) -> Option<u64> {
        self.predicted
            .iter()
            .find(|&&(pc, _)| pc == block)
            .map(|&(_, target)| target)
    }
}

/// A block's ending before inlining decisions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Raw {
    Plain(Ends),
    /// Direct `BL` (not of the next instruction).
    Bl {
        target: u64,
        next: u64,
    },
    /// `RET x30`.
    Ret,
    /// `BR xN`.
    Br,
    /// `BLR xN`: only ever the end of a function region.
    Blr,
}

/// The blocks of the callee at `target` when it can be inlined: everything reachable over
/// direct edges (and predicted `BR`s), every path ending in `RET x30` or leaving the given
/// blocks (a side exit), within the size limits. Calls inside the body must be to translated
/// callees (they stay real calls).
fn callee_body(
    map: &BTreeMap<u64, &GuestBlock>,
    raw: &BTreeMap<u64, Raw>,
    ends: &BTreeMap<u64, Ends>,
    target: u64,
    callable: &[u64],
    inline: &Inline,
    claimed: &BTreeSet<u64>,
) -> Option<BTreeSet<u64>> {
    let mut body = BTreeSet::new();
    let mut work = alloc::vec![target];
    let mut insts = 0usize;
    let mut returns = false;
    raw.get(&target)?;
    while let Some(pc) = work.pop() {
        let Some(&e) = raw.get(&pc) else {
            continue; // not among the given (hot, supported) blocks: a side exit
        };
        if matches!(e, Raw::Blr) {
            continue; // never part of an inlined body: a side exit, like an unusable block
        }
        if claimed.contains(&pc) {
            return None;
        }
        if !body.insert(pc) {
            continue;
        }
        insts += map[&pc].insts.len();
        if body.len() > inline.max_blocks || insts > inline.max_insts {
            return None;
        }
        match e {
            Raw::Plain(e) => {
                let (s, n) = e.succs();
                work.extend_from_slice(&s[..n]);
            }
            Raw::Bl { target, next } => {
                // Already inlined at a hotter site (a nested inline), or a real call.
                if !ends.contains_key(&pc) {
                    callable.binary_search(&target).ok()?;
                }
                work.push(next);
            }
            Raw::Ret => returns = true,
            Raw::Br => work.push(inline.predicted_target(pc)?),
            Raw::Blr => {}
        }
    }
    returns.then_some(body)
}

/// `None` when the block cannot be part of a region (unsupported instruction, a terminator
/// that ends the region through a template, or a malformed instruction run).
fn raw_ends(block: &GuestBlock) -> Option<Raw> {
    let n = block.insts.len();
    if n == 0 || block.pc & 3 != 0 || n > MAX_REGION_INSNS {
        return None;
    }
    for (i, inst) in block.insts.iter().enumerate() {
        if inst.addr != block.pc + 4 * i as u64
            || !region_op_supported(&inst.op)
            || (i + 1 != n && is_terminator(&inst.op))
        {
            return None;
        }
    }
    let next = block.pc + 4 * n as u64;
    match block.insts[n - 1].op {
        Op::Branch { target } => Some(Raw::Plain(Ends::Jump(target))),
        // A call's terminator is judged here, not by `region_op_supported`.
        Op::BranchLink { target } if target != next => Some(Raw::Bl { target, next }),
        Op::Ret { rn: 30 } => Some(Raw::Ret),
        Op::BranchReg { .. } => Some(Raw::Br),
        Op::BranchLinkReg { .. } => Some(Raw::Blr),
        Op::CondBranch { target, .. }
        | Op::CompareBranch { target, .. }
        | Op::TestBranch { target, .. } => Some(Raw::Plain(Ends::Cond {
            taken: target,
            fall: next,
        })),
        ref op if is_terminator(op) => None,
        _ => Some(Raw::Plain(Ends::Fall(next))),
    }
}
