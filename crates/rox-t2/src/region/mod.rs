//! T2 region planning (workstream B): selection, liveness and register allocation producing a
//! [`RegionPlan`] for `rox_t1::T1::compile_region`. Pure functions; no code is emitted here.
//!
//! ```text
//! plan_region(head, blocks, homes, opts)
//!   select::trace / select::cfg   which blocks, in which layout order   (R1 / R2)
//!   liveness::analyze             live-in, may-dirty, flag liveness, predecessor counts
//!   alloc::allocate               guest register -> region home
//! ```
//!
//! Every returned plan has passed [`verify_plan`] against the same `homes`; planner bugs show up
//! as `None` rather than as an invalid plan.
//!
//! Supported shapes: R1 (hot single path from the head back to the head, off-path arms become
//! side exits) and R2 (all blocks on a cycle through the head with weight at least
//! `1/cfg_min_frac_div` of the head's, joins as labels). Of R3, calls are planned: a direct
//! `BL` to a translated callee stays in the region as a real call, and a small callee whose
//! blocks are among the input is inlined (`LeaveKind::Inline`, its `RET` a `LeaveKind::Guard`
//! on the call's continuation; a PLT thunk in between is a guarded `BR`). A region holds each
//! guest block once, so a callee is inlined at its hottest call site only. Nests are not planned.
//! A hot path through a *taken* conditional branch cannot be a `LoopTrace` under today's
//! verifier (taken edges must go to the head); such a plan is labelled `LoopCfg`.

mod alloc;
mod cfg;
mod liveness;
mod select;

use ::alloc::string::String;
use ::alloc::vec::Vec;

use rox_t1::region::{
    BlockEnd, Edge, LabelFlags, LeaveKind, RegLoc, RegionBlock, RegionPlan, RegionShape,
    StaticHomes, sync_facts, verify_plan,
};

pub use cfg::{EdgeCount, GuestBlock, block_blocker, block_blockers, op_name};

/// Planner knobs. `Default` is the Day-1 configuration (R1 only).
#[derive(Clone, Copy, Debug)]
pub struct PlanOptions<'a> {
    /// Per-edge counters, when the profile has them (otherwise successors are weighed by
    /// their blocks' entry counts).
    pub edge_counts: &'a [EdgeCount],
    /// Minimum head entry count for a region to be worth compiling.
    pub min_head_count: u64,
    /// Number of times the head was entered from outside the loop, if known; with it the
    /// expected trip count (`head count / entries`) must reach `min_trip`.
    pub entry_count: Option<u64>,
    /// Minimum expected trip count (only checked when `entry_count` is known).
    pub min_trip: u64,
    /// Allow R2 (`LoopCfg` with joins). When false only R1 traces are planned.
    pub enable_cfg: bool,
    /// R2 keeps blocks whose count times this is at least the head's (8 = weight >= 1/8).
    pub cfg_min_frac_div: u64,
    /// Sorted PCs of the translated blocks. A direct `BL` to one of them stays in the region
    /// as a real paired call (`LeaveKind::Call`); the emitter refuses a call to an untranslated
    /// callee, so a planner must not guess. Empty: calls end the region (R1/R2 behaviour).
    pub callable: &'a [u64],
    /// R3: most guest instructions of a callee body inlined at a direct `BL` (0 = never
    /// inline). The callee's blocks must be among the planner's input blocks.
    pub inline_max_insts: usize,
    /// R3: most blocks of one inlined callee body.
    pub inline_max_blocks: usize,
    /// `(pc of a block ending in BR, predicted target)`: indirect branches inside an inlined
    /// callee the planner may guard (PLT thunks, whose target the caller read from the GOT).
    pub predicted: &'a [(u64, u64)],
    /// Give registers region homes even when the region makes real calls (each call then
    /// stores and reloads them).
    pub alloc_with_calls: bool,
    /// Plan a function region ([`RegionShape::Func`]) instead of a loop: everything hot that is
    /// reachable from the entry, ending at returns, indirect branches and side exits. No cycle
    /// through the entry is needed and the trip-count test does not apply.
    pub func: bool,
    /// A register gets a region home when its weighted reference count is at least this many
    /// times the entry weight (0 = the default of 2).
    pub home_min_refs: u64,
    /// Function regions: what one synchronising move costs, in saved memory operands (0 = 1).
    pub move_cost: u64,
}

impl Default for PlanOptions<'_> {
    fn default() -> Self {
        PlanOptions {
            edge_counts: &[],
            min_head_count: 1,
            entry_count: None,
            min_trip: 8,
            enable_cfg: false,
            cfg_min_frac_div: 8,
            callable: &[],
            inline_max_insts: 0,
            inline_max_blocks: 6,
            predicted: &[],
            alloc_with_calls: false,
            func: false,
            home_min_refs: 0,
            move_cost: 0,
        }
    }
}

/// Plan a region around the loop head `head`.
///
/// `blocks` are the decoded guest blocks reachable from the head (any extra blocks are fine);
/// `homes` is the translator's static map ([`rox_t1::T1::static_homes`]). Returns `None` when
/// no profitable, supported loop through `head` exists. The plan passes `verify_plan(plan, homes)`.
pub fn plan_region(
    head: u64,
    blocks: &[GuestBlock],
    homes: &StaticHomes,
    opts: &PlanOptions,
) -> Option<RegionPlan> {
    plan_region_why(head, blocks, homes, opts).ok()
}

/// Why [`plan_region_why`] produced no plan.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PlanFail {
    /// The head block is not usable: it holds an unsupported instruction (named) or is
    /// missing from the input.
    Head(String),
    /// The head was entered fewer than `min_head_count` times.
    Cold,
    /// Expected trip count (`head / entries`) is below `min_trip`.
    Trip,
    /// No cycle through the head exists in the usable blocks.
    NoCycle,
    /// A cycle exists but exceeds the region limits.
    TooBig,
    /// `build` or [`verify_plan`] rejected the selection.
    Build,
}

impl PlanFail {
    /// A short stable label for statistics.
    pub fn label(&self) -> &'static str {
        match self {
            PlanFail::Head(_) => "head-unsupported",
            PlanFail::Cold => "cold",
            PlanFail::Trip => "trip-count",
            PlanFail::NoCycle => "no-cycle",
            PlanFail::TooBig => "too-big",
            PlanFail::Build => "build",
        }
    }
}

/// [`plan_region`] with the reason for a refusal.
pub fn plan_region_why(
    head: u64,
    blocks: &[GuestBlock],
    homes: &StaticHomes,
    opts: &PlanOptions,
) -> Result<RegionPlan, PlanFail> {
    let inline = cfg::Inline {
        max_insts: opts.inline_max_insts,
        max_blocks: opts.inline_max_blocks,
        predicted: opts.predicted,
    };
    let g = cfg::Graph::new(blocks, opts.edge_counts, opts.callable, &inline, opts.func);
    let Some(head_block) = g.blocks.get(&head) else {
        let why = blocks
            .iter()
            .find(|b| b.pc == head)
            .and_then(cfg::block_blocker)
            .unwrap_or_else(|| "missing".into());
        return Err(PlanFail::Head(why));
    };
    let head_count = head_block.count;
    if head_count < opts.min_head_count {
        return Err(PlanFail::Cold);
    }
    if opts.func {
        let order = select::func(&g, head, opts.cfg_min_frac_div).ok_or(PlanFail::TooBig)?;
        return build(&g, head, &order, homes, opts).ok_or(PlanFail::Build);
    }
    if let Some(entries) = opts.entry_count
        && head_count < entries.saturating_mul(opts.min_trip)
    {
        return Err(PlanFail::Trip);
    }
    let trace = select::trace(&g, head);
    let order = if opts.enable_cfg {
        match (select::cfg(&g, head, opts.cfg_min_frac_div), &trace) {
            // Keep the simpler shape when the CFG adds nothing.
            (Some(c), Some(t)) if c.len() <= t.len() => trace,
            (Some(c), _) => Some(c),
            (None, _) => trace,
        }
    } else {
        trace
    }
    .ok_or(PlanFail::NoCycle)?;
    build(&g, head, &order, homes, opts).ok_or(PlanFail::Build)
}

fn build(
    g: &cfg::Graph,
    head: u64,
    order: &[u64],
    homes: &StaticHomes,
    opts: &PlanOptions,
) -> Option<RegionPlan> {
    let alloc_with_calls = opts.alloc_with_calls;
    let index_of = |pc: u64| order.iter().position(|&p| p == pc);
    let edge = |pc: u64| match index_of(pc) {
        Some(i) => Edge::Block(i as u16),
        None => Edge::Exit {
            target: pc,
            dirty: 0,
        },
    };
    let mut blocks: Vec<RegionBlock> = Vec::with_capacity(order.len());
    let mut leaves: Vec<(u16, LeaveKind)> = Vec::new();
    for (at, &pc) in order.iter().enumerate() {
        let src = g.blocks.get(&pc)?;
        let end = match *g.ends.get(&pc)? {
            cfg::Ends::Fall(next) => BlockEnd::Fall(edge(next)),
            cfg::Ends::Jump(t) => BlockEnd::Jump(edge(t)),
            cfg::Ends::Cond { taken, fall } => BlockEnd::Cond {
                taken: edge(taken),
                fallthrough: edge(fall),
            },
            cfg::Ends::Call(next) => {
                leaves.push((at as u16, LeaveKind::Call { next: edge(next) }));
                BlockEnd::Leave { dirty: 0 }
            }
            cfg::Ends::Inline { callee, next } => {
                match index_of(callee) {
                    Some(i) => leaves.push((at as u16, LeaveKind::Inline { callee: i as u16 })),
                    // The callee was trimmed from the selection: a real call when it is
                    // translated, else the region ends here.
                    None if g.callable(callee) => {
                        leaves.push((at as u16, LeaveKind::Call { next: edge(next) }))
                    }
                    None => {}
                }
                BlockEnd::Leave { dirty: 0 }
            }
            cfg::Ends::Leave => BlockEnd::Leave { dirty: 0 },
            cfg::Ends::Ret(next) | cfg::Ends::Guard(next) => {
                leaves.push((at as u16, LeaveKind::Guard { next: edge(next) }));
                BlockEnd::Leave { dirty: 0 }
            }
        };
        blocks.push(RegionBlock {
            pc,
            insts: src.insts.clone(),
            weight: src.count,
            end,
            entry_flags: LabelFlags::Parked,
        });
    }
    let facts = liveness::analyze(&blocks, &leaves);

    // Shape: a trace only has fall-through edges and edges to the head.
    let mut shape = if opts.func {
        RegionShape::Func
    } else {
        RegionShape::LoopTrace
    };
    for list in &facts.succs {
        for &(to, falls) in list {
            if to != 0 && !falls && !opts.func {
                shape = RegionShape::LoopCfg;
            }
        }
    }

    // Label flags.
    for (i, b) in blocks.iter_mut().enumerate() {
        // The callee clobbers EFLAGS, so a block after a call never inherits them.
        let after_call = leaves.iter().any(|(_, kind)| {
            matches!(kind, LeaveKind::Call { next: Edge::Block(t) } if *t as usize == i)
        });
        b.entry_flags = if i != 0 && facts.preds[i] == (1, 1) && !after_call {
            LabelFlags::Inherit
        } else if !facts.flag_live[i] {
            LabelFlags::Dead
        } else {
            LabelFlags::Parked
        };
    }

    let head_weight = blocks[0].weight;
    let real_call = leaves
        .iter()
        .any(|(_, kind)| matches!(kind, LeaveKind::Call { .. }));
    let mut plan = RegionPlan::new(head, shape, blocks);
    plan.leaves = leaves;
    // What the emitter loads and stores (the dirty sets restart at a real call).
    let sync = sync_facts(&plan, &facts.succs);
    plan.regs = if opts.func {
        // A function region runs once per entry: every home is costed against the moves it
        // adds at the entry, the exits and the real calls.
        alloc::allocate_costed(
            &plan,
            &sync,
            &facts.succs,
            homes,
            opts.home_min_refs,
            opts.move_cost,
        )
    } else if !real_call || alloc_with_calls {
        // A call hands the region map back and re-establishes it, which costs a store and a
        // reload per region home each time: without `alloc_with_calls` a loop with calls
        // keeps every register where the static map has it.
        alloc::allocate(
            &plan.blocks,
            facts.live[0],
            homes,
            head_weight,
            opts.home_min_refs,
        )
    } else {
        [RegLoc::Static; 32]
    };
    let homed = plan.region_homed(homes);
    plan.live_in = sync.want_in[0] & homed;
    let mut blocks = core::mem::take(&mut plan.blocks);
    // Exits store exactly the homes that may be dirty on the way there.
    for (i, b) in blocks.iter_mut().enumerate() {
        let dirty = (sync.dirty_in[i] | sync.writes[i]) & homed;
        let fix = |e: &mut Edge| {
            if let Edge::Exit { dirty: d, .. } = e {
                *d = dirty;
            }
        };
        match &mut b.end {
            BlockEnd::Fall(e) | BlockEnd::Jump(e) => fix(e),
            BlockEnd::Cond { taken, fallthrough } => {
                fix(taken);
                fix(fallthrough);
            }
            BlockEnd::Leave { dirty: d } => *d = dirty,
        }
    }
    for (at, kind) in &mut plan.leaves {
        match kind {
            LeaveKind::Call {
                next: Edge::Exit { dirty, .. },
            } => *dirty = 0,
            LeaveKind::Guard {
                next: Edge::Exit { dirty, .. },
            } => {
                let i = *at as usize;
                *dirty = (sync.dirty_in[i] | sync.writes[i]) & homed;
            }
            _ => {}
        }
    }
    plan.blocks = blocks;
    verify_plan(&plan, homes).ok()?;
    Some(plan)
}

/// Whether a plan keeps `guest` in a region home. Test and diagnostics helper.
pub fn has_region_home(plan: &RegionPlan, guest: u8) -> bool {
    matches!(plan.regs[guest as usize], RegLoc::Host(_))
}

#[cfg(test)]
mod tests;
