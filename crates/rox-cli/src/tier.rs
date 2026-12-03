//! Region tier-up for the T1 dispatcher (`ROX_T2=1`, the new T2).
//!
//! The block-entry profile ([rox_t1::T1::enable_entry_profile]) counts T1 block entries for a
//! window. When the window expires [`Tier::promote`] looks for hot loop heads (targets of a
//! backward direct branch out of a hot block), gathers the decoded blocks reachable from each
//! head, asks the planner for a [`RegionPlan`] and compiles it with
//! [rox_t1::T1::compile_region]. A refusal, from either the planner or the emitter, is
//! remembered per head and never retried.
//!
//! R3 (calls): [`gather`] also follows hot direct callees and their PLT thunks, so the planner
//! can inline a small callee into the loop (`ROX_T2_INLINE=n` sets the callee instruction
//! budget, 0 turns it off). A region that keeps real calls embeds its callees' entries, so
//! [`Published::calls`] tells the dispatcher not to retranslate them at the end of the window
//! (that would drop the region on the spot). A loop that runs fewer than
//! `ROX_T2_CALL_INSNS` (32) guest instructions per real call is left to T1
//! (`call-dense`); `ROX_T2_CALL_ALLOC=0` keeps regions with real calls on the static map.
//!
//! Phase detection ([`Tier::rearm_due`], [`Tier::lingering_due`]): later windows open when a
//! new phase of the program shows. New code shows as first translations: after a burst of
//! them followed by a quiet spell, a window recounts the burst's blocks. Old code that turns
//! hot shows in lingering counters (opt-in, `ROX_T2_LINGER=1`): a window's cold blocks keep
//! their counters ([rox_t1::T1::end_entry_profile_lingering]) and a window's worth of their
//! entries makes a promotion pass. Both are rationed to a small fraction of the run time, retranslations
//! included. `ROX_T2_PHASE=0` restores the older rule (re-arm after `ROX_T2_REARM` new
//! translations, doubling, while every window so far was fruitful).
//!
//! Loops are judged by the work a region keeps inside per entry ([`loop_verdict`]): at least
//! [`MIN_TRIP`] trips and [`MIN_INSNS_PER_ENTRY`] guest instructions per entry.
//!
//! Function regions: after the loop heads, [`Tier::promote`] seeds a
//! [`rox_t1::region::RegionShape::Func`] region at every hot block no region covers yet (hot
//! direct-call targets first, then by dynamic weight): everything hot below the seed, ending
//! at returns, indirect branches and side exits; a call of the region's own entry is a paired
//! host call of its body. Such a region runs once per entry, so the planner costs every home
//! against the moves it adds (`ROX_T2_FUNC_REFS`, `ROX_T2_FUNC_MOVE`) and a region without a
//! home or an inlined call is not compiled (`ROX_T2_FUNC_HOMES`). By default only functions
//! that call their own entry are compiled (the shape that measurably pays);
//! `ROX_T2_FUNC=all` takes every seed, `ROX_T2_FUNC=0` none; `ROX_T2_FUNC_MAX` bounds them per
//! window.
//!
//! The planner is a seam: [`Planner`] takes the decoded hot blocks and the static homes and
//! returns a plan. [`default_planner`] is where `rox_t2::region::plan_region` plugs in.

use std::collections::{BTreeMap, HashMap, HashSet};

use rox_a64::{Inst, Op, Persona, SysOp, decode};
use rox_cache::Cache;
use rox_linux_user::HostSpace;
use rox_mem::Memory;
use rox_t1::region::{RegionError, StaticHomes, is_terminator};
use rox_t1::{RegionPlan, T1, TranslatedBlock};

pub use rox_t2::region::GuestBlock as HotBlock;

/// What a planner gets: the loop head, the reachable hot blocks (head first) and the map.
pub type Planner = fn(
    head: u64,
    blocks: &[HotBlock],
    homes: &StaticHomes,
    callable: &[u64],
    predicted: &[(u64, u64)],
) -> Result<RegionPlan, String>;

/// A debugging planner (`ROX_T2_PLANNER=naive`): one-block self-loops, every register where
/// the static map has it, every exit stores everything. It exists to exercise the wiring end to
/// end before the real planner lands; it is never faster than T1.
pub fn naive_planner(
    head: u64,
    blocks: &[HotBlock],
    homes: &StaticHomes,
    _callable: &[u64],
    _predicted: &[(u64, u64)],
) -> Result<RegionPlan, String> {
    naive_plan(head, blocks, homes).ok_or_else(|| "naive".to_string())
}

fn naive_plan(head: u64, blocks: &[HotBlock], homes: &StaticHomes) -> Option<RegionPlan> {
    use rox_t1::region::{
        BlockEnd, Edge, LabelFlags, RegionBlock, RegionShape, region_op_supported,
    };
    let block = blocks.first()?;
    let last = block.insts.last()?;
    let target = direct_target(&last.op)?;
    let next = block.pc + 4 * block.insts.len() as u64;
    if block.pc != head || target != head || !block.insts.iter().all(|i| region_op_supported(&i.op))
    {
        return None;
    }
    let end = match last.op {
        Op::CondBranch { .. } | Op::CompareBranch { .. } | Op::TestBranch { .. } => {
            BlockEnd::Cond {
                taken: Edge::Block(0),
                fallthrough: Edge::Exit {
                    target: next,
                    dirty: u32::MAX,
                },
            }
        }
        _ => BlockEnd::Jump(Edge::Block(0)),
    };
    let plan = RegionPlan::new(
        head,
        RegionShape::LoopTrace,
        vec![RegionBlock {
            pc: head,
            insts: block.insts.clone(),
            weight: block.count,
            end,
            entry_flags: LabelFlags::Parked,
        }],
    );
    rox_t1::region::verify_plan(&plan, homes).ok()?;
    Some(plan)
}

/// The planner the dispatcher uses: `rox_t2::region::plan_region` with R2 enabled. The head's
/// outside-entry count is estimated as its count minus the entries of the gathered blocks that
/// branch back to it (an upper bound on the back-edge traffic).
pub fn default_planner(
    head: u64,
    blocks: &[HotBlock],
    homes: &StaticHomes,
    callable: &[u64],
    predicted: &[(u64, u64)],
) -> Result<RegionPlan, String> {
    use rox_t2::region::{PlanOptions, plan_region_why};
    let head_count = blocks.iter().find(|b| b.pc == head).map_or(0, |b| b.count);
    let back: u64 = blocks
        .iter()
        .filter(|b| {
            b.insts
                .last()
                .and_then(|i| direct_target(&i.op))
                .is_some_and(|t| t == head)
        })
        .map(|b| b.count)
        .sum();
    if std::env::var_os("ROX_T2_PLAN_DEBUG").is_some() {
        eprintln!("rox t2: plan {head:#x} head_count={head_count} back_edge_counts={back}");
    }
    if std::env::var("ROX_T2_PLAN_DEBUG").is_ok_and(|v| v == "2") {
        for b in blocks {
            eprintln!(
                "  blk {:#x} n={} count={} last={}",
                b.pc,
                b.insts.len(),
                b.count,
                b.insts
                    .last()
                    .map_or(String::new(), |i| format!("{:?}", i.op))
            );
        }
    }
    if back == 0 {
        return Err("no-back-edge".to_string());
    }
    let opts = PlanOptions {
        // The trip count is judged after planning, from the plan's own side exits.
        entry_count: None,
        enable_cfg: true,
        callable,
        inline_max_insts: inline_max_insts(),
        inline_max_blocks: INLINE_MAX_BLOCKS,
        predicted,
        alloc_with_calls: std::env::var_os("ROX_T2_CALL_ALLOC").is_none_or(|v| v != "0"),
        ..PlanOptions::default()
    };
    plan_region_why(head, blocks, homes, &opts).map_err(|why| match why {
        rox_t2::region::PlanFail::Head(op) => format!("head:{op}"),
        other => other.label().to_string(),
    })
}

/// Most guest instructions of an inlined callee (`ROX_T2_INLINE=n` overrides, 0 disables).
const INLINE_MAX_INSTS: usize = 48;
/// Most blocks of an inlined callee.
const INLINE_MAX_BLOCKS: usize = 6;

/// Guest instructions a region must run per real call it makes (`ROX_T2_CALL_INSNS=n`).
const MIN_INSNS_PER_CALL: u64 = 32;

fn min_insns_per_call() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("ROX_T2_CALL_INSNS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(MIN_INSNS_PER_CALL)
    })
}

/// An environment knob read once: `name=n`, or `default`.
fn knob(name: &'static str, default: u64, cell: &'static std::sync::OnceLock<u64>) -> u64 {
    *cell.get_or_init(|| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(default)
    })
}

/// Which function regions are compiled (`ROX_T2_FUNC`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FuncMode {
    /// `ROX_T2_FUNC=0`: loop regions only.
    Off,
    /// The default: only functions that call their own entry (recursion), the one shape that
    /// measurably pays (suite `recurse` +7 points; the general mode costs xz and sqlite 2-3%).
    Recursive,
    /// `ROX_T2_FUNC=all`: every hot block no region covers is a seed.
    All,
}

fn func_mode() -> FuncMode {
    static CELL: std::sync::OnceLock<FuncMode> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| match std::env::var("ROX_T2_FUNC").as_deref() {
        Ok("0") => FuncMode::Off,
        Ok("all") => FuncMode::All,
        _ => FuncMode::Recursive,
    })
}

fn func_enabled() -> bool {
    func_mode() != FuncMode::Off
}

/// A `BL` at most this far above its target may be a recursive call of it.
const RECURSION_SPAN: u64 = 0x4000;

/// Function regions compiled per window (`ROX_T2_FUNC_MAX=n`).
fn func_max() -> usize {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_FUNC_MAX", 48, &CELL) as usize
}

/// Region homes a function region needs to be worth compiling (`ROX_T2_FUNC_HOMES=n`).
fn func_min_homes() -> usize {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_FUNC_HOMES", 1, &CELL) as usize
}

/// Net memory operands per entry a register must save for a home in a function region
/// (`ROX_T2_FUNC_REFS=n`).
fn func_min_refs() -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_FUNC_REFS", 2, &CELL)
}

/// What a synchronising move costs in a function region, in saved memory operands
/// (`ROX_T2_FUNC_MOVE=n`).
fn func_move_cost() -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_FUNC_MOVE", 1, &CELL)
}

fn rearm_translated() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("ROX_T2_REARM")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(REARM_TRANSLATED)
    })
}

fn inline_max_insts() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("ROX_T2_INLINE")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(INLINE_MAX_INSTS)
    })
}

/// A region the emitter published, with what it displaced.
#[derive(Clone, Debug)]
pub struct Published {
    /// The region block, published under its head PC.
    pub block: TranslatedBlock,
    /// Guest ranges the region depends on (SMC watch).
    pub ranges: Vec<(u64, u64)>,
    /// T1 blocks unlinked to make room (the old head and paired-call embedders): the
    /// dispatcher must drop its handles and watches for them.
    pub unlinked: Vec<u64>,
    /// Callees the region calls for real: it embeds their entries, so invalidating one of
    /// them drops the region too. The dispatcher must not retranslate them on a whim.
    pub calls: Vec<u64>,
}

/// A region must average this many iterations per entry, estimated from the window: the
/// flow into its side-exit targets (upper bound, those blocks may have other predecessors)
/// may be at most `1/MIN_TRIP` of the head's count.
const MIN_TRIP: u64 = 2;

/// A loop region must run this many guest instructions per entry (its dynamic weight over
/// the flow out of its side exits, [`exit_flow`]). Each entry pays the region's prologue and
/// each exit its stores and a chain probe, and a short region does not earn them back over T1's
/// chained superblocks: measured, regions at 36-180 instructions per entry lose 2-6% (sqlite,
/// lz77, suite sort) while xz's match finder at 235-506 gains 7%.
const MIN_INSNS_PER_ENTRY: u64 = 200;

/// `ROX_T2_MIN_IPE=n` overrides [`MIN_INSNS_PER_ENTRY`].
fn min_insns_per_entry() -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_MIN_IPE", MIN_INSNS_PER_ENTRY, &CELL)
}

/// Whether a loop plan pays, from its window flows: `head` entries of its head block,
/// `exit` flow out of its side exits (≈ region entries) and `insns` dynamic guest
/// instructions. A region is ranked by the work it keeps inside per entry, not by trip count
/// alone: a two-trip loop with a long body pays, a ten-trip loop of four instructions does not.
fn loop_verdict(head: u64, exit: u64, insns: u64) -> Result<(), &'static str> {
    if exit.saturating_mul(min_trip()) > head {
        return Err("low-trip");
    }
    if exit.saturating_mul(min_insns_per_entry()) > insns {
        return Err("short-entry");
    }
    Ok(())
}

/// `ROX_T2_MIN_TRIP=n` overrides [`MIN_TRIP`].
fn min_trip() -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_MIN_TRIP", MIN_TRIP, &CELL)
}

/// `ROX_T2_SKIP=pc,pc` (hex): heads never promoted (bisecting a slow region).
fn skip_heads() -> &'static [u64] {
    static CELL: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        std::env::var("ROX_T2_SKIP")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
            .collect()
    })
}

/// An enclosing loop is published only when at least 1/this of its dynamic weight lies outside
/// regions already published in the window.
const OWN_WEIGHT_DIV: u64 = 4;

/// Entries a block needs in a window to seed a region, besides the relative threshold.
const MIN_HEAD_COUNT: u64 = 1_000;
/// A seed must carry at least 1/this of the window's entries.
const HEAD_DIVISOR: u64 = 2_000;
/// Heads promoted per window, hottest first.
const MAX_HEADS_PER_WINDOW: usize = 16;
/// Decoded blocks gathered per head.
const MAX_GATHER_BLOCKS: usize = 96;
/// A gathered edge must lead to a block with at least 1/this of the head's count.
const COLD_DIV: u64 = 64;
/// Further decoded blocks gathered from callees.
const MAX_GATHER_CALLEE_BLOCKS: usize = 64;
/// Call nesting followed when gathering callees to inline.
const MAX_INLINE_DEPTH: u32 = 2;
/// Instructions decoded per block.
const MAX_BLOCK_INSNS: usize = 64;
/// New T1 translations since the last window before the next window opens (shifted by the
/// back-off).
const REARM_TRANSLATED: u64 = 8;
/// Slots of the dispatcher-entry counter table.
const DISPATCH_SLOTS: usize = 4096;
/// Dispatcher steps between samples of that table.
pub const DISPATCH_SAMPLE: u64 = 1 << 16;
/// A dispatcher target is hot when it took 1/this of a sample.
const DISPATCH_HOT_DIV: u64 = 16;
/// Dispatcher-sampled windows opened at most this often in one run.
const MAX_DISPATCH_ARMS: u32 = 3;
/// Blocks retranslated for one dispatcher-sampled window.
const MAX_NEIGHBOURHOOD: usize = 256;
/// A fruitful window's regions cover at least `FRUITFUL_NUM/FRUITFUL_DEN` of its counted
/// entries.
const FRUITFUL_NUM: u64 = 2;
const FRUITFUL_DEN: u64 = 3;
/// Value of the fruitless counter at which no further window opens (one fruitless window
/// sets it, see [`Tier::window_ended`]).
const MAX_FRUITLESS: u32 = 2;
/// Longest back-off exponent.
const MAX_BACKOFF: u32 = 6;
/// Longest back-off exponent after a window that promoted something.
const PROMOTED_BACKOFF: u32 = 3;

/// Blocks translated again when a window opens under `ROX_T2_REARM_ALWAYS=1`.
const RECOUNT_BLOCKS: usize = 32;

/// `ROX_T2_RECOUNT=n` overrides [`RECOUNT_BLOCKS`].
fn recount_blocks() -> usize {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_RECOUNT", RECOUNT_BLOCKS as u64, &CELL) as usize
}

/// At the end of a window, the counted blocks that took at least 1/this of its entries are
/// translated again without their (patched-out) counters (`ROX_T2_HOT_DIV=n`).
const RETRANSLATE_DIV: u64 = 2_000;

/// See [`RETRANSLATE_DIV`].
pub fn retranslate_divisor() -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_HOT_DIV", RETRANSLATE_DIV, &CELL).max(1)
}

/// First translations since the last window that make a new phase (phase detection).
const PHASE_FRESH: usize = 16;
/// A window opens only once the run has lasted this many times the tier-up time so far
/// (`ROX_T2_PHASE_RATIO=n`): fruitless windows cost at most ~1/this of a run.
const PHASE_COST_RATIO: u64 = 20;
/// A phase window waits until no first translation happened for this long (microseconds):
/// the new phase has settled into its hot code, where a program that keeps translating new
/// code (sqlite, a shell) never has a hot loop for the window to find.
const PHASE_QUIET_US: u64 = 3_000;
/// Lingering-counter entries that make a promotion pass (a window's budget).
pub const LINGER_ENTRIES: u64 = 1_000_000;
/// Least time between two looks at the lingering counters, in microseconds.
const LINGER_CHECK_US: u64 = 1_000;

/// The entry count under which a window's counter lingers after it: the blocks that could
/// not seed a region in that window (see [`MIN_HEAD_COUNT`] and [`HEAD_DIVISOR`]). Opt-in
/// with `ROX_T2_LINGER=1`: lingering counters in blocks that stay warm cost lua 5-7%
/// (measured), and on the app set every later phase was caught by first translations; 0
/// (no lingering) otherwise.
pub fn linger_below(total: u64) -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if phase_mode() && knob("ROX_T2_LINGER", 0, &CELL) != 0 {
        MIN_HEAD_COUNT.max(total / HEAD_DIVISOR)
    } else {
        0
    }
}

/// First translations since the last window that a phase window translates again to count
/// them: every block of the new phase that ran before the window opened, as a rule (they
/// carry no counter, and would never be seen otherwise).
const PHASE_RECOUNT: usize = 192;
/// First translations remembered for [`Tier::recount`].
const MAX_FRESH: usize = 1024;

/// Phase detection on (`ROX_T2_PHASE=0` turns it off, see [`Tier::rearm_due`]).
fn phase_mode() -> bool {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_PHASE", 1, &CELL) != 0
}

/// See [`PHASE_COST_RATIO`].
fn phase_cost_ratio() -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_PHASE_RATIO", PHASE_COST_RATIO, &CELL)
}

/// `ROX_T2_REARM_ALWAYS=1`: keep opening windows after a fruitless one.
fn rearm_always() -> bool {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_REARM_ALWAYS", 0, &CELL) != 0
}

/// Windows opened in one run at most under `ROX_T2_REARM_ALWAYS=1` (`ROX_T2_WINDOWS=n`).
fn max_windows() -> u64 {
    static CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    knob("ROX_T2_WINDOWS", 24, &CELL)
}

/// Counters for the exit report.
#[derive(Clone, Debug, Default)]
pub struct RegionStats {
    /// Profile windows that ended in a promotion pass.
    pub windows: u64,
    /// Loop heads considered.
    pub candidates: u64,
    /// Regions compiled and published.
    pub promoted: u64,
    /// Refusals by reason.
    pub refused: BTreeMap<String, u64>,
    /// Guest instructions in promoted regions (static).
    pub region_insts: u64,
    /// Window entries x instructions covered by promoted regions (dynamic estimate).
    pub covered_insns: u64,
    /// Window entries x instructions over every profiled block (dynamic estimate).
    pub window_insns: u64,
    /// For each instruction (or terminator) kind, the loops it kept a hot block out of a plan.
    pub blockers: BTreeMap<String, u64>,
    /// Windows skipped because the guest is in preemptible mode.
    pub preempt_skips: u64,
    /// Direct calls inlined into promoted regions (static).
    pub inlined: u64,
    /// Function regions among `promoted`.
    pub funcs: u64,
    /// Function-region seeds considered.
    pub func_candidates: u64,
    /// Promotion passes run from lingering counters ([`Tier::lingering_due`]).
    pub lingering_passes: u64,
}

impl RegionStats {
    /// The `ROX_JIT_VERBOSE` / `ROX_T2_STATS` exit line.
    pub fn report(&self) -> String {
        let refused: u64 = self.refused.values().sum();
        let reasons: Vec<String> = self
            .refused
            .iter()
            .map(|(why, n)| format!("{why}={n}"))
            .collect();
        let share = if self.window_insns == 0 {
            0.0
        } else {
            self.covered_insns as f64 * 100.0 / self.window_insns as f64
        };
        let mut blockers: Vec<(&String, &u64)> = self.blockers.iter().collect();
        blockers.sort_by(|a, b| b.1.cmp(a.1));
        let blockers: Vec<String> = blockers.iter().map(|(op, n)| format!("{op}={n}")).collect();
        format!(
            "rox t2: blockers [{}] windows={} candidates={} promoted={} refused={} [{}] region_insts={} window_cover={:.1}% ({}/{} guest insns) inlined={} funcs={}/{} lingering={}",
            blockers.join(","),
            self.windows,
            self.candidates,
            self.promoted,
            refused,
            reasons.join(","),
            self.region_insts,
            share,
            self.covered_insns,
            self.window_insns,
            self.inlined,
            self.funcs,
            self.func_candidates,
            self.lingering_passes,
        )
    }
}

/// Tier-up state of one dispatcher.
#[derive(Debug)]
pub struct Tier {
    planner: Planner,
    /// Heads that were refused (planner or emitter): never retried.
    refused: HashSet<u64>,
    /// Heads with a live region.
    promoted: HashSet<u64>,
    /// Guest blocks inside live regions (function seeds skip them).
    covered: HashSet<u64>,
    /// Callees live regions call for real: a region published at one would unlink them.
    embedded: HashSet<u64>,
    /// Counters.
    pub stats: RegionStats,
    /// Whether the window analysis computes the covered-instruction estimate.
    want_stats: bool,
    /// `stats.translated` when the last window ended.
    translated_at_end: u64,
    /// Windows so far, for the exponential back-off.
    backoff: u32,
    /// Consecutive windows that promoted nothing.
    fruitless: u32,
    /// `ROX_T2_REGION_LIMIT`: compile only this many regions (bisection).
    limit: Option<u64>,
    /// Entries of the last window's blocks that its regions cover, and all its entries.
    last_cover: (u64, u64),
    /// `ROX_T2_PLAN_DEBUG=1`: one line per refused head.
    debug: bool,
    /// Direct-mapped dispatcher-entry counters: tags and counts, `DISPATCH_SLOTS` each.
    dispatch_tags: Box<[u64]>,
    dispatch_counts: Box<[u32]>,
    /// Dispatcher-sampled re-arms so far (each ends in a window that may be fruitless).
    dispatch_arms: u32,
    /// `ROX_T2_DISPATCH_SAMPLE=1`: steady-state windows seeded by dispatcher-hot targets.
    /// Off by default: on lua and sqlite the regions it finds (call-heavy) cost 2-4%.
    dispatch_enabled: bool,
    /// A region compile ran out of code-cache space: the dispatcher must flush the cache
    /// (see `T1Jit::flush_code_cache`) before it runs generated code again.
    pub cache_full: bool,
    /// Every PC translated so far (phase detection).
    seen: HashSet<u64>,
    /// PCs translated for the first time since the last window, oldest first.
    fresh: Vec<u64>,
    /// When the tier-up started (phase detection rations windows by run time).
    started: std::time::Instant,
    /// When [`Tier::lingering_due`] last let the dispatcher look at the lingering counters.
    lingering_checked: std::time::Instant,
    /// When the last first translation happened.
    last_fresh: std::time::Instant,
    /// Fruitless windows in a row after the first: each doubles the run time the next phase
    /// window waits for (a program that keeps translating new code without a hot loop).
    phase_streak: u32,
    /// Retranslations phase windows caused (their recounts), charged at the average
    /// translation time ([`Tier::charge_retranslations`]).
    charged_ns: u64,
}

impl Tier {
    /// A tier using `planner`; `want_stats` enables the dynamic coverage estimate.
    pub fn new(planner: Planner, want_stats: bool) -> Tier {
        Tier {
            planner,
            refused: HashSet::new(),
            promoted: HashSet::new(),
            covered: HashSet::new(),
            embedded: HashSet::new(),
            stats: RegionStats::default(),
            want_stats,
            translated_at_end: 0,
            backoff: 0,
            fruitless: 0,
            last_cover: (0, 0),
            dispatch_tags: vec![0; DISPATCH_SLOTS].into_boxed_slice(),
            dispatch_counts: vec![0; DISPATCH_SLOTS].into_boxed_slice(),
            dispatch_arms: 0,
            cache_full: false,
            seen: HashSet::new(),
            fresh: Vec::new(),
            started: std::time::Instant::now(),
            lingering_checked: std::time::Instant::now(),
            last_fresh: std::time::Instant::now(),
            phase_streak: 0,
            charged_ns: 0,
            dispatch_enabled: std::env::var_os("ROX_T2_DISPATCH_SAMPLE").is_some_and(|v| v != "0"),
            debug: std::env::var_os("ROX_T2_PLAN_DEBUG").is_some(),
            limit: std::env::var("ROX_T2_REGION_LIMIT")
                .ok()
                .and_then(|value| value.parse().ok()),
        }
    }

    /// Another program runs from here on (an exec inside the parallel runtime): forget what
    /// was learned about the old one's code. The counters stay, they describe the run.
    pub fn restart(&mut self) {
        let stats = std::mem::take(&mut self.stats);
        *self = Tier::new(self.planner, self.want_stats);
        self.stats = stats;
    }

    /// The regions were dropped with the translator's blocks (reconfigure, exec, fork).
    pub fn forget_regions(&mut self) {
        self.promoted.clear();
        self.covered.clear();
        self.embedded.clear();
    }

    /// Count one dispatcher entry at `pc` (a block that ran through the dispatcher instead of
    /// a chain: the call/return sites chained code cannot reach, which a block-entry window
    /// opened later never sees). Two array accesses.
    #[inline]
    pub fn note_dispatch(&mut self, pc: u64) {
        if !self.dispatch_enabled {
            return;
        }
        let slot = ((pc >> 2) as usize) & (DISPATCH_SLOTS - 1);
        if self.dispatch_tags[slot] == pc {
            self.dispatch_counts[slot] = self.dispatch_counts[slot].saturating_add(1);
        } else {
            self.dispatch_tags[slot] = pc;
            self.dispatch_counts[slot] = 1;
        }
    }

    /// At a sampling point (every [`DISPATCH_SAMPLE`] dispatcher steps): the dispatcher targets
    /// that took at least `1/DISPATCH_HOT_DIV` of the sample, when a steady-state window
    /// should open for them. The counters restart either way. Fruitless windows stop it.
    pub fn take_dispatch_hot(&mut self) -> Vec<u64> {
        let mut hot = Vec::new();
        let allowed = self.dispatch_enabled
            && self.fruitless < MAX_FRUITLESS
            && self.dispatch_arms < MAX_DISPATCH_ARMS;
        if allowed {
            for slot in 0..DISPATCH_SLOTS {
                if u64::from(self.dispatch_counts[slot]) * DISPATCH_HOT_DIV >= DISPATCH_SAMPLE
                    && self.dispatch_tags[slot] != 0
                {
                    hot.push(self.dispatch_tags[slot]);
                }
            }
        }
        self.dispatch_counts.fill(0);
        self.dispatch_tags.fill(0);
        if !hot.is_empty() {
            self.dispatch_arms += 1;
        }
        hot.sort_unstable();
        hot
    }

    /// The blocks around dispatcher-hot `seeds` that must be translated again to carry
    /// counters: the seeds and what their direct branches reach (loop bodies), not through
    /// calls. `skip` are published region heads.
    pub fn neighbourhood(
        &self,
        mem: &HostSpace,
        persona: Persona,
        seeds: &[u64],
        skip: &HashSet<u64>,
    ) -> Vec<u64> {
        let mut seen: HashSet<u64> = HashSet::new();
        let mut work: Vec<u64> = seeds.to_vec();
        while let Some(pc) = work.pop() {
            if seen.len() >= MAX_NEIGHBOURHOOD || skip.contains(&pc) || !seen.insert(pc) {
                continue;
            }
            let insts = decode_run(mem, persona, pc);
            let Some(last) = insts.last() else { continue };
            let next = pc + 4 * insts.len() as u64;
            match last.op {
                Op::Branch { target } => work.push(target),
                Op::CondBranch { target, .. }
                | Op::CompareBranch { target, .. }
                | Op::TestBranch { target, .. } => {
                    work.push(target);
                    work.push(next);
                }
                Op::BranchLink { .. } | Op::BranchLinkReg { .. } => work.push(next),
                ref op if !is_terminator(op) => work.push(next),
                _ => {}
            }
        }
        let mut out: Vec<u64> = seen.into_iter().collect();
        out.sort_unstable();
        out
    }

    /// Note a translation of `pc`. A PC translated for the first time is new code: a program
    /// entering a new phase translates a burst of it ([`Tier::rearm_due`]); retranslations
    /// (window ends, invalidations, recounts) are not.
    pub fn note_translated(&mut self, pc: u64) {
        if self.seen.insert(pc) {
            self.last_fresh = std::time::Instant::now();
            if self.fresh.len() >= MAX_FRESH {
                self.fresh.drain(..MAX_FRESH / 2);
            }
            self.fresh.push(pc);
        }
    }

    /// Whether the next window should open, given the translations so far and the time the
    /// tier-up has spent (`tier_ns`, windows and region compiles).
    ///
    /// Phase detection (the default): a window opens once [`PHASE_FRESH`] PCs were translated
    /// for the first time since the last one (a new phase of the program brings new code;
    /// retranslations do not count) and the run has lasted [`PHASE_COST_RATIO`] times what
    /// the tier-up cost so far. The second test bounds the cost of fruitless windows to a few
    /// percent of any run, whatever its code does, while a long program still gets a window
    /// for every phase: the wait grows with the windows already paid for, not with a
    /// translation count that retranslations inflate. The window counts the newest blocks of
    /// the phase ([`Tier::recount`]) and every block translated while it is open.
    ///
    /// `ROX_T2_PHASE=0` restores the translation-count rule: a window after
    /// `ROX_T2_REARM << backoff` new translations while every window so far was fruitful
    /// (`ROX_T2_REARM_ALWAYS=1`: also after fruitless ones).
    pub fn rearm_due(&self, translated: u64, tier_ns: u64) -> bool {
        if phase_mode() {
            if self.stats.windows >= max_windows() || self.fresh.len() < PHASE_FRESH {
                return false;
            }
            let now = std::time::Instant::now();
            if now.duration_since(self.last_fresh).as_micros() < u128::from(PHASE_QUIET_US) {
                return false;
            }
            let elapsed = now.duration_since(self.started).as_nanos() as u64;
            let cost = tier_ns.saturating_add(self.charged_ns) << self.phase_streak.min(6);
            return elapsed >= cost.saturating_mul(phase_cost_ratio());
        }
        if self.fruitless >= MAX_FRUITLESS && !rearm_always() {
            return false;
        }
        if rearm_always() && self.stats.windows >= max_windows() {
            return false;
        }
        translated.saturating_sub(self.translated_at_end) >= rearm_translated() << self.backoff
    }

    /// Whether the dispatcher should sum the lingering counters now (every
    /// [`LINGER_CHECK_US`] at most) and, when they hold [`LINGER_ENTRIES`], run a promotion
    /// pass from them ([`T1::end_entry_profile_lingering`]). The same run-time ration as
    /// [`Tier::rearm_due`] applies: a pass costs what a window's promotion costs.
    ///
    /// This is the phase detector for code that was translated (and counted, cold) before
    /// its phase began, which no count of new translations can see: xz translates its match
    /// finder during start-up and runs it hot for the rest of the run.
    pub fn lingering_due(&mut self, tier_ns: u64) -> bool {
        if !phase_mode() || self.stats.windows >= max_windows() {
            return false;
        }
        let now = std::time::Instant::now();
        if now.duration_since(self.lingering_checked).as_micros() < u128::from(LINGER_CHECK_US) {
            return false;
        }
        self.lingering_checked = now;
        let elapsed = now.duration_since(self.started).as_nanos() as u64;
        elapsed >= tier_ns.saturating_add(self.charged_ns).saturating_mul(phase_cost_ratio())
    }

    /// Charge `blocks` retranslations the tier-up caused, at `average_ns` each, to the cost
    /// [`Tier::rearm_due`] and [`Tier::lingering_due`] ration (they happen later, in
    /// ordinary translation time).
    pub fn charge_retranslations(&mut self, blocks: usize, average_ns: u64) {
        self.charged_ns = self
            .charged_ns
            .saturating_add((blocks as u64).saturating_mul(average_ns));
    }

    /// The blocks that may be translated again to carry counters when a window opens: the
    /// newest first translations since the last window (phase mode), or the newest of
    /// `recent` under `ROX_T2_REARM_ALWAYS=1`; never a region, nor a callee a region embeds.
    pub fn recount(&self, recent: &[u64]) -> Vec<u64> {
        let (source, limit): (&[u64], usize) = if phase_mode() {
            (&self.fresh, PHASE_RECOUNT)
        } else if rearm_always() {
            (recent, recount_blocks())
        } else {
            return Vec::new();
        };
        let mut out: Vec<u64> = source
            .iter()
            .rev()
            .take(limit)
            .copied()
            .filter(|pc| !self.promoted.contains(pc) && !self.embedded.contains(pc))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Note that a window ended after `translated` translations.
    ///
    /// A window is fruitful when its regions cover at least two thirds of the entries it
    /// counted. Each window costs a round of counters and retranslations (1-3% of a short
    /// run), which a region-dominated phase pays back many times and anything else does not:
    /// a fruitful window doubles the translations the next one waits for and the first
    /// fruitless one is the last. Under `ROX_T2_REARM_ALWAYS=1` a fruitless window quadruples
    /// the wait instead (up to [`MAX_BACKOFF`]; at most [`PROMOTED_BACKOFF`] when it promoted
    /// something).
    pub fn window_ended(&mut self, translated: u64, promoted: usize) {
        self.translated_at_end = translated;
        self.fresh.clear();
        let (covered, total) = self.last_cover;
        let fruitful = promoted > 0
            && covered.saturating_mul(FRUITFUL_DEN) >= total.saturating_mul(FRUITFUL_NUM);
        if self.debug {
            eprintln!(
                "rox t2: window {} promoted={promoted} cover={covered}/{total} fruitful={fruitful}",
                self.stats.windows
            );
        }
        if fruitful {
            self.phase_streak = 0;
        } else if self.stats.windows > 1 {
            self.phase_streak += 1;
        }
        if fruitful {
            self.fruitless = 0;
            self.backoff = (self.backoff + 1).min(MAX_BACKOFF);
        } else {
            self.fruitless = MAX_FRUITLESS;
            self.backoff = (self.backoff + 2).min(MAX_BACKOFF);
            if promoted > 0 {
                self.backoff = self.backoff.min(PROMOTED_BACKOFF);
            }
        }
    }

    /// Record a skipped window (preemptible mode).
    pub fn skipped_preempt(&mut self) {
        self.stats.preempt_skips += 1;
    }

    /// Find the hot loop heads of a finished window and promote what the planner accepts.
    ///
    /// Returns the published regions: the dispatcher replaces its handles with them and watches
    /// their ranges.
    pub fn promote(
        &mut self,
        t1: &mut T1,
        cache: &mut Cache,
        mem: &HostSpace,
        persona: Persona,
        counts: &[(u64, u64)],
    ) -> Vec<Published> {
        self.promote_recorded(t1, cache, mem, persona, counts, &[])
    }

    /// [Tier::promote] for a window recorded by an earlier process (the transparent code
    /// cache): `recorded` gives the guest extent each counted block had when it was counted,
    /// for the blocks this translator does not have.
    pub fn promote_recorded(
        &mut self,
        t1: &mut T1,
        cache: &mut Cache,
        mem: &HostSpace,
        persona: Persona,
        counts: &[(u64, u64)],
        recorded: &[(u64, u32)],
    ) -> Vec<Published> {
        self.stats.windows += 1;
        let mut published = Vec::new();
        let mut by_pc: HashMap<u64, u64> = HashMap::new();
        for &(pc, count) in counts {
            *by_pc.entry(pc).or_insert(0) += count;
        }
        let total: u64 = by_pc.values().sum();
        if self.debug {
            eprintln!(
                "rox t2: window {} blocks={} entries={total}",
                self.stats.windows,
                by_pc.len()
            );
        }
        self.last_cover = (0, total);
        if total == 0 {
            return published;
        }
        if self.want_stats {
            let mut sum = 0u64;
            for (&pc, &count) in &by_pc {
                sum += count * decode_run(mem, persona, pc).len() as u64;
            }
            self.stats.window_insns += sum;
        }
        let threshold = MIN_HEAD_COUNT.max(total / HEAD_DIVISOR);
        let heads = loop_heads(mem, persona, &by_pc, threshold);
        let homes = t1.static_homes();
        // Translated blocks, sorted: callees a region may call for real (see `PlanOptions`).
        let mut callable: Vec<u64> = t1.guest_blocks().map(|(pc, _)| pc).collect();
        callable.sort_unstable();
        // Guest extent of each T1 block: a superblock runs through not-taken conditional
        // branches, and the blocks inside it have no entry count of their own.
        let mut extents: HashMap<u64, u64> = recorded
            .iter()
            .map(|&(pc, bytes)| (pc, u64::from(bytes)))
            .collect();
        extents.extend(t1.guest_blocks().map(|(pc, bytes)| (pc, u64::from(bytes))));
        let mut plans: Vec<(u64, RegionPlan)> = Vec::new();
        for head in heads.into_iter().take(MAX_HEADS_PER_WINDOW) {
            if self.refused.contains(&head) || self.promoted.contains(&head) {
                continue;
            }
            self.stats.candidates += 1;
            let thunk = |pc: u64| t1.is_thunk_entry(mem, pc);
            let (blocks, predicted) = gather(mem, persona, &by_pc, &extents, head, &thunk);
            let plan = match (self.planner)(head, &blocks, &homes, &callable, &predicted) {
                Ok(plan) => plan,
                Err(why) => {
                    // Name the instructions that keep hot blocks of this loop out of a region.
                    let head_count = by_pc.get(&head).copied().unwrap_or(0);
                    let mut blockers: Vec<String> = Vec::new();
                    for block in &blocks {
                        if block.count.saturating_mul(8) >= head_count {
                            for op in rox_t2::region::block_blockers(block) {
                                if !blockers.contains(&op) {
                                    blockers.push(op);
                                }
                            }
                        }
                    }
                    for op in &blockers {
                        *self.stats.blockers.entry(op.clone()).or_insert(0) += 1;
                    }
                    if self.debug {
                        eprintln!(
                            "rox t2: head {head:#x} count={head_count} blocks={} plan-fail={why} blockers=[{}]",
                            blocks.len(),
                            blockers.join(",")
                        );
                    }
                    self.refuse(head, format!("plan:{why}"));
                    continue;
                }
            };
            if std::env::var("ROX_T2_PLAN_DEBUG").is_ok_and(|v| v == "2") {
                eprintln!("rox t2: plan for {head:#x}: regs={:?}", plan.regs);
                for (i, b) in plan.blocks.iter().enumerate() {
                    eprintln!(
                        "  [{i}] {:#x} n={} w={} end={:x?} leave={:x?}",
                        b.pc,
                        b.insts.len(),
                        b.weight,
                        b.end,
                        plan.leave_kind(i)
                    );
                }
            }
            // Side-exit flow per head entry: a dispatch-loop head (interpreters) leaves for a
            // handler almost every iteration, and such a region only adds boundary cost.
            let head_weight = plan.blocks[0].weight.max(1);
            let exit_flow = exit_flow(&plan, &by_pc);
            // A real call hands the region map back and takes it again, and the time is in the
            // callee anyway: a loop that is mostly calls is better left to T1's superblocks.
            let mut call_flow = 0u64;
            let mut insn_flow = 0u64;
            for (i, block) in plan.blocks.iter().enumerate() {
                insn_flow += block.weight.saturating_mul(block.insts.len() as u64);
                if matches!(
                    plan.leave_kind(i),
                    Some(rox_t1::region::LeaveKind::Call { .. })
                ) {
                    call_flow += block.weight;
                }
            }
            if call_flow.saturating_mul(min_insns_per_call()) > insn_flow {
                if self.debug {
                    eprintln!(
                        "rox t2: head {head:#x} call-dense: insns={insn_flow} calls={call_flow}"
                    );
                }
                self.refuse(head, "call-dense".to_string());
                continue;
            }
            let verdict = loop_verdict(head_weight, exit_flow, insn_flow);
            if self.debug {
                eprintln!(
                    "rox t2: head {head:#x} {}: head={head_weight} exit_flow={exit_flow} insn_flow={insn_flow} blocks={} ipe={}",
                    verdict.err().unwrap_or("ok"),
                    plan.blocks.len(),
                    insn_flow / exit_flow.max(1)
                );
            }
            if let Err(why) = verdict {
                self.refuse(head, why.to_string());
                continue;
            }
            if skip_heads().contains(&head) {
                self.refuse(head, "skip".to_string());
                continue;
            }
            plans.push((head, plan));
        }
        // Innermost loops first. A plan that mostly re-covers blocks of an already published
        // region (an enclosing loop with little weight of its own) is not published twice.
        plans.sort_by_key(|(head, plan)| (plan.blocks.len(), *head));
        let mut covered: HashSet<u64> = HashSet::new();
        let mut counted: HashSet<u64> = HashSet::new();
        for (_, plan) in plans {
            let head = plan.entry_pc;
            if self.limit.is_some_and(|limit| self.stats.promoted >= limit) {
                break;
            }
            let weight = |keep: &dyn Fn(u64) -> bool| -> u64 {
                plan.blocks
                    .iter()
                    .filter(|b| keep(b.pc))
                    .map(|b| b.weight * b.insts.len() as u64)
                    .sum()
            };
            let own = weight(&|pc| !covered.contains(&pc));
            let all = weight(&|_| true);
            if own.saturating_mul(OWN_WEIGHT_DIV) < all {
                self.refuse(head, "overlap".to_string());
                continue;
            }
            self.publish_plan(
                t1,
                cache,
                mem,
                persona,
                &plan,
                &by_pc,
                &mut covered,
                &mut counted,
                &mut published,
            );
        }
        if func_enabled() {
            self.promote_funcs(
                t1,
                cache,
                mem,
                persona,
                &by_pc,
                &extents,
                &callable,
                threshold,
                &mut covered,
                &mut counted,
                &mut published,
            );
        }
        self.covered.extend(covered);
        published
    }

    /// Compile `plan` and record what it publishes. Returns whether a region was published.
    #[allow(clippy::too_many_arguments)]
    fn publish_plan(
        &mut self,
        t1: &mut T1,
        cache: &mut Cache,
        mem: &HostSpace,
        persona: Persona,
        plan: &RegionPlan,
        by_pc: &HashMap<u64, u64>,
        covered: &mut HashSet<u64>,
        counted: &mut HashSet<u64>,
        published: &mut Vec<Published>,
    ) -> bool {
        let head = plan.entry_pc;
        match t1.compile_region(cache, mem, plan, persona) {
            Ok(region) => {
                self.stats.promoted += 1;
                self.stats.region_insts += plan.insn_count() as u64;
                self.stats.inlined += plan
                    .leaves
                    .iter()
                    .filter(|(_, kind)| matches!(kind, rox_t1::region::LeaveKind::Inline { .. }))
                    .count() as u64;
                if self.want_stats {
                    // Each profiled block once, by its own entry count.
                    for block in &plan.blocks {
                        if !counted.insert(block.pc) {
                            continue;
                        }
                        if let Some(&c) = by_pc.get(&block.pc) {
                            self.stats.covered_insns += c * block.insts.len() as u64;
                        }
                    }
                    self.stats.covered_insns =
                        self.stats.covered_insns.min(self.stats.window_insns);
                }
                self.promoted.insert(head);
                self.embedded
                    .extend(plan.blocks.iter().enumerate().filter_map(|(i, b)| {
                        match b.insts.last().map(|inst| inst.op) {
                            Some(Op::BranchLink { target })
                                if !matches!(
                                    plan.leave_kind(i),
                                    Some(rox_t1::region::LeaveKind::Inline { .. })
                                ) =>
                            {
                                Some(target)
                            }
                            _ => None,
                        }
                    }));
                for block in &plan.blocks {
                    if !covered.contains(&block.pc) {
                        self.last_cover.0 += by_pc.get(&block.pc).copied().unwrap_or(0);
                    }
                }
                covered.extend(plan.blocks.iter().map(|b| b.pc));
                let calls = plan
                    .blocks
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| match b.insts.last().map(|inst| inst.op) {
                        Some(Op::BranchLink { target })
                            if !matches!(
                                plan.leave_kind(i),
                                Some(rox_t1::region::LeaveKind::Inline { .. })
                            ) =>
                        {
                            Some(target)
                        }
                        _ => None,
                    })
                    .collect();
                published.push(Published {
                    calls,
                    block: region.block,
                    ranges: region.ranges,
                    unlinked: region.unlinked,
                });
                true
            }
            Err(RegionError::T1(rox_t1::T1Error::Cache(rox_cache::CacheError::OutOfSpace {
                ..
            }))) => {
                // Not the region's fault: the dispatcher flushes the code cache and a later
                // window may promote the head again.
                self.cache_full = true;
                false
            }
            Err(error) => {
                let why = match error {
                    RegionError::Plan(_) => "plan-invalid".to_string(),
                    RegionError::Unsupported { what, .. } => format!("emit:{what}"),
                    RegionError::T1(_) => "t1-error".to_string(),
                };
                if std::env::var_os("ROX_JIT_VERBOSE").is_some() {
                    eprintln!("rox t2: region {head:#x} refused: {error}");
                }
                self.refuse(head, why);
                false
            }
        }
    }

    /// Function regions: seed at hot blocks no region covers yet (hot direct-call targets
    /// first, then the rest by dynamic weight) and compile what is reachable from each as a
    /// [`rox_t1::region::RegionShape::Func`] region. A function region is run once per entry,
    /// so it has to earn its entry and exit moves: it needs at least [`func_min_homes`]
    /// region homes (or an inlined call), and the same call-density bound as a loop.
    #[allow(clippy::too_many_arguments)]
    fn promote_funcs(
        &mut self,
        t1: &mut T1,
        cache: &mut Cache,
        mem: &HostSpace,
        persona: Persona,
        by_pc: &HashMap<u64, u64>,
        extents: &HashMap<u64, u64>,
        callable: &[u64],
        threshold: u64,
        covered: &mut HashSet<u64>,
        counted: &mut HashSet<u64>,
        published: &mut Vec<Published>,
    ) {
        use rox_t1::region::LeaveKind;
        use rox_t2::region::{PlanOptions, plan_region_why};
        let homes = t1.static_homes();
        let mut call_targets: HashSet<u64> = HashSet::new();
        let mut self_targets: HashSet<u64> = HashSet::new();
        let mut seeds: Vec<(bool, u64, u64)> = Vec::new();
        for (&pc, &count) in by_pc {
            if count < threshold {
                continue;
            }
            let bytes = extents.get(&pc).copied().unwrap_or(0).max(4);
            let mut len = 0u64;
            let mut at = pc;
            while at < pc + bytes && len < 4 * MAX_BLOCK_INSNS as u64 {
                let Ok(word) = mem.read_u32(at) else { break };
                if let Op::BranchLink { target } = decode(word, at, &persona).op
                    && by_pc.get(&target).is_some_and(|&c| c >= threshold)
                {
                    call_targets.insert(target);
                    // A call back to an entry a little below it: recursion, most likely.
                    if target <= at && at - target < RECURSION_SPAN {
                        self_targets.insert(target);
                    }
                }
                at += 4;
                len += 1;
            }
            seeds.push((false, count.saturating_mul(len), pc));
        }
        for seed in &mut seeds {
            seed.0 = call_targets.contains(&seed.2);
        }
        seeds.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
        let mut done = 0usize;
        let mut fresh: Vec<u64> = callable.to_vec();
        for (_, _, seed) in seeds {
            if done >= func_max() || self.limit.is_some_and(|limit| self.stats.promoted >= limit) {
                break;
            }
            if self.refused.contains(&seed)
                || self.promoted.contains(&seed)
                || covered.contains(&seed)
                || self.covered.contains(&seed)
                || self.embedded.contains(&seed)
            {
                continue;
            }
            // Recursion needs a hot direct call of the seed from inside its own function;
            // nothing else is even planned, so the default costs other programs nothing.
            if func_mode() == FuncMode::Recursive && !self_targets.contains(&seed) {
                continue;
            }
            self.stats.func_candidates += 1;
            let thunk = |pc: u64| t1.is_thunk_entry(mem, pc);
            let (mut blocks, predicted) = gather(mem, persona, by_pc, extents, seed, &thunk);
            // One region per block: what another region already holds is an exit here.
            blocks.retain(|b| {
                b.pc == seed || !(covered.contains(&b.pc) || self.covered.contains(&b.pc))
            });
            let opts = PlanOptions {
                func: true,
                callable: &fresh,
                inline_max_insts: inline_max_insts(),
                inline_max_blocks: INLINE_MAX_BLOCKS,
                predicted: &predicted,
                alloc_with_calls: std::env::var_os("ROX_T2_CALL_ALLOC").is_none_or(|v| v != "0"),
                home_min_refs: func_min_refs(),
                move_cost: func_move_cost(),
                ..PlanOptions::default()
            };
            let plan = match plan_region_why(seed, &blocks, &homes, &opts) {
                Ok(plan) => plan,
                Err(why) => {
                    if self.debug {
                        eprintln!("rox t2: func {seed:#x} plan-fail={}", why.label());
                    }
                    self.refuse(seed, format!("func:{}", why.label()));
                    continue;
                }
            };
            let homed = plan.region_homed(&homes).count_ones() as usize;
            let (mut calls, mut inlines, mut insn_flow, mut call_flow) = (0u64, 0u64, 0u64, 0u64);
            for (i, block) in plan.blocks.iter().enumerate() {
                insn_flow += block.weight.saturating_mul(block.insts.len() as u64);
                match plan.leave_kind(i) {
                    Some(LeaveKind::Call { .. }) => {
                        calls += 1;
                        call_flow += block.weight;
                    }
                    Some(LeaveKind::Inline { .. }) => inlines += 1,
                    _ => {}
                }
            }
            if self.debug {
                eprintln!(
                    "rox t2: func {seed:#x} blocks={} insns={} homes={homed} calls={calls} inlines={inlines} weight={}",
                    plan.blocks.len(),
                    plan.insn_count(),
                    plan.blocks[0].weight
                );
            }
            if std::env::var("ROX_T2_PLAN_DEBUG").is_ok_and(|v| v == "2") {
                eprintln!("  regs={:?}", plan.regs);
                for (i, b) in plan.blocks.iter().enumerate() {
                    eprintln!(
                        "  [{i}] {:#x} n={} w={} end={:x?} leave={:x?}",
                        b.pc,
                        b.insts.len(),
                        b.weight,
                        b.end,
                        plan.leave_kind(i)
                    );
                }
            }
            let recursive = plan.blocks.iter().enumerate().any(|(i, b)| {
                matches!(plan.leave_kind(i), Some(LeaveKind::Call { .. }))
                    && matches!(b.insts.last().map(|inst| inst.op),
                        Some(Op::BranchLink { target }) if target == seed)
            });
            if func_mode() == FuncMode::Recursive && !recursive {
                // Not remembered as refused: the general mode is a different question.
                *self
                    .stats
                    .refused
                    .entry("func:not-recursive".to_string())
                    .or_insert(0) += 1;
                continue;
            }
            if homed < func_min_homes() && inlines == 0 && !recursive {
                self.refuse(seed, "func:no-homes".to_string());
                continue;
            }
            // (A recursive function is mostly its own paired calls, which is the point.)
            if homed != 0
                && !recursive
                && call_flow.saturating_mul(min_insns_per_call()) > insn_flow
            {
                self.refuse(seed, "func:call-dense".to_string());
                continue;
            }
            if self.publish_plan(
                t1, cache, mem, persona, &plan, by_pc, covered, counted, published,
            ) {
                self.stats.funcs += 1;
                done += 1;
                // Publishing unlinked the blocks that embedded the old entry.
                fresh = t1.guest_blocks().map(|(pc, _)| pc).collect();
                fresh.sort_unstable();
            }
        }
    }

    fn refuse(&mut self, head: u64, why: String) {
        self.refused.insert(head);
        *self.stats.refused.entry(why).or_insert(0) += 1;
    }
}

/// The flow out of `plan`'s side exits in the window: each exit target's entry count, once per
/// distinct target (several side exits often share one, a function's common epilogue, and its
/// count is the flow of all of them), plus the weight of every block that leaves the region
/// without a call it pairs. An upper bound: an exit target may have other predecessors.
fn exit_flow(plan: &RegionPlan, by_pc: &HashMap<u64, u64>) -> u64 {
    use rox_t1::region::{BlockEnd, Edge};
    let mut exit_flow = 0u64;
    let mut exit_targets: HashSet<u64> = HashSet::new();
    for block in &plan.blocks {
        let mut add = |edge: Edge| {
            if let Edge::Exit { target, .. } = edge
                && exit_targets.insert(target)
            {
                exit_flow += by_pc.get(&target).copied().unwrap_or(0);
            }
        };
        match block.end {
            BlockEnd::Fall(e) | BlockEnd::Jump(e) => add(e),
            BlockEnd::Cond { taken, fallthrough } => {
                add(taken);
                add(fallthrough);
            }
            BlockEnd::Leave { .. } => {
                if plan
                    .leaves
                    .iter()
                    .all(|&(at, _)| plan.blocks[at as usize].pc != block.pc)
                {
                    exit_flow += block.weight;
                }
            }
        }
    }
    exit_flow
}

/// Decode from `pc` to the first terminator (inclusive), at most [`MAX_BLOCK_INSNS`].
fn decode_run(mem: &HostSpace, persona: Persona, pc: u64) -> Vec<Inst> {
    let mut insts = Vec::new();
    let mut at = pc;
    while insts.len() < MAX_BLOCK_INSNS {
        let Ok(word) = mem.read_u32(at) else { break };
        let mut inst = decode(word, at, &persona);
        // `nop`/hints are architectural no-ops (T1 emits nothing for them) but decode as
        // `System`, which `region_op_supported` refuses; they sit in alignment padding of most
        // hot loops. The word is kept, so the emitter's re-fetch still matches.
        if matches!(
            inst.op,
            Op::System {
                op: SysOp::Nop | SysOp::Hint(_) | SysOp::Yield | SysOp::Sev | SysOp::Sevl
            }
        ) {
            inst.op = Op::Nop;
        }
        let end = is_terminator(&inst.op);
        insts.push(inst);
        if end {
            break;
        }
        at += 4;
    }
    insts
}

/// The direct branch target of a terminator, when it has one.
fn direct_target(op: &Op) -> Option<u64> {
    match *op {
        Op::Branch { target }
        | Op::CondBranch { target, .. }
        | Op::CompareBranch { target, .. }
        | Op::TestBranch { target, .. } => Some(target),
        _ => None,
    }
}

/// Profiled blocks that are the target of a backward direct branch out of a block at least as
/// hot as `threshold`, hottest first. A T1 block is a superblock, so every instruction of the
/// run is scanned, not only the last.
fn loop_heads(
    mem: &HostSpace,
    persona: Persona,
    by_pc: &HashMap<u64, u64>,
    threshold: u64,
) -> Vec<u64> {
    let mut heads: HashMap<u64, u64> = HashMap::new();
    for (&pc, &count) in by_pc {
        if count < threshold {
            continue;
        }
        let mut at = pc;
        let mut scanned = 0;
        // A T1 block may continue past a conditional branch, so keep decoding through those.
        while scanned < 4 * MAX_BLOCK_INSNS {
            let Ok(word) = mem.read_u32(at) else { break };
            let inst = decode(word, at, &persona);
            if let Some(target) = direct_target(&inst.op)
                && target <= at
                && by_pc.get(&target).is_some_and(|&c| c >= threshold)
            {
                let entry = heads.entry(target).or_insert(0);
                *entry = (*entry).max(by_pc[&target]);
            }
            let stop = is_terminator(&inst.op)
                && !matches!(
                    inst.op,
                    Op::CondBranch { .. } | Op::CompareBranch { .. } | Op::TestBranch { .. }
                );
            if stop {
                break;
            }
            at += 4;
            scanned += 1;
        }
    }
    let mut heads: Vec<(u64, u64)> = heads.into_iter().collect();
    heads.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    heads.into_iter().map(|(pc, _)| pc).collect()
}

/// The GOT-loaded target of a PLT thunk (`adrp x16; ldr x17, [x16, #n]; add x16, ...; br x17`)
/// as guest memory has it now. The region guards the value, so a stale read is only slow.
fn plt_target(mem: &HostSpace, insts: &[Inst]) -> Option<u64> {
    let [.., adrp, ldr, _, br] = insts else {
        return None;
    };
    let (a, l, b) = (adrp.word, ldr.word, br.word);
    // adrp xA, page; ldr xT, [xA, #imm]; <any>; br xT
    if a & 0x9f00_0000 != 0x9000_0000 || l & 0xffc0_0000 != 0xf940_0000 {
        return None;
    }
    if b & 0xffff_fc1f != 0xd61f_0000 || (l >> 5) & 31 != a & 31 || l & 31 != (b >> 5) & 31 {
        return None;
    }
    let imm = (((a >> 5) & 0x7ffff) << 2 | ((a >> 29) & 3)) as i64;
    let imm = (imm << 43) >> 43 << 12;
    let slot = (adrp.addr & !0xfff)
        .wrapping_add(imm as u64)
        .wrapping_add(u64::from((l >> 10) & 0xfff) * 8);
    let target = mem.read_u64(slot).ok()?;
    (target != 0 && target & 3 == 0).then_some(target)
}

/// The decoded blocks reachable from `head` over direct edges, head first, following only
/// hot edges (a profiled target, or the fall-through of a block that has a count), and into
/// hot direct callees (inlining candidates) and their PLT thunks. Also returns the predicted
/// targets of those thunks as `(block pc, target)`.
fn gather(
    mem: &HostSpace,
    persona: Persona,
    by_pc: &HashMap<u64, u64>,
    extents: &HashMap<u64, u64>,
    head: u64,
    thunk: &dyn Fn(u64) -> bool,
) -> (Vec<HotBlock>, Vec<(u64, u64)>) {
    let head_count = by_pc.get(&head).copied().unwrap_or(0);
    let mut blocks: Vec<HotBlock> = Vec::new();
    let mut predicted: Vec<(u64, u64)> = Vec::new();
    // (pc, flow into it, start of the T1 block the flow is in, call depth, whether the flow
    // is uncounted fall-in flow that adds to what the block already has)
    let mut index: HashMap<u64, usize> = HashMap::new();
    let mut work: Vec<(u64, u64, u64, u32, bool)> = vec![(head, head_count, head, 0, false)];
    let mut steps = 0;
    // The loop's own blocks first: callees must not crowd them out of the budget.
    loop {
        let own = work.iter().rposition(|item| item.3 == 0);
        let Some((pc, flow, unit, depth, adds)) = (match own {
            Some(at) => Some(work.remove(at)),
            None => work.pop(),
        }) else {
            break;
        };
        steps += 1;
        if steps > 64 * (MAX_GATHER_BLOCKS + MAX_GATHER_CALLEE_BLOCKS) {
            break;
        }
        let seen = index.get(&pc).copied();
        if seen.is_some() && !adds {
            continue;
        }
        let cap = if depth == 0 {
            MAX_GATHER_BLOCKS
        } else {
            MAX_GATHER_BLOCKS + MAX_GATHER_CALLEE_BLOCKS
        };
        if seen.is_none() && blocks.len() >= cap {
            continue;
        }
        let insts = match seen {
            Some(i) => blocks[i].insts.clone(),
            None => decode_run(mem, persona, pc),
        };
        let Some(last) = insts.last().copied() else {
            continue;
        };
        let next = pc + 4 * insts.len() as u64;
        // `from` is the flow of a fall-through edge (0 for a taken one). A T1 superblock runs
        // through not-taken conditional branches, so a block inside it is entered by falling
        // in (not counted) as well as through its own entry (counted, when it was also
        // translated on its own); several superblocks may fall into the same block.
        let mut succ = |target: u64, from: u64, depth: u32| {
            let falls_in = from != 0
                && extents
                    .get(&unit)
                    .is_some_and(|&bytes| target > unit && target < unit + bytes);
            let own = by_pc.get(&target).copied();
            let uses_from = from != 0 && (falls_in || own.is_none());
            if index.contains_key(&target) {
                if uses_from {
                    work.push((
                        target,
                        from,
                        if falls_in { unit } else { target },
                        depth,
                        true,
                    ));
                }
                return;
            }
            let c = match own {
                Some(c) if falls_in => c.saturating_add(from),
                Some(c) => c,
                None => from,
            };
            // Cold arms (error paths) would only crowd the loop out of the block budget.
            if c != 0 && c.saturating_mul(COLD_DIV) >= head_count {
                work.push((
                    target,
                    c,
                    if falls_in { unit } else { target },
                    depth,
                    uses_from,
                ));
            }
        };
        // A revisit only passes the extra flow down the fall-through chain.
        let again = seen.is_some();
        match last.op {
            Op::Branch { target } if !again => succ(target, 0, depth),
            Op::CondBranch { target, .. }
            | Op::CompareBranch { target, .. }
            | Op::TestBranch { target, .. } => {
                if !again {
                    succ(target, 0, depth);
                }
                succ(next, flow, depth);
            }
            // A call resumes after itself: the continuation is part of the loop. A hot direct
            // callee is gathered too, for the planner to inline.
            Op::BranchLink { target } => {
                succ(next, flow, depth);
                // A native libc routine stays a real call (rox-thunks).
                if !again && depth < MAX_INLINE_DEPTH && target != next && !thunk(target) {
                    succ(target, 0, depth + 1);
                }
            }
            Op::BranchReg { .. } if depth > 0 && !again => {
                if let Some(target) = plt_target(mem, &insts)
                    && !thunk(target)
                {
                    predicted.push((pc, target));
                    succ(target, 0, depth);
                }
            }
            ref op if !is_terminator(op) => succ(next, flow, depth),
            _ => {}
        }
        match seen {
            Some(i) => blocks[i].count = blocks[i].count.saturating_add(flow),
            None => {
                index.insert(pc, blocks.len());
                blocks.push(HotBlock {
                    pc,
                    insts,
                    count: flow,
                });
            }
        }
    }
    // Head first, the rest by address for a deterministic planner input.
    let rest = 1.min(blocks.len());
    blocks[rest..].sort_by_key(|block| block.pc);
    (blocks, predicted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_t1::region::{BlockEnd, Edge, LabelFlags, RegionBlock, RegionShape};

    fn block(pc: u64, weight: u64, end: BlockEnd) -> RegionBlock {
        RegionBlock {
            pc,
            insts: Vec::new(),
            weight,
            end,
            entry_flags: LabelFlags::Parked,
        }
    }

    fn exit(target: u64) -> Edge {
        Edge::Exit { target, dirty: 0 }
    }

    /// Three side exits into one epilogue (xz's binary-tree match finder) are one exit flow,
    /// not three: counting the target once per edge made a 6-trip loop look like 2 trips.
    #[test]
    fn exit_flow_counts_each_target_once() {
        let plan = RegionPlan::new(
            0x100,
            RegionShape::LoopCfg,
            vec![
                block(
                    0x100,
                    60,
                    BlockEnd::Cond {
                        taken: Edge::Block(1),
                        fallthrough: exit(0x200),
                    },
                ),
                block(
                    0x110,
                    50,
                    BlockEnd::Cond {
                        taken: exit(0x200),
                        fallthrough: Edge::Block(2),
                    },
                ),
                block(
                    0x120,
                    40,
                    BlockEnd::Cond {
                        taken: exit(0x200),
                        fallthrough: exit(0x300),
                    },
                ),
            ],
        );
        let by_pc: HashMap<u64, u64> = [(0x200, 9), (0x300, 1), (0x100, 60)].into();
        assert_eq!(exit_flow(&plan, &by_pc), 10);
    }

    /// Unprofiled exit targets add nothing.
    #[test]
    fn exit_flow_ignores_unprofiled_targets() {
        let plan = RegionPlan::new(
            0x100,
            RegionShape::LoopTrace,
            vec![block(
                0x100,
                60,
                BlockEnd::Cond {
                    taken: Edge::Block(0),
                    fallthrough: exit(0x400),
                },
            )],
        );
        assert_eq!(exit_flow(&plan, &HashMap::new()), 0);
    }

    /// Loops are judged by work per entry, not trip count alone.
    #[test]
    fn loop_verdict_ranks_by_work_per_entry() {
        // xz's match finder: ~5 trips, ~235 guest instructions per entry.
        assert_eq!(loop_verdict(100_972, 19_094, 4_503_111), Ok(()));
        // A low-trip loop with a long body pays.
        assert_eq!(loop_verdict(2_500, 1_000, 400_000), Ok(()));
        // A short loop entered often does not (lz77's one-block scan, 43 per entry), however
        // many trips it makes.
        assert_eq!(
            loop_verdict(248_320, 34_590, 1_489_920),
            Err("short-entry")
        );
        // Suite sort's merge loop: 6 trips but 180 instructions per entry.
        assert_eq!(loop_verdict(208_112, 33_157, 5_978_384), Err("short-entry"));
        // An interpreter dispatch loop leaves on every iteration.
        assert_eq!(loop_verdict(335_886, 335_887, 10_000_000), Err("low-trip"));
        // A loop whose exits were never counted is not refused for it.
        assert_eq!(loop_verdict(10_000, 0, 50_000), Ok(()));
    }
}
