//! Region plans: the seam between region *policy* (selection, liveness, register allocation;
//! `rox-t2/src/region/*`) and region *emission* ([`T1::compile_region`]).
//!
//! A [`RegionPlan`] is plain data. A planner never emits code and the emitter never makes a
//! policy decision, so any plan that passes [`verify_plan`] must compile to correct code (or be
//! refused with [`RegionError::Unsupported`]); a bad choice in a valid plan can only be slow.
//! This file is everything a planner needs to know about T1. It does not have to read
//! `compiler.rs`.
//!
//! # What a region is
//!
//! A region is a set of guest basic blocks around a hot loop head (or, for
//! [`RegionShape::Func`], below a function entry or any hot block), compiled as **one T1 block**
//! published under `entry_pc`. It is entered with the ordinary T1 body-entry ABI (static homes
//! live, see [`StaticHomes`]), runs a *preheader* that converts to the region's own register
//! assignment, and leaves through ordinary T1 exits that convert back. Nothing outside the
//! region can tell it from a T1 block.
//!
//! # Guest register numbering and masks
//!
//! Everywhere in this module a guest register is a `u8` in `0..=31`: `0..=30` are `x0..x30`
//! and **31 is SP** ([`GUEST_SP`]). XZR is not a register here. A mask is a `u32` with bit `n`
//! for guest register `n`, which is exactly what [`guest_effects`] returns.
//!
//! # Blocks, layout and edges
//!
//! [`RegionPlan::blocks`] is the **layout order**: the emitter emits the blocks in that order
//! and block 0 is the head (`blocks[0].pc == entry_pc`). Each [`RegionBlock`] is a run of
//! consecutive guest instructions (`insts[i].addr == pc + 4 * i`); the blocks themselves may be
//! anywhere in the guest address space, so a trace through taken branches is a list of
//! non-contiguous blocks. Only the last instruction of a block may be a terminator
//! ([`is_terminator`]), and [`RegionBlock::end`] says what happens after it:
//!
//! | `end` | last instruction | meaning |
//! |---|---|---|
//! | [`BlockEnd::Fall`] | not a terminator | continue at `pc + 4 * len` |
//! | [`BlockEnd::Jump`] | `B` | continue at the branch target |
//! | [`BlockEnd::Cond`] | `B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ` | `taken` at the target, `fallthrough` at `pc + 4 * len` |
//! | [`BlockEnd::Leave`] | any other terminator (`BL`, `BLR`, `BR`, `RET`, `SVC`, ...) | the region ends through T1's normal template for that instruction, unless [`RegionPlan::leaves`] refines it ([`LeaveKind`]: a real call that resumes the region, an inlined call, a guarded indirect branch) |
//!
//! Every continuation is an [`Edge`]: [`Edge::Block`] stays inside the region (an index into
//! `blocks`, whose `pc` must be the continuation PC), [`Edge::Exit`] leaves it at that PC. A
//! **side exit** is therefore an `Edge::Exit` in either slot of a `Cond`: the `taken` slot is
//! a side exit in the taken direction, the `fallthrough` slot one in the not-taken direction.
//! A **back edge** is an `Edge::Block(i)` with `i` at or before the block it leaves;
//! `Edge::Block(i + 1)` out of block `i` in the fall-through position is the layout
//! fall-through and costs nothing; a `taken` edge to block `i + 1` is one too (the emitter
//! inverts the condition). The planner picks the layout so that the hot successor is the next
//! block. Any other in-region edge is a jump to a label at the target block.
//!
//! # Register allocation
//!
//! [`RegionPlan::regs`] holds one [`RegLoc`] per guest register for the whole region:
//!
//! * [`RegLoc::Static`]: wherever the static T1 map has it, i.e. its static home if it has one
//!   and `CpuState` memory otherwise. No entry or exit code. This is the default and the
//!   "affinity" case.
//! * [`RegLoc::Host`]: a region home. The host must come from [`REGION_HOSTS`] and no two
//!   guest registers may share one. If the host is the static home of *another* guest
//!   register, that occupant must not be `Static` (it has to give the register up, see next).
//! * [`RegLoc::Memory`]: `CpuState` memory for the region. For a register with a static home
//!   this releases the home: the preheader stores the home to `CpuState` and every exit reloads
//!   it. This one variant covers both a *borrowed* home (the occupant is not referenced in the
//!   region) and an *evicted* one (it is referenced, as an x86 memory operand).
//!
//! The emitter's obligations, so that a planner can cost its choices:
//!
//! * preheader (once per region entry): store every released static home, then load every
//!   region home in [`RegionPlan::live_in`];
//! * every exit and every fault stub: store the region homes in that exit's `dirty` mask,
//!   reload every released static home;
//! * back edges and internal edges: nothing.
//!
//! `R10` in a region map makes the emitter use `pushfq`/`popfq` instead of the cheaper `lahf`
//! park wherever guest flags live across a flag-clobbering instruction, so allocate it last
//! (it is last in [`REGION_HOSTS`]).
//!
//! # Masks the planner supplies
//!
//! * [`RegionPlan::live_in`]: region-homed registers the preheader must load. It must contain
//!   [`SyncFacts::want_in`]`[0]`: every region-homed register that some path from the head
//!   reads before writing, and every one that may be dirty at the head or at a join the entry
//!   path reaches without writing it (a home that may be dirty has to be valid).
//!   Bits of registers without a region home are ignored.
//! * `dirty` on every [`Edge::Exit`] and [`BlockEnd::Leave`]: region-homed registers the exit
//!   stores back. It must contain every region-homed register that may have been written on
//!   some path from the region entry **or the last real call** to that exit, including by the
//!   exiting block's own instructions (forward may-write dataflow over [`guest_effects`], union
//!   at joins and around back edges; [`SyncFacts::dirty_in`]). The emitter stores exactly its
//!   own recomputation of this set, so the mask is checked but a superset changes nothing.
//!   There is no separate live-out set: a T1 exit must leave *all* guest state architectural,
//!   because the successor is an arbitrary T1 block, T0 or a signal handler.
//!
//! [`verify_plan`] recomputes both by dataflow and rejects a plan that under-approximates.
//!
//! # Flags at labels
//!
//! Inside a block the emitter tracks where guest NZCV lives exactly as T1 does. At a block
//! entry that several edges reach, every incoming edge has to establish one canonical state,
//! which the planner chooses per block ([`RegionBlock::entry_flags`]):
//!
//! * [`LabelFlags::Inherit`]: the block is a straight-line continuation. Allowed only when its
//!   single predecessor is the previous block in layout, falling through. This is every
//!   non-head block of an R1 trace.
//! * [`LabelFlags::Dead`]: no guest flags are live at this label: every path from it, inside
//!   the region and beyond its exits, writes NZCV before reading it. The emitter tracks no
//!   flag value from such a label, so it refuses a plan in which a path from the label
//!   reaches a flag reader, or an exit whose successor reads flags, before a flag writer.
//! * [`LabelFlags::Eflags`]: NZCV is in host EFLAGS in T1's canonical polarity (N = SF,
//!   Z = ZF, V = OF, C = !CF). The usual choice for a loop head whose flags are produced at
//!   the bottom and consumed at the top.
//! * [`LabelFlags::Parked`]: NZCV is in `CpuState::nzcv` in host (`lahf`/`seto`) form. Always
//!   correct, costs a pack on each incoming edge that has live flags.
//!
//! The head's state also governs region entry: the preheader converts from the T1 entry ABI
//! (flags parked in `CpuState::nzcv` when live) to the head's state. `Parked` is the safe
//! default for any label.
//!
//! # What the emitter does with the advisory parts today
//!
//! * `live_in`: verified; the preheader loads the emitter's own [`SyncFacts::want_in`]`[0]`,
//!   and the landing pad of a real call the `want_in` of its continuation.
//! * `dirty`: verified; every exit, fault stub and helper call stores the homes that may be
//!   dirty at its instruction, from the emitter's own [`sync_facts`].
//! * `entry_flags`: the emitter runs its own flag liveness over the region and gives each
//!   label `Dead` or `Parked`; the head additionally carries flags in EFLAGS across the back
//!   edge when the region reads them at its entry. A plan's choice is never trusted for
//!   correctness, so any value that passes [`verify_plan`] is safe.
//! * `shape`, `weight`, `vhomes`, `guards`: not consulted. Any verified plan is emitted from
//!   its edges alone: joins, forward edges and several back edges included.
//!
//! # What the emitter may refuse
//!
//! [`T1::compile_region`] returns [`RegionError::Unsupported`] for anything it cannot emit
//! yet; the caller keeps the T1 blocks. [`region_op_supported`] is the per-instruction
//! predicate (it widens as the emitter grows) and [`RegionShape`] is the per-shape one.

use alloc::vec::Vec;

use rox_a64::{Inst, Op, Persona};
use rox_asm::Reg as HostReg;
use rox_cache::Cache;
use rox_mem::Memory;

use crate::compiler::{T1, region_plain};
pub use crate::compiler::{guest_effects, is_terminator, is_translatable, sets_flags, uses_flags};
use crate::{RegisterMap, T1Error, TranslatedBlock};

/// Guest register number of SP in this module's numbering (bit 31 of every mask).
pub const GUEST_SP: u8 = 31;

/// Number of guest registers a plan allocates: `x0..x30` and SP.
pub const GUEST_REGS: usize = 32;

/// Most blocks a region may hold.
pub const MAX_REGION_BLOCKS: usize = 32;

/// Most guest instructions a region may hold.
pub const MAX_REGION_INSNS: usize = 256;

/// Host registers a region may use as guest homes, **in the order a planner should prefer
/// them when the choice is otherwise free**.
///
/// The first nine are the hosts of T1's default static homes (`RSI` is the link register's);
/// `R10` is free under the default map but disables the `lahf` flag park for the region (see
/// the module docs). Planners must take the set from here instead of hard-coding it.
pub const REGION_HOSTS: [HostReg; 10] = [
    HostReg::RBX,
    HostReg::R12,
    HostReg::R13,
    HostReg::R14,
    HostReg::R15,
    HostReg::RBP,
    HostReg::R8,
    HostReg::R9,
    HostReg::RSI,
    HostReg::R10,
];

/// Whether `host` may be a region home (membership in [`REGION_HOSTS`]).
pub fn is_region_host(host: HostReg) -> bool {
    REGION_HOSTS.iter().any(|h| h.num() == host.num())
}

/// Whether the emitter keeps region homes across this instruction.
///
/// True for the plain integer, load/store and direct-branch templates, SDIV/UDIV, vector
/// loads and stores, scalar FP and NEON (`Simd`) and the hint no-ops. A region containing anything else is refused today (SVE/SME, system
/// registers, exclusives, atomics, and ADC/SBC, for which T1 has no template). The answer is per operation kind: the emitter still
/// refuses an individual encoding it has no template or helper for, and the set widens as it
/// grows, so planners must ask instead of keeping their own list. The terminators a
/// [`BlockEnd::Leave`] block ends on are accepted here when T1 translates them; the emitter
/// takes `BL`, `BLR`, `BR`, `RET` and `SVC` there.
pub fn region_op_supported(op: &Op) -> bool {
    region_plain(op)
        || matches!(
            op,
            Op::Simd { .. }
                | Op::FpCompare { .. }
                | Op::FpUnary { .. }
                | Op::FpBinary { .. }
                | Op::FpTernary { .. }
                | Op::FpCondSelect { .. }
                | Op::FpToInt { .. }
                | Op::IntToFp { .. }
                | Op::FpConvert { .. }
                | Op::FpMov { .. }
                | Op::FpMovGpr { .. }
                | Op::FpMovImm { .. }
        )
        || (is_terminator(op) && is_translatable(op))
}

/// The static T1 register map in region numbering: where each guest register lives at every
/// T1 block boundary, and hence at region entry and at every region exit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StaticHomes {
    host: [Option<HostReg>; GUEST_REGS],
}

impl StaticHomes {
    /// The view of a [`RegisterMap`] (index 31 is SP).
    pub fn from_map(map: &RegisterMap) -> StaticHomes {
        let mut host = [None; GUEST_REGS];
        for (guest, home) in map.mapped() {
            host[guest as usize] = Some(home);
        }
        host[GUEST_SP as usize] = map.sp_home();
        StaticHomes { host }
    }

    /// The static home of guest register `guest` (31 = SP), or `None` when it lives in
    /// `CpuState` memory.
    pub fn home(&self, guest: u8) -> Option<HostReg> {
        self.host.get(guest as usize).copied().flatten()
    }

    /// The guest register whose static home is `host`, if any.
    pub fn occupant(&self, host: HostReg) -> Option<u8> {
        (0..GUEST_REGS as u8).find(|&g| self.home(g).is_some_and(|h| h.num() == host.num()))
    }

    /// Mask of the guest registers that have a static home.
    pub fn mask(&self) -> u32 {
        (0..GUEST_REGS as u8)
            .filter(|&g| self.home(g).is_some())
            .fold(0, |mask, g| mask | 1 << g)
    }
}

/// Where one guest register lives for the whole region. See the module docs.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RegLoc {
    /// Unchanged from the static map: its static home, or `CpuState` memory without one.
    #[default]
    Static,
    /// A region home in this host register (one of [`REGION_HOSTS`]).
    Host(HostReg),
    /// `CpuState` memory for the region; releases the register's static home if it has one
    /// (a borrowed or evicted home).
    Memory,
}

/// Canonical guest-flag state at a block entry. See the module docs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LabelFlags {
    /// Straight-line continuation of the previous block in layout (its only predecessor).
    Inherit,
    /// No guest flags are live here.
    Dead,
    /// NZCV in EFLAGS, canonical polarity (N = SF, Z = ZF, V = OF, C = !CF).
    Eflags,
    /// NZCV in `CpuState::nzcv`, host form. Always correct.
    Parked,
}

/// Where control continues after a block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Edge {
    /// Stay in the region: index into [`RegionPlan::blocks`].
    Block(u16),
    /// Leave the region at guest PC `target` through a T1 chain site.
    Exit {
        /// Guest PC the exit continues at.
        target: u64,
        /// Region-homed registers this exit stores back (superset of the may-dirty set).
        dirty: u32,
    },
}

/// What follows the last instruction of a block. See the table in the module docs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockEnd {
    /// The last instruction is not a terminator; continue at the next PC.
    Fall(Edge),
    /// The last instruction is an unconditional `B`.
    Jump(Edge),
    /// The last instruction is `B.cond`, `CBZ`/`CBNZ` or `TBZ`/`TBNZ`.
    Cond {
        /// The branch-taken continuation (the instruction's target).
        taken: Edge,
        /// The not-taken continuation (the next PC).
        fallthrough: Edge,
    },
    /// The last instruction is any other terminator; the region ends through its T1 template.
    Leave {
        /// Region-homed registers stored back before it (superset of the may-dirty set).
        dirty: u32,
    },
}

/// How the emitter handles the terminator of a [`BlockEnd::Leave`] block when the region does
/// not simply end there (R3: calls and predicted indirect branches inside a region).
///
/// The refinements live in [`RegionPlan::leaves`], beside the blocks, so a planner that does
/// not produce them needs no change: a `Leave` block without an entry ends the region through
/// T1's template for its last instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LeaveKind {
    /// The block ends in a direct `BL` that is executed as a real call (the T1 paired call):
    /// the region map is handed back before it and re-established when the callee returns to
    /// the call's landing pad, and the region continues at `next`, which must be `pc + 4`.
    /// Costs one exit's worth of moves and one preheader's worth per call, so it pays for a
    /// loop whose assignment is mostly `Static`. The callee must already be translated; the
    /// emitter refuses the region otherwise.
    Call {
        /// The continuation after the call (`pc + 4`).
        next: Edge,
    },
    /// The block ends in a direct `BL` whose callee is inlined: region block `callee` starts
    /// at the branch target. The emitter writes `x30 = pc + 4` and continues there; nothing
    /// is pushed on T1's return stack. The callee's `RET` is normally a [`LeaveKind::Guard`]
    /// back to the block after the call.
    Inline {
        /// Index of the region block at the `BL` target.
        callee: u16,
    },
    /// The block ends in `BR`, `RET` or `BLR` whose target is predicted: when the register
    /// equals the guest PC of `next` the region continues there, otherwise the region is left
    /// through T1's indirect exit for that instruction (`BLR` writes `x30` first either way).
    Guard {
        /// The predicted continuation; its PC is the value the register is compared with.
        next: Edge,
    },
}

/// Direction of a side exit, as reported by [`RegionPlan::side_exits`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExitDir {
    /// The branch-taken arm of a conditional branch leaves the region.
    Taken,
    /// The not-taken arm of a conditional branch leaves the region.
    NotTaken,
    /// The only continuation of the block (a `Fall` or `Jump`) leaves the region.
    Always,
}

/// One basic block of a region.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RegionBlock {
    /// Guest PC of the first instruction.
    pub pc: u64,
    /// The decoded instructions, consecutive from `pc`. The emitter re-fetches the words and
    /// refuses the plan if guest memory no longer matches.
    pub insts: Vec<Inst>,
    /// Profile weight (entries). Advisory: the emitter may use it for cold-arm placement only.
    pub weight: u64,
    /// What follows the last instruction.
    pub end: BlockEnd,
    /// Flag state every edge into this block establishes.
    pub entry_flags: LabelFlags,
}

/// The shape class of a region; the emitter gates support per class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegionShape {
    /// R1: a linear trace. Every in-region edge is the layout fall-through or a back edge to
    /// block 0, and at least one edge returns to block 0.
    LoopTrace,
    /// R2: any in-region edges (joins, diamonds, several back edges to the head).
    LoopCfg,
    /// R3: nests and inlined calls. Reserved; verified like `LoopCfg`.
    Nest,
    /// A function (or any hot acyclic code): any in-region edges, and **no edge has to return
    /// to block 0**. The entry is a function entry or a hot block; the region is run once per
    /// entry and leaves through its `RET`, its side exits or an unrefined call. Loops that do
    /// not pass through block 0 are allowed. Verified like `LoopCfg` otherwise.
    Func,
}

/// Guards the planner asks the preheader to hoist. Advisory: the emitter may ignore one and
/// keep the per-instruction checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RegionGuards {
    /// Check `FPCR == 0` (default rounding, no traps) once at region entry.
    pub fpcr_default: bool,
    /// Check the SVE vector length once at region entry.
    pub sve_vl: bool,
}

/// A complete region plan. See the module docs for every invariant.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RegionPlan {
    /// Guest PC of the loop head; the region is published under it.
    pub entry_pc: u64,
    /// Shape class.
    pub shape: RegionShape,
    /// Blocks in layout order; block 0 is the head.
    pub blocks: Vec<RegionBlock>,
    /// Location of each guest register for the region (index 31 is SP).
    pub regs: [RegLoc; GUEST_REGS],
    /// Region-homed registers the preheader loads.
    pub live_in: u32,
    /// Pinned vector homes `(V register, xmm number 8..=15)`. Advisory until WS-C lands them.
    pub vhomes: Vec<(u8, u8)>,
    /// Hoisted guards.
    pub guards: RegionGuards,
    /// Refinements of `Leave` blocks, as `(block index, how)`; see [`LeaveKind`]. Empty by
    /// default: every `Leave` block then ends the region.
    pub leaves: Vec<(u16, LeaveKind)>,
}

impl RegionPlan {
    /// A plan with every register `Static`, no vector homes and no guards.
    pub fn new(entry_pc: u64, shape: RegionShape, blocks: Vec<RegionBlock>) -> RegionPlan {
        RegionPlan {
            entry_pc,
            shape,
            blocks,
            regs: [RegLoc::Static; GUEST_REGS],
            live_in: 0,
            vhomes: Vec::new(),
            guards: RegionGuards::default(),
            leaves: Vec::new(),
        }
    }

    /// The refinement of `Leave` block `block`, if the plan has one.
    pub fn leave_kind(&self, block: usize) -> Option<LeaveKind> {
        self.leaves
            .iter()
            .find(|(index, _)| *index as usize == block)
            .map(|&(_, kind)| kind)
    }

    /// Mask of the guest registers with a region home: `Host(h)` where `h` is not already the
    /// register's static home. These are the registers `live_in` and `dirty` talk about.
    pub fn region_homed(&self, homes: &StaticHomes) -> u32 {
        let mut mask = 0;
        for guest in 0..GUEST_REGS as u8 {
            if let RegLoc::Host(host) = self.regs[guest as usize]
                && homes.home(guest).is_none_or(|h| h.num() != host.num())
            {
                mask |= 1 << guest;
            }
        }
        mask
    }

    /// Mask of the guest registers whose static home the region releases (stored to `CpuState`
    /// in the preheader, reloaded at every exit).
    pub fn released(&self, homes: &StaticHomes) -> u32 {
        let mut mask = 0;
        for guest in 0..GUEST_REGS as u8 {
            let Some(home) = homes.home(guest) else {
                continue;
            };
            let keeps = match self.regs[guest as usize] {
                RegLoc::Static => true,
                RegLoc::Host(host) => host.num() == home.num(),
                RegLoc::Memory => false,
            };
            if !keeps {
                mask |= 1 << guest;
            }
        }
        mask
    }

    /// Total guest instructions.
    pub fn insn_count(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }

    /// The guest byte ranges `[start, end)` the region was translated from, sorted and merged.
    /// This is what SMC invalidation watches.
    pub fn guest_ranges(&self) -> Vec<(u64, u64)> {
        let mut ranges: Vec<(u64, u64)> = self
            .blocks
            .iter()
            .map(|b| (b.pc, b.pc + 4 * b.insts.len() as u64))
            .collect();
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        merged
    }

    /// Every edge that leaves the region at a static PC: `(block index, direction, target PC,
    /// dirty mask)`. A `Leave` block contributes the `next` edge of its refinement, if any;
    /// where its terminator itself goes is not a static PC.
    pub fn side_exits(&self) -> Vec<(u16, ExitDir, u64, u32)> {
        let mut out = Vec::new();
        for (index, block) in self.blocks.iter().enumerate() {
            let mut push = |edge: Edge, dir: ExitDir| {
                if let Edge::Exit { target, dirty } = edge {
                    out.push((index as u16, dir, target, dirty));
                }
            };
            match block.end {
                BlockEnd::Fall(edge) | BlockEnd::Jump(edge) => push(edge, ExitDir::Always),
                BlockEnd::Cond { taken, fallthrough } => {
                    push(taken, ExitDir::Taken);
                    push(fallthrough, ExitDir::NotTaken);
                }
                BlockEnd::Leave { .. } => match self.leave_kind(index) {
                    Some(LeaveKind::Call { next } | LeaveKind::Guard { next }) => {
                        push(next, ExitDir::Always)
                    }
                    Some(LeaveKind::Inline { .. }) | None => {}
                },
            }
        }
        out
    }
}

/// Why [`verify_plan`] rejected a plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlanError {
    /// The block list, an instruction run, an edge or a label state is malformed.
    Shape {
        /// Index of the offending block (0 for whole-plan problems).
        block: u16,
        /// Short static reason.
        what: &'static str,
    },
    /// The register assignment is not implementable.
    Alloc {
        /// The offending guest register (31 = SP).
        guest: u8,
        /// Short static reason.
        what: &'static str,
    },
    /// `live_in` misses region-homed registers that are read before written.
    LiveIn {
        /// The missing registers.
        missing: u32,
    },
    /// An exit's `dirty` mask misses region-homed registers that may have been written.
    Dirty {
        /// Index of the exiting block.
        block: u16,
        /// The missing registers.
        missing: u32,
    },
    /// A vector home is out of range or duplicated.
    VHome,
}

impl core::fmt::Display for PlanError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            PlanError::Shape { block, what } => write!(f, "region block {block}: {what}"),
            PlanError::Alloc { guest, what } => write!(f, "region register {guest}: {what}"),
            PlanError::LiveIn { missing } => write!(f, "live_in misses {missing:#010x}"),
            PlanError::Dirty { block, missing } => {
                write!(f, "exit of block {block}: dirty misses {missing:#010x}")
            }
            PlanError::VHome => f.write_str("bad vector home"),
        }
    }
}

/// Why [`T1::compile_region`] produced no region. In every case the code cache and the
/// existing T1 blocks are untouched.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegionError {
    /// The plan failed [`verify_plan`]: a planner bug.
    Plan(PlanError),
    /// The plan is valid but the emitter does not handle it (yet). Record the head as refused
    /// and keep T1.
    Unsupported {
        /// Guest PC of the instruction or block that caused the refusal.
        pc: u64,
        /// Short static reason, for `ROX_JIT_VERBOSE`.
        what: &'static str,
    },
    /// Translation failed underneath (fetch, encoder, cache full, ...).
    T1(T1Error),
}

impl core::fmt::Display for RegionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RegionError::Plan(error) => write!(f, "invalid region plan: {error}"),
            RegionError::Unsupported { pc, what } => {
                write!(f, "region at {pc:#x} unsupported: {what}")
            }
            RegionError::T1(error) => write!(f, "region: {error}"),
        }
    }
}

impl core::error::Error for RegionError {}

impl From<PlanError> for RegionError {
    fn from(error: PlanError) -> Self {
        RegionError::Plan(error)
    }
}

impl From<T1Error> for RegionError {
    fn from(error: T1Error) -> Self {
        RegionError::T1(error)
    }
}

/// What [`T1::compile_region`] published.
#[derive(Clone, Debug)]
pub struct CompiledRegion {
    /// The region as a T1 block, already published under `entry_pc` (chain map and shadow
    /// dispatch table) in place of the T1 head block. A dispatcher that keeps its own
    /// `pc -> block` map replaces its entry for `guest_pc` with this handle.
    /// `guest_bytes` is the covering span of the head block only; use `ranges` for SMC.
    pub block: TranslatedBlock,
    /// Guest byte ranges `[start, end)` the region depends on ([`RegionPlan::guest_ranges`]).
    pub ranges: Vec<(u64, u64)>,
    /// Host bytes emitted.
    pub host_bytes: u32,
    /// Guest PCs of the T1 blocks that were unlinked to make room: the old block at
    /// `entry_pc` (when one existed) and every block whose paired call embedded its entry.
    /// Their code is unreachable from T1's maps; a dispatcher must drop its own handles for
    /// them (it re-translates on demand, and the entry itself is `block`).
    pub unlinked: Vec<u64>,
}

fn shape(block: usize, what: &'static str) -> PlanError {
    PlanError::Shape {
        block: block as u16,
        what,
    }
}

/// The internal successors of a block as `(target index, is layout fall-through)`,
/// after checking each edge against the PC it must continue at.
fn check_edges(plan: &RegionPlan, index: usize) -> Result<Vec<(usize, bool)>, PlanError> {
    let block = &plan.blocks[index];
    let last = block.insts[block.insts.len() - 1];
    let next_pc = block.pc + 4 * block.insts.len() as u64;
    let terminator = is_terminator(&last.op);
    let cond_target = match last.op {
        Op::CondBranch { target, .. }
        | Op::CompareBranch { target, .. }
        | Op::TestBranch { target, .. } => Some(target),
        _ => None,
    };
    let mut succs = Vec::new();
    let mut edge = |edge: Edge, pc: u64, falls: bool| -> Result<(), PlanError> {
        match edge {
            Edge::Block(target) => {
                let target = target as usize;
                let Some(to) = plan.blocks.get(target) else {
                    return Err(shape(index, "edge to a block out of range"));
                };
                if to.pc != pc {
                    return Err(shape(
                        index,
                        "edge block does not start at the successor pc",
                    ));
                }
                succs.push((target, falls && target == index + 1));
            }
            Edge::Exit { target, .. } => {
                if target != pc {
                    return Err(shape(index, "exit target is not the successor pc"));
                }
            }
        }
        Ok(())
    };
    match block.end {
        BlockEnd::Fall(e) => {
            if terminator {
                return Err(shape(index, "Fall after a terminator"));
            }
            edge(e, next_pc, true)?;
        }
        BlockEnd::Jump(e) => {
            let Op::Branch { target } = last.op else {
                return Err(shape(index, "Jump without a B"));
            };
            // A jump to the next block in layout is emitted as a fall-through.
            edge(e, target, true)?;
        }
        BlockEnd::Cond { taken, fallthrough } => {
            let Some(target) = cond_target else {
                return Err(shape(index, "Cond without a conditional branch"));
            };
            // The emitter inverts the condition, so a taken edge to the next block in layout
            // is a fall-through as well.
            edge(taken, target, true)?;
            edge(fallthrough, next_pc, true)?;
        }
        BlockEnd::Leave { .. } => {
            if !terminator || cond_target.is_some() || matches!(last.op, Op::Branch { .. }) {
                return Err(shape(index, "Leave needs a non-direct-branch terminator"));
            }
            match plan.leave_kind(index) {
                None => {}
                Some(LeaveKind::Call { next }) => {
                    let Op::BranchLink { target } = last.op else {
                        return Err(shape(index, "Call without a BL"));
                    };
                    if target == next_pc {
                        return Err(shape(index, "Call of the next instruction"));
                    }
                    edge(next, next_pc, true)?;
                }
                Some(LeaveKind::Inline { callee }) => {
                    let Op::BranchLink { target } = last.op else {
                        return Err(shape(index, "Inline without a BL"));
                    };
                    edge(Edge::Block(callee), target, true)?;
                }
                Some(LeaveKind::Guard { next }) => {
                    if !matches!(
                        last.op,
                        Op::BranchReg { .. } | Op::Ret { .. } | Op::BranchLinkReg { .. }
                    ) {
                        return Err(shape(index, "Guard without BR, RET or BLR"));
                    }
                    // The predicted target is whatever PC the edge names.
                    let pc = match next {
                        Edge::Block(to) => match plan.blocks.get(to as usize) {
                            Some(block) => block.pc,
                            None => return Err(shape(index, "edge to a block out of range")),
                        },
                        Edge::Exit { target, .. } => target,
                    };
                    edge(next, pc, true)?;
                }
            }
        }
    }
    Ok(succs)
}

/// Check a plan against every invariant in the module docs, for the static map `homes`
/// (normally [`T1::static_homes`]).
///
/// The checks: block list and instruction runs well-formed and within the limits; every edge
/// consistent with the instruction it follows; shape class respected; label states legal;
/// register assignment implementable (legal, unique hosts; occupants of taken static homes
/// released); `live_in` and every `dirty` mask at least the dataflow answer; vector homes in
/// range. It does **not** check flag-state semantics of `Dead`/`Eflags` labels (the emitter
/// does, against its own flag tracking, and refuses with `Unsupported`), nor that the
/// instructions still match guest memory.
pub fn verify_plan(plan: &RegionPlan, homes: &StaticHomes) -> Result<(), PlanError> {
    let blocks = &plan.blocks;
    if blocks.is_empty() {
        return Err(shape(0, "no blocks"));
    }
    if blocks.len() > MAX_REGION_BLOCKS || plan.insn_count() > MAX_REGION_INSNS {
        return Err(shape(0, "region too large"));
    }
    if blocks[0].pc != plan.entry_pc {
        return Err(shape(0, "block 0 is not the entry"));
    }
    for (index, block) in blocks.iter().enumerate() {
        if block.insts.is_empty() {
            return Err(shape(index, "empty block"));
        }
        if block.pc & 3 != 0 {
            return Err(shape(index, "misaligned pc"));
        }
        let last = block.insts.len() - 1;
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.addr != block.pc + 4 * i as u64 {
                return Err(shape(index, "instructions are not consecutive"));
            }
            if i != last && is_terminator(&inst.op) {
                return Err(shape(index, "terminator before the end of a block"));
            }
        }
        if blocks[..index].iter().any(|other| other.pc == block.pc) {
            return Err(shape(index, "duplicate block pc"));
        }
    }

    for (at, &(block, _)) in plan.leaves.iter().enumerate() {
        let index = block as usize;
        if !matches!(
            blocks.get(index).map(|block| block.end),
            Some(BlockEnd::Leave { .. })
        ) {
            return Err(shape(
                index,
                "leave refinement of a block that is not a Leave",
            ));
        }
        if plan.leaves[..at].iter().any(|&(other, _)| other == block) {
            return Err(shape(index, "two leave refinements for one block"));
        }
    }

    // Edges, predecessors, shape class and label states.
    let mut succs = Vec::with_capacity(blocks.len());
    for index in 0..blocks.len() {
        succs.push(check_edges(plan, index)?);
    }
    let mut preds = alloc::vec![(0u32, 0u32); blocks.len()]; // (all, layout fall-through)
    let mut back_to_head = false;
    for (from, list) in succs.iter().enumerate() {
        for &(to, falls) in list {
            preds[to].0 += 1;
            preds[to].1 += falls as u32;
            back_to_head |= to == 0;
            if plan.shape == RegionShape::LoopTrace && to != 0 && !falls {
                return Err(shape(
                    from,
                    "LoopTrace edge is neither fall-through nor to head",
                ));
            }
        }
    }
    if !back_to_head && plan.shape != RegionShape::Func {
        return Err(shape(0, "no edge returns to the head"));
    }
    for (index, block) in blocks.iter().enumerate() {
        if index != 0 && preds[index].0 == 0 {
            return Err(shape(index, "unreachable block"));
        }
        if block.entry_flags == LabelFlags::Inherit && (index == 0 || preds[index] != (1, 1)) {
            return Err(shape(
                index,
                "Inherit needs a single fall-through predecessor",
            ));
        }
    }

    // Register assignment.
    let mut owner = [None::<u8>; 16];
    for guest in 0..GUEST_REGS as u8 {
        let host = match plan.regs[guest as usize] {
            RegLoc::Host(host) => {
                if !is_region_host(host) {
                    return Err(PlanError::Alloc {
                        guest,
                        what: "host is not in REGION_HOSTS",
                    });
                }
                host
            }
            RegLoc::Static => match homes.home(guest) {
                Some(host) => host,
                None => continue,
            },
            RegLoc::Memory => continue,
        };
        let slot = &mut owner[host.num() as usize];
        if slot.is_some() {
            return Err(PlanError::Alloc {
                guest,
                what: "host register assigned twice (a taken static home must be released)",
            });
        }
        *slot = Some(guest);
    }

    // Vector homes.
    let (mut vregs, mut xmms) = (0u32, 0u16);
    for &(vreg, xmm) in &plan.vhomes {
        if vreg >= 32 || !(8..=15).contains(&xmm) {
            return Err(PlanError::VHome);
        }
        if vregs & (1 << vreg) != 0 || xmms & (1 << xmm) != 0 {
            return Err(PlanError::VHome);
        }
        vregs |= 1 << vreg;
        xmms |= 1 << xmm;
    }

    // Dataflow over guest_effects (see [`sync_facts`]).
    let homed = plan.region_homed(homes);
    let SyncFacts {
        dirty_in: dirty,
        want_in: live,
        writes,
    } = sync_facts(plan, &succs);
    // What the preheader must load (a back edge re-enters after it).
    let missing = live[0] & homed & !plan.live_in;
    if missing != 0 {
        return Err(PlanError::LiveIn { missing });
    }
    for (index, block) in blocks.iter().enumerate() {
        let need = (dirty[index] | writes[index]) & homed;
        let check = |mask: u32| match need & !mask {
            0 => Ok(()),
            missing => Err(PlanError::Dirty {
                block: index as u16,
                missing,
            }),
        };
        let exit = |edge: Edge| match edge {
            Edge::Exit { dirty, .. } => check(dirty),
            Edge::Block(_) => Ok(()),
        };
        match block.end {
            BlockEnd::Fall(e) | BlockEnd::Jump(e) => exit(e)?,
            BlockEnd::Cond { taken, fallthrough } => {
                exit(taken)?;
                exit(fallthrough)?;
            }
            BlockEnd::Leave { dirty } => {
                check(dirty)?;
                // The exit after a call starts from a freshly synchronised map.
                if let Some(LeaveKind::Guard { next }) = plan.leave_kind(index) {
                    exit(next)?;
                }
            }
        }
    }
    Ok(())
}

/// Where a region's homes have to be synchronised with `CpuState`, per block, for **every**
/// guest register (mask the results with [`RegionPlan::region_homed`]).
///
/// The emitter keeps one invariant: *a home that may be dirty is valid*. A home becomes valid
/// when the preheader or the landing pad of a real call ([`LeaveKind::Call`]) loads it, or
/// when the region writes the register; it is dirty from a write until the next real call
/// (which stores the dirty homes, runs the callee on `CpuState` and reloads). Exits, fault
/// stubs and helper calls store exactly the homes that may be dirty where they are.
#[derive(Clone, Debug, Default)]
pub struct SyncFacts {
    /// Registers that may have been written since the region entry or the last real call, at
    /// block entry (forward, union at joins). An exit of block `b` stores
    /// `dirty_in[b] | writes[b]`.
    pub dirty_in: Vec<u32>,
    /// Registers whose home must be valid at block entry: read before written, or possibly
    /// dirty (see the invariant). `want_in[0]` is what the preheader loads
    /// ([`RegionPlan::live_in`] must contain it) and the landing pad of a real call loads
    /// `want_in` of the block the call continues in.
    pub want_in: Vec<u32>,
    /// Registers each block may write.
    pub writes: Vec<u32>,
}

/// Compute [`SyncFacts`] for a plan whose edges are well-formed. `succs` are the in-region
/// successors of each block (what [`verify_plan`] derives; pass the same lists).
pub fn sync_facts(plan: &RegionPlan, succs: &[Vec<(usize, bool)>]) -> SyncFacts {
    let blocks = &plan.blocks;
    let n = blocks.len();
    let (mut uses, mut kills, mut writes) = (
        alloc::vec![0u32; n],
        alloc::vec![0u32; n],
        alloc::vec![0u32; n],
    );
    // `kill` only trusts the write mask of an instruction whose effects are precise (the
    // catch-all answers "reads and writes everything").
    for (index, block) in blocks.iter().enumerate() {
        for inst in &block.insts {
            let (r, w) = guest_effects(&inst.op);
            // "Writes everything" is the catch-all too: nothing it names is a full write.
            let r = if w == u32::MAX { u32::MAX } else { r };
            uses[index] |= r & !kills[index];
            if r != u32::MAX {
                kills[index] |= w;
            }
            writes[index] |= w;
        }
    }
    let barrier: Vec<bool> = (0..n)
        .map(|index| matches!(plan.leave_kind(index), Some(LeaveKind::Call { .. })))
        .collect();
    let mut dirty = alloc::vec![0u32; n];
    loop {
        let mut changed = false;
        for index in 0..n {
            let out = if barrier[index] {
                0
            } else {
                dirty[index] | writes[index]
            };
            for &(to, _) in &succs[index] {
                changed |= dirty[to] | out != dirty[to];
                dirty[to] |= out;
            }
        }
        if !changed {
            break;
        }
    }
    let mut want = alloc::vec![0u32; n];
    loop {
        let mut changed = false;
        for index in (0..n).rev() {
            let out = if barrier[index] {
                0
            } else {
                succs[index].iter().fold(0, |m, &(to, _)| m | want[to])
            };
            let new = dirty[index] | uses[index] | (out & !kills[index]);
            changed |= new != want[index];
            want[index] = new;
        }
        if !changed {
            break;
        }
    }
    SyncFacts {
        dirty_in: dirty,
        want_in: want,
        writes,
    }
}

/// The in-region successors of every block of a well-formed plan, as [`sync_facts`] takes
/// them. `None` when an edge is malformed (what [`verify_plan`] reports as a shape error).
pub fn plan_succs(plan: &RegionPlan) -> Option<Vec<Vec<(usize, bool)>>> {
    (0..plan.blocks.len())
        .map(|index| check_edges(plan, index).ok())
        .collect()
}

impl T1 {
    /// The static register map of this translator in region numbering: the allocator's
    /// starting point and the `homes` argument of [`verify_plan`].
    pub fn static_homes(&self) -> StaticHomes {
        StaticHomes::from_map(&self.config().register_map)
    }

    /// Compile `plan` and publish it under `plan.entry_pc`, replacing the T1 block there.
    ///
    /// The plan is verified first ([`RegionError::Plan`]). On success the region is a T1 block
    /// in every respect: predecessors chain into it, its exits are chain sites, its fault sites
    /// resolve through [`T1::fault_resume`], and [`T1::invalidate_range`] drops it when any of
    /// its guest ranges is written. On any error nothing was emitted or unlinked, and the
    /// caller keeps running the T1 blocks (remember the head as refused).
    ///
    /// `mem` is used to re-fetch the plan's instruction words and to decode exit successors
    /// for flag liveness, exactly as [`T1::compile`] does.
    pub fn compile_region<M: Memory>(
        &mut self,
        cache: &mut Cache,
        mem: &M,
        plan: &RegionPlan,
        persona: Persona,
    ) -> Result<CompiledRegion, RegionError> {
        verify_plan(plan, &self.static_homes())?;
        match self.compile_region_trace(cache, mem, plan, persona, None) {
            Ok(region) => Ok(region),
            Err(T1Error::Unsupported { pc, what, .. }) => {
                Err(RegionError::Unsupported { pc, what })
            }
            Err(error) => Err(RegionError::T1(error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use rox_a64::decode;

    fn insts(pc: u64, words: &[u32]) -> Vec<Inst> {
        words
            .iter()
            .enumerate()
            .map(|(i, &w)| decode(w, pc + 4 * i as u64, &Persona::MAX))
            .collect()
    }

    /// `add x5, x5, x6; subs x7, x7, #1; b.ne head` at 0x1000, exit to 0x100c.
    fn counted_loop() -> RegionPlan {
        let block = RegionBlock {
            pc: 0x1000,
            insts: insts(0x1000, &[0x8b0600a5, 0xf10004e7, 0x54ffffc1]),
            weight: 100,
            end: BlockEnd::Cond {
                taken: Edge::Block(0),
                fallthrough: Edge::Exit {
                    target: 0x100c,
                    dirty: 1 << 5 | 1 << 7,
                },
            },
            entry_flags: LabelFlags::Dead,
        };
        let mut plan = RegionPlan::new(0x1000, RegionShape::LoopTrace, vec![block]);
        // x5 takes r10; x7 takes x4's static home, so x4 is released to memory.
        plan.regs[5] = RegLoc::Host(HostReg::R10);
        plan.regs[7] = RegLoc::Host(HostReg::R15);
        plan.regs[4] = RegLoc::Memory;
        plan.live_in = 1 << 5 | 1 << 7;
        plan
    }

    fn homes() -> StaticHomes {
        StaticHomes::from_map(&RegisterMap::t1_default())
    }

    #[test]
    fn static_homes_view() {
        let homes = homes();
        assert_eq!(homes.home(0), Some(HostReg::RBX));
        assert_eq!(homes.home(GUEST_SP), Some(HostReg::RBP));
        assert_eq!(homes.home(5), None);
        assert_eq!(homes.occupant(HostReg::R15), Some(4));
        assert_eq!(homes.occupant(HostReg::R10), None);
        assert_eq!(homes.occupant(HostReg::RSI), Some(30));
        assert_eq!(homes.mask(), 0xc018_001f);
    }

    #[test]
    fn valid_plan_and_queries() {
        let plan = counted_loop();
        assert_eq!(verify_plan(&plan, &homes()), Ok(()));
        assert_eq!(plan.region_homed(&homes()), 1 << 5 | 1 << 7);
        assert_eq!(plan.released(&homes()), 1 << 4);
        assert_eq!(plan.guest_ranges(), vec![(0x1000, 0x100c)]);
        assert_eq!(
            plan.side_exits(),
            vec![(0, ExitDir::NotTaken, 0x100c, 1 << 5 | 1 << 7)]
        );
    }

    #[test]
    fn rejects_bad_allocation() {
        let mut plan = counted_loop();
        plan.regs[4] = RegLoc::Static; // x4 keeps r15 while x7 also has it
        assert!(matches!(
            verify_plan(&plan, &homes()),
            Err(PlanError::Alloc { .. })
        ));
        let mut plan = counted_loop();
        plan.regs[5] = RegLoc::Host(HostReg::RAX);
        assert!(matches!(
            verify_plan(&plan, &homes()),
            Err(PlanError::Alloc { guest: 5, .. })
        ));
    }

    #[test]
    fn rejects_missing_live_in_and_dirty() {
        let mut plan = counted_loop();
        plan.live_in = 1 << 5;
        assert_eq!(
            verify_plan(&plan, &homes()),
            Err(PlanError::LiveIn { missing: 1 << 7 })
        );
        let mut plan = counted_loop();
        plan.blocks[0].end = BlockEnd::Cond {
            taken: Edge::Block(0),
            fallthrough: Edge::Exit {
                target: 0x100c,
                dirty: 1 << 7,
            },
        };
        assert_eq!(
            verify_plan(&plan, &homes()),
            Err(PlanError::Dirty {
                block: 0,
                missing: 1 << 5
            })
        );
    }

    #[test]
    fn rejects_bad_edges_and_labels() {
        let mut plan = counted_loop();
        plan.blocks[0].end = BlockEnd::Cond {
            taken: Edge::Block(0),
            fallthrough: Edge::Exit {
                target: 0x2000,
                dirty: u32::MAX,
            },
        };
        assert!(matches!(
            verify_plan(&plan, &homes()),
            Err(PlanError::Shape { .. })
        ));
        let mut plan = counted_loop();
        plan.blocks[0].entry_flags = LabelFlags::Inherit;
        assert!(matches!(
            verify_plan(&plan, &homes()),
            Err(PlanError::Shape { .. })
        ));
        let mut plan = counted_loop();
        plan.blocks[0].end = BlockEnd::Fall(Edge::Block(0));
        assert!(matches!(
            verify_plan(&plan, &homes()),
            Err(PlanError::Shape { .. })
        ));
    }

    #[test]
    fn function_shape_needs_no_back_edge() {
        // add x5, x5, x6 ; ret
        let block = RegionBlock {
            pc: 0x1000,
            insts: insts(0x1000, &[0x8b0600a5, 0xd65f03c0]),
            weight: 100,
            end: BlockEnd::Leave { dirty: 1 << 5 },
            entry_flags: LabelFlags::Parked,
        };
        let mut plan = RegionPlan::new(0x1000, RegionShape::Func, vec![block]);
        plan.regs[5] = RegLoc::Host(HostReg::R10);
        plan.live_in = 1 << 5;
        assert_eq!(verify_plan(&plan, &homes()), Ok(()));
        let facts = sync_facts(&plan, &plan_succs(&plan).unwrap());
        // x5 and x6 are read, and so is the link the return goes to.
        assert_eq!(facts.want_in, vec![1 << 5 | 1 << 6 | 1 << 30]);
        assert_eq!(facts.dirty_in, vec![0]);
        plan.shape = RegionShape::LoopCfg;
        assert!(matches!(
            verify_plan(&plan, &homes()),
            Err(PlanError::Shape { .. })
        ));
    }

    #[test]
    fn non_contiguous_trace() {
        // head: cbz x9, +0x100 (taken, hot) ; tail at 0x1100: add x9, x9, #1 ; b head
        let head = RegionBlock {
            pc: 0x1000,
            insts: insts(0x1000, &[0xb4000809]),
            weight: 10,
            end: BlockEnd::Cond {
                taken: Edge::Block(1),
                fallthrough: Edge::Exit {
                    target: 0x1004,
                    dirty: u32::MAX,
                },
            },
            entry_flags: LabelFlags::Parked,
        };
        let tail = RegionBlock {
            pc: 0x1100,
            insts: insts(0x1100, &[0x91000529, 0x17ffffbf]),
            weight: 10,
            end: BlockEnd::Jump(Edge::Block(0)),
            entry_flags: LabelFlags::Parked,
        };
        let mut plan = RegionPlan::new(0x1000, RegionShape::LoopCfg, vec![head, tail]);
        plan.regs[9] = RegLoc::Host(HostReg::R10);
        plan.live_in = 1 << 9;
        assert_eq!(verify_plan(&plan, &homes()), Ok(()));
        assert_eq!(
            plan.guest_ranges(),
            vec![(0x1000, 0x1004), (0x1100, 0x1108)]
        );
        // A taken edge to the next block in layout is still a trace: the emitter inverts it.
        plan.shape = RegionShape::LoopTrace;
        assert_eq!(verify_plan(&plan, &homes()), Ok(()));
        plan.blocks[1].entry_flags = LabelFlags::Inherit;
        assert_eq!(verify_plan(&plan, &homes()), Ok(()));
    }
}
