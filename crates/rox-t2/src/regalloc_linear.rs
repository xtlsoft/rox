//! Linear-scan register allocation for the integer T2 backend.
//!
//! The backend ([`crate::backend`]) asks this module where each SSA value lives; the answer is
//! either a host register or a frame slot ([`ValueHome`]). There are two strategies:
//!
//! * [`AllocKind::StackSlots`] is the reference path: every value gets its own 8-byte slot and
//!   nothing is allocated. It is also the emergency fallback, so it must stay correct forever.
//! * [`AllocKind::LinearScan`] assigns the six callee-saved registers in [`ALLOCATABLE`] (RBP
//!   included: the backend's frame is RSP-relative) and spills the rest. Using only
//!   callee-saved registers keeps the backend's scratch set (RAX, RCX, RDX, R8-R11) completely
//!   free, so a complex lowering sequence can always pick a scratch register without consulting
//!   the allocation. That is what keeps the emitter simple, and it is why the ABI only gains six
//!   push/pop pairs. A backend compiled for an identity guest base adds RSI to the pool.
//!
//! # Liveness
//!
//! [`Liveness`] is the standard backward dataflow over the region's CFG. "Uses" are the operands
//! of every instruction, every terminator operand (branch arguments are used on the edge, in the
//! predecessor), and every value named by the state map of an exiting terminator (the exit
//! sequence reads those values to write CpuState). "Definitions" are block parameters and
//! instruction results; the IR is SSA, so each value has exactly one.
//!
//! ```text
//! live_out(b) = union over successors s of (live_in(s) - defs(s))
//! live_in(b)  = uses(b) union (live_out(b) - defs(b))
//! ```
//!
//! # Intervals
//!
//! Blocks are numbered in the order the emitter writes them (block index order), and every block
//! contributes three kinds of position: one for the entry (where parameters are defined), one per
//! instruction, and one for the terminator. A value's interval starts at its definition and ends
//! at its last use. Two refinements make that sound for a region whose block order is not
//! topological:
//!
//! * the start is pulled back to the entry position of every block the value is live *in*;
//! * the end is pushed out to the terminator position of every block the value is live *out* of.
//!
//! Over-approximating is always safe: a longer interval only costs registers. The property the
//! backend relies on is the converse: two values that are ever live at the same program point
//! must have overlapping intervals.
//!
//! # Allocation policy
//!
//! Poletto-Sarkar linear scan: intervals sorted by start, an `active` list, a free-register
//! stack, and a spill decision when the pool is empty. The victim is the interval that costs
//! least to spill, measured as
//!
//! ```text
//! rank(i) = (end(i) + 1) * 64 / weight(i)
//! ```
//!
//! where `weight` is the number of uses weighted by the loop depth of the using block (saturating
//! at 64). With uniform weights that is exactly "spill the interval ending farthest"; with real
//! weights, a value used in a hot loop is harder to spill than a cold value with a similar end,
//! which is the cheap "prefer hot loops" rule this allocator promises.
//!
//! Two smaller policies matter for code size:
//!
//! * an interval that ends exactly where the next one starts is expired first, so
//!   `v2 = add v1, v0` can compute in `v1`'s register in place (the emitter reads all operands
//!   before it writes a result);
//! * a value defined by an instruction is *hinted* at the register of its first operand when that
//!   operand dies at the definition, and a block parameter is hinted at the register of an
//!   incoming argument that dies on the edge. A satisfied hint turns the definition or the edge
//!   copy into no code at all.
//!
//! Values with an empty live range (dead definitions and dead block parameters) are never
//! allocated. That is not just an optimisation: every parameter of a block is written by the same
//! edge copy, so two parameters must never share a register even when one of them is dead.
//!
//! # Spilling
//!
//! A spilled value keeps its frame slot: the emitter reloads it at every use and stores it at
//! every definition, exactly like the stack-slot path. That is a deliberately simple form of
//! spilling (no live-range splitting), and it lets both strategies share one emitter.
//!
//! # Fallbacks
//!
//! The allocator is total: any value it cannot place in a register keeps its slot, so no IR
//! construct makes the backend fail because of allocation. The one defensive exception is the
//! final overlap check: if two intervals ever end up in the same register (which would be an
//! allocator bug), the later one is demoted to a slot instead of miscompiling, and debug builds
//! assert. [`AllocKind::StackSlots`] demotes everything, which is the kill switch.

use alloc::vec;
use alloc::vec::Vec;

use rox_asm::Reg;
use rox_ir::{BlockId, Function, StateLocation, Terminator, ValueId};

/// The host registers linear scan may assign, in preference order.
///
/// All five are callee-saved, so the backend preserves them with five push/pop pairs and never
/// has to reload them. RAX, RCX, RDX and R8-R11 stay reserved as lowering scratch; RDI, RSI and
/// RBP are the ABI's state, memory-base and frame registers.
pub const ALLOCATABLE: [Reg; 6] = [Reg::RBX, Reg::R12, Reg::R13, Reg::R14, Reg::R15, Reg::RBP];

/// Which allocation strategy the backend uses for a function.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum AllocKind {
    /// One stack slot per SSA value; no registers are allocated. The reference path and the
    /// kill switch.
    #[default]
    StackSlots,
    /// Linear-scan allocation into [`ALLOCATABLE`] with spilling.
    LinearScan,
}

impl AllocKind {
    /// A short name for reports and tests.
    pub const fn name(self) -> &'static str {
        match self {
            AllocKind::StackSlots => "stack-slots",
            AllocKind::LinearScan => "linear-scan",
        }
    }
}

/// Where one SSA value lives.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ValueHome {
    /// The value lives in this 64-bit host register.
    Register(Reg),
    /// The value lives in its 8-byte frame slot.
    StackSlot,
}

impl ValueHome {
    /// The register, when the value is register-allocated.
    pub const fn register(self) -> Option<Reg> {
        match self {
            ValueHome::Register(reg) => Some(reg),
            ValueHome::StackSlot => None,
        }
    }
}

/// What one allocation produced.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct AllocStats {
    /// The strategy that ran.
    pub kind: AllocKind,
    /// Number of SSA values in the function.
    pub values: usize,
    /// Values assigned to a host register.
    pub in_registers: usize,
    /// Values kept in their frame slot (spilled, or never allocated).
    pub in_slots: usize,
    /// Bit `n` is set when register `n` holds at least one value.
    pub register_mask: u16,
    /// Live intervals the allocator considered.
    pub intervals: usize,
    /// Intervals the defensive overlap check demoted to their slot. Always 0 unless the allocator
    /// has a bug; tests assert it.
    pub demoted: usize,
}

/// The result of allocating one function: a home for every value plus the frame slots it needs.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Allocation {
    kind: AllocKind,
    pool: Vec<Reg>,
    homes: Vec<ValueHome>,
    slots: Vec<u32>,
    slot_count: usize,
    register_mask: u16,
    stats: AllocStats,
}

impl Allocation {
    /// Allocates every value of `function` with the given strategy.
    pub fn build(function: &Function, kind: AllocKind) -> Self {
        Self::build_with_pool(function, kind, &ALLOCATABLE)
    }

    /// Like [Allocation::build], with an explicit register pool (in preference order).
    ///
    /// The backend widens the pool beyond [ALLOCATABLE] only with registers that every lowering
    /// and every call sequence leaves alone or preserves (see `BackendConfig::identity_base`).
    pub(crate) fn build_with_pool(function: &Function, kind: AllocKind, pool: &[Reg]) -> Self {
        Self::build_with_hints(function, kind, pool, &crate::fuse::analyse(function))
    }

    /// [Allocation::build_with_pool] with the backend's fusion hints (which must be the ones the
    /// emitter uses).
    pub(crate) fn build_with_hints(
        function: &Function,
        kind: AllocKind,
        pool: &[Reg],
        hints: &crate::fuse::Hints,
    ) -> Self {
        let values = function.value_count();
        let mut homes = vec![ValueHome::StackSlot; values];
        let mut slots = vec![0u32; values];
        let mut slot_count = 0usize;
        let mut register_mask = 0u16;
        let mut intervals = 0usize;
        let mut demoted = 0usize;
        match kind {
            AllocKind::StackSlots => {
                for (index, slot) in slots.iter_mut().enumerate() {
                    *slot = index as u32;
                }
                slot_count = values;
            }
            AllocKind::LinearScan => {
                let plan = plan(function, pool, hints);
                intervals = plan.intervals;
                demoted = plan.demoted;
                for (index, home) in homes.iter_mut().enumerate() {
                    if let Some(reg) = plan.registers[index] {
                        *home = ValueHome::Register(reg);
                        register_mask |= 1u16 << reg.num();
                    }
                }
                for (index, slot) in slots.iter_mut().enumerate() {
                    if homes[index] == ValueHome::StackSlot {
                        *slot = slot_count as u32;
                        slot_count += 1;
                    }
                }
            }
        }
        let in_registers = homes
            .iter()
            .filter(|home| matches!(home, ValueHome::Register(_)))
            .count();
        let stats = AllocStats {
            kind,
            values,
            in_registers,
            in_slots: values - in_registers,
            register_mask,
            intervals,
            demoted,
        };
        Allocation {
            kind,
            pool: pool.to_vec(),
            homes,
            slots,
            slot_count,
            register_mask,
            stats,
        }
    }

    /// The strategy that produced this allocation.
    pub const fn kind(&self) -> AllocKind {
        self.kind
    }

    /// Where a value lives.
    pub fn home(&self, value: ValueId) -> ValueHome {
        self.homes
            .get(value.index())
            .copied()
            .unwrap_or(ValueHome::StackSlot)
    }

    /// The value's frame slot index. Valid for every value, whether or not it is allocated.
    pub fn slot(&self, value: ValueId) -> u32 {
        self.slots.get(value.index()).copied().unwrap_or(0)
    }

    /// Number of 8-byte frame slots the values need.
    pub const fn slot_count(&self) -> usize {
        self.slot_count
    }

    /// The home of every value, indexed by value.
    pub fn homes(&self) -> &[ValueHome] {
        &self.homes
    }

    /// The allocation statistics.
    pub const fn stats(&self) -> AllocStats {
        self.stats
    }

    /// The callee-saved registers that hold at least one value, in [`ALLOCATABLE`] order.
    pub fn saved_registers(&self) -> impl Iterator<Item = Reg> + '_ {
        self.pool
            .iter()
            .copied()
            .filter(move |reg| self.register_mask & (1u16 << reg.num()) != 0)
    }
}

// ---------------------------------------------------------------------------
// Liveness
// ---------------------------------------------------------------------------

/// Per-block live-in and live-out sets over SSA values.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Liveness {
    live_in: Vec<BitSet>,
    live_out: Vec<BitSet>,
    value_count: usize,
    block_count: usize,
}

impl Liveness {
    /// Runs the backward liveness dataflow to a fixed point.
    pub fn compute(function: &Function) -> Self {
        Self::compute_with(function, &crate::fuse::analyse(function))
    }

    /// [Liveness::compute] with the backend's fusion hints: a fused branch also reads its flag
    /// operands at the terminator.
    pub(crate) fn compute_with(function: &Function, hints: &crate::fuse::Hints) -> Self {
        let value_count = function.value_count();
        let blocks = function.blocks();
        let block_count = blocks.len();
        let mut uses = vec![BitSet::new(value_count); block_count];
        let mut defs = vec![BitSet::new(value_count); block_count];
        let mut successors: Vec<Vec<BlockId>> = vec![Vec::new(); block_count];
        for (index, block) in blocks.iter().enumerate() {
            for param in block.params() {
                defs[index].insert(*param);
            }
            for inst_id in block.insts() {
                let Some(inst) = function.inst(*inst_id) else {
                    continue;
                };
                inst.kind().for_each_use(|value| uses[index].insert(value));
                for value in hints.inst_uses(*inst_id) {
                    uses[index].insert(*value);
                }
                // A guarded access that faults materialises its recovery map at the access, so
                // every "Value" entry is a use there.
                for_each_recovery_use(function, inst, |value| uses[index].insert(value));
                if let Some(result) = inst.result() {
                    defs[index].insert(result);
                }
            }
            if let Some(term) = block.terminator() {
                term.for_each_use(|value| uses[index].insert(value));
                for value in hints.terminator_uses(block.id().index()) {
                    uses[index].insert(value);
                }
                // An exiting terminator materialises its state map, so every "Value" entry is a
                // use of the value it names. In-region branches never materialise theirs.
                if matches!(
                    term,
                    Terminator::Unreachable { .. } | Terminator::Ret { .. }
                ) && let Some(map) = function.state_map(term.state_map())
                {
                    for entry in map.entries() {
                        if let StateLocation::Value(value) = entry.location {
                            uses[index].insert(value);
                        }
                    }
                }
                term.for_each_edge(|target, _| successors[index].push(target));
            }
        }
        // In SSA a use of a value that is defined in the same block is not an upward-exposed
        // use, so it must not make the value live on entry.
        for index in 0..block_count {
            let defs_here = defs[index].clone();
            uses[index].remove_all(&defs_here);
        }
        let mut live_in = vec![BitSet::new(value_count); block_count];
        let mut live_out = vec![BitSet::new(value_count); block_count];
        let mut changed = true;
        while changed {
            changed = false;
            for index in (0..block_count).rev() {
                let mut out = BitSet::new(value_count);
                for target in &successors[index] {
                    let target = target.index();
                    if target >= block_count {
                        continue;
                    }
                    let mut incoming = live_in[target].clone();
                    incoming.remove_all(&defs[target]);
                    out.union_with(&incoming);
                }
                let mut inside = out.clone();
                inside.remove_all(&defs[index]);
                inside.union_with(&uses[index]);
                if out != live_out[index] {
                    live_out[index] = out;
                    changed = true;
                }
                if inside != live_in[index] {
                    live_in[index] = inside;
                    changed = true;
                }
            }
        }
        Liveness {
            live_in,
            live_out,
            value_count,
            block_count,
        }
    }

    /// The values live on entry to `block`, in index order.
    pub fn live_in(&self, block: BlockId) -> LiveValues<'_> {
        self.values_live(&self.live_in, block)
    }

    /// The values live on exit from `block`, in index order.
    pub fn live_out(&self, block: BlockId) -> LiveValues<'_> {
        self.values_live(&self.live_out, block)
    }

    fn values_live<'a>(&self, sets: &'a [BitSet], block: BlockId) -> LiveValues<'a> {
        let index = block.index();
        if index >= self.block_count {
            return LiveValues {
                words: &[],
                value_count: 0,
                next: 0,
            };
        }
        LiveValues {
            words: &sets[index].words,
            value_count: self.value_count,
            next: 0,
        }
    }
}

/// An iterator over the values in one live set.
#[derive(Clone, Debug)]
pub struct LiveValues<'a> {
    words: &'a [u64],
    value_count: usize,
    next: usize,
}

impl Iterator for LiveValues<'_> {
    type Item = ValueId;

    fn next(&mut self) -> Option<ValueId> {
        while self.next < self.value_count {
            let index = self.next;
            self.next += 1;
            let word = self.words.get(index / 64).copied().unwrap_or(0);
            if word & (1u64 << (index % 64)) != 0 {
                return Some(ValueId::from_raw(index as u32));
            }
        }
        None
    }
}

/// A dense bit set over value indices.
#[derive(Clone, PartialEq, Eq, Debug)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(values: usize) -> Self {
        BitSet {
            words: vec![0; values.div_ceil(64)],
        }
    }

    fn insert(&mut self, value: ValueId) {
        let index = value.index();
        if let Some(word) = self.words.get_mut(index / 64) {
            *word |= 1u64 << (index % 64);
        }
    }

    /// Adds every member of `other`; returns whether anything changed.
    fn union_with(&mut self, other: &BitSet) -> bool {
        let mut changed = false;
        for (mine, theirs) in self.words.iter_mut().zip(other.words.iter()) {
            let merged = *mine | *theirs;
            if merged != *mine {
                *mine = merged;
                changed = true;
            }
        }
        changed
    }

    /// Removes every member of `other`; returns whether anything changed.
    fn remove_all(&mut self, other: &BitSet) -> bool {
        let mut changed = false;
        for (mine, theirs) in self.words.iter_mut().zip(other.words.iter()) {
            let kept = *mine & !*theirs;
            if kept != *mine {
                *mine = kept;
                changed = true;
            }
        }
        changed
    }
}

// ---------------------------------------------------------------------------
// Intervals and the linear scan
// ---------------------------------------------------------------------------

/// One value's live interval, in positions of the emitter's block order.
#[derive(Clone, Copy, Debug)]
struct Interval {
    value: ValueId,
    start: u32,
    end: u32,
    weight: u32,
    hint: Option<ValueId>,
}

/// Spill rank: a bigger rank means cheaper to spill. With uniform weights this reduces to the
/// interval ending farthest, which is the classical Poletto-Sarkar rule.
fn rank(interval: &Interval) -> u64 {
    let weight = u64::from(interval.weight.clamp(1, 64));
    (u64::from(interval.end) + 1) * 64 / weight
}

/// The loop depth of every block, by the back-edge heuristic.
///
/// In the emitter's block order, an edge to a block that is not later in the order closes a loop;
/// every block in `[target, source]` is inside it. This is approximate (it can over- or
/// under-count a nest when the block order is unusual), which is fine: the depth only weights the
/// spill decision.
fn loop_depths(function: &Function) -> Vec<u32> {
    let mut depth = vec![0u32; function.block_count()];
    for block in function.blocks() {
        let source = block.id().index();
        let Some(term) = block.terminator() else {
            continue;
        };
        term.for_each_edge(|target, _| {
            let target = target.index();
            if target <= source && target < depth.len() && source < depth.len() {
                for level in &mut depth[target..=source] {
                    *level = level.saturating_add(1).min(8);
                }
            }
        });
    }
    depth
}

/// The outcome of one linear scan.
struct Plan {
    /// The assigned register for every value; `None` means the value keeps its slot.
    registers: Vec<Option<Reg>>,
    /// How many live intervals were considered.
    intervals: usize,
    /// How many intervals the defensive overlap check demoted.
    demoted: usize,
}

/// Runs linear scan and returns the plan for every value.
/// The value of every scalar integer constant of at most 64 bits, indexed by value.
///
/// These values are never given a register: the emitter rematerialises them (as an immediate
/// operand or a `mov reg, imm`) at each use, so a register spent on one would be wasted. They
/// keep a frame slot, which the definition still writes, so any use that reads the home directly
/// stays correct.
pub(crate) fn scalar_int_constants(function: &Function) -> Vec<Option<u64>> {
    let mut constants = vec![None; function.value_count()];
    for block in function.blocks() {
        for inst_id in block.insts() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let (rox_ir::InstKind::Constant(rox_ir::Constant::Int(value)), Some(result)) =
                (inst.kind(), inst.result())
            else {
                continue;
            };
            let Some(bits) = function.value_type(result).and_then(|ty| ty.int_bits()) else {
                continue;
            };
            if bits == 0 || bits > 64 {
                continue;
            }
            let masked = if bits == 64 {
                value as u64
            } else {
                (value as u64) & ((1u64 << bits) - 1)
            };
            if let Some(slot) = constants.get_mut(result.index()) {
                *slot = Some(masked);
            }
        }
    }
    constants
}

/// Call `f` for every "Value" entry of the recovery map of a memory instruction.
///
/// The cold data-abort stub of a guarded access reads those values from their homes when the
/// access faults, so they must stay live up to the access even when nothing else reads them
/// afterwards (an unmodified guest register the region only read earlier, for example).
fn for_each_recovery_use(function: &Function, inst: &rox_ir::Inst, mut f: impl FnMut(ValueId)) {
    if let Some(mem) = inst.kind().memory_attrs()
        && let Some(map) = function.recovery_map(mem.recovery)
    {
        for entry in map.entries() {
            if let StateLocation::Value(value) = entry.location {
                f(value);
            }
        }
    }
}

fn plan(function: &Function, pool: &[Reg], hints: &crate::fuse::Hints) -> Plan {
    let value_count = function.value_count();
    let blocks = function.blocks();
    let block_count = blocks.len();
    let liveness = Liveness::compute_with(function, hints);
    let depth = loop_depths(function);
    let mut start = vec![u32::MAX; value_count];
    let mut end = vec![0u32; value_count];
    let mut weight = vec![0u32; value_count];
    let mut hint: Vec<Option<ValueId>> = vec![None; value_count];
    let mut block_start = vec![0u32; block_count];
    let mut term_pos = vec![0u32; block_count];
    let mut cursor = 0u32;

    for (index, block) in blocks.iter().enumerate() {
        let entry = cursor;
        cursor = cursor.saturating_add(1);
        block_start[index] = entry;
        let hot = 1u32 << depth[index].min(3);
        for param in block.params() {
            start[param.index()] = entry;
            weight[param.index()] = weight[param.index()].saturating_add(hot);
        }
        for inst_id in block.insts() {
            let position = cursor;
            cursor = cursor.saturating_add(1);
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let mut first_use = None;
            inst.kind().for_each_use(|value| {
                if first_use.is_none() {
                    first_use = Some(value);
                }
                let slot = value.index();
                end[slot] = end[slot].max(position);
                weight[slot] = weight[slot].saturating_add(hot);
            });
            for value in hints.inst_uses(*inst_id) {
                let slot = value.index();
                end[slot] = end[slot].max(position);
                weight[slot] = weight[slot].saturating_add(hot);
            }
            for_each_recovery_use(function, inst, |value| {
                let slot = value.index();
                end[slot] = end[slot].max(position);
            });
            if let Some(result) = inst.result() {
                start[result.index()] = position;
                weight[result.index()] = weight[result.index()].saturating_add(hot);
                hint[result.index()] = first_use;
            }
        }
        let term = cursor;
        cursor = cursor.saturating_add(1);
        term_pos[index] = term;
        let Some(terminator) = block.terminator() else {
            continue;
        };
        terminator.for_each_use(|value| {
            let slot = value.index();
            end[slot] = end[slot].max(term);
            weight[slot] = weight[slot].saturating_add(hot);
        });
        {
            for value in hints.terminator_uses(block.id().index()) {
                let slot = value.index();
                end[slot] = end[slot].max(term);
                weight[slot] = weight[slot].saturating_add(hot);
            }
        }
        if matches!(
            terminator,
            Terminator::Unreachable { .. } | Terminator::Ret { .. }
        ) && let Some(map) = function.state_map(terminator.state_map())
        {
            for entry in map.entries() {
                if let StateLocation::Value(value) = entry.location {
                    let slot = value.index();
                    end[slot] = end[slot].max(term);
                    weight[slot] = weight[slot].saturating_add(hot);
                }
            }
        }
        // A parameter can take the register of an argument that dies on the edge; the emitter
        // then resolves that copy to nothing.
        terminator.for_each_edge(|target, args| {
            let Some(params) = function.block_params(target) else {
                return;
            };
            for (position, arg) in args.iter().enumerate() {
                if let Some(param) = params.get(position)
                    && hint[param.index()].is_none()
                {
                    hint[param.index()] = Some(*arg);
                }
            }
        });
    }

    // Pull starts back to every block the value is live in, and push ends out to every block it
    // is live out of. This is what makes the block order irrelevant.
    for (index, block) in blocks.iter().enumerate() {
        for value in liveness.live_in(block.id()) {
            let slot = value.index();
            if start[slot] != u32::MAX {
                start[slot] = start[slot].min(block_start[index]);
            }
        }
        for value in liveness.live_out(block.id()) {
            let slot = value.index();
            if start[slot] != u32::MAX {
                end[slot] = end[slot].max(term_pos[index]);
            }
        }
    }

    let constants = scalar_int_constants(function);
    let mut intervals: Vec<Interval> = Vec::new();
    for value in 0..value_count {
        if start[value] == u32::MAX
            || constants[value].is_some()
            || hints.no_register(ValueId::from_raw(value as u32))
        {
            continue;
        }
        let begin = start[value];
        let stop = end[value].max(begin);
        // Dead-on-arrival values keep their slot: two parameters of one block are written by the
        // same edge copy and must never share a register, even when one of them is dead.
        if stop == begin {
            continue;
        }
        let candidate = hint[value];
        let hint = candidate.filter(|hinted| {
            let other = hinted.index();
            start[other] != u32::MAX && end[other].max(start[other]) <= begin
        });
        intervals.push(Interval {
            value: ValueId::from_raw(value as u32),
            start: begin,
            end: stop,
            weight: weight[value].max(1),
            hint,
        });
    }
    intervals.sort_by_key(|interval| (interval.start, interval.value.index()));

    let mut assigned: Vec<Option<Reg>> = vec![None; value_count];
    let mut active: Vec<usize> = Vec::new();
    let mut free: Vec<Reg> = pool.iter().rev().copied().collect();
    for (index, interval) in intervals.iter().enumerate() {
        // Expire intervals that are dead before this one starts. A value whose last use is the
        // instruction defining this one may share its register: the emitter reads every operand
        // before it writes a result.
        let mut position = 0;
        while position < active.len() {
            let other = &intervals[active[position]];
            if other.end <= interval.start {
                // The register becomes available again, but the expired value keeps it as its
                // home: its own interval has ended, so a later interval may reuse the register
                // without the two ever being live at the same time.
                if let Some(reg) = assigned[other.value.index()] {
                    free.push(reg);
                }
                active.remove(position);
            } else {
                position += 1;
            }
        }
        if free.is_empty() {
            let mut victim: Option<usize> = None;
            let mut victim_rank = rank(interval);
            for (slot, candidate) in active.iter().enumerate() {
                let candidate_rank = rank(&intervals[*candidate]);
                if candidate_rank > victim_rank {
                    victim_rank = candidate_rank;
                    victim = Some(slot);
                }
            }
            let Some(slot) = victim else {
                // The new interval is the cheapest one to spill.
                continue;
            };
            let spilled = active[slot];
            if let Some(reg) = assigned[intervals[spilled].value.index()].take() {
                assigned[interval.value.index()] = Some(reg);
                active[slot] = index;
            }
        } else {
            let register = take_hinted(interval.hint, &assigned, &mut free)
                .or_else(|| free.pop())
                .expect("the free list is not empty");
            assigned[interval.value.index()] = Some(register);
            active.push(index);
        }
    }

    let demoted = demote_overlaps(&intervals, &mut assigned, pool);
    Plan {
        registers: assigned,
        intervals: intervals.len(),
        demoted,
    }
}

/// Removes and returns the register hinted by `hint`, if it is free.
fn take_hinted(
    hint: Option<ValueId>,
    assigned: &[Option<Reg>],
    free: &mut Vec<Reg>,
) -> Option<Reg> {
    let hint = hint?;
    let register = assigned.get(hint.index()).copied().flatten()?;
    let position = free.iter().position(|candidate| *candidate == register)?;
    Some(free.remove(position))
}

/// Defensive final check: no two live intervals may share a register.
///
/// The allocator cannot produce that today, but a miscompile is far worse than a slightly slower
/// function, so a violation keeps the later interval in its slot and trips a debug assertion.
fn demote_overlaps(intervals: &[Interval], assigned: &mut [Option<Reg>], pool: &[Reg]) -> usize {
    let mut demoted = 0usize;
    for &register in pool {
        let mut ranges: Vec<(u32, u32, ValueId)> = intervals
            .iter()
            .filter(|interval| assigned[interval.value.index()] == Some(register))
            .map(|interval| (interval.start, interval.end, interval.value))
            .collect();
        ranges.sort_unstable();
        let mut last_end = 0u32;
        for (start, end, value) in ranges {
            if start < last_end {
                debug_assert!(
                    false,
                    "linear scan put overlapping intervals in one register"
                );
                assigned[value.index()] = None;
                demoted += 1;
            } else {
                last_end = end;
            }
        }
    }
    demoted
}
