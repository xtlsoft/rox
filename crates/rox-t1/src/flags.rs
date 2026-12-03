//! Cross-block condition-flag liveness.
//!
//! T1 keeps guest NZCV in EFLAGS inside a block and in CpuState::nzcv at block boundaries
//! (see crate::abi and docs/design/02 section 3.4). Materialising NZCV costs a flag pack plus
//! a handful of shifts, and restoring it costs the same again, so the boundary round trip is the
//! most expensive fixed cost of a small block. It is also usually unnecessary: a loop that ends
//! in 'cmp; b.ne' jumps back to a block whose first flag access is the next 'cmp', which
//! *writes* the flags before anyone reads them.
//!
//! This module answers one question for an exit: **how live are the flags at the target PC?**
//! The answer is a [FlagNeed]: a [FlagMask] of the bits the successor reads before it writes
//! them, plus one conditional form.
//!
//! * [FlagNeed::boundary] -- all four bits, unconditionally. A syscall, a halt, an indirect
//!   exit, a query that exceeds its budget, an *incomplete caller set* and a block that
//!   restores the whole tuple into EFLAGS at its entry all answer this.
//! * [FlagNeed::caller_live] -- all four bits, but only when the caller-liveness byte in the
//!   call frame says a return continuation reads them (see below). The exit packs only then.
//! * [FlagNeed::NEVER] -- the successor writes the flags before reading them, or no reader is
//!   reachable at all, so the exit can drop the round trip entirely.
//! * [FlagNeed::bits] -- an exact subset: a boundary that only a `B.cond` reads needs the bits
//!   that condition tests (`Z` for `EQ`/`NE`, `C` for `CS`/`CC`, `N` for `MI`/`PL`, `V` for
//!   `VS`/`VC`, `C`+`Z` for `HI`/`LS`, `N`+`V` for `GE`/`LT`, `Z`+`N`+`V` for `GT`/`LE`).
//!
//! # How the answer is computed
//!
//! Each block gets a small summary when it is first decoded, stored next to its decoded
//! instruction list in crate::decode_cache:
//!
//! * 'read_mask': the bits some instruction reads before the first flag-writing one;
//! * 'restores': one of those reads needs EFLAGS (anything but the terminating `B.cond`), so
//!   the block unpacks the whole tuple at its entry and needs all four bits;
//! * 'writes': some instruction writes flags, so the block defines the flags at its exit;
//! * up to two direct successors (the branch target and the fallthrough);
//! * 'unknown': the block's exit is an indirect branch, a syscall, a halt, or anything else
//!   that does not name its successors;
//! * 'ret_reg', 'call_target', 'call_cont' and 'lr_clobber', which describe the exit's
//!   return/call shape and whether the block can change the architectural link register.
//!
//! Then, with `M` the mask of a need,
//!
//! ```text
//! need(B) = 0                                   if writes(B)
//!         = ALL                                 if restores(B), or partial answers are off
//!         = read_mask(B) | join need(successor) otherwise
//! ```
//!
//! and the 'unknown' and caller-liveness rules below replace the successor join. A mask is
//! sound because it is exactly the set of bits any reader can observe before overwriting the
//! flags: the pack writes those bits (and zeroes the rest), and the successor's parked entry
//! test reads no others.
//!
//! Two conservative rules stay on top:
//!
//! * an untranslatable instruction that can observe the flags (an unallocated encoding, an
//!   `MRS` of `NZCV`) reads all four bits, because T0 will execute it and this analysis cannot
//!   see inside it;
//! * an 'unknown' exit answers [FlagNeed::boundary] unless it is a 'RET x30' whose entire
//!   backward region reaches only known call sites and cannot clobber the link register. Such a
//!   return is a *trusted return*, and it answers [FlagNeed::caller_live].
//!
//! A cycle is *not* a reason to answer Always. The recursion answers Never when it comes back
//! to a block already on the current path, because that block cannot read the flags there (it
//! would have reported 'reads' before recursing) and every other successor of every block on
//! the path is still explored, so a reader reachable from the loop is found by a simple path.
//!
//! # Caller sets and the caller-liveness bit
//!
//! A 'RET x30' transfers to a *caller continuation*: the 'pc + 4' of the BL/BLR that called the
//! function, or a direct-branch predecessor reached from such a call. The analysis therefore
//! records, per guest PC:
//!
//! * every known call edge, 'callee entry -> caller continuation' (BL at compile time);
//! * every direct flow predecessor (branch targets and fallthroughs, including the 'pc + 4'
//!   continuation of a call block), and the single-instruction fallback edges the dispatcher
//!   takes through T0 when a block is refused;
//!
//! and walks *backwards* from the RET block through that flow graph. The caller set is complete
//! only when every backward root is a known call target; a root with no known call edge (a
//! program entry, an indirect-BR target, a 'ret' whose link register was modified) makes the
//! set incomplete and keeps the conservative unconditional pack.
//!
//! A complete set could still grow later: another BL/BLR site to the same callee may be
//! translated after the callee was already compiled. Recompiling the callee (and every
//! predecessor whose exit was emitted against the old answer) would be the static way to stay
//! sound, but it requires invalidating code handles that a dispatcher may already hold. Instead
//! the optimistic form is *self-checking*: a [FlagNeed::CallerLive] exit first tests a one-byte
//! **caller-liveness bit** in crate::call::CallFrame and only packs when it is set. The bit is
//! monotone: the compiler sets it as soon as any call site whose continuation
//! reads flags (Always) is translated. A late live caller therefore forces every previously
//! emitted optimistic exit to take its pack path at run time, with no recompilation and no
//! stale code. A late dead caller changes nothing. A late caller that makes a previously
//! *incomplete* set complete only leaves the older conservative code in place; that is slower,
//! never wrong (crate::T1::stats 'caller_flags_bumps' counts the bit transitions that a static
//! policy would have had to recompile for).
//!
//! # The per-call-site byte
//!
//! The global bit above is one bit for the whole program, so one live call site packs at every
//! optimistic exit; that is why it is a measured loss. [crate::T1Config::call_site_flags] keeps
//! the same runtime decision but per call site. The call frame carries one byte, the *return
//! context*, meaning "the flags the function that is running now hands to its caller's
//! continuation are needed". A paired `BL` saves the caller's byte and installs its own; a
//! `RET x30` that validated its link restores the saved byte for the landing pad and gates its
//! own pack on the installed one. The byte is the [CallKind] of the call's own continuation:
//!
//! * `Live` -- the continuation reads the flags at its entry, so the callee's obligations are
//!   unconditional and the byte is one;
//! * `Inherit` -- the continuation only passes the flags on to *its* caller, so the callee's
//!   obligations stay gated by the caller's byte, which is what the call copies;
//! * `Dead` -- the continuation writes the flags before reading them, so the byte is zero and
//!   every pass-through pack below the call is skipped.
//!
//! Because `Inherit` copies the caller's byte and `Dead` stores zero, deadness *propagates*
//! through a whole call chain: a call from a dead continuation makes its callee dead too. An
//! entry the analysis cannot name stays conservative at run time instead: a `BLR` (no shadow
//! slot), a dispatcher entry, a mismatched link and the depth-limit slow path all force the
//! byte back to one.
//!
//! The analysis asks the same question at a call edge: the callee's [FlagNeed::dynamic]
//! obligations are resolved with the same [CallKind] (`Live` makes them unconditional,
//! `Dead` drops them, `Inherit` leaves them gated by the caller's byte). Both sides read the
//! answer from [FlagAnalysis::continuation_call], which memoises it, so the pack decisions and
//! the byte installed at run time cannot disagree.
//!
//! # Scope and invalidation
//!
//! The summaries are keyed by PC and assume the guest instruction words do not change. They
//! live in the decode cache, so they share its invalidation contract: a guest that rewrites its
//! own code must call crate::T1::reset_chains, which clears them together with the decoded
//! blocks, the call edges and the caller-liveness bit.

use alloc::collections::{BTreeMap, BTreeSet};

use crate::pc_table::PcTable;
use alloc::vec::Vec;

use rox_a64::{Cond, Inst, MemAddr, Op, Persona, SysOp, SysReg, decode};
use rox_mem::Memory;

use crate::abi::LR;
use crate::compiler::{guest_effects, sets_flags, writes_guest};
use crate::decode_cache::DecodeCache;

/// Successor blocks a single live-in query may decode before it gives up and answers Always.
///
/// The bound keeps translation of one block cheap even for a function whose entry region has
/// thousands of blocks; the answer is conservative, never wrong.
const QUERY_BUDGET: usize = 2048;

/// The pre-caller analysis budget, used when the caller-continuation policy is off.
const LEGACY_QUERY_BUDGET: usize = 64;

/// A set of the four architectural condition-flag bits, in NZCV nibble order.
///
/// `N` is the most significant bit because that is the order of the architectural word, which
/// keeps N, Z, C and V at bits 31..28. A mask is what a block boundary needs: a condition that
/// only tests `EQ`/`NE` crosses it needing `Z` alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct FlagMask(u8);

impl FlagMask {
    /// The negative/zero/carry/overflow bits, N = 31, Z = 30, C = 29, V = 28 of the word.
    pub const N: FlagMask = FlagMask(0b1000);
    pub const Z: FlagMask = FlagMask(0b0100);
    pub const C: FlagMask = FlagMask(0b0010);
    pub const V: FlagMask = FlagMask(0b0001);
    /// No bit is needed.
    pub const NONE: FlagMask = FlagMask(0);
    /// All four bits: a boundary that any reader could observe.
    pub const ALL: FlagMask = FlagMask(0b1111);

    /// The mask as a four-bit field, N in bit 3 and V in bit 0.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether the mask is empty.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The union of two masks.
    pub const fn union(self, other: FlagMask) -> FlagMask {
        FlagMask(self.0 | other.0)
    }

    /// Whether every bit of `other` is in this mask.
    pub const fn contains(self, other: FlagMask) -> bool {
        other.0 & !self.0 == 0
    }

    /// The mask that reads `cond`, in the direct-tuple sense: the bits [crate::compiler]'s
    /// `direct_cond` tests for that condition.
    pub const fn of_cond(cond: Cond) -> FlagMask {
        match cond {
            Cond::Eq | Cond::Ne => FlagMask::Z,
            Cond::Cs | Cond::Cc => FlagMask::C,
            Cond::Mi | Cond::Pl => FlagMask::N,
            Cond::Vs | Cond::Vc => FlagMask::V,
            Cond::Hi | Cond::Ls => FlagMask(FlagMask::C.0 | FlagMask::Z.0),
            Cond::Ge | Cond::Lt => FlagMask(FlagMask::N.0 | FlagMask::V.0),
            Cond::Gt | Cond::Le => FlagMask(FlagMask::N.0 | FlagMask::Z.0 | FlagMask::V.0),
            Cond::Al | Cond::Nv => FlagMask::NONE,
        }
    }

    /// A short name for diagnostics and tests (`"Z"`, `"nzv"`, `"-"`).
    pub fn name(self) -> &'static str {
        match self.0 {
            0b0000 => "-",
            0b1000 => "n",
            0b0100 => "z",
            0b0010 => "c",
            0b0001 => "v",
            0b1100 => "nz",
            0b1010 => "nc",
            0b1001 => "nv",
            0b0110 => "cz",
            0b0101 => "zv",
            0b0011 => "cv",
            0b1110 => "nzc",
            0b1101 => "nzv",
            0b1011 => "ncv",
            0b0111 => "czv",
            _ => "nzcv",
        }
    }
}

/// What one exit has to make true in `CpuState::nzcv`, bit by bit.
///
/// This is the generalisation of the old four-state lattice: a `Never` has an empty mask, a
/// `Read` and `Boundary` need all four bits, and a condition that is read across the boundary
/// needs exactly the bits it tests. Two conditional forms sit on top:
///
/// * [FlagNeed::caller_live] marks the global caller-liveness bit: the bits are only needed when
///   that one monotone byte in the call frame says *some* call site's continuation reads them;
/// * [FlagNeed::dynamic] marks the per-call-site return context: the bits are only needed when
///   the call frame's return-context byte says the continuation *this function* returns to reads
///   them. The byte is installed by the call site as `static | caller_ctx`, so it transitively
///   carries every outer continuation's need down a call chain.
///
/// The two never mix in one analysis: the global bit is answered only when the per-site byte is
/// off, and the per-site byte only when it is on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct FlagNeed {
    mask: FlagMask,
    caller_live: bool,
    /// The bits are needed only when the call frame's return-context byte is nonzero.
    dynamic: bool,
    /// Some guest instruction reads these bits before overwriting them.
    ///
    /// This is what separates a boundary *observation* (a syscall, an indirect exit, an
    /// untrusted return) from a real read. Only the latter turns on the caller-liveness bit:
    /// that bit exists to make an optimistic pack run when a continuation needs the flags as
    /// *values*, and a boundary in the continuation is served by the boundary's own exit.
    guest_read: bool,
}

impl FlagNeed {
    /// Nothing reads the flags before writing them.
    pub const NEVER: FlagNeed = FlagNeed {
        mask: FlagMask::NONE,
        caller_live: false,
        dynamic: false,
        guest_read: false,
    };

    /// An unconditional need for exactly `mask` bits.
    pub const fn bits(mask: FlagMask) -> FlagNeed {
        FlagNeed {
            mask,
            caller_live: false,
            dynamic: false,
            guest_read: true,
        }
    }

    /// All four bits, because a guest instruction (or the block's own restore) reads them.
    pub const fn read() -> FlagNeed {
        FlagNeed {
            mask: FlagMask::ALL,
            caller_live: false,
            dynamic: false,
            guest_read: true,
        }
    }

    /// All four bits, unconditionally: a syscall, a halt, an indirect exit, or a return whose
    /// caller set is not known.
    pub const fn boundary() -> FlagNeed {
        FlagNeed {
            mask: FlagMask::ALL,
            caller_live: false,
            dynamic: false,
            guest_read: false,
        }
    }

    /// All four bits, but only when the global caller-liveness bit is set (a trusted return).
    pub const fn caller_live() -> FlagNeed {
        FlagNeed {
            mask: FlagMask::ALL,
            caller_live: true,
            dynamic: false,
            guest_read: false,
        }
    }

    /// All four bits, but only when the call frame's return-context byte is nonzero.
    ///
    /// This is what a trusted `RET x30` answers when the per-call-site scheme is on: whether the
    /// continuation it returns to reads the flags is recorded by the call that pushed the frame,
    /// so the pack is decided at run time by one byte instead of at compile time by the whole
    /// caller graph.
    pub const fn dynamic() -> FlagNeed {
        FlagNeed {
            mask: FlagMask::NONE,
            caller_live: false,
            dynamic: true,
            guest_read: false,
        }
    }

    /// The bits this exit has to write.
    pub const fn mask(self) -> FlagMask {
        self.mask
    }

    /// Whether no bit is needed.
    pub const fn is_never(self) -> bool {
        self.mask.is_empty() && !self.caller_live && !self.dynamic
    }

    /// Whether the pack is conditional on the call frame's caller-liveness byte.
    pub const fn caller_conditional(self) -> bool {
        self.caller_live
    }

    /// Whether the pack is conditional on the call frame's return-context byte.
    pub const fn has_dynamic(self) -> bool {
        self.dynamic
    }

    /// Whether some guest instruction reads these bits before overwriting them.
    pub const fn has_guest_read(self) -> bool {
        self.guest_read
    }

    /// Resolve a dynamic obligation against the byte a call site installs for its callee.
    ///
    /// The byte is decided by the call's own continuation: one that reads the flags through an
    /// unconditional mask makes the callee's obligation unconditional; one that only passes the
    /// flags on to its own caller inherits the caller's context byte, which is exactly the gate
    /// that already applies before the call; and one whose first flag access is a write makes the
    /// obligation vanish, because the flags never leave the callee.
    pub(crate) fn resolve_call(self, kind: CallKind) -> FlagNeed {
        if !self.dynamic {
            return self;
        }
        match kind {
            CallKind::Live => FlagNeed {
                mask: self.mask.union(FlagMask::ALL),
                dynamic: false,
                ..self
            },
            // The byte the call installs is the caller's own context, so the obligation keeps
            // the gate it already has at the call's predecessors.
            CallKind::Inherit => self,
            CallKind::Dead => FlagNeed {
                dynamic: false,
                ..self
            },
        }
    }

    /// The lattice join: an exit that has two successors must satisfy both.
    ///
    /// `Never` is the identity. A conditional need joined with an unconditional one becomes
    /// unconditional: the exit cannot skip the pack when the caller bit is clear and still
    /// satisfy the unconditional reader on its other arm. The same holds for the return-context
    /// byte, and two conditional forms joined stay conditional only when they are the *same*
    /// form.
    pub(crate) fn join(self, other: FlagNeed) -> FlagNeed {
        if self.is_never() {
            return other;
        }
        if other.is_never() {
            return self;
        }
        // \`mask\` is the unconditional part and \`dynamic\` the return-context-gated full
        // pack, so the join is a union and an or: the requirement of the pair really is
        // \`mask\` always plus all four bits when the byte is set. A site that ends up with
        // both emits one pack per arm (see \`Compiler::prepare_exit_flags\`).
        FlagNeed {
            mask: self.mask.union(other.mask),
            caller_live: self.caller_live && other.caller_live,
            dynamic: self.dynamic || other.dynamic,
            guest_read: self.guest_read || other.guest_read,
        }
    }
}

/// What a call site's continuation needs from the flags, and therefore what byte the call
/// installs for its callee.
///
/// The callee's `RET` hands its flags to this call's continuation, so the continuation decides
/// everything:
///
/// * [CallKind::Live] -- the continuation reads the flags at its entry (an unconditional
///   mask). The call installs one, and the callee's flag-pass-through obligations become
///   unconditional.
/// * [CallKind::Inherit] -- the continuation only passes the flags on to *its* caller (a
///   pass-through region ending in a trusted return). The call inherits the caller's context
///   byte, and the callee's obligations stay gated by it.
/// * [CallKind::Dead] -- the continuation writes the flags before reading them, so nothing
///   below the call can observe what the callee returns. The call installs zero and every
///   pack in the callee's region is skipped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CallKind {
    Live,
    Inherit,
    Dead,
}

impl CallKind {
    /// The kind of need a continuation's live-in answer describes.
    pub(crate) fn of(need: FlagNeed) -> CallKind {
        if !need.mask().is_empty() {
            CallKind::Live
        } else if need.has_dynamic() {
            CallKind::Inherit
        } else {
            CallKind::Dead
        }
    }
}

/// What one block does to the condition flags, as far as the boundary convention cares.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct BlockFlags {
    /// The bits the block reads before it writes the flags.
    ///
    /// Empty when the first flag access of the block is a write (or when the block never
    /// touches the flags). A terminating `B.cond` that reads the flags on entry contributes
    /// only the bits its condition tests, which is what makes a partial pack sound.
    pub read_mask: FlagMask,
    /// Some read before the first write needs EFLAGS, not the tuple.
    ///
    /// True for every flag read that is not the block's terminating `B.cond` (a conditional
    /// select, a conditional compare, a bit-test branch...). Such a block is entered by
    /// unpacking the whole tuple into EFLAGS, so it needs all four bits at its entry -- a
    /// partial pack would install garbage in the host carry/sign/overflow flags.
    pub restores: bool,
    /// Flags are written somewhere in the block, so the block defines them at its exit.
    pub writes: bool,
    /// Direct successors: the branch target and the fallthrough.
    pub successors: [Option<u64>; 2],
    /// The exit does not name its successors (indirect branch, syscall, halt, untranslatable).
    pub unknown: bool,
    /// The exit is 'RET <rn>'; the register number is recorded for the caller analysis.
    pub ret_reg: Option<u8>,
    /// The block writes the architectural link register in a way the caller analysis cannot
    /// follow (anything except a call link or a stack restore).
    pub lr_clobber: bool,
    /// The direct callee of a BL, when the block ends in one.
    pub call_target: Option<u64>,
    /// The 'pc + 4' continuation of a BL/BLR; it is the caller continuation for that call and
    /// the flow successor once the callee returns.
    pub call_cont: Option<u64>,
    /// The exit is BR, whose target is not named.
    pub branch_reg: bool,
    /// Side-exit targets of a superblock: conditional branches in the middle of the block
    /// whose fall-through stayed in the block (see [crate::T1Config::superblocks]).
    pub sides: SideTargets,
    /// Bit `i` set: side exit `i` leaves before the block's first flag write, so its target's
    /// need is part of the block's own live-in need.
    pub early_sides: u32,
}

/// Most mid-block conditional branches one superblock may contain.
pub(crate) const MAX_SIDE_EXITS: usize = 20;

/// The side-exit targets of one superblock, as offsets from the block entry.
///
/// [BlockFlags] is copied by value all through the analysis, so the targets are kept small: a
/// conditional branch reaches at most +-1 MiB and a block spans a few hundred bytes, so every
/// target is a 32-bit offset from the entry.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct SideTargets {
    entry: u64,
    len: u8,
    offsets: [i32; MAX_SIDE_EXITS],
}

impl SideTargets {
    /// Record a side exit of the block entered at `entry`; returns its slot, or `None` when the
    /// table is full (the decoder never makes more side exits than it holds).
    fn push(&mut self, entry: u64, target: u64) -> Option<usize> {
        let slot = usize::from(self.len);
        let offset = i32::try_from(target.wrapping_sub(entry) as i64).ok()?;
        if slot == MAX_SIDE_EXITS {
            return None;
        }
        self.entry = entry;
        self.offsets[slot] = offset;
        self.len += 1;
        Some(slot)
    }

    /// The targets, in branch order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        let entry = self.entry;
        self.offsets[..usize::from(self.len)]
            .iter()
            .map(move |&offset| entry.wrapping_add(i64::from(offset) as u64))
    }
}

/// Per-PC flag summaries, the caller graph and memoised live-in answers for the cross-block
/// query.
///
/// A summary is derived from the decoded instruction list, either when the block is compiled
/// (the compiler already holds the list) or by the decode cache on the first flag query that
/// needs an uncompiled block. The cache stores the same summary next to the decoded list, so a
/// later compile of a summary-decoded block reuses that decode.
#[derive(Debug)]
pub(crate) struct FlagAnalysis {
    summaries: PcTable<BlockFlags>,
    live_in: PcTable<FlagNeed>,
    /// Direct flow predecessors, including the 'pc + 4' edge of a call block.
    preds: BTreeMap<u64, BTreeSet<u64>>,
    /// Known call edges: callee entry -> the 'pc + 4' continuation(s) of its call sites.
    call_edges: BTreeMap<u64, BTreeSet<u64>>,
    /// The monotone caller-liveness bit read by [FlagNeed::CallerLive] exits.
    caller_live: bool,
    /// Whether [FlagNeed::caller_live] is the conditional form a trusted return answers.
    global_bit: bool,
    /// Whether [FlagNeed::dynamic] is the conditional form a trusted return answers.
    ///
    /// This is [crate::T1Config::call_site_flags]. It needs the same caller graph as the global
    /// bit (a return is only trusted when every backward root is a known call site), but the
    /// runtime decision is per call site instead of one bit for the whole program.
    per_site: bool,
    /// Whether the caller continuation optimisation is enabled at all.
    enabled: bool,
    /// [crate::T1Config::abi_return_flags]: a `RET x30` exit never reads the flags.
    abi_returns: bool,
    /// [crate::T1Config::abi_call_flags]: a `BL` callee edge and a `BLR` exit never read the
    /// flags.
    abi_calls: bool,
    /// Whether live-in answers may survive an unrelated compile.
    cache: bool,
    /// Per-continuation [CallKind]: what byte the call site above it installs.
    ///
    /// This memo is what makes the analysis and the compiler agree on that byte: both ask the
    /// same question through [FlagAnalysis::continuation_call] and the first answer is kept.
    call_kinds: BTreeMap<u64, CallKind>,
    /// Continuations whose static bit is being computed, to break a cycle through a call edge.
    static_busy: BTreeSet<u64>,
    /// Whether a live-in answer may name a subset of the four bits.
    ///
    /// True only when T1 can enter a block with the tuple authoritative and decide its
    /// terminating condition from it (`T1Config::pack_masks` and
    /// `T1Config::direct_conditions`). With the switch off, or with the direct-condition
    /// lowering off, every block that reads flags unpacks the whole tuple into EFLAGS, so any
    /// reader needs all four bits and the answer is the old `Read`/`Never`/`Boundary` lattice.
    partial: bool,
    /// Scratch path for one live-in query, kept to avoid an allocation per query.
    visiting: Vec<u64>,
    /// Live-in queries issued, including memo hits.
    queries: u64,
    /// Block summaries visited by the queries.
    nodes: u64,
    /// Call sites that arrived after the callee was already summarised.
    late_callers: u64,
}

impl FlagAnalysis {
    /// A new, empty analysis. 'enabled' is false under the kill switch or a non-strict policy.
    ///
    /// 'cache' allows live-in answers to survive an unrelated compile; it is forced off while
    /// 'enabled' is set, because a new predecessor edge can change a trusted-return answer.
    ///
    /// 'partial' allows an answer to name fewer than four bits: it must be false unless a
    /// block whose only flag read is its terminating `B.cond` is actually entered with the
    /// tuple authoritative (see [crate::T1Config::pack_masks] and
    /// [crate::T1Config::direct_conditions]). Otherwise a partial answer would make the
    /// predecessor pack fewer bits than the successor's full `popfq` restore reads.
    pub fn new(global_bit: bool, per_site: bool, cache: bool, partial: bool) -> FlagAnalysis {
        FlagAnalysis {
            summaries: PcTable::new(),
            live_in: PcTable::new(),
            preds: BTreeMap::new(),
            call_edges: BTreeMap::new(),
            caller_live: false,
            global_bit,
            per_site,
            enabled: global_bit || per_site,
            abi_returns: false,
            abi_calls: false,
            cache,
            partial,
            call_kinds: BTreeMap::new(),
            static_busy: BTreeSet::new(),
            visiting: Vec::new(),
            queries: 0,
            nodes: 0,
            late_callers: 0,
        }
    }

    /// Treat a `RET x30` exit as not reading the flags (see [crate::T1Config::abi_return_flags]).
    pub fn set_abi_returns(&mut self, on: bool) {
        self.abi_returns = on;
    }

    /// Treat a call (`BL` callee edge, `BLR` exit) as not reading the flags (see
    /// [crate::T1Config::abi_call_flags]).
    pub fn set_abi_calls(&mut self, on: bool) {
        self.abi_calls = on;
    }

    /// Whether [FlagAnalysis::set_abi_calls] is on.
    pub fn abi_calls(&self) -> bool {
        self.abi_calls
    }

    /// Whether a memoised live-in answer may be kept across summary/edge changes.
    ///
    /// A new predecessor edge can turn a trusted return into an untrusted one, which makes an
    /// answer *more* conservative, so a stale answer is only ever slower. The global-bit form
    /// drops the memo anyway (that keeps the caller-flags A/B unchanged); the per-site form keeps
    /// it because its runtime decision does not depend on the caller graph being complete: an
    /// entry the analysis did not see is still governed by the frame's byte, which the
    /// dispatcher, a `BLR` and every paired call set conservatively.
    fn keeps_live_cache(&self) -> bool {
        self.cache && !self.global_bit
    }

    /// Drop memoised answers when the current policy says they may be stale.
    fn invalidate_live(&mut self) {
        if !self.keeps_live_cache() {
            self.live_in.clear();
        }
    }

    /// Forget every summary, edge and memoised answer.
    pub fn reset(&mut self) {
        self.forget_code();
        self.caller_live = false;
        self.queries = 0;
        self.nodes = 0;
        self.late_callers = 0;
    }

    /// Live-in queries issued since construction or the last reset.
    pub fn queries(&self) -> u64 {
        self.queries
    }

    /// Block summaries visited by those queries.
    pub fn query_nodes(&self) -> u64 {
        self.nodes
    }

    /// Forget everything derived from guest instruction words, keeping the conservative bits.
    ///
    /// A range invalidation drops some translated blocks while others survive, so the per-PC
    /// flag summaries, live-in answers, predecessor lists and call edges must all go: they
    /// describe words that may have been rewritten. The monotone caller-liveness bit stays set,
    /// because a set bit only makes an already-emitted exit pack NZCV (always correct), and a
    /// reset would let surviving optimistic code skip a pack it now owes.
    pub fn forget_code(&mut self) {
        self.summaries.clear();
        self.live_in.clear();
        self.preds.clear();
        self.call_edges.clear();
        self.visiting.clear();
        self.call_kinds.clear();
        self.static_busy.clear();
    }

    /// Whether the caller-liveness bit is set.
    pub fn caller_live(&self) -> bool {
        self.caller_live
    }

    /// Call sites that arrived after their callee was already known.
    pub fn late_callers(&self) -> u64 {
        self.late_callers
    }

    /// Drop memoised live-in answers. Compilation order can reveal new flow edges, and a
    /// conservative answer cached before an edge existed must not hide the better one from a
    /// later caller-site query.
    pub fn clear_live_cache(&mut self) {
        self.live_in.clear();
    }

    /// Finish one compile: keep or drop the memo according to the current policy.
    ///
    /// A compile records the summary of the block it translated, which may reveal flow edges.
    /// When the memo is enabled those edges can only describe successors of blocks that have not
    /// been queried yet, so a cached answer stays sound and is kept; otherwise this drops it.
    pub fn end_compile(&mut self) {
        self.invalidate_live();
    }

    /// Set the caller-liveness bit. Returns true when it changed from false to true.
    pub fn set_caller_live(&mut self) -> bool {
        let changed = !self.caller_live;
        self.caller_live = true;
        changed
    }

    /// Record the summary of the block about to be compiled.
    ///
    /// Compilation has already decoded the block, so this is the cheap half of removing the
    /// duplicate decode: the first flag query for this PC no longer has to ask the decode cache
    /// (or decode the words itself).
    pub fn record(&mut self, pc: u64, summary: BlockFlags) {
        self.summaries.insert(pc, summary);
        self.index_edges(pc, summary);
        // New flow edges can turn a previous "function root" into an interior block, so any
        // memoised live-in answer may now be more conservative than necessary. Generated code
        // is never affected (a stale answer is always on the safe side); this only lets later
        // compiles use the better answer. With caller liveness off the answers do not depend on
        // predecessor edges at all, so the memo is kept.
        self.invalidate_live();
    }

    /// Record the one-instruction fallback edge of a block T1 refused.
    ///
    /// The dispatcher runs exactly one instruction under T0 when compile returns Unsupported,
    /// then retries at pc + 4. That refused instruction is usually a flag-neutral integer or
    /// SIMD op in the middle of a function (CoreMark's 'umull' and its NEON helpers), and
    /// without an edge the next translated block looks like a function root whose caller set is
    /// unknown. Decoding just that word lets the analysis continue through the fallback instead
    /// of conservatively poisoning a whole region.
    ///
    /// The synthetic summary is the single instruction: its flag read/write effect, an
    /// unconditional fallthrough, and its link-register effect. A genuinely untranslatable
    /// instruction is treated as reading flags and as a link clobber, exactly like the
    /// conservative rule for an unknown block.
    pub fn note_fallback<M: Memory>(&mut self, mem: &M, pc: u64, persona: &Persona) {
        let mut bytes = [0u8; 4];
        if mem.read(pc, &mut bytes).is_err() {
            return;
        }
        let inst = decode(u32::from_le_bytes(bytes), pc, persona);
        // The decoded op is authoritative even when the template set has no lowering for it:
        // MulLong and the SIMD families are executed by T0 but do not read the flags, and
        // treating them as readers would poison every continuation that passes through one.
        // T0 reads `CpuState::nzcv` directly, so a flag reader here needs the whole tuple only
        // because the analysis cannot see the instruction's real read set; an MRS of NZCV and
        // an unallocated encoding both ask for all four bits.
        let read_mask = read_mask(&inst.op);
        let mut summary = BlockFlags {
            read_mask,
            restores: !read_mask.is_empty(),
            writes: sets_flags(&inst.op),
            successors: [Some(pc.wrapping_add(4)), None],
            ..BlockFlags::default()
        };
        summary.lr_clobber = lr_clobbered(&inst.op);
        self.summaries.insert(pc, summary);
        self.index_edges(pc, summary);
        self.invalidate_live();
    }

    /// Record a known call edge: the callee entry and the caller's 'pc + 4' continuation.
    ///
    /// A new edge only ever adds a possible reader. The generated code for an optimistic exit
    /// already tests the caller-liveness bit, so no block has to be re-materialised: the bit
    /// flip makes the next execution of every such exit take its pack path.
    pub fn note_call_site(&mut self, callee: u64, continuation: u64) {
        if callee == continuation {
            return;
        }
        let existed = self.call_edges.contains_key(&callee);
        if self
            .call_edges
            .entry(callee)
            .or_default()
            .insert(continuation)
        {
            if existed && self.summaries.contains_key(&callee) {
                self.late_callers += 1;
            }
            // Trust answers can only improve (Always -> CallerLive); drop the memo so a later
            // compile can use the better answer. Generated code never becomes less safe.
            self.invalidate_live();
        }
    }

    /// Index the flow and call edges of one summary.
    ///
    /// The predecessor and call-edge maps exist only for the trusted-return analysis, which runs
    /// only with caller-continuation liveness. Without it nothing reads them, so the two tree
    /// inserts per successor are skipped.
    fn index_edges(&mut self, pc: u64, summary: BlockFlags) {
        if !self.enabled {
            return;
        }
        for successor in summary
            .successors
            .into_iter()
            .flatten()
            .chain(summary.sides.iter())
        {
            // A BL target is a call edge, not a flow predecessor: the callee returns to the
            // caller's continuation, it does not fall through from the BL block. Treating it
            // as flow would carry the caller's own caller set into the callee and make every
            // backward walk look incomplete.
            if successor != pc && Some(successor) != summary.call_target {
                self.preds.entry(successor).or_default().insert(pc);
            }
        }
        if let Some(continuation) = summary.call_cont {
            if continuation != pc {
                self.preds.entry(continuation).or_default().insert(pc);
            }
            if let Some(target) = summary.call_target {
                self.note_call_site(target, continuation);
            }
        }
    }

    /// How live the flags are when execution enters the block at 'pc'.
    ///
    /// 'cache' supplies the decoded block and its summary; the analysis itself never decodes
    /// guest words.
    pub fn live_need<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        persona: &Persona,
    ) -> FlagNeed {
        self.queries += 1;
        if let Some(&answer) = self.live_in.get(&pc) {
            return answer;
        }
        // Reuse the scratch path instead of allocating one per query; a live-in query runs for
        // both exits of every compiled block.
        let mut visiting = core::mem::take(&mut self.visiting);
        visiting.clear();
        let mut budget = if self.enabled {
            QUERY_BUDGET
        } else {
            LEGACY_QUERY_BUDGET
        };
        let answer = self.query(cache, mem, pc, persona, &mut visiting, &mut budget);
        self.visiting = visiting;
        // Only the root is memoised: a node reached through a cycle may have been answered
        // conservatively because of that cycle, and that answer should not leak to other roots.
        self.live_in.insert(pc, answer);
        answer
    }

    fn query<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        persona: &Persona,
        visiting: &mut Vec<u64>,
        budget: &mut usize,
    ) -> FlagNeed {
        if *budget == 0 {
            // Out of budget: assume a guest reads the flags, which is the conservative answer
            // for both the pack and the caller-liveness bit.
            return FlagNeed::read();
        }
        if visiting.contains(&pc) {
            // A cycle back to a block already on this path: that block cannot read the flags
            // here (it would have reported reads above, before recursing), and every other
            // successor of every block on the path is still explored, so any real reader
            // reachable from the loop is found by a simple path.
            return FlagNeed::NEVER;
        }
        *budget -= 1;
        self.nodes += 1;
        let summary = self.summary(cache, mem, pc, persona);
        if !summary.read_mask.is_empty() {
            // Every bit the block reads before it writes is needed here. A read that has to
            // live in EFLAGS (anything but the terminating B.cond) needs the whole tuple,
            // because a partial pack would leave the other host flags undefined for the
            // templates that follow. With the partial switch off, any read needs all four.
            if summary.restores || !self.partial {
                // A block that unpacks the tuple reads every bit with an instruction.
                return FlagNeed::read();
            }
            let mut need = FlagNeed::bits(summary.read_mask);
            need = self.early_sides(cache, mem, pc, summary, persona, visiting, budget, need);
            // A block that also writes the flags defines them before its exit, so only the
            // reads it makes before that write constrain its entry.
            // Otherwise the exits see the entry tuple, and an unknown exit (a return or an
            // indirect branch) needs what the boundary rule says, exactly as for a block that
            // does not read the flags at all.
            if !summary.writes {
                need = self.tail(cache, mem, pc, summary, persona, visiting, budget, need);
            }
            return need;
        }
        if summary.writes {
            // The first flag access of the block is a write, so it needs no entry value at
            // all. This is what keeps a compare inside a loop from propagating the loop
            // body's exit need back to its own entry. A side exit taken before that write
            // still hands the entry value to its target.
            return self.early_sides(
                cache,
                mem,
                pc,
                summary,
                persona,
                visiting,
                budget,
                FlagNeed::NEVER,
            );
        }
        let start = self.early_sides(
            cache,
            mem,
            pc,
            summary,
            persona,
            visiting,
            budget,
            FlagNeed::NEVER,
        );
        self.tail(cache, mem, pc, summary, persona, visiting, budget, start)
    }

    /// The need at the exits of a block that does not write the flags, joined into `start`:
    /// the boundary rule for an unknown exit, the successors' needs otherwise.
    #[allow(clippy::too_many_arguments)]
    fn tail<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        summary: BlockFlags,
        persona: &Persona,
        visiting: &mut Vec<u64>,
        budget: &mut usize,
        start: FlagNeed,
    ) -> FlagNeed {
        if summary.unknown {
            if self.abi_returns && summary.ret_reg == Some(LR) {
                // AAPCS64: NZCV carries nothing across a return.
                return start;
            }
            if self.abi_calls && summary.call_cont.is_some() && summary.call_target.is_none() {
                // A `BLR`: AAPCS64 passes nothing to a callee in NZCV.
                return start;
            }
            if self.enabled
                && summary.ret_reg == Some(LR)
                && !summary.lr_clobber
                && self.trusted_return(cache, mem, pc, persona)
            {
                return start.join(if self.per_site {
                    FlagNeed::dynamic()
                } else if self.global_bit {
                    FlagNeed::caller_live()
                } else {
                    FlagNeed::boundary()
                });
            }
            return FlagNeed::boundary();
        }
        self.flow(cache, mem, pc, summary, persona, visiting, budget, start)
    }

    /// Join the needs of the side exits a superblock takes before its first flag write.
    #[allow(clippy::too_many_arguments)]
    fn early_sides<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        summary: BlockFlags,
        persona: &Persona,
        visiting: &mut Vec<u64>,
        budget: &mut usize,
        start: FlagNeed,
    ) -> FlagNeed {
        if summary.early_sides == 0 {
            return start;
        }
        let mut need = start;
        visiting.push(pc);
        for (slot, target) in summary.sides.iter().enumerate() {
            if summary.early_sides & (1 << slot) == 0 {
                continue;
            }
            need = need.join(self.query(cache, mem, target, persona, visiting, budget));
            if need.mask().contains(FlagMask::ALL) {
                break;
            }
        }
        visiting.pop();
        need
    }

    /// Join the flow successors of one summary and apply the call-edge rule.
    ///
    /// A block that ends in a call has one flow successor (the callee), and the callee's dynamic
    /// obligations are decided by the byte *that call site* installs, not by the caller's own
    /// context. The byte is `static | caller_ctx`, so a continuation with an unconditional need
    /// makes the callee's obligations unconditional, while a continuation that only returns the
    /// flags leaves them dynamic — gated by the caller's context, which is exactly the value the
    /// byte copies. [FlagAnalysis::continuation_call] is the shared, memoised answer to which
    /// of the two cases applies, so the analysis and the compiler cannot disagree.
    #[allow(clippy::too_many_arguments)]
    fn flow<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        summary: BlockFlags,
        persona: &Persona,
        visiting: &mut Vec<u64>,
        budget: &mut usize,
        start: FlagNeed,
    ) -> FlagNeed {
        let mut need = start;
        visiting.push(pc);
        for successor in summary.successors.into_iter().flatten() {
            if self.abi_calls && Some(successor) == summary.call_target {
                // AAPCS64: NZCV is not an argument, so a callee entry reads nothing.
                continue;
            }
            let mut next = self.query(cache, mem, successor, persona, visiting, budget);
            // Only a callee whose obligations are conditional needs the continuation's kind,
            // and a callee that writes the flags before reading them (the common shape) has
            // none at all, so the extra query is skipped there.
            if next.has_dynamic()
                && self.per_site
                && Some(successor) == summary.call_target
                && let Some(cont) = summary.call_cont
            {
                next = next.resolve_call(self.continuation_call(cache, mem, cont, persona));
            }
            need = need.join(next);
            if need.mask().contains(FlagMask::ALL) {
                break;
            }
        }
        visiting.pop();
        need
    }

    /// What a call site whose continuation is `pc` installs for its callee.
    ///
    /// This is the byte's compile-time half: a continuation that reads the flags at its entry
    /// makes the callee's obligations unconditional, one that only passes them on to its own
    /// caller inherits the caller's context, and one that writes them first makes everything
    /// below the call dead. The answer is memoised so the analysis and the compiler use the
    /// same byte for one continuation.
    ///
    /// A call edge can lead back to a continuation that is still being analysed (a loop through
    /// a call); that case answers [CallKind::Live], which only costs a pack.
    pub fn continuation_call<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        persona: &Persona,
    ) -> CallKind {
        if let Some(&answer) = self.call_kinds.get(&pc) {
            return answer;
        }
        if !self.static_busy.insert(pc) {
            return CallKind::Live;
        }
        let need = self.live_need(cache, mem, pc, persona);
        let answer = CallKind::of(need);
        self.static_busy.remove(&pc);
        self.call_kinds.insert(pc, answer);
        answer
    }

    /// Whether every backward path from the RET block at 'pc' reaches a known call site
    /// without the link register being clobbered.
    ///
    /// The walk follows direct flow predecessors, including the 'pc + 4' edge of a call block
    /// and the one-instruction T0 fallback edges, so a tail call ('b callee', or a branch from
    /// one function into another) inherits the caller of the function it left. A root that is a
    /// call target contributes its known continuations; a root with no call edge makes the set
    /// incomplete. Cycles from recursion terminate through 'seen'.
    fn trusted_return<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        persona: &Persona,
    ) -> bool {
        let start = self.summary(cache, mem, pc, persona);
        if start.ret_reg != Some(LR) || start.lr_clobber {
            return false;
        }
        let mut stack = alloc::vec![pc];
        let mut seen = BTreeSet::new();
        while let Some(block) = stack.pop() {
            if !seen.insert(block) {
                continue;
            }
            // A predecessor may not have been translated yet (its edge exists in the flow
            // graph because a predecessor named it). Decode it on demand: this is what turns
            // the cbz fallthrough of a function body into part of the same caller set instead
            // of an apparent function root.
            let summary = self.summary(cache, mem, block, persona);
            if summary.lr_clobber {
                return false;
            }
            let has_call = self
                .call_edges
                .get(&block)
                .is_some_and(|continuations| !continuations.is_empty());
            if has_call {
                // A function entry: its call edges are the caller set. Do not walk through the
                // caller continuations into the caller's own caller set (that would only
                // describe the callers of the caller). A direct branch that also reaches the
                // entry is a tail call whose continuation this static analysis cannot name, so
                // keep the conservative pack for that shape.
                if self
                    .preds
                    .get(&block)
                    .is_some_and(|preds| !preds.is_empty())
                {
                    return false;
                }
                continue;
            }
            match self.preds.get(&block) {
                Some(preds) if !preds.is_empty() => stack.extend(preds.iter().copied()),
                _ => return false,
            }
        }
        true
    }

    fn summary<M: Memory>(
        &mut self,
        cache: &mut DecodeCache,
        mem: &M,
        pc: u64,
        persona: &Persona,
    ) -> BlockFlags {
        if let Some(&summary) = self.summaries.get(&pc) {
            return summary;
        }
        let summary = match cache.lookup(mem, pc, *persona) {
            // The decode cache already derived this from the decoded instruction list, so this
            // path never decodes the same words a second time.
            Ok(lookup) => lookup.flags(),
            // Cannot even fetch the block: assume the worst on both counts.
            Err(_) => BlockFlags {
                read_mask: FlagMask::ALL,
                restores: true,
                writes: false,
                successors: [None; 2],
                unknown: true,
                ret_reg: None,
                lr_clobber: true,
                call_target: None,
                call_cont: None,
                branch_reg: false,
                sides: SideTargets::default(),
                early_sides: 0,
            },
        };
        self.summaries.insert(pc, summary);
        self.index_edges(pc, summary);
        self.invalidate_live();
        summary
    }
}

/// Derive a block's flag summary from its decoded instruction list.
///
/// The decode cache calls this once per block when it decodes the words; [FlagAnalysis::summary]
/// then reads it back instead of decoding again.
pub(crate) fn summarize(insts: &[Inst]) -> BlockFlags {
    let mut flags = BlockFlags::default();
    let mut defined = false;
    for (index, inst) in insts.iter().enumerate() {
        if !defined {
            let mask = read_mask(&inst.op);
            if !mask.is_empty() {
                flags.read_mask = flags.read_mask.union(mask);
                // Only the terminating `B.cond` can be decided from the parked tuple; every
                // other read has to install EFLAGS, which a partial tuple cannot do correctly.
                if !parkable_read(&inst.op, index + 1 == insts.len()) {
                    flags.restores = true;
                }
            }
        }
        if index + 1 < insts.len()
            && let Op::CondBranch { target, .. }
            | Op::CompareBranch { target, .. }
            | Op::TestBranch { target, .. } = inst.op
            && let Some(slot) = flags.sides.push(insts[0].addr, target)
        {
            // A superblock side exit: the fall-through continues in this block.
            if !defined {
                flags.early_sides |= 1 << slot;
            }
        }
        if sets_flags(&inst.op) {
            defined = true;
            flags.writes = true;
        }
        if lr_clobbered(&inst.op) {
            flags.lr_clobber = true;
        }
    }

    let last = &insts[insts.len() - 1];
    let fallthrough = last.addr.wrapping_add(4);
    let (successors, unknown) = match last.op {
        Op::Branch { target } => ([Some(target), None], false),
        Op::CondBranch { target, .. }
        | Op::CompareBranch { target, .. }
        | Op::TestBranch { target, .. } => ([Some(target), Some(fallthrough)], false),
        Op::BranchLink { target } => {
            flags.call_target = Some(target);
            flags.call_cont = Some(fallthrough);
            ([Some(target), None], false)
        }
        Op::BranchLinkReg { .. } => {
            flags.call_cont = Some(fallthrough);
            ([None; 2], true)
        }
        Op::BranchReg { .. } => {
            flags.branch_reg = true;
            ([None; 2], true)
        }
        Op::Ret { rn } => {
            flags.ret_reg = Some(rn);
            ([None; 2], true)
        }
        // SVC is an unknown exit for liveness (the flags are observed at the syscall boundary),
        // but the dispatcher resumes at pc + 4 and that continuation is a flow edge for the
        // caller graph.
        Op::System { op: SysOp::Svc(_) } => ([Some(fallthrough), None], true),
        Op::System {
            op: SysOp::Hvc(_) | SysOp::Smc(_) | SysOp::Brk(_) | SysOp::Hlt(_),
        } => ([None; 2], true),
        Op::System { .. } => ([Some(fallthrough), None], false),
        // Not a terminator (the block hit the instruction limit): it falls through.
        _ => ([Some(fallthrough), None], false),
    };
    flags.successors = successors;
    flags.unknown = unknown;
    flags
}

/// Whether a flag read before the block's first flag write can be decided from the parked
/// `CpuState::nzcv` tuple: a conditional branch, either the terminating one or a superblock
/// side exit whose condition is a single direct test (GT/LE need two, which a side exit does
/// not support).
pub(crate) fn parkable_read(op: &Op, last: bool) -> bool {
    match *op {
        Op::CondBranch { cond, .. } => last || !matches!(cond, Cond::Gt | Cond::Le),
        _ => false,
    }
}

/// The flag bits one instruction reads, as far as the boundary convention cares.
///
/// Only three operation families read the flags in T1's translated set, and every one names
/// its condition, so the answer is exactly the bits that condition tests -- `EQ`/`NE` read
/// `Z`, `HI`/`LS` read `C` and `Z`, `GE`/`LT` read `N` and `V`. An unallocated encoding and
/// an `MRS` of `NZCV` can observe the whole tuple, so they read all four bits.
fn read_mask(op: &Op) -> FlagMask {
    match *op {
        Op::CondBranch { cond, .. }
        | Op::CondSelect { cond, .. }
        | Op::CondCompare { cond, .. }
        | Op::FpCondSelect { cond, .. } => FlagMask::of_cond(cond),
        // FCCMP/FCCMPE (a raw SIMD word) decides on its condition before writing the tuple.
        Op::Simd { word } if rox_a64::is_fccmp_word(word) => {
            FlagMask::of_cond(Cond::from_bits(((word >> 12) & 0xf) as u8))
        }
        // ADC/SBC consume the carry produced by the preceding ADDS/SUBS (and their S forms also
        // write the flags, so the summary must record the read before that write). Otherwise the
        // block is classified as a pure producer, `need` answers NEVER, and the carry chain
        // across a block boundary (a SHA-256 length accumulation, for example) loses the carry.
        Op::AddSubCarry { .. } => FlagMask::C,
        // FlagM (CFINV/RMIF/SETF8/SETF16/AXFLAG/XAFLAG) read-modify-writes the tuple through the
        // helper, which takes all four bits from `CpuState::nzcv`. Without this the block was
        // summarised as a pure producer, its parked entry asked for no bits and the
        // predecessor skipped the pack (the debug assertion in the block entry caught it).
        Op::FlagM { .. } => FlagMask::ALL,
        Op::Unallocated => FlagMask::ALL,
        Op::System {
            op: SysOp::Mrs { reg, .. },
        } if reg == SysReg::NZCV => FlagMask::ALL,
        _ => FlagMask::NONE,
    }
}

/// Whether one instruction can change x30 in a way the return analysis cannot name.
///
/// A call link (BL/BLR) writes a continuation the analysis knows ('pc + 4'), and a load from
/// the guest stack restores the link a compiler prologue saved (CoreMark and AAPCS64 output use
/// 'ldp x29, x30, [sp], #...'). Every other write is a clobber: 'add x30, x30, #8; ret' returns
/// to a different PC, so the caller set of that RET is not the call sites at all.
fn lr_clobbered(op: &Op) -> bool {
    if !writes_lr(op) {
        return false;
    }
    match *op {
        Op::BranchLink { .. } | Op::BranchLinkReg { .. } => false,
        Op::LoadStore {
            rt,
            addr,
            load: true,
            vector: false,
            ..
        } => !(rt == LR && stack_base(&addr)),
        Op::LoadStorePair {
            rt,
            rt2,
            addr,
            load: true,
            vector: false,
            ..
        } => !((rt == LR || rt2 == LR) && stack_base(&addr)),
        _ => true,
    }
}

/// Whether an instruction writes the architectural link register.
///
/// guest_effects() returns an all-ones mask for op families it does not model, which would mark
/// every one of them as a link clobber. writes_guest() knows the integer write list (including
/// MulLong/MulHigh/Div, which the template set does not translate yet), and SIMD/FP/SVE ops
/// write vector registers rather than x30. Unallocated encodings stay conservative.
fn writes_lr(op: &Op) -> bool {
    if matches!(op, Op::Unallocated | Op::System { .. }) {
        return true;
    }
    let (_, effects) = guest_effects(op);
    (effects != u32::MAX && effects & (1u32 << LR) != 0) || writes_guest(op, LR)
}

/// Whether an address is a plain stack-relative restore slot (SP as the base).
fn stack_base(addr: &MemAddr) -> bool {
    matches!(
        addr,
        MemAddr::Offset { rn, .. }
            | MemAddr::PreIndex { rn, .. }
            | MemAddr::PostIndex { rn, .. }
            if *rn == 31
    )
}

#[cfg(test)]
mod flagm_tests {
    use super::*;

    /// CFINV (and every FlagM form) reads the tuple: a block that starts with it is not a
    /// pure producer. Missing this tripped the block-entry debug assertion in isa_ext.
    #[test]
    fn flagm_reads_the_tuple() {
        let cfinv = rox_a64::decode(0xD500_401F, 0x1000, &rox_a64::Persona::MAX);
        assert!(matches!(cfinv.op, Op::FlagM { .. }));
        assert_eq!(read_mask(&cfinv.op), FlagMask::ALL);
        let summary = summarize(&[cfinv]);
        assert_eq!(summary.read_mask, FlagMask::ALL);
    }
}
