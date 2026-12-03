//! Backend-local fusion hints shared by the register allocator and the emitter.
//!
//! Two lowering shortcuts change where values must be live, so the allocator and the emitter have
//! to agree on them; this module computes them once from the IR and both sides consume the same
//! answer.
//!
//! * **Fused conditional branches.** A `cond-br` on `cond cc, nzcv`, where the flags come from
//!   an `nzcv-from-*` add or subtract that the native x86 flags describe exactly, is emitted as
//!   `cmp`/`add` on the two operands followed by one `jcc`. The flag operands are then used at
//!   the terminator, so their live ranges extend to it. When the condition value has no other
//!   use, its own (table-lookup) definition is skipped.
//! * **Sunk state loads.** A `get-state` of a guest GPR or SP whose only uses are edge arguments
//!   of its own block's terminator, with no `set-state` of the same key after it in the block, is
//!   not emitted where it stands: each edge copy reads `CpuState` directly. CpuState cannot change
//!   between the two points, and an edge that is not taken (a loop exit, typically) costs
//!   nothing. Such a value never gets a register.
//! * **Dead state stores**: a `set-state` of a GPR, SP or V register overwritten later in the
//!   same block with no memory access or read of that key in between is skipped.
//! * **Dead pure instructions** (no use anywhere, including state and recovery maps) are not
//!   emitted at all.

use alloc::vec;
use alloc::vec::Vec;

use rox_ir::{
    CondCode, FlagBinOp, Function, InstKind, StateKey, Terminator, UseSite, ValueDef, ValueId,
};

/// The x86 condition a fused branch tests, after the flag-producing instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum HostCond {
    E,
    Ne,
    B,
    Ae,
    S,
    Ns,
    O,
    No,
    A,
    Be,
    L,
    Ge,
    G,
    Le,
}

/// One fused `cond-br`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FusedBranch {
    /// Left flag operand.
    pub lhs: ValueId,
    /// Right flag operand.
    pub rhs: ValueId,
    /// Operand width (32 or 64).
    pub bits: u16,
    /// Whether the flags come from a subtraction (`cmp`) rather than an addition.
    pub sub: bool,
    /// The host condition under which the branch takes its `then` edge.
    pub cond: HostCond,
}

/// How an address index is widened before scaling.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Extend {
    /// The 64-bit index as is.
    None,
    /// The low 32 bits, zero-extended (`uxtw`, or a value that is already 32 bits wide).
    Zero32,
    /// The low 32 bits, sign-extended (`sxtw`).
    Sign32,
}

/// A guest address computed as `base + (extend(index) << shift)` in one `lea`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct AddrMode {
    /// The 64-bit base.
    pub base: ValueId,
    /// The index value (before extension).
    pub index: ValueId,
    /// Its extension.
    pub extend: Extend,
    /// The scale as a shift amount (0..=3).
    pub shift: u8,
}

/// The fusion hints of one function.
#[derive(Clone, Debug, Default)]
pub(crate) struct Hints {
    /// Fused branch per block, indexed by `BlockId::index`.
    pub fused: Vec<Option<FusedBranch>>,
    /// Instruction results the emitter does not define (fused-away conditions, sunk loads).
    pub skip_def: Vec<bool>,
    /// Sunk state loads: the key each edge copy reads, indexed by value.
    pub state_load: Vec<Option<StateKey>>,
    /// Native flag values written straight to `CpuState::nzcv` by their producer, indexed by
    /// value. Their one `set-state nzcv` is in [Hints::skip_inst] and their home is never written.
    pub nzcv_direct: Vec<bool>,
    /// Instructions the emitter skips, indexed by `InstId::index`.
    pub skip_inst: Vec<bool>,
    /// Folded address computations, indexed by the address value a load or store uses.
    pub addr_mode: Vec<Option<AddrMode>>,
    /// Values an instruction reads beyond its IR operands (a folded address's base and index),
    /// indexed by `InstId::index`.
    pub extra_uses: Vec<Vec<ValueId>>,
    /// Truncations to 32 bits that are not emitted: every consumer reads only the low 32 bits
    /// of its operand, so it reads the 64-bit source instead. Indexed by the truncated value.
    pub alias: Vec<Option<ValueId>>,
    /// The value of a register-target exit's target register, when the exit block itself
    /// wrote it: the exit reads the value instead of reloading it from CpuState. Indexed by
    /// `BlockId::index`.
    pub exit_target: Vec<Option<ValueId>>,
}

impl Hints {
    /// Values the allocator must not give a register (their homes are never written).
    pub fn no_register(&self, value: ValueId) -> bool {
        self.state_load
            .get(value.index())
            .is_some_and(Option::is_some)
            || self.skip_def.get(value.index()).copied().unwrap_or(false)
            || self
                .nzcv_direct
                .get(value.index())
                .copied()
                .unwrap_or(false)
    }

    /// Extra values instruction `inst` reads.
    pub fn inst_uses(&self, inst: rox_ir::InstId) -> &[ValueId] {
        self.extra_uses
            .get(inst.index())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Whether the emitter skips the instruction `inst` entirely.
    pub fn skips(&self, inst: rox_ir::InstId) -> bool {
        self.skip_inst.get(inst.index()).copied().unwrap_or(false)
    }

    /// Extra values the terminator of `block_index` reads.
    pub fn terminator_uses(&self, block_index: usize) -> Vec<ValueId> {
        let mut extra = Vec::new();
        if let Some(fused) = self.fused.get(block_index).copied().flatten() {
            extra.extend([fused.lhs, fused.rhs]);
        }
        if let Some(value) = self.exit_target.get(block_index).copied().flatten() {
            extra.push(value);
        }
        extra
    }
}

/// Computes the hints for `function`.
pub(crate) fn analyse(function: &Function) -> Hints {
    analyse_with_exits(function, &[])
}

/// [analyse] plus the register-target exits of the compilation (`(exit block, guest
/// register)`), whose target values are forwarded when the block wrote them.
pub(crate) fn analyse_with_exits(function: &Function, exits: &[(rox_ir::BlockId, u8)]) -> Hints {
    let value_count = function.value_count();
    let block_slots = function
        .blocks()
        .iter()
        .map(|block| block.id().index() + 1)
        .max()
        .unwrap_or(0);
    let mut hints = Hints {
        fused: vec![None; block_slots],
        skip_def: vec![false; value_count],
        state_load: vec![None; value_count],
        nzcv_direct: vec![false; value_count],
        skip_inst: vec![false; function.inst_count()],
        addr_mode: vec![None; value_count],
        extra_uses: vec![Vec::new(); function.inst_count()],
        alias: vec![None; value_count],
        exit_target: vec![None; block_slots],
    };
    let uses = function.use_table();
    for block in function.blocks() {
        let id = block.id();
        // Fused branch.
        if let Some(Terminator::CondBr { cond, .. }) = block.terminator()
            && let Some(fused) = fuse(function, *cond)
        {
            hints.fused[id.index()] = Some(fused);
            let only_branch = uses.sites(*cond).iter().all(
                |site| matches!(site, UseSite::Terminator { block, operand: 0 } if *block == id),
            );
            if only_branch && defined_in(function, *cond, id) {
                hints.skip_def[cond.index()] = true;
            }
        }
        // Dead pure instructions (a flag-setting compare's discarded difference, for one). A
        // floating-point operation stays: its host exceptions are the guest's FPSR flags.
        for inst_id in block.insts() {
            if let Some(inst) = function.inst(*inst_id)
                && inst.kind().is_pure()
                && !inst.kind().raises_fp_exceptions()
                && let Some(result) = inst.result()
                && uses.count(result) == 0
            {
                hints.skip_def[result.index()] = true;
            }
        }
        // Sunk state loads.
        let insts = block.insts();
        for (position, inst_id) in insts.iter().enumerate() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let InstKind::GetState { key } = inst.kind() else {
                continue;
            };
            if !matches!(key, StateKey::Reg(reg) if reg < 31) && key != StateKey::Sp {
                continue;
            }
            let Some(result) = inst.result() else {
                continue;
            };
            let sites = uses.sites(result);
            if sites.is_empty() {
                continue;
            }
            let first_edge_operand = match block.terminator() {
                Some(Terminator::Br { .. }) => 0,
                Some(Terminator::CondBr { .. }) => 1,
                _ => continue,
            };
            let edge_only = sites.iter().all(|site| {
                matches!(site, UseSite::Terminator { block, operand }
                    if *block == id && *operand >= first_edge_operand)
            });
            if !edge_only {
                continue;
            }
            let rewritten = insts[position + 1..].iter().any(|later| {
                function.inst(*later).is_some_and(|later| {
                    matches!(later.kind(), InstKind::SetState { key: written, .. } if written == key)
                })
            });
            if rewritten {
                continue;
            }
            hints.state_load[result.index()] = Some(key);
            hints.skip_def[result.index()] = true;
        }
    }
    // Folded guest addresses: `add base, shl(extend(index), k)` (or `add base, index`) used only
    // by one load or store becomes one `lea` at the access. The intermediate values must have no
    // other use anywhere (state and recovery maps included), so skipping them is invisible.
    for block in function.blocks() {
        for inst_id in block.insts() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let addr = match inst.kind() {
                InstKind::Load { addr, .. } | InstKind::Store { addr, .. } => addr,
                _ => continue,
            };
            if hints.addr_mode[addr.index()].is_some() || uses.count(addr) != 1 {
                continue;
            }
            let Some((mode, folded)) = match_addr(function, &uses, addr) else {
                continue;
            };
            hints.addr_mode[addr.index()] = Some(mode);
            hints.extra_uses[inst_id.index()].extend([mode.base, mode.index]);
            hints.skip_def[addr.index()] = true;
            for value in folded.into_iter().flatten() {
                hints.skip_def[value.index()] = true;
            }
        }
    }
    // Lazy truncations: `trunc i64 -> i32` whose every use reads only the low 32 bits (a 32-bit
    // add/sub/mul/and/or/xor, a store of at most 4 bytes, a native 32-bit flag computation) is
    // not emitted; the consumers read the source.
    for block in function.blocks() {
        for inst_id in block.insts() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            let InstKind::Cast {
                op: rox_ir::CastOp::Trunc,
                value: source,
            } = inst.kind()
            else {
                continue;
            };
            let Some(result) = inst.result() else {
                continue;
            };
            let bits = |value: ValueId| function.value_type(value).and_then(|ty| ty.int_bits());
            // A fused branch reads its flag operands at the terminator, beyond any consumer.
            let fused_operand = hints
                .fused
                .iter()
                .flatten()
                .any(|fused| fused.lhs == result || fused.rhs == result);
            if fused_operand
                || bits(result) != Some(32)
                || bits(source) != Some(64)
                || hints.skip_def[result.index()]
                || hints.skip_def[source.index()]
                || hints.alias[source.index()].is_some()
            {
                continue;
            }
            let sites = uses.sites(result);
            let mut consumers = Vec::new();
            let low_only = !sites.is_empty()
                && sites.iter().all(|site| {
                    let UseSite::InstOperand { inst: user, .. } = site else {
                        return false;
                    };
                    let Some(user_inst) = function.inst(*user) else {
                        return false;
                    };
                    if hints.skip_inst[user.index()]
                        || user_inst
                            .result()
                            .is_some_and(|value| hints.skip_def[value.index()])
                    {
                        return false;
                    }
                    let ok = match user_inst.kind() {
                        InstKind::Binary { op, .. } => {
                            matches!(
                                op,
                                rox_ir::BinOp::Add
                                    | rox_ir::BinOp::Sub
                                    | rox_ir::BinOp::Mul
                                    | rox_ir::BinOp::And
                                    | rox_ir::BinOp::Or
                                    | rox_ir::BinOp::Xor
                            ) && user_inst.result().and_then(bits) == Some(32)
                        }
                        InstKind::Store { addr, value, mem } => {
                            value == result && addr != result && mem.size <= 4
                        }
                        kind @ InstKind::NzcvFromBin { .. } => native_flags(function, kind),
                        _ => false,
                    };
                    if ok {
                        consumers.push(*user);
                    }
                    ok
                });
            if !low_only {
                continue;
            }
            hints.alias[result.index()] = Some(source);
            hints.skip_def[result.index()] = true;
            for user in consumers {
                hints.extra_uses[user.index()].push(source);
            }
        }
    }
    // Flags written straight to CpuState: a native add/sub flag value whose only live use is
    // one `set-state nzcv` later in the same block, with no memory access, state read or other
    // observation point in between (a fault there would expect the old flags in CpuState).
    for block in function.blocks() {
        let insts = block.insts();
        for (position, inst_id) in insts.iter().enumerate() {
            let Some(inst) = function.inst(*inst_id) else {
                continue;
            };
            if !native_flags(function, inst.kind()) {
                continue;
            }
            let Some(result) = inst.result() else {
                continue;
            };
            let mut set_state = None;
            let mut ok = true;
            for site in uses.sites(result) {
                match site {
                    UseSite::InstOperand { inst: user, .. } => {
                        let Some(user_inst) = function.inst(*user) else {
                            ok = false;
                            break;
                        };
                        match user_inst.kind() {
                            InstKind::SetState {
                                key: StateKey::Nzcv,
                                ..
                            } if set_state.is_none() => set_state = Some(*user),
                            InstKind::Cond { .. }
                                if user_inst
                                    .result()
                                    .is_some_and(|value| hints.skip_def[value.index()]) => {}
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            let Some(set_state) = set_state.filter(|_| ok) else {
                continue;
            };
            let Some(offset) = insts[position + 1..].iter().position(|id| *id == set_state) else {
                continue;
            };
            let between = &insts[position + 1..position + 1 + offset];
            let quiet = between.iter().all(|id| {
                function.inst(*id).is_some_and(|between| {
                    between.kind().memory_attrs().is_none()
                        && !matches!(
                            between.kind(),
                            InstKind::GetState { .. } | InstKind::SetState { .. }
                        )
                })
            });
            if quiet {
                hints.nzcv_direct[result.index()] = true;
                hints.skip_inst[set_state.index()] = true;
            }
        }
    }
    // Dead state stores: a `set-state` of a GPR, SP or V register that the same block
    // overwrites before anything can observe CpuState (a memory access, whose fault would expose
    // it, or a read of that key - for a V register also any access to the Z register it is the
    // low part of). Exits, helper calls and edges are terminators, so they come after the
    // overwrite.
    for block in function.blocks() {
        let insts = block.insts();
        for (position, inst_id) in insts.iter().enumerate() {
            let Some(InstKind::SetState { key, .. }) = function.inst(*inst_id).map(|i| i.kind())
            else {
                continue;
            };
            if !matches!(key, StateKey::Reg(reg) if reg < 31)
                && key != StateKey::Sp
                && !matches!(key, StateKey::V(reg) if reg < 32)
            {
                continue;
            }
            for later in &insts[position + 1..] {
                let Some(later_inst) = function.inst(*later) else {
                    continue;
                };
                let kind = later_inst.kind();
                if kind.memory_attrs().is_some() {
                    break;
                }
                let aliases = |other: StateKey| match (key, other) {
                    (StateKey::V(v), StateKey::Z(z)) => v == z,
                    _ => false,
                };
                match kind {
                    InstKind::GetState { key: read } if read == key || aliases(read) => break,
                    InstKind::SetState { key: written, .. } if aliases(written) => break,
                    InstKind::SetState { key: written, .. } if written == key => {
                        hints.skip_inst[inst_id.index()] = true;
                        break;
                    }
                    _ => {}
                }
            }
        }
    }
    // Register-target exits: the last write of the target register in the exit block itself.
    for (block, reg) in exits {
        let Some(insts) = function.insts(*block) else {
            continue;
        };
        let written = insts.iter().rev().find_map(|inst_id| {
            let inst = function.inst(*inst_id)?;
            match inst.kind() {
                InstKind::SetState {
                    key: StateKey::Reg(target),
                    value,
                } if target == *reg => Some(value),
                _ => None,
            }
        });
        if let Some(value) = written
            && !hints.skip_def[value.index()]
            && hints.alias[value.index()].is_none()
            && function.value_type(value).and_then(|ty| ty.int_bits()) == Some(64)
            && let Some(slot) = hints.exit_target.get_mut(block.index())
        {
            *slot = Some(value);
        }
    }
    // A fused branch reads its operands at the terminator; they must really be defined there.
    for fused in hints.fused.iter().flatten() {
        for value in [fused.lhs, fused.rhs] {
            debug_assert!(!hints.skip_def[value.index()]);
        }
    }
    hints
}

/// The instruction defining `value`, if it is an instruction result.
fn def_kind(function: &Function, value: ValueId) -> Option<InstKind> {
    let ValueDef::Inst(inst) = function.value_def(value)? else {
        return None;
    };
    Some(function.inst(inst)?.kind())
}

/// Matches `addr = add base, scaled` into an address mode. Returns the mode and the intermediate
/// values the fold makes dead (each has exactly one use, inside the chain).
fn match_addr(
    function: &Function,
    uses: &rox_ir::UseTable,
    addr: ValueId,
) -> Option<(AddrMode, [Option<ValueId>; 3])> {
    let InstKind::Binary {
        op: rox_ir::BinOp::Add,
        lhs,
        rhs,
    } = def_kind(function, addr)?
    else {
        return None;
    };
    if function.value_type(addr)?.int_bits()? != 64 {
        return None;
    }
    // Try both operand orders: the scaled index is usually on the right.
    for (base, scaled) in [(lhs, rhs), (rhs, lhs)] {
        if function.constant_value(base).is_some() {
            continue;
        }
        let mut folded = [None, None, None];
        let mut shift = 0u8;
        let mut inner = scaled;
        if uses.count(scaled) == 1
            && let Some(InstKind::Shift {
                op: rox_ir::ShiftOp::Shl,
                value,
                amount,
            }) = def_kind(function, scaled)
            && let Some(amount) = function.constant_value(amount).and_then(|c| c.as_int())
            && (1..=3).contains(&amount)
        {
            shift = amount as u8;
            folded[0] = Some(scaled);
            inner = value;
        }
        let mut extend = Extend::None;
        let mut index = inner;
        if uses.count(inner) == 1 {
            match def_kind(function, inner) {
                Some(InstKind::Binary {
                    op: rox_ir::BinOp::And,
                    lhs: x,
                    rhs: mask,
                }) if function.constant_value(mask).and_then(|c| c.as_int())
                    == Some(0xffff_ffff) =>
                {
                    extend = Extend::Zero32;
                    index = x;
                    folded[1] = Some(inner);
                }
                Some(InstKind::Cast {
                    op: rox_ir::CastOp::Zext,
                    value: x,
                }) if function.value_type(x).and_then(|ty| ty.int_bits()) == Some(32) => {
                    extend = Extend::Zero32;
                    index = x;
                    folded[1] = Some(inner);
                }
                Some(InstKind::Cast {
                    op: rox_ir::CastOp::Sext,
                    value: x,
                }) if function.value_type(x).and_then(|ty| ty.int_bits()) == Some(32) => {
                    extend = Extend::Sign32;
                    index = x;
                    folded[1] = Some(inner);
                }
                // `sxtw` as the lifter writes it: `ashr (shl x, 32), 32`.
                Some(InstKind::Shift {
                    op: rox_ir::ShiftOp::Ashr,
                    value: shifted,
                    amount,
                }) if function.constant_value(amount).and_then(|c| c.as_int()) == Some(32)
                    && uses.count(shifted) == 1 =>
                {
                    if let Some(InstKind::Shift {
                        op: rox_ir::ShiftOp::Shl,
                        value: x,
                        amount: left,
                    }) = def_kind(function, shifted)
                        && function.constant_value(left).and_then(|c| c.as_int()) == Some(32)
                        && function.value_type(x).and_then(|ty| ty.int_bits()) == Some(64)
                    {
                        extend = Extend::Sign32;
                        index = x;
                        folded[1] = Some(inner);
                        folded[2] = Some(shifted);
                    }
                }
                _ => {}
            }
        }
        // Without a shift or an extension there is nothing to fold beyond the add itself, which
        // is still worth it (`lea` instead of a spilled sum).
        let index_bits = function.value_type(index)?.int_bits()?;
        if extend == Extend::None && index_bits != 64 {
            continue;
        }
        if function.value_type(base)?.int_bits()? != 64 {
            continue;
        }
        return Some((
            AddrMode {
                base,
                index,
                extend,
                shift,
            },
            folded,
        ));
    }
    None
}

/// The fused form of a branch on `icmp pred lhs, rhs`: one `cmp` and a `jcc`.
fn fuse_compare(
    function: &Function,
    pred: rox_ir::CmpPred,
    lhs: ValueId,
    rhs: ValueId,
) -> Option<FusedBranch> {
    use rox_ir::CmpPred;
    let bits = function.value_type(lhs)?.int_bits()?;
    // Narrow values are zero-extended in their homes, so a 64-bit compare is exact for equality
    // and unsigned order; a signed narrow compare would need sign extension first.
    let width = match bits {
        32 | 64 => bits,
        1..=31 if !pred.is_signed() => 64,
        _ => return None,
    };
    let cond = match pred {
        CmpPred::Eq => HostCond::E,
        CmpPred::Ne => HostCond::Ne,
        CmpPred::Slt => HostCond::L,
        CmpPred::Sle => HostCond::Le,
        CmpPred::Sgt => HostCond::G,
        CmpPred::Sge => HostCond::Ge,
        CmpPred::Ult => HostCond::B,
        CmpPred::Ule => HostCond::Be,
        CmpPred::Ugt => HostCond::A,
        CmpPred::Uge => HostCond::Ae,
    };
    Some(FusedBranch {
        lhs,
        rhs,
        bits: width,
        sub: true,
        cond,
    })
}

/// Whether `kind` is an add/sub flag producer the backend lowers with native x86 flags.
pub(crate) fn native_flags(function: &Function, kind: InstKind) -> bool {
    let InstKind::NzcvFromBin {
        op, lhs, carry_in, ..
    } = kind
    else {
        return false;
    };
    let carry = match carry_in {
        None => None,
        Some(value) => match function.constant_value(value).and_then(|c| c.as_int()) {
            Some(carry) => Some(carry),
            None => return false,
        },
    };
    let native = matches!(
        (op, carry),
        (FlagBinOp::Sub, Some(1)) | (FlagBinOp::Add, None | Some(0))
    );
    native
        && function
            .value_type(lhs)
            .and_then(|ty| ty.int_bits())
            .is_some_and(|bits| matches!(bits, 8 | 16 | 32 | 64))
}

/// Whether `value` is an instruction result defined in `block`.
fn defined_in(function: &Function, value: ValueId, block: rox_ir::BlockId) -> bool {
    let Some(ValueDef::Inst(inst)) = function.value_def(value) else {
        return false;
    };
    function
        .insts(block)
        .is_some_and(|insts| insts.contains(&inst))
}

/// The fused form of a branch on `cond`, if it has one.
fn fuse(function: &Function, cond: ValueId) -> Option<FusedBranch> {
    let ValueDef::Inst(cond_inst) = function.value_def(cond)? else {
        return None;
    };
    let (nzcv, code) = match function.inst(cond_inst)?.kind() {
        InstKind::Cond { nzcv, cond } => (nzcv, cond),
        InstKind::Compare { pred, lhs, rhs } => return fuse_compare(function, pred, lhs, rhs),
        _ => return None,
    };
    let ValueDef::Inst(flag_inst) = function.value_def(nzcv)? else {
        return None;
    };
    let InstKind::NzcvFromBin {
        op,
        lhs,
        rhs,
        carry_in,
        ..
    } = function.inst(flag_inst)?.kind()
    else {
        return None;
    };
    let carry = match carry_in {
        None => None,
        Some(value) => Some(function.constant_value(value)?.as_int()?),
    };
    let sub = match (op, carry) {
        (FlagBinOp::Sub, Some(1)) => true,
        (FlagBinOp::Add, None | Some(0)) => false,
        _ => return None,
    };
    let bits = function.value_type(lhs)?.int_bits()?;
    if bits != 32 && bits != 64 {
        return None;
    }
    // The flag operands must not be fused-away or sunk values themselves; they are ordinary
    // instruction results or parameters, which the analysis never marks.
    let host = match code {
        CondCode::Eq => HostCond::E,
        CondCode::Ne => HostCond::Ne,
        CondCode::Mi => HostCond::S,
        CondCode::Pl => HostCond::Ns,
        CondCode::Vs => HostCond::O,
        CondCode::Vc => HostCond::No,
        CondCode::Ge => HostCond::Ge,
        CondCode::Lt => HostCond::L,
        CondCode::Gt => HostCond::G,
        CondCode::Le => HostCond::Le,
        // AArch64 C after a subtraction is "no borrow", after an addition the carry.
        CondCode::Cs => {
            if sub {
                HostCond::Ae
            } else {
                HostCond::B
            }
        }
        CondCode::Cc => {
            if sub {
                HostCond::B
            } else {
                HostCond::Ae
            }
        }
        CondCode::Hi if sub => HostCond::A,
        CondCode::Ls if sub => HostCond::Be,
        _ => return None,
    };
    Some(FusedBranch {
        lhs,
        rhs,
        bits,
        sub,
        cond: host,
    })
}
