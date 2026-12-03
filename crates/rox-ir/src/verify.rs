//! The IR verifier.
//!
//! The verifier is the contract between the lifter, the passes and the backend. It is total: on
//! malformed input it reports errors instead of panicking. It checks:
//!
//! * structural integrity of blocks, block parameters, instructions and values;
//! * SSA dominance, with block parameters defined at the entry of their block;
//! * operand and result types for every instruction kind;
//! * terminator shape, branch arity and argument types;
//! * that every exit state map names every exit-live guest register exactly once;
//! * that every memory operation names a valid recovery map and that recovery-map values
//!   dominate the faulting site;
//! * that no instruction uses an undefined or deleted value.
//!
//! Errors are capped at `MAX_ERRORS` so that a hostile input cannot force unbounded allocation.

use alloc::format;
use alloc::vec::Vec;

use crate::dom;
use crate::error::{IrError, IrErrorKind, VerifyErrors};
use crate::id::{BlockId, InstId, RecoveryMapId, StateMapId, ValueId};
use crate::ir::{
    CallTarget, Function, InstKind, LiveSet, MemAttrs, StateKey, StateLocation, Terminator,
    UseTable, ValueDef, VectorLane, VectorShiftOp,
};
use crate::ty::{FlagKind, LaneType, Type};

/// Maximum number of errors recorded for one function.
const MAX_ERRORS: usize = 128;

/// Whether a type is the binary16 scalar or a floating-point vector with binary16 lanes.
fn is_half_type(ty: Type) -> bool {
    ty.is_f16() || ty.lane() == Some(LaneType::F16)
}

/// Whether a type is the BFloat16 scalar or a vector with BFloat16 lanes.
fn is_bf16_type(ty: Type) -> bool {
    ty.is_bf16() || ty.lane() == Some(LaneType::BF16)
}

/// Verifies `function`.
pub fn verify(function: &Function) -> Result<(), VerifyErrors> {
    let mut checker = Checker::new(function);
    checker.run();
    if checker.errors.is_empty() {
        Ok(())
    } else {
        Err(VerifyErrors::new(checker.errors))
    }
}

struct Checker<'a> {
    function: &'a Function,
    dom: dom::DomInfo,
    locations: Vec<Option<(BlockId, usize)>>,
    uses: UseTable,
    errors: Vec<IrError>,
}

impl<'a> Checker<'a> {
    fn new(function: &'a Function) -> Self {
        let mut locations: Vec<Option<(BlockId, usize)>> =
            (0..function.inst_count()).map(|_| None).collect();
        let mut errors = Vec::new();
        for block in function.blocks() {
            for (index, inst) in block.insts().iter().enumerate() {
                let Some(slot) = locations.get_mut(inst.index()) else {
                    push_error(
                        &mut errors,
                        IrErrorKind::InvalidInst,
                        format!("{block:?} references nonexistent instruction {inst}"),
                    );
                    continue;
                };
                if slot.is_some() {
                    push_error(
                        &mut errors,
                        IrErrorKind::DuplicateDefinition,
                        format!("instruction {inst} appears in more than one block"),
                    );
                } else {
                    *slot = Some((block.id(), index));
                }
                match function.inst(*inst) {
                    None => push_error(
                        &mut errors,
                        IrErrorKind::InvalidInst,
                        format!("{block:?} references removed instruction {inst}"),
                    ),
                    Some(live) => {
                        if live.is_removed() {
                            push_error(
                                &mut errors,
                                IrErrorKind::InvalidInst,
                                format!("{block:?} references removed instruction {inst}"),
                            );
                        }
                    }
                }
            }
        }
        Checker {
            function,
            dom: dom::compute(function),
            locations,
            uses: function.use_table(),
            errors,
        }
    }

    fn error(&mut self, kind: IrErrorKind, message: impl Into<alloc::string::String>) {
        push_error(&mut self.errors, kind, message);
    }

    fn full(&self) -> bool {
        self.errors.len() >= MAX_ERRORS
    }

    fn run(&mut self) {
        self.check_entry();
        self.check_blocks();
        self.check_values();
        self.check_maps_structural();
        self.check_insts();
        self.check_terminators();
    }

    fn check_entry(&mut self) {
        if self.function.block(self.function.entry()).is_none() {
            self.error(
                IrErrorKind::InvalidBlock,
                format!("entry block {} does not exist", self.function.entry()),
            );
        }
    }

    fn check_blocks(&mut self) {
        let ids: Vec<BlockId> = self
            .function
            .blocks()
            .iter()
            .map(|block| block.id())
            .collect();
        for id in ids {
            let Some(block) = self.function.block(id).cloned() else {
                continue;
            };
            if id.index() >= self.function.block_count() {
                self.error(
                    IrErrorKind::InvalidBlock,
                    format!("block {id} is outside the arena"),
                );
                continue;
            }
            let mut seen: Vec<ValueId> = Vec::new();
            for (index, param) in block.params().iter().enumerate() {
                if seen.contains(param) {
                    self.error(
                        IrErrorKind::DuplicateDefinition,
                        format!("{id} repeats parameter {param}"),
                    );
                } else {
                    seen.push(*param);
                }
                match self.function.value(*param) {
                    None => self.error(
                        IrErrorKind::InvalidValue,
                        format!("{id} parameter {index} is not a value"),
                    ),
                    Some(value) => match value.def() {
                        ValueDef::BlockParam {
                            block: owner,
                            index: slot,
                        } => {
                            if owner != id || slot as usize != index {
                                self.error(
                                    IrErrorKind::DuplicateDefinition,
                                    format!(
                                        "{id} parameter {index} claims to be parameter {slot} of {owner}"
                                    ),
                                );
                            }
                        }
                        _ => self.error(
                            IrErrorKind::InvalidValue,
                            format!("{id} parameter {param} is not defined as a block parameter"),
                        ),
                    },
                }
            }
            if block.terminator().is_none() {
                self.error(
                    IrErrorKind::MissingTerminator,
                    format!("{id} has no terminator"),
                );
            }
            for (position, inst) in block.insts().iter().enumerate() {
                match self.locations.get(inst.index()) {
                    Some(Some((owner, index))) => {
                        if *owner != id || *index != position {
                            self.error(
                                IrErrorKind::DuplicateDefinition,
                                format!("{inst} is recorded at a different position"),
                            );
                        }
                    }
                    _ => self.error(
                        IrErrorKind::InvalidInst,
                        format!("{id} lists instruction {inst} without a unique location"),
                    ),
                }
            }
        }
        for index in 0..self.function.inst_count() {
            let id = InstId::from_raw(index as u32);
            if let Some(inst) = self.function.inst(id)
                && !inst.is_removed()
                && self.locations.get(index).copied() == Some(None)
            {
                self.error(
                    IrErrorKind::InvalidInst,
                    format!("instruction {id} is not attached to any block"),
                );
            }
        }
    }

    fn check_values(&mut self) {
        for index in 0..self.function.value_count() {
            let id = ValueId::from_raw(index as u32);
            let Some(def) = self.function.value(id).map(|value| value.def()) else {
                continue;
            };
            match def {
                ValueDef::Inst(inst) => {
                    let Some(live) = self.function.inst(inst) else {
                        self.error(
                            IrErrorKind::InvalidInst,
                            format!("{id} is defined by missing instruction {inst}"),
                        );
                        continue;
                    };
                    if live.result() != Some(id) {
                        self.error(
                            IrErrorKind::DuplicateDefinition,
                            format!("{id} is not the result of {inst}"),
                        );
                    }
                    if self.locations.get(inst.index()).copied() == Some(None) {
                        self.error(
                            IrErrorKind::InvalidInst,
                            format!("{id} is defined by unattached instruction {inst}"),
                        );
                    }
                }
                ValueDef::BlockParam { block, index: slot } => {
                    let Some(params) = self.function.block_params(block) else {
                        self.error(
                            IrErrorKind::InvalidBlock,
                            format!("{id} is a parameter of missing block {block}"),
                        );
                        continue;
                    };
                    if params.get(slot as usize) != Some(&id) {
                        self.error(
                            IrErrorKind::DuplicateDefinition,
                            format!("{id} is not parameter {slot} of {block}"),
                        );
                    }
                }
                ValueDef::Dead => {
                    if self.uses.count(id) != 0 {
                        self.error(
                            IrErrorKind::DeadValue,
                            format!("{id} is dead but still used"),
                        );
                    }
                }
            }
        }
    }

    fn check_maps_structural(&mut self) {
        for index in 0..self.function.state_map_count() {
            let id = StateMapId::from_raw(index as u32);
            let entries = self
                .function
                .state_map(id)
                .map(|map| map.entries().to_vec())
                .unwrap_or_default();
            self.check_map_entries_structural(&entries, "state map");
        }
        for index in 0..self.function.recovery_map_count() {
            let id = RecoveryMapId::from_raw(index as u32);
            let entries = self
                .function
                .recovery_map(id)
                .map(|map| map.entries().to_vec())
                .unwrap_or_default();
            self.check_map_entries_structural(&entries, "recovery map");
        }
    }

    fn check_map_entries_structural(&mut self, entries: &[crate::ir::StateEntry], label: &str) {
        let mut seen: Vec<StateKey> = Vec::new();
        for (index, entry) in entries.iter().enumerate() {
            if !entry.key.is_valid() {
                self.error(
                    IrErrorKind::InvalidStateKey,
                    format!("{label} entry {index} has an invalid key"),
                );
                continue;
            }
            if seen.contains(&entry.key) {
                self.error(
                    IrErrorKind::DuplicateStateEntry,
                    format!("{label} entry {index} repeats {}", entry.key.name()),
                );
            } else {
                seen.push(entry.key);
            }
            if let StateLocation::Value(value) = entry.location {
                let ty = self.function.value_type(value);
                match ty {
                    None => self.error(
                        IrErrorKind::UndefinedValue,
                        format!("{label} entry {index} names missing value {value}"),
                    ),
                    Some(ty) => {
                        if !self.function.state_key_accepts(entry.key, ty) {
                            self.error(
                                IrErrorKind::TypeMismatch,
                                format!(
                                    "{label} entry {index} maps {} to value {value} of type {ty}",
                                    entry.key.name()
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    fn check_insts(&mut self) {
        let ids: Vec<BlockId> = self
            .function
            .blocks()
            .iter()
            .map(|block| block.id())
            .collect();
        for block_id in ids {
            let insts: Vec<InstId> = self
                .function
                .insts(block_id)
                .map(|list| list.to_vec())
                .unwrap_or_default();
            for (position, inst_id) in insts.iter().enumerate() {
                if self.full() {
                    return;
                }
                let Some((kind, result)) = self
                    .function
                    .inst(*inst_id)
                    .map(|inst| (inst.kind(), inst.result()))
                else {
                    continue;
                };
                if kind.result_required() != result.is_some() {
                    self.error(
                        IrErrorKind::ResultMismatch,
                        format!(
                            "{inst_id}: {} {} a result",
                            kind_name(kind),
                            if kind.result_required() {
                                "requires"
                            } else {
                                "must not have"
                            }
                        ),
                    );
                }
                let result_ty = result.and_then(|value| self.function.value_type(value));
                self.check_kind(kind, result_ty, block_id, position);
                if let Some(mem) = kind.memory_attrs() {
                    if kind.is_atomic() {
                        self.check_atomic_mem(&mem, result_ty, kind, block_id, position);
                    } else {
                        self.check_mem(&mem, result_ty, kind, block_id, position);
                    }
                }
            }
        }
    }

    fn check_kind(
        &mut self,
        kind: InstKind,
        result_ty: Option<Type>,
        block: BlockId,
        index: usize,
    ) {
        match kind {
            InstKind::Constant(constant) => {
                if let Some(ty) = result_ty {
                    if !constant.fits(ty) {
                        self.error(
                            IrErrorKind::InvalidConstant,
                            format!("constant does not fit {ty}"),
                        );
                    }
                    if ty.is_pred() {
                        let lanes = self
                            .function
                            .z_type()
                            .vector_bits()
                            .map(|bits| bits / ty.pred_esize().unwrap_or(8))
                            .unwrap_or(0);
                        if let Some(mask) = constant.as_pred()
                            && lanes != 0
                            && lanes < 64
                            && (mask >> lanes) != 0
                        {
                            self.error(
                                IrErrorKind::InvalidConstant,
                                format!("predicate constant exceeds {lanes} lanes"),
                            );
                        }
                    }
                }
            }
            InstKind::Binary { lhs, rhs, .. } => {
                let ty = self.result_integer(result_ty, "binary");
                let lhs_ty = self.operand(lhs, block, index, "binary lhs");
                let rhs_ty = self.operand(rhs, block, index, "binary rhs");
                if let Some(ty) = ty {
                    self.expect_type(lhs_ty, ty, "binary lhs");
                    self.expect_type(rhs_ty, ty, "binary rhs");
                }
            }
            InstKind::Unary { operand, .. } => {
                let ty = self.result_integer(result_ty, "unary");
                let operand_ty = self.operand(operand, block, index, "unary operand");
                if let Some(ty) = ty {
                    self.expect_type(operand_ty, ty, "unary operand");
                }
            }
            InstKind::ReverseBytes { value, group } => {
                let ty = self.result_integer(result_ty, "byte reversal");
                let value_ty = self.operand(value, block, index, "byte reversal operand");
                if let Some(ty) = ty {
                    self.expect_type(value_ty, ty, "byte reversal operand");
                    if !matches!(group, 2 | 4 | 8) {
                        self.error(
                            IrErrorKind::TypeMismatch,
                            format!("byte reversal group {group} is not 2, 4 or 8 bytes"),
                        );
                    } else if let Some(bits) = ty.int_bits() {
                        let unit = u16::from(group) * 8;
                        if !bits.is_multiple_of(unit) {
                            self.error(
                                IrErrorKind::TypeMismatch,
                                format!(
                                    "byte reversal of {bits} bits is not a multiple of {group}-byte groups"
                                ),
                            );
                        }
                    }
                }
            }
            InstKind::Shift { value, amount, .. } | InstKind::Rotate { value, amount, .. } => {
                let ty = self.result_integer(result_ty, "shift/rotate");
                let value_ty = self.operand(value, block, index, "shift value");
                let amount_ty = self.operand(amount, block, index, "shift amount");
                if let Some(ty) = ty {
                    self.expect_type(value_ty, ty, "shift value");
                    self.expect_type(amount_ty, ty, "shift amount");
                }
            }
            InstKind::Compare { pred, lhs, rhs } => {
                if result_ty != Some(Type::I1) {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("compare result must be i1, got {result_ty:?}"),
                    );
                }
                let lhs_ty = self.operand(lhs, block, index, "compare lhs");
                let rhs_ty = self.operand(rhs, block, index, "compare rhs");
                match (lhs_ty, rhs_ty) {
                    (Some(a), Some(b)) if a == b => {
                        if a.int_bits().is_none() {
                            self.error(
                                IrErrorKind::TypeMismatch,
                                format!("compare operands must be integers, got {a}"),
                            );
                        } else if pred.is_signed() && !a.is_int() {
                            self.error(
                                IrErrorKind::TypeMismatch,
                                "signed compare on a non-integer type",
                            );
                        }
                    }
                    (Some(a), Some(b)) => self.error(
                        IrErrorKind::TypeMismatch,
                        format!("compare operands differ: {a} vs {b}"),
                    ),
                    _ => {}
                }
            }
            InstKind::Select {
                cond,
                then_value,
                else_value,
            } => {
                let cond_ty = self.operand(cond, block, index, "select condition");
                self.expect_type(cond_ty, Type::I1, "select condition");
                let then_ty = self.operand(then_value, block, index, "select then");
                let else_ty = self.operand(else_value, block, index, "select else");
                if let Some(ty) = result_ty {
                    self.expect_type(then_ty, ty, "select then");
                    self.expect_type(else_ty, ty, "select else");
                }
            }
            InstKind::Cast { op, value } => {
                let dst = self.result_integer(result_ty, "cast");
                let src = self.operand(value, block, index, "cast source");
                if let Some(src) = src
                    && src.int_bits().is_none()
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("cast source must be an integer, got {src}"),
                    );
                }
                if let Some(src) = src
                    && let (Some(src_bits), Some(dst_bits)) =
                        (src.int_bits(), dst.and_then(Type::int_bits))
                {
                    match op {
                        crate::ir::CastOp::Zext | crate::ir::CastOp::Sext => {
                            if dst_bits <= src_bits {
                                self.error(
                                    IrErrorKind::TypeMismatch,
                                    format!(
                                        "{} from i{src_bits} to i{dst_bits} must widen",
                                        op.name()
                                    ),
                                );
                            }
                        }
                        crate::ir::CastOp::Trunc => {
                            if dst_bits >= src_bits {
                                self.error(
                                    IrErrorKind::TypeMismatch,
                                    format!("trunc from i{src_bits} to i{dst_bits} must narrow"),
                                );
                            }
                        }
                    }
                }
            }
            InstKind::Bitcast { value } => {
                let src = self.operand(value, block, index, "bitcast source");
                let result = result_ty;
                if let (Some(src), Some(dst)) = (src, result) {
                    let scalar = |ty: Type| ty.is_int() || ty.is_vector() || ty.is_float();
                    let src_bits = src.bit_width().filter(|_| scalar(src));
                    let dst_bits = dst.bit_width().filter(|_| scalar(dst));
                    match (src_bits, dst_bits) {
                        (Some(a), Some(b)) if a == b => {}
                        (Some(a), Some(b)) => self.error(
                            IrErrorKind::TypeMismatch,
                            format!("bitcast width differs: {a} vs {b}"),
                        ),
                        _ => self.error(
                            IrErrorKind::TypeMismatch,
                            "bitcast requires integer, vector or floating-point types",
                        ),
                    }
                }
            }
            InstKind::Load { .. } => {
                if let Some(ty) = result_ty
                    && !(ty.is_int() || ty.is_vector())
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("load result must be an integer or vector, got {ty}"),
                    );
                }
            }
            InstKind::Store { .. } => {}
            InstKind::GetState { key } => {
                if !key.is_valid() {
                    self.error(IrErrorKind::InvalidStateKey, "GetState has an invalid key");
                    return;
                }
                if let Some(canonical) = self.function.state_key_type(key)
                    && result_ty != Some(canonical)
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!(
                            "GetState {} must produce {canonical}, got {result_ty:?}",
                            key.name()
                        ),
                    );
                }
            }
            InstKind::SetState { key, value } => {
                if !key.is_valid() {
                    self.error(IrErrorKind::InvalidStateKey, "SetState has an invalid key");
                    return;
                }
                let value_ty = self.operand(value, block, index, "SetState value");
                if let Some(ty) = value_ty
                    && !self.function.state_key_accepts(key, ty)
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("SetState {} cannot store {ty}", key.name()),
                    );
                }
            }
            InstKind::NzcvFromBin {
                kind,
                op,
                lhs,
                rhs,
                carry_in,
            } => {
                if kind != op.flag_kind() {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!(
                            "NZCV producer carries <{kind}> but operation is {}",
                            op.name()
                        ),
                    );
                }
                if result_ty != Some(Type::nzcv(kind)) {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("NZCV producer result must be nzcv<{kind}>, got {result_ty:?}"),
                    );
                }
                let lhs_ty = self.operand(lhs, block, index, "NZCV lhs");
                let rhs_ty = self.operand(rhs, block, index, "NZCV rhs");
                if let Some(ty) = lhs_ty {
                    if ty.int_bits().is_none() {
                        self.error(
                            IrErrorKind::TypeMismatch,
                            format!("NZCV operands must be integers, got {ty}"),
                        );
                    }
                    self.expect_type(rhs_ty, ty, "NZCV rhs");
                }
                if let Some(carry) = carry_in {
                    let carry_ty = self.operand(carry, block, index, "NZCV carry input");
                    self.expect_type(carry_ty, Type::I1, "NZCV carry input");
                }
            }
            InstKind::NzcvFromLogic { value } => {
                if result_ty != Some(Type::nzcv(FlagKind::Logic)) {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!(
                            "logic NZCV producer result must be nzcv<logic>, got {result_ty:?}"
                        ),
                    );
                }
                let value_ty = self.operand(value, block, index, "NZCV logic value");
                if let Some(ty) = value_ty
                    && ty.int_bits().is_none()
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("logic NZCV operand must be an integer, got {ty}"),
                    );
                }
            }
            InstKind::NzcvTest { nzcv, .. } => {
                if result_ty != Some(Type::I1) {
                    self.error(IrErrorKind::TypeMismatch, "NZCV test result must be i1");
                }
                let nzcv_ty = self.operand(nzcv, block, index, "NZCV test input");
                if let Some(ty) = nzcv_ty
                    && !ty.is_nzcv()
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("NZCV test input must be nzcv, got {ty}"),
                    );
                }
            }
            InstKind::Cond { nzcv, .. } => {
                if result_ty != Some(Type::I1) {
                    self.error(IrErrorKind::TypeMismatch, "Cond result must be i1");
                }
                let nzcv_ty = self.operand(nzcv, block, index, "Cond input");
                if let Some(ty) = nzcv_ty
                    && !ty.is_nzcv()
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("Cond input must be nzcv, got {ty}"),
                    );
                }
            }
            InstKind::VectorBin {
                op, lane, lhs, rhs, ..
            } => {
                self.expect_type(result_ty, Type::I128, "vector binary result");
                let lhs_ty = self.operand(lhs, block, index, "vector binary lhs");
                let rhs_ty = self.operand(rhs, block, index, "vector binary rhs");
                self.expect_type(lhs_ty, Type::I128, "vector binary lhs");
                self.expect_type(rhs_ty, Type::I128, "vector binary rhs");
                // A64 encodes the multiply, minimum/maximum, absolute-difference and halving
                // forms only at 8-, 16- and 32-bit lanes, so a 64-bit lane operation is
                // malformed IR rather than an operation with no host form.
                if !op.supports_lane(lane) {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("{} does not exist at {} lanes", op.name(), lane.name()),
                    );
                }
            }
            InstKind::VectorReduce {
                op, lane, value, ..
            } => {
                if !op.supports_lane(lane) {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("{} does not exist at {} lanes", op.name(), lane.name()),
                    );
                }
                self.expect_type(result_ty, lane.int_type(), "vector reduce result");
                let value_ty = self.operand(value, block, index, "vector reduce input");
                self.expect_type(value_ty, Type::I128, "vector reduce input");
            }
            InstKind::VectorPairwise {
                op, lane, lhs, rhs, ..
            } => {
                self.expect_type(result_ty, Type::I128, "vector pairwise result");
                let lhs_ty = self.operand(lhs, block, index, "vector pairwise lhs");
                let rhs_ty = self.operand(rhs, block, index, "vector pairwise rhs");
                self.expect_type(lhs_ty, Type::I128, "vector pairwise lhs");
                self.expect_type(rhs_ty, Type::I128, "vector pairwise rhs");
                // A64 encodes no pairwise maximum or minimum at 64-bit lanes.
                if lane == VectorLane::D && op.is_extreme() {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        "a pairwise maximum or minimum needs 8-, 16- or 32-bit lanes",
                    );
                }
            }
            InstKind::VectorDup { lane, value, .. } => {
                self.expect_type(result_ty, Type::I128, "vector broadcast result");
                let value_ty = self.operand(value, block, index, "vector broadcast source");
                self.expect_type(
                    value_ty,
                    lane.int_type(),
                    "vector broadcast source (one lane)",
                );
            }
            InstKind::VectorCmpZero { value, .. } => {
                self.expect_type(result_ty, Type::I128, "vector zero-compare result");
                let value_ty = self.operand(value, block, index, "vector zero-compare input");
                self.expect_type(value_ty, Type::I128, "vector zero-compare input");
            }
            InstKind::VectorCmp { lhs, rhs, .. } => {
                self.expect_type(result_ty, Type::I128, "vector compare result");
                let lhs_ty = self.operand(lhs, block, index, "vector compare lhs");
                let rhs_ty = self.operand(rhs, block, index, "vector compare rhs");
                self.expect_type(lhs_ty, Type::I128, "vector compare lhs");
                self.expect_type(rhs_ty, Type::I128, "vector compare rhs");
            }
            InstKind::VectorMulLong { lane, lhs, rhs, .. } => {
                self.expect_type(result_ty, Type::I128, "vector multiply-long result");
                let lhs_ty = self.operand(lhs, block, index, "vector multiply-long lhs");
                let rhs_ty = self.operand(rhs, block, index, "vector multiply-long rhs");
                self.expect_type(lhs_ty, Type::I128, "vector multiply-long lhs");
                self.expect_type(rhs_ty, Type::I128, "vector multiply-long rhs");
                if lane == VectorLane::D {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        "a widening multiply needs 8-, 16- or 32-bit source lanes",
                    );
                }
            }
            InstKind::VectorTable {
                count,
                table,
                index: table_index,
                merge,
                ..
            } => {
                self.expect_type(result_ty, Type::I128, "vector table result");
                if !(1..=4).contains(&count) {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!("a table lookup needs 1..=4 registers, got {count}"),
                    );
                }
                for (slot, entry) in table.iter().enumerate() {
                    match entry {
                        Some(value) => {
                            let ty = self.operand(*value, block, index, "vector table register");
                            self.expect_type(ty, Type::I128, "vector table register");
                        }
                        None if slot < usize::from(count) => self.error(
                            IrErrorKind::InvalidConstant,
                            format!("table register {slot} is missing for count {count}"),
                        ),
                        None => {}
                    }
                }
                if let Some(extra) = table
                    .iter()
                    .enumerate()
                    .skip(usize::from(count))
                    .find(|(_, entry)| entry.is_some())
                {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!("table register {} is set beyond count {count}", extra.0),
                    );
                }
                let index_ty = self.operand(table_index, block, index, "vector table index");
                self.expect_type(index_ty, Type::I128, "vector table index");
                if let Some(merge) = merge {
                    let merge_ty = self.operand(merge, block, index, "vector table merge");
                    self.expect_type(merge_ty, Type::I128, "vector table merge");
                }
            }
            InstKind::VectorLaneExtract {
                lane,
                index: lane_index,
                value,
            } => {
                self.expect_type(
                    result_ty,
                    lane.int_type(),
                    "vector lane-extract result (one lane)",
                );
                let value_ty = self.operand(value, block, index, "vector lane-extract input");
                self.expect_type(value_ty, Type::I128, "vector lane-extract input");
                if u16::from(lane_index) >= lane.lanes() {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!(
                            "vector lane index {lane_index} is outside the {} {} lanes",
                            lane.lanes(),
                            lane.name()
                        ),
                    );
                }
            }
            InstKind::VectorLaneInsert {
                lane,
                index: lane_index,
                vector,
                value,
                ..
            } => {
                self.expect_type(result_ty, Type::I128, "vector lane-insert result");
                let vector_ty = self.operand(vector, block, index, "vector lane-insert container");
                self.expect_type(vector_ty, Type::I128, "vector lane-insert container");
                let value_ty = self.operand(value, block, index, "vector lane-insert value");
                self.expect_type(
                    value_ty,
                    lane.int_type(),
                    "vector lane-insert value (one lane)",
                );
                if u16::from(lane_index) >= lane.lanes() {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!(
                            "vector lane index {lane_index} is outside the {} {} lanes",
                            lane.lanes(),
                            lane.name()
                        ),
                    );
                }
            }
            InstKind::VectorExt { q, imm, lhs, rhs } => {
                self.expect_type(result_ty, Type::I128, "vector extend result");
                for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                    let ty = self.operand(value, block, index, "vector extend operand");
                    self.expect_type(ty, Type::I128, &format!("vector extend {what}"));
                }
                if imm > 15 {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!("vector extend offset {imm} is outside 0..=15"),
                    );
                }
                if !q && imm > 7 {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!("a 64-bit vector extend cannot use offset {imm}"),
                    );
                }
            }
            InstKind::VectorPermute { lhs, rhs, .. } => {
                self.expect_type(result_ty, Type::I128, "vector permute result");
                for (value, what) in [(lhs, "lhs"), (rhs, "rhs")] {
                    let ty = self.operand(value, block, index, "vector permute operand");
                    self.expect_type(ty, Type::I128, &format!("vector permute {what}"));
                }
            }
            InstKind::VectorShiftImm {
                op,
                lane,
                value,
                insert,
                amount,
                ..
            } => {
                self.expect_type(result_ty, Type::I128, "vector shift result");
                let value_ty = self.operand(value, block, index, "vector shift input");
                self.expect_type(value_ty, Type::I128, "vector shift input");
                match (op, insert) {
                    (VectorShiftOp::Sri, Some(insert)) => {
                        let insert_ty =
                            self.operand(insert, block, index, "vector shift destination");
                        self.expect_type(insert_ty, Type::I128, "vector shift destination");
                    }
                    (VectorShiftOp::Sri, None) => self.error(
                        IrErrorKind::TypeMismatch,
                        "SRI needs a destination container",
                    ),
                    (_, Some(_)) => self.error(
                        IrErrorKind::TypeMismatch,
                        "only SRI takes a destination container",
                    ),
                    (_, None) => {}
                }
                if amount > lane.bits() as u8 {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!(
                            "vector shift amount {amount} exceeds the {} lane width",
                            lane.bits()
                        ),
                    );
                }
            }
            InstKind::VectorShiftLong {
                lane,
                amount,
                value,
                ..
            } => {
                self.expect_type(result_ty, Type::I128, "vector widening shift result");
                let value_ty = self.operand(value, block, index, "vector widening shift input");
                self.expect_type(value_ty, Type::I128, "vector widening shift input");
                if lane == VectorLane::D {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        "a widening shift needs 8-, 16- or 32-bit source lanes",
                    );
                }
                if amount > lane.bits() as u8 {
                    self.error(
                        IrErrorKind::InvalidConstant,
                        format!(
                            "vector widening shift amount {amount} exceeds the {} source lane width",
                            lane.bits()
                        ),
                    );
                }
            }
            InstKind::VectorShiftReg { value, amount, .. } => {
                self.expect_type(result_ty, Type::I128, "vector register shift result");
                let value_ty = self.operand(value, block, index, "vector register shift input");
                self.expect_type(value_ty, Type::I128, "vector register shift input");
                let amount_ty = self.operand(amount, block, index, "vector register shift amount");
                self.expect_type(amount_ty, Type::I128, "vector register shift amount");
            }
            InstKind::VectorMulAdd {
                addend, lhs, rhs, ..
            } => {
                self.expect_type(result_ty, Type::I128, "vector multiply-add result");
                for (value, what) in [(addend, "addend"), (lhs, "lhs"), (rhs, "rhs")] {
                    let ty = self.operand(value, block, index, "vector multiply-add operand");
                    self.expect_type(ty, Type::I128, &format!("vector multiply-add {what}"));
                }
            }
            InstKind::FpUnary { op, value } => {
                let ty = self.result_float(result_ty, "floating-point unary");
                self.reject_bf16(ty, "a floating-point unary operation");
                let value_ty = self.operand(value, block, index, "floating-point unary operand");
                if let Some(ty) = ty {
                    self.expect_type(value_ty, ty, "floating-point unary operand");
                    self.check_half_unary(op, ty);
                }
            }
            InstKind::FpBinary { op, lhs, rhs } => {
                let ty = self.result_float(result_ty, "floating-point binary");
                self.reject_bf16(ty, "a floating-point binary operation");
                let lhs_ty = self.operand(lhs, block, index, "floating-point binary lhs");
                let rhs_ty = self.operand(rhs, block, index, "floating-point binary rhs");
                if let Some(ty) = ty {
                    self.expect_type(lhs_ty, ty, "floating-point binary lhs");
                    self.expect_type(rhs_ty, ty, "floating-point binary rhs");
                    self.check_half_binary(op, ty);
                }
            }
            InstKind::FpFma { a, b, c, .. } => {
                let ty = self.result_float(result_ty, "floating-point multiply-add");
                self.reject_half(ty, "a fused floating-point multiply-add");
                self.reject_bf16(ty, "a fused floating-point multiply-add");
                for (value, what) in [(a, "multiplicand"), (b, "multiplier"), (c, "addend")] {
                    let operand_ty = self.operand(value, block, index, "floating-point operand");
                    if let Some(ty) = ty {
                        self.expect_type(
                            operand_ty,
                            ty,
                            &format!("floating-point multiply-add {what}"),
                        );
                    }
                }
            }
            InstKind::FpCmp { lhs, rhs, .. } => {
                self.expect_type(result_ty, Type::I1, "floating-point compare result");
                let lhs_ty = self.operand(lhs, block, index, "floating-point compare lhs");
                let rhs_ty = self.operand(rhs, block, index, "floating-point compare rhs");
                if let Some(ty) = lhs_ty {
                    self.reject_bf16(Some(ty), "a floating-point compare");
                    if ty.is_float() {
                        self.expect_type(rhs_ty, ty, "floating-point compare rhs");
                    } else {
                        self.error(
                            IrErrorKind::TypeMismatch,
                            format!("floating-point compare operand is {ty}, not f16, f32 or f64"),
                        );
                    }
                }
            }
            InstKind::FpConvert { op, value } => {
                let value_ty = self.operand(value, block, index, "conversion operand");
                self.check_fp_convert(op, value_ty, result_ty);
            }
            InstKind::FpVectorUnary { op, lanes, value } => {
                let ty = self.result_fp_vector(result_ty, lanes, "packed floating-point unary");
                self.reject_bf16(ty, "a packed floating-point unary operation");
                let value_ty = self.operand(value, block, index, "packed unary operand");
                if let Some(ty) = ty {
                    self.expect_type(value_ty, ty, "packed unary operand");
                    self.check_half_vector_unary(op, ty);
                }
            }
            InstKind::FpVectorBinary {
                op,
                lanes,
                lhs,
                rhs,
            } => {
                let ty = self.result_fp_vector(result_ty, lanes, "packed floating-point binary");
                self.reject_bf16(ty, "a packed floating-point binary operation");
                let lhs_ty = self.operand(lhs, block, index, "packed binary lhs");
                let rhs_ty = self.operand(rhs, block, index, "packed binary rhs");
                if let Some(ty) = ty {
                    self.expect_type(lhs_ty, ty, "packed binary lhs");
                    self.expect_type(rhs_ty, ty, "packed binary rhs");
                    self.check_half_vector_binary(op, ty);
                }
            }
            InstKind::FpVectorFma { lanes, a, b, c, .. } => {
                let ty =
                    self.result_fp_vector(result_ty, lanes, "packed floating-point multiply-add");
                self.reject_half(ty, "a packed fused floating-point multiply-add");
                self.reject_bf16(ty, "a packed fused floating-point multiply-add");
                for (value, what) in [(a, "multiplicand"), (b, "multiplier"), (c, "addend")] {
                    let operand_ty =
                        self.operand(value, block, index, "packed multiply-add operand");
                    if let Some(ty) = ty {
                        self.expect_type(operand_ty, ty, &format!("packed multiply-add {what}"));
                    }
                }
            }
            InstKind::FpVectorCmp {
                lanes, lhs, rhs, ..
            } => {
                let lhs_ty = self.operand(lhs, block, index, "packed compare lhs");
                let rhs_ty = self.operand(rhs, block, index, "packed compare rhs");
                if let Some(lhs_ty) = lhs_ty {
                    self.reject_bf16(Some(lhs_ty), "a packed floating-point compare");
                    if !lhs_ty.is_fp_vector() {
                        self.error(
                            IrErrorKind::TypeMismatch,
                            format!(
                                "packed compare operand is {lhs_ty}, not a floating-point vector"
                            ),
                        );
                    } else {
                        self.expect_type(rhs_ty, lhs_ty, "packed compare rhs");
                        self.reject_half(Some(lhs_ty), "a packed floating-point compare");
                        if !lhs_ty.accepts_fp_lanes(lanes) {
                            self.error(
                                IrErrorKind::InvalidConstant,
                                format!(
                                    "packed compare lane count {lanes} is not valid for {lhs_ty}"
                                ),
                            );
                        }
                        let expected = lhs_ty.fp_cmp_result();
                        if let Some(expected) = expected {
                            self.expect_type(result_ty, expected, "packed compare result");
                        }
                    }
                }
            }
            InstKind::FpVectorConvert { op, lanes, value } => {
                let value_ty = self.operand(value, block, index, "packed conversion operand");
                self.check_fp_vector_convert(op, lanes, value_ty, result_ty);
            }
            InstKind::FpVectorFixedConvert {
                op,
                fbits,
                lanes,
                value,
            } => {
                let value_ty = self.operand(value, block, index, "fixed-point conversion operand");
                self.check_fp_vector_convert(op, lanes, value_ty, result_ty);
                let width = |ty: Option<Type>| {
                    ty.and_then(|ty| {
                        ty.int_bits()
                            .or_else(|| ty.float_bits())
                            .or_else(|| ty.lane().map(|lane| lane.bits()))
                    })
                };
                let width = width(value_ty).or_else(|| width(result_ty));
                if fbits == 0 || width.is_none_or(|width| u16::from(fbits) > width) {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("fixed-point conversion fraction {fbits} is out of range"),
                    );
                }
            }
            InstKind::NzcvFromBits { n, z, c, v } => {
                self.expect_type(result_ty, Type::nzcv_unknown(), "flag assembly result");
                for (value, what) in [(n, "n"), (z, "z"), (c, "c"), (v, "v")] {
                    let ty = self.operand(value, block, index, "flag assembly operand");
                    self.expect_type(ty, Type::I1, &format!("flag assembly {what}"));
                }
            }
            // Atomics and exclusives are checked with their memory attributes in
            // `check_atomic_mem`; their operand shape depends on the operation and access size.
            InstKind::AtomicRmw { .. }
            | InstKind::ExclusiveLoad { .. }
            | InstKind::ExclusiveStore { .. } => {}
        }
    }

    /// Errors when `ty` is a BFloat16 scalar or a vector with BFloat16 lanes.
    ///
    /// BFloat16 exists only as a conversion endpoint in the IR; every arithmetic, compare and
    /// fused form is a binary16/binary32/binary64 operation and must not accept it.
    fn reject_bf16(&mut self, ty: Option<Type>, what: &str) {
        if ty.is_some_and(is_bf16_type) {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{what} has no BFloat16 form"),
            );
        }
    }

    /// Errors when `ty` is a binary16 scalar or a vector with binary16 lanes.
    fn reject_half(&mut self, ty: Option<Type>, what: &str) {
        if ty.is_some_and(is_half_type) {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{what} has no binary16 form"),
            );
        }
    }

    fn check_half_unary(&mut self, op: crate::ir::FpUnaryOp, ty: Type) {
        if is_half_type(ty) && !op.supports_half_scalar() {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{} has no scalar binary16 form", op.name()),
            );
        }
    }

    fn check_half_binary(&mut self, op: crate::ir::FpBinaryOp, ty: Type) {
        if is_half_type(ty) && !op.supports_half_scalar() {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{} has no scalar binary16 form", op.name()),
            );
        }
    }

    fn check_half_vector_unary(&mut self, op: crate::ir::FpUnaryOp, ty: Type) {
        // The packed forms only exist for the operations a packed lowering implements; the
        // lifter decomposes the rest (rounding, min/max, compares, conversions) lane by lane.
        if is_half_type(ty) && !op.supports_half() {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{} has no packed binary16 form", op.name()),
            );
        }
    }

    fn check_half_vector_binary(&mut self, op: crate::ir::FpBinaryOp, ty: Type) {
        if is_half_type(ty) && !op.supports_half() {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{} has no packed binary16 form", op.name()),
            );
        }
    }

    fn result_integer(&mut self, result_ty: Option<Type>, what: &str) -> Option<Type> {
        match result_ty {
            Some(ty) => {
                if ty.int_bits().is_none() {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("{what} result must be an integer, got {ty}"),
                    );
                    None
                } else {
                    Some(ty)
                }
            }
            None => None,
        }
    }

    fn result_float(&mut self, result_ty: Option<Type>, what: &str) -> Option<Type> {
        match result_ty {
            Some(ty) => {
                if ty.is_float() {
                    Some(ty)
                } else {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("{what} result must be f32 or f64, got {ty}"),
                    );
                    None
                }
            }
            None => None,
        }
    }

    /// The result type of a packed floating-point operation, checked to be a floating-point
    /// vector whose lane format supports `lanes` active lanes.
    fn result_fp_vector(&mut self, result_ty: Option<Type>, lanes: u8, what: &str) -> Option<Type> {
        let ty = result_ty?;
        if !ty.is_fp_vector() {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{what} result must be a floating-point vector, got {ty}"),
            );
            return None;
        }
        if !ty.accepts_fp_lanes(lanes) {
            self.error(
                IrErrorKind::InvalidConstant,
                format!("{what} lane count {lanes} is not valid for {ty}"),
            );
            return None;
        }
        Some(ty)
    }

    /// Checks a packed conversion's type pair and its lane count.
    ///
    /// The integer and floating-point sides always have the same lane count, and the
    /// `Widen`/`Narrow` pair has the same count on both sides, so one `lanes` value states the
    /// whole shape. It is validated against the floating-point side.
    fn check_fp_vector_convert(
        &mut self,
        op: crate::ir::FpConvertOp,
        lanes: u8,
        src: Option<Type>,
        dst: Option<Type>,
    ) {
        use crate::ir::FpConvertOp::*;
        let (Some(src), Some(dst)) = (src, dst) else {
            return;
        };
        let valid = |ty: Type| ty.is_fp_vector() && ty.accepts_fp_lanes(lanes);
        let ok = match op {
            SCvtf | UCvtf => {
                ((src == Type::V128_I32 && dst == Type::V128_F32)
                    || (src == Type::V128_I64 && dst == Type::V128_F64))
                    && valid(dst)
            }
            WidenHalf => src == Type::V128_F16 && dst == Type::V128_F32 && valid(src) && valid(dst),
            NarrowHalf => {
                src == Type::V128_F32 && dst == Type::V128_F16 && valid(src) && valid(dst)
            }
            // BFCVTN/BFCVTN2 convert exactly four binary32 lanes. `lanes` counts the source
            // lanes; the Q = 1 destination merge is selected by the lifter, not by the IR op.
            NarrowBf16 => {
                lanes == 4 && src == Type::V128_F32 && dst == Type::V128_BF16 && valid(dst)
            }
            WidenBf16 => {
                lanes == 4 && src == Type::V128_BF16 && dst == Type::V128_F32 && valid(dst)
            }
            FCvtzs | FCvtzu => {
                ((src == Type::V128_F32 && dst == Type::V128_I32)
                    || (src == Type::V128_F64 && dst == Type::V128_I64))
                    && valid(src)
            }
            Widen => src == Type::V128_F32 && dst == Type::V128_F64 && valid(src) && valid(dst),
            Narrow | NarrowOdd => {
                src == Type::V128_F64 && dst == Type::V128_F32 && valid(src) && valid(dst)
            }
        };
        if !ok {
            self.error(
                IrErrorKind::TypeMismatch,
                format!(
                    "packed conversion {} with {lanes} lane(s) does not accept {src} -> {dst}",
                    op.name()
                ),
            );
        }
    }

    fn check_fp_convert(
        &mut self,
        op: crate::ir::FpConvertOp,
        src: Option<Type>,
        dst: Option<Type>,
    ) {
        use crate::ir::FpConvertOp::*;
        let (Some(src), Some(dst)) = (src, dst) else {
            return;
        };
        let ok = match op {
            SCvtf | UCvtf => {
                matches!(src.int_bits(), Some(32 | 64)) && matches!(dst.float_bits(), Some(32 | 64))
            }
            FCvtzs | FCvtzu => {
                matches!(src.float_bits(), Some(32 | 64)) && matches!(dst.int_bits(), Some(32 | 64))
            }
            Widen => src.float_bits() == Some(32) && dst.float_bits() == Some(64),
            Narrow => src.float_bits() == Some(64) && dst.float_bits() == Some(32),
            // FCVTXN narrows binary64 to binary32 with round-to-odd, in both its scalar and
            // packed forms.
            NarrowOdd => src.float_bits() == Some(64) && dst.float_bits() == Some(32),
            WidenHalf => src.is_f16() && dst.float_bits() == Some(32),
            NarrowHalf => src.float_bits() == Some(32) && dst.is_f16(),
            NarrowBf16 => src.float_bits() == Some(32) && dst.is_bf16(),
            WidenBf16 => src.is_bf16() && dst.float_bits() == Some(32),
        };
        if !ok {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("conversion {} does not accept {src} -> {dst}", op.name()),
            );
        }
    }

    fn operand(
        &mut self,
        value: ValueId,
        block: BlockId,
        index: usize,
        what: &str,
    ) -> Option<Type> {
        self.check_use(value, block, index, what);
        self.function.value_type(value)
    }

    fn check_use(&mut self, value: ValueId, block: BlockId, index: usize, what: &str) {
        let Some(def) = self.function.value_def(value) else {
            self.error(
                IrErrorKind::UndefinedValue,
                format!("{what} uses undefined value {value}"),
            );
            return;
        };
        if def == ValueDef::Dead {
            self.error(
                IrErrorKind::DeadValue,
                format!("{what} uses dead value {value}"),
            );
            return;
        }
        if !self.dom.is_reachable(block) {
            return;
        }
        match def {
            ValueDef::BlockParam {
                block: def_block, ..
            } => {
                if !self.dom.dominates(def_block, block) {
                    self.error(
                        IrErrorKind::NotDominated,
                        format!(
                            "{what} uses parameter {value} of {def_block} outside its dominance"
                        ),
                    );
                }
            }
            ValueDef::Inst(inst) => match self.locations.get(inst.index()) {
                Some(Some((def_block, def_index))) => {
                    if !self.dom.dominates(*def_block, block) {
                        self.error(
                            IrErrorKind::NotDominated,
                            format!(
                                "{what} uses {value} defined in {def_block}, which does not dominate {block}"
                            ),
                        );
                    } else if *def_block == block && *def_index >= index {
                        self.error(
                            IrErrorKind::NotDominated,
                            format!(
                                "{what} uses {value} before its definition at position {def_index}"
                            ),
                        );
                    }
                }
                _ => self.error(
                    IrErrorKind::InvalidInst,
                    format!("{what} uses {value}, whose definition is not attached"),
                ),
            },
            ValueDef::Dead => {}
        }
    }

    fn expect_type(&mut self, actual: Option<Type>, expected: Type, what: &str) {
        if let Some(actual) = actual
            && actual != expected
        {
            self.error(
                IrErrorKind::TypeMismatch,
                format!("{what} has type {actual}, expected {expected}"),
            );
        }
    }

    fn check_mem(
        &mut self,
        mem: &MemAttrs,
        result_ty: Option<Type>,
        kind: InstKind,
        block: BlockId,
        index: usize,
    ) {
        if !MemAttrs::valid_size(mem.size) {
            self.error(
                IrErrorKind::InvalidMemoryAccess,
                format!("invalid access size {}", mem.size),
            );
            return;
        }
        if let Some(align) = mem.align
            && (!align.is_power_of_two() || align > mem.size)
        {
            self.error(
                IrErrorKind::InvalidMemoryAccess,
                format!("invalid alignment {align} for size {}", mem.size),
            );
        }
        let bits = u16::from(mem.size) * 8;
        let is_load = matches!(kind, InstKind::Load { .. });
        if !is_load && mem.signed {
            self.error(IrErrorKind::InvalidMemoryAccess, "stores cannot be signed");
        }
        let value_ty = if is_load {
            result_ty
        } else if let InstKind::Store { value, .. } = kind {
            self.operand(value, block, index, "store value")
        } else {
            result_ty
        };
        if let Some(ty) = value_ty {
            if ty.is_vector() {
                if mem.signed {
                    self.error(
                        IrErrorKind::InvalidMemoryAccess,
                        "vector loads cannot be signed",
                    );
                }
                let width = ty.vector_bits().unwrap_or(0);
                if is_load {
                    if width < bits {
                        self.error(
                            IrErrorKind::TypeMismatch,
                            format!("vector load of {bits} bits into {ty}"),
                        );
                    }
                } else if width < bits {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("vector store of {bits} bits from {ty}"),
                    );
                }
            } else if let Some(width) = ty.int_bits() {
                if is_load {
                    if width < bits {
                        self.error(
                            IrErrorKind::TypeMismatch,
                            format!("load of {bits} bits into {ty}"),
                        );
                    }
                } else if width != bits {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("store of {bits} bits from {ty}"),
                    );
                }
            } else {
                self.error(
                    IrErrorKind::TypeMismatch,
                    format!("memory result must be an integer or vector, got {ty}"),
                );
            }
        } else if is_load {
            self.error(IrErrorKind::ResultMismatch, "load must produce a result");
        }
        match kind {
            InstKind::Load { addr, .. } | InstKind::Store { addr, .. } => {
                let addr_ty = self.operand(addr, block, index, "memory address");
                self.expect_type(addr_ty, Type::I64, "memory address");
            }
            _ => {}
        }
        self.check_recovery_map(mem.recovery, block, index);
    }

    /// Checks an atomic or exclusive memory operation.
    ///
    /// These share the address and recovery-map rules of ordinary loads/stores but have their
    /// own operand and result shapes: an ordinary RMW is `i64 -> i64`, CASP is
    /// `i128 -> i128`, a load-exclusive is `i64`, and a store-exclusive takes `i64` and
    /// produces the `i32` status. Any acquire/release order is valid because the IR only
    /// promises the single-threaded guest model.
    fn check_atomic_mem(
        &mut self,
        mem: &MemAttrs,
        result_ty: Option<Type>,
        kind: InstKind,
        block: BlockId,
        index: usize,
    ) {
        if !matches!(mem.size, 1 | 2 | 4 | 8) {
            self.error(
                IrErrorKind::InvalidMemoryAccess,
                format!("invalid atomic access size {}", mem.size),
            );
            return;
        }
        if mem.signed {
            self.error(
                IrErrorKind::InvalidMemoryAccess,
                "atomic accesses cannot be signed",
            );
        }
        if let Some(align) = mem.align
            && (!align.is_power_of_two() || align > mem.size)
        {
            self.error(
                IrErrorKind::InvalidMemoryAccess,
                format!("invalid alignment {align} for size {}", mem.size),
            );
        }
        match kind {
            InstKind::AtomicRmw {
                op,
                addr,
                operand,
                operand2,
                ..
            } => {
                let addr_ty = self.operand(addr, block, index, "atomic address");
                self.expect_type(addr_ty, Type::I64, "atomic address");
                if op.is_pair() {
                    if !matches!(mem.size, 4 | 8) {
                        self.error(
                            IrErrorKind::InvalidMemoryAccess,
                            format!("CASP element size {} (only 4 and 8 are valid)", mem.size),
                        );
                    }
                    self.expect_type(result_ty, Type::I128, "CASP result");
                    let expected_ty = self.operand(operand, block, index, "CASP expected pair");
                    self.expect_type(expected_ty, Type::I128, "CASP expected pair");
                    let Some(operand2) = operand2 else {
                        self.error(
                            IrErrorKind::InvalidInst,
                            "CASP needs the replacement pair operand",
                        );
                        self.check_recovery_map(mem.recovery, block, index);
                        return;
                    };
                    let new_ty = self.operand(operand2, block, index, "CASP replacement pair");
                    self.expect_type(new_ty, Type::I128, "CASP replacement pair");
                } else {
                    self.expect_type(result_ty, Type::I64, "atomic result");
                    let operand_ty = self.operand(operand, block, index, "atomic operand");
                    self.expect_type(operand_ty, Type::I64, "atomic operand");
                    if op.is_compare_swap() {
                        let Some(operand2) = operand2 else {
                            self.error(
                                IrErrorKind::InvalidInst,
                                "CAS needs the replacement value operand",
                            );
                            self.check_recovery_map(mem.recovery, block, index);
                            return;
                        };
                        let new_ty = self.operand(operand2, block, index, "CAS replacement");
                        self.expect_type(new_ty, Type::I64, "CAS replacement");
                    } else if operand2.is_some() {
                        self.error(
                            IrErrorKind::InvalidInst,
                            "only CAS/CASP carry a second operand",
                        );
                    }
                }
            }
            InstKind::ExclusiveLoad { addr, .. } => {
                let addr_ty = self.operand(addr, block, index, "exclusive address");
                self.expect_type(addr_ty, Type::I64, "exclusive address");
                self.expect_type(result_ty, Type::I64, "load-exclusive result");
            }
            InstKind::ExclusiveStore { addr, value, .. } => {
                let addr_ty = self.operand(addr, block, index, "exclusive address");
                self.expect_type(addr_ty, Type::I64, "exclusive address");
                let value_ty = self.operand(value, block, index, "store-exclusive value");
                self.expect_type(value_ty, Type::I64, "store-exclusive value");
                self.expect_type(result_ty, Type::I32, "store-exclusive status");
            }
            _ => {}
        }
        self.check_recovery_map(mem.recovery, block, index);
    }

    fn check_recovery_map(&mut self, id: RecoveryMapId, block: BlockId, index: usize) {
        let Some(map) = self.function.recovery_map(id) else {
            self.error(
                IrErrorKind::InvalidRecoveryMap,
                format!("memory operation names missing recovery map {id}"),
            );
            return;
        };
        let entries = map.entries().to_vec();
        let mut seen: Vec<StateKey> = Vec::new();
        for (position, entry) in entries.iter().enumerate() {
            if !entry.key.is_valid() {
                self.error(
                    IrErrorKind::InvalidStateKey,
                    format!("recovery map {id} entry {position} has an invalid key"),
                );
                continue;
            }
            if seen.contains(&entry.key) {
                self.error(
                    IrErrorKind::DuplicateStateEntry,
                    format!("recovery map {id} repeats {}", entry.key.name()),
                );
            } else {
                seen.push(entry.key);
            }
            if let StateLocation::Value(value) = entry.location {
                let ty = self.operand(value, block, index, "recovery map value");
                if let Some(ty) = ty
                    && !self.function.state_key_accepts(entry.key, ty)
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!("recovery map {id} maps {} to {ty}", entry.key.name()),
                    );
                }
            }
        }
    }

    fn check_terminators(&mut self) {
        let ids: Vec<BlockId> = self
            .function
            .blocks()
            .iter()
            .map(|block| block.id())
            .collect();
        for block_id in ids {
            let Some((use_index, term)) = self.function.block(block_id).and_then(|block| {
                block
                    .terminator()
                    .cloned()
                    .map(|term| (block.insts().len(), term))
            }) else {
                continue;
            };
            let state = term.state_map();
            self.check_state_map_use(state, block_id, use_index);
            match term {
                Terminator::Unreachable { .. } => {}
                Terminator::Br { target, args, .. } => {
                    self.check_branch_args(target, &args, block_id, use_index);
                }
                Terminator::CondBr {
                    cond,
                    then_block,
                    then_args,
                    else_block,
                    else_args,
                    ..
                } => {
                    let cond_ty = self.operand(cond, block_id, use_index, "branch condition");
                    self.expect_type(cond_ty, Type::I1, "branch condition");
                    self.check_branch_args(then_block, &then_args, block_id, use_index);
                    self.check_branch_args(else_block, &else_args, block_id, use_index);
                }
                Terminator::Ret { values, .. } => {
                    let expected = self.function.return_types().to_vec();
                    if values.len() != expected.len() {
                        self.error(
                            IrErrorKind::ArityMismatch,
                            format!(
                                "{block_id} returns {} value(s), expected {}",
                                values.len(),
                                expected.len()
                            ),
                        );
                    }
                    for (position, value) in values.iter().enumerate() {
                        let ty = self.operand(*value, block_id, use_index, "return value");
                        if let Some(expected) = expected.get(position).copied() {
                            self.expect_type(ty, expected, "return value");
                        }
                    }
                }
                Terminator::Call {
                    target,
                    args,
                    next,
                    next_args,
                    ..
                } => {
                    if let CallTarget::Indirect(value) = target {
                        let ty = self.operand(value, block_id, use_index, "indirect call target");
                        self.expect_type(ty, Type::I64, "indirect call target");
                    }
                    for arg in args {
                        let _ = self.operand(arg, block_id, use_index, "call argument");
                    }
                    self.check_branch_args(next, &next_args, block_id, use_index);
                }
            }
        }
    }

    fn check_branch_args(
        &mut self,
        target: BlockId,
        args: &[ValueId],
        block: BlockId,
        use_index: usize,
    ) {
        let Some(target_block) = self.function.block(target) else {
            self.error(
                IrErrorKind::InvalidBlock,
                format!("{block} branches to missing block {target}"),
            );
            return;
        };
        let params = target_block.params().to_vec();
        if args.len() != params.len() {
            self.error(
                IrErrorKind::ArityMismatch,
                format!(
                    "{block} passes {} argument(s) to {target}, which has {} parameter(s)",
                    args.len(),
                    params.len()
                ),
            );
        }
        for (position, arg) in args.iter().enumerate() {
            let ty = self.operand(*arg, block, use_index, "branch argument");
            if let Some(param) = params.get(position) {
                let param_ty = self.function.value_type(*param);
                if let Some(param_ty) = param_ty {
                    self.expect_type(ty, param_ty, "branch argument");
                }
            }
        }
    }

    fn check_state_map_use(&mut self, id: StateMapId, block: BlockId, use_index: usize) {
        let Some(map) = self.function.state_map(id) else {
            self.error(
                IrErrorKind::InvalidStateMap,
                format!("{block} names missing state map {id}"),
            );
            return;
        };
        let entries = map.entries().to_vec();
        let mut seen: Vec<StateKey> = Vec::new();
        for (position, entry) in entries.iter().enumerate() {
            if !entry.key.is_valid() {
                self.error(
                    IrErrorKind::InvalidStateKey,
                    format!("state map {id} entry {position} has an invalid key"),
                );
                continue;
            }
            if seen.contains(&entry.key) {
                self.error(
                    IrErrorKind::DuplicateStateEntry,
                    format!("state map {id} repeats {}", entry.key.name()),
                );
            } else {
                seen.push(entry.key);
            }
            if let StateLocation::Value(value) = entry.location {
                let ty = self.operand(value, block, use_index, "state map value");
                if let Some(ty) = ty
                    && !self.function.state_key_accepts(entry.key, ty)
                {
                    self.error(
                        IrErrorKind::TypeMismatch,
                        format!(
                            "state map {id} maps {} to value {value} of type {ty}",
                            entry.key.name()
                        ),
                    );
                }
            }
        }
        let live: LiveSet = *self.function.live_out();
        for key in live.iter() {
            if !entries.iter().any(|entry| entry.key == key) {
                self.error(
                    IrErrorKind::MissingLiveState,
                    format!(
                        "state map {id} at {block} does not name live {}",
                        key.name()
                    ),
                );
            }
        }
    }
}

fn kind_name(kind: InstKind) -> &'static str {
    match kind {
        InstKind::Constant(_) => "constant",
        InstKind::Binary { .. } => "binary",
        InstKind::Unary { .. } => "unary",
        InstKind::ReverseBytes { .. } => "reverse-bytes",
        InstKind::Shift { .. } => "shift",
        InstKind::Rotate { .. } => "rotate",
        InstKind::Compare { .. } => "compare",
        InstKind::Select { .. } => "select",
        InstKind::Cast { .. } => "cast",
        InstKind::Bitcast { .. } => "bitcast",
        InstKind::Load { .. } => "load",
        InstKind::Store { .. } => "store",
        InstKind::GetState { .. } => "get-state",
        InstKind::SetState { .. } => "set-state",
        InstKind::NzcvFromBin { .. } => "nzcv-from-bin",
        InstKind::NzcvFromLogic { .. } => "nzcv-from-logic",
        InstKind::NzcvTest { .. } => "nzcv-test",
        InstKind::Cond { .. } => "cond",
        InstKind::FpUnary { .. } => "floating-point unary",
        InstKind::FpBinary { .. } => "floating-point binary",
        InstKind::FpFma { .. } => "floating-point multiply-add",
        InstKind::FpCmp { .. } => "floating-point compare",
        InstKind::FpConvert { .. } => "floating-point conversion",
        InstKind::FpVectorUnary { .. } => "packed floating-point unary",
        InstKind::FpVectorBinary { .. } => "packed floating-point binary",
        InstKind::FpVectorFma { .. } => "packed floating-point multiply-add",
        InstKind::FpVectorCmp { .. } => "packed floating-point compare",
        InstKind::FpVectorConvert { .. } => "packed floating-point conversion",
        InstKind::FpVectorFixedConvert { .. } => "packed fixed-point conversion",
        InstKind::NzcvFromBits { .. } => "flag-assembly",
        InstKind::VectorBin { .. } => "vector-binary",
        InstKind::VectorReduce { .. } => "vector-reduce",
        InstKind::VectorPairwise { .. } => "vector-pairwise",
        InstKind::VectorDup { .. } => "vector-broadcast",
        InstKind::VectorCmpZero { .. } => "vector-zero-compare",
        InstKind::VectorTable { .. } => "vector-table",
        InstKind::VectorLaneExtract { .. } => "vector-lane-extract",
        InstKind::VectorLaneInsert { .. } => "vector-lane-insert",
        InstKind::VectorExt { .. } => "vector-extend",
        InstKind::VectorPermute { .. } => "vector-permute",
        InstKind::VectorShiftImm { .. } => "vector-shift",
        InstKind::VectorMulAdd { .. } => "vector-multiply-add",
        InstKind::VectorShiftLong { .. } => "vector-shift-long",
        InstKind::VectorShiftReg { .. } => "vector-shift-register",
        InstKind::VectorCmp { .. } => "vector-compare",
        InstKind::VectorMulLong { .. } => "vector-multiply-long",
        InstKind::AtomicRmw { .. } => "atomic-rmw",
        InstKind::ExclusiveLoad { .. } => "load-exclusive",
        InstKind::ExclusiveStore { .. } => "store-exclusive",
    }
}

fn push_error(
    errors: &mut Vec<IrError>,
    kind: IrErrorKind,
    message: impl Into<alloc::string::String>,
) {
    if errors.len() < MAX_ERRORS {
        errors.push(IrError::new(kind, message));
    }
}

impl Function {
    /// Verifies this function.
    pub fn verify(&self) -> Result<(), VerifyErrors> {
        verify(self)
    }
}
