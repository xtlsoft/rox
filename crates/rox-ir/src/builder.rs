//! The IR builder.
//!
//! The builder wraps `Function`'s validated mutation operations with type inference and with a
//! cursor (the current block). It never writes past a terminator: instructions are appended to the
//! block's instruction list, which is stored separately from the terminator, so "append" always
//! means "insert before the terminator" and the builder refuses to append to a block it has
//! already terminated.
//!
//! Dominance is the verifier's job, not the builder's: the builder accepts operand ids as given so
//! that SSA construction (one forward pass over a reducible region) and test fixtures can refer to
//! values that were created earlier. `Finishing` a builder and calling `Function::verify` is the
//! contract.

use alloc::string::String;
use alloc::vec::Vec;

use crate::constant::Constant;
use crate::error::{IrError, IrErrorKind, VerifyErrors};
use crate::id::{BlockId, InstId, RecoveryMapId, StateMapId, ValueId};
use crate::ir::{
    AtomicRmwOp, BinOp, CallTarget, CastOp, CmpPred, FlagBinOp, FlagField, FpBinaryOp, FpCmpPred,
    FpConvertOp, FpFmaOp, FpUnaryOp, Function, InstKind, LiveSet, MemAttrs, RecoveryMap, RotateOp,
    ShiftOp, StateEntry, StateKey, StateMap, Terminator, UnaryOp, VectorBinOp, VectorLane,
    VectorPairwiseOp, VectorPermuteOp, VectorReduceOp, VectorShiftOp,
};
use crate::ty::{CondCode, FlagKind, Type};

/// A function under construction.
#[derive(Clone, Debug)]
pub struct Builder {
    function: Function,
    current: Option<BlockId>,
}

impl Builder {
    /// Starts a function with an empty entry block and selects it.
    pub fn new(name: impl Into<String>, live_out: LiveSet, return_types: &[Type]) -> Self {
        let function = Function::new(name, live_out, return_types.to_vec());
        let current = Some(function.entry());
        Builder { function, current }
    }

    /// The function being built.
    pub const fn function(&self) -> &Function {
        &self.function
    }

    /// The current insertion block.
    pub const fn current_block(&self) -> Option<BlockId> {
        self.current
    }

    /// Replaces the current insertion block.
    pub fn switch_to(&mut self, block: BlockId) -> Result<(), IrError> {
        if self.function.block(block).is_none() {
            return Err(IrError::new(
                IrErrorKind::InvalidBlock,
                alloc::format!("{block} does not exist"),
            ));
        }
        self.current = Some(block);
        Ok(())
    }

    /// Creates a block with the given parameter types. It does not change the current block.
    pub fn create_block(&mut self, params: &[Type]) -> BlockId {
        self.function.add_block(params)
    }

    /// Adds a parameter to the current block.
    pub fn add_param(&mut self, ty: Type) -> Result<ValueId, IrError> {
        let block = self.require_current()?;
        self.function.add_block_param(block, ty)
    }

    /// The entry block.
    pub const fn entry(&self) -> BlockId {
        self.function.entry()
    }

    /// Returns the built function without verifying it.
    pub fn finish(self) -> Function {
        self.function
    }

    /// Returns the built function after verifying it.
    pub fn finish_verified(self) -> Result<Function, VerifyErrors> {
        let function = self.finish();
        function.verify()?;
        Ok(function)
    }

    fn require_current(&self) -> Result<BlockId, IrError> {
        self.current
            .ok_or_else(|| IrError::new(IrErrorKind::InvalidBlock, "builder has no current block"))
    }

    fn append(&mut self, kind: InstKind, result_ty: Option<Type>) -> Result<InstId, IrError> {
        let block = self.require_current()?;
        if self.function.terminator(block).is_some() {
            return Err(IrError::new(
                IrErrorKind::BlockTerminated,
                alloc::format!("cannot append to terminated block {block}"),
            ));
        }
        self.function.append_inst(block, kind, result_ty)
    }

    /// Inserts an instruction before `before` in `block`.
    ///
    /// This is the dominance-friendly insertion primitive for passes and for SSA construction:
    /// the caller is responsible for ensuring the operands dominate the insertion point, and the
    /// verifier checks it afterwards.
    pub fn insert_before(
        &mut self,
        block: BlockId,
        before: InstId,
        kind: InstKind,
        result_ty: Option<Type>,
    ) -> Result<InstId, IrError> {
        let position = self
            .function
            .insts(block)
            .and_then(|insts| insts.iter().position(|candidate| *candidate == before))
            .ok_or_else(|| {
                IrError::new(
                    IrErrorKind::InvalidInst,
                    alloc::format!("{before} is not in {block}"),
                )
            })?;
        self.function.insert_inst(block, position, kind, result_ty)
    }

    /// A constant value.
    pub fn constant(&mut self, ty: Type, value: Constant) -> Result<ValueId, IrError> {
        let Some(value) = value.canonicalize(ty) else {
            return Err(IrError::new(
                IrErrorKind::InvalidConstant,
                alloc::format!("constant {value:?} does not fit {ty}"),
            ));
        };
        let inst = self.append(InstKind::Constant(value), Some(ty))?;
        self.function.inst_result(inst).ok_or_else(|| {
            IrError::new(
                IrErrorKind::ResultMismatch,
                "constant did not produce a result",
            )
        })
    }

    /// An integer constant, masked to `ty`.
    pub fn constant_int(&mut self, ty: Type, value: u128) -> Result<ValueId, IrError> {
        self.constant(ty, Constant::Int(value))
    }

    /// Appends an instruction with result type `result_ty` and returns its result.
    pub fn append_value(&mut self, kind: InstKind, result_ty: Type) -> Result<ValueId, IrError> {
        let inst = self.append(kind, Some(result_ty))?;
        self.function.inst_result(inst).ok_or_else(|| {
            IrError::new(
                IrErrorKind::ResultMismatch,
                "instruction did not produce a result",
            )
        })
    }

    /// Appends an effectful instruction with no result.
    pub fn append_effect(&mut self, kind: InstKind) -> Result<InstId, IrError> {
        self.append(kind, None)
    }

    /// Binary integer operation; the result type is the left operand's type.
    pub fn binary(&mut self, op: BinOp, lhs: ValueId, rhs: ValueId) -> Result<ValueId, IrError> {
        let ty = self.operand_type(lhs)?;
        self.append_value(InstKind::Binary { op, lhs, rhs }, ty)
    }

    /// Unary integer operation; the result type is the operand's type.
    ///
    /// This covers `Not`, `Neg`, `Clz` and `Rbit`. `Clz(0)` is the operand width and `Rbit`
    /// reverses the bits of the whole type width.
    pub fn unary(&mut self, op: UnaryOp, operand: ValueId) -> Result<ValueId, IrError> {
        let ty = self.operand_type(operand)?;
        self.append_value(InstKind::Unary { op, operand }, ty)
    }

    /// Byte reversal within `group`-byte chunks; the result type is the operand's type.
    ///
    /// `group` must be 2, 4 or 8 and the operand width must be a whole multiple of `group * 8`
    /// bits; the verifier rejects anything else.
    pub fn reverse_bytes(&mut self, value: ValueId, group: u8) -> Result<ValueId, IrError> {
        let ty = self.operand_type(value)?;
        self.append_value(InstKind::ReverseBytes { value, group }, ty)
    }

    /// High half of the exact `2 * width`-bit product; the result type is the operands' type.
    ///
    /// `signed` selects SMULH rather than UMULH semantics.
    pub fn mul_high(
        &mut self,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        let op = if signed {
            BinOp::SMulHigh
        } else {
            BinOp::UMulHigh
        };
        self.binary(op, lhs, rhs)
    }

    /// Lane-wise 128-bit vector binary operation; both operands and the result are `i128`.
    ///
    /// `q` is the A64 `Q` bit: with `false` the operation covers the low 64 bits and the high 64
    /// bits of the result are zero.
    pub fn vector_bin(
        &mut self,
        op: VectorBinOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorBin {
                op,
                lane,
                q,
                lhs,
                rhs,
            },
            Type::I128,
        )
    }

    /// Reduce every live lane of a 128-bit container to one scalar lane (A64 `ADDV`/`SMAXV`).
    ///
    /// The result is exactly one lane wide, i.e. [crate::ir::VectorLane::int_type] for `lane`;
    /// the architectural V-register write is that value zero-extended into 128 bits.
    /// `q = false` reduces the low 64 bits of the container only.
    pub fn vector_reduce(
        &mut self,
        op: VectorReduceOp,
        lane: VectorLane,
        q: bool,
        value: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorReduce { op, lane, q, value },
            lane.int_type(),
        )
    }

    /// Pairwise (horizontal) lane operation; both operands and the result are `i128`.
    ///
    /// The low half of the result is `op` over adjacent lane pairs of `lhs`, the high half over
    /// adjacent lane pairs of `rhs`; `q = false` restricts the sources to their low 64 bits and
    /// zeroes the high 64 bits of the result.
    pub fn vector_pairwise(
        &mut self,
        op: VectorPairwiseOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorPairwise {
                op,
                lane,
                q,
                lhs,
                rhs,
            },
            Type::I128,
        )
    }

    /// Broadcast a scalar into every lane of a 128-bit result (A64 `DUP (general)`).
    pub fn vector_dup(
        &mut self,
        lane: VectorLane,
        q: bool,
        value: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(InstKind::VectorDup { lane, q, value }, Type::I128)
    }

    /// Lane-wise compare of a 128-bit container against zero (A64 `CMEQ #0` and friends).
    pub fn vector_cmp_zero(
        &mut self,
        pred: CmpPred,
        lane: VectorLane,
        q: bool,
        value: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorCmpZero {
                pred,
                lane,
                q,
                value,
            },
            Type::I128,
        )
    }

    /// Lane-wise compare of two containers; the result is a 128-bit mask container (A64
    /// `CMEQ`/`CMGT`/`CMGE`/`CMHI`/`CMHS`).
    pub fn vector_cmp(
        &mut self,
        pred: CmpPred,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorCmp {
                pred,
                lane,
                q,
                lhs,
                rhs,
            },
            Type::I128,
        )
    }

    /// Widening lane-wise multiply, low or high source half (A64 `SMULL`/`SMULL2`).
    pub fn vector_mul_long(
        &mut self,
        lane: VectorLane,
        high: bool,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorMulLong {
                lane,
                high,
                signed,
                lhs,
                rhs,
            },
            Type::I128,
        )
    }

    /// Table lookup over one to four consecutive containers (A64 `TBL`/`TBX`).
    ///
    /// `table` names the registers in order and `count` says how many of its entries are used
    /// (the rest must be `None`). `merge` is the `TBX` destination container and `None` for
    /// `TBL`, whose out-of-range bytes read as zero.
    pub fn vector_table(
        &mut self,
        q: bool,
        count: u8,
        table: [Option<ValueId>; 4],
        index: ValueId,
        merge: Option<ValueId>,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorTable {
                q,
                count,
                table,
                index,
                merge,
            },
            Type::I128,
        )
    }

    /// Extract one lane; the result is the lane's scalar integer type.
    pub fn vector_lane_extract(
        &mut self,
        lane: VectorLane,
        index: u8,
        value: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorLaneExtract { lane, index, value },
            lane.int_type(),
        )
    }

    /// Insert one lane; the container result stays `i128`.
    pub fn vector_lane_insert(
        &mut self,
        lane: VectorLane,
        index: u8,
        q: bool,
        vector: ValueId,
        value: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorLaneInsert {
                lane,
                index,
                q,
                vector,
                value,
            },
            Type::I128,
        )
    }

    /// Byte-granular `EXT`: `(rhs:lhs) >> (imm * 8)`, truncated to 128 bits.
    pub fn vector_ext(
        &mut self,
        q: bool,
        imm: u8,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(InstKind::VectorExt { q, imm, lhs, rhs }, Type::I128)
    }

    /// Whole-container `ZIP`/`UZP`/`TRN` permutation.
    pub fn vector_permute(
        &mut self,
        op: VectorPermuteOp,
        lane: VectorLane,
        q: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorPermute {
                op,
                lane,
                q,
                lhs,
                rhs,
            },
            Type::I128,
        )
    }

    /// Shift every lane by an immediate. `insert` is the destination container for `SRI`.
    pub fn vector_shift_imm(
        &mut self,
        op: VectorShiftOp,
        lane: VectorLane,
        q: bool,
        value: ValueId,
        insert: Option<ValueId>,
        amount: u8,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorShiftImm {
                op,
                lane,
                q,
                value,
                insert,
                amount,
            },
            Type::I128,
        )
    }

    /// Widening shift left (A64 `SHLL`/`SSHLL`/`USHLL` and the `2` forms).
    pub fn vector_shift_long(
        &mut self,
        lane: VectorLane,
        high: bool,
        signed: bool,
        amount: u8,
        value: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorShiftLong {
                lane,
                high,
                signed,
                amount,
                value,
            },
            Type::I128,
        )
    }

    /// Per-lane shift by a register amount (A64 `SSHL`/`USHL`).
    pub fn vector_shift_reg(
        &mut self,
        lane: VectorLane,
        q: bool,
        signed: bool,
        value: ValueId,
        amount: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorShiftReg {
                lane,
                q,
                signed,
                value,
                amount,
            },
            Type::I128,
        )
    }

    /// Lane-wise `MLA`/`MLS`: `addend ± lhs * rhs` in every lane.
    pub fn vector_mul_add(
        &mut self,
        lane: VectorLane,
        q: bool,
        subtract: bool,
        addend: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::VectorMulAdd {
                lane,
                q,
                subtract,
                addend,
                lhs,
                rhs,
            },
            Type::I128,
        )
    }

    /// Shift operation; the result type is the value operand's type.
    pub fn shift(
        &mut self,
        op: ShiftOp,
        value: ValueId,
        amount: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(value)?;
        self.append_value(InstKind::Shift { op, value, amount }, ty)
    }

    /// Rotate operation; the result type is the value operand's type.
    pub fn rotate(
        &mut self,
        op: RotateOp,
        value: ValueId,
        amount: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(value)?;
        self.append_value(InstKind::Rotate { op, value, amount }, ty)
    }

    /// Floating-point constant: `ty` is `f32` or `f64` and `bits` is the raw IEEE-754
    /// pattern.
    pub fn constant_float(&mut self, ty: Type, bits: u64) -> Result<ValueId, IrError> {
        self.constant(ty, Constant::Float(bits))
    }

    /// Floating-point unary operation; the result type is the operand's type.
    pub fn fp_unary(&mut self, op: FpUnaryOp, value: ValueId) -> Result<ValueId, IrError> {
        let ty = self.operand_type(value)?;
        self.append_value(InstKind::FpUnary { op, value }, ty)
    }

    /// Floating-point binary operation; the result type is the left operand's type.
    pub fn fp_binary(
        &mut self,
        op: FpBinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(lhs)?;
        self.append_value(InstKind::FpBinary { op, lhs, rhs }, ty)
    }

    /// Fused multiply-add; the result type is the multiplicand's type.
    pub fn fp_fma(
        &mut self,
        op: FpFmaOp,
        a: ValueId,
        b: ValueId,
        c: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(a)?;
        self.append_value(InstKind::FpFma { op, a, b, c }, ty)
    }

    /// Floating-point comparison producing `i1`.
    pub fn fp_cmp(
        &mut self,
        pred: FpCmpPred,
        signal: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::FpCmp {
                pred,
                signal,
                lhs,
                rhs,
            },
            Type::I1,
        )
    }

    /// Floating-point conversion; the caller names the result type.
    pub fn fp_convert(
        &mut self,
        op: FpConvertOp,
        value: ValueId,
        to: Type,
    ) -> Result<ValueId, IrError> {
        self.append_value(InstKind::FpConvert { op, value }, to)
    }

    /// Packed floating-point unary operation; the result type is the operand's vector type.
    pub fn fp_vector_unary(
        &mut self,
        op: FpUnaryOp,
        lanes: u8,
        value: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(value)?;
        self.append_value(InstKind::FpVectorUnary { op, lanes, value }, ty)
    }

    /// Packed floating-point binary operation; the result type is the left operand's vector type.
    pub fn fp_vector_binary(
        &mut self,
        op: FpBinaryOp,
        lanes: u8,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(lhs)?;
        self.append_value(
            InstKind::FpVectorBinary {
                op,
                lanes,
                lhs,
                rhs,
            },
            ty,
        )
    }

    /// Packed fused multiply-add; the result type is the multiplicand's vector type.
    pub fn fp_vector_fma(
        &mut self,
        op: FpFmaOp,
        lanes: u8,
        a: ValueId,
        b: ValueId,
        c: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(a)?;
        self.append_value(InstKind::FpVectorFma { op, lanes, a, b, c }, ty)
    }

    /// Packed floating-point compare; the result is the integer vector of the operand's lanes.
    pub fn fp_vector_cmp(
        &mut self,
        pred: FpCmpPred,
        absolute: bool,
        lanes: u8,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        let operand_ty = self.operand_type(lhs)?;
        let ty = operand_ty.fp_cmp_result().ok_or_else(|| {
            IrError::new(
                IrErrorKind::TypeMismatch,
                alloc::format!("packed compare operand type {operand_ty} has no integer sibling"),
            )
        })?;
        self.append_value(
            InstKind::FpVectorCmp {
                pred,
                absolute,
                lanes,
                lhs,
                rhs,
            },
            ty,
        )
    }

    /// Packed floating-point conversion; the caller names the result type.
    pub fn fp_vector_convert(
        &mut self,
        op: FpConvertOp,
        lanes: u8,
        value: ValueId,
        to: Type,
    ) -> Result<ValueId, IrError> {
        self.append_value(InstKind::FpVectorConvert { op, lanes, value }, to)
    }

    /// Packed fixed-point conversion with a `#fbits` scale.
    pub fn fp_vector_fixed_convert(
        &mut self,
        op: FpConvertOp,
        fbits: u8,
        lanes: u8,
        value: ValueId,
        to: Type,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::FpVectorFixedConvert {
                op,
                fbits,
                lanes,
                value,
            },
            to,
        )
    }

    /// Materialises an `nzcv<unknown>` from four `i1` flags.
    pub fn nzcv_from_bits(
        &mut self,
        n: ValueId,
        z: ValueId,
        c: ValueId,
        v: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::NzcvFromBits { n, z, c, v },
            Type::nzcv(FlagKind::Unknown),
        )
    }

    /// Integer comparison producing `i1`.
    pub fn compare(
        &mut self,
        pred: CmpPred,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, IrError> {
        self.append_value(InstKind::Compare { pred, lhs, rhs }, Type::I1)
    }

    /// Conditional select; the result type is the true arm's type.
    pub fn select(
        &mut self,
        cond: ValueId,
        then_value: ValueId,
        else_value: ValueId,
    ) -> Result<ValueId, IrError> {
        let ty = self.operand_type(then_value)?;
        self.append_value(
            InstKind::Select {
                cond,
                then_value,
                else_value,
            },
            ty,
        )
    }

    /// Width-changing cast.
    pub fn cast(&mut self, op: CastOp, value: ValueId, to: Type) -> Result<ValueId, IrError> {
        self.append_value(InstKind::Cast { op, value }, to)
    }

    /// Bit-preserving reinterpretation.
    pub fn bitcast(&mut self, value: ValueId, to: Type) -> Result<ValueId, IrError> {
        self.append_value(InstKind::Bitcast { value }, to)
    }

    /// Guest-memory load.
    pub fn load(
        &mut self,
        result_ty: Type,
        addr: ValueId,
        mem: MemAttrs,
    ) -> Result<ValueId, IrError> {
        self.append_value(InstKind::Load { addr, mem }, result_ty)
    }

    /// Guest-memory store.
    pub fn store(
        &mut self,
        addr: ValueId,
        value: ValueId,
        mem: MemAttrs,
    ) -> Result<InstId, IrError> {
        self.append_effect(InstKind::Store { addr, value, mem })
    }

    /// Atomic read-modify-write. The result is `i64`, or `i128` for `Casp`.
    pub fn atomic_rmw(
        &mut self,
        op: AtomicRmwOp,
        result_ty: Type,
        addr: ValueId,
        operand: ValueId,
        operand2: Option<ValueId>,
        mem: MemAttrs,
    ) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::AtomicRmw {
                op,
                addr,
                operand,
                operand2,
                mem,
            },
            result_ty,
        )
    }

    /// Load-exclusive; the result is the zero-extended `i64` value and arms the monitor.
    pub fn exclusive_load(&mut self, addr: ValueId, mem: MemAttrs) -> Result<ValueId, IrError> {
        self.append_value(InstKind::ExclusiveLoad { addr, mem }, Type::I64)
    }

    /// Store-exclusive; the result is the `i32` status (0 success, 1 failure).
    pub fn exclusive_store(
        &mut self,
        addr: ValueId,
        value: ValueId,
        mem: MemAttrs,
    ) -> Result<ValueId, IrError> {
        self.append_value(InstKind::ExclusiveStore { addr, value, mem }, Type::I32)
    }

    /// Reads a guest-state location; the type is the key's canonical type.
    pub fn get_state(&mut self, key: StateKey) -> Result<ValueId, IrError> {
        let ty = self.function.state_key_type(key).ok_or_else(|| {
            IrError::new(
                IrErrorKind::InvalidStateKey,
                alloc::format!("invalid state key {key:?}"),
            )
        })?;
        self.append_value(InstKind::GetState { key }, ty)
    }

    /// Writes a guest-state location.
    pub fn set_state(&mut self, key: StateKey, value: ValueId) -> Result<InstId, IrError> {
        self.append_effect(InstKind::SetState { key, value })
    }

    /// Materialises NZCV from an add/sub.
    pub fn nzcv_from_bin(
        &mut self,
        op: FlagBinOp,
        lhs: ValueId,
        rhs: ValueId,
        carry_in: Option<ValueId>,
    ) -> Result<ValueId, IrError> {
        let kind = op.flag_kind();
        self.append_value(
            InstKind::NzcvFromBin {
                kind,
                op,
                lhs,
                rhs,
                carry_in,
            },
            Type::nzcv(kind),
        )
    }

    /// Materialises NZCV from a logical result.
    pub fn nzcv_from_logic(&mut self, value: ValueId) -> Result<ValueId, IrError> {
        self.append_value(
            InstKind::NzcvFromLogic { value },
            Type::nzcv(FlagKind::Logic),
        )
    }

    /// Extracts one flag as `i1`.
    pub fn nzcv_test(&mut self, nzcv: ValueId, field: FlagField) -> Result<ValueId, IrError> {
        self.append_value(InstKind::NzcvTest { nzcv, field }, Type::I1)
    }

    /// Evaluates an AArch64 condition from an `nzcv` value.
    pub fn cond(&mut self, nzcv: ValueId, cond: CondCode) -> Result<ValueId, IrError> {
        self.append_value(InstKind::Cond { nzcv, cond }, Type::I1)
    }

    /// Adds a state map.
    pub fn state_map(&mut self, entries: Vec<StateEntry>) -> StateMapId {
        self.function.add_state_map(StateMap::from_entries(entries))
    }

    /// Adds a state map that leaves every live key in its home.
    pub fn all_home_state_map(&mut self) -> StateMapId {
        let live = *self.function.live_out();
        self.function.add_state_map(StateMap::all_home(&live))
    }

    /// Adds a recovery map with no entries at `guest_pc`.
    pub fn recovery_map(&mut self, guest_pc: u64) -> RecoveryMapId {
        self.function.add_recovery_map(RecoveryMap::new(guest_pc))
    }

    /// Adds a recovery map with explicit entries.
    pub fn recovery_map_with(&mut self, guest_pc: u64, entries: Vec<StateEntry>) -> RecoveryMapId {
        self.function
            .add_recovery_map(RecoveryMap::from_entries(guest_pc, entries))
    }

    fn terminate(&mut self, terminator: Terminator) -> Result<(), IrError> {
        let block = self.require_current()?;
        if self.function.terminator(block).is_some() {
            return Err(IrError::new(
                IrErrorKind::AlreadyTerminated,
                alloc::format!("{block} already has a terminator"),
            ));
        }
        self.function.set_terminator(block, terminator)
    }

    /// Terminates the current block with an unconditional branch.
    pub fn br(
        &mut self,
        target: BlockId,
        args: Vec<ValueId>,
        state: StateMapId,
    ) -> Result<(), IrError> {
        self.ensure_block(target)?;
        self.terminate(Terminator::Br {
            target,
            args,
            state,
        })
    }

    /// Terminates the current block with a conditional branch.
    pub fn cond_br(
        &mut self,
        cond: ValueId,
        then_block: BlockId,
        then_args: Vec<ValueId>,
        else_block: BlockId,
        else_args: Vec<ValueId>,
        state: StateMapId,
    ) -> Result<(), IrError> {
        self.ensure_block(then_block)?;
        self.ensure_block(else_block)?;
        self.terminate(Terminator::CondBr {
            cond,
            then_block,
            then_args,
            else_block,
            else_args,
            state,
        })
    }

    /// Terminates the current block with a return.
    pub fn ret(&mut self, values: Vec<ValueId>, state: StateMapId) -> Result<(), IrError> {
        self.terminate(Terminator::Ret { values, state })
    }

    /// Terminates the current block with a call.
    pub fn call(
        &mut self,
        target: CallTarget,
        args: Vec<ValueId>,
        next: BlockId,
        next_args: Vec<ValueId>,
        state: StateMapId,
    ) -> Result<(), IrError> {
        self.ensure_block(next)?;
        self.terminate(Terminator::Call {
            target,
            args,
            next,
            next_args,
            state,
        })
    }

    /// Terminates the current block as unreachable.
    pub fn unreachable(&mut self, state: StateMapId) -> Result<(), IrError> {
        self.terminate(Terminator::Unreachable { state })
    }

    /// Creates a detached terminator description (for tests and pass scaffolding).
    pub fn unreachable_terminator(state: StateMapId) -> Terminator {
        Terminator::Unreachable { state }
    }

    fn ensure_block(&self, block: BlockId) -> Result<(), IrError> {
        if self.function.block(block).is_some() {
            Ok(())
        } else {
            Err(IrError::new(
                IrErrorKind::InvalidBlock,
                alloc::format!("{block} does not exist"),
            ))
        }
    }

    fn operand_type(&self, value: ValueId) -> Result<Type, IrError> {
        self.function.value_type(value).ok_or_else(|| {
            IrError::new(
                IrErrorKind::UndefinedValue,
                alloc::format!("{value} is not defined"),
            )
        })
    }
}
