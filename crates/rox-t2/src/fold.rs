//! Integer constant folding and algebraic identities.
//!
//! This pass covers the arithmetic and identities that matter for A64/x86 output: zero and one
//! identities, self operations, constant comparisons, constant casts and selects, and the
//! x86-relevant `x ^ x`, `x - x`, `x & 0`, `x * 0` and `x * 1` cases. Flag producers are not
//! folded here; flag rematerialisation has its own pass.
//!
//! Division is total in the IR: division and remainder by zero produce zero, so they are foldable
//! without inserting a trap. Signed division uses two's-complement wrapping (MIN / -1 = MIN).

use alloc::vec::Vec;

use rox_ir::{
    BinOp, CastOp, CmpPred, Constant, Function, InstId, InstKind, RotateOp, ShiftOp, Type, ValueId,
};

use crate::pass::{Pass, PassContext, PassKind, PassOutcome};

/// Constant folding and identity simplification.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstantFold;

impl Pass for ConstantFold {
    fn kind(&self) -> PassKind {
        PassKind::ConstantFold
    }

    fn run(
        &mut self,
        function: &mut Function,
        context: &mut PassContext<'_>,
    ) -> Result<PassOutcome, rox_ir::IrError> {
        let mut changed = false;
        let blocks: Vec<rox_ir::BlockId> =
            function.blocks().iter().map(|block| block.id()).collect();
        for block in blocks {
            let insts: Vec<InstId> = function
                .insts(block)
                .map(|insts| insts.to_vec())
                .unwrap_or_default();
            for inst in insts {
                if !context.charge(1) {
                    return Ok(PassOutcome::exhausted(changed));
                }
                if function.inst(inst).is_none() {
                    continue;
                }
                let Some(action) = fold(function, inst) else {
                    continue;
                };
                let Some(result) = function.inst_result(inst) else {
                    continue;
                };
                match action {
                    Action::Replace(value) => {
                        if value == result {
                            continue;
                        }
                        function.replace_all_uses(result, value);
                        function.remove_inst(inst)?;
                        changed = true;
                    }
                    Action::Constant(value) => {
                        function.set_inst_kind(inst, InstKind::Constant(value))?;
                        changed = true;
                    }
                }
            }
        }
        Ok(PassOutcome {
            changed,
            exhausted: false,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Action {
    Replace(ValueId),
    Constant(Constant),
}

fn fold(function: &Function, inst: InstId) -> Option<Action> {
    let kind = function.inst(inst)?.kind();
    let result = function.inst_result(inst)?;
    let result_ty = function.value_type(result)?;
    match kind {
        InstKind::Binary { op, lhs, rhs } => fold_binary(function, op, lhs, rhs, result_ty),
        InstKind::Unary { op, operand } => fold_unary(function, op, operand, result_ty),
        InstKind::Shift { op, value, amount } => fold_shift(function, op, value, amount, result_ty),
        InstKind::Rotate { op, value, amount } => {
            fold_rotate(function, op, value, amount, result_ty)
        }
        InstKind::Compare { pred, lhs, rhs } => fold_compare(function, pred, lhs, rhs),
        InstKind::Select {
            cond,
            then_value,
            else_value,
        } => {
            if then_value == else_value && function.value_type(then_value) == Some(result_ty) {
                return Some(Action::Replace(then_value));
            }
            let cond = int_constant(function, cond)?;
            if cond.0 != 1 {
                return None;
            }
            let chosen = if cond.1 != 0 { then_value } else { else_value };
            if function.value_type(chosen) == Some(result_ty) {
                Some(Action::Replace(chosen))
            } else {
                None
            }
        }
        InstKind::ReverseBytes { value, group } => {
            fold_reverse_bytes(function, value, group, result_ty)
        }
        InstKind::Cast { op, value } => fold_cast(function, op, value, result_ty),
        InstKind::Bitcast { value } => {
            if function.value_type(value) == Some(result_ty) {
                return Some(Action::Replace(value));
            }
            let (source_bits, source_value) = int_constant(function, value)?;
            if result_ty.is_int() && result_ty.int_bits() == Some(source_bits) {
                Some(Action::Constant(Constant::Int(source_value)))
            } else {
                None
            }
        }
        InstKind::Cond { .. } | InstKind::NzcvTest { .. } => fold_flag_consumer(function, inst),
        _ => None,
    }
}

fn fold_binary(
    function: &Function,
    op: BinOp,
    lhs: ValueId,
    rhs: ValueId,
    result_ty: Type,
) -> Option<Action> {
    let bits = result_ty.int_bits()?;
    let left = int_constant(function, lhs);
    let right = int_constant(function, rhs);
    if let (Some((_, a)), Some((_, b))) = (left, right) {
        // High multiply is folded only where the reference formula is exact in i128/u128; the
        // backend and the A64 lifter never use widths above 64.
        if matches!(op, BinOp::SMulHigh | BinOp::UMulHigh) && bits > 64 {
            return None;
        }
        let folded = eval_bin(op, bits, a, b);
        return Some(Action::Constant(Constant::Int(folded)));
    }
    if lhs == rhs {
        return match op {
            BinOp::Sub | BinOp::Xor | BinOp::SRem | BinOp::URem => {
                Some(Action::Constant(Constant::Int(0)))
            }
            BinOp::And | BinOp::Or => Some(Action::Replace(lhs)),
            _ => None,
        };
    }
    let all_ones = mask(u128::MAX, bits);
    match op {
        BinOp::Add => {
            if is_zero(function, rhs) {
                return replace(lhs, result_ty, function);
            }
            if is_zero(function, lhs) {
                return replace(rhs, result_ty, function);
            }
        }
        BinOp::Sub => {
            if is_zero(function, rhs) {
                return replace(lhs, result_ty, function);
            }
        }
        BinOp::Mul => {
            if is_zero(function, lhs) || is_zero(function, rhs) {
                return Some(Action::Constant(Constant::Int(0)));
            }
            if is_one(function, rhs) {
                return replace(lhs, result_ty, function);
            }
            if is_one(function, lhs) {
                return replace(rhs, result_ty, function);
            }
        }
        BinOp::SDiv | BinOp::UDiv => {
            if is_zero(function, rhs) {
                return Some(Action::Constant(Constant::Int(0)));
            }
            if is_one(function, rhs) {
                return replace(lhs, result_ty, function);
            }
            if is_zero(function, lhs) {
                return Some(Action::Constant(Constant::Int(0)));
            }
        }
        BinOp::SRem | BinOp::URem => {
            if is_zero(function, rhs) || is_one(function, rhs) {
                return Some(Action::Constant(Constant::Int(0)));
            }
        }
        BinOp::SMulHigh | BinOp::UMulHigh => {
            if is_zero(function, lhs) || is_zero(function, rhs) {
                return Some(Action::Constant(Constant::Int(0)));
            }
        }
        BinOp::And => {
            if is_zero(function, lhs) || is_zero(function, rhs) {
                return Some(Action::Constant(Constant::Int(0)));
            }
            if constant_is(function, rhs, all_ones) {
                return replace(lhs, result_ty, function);
            }
            if constant_is(function, lhs, all_ones) {
                return replace(rhs, result_ty, function);
            }
        }
        BinOp::Or => {
            if is_zero(function, rhs) {
                return replace(lhs, result_ty, function);
            }
            if is_zero(function, lhs) {
                return replace(rhs, result_ty, function);
            }
        }
        BinOp::Xor => {
            if is_zero(function, rhs) {
                return replace(lhs, result_ty, function);
            }
            if is_zero(function, lhs) {
                return replace(rhs, result_ty, function);
            }
        }
    }
    None
}

fn fold_unary(
    function: &Function,
    op: rox_ir::UnaryOp,
    operand: ValueId,
    result_ty: Type,
) -> Option<Action> {
    let bits = result_ty.int_bits()?;
    if let Some((_, value)) = int_constant(function, operand) {
        let folded = match op {
            rox_ir::UnaryOp::Not => mask(!value, bits),
            rox_ir::UnaryOp::Neg => mask(0u128.wrapping_sub(value), bits),
            rox_ir::UnaryOp::Clz => eval_clz(bits, value),
            rox_ir::UnaryOp::Rbit => eval_rbit(bits, value),
        };
        return Some(Action::Constant(Constant::Int(folded)));
    }
    // not(not(x)) = x. neg(neg(x)) = x.
    let inner_inst = function.def_inst(operand)?;
    let inner = function.inst(inner_inst)?.kind();
    if let InstKind::Unary {
        op: inner_op,
        operand: inner_value,
    } = inner
        && inner_op == op
        && function.value_type(inner_value) == Some(result_ty)
    {
        return Some(Action::Replace(inner_value));
    }
    None
}

fn fold_shift(
    function: &Function,
    op: ShiftOp,
    value: ValueId,
    amount: ValueId,
    result_ty: Type,
) -> Option<Action> {
    let bits = result_ty.int_bits()?;
    if let (Some((_, value)), Some((_, amount))) = (
        int_constant(function, value),
        int_constant(function, amount),
    ) {
        return Some(Action::Constant(Constant::Int(eval_shift(
            op, bits, value, amount,
        ))));
    }
    if is_zero(function, value) {
        return Some(Action::Constant(Constant::Int(0)));
    }
    if is_zero(function, amount) {
        return replace(value, result_ty, function);
    }
    None
}

fn fold_rotate(
    function: &Function,
    op: RotateOp,
    value: ValueId,
    amount: ValueId,
    result_ty: Type,
) -> Option<Action> {
    let bits = result_ty.int_bits()?;
    if let (Some((_, value)), Some((_, amount))) = (
        int_constant(function, value),
        int_constant(function, amount),
    ) {
        return Some(Action::Constant(Constant::Int(eval_rotate(
            op, bits, value, amount,
        ))));
    }
    if is_zero(function, amount) {
        return replace(value, result_ty, function);
    }
    None
}

fn fold_compare(function: &Function, pred: CmpPred, lhs: ValueId, rhs: ValueId) -> Option<Action> {
    if lhs == rhs {
        let value = matches!(
            pred,
            CmpPred::Eq | CmpPred::Sle | CmpPred::Sge | CmpPred::Ule | CmpPred::Uge
        );
        return Some(Action::Constant(Constant::Int(bit(value))));
    }
    let (bits, a) = int_constant(function, lhs)?;
    let (other_bits, b) = int_constant(function, rhs)?;
    if bits != other_bits {
        return None;
    }
    let value = eval_cmp(pred, bits, a, b);
    Some(Action::Constant(Constant::Int(bit(value))))
}

fn fold_reverse_bytes(
    function: &Function,
    value: ValueId,
    group: u8,
    result_ty: Type,
) -> Option<Action> {
    let bits = result_ty.int_bits()?;
    let (_, value) = int_constant(function, value)?;
    Some(Action::Constant(Constant::Int(eval_reverse_bytes(
        bits, value, group,
    ))))
}

fn fold_cast(function: &Function, op: CastOp, value: ValueId, result_ty: Type) -> Option<Action> {
    let dst_bits = result_ty.int_bits()?;
    let (src_bits, value) = int_constant(function, value)?;
    let folded = match op {
        CastOp::Zext => mask(value, dst_bits),
        CastOp::Sext => mask(sign_extend(value, src_bits) as u128, dst_bits),
        CastOp::Trunc => mask(value, dst_bits),
    };
    Some(Action::Constant(Constant::Int(folded)))
}

fn fold_flag_consumer(function: &Function, inst: InstId) -> Option<Action> {
    let kind = function.inst(inst)?.kind();
    match kind {
        InstKind::Cond { nzcv, cond } => {
            let producer_inst = function.def_inst(nzcv)?;
            let producer = function.inst(producer_inst)?.kind();
            let nzcv_value = match producer {
                InstKind::NzcvFromBin {
                    op,
                    lhs,
                    rhs,
                    carry_in,
                    ..
                } => {
                    let (bits, a) = int_constant(function, lhs)?;
                    let (other_bits, b) = int_constant(function, rhs)?;
                    if bits != other_bits {
                        return None;
                    }
                    let carry = match carry_in {
                        Some(carry) => int_constant(function, carry)?.1 != 0,
                        None => false,
                    };
                    eval_nzcv_bin(op, bits, a, b, carry)
                }
                InstKind::NzcvFromLogic { value } => {
                    let (bits, value) = int_constant(function, value)?;
                    eval_nzcv_logic(bits, value)
                }
                _ => return None,
            };
            let value = eval_cond(cond, nzcv_value);
            Some(Action::Constant(Constant::Int(bit(value))))
        }
        InstKind::NzcvTest { nzcv, field } => {
            let producer_inst = function.def_inst(nzcv)?;
            let producer = function.inst(producer_inst)?.kind();
            let nzcv_value = match producer {
                InstKind::NzcvFromBin {
                    op,
                    lhs,
                    rhs,
                    carry_in,
                    ..
                } => {
                    let (bits, a) = int_constant(function, lhs)?;
                    let (other_bits, b) = int_constant(function, rhs)?;
                    if bits != other_bits {
                        return None;
                    }
                    let carry = match carry_in {
                        Some(carry) => int_constant(function, carry)?.1 != 0,
                        None => false,
                    };
                    eval_nzcv_bin(op, bits, a, b, carry)
                }
                InstKind::NzcvFromLogic { value } => {
                    let (bits, value) = int_constant(function, value)?;
                    eval_nzcv_logic(bits, value)
                }
                _ => return None,
            };
            let set = match field {
                rox_ir::FlagField::N => nzcv_value & 8 != 0,
                rox_ir::FlagField::Z => nzcv_value & 4 != 0,
                rox_ir::FlagField::C => nzcv_value & 2 != 0,
                rox_ir::FlagField::V => nzcv_value & 1 != 0,
            };
            Some(Action::Constant(Constant::Int(bit(set))))
        }
        _ => None,
    }
}

fn replace(value: ValueId, expected: Type, function: &Function) -> Option<Action> {
    if function.value_type(value) == Some(expected) {
        Some(Action::Replace(value))
    } else {
        None
    }
}

fn int_constant(function: &Function, value: ValueId) -> Option<(u16, u128)> {
    let bits = function.value_type(value)?.int_bits()?;
    let constant = function.constant_value(value)?.as_int()?;
    Some((bits, mask(constant, bits)))
}

fn is_zero(function: &Function, value: ValueId) -> bool {
    int_constant(function, value).map(|(_, value)| value == 0) == Some(true)
}

fn is_one(function: &Function, value: ValueId) -> bool {
    int_constant(function, value).map(|(_, value)| value == 1) == Some(true)
}

fn constant_is(function: &Function, value: ValueId, expected: u128) -> bool {
    int_constant(function, value).map(|(_, value)| value == expected) == Some(true)
}

fn bit(value: bool) -> u128 {
    u128::from(u8::from(value))
}

/// Masks `value` to `bits` bits; `bits == 128` is the identity.
pub(crate) fn mask(value: u128, bits: u16) -> u128 {
    if bits >= 128 {
        value
    } else {
        value & ((1u128 << bits) - 1)
    }
}

/// Sign-extends the low `bits` bits.
pub(crate) fn sign_extend(value: u128, bits: u16) -> i128 {
    if bits >= 128 {
        value as i128
    } else {
        let shift = 128 - bits;
        ((value << shift) as i128) >> shift
    }
}

fn all_ones(bits: u16) -> u128 {
    mask(u128::MAX, bits)
}

pub(crate) fn eval_bin(op: BinOp, bits: u16, a: u128, b: u128) -> u128 {
    let a = mask(a, bits);
    let b = mask(b, bits);
    let result = match op {
        BinOp::Add => a.wrapping_add(b),
        BinOp::Sub => a.wrapping_sub(b),
        BinOp::Mul => a.wrapping_mul(b),
        BinOp::SDiv => {
            if b == 0 {
                0
            } else {
                sign_extend(a, bits).wrapping_div(sign_extend(b, bits)) as u128
            }
        }
        BinOp::UDiv => {
            if b == 0 {
                0
            } else {
                a / b
            }
        }
        BinOp::SRem => {
            if b == 0 {
                0
            } else {
                sign_extend(a, bits).wrapping_rem(sign_extend(b, bits)) as u128
            }
        }
        BinOp::URem => {
            if b == 0 {
                0
            } else {
                a % b
            }
        }
        BinOp::SMulHigh => eval_mul_high(true, bits, a, b),
        BinOp::UMulHigh => eval_mul_high(false, bits, a, b),
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
    };
    mask(result, bits)
}

/// Count leading zeros at `bits`, with `clz(0) == bits`.
pub(crate) fn eval_clz(bits: u16, value: u128) -> u128 {
    let value = mask(value, bits);
    if value == 0 {
        u128::from(bits)
    } else {
        u128::from(bits) - u128::from(128 - value.leading_zeros())
    }
}

/// Reverse the low `bits` bits of `value`.
pub(crate) fn eval_rbit(bits: u16, value: u128) -> u128 {
    let value = mask(value, bits);
    let reversed = value.reverse_bits();
    if bits >= 128 {
        reversed
    } else {
        reversed >> (128 - bits)
    }
}

/// Reverse byte order inside every `group`-byte chunk of the low `bits` bits.
pub(crate) fn eval_reverse_bytes(bits: u16, value: u128, group: u8) -> u128 {
    let group = u32::from(group);
    if group == 0 {
        return mask(value, bits);
    }
    let group_bits = group * 8;
    let width = u32::from(bits);
    if width % group_bits != 0 {
        return mask(value, bits);
    }
    let bytes = group as usize;
    let mut out = 0u128;
    let mut base = 0u32;
    while base < width {
        for index in 0..bytes {
            let shift = base + (index as u32) * 8;
            let byte = (value >> shift) & 0xff;
            out |= byte << (base + (bytes as u32 - 1 - index as u32) * 8);
        }
        base += group_bits;
    }
    mask(out, bits)
}

/// The high `bits` bits of the exact two's-complement product.
pub(crate) fn eval_mul_high(signed: bool, bits: u16, a: u128, b: u128) -> u128 {
    let a = mask(a, bits);
    let b = mask(b, bits);
    if signed {
        let product = sign_extend(a, bits).wrapping_mul(sign_extend(b, bits));
        mask((product >> bits) as u128, bits)
    } else {
        mask(a.wrapping_mul(b) >> bits, bits)
    }
}

pub(crate) fn eval_shift(op: ShiftOp, bits: u16, value: u128, amount: u128) -> u128 {
    let value = mask(value, bits);
    if amount >= u128::from(bits) {
        return match op {
            ShiftOp::Shl | ShiftOp::Lshr => 0,
            ShiftOp::Ashr => {
                if value & (1u128 << (bits - 1)) != 0 {
                    all_ones(bits)
                } else {
                    0
                }
            }
        };
    }
    let amount = amount as u32;
    let result = match op {
        ShiftOp::Shl => value << amount,
        ShiftOp::Lshr => value >> amount,
        ShiftOp::Ashr => (sign_extend(value, bits) >> amount) as u128,
    };
    mask(result, bits)
}

pub(crate) fn eval_rotate(op: RotateOp, bits: u16, value: u128, amount: u128) -> u128 {
    let value = mask(value, bits);
    let amount = (amount % u128::from(bits)) as u32;
    if amount == 0 {
        return value;
    }
    let result = match op {
        RotateOp::Rotl => {
            if bits == 128 {
                value.rotate_left(amount)
            } else {
                ((value << amount) | (value >> (bits as u32 - amount))) & all_ones(bits)
            }
        }
        RotateOp::Rotr => {
            if bits == 128 {
                value.rotate_right(amount)
            } else {
                ((value >> amount) | (value << (bits as u32 - amount))) & all_ones(bits)
            }
        }
    };
    mask(result, bits)
}

pub(crate) fn eval_cmp(pred: CmpPred, bits: u16, a: u128, b: u128) -> bool {
    let a = mask(a, bits);
    let b = mask(b, bits);
    match pred {
        CmpPred::Eq => a == b,
        CmpPred::Ne => a != b,
        CmpPred::Slt => sign_extend(a, bits) < sign_extend(b, bits),
        CmpPred::Sle => sign_extend(a, bits) <= sign_extend(b, bits),
        CmpPred::Sgt => sign_extend(a, bits) > sign_extend(b, bits),
        CmpPred::Sge => sign_extend(a, bits) >= sign_extend(b, bits),
        CmpPred::Ult => a < b,
        CmpPred::Ule => a <= b,
        CmpPred::Ugt => a > b,
        CmpPred::Uge => a >= b,
    }
}

fn eval_nzcv_bin(op: rox_ir::FlagBinOp, bits: u16, a: u128, b: u128, carry_in: bool) -> u8 {
    let a = mask(a, bits);
    let b = mask(b, bits);
    let carry_value = bit(carry_in);
    let (result, carry, overflow) = match op {
        rox_ir::FlagBinOp::Add => {
            let (sum, carry1) = a.overflowing_add(b);
            let (sum, carry2) = sum.overflowing_add(carry_value);
            let carry_out = if bits >= 128 {
                carry1 || carry2
            } else {
                let full = a + b + carry_value;
                full > all_ones(bits)
            };
            let result = mask(sum, bits);
            let overflow = ((!(a ^ b) & (a ^ result)) & (1u128 << (bits - 1))) != 0;
            (result, carry_out, overflow)
        }
        rox_ir::FlagBinOp::Sub => {
            // carry_in is the architectural C (add polarity): C=0 means a borrow.
            let borrow = if carry_in { 0 } else { 1 };
            let result = mask(a.wrapping_sub(b).wrapping_sub(borrow), bits);
            let carry_out = if borrow == 0 { a >= b } else { a > b };
            let overflow = (((a ^ b) & (a ^ result)) & (1u128 << (bits - 1))) != 0;
            (result, carry_out, overflow)
        }
    };
    let negative = result & (1u128 << (bits - 1)) != 0;
    let zero = result == 0;
    (u8::from(negative) << 3) | (u8::from(zero) << 2) | (u8::from(carry) << 1) | u8::from(overflow)
}

fn eval_nzcv_logic(bits: u16, value: u128) -> u8 {
    let value = mask(value, bits);
    let negative = value & (1u128 << (bits - 1)) != 0;
    (u8::from(negative) << 3) | (u8::from(value == 0) << 2)
}

fn eval_cond(cond: rox_ir::CondCode, flags: u8) -> bool {
    let n = flags & 8 != 0;
    let z = flags & 4 != 0;
    let c = flags & 2 != 0;
    let v = flags & 1 != 0;
    match cond {
        rox_ir::CondCode::Eq => z,
        rox_ir::CondCode::Ne => !z,
        rox_ir::CondCode::Cs => c,
        rox_ir::CondCode::Cc => !c,
        rox_ir::CondCode::Mi => n,
        rox_ir::CondCode::Pl => !n,
        rox_ir::CondCode::Vs => v,
        rox_ir::CondCode::Vc => !v,
        rox_ir::CondCode::Hi => c && !z,
        rox_ir::CondCode::Ls => !c || z,
        rox_ir::CondCode::Ge => n == v,
        rox_ir::CondCode::Lt => n != v,
        rox_ir::CondCode::Gt => !z && n == v,
        rox_ir::CondCode::Le => z || n != v,
        rox_ir::CondCode::Al | rox_ir::CondCode::Nv => true,
    }
}
