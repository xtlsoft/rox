//! Unit tests for the T2 pass pipeline.
//!
//! The differential test at the bottom contains a tiny IR interpreter. It is intentionally
//! independent of the folding helpers so that agreement between the optimiser and the interpreter
//! is evidence, not tautology.

use alloc::vec;
use alloc::vec::Vec;

use rox_ir::{
    BinOp, BlockId, Builder, Constant, Function, InstKind, LiveSet, Terminator, Type, ValueId,
};

use crate::*;

fn run_pass<P: Pass>(pass: &mut P, function: &mut Function, fuel: u64) -> PassOutcome {
    let mut budget = Fuel::new(fuel);
    let mut context = PassContext::new(&mut budget);
    pass.run(function, &mut context).unwrap()
}

fn ret_values(function: &Function) -> Vec<ValueId> {
    for block in function.blocks() {
        if let Some(Terminator::Ret { values, .. }) = function.terminator(block.id()) {
            return values.clone();
        }
    }
    Vec::new()
}

fn ret_constant(function: &Function) -> Option<Constant> {
    let values = ret_values(function);
    function.constant_value(*values.first()?)
}

fn const_binary(op: BinOp, a: u128, b: u128) -> Function {
    let mut builder = Builder::new("fold", LiveSet::empty(), &[Type::I32]);
    let lhs = builder.constant_int(Type::I32, a).unwrap();
    let rhs = builder.constant_int(Type::I32, b).unwrap();
    let value = builder.binary(op, lhs, rhs).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    builder.finish()
}

fn fold_unary_constant(op: rox_ir::UnaryOp, value: u128) -> Option<Constant> {
    let mut builder = Builder::new("fold-unary", LiveSet::empty(), &[Type::I32]);
    let input = builder.constant_int(Type::I32, value).unwrap();
    let result = builder.unary(op, input).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![result], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    ret_constant(&function)
}

fn fold_reverse_bytes_constant(value: u128, group: u8) -> Option<Constant> {
    let mut builder = Builder::new("fold-rev", LiveSet::empty(), &[Type::I32]);
    let input = builder.constant_int(Type::I32, value).unwrap();
    let result = builder.reverse_bytes(input, group).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![result], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    ret_constant(&function)
}

fn entry_inst_count(function: &Function) -> usize {
    function
        .insts(function.entry())
        .map(|insts| insts.len())
        .unwrap_or(0)
}

#[test]
fn fold_constant_binary_arithmetic() {
    let cases = [
        (BinOp::Add, 2, 3, 5),
        (BinOp::Sub, 2, 3, 0xffff_ffff),
        (BinOp::Mul, 6, 7, 42),
        (BinOp::SDiv, 0xffff_fff9, 3, 0xffff_fffe),
        (BinOp::UDiv, 7, 3, 2),
        (BinOp::SRem, 0xffff_fff9, 3, 0xffff_ffff),
        (BinOp::URem, 7, 3, 1),
        (BinOp::And, 0xf0f0, 0x0ff0, 0x00f0),
        (BinOp::Or, 0xf000, 0x000f, 0xf00f),
        (BinOp::Xor, 0xffff, 0x0f0f, 0xf0f0),
    ];
    for (op, a, b, expected) in cases {
        let mut function = const_binary(op, a, b);
        run_pass(&mut ConstantFold, &mut function, 100);
        function.verify().unwrap();
        assert_eq!(
            ret_constant(&function),
            Some(Constant::Int(expected)),
            "op {op:?}"
        );
    }
}

#[test]
fn fold_division_and_remainder_by_zero_is_zero() {
    for op in [BinOp::SDiv, BinOp::UDiv, BinOp::SRem, BinOp::URem] {
        let mut function = const_binary(op, 7, 0);
        run_pass(&mut ConstantFold, &mut function, 100);
        function.verify().unwrap();
        assert_eq!(ret_constant(&function), Some(Constant::Int(0)), "op {op:?}");
    }
}

#[test]
fn fold_shifts_and_rotates() {
    // Build a dedicated shift function.
    let mut builder = Builder::new("shift", LiveSet::empty(), &[Type::I32]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    let amount = builder.constant_int(Type::I32, 3).unwrap();
    let shifted = builder.shift(rox_ir::ShiftOp::Shl, value, amount).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![shifted], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(8)));

    let mut builder = Builder::new("rot", LiveSet::empty(), &[Type::I32]);
    let value = builder.constant_int(Type::I32, 0x8000_0001).unwrap();
    let amount = builder.constant_int(Type::I32, 1).unwrap();
    let rotated = builder
        .rotate(rox_ir::RotateOp::Rotl, value, amount)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![rotated], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(3)));
}

#[test]
fn fold_shift_saturates_at_width() {
    let mut builder = Builder::new("shift-wide", LiveSet::empty(), &[Type::I32]);
    let value = builder.constant_int(Type::I32, 1).unwrap();
    let amount = builder.constant_int(Type::I32, 40).unwrap();
    let shifted = builder.shift(rox_ir::ShiftOp::Shl, value, amount).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![shifted], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(0)));

    let mut builder = Builder::new("ashr-wide", LiveSet::empty(), &[Type::I32]);
    let value = builder.constant_int(Type::I32, 0x8000_0000).unwrap();
    let amount = builder.constant_int(Type::I32, 40).unwrap();
    let shifted = builder.shift(rox_ir::ShiftOp::Ashr, value, amount).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![shifted], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(0xffff_ffff)));
}

#[test]
fn fold_shift_with_a_huge_constant_amount_saturates() {
    let mut builder = Builder::new("huge-shift", LiveSet::empty(), &[Type::I64]);
    let value = builder.constant_int(Type::I64, 1).unwrap();
    let amount = builder.constant_int(Type::I64, 0x1_0000_0000).unwrap();
    let shifted = builder.shift(rox_ir::ShiftOp::Shl, value, amount).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![shifted], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(0)));
}

#[test]
fn fold_add_with_carry_sets_carry_flag() {
    let mut builder = Builder::new("carry", LiveSet::empty(), &[Type::I1]);
    let a = builder
        .constant_int(Type::I32, u128::from(u32::MAX))
        .unwrap();
    let b = builder.constant_int(Type::I32, 0).unwrap();
    let carry = builder.constant_int(Type::I1, 1).unwrap();
    let flags = builder
        .nzcv_from_bin(rox_ir::FlagBinOp::Add, a, b, Some(carry))
        .unwrap();
    let cond = builder.cond(flags, rox_ir::CondCode::Cs).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![cond], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(1)));
}

#[test]
fn fold_add_zero_and_mul_one_identities() {
    let cases = [
        (BinOp::Add, 0u128, true, 0u128),
        (BinOp::Sub, 0, true, 0),
        (BinOp::Mul, 1, true, 0),
        (BinOp::Mul, 0, false, 0),
        (BinOp::And, u128::from(u32::MAX), true, 0),
        (BinOp::And, 0, false, 0),
        (BinOp::Or, 0, true, 0),
        (BinOp::Xor, 0, true, 0),
        (BinOp::UDiv, 1, true, 0),
        (BinOp::URem, 1, false, 0),
    ];
    for (op, rhs, keeps_left, expected) in cases {
        let mut builder = Builder::new("identity", LiveSet::empty(), &[Type::I32]);
        let param = builder.add_param(Type::I32).unwrap();
        let constant = builder.constant_int(Type::I32, rhs).unwrap();
        let value = builder.binary(op, param, constant).unwrap();
        let state = builder.all_home_state_map();
        builder.ret(vec![value], state).unwrap();
        let mut function = builder.finish();
        run_pass(&mut ConstantFold, &mut function, 100);
        function.verify().unwrap();
        let returned = ret_values(&function)[0];
        if keeps_left {
            assert_eq!(returned, param, "op {op:?}");
        } else {
            assert_eq!(
                function.constant_value(returned),
                Some(Constant::Int(expected)),
                "op {op:?}"
            );
        }
    }
}

#[test]
fn fold_self_operations() {
    for (op, expected) in [
        (BinOp::Sub, Some(0)),
        (BinOp::Xor, Some(0)),
        (BinOp::And, None),
        (BinOp::Or, None),
    ] {
        let mut builder = Builder::new("self", LiveSet::empty(), &[Type::I32]);
        let param = builder.add_param(Type::I32).unwrap();
        let value = builder.binary(op, param, param).unwrap();
        let state = builder.all_home_state_map();
        builder.ret(vec![value], state).unwrap();
        let mut function = builder.finish();
        run_pass(&mut ConstantFold, &mut function, 100);
        function.verify().unwrap();
        let returned = ret_values(&function)[0];
        match expected {
            Some(value) => assert_eq!(
                function.constant_value(returned),
                Some(Constant::Int(value))
            ),
            None => assert_eq!(returned, param),
        }
    }
}

#[test]
fn fold_compare_constants_and_self() {
    let mut builder = Builder::new("cmp", LiveSet::empty(), &[Type::I1]);
    let a = builder.constant_int(Type::I32, 0xffff_ffff).unwrap();
    let b = builder.constant_int(Type::I32, 1).unwrap();
    let less = builder.compare(rox_ir::CmpPred::Slt, a, b).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![less], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(1)));

    let mut builder = Builder::new("cmp-self", LiveSet::empty(), &[Type::I1]);
    let param = builder.add_param(Type::I32).unwrap();
    let eq = builder.compare(rox_ir::CmpPred::Eq, param, param).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![eq], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(1)));
}

#[test]
fn fold_select_and_equal_arms() {
    let mut builder = Builder::new("select", LiveSet::empty(), &[Type::I32]);
    let cond = builder.constant_int(Type::I1, 1).unwrap();
    let chosen = builder.constant_int(Type::I32, 7).unwrap();
    let other = builder.constant_int(Type::I32, 9).unwrap();
    let selected = builder.select(cond, chosen, other).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![selected], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(7)));

    let mut builder = Builder::new("select-arms", LiveSet::empty(), &[Type::I32]);
    let cond = builder.constant_int(Type::I1, 0).unwrap();
    let param = builder.add_param(Type::I32).unwrap();
    let selected = builder.select(cond, param, param).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![selected], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_values(&function)[0], param);
}

#[test]
fn fold_casts_and_double_not() {
    let mut builder = Builder::new("cast", LiveSet::empty(), &[Type::I64]);
    let source = builder.constant_int(Type::I8, 0x80).unwrap();
    let value = builder
        .cast(rox_ir::CastOp::Sext, source, Type::I64)
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(
        ret_constant(&function),
        Some(Constant::Int(0xffff_ffff_ffff_ff80))
    );

    let mut builder = Builder::new("not-not", LiveSet::empty(), &[Type::I32]);
    let param = builder.add_param(Type::I32).unwrap();
    let first = builder.unary(rox_ir::UnaryOp::Not, param).unwrap();
    let second = builder.unary(rox_ir::UnaryOp::Not, first).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![second], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_values(&function)[0], param);
}

#[test]
fn fold_count_reverse_and_high_multiply_constants() {
    for (value, expected) in [
        (0u128, 32u128),
        (1, 31),
        (0x8000_0000, 0),
        (0x0000_ffff, 16),
    ] {
        assert_eq!(
            fold_unary_constant(rox_ir::UnaryOp::Clz, value),
            Some(Constant::Int(expected)),
            "clz {value:#x}"
        );
    }
    for (value, expected) in [
        (0u128, 0u128),
        (1, 0x8000_0000),
        (0x8000_0001, 0x8000_0001),
        (0x1234_5678, 0x1e6a_2c48),
    ] {
        assert_eq!(
            fold_unary_constant(rox_ir::UnaryOp::Rbit, value),
            Some(Constant::Int(expected)),
            "rbit {value:#x}"
        );
    }
    // REV16 swaps bytes in each halfword; REV32/REV64 reverse whole words.
    assert_eq!(
        fold_reverse_bytes_constant(0x1234_5678, 2),
        Some(Constant::Int(0x3412_7856))
    );
    assert_eq!(
        fold_reverse_bytes_constant(0x1234_5678, 4),
        Some(Constant::Int(0x7856_3412))
    );
    // UMULH(0xffff_ffff, 0xffff_ffff) = 0xffff_fffe; SMULH(-1, -1) = 0.
    let mut unsigned = const_binary(BinOp::UMulHigh, 0xffff_ffff, 0xffff_ffff);
    run_pass(&mut ConstantFold, &mut unsigned, 100);
    unsigned.verify().unwrap();
    assert_eq!(ret_constant(&unsigned), Some(Constant::Int(0xffff_fffe)));
    let mut signed = const_binary(BinOp::SMulHigh, 0xffff_ffff, 0xffff_ffff);
    run_pass(&mut ConstantFold, &mut signed, 100);
    signed.verify().unwrap();
    assert_eq!(ret_constant(&signed), Some(Constant::Int(0)));
    // A zero operand folds either high multiply to zero without evaluating the other side.
    let mut function = const_binary(BinOp::SMulHigh, 0x1234_5678, 0);
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(0)));
}

#[test]
fn fold_cond_from_constant_flags() {
    let mut builder = Builder::new("flags", LiveSet::empty(), &[Type::I1]);
    let a = builder.constant_int(Type::I32, 3).unwrap();
    let b = builder.constant_int(Type::I32, 5).unwrap();
    let flags = builder
        .nzcv_from_bin(rox_ir::FlagBinOp::Sub, a, b, None)
        .unwrap();
    let cond = builder.cond(flags, rox_ir::CondCode::Lt).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![cond], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(1)));

    let mut builder = Builder::new("logic-flags", LiveSet::empty(), &[Type::I1]);
    let value = builder.constant_int(Type::I32, 0).unwrap();
    let flags = builder.nzcv_from_logic(value).unwrap();
    let cond = builder.cond(flags, rox_ir::CondCode::Eq).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![cond], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut ConstantFold, &mut function, 100);
    function.verify().unwrap();
    assert_eq!(ret_constant(&function), Some(Constant::Int(1)));
}

#[test]
fn fold_respects_fuel_and_reports_exhaustion() {
    let mut function = const_binary(BinOp::Add, 1, 2);
    let outcome = run_pass(&mut ConstantFold, &mut function, 1);
    assert!(outcome.exhausted);
    function.verify().unwrap();
}

#[test]
fn dce_removes_a_dead_chain_to_a_fixed_point() {
    let mut builder = Builder::new("dce", LiveSet::empty(), &[Type::I32]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let dead_once = builder.binary(BinOp::Add, a, b).unwrap();
    let dead_twice = builder.binary(BinOp::Mul, dead_once, b).unwrap();
    let _ = dead_twice;
    let live = builder.constant_int(Type::I32, 4).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![live], state).unwrap();
    let mut function = builder.finish();
    let before = entry_inst_count(&function);
    run_pass(&mut DeadCodeElimination, &mut function, 1000);
    function.verify().unwrap();
    assert_eq!(entry_inst_count(&function), 1);
    assert!(before > 1);
}

#[test]
fn dce_keeps_a_potentially_faulting_load() {
    let mut builder = Builder::new("load", LiveSet::empty(), &[]);
    let recovery = builder.recovery_map(0);
    let addr = builder.constant_int(Type::I64, 0).unwrap();
    builder
        .load(Type::I32, addr, rox_ir::MemAttrs::new(4, recovery))
        .unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let mut function = builder.finish();
    let before = entry_inst_count(&function);
    run_pass(&mut DeadCodeElimination, &mut function, 1000);
    function.verify().unwrap();
    assert_eq!(entry_inst_count(&function), before);
}

#[test]
fn dce_removes_dead_get_state_but_not_set_state() {
    let mut builder = Builder::new("state", LiveSet::empty(), &[]);
    builder.get_state(rox_ir::StateKey::Reg(0)).unwrap();
    let zero = builder.constant_int(Type::I64, 0).unwrap();
    builder.set_state(rox_ir::StateKey::Reg(1), zero).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![], state).unwrap();
    let mut function = builder.finish();
    run_pass(&mut DeadCodeElimination, &mut function, 1000);
    function.verify().unwrap();
    let kinds: Vec<InstKind> = function
        .insts(function.entry())
        .unwrap()
        .iter()
        .filter_map(|inst| function.inst(*inst).map(|inst| inst.kind()))
        .collect();
    assert!(
        !kinds
            .iter()
            .any(|kind| matches!(kind, InstKind::GetState { .. }))
    );
    assert!(
        kinds
            .iter()
            .any(|kind| matches!(kind, InstKind::SetState { .. }))
    );
}

#[test]
fn dce_respects_fuel() {
    let mut builder = Builder::new("dce-fuel", LiveSet::empty(), &[Type::I32]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    builder.binary(BinOp::Add, a, b).unwrap();
    let live = builder.constant_int(Type::I32, 3).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![live], state).unwrap();
    let mut function = builder.finish();
    let outcome = run_pass(&mut DeadCodeElimination, &mut function, 1);
    assert!(outcome.exhausted);
    function.verify().unwrap();
}

fn diamond_function(same: bool) -> (Function, BlockId, BlockId, BlockId) {
    let mut builder = Builder::new("diamond", LiveSet::empty(), &[Type::I32]);
    let then_block = builder.create_block(&[]);
    let else_block = builder.create_block(&[]);
    let merge = builder.create_block(&[Type::I32]);
    let cond = builder.constant_int(Type::I1, 1).unwrap();
    let first = builder.constant_int(Type::I32, 11).unwrap();
    let second = builder.constant_int(Type::I32, 22).unwrap();
    let else_value = if same { first } else { second };
    let state = builder.all_home_state_map();
    builder
        .cond_br(cond, then_block, vec![], else_block, vec![], state)
        .unwrap();
    builder.switch_to(then_block).unwrap();
    let state = builder.all_home_state_map();
    builder.br(merge, vec![first], state).unwrap();
    builder.switch_to(else_block).unwrap();
    let state = builder.all_home_state_map();
    builder.br(merge, vec![else_value], state).unwrap();
    builder.switch_to(merge).unwrap();
    let param = builder.function().block_params(merge).unwrap()[0];
    let state = builder.all_home_state_map();
    builder.ret(vec![param], state).unwrap();
    (builder.finish(), then_block, else_block, merge)
}

#[test]
fn coalesce_removes_identical_block_parameters() {
    let (mut function, _then_block, _else_block, merge) = diamond_function(true);
    let outcome = run_pass(&mut CoalesceBlockParams, &mut function, 1000);
    assert!(outcome.changed);
    function.verify().unwrap();
    assert!(function.block_params(merge).unwrap().is_empty());
    assert!(function.constant_value(ret_values(&function)[0]).is_some());
}

#[test]
fn coalesce_keeps_conflicting_parameters() {
    let (mut function, _then_block, _else_block, merge) = diamond_function(false);
    let outcome = run_pass(&mut CoalesceBlockParams, &mut function, 1000);
    assert!(!outcome.changed);
    function.verify().unwrap();
    assert_eq!(function.block_params(merge).unwrap().len(), 1);
}

#[test]
fn coalesce_keeps_self_referential_loop_parameters() {
    let mut builder = Builder::new("loop", LiveSet::empty(), &[]);
    let header = builder.create_block(&[Type::I32]);
    let latch = builder.create_block(&[]);
    let constant = builder.constant_int(Type::I32, 1).unwrap();
    let state = builder.all_home_state_map();
    builder.br(header, vec![constant], state).unwrap();
    builder.switch_to(header).unwrap();
    let param = builder.function().block_params(header).unwrap()[0];
    let state = builder.all_home_state_map();
    builder.br(latch, vec![], state).unwrap();
    builder.switch_to(latch).unwrap();
    let state = builder.all_home_state_map();
    builder.br(header, vec![param], state).unwrap();
    let mut function = builder.finish();
    // The header is not the entry, so it is eligible; one incoming edge passes a constant and the
    // other passes the parameter itself, so coalescing must decline.
    let outcome = run_pass(&mut CoalesceBlockParams, &mut function, 1000);
    assert!(!outcome.changed);
    function.verify().unwrap();
    assert_eq!(function.block_params(header).unwrap().len(), 1);
}

#[test]
fn coalesce_skips_entry_parameters() {
    let mut builder = Builder::new("entry-param", LiveSet::empty(), &[Type::I32]);
    builder.add_param(Type::I32).unwrap();
    let value = builder.constant_int(Type::I32, 1).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![value], state).unwrap();
    let mut function = builder.finish();
    let outcome = run_pass(&mut CoalesceBlockParams, &mut function, 1000);
    assert!(!outcome.changed);
    function.verify().unwrap();
}

fn flag_function_same_block() -> (Function, rox_ir::InstId, rox_ir::InstId) {
    let mut builder = Builder::new("flags", LiveSet::empty(), &[Type::I1]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let flags = builder
        .nzcv_from_bin(rox_ir::FlagBinOp::Sub, a, b, None)
        .unwrap();
    let producer = builder.function().def_inst(flags).unwrap();
    builder.constant_int(Type::I32, 99).unwrap();
    let cond = builder.cond(flags, rox_ir::CondCode::Ne).unwrap();
    let consumer = builder.function().def_inst(cond).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![cond], state).unwrap();
    (builder.finish(), producer, consumer)
}

#[test]
fn flag_sink_moves_a_single_use_producer_next_to_its_consumer() {
    let (mut function, producer, consumer) = flag_function_same_block();
    let outcome = run_pass(&mut FlagRematerialisation, &mut function, 1000);
    assert!(outcome.changed);
    function.verify().unwrap();
    let (_, producer_index) = function.inst_location(producer).unwrap();
    let (_, consumer_index) = function.inst_location(consumer).unwrap();
    assert_eq!(producer_index + 1, consumer_index);
}

#[test]
fn flag_sink_moves_a_dominating_producer_into_the_consumer_block() {
    let mut builder = Builder::new("flags-cross", LiveSet::empty(), &[Type::I1]);
    let next = builder.create_block(&[]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let flags = builder
        .nzcv_from_bin(rox_ir::FlagBinOp::Sub, a, b, None)
        .unwrap();
    let producer = builder.function().def_inst(flags).unwrap();
    let state = builder.all_home_state_map();
    builder.br(next, vec![], state).unwrap();
    builder.switch_to(next).unwrap();
    let cond = builder.cond(flags, rox_ir::CondCode::Eq).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![cond], state).unwrap();
    let mut function = builder.finish();
    let outcome = run_pass(&mut FlagRematerialisation, &mut function, 1000);
    assert!(outcome.changed);
    function.verify().unwrap();
    assert_eq!(function.inst_location(producer).unwrap().0, next);
}

#[test]
fn flag_sink_skips_multi_use_producers() {
    let mut builder = Builder::new("flags-multi", LiveSet::empty(), &[Type::I1]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let flags = builder
        .nzcv_from_bin(rox_ir::FlagBinOp::Sub, a, b, None)
        .unwrap();
    let producer = builder.function().def_inst(flags).unwrap();
    let first = builder.cond(flags, rox_ir::CondCode::Ne).unwrap();
    let second = builder.cond(flags, rox_ir::CondCode::Eq).unwrap();
    let _ = second;
    let state = builder.all_home_state_map();
    builder.ret(vec![first], state).unwrap();
    let mut function = builder.finish();
    let outcome = run_pass(&mut FlagRematerialisation, &mut function, 1000);
    assert!(!outcome.changed);
    function.verify().unwrap();
    assert_eq!(
        function.inst_location(producer).unwrap().0,
        function.entry()
    );
}

#[test]
fn flag_sink_is_a_noop_when_already_adjacent() {
    let mut builder = Builder::new("flags-adjacent", LiveSet::empty(), &[Type::I1]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let flags = builder
        .nzcv_from_bin(rox_ir::FlagBinOp::Add, a, b, None)
        .unwrap();
    let cond = builder.cond(flags, rox_ir::CondCode::Ne).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![cond], state).unwrap();
    let mut function = builder.finish();
    let outcome = run_pass(&mut FlagRematerialisation, &mut function, 1000);
    assert!(!outcome.changed);
    function.verify().unwrap();
}

#[test]
fn pass_set_kill_switches() {
    let set = PassSet::all()
        .without(PassKind::ConstantFold)
        .with(PassKind::Dce);
    assert!(!set.contains(PassKind::ConstantFold));
    assert!(set.contains(PassKind::Dce));
    assert!(PassSet::none().is_empty());
    assert_eq!(
        pipeline_text(PassSet::all()),
        "const-fold,dce,coalesce,flag-sink"
    );
}

#[test]
fn fuel_charges_and_clamps() {
    let mut fuel = Fuel::new(10);
    assert!(fuel.charge(4));
    assert_eq!(fuel.remaining(), 6);
    assert_eq!(fuel.consumed(), 4);
    assert!(!fuel.charge(7));
    assert_eq!(fuel.remaining(), 0);
    assert!(fuel.is_exhausted());
    assert_eq!(fuel.consumed(), 10);
}

#[test]
fn manager_runs_the_default_pipeline_and_verifies() {
    let mut function = const_binary(BinOp::Add, 20, 22);
    let mut manager = PassManager::new(1000);
    let report = manager.run(&mut function).unwrap();
    function.verify().unwrap();
    assert!(report.changed);
    assert!(report.ran(PassKind::ConstantFold));
    assert!(report.ran(PassKind::Dce));
    assert_eq!(ret_constant(&function), Some(Constant::Int(42)));
    assert_eq!(report.fuel_used + report.fuel_remaining, 1000);
}

#[test]
fn manager_kill_switch_disables_constant_folding() {
    let mut function = const_binary(BinOp::Add, 1, 2);
    let mut manager = PassManager::new(1000);
    manager.set_pass_enabled(PassKind::ConstantFold, false);
    let report = manager.run(&mut function).unwrap();
    function.verify().unwrap();
    assert!(!report.ran(PassKind::ConstantFold));
    let values = ret_values(&function);
    let kind = function
        .def_inst(values[0])
        .and_then(|inst| function.inst(inst))
        .map(|inst| inst.kind());
    assert!(matches!(kind, Some(InstKind::Binary { .. })));
}

#[test]
fn manager_stops_on_fuel_exhaustion() {
    let mut function = const_binary(BinOp::Add, 1, 2);
    let mut manager = PassManager::new(1);
    let report = manager.run(&mut function).unwrap();
    function.verify().unwrap();
    assert!(report.fuel_exhausted);
    assert_eq!(report.fuel_used, 1);
    assert!(report.run_count() <= 1);
}

#[test]
fn manager_reports_changes_made_before_fuel_exhaustion() {
    let mut builder = Builder::new("partial", LiveSet::empty(), &[Type::I32, Type::I32]);
    let a = builder.constant_int(Type::I32, 1).unwrap();
    let b = builder.constant_int(Type::I32, 2).unwrap();
    let first = builder.binary(BinOp::Add, a, b).unwrap();
    let c = builder.constant_int(Type::I32, 3).unwrap();
    let d = builder.constant_int(Type::I32, 4).unwrap();
    let second = builder.binary(BinOp::Mul, c, d).unwrap();
    let state = builder.all_home_state_map();
    builder.ret(vec![first, second], state).unwrap();
    let mut function = builder.finish();
    let mut manager = PassManager::new(3);
    let report = manager.run(&mut function).unwrap();
    function.verify().unwrap();
    assert!(report.fuel_exhausted);
    assert!(report.changed);
    assert_eq!(report.runs.len(), 1);
}

#[test]
fn manager_with_zero_fuel_does_nothing() {
    let mut function = const_binary(BinOp::Add, 1, 2);
    let mut manager = PassManager::new(0);
    let report = manager.run(&mut function).unwrap();
    function.verify().unwrap();
    assert!(report.fuel_exhausted);
    assert!(report.runs.is_empty());
    assert_eq!(ret_constant(&function), None);
}

#[test]
fn manager_with_zero_rounds_does_nothing() {
    let mut function = const_binary(BinOp::Add, 1, 2);
    let mut manager = PassManager::new(1000);
    manager.set_max_rounds(0);
    let report = manager.run(&mut function).unwrap();
    function.verify().unwrap();
    assert_eq!(report.rounds, 0);
    assert!(report.runs.is_empty());
    assert!(!report.fuel_exhausted);
}

#[test]
fn manager_kill_switch_all_off_keeps_ir_unchanged() {
    let mut function = const_binary(BinOp::Add, 1, 2);
    let before = function.to_text();
    let mut manager = PassManager::new(1000);
    manager.set_enabled(PassSet::none());
    let report = manager.run(&mut function).unwrap();
    assert!(!report.changed);
    assert!(report.runs.is_empty());
    assert_eq!(function.to_text(), before);
}

#[test]
fn selector_stub_verifies_then_reports_unimplemented() {
    let function = const_binary(BinOp::Add, 1, 2);
    let selector = InstructionSelector::new(&function, SelectionOptions::default());
    assert_eq!(selector.select(), Err(SelectError::Unimplemented));

    let invalid = Function::new("invalid", LiveSet::empty(), vec![]);
    let selector = InstructionSelector::new(&invalid, SelectionOptions::default());
    assert!(matches!(
        selector.select(),
        Err(SelectError::VerificationFailed(_))
    ));
}

#[test]
fn regalloc_stub_reports_unimplemented() {
    let mut allocator = Regalloc2Stub;
    let input = RegAllocInput {
        inst_count: 1,
        live_ranges: vec![LiveRange {
            class: RegClass::Gpr,
            begin: 0,
            end: 1,
            fixed: None,
            hint: None,
            rematerialisable: false,
        }],
        fixed_uses: vec![],
        exits: vec![ExitConstraint {
            guest: 0,
            host: rox_asm::Reg::RAX,
        }],
    };
    assert_eq!(
        allocator.allocate(&input),
        Err(RegAllocError::Unimplemented)
    );
}

// ---------------------------------------------------------------------------------------------
// Differential test: random IR through the pass pipeline, checked against a tiny interpreter.
// ---------------------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, limit: u64) -> u64 {
        if limit == 0 { 0 } else { self.next() % limit }
    }

    fn value(&mut self, values: &[ValueId]) -> ValueId {
        values[self.below(values.len() as u64) as usize]
    }
}

fn random_constant(rng: &mut Rng) -> u128 {
    match rng.below(6) {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => u128::from(u32::MAX),
        4 => u128::from(rng.next() as u32),
        _ => u128::from(rng.below(64) as u32),
    }
}

fn random_chain(builder: &mut Builder, rng: &mut Rng, seed: ValueId, rounds: usize) -> ValueId {
    let mut values = vec![seed];
    for _ in 0..3 {
        values.push(
            builder
                .constant_int(Type::I32, random_constant(rng))
                .unwrap(),
        );
    }
    let mut current = seed;
    for _ in 0..rounds {
        let choice = rng.below(9);
        let value = match choice {
            0 => {
                let lhs = rng.value(&values);
                let rhs = rng.value(&values);
                builder.binary(BinOp::Add, lhs, rhs).unwrap()
            }
            1 => {
                let lhs = rng.value(&values);
                let rhs = rng.value(&values);
                builder.binary(BinOp::Sub, lhs, rhs).unwrap()
            }
            2 => {
                let lhs = rng.value(&values);
                let rhs = rng.value(&values);
                builder.binary(BinOp::Mul, lhs, rhs).unwrap()
            }
            3 => {
                let lhs = rng.value(&values);
                let rhs = rng.value(&values);
                let op = match rng.below(4) {
                    0 => BinOp::And,
                    1 => BinOp::Or,
                    2 => BinOp::Xor,
                    _ => BinOp::Add,
                };
                builder.binary(op, lhs, rhs).unwrap()
            }
            4 => {
                let lhs = rng.value(&values);
                let rhs = rng.value(&values);
                let op = match rng.below(4) {
                    0 => BinOp::SDiv,
                    1 => BinOp::UDiv,
                    2 => BinOp::SRem,
                    _ => BinOp::URem,
                };
                builder.binary(op, lhs, rhs).unwrap()
            }
            5 => {
                let lhs = rng.value(&values);
                let amount = builder
                    .constant_int(Type::I32, u128::from(rng.below(40) as u32))
                    .unwrap();
                values.push(amount);
                let op = match rng.below(3) {
                    0 => rox_ir::ShiftOp::Shl,
                    1 => rox_ir::ShiftOp::Lshr,
                    _ => rox_ir::ShiftOp::Ashr,
                };
                builder.shift(op, lhs, amount).unwrap()
            }
            6 => {
                let lhs = rng.value(&values);
                let amount = builder
                    .constant_int(Type::I32, u128::from(rng.below(40) as u32))
                    .unwrap();
                values.push(amount);
                let op = if rng.below(2) == 0 {
                    rox_ir::RotateOp::Rotl
                } else {
                    rox_ir::RotateOp::Rotr
                };
                builder.rotate(op, lhs, amount).unwrap()
            }
            7 => {
                let lhs = rng.value(&values);
                builder.unary(rox_ir::UnaryOp::Not, lhs).unwrap()
            }
            _ => {
                let lhs = rng.value(&values);
                let rhs = rng.value(&values);
                let pred = match rng.below(6) {
                    0 => rox_ir::CmpPred::Eq,
                    1 => rox_ir::CmpPred::Ne,
                    2 => rox_ir::CmpPred::Slt,
                    3 => rox_ir::CmpPred::Ult,
                    4 => rox_ir::CmpPred::Sle,
                    _ => rox_ir::CmpPred::Ugt,
                };
                let cond = builder.compare(pred, lhs, rhs).unwrap();
                let then_value = rng.value(&values);
                let else_value = rng.value(&values);
                builder.select(cond, then_value, else_value).unwrap()
            }
        };
        values.push(value);
        current = value;
    }
    current
}

fn generate_function(seed: u64) -> Function {
    let mut rng = Rng::new(seed);
    let mut builder = Builder::new("diff", LiveSet::empty(), &[Type::I32]);
    let first = builder.add_param(Type::I32).unwrap();
    let second = builder.add_param(Type::I32).unwrap();
    let then_block = builder.create_block(&[Type::I32]);
    let else_block = builder.create_block(&[Type::I32]);
    let merge = builder.create_block(&[Type::I32]);

    let mut entry_values = vec![first, second];
    for _ in 0..3 {
        entry_values.push(
            builder
                .constant_int(Type::I32, random_constant(&mut rng))
                .unwrap(),
        );
    }
    let lhs = rng.value(&entry_values);
    let rhs = rng.value(&entry_values);
    let pred = match rng.below(6) {
        0 => rox_ir::CmpPred::Eq,
        1 => rox_ir::CmpPred::Ne,
        2 => rox_ir::CmpPred::Slt,
        3 => rox_ir::CmpPred::Ult,
        4 => rox_ir::CmpPred::Sle,
        _ => rox_ir::CmpPred::Ugt,
    };
    let cond = builder.compare(pred, lhs, rhs).unwrap();
    let then_arg = rng.value(&entry_values);
    let else_arg = rng.value(&entry_values);
    let state = builder.all_home_state_map();
    builder
        .cond_br(
            cond,
            then_block,
            vec![then_arg],
            else_block,
            vec![else_arg],
            state,
        )
        .unwrap();

    builder.switch_to(then_block).unwrap();
    let then_param = builder.function().block_params(then_block).unwrap()[0];
    let then_value = random_chain(&mut builder, &mut rng, then_param, 5);
    let state = builder.all_home_state_map();
    builder.br(merge, vec![then_value], state).unwrap();

    builder.switch_to(else_block).unwrap();
    let else_param = builder.function().block_params(else_block).unwrap()[0];
    let else_value = random_chain(&mut builder, &mut rng, else_param, 5);
    let state = builder.all_home_state_map();
    builder.br(merge, vec![else_value], state).unwrap();

    builder.switch_to(merge).unwrap();
    let merge_param = builder.function().block_params(merge).unwrap()[0];
    let state = builder.all_home_state_map();
    builder.ret(vec![merge_param], state).unwrap();
    builder.finish()
}

fn mask(value: u128, bits: u16) -> u128 {
    if bits >= 128 {
        value
    } else {
        value & ((1u128 << bits) - 1)
    }
}

fn sign_extend(value: u128, bits: u16) -> i128 {
    if bits >= 128 {
        value as i128
    } else {
        let shift = 128 - bits;
        ((value << shift) as i128) >> shift
    }
}

fn eval_bin(op: BinOp, a: u128, b: u128) -> u128 {
    let bits = 32;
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
        BinOp::SMulHigh => {
            let product = sign_extend(a, bits).wrapping_mul(sign_extend(b, bits));
            mask((product >> bits) as u128, bits)
        }
        BinOp::UMulHigh => mask(a.wrapping_mul(b) >> bits, bits),
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
    };
    mask(result, bits)
}

fn eval_shift(op: rox_ir::ShiftOp, value: u128, amount: u128) -> u128 {
    let bits = 32u32;
    let value = mask(value, 32);
    let amount = amount as u32;
    if amount >= bits {
        return match op {
            rox_ir::ShiftOp::Shl | rox_ir::ShiftOp::Lshr => 0,
            rox_ir::ShiftOp::Ashr => {
                if value & (1u128 << 31) != 0 {
                    0xffff_ffff
                } else {
                    0
                }
            }
        };
    }
    let result = match op {
        rox_ir::ShiftOp::Shl => value << amount,
        rox_ir::ShiftOp::Lshr => value >> amount,
        rox_ir::ShiftOp::Ashr => (sign_extend(value, 32) >> amount) as u128,
    };
    mask(result, 32)
}

fn eval_rotate(op: rox_ir::RotateOp, value: u128, amount: u128) -> u128 {
    let value = mask(value, 32);
    let amount = (amount % 32) as u32;
    if amount == 0 {
        return value;
    }
    let result = match op {
        rox_ir::RotateOp::Rotl => ((value << amount) | (value >> (32 - amount))) & 0xffff_ffff,
        rox_ir::RotateOp::Rotr => ((value >> amount) | (value << (32 - amount))) & 0xffff_ffff,
    };
    mask(result, 32)
}

fn eval_compare(pred: rox_ir::CmpPred, a: u128, b: u128) -> u128 {
    let a = mask(a, 32);
    let b = mask(b, 32);
    let result = match pred {
        rox_ir::CmpPred::Eq => a == b,
        rox_ir::CmpPred::Ne => a != b,
        rox_ir::CmpPred::Slt => sign_extend(a, 32) < sign_extend(b, 32),
        rox_ir::CmpPred::Sle => sign_extend(a, 32) <= sign_extend(b, 32),
        rox_ir::CmpPred::Sgt => sign_extend(a, 32) > sign_extend(b, 32),
        rox_ir::CmpPred::Sge => sign_extend(a, 32) >= sign_extend(b, 32),
        rox_ir::CmpPred::Ult => a < b,
        rox_ir::CmpPred::Ule => a <= b,
        rox_ir::CmpPred::Ugt => a > b,
        rox_ir::CmpPred::Uge => a >= b,
    };
    u128::from(u8::from(result))
}

fn eval_inst(function: &Function, kind: InstKind, slots: &[Option<u128>]) -> Option<u128> {
    match kind {
        InstKind::Constant(Constant::Int(value)) => Some(value),
        InstKind::Binary { op, lhs, rhs } => {
            let a = slots[lhs.index()]?;
            let b = slots[rhs.index()]?;
            Some(eval_bin(op, a, b))
        }
        InstKind::Unary { op, operand } => {
            let value = mask(slots[operand.index()]?, 32);
            Some(match op {
                rox_ir::UnaryOp::Not => mask(!value, 32),
                rox_ir::UnaryOp::Neg => mask(0u128.wrapping_sub(value), 32),
                rox_ir::UnaryOp::Clz => {
                    if value == 0 {
                        32
                    } else {
                        u128::from(32 - (128 - value.leading_zeros()))
                    }
                }
                rox_ir::UnaryOp::Rbit => mask(value.reverse_bits() >> 96, 32),
            })
        }
        InstKind::Shift { op, value, amount } => Some(eval_shift(
            op,
            slots[value.index()]?,
            slots[amount.index()]?,
        )),
        InstKind::Rotate { op, value, amount } => Some(eval_rotate(
            op,
            slots[value.index()]?,
            slots[amount.index()]?,
        )),
        InstKind::Compare { pred, lhs, rhs } => {
            Some(eval_compare(pred, slots[lhs.index()]?, slots[rhs.index()]?))
        }
        InstKind::Select {
            cond,
            then_value,
            else_value,
        } => {
            if slots[cond.index()]? & 1 != 0 {
                slots[then_value.index()]
            } else {
                slots[else_value.index()]
            }
        }
        InstKind::Cast { .. } | InstKind::Bitcast { .. } => None,
        _ => {
            let _ = function;
            None
        }
    }
}

fn interpret(function: &Function, args: &[u128]) -> Option<u128> {
    let mut slots: Vec<Option<u128>> = (0..function.value_count()).map(|_| None).collect();
    let mut block = function.entry();
    let mut incoming: Vec<u128> = args.to_vec();
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > 10_000 {
            return None;
        }
        let params = function.block_params(block)?.to_vec();
        if params.len() != incoming.len() {
            return None;
        }
        for (param, value) in params.iter().zip(incoming.iter()) {
            *slots.get_mut(param.index())? = Some(*value);
        }
        let insts = function.insts(block)?.to_vec();
        for inst in insts {
            let inst = function.inst(inst)?;
            if let Some(result) = inst.result() {
                let value = eval_inst(function, inst.kind(), &slots)?;
                *slots.get_mut(result.index())? = Some(value);
            }
        }
        match function.terminator(block)? {
            Terminator::Br { target, args, .. } => {
                incoming = bind_args(args, &slots)?;
                block = *target;
            }
            Terminator::CondBr {
                cond,
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                if slots[cond.index()]? & 1 != 0 {
                    incoming = bind_args(then_args, &slots)?;
                    block = *then_block;
                } else {
                    incoming = bind_args(else_args, &slots)?;
                    block = *else_block;
                }
            }
            Terminator::Ret { values, .. } => {
                return slots[values.first()?.index()];
            }
            _ => return None,
        }
    }
}

fn bind_args(args: &[ValueId], slots: &[Option<u128>]) -> Option<Vec<u128>> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        out.push(slots[arg.index()]?);
    }
    Some(out)
}

#[test]
fn differential_random_programs_through_pipeline() {
    for seed in 0..150u64 {
        let mut function = generate_function(seed);
        function.verify().unwrap();
        let args = [
            u128::from(seed.wrapping_mul(17) as u32),
            u128::from(seed.wrapping_mul(31).wrapping_add(5) as u32),
        ];
        let before = interpret(&function, &args).unwrap();
        let fuel = 1 + (seed.wrapping_mul(7919) % 500);
        let mut manager = PassManager::new(fuel);
        let report = manager.run(&mut function).unwrap();
        function.verify().unwrap();
        let after = interpret(&function, &args).unwrap();
        assert_eq!(
            before,
            after,
            "seed {seed} fuel {fuel} report {report}
{}",
            function.to_text()
        );
    }
}

#[test]
fn differential_kill_switch_subsets_preserve_semantics() {
    let subsets = [
        PassSet::all(),
        PassSet::all().without(PassKind::ConstantFold),
        PassSet::all().without(PassKind::Dce),
        PassSet::all().without(PassKind::Coalesce),
        PassSet::all().without(PassKind::FlagSink),
        PassSet::none().with(PassKind::ConstantFold),
    ];
    for seed in 0..40u64 {
        let prototype = generate_function(seed);
        let args = [u128::from(seed as u32), 3];
        let expected = interpret(&prototype, &args).unwrap();
        for set in subsets {
            let mut function = prototype.clone();
            let mut manager = PassManager::new(100_000);
            manager.set_enabled(set);
            manager.run(&mut function).unwrap();
            function.verify().unwrap();
            assert_eq!(
                interpret(&function, &args).unwrap(),
                expected,
                "seed {seed} set {set:?}"
            );
        }
    }
}

#[test]
fn differential_with_tiny_fuel_budgets() {
    for seed in 0..60u64 {
        let mut function = generate_function(seed + 1000);
        function.verify().unwrap();
        let args = [u128::from(seed as u32), 0xffff_ffff];
        let expected = interpret(&function, &args).unwrap();
        let mut manager = PassManager::new(seed % 9);
        let report = manager.run(&mut function).unwrap();
        function.verify().unwrap();
        assert_eq!(
            interpret(&function, &args).unwrap(),
            expected,
            "seed {seed}"
        );
        let _ = report;
    }
}
