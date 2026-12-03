//! Hand-built IR tests for the T2 stack-slot backend.
//!
//! These tests bypass the lifter and exercise the backend's semantics directly: every integer
//! width from 1 to 64, shifts at and beyond the width, every compare predicate, casts, the
//! generic and native NZCV producers, all condition codes, select, parallel edge copies and
//! narrow memory accesses. Each case builds a small verified function, runs it on generated
//! code, and compares against a Rust reference of the IR specification.

use rox_ir::{
    AtomicRmwOp, BinOp, Builder, CastOp, CmpPred, CondCode, FlagBinOp, FlagField, Function,
    LiveSet, MemAttrs, StateKey, Type, ValueId,
};
use rox_state::CpuState;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, ExitReason, compile_function};

const WIDTHS: [u16; 9] = [1, 7, 8, 16, 31, 32, 33, 63, 64];

fn mask(value: u128, bits: u16) -> u128 {
    if bits >= 128 {
        value
    } else {
        value & ((1u128 << bits) - 1)
    }
}

fn signed(value: u128, bits: u16) -> i128 {
    if bits >= 128 {
        value as i128
    } else {
        let shift = 128 - bits;
        ((value << shift) as i128) >> shift
    }
}

fn write_i64(b: &mut Builder, reg: u8, value: ValueId) {
    b.set_state(StateKey::Reg(reg), value).unwrap();
}

fn state_arg(b: &mut Builder, reg: u8, bits: u16) -> ValueId {
    let value = b.get_state(StateKey::Reg(reg)).unwrap();
    narrow(b, value, bits)
}

fn narrow(b: &mut Builder, value: ValueId, bits: u16) -> ValueId {
    if bits == 64 {
        value
    } else {
        b.cast(CastOp::Trunc, value, Type::int(bits).unwrap())
            .unwrap()
    }
}

fn widen(b: &mut Builder, value: ValueId, bits: u16) -> ValueId {
    if bits == 64 {
        value
    } else {
        b.cast(CastOp::Zext, value, Type::I64).unwrap()
    }
}

fn finish(b: &mut Builder) -> Function {
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.clone().finish();
    function.verify().unwrap();
    function
}

/// Runs a function through one allocator and returns the encoded exit.
fn execute(function: &Function, kind: AllocKind, state: &mut CpuState, mem: &mut [u8]) -> u64 {
    let config = BackendConfig::default().with_alloc(kind);
    let compiled = compile_function(function, &config).unwrap_or_else(|error| {
        panic!(
            "{} compile failed: {error}\n{}",
            kind.name(),
            function.to_text()
        )
    });
    let runner = CompiledRunner::new(&compiled).unwrap_or_else(|error| {
        panic!(
            "{} runner failed: {error}\n{}",
            kind.name(),
            function.to_text()
        )
    });
    let exit = runner.run(state, mem);
    assert_eq!(
        exit.reason,
        ExitReason::Dispatch,
        "{} exit {exit:?}: {}",
        kind.name(),
        function.to_text()
    );
    assert!((exit.site as usize) < compiled.exits.len().max(1));
    exit.encode()
}

/// Runs a function through both allocators and requires identical architectural effects.
///
/// The stack-slot path runs first on a copy of the input; linear scan then runs on the caller's
/// state and memory, and the two must agree field by field. That is the guarantee the kill switch
/// relies on.
fn run(function: &Function, state: &mut CpuState, mem: &mut [u8]) {
    let mut reference_state = *state;
    let mut reference_mem = mem.to_vec();
    let reference_exit = execute(
        function,
        AllocKind::StackSlots,
        &mut reference_state,
        &mut reference_mem,
    );
    let linear_exit = execute(function, AllocKind::LinearScan, state, mem);
    let context = function.to_text();
    assert_eq!(
        reference_exit, linear_exit,
        "allocators disagree on the exit: {context}"
    );
    assert_eq!(
        reference_state.x, state.x,
        "allocators disagree on the register file: {context}"
    );
    assert_eq!(
        reference_state.sp, state.sp,
        "allocators disagree on sp: {context}"
    );
    assert_eq!(
        reference_state.pc, state.pc,
        "allocators disagree on pc: {context}"
    );
    assert_eq!(
        reference_state.nzcv, state.nzcv,
        "allocators disagree on nzcv: {context}"
    );
    assert_eq!(
        reference_state.tpidr_el0, state.tpidr_el0,
        "allocators disagree on tpidr_el0: {context}"
    );
    assert_eq!(
        reference_state.fpcr, state.fpcr,
        "allocators disagree on fpcr: {context}"
    );
    assert_eq!(
        reference_state.exclusive_addr, state.exclusive_addr,
        "allocators disagree on exclusive_addr: {context}"
    );
    assert_eq!(
        reference_state.exclusive_value, state.exclusive_value,
        "allocators disagree on exclusive_value: {context}"
    );
    assert_eq!(
        reference_state.exclusive_size, state.exclusive_size,
        "allocators disagree on exclusive_size: {context}"
    );
    assert_eq!(
        reference_state.exclusive_valid, state.exclusive_valid,
        "allocators disagree on exclusive_valid: {context}"
    );
    assert_eq!(
        reference_mem, mem,
        "allocators disagree on memory: {context}"
    );
}

fn binary_function(op: BinOp, bits: u16) -> Function {
    let mut b = Builder::new("binary", LiveSet::empty(), &[]);
    let lhs = state_arg(&mut b, 0, bits);
    let rhs = state_arg(&mut b, 1, bits);
    let result = b.binary(op, lhs, rhs).unwrap();
    let result = widen(&mut b, result, bits);
    write_i64(&mut b, 10, result);
    finish(&mut b)
}

fn reference_binary(op: BinOp, bits: u16, lhs: u128, rhs: u128) -> u128 {
    let lhs = mask(lhs, bits);
    let rhs = mask(rhs, bits);
    mask(
        match op {
            BinOp::Add => lhs.wrapping_add(rhs),
            BinOp::Sub => lhs.wrapping_sub(rhs),
            BinOp::Mul => lhs.wrapping_mul(rhs),
            BinOp::And => lhs & rhs,
            BinOp::Or => lhs | rhs,
            BinOp::Xor => lhs ^ rhs,
            _ => unreachable!(),
        },
        bits,
    )
}

#[test]
fn binary_operations_all_widths() {
    let pairs = [
        0u128,
        1,
        2,
        u128::MAX,
        0x8000_0000_0000_0000u128,
        0x5a5a_5a5a_5a5a_5a5au128,
    ];
    let ops = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::And,
        BinOp::Or,
        BinOp::Xor,
    ];
    let mut cases = 0;
    for bits in WIDTHS {
        for op in ops {
            let function = binary_function(op, bits);
            for lhs in pairs {
                for rhs in pairs {
                    let mut state = CpuState::new();
                    state.x[0] = lhs as u64;
                    state.x[1] = rhs as u64;
                    let mut mem = [0u8; 16];
                    run(&function, &mut state, &mut mem);
                    assert_eq!(
                        u128::from(state.x[10]),
                        reference_binary(op, bits, lhs, rhs),
                        "{} at {bits} bits: {lhs:#x}, {rhs:#x}",
                        op.name()
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 9 * 6 * 36);
}

fn unary_reference(op: rox_ir::UnaryOp, bits: u16, value: u128) -> u128 {
    let value = mask(value, bits);
    match op {
        rox_ir::UnaryOp::Not => !value,
        rox_ir::UnaryOp::Neg => 0u128.wrapping_sub(value),
        rox_ir::UnaryOp::Clz => {
            if value == 0 {
                u128::from(bits)
            } else {
                u128::from(bits) - u128::from(128 - value.leading_zeros())
            }
        }
        rox_ir::UnaryOp::Rbit => {
            let reversed = value.reverse_bits();
            if bits >= 128 {
                reversed
            } else {
                reversed >> (128 - bits)
            }
        }
    }
}

fn unary_function(op: rox_ir::UnaryOp, bits: u16) -> Function {
    let mut b = Builder::new("unary", LiveSet::empty(), &[]);
    let value = state_arg(&mut b, 0, bits);
    let result = b.unary(op, value).unwrap();
    let result = widen(&mut b, result, bits);
    write_i64(&mut b, 10, result);
    finish(&mut b)
}

#[test]
fn unary_operations_all_widths() {
    let values = [
        0u128,
        1,
        0x8000_0000_0000_0000u128,
        0x5a5a_5a5a_5a5a_5a5au128,
    ];
    let mut cases = 0;
    for bits in WIDTHS {
        for op in [rox_ir::UnaryOp::Not, rox_ir::UnaryOp::Neg] {
            let function = unary_function(op, bits);
            for value in values {
                let mut state = CpuState::new();
                state.x[0] = value as u64;
                run(&function, &mut state, &mut [0u8; 16]);
                let expected = mask(unary_reference(op, bits, value), bits);
                assert_eq!(u128::from(state.x[10]), expected, "{op:?} at {bits} bits");
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 9 * 2 * 4);
}

#[test]
fn count_leading_zeros_and_bit_reverse_all_widths() {
    let values = [
        0u128,
        1,
        2,
        0x8000_0000_0000_0000,
        0x5a5a_5a5a_5a5a_5a5a,
        0xffff_ffff_ffff_ffff,
        0x0000_0000_8000_0001,
    ];
    let mut cases = 0;
    for bits in WIDTHS {
        for op in [rox_ir::UnaryOp::Clz, rox_ir::UnaryOp::Rbit] {
            let function = unary_function(op, bits);
            for value in values {
                let mut state = CpuState::new();
                state.x[0] = value as u64;
                run(&function, &mut state, &mut [0u8; 16]);
                assert_eq!(
                    u128::from(state.x[10]),
                    unary_reference(op, bits, value),
                    "{op:?} {value:#x} at {bits} bits"
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 9 * 2 * 7);
    // CLZ(0) is exactly the width at each width.
    for bits in WIDTHS {
        let function = unary_function(rox_ir::UnaryOp::Clz, bits);
        let mut state = CpuState::new();
        run(&function, &mut state, &mut [0u8; 16]);
        assert_eq!(u128::from(state.x[10]), u128::from(bits));
    }
}

fn reverse_bytes_function(bits: u16, group: u8) -> Function {
    let mut b = Builder::new("rev", LiveSet::empty(), &[]);
    let value = state_arg(&mut b, 0, bits);
    let result = b.reverse_bytes(value, group).unwrap();
    let result = widen(&mut b, result, bits);
    write_i64(&mut b, 10, result);
    finish(&mut b)
}

fn reference_reverse_bytes(bits: u16, value: u128, group: u8) -> u128 {
    let value = mask(value, bits);
    let bytes = u32::from(group);
    let group_bits = bytes * 8;
    let mut out = 0u128;
    let mut base = 0u32;
    while base < u32::from(bits) {
        for index in 0..bytes {
            let shift = base + index * 8;
            let byte = (value >> shift) & 0xff;
            out |= byte << (base + (bytes - 1 - index) * 8);
        }
        base += group_bits;
    }
    mask(out, bits)
}

#[test]
fn byte_reversal_reverses_within_every_group() {
    let values = [
        0u128,
        1,
        0x8000_0000_0000_0000,
        0x0123_4567_89ab_cdef,
        0xffff_ffff_ffff_ffff,
        0xff00_ff00_ff00_ff00,
    ];
    let mut cases = 0;
    for (bits, group) in [(16u16, 2u8), (32, 2), (32, 4), (64, 2), (64, 4), (64, 8)] {
        let function = reverse_bytes_function(bits, group);
        for value in values {
            let mut state = CpuState::new();
            state.x[0] = value as u64;
            run(&function, &mut state, &mut [0u8; 16]);
            assert_eq!(
                u128::from(state.x[10]),
                reference_reverse_bytes(bits, value, group),
                "rev{bits} group {group} {value:#x}"
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 6 * 6);
}

fn mul_high_function(signed: bool, bits: u16) -> Function {
    let mut b = Builder::new("mulhigh", LiveSet::empty(), &[]);
    let lhs = state_arg(&mut b, 0, bits);
    let rhs = state_arg(&mut b, 1, bits);
    let result = b.mul_high(signed, lhs, rhs).unwrap();
    let result = widen(&mut b, result, bits);
    write_i64(&mut b, 10, result);
    finish(&mut b)
}

fn reference_mul_high(signedness: bool, bits: u16, lhs: u128, rhs: u128) -> u128 {
    let lhs = mask(lhs, bits);
    let rhs = mask(rhs, bits);
    let product = if signedness {
        signed(lhs, bits).wrapping_mul(signed(rhs, bits))
    } else {
        lhs.wrapping_mul(rhs) as i128
    };
    mask((product >> bits) as u128, bits)
}

#[test]
fn high_multiply_matches_the_exact_product_all_widths() {
    let mut cases = 0;
    for bits in WIDTHS {
        let sign = 1u128 << (bits - 1);
        let all_ones = mask(u128::MAX, bits);
        let values = [
            0u128,
            1,
            2,
            sign,
            all_ones,
            mask(0x5a5a_5a5a_5a5a_5a5a, bits),
            sign | 1,
        ];
        for signedness in [false, true] {
            let function = mul_high_function(signedness, bits);
            for lhs in values {
                for rhs in values {
                    let mut state = CpuState::new();
                    state.x[0] = lhs as u64;
                    state.x[1] = rhs as u64;
                    run(&function, &mut state, &mut [0u8; 16]);
                    assert_eq!(
                        u128::from(state.x[10]),
                        reference_mul_high(signedness, bits, lhs, rhs),
                        "mul high signed={signedness} at {bits} bits: {lhs:#x} * {rhs:#x}"
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 9 * 2 * 7 * 7);
}

#[test]
fn count_and_bit_reverse_cover_every_width() {
    let mut cases = 0;
    for bits in 1..=64u16 {
        let sign = 1u128 << (bits - 1);
        let values = [
            0u128,
            1,
            sign,
            mask(u128::MAX, bits),
            mask(0x5a5a_5a5a_5a5a_5a5a, bits),
        ];
        for op in [rox_ir::UnaryOp::Clz, rox_ir::UnaryOp::Rbit] {
            let function = unary_function(op, bits);
            for value in values {
                let mut state = CpuState::new();
                state.x[0] = value as u64;
                run(&function, &mut state, &mut [0u8; 16]);
                assert_eq!(
                    u128::from(state.x[10]),
                    unary_reference(op, bits, value),
                    "{op:?} {value:#x} at {bits} bits"
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 64 * 2 * 5);
}

#[test]
fn high_multiply_covers_every_width() {
    let mut cases = 0;
    for bits in 1..=64u16 {
        let sign = 1u128 << (bits - 1);
        let values = [
            0u128,
            1,
            sign,
            mask(u128::MAX, bits),
            mask(0x5a5a_5a5a_5a5a_5a5a, bits),
        ];
        for signedness in [false, true] {
            let function = mul_high_function(signedness, bits);
            for lhs in values {
                for rhs in values {
                    let mut state = CpuState::new();
                    state.x[0] = lhs as u64;
                    state.x[1] = rhs as u64;
                    run(&function, &mut state, &mut [0u8; 16]);
                    assert_eq!(
                        u128::from(state.x[10]),
                        reference_mul_high(signedness, bits, lhs, rhs),
                        "mul high signed={signedness} at {bits} bits: {lhs:#x} * {rhs:#x}"
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 64 * 2 * 25);
}

#[test]
fn byte_reversal_covers_every_valid_width() {
    let values = [0u128, 1, 0x0123_4567_89ab_cdef, 0xffff_ffff_ffff_ffff];
    let mut cases = 0;
    for group in [2u8, 4, 8] {
        let step = u16::from(group) * 8;
        let mut bits = step;
        while bits <= 64 {
            let function = reverse_bytes_function(bits, group);
            for value in values {
                let mut state = CpuState::new();
                state.x[0] = value as u64;
                run(&function, &mut state, &mut [0u8; 16]);
                assert_eq!(
                    u128::from(state.x[10]),
                    reference_reverse_bytes(bits, value, group),
                    "rev of {bits} bits in {group}-byte groups: {value:#x}"
                );
                cases += 1;
            }
            bits += step;
        }
    }
    // 16/32/48/64 for 2-byte groups, 32/64 for 4-byte groups, 64 for 8-byte groups.
    assert_eq!(cases, (4 + 2 + 1) * 4);
}

#[test]
fn tpidr_el0_is_a_read_write_state_key() {
    let mut b = Builder::new("tpidr", LiveSet::empty(), &[]);
    let thread_pointer = b.get_state(StateKey::TpidrEl0).unwrap();
    b.set_state(StateKey::Reg(10), thread_pointer).unwrap();
    let value = b.get_state(StateKey::Reg(0)).unwrap();
    b.set_state(StateKey::TpidrEl0, value).unwrap();
    let function = finish(&mut b);

    let mut state = CpuState::new();
    state.tpidr_el0 = 0x0000_7fff_1234_5678;
    state.x[0] = 0xdead_beef_0000_0001;
    run(&function, &mut state, &mut [0u8; 16]);
    assert_eq!(state.x[10], 0x0000_7fff_1234_5678);
    assert_eq!(state.tpidr_el0, 0xdead_beef_0000_0001);
}

fn shift_function(op: rox_ir::ShiftOp, bits: u16, amount: u128) -> Function {
    let mut b = Builder::new("shift", LiveSet::empty(), &[]);
    let value = state_arg(&mut b, 0, bits);
    let amount = b.constant_int(Type::int(bits).unwrap(), amount).unwrap();
    let result = b.shift(op, value, amount).unwrap();
    let result = widen(&mut b, result, bits);
    write_i64(&mut b, 10, result);
    finish(&mut b)
}

fn reference_shift(op: rox_ir::ShiftOp, bits: u16, value: u128, amount: u128) -> u128 {
    let value = mask(value, bits);
    let amount = mask(amount, bits);
    if amount >= u128::from(bits) {
        return match op {
            rox_ir::ShiftOp::Ashr => {
                if value & (1u128 << (bits - 1)) != 0 {
                    mask(u128::MAX, bits)
                } else {
                    0
                }
            }
            _ => 0,
        };
    }
    let amount = amount as u32;
    mask(
        match op {
            rox_ir::ShiftOp::Shl => value << amount,
            rox_ir::ShiftOp::Lshr => value >> amount,
            rox_ir::ShiftOp::Ashr => (signed(value, bits) >> amount) as u128,
        },
        bits,
    )
}

fn reference_divrem(op: BinOp, bits: u16, lhs: u128, rhs: u128) -> u128 {
    let lhs = mask(lhs, bits);
    let rhs = mask(rhs, bits);
    if rhs == 0 {
        return 0;
    }
    mask(
        match op {
            BinOp::SDiv => signed(lhs, bits).wrapping_div(signed(rhs, bits)) as u128,
            BinOp::UDiv => lhs / rhs,
            BinOp::SRem => signed(lhs, bits).wrapping_rem(signed(rhs, bits)) as u128,
            BinOp::URem => lhs % rhs,
            _ => unreachable!(),
        },
        bits,
    )
}

fn divrem_values(bits: u16) -> [u128; 9] {
    let sign = 1u128 << (bits - 1);
    let all_ones = mask(u128::MAX, bits);
    [
        0,
        1,
        2,
        3,
        7,
        sign,
        all_ones,
        mask(0u128.wrapping_sub(7), bits),
        mask(0x5a5a_5a5a_5a5a_5a5a, bits),
    ]
}

#[test]
fn division_and_remainder_match_the_ir_reference() {
    let mut cases = 0;
    for bits in [8u16, 16, 32, 64] {
        let values = divrem_values(bits);
        for op in [BinOp::SDiv, BinOp::UDiv, BinOp::SRem, BinOp::URem] {
            let function = binary_function(op, bits);
            for lhs in values {
                for rhs in values {
                    let mut state = CpuState::new();
                    state.x[0] = lhs as u64;
                    state.x[1] = rhs as u64;
                    run(&function, &mut state, &mut [0u8; 16]);
                    assert_eq!(
                        u128::from(state.x[10]),
                        reference_divrem(op, bits, lhs, rhs),
                        "{} {lhs:#x} {rhs:#x} at {bits} bits",
                        op.name()
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 4 * 4 * 9 * 9);
}

#[test]
fn division_edge_cases_are_exact() {
    for bits in [8u16, 16, 32, 64] {
        let min = 1u128 << (bits - 1);
        let all_ones = mask(u128::MAX, bits);
        for op in [BinOp::SDiv, BinOp::UDiv, BinOp::SRem, BinOp::URem] {
            let function = binary_function(op, bits);
            for (lhs, rhs) in [
                (min, all_ones),
                (all_ones, 1),
                (all_ones, all_ones),
                (1, all_ones),
                (min, 1),
                (min - 1, min),
                (min, min),
                (0, 0),
                (1, 0),
            ] {
                let mut state = CpuState::new();
                state.x[0] = lhs as u64;
                state.x[1] = rhs as u64;
                run(&function, &mut state, &mut [0u8; 16]);
                assert_eq!(
                    u128::from(state.x[10]),
                    reference_divrem(op, bits, lhs, rhs),
                    "{} {lhs:#x} {rhs:#x} at {bits} bits",
                    op.name()
                );
                if rhs == 0 {
                    assert_eq!(state.x[10], 0, "{} by zero at {bits} bits", op.name());
                }
                if matches!(op, BinOp::SDiv | BinOp::SRem) && lhs == min && rhs == all_ones {
                    let expected = if op == BinOp::SDiv { min } else { 0 };
                    assert_eq!(
                        u128::from(state.x[10]),
                        expected,
                        "{} INT_MIN/-1 at {bits} bits",
                        op.name()
                    );
                }
            }
        }
    }
}

#[test]
fn division_random_pairs_match_the_ir_reference() {
    // A deterministic LCG keeps the differential reproducible without a rand dependency; the
    // fixed-value tests above already cover zero, INT_MIN/-1 and the other named edge cases.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for bits in [8u16, 16, 32, 64] {
        for op in [BinOp::SDiv, BinOp::UDiv, BinOp::SRem, BinOp::URem] {
            let function = binary_function(op, bits);
            for _ in 0..256 {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let lhs = mask(u128::from(seed), bits);
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let rhs = mask(u128::from(seed), bits);
                let mut state = CpuState::new();
                state.x[0] = lhs as u64;
                state.x[1] = rhs as u64;
                run(&function, &mut state, &mut [0u8; 16]);
                assert_eq!(
                    u128::from(state.x[10]),
                    reference_divrem(op, bits, lhs, rhs),
                    "{} {lhs:#x} {rhs:#x} at {bits} bits",
                    op.name()
                );
            }
        }
    }
}

#[test]
fn shifts_saturate_and_match_the_reference() {
    let values = [1u128, 0x8000_0000_0000_0000u128, 0x5a5a_5a5a_5a5a_5a5au128];
    let mut cases = 0;
    for bits in WIDTHS {
        for op in [
            rox_ir::ShiftOp::Shl,
            rox_ir::ShiftOp::Lshr,
            rox_ir::ShiftOp::Ashr,
        ] {
            for amount in [
                0u128,
                1,
                u128::from(bits - 1),
                u128::from(bits),
                u128::from(bits) + 3,
            ] {
                let function = shift_function(op, bits, amount);
                for value in values {
                    let mut state = CpuState::new();
                    state.x[0] = value as u64;
                    run(&function, &mut state, &mut [0u8; 16]);
                    assert_eq!(
                        u128::from(state.x[10]),
                        reference_shift(op, bits, value, amount),
                        "{op:?} {value:#x} by {amount} at {bits} bits"
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 9 * 3 * 5 * 3);
}

fn compare_function(pred: CmpPred, bits: u16) -> Function {
    let mut b = Builder::new("compare", LiveSet::empty(), &[]);
    let lhs = state_arg(&mut b, 0, bits);
    let rhs = state_arg(&mut b, 1, bits);
    let result = b.compare(pred, lhs, rhs).unwrap();
    let result = b.cast(CastOp::Zext, result, Type::I64).unwrap();
    write_i64(&mut b, 10, result);
    finish(&mut b)
}

fn reference_compare(pred: CmpPred, bits: u16, lhs: u128, rhs: u128) -> bool {
    let lhs = mask(lhs, bits);
    let rhs = mask(rhs, bits);
    let unsigned = |a: u128, b: u128| match pred {
        CmpPred::Eq => a == b,
        CmpPred::Ne => a != b,
        CmpPred::Ult => a < b,
        CmpPred::Ule => a <= b,
        CmpPred::Ugt => a > b,
        CmpPred::Uge => a >= b,
        _ => unreachable!(),
    };
    if pred.is_signed() {
        let a = signed(lhs, bits);
        let b = signed(rhs, bits);
        match pred {
            CmpPred::Slt => a < b,
            CmpPred::Sle => a <= b,
            CmpPred::Sgt => a > b,
            CmpPred::Sge => a >= b,
            _ => unreachable!(),
        }
    } else {
        unsigned(lhs, rhs)
    }
}

#[test]
fn every_compare_predicate_all_widths() {
    let preds = [
        CmpPred::Eq,
        CmpPred::Ne,
        CmpPred::Slt,
        CmpPred::Sle,
        CmpPred::Sgt,
        CmpPred::Sge,
        CmpPred::Ult,
        CmpPred::Ule,
        CmpPred::Ugt,
        CmpPred::Uge,
    ];
    let pairs = [
        (0u128, 0u128),
        (1, 2),
        (2, 1),
        (0x8000_0000_0000_0000, 1),
        (1, 0x8000_0000_0000_0000),
        (0x5555_5555_5555_5555, 0xaaaa_aaaa_aaaa_aaaa),
    ];
    let mut cases = 0;
    for bits in WIDTHS {
        for pred in preds {
            let function = compare_function(pred, bits);
            for (lhs, rhs) in pairs {
                let mut state = CpuState::new();
                state.x[0] = lhs as u64;
                state.x[1] = rhs as u64;
                run(&function, &mut state, &mut [0u8; 16]);
                assert_eq!(
                    state.x[10],
                    u64::from(reference_compare(pred, bits, lhs, rhs)),
                    "{} {lhs:#x} {rhs:#x} at {bits}",
                    pred.name()
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 9 * 10 * 6);
}

#[test]
fn casts_truncate_zero_extend_and_sign_extend() {
    for bits in WIDTHS {
        if bits == 64 {
            continue;
        }
        let mut b = Builder::new("casts", LiveSet::empty(), &[]);
        let source = b.get_state(StateKey::Reg(0)).unwrap();
        let truncated = b
            .cast(CastOp::Trunc, source, Type::int(bits).unwrap())
            .unwrap();
        let zero = b.cast(CastOp::Zext, truncated, Type::I64).unwrap();
        let sign = b.cast(CastOp::Sext, truncated, Type::I64).unwrap();
        write_i64(&mut b, 10, zero);
        write_i64(&mut b, 11, sign);
        let function = finish(&mut b);
        for value in [
            0u64,
            1,
            0x8000_0000_0000_0000,
            0xffff_ffff_ffff_ffff,
            0x5a5a_5a5a_5a5a_5a5a,
        ] {
            let mut state = CpuState::new();
            state.x[0] = value;
            run(&function, &mut state, &mut [0u8; 16]);
            assert_eq!(
                u128::from(state.x[10]),
                mask(u128::from(value), bits),
                "zext {value:#x} at {bits}"
            );
            assert_eq!(
                state.x[11] as i64 as i128,
                signed(mask(u128::from(value), bits), bits),
                "sext {value:#x} at {bits}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// NZCV
// ---------------------------------------------------------------------------

fn reference_nzcv_bin(op: FlagBinOp, bits: u16, lhs: u128, rhs: u128, carry: bool) -> u32 {
    let mask = mask(u128::MAX, bits);
    let lhs = lhs & mask;
    let rhs = rhs & mask;
    let (result, carry_out, overflow) = match op {
        FlagBinOp::Add => {
            let full = lhs + rhs + u128::from(carry);
            let result = full & mask;
            let carry_out = full > mask;
            let overflow = ((!(lhs ^ rhs) & (lhs ^ result)) & (1u128 << (bits - 1))) != 0;
            (result, carry_out, overflow)
        }
        FlagBinOp::Sub => {
            let borrow = if carry { 0 } else { 1 };
            let result = lhs.wrapping_sub(rhs).wrapping_sub(borrow) & mask;
            let carry_out = if borrow == 0 { lhs >= rhs } else { lhs > rhs };
            let overflow = (((lhs ^ rhs) & (lhs ^ result)) & (1u128 << (bits - 1))) != 0;
            (result, carry_out, overflow)
        }
    };
    let negative = result & (1u128 << (bits - 1)) != 0;
    (u32::from(negative) << 3)
        | (u32::from(result == 0) << 2)
        | (u32::from(carry_out) << 1)
        | u32::from(overflow)
}

fn reference_nzcv_logic(bits: u16, value: u128) -> u32 {
    let value = mask(value, bits);
    let negative = value & (1u128 << (bits - 1)) != 0;
    (u32::from(negative) << 3) | (u32::from(value == 0) << 2)
}

#[derive(Clone, Copy, Debug)]
enum Carry {
    None,
    Zero,
    One,
    Dynamic,
}

fn nzcv_bin_function(op: FlagBinOp, bits: u16, carry: Carry) -> Function {
    let mut b = Builder::new("flags", LiveSet::empty(), &[]);
    let lhs = state_arg(&mut b, 0, bits);
    let rhs = state_arg(&mut b, 1, bits);
    let carry = match carry {
        Carry::None => None,
        Carry::Zero => Some(b.constant_int(Type::I1, 0).unwrap()),
        Carry::One => Some(b.constant_int(Type::I1, 1).unwrap()),
        Carry::Dynamic => {
            let value = b.get_state(StateKey::Reg(2)).unwrap();
            Some(b.cast(CastOp::Trunc, value, Type::I1).unwrap())
        }
    };
    let flags = b.nzcv_from_bin(op, lhs, rhs, carry).unwrap();
    b.set_state(StateKey::Nzcv, flags).unwrap();
    finish(&mut b)
}

#[test]
fn nzcv_from_add_and_sub_all_widths_and_carry_inputs() {
    let pairs = [
        (0u128, 0u128),
        (1, 1),
        (0x8000_0000_0000_0000, 1),
        (u128::MAX, 1),
        (0x5555_5555_5555_5555, 0xaaaa_aaaa_aaaa_aaaa),
    ];
    let mut cases = 0;
    for bits in WIDTHS {
        for op in [FlagBinOp::Add, FlagBinOp::Sub] {
            for carry in [Carry::None, Carry::Zero, Carry::One, Carry::Dynamic] {
                let function = nzcv_bin_function(op, bits, carry);
                for (lhs, rhs) in pairs {
                    for carry_value in 0..2u64 {
                        let mut state = CpuState::new();
                        state.x[0] = lhs as u64;
                        state.x[1] = rhs as u64;
                        state.x[2] = carry_value;
                        run(&function, &mut state, &mut [0u8; 16]);
                        let carry_bool = match carry {
                            Carry::None | Carry::Zero => false,
                            Carry::One => true,
                            Carry::Dynamic => carry_value & 1 != 0,
                        };
                        assert_eq!(
                            (state.nzcv >> 28) & 0xf,
                            reference_nzcv_bin(op, bits, lhs, rhs, carry_bool),
                            "{} at {bits} bits, {lhs:#x} {rhs:#x} carry {carry:?}",
                            op.name()
                        );
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases >= 700, "only {cases} cases");
}

#[test]
fn nzcv_from_logic_all_widths() {
    let mut cases = 0;
    for bits in WIDTHS {
        let mut b = Builder::new("logic-flags", LiveSet::empty(), &[]);
        let value = state_arg(&mut b, 0, bits);
        let flags = b.nzcv_from_logic(value).unwrap();
        b.set_state(StateKey::Nzcv, flags).unwrap();
        let function = finish(&mut b);
        for value in [
            0u64,
            1,
            0x8000_0000_0000_0000,
            u64::MAX,
            0x5a5a_5a5a_5a5a_5a5a,
        ] {
            let mut state = CpuState::new();
            state.x[0] = value;
            run(&function, &mut state, &mut [0u8; 16]);
            assert_eq!(
                (state.nzcv >> 28) & 0xf,
                reference_nzcv_logic(bits, u128::from(value)),
                "logic flags at {bits} bits for {value:#x}"
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 9 * 5);
}

#[test]
fn nzcv_test_extracts_every_field() {
    for tuple in 0u32..16 {
        let mut b = Builder::new("nzcv-test", LiveSet::empty(), &[]);
        let nzcv = b.get_state(StateKey::Nzcv).unwrap();
        for (index, field) in [FlagField::N, FlagField::Z, FlagField::C, FlagField::V]
            .into_iter()
            .enumerate()
        {
            let bit = b.nzcv_test(nzcv, field).unwrap();
            let bit = b.cast(CastOp::Zext, bit, Type::I64).unwrap();
            write_i64(&mut b, 10 + index as u8, bit);
        }
        let function = finish(&mut b);
        let mut state = CpuState::new();
        state.nzcv = tuple << 28;
        run(&function, &mut state, &mut [0u8; 16]);
        assert_eq!(state.x[10], u64::from(tuple & 8 != 0), "N for {tuple}");
        assert_eq!(state.x[11], u64::from(tuple & 4 != 0), "Z for {tuple}");
        assert_eq!(state.x[12], u64::from(tuple & 2 != 0), "C for {tuple}");
        assert_eq!(state.x[13], u64::from(tuple & 1 != 0), "V for {tuple}");
    }
}

fn reference_cond(cond: CondCode, flags: u32) -> bool {
    let n = flags & 8 != 0;
    let z = flags & 4 != 0;
    let c = flags & 2 != 0;
    let v = flags & 1 != 0;
    match cond {
        CondCode::Eq => z,
        CondCode::Ne => !z,
        CondCode::Cs => c,
        CondCode::Cc => !c,
        CondCode::Mi => n,
        CondCode::Pl => !n,
        CondCode::Vs => v,
        CondCode::Vc => !v,
        CondCode::Hi => c && !z,
        CondCode::Ls => !c || z,
        CondCode::Ge => n == v,
        CondCode::Lt => n != v,
        CondCode::Gt => !z && (n == v),
        CondCode::Le => z || (n != v),
        CondCode::Al | CondCode::Nv => true,
    }
}

#[test]
fn every_condition_code_from_every_flag_tuple() {
    let codes = [
        CondCode::Eq,
        CondCode::Ne,
        CondCode::Cs,
        CondCode::Cc,
        CondCode::Mi,
        CondCode::Pl,
        CondCode::Vs,
        CondCode::Vc,
        CondCode::Hi,
        CondCode::Ls,
        CondCode::Ge,
        CondCode::Lt,
        CondCode::Gt,
        CondCode::Le,
        CondCode::Al,
        CondCode::Nv,
    ];
    let mut b = Builder::new("conds", LiveSet::empty(), &[]);
    let nzcv = b.get_state(StateKey::Nzcv).unwrap();
    for (index, code) in codes.iter().enumerate() {
        let value = b.cond(nzcv, *code).unwrap();
        let value = b.cast(CastOp::Zext, value, Type::I64).unwrap();
        write_i64(&mut b, 1 + index as u8, value);
    }
    let function = finish(&mut b);
    for tuple in 0u32..16 {
        let mut state = CpuState::new();
        state.nzcv = tuple << 28;
        run(&function, &mut state, &mut [0u8; 16]);
        for (index, code) in codes.iter().enumerate() {
            assert_eq!(
                state.x[1 + index],
                u64::from(reference_cond(*code, tuple)),
                "{code} for flags {tuple}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Select, parallel copies, memory and constants
// ---------------------------------------------------------------------------

#[test]
fn select_all_widths() {
    for bits in WIDTHS {
        let mut b = Builder::new("select", LiveSet::empty(), &[]);
        let then_value = state_arg(&mut b, 0, bits);
        let else_value = state_arg(&mut b, 1, bits);
        let condition = state_arg(&mut b, 2, 1);
        let result = b.select(condition, then_value, else_value).unwrap();
        let result = widen(&mut b, result, bits);
        write_i64(&mut b, 10, result);
        let function = finish(&mut b);
        for condition in [0u64, 1] {
            let mut state = CpuState::new();
            state.x[0] = 0x1111_2222_3333_4444;
            state.x[1] = 0x5555_6666_7777_8888;
            state.x[2] = condition;
            run(&function, &mut state, &mut [0u8; 16]);
            let selected = if condition != 0 {
                state.x[0]
            } else {
                state.x[1]
            };
            let expected = mask(u128::from(selected), bits) as u64;
            assert_eq!(state.x[10], expected);
        }
    }
}

#[test]
fn edge_parallel_copies_swap_and_rotate_parameters() {
    let mut b = Builder::new("swap", LiveSet::empty(), &[]);
    let join = b.create_block(&[Type::I64, Type::I64, Type::I64]);
    let x0 = b.get_state(StateKey::Reg(0)).unwrap();
    let x1 = b.get_state(StateKey::Reg(1)).unwrap();
    let x2 = b.get_state(StateKey::Reg(2)).unwrap();
    let state = b.state_map(Vec::new());
    // Rotate right: the new x0 gets old x2, new x1 gets old x0, new x2 gets old x1.
    b.br(join, vec![x2, x0, x1], state).unwrap();
    b.switch_to(join).unwrap();
    let params = b.function().block_params(join).unwrap().to_vec();
    for (index, param) in params.iter().enumerate() {
        write_i64(&mut b, index as u8, *param);
    }
    let function = finish(&mut b);
    let mut state = CpuState::new();
    state.x[0] = 11;
    state.x[1] = 22;
    state.x[2] = 33;
    run(&function, &mut state, &mut [0u8; 16]);
    assert_eq!((state.x[0], state.x[1], state.x[2]), (33, 11, 22));
}

#[test]
fn conditional_branch_join_uses_per_edge_parameters() {
    let mut b = Builder::new("join", LiveSet::empty(), &[]);
    let then_block = b.create_block(&[Type::I64]);
    let else_block = b.create_block(&[Type::I64]);
    let join = b.create_block(&[Type::I64]);
    let x0 = b.get_state(StateKey::Reg(0)).unwrap();
    let condition = state_arg(&mut b, 1, 1);
    let zero = b.constant_int(Type::I64, 0).unwrap();
    let one = b.constant_int(Type::I64, 1).unwrap();
    let state0 = b.state_map(Vec::new());
    b.cond_br(
        condition,
        then_block,
        vec![x0],
        else_block,
        vec![zero],
        state0,
    )
    .unwrap();
    b.switch_to(then_block).unwrap();
    let param = b.function().block_params(then_block).unwrap()[0];
    let ten = b.constant_int(Type::I64, 10).unwrap();
    let sum = b.binary(BinOp::Add, param, ten).unwrap();
    let state1 = b.state_map(Vec::new());
    b.br(join, vec![sum], state1).unwrap();
    b.switch_to(else_block).unwrap();
    let param = b.function().block_params(else_block).unwrap()[0];
    let state2 = b.state_map(Vec::new());
    b.br(join, vec![param], state2).unwrap();
    b.switch_to(join).unwrap();
    let param = b.function().block_params(join).unwrap()[0];
    let result = b.binary(BinOp::Add, param, one).unwrap();
    write_i64(&mut b, 2, result);
    let function = finish(&mut b);
    for (condition, expected) in [(1u64, 0x1111u64 + 10 + 1), (0, 1)] {
        let mut state = CpuState::new();
        state.x[0] = 0x1111;
        state.x[1] = condition;
        run(&function, &mut state, &mut [0u8; 16]);
        assert_eq!(state.x[2], expected, "condition {condition}");
    }
}

fn load_function(size: u8, signed: bool, result_ty: Type) -> Function {
    let mut b = Builder::new("load", LiveSet::empty(), &[]);
    let address = b.get_state(StateKey::Reg(0)).unwrap();
    let recovery = b.recovery_map(0x1000);
    let mut attrs = MemAttrs::new(size, recovery);
    if signed {
        attrs = attrs.signed();
    }
    let value = b.load(result_ty, address, attrs).unwrap();
    let value = widen(&mut b, value, result_ty.int_bits().unwrap());
    write_i64(&mut b, 10, value);
    finish(&mut b)
}

#[test]
fn narrow_loads_sign_and_zero_extend() {
    let mut mem = [0u8; 32];
    for (index, byte) in mem.iter_mut().enumerate() {
        *byte = (0x80u8).wrapping_add(index as u8 * 7);
    }
    let cases = [
        (1, false, Type::I32),
        (1, true, Type::I32),
        (2, false, Type::I32),
        (2, true, Type::I32),
        (4, false, Type::I32),
        (4, true, Type::I64),
        (8, false, Type::I64),
        (8, true, Type::I64),
    ];
    for (size, signed, result_ty) in cases {
        let function = load_function(size, signed, result_ty);
        for offset in [0u64, 3] {
            let mut state = CpuState::new();
            state.x[0] = offset;
            let mut buffer = mem;
            run(&function, &mut state, &mut buffer);
            let raw = u64::from_le_bytes(
                buffer[offset as usize..offset as usize + 8]
                    .try_into()
                    .unwrap(),
            );
            let mut expected = raw & mask(u64::MAX as u128, u16::from(size) * 8) as u64;
            if signed && (expected & (1 << (u16::from(size) * 8 - 1))) != 0 {
                expected |= !(mask(u64::MAX as u128, u16::from(size) * 8) as u64);
            }
            let result_bits = result_ty.int_bits().unwrap();
            let expected = u128::from(expected) & mask(u128::MAX, result_bits);
            assert_eq!(
                u128::from(state.x[10]),
                expected,
                "size {size} signed {signed} offset {offset}"
            );
        }
    }
}

#[test]
fn narrow_stores_write_the_low_bytes() {
    for size in [1u8, 2, 4, 8] {
        let mut b = Builder::new("store", LiveSet::empty(), &[]);
        let address = b.get_state(StateKey::Reg(0)).unwrap();
        let value = state_arg(&mut b, 1, u16::from(size) * 8);
        let recovery = b.recovery_map(0x1000);
        let attrs = MemAttrs::new(size, recovery);
        b.store(address, value, attrs).unwrap();
        let function = finish(&mut b);
        let mut state = CpuState::new();
        state.x[0] = 2;
        state.x[1] = 0xaabb_ccdd_eeff_0011;
        let mut mem = [0x5au8; 16];
        run(&function, &mut state, &mut mem);
        assert_eq!(&mem[..2], &[0x5a, 0x5a]);
        assert_eq!(
            &mem[2..2 + usize::from(size)],
            &0xaabb_ccdd_eeff_0011u64.to_le_bytes()[..usize::from(size)]
        );
        assert_eq!(
            &mem[2 + usize::from(size)..],
            &[0x5a; 16][..14 - usize::from(size)]
        );
    }
}

#[test]
fn integer_constants_are_canonicalised_to_their_width() {
    let mut b = Builder::new("consts", LiveSet::empty(), &[]);
    let wide = b.constant_int(Type::I64, u128::from(u64::MAX)).unwrap();
    let odd = b.constant_int(Type::int(7).unwrap(), 0xff).unwrap();
    let odd = b.cast(CastOp::Zext, odd, Type::I64).unwrap();
    write_i64(&mut b, 10, wide);
    write_i64(&mut b, 11, odd);
    let function = finish(&mut b);
    let mut state = CpuState::new();
    run(&function, &mut state, &mut [0u8; 16]);
    assert_eq!(state.x[10], u64::MAX);
    assert_eq!(state.x[11], 0x7f);
}

// ---------------------------------------------------------------------------
// Atomics and exclusives (hand-built IR)
// ---------------------------------------------------------------------------

const ATOMIC_DATA: u64 = 0x8000;

fn width_mask(size: u8) -> u64 {
    if size == 8 {
        u64::MAX
    } else {
        (1u64 << (u32::from(size) * 8)) - 1
    }
}

fn sign_extend64(value: u64, size: u8) -> i64 {
    let bits = u32::from(size) * 8;
    if bits == 64 {
        value as i64
    } else {
        let shift = 64 - bits;
        ((value << shift) as i64) >> shift
    }
}

fn atomic_reference(op: AtomicRmwOp, size: u8, old: u64, operand: u64, new: u64) -> u64 {
    let mask = width_mask(size);
    match op {
        AtomicRmwOp::Add => old.wrapping_add(operand) & mask,
        AtomicRmwOp::Clr => old & !operand & mask,
        AtomicRmwOp::Set => old | operand,
        AtomicRmwOp::Eor => old ^ operand,
        AtomicRmwOp::Swap => operand,
        AtomicRmwOp::SMax => {
            (sign_extend64(old, size).max(sign_extend64(operand, size)) as u64) & mask
        }
        AtomicRmwOp::SMin => {
            (sign_extend64(old, size).min(sign_extend64(operand, size)) as u64) & mask
        }
        AtomicRmwOp::UMax => old.max(operand),
        AtomicRmwOp::UMin => old.min(operand),
        AtomicRmwOp::Cas => {
            if old == operand {
                new
            } else {
                old
            }
        }
        AtomicRmwOp::Casp => old,
    }
}

fn read_guest(mem: &[u8], addr: u64, size: u8) -> u64 {
    let mut value = 0u64;
    for index in 0..u64::from(size) {
        value |= u64::from(mem[(addr + index) as usize]) << (index * 8);
    }
    value
}

#[test]
fn hand_built_atomic_rmw_matches_reference() {
    let ops = [
        AtomicRmwOp::Add,
        AtomicRmwOp::Clr,
        AtomicRmwOp::Set,
        AtomicRmwOp::Eor,
        AtomicRmwOp::Swap,
        AtomicRmwOp::SMax,
        AtomicRmwOp::SMin,
        AtomicRmwOp::UMax,
        AtomicRmwOp::UMin,
        AtomicRmwOp::Cas,
    ];
    for op in ops {
        for size in [1u8, 2, 4, 8] {
            // Deterministic nontrivial memory: byte i is 0x80 + 0x11*i.
            let mut memory = vec![0u8; 0x10000];
            for index in 0..8usize {
                memory[ATOMIC_DATA as usize + index] = 0x80u8.wrapping_add((index * 0x11) as u8);
            }
            let old = read_guest(&memory, ATOMIC_DATA, size);
            let operand = 0x0f0e_0d0c_0b0a_0908u64 & width_mask(size);
            let replacement = 0x1122_3344_5566_7788u64 & width_mask(size);
            let expected_old = old;
            let expected_new = atomic_reference(op, size, old, operand, replacement);

            let mut b = Builder::new("atomic", LiveSet::empty(), &[]);
            let addr = b.get_state(StateKey::Reg(0)).unwrap();
            let rs = b.get_state(StateKey::Reg(1)).unwrap();
            let rt = op
                .is_compare_swap()
                .then(|| b.get_state(StateKey::Reg(2)).unwrap());
            let recovery = b.recovery_map(ATOMIC_DATA);
            let old = b
                .atomic_rmw(op, Type::I64, addr, rs, rt, MemAttrs::new(size, recovery))
                .unwrap();
            b.set_state(StateKey::Reg(10), old).unwrap();
            let function = finish(&mut b);

            let mut state = CpuState::new();
            state.x[0] = ATOMIC_DATA;
            state.x[1] = operand;
            state.x[2] = replacement;
            run(&function, &mut state, &mut memory);

            assert_eq!(
                state.x[10],
                expected_old,
                "{op:?}.{size}: wrong old value\n{}",
                function.to_text()
            );
            assert_eq!(
                read_guest(&memory, ATOMIC_DATA, size),
                expected_new,
                "{op:?}.{size}: wrong memory effect\n{}",
                function.to_text()
            );
        }
    }
}

#[test]
fn hand_built_casp_matches_reference() {
    for size in [4u8, 8] {
        for succeed in [false, true] {
            let mut memory = vec![0u8; 0x10000];
            let old0 = 0x1111_2222_3333_4444u64 & width_mask(size);
            let old1 = 0x5555_6666_7777_8888u64 & width_mask(size);
            for index in 0..u64::from(size) {
                memory[(ATOMIC_DATA + index) as usize] = (old0 >> (index * 8)) as u8;
                memory[(ATOMIC_DATA + u64::from(size) + index) as usize] =
                    (old1 >> (index * 8)) as u8;
            }
            let (expected0, expected1) = if succeed { (old0, old1) } else { (0x1, 0x2) };
            let new0 = 0xaaaa_bbbb_cccc_ddddu64 & width_mask(size);
            let new1 = 0xeeee_ffff_0000_1111u64 & width_mask(size);
            let packed_old = if size == 8 {
                u128::from(old0) | (u128::from(old1) << 64)
            } else {
                u128::from(old0 | (old1 << 32))
            };
            let packed_expected = if size == 8 {
                u128::from(expected0) | (u128::from(expected1) << 64)
            } else {
                u128::from(expected0 | (expected1 << 32))
            };
            let packed_new = if size == 8 {
                u128::from(new0) | (u128::from(new1) << 64)
            } else {
                u128::from(new0 | (new1 << 32))
            };

            let mut b = Builder::new("casp", LiveSet::empty(), &[]);
            let addr = b.get_state(StateKey::Reg(0)).unwrap();
            let expected = b.constant_int(Type::I128, packed_expected).unwrap();
            let replacement = b.constant_int(Type::I128, packed_new).unwrap();
            let recovery = b.recovery_map(ATOMIC_DATA);
            let old = b
                .atomic_rmw(
                    AtomicRmwOp::Casp,
                    Type::I128,
                    addr,
                    expected,
                    Some(replacement),
                    MemAttrs::new(size, recovery),
                )
                .unwrap();
            let out = b
                .constant_int(Type::I64, (ATOMIC_DATA + 0x100) as u128)
                .unwrap();
            let out_recovery = b.recovery_map(ATOMIC_DATA + 0x100);
            b.store(out, old, MemAttrs::new(16, out_recovery)).unwrap();
            let function = finish(&mut b);

            let mut state = CpuState::new();
            state.x[0] = ATOMIC_DATA;
            run(&function, &mut state, &mut memory);

            assert_eq!(
                read_guest(&memory, ATOMIC_DATA + 0x100, 8),
                packed_old as u64,
                "CASP.{size}.succeed={succeed}: low old word\n{}",
                function.to_text()
            );
            assert_eq!(
                read_guest(&memory, ATOMIC_DATA + 0x108, 8),
                (packed_old >> 64) as u64,
                "CASP.{size}.succeed={succeed}: high old word\n{}",
                function.to_text()
            );
            let (want0, want1) = if succeed { (new0, new1) } else { (old0, old1) };
            assert_eq!(
                read_guest(&memory, ATOMIC_DATA, size),
                want0,
                "CASP.{size}.succeed={succeed}: element 0\n{}",
                function.to_text()
            );
            assert_eq!(
                read_guest(&memory, ATOMIC_DATA + u64::from(size), size),
                want1,
                "CASP.{size}.succeed={succeed}: element 1\n{}",
                function.to_text()
            );
        }
    }
}

#[test]
fn hand_built_exclusive_load_store_updates_the_monitor() {
    for failure in [false, true] {
        for size in [1u8, 2, 4, 8] {
            let mut memory = vec![0u8; 0x10000];
            let value = 0x8877_6655_4433_2211u64 & width_mask(size);
            for index in 0..u64::from(size) {
                memory[(ATOMIC_DATA + index) as usize] = (value >> (index * 8)) as u8;
            }
            let mut b = Builder::new("exclusive", LiveSet::empty(), &[]);
            let addr = b.get_state(StateKey::Reg(0)).unwrap();
            let recovery = b.recovery_map(ATOMIC_DATA);
            let loaded = b
                .exclusive_load(addr, MemAttrs::new(size, recovery))
                .unwrap();
            b.set_state(StateKey::Reg(10), loaded).unwrap();
            if failure {
                // Clobber the monitored value between the two instructions.
                let clobber = b.constant_int(Type::I64, 0xdead_beef).unwrap();
                let clobber_addr = b.constant_int(Type::I64, ATOMIC_DATA as u128).unwrap();
                let clobber_recovery = b.recovery_map(ATOMIC_DATA);
                b.store(clobber_addr, clobber, MemAttrs::new(8, clobber_recovery))
                    .unwrap();
            }
            let stored = b.get_state(StateKey::Reg(1)).unwrap();
            let status = b
                .exclusive_store(addr, stored, MemAttrs::new(size, recovery))
                .unwrap();
            let status = b.cast(CastOp::Zext, status, Type::I64).unwrap();
            b.set_state(StateKey::Reg(11), status).unwrap();
            let function = finish(&mut b);

            let mut state = CpuState::new();
            state.x[0] = ATOMIC_DATA;
            state.x[1] = 0x0102_0304_0506_0708u64 & width_mask(size);
            run(&function, &mut state, &mut memory);

            assert_eq!(state.x[10], value, "size {size}: loaded value");
            assert_eq!(
                state.x[11],
                u64::from(failure),
                "size {size}: status; monitor was {}",
                if failure { "clobbered" } else { "valid" }
            );
            let expected_memory = if failure {
                0xdead_beef & width_mask(size)
            } else {
                state.x[1] & width_mask(size)
            };
            assert_eq!(
                read_guest(&memory, ATOMIC_DATA, size),
                expected_memory,
                "size {size}: memory effect\n{}",
                function.to_text()
            );
            assert!(
                !state.exclusive_valid,
                "size {size}: monitor must be cleared"
            );
        }
    }
}
