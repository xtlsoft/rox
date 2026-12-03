//! Tests for the table lookup, widening/register shift and element-broadcast families.
//!
//! TBL/TBX, SSHLL/USHLL and SSHL/USHL are differential-tested against rox-interp, which
//! implements them. SHLL and DUP (element) are implemented by T2 but not by T0, so those two are
//! run on the IR evaluator and on generated code and pinned against values captured from
//! qemu-aarch64 instead.

mod common;

use common::*;
use rox_ir::{Builder, LiveSet, StateKey, VectorLane};
use rox_t2::backend::{
    AllocKind, BackendConfig, BackendError, CompiledRunner, ExitReason, compile_function,
};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

fn run(function: &rox_ir::Function, alloc: AllocKind, state: &mut rox_state::CpuState) -> u128 {
    let compiled = compile_function(function, &BackendConfig::new().with_alloc(alloc))
        .unwrap_or_else(|error| panic!("{}: {error}", alloc.name()));
    let runner = CompiledRunner::new(&compiled).unwrap();
    let exit = runner.run(state, &mut [0u8; 16]);
    assert_eq!(exit.reason, ExitReason::Dispatch);
    state.v[2]
}

/// Containers that make every lane distinct and include the signed and unsigned extremes.
fn containers(lane: VectorLane) -> [u128; 4] {
    let bits = u32::from(lane.bits());
    let element = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let mut mixed = 0u128;
    let mut negatives = 0u128;
    for index in 0..u32::from(lane.lanes()) {
        let shift = index * bits;
        let value = (index as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234;
        mixed |= (value & element) << shift;
        negatives |= ((element ^ (element >> 1)) | 1) << shift;
    }
    [0, element, mixed, negatives]
}

#[test]
fn widening_shifts_match_the_reference_at_every_lane_and_q() {
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S] {
        for (index, high) in [false, true].into_iter().enumerate() {
            for signed in [false, true] {
                for amount in 0..=u8::try_from(lane.bits()).unwrap() {
                    let mut b = Builder::new("vshll", LiveSet::empty(), &[]);
                    let source = b.get_state(StateKey::V(1)).unwrap();
                    let value = b
                        .vector_shift_long(lane, high, signed, amount, source)
                        .unwrap();
                    b.set_state(StateKey::V(2), value).unwrap();
                    let state = b.state_map(Vec::new());
                    b.unreachable(state).unwrap();
                    let function = b.finish();
                    function.verify().unwrap();

                    for input in containers(lane) {
                        let expected = eval_vector_shift_long(lane, high, signed, amount, input);
                        for alloc in ALLOCS {
                            let mut state = rox_state::CpuState::new();
                            state.v[1] = input;
                            assert_eq!(
                                run(&function, alloc, &mut state),
                                expected,
                                "{} {lane:?} high={high} signed={signed} amount={amount} case={index}",
                                alloc.name()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_widening_shift_from_64_bit_lanes_is_rejected() {
    let mut b = Builder::new("vshll-d", LiveSet::empty(), &[]);
    let source = b.get_state(StateKey::V(1)).unwrap();
    let value = b
        .vector_shift_long(VectorLane::D, false, false, 0, source)
        .unwrap();
    b.set_state(StateKey::V(2), value).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    assert!(b.finish().verify().is_err());
}

#[test]
fn register_shifts_match_the_reference_at_every_count() {
    // Every signed-byte count boundary: the positive and negative edges, one below and above the
    // lane width, zero and the extremes.
    let counts: [i8; 12] = [0, 1, 2, 7, 15, 31, 63, -1, -2, -8, -32, -64];
    for lane in [VectorLane::S, VectorLane::D] {
        for q in [false, true] {
            for signed in [false, true] {
                let mut b = Builder::new("vshl-reg", LiveSet::empty(), &[]);
                let value = b.get_state(StateKey::V(0)).unwrap();
                let amount = b.get_state(StateKey::V(1)).unwrap();
                let result = b.vector_shift_reg(lane, q, signed, value, amount).unwrap();
                b.set_state(StateKey::V(2), result).unwrap();
                let state = b.state_map(Vec::new());
                b.unreachable(state).unwrap();
                let function = b.finish();
                function.verify().unwrap();

                let bits = u32::from(lane.bits());
                for input in containers(lane) {
                    for count in counts {
                        // Pack the signed count into the low byte of every lane, leaving the rest
                        // of the lane's amount bits set so the "low byte only" rule is visible.
                        let mut amount = 0u128;
                        for index in 0..u32::from(lane.lanes()) {
                            let shift = index * bits;
                            let junk = if index % 2 == 0 {
                                0xffff_ff00u128
                            } else {
                                0x0000_00ff
                            };
                            amount |= ((count as u8 as u128) | (junk & 0xffff_ffff)) << shift;
                        }
                        let expected = eval_vector_shift_reg(lane, q, signed, input, amount);
                        for alloc in ALLOCS {
                            let mut state = rox_state::CpuState::new();
                            state.v[0] = input;
                            state.v[1] = amount;
                            assert_eq!(
                                run(&function, alloc, &mut state),
                                expected,
                                "{} {lane:?} q={q} signed={signed} count={count}",
                                alloc.name()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_register_shift_below_32_bit_lanes_is_refused_by_the_backend() {
    // AVX2 has no sub-dword per-lane variable shift. The lifter keeps those encodings in T0, and
    // hand-written IR gets a clean Unsupported error rather than an approximation.
    for lane in [VectorLane::B, VectorLane::H] {
        let mut b = Builder::new("vshl-reg-narrow", LiveSet::empty(), &[]);
        let value = b.get_state(StateKey::V(0)).unwrap();
        let amount = b.get_state(StateKey::V(1)).unwrap();
        let result = b.vector_shift_reg(lane, true, true, value, amount).unwrap();
        b.set_state(StateKey::V(2), result).unwrap();
        let state = b.state_map(Vec::new());
        b.unreachable(state).unwrap();
        let function = b.finish();
        function.verify().unwrap();
        match compile_function(&function, &BackendConfig::new()) {
            Err(BackendError::Unsupported(_)) => {}
            other => panic!("{lane:?} must be an unsupported lowering, got {other:?}"),
        }
    }
}

/// Runs the lifted region on the IR evaluator and on both allocators from the same initial
/// state and compares every GPR, V register and the data page.
fn require_compiled(words: &[u32], seed: u64) {
    let mem = code_memory(words);
    let region = lift_region(
        &mem,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap();
    let mut ir_state = initial_state(seed);
    let mut ir_mem = mem.clone();
    let ir_pc = run_ir(&region, &mut ir_state, &mut ir_mem).unwrap();
    for alloc in ALLOCS {
        let compiled = compile_function(
            &region.function,
            &BackendConfig::from_lifted_region(&region).with_alloc(alloc),
        )
        .unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = initial_state(seed);
        let mut memory = mem.clone();
        runner.run(&mut state, &mut memory.bytes);
        let context = format!("{} seed {seed}", alloc.name());
        assert_same_state(&ir_state, &state, ir_pc, state.pc, &context);
        assert_same_memory(&ir_mem, &memory, &context);
    }
}

#[test]
fn table_lookups_match_the_interpreter() {
    let mut words = Vec::new();
    for q in [false, true] {
        for count in 1..=4u32 {
            for extend in [false, true] {
                words.push(simd_tbl(q, extend, count, 1, 2, 0));
                words.push(simd_tbl(q, extend, count, 16, 2, 16));
                words.push(simd_tbl(q, extend, count, 30, 2, 31));
            }
        }
    }
    words.push(exit_branch());
    for seed in 0..8u64 {
        differential_region(&words, seed, 64).unwrap();
        require_compiled(&words, seed);
    }
}

#[test]
fn widening_immediate_shifts_and_register_shifts_match_the_interpreter() {
    let mut words = Vec::new();
    for q in [false, true] {
        for size in 0..3u32 {
            let esize = 8u32 << size;
            for shift in 0..esize {
                words.push(simd_shift_long(q, false, esize, shift, 1, 0));
                words.push(simd_shift_long(q, true, esize, shift, 1, 0));
            }
        }
        for size in 2..4u32 {
            if size == 3 && !q {
                continue;
            }
            for u in [false, true] {
                // SSHL .2d is excluded from the interpreter differential: rox-interp shifts the
                // sign-extended 64-bit pattern logically (sem::sign_extend is the identity at
                // 64 bits), so a negative lane gets no sign fill. It is pinned against qemu by
                // `sshl_2d_saturates_to_the_sign_fill_like_qemu` below; USHL .2d is exact and
                // stays in the differential.
                if size == 3 && !u {
                    continue;
                }
                words.push(simd_three_same(q, u, size, 2, 0x08, 1, 0));
                words.push(simd_three_same(q, u, size, 1, 0x08, 1, 1));
                words.push(simd_three_same(q, u, size, 2, 0x08, 2, 2));
            }
        }
    }
    words.push(exit_branch());
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    for seed in 0..8u64 {
        differential_region(&words, seed, 1024).unwrap();
        require_compiled(&words, seed);
    }
}

/// A lifted word run on the IR evaluator and on compiled code from both allocators, starting
/// from a caller-provided V state; returns the resulting V0.
fn run_lifted_word(word: u32, state: rox_state::CpuState) -> u128 {
    let words = [word, exit_branch()];
    let mem = code_memory(&words);
    let region = lift_region(
        &mem,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("lift {word:08x}: {error}"));
    let mut ir_mem = mem.clone();
    let mut ir_state = state;
    run_ir(&region, &mut ir_state, &mut ir_mem)
        .unwrap_or_else(|error| panic!("IR {word:08x}: {error}"));
    for alloc in ALLOCS {
        let compiled = compile_function(
            &region.function,
            &BackendConfig::from_lifted_region(&region).with_alloc(alloc),
        )
        .unwrap_or_else(|error| panic!("{} {word:08x}: {error}", alloc.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut compiled_mem = mem.clone();
        let mut compiled_state = state;
        runner.run(&mut compiled_state, &mut compiled_mem.bytes);
        assert_eq!(
            ir_state.v[0],
            compiled_state.v[0],
            "{} disagrees with the IR evaluator on {word:08x}",
            alloc.name()
        );
    }
    ir_state.v[0]
}

/// The V1 probe value both qemu-captured tables below used: low half `0x8899aabbccddeeff`,
/// high half `0x0011223344556677`.
const PROBE_V1: u128 = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeff;

#[test]
fn widening_long_shifts_match_the_values_qemu_produces() {
    // qemu-aarch64 output for each SHLL form on PROBE_V1.
    let cases = [
        (
            simd_shll(false, 0, 1, 0),
            0x8800_9900_aa00_bb00_cc00_dd00_ee00_ff00u128,
        ),
        (
            simd_shll(true, 0, 1, 0),
            0x0000_1100_2200_3300_4400_5500_6600_7700,
        ),
        (
            simd_shll(false, 1, 1, 0),
            0x8899_0000_aabb_0000_ccdd_0000_eeff_0000,
        ),
        (
            simd_shll(true, 1, 1, 0),
            0x0011_0000_2233_0000_4455_0000_6677_0000,
        ),
        (
            simd_shll(false, 2, 1, 0),
            0x8899_aabb_0000_0000_ccdd_eeff_0000_0000,
        ),
        (
            simd_shll(true, 2, 1, 0),
            0x0011_2233_0000_0000_4455_6677_0000_0000,
        ),
    ];
    for (word, expected) in cases {
        let mut state = rox_state::CpuState::new();
        state.v[1] = PROBE_V1;
        assert_eq!(run_lifted_word(word, state), expected, "word {word:08x}");
    }
}

#[test]
fn sshl_2d_saturates_to_the_sign_fill_like_qemu() {
    // qemu-aarch64: `sshl v0.2d, v1.2d, v2.2d` with every lane 0xec000000ec000000 and every
    // count byte 0xc1 (-63) produces all ones, the sign fill of a negative lane.
    let mut state = rox_state::CpuState::new();
    state.v[1] = 0xec00_0000_ec00_0000_ec00_0000_ec00_0000u128;
    state.v[2] = 0x0000_00c1_0000_00c1_0000_00c1_0000_00c1u128;
    let word = simd_three_same(true, false, 3, 2, 0x08, 1, 0);
    assert_eq!(
        run_lifted_word(word, state),
        u128::MAX,
        "sshl .2d must fill with the sign bit"
    );
    // The unsigned form shifts the same lanes logically.
    let word = simd_three_same(true, true, 3, 2, 0x08, 1, 0);
    assert_eq!(
        run_lifted_word(word, state),
        0x0000_0000_0000_0001_0000_0000_0000_0001u128,
        "ushl .2d must shift logically"
    );
}

#[test]
fn dup_element_matches_the_values_qemu_produces() {
    // qemu-aarch64 output for the DUP (element) forms on PROBE_V1.
    let cases = [
        (
            simd_dup_element(true, 0x07, 1, 0),
            u128::from(0xcccc_cccc_cccc_ccccu64) | (u128::from(0xcccc_cccc_cccc_ccccu64) << 64),
        ),
        (
            simd_dup_element(true, 0x0a, 1, 0),
            0xaabb_aabb_aabb_aabb_aabb_aabb_aabb_aabbu128,
        ),
        (
            simd_dup_element(true, 0x0c, 1, 0),
            0x8899_aabb_8899_aabb_8899_aabb_8899_aabbu128,
        ),
        (
            simd_dup_element(true, 0x18, 1, 0),
            0x0011_2233_4455_6677_0011_2233_4455_6677u128,
        ),
        (
            simd_dup_element(false, 0x0b, 1, 0),
            0xaaaa_aaaa_aaaa_aaaau128,
        ),
        (
            simd_dup_element(false, 0x1c, 1, 0),
            0x0011_2233_0011_2233u128,
        ),
    ];
    for (word, expected) in cases {
        let mut state = rox_state::CpuState::new();
        state.v[1] = PROBE_V1;
        assert_eq!(run_lifted_word(word, state), expected, "word {word:08x}");
    }
}
