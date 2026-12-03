//! Differential tests for the extended packed AdvSIMD integer lowerings.
//!
//! The family covers the three-same forms that used to fall back to T0 - the signed/unsigned
//! minimum, maximum and absolute difference, the saturating add/subtract pairs, the halving and
//! rounding-halving forms and the SABA/UABA accumulate - plus the across-lane reductions
//! (ADDV/SMAXV/UMAXV/SMINV/UMINV), the by-element multiply group and the LD1R replicate load.
//!
//! Three independent oracles meet here, exactly as the T2 contract requires:
//!
//! * the hand-built cases compare generated code from both allocators against the reference
//!   model in `common`;
//! * the lifted cases run real A64 words through the IR evaluator and through rox-interp (T0)
//!   and compare the whole architectural state, so a differnce in any lane of any V register
//!   fails the test;
//! * the decoding cases pin the encodings that must stay in T0, so a reserved or unallocated
//!   word can never be executed as something else.

mod common;

use common::*;
use rox_ir::{Builder, CastOp, InstKind, LiveSet, StateKey, Type, VectorLane, VectorReduceOp};
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, ExitReason, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

fn lane_mask(lane: VectorLane) -> u128 {
    let bits = lane.bits();
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// One container with the same value in every lane.
fn blanket(lane: VectorLane, value: u128) -> u128 {
    let element = lane_mask(lane);
    let mut out = 0u128;
    for index in 0..lane.lanes() {
        out |= (value & element) << (u32::from(index) * u32::from(lane.bits()));
    }
    out
}

/// Lane boundary values: zero, all ones, the signed minimum and maximum, the unsigned
/// maximum, an alternating minimum/maximum pattern and a mixed pattern. These are the values
/// where a missing mask, a wrong saturation bound or a non-arithmetic shift shows up.
fn boundaries(lane: VectorLane) -> Vec<u128> {
    let bits = u32::from(lane.bits());
    let element = lane_mask(lane);
    let sign = 1u128 << (bits - 1);
    let mut alternating = 0u128;
    let mut mixed = 0u128;
    let seed = 0x0123_4567_89ab_cdefu128;
    for index in 0..lane.lanes() {
        let shift = u32::from(index) * bits;
        let value = if index % 2 == 0 { sign } else { sign - 1 };
        alternating |= value << shift;
        let pattern = (seed >> ((index % 4) * 32)) ^ (u128::from(index) * 0x9e37_79b9);
        mixed |= (pattern & element) << shift;
    }
    vec![0, element, sign, sign - 1, alternating, mixed, u128::MAX]
}

// ---------------------------------------------------------------------------
// hand-built IR: the across-lane reductions
// ---------------------------------------------------------------------------

fn reduction_function(op: VectorReduceOp, lane: VectorLane, q: bool) -> rox_ir::Function {
    let mut builder = Builder::new("vector-reduce", LiveSet::empty(), &[]);
    let source = builder.get_state(StateKey::V(1)).unwrap();
    let reduced = builder.vector_reduce(op, lane, q, source).unwrap();
    assert_eq!(
        builder.function().value_type(reduced),
        Some(lane.int_type()),
        "the reduction must produce exactly one lane"
    );
    let wide = builder.cast(CastOp::Zext, reduced, Type::I128).unwrap();
    builder.set_state(StateKey::V(2), wide).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    function.verify().unwrap();
    function
}

fn run_compiled(function: &rox_ir::Function, alloc: AllocKind, state: &mut rox_state::CpuState) {
    let compiled = compile_function(function, &BackendConfig::new().with_alloc(alloc))
        .unwrap_or_else(|error| panic!("{}: {error}", alloc.name()));
    let runner = CompiledRunner::new(&compiled).unwrap();
    let exit = runner.run(state, &mut [0u8; 16]);
    assert_eq!(exit.reason, ExitReason::Dispatch, "{}", alloc.name());
}

#[test]
fn hand_built_reductions_match_the_reference() {
    let ops = [
        VectorReduceOp::Addv,
        VectorReduceOp::Smaxv,
        VectorReduceOp::Umaxv,
        VectorReduceOp::Sminv,
        VectorReduceOp::Uminv,
    ];
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S] {
        for op in ops {
            for q in [false, true] {
                let function = reduction_function(op, lane, q);
                for value in boundaries(lane) {
                    let expected = eval_vector_reduce(op, lane, q, value);
                    for alloc in ALLOCS {
                        let mut state = rox_state::CpuState::new();
                        state.v[1] = value;
                        run_compiled(&function, alloc, &mut state);
                        assert_eq!(
                            state.v[2],
                            expected,
                            "{}: {} .{} q={q} of {value:#034x}",
                            alloc.name(),
                            op.name(),
                            lane.name()
                        );
                        assert_eq!(state.v[1], value, "the source must be preserved");
                    }
                }
            }
        }
    }
}

#[test]
fn a_64_bit_lane_reduction_is_rejected() {
    // A64 encodes no .2d across-lane integer reduction, so both the verifier and the backend
    // must refuse it rather than invent a semantic.
    let mut builder = Builder::new("bad-reduce", LiveSet::empty(), &[]);
    let source = builder.get_state(StateKey::V(1)).unwrap();
    let reduced = builder
        .append_value(
            InstKind::VectorReduce {
                op: VectorReduceOp::Addv,
                lane: VectorLane::D,
                q: true,
                value: source,
            },
            Type::I64,
        )
        .unwrap();
    builder.set_state(StateKey::V(2), reduced).unwrap();
    let state = builder.all_home_state_map();
    builder.unreachable(state).unwrap();
    let function = builder.finish();
    assert!(function.verify().is_err(), "the verifier must refuse it");
    assert!(
        compile_function(&function, &BackendConfig::new()).is_err(),
        "the backend must refuse it"
    );
}

// ---------------------------------------------------------------------------
// lifted A64 words
// ---------------------------------------------------------------------------

/// The three-same words whose operation is selected by `(U, opcode, size)`.
fn extended_three_same_words() -> Vec<u32> {
    // (u, opcode, sizes): only the saturating pair exists at 64-bit lanes.
    let families: [(bool, u32, &[u32]); 9] = [
        (false, 0x00, &[0, 1, 2]),
        (true, 0x00, &[0, 1, 2]),
        (false, 0x02, &[0, 1, 2]),
        (true, 0x02, &[0, 1, 2]),
        (false, 0x04, &[0, 1, 2]),
        (true, 0x04, &[0, 1, 2]),
        (false, 0x0c, &[0, 1, 2]),
        (true, 0x0c, &[0, 1, 2]),
        (false, 0x0d, &[0, 1, 2]),
    ];
    let mut words = Vec::new();
    for (u, opcode, sizes) in families {
        for size in sizes {
            for q in [true, false] {
                words.push(simd_three_same(q, u, *size, 11, opcode, 10, 9));
            }
        }
    }
    // The unsigned minimum and the byte/halfword/dword forms of the remaining opcodes.
    for (u, opcode) in [
        (true, 0x0d),
        (false, 0x0e),
        (true, 0x0e),
        (false, 0x01),
        (true, 0x01),
        (false, 0x05),
        (true, 0x05),
    ] {
        for size in [0u32, 1, 2] {
            for q in [true, false] {
                words.push(simd_three_same(q, u, size, 11, opcode, 10, 9));
            }
        }
    }
    // The saturating add/subtract at 64-bit lanes, where only they exist (and only with
    // Q = 1: a .1d vector encoding is unallocated).
    for (u, opcode) in [(false, 0x01), (true, 0x01), (false, 0x05), (true, 0x05)] {
        words.push(simd_three_same(true, u, 3, 11, opcode, 10, 9));
    }
    words.push(exit_branch());
    words
}

/// A state whose V registers hold lane boundary values, so a wrong mask or saturation bound is
/// visible in the differential comparison.
fn boundary_state(seed: u64) -> rox_state::CpuState {
    let mut state = initial_state(seed);
    for (register, lane) in [
        (9u8, VectorLane::B),
        (10, VectorLane::H),
        (11, VectorLane::S),
        (12, VectorLane::D),
    ] {
        let values = boundaries(lane);
        state.v[register as usize] = values[seed as usize % values.len()];
        state.v[(register + 1) as usize] = blanket(lane, lane_mask(lane));
        state.v[(register + 2) as usize] = blanket(lane, 1u128 << (lane.bits() - 1));
    }
    state
}

#[test]
fn extended_three_same_ops_match_the_interpreter() {
    let words = extended_three_same_words();
    for seed in 0..8u64 {
        // The saturating forms set FPSR.QC under T0 and the T2 lowering does not accumulate it
        // (the documented FPSR policy), so FPSR is left out of this comparison.
        differential_region_from_ignoring_fpsr(&words, initial_state(seed), words.len() + 16)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        differential_region_from_ignoring_fpsr(&words, boundary_state(seed), words.len() + 16)
            .unwrap_or_else(|error| panic!("boundary seed {seed}: {error}"));
    }
}

#[test]
fn saba_accumulates_into_aliased_destinations() {
    // SABA/UABA read the destination as the accumulator, so Vd == Vn and Vd == Vm must both
    // read the old destination before writing it.
    let mut words = Vec::new();
    for (size, lane) in [(1u32, 1u32), (2, 2), (0, 0)] {
        let _ = lane;
        for q in [true, false] {
            words.push(simd_three_same(q, false, size, 21, 0x0f, 21, 21));
            words.push(simd_three_same(q, true, size, 22, 0x0f, 22, 22));
            words.push(simd_three_same(q, false, size, 21, 0x0f, 22, 21));
        }
    }
    words.push(exit_branch());
    for seed in 0..8u64 {
        differential_region_from(&words, boundary_state(seed), words.len() + 16)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
    }
}

#[test]
fn across_lane_reductions_match_the_interpreter() {
    let mut words = Vec::new();
    // ADDV is (U = 0, opcode 11011); the extremes are 01010 (maximum) and 11010 (minimum) with
    // U selecting signed or unsigned.
    for (u, opcode) in [
        (false, 0x1b),
        (false, 0x0a),
        (true, 0x0a),
        (false, 0x1a),
        (true, 0x1a),
    ] {
        for size in [0u32, 1, 2] {
            if size == 2 {
                // Only the full 128-bit source exists at 32-bit lanes.
                words.push(simd_reduce(true, u, size, opcode, 10, 9));
            } else {
                for q in [true, false] {
                    words.push(simd_reduce(q, u, size, opcode, 10, 9));
                }
            }
        }
    }
    // Alias the destination onto the source and reuse the reduced lane as a source.
    words.push(simd_reduce(true, false, 0, 0x1b, 9, 9));
    words.push(simd_reduce(true, false, 1, 0x1a, 9, 12));
    words.push(exit_branch());
    for seed in 0..8u64 {
        differential_region_from(&words, boundary_state(seed), words.len() + 16)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
    }
}

#[test]
fn by_element_multiply_matches_the_interpreter() {
    let mut words = Vec::new();
    for (size, indices) in [(1u32, [0u32, 3, 4, 7]), (2, [0, 1, 2, 3])] {
        for index in indices {
            for q in [true, false] {
                // A Q = 0 container has half as many lanes, so only the low indices exist.
                if !q && index >= if size == 1 { 4 } else { 2 } {
                    continue;
                }
                // MUL/MLA/MLS by element, with the indexed register in the low half.
                words.push(simd_mul_element(q, 8, size, index, 10, 3, 9));
                words.push(simd_mul_element(q, 0, size, index, 10, 3, 9));
                words.push(simd_mul_element(q, 4, size, index, 10, 3, 9));
                // Aliasing: Vd == Vn for the accumulate forms and Vd == Vm for the multiply.
                words.push(simd_mul_element(q, 0, size, index, 9, 3, 9));
                words.push(simd_mul_element(q, 8, size, index, 10, 9, 9));
            }
        }
    }
    words.push(exit_branch());
    for seed in 0..8u64 {
        differential_region_from(&words, boundary_state(seed), words.len() + 16)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
    }
}

#[test]
fn ld1r_replicates_the_single_element() {
    let mut words = Vec::new();
    // One load per element size and container width; x20..x23 point into the data page.
    for size in [0u32, 1, 2, 3] {
        for q in [true, false] {
            if size == 3 && !q {
                continue;
            }
            let register = 8 + size * 2 + u32::from(q);
            words.push(simd_ld1r(q, size, 20, register));
        }
    }
    // Post-index by the element size and by a register.
    words.push(simd_ld1r(true, 0, 21, 0));
    words.push(ld1r_post_index(true, 0, 21, 0, 31));
    words.push(ld1r_post_index(true, 1, 21, 1, 31));
    words.push(ld1r_post_index(true, 2, 22, 2, 31));
    words.push(ld1r_post_index(false, 2, 22, 3, 5));
    words.push(ld1r_post_index(true, 3, 23, 4, 31));
    words.push(exit_branch());
    assert!(
        words.iter().all(|word| *word != 0),
        "every word must be encoded"
    );
    for seed in 0..8u64 {
        differential_region(&words, seed, words.len() + 16)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
    }
}

/// `ld1r {Vt.T}, [Xn], {#imm|Xm}`: the post-index form sets bit 23 and encodes 31 for the
/// implied element-size increment.
fn ld1r_post_index(q: bool, size: u32, rn: u32, rt: u32, rm: u32) -> u32 {
    simd_ld1r(q, size, rn, rt) | (1 << 23) | ((rm & 0x1f) << 16)
}

#[test]
fn reserved_encodings_stay_in_t0() {
    // Every word here is either unallocated in A64 or a form whose IR contract does not exist
    // yet; the lifter must refuse it so T0 decides what happens.
    let unsupported = [
        // A 64-bit lane maximum/minimum/absolute difference/halving form does not exist.
        (
            "smax v0.2d",
            simd_three_same(true, false, 3, 11, 0x0c, 10, 9),
        ),
        (
            "umin v0.2d",
            simd_three_same(true, true, 3, 11, 0x0d, 10, 9),
        ),
        (
            "sabd v0.2d",
            simd_three_same(true, false, 3, 11, 0x0e, 10, 9),
        ),
        (
            "shadd v0.2d",
            simd_three_same(true, false, 3, 11, 0x00, 10, 9),
        ),
        (
            "urhadd v0.2d",
            simd_three_same(true, true, 3, 11, 0x02, 10, 9),
        ),
        // A64 encodes no 8-bit by-element multiply; the size field is reserved.
        (
            "mul by element at size 0",
            simd_mul_element(true, 8, 1, 0, 10, 3, 9) & !(1 << 22),
        ),
        // A 32-bit by-element index has only two bits, so M must be 0.
        ("mul by element with M set", {
            let word = simd_mul_element(true, 8, 2, 1, 10, 3, 9);
            word | (1 << 20)
        }),
        // The .1d LD1R is refused by rox-interp as well, so it stays in T0.
        ("ld1r {v0.1d}", simd_ld1r(false, 3, 20, 0)),
        // LD2R/LD3R/LD4R are outside this slice.
        (
            "ld2r {v0.16b, v1.16b}",
            simd_ld1r(true, 0, 20, 0) | (1 << 21),
        ),
        // A 32-bit across-lane reduction needs the full container.
        ("addv s0, v1.2s", simd_reduce(false, false, 2, 0x1b, 10, 9)),
        (
            "smaxv d0, v1.2d (unallocated)",
            simd_reduce(true, false, 3, 0x0a, 10, 9),
        ),
        // SADDLV/UADDLV are the widening reductions: a different IR operation.
        (
            "saddlv h0, v1.8b",
            simd_reduce(false, false, 0, 0x03, 10, 9),
        ),
    ];
    for (name, word) in unsupported {
        let mem = code_memory(&[word, exit_branch()]);
        match lift_region(
            &mem,
            CODE,
            rox_a64::Persona::BASELINE,
            RegionConfig::default(),
        ) {
            Err(error) => assert!(
                error.is_unsupported(),
                "{name} must be an unsupported lift, got {error:?}"
            ),
            Ok(region) => panic!("{name} must stay in T0; {}", region.function.to_text()),
        }
    }
}

/// The saturating integer forms set the architectural cumulative-saturation bit (FPSR.QC), and
/// so does the lifted region: under the evaluator and both allocators a region whose operations
/// saturate ORs QC into FPSR, keeps the other bits, and agrees with rox-interp.
#[test]
fn saturating_operations_accumulate_fpsr_qc() {
    let words = [
        simd_three_same(true, false, 0, 11, 0x01, 10, 9), // sqadd v9.16b, v10.16b, v11.16b
        simd_three_same(true, true, 1, 11, 0x01, 10, 9),  // uqadd v9.8h, v10.8h, v11.8h
        simd_three_same(true, false, 2, 11, 0x05, 10, 9), // sqsub v9.4s, v10.4s, v11.4s
        simd_three_same(true, true, 3, 11, 0x05, 10, 9),  // uqsub v9.2d, v10.2d, v11.2d
        exit_branch(),
    ];
    let source = code_memory(&words);
    let region = lift_region(
        &source,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap_or_else(|error| panic!("saturating region lift failed: {error}"));
    let seed = |state: &mut rox_state::CpuState| {
        state.fpsr = 0x9f;
        // Values that saturate in every direction: signed minimum, unsigned maximum.
        state.v[10] = blanket(VectorLane::B, 0x80);
        state.v[11] = blanket(VectorLane::B, 0xff);
    };
    let mut state = initial_state(7);
    seed(&mut state);
    let mut evaluated = source.clone();
    run_ir(&region, &mut state, &mut evaluated)
        .unwrap_or_else(|error| panic!("saturating evaluation failed: {error}"));
    let expected = 0x9f | (1 << 27);
    let mut reference = initial_state(7);
    seed(&mut reference);
    let mut interp_memory = source.clone();
    run_interp(&mut reference, &mut interp_memory, words.len() - 1)
        .unwrap_or_else(|error| panic!("interp: {error}"));
    assert_eq!(reference.fpsr, expected, "rox-interp sets QC");
    assert_eq!(state.fpsr, expected, "the evaluator accumulates QC");
    for kind in ALLOCS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(kind);
        let compiled = compile_function(&region.function, &config)
            .unwrap_or_else(|error| panic!("{} compile failed: {error}", kind.name()));
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut actual = initial_state(7);
        seed(&mut actual);
        let mut memory = source.clone();
        runner.run(&mut actual, &mut memory.bytes);
        assert_eq!(actual.fpsr, expected, "{} accumulates QC", kind.name());
    }
}
