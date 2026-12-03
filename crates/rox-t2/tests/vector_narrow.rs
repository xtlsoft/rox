//! SHRN/SHRN2/RSHRN/RSHRN2 differential tests.
//!
//! The family narrows each source lane (twice the destination width) after a right shift. T2 has
//! no dedicated narrowing IR operation: the lifter composes lane extract, shift, truncate and
//! lane insert, and these tests pin both halves of that contract. The hand-built case builds the
//! same composition directly and checks it against a scalar reference under both allocators; the
//! lifted cases encode real A64 words and compare the whole architectural state with rox-interp.

mod common;

use common::*;
use rox_ir::{BinOp, Builder, CastOp, LiveSet, ShiftOp, StateKey, Type, VectorLane};
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

/// The SHRN/RSHRN encoding: 0 Q 0 011110 immh immb opcode 1 Rn Rd.
///
/// lane is the destination lane; the source lanes are twice as wide. shift is in
/// 1..=lane.bits(), and the immediate is 2 * dsize - shift.
fn shrn_word(q: bool, round: bool, lane: VectorLane, shift: u8, rn: u32, rd: u32) -> u32 {
    let dsize = u32::from(lane.bits());
    assert!((1..=dsize).contains(&u32::from(shift)));
    let imm = 2 * dsize - u32::from(shift);
    (u32::from(q) << 30)
        | 0x0F00_0400
        | ((imm >> 3) << 19)
        | ((imm & 7) << 16)
        | ((if round { 0x11 } else { 0x10 }) << 11)
        | ((rn & 31) << 5)
        | (rd & 31)
}

fn lane_mask(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn get_lane(value: u128, bits: u32, index: u32) -> u128 {
    (value >> (index * bits)) & lane_mask(bits)
}

fn set_lane(mut value: u128, bits: u32, index: u32, lane: u128) -> u128 {
    let shift = index * bits;
    let mask = lane_mask(bits) << shift;
    value &= !mask;
    value | ((lane & lane_mask(bits)) << shift)
}

/// The architectural semantics: shift every 2*dsize source lane right (adding the rounding
/// constant for RSHRN), truncate to dsize and write the low (Q = 0) or high (Q = 1) destination
/// half. Q = 0 zeroes the upper half; Q = 1 keeps the low half of dst.
fn eval_narrow(src: u128, dst: u128, lane: VectorLane, q: bool, round: bool, shift: u8) -> u128 {
    let dsize = u32::from(lane.bits());
    let source_bits = 2 * dsize;
    let count = 64 / dsize;
    let mut out = if q { dst } else { 0 };
    for index in 0..count {
        let mut raw = get_lane(src, source_bits, index);
        if round {
            raw = (raw + (1u128 << (shift - 1))) & lane_mask(source_bits);
        }
        let narrowed = (raw >> shift) & lane_mask(dsize);
        let dest_index = if q { count + index } else { index };
        out = set_lane(out, dsize, dest_index, narrowed);
    }
    if q { out } else { out & u128::from(u64::MAX) }
}

/// Builds the same lane-extract / shift / truncate / insert composition the lifter emits.
fn build_narrow_function(lane: VectorLane, q: bool, round: bool, shift: u8) -> rox_ir::Function {
    let mut b = Builder::new("shrn", LiveSet::empty(), &[]);
    let source = b.get_state(StateKey::V(1)).unwrap();
    let mut vector = if q {
        b.get_state(StateKey::V(2)).unwrap()
    } else {
        b.constant_int(Type::I128, 0).unwrap()
    };
    let source_lane = match lane {
        VectorLane::B => VectorLane::H,
        VectorLane::H => VectorLane::S,
        VectorLane::S => VectorLane::D,
        VectorLane::D => unreachable!("SHRN has no 128-bit source lane"),
    };
    let count = (64 / u32::from(lane.bits())) as u8;
    let amount = b
        .constant_int(source_lane.int_type(), u128::from(shift))
        .unwrap();
    let rounding = (round).then(|| {
        b.constant_int(source_lane.int_type(), 1u128 << (shift - 1))
            .unwrap()
    });
    for index in 0..count {
        let raw = b.vector_lane_extract(source_lane, index, source).unwrap();
        let raw = match rounding {
            Some(rounding) => b.binary(BinOp::Add, raw, rounding).unwrap(),
            None => raw,
        };
        let shifted = b.shift(ShiftOp::Lshr, raw, amount).unwrap();
        let narrowed = b.cast(CastOp::Trunc, shifted, lane.int_type()).unwrap();
        let dest_index = if q { index + count } else { index };
        vector = b
            .vector_lane_insert(lane, dest_index, q, vector, narrowed)
            .unwrap();
    }
    b.set_state(StateKey::V(2), vector).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

fn run_compiled(function: &rox_ir::Function, alloc: AllocKind, state: &mut rox_state::CpuState) {
    let compiled = compile_function(function, &BackendConfig::new().with_alloc(alloc))
        .unwrap_or_else(|error| panic!("{}: {error}", alloc.name()));
    let runner = CompiledRunner::new(&compiled).unwrap();
    let exit = runner.run(state, &mut [0u8; 16]);
    assert_eq!(
        exit.reason,
        rox_t2::backend::ExitReason::Dispatch,
        "{}",
        alloc.name()
    );
}

/// Source containers with zero, all-ones, sign-bit, maximum/minimum and mixed lanes.
fn source_containers(lane: VectorLane) -> [u128; 3] {
    let dsize = u32::from(lane.bits());
    let source_bits = 2 * dsize;
    let count = 64 / dsize;
    let element = lane_mask(source_bits);
    let mut high = 0u128;
    let mut mixed = 0u128;
    for index in 0..count {
        high = set_lane(high, source_bits, index, element);
        let value = if index % 2 == 0 {
            1u128 << (source_bits - 1)
        } else {
            (element >> 1) | 0x1
        };
        mixed = set_lane(mixed, source_bits, index, value);
    }
    let pattern = 0x1234_5678_9abc_def0u128;
    [0, high, mixed ^ pattern]
}

#[test]
fn hand_built_narrowing_matches_the_scalar_reference() {
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S] {
        let dsize = u32::from(lane.bits());
        for q in [false, true] {
            for round in [false, true] {
                for shift in [1, dsize / 2, dsize] {
                    let function = build_narrow_function(lane, q, round, shift as u8);
                    for source in source_containers(lane) {
                        for dest in [0u128, u128::MAX, 0xAAAA_5555_AAAA_5555_AAAA_5555_AAAA_5555] {
                            let expected = eval_narrow(source, dest, lane, q, round, shift as u8);
                            for alloc in ALLOCS {
                                let mut state = rox_state::CpuState::new();
                                state.v[1] = source;
                                state.v[2] = dest;
                                run_compiled(&function, alloc, &mut state);
                                assert_eq!(
                                    state.v[2],
                                    expected,
                                    "{} {lane:?} q={q} round={round} shift={shift}",
                                    alloc.name()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Runs the lifted region on both allocators and compares all architectural state with
/// rox-interp, which the interpreter suite already pins against qemu.
fn differential_lifted(words: &[u32], state: rox_state::CpuState) -> Result<(), String> {
    let source = code_memory(words);
    let region = lift_region(
        &source,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .map_err(|error| format!("lift failed: {error}"))?;
    let mut expected_mem = source.clone();
    let mut expected_state = state;
    let expected_pc = run_ir(&region, &mut expected_state, &mut expected_mem)?;
    let mut interp_mem = source.clone();
    let mut interp_state = state;
    let mut steps = 0usize;
    while interp_state.pc != expected_pc {
        if steps >= 64 {
            return Err(format!(
                "interp did not reach {expected_pc:#x} (pc {:#x})",
                interp_state.pc
            ));
        }
        rox_interp::step(&mut interp_state, &mut interp_mem)
            .map_err(|trap| format!("interp trap at step {steps}: {trap:?}"))?;
        steps += 1;
    }
    for alloc in ALLOCS {
        let config = BackendConfig::from_lifted_region(&region).with_alloc(alloc);
        let compiled = compile_function(&region.function, &config)
            .map_err(|error| format!("{}: {error}", alloc.name()))?;
        let runner = CompiledRunner::new(&compiled)
            .map_err(|error| format!("{} runner: {error}", alloc.name()))?;
        let mut actual_mem = source.clone();
        let mut actual_state = state;
        let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);
        let site = compiled
            .exits
            .get(exit.site as usize)
            .ok_or_else(|| format!("{}: exit site outside the table", alloc.name()))?;
        assert_eq!(
            site.pc,
            Some(expected_pc),
            "{}: exit site {:?}",
            alloc.name(),
            site.pc
        );
        let context = format!("{} words {words:08x?}", alloc.name());
        assert_same_state(
            &interp_state,
            &actual_state,
            expected_pc,
            actual_state.pc,
            &context,
        );
        assert_same_memory(&interp_mem, &actual_mem, &context);
    }
    Ok(())
}

#[test]
fn every_legal_shift_narrows_like_the_interpreter() {
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S] {
        let dsize = u32::from(lane.bits());
        for q in [false, true] {
            for round in [false, true] {
                for shift in 1..=dsize {
                    let word = shrn_word(q, round, lane, shift as u8, 1, 2);
                    let words = [word, exit_branch()];
                    for seed in 0..2u64 {
                        let mut state = initial_state(seed);
                        state.v[1] = source_containers(lane)[seed as usize % 3];
                        // The evaluator path covers every shift; the generated-code path is
                        // sampled at the boundaries to keep the suite fast.
                        differential_region(&words, seed, 8).unwrap();
                        if shift == 1 || shift == dsize / 2 || shift == dsize {
                            differential_lifted(&words, state).unwrap();
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn aliasing_the_destination_with_the_source_is_exact() {
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S] {
        let max_shift = u8::try_from(lane.bits()).unwrap();
        for q in [false, true] {
            for round in [false, true] {
                let word = shrn_word(q, round, lane, 3.min(max_shift), 2, 2);
                let words = [word, exit_branch()];
                for seed in 0..3u64 {
                    let mut state = initial_state(seed);
                    state.v[2] = source_containers(lane)[seed as usize];
                    differential_region(&words, seed, 8).unwrap();
                    differential_lifted(&words, state).unwrap();
                }
            }
        }
    }
}

#[test]
fn q_one_merges_and_q_zero_clears_the_unwritten_half() {
    for lane in [VectorLane::B, VectorLane::H, VectorLane::S] {
        for round in [false, true] {
            for q in [false, true] {
                let word = shrn_word(q, round, lane, 1, 1, 2);
                let words = [word, exit_branch()];
                for seed in 0..6u64 {
                    let mut state = initial_state(seed);
                    state.v[1] = source_containers(lane)[seed as usize % 3];
                    state.v[2] = match seed % 3 {
                        0 => 0,
                        1 => u128::MAX,
                        _ => 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
                    };
                    differential_region(&words, seed, 8).unwrap();
                    differential_lifted(&words, state).unwrap();
                }
            }
        }
    }
}

#[test]
fn saturating_narrowing_and_reserved_encodings_stay_in_t0() {
    // SQSHRUN and SQRSHRUN share the opcodes but set U: they are not SHRN and must be refused.
    for (name, word) in [
        ("sqshrun v2.8b, v1.8h, #4", 0x2F0C_8422u32),
        ("sqrshrun v2.8b, v1.8h, #4", 0x2F0C_8C22),
    ] {
        let words = [word, exit_branch()];
        let mem = code_memory(&words);
        let result = lift_region(
            &mem,
            CODE,
            rox_a64::Persona::BASELINE,
            RegionConfig::default(),
        );
        assert!(result.is_err(), "{name} must stay in T0: {result:?}");
    }

    // immh = 8 would name a 64-bit destination, which no SHRN form has. (immh = 0 is not a
    // reserved SHRN shift: it is the modified-immediate group's overlap, covered separately
    // below. A shift of zero is not representable at all: imm = 2 * dsize re-selects the next
    // destination size with shift = dsize.)
    for word in [0x0F40_8422u32, 0x0F40_8C22] {
        let words = [word, exit_branch()];
        let mem = code_memory(&words);
        let result = lift_region(
            &mem,
            CODE,
            rox_a64::Persona::BASELINE,
            RegionConfig::default(),
        );
        assert!(
            result.is_err(),
            "reserved encoding {word:#010x} must be refused"
        );
    }
}

#[test]
fn the_modified_immediate_overlap_is_not_claimed_by_shrn() {
    // 0x0f008422 is MOVI V2.4H, #1 in the modified-immediate group, not a reserved SHRN: the
    // SHRN decoder requires immh != 0 so it can never steal this encoding.
    let words = [0x0F00_8422u32, exit_branch()];
    let region = lift_words(&words);
    let text = region.function.to_text();
    assert!(
        text.contains("const"),
        "expected MOVI, got:
{text}"
    );
    assert!(
        !text.contains("vlane-extract"),
        "SHRN claimed the MOVI encoding:
{text}"
    );
    for seed in 0..4u64 {
        differential_region(&words, seed, 4).unwrap();
    }
}

#[test]
fn qemu_pinned_narrowing_cases() {
    // Captured from qemu-aarch64 8.2.2 with a small static guest: (word, source, destination,
    // expected). The cases cover all three widths, Q = 0 and Q = 1, rounding and the maximum
    // shift, and both the saturating and non-rounding identities are excluded by construction.
    let cases: [(u32, u128, u128, u128); 16] = [
        (
            0x0F0C_8422,
            0x0010_fff0_1234_8000_000f_0000_7fff_0100,
            u128::MAX,
            0x01ff_2300_0000_ff10,
        ),
        (
            0x4F0C_8422,
            0x0010_fff0_1234_8000_000f_0000_7fff_0100,
            0xaaaa_5555_aaaa_5555_aaaa_5555_aaaa_5555,
            0x01ff_2300_0000_ff10_aaaa_5555_aaaa_5555,
        ),
        (
            0x0F0F_8422,
            0x7fff_ffff_8000_0000_ffff_ffff_0000_0001,
            u128::MAX,
            0xffff_0000_ffff_0000,
        ),
        (
            0x0F10_8422,
            0x7fff_ffff_8000_0000_ffff_ffff_0000_0001,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0x7fff_8000_ffff_0000,
        ),
        (
            0x4F10_8422,
            0x7fff_ffff_8000_0000_ffff_ffff_0000_0001,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0x7fff_8000_ffff_0000_fedc_ba98_7654_3210,
        ),
        (
            0x0F3F_8422,
            0x7fff_ffff_ffff_ffff_8000_0000_0000_0000,
            u128::MAX,
            0xffff_ffff_0000_0000,
        ),
        (
            0x0F20_8422,
            0x7fff_ffff_ffff_ffff_8000_0000_0000_0000,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0x7fff_ffff_8000_0000,
        ),
        (
            0x4F20_8422,
            0x7fff_ffff_ffff_ffff_8000_0000_0000_0000,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0x7fff_ffff_8000_0000_fedc_ba98_7654_3210,
        ),
        (
            0x0F0C_8C22,
            0x0010_fff0_1234_8000_000f_0000_7fff_0100,
            u128::MAX,
            0x01ff_2300_0100_0010,
        ),
        (
            0x4F0C_8C22,
            0x0010_fff0_1234_8000_000f_0000_7fff_0100,
            0xaaaa_5555_aaaa_5555_aaaa_5555_aaaa_5555,
            0x01ff_2300_0100_0010_aaaa_5555_aaaa_5555,
        ),
        (
            0x0F3F_8C22,
            0x7fff_ffff_8000_0000_ffff_ffff_0000_0001,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0xc000_0000_8000_0001,
        ),
        (
            0x0F1D_8C22,
            0x7fff_ffff_8000_0000_ffff_ffff_0000_0001,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0,
        ),
        (
            0x4F3F_8C22,
            0x7fff_ffff_8000_0000_ffff_ffff_0000_0001,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0xc000_0000_8000_0001_fedc_ba98_7654_3210,
        ),
        (
            0x0F3F_8C22,
            0x7fff_ffff_ffff_ffff_8000_0000_0000_0000,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0,
        ),
        (
            0x0F2F_8C22,
            0x7fff_ffff_ffff_ffff_8000_0000_0000_0000,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0,
        ),
        (
            0x4F20_8C22,
            0x7fff_ffff_ffff_ffff_8000_0000_0000_0000,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0x8000_0000_8000_0000_fedc_ba98_7654_3210,
        ),
    ];
    for (word, source, destination, expected) in cases {
        let words = [word, exit_branch()];
        // T0 must agree with qemu, which makes it a valid oracle for the lifted differentials.
        let mut state = rox_state::CpuState::new();
        state.pc = CODE;
        state.v[1] = source;
        state.v[2] = destination;
        let mut mem = code_memory(&words);
        rox_interp::step(&mut state, &mut mem).unwrap();
        assert_eq!(
            state.v[2], expected,
            "interp disagrees with qemu for {word:#010x}"
        );

        let region = lift_region(
            &mem,
            CODE,
            rox_a64::Persona::BASELINE,
            RegionConfig::default(),
        )
        .unwrap();
        for alloc in ALLOCS {
            let config = BackendConfig::from_lifted_region(&region).with_alloc(alloc);
            let compiled = compile_function(&region.function, &config).unwrap();
            let runner = CompiledRunner::new(&compiled).unwrap();
            let mut actual_state = rox_state::CpuState::new();
            actual_state.pc = CODE;
            actual_state.v[1] = source;
            actual_state.v[2] = destination;
            let mut actual_mem = code_memory(&words);
            let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);
            assert_eq!(
                exit.reason,
                rox_t2::backend::ExitReason::Dispatch,
                "{}",
                alloc.name()
            );
            assert_eq!(
                actual_state.v[2],
                expected,
                "{} disagrees with qemu for {word:#010x}",
                alloc.name()
            );
        }
    }
}
