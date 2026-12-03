//! Differential tests for the T2 integer backend under both register allocators.
//!
//! Every test lifts a guest region, compiles it once with the stack-slot reference allocator and
//! once with linear scan, runs both on a slice-backed guest memory, and compares x0..x30, SP,
//! NZCV, PC, the exit encoding and the data page against the test-only IR evaluator (which the
//! region lifter tests already cross-check against rox-interp). Compiling both ways is what keeps
//! the kill switch honest: any construct the allocator handles differently shows up here.

mod common;

use common::*;
use rox_a64::Persona;
use rox_mem::Memory;
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, ExitReason, compile_function,
};
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};

/// The allocators every test is compiled with.
const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

/// Compiles a lifted region with its exit table and one allocator.
fn compile_region(region: &LiftedRegion, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::from_lifted_region(region).with_alloc(kind);
    compile_function(&region.function, &config).unwrap_or_else(|error| {
        panic!(
            "{} compile failed: {error}\n{}",
            kind.name(),
            region.function.to_text()
        )
    })
}

/// Runs the region on the IR evaluator and on generated code from both allocators.
fn jit_vs_ir(words: &[u32], seed: u64) -> Result<(), String> {
    let source = code_memory(words);
    let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default())
        .map_err(|error| format!("lift failed: {error}"))?;

    let mut expected_mem = source.clone();
    let mut expected_state = initial_state(seed);
    let expected_pc = run_ir(&region, &mut expected_state, &mut expected_mem)?;

    // Also compare directly against rox-interp, stepping it to the same guest PC.
    let mut interp_mem = source.clone();
    let mut interp_state = initial_state(seed);
    let mut steps = 0usize;
    while interp_state.pc != expected_pc {
        if steps >= 4096 {
            return Err(format!(
                "interp did not reach {expected_pc:#x} in 4096 steps (pc {:#x})",
                interp_state.pc
            ));
        }
        rox_interp::step(&mut interp_state, &mut interp_mem)
            .map_err(|trap| format!("interp trap at step {steps}: {trap:?}"))?;
        steps += 1;
    }

    let mut outcomes = Vec::new();
    for kind in ALLOCATORS {
        let compiled = compile_region(&region, kind);
        let runner = CompiledRunner::new(&compiled)
            .map_err(|error| format!("{} runner: {error}", kind.name()))?;
        let mut actual_mem = source.clone();
        let mut actual_state = initial_state(seed);
        let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);

        let site = compiled
            .exits
            .get(exit.site as usize)
            .ok_or_else(|| format!("exit site {} is not in the exit table", exit.site))?;
        if site.pc != Some(expected_pc) {
            return Err(format!(
                "{}: exit site {} bound pc {:?}, IR stopped at {expected_pc:#x}; exit {exit:?}",
                kind.name(),
                exit.site,
                site.pc
            ));
        }
        let context = format!(
            "{} seed {seed} exit {exit:?} words {words:08x?}; text {}",
            kind.name(),
            region.function.to_text()
        );
        assert_same_state(
            &expected_state,
            &actual_state,
            expected_pc,
            actual_state.pc,
            &context,
        );
        assert_same_memory(&expected_mem, &actual_mem, &context);
        assert_same_state(
            &interp_state,
            &actual_state,
            expected_pc,
            actual_state.pc,
            &context,
        );
        assert_same_memory(&interp_mem, &actual_mem, &context);
        outcomes.push((actual_state, actual_mem.bytes, exit));
    }
    // The allocators must agree with each other too, including the exit encoding.
    assert_eq!(
        outcomes[0].2,
        outcomes[1].2,
        "allocators disagree on the exit encoding; {}",
        region.function.to_text()
    );
    for reg in 0..31 {
        assert_eq!(
            outcomes[0].0.x[reg],
            outcomes[1].0.x[reg],
            "allocators disagree on x{reg}; {}",
            region.function.to_text()
        );
    }
    for reg in 0..32 {
        assert_eq!(
            outcomes[0].0.v[reg],
            outcomes[1].0.v[reg],
            "allocators disagree on v{reg}; {}",
            region.function.to_text()
        );
    }
    assert_eq!(
        outcomes[0].1,
        outcomes[1].1,
        "allocators disagree on guest memory; {}",
        region.function.to_text()
    );
    Ok(())
}

fn require_jit(words: &[u32], seeds: impl IntoIterator<Item = u64>) {
    for seed in seeds {
        jit_vs_ir(words, seed).unwrap();
    }
}

// ---------------------------------------------------------------------------
// System registers and cache maintenance
// ---------------------------------------------------------------------------

#[test]
fn mrs_identification_loads_and_stores_match_the_interpreter() {
    // The four registers rox-interp also implements, each followed by a store, a load, an add and
    // a second store/load pair, so the constant has to survive real memory traffic and a live
    // destination register.
    let t0_implemented = [
        rox_a64::SysReg::MIDR_EL1,
        rox_a64::SysReg::CTR_EL0,
        rox_a64::SysReg::DCZID_EL0,
        rox_a64::SysReg::CNTFRQ_EL0,
    ];
    for reg in t0_implemented {
        let words = vec![
            mrs(0, reg),
            ldst_unsigned(0, 20, 8, 0, false, false, true),
            ldst_unsigned(1, 20, 8, 0, true, false, true),
            addsub_imm(1, 1, 8, false, false, false, true),
            ldst_unsigned(1, 20, 8, 8, false, false, true),
            ldst_unsigned(2, 20, 8, 8, true, false, true),
            exit_branch(),
        ];
        for seed in 1..=2 {
            jit_vs_ir(&words, seed).unwrap();
        }
    }
}

#[test]
fn identification_constants_are_exact_in_generated_code() {
    // rox-interp does not implement the ID_AA64* registers, so these cannot be compared against T0;
    // the generated code must produce the exact value the lifter's table names, under both
    // allocators, and commit it to both the register file and guest memory.
    for (reg, _word, value) in identification_constants() {
        let words = [
            mrs(0, reg),
            ldst_unsigned(0, 20, 8, 0, false, false, true),
            exit_branch(),
        ];
        let source = code_memory(&words);
        let region =
            lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default()).unwrap();
        for kind in ALLOCATORS {
            let compiled = compile_region(&region, kind);
            let runner = CompiledRunner::new(&compiled)
                .unwrap_or_else(|error| panic!("{}: {error}", kind.name()));
            let mut mem = source.clone();
            let mut state = initial_state(1);
            runner.run(&mut state, &mut mem.bytes);
            assert_eq!(state.x[0], value, "{reg:?} in {}", kind.name());
            let stored = u64::from_le_bytes(
                mem.bytes[DATA as usize..DATA as usize + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(stored, value, "{reg:?} store in {}", kind.name());
        }
    }
}

#[test]
fn dc_zva_zeroes_exactly_sixty_four_bytes() {
    // Aligned, and unaligned by 1, 3, 7 and 15 bytes: the architecture zeroes the aligned
    // 64-byte block containing the address, as rox-interp does, and T2 must agree.
    for offset in [0x100u32, 0x101, 0x103, 0x107, 0x10f] {
        let words = vec![
            addsub_imm(20, 20, offset, false, false, false, true),
            dc_zva(20),
            exit_branch(),
        ];
        for seed in 1..=2 {
            jit_vs_ir(&words, seed).unwrap();
        }

        // Directly: a sentinel buffer proves the neighbours survive and exactly 64 bytes clear.
        let source = code_memory(&words);
        let region =
            lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default()).unwrap();
        for kind in ALLOCATORS {
            let compiled = compile_region(&region, kind);
            let runner = CompiledRunner::new(&compiled).unwrap();
            let mut mem = vec![0xa5u8; 0x9000];
            let mut state = initial_state(1);
            let address = (DATA + u64::from(offset)) & !63;
            runner.run(&mut state, &mut mem);
            let start = address as usize;
            assert_eq!(
                &mem[start..start + 64],
                &[0u8; 64],
                "offset {offset:#x} in {}",
                kind.name()
            );
            assert_eq!(mem[start - 1], 0xa5, "byte before the block changed");
            assert_eq!(mem[start + 64], 0xa5, "byte after the block changed");
            assert_eq!(
                state.x[20],
                DATA + u64::from(offset),
                "DC ZVA must not write back its operand register"
            );
        }
    }
}

#[test]
fn ic_ivau_and_dsb_retire_as_noops() {
    let words = vec![
        movz(2, 0x8000, 0, true),
        ic_ivau(2),
        movz(3, 0x8100, 0, true),
        ic_ivau(3),
        movz(0, 0x1234, 0, true),
        exit_branch(),
    ];
    for seed in 1..=2 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

// ---------------------------------------------------------------------------
// SIMD integer three-same, MOVI/DUP and compares against zero
// ---------------------------------------------------------------------------

/// The lane-size field of an A64 SIMD encoding for a [VectorLane].
fn size_of(lane: rox_ir::VectorLane) -> u32 {
    match lane {
        rox_ir::VectorLane::B => 0,
        rox_ir::VectorLane::H => 1,
        rox_ir::VectorLane::S => 2,
        rox_ir::VectorLane::D => 3,
    }
}

#[test]
fn simd_three_same_integer_ops_match_the_interpreter() {
    use rox_ir::VectorLane::{B, D, H, S};
    let mut words = Vec::new();
    for (index, lane) in [B, H, S, D].into_iter().enumerate() {
        let size = size_of(lane);
        let base = 4 * index as u32;
        // ADD, SUB and the three bitwise forms, each at Q = 1 and Q = 0, over different
        // registers so the sequence touches a spread of the 32 V registers. A 64-bit lane has
        // only the .2d form: `add v0.1d, ...` is an unallocated encoding (the scalar .1d
        // forms live in a different group), so the D case takes Q = 1 twice.
        words.push(vadd(true, size, base, base + 1, base + 2));
        words.push(vsub(true, size, base + 1, base + 2, base + 3));
        if lane == D {
            words.push(vadd(true, size, base + 2, base + 3, base));
        } else {
            words.push(vadd(false, size, base + 2, base + 3, base));
        }
        words.push(vlogical(true, false, 0, base + 3, base, base + 1));
        words.push(vlogical(true, false, 2, base + 4, base + 1, base + 2));
        words.push(vlogical(true, true, 0, base + 5, base + 2, base + 3));
        words.push(vlogical(false, false, 0, base + 6, base + 3, base));
    }
    // Aliasing forms: Vd == Vn and Vd == Vm must read the operands before writing.
    words.push(vadd(true, 2, 20, 20, 21));
    words.push(vadd(true, 2, 21, 22, 21));
    words.push(vsub(true, 0, 22, 22, 22));
    words.push(vlogical(true, true, 0, 20, 20, 20));
    words.push(exit_branch());
    require_jit(&words, 0..8);
}

#[test]
fn simd_movi_and_mvni_immediates_match_the_interpreter() {
    let mut words = Vec::new();
    // MOVI/MVNI at 4S, 2S, 8H, 16B and 2D, with the LSL forms and both Q settings.
    for (cmode, imm8) in [
        (0u32, 0xabu32),
        (2, 0xab),
        (4, 0x5a),
        (6, 0xff),
        (8, 0xa5),
        (10, 0x3c),
    ] {
        words.push(simd_modified_imm(true, false, cmode, imm8, 0));
        words.push(simd_modified_imm(false, false, cmode, imm8, 1));
        words.push(simd_modified_imm(true, true, cmode, imm8, 2));
    }
    // 16B (byte broadcast) and the two 2D forms: the byte mask with op = 1.
    words.push(simd_modified_imm(true, false, 14, 0xab, 3));
    words.push(simd_modified_imm(false, false, 14, 0x5a, 4));
    words.push(simd_modified_imm(true, true, 14, 0xf0, 5));
    words.push(simd_modified_imm(false, true, 14, 0x0f, 6));
    // Zero, which is the memset idiom, and a use of an immediate as a vector operand.
    words.push(simd_modified_imm(true, false, 0, 0, 7));
    words.push(vadd(true, 2, 8, 7, 0));
    words.push(exit_branch());
    require_jit(&words, 0..8);
}

#[test]
fn simd_dup_general_matches_the_interpreter() {
    let mut words = Vec::new();
    // The integer forms read x0..x3, which the initial state fills with random 64-bit values.
    for (index, imm5) in [1u32, 2, 4, 8].into_iter().enumerate() {
        words.push(simd_dup_general(true, imm5, index as u32, index as u32));
        words.push(simd_dup_general(
            false,
            imm5,
            index as u32,
            index as u32 + 4,
        ));
    }
    // A broadcast that feeds a three-same op and a compare.
    words.push(simd_dup_general(true, 2, 0, 9));
    words.push(vadd(true, 2, 10, 9, 9));
    words.push(simd_cmp_zero(true, false, 2, 9, 10, 11));
    words.push(exit_branch());
    require_jit(&words, 0..8);
}

#[test]
fn simd_compares_against_zero_match_the_interpreter() {
    let mut words = Vec::new();
    let mut rd = 0u32;
    for size in 0..4u32 {
        for (opcode, inverted) in [(8u32, false), (8, true), (9, false), (9, true), (10, false)] {
            // Q = 0 does not exist for a single 64-bit lane.
            for q in [true, false] {
                if size == 3 && !q {
                    continue;
                }
                words.push(simd_cmp_zero(q, inverted, size, opcode, rd % 8, rd));
                rd += 1;
            }
        }
    }
    words.push(exit_branch());
    require_jit(&words, 0..8);
}

#[test]
fn a_vector_add_loop_matches_the_interpreter() {
    // x0 counts down from four; the loop body adds two vectors into v0 and rotates v1.
    let words = [
        movz(0, 4, 0, true),
        vadd(true, 2, 0, 0, 1),
        vsub(true, 0, 1, 1, 2),
        addsub_imm(0, 0, 1, false, true, false, true),
        cbz(0, 8, true, true),
        b(-20),
        vlogical(true, false, 2, 3, 0, 1),
        simd_dup_general(true, 4, 0, 4),
        exit_branch(),
    ];
    require_jit(&words, 0..8);
}

#[test]
fn every_vector_register_survives_a_three_same_op() {
    // One add per V register, chained so register 0..31 all take part: this is the widest
    // possible check that the V register state, the slot pairs and the XMM scratch registers
    // do not alias each other.
    let mut words = Vec::new();
    for reg in 0..31u32 {
        words.push(vadd(true, 0, reg, reg, (reg + 1) % 32));
    }
    words.push(vsub(false, 1, 0, 31, 30));
    words.push(vlogical(true, false, 0, 31, 30, 0));
    words.push(exit_branch());
    require_jit(&words, 0..8);
}
// ---------------------------------------------------------------------------
// Guest programs (the same shapes the region lifter tests use)
// ---------------------------------------------------------------------------

/// if/else with a join; x3 = lhs when equal, rhs otherwise.
fn if_else_words(lhs: u32, rhs: u32) -> Vec<u32> {
    vec![
        movz(1, lhs, 0, true),
        movz(2, rhs, 0, true),
        addsub_reg(31, 1, 2, 0, 0, true, true, true),
        b_cond(0, 12),
        movz(3, 1, 0, true),
        b(8),
        movz(3, 2, 0, true),
        addsub_imm(4, 3, 5, false, false, false, true),
        exit_branch(),
    ]
}

/// Top-tested counted loop: for (x1 = 0; x1 < n; x1++).
fn counted_loop_words(n: u32) -> Vec<u32> {
    vec![
        movz(1, 0, 0, true),
        b(8),
        addsub_imm(1, 1, 1, false, false, false, true),
        addsub_imm(31, 1, n, false, true, true, true),
        b_cond(11, -8),
        exit_branch(),
    ]
}

/// Two nested counted loops: outer two iterations, inner three.
fn nested_loop_words() -> Vec<u32> {
    vec![
        movz(1, 0, 0, true),
        movz(2, 0, 0, true),
        addsub_imm(1, 1, 1, false, false, false, true),
        movz(2, 0, 0, true),
        b(4),
        addsub_imm(2, 2, 1, false, false, false, true),
        addsub_imm(31, 2, 3, false, true, true, true),
        b_cond(11, -8),
        addsub_imm(31, 1, 2, false, true, true, true),
        b_cond(11, -28),
        exit_branch(),
    ]
}

/// Compare, conditional branch, then a join.
fn cond_words(cond: u32, lhs: u32, rhs: u32) -> Vec<u32> {
    vec![
        movz(1, lhs & 0xffff, 0, true),
        movz(2, rhs & 0xffff, 0, true),
        addsub_reg(31, 1, 2, 0, 0, true, true, true),
        b_cond(cond, 8),
        movz(3, 1, 0, true),
        addsub_imm(4, 3, 7, false, false, false, true),
        exit_branch(),
    ]
}

/// TBZ dispatch to one of two arms.
fn tbz_words(bit: u32) -> Vec<u32> {
    vec![
        tbz(0, bit, 16, false),
        movz(1, 10, 0, true),
        b(16),
        NOP,
        movz(1, 20, 0, true),
        NOP,
        addsub_imm(2, 1, 1, false, false, false, true),
        exit_branch(),
    ]
}

// ---------------------------------------------------------------------------
// Control flow, loops and condition codes
// ---------------------------------------------------------------------------

#[test]
fn if_else_join_compiles_and_matches_ir() {
    let mut cases = 0;
    for (lhs, rhs) in [(1u32, 1u32), (1, 2), (5, 5), (0, 7)] {
        require_jit(&if_else_words(lhs, rhs), [0xb00 + u64::from(lhs), 0xb10]);
        cases += 1;
    }
    assert_eq!(cases, 4);
}

#[test]
fn counted_loop_zero_one_five_seventeen_matches_ir() {
    for n in [0u32, 1, 5, 17] {
        require_jit(&counted_loop_words(n), [0xc00 + u64::from(n), 0xc80]);
    }
}

#[test]
fn nested_loop_matches_ir() {
    require_jit(&nested_loop_words(), [0xd00, 0xd01]);
}

#[test]
fn every_condition_code_matches_ir() {
    let mut cases = 0;
    for cond in 0..16u32 {
        for (lhs, rhs) in [(1u32, 2u32), (2, 1), (1, 1)] {
            require_jit(
                &cond_words(cond, lhs, rhs),
                [0xe00 + u64::from(cond) * 4 + u64::from(lhs)],
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 48);
}

#[test]
fn tbz_dispatch_matches_ir() {
    for bit in [0u32, 7, 40, 63] {
        require_jit(&tbz_words(bit), [0xf00 + u64::from(bit)]);
    }
}

// ---------------------------------------------------------------------------
// Arithmetic widths, shifts and conditional selects
// ---------------------------------------------------------------------------

#[test]
fn w_and_x_operations_match_ir() {
    let words = vec![
        movz(1, 0xffff, 0, true),
        movz(2, 0x1234, 0, true),
        addsub_reg(3, 1, 2, 0, 0, false, false, false), // add w3, w1, w2 (32-bit)
        addsub_reg(4, 3, 1, 0, 0, false, false, true),  // add x4, x3, x1
        logical_reg(5, 4, 1, 0, 0, 0, true),            // and x5, x4, x1
        addsub_reg(6, 4, 1, 1, 3, false, false, true),  // add x6, x4, x1, lsr #3
        addsub_reg(7, 3, 2, 2, 4, false, false, false), // add w7, w3, w2, asr #4
        addsub_reg(31, 5, 6, 0, 0, true, true, false),  // cmp w5, w6
        cond_select(8, 5, 6, 0, 0, true),               // csel x8, x5, x6, eq
        addsub_imm(9, 8, 1, false, false, false, true),
        exit_branch(),
    ];
    require_jit(&words, [0x1000, 0x1001, 0x1002]);
}

#[test]
fn logical_immediate_and_shifted_registers_match_ir() {
    let words = vec![
        movz(1, 0x1234, 0, true),
        logical_imm(2, 1, 0x00ff_00ff_00ff_00ff, 0, true),
        logical_imm(3, 1, 0xffff_ffff_ffff_fff0, 1, true), // orr with inverted mask
        logical_reg(4, 2, 3, 0, 0, 0, true),
        logical_reg(5, 4, 1, 3, 8, 1, true), // orn x5, x4, x1, ror #8
        addsub_imm(6, 5, 3, false, false, false, true),
        addsub_imm(31, 6, 9, false, true, true, true),
        b_cond(1, 8),
        addsub_imm(7, 6, 1, false, false, false, true),
        exit_branch(),
    ];
    require_jit(&words, [0x1100, 0x1101]);
}

#[test]
fn conditional_selects_match_ir() {
    let words = vec![
        movz(1, 7, 0, true),
        movz(2, 9, 0, true),
        addsub_reg(31, 1, 2, 0, 0, true, true, true),
        cond_select(3, 1, 2, 0, 0, true),  // csel x3, x1, x2, eq
        cond_select(4, 1, 2, 1, 1, true),  // csinc x4, x1, x2, ne
        cond_select(5, 1, 2, 10, 2, true), // csinv x5, x1, x2, ge
        cond_select(6, 1, 2, 11, 3, true), // csneg x6, x1, x2, lt
        addsub_reg(7, 3, 4, 0, 0, false, false, true),
        addsub_reg(8, 5, 6, 0, 0, false, false, true),
        addsub_reg(9, 7, 8, 0, 0, false, false, true),
        exit_branch(),
    ];
    require_jit(&words, [0x1200, 0x1201]);
}

#[test]
fn count_reverse_and_high_multiply_match_ir() {
    let words = vec![
        movz(1, 0x1234, 0, true),
        clz(2, 1, true),
        rbit(3, 1, true),
        rev16(4, 1, true),
        rev32(5, 1, true),
        rev64(6, 1),
        clz(7, 1, false),
        rbit(8, 1, false),
        rev16(9, 1, false),
        rev32(10, 1, false),
        mul_high(11, 1, 5, false, true),
        mul_high(12, 1, 5, true, true),
        mul_high(13, 7, 9, false, true),
        mul_high(14, 7, 9, true, true),
        addsub_reg(15, 2, 7, 0, 0, false, false, true),
        exit_branch(),
    ];
    require_jit(&words, [0x1700, 0x1701, 0x1702]);
}

#[test]
fn all_zero_count_and_reverse_match_ir() {
    // CLZ(0) is the width, RBIT(0) is zero and REV(0) is zero at both widths.
    let words = vec![
        movz(1, 0, 0, true),
        clz(2, 1, true),
        clz(3, 1, false),
        rbit(4, 1, true),
        rbit(5, 1, false),
        rev16(6, 1, true),
        rev32(7, 1, false),
        rev64(8, 1),
        exit_branch(),
    ];
    require_jit(&words, [0x1710, 0x1711]);
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

#[test]
fn signed_narrow_loads_match_ir() {
    let words = vec![
        ldst_unsigned(1, 20, 1, 0, true, true, false), // ldrsb w1, [x20]
        ldst_unsigned(2, 20, 2, 1, true, true, false), // ldrsh w2, [x20, #2]
        ldst_unsigned(3, 20, 4, 4, true, true, true),  // ldrsw x3, [x20, #4]
        ldst_unsigned(4, 20, 1, 5, true, false, false), // ldrb w4, [x20, #5]
        addsub_reg(5, 1, 2, 0, 0, false, false, true),
        addsub_reg(6, 3, 4, 0, 0, false, false, true),
        addsub_reg(7, 5, 6, 0, 0, false, false, true),
        exit_branch(),
    ];
    require_jit(&words, [0x1300, 0x1301, 0x1302]);
}

#[test]
fn pre_and_post_indexed_memory_matches_ir() {
    let words = vec![
        ldst_indexed(3, 20, 8, 8, true, false, true, false), // ldr x3, [x20], #8
        ldst_indexed(1, 20, 4, -4, false, false, false, true), // str w1, [x20, #-4]!
        ldst_indexed(4, 20, 4, 4, true, true, true, false),  // ldrsw x4, [x20], #4
        ldst_indexed(5, 20, 2, -2, true, false, false, true), // ldrh w5, [x20, #-2]!
        addsub_reg(6, 3, 4, 0, 0, false, false, true),
        addsub_reg(7, 5, 6, 0, 0, false, false, true),
        exit_branch(),
    ];
    require_jit(&words, [0x1400, 0x1401, 0x1402]);
}

#[test]
fn wide_loads_and_stores_match_ir() {
    let words = vec![
        ldst_unsigned(1, 20, 8, 0, true, false, true), // ldr x1, [x20]
        ldst_unsigned(2, 20, 4, 8, true, false, false), // ldr w2, [x20, #8]
        ldst_unsigned(3, 21, 8, 0, false, false, true), // str x1, [x21]
        ldst_unsigned(4, 21, 4, 8, false, false, false), // str w2, [x21, #8]
        ldst_unsigned(5, 21, 1, 12, false, false, false), // strb w2, [x21, #12]
        ldst_unsigned(6, 21, 2, 14, false, false, false), // strh w2, [x21, #14]
        addsub_reg(7, 1, 2, 0, 0, false, false, true),
        exit_branch(),
    ];
    require_jit(&words, [0x1500, 0x1501]);
}

#[test]
fn simd_q_loads_and_stores_match_ir() {
    let words = vec![
        ldst_vector_unsigned(0, 20, 16, 0x40, false), // str q0, [x20, #64]
        ldst_vector_unsigned(2, 20, 16, 0x40, true),  // ldr q2, [x20, #64]
        ldst_vector_indexed(3, 21, 16, 0x20, false, true), // str q3, [x21, #32]!
        ldst_vector_indexed(4, 21, 16, -0x20, true, false), // ldr q4, [x21], #-32
        movz(5, 0x10, 0, true),
        ldst_vector_reg(5, 20, 5, 16, false, 0b011, true), // str q5, [x20, x5, lsl #4]
        ldst_vector_reg(6, 20, 5, 16, true, 0b011, true),  // ldr q6, [x20, x5, lsl #4]
        exit_branch(),
    ];
    require_jit(&words, 0..8u64);
}

#[test]
fn simd_narrow_loads_and_stores_match_ir() {
    let words = vec![
        ldst_vector_unsigned(0, 20, 8, 0x40, false), // str d0, [x20, #64]
        ldst_vector_unsigned(1, 20, 8, 0x40, true),  // ldr d1, [x20, #64]
        ldst_vector_unsigned(2, 20, 4, 0x48, false), // str s2, [x20, #72]
        ldst_vector_unsigned(3, 20, 4, 0x48, true),  // ldr s3, [x20, #72]
        ldst_vector_unsigned(4, 20, 2, 0x4c, false), // str h4, [x20, #76]
        ldst_vector_unsigned(5, 20, 2, 0x4c, true),  // ldr h5, [x20, #76]
        ldst_vector_unsigned(6, 20, 1, 0x4e, false), // str b6, [x20, #78]
        ldst_vector_unsigned(7, 20, 1, 0x4e, true),  // ldr b7, [x20, #78]
        exit_branch(),
    ];
    require_jit(&words, 0..8u64);
}

#[test]
fn simd_q_pairs_match_ir() {
    let words = vec![
        ldst_vector_pair(0, 1, 20, 16, 0x20, false, 0), // stp q0, q1, [x20, #32]
        ldst_vector_pair(2, 3, 20, 16, 0x20, true, 0),  // ldp q2, q3, [x20, #32]
        ldst_vector_pair(4, 5, 21, 16, -32, false, 2),  // stp q4, q5, [x21, #-32]!
        ldst_vector_pair(4, 5, 21, 16, 32, true, 1),    // ldp q4, q5, [x21], #32
        ldst_vector_pair(6, 7, 20, 8, 0x40, false, 0),  // stp d6, d7, [x20, #64]
        ldst_vector_pair(8, 9, 20, 8, 0x40, true, 0),   // ldp d8, d9, [x20, #64]
        ldst_vector_pair(10, 11, 20, 4, 0x50, false, 0), // stp s10, s11, [x20, #80]
        ldst_vector_pair(12, 13, 20, 4, 0x50, true, 0), // ldp s12, s13, [x20, #80]
        exit_branch(),
    ];
    require_jit(&words, 0..8u64);
}

#[test]
fn a_simd_prologue_that_saves_and_restores_q_registers_matches_ir() {
    // stp q0/q1 (pre-index), stp q2/q3 (offset), reload both, then the post-index epilogue. The
    // preheader passes v0..v3 into the header as 128-bit block parameters.
    let words = vec![
        ldst_vector_pair(0, 1, 31, 16, -32, false, 2),
        ldst_vector_pair(2, 3, 31, 16, 16, false, 0),
        ldst_vector_pair(2, 3, 31, 16, 16, true, 0),
        ldst_vector_pair(0, 1, 31, 16, 32, true, 1),
        exit_branch(),
    ];
    require_jit(&words, 0..8u64);
}

#[test]
fn a_q_store_in_a_loop_threads_i128_values_across_the_back_edge() {
    // The loop header reads v0/v1 before writing them, so they are 128-bit block parameters on
    // both the entry edge and the back edge.
    let words = vec![
        movz(5, 4, 0, true),
        ldst_vector_pair(0, 1, 20, 16, -32, false, 2), // loop: stp q0, q1, [x20, #-32]!
        addsub_imm(5, 5, 1, false, true, true, true),  // subs x5, x5, #1
        b_cond(1, -8),                                 // b.ne loop
        exit_branch(),
    ];
    require_jit(&words, 0..8u64);
}

// ---------------------------------------------------------------------------
// Entry and exit details
// ---------------------------------------------------------------------------

#[test]
fn pc_and_exit_reason_follow_the_bindings() {
    let words = counted_loop_words(2);
    let source = code_memory(&words);
    let region = lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default()).unwrap();
    for kind in ALLOCATORS {
        let compiled = compile_region(&region, kind);
        let runner = CompiledRunner::new(&compiled).unwrap();

        let mut mem = source.clone();
        let mut state = initial_state(0x1600);
        let exit = runner.run(&mut state, &mut mem.bytes);
        assert_eq!(exit.reason, ExitReason::Dispatch, "{kind:?}");
        // The final B at CODE + 20 branches to (CODE + 20) + 0x400.
        let next_pc = CODE + 20 + 0x400;
        let site = &compiled.exits[exit.site as usize];
        assert_eq!(site.pc, Some(next_pc), "{kind:?}");
        assert_eq!(state.pc, next_pc, "{kind:?}");
        assert_eq!(state.x[1], 2, "{kind:?}");
    }
}

#[test]
fn exit_encoding_round_trips() {
    for site in [0u32, 1, 7, 1000] {
        for reason in [ExitReason::Dispatch, ExitReason::Syscall, ExitReason::Halt] {
            let exit = rox_t2::backend::Exit {
                reason,
                site,
                region: 0,
            };
            assert_eq!(rox_t2::backend::Exit::decode(exit.encode()), exit);
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD lane, alignment, permutation, shift and multiply families
// ---------------------------------------------------------------------------

#[test]
fn simd_lane_extract_and_insert_execute_exactly() {
    // UMOV at every legal container, SMOV's sign extension, INS (general) and INS (element),
    // including a lane copy whose source and destination are the same register.
    let words = [
        simd_umov_smov(true, false, 8, 0, 1),     // umov x1, v0.d[1]
        simd_umov_smov(false, false, 0x0c, 0, 2), // umov w2, v0.s[1]
        simd_umov_smov(false, true, 0x07, 1, 3),  // smov w3, v1.b[3]
        simd_umov_smov(true, true, 0x04, 1, 4),   // smov x4, v1.h[1]
        // `imm5` addresses the full 128-bit container even with Q = 0; these are the forms
        // rox-a64's lane-to-GPR decoder used to miss (e.g. 0x0e143c01 mov w1, v0.s[2]).
        simd_umov_smov(false, false, 0x14, 0, 10), // umov w10, v0.s[2]
        simd_umov_smov(false, false, 0x1c, 0, 11), // umov w11, v0.s[3]
        simd_umov_smov(false, false, 0x12, 0, 12), // umov w12, v0.h[4]
        simd_umov_smov(false, false, 0x1e, 0, 13), // umov w13, v0.h[7]
        simd_umov_smov(false, false, 0x11, 0, 14), // umov w14, v0.b[8]
        simd_umov_smov(false, false, 0x1f, 0, 15), // umov w15, v0.b[15]
        simd_ins_general(true, 0x0c, 4, 2),        // ins v2.s[1], w4
        simd_ins_element(true, 0x0c, 0x00, 2, 2),  // ins v2.s[1], v2.s[0] (alias)
        simd_ins_element(true, 0x0f, 0x00, 3, 2),  // ins v2.b[7], v3.b[0]
        simd_ins_general(false, 0x02, 5, 6),       // ins v6.h[0], w5, Q = 0
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn simd_ext_aligns_bytes_exactly() {
    // Every 128-bit offset and every 64-bit offset, plus the aliasing shapes (Rd = Vn, Rd = Vm,
    // Vn = Vm) that a plan would produce.
    let mut words = Vec::new();
    for imm in 0..16u32 {
        words.push(simd_ext(true, imm, 0, 1, 2));
    }
    for imm in 0..8u32 {
        words.push(simd_ext(false, imm, 3, 4, 5));
    }
    words.extend([
        simd_ext(true, 5, 6, 7, 6),     // Rd = Vn
        simd_ext(true, 9, 8, 9, 9),     // Rd = Vm
        simd_ext(true, 3, 10, 10, 11),  // Vn = Vm
        simd_ext(false, 7, 12, 13, 13), // Q = 0, Rd = Vm
        exit_branch(),
    ]);
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn simd_permutations_match_the_interpreter() {
    // ZIP1 = 3, ZIP2 = 7, UZP1 = 1, UZP2 = 5, TRN1 = 2, TRN2 = 6. The 1d forms do not exist, so
    // every size = 3 case requires Q = 1.
    for opcode in [1u32, 2, 3, 5, 6, 7] {
        for size in 0..4u32 {
            for q in [false, true] {
                if size == 3 && !q {
                    continue;
                }
                let words = [simd_permute(q, size, opcode, 0, 1, 2), exit_branch()];
                for seed in 0..4u64 {
                    jit_vs_ir(&words, seed).unwrap_or_else(|error| {
                        panic!("opcode {opcode} size {size} q {q}: {error}")
                    });
                }
            }
        }
    }
    // Aliasing and self-permutation shapes in one region.
    let words = [
        simd_permute(true, 0, 3, 0, 0, 0),
        simd_permute(true, 2, 1, 3, 4, 3),
        simd_permute(true, 1, 7, 5, 5, 6),
        simd_permute(false, 0, 5, 7, 8, 8),
        simd_permute(false, 2, 2, 9, 10, 9),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn simd_ins_element_copies_a_nonzero_source_lane() {
    // A nonzero imm4 selects a source lane other than lane 0; T0's mask now accepts these words,
    // so the whole sequence is differential against rox-interp as usual.
    let words = [
        simd_ins_element(true, 0x0c, 0x08, 1, 2), // ins v2.s[1], v1.s[2]
        simd_ins_element(true, 0x0f, 0x03, 3, 2), // ins v2.b[7], v3.b[3]
        simd_ins_element(true, 0x06, 0x06, 4, 5), // ins v5.h[1], v4.h[3]
        simd_ins_element(true, 0x18, 0x00, 6, 7), // ins v7.d[1], v6.d[0]
        simd_ins_element(false, 0x06, 0x04, 8, 9), // ins v9.h[1], v8.h[2], Q = 0
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn simd_immediate_shifts_cover_every_amount() {
    // SHL amounts are 0..=width-1; the right shifts and SRI are encoded with 1..=width.
    for width in [8u32, 16, 32, 64] {
        for q in [false, true] {
            if width == 64 && !q {
                continue;
            }
            for amount in 0..width {
                let words = [vshl_imm(q, width, amount, 0, 1), exit_branch()];
                for seed in 0..2u64 {
                    jit_vs_ir(&words, seed)
                        .unwrap_or_else(|error| panic!("shl .{width} #{amount} q {q}: {error}"));
                }
            }
            for amount in 1..=width {
                for word in [
                    vushr_imm(q, width, amount, 2, 3),
                    vsshr_imm(q, width, amount, 4, 5),
                    vsri_imm(q, width, amount, 6, 7),
                ] {
                    let words = [word, exit_branch()];
                    for seed in 0..2u64 {
                        jit_vs_ir(&words, seed).unwrap_or_else(|error| {
                            panic!("shift .{width} #{amount} q {q} {word:#010x}: {error}")
                        });
                    }
                }
            }
        }
    }
    // Destination aliasing for SRI (reads Vd) and a shifted source equal to the destination.
    let words = [
        vsri_imm(true, 32, 4, 0, 0),
        vsri_imm(false, 16, 3, 1, 1),
        vushr_imm(true, 8, 1, 2, 3),
        vsshr_imm(true, 64, 5, 4, 4),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn simd_mla_and_mls_match_the_architecture() {
    for size in [1u32, 2] {
        for mls in [false, true] {
            for q in [false, true] {
                let words = [simd_mla(q, mls, size, 0, 1, 2), exit_branch()];
                for seed in 0..4u64 {
                    jit_vs_ir(&words, seed)
                        .unwrap_or_else(|error| panic!("mla size {size} mls {mls} q {q}: {error}"));
                }
            }
        }
    }
    // The accumulator aliases a multiplicand and the multiplier.
    let words = [
        simd_mla(true, false, 2, 0, 1, 0),
        simd_mla(true, true, 2, 2, 3, 2),
        simd_mla(false, false, 1, 4, 4, 5),
        simd_mla(false, true, 1, 6, 7, 7),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn mixed_lane_permute_shift_and_mla_sequence_matches_the_interpreter() {
    // One region with dependent vector operations, a V-to-V lane copy with a nonzero source, a
    // GPR extract and a Q store: this exercises liveness across the new families and the
    // interaction of the Q = 0/1 write rules in one block.
    let words = [
        ldst_vector_unsigned(0, 20, 16, 0, false),
        ldst_vector_unsigned(1, 20, 16, 16, false),
        vshl_imm(true, 32, 3, 0, 2),
        simd_permute(true, 0, 3, 2, 0, 3),
        simd_ext(true, 5, 3, 1, 4),
        simd_ins_element(true, 0x0c, 0x08, 4, 5),
        simd_umov_smov(true, true, 0x06, 4, 6),
        simd_umov_smov(false, false, 0x0f, 5, 7),
        simd_mla(true, false, 2, 1, 0, 5),
        vushr_imm(false, 16, 4, 5, 8),
        simd_permute(true, 1, 6, 8, 4, 9),
        ldst_vector_unsigned(9, 21, 16, 0, true),
        ldst_vector_unsigned(5, 22, 16, 0, true),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

// ---------------------------------------------------------------------------
// Register compares, widening multiplies and structure accesses
// ---------------------------------------------------------------------------

#[test]
fn simd_register_compares_match_the_interpreter() {
    // CMEQ, CMGT, CMGE, CMHI and CMHS at every lane size and both Q settings, with the register
    // numbers spread across aliasing and non-aliasing shapes.
    let mut words = Vec::new();
    for size in 0..4u32 {
        for (opcode, inverted) in [
            (0x11u32, true),
            (0x06, false),
            (0x07, false),
            (0x06, true),
            (0x07, true),
        ] {
            for q in [true, false] {
                if size == 3 && !q {
                    continue;
                }
                words.push(simd_cmp_reg(
                    q,
                    inverted,
                    size,
                    opcode,
                    1 + size,
                    5 + size,
                    size,
                ));
            }
        }
    }
    // Destination aliasing a source, at 4S and 2D.
    words.push(simd_cmp_reg(true, true, 2, 0x11, 3, 3, 3));
    words.push(simd_cmp_reg(true, false, 2, 0x06, 4, 3, 4));
    words.push(simd_cmp_reg(true, false, 2, 0x07, 4, 4, 4));
    words.push(simd_cmp_reg(true, true, 3, 0x11, 9, 8, 8));
    words.push(exit_branch());
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    require_jit(&words, 0..8u64);
}

#[test]
fn simd_widening_multiplies_match_the_interpreter() {
    // SMULL/SMULL2/UMULL/UMULL2 at 8-, 16- and 32-bit source lanes. Every result fills the whole
    // 128-bit container, so a Q = 0/1 pair must not be conflated with a 64-bit write rule.
    let mut words = Vec::new();
    for size in 0..3u32 {
        for q in [false, true] {
            for unsigned in [false, true] {
                words.push(simd_mull(q, unsigned, size, 1 + size, 5 + size, size));
            }
        }
    }
    // Destination aliasing both sources, and a dependent compare consuming a widened result.
    words.push(simd_mull(false, false, 2, 7, 8, 7));
    words.push(simd_mull(true, false, 1, 9, 9, 9));
    words.push(simd_mull(true, true, 0, 10, 11, 10));
    words.push(simd_cmp_reg(true, false, 2, 0x06, 7, 9, 12));
    words.push(vadd(true, 2, 13, 10, 12));
    words.push(exit_branch());
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    require_jit(&words, 0..8u64);
}

#[test]
fn simd_byte_lane_multiply_accumulate_matches_the_interpreter() {
    // MLA/MLS .8b/.16b: the byte form widens to halfword products and packs back, so both the
    // Q settings and the accumulator aliasing need to be exercised.
    let mut words = Vec::new();
    for mls in [false, true] {
        for q in [true, false] {
            words.push(simd_mla(q, mls, 0, 1, 2, 0));
            words.push(simd_mla(q, mls, 0, 3, 4, 3));
            words.push(simd_mla(q, mls, 1, 5, 6, 7));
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
    require_jit(&words, 0..8u64);
}

#[test]
fn simd_structure_multiple_loads_and_stores_match_the_interpreter() {
    // LD1/ST1 (multiple structures) at every register count and element size (including the
    // multi-register `.1d`/`.2d` lists HotSpot uses), Q = 0/1, with and without post-index. A register list that wraps past v31 is included.
    let mut words = Vec::new();
    for size in 0..4u32 {
        for q in [true, false] {
            // Every count is valid at size 3 too (`.1d`/`.2d` lists).
            for opcode in [0x7u32, 0xa, 0x6, 0x2] {
                words.push(ldst_struct_multiple(q, true, false, opcode, size, 20, 4, 0));
                words.push(ldst_struct_multiple(
                    q, false, false, opcode, size, 20, 4, 0,
                ));
            }
        }
    }
    // Immediate and register post-index forms.
    words.push(ldst_struct_multiple(true, true, true, 0xa, 0, 20, 8, 31));
    words.push(ldst_struct_multiple(true, false, true, 0xa, 1, 21, 8, 31));
    words.push(ldst_struct_multiple(true, true, true, 0xa, 2, 21, 10, 22));
    words.push(ldst_struct_multiple(false, false, true, 0x7, 1, 22, 10, 22));
    // A register list wrapping past v31 (v30, v31, v0, v1).
    words.push(ldst_struct_multiple(true, true, false, 0x2, 0, 20, 30, 0));
    words.push(ldst_struct_multiple(false, false, false, 0x2, 2, 20, 30, 0));
    words.push(exit_branch());
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    require_jit(&words, 0..8u64);
}

#[test]
fn simd_structure_single_lane_loads_and_stores_match_the_interpreter() {
    // LD1/ST1 (single structure): one lane at every element size and index, with both Q settings
    // and the post-index forms. The lane insert also checks the Q = 0 high-half write rule.
    let mut words = Vec::new();
    for q in [false, true] {
        let byte_lanes = if q { 16 } else { 8 };
        for index in 0..byte_lanes {
            words.push(ldst_struct_single(q, false, false, 0, index & 7, 20, 2, 0));
            words.push(ldst_struct_single(q, true, false, 0, index & 7, 20, 3, 0));
        }
        let half_lanes = if q { 8 } else { 4 };
        for index in 0..half_lanes {
            words.push(ldst_struct_single(
                q,
                false,
                false,
                1,
                (index & 3) << 1,
                20,
                4,
                0,
            ));
            words.push(ldst_struct_single(
                q,
                true,
                false,
                1,
                (index & 3) << 1,
                20,
                5,
                0,
            ));
        }
        let word_lanes = if q { 4 } else { 2 };
        for index in 0..word_lanes {
            words.push(ldst_struct_single(
                q,
                false,
                false,
                2,
                (index & 1) << 2,
                20,
                6,
                0,
            ));
            words.push(ldst_struct_single(
                q,
                true,
                false,
                2,
                (index & 1) << 2,
                20,
                7,
                0,
            ));
        }
        words.push(ldst_struct_single(q, true, false, 2, 1, 20, 8, 0));
        words.push(ldst_struct_single(q, false, false, 2, 1, 20, 8, 0));
    }
    // Post-index by the element size, and by a register.
    words.push(ldst_struct_single(true, true, true, 0, 3, 20, 9, 31));
    words.push(ldst_struct_single(true, false, true, 1, 2, 20, 9, 31));
    words.push(ldst_struct_single(false, true, true, 2, 4, 21, 10, 31));
    words.push(ldst_struct_single(true, true, true, 2, 1, 21, 11, 22));
    words.push(ldst_struct_single(true, false, true, 0, 0, 22, 11, 22));
    words.push(exit_branch());
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    require_jit(&words, 0..8u64);
}

#[test]
fn a_structure_copy_loop_with_post_index_matches_the_interpreter() {
    // The canonical LD1/ST1 loop: copy two 16-byte chunks with post-indexed structure accesses
    // and a flag-setting countdown, which makes the writeback and the loop-carried V state part
    // of one region.
    let words = [
        movz(0, 2, 0, true),
        addsub_imm(1, 20, 0, false, false, false, true),
        addsub_imm(2, 20, 0x100, false, false, false, true),
        ldst_struct_multiple(true, true, true, 0x7, 0, 1, 0, 31),
        ldst_struct_multiple(true, false, true, 0x7, 0, 2, 0, 31),
        addsub_imm(0, 0, 1, false, true, true, true),
        b_cond(1, -12),
        exit_branch(),
    ];
    require_jit(&words, 0..8u64);
}

#[test]
fn simd_bitwise_three_operand_forms_match_the_interpreter() {
    // BIC/ORN and the bit-select forms BSL/BIT/BIF. These read the destination, so aliasing
    // patterns matter: the destination may be either source or both. Every selector and every
    // aliasing pattern is checked on its own: chaining them in one sequence lets a later form
    // overwrite the register a wrong earlier form produced, which hides the bug.
    for q in [true, false] {
        for (u, size) in [(false, 1u32), (false, 3), (true, 1), (true, 2), (true, 3)] {
            for (name, rd, rn, rm) in [
                ("plain", 2u32, 3u32, 4u32),
                ("dest=vn", 3, 3, 4),
                ("dest=vm", 4, 5, 4),
                ("dest=vn=vm", 5, 5, 5),
            ] {
                let words = [vlogical(q, u, size, rd, rn, rm), exit_branch()];
                let region = lift_words(&words);
                let lifted: usize = region
                    .blocks
                    .iter()
                    .map(|block| block.instruction_count)
                    .sum();
                assert_eq!(
                    lifted,
                    words.len(),
                    "{name} q={q} u={u} size={size}: {}",
                    region.function.to_text()
                );
                require_jit(&words, 0..4u64);
            }
        }
    }
}

#[test]
fn bit_inserts_vn_under_the_vm_mask() {
    // BIT Vd, Vn, Vm inserts the bits of Vn where Vm is set: with Vd = all ones, Vn = zero and
    // Vm = 0x33 the result is 0xcc in every byte. The BIF complement (Vd = 0x33) is checked in
    // the same loop so a swap of the two source registers cannot pass.
    for (word, expected) in [
        (
            vlogical(true, true, 2, 2, 3, 4),
            0xcccc_cccc_cccc_cccc_cccc_cccc_cccc_ccccu128,
        ),
        (
            vlogical(true, true, 3, 2, 3, 4),
            0x3333_3333_3333_3333_3333_3333_3333_3333,
        ),
    ] {
        let words = [word, exit_branch()];
        let source = code_memory(&words);
        let region =
            lift_region(&source, CODE, Persona::BASELINE, RegionConfig::default()).unwrap();
        let config = BackendConfig::from_lifted_region(&region);
        let compiled = compile_function(&region.function, &config).unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = initial_state(0);
        state.v[2] = u128::MAX;
        state.v[3] = 0;
        state.v[4] = 0x3333_3333_3333_3333_3333_3333_3333_3333;
        let mut mem = source.clone();
        runner.run(&mut state, &mut mem.bytes);
        assert_eq!(state.v[2], expected, "word {word:#010x}");
        for seed in 0..4u64 {
            require_jit(&words, [seed]);
        }
    }
}

/// Boundary containers for a lane width: unsigned maximum, signed minimum, signed maximum,
/// alternating sign bits and a mixed pattern, so the maximum/minimum selection is exercised at
/// both ends of both orders and on ties.
fn pairwise_boundary_containers(lane: rox_ir::VectorLane) -> [u128; 5] {
    let bits = u32::from(lane.bits());
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let sign = 1u128 << (bits - 1);
    let mut alternating = 0u128;
    let mut mixed = 0u128;
    for index in 0..u32::from(lane.lanes()) {
        let shift = index * bits;
        alternating |= (if index % 2 == 0 { sign } else { mask & !sign }) << shift;
        // A cheap hash keeps the lanes distinct without pulling in a dependency.
        let value = (index as u128)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0x1234_5678_9abc_def0);
        mixed |= (value & mask) << shift;
    }
    [0, mask, sign, sign | 1, alternating ^ mixed]
}

#[test]
fn pairwise_operations_match_the_interpreter() {
    // Every pairwise encoding at every lane size and both Q settings, including the .2d ADDP,
    // with the destination aliasing each source and both at once.
    let mut words = Vec::new();
    for q in [true, false] {
        for size in 0..3u32 {
            for (u, opcode) in [
                (false, 0x17u32),
                (false, 0x14),
                (true, 0x14),
                (false, 0x15),
                (true, 0x15),
            ] {
                words.push(simd_three_same(q, u, size, 2, opcode, 1, 0));
                words.push(simd_three_same(q, u, size, 2, opcode, 0, 0));
                words.push(simd_three_same(q, u, size, 2, opcode, 1, 1));
                words.push(simd_three_same(q, u, size, 1, opcode, 1, 1));
            }
        }
        words.push(simd_three_same(true, false, 3, 2, 0x17, 1, 0));
        words.push(simd_three_same(true, false, 3, 1, 0x17, 1, 1));
        words.push(simd_three_same(true, false, 3, 1, 0x17, 1, 2));
    }
    words.push(exit_branch());
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    require_jit(&words, 0..8u64);
    // The extremes the random state rarely produces: each pairwise op on boundary lanes.
    for (size, lane) in [
        (0u32, rox_ir::VectorLane::B),
        (1, rox_ir::VectorLane::H),
        (2, rox_ir::VectorLane::S),
    ] {
        let mut words = Vec::new();
        for (u, opcode) in [(false, 0x14u32), (true, 0x14), (false, 0x15), (true, 0x15)] {
            words.push(simd_three_same(false, u, size, 2, opcode, 1, 0));
            words.push(simd_three_same(true, u, size, 2, opcode, 1, 0));
        }
        words.push(simd_three_same(false, false, size, 2, 0x17, 1, 0));
        words.push(exit_branch());
        let containers = pairwise_boundary_containers(lane);
        for (index, lhs) in containers.iter().enumerate() {
            for rhs in &containers {
                let mut state = initial_state(0x51 + index as u64);
                state.v[1] = *lhs;
                state.v[2] = *rhs;
                differential_region_from(&words, state, 64)
                    .unwrap_or_else(|error| panic!("{} {error}", lane.name()));
            }
        }
    }
}

/// Index bytes that exercise every table window boundary: in-range bytes for all four
/// registers, the first and last byte of each window, and indices past the end of the table.
fn table_index_container(count: u32) -> u128 {
    let mut indexes = [0u8; 16];
    let interesting = [
        0u8, 1, 2, 15, 16, 17, 31, 32, 47, 48, 63, 64, 127, 128, 200, 255,
    ];
    for (slot, value) in indexes.iter_mut().enumerate() {
        *value = interesting[slot];
    }
    let _ = count;
    u128::from_le_bytes(indexes)
}

#[test]
fn table_lookups_match_the_interpreter() {
    // TBL/TBX with one to four registers, both Q settings, and the destination aliasing the
    // index, a table register and both; one case lets the table wrap v31 -> v0.
    let mut words = Vec::new();
    for q in [false, true] {
        for count in 1..=4u32 {
            for extend in [false, true] {
                words.push(simd_tbl(q, extend, count, 1, 2, 0));
                words.push(simd_tbl(q, extend, count, 1, 0, 0));
                words.push(simd_tbl(q, extend, count, 3, 2, 3));
                words.push(simd_tbl(q, extend, count, 31, 30, 31));
                words.push(simd_tbl(q, extend, count, 30, 30, 30));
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
    require_jit(&words, 0..8u64);

    // The random state puts almost every index outside the table, so also run the exact window
    // boundaries with a hand-built V state.
    for count in 1..=4u32 {
        for (q, extend) in [(false, false), (true, false), (false, true), (true, true)] {
            let words = [
                simd_tbl(q, extend, count, 1, 2, 0),
                simd_tbl(q, extend, count, 1, 0, 0),
                exit_branch(),
            ];
            for slot in 0..count {
                for table_byte in [0x00u8, 0x11, 0x80, 0xff] {
                    let mut state = initial_state(0x27 + u64::from(count));
                    state.v[1 + slot as usize] = u128::from_le_bytes([table_byte; 16]);
                    state.v[2] = table_index_container(count);
                    state.v[0] = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeffu128;
                    differential_region_from(&words, state, 64).unwrap();
                }
            }
        }
    }
}

#[test]
fn fp_gpr_moves_match_the_interpreter() {
    // FMOV between a GPR and S/D: both directions, both widths, and a discarded XZR
    // destination.
    let words = [
        fmov_gpr(true, true, 1, 2),
        fmov_gpr(false, true, 2, 3),
        fmov_gpr(true, true, 3, 4),
        fmov_gpr(true, false, 4, 5),
        fmov_gpr(false, false, 5, 6),
        fmov_gpr(true, true, 7, 31),
        fmov_gpr(true, true, 8, 8),
        exit_branch(),
    ];
    let region = lift_words(&words);
    let lifted: usize = region
        .blocks
        .iter()
        .map(|block| block.instruction_count)
        .sum();
    assert_eq!(lifted, words.len(), "{}", region.function.to_text());
    require_jit(&words, 0..8u64);
}
// ---------------------------------------------------------------------------
// Exclusives, LSE atomics and MSR TPIDR_EL0
// ---------------------------------------------------------------------------

#[test]
fn exclusive_load_store_matches_the_interpreter() {
    // Success, a value-changed failure, an address-mismatch failure and a surrounding normal
    // load/store, at every width and with and without acquire/release.
    for size in [1u8, 2, 4, 8] {
        for acquire in [false, true] {
            let words = [
                ldxr(2, 20, size, acquire),
                stxr(3, 2, 20, size, acquire), // success: 0
                ldxr(4, 20, size, acquire),
                ldst_unsigned(0, 20, size, 0, false, false, size == 8),
                stxr(5, 4, 20, size, acquire), // value changed: 1
                ldxr(6, 20, size, acquire),
                stxr(7, 6, 21, size, acquire), // wrong address: 1
                exit_branch(),
            ];
            for seed in 0..6u64 {
                jit_vs_ir(&words, seed).unwrap();
            }
        }
    }
}

#[test]
fn lse_read_modify_write_matches_the_interpreter() {
    // Every operation at every width, with rs == rt aliasing and both acquire and release.
    for op in [
        LSE_ADD, LSE_CLR, LSE_SET, LSE_EOR, LSE_SMAX, LSE_SMIN, LSE_UMAX, LSE_UMIN, LSE_SWP,
    ] {
        for size in [1u8, 2, 4, 8] {
            for (acquire, release) in [(false, false), (true, false), (false, true), (true, true)] {
                let words = [
                    lse(op, 0, 1, 20, size, acquire, release),
                    lse(op, 0, 0, 20, size, acquire, release), // Rt = Rs: old and source alias
                    lse(op, 31, 2, 20, size, acquire, release), // XZR source: operand zero
                    lse(op, 3, 31, 20, size, acquire, release), // XZR destination: no write
                    exit_branch(),
                ];
                for seed in 0..4u64 {
                    jit_vs_ir(&words, seed).unwrap();
                }
            }
        }
    }
}

#[test]
fn cas_compare_and_swap_matches_the_interpreter() {
    // The first CAS succeeds (expected value loaded from memory), the second one fails because
    // the replacement is visible; CAS writes the old value to Ws and leaves Wt untouched.
    for size in [1u8, 2, 4, 8] {
        for (acquire, release) in [(false, false), (true, false), (false, true), (true, true)] {
            let words = [
                ldst_unsigned(0, 20, size, 0, true, false, size == 8),
                addsub_imm(1, 0, 1, false, false, false, size == 8),
                cas(0, 1, 20, size, acquire, release), // succeeds
                cas(0, 1, 20, size, acquire, release), // fails, memory already changed
                exit_branch(),
            ];
            for seed in 0..6u64 {
                jit_vs_ir(&words, seed).unwrap();
            }
        }
    }
}

#[test]
fn cas_mutex_loop_matches_the_interpreter() {
    // A lock-free mutex-like sequence: spin on the lock word until it is zero, claim it with
    // STXR (retrying when the monitor fails), increment a protected counter and release it.
    // It exercises LDXR/STXR/CBZ in a backward-branch region and both allocators.
    let words = [
        movz(1, 0, 0, true),                             // x1 = 0 (unlocked)
        ldst_unsigned(1, 20, 4, 0, false, false, false), // lock = 0
        ldxr(3, 20, 4, true),                            // loop:
        cbz(3, -4, true, false),                         // locked -> retry the LDXR
        movz(4, 1, 0, true),                             // x4 = 1 (locked)
        stxr(5, 4, 20, 4, true),
        cbz(5, -16, true, false), // monitor lost -> retry
        ldst_unsigned(6, 20, 4, 4, true, false, false), // ldr w6, [x20, #4]
        addsub_imm(6, 6, 1, false, false, false, false),
        ldst_unsigned(6, 20, 4, 4, false, false, false), // str w6, [x20, #4]
        ldst_unsigned(31, 20, 4, 0, false, false, false), // unlock
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn msr_tpidr_el0_is_written_and_read_back() {
    // MSR TPIDR_EL0 must update the same CpuState field T0 uses; MRS reads it back, and the
    // whole state (including tpidr_el0) is compared against the interpreter.
    let words = [
        msr_tpidr_el0(0),
        mrs_tpidr_el0(1),
        msr_tpidr_el0(2),
        exit_branch(),
    ];
    for seed in 0..8u64 {
        jit_vs_ir(&words, seed).unwrap();
    }
}

#[test]
fn lifted_casp_matches_the_ir_evaluator() {
    // rox-a64 does not decode CASP and rox-interp therefore cannot execute it, so this test
    // compares the lifter's synthesized Op::Atomic + backend against the IR evaluator instead
    // of T0. Both allocators and both element widths are covered.
    for size in [4u8, 8] {
        for succeed in [false, true] {
            let words = [casp(0, 2, 20, size, true, false), exit_branch()];
            let region = lift_words(&words);
            let mut expected_mem = code_memory(&words);
            let mut expected_state = initial_state(0);
            let old0 = expected_mem.load(DATA, size as usize).unwrap();
            let old1 = expected_mem
                .load(DATA + u64::from(size), size as usize)
                .unwrap();
            let mask = if size == 8 {
                u64::MAX
            } else {
                (1u64 << (u32::from(size) * 8)) - 1
            };
            expected_state.x[0] = if succeed { old0 } else { old0 ^ 1 };
            expected_state.x[1] = if succeed { old1 } else { old1 ^ 1 };
            expected_state.x[2] = 0x1111_2222_3333_4444 & mask;
            expected_state.x[3] = 0x5555_6666_7777_8888 & mask;
            let inputs = [
                expected_state.x[0],
                expected_state.x[1],
                expected_state.x[2],
                expected_state.x[3],
            ];
            let expected_pc = run_ir(&region, &mut expected_state, &mut expected_mem).unwrap();

            for kind in ALLOCATORS {
                let compiled = compile_region(&region, kind);
                let runner = CompiledRunner::new(&compiled).unwrap();
                let mut actual_state = initial_state(0);
                let mut actual_mem = code_memory(&words);
                actual_state.x[0] = inputs[0];
                actual_state.x[1] = inputs[1];
                actual_state.x[2] = inputs[2];
                actual_state.x[3] = inputs[3];
                let exit = runner.run(&mut actual_state, &mut actual_mem.bytes);
                let site = &compiled.exits[exit.site as usize];
                assert_eq!(site.pc, Some(expected_pc));
                assert_same_state(
                    &expected_state,
                    &actual_state,
                    expected_pc,
                    actual_state.pc,
                    &format!("CASP.{size}.succeed={succeed} {}", kind.name()),
                );
                assert_same_memory(
                    &expected_mem,
                    &actual_mem,
                    &format!("CASP.{size}.succeed={succeed} {}", kind.name()),
                );
            }
        }
    }
}
