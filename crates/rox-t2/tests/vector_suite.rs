//! The AdvSIMD forms the "% of native" suite (benchmarks/suite) needed T0 for under T2:
//! SMLAL/UMLAL/SMLSL/UMLSL (and their `2` forms), SSRA/USRA, DUP (element, scalar), CNT and the
//! interleaved LD2/LD3/LD4 and ST2/ST3/ST4 structure accesses.
//!
//! Each sequence is run through rox-interp, through the IR evaluator and through generated code
//! (both allocators), and all three must agree on the whole architectural state and the data
//! page.

mod common;

use common::*;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const EXIT: u32 = 0x1400_0100; // b +0x400: leaves the region with a bound exit

/// Interpreter vs IR, then interpreter vs generated code.
fn check(words: &[u32]) {
    let mut words = words.to_vec();
    words.push(EXIT);
    for seed in 0..6u64 {
        differential_region(&words, seed, 64).unwrap_or_else(|error| panic!("{error}"));
        for alloc in [AllocKind::StackSlots, AllocKind::LinearScan] {
            let mut interp_mem = code_memory(&words);
            let mut interp_state = initial_state(seed);
            run_interp(&mut interp_state, &mut interp_mem, words.len())
                .unwrap_or_else(|error| panic!("interp: {error}"));

            let mut native_mem = code_memory(&words);
            let mut native_state = initial_state(seed);
            let region = lift_region(
                &native_mem,
                CODE,
                rox_a64::Persona::BASELINE,
                RegionConfig::default(),
            )
            .unwrap();
            let config = BackendConfig::from_lifted_region(&region).with_alloc(alloc);
            let compiled = compile_function(&region.function, &config)
                .unwrap_or_else(|error| panic!("{}: {error}", alloc.name()));
            let runner = CompiledRunner::new(&compiled).unwrap();
            runner.run(&mut native_state, &mut native_mem.bytes);
            assert_eq!(
                native_state.pc,
                interp_state.pc,
                "{} words {words:08x?} seed {seed}: pc",
                alloc.name()
            );
            assert_eq!(
                native_state.x,
                interp_state.x,
                "{} words {words:08x?} seed {seed}: x",
                alloc.name()
            );
            for reg in 0..32 {
                assert_eq!(
                    native_state.vr(reg),
                    interp_state.vr(reg),
                    "{} words {words:08x?} seed {seed}: v{reg}",
                    alloc.name()
                );
            }
            assert!(
                native_mem.bytes == interp_mem.bytes,
                "{} words {words:08x?} seed {seed}: memory",
                alloc.name()
            );
        }
    }
}

#[test]
fn widening_multiply_accumulate_matches_the_interpreter() {
    check(&[
        0x0EA2_8020, // smlal  v0.2d, v1.2s, v2.2s
        0x4EA2_8023, // smlal2 v3.2d, v1.4s, v2.4s
        0x2E62_A024, // umlsl  v4.4s, v1.4h, v2.4h
        0x6E22_8025, // umlal2 v5.8h, v1.16b, v2.16b
        0x4E62_A026, // smlsl2 v6.4s, v1.8h, v2.8h
    ]);
}

#[test]
fn shift_right_accumulate_matches_the_interpreter() {
    check(&[
        0x2F2E_1420, // usra v0.2s, v1.2s, #18
        0x4F3D_1423, // ssra v3.4s, v1.4s, #3
        0x4F0F_1424, // ssra v4.16b, v1.16b, #1
        0x6F41_1425, // usra v5.2d, v1.2d, #63
    ]);
}

#[test]
fn scalar_element_moves_and_popcount_match_the_interpreter() {
    check(&[
        0x5E18_0420, // mov d0, v1.d[1]
        0x5E1C_0423, // mov s3, v1.s[3]
        0x5E13_0464, // mov b4, v3.b[9]
        0x4E20_5825, // cnt v5.16b, v1.16b
        0x0E20_5846, // cnt v6.8b, v2.8b
    ]);
}

#[test]
fn interleaved_structure_loads_and_stores_match_the_interpreter() {
    check(&[
        0x4C40_0284, // ld4 {v4.16b-v7.16b}, [x20]
        0x4CDF_8A88, // ld2 {v8.4s, v9.4s}, [x20], #32
        0x0C40_42AA, // ld3 {v10.8b-v12.8b}, [x21]
        0x4C00_06A4, // st4 {v4.8h-v7.8h}, [x21]
        0x0C00_4AE1, // st3 {v1.2s-v3.2s}, [x23]
        0x4C00_8EC2, // st2 {v2.2d, v3.2d}, [x22]
        0x4C40_8EC8, // ld2 {v8.2d, v9.2d}, [x22]
    ]);
}

/// FPSR.QC set by a lifted saturating operation is visible to an `MRS x0, FPSR` that runs in a
/// later region (here: in T0, after an indirect exit), exactly as under rox-interp.
#[test]
fn saturation_in_one_region_is_seen_by_mrs_fpsr_in_the_next() {
    let words = [
        simd_three_same(true, false, 0, 11, 0x01, 10, 9), // sqadd v9.16b, v10.16b, v11.16b
        br(5),
        0xD503_201F, // nop (skipped)
        0xD53B_4420, // mrs x0, fpsr
    ];
    let seed = |state: &mut rox_state::CpuState| {
        state.fpsr = 0;
        state.x[5] = CODE + 12;
        state.set_vr(10, u128::from_le_bytes([0x80; 16]));
        state.set_vr(11, u128::from_le_bytes([0xff; 16]));
    };
    let mut reference_mem = code_memory(&words);
    let mut reference = initial_state(1);
    seed(&mut reference);
    run_interp(&mut reference, &mut reference_mem, 3).unwrap();
    assert_eq!(reference.x[0], 1 << 27, "rox-interp reports QC");

    for alloc in [AllocKind::StackSlots, AllocKind::LinearScan] {
        let mut mem = code_memory(&words);
        let mut state = initial_state(1);
        seed(&mut state);
        let region = lift_region(
            &mem,
            CODE,
            rox_a64::Persona::BASELINE,
            RegionConfig::default(),
        )
        .unwrap();
        let config = BackendConfig::from_lifted_region(&region).with_alloc(alloc);
        let compiled = compile_function(&region.function, &config).unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        runner.run(&mut state, &mut mem.bytes);
        assert_eq!(state.pc, CODE + 12, "{}: the indirect exit", alloc.name());
        rox_interp::step(&mut state, &mut mem).unwrap();
        assert_eq!(state.x[0], reference.x[0], "{}: MRS FPSR", alloc.name());
        assert_eq!(state.vr(9), reference.vr(9), "{}: v9", alloc.name());
    }
}

/// V registers written inside a loop are committed lazily: the loop body keeps its
/// accumulators (v30/v31, read every iteration) as SSA values with no per-iteration SetState,
/// the loop exit writes them home, and the result matches rox-interp. (v28/v29 are rewritten
/// before they are read, but the next iteration's load can fault and must see them, so they
/// are still committed each iteration.)
#[test]
fn loop_carried_vector_accumulators_stay_out_of_cpu_state() {
    // The matrix suite's inner loop: two SMLAL accumulators over a strided load.
    let words = [
        0x3dc0_001c, // ldr    q28, [x0]
        0x910a_0000, // add    x0, x0, #0x280
        0x4ddf_c85d, // ld1r   {v29.4s}, [x2], #4
        0x0ebd_839e, // smlal  v30.2d, v28.2s, v29.2s
        0x4ebd_839f, // smlal2 v31.2d, v28.4s, v29.4s
        0xeb04_001f, // cmp    x0, x4
        0x54ff_ff41, // b.ne   CODE
        EXIT,
    ];
    let mem = code_memory(&words);
    let region = lift_region(
        &mem,
        CODE,
        rox_a64::Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap();
    let body = region.region_block(CODE).expect("loop body");
    for inst in region.function.insts(body.block).unwrap() {
        let inst = region.function.inst(*inst).unwrap();
        assert!(
            !matches!(
                inst.kind(),
                rox_ir::InstKind::SetState {
                    key: rox_ir::StateKey::V(30 | 31),
                    ..
                }
            ),
            "{}",
            region.function.to_text()
        );
    }
    // Run it against rox-interp with the loop bounded to a few iterations inside the page.
    for (seed, trips) in [(1u64, 1u64), (2, 3), (3, 7)] {
        let seed_state = |state: &mut rox_state::CpuState| {
            state.x[0] = 0x2000;
            state.x[4] = 0x2000 + 0x280 * trips;
            state.x[2] = 0x3000;
        };
        let mut reference = initial_state(seed);
        seed_state(&mut reference);
        let mut reference_mem = code_memory(&words);
        while reference.pc != CODE + 0x41c {
            rox_interp::step(&mut reference, &mut reference_mem).unwrap();
        }
        for alloc in [AllocKind::StackSlots, AllocKind::LinearScan] {
            let config = BackendConfig::from_lifted_region(&region).with_alloc(alloc);
            let compiled = compile_function(&region.function, &config).unwrap();
            let runner = CompiledRunner::new(&compiled).unwrap();
            let mut state = initial_state(seed);
            seed_state(&mut state);
            let mut memory = code_memory(&words);
            runner.run(&mut state, &mut memory.bytes);
            for reg in [0usize, 2] {
                assert_eq!(state.x[reg], reference.x[reg], "{} x{reg}", alloc.name());
            }
            for reg in 28..32 {
                assert_eq!(state.vr(reg), reference.vr(reg), "{} v{reg}", alloc.name());
            }
        }
    }
}
