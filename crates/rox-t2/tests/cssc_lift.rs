//! FEAT_CSSC lowering: ABS/CNT/CTZ and SMAX/SMIN/UMAX/UMIN (register and immediate) lift
//! natively instead of refusing the region, and the generated code matches rox-interp on both
//! allocators, including the edge values (0, the most negative value, all ones).

mod common;

use common::*;
use rox_t2::backend::{AllocKind, BackendConfig, CompiledRunner, compile_function};
use rox_t2::lifter::{RegionConfig, lift_region};

const ALLOCS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];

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

fn cssc_words() -> Vec<u32> {
    let mut words = Vec::new();
    for sf in [0u32, 1] {
        let top = sf << 31;
        // ABS/CNT/CTZ x3, x4 (and the W forms), plus Rn = XZR.
        for op in [0x5AC0_2000u32, 0x5AC0_1C00, 0x5AC0_1800] {
            words.push(top | op | (4 << 5) | 3);
            words.push(top | op | (31 << 5) | 5);
        }
        // SMAX/UMAX/SMIN/UMIN x6, x7, x8 and with XZR operands.
        for opc in 0..4u32 {
            words.push(top | 0x1AC0_6000 | (8 << 16) | (opc << 10) | (7 << 5) | 6);
            words.push(top | 0x1AC0_6000 | (31 << 16) | (opc << 10) | (7 << 5) | 9);
            // Immediates: 0x00, 0x7f, 0x80 (-128 signed / 128 unsigned), 0xff.
            for imm in [0u32, 0x7f, 0x80, 0xff] {
                words.push(top | 0x11C0_0000 | (opc << 18) | (imm << 10) | (7 << 5) | 10);
            }
        }
    }
    words
}

#[test]
fn cssc_lifts_and_matches_the_interpreter() {
    let edges = [
        0u64,
        1,
        u64::MAX,
        0x8000_0000_0000_0000,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000,
        0x7fff_ffff,
        0xffff_ffff,
        0x0f0f_1234_8000_00ff,
    ];
    for word in cssc_words() {
        let words = [word, exit_branch()];
        for seed in 0..4u64 {
            let state = initial_state(seed);
            differential_lifted(&words, state).unwrap();
        }
        for (i, a) in edges.iter().enumerate() {
            let mut state = initial_state(i as u64);
            state.x[4] = *a;
            state.x[7] = *a;
            state.x[8] = edges[(i + 3) % edges.len()];
            differential_lifted(&words, state).unwrap();
        }
    }
}
