mod common;

use common::*;
use rox_a64::Persona;
use rox_ir::{InstKind, StateKey};
use rox_t2::PassManager;
use rox_t2::lifter::{ExitKind, MAX_BLOCK_INSNS, RegionConfig, lift_region};

fn lift(words: &[u32]) -> rox_t2::lifter::LiftedRegion {
    lift_region(
        &code_memory(words),
        CODE,
        Persona::BASELINE,
        RegionConfig::default(),
    )
    .unwrap()
}

/// if/else with a join. a == b when equal is true.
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

/// compare, conditional branch, then a join.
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

#[test]
fn if_else_region_has_join_parameters_and_pads() {
    for (a, b) in [(1u32, 1u32), (1, 2)] {
        let region = lift(&if_else_words(a, b));
        region.function.verify().unwrap();
        assert!(
            region.blocks.len() >= 3,
            "expected a real CFG: {:?}",
            region.blocks
        );
        let join = region.block_for_pc(CODE + 28).expect("join block");
        let predecessors = region.function.predecessors(join);
        assert!(
            predecessors.len() >= 2,
            "join should have two predecessors: {predecessors:?}; blocks {:?}; exits {:?}; text {}",
            region.blocks,
            region.exits,
            region.function.to_text()
        );
        // The pruned ABI: only the join reads a key it does not define (x3).
        let header = region.region_block(CODE).expect("header");
        assert!(header.param_keys.is_empty(), "{header:?}");
        let join_block = region.region_block(CODE + 28).expect("join");
        assert_eq!(join_block.param_keys, vec![StateKey::Reg(3)]);
        for block in &region.blocks {
            assert_eq!(block.param_count, block.param_keys.len());
            assert!(
                block.param_count < region.function.live_out().len(),
                "a pass-through parameter survived at {:#x}",
                block.pc
            );
        }
        let old_params = 33 * region.function.block_count();
        let new_params: usize = region.blocks.iter().map(|block| block.param_count).sum();
        assert!(
            new_params * 8 <= old_params,
            "pruning kept {new_params} parameters of the old {old_params}"
        );
        check_pruned_params(&region);
        check_state_maps(&region);
        for seed in 0..4 {
            differential_region(&if_else_words(a, b), seed, 64).unwrap();
        }
    }
}

#[test]
fn counted_loop_zero_one_and_many_iterations() {
    for n in [0u32, 1, 5, 17] {
        let words = counted_loop_words(n);
        let region = lift(&words);
        region.function.verify().unwrap();
        let loop_body = region.block_for_pc(CODE + 8).expect("loop body");
        let test = region.block_for_pc(CODE + 12).expect("loop test");
        assert!(region.function.successors(loop_body).contains(&test));
        assert!(region.function.successors(test).contains(&loop_body));
        assert!(region.blocks.iter().any(|block| block.pc == CODE + 8));
        for seed in 0..3 {
            differential_region(&words, seed, 512).unwrap();
        }
    }
}

#[test]
fn nested_loop_region_has_outer_and_inner_back_edges() {
    let words = nested_loop_words();
    let region = lift(&words);
    region.function.verify().unwrap();
    let outer = region.block_for_pc(CODE + 8).expect("outer body");
    let inner = region.block_for_pc(CODE + 20).expect("inner body");
    let outer_test = region.block_for_pc(CODE + 32).expect("outer test");
    assert!(region.function.successors(inner).contains(&inner));
    assert!(region.function.successors(outer_test).contains(&outer));
    for seed in 0..3 {
        differential_region(&words, seed, 1024).unwrap();
    }
}

#[test]
fn tbz_dispatch_region_matches_interp() {
    for bit in [0u32, 7, 40, 63] {
        let words = tbz_words(bit);
        let region = lift(&words);
        region.function.verify().unwrap();
        assert_eq!(
            region.exits.len(),
            1,
            "blocks {:?}; exits {:?}; text {}",
            region.blocks,
            region.exits,
            region.function.to_text()
        );
        assert_eq!(region.exits[0].kind, ExitKind::Branch);
        for seed in 0..4 {
            differential_region(&words, seed, 64).unwrap();
        }
    }
}

#[test]
fn early_return_is_a_region_exit() {
    // x1 = 0 takes the RET arm; x1 = 1 falls through to the normal exit.
    for value in [0u32, 1] {
        let words = vec![
            movz(1, value, 0, true),
            addsub_imm(31, 1, 0, false, true, true, true),
            b_cond(0, 12),
            movz(0, 7, 0, true),
            ret(30),
            movz(0, 9, 0, true),
            exit_branch(),
        ];
        let region = lift(&words);
        region.function.verify().unwrap();
        assert!(
            region
                .exits
                .iter()
                .any(|exit| exit.kind == ExitKind::Return)
        );
        if value == 1 {
            // The RET block is two instructions long; x30 is set to its fall-through so the
            // comparison has a reference PC for the return.
            let mut interp_mem = code_memory(&words);
            let mut ir_mem = interp_mem.clone();
            let mut interp_state = initial_state(0x700 + value as u64);
            let mut ir_state = interp_state;
            interp_state.x[30] = CODE + 20;
            ir_state.x[30] = CODE + 20;
            let ir_pc = run_ir(&region, &mut ir_state, &mut ir_mem).unwrap();
            assert_eq!(ir_pc, CODE + 20);
            let mut steps = 0;
            while interp_state.pc != ir_pc {
                rox_interp::step(&mut interp_state, &mut interp_mem).unwrap();
                steps += 1;
                assert!(steps < 64);
            }
            assert_same_state(&interp_state, &ir_state, ir_pc, ir_pc, "early return");
        } else {
            differential_region(&words, 0x701, 64).unwrap();
        }
    }
}

#[test]
fn all_condition_codes_match_interp() {
    let mut cases = 0usize;
    for cond in 0..16u32 {
        for (a, b) in [(1u32, 2u32), (2, 1), (1, 1), (0x8000_0000, 1)] {
            let words = if a == 0x8000_0000 {
                vec![
                    movz(1, 0x8000, 48, true),
                    movz(2, 1, 0, true),
                    addsub_reg(31, 1, 2, 0, 0, true, true, true),
                    b_cond(cond, 8),
                    movz(3, 1, 0, true),
                    addsub_imm(4, 3, 7, false, false, false, true),
                    exit_branch(),
                ]
            } else {
                cond_words(cond, a, b)
            };
            differential_region(&words, cond as u64 * 4 + a as u64, 64).unwrap();
            cases += 1;
        }
    }
    assert_eq!(cases, 64);
}

#[test]
fn region_state_and_recovery_maps_cover_control_flow() {
    let words = vec![
        movz(1, 0x11, 0, true),
        movz(2, 0x22, 0, true),
        addsub_reg(31, 1, 2, 0, 0, true, true, true),
        b_cond(0, 12),
        ldst_unsigned(1, 20, 8, 0, false, false, true),
        b(8),
        ldst_unsigned(2, 20, 8, 0, false, false, true),
        ldst_unsigned(3, 20, 8, 0, true, false, true),
        exit_branch(),
    ];
    let region = lift(&words);
    region.function.verify().unwrap();
    check_state_maps(&region);
    check_recovery_maps(&region, &[CODE + 16, CODE + 24, CODE + 28]);
    for seed in 0..4 {
        differential_region(&words, seed, 64).unwrap();
    }
}

#[test]
fn region_budget_stops_formation_and_keeps_a_verified_function() {
    let words = counted_loop_words(5);
    let region = lift_region(
        &code_memory(&words),
        CODE,
        Persona::BASELINE,
        RegionConfig {
            max_blocks: 1,
            max_insns: 64,
            max_block_insns: MAX_BLOCK_INSNS,
            sve_helpers: false,
            sve_native: false,
        },
    )
    .unwrap();
    region.function.verify().unwrap();
    assert_eq!(region.blocks.len(), 1);
    assert!(!region.exits.is_empty());
    check_state_maps(&region);

    let region = lift_region(
        &code_memory(&words),
        CODE,
        Persona::BASELINE,
        RegionConfig {
            max_blocks: 16,
            max_insns: 3,
            max_block_insns: MAX_BLOCK_INSNS,
            sve_helpers: false,
            sve_native: false,
        },
    )
    .unwrap();
    region.function.verify().unwrap();
    assert_eq!(region.blocks.len(), 1);
    assert!(region.exits.iter().any(|exit| exit.pc == Some(CODE + 12)));
}

#[test]
fn pass_manager_preserves_region_semantics() {
    let cases = vec![
        (if_else_words(1, 1), 0x900u64),
        (counted_loop_words(5), 0x901),
    ];
    for (words, seed) in cases {
        let mut region = lift(&words);
        let mut before_state = initial_state(seed);
        let mut before_mem = code_memory(&words);
        let pc_before = run_ir(&region, &mut before_state, &mut before_mem).unwrap();

        let mut manager = PassManager::new(2_000_000);
        let report = manager.run(&mut region.function).unwrap();
        region.function.verify().unwrap();
        assert!(report.run_count() > 0);

        let mut after_state = initial_state(seed);
        let mut after_mem = code_memory(&words);
        let pc_after = run_ir(&region, &mut after_state, &mut after_mem).unwrap();
        let context = format!("region pass report {report}");
        assert_same_state(&before_state, &after_state, pc_before, pc_after, &context);
        assert_same_memory(&before_mem, &after_mem, &context);
        check_state_maps(&region);
    }
}

#[test]
fn block_parameters_are_explicit_ssa_values() {
    let region = lift(&counted_loop_words(4));
    region.function.verify().unwrap();
    // The loop header only writes x1, so it needs no parameter; the body and the test read x1
    // before defining it and carry exactly one parameter.
    let header = region.region_block(CODE).expect("header");
    assert!(header.param_keys.is_empty(), "{header:?}");
    let body = region.region_block(CODE + 8).expect("loop body");
    assert_eq!(body.param_keys, vec![StateKey::Reg(1)]);
    let test = region.region_block(CODE + 12).expect("loop test");
    assert_eq!(test.param_keys, vec![StateKey::Reg(1)]);
    for block in &region.blocks {
        let params = region.function.block_params(block.block).unwrap();
        assert_eq!(params.len(), block.param_keys.len());
        for (param, key) in params.iter().zip(block.param_keys.iter()) {
            let ty = region.function.value_type(*param).unwrap();
            match key {
                StateKey::Reg(_) | StateKey::Sp => assert_eq!(ty, rox_ir::Type::I64),
                StateKey::Nzcv => assert_eq!(ty, rox_ir::Type::nzcv_unknown()),
                _ => unreachable!(),
            }
        }
    }
    // Nothing in this region re-reads architectural home state: every live read resolves through
    // a pruned parameter and every write is committed with SetState.
    for block in &region.blocks {
        for inst_id in region.function.insts(block.block).unwrap() {
            let inst = region.function.inst(*inst_id).unwrap();
            if let InstKind::GetState { key } = inst.kind() {
                panic!("guest code must read pruned parameters, not home state: {key:?}");
            }
        }
    }
    check_pruned_params(&region);
}

#[test]
fn conditional_branch_to_an_outside_target_uses_an_exit_pad() {
    for value in [0u32, 1] {
        let words = vec![
            movz(1, value, 0, true),
            addsub_imm(31, 1, 0, false, true, true, true),
            b_cond(0, 0x40),
            movz(2, 5, 0, true),
            exit_branch(),
        ];
        let region = lift(&words);
        region.function.verify().unwrap();
        check_state_maps(&region);
        assert!(
            region
                .exits
                .iter()
                .any(|exit| exit.kind == ExitKind::Branch && exit.block.is_some())
        );
        differential_region(&words, 0xa00 + value as u64, 64).unwrap();
    }
}

#[test]
fn back_edge_to_the_entry_pc_targets_the_header_not_the_preheader() {
    let words = vec![
        addsub_imm(1, 1, 1, false, false, false, true),
        addsub_imm(31, 1, 10, false, true, true, true),
        b_cond(11, -8),
        exit_branch(),
    ];
    let region = lift(&words);
    region.function.verify().unwrap();
    assert_eq!(region.header, region.block_for_pc(CODE).unwrap());
    assert_ne!(region.header, region.preheader);
    assert!(
        region
            .function
            .successors(region.header)
            .contains(&region.header)
    );
    for seed in 0..4 {
        let mut interp_mem = code_memory(&words);
        let mut ir_mem = interp_mem.clone();
        let mut interp_state = initial_state(seed);
        let mut ir_state = interp_state;
        interp_state.x[1] = 0;
        ir_state.x[1] = 0;
        let ir_pc = run_ir(&region, &mut ir_state, &mut ir_mem).unwrap();
        let mut steps = 0;
        while interp_state.pc != ir_pc {
            rox_interp::step(&mut interp_state, &mut interp_mem).unwrap();
            steps += 1;
            assert!(steps < 256);
        }
        assert_same_state(&interp_state, &ir_state, ir_pc, ir_pc, "entry back-edge");
    }
}
