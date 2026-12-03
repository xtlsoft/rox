mod common;

use common::*;
use rox_a64::Persona;
use rox_t2::PassManager;
use rox_t2::lifter::lift_block;

fn cases() -> Vec<Vec<u32>> {
    vec![
        vec![
            movz(0, 0x1234, 0, true),
            addsub_imm(0, 0, 1, false, false, false, true),
            logical_imm(0, 0, 0xff, 0, true),
            exit_branch(),
        ],
        vec![
            addsub_reg(0, 1, 2, 0, 3, true, true, true),
            cond_select(3, 1, 2, 10, 0, true),
            exit_branch(),
        ],
        vec![
            movz(0, 0x55, 0, true),
            ldst_indexed(0, 20, 8, 8, false, false, true, true),
            ldst_indexed(1, 20, 8, -8, true, false, true, false),
            exit_branch(),
        ],
        vec![addsub_reg(31, 1, 2, 0, 0, true, true, true), b_cond(0, 8)],
        vec![cbz(1, 8, false, true)],
        vec![bl(8)],
    ]
}

#[test]
fn pass_pipeline_preserves_lifted_semantics() {
    for (index, words) in cases().iter().enumerate() {
        let seed = index as u64 + 0x500;
        let block = lift_block(&code_memory(words), CODE, Persona::BASELINE).unwrap();

        let mut before_state = initial_state(seed);
        let mut before_mem = code_memory(words);
        let pc_before = run_ir(&block, &mut before_state, &mut before_mem).unwrap();

        let mut block = block;
        let mut manager = PassManager::new(1_000_000);
        let report = manager.run(&mut block.function).unwrap();
        block.function.verify().unwrap();

        let mut after_state = initial_state(seed);
        let mut after_mem = code_memory(words);
        let pc_after = run_ir(&block, &mut after_state, &mut after_mem).unwrap();
        let context = format!("case {index} report {report}");
        assert_same_state(&before_state, &after_state, pc_before, pc_after, &context);
        assert_same_memory(&before_mem, &after_mem, &context);
    }
}
