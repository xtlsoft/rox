//! Control flow: calls, returns, indirect branches, SVC and block chaining through a
//! dispatcher, all compared against T0.

mod common;

use common::{CODE_OFF, DATA_OFF, check, check_unchained};
use rox_state::CpuState;
use rox_t1::BlockExit;

fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

fn state_with(base: u64, regs: &[(usize, u64)]) -> CpuState {
    let mut state = state(base);
    for &(reg, value) in regs {
        state.x[reg] = value;
    }
    state
}

#[test]
fn bl_writes_the_link_register_and_ret_returns() {
    // movz x0,#1 ; bl fn ; add x1,x0,#1 ; hlt ; nop ; fn: add x0,x0,#10 ; ret
    const WORDS: &[u32] = &[
        0xd2800020, 0x94000004, 0x91000401, 0xd4400000, 0xd503201f, 0x91002800, 0xd65f03c0,
    ];
    let outcome = check_unchained("bl_ret", WORDS, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], 11, "callee added ten");
    assert_eq!(outcome.t1.x[1], 12, "caller added one after the return");
    assert_eq!(
        outcome.t1.x[30], outcome.t0.x[30],
        "link register must match T0"
    );
    assert_eq!(outcome.blocks, 3, "body, callee, continuation");
}

#[test]
fn nested_calls() {
    // bl f1 ; add x0,x0,#1 ; hlt ; nop
    // f1: mov x9,x30 ; bl f2 ; add x0,x0,#2 ; ret x9
    // f2: add x0,x0,#4 ; ret
    const WORDS: &[u32] = &[
        0x94000004, 0x91000400, 0xd4400000, 0xd503201f, 0xaa1e03e9, 0x94000003, 0x91000800,
        0xd65f0120, 0x91001000, 0xd65f03c0,
    ];
    let outcome = check_unchained("nested_calls", WORDS, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], 7, "1 + 2 + 4");
    assert_eq!(
        outcome.blocks, 5,
        "call sites, callees and one continuation"
    );
}

#[test]
fn blr_calls_through_a_register() {
    // movz x0,#1 ; blr x1 ; hlt
    const WORDS: &[u32] = &[
        0xd2800020, 0xd63f0020, 0xd4400000, 0xd503201f, 0x91002800, 0xd65f03c0,
    ];
    let outcome = check("blr", WORDS, &[], &|base| {
        state_with(base, &[(1, base + (CODE_OFF + 16) as u64)])
    });
    assert_eq!(outcome.t1.x[0], 11);
}

#[test]
fn br_jumps_without_linking() {
    // add x0,x0,#1 ; br x1 ; hlt ; nop ; target: movz x2,#7 ; hlt
    const WORDS: &[u32] = &[
        0x91000400, 0xd61f0020, 0xd4400000, 0xd503201f, 0xd28000e2, 0xd4400000,
    ];
    let outcome = check("br", WORDS, &[], &|base| {
        state_with(base, &[(1, base + (CODE_OFF + 16) as u64)])
    });
    assert_eq!(outcome.t1.x[0], 1);
    assert_eq!(outcome.t1.x[2], 7);
    assert_eq!(outcome.t1.x[30], 0, "BR must not write the link register");
}

#[test]
fn ret_can_name_any_register() {
    // ret x6 ; movz x2,#9 ; hlt
    const WORDS: &[u32] = &[0xd65f00c0, 0xd2800122, 0xd4400000];
    let outcome = check("ret_x6", WORDS, &[], &|base| {
        state_with(base, &[(6, base + (CODE_OFF + 4) as u64)])
    });
    assert_eq!(outcome.t1.x[2], 9);
}

#[test]
fn svc_stops_with_pc_on_the_svc() {
    // nop ; nop ; svc #0
    const WORDS: &[u32] = &[0xd503201f, 0xd503201f, 0xd4000001];
    let outcome = check_unchained("svc", WORDS, &[], &|base| state(base));
    match outcome.t1_exit {
        BlockExit::Syscall { pc } => {
            assert_eq!(pc, outcome.t0.pc, "pc must name the SVC");
        }
        other => panic!("expected a syscall exit, got {other:?}"),
    }
    assert_eq!(outcome.blocks, 1);
}

#[test]
fn hint_nops_are_free() {
    // nop ; yield ; sev ; sevl ; hlt
    const WORDS: &[u32] = &[0xd503201f, 0xd503203f, 0xd503209f, 0xd50320bf, 0xd4400000];
    check("hints", WORDS, &[], &|base| state(base));
}

#[test]
fn fallthrough_block_limit() {
    // Two add instructions more than the default block limit, so the block has to fall
    // through and a second block finishes the program.
    let count = rox_t1::T1Config::default().max_insns + 2;
    let mut words = vec![0x91000400u32; count];
    words.push(0xd4400000);
    let outcome = check_unchained("fallthrough", &words, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], count as u64);
    assert_eq!(outcome.blocks, 2, "one full block plus the remainder");
}

#[test]
fn branch_into_the_middle_of_a_block() {
    // movz x0,#1 ; add x0,x0,#2 ; b target ; add x0,x0,#4 ; target: add x0,x0,#8 ; hlt
    // The second block starts in the middle of what the first block translated, which is legal
    // because blocks carry no state in host registers.
    const WORDS: &[u32] = &[
        0xd2800020, 0x91000800, 0x14000002, 0x91001000, 0x91002000, 0xd4400000,
    ];
    let outcome = check("mid_block", WORDS, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], 11, "1 + 2 + 8");
}

#[test]
fn backward_conditional_branch_loops() {
    // add x0,x0,#1 ; cmp x0,#3 ; b.ne loop ; hlt
    const WORDS: &[u32] = &[0x91000400, 0xf1000c1f, 0x54ffffc1, 0xd4400000];
    let outcome = check_unchained("backloop", WORDS, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], 3);
    assert_eq!(outcome.blocks, 4, "three iterations plus the exit block");
    assert_eq!(
        outcome.t1.nzcv & (1 << 30),
        1 << 30,
        "Z set by the last cmp"
    );
}
