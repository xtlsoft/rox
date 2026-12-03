//! Host-homed guest registers (RegisterMap::t1_default).
//!
//! Every test drives the same program through T0 and T1 and compares the complete architectural
//! state and memory. The last few tests cover what the ordinary differential harness cannot see:
//! a T0 fallback between two T1 blocks, the kill-switch memory-only map, and the host
//! callee-saved registers the root prologue and epilogue borrow.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, DATA_OFF, GuestMem, check_with_config, new_cache};
use rox_a64::Persona;
use rox_asm::Reg as HostReg;
use rox_interp::{Trap, step};
use rox_state::CpuState;
use rox_t1::{BlockExit, RegisterMap, T1, T1Config, TranslatedBlock};

/// Base state with a valid guest stack above the data area.
fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

fn with(base: u64, regs: &[(usize, u64)]) -> CpuState {
    let mut state = state(base);
    for &(reg, value) in regs {
        state.x[reg] = value;
    }
    state
}

fn homes() -> T1Config {
    T1Config {
        register_map: rox_t1::RegisterMap::t1_default(),
        ..T1Config::default()
    }
}

fn memory_only() -> T1Config {
    T1Config {
        register_map: rox_t1::RegisterMap::memory_only(),
        ..T1Config::default()
    }
}

// --------------------------------------------------------------------------- programs

/// x0..x4 arithmetic, stack pairs, and results through x8..x11 (unmapped memory registers).
/// Every mapped register is both a source and a destination.
const MAP_ALL: &[u32] = &[
    0x91000400, // add x0, x0, #1
    0x91000821, // add x1, x1, #2
    0x91000c42, // add x2, x2, #3
    0x91001063, // add x3, x3, #4
    0x91001484, // add x4, x4, #5
    0xa9bf07e0, // stp x0, x1, [sp, #-16]!
    0xa9bf0fe2, // stp x2, x3, [sp, #-16]!
    0xa8c117e4, // ldp x4, x5, [sp], #16
    0xa8c11fe6, // ldp x6, x7, [sp], #16
    0xca010008, // eor x8, x0, x1
    0x8b030049, // add x9, x2, x3
    0xa9bf27e8, // stp x8, x9, [sp, #-16]!
    0xa8c12fea, // ldp x10, x11, [sp], #16
    0xd4400000, // hlt
];

/// SP as an arithmetic operand, a base with a displacement, a pair base and a writeback.
const SP_ALL: &[u32] = &[
    0xd10103ff, // sub sp, sp, #64
    0xf90007e0, // str x0, [sp, #8]
    0xf94007e1, // ldr x1, [sp, #8]
    0x910043e2, // add x2, sp, #16
    0xa90007e0, // stp x0, x1, [sp]
    0xa94013e3, // ldp x3, x4, [sp]
    0x910103ff, // add sp, sp, #64
    0xd4400000, // hlt
];

/// XZR reads as zero and discards writes; SP contexts still address SP.
const XZR_ALL: &[u32] = &[
    0x8b1f0000, // add x0, x0, xzr
    0xaa1f03e1, // mov x1, xzr
    0xb100041f, // cmn x0, #1   (ADDS XZR, X0, #1)
    0xf100041f, // cmp x0, #1   (SUBS XZR, X0, #1)
    0xeb0103ff, // cmp xzr, x1
    0x9a9f17e2, // cset x2, eq
    0x8b3f63e3, // add x3, sp, xzr
    0x8b1f0004, // add x4, x0, xzr
    0x910043ff, // add sp, sp, #16
    0xd10043ff, // sub sp, sp, #16
    0xd4400000, // hlt
];

/// Five mapped results and a stack write, then SVC: the epilogue must spill them all.
const SYSCALL: &[u32] = &[
    0xd2800520, // mov x0, #41
    0x91000401, // add x1, x0, #1
    0x91000422, // add x2, x1, #1
    0x91000443, // add x3, x2, #1
    0x91000464, // add x4, x3, #1
    0xd10083ff, // sub sp, sp, #32
    0xf90003e4, // str x4, [sp]
    0xd4000001, // svc #0
];

/// A paired BL whose callee uses x0/x1 and SP, then returns to the caller.
const PAIRED_CALL: &[u32] = &[
    0xd28000a0, // mov x0, #5
    0x94000003, // bl func (at +0x10)
    0x91000402, // add x2, x0, #1
    0xd4400000, // hlt
    0xd503201f, // nop (padding so func starts at +0x10)
    0x91009400, // add x0, x0, #37
    0xd10043ff, // sub sp, sp, #16
    0xf90003e0, // str x0, [sp]
    0xf94003e1, // ldr x1, [sp]
    0x910043ff, // add sp, sp, #16
    0xd65f03c0, // ret
];

/// A chained loop that keeps three mapped registers live across the back edge.
const CHAIN_LOOP: &[u32] = &[
    0x91000400, // add x0, x0, #1
    0x91000821, // add x1, x1, #2
    0xd1000442, // sub x2, x2, #1
    0xb5ffffa2, // cbnz x2, -12 (back to the first add)
    0x8b010003, // add x3, x0, x1
    0xd4400000, // hlt
];

/// An MRS NZCV T1 refuses: the dispatcher must run one T0 step between T1 blocks.
const T0_FALLBACK: &[u32] = &[
    0xd2800c80, // mov x0, #100
    0xd28000e1, // mov x1, #7
    0xeb00003f, // cmp x1, x0 (7 - 100: N set)
    0xd53b4202, // mrs x2, nzcv
    0x8b000043, // add x3, x2, x0
    0x8b010064, // add x4, x3, x1
    0x910043ff, // add sp, sp, #16
    0xd10043ff, // sub sp, sp, #16
    0xd4400000, // hlt
];

// ------------------------------------------------------------------- differential tests

#[test]
fn every_mapped_register_matches_t0() {
    const VALUES: [u64; 6] = [
        0,
        1,
        0xffff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0x1234_5678_9abc_def0,
        0x0000_0000_ffff_ffff,
    ];
    for &a in &VALUES {
        let outcome = check_with_config(
            "mapped",
            MAP_ALL,
            &[],
            &|base| {
                with(
                    base,
                    &[
                        (0, a),
                        (1, a.rotate_left(7)),
                        (2, a ^ 0xa5),
                        (3, !a),
                        (4, a >> 1),
                    ],
                )
            },
            homes(),
        );
        // check_with_config already compared every register and the whole memory image.
        assert_eq!(outcome.t1.x[0], a.wrapping_add(1));
        // x4 is reloaded from the pair store of x2, then incremented by five.
        assert_eq!(outcome.t1.x[4], (a ^ 0xa5).wrapping_add(3));
    }
}

#[test]
fn sp_home_matches_t0() {
    let outcome = check_with_config(
        "sp",
        SP_ALL,
        &[],
        &|base| with(base, &[(0, 0x1122_3344_5566_7788)]),
        homes(),
    );
    assert_eq!(outcome.t1.x[1], 0x1122_3344_5566_7788);
    // The add x2, sp, #16 ran after sub sp, sp, #64; the final add restores SP, so the
    // captured value is 48 bytes below the final SP.
    assert_eq!(outcome.t1.x[2], outcome.t1.sp - 48);
}

#[test]
fn xzr_semantics_match_t0() {
    let outcome = check_with_config("xzr", XZR_ALL, &[], &|base| with(base, &[(0, 9)]), homes());
    assert_eq!(outcome.t1.x[0], 9);
    assert_eq!(outcome.t1.x[1], 0);
    assert_eq!(outcome.t1.x[2], 1, "cmp xzr, x1 is equal");
    assert_eq!(outcome.t1.x[4], 9);
}

#[test]
fn syscall_spills_every_home() {
    let outcome = check_with_config("svc", SYSCALL, &[], &|base| state(base), homes());
    assert!(matches!(outcome.t1_exit, BlockExit::Syscall { .. }));
    // The dispatcher/syscall layer only sees CpuState, so every home must already be there.
    assert_eq!(outcome.t1.x[0], 41);
    assert_eq!(outcome.t1.x[1], 42);
    assert_eq!(outcome.t1.x[2], 43);
    assert_eq!(outcome.t1.x[3], 44);
    assert_eq!(outcome.t1.x[4], 45);
    assert_eq!(outcome.t1.x[5], 0, "x5 must not have been clobbered");
    assert_eq!(outcome.t1.sp, outcome.t0.sp);
}

#[test]
fn chained_loop_matches_t0() {
    let run = |chain: bool| {
        check_with_config(
            "chain",
            CHAIN_LOOP,
            &[],
            &|base| with(base, &[(2, 8)]),
            T1Config { chain, ..homes() },
        )
    };
    let chained = run(true);
    let unchained = run(false);
    assert_eq!(chained.t1.x[0], 8);
    assert_eq!(chained.t1.x[1], 16);
    assert_eq!(chained.t1.x[3], 24);
    assert!(
        chained.blocks <= 2,
        "the loop and its exit block should be at most two returns, got {}",
        chained.blocks
    );
    assert!(chained.blocks < unchained.blocks);
}

#[test]
fn paired_call_matches_t0() {
    let outcome = check_with_config(
        "paired_call",
        PAIRED_CALL,
        &[],
        &|base| state(base),
        homes(),
    );
    // The callee returns 5 + 37 in x0, then the caller adds one.
    assert_eq!(outcome.t1.x[0], 42);
    assert_eq!(outcome.t1.x[1], 42);
    assert_eq!(outcome.t1.x[2], 43);
}

/// A paired call and a return around x19/x20, the two caller-saved homes.
///
/// The callee is entered at its body entry, so the homes are already live; the return uses the
/// host stack and the caller continues with the callee's x19/x20. A map that forgot to spill a
/// caller-saved home at an exit, or that shuffled the homes at a call, would disagree with T0.
const X19_X20_CALL: &[u32] = &[
    0xd28000b3, // mov x19, #5
    0xd28000f4, // mov x20, #7
    0x94000004, // bl func (at +0x18)
    0x8b140273, // add x19, x19, x20
    0xd4400000, // hlt
    0xd503201f, // nop (padding so func starts at +0x18)
    0x91000673, // func: add x19, x19, #1
    0x91000a94, // add x20, x20, #2
    0xd65f03c0, // ret
];

#[test]
fn caller_saved_homes_match_t0_across_a_paired_call() {
    let outcome = check_with_config(
        "caller_saved_homes",
        X19_X20_CALL,
        &[],
        &|base| state(base),
        homes(),
    );
    // The callee bumped x19 to 6 and x20 to 9, so the caller's add leaves 15 in x19.
    assert_eq!(outcome.t1.x[19], 15);
    assert_eq!(outcome.t1.x[20], 9);
}

#[test]
fn caller_saved_homes_spill_before_a_syscall() {
    // mov x19, #41 ; mov x20, #42 ; svc #0: the syscall layer reads CpuState, so both homes
    // must already be spilled when the block returns the Syscall exit.
    const WORDS: &[u32] = &[0xd2800533, 0xd2800554, 0xd4000001];
    let outcome = check_with_config("caller_saved_svc", WORDS, &[], &|base| state(base), homes());
    assert!(matches!(outcome.t1_exit, BlockExit::Syscall { .. }));
    assert_eq!(outcome.t1.x[19], 41);
    assert_eq!(outcome.t1.x[20], 42);
}

#[test]
fn an_explicit_extended_map_matches_t0() {
    // x0..x7 in every free home, including r10 (which also disables the lahf flag save). This
    // is the deregulated form of the measured map: correctness must not depend on which guest
    // registers the default happens to choose.
    let map = RegisterMap::from_homes(
        &[
            (0, HostReg::RBX),
            (1, HostReg::R12),
            (2, HostReg::R13),
            (3, HostReg::R14),
            (4, HostReg::R15),
            (5, HostReg::R8),
            (6, HostReg::R9),
            (7, HostReg::R10),
        ],
        Some(HostReg::RBP),
    )
    .expect("the extended map is supported");
    // add x5, x0, #1 ; add x6, x5, #2 ; add x7, x6, #3 ; and x5, x5, x7 ; cmp x5, #0 ; b.ne tgt
    // ; mov x8, #1 ; hlt ; tgt: mov x8, #2 ; hlt
    const WORDS: &[u32] = &[
        0x91000405, 0x910008a6, 0x91000cc7, 0x8a0700a5, 0xf10000bf, 0x54000061, 0xd2800028,
        0xd4400000, 0xd2800048, 0xd4400000,
    ];
    let config = T1Config {
        register_map: map,
        ..T1Config::default()
    };
    let outcome = check_with_config(
        "extended_map",
        WORDS,
        &[],
        &|base| with(base, &[(0, 5), (1, 4), (2, 5), (3, 6)]),
        config,
    );
    assert_eq!(outcome.t1.x[5], 2, "x5 is the in-place AND destination");
    assert_eq!(outcome.t1.x[6], 8);
    assert_eq!(outcome.t1.x[7], 11);
    assert_eq!(outcome.t1.x[8], 2, "the branch must be taken");
}

#[test]
fn from_homes_rejects_collisions_and_unavailable_hosts() {
    assert!(RegisterMap::from_homes(&[], Some(HostReg::RBP)).is_some());
    // Two guests on one host.
    assert!(RegisterMap::from_homes(&[(0, HostReg::R8), (1, HostReg::R8)], None).is_none());
    // The same guest twice.
    assert!(RegisterMap::from_homes(&[(0, HostReg::R8), (0, HostReg::R9)], None).is_none());
    // A host the templates reserve.
    assert!(RegisterMap::from_homes(&[(0, HostReg::RAX)], None).is_none());
    assert!(RegisterMap::from_homes(&[], Some(HostReg::RSP)).is_none());
    // A guest number that is not a GPR.
    assert!(RegisterMap::from_homes(&[(31, HostReg::R8)], None).is_none());
}

#[test]
fn indirect_branch_matches_t0() {
    // adr x0, target ; br x0 ; mov x1,#1 ; hlt ; target: add x1,x1,#2 ; hlt
    const WORDS: &[u32] = &[
        0x10000080, // adr x0, +0x10
        0xd61f0000, // br x0
        0xd2800021, // mov x1, #1
        0xd4400000, // hlt
        0x91000821, // add x1, x1, #2
        0xd4400000, // hlt
    ];
    let outcome = check_with_config("indirect", WORDS, &[], &|base| state(base), homes());
    assert_eq!(outcome.t1.x[1], 2);
}

// ---------------------------------------------------------- kill-switch equivalence

// Run one T1 invocation in the buffer, then restore the memory image. Running both register maps
// in the same buffer keeps address-valued registers (SP, pointers) comparable.
fn run_map(
    mem: &mut GuestMem,
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> (CpuState, Vec<u8>, usize) {
    let initial = mem.snapshot();
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut executed = 0usize;
    for _ in 0..20_000 {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, mem, pc, Persona::baseline())
                    .expect("block compiles");
                blocks.insert(pc, block);
                block
            }
        };
        executed += 1;
        match jit.run_block(&block, &mut state).expect("block runs") {
            BlockExit::NextPc(_) => {}
            BlockExit::Stop { .. } => break,
            BlockExit::Syscall { .. } => panic!("program should not syscall"),
        }
    }
    let result = (state, mem.snapshot(), executed);
    mem.restore(&initial);
    result
}

#[test]
#[allow(clippy::type_complexity)]
fn memory_only_map_is_kill_switch_equivalent() {
    let programs: &[(&str, &[u32], &[(usize, u64)])] = &[
        (
            "map_all",
            MAP_ALL,
            &[(0, 0xdead_beef), (1, 7), (2, 9), (3, 11), (4, 13)],
        ),
        ("sp", SP_ALL, &[(0, 0x1122_3344_5566_7788)]),
        ("xzr", XZR_ALL, &[(0, 9)]),
        ("loop", CHAIN_LOOP, &[(2, 5)]),
        ("call", PAIRED_CALL, &[]),
    ];
    for (name, words, regs) in programs {
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, words);
        let setup = |base| with(base, regs);
        let with_homes = run_map(&mut mem, &setup, homes());
        let without = run_map(&mut mem, &setup, memory_only());
        assert_eq!(with_homes.0.x, without.0.x, "{name}: x differs");
        assert_eq!(with_homes.0.sp, without.0.sp, "{name}: sp differs");
        assert_eq!(with_homes.0.pc, without.0.pc, "{name}: pc differs");
        assert_eq!(with_homes.0.nzcv, without.0.nzcv, "{name}: nzcv differs");
        assert_eq!(with_homes.1, without.1, "{name}: memory differs");
        assert_eq!(with_homes.2, without.2, "{name}: block count differs");
    }
}

// ------------------------------------------------------- T0 fallback interleaving

/// Run one T0 step, mirroring the dispatcher's fallback for an unsupported block.
fn run_t0_step(mem: &mut GuestMem, state: &mut CpuState) -> bool {
    match step(state, mem) {
        Ok(()) => true,
        Err(Trap::Halt) => false,
        Err(other) => panic!("T0 trapped: {other:?}"),
    }
}

/// The T1 dispatcher with a one-instruction T0 fallback for refused blocks.
fn run_dispatcher(
    mem: &mut GuestMem,
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> (CpuState, Vec<u8>, usize, u64) {
    let initial = mem.snapshot();
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut executed = 0usize;
    let mut fallbacks = 0u64;
    for _ in 0..20_000 {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => match jit.compile(&mut cache, &state, mem, pc, Persona::baseline()) {
                Ok(block) => {
                    blocks.insert(pc, block);
                    block
                }
                Err(rox_t1::T1Error::Unsupported { .. }) => {
                    fallbacks += 1;
                    if run_t0_step(mem, &mut state) {
                        continue;
                    }
                    break;
                }
                Err(error) => panic!("T1 refused a block at {pc:#x}: {error}"),
            },
        };
        executed += 1;
        match jit.run_block(&block, &mut state).expect("block runs") {
            BlockExit::NextPc(_) => {}
            BlockExit::Stop { .. } => break,
            BlockExit::Syscall { .. } => panic!("program should not syscall"),
        }
    }
    let result = (state, mem.snapshot(), executed, fallbacks);
    mem.restore(&initial);
    result
}

#[test]
fn t0_fallback_between_blocks_spills_and_reloads() {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, T0_FALLBACK);
    let initial = mem.snapshot();

    // Reference: run the whole program on T0 in this exact buffer.
    let mut t0 = state(mem.base());
    t0.pc = mem.addr(CODE_OFF);
    while run_t0_step(&mut mem, &mut t0) {}
    let t0_mem = mem.snapshot();
    mem.restore(&initial);

    let (t1, t1_mem, _blocks, fallbacks) = run_dispatcher(&mut mem, &|base| state(base), homes());
    assert!(fallbacks >= 1, "the MRS must take the T0 path");
    assert_eq!(t0.x, t1.x);
    assert_eq!(t0.sp, t1.sp);
    assert_eq!(t0.pc, t1.pc);
    assert_eq!(t0.nzcv, t1.nzcv);
    assert_eq!(t0_mem, t1_mem);
    assert_eq!(
        t1.x[2], 0x8000_0000,
        "MRS result must survive the T0 fallback"
    );
}

// -------------------------------------------------- host callee-saved preservation

// The wrapper borrows the six host callee-saved registers the root prologue saves, calls the
// generated entry directly, and checks that every one came back unchanged. Calling the raw entry
// (instead of going through a Rust callback) is essential: a Rust frame would restore its own
// saved copy and hide a missing pop in generated code.
core::arch::global_asm!(
    r#"
    .text
    .globl rox_home_probe
    .type rox_home_probe,@function
rox_home_probe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov r10, rsi
    mov r11, rdx
    movabs rbx, 0x1111111111111111
    movabs rbp, 0x2222222222222222
    movabs r12, 0x3333333333333333
    movabs r13, 0x4444444444444444
    movabs r14, 0x5555555555555555
    movabs r15, 0x6666666666666666
    mov rsi, r10
    call r11
    movabs rax, 0x1111111111111111
    cmp rbx, rax
    jne .Lrox_fail
    movabs rax, 0x2222222222222222
    cmp rbp, rax
    jne .Lrox_fail
    movabs rax, 0x3333333333333333
    cmp r12, rax
    jne .Lrox_fail
    movabs rax, 0x4444444444444444
    cmp r13, rax
    jne .Lrox_fail
    movabs rax, 0x5555555555555555
    cmp r14, rax
    jne .Lrox_fail
    movabs rax, 0x6666666666666666
    cmp r15, rax
    jne .Lrox_fail
    xor eax, eax
    jmp .Lrox_done
.Lrox_fail:
    mov eax, 1
.Lrox_done:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
    "#
);

unsafe extern "C" {
    fn rox_home_probe(state: *mut CpuState, frame: *mut u64, entry: *const u8) -> u64;
}

#[test]
fn root_prologue_restores_host_callee_saved_registers() {
    // add x0,x0,#1 ; hlt
    const WORDS: &[u32] = &[0x91000400, 0xd4400000];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, WORDS);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    state.x[0] = 5;
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        register_map: rox_t1::RegisterMap::t1_default(),
        chain: false,
        call_pairing: false,
        indirect_dispatch: false,
        ..T1Config::default()
    });
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("block compiles");
    let mut frame = [0u64; 128];
    // SAFETY: the entry is a complete block from T1's cache, and the frame is a zeroed buffer
    // large enough for the call-pairing fields the block does not touch with pairing disabled.
    let result =
        unsafe { rox_home_probe(&mut state as *mut CpuState, frame.as_mut_ptr(), block.entry) };
    assert_eq!(result, 0, "a host callee-saved register was not restored");
    assert_eq!(state.x[0], 6, "the block did not execute");
    assert_eq!(state.pc, mem.addr(CODE_OFF + 4));
}
