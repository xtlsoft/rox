//! The single-instruction helper template: blocks that contain SVE stay in the JIT.
//!
//! Every test compares the complete architectural state (including `z`, `p` and `ffr`) and
//! the guest memory image against T0, and asserts that the block was *translated* rather than
//! refused: the whole-block T0 fallback is what the template exists to remove.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, DATA_OFF, GuestMem, new_cache};
use rox_a64::{Persona, SveSize};
use rox_cache::Cache;
use rox_interp::{Trap, step_with};
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, TranslatedBlock};

/// The persona these tests decode and translate with: the SVE space must be enabled.
const PERSONA: Persona = Persona::MAX;

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn dup_word(size: SveSize, zdn: u32, rn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

fn add_imm_word(size: SveSize, zdn: u32, imm: u32) -> u32 {
    0x2520_C000 | (size.log2_bytes() << 22) | (imm << 5) | zdn
}

fn ldst_top(msize: SveSize, esize: SveSize) -> u32 {
    match (msize, esize) {
        (SveSize::S, SveSize::S) => 0xA540,
        (SveSize::D, SveSize::D) => 0xA5E0,
        _ => panic!("only the 32/64-bit SVE forms are used here"),
    }
}

fn ldst_imm_word(msize: SveSize, esize: SveSize, store: bool, pg: u32, rn: u32, zt: u32) -> u32 {
    (ldst_top(msize, esize) << 16)
        | if store { 0x4000_0000 } else { 0 }
        | if store { 0xE000 } else { 0xA000 }
        | (pg << 10)
        | (rn << 5)
        | zt
}

/// One run of the guest program on one tier.
struct Outcome {
    state: CpuState,
    mem: Vec<u8>,
    exit: BlockExit,
    /// Blocks T1 translated (a refusal panics, so this is also the "no fallback" witness).
    blocks: usize,
    stats: rox_t1::T1Stats,
    refused: usize,
}

/// Run the program on T0, from `setup`.
fn run_t0(words: &[u32], data: &[u8], setup: &dyn Fn(u64) -> CpuState) -> (CpuState, Vec<u8>) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut steps = 0;
    loop {
        match step_with(&mut state, &mut mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 100_000, "T0 did not stop");
    }
    let image = mem.snapshot();
    (state, image)
}

/// Run the program on T1 through `run_block_with_mem`, compiling on demand like the dispatcher.
fn run_t1(
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> Outcome {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut compiled = 0usize;
    let exit = loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .unwrap_or_else(|error| panic!("T1 refused a block at {pc:#x}: {error}"));
                compiled += 1;
                assert!(compiled < 10_000, "T1 did not stop");
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .unwrap_or_else(|error| panic!("block at {pc:#x} failed: {error}"));
        if !exit.is_continue() {
            break exit;
        }
    };
    Outcome {
        state,
        mem: mem.snapshot(),
        exit,
        blocks: compiled,
        stats: jit.stats(),
        refused: jit.refused_pcs(),
    }
}

/// Compare every architecturally visible field, including the SVE register file.
fn assert_same(label: &str, t0: &CpuState, t1: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t1.x[reg], "{label}: x{reg} differs");
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp differs");
    assert_eq!(t0.pc, t1.pc, "{label}: pc differs");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv differs");
    assert_eq!(t0.fpcr, t1.fpcr, "{label}: fpcr differs");
    assert_eq!(t0.fpsr, t1.fpsr, "{label}: fpsr differs");
    assert_eq!(t0.z, t1.z, "{label}: z registers differ");
    assert_eq!(t0.p, t1.p, "{label}: p registers differ");
    assert_eq!(t0.ffr, t1.ffr, "{label}: ffr differs");
    assert_eq!(t0.zcr_el1, t1.zcr_el1, "{label}: zcr_el1 differs");
    assert_eq!(t0.svcr, t1.svcr, "{label}: svcr differs");
    assert_eq!(mem0, mem1, "{label}: guest memory differs");
}

fn seed_state(x1: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = x1;
    // A known scalar register so the mixed block has something to compute with.
    state.x[2] = 0x1234;
    state
}

/// `ptrue p0.s, all` / `dup z0.s, w1` / scalar `add` / `add z0.s, z0.s, #1` /
/// `cmp` / `b.ne` / `svc`: a block that mixes three SVE instructions with scalar ones.
fn mixed_loop_words() -> Vec<u32> {
    vec![
        ptrue_word(SveSize::S, 0, 0b11111), // 0:  ptrue p0.s, all
        dup_word(SveSize::S, 0, 1),         // 4:  dup z0.s, w1
        0x9100_0400,                        // 8:  add x0, x0, #1
        add_imm_word(SveSize::S, 0, 1),     // 12: add z0.s, z0.s, #1
        0xF100_201F,                        // 16: cmp x0, #8
        0x54FF_FF61,                        // 20: b.ne 0
        0xD400_0001,                        // 24: svc #0
    ]
}

/// `add x30, x1, #9` / `ptrue p0.d` / `mov z1.d, x30` / `add x30, x30, #1` / `mov z2.d, x30` /
/// `add x0, x30, x2` / `svc`: the link register lives in `rsi`, which the helper call uses for
/// the trampoline's frame argument. The helpers must read the value the block computed and the
/// block must still have it afterwards.
#[test]
fn the_link_register_home_survives_a_helper_call() {
    let words = [
        0x9100_243e, // add x30, x1, #9
        0x25d8_e3e0, // ptrue p0.d
        0x05e0_3bc1, // mov z1.d, x30
        0x9100_07de, // add x30, x30, #1
        0x05e0_3bc2, // mov z2.d, x30
        0x8b02_03c0, // add x0, x30, x2
        0xd400_0001, // svc #0
    ];
    let (t0, mem0) = run_t0(&words, &[], &|_base| seed_state(0x1000));
    let outcome = run_t1(
        &words,
        &[],
        &|_base| seed_state(0x1000),
        T1Config {
            native_sve: false,
            ..T1Config::default()
        },
    );
    assert_same("link home", &t0, &outcome.state, &mem0, &outcome.mem);
    assert_eq!(outcome.state.x[30], 0x100a);
    assert_eq!(outcome.state.x[0], 0x100a + 0x1234);
    assert!(
        outcome.stats.helper_sites >= 3,
        "the SVE instructions were helper sites, got {}",
        outcome.stats.helper_sites
    );
}

#[test]
fn mixed_sve_block_stays_in_the_jit_and_matches_t0() {
    let words = mixed_loop_words();
    let (t0, mem0) = run_t0(&words, &[], &|_base| seed_state(7));
    let outcome = run_t1(
        &words,
        &[],
        &|_base| seed_state(7),
        T1Config {
            native_sve: false,
            ..T1Config::default()
        },
    );
    assert_same("mixed loop", &t0, &outcome.state, &mem0, &outcome.mem);
    assert_eq!(outcome.state.x[0], 8, "the loop ran eight times");
    assert!(
        outcome.stats.helper_sites >= 3,
        "the three SVE instructions were helper sites, got {}",
        outcome.stats.helper_sites
    );
    assert_eq!(outcome.refused, 0, "no block was refused");
    assert!(
        outcome.blocks <= 2,
        "one body block plus the exit block, got {}",
        outcome.blocks
    );
    assert!(
        matches!(outcome.exit, BlockExit::Syscall { .. }),
        "the program stops on its SVC"
    );
}

/// `ld1w` / `st1w` around the loop body: the memory half of the template.
fn memory_loop_words() -> Vec<u32> {
    vec![
        ptrue_word(SveSize::S, 0, 0b11111), // 0:  ptrue p0.s, all
        ldst_imm_word(SveSize::S, SveSize::S, false, 0, 1, 0), // 4: ld1w z0.s, p0/z, [x1]
        add_imm_word(SveSize::S, 0, 1),     // 8:  add z0.s, z0.s, #1
        ldst_imm_word(SveSize::S, SveSize::S, true, 0, 1, 0), // 12: st1w z0.s, p0, [x1]
        0x9100_4021,                        // 16: add x1, x1, #16
        0x9100_0400,                        // 20: add x0, x0, #1
        0xF100_101F,                        // 24: cmp x0, #4
        0x54FF_FF21,                        // 28: b.ne 0
        0xD400_0001,                        // 32: svc #0
    ]
}

fn memory_loop_data() -> Vec<u8> {
    let mut data = Vec::new();
    for i in 0..32u32 {
        data.extend_from_slice(&(i * 3 + 1).to_le_bytes());
    }
    data
}

#[test]
fn sve_memory_loop_matches_t0() {
    let words = memory_loop_words();
    let data = memory_loop_data();
    let setup = |base: u64| seed_state(base + DATA_OFF as u64);
    let (t0, mem0) = run_t0(&words, &data, &setup);
    let outcome = run_t1(
        &words,
        &data,
        &setup,
        T1Config {
            helper_memory: true,
            native_sve: false,
            ..T1Config::default()
        },
    );
    assert_same("memory loop", &t0, &outcome.state, &mem0, &outcome.mem);
    assert_eq!(outcome.state.x[0], 4, "the loop ran four times");
    assert!(
        outcome.stats.helper_memory_sites >= 2,
        "ld1w and st1w were memory helper sites, got {}",
        outcome.stats.helper_memory_sites
    );
    assert_eq!(outcome.refused, 0, "no block was refused");
}

#[test]
fn sve_memory_instructions_keep_the_refusal_without_helper_memory() {
    // The default configuration does not enable the memory half, so the block still fails to
    // translate whole: that is the documented, safe fallback for dispatchers that have no
    // memory object to hand the helper.
    let words = memory_loop_words();
    let data = memory_loop_data();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    mem.install_bytes(DATA_OFF, &data);
    let mut state = seed_state(mem.base() + DATA_OFF as u64);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        native_sve: false,
        ..T1Config::default()
    });
    // The decode split ends the block before the ld1w, so the prefix still translates; the
    // block that *starts* at the load is the one that keeps the whole-block refusal.
    let prefix = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the register-only prefix translates");
    assert_eq!(prefix.guest_insns(), 1, "the block stops before the ld1w");
    let error = jit
        .compile(&mut cache, &state, &mem, mem.addr(CODE_OFF + 4), PERSONA)
        .expect_err("a memory helper block is refused without helper_memory");
    assert!(
        matches!(error, rox_t1::T1Error::Unsupported { .. }),
        "expected Unsupported, got {error}"
    );
    assert_eq!(jit.refused_pcs(), 1, "the refusal is remembered");
}

#[test]
fn helper_calls_off_keeps_the_whole_block_refusal() {
    let words = mixed_loop_words();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = seed_state(7);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        helper_calls: false,
        native_sve: false,
        ..T1Config::default()
    });
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect_err("the kill switch restores the refusal");
    assert!(matches!(error, rox_t1::T1Error::Unsupported { .. }));
}

#[test]
fn a_helper_that_traps_reports_a_helper_fault() {
    // ld1w from an address the test memory does not cover: the interpreter reports a memory
    // fault, and the block exits with HelperFault instead of letting the dispatcher spin.
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        ldst_imm_word(SveSize::S, SveSize::S, false, 0, 1, 0),
        0xD400_0001,
    ];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = CpuState::new();
    state.x[1] = u64::MAX - 8;
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        helper_memory: true,
        native_sve: false,
        ..T1Config::default()
    });
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the block translates");
    let error = jit
        .run_block_with_mem(&block, &mut state, &mut mem)
        .expect_err("the load faults");
    match error {
        rox_t1::T1Error::HelperFault { pc, trap } => {
            assert_eq!(pc, mem.addr(CODE_OFF + 4), "the fault names the ld1w");
            assert!(
                matches!(trap, Some(Trap::MemoryFault { .. })),
                "the trap is the interpreter's memory fault"
            );
        }
        other => panic!("expected HelperFault, got {other}"),
    }
}

#[test]
fn a_memory_helper_without_a_memory_object_faults_instead_of_dereferencing_null() {
    // The same block through `run_block` (no memory object): the helper runs with a
    // no-memory context, so every access is an unmapped memory fault, reported as
    // `HelperFault` instead of a null dereference.
    let words = vec![
        ptrue_word(SveSize::S, 0, 0b11111),
        ldst_imm_word(SveSize::S, SveSize::S, false, 0, 1, 0),
        0xD400_0001,
    ];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = seed_state(mem.base() + DATA_OFF as u64);
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(T1Config {
        helper_memory: true,
        native_sve: false,
        ..T1Config::default()
    });
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the block translates");
    match jit.run_block(&block, &mut state) {
        Err(rox_t1::T1Error::HelperFault { pc, trap }) => {
            assert_eq!(pc, mem.addr(CODE_OFF + 4), "the fault names the ld1w");
            assert!(
                matches!(trap, Some(Trap::MemoryFault { .. })),
                "the no-memory context faults instead of dereferencing"
            );
        }
        other => panic!("expected a helper fault, got {other:?}"),
    }
}

/// A persistent image of a helper-containing block replays into a fresh cache and still runs.
///
/// The template names no absolute host address: the trampoline comes from the call frame, so
/// the image is portable and the replayed block calls the *new* invocation's helper context.
#[test]
fn a_helper_block_replays_from_a_cache_image() {
    let words = mixed_loop_words();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let config = T1Config {
        native_sve: false,
        ..T1Config::default()
    };
    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let mut jit = T1::new(config);
    let mut state = seed_state(7);
    state.pc = mem.addr(CODE_OFF);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    loop {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .expect("the block translates");
                blocks.insert(pc, block);
                block
            }
        };
        let exit = jit.run_block(&block, &mut state).expect("block runs");
        if !exit.is_continue() {
            break;
        }
    }
    let first = state;
    let image = jit.cache_image(&cache).expect("the cache exports");
    assert!(jit.stats().helper_sites >= 3);
    drop(cache);
    drop(jit);

    let mut cache = Cache::new_at(base - capacity, capacity as usize).expect("reopen the cache");
    let mut jit = T1::new(config);
    let loaded = jit
        .import_cache(&mut cache, &image)
        .expect("the image imports");
    let mut replayed: HashMap<u64, TranslatedBlock> = HashMap::new();
    for block in &loaded {
        replayed.insert(block.guest_pc, *block);
    }
    let mut state = seed_state(7);
    state.pc = mem.addr(CODE_OFF);
    let mut compiles = 0;
    loop {
        let pc = state.pc;
        let block = match replayed.get(&pc) {
            Some(block) => *block,
            None => {
                compiles += 1;
                let block = jit
                    .compile(&mut cache, &state, &mem, pc, PERSONA)
                    .expect("no new translation is needed");
                replayed.insert(pc, block);
                block
            }
        };
        let exit = jit
            .run_block(&block, &mut state)
            .expect("replayed block runs");
        if !exit.is_continue() {
            break;
        }
    }
    assert_eq!(compiles, 0, "every executed PC came from the image");
    assert_eq!(state.x[0], first.x[0]);
    assert_eq!(state.pc, first.pc);
    assert_eq!(state.nzcv, first.nzcv);
    assert_eq!(
        state.z, first.z,
        "the SVE register file survived the replay"
    );
    assert_eq!(state.p, first.p);
    for reg in 0..31 {
        assert_eq!(state.x[reg], first.x[reg], "x{reg} differs after import");
    }
}
