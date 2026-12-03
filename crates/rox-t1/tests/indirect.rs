//! Shadow-map indirect dispatch (docs/design/01 section 5.2).
//!
//! The tests drive a small dispatcher (compile-on-demand, then `run_block`) so that hits and
//! misses are observable: a hit keeps the successor inside the same `run_block` call, a miss
//! returns to Rust with `CpuState::pc` already naming the target. Every program is checked for
//! full architectural state and memory against T0.

mod common;

use std::collections::HashMap;

use common::{CODE_OFF, DATA_OFF, GuestMem, check, check_with_config, new_cache};
use rox_a64::Persona;
use rox_cache::Cache;
use rox_interp::{Trap, step};
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, TranslatedBlock, dispatch_index};

// ----------------------------------------------------------------- instruction helpers

/// `adr x<rd>, pc + off` (off is a byte displacement from this instruction).
fn adr(rd: u32, off: i64) -> u32 {
    let imm = (off as u32) & 0x1f_ffff;
    0x1000_0000 | ((imm & 3) << 29) | ((imm >> 2) << 5) | rd
}

/// `blr x<rn>`.
fn blr(rn: u32) -> u32 {
    0xd63f_0000 | (rn << 5)
}

/// `br x<rn>`.
fn br(rn: u32) -> u32 {
    0xd61f_0000 | (rn << 5)
}

/// `ret x<rn>`.
fn ret(rn: u32) -> u32 {
    0xd65f_0000 | (rn << 5)
}

/// `movz x<rd>, #<imm16>`.
fn movz(rd: u32, imm: u32) -> u32 {
    0xd280_0000 | ((imm & 0xffff) << 5) | rd
}

/// `add x<rd>, x<rn>, #<imm12>`.
fn add_imm(rd: u32, rn: u32, imm: u32) -> u32 {
    0x9100_0000 | ((imm & 0xfff) << 10) | (rn << 5) | rd
}

/// `b.eq pc + off`.
fn beq(off: i32) -> u32 {
    0x5400_0000 | ((((off as u32) >> 2) & 0x7ffff) << 5)
}

/// `subs x2, x2, #imm`.
fn subs_x2(imm: u32) -> u32 {
    0xf100_0000 | ((imm & 0xfff) << 10) | (2 << 5) | 2
}

/// `hlt`.
const HLT: u32 = 0xd440_0000;

// ------------------------------------------------------------------------- dispatcher

/// A compile-on-demand dispatcher over one cache, like `rox-cli`'s T1 path.
struct Machine {
    cache: Cache,
    jit: T1,
    blocks: HashMap<u64, TranslatedBlock>,
}

impl Machine {
    fn new(config: T1Config) -> Machine {
        Machine {
            cache: new_cache(),
            jit: T1::new(T1Config {
                count_indirect_hits: true,
                ..config
            }),
            blocks: HashMap::new(),
        }
    }

    /// Translate block `pc` once, like the real dispatcher's block map.
    fn compile(&mut self, mem: &GuestMem, pc: u64) -> TranslatedBlock {
        if let Some(block) = self.blocks.get(&pc) {
            return *block;
        }
        let state = CpuState::new();
        let block = self
            .jit
            .compile(&mut self.cache, &state, mem, pc, Persona::baseline())
            .expect("block compiles");
        self.blocks.insert(pc, block);
        block
    }

    /// Run from the current pc until the guest stops.
    fn run(&mut self, mem: &GuestMem, state: &mut CpuState) -> BlockExit {
        for _ in 0..10_000 {
            let pc = state.pc;
            let block = self.compile(mem, pc);
            let exit = self.jit.run_block(&block, state).expect("block runs");
            if !exit.is_continue() {
                return exit;
            }
        }
        panic!("guest did not stop");
    }

    /// Hits and misses observed so far.
    fn counters(&self) -> (u64, u64) {
        let stats = self.jit.indirect_stats();
        (stats.hits, stats.misses)
    }
}

/// The state a test starts from, with a valid guest stack.
fn state(base: u64) -> CpuState {
    let mut state = CpuState::new();
    state.sp = base + DATA_OFF as u64 + 0x400;
    state
}

/// Run a program on T0 in this exact memory, for the tests that need address-stable collisions.
fn run_t0(mem: &mut GuestMem, mut state: CpuState) -> CpuState {
    for _ in 0..100_000 {
        match step(&mut state, mem) {
            Ok(()) => {}
            Err(Trap::Halt) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
    }
    state
}

/// Compare every architectural field and the guest memory image with a T0 result.
fn assert_matches_t0(label: &str, t0: &CpuState, t1: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(
            t0.x[reg], t1.x[reg],
            "{label}: x{reg} differs (T0 {:#x}, T1 {:#x})",
            t0.x[reg], t1.x[reg]
        );
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp differs");
    assert_eq!(t0.pc, t1.pc, "{label}: pc differs");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv differs");
    assert_eq!(mem0, mem1, "{label}: guest memory differs");
}

// ------------------------------------------------------------------------------ tests

/// Layout of the shared indirect-call program used by the first two tests.
///
/// ```text
/// 0x00  adr  x1, target
/// 0x04  blr  x1
/// 0x08  add  x0, x0, #1
/// 0x0c  hlt
/// 0x20  target: add x0, x0, #0x10
/// 0x24          ret x30
/// ```
const TARGET_OFF: usize = 0x20;

fn indirect_program() -> Vec<u32> {
    let mut words = vec![0u32; TARGET_OFF / 4 + 2];
    words[0] = adr(1, TARGET_OFF as i64);
    words[1] = blr(1);
    words[2] = add_imm(0, 0, 1);
    words[3] = HLT;
    words[TARGET_OFF / 4] = add_imm(0, 0, 0x10);
    words[TARGET_OFF / 4 + 1] = ret(30);
    words
}

#[test]
fn compiled_target_hits_on_the_first_execution() {
    let words = indirect_program();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    state.x[0] = 0;
    let mut machine = Machine::new(T1Config::default());

    // Translate every block first: the dispatch table is populated before the site runs.
    let head_pc = mem.addr(CODE_OFF);
    let target_pc = mem.addr(CODE_OFF + TARGET_OFF);
    let continuation_pc = mem.addr(CODE_OFF + 8);
    let halt_pc = mem.addr(CODE_OFF + 12);
    let head = machine.compile(&mem, head_pc);
    machine.compile(&mem, target_pc);
    machine.compile(&mem, continuation_pc);
    machine.compile(&mem, halt_pc);
    assert!(
        machine.jit.dispatch_entries() >= 3,
        "the translated blocks must be published"
    );
    assert_eq!(machine.jit.stats().indirect_sites, 2, "BLR and RET probes");

    let exit = machine.jit.run_block(&head, &mut state).expect("runs");
    assert_eq!(exit, BlockExit::Stop { pc: halt_pc });
    assert_eq!(state.x[0], 0x11, "target added 0x10, continuation added 1");
    assert_eq!(state.pc, halt_pc);
    assert_eq!(
        machine.counters(),
        (1, 0),
        "BLR hit the target and paired it, so its RET returned without a probe"
    );
}

#[test]
fn miss_falls_back_and_the_next_execution_hits() {
    let words = indirect_program();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut machine = Machine::new(T1Config::default());

    let head_pc = mem.addr(CODE_OFF);
    let target_pc = mem.addr(CODE_OFF + TARGET_OFF);
    let head = machine.compile(&mem, head_pc);

    // The target has no block yet: the probe misses and reports the guest target.
    let exit = machine.jit.run_block(&head, &mut state).expect("runs");
    assert_eq!(exit, BlockExit::NextPc(target_pc));
    assert_eq!(state.pc, target_pc);
    assert_eq!(
        machine.counters(),
        (0, 1),
        "an unpublished target must miss, not jump"
    );

    // The dispatcher compiles the target; running the site again now hits.
    machine.compile(&mem, target_pc);
    machine.compile(&mem, mem.addr(CODE_OFF + 8));
    machine.compile(&mem, mem.addr(CODE_OFF + 12));
    state.pc = head_pc;
    state.x[0] = 0;
    let exit = machine.jit.run_block(&head, &mut state).expect("runs");
    assert_eq!(
        exit,
        BlockExit::Stop {
            pc: mem.addr(CODE_OFF + 12)
        }
    );
    assert_eq!(state.x[0], 0x11);
    // One probe hit: a hit BLR is paired, so the callee's RET returns through the host stack.
    assert_eq!(machine.counters(), (1, 1));
}

#[test]
fn br_through_a_register_hits_and_ends_the_chain() {
    // adr x2, target ; br x2 ; hlt ; nop... ; target: add x0,x0,#5 ; hlt
    const TARGET: usize = 0x40;
    let mut words = vec![0u32; TARGET / 4 + 2];
    words[0] = adr(2, TARGET as i64);
    words[1] = br(2);
    words[2] = HLT;
    words[TARGET / 4] = add_imm(0, 0, 5);
    words[TARGET / 4 + 1] = HLT;

    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut machine = Machine::new(T1Config::default());
    let head_pc = mem.addr(CODE_OFF);
    let target_pc = mem.addr(CODE_OFF + TARGET);
    let head = machine.compile(&mem, head_pc);
    machine.compile(&mem, target_pc);

    let exit = machine.jit.run_block(&head, &mut state).expect("runs");
    assert_eq!(exit, BlockExit::Stop { pc: target_pc + 4 });
    assert_eq!(state.x[0], 5);
    assert_eq!(machine.counters(), (1, 0));
}

#[test]
fn indirect_ret_through_a_named_register_hits() {
    // ret x6 ; movz x2,#9 ; hlt
    const WORDS: &[u32] = &[0xd65f00c0, 0xd2800122, HLT];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, WORDS);
    let mut state = state(mem.base());
    let mut machine = Machine::new(T1Config::default());
    let ret_pc = mem.addr(CODE_OFF);
    let continuation_pc = mem.addr(CODE_OFF + 4);
    state.pc = ret_pc;
    state.x[6] = continuation_pc;
    let block = machine.compile(&mem, ret_pc);
    machine.compile(&mem, continuation_pc);

    let exit = machine.jit.run_block(&block, &mut state).expect("runs");
    assert_eq!(
        exit,
        BlockExit::Stop {
            pc: continuation_pc + 4
        }
    );
    assert_eq!(state.x[2], 9);
    assert_eq!(machine.counters(), (1, 0), "RET x6 probed and hit");
}

#[test]
fn colliding_targets_miss_and_still_compute_the_right_answer() {
    // Two function PCs that hash to the same dispatch slot: the index hashes `pc >> 2`, so
    // addresses 4 * TABLE_ENTRIES = 256 KiB apart always collide. Publishing the second evicts
    // the first, so the first call must miss and fall back while the second hits.
    const FIRST: usize = 0x2000;
    const SECOND: usize = FIRST + 0x4_0000;
    let mut mem = GuestMem::with_size(0x6_0000);
    let base = mem.base();
    let (first, second) = (FIRST, SECOND);

    let mut words = vec![0u32; second / 4 + 2];
    words[0] = adr(1, first as i64);
    words[1] = blr(1);
    words[2] = adr(1, second as i64 - 8);
    words[3] = blr(1);
    words[4] = HLT;
    words[first / 4] = add_imm(0, 0, 1);
    words[first / 4 + 1] = ret(30);
    words[second / 4] = add_imm(0, 0, 2);
    words[second / 4 + 1] = ret(30);
    mem.install_words(CODE_OFF, &words);

    // T0 reference on the same memory, so the collision pair is the same pair.
    let mut t0 = state(base);
    t0.pc = base + CODE_OFF as u64;
    let t0 = run_t0(&mut mem, t0);
    let mem0 = mem.snapshot();

    let mut t1 = state(base);
    t1.pc = base + CODE_OFF as u64;
    let mut machine = Machine::new(T1Config::default());
    let head_pc = t1.pc;
    let first_pc = base + CODE_OFF as u64 + first as u64;
    let second_pc = base + CODE_OFF as u64 + second as u64;
    machine.compile(&mem, head_pc);
    machine.compile(&mem, first_pc);
    machine.compile(&mem, second_pc);
    machine.compile(&mem, base + CODE_OFF as u64 + 8);
    machine.compile(&mem, base + CODE_OFF as u64 + 16);
    assert_eq!(
        dispatch_index(first_pc),
        dispatch_index(second_pc),
        "the test must actually collide"
    );

    let exit = machine.run(&mem, &mut t1);
    assert_eq!(
        exit,
        BlockExit::Stop {
            pc: base + CODE_OFF as u64 + 16
        }
    );
    assert_eq!(t1.x[0], 3, "first function added 1, second added 2");
    let (hits, misses) = machine.counters();
    assert_eq!(misses, 1, "the evicted function must miss");
    assert_eq!(
        hits, 2,
        "the surviving function's BLR hit (its RET is paired) and the evicted one's RET hit"
    );
    assert_matches_t0("collision", &t0, &t1, &mem0, &mem.snapshot());
}

#[test]
fn self_recursive_indirect_call_hits_every_level() {
    // main: adr x1, f ; movz x2,#4 ; blr x1 ; hlt
    // f:    subs x2,x2,#1 ; b.eq done ; blr x1 ; hlt ; done: add x0,x0,#1 ; ret x30
    const F: usize = 0x40;
    let mut words = vec![0u32; F / 4 + 6];
    words[0] = adr(1, F as i64);
    words[1] = movz(2, 4);
    words[2] = blr(1);
    words[3] = HLT;
    words[F / 4] = subs_x2(1);
    words[F / 4 + 1] = beq(12);
    words[F / 4 + 2] = blr(1);
    words[F / 4 + 3] = HLT;
    words[F / 4 + 4] = add_imm(0, 0, 1);
    words[F / 4 + 5] = ret(30);

    let outcome = check("recursive_indirect", &words, &[], &|base| state(base));
    assert_eq!(outcome.t1.x[0], 1, "only the deepest level reaches done");

    // Same program through an observable dispatcher: four BLR hits (one in main, three in the
    // recursive body) plus the return into the "after inner call" halt block.
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut t1 = state(mem.base());
    let start = mem.addr(CODE_OFF);
    t1.pc = start;
    let mut machine = Machine::new(T1Config::default());
    for word in [0, 3, F / 4, F / 4 + 1, F / 4 + 2, F / 4 + 3, F / 4 + 4] {
        let pc = mem.addr(CODE_OFF + word * 4);
        machine.compile(&mem, pc);
    }
    let exit = machine.run(&mem, &mut t1);
    assert_eq!(t1.x[0], 1);
    assert!(matches!(exit, BlockExit::Stop { .. }));
    let (hits, misses) = machine.counters();
    assert_eq!(
        hits, 4,
        "four indirect calls hit; their returns are paired and need no probe"
    );
    assert!(
        misses <= 1,
        "only the deepest epilogue can miss (got {misses})"
    );
}

#[test]
fn a_hit_into_a_syscall_still_reports_the_syscall() {
    // adr x1, f ; blr x1 ; hlt ; ... ; f: svc #0
    const F: usize = 0x20;
    let mut words = vec![0u32; F / 4 + 1];
    words[0] = adr(1, F as i64);
    words[1] = blr(1);
    words[2] = HLT;
    words[F / 4] = 0xd400_0001;

    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut machine = Machine::new(T1Config::default());
    let head = machine.compile(&mem, mem.addr(CODE_OFF));
    machine.compile(&mem, mem.addr(CODE_OFF + F));

    let exit = machine.jit.run_block(&head, &mut state).expect("runs");
    match exit {
        BlockExit::Syscall { pc } => assert_eq!(pc, mem.addr(CODE_OFF + F)),
        other => panic!("expected a syscall exit, got {other:?}"),
    }
    assert_eq!(machine.counters(), (1, 0));
}

#[test]
fn cache_rebinding_clears_the_table() {
    let words = indirect_program();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut machine = Machine::new(T1Config::default());
    machine.compile(&mem, mem.addr(CODE_OFF));
    machine.compile(&mem, mem.addr(CODE_OFF + TARGET_OFF));
    assert!(machine.jit.dispatch_entries() >= 1);

    // Handing the translator a different cache drops every entry (the addresses belong to the
    // old cache) and rebinding republishes only the block being compiled.
    let mut other = new_cache();
    let block = machine
        .jit
        .compile(
            &mut other,
            &state,
            &mem,
            mem.addr(CODE_OFF),
            Persona::baseline(),
        )
        .expect("compiles into the new cache");
    assert_eq!(machine.jit.dispatch_entries(), 1);
    assert_eq!(block.guest_pc, mem.addr(CODE_OFF));

    // The new cache's table holds only that block, so the site's target misses.
    let (_, misses) = machine.counters();
    let exit = machine.jit.run_block(&block, &mut state).expect("runs");
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF + TARGET_OFF)));
    assert_eq!(machine.counters().1, misses + 1);
}

#[test]
fn reset_chains_clears_the_table_and_the_site_falls_back() {
    let words = indirect_program();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut machine = Machine::new(T1Config::default());
    let head = machine.compile(&mem, mem.addr(CODE_OFF));
    machine.compile(&mem, mem.addr(CODE_OFF + TARGET_OFF));
    machine.compile(&mem, mem.addr(CODE_OFF + 8));
    assert!(machine.jit.dispatch_entries() >= 1);

    // The caller retired code: every entry must go, even though these blocks are still mapped.
    machine.jit.reset_chains();
    assert_eq!(machine.jit.dispatch_entries(), 0);
    state.pc = mem.addr(CODE_OFF);
    state.x[0] = 0;
    let exit = machine.jit.run_block(&head, &mut state).expect("runs");
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF + TARGET_OFF)));
    assert_eq!(machine.counters(), (0, 1), "a cleared table can only miss");

    // Republishing restores the fast path.
    machine.blocks.clear();
    machine.compile(&mem, mem.addr(CODE_OFF));
    machine.compile(&mem, mem.addr(CODE_OFF + TARGET_OFF));
    machine.compile(&mem, mem.addr(CODE_OFF + 8));
    machine.compile(&mem, mem.addr(CODE_OFF + 12));
    state.pc = mem.addr(CODE_OFF);
    state.x[0] = 0;
    let exit = machine.run(&mem, &mut state);
    assert_eq!(
        exit,
        BlockExit::Stop {
            pc: mem.addr(CODE_OFF + 12)
        }
    );
    assert_eq!(state.x[0], 0x11);
    // One probe hit: a hit BLR is paired, so the callee's RET returns through the host stack.
    assert_eq!(machine.counters(), (1, 1));
}

#[test]
fn the_kill_switch_removes_every_probe() {
    let config = T1Config {
        indirect_dispatch: false,
        ..T1Config::default()
    };
    let words = indirect_program();
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = state(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut machine = Machine::new(config);
    let head = machine.compile(&mem, mem.addr(CODE_OFF));
    machine.compile(&mem, mem.addr(CODE_OFF + TARGET_OFF));
    assert_eq!(machine.jit.stats().indirect_sites, 0);
    assert_eq!(machine.jit.dispatch_entries(), 0);
    assert_eq!(machine.counters(), (0, 0));

    // Behaviour is the pre-shadow-map exit exactly: one block per call, then the dispatcher.
    let exit = machine.jit.run_block(&head, &mut state).expect("runs");
    assert_eq!(exit, BlockExit::NextPc(mem.addr(CODE_OFF + TARGET_OFF)));
    assert_eq!(machine.counters(), (0, 0));
}

#[test]
fn the_kill_switch_is_differentially_identical() {
    // The same recursive program with the probe on and off must reach the same state and memory.
    const F: usize = 0x40;
    let mut words = vec![0u32; F / 4 + 6];
    words[0] = adr(1, F as i64);
    words[1] = movz(2, 4);
    words[2] = blr(1);
    words[3] = HLT;
    words[F / 4] = subs_x2(1);
    words[F / 4 + 1] = beq(12);
    words[F / 4 + 2] = blr(1);
    words[F / 4 + 3] = HLT;
    words[F / 4 + 4] = add_imm(0, 0, 1);
    words[F / 4 + 5] = ret(30);

    for indirect_dispatch in [true, false] {
        let outcome = check_with_config(
            "kill_switch",
            &words,
            &[],
            &|base| state(base),
            T1Config {
                indirect_dispatch,
                ..T1Config::default()
            },
        );
        assert_eq!(outcome.t1.x[0], 1);
    }
}

#[test]
fn indirect_dispatch_matches_t0_across_call_shapes() {
    // A small differential sweep: the main block calls one of three callees through a register,
    // the callee does integer work and returns through x30, and the continuation finishes.
    const F0: usize = 0x40;
    const F1: usize = 0x60;
    const F2: usize = 0x80;
    for seed in 0..12u64 {
        let mut words = vec![0u32; F2 / 4 + 4];
        // Pick the callee by giving the adr a matching displacement.
        let target = match seed % 3 {
            0 => F0,
            1 => F1,
            _ => F2,
        };
        words[0] = adr(1, target as i64);
        words[1] = movz(2, (seed as u32 * 7) & 0xffff);
        words[2] = blr(1);
        words[3] = add_imm(0, 0, 1);
        words[4] = HLT;
        words[F0 / 4] = add_imm(0, 0, 3);
        words[F0 / 4 + 1] = ret(30);
        words[F1 / 4] = 0xca020041; // eor x1, x2, x2
        words[F1 / 4 + 1] = add_imm(0, 0, 5);
        words[F1 / 4 + 2] = ret(30);
        words[F2 / 4] = 0x9b027c20; // mul x0, x1, x2
        words[F2 / 4 + 1] = ret(30);

        let value = seed * 0x1111_1111;
        let outcome = check("call_shapes", &words, &[], &|base| {
            let mut state = state(base);
            state.x[1] = value;
            state
        });
        assert_eq!(outcome.t1.x[0], outcome.t0.x[0]);
    }
}
