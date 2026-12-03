//! The T2 SME helper call: a guest block ends at an SME instruction, the region keeps going,
//! and both allocators execute the helper call.
//!
//! Every test compares the compiled region against T0 from identical state: the complete
//! architectural state (including ZA, ZT0, SVCR, SMCR_ELx and the SME ID images, plus z/p/ffr)
//! and the guest memory image.

mod common;

use std::time::{Duration, Instant};

use common::{CODE, DATA};
use rox_a64::{Persona, SveSize, SysReg};
use rox_interp::{Trap, step_with};
use rox_ir::{CallTarget, Terminator};
use rox_mem::{FlatMemory, Memory};
use rox_state::CpuState;
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, ExitReason, compile_function,
};
use rox_t2::lifter::{LiftError, LiftedRegion, RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];
const PERSONA: Persona = Persona::MAX;
const ITERATIONS: u32 = 4000;

// ---------------------------------------------------------------------------
// Encoders (see docs/SME.md section 3 for the field layouts)
// ---------------------------------------------------------------------------

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn dup_word(size: SveSize, zdn: u32, rn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

fn smvcr_word(sm: bool, za: bool, start: bool) -> u32 {
    let field = u32::from(sm) | (u32::from(za) << 1);
    0xD503_4000 | (field << 9) | (u32::from(start) << 8) | 0x7F
}

fn zero_word(mask: u8) -> u32 {
    0xC008_0000 | u32::from(mask)
}

fn mova_word(size: SveSize, tile: u32, off: u32, ws: u32, pg: u32, zr: u32) -> u32 {
    let esz = size.log2_bytes();
    0xC000_0000
        | (esz << 22)
        | ((ws - 12) << 13)
        | (pg << 10)
        | (zr << 5)
        | ((tile << (4 - esz)) | off)
}

#[allow(clippy::too_many_arguments)]
fn movaq_word(tile: u32, ws: u32, vertical: bool, pg: u32, zr: u32, to_vec: bool) -> u32 {
    let common = (u32::from(vertical) << 15) | ((ws - 12) << 13) | (pg << 10);
    if to_vec {
        0xC0C3_0000 | common | (tile << 5) | zr
    } else {
        0xC0C1_0000 | common | (zr << 5) | tile
    }
}

fn ldst1_word(size: SveSize, tile: u32, ws: u32, rn: u32, rm: u32, store: bool) -> u32 {
    let esz = size.log2_bytes();
    0xE000_0000
        | (esz << 22)
        | (u32::from(store) << 21)
        | (rm << 16)
        | ((ws - 12) << 13)
        | (rn << 5)
        | (tile << (4 - esz))
}

fn ldstq_word(tile: u32, ws: u32, pg: u32, rn: u32, rm: u32, store: bool) -> u32 {
    0xE1C0_0000
        | (u32::from(store) << 21)
        | (rm << 16)
        | ((ws - 12) << 13)
        | (pg << 10)
        | (rn << 5)
        | tile
}

fn zamem_word(store: bool, rv: u32, rn: u32, imm: u32) -> u32 {
    0xE100_0000 | (u32::from(store) << 21) | ((rv - 12) << 13) | (rn << 5) | imm
}

fn addvec_word(va: bool, size: SveSize, zad: u32, zn: u32, pn: u32, pm: u32) -> u32 {
    let base = match size {
        SveSize::D => 0xC0D0_0000,
        _ => 0xC090_0000,
    };
    base | (u32::from(va) << 16) | zad | (zn << 5) | (pn << 10) | (pm << 13)
}

fn outerint_word(size: SveSize, zad: u32, zn: u32, zm: u32, pn: u32, pm: u32) -> u32 {
    let base = match size {
        SveSize::H => 0xA0C0_0000,
        _ => 0xA080_0000,
    };
    base | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn outerfp_word(size: SveSize, zad: u32, zn: u32, zm: u32, pn: u32, pm: u32) -> u32 {
    let base = match size {
        SveSize::D => 0x80C0_0000,
        _ => 0x8080_0000,
    };
    base | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn outerbf_word(zad: u32, zn: u32, zm: u32, pn: u32, pm: u32) -> u32 {
    0x8180_0000 | zad | (zn << 5) | (zm << 16) | (pn << 10) | (pm << 13)
}

fn sysreg_bits(reg: SysReg) -> u32 {
    (u32::from(reg.op0() & 1) << 19)
        | (u32::from(reg.op1()) << 16)
        | (u32::from(reg.crn()) << 12)
        | (u32::from(reg.crm()) << 8)
        | (u32::from(reg.op2()) << 5)
}

fn mrs_word(rt: u32, reg: SysReg) -> u32 {
    0xD530_0000 | sysreg_bits(reg) | rt
}

fn msr_word(rt: u32, reg: SysReg) -> u32 {
    0xD510_0000 | sysreg_bits(reg) | rt
}

fn b_ne(offset_insns: i32) -> u32 {
    0x5400_0000 | (((offset_insns as u32) & 0x7FFFF) << 5) | 1
}

fn cmp_imm(imm: u32) -> u32 {
    0xF100_001F | ((imm & 0xfff) << 10)
}

const ADD_X0_1: u32 = 0x9100_0400;
const SVC0: u32 = 0xD400_0001;
/// Instructions per loop iteration, branch included.
const INSTRUCTIONS_PER_ITERATION: u64 = 11;

/// smstart / ptrue / zero, then an eleven-instruction body: dup, MOVA, ADDHA, SMOPA, BFMOPA,
/// FMOPA, LD1W, ST1W and three scalar instructions, looping back to the first body
/// instruction. SMSTART resets Z/P/FFR, so the predicate is established after it.
fn loop_words(limit: u32) -> Vec<u32> {
    let mut words = vec![
        smvcr_word(true, true, true),
        ptrue_word(SveSize::S, 0, 0b11111),
        zero_word(0xFF),
    ];
    let body = [
        dup_word(SveSize::S, 0, 2),
        mova_word(SveSize::S, 0, 0, 12, 0, 0),
        addvec_word(false, SveSize::S, 0, 0, 0, 0),
        outerint_word(SveSize::B, 1, 0, 0, 0, 0),
        outerbf_word(2, 1, 1, 0, 0),
        outerfp_word(SveSize::S, 2, 1, 1, 0, 0),
        ldst1_word(SveSize::S, 2, 14, 1, 5, false),
        ldst1_word(SveSize::S, 2, 14, 1, 6, true),
        ADD_X0_1,
        cmp_imm(limit),
        b_ne(-10),
    ];
    words.extend_from_slice(&body);
    words.push(SVC0);
    words
}

/// One pass over the SME surface the loop does not visit: the quadword forms, the whole-ZA-row
/// LDR/STR ZA, the SME system registers and the SMSTOP side effects.
fn state_words() -> Vec<u32> {
    vec![
        smvcr_word(true, true, true),          // 0:  smstart sm, za
        ptrue_word(SveSize::S, 0, 0b11111),    // 4:  ptrue p0.s, all
        dup_word(SveSize::D, 0, 2),            // 8:  dup z0.d, x2
        zero_word(0x02),                       // 12: zero {za1.h}
        movaq_word(5, 12, false, 0, 0, false), // 16: mova za5h.q[w12, 0], p0/m, z0.q
        movaq_word(5, 12, false, 0, 2, true),  // 20: mova z2.q, p0/m, za5h.q[w12, 0]
        ldstq_word(6, 12, 0, 1, 5, true),      // 24: st1q {za6h.q[w12, 0]}, p0, [x1, x5, lsl #4]
        ldstq_word(7, 12, 0, 1, 5, false),     // 28: ld1q {za7h.q[w12, 0]}, p0/z, [x1, x5, lsl #4]
        mrs_word(4, SysReg::SVCR),             // 32: mrs x4, svcr
        msr_word(4, SysReg::SVCR),             // 36: msr svcr, x4
        mrs_word(6, SysReg::SMCR_EL1),         // 40: mrs x6, smcr_el1
        msr_word(6, SysReg::SMCR_EL1),         // 44: msr smcr_el1, x6
        mrs_word(8, SysReg::ID_AA64PFR1_EL1),  // 48: mrs x8, id_aa64pfr1_el1
        mrs_word(9, SysReg::ZCR_EL1),          // 52: mrs x9, zcr_el1
        msr_word(9, SysReg::ZCR_EL1),          // 56: msr zcr_el1, x9
        zamem_word(false, 15, 7, 3),           // 60: ldr za[w15, 3], [x7, #3, mul vl]
        zamem_word(true, 15, 7, 9),            // 64: str za[w15, 9], [x7, #9, mul vl]
        smvcr_word(true, false, false),        // 68: smstop sm
        mrs_word(10, SysReg::SVCR),            // 72: mrs x10, svcr
        smvcr_word(false, true, false),        // 76: smstop za
        mrs_word(11, SysReg::SVCR),            // 80: mrs x11, svcr
        SVC0,                                  // 84: svc #0
    ]
}

fn data_image() -> Vec<u8> {
    (0..1024u32)
        .map(|i| (i.wrapping_mul(7).wrapping_add(1) & 0xff) as u8)
        .collect()
}

fn test_memory() -> FlatMemory {
    FlatMemory::new(0x3_0000)
}

fn install(mem: &mut FlatMemory, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        mem.write_u32(CODE + 4 * index as u64, *word).unwrap();
    }
}

fn install_data(mem: &mut FlatMemory, data: &[u8]) {
    mem.write(DATA, data).unwrap();
}

fn seed() -> CpuState {
    let mut state = CpuState::new();
    state.x[1] = DATA;
    state.x[2] = 3;
    state.x[5] = 1;
    state.x[6] = 4;
    state.x[7] = DATA;
    state.pc = CODE;
    state
}

fn t0_run(mem: &mut FlatMemory) -> CpuState {
    let mut state = seed();
    let mut steps = 0;
    loop {
        match step_with(&mut state, mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 1_000_000, "T0 did not stop");
    }
    state
}

fn region_config() -> RegionConfig {
    RegionConfig {
        sve_helpers: true,
        max_blocks: 64,
        ..RegionConfig::default()
    }
}

fn lift(mem: &FlatMemory) -> Result<LiftedRegion, LiftError> {
    lift_region(mem, CODE, PERSONA, region_config())
}

fn compile(region: &LiftedRegion, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::from_lifted_region(region).with_alloc(kind);
    compile_function(&region.function, &config)
        .unwrap_or_else(|error| panic!("{} compile failed: {error}", kind.name()))
}

fn helper_blocks(region: &LiftedRegion) -> usize {
    (0..region.function.block_count())
        .filter(|index| {
            let block = rox_ir::BlockId::from_raw(*index as u32);
            matches!(
                region.function.terminator(block),
                Some(Terminator::Call {
                    target: CallTarget::Helper { .. },
                    ..
                })
            )
        })
        .count()
}

fn assert_same(label: &str, t0: &CpuState, t2: &CpuState, mem0: &[u8], mem1: &[u8]) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t2.x[reg], "{label}: x{reg} differs");
    }
    assert_eq!(t0.sp, t2.sp, "{label}: sp");
    // A Syscall exit reports the resumption PC (the instruction after the SVC), while T0 leaves
    // the SVC's own address in CpuState::pc.
    assert_eq!(t2.pc, t0.pc + 4, "{label}: pc");
    assert_eq!(t0.nzcv, t2.nzcv, "{label}: nzcv");
    assert_eq!(t0.z, t2.z, "{label}: z registers");
    assert_eq!(t0.p, t2.p, "{label}: p registers");
    assert_eq!(t0.ffr, t2.ffr, "{label}: ffr");
    assert_eq!(t0.zcr_el1, t2.zcr_el1, "{label}: zcr_el1");
    assert_eq!(t0.svcr, t2.svcr, "{label}: svcr");
    assert_eq!(t0.svl_bits, t2.svl_bits, "{label}: svl_bits");
    assert_eq!(t0.smcr_el1, t2.smcr_el1, "{label}: smcr_el1");
    assert_eq!(t0.smcr_el3, t2.smcr_el3, "{label}: smcr_el3");
    assert_eq!(
        t0.id_aa64smfr0_el1, t2.id_aa64smfr0_el1,
        "{label}: id_aa64smfr0_el1"
    );
    assert_eq!(
        t0.id_aa64pfr1_el1, t2.id_aa64pfr1_el1,
        "{label}: id_aa64pfr1_el1"
    );
    assert_eq!(t0.za.bytes, t2.za.bytes, "{label}: ZA");
    assert_eq!(t0.zt0.bytes, t2.zt0.bytes, "{label}: ZT0");
    assert_eq!(mem0, mem1, "{label}: guest memory");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn sme_loop_runs_in_one_region_with_helper_calls() {
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);
    install_data(&mut source, &data_image());

    let mut t0_mem = source.clone();
    let t0 = t0_run(&mut t0_mem);
    assert_eq!(t0.x[0], 4, "the loop ran four times");

    let region = lift(&source).expect("the SME loop lifts with the helper node");
    region
        .function
        .verify()
        .expect("the lifted region verifies");
    let helpers = helper_blocks(&region);
    assert!(
        helpers >= 10,
        "smstart, ptrue, zero, dup, mova, addha, smopa, bfmopa, fmopa, ld1w and st1w are helper \
         blocks, got {helpers}"
    );

    for kind in ALLOCATORS {
        let compiled = compile(&region, kind);
        let runner = CompiledRunner::new(&compiled)
            .unwrap_or_else(|error| panic!("{} runner: {error}", kind.name()));
        let mut mem = source.clone();
        let mut state = seed();
        let exit = runner.run(&mut state, &mut mem.bytes);
        assert_eq!(
            exit.reason,
            ExitReason::Syscall,
            "{}: the region stops on the SVC",
            kind.name()
        );
        assert_same(kind.name(), &t0, &state, &t0_mem.bytes, &mem.bytes);
        assert!(
            state.za.bytes.iter().any(|&byte| byte != 0),
            "{}: the region left a non-trivial ZA image",
            kind.name()
        );
    }
}

#[test]
fn the_lifter_still_refuses_sme_without_the_switch() {
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);
    let config = RegionConfig {
        sve_helpers: false,
        ..RegionConfig::default()
    };
    let error = lift_region(&source, CODE, PERSONA, config)
        .expect_err("SME is refused when the helper switch is off");
    assert!(
        matches!(error, LiftError::Unsupported { .. }),
        "expected Unsupported, got {error}"
    );
}

#[test]
fn sme_state_and_system_registers_match_t0() {
    let words = state_words();
    let data = data_image();
    let mut source = test_memory();
    install(&mut source, &words);
    install_data(&mut source, &data);

    let mut t0_mem = source.clone();
    let t0 = t0_run(&mut t0_mem);
    assert_eq!(t0.svcr, 0, "both SMSTOP forms ran");

    let region = lift(&source).expect("the SME state program lifts");
    region.function.verify().expect("the region verifies");
    assert!(
        helper_blocks(&region) >= 20,
        "every non-SVC instruction is a helper block"
    );

    for kind in ALLOCATORS {
        let compiled = compile(&region, kind);
        let runner = CompiledRunner::new(&compiled)
            .unwrap_or_else(|error| panic!("{} runner: {error}", kind.name()));
        let mut mem = source.clone();
        let mut state = seed();
        let exit = runner.run(&mut state, &mut mem.bytes);
        assert_eq!(exit.reason, ExitReason::Syscall, "{}", kind.name());
        assert_same(kind.name(), &t0, &state, &t0_mem.bytes, &mem.bytes);
        assert_eq!(state.x[4], 3, "{}: SVCR read back", kind.name());
        assert_eq!(state.x[10], 2, "{}: SMSTOP SM", kind.name());
        assert_eq!(state.x[11], 0, "{}: SMSTOP ZA", kind.name());
        assert!(
            state.za.bytes.iter().all(|&byte| byte == 0),
            "{}: SMSTOP ZA cleared the array",
            kind.name()
        );
        assert!(
            mem.bytes[DATA as usize + 16..DATA as usize + 80]
                .iter()
                .all(|&byte| byte == 0),
            "{}: the st1q wrote the zeroed tile to memory",
            kind.name()
        );
    }
}

#[test]
fn a_mixed_scalar_and_sme_block_stays_one_region_block() {
    // add x2, x2, #1 followed by mova: the guest block keeps the scalar instruction and ends at
    // the SME one, which the helper executes.
    let words = [
        0x9100_0442,                  // add x2, x2, #1
        smvcr_word(true, true, true), // smstart sm, za
        ptrue_word(SveSize::S, 0, 0b11111),
        mova_word(SveSize::S, 0, 0, 12, 0, 0), // mova za0h.s[w12, 0], p0/m, z0.s
        SVC0,
    ];
    let mut source = test_memory();
    install(&mut source, &words);
    let region = lift(&source).expect("the mixed block lifts");
    region.function.verify().expect("the region verifies");
    let mixed = region
        .blocks
        .iter()
        .find(|block| block.pc == CODE)
        .expect("the entry block is a region block");
    assert_eq!(mixed.guest_bytes, 8, "the block holds both instructions");
    assert!(
        matches!(
            region.function.terminator(mixed.block),
            Some(Terminator::Call {
                target: CallTarget::Helper { .. },
                ..
            })
        ),
        "the mixed block ends with the helper call"
    );
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut mem = source.clone();
    let mut state = seed();
    state.x[2] = 41;
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Syscall);
    assert_eq!(state.x[2], 42, "the scalar prefix of the block ran");
    assert_ne!(state.svcr, 0, "the SME half of the block ran");
}

/// A trapped helper instruction exits through the unbound dispatch site, so the dispatcher's
/// no-PC fallback re-executes exactly that instruction in T0. The structural shape is what this
/// test pins; the fault itself cannot be exercised without recovery maps.
#[test]
fn every_helper_block_has_an_unbound_dispatch_exit() {
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);
    let region = lift(&source).expect("the region lifts");
    let compiled = compile(&region, AllocKind::LinearScan);
    let unbound: Vec<_> = compiled
        .exits
        .iter()
        .filter(|exit| exit.reason == ExitReason::Dispatch && exit.pc.is_none())
        .collect();
    assert!(
        unbound.len() >= 10,
        "one unbound fault exit per helper block, got {}",
        unbound.len()
    );
    for exit in unbound {
        let record = region
            .blocks
            .iter()
            .find(|record| record.block == exit.block)
            .expect("the fault exit belongs to a region block");
        assert_eq!(
            record.guest_bytes, 4,
            "the block ends at the single instruction the fallback re-executes"
        );
    }
}

#[test]
fn the_optimiser_passes_keep_the_helper_call() {
    let words = loop_words(4);
    let mut source = test_memory();
    install(&mut source, &words);
    install_data(&mut source, &data_image());
    let mut t0_mem = source.clone();
    let t0 = t0_run(&mut t0_mem);
    let region = lift(&source).expect("the region lifts");
    let mut function = region.function.clone();
    let report = rox_t2::PassManager::new(100_000)
        .run(&mut function)
        .expect("the pipeline runs on a region with helper calls");
    assert!(!report.is_empty());
    function.verify().expect("the optimised region verifies");
    let compiled = compile_function(
        &function,
        &BackendConfig::from_lifted_region(&region).with_alloc(AllocKind::LinearScan),
    )
    .expect("the optimised region compiles");
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut mem = source.clone();
    let mut state = seed();
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Syscall);
    assert_same("optimised", &t0, &state, &t0_mem.bytes, &mem.bytes);
}

#[test]
fn sme_region_cost_versus_t0() {
    let words = loop_words(ITERATIONS);
    let mut source = test_memory();
    install(&mut source, &words);
    install_data(&mut source, &data_image());
    let instructions = u64::from(ITERATIONS) * INSTRUCTIONS_PER_ITERATION;
    let region = lift(&source).expect("the region lifts");
    let helpers = helper_blocks(&region);
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut best_t0 = Duration::MAX;
    let mut best_t2 = Duration::MAX;
    for _ in 0..20 {
        let mut mem = source.clone();
        let start = Instant::now();
        let state = t0_run(&mut mem);
        best_t0 = best_t0.min(start.elapsed());
        assert_eq!(state.x[0], u64::from(ITERATIONS));

        let mut mem = source.clone();
        let mut state = seed();
        let start = Instant::now();
        let exit = runner.run(&mut state, &mut mem.bytes);
        best_t2 = best_t2.min(start.elapsed());
        assert_eq!(exit.reason, ExitReason::Syscall);
        assert_eq!(state.x[0], u64::from(ITERATIONS));
    }
    let refused = lift_region(
        &source,
        CODE,
        PERSONA,
        RegionConfig {
            sve_helpers: false,
            ..RegionConfig::default()
        },
    )
    .expect_err("the switch-off path refuses the region");
    assert!(matches!(refused, LiftError::Unsupported { .. }));
    let t0_ns = best_t0.as_nanos() as f64 / instructions as f64;
    let t2_ns = best_t2.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "SME region cost ({ITERATIONS} iterations, {instructions} guest instructions, \
         {helpers} helper blocks, 0 T0 fallback steps):\n  \
         T0          {t0_ns:>9.2} ns/instr  ({best_t0:?})\n  \
         T2 helper   {t2_ns:>9.2} ns/instr  ({best_t2:?})\n  \
         ratio       {:.2}x T0",
        t0_ns / t2_ns
    );
    assert_eq!(helpers, 11, "the region keeps eleven SME helper blocks");
    assert_eq!(
        region.exits.iter().filter(|e| e.pc.is_none()).count(),
        0,
        "no unbound exit is taken on the happy path"
    );
}
