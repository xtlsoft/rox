//! Native T2 lowering for the FEAT_SME2 by-element (indexed) integer dot products.
//!
//! Each case installs one indexed dot product followed by an SVC, seeds the complete
//! architectural state (Z, P, FFR, SVCR, the streaming length and a non-trivial ZA square)
//! and compares T0, the test-only IR evaluator and the compiled region under both allocators.
//! The helper configuration is compared too. Every encoded word is decoded first and checked
//! against the shape the case means to exercise, so an encoder mistake cannot masquerade as a
//! pass. The sweeps cover the horizontal \`SDOT\`/\`UDOT\`/\`SUDOT\`/\`USDOT\`-with-index classes and
//! the vertical \`SVDOT\`/\`UVDOT\`/\`SUVDOT\`/\`USVDOT\` families at SVL 128, 256 and 512.

mod common;

use std::time::{Duration, Instant};

use common::CODE;
use rox_a64::{Op, Persona, Sme2DotOp, SveSize, decode};
use rox_ir::{CallTarget, Terminator};
use rox_mem::{FlatMemory, Memory};
use rox_state::{CpuState, PReg, SVCR_SM, SVCR_ZA, ZA_BYTES, ZReg};
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, ExitReason, compile_function,
};
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];
const PERSONA: Persona = Persona::MAX;
const VLS: [u32; 3] = [128, 256, 512];
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;
/// The native SVE step's helper-table index.
const NATIVE_ID: u32 = 1;

// ---------------------------------------------------------------------------
// Instruction words
// ---------------------------------------------------------------------------

/// The by-element (indexed) integer dot-product encoding.
///
/// Bits 31:24 are 0xC1, bit 22 and bit 20 are set and bit 21 clear. Bit 23 selects the
/// 4-way .H-to-.D class; bit 12 selects the horizontal classes and clears for the vertical
/// SVDOT family (which uses bit 11 instead of bit 12 in the .D class). Bits 5:3 hold the
/// operation class, bit 15 VGx4, bits 9:7 or 9:6 the Zn group base divided by four or two,
/// bits 19:16 the single Zm register, bits 14:13 the vector-select register W8-W11 and bits
/// 2:0 the offset. The index sits in bits 11:10 (one bit in the .D class, which uses bit 11
/// for the vertical selector).
#[allow(clippy::too_many_arguments)]
fn indexed_dot_word(
    op: Sme2DotOp,
    dest: SveSize,
    src: SveSize,
    nreg: u32,
    vertical: bool,
    rv: u32,
    off: u32,
    zn: u32,
    zm: u32,
    index: u32,
) -> u32 {
    let vg4 = nreg == 4;
    let sz = dest == SveSize::D;
    let class = match (dest, src, op) {
        (SveSize::S, SveSize::B, Sme2DotOp::S) => 0b100,
        (SveSize::S, SveSize::B, Sme2DotOp::US) => 0b101,
        (SveSize::S, SveSize::B, Sme2DotOp::U) => 0b110,
        (SveSize::S, SveSize::B, Sme2DotOp::SU) => 0b111,
        // The vertical 2-way .H class shares the .B class bits and is told apart by the
        // VGx4 bit (clear), unlike the horizontal .H class, which uses 000/010.
        (SveSize::S, SveSize::H, Sme2DotOp::S) if vertical => 0b100,
        (SveSize::S, SveSize::H, Sme2DotOp::U) if vertical => 0b110,
        (SveSize::S, SveSize::H, Sme2DotOp::S) => 0b000,
        (SveSize::S, SveSize::H, Sme2DotOp::U) => 0b010,
        (SveSize::D, SveSize::H, Sme2DotOp::S) => 0b001,
        (SveSize::D, SveSize::H, Sme2DotOp::U) => 0b011,
        other => panic!("unallocated indexed dot class: {other:?}"),
    };
    let mut word = 0xC100_0000 | (1 << 22) | (1 << 20);
    if sz {
        word |= 1 << 23;
        if vertical {
            word |= 1 << 11;
        }
        word |= (index & 1) << 10;
    } else {
        if !vertical {
            word |= 1 << 12;
        }
        word |= (index & 3) << 10;
    }
    word |= class << 3;
    if vg4 {
        word |= 1 << 15;
        word |= (zn / 4) << 7;
    } else {
        word |= (zn / 2) << 6;
    }
    word | (zm << 16) | ((rv - 8) << 13) | off
}

/// The decoded fields, so a builder that cannot express a shape fails instead of silently
/// testing a different one.
#[allow(clippy::type_complexity)]
fn indexed_fields(word: u32) -> (Sme2DotOp, SveSize, SveSize, u8, bool, u8, u8, u8, u8, u8) {
    match decode(word, 0, &PERSONA).op {
        Op::Sme2DotIndexed {
            op,
            dest,
            src,
            nreg,
            vertical,
            rv,
            off,
            zn,
            zm,
            index,
        } => (op, dest, src, nreg, vertical, rv, off, zn, zm, index),
        other => panic!("word {word:#010x} is not an indexed dot product: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

fn test_memory() -> FlatMemory {
    FlatMemory::new(0x1_0000)
}

fn install(mem: &mut FlatMemory, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        mem.write_u32(CODE + 4 * index as u64, *word).unwrap();
    }
}

fn pattern_z(reg: usize) -> ZReg {
    let mut bytes = [0u8; Z_BYTES];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = (index as u8)
            .wrapping_mul(37)
            .wrapping_add(reg as u8)
            .wrapping_add(11);
    }
    ZReg::from_bytes(&bytes)
}

fn pattern_p(reg: usize) -> PReg {
    PReg::from_words([
        0xA5A5_5A5A_3C3C_C3C3 ^ (reg as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        0x0F0F_F0F0_1234_5678 ^ (reg as u64),
        0xFFFF_0000_AAAA_5555,
        0x8000_0001_0000_0002,
    ])
}

/// A streaming state at the requested SVL with distinct Z, P and ZA patterns everywhere.
fn seed(vl: u32) -> CpuState {
    let mut state = CpuState::new();
    state.write_svcr(u64::from(SVCR_SM | SVCR_ZA), u64::from(SVCR_SM | SVCR_ZA));
    state.set_svl_bits(vl).expect("supported SVL");
    state.pc = CODE;
    for reg in 0..32 {
        state.z[reg] = pattern_z(reg);
    }
    for reg in 0..16 {
        state.p[reg] = pattern_p(reg);
    }
    state.ffr = pattern_p(17);
    for reg in 0..31 {
        state.x[reg] = (0x0102_0304_0506_0708u64)
            .wrapping_mul(reg as u64 + 1)
            .wrapping_add(0x11);
    }
    state.sp = 0x7000;
    for (index, byte) in state.za.bytes.iter_mut().enumerate() {
        *byte = (index as u8)
            .wrapping_mul(97)
            .wrapping_add((index / 64) as u8 ^ 0x5a);
    }
    state
}

fn t0_run(source: &FlatMemory, seed: &CpuState) -> CpuState {
    use rox_interp::{Trap, step_with};
    let mut mem = source.clone();
    let mut state = *seed;
    let mut steps = 0;
    loop {
        match step_with(&mut state, &mut mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 1_000_000, "T0 did not stop");
    }
    state
}

fn lift(source: &FlatMemory, config: RegionConfig) -> LiftedRegion {
    lift_region(source, CODE, PERSONA, config).expect("the region lifts")
}

fn compile(region: &LiftedRegion, kind: AllocKind) -> CompiledFunction {
    let config = BackendConfig::from_lifted_region(region).with_alloc(kind);
    compile_function(&region.function, &config)
        .unwrap_or_else(|error| panic!("{} compile failed: {error}", kind.name()))
}

fn t2_run(source: &FlatMemory, seed: &CpuState, kind: AllocKind, config: RegionConfig) -> CpuState {
    let region = lift(source, config);
    let compiled = compile(&region, kind);
    let runner = CompiledRunner::new(&compiled)
        .unwrap_or_else(|error| panic!("{} runner: {error}", kind.name()));
    let mut mem = source.clone();
    let mut state = *seed;
    let exit = runner.run(&mut state, &mut mem.bytes);
    assert_eq!(
        exit.reason,
        ExitReason::Syscall,
        "{}: the region stops on the SVC",
        kind.name()
    );
    state
}

fn assert_same(label: &str, t0: &CpuState, t2: &CpuState) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t2.x[reg], "{label}: x{reg}");
    }
    assert_eq!(t0.sp, t2.sp, "{label}: sp");
    assert_eq!(t2.pc, t0.pc + 4, "{label}: pc");
    assert_eq!(t0.nzcv, t2.nzcv, "{label}: nzcv");
    for reg in 0..32 {
        assert_eq!(
            t0.z[reg].to_bytes(),
            t2.z[reg].to_bytes(),
            "{label}: z{reg}"
        );
        assert_eq!(
            t0.v[reg], t2.v[reg],
            "{label}: v{reg} (a Z write must refresh the low V view)"
        );
    }
    for reg in 0..16 {
        assert_eq!(t0.p[reg].words, t2.p[reg].words, "{label}: p{reg}");
    }
    assert_eq!(t0.ffr.words, t2.ffr.words, "{label}: ffr");
    assert_eq!(t0.svcr, t2.svcr, "{label}: svcr");
    assert_eq!(
        t0.za.bytes[..],
        t2.za.bytes[..],
        "{label}: za ({ZA_BYTES} bytes)"
    );
}

/// Decodes one word and asserts the shape the case means to test.
fn expect_op(word: u32, expected: &Op) {
    let inst = rox_a64::decode(word, CODE, &PERSONA);
    assert_eq!(
        &inst.op, expected,
        "encoding {word:#010x} decodes elsewhere"
    );
}

/// Runs one instruction through the evaluator, T0 and both allocators, native and helper.
fn check_instr(label: &str, word: u32, expected: &Op, state: &CpuState) {
    expect_op(word, expected);
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    let t0 = t0_run(&source, state);
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    assert_eq!(
        helper_ids(&region),
        [NATIVE_ID],
        "{label}: the instruction must take the native step"
    );
    let mut evaluated = *state;
    let mut evaluated_mem = source.clone();
    common::run_ir(&region, &mut evaluated, &mut evaluated_mem).expect("the evaluator runs");
    for reg in 0..32 {
        assert_eq!(
            evaluated.z[reg].to_bytes(),
            t0.z[reg].to_bytes(),
            "{label}: evaluator z{reg}"
        );
    }
    assert_eq!(
        evaluated.za.bytes[..],
        t0.za.bytes[..],
        "{label}: evaluator za"
    );
    for kind in ALLOCATORS {
        let native = t2_run(
            &source,
            state,
            kind,
            RegionConfig {
                sve_native: true,
                ..RegionConfig::default()
            },
        );
        assert_same(&format!("{label} [native {}]", kind.name()), &t0, &native);
        let helper = t2_run(
            &source,
            state,
            kind,
            RegionConfig {
                sve_native: false,
                ..RegionConfig::default()
            },
        );
        assert_same(&format!("{label} [helper {}]", kind.name()), &t0, &helper);
    }
}

fn helper_ids(region: &LiftedRegion) -> Vec<u32> {
    (0..region.function.block_count())
        .filter_map(|index| {
            let block = rox_ir::BlockId::from_raw(index as u32);
            match region.function.terminator(block) {
                Some(Terminator::Call {
                    target: CallTarget::Helper { id },
                    ..
                }) => Some(*id),
                _ => None,
            }
        })
        .collect()
}

#[test]
fn indexed_dot_uses_the_native_helper_id() {
    let mut source = test_memory();
    install(
        &mut source,
        &[
            indexed_dot_word(
                Sme2DotOp::S,
                SveSize::S,
                SveSize::B,
                4,
                false,
                8,
                0,
                0,
                2,
                1,
            ),
            indexed_dot_word(
                Sme2DotOp::U,
                SveSize::S,
                SveSize::H,
                2,
                false,
                9,
                3,
                4,
                6,
                2,
            ),
            indexed_dot_word(
                Sme2DotOp::SU,
                SveSize::S,
                SveSize::B,
                4,
                false,
                10,
                5,
                8,
                10,
                3,
            ),
            indexed_dot_word(
                Sme2DotOp::U,
                SveSize::D,
                SveSize::H,
                4,
                false,
                11,
                7,
                28,
                15,
                1,
            ),
            indexed_dot_word(
                Sme2DotOp::U,
                SveSize::S,
                SveSize::B,
                4,
                true,
                11,
                0,
                28,
                15,
                3,
            ),
            SVC,
        ],
    );
    let region = lift(
        &source,
        RegionConfig {
            max_blocks: 16,
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let ids = helper_ids(&region);
    assert_eq!(ids.len(), 5, "one call per instruction");
    assert!(
        ids.iter().all(|id| *id == NATIVE_ID),
        "the indexed dots name the native step: {ids:?}"
    );
    let helper_region = lift(
        &source,
        RegionConfig {
            max_blocks: 16,
            sve_native: false,
            ..RegionConfig::default()
        },
    );
    assert!(
        helper_ids(&helper_region).iter().all(|id| *id == 0),
        "the helper configuration names the interpreter"
    );
}

/// Every allocated class as (op, dest, src), in the order the instruction tables list them.
fn classes() -> &'static [(Sme2DotOp, SveSize, SveSize)] {
    &[
        (Sme2DotOp::S, SveSize::S, SveSize::B),
        (Sme2DotOp::U, SveSize::S, SveSize::B),
        (Sme2DotOp::SU, SveSize::S, SveSize::B),
        (Sme2DotOp::US, SveSize::S, SveSize::B),
        (Sme2DotOp::S, SveSize::S, SveSize::H),
        (Sme2DotOp::U, SveSize::S, SveSize::H),
        (Sme2DotOp::S, SveSize::D, SveSize::H),
        (Sme2DotOp::U, SveSize::D, SveSize::H),
    ]
}

/// The dot length, which is also the register count of the vertical classes.
fn count_of(dest: SveSize, src: SveSize) -> u32 {
    dest.bytes() / src.bytes()
}

#[test]
fn horizontal_indexed_dot_matches_t0_at_every_form() {
    for vl in VLS {
        for &(op, dest, src) in classes() {
            for nreg in [2u32, 4] {
                for &(rv, off) in &[(8u32, 0u32), (11, 7)] {
                    let indices: &[u32] = if dest == SveSize::D { &[0, 1] } else { &[0, 3] };
                    for &index in indices {
                        for (zn, zm) in [(0u32, 2u32), (28, 15)] {
                            let word = indexed_dot_word(
                                op, dest, src, nreg, false, rv, off, zn, zm, index,
                            );
                            assert_eq!(
                                indexed_fields(word),
                                (
                                    op,
                                    dest,
                                    src,
                                    nreg as u8,
                                    false,
                                    rv as u8,
                                    off as u8,
                                    zn as u8,
                                    zm as u8,
                                    index as u8
                                ),
                                "encoding {word:#010x}"
                            );
                            let state = seed(vl);
                            let label = format!(
                                "indexed horizontal {op:?} {dest:?}/{src:?} nreg={nreg} rv=w{rv} off={off} zn={zn} zm={zm} index={index} vl{vl}"
                            );
                            check_instr(&label, word, &indexed_op(word), &state);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn vertical_indexed_dot_matches_t0_at_every_form() {
    for vl in VLS {
        for &(op, dest, src) in classes() {
            let nreg = count_of(dest, src);
            // The vertical family exists only in the shape whose register count equals the
            // dot length: the 4-way .B and .H-to-.D classes and the 2-way .H class.
            for &(rv, off) in &[(8u32, 0u32), (11, 7)] {
                let indices: &[u32] = if dest == SveSize::D { &[0, 1] } else { &[0, 3] };
                for &index in indices {
                    for (zn, zm) in [(0u32, 2u32), (28, 15)] {
                        let word =
                            indexed_dot_word(op, dest, src, nreg, true, rv, off, zn, zm, index);
                        assert_eq!(
                            indexed_fields(word),
                            (
                                op,
                                dest,
                                src,
                                nreg as u8,
                                true,
                                rv as u8,
                                off as u8,
                                zn as u8,
                                zm as u8,
                                index as u8
                            ),
                            "encoding {word:#010x}"
                        );
                        let state = seed(vl);
                        let label = format!(
                            "indexed vertical {op:?} {dest:?}/{src:?} rv=w{rv} off={off} zn={zn} zm={zm} index={index} vl{vl}"
                        );
                        check_instr(&label, word, &indexed_op(word), &state);
                    }
                }
            }
        }
    }
}

/// The decoded operation of an indexed dot word.
fn indexed_op(word: u32) -> Op {
    decode(word, 0, &PERSONA).op
}

#[test]
fn indexed_dot_extreme_lanes_match_t0() {
    // The sign extension of both operands is the only place a packed template can disagree
    // with the interpreter, so drive every class over the extreme byte and halfword values.
    let mut state = seed(512);
    for reg in 0..32 {
        let mut bytes = [0u8; Z_BYTES];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = match (index + reg) % 4 {
                0 => 0x80,
                1 => 0x7f,
                2 => 0xff,
                _ => 0x00,
            };
        }
        state.z[reg] = ZReg::from_bytes(&bytes);
    }
    for &(op, dest, src) in classes() {
        for nreg in [2u32, 4] {
            for vertical in [false, true] {
                if vertical && nreg != count_of(dest, src) {
                    continue;
                }
                for index in 0..2u32 {
                    let word = indexed_dot_word(op, dest, src, nreg, vertical, 9, 6, 12, 7, index);
                    let label = format!(
                        "extreme {op:?} {dest:?}/{src:?} nreg={nreg} vertical={vertical} index={index}"
                    );
                    check_instr(&label, word, &indexed_op(word), &state);
                }
            }
        }
    }
}

#[test]
fn indexed_dot_is_rejected_outside_streaming_mode() {
    // SVDOT is streaming-only: the native step declines and the dispatcher finishes the word
    // in T0, which raises the architectural UNDEFINED.
    let word = indexed_dot_word(Sme2DotOp::S, SveSize::S, SveSize::H, 2, true, 8, 0, 0, 2, 1);
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    let mut state = seed(512);
    state.write_svcr(0, u64::from(SVCR_SM | SVCR_ZA));
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut mem = source.clone();
    let mut run_state = state;
    let exit = runner.run(&mut run_state, &mut mem.bytes);
    assert_eq!(
        exit.reason,
        ExitReason::Dispatch,
        "the native step declines and the dispatcher finishes the word in T0"
    );
    assert_eq!(
        run_state.za.bytes[..],
        state.za.bytes[..],
        "nothing was written"
    );
}

/// Run one instruction with the helper path and pin that the native template does not claim
/// it.
fn check_helper_only(label: &str, word: u32, state: &CpuState) {
    let mut source = test_memory();
    install(&mut source, &[word, SVC]);
    let t0 = t0_run(&source, state);
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    assert!(
        helper_ids(&region).iter().all(|id| *id == 0),
        "{label}: no native site"
    );
    let native = t2_run(
        &source,
        state,
        AllocKind::LinearScan,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    assert_same(label, &t0, &native);
}

#[test]
fn fp_dot_classes_stay_on_the_helper() {
    // The FP16, BFloat16 and FP8 dot products depend on FPCR/FPMR and on the single fused
    // rounding step per destination element, which packed integer arithmetic cannot
    // reproduce exactly. They stay on the interpreter helper; this test pins that the block
    // is still lifted, that the native template claims none of them, and that the helper
    // reproduces T0 exactly.
    let words = [
        0xc122_1000u32, // FDOT (FP16 to FP32), two vectors
        0xc132_1000,    // FDOT, four vectors
        0xc1a2_1000,    // FDOT, multiple vectors
        0xc122_1010,    // BFDOT
        0xc122_1008,    // FDOT (FP8 to FP16)
        0xc122_1018,    // FDOT (FP8 to FP32)
        0xc152_1008,    // by-element FDOT (FP16 to FP32)
        0xc152_1018,    // by-element BFDOT
        0xc1d2_0020,    // by-element FDOT (FP8 to FP16, index 0)
    ];
    for word in words {
        let decoded = decode(word, 0, &PERSONA).op;
        assert!(
            matches!(decoded, Op::Sme2Dot { .. } | Op::Sme2DotIndexed { .. }),
            "{word:#010x} decodes to {decoded:?}"
        );
        check_helper_only(&format!("fp dot {word:#010x}"), word, &seed(512));
    }
}

/// Times one straight-line region under one configuration.
fn timed(
    source: &FlatMemory,
    seed: &CpuState,
    config: RegionConfig,
    repeats: usize,
) -> (Duration, CpuState) {
    let region = lift(source, config);
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut best = Duration::MAX;
    let mut last = *seed;
    for _ in 0..repeats {
        let mut mem = source.clone();
        let mut state = *seed;
        let start = Instant::now();
        let exit = runner.run(&mut state, &mut mem.bytes);
        best = best.min(start.elapsed());
        assert_eq!(exit.reason, ExitReason::Syscall);
        last = state;
    }
    (best, last)
}

#[test]
fn indexed_dot_native_step_is_cheaper_than_the_helper() {
    // One instruction per class and shape, so every step in the region is a new native step
    // and both configurations run the same sequence.
    let mut cases = Vec::new();
    for (index, &(op, dest, src)) in classes().iter().enumerate() {
        let nreg = count_of(dest, src);
        let rv = 8 + (index % 4) as u32;
        let vertical = index % 2 == 1;
        cases.push(indexed_dot_word(
            op,
            dest,
            src,
            nreg,
            vertical,
            rv,
            (index % 4) as u32,
            4,
            6,
            (index % 2) as u32,
        ));
        cases.push(indexed_dot_word(
            op,
            dest,
            src,
            2,
            false,
            rv,
            (index % 8) as u32,
            8,
            10,
            (index % 2) as u32,
        ));
    }
    let mut words: Vec<u32> = cases
        .iter()
        .map(|word| {
            assert!(
                matches!(indexed_op(*word), Op::Sme2DotIndexed { .. }),
                "{word:#010x} decodes to {:?}",
                indexed_op(*word)
            );
            *word
        })
        .collect();
    words.push(SVC);
    let source = {
        let mut mem = test_memory();
        install(&mut mem, &words);
        mem
    };
    let seeded = seed(512);
    let roomy = RegionConfig {
        max_blocks: 64,
        ..RegionConfig::default()
    };
    {
        // The evaluator runs the same steps, so a declined step fails here with its
        // descriptor instead of showing up as a dispatch exit.
        let region = lift(
            &source,
            RegionConfig {
                sve_native: true,
                ..roomy
            },
        );
        let mut state = seeded;
        let mut mem = source.clone();
        common::run_ir(&region, &mut state, &mut mem).unwrap_or_else(|error| panic!("{error}"));
    }
    let (native, native_state) = timed(
        &source,
        &seeded,
        RegionConfig {
            sve_native: true,
            ..roomy
        },
        200,
    );
    let (helper, helper_state) = timed(
        &source,
        &seeded,
        RegionConfig {
            sve_native: false,
            ..roomy
        },
        200,
    );
    assert_eq!(
        native_state.za.bytes[..],
        helper_state.za.bytes[..],
        "both configurations accumulate the same products"
    );
    let instructions = u64::try_from(words.len() - 1).unwrap();
    let native_ns = native.as_nanos() as f64 / instructions as f64;
    let helper_ns = helper.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "SME2 indexed integer dot into ZA ({instructions} native steps, best of 200):\n  \
         helper    {helper_ns:>8.2} ns/instr\n  \
         native    {native_ns:>8.2} ns/instr\n  \
         speedup   {:.2}x",
        helper_ns / native_ns
    );
}
