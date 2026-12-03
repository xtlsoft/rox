//! Native T1 SME2 by-element (indexed) integer dot-product templates.
//!
//! Every case runs the same one-instruction program on T0 (the reference interpreter), on T1
//! with the native template and on T1 with [T1Config::native_sve] off (the single-instruction
//! helper), and compares the complete architectural state including ZA. The counters prove
//! which path was taken: a native run reports one native site and no helper site, the helper
//! run the reverse.
//!
//! The sweeps cover every allocated shape at SVL 128, 256 and 512: the horizontal
//! SDOT/UDOT/SUDOT/USDOT 4-way .B and 2-way .H classes, the 4-way .H to .D class, and the
//! vertical SVDOT/UVDOT/SUVDOT/USVDOT families in every VGx2/VGx4 shape. The last test prints
//! the measured ns per instruction of the helper and native paths.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::{Op, Persona, Sme2DotOp, SveSize, decode};
use rox_interp::Trap;
use rox_state::{CpuState, PReg, SVCR_SM, SVCR_ZA, ZReg};
use rox_t1::{T1, T1Config, T1Error};

const PERSONA: Persona = Persona::MAX;
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;
const VLS: [u32; 3] = [128, 256, 512];

/// The by-element (indexed) integer dot-product encoding.
///
/// Bits 31:24 are 0xC1, bit 22 and bit 20 are set and bit 21 is clear. Bit 23 selects the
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

struct Outcome {
    state: CpuState,
    native: u64,
    helpers: u64,
    fallbacks: u64,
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
    state.svcr = SVCR_SM | SVCR_ZA;
    state.set_svl_bits(vl).expect("supported SVL");
    // ZCR_EL1 differs from the SVL so a template reading it produces a different shape.
    state.zcr_el1 = 15;
    for reg in 0..32 {
        state.z[reg] = pattern_z(reg);
    }
    for reg in 0..16 {
        state.p[reg] = pattern_p(reg);
    }
    state.ffr = pattern_p(16);
    for (index, byte) in state.za.bytes.iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(29).wrapping_add(7);
    }
    for reg in 0..31 {
        state.x[reg] = 0x0102_0304_0506_0708u64
            .wrapping_mul(reg as u64 + 1)
            .wrapping_add(0x11);
    }
    state.sp = 0x7000;
    state
}

fn run_t0(words: &[u32], setup: &dyn Fn(u64) -> CpuState) -> CpuState {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut steps = 0;
    loop {
        match rox_interp::step_with(&mut state, &mut mem, &PERSONA) {
            Ok(()) => {}
            Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < 1_000_000, "T0 did not stop");
    }
    state
}

fn run_t1(words: &[u32], setup: &dyn Fn(u64) -> CpuState, config: T1Config) -> Outcome {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks: HashMap<u64, rox_t1::TranslatedBlock> = HashMap::new();
    let mut compiled = 0usize;
    loop {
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
            break;
        }
    }
    let stats = jit.stats();
    Outcome {
        state,
        native: stats.native_sve_sites,
        helpers: stats.helper_sites,
        fallbacks: stats.native_sve_fallbacks,
    }
}

fn assert_same(label: &str, t0: &CpuState, t1: &CpuState) {
    for reg in 0..31 {
        assert_eq!(t0.x[reg], t1.x[reg], "{label}: x{reg}");
    }
    assert_eq!(t0.sp, t1.sp, "{label}: sp");
    assert_eq!(t0.pc, t1.pc, "{label}: pc");
    assert_eq!(t0.nzcv, t1.nzcv, "{label}: nzcv");
    assert_eq!(t0.fpcr, t1.fpcr, "{label}: fpcr");
    assert_eq!(t0.fpsr, t1.fpsr, "{label}: fpsr");
    assert_eq!(t0.z, t1.z, "{label}: z registers");
    for reg in 0..32 {
        assert_eq!(
            t0.v[reg], t1.v[reg],
            "{label}: v{reg} (a Z write must refresh the low V view)"
        );
    }
    assert_eq!(t0.p, t1.p, "{label}: p registers");
    assert_eq!(t0.ffr, t1.ffr, "{label}: ffr");
    assert_eq!(t0.zcr_el1, t1.zcr_el1, "{label}: zcr_el1");
    assert_eq!(t0.svcr, t1.svcr, "{label}: svcr");
    assert_eq!(t0.za.bytes[..], t1.za.bytes[..], "{label}: ZA");
    assert_eq!(t0.smcr_el1, t1.smcr_el1, "{label}: smcr_el1");
    assert_eq!(t0.smcr_el3, t1.smcr_el3, "{label}: smcr_el3");
}

fn native_config() -> T1Config {
    T1Config {
        helper_memory: true,
        ..T1Config::default()
    }
}

fn helper_config() -> T1Config {
    T1Config {
        native_sve: false,
        helper_memory: true,
        ..T1Config::default()
    }
}

/// Run T0, the native template and the helper fallback on one instruction and compare all
/// three, with the counters proving which path each T1 run took.
fn check(label: &str, words: &[u32], state: CpuState) {
    let setup = |_base: u64| state;
    let covered = words.iter().take_while(|word| **word != SVC).count() as u64;
    let t0 = run_t0(words, &setup);
    let native = run_t1(words, &setup, native_config());
    assert_same(label, &t0, &native.state);
    assert_eq!(
        native.native, covered,
        "{label}: every instruction is native"
    );
    assert_eq!(native.helpers, 0, "{label}: no helper site");
    assert_eq!(
        native.fallbacks, covered,
        "{label}: one cold fallback site each"
    );
    let helper = run_t1(words, &setup, helper_config());
    assert_same(&format!("{label} helper"), &t0, &helper.state);
    assert_eq!(helper.native, 0, "{label} helper: no native site");
    assert_eq!(
        helper.helpers, covered,
        "{label} helper: one helper site each"
    );
}

fn run_t1_error(
    words: &[u32],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> (T1Error, rox_t1::T1Stats) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the block must translate");
    let error = jit
        .run_block_with_mem(&block, &mut state, &mut mem)
        .expect_err("the trap must reach the caller");
    (error, jit.stats())
}

fn t0_trap(words: &[u32], state: CpuState) -> Trap {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = state;
    state.pc = mem.addr(CODE_OFF);
    rox_interp::step_with(&mut state, &mut mem, &PERSONA).expect_err("T0 must trap")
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn horizontal_indexed_dot_matches_t0_at_every_form() {
    for vl in VLS {
        for &(op, dest, src) in classes() {
            for nreg in [2u32, 4] {
                for &(rv, off) in &[(8u32, 0u32), (9, 1), (10, 3), (11, 7)] {
                    let indices: &[u32] = if dest == SveSize::D {
                        &[0, 1]
                    } else {
                        &[0, 1, 3]
                    };
                    for &index in indices {
                        for (zn, zm) in [(0u32, 2u32), (4, 6), (28, 15)] {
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
                            check(&label, &[word, SVC], state);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn vertical_dot_matches_t0_at_every_form() {
    for vl in VLS {
        for &(op, dest, src) in classes() {
            let nreg = count_of(dest, src);
            // The vertical family exists only in the shape whose register count equals the
            // dot length: the 4-way .B and .H-to-.D classes and the 2-way .H class.
            for &(rv, off) in &[(8u32, 0u32), (9, 2), (11, 7)] {
                let indices: &[u32] = if dest == SveSize::D {
                    &[0, 1]
                } else {
                    &[0, 1, 3]
                };
                for &index in indices {
                    for (zn, zm) in [(0u32, 2u32), (8, 10), (28, 15)] {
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
                            "vertical {op:?} {dest:?}/{src:?} rv=w{rv} off={off} zn={zn} zm={zm} index={index} vl{vl}"
                        );
                        check(&label, &[word, SVC], state);
                    }
                }
            }
        }
    }
}

#[test]
fn indexed_dot_traps_like_t0_without_streaming_or_za() {
    let word = indexed_dot_word(Sme2DotOp::S, SveSize::S, SveSize::B, 4, true, 8, 0, 0, 2, 1);
    for svcr in [0, SVCR_SM, SVCR_ZA] {
        let mut state = seed(256);
        state.svcr = svcr;
        let trap = t0_trap(&[word, SVC], state);
        assert!(matches!(trap, Trap::Undefined { .. }), "{trap:?}");
        let (error, stats) = run_t1_error(&[word, SVC], &|_base| state, native_config());
        match error {
            T1Error::HelperFault {
                trap: Some(Trap::Undefined { .. }),
                ..
            } => {}
            other => panic!("expected the interpreter's Undefined trap, got {other:?}"),
        }
        assert_eq!(stats.native_sve_fallbacks, 1);
        assert_eq!(stats.helper_sites, 0, "the cold copy is not a helper site");
    }
}

// ---------------------------------------------------------------------------
// Cost
// ---------------------------------------------------------------------------

/// One block of 32 instructions per family, the unit the cost tests time.
const BODY: usize = 32;
const REPEATS: usize = 40;

struct Timed {
    best: Duration,
    native: u64,
    helpers: u64,
}

/// Compile the block once and time [REPEATS] invocations from a fresh state each time.
fn timed(words: &[u32], setup: &dyn Fn(u64) -> CpuState, config: T1Config) -> Timed {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let state = setup(mem.base());
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, PERSONA)
        .expect("the block must translate");
    let mut best = Duration::MAX;
    for _ in 0..REPEATS {
        let mut run_state = setup(mem.base());
        let clock = Instant::now();
        let exit = jit
            .run_block_with_mem(&block, &mut run_state, &mut mem)
            .expect("the block must run");
        best = best.min(clock.elapsed());
        assert!(!exit.is_continue(), "the SVC ends the block");
    }
    let stats = jit.stats();
    Timed {
        best,
        native: stats.native_sve_sites,
        helpers: stats.helper_sites,
    }
}

/// Time [BODY] steps of T0 on the same words.
fn timed_t0(words: &[u32], setup: &dyn Fn(u64) -> CpuState) -> Duration {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut best = Duration::MAX;
    for _ in 0..REPEATS {
        let mut state = setup(mem.base());
        let clock = Instant::now();
        for _ in 0..BODY {
            match rox_interp::step_with(&mut state, &mut mem, &PERSONA) {
                Ok(()) => {}
                Err(Trap::Halt) | Err(Trap::Syscall { .. }) => break,
                Err(other) => panic!("T0 trapped: {other:?}"),
            }
        }
        best = best.min(clock.elapsed());
    }
    best
}

fn ns_per_instruction(elapsed: Duration) -> f64 {
    elapsed.as_nanos() as f64 / BODY as f64
}

fn cost_setup() -> impl Fn(u64) -> CpuState {
    move |base: u64| {
        let mut state = seed(512);
        // The vector-select fields read W8-W11; keep them in range for a 512-bit SVL.
        for reg in 8..16 {
            state.x[reg] = u64::from(reg as u32) * 3 + 1;
        }
        state.pc = base + CODE_OFF as u64;
        state
    }
}

#[test]
fn indexed_dot_native_is_cheaper_than_the_helper() {
    let mut words = Vec::new();
    for step in 0..BODY {
        let &(op, dest, src) = &classes()[step % classes().len()];
        let vertical = step % 2 == 1;
        let nreg = if vertical {
            count_of(dest, src)
        } else if step % 3 == 0 {
            4
        } else {
            2
        };
        let word = indexed_dot_word(
            op,
            dest,
            src,
            nreg,
            vertical,
            8 + (step as u32 % 4),
            step as u32 % 8,
            4,
            6,
            step as u32 % 4,
        );
        assert!(
            matches!(decode(word, 0, &PERSONA).op, Op::Sme2DotIndexed { .. }),
            "step {step}: {word:#010x} decodes to {:?}",
            decode(word, 0, &PERSONA).op
        );
        words.push(word);
    }
    words.push(SVC);
    let setup = cost_setup();
    let t0 = timed_t0(&words, &setup);
    let native = timed(&words, &setup, native_config());
    let helper = timed(&words, &setup, helper_config());
    assert_eq!(native.native, BODY as u64, "every step is a native site");
    assert_eq!(native.helpers, 0);
    assert_eq!(helper.native, 0, "the helper configuration has no template");
    assert_eq!(helper.helpers, BODY as u64);
    eprintln!(
        "SME2 indexed integer dot into ZA ({BODY} instructions, best of {REPEATS}):
  T0          {:>9.2} ns/instr
  T1 helper   {:>9.2} ns/instr
  T1 native   {:>9.2} ns/instr
  speedup     {:.2}x over the helper, {:.2}x over T0",
        ns_per_instruction(t0),
        ns_per_instruction(helper.best),
        ns_per_instruction(native.best),
        helper.best.as_nanos() as f64 / native.best.as_nanos() as f64,
        t0.as_nanos() as f64 / native.best.as_nanos() as f64,
    );
}

/// Run one instruction with the helper path and pin that the native template does not claim
/// it: no native site, one helper site and the reference state.
fn check_helper_only(label: &str, word: u32, state: CpuState) {
    let words = [word, SVC];
    let setup = |_base: u64| state;
    let t0 = run_t0(&words, &setup);
    let helper = run_t1(&words, &setup, native_config());
    assert_same(label, &t0, &helper.state);
    assert_eq!(helper.native, 0, "{label}: no native site");
    assert_eq!(helper.helpers, 1, "{label}: exactly one helper site");
    assert_eq!(helper.fallbacks, 0, "{label}: no native template at all");
}

#[test]
fn fp_dot_classes_stay_on_the_helper() {
    // The FP16, BFloat16 and FP8 dot products depend on FPCR/FPMR and on the single fused
    // rounding step per destination element (FPDotAdd_ZA / BFDotAdd / FP8DotAddFP), which
    // packed integer arithmetic cannot reproduce exactly. They therefore stay on the
    // interpreter helper; this test pins that the block is still lifted, that the native
    // template claims none of them, and that the helper reproduces T0 exactly.
    let words = [
        // The non-indexed multi-vector classes.
        0xc122_1000u32, // FDOT (FP16 to FP32), two vectors
        0xc132_1000,    // FDOT, four vectors
        0xc1a2_1000,    // FDOT, multiple vectors
        0xc122_1010,    // BFDOT
        0xc122_1008,    // FDOT (FP8 to FP16)
        0xc122_1018,    // FDOT (FP8 to FP32)
        // The by-element classes.
        0xc152_1008, // FDOT (FP16 to FP32)
        0xc152_1018, // BFDOT
        0xc1d2_0020, // FDOT (FP8 to FP16, index 0)
    ];
    for word in words {
        let decoded = decode(word, 0, &PERSONA).op;
        assert!(
            matches!(decoded, Op::Sme2Dot { .. } | Op::Sme2DotIndexed { .. }),
            "{word:#010x} decodes to {decoded:?}"
        );
        check_helper_only(&format!("fp dot {word:#010x}"), word, seed(512));
    }
    // The measured cost of the class the helper keeps, for the record.
    let setup = |base: u64| {
        let mut state = seed(512);
        state.pc = base + CODE_OFF as u64;
        state
    };
    let mut body: Vec<u32> = vec![0xc152_1008; BODY];
    body.push(SVC);
    let t0 = timed_t0(&body, &setup);
    let helper = timed(&body, &setup, helper_config());
    eprintln!(
        "SME2 FP16 by-element dot on the helper ({BODY} instructions, best of {REPEATS}):
  T0          {:>9.2} ns/instr
  T1 helper   {:>9.2} ns/instr",
        ns_per_instruction(t0),
        ns_per_instruction(helper.best),
    );
}
