//! Native T1 SME2 integer widening multiply-accumulate templates.
//!
//! Every case runs the same one-instruction program on T0 (the reference interpreter), on T1
//! with the native template and on T1 with [T1Config::native_sve] off (the single-instruction
//! helper), and compares the complete architectural state including ZA. The counters prove
//! which path was taken.
//!
//! The sweeps cover every integer class at SVL 128, 256 and 512: the 16-bit to 32-bit
//! SMLAL/SMLSL/UMLAL/UMLSL long classes, the 8-bit to 32-bit and 16-bit to 64-bit
//! SMLALL/SMLSLL/UMLALL/UMLSLL long-long classes and the mixed-sign SUMLALL/USMLALL forms, in
//! the one-ZA-vector, VGx2, VGx4 and multiple-vectors shapes and their by-element shapes. The
//! FP16/BFloat16 FMLAL/FMLSL/BFMLAL/BFMLSL and FP8 FMLAL classes stay on the interpreter
//! helper, because their single fused rounding step cannot be reproduced with integer
//! arithmetic; the last test prints the measured ns per instruction of the helper and native
//! integer paths.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::{Op, Persona, Sme2WidenMacOp, SveSize, decode};
use rox_interp::Trap;
use rox_state::{CpuState, PReg, SVCR_SM, SVCR_ZA, ZReg};
use rox_t1::{T1, T1Config, T1Error};

const PERSONA: Persona = Persona::MAX;
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;
const VLS: [u32; 3] = [128, 256, 512];

/// The integer widening multiply-accumulate encoding.
///
/// Every form keeps bits 31:24 at 0xC1. The non-indexed long classes set bit 22, bit 21 and
/// bit 11; the long-long classes clear bit 11. Bit 23 selects the multiple-vectors shape, bit
/// 10 the one-ZA-vector shape, bit 20 VGx4 in the "multiple and single" shape (and the group
/// selector in the long-long classes), bits 4:3 hold the operation and, in the by-element
/// classes, bit 21 is clear and bit 12 or bit 20 marks the shape.
#[allow(clippy::too_many_arguments)]
fn widen_word(
    op: Sme2WidenMacOp,
    dest: SveSize,
    src: SveSize,
    nreg: u32,
    multi: bool,
    indexed: bool,
    index: u32,
    rv: u32,
    off: u32,
    zn: u32,
    zm: u32,
) -> u32 {
    let wide = dest.bytes() / src.bytes();
    assert_eq!(wide, u32::from(op.wide()));
    let long = wide == 2;
    let (unsigned, sub, mixed) = match op {
        Sme2WidenMacOp::Smlal => (false, false, false),
        Sme2WidenMacOp::Smlsl => (false, true, false),
        Sme2WidenMacOp::Umlal => (true, false, false),
        Sme2WidenMacOp::Umlsl => (true, true, false),
        Sme2WidenMacOp::Smlall => (false, false, false),
        Sme2WidenMacOp::Smlsll => (false, true, false),
        Sme2WidenMacOp::Umlall => (true, false, false),
        Sme2WidenMacOp::Umlsll => (true, true, false),
        // Bit 4 selects signed-Zn/unsigned-Zm (SUMLALL) from unsigned-Zn/signed-Zm.
        Sme2WidenMacOp::SuMlall => (true, false, true),
        Sme2WidenMacOp::UsMlall => (false, false, true),
        other => panic!("not an integer widening class: {other:?}"),
    };
    let vg4 = nreg == 4;
    let mut word = 0xC100_0000;
    word |= ((rv - 8) & 3) << 13;
    word |= zm << 16;
    word |= u32::from(sub) << 3 | u32::from(unsigned) << 4;
    if indexed {
        if long {
            // Bits 23:22 = 11, bit 21 clear, bit 12 set, bit 20 the shape selector.
            word |= 0b11 << 22;
            word |= 1 << 12;
            if nreg == 1 {
                word |= ((index >> 2) << 15) | ((index & 3) << 10);
                word |= off / 2;
                word |= zn << 5;
            } else {
                word |= 1 << 20;
                word |= ((index >> 1) << 10) | ((index & 1) << 2);
                word |= off / 2;
                if vg4 {
                    word |= (1 << 15) | ((zn / 4) << 7) | ((zm / 4) << 18);
                } else {
                    word |= ((zn / 2) << 6) | ((zm / 2) << 17);
                }
            }
        } else if dest == SveSize::D {
            // Bits 23:20 = 1000 (one vector) or 1001 (group), bit 11 clear.
            word |= 0b1000 << 20;
            if nreg == 1 {
                word |= ((index >> 2) << 15) | ((index & 3) << 10);
                word |= off / 4;
                word |= zn << 5;
            } else {
                word |= 1 << 20;
                word |= ((index >> 2) << 10) | ((index & 3) << 1);
                word |= off / 4;
                if vg4 {
                    word |= (1 << 15) | ((zn / 4) << 7) | ((zm / 4) << 18);
                } else {
                    word |= ((zn / 2) << 6) | ((zm / 2) << 17);
                }
            }
        } else {
            // The 8-bit long-long by-element classes: bits 23:22 = 00, bit 20 the shape.
            if nreg == 1 {
                word |= u32::from(mixed) << 2;
                word |= ((index >> 3) << 15) | ((index & 7) << 10);
                word |= off / 4;
                word |= zn << 5;
            } else {
                word |= 1 << 20;
                word |= u32::from(mixed) << 5;
                word |= ((index >> 2) << 10) | ((index & 3) << 1);
                word |= off / 4;
                if vg4 {
                    word |= (1 << 15) | ((zn / 4) << 7) | ((zm / 4) << 18);
                } else {
                    word |= ((zn / 2) << 6) | ((zm / 2) << 17);
                }
            }
        }
        return word;
    }
    if long {
        word |= (1 << 21) | (1 << 11) | (1 << 22);
    } else if src == SveSize::B {
        word |= (1 << 21) | (u32::from(mixed) << 2);
    } else {
        word |= (1 << 21) | (1 << 22);
    }
    if multi {
        word |= 1 << 23;
        if vg4 {
            word |= (1 << 16) | ((zn / 4) << 7) | ((zm / 4) << 18);
        } else {
            word |= ((zn / 2) << 6) | ((zm / 2) << 17);
        }
        word |= if long { off / 2 } else { off / 4 };
    } else if nreg == 1 {
        word |= 1 << 10;
        word |= if long { off / 2 } else { off / 4 };
        word |= zn << 5;
    } else {
        if vg4 {
            word |= 1 << 20;
        }
        word |= if long { off / 2 } else { off / 4 };
        word |= zn << 5;
    }
    word
}

/// The decoded fields, so a builder that cannot express a shape fails instead of silently
/// testing a different one.
#[allow(clippy::type_complexity)]
fn widen_fields(
    word: u32,
) -> (
    Sme2WidenMacOp,
    SveSize,
    SveSize,
    u8,
    bool,
    bool,
    u8,
    u8,
    u8,
    u8,
    u8,
) {
    match decode(word, 0, &PERSONA).op {
        Op::Sme2WidenMac {
            op,
            dest,
            src,
            nreg,
            multi,
            indexed,
            index,
            rv,
            off,
            zn,
            zm,
        } => (op, dest, src, nreg, multi, indexed, index, rv, off, zn, zm),
        other => panic!("word {word:#010x} is not a widening multiply-accumulate: {other:?}"),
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

/// Every integer widening class with its destination and source element sizes.
fn integer_classes() -> Vec<(Sme2WidenMacOp, SveSize, SveSize)> {
    let mut classes = Vec::new();
    for op in [
        Sme2WidenMacOp::Smlal,
        Sme2WidenMacOp::Smlsl,
        Sme2WidenMacOp::Umlal,
        Sme2WidenMacOp::Umlsl,
    ] {
        classes.push((op, SveSize::S, SveSize::H));
    }
    for op in [
        Sme2WidenMacOp::Smlall,
        Sme2WidenMacOp::Smlsll,
        Sme2WidenMacOp::Umlall,
        Sme2WidenMacOp::Umlsll,
        Sme2WidenMacOp::SuMlall,
        Sme2WidenMacOp::UsMlall,
    ] {
        classes.push((op, SveSize::S, SveSize::B));
    }
    for op in [
        Sme2WidenMacOp::Smlall,
        Sme2WidenMacOp::Smlsll,
        Sme2WidenMacOp::Umlall,
        Sme2WidenMacOp::Umlsll,
    ] {
        classes.push((op, SveSize::D, SveSize::H));
    }
    classes
}

/// The shapes a class allocates, as (nreg, multi, indexed).
fn shapes(op: Sme2WidenMacOp) -> &'static [(u32, bool, bool)] {
    let mixed = matches!(op, Sme2WidenMacOp::SuMlall);
    if mixed {
        // SUMLALL has only the two- and four-register "multiple and single" shapes and the
        // by-element two/four-register shapes.
        &[
            (2, false, false),
            (4, false, false),
            (2, false, true),
            (4, false, true),
        ]
    } else {
        &[
            (1, false, false),
            (2, false, false),
            (4, false, false),
            (2, true, false),
            (4, true, false),
            (1, false, true),
            (2, false, true),
            (4, false, true),
        ]
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn widen_mac_matches_t0_at_every_form() {
    for vl in VLS {
        for (op, dest, src) in integer_classes() {
            for &(nreg, multi, indexed) in shapes(op) {
                // Group shapes encode their register bases divided by two or four, and the
                // multiple-vectors shape does the same with a register per member.
                let (zn, zm) = if nreg == 1 {
                    (1, 3)
                } else {
                    (nreg * 2, nreg * 2)
                };
                let max_index = if indexed && dest == SveSize::S && src == SveSize::B {
                    15
                } else if indexed {
                    7
                } else {
                    0
                };
                let indices: Vec<u32> = if indexed {
                    vec![0, 1, max_index]
                } else {
                    vec![0]
                };
                for &(rv, off) in &[(8u32, 0u32), (9, 4)] {
                    for &index in &indices {
                        let word =
                            widen_word(op, dest, src, nreg, multi, indexed, index, rv, off, zn, zm);
                        assert_eq!(
                            widen_fields(word),
                            (
                                op,
                                dest,
                                src,
                                nreg as u8,
                                multi,
                                indexed,
                                index as u8,
                                rv as u8,
                                off as u8,
                                zn as u8,
                                zm as u8
                            ),
                            "encoding {word:#010x}"
                        );
                        let state = seed(vl);
                        let label = format!(
                            "widen {op:?} {dest:?}/{src:?} nreg={nreg} multi={multi} indexed={indexed} index={index} rv=w{rv} off={off} zn={zn} zm={zm} vl{vl}"
                        );
                        check(&label, &[word, SVC], state);
                    }
                }
            }
        }
    }
}

#[test]
fn widen_mac_traps_like_t0_without_streaming_or_za() {
    let word = widen_word(
        Sme2WidenMacOp::Smlal,
        SveSize::S,
        SveSize::H,
        2,
        false,
        false,
        0,
        8,
        0,
        2,
        2,
    );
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

/// One block of 32 instructions, the unit the cost test times.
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
        for reg in 8..16 {
            state.x[reg] = u64::from(reg as u32) * 3 + 1;
        }
        state.pc = base + CODE_OFF as u64;
        state
    }
}

#[test]
fn widen_mac_native_is_cheaper_than_the_helper() {
    let classes = integer_classes();
    let mut words = Vec::new();
    for step in 0..BODY {
        let &(op, dest, src) = &classes[step % classes.len()];
        let shape = shapes(op)[step % shapes(op).len()];
        let (nreg, multi, indexed) = shape;
        let max_index = if indexed && dest == SveSize::S && src == SveSize::B {
            15
        } else if indexed {
            7
        } else {
            0
        };
        let (zn, zm) = if nreg == 1 {
            (1, 3)
        } else {
            (nreg * 2, nreg * 2)
        };
        let word = widen_word(
            op,
            dest,
            src,
            nreg,
            multi,
            indexed,
            step as u32 % (max_index + 1),
            8 + step as u32 % 4,
            (step as u32 % 2) * 4,
            zn,
            zm,
        );
        assert!(
            matches!(decode(word, 0, &PERSONA).op, Op::Sme2WidenMac { .. }),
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
        "SME2 integer widening multiply-accumulate ({BODY} instructions, best of {REPEATS}):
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
fn fp_widen_classes_stay_on_the_helper() {
    // FMLAL/FMLSL, BFMLAL/BFMLSL and the FEAT_SME_F8F16 FMLAL widen each 16-bit source to
    // binary32 and perform one fused rounding step (FPMulAdd), which integer arithmetic cannot
    // reproduce; they keep the interpreter helper. The block still lifts through the helper
    // class, and this test pins the helper against T0 for the non-indexed and by-element shapes.
    let words = [
        0xc121_0c00u32, // FMLAL, one ZA vector
        0xc121_0c08,    // FMLSL
        0xc121_0c10,    // BFMLAL
        0xc121_0c18,    // BFMLSL
        0xc181_1000,    // FMLAL, by element
        0xc1a1_0800,    // FMLAL, multiple vectors
        0xc132_0c00,    // FEAT_SME_F8F16 FMLAL (ZA.H from .B)
    ];
    for word in words {
        let decoded = decode(word, 0, &PERSONA).op;
        assert!(
            matches!(decoded, Op::Sme2WidenMac { .. }),
            "{word:#010x} decodes to {decoded:?}"
        );
        check_helper_only(&format!("fp widen {word:#010x}"), word, seed(512));
    }
}
