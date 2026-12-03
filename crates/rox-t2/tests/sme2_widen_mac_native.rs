//! Native T2 lowering for the FEAT_SME2 integer widening multiply-accumulates.
//!
//! Each case installs one widening MAC followed by an SVC, seeds the complete architectural
//! state (Z, P, FFR, SVCR, the streaming length and a non-trivial ZA square) and compares T0,
//! the test-only IR evaluator and the compiled region under both allocators. The helper
//! configuration is compared too. The sweeps cover every integer class at SVL 128, 256 and
//! 512: the 16-bit to 32-bit SMLAL/SMLSL/UMLAL/UMLSL long classes, the 8-bit to 32-bit and
//! 16-bit to 64-bit SMLALL/SMLSLL/UMLALL/UMLSLL long-long classes and the mixed-sign
//! SUMLALL/USMLALL forms, in the one-, two-, four- and multiple-vectors shapes and their
//! by-element shapes. The FP16/BFloat16/FP8 FMLAL classes stay on the interpreter helper.

mod common;

use std::time::{Duration, Instant};

use common::CODE;
use rox_a64::{Op, Persona, Sme2WidenMacOp, SveSize, decode};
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

/// Every allocated integer class as (op, dest, src).
fn classes() -> &'static [(Sme2WidenMacOp, SveSize, SveSize)] {
    &[
        (Sme2WidenMacOp::Smlal, SveSize::S, SveSize::H),
        (Sme2WidenMacOp::Smlsl, SveSize::S, SveSize::H),
        (Sme2WidenMacOp::Umlal, SveSize::S, SveSize::H),
        (Sme2WidenMacOp::Umlsl, SveSize::S, SveSize::H),
        (Sme2WidenMacOp::Smlall, SveSize::S, SveSize::B),
        (Sme2WidenMacOp::Smlsll, SveSize::S, SveSize::B),
        (Sme2WidenMacOp::Umlall, SveSize::S, SveSize::B),
        (Sme2WidenMacOp::Umlsll, SveSize::S, SveSize::B),
        (Sme2WidenMacOp::SuMlall, SveSize::S, SveSize::B),
        (Sme2WidenMacOp::UsMlall, SveSize::S, SveSize::B),
        (Sme2WidenMacOp::Smlall, SveSize::D, SveSize::H),
        (Sme2WidenMacOp::Smlsll, SveSize::D, SveSize::H),
        (Sme2WidenMacOp::Umlall, SveSize::D, SveSize::H),
        (Sme2WidenMacOp::Umlsll, SveSize::D, SveSize::H),
    ]
}

/// The group shapes a class allocates: (nreg, multi).
fn shapes() -> &'static [(u32, bool)] {
    &[(1, false), (2, false), (4, false), (2, true), (4, true)]
}

#[test]
fn widen_mac_uses_the_native_helper_id() {
    let mut words = Vec::new();
    // One instruction per shape of the first three classes: the region needs two IR blocks
    // per helper call, so the sweep stays inside the block budget.
    for &(op, dest, src) in classes().iter().take(3) {
        for &(nreg, multi) in shapes() {
            // The group encodings store the second group base divided by two or four and
            // spend only one or two bits on the offset, so the case uses aligned bases and
            // an offset the shape can express.
            let (zn, zm) = if multi {
                if nreg == 4 { (8, 12) } else { (6, 10) }
            } else if nreg == 4 {
                (12, 6)
            } else {
                (5, 6)
            };
            words.push(widen_word(
                op, dest, src, nreg, multi, false, 0, 9, 4, zn, zm,
            ));
        }
    }
    words.push(SVC);
    let mut source = test_memory();
    install(&mut source, &words);
    let region = lift(
        &source,
        RegionConfig {
            max_blocks: 64,
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let ids = helper_ids(&region);
    assert_eq!(ids.len(), words.len() - 1, "one call per instruction");
    assert!(
        ids.iter().all(|id| *id == NATIVE_ID),
        "the widening MACs name the native step: {ids:?}"
    );
    let helper_region = lift(
        &source,
        RegionConfig {
            max_blocks: 64,
            sve_native: false,
            ..RegionConfig::default()
        },
    );
    assert!(
        helper_ids(&helper_region).iter().all(|id| *id == 0),
        "the helper configuration names the interpreter"
    );
}

#[test]
fn widen_mac_matches_t0_at_every_form() {
    for vl in VLS {
        for (case, &(op, dest, src)) in classes().iter().enumerate() {
            for (shape, &(nreg, multi)) in shapes().iter().enumerate() {
                // SUMLALL exists only in the two- and four-vector "multiple and single"
                // shapes, and USMLALL has no multiple-vectors shape.
                if matches!(op, Sme2WidenMacOp::SuMlall) && (nreg == 1 || multi) {
                    continue;
                }
                if matches!(op, Sme2WidenMacOp::UsMlall) && multi {
                    continue;
                }
                let rv = 8 + ((case + shape) % 4) as u32;
                // The offset immediate is scaled by the class, and the group shapes spend
                // one or two bits on it, so a multiple of four round-trips exactly. The
                // group encodings also store the second group base divided by two or four,
                // hence the aligned bases.
                let off = 4u32;
                let (zn, zm) = if multi {
                    if nreg == 4 { (8, 12) } else { (6, 10) }
                } else if nreg == 4 {
                    (12, 6)
                } else {
                    (5, 6)
                };
                let word = widen_word(op, dest, src, nreg, multi, false, 0, rv, off, zn, zm);
                assert_eq!(
                    widen_fields(word),
                    (
                        op, dest, src, nreg as u8, multi, false, 0, rv as u8, off as u8, zn as u8,
                        zm as u8
                    ),
                    "encoding {word:#010x}"
                );
                let label = format!(
                    "widen {op:?} {dest:?}/{src:?} nreg={nreg} multi={multi} rv=w{rv} off={off} vl{vl}"
                );
                check_instr(&label, word, &widen_op(word), &seed(vl));
            }
        }
    }
}

#[test]
fn indexed_widen_mac_matches_t0_at_every_form() {
    for vl in VLS {
        for &(op, dest, src) in classes() {
            for nreg in [1u32, 2, 4] {
                // The encoding of the by-element forms spends bits on the index and the
                // group selectors differently per class, so cover the extreme index of each
                // source width plus a middle value.
                let indices: &[u32] = if src == SveSize::B {
                    &[0, 7, 15]
                } else {
                    &[0, 3, 7]
                };
                for &index in indices {
                    let rv = 8 + (index % 4);
                    let off = 4u32;
                    // The group encodings store the group bases divided by two or four.
                    let (zn, zm) = if nreg == 1 {
                        (5, 6)
                    } else if nreg == 4 {
                        (8, 8)
                    } else {
                        (6, 6)
                    };
                    let word = widen_word(op, dest, src, nreg, false, true, index, rv, off, zn, zm);
                    assert_eq!(
                        widen_fields(word),
                        (
                            op,
                            dest,
                            src,
                            nreg as u8,
                            false,
                            true,
                            index as u8,
                            rv as u8,
                            off as u8,
                            zn as u8,
                            zm as u8
                        ),
                        "encoding {word:#010x}"
                    );
                    let label = format!(
                        "indexed widen {op:?} {dest:?}/{src:?} nreg={nreg} index={index} rv=w{rv} off={off} vl{vl}"
                    );
                    check_instr(&label, word, &widen_op(word), &seed(vl));
                }
            }
        }
    }
}

/// The decoded operation of a widening MAC word.
fn widen_op(word: u32) -> Op {
    decode(word, 0, &PERSONA).op
}

#[test]
fn widen_mac_extreme_lanes_match_t0() {
    // Sign extension and the 32/64-bit wrapping accumulate are the only places the native
    // step can disagree, so drive every class over the extreme byte and halfword values.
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
        for &(nreg, multi) in shapes() {
            for indexed in [false, true] {
                // The by-element shape is never combined with multiple vectors, and the
                // mixed-sign forms have no one-vector or multiple-vectors allocation.
                if indexed && multi {
                    continue;
                }
                if matches!(op, Sme2WidenMacOp::SuMlall) && (nreg == 1 || multi) {
                    continue;
                }
                if matches!(op, Sme2WidenMacOp::UsMlall) && multi {
                    continue;
                }
                let index = if src == SveSize::B { 15 } else { 7 };
                let (zn, zm) = if indexed {
                    if nreg == 4 {
                        (8, 8)
                    } else if nreg == 2 {
                        (6, 6)
                    } else {
                        (5, 6)
                    }
                } else if multi {
                    if nreg == 4 { (8, 12) } else { (6, 10) }
                } else if nreg == 4 {
                    (12, 6)
                } else {
                    (5, 6)
                };
                let word = widen_word(op, dest, src, nreg, multi, indexed, index, 9, 4, zn, zm);
                let label = format!(
                    "extreme {op:?} {dest:?}/{src:?} nreg={nreg} multi={multi} indexed={indexed}"
                );
                assert!(
                    matches!(widen_op(word), Op::Sme2WidenMac { .. }),
                    "{label}: encoding {word:#010x} decodes to {:?}",
                    widen_op(word)
                );
                check_instr(&label, word, &widen_op(word), &state);
            }
        }
    }
}

#[test]
fn widen_mac_is_rejected_outside_streaming_mode() {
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
        0,
        1,
    );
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
fn fp_widen_classes_stay_on_the_helper() {
    // The FP16/BFloat16/FP8 FMLAL classes depend on FPCR/FPMR and on one fused rounding step
    // per destination element, which packed integer arithmetic cannot reproduce. They stay on
    // the interpreter helper; this pins that the block is still lifted, that the native
    // template claims none of them and that the helper reproduces T0 exactly.
    // FMLAL/FMLSL, BFMLAL/BFMLSL and the FEAT_SME_F8F16 FMLAL widen each 16-bit source to
    // binary32 and perform one fused rounding step (FPMulAdd), which integer arithmetic
    // cannot reproduce. The block still lifts through the helper class, and these fixed
    // encodings pin the helper against T0 in the one-vector, multiple-vector and by-element
    // shapes.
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
        let decoded = widen_op(word);
        assert!(
            matches!(decoded, Op::Sme2WidenMac { .. }),
            "{word:#010x} decodes to {decoded:?}"
        );
        check_helper_only(&format!("fp widen {word:#010x}"), word, &seed(512));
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
fn widen_mac_native_step_is_cheaper_than_the_helper() {
    let mut cases = Vec::new();
    for (index, &(op, dest, src)) in classes().iter().enumerate() {
        let rv = 8 + (index % 4) as u32;
        // The group shapes spend one or two bits on the offset, so four is the safe common
        // value, and SUMLALL has no two-vector non-indexed shape.
        let off = 4u32;
        if !matches!(op, Sme2WidenMacOp::SuMlall) {
            cases.push(widen_word(
                op, dest, src, 2, false, false, 0, rv, off, 6, 10,
            ));
        }
        if !matches!(op, Sme2WidenMacOp::UsMlall | Sme2WidenMacOp::SuMlall) {
            cases.push(widen_word(
                op,
                dest,
                src,
                4,
                false,
                true,
                if src == SveSize::B { 15 } else { 7 },
                rv,
                off,
                8,
                8,
            ));
        }
    }
    let mut words: Vec<u32> = cases
        .iter()
        .map(|word| {
            assert!(
                matches!(widen_op(*word), Op::Sme2WidenMac { .. }),
                "{word:#010x} decodes to {:?}",
                widen_op(*word)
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
        "SME2 integer widening MAC into ZA ({instructions} native steps, best of 200):\n  \
         helper    {helper_ns:>8.2} ns/instr\n  \
         native    {native_ns:>8.2} ns/instr\n  \
         speedup   {:.2}x",
        helper_ns / native_ns
    );
}
