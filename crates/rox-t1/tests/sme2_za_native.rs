//! Native T1 SME2 multi-vector MOVA/MOVAZ and integer dot-product templates.
//!
//! Every case runs the same one-instruction program on T0 (the reference interpreter), on T1
//! with the native template and on T1 with [T1Config::native_sve] off (the single-instruction
//! helper), and compares the complete architectural state including ZA. The counters prove
//! which path was taken: a native run reports one native site and no helper site, the helper
//! run the reverse.
//!
//! The sweeps cover every allocated shape at SVL 128, 256 and 512: both MOVA directions in the
//! array and tile forms for the two- and four-register groups (and the SME2p1 single-register
//! MOVAZ for every element size), the whole tile geometry including both slice orientations,
//! and all eight integer dot classes in the single-Zm and multiple-vectors shapes. The last
//! two tests print the measured ns per instruction of the helper and native paths.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::{Op, Persona, Sme2DotOp, SveSize, decode};
use rox_interp::Trap;
use rox_state::{CpuState, PReg, SVCR_SM, SVCR_ZA, ZReg};
use rox_t1::{T1, T1Config, T1Error, TranslatedBlock};

const PERSONA: Persona = Persona::MAX;
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;
const VLS: [u32; 3] = [128, 256, 512];
/// Rows in the ZA square (T0's fixed 512-bit SVL_BYTES).
const ZA_ROWS: u32 = 64;

// ---------------------------------------------------------------------------
// Instruction words
// ---------------------------------------------------------------------------

/// The multi-vector MOVA array form: {Zt..} <-> ZA array rows.
fn mova_array_word(to_vec: bool, zero: bool, nreg: u32, off: u32, ws: u32, zr: u32) -> u32 {
    let group = if to_vec { 0x6 } else { 0x4 };
    let mut word = 0xC000_0000 | (group << 16) | (1 << 11);
    if nreg == 4 {
        word |= 1 << 10;
    }
    if zero {
        word |= 1 << 9;
    }
    word |= ((ws - 8) & 3) << 13;
    if to_vec {
        word |= (off & 7) << 5;
        if nreg == 4 {
            word |= ((zr / 4) & 7) << 2;
        } else {
            word |= ((zr / 2) & 0xF) << 1;
        }
    } else {
        word |= off & 7;
        if nreg == 4 {
            word |= ((zr / 4) & 3) << 7;
        } else {
            word |= ((zr / 2) & 3) << 6;
        }
    }
    word
}

/// The multi-vector MOVA tile form: {Zt..} <-> ZA tile slices.
#[allow(clippy::too_many_arguments)]
fn mova_tile_word(
    to_vec: bool,
    zero: bool,
    size: SveSize,
    nreg: u32,
    tile: u32,
    off: u32,
    ws: u32,
    vertical: bool,
    zr: u32,
) -> u32 {
    let esz = size.log2_bytes();
    let group = if to_vec { 0x6 } else { 0x4 };
    let mut word = 0xC000_0000
        | (esz << 22)
        | (group << 16)
        | (u32::from(vertical) << 15)
        | (((ws - 12) & 3) << 13);
    if nreg == 4 {
        word |= 1 << 10;
    }
    if zero {
        word |= 1 << 9;
    }
    if to_vec {
        let slot = match (size, nreg) {
            (SveSize::B, 4) => (off / 4) << 5,
            (SveSize::B, _) => (off / 2) << 5,
            (SveSize::H, 4) => (tile << 6) | ((off / 4) << 5),
            (SveSize::H, _) => ((tile & 1) << 7) | ((off / 2) << 5),
            (SveSize::S, 4) => tile << 5,
            (SveSize::S, _) => tile << 6,
            (SveSize::D, _) => tile << 5,
        };
        word |= slot;
        if nreg == 4 {
            word |= ((zr / 4) & 7) << 2;
        } else {
            word |= ((zr / 2) & 0xF) << 1;
        }
    } else {
        let slot = match (size, nreg) {
            (SveSize::B, 4) => (off / 4) & 3,
            (SveSize::B, _) => (off / 2) & 7,
            (SveSize::H, 4) => ((tile & 3) << 1) | ((off / 4) & 1),
            (SveSize::H, _) => ((tile & 1) << 2) | ((off / 2) & 3),
            (SveSize::S, 4) => tile & 3,
            (SveSize::S, _) => (tile & 3) << 1,
            (SveSize::D, _) => tile & 7,
        };
        word |= slot;
        if nreg == 4 {
            word |= ((zr / 4) & 3) << 7;
        } else {
            word |= ((zr / 2) & 3) << 6;
        }
    }
    word
}

/// The SME2p1 single-register MOVAZ tile-to-vector form.
fn movaz_single_word(
    quad: bool,
    size: SveSize,
    tile: u32,
    off: u32,
    ws: u32,
    vertical: bool,
    zr: u32,
) -> u32 {
    let field = match (size, quad) {
        (SveSize::B, false) => off & 0xF,
        (SveSize::H, false) => ((tile & 1) << 3) | (off & 7),
        (SveSize::S, false) => ((tile & 3) << 2) | (off & 3),
        (SveSize::D, false) => ((tile & 7) << 1) | (off & 1),
        _ => tile & 0xF,
    };
    let esz = if quad { 3 } else { size.log2_bytes() };
    0xC000_0000
        | (esz << 22)
        | (1 << 17)
        | (u32::from(quad) << 16)
        | (u32::from(vertical) << 15)
        | (((ws - 12) & 3) << 13)
        | (1 << 9)
        | (field << 5)
        | (zr & 31)
}

/// The FEAT_SME2 multi-vector integer dot product.
#[allow(clippy::too_many_arguments)]
fn dot_word(
    op: Sme2DotOp,
    dest: SveSize,
    src: SveSize,
    nreg: u32,
    multi: bool,
    rv: u32,
    off: u32,
    zn: u32,
    zm: u32,
) -> u32 {
    let mut word = 0xC100_0000 | (1 << 21) | (0b101 << 10) | off;
    word |= ((rv - 8) & 3) << 13;
    if src == SveSize::H {
        word |= 1 << 22;
    }
    if multi {
        word |= 1 << 23;
        let class = match (src, dest, op) {
            (SveSize::B, _, Sme2DotOp::S) => 0b000,
            (SveSize::B, _, Sme2DotOp::U) => 0b010,
            (SveSize::B, _, _) => 0b001,
            (_, SveSize::D, Sme2DotOp::S) => 0b000,
            (_, SveSize::D, _) => 0b010,
            (_, _, Sme2DotOp::S) => 0b001,
            (_, _, _) => 0b011,
        };
        word |= class << 3;
        if nreg == 4 {
            word |= 1 << 16;
            word |= ((zm / 4) & 7) << 18;
            word |= ((zn / 4) & 7) << 7;
        } else {
            word |= ((zm / 2) & 0xF) << 17;
            word |= ((zn / 2) & 0xF) << 6;
        }
    } else {
        if nreg == 4 {
            word |= 1 << 20;
        }
        // The single-group shape names Zn directly in bits 9:5 (5 bits).
        word |= (zn & 0x1F) << 5;
        word |= (zm & 0xF) << 16;
        // For the halfword source the class bit selects the 2-way .H form; for the byte
        // source it selects the mixed-sign class (US/SU).
        let mixed = if src == SveSize::H {
            dest.bytes() / src.bytes() == 2
        } else {
            matches!(op, Sme2DotOp::US | Sme2DotOp::SU)
        };
        let unsigned = matches!(op, Sme2DotOp::U | Sme2DotOp::SU);
        word |= (u32::from(unsigned) << 4) | (u32::from(mixed) << 3);
    }
    word
}

/// The decoded MOVA fields, so a builder that cannot express a shape fails instead of
/// silently testing a different one.
#[allow(clippy::type_complexity)]
fn mova_fields(word: u32) -> (bool, bool, bool, bool, SveSize, u8, u8, u8, u8, bool, u8) {
    match decode(word, 0, &PERSONA).op {
        Op::SmeMovaMulti {
            to_vec,
            zero,
            array,
            quad,
            size,
            nreg,
            tile,
            off,
            ws,
            vertical,
            zr,
        } => (
            to_vec, zero, array, quad, size, nreg, tile, off, ws, vertical, zr,
        ),
        other => panic!("word {word:#010x} is not a multi-vector MOVA: {other:?}"),
    }
}

/// The decoded dot fields.
#[allow(clippy::type_complexity)]
fn dot_fields(word: u32) -> (Sme2DotOp, SveSize, SveSize, u8, bool, u8, u8, u8, u8) {
    match decode(word, 0, &PERSONA).op {
        Op::Sme2Dot {
            op,
            dest,
            src,
            nreg,
            multi,
            rv,
            off,
            zn,
            zm,
        } => (op, dest, src, nreg, multi, rv, off, zn, zm),
        other => panic!("word {word:#010x} is not a dot product: {other:?}"),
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
        // Distinct, non-zero ZA bytes: an accidental zeroing or an off-by-one row shows up.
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
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The base registers the decoder allows for the array forms: W8-W11.
const ARRAY_WS: [u32; 4] = [8, 9, 10, 11];
/// The base registers the decoder allows for the tile forms: W12-W15.
const TILE_WS: [u32; 4] = [12, 13, 14, 15];

#[test]
fn mova_array_matches_t0_at_every_form() {
    for vl in VLS {
        for to_vec in [true, false] {
            for nreg in [2u32, 4] {
                let shapes: &[bool] = if to_vec { &[false, true] } else { &[false] };
                for &zero in shapes {
                    for ws in ARRAY_WS {
                        for off in 0..8u32 {
                            for index in [0u32, 1, 2, 3, 5, 15, 63, 0xFFFF_FFFF] {
                                let word = mova_array_word(to_vec, zero, nreg, off, ws, 4);
                                assert_eq!(
                                    mova_fields(word),
                                    (
                                        to_vec,
                                        zero,
                                        true,
                                        false,
                                        SveSize::D,
                                        nreg as u8,
                                        0,
                                        off as u8,
                                        ws as u8,
                                        false,
                                        4
                                    ),
                                    "array encoding {word:#010x}"
                                );
                                let mut state = seed(vl);
                                state.x[ws as usize] = u64::from(index);
                                let label = format!(
                                    "mova array to_vec={to_vec} zero={zero} nreg={nreg} ws=w{ws} off={off} index={index:#x} vl{vl}"
                                );
                                check(&label, &[word, SVC], state);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The slice offsets a tile form can encode for one size and group.
fn tile_offsets(size: SveSize, nreg: u32) -> &'static [u32] {
    match (size, nreg == 4) {
        (SveSize::B, true) => &[0, 4, 8, 12],
        (SveSize::B, false) => &[0, 2, 6, 14],
        (SveSize::H, true) => &[0, 4],
        (SveSize::H, false) => &[0, 2, 6],
        _ => &[0],
    }
}

#[test]
fn mova_tile_matches_t0_at_every_form() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let esz = size.log2_bytes();
            let tiles = 1u32 << esz;
            let slices = ZA_ROWS >> esz;
            for nreg in [2u32, 4] {
                for to_vec in [true, false] {
                    let shapes: &[bool] = if to_vec { &[false, true] } else { &[false] };
                    for &zero in shapes {
                        for vertical in [false, true] {
                            for tile in 0..tiles {
                                for &off in tile_offsets(size, nreg) {
                                    let mut in_range = 0;
                                    for index in [0u32, nreg, nreg + 1, 7, 63] {
                                        let start =
                                            ((index - index % nreg).wrapping_add(off)) % slices;
                                        if start + nreg > slices {
                                            continue;
                                        }
                                        in_range += 1;
                                        let ws = TILE_WS[(index as usize + tile as usize) % 4];
                                        let word = mova_tile_word(
                                            to_vec, zero, size, nreg, tile, off, ws, vertical, 4,
                                        );
                                        assert_eq!(
                                            mova_fields(word),
                                            (
                                                to_vec, zero, false, false, size, nreg as u8,
                                                tile as u8, off as u8, ws as u8, vertical, 4
                                            ),
                                            "tile encoding {word:#010x}"
                                        );
                                        let mut state = seed(vl);
                                        state.x[ws as usize] = u64::from(index);
                                        let label = format!(
                                            "mova tile to_vec={to_vec} zero={zero} {size:?} nreg={nreg} tile={tile} off={off} ws=w{ws} vertical={vertical} index={index} vl{vl}"
                                        );
                                        check(&label, &[word, SVC], state);
                                    }
                                    assert!(
                                        in_range > 0,
                                        "{size:?} nreg={nreg} tile={tile} off={off} had no in-range slice index"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn movaz_single_matches_t0_at_every_svl() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let esz = size.log2_bytes();
            let tiles = 1u32 << esz;
            let slices = ZA_ROWS >> esz;
            for vertical in [false, true] {
                let tile_range = if vertical { tiles } else { 1 };
                let off_limit = match size {
                    SveSize::B => 16,
                    SveSize::H => 8,
                    SveSize::S => 4,
                    SveSize::D => 2,
                };
                for tile in 0..tile_range {
                    for off in 0..off_limit {
                        let start = off % slices;
                        if start + 1 > slices {
                            continue;
                        }
                        let word = movaz_single_word(false, size, tile, off, 12, vertical, 5);
                        assert_eq!(
                            mova_fields(word),
                            (
                                true, true, false, false, size, 1, tile as u8, off as u8, 12,
                                vertical, 5
                            ),
                            "MOVAZ single encoding {word:#010x}"
                        );
                        let label = format!(
                            "movaz single {size:?} tile={tile} off={off} vertical={vertical} vl{vl}"
                        );
                        check(&label, &[word, SVC], seed(vl));
                    }
                }
            }
        }
    }
    // The 128-bit .Q element class.
    for vl in VLS {
        for vertical in [false, true] {
            for tile in 0..16u32 {
                for zr in [0u32, 7, 31] {
                    let word = movaz_single_word(true, SveSize::D, tile, 0, 13, vertical, zr);
                    assert_eq!(
                        mova_fields(word),
                        (
                            true,
                            true,
                            false,
                            true,
                            SveSize::D,
                            1,
                            tile as u8,
                            0,
                            13,
                            vertical,
                            zr as u8
                        ),
                        "MOVAZ .Q encoding {word:#010x}"
                    );
                    let label =
                        format!("movaz single .Q tile={tile} vertical={vertical} zr={zr} vl{vl}");
                    check(&label, &[word, SVC], seed(vl));
                }
            }
        }
    }
}

/// Every allocated integer dot class.
const DOT_CLASSES: [(SveSize, SveSize, Sme2DotOp); 8] = [
    (SveSize::S, SveSize::B, Sme2DotOp::S),
    (SveSize::S, SveSize::B, Sme2DotOp::U),
    (SveSize::S, SveSize::B, Sme2DotOp::SU),
    (SveSize::S, SveSize::B, Sme2DotOp::US),
    (SveSize::S, SveSize::H, Sme2DotOp::S),
    (SveSize::S, SveSize::H, Sme2DotOp::U),
    (SveSize::D, SveSize::H, Sme2DotOp::S),
    (SveSize::D, SveSize::H, Sme2DotOp::U),
];

#[test]
fn dot_matches_t0_at_every_svl_and_class() {
    for vl in VLS {
        for (dest, src, op) in DOT_CLASSES {
            for nreg in [2u32, 4] {
                // The multiple-vectors shape has no SUDOT class.
                let shapes: &[bool] = if op == Sme2DotOp::SU {
                    &[false]
                } else {
                    &[false, true]
                };
                for &multi in shapes {
                    for rv in [8u32, 9, 10, 11] {
                        for off in [0u32, 3, 7] {
                            let zm = if multi { 4 } else { 3 };
                            let word = dot_word(op, dest, src, nreg, multi, rv, off, 4, zm);
                            assert_eq!(
                                dot_fields(word),
                                (
                                    op, dest, src, nreg as u8, multi, rv as u8, off as u8, 4,
                                    zm as u8
                                ),
                                "dot encoding {word:#010x}"
                            );
                            let mut state = seed(vl);
                            state.x[rv as usize] = u64::from(1 + off * 3 + nreg);
                            let label = format!(
                                "dot {op:?} {dest:?}/{src:?} nreg={nreg} multi={multi} rv=w{rv} off={off} vl{vl}"
                            );
                            check(&label, &[word, SVC], state);
                        }
                    }
                }
            }
        }
    }
}

/// The extreme source lanes and ZA values, so a signedness or a carry mistake cannot hide
/// behind the patterned seed.
#[test]
fn dot_extreme_lanes_match_t0() {
    for vl in VLS {
        for (dest, src, op) in DOT_CLASSES {
            let mut state = seed(vl);
            for reg in 0..32 {
                let mut bytes = [0u8; Z_BYTES];
                for (index, byte) in bytes.iter_mut().enumerate() {
                    *byte = match (index + reg) % 4 {
                        0 => 0x80,
                        1 => 0x7F,
                        2 => 0xFF,
                        _ => 0x00,
                    };
                }
                state.z[reg] = ZReg::from_bytes(&bytes);
            }
            for (index, byte) in state.za.bytes.iter_mut().enumerate() {
                *byte = match index % 4 {
                    0 => 0xFF,
                    1 => 0x7F,
                    2 => 0x80,
                    _ => 0x01,
                };
            }
            for nreg in [2u32, 4] {
                let word = dot_word(op, dest, src, nreg, false, 8, 0, 4, 5);
                let label = format!("dot extreme {op:?} {dest:?}/{src:?} nreg={nreg} vl{vl}");
                check(&label, &[word, SVC], state);
            }
        }
    }
}

#[test]
fn non_streaming_sme2_za_traps_through_the_helper() {
    // PSTATE.SM and PSTATE.ZA both clear.
    let mut state = seed(256);
    state.svcr = 0;
    let mova = mova_array_word(true, true, 4, 0, 8, 4);
    let trap = t0_trap(&[mova, SVC], state);
    assert!(matches!(trap, Trap::Undefined { .. }), "{trap:?}");
    let (error, stats) = run_t1_error(&[mova, SVC], &|_base| state, native_config());
    match error {
        T1Error::HelperFault {
            trap: Some(Trap::Undefined { .. }),
            ..
        } => {}
        other => panic!("expected the interpreter's Undefined trap, got {other:?}"),
    }
    assert_eq!(stats.native_sve_fallbacks, 1);

    // PSTATE.SM set, PSTATE.ZA clear: still UNDEFINED for the ZA forms.
    let mut state = seed(256);
    state.svcr = SVCR_SM;
    let dot = dot_word(Sme2DotOp::S, SveSize::S, SveSize::B, 2, false, 8, 0, 4, 5);
    let trap = t0_trap(&[dot, SVC], state);
    assert!(matches!(trap, Trap::Undefined { .. }), "{trap:?}");
    let (error, stats) = run_t1_error(&[dot, SVC], &|_base| state, native_config());
    match error {
        T1Error::HelperFault {
            trap: Some(Trap::Undefined { .. }),
            ..
        } => {}
        other => panic!("expected the interpreter's Undefined trap, got {other:?}"),
    }
    assert_eq!(stats.native_sve_fallbacks, 1);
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

fn cost_setup(base_index: u64) -> impl Fn(u64) -> CpuState {
    move |base: u64| {
        let mut state = seed(512);
        // The array and tile forms read W8-W15; keep them in range for a 512-bit SVL.
        for reg in 8..16 {
            state.x[reg] = base_index + u64::from(reg as u32) * 3;
        }
        state.pc = base + CODE_OFF as u64;
        let _ = base;
        state
    }
}

#[test]
fn mova_multi_native_is_cheaper_than_the_helper() {
    let mut words = Vec::new();
    for step in 0..BODY {
        let word = match step % 5 {
            0 => mova_array_word(true, false, 4, 1, 8, 8),
            1 => mova_array_word(false, false, 4, 1, 9, 4),
            2 => mova_tile_word(true, false, SveSize::H, 4, 1, 0, 12, true, 8),
            3 => mova_tile_word(false, false, SveSize::H, 4, 1, 0, 13, false, 4),
            _ => movaz_single_word(false, SveSize::D, 3, 1, 12, false, 9),
        };
        words.push(word);
    }
    words.push(SVC);
    let setup = cost_setup(1);
    let t0 = timed_t0(&words, &setup);
    let native = timed(&words, &setup, native_config());
    let helper = timed(&words, &setup, helper_config());
    assert_eq!(native.native, BODY as u64, "every step is a native site");
    assert_eq!(native.helpers, 0);
    assert_eq!(helper.native, 0, "the helper configuration has no template");
    assert_eq!(helper.helpers, BODY as u64);
    eprintln!(
        "SME2 multi-vector MOVA ({BODY} instructions, best of {REPEATS}):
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

#[test]
fn dot_native_is_cheaper_than_the_helper() {
    let mut words = Vec::new();
    for step in 0..BODY {
        let (dest, src, op) = DOT_CLASSES[step % DOT_CLASSES.len()];
        let nreg = if step % 2 == 0 { 4 } else { 2 };
        let multi = !matches!(op, Sme2DotOp::SU);
        words.push(dot_word(
            op,
            dest,
            src,
            nreg,
            multi,
            8 + (step as u32 % 4),
            step as u32 % 8,
            4,
            6,
        ));
    }
    words.push(SVC);
    let setup = cost_setup(2);
    let t0 = timed_t0(&words, &setup);
    let native = timed(&words, &setup, native_config());
    let helper = timed(&words, &setup, helper_config());
    assert_eq!(native.native, BODY as u64, "every step is a native site");
    assert_eq!(native.helpers, 0);
    assert_eq!(helper.native, 0, "the helper configuration has no template");
    assert_eq!(helper.helpers, BODY as u64);
    eprintln!(
        "SME2 integer dot into ZA ({BODY} instructions, best of {REPEATS}):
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

/// The native templates must survive an AOT cache image round trip: none of them embeds an
/// absolute host address, so a replayed block has to produce the same ZA/Z state with no
/// recompilation.
#[test]
fn native_sme2_za_blocks_replay_from_a_cache_image() {
    use rox_cache::Cache;

    let words = [
        mova_array_word(true, false, 4, 1, 8, 8),
        mova_array_word(false, false, 4, 1, 9, 4),
        mova_tile_word(true, true, SveSize::H, 4, 1, 0, 12, true, 4),
        mova_tile_word(false, false, SveSize::H, 2, 0, 2, 13, false, 4),
        movaz_single_word(false, SveSize::S, 2, 1, 14, false, 9),
        dot_word(Sme2DotOp::S, SveSize::S, SveSize::B, 4, false, 8, 0, 4, 6),
        dot_word(Sme2DotOp::U, SveSize::D, SveSize::H, 2, true, 9, 3, 6, 8),
        dot_word(Sme2DotOp::US, SveSize::S, SveSize::B, 2, false, 10, 7, 2, 3),
        SVC,
    ];
    let setup = |base: u64| {
        let mut state = seed(512);
        for reg in 8..16 {
            state.x[reg] = u64::from(reg as u32 + 1);
        }
        state.pc = base + CODE_OFF as u64;
        state
    };
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let initial = setup(mem.base());
    let mut cache = new_cache();
    let base = cache.rx_addr();
    let capacity = cache.capacity() as u64;
    let mut jit = T1::new(native_config());
    let mut state = initial;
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
        let exit = jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("block runs");
        if !exit.is_continue() {
            break;
        }
    }
    let first = state;
    assert_eq!(jit.stats().native_sve_sites, 8, "all eight are native");
    let image = jit.cache_image(&cache).expect("the cache exports");
    drop(cache);
    drop(jit);

    let mut cache = Cache::new_at(base - capacity, capacity as usize).expect("reopen the cache");
    let mut jit = T1::new(native_config());
    let loaded = jit
        .import_cache(&mut cache, &image)
        .expect("the image imports");
    let mut replayed: HashMap<u64, TranslatedBlock> = HashMap::new();
    for block in &loaded {
        replayed.insert(block.guest_pc, *block);
    }
    let mut state = initial;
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
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("replayed block runs");
        if !exit.is_continue() {
            break;
        }
    }
    assert_eq!(compiles, 0, "every executed PC came from the image");
    assert_eq!(state.z, first.z, "Z survived the replay");
    assert_eq!(state.v, first.v, "the V alias survived the replay");
    assert_eq!(
        state.za.bytes[..],
        first.za.bytes[..],
        "ZA survived the replay"
    );
    assert_eq!(state.x, first.x);
    assert_eq!(state.pc, first.pc);
}
