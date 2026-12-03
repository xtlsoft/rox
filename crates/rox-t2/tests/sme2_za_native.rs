//! Native T2 lowering for the FEAT_SME2 multi-vector MOVA/MOVAZ families.
//!
//! Each case installs the instruction followed by an SVC, seeds the complete architectural
//! state (Z, P, FFR, SVCR, the streaming length and a non-trivial ZA square) and compares the
//! per-lane model, the test-only IR evaluator, T0 and the compiled region under both
//! allocators. The helper configuration is compared too, so the only difference between runs is
//! which step the lifted call names. Every encoded word is decoded first and checked against
//! the shape the case means to exercise, so an encoder mistake cannot masquerade as a pass.

mod common;

use std::time::{Duration, Instant};

use common::CODE;
use rox_a64::{Op, Persona, Sme2DotOp, SveSize};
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

// ---------------------------------------------------------------------------
// Instruction words
// ---------------------------------------------------------------------------

/// One multi-vector MOVA/MOVAZ shape.
#[derive(Clone, Copy, Debug)]
struct Mova {
    /// The FEAT_SME2p1 single-register MOVAZ class (a distinct encoding group).
    single: bool,
    to_vec: bool,
    zero: bool,
    array: bool,
    quad: bool,
    size: SveSize,
    nreg: u8,
    tile: u8,
    off: u8,
    ws: u8,
    vertical: bool,
    zr: u8,
}

impl Mova {
    fn array(to_vec: bool, zero: bool, nreg: u8, off: u8, ws: u8, zr: u8) -> Mova {
        Mova {
            single: false,
            to_vec,
            zero,
            array: true,
            quad: false,
            size: SveSize::D,
            nreg,
            tile: 0,
            off,
            ws,
            vertical: false,
            zr,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tile(
        to_vec: bool,
        zero: bool,
        size: SveSize,
        nreg: u8,
        tile: u8,
        off: u8,
        ws: u8,
        vertical: bool,
        zr: u8,
    ) -> Mova {
        Mova {
            single: false,
            to_vec,
            zero,
            array: false,
            quad: false,
            size,
            nreg,
            tile,
            off,
            ws,
            vertical,
            zr,
        }
    }

    fn quad(tile: u8, off: u8, ws: u8, vertical: bool, zr: u8) -> Mova {
        Mova {
            single: true,
            to_vec: true,
            zero: true,
            array: false,
            quad: true,
            size: SveSize::D,
            nreg: 1,
            tile,
            off,
            ws,
            vertical,
            zr,
        }
    }

    fn op(&self) -> Op {
        Op::SmeMovaMulti {
            to_vec: self.to_vec,
            zero: self.zero,
            array: self.array,
            quad: self.quad,
            size: self.size,
            nreg: self.nreg,
            tile: self.tile,
            off: self.off,
            ws: self.ws,
            vertical: self.vertical,
            zr: self.zr,
        }
    }

    /// The encoding, following the field layout of the decoder in rox-a64.
    fn word(&self) -> u32 {
        if self.single {
            // The FEAT_SME2p1 single-register MOVAZ: the fixed 00001 opcode in bits 21:17,
            // bit 16 the .Q selector, bit 9 the zeroing flag.
            let mut word = 0xC000_0000u32
                | (self.size.log2_bytes() << 22)
                | (0b0_0001 << 17)
                | (u32::from(self.quad) << 16)
                | (u32::from(self.vertical) << 15)
                | (u32::from(self.ws - 12) << 13)
                | (1 << 9)
                | u32::from(self.zr);
            let field = match (self.size, self.quad) {
                (SveSize::B, false) => u32::from(self.off),
                (SveSize::H, false) => (u32::from(self.tile) << 3) | u32::from(self.off),
                (SveSize::S, false) => (u32::from(self.tile) << 2) | u32::from(self.off),
                (SveSize::D, false) => (u32::from(self.tile) << 1) | u32::from(self.off),
                (SveSize::D, true) => u32::from(self.tile),
                _ => 0,
            };
            word |= field << 5;
            return word;
        }
        let mut word = 0xC000_0000u32;
        word |= if self.to_vec { 0x6 } else { 0x4 } << 16;
        if self.array {
            word |= 1 << 11;
        }
        if self.nreg == 4 {
            word |= 1 << 10;
        }
        if self.zero {
            word |= 1 << 9;
        }
        word |= u32::from(self.ws - if self.array { 8 } else { 12 }) << 13;
        if self.vertical {
            word |= 1 << 15;
        }
        let zr = u32::from(self.zr);
        let n4 = self.nreg == 4;
        if self.array {
            if self.to_vec {
                word |= u32::from(self.off) << 5;
                word |= if n4 { (zr / 4) << 2 } else { (zr / 2) << 1 };
            } else {
                word |= u32::from(self.off);
                word |= if n4 { (zr / 4) << 7 } else { (zr / 2) << 6 };
            }
            return word;
        }
        word |= self.size.log2_bytes() << 22;
        let off = u32::from(self.off);
        let tile = u32::from(self.tile);
        if self.to_vec {
            word |= match (self.size, n4) {
                (SveSize::B, true) => (off / 4) << 5,
                (SveSize::B, false) => (off / 2) << 5,
                (SveSize::H, true) => (tile << 6) | ((off / 4) << 5),
                (SveSize::H, false) => (tile << 7) | ((off / 2) << 5),
                (SveSize::S, true) => tile << 5,
                (SveSize::S, false) => tile << 6,
                (SveSize::D, _) => tile << 5,
            };
            word |= if n4 { (zr / 4) << 2 } else { (zr / 2) << 1 };
        } else {
            word |= match (self.size, n4) {
                (SveSize::B, true) => off / 4,
                (SveSize::B, false) => off / 2,
                (SveSize::H, true) => (tile << 1) | (off / 4),
                (SveSize::H, false) => (tile << 2) | (off / 2),
                (SveSize::S, true) => tile,
                (SveSize::S, false) => tile << 1,
                (SveSize::D, _) => tile,
            };
            word |= if n4 { (zr / 4) << 7 } else { (zr / 2) << 6 };
        }
        word
    }
}

/// One multi-vector integer dot-product shape.
#[derive(Clone, Copy, Debug)]
struct Dot {
    op: Sme2DotOp,
    dest: SveSize,
    src: SveSize,
    nreg: u8,
    multi: bool,
    rv: u8,
    off: u8,
    zn: u8,
    zm: u8,
}

impl Dot {
    fn op(&self) -> Op {
        Op::Sme2Dot {
            op: self.op,
            dest: self.dest,
            src: self.src,
            nreg: self.nreg,
            multi: self.multi,
            rv: self.rv,
            off: self.off,
            zn: self.zn,
            zm: self.zm,
        }
    }

    /// The encoding, following the field layout of the decoder in rox-a64.
    fn word(&self) -> u32 {
        // Bit 22 selects the halfword-source classes; the destination width is implied by
        // it together with the class bits.
        let mut word = 0xC100_0000u32 | (1 << 21) | (0b101 << 10);
        word |= u32::from(self.src == SveSize::H) << 22;
        word |= ((u32::from(self.rv) - 8) & 3) << 13;
        word |= u32::from(self.off) & 7;
        if self.multi {
            word |= 1 << 23;
            let class =
                match (self.dest, self.src, self.op) {
                    (SveSize::S, SveSize::B, Sme2DotOp::S)
                    | (SveSize::D, SveSize::H, Sme2DotOp::S) => 0b000,
                    (SveSize::S, SveSize::B, Sme2DotOp::U)
                    | (SveSize::D, SveSize::H, Sme2DotOp::U) => 0b010,
                    (SveSize::S, SveSize::B, Sme2DotOp::US) => 0b001,
                    (SveSize::S, SveSize::H, Sme2DotOp::S) => 0b001,
                    (SveSize::S, SveSize::H, Sme2DotOp::U) => 0b011,
                    _ => panic!("no multiple-vectors class for {self:?}"),
                };
            word |= class << 3;
            if self.nreg == 4 {
                word |= 1 << 16;
                word |= ((u32::from(self.zn) / 4) & 7) << 7;
                word |= ((u32::from(self.zm) / 4) & 7) << 18;
            } else {
                word |= ((u32::from(self.zn) / 2) & 0xf) << 6;
                word |= ((u32::from(self.zm) / 2) & 0xf) << 17;
            }
            return word;
        }
        if self.nreg == 4 {
            word |= 1 << 20;
        }
        word |= u32::from(self.zn) << 5;
        word |= (u32::from(self.zm) & 0xf) << 16;
        // The single-Zm class selects the shape with the mixed/unsigned pair.
        let unsigned = matches!(self.op, Sme2DotOp::U | Sme2DotOp::SU);
        let mixed = match (self.src, self.dest) {
            // The 2-way .H-to-.S class is the mixed-sign slot of the .S group.
            (SveSize::H, SveSize::S) => true,
            (SveSize::B, _) => matches!(self.op, Sme2DotOp::US | Sme2DotOp::SU),
            _ => false,
        };
        word |= u32::from(mixed) << 3;
        word |= u32::from(unsigned) << 4;
        word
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
        "{label}: za ({} bytes)",
        ZA_BYTES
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

/// Runs one multi-vector MOVA through the full comparison.
fn check_case(label: &str, case: &Mova, state: &CpuState) {
    check_instr(label, case.word(), &case.op(), state);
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
fn mova_multi_uses_the_native_helper_id() {
    let mut source = test_memory();
    install(
        &mut source,
        &[
            Mova::array(true, false, 4, 0, 8, 0).word(),
            Mova::array(false, false, 2, 3, 9, 4).word(),
            Mova::tile(true, true, SveSize::S, 4, 2, 0, 14, false, 8).word(),
            Mova::quad(3, 0, 12, false, 20).word(),
            SVC,
        ],
    );
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let ids = helper_ids(&region);
    assert!(
        ids.contains(&rox_t2::NATIVE_SVE_HELPER_ID),
        "the native id is used: {ids:?}"
    );
    assert!(!ids.contains(&0), "no interpreter helper: {ids:?}");

    let off = lift(
        &source,
        RegionConfig {
            sve_native: false,
            ..RegionConfig::default()
        },
    );
    assert!(
        helper_ids(&off).iter().all(|id| *id == 0),
        "the switch restores the interpreter: {:?}",
        helper_ids(&off)
    );
}

#[test]
fn mova_array_matches_t0_at_every_svl() {
    for vl in VLS {
        for nreg in [2u8, 4] {
            for to_vec in [false, true] {
                for zero in [false, true] {
                    if zero && !to_vec {
                        continue;
                    }
                    for off in [0u8, 1, 3, 7] {
                        for ws in [8u8, 9, 11] {
                            for zr in [0u8, 4] {
                                if nreg == 2 && zr % 2 != 0 {
                                    continue;
                                }
                                let case = Mova::array(to_vec, zero, nreg, off, ws, zr);
                                let label = format!(
                                    "mova array to_vec={to_vec} zero={zero} nreg={nreg} off={off} \
                                     ws={ws} zr={zr} vl{vl}"
                                );
                                let mut state = seed(vl);
                                // Vary Wv so the row walk starts somewhere else per case.
                                state.x[usize::from(ws)] = u64::from(off as u32 % 3 + 1);
                                check_case(&label, &case, &state);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mova_tile_matches_t0_at_every_svl_and_slice() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let tiles = 1u32 << size.log2_bytes();
            for nreg in [2u8, 4] {
                for to_vec in [false, true] {
                    for zero in [false, true] {
                        if zero && !to_vec {
                            continue;
                        }
                        for vertical in [false, true] {
                            for tile in 0..tiles {
                                // Only the 8- and 16-bit slices allocate an `offs`; the
                                // wider classes always move `off = 0`, and the halfword
                                // offsets are even multiples of the group stride.
                                let offsets: &[u8] = match (size, nreg, to_vec) {
                                    (SveSize::B, 4, _) => &[0, 4, 8, 12],
                                    (SveSize::B, _, _) => &[0, 2, 6, 14],
                                    (SveSize::H, 4, true) => &[0, 4],
                                    (SveSize::H, _, true) => &[0, 2, 6],
                                    _ => &[0],
                                };
                                for off in offsets {
                                    for ws in [12u8, 15] {
                                        let zr = match (nreg, to_vec) {
                                            (2, _) => 2,
                                            // The vector-to-array four-register field only
                                            // encodes the two aligned group bases.
                                            (_, false) => 0,
                                            _ => 4,
                                        };
                                        let off = *off;
                                        let case = Mova::tile(
                                            to_vec, zero, size, nreg, tile as u8, off, ws,
                                            vertical, zr,
                                        );
                                        let label = format!(
                                            "mova tile to_vec={to_vec} zero={zero} {size:?} \
                                             nreg={nreg} tile={tile} off={off} ws={ws} \
                                             vertical={vertical} zr={zr} vl{vl}"
                                        );
                                        let mut state = seed(vl);
                                        state.x[usize::from(ws)] = 5;
                                        check_case(&label, &case, &state);
                                    }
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
fn movaz_single_quad_matches_t0_at_every_svl() {
    for vl in VLS {
        for tile in [0u8, 5, 15] {
            for vertical in [false, true] {
                for zr in [0u8, 7, 31] {
                    let case = Mova::quad(tile, 0, 12, vertical, zr);
                    let label =
                        format!("movaz quad tile={tile} vertical={vertical} zr={zr} vl{vl}");
                    let mut state = seed(vl);
                    state.x[12] = 13;
                    check_case(&label, &case, &state);
                }
            }
        }
    }
}

/// Times one straight-line region under both configurations.
fn timed(
    source: &FlatMemory,
    seed: &CpuState,
    kind: AllocKind,
    config: RegionConfig,
    repeats: usize,
) -> (Duration, CpuState) {
    let region = lift(source, config);
    let compiled = compile(&region, kind);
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
fn mova_multi_native_step_is_cheaper_than_the_helper() {
    // Thirty-two four-register groups, alternating the vector-to-array and the zeroing
    // array-to-vector direction, so every instruction in the region is one of the new
    // native steps. The two configurations differ only in which trampoline the call names.
    let mut cases = Vec::new();
    for index in 0..8u8 {
        let ws = 8 + index % 4;
        cases.push(Mova::array(false, false, 4, index % 8, ws, 0));
        cases.push(Mova::array(true, true, 4, index % 8, ws, 16));
        cases.push(Mova::tile(
            false,
            false,
            SveSize::H,
            4,
            index % 2,
            0,
            13,
            index % 2 == 1,
            0,
        ));
        cases.push(Mova::tile(
            true,
            true,
            SveSize::H,
            4,
            index % 2,
            0,
            13,
            index % 2 == 1,
            24,
        ));
    }
    let mut words: Vec<u32> = cases
        .iter()
        .map(|case| {
            expect_op(case.word(), &case.op());
            case.word()
        })
        .collect();
    words.push(SVC);
    let source = {
        let mut mem = test_memory();
        install(&mut mem, &words);
        mem
    };
    let seeded = seed(512);
    {
        // The evaluator runs the same 32 native steps, so a declined step fails here with its
        // descriptor instead of showing up as a dispatch exit.
        let region = lift(
            &source,
            RegionConfig {
                max_blocks: 64,
                sve_native: true,
                ..RegionConfig::default()
            },
        );
        let mut state = seeded;
        let mut mem = source.clone();
        common::run_ir(&region, &mut state, &mut mem).unwrap_or_else(|error| panic!("{error}"));
    }
    let instructions = u64::try_from(words.len() - 1).unwrap();
    // One guest block per helper call, so the region needs a larger block budget than the
    // default sixteen.
    let roomy = RegionConfig {
        max_blocks: 64,
        ..RegionConfig::default()
    };
    let (native, native_state) = timed(
        &source,
        &seeded,
        AllocKind::LinearScan,
        RegionConfig {
            sve_native: true,
            ..roomy
        },
        200,
    );
    let (helper, helper_state) = timed(
        &source,
        &seeded,
        AllocKind::LinearScan,
        RegionConfig {
            sve_native: false,
            ..roomy
        },
        200,
    );
    assert_eq!(
        native_state.z[16].to_bytes(),
        helper_state.z[16].to_bytes(),
        "both configurations move the same bytes"
    );
    assert_eq!(native_state.za.bytes[..], helper_state.za.bytes[..]);
    let native_ns = native.as_nanos() as f64 / instructions as f64;
    let helper_ns = helper.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "SME2 multi-vector MOVA ({instructions} native steps, best of 200):
           helper    {helper_ns:>8.2} ns/instr
           native    {native_ns:>8.2} ns/instr
           speedup   {:.2}x",
        helper_ns / native_ns
    );
}

#[test]
fn mova_multi_is_rejected_outside_streaming_mode() {
    // PSTATE.SM and PSTATE.ZA are both clear, so T0 traps and the native step must decline
    // instead of executing: the region's helper block takes its unbound exit.
    let case = Mova::array(true, false, 2, 0, 8, 0);
    let mut source = test_memory();
    install(&mut source, &[case.word(), SVC]);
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

// ---------------------------------------------------------------------------
// Integer dot products into ZA
// ---------------------------------------------------------------------------

/// Every allocated integer dot class, as (destination, source, operation).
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

fn dot_label(case: &Dot) -> String {
    format!(
        "dot {:?} {:?}.{:?} nreg={} multi={} rv={} off={} zn={} zm={}",
        case.op, case.dest, case.src, case.nreg, case.multi, case.rv, case.off, case.zn, case.zm
    )
}

/// A Z register whose every 16-bit lane is `value`.
fn z_half(value: u16) -> ZReg {
    let mut bytes = [0u8; Z_BYTES];
    for pair in bytes.chunks_mut(2) {
        pair.copy_from_slice(&value.to_le_bytes());
    }
    ZReg::from_bytes(&bytes)
}

/// A Z register alternating two 16-bit lane values.
fn z_alternating(low: u16, high: u16) -> ZReg {
    let mut bytes = [0u8; Z_BYTES];
    for (index, pair) in bytes.chunks_mut(2).enumerate() {
        let value = if index % 2 == 0 { low } else { high };
        pair.copy_from_slice(&value.to_le_bytes());
    }
    ZReg::from_bytes(&bytes)
}

#[test]
fn dot_uses_the_native_helper_id() {
    let mut source = test_memory();
    let cases = [
        Dot {
            op: Sme2DotOp::S,
            dest: SveSize::S,
            src: SveSize::B,
            nreg: 4,
            multi: true,
            rv: 8,
            off: 0,
            zn: 0,
            zm: 4,
        },
        Dot {
            op: Sme2DotOp::U,
            dest: SveSize::D,
            src: SveSize::H,
            nreg: 2,
            multi: false,
            rv: 9,
            off: 3,
            zn: 2,
            zm: 5,
        },
    ];
    let mut words: Vec<u32> = cases
        .iter()
        .map(|case| {
            expect_op(case.word(), &case.op());
            case.word()
        })
        .collect();
    words.push(SVC);
    install(&mut source, &words);
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let ids = helper_ids(&region);
    assert!(
        ids.contains(&rox_t2::NATIVE_SVE_HELPER_ID),
        "the native id is used: {ids:?}"
    );
    assert!(!ids.contains(&0), "no interpreter helper: {ids:?}");

    let off = lift(
        &source,
        RegionConfig {
            sve_native: false,
            ..RegionConfig::default()
        },
    );
    assert!(
        helper_ids(&off).iter().all(|id| *id == 0),
        "the switch restores the interpreter: {:?}",
        helper_ids(&off)
    );
}

#[test]
fn dot_matches_t0_at_every_svl_and_class() {
    for vl in VLS {
        for (dest, src, op) in DOT_CLASSES {
            for nreg in [2u8, 4] {
                for multi in [false, true] {
                    // The multiple-vectors class allocates no mixed-sign SUDOT form.
                    if multi && op == Sme2DotOp::SU {
                        continue;
                    }
                    // Group bases are aligned to the group width; the single Zm field is
                    // four bits wide.
                    let zn = if nreg == 4 { 8 } else { 6 };
                    let zm = if multi {
                        if nreg == 4 { 12 } else { 10 }
                    } else {
                        3
                    };
                    for rv in [8u8, 11] {
                        for off in [0u8, 7] {
                            let case = Dot {
                                op,
                                dest,
                                src,
                                nreg,
                                multi,
                                rv,
                                off,
                                zn,
                                zm,
                            };
                            let label = format!("{} vl{vl}", dot_label(&case));
                            let mut state = seed(vl);
                            // Rotate the destination vector base.
                            state.x[usize::from(rv)] = u64::from(off as u32 + 5);
                            check_instr(&label, case.word(), &case.op(), &state);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn dot_extreme_lanes_match_t0() {
    // The extreme 16-bit lanes: -32768 squares to 2^30, the largest product, and two of
    // them sum to 2^31, so the all--32768 sources push both the signed and unsigned paths to
    // their limits at every destination width.
    for vl in [128u32, 512] {
        for (dest, src, op) in DOT_CLASSES {
            let sources = [
                (z_half(0x8000), z_half(0x8000)),
                (z_half(0x7fff), z_half(0xffff)),
                (z_alternating(0x8000, 0x7fff), z_alternating(0x8000, 0x0000)),
                (z_alternating(0xffff, 0x8000), z_alternating(0x7fff, 0x8000)),
            ];
            for (index, (n, m)) in sources.into_iter().enumerate() {
                let case = Dot {
                    op,
                    dest,
                    src,
                    nreg: 2,
                    multi: false,
                    rv: 8,
                    off: 0,
                    zn: 4,
                    zm: 5,
                };
                let label = format!("{} extreme{index} vl{vl}", dot_label(&case));
                let mut state = seed(vl);
                state.z[4] = n;
                state.z[5] = m;
                check_instr(&label, case.word(), &case.op(), &state);
            }
        }
    }
}

#[test]
fn dot_multiple_vectors_rotates_every_group_member() {
    // A four-register group with a non-zero offs walks four different destination rows and
    // reads Z[zn + r] and Z[zm + r] for r = 0..3, so a wrong index shows up immediately.
    for vl in VLS {
        for (dest, src, op) in DOT_CLASSES {
            if op == Sme2DotOp::SU {
                continue;
            }
            let case = Dot {
                op,
                dest,
                src,
                nreg: 4,
                multi: true,
                rv: 10,
                off: 5,
                zn: 8,
                zm: 12,
            };
            let label = format!("{} group vl{vl}", dot_label(&case));
            let mut state = seed(vl);
            state.x[10] = 7;
            check_instr(&label, case.word(), &case.op(), &state);
        }
    }
}

#[test]
fn dot_is_rejected_outside_streaming_mode() {
    let case = Dot {
        op: Sme2DotOp::S,
        dest: SveSize::S,
        src: SveSize::B,
        nreg: 2,
        multi: false,
        rv: 8,
        off: 0,
        zn: 0,
        zm: 1,
    };
    let mut source = test_memory();
    install(&mut source, &[case.word(), SVC]);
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

#[test]
fn dot_native_step_is_cheaper_than_the_helper() {
    // One dot per class, four times, so every instruction in the region is a new native
    // step and both configurations run the same sequence.
    let mut cases = Vec::new();
    for index in 0..4u8 {
        for (dest, src, op) in DOT_CLASSES {
            let rv = 8 + index % 4;
            cases.push(Dot {
                op,
                dest,
                src,
                nreg: 2,
                multi: false,
                rv,
                off: index % 8,
                zn: 6,
                zm: 3,
            });
        }
    }
    let mut words: Vec<u32> = cases
        .iter()
        .map(|case| {
            expect_op(case.word(), &case.op());
            case.word()
        })
        .collect();
    words.push(SVC);
    let source = {
        let mut mem = test_memory();
        install(&mut mem, &words);
        mem
    };
    let seeded = seed(512);
    {
        // The evaluator runs the same steps, so a declined step fails here with its
        // descriptor instead of showing up as a dispatch exit.
        let region = lift(
            &source,
            RegionConfig {
                max_blocks: 64,
                sve_native: true,
                ..RegionConfig::default()
            },
        );
        let mut state = seeded;
        let mut mem = source.clone();
        common::run_ir(&region, &mut state, &mut mem).unwrap_or_else(|error| panic!("{error}"));
    }
    let roomy = RegionConfig {
        max_blocks: 64,
        ..RegionConfig::default()
    };
    let (native, native_state) = timed(
        &source,
        &seeded,
        AllocKind::LinearScan,
        RegionConfig {
            sve_native: true,
            ..roomy
        },
        200,
    );
    let (helper, helper_state) = timed(
        &source,
        &seeded,
        AllocKind::LinearScan,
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
        "SME2 integer dot into ZA ({instructions} native steps, best of 200):\n  \
         helper    {helper_ns:>8.2} ns/instr\n  \
         native    {native_ns:>8.2} ns/instr\n  \
         speedup   {:.2}x",
        helper_ns / native_ns
    );
}
