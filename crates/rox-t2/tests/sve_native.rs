//! Native T2 SVE lowering: model, evaluator and T0 agreement at every vector length.
//!
//! Each case installs one SVE instruction followed by an SVC, seeds the complete architectural
//! state (all Z and P registers, the scalar registers and the scalar FFR), and compares:
//!
//! * the per-lane model in this file,
//! * the test-only IR evaluator (which now executes the native step),
//! * T0 (the reference interpreter),
//! * the compiled region under both allocators,
//!
//! at VL 128, 256, 512, 1024 and 2048 bits. The integer model is exact for every form. The
//! floating-point model covers exact inputs (so no exception flags are raised and FPSR is
//! compared too); a second floating-point test drives random bit patterns through T0 and T2 and
//! compares the vector results, including NaN, infinity and subnormal lanes. As documented for
//! the rest of T2's floating-point slice, the native fast path does not accumulate FPSR, so that
//! stress test leaves FPSR out of the comparison.

mod common;

use std::time::{Duration, Instant};

use common::{CODE, run_ir};
use rox_a64::{Persona, SveSize};
use rox_interp::{Trap, step_with};
use rox_ir::{CallTarget, Terminator};
use rox_mem::{FlatMemory, Memory};
use rox_state::{CpuState, PReg, ZReg};
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledFunction, CompiledRunner, ExitReason, compile_function,
};
use rox_t2::lifter::{LiftError, LiftedRegion, RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];
const PERSONA: Persona = Persona::MAX;
const VLS: [u32; 5] = [128, 256, 512, 1024, 2048];
const SVC: u32 = 0xD400_0001;
const Z_BYTES: usize = 256;

// ---------------------------------------------------------------------------
// Instruction words
// ---------------------------------------------------------------------------

/// ADD/SUB Zdn.T, Zn.T, Zm.T.
fn arith_word(size: SveSize, zd: u32, zn: u32, zm: u32, sub: bool) -> u32 {
    0x0420_0000 | (u32::from(sub) << 10) | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | zd
}

const PRED_ADD: u32 = 0x0400_0000;
const PRED_SUB: u32 = 0x0401_0000;
const PRED_ORR: u32 = 0x0418_0000;
const PRED_EOR: u32 = 0x0419_0000;
const PRED_AND: u32 = 0x041A_0000;

/// ADD/SUB/AND/ORR/EOR Zdn.T, Pg/M, Zdn.T, Zm.T.
fn pred_word(key: u32, size: SveSize, pg: u32, zm: u32, zdn: u32) -> u32 {
    key | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

/// AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D (unpredicated; op 0 = AND, 1 = ORR, 2 = EOR, 3 = BIC).
fn logical_word(op: u32, zd: u32, zn: u32, zm: u32) -> u32 {
    0x0420_3000 | (op << 22) | (zm << 16) | (zn << 5) | zd
}

/// AND/ORR/EOR Zdn.T, Zdn.T, #imm from the raw N:immr:imms field (op 0 = ORR, 1 = EOR, 2 = AND).
fn logical_imm_word(op: u32, n: u32, immr: u32, imms: u32, zdn: u32) -> u32 {
    (0x0500_0000 | (op << 22)) | (n << 17) | (immr << 11) | (imms << 5) | zdn
}

/// SEL Zdn.T, Pg, Zn.T, Zm.T (four-bit Pg field).
fn sel_word(size: SveSize, pg: u32, zn: u32, zm: u32, zdn: u32) -> u32 {
    0x0520_C000 | (size.log2_bytes() << 22) | (zm << 16) | (pg << 10) | (zn << 5) | zdn
}

/// DUP Zdn.T, Rn.
fn dup_word(size: SveSize, rn: u32, zdn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

/// Unpredicated FADD/FSUB/FMUL: op 0, 1, 2.
fn fp_arith_word(op: u32, size: SveSize, zd: u32, zn: u32, zm: u32) -> u32 {
    0x6500_0000 | (op << 10) | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | zd
}

/// Predicated FADD/FSUB/FMUL/FDIV: op 0, 1, 2, 0xD.
fn fp_pred_word(op: u32, size: SveSize, pg: u32, zm: u32, zdn: u32) -> u32 {
    0x6500_8000 | (op << 16) | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

/// FMLA/FMLS Zdn.T, Pg/M, Za.T, Zm.T.
fn fma_word(size: SveSize, pg: u32, zdn: u32, za: u32, zm: u32, mls: bool) -> u32 {
    0x6520_0000
        | (size.log2_bytes() << 22)
        | (u32::from(mls) << 13)
        | (pg << 10)
        | (zm << 16)
        | (za << 5)
        | zdn
}

/// FMAX Zdn.T, Pg/M, Zdn.T, Zm.T: a liftable SVE op outside the native family.
const FP_MAX: u32 = 0x6506_8000;

const PRED_SMAX: u32 = 0x0408_0000;
const PRED_SMIN: u32 = 0x040A_0000;
const PRED_UMAX: u32 = 0x0409_0000;
const PRED_UMIN: u32 = 0x040B_0000;
const PRED_MUL: u32 = 0x0410_0000;

/// MUL Zd.T, Zn.T, Zm.T (unpredicated).
fn mul_vec_word(size: SveSize, zd: u32, zn: u32, zm: u32) -> u32 {
    0x0420_6000 | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | zd
}

/// MLA/MLS Zdn.T, Pg/M, Zn.T, Zm.T.
fn mla_word(size: SveSize, pg: u32, zdn: u32, zn: u32, zm: u32, sub: bool) -> u32 {
    0x0400_4000
        | (u32::from(sub) << 13)
        | (size.log2_bytes() << 22)
        | (zm << 16)
        | (pg << 10)
        | (zn << 5)
        | zdn
}

/// CMPEQ/CMPGT/CMPGE Pd.T, Pg/Z, Zn.T, Zm.T (kind 0 = EQ, 1 = GT, 2 = GE).
fn cmp_word(kind: u32, size: SveSize, pd: u32, pg: u32, zn: u32, zm: u32) -> u32 {
    let key = match kind {
        0 => 0x2400_A000,
        1 => 0x2400_8010,
        _ => 0x2400_8000,
    };
    key | (size.log2_bytes() << 22) | (zm << 16) | (pg << 10) | (zn << 5) | pd
}

/// LSL/LSR/ASR Zd.T, Zn.T, #shift (kind 0 = LSL, 1 = LSR, 2 = ASR).
fn shift_imm_word(kind: u32, size: SveSize, shift: u32, zd: u32, zn: u32) -> u32 {
    let esize = size.bytes() * 8;
    let encoded = match kind {
        0 => esize + shift,
        _ => 2 * esize - shift,
    };
    let key = match kind {
        0 => 0x0420_9C00,
        1 => 0x0420_9400,
        _ => 0x0420_9000,
    };
    key | ((encoded >> 5) << 22) | ((encoded & 0x1f) << 16) | (zn << 5) | zd
}

/// LSL/LSR/ASR Zdn.T, Pg/M, Zdn.T, #shift (kind 0 = LSL, 1 = LSR, 2 = ASR).
fn pred_shift_word(kind: u32, size: SveSize, shift: u32, pg: u32, zdn: u32) -> u32 {
    let esize = size.bytes() * 8;
    let encoded = match kind {
        0 => esize + shift,
        _ => 2 * esize - shift,
    };
    let key = match kind {
        0 => 0x0403_8000,
        1 => 0x0401_8000,
        _ => 0x0400_8000,
    };
    key | ((encoded >> 5) << 22) | ((encoded & 0x1f) << 5) | (pg << 10) | zdn
}

/// MUL/MLA/MLS Zd.T, Zn.T, Zm.T[index] (op 0 = MUL, 1 = MLA, 2 = MLS).
fn indexed_int_word(op: u32, size: SveSize, index: u32, zdn: u32, zn: u32, zm: u32) -> u32 {
    let (width, index_bits) = match size {
        SveSize::H => (0b001, (index & 4) << 20 | (index & 3) << 19),
        SveSize::S => (0b101, (index & 3) << 19),
        SveSize::D => (0b111, (index & 1) << 20),
        _ => unreachable!("SVE2 has no by-element .B multiply"),
    };
    let operation = match op {
        0 => 0xF800,
        1 => 0x0800,
        _ => 0x0C00,
    };
    0x4400_0000 | (width << 21) | index_bits | (zm << 16) | (zn << 5) | zdn | operation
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
    state.zcr_el1 = vl / 128 - 1;
    state.pc = CODE;
    for reg in 0..32 {
        state.z[reg] = pattern_z(reg);
    }
    for reg in 0..16 {
        state.p[reg] = pattern_p(reg);
    }
    state.ffr = pattern_p(17);
    for reg in 0..31 {
        state.x[reg] = 0x0102_0304_0506_0708u64
            .wrapping_mul(reg as u64 + 1)
            .wrapping_add(0x11);
    }
    state.sp = 0x7000;
    state.fpcr = 0;
    state.fpsr = 0;
    state
}

fn t0_run(source: &FlatMemory, seed: &CpuState) -> CpuState {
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

fn assert_same(label: &str, t0: &CpuState, t2: &CpuState, compare_fpsr: bool) {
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
    assert_eq!(t0.zcr_el1, t2.zcr_el1, "{label}: zcr_el1");
    if compare_fpsr {
        assert_eq!(t0.fpsr, t2.fpsr, "{label}: fpsr");
    }
}

/// Runs one instruction through the model, the evaluator, T0 and both allocators.
fn check_case(
    label: &str,
    words: &[u32],
    state: &CpuState,
    expected: Option<(usize, ZReg)>,
    compare_fpsr: bool,
) {
    let mut source = test_memory();
    install(&mut source, words);
    let t0 = t0_run(&source, state);

    if let Some((reg, expected)) = expected {
        assert_eq!(
            t0.z[reg].to_bytes(),
            expected.to_bytes(),
            "{label}: T0 disagrees with the model"
        );
    }

    // The test-only IR evaluator executes the native step embedded in the lifted region.
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    let mut evaluated = *state;
    let mut evaluated_mem = source.clone();
    run_ir(&region, &mut evaluated, &mut evaluated_mem).expect("the evaluator runs the region");
    for reg in 0..32 {
        assert_eq!(
            evaluated.z[reg].to_bytes(),
            t0.z[reg].to_bytes(),
            "{label}: evaluator z{reg}"
        );
    }
    for reg in 0..16 {
        assert_eq!(
            evaluated.p[reg].words, t0.p[reg].words,
            "{label}: evaluator p{reg}"
        );
    }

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
        assert_same(
            &format!("{label} [native {}]", kind.name()),
            &t0,
            &native,
            compare_fpsr,
        );

        let helper = t2_run(
            &source,
            state,
            kind,
            RegionConfig {
                sve_native: false,
                ..RegionConfig::default()
            },
        );
        assert_same(
            &format!("{label} [helper {}]", kind.name()),
            &t0,
            &helper,
            compare_fpsr,
        );
    }
}

// ---------------------------------------------------------------------------
// Per-lane model
// ---------------------------------------------------------------------------

fn lane_get(bytes: &[u8], element: usize, lane: usize) -> u64 {
    let mut value = 0u64;
    for index in 0..element {
        value |= u64::from(bytes[lane * element + index]) << (8 * index);
    }
    value
}

fn lane_set(bytes: &mut [u8], element: usize, lane: usize, value: u64) {
    for index in 0..element {
        bytes[lane * element + index] = (value >> (8 * index)) as u8;
    }
}

fn lanes(vl: u32, size: SveSize) -> usize {
    (vl / 8 / size.bytes()) as usize
}

fn model_unpredicated(
    state: &CpuState,
    size: SveSize,
    lhs: usize,
    rhs: usize,
    sub: bool,
    vl: u32,
) -> ZReg {
    let element = size.bytes() as usize;
    let mut out = [0u8; Z_BYTES];
    let a = state.z[lhs].to_bytes();
    let b = state.z[rhs].to_bytes();
    for lane in 0..lanes(vl, size) {
        let (x, y) = (lane_get(&a, element, lane), lane_get(&b, element, lane));
        let value = if sub {
            x.wrapping_sub(y)
        } else {
            x.wrapping_add(y)
        };
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

fn model_predicated(
    state: &CpuState,
    size: SveSize,
    dst: usize,
    rhs: usize,
    pg: usize,
    key: u32,
    vl: u32,
) -> ZReg {
    let element = size.bytes() as usize;
    let mut out = state.z[dst].to_bytes();
    let b = state.z[rhs].to_bytes();
    for lane in 0..lanes(vl, size) {
        if !state.p[pg].bit((lane * element) as u32) {
            continue;
        }
        let (x, y) = (lane_get(&out, element, lane), lane_get(&b, element, lane));
        let value = match key {
            PRED_ADD => x.wrapping_add(y),
            PRED_SUB => x.wrapping_sub(y),
            PRED_AND => x & y,
            PRED_ORR => x | y,
            PRED_EOR => x ^ y,
            _ => unreachable!(),
        };
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

/// Sign-extends one lane value of the given element width.
fn signed_lane(value: u64, element: usize) -> i128 {
    let bits = 8 * element as u32;
    let shift = 128 - bits;
    ((value as i128) << shift) >> shift
}

/// SMAX/SMIN/UMAX/UMIN/MUL Zdn.T, Pg/M, Zdn.T, Zm.T (key 0..4).
#[allow(clippy::too_many_arguments)]
fn model_pred_binary(
    state: &CpuState,
    size: SveSize,
    dst: usize,
    rhs: usize,
    pg: usize,
    key: u32,
    vl: u32,
) -> ZReg {
    let element = size.bytes() as usize;
    let mut out = state.z[dst].to_bytes();
    let b = state.z[rhs].to_bytes();
    for lane in 0..lanes(vl, size) {
        if !state.p[pg].bit((lane * element) as u32) {
            continue;
        }
        let x = lane_get(&out, element, lane);
        let y = lane_get(&b, element, lane);
        let value = match key {
            0 => {
                if signed_lane(x, element) >= signed_lane(y, element) {
                    x
                } else {
                    y
                }
            }
            1 => {
                if signed_lane(x, element) <= signed_lane(y, element) {
                    x
                } else {
                    y
                }
            }
            2 => x.max(y),
            3 => x.min(y),
            _ => x.wrapping_mul(y),
        };
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

/// MLA/MLS Zdn.T, Pg/M, Zn.T, Zm.T.
#[allow(clippy::too_many_arguments)]
fn model_pred_mla(
    state: &CpuState,
    size: SveSize,
    dst: usize,
    lhs: usize,
    rhs: usize,
    pg: usize,
    sub: bool,
    vl: u32,
) -> ZReg {
    let element = size.bytes() as usize;
    let mut out = state.z[dst].to_bytes();
    let a = state.z[lhs].to_bytes();
    let b = state.z[rhs].to_bytes();
    for lane in 0..lanes(vl, size) {
        if !state.p[pg].bit((lane * element) as u32) {
            continue;
        }
        let acc = lane_get(&out, element, lane);
        let product = lane_get(&a, element, lane).wrapping_mul(lane_get(&b, element, lane));
        let value = if sub {
            acc.wrapping_sub(product)
        } else {
            acc.wrapping_add(product)
        };
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

/// MUL/MLA/MLS Zd.T, Zn.T, Zm.T[index] (op 0 = MUL, 1 = MLA, 2 = MLS).
#[allow(clippy::too_many_arguments)]
fn model_indexed(
    state: &CpuState,
    size: SveSize,
    dst: usize,
    lhs: usize,
    rhs: usize,
    index: usize,
    op: u32,
    vl: u32,
) -> ZReg {
    let element = size.bytes() as usize;
    let per_segment = 128 / (element * 8);
    let mut out = state.z[dst].to_bytes();
    let a = state.z[lhs].to_bytes();
    let b = state.z[rhs].to_bytes();
    for lane in 0..lanes(vl, size) {
        let segment = lane - lane % per_segment;
        let product =
            lane_get(&a, element, lane).wrapping_mul(lane_get(&b, element, segment + index));
        let acc = lane_get(&out, element, lane);
        let value = match op {
            0 => product,
            1 => acc.wrapping_add(product),
            _ => acc.wrapping_sub(product),
        };
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

/// LSL/LSR/ASR (kind 0/1/2). With a governing predicate the destination is the source and
/// only active elements change; without one the whole register is rewritten.
#[allow(clippy::too_many_arguments)]
fn model_shift(
    state: &CpuState,
    size: SveSize,
    dst: usize,
    src: usize,
    pg: Option<usize>,
    kind: u32,
    shift: u32,
    vl: u32,
) -> ZReg {
    let element = size.bytes() as usize;
    let bits = (element * 8) as u32;
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let mut out = if pg.is_some() {
        state.z[dst].to_bytes()
    } else {
        [0u8; Z_BYTES]
    };
    let a = state.z[src].to_bytes();
    for lane in 0..lanes(vl, size) {
        if let Some(pg) = pg
            && !state.p[pg].bit((lane * element) as u32)
        {
            continue;
        }
        let x = lane_get(&a, element, lane);
        let value = match kind {
            0 => {
                if shift >= bits {
                    0
                } else {
                    (x << shift) & mask
                }
            }
            1 => {
                if shift >= bits {
                    0
                } else {
                    x >> shift
                }
            }
            _ => (signed_lane(x, element) >> shift) as u64,
        };
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

/// CMPEQ/CMPGT/CMPGE Pd.T, Pg/Z, Zn.T, Zm.T (kind 0 = EQ, 1 = GT, 2 = GE).
fn model_cmp_predicate(
    state: &CpuState,
    size: SveSize,
    pg: usize,
    lhs: usize,
    rhs: usize,
    kind: u32,
    vl: u32,
) -> PReg {
    let element = size.bytes() as usize;
    let a = state.z[lhs].to_bytes();
    let b = state.z[rhs].to_bytes();
    let mut out = PReg::ZERO;
    for lane in 0..lanes(vl, size) {
        let bit = (lane * element) as u32;
        if !state.p[pg].bit(bit) {
            continue;
        }
        let x = lane_get(&a, element, lane);
        let y = lane_get(&b, element, lane);
        let hit = match kind {
            0 => x == y,
            1 => signed_lane(x, element) > signed_lane(y, element),
            _ => signed_lane(x, element) >= signed_lane(y, element),
        };
        if hit {
            out.set_bit(bit, true);
        }
    }
    out
}

/// Whole-register bitwise model: no element size, 64-bit lanes, zero above the live VL.
fn model_logical(state: &CpuState, lhs: usize, rhs: usize, op: u32, vl: u32) -> ZReg {
    let mut out = [0u8; Z_BYTES];
    let a = state.z[lhs].to_bytes();
    let b = state.z[rhs].to_bytes();
    for lane in 0..(vl / 64) as usize {
        let (x, y) = (lane_get(&a, 8, lane), lane_get(&b, 8, lane));
        let value = match op {
            0 => x & y,
            1 => x | y,
            2 => x ^ y,
            _ => x & !y,
        };
        lane_set(&mut out, 8, lane, value);
    }
    ZReg::from_bytes(&out)
}

/// Whole-register immediate model: the 64-bit modified immediate repeats over the live VL.
fn model_logical_imm(state: &CpuState, dst: usize, imm: u64, op: u32, vl: u32) -> ZReg {
    let mut out = [0u8; Z_BYTES];
    let a = state.z[dst].to_bytes();
    for lane in 0..(vl / 64) as usize {
        let x = lane_get(&a, 8, lane);
        // The immediate class encodes 0 = ORR, 1 = EOR, 2 = AND.
        let value = match op {
            0 => x | imm,
            1 => x ^ imm,
            _ => x & imm,
        };
        lane_set(&mut out, 8, lane, value);
    }
    ZReg::from_bytes(&out)
}

fn model_sel(state: &CpuState, size: SveSize, pg: usize, lhs: usize, rhs: usize, vl: u32) -> ZReg {
    let element = size.bytes() as usize;
    let mut out = [0u8; Z_BYTES];
    let a = state.z[lhs].to_bytes();
    let b = state.z[rhs].to_bytes();
    for lane in 0..lanes(vl, size) {
        let value = if state.p[pg].bit((lane * element) as u32) {
            lane_get(&a, element, lane)
        } else {
            lane_get(&b, element, lane)
        };
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

fn model_dup(state: &CpuState, size: SveSize, rn: usize, vl: u32) -> ZReg {
    let element = size.bytes() as usize;
    let mut out = [0u8; Z_BYTES];
    let scalar = state.x[rn];
    for lane in 0..lanes(vl, size) {
        lane_set(&mut out, element, lane, scalar);
    }
    ZReg::from_bytes(&out)
}

/// The exact-input floating-point model: under the default environment these operations round
/// exactly, so the host evaluates the same values.
fn model_fp(
    state: &CpuState,
    size: SveSize,
    op: Option<(u32, usize, usize, usize)>,
    fma: Option<(usize, usize, usize, usize, bool)>,
    vl: u32,
) -> ZReg {
    let element = size.bytes() as usize;
    let mut out = [0u8; Z_BYTES];
    let double = size == SveSize::D;
    let f64_bits = |bytes: &[u8], lane: usize| lane_get(bytes, element, lane);
    for lane in 0..lanes(vl, size) {
        let value = if let Some((op, _dst, lhs, rhs)) = op {
            let (a, b) = (
                lane_get(&state.z[lhs].to_bytes(), element, lane),
                lane_get(&state.z[rhs].to_bytes(), element, lane),
            );
            if double {
                let (x, y) = (f64::from_bits(a), f64::from_bits(b));
                match op {
                    0 => (x + y).to_bits(),
                    1 => (x - y).to_bits(),
                    _ => (x * y).to_bits(),
                }
            } else {
                let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                u64::from(match op {
                    0 => (x + y).to_bits(),
                    1 => (x - y).to_bits(),
                    _ => (x * y).to_bits(),
                })
            }
        } else if let Some((dst, za, zm, _, sub)) = fma {
            let (c, a, b) = (
                lane_get(&state.z[dst].to_bytes(), element, lane),
                lane_get(&state.z[za].to_bytes(), element, lane),
                lane_get(&state.z[zm].to_bytes(), element, lane),
            );
            if double {
                let (c, a, b) = (f64::from_bits(c), f64::from_bits(a), f64::from_bits(b));
                if sub {
                    (-a).mul_add(b, c).to_bits()
                } else {
                    a.mul_add(b, c).to_bits()
                }
            } else {
                let (c, a, b) = (
                    f32::from_bits(c as u32),
                    f32::from_bits(a as u32),
                    f32::from_bits(b as u32),
                );
                u64::from(if sub {
                    (-a).mul_add(b, c).to_bits()
                } else {
                    a.mul_add(b, c).to_bits()
                })
            }
        } else {
            unreachable!("model_fp needs an operation")
        };
        let _ = f64_bits;
        lane_set(&mut out, element, lane, value);
    }
    ZReg::from_bytes(&out)
}

// Simple exact floating-point values at every lane, so FPSR stays zero.
fn fp_seed(vl: u32, size: SveSize) -> CpuState {
    let mut state = seed(vl);
    let element = size.bytes() as usize;
    let values: [f64; 8] = [1.0, 2.0, 4.0, 0.5, 8.0, 0.25, 16.0, 0.125];
    let count = Z_BYTES / element;
    for reg in 0..32 {
        let mut bytes = state.z[reg].to_bytes();
        for lane in 0..count {
            let value = values[(lane + reg) % values.len()];
            if size == SveSize::D {
                lane_set(&mut bytes, element, lane, value.to_bits());
            } else {
                lane_set(
                    &mut bytes,
                    element,
                    lane,
                    u64::from((value as f32).to_bits()),
                );
            }
        }
        state.z[reg] = ZReg::from_bytes(&bytes);
    }
    state
}

// ---------------------------------------------------------------------------
// Integer cases
// ---------------------------------------------------------------------------

#[test]
fn integer_add_sub_model_at_every_vl() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            for sub in [false, true] {
                let word = arith_word(size, 5, 2, 3, sub);
                let expected = model_unpredicated(&state, size, 2, 3, sub, vl);
                check_case(
                    &format!("add/sub {size:?} vl {vl} sub {sub}"),
                    &[word, SVC],
                    &state,
                    Some((5, expected)),
                    true,
                );
            }
        }
    }
}

#[test]
fn predicated_integer_model_at_every_vl() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            for (key, name) in [
                (PRED_ADD, "add"),
                (PRED_SUB, "sub"),
                (PRED_AND, "and"),
                (PRED_ORR, "orr"),
                (PRED_EOR, "eor"),
            ] {
                let word = pred_word(key, size, 2, 3, 5);
                let expected = model_predicated(&state, size, 5, 3, 2, key, vl);
                check_case(
                    &format!("{name} {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    Some((5, expected)),
                    true,
                );
            }
        }
    }
}

#[test]
fn sve2_predicate_integer_model_at_every_vl() {
    // SMAX/SMIN/UMAX/UMIN/MUL are the destructive, merging SVE2 integer binary forms. The
    // destination is also the first source, so the model reads its old value.
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            for (key, name) in [
                (PRED_SMAX, "smax"),
                (PRED_SMIN, "smin"),
                (PRED_UMAX, "umax"),
                (PRED_UMIN, "umin"),
                (PRED_MUL, "mul"),
            ] {
                let word = pred_word(key, size, 2, 3, 5);
                let sub_key = match key {
                    PRED_SMAX => 0,
                    PRED_SMIN => 1,
                    PRED_UMAX => 2,
                    PRED_UMIN => 3,
                    _ => 4,
                };
                let expected = model_pred_binary(&state, size, 5, 3, 2, sub_key, vl);
                check_case(
                    &format!("{name} {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    Some((5, expected)),
                    true,
                );
            }
        }
    }
}

#[test]
fn unpredicated_mul_model_at_every_vl() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            let word = mul_vec_word(size, 5, 2, 3);
            let element = size.bytes() as usize;
            let mut expected = [0u8; Z_BYTES];
            let a = state.z[2].to_bytes();
            let b = state.z[3].to_bytes();
            for lane in 0..lanes(vl, size) {
                let product = lane_get(&a, element, lane).wrapping_mul(lane_get(&b, element, lane));
                lane_set(&mut expected, element, lane, product);
            }
            check_case(
                &format!("mul {size:?} vl {vl}"),
                &[word, SVC],
                &state,
                Some((5, ZReg::from_bytes(&expected))),
                true,
            );
        }
    }
}

#[test]
fn mla_mls_model_at_every_vl() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            for (sub, name) in [(false, "mla"), (true, "mls")] {
                let word = mla_word(size, 1, 5, 2, 3, sub);
                let expected = model_pred_mla(&state, size, 5, 2, 3, 1, sub, vl);
                check_case(
                    &format!("{name} {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    Some((5, expected)),
                    true,
                );
            }
        }
    }
}

#[test]
fn compare_register_model_at_every_vl() {
    // CMPEQ/CMPGT/CMPGE write a predicate and NZCV. The per-lane model fixes the predicate
    // bits; the compiled region is compared with T0 for both the predicate and the flags.
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            for (kind, name) in [(0, "cmpeq"), (1, "cmpgt"), (2, "cmpge")] {
                let word = cmp_word(kind, size, 3, 4, 5, 6);
                let expected = model_cmp_predicate(&state, size, 4, 5, 6, kind, vl);
                let mut source = test_memory();
                install(&mut source, &[word, SVC]);
                let t0 = t0_run(&source, &state);
                assert_eq!(
                    t0.p[3].words, expected.words,
                    "{name} {size:?} vl {vl}: T0 disagrees with the predicate model"
                );
                check_case(
                    &format!("{name} {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    None,
                    true,
                );
            }
        }
    }
}

#[test]
fn compare_flags_follow_the_governing_predicate() {
    // PredTest only sees the elements selected by Pg: N from the first active result bit, C
    // from the last, Z from any, V clear. Empty, all-active and single-bit masks exercise the
    // boundary cases the random seed rarely reaches.
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let element = size.bytes() as usize;
            let count = lanes(vl, size);
            let mut first = PReg::ZERO;
            first.set_bit(0, true);
            let mut last = PReg::ZERO;
            last.set_bit(((count - 1) * element) as u32, true);
            for (mask_label, mask) in [
                ("empty", PReg::ZERO),
                ("all", PReg::ALL),
                ("first", first),
                ("last", last),
            ] {
                let mut state = seed(vl);
                state.p[4] = mask;
                for (kind, name) in [(0, "cmpeq"), (1, "cmpgt"), (2, "cmpge")] {
                    let word = cmp_word(kind, size, 3, 4, 5, 6);
                    check_case(
                        &format!("{name} flags {mask_label} {size:?} vl {vl}"),
                        &[word, SVC],
                        &state,
                        None,
                        true,
                    );
                }
            }
        }
    }
}

#[test]
fn indexed_integer_model_at_every_vl() {
    // MUL/MLA/MLS by element: the selected Zm element of each 128-bit segment is broadcast
    // over that segment, and the destination is the accumulator for the MLA/MLS forms.
    for vl in VLS {
        for size in [SveSize::H, SveSize::S, SveSize::D] {
            let element = size.bytes() as usize;
            let per_segment = 128 / (element * 8);
            let state = seed(vl);
            for index in 0..per_segment {
                for (op, name) in [(0, "mul"), (1, "mla"), (2, "mls")] {
                    let word = indexed_int_word(op, size, index as u32, 5, 2, 3);
                    let expected = model_indexed(&state, size, 5, 2, 3, index, op, vl);
                    check_case(
                        &format!("{name} {size:?} index {index} vl {vl}"),
                        &[word, SVC],
                        &state,
                        Some((5, expected)),
                        true,
                    );
                }
            }
        }
    }
}

#[test]
fn shift_immediate_model_at_every_vl() {
    // LSL/LSR/ASR by immediate: unpredicated (zero above the VL) and predicated merging.
    // The right shifts also cover the architectural shift-by-element-width case.
    for vl in VLS {
        for size in [SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            let bits = size.bytes() * 8;
            for kind in 0..3u32 {
                let shifts: &[u32] = if kind == 0 {
                    &[0, 1, bits / 2, bits - 1]
                } else {
                    &[1, bits / 2, bits - 1, bits]
                };
                for &shift in shifts {
                    let word = shift_imm_word(kind, size, shift, 5, 3);
                    let expected = model_shift(&state, size, 5, 3, None, kind, shift, vl);
                    check_case(
                        &format!("shift {kind} {size:?} #{shift} vl {vl}"),
                        &[word, SVC],
                        &state,
                        Some((5, expected)),
                        true,
                    );

                    let word = pred_shift_word(kind, size, shift, 2, 5);
                    let expected = model_shift(&state, size, 5, 5, Some(2), kind, shift, vl);
                    check_case(
                        &format!("pred shift {kind} {size:?} #{shift} vl {vl}"),
                        &[word, SVC],
                        &state,
                        Some((5, expected)),
                        true,
                    );
                }
            }
        }
    }
}

#[test]
fn sel_and_dup_model_at_every_vl() {
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            // Pg 9 exercises the four-bit predicate field SEL is allowed to use.
            let word = sel_word(size, 9, 2, 3, 5);
            let expected = model_sel(&state, size, 9, 2, 3, vl);
            check_case(
                &format!("sel {size:?} vl {vl}"),
                &[word, SVC],
                &state,
                Some((5, expected)),
                true,
            );

            let word = dup_word(size, 7, 5);
            let expected = model_dup(&state, size, 7, vl);
            check_case(
                &format!("dup {size:?} vl {vl}"),
                &[word, SVC],
                &state,
                Some((5, expected)),
                true,
            );
        }
    }
}

#[test]
fn unpredicated_logical_model_at_every_vl() {
    // AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D is a whole-register bitwise operation with no element
    // size and no predicate; the descriptor kinds must reproduce T0 byte for byte.
    for vl in VLS {
        for (op, name) in [(0u32, "and"), (1, "orr"), (2, "eor"), (3, "bic")] {
            let mut state = seed(vl);
            // Make every 64-bit lane distinct so an element-size mistake is visible.
            for reg in 0..32 {
                let mut bytes = state.z[reg].to_bytes();
                for lane in 0..(vl / 64) as usize {
                    let value = (0x00ff_00ff_00ff_00ffu64)
                        .wrapping_add((reg as u64) << 56)
                        .wrapping_add((lane as u64).wrapping_mul(0x0101_0101_0101_0101));
                    lane_set(&mut bytes, 8, lane, value);
                }
                state.z[reg] = ZReg::from_bytes(&bytes);
            }
            let word = logical_word(op, 5, 2, 3);
            let expected = model_logical(&state, 2, 3, op, vl);
            check_case(
                &format!("{name} {name}.d vl {vl}"),
                &[word, SVC],
                &state,
                Some((5, expected)),
                true,
            );
        }
    }

    // Aliasing destinations and the MOV alias (ORR Zd, Zn, Zn).
    for vl in VLS {
        let state = seed(vl);
        for (word, label) in [
            (logical_word(0, 2, 2, 3), "and alias lhs"),
            (logical_word(3, 3, 2, 3), "bic alias rhs"),
            (logical_word(1, 4, 3, 3), "mov alias"),
        ] {
            check_case(
                &format!("{label} vl {vl}"),
                &[word, SVC],
                &state,
                None,
                true,
            );
        }
    }
}

#[test]
fn unpredicated_logical_immediate_model_at_every_vl() {
    // (op, n, immr, imms, value, name): the immediate comes from the raw instruction word, so
    // the descriptor only carries the destination and the operation kind.
    let immediates = [
        (
            2u32,
            1u32,
            0u32,
            7u32,
            0x0000_0000_0000_00ffu64,
            "and.d #0xff",
        ),
        (0, 1, 0, 7, 0x0000_0000_0000_00ff, "orr.d #0xff"),
        (1, 1, 0, 7, 0x0000_0000_0000_00ff, "eor.d #0xff"),
        (2, 0, 0, 7, 0x0000_00ff_0000_00ff, "and.s #0xff"),
        (2, 0, 0, 0x3c, 0x5555_5555_5555_5555, "and.b #0x55"),
        (2, 0, 0, 0x27, 0x00ff_00ff_00ff_00ff, "and.h #0xff"),
        (2, 1, 63, 62, 0xffff_ffff_ffff_fffe, "and.d ~1"),
        (0, 1, 56, 55, 0xffff_ffff_ffff_ff00, "orn.d #0xff"),
        (1, 1, 56, 55, 0xffff_ffff_ffff_ff00, "eon.d #0xff"),
    ];
    for vl in VLS {
        for (op, n, immr, imms, imm, name) in immediates {
            let mut state = seed(vl);
            let mut bytes = state.z[5].to_bytes();
            for lane in 0..(vl / 64) as usize {
                lane_set(
                    &mut bytes,
                    8,
                    lane,
                    0xffff_ffff_ffff_ffffu64 ^ ((lane as u64) << 17),
                );
            }
            state.z[5] = ZReg::from_bytes(&bytes);
            let word = logical_imm_word(op, n, immr, imms, 5);
            let expected = model_logical_imm(&state, 5, imm, op, vl);
            check_case(
                &format!("{name} vl {vl}"),
                &[word, SVC],
                &state,
                Some((5, expected)),
                true,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Floating-point cases
// ---------------------------------------------------------------------------

#[test]
fn floating_point_model_at_every_vl() {
    for vl in VLS {
        for size in [SveSize::S, SveSize::D] {
            let state = fp_seed(vl, size);
            // Unpredicated FADD/FSUB/FMUL.
            for (op, name) in [(0, "fadd"), (1, "fsub"), (2, "fmul")] {
                let word = fp_arith_word(op, size, 5, 2, 3);
                let expected = model_fp(&state, size, Some((op, 5, 2, 3)), None, vl);
                check_case(
                    &format!("{name} {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    Some((5, expected)),
                    true,
                );
            }
            // Predicated FADD/FSUB/FMUL/FDIV (merging).
            for (op, name) in [(0, "fadd"), (1, "fsub"), (2, "fmul"), (0xD, "fdiv")] {
                let word = fp_pred_word(op, size, 1, 3, 5);
                let _ = word;
                let expected = {
                    // The merging model: only active lanes take op(old, Zm).
                    let element = size.bytes() as usize;
                    let mut out = state.z[5].to_bytes();
                    let b = state.z[3].to_bytes();
                    for lane in 0..lanes(vl, size) {
                        if !state.p[1].bit((lane * element) as u32) {
                            continue;
                        }
                        let a = lane_get(&out, element, lane);
                        let y = lane_get(&b, element, lane);
                        let value = if size == SveSize::D {
                            let (x, y) = (f64::from_bits(a), f64::from_bits(y));
                            match op {
                                0 => (x + y).to_bits(),
                                1 => (x - y).to_bits(),
                                2 => (x * y).to_bits(),
                                _ => (x / y).to_bits(),
                            }
                        } else {
                            let (x, y) = (f32::from_bits(a as u32), f32::from_bits(y as u32));
                            u64::from(match op {
                                0 => (x + y).to_bits(),
                                1 => (x - y).to_bits(),
                                2 => (x * y).to_bits(),
                                _ => (x / y).to_bits(),
                            })
                        };
                        lane_set(&mut out, element, lane, value);
                    }
                    ZReg::from_bytes(&out)
                };
                check_case(
                    &format!("{name} pred {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    Some((5, expected)),
                    true,
                );
            }
            // Predicated FMLA/FMLS.
            for (mls, name) in [(false, "fmla"), (true, "fmls")] {
                let word = fma_word(size, 1, 5, 2, 3, mls);
                let _ = word;
                let expected = {
                    let element = size.bytes() as usize;
                    let mut out = state.z[5].to_bytes();
                    let za = state.z[2].to_bytes();
                    let zm = state.z[3].to_bytes();
                    for lane in 0..lanes(vl, size) {
                        if !state.p[1].bit((lane * element) as u32) {
                            continue;
                        }
                        let c = lane_get(&out, element, lane);
                        let a = lane_get(&za, element, lane);
                        let b = lane_get(&zm, element, lane);
                        let value = if size == SveSize::D {
                            let (c, a, b) =
                                (f64::from_bits(c), f64::from_bits(a), f64::from_bits(b));
                            if mls {
                                (-a).mul_add(b, c).to_bits()
                            } else {
                                a.mul_add(b, c).to_bits()
                            }
                        } else {
                            let (c, a, b) = (
                                f32::from_bits(c as u32),
                                f32::from_bits(a as u32),
                                f32::from_bits(b as u32),
                            );
                            u64::from(if mls {
                                (-a).mul_add(b, c).to_bits()
                            } else {
                                a.mul_add(b, c).to_bits()
                            })
                        };
                        lane_set(&mut out, element, lane, value);
                    }
                    ZReg::from_bytes(&out)
                };
                check_case(
                    &format!("{name} {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    Some((5, expected)),
                    true,
                );
            }
        }
    }
}

#[test]
fn floating_point_nan_and_special_lanes_match_t0() {
    // Random bit patterns produce NaNs, infinities, zeros and subnormals. The architecture's
    // NaN priority (and its positive default NaN) must match T0 lane for lane. FPSR is excluded:
    // the native fast path, like the packed AdvSIMD slice, does not accumulate exception flags.
    for vl in VLS {
        for size in [SveSize::S, SveSize::D] {
            let mut state = seed(vl);
            let element = size.bytes() as usize;
            for reg in 0..32 {
                let mut bytes = state.z[reg].to_bytes();
                for lane in 0..Z_BYTES / element {
                    let value = if size == SveSize::D {
                        0x7FF8_0000_0000_0000u64
                            .wrapping_mul(reg as u64 + 3)
                            .wrapping_add((lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    } else {
                        u64::from(
                            (0x7FC0_0000u32)
                                .wrapping_mul(reg as u32 + 3)
                                .wrapping_add((lane as u32).wrapping_mul(0x9E37_79B9)),
                        )
                    };
                    lane_set(&mut bytes, element, lane, value);
                }
                state.z[reg] = ZReg::from_bytes(&bytes);
            }
            for (op, name) in [(0, "fadd"), (1, "fsub"), (2, "fmul")] {
                check_case(
                    &format!("nan fadd {name} {size:?} vl {vl}"),
                    &[fp_arith_word(op, size, 5, 2, 3), SVC],
                    &state,
                    None,
                    false,
                );
            }
            for (op, name) in [(0, "fadd"), (0xD, "fdiv")] {
                check_case(
                    &format!("nan pred {name} {size:?} vl {vl}"),
                    &[fp_pred_word(op, size, 3, 3, 5), SVC],
                    &state,
                    None,
                    false,
                );
            }
            check_case(
                &format!("nan fmla {size:?} vl {vl}"),
                &[fma_word(size, 3, 5, 2, 3, true), SVC],
                &state,
                None,
                false,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Lowering selection
// ---------------------------------------------------------------------------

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
fn the_hot_family_uses_the_native_helper_id() {
    let mut source = test_memory();
    install(
        &mut source,
        &[
            arith_word(SveSize::S, 0, 1, 2, false),
            pred_word(PRED_ADD, SveSize::S, 0, 1, 0),
            sel_word(SveSize::S, 0, 1, 2, 0),
            dup_word(SveSize::S, 1, 0),
            logical_word(3, 1, 2, 3),
            logical_imm_word(2, 1, 0, 7, 4),
            pred_word(PRED_SMAX, SveSize::S, 0, 1, 0),
            pred_word(PRED_MUL, SveSize::S, 0, 1, 0),
            mla_word(SveSize::S, 0, 1, 2, 3, false),
            mul_vec_word(SveSize::S, 1, 2, 3),
            cmp_word(1, SveSize::S, 0, 1, 2, 3),
            indexed_int_word(0, SveSize::S, 1, 1, 2, 3),
            shift_imm_word(0, SveSize::S, 1, 1, 2),
            pred_shift_word(2, SveSize::S, 1, 0, 1),
            fp_pred_word(2, SveSize::S, 0, 1, 0),
            fma_word(SveSize::S, 0, 1, 2, 3, false),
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
    assert!(
        helper_ids(&region).contains(&rox_t2::NATIVE_SVE_HELPER_ID),
        "the native id is used: {:?}",
        helper_ids(&region)
    );
    assert!(
        !helper_ids(&region).contains(&0),
        "no interpreter helper for the covered family: {:?}",
        helper_ids(&region)
    );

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
fn an_uncovered_sve_op_keeps_the_interpreter_helper() {
    let mut source = test_memory();
    install(&mut source, &[FP_MAX | (2 << 22), SVC]);
    let state = seed(256);
    let region = lift(
        &source,
        RegionConfig {
            sve_native: true,
            ..RegionConfig::default()
        },
    );
    assert_eq!(helper_ids(&region), vec![0], "FMAX stays on the helper");
    let t0 = t0_run(&source, &state);
    for kind in ALLOCATORS {
        let t2 = t2_run(&source, &state, kind, RegionConfig::default());
        assert_same(&format!("fmax {}", kind.name()), &t0, &t2, true);
    }
}

#[test]
fn the_helper_switch_still_refuses_the_whole_region() {
    let mut source = test_memory();
    install(&mut source, &[arith_word(SveSize::S, 0, 1, 2, false), SVC]);
    let error = lift_region(
        &source,
        CODE,
        PERSONA,
        RegionConfig {
            sve_helpers: false,
            ..RegionConfig::default()
        },
    )
    .expect_err("SVE is refused when the helper switch is off");
    assert!(matches!(error, LiftError::Unsupported { .. }));
}

// ---------------------------------------------------------------------------
// Cost
// ---------------------------------------------------------------------------

/// A loop of the native integer form: add, pointer bump, compare, branch.
fn loop_words(limit: u32) -> Vec<u32> {
    let cmp = 0xF100_001F | ((limit & 0xfff) << 10);
    vec![
        arith_word(SveSize::S, 0, 1, 2, false),
        0x9100_0400, // add x0, x0, #1
        cmp,         // cmp x0, #limit
        0x54FF_FFA1, // b.ne 0
        SVC,
    ]
}

fn region_cost(limit: u32, config: RegionConfig) -> (Duration, Duration, Duration, u64) {
    let mut source = test_memory();
    install(&mut source, &loop_words(limit));
    let mut state = seed(2048);
    state.x[0] = 0;
    let region = lift(&source, config);
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut best_t0 = Duration::MAX;
    let mut best_native = Duration::MAX;
    let mut best_helper = Duration::MAX;
    let helper_region = lift(
        &source,
        RegionConfig {
            sve_native: false,
            ..RegionConfig::default()
        },
    );
    let helper_compiled = compile(&helper_region, AllocKind::LinearScan);
    let helper_runner = CompiledRunner::new(&helper_compiled).expect("runner");
    for _ in 0..20 {
        let mem = source.clone();
        let start = Instant::now();
        let t0 = t0_run(&mem, &state);
        best_t0 = best_t0.min(start.elapsed());
        assert_eq!(t0.x[0], u64::from(limit));

        let mut mem = source.clone();
        let mut run = state;
        let start = Instant::now();
        let exit = runner.run(&mut run, &mut mem.bytes);
        best_native = best_native.min(start.elapsed());
        assert_eq!(exit.reason, ExitReason::Syscall);
        assert_eq!(run.x[0], u64::from(limit));

        let mut mem = source.clone();
        let mut run = state;
        let start = Instant::now();
        let exit = helper_runner.run(&mut run, &mut mem.bytes);
        best_helper = best_helper.min(start.elapsed());
        assert_eq!(exit.reason, ExitReason::Syscall);
        assert_eq!(run.x[0], u64::from(limit));
    }
    let instructions = u64::from(limit) * 4;
    (best_t0, best_native, best_helper, instructions)
}

#[test]
fn sve_native_benchmark() {
    // The loop's compare uses a 12-bit immediate, so the limit must fit it.
    let limit = 4000;
    let (t0, native, helper, instructions) = region_cost(limit, RegionConfig::default());
    let per = |elapsed: Duration| elapsed.as_nanos() as f64 / instructions as f64;
    eprintln!(
        "SVE native benchmark ({instructions} guest instructions, VL 2048, one native SVE add per iteration):\n  \
         T0            {:>9.2} ns/instr  ({t0:?})\n  \
         T2 helper     {:>9.2} ns/instr  ({helper:?})\n  \
         T2 native     {:>9.2} ns/instr  ({native:?})\n  \
         native/helper {:>9.2}x   native/T0 {:.2}x",
        per(t0),
        per(helper),
        per(native),
        helper.as_nanos() as f64 / native.as_nanos() as f64,
        t0.as_nanos() as f64 / native.as_nanos() as f64,
    );
    assert!(
        native < t0,
        "the native region ({native:?}) must beat T0 ({t0:?})"
    );
}

#[test]
fn aliasing_destinations_match_t0() {
    // Destructive SVE forms commonly name the destination as a source. The chunk loop reads
    // and writes one 16-byte chunk at a time and zeroes the padding after the loop, so an
    // aliased source is never clobbered before it is read.
    for vl in VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let state = seed(vl);
            for word in [
                arith_word(size, 2, 2, 3, false),
                arith_word(size, 3, 2, 3, true),
                pred_word(PRED_ADD, size, 1, 3, 3),
                pred_word(PRED_EOR, size, 1, 2, 2),
                pred_word(PRED_SMAX, size, 1, 3, 3),
                pred_word(PRED_UMIN, size, 1, 2, 2),
                pred_word(PRED_MUL, size, 1, 3, 3),
                mla_word(size, 1, 2, 2, 3, false),
                mla_word(size, 1, 3, 2, 3, true),
                mul_vec_word(size, 2, 2, 3),
                mul_vec_word(size, 3, 2, 3),
                sel_word(size, 4, 2, 3, 2),
            ] {
                check_case(
                    &format!("alias {word:#010x} {size:?} vl {vl}"),
                    &[word, SVC],
                    &state,
                    None,
                    true,
                );
            }

            // A compare whose destination predicate is also its governing predicate must
            // read the old mask before it writes the result.
            let word = cmp_word(0, size, 3, 3, 2, 3);
            check_case(
                &format!("alias cmp {word:#010x} {size:?} vl {vl}"),
                &[word, SVC],
                &state,
                None,
                true,
            );

            if size != SveSize::B {
                for (op, name) in [(0, "mul"), (1, "mla"), (2, "mls")] {
                    // Destination aliases both the vector source and the indexed source.
                    let word = indexed_int_word(op, size, 1, 3, 3, 3);
                    check_case(
                        &format!("alias indexed {name} {size:?} vl {vl}"),
                        &[word, SVC],
                        &state,
                        None,
                        true,
                    );
                }
            }

            if matches!(size, SveSize::S | SveSize::D) {
                let fp = fp_seed(vl, size);
                for word in [
                    fp_arith_word(0, size, 2, 2, 3),
                    fp_arith_word(2, size, 3, 2, 3),
                    fp_pred_word(0, size, 1, 3, 3),
                    fp_pred_word(0xD, size, 1, 2, 2),
                    fma_word(size, 1, 2, 2, 3, false),
                    fma_word(size, 1, 3, 2, 3, true),
                ] {
                    check_case(
                        &format!("alias fp {word:#010x} {size:?} vl {vl}"),
                        &[word, SVC],
                        &fp,
                        None,
                        true,
                    );
                }
            }
        }
    }
}

#[test]
fn a_non_default_fpcr_falls_back_to_t0() {
    // The native floating-point path implements the default environment only. Any other FPCR
    // makes the step return "not handled", so the region takes the helper block's unbound
    // dispatch exit and the dispatcher re-executes exactly that instruction in T0.
    let mut source = test_memory();
    let word = fp_arith_word(0, SveSize::S, 5, 2, 3);
    install(&mut source, &[word, SVC]);
    let mut state = fp_seed(512, SveSize::S);
    state.fpcr = 1 << 24; // FPCR.FZ
    let t0 = t0_run(&source, &state);
    let region = lift(&source, RegionConfig::default());
    let compiled = compile(&region, AllocKind::LinearScan);
    let runner = CompiledRunner::new(&compiled).expect("runner");
    let mut mem = source.clone();
    let mut run = state;
    let exit = runner.run(&mut run, &mut mem.bytes);
    assert_eq!(exit.reason, ExitReason::Dispatch);
    // The vector state is untouched by the fallback exit.
    for reg in 0..32 {
        assert_eq!(run.z[reg].to_bytes(), state.z[reg].to_bytes());
    }
    // Finishing the instruction in T0 at the block's PC reproduces the reference run.
    let mut t0_mem = source.clone();
    rox_interp::step(&mut run, &mut t0_mem).expect("T0 executes the SVE instruction");
    match rox_interp::step(&mut run, &mut t0_mem) {
        Err(Trap::Syscall { .. }) => {}
        other => panic!("expected the SVC trap, got {other:?}"),
    }
    for reg in 0..32 {
        assert_eq!(run.z[reg].to_bytes(), t0.z[reg].to_bytes(), "z{reg}");
    }
}
