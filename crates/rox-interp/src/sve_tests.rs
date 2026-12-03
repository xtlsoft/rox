//! T0 tests for the SVE integer subset: hand-encoded instruction words, executed through the
//! real decoder so decode and execute are pinned together.
//!
//! Predicate bits are byte-lane indexed: element e of size T is controlled by bit e * (T / 8).

use super::*;
use crate::sve::z_segment;
use rox_a64::{
    Inst, Persona, Reg, Sve2IntOp, Sve2ShiftKind, Sve2WideIndexedOp, Sve2XtnOp, SveCmpKind,
    SvePredOp, SveSize, decode,
};
use rox_mem::FlatMemory;
use rox_state::{CpuState, PREG_MASK, PReg, SVCR_SM, ZReg};

extern crate std;
use std::vec::Vec;

const PC: u64 = 0x1000;
const DATA: u64 = 0x2000;

fn new_state() -> CpuState {
    let mut s = CpuState::new();
    s.pc = PC;
    s
}

fn mem() -> FlatMemory {
    FlatMemory::new(0x1_0000)
}

fn step_word(s: &mut CpuState, m: &mut FlatMemory, word: u32) -> ExecResult {
    let pc = s.pc;
    let inst = decode(word, pc, &Persona::MAX);
    execute(s, m, &inst)
}

/// Element count of one vector at the implemented VL.
fn lanes(size: SveSize) -> u32 {
    32 / size.bytes()
}

/// Predicate bit for element `e` of `size`.
fn bit(size: SveSize, e: u32) -> u32 {
    1 << (e * size.bytes())
}

/// Mask of the low element bits.
fn lane_mask(size: SveSize) -> u64 {
    match size {
        SveSize::B => 0xff,
        SveSize::H => 0xffff,
        SveSize::S => 0xffff_ffff,
        SveSize::D => u64::MAX,
    }
}

/// Reinterpret an element as a signed value of its own width.
fn signed_lane(value: u64, size: SveSize) -> i128 {
    match size {
        SveSize::B => i128::from(value as u8 as i8),
        SveSize::H => i128::from(value as u16 as i16),
        SveSize::S => i128::from(value as u32 as i32),
        SveSize::D => i128::from(value as i64),
    }
}

fn fill(s: &mut CpuState, r: Reg, size: SveSize, base: u64, step: u64) {
    for e in 0..lanes(size) {
        s.set_z_lane(r, size, e, base.wrapping_add(step.wrapping_mul(e as u64)));
    }
}

fn pred_word(base: u32, size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    base | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

/// SEL. MOV Zdn.T, Pg/M, Zm.T is the alias with the inactive source equal to Zdn.
fn sel_word(size: SveSize, zdn: u32, pg: u32, zn: u32, inactive: u32) -> u32 {
    0x0520_C000 | (size.log2_bytes() << 22) | (inactive << 16) | (pg << 10) | (zn << 5) | zdn
}

fn mov_word(size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    sel_word(size, zdn, pg, zm, zdn)
}

fn movprfx_word(zdn: u32, zm: u32) -> u32 {
    0x0420_BC00 | (zm << 5) | zdn
}

fn movprfx_pred_word(size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    0x0410_2000 | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

fn dup_word(size: SveSize, zdn: u32, rn: u32) -> u32 {
    0x0520_3800 | (size.log2_bytes() << 22) | (rn << 5) | zdn
}

fn cnt_word(size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    0x041A_A000 | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

fn count_scalar_word(size: SveSize, rd: u32, pattern: u32, mul: u32) -> u32 {
    0x0420_E000 | (size.log2_bytes() << 22) | ((mul - 1) << 16) | (pattern << 5) | rd
}

fn incdec_word(size: SveSize, rd: u32, pattern: u32, mul: u32, dec: bool) -> u32 {
    0x0430_E000
        | (size.log2_bytes() << 22)
        | ((mul - 1) << 16)
        | (pattern << 5)
        | if dec { 0x400 } else { 0 }
        | rd
}

fn add_imm_word(size: SveSize, zdn: u32, imm: u32, shift8: bool, sub: bool) -> u32 {
    0x2520_C000
        | (size.log2_bytes() << 22)
        | if shift8 { 0x2000 } else { 0 }
        | if sub { 0x1_0000 } else { 0 }
        | (imm << 5)
        | zdn
}

/// One of the SVE2 predicated binary groups (SMAX is the base; the group bits select the op).
fn sve2_binary_word(base: u32, size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    base | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

fn sve2_sat_word(unsigned: bool, size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    (if unsigned { 0x4419_8000 } else { 0x4418_8000 })
        | (size.log2_bytes() << 22)
        | (pg << 10)
        | (zm << 5)
        | zdn
}

fn sve2_sat_sub_word(unsigned: bool, size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    (if unsigned { 0x441B_8000 } else { 0x441A_8000 })
        | (size.log2_bytes() << 22)
        | (pg << 10)
        | (zm << 5)
        | zdn
}

fn sve2_unary_sat_word(neg: bool, size: SveSize, zdn: u32, pg: u32, zn: u32) -> u32 {
    (if neg { 0x4409_A000 } else { 0x4408_A000 })
        | (size.log2_bytes() << 22)
        | (pg << 10)
        | (zn << 5)
        | zdn
}

fn sve2_mulh_word(rounding: bool, size: SveSize, zd: u32, zn: u32, zm: u32) -> u32 {
    (if rounding { 0x0420_7400 } else { 0x0420_7000 })
        | (size.log2_bytes() << 22)
        | (zm << 16)
        | (zn << 5)
        | zd
}

fn sve2_shift_reg_word(size: SveSize, kind: Sve2ShiftKind, zdn: u32, pg: u32, zm: u32) -> u32 {
    let base = match kind {
        Sve2ShiftKind::Asr => 0x0410_8000,
        Sve2ShiftKind::Lsr => 0x0411_8000,
        Sve2ShiftKind::Lsl => 0x0413_8000,
    };
    base | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

fn sve_cmp_word(kind: SveCmpKind, size: SveSize, pd: u32, pg: u32, zn: u32, zm: u32) -> u32 {
    let base = match kind {
        SveCmpKind::Eq => 0x2400_A000,
        SveCmpKind::Gt => 0x2400_8010,
        SveCmpKind::Ge => 0x2400_8000,
        SveCmpKind::Ne | SveCmpKind::Lt | SveCmpKind::Le => {
            unreachable!("no register encoding for this compare kind")
        }
    };
    base | (size.log2_bytes() << 22) | (pg << 10) | (zm << 16) | (zn << 5) | pd
}

/// `CMPGE/CMPGT/CMPLT/CMPLE/CMPEQ/CMPNE Pd.T, Pg/Z, Zn.T, #imm`.
fn sve_cmp_imm_word(kind: SveCmpKind, size: SveSize, pd: u32, pg: u32, zn: u32, imm: i32) -> u32 {
    let base = match kind {
        SveCmpKind::Ge => 0x2500_0000,
        SveCmpKind::Gt => 0x2500_0010,
        SveCmpKind::Lt => 0x2500_2000,
        SveCmpKind::Le => 0x2500_2010,
        SveCmpKind::Eq => 0x2500_8000,
        SveCmpKind::Ne => 0x2500_8010,
    };
    base | (size.log2_bytes() << 22) | (((imm as u32) & 0x1f) << 16) | (pg << 10) | (zn << 5) | pd
}

/// `SMAX/SMIN/UMAX/UMIN Zdn.T, Zdn.T, #imm8`.
fn sve2_minmax_imm_word(op: u32, size: SveSize, zdn: u32, imm: u8) -> u32 {
    0x2528_C000 | (size.log2_bytes() << 22) | (u32::from(imm) << 5) | op | zdn
}

/// `MLA/MLS Zdn.T, Pg/M, Zn.T, Zm.T` and `MAD Zdn.T, Pg/M, Zm.T, Za.T`.
fn sve2_mla_word(size: SveSize, zdn: u32, pg: u32, zn: u32, zm: u32, sub: bool) -> u32 {
    (if sub { 0x0400_6000 } else { 0x0400_4000 })
        | (size.log2_bytes() << 22)
        | (zm << 16)
        | (pg << 10)
        | (zn << 5)
        | zdn
}

fn sve2_mad_word(size: SveSize, zdn: u32, pg: u32, zm: u32, za: u32) -> u32 {
    0x0400_C000 | (size.log2_bytes() << 22) | (zm << 16) | (pg << 10) | (za << 5) | zdn
}

/// One of the SVE2 long (widening/narrowing) forms. `size` is the value of the 2-bit size field.
fn sve2_long_word(base: u32, size_bits: u32, zd: u32, zn: u32, zm: u32, top: bool) -> u32 {
    base | (size_bits << 22) | (zm << 16) | if top { 0x400 } else { 0 } | (zn << 5) | zd
}

fn sve2_extend_word(
    size: SveSize,
    source: SveSize,
    zdn: u32,
    pg: u32,
    zn: u32,
    unsigned: bool,
    merging: bool,
) -> u32 {
    let opcode = match (source, unsigned) {
        (SveSize::B, false) => 0x0410_A000,
        (SveSize::B, true) => 0x0411_A000,
        (SveSize::H, false) => 0x0412_A000,
        (SveSize::H, true) => 0x0413_A000,
        (SveSize::S, false) => 0x0414_A000,
        (SveSize::S, true) => 0x0415_A000,
        (SveSize::D, _) => unreachable!(),
    };
    let opcode = if merging { opcode } else { opcode - 0x10_0000 };
    opcode | (size.log2_bytes() << 22) | (pg << 10) | (zn << 5) | zdn
}

fn tbl_word(size: SveSize, count: u8, zd: u32, zn: u32, zm: u32) -> u32 {
    (if count == 1 { 0x0520_3000 } else { 0x0520_2800 })
        | (size.log2_bytes() << 22)
        | (zm << 16)
        | (zn << 5)
        | zd
}

fn sve2_unary_word(neg: bool, size: SveSize, zdn: u32, pg: u32, zn: u32) -> u32 {
    (if neg { 0x0417_A000 } else { 0x0416_A000 })
        | (size.log2_bytes() << 22)
        | (pg << 10)
        | (zn << 5)
        | zdn
}

/// Encode the architectural `tsize:imm3` field for an immediate shift.
fn shift_encoded(size: SveSize, kind: Sve2ShiftKind, shift: u32) -> u32 {
    let esize = size.bits();
    match kind {
        Sve2ShiftKind::Lsl => esize + shift,
        Sve2ShiftKind::Lsr | Sve2ShiftKind::Asr => 2 * esize - shift,
    }
}

fn sve2_pred_shift_word(size: SveSize, kind: Sve2ShiftKind, shift: u32, zdn: u32, pg: u32) -> u32 {
    let encoded = shift_encoded(size, kind, shift);
    let base = match kind {
        Sve2ShiftKind::Asr => 0x0400_8000,
        Sve2ShiftKind::Lsr => 0x0401_8000,
        Sve2ShiftKind::Lsl => 0x0403_8000,
    };
    base | ((encoded >> 5) << 22)
        | (((encoded >> 3) & 3) << 8)
        | ((encoded & 7) << 5)
        | (pg << 10)
        | zdn
}

fn sve2_shift_word(size: SveSize, kind: Sve2ShiftKind, shift: u32, zd: u32, zn: u32) -> u32 {
    let encoded = shift_encoded(size, kind, shift);
    let base = match kind {
        Sve2ShiftKind::Asr => 0x0420_9000,
        Sve2ShiftKind::Lsr => 0x0420_9400,
        Sve2ShiftKind::Lsl => 0x0420_9C00,
    };
    base | ((encoded >> 5) << 22) | ((encoded & 0x1f) << 16) | (zn << 5) | zd
}

fn sve2_insert_word(size: SveSize, shift: u32, left: bool, zd: u32, zn: u32) -> u32 {
    let encoded = shift_encoded(
        size,
        if left {
            Sve2ShiftKind::Lsl
        } else {
            Sve2ShiftKind::Lsr
        },
        shift,
    );
    (if left { 0x4500_F400 } else { 0x4500_F000 })
        | ((encoded >> 5) << 22)
        | ((encoded & 0x1f) << 16)
        | (zn << 5)
        | zd
}

/// `SRSHR Zdn.T, Pg/M, Zdn.T, #shift`: predicated rounding shift right (destructive).
fn sve2_pred_shift_round_word(size: SveSize, shift: u32, zdn: u32, pg: u32) -> u32 {
    let encoded = shift_encoded(size, Sve2ShiftKind::Asr, shift);
    0x040C_8000
        | ((encoded >> 5) << 22)
        | (((encoded >> 3) & 3) << 8)
        | ((encoded & 7) << 5)
        | (pg << 10)
        | zdn
}

/// `SRSRA Zda.T, Zn.T, #shift`: unpredicated rounding shift right and accumulate.
fn sve2_shift_round_acc_word(size: SveSize, shift: u32, zda: u32, zn: u32) -> u32 {
    let encoded = shift_encoded(size, Sve2ShiftKind::Asr, shift);
    0x4500_E800 | ((encoded >> 5) << 22) | ((encoded & 0x1f) << 16) | (zn << 5) | zda
}

/// Architectural signed rounding right shift, used as the oracle in the tests below.
fn round_shift_expected(value: u64, size: SveSize, shift: u32) -> u64 {
    ((signed_lane(value, size) + (1i128 << (shift - 1))) >> shift) as u64 & lane_mask(size)
}

#[allow(clippy::too_many_arguments)]
fn while_word(
    size: SveSize,
    pd: u32,
    rn: u32,
    rm: u32,
    is_64: bool,
    unsigned: bool,
    or_equal: bool,
) -> u32 {
    0x2520_0400
        | (size.log2_bytes() << 22)
        | (rm << 16)
        | if is_64 { 0x1000 } else { 0 }
        | if unsigned { 0x800 } else { 0 }
        | if or_equal { 0x10 } else { 0 }
        | (rn << 5)
        | pd
}

fn ptest_word(pg: u32, pn: u32) -> u32 {
    0x2550_C000 | (pg << 10) | (pn << 5)
}

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn ldst_top(msize: SveSize, esize: SveSize) -> u32 {
    match (msize, esize) {
        (SveSize::B, SveSize::B) => 0xA400,
        (SveSize::B, SveSize::H) => 0xA420,
        (SveSize::B, SveSize::S) => 0xA440,
        (SveSize::B, SveSize::D) => 0xA460,
        (SveSize::H, SveSize::H) => 0xA4A0,
        (SveSize::H, SveSize::S) => 0xA4C0,
        (SveSize::H, SveSize::D) => 0xA4E0,
        (SveSize::S, SveSize::S) => 0xA540,
        (SveSize::S, SveSize::D) => 0xA560,
        (SveSize::D, SveSize::D) => 0xA5E0,
        _ => panic!("invalid SVE load/store element pair"),
    }
}

#[allow(clippy::too_many_arguments)]
fn ldst_imm_word(
    msize: SveSize,
    esize: SveSize,
    store: bool,
    imm: i8,
    pg: u32,
    rn: u32,
    zt: u32,
) -> u32 {
    (ldst_top(msize, esize) << 16)
        | if store { 0x4000_0000 } else { 0 }
        | (((imm as u32) & 0xf) << 16)
        | if store { 0xE000 } else { 0xA000 }
        | (pg << 10)
        | (rn << 5)
        | zt
}

#[allow(clippy::too_many_arguments)]
fn ldst_reg_word(
    msize: SveSize,
    esize: SveSize,
    store: bool,
    rm: u32,
    pg: u32,
    rn: u32,
    zt: u32,
) -> u32 {
    (ldst_top(msize, esize) << 16)
        | if store { 0x4000_0000 } else { 0 }
        | (rm << 16)
        | 0x4000
        | (pg << 10)
        | (rn << 5)
        | zt
}

fn flags(s: &CpuState) -> (bool, bool, bool, bool) {
    let f = s.nzcv();
    (f.n(), f.z(), f.c(), f.v())
}

#[test]
fn predicated_add_all_widths_and_masking() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(1, PREG_MASK);

    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        fill(&mut s, 2, size, 0x10, 1);
        fill(&mut s, 3, size, 1, 1);
        let before: Vec<u64> = (0..lanes(size)).map(|e| s.z_lane(2, size, e)).collect();
        let word = pred_word(0x0400_0000, size, 2, 1, 3);
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(size) {
            assert_eq!(
                s.z_lane(2, size, e),
                before[e as usize].wrapping_add(1 + e as u64),
                "{size:?} lane {e}"
            );
        }
    }

    // Only elements 1 and 3 of a .s vector are active; the rest must merge.
    let mask = bit(SveSize::S, 1) | bit(SveSize::S, 3);
    s.set_pr(2, mask);
    fill(&mut s, 4, SveSize::S, 0x1111_1111, 0);
    fill(&mut s, 5, SveSize::S, 0x1000_0000, 0);
    let before: Vec<u64> = (0..8).map(|e| s.z_lane(4, SveSize::S, e)).collect();
    step_word(&mut s, &mut m, pred_word(0x0400_0000, SveSize::S, 4, 2, 5)).unwrap();
    for e in 0..8 {
        let expected = if e == 1 || e == 3 {
            before[e as usize].wrapping_add(0x1000_0000)
        } else {
            before[e as usize]
        };
        assert_eq!(s.z_lane(4, SveSize::S, e), expected, "lane {e}");
    }

    // 32-bit elements wrap at their width, not at 64 bits.
    s.set_pr(0, PREG_MASK);
    s.set_z_lane(6, SveSize::S, 0, 0xffff_ffff);
    s.set_z_lane(7, SveSize::S, 0, 2);
    step_word(&mut s, &mut m, pred_word(0x0400_0000, SveSize::S, 6, 0, 7)).unwrap();
    assert_eq!(s.z_lane(6, SveSize::S, 0), 1);
}

#[test]
fn predicated_sub_logic_and_or_eor() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    let bases = [
        (0x0401_0000, SvePredOp::Sub),
        (0x041A_0000, SvePredOp::And),
        (0x0418_0000, SvePredOp::Orr),
        (0x0419_0000, SvePredOp::Eor),
    ];
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        for (base, op) in bases {
            for e in 0..lanes(size) {
                s.set_z_lane(8, size, e, 0x0f0f_0f0f_0f0f_0f0f);
                s.set_z_lane(9, size, e, 0x00ff_00ff_00ff_00ff);
            }
            let word = pred_word(base, size, 8, 0, 9);
            step_word(&mut s, &mut m, word).unwrap();
            for e in 0..lanes(size) {
                let a = 0x0f0f_0f0f_0f0f_0f0fu64 & mask_of(size);
                let b = 0x00ff_00ff_00ff_00ffu64 & mask_of(size);
                let expected = match op {
                    SvePredOp::Sub => a.wrapping_sub(b) & mask_of(size),
                    SvePredOp::And => a & b,
                    SvePredOp::Orr => a | b,
                    SvePredOp::Eor => a ^ b,
                    SvePredOp::Add => unreachable!(),
                };
                assert_eq!(s.z_lane(8, size, e), expected, "{op:?} {size:?} lane {e}");
            }
        }
    }

    // A zero predicate leaves every element alone.
    fill(&mut s, 10, SveSize::D, 0x1234, 1);
    let before: Vec<u64> = (0..4).map(|e| s.z_lane(10, SveSize::D, e)).collect();
    step_word(
        &mut s,
        &mut m,
        pred_word(0x0401_0000, SveSize::D, 10, 5, 11),
    )
    .unwrap();
    for e in 0..4 {
        assert_eq!(s.z_lane(10, SveSize::D, e), before[e as usize]);
    }
}

fn mask_of(size: SveSize) -> u64 {
    match size {
        SveSize::B => 0xff,
        SveSize::H => 0xffff,
        SveSize::S => 0xffff_ffff,
        SveSize::D => u64::MAX,
    }
}

#[test]
fn unpredicated_add_and_sub_all_widths() {
    let mut s = new_state();
    let mut m = mem();
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        fill(&mut s, 1, size, 0x10, 1);
        fill(&mut s, 2, size, 3, 1);
        let word = 0x0420_0000 | (size.log2_bytes() << 22) | (2 << 16) | (1 << 5);
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(size) {
            let a = 0x10u64.wrapping_add(e as u64) & mask_of(size);
            let b = 3u64.wrapping_add(e as u64) & mask_of(size);
            assert_eq!(s.z_lane(0, size, e), a.wrapping_add(b) & mask_of(size));
        }
        let word = 0x0420_0400 | (size.log2_bytes() << 22) | (2 << 16) | (1 << 5);
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(size) {
            let a = 0x10u64.wrapping_add(e as u64) & mask_of(size);
            let b = 3u64.wrapping_add(e as u64) & mask_of(size);
            assert_eq!(s.z_lane(0, size, e), a.wrapping_sub(b) & mask_of(size));
        }
    }
    // Destination may alias a source, and byte arithmetic wraps at eight bits.
    for e in 0..32 {
        s.set_z_lane(3, SveSize::B, e, 0xff);
        s.set_z_lane(4, SveSize::B, e, 2);
    }
    step_word(&mut s, &mut m, 0x0420_0000 | (4 << 16) | (3 << 5) | 3).unwrap();
    for e in 0..32 {
        assert_eq!(s.z_lane(3, SveSize::B, e), 1);
    }
}

#[test]
fn sve_writes_refresh_the_low_v_view() {
    let mut s = new_state();
    let mut m = mem();
    // Seed V0 with a pattern that the SVE write must replace in its low 128 bits only.
    s.set_vr(0, u128::MAX);
    fill(&mut s, 1, SveSize::D, 0x10, 0x0101_0101_0101_0101);
    fill(&mut s, 2, SveSize::D, 3, 0x0000_0000_0000_0001);
    // add z0.d, z1.d, z2.d
    step_word(
        &mut s,
        &mut m,
        0x0420_0000 | (3 << 22) | (2 << 16) | (1 << 5),
    )
    .unwrap();
    let mut expected = 0u128;
    for lane in 0..2 {
        expected |= u128::from(s.z_lane(0, SveSize::D, lane)) << (64 * lane);
    }
    assert_eq!(s.vr(0), expected, "the SVE write updates the V view");
    s.assert_vz_alias();

    // A predicated element write in the high half leaves the V view alone.
    let before = s.vr(1);
    s.set_z_lane(1, SveSize::D, 2, 0x1234_5678_9abc_def0);
    assert_eq!(s.vr(1), before);
    assert_eq!(s.z_lane(1, SveSize::D, 2), 0x1234_5678_9abc_def0);
    s.assert_vz_alias();
}

#[test]
fn unpredicated_logical_whole_register() {
    let mut s = new_state();
    let mut m = mem();
    // Check the full 2048-bit storage first; the VL sub-test below lowers the length.
    s.zcr_el1 = 15;
    // AND/ORR/EOR/BIC Zd.D, Zn.D, Zm.D: no element size, the whole register is replaced and
    // the storage above the live VL is zero.
    for (op, name) in [(0u32, "and"), (1, "orr"), (2, "eor"), (3, "bic")] {
        for e in 0..32u32 {
            s.set_z_lane(
                1,
                SveSize::D,
                e,
                0x00ff_00ff_00ff_00ffu64.wrapping_add(u64::from(e)),
            );
            s.set_z_lane(2, SveSize::D, e, 0x0f0f_0f0f_0f0f_0f0fu64 ^ u64::from(e));
        }
        let word = 0x0420_3000 | (op << 22) | (2 << 16) | (1 << 5);
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..32u32 {
            let a = 0x00ff_00ff_00ff_00ffu64.wrapping_add(u64::from(e));
            let b = 0x0f0f_0f0f_0f0f_0f0fu64 ^ u64::from(e);
            let want = match op {
                0 => a & b,
                1 => a | b,
                2 => a ^ b,
                _ => a & !b,
            };
            assert_eq!(s.z_lane(0, SveSize::D, e), want, "{name} lane {e}");
        }
    }

    // Destination aliasing: BIC Z1.D, Z2.D, Z1.D.
    for e in 0..32u32 {
        s.set_z_lane(1, SveSize::D, e, 0xffff_0000_ffff_0000u64);
        s.set_z_lane(2, SveSize::D, e, 0x00ff_00ff_00ff_00ffu64);
    }
    step_word(
        &mut s,
        &mut m,
        0x0420_3000 | (3 << 22) | (1 << 16) | (2 << 5) | 1,
    )
    .unwrap();
    for e in 0..32u32 {
        // z2 & !z1 = 0x00ff00ff00ff00ff & 0x0000ffff0000ffff.
        assert_eq!(
            s.z_lane(1, SveSize::D, e),
            0x0000_00ff_0000_00ff,
            "bic alias lane {e}"
        );
    }

    // ORR Zd.D, Zn.D, Zn.D is the assembler's MOV alias and copies the whole source.
    for e in 0..32u32 {
        s.set_z_lane(1, SveSize::D, e, 0x0123_4567_89ab_cdefu64 ^ u64::from(e));
    }
    step_word(&mut s, &mut m, 0x0461_3020 | 3).unwrap(); // mov z3.d, z1.d
    for e in 0..32u32 {
        assert_eq!(
            s.z_lane(3, SveSize::D, e),
            0x0123_4567_89ab_cdefu64 ^ u64::from(e),
            "mov alias lane {e}"
        );
    }

    // A 128-bit live VL writes two doubleword lanes and zeroes the 2048-bit storage above it.
    for e in 0..32u32 {
        s.set_z_lane(4, SveSize::D, e, u64::MAX);
        s.set_z_lane(5, SveSize::D, e, u64::MAX);
    }
    s.zcr_el1 = 0;
    step_word(&mut s, &mut m, 0x0420_3000 | (4 << 16) | (5 << 5) | 4).unwrap();
    let bytes = s.z[4].to_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        let want = if index < 16 { 0xff } else { 0 };
        assert_eq!(*byte, want, "byte {index} above the live VL");
    }
    s.zcr_el1 = 15;
}

#[test]
fn unpredicated_logical_immediate_whole_register() {
    let mut s = new_state();
    let mut m = mem();
    // Check the full 2048-bit storage first; the VL sub-test below lowers the length.
    s.zcr_el1 = 15;
    // AND Z0.D, Z0.D, #0xff: every 64-bit lane is masked.
    for e in 0..32u32 {
        s.set_z_lane(0, SveSize::D, e, 0xffff_ffff_ffff_ffff);
    }
    step_word(&mut s, &mut m, 0x0582_00e0).unwrap();
    for e in 0..32u32 {
        assert_eq!(s.z_lane(0, SveSize::D, e), 0xff, "and.d lane {e}");
    }

    // ORR and EOR with the same immediate.
    step_word(&mut s, &mut m, 0x0502_00e0).unwrap();
    for e in 0..32u32 {
        assert_eq!(s.z_lane(0, SveSize::D, e), 0xff, "orr.d lane {e}");
    }
    step_word(&mut s, &mut m, 0x0542_00e0).unwrap();
    for e in 0..32u32 {
        assert_eq!(s.z_lane(0, SveSize::D, e), 0x0, "eor.d lane {e}");
    }

    // ORN #0xff is ORR with the inverted immediate 0xffffffffffffff00.
    for e in 0..32u32 {
        s.set_z_lane(0, SveSize::D, e, 0x0123_4567_89ab_cdef);
    }
    step_word(&mut s, &mut m, 0x0503_c6e0).unwrap();
    for e in 0..32u32 {
        assert_eq!(
            s.z_lane(0, SveSize::D, e),
            0xffff_ffff_ffff_ffef,
            "orn lane {e}"
        );
    }
    for e in 0..32u32 {
        s.set_z_lane(0, SveSize::D, e, u64::MAX);
    }
    step_word(&mut s, &mut m, 0x0543_c6e0).unwrap(); // EON #0xff = EOR #~0xff
    for e in 0..32u32 {
        assert_eq!(s.z_lane(0, SveSize::D, e), 0xff, "eon lane {e}");
    }

    // The printed element size selects a repeating pattern, not a per-lane truncation:
    // .S #0xff repeats every 32 bits, so a 64-bit lane sees 0x000000ff000000ff.
    for e in 0..32u32 {
        s.set_z_lane(1, SveSize::D, e, u64::MAX);
    }
    step_word(&mut s, &mut m, 0x0580_00e0 | (1 << 5) | 1).unwrap(); // and z1.s, z1.s, #0xff
    for e in 0..32u32 {
        assert_eq!(
            s.z_lane(1, SveSize::D, e),
            0x0000_00ff_0000_00ff,
            "and.s lane {e}"
        );
    }

    // The destination is the source: a second AND composes with the first.
    step_word(&mut s, &mut m, 0x0582_00e0 | (1 << 5) | 1).unwrap(); // and z1.d, z1.d, #0xff
    for e in 0..32u32 {
        assert_eq!(s.z_lane(1, SveSize::D, e), 0xff, "and.d alias lane {e}");
    }

    // A 128-bit live VL zeroes the storage above it.
    for e in 0..32u32 {
        s.set_z_lane(2, SveSize::D, e, u64::MAX);
    }
    s.zcr_el1 = 0;
    step_word(&mut s, &mut m, 0x0582_00e0 | (2 << 5) | 2).unwrap();
    // AND #0xff only leaves the low byte of each doubleword lane set.
    let bytes = s.z[2].to_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        let want = if index == 0 || index == 8 { 0xff } else { 0 };
        assert_eq!(*byte, want, "immediate byte {index} above the live VL");
    }
    s.zcr_el1 = 15;
}

#[test]
fn sve2_divide_semantics_including_zero_and_overflow() {
    let mut s = new_state();
    let mut m = mem();
    s.zcr_el1 = 15;

    // SDIV .S: INT_MIN / -1 wraps to INT_MIN, division truncates towards zero and a zero
    // divisor yields zero.
    let dividend = [
        0x8000_0000u64,
        0xffff_fff9,
        7,
        1,
        0,
        0xffff_ffff,
        100,
        0x7fff_ffff,
    ];
    let divisor = [
        0xffff_ffffu64,
        2,
        0xffff_fffe,
        0,
        5,
        0xffff_ffff,
        7,
        0xffff_ffff,
    ];
    for (e, (&a, &b)) in dividend.iter().zip(divisor.iter()).enumerate() {
        s.set_z_lane(5, SveSize::S, e as u32, a);
        s.set_z_lane(5, SveSize::S, e as u32 + 8, 0xdead_beef);
        s.set_z_lane(21, SveSize::S, e as u32, b);
    }
    // Only the first eight elements are active, so the rest test the merging rule.
    let mut p5 = PReg::ZERO;
    for e in 0..8 {
        p5.set_bit(e * 4, true);
    }
    s.set_pred(5, p5);
    step_word(
        &mut s,
        &mut m,
        0x0494_0000 | (2 << 22) | (5 << 10) | (21 << 5) | 5,
    )
    .unwrap();
    let want = [
        0x8000_0000u64,
        0xffff_fffd,
        0xffff_fffd,
        0,
        0,
        1,
        14,
        0x8000_0001,
    ];
    for (e, &value) in want.iter().enumerate() {
        assert_eq!(s.z_lane(5, SveSize::S, e as u32), value, "sdiv lane {e}");
    }
    // Inactive lanes merge: the elements past the first eight keep their old value.
    for e in 8..16u32 {
        assert_eq!(s.z_lane(5, SveSize::S, e), 0xdead_beef, "sdiv merge {e}");
    }

    // UDIV .D: unsigned division, zero divisor yields zero.
    s.set_pred(1, PReg::ALL);
    s.set_z_lane(10, SveSize::D, 0, u64::MAX);
    s.set_z_lane(30, SveSize::D, 0, 3);
    s.set_z_lane(10, SveSize::D, 1, 5);
    s.set_z_lane(30, SveSize::D, 1, 0);
    s.set_z_lane(10, SveSize::D, 2, 0x8000_0000_0000_0000);
    s.set_z_lane(30, SveSize::D, 2, 2);
    step_word(
        &mut s,
        &mut m,
        0x0495_0000 | (3 << 22) | (1 << 10) | (30 << 5) | 10,
    )
    .unwrap();
    assert_eq!(s.z_lane(10, SveSize::D, 0), u64::MAX / 3);
    assert_eq!(s.z_lane(10, SveSize::D, 1), 0);
    assert_eq!(s.z_lane(10, SveSize::D, 2), 0x4000_0000_0000_0000);
}

#[test]
fn sve_compare_sets_nzcv_from_pred_test() {
    let mut s = new_state();
    let mut m = mem();
    // Every element of both sources is active; the predicate result is all-true, so PredTest
    // gives N = 1 (first bit), Z = 0, C = 0 (last bit set), V = 0.
    s.set_pred(0, PReg::ALL);
    for e in 0..(256 / 32) {
        s.set_z_lane(2, SveSize::S, e, 5);
        s.set_z_lane(3, SveSize::S, e, 1);
    }
    step_word(&mut s, &mut m, 0x2483_8051).unwrap(); // cmpgt p1.s, p0/z, z2.s, z3.s
    assert_eq!(s.nzcv, rox_state::NZCV_N, "cmpgt all true");

    // A compare that is false for every element: N = 0, Z = 1, C = 1.
    s.set_nzcv(rox_state::Nzcv::from_flags(false, false, false, false));
    for e in 0..(256 / 32) {
        s.set_z_lane(2, SveSize::S, e, 1);
        s.set_z_lane(3, SveSize::S, e, 5);
    }
    step_word(&mut s, &mut m, 0x2483_8051).unwrap(); // cmpgt p1.s, p0/z, z2.s, z3.s
    assert_eq!(
        s.nzcv,
        rox_state::NZCV_Z | rox_state::NZCV_C,
        "cmpgt all false"
    );

    // CMPNE (the register form the fuzzer found unallocated): equality inverted, and the
    // flags follow the same PredTest.
    s.set_nzcv(rox_state::Nzcv::from_flags(false, false, false, false));
    for e in 0..(256 / 32) {
        s.set_z_lane(2, SveSize::S, e, 7);
        s.set_z_lane(3, SveSize::S, e, 7);
    }
    step_word(&mut s, &mut m, 0x2483_a051).unwrap(); // cmpne p1.s, p0/z, z2.s, z3.s
    assert_eq!(s.nzcv, rox_state::NZCV_Z | rox_state::NZCV_C, "cmpne equal");

    // The immediate form sets the flags too (CMPGT #-5 with 0 > -5 everywhere).
    s.set_nzcv(rox_state::Nzcv::from_flags(false, false, false, false));
    for e in 0..(256 / 32) {
        s.set_z_lane(2, SveSize::S, e, 0);
    }
    step_word(&mut s, &mut m, 0x259b_0051).unwrap(); // cmpgt p1.s, p0/z, z2.s, #-5
    assert_eq!(s.nzcv, rox_state::NZCV_N, "cmpgt #-5");
}

#[test]
fn index_and_vector_incdec() {
    let mut s = new_state();
    let mut m = mem();
    s.set_wr(1, 0xffff_ffff); // -1
    s.set_wr(2, 2);
    s.set_wr(3, 7);
    s.set_wr(4, 0xffff_fffe); // -2

    // INDEX Z0.B, #5, #-3.
    step_word(&mut s, &mut m, 0x043d_40a0).unwrap();
    for (e, want) in [5u64, 2, 0xff, 0xfc, 0xf9].into_iter().enumerate() {
        assert_eq!(s.z_lane(0, SveSize::B, e as u32), want, "index ii lane {e}");
    }

    // INDEX Z1.B, W1, W2.
    step_word(&mut s, &mut m, 0x0422_4c21).unwrap();
    for (e, want) in [0xffu64, 1, 3, 5].into_iter().enumerate() {
        assert_eq!(s.z_lane(1, SveSize::B, e as u32), want, "index rr lane {e}");
    }

    // INDEX Z2.H, W3, #-2.
    step_word(&mut s, &mut m, 0x047e_4462).unwrap();
    for (e, want) in [7u64, 5, 3, 1, 0xffff, 0xfffd].into_iter().enumerate() {
        assert_eq!(s.z_lane(2, SveSize::H, e as u32), want, "index ri lane {e}");
    }

    // INDEX Z3.S, #3, W4.
    step_word(&mut s, &mut m, 0x04a4_4863).unwrap();
    for (e, want) in [3u64, 1, 0xffff_ffff, 0xffff_fffd].into_iter().enumerate() {
        assert_eq!(s.z_lane(3, SveSize::S, e as u32), want, "index ir lane {e}");
    }

    // INDEX Z4.D, #0, #1.
    step_word(&mut s, &mut m, 0x04e1_4004).unwrap();
    for e in 0..4 {
        assert_eq!(s.z_lane(4, SveSize::D, e), e as u64);
    }

    // INCD adds pattern.count(D) * 2 = 8 to every D element.
    step_word(&mut s, &mut m, 0x04e1_41e5).unwrap(); // index z5.d, #15, #1
    step_word(&mut s, &mut m, 0x04f1_c3e5).unwrap(); // incd z5.d, all, mul #2
    for e in 0..4 {
        assert_eq!(s.z_lane(5, SveSize::D, e), 23 + e as u64, "incd lane {e}");
    }

    // DECW with POW2 subtracts 8 from every S element.
    step_word(&mut s, &mut m, 0x04aa_4006).unwrap(); // index z6.s, #0, #10
    step_word(&mut s, &mut m, 0x04b0_c406).unwrap(); // decw z6.s, pow2
    for (e, want) in [0xffff_fff8u64, 2, 0x0c, 0x16, 0x20, 0x2a, 0x34, 0x3e]
        .into_iter()
        .enumerate()
    {
        assert_eq!(s.z_lane(6, SveSize::S, e as u32), want, "decw lane {e}");
    }

    // INCH with POW2, MUL #3 adds 16 * 3 = 48 to every H element.
    step_word(&mut s, &mut m, 0x0461_4007).unwrap(); // index z7.h, #0, #1
    step_word(&mut s, &mut m, 0x0472_c007).unwrap(); // inch z7.h, pow2, mul #3
    for e in 0..16 {
        assert_eq!(s.z_lane(7, SveSize::H, e), 0x30 + e as u64, "inch lane {e}");
    }
}

#[test]
fn sel_mov_and_movprfx() {
    let mut s = new_state();
    let mut m = mem();

    // MOV Z0.B, P0/M, Z1.B: bytes 0..3 active, the rest of Z0 unchanged.
    for e in 0..32 {
        s.set_z_lane(0, SveSize::B, e, 0xaa);
        s.set_z_lane(1, SveSize::B, e, 0x10 + e as u64);
    }
    s.set_pr(0, 0x0f);
    step_word(&mut s, &mut m, mov_word(SveSize::B, 0, 0, 1)).unwrap();
    for e in 0..32 {
        let expected = if e < 4 { 0x10 + e as u64 } else { 0xaa };
        assert_eq!(s.z_lane(0, SveSize::B, e), expected, "byte {e}");
    }

    // General SEL: active elements take Zn, inactive take Zm.
    fill(&mut s, 2, SveSize::H, 0x1111, 0);
    fill(&mut s, 3, SveSize::H, 0x2222, 0);
    fill(&mut s, 4, SveSize::H, 0x3333, 0);
    s.set_pr(1, bit(SveSize::H, 2) | bit(SveSize::H, 5));
    let word = sel_word(SveSize::H, 2, 1, 3, 4);
    step_word(&mut s, &mut m, word).unwrap();
    for e in 0..16 {
        let expected = if e == 2 || e == 5 { 0x2222 } else { 0x3333 };
        assert_eq!(s.z_lane(2, SveSize::H, e), expected, "half {e}");
    }

    // Unpredicated MOVPRFX is a full copy.
    fill(&mut s, 5, SveSize::D, 0xdead_beef_0000_0000, 7);
    step_word(&mut s, &mut m, movprfx_word(6, 5)).unwrap();
    assert_eq!(s.zr(6), s.zr(5));

    // Predicated MOVPRFX zeroes inactive elements.
    for e in 0..4 {
        s.set_z_lane(7, SveSize::D, e, 0x7777_7777_7777_7777);
        s.set_z_lane(8, SveSize::D, e, 0x8888_8888_8888_8888);
    }
    s.set_pr(2, bit(SveSize::D, 0) | bit(SveSize::D, 2));
    step_word(&mut s, &mut m, movprfx_pred_word(SveSize::D, 7, 2, 8)).unwrap();
    assert_eq!(s.z_lane(7, SveSize::D, 0), 0x8888_8888_8888_8888);
    assert_eq!(s.z_lane(7, SveSize::D, 1), 0);
    assert_eq!(s.z_lane(7, SveSize::D, 2), 0x8888_8888_8888_8888);
    assert_eq!(s.z_lane(7, SveSize::D, 3), 0);

    // The /M form merges into the destination instead of zeroing.
    for e in 0..4 {
        s.set_z_lane(7, SveSize::D, e, 0x9999_9999_9999_9999);
    }
    step_word(
        &mut s,
        &mut m,
        movprfx_pred_word(SveSize::D, 7, 2, 8) | 0x0001_0000,
    )
    .unwrap();
    assert_eq!(s.z_lane(7, SveSize::D, 0), 0x8888_8888_8888_8888);
    assert_eq!(s.z_lane(7, SveSize::D, 1), 0x9999_9999_9999_9999);
    assert_eq!(s.z_lane(7, SveSize::D, 2), 0x8888_8888_8888_8888);
    assert_eq!(s.z_lane(7, SveSize::D, 3), 0x9999_9999_9999_9999);
}

#[test]
fn movprfx_sequence_matches_a_fused_prefix() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..4 {
        s.set_z_lane(0, SveSize::D, e, 0x1111_1111_1111_1111);
        s.set_z_lane(1, SveSize::D, e, 0x2222_2222_2222_2222);
        s.set_z_lane(2, SveSize::D, e, 0x0000_0000_0000_0003);
    }
    s.set_pr(0, bit(SveSize::D, 1) | bit(SveSize::D, 3));
    step_word(&mut s, &mut m, movprfx_pred_word(SveSize::D, 0, 0, 1)).unwrap();
    step_word(&mut s, &mut m, pred_word(0x0400_0000, SveSize::D, 0, 0, 2)).unwrap();
    for e in 0..4 {
        let expected = if e == 1 || e == 3 {
            0x2222_2222_2222_2222u64.wrapping_add(3)
        } else {
            0
        };
        assert_eq!(s.z_lane(0, SveSize::D, e), expected, "lane {e}");
    }
}

#[test]
fn dup_scalar_broadcasts_every_element() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, 0xdead_beef);
    s.set_xr(7, 0x0123_4567_89ab_cdef);

    step_word(&mut s, &mut m, dup_word(SveSize::B, 0, 1)).unwrap();
    for e in 0..32 {
        assert_eq!(s.z_lane(0, SveSize::B, e), 0xef);
    }
    step_word(&mut s, &mut m, dup_word(SveSize::H, 2, 1)).unwrap();
    for e in 0..16 {
        assert_eq!(s.z_lane(2, SveSize::H, e), 0xbeef);
    }
    step_word(&mut s, &mut m, dup_word(SveSize::S, 4, 1)).unwrap();
    for e in 0..8 {
        assert_eq!(s.z_lane(4, SveSize::S, e), 0xdead_beef);
    }
    step_word(&mut s, &mut m, dup_word(SveSize::D, 6, 7)).unwrap();
    for e in 0..4 {
        assert_eq!(s.z_lane(6, SveSize::D, e), 0x0123_4567_89ab_cdef);
    }
}

#[test]
fn cnt_counts_bits_per_element() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..32 {
        s.set_z_lane(0, SveSize::B, e, 0x55);
        s.set_z_lane(1, SveSize::B, e, 0xaa);
    }
    s.set_z_lane(1, SveSize::B, 0, 0xff);
    s.set_z_lane(1, SveSize::B, 1, 0x01);
    s.set_z_lane(1, SveSize::B, 2, 0x7f);
    s.set_pr(0, 0x0f);
    step_word(&mut s, &mut m, cnt_word(SveSize::B, 0, 0, 1)).unwrap();
    let expected = [8u64, 1, 7, 4];
    for e in 0..32 {
        let want = if e < 4 { expected[e as usize] } else { 0x55 };
        assert_eq!(s.z_lane(0, SveSize::B, e), want, "byte {e}");
    }

    s.set_pr(1, PREG_MASK);
    s.set_z_lane(3, SveSize::S, 0, 0xffff_ffff);
    s.set_z_lane(4, SveSize::S, 0, 0xffff_ffff);
    step_word(&mut s, &mut m, cnt_word(SveSize::S, 3, 1, 4)).unwrap();
    assert_eq!(s.z_lane(3, SveSize::S, 0), 32);
    s.set_z_lane(4, SveSize::H, 0, 0xffff);
    step_word(&mut s, &mut m, cnt_word(SveSize::H, 5, 1, 4)).unwrap();
    assert_eq!(s.z_lane(5, SveSize::H, 0), 16);
}

#[test]
fn scalar_count_inc_and_dec_patterns() {
    let mut s = new_state();
    let mut m = mem();
    const ALL: u32 = 0b11111;
    const POW2: u32 = 0;
    const VL4: u32 = 4;
    const VL16: u32 = 9;
    const VL256: u32 = 13;
    const MUL3: u32 = 0b11110;

    let cases = [
        (SveSize::B, ALL, 1, 32),
        (SveSize::H, ALL, 2, 32),
        (SveSize::B, POW2, 1, 32),
        (SveSize::S, POW2, 1, 8),
        (SveSize::D, POW2, 1, 4),
        (SveSize::B, VL4, 1, 4),
        (SveSize::S, VL4, 1, 4),
        (SveSize::B, VL16, 1, 16),
        (SveSize::D, VL16, 1, 0),
        (SveSize::B, VL256, 1, 0),
        (SveSize::B, MUL3, 1, 30),
        (SveSize::B, ALL, 3, 96),
        (SveSize::D, ALL, 2, 8),
    ];
    for (size, pattern, mul, expected) in cases {
        step_word(&mut s, &mut m, count_scalar_word(size, 0, pattern, mul)).unwrap();
        assert_eq!(s.xr(0), expected, "{size:?} pattern {pattern} mul {mul}");
    }

    s.set_xr(1, 100);
    step_word(&mut s, &mut m, incdec_word(SveSize::B, 1, ALL, 1, false)).unwrap();
    assert_eq!(s.xr(1), 132);
    s.set_xr(2, 100);
    step_word(&mut s, &mut m, incdec_word(SveSize::D, 2, ALL, 1, true)).unwrap();
    assert_eq!(s.xr(2), 96);
    s.set_xr(3, 5);
    step_word(&mut s, &mut m, incdec_word(SveSize::B, 3, ALL, 2, true)).unwrap();
    assert_eq!(s.xr(3), 5u64.wrapping_sub(64));
}

#[test]
fn add_sub_immediate_forms() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..32 {
        s.set_z_lane(0, SveSize::B, e, 0xff);
    }
    step_word(&mut s, &mut m, add_imm_word(SveSize::B, 0, 1, false, false)).unwrap();
    for e in 0..32 {
        assert_eq!(s.z_lane(0, SveSize::B, e), 0, "wrapping add");
    }

    for e in 0..4 {
        s.set_z_lane(1, SveSize::D, e, 0x100);
    }
    step_word(&mut s, &mut m, add_imm_word(SveSize::D, 1, 1, true, false)).unwrap();
    for e in 0..4 {
        assert_eq!(s.z_lane(1, SveSize::D, e), 0x200);
    }

    for e in 0..8 {
        s.set_z_lane(2, SveSize::S, e, 10);
    }
    step_word(&mut s, &mut m, add_imm_word(SveSize::S, 2, 3, false, true)).unwrap();
    for e in 0..8 {
        assert_eq!(s.z_lane(2, SveSize::S, e), 7);
    }
}

#[test]
fn while_boundaries_signed_unsigned_and_widths() {
    let mut s = new_state();
    let mut m = mem();

    // No active elements: rn >= rm.
    s.set_xr(2, 0);
    s.set_xr(3, 0);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::B, 0, 2, 3, true, false, false),
    )
    .unwrap();
    assert_eq!(s.pr(0), 0);
    assert_eq!(flags(&s), (false, true, true, false));

    // Partial prefix.
    s.set_xr(3, 5);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::B, 0, 2, 3, true, false, false),
    )
    .unwrap();
    assert_eq!(s.pr(0), 0b1_1111);
    assert_eq!(flags(&s), (true, false, true, false));

    // Full predicate: C is NOT the last element's bit.
    s.set_xr(3, 32);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::B, 0, 2, 3, true, false, false),
    )
    .unwrap();
    assert_eq!(s.pr(0), u32::MAX);
    assert_eq!(flags(&s), (true, false, false, false));

    // D elements use byte-lane bit positions too.
    s.set_xr(4, 30);
    s.set_xr(5, 32);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::D, 2, 4, 5, true, false, false),
    )
    .unwrap();
    assert_eq!(s.pr(2), bit(SveSize::D, 0) | bit(SveSize::D, 1));
    assert_eq!(flags(&s), (true, false, true, false));

    // Signed LE with a negative lower bound: -1, 0, 1 are <= 1.
    s.set_xr(6, (-1i64) as u64);
    s.set_xr(7, 1);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::D, 3, 6, 7, true, false, true),
    )
    .unwrap();
    assert_eq!(
        s.pr(3),
        bit(SveSize::D, 0) | bit(SveSize::D, 1) | bit(SveSize::D, 2)
    );
    assert_eq!(flags(&s), (true, false, true, false));

    // Signed LT with the same bounds stops after two elements.
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::D, 3, 6, 7, true, false, false),
    )
    .unwrap();
    assert_eq!(s.pr(3), bit(SveSize::D, 0) | bit(SveSize::D, 1));

    // Unsigned LO with rn above rm is empty even though the wrapped difference is small.
    s.set_xr(8, u64::MAX - 1);
    s.set_xr(9, 0);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::S, 4, 8, 9, true, true, false),
    )
    .unwrap();
    assert_eq!(s.pr(4), 0);

    // 32-bit signed form: 0xffff_fffe is -2, so -2 and -1 are below zero.
    s.set_wr(10, 0xffff_fffe);
    s.set_wr(11, 0);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::S, 5, 10, 11, false, false, false),
    )
    .unwrap();
    assert_eq!(s.pr(5), bit(SveSize::S, 0) | bit(SveSize::S, 1));

    // Unsigned 32-bit LE with rm == UINT_MAX can never fail: rn wraps and stays <= rm, so the
    // result is an all-true predicate (the architecture calls this case out explicitly).
    s.set_wr(12, 0xffff_ffff);
    s.set_wr(13, 0xffff_ffff);
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::H, 6, 12, 13, false, true, true),
    )
    .unwrap();
    assert_eq!(s.pr(6), 0x5555_5555, "all sixteen H elements");
    // The strict form is empty for the same operands.
    step_word(
        &mut s,
        &mut m,
        while_word(SveSize::H, 6, 12, 13, false, true, false),
    )
    .unwrap();
    assert_eq!(s.pr(6), 0);
}

#[test]
fn ptest_sets_nzcv_from_the_predicate_test() {
    let mut s = new_state();
    let mut m = mem();
    // PredTest(mask, result, 8): N is the result bit at the first mask-active element, Z is
    // no element active in both, and C is NOT the result bit at the last mask-active element.
    let cases = [
        (0x0fu32, 0x0fu32, (true, false, false, false)),
        (0x0f, 0x00, (false, true, true, false)),
        (0x00, 0x0f, (false, true, true, false)),
        (0x01, 0x03, (true, false, false, false)),
        (0xf0, 0x0f, (false, true, true, false)),
    ];
    for (pg, pn, expected) in cases {
        s.set_pr(0, pg);
        s.set_pr(1, pn);
        step_word(&mut s, &mut m, ptest_word(0, 1)).unwrap();
        assert_eq!(flags(&s), expected, "pg={pg:#x} pn={pn:#x}");
    }
}

#[test]
fn ffr_accessors() {
    let mut s = new_state();
    let mut m = mem();
    assert_eq!(s.ffr(), PREG_MASK, "FFR starts all ones");

    s.set_pr(3, 0x0000_00ff);
    step_word(&mut s, &mut m, 0x2528_9000 | (3 << 5)).unwrap();
    assert_eq!(s.ffr(), 0xff);

    step_word(&mut s, &mut m, 0x2519_F000 | 4).unwrap();
    assert_eq!(s.pr(4), 0xff, "RDFFR copies FFR bit-for-bit");

    s.set_pr(1, 0x0f);
    step_word(&mut s, &mut m, 0x2518_F000 | (1 << 5) | 5).unwrap();
    assert_eq!(s.pr(5), 0x0f, "predicated RDFFR zeroes inactive bits");

    step_word(&mut s, &mut m, 0x252C_9000).unwrap();
    assert_eq!(s.ffr(), PREG_MASK);
}

#[test]
fn ptrue_and_pfalse_patterns() {
    let mut s = new_state();
    let mut m = mem();
    let cases = [
        (SveSize::B, 0b11111, u32::MAX),
        (SveSize::S, 0b11111, 0x1111_1111),
        (SveSize::D, 0b11111, 0x0101_0101),
        (SveSize::H, 0b11111, 0x5555_5555),
        (SveSize::B, 0b00000, 0xffff_ffff),
        (SveSize::D, 0b00000, 0x0101_0101),
        (SveSize::S, 4, 0x0000_1111),
        (SveSize::D, 9, 0),
        (SveSize::B, 0b11110, 0x3fff_ffff),
    ];
    for (size, pattern, expected) in cases {
        step_word(&mut s, &mut m, ptrue_word(size, 7, pattern)).unwrap();
        assert_eq!(s.pr(7), expected, "{size:?} pattern {pattern}");
    }
    step_word(&mut s, &mut m, 0x2518_E400 | 3).unwrap();
    assert_eq!(s.pr(3), 0);
}

#[test]
fn contiguous_loads_zero_inactive_and_tail_elements() {
    let mut s = new_state();
    let mut m = mem();
    let bytes: Vec<u8> = (0..64).map(|i| i as u8 + 1).collect();
    m.write(DATA, &bytes).unwrap();
    s.set_xr(1, DATA);

    // LD1B {Z0.B}, P0/Z, [X1]: four active bytes, the rest of Z0 zeroed.
    for e in 0..32 {
        s.set_z_lane(0, SveSize::B, e, 0xcc);
    }
    s.set_pr(0, 0x0f);
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::B, SveSize::B, false, 0, 0, 1, 0),
    )
    .unwrap();
    for e in 0..32 {
        let expected = if e < 4 { e as u64 + 1 } else { 0 };
        assert_eq!(s.z_lane(0, SveSize::B, e), expected, "byte {e}");
    }

    // LD1H {Z2.H}: halfword elements.
    s.set_pr(1, bit(SveSize::H, 0) | bit(SveSize::H, 2));
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::H, SveSize::H, false, 0, 1, 1, 2),
    )
    .unwrap();
    assert_eq!(s.z_lane(2, SveSize::H, 0), 0x0201);
    assert_eq!(s.z_lane(2, SveSize::H, 1), 0, "inactive tail zeroed");
    assert_eq!(s.z_lane(2, SveSize::H, 2), 0x0605);

    // LD1W {Z4.S} and LD1D {Z6.D}.
    s.set_pr(2, bit(SveSize::S, 0));
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::S, SveSize::S, false, 0, 2, 1, 4),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::S, 0), 0x0403_0201);
    assert_eq!(
        s.z_lane(4, SveSize::S, 1),
        0,
        "only element 0 active for .s"
    );
    s.set_pr(3, bit(SveSize::D, 0) | bit(SveSize::D, 2));
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::D, SveSize::D, false, 0, 3, 1, 6),
    )
    .unwrap();
    assert_eq!(s.z_lane(6, SveSize::D, 0), 0x0807_0605_0403_0201);
    assert_eq!(s.z_lane(6, SveSize::D, 1), 0);
    assert_eq!(s.z_lane(6, SveSize::D, 2), 0x1817_1615_1413_1211);
}

#[test]
fn load_store_addressing_forms_and_widening() {
    let mut s = new_state();
    let mut m = mem();
    let bytes: Vec<u8> = (0..128).map(|i| i as u8).collect();
    m.write(DATA, &bytes).unwrap();

    // [Xn, #-1, MUL VL] is 32 bytes below the base.
    s.set_xr(9, DATA + 32);
    s.set_pr(0, PREG_MASK);
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::B, SveSize::B, false, -1, 0, 9, 0),
    )
    .unwrap();
    for e in 0..32 {
        assert_eq!(s.z_lane(0, SveSize::B, e), e as u64, "imm form byte {e}");
    }

    // [Xn, Xm, LSL #1] for halfwords.
    s.set_xr(9, DATA);
    s.set_xr(3, 2);
    s.set_pr(1, PREG_MASK);
    step_word(
        &mut s,
        &mut m,
        ldst_reg_word(SveSize::H, SveSize::H, false, 3, 1, 9, 2),
    )
    .unwrap();
    for e in 0..16 {
        assert_eq!(
            s.z_lane(2, SveSize::H, e),
            (4 + 2 * e as u64) | ((5 + 2 * e as u64) << 8),
            "register form half {e}"
        );
    }

    // Widening LD1B {Zt.D}: four bytes zero-extended into D elements.
    s.set_pr(2, bit(SveSize::D, 0) | bit(SveSize::D, 2));
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::B, SveSize::D, false, 0, 2, 9, 4),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0), 0);
    assert_eq!(s.z_lane(4, SveSize::D, 1), 0, "inactive D element zeroed");
    assert_eq!(s.z_lane(4, SveSize::D, 2), 2);
    assert_eq!(s.z_lane(4, SveSize::D, 3), 0);

    // SP is a valid base register.
    s.sp = DATA;
    s.set_pr(3, 0x0f);
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::B, SveSize::B, false, 0, 3, 31, 6),
    )
    .unwrap();
    assert_eq!(s.z_lane(6, SveSize::B, 0), 0);
    assert_eq!(s.z_lane(6, SveSize::B, 3), 3);
}

#[test]
fn contiguous_stores_mask_active_elements_only() {
    let mut s = new_state();
    let mut m = mem();
    let fill_bytes = [0x5au8; 64];
    m.write(DATA, &fill_bytes).unwrap();
    s.set_xr(1, DATA);
    for e in 0..32 {
        s.set_z_lane(0, SveSize::B, e, 0xa0 + e as u64);
    }

    // Bytes 0, 2, 4 are active; the rest of memory is untouched.
    s.set_pr(0, 0b10101);
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::B, SveSize::B, true, 0, 0, 1, 0),
    )
    .unwrap();
    let mut out = [0u8; 64];
    m.read(DATA, &mut out).unwrap();
    for e in 0..32 {
        let expected = if e == 0 || e == 2 || e == 4 {
            0xa0 + e as u8
        } else {
            0x5a
        };
        assert_eq!(out[e as usize], expected, "byte {e}");
    }

    // D-sized store in a fresh region.
    const DST: u64 = DATA + 128;
    m.write(DST, &[0x5au8; 32]).unwrap();
    s.set_xr(2, DST);
    for e in 0..4 {
        s.set_z_lane(3, SveSize::D, e, 0x0102_0304_0506_0708 + e as u64);
    }
    s.set_pr(1, bit(SveSize::D, 1) | bit(SveSize::D, 3));
    step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::D, SveSize::D, true, 0, 1, 2, 3),
    )
    .unwrap();
    let mut after = [0u8; 32];
    m.read(DST, &mut after).unwrap();
    for e in 0..4 {
        let offset = e * 8;
        let word = u64::from_le_bytes(after[offset..offset + 8].try_into().unwrap());
        if e == 1 || e == 3 {
            assert_eq!(word, 0x0102_0304_0506_0708 + e as u64);
        } else {
            assert_eq!(
                word,
                u64::from_le_bytes([0x5a; 8]),
                "inactive element {e} left memory alone"
            );
        }
    }
}

#[test]
fn load_fault_leaves_the_destination_unchanged() {
    let mut s = new_state();
    let mut m = FlatMemory::new(0x3000);
    // The last mapped byte is 0x2fff; a 16-byte D load from 0x2ffe crosses the end.
    let bytes = [0x11u8; 4];
    m.write(0x2ffc, &bytes).unwrap();
    for e in 0..4 {
        s.set_z_lane(0, SveSize::D, e, 0xdead_0000_0000_0000 + e as u64);
    }
    let before = s.zr(0);
    s.set_xr(1, 0x2ffe);
    s.set_pr(0, PREG_MASK);
    let trap = step_word(
        &mut s,
        &mut m,
        ldst_imm_word(SveSize::D, SveSize::D, false, 0, 0, 1, 0),
    )
    .unwrap_err();
    assert!(matches!(trap, Trap::MemoryFault { .. }));
    assert_eq!(s.zr(0), before, "a fault must not partially update Z0");
    assert_eq!(s.pc, PC, "the faulting instruction keeps pc");
}

#[test]
fn sve2_max_min_signed_and_unsigned() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    // Active lanes 1 and 3 only: 0 and 2 must merge.
    s.set_pr(1, bit(SveSize::S, 1) | bit(SveSize::S, 3));
    let zdn = [
        10u64,
        0x8000_0000,
        20,
        0x7fff_ffff,
        5,
        0x8000_0001,
        100,
        0xffff_fffe,
    ];
    let zm = [
        1u64,
        0xffff_ffff,
        0,
        0x7fff_ffff,
        0xffff_fffb,
        7,
        0xffff_fff6,
        0x8000_0000,
    ];
    for (op, base) in [
        (rox_a64::Sve2IntOp::Smax, 0x0408_0000u32),
        (rox_a64::Sve2IntOp::Smin, 0x040A_0000u32),
        (rox_a64::Sve2IntOp::Umax, 0x0409_0000u32),
        (rox_a64::Sve2IntOp::Umin, 0x040B_0000u32),
    ] {
        for e in 0..lanes(SveSize::S) {
            s.set_z_lane(2, SveSize::S, e, zdn[e as usize]);
            s.set_z_lane(3, SveSize::S, e, zm[e as usize]);
        }
        let word = sve2_binary_word(base, SveSize::S, 2, 1, 3);
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::S) {
            let a = zdn[e as usize];
            let b = zm[e as usize];
            let expected = match op {
                rox_a64::Sve2IntOp::Smax => {
                    if (a as u32 as i32) >= (b as u32 as i32) {
                        a
                    } else {
                        b
                    }
                }
                rox_a64::Sve2IntOp::Smin => {
                    if (a as u32 as i32) <= (b as u32 as i32) {
                        a
                    } else {
                        b
                    }
                }
                rox_a64::Sve2IntOp::Umax => a.max(b),
                rox_a64::Sve2IntOp::Umin => a.min(b),
                _ => unreachable!(),
            };
            let actual = s.z_lane(2, SveSize::S, e);
            if e == 1 || e == 3 {
                assert_eq!(actual, expected, "{op:?} lane {e}");
            } else {
                assert_eq!(actual, a, "{op:?} inactive lane {e} must merge");
            }
        }
    }
}

#[test]
fn sve2_mul_absdiff_and_rounding_halving_add() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    // MUL at every width, including the wrap-around case.
    for (size, values) in [
        (
            SveSize::B,
            [(0x7fu64, 0x02u64), (0x80, 0xff), (0xff, 0xff), (0x00, 0x7f)],
        ),
        (
            SveSize::H,
            [(0xffffu64, 0x0002u64), (0x8000, 0xffff), (3, 5), (0, 9)],
        ),
        (
            SveSize::S,
            [
                (0xffff_ffffu64, 0x0000_0002u64),
                (0x8000_0000, 0xffff_ffff),
                (7, 6),
                (0, 1),
            ],
        ),
        (
            SveSize::D,
            [(u64::MAX, 2u64), (1 << 63, u64::MAX), (5, 9), (0, 7)],
        ),
    ] {
        for e in 0..lanes(size) {
            let (a, b) = values[e as usize % values.len()];
            s.set_z_lane(2, size, e, a);
            s.set_z_lane(3, size, e, b);
        }
        let word = sve2_binary_word(0x0410_0000, size, 2, 0, 3);
        step_word(&mut s, &mut m, word).unwrap();
        let mask = if size.bits() >= 64 {
            u64::MAX
        } else {
            (1u64 << size.bits()) - 1
        };
        for e in 0..lanes(size) {
            let (a, b) = values[e as usize % values.len()];
            assert_eq!(
                s.z_lane(2, size, e),
                a.wrapping_mul(b) & mask,
                "mul {size:?} lane {e}"
            );
        }
    }

    // SABD/UABD at S with the signed INT_MIN/INT_MAX pair.
    s.set_z_lane(4, SveSize::S, 0, 0x8000_0000);
    s.set_z_lane(4, SveSize::S, 1, 5);
    s.set_z_lane(5, SveSize::S, 0, 0x7fff_ffff);
    s.set_z_lane(5, SveSize::S, 1, 9);
    step_word(
        &mut s,
        &mut m,
        sve2_binary_word(0x040C_0000, SveSize::S, 4, 0, 5),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::S, 0),
        0xffff_ffff,
        "sabd INT_MIN/INT_MAX"
    );
    assert_eq!(s.z_lane(4, SveSize::S, 1), 4);
    // Re-seed because SABD overwrote Z4.
    s.set_z_lane(4, SveSize::S, 0, 0x8000_0000);
    s.set_z_lane(4, SveSize::S, 1, 5);
    step_word(
        &mut s,
        &mut m,
        sve2_binary_word(0x040D_0000, SveSize::S, 4, 0, 5),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::S, 0), 1, "uabd INT_MAX vs INT_MIN");
    assert_eq!(s.z_lane(4, SveSize::S, 1), 4);

    // SRHADD keeps the signed rounding shift: (-1 + -2 + 1) >> 1 == -1.
    for e in 0..lanes(SveSize::S) {
        let a = if e == 0 { 0xffff_ffff } else { 1 };
        let b = if e == 0 { 0xffff_fffe } else { 2 };
        s.set_z_lane(6, SveSize::S, e, a);
        s.set_z_lane(7, SveSize::S, e, b);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_binary_word(0x4414_8000, SveSize::S, 6, 0, 7),
    )
    .unwrap();
    assert_eq!(s.z_lane(6, SveSize::S, 0), 0xffff_ffff);
    assert_eq!(s.z_lane(6, SveSize::S, 1), 2);
    assert_eq!(s.z_lane(6, SveSize::S, 2), 2);
}

#[test]
fn sve2_binary_ops_merge_inactive_lanes() {
    let mut s = new_state();
    let mut m = mem();
    // Only lane 0 is active in the S view; lane 1 must keep the old Zdn value.
    s.set_pr(1, bit(SveSize::S, 0));
    for (base, a, b, expected) in [
        (0x0410_0000u32, 7u64, 6u64, 42u64),
        (0x040C_0000, 5, 9, 4),
        (0x040D_0000, 0xffff_ffff, 0, 0xffff_ffff),
        (0x4414_8000, 1, 2, 2),
    ] {
        for e in 0..lanes(SveSize::S) {
            s.set_z_lane(2, SveSize::S, e, 0xdead_0000 + e as u64);
            s.set_z_lane(3, SveSize::S, e, b);
        }
        s.set_z_lane(2, SveSize::S, 0, a);
        step_word(&mut s, &mut m, sve2_binary_word(base, SveSize::S, 2, 1, 3)).unwrap();
        assert_eq!(s.z_lane(2, SveSize::S, 0), expected, "base {base:08x}");
        assert_eq!(
            s.z_lane(2, SveSize::S, 1),
            0xdead_0001,
            "inactive lane must merge for base {base:08x}"
        );
    }
}

#[test]
fn sve2_abs_neg_wrap_minimum_and_merge() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    // ABS at D: abs(INT64_MIN) wraps to itself, as the pseudocode's element truncation does.
    let src = [0x8000_0000_0000_0000u64, u64::MAX, 0, 0x7fff_ffff_ffff_ffff];
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(2, SveSize::D, e, src[e as usize]);
    }
    step_word(&mut s, &mut m, sve2_unary_word(false, SveSize::D, 1, 0, 2)).unwrap();
    assert_eq!(s.z_lane(1, SveSize::D, 0), 0x8000_0000_0000_0000);
    assert_eq!(s.z_lane(1, SveSize::D, 1), 1);
    assert_eq!(s.z_lane(1, SveSize::D, 2), 0);
    assert_eq!(s.z_lane(1, SveSize::D, 3), 0x7fff_ffff_ffff_ffff);

    // NEG merges: only lane 1 is active, so lanes 0 and 2 keep the destination's old value.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(3, SveSize::S, e, 0xdead_0000 + e as u64);
        s.set_z_lane(4, SveSize::S, e, 0x8000_0000);
    }
    s.set_pr(1, bit(SveSize::S, 1));
    step_word(&mut s, &mut m, sve2_unary_word(true, SveSize::S, 3, 1, 4)).unwrap();
    assert_eq!(s.z_lane(3, SveSize::S, 0), 0xdead_0000);
    assert_eq!(
        s.z_lane(3, SveSize::S, 1),
        0x8000_0000,
        "neg(INT_MIN) wraps"
    );
    assert_eq!(s.z_lane(3, SveSize::S, 2), 0xdead_0002);
}

#[test]
fn sve2_saturating_add_boundaries_and_no_fpsr_change() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    // SQADD: INT_MAX+1 saturates high, INT_MIN-1 saturates low, everything else adds.
    let a = [0x7fff_ffffu64, 0x8000_0000, 0xffff_fffb, 0x4000_0000, 0, 1];
    let b = [1u64, 0xffff_ffff, 0xffff_fffd, 0x4000_0000, 0, 0xffff_ffff];
    let expected = [0x7fff_ffffu64, 0x8000_0000, 0xffff_fff8, 0x7fff_ffff, 0, 0];
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, a[e as usize % a.len()]);
        s.set_z_lane(3, SveSize::S, e, b[e as usize % b.len()]);
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, sve2_sat_word(false, SveSize::S, 2, 0, 3)).unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(
            s.z_lane(2, SveSize::S, e),
            expected[e as usize % expected.len()],
            "sqadd lane {e}"
        );
    }
    assert_eq!(s.fpsr, 0, "SVE saturation does not set FPSR.QC");

    // UQADD: unsigned saturation at the top, no saturation for zero.
    let a = [0xffff_ffffu64, 0, 5, 0x8000_0000];
    let b = [1u64, 0, 0xffff_ffff, 0x8000_0000];
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(4, SveSize::S, e, a[e as usize % a.len()]);
        s.set_z_lane(5, SveSize::S, e, b[e as usize % b.len()]);
    }
    step_word(&mut s, &mut m, sve2_sat_word(true, SveSize::S, 4, 0, 5)).unwrap();
    let expected = [0xffff_ffffu64, 0, 0xffff_ffff, 0xffff_ffff];
    for e in 0..lanes(SveSize::S) {
        assert_eq!(
            s.z_lane(4, SveSize::S, e),
            expected[e as usize % expected.len()],
            "uqadd lane {e}"
        );
    }

    // Merging: only lane 0 active, the other lanes keep the destination's old values.
    s.set_pr(1, bit(SveSize::B, 0));
    for e in 0..lanes(SveSize::B) {
        let old = if e == 0 { 0x80 } else { 0x42 };
        s.set_z_lane(6, SveSize::B, e, old);
        s.set_z_lane(7, SveSize::B, e, 0xff);
    }
    step_word(&mut s, &mut m, sve2_sat_word(false, SveSize::B, 6, 1, 7)).unwrap();
    assert_eq!(s.z_lane(6, SveSize::B, 0), 0x80, "INT8_MIN saturates");
    assert_eq!(s.z_lane(6, SveSize::B, 1), 0x42, "inactive lane merges");
}

#[test]
fn sve2_predicated_shift_boundaries_and_merge() {
    let mut s = new_state();
    let mut m = mem();

    // LSL D #63: only lane 0 is active; lane 1 keeps its previous value.
    s.set_z_lane(2, SveSize::D, 0, 1);
    s.set_z_lane(2, SveSize::D, 1, 0x1234_5678_9abc_def0);
    s.set_pr(1, bit(SveSize::D, 0));
    let word = sve2_pred_shift_word(SveSize::D, Sve2ShiftKind::Lsl, 63, 2, 1);
    step_word(&mut s, &mut m, word).unwrap();
    assert_eq!(s.z_lane(2, SveSize::D, 0), 1 << 63);
    assert_eq!(s.z_lane(2, SveSize::D, 1), 0x1234_5678_9abc_def0);

    // LSR D #64 shifts in zeros; ASR D #64 broadcasts the sign.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(
            3,
            SveSize::D,
            e,
            if e % 2 == 0 {
                0xffff_ffff_ffff_ffff
            } else {
                0x7fff_ffff_ffff_ffff
            },
        );
    }
    s.set_pr(0, PREG_MASK);
    step_word(
        &mut s,
        &mut m,
        sve2_pred_shift_word(SveSize::D, Sve2ShiftKind::Lsr, 64, 3, 0),
    )
    .unwrap();
    assert_eq!(s.z_lane(3, SveSize::D, 0), 0);
    assert_eq!(s.z_lane(3, SveSize::D, 1), 0);

    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(
            4,
            SveSize::D,
            e,
            if e % 2 == 0 {
                0x8000_0000_0000_0000
            } else {
                0x7fff_ffff_ffff_ffff
            },
        );
    }
    step_word(
        &mut s,
        &mut m,
        sve2_pred_shift_word(SveSize::D, Sve2ShiftKind::Asr, 64, 4, 0),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0), u64::MAX);
    assert_eq!(s.z_lane(4, SveSize::D, 1), 0);

    // ASR B #8: sign fill at the byte width.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(5, SveSize::B, e, if e % 2 == 0 { 0x80 } else { 0x7f });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_pred_shift_word(SveSize::B, Sve2ShiftKind::Asr, 8, 5, 0),
    )
    .unwrap();
    assert_eq!(s.z_lane(5, SveSize::B, 0), 0xff);
    assert_eq!(s.z_lane(5, SveSize::B, 1), 0);
}

#[test]
fn sve2_unpredicated_shifts_and_insert() {
    let mut s = new_state();
    let mut m = mem();

    // LSL S #7 is non-destructive and writes every lane of the destination.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, 1);
        s.set_z_lane(3, SveSize::S, e, 0xdead_beef);
    }
    let src_before = s.zr(2);
    step_word(
        &mut s,
        &mut m,
        sve2_shift_word(SveSize::S, Sve2ShiftKind::Lsl, 7, 3, 2),
    )
    .unwrap();
    assert_eq!(s.z_lane(3, SveSize::S, 0), 0x80);
    assert_eq!(s.zr(2), src_before, "the source vector is unchanged");

    // LSR S #32 and ASR S #32 reach the element-width boundary.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(4, SveSize::S, e, 0x8000_0000);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_shift_word(SveSize::S, Sve2ShiftKind::Lsr, 32, 5, 4),
    )
    .unwrap();
    assert_eq!(s.z_lane(5, SveSize::S, 0), 0);
    step_word(
        &mut s,
        &mut m,
        sve2_shift_word(SveSize::S, Sve2ShiftKind::Asr, 32, 6, 4),
    )
    .unwrap();
    assert_eq!(s.z_lane(6, SveSize::S, 0), 0xffff_ffff);

    // SRI B #4: preserve the high nibble of Zd, insert the low nibble of LSR(Zn, 4).
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(7, SveSize::B, e, 0xab);
        s.set_z_lane(8, SveSize::B, e, 0xcd);
    }
    step_word(&mut s, &mut m, sve2_insert_word(SveSize::B, 4, false, 7, 8)).unwrap();
    assert_eq!(s.z_lane(7, SveSize::B, 0), 0xac);

    // SLI B #4: preserve the low nibble, insert the high nibble of LSL(Zn, 4).
    step_word(&mut s, &mut m, sve2_insert_word(SveSize::B, 4, true, 7, 8)).unwrap();
    assert_eq!(s.z_lane(7, SveSize::B, 0), 0xdc);

    // SLI #0 is the source; SRI #esize leaves the destination alone.
    step_word(&mut s, &mut m, sve2_insert_word(SveSize::B, 0, true, 7, 8)).unwrap();
    assert_eq!(s.z_lane(7, SveSize::B, 0), 0xcd);
    step_word(&mut s, &mut m, sve2_insert_word(SveSize::B, 8, false, 7, 8)).unwrap();
    assert_eq!(s.z_lane(7, SveSize::B, 0), 0xcd);

    // SLI D #63 inserts the source's bit 0 at the top and keeps the other 63 bits.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(9, SveSize::D, e, 0x0123_4567_89ab_cdef);
        s.set_z_lane(10, SveSize::D, e, 1);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_insert_word(SveSize::D, 63, true, 9, 10),
    )
    .unwrap();
    assert_eq!(s.z_lane(9, SveSize::D, 0), 0x8123_4567_89ab_cdef);
}

#[test]
fn sve2_rounding_shift_right_rounds_and_merges() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    // Every size at the minimum, the middle and the element-width shift. The value pattern
    // covers both signs, the signed extrema and plain values, so the +half-ulp rounding and
    // the sign extension of the arithmetic shift are both exercised.
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let bits = size.bits();
        let mask = lane_mask(size);
        let sign = 1u64 << (bits - 1);
        let pattern = [
            sign,
            sign | 1,
            sign - 1,
            0,
            1,
            mask,
            3,
            0x55 & mask,
            0xaa & mask,
        ];
        for e in 0..lanes(size) {
            s.set_z_lane(2, size, e, pattern[e as usize % pattern.len()]);
        }
        for shift in [1, bits / 2, bits] {
            let before: Vec<u64> = (0..lanes(size)).map(|e| s.z_lane(2, size, e)).collect();
            step_word(
                &mut s,
                &mut m,
                sve2_pred_shift_round_word(size, shift, 2, 0),
            )
            .unwrap();
            for (e, value) in before.iter().enumerate() {
                assert_eq!(
                    s.z_lane(2, size, e as u32),
                    round_shift_expected(*value, size, shift),
                    "srshr {size:?} #{shift} lane {e}"
                );
            }
        }
    }

    // Inactive elements merge: only lanes 0 and 2 are active, the other lanes keep the
    // destination's original bytes.
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        s.set_pr(1, bit(size, 0) | bit(size, 2));
        for e in 0..lanes(size) {
            s.set_z_lane(3, size, e, 0x5a5a_5a5a_5a5a_5a5a & lane_mask(size));
        }
        let before: Vec<u64> = (0..lanes(size)).map(|e| s.z_lane(3, size, e)).collect();
        step_word(&mut s, &mut m, sve2_pred_shift_round_word(size, 1, 3, 1)).unwrap();
        for (e, value) in before.iter().enumerate() {
            let expected = if e == 0 || e == 2 {
                round_shift_expected(*value, size, 1)
            } else {
                *value
            };
            assert_eq!(
                s.z_lane(3, size, e as u32),
                expected,
                "srshr merge {size:?} lane {e}"
            );
        }
    }
}

#[test]
fn sve2_rounding_shift_accumulate_adds_and_wraps() {
    let mut s = new_state();
    let mut m = mem();

    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let mask = lane_mask(size);
        let sign = 1u64 << (size.bits() - 1);
        let dst_values = [0u64, 1, mask, sign, sign - 1, 0x12 & mask, sign | 0x21];
        let src_values = [sign, sign | 1, sign - 1, 0, 1, mask, 3, 0x97 & mask];
        for e in 0..lanes(size) {
            s.set_z_lane(4, size, e, dst_values[e as usize % dst_values.len()]);
            s.set_z_lane(5, size, e, src_values[e as usize % src_values.len()]);
        }
        for shift in [1, size.bits()] {
            let dst_before: Vec<u64> = (0..lanes(size)).map(|e| s.z_lane(4, size, e)).collect();
            let src_before: Vec<u64> = (0..lanes(size)).map(|e| s.z_lane(5, size, e)).collect();
            step_word(&mut s, &mut m, sve2_shift_round_acc_word(size, shift, 4, 5)).unwrap();
            for (e, (dst, src)) in dst_before.iter().zip(src_before.iter()).enumerate() {
                let expected = dst.wrapping_add(round_shift_expected(*src, size, shift)) & mask;
                assert_eq!(
                    s.z_lane(4, size, e as u32),
                    expected,
                    "srsra {size:?} #{shift} lane {e}"
                );
            }
        }
    }

    // A byte accumulator wraps: round(0x7f / 2) = 0x40 and 0x7f + 0x40 wraps to 0xbf.
    s.set_z_lane(6, SveSize::B, 0, 0x7f);
    s.set_z_lane(7, SveSize::B, 0, 0x7f);
    step_word(
        &mut s,
        &mut m,
        sve2_shift_round_acc_word(SveSize::B, 1, 6, 7),
    )
    .unwrap();
    assert_eq!(s.z_lane(6, SveSize::B, 0), 0xbf);
    assert_eq!(s.z_lane(7, SveSize::B, 0), 0x7f, "the source is unchanged");
}

#[test]
fn sve2_bottom_top_widening_add_and_subtract() {
    let mut s = new_state();
    let mut m = mem();

    // SADDLBT takes the even (bottom) byte of Zn and the odd (top) byte of Zm; SSUBLBT
    // subtracts the odd element of Zm from the even element of Zn. Test every destination
    // width with signed extrema in both sources.
    for (dest, size_bits) in [(SveSize::H, 1u32), (SveSize::S, 2), (SveSize::D, 3)] {
        let src = match dest {
            SveSize::H => SveSize::B,
            SveSize::S => SveSize::H,
            SveSize::D => SveSize::S,
            _ => unreachable!(),
        };
        let mask = lane_mask(dest);
        let src_mask = lane_mask(src);
        let sign = 1u64 << (src.bits() - 1);
        let a_values = [sign, sign - 1, 1, mask, 0, sign | 0x10];
        let b_values = [sign, 2, sign - 1, 0, mask, 0x7f & src_mask];
        let src_lanes = lanes(src);
        for e in 0..src_lanes {
            s.set_z_lane(1, src, e, a_values[e as usize % a_values.len()]);
            s.set_z_lane(2, src, e, b_values[e as usize % b_values.len()]);
        }
        for (zd, base, subtract) in [(3u8, 0x4500_8000u32, false), (4, 0x4500_8800, true)] {
            step_word(
                &mut s,
                &mut m,
                sve2_long_word(base, size_bits, u32::from(zd), 1, 2, false),
            )
            .unwrap();
            for e in 0..lanes(dest) {
                let a = signed_lane(s.z_lane(1, src, e * 2), src);
                let b = signed_lane(s.z_lane(2, src, e * 2 + 1), src);
                let expected = if subtract { a - b } else { a + b } as u64 & mask;
                assert_eq!(
                    s.z_lane(zd, dest, e),
                    expected,
                    "{dest:?} {} lane {e}",
                    if subtract { "ssublbt" } else { "saddlbt" }
                );
            }
        }
    }
}

#[test]
fn sve2_rounding_shifts_and_bottom_top_forms_track_every_vector_length() {
    for vl in ALL_VLS {
        let mut s = new_state();
        s.set_vl_bits(vl).unwrap();
        let mut m = mem();
        // PTRUE ALL sets every byte lane at the current VL, unlike the 32-bit PREG_MASK.
        step_word(&mut s, &mut m, ptrue_word(SveSize::B, 0, 0b11111)).unwrap();
        let slanes = s.sve_elements(SveSize::S);
        let dlanes = s.sve_elements(SveSize::D);

        for e in 0..slanes {
            s.set_z_lane(
                2,
                SveSize::S,
                e,
                (i64::from(e) * 1_000_003 - 7_000_021) as u64,
            );
        }
        let before: Vec<u64> = (0..slanes).map(|e| s.z_lane(2, SveSize::S, e)).collect();
        step_word(
            &mut s,
            &mut m,
            sve2_pred_shift_round_word(SveSize::S, 7, 2, 0),
        )
        .unwrap();
        for (e, value) in before.iter().enumerate() {
            assert_eq!(
                s.z_lane(2, SveSize::S, e as u32),
                round_shift_expected(*value, SveSize::S, 7),
                "vl {vl} srshr lane {e}"
            );
        }
        if vl < 2048 {
            assert_eq!(
                s.z_lane(2, SveSize::S, slanes),
                0,
                "vl {vl} srshr touched the lane past the VL"
            );
        }

        for e in 0..slanes {
            s.set_z_lane(3, SveSize::S, e, (e as u64) << 20);
            s.set_z_lane(4, SveSize::S, e, (i64::from(e) * 37 - 91) as u64);
        }
        let dst_before: Vec<u64> = (0..slanes).map(|e| s.z_lane(3, SveSize::S, e)).collect();
        let src_before: Vec<u64> = (0..slanes).map(|e| s.z_lane(4, SveSize::S, e)).collect();
        step_word(
            &mut s,
            &mut m,
            sve2_shift_round_acc_word(SveSize::S, 13, 3, 4),
        )
        .unwrap();
        for (e, (dst, src)) in dst_before.iter().zip(src_before.iter()).enumerate() {
            let expected = dst.wrapping_add(round_shift_expected(*src, SveSize::S, 13));
            assert_eq!(
                s.z_lane(3, SveSize::S, e as u32),
                expected,
                "vl {vl} srsra lane {e}"
            );
        }

        // SADDLBT D from S at this VL.
        for e in 0..slanes {
            s.set_z_lane(
                5,
                SveSize::S,
                e,
                (e as u64).wrapping_mul(0x0101_0101) | 0x8000_0000,
            );
            s.set_z_lane(6, SveSize::S, e, (e as u64).wrapping_mul(0x0001_0001));
        }
        step_word(
            &mut s,
            &mut m,
            sve2_long_word(0x4500_8000, 3, 7, 5, 6, false),
        )
        .unwrap();
        for e in 0..dlanes {
            let a = signed_lane(s.z_lane(5, SveSize::S, e * 2), SveSize::S);
            let b = signed_lane(s.z_lane(6, SveSize::S, e * 2 + 1), SveSize::S);
            assert_eq!(
                s.z_lane(7, SveSize::D, e),
                (a + b) as u64,
                "vl {vl} saddlbt lane {e}"
            );
        }
    }
}

#[test]
fn sve2_saturating_sub_and_halving_add_boundaries() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    // SQSUB S: both signed ends saturate; ordinary differences are exact.
    let a = [0x7fff_ffffu64, 0x8000_0000, 0xffff_fffc, 5, 0x4000_0000];
    let b = [0xffff_ffffu64, 1, 3, 9, 0x4000_0000];
    let expected = [0x7fff_ffffu64, 0x8000_0000, 0xffff_fff9, 0xffff_fffc, 0];
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, a[e as usize % a.len()]);
        s.set_z_lane(3, SveSize::S, e, b[e as usize % b.len()]);
    }
    s.fpsr = 0;
    step_word(
        &mut s,
        &mut m,
        sve2_sat_sub_word(false, SveSize::S, 2, 0, 3),
    )
    .unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(
            s.z_lane(2, SveSize::S, e),
            expected[e as usize % expected.len()],
            "sqsub lane {e}"
        );
    }
    assert_eq!(s.fpsr, 0, "SVE saturation does not set FPSR.QC");

    // UQSUB S: the unsigned floor is zero.
    let a = [0u64, 5, 0xffff_ffff, 0x8000_0000];
    let b = [1u64, 3, 0xffff_fffe, 0x8000_0000];
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(4, SveSize::S, e, a[e as usize % a.len()]);
        s.set_z_lane(5, SveSize::S, e, b[e as usize % b.len()]);
    }
    step_word(&mut s, &mut m, sve2_sat_sub_word(true, SveSize::S, 4, 0, 5)).unwrap();
    let expected = [0u64, 2, 1, 0];
    for e in 0..lanes(SveSize::S) {
        assert_eq!(
            s.z_lane(4, SveSize::S, e),
            expected[e as usize % expected.len()],
            "uqsub lane {e}"
        );
    }

    // SHADD D: arithmetic halving; UHADD B: logical halving.
    let a = [0x8000_0000_0000_0000u64, 0x7fff_ffff_ffff_ffff, u64::MAX, 0];
    let b = [0u64, 0x7fff_ffff_ffff_ffff, 0, 1];
    let expected = [0xc000_0000_0000_0000u64, 0x7fff_ffff_ffff_ffff, u64::MAX, 0];
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(6, SveSize::D, e, a[e as usize]);
        s.set_z_lane(7, SveSize::D, e, b[e as usize]);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_binary_word(0x4410_8000, SveSize::D, 6, 0, 7),
    )
    .unwrap();
    for e in 0..lanes(SveSize::D) {
        assert_eq!(s.z_lane(6, SveSize::D, e), expected[e as usize], "shadd");
    }
    let a = [0xffu64, 1, 0x80, 0x7f];
    let b = [1u64, 1, 0x80, 0x7f];
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(8, SveSize::B, e, a[e as usize % a.len()]);
        s.set_z_lane(9, SveSize::B, e, b[e as usize % b.len()]);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_binary_word(0x4411_8000, SveSize::B, 8, 0, 9),
    )
    .unwrap();
    assert_eq!(s.z_lane(8, SveSize::B, 0), 0x80);
    assert_eq!(s.z_lane(8, SveSize::B, 1), 1);
    assert_eq!(s.z_lane(8, SveSize::B, 2), 0x80);

    // Both forms merge: only lane 0 is active, lane 1 keeps the old Zdn value.
    s.set_pr(1, bit(SveSize::S, 0));
    for (word, old) in [
        (
            sve2_sat_sub_word(false, SveSize::S, 10, 1, 11),
            0xdead_0001u64,
        ),
        (
            sve2_binary_word(0x4410_8000, SveSize::S, 10, 1, 11),
            0xdead_0001,
        ),
        (
            sve2_binary_word(0x4411_8000, SveSize::S, 10, 1, 11),
            0xdead_0001,
        ),
    ] {
        for e in 0..lanes(SveSize::S) {
            s.set_z_lane(10, SveSize::S, e, if e == 0 { 0 } else { old });
            s.set_z_lane(11, SveSize::S, e, 1);
        }
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(s.z_lane(10, SveSize::S, 1), old, "{word:08x}");
    }
}

#[test]
fn sve2_saturating_unary_boundaries_and_merge() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    let src = [0x80u64, 0xff, 0, 0x7f];
    let abs_expected = [0x7fu64, 1, 0, 0x7f];
    let neg_expected = [0x7fu64, 1, 0, 0x81];
    for (word, expected) in [
        (
            sve2_unary_sat_word(false, SveSize::B, 2, 0, 1),
            abs_expected,
        ),
        (sve2_unary_sat_word(true, SveSize::B, 2, 0, 1), neg_expected),
    ] {
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(1, SveSize::B, e, src[e as usize % src.len()]);
        }
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::B) {
            assert_eq!(
                s.z_lane(2, SveSize::B, e),
                expected[e as usize % expected.len()],
                "{word:08x} lane {e}"
            );
        }
    }

    // D: the most negative element saturates to the signed maximum for both forms.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(3, SveSize::D, e, 0x8000_0000_0000_0000);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_unary_sat_word(false, SveSize::D, 4, 0, 3),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0), 0x7fff_ffff_ffff_ffff);
    step_word(
        &mut s,
        &mut m,
        sve2_unary_sat_word(true, SveSize::D, 5, 0, 3),
    )
    .unwrap();
    assert_eq!(s.z_lane(5, SveSize::D, 0), 0x7fff_ffff_ffff_ffff);

    // Merge and the FPSR invariant.
    s.fpsr = 0;
    s.set_pr(1, bit(SveSize::S, 0));
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(
            6,
            SveSize::S,
            e,
            if e == 0 { 0x8000_0000 } else { 0xdead_0000 },
        );
        s.set_z_lane(7, SveSize::S, e, 0x8000_0000);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_unary_sat_word(true, SveSize::S, 6, 1, 7),
    )
    .unwrap();
    assert_eq!(s.z_lane(6, SveSize::S, 0), 0x7fff_ffff);
    assert_eq!(s.z_lane(6, SveSize::S, 1), 0xdead_0000);
    assert_eq!(s.fpsr, 0);
}

#[test]
fn sve2_saturating_doubling_multiply_high() {
    let mut s = new_state();
    let mut m = mem();

    // B: INT8_MIN * INT8_MIN = 16384, doubled and shifted to 128 -> saturates to 127.
    let a = [0x80u64, 0x7f, 0xff, 0x01, 0x40, 0xc0, 0x02, 0xfe];
    let b = [0x80u64, 0x7f, 0x7f, 0x7f, 0x40, 0x40, 0x7f, 0x02];
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, a[e as usize % a.len()]);
        s.set_z_lane(3, SveSize::B, e, b[e as usize % b.len()]);
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, sve2_mulh_word(false, SveSize::B, 4, 2, 3)).unwrap();
    let expected = [0x7fu64, 0x7e, 0xff, 0, 0x20, 0xe0, 0x01, 0xff];
    for e in 0..lanes(SveSize::B) {
        assert_eq!(
            s.z_lane(4, SveSize::B, e),
            expected[e as usize % expected.len()],
            "sqdmulh"
        );
    }
    assert_eq!(s.fpsr, 0, "SQDMULH does not set FPSR.QC");
    step_word(&mut s, &mut m, sve2_mulh_word(true, SveSize::B, 5, 2, 3)).unwrap();
    // Rounding adds 2^(esize-1) before the shift; only the near-zero cases change.
    let expected = [0x7fu64, 0x7e, 0xff, 0x01, 0x20, 0xe0, 0x02, 0];
    for e in 0..lanes(SveSize::B) {
        assert_eq!(
            s.z_lane(5, SveSize::B, e),
            expected[e as usize % expected.len()],
            "sqrdmulh"
        );
    }

    // H: 0x4000 * 0x4000 is 2^28, doubled to 2^29, high half 0x2000.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(6, SveSize::H, e, 0x4000);
        s.set_z_lane(7, SveSize::H, e, 0x4000);
    }
    step_word(&mut s, &mut m, sve2_mulh_word(false, SveSize::H, 8, 6, 7)).unwrap();
    assert_eq!(s.z_lane(8, SveSize::H, 0), 0x2000);

    // D: INT64_MIN * INT64_MIN saturates to the maximum; INT64_MIN * 1 is -1.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(9, SveSize::D, e, 0x8000_0000_0000_0000);
        s.set_z_lane(10, SveSize::D, e, 0x8000_0000_0000_0000);
    }
    step_word(&mut s, &mut m, sve2_mulh_word(false, SveSize::D, 11, 9, 10)).unwrap();
    assert_eq!(s.z_lane(11, SveSize::D, 0), 0x7fff_ffff_ffff_ffff);
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(12, SveSize::D, e, 1);
    }
    step_word(&mut s, &mut m, sve2_mulh_word(false, SveSize::D, 13, 9, 12)).unwrap();
    assert_eq!(s.z_lane(13, SveSize::D, 0), u64::MAX);

    // D rounding boundary: 0x7fff... * 0x7fff... gives ...fffe, or ...ffff when rounded.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(14, SveSize::D, e, 0x7fff_ffff_ffff_ffff);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_mulh_word(false, SveSize::D, 15, 14, 14),
    )
    .unwrap();
    assert_eq!(s.z_lane(15, SveSize::D, 0), 0x7fff_ffff_ffff_fffe);
    step_word(&mut s, &mut m, sve2_mulh_word(true, SveSize::D, 16, 14, 14)).unwrap();
    assert_eq!(s.z_lane(16, SveSize::D, 0), 0x7fff_ffff_ffff_fffe);
}

#[test]
fn sve2_variable_shifts_by_register() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(0, PREG_MASK);

    // B: shift amounts 0,1,2,7,8,9,16,31; values alternate 0x80/0x7f.
    let shifts = [0u64, 1, 2, 7, 8, 9, 16, 31];
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, if e % 2 == 0 { 0x80 } else { 0x7f });
        s.set_z_lane(3, SveSize::B, e, shifts[e as usize % shifts.len()]);
    }
    let cases = [
        (
            Sve2ShiftKind::Asr,
            [0x80u64, 0x3f, 0xe0, 0, 0xff, 0, 0xff, 0],
        ),
        (Sve2ShiftKind::Lsr, [0x80u64, 0x3f, 0x20, 0, 0, 0, 0, 0]),
        (Sve2ShiftKind::Lsl, [0x80u64, 0xfe, 0, 0x80, 0, 0, 0, 0]),
    ];
    for (kind, expected) in cases {
        let word = sve2_shift_reg_word(SveSize::B, kind, 2, 0, 3);
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::B) {
            assert_eq!(
                s.z_lane(2, SveSize::B, e),
                expected[e as usize % expected.len()],
                "{kind:?} lane {e}"
            );
        }
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(2, SveSize::B, e, if e % 2 == 0 { 0x80 } else { 0x7f });
        }
    }

    // D: shifts 0,1,63 and 64 on all-ones and the sign bit.
    let shifts = [0u64, 1, 63, 64];
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(4, SveSize::D, e, u64::MAX);
        s.set_z_lane(5, SveSize::D, e, shifts[e as usize]);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_shift_reg_word(SveSize::D, Sve2ShiftKind::Asr, 4, 0, 5),
    )
    .unwrap();
    for e in 0..lanes(SveSize::D) {
        assert_eq!(s.z_lane(4, SveSize::D, e), u64::MAX, "asr d lane {e}");
    }
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(4, SveSize::D, e, u64::MAX);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_shift_reg_word(SveSize::D, Sve2ShiftKind::Lsr, 4, 0, 5),
    )
    .unwrap();
    let expected = [u64::MAX, 0x7fff_ffff_ffff_ffff, 1, 0];
    for e in 0..lanes(SveSize::D) {
        assert_eq!(s.z_lane(4, SveSize::D, e), expected[e as usize], "lsr d");
    }
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(4, SveSize::D, e, u64::MAX);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_shift_reg_word(SveSize::D, Sve2ShiftKind::Lsl, 4, 0, 5),
    )
    .unwrap();
    let expected = [u64::MAX, 0xffff_ffff_ffff_fffe, 1 << 63, 0];
    for e in 0..lanes(SveSize::D) {
        assert_eq!(s.z_lane(4, SveSize::D, e), expected[e as usize], "lsl d");
    }

    // Merge: only lane 0 is active; lane 1 keeps the destination's old value.
    s.set_pr(1, bit(SveSize::S, 0));
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(
            6,
            SveSize::S,
            e,
            if e == 0 { 0x8000_0000 } else { 0x1234_5678 },
        );
        s.set_z_lane(7, SveSize::S, e, 4);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_shift_reg_word(SveSize::S, Sve2ShiftKind::Asr, 6, 1, 7),
    )
    .unwrap();
    assert_eq!(s.z_lane(6, SveSize::S, 0), 0xf800_0000);
    assert_eq!(s.z_lane(6, SveSize::S, 1), 0x1234_5678);
}

#[test]
fn sve_compare_register_forms_and_aliases() {
    let mut s = new_state();
    let mut m = mem();

    let a = [
        5u64,
        0x8000_0000,
        0x7fff_ffff,
        0xffff_ffff,
        0,
        7,
        0xffff_fff9,
        0x8000_0000,
    ];
    let b = [5u64, 0, 0x8000_0000, 1, 0, 0xffff_ffff, 7, 0x8000_0000];
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, a[e as usize]);
        s.set_z_lane(3, SveSize::S, e, b[e as usize]);
    }
    // Partial governing predicate: inactive destination bits must be cleared, not merged.
    let pg = bit(SveSize::S, 0)
        | bit(SveSize::S, 1)
        | bit(SveSize::S, 2)
        | bit(SveSize::S, 3)
        | bit(SveSize::S, 6)
        | bit(SveSize::S, 7);
    s.set_pr(1, pg);
    s.set_pr(2, PREG_MASK);
    for (kind, active) in [
        (
            SveCmpKind::Eq,
            [true, false, false, false, false, false, false, true],
        ),
        (
            SveCmpKind::Gt,
            [false, false, true, false, false, false, false, false],
        ),
        (
            SveCmpKind::Ge,
            [true, false, true, false, false, false, false, true],
        ),
    ] {
        let word = sve_cmp_word(kind, SveSize::S, 2, 1, 2, 3);
        step_word(&mut s, &mut m, word).unwrap();
        let mut expected = 0u32;
        for e in 0..lanes(SveSize::S) {
            if e < 8 && active[e as usize] && pg & bit(SveSize::S, e) != 0 {
                expected |= bit(SveSize::S, e);
            }
        }
        assert_eq!(s.pr(2), expected, "{kind:?}");
    }

    // CMLT/CMLE: the assembler emits CMPGT/CMPGE with the sources swapped. Exercising that
    // operand order must produce Zn < Zm and Zn <= Zm respectively.
    s.set_pr(1, PREG_MASK);
    s.set_pr(2, PREG_MASK);
    step_word(
        &mut s,
        &mut m,
        sve_cmp_word(SveCmpKind::Gt, SveSize::S, 2, 1, 3, 2),
    )
    .unwrap();
    let mut expected = 0u32;
    for e in 0..lanes(SveSize::S) {
        if e < 8 && (a[e as usize] as u32 as i32) < (b[e as usize] as u32 as i32) {
            expected |= bit(SveSize::S, e);
        }
    }
    assert_eq!(s.pr(2), expected, "cmlt alias");
    step_word(
        &mut s,
        &mut m,
        sve_cmp_word(SveCmpKind::Ge, SveSize::S, 2, 1, 3, 2),
    )
    .unwrap();
    expected = 0;
    for e in 0..lanes(SveSize::S) {
        if e < 8 && (a[e as usize] as u32 as i32) <= (b[e as usize] as u32 as i32) {
            expected |= bit(SveSize::S, e);
        }
    }
    assert_eq!(s.pr(2), expected, "cmle alias");

    // Byte and doubleword widths, including signed INT_MIN/INT_MAX ordering.
    s.set_pr(1, PREG_MASK);
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(
            4,
            SveSize::D,
            e,
            [0x8000_0000_0000_0000u64, 0x7fff_ffff_ffff_ffff, 0, 1][e as usize],
        );
        s.set_z_lane(
            5,
            SveSize::D,
            e,
            [0x8000_0000_0000_0000u64, 0, 1, 0x8000_0000_0000_0000][e as usize],
        );
    }
    step_word(
        &mut s,
        &mut m,
        sve_cmp_word(SveCmpKind::Gt, SveSize::D, 3, 1, 4, 5),
    )
    .unwrap();
    let expected = bit(SveSize::D, 1) | bit(SveSize::D, 3);
    assert_eq!(s.pr(3), expected);
    step_word(
        &mut s,
        &mut m,
        sve_cmp_word(SveCmpKind::Eq, SveSize::D, 3, 1, 4, 5),
    )
    .unwrap();
    assert_eq!(s.pr(3), bit(SveSize::D, 0));
}

#[test]
fn sve_table_lookup_single_and_two_registers() {
    let mut s = new_state();
    let mut m = mem();

    // Single-register byte table: Z1 holds bytes 0..31.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, e as u64);
        s.set_z_lane(
            2,
            SveSize::B,
            e,
            [0u64, 1, 31, 32, 33, 63, 255, 7][e as usize % 8],
        );
    }
    step_word(&mut s, &mut m, tbl_word(SveSize::B, 1, 3, 1, 2)).unwrap();
    assert_eq!(s.z_lane(3, SveSize::B, 0), 0);
    assert_eq!(s.z_lane(3, SveSize::B, 1), 1);
    assert_eq!(s.z_lane(3, SveSize::B, 2), 31);
    assert_eq!(s.z_lane(3, SveSize::B, 3), 0, "out of range writes zero");
    assert_eq!(s.z_lane(3, SveSize::B, 4), 0);

    // Two-register byte table: Z1 then Z2 hold bytes 0..31 and 32..63.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, 32 + e as u64);
        s.set_z_lane(
            4,
            SveSize::B,
            e,
            [0u64, 31, 32, 33, 63, 64, 255, 7][e as usize % 8],
        );
    }
    step_word(&mut s, &mut m, tbl_word(SveSize::B, 2, 6, 1, 4)).unwrap();
    assert_eq!(s.z_lane(6, SveSize::B, 0), 0);
    assert_eq!(s.z_lane(6, SveSize::B, 1), 31);
    assert_eq!(s.z_lane(6, SveSize::B, 2), 32);
    assert_eq!(s.z_lane(6, SveSize::B, 3), 33);
    assert_eq!(s.z_lane(6, SveSize::B, 4), 63);
    assert_eq!(s.z_lane(6, SveSize::B, 5), 0);

    // Halfword table: Z7 holds halfwords 0x100, 0x101, ...; single-register lookup is
    // limited to 16 entries, two registers extend it to 32.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(7, SveSize::H, e, 0x100 + e as u64);
        s.set_z_lane(8, SveSize::H, e, 0x200 + e as u64);
        s.set_z_lane(9, SveSize::H, e, [0u64, 1, 15, 16][e as usize % 4]);
    }
    step_word(&mut s, &mut m, tbl_word(SveSize::H, 1, 10, 7, 9)).unwrap();
    assert_eq!(s.z_lane(10, SveSize::H, 0), 0x100);
    assert_eq!(s.z_lane(10, SveSize::H, 1), 0x101);
    assert_eq!(s.z_lane(10, SveSize::H, 2), 0x10f);
    assert_eq!(
        s.z_lane(10, SveSize::H, 3),
        0,
        "single H table has 16 entries"
    );
    step_word(&mut s, &mut m, tbl_word(SveSize::H, 2, 10, 7, 9)).unwrap();
    assert_eq!(s.z_lane(10, SveSize::H, 3), 0x200, "second table entry 16");

    // Doubleword table and the register-list wraparound: {Z31, Z0}.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(31, SveSize::D, e, 0xaaaa_0000 + e as u64);
        s.set_z_lane(0, SveSize::D, e, 0xbbbb_0000 + e as u64);
        s.set_z_lane(11, SveSize::D, e, [0u64, 3, 4, 7][e as usize]);
    }
    step_word(&mut s, &mut m, tbl_word(SveSize::D, 1, 12, 31, 11)).unwrap();
    assert_eq!(s.z_lane(12, SveSize::D, 0), 0xaaaa_0000);
    assert_eq!(s.z_lane(12, SveSize::D, 1), 0xaaaa_0003);
    assert_eq!(
        s.z_lane(12, SveSize::D, 2),
        0,
        "single D table has 4 entries"
    );
    step_word(&mut s, &mut m, tbl_word(SveSize::D, 2, 12, 31, 11)).unwrap();
    assert_eq!(s.z_lane(12, SveSize::D, 2), 0xbbbb_0000, "wraps to Z0");
    assert_eq!(s.z_lane(12, SveSize::D, 3), 0xbbbb_0003);
}

/// `SSHLLB/T`/`USHLLB/T`: the `tsz` field is the source element width plus the shift.
fn sve2_shift_long_word(
    size: SveSize,
    zd: u32,
    zn: u32,
    shift: u32,
    top: bool,
    unsigned: bool,
) -> u32 {
    let base = match size {
        SveSize::B => 8u32,
        SveSize::H => 16,
        _ => 64,
    };
    (if unsigned { 0x4500_A800 } else { 0x4500_A000 })
        | ((base + shift) << 16)
        | if top { 0x400 } else { 0 }
        | (zn << 5)
        | zd
}

/// One narrowing shift: the `tsz` field is `base - shift`, with the base fixed by the source
/// width.
fn sve2_narrow_word(base: u32, size: SveSize, zd: u32, zn: u32, shift: u32, top: bool) -> u32 {
    let base_tsz = match size {
        SveSize::B => 48u32,
        SveSize::H => 64,
        _ => 128,
    };
    base | ((base_tsz - shift) << 16) | if top { 0x400 } else { 0 } | (zn << 5) | zd
}

/// One saturating narrowing extract.
fn sve2_xtn_word(op: Sve2XtnOp, size: SveSize, zd: u32, zn: u32, top: bool) -> u32 {
    let base = match op {
        Sve2XtnOp::Sqxtn => 0x4500_4000,
        Sve2XtnOp::Uqxtn => 0x4500_4800,
        Sve2XtnOp::Sqxtun => 0x4500_5000,
    };
    let tsz = match size {
        SveSize::B => 40u32,
        SveSize::H => 48,
        _ => 96,
    };
    base | (tsz << 16) | if top { 0x400 } else { 0 } | (zn << 5) | zd
}

#[test]
fn sve_compare_with_immediate_boundaries() {
    let mut s = new_state();
    let mut m = mem();
    // Byte lanes covering zero, both signs and the ends of the immediate range.
    let values = [0u64, 1, 0xff, 5, 0xfb, 0x7f, 0x80, 15, 16, 0xf0, 0x10, 2];
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, values[e as usize % values.len()]);
    }
    // Every lane except 5 is active, so lane 5 proves inactive bits are zeroed, not merged.
    let pg = PREG_MASK & !bit(SveSize::B, 5);
    s.set_pr(1, pg);
    for (kind, imm) in [
        (SveCmpKind::Eq, 0i32),
        (SveCmpKind::Ne, 0),
        (SveCmpKind::Gt, 0),
        (SveCmpKind::Ge, 0),
        (SveCmpKind::Lt, 0),
        (SveCmpKind::Le, 0),
        (SveCmpKind::Gt, -5),
        (SveCmpKind::Gt, 15),
        (SveCmpKind::Le, -16),
        (SveCmpKind::Ge, 7),
    ] {
        s.set_pr(2, PREG_MASK);
        let word = sve_cmp_imm_word(kind, SveSize::B, 2, 1, 2, imm);
        step_word(&mut s, &mut m, word).unwrap();
        let mut expected = 0u32;
        for e in 0..lanes(SveSize::B) {
            if pg & bit(SveSize::B, e) == 0 {
                continue;
            }
            let value = values[e as usize % values.len()] as u8 as i8;
            let immediate = imm as i8;
            let matches = match kind {
                SveCmpKind::Eq => value == immediate,
                SveCmpKind::Ne => value != immediate,
                SveCmpKind::Gt => value > immediate,
                SveCmpKind::Ge => value >= immediate,
                SveCmpKind::Lt => value < immediate,
                SveCmpKind::Le => value <= immediate,
            };
            if matches {
                expected |= bit(SveSize::B, e);
            }
        }
        assert_eq!(s.pr(2), expected, "{kind:?} #{imm}");
    }
    assert_eq!(s.pr(2) & bit(SveSize::B, 5), 0, "inactive bit stays zero");
}

#[test]
fn sve2_minmax_immediate_boundaries() {
    let mut s = new_state();
    let mut m = mem();
    let values = [i64::MIN, i64::MAX, -5, 5, 0, -1, 127, -128];
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(3, SveSize::D, e, values[e as usize] as u64);
    }
    // smax #-5: the minimum saturates up to the immediate, everything else is kept.
    step_word(
        &mut s,
        &mut m,
        sve2_minmax_imm_word(0x0000, SveSize::D, 3, 0xfb),
    )
    .unwrap();
    // The operation field is bits 21:16: SMAX 0x28, UMAX 0x29, SMIN 0x2A, UMIN 0x2B.

    assert_eq!(s.z_lane(3, SveSize::D, 0), (-5i64) as u64);
    assert_eq!(s.z_lane(3, SveSize::D, 1), i64::MAX as u64);
    assert_eq!(s.z_lane(3, SveSize::D, 2), (-5i64) as u64);
    assert_eq!(s.z_lane(3, SveSize::D, 3), 5);
    // smin #7.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(3, SveSize::D, e, values[e as usize] as u64);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_minmax_imm_word(0x2_0000, SveSize::D, 3, 7),
    )
    .unwrap();
    assert_eq!(s.z_lane(3, SveSize::D, 0), i64::MIN as u64);
    assert_eq!(s.z_lane(3, SveSize::D, 1), 7);
    assert_eq!(s.z_lane(3, SveSize::D, 3), 5);
    // umax/umin with a byte immediate move the value in both directions.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, [0u64, 100, 255, 5][e as usize % 4]);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_minmax_imm_word(0x1_0000, SveSize::B, 4, 200),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::B, 0), 200);
    assert_eq!(s.z_lane(4, SveSize::B, 1), 200);
    assert_eq!(s.z_lane(4, SveSize::B, 2), 255);
    assert_eq!(s.z_lane(4, SveSize::B, 3), 200);
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, [0u64, 100, 255, 5][e as usize % 4]);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_minmax_imm_word(0x3_0000, SveSize::B, 4, 5),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::B, 0), 0);
    assert_eq!(s.z_lane(4, SveSize::B, 1), 5);
    assert_eq!(s.z_lane(4, SveSize::B, 2), 5);
    assert_eq!(s.z_lane(4, SveSize::B, 3), 5);
}

#[test]
fn sve2_halving_subtract_and_rounding_hadd() {
    let mut s = new_state();
    let mut m = mem();
    let a = [i64::MIN, i64::MAX, 0, 255];
    let b = [i64::MAX, i64::MIN, 1, 0];
    // Partial predicate: the last lane keeps the old destination value.
    let pg = bit(SveSize::D, 0) | bit(SveSize::D, 1) | bit(SveSize::D, 2);
    s.set_pr(1, pg);
    for (op, base) in [
        (Sve2IntOp::Shsub, 0x4412_8000u32),
        (Sve2IntOp::Uhsub, 0x4413_8000),
        (Sve2IntOp::Urhadd, 0x4415_8000),
    ] {
        for e in 0..lanes(SveSize::D) {
            s.set_z_lane(2, SveSize::D, e, a[e as usize] as u64);
            s.set_z_lane(3, SveSize::D, e, b[e as usize] as u64);
        }
        s.set_z_lane(2, SveSize::D, 3, 0xdead_0000);
        step_word(&mut s, &mut m, sve2_binary_word(base, SveSize::D, 2, 1, 3)).unwrap();
        assert_eq!(
            s.z_lane(2, SveSize::D, 3),
            0xdead_0000,
            "inactive lane merged for {op:?}"
        );

        match op {
            Sve2IntOp::Shsub => {
                assert_eq!(s.z_lane(2, SveSize::D, 0), i64::MIN as u64);
                assert_eq!(s.z_lane(2, SveSize::D, 1), i64::MAX as u64);
            }
            Sve2IntOp::Uhsub => {
                assert_eq!(s.z_lane(2, SveSize::D, 0), 0, "unsigned max - max");
                assert_eq!(
                    s.z_lane(2, SveSize::D, 1),
                    u64::MAX,
                    "0x7fff.. - 0x8000.. floors to -1 before the shift"
                );
            }
            _ => {
                assert_eq!(
                    s.z_lane(2, SveSize::D, 0),
                    0x8000_0000_0000_0000,
                    "(0x8000.. + 0x7fff.. + 1) >> 1"
                );
                assert_eq!(s.z_lane(2, SveSize::D, 2), 1, "(0 + 1 + 1) >> 1");
            }
        }
    }
    // Byte boundaries for the unsigned forms.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, [0u64, 255, 1, 2][e as usize % 4]);
        s.set_z_lane(5, SveSize::B, e, [255u64, 0, 2, 1][e as usize % 4]);
    }
    s.set_pr(1, PREG_MASK);
    step_word(
        &mut s,
        &mut m,
        sve2_binary_word(0x4413_8000, SveSize::B, 4, 1, 5),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::B, 0), 0x80, "(0 - 255) >> 1");
    assert_eq!(s.z_lane(4, SveSize::B, 1), 127);
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, [0u64, 255, 1, 2][e as usize % 4]);
        s.set_z_lane(5, SveSize::B, e, [255u64, 0, 2, 1][e as usize % 4]);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_binary_word(0x4415_8000, SveSize::B, 4, 1, 5),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::B, 0), 128, "(0 + 255 + 1) >> 1");
    assert_eq!(s.z_lane(4, SveSize::B, 1), 128);
}

#[test]
fn sve2_mla_mls_mad_merge_and_wrap() {
    let mut s = new_state();
    let mut m = mem();
    let a = [1u64, 0x4000_0000, 0xffff_ffff, 7];
    let b = [2u64, 0x4000_0000, 2, 0xffff_ffff];
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, a[e as usize % 4]);
        s.set_z_lane(3, SveSize::S, e, b[e as usize % 4]);
        s.set_z_lane(4, SveSize::S, e, 4);
    }
    // Only lanes 0 and 1 are active.
    s.set_pr(1, bit(SveSize::S, 0) | bit(SveSize::S, 1));
    step_word(&mut s, &mut m, sve2_mla_word(SveSize::S, 2, 1, 3, 4, false)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 0), 9, "1 + 2 * 4");
    assert_eq!(
        s.z_lane(2, SveSize::S, 1),
        0x4000_0000,
        "the low 32 bits of the product wrap away"
    );
    assert_eq!(
        s.z_lane(2, SveSize::S, 2),
        0xffff_ffff,
        "inactive lane merged"
    );
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, a[e as usize % 4]);
    }
    step_word(&mut s, &mut m, sve2_mla_word(SveSize::S, 2, 1, 3, 4, true)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 0), 0xffff_fff9, "1 - 8");
    assert_eq!(s.z_lane(2, SveSize::S, 1), 0x4000_0000);
    assert_eq!(
        s.z_lane(2, SveSize::S, 2),
        0xffff_ffff,
        "inactive lane merged"
    );
    // MAD: Zdn = Za + Zdn * Zm, with Za the fourth operand.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, a[e as usize % 4]);
        s.set_z_lane(3, SveSize::S, e, b[e as usize % 4]);
        s.set_z_lane(4, SveSize::S, e, 0x100);
    }
    step_word(&mut s, &mut m, sve2_mad_word(SveSize::S, 2, 1, 3, 4)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 0), 0x102, "0x100 + 1 * 2");
    assert_eq!(
        s.z_lane(2, SveSize::S, 1),
        0x100,
        "0x100 + the wrapped product"
    );
    assert_eq!(
        s.z_lane(2, SveSize::S, 2),
        0xffff_ffff,
        "inactive lane merged"
    );
}

#[test]
fn sve2_widening_long_forms_bottom_and_top() {
    let mut s = new_state();
    let mut m = mem();
    // Byte sources: even lanes hold the bottom half, odd lanes the top half.
    for e in 0..lanes(SveSize::B) {
        let value = if e % 2 == 0 { 0x80 } else { 0x7f };
        s.set_z_lane(2, SveSize::B, e, value);
        s.set_z_lane(3, SveSize::B, e, if e % 2 == 0 { 1 } else { 2 });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_0000, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0xff81, "saddlb: -128 + 1");
    assert_eq!(s.z_lane(4, SveSize::H, 15), 0xff81, "last bottom lane");
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_0000, 1, 4, 2, 3, true),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::H, 0),
        0x0081,
        "saddlt uses the odd byte: 127 + 2"
    );
    // Unsigned forms zero-extend.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, 0xff);
        s.set_z_lane(3, SveSize::B, e, 1);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_0800, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x0100, "uaddlb 255 + 1");
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_1800, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x00fe, "usublb 255 - 1");
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_1000, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::H, 0),
        0xfffe,
        "ssublb: 0xff is -1, so -1 - 1"
    );
    // Absolute differences and multiplies.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, 0x9c);
        s.set_z_lane(3, SveSize::B, e, 3);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_3000, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x67, "sabdlb |-100 - 3|");
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_3800, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x99, "uabdlb 156 - 3");
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, 0x80);
        s.set_z_lane(3, SveSize::B, e, 0x80);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_7000, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x4000, "smullb 16384");
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_7800, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x4000, "umullb 128 * 128");
    // SQDMULL saturates the doubled product of the most negative source.
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4500_6000, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x7fff, "sqdmullb saturates");
    // Saturating doubling multiply with accumulate, adding and subtracting.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, 2);
        s.set_z_lane(3, SveSize::B, e, 3);
    }
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(4, SveSize::H, e, 0xaaaa);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4400_6000, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::H, 0),
        0xaab6,
        "sqdmlalb -21846 + 2 * 2 * 3"
    );
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(4, SveSize::H, e, 0xaaaa);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_long_word(0x4400_6800, 1, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::H, 0),
        0xaa9e,
        "sqdmlslb -21846 - 2 * 2 * 3"
    );
}

#[test]
fn sve2_shift_left_long_bottom_and_top() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(2, SveSize::B, e, if e % 2 == 0 { 0x80 } else { 3 });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_shift_long_word(SveSize::B, 4, 2, 2, false, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0xfe00, "-128 << 2");
    step_word(
        &mut s,
        &mut m,
        sve2_shift_long_word(SveSize::B, 4, 2, 2, true, false),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::H, 0),
        0x000c,
        "3 << 2 from the top half"
    );
    // The widest form: a D destination from S sources, shifted by 31.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, if e % 2 == 0 { 0x8000_0000 } else { 1 });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_shift_long_word(SveSize::S, 4, 2, 31, false, true),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0), 0x4000_0000_0000_0000);
    step_word(
        &mut s,
        &mut m,
        sve2_shift_long_word(SveSize::S, 4, 2, 31, true, true),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0), 1 << 31);
}

#[test]
fn sve2_narrowing_shift_layout_and_saturation() {
    let mut s = new_state();
    let mut m = mem();
    // The destination is pre-filled so the B form's cleared top half and the T form's merge
    // are both visible.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(4, SveSize::H, e, 0xaaaa);
        s.set_z_lane(5, SveSize::H, e, 0xaaaa);
        s.set_z_lane(2, SveSize::H, e, 0x0123);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_1000, SveSize::B, 4, 2, 3, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x0024, "shrnb zero-extends");
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_1000, SveSize::B, 5, 2, 3, true),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(5, SveSize::H, 0),
        0x24aa,
        "shrnt merges the top half"
    );
    // Shifting by the full source width truncates to the high byte.
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_1000, SveSize::B, 4, 2, 8, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x0001, "0x0123 >> 8");
    // Signed saturation at both ends.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(2, SveSize::H, e, if e % 2 == 0 { 0x7fff } else { 0x8000 });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_2000, SveSize::B, 4, 2, 8, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x007f);
    assert_eq!(s.z_lane(4, SveSize::H, 1), 0x0080);
    // Signed-to-unsigned saturation clamps negatives to zero.
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_0000, SveSize::B, 4, 2, 1, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x00ff);
    assert_eq!(s.z_lane(4, SveSize::H, 1), 0x0000);
    // Unsigned shift right saturates at the destination maximum.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(2, SveSize::H, e, 0xffff);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_3000, SveSize::B, 4, 2, 1, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x00ff);
    // Rounding forms add half the divisor before the shift.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(2, SveSize::H, e, if e % 2 == 0 { 7 } else { 0xfff9 });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_2800, SveSize::B, 4, 2, 1, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x0004, "(7 + 1) >> 1");
    assert_eq!(
        s.z_lane(4, SveSize::H, 1),
        0x00fd,
        "(-7 + 1) >> 1 floors to -3"
    );
    step_word(
        &mut s,
        &mut m,
        sve2_narrow_word(0x4500_3800, SveSize::B, 4, 2, 1, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x0004, "(7 + 1) >> 1 unsigned");
}

#[test]
fn sve2_narrowing_extract_layout_and_saturation() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(4, SveSize::H, e, 0xaaaa);
        s.set_z_lane(5, SveSize::H, e, 0xaaaa);
        s.set_z_lane(2, SveSize::H, e, if e % 2 == 0 { 0x0180 } else { 0xffff });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_xtn_word(Sve2XtnOp::Sqxtn, SveSize::B, 4, 2, false),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::H, 0),
        0x007f,
        "sqxtnb saturates 384 to 127"
    );
    assert_eq!(
        s.z_lane(4, SveSize::H, 1),
        0x00ff,
        "sqxtnb keeps -1 as 0xff"
    );
    step_word(
        &mut s,
        &mut m,
        sve2_xtn_word(Sve2XtnOp::Sqxtn, SveSize::B, 5, 2, true),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(5, SveSize::H, 0),
        0x7faa,
        "sqxtnt merges the low half"
    );
    step_word(
        &mut s,
        &mut m,
        sve2_xtn_word(Sve2XtnOp::Sqxtun, SveSize::B, 4, 2, false),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::H, 0),
        0x00ff,
        "sqxtunb saturates 384 to 255"
    );
    assert_eq!(s.z_lane(4, SveSize::H, 1), 0x0000, "sqxtunb clamps -1 to 0");
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(2, SveSize::H, e, 0x0300);
    }
    step_word(
        &mut s,
        &mut m,
        sve2_xtn_word(Sve2XtnOp::Uqxtn, SveSize::B, 4, 2, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x00ff, "uqxtnb caps at 255");
    // Doubleword to word narrowing.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(2, SveSize::D, e, if e % 2 == 0 { 0x1_0000_0000 } else { 7 });
    }
    step_word(
        &mut s,
        &mut m,
        sve2_xtn_word(Sve2XtnOp::Uqxtn, SveSize::S, 4, 2, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0) & 0xffff_ffff, 0xffff_ffff);
    assert_eq!(s.z_lane(4, SveSize::D, 0) >> 32, 0, "top half zeroed");
}

#[test]
fn sve2_extend_narrow_merge() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(2, SveSize::H, e, 0x0180);
        s.set_z_lane(4, SveSize::H, e, 0x5555);
    }
    // Only lane 0 is active.
    s.set_pr(1, bit(SveSize::H, 0));
    step_word(
        &mut s,
        &mut m,
        sve2_extend_word(SveSize::H, SveSize::B, 4, 1, 2, false, true),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0xff80, "sxtb sign-extends 0x80");
    assert_eq!(s.z_lane(4, SveSize::H, 1), 0x5555, "inactive lane merged");
    step_word(
        &mut s,
        &mut m,
        sve2_extend_word(SveSize::H, SveSize::B, 4, 1, 2, true, true),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x0080, "uxtb zero-extends 0x80");
    // The source width comes from the opcode, not from the destination: SXTB .D extends the
    // low byte, SXTW .D extends the low word.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(2, SveSize::D, e, 0x8000_0080);
        s.set_z_lane(4, SveSize::D, e, 0);
    }
    s.set_pr(1, PREG_MASK);
    step_word(
        &mut s,
        &mut m,
        sve2_extend_word(SveSize::D, SveSize::S, 4, 1, 2, false, true),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0), 0xffff_ffff_8000_0080);
    step_word(
        &mut s,
        &mut m,
        sve2_extend_word(SveSize::D, SveSize::S, 4, 1, 2, true, true),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::D, 0), 0x0000_0000_8000_0080);
    step_word(
        &mut s,
        &mut m,
        sve2_extend_word(SveSize::D, SveSize::B, 4, 1, 2, false, true),
    )
    .unwrap();
    assert_eq!(
        s.z_lane(4, SveSize::D, 0),
        0xffff_ffff_ffff_ff80,
        "sxtb .d sign-extends only the low byte"
    );
}

#[test]
fn sve2p2_extend_narrow_zeroing() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(2, SveSize::H, e, 0x0180);
        s.set_z_lane(4, SveSize::H, e, 0x5555);
    }
    // Lane 0 active, lane 1 inactive and zeroed by the /Z class.
    s.set_pr(1, bit(SveSize::H, 0));
    step_word(
        &mut s,
        &mut m,
        sve2_extend_word(SveSize::H, SveSize::B, 4, 1, 2, false, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0xff80);
    assert_eq!(s.z_lane(4, SveSize::H, 1), 0, "inactive lane zeroed");
    step_word(
        &mut s,
        &mut m,
        sve2_extend_word(SveSize::H, SveSize::B, 4, 1, 2, true, false),
    )
    .unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 0), 0x0080);
    assert_eq!(s.z_lane(4, SveSize::H, 1), 0);
}

#[test]
fn sve2p2_fp_unary_zeroing_executes() {
    let mut s = new_state();
    let mut m = mem();
    // FSQRT /Z: lane 0 active (sqrt(4.0) = 2.0), lane 1 inactive and zeroed.
    s.set_z_lane(1, SveSize::H, 0, 0x4400);
    s.set_z_lane(1, SveSize::H, 1, 0x4400);
    s.set_z_lane(0, SveSize::H, 0, 0x1234);
    s.set_z_lane(0, SveSize::H, 1, 0x1234);
    s.set_pr(0, bit(SveSize::H, 0));
    step_word(&mut s, &mut m, 0x645b_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x4000, "fsqrt /z lane 0");
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0, "fsqrt /z zeroes lane 1");

    // BFCVT /Z: 1.0f32 becomes bf16 1.0 in lane 0 and lane 1 is zeroed.
    s.set_z_lane(1, SveSize::S, 0, 0x3f80_0000);
    s.set_z_lane(1, SveSize::S, 1, 0x4000_0000);
    s.set_z_lane(0, SveSize::H, 0, 0x1234);
    s.set_z_lane(0, SveSize::H, 1, 0x1234);
    s.set_pr(0, bit(SveSize::S, 0));
    step_word(&mut s, &mut m, 0x649a_c020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x3f80, "bfcvt /z 1.0");
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0, "bfcvt /z zeroes lane 1");

    // FCVTZS /Z at equal widths: -1.5 truncates toward zero to -1.
    s.set_z_lane(1, SveSize::H, 0, 0xbe00);
    s.set_z_lane(1, SveSize::H, 1, 0x4100);
    s.set_z_lane(0, SveSize::H, 0, 0x1234);
    s.set_z_lane(0, SveSize::H, 1, 0x1234);
    s.set_pr(0, bit(SveSize::H, 0));
    step_word(&mut s, &mut m, 0x645e_c020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0xffff, "fcvtzs -1.5 -> -1");
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0, "fcvtzs /z zeroes lane 1");

    // FCVTZU D->S /Z: the architectural container is D, so the 32-bit result is
    // zero-extended and inactive elements are zeroed at 64-bit granularity.
    s.set_z_lane(1, SveSize::D, 0, 0x4008_0000_0000_0000); // 3.0
    s.set_z_lane(1, SveSize::D, 1, 0xc000_0000_0000_0000); // -2.0 -> saturates to 0
    s.set_z_lane(0, SveSize::D, 0, 0x1111_1111_1111_1111);
    s.set_z_lane(0, SveSize::D, 1, 0x1111_1111_1111_1111);
    s.set_pr(0, bit(SveSize::D, 0));
    step_word(&mut s, &mut m, 0x64de_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::D, 0), 3, "fcvtzu d->s /z");
    assert_eq!(
        s.z_lane(0, SveSize::D, 1),
        0,
        "fcvtzu d->s /z zeroes lane 1"
    );

    // FCVTNT /Z (S->H) writes the odd half element and zeroes the even one.
    s.set_z_lane(1, SveSize::S, 0, 0x3f80_0000);
    s.set_z_lane(1, SveSize::S, 1, 0x4000_0000);
    s.set_z_lane(0, SveSize::S, 0, 0x1111_1111);
    s.set_pr(0, bit(SveSize::S, 0));
    step_word(&mut s, &mut m, 0x6480_a020).unwrap();
    assert_eq!(
        s.z_lane(0, SveSize::H, 0),
        0,
        "fcvtnt /z zeroes the even half"
    );
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0x3c00, "fcvtnt /z 1.0 -> h");

    // FCVTLT /Z (H->S) reads the odd half element and zeroes inactive widths.
    s.set_z_lane(1, SveSize::H, 1, 0x4000);
    s.set_z_lane(0, SveSize::S, 0, 0x1111_1111);
    s.set_pr(0, bit(SveSize::S, 0));
    step_word(&mut s, &mut m, 0x6481_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::S, 0), 0x4000_0000, "fcvtlt /z 2.0");
}

#[test]
fn fcvtz_cross_width_merging_uses_the_larger_container() {
    let mut s = new_state();
    let mut m = mem();
    // H->D: -2.5 truncates to -2 in a 64-bit container.
    s.set_z_lane(1, SveSize::H, 0, 0xc100);
    s.set_pr(0, bit(SveSize::D, 0));
    step_word(&mut s, &mut m, 0x655e_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::D, 0), 0xffff_ffff_ffff_fffe);

    // S->D: 1.5 truncates to 1.
    s.set_z_lane(1, SveSize::S, 0, 0x3fc0_0000);
    step_word(&mut s, &mut m, 0x65dc_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::D, 0), 1);

    // D->S: -1.5 truncates to -1 and the signed result is sign-extended into the D
    // container; the unsigned form saturates to 0.
    s.set_z_lane(1, SveSize::D, 0, 0xbff8_0000_0000_0000);
    step_word(&mut s, &mut m, 0x65d8_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::D, 0), 0xffff_ffff_ffff_ffff);
    step_word(&mut s, &mut m, 0x65d9_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::D, 0), 0);
}

#[test]
fn sve_b16b16_nonwidening_arithmetic() {
    let mut s = new_state();
    let mut m = mem();
    // BFADD /M: 1.0 + 2.0 = 3.0, inactive lane keeps the destination.
    s.set_z_lane(0, SveSize::H, 0, 0x3f80);
    s.set_z_lane(0, SveSize::H, 1, 0x3f80);
    s.set_z_lane(1, SveSize::H, 0, 0x4000);
    s.set_z_lane(1, SveSize::H, 1, 0x4000);
    s.set_pr(0, bit(SveSize::H, 0));
    step_word(&mut s, &mut m, 0x6500_8020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x4040, "bfadd 1 + 2");
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0x3f80, "bfadd merges lane 1");

    // BFSUB: 1.0 - 0.5 = 0.5.
    s.set_z_lane(0, SveSize::H, 0, 0x3f80);
    s.set_z_lane(1, SveSize::H, 0, 0x3f00);
    s.set_pr(0, PREG_MASK);
    step_word(&mut s, &mut m, 0x6501_8020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x3f00, "bfsub 1 - 0.5");

    // BFMUL: 1.5 * 2.0 = 3.0.
    s.set_z_lane(0, SveSize::H, 0, 0x3fc0);
    s.set_z_lane(1, SveSize::H, 0, 0x4000);
    step_word(&mut s, &mut m, 0x6502_8020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x4040, "bfmul 1.5 * 2");

    // BFMAX/BFMIN: 1.0 and 2.0.
    s.set_z_lane(0, SveSize::H, 0, 0x3f80);
    s.set_z_lane(1, SveSize::H, 0, 0x4000);
    step_word(&mut s, &mut m, 0x6506_8020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x4000, "bfmax");
    s.set_z_lane(0, SveSize::H, 0, 0x3f80);
    step_word(&mut s, &mut m, 0x6507_8020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x3f80, "bfmin");

    // BFMLA: 1.0 + 2.0 * 3.0 = 7.0.  BFMLS: 1.0 - 2.0 * 3.0 = -5.0.
    s.set_z_lane(0, SveSize::H, 0, 0x3f80);
    s.set_z_lane(1, SveSize::H, 0, 0x4000);
    s.set_z_lane(2, SveSize::H, 0, 0x4040);
    step_word(&mut s, &mut m, 0x6522_0020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x40e0, "bfmla 1 + 2*3");
    s.set_z_lane(0, SveSize::H, 0, 0x3f80);
    step_word(&mut s, &mut m, 0x6522_2020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0xc0a0, "bfmls 1 - 2*3");

    // Overflow rounds to infinity under RNE and raises Overflow with Inexact.
    s.set_z_lane(0, SveSize::H, 0, 0x7f7f);
    s.set_z_lane(1, SveSize::H, 0, 0x4000);
    step_word(&mut s, &mut m, 0x6502_8020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x7f80, "bfmul overflow");
    let fpsr = s.fpsr;
    assert_ne!(fpsr & (1 << 2), 0, "overflow flag");
    assert_ne!(fpsr & (1 << 4), 0, "inexact flag");
}

#[test]
fn unallocated_sve_word_traps_undefined() {
    let mut s = new_state();
    let mut m = mem();
    let inst = Inst {
        addr: PC,
        word: 0x0400_8020,
        op: Op::Unallocated,
    };
    assert!(matches!(
        execute(&mut s, &mut m, &inst),
        Err(Trap::Undefined { .. })
    ));
}

/// Every architectural vector length, in bits.
const ALL_VLS: [u32; 5] = [128, 256, 512, 1024, 2048];

#[test]
fn sve_ops_track_every_vector_length() {
    for vl in ALL_VLS {
        let mut s = new_state();
        s.set_vl_bits(vl).unwrap();
        let mut m = mem();
        let vbytes = vl / 8;

        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let lanes = s.sve_elements(size);
            assert_eq!(lanes, vbytes / size.bytes(), "vl {vl} size {size:?}");

            // PTRUE ALL covers exactly the current byte lanes.
            step_word(&mut s, &mut m, ptrue_word(size, 7, 0b11111)).unwrap();
            let pred = s.pred(7);
            assert_eq!(pred.count_ones(), lanes, "vl {vl} {size:?} ptrue");
            for e in 0..lanes {
                assert!(pred.bit(e * size.bytes()), "vl {vl} {size:?} lane {e}");
            }

            // A full-width unpredicated immediate add writes exactly the current lanes.
            s.set_zr(0, ZReg::ZERO);
            step_word(&mut s, &mut m, add_imm_word(size, 0, 1, false, false)).unwrap();
            for e in 0..lanes {
                assert_eq!(s.z_lane(0, size, e), 1, "vl {vl} {size:?} lane {e}");
            }
            if vl < 2048 {
                assert_eq!(
                    s.z_lane(0, size, lanes),
                    0,
                    "vl {vl} {size:?} must not touch the lane past the VL"
                );
            }
        }

        // INDEX fills every D lane at the current VL.
        step_word(&mut s, &mut m, 0x04e1_4004).unwrap();
        let dlanes = s.sve_elements(SveSize::D);
        assert_eq!(s.z_lane(4, SveSize::D, dlanes - 1), u64::from(dlanes - 1));

        // WHILELT produces a prefix of the current S lane count.
        let slanes = s.sve_elements(SveSize::S);
        s.set_xr(2, 2);
        s.set_xr(3, u64::from(slanes));
        step_word(
            &mut s,
            &mut m,
            while_word(SveSize::S, 1, 2, 3, true, true, false),
        )
        .unwrap();
        assert_eq!(s.pred(1).count_ones(), slanes - 2, "vl {vl} whilelt");

        // MUL VL addressing scales by the current VL, not the 256-bit default.
        let mut buf = std::vec![0u8; 512];
        m.write(DATA, &buf).unwrap();
        s.set_xr(1, DATA);
        buf[0] = 0xab;
        m.write(DATA + u64::from(vbytes), &[0xab]).unwrap();
        step_word(
            &mut s,
            &mut m,
            ldst_imm_word(SveSize::B, SveSize::B, false, 1, 7, 1, 0),
        )
        .unwrap();
        assert_eq!(s.z_lane(0, SveSize::B, 0), 0xab, "vl {vl} mul-vl load");
        assert_eq!(s.z_lane(0, SveSize::B, 1), 0, "vl {vl} second byte");

        // TBL sees one table entry per byte lane at this VL.
        let blanes = s.sve_elements(SveSize::B);
        for e in 0..blanes {
            s.set_z_lane(1, SveSize::B, e, u64::from(e));
        }
        s.set_z_lane(2, SveSize::B, 0, u64::from(blanes - 1));
        step_word(&mut s, &mut m, tbl_word(SveSize::B, 1, 3, 1, 2)).unwrap();
        assert_eq!(
            s.z_lane(3, SveSize::B, 0),
            u64::from(blanes - 1),
            "vl {vl} tbl last entry"
        );
    }
}

#[test]
fn sve2_long_forms_track_every_vector_length() {
    for vl in ALL_VLS {
        let mut s = new_state();
        s.set_vl_bits(vl).unwrap();
        let mut m = mem();
        let blanes = s.sve_elements(SveSize::B);
        let hlanes = s.sve_elements(SveSize::H);
        assert_eq!(hlanes, blanes / 2);

        for e in 0..blanes {
            let (a, b) = if e % 2 == 0 { (0x80, 1) } else { (0x7f, 2) };
            s.set_z_lane(2, SveSize::B, e, a);
            s.set_z_lane(3, SveSize::B, e, b);
        }
        step_word(
            &mut s,
            &mut m,
            sve2_long_word(0x4500_0000, 1, 4, 2, 3, false),
        )
        .unwrap();
        for e in 0..hlanes {
            assert_eq!(
                s.z_lane(4, SveSize::H, e),
                0xff81,
                "vl {vl} saddlb lane {e}"
            );
        }
        if vl < 2048 {
            assert_eq!(s.z_lane(4, SveSize::H, hlanes), 0, "vl {vl} upper lane");
        }

        // Narrowing views the destination at the source width: the B form writes the
        // zero-extended byte into the low half of each current H element.
        for e in 0..hlanes {
            s.set_z_lane(2, SveSize::H, e, 0x1234);
        }
        s.set_zr(5, ZReg::ZERO);
        step_word(
            &mut s,
            &mut m,
            sve2_narrow_word(0x4500_1000, SveSize::B, 5, 2, 1, false),
        )
        .unwrap();
        for e in 0..hlanes {
            assert_eq!(s.z_lane(5, SveSize::H, e), 0x1a, "vl {vl} shrnb lane {e}");
        }
        if vl < 2048 {
            assert_eq!(
                s.z_lane(5, SveSize::H, hlanes),
                0,
                "vl {vl} narrow upper lane"
            );
        }
    }
}

#[test]
fn sve2_narrowing_extracts_track_every_vector_length() {
    for vl in ALL_VLS {
        let mut s = new_state();
        s.set_vl_bits(vl).unwrap();
        let mut m = mem();
        let dlanes = s.sve_elements(SveSize::D);
        let slanes = s.sve_elements(SveSize::S);
        assert_eq!(slanes, dlanes * 2);

        for e in 0..dlanes {
            let value = match e % 4 {
                0 => 0x7fff_ffff_ffff_ffff,
                1 => 0x8000_0000_0000_0000,
                2 => 1,
                _ => 0xffff_ffff_ffff_ffff,
            };
            s.set_z_lane(2, SveSize::D, e, value);
        }

        // UQXTNB: unsigned saturation, zero-extended into the low S half of each D element.
        s.set_zr(5, ZReg::ZERO);
        step_word(
            &mut s,
            &mut m,
            sve2_xtn_word(Sve2XtnOp::Uqxtn, SveSize::S, 5, 2, false),
        )
        .unwrap();
        for e in 0..dlanes {
            let raw = s.z_lane(2, SveSize::D, e);
            let expected = raw.min(0xffff_ffff);
            assert_eq!(
                s.z_lane(5, SveSize::S, e * 2),
                expected,
                "vl {vl} uqxtnb lane {e}"
            );
            assert_eq!(
                s.z_lane(5, SveSize::S, e * 2 + 1),
                0,
                "vl {vl} uqxtnb top half {e}"
            );
        }

        // UQXTNT: the result goes to the top S half and the low half stays unchanged.
        for e in 0..slanes {
            s.set_z_lane(5, SveSize::S, e, 0xaaaa_aaaa);
        }
        step_word(
            &mut s,
            &mut m,
            sve2_xtn_word(Sve2XtnOp::Uqxtn, SveSize::S, 5, 2, true),
        )
        .unwrap();
        for e in 0..dlanes {
            let raw = s.z_lane(2, SveSize::D, e);
            assert_eq!(
                s.z_lane(5, SveSize::S, e * 2),
                0xaaaa_aaaa,
                "vl {vl} uqxtnt low half {e}"
            );
            assert_eq!(
                s.z_lane(5, SveSize::S, e * 2 + 1),
                raw.min(0xffff_ffff),
                "vl {vl} uqxtnt top half {e}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// SVE2 permute and memory wave
// ---------------------------------------------------------------------------

fn permute_word(kind: u32, size: SveSize, zd: u32, zn: u32, zm: u32) -> u32 {
    0x0520_6000 | (kind << 10) | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | zd
}

fn ppermute_word(kind: u32, pd: u32, pn: u32, pm: u32) -> u32 {
    0x0520_4000 | (kind << 10) | (pm << 16) | (pn << 5) | pd
}

fn bitwise_word(op: u32, zdn: u32, zm: u32, zk: u32) -> u32 {
    op | (zm << 16) | (zk << 5) | zdn
}

fn rev_word(size: SveSize, zd: u32, zn: u32) -> u32 {
    0x0538_3800 | (size.log2_bytes() << 22) | (zn << 5) | zd
}

fn rev_elem_word(base: u32, zdn: u32, pg: u32, zm: u32) -> u32 {
    base | (pg << 10) | (zm << 5) | zdn
}

fn multi_word(store: bool, msize: SveSize, nregs: u32, imm: u32, rm: u32, scalar: bool) -> u32 {
    let mut word = if store {
        if scalar { 0xE400_6000 } else { 0xE400_E000 }
    } else if scalar {
        0xA400_C000
    } else {
        0xA400_E000
    };
    word |= (msize_code(msize) << 23) | ((nregs - 1) << 21);
    if store && !scalar {
        word |= 1 << 20;
    }
    if scalar {
        word |= rm << 16;
    } else {
        word |= (imm & 0xf) << 16;
    }
    word | (1 << 5)
}

fn msize_code(size: SveSize) -> u32 {
    size as u32
}

fn ld1r_word(base: u32, zt: u32, pg: u32, rn: u32, imm: u32) -> u32 {
    base | (imm << 16) | (pg << 10) | (rn << 5) | zt
}

fn gather_word(base: u32, zt: u32, pg: u32, rn: u32, zm: u32) -> u32 {
    base | (zm << 16) | (pg << 10) | (rn << 5) | zt
}

#[test]
fn sve2_vector_permutes() {
    let mut s = new_state();
    let mut m = mem();
    for size in [SveSize::B, SveSize::D] {
        let n = lanes(size) as u64;
        for e in 0..n {
            s.set_z_lane(0, size, e as u32, 0x10 + e);
            s.set_z_lane(1, size, e as u32, 0x80 + e);
        }
        for (kind, base) in [
            (rox_a64::SvePermuteKind::Zip1, 0u32),
            (rox_a64::SvePermuteKind::Zip2, 1),
            (rox_a64::SvePermuteKind::Uzp1, 2),
            (rox_a64::SvePermuteKind::Uzp2, 3),
            (rox_a64::SvePermuteKind::Trn1, 4),
            (rox_a64::SvePermuteKind::Trn2, 5),
        ] {
            let word = permute_word(base, size, 2, 0, 1);
            step_word(&mut s, &mut m, word).unwrap();
            for e in 0..n {
                let expected = match kind {
                    rox_a64::SvePermuteKind::Zip1 => {
                        if e % 2 == 0 {
                            0x10 + e / 2
                        } else {
                            0x80 + e / 2
                        }
                    }
                    rox_a64::SvePermuteKind::Zip2 => {
                        if e % 2 == 0 {
                            0x10 + n / 2 + e / 2
                        } else {
                            0x80 + n / 2 + e / 2
                        }
                    }
                    rox_a64::SvePermuteKind::Uzp1 => {
                        if e < n / 2 {
                            0x10 + 2 * e
                        } else {
                            0x80 + 2 * (e - n / 2)
                        }
                    }
                    rox_a64::SvePermuteKind::Uzp2 => {
                        if e < n / 2 {
                            0x10 + 2 * e + 1
                        } else {
                            0x80 + 2 * (e - n / 2) + 1
                        }
                    }
                    rox_a64::SvePermuteKind::Trn1 => {
                        if e % 2 == 0 {
                            0x10 + e
                        } else {
                            0x80 + e - 1
                        }
                    }
                    rox_a64::SvePermuteKind::Trn2 => {
                        if e % 2 == 0 {
                            0x10 + e + 1
                        } else {
                            0x80 + e
                        }
                    }
                };
                assert_eq!(
                    s.z_lane(2, size, e as u32),
                    expected,
                    "{kind:?} {size:?} lane {e}"
                );
            }
        }
    }
}

#[test]
fn sve2_predicate_permutes_and_rev() {
    let mut s = new_state();
    let mut m = mem();
    // p1 has every other bit starting at 0, p2 starting at 1.
    let mut p1 = rox_state::PReg::ZERO;
    let mut p2 = rox_state::PReg::ZERO;
    for b in 0..32 {
        p1.set_bit(2 * b, true);
        p2.set_bit(2 * b + 1, true);
    }
    s.set_pred(1, p1);
    s.set_pred(2, p2);
    for (kind, base) in [
        (rox_a64::SvePermuteKind::Zip1, 0u32),
        (rox_a64::SvePermuteKind::Zip2, 1),
        (rox_a64::SvePermuteKind::Uzp1, 2),
        (rox_a64::SvePermuteKind::Uzp2, 3),
        (rox_a64::SvePermuteKind::Trn1, 4),
        (rox_a64::SvePermuteKind::Trn2, 5),
    ] {
        let word = ppermute_word(base, 4, 1, 2);
        step_word(&mut s, &mut m, word).unwrap();
        let got = s.pred(4);
        for e in 0..32u32 {
            let expected = match kind {
                rox_a64::SvePermuteKind::Zip1 => {
                    if e % 2 == 0 {
                        p1.bit(e / 2)
                    } else {
                        p2.bit(e / 2)
                    }
                }
                rox_a64::SvePermuteKind::Zip2 => {
                    if e % 2 == 0 {
                        p1.bit(16 + e / 2)
                    } else {
                        p2.bit(16 + e / 2)
                    }
                }
                rox_a64::SvePermuteKind::Uzp1 => {
                    if e < 16 {
                        p1.bit(2 * e)
                    } else {
                        p2.bit(2 * (e - 16))
                    }
                }
                rox_a64::SvePermuteKind::Uzp2 => {
                    if e < 16 {
                        p1.bit(2 * e + 1)
                    } else {
                        p2.bit(2 * (e - 16) + 1)
                    }
                }
                rox_a64::SvePermuteKind::Trn1 => {
                    if e % 2 == 0 {
                        p1.bit(e)
                    } else {
                        p2.bit(e - 1)
                    }
                }
                rox_a64::SvePermuteKind::Trn2 => {
                    if e % 2 == 0 {
                        p1.bit(e + 1)
                    } else {
                        p2.bit(e)
                    }
                }
            };
            assert_eq!(got.bit(e), expected, "{kind:?} bit {e}");
        }
    }

    // REV reverses the element order.
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let n = lanes(size);
        for e in 0..n {
            s.set_z_lane(0, size, e, 0x40 + e as u64);
        }
        step_word(&mut s, &mut m, rev_word(size, 1, 0)).unwrap();
        for e in 0..n {
            assert_eq!(
                s.z_lane(1, size, e),
                0x40 + u64::from(n - 1 - e),
                "rev {size:?} lane {e}"
            );
        }
    }

    // REVB/REVH/REVW swap units inside each active element and merge inactive ones.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(0, SveSize::H, e, 0xdead);
        s.set_z_lane(1, SveSize::H, e, 0x1122 + e as u64);
    }
    s.set_pr(0, PREG_MASK);
    step_word(&mut s, &mut m, rev_elem_word(0x0564_8000, 0, 0, 1)).unwrap();
    for e in 0..lanes(SveSize::H) {
        let swapped = (0x1122u16 + e as u16).swap_bytes();
        assert_eq!(s.z_lane(0, SveSize::H, e), u64::from(swapped), "revb {e}");
    }
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(1, SveSize::S, e, 0x1122_3344 + e as u64);
    }
    step_word(&mut s, &mut m, rev_elem_word(0x05a5_8000, 0, 0, 1)).unwrap();
    for e in 0..lanes(SveSize::S) {
        let swapped = (0x1122_3344u32 + e).rotate_left(16);
        assert_eq!(s.z_lane(0, SveSize::S, e), u64::from(swapped), "revh {e}");
    }
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(1, SveSize::D, e, 0x1122_3344_5566_7788);
    }
    step_word(&mut s, &mut m, rev_elem_word(0x05e6_8000, 0, 0, 1)).unwrap();
    for e in 0..lanes(SveSize::D) {
        assert_eq!(
            s.z_lane(0, SveSize::D, e),
            0x5566_7788_1122_3344,
            "revw {e}"
        );
    }
    // Inactive lanes merge the old destination.
    s.set_pr(0, 0);
    s.set_z_lane(0, SveSize::H, 0, 0xaaaa);
    step_word(&mut s, &mut m, rev_elem_word(0x0564_8000, 0, 0, 1)).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0xaaaa);
}

#[test]
fn sve2_bitwise_ternary() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(0, SveSize::D, e, 0x0f0f_0f0f_0f0f_0f0f);
        s.set_z_lane(1, SveSize::D, e, 0x00ff_00ff_00ff_00ff);
        s.set_z_lane(2, SveSize::D, e, 0x3333_3333_3333_3333);
    }
    for (op, base) in [
        (rox_a64::SveBitwiseOp::Bsl, 0x0420_3C00u32),
        (rox_a64::SveBitwiseOp::Eor3, 0x0420_3800),
        (rox_a64::SveBitwiseOp::Bcax, 0x0460_3800),
        (rox_a64::SveBitwiseOp::Bsl1n, 0x0460_3C00),
        (rox_a64::SveBitwiseOp::Bsl2n, 0x04A0_3C00),
        (rox_a64::SveBitwiseOp::Nbsl, 0x04E0_3C00),
    ] {
        for e in 0..lanes(SveSize::D) {
            s.set_z_lane(0, SveSize::D, e, 0x0f0f_0f0f_0f0f_0f0f);
        }
        step_word(&mut s, &mut m, bitwise_word(base, 0, 1, 2)).unwrap();
        let a = 0x0f0f_0f0f_0f0f_0f0fu64;
        let b = 0x00ff_00ff_00ff_00ffu64;
        let c = 0x3333_3333_3333_3333u64;
        let expected = match op {
            rox_a64::SveBitwiseOp::Bsl => (a & c) | (b & !c),
            rox_a64::SveBitwiseOp::Eor3 => a ^ b ^ c,
            rox_a64::SveBitwiseOp::Bcax => a ^ (b & !c),
            rox_a64::SveBitwiseOp::Bsl1n => (!a & c) | (b & !c),
            rox_a64::SveBitwiseOp::Bsl2n => (a & c) | (!b & !c),
            rox_a64::SveBitwiseOp::Nbsl => (!a & c) | (!b & !c),
        };
        for e in 0..lanes(SveSize::D) {
            assert_eq!(s.z_lane(0, SveSize::D, e), expected, "{op:?} lane {e}");
        }
    }
}

#[test]
fn sve2_structure_loads_and_stores() {
    let mut s = new_state();
    let mut m = mem();
    let mut data = [0u8; 128];
    for (i, b) in data.iter_mut().enumerate() {
        *b = i as u8;
    }
    m.write(DATA, &data).unwrap();
    s.set_xr(1, DATA);
    s.set_pr(0, PREG_MASK);
    // ld2b {z0.b, z1.b}, p0/z, [x1]
    let ld2b = multi_word(false, SveSize::B, 2, 0, 0, false) | (1 << 5);
    step_word(&mut s, &mut m, ld2b).unwrap();
    for e in 0..lanes(SveSize::B) {
        assert_eq!(s.z_lane(0, SveSize::B, e), (2 * e) as u64);
        assert_eq!(s.z_lane(1, SveSize::B, e), (2 * e + 1) as u64);
    }
    // ld3h {z4.h-z6.h}, p0/z, [x1, x2, lsl #1]
    let ld3h = multi_word(false, SveSize::H, 3, 0, 2, true) | 4 | (1 << 5);
    s.set_xr(2, 2); // byte offset for element 1: DATA + 2*(3*0+... ) no, rm is a byte offset scaled by 2
    // The address is DATA + (2 << 1) = DATA + 4, so element 0 register r reads
    // DATA + 4 + (0*3+r)*2.
    step_word(&mut s, &mut m, ld3h).unwrap();
    for e in 0..lanes(SveSize::H) {
        for r in 0..3u32 {
            let off = (4 + (e * 3 + r) * 2) as usize;
            let expected = u64::from(u16::from_le_bytes([data[off], data[off + 1]]));
            assert_eq!(
                s.z_lane((4 + r) as u8, SveSize::H, e),
                expected,
                "ld3h r{r} e{e}"
            );
        }
    }
    // st3h {z4.h-z6.h}, p0, [x1, #3, mul vl]
    let st3h = multi_word(true, SveSize::H, 3, 0, 0, false) | 4 | (1 << 5);
    let dst = DATA + 0x200;
    s.set_xr(1, dst);
    step_word(&mut s, &mut m, st3h).unwrap();
    let mut got = [0u8; 96];
    m.read(dst, &mut got).unwrap();
    for e in 0..lanes(SveSize::H) {
        for r in 0..3u32 {
            let off = ((e * 3 + r) * 2) as usize;
            let want = s.z_lane((4 + r) as u8, SveSize::H, e) as u16;
            assert_eq!(
                u16::from_le_bytes([got[off], got[off + 1]]),
                want,
                "st3h r{r} e{e}"
            );
        }
    }
    // ld4d {z8.d-z11.d}, p0/z, [x1] wraps only the list, not the predicate.
    let ld4d = multi_word(false, SveSize::D, 4, 0, 0, false) | 8;
    s.set_xr(1, DATA);
    step_word(&mut s, &mut m, ld4d).unwrap();
    for e in 0..lanes(SveSize::D) {
        for r in 0..4u32 {
            let off = ((e * 4 + r) * 8) as usize;
            let expected = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            assert_eq!(
                s.z_lane((8 + r) as u8, SveSize::D, e),
                expected,
                "ld4d r{r} e{e}"
            );
        }
    }
}

#[test]
fn sve2_ld1r_and_quad_replicate() {
    let mut s = new_state();
    let mut m = mem();
    let mut data = [0u8; 64];
    for (i, b) in data.iter_mut().enumerate() {
        *b = 0xa0 + i as u8;
    }
    m.write(DATA, &data).unwrap();
    s.set_xr(1, DATA);
    s.set_pr(0, PREG_MASK);
    // ld1rb {z0.b}, p0/z, [x1, #1]
    let w = ld1r_word(0x8440_8000, 0, 0, 1, 1);
    step_word(&mut s, &mut m, w).unwrap();
    for e in 0..lanes(SveSize::B) {
        assert_eq!(s.z_lane(0, SveSize::B, e), u64::from(data[1]));
    }
    // ld1rh {z1.h}, p0/z, [x1, #2]
    let w = ld1r_word(0x84C0_A000, 1, 0, 1, 1);
    step_word(&mut s, &mut m, w).unwrap();
    let want = u64::from(u16::from_le_bytes([data[2], data[3]]));
    for e in 0..lanes(SveSize::H) {
        assert_eq!(s.z_lane(1, SveSize::H, e), want);
    }
    // ld1rqd {z2.d}, p0/z, [x1, #1] replicates the quadword at DATA + 16.
    let w = ld1r_word(0xA580_2000, 2, 0, 1, 1);
    step_word(&mut s, &mut m, w).unwrap();
    for e in 0..lanes(SveSize::D) {
        let off = 16 + (e as usize % 2) * 8;
        let want = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        assert_eq!(s.z_lane(2, SveSize::D, e), want, "ld1rqd lane {e}");
    }
    // Inactive elements are zeroed.
    s.set_pr(0, 0);
    let w = ld1r_word(0x8440_8000, 3, 0, 1, 0);
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(3, SveSize::B, e, 0x55);
    }
    step_word(&mut s, &mut m, w).unwrap();
    assert_eq!(s.zr(3), rox_state::ZReg::ZERO);
}

#[test]
fn sve2_gather_and_scatter() {
    let mut s = new_state();
    let mut m = mem();
    let bytes: [u8; 64] = core::array::from_fn(|i| 0x30 + i as u8);
    m.write(DATA, &bytes).unwrap();
    s.set_xr(1, DATA);
    s.set_pr(0, PREG_MASK);
    // Index vector z2.s = 0, 3, 6, ... and gather unsigned bytes.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, u64::from(3 * e));
    }
    step_word(&mut s, &mut m, gather_word(0x8400_4000, 0, 0, 1, 2)).unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(s.z_lane(0, SveSize::S, e), u64::from(bytes[3 * e as usize]));
    }
    // Signed byte gather extends to 32 bits.
    let mut signed = [0u8; 64];
    for (i, b) in signed.iter_mut().enumerate() {
        *b = 0x80 + i as u8;
    }
    m.write(DATA, &signed).unwrap();
    step_word(&mut s, &mut m, gather_word(0x8400_0000, 0, 0, 1, 2)).unwrap();
    for e in 0..lanes(SveSize::S) {
        let want = (signed[3 * e as usize] as i8) as i32 as u32 as u64;
        assert_eq!(s.z_lane(0, SveSize::S, e), want);
    }
    // 64-bit index gather of signed words.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(2, SveSize::D, e, 4 * e as u64);
    }
    step_word(&mut s, &mut m, gather_word(0xC540_8000, 0, 0, 1, 2)).unwrap();
    for e in 0..lanes(SveSize::D) {
        let off = 4 * e as usize;
        let raw = u32::from_le_bytes(signed[off..off + 4].try_into().unwrap());
        assert_eq!(s.z_lane(0, SveSize::D, e), raw as i32 as i64 as u64);
    }
    // Scatter low bytes with a 32-bit index to DATA + 0x200.
    let dst = DATA + 0x200;
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(3, SveSize::S, e, 0x1000 + e as u64);
        s.set_z_lane(2, SveSize::S, e, 2 * e as u64);
    }
    step_word(&mut s, &mut m, gather_word(0xE440_8000, 3, 0, 1, 2)).unwrap();
    let mut got = [0u8; 32];
    m.read(dst, &mut got).unwrap();
    for e in 0..lanes(SveSize::S) {
        // The base register was DATA, so the store lands at DATA + 2*e, not at dst.
        assert_eq!(got[e as usize], 0, "unused prefix must stay zero");
    }
    let mut at = [0u8; 64];
    m.read(DATA, &mut at).unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(at[2 * e as usize], (0x1000 + e as u64) as u8);
    }
    assert_eq!(dst, DATA + 0x200);
}

#[test]
fn sve2_sign_extending_contiguous_loads() {
    let mut s = new_state();
    let mut m = mem();
    let bytes: [u8; 64] = core::array::from_fn(|i| (0x80u8).wrapping_add(i as u8));
    m.write(DATA, &bytes).unwrap();
    s.set_xr(1, DATA);
    s.set_pr(0, PREG_MASK);
    // ld1sb {z0.s}, p0/z, [x1, #1, mul vl] with a zero VL offset is the same address.
    let w = 0xA5A0_A000 | (1 << 5);
    step_word(&mut s, &mut m, w).unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(
            s.z_lane(0, SveSize::S, e),
            (bytes[e as usize] as i8) as i32 as u32 as u64
        );
    }
    // ld1sw {z1.d}, p0/z, [x1, x2, lsl #2]
    let w = 0xA480_4000 | (2 << 16) | (1 << 5) | 1;
    s.set_xr(2, 4); // first word at DATA + 16
    step_word(&mut s, &mut m, w).unwrap();
    for e in 0..lanes(SveSize::D) {
        let off = 16 + 4 * e as usize;
        let raw = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        assert_eq!(s.z_lane(1, SveSize::D, e), raw as i32 as i64 as u64);
    }
}

#[test]
fn sve2_first_fault_and_non_fault_loads() {
    // First-fault stops at the first suppressed fault and clears FFR from there on.
    let mut s = new_state();
    let mut m = FlatMemory::new(0x3000);
    let bytes = [0x5au8; 0x1000];
    m.write(0x2000, &bytes).unwrap();
    s.set_xr(1, 0x2ff0);
    s.set_pr(0, PREG_MASK);
    s.set_ffr_pred(rox_state::PReg::ALL);
    // ldff1b {z0.b}, p0/z, [x1, x2] with x2 = 0.
    let w = 0xA400_6000 | (2 << 16) | (1 << 5);
    step_word(&mut s, &mut m, w).unwrap();
    let ffr = s.ffr_pred();
    for e in 0..16u32 {
        assert_eq!(s.z_lane(0, SveSize::B, e), 0x5a, "loaded lane {e}");
        assert!(ffr.bit(e), "ffr lane {e}");
    }
    for e in 16..32u32 {
        assert_eq!(s.z_lane(0, SveSize::B, e), 0, "faulted lane {e} is zero");
        assert!(!ffr.bit(e), "ffr cleared at lane {e}");
    }

    // A fault on the first active element is a real fault, not a suppressed one.
    let mut s = new_state();
    let mut m = FlatMemory::new(0x3000);
    s.set_xr(1, 0x3000);
    s.set_xr(2, 0);
    s.set_pr(0, PREG_MASK);
    s.set_ffr_pred(rox_state::PReg::ALL);
    let before = s.zr(0);
    let w = 0xA400_6000 | (2 << 16) | (1 << 5);
    let trap = step_word(&mut s, &mut m, w).unwrap_err();
    assert!(matches!(trap, Trap::MemoryFault { .. }));
    assert_eq!(s.zr(0), before);

    // Non-fault suppresses the fault, zeroes the element and never traps.
    let mut s = new_state();
    let mut m = FlatMemory::new(0x3000);
    let bytes = [0x5au8; 0x1000];
    m.write(0x2000, &bytes).unwrap();
    s.set_xr(1, 0x2ff0);
    s.set_pr(0, PREG_MASK);
    s.set_ffr_pred(rox_state::PReg::ALL);
    let w = 0xA410_A000 | (1 << 5);
    step_word(&mut s, &mut m, w).unwrap();
    let ffr = s.ffr_pred();
    for e in 0..16u32 {
        assert_eq!(
            s.z_lane(0, SveSize::B, e),
            0x5a,
            "non-fault loaded lane {e}"
        );
        assert!(ffr.bit(e));
    }
    for e in 16..32u32 {
        assert_eq!(s.z_lane(0, SveSize::B, e), 0, "non-fault lane {e}");
        assert!(!ffr.bit(e));
    }
}

/// Architectural dot-product reference for one accumulator element.
#[allow(clippy::too_many_arguments)]
fn dot_expect(
    acc: u64,
    a: &[u64],
    a_group: u32,
    b: &[u64],
    b_group: u32,
    sub: u32,
    signed_a: bool,
    signed_b: bool,
) -> u64 {
    let mut sum: i128 = 0;
    for i in 0..4u32 {
        let lhs = a[(4 * a_group + i) as usize];
        let rhs = b[(4 * b_group + i) as usize];
        let lhs = match (sub, signed_a) {
            (0, true) => i128::from(lhs as u8 as i8),
            (0, false) => i128::from(lhs as u8),
            (1, true) => i128::from(lhs as u16 as i16),
            (1, false) => i128::from(lhs as u16),
            _ => unreachable!(),
        };
        let rhs = match (sub, signed_b) {
            (0, true) => i128::from(rhs as u8 as i8),
            (0, false) => i128::from(rhs as u8),
            (1, true) => i128::from(rhs as u16 as i16),
            (1, false) => i128::from(rhs as u16),
            _ => unreachable!(),
        };
        sum += lhs * rhs;
    }
    acc.wrapping_add(sum as u64)
}

#[test]
fn sve_dot_products_vector_and_indexed() {
    let mut s = new_state();
    let mut m = mem();
    // Signed 8-bit sources into .S accumulators, unpredicated.
    let a_b: Vec<u64> = (0..lanes(SveSize::B))
        .map(|e| (e.wrapping_mul(37).wrapping_add(200) & 0xff) as u64)
        .collect();
    let b_b: Vec<u64> = (0..lanes(SveSize::B))
        .map(|e| (e.wrapping_mul(11).wrapping_add(90) & 0xff) as u64)
        .collect();
    for (e, &v) in a_b.iter().enumerate() {
        s.set_z_lane(9, SveSize::B, e as u32, v);
    }
    for (e, &v) in b_b.iter().enumerate() {
        s.set_z_lane(12, SveSize::B, e as u32, v);
    }
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(5, SveSize::S, e, 0x1000 + u64::from(e));
    }
    step_word(&mut s, &mut m, 0x448C_0125).unwrap();
    for e in 0..lanes(SveSize::S) {
        let want = dot_expect(
            (0x1000 + u64::from(e)) & 0xffff_ffff,
            &a_b,
            e,
            &b_b,
            e,
            0,
            true,
            true,
        );
        assert_eq!(
            s.z_lane(5, SveSize::S, e),
            want & 0xffff_ffff,
            "sdot lane {e}"
        );
    }
    // The lane just past the live VL is untouched.
    assert_eq!(s.z_lane(5, SveSize::S, lanes(SveSize::S)), 0);

    // Unsigned 16-bit sources into .D accumulators: 0xffff * 0xffff must not sign-extend.
    let a_h: Vec<u64> = (0..lanes(SveSize::H))
        .map(|e| {
            if e % 3 == 0 {
                0xffff
            } else {
                u64::from(e) * 7 + 1
            }
        })
        .collect();
    let b_h: Vec<u64> = (0..lanes(SveSize::H))
        .map(|e| {
            if e % 5 == 0 {
                0xffff
            } else {
                0x8000 + u64::from(e)
            }
        })
        .collect();
    for (e, &v) in a_h.iter().enumerate() {
        s.set_z_lane(9, SveSize::H, e as u32, v);
    }
    for (e, &v) in b_h.iter().enumerate() {
        s.set_z_lane(12, SveSize::H, e as u32, v);
    }
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(5, SveSize::D, e, u64::MAX - u64::from(e));
    }
    step_word(&mut s, &mut m, 0x44CC_0525).unwrap();
    for e in 0..lanes(SveSize::D) {
        let want = dot_expect(u64::MAX - u64::from(e), &a_h, e, &b_h, e, 1, false, false);
        assert_eq!(s.z_lane(5, SveSize::D, e), want, "udot lane {e}");
    }

    // Indexed .S form: group 2 of each 128-bit segment supplies the second source.
    for (e, &v) in a_b.iter().enumerate() {
        s.set_z_lane(1, SveSize::B, e as u32, v);
    }
    for (e, &v) in b_b.iter().enumerate() {
        s.set_z_lane(2, SveSize::B, e as u32, v);
    }
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(0, SveSize::S, e, 0);
    }
    step_word(&mut s, &mut m, 0x44B2_0020).unwrap();
    for e in 0..lanes(SveSize::S) {
        let group = (e - e % 4) + 2;
        let want = dot_expect(0, &a_b, e, &b_b, group, 0, true, true);
        assert_eq!(
            s.z_lane(0, SveSize::S, e),
            want & 0xffff_ffff,
            "sdot indexed lane {e}"
        );
    }

    // Mixed signs: sudot (signed x unsigned) and usdot (unsigned x signed).
    let signed: Vec<u64> = (0..lanes(SveSize::B))
        .map(|e| ((e as u64).wrapping_mul(53) + 180) & 0xff)
        .collect();
    let unsigned: Vec<u64> = (0..lanes(SveSize::B))
        .map(|e| ((e as u64).wrapping_mul(29) + 240) & 0xff)
        .collect();
    for (e, &v) in signed.iter().enumerate() {
        s.set_z_lane(1, SveSize::B, e as u32, v);
        s.set_z_lane(7, SveSize::B, e as u32, v);
    }
    for (e, &v) in unsigned.iter().enumerate() {
        s.set_z_lane(2, SveSize::B, e as u32, v);
        s.set_z_lane(9, SveSize::B, e as u32, v);
    }
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(0, SveSize::S, e, 0);
        s.set_z_lane(5, SveSize::S, e, 0);
    }
    step_word(&mut s, &mut m, 0x44A2_1C20).unwrap();
    for e in 0..lanes(SveSize::S) {
        let group = e - e % 4;
        let want = dot_expect(0, &signed, e, &unsigned, group, 0, true, false);
        assert_eq!(
            s.z_lane(0, SveSize::S, e),
            want & 0xffff_ffff,
            "sudot lane {e}"
        );
    }
    step_word(&mut s, &mut m, 0x44B7_1925).unwrap();
    for e in 0..lanes(SveSize::S) {
        let group = (e - e % 4) + 2;
        let want = dot_expect(0, &unsigned, e, &signed, group, 0, false, true);
        assert_eq!(
            s.z_lane(5, SveSize::S, e),
            want & 0xffff_ffff,
            "usdot lane {e}"
        );
    }
}
#[test]
fn sve2_match_and_nmatch_segments() {
    let mut s = new_state();
    let mut m = mem();
    // Segment-local search at VL=256: 32 .B elements in two 16-byte segments.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(3, SveSize::B, e, 0x33);
        s.set_z_lane(2, SveSize::B, e, 0x33);
    }
    // 0x11 lives in segment 0, 0x22 in segment 1 only.
    s.set_z_lane(3, SveSize::B, 0, 0x11);
    s.set_z_lane(3, SveSize::B, 16, 0x22);
    // Element 0 should not see segment 1, element 16 should not see segment 0.
    s.set_z_lane(2, SveSize::B, 0, 0x22);
    s.set_z_lane(2, SveSize::B, 16, 0x11);
    s.set_z_lane(2, SveSize::B, 1, 0x11);
    s.set_z_lane(2, SveSize::B, 17, 0x22);
    s.set_pr(1, PREG_MASK);
    s.set_pred(0, rox_state::PReg::ZERO);
    step_word(&mut s, &mut m, 0x4523_8440).unwrap();
    let p0 = s.pred(0);
    for e in 0..lanes(SveSize::B) {
        // Every 0x33 element finds another 0x33 in its own segment; only the two values
        // that exist solely in the other segment fail.
        let want = e != 0 && e != 16;
        assert_eq!(p0.bit(e), want, "match bit {e}");
    }
    // The instruction sets NZCV through PredTest(Pg, result, B).
    let f = s.nzcv();
    assert!(!f.n(), "N is the first active result bit");
    assert!(!f.z(), "some elements matched");
    assert!(!f.c(), "the last element matched, so C is clear");

    // NMATCH is the complement within the active elements.
    step_word(&mut s, &mut m, 0x4523_8450).unwrap();
    let p0 = s.pred(0);
    for e in 0..lanes(SveSize::B) {
        let want = e == 0 || e == 16;
        assert_eq!(p0.bit(e), want, "nmatch bit {e}");
    }
    let f = s.nzcv();
    assert!(f.n(), "the first element now matches");
    assert!(!f.z());
    assert!(f.c(), "the last element no longer matches, so C is set");

    // .H uses eight-element 128-bit segments, and inactive destination bits stay zero.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(7, SveSize::H, e, 0x1000);
        s.set_z_lane(9, SveSize::H, e, 0x1000);
    }
    s.set_z_lane(9, SveSize::H, 8, 0x2000);
    // Element 0 carries a value that only exists in segment 1, so it must not match.
    s.set_z_lane(7, SveSize::H, 0, 0x2000);
    s.set_z_lane(7, SveSize::H, 8, 0x2000);
    // Only even .H elements govern (bits 0, 4, 8, ...); odd elements stay inactive.
    s.set_pr(5, 0x1111_1111);
    step_word(&mut s, &mut m, 0x4569_94E3).unwrap();
    let p3 = s.pred(3);
    for e in 0..lanes(SveSize::H) {
        let active = e % 2 == 0;
        let want = active && e != 0;
        assert_eq!(p3.bit(e * 2), want, "match.h bit {e}");
        assert!(!p3.bit(e * 2 + 1), "inactive halfword bit {e}");
    }
}

#[test]
fn sve2_histcnt_prefix_and_predicate() {
    let mut s = new_state();
    let mut m = mem();
    let values = [5u64, 5, 7, 5, 7, 7, 5, 9];
    for (e, &v) in values.iter().enumerate() {
        s.set_z_lane(9, SveSize::S, e as u32, v);
        s.set_z_lane(12, SveSize::S, e as u32, v);
    }
    s.set_pr(3, PREG_MASK);
    step_word(&mut s, &mut m, 0x45AC_CD25).unwrap();
    let want = [1u64, 2, 1, 3, 2, 3, 4, 1];
    for e in 0..lanes(SveSize::S) {
        assert_eq!(s.z_lane(5, SveSize::S, e), want[e as usize], "histcnt {e}");
    }

    // Only even elements active: the count walks the active prefix and inactive
    // destination elements are zeroed.
    s.set_pr(3, 0x0101_0101);
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(5, SveSize::S, e, 0xdead);
    }
    step_word(&mut s, &mut m, 0x45AC_CD25).unwrap();
    for e in 0..lanes(SveSize::S) {
        let want = if e % 2 == 0 {
            // Active elements 0,2,4,6 carry 5,7,7,5.
            let value = values[e as usize];
            (0..=e)
                .filter(|i| i % 2 == 0 && values[*i as usize] == value)
                .count() as u64
        } else {
            0
        };
        assert_eq!(s.z_lane(5, SveSize::S, e), want, "masked histcnt {e}");
    }

    // The .D form counts at 64-bit granularity.
    for e in 0..lanes(SveSize::D) {
        let v = if e < 2 { 3 } else { 4 };
        s.set_z_lane(9, SveSize::D, e, v);
        s.set_z_lane(12, SveSize::D, e, if e == 0 { 3 } else { 4 });
    }
    step_word(&mut s, &mut m, 0x45EC_CD25).unwrap();
    assert_eq!(s.z_lane(5, SveSize::D, 0), 1);
    assert_eq!(s.z_lane(5, SveSize::D, 1), 1);
    assert_eq!(s.z_lane(5, SveSize::D, 2), 2);
    assert_eq!(s.z_lane(5, SveSize::D, 3), 3);
}

#[test]
fn sve2_histseg_segments() {
    let mut s = new_state();
    let mut m = mem();
    // Segment 0: eight 0x01 and eight 0x02 in Zm; Zn has one of each.
    for e in 0..16u32 {
        s.set_z_lane(12, SveSize::B, e, if e < 8 { 1 } else { 2 });
    }
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(9, SveSize::B, e, 0x01);
    }
    s.set_z_lane(9, SveSize::B, 5, 0x02);
    // Segment 1: Zm is all 0x05, Zn is all 0x05 apart from one byte that only exists in
    // segment 0, which must not be counted.
    for e in 16..lanes(SveSize::B) {
        s.set_z_lane(12, SveSize::B, e, 0x05);
        s.set_z_lane(9, SveSize::B, e, 0x05);
    }
    s.set_z_lane(9, SveSize::B, 20, 0x01);
    step_word(&mut s, &mut m, 0x452C_A125).unwrap();
    for e in 0..16u32 {
        let want = 8u64;
        assert_eq!(s.z_lane(5, SveSize::B, e), want, "segment 0 byte {e}");
    }
    for e in 16..lanes(SveSize::B) {
        let want = if e == 20 { 0 } else { 16 };
        assert_eq!(s.z_lane(5, SveSize::B, e), want, "segment 1 byte {e}");
    }
}

/// Carry-less polynomial multiply used as the reference for PMULLB/T.
fn polymul(a: u64, b: u64, bits: u32) -> u64 {
    let mut result = 0u64;
    for i in 0..bits {
        if (b >> i) & 1 != 0 {
            result ^= a << i;
        }
    }
    result
}

#[test]
fn sve2_wide_mac_pmull_xar_and_negated_selects() {
    let mut s = new_state();
    let mut m = mem();
    let silanes = lanes(SveSize::B);
    for e in 0..silanes {
        s.set_z_lane(
            1,
            SveSize::B,
            e,
            (e as u64).wrapping_mul(37).wrapping_add(3) & 0xff,
        );
        s.set_z_lane(
            2,
            SveSize::B,
            e,
            (e as u64).wrapping_mul(11).wrapping_add(200) & 0xff,
        );
    }
    let dlanes = lanes(SveSize::H);
    let seed: Vec<u64> = (0..dlanes)
        .map(|e| 0x8000u64.wrapping_add(e as u64))
        .collect();
    // SMLALB/T, SMLSLB/T, UMLALB/T, UMLSLB/T: word in 0x4442_4024 family.
    for (base, sub, unsigned, top) in [
        (0x4442_4024u32, false, false, false),
        (0x4442_4424, false, false, true),
        (0x4442_4824, false, true, false),
        (0x4442_4C24, false, true, true),
        (0x4442_5024, true, false, false),
        (0x4442_5424, true, false, true),
        (0x4442_5824, true, true, false),
        (0x4442_5C24, true, true, true),
    ] {
        for (e, &value) in seed.iter().enumerate() {
            s.set_z_lane(4, SveSize::H, e as u32, value);
        }
        step_word(&mut s, &mut m, base).unwrap();
        for e in 0..dlanes {
            let index = e * 2 + u32::from(top);
            let a = s.z_lane(1, SveSize::B, index);
            let b = s.z_lane(2, SveSize::B, index);
            let product = if unsigned {
                (a & 0xff) * (b & 0xff)
            } else {
                (signed_lane(a, SveSize::B) * signed_lane(b, SveSize::B)) as u64
            };
            let want = if sub {
                seed[e as usize].wrapping_sub(product) & 0xffff
            } else {
                seed[e as usize].wrapping_add(product) & 0xffff
            };
            assert_eq!(s.z_lane(4, SveSize::H, e), want, "{base:08x} lane {e}");
        }
    }
    // SQDMLALBT/SQDMLSLBT pair the even byte of Zn with the odd byte of Zm.
    for (base, sub) in [(0x4442_0824u32, false), (0x4442_0C24, true)] {
        for (e, &value) in seed.iter().enumerate() {
            s.set_z_lane(4, SveSize::H, e as u32, value);
        }
        step_word(&mut s, &mut m, base).unwrap();
        for e in 0..dlanes {
            let a = signed_lane(s.z_lane(1, SveSize::B, e * 2), SveSize::B);
            let b = signed_lane(s.z_lane(2, SveSize::B, e * 2 + 1), SveSize::B);
            // The doubling product saturates to the 16-bit signed range, and so does the sum.
            let product = (2 * a * b).clamp(-32768, 32767);
            let acc = i128::from(seed[e as usize] as u16 as i16);
            let value = if sub { acc - product } else { acc + product };
            let want = value.clamp(-32768, 32767) as u64 & 0xffff;
            assert_eq!(s.z_lane(4, SveSize::H, e), want, "{base:08x} lane {e}");
        }
    }

    // PMULLB/T: halfword destination from byte sources.
    for (base, top) in [(0x4542_6824u32, false), (0x4542_6C24, true)] {
        step_word(&mut s, &mut m, base).unwrap();
        for e in 0..dlanes {
            let index = e * 2 + u32::from(top);
            let want = polymul(
                s.z_lane(1, SveSize::B, index),
                s.z_lane(2, SveSize::B, index),
                SveSize::B.bits(),
            );
            assert_eq!(s.z_lane(4, SveSize::H, e), want, "{base:08x} lane {e}");
        }
    }

    // XAR at .D and .S: exclusive-OR then rotate right inside the element.
    for (base, size, shift) in [
        (0x04FD_3444u32, SveSize::D, 3u32),
        (0x047D_3444, SveSize::S, 3),
    ] {
        for e in 0..lanes(size) {
            s.set_z_lane(
                4,
                size,
                e,
                (e as u64).wrapping_mul(0x0123_4567) ^ 0xDEAD_BEEF,
            );
            s.set_z_lane(2, size, e, (e as u64).wrapping_mul(0x7654_3210) | 1);
        }
        let first: Vec<u64> = (0..lanes(size)).map(|e| s.z_lane(4, size, e)).collect();
        let second: Vec<u64> = (0..lanes(size)).map(|e| s.z_lane(2, size, e)).collect();
        step_word(&mut s, &mut m, base).unwrap();
        let bits = size.bits();
        let mask = lane_mask(size);
        for e in 0..lanes(size) {
            let value = (first[e as usize] ^ second[e as usize]) & mask;
            let want = ((value >> shift) | (value << (bits - shift))) & mask;
            assert_eq!(s.z_lane(4, size, e), want, "{base:08x} lane {e}");
        }
    }

    // BSL1N/BSL2N/NBSL over doublewords.
    for (base, op) in [(0x0461_3C44u32, 0u8), (0x04A1_3C44, 1), (0x04E1_3C44, 2)] {
        for e in 0..lanes(SveSize::D) {
            s.set_z_lane(
                4,
                SveSize::D,
                e,
                (e as u64).wrapping_mul(0x1111_2222_3333_4445),
            );
            s.set_z_lane(
                1,
                SveSize::D,
                e,
                (e as u64).wrapping_mul(0x5555_6666_7777_8889) ^ 1,
            );
            s.set_z_lane(
                2,
                SveSize::D,
                e,
                (e as u64).wrapping_mul(0x9999_AAAA_BBBB_CCCD) | 2,
            );
        }
        let first: Vec<u64> = (0..lanes(SveSize::D))
            .map(|e| s.z_lane(4, SveSize::D, e))
            .collect();
        step_word(&mut s, &mut m, base).unwrap();
        for e in 0..lanes(SveSize::D) {
            let x = first[e as usize];
            let y = s.z_lane(1, SveSize::D, e);
            let z = s.z_lane(2, SveSize::D, e);
            let want = match op {
                0 => (!x & z) | (y & !z),
                1 => (x & z) | (!y & !z),
                _ => (!x & z) | (!y & !z),
            };
            assert_eq!(s.z_lane(4, SveSize::D, e), want, "{base:08x} lane {e}");
        }
    }
}

#[test]
fn sve2_narrowing_add_sub_suqadd_and_saturating_shifts() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(7, 0xFFFF_FFFF);
    // ADDHNT/RSUBHNT write the high half of each wide element and preserve the low half.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, 0xaa);
    }
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(1, SveSize::H, e, 0x7f00 + e as u64);
        s.set_z_lane(2, SveSize::H, e, 0x0102 + e as u64);
    }
    let first: Vec<u64> = (0..lanes(SveSize::H))
        .map(|e| s.z_lane(1, SveSize::H, e))
        .collect();
    let second: Vec<u64> = (0..lanes(SveSize::H))
        .map(|e| s.z_lane(2, SveSize::H, e))
        .collect();
    // addhnt z4.b, z1.h, z2.h
    step_word(&mut s, &mut m, 0x4562_6424).unwrap();
    for e in 0..lanes(SveSize::H) {
        let sum = first[e as usize].wrapping_add(second[e as usize]);
        assert_eq!(
            s.z_lane(4, SveSize::B, e * 2),
            0xaa,
            "low half preserved at {e}"
        );
        assert_eq!(s.z_lane(4, SveSize::B, e * 2 + 1), (sum >> 8) & 0xff);
    }
    // rsubhnt z4.b, z1.h, z2.h: (a - b + 0x80) >> 8, wrapping, high half only.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, 0x55);
    }
    step_word(&mut s, &mut m, 0x4562_7C24).unwrap();
    for e in 0..lanes(SveSize::H) {
        let difference = first[e as usize]
            .wrapping_sub(second[e as usize])
            .wrapping_add(0x80);
        assert_eq!(s.z_lane(4, SveSize::B, e * 2), 0x55);
        assert_eq!(s.z_lane(4, SveSize::B, e * 2 + 1), (difference >> 8) & 0xff);
    }

    // SUQADD/USQADD merge inactive elements.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, 0x10);
        s.set_z_lane(2, SveSize::B, e, 0x20);
    }
    s.set_pr(1, 0x0000_5555);
    step_word(&mut s, &mut m, 0x441C_8444).unwrap(); // suqadd z4.b, p1/m, z4.b, z2.b
    for e in 0..lanes(SveSize::B) {
        let want = if (0x5555u32 >> e) & 1 != 0 {
            0x30
        } else {
            0x10
        };
        assert_eq!(s.z_lane(4, SveSize::B, e), want, "suqadd lane {e}");
    }
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, 0x7f);
        s.set_z_lane(2, SveSize::B, e, 0x80); // -128 as a signed byte
    }
    step_word(&mut s, &mut m, 0x441D_8444).unwrap(); // usqadd z4.b, p1/m, z4.b, z2.b
    for e in 0..lanes(SveSize::B) {
        // 0x7f + (-128) saturates unsigned to 0 on the active bytes.
        let want = if (0x5555u32 >> e) & 1 != 0 {
            0x00
        } else {
            0x7f
        };
        assert_eq!(s.z_lane(4, SveSize::B, e), want, "usqadd lane {e}");
    }

    // Immediate saturating shifts: SQSHL/UQSHL/SQSHLU at #3, every byte active again.
    s.set_pr(1, 0xFFFF_FFFF);
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, [0x7f, 0x80, 0xff, 0x01][e as usize % 4]);
    }
    let values = [0x7fu64, 0x80, 0xff, 0x01];
    // All three words encode #3; the signed/unsigned interpretation is the only difference.
    for word in [0x0406_8564u32, 0x0407_8564, 0x040F_8564] {
        for (e, value) in values.iter().enumerate() {
            s.set_z_lane(4, SveSize::B, e as u32, *value);
        }
        step_word(&mut s, &mut m, word).unwrap();
        let signed = [127i128, -128, -1, 1];
        let expected: [u64; 4] = match word {
            0x0406_8564 => signed.map(|v| rox_sem::sve_signed_sat(v << 3, 8)),
            0x0407_8564 => {
                let unsigned = [127i128, 128, 255, 1];
                unsigned.map(|v| rox_sem::sve_unsigned_sat(v << 3, 8))
            }
            _ => signed.map(|v| rox_sem::sve_unsigned_sat(v << 3, 8)),
        };
        for (e, want) in expected.iter().enumerate() {
            assert_eq!(s.z_lane(4, SveSize::B, e as u32), *want, "{word:08x}");
        }
    }

    // Register shifts with positive, negative, at-width and beyond-width amounts.
    let shift_amounts = [1u64, 0xff /* -1 */, 8, 9];
    let table = [
        (0x4402_8444u32, [0xfeu64, 0xc0, 0x00, 0x00]),
        (0x4403_8444, [0xfe, 0x40, 0x00, 0x00]),
        (0x4408_8444, [0x7f, 0xc0, 0x80, 0x7f]),
        (0x4409_8444, [0xfe, 0x40, 0xff, 0xff]),
        (0x440A_8444, [0x7f, 0xc0, 0x80, 0x7f]),
        (0x440B_8444, [0xfe, 0x40, 0xff, 0xff]),
    ];
    for (word, want) in table {
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(4, SveSize::B, e, values[e as usize % 4]);
            s.set_z_lane(2, SveSize::B, e, shift_amounts[e as usize % 4]);
        }
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..4u32 {
            assert_eq!(
                s.z_lane(4, SveSize::B, e),
                want[e as usize],
                "{word:08x} lane {e}"
            );
        }
    }
}

#[test]
fn sve2_pairwise_mul_and_greater_while() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(7, 0xFFFF_FFFF);
    // ADDP .S: even destinations pair Zdn, odd ones pair Zm from one element earlier.
    let a = [10u64, 1, 20, 2, 30, 3, 40, 4];
    let b = [100u64, 5, 200, 6, 300, 7, 400, 8];
    for (e, value) in a.iter().enumerate() {
        s.set_z_lane(0, SveSize::S, e as u32, *value);
    }
    for (e, value) in b.iter().enumerate() {
        s.set_z_lane(1, SveSize::S, e as u32, *value);
    }
    step_word(&mut s, &mut m, 0x4491_BC20).unwrap(); // addp z0.s, p7/m, z0.s, z1.s
    for e in 0..8usize {
        let want = if e % 2 == 0 {
            a[e] + a[e + 1]
        } else {
            b[e - 1] + b[e]
        };
        assert_eq!(s.z_lane(0, SveSize::S, e as u32), want, "addp lane {e}");
    }
    // SMAXP .D with a single active destination element: the rest merge from Zd.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(2, SveSize::D, e, 0x1111 + e as u64);
        s.set_z_lane(3, SveSize::D, e, 0x2222 + e as u64);
    }
    s.set_pr(1, 1);
    step_word(&mut s, &mut m, 0x44D4_A462).unwrap(); // smaxp z2.d, p1/m, z2.d, z3.d
    assert_eq!(s.z_lane(2, SveSize::D, 0), 0x1112);
    for e in 1..lanes(SveSize::D) {
        assert_eq!(s.z_lane(2, SveSize::D, e), 0x1111 + e as u64, "merge {e}");
    }

    // MUL .H keeps the low half of the product.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(1, SveSize::H, e, 0x8000 + e as u64);
        s.set_z_lane(2, SveSize::H, e, 3);
    }
    step_word(&mut s, &mut m, 0x0462_6024).unwrap(); // mul z4.h, z1.h, z2.h
    for e in 0..lanes(SveSize::H) {
        let want = (0x8000u64 + e as u64).wrapping_mul(3) & 0xffff;
        assert_eq!(s.z_lane(4, SveSize::H, e), want, "mul lane {e}");
    }

    // The greater-than WHILE forms walk down from the highest element.
    let top = lanes(SveSize::B) - 1;
    let top_bit = 1u32 << top;
    for (word, want, n, z) in [
        (0x2522_1020u32, top_bit, false, false), // whilege x1=5, x2=5
        (0x2522_1030, 0, false, true),           // whilegt x1=5, x2=5
        (0x2522_1820, top_bit, false, false),    // whilehs x1=5, x2=5
        (0x2522_1830, 0, false, true),           // whilehi x1=5, x2=5
        (0x2522_1820, 0, false, true),           // whilehs x1=3, x2=5
    ] {
        s.set_xr(1, if z && word == 0x2522_1820 { 3 } else { 5 });
        s.set_xr(2, 5);
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(s.pr(0), want, "{word:08x}");
        let flags = rox_state::Nzcv(s.nzcv);
        assert_eq!(flags.n(), n, "{word:08x} N");
        assert_eq!(flags.z(), z, "{word:08x} Z");
    }
}

#[test]
fn sve_compact_packs_active_elements() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(9, SveSize::S, e, 10 + u64::from(e));
    }
    // Elements 1, 3 and 5 active at VL=256.
    s.set_pr(3, (1 << 4) | (1 << 12) | (1 << 20));
    step_word(&mut s, &mut m, 0x05A1_8D25).unwrap();
    assert_eq!(s.z_lane(5, SveSize::S, 0), 11);
    assert_eq!(s.z_lane(5, SveSize::S, 1), 13);
    assert_eq!(s.z_lane(5, SveSize::S, 2), 15);
    for e in 3..lanes(SveSize::S) {
        assert_eq!(s.z_lane(5, SveSize::S, e), 0, "tail element {e}");
    }

    // .D form: only element 2 active.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(9, SveSize::D, e, 100 + u64::from(e));
    }
    s.set_pr(3, 1 << 16);
    step_word(&mut s, &mut m, 0x05E1_8D25).unwrap();
    assert_eq!(s.z_lane(5, SveSize::D, 0), 102);
    for e in 1..lanes(SveSize::D) {
        assert_eq!(s.z_lane(5, SveSize::D, e), 0, "doubleword tail {e}");
    }
}
/// Encode one predicate-logical word: Pg in bits 13:10, Pn in 8:5, Pm in 19:16, Pd in 3:0.
fn plogic_word(op: rox_a64::SvePredLogicOp, pd: u32, pg: u32, pn: u32, pm: u32) -> u32 {
    use rox_a64::SvePredLogicOp;
    let mut word = 0x2500_4000 | (pm << 16) | (pg << 10) | (pn << 5) | pd;
    match op {
        SvePredLogicOp::And => {}
        SvePredLogicOp::Orr => word |= 0x0080_0000,
        SvePredLogicOp::Eor => word |= 0x0000_0200,
        SvePredLogicOp::Bic => word |= 0x0000_0010,
        SvePredLogicOp::Orn => word |= 0x0080_0010,
        SvePredLogicOp::Nor => word |= 0x0080_0200,
        SvePredLogicOp::Nand => word |= 0x0080_0210,
    }
    word
}

#[test]
fn sve_predicate_logical_and_sel() {
    use rox_a64::SvePredLogicOp;
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(1, 0xFFFF_FFFF);
    s.set_pr(2, 0x0000_0F0F);
    s.set_pr(3, 0x0000_00FF);
    for (op, want) in [
        (SvePredLogicOp::And, 0x0000_000Fu32),
        (SvePredLogicOp::Orr, 0x0000_0FFF),
        (SvePredLogicOp::Eor, 0x0000_0FF0),
        (SvePredLogicOp::Bic, 0x0000_0F00),
        (SvePredLogicOp::Orn, 0xFFFF_FF0F),
    ] {
        step_word(&mut s, &mut m, plogic_word(op, 5, 1, 2, 3)).unwrap();
        assert_eq!(s.pr(5), want, "{op:?}");
    }
    // SEL: active bits take Pn, inactive bits Pm.
    step_word(&mut s, &mut m, 0x2503_4655).unwrap();
    assert_eq!(s.pr(5), 0x0000_0F0F, "sel all-active");
    // A partial governing predicate zeroes the inactive destination bits.
    s.set_pr(1, 0x0000_00FF);
    step_word(&mut s, &mut m, plogic_word(SvePredLogicOp::And, 5, 1, 2, 3)).unwrap();
    assert_eq!(s.pr(5), 0x0000_000F, "and with a partial Pg");
    assert_eq!(s.pr(5) & !0x0000_00FF, 0, "inactive bits are zeroed");
    // NOT (EOR with Pm == Pg) and MOV (AND/ORR with Pn == Pm) execute as their aliases.
    s.set_pr(1, 0xFFFF_FFFF);
    s.set_pr(3, 0xFFFF_FFFF);
    s.set_pr(9, 0x0000_0F0F);
    step_word(&mut s, &mut m, 0x2503_4F25).unwrap();
    assert_eq!(s.pr(5), !0x0000_0F0F, "not p5.b, p3/z, p9.b");
    s.set_pr(9, 0x0000_1234);
    step_word(&mut s, &mut m, 0x2509_4D25).unwrap();
    assert_eq!(s.pr(5), 0x0000_1234, "mov p5.b, p3/z, p9.b");
    s.set_pr(9, 0x0000_4321);
    step_word(&mut s, &mut m, 0x2589_6525).unwrap();
    assert_eq!(s.pr(5), 0x0000_4321, "mov p5.b, p9.b");
}

#[test]
fn sve_cntp_and_incp() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(1, 0xFFFF_FFFF);
    s.set_pr(2, 0x0000_00FF);
    // CNTP at every element size: eight .B elements, four .H/.S/.D elements.
    for (size, want) in [
        (SveSize::B, 8u64),
        (SveSize::H, 4),
        (SveSize::S, 2),
        (SveSize::D, 1),
    ] {
        let word = 0x2520_8000 | (size.log2_bytes() << 22) | (1 << 10) | (2 << 5) | 4;
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(s.xr(4), want, "cntp {size:?}");
    }
    // The governing predicate restricts the count.
    s.set_pr(3, 0x0000_000F);
    let word = 0x2520_8000 | (3 << 10) | (2 << 5) | 4;
    step_word(&mut s, &mut m, word).unwrap();
    assert_eq!(s.xr(4), 4, "cntp with a partial Pg");

    // INCP adds the number of true predicate elements at the stated size.
    s.set_pr(9, 0x0101_0101);
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        s.set_xr(7, 100);
        let word = 0x252C_8800 | (size.log2_bytes() << 22) | (9 << 5) | 7;
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(s.xr(7), 104, "incp {size:?}");
    }
    // The increment wraps at 64 bits.
    s.set_pr(9, 0x0000_0001);
    s.set_xr(7, u64::MAX);
    let word = 0x252C_8800 | (9 << 5) | 7;
    step_word(&mut s, &mut m, word).unwrap();
    assert_eq!(s.xr(7), 0);
}

#[test]
fn sve_pfirst_and_pnext() {
    let mut s = new_state();
    let mut m = mem();
    // PFIRST keeps the old destination bits and sets the first element Pg activates.
    s.set_pr(5, 0x8000_0001);
    s.set_pr(7, 0x0000_000C);
    step_word(&mut s, &mut m, 0x2558_C0E5).unwrap();
    assert_eq!(s.pr(5), 0x8000_0005, "pfirst p5.b, p7, p5.b");
    let f = s.nzcv();
    assert!(f.n(), "N is the result bit at the first active element");
    assert!(!f.z());
    assert!(f.c(), "the last active element is clear");

    // PFIRST with an empty Pg leaves the destination alone and sets Z.
    s.set_pr(7, 0);
    s.set_pr(5, 0x1234);
    step_word(&mut s, &mut m, 0x2558_C0E5).unwrap();
    assert_eq!(s.pr(5), 0x1234);
    assert!(s.nzcv().z(), "no active element sets Z");

    // PNEXT walks the set bits of Pv one element at a time.
    s.set_pr(9, 0);
    s.set_pr(3, 0x0000_000C);
    step_word(&mut s, &mut m, 0x2519_C469).unwrap();
    assert_eq!(s.pr(9), 0x0000_0004, "first pnext");
    assert!(s.nzcv().n());
    step_word(&mut s, &mut m, 0x2519_C469).unwrap();
    assert_eq!(s.pr(9), 0x0000_0008, "second pnext");
    // N and C describe the first and last *active* element, so the second step clears
    // both while Z stays clear because the result is not empty.
    assert!(!s.nzcv().n());
    assert!(!s.nzcv().z());
    assert!(!s.nzcv().c());
    step_word(&mut s, &mut m, 0x2519_C469).unwrap();
    assert_eq!(s.pr(9), 0, "exhausted");
    assert!(s.nzcv().z());
    assert!(s.nzcv().c());

    // The .H form uses eight-element 128-bit segments and element-sized bits.
    s.set_pr(9, 0);
    s.set_pr(3, (1 << 16) | (1 << 24));
    step_word(&mut s, &mut m, 0x2559_C469).unwrap();
    assert_eq!(s.pr(9), 1 << 16, "pnext .h first");
    step_word(&mut s, &mut m, 0x2559_C469).unwrap();
    assert_eq!(s.pr(9), 1 << 24, "pnext .h second");
}

#[test]
fn sve_brka_and_brkb() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pr(1, 0x0000_00F0);
    s.set_pr(2, 0x0000_0024);
    // BRKA /Z: the breaking element itself is set.
    step_word(&mut s, &mut m, 0x2510_4440).unwrap();
    assert_eq!(s.pr(0), 0x0000_0030, "brka p0.b, p1/z, p2.b");
    // BRKB /Z: the breaking element is not set.
    step_word(&mut s, &mut m, 0x2590_4440).unwrap();
    assert_eq!(s.pr(0), 0x0000_0010, "brkb p0.b, p1/z, p2.b");
    // The merging forms pass the inactive destination bits through.
    s.set_pr(3, 0x0000_000F);
    step_word(&mut s, &mut m, 0x2510_4453).unwrap();
    assert_eq!(s.pr(3), 0x0000_003F, "brka p3.b, p1/m, p2.b");
    s.set_pr(3, 0x0000_000F);
    step_word(&mut s, &mut m, 0x2590_4453).unwrap();
    assert_eq!(s.pr(3), 0x0000_001F, "brkb p3.b, p1/m, p2.b");
    // No true element in Pg: every active bit stays true.
    s.set_pr(2, 0);
    step_word(&mut s, &mut m, 0x2510_4440).unwrap();
    assert_eq!(s.pr(0), 0x0000_00F0, "brka with an empty Pn");
}

#[test]
fn sve_brkpa_brkpb_brkn_brkns() {
    let mut s = new_state();
    let mut m = mem();
    // Pg all true over the 32 byte lanes at VL 256; Pn has only the last active bit set,
    // which is the architectural LastActive gate; Pm breaks at elements 2 and 5.
    s.set_pr(1, 0xffff_ffff);
    s.set_pr(2, 1 << 31);
    s.set_pr(3, 0x24);
    step_word(&mut s, &mut m, 0x2503_C440).unwrap(); // brkpa p0.b, p1/z, p2.b, p3.b
    assert_eq!(
        s.pr(0),
        0x0000_0007,
        "brkpa includes the first true element"
    );
    s.set_pr(0, 0);
    step_word(&mut s, &mut m, 0x2503_C450).unwrap(); // brkpb p0.b, p1/z, p2.b, p3.b
    assert_eq!(
        s.pr(0),
        0x0000_0003,
        "brkpb excludes the first true element"
    );
    // The last-active gate makes both forms all-false.
    s.set_pr(2, 0);
    s.set_pr(0, 0xabcd);
    step_word(&mut s, &mut m, 0x2503_C440).unwrap();
    assert_eq!(s.pr(0), 0);
    s.set_pr(0, 0xabcd);
    step_word(&mut s, &mut m, 0x2503_C450).unwrap();
    assert_eq!(s.pr(0), 0);
    // BRKN leaves Pdm unchanged when the last active Pn bit is true and clears it otherwise.
    s.set_pr(2, 1 << 31);
    s.set_pr(0, 0xabcd);
    step_word(&mut s, &mut m, 0x2518_4440).unwrap(); // brkn p0.b, p1/z, p2.b, p0.b
    assert_eq!(s.pr(0), 0xabcd);
    s.set_pr(2, 0);
    step_word(&mut s, &mut m, 0x2518_4440).unwrap();
    assert_eq!(s.pr(0), 0);
    // BRKNS also sets NZCV through PredTest over the whole predicate: N is the first result
    // bit, Z is no result bit, C is !last.
    s.set_pr(2, 1 << 31);
    s.set_pr(0, 0xabcd);
    step_word(&mut s, &mut m, 0x2558_4440).unwrap(); // brkns p0.b, p1/z, p2.b, p0.b
    assert_eq!(s.pr(0), 0xabcd);
    assert!(s.nzcv().n());
    assert!(!s.nzcv().z());
    assert!(s.nzcv().c());
    assert!(!s.nzcv().v());
    s.set_pr(2, 0);
    s.set_pr(0, 0xabcd);
    step_word(&mut s, &mut m, 0x2558_4440).unwrap();
    assert_eq!(s.pr(0), 0);
    assert!(!s.nzcv().n());
    assert!(s.nzcv().z());
    assert!(s.nzcv().c());
}

#[test]
fn sve_integer_and_fp_reductions() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // Signed and unsigned sums of the byte elements 1..=16.
    for e in 0..16 {
        s.set_z_lane(2, SveSize::B, e, u64::from(e + 1));
    }
    step_word(&mut s, &mut m, 0x0400_2040).unwrap(); // saddv d0, p0, z2.b
    assert_eq!(s.vr(0), 136);
    set_h(&mut s, 2, &(1..=16).collect::<Vec<u16>>());
    step_word(&mut s, &mut m, 0x0441_2040).unwrap(); // uaddv d0, p0, z2.h
    assert_eq!(s.vr(0), 136);
    // A signed sum that wraps into the low 64 bits.
    for e in 0..32 {
        s.set_z_lane(2, SveSize::B, e, 0xff);
    }
    step_word(&mut s, &mut m, 0x0400_2040).unwrap();
    assert_eq!(s.vr(0), u128::from((-32i64) as u64));
    // Bitwise reductions over the doubleword lanes.
    for e in 0..4 {
        s.set_z_lane(2, SveSize::D, e, [0xf0, 0xcc, 0xaa, 0x00][e as usize]);
    }
    step_word(&mut s, &mut m, 0x04DA_2040).unwrap(); // andv d0, p0, z2.d
    assert_eq!(s.vr(0), 0);
    step_word(&mut s, &mut m, 0x0418_2040).unwrap(); // orv b0, p0, z2.b
    assert_eq!(s.vr(0), 0xfe);
    step_word(&mut s, &mut m, 0x0419_2040).unwrap(); // eorv b0, p0, z2.b
    assert_eq!(s.vr(0), 0xf0 ^ 0xcc ^ 0xaa);
    // Signed maximum of bytes with one inactive lane: inactive lanes are the identity.
    for e in 0..16 {
        s.set_z_lane(2, SveSize::B, e, u64::from(e));
    }
    s.set_z_lane(2, SveSize::B, 5, 0x80);
    let mut sparse = PReg::ZERO;
    for e in 0..16 {
        if e != 5 {
            sparse.set_bit(e, true);
        }
    }
    s.set_pred(0, sparse);
    step_word(&mut s, &mut m, 0x0408_2040).unwrap(); // smaxv b0, p0, z2.b
    assert_eq!(s.vr(0), 15);
    // Floating-point maxima and minima, including the signed-zero order and NaN handling.
    s.set_pred(0, PReg::ALL);
    set_s(
        &mut s,
        2,
        &[
            1.0f32.to_bits(),
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            2.5f32.to_bits(),
            0x7fc0_0001,
            (-3.0f32).to_bits(),
            4.0f32.to_bits(),
            0.5f32.to_bits(),
        ],
    );
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6586_2040).unwrap(); // fmaxv s0, p0, z2.s
    assert_eq!(s.vr(0), 0x7fc0_0001, "a quiet NaN propagates");
    set_s(
        &mut s,
        2,
        &[
            1.0f32.to_bits(),
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            (-2.5f32).to_bits(),
            (-3.0f32).to_bits(),
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            2.0f32.to_bits(),
        ],
    );
    step_word(&mut s, &mut m, 0x6586_2040).unwrap(); // fmaxv s0, p0, z2.s
    assert_eq!(s.vr(0), u128::from(2.0f32.to_bits()));
    step_word(&mut s, &mut m, 0x6587_2040).unwrap(); // fminv s0, p0, z2.s
    assert_eq!(s.vr(0), u128::from((-3.0f32).to_bits()));
    set_s(
        &mut s,
        2,
        &[
            1.0f32.to_bits(),
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            0u32,
            0u32,
            0u32,
            0u32,
            0u32,
        ],
    );
    step_word(&mut s, &mut m, 0x6587_2040).unwrap(); // fminv s0, p0, z2.s
    assert_eq!(
        s.vr(0),
        u128::from((-0.0f32).to_bits()),
        "-0 orders below +0"
    );
    // FMAXNMV ignores a quiet NaN.
    set_s(
        &mut s,
        2,
        &[
            0x7fc0_0001,
            1.0f32.to_bits(),
            3.0f32.to_bits(),
            2.0f32.to_bits(),
        ],
    );
    step_word(&mut s, &mut m, 0x6584_2040).unwrap(); // fmaxnmv s0, p0, z2.s
    assert_eq!(s.vr(0), u128::from(3.0f32.to_bits()));
    // SADALP/UADALP: pairwise sums accumulate into the wide elements and wrap modulo the
    // destination element size. The encoded Pg is P1.
    s.set_pred(1, PReg::ALL);
    set_s(&mut s, 0, &[100, 100, 100, 100]);
    set_h(
        &mut s,
        2,
        &[0x0001, 0x0002, 0xffff, 0xfffe, 0xffff, 0xffff, 0, 0],
    );
    step_word(&mut s, &mut m, 0x4484_A040).unwrap(); // sadalp z0.s, p1/m, z2.h
    assert_eq!(get_s(&s, 0, 0), 103);
    assert_eq!(get_s(&s, 0, 1), 97);
    assert_eq!(get_s(&s, 0, 2), 98, "two signed -1 halves subtract 2");
    assert_eq!(get_s(&s, 0, 3), 100, "zero pairs leave the lane");
    set_s(&mut s, 0, &[100, 100, 100, 100]);
    step_word(&mut s, &mut m, 0x4485_A040).unwrap(); // uadalp z0.s, p1/m, z2.h
    assert_eq!(get_s(&s, 0, 0), 103);
    assert_eq!(
        get_s(&s, 0, 2),
        100 + 131_070,
        "unsigned pairs do not wrap here"
    );
    // The same signed sum at VL 128 with the qemu differential data pattern.
    s.set_vl_bits(128).unwrap();
    s.set_pred(0, PReg::ALL);
    for e in 0..16u32 {
        let value = if e % 7 == 0 { 0x80 | e } else { e };
        s.set_z_lane(2, SveSize::B, e, u64::from(value));
    }
    step_word(&mut s, &mut m, 0x0400_2040).unwrap();
    assert_eq!(s.vr(0) as u8, 0xf8, "signed byte sum at VL 128");
}

#[test]
fn sve_nontemporal_load_store_and_prefetch() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    let data: Vec<u8> = (0..32).map(|i| i as u8).collect();
    m.write(DATA, &data).unwrap();
    s.x[1] = DATA;
    // LDNT1B {z0.b}, p0/z, [x1]
    step_word(&mut s, &mut m, 0xA400_E020).unwrap();
    for e in 0..32 {
        assert_eq!(s.z_lane(0, SveSize::B, e), u64::from(data[e as usize]));
    }
    // Register form: x2 is the byte offset added to the base.
    s.x[2] = 5;
    step_word(&mut s, &mut m, 0xA402_C021).unwrap(); // ldnt1b {z1.b}, p0/z, [x1, x2]
    assert_eq!(s.z_lane(1, SveSize::B, 0), 5);
    // STNT1B {z0.b}, p0, [x3, x4]: write bytes 1.. from DST + 1.
    let dst = DATA + 0x100;
    s.x[3] = dst;
    s.x[4] = 1;
    step_word(&mut s, &mut m, 0xE404_6060).unwrap();
    let mut stored = [0u8; 8];
    m.read(dst + 1, &mut stored).unwrap();
    assert_eq!(stored[..4], data[..4]);
    // The immediate store form carries the fixed bit 20 above the signed imm4.
    step_word(&mut s, &mut m, 0xE412_E060).unwrap(); // stnt1b {z0.b}, p0, [x3, #2, mul vl]
    let mut immediate = [0u8; 4];
    m.read(dst + 64, &mut immediate).unwrap();
    assert_eq!(immediate, [0, 1, 2, 3]);
    // A prefetch to an unmapped address is a hint, not a fault, and writes no state.
    s.x[5] = 0xffff_ffff_ffff_0000;
    let before = s.vr(0);
    step_word(&mut s, &mut m, 0x85C0_00A0).unwrap(); // prfb pldl1keep, p0, [x5, #-?]
    assert_eq!(s.vr(0), before);
    // PRF with no active predicate is likewise a no-op.
    s.set_pred(0, PReg::ZERO);
    step_word(&mut s, &mut m, 0x85C0_00A0).unwrap();
}

#[test]
fn sve_dot_indexed_doubleword_tracks_every_vector_length() {
    for vl in ALL_VLS {
        let mut s = new_state();
        s.set_vl_bits(vl).unwrap();
        let mut m = mem();
        let hlanes = s.sve_elements(SveSize::H);
        let a: Vec<u64> = (0..hlanes)
            .map(|e| (e.wrapping_mul(37).wrapping_add(200) & 0xffff) as u64)
            .collect();
        let b: Vec<u64> = (0..hlanes)
            .map(|e| (e.wrapping_mul(11).wrapping_add(90) & 0xffff) as u64)
            .collect();
        for (e, &v) in a.iter().enumerate() {
            s.set_z_lane(1, SveSize::H, e as u32, v);
        }
        for (e, &v) in b.iter().enumerate() {
            s.set_z_lane(2, SveSize::H, e as u32, v);
        }
        let dlanes = s.sve_elements(SveSize::D);
        for e in 0..dlanes {
            s.set_z_lane(5, SveSize::D, e, 0x5678);
        }
        // sdot z5.d, z1.h, z2.h[1]
        step_word(&mut s, &mut m, 0x44F2_0025).unwrap();
        for e in 0..dlanes {
            let group = (e - e % 2) + 1;
            let want = dot_expect(0x5678, &a, e, &b, group, 1, true, true);
            assert_eq!(s.z_lane(5, SveSize::D, e), want, "vl {vl} lane {e}");
        }
        if vl < 2048 {
            assert_eq!(
                s.z_lane(5, SveSize::D, dlanes),
                0,
                "vl {vl} must not touch the lane past the VL"
            );
        }
    }
}
// ---------------------------------------------------------------- floating point

/// Opcode bases (size bits and register/predicate fields cleared) for the floating-point
/// forms, so the tests below can spell a word with the same field arithmetic the decoder uses.
const FP_ADD: u32 = 0x6580_8000;
const FP_MUL: u32 = 0x6582_8000;
const FP_MAX: u32 = 0x6586_8000;
const FP_MIN: u32 = 0x6587_8000;
const FP_MAXNM: u32 = 0x6584_8000;
const FP_ABD: u32 = 0x6588_8000;
const FP_MULX: u32 = 0x658A_8000;
const FP_DIV: u32 = 0x658D_8000;
const FP_ABS: u32 = 0x041C_A000;
const FP_NEG: u32 = 0x041D_A000;
const FP_SQRT: u32 = 0x650D_A000;
const FP_RINTN: u32 = 0x6500_A000;
const FP_RINTP: u32 = 0x6501_A000;
const FP_RINTM: u32 = 0x6502_A000;
const FP_RINTZ: u32 = 0x6503_A000;
const FP_RINTA: u32 = 0x6504_A000;
const FP_RINTX: u32 = 0x6506_A000;
const FP_RINTI: u32 = 0x6507_A000;
const FP_FMLA: u32 = 0x6520_0000;
const FP_FMLS: u32 = 0x6520_2000;
const FP_FNMLA: u32 = 0x6520_4000;
const FP_FNMLS: u32 = 0x6520_6000;
const FP_FMAD: u32 = 0x6520_8000;
const FP_FMSB: u32 = 0x6520_A000;
const FP_FNMAD: u32 = 0x6520_C000;
const FP_FNMSB: u32 = 0x6520_E000;

/// Predicated binary floating-point word.
fn fp2(base: u32, size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    base | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

/// Predicated unary floating-point word.
fn fp1(base: u32, size: SveSize, zdn: u32, pg: u32, zn: u32) -> u32 {
    base | (size.log2_bytes() << 22) | (pg << 10) | (zn << 5) | zdn
}

/// Predicated integer-conversion word: the element size is repeated in bits 18:17.
fn fpc(base: u32, size: SveSize, zdn: u32, pg: u32, zn: u32) -> u32 {
    base | (size.log2_bytes() << 22) | ((size.log2_bytes()) << 17) | (pg << 10) | (zn << 5) | zdn
}

fn f32b(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn f32v(bits: u64) -> f32 {
    f32::from_bits(bits as u32)
}

fn f64b(value: f64) -> u64 {
    value.to_bits()
}

fn f64v(bits: u64) -> f64 {
    f64::from_bits(bits)
}

/// Predicate covering the first `count` elements of `size`.
fn fp_pred(s: &mut CpuState, p: Reg, size: SveSize, count: u32) {
    let mut mask = PReg::ZERO;
    for e in 0..count {
        mask.set_bit(e * size.bytes(), true);
    }
    s.set_pred(p, mask);
}

#[test]
fn sve_fp_binary_arithmetic_merges() {
    let mut s = new_state();
    let mut m = mem();
    // Four active lanes, four merges.
    fp_pred(&mut s, 0, SveSize::S, 4);
    for (e, value) in [1.0f32, -2.5, 0.0, f32::INFINITY, 7.0, 8.0, 9.0, 10.0]
        .iter()
        .enumerate()
    {
        s.set_z_lane(2, SveSize::S, e as u32, f32b(*value));
        s.set_z_lane(3, SveSize::S, e as u32, 0);
    }
    for (e, value) in [3.0f32, 2.0, -0.0, 1.0].iter().enumerate() {
        s.set_z_lane(1, SveSize::S, e as u32, f32b(*value));
    }
    step_word(&mut s, &mut m, fp2(FP_ADD, SveSize::S, 2, 0, 1)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 4.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), -0.5);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 2)), 0.0);
    assert!(f32v(s.z_lane(2, SveSize::S, 3)).is_infinite());
    // Inactive lanes keep the old destination.
    for e in 4..8 {
        assert_eq!(s.z_lane(2, SveSize::S, e), f32b(7.0 + (e as f32 - 4.0)));
    }

    // FMAXNM picks the numeric operand for a quiet NaN; FMIN keeps the negative zero.
    s.set_z_lane(2, SveSize::S, 0, f32b(f32::NAN));
    s.set_z_lane(3, SveSize::S, 0, f32b(1.5));
    s.set_z_lane(2, SveSize::S, 1, f32b(0.0));
    s.set_z_lane(3, SveSize::S, 1, f32b(-0.0));
    let flags_before = s.fpsr;
    step_word(&mut s, &mut m, fp2(FP_MAXNM, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 1.5);
    step_word(&mut s, &mut m, fp2(FP_MIN, SveSize::S, 2, 0, 3)).unwrap();
    assert!(f32v(s.z_lane(2, SveSize::S, 1)).is_sign_negative());
    // A quiet NaN in FMAX propagates without raising Invalid Operation.
    s.set_z_lane(2, SveSize::S, 0, f32b(f32::NAN));
    s.set_z_lane(3, SveSize::S, 0, f32b(1.5));
    step_word(&mut s, &mut m, fp2(FP_MAX, SveSize::S, 2, 0, 3)).unwrap();
    assert!(f32v(s.z_lane(2, SveSize::S, 0)).is_nan());
    assert_eq!(s.fpsr, flags_before, "quiet NaN must not raise");

    // FABD keeps the payload of a signalling operand and quiets it.
    s.set_z_lane(2, SveSize::S, 0, 0x7f80_0002);
    s.set_z_lane(3, SveSize::S, 0, f32b(1.0));
    step_word(&mut s, &mut m, fp2(FP_ABD, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 0), 0x7fc0_0002);
    assert_eq!(s.fpsr & 1, 1, "IOC");

    // FMULX: infinity times zero is +/-2.0, with the sign taken from the operand XOR,
    // and raises nothing.
    for (a, b, want) in [
        (f32::INFINITY, 0.0f32, 2.0f32),
        (f32::INFINITY, -0.0, -2.0),
        (f32::NEG_INFINITY, 0.0, -2.0),
        (f32::NEG_INFINITY, -0.0, 2.0),
    ] {
        s.fpsr = 0;
        s.set_z_lane(2, SveSize::S, 0, f32b(a));
        s.set_z_lane(3, SveSize::S, 0, f32b(b));
        step_word(&mut s, &mut m, fp2(FP_MULX, SveSize::S, 2, 0, 3)).unwrap();
        assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), want, "{a} * {b}");
        assert_eq!(s.fpsr, 0);
    }
    // The FP16 lane path has its own special case; it follows the same sign rule.
    for (a, b, want) in [
        (0x7c00u64, 0x0000, 0x4000u16),
        (0x7c00, 0x8000, 0xc000),
        (0xfc00, 0x0000, 0xc000),
        (0xfc00, 0x8000, 0x4000),
    ] {
        s.fpsr = 0;
        s.set_z_lane(2, SveSize::H, 0, a);
        s.set_z_lane(3, SveSize::H, 0, b);
        step_word(&mut s, &mut m, 0x654A_8062).unwrap(); // fmulx z2.h, p0/m, z2.h, z3.h
        assert_eq!(s.z_lane(2, SveSize::H, 0) as u16, want);
        assert_eq!(s.fpsr, 0);
    }

    // Double precision goes through the same path.
    fp_pred(&mut s, 0, SveSize::D, 2);
    for (e, value) in [1.5f64, -4.0, 100.0, 200.0].iter().enumerate() {
        s.set_z_lane(4, SveSize::D, e as u32, f64b(*value));
        s.set_z_lane(5, SveSize::D, e as u32, f64b(0.5));
    }
    step_word(&mut s, &mut m, fp2(FP_MUL, SveSize::D, 4, 0, 5)).unwrap();
    assert_eq!(f64v(s.z_lane(4, SveSize::D, 0)), 0.75);
    assert_eq!(f64v(s.z_lane(4, SveSize::D, 1)), -2.0);
    assert_eq!(f64v(s.z_lane(4, SveSize::D, 2)), 100.0);
    step_word(&mut s, &mut m, fp2(FP_DIV, SveSize::D, 4, 0, 5)).unwrap();
    assert_eq!(f64v(s.z_lane(4, SveSize::D, 0)), 1.5);
}

#[test]
fn sve_fp_unary_rounding_and_merging() {
    let mut s = new_state();
    let mut m = mem();
    fp_pred(&mut s, 0, SveSize::S, 4);
    for e in 0..8 {
        s.set_z_lane(2, SveSize::S, e, f32b(11.0 + e as f32));
    }
    for (base, expected) in [
        (FP_RINTN, [2.0f32, -2.0, 3.0, -3.0]),
        (FP_RINTP, [3.0, -2.0, 3.0, -2.0]),
        (FP_RINTM, [2.0, -3.0, 2.0, -3.0]),
        (FP_RINTZ, [2.0, -2.0, 2.0, -2.0]),
        (FP_RINTA, [3.0, -3.0, 3.0, -3.0]),
    ] {
        s.fpsr = 0;
        for (e, value) in [2.5f32, -2.5, 2.7, -2.7].iter().enumerate() {
            s.set_z_lane(2, SveSize::S, e as u32, f32b(*value));
        }
        step_word(&mut s, &mut m, fp1(base, SveSize::S, 2, 0, 2)).unwrap();
        for (e, want) in expected.iter().enumerate() {
            assert_eq!(
                f32v(s.z_lane(2, SveSize::S, e as u32)),
                *want,
                "{base:08x} lane {e}"
            );
        }
        assert_eq!(s.fpsr, 0, "FRINTN/P/M/Z/A must not raise Inexact");
        assert_eq!(f32v(s.z_lane(2, SveSize::S, 4)), 15.0, "merge");
    }

    // FRINTX/FRINTI follow FPCR.RMode and raise Inexact for non-integral inputs.
    s.fpcr = 0;
    s.fpsr = 0;
    s.set_z_lane(2, SveSize::S, 0, f32b(2.5));
    step_word(&mut s, &mut m, fp1(FP_RINTX, SveSize::S, 2, 0, 2)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 2.0);
    assert_eq!(s.fpsr & (1 << 4), 1 << 4, "IXC");
    s.fpcr = 0x0040_0000;
    s.fpsr = 0;
    s.set_z_lane(2, SveSize::S, 0, f32b(2.5));
    step_word(&mut s, &mut m, fp1(FP_RINTI, SveSize::S, 2, 0, 2)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 3.0);
    s.fpcr = 0;

    // FSQRT and the pure bit operations.
    s.fpsr = 0;
    s.set_z_lane(2, SveSize::S, 0, f32b(4.0));
    s.set_z_lane(2, SveSize::S, 1, f32b(-1.0));
    s.set_z_lane(2, SveSize::S, 2, 0xffc0_1234);
    step_word(&mut s, &mut m, fp1(FP_SQRT, SveSize::S, 2, 0, 2)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 2.0);
    assert!(f32v(s.z_lane(2, SveSize::S, 1)).is_nan());
    assert_eq!(s.fpsr & 1, 1, "sqrt(-1) raises IOC");
    step_word(&mut s, &mut m, fp1(FP_ABS, SveSize::S, 2, 0, 2)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 1), 0x7fc0_0000);
    assert_eq!(s.z_lane(2, SveSize::S, 2), 0x7fc0_1234);
    step_word(&mut s, &mut m, fp1(FP_NEG, SveSize::S, 2, 0, 2)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 2), 0xffc0_1234);
}

#[test]
fn sve_fp_convert_layout_and_saturation() {
    let mut s = new_state();
    let mut m = mem();
    // Narrowing FCVT: the encoded size is the wide format, one slot per wide element, and the
    // result lands in the low half of each slot with the high half cleared.
    fp_pred(&mut s, 0, SveSize::D, 2);
    for (e, value) in [1.0f64, -2.5, 0.0, f64::INFINITY].iter().enumerate() {
        s.set_z_lane(3, SveSize::D, e as u32, f64b(*value));
    }
    for e in 0..8 {
        s.set_z_lane(2, SveSize::S, e, 0xdead_beef);
    }
    step_word(&mut s, &mut m, fp1(0x650A_A000, SveSize::D, 2, 0, 3)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 1.0);
    assert_eq!(s.z_lane(2, SveSize::S, 1), 0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 2)), -2.5);
    assert_eq!(s.z_lane(2, SveSize::S, 3), 0);
    for e in 4..8 {
        assert_eq!(
            s.z_lane(2, SveSize::S, e),
            0xdead_beef,
            "inactive slot merges"
        );
    }

    // Widening FCVT reads the low half of each wide slot.
    fp_pred(&mut s, 0, SveSize::D, 2);
    for (e, value) in [1.5f32, 99.0, -0.25, 99.0].iter().enumerate() {
        s.set_z_lane(4, SveSize::S, e as u32, f32b(*value));
    }
    for e in 0..4 {
        s.set_z_lane(5, SveSize::D, e, 0);
    }
    step_word(&mut s, &mut m, fp1(0x650B_A000, SveSize::D, 5, 0, 4)).unwrap();
    assert_eq!(f64v(s.z_lane(5, SveSize::D, 0)), 1.5);
    assert_eq!(f64v(s.z_lane(5, SveSize::D, 1)), -0.25);
    assert_eq!(
        f64v(s.z_lane(5, SveSize::D, 2)),
        0.0,
        "inactive slot merges"
    );

    // FCVTZS/FCVTZU saturate and report Invalid Operation.
    fp_pred(&mut s, 0, SveSize::S, 4);
    for (e, value) in [2.9f32, -2.9, 3.0e9, -1.0].iter().enumerate() {
        s.set_z_lane(6, SveSize::S, e as u32, f32b(*value));
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, fpc(0x6518_A000, SveSize::S, 7, 0, 6)).unwrap();
    assert_eq!(s.z_lane(7, SveSize::S, 0), 2);
    assert_eq!(s.z_lane(7, SveSize::S, 1), 0xffff_fffe);
    assert_eq!(s.z_lane(7, SveSize::S, 2), i32::MAX as u64);
    assert_eq!(s.fpsr & 1, 1, "out-of-range conversion raises IOC");
    s.fpsr = 0;
    step_word(&mut s, &mut m, fpc(0x6519_A000, SveSize::S, 7, 0, 6)).unwrap();
    assert_eq!(s.z_lane(7, SveSize::S, 0), 2);
    assert_eq!(
        s.z_lane(7, SveSize::S, 1),
        0,
        "a negative value saturates to zero"
    );
    assert_eq!(s.z_lane(7, SveSize::S, 3), 0);
    assert_ne!(s.fpsr & 1, 0, "IOC");

    // SCVTF of INT_MIN and UCVTF of UINT_MAX.
    fp_pred(&mut s, 0, SveSize::S, 2);
    s.set_z_lane(8, SveSize::S, 0, 0x8000_0000);
    s.set_z_lane(8, SveSize::S, 1, 0xffff_ffff);
    step_word(&mut s, &mut m, fpc(0x6510_A000, SveSize::S, 9, 0, 8)).unwrap();
    assert_eq!(f32v(s.z_lane(9, SveSize::S, 0)), -2147483648.0);
    step_word(&mut s, &mut m, fpc(0x6511_A000, SveSize::S, 9, 0, 8)).unwrap();
    assert_eq!(f32v(s.z_lane(9, SveSize::S, 1)), 4294967296.0);
}

#[test]
fn sve_fp_fma_family_forms() {
    let mut s = new_state();
    let mut m = mem();
    fp_pred(&mut s, 0, SveSize::S, 2);
    let setup = |s: &mut CpuState| {
        s.set_z_lane(2, SveSize::S, 0, f32b(1.0));
        s.set_z_lane(2, SveSize::S, 1, f32b(0.0));
        s.set_z_lane(3, SveSize::S, 0, f32b(2.0));
        s.set_z_lane(4, SveSize::S, 0, f32b(3.0));
    };
    for (base, want) in [
        (FP_FMLA, 7.0f32),
        (FP_FMLS, -5.0),
        (FP_FNMLA, -7.0),
        (FP_FNMLS, 5.0),
    ] {
        setup(&mut s);
        let word = base | (SveSize::S.log2_bytes() << 22) | (4 << 16) | (3 << 5) | 2;
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), want, "{base:08x}");
        assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 0.0, "merge");
    }
    for (base, want) in [
        (FP_FMAD, 5.0f32),
        (FP_FMSB, 1.0),
        (FP_FNMAD, -5.0),
        (FP_FNMSB, -1.0),
    ] {
        setup(&mut s);
        let word = base | (SveSize::S.log2_bytes() << 22) | (4 << 16) | (3 << 5) | 2;
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), want, "{base:08x}");
    }
    // FMLA allows a first multiplicand that differs from the destination.
    fp_pred(&mut s, 0, SveSize::S, 1);
    s.set_z_lane(2, SveSize::S, 0, f32b(10.0));
    s.set_z_lane(5, SveSize::S, 0, f32b(4.0));
    s.set_z_lane(6, SveSize::S, 0, f32b(0.25));
    let word = FP_FMLA | (SveSize::S.log2_bytes() << 22) | (6 << 16) | (5 << 5) | 2;
    step_word(&mut s, &mut m, word).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 11.0);
}

#[test]
fn sve_fp_compare_kinds() {
    let mut s = new_state();
    let mut m = mem();
    fp_pred(&mut s, 0, SveSize::S, 8);
    let nan = f32::NAN;
    let values_a = [1.0f32, -1.0, 0.0, -0.0, f32::INFINITY, 2.0, nan, 2.0];
    let values_b = [1.0f32, 1.0, 0.0, 0.0, f32::INFINITY, 3.0, 1.0, nan];
    // Each entry pairs the opcode with the relation it must implement, so the expectation is
    // derived from the same inputs the instruction sees.
    type Relation = fn(f32, f32) -> bool;
    let kinds: [(u32, Relation); 7] = [
        (0x6500_6000, |a, b| a == b),
        (0x6500_6010, |a, b| !(a == b)),
        (0x6500_4010, |a, b| a > b),
        (0x6500_4000, |a, b| a >= b),
        (0x6500_C000, |a, b| a.is_nan() || b.is_nan()),
        (0x6500_C010, |a, b| a.abs() >= b.abs()),
        (0x6500_E010, |a, b| a.abs() > b.abs()),
    ];
    for (base, relation) in kinds {
        for e in 0..8 {
            s.set_z_lane(2, SveSize::S, e, f32b(values_a[e as usize]));
            s.set_z_lane(3, SveSize::S, e, f32b(values_b[e as usize]));
        }
        let word = base | (SveSize::S.log2_bytes() << 22) | (3 << 16) | (2 << 5) | 4;
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..8usize {
            let want = relation(values_a[e], values_b[e]);
            assert_eq!(
                s.pred(4).bit(e as u32 * 4),
                want,
                "{base:08x} lane {e} ({} cmp {})",
                values_a[e],
                values_b[e]
            );
        }
    }

    // Zero comparisons, including the dedicated LT/LE encodings.
    fp_pred(&mut s, 0, SveSize::S, 4);
    for (e, value) in [0.0f32, -0.0, -1.0, 1.0].iter().enumerate() {
        s.set_z_lane(2, SveSize::S, e as u32, f32b(*value));
    }
    type ZeroRelation = fn(f32) -> bool;
    let zero_kinds: [(u32, ZeroRelation); 6] = [
        (0x6512_2000, |a| a == 0.0),
        (0x6513_2000, |a| !(a == 0.0)),
        (0x6510_2010, |a| a > 0.0),
        (0x6510_2000, |a| a >= 0.0),
        (0x6511_2000, |a| a < 0.0),
        (0x6511_2010, |a| a <= 0.0),
    ];
    for (base, relation) in zero_kinds {
        let word = base | (SveSize::S.log2_bytes() << 22) | (2 << 5) | 4;
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..4usize {
            assert_eq!(
                s.pred(4).bit(e as u32 * 4),
                relation([0.0f32, -0.0, -1.0, 1.0][e]),
                "{base:08x} lane {e}"
            );
        }
        for e in 4..8u32 {
            assert!(!s.pred(4).bit(e * 4), "inactive destination bit {e}");
        }
    }
}

#[test]
fn sve_fp_complex_forms() {
    let mut s = new_state();
    let mut m = mem();
    // Pair 0: accumulator (5, 6), Zn = (1, 2), Zm = (3, 4).
    // Pair 1: accumulator (100, 200), Zn = (5, 6), Zm = (7, 8).
    let setup = |s: &mut CpuState| {
        s.set_z_lane(2, SveSize::S, 0, f32b(5.0));
        s.set_z_lane(2, SveSize::S, 1, f32b(6.0));
        s.set_z_lane(2, SveSize::S, 2, f32b(100.0));
        s.set_z_lane(2, SveSize::S, 3, f32b(200.0));
        s.set_z_lane(3, SveSize::S, 0, f32b(1.0));
        s.set_z_lane(3, SveSize::S, 1, f32b(2.0));
        s.set_z_lane(3, SveSize::S, 2, f32b(5.0));
        s.set_z_lane(3, SveSize::S, 3, f32b(6.0));
        s.set_z_lane(4, SveSize::S, 0, f32b(3.0));
        s.set_z_lane(4, SveSize::S, 1, f32b(4.0));
        s.set_z_lane(4, SveSize::S, 2, f32b(7.0));
        s.set_z_lane(4, SveSize::S, 3, f32b(8.0));
    };
    fp_pred(&mut s, 0, SveSize::S, 2);

    // FCADD #90 is (a - d, b + c) and #270 is (a + d, b - c).
    setup(&mut s);
    let cadd90 = 0x6480_8000 | (2 << 22) | (4 << 5) | 2;
    step_word(&mut s, &mut m, cadd90).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 1.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 9.0);
    setup(&mut s);
    let cadd270 = 0x6481_8000 | (2 << 22) | (4 << 5) | 2;
    step_word(&mut s, &mut m, cadd270).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 9.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 3.0);

    // FCMLA (vectors) is one fused multiply-add per element: #0 adds the real part of Zn times
    // Zm and #90 the imaginary part, so the two together form the complex product.
    let cmla = |rot: u32| 0x6400_0000 | (rot << 13) | (2 << 22) | (3 << 5) | (4 << 16) | 2;
    setup(&mut s);
    step_word(&mut s, &mut m, cmla(0)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 8.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 10.0);
    setup(&mut s);
    step_word(&mut s, &mut m, cmla(1)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), -3.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 12.0);
    setup(&mut s);
    step_word(&mut s, &mut m, cmla(2)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 2.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 2.0);
    setup(&mut s);
    step_word(&mut s, &mut m, cmla(3)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 13.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 0.0);

    // The predicate is per element: an odd-only predicate writes only the imaginary lane.
    setup(&mut s);
    let mut mask = PReg::ZERO;
    mask.set_bit(4, true);
    s.set_pred(6, mask);
    let odd_only = 0x6400_2000 | (2 << 22) | (6 << 10) | (3 << 5) | (4 << 16) | 2;
    step_word(&mut s, &mut m, odd_only).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 5.0, "even lane merges");
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 1)), 12.0);
    // An even-only predicate writes only the real lane of the second pair.
    setup(&mut s);
    let mut mask = PReg::ZERO;
    mask.set_bit(8, true);
    s.set_pred(6, mask);
    step_word(&mut s, &mut m, odd_only).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 2)), 52.0);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 3)), 200.0, "odd lane merges");
}

#[test]
fn sve_fp_estimates_steps_and_immediates() {
    let mut s = new_state();
    let mut m = mem();
    fp_pred(&mut s, 0, SveSize::S, 8);
    s.set_z_lane(2, SveSize::S, 0, f32b(2.0));
    step_word(
        &mut s,
        &mut m,
        0x650E_3000 | (SveSize::S.log2_bytes() << 22) | (2 << 5),
    )
    .unwrap();
    assert!(
        (f32v(s.z_lane(0, SveSize::S, 0)) - 0.5).abs() < 1e-3,
        "FRECPE(2.0)"
    );
    s.set_z_lane(2, SveSize::S, 1, f32b(4.0));
    step_word(
        &mut s,
        &mut m,
        0x650F_3000 | (SveSize::S.log2_bytes() << 22) | (2 << 5) | 1,
    )
    .unwrap();
    assert!(
        (f32v(s.z_lane(1, SveSize::S, 1)) - 0.5).abs() < 1e-3,
        "FRSQRTE(4.0)"
    );

    // FRECPS/FRSQRTS treat infinity times zero as a zero product.
    s.set_z_lane(4, SveSize::S, 0, f32b(f32::INFINITY));
    s.set_z_lane(5, SveSize::S, 0, f32b(0.0));
    s.fpsr = 0;
    step_word(
        &mut s,
        &mut m,
        0x6500_1800 | (SveSize::S.log2_bytes() << 22) | (5 << 16) | (4 << 5) | 4,
    )
    .unwrap();
    assert_eq!(f32v(s.z_lane(4, SveSize::S, 0)), 2.0);
    assert_eq!(s.fpsr, 0);
    s.set_z_lane(4, SveSize::S, 0, f32b(f32::INFINITY));
    step_word(
        &mut s,
        &mut m,
        0x6500_1C00 | (SveSize::S.log2_bytes() << 22) | (5 << 16) | (4 << 5) | 4,
    )
    .unwrap();
    assert_eq!(f32v(s.z_lane(4, SveSize::S, 0)), 1.5);
    // A normal step: FRSQRTS(1.0, 0.5) = (3 - 0.5) / 2.
    s.set_z_lane(4, SveSize::S, 1, f32b(1.0));
    s.set_z_lane(5, SveSize::S, 1, f32b(0.5));
    step_word(
        &mut s,
        &mut m,
        0x6500_1C00 | (SveSize::S.log2_bytes() << 22) | (5 << 16) | (4 << 5) | 4,
    )
    .unwrap();
    assert_eq!(f32v(s.z_lane(4, SveSize::S, 1)), 1.25);

    // FDUP/FCPY immediates.
    step_word(
        &mut s,
        &mut m,
        0x2539_C000 | (SveSize::S.log2_bytes() << 22) | (0x70 << 5),
    )
    .unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 1.0);
    }
    step_word(
        &mut s,
        &mut m,
        0x25F9_C000 | (SveSize::D.log2_bytes() << 22) | (0x80 << 5) | 1,
    )
    .unwrap();
    assert_eq!(f64v(s.z_lane(1, SveSize::D, 0)), -2.0);
    // FCPY merges: only the active half is written.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(6, SveSize::S, e, 0x3f80_0000);
    }
    fp_pred(&mut s, 0, SveSize::S, 2);
    step_word(
        &mut s,
        &mut m,
        0x0510_C000 | (SveSize::S.log2_bytes() << 22) | (0xE0 << 5) | 6,
    )
    .unwrap();
    assert_eq!(f32v(s.z_lane(6, SveSize::S, 0)), -0.5);
    assert_eq!(f32v(s.z_lane(6, SveSize::S, 1)), -0.5);
    assert_eq!(f32v(s.z_lane(6, SveSize::S, 2)), 1.0);
}

#[test]
fn sve_fp_flags_accumulate_and_fpcr_modes() {
    let mut s = new_state();
    let mut m = mem();
    fp_pred(&mut s, 0, SveSize::S, 1);
    // Only lane 0 participates, so FPSR holds exactly this case's flags.
    let add = fp2(FP_ADD, SveSize::S, 2, 0, 3);
    let mul = fp2(FP_MUL, SveSize::S, 2, 0, 3);
    let div = fp2(FP_DIV, SveSize::S, 2, 0, 3);
    let case = |s: &mut CpuState, m: &mut FlatMemory, word: u32, a: f32, b: f32| -> u32 {
        s.fpsr = 0;
        s.set_z_lane(2, SveSize::S, 0, f32b(a));
        s.set_z_lane(3, SveSize::S, 0, f32b(b));
        step_word(s, m, word).unwrap();
        s.fpsr & 0xff
    };
    assert_eq!(case(&mut s, &mut m, div, 1.0, 0.0), 1 << 1, "DZC");
    assert_eq!(case(&mut s, &mut m, div, 0.0, 0.0), 1 << 0, "IOC");
    assert_eq!(
        case(&mut s, &mut m, add, f32::INFINITY, -f32::INFINITY),
        1 << 0,
        "IOC"
    );
    assert_eq!(
        case(&mut s, &mut m, mul, f32::MAX, 2.0),
        (1 << 2) | (1 << 4),
        "OFC|IXC"
    );
    assert_eq!(
        case(&mut s, &mut m, mul, f32::from_bits(1), 0.5),
        (1 << 3) | (1 << 4),
        "UFC|IXC"
    );
    assert_eq!(case(&mut s, &mut m, div, 1.0, 3.0), 1 << 4, "IXC only");
    assert_eq!(case(&mut s, &mut m, add, 0.0, f32::NAN), 0, "quiet NaN");
    assert_eq!(
        case(&mut s, &mut m, add, 0.0, f32::from_bits(0x7f80_0001)),
        1 << 0,
        "signalling NaN"
    );
    // QC is never set by a floating-point operation.
    assert_eq!(case(&mut s, &mut m, mul, 3.0, 5.0), 0);

    // FPCR.FZ flushes subnormal inputs (IDC) and subnormal results.
    s.fpcr = 0x0100_0000;
    let flags = case(&mut s, &mut m, mul, f32::from_bits(1), 0.5);
    assert_eq!(s.z_lane(2, SveSize::S, 0), 0, "flush-to-zero result");
    assert_ne!(flags & (1 << 7), 0, "IDC for the flushed input");
    s.fpcr = 0;

    // FPCR.DN replaces the propagated payload with the default NaN.
    s.fpcr = 0x0200_0000;
    case(&mut s, &mut m, add, 0.0, f32::from_bits(0x7fc0_1234));
    assert_eq!(s.z_lane(2, SveSize::S, 0), 0x7fc0_0000);
    s.fpcr = 0;

    // FPCR.RMode drives the rounding of ordinary operations.
    s.fpcr = 0x0040_0000;
    case(&mut s, &mut m, div, 1.0, 3.0);
    let up = f32v(s.z_lane(2, SveSize::S, 0));
    s.fpcr = 0x0080_0000;
    case(&mut s, &mut m, div, 1.0, 3.0);
    let down = f32v(s.z_lane(2, SveSize::S, 0));
    s.fpcr = 0;
    assert!(
        up > down,
        "directed rounding must differ: up {up} down {down}"
    );
}

#[test]
fn sve_fp_tracks_every_vector_length() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        let count = vl / 32;
        for e in 0..count {
            s.set_z_lane(2, SveSize::S, e, f32b(e as f32));
            s.set_z_lane(3, SveSize::S, e, f32b(1.0));
        }
        if vl < 2048 {
            s.set_z_lane(2, SveSize::S, count, f32b(count as f32));
        }
        let mut mask = PReg::ZERO;
        for e in 0..count {
            mask.set_bit(e * 4, true);
        }
        s.set_pred(0, mask);
        step_word(&mut s, &mut m, fp2(FP_ADD, SveSize::S, 2, 0, 3)).unwrap();
        for e in 0..count {
            assert_eq!(
                f32v(s.z_lane(2, SveSize::S, e)),
                e as f32 + 1.0,
                "VL {vl} lane {e}"
            );
        }
        if vl < 2048 {
            assert_eq!(
                f32v(s.z_lane(2, SveSize::S, count)),
                count as f32,
                "lane past the VL at {vl}"
            );
        }

        // FCVT keeps the wide-slot layout at every length.
        let slots = vl / 64;
        let mut mask = PReg::ZERO;
        for e in 0..slots {
            mask.set_bit(e * 8, true);
        }
        s.set_pred(0, mask);
        for e in 0..slots {
            s.set_z_lane(4, SveSize::D, e, f64b(e as f64 + 0.5));
        }
        for e in 0..(slots * 2) {
            s.set_z_lane(5, SveSize::S, e, 0x7fc0_0000);
        }
        if vl < 2048 {
            s.set_z_lane(4, SveSize::D, slots, f64b(slots as f64 + 0.5));
            s.set_z_lane(5, SveSize::S, slots * 2, 0x7fc0_0000);
        }
        step_word(&mut s, &mut m, fp1(0x650A_A000, SveSize::D, 5, 0, 4)).unwrap();
        for e in 0..slots {
            assert_eq!(
                f32v(s.z_lane(5, SveSize::S, 2 * e)),
                e as f32 + 0.5,
                "VL {vl} slot {e}"
            );
            assert_eq!(
                s.z_lane(5, SveSize::S, 2 * e + 1),
                0,
                "VL {vl} slot {e} high half"
            );
        }
        if vl < 2048 {
            assert_eq!(
                s.z_lane(5, SveSize::S, slots * 2),
                0x7fc0_0000,
                "the lane past the last slot stays untouched at {vl}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// FP16 and the remaining FEAT_SVE2 floating-point group
// ---------------------------------------------------------------------------------------------

/// A predicated SVE FP binary word: Zm lives at 9:5 and the destination is the first source.
fn fp_word(base: u32, size: SveSize, zdn: u32, pg: u32, zm: u32) -> u32 {
    base | (size.log2_bytes() << 22) | (pg << 10) | (zm << 5) | zdn
}

/// A predicate-writing compare word with the relation at 15:13 and the "greater" bit at 4.
fn fp_cmp_word(size: SveSize, pd: u32, pg: u32, zn: u32, zm: u32) -> u32 {
    0x6500_4010 | (size.log2_bytes() << 22) | (zm << 16) | (pg << 10) | (zn << 5) | pd
}

fn set_h(s: &mut CpuState, r: Reg, values: &[u16]) {
    for (e, value) in values.iter().enumerate() {
        s.set_z_lane(r, SveSize::H, e as u32, u64::from(*value));
    }
}

fn get_h(s: &CpuState, r: Reg, e: u32) -> u16 {
    s.z_lane(r, SveSize::H, e) as u16
}

fn set_s(s: &mut CpuState, r: Reg, values: &[u32]) {
    for (e, value) in values.iter().enumerate() {
        s.set_z_lane(r, SveSize::S, e as u32, u64::from(*value));
    }
}

fn get_s(s: &CpuState, r: Reg, e: u32) -> u32 {
    s.z_lane(r, SveSize::S, e) as u32
}

#[test]
fn sve_fp16_arithmetic_uses_binary16_semantics() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // FADD is destructive: the destination is the first source and Zm is the second.
    set_h(&mut s, 0, &[0x3c00, 0x7c00, 0x0001, 0x3c00, 0x3c00]);
    set_h(&mut s, 2, &[0x3c00, 0xfc00, 0x3800, 0x7e01, 0x4000]);
    let add = fp_word(0x6500_8000, SveSize::H, 0, 0, 2);
    let _ = execute(&mut s, &mut m, &decode(add, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x4000);
    assert_eq!(get_h(&s, 0, 1), 0x7e00, "inf - inf is the default NaN");
    assert_eq!(get_h(&s, 0, 2), 0x3800, "the tiny addend is inexact");
    assert_eq!(get_h(&s, 0, 3), 0x7e01, "a quiet NaN keeps its payload");
    assert_eq!(get_h(&s, 0, 4), 0x4200);
    assert_eq!(s.fpsr & 0x1f, 0x11, "invalid and inexact");
    // FMUL: min subnormal * 0.5 flushes to zero under FPCR.FZ16 but not under FPCR.FZ.
    let mul = fp_word(0x6502_8000, SveSize::H, 0, 0, 2);
    set_h(&mut s, 2, &[0x3800]);
    s.set_z_lane(0, SveSize::H, 0, 0x0001);
    s.fpsr = 0;
    let _ = execute(&mut s, &mut m, &decode(mul, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x0000);
    assert_eq!(s.fpsr & 0x1f, 0x18);
    s.fpsr = 0;
    s.fpcr = 0x0008_0000; // FZ16
    s.set_z_lane(0, SveSize::H, 0, 0x0001);
    let _ = execute(&mut s, &mut m, &decode(mul, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x0000);
    // With FZ16 the subnormal input is flushed to zero before the multiply, so the product is
    // exact: only IDC is raised, not Underflow.
    assert_eq!(s.fpsr & 0x1f, 0x00);
    assert_eq!(
        s.fpsr & 0x80,
        0x80,
        "FZ16 raises IDC for the subnormal input"
    );
    // A tiny *result* from normal operands does raise Underflow under FZ16.
    s.fpsr = 0;
    set_h(&mut s, 2, &[0x3800]);
    s.set_z_lane(0, SveSize::H, 0, 0x0400);
    let _ = execute(&mut s, &mut m, &decode(mul, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x0000);
    assert_eq!(s.fpsr & 0x1f, 0x08, "FZ16 flushes a tiny result");
    // A quiet NaN propagates its payload through FADD; a signalling NaN is quieted.
    let (r, f) = rox_softfloat::F16::from_bits(0x7e01).add(
        rox_softfloat::F16::from_bits(0x3c00),
        rox_softfloat::FpEnv::AARCH64_DEFAULT,
    );
    assert_eq!(r.to_bits(), 0x7e01);
    assert!(f.is_empty());
}

#[test]
fn sve_fp16_fma_and_compare() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // FMLA z0.h, p0/m, z1.h, z2.h: 1.0 + 1.0*1.0 = 2.0.
    set_h(&mut s, 0, &[0x3c00]);
    set_h(&mut s, 1, &[0x3c00]);
    set_h(&mut s, 2, &[0x3c00]);
    // The FMLA family encodes Zn at 9:5 and Zm at 20:16 with bit 21 set.
    let fmla = 0x6520_0000 | (1 << 22) | (2 << 16) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(fmla, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x4000);
    // FCMGT Pd.H, Pg/Z, Zn.H, Zm.H: 2.0 > 1.0 sets bit 0 of the predicate.
    let cmp = fp_cmp_word(SveSize::H, 1, 0, 0, 1);
    s.set_pred(1, PReg::ZERO);
    let _ = execute(&mut s, &mut m, &decode(cmp, PC, &Persona::MAX));
    assert!(s.pred(1).bit(0));
    assert!(!s.pred(1).bit(2));
}

#[test]
fn sve_fmlal_and_fmlsl_widen_and_accumulate() {
    let mut s = new_state();
    let mut m = mem();
    // Half encodings for the small integers 1..=8.
    let half = [
        0x3c00u16, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800,
    ];
    // FMLALB z0.s, z1.h, z2.h: 10.0 + (e + 1) * 2.0.
    set_s(&mut s, 0, &[10.0f32.to_bits(); 8]);
    let mut ones = [0x3c00u16; 16];
    let mut twos = [0x4000u16; 16];
    for e in 0..8 {
        ones[2 * e] = half[e];
        twos[2 * e] = 0x4000;
    }
    set_h(&mut s, 1, &ones);
    set_h(&mut s, 2, &twos);
    let fmlalb = 0x64A0_8000 | (2 << 16) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(fmlalb, PC, &Persona::MAX));
    for e in 0..8 {
        let expected = (10.0f32 + 2.0 * (e as f32 + 1.0)).to_bits();
        assert_eq!(get_s(&s, 0, e as u32), expected, "fmlalb lane {e}");
    }
    // FMLALT reads the odd half of each pair: 10.0 + 2.0 * 2.0 = 14.0 in every lane.
    set_s(&mut s, 0, &[10.0f32.to_bits(); 8]);
    let mut evens = [0x4900u16; 16]; // 10.0 in the even halves
    for e in 0..8 {
        evens[2 * e + 1] = half[e];
    }
    set_h(&mut s, 1, &evens);
    let fmlalt = 0x64A0_8400 | (2 << 16) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(fmlalt, PC, &Persona::MAX));
    for e in 0..8 {
        let expected = (10.0f32 + 2.0 * (e as f32 + 1.0)).to_bits();
        assert_eq!(get_s(&s, 0, e as u32), expected, "fmlalt lane {e}");
    }
    // FMLSLB negates the first source: 10.0 - 2.0 * (e + 1).
    set_s(&mut s, 0, &[10.0f32.to_bits(); 8]);
    set_h(&mut s, 1, &ones);
    let fmlslb = 0x64A0_A000 | (2 << 16) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(fmlslb, PC, &Persona::MAX));
    for e in 0..8 {
        let expected = (10.0f32 - 2.0 * (e as f32 + 1.0)).to_bits();
        assert_eq!(get_s(&s, 0, e as u32), expected, "fmlslb lane {e}");
    }
    // FMLALB z0.s, z1.h, z2.h[3]: the index is segment-relative, so lanes 0..3 read half 3
    // of the first 128-bit segment and lanes 4..7 read half 11 of the second.
    set_s(&mut s, 0, &[10.0f32.to_bits(); 8]);
    let mut indexed = [0u16; 16];
    indexed[3] = 0x4000; // 2.0
    indexed[11] = 0x4200; // 3.0
    set_h(&mut s, 2, &indexed);
    let word = 0x64A0_4000 | (1 << 19) | (2 << 16) | (1 << 11) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(word, PC, &Persona::MAX));
    for e in 0..8 {
        let factor = if e < 4 { 2.0 } else { 3.0 };
        let expected = (10.0f32 + factor * (e as f32 + 1.0)).to_bits();
        assert_eq!(get_s(&s, 0, e as u32), expected, "fmlalb indexed lane {e}");
    }
}

/// BFloat16 encoding of a small non-negative integer.
fn bf(value: u32) -> u16 {
    ((value as f32).to_bits() >> 16) as u16
}

fn half_int(value: u32) -> u16 {
    rox_softfloat::F32::from_bits((value as f32).to_bits())
        .to_f16(rox_softfloat::FpEnv::AARCH64_DEFAULT)
        .0
        .to_bits()
}

fn set_bf(s: &mut CpuState, r: Reg, values: &[u16]) {
    for (e, value) in values.iter().enumerate() {
        s.set_z_lane(r, SveSize::H, e as u32, u64::from(*value));
    }
}

#[test]
fn sve_fp_dot_and_matrix_forms() {
    let mut s = new_state();
    let mut m = mem();
    // BFDOT rounds to odd and flushes, and never touches the cumulative FPSR bits.
    let odd_env = rox_softfloat::FpEnv {
        rm: rox_softfloat::RoundingMode::Odd,
        fz: true,
        fz16: false,
        dn: true,
    };
    let (probe, _) = rox_softfloat::F32::from_bits(0x4000_0000)
        .add(rox_softfloat::F32::from_bits(0x3380_0000), odd_env);
    assert_eq!(probe.to_bits(), 0x4000_0001, "softfloat round-to-odd add");
    s.fpsr = 0x1f;
    s.set_z_lane(0, SveSize::S, 0, 0x3380_0000); // 2^-24
    set_bf(&mut s, 1, &[bf(1), bf(1)]);
    set_bf(&mut s, 2, &[bf(1), bf(1)]);
    let bfdot = 0x6462_8020;
    let _ = execute(&mut s, &mut m, &decode(bfdot, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 0x4000_0001, "2.0 + 2^-24 rounds to odd");
    assert_eq!(get_s(&s, 0, 1), 0);
    assert_eq!(s.fpsr, 0x1f, "BFDOT leaves FPSR unchanged");
    // BFDOT by element reads the pair at the segment-relative index: 1*11 + 2*12 = 35.
    s.set_z_lane(0, SveSize::S, 0, 0);
    set_bf(&mut s, 1, &[bf(1), bf(2), 0, 0, 0, 0, 0, 0]);
    set_bf(&mut s, 2, &[bf(9), bf(10), bf(11), bf(12), 0, 0, 0, 0]);
    let bfdot_indexed = 0x646A_4020; // index 1
    let _ = execute(&mut s, &mut m, &decode(bfdot_indexed, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 35.0f32.to_bits());
    // FDOT: fused pair sum of products then the single-precision accumulator add.
    s.set_z_lane(0, SveSize::S, 0, u64::from(1.0f32.to_bits()));
    set_h(&mut s, 1, &[0x3c00, 0x4000, 0, 0, 0, 0, 0, 0]); // 1.0, 2.0
    set_h(&mut s, 2, &[0x4200, 0x4400, 0, 0, 0, 0, 0, 0]); // 3.0, 4.0
    let fdot = 0x6422_8020;
    s.fpsr = 0;
    let _ = execute(&mut s, &mut m, &decode(fdot, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 12.0f32.to_bits());
    assert_eq!(s.fpsr & 0x1f, 0, "the small products are exact");
    // BFMMLA: 2x4 row-major by 4x2 column-major.
    s.set_z_lane(0, SveSize::S, 0, 0);
    s.set_z_lane(0, SveSize::S, 1, 0);
    s.set_z_lane(0, SveSize::S, 2, 0);
    s.set_z_lane(0, SveSize::S, 3, 0);
    set_bf(&mut s, 1, &(1..=8).map(bf).collect::<Vec<_>>());
    set_bf(&mut s, 2, &(9..=16).map(bf).collect::<Vec<_>>());
    let bfmmla = 0x6462_E420;
    let _ = execute(&mut s, &mut m, &decode(bfmmla, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 110.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 1), 150.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 2), 278.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 3), 382.0f32.to_bits());
    // FMMLA (single): 2x2 row-major by column-major, 1..4 times 5..8.
    for e in 0..4 {
        s.set_z_lane(0, SveSize::S, e, 0);
    }
    set_s(
        &mut s,
        1,
        &[
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
        ],
    );
    set_s(
        &mut s,
        2,
        &[
            5.0f32.to_bits(),
            6.0f32.to_bits(),
            7.0f32.to_bits(),
            8.0f32.to_bits(),
        ],
    );
    let fmmla_s = 0x64A2_E420;
    let _ = execute(&mut s, &mut m, &decode(fmmla_s, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 17.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 1), 23.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 2), 39.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 3), 53.0f32.to_bits());
    // FMMLA (double) needs VL >= 256 and produces the same layout with doubles.
    for e in 0..4 {
        s.set_z_lane(0, SveSize::D, e, 0);
    }
    for (e, value) in [1.0f64, 2.0, 3.0, 4.0].iter().enumerate() {
        s.set_z_lane(1, SveSize::D, e as u32, value.to_bits());
    }
    for (e, value) in [5.0f64, 6.0, 7.0, 8.0].iter().enumerate() {
        s.set_z_lane(2, SveSize::D, e as u32, value.to_bits());
    }
    let fmmla_d = 0x64E2_E420;
    let _ = execute(&mut s, &mut m, &decode(fmmla_d, PC, &Persona::MAX));
    assert_eq!(s.z_lane(0, SveSize::D, 0), 17.0f64.to_bits());
    assert_eq!(s.z_lane(0, SveSize::D, 1), 23.0f64.to_bits());
    assert_eq!(s.z_lane(0, SveSize::D, 2), 39.0f64.to_bits());
    assert_eq!(s.z_lane(0, SveSize::D, 3), 53.0f64.to_bits());
    // FMMLA (H to S): two fused pairs per element before the accumulator add.
    for e in 0..4 {
        s.set_z_lane(0, SveSize::S, e, 0);
    }
    set_h(&mut s, 1, &(1..=8).map(half_int).collect::<Vec<_>>());
    set_h(&mut s, 2, &(9..=16).map(half_int).collect::<Vec<_>>());
    let fmmla_h = 0x6422_E420;
    let _ = execute(&mut s, &mut m, &decode(fmmla_h, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 110.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 1), 150.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 2), 278.0f32.to_bits());
    assert_eq!(get_s(&s, 0, 3), 382.0f32.to_bits());
    // At VL=128 the double form is unallocated rather than executing on a partial segment.
    s.set_vl_bits(128).unwrap();
    assert!(matches!(
        execute(&mut s, &mut m, &decode(fmmla_d, PC, &Persona::MAX)),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sve_bfcvt_rounds_to_nearest_even() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // BFCVT z0.h, p0/m, z1.s: 1 + 2^-8 is a tie and goes to even (1.0); one more ulp of the
    // binary32 grid rounds up.
    set_s(
        &mut s,
        1,
        &[0x3f80_8000, 0x3f80_8001, 0x3f80_0000, 0x7fc0_0000],
    );
    let bfcvt = 0x658A_A000 | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(bfcvt, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x3f80);
    assert_eq!(get_h(&s, 0, 2), 0x3f81);
    assert_eq!(get_h(&s, 0, 4), 0x3f80);
    assert_eq!(get_h(&s, 0, 6), 0x7fc0);
    // BFCVTNT writes only the odd half element.
    set_h(&mut s, 0, &[0x1111, 0x2222, 0x3333, 0x4444]);
    set_s(&mut s, 1, &[0x3f80_0000]);
    let bfcvtnt = 0x648A_A000 | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(bfcvtnt, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x1111);
    assert_eq!(get_h(&s, 0, 1), 0x3f80);
    assert_eq!(get_h(&s, 0, 2), 0x3333);
}

#[test]
fn sve_fcvtx_rounds_to_odd() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // 1.0 is exact; 1.0 + 2^-24 is inexact and round-to-odd sets the low bit of the result.
    s.set_z_lane(1, SveSize::D, 0, 0x3ff0_0000_0000_0000);
    s.set_z_lane(1, SveSize::D, 1, (1.0f64 + 2.0f64.powi(-24)).to_bits());
    let fcvtx = 0x650A_A000 | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(fcvtx, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 0x3f80_0000);
    assert_eq!(get_s(&s, 0, 2), 0x3f80_0001);
    assert_eq!(
        get_s(&s, 0, 3),
        0,
        "the upper half of each wide slot is cleared"
    );
    assert_eq!(s.fpsr & 0x10, 0x10);
    // The inexact low-bit rule also applies to negative values.
    s.fpsr = 0;
    s.set_z_lane(1, SveSize::D, 0, (-(1.0f64 + 2.0f64.powi(-24))).to_bits());
    let _ = execute(&mut s, &mut m, &decode(fcvtx, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 0xbf80_0001);
}

#[test]
fn sve_fma_flushed_addend_reports_idc() {
    // fmla z12.d, p3/m, z10.d, z5.d: Zdn is the addend. With FPCR.FZ the subnormal lane 0
    // flushes to zero, the product is exactly 1.0, and the flush's IDC must survive the final
    // rounding. qemu-aarch64 8.2.2 reports 0x80.
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(3, PReg::ALL);
    s.fpcr = 1 << 24; // FPCR.FZ
    s.set_z_lane(12, SveSize::D, 0, 1);
    s.set_z_lane(10, SveSize::D, 0, 0x3FF0_0000_0000_0000);
    s.set_z_lane(5, SveSize::D, 0, 0x3FF0_0000_0000_0000);
    step_word(&mut s, &mut m, 0x65E5_0D4C).unwrap(); // fmla z12.d, p3/m, z10.d, z5.d
    assert_eq!(s.z_lane(12, SveSize::D, 0), 0x3FF0_0000_0000_0000);
    assert_eq!(s.fpsr & 0x80, 0x80);
}

#[test]
fn sve_frecpx_flushes_a_denormal_source_with_idc() {
    // frecpx z19.s, p4/m, z26.s with a subnormal lane. The result is unchanged by the flush
    // (both exponent fields are zero), but FPCR.FZ raises IDC.
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(4, PReg::ALL);
    s.fpcr = 1 << 24; // FPCR.FZ
    s.set_z_lane(26, SveSize::S, 0, 1);
    s.set_z_lane(19, SveSize::S, 0, 0xAAAA_AAAA);
    step_word(&mut s, &mut m, 0x658C_B353).unwrap(); // frecpx z19.s, p4/m, z26.s
    assert_eq!(s.z_lane(19, SveSize::S, 0), 0x7F00_0000);
    assert_eq!(s.fpsr & 0x80, 0x80);
    // Without FZ the denormal is not flushed, so no IDC.
    s.fpcr = 0;
    s.fpsr = 0;
    s.set_z_lane(26, SveSize::S, 0, 1);
    step_word(&mut s, &mut m, 0x658C_B353).unwrap();
    assert_eq!(s.z_lane(19, SveSize::S, 0), 0x7F00_0000);
    assert_eq!(s.fpsr, 0);
}

#[test]
fn sve_fmulx_flushes_a_denormal_before_the_special_case() {
    // fmulx z2.d, p5/m, z2.d, z28.d with a minimum-subnormal first source and +infinity second.
    // With FZ the denormal flushes to zero, so the 0*infinity special case returns 2.0 with
    // IDC instead of the default NaN with IOC.
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(5, PReg::ALL);
    s.fpcr = 1 << 24; // FPCR.FZ
    s.set_z_lane(2, SveSize::D, 0, 1);
    s.set_z_lane(28, SveSize::D, 0, 0x7FF0_0000_0000_0000);
    step_word(&mut s, &mut m, 0x65CA_9782).unwrap(); // fmulx z2.d, p5/m, z2.d, z28.d
    assert_eq!(s.z_lane(2, SveSize::D, 0), 0x4000_0000_0000_0000);
    assert_eq!(s.fpsr & 0x80, 0x80);
    assert_eq!(s.fpsr & 0x01, 0, "the special case does not raise IOC");
    // Without FZ the denormal stays nonzero, so the result is +infinity and nothing is raised.
    s.fpcr = 0;
    s.fpsr = 0;
    s.set_z_lane(2, SveSize::D, 0, 1);
    step_word(&mut s, &mut m, 0x65CA_9782).unwrap();
    assert_eq!(s.z_lane(2, SveSize::D, 0), 0x7FF0_0000_0000_0000);
    assert_eq!(s.fpsr, 0);
}

#[test]
fn sve_flogb_reports_integer_logarithms() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // 1.0 -> 0, min normal -> -14, min subnormal -> -24, +inf -> INT16_MAX, qNaN/zero -> INT16_MIN.
    set_h(&mut s, 1, &[0x3c00, 0x0400, 0x0001, 0x7c00, 0x7e00, 0x0000]);
    let flogb = 0x651A_A000 | (1 << 5);
    s.set_z_lane(0, SveSize::H, 0, 0x1111);
    let _ = execute(&mut s, &mut m, &decode(flogb, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0);
    assert_eq!(get_h(&s, 0, 1), 0xfff2);
    assert_eq!(get_h(&s, 0, 2), 0xffe8);
    assert_eq!(get_h(&s, 0, 3), 0x7fff);
    assert_eq!(get_h(&s, 0, 4), 0x8000);
    assert_eq!(get_h(&s, 0, 5), 0x8000);
    assert_eq!(s.fpsr & 0x01, 0x01);
    // With FZ16 the subnormal input is flushed first and both IDC and IOC are raised.
    s.fpsr = 0;
    s.fpcr = 0x0008_0000;
    set_h(&mut s, 1, &[0x0001]);
    let _ = execute(&mut s, &mut m, &decode(flogb, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x8000);
    assert_eq!(s.fpsr & 0x81, 0x81);
}

#[test]
fn sve_fadda_accumulates_in_element_order() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // 1.0 + 2^-24 rounds back to 1.0, then -1.0 cancels exactly: a pairwise or reassociated
    // sum would not give zero.
    set_h(
        &mut s,
        2,
        &[
            0x3c00, 0x0001, 0xbc00, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        ],
    );
    s.set_vr(0, 0);
    // FADDA h0, p0, h0, z2.h
    let fadda = 0x6518_2000 | (1 << 22) | (2 << 5);
    let _ = execute(&mut s, &mut m, &decode(fadda, PC, &Persona::MAX));
    assert_eq!(s.vr(0) as u16, 0x0000);
    assert_eq!(s.fpsr & 0x10, 0x10, "the tiny addend is inexact");
    // 0.5 + 0.25 + 0.125 = 0.875.
    s.fpsr = 0;
    set_h(&mut s, 2, &[0x3800, 0x3400, 0x3000]);
    s.set_vr(0, 0);
    let _ = execute(&mut s, &mut m, &decode(fadda, PC, &Persona::MAX));
    assert_eq!(s.vr(0) as u16, 0x3b00);
}

#[test]
fn sve_ftmad_uses_the_architectural_coefficients() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    set_h(&mut s, 1, &[0x3c00, 0x4000]);
    set_h(&mut s, 2, &[0x3c00, 0xbc00]);
    // FTMAD z1.h, z1.h, z2.h, #0: n*|m| + coefficient 1.0.
    let ftmad = 0x6510_8000 | (1 << 22) | (2 << 5) | 1;
    let _ = execute(&mut s, &mut m, &decode(ftmad, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 1, 0), 0x4000);
    assert_eq!(get_h(&s, 1, 1), 0x4200);
    // Imm 1 with a positive multiplier uses coefficient 1 (0xb155, about -1/3).
    let ftmad1 = 0x6510_8000 | (1 << 22) | (1 << 16) | (2 << 5) | 1;
    set_h(&mut s, 1, &[0x3c00]);
    set_h(&mut s, 2, &[0x3c00]);
    let _ = execute(&mut s, &mut m, &decode(ftmad1, PC, &Persona::MAX));
    let (want, _) = rox_softfloat::F16::from_bits(0x3c00).fma(
        rox_softfloat::F16::from_bits(0x3c00),
        rox_softfloat::F16::from_bits(0xb155),
        rox_softfloat::FpEnv::AARCH64_DEFAULT,
    );
    assert_eq!(get_h(&s, 1, 0), want.to_bits());
}

#[test]
fn sve_fexpa_and_ftssel_tables() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // FEXPA z0.h, z1.h: index in bits 4:0, exponent in bits 9:5 of the source.
    set_h(&mut s, 1, &[0x0001, 0x0020, 0x03ff, 0x0000]);
    let fexpa = 0x0420_B800 | (1 << 22) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(fexpa, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x0016);
    assert_eq!(get_h(&s, 0, 1), 0x0400);
    assert_eq!(get_h(&s, 0, 2), 0x03d4 | (0x1f << 10));
    // FTSSEL z0.h, z1.h, z2.h: bit 0 of the selector substitutes 1.0, bit 1 flips the sign.
    set_h(&mut s, 1, &[0x1234, 0x1234, 0x1234]);
    set_h(&mut s, 2, &[0x0000, 0x0001, 0x0002]);
    let ftssel = 0x0420_B000 | (1 << 22) | (2 << 16) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(ftssel, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), 0x1234);
    assert_eq!(get_h(&s, 0, 1), 0x3c00);
    assert_eq!(get_h(&s, 0, 2), 0x9234);
}

#[test]
fn sve_sqrdmlah_saturates_without_setting_qc() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // The elements are two's-complement halfwords, not floating point: the result is
    // A + Round(2*N*M) shifted down by 15, saturated to the signed 16-bit range.
    let sqrdml = |n: i16, m: i16, a: i16, sub: bool| -> u16 {
        let mut ret = i64::from(n) * i64::from(m);
        if sub {
            ret = -ret;
        }
        ret += (i64::from(a) << 15) + (1 << 14);
        ret >>= 15;
        ret.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16 as u16
    };
    let operands_n = [0x4000i16, i16::MAX, 0x4000];
    let operands_m = [0x4000i16, i16::MAX, 0x4000];
    let operands_a = [0x3c00i16, i16::MAX, 0xbc00u16 as i16];
    set_h(&mut s, 1, &[0x4000, 0x7fff, 0x4000]);
    set_h(&mut s, 2, &[0x4000, 0x7fff, 0x4000]);
    set_h(&mut s, 0, &[0x3c00, 0x7fff, 0xbc00]);
    // SQRDMLAH z0.h, z1.h, z2.h
    let sqrdmlah = 0x4400_7000 | (1 << 22) | (2 << 16) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(sqrdmlah, PC, &Persona::MAX));
    for lane in 0..3usize {
        assert_eq!(
            get_h(&s, 0, lane as u32),
            sqrdml(operands_n[lane], operands_m[lane], operands_a[lane], false),
            "lane {lane}"
        );
    }
    assert_eq!(get_h(&s, 0, 1), 0x7fff);
    assert_eq!(s.fpsr & (1 << 27), 0, "SVE SQRDMLAH does not set FPSR.QC");
    // SQRDMLSH subtracts the rounded doubling product.
    s.fpsr = 0;
    set_h(&mut s, 1, &[0x4000]);
    set_h(&mut s, 2, &[0x4000]);
    set_h(&mut s, 0, &[0x3c00]);
    let sqrdmlsh = 0x4400_7000 | (1 << 22) | (2 << 16) | (1 << 5) | 0x400;
    let _ = execute(&mut s, &mut m, &decode(sqrdmlsh, PC, &Persona::MAX));
    assert_eq!(get_h(&s, 0, 0), sqrdml(0x4000, 0x4000, 0x3c00, true));
    assert_eq!(s.fpsr & (1 << 27), 0);
}

#[test]
fn sve_adclb_and_adclt_carry_through_the_wide_result() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    // The single form adds the low 32-bit half of each 64-bit group to the selected half of
    // Zn plus bit 0 of the following element of Zm, writing the 33-bit sum into the group.
    set_s(&mut s, 0, &[0xffff_ffff, 5]);
    set_s(&mut s, 1, &[1, 2]);
    set_s(&mut s, 2, &[0, 1]);
    let adclb = 0x4500_D000 | (2 << 16) | (1 << 5);
    let _ = execute(&mut s, &mut m, &decode(adclb, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 1, "carry + 0xffffffff + 1 wraps to 1");
    assert_eq!(get_s(&s, 0, 1), 1, "the carry out lands in the upper half");
    // ADCLT uses the upper half of Zn instead.
    set_s(&mut s, 0, &[0, 0]);
    set_s(&mut s, 1, &[7, 9]);
    set_s(&mut s, 2, &[0, 0]);
    let adclt = 0x4500_D000 | (2 << 16) | (1 << 5) | 0x400;
    let _ = execute(&mut s, &mut m, &decode(adclt, PC, &Persona::MAX));
    assert_eq!(get_s(&s, 0, 0), 9);
    assert_eq!(get_s(&s, 0, 1), 0);
}

#[test]
fn sve2_indexed_widening_multiply_tracks_each_segment() {
    let mut s = new_state();
    let mut m = mem();
    let hlanes = lanes(SveSize::H);
    for e in 0..hlanes {
        s.set_z_lane(
            1,
            SveSize::H,
            e,
            (e as u64).wrapping_mul(0x1013).wrapping_add(0x8001) & 0xffff,
        );
        s.set_z_lane(
            2,
            SveSize::H,
            e,
            (e as u64).wrapping_mul(0x0711).wrapping_add(0x1234) & 0xffff,
        );
    }
    let slanes = lanes(SveSize::S);
    let seed: Vec<u64> = (0..slanes)
        .map(|e| 0x8000_0000u64.wrapping_add(e as u64))
        .collect();
    let ops = [
        (0x8000u32, Sve2WideIndexedOp::Smlal),
        (0x9000, Sve2WideIndexedOp::Umlal),
        (0xa000, Sve2WideIndexedOp::Smlsl),
        (0xb000, Sve2WideIndexedOp::Umlsl),
        (0xc000, Sve2WideIndexedOp::Smull),
        (0xd000, Sve2WideIndexedOp::Umull),
        (0xe000, Sve2WideIndexedOp::Sqdmull),
        (0x2000, Sve2WideIndexedOp::Sqdmlal),
        (0x3000, Sve2WideIndexedOp::Sqdmlsl),
    ];
    for top in [false, true] {
        for (opcode, op) in ops {
            for (e, &value) in seed.iter().enumerate() {
                s.set_z_lane(4, SveSize::S, e as u32, value);
            }
            // SMLALB/T z4.s, z1.h, z2.h[7]: size field 10, index high at 20:19, low at 11.
            let index = 7u32;
            let word = 0x44A0_0000
                | (2 << 16)
                | ((index >> 1) << 19)
                | ((index & 1) << 11)
                | opcode
                | (u32::from(top) << 10)
                | (1 << 5)
                | 4;
            step_word(&mut s, &mut m, word).unwrap();
            for e in 0..slanes {
                let a = s.z_lane(1, SveSize::H, e * 2 + u32::from(top));
                let segment = e - e % (128 / 32);
                let b = s.z_lane(2, SveSize::H, segment * 2 + index);
                let acc = seed[e as usize];
                let signed_product = ((signed_lane(a, SveSize::H) * signed_lane(b, SveSize::H))
                    as u64)
                    & 0xffff_ffff;
                let unsigned_product = ((a & 0xffff) * (b & 0xffff)) & 0xffff_ffff;
                let want = match op {
                    Sve2WideIndexedOp::Smlal => acc.wrapping_add(signed_product),
                    Sve2WideIndexedOp::Umlal => acc.wrapping_add(unsigned_product),
                    Sve2WideIndexedOp::Smlsl => acc.wrapping_sub(signed_product),
                    Sve2WideIndexedOp::Umlsl => acc.wrapping_sub(unsigned_product),
                    Sve2WideIndexedOp::Smull => signed_product,
                    Sve2WideIndexedOp::Umull => unsigned_product,
                    Sve2WideIndexedOp::Sqdmull => {
                        rox_sem::sve_sat_dmul_long(a, b, SveSize::H.bits())
                    }
                    Sve2WideIndexedOp::Sqdmlal => {
                        rox_sem::sve_sat_dmul_long_acc(acc, a, b, SveSize::H.bits(), false)
                    }
                    Sve2WideIndexedOp::Sqdmlsl => {
                        rox_sem::sve_sat_dmul_long_acc(acc, a, b, SveSize::H.bits(), true)
                    }
                };
                assert_eq!(
                    s.z_lane(4, SveSize::S, e),
                    want & 0xffff_ffff,
                    "{word:08x} lane {e}"
                );
            }
        }
    }
    // The .S source form uses a two-bit index in bit 20 and bit 11, and Zm is Z0-Z15.
    let dlanes = lanes(SveSize::D);
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(1, SveSize::S, e, 0x1234_5678u64.wrapping_add(e as u64));
        s.set_z_lane(2, SveSize::S, e, 0x0fed_cba9u64.wrapping_sub(e as u64));
    }
    for e in 0..dlanes {
        s.set_z_lane(4, SveSize::D, e, seed[e as usize]);
    }
    let word = 0x44E0_0000 | (2 << 16) | (1 << 20) | (1 << 11) | 0x8000 | (1 << 5) | 4;
    step_word(&mut s, &mut m, word).unwrap();
    for e in 0..dlanes {
        let a = s.z_lane(1, SveSize::S, e * 2);
        let b = s.z_lane(2, SveSize::S, (e - e % 2) * 2 + 3);
        let want = seed[e as usize]
            .wrapping_add((signed_lane(a, SveSize::S) * signed_lane(b, SveSize::S)) as u64);
        assert_eq!(s.z_lane(4, SveSize::D, e), want, "word {word:08x} lane {e}");
    }
}

#[test]
fn sve2_wide_word_abs_acc_sbcl_and_permutes() {
    let mut s = new_state();
    let mut m = mem();
    // SADDWB/T, SSUBWB/T, UADDWB/T, USUBWB/T.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(1, SveSize::H, e, 0x8000u64.wrapping_add(e as u64 * 0x111));
        s.set_z_lane(2, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
    }
    for (op, sub, unsigned, top) in [
        (0x4000u32, false, false, false),
        (0x4400, false, false, true),
        (0x5000, true, false, false),
        (0x5400, true, false, true),
        (0x4800, false, true, false),
        (0x4c00, false, true, true),
        (0x5800, true, true, false),
        (0x5c00, true, true, true),
    ] {
        let word = 0x4500_0000 | (1 << 22) | op | (2 << 16) | (1 << 5) | 4;
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::H) {
            let a = s.z_lane(1, SveSize::H, e);
            let b = s.z_lane(2, SveSize::B, e * 2 + u32::from(top));
            let want = if unsigned {
                let value = if sub {
                    (a & 0xffff).wrapping_sub(b & 0xff)
                } else {
                    (a & 0xffff).wrapping_add(b & 0xff)
                };
                value & 0xffff
            } else {
                let value = if sub {
                    signed_lane(a, SveSize::H) - signed_lane(b, SveSize::B)
                } else {
                    signed_lane(a, SveSize::H) + signed_lane(b, SveSize::B)
                };
                value as u64 & 0xffff
            };
            assert_eq!(s.z_lane(4, SveSize::H, e), want, "{word:08x} lane {e}");
        }
    }
    // SABALB/T.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
        s.set_z_lane(2, SveSize::B, e, e as u64);
    }
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(4, SveSize::H, e, 0x1000u64.wrapping_add(e as u64));
    }
    for (top, unsigned) in [(false, false), (true, false), (true, true)] {
        let op = 0xc000 | (u32::from(unsigned) << 11) | (u32::from(top) << 10);
        let word = 0x4500_0000 | (1 << 22) | op | (2 << 16) | (1 << 5) | 4;
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::H) {
            let a = s.z_lane(1, SveSize::B, e * 2 + u32::from(top));
            let b = s.z_lane(2, SveSize::B, e * 2 + u32::from(top));
            let diff = rox_sem::sve_abs_diff(a, b, 8, !unsigned);
            let want = 0x1000u64.wrapping_add(e as u64).wrapping_add(diff) & 0xffff;
            assert_eq!(s.z_lane(4, SveSize::H, e), want, "{word:08x} lane {e}");
        }
        for e in 0..lanes(SveSize::H) {
            s.set_z_lane(4, SveSize::H, e, 0x1000u64.wrapping_add(e as u64));
        }
    }
    // SABA/UABA.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, 0x20u64.wrapping_add(e as u64));
        s.set_z_lane(1, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
        s.set_z_lane(2, SveSize::B, e, e as u64 * 3);
    }
    for unsigned in [false, true] {
        let word = 0x4500_f800 | (u32::from(unsigned) << 10) | (2 << 16) | (1 << 5) | 4;
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::B) {
            let a = s.z_lane(1, SveSize::B, e);
            let b = s.z_lane(2, SveSize::B, e);
            let want = 0x20u64
                .wrapping_add(e as u64)
                .wrapping_add(rox_sem::sve_abs_diff(a, b, 8, !unsigned))
                & 0xff;
            assert_eq!(s.z_lane(4, SveSize::B, e), want, "{word:08x} lane {e}");
        }
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(4, SveSize::B, e, 0x20u64.wrapping_add(e as u64));
        }
    }
    // SBCLB/T.
    for top in [false, true] {
        for e in 0..lanes(SveSize::S) {
            s.set_z_lane(4, SveSize::S, e, 0x1000u64.wrapping_add(e as u64 * 0x100));
            s.set_z_lane(1, SveSize::S, e, e as u64 + 1);
            s.set_z_lane(2, SveSize::S, e, e as u64 & 1);
        }
        let word = 0x4580_d000 | (2 << 16) | (1 << 5) | 4 | (u32::from(top) << 10);
        step_word(&mut s, &mut m, word).unwrap();
        for p in 0..lanes(SveSize::S) / 2 {
            let element1 = 0x1000u64.wrapping_add((2 * p) as u64 * 0x100);
            let element2 = (2 * p + u32::from(top)) as u64 + 1;
            let carry_in = s.z_lane(2, SveSize::S, 2 * p + 1) & 1;
            let sum = element1 + ((!element2) & 0xffff_ffff) + carry_in;
            assert_eq!(s.z_lane(4, SveSize::S, 2 * p), sum & 0xffff_ffff);
            assert_eq!(s.z_lane(4, SveSize::S, 2 * p + 1), (sum >> 32) & 1);
        }
    }
    // PMUL, SMULH and UMULH.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
        s.set_z_lane(2, SveSize::B, e, 0x30u64.wrapping_add(e as u64));
    }
    let pmul = 0x0420_6400 | (2 << 16) | (1 << 5) | 4;
    step_word(&mut s, &mut m, pmul).unwrap();
    for e in 0..lanes(SveSize::B) {
        let want =
            rox_sem::sve_polymul(s.z_lane(1, SveSize::B, e), s.z_lane(2, SveSize::B, e), 8) & 0xff;
        assert_eq!(s.z_lane(4, SveSize::B, e), want);
    }
    for size in [SveSize::B, SveSize::D] {
        for e in 0..lanes(size) {
            s.set_z_lane(1, size, e, 0x8000u64 >> (64 - size.bits()));
            s.set_z_lane(2, size, e, 3);
        }
        let smulh = 0x0420_6800 | (2 << 16) | (1 << 5) | 4 | (size.log2_bytes() << 22);
        step_word(&mut s, &mut m, smulh).unwrap();
        for e in 0..lanes(size) {
            let a = signed_lane(s.z_lane(1, size, e), size);
            let b = signed_lane(s.z_lane(2, size, e), size);
            let want = ((a * b) >> size.bits()) as u64 & lane_mask(size);
            assert_eq!(s.z_lane(4, size, e), want, "{smulh:08x} lane {e}");
        }
        let umulh = smulh | 0x400;
        step_word(&mut s, &mut m, umulh).unwrap();
        for e in 0..lanes(size) {
            let a = s.z_lane(1, size, e) & lane_mask(size);
            let b = s.z_lane(2, size, e) & lane_mask(size);
            let want = ((a as u128 * b as u128) >> size.bits()) as u64;
            assert_eq!(s.z_lane(4, size, e), want, "{umulh:08x} lane {e}");
        }
    }
    // EORBT/EORTB.
    for top in [false, true] {
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(4, SveSize::B, e, 0xa5);
            s.set_z_lane(1, SveSize::B, e, e as u64);
            s.set_z_lane(2, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
        }
        let word = 0x4500_9000 | (u32::from(top) << 10) | (2 << 16) | (1 << 5) | 4;
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::B) / 2 {
            let sel = u32::from(top);
            let other = 1 - sel;
            let want =
                s.z_lane(1, SveSize::B, 2 * e + sel) ^ s.z_lane(2, SveSize::B, 2 * e + other);
            assert_eq!(s.z_lane(4, SveSize::B, 2 * e + sel), want);
            assert_eq!(s.z_lane(4, SveSize::B, 2 * e + other), 0xa5);
        }
    }
    // TBX.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, 0x40u64.wrapping_add(e as u64));
        s.set_z_lane(2, SveSize::B, e, e as u64);
        s.set_z_lane(4, SveSize::B, e, 0xee);
    }
    s.set_z_lane(2, SveSize::B, 0, 0xff);
    s.set_z_lane(2, SveSize::B, 1, 3);
    let tbx = 0x0520_2c00 | (2 << 16) | (1 << 5) | 4;
    step_word(&mut s, &mut m, tbx).unwrap();
    assert_eq!(s.z_lane(4, SveSize::B, 0), 0xee);
    assert_eq!(s.z_lane(4, SveSize::B, 1), 0x43);
    // Constructive EXT.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, e as u64);
        s.set_z_lane(2, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
    }
    let ext = 0x0560_0000 | (1 << 5) | 4 | (5 << 10);
    step_word(&mut s, &mut m, ext).unwrap();
    for e in 0..lanes(SveSize::B) {
        let index = 5 + e;
        let want = if index < lanes(SveSize::B) {
            index as u64
        } else {
            0x80u64.wrapping_add((index - lanes(SveSize::B)) as u64)
        };
        assert_eq!(s.z_lane(4, SveSize::B, e), want, "ext lane {e}");
    }
    // SPLICE.
    let mut pg = PReg::ZERO;
    for e in 2..6 {
        pg.set_bit(e, true);
    }
    s.set_pred(0, pg);
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(4, SveSize::B, e, 0x40u64.wrapping_add(e as u64));
        s.set_z_lane(1, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
    }
    let splice = 0x052c_8000 | (1 << 5) | 4;
    step_word(&mut s, &mut m, splice).unwrap();
    for e in 0..lanes(SveSize::B) {
        let want = if e < 4 {
            0x40u64.wrapping_add(e as u64 + 2)
        } else {
            0x80u64.wrapping_add((e - 4) as u64)
        };
        assert_eq!(s.z_lane(4, SveSize::B, e), want, "splice lane {e}");
    }
}

#[test]
fn sve2_complex_reversed_shift_and_estimate_forms() {
    let mut s = new_state();
    let mut m = mem();
    // CADD/SQCADD: #90 adds the rotated partner, #270 subtracts it.
    for rot in [90u16, 270] {
        s.set_z_lane(0, SveSize::B, 0, 10);
        s.set_z_lane(0, SveSize::B, 1, 20);
        s.set_z_lane(1, SveSize::B, 0, 3);
        s.set_z_lane(1, SveSize::B, 1, 4);
        let word = 0x4500_d820 | (u32::from(rot == 270) << 10) | (1 << 5);
        step_word(&mut s, &mut m, word).unwrap();
        let (real, imag) = if rot == 270 {
            (10u64.wrapping_add(4), 20u64.wrapping_sub(3))
        } else {
            (10u64.wrapping_sub(4), 20u64.wrapping_add(3))
        };
        assert_eq!(s.z_lane(0, SveSize::B, 0), real & 0xff);
        assert_eq!(s.z_lane(0, SveSize::B, 1), imag & 0xff);
    }
    // CMLA vector #0: product_r = n0*m0, product_i = n0*m1.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(0, SveSize::B, e, 0);
        s.set_z_lane(1, SveSize::B, e, if e % 2 == 0 { 1 } else { 2 });
        s.set_z_lane(2, SveSize::B, e, if e % 2 == 0 { 3 } else { 5 });
    }
    let cmla = (0x4401_2000 & !0x001f_0000) | (2 << 16) | (1 << 5);
    step_word(&mut s, &mut m, cmla).unwrap();
    for p in 0..lanes(SveSize::B) / 2 {
        let n = 1u64;
        let want_r = n * 3;
        let want_i = n * 5;
        assert_eq!(s.z_lane(0, SveSize::B, 2 * p), want_r);
        assert_eq!(s.z_lane(0, SveSize::B, 2 * p + 1), want_i);
    }
    // CDOT #0 accumulates the real part of two complex products.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(0, SveSize::B, e, 0);
        s.set_z_lane(1, SveSize::B, e, (e as u64 % 4) + 1);
        s.set_z_lane(2, SveSize::B, e, (e as u64 % 3) + 1);
    }
    let cdot = (0x4482_1020 & !0x001f_0000) | (2 << 16) | (1 << 5);
    step_word(&mut s, &mut m, cdot).unwrap();
    for e in 0..lanes(SveSize::S) {
        let mut sum = 0i128;
        for i in 0..2 {
            let n_r = signed_lane(s.z_lane(1, SveSize::B, 4 * e + 2 * i), SveSize::B);
            let n_i = signed_lane(s.z_lane(1, SveSize::B, 4 * e + 2 * i + 1), SveSize::B);
            let m_r = signed_lane(s.z_lane(2, SveSize::B, 4 * e + 2 * i), SveSize::B);
            let m_i = signed_lane(s.z_lane(2, SveSize::B, 4 * e + 2 * i + 1), SveSize::B);
            sum += n_r * m_r - n_i * m_i;
        }
        assert_eq!(s.z_lane(0, SveSize::S, e), (sum as u64) & 0xffff_ffff);
    }
    // Reversed shifts: data comes from Zm, the signed amount from Zdn.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(0, SveSize::B, e, e as u64 % 7);
        s.set_z_lane(1, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
    }
    s.set_pred(0, PReg::ALL);
    step_word(&mut s, &mut m, 0x440c_8020).unwrap();
    for e in 0..lanes(SveSize::B) {
        let shift = (e as i128 % 7) as u32;
        let want = if shift >= 8 {
            let value = signed_lane(0x80 + e as u64, SveSize::B);
            (value << shift.min(8)) as u64 & 0xff
        } else {
            let value = signed_lane(0x80 + e as u64, SveSize::B) << shift;
            value.clamp(-128, 127) as u64 & 0xff
        };
        assert_eq!(s.z_lane(0, SveSize::B, e), want, "sqshlr lane {e}");
    }
    // SHSUBR: (Zm - Zdn) >> 1.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(0, SveSize::B, e, 1);
        s.set_z_lane(1, SveSize::B, e, 0x80u64.wrapping_add(e as u64));
    }
    step_word(&mut s, &mut m, 0x4416_8020).unwrap();
    for e in 0..lanes(SveSize::B) {
        let value = (signed_lane(0x80 + e as u64, SveSize::B) - 1) >> 1;
        assert_eq!(s.z_lane(0, SveSize::B, e), value as u64 & 0xff);
    }
    // SSRA/USRA/URSRA and URSHR.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(0, SveSize::B, e, 0x20);
        s.set_z_lane(1, SveSize::B, e, 0x80u64.wrapping_add(e as u64 * 3));
    }
    for (word, unsigned, rounding) in [
        (0x450d_e020u32, false, false),
        (0x450d_e420, true, false),
        (0x450d_ec20, true, true),
    ] {
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(0, SveSize::B, e, 0x20);
        }
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::B) {
            let raw = 0x80u64.wrapping_add(e as u64 * 3) & 0xff;
            let shift = if unsigned {
                if rounding {
                    ((u128::from(raw) + 4) >> 3) as u64
                } else {
                    (u128::from(raw) >> 3) as u64
                }
            } else if rounding {
                (((signed_lane(raw, SveSize::B) + 4) >> 3) as u64) & 0xff
            } else {
                ((signed_lane(raw, SveSize::B) >> 3) as u64) & 0xff
            };
            let want = 0x20u64.wrapping_add(shift) & 0xff;
            assert_eq!(s.z_lane(0, SveSize::B, e), want, "{word:08x} lane {e}");
        }
    }
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(0, SveSize::B, e, 0x80u64.wrapping_add(e as u64 * 3));
    }
    step_word(&mut s, &mut m, 0x040d_81a0).unwrap();
    for e in 0..lanes(SveSize::B) {
        let raw = 0x80u64.wrapping_add(e as u64 * 3) & 0xff;
        let want = (u128::from(raw) + 4) >> 3;
        assert_eq!(s.z_lane(0, SveSize::B, e), want as u64);
    }
    // URECPE/URSQRTE and FCVTXNT are decoded; pin the architectural estimate values.
    s.set_z_lane(0, SveSize::S, 0, 0);
    s.set_z_lane(1, SveSize::S, 0, 0x8000_0000);
    s.set_pred(0, PReg::ALL);
    step_word(&mut s, &mut m, 0x4480_a020 | (1 << 5)).unwrap();
    assert_eq!(s.z_lane(0, SveSize::S, 0), 0xff80_0000);
    s.set_z_lane(0, SveSize::S, 0, 0);
    step_word(&mut s, &mut m, 0x4481_a020 | (1 << 5)).unwrap();
    assert_eq!(s.z_lane(0, SveSize::S, 0), 0xb480_0000);
    s.set_z_lane(0, SveSize::D, 0, 0xeeee_eeee_eeee_eeee);
    s.set_z_lane(1, SveSize::D, 0, 0x3ff0_0000_0000_0000);
    step_word(&mut s, &mut m, 0x640a_a020 | (1 << 5)).unwrap();
    assert_eq!(s.z_lane(0, SveSize::S, 1), 0x3f80_0000);
}

#[test]
fn sve2_while_pointer_and_vector_base_nontemporal_forms() {
    let mut s = new_state();
    let mut m = mem();
    // WHILERW: the distance between the pointers, rounded down to elements.
    s.set_xr(0, 0x1000);
    s.set_xr(1, 0x1005);
    step_word(&mut s, &mut m, 0x2521_3010).unwrap();
    for e in 0..lanes(SveSize::B) {
        assert_eq!(s.pred(0).bit(e), e < 5, "whilerw bit {e}");
    }
    assert!(s.nzcv().n(), "N is the first element");
    assert!(!s.nzcv().z(), "Z is clear");
    assert!(s.nzcv().c(), "C is NOT the last element");
    assert!(!s.nzcv().v(), "V is clear");
    // WHILEWR with Xn >= Xm is all true.
    s.set_xr(0, 0x1000);
    s.set_xr(1, 0x0fff);
    step_word(&mut s, &mut m, 0x2521_3000).unwrap();
    for e in 0..lanes(SveSize::B) {
        assert!(s.pred(0).bit(e), "whilewr bit {e}");
    }
    // LDNT1B {Zt.D}, Pg/Z, [Zn.D, Xm]: signed byte load from a vector base.
    m.write(0x3000, &[0x80, 0x7f, 0xff, 0x01, 0xaa, 0x55, 0x00, 0x10])
        .unwrap();
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(1, SveSize::D, e, 0x3000 + u64::from(e) * 2);
    }
    s.set_xr(2, 1);
    s.set_pred(0, PReg::ALL);
    step_word(&mut s, &mut m, 0xc402_c020 | (2 << 16) | (1 << 5)).unwrap();
    for e in 0..lanes(SveSize::D) {
        let want = match e {
            0 => 0x7fu64,
            1 => 0x01u64,
            2 => 0x55u64,
            3 => 0x10u64,
            _ => 0,
        };
        assert_eq!(s.z_lane(0, SveSize::D, e), want, "ldnt1b lane {e}");
    }
    // STNT1W {Zt.S}, Pg, [Zn.S, Xm] writes only the low word of each S lane.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(1, SveSize::S, e, 0x4000 + u64::from(e) * 8);
        s.set_z_lane(0, SveSize::S, e, 0x1000_0000 + u64::from(e));
    }
    s.set_xr(2, 0);
    step_word(&mut s, &mut m, 0xe542_2020 | (2 << 16) | (1 << 5)).unwrap();
    for e in 0..lanes(SveSize::S) {
        let mut bytes = [0u8; 4];
        m.read(0x4000 + u64::from(e) * 8, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), 0x1000_0000 + e, "stnt1w {e}");
    }
}

/// Encode one of the unpredicated indexed integer multiply forms.
fn indexed_int_word(
    size: SveSize,
    index: u32,
    zm: u32,
    zdn: u32,
    zn: u32,
    opcode: (u32, u32, u32),
) -> u32 {
    let (top, bit11, bit10) = opcode;
    let base = 0x4400_0000 | (top << 12) | (bit11 << 11) | (bit10 << 10) | (zn << 5) | zdn;
    match size {
        SveSize::H => {
            base | (1 << 21) | (((index >> 2) & 1) << 22) | ((index & 3) << 19) | ((zm & 7) << 16)
        }
        SveSize::S => base | (1 << 23) | (1 << 21) | ((index & 3) << 19) | ((zm & 7) << 16),
        SveSize::D => {
            base | (1 << 23) | (1 << 22) | (1 << 21) | ((index & 1) << 20) | ((zm & 0xf) << 16)
        }
        SveSize::B => unreachable!(),
    }
}

/// Expected result of one indexed integer multiply lane.
fn describe_indexed_int(op: &str, size: SveSize, a: u64, b: u64, acc: u64) -> u64 {
    let bits = size.bits();
    let mask = lane_mask(size);
    let product = a.wrapping_mul(b) & mask;
    match op {
        "mul" => product,
        "mla" => acc.wrapping_add(product) & mask,
        "mls" => acc.wrapping_sub(product) & mask,
        "sqdmulh" => rox_sem::sve_dmulh(a, b, bits, false),
        "sqrdmulh" => rox_sem::sve_dmulh(a, b, bits, true),
        "sqrdmlah" | "sqrdmlsh" => {
            let n = signed_lane(a, size);
            let m = signed_lane(b, size);
            let addend = signed_lane(acc, size);
            let mut product = n * m;
            if op == "sqrdmlsh" {
                product = -product;
            }
            let (value, _) = sqrdml_reference(addend, product, bits);
            value & mask
        }
        other => panic!("unknown op {other}"),
    }
}

/// Reference SQRDMLAH/SQRDMLSH rounding and saturation at an arbitrary width.
fn sqrdml_reference(addend: i128, product: i128, bits: u32) -> (u64, bool) {
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    let exact = match product
        .checked_mul(2)
        .and_then(|p| (addend << bits).checked_add(p))
    {
        Some(value) => value,
        None => return (if product > 0 { max } else { min } as u64, true),
    };
    let rounded = match exact.checked_add(1i128 << (bits - 1)) {
        Some(value) => value,
        None => return (max as u64, true),
    };
    let shifted = rounded >> bits;
    if shifted < min {
        (min as u64, true)
    } else if shifted > max {
        (max as u64, true)
    } else {
        (
            (shifted as u64)
                & lane_mask(match bits {
                    8 => SveSize::B,
                    16 => SveSize::H,
                    32 => SveSize::S,
                    _ => SveSize::D,
                }),
            false,
        )
    }
}

#[test]
fn sve2_indexed_integer_multiply_family_covers_every_size_and_operation() {
    let mut s = new_state();
    let mut m = mem();
    let ops = [
        ("mul", (0xf, 1, 0)),
        ("mla", (0x0, 1, 0)),
        ("mls", (0x0, 1, 1)),
        ("sqdmulh", (0xf, 0, 0)),
        ("sqrdmulh", (0xf, 0, 1)),
        ("sqrdmlah", (0x1, 0, 0)),
        ("sqrdmlsh", (0x1, 0, 1)),
    ];
    for size in [SveSize::H, SveSize::S, SveSize::D] {
        let count = lanes(size);
        let max_index = (128 / size.bits()) - 1;
        for name in &ops {
            for index in 0..=max_index {
                let word = indexed_int_word(size, index, 2, 0, 1, name.1);
                for lane in 0..count {
                    let a = match size {
                        SveSize::H => 0x8000u64.wrapping_add(u64::from(lane) * 0x1111),
                        SveSize::S => 0x8000_0001u64.wrapping_add(u64::from(lane) * 0x0101_0101),
                        _ => 0x8000_0000_0000_0001u64.wrapping_add(u64::from(lane) * 0x1111_1111),
                    };
                    let b = match size {
                        SveSize::H => 0x7fffu64.wrapping_sub(u64::from(lane) * 0x0101),
                        SveSize::S => 0x7fff_fffeu64.wrapping_sub(u64::from(lane) * 0x0100_0001),
                        _ => 0x7fff_ffff_ffff_fffeu64.wrapping_sub(u64::from(lane) * 0x0101_0101),
                    };
                    let acc = match size {
                        SveSize::H => 0x1234u64.wrapping_add(u64::from(lane) * 0x0101),
                        SveSize::S => 0x1234_5678u64.wrapping_add(u64::from(lane) * 0x0101_0101),
                        _ => 0x0123_4567_89ab_cdefu64.wrapping_add(u64::from(lane) * 0x1111_1111),
                    };
                    s.set_z_lane(1, size, lane, a);
                    s.set_z_lane(2, size, lane, b);
                    s.set_z_lane(0, size, lane, acc);
                }
                step_word(&mut s, &mut m, word).unwrap();
                for lane in 0..count {
                    let segment = lane - lane % (128 / size.bits());
                    let selected = segment + index;
                    let a = s.z_lane(1, size, lane);
                    let b = s.z_lane(2, size, selected);
                    let acc = match size {
                        SveSize::H => 0x1234u64.wrapping_add(u64::from(lane) * 0x0101),
                        SveSize::S => 0x1234_5678u64.wrapping_add(u64::from(lane) * 0x0101_0101),
                        _ => 0x0123_4567_89ab_cdefu64.wrapping_add(u64::from(lane) * 0x1111_1111),
                    };
                    let want = describe_indexed_int(name.0, size, a, b, acc);
                    assert_eq!(
                        s.z_lane(0, size, lane),
                        want,
                        "{} {word:08x} lane {lane}",
                        name.0
                    );
                    assert_eq!(s.pc, PC + 4);
                }
                s.pc = PC;
            }
        }
    }
}

#[test]
fn sve2_sqrdcmlah_matches_the_rotation_pseudocode() {
    let mut s = new_state();
    let mut m = mem();
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let count = lanes(size);
        for e in 0..count {
            let a = match size {
                SveSize::B => 0x80u64.wrapping_add(u64::from(e) * 3),
                SveSize::H => 0x8001u64.wrapping_add(u64::from(e) * 0x101),
                SveSize::S => 0x8000_0001u64.wrapping_add(u64::from(e) * 0x0101_0101),
                SveSize::D => 0x0000_0000_0000_0101u64.wrapping_add(u64::from(e) * 0x0101),
            };
            let b = match size {
                SveSize::B => 0x7fu64.wrapping_sub(u64::from(e) * 2),
                SveSize::H => 0x7ffeu64.wrapping_sub(u64::from(e) * 0x101),
                SveSize::S => 0x7fff_fffeu64.wrapping_sub(u64::from(e) * 0x0101_0101),
                SveSize::D => 0x0000_0000_0000_007fu64.wrapping_sub(u64::from(e) * 2),
            };
            let acc = match size {
                SveSize::B => 0x11u64.wrapping_add(u64::from(e)),
                SveSize::H => 0x1234u64.wrapping_add(u64::from(e) * 0x101),
                SveSize::S => 0x1234_5678u64.wrapping_add(u64::from(e) * 0x0101_0101),
                SveSize::D => 0x0000_0000_0001_2345u64.wrapping_add(u64::from(e)),
            };
            s.set_z_lane(1, size, e, a);
            s.set_z_lane(2, size, e, b);
            s.set_z_lane(0, size, e, acc);
        }
        let original_acc: Vec<u64> = (0..count).map(|e| s.z_lane(0, size, e)).collect();
        for rotation in [0u32, 90, 180, 270] {
            let r = rotation / 90;
            let vector = 0x4400_3000 | (size.log2_bytes() << 22) | (2 << 16) | (r << 10) | (1 << 5);
            let mut indexed = 0;
            match size {
                SveSize::H => indexed = 0x44A0_7000 | (2 << 16) | (1 << 19) | (r << 10) | (1 << 5),
                SveSize::S => indexed = 0x44E0_7000 | (2 << 16) | (1 << 20) | (r << 10) | (1 << 5),
                _ => {}
            }
            for (word, index) in [(vector, None), (indexed, Some(1u32))] {
                if word == 0 {
                    continue;
                }
                for (e, &value) in original_acc.iter().enumerate() {
                    s.set_z_lane(0, size, e as u32, value);
                }
                step_word(&mut s, &mut m, word).unwrap();
                let sel_a = r & 1;
                let sel_b = sel_a ^ 1;
                let sub_r = (r & 1) != ((r >> 1) & 1);
                let sub_i = (r & 2) != 0;
                let pairs = count / 2;
                for pair in 0..pairs {
                    let segment = pair - pair % (128 / (2 * size.bits()));
                    let selected = match index {
                        Some(index) => segment + index,
                        None => pair,
                    };
                    let a = s.z_lane(1, size, 2 * pair + sel_a);
                    let b_r = s.z_lane(2, size, 2 * selected + sel_a);
                    let b_i = s.z_lane(2, size, 2 * selected + sel_b);
                    let acc_r = original_acc[(2 * pair) as usize];
                    let acc_i = original_acc[(2 * pair + 1) as usize];
                    let (want_r, sat_r) = sqrdcmlah_reference(size, a, b_r, acc_r, sub_r);
                    let (want_i, sat_i) = sqrdcmlah_reference(size, a, b_i, acc_i, sub_i);
                    assert_eq!(
                        s.z_lane(0, size, 2 * pair),
                        want_r,
                        "{word:08x} r pair {pair}"
                    );
                    assert_eq!(
                        s.z_lane(0, size, 2 * pair + 1),
                        want_i,
                        "{word:08x} i pair {pair}"
                    );
                    let _ = (sat_r, sat_i);
                }
            }
        }
    }
}

fn sqrdcmlah_reference(size: SveSize, a: u64, b: u64, acc: u64, sub: bool) -> (u64, bool) {
    let bits = size.bits();
    let a = signed_lane(a, size);
    let b = signed_lane(b, size);
    let acc = signed_lane(acc, size);
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    let product = (a * b) * 2;
    let sum = if sub {
        (acc << bits) - product
    } else {
        (acc << bits) + product
    };
    let rounded = (sum + (1i128 << (bits - 1))) >> bits;
    let clamped = rounded.clamp(min, max);
    (clamped as u64 & lane_mask(size), rounded != clamped)
}

#[test]
fn sve2_smmla_matrix_layout_and_signedness() {
    let mut s = new_state();
    let mut m = mem();
    let ops = [
        ("smmla", 0x4500_9800u32, false, false),
        ("usmmla", 0x4580_9800, true, false),
        ("ummla", 0x45c0_9800, true, true),
    ];
    for (name, base, first_unsigned, second_unsigned) in ops {
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(
                1,
                SveSize::B,
                e,
                (e as u64).wrapping_mul(37).wrapping_add(0x81),
            );
            s.set_z_lane(
                2,
                SveSize::B,
                e,
                (e as u64).wrapping_mul(53).wrapping_add(0x7f),
            );
        }
        for e in 0..lanes(SveSize::S) {
            s.set_z_lane(0, SveSize::S, e, 0x1000_0000u64.wrapping_add(u64::from(e)));
        }
        let word = base | (2 << 16) | (1 << 5);
        step_word(&mut s, &mut m, word).unwrap();
        for segment in 0..lanes(SveSize::B) / 16 {
            for row in 0..2u32 {
                for col in 0..2u32 {
                    let mut sum = 0i64;
                    for k in 0..8u32 {
                        let a = s.z_lane(1, SveSize::B, segment * 16 + row * 8 + k) as u8;
                        let b = s.z_lane(2, SveSize::B, segment * 16 + col * 8 + k) as u8;
                        let a = if first_unsigned {
                            i64::from(a)
                        } else {
                            i64::from(a as i8)
                        };
                        let b = if second_unsigned {
                            i64::from(b)
                        } else {
                            i64::from(b as i8)
                        };
                        sum += a * b;
                    }
                    let index = segment * 4 + row * 2 + col;
                    let acc = 0x1000_0000u64.wrapping_add(u64::from(index));
                    let want = (acc as u32).wrapping_add(sum as u32);
                    assert_eq!(
                        s.z_lane(0, SveSize::S, index),
                        u64::from(want),
                        "{name} {index}"
                    );
                }
            }
        }
        s.pc = PC;
    }
}

#[test]
fn sve2_sqrdcmlah_and_indexed_sqrdml_saturate_at_the_element_boundary() {
    let mut s = new_state();
    let mut m = mem();
    // SQRDCMLAH .D with INT64_MIN * INT64_MIN: the doubled product is 2^127, which
    // cannot be represented in the 128-bit intermediate, so the add form saturates to the
    // signed maximum and the subtract form to the signed minimum.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(1, SveSize::D, e, 0x8000_0000_0000_0000);
        s.set_z_lane(2, SveSize::D, e, 0x8000_0000_0000_0000);
        s.set_z_lane(0, SveSize::D, e, 0);
    }
    // SQRDCMLAH z0.d, z1.d, z2.d, #0 (vector, size 11, rot 00).
    step_word(&mut s, &mut m, 0x44C2_3020).unwrap();
    for e in 0..lanes(SveSize::D) {
        assert_eq!(
            s.z_lane(0, SveSize::D, e),
            0x7fff_ffff_ffff_ffff,
            "add lane {e}"
        );
    }
    assert_eq!(s.fpsr & (1 << 27), 0, "SQRDCMLAH does not set QC");
    // SQRDCMLAH z0.d, z1.d, z2.d, #180: both components subtract.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(1, SveSize::D, e, 0x8000_0000_0000_0000);
        s.set_z_lane(2, SveSize::D, e, 0x8000_0000_0000_0000);
        s.set_z_lane(0, SveSize::D, e, 0);
    }
    step_word(&mut s, &mut m, 0x44C2_3820).unwrap();
    for e in 0..lanes(SveSize::D) {
        assert_eq!(
            s.z_lane(0, SveSize::D, e),
            0x8000_0000_0000_0000,
            "sub lane {e}"
        );
    }
    // SQRDMLAH z0.d, z1.d, z2.d[1]: the same doubled product saturates the high half.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(1, SveSize::D, e, 0x8000_0000_0000_0000);
        s.set_z_lane(2, SveSize::D, e, 0x8000_0000_0000_0000);
        s.set_z_lane(0, SveSize::D, e, 0);
    }
    step_word(&mut s, &mut m, 0x44E2_1020).unwrap();
    for e in 0..lanes(SveSize::D) {
        assert_eq!(
            s.z_lane(0, SveSize::D, e),
            0x7fff_ffff_ffff_ffff,
            "sqrdmlah lane {e}"
        );
    }
}

#[test]
fn sve2_ssubltb_and_unsigned_abs_accumulate_follow_their_operand_halves() {
    let mut s = new_state();
    let mut m = mem();
    // SSUBLTB z0.s, z1.h, z2.h: top half of the first source minus bottom of the second.
    for e in 0..lanes(SveSize::H) {
        s.set_z_lane(
            1,
            SveSize::H,
            e,
            0x8000u64.wrapping_add(u64::from(e) * 0x101),
        );
        s.set_z_lane(
            2,
            SveSize::H,
            e,
            0x4000u64.wrapping_sub(u64::from(e) * 0x101),
        );
    }
    step_word(&mut s, &mut m, 0x4582_8c20).unwrap();
    for e in 0..lanes(SveSize::S) {
        let a = signed_lane(s.z_lane(1, SveSize::H, 2 * e + 1), SveSize::H);
        let b = signed_lane(s.z_lane(2, SveSize::H, 2 * e), SveSize::H);
        let want = ((a - b) as u64) & 0xffff_ffff;
        assert_eq!(s.z_lane(0, SveSize::S, e), want, "ssubltb lane {e}");
    }
    // UABALB/UABALT accumulate the unsigned absolute byte difference into halfwords.
    for (word, top) in [(0x4542_c820u32, false), (0x4542_cc20, true)] {
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(
                1,
                SveSize::B,
                e,
                (e as u64).wrapping_mul(37).wrapping_add(0x80),
            );
            s.set_z_lane(
                2,
                SveSize::B,
                e,
                (e as u64).wrapping_mul(53).wrapping_add(0x20),
            );
        }
        for e in 0..lanes(SveSize::H) {
            s.set_z_lane(0, SveSize::H, e, 0x1000u64.wrapping_add(u64::from(e)));
        }
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::H) {
            let index = if top { 2 * e + 1 } else { 2 * e };
            let a = s.z_lane(1, SveSize::B, index) & 0xff;
            let b = s.z_lane(2, SveSize::B, index) & 0xff;
            let want = 0x1000u64.wrapping_add(u64::from(e)) + a.abs_diff(b);
            assert_eq!(
                s.z_lane(0, SveSize::H, e),
                want,
                "uabal {word:08x} lane {e}"
            );
        }
    }
}
/// Opcode bases for FEAT_FAMINMAX with the size field and registers cleared, so `fp2` can
/// add the element size: FAMAX is operation code 14 and FAMIN 15 of the predicated FP group.
const FP_ABSMAX: u32 = 0x650E_8000;
const FP_ABSMIN: u32 = 0x650F_8000;

/// Build a DUPQ word: the five-bit i1:tsz field encodes the one-hot element size and the
/// in-segment element index above it.
fn dupq_word(size: SveSize, zd: u32, zn: u32, index: u32) -> u32 {
    let shift = size.log2_bytes() + 1;
    let field = (index << shift) | (1 << size.log2_bytes());
    0x0520_2400 | (field << 16) | (zn << 5) | zd
}

/// Build an EXTQ word.
fn extq_word(zdn: u32, zm: u32, imm: u32) -> u32 {
    0x0560_2400 | (imm << 16) | (zm << 5) | zdn
}

/// Build a ZIPQ1/ZIPQ2/UZPQ1/UZPQ2 word; the selector is the two-bit 11:10 field.
fn quad_permute_word(size: SveSize, zd: u32, zn: u32, zm: u32, selector: u32) -> u32 {
    0x4400_E000 | (size.log2_bytes() << 22) | (zm << 16) | (selector << 10) | (zn << 5) | zd
}

#[test]
fn sve_fp_abs_minmax_compares_magnitudes() {
    let mut s = new_state();
    let mut m = mem();
    // First four lanes active, the rest must merge (keep the old destination).
    fp_pred(&mut s, 0, SveSize::S, 4);
    for e in 4..lanes(SveSize::S) {
        s.set_z_lane(2, SveSize::S, e, f32b(7.0));
    }
    // lane 0: -3 vs 2 -> 3 wins for FAMAX, 2 for FAMIN.
    // lane 1: -0 vs +0 -> +0 either way (the result sign is always clear).
    // lane 2: -inf vs 1 -> +inf / 1.
    // lane 3: -1.5 vs 1.5 -> the second operand's absolute value on an exact tie.
    s.set_z_lane(2, SveSize::S, 0, f32b(-3.0));
    s.set_z_lane(3, SveSize::S, 0, f32b(2.0));
    s.set_z_lane(2, SveSize::S, 1, f32b(-0.0));
    s.set_z_lane(3, SveSize::S, 1, f32b(0.0));
    s.set_z_lane(2, SveSize::S, 2, f32b(f32::NEG_INFINITY));
    s.set_z_lane(3, SveSize::S, 2, f32b(1.0));
    s.set_z_lane(2, SveSize::S, 3, f32b(-1.5));
    s.set_z_lane(3, SveSize::S, 3, f32b(1.5));
    s.fpsr = 0;

    step_word(&mut s, &mut m, fp2(FP_ABSMAX, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 3.0);
    assert_eq!(s.z_lane(2, SveSize::S, 1), f32b(0.0));
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 2)), f32::INFINITY);
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 3)), 1.5);
    for e in 4..lanes(SveSize::S) {
        assert_eq!(s.z_lane(2, SveSize::S, e), f32b(7.0), "inactive lane {e}");
    }
    assert_eq!(s.fpsr, 0, "FAMAX raises nothing for finite operands");

    s.set_z_lane(2, SveSize::S, 0, f32b(-3.0));
    s.set_z_lane(3, SveSize::S, 0, f32b(2.0));
    step_word(&mut s, &mut m, fp2(FP_ABSMIN, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(f32v(s.z_lane(2, SveSize::S, 0)), 2.0);

    // NaN rules: a quiet NaN propagates unchanged (payload and sign) without raising, a
    // signalling NaN is quieted and raises IOC, and FPCR.DN replaces either with the
    // positive default NaN.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(3, SveSize::S, e, f32b(1.0));
    }
    s.fpsr = 0;
    s.set_z_lane(2, SveSize::S, 0, 0xffc0_0001);
    step_word(&mut s, &mut m, fp2(FP_ABSMAX, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 0), 0xffc0_0001, "quiet NaN payload");
    assert_eq!(s.fpsr, 0, "quiet NaN does not raise");

    s.fpsr = 0;
    s.set_z_lane(2, SveSize::S, 0, 0x7f80_0001);
    step_word(&mut s, &mut m, fp2(FP_ABSMAX, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 0), 0x7fc0_0001, "sNaN quieted");
    assert_eq!(s.fpsr & 1, 1, "sNaN raises IOC");

    s.fpsr = 0;
    s.fpcr |= 1 << 25;
    s.set_z_lane(2, SveSize::S, 0, 0x7f80_0001);
    step_word(&mut s, &mut m, fp2(FP_ABSMAX, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(
        s.z_lane(2, SveSize::S, 0),
        0x7fc0_0000,
        "FPCR.DN default NaN"
    );
    assert_eq!(s.fpsr & 1, 1, "sNaN still raises IOC under DN");
    s.fpcr &= !(1 << 25);

    // Denormals are never flushed and never raise IDC, whatever FPCR.FZ says.
    s.fpcr |= 1 << 24;
    fp_pred(&mut s, 0, SveSize::S, 1);
    s.fpsr = 0;
    s.set_z_lane(2, SveSize::S, 0, 1);
    s.set_z_lane(3, SveSize::S, 0, f32b(2.0));
    step_word(&mut s, &mut m, fp2(FP_ABSMIN, SveSize::S, 2, 0, 3)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::S, 0), 1, "subnormal operand kept");
    assert_eq!(s.fpsr, 0, "no IDC from FPAbsMin");
    s.fpcr &= !(1 << 24);

    // The same selection at H and D.
    fp_pred(&mut s, 0, SveSize::H, 1);
    s.set_z_lane(2, SveSize::H, 0, 0xc200);
    s.set_z_lane(3, SveSize::H, 0, 0x4000);
    step_word(&mut s, &mut m, fp2(FP_ABSMAX, SveSize::H, 2, 0, 3)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::H, 0), 0x4200, "FAMAX .H magnitude");

    fp_pred(&mut s, 0, SveSize::D, 1);
    s.set_z_lane(2, SveSize::D, 0, f64b(-5.0));
    s.set_z_lane(3, SveSize::D, 0, f64b(4.0));
    step_word(&mut s, &mut m, fp2(FP_ABSMAX, SveSize::D, 2, 0, 3)).unwrap();
    assert_eq!(f64v(s.z_lane(2, SveSize::D, 0)), 5.0);
    step_word(&mut s, &mut m, fp2(FP_ABSMIN, SveSize::D, 2, 0, 3)).unwrap();
    assert_eq!(f64v(s.z_lane(2, SveSize::D, 0)), 4.0);
}

#[test]
fn sve2p1_quad_permutes_are_segment_local() {
    let mut s = new_state();
    let mut m = mem();
    // DUPQ .B index 3 broadcasts byte 3 of each 128-bit segment.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, 0x10 + u64::from(e));
    }
    step_word(&mut s, &mut m, dupq_word(SveSize::B, 0, 1, 3)).unwrap();
    for e in 0..lanes(SveSize::B) {
        let segment = e / 16;
        assert_eq!(
            s.z_lane(0, SveSize::B, e),
            0x10 + u64::from(segment * 16 + 3),
            "dupq lane {e}"
        );
    }
    assert_eq!(s.z_lane(0, SveSize::B, 32), 0, "lane past the VL untouched");

    // DUPQ .D index 1: each segment is two doublewords, so both lanes take element 1.
    for e in 0..lanes(SveSize::D) {
        s.set_z_lane(1, SveSize::D, e, 0x1000 + u64::from(e));
    }
    step_word(&mut s, &mut m, dupq_word(SveSize::D, 0, 1, 1)).unwrap();
    for e in 0..lanes(SveSize::D) {
        assert_eq!(
            s.z_lane(0, SveSize::D, e),
            0x1000 + u64::from((e / 2) * 2 + 1)
        );
    }

    // EXTQ walks the 32-byte pair of segments and zero-fills past it.
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(5, SveSize::B, e, 0x50 + u64::from(e));
        s.set_z_lane(6, SveSize::B, e, 0x60 + u64::from(e));
    }
    let expect = |imm: u32, e: u32| -> u64 {
        let segment = e / 16;
        let position = imm + e % 16;
        if position < 16 {
            0x50 + u64::from(segment * 16 + position)
        } else if position < 32 {
            0x60 + u64::from(segment * 16 + position - 16)
        } else {
            0
        }
    };
    for imm in [0u32, 1, 2, 7, 15] {
        for e in 0..lanes(SveSize::B) {
            s.set_z_lane(5, SveSize::B, e, 0x50 + u64::from(e));
        }
        let word = extq_word(5, 6, imm);
        step_word(&mut s, &mut m, word).unwrap();
        for e in 0..lanes(SveSize::B) {
            assert_eq!(
                s.z_lane(5, SveSize::B, e),
                expect(imm, e),
                "extq #{imm} lane {e}"
            );
        }
        assert_eq!(s.z_lane(5, SveSize::B, 32), 0, "extq past VL");
    }

    // ZIPQ/UZPQ with .S: four elements per segment, so segment 1 starts at element 4 and
    // must not see segment 0 at all (the byte-granular ZIP1 would).
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(1, SveSize::S, e, 10 + u64::from(e));
        s.set_z_lane(2, SveSize::S, e, 100 + u64::from(e));
    }
    let cases: [(u32, [u64; 8]); 4] = [
        (0, [10, 100, 11, 101, 14, 104, 15, 105]),
        (1, [12, 102, 13, 103, 16, 106, 17, 107]),
        (2, [10, 12, 100, 102, 14, 16, 104, 106]),
        (3, [11, 13, 101, 103, 15, 17, 105, 107]),
    ];
    for (selector, want) in cases {
        let word = quad_permute_word(SveSize::S, 0, 1, 2, selector);
        step_word(&mut s, &mut m, word).unwrap();
        for (e, value) in want.iter().enumerate() {
            assert_eq!(
                s.z_lane(0, SveSize::S, e as u32),
                *value,
                "quad permute {selector} lane {e}"
            );
        }
        assert_eq!(s.z_lane(0, SveSize::S, 8), 0, "segment permute past VL");
    }
}

#[test]
fn sve2p1_quad_ops_track_every_vector_length() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        let segments = vl / 128;
        let bytes = vl / 8;

        // DUPQ .B index 5.
        for e in 0..bytes {
            s.set_z_lane(1, SveSize::B, e, u64::from(e) & 0xff);
        }
        step_word(&mut s, &mut m, dupq_word(SveSize::B, 0, 1, 5)).unwrap();
        for e in 0..bytes {
            assert_eq!(
                s.z_lane(0, SveSize::B, e),
                u64::from(e / 16 * 16 + 5),
                "dupq VL {vl} lane {e}"
            );
        }
        if vl < 2048 {
            assert_eq!(s.z_lane(0, SveSize::B, bytes), 0, "dupq VL {vl} tail");
        }

        // EXTQ #1: the first byte of each segment's second source lands at the segment top.
        for e in 0..bytes {
            s.set_z_lane(5, SveSize::B, e, (0x80u64 + u64::from(e)) & 0xff);
            s.set_z_lane(6, SveSize::B, e, (0x40u64 + u64::from(e)) & 0xff);
        }
        step_word(&mut s, &mut m, extq_word(5, 6, 1)).unwrap();
        for e in 0..bytes {
            let segment = e / 16;
            let offset = e % 16;
            let want = if offset < 15 {
                0x80 + u64::from(segment * 16 + offset + 1)
            } else {
                0x40 + u64::from(segment * 16)
            };
            assert_eq!(
                s.z_lane(5, SveSize::B, e),
                want & 0xff,
                "extq VL {vl} lane {e}"
            );
        }

        // ZIPQ1 .S: segment-local interleave of the two low pairs.
        let per_segment = 4u32;
        for e in 0..segments * per_segment {
            s.set_z_lane(1, SveSize::S, e, 10 + u64::from(e));
            s.set_z_lane(2, SveSize::S, e, 100 + u64::from(e));
        }
        step_word(&mut s, &mut m, quad_permute_word(SveSize::S, 0, 1, 2, 0)).unwrap();
        for segment in 0..segments {
            let base = segment * per_segment;
            for pair in 0..per_segment / 2 {
                assert_eq!(
                    s.z_lane(0, SveSize::S, base + 2 * pair),
                    10 + u64::from(base + pair),
                    "zipq1 VL {vl} segment {segment}"
                );
                assert_eq!(
                    s.z_lane(0, SveSize::S, base + 2 * pair + 1),
                    100 + u64::from(base + pair),
                    "zipq1 VL {vl} segment {segment}"
                );
            }
        }
        if vl < 2048 {
            assert_eq!(s.z_lane(0, SveSize::S, segments * per_segment), 0);
        }
    }
}

/// Build a quadword integer reduction word for the tests below.
fn qreduce_word(op: u32, size: SveSize, vd: u32, pg: u32, zn: u32) -> u32 {
    0x0400_2000 | (size.log2_bytes() << 22) | (op << 16) | (pg << 10) | (zn << 5) | vd
}

/// Build a quadword floating-point reduction word.
fn fpqreduce_word(op: u32, size: SveSize, vd: u32, pg: u32, zn: u32) -> u32 {
    0x6400_A000 | (size.log2_bytes() << 22) | (op << 16) | (pg << 10) | (zn << 5) | vd
}

#[test]
fn sve2p1_quad_reductions_reduce_across_segments() {
    let mut s = new_state();
    let mut m = mem();
    // VL = 256: two 128-bit segments.
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(1, SveSize::S, e, 10 + u64::from(e));
    }
    fp_pred(&mut s, 0, SveSize::S, 8);

    // ADDQV .S: result[e] = seg0[e] + seg1[e].
    step_word(&mut s, &mut m, qreduce_word(0x05, SveSize::S, 0, 0, 1)).unwrap();
    assert_eq!(s.vr(0), 24 | (26 << 32) | (28u128 << 64) | (30u128 << 96));
    assert_eq!(s.z_lane(0, SveSize::S, 0), 24);
    assert_eq!(s.z_lane(0, SveSize::S, 3), 30);
    // The upper Z lanes past the 128-bit V destination are cleared.
    assert_eq!(s.z_lane(0, SveSize::S, 4), 0);

    // ANDQV .B with only lane 0 active in each segment: that byte is the AND, every other
    // destination byte takes the all-ones identity.
    let mut mask = PReg::ZERO;
    mask.set_bit(0, true);
    mask.set_bit(16, true);
    s.set_pred(0, mask);
    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, 0xd3 + u64::from(e));
    }
    step_word(&mut s, &mut m, qreduce_word(0x1E, SveSize::B, 2, 0, 1)).unwrap();
    assert_eq!(s.z_lane(2, SveSize::B, 0), (0xd3 & 0xe3));
    for e in 1..16 {
        assert_eq!(s.z_lane(2, SveSize::B, e), 0xff, "identity byte {e}");
    }

    // SMAXQV .S across two segments, then UMINQV .B.
    for (e, value) in [5u64, u64::MAX, 7, 2, 3, 4, u64::MAX - 5, 8]
        .iter()
        .enumerate()
    {
        s.set_z_lane(1, SveSize::S, e as u32, *value);
    }
    fp_pred(&mut s, 0, SveSize::S, 8);
    step_word(&mut s, &mut m, qreduce_word(0x0C, SveSize::S, 3, 0, 1)).unwrap();
    assert_eq!(s.z_lane(3, SveSize::S, 0), 5);
    assert_eq!(s.z_lane(3, SveSize::S, 1), 4);
    assert_eq!(s.z_lane(3, SveSize::S, 2), 7);
    assert_eq!(s.z_lane(3, SveSize::S, 3), 8);

    for e in 0..lanes(SveSize::B) {
        s.set_z_lane(1, SveSize::B, e, u64::from(e) + 1);
    }
    fp_pred(&mut s, 0, SveSize::B, 32);
    step_word(&mut s, &mut m, qreduce_word(0x0F, SveSize::B, 4, 0, 1)).unwrap();
    for e in 0..16 {
        assert_eq!(s.z_lane(4, SveSize::B, e), u64::from(e) + 1);
    }

    // Floating-point forms: FADDQV sums the segments, FMAXQV leaves -infinity for element
    // positions with no active lane, and FMAXNMQV returns the default NaN when everything
    // is inactive.
    for (e, value) in [1.5f32, 2.5, 3.5, 4.5].iter().enumerate() {
        s.set_z_lane(1, SveSize::S, e as u32, f32b(*value));
    }
    for (e, value) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
        s.set_z_lane(1, SveSize::S, 4 + e as u32, f32b(*value));
    }
    fp_pred(&mut s, 0, SveSize::S, 8);
    step_word(&mut s, &mut m, fpqreduce_word(0x10, SveSize::S, 5, 0, 1)).unwrap();
    assert_eq!(f32v(s.z_lane(5, SveSize::S, 0)), 11.5);
    assert_eq!(f32v(s.z_lane(5, SveSize::S, 3)), 44.5);

    let mut mask = PReg::ZERO;
    mask.set_bit(0, true);
    mask.set_bit(16, true);
    s.set_pred(0, mask);
    step_word(&mut s, &mut m, fpqreduce_word(0x16, SveSize::S, 5, 0, 1)).unwrap();
    assert_eq!(f32v(s.z_lane(5, SveSize::S, 0)), 10.0);
    for e in 1..4 {
        assert_eq!(f32v(s.z_lane(5, SveSize::S, e)), f32::NEG_INFINITY);
    }

    let mut empty = PReg::ZERO;
    empty.set_bit(0, true);
    s.set_pred(0, empty);
    for e in 0..lanes(SveSize::S) {
        s.set_z_lane(1, SveSize::S, e, f32b(1.0));
    }
    // Element 0 has one active lane, elements 1..3 none; FMAXNMQV therefore returns the
    // default NaN for the empty positions because the identity is the default NaN.
    step_word(&mut s, &mut m, fpqreduce_word(0x14, SveSize::S, 5, 0, 1)).unwrap();
    assert_eq!(f32v(s.z_lane(5, SveSize::S, 0)), 1.0);
    assert_eq!(s.z_lane(5, SveSize::S, 1), f32b(f32::NAN));
    assert!(f32v(s.z_lane(5, SveSize::S, 1)).is_nan());
}

#[test]
fn sve2p1_quad_reductions_track_every_vector_length() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        let segments = vl / 128;
        let bytes = vl / 8;
        for e in 0..bytes {
            s.set_z_lane(1, SveSize::B, e, u64::from(e) & 0xff);
        }
        fp_pred(&mut s, 0, SveSize::B, bytes);
        step_word(&mut s, &mut m, qreduce_word(0x05, SveSize::B, 0, 0, 1)).unwrap();
        for e in 0..16 {
            let want: u64 = (0..segments).map(|s| u64::from(s * 16 + e)).sum::<u64>() & 0xff;
            assert_eq!(s.z_lane(0, SveSize::B, e), want, "addqv VL {vl} byte {e}");
        }

        // FADDQV .H: every active lane is 1.0, so each result element is the segment count.
        for e in 0..(vl / 16) {
            s.set_z_lane(1, SveSize::H, e, 0x3c00);
        }
        fp_pred(&mut s, 0, SveSize::H, vl / 16);
        step_word(&mut s, &mut m, fpqreduce_word(0x10, SveSize::H, 2, 0, 1)).unwrap();
        // FP16 encoding of the segment count (a power of two): exponent field plus 1.0.
        let want = 0x3c00u64 + (u64::from(segments.trailing_zeros()) << 10);
        for e in 0..8 {
            assert_eq!(
                s.z_lane(2, SveSize::H, e),
                want,
                "faddqv VL {vl} halfword {e}"
            );
        }
    }
}

/// Build a SCLAMP/UCLAMP word.
fn clamp_word(size: SveSize, zdn: u32, zn: u32, zm: u32, unsigned: bool) -> u32 {
    0x4400_C000
        | (size.log2_bytes() << 22)
        | (zm << 16)
        | (u32::from(unsigned) << 10)
        | (zn << 5)
        | zdn
}

/// Build a FCLAMP word.
fn fp_clamp_word(size: SveSize, zdn: u32, zn: u32, zm: u32) -> u32 {
    0x6420_2400 | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | zdn
}

/// Build a REVD word.
fn revd_word(zd: u32, pg: u32, zn: u32) -> u32 {
    0x052E_8000 | (pg << 10) | (zn << 5) | zd
}

/// Build an SQCVTN/UQCVTN/SQCVTUN word; the encoded source is the even first register.
fn cvtn_word(zd: u32, zn: u32, op: u32) -> u32 {
    0x4531_4000 | (op << 10) | ((zn / 2) << 6) | zd
}

/// Build a TBLQ/TBXQ word.
fn tblq_word(size: SveSize, zd: u32, zn: u32, zm: u32, merge: bool) -> u32 {
    let base = if merge { 0x0520_3400 } else { 0x4400_F800 };
    base | (size.log2_bytes() << 22) | (zm << 16) | (zn << 5) | zd
}

/// Build a PSEL word.
fn psel_word(size: SveSize, imm: u32, rv: u32, pn: u32, pm: u32, pd: u32) -> u32 {
    let (i1, tszh, tszl) = match size {
        SveSize::B => ((imm >> 3) & 1, (imm >> 2) & 1, ((imm & 3) << 1) | 1),
        SveSize::H => ((imm >> 2) & 1, (imm >> 1) & 1, ((imm & 1) << 2) | 2),
        SveSize::S => ((imm >> 1) & 1, imm & 1, 4),
        SveSize::D => (imm & 1, 1, 0),
    };
    0x2520_4000
        | (i1 << 23)
        | (tszh << 22)
        | (tszl << 18)
        | (rv << 16)
        | (pn << 10)
        | (pm << 5)
        | pd
}

/// Build a BFMLSLB/T vector or indexed word.
fn bfmlsl_word(zda: u32, zn: u32, zm: u32, top: bool, index: Option<u32>) -> u32 {
    match index {
        Some(index) => {
            0x64E0_6000
                | (((index >> 1) & 1) << 19)
                | (zm << 16)
                | ((index & 1) << 11)
                | (u32::from(top) << 10)
                | (zn << 5)
                | zda
        }
        None => 0x64E0_A000 | (zm << 16) | (u32::from(top) << 10) | (zn << 5) | zda,
    }
}

/// Build a PMOV vector-to-predicate or predicate-to-vector word.
fn pmov_word(size: SveSize, index: u32, to_vector: bool, zd_or_pd: u32, zn_or_pn: u32) -> u32 {
    let (base, index_field) = match size {
        SveSize::B => (0x052A_3800, 0),
        SveSize::H => (0x052C_3800, index << 17),
        SveSize::S => (0x0568_3800, index << 17),
        SveSize::D => (0x05A8_3800, (index >> 2) << 22 | (index & 3) << 17),
    };
    base | index_field | (u32::from(to_vector) << 16) | (zn_or_pn << 5) | zd_or_pd
}

/// Build a PEXT word.
fn pext_word(size: SveSize, count: u32, imm: u32, pd: u32, pn: u32) -> u32 {
    let base = if count == 1 {
        0x2520_7010 | (imm << 8)
    } else {
        0x2520_7410 | (imm << 8)
    };
    base | (size.log2_bytes() << 22) | ((pn - 8) << 5) | pd
}

#[test]
fn sve2p1_pmov_moves_bit_planes() {
    let mut s = new_state();
    let mut m = mem();
    // PMOV z0[1], p0.h: element e of the predicate becomes bit 16 + e.
    let mut p0 = PReg::ZERO;
    for e in [0u32, 1, 2, 15] {
        p0.set_bit(e * 2, true);
    }
    s.set_pred(0, p0);
    step_word(&mut s, &mut m, pmov_word(SveSize::H, 1, true, 0, 0)).unwrap();
    assert_eq!(s.zr(0).words[0], 0x8007_0000);
    assert_eq!(s.zr(0).words[1], 0, "upper plane untouched when merging");

    // PMOV p0.h, z1[1]: the inverse plane extraction.
    let mut z1 = ZReg::ZERO;
    z1.words[0] = (1 << 16) | (1 << 18);
    s.set_zr(1, z1);
    step_word(&mut s, &mut m, pmov_word(SveSize::H, 1, false, 0, 1)).unwrap();
    assert_eq!(s.pred(0).low_u32(), (1 << 0) | (1 << 4));

    // PMOV z2, p1.b and PMOV p1.b, z2 cover the whole byte lane.
    let mut p1 = PReg::ZERO;
    for e in [0u32, 3, 31] {
        p1.set_bit(e, true);
    }
    s.set_pred(1, p1);
    step_word(&mut s, &mut m, pmov_word(SveSize::B, 0, true, 2, 1)).unwrap();
    assert_eq!(s.zr(2).words[0] & 0xf, 0b1001);
    assert_eq!((s.zr(2).words[0] >> 31) & 1, 1);
    let mut z2 = ZReg::ZERO;
    z2.words[0] = (1 << 0) | (1 << 3) | (1 << 31);
    s.set_zr(2, z2);
    step_word(&mut s, &mut m, pmov_word(SveSize::B, 0, false, 0, 2)).unwrap();
    assert_eq!(s.pred(0).low_u32(), (1 << 0) | (1 << 3) | (1 << 31));
}

#[test]
fn sve2p1_pext_extracts_counter_portions() {
    let mut s = new_state();
    let mut m = mem();
    // Four active H elements: png = (count << 2) | 2 (H element size, no invert).
    s.set_pred(8, PReg::from_u32((4 << 2) | 2));
    step_word(&mut s, &mut m, pext_word(SveSize::H, 1, 0, 0, 8)).unwrap();
    assert_eq!(s.pred(0).low_u32(), 0b0101_0101, "four halfword lanes");

    // Twenty active H elements span both destination predicates of the pair form.
    s.set_pred(8, PReg::from_u32((20 << 2) | 2));
    step_word(&mut s, &mut m, pext_word(SveSize::H, 2, 0, 0, 8)).unwrap();
    assert_eq!(s.pred(0).low_u32(), 0x5555_5555, "first predicate full");
    assert_eq!(s.pred(1).low_u32(), 0b0101_0101, "four lanes in the second");
    assert_eq!(s.pred(1).words[1..], [0, 0, 0]);

    // The invert bit complements the prefix.
    s.set_pred(8, PReg::from_u32((4 << 2) | 2 | 0x8000));
    step_word(&mut s, &mut m, pext_word(SveSize::H, 1, 0, 2, 8)).unwrap();
    assert_eq!(s.pred(2).low_u32(), 0x5555_5500, "complemented prefix");
}

/// Build a PTRUE (predicate-as-counter) word.
fn ptrue_counter_word(size: SveSize, pd: u32) -> u32 {
    0x2520_7810 | (size.log2_bytes() << 22) | (pd - 8)
}

/// Build a CNTP (predicate-as-counter) word.
fn cntp_counter_word(size: SveSize, rd: u32, pn: u32, width_log2: u32) -> u32 {
    0x2520_8200 | (size.log2_bytes() << 22) | ((width_log2 - 1) << 10) | (pn << 5) | rd
}

/// Build a WHILE predicate-pair word.
fn while_pair_word(
    size: SveSize,
    pd: u32,
    rn: u32,
    rm: u32,
    unsigned: bool,
    or_equal: bool,
    less: bool,
) -> u32 {
    let eq = if less { or_equal } else { !or_equal };
    0x2520_5010
        | (size.log2_bytes() << 22)
        | (rm << 16)
        | (u32::from(unsigned) << 11)
        | (u32::from(less) << 10)
        | (rn << 5)
        | ((pd / 2) << 1)
        | u32::from(eq)
}

/// Build a WHILE predicate-as-counter word.
#[allow(clippy::too_many_arguments)]
fn while_counter_word(
    size: SveSize,
    pd: u32,
    rn: u32,
    rm: u32,
    unsigned: bool,
    or_equal: bool,
    less: bool,
    width_log2: u32,
) -> u32 {
    let eq = if less { or_equal } else { !or_equal };
    let base = if width_log2 == 1 {
        0x2520_4010
    } else {
        0x2520_6010
    };
    base | (size.log2_bytes() << 22)
        | (rm << 16)
        | (u32::from(unsigned) << 11)
        | (u32::from(less) << 10)
        | (rn << 5)
        | (u32::from(eq) << 3)
        | (pd - 8)
}

#[test]
fn sve2p1_ptrue_cntp_and_while_counters() {
    let mut s = new_state();
    let mut m = mem();

    step_word(&mut s, &mut m, ptrue_counter_word(SveSize::H, 8)).unwrap();
    assert_eq!(s.pred(8).low_u32(), 0x8002, "canonical true H");
    step_word(&mut s, &mut m, ptrue_counter_word(SveSize::D, 15)).unwrap();
    assert_eq!(s.pred(15).low_u32(), 0x8008, "canonical true D");

    // CNTP over 2*VL with a four-element H counter.
    s.set_pred(8, PReg::from_u32((4 << 2) | 2));
    step_word(&mut s, &mut m, cntp_counter_word(SveSize::H, 0, 8, 1)).unwrap();
    assert_eq!(s.xr(0), 4);
    // Invert complements the count within 2*VL / 2 = 32 H elements.
    s.set_pred(8, PReg::from_u32((4 << 2) | 2 | 0x8000));
    step_word(&mut s, &mut m, cntp_counter_word(SveSize::H, 1, 8, 1)).unwrap();
    assert_eq!(s.xr(1), 28);
    // vlx4 doubles the available element range.
    step_word(&mut s, &mut m, cntp_counter_word(SveSize::H, 2, 8, 2)).unwrap();
    assert_eq!(s.xr(2), 60);

    // WHILELT pn8.b, x0=0, x1=10 over vlx2: ten leading true elements.
    s.set_xr(0, 0);
    s.set_xr(1, 10);
    step_word(
        &mut s,
        &mut m,
        while_counter_word(SveSize::B, 8, 0, 1, false, false, true, 1),
    )
    .unwrap();
    assert_eq!(s.pred(8).low_u32(), 21, "count 10 encodes as (10<<1)|1");
    let f = s.nzcv();
    assert_eq!((f.n(), f.z(), f.c(), f.v()), (true, false, true, false));

    // WHILELE adds the equal element.
    step_word(
        &mut s,
        &mut m,
        while_counter_word(SveSize::B, 8, 0, 1, false, true, true, 1),
    )
    .unwrap();
    assert_eq!(s.pred(8).low_u32(), 23, "count 11");

    // WHILEGT with x0=64, x1=10 leaves a 54-element suffix.
    s.set_xr(0, 64);
    step_word(
        &mut s,
        &mut m,
        while_counter_word(SveSize::B, 8, 0, 1, false, false, false, 1),
    )
    .unwrap();
    assert_eq!(s.pred(8).low_u32(), 0x8015);
    let f = s.nzcv();
    assert_eq!((f.n(), f.z(), f.c(), f.v()), (false, false, false, false));

    // Predicate pair: WHILELT over 64 B elements with a count of 40.
    s.set_xr(0, 0);
    s.set_xr(1, 40);
    step_word(
        &mut s,
        &mut m,
        while_pair_word(SveSize::B, 0, 0, 1, false, false, true),
    )
    .unwrap();
    assert_eq!(s.pred(0), PReg::from_u32(0xffff_ffff));
    assert_eq!(s.pred(1).low_u32(), 0xff);

    // WHILEGT count 40 fills the second predicate and the end of the first.
    s.set_xr(0, 80);
    step_word(
        &mut s,
        &mut m,
        while_pair_word(SveSize::B, 14, 0, 1, false, false, false),
    )
    .unwrap();
    assert_eq!(s.pred(15), PReg::from_u32(0xffff_ffff));
    assert_eq!(s.pred(14).low_u32(), 0xff00_0000);
}

#[test]
fn sve2p1_quad_structure_loads_and_stores() {
    let mut s = new_state();
    let mut m = mem();
    // VL = 256: two 128-bit elements, four 16-byte lanes for LD2Q/ST2Q.
    let mut z0 = ZReg::ZERO;
    let mut z1 = ZReg::ZERO;
    for e in 0..2u32 {
        z0.words[(e * 2) as usize] = 0x1000 + u64::from(e);
        z0.words[(e * 2 + 1) as usize] = 0x2000 + u64::from(e);
        z1.words[(e * 2) as usize] = 0x3000 + u64::from(e);
        z1.words[(e * 2 + 1) as usize] = 0x4000 + u64::from(e);
    }
    s.set_zr(0, z0);
    s.set_zr(1, z1);
    s.set_pred(0, PReg::ALL);
    s.set_xr(0, DATA);

    step_word(&mut s, &mut m, 0xe440_0000).unwrap();
    // The memory layout is lane-major and register-minor.
    let word = |offset: u64| m.read_u64(DATA + offset).unwrap();
    assert_eq!(word(0), 0x1000);
    assert_eq!(word(8), 0x2000);
    assert_eq!(word(16), 0x3000);
    assert_eq!(word(24), 0x4000);
    assert_eq!(word(32), 0x1001);
    assert_eq!(word(48), 0x3001);

    // Clear the registers and reload.
    s.set_zr(0, ZReg::ZERO);
    s.set_zr(1, ZReg::ZERO);
    step_word(&mut s, &mut m, 0xa490_e000).unwrap();
    assert_eq!(s.zr(0).words[..4], [0x1000, 0x2000, 0x1001, 0x2001]);
    assert_eq!(s.zr(1).words[..4], [0x3000, 0x4000, 0x3001, 0x4001]);

    // Inactive elements are zeroed by the load.
    let mut p0 = PReg::ZERO;
    p0.set_bit(0, true);
    s.set_pred(0, p0);
    s.set_zr(0, ZReg::ZERO);
    s.set_zr(1, ZReg::ZERO);
    step_word(&mut s, &mut m, 0xa490_e000).unwrap();
    assert_eq!(s.zr(0).words[0], 0x1000);
    assert_eq!(s.zr(0).words[2], 0, "second lane inactive");
    assert_eq!(s.zr(1).words[2], 0, "second lane inactive");

    // Scalar offset form: [x0, x1, lsl #4].
    s.set_pred(0, PReg::ALL);
    s.set_xr(1, 2);
    step_word(&mut s, &mut m, 0xa4a1_8000).unwrap();
    assert_eq!(s.zr(0).words[0], 0x1001, "offset by two 16-byte lanes");
    assert_eq!(s.zr(1).words[0], 0x3001);
}

#[test]
fn sve2p1_consecutive_register_ld1_st1() {
    let mut s = new_state();
    let mut m = mem();
    // VL = 2048: 256 byte lanes per register, two registers.
    s.set_vl_bits(2048).unwrap();
    for e in 0..256 {
        s.set_z_lane(0, SveSize::B, e, e as u64);
        s.set_z_lane(1, SveSize::B, e, 0x80 + e as u64);
    }
    // Predicate-as-counter for 300 active B elements: (300 << 1) | 1.
    s.set_pred(8, PReg::from_u32((300 << 1) | 1));
    s.set_xr(0, DATA);
    step_word(&mut s, &mut m, 0xa060_0000).unwrap();
    assert_eq!(m.read_u8(DATA).unwrap(), 0);
    assert_eq!(m.read_u8(DATA + 255).unwrap(), 255);
    assert_eq!(m.read_u8(DATA + 256).unwrap(), 0x80);
    assert_eq!(m.read_u8(DATA + 299).unwrap(), 0x80 + 43);
    assert_eq!(m.read_u8(DATA + 300).unwrap(), 0, "inactive tail untouched");

    for e in 0..256 {
        s.set_z_lane(0, SveSize::B, e, 0);
        s.set_z_lane(1, SveSize::B, e, 0);
    }
    step_word(&mut s, &mut m, 0xa040_0000).unwrap();
    for e in 0..256 {
        assert_eq!(s.z_lane(0, SveSize::B, e), e as u64);
    }
    for e in 0..44 {
        assert_eq!(s.z_lane(1, SveSize::B, e), 0x80 + e as u64);
    }
    assert_eq!(s.z_lane(1, SveSize::B, 44), 0, "inactive load lane zeroed");
}

#[test]
fn sve2p1_two_way_dot_products() {
    let mut s = new_state();
    let mut m = mem();
    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, 10);
        s.set_z_lane(1, SveSize::H, 2 * e, u64::from(2 * e + 1));
        s.set_z_lane(1, SveSize::H, 2 * e + 1, u64::from(2 * e + 2));
        s.set_z_lane(2, SveSize::H, 2 * e, u64::from(10 * e + 1));
        s.set_z_lane(2, SveSize::H, 2 * e + 1, u64::from(10 * e + 2));
    }
    step_word(&mut s, &mut m, 0x4402_c820).unwrap();
    // lane 0: 10 + 1*1 + 2*2 = 15.
    assert_eq!(s.z_lane(0, SveSize::S, 0), 15);
    // lane 1: 10 + 3*11 + 4*12 = 91.
    assert_eq!(s.z_lane(0, SveSize::S, 1), 10 + 3 * 11 + 4 * 12);

    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, 0);
    }
    step_word(&mut s, &mut m, 0x4402_cc20).unwrap();
    assert_eq!(s.z_lane(0, SveSize::S, 0), 1 + 4);

    // Indexed group 1: halves 2 and 3 of each 128-bit segment.
    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, 0);
    }
    step_word(&mut s, &mut m, 0x448a_c820).unwrap();
    assert_eq!(s.z_lane(0, SveSize::S, 0), 3 * 11 + 4 * 12);
    assert_eq!(s.z_lane(0, SveSize::S, 4), 11 * 51 + 12 * 52);
}

#[test]
fn sve2p1_q_element_and_gather_forms() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(0, DATA);
    s.set_pred(0, PReg::ALL);

    // LD1W .Q zero-extends each 32-bit memory value into its 128-bit lane.
    for i in 0..2u64 {
        m.write_u32(DATA + i * 16, 0x1111_1111 * (i as u32 + 1))
            .unwrap();
    }
    step_word(&mut s, &mut m, 0xa510_2000).unwrap();
    assert_eq!(s.zr(0).words[0], 0x1111_1111);
    assert_eq!(s.zr(0).words[1], 0);
    assert_eq!(s.zr(0).words[2], 0x2222_2222);
    assert_eq!(s.zr(0).words[3], 0);

    // ST1W .Q writes back only the low 32 bits of each lane.
    let mut stored = s.zr(0);
    stored.words[0] = 0xaaaa_bbbb_cccc_dddd;
    s.set_zr(0, stored);
    step_word(&mut s, &mut m, 0xe500_e000).unwrap();
    assert_eq!(m.read_u32(DATA).unwrap(), 0xcccc_dddd);
    assert_eq!(m.read_u32(DATA + 4).unwrap(), 0, "upper half untouched");

    // LD1D .Q zero-extends 64-bit values.
    m.write_u64(DATA, 0x0123_4567_89ab_cdef).unwrap();
    step_word(&mut s, &mut m, 0xa590_2000).unwrap();
    assert_eq!(s.zr(0).words[0], 0x0123_4567_89ab_cdef);
    assert_eq!(s.zr(0).words[1], 0);

    // LD1Q/ST1Q gather from the vector of addresses in Zn.D plus Xm.
    let base0 = DATA + 0x100;
    let base1 = DATA + 0x140;
    let mut addresses = ZReg::ZERO;
    addresses.words[0] = base0;
    addresses.words[1] = base1;
    s.set_zr(0, addresses);
    s.set_xr(1, 0);
    let mut payload = ZReg::ZERO;
    payload.words[0] = 0x1111_2222_3333_4444;
    payload.words[1] = 0x5555_6666_7777_8888;
    payload.words[2] = 0x9999_aaaa_bbbb_cccc;
    payload.words[3] = 0xdddd_eeee_ffff_0000;
    s.set_zr(2, payload);
    step_word(&mut s, &mut m, 0xe421_2002).unwrap();
    assert_eq!(m.read_u64(base0).unwrap(), 0x1111_2222_3333_4444);
    assert_eq!(m.read_u64(base0 + 8).unwrap(), 0x5555_6666_7777_8888);
    assert_eq!(m.read_u64(base1).unwrap(), 0x9999_aaaa_bbbb_cccc);
    assert_eq!(m.read_u64(base1 + 8).unwrap(), 0xdddd_eeee_ffff_0000);

    s.set_zr(3, ZReg::ZERO);
    step_word(&mut s, &mut m, 0xc401_a003).unwrap();
    assert_eq!(s.zr(3).words[..4], payload.words[..4]);
}

#[test]
fn sve2p1_pair_narrowing_shifts() {
    let mut s = new_state();
    let mut m = mem();
    // SQRSHRN #1: (value + 1) >> 1, then signed saturation.
    let low = [1u64, 0xffff_ffff, 32767, 0x8000_0000];
    let high = [0xffff_ffff, 2, 0xffff_8000, 0x7fff_ffff];
    for e in 0..4 {
        s.set_z_lane(0, SveSize::S, e, low[e as usize]);
        s.set_z_lane(1, SveSize::S, e, high[e as usize]);
    }
    step_word(&mut s, &mut m, 0x45bf_2800).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 1);
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0, "-1 rounds to 0");
    assert_eq!(s.z_lane(0, SveSize::H, 2), 0, "-1 rounds to 0");
    assert_eq!(s.z_lane(0, SveSize::H, 3), 1);
    assert_eq!(s.z_lane(0, SveSize::H, 4), 16384);
    assert_eq!(s.z_lane(0, SveSize::H, 5), 0xc000);
    assert_eq!(s.z_lane(0, SveSize::H, 6), 0x8000);
    assert_eq!(s.z_lane(0, SveSize::H, 7), 32767);

    // UQRSHRN #16 treats the source as unsigned and saturates.
    s.set_z_lane(0, SveSize::S, 0, 0x0001_0000);
    s.set_z_lane(1, SveSize::S, 0, 0xffff_ffff);
    step_word(&mut s, &mut m, 0x45b0_3800).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 1);
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0xffff);

    // SQRSHRUN #16 clamps negative values to zero.
    s.set_z_lane(0, SveSize::S, 0, 0xffff_0000);
    s.set_z_lane(1, SveSize::S, 0, 0x0001_0000);
    step_word(&mut s, &mut m, 0x45b0_0800).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0);
    assert_eq!(s.z_lane(0, SveSize::H, 1), 1);
}

#[test]
fn sve2p1_clamp_and_revd() {
    let mut s = new_state();
    let mut m = mem();
    // SCLAMP .B: clamp z0 between z1 (5) and z2 (8).
    for e in 0..8 {
        s.set_z_lane(0, SveSize::B, e, [0, 10, 0xfb, 100, 5, 6, 7, 8][e as usize]);
        s.set_z_lane(1, SveSize::B, e, 5);
        s.set_z_lane(2, SveSize::B, e, 8);
    }
    step_word(&mut s, &mut m, clamp_word(SveSize::B, 0, 1, 2, false)).unwrap();
    let got: Vec<u64> = (0..8).map(|e| s.z_lane(0, SveSize::B, e)).collect();
    assert_eq!(got, [5, 8, 5, 8, 5, 6, 7, 8]);

    // UCLAMP .H treats the same bit patterns as unsigned.
    s.set_z_lane(0, SveSize::H, 0, 0xffff);
    s.set_z_lane(1, SveSize::H, 0, 0x0100);
    s.set_z_lane(2, SveSize::H, 0, 0x0200);
    step_word(&mut s, &mut m, clamp_word(SveSize::H, 0, 1, 2, true)).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x0200);

    // FCLAMP .S: minnum(maxnum(Zn, Zd), Zm).
    for e in 0..4 {
        s.set_z_lane(
            0,
            SveSize::S,
            e,
            [f32b(-5.0), f32b(5.0), f32b(0.0), f32b(20.0)][e as usize],
        );
        s.set_z_lane(1, SveSize::S, e, f32b(0.0));
        s.set_z_lane(2, SveSize::S, e, f32b(10.0));
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, fp_clamp_word(SveSize::S, 0, 1, 2)).unwrap();
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 0)), 0.0);
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 1)), 5.0);
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 2)), 0.0);
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 3)), 10.0);

    // REVD .Q reverses the two doublewords of each 128-bit element.
    let mut z = ZReg::ZERO;
    z.words[0] = 1;
    z.words[1] = 2;
    z.words[2] = 3;
    z.words[3] = 4;
    s.set_zr(1, z);
    s.set_pred(0, PReg::ALL);
    step_word(&mut s, &mut m, revd_word(0, 0, 1)).unwrap();
    assert_eq!(s.zr(0).words[..4], [2, 1, 4, 3]);
}

#[test]
fn sve2p1_cvtn_interleaves_and_saturates() {
    let mut s = new_state();
    let mut m = mem();
    // VL = 256: eight 32-bit source lanes, sixteen 16-bit destination lanes.
    let low = [
        0u64,
        1,
        32767,
        32768,
        0xffff_8000,
        0x0001_0000,
        100,
        0xffff_ff9c,
    ];
    let high = [
        7u64,
        0xffff_fff9,
        32768,
        0xffff_7fff,
        0x0000_ffff,
        40,
        0xffff_ff00,
        5,
    ];
    for e in 0..8 {
        s.set_z_lane(2, SveSize::S, e, low[e as usize]);
        s.set_z_lane(3, SveSize::S, e, high[e as usize]);
    }
    step_word(&mut s, &mut m, cvtn_word(0, 2, 0)).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0);
    assert_eq!(s.z_lane(0, SveSize::H, 1), 7);
    assert_eq!(s.z_lane(0, SveSize::H, 2), 1);
    assert_eq!(s.z_lane(0, SveSize::H, 3), 0xfff9, "negative value");
    assert_eq!(s.z_lane(0, SveSize::H, 4), 32767);
    assert_eq!(s.z_lane(0, SveSize::H, 5), 32767, "positive saturates");
    assert_eq!(s.z_lane(0, SveSize::H, 6), 32767);
    assert_eq!(s.z_lane(0, SveSize::H, 7), 0x8000, "positive saturates");
    assert_eq!(s.z_lane(0, SveSize::H, 8), 0x8000);
    assert_eq!(s.z_lane(0, SveSize::H, 9), 32767, "positive saturates");
    assert_eq!(s.z_lane(0, SveSize::H, 10), 32767, "positive saturates");
    assert_eq!(s.z_lane(0, SveSize::H, 11), 40);
    assert_eq!(s.z_lane(0, SveSize::H, 12), 100);
    assert_eq!(s.z_lane(0, SveSize::H, 13), 0xff00);
    assert_eq!(s.z_lane(0, SveSize::H, 14), 0xff9c);

    // SQCVTUN: signed input, unsigned output.
    step_word(&mut s, &mut m, cvtn_word(4, 2, 4)).unwrap();
    assert_eq!(s.z_lane(4, SveSize::H, 3), 0, "negative clamps to zero");
    assert_eq!(s.z_lane(4, SveSize::H, 5), 32768, "fits unsigned");
    assert_eq!(
        s.z_lane(4, SveSize::H, 10),
        0xffff,
        "large signed saturates"
    );
    assert_eq!(s.z_lane(4, SveSize::H, 13), 0, "negative clamps to zero");
}

#[test]
fn sve2p1_tblq_psel_and_bfmlsl() {
    let mut s = new_state();
    let mut m = mem();
    // Segment-local TBLQ .B. Each table segment holds 0x10 + byte index.
    for e in 0..32 {
        s.set_z_lane(1, SveSize::B, e, 0x10 + u64::from(e));
        let local = e % 16;
        s.set_z_lane(
            2,
            SveSize::B,
            e,
            if local == 3 { 16 } else { u64::from(local + 1) },
        );
    }
    step_word(&mut s, &mut m, tblq_word(SveSize::B, 0, 1, 2, false)).unwrap();
    assert_eq!(s.z_lane(0, SveSize::B, 0), 0x11);
    assert_eq!(s.z_lane(0, SveSize::B, 3), 0, "out-of-segment index zeroes");
    assert_eq!(s.z_lane(0, SveSize::B, 16), 0x21);
    assert_eq!(s.z_lane(0, SveSize::B, 19), 0, "second segment");

    // TBXQ leaves out-of-range lanes unchanged.
    for e in 0..32 {
        s.set_z_lane(4, SveSize::B, e, 0xaa);
    }
    step_word(&mut s, &mut m, tblq_word(SveSize::B, 4, 1, 2, true)).unwrap();
    assert_eq!(s.z_lane(4, SveSize::B, 0), 0x11);
    assert_eq!(s.z_lane(4, SveSize::B, 3), 0xaa);

    // PSEL: P1 is copied when element (X13 + 1) mod 8 is active in P2.
    s.set_pred(1, PReg::ALL);
    let mut p2 = PReg::ZERO;
    p2.set_bit(0, true);
    s.set_pred(2, p2);
    s.set_xr(13, 0);
    step_word(&mut s, &mut m, psel_word(SveSize::S, 1, 1, 1, 2, 0)).unwrap();
    assert_eq!(s.pred(0), PReg::ZERO, "index 1 is inactive");
    s.set_xr(13, 7);
    step_word(&mut s, &mut m, psel_word(SveSize::S, 1, 1, 1, 2, 0)).unwrap();
    assert_eq!(s.pred(0), PReg::from_u32(0xffff_ffff), "index 0 is active");

    // BFMLSLB .S: 10.0 - 1.0 * 2.0 = 8.0; BFMLSLT uses the odd source half.
    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, f32b(10.0));
        s.set_z_lane(1, SveSize::H, 2 * e, 0x3f80);
        s.set_z_lane(1, SveSize::H, 2 * e + 1, 0x4040);
        s.set_z_lane(2, SveSize::H, 2 * e, 0x4000);
        s.set_z_lane(2, SveSize::H, 2 * e + 1, 0x4000);
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, bfmlsl_word(0, 1, 2, false, None)).unwrap();
    for e in 0..8 {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 8.0, "bfmlslb lane {e}");
    }
    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, f32b(10.0));
    }
    step_word(&mut s, &mut m, bfmlsl_word(0, 1, 2, true, None)).unwrap();
    for e in 0..8 {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 4.0, "bfmlslt lane {e}");
    }

    // Indexed form: index 3 is segment-relative.
    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, f32b(10.0));
    }
    s.set_z_lane(2, SveSize::H, 3, 0x4000);
    s.set_z_lane(2, SveSize::H, 11, 0x4040);
    step_word(&mut s, &mut m, bfmlsl_word(0, 1, 2, false, Some(3))).unwrap();
    for e in 0..4 {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 8.0);
    }
    for e in 4..8 {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 7.0);
    }
}
#[test]
fn sve2p2_fp_round_int() {
    let mut s = new_state();
    let mut m = mem();
    let values = [
        1.5f32,
        -1.5,
        2.5,
        -2.5,
        2147483648.0,
        2147483520.0,
        f32::NAN,
        -0.0,
    ];
    for (e, value) in values.iter().enumerate() {
        s.set_z_lane(1, SveSize::S, e as u32, f32b(*value));
    }
    s.set_z_lane(0, SveSize::S, 12, f32b(99.0));
    fp_pred(&mut s, 0, SveSize::S, 8);
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6510_a020).unwrap();
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 0)), 1.0);
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 1)), -1.0);
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 2)), 2.0);
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 3)), -2.0);
    assert_eq!(
        s.z_lane(0, SveSize::S, 4),
        0xcf00_0000,
        "2^31 overflows i32"
    );
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 5)), 2147483520.0);
    assert_eq!(
        s.z_lane(0, SveSize::S, 6),
        0xcf00_0000,
        "NaN -> most negative"
    );
    assert_eq!(
        s.z_lane(0, SveSize::S, 7),
        0x8000_0000,
        "-0.0 keeps its sign"
    );
    assert_eq!(
        f32v(s.z_lane(0, SveSize::S, 12)),
        99.0,
        "merging leaves inactive lanes"
    );
    assert_ne!(s.fpsr & 1, 0, "invalid operation is raised");

    // FRINT32X uses FPCR.RMode; toward +inf rounds 1.5 up to 2.0.
    s.fpcr = 0x0040_0000;
    s.set_z_lane(1, SveSize::S, 0, f32b(1.5));
    s.set_z_lane(1, SveSize::S, 1, f32b(2.0));
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6511_a020).unwrap();
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 0)), 2.0);
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 1)), 2.0);
    assert_ne!(s.fpsr & 0x10, 0, "1.5 is inexact");
    s.fpcr = 0;

    // The zeroing class clears inactive lanes.
    s.set_pred(0, PReg::ZERO);
    s.set_z_lane(0, SveSize::S, 0, f32b(7.0));
    step_word(&mut s, &mut m, 0x641c_8020).unwrap();
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 0)), 0.0);

    // FRINT64Z on D elements.
    s.set_pred(0, PReg::ALL);
    for (e, value) in [1.5f64, -1.5, 9223372036854775808.0, f64::NAN]
        .iter()
        .enumerate()
    {
        s.set_z_lane(1, SveSize::D, e as u32, f64b(*value));
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6516_a020).unwrap();
    assert_eq!(f64v(s.z_lane(0, SveSize::D, 0)), 1.0);
    assert_eq!(f64v(s.z_lane(0, SveSize::D, 1)), -1.0);
    assert_eq!(s.z_lane(0, SveSize::D, 2), 0xc3e0_0000_0000_0000);
    assert_eq!(s.z_lane(0, SveSize::D, 3), 0xc3e0_0000_0000_0000);
    assert_ne!(s.fpsr & 1, 0);

    // FRINT64X from a single-precision element accepts values up to 2^63.
    s.set_z_lane(1, SveSize::S, 0, f32b(1099511627776.0));
    step_word(&mut s, &mut m, 0x6515_a020).unwrap();
    assert_eq!(f32v(s.z_lane(0, SveSize::S, 0)), 1099511627776.0);
}

#[test]
fn sve2p2_fp_round_int_tracks_every_vector_length() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        s.set_pred(0, PReg::ALL);
        for e in 0..vl / 32 {
            s.set_z_lane(1, SveSize::S, e, f32b(e as f32 + 0.75));
        }
        step_word(&mut s, &mut m, 0x6510_a020).unwrap();
        for e in 0..vl / 32 {
            assert_eq!(
                f32v(s.z_lane(0, SveSize::S, e)),
                e as f32,
                "VL {vl} lane {e}"
            );
        }
    }
}

#[test]
fn sve2p2_firstp_lastp_and_compact() {
    let mut s = new_state();
    let mut m = mem();
    let mut pg = PReg::ZERO;
    for e in [2u32, 5, 7] {
        pg.set_bit(e, true);
    }
    let mut pn = PReg::ZERO;
    for e in [1u32, 5, 6, 7] {
        pn.set_bit(e, true);
    }
    s.set_pred(0, pg);
    s.set_pred(1, pn);
    step_word(&mut s, &mut m, 0x2521_8020).unwrap();
    assert_eq!(s.xr(0), 5);
    step_word(&mut s, &mut m, 0x2522_8020).unwrap();
    assert_eq!(s.xr(0), 7);

    // No overlap gives -1.
    s.set_pred(1, PReg::ZERO);
    step_word(&mut s, &mut m, 0x2521_8020).unwrap();
    assert_eq!(s.xr(0), u64::MAX);

    // D elements: Pg bit 1 (byte 8) and Pn bit 2 (byte 16).
    let mut pg = PReg::ZERO;
    pg.set_bit(8, true);
    let mut pn = PReg::ZERO;
    pn.set_bit(16, true);
    s.set_pred(0, pg);
    s.set_pred(1, pn);
    step_word(&mut s, &mut m, 0x25e1_8020).unwrap();
    assert_eq!(s.xr(0), u64::MAX, "different active lanes");
    let mut pn = PReg::ZERO;
    pn.set_bit(8, true);
    s.set_pred(1, pn);
    step_word(&mut s, &mut m, 0x25e1_8020).unwrap();
    assert_eq!(s.xr(0), 1);

    // COMPACT .B packs every other active byte and zeroes the tail.
    s.set_pred(0, PReg::ZERO);
    for e in 0..16 {
        s.set_z_lane(1, SveSize::B, e, 0x40 + e as u64);
        if e % 2 == 0 {
            s.set_pred_bit(0, e, true);
        }
    }
    step_word(&mut s, &mut m, 0x0521_8020).unwrap();
    for e in 0..8 {
        assert_eq!(s.z_lane(0, SveSize::B, e), 0x40 + 2 * e as u64);
    }
    assert_eq!(s.z_lane(0, SveSize::B, 8), 0);

    // COMPACT .B at every VL.
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        s.set_pred(0, PReg::ZERO);
        for e in 0..vl / 8 {
            s.set_z_lane(1, SveSize::B, e, e as u64);
            if e % 2 == 0 {
                s.set_pred_bit(0, e, true);
            }
        }
        step_word(&mut s, &mut m, 0x0521_8020).unwrap();
        for e in 0..vl / 16 {
            assert_eq!(s.z_lane(0, SveSize::B, e), 2 * e as u64, "VL {vl} byte {e}");
        }
        assert_eq!(s.z_lane(0, SveSize::B, vl / 16), 0);
    }
}

#[test]
fn sve2p2_revd_zeroing_and_merging() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        let mut z = ZReg::ZERO;
        for i in 0..(vl / 64) as usize {
            z.words[i] = i as u64 + 1;
        }
        s.set_zr(1, z);
        s.set_zr(0, z);
        s.set_pred(0, PReg::ZERO);
        s.set_pred_bit(0, 0, true);
        step_word(&mut s, &mut m, 0x052e_a020).unwrap();
        assert_eq!(s.zr(0).words[0], 2, "VL {vl}");
        assert_eq!(s.zr(0).words[1], 1, "VL {vl}");
        for i in 2..(vl / 64) as usize {
            assert_eq!(s.zr(0).words[i], 0, "VL {vl} word {i} zeroed");
        }
        // The merging form keeps the untouched segments.
        s.set_zr(0, z);
        step_word(&mut s, &mut m, 0x052e_8020).unwrap();
        assert_eq!(s.zr(0).words[0], 2);
        assert_eq!(s.zr(0).words[1], 1);
        for i in 2..(vl / 64) as usize {
            assert_eq!(s.zr(0).words[i], i as u64 + 1);
        }
    }
}
fn z_bytes(s: &CpuState, reg: Reg, base: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = s.z_lane(reg, SveSize::B, base + i as u32) as u8;
    }
    out
}

#[test]
fn sve_aes2_polynomial_multiply_long() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        let count = vl / 64;
        for e in 0..count {
            s.set_z_lane(2, SveSize::D, e, (e * 3 + 1) as u64);
            s.set_z_lane(3, SveSize::D, e, (e * 5 + 7) as u64);
        }
        let first = s.zr(2);
        let second = s.zr(3);
        step_word(&mut s, &mut m, 0x4523_f840).unwrap();
        for e in 0..vl / 128 {
            let even = rox_sem::clmul64(
                first.lane(SveSize::D, 2 * e),
                second.lane(SveSize::D, 2 * e),
            );
            let odd = rox_sem::clmul64(
                first.lane(SveSize::D, 2 * e + 1),
                second.lane(SveSize::D, 2 * e + 1),
            );
            assert_eq!(s.zr(0).words[(2 * e) as usize], even as u64, "VL {vl}");
            assert_eq!(s.zr(0).words[(2 * e + 1) as usize], (even >> 64) as u64);
            assert_eq!(s.zr(1).words[(2 * e) as usize], odd as u64);
            assert_eq!(s.zr(1).words[(2 * e + 1) as usize], (odd >> 64) as u64);
        }

        // PMLAL XORs the products into the existing {Zd, Zd+1} pair.
        for e in 0..count {
            s.set_z_lane(4, SveSize::D, e, 0x00ff_00ff_00ff_00ff);
            s.set_z_lane(5, SveSize::D, e, 0x0f0f_0f0f_0f0f_0f0f);
        }
        let acc_lo = s.zr(4);
        let acc_hi = s.zr(5);
        step_word(&mut s, &mut m, 0x4523_fc44).unwrap();
        for e in 0..vl / 128 {
            let even = rox_sem::clmul64(
                first.lane(SveSize::D, 2 * e),
                second.lane(SveSize::D, 2 * e),
            );
            let odd = rox_sem::clmul64(
                first.lane(SveSize::D, 2 * e + 1),
                second.lane(SveSize::D, 2 * e + 1),
            );
            let at = (2 * e) as usize;
            assert_eq!(s.zr(4).words[at], acc_lo.words[at] ^ even as u64, "VL {vl}");
            assert_eq!(
                s.zr(4).words[at + 1],
                acc_lo.words[at + 1] ^ (even >> 64) as u64
            );
            assert_eq!(s.zr(5).words[at], acc_hi.words[at] ^ odd as u64);
            assert_eq!(
                s.zr(5).words[at + 1],
                acc_hi.words[at + 1] ^ (odd >> 64) as u64
            );
        }
    }
}

#[test]
fn sve_aes_and_aes2_rounds() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        let segments = vl / 128;
        for segment in 0..segments {
            for i in 0..16 {
                let at = segment * 16 + i;
                s.set_z_lane(0, SveSize::B, at, (at * 7 + 3) as u64);
                s.set_z_lane(1, SveSize::B, at, (at * 5 + 11) as u64);
            }
        }
        let src = s.zr(0);
        let key = s.zr(1);
        step_word(&mut s, &mut m, 0x4522_e020).unwrap();
        for segment in 0..segments {
            let expected = sem::aese(z_segment(src, segment), z_segment(key, segment));
            assert_eq!(
                z_bytes(&s, 0, segment * 16),
                expected,
                "AESE VL {vl} segment {segment}"
            );
        }

        // AESD is the inverse round; start from the original state again.
        s.set_zr(0, src);
        step_word(&mut s, &mut m, 0x4522_e420).unwrap();
        for segment in 0..segments {
            let expected = sem::aesd(z_segment(src, segment), z_segment(key, segment));
            assert_eq!(z_bytes(&s, 0, segment * 16), expected, "AESD VL {vl}");
        }
    }

    // Indexed two-register form: two vectors share the same indexed key. At VL 256 the
    // two-bit index is reduced modulo 2, so index 3 selects segment 1.
    let mut s = new_state();
    let mut m = mem();
    s.set_vl_bits(256).unwrap();
    for r in 0..2u32 {
        for i in 0..32 {
            s.set_z_lane(r as Reg, SveSize::B, i, (r * 31 + i * 3 + 1) as u64);
        }
    }
    for i in 0..32 {
        s.set_z_lane(2, SveSize::B, i, (i * 9 + 5) as u64);
    }
    let src0 = s.zr(0);
    let src1 = s.zr(1);
    let key = s.zr(2);
    step_word(&mut s, &mut m, 0x453a_e840).unwrap();
    for segment in 0..2u32 {
        let k = 1;
        assert_eq!(
            z_bytes(&s, 0, segment * 16),
            sem::aese(z_segment(src0, segment), z_segment(key, k)),
        );
        assert_eq!(
            z_bytes(&s, 1, segment * 16),
            sem::aese(z_segment(src1, segment), z_segment(key, k)),
        );
    }

    // Indexed four-register AESDIMC at VL 1024: each 512-bit portion restarts the key
    // index, so index 2 selects segments 2 and 6.
    let mut s = new_state();
    let mut m = mem();
    s.set_vl_bits(1024).unwrap();
    for r in 0..4u32 {
        for i in 0..128u32 {
            s.set_z_lane(r as Reg, SveSize::B, i, (r * 17 + i * 3 + 7) as u64);
        }
    }
    for i in 0..128u32 {
        s.set_z_lane(4, SveSize::B, i, (i * 11 + 2) as u64);
    }
    let src = [s.zr(0), s.zr(1), s.zr(2), s.zr(3)];
    let key = s.zr(4);
    // {z0-z3}, index 2, AESDIMC: base 0x4526_E800 + op/o2 = 11 + i2 = 2.
    step_word(&mut s, &mut m, 0x4537_ec80).unwrap();
    for segment in 0..8u32 {
        let k = segment - segment % 4 + 2;
        for (r, source) in src.iter().take(4).enumerate() {
            let expected = sem::aesimc(sem::aesd(z_segment(*source, segment), z_segment(key, k)));
            assert_eq!(
                z_bytes(&s, r as Reg, segment * 16),
                expected,
                "AESDIMC VL 1024 segment {segment} register {r}"
            );
        }
    }
}
#[test]
fn sve_bfmlal_adds_widened_products() {
    let mut s = new_state();
    let mut m = mem();
    // BF16 bit patterns: 1.0 = 0x3f80, 2.0 = 0x4000, 3.0 = 0x4040, 4.0 = 0x4080.
    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, f32b(10.0));
        s.set_z_lane(1, SveSize::H, 2 * e, 0x3f80);
        s.set_z_lane(1, SveSize::H, 2 * e + 1, 0x4040);
        s.set_z_lane(2, SveSize::H, 2 * e, 0x4000);
        s.set_z_lane(2, SveSize::H, 2 * e + 1, 0x4080);
    }
    step_word(&mut s, &mut m, 0x64e2_8020).unwrap();
    for e in 0..8 {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 12.0, "bottom lane {e}");
    }
    // The top form uses the odd half of each source pair.
    for e in 0..8 {
        s.set_z_lane(0, SveSize::S, e, f32b(10.0));
    }
    step_word(&mut s, &mut m, 0x64e2_8420).unwrap();
    for e in 0..8 {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 22.0, "top lane {e}");
    }

    // Indexed form at VL 512: index 2 selects H element 2 in each 128-bit segment.
    let mut s = new_state();
    let mut m = mem();
    s.set_vl_bits(512).unwrap();
    for e in 0..16 {
        s.set_z_lane(0, SveSize::S, e, f32b(1.0));
    }
    for e in 0..32 {
        s.set_z_lane(1, SveSize::H, e, 0x3f80);
    }
    for segment in 0..4u32 {
        s.set_z_lane(2, SveSize::H, 8 * segment + 1, 0x4000);
    }
    step_word(&mut s, &mut m, 0x64e2_4820).unwrap();
    for e in 0..16 {
        assert_eq!(f32v(s.z_lane(0, SveSize::S, e)), 3.0, "indexed lane {e}");
    }
}

#[test]
fn sve_fp8_up_and_down_converts() {
    let mut s = new_state();
    let mut m = mem();
    // F1CVT: the low byte of each H element is E5M2.
    let up = [0x3cu8, 0x38, 0x40, 0x7c, 0x7e, 0x7d, 0x01, 0x03];
    for (e, byte) in up.iter().enumerate() {
        s.set_z_lane(1, SveSize::B, 2 * e as u32, u64::from(*byte));
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6508_3020).unwrap();
    let expected = [
        0x3c00u64, 0x3800, 0x4000, 0x7c00, 0x7e00, 0x7e00, 0x0100, 0x0300,
    ];
    for (e, value) in expected.iter().enumerate() {
        assert_eq!(s.z_lane(0, SveSize::H, e as u32), *value, "f1cvt lane {e}");
    }
    assert_ne!(s.fpsr & 1, 0, "the signaling NaN raises IOC");

    // BF1CVT uses the same bytes and produces BFloat16.
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6508_3820).unwrap();
    let expected = [
        0x3f80u64, 0x3f00, 0x4000, 0x7f80, 0x7fc0, 0x7fc0, 0x3780, 0x3840,
    ];
    for (e, value) in expected.iter().enumerate() {
        assert_eq!(s.z_lane(0, SveSize::H, e as u32), *value, "bf1cvt lane {e}");
    }

    // FCVTN narrows two H sources into interleaved bytes.
    let low = [
        0x3c00u16, 0x3800, 0x4000, 0x7b00, 0x7c00, 0x7e00, 0x0080, 0x00c0,
    ];
    let high = [
        0xbc00u16, 0x3e80, 0x7bff, 0x0000, 0xfc00, 0x7c01, 0x3c80, 0x00c0,
    ];
    for (e, value) in low.iter().enumerate() {
        s.set_z_lane(2, SveSize::H, e as u32, u64::from(*value));
        s.set_z_lane(3, SveSize::H, e as u32, u64::from(high[e]));
    }
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x650a_3040).unwrap();
    let expect_low = [0x3cu64, 0x38, 0x40, 0x7b, 0x7c, 0x7e, 0x00, 0x01];
    let expect_high = [0xbcu64, 0x3e, 0x7c, 0x00, 0xfc, 0x7e, 0x3c, 0x01];
    for e in 0..8 {
        assert_eq!(s.z_lane(0, SveSize::B, 2 * e as u32), expect_low[e]);
        assert_eq!(s.z_lane(0, SveSize::B, 2 * e as u32 + 1), expect_high[e]);
    }
    assert_ne!(s.fpsr & 1, 0);
    assert_ne!(s.fpsr & 4, 0, "65504 overflows to infinity");

    // BFCVTN narrows two BF16 sources.
    for e in 0..8 {
        s.set_z_lane(2, SveSize::H, e, 0x3f80);
        s.set_z_lane(3, SveSize::H, e, 0x4000);
    }
    step_word(&mut s, &mut m, 0x650a_3840).unwrap();
    for e in 0..8 {
        assert_eq!(s.z_lane(0, SveSize::B, 2 * e), 0x3c);
        assert_eq!(s.z_lane(0, SveSize::B, 2 * e + 1), 0x40);
    }

    // FCVTNT writes bytes 4e+1 and 4e+3 and leaves the even bytes alone.
    for byte in 0..32 {
        s.set_z_lane(0, SveSize::B, byte, 0xaa);
    }
    for e in 0..8 {
        s.set_z_lane(2, SveSize::S, e, f32b(1.0));
        s.set_z_lane(3, SveSize::S, e, f32b(2.0));
    }
    step_word(&mut s, &mut m, 0x650a_3c40).unwrap();
    for e in 0..8u32 {
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e + 1), 0x3c);
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e + 3), 0x40);
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e), 0xaa);
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e + 2), 0xaa);
    }
}

#[test]
fn sve_fp8_dot_tracks_every_vector_length() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        for e in 0..vl / 16 {
            s.set_z_lane(0, SveSize::H, e, 0x3c00);
            s.set_z_lane(1, SveSize::H, e, 0x403c);
            s.set_z_lane(2, SveSize::H, e, 0x3840);
        }
        step_word(&mut s, &mut m, 0x6422_8420).unwrap();
        for e in 0..vl / 16 {
            assert_eq!(s.z_lane(0, SveSize::H, e), 0x4400, "VL {vl} lane {e}");
        }
    }

    // Indexed form: index 3 selects H element 3 of every 128-bit segment.
    let mut s = new_state();
    let mut m = mem();
    s.set_vl_bits(512).unwrap();
    for e in 0..32 {
        s.set_z_lane(0, SveSize::H, e, 0x3c00);
        s.set_z_lane(1, SveSize::H, e, 0x403c);
        s.set_z_lane(2, SveSize::H, e, 0x0000);
    }
    for segment in 0..4u32 {
        s.set_z_lane(2, SveSize::H, 8 * segment + 3, 0x3840);
    }
    step_word(&mut s, &mut m, 0x642a_4c20).unwrap();
    for e in 0..32 {
        assert_eq!(s.z_lane(0, SveSize::H, e), 0x4400, "indexed lane {e}");
    }
}

/// Source patterns that cover the sign/zero/ones boundaries of every element width.
fn unary_patterns(size: SveSize) -> std::vec::Vec<u64> {
    let mask = lane_mask(size);
    std::vec![
        0,
        1,
        mask,
        mask ^ 1,
        1 << (size.bits() - 1),
        (1 << (size.bits() - 1)) | 1,
        0x5555_5555_5555_5555 & mask,
        0xaaaa_aaaa_aaaa_aaaa & mask,
        0x1234_5678_9abc_def0 & mask,
        0x0f0f_0f0f_0f0f_0f0f & mask,
    ]
}

#[test]
fn sve_cls_clz_cnot_not_rbit_semantics() {
    for vl in ALL_VLS {
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let cases = [
                (0x0418_A000, "cls"),
                (0x0419_A000, "clz"),
                (0x041B_A000, "cnot"),
                (0x041E_A000, "not"),
                (0x0527_8000, "rbit"),
            ];
            for (base, name) in cases {
                let mut s = new_state();
                let mut m = mem();
                s.set_vl_bits(vl).unwrap();
                for i in 0..vl / 8 {
                    s.set_pred_bit(0, i, true);
                }
                let patterns = unary_patterns(size);
                for e in 0..vl / size.bits() {
                    s.set_z_lane(9, size, e, patterns[e as usize % patterns.len()]);
                }
                let word = base | (size.log2_bytes() << 22) | (9 << 5) | 5;
                step_word(&mut s, &mut m, word).unwrap();
                for e in 0..vl / size.bits() {
                    let raw = s.z_lane(9, size, e) & lane_mask(size);
                    let width = size.bits();
                    let expected = match name {
                        "cls" => {
                            let folded = if raw >> (width - 1) != 0 {
                                !raw & lane_mask(size)
                            } else {
                                raw
                            };
                            let leading = if folded == 0 {
                                width
                            } else {
                                (folded << (64 - width)).leading_zeros()
                            };
                            u64::from(leading - 1)
                        }
                        "clz" => {
                            if raw == 0 {
                                u64::from(width)
                            } else {
                                u64::from((raw << (64 - width)).leading_zeros())
                            }
                        }
                        "cnot" | "not" => !raw & lane_mask(size),
                        _ => (raw.reverse_bits() >> (64 - width)) & lane_mask(size),
                    };
                    assert_eq!(
                        s.z_lane(5, size, e) & lane_mask(size),
                        expected,
                        "{name} {size:?} VL {vl} lane {e}"
                    );
                }
            }
        }
    }
}

/// Every FEAT_SVE2p2 zeroing form must agree with its merging sibling on the active
/// elements and clear exactly the inactive ones.
#[test]
fn sve2p2_integer_unary_zeroing_matches_merging() {
    // (merging word, zeroing word, element size)
    let cases: [(u32, u32, SveSize); 20] = [
        (0x0496_A125, 0x0486_A125, SveSize::S),
        (0x0497_A125, 0x0487_A125, SveSize::S),
        (0x0498_A125, 0x0488_A125, SveSize::S),
        (0x0499_A125, 0x0489_A125, SveSize::S),
        (0x049B_A125, 0x048B_A125, SveSize::S),
        (0x049E_A125, 0x048E_A125, SveSize::S),
        (0x049A_A125, 0x048A_A125, SveSize::S),
        (0x4488_A125, 0x448A_A125, SveSize::S),
        (0x4489_A125, 0x448B_A125, SveSize::S),
        (0x4480_A125, 0x4482_A125, SveSize::S),
        (0x4481_A125, 0x4483_A125, SveSize::S),
        (0x0564_8125, 0x0564_A125, SveSize::H),
        (0x05A4_8125, 0x05A4_A125, SveSize::S),
        (0x05E4_8125, 0x05E4_A125, SveSize::D),
        (0x05A5_8125, 0x05A5_A125, SveSize::S),
        (0x05E5_8125, 0x05E5_A125, SveSize::D),
        (0x05E6_8125, 0x05E6_A125, SveSize::D),
        (0x0527_8125, 0x0527_A125, SveSize::B),
        (0x05A7_8125, 0x05A7_A125, SveSize::S),
        (0x05E7_8125, 0x05E7_A125, SveSize::D),
    ];
    for vl in ALL_VLS {
        for (merging_word, zeroing_word, size) in cases {
            let mut s = new_state();
            let mut m = mem();
            s.set_vl_bits(vl).unwrap();
            s.set_pred(0, PReg::ZERO);
            let patterns = unary_patterns(size);
            for e in 0..vl / size.bits() {
                s.set_z_lane(9, size, e, patterns[e as usize % patterns.len()]);
                if e % 2 == 0 {
                    s.set_pred_bit(0, e * size.bytes(), true);
                }
                s.set_z_lane(5, size, e, 0xdead_0000_0000_0000 ^ u64::from(e));
            }
            let sentinel = s.zr(5);
            step_word(&mut s, &mut m, merging_word).unwrap();
            let merged = s.zr(5);
            s.set_zr(5, sentinel);
            step_word(&mut s, &mut m, zeroing_word).unwrap();
            let zeroed = s.zr(5);
            for e in 0..vl / size.bits() {
                let active = e % 2 == 0;
                if active {
                    assert_eq!(
                        zeroed.lane(size, e),
                        merged.lane(size, e),
                        "VL {vl} {size:?} lane {e} active word {merging_word:08x}"
                    );
                } else {
                    assert_eq!(
                        zeroed.lane(size, e),
                        0,
                        "VL {vl} {size:?} lane {e} inactive"
                    );
                    assert_eq!(
                        merged.lane(size, e),
                        sentinel.lane(size, e),
                        "VL {vl} {size:?} lane {e} merged"
                    );
                }
            }
        }
    }
}

/// The FEAT_SVE2p2 floating-point zeroing forms must agree with their merging siblings
/// when every lane is active, and clear the whole destination when none is.
#[test]
fn sve2p2_fp_unary_zeroing_forms() {
    let cases: [(u32, u32, SveSize); 29] = [
        (0x049C_A125, 0x048C_A125, SveSize::S), // FABS
        (0x049D_A125, 0x048D_A125, SveSize::S), // FNEG
        (0x6580_A125, 0x6498_8125, SveSize::S), // FRINTN
        (0x6581_A125, 0x6498_A125, SveSize::S), // FRINTP
        (0x6582_A125, 0x6498_C125, SveSize::S), // FRINTM
        (0x6583_A125, 0x6498_E125, SveSize::S), // FRINTZ
        (0x6584_A125, 0x6499_8125, SveSize::S), // FRINTA
        (0x6586_A125, 0x6499_C125, SveSize::S), // FRINTX
        (0x6587_A125, 0x6499_E125, SveSize::S), // FRINTI
        (0x6588_A125, 0x649A_8125, SveSize::S), // FCVT H <- S
        (0x6589_A125, 0x649A_A125, SveSize::S), // FCVT S <- H
        (0x65C8_A125, 0x64DA_8125, SveSize::D), // FCVT H <- D
        (0x65C9_A125, 0x64DA_A125, SveSize::D), // FCVT D <- H
        (0x65CA_A125, 0x64DA_C125, SveSize::D), // FCVT S <- D
        (0x65CB_A125, 0x64DA_E125, SveSize::D), // FCVT D <- S
        (0x6552_A125, 0x645C_C125, SveSize::H), // SCVTF H <- H
        (0x6554_A125, 0x645D_8125, SveSize::H), // SCVTF H <- S
        (0x6594_A125, 0x649D_8125, SveSize::S), // SCVTF S <- S
        (0x65D0_A125, 0x64DC_8125, SveSize::D), // SCVTF D <- S
        (0x6556_A125, 0x645D_C125, SveSize::H), // SCVTF H <- D
        (0x65D4_A125, 0x64DD_8125, SveSize::S), // SCVTF S <- D
        (0x65D6_A125, 0x64DD_C125, SveSize::D), // SCVTF D <- D
        (0x6553_A125, 0x645C_E125, SveSize::H), // UCVTF H <- H
        (0x6555_A125, 0x645D_A125, SveSize::H), // UCVTF H <- S
        (0x6595_A125, 0x649D_A125, SveSize::S), // UCVTF S <- S
        (0x65D1_A125, 0x64DC_A125, SveSize::D), // UCVTF D <- S
        (0x6557_A125, 0x645D_E125, SveSize::H), // UCVTF H <- D
        (0x65D5_A125, 0x64DD_A125, SveSize::S), // UCVTF S <- D
        (0x65D7_A125, 0x64DD_E125, SveSize::D), // UCVTF D <- D
    ];
    for vl in ALL_VLS {
        for (merging_word, zeroing_word, size) in cases {
            let mut s = new_state();
            let mut m = mem();
            s.set_vl_bits(vl).unwrap();
            for i in 0..vl / 8 {
                s.set_pred_bit(0, i, true);
            }
            let patterns = unary_patterns(size);
            for e in 0..vl / size.bits() {
                s.set_z_lane(9, size, e, patterns[e as usize % patterns.len()]);
                s.set_z_lane(5, size, e, 0xdead_0000_0000_0000 ^ u64::from(e));
            }
            let sentinel = s.zr(5);
            step_word(&mut s, &mut m, merging_word).unwrap();
            let merged = s.zr(5);
            s.set_zr(5, sentinel);
            step_word(&mut s, &mut m, zeroing_word).unwrap();
            assert_eq!(s.zr(5), merged, "VL {vl} {size:?} {merging_word:08x}");

            // With no active lane the merging form is a no-op and the zeroing form
            // clears every bit of the destination.
            s.set_pred(0, PReg::ZERO);
            s.set_zr(5, sentinel);
            step_word(&mut s, &mut m, merging_word).unwrap();
            assert_eq!(s.zr(5), sentinel, "merge inactive {merging_word:08x}");
            s.set_zr(5, sentinel);
            step_word(&mut s, &mut m, zeroing_word).unwrap();
            assert_eq!(s.zr(5), ZReg::ZERO, "zero inactive {zeroing_word:08x}");
        }
    }
}

/// SCVTF/UCVTF read the source at the independently encoded width.
#[test]
fn sve_scvtf_ucvtf_cross_size_sources() {
    for vl in ALL_VLS {
        // SCVTF Zd.H, Pg/M, Zn.S: 0x6554_A020.
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        for i in 0..vl / 8 {
            s.set_pred_bit(0, i, true);
        }
        let inputs: [i32; 12] = [
            0,
            1,
            -1,
            2,
            -2,
            2048,
            2049,
            65504,
            65505,
            70000,
            -70000,
            i32::MIN,
        ];
        for e in 0..vl / 32 {
            s.set_z_lane(
                1,
                SveSize::S,
                e,
                u64::from(inputs[e as usize % inputs.len()] as u32),
            );
        }
        step_word(&mut s, &mut m, 0x6554_a020).unwrap();
        let expected: [u16; 12] = [
            0x0000, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x6800, 0x6800, 0x7bff, 0x7bff, 0x7c00, 0xfc00,
            0xfc00,
        ];
        // The architectural element is the 32-bit container, so the half result sits in
        // the low half of every 32-bit destination element (H lane 2 * e).
        for e in 0..vl / 32 {
            assert_eq!(
                s.z_lane(0, SveSize::H, 2 * e),
                u64::from(expected[e as usize % expected.len()]),
                "VL {vl} scvtf lane {e}"
            );
        }

        // UCVTF Zd.S, Pg/M, Zn.D: 0x65D5_A020.
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        for i in 0..vl / 8 {
            s.set_pred_bit(0, i, true);
        }
        let inputs: [u64; 6] = [0, 1, u64::MAX, 1 << 63, 0xffff_ffff, 0x8000_0000];
        for e in 0..vl / 64 {
            s.set_z_lane(1, SveSize::D, e, inputs[e as usize % inputs.len()]);
        }
        step_word(&mut s, &mut m, 0x65d5_a020).unwrap();
        // The 64-bit container holds one single-precision result in its low half.
        for e in 0..vl / 64 {
            let value = inputs[e as usize % inputs.len()];
            assert_eq!(
                s.z_lane(0, SveSize::S, 2 * e),
                u64::from((value as f32).to_bits()),
                "VL {vl} ucvtf lane {e}"
            );
        }
    }
}

/// FSCALE scales each active destination element by 2^Zm, clamps out-of-range scales and
/// rounds once; the 3000/5000 cases exercise the exponent clamp rather than a panic.
#[test]
fn sve_fscale_scales_every_vector_length() {
    let h_cases: [(u16, i64, u16); 6] = [
        (0x3c00, 1, 0x4000),
        (0x3c00, -1, 0x3800),
        (0x3c00, -24, 0x0001),
        (0x7bff, 1, 0x7c00),
        (0x3c00, 40, 0x7c00),
        (0x3c00, -40, 0x0000),
    ];
    let s_cases: [(u32, i64, u32); 9] = [
        (0x3f80_0000, 1, 0x4000_0000),
        (0x3f80_0000, -1, 0x3f00_0000),
        (0xc000_0000, 2, 0xc100_0000),
        (0x0000_0000, 5, 0x0000_0000),
        (0x7f80_0000, -3, 0x7f80_0000),
        (0x3f80_0000, 3000, 0x7f80_0000),
        (0x3f80_0000, -3000, 0x0000_0000),
        (0x3f80_0000, -149, 0x0000_0001),
        (0x7f7f_ffff, 1, 0x7f80_0000),
    ];
    let d_cases: [(u64, i64, u64); 7] = [
        (0x3ff0_0000_0000_0000, 1, 0x4000_0000_0000_0000),
        (0x3ff0_0000_0000_0000, -1, 0x3fe0_0000_0000_0000),
        (0xbff0_0000_0000_0000, 3, 0xc020_0000_0000_0000),
        (0x3ff0_0000_0000_0000, -1074, 0x0000_0000_0000_0001),
        (0x7fef_ffff_ffff_ffff, 1, 0x7ff0_0000_0000_0000),
        (0x3ff0_0000_0000_0000, 5000, 0x7ff0_0000_0000_0000),
        (0x3ff0_0000_0000_0000, -5000, 0x0000_0000_0000_0000),
    ];
    for vl in ALL_VLS {
        for size in [SveSize::H, SveSize::S, SveSize::D] {
            let mut s = new_state();
            let mut m = mem();
            s.set_vl_bits(vl).unwrap();
            for i in 0..vl / 8 {
                s.set_pred_bit(0, i, true);
            }
            let word = 0x6509_8000 | (size.log2_bytes() << 22) | (9 << 5) | 5;
            match size {
                SveSize::H => {
                    for e in 0..vl / 16 {
                        let (value, scale, _) = h_cases[e as usize % h_cases.len()];
                        s.set_z_lane(5, SveSize::H, e, u64::from(value));
                        s.set_z_lane(9, SveSize::H, e, scale as u64);
                    }
                    step_word(&mut s, &mut m, word).unwrap();
                    for e in 0..vl / 16 {
                        let (_, _, expected) = h_cases[e as usize % h_cases.len()];
                        assert_eq!(
                            s.z_lane(5, SveSize::H, e),
                            u64::from(expected),
                            "VL {vl} H lane {e}"
                        );
                    }
                }
                SveSize::S => {
                    for e in 0..vl / 32 {
                        let (value, scale, _) = s_cases[e as usize % s_cases.len()];
                        s.set_z_lane(5, SveSize::S, e, u64::from(value));
                        s.set_z_lane(9, SveSize::S, e, scale as u64);
                    }
                    step_word(&mut s, &mut m, word).unwrap();
                    for e in 0..vl / 32 {
                        let (_, _, expected) = s_cases[e as usize % s_cases.len()];
                        assert_eq!(
                            s.z_lane(5, SveSize::S, e),
                            u64::from(expected),
                            "VL {vl} S lane {e}"
                        );
                    }
                }
                _ => {
                    for e in 0..vl / 64 {
                        let (value, scale, _) = d_cases[e as usize % d_cases.len()];
                        s.set_z_lane(5, SveSize::D, e, value);
                        s.set_z_lane(9, SveSize::D, e, scale as u64);
                    }
                    step_word(&mut s, &mut m, word).unwrap();
                    for e in 0..vl / 64 {
                        let (_, _, expected) = d_cases[e as usize % d_cases.len()];
                        assert_eq!(s.z_lane(5, SveSize::D, e), expected, "VL {vl} D lane {e}");
                    }
                }
            }
        }
    }
}

#[test]
fn sve_fscale_nan_and_overflow_flags() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vl_bits(256).unwrap();
    for i in 0..32 {
        s.set_pred_bit(0, i, true);
    }
    s.set_z_lane(5, SveSize::S, 0, 0x7f80_0001); // signalling NaN
    s.set_z_lane(9, SveSize::S, 0, 1);
    s.set_z_lane(5, SveSize::S, 1, 0x7f7f_ffff); // max finite, overflows
    s.set_z_lane(9, SveSize::S, 1, 1);
    s.set_z_lane(5, SveSize::S, 2, 0x7fc0_0001); // quiet NaN payload
    s.set_z_lane(9, SveSize::S, 2, 1);
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6589_8125).unwrap();
    assert_eq!(s.z_lane(5, SveSize::S, 0), 0x7fc0_0001, "sNaN quieted");
    assert_eq!(
        s.z_lane(5, SveSize::S, 1),
        0x7f80_0000,
        "overflow to infinity"
    );
    assert_eq!(s.z_lane(5, SveSize::S, 2), 0x7fc0_0001, "qNaN payload kept");
    assert_eq!(s.fpsr & 0x15, 0x15, "IOC, OFC and IXC");
}

/// E5M2 byte constants used by the FP8 wiring tests: 1.0, 2.0, 0.5 and 3.0.
const E5M2_ONE: u8 = 0x3c;
const E5M2_TWO: u8 = 0x40;
const E5M2_HALF: u8 = 0x38;
const E5M2_THREE: u8 = 0x42;

#[test]
fn sve_fp8_four_way_dot_and_multiply_add_every_vl() {
    for vl in ALL_VLS {
        // FDOT 4-way vector: every byte is 1.0, addend 0, so each .S lane becomes 4.0.
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        for e in 0..vl / 8 {
            s.set_z_lane(1, SveSize::B, e, u64::from(E5M2_ONE));
            s.set_z_lane(2, SveSize::B, e, u64::from(E5M2_ONE));
        }
        step_word(&mut s, &mut m, 0x6462_8420).unwrap();
        for e in 0..vl / 32 {
            assert_eq!(
                s.z_lane(0, SveSize::S, e),
                0x4080_0000,
                "fdot4 VL {vl} lane {e}"
            );
        }

        // FDOT 4-way indexed: the 32-bit group index 2 is 1.0, the others 2.0; only the
        // indexed group feeds the product, so the result is still 4.0.
        for e in 0..vl / 32 {
            let tag = if e % 4 == 2 { E5M2_ONE } else { E5M2_TWO };
            for k in 0..4 {
                s.set_z_lane(2, SveSize::B, 4 * e + k, u64::from(tag));
            }
        }
        s.set_zr(0, ZReg::ZERO);
        step_word(&mut s, &mut m, 0x6472_4420).unwrap();
        for e in 0..vl / 32 {
            assert_eq!(
                s.z_lane(0, SveSize::S, e),
                0x4080_0000,
                "fdot4 idx VL {vl} lane {e}"
            );
        }

        // FMLALB/FMLALT: even bytes are 1.0 and odd bytes 2.0, addend 1.0.
        for e in 0..vl / 8 {
            let byte = if e % 2 == 0 { E5M2_ONE } else { E5M2_TWO };
            s.set_z_lane(1, SveSize::B, e, u64::from(byte));
            s.set_z_lane(2, SveSize::B, e, u64::from(byte));
        }
        for e in 0..vl / 16 {
            s.set_z_lane(0, SveSize::H, e, 0x3c00);
        }
        step_word(&mut s, &mut m, 0x64a2_8820).unwrap();
        for e in 0..vl / 16 {
            assert_eq!(
                s.z_lane(0, SveSize::H, e),
                0x4000,
                "fmlalb VL {vl} lane {e}"
            );
        }
        for e in 0..vl / 8 {
            let byte = if e % 2 == 0 { E5M2_ONE } else { E5M2_TWO };
            s.set_z_lane(1, SveSize::B, e, u64::from(byte));
            s.set_z_lane(2, SveSize::B, e, u64::from(byte));
        }
        for e in 0..vl / 16 {
            s.set_z_lane(0, SveSize::H, e, 0x3c00);
        }
        step_word(&mut s, &mut m, 0x64a2_9820).unwrap();
        for e in 0..vl / 16 {
            assert_eq!(
                s.z_lane(0, SveSize::H, e),
                0x4500,
                "fmlalt VL {vl} lane {e}"
            );
        }

        // FMLALLBB/BT/TB/TT: one byte of every 4-byte group, addend 1.0.
        for e in 0..vl / 32 {
            let group = [E5M2_ONE, E5M2_TWO, E5M2_HALF, E5M2_THREE];
            for k in 0..4 {
                s.set_z_lane(1, SveSize::B, 4 * e + k, u64::from(group[k as usize]));
                s.set_z_lane(2, SveSize::B, 4 * e + k, u64::from(E5M2_ONE));
            }
        }
        for (word, expected) in [
            (0x6422_8820, 0x4000_0000u64),
            (0x6422_9820, 0x4040_0000),
            (0x6422_a820, 0x3fc0_0000),
            (0x6422_b820, 0x4080_0000),
        ] {
            for e in 0..vl / 32 {
                s.set_z_lane(0, SveSize::S, e, 0x3f80_0000);
            }
            step_word(&mut s, &mut m, word).unwrap();
            for e in 0..vl / 32 {
                assert_eq!(
                    s.z_lane(0, SveSize::S, e),
                    expected,
                    "{word:08x} VL {vl} lane {e}"
                );
            }
        }

        // The indexed forms are asymmetric: Zn reads the container byte selected by the
        // variant and Zm reads the indexed byte of the corresponding 128-bit segment. Zero
        // every other byte so a decoder that reused one byte for both sources would compute
        // only the addend.
        for (word, offset) in [(0x642a_5420u32, 0u32), (0x64aa_5420, 1)] {
            s.set_zr(1, ZReg::ZERO);
            s.set_zr(2, ZReg::ZERO);
            for e in 0..vl / 16 {
                s.set_z_lane(1, SveSize::B, 2 * e + offset, u64::from(E5M2_ONE));
                s.set_z_lane(2, SveSize::B, 16 * (e / 8) + 5, u64::from(E5M2_ONE));
                s.set_z_lane(0, SveSize::H, e, 0x3c00);
            }
            step_word(&mut s, &mut m, word).unwrap();
            for e in 0..vl / 16 {
                assert_eq!(
                    s.z_lane(0, SveSize::H, e),
                    0x4000,
                    "fmlal idx {word:08x} VL {vl} lane {e}"
                );
            }
        }
        for (word, offset) in [
            (0x643a_cc20u32, 0u32),
            (0x647a_cc20, 1),
            (0x64ba_cc20, 2),
            (0x64fa_cc20, 3),
        ] {
            s.set_zr(1, ZReg::ZERO);
            s.set_zr(2, ZReg::ZERO);
            for e in 0..vl / 32 {
                s.set_z_lane(1, SveSize::B, 4 * e + offset, u64::from(E5M2_ONE));
                s.set_z_lane(2, SveSize::B, 16 * (e / 4) + 15, u64::from(E5M2_ONE));
                s.set_z_lane(0, SveSize::S, e, 0x3f80_0000);
            }
            step_word(&mut s, &mut m, word).unwrap();
            for e in 0..vl / 32 {
                assert_eq!(
                    s.z_lane(0, SveSize::S, e),
                    0x4000_0000,
                    "fmlall idx {word:08x} VL {vl} lane {e}"
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fp8_fpmr(
    f8s1: u8,
    f8s2: u8,
    f8d: u8,
    lscale: u8,
    lscale2: u8,
    nscale: i8,
    osc: bool,
    osm: bool,
) -> u64 {
    (u64::from(f8s1 & 7))
        | (u64::from(f8s2 & 7) << 3)
        | (u64::from(f8d & 7) << 6)
        | (u64::from(lscale & 0x7f) << 16)
        | (u64::from(lscale2 & 0x3f) << 32)
        | ((nscale as u8 as u64) << 24)
        | (u64::from(osc) << 15)
        | (u64::from(osm) << 14)
}

fn set_fpmr(s: &mut CpuState, value: u64) {
    s.x[0] = value;
    let mut m = mem();
    step_word(s, &mut m, 0xd51b_4440).unwrap();
}

#[test]
fn sve_fpmr_is_writable_and_selects_fp8_formats() {
    let mut s = new_state();
    let mut m = mem();
    // MSR FPMR, X0 / MRS X1, FPMR: RES0 bits are discarded on the write.
    s.x[0] = 0xffff_ffff_ffff_ffff;
    step_word(&mut s, &mut m, 0xd51b_4440).unwrap();
    assert_eq!(crate::fpmr::read(&s).bits, crate::fpmr::FPMR_MASK);
    step_word(&mut s, &mut m, 0xd53b_4441).unwrap();
    assert_eq!(s.x[1], crate::fpmr::FPMR_MASK);
    let value = fp8_fpmr(1, 2, 3, 0x55, 0x2a, -3, true, true);
    set_fpmr(&mut s, value);
    let f = crate::fpmr::read(&s);
    assert_eq!((f.f8s1(), f.f8s2(), f.f8d()), (1, 2, 3));
    assert_eq!(f.lscale(), 0x55);
    assert_eq!(f.lscale2(), 0x2a);
    assert_eq!(f.nscale(), -3);
    assert!(f.osc() && f.osm());
    let fresh = new_state();
    assert_eq!(crate::fpmr::read(&fresh).bits, 0);

    // F1CVT selects E4M3 from F8S1; F2CVT from F8S2.
    for (e, byte) in [0x7e_u64, 0x01, 0x7f, 0x80, 0x38, 0x3f].iter().enumerate() {
        s.set_z_lane(1, SveSize::B, 2 * e as u32, *byte);
    }
    s.fpsr = 0;
    set_fpmr(&mut s, fp8_fpmr(1, 0, 0, 0, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x6508_3020).unwrap();
    let want = [0x5f00u64, 0x1800, 0x7e00, 0x8000, 0x3c00, 0x3f80];
    for (e, value) in want.iter().enumerate() {
        assert_eq!(
            s.z_lane(0, SveSize::H, e as u32),
            *value,
            "f1cvt E4M3 lane {e}"
        );
    }
    assert_ne!(s.fpsr & 1, 0, "E4M3 has only signalling NaN encodings");

    set_fpmr(&mut s, fp8_fpmr(0, 1, 0, 0, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x6508_3420).unwrap();
    for (e, value) in want.iter().enumerate() {
        assert_eq!(
            s.z_lane(0, SveSize::H, e as u32),
            *value,
            "f2cvt E4M3 lane {e}"
        );
    }

    set_fpmr(&mut s, fp8_fpmr(1, 0, 0, 0, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x6508_3820).unwrap();
    let want_bf = [0x43e0u64, 0x3b00, 0x7fc0, 0x8000, 0x3f80, 0x3ff0];
    for (e, value) in want_bf.iter().enumerate() {
        assert_eq!(
            s.z_lane(0, SveSize::H, e as u32),
            *value,
            "bf1cvt E4M3 lane {e}"
        );
    }
}

#[test]
fn sve_fp8_scaling_osc_and_nscale() {
    let mut s = new_state();
    let mut m = mem();
    s.set_z_lane(1, SveSize::B, 0, 0x3c);
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 1, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x6508_3020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x3800);
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 0x11, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x6508_3020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x3800);
    s.set_z_lane(1, SveSize::B, 0, 0x40);
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 0, 2, 0, false, false));
    step_word(&mut s, &mut m, 0x6508_3420).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x3800);

    let low = [
        0x5f00u16, 0x7bff, 0x3c00, 0x8000, 0x1800, 0x1400, 0x7c00, 0x7c01,
    ];
    for (e, value) in low.iter().enumerate() {
        s.set_z_lane(2, SveSize::H, e as u32, u64::from(*value));
        s.set_z_lane(3, SveSize::H, e as u32, 0);
    }
    s.fpsr = 0;
    set_fpmr(&mut s, fp8_fpmr(0, 0, 1, 0, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x650a_3040).unwrap();
    let out: Vec<u64> = (0..16).map(|e| s.z_lane(0, SveSize::B, e)).collect();
    assert_eq!(out[0], 0x7e);
    assert_eq!(out[2], 0x7f);
    assert_eq!(out[4], 0x38);
    assert_eq!(out[6], 0x80);
    assert_eq!(out[8], 0x01);
    assert_eq!(out[10], 0x00);
    assert_eq!(out[12], 0x7f);
    assert_eq!(out[14], 0x7f);
    assert_ne!(s.fpsr & 4, 0);
    assert_ne!(s.fpsr & 1, 0);

    set_fpmr(&mut s, fp8_fpmr(0, 0, 1, 0, 0, 0, true, false));
    step_word(&mut s, &mut m, 0x650a_3040).unwrap();
    let out: Vec<u64> = (0..16).map(|e| s.z_lane(0, SveSize::B, e)).collect();
    assert_eq!(out[2], 0x7e);
    assert_eq!(out[12], 0x7e);

    s.set_z_lane(2, SveSize::H, 0, 0x3c00);
    s.set_z_lane(3, SveSize::H, 0, 0x3c00);
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 0, 0, 1, false, false));
    step_word(&mut s, &mut m, 0x650a_3040).unwrap();
    assert_eq!(s.z_lane(0, SveSize::B, 0), 0x40);
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 0, 0, -1, false, false));
    step_word(&mut s, &mut m, 0x650a_3040).unwrap();
    assert_eq!(s.z_lane(0, SveSize::B, 0), 0x38);

    for byte in 0..32u32 {
        s.set_z_lane(0, SveSize::B, byte, 0xaa);
    }
    for e in 0..8u32 {
        s.set_z_lane(2, SveSize::S, e, f32b(1.0));
        s.set_z_lane(3, SveSize::S, e, f32b(2.0));
    }
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 0, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x650a_3440).unwrap();
    for e in 0..8u32 {
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e), 0x3c);
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e + 1), 0);
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e + 2), 0x40);
        assert_eq!(s.z_lane(0, SveSize::B, 4 * e + 3), 0);
    }
}

#[test]
fn sve_fp8_e4m3_dot_and_osm() {
    let mut s = new_state();
    let mut m = mem();
    s.set_z_lane(1, SveSize::H, 0, 0x3840);
    s.set_z_lane(2, SveSize::H, 0, 0x4000);
    s.set_z_lane(0, SveSize::H, 0, 0x3c00);
    set_fpmr(&mut s, fp8_fpmr(1, 0, 0, 0, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x6422_8420).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x4200);
    s.set_z_lane(0, SveSize::H, 0, 0x3c00);
    set_fpmr(&mut s, fp8_fpmr(1, 0, 0, 1, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x6422_8420).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x4000);
    s.set_z_lane(0, SveSize::H, 0, 0x7bff);
    s.set_z_lane(1, SveSize::B, 0, 0x7b);
    s.set_z_lane(2, SveSize::B, 0, 0x7b);
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 0, 0, 0, false, false));
    step_word(&mut s, &mut m, 0x64a2_8820).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x7c00);
    s.set_z_lane(0, SveSize::H, 0, 0x7bff);
    set_fpmr(&mut s, fp8_fpmr(0, 0, 0, 0, 0, 0, false, true));
    step_word(&mut s, &mut m, 0x64a2_8820).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x7bff);
}

/// E4M3 selected through the writable FPMR must behave identically at every vector
/// length for the 4-way dot and both multiply-add classes (the reset value is E5M2, so this
/// is the multi-VL pin for F8S1/F8S2 = 001).
#[test]
fn sve_fp8_e4m3_dot_and_fma_track_every_vector_length() {
    const E4M3_ONE: u8 = 0x38;
    const E4M3_TWO: u8 = 0x40;
    for vl in ALL_VLS {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        set_fpmr(&mut s, fp8_fpmr(1, 1, 0, 0, 0, 0, false, false));

        // FDOT 4-way: four E4M3 products of 1.0 * 2.0 plus a zero accumulator.
        for e in 0..vl / 8 {
            s.set_z_lane(1, SveSize::B, e, u64::from(E4M3_ONE));
            s.set_z_lane(2, SveSize::B, e, u64::from(E4M3_TWO));
        }
        s.set_zr(0, ZReg::ZERO);
        step_word(&mut s, &mut m, 0x6462_8420).unwrap();
        for e in 0..vl / 32 {
            assert_eq!(
                s.z_lane(0, SveSize::S, e),
                0x4100_0000,
                "fdot4 E4M3 VL {vl} lane {e}"
            );
        }

        // FMLALLBB: bottom byte of each 32-bit group, addend 1.0.
        s.set_zr(1, ZReg::ZERO);
        s.set_zr(2, ZReg::ZERO);
        for e in 0..vl / 32 {
            s.set_z_lane(1, SveSize::B, 4 * e, u64::from(E4M3_ONE));
            s.set_z_lane(2, SveSize::B, 4 * e, u64::from(E4M3_TWO));
            s.set_z_lane(0, SveSize::S, e, 0x3f80_0000);
        }
        step_word(&mut s, &mut m, 0x6422_8820).unwrap();
        for e in 0..vl / 32 {
            assert_eq!(
                s.z_lane(0, SveSize::S, e),
                0x4040_0000,
                "fmlallbb E4M3 VL {vl} lane {e}"
            );
        }

        // FMLALB: bottom byte of each 16-bit group, addend 1.0.
        s.set_zr(1, ZReg::ZERO);
        s.set_zr(2, ZReg::ZERO);
        for e in 0..vl / 16 {
            s.set_z_lane(1, SveSize::B, 2 * e, u64::from(E4M3_ONE));
            s.set_z_lane(2, SveSize::B, 2 * e, u64::from(E4M3_TWO));
            s.set_z_lane(0, SveSize::H, e, 0x3c00);
        }
        step_word(&mut s, &mut m, 0x64a2_8820).unwrap();
        for e in 0..vl / 16 {
            assert_eq!(
                s.z_lane(0, SveSize::H, e),
                0x4200,
                "fmlalb E4M3 VL {vl} lane {e}"
            );
        }
    }
}

#[test]
fn sve_expand_and_luti6() {
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(512).unwrap();
        let n = 512 / size.bits();
        for e in 0..n {
            s.set_z_lane(1, size, e, e as u64 + 0x40);
        }
        let mut p = PReg::ZERO;
        p.set_bit(0, true);
        p.set_bit(2 * size.bytes(), true);
        p.set_bit((n - 1) * size.bytes(), true);
        s.set_pred(0, p);
        let word = 0x0531_8000u32 | ((size as u32) << 22) | (1 << 5);
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(s.z_lane(0, size, 0), 0x40, "{size:?} dst 0");
        assert_eq!(s.z_lane(0, size, 1), 0, "{size:?} dst 1");
        assert_eq!(s.z_lane(0, size, 2), 0x41, "{size:?} dst 2");
        assert_eq!(s.z_lane(0, size, 3), 0, "{size:?} dst 3");
        assert_eq!(s.z_lane(0, size, n - 1), 0x42, "{size:?} dst last");
    }

    let mut s = new_state();
    let mut m = mem();
    s.set_vl_bits(256).unwrap();
    for i in 0..32u32 {
        s.set_z_lane(1, SveSize::B, i, u64::from(0x10 + i as u8));
        s.set_z_lane(2, SveSize::B, i, u64::from(0x40 + i as u8));
    }
    s.set_z_lane(3, SveSize::B, 0, 0x45);
    s.set_z_lane(3, SveSize::B, 1, 0x08);
    step_word(&mut s, &mut m, 0x4523_ac20).unwrap();
    assert_eq!(s.z_lane(0, SveSize::B, 0), 0x15);
    assert_eq!(s.z_lane(0, SveSize::B, 1), 0x41);
    s.set_vl_bits(128).unwrap();
    assert!(matches!(
        step_word(&mut s, &mut m, 0x4523_ac20),
        Err(Trap::Undefined { .. })
    ));

    let mut s = new_state();
    let mut m = mem();
    s.set_vl_bits(512).unwrap();
    for i in 0..32u32 {
        s.set_z_lane(1, SveSize::H, i, 0x100 + i as u64);
        s.set_z_lane(2, SveSize::H, i, 0x200 + i as u64);
    }
    // Segment 1 starts at H element 32, i.e. bit 192 of the index vector (H lane 12).
    // Indices are 1, 17 and 40; index 40 selects the low 512-bit table's second register.
    s.set_z_lane(3, SveSize::H, 12, 0x8441);
    s.set_z_lane(3, SveSize::H, 13, 2);
    step_word(&mut s, &mut m, 0x45e3_ac20).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x101);
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0x111);
    assert_eq!(s.z_lane(0, SveSize::H, 2), 0x208);
    s.set_vl_bits(256).unwrap();
    assert!(matches!(
        step_word(&mut s, &mut m, 0x45e3_ac20),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sve2p2_frecpx_and_fixed_zeroing_forms() {
    let mut s = new_state();
    let mut m = mem();
    for (e, value) in [0x3c00u64, 0x3800, 0x0001, 0x7c01].iter().enumerate() {
        s.set_z_lane(1, SveSize::H, e as u32, *value);
    }
    s.set_z_lane(0, SveSize::H, 1, 0x3800);
    let mut p = PReg::ZERO;
    p.set_bit(0, true);
    p.set_bit(4, true);
    p.set_bit(6, true);
    s.set_pred(0, p);
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x654c_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 0x4000);
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0x3800);
    assert_eq!(s.z_lane(0, SveSize::H, 2), 0x7800);
    assert_eq!(s.z_lane(0, SveSize::H, 3), 0x7e01, "SNaN keeps its payload");
    assert_ne!(s.fpsr & 1, 0, "the signalling NaN raises IOC");

    s.set_z_lane(0, SveSize::H, 0, 0xaaaa);
    s.set_z_lane(0, SveSize::H, 1, 0xaaaa);
    step_word(&mut s, &mut m, 0x645b_8020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0);

    s.set_z_lane(0, SveSize::S, 0, 0xffff_ffff);
    s.set_z_lane(0, SveSize::S, 1, 0xffff_ffff);
    s.set_z_lane(1, SveSize::D, 0, f64b(1.5));
    step_word(&mut s, &mut m, 0x641a_c020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::S, 0), f32b(1.5));
    assert_eq!(s.z_lane(0, SveSize::S, 1), 0);
    s.set_z_lane(0, SveSize::S, 0, 0xffff_ffff);
    s.set_z_lane(0, SveSize::S, 1, 0xffff_ffff);
    step_word(&mut s, &mut m, 0x6402_a020).unwrap();
    assert_eq!(
        s.z_lane(0, SveSize::S, 0),
        0,
        "the /Z class also zeroes the even element"
    );
    assert_eq!(s.z_lane(0, SveSize::S, 1), f32b(1.5));

    s.set_z_lane(1, SveSize::H, 0, 0x4000);
    s.set_z_lane(0, SveSize::H, 0, 0xaaaa);
    s.set_z_lane(0, SveSize::H, 1, 0xaaaa);
    step_word(&mut s, &mut m, 0x641e_a020).unwrap();
    assert_eq!(s.z_lane(0, SveSize::H, 0), 1);
    assert_eq!(s.z_lane(0, SveSize::H, 1), 0);
}

#[test]
fn sve_fp8_and_expand_track_every_vector_length() {
    for vl in [128u32, 256, 512, 1024, 2048] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();

        // EXPAND at every size: the active elements are compacted to the bottom.
        for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
            let n = vl / size.bits();
            for e in 0..n {
                s.set_z_lane(1, size, e, e as u64 + 1);
            }
            let mut p = PReg::ZERO;
            for e in 0..n {
                if e % 2 == 0 {
                    p.set_bit(e * size.bytes(), true);
                }
            }
            s.set_pred(0, p);
            let word = 0x0531_8000u32 | ((size as u32) << 22) | (1 << 5);
            step_word(&mut s, &mut m, word).unwrap();
            for e in 0..n {
                let want = u64::from(if e % 2 == 0 { e / 2 + 1 } else { 0 });
                assert_eq!(
                    s.z_lane(0, size, e),
                    want,
                    "expand VL {vl} {size:?} lane {e}"
                );
            }
        }

        // E4M3 up-convert at every VL.
        set_fpmr(&mut s, fp8_fpmr(1, 0, 0, 0, 0, 0, false, false));
        for e in 0..vl / 16 {
            s.set_z_lane(1, SveSize::B, 2 * e, 0x38);
        }
        step_word(&mut s, &mut m, 0x6508_3020).unwrap();
        for e in 0..vl / 16 {
            assert_eq!(s.z_lane(0, SveSize::H, e), 0x3c00, "f1cvt VL {vl} lane {e}");
        }

        // E4M3 down-convert at every VL.
        for e in 0..vl / 16 {
            s.set_z_lane(2, SveSize::H, e, 0x3c00);
            s.set_z_lane(3, SveSize::H, e, 0x4000);
        }
        set_fpmr(&mut s, fp8_fpmr(0, 0, 1, 0, 0, 0, false, false));
        step_word(&mut s, &mut m, 0x650a_3040).unwrap();
        for e in 0..vl / 16 {
            assert_eq!(s.z_lane(0, SveSize::B, 2 * e), 0x38);
            assert_eq!(s.z_lane(0, SveSize::B, 2 * e + 1), 0x40);
        }

        // LUTI6 is only defined at its architectural minimum lengths.
        let mut s = new_state();
        let mut m = mem();
        s.set_vl_bits(vl).unwrap();
        if vl >= 256 {
            for i in 0..vl / 8 {
                s.set_z_lane(1, SveSize::B, i, 0x5a);
            }
            step_word(&mut s, &mut m, 0x4523_ac20).unwrap();
            for i in 0..vl / 8 {
                assert_eq!(s.z_lane(0, SveSize::B, i), 0x5a, "luti6.b VL {vl}");
            }
        } else {
            assert!(matches!(
                step_word(&mut s, &mut m, 0x4523_ac20),
                Err(Trap::Undefined { .. })
            ));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Known-gap regressions from the extended differential-fuzz campaign
// ---------------------------------------------------------------------------------------------

#[test]
fn sve_compare_flags_use_the_last_active_element() {
    let mut s = new_state();
    let mut m = mem();
    // Only D elements 0 and 1 are active: result[0] is true and result[1] is false. Elements 2
    // and 3 are inactive but would be true; the old PReg::ALL mistake took C from element 3.
    let mut p6 = PReg::ZERO;
    p6.set_bit(0, true);
    p6.set_bit(8, true);
    s.set_pred(6, p6);
    s.set_z_lane(6, SveSize::D, 0, 1);
    s.set_z_lane(21, SveSize::D, 0, 0);
    s.set_z_lane(6, SveSize::D, 1, 2);
    s.set_z_lane(21, SveSize::D, 1, 2);
    for e in 2..4 {
        s.set_z_lane(6, SveSize::D, e, 7);
        s.set_z_lane(21, SveSize::D, e, 0);
    }
    step_word(&mut s, &mut m, 0x24D5_B8D2).unwrap(); // cmpne p2.d, p6/z, z6.d, z21.d
    assert_eq!(s.nzcv, rox_state::NZCV_N | rox_state::NZCV_C);
    let p2 = s.pred(2);
    assert!(p2.bit(0), "active equal? lane 0 differs");
    assert!(!p2.bit(8), "active lane 1 is equal");
    assert!(!p2.bit(16) && !p2.bit(24), "inactive elements are zeroed");

    // The immediate form follows the same PredTest rule.
    s.set_nzcv(rox_state::Nzcv::from_flags(false, true, true, false));
    s.set_z_lane(6, SveSize::D, 0, 0);
    s.set_z_lane(6, SveSize::D, 1, 3);
    step_word(&mut s, &mut m, 0x25C3_98D2).unwrap(); // cmpne p2.d, p6/z, z6.d, #3
    assert_eq!(s.nzcv, rox_state::NZCV_N | rox_state::NZCV_C);
}

#[test]
fn sve_fp_reduce_inactive_identity_is_the_neutral_element() {
    let mut s = new_state();
    let mut m = mem();
    // Only element 0 is active and it is +0.0; the inactive element 1 is -infinity.  The old
    // inverted identity used -infinity for a minimum reduction, so the inactive lane won.
    let mut p6 = PReg::ZERO;
    p6.set_bit(0, true);
    s.set_pred(6, p6);
    s.set_z_lane(21, SveSize::S, 0, 0);
    s.set_z_lane(21, SveSize::S, 1, 0xFF80_0000);
    step_word(&mut s, &mut m, 0x6587_3AAC).unwrap(); // fminv s12, p6, z21.s
    assert_eq!(s.vr(12) as u32, 0, "inactive -infinity must not win");
}

#[test]
fn sve_number_reductions_use_the_default_nan_identity() {
    let mut s = new_state();
    let mut m = mem();
    // With an empty governing predicate FPReduce returns the identity. FMAXNMV/FMINNMV pass
    // FPDefaultNaN, not the +/-infinity of the propagating FMAXV/FMINV.
    s.set_pred(0, PReg::ZERO);
    for (word, size, default_nan) in [
        (0x6544_2040u32, SveSize::H, 0x7e00u64),
        (0x6584_2040, SveSize::S, 0x7fc0_0000),
        (0x65c4_2040, SveSize::D, 0x7ff8_0000_0000_0000),
        (0x6545_2040, SveSize::H, 0x7e00),
        (0x6585_2040, SveSize::S, 0x7fc0_0000),
        (0x65c5_2040, SveSize::D, 0x7ff8_0000_0000_0000),
    ] {
        // A number in the inactive lane must not leak into the result either way.
        s.set_z_lane(2, size, 0, 0x7fff_ffff_ffff_ffff & lane_mask(size));
        step_word(&mut s, &mut m, word).unwrap();
        assert_eq!(
            s.vr(0) & u128::from(lane_mask(size)),
            u128::from(default_nan),
            "{word:08x}"
        );
    }
    // The propagating reductions keep infinity as their empty-predicate result.
    s.set_z_lane(2, SveSize::S, 0, 0);
    step_word(&mut s, &mut m, 0x6586_2040).unwrap(); // fmaxv s0, p0, z2.s
    assert_eq!(s.vr(0) as u32, 0xff80_0000);
    step_word(&mut s, &mut m, 0x6587_2040).unwrap(); // fminv s0, p0, z2.s
    assert_eq!(s.vr(0) as u32, 0x7f80_0000);

    // Two active .d lanes that are both NaNs must reduce to a NaN, not the identity. The
    // qemu-aarch64 8.2.2 result keeps the lane-0 payload.
    // bit() returns a predicate mask, not a bit index.
    s.set_pred(2, PReg::from_u32(bit(SveSize::D, 0) | bit(SveSize::D, 1)));
    s.set_z_lane(4, SveSize::D, 0, 0x7ff8_0000_0796_8b49);
    s.set_z_lane(4, SveSize::D, 1, 0x7ff8_0000_0000_0000);
    step_word(&mut s, &mut m, 0x65c5_2880).unwrap(); // fminnmv d0, p2, z4.d
    assert_eq!(s.vr(0) as u64, 0x7ff8_0000_0796_8b49);
    step_word(&mut s, &mut m, 0x65c4_2880).unwrap(); // fmaxnmv d0, p2, z4.d
    assert_eq!(s.vr(0) as u64, 0x7ff8_0000_0796_8b49);
}

#[test]
fn sve_frinti_does_not_raise_inexact() {
    let mut s = new_state();
    let mut m = mem();
    let mut p3 = PReg::ZERO;
    p3.set_bit(0, true);
    s.set_pred(3, p3);
    s.set_z_lane(13, SveSize::H, 0, 0x3E00); // 1.5
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x6547_ADA2).unwrap(); // frinti z2.h, p3/m, z13.h
    assert_eq!(s.z_lane(2, SveSize::H, 0), 0x4000, "RNE 1.5 -> 2.0");
    assert_eq!(s.fpsr & 0x10, 0, "FRINTI must not set IXC");
}

#[test]
fn sve_fp_ordering_compare_raises_invalid_for_nan() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(0, PReg::ALL);
    s.set_z_lane(30, SveSize::S, 0, 0x7F80_0001); // signalling NaN
    s.set_z_lane(20, SveSize::S, 0, 1.0f32.to_bits() as u64);
    s.fpsr = 0;
    // fcmle p6.s, p0/z, z30.s, z20.s == fcmge p6.s, p0/z, z20.s, z30.s.
    step_word(&mut s, &mut m, 0x659E_4286).unwrap();
    assert_ne!(s.fpsr & 1, 0, "the signaling compare raises IOC");
    // The quiet equality compare does not raise for a quiet NaN (it would still raise for a
    // signaling NaN, which is the only input a quiet compare rejects).
    s.fpsr = 0;
    s.set_z_lane(30, SveSize::S, 0, 0x7FC0_0001);
    step_word(&mut s, &mut m, 0x659E_6286).unwrap(); // fcmeq p6.s, p0/z, z20.s, z30.s
    assert_eq!(s.fpsr & 1, 0, "FCMEQ is quiet");
}

#[test]
fn sve_fp16_fmls_exact_zero_sign_follows_rounding_mode() {
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(1, PReg::ALL);
    // 0 - 0*0 is the sum of a -0 product and a +0 addend: -0 under round-toward-negative.
    s.fpcr = 0x0080_0000; // FPCR.RMode = 10 (toward -infinity)
    step_word(&mut s, &mut m, 0x6571_25BA).unwrap(); // fmls z26.h, p1/m, z13.h, z17.h
    assert_eq!(s.z_lane(26, SveSize::H, 0), 0x8000, "RDN exact zero is -0");
    // Round-to-nearest-even gives +0 for the same operands.
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(1, PReg::ALL);
    s.fpcr = 0;
    step_word(&mut s, &mut m, 0x6571_25BA).unwrap();
    assert_eq!(s.z_lane(26, SveSize::H, 0), 0x0000, "RNE exact zero is +0");
}

// ---------------------------------------------------------------------------------------------
// Known-gap round 2 regressions
// ---------------------------------------------------------------------------------------------

#[test]
fn sve_compare_immediate_with_a_partial_predicate_sets_nzcv_from_the_result() {
    // cmple p3.h, p4/z, z31.h, #-3. p4 is a pow2 pattern with bits 0..15 set, so only the
    // first eight halfword elements are active. Every comparison is false, hence Z=1, C=1
    // and N=0; the compare must not be decoded as WHILERW (whose Rn is a real register).
    let mut s = new_state();
    let mut m = mem();
    let mut p4 = PReg::ZERO;
    for bit in 0..16 {
        p4.set_bit(bit, true);
    }
    s.set_pred(4, p4);
    s.set_zr(31, ZReg::ZERO);
    s.fpsr = 0;
    s.nzcv = 0;
    step_word(&mut s, &mut m, 0x255D_33F3).unwrap();
    assert_eq!(s.pred(3), PReg::ZERO);
    assert_eq!(s.nzcv, rox_state::NZCV_Z | rox_state::NZCV_C);
    assert_eq!(s.fpsr, 0, "an integer compare raises no FP flags");
}

#[test]
fn sve_fmla_exact_zero_sign_under_round_toward_negative() {
    // fmla z25.s, p5/m, z8.s, z17.s: (-0.0 * 1.0) + +0.0 is -0.0 under FPCR.RMode = RM and
    // +0.0 under the default round-to-nearest. The SVE path used to call softfloat directly
    // and always produced +0.
    let mut s = new_state();
    let mut m = mem();
    s.set_pred(5, PReg::ALL);
    set_s(&mut s, 8, &[0x8000_0000]);
    set_s(&mut s, 17, &[0x3F80_0000]);
    s.fpcr = 0x0080_0000; // RMode = round toward -inf
    step_word(&mut s, &mut m, 0x65B1_1519).unwrap();
    assert_eq!(get_s(&s, 25, 0), 0x8000_0000, "RM gives -0");
    s.fpcr = 0;
    set_s(&mut s, 25, &[0]);
    step_word(&mut s, &mut m, 0x65B1_1519).unwrap();
    assert_eq!(get_s(&s, 25, 0), 0, "RN gives +0");
}

#[test]
fn sve_sqrdmlah_saturation_is_silent() {
    // sqrdmlah z5.h, z12.h, z2.h[6] with a lane that saturates to INT16_MAX. The SVE
    // pseudocode uses SignedSat but never updates PSTATE.QC.
    let mut s = new_state();
    let mut m = mem();
    set_h(&mut s, 12, &[0x7E00]);
    set_h(&mut s, 2, &[0, 0, 0, 0, 0, 0, 0x7FFF]);
    set_h(&mut s, 5, &[0x7FFF]);
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x44E2_7025).unwrap(); // sqrdmlah z5.h, z12.h, z2.h[6]
    assert_eq!(get_h(&s, 5, 0), 0x7FFF);
    assert_eq!(s.fpsr & (1 << 27), 0, "SQRDMLAH must not set QC");
}

#[test]
fn rdvl_and_rdsvl_return_the_length_in_bytes() {
    let mut s = new_state();
    let mut m = mem();

    // rdvl x0, #1 at 512 bits.
    s.set_vl_bits(512).unwrap();
    step_word(&mut s, &mut m, 0x04BF_5020).unwrap();
    assert_eq!(s.xr(0), 64);

    // rdvl x5, #-3 at 1024 bits.
    s.set_vl_bits(1024).unwrap();
    step_word(&mut s, &mut m, 0x04BF_57A5).unwrap();
    assert_eq!(s.xr(5), (-3i64 * 128) as u64);

    // rdsvl x7, #4 reads SVL even outside streaming mode.
    s.set_svl_bits(256).unwrap();
    step_word(&mut s, &mut m, 0x04BF_5887).unwrap();
    assert_eq!(s.xr(7), 4 * 32);

    // While streaming, RDVL reads the current (streaming) VL, like ADDVL, and RDSVL reads SVL
    // (the Arm ARM's RDVL uses CurrentVL; qemu-aarch64 -cpu max agrees).
    s.set_vl_bits(1024).unwrap();
    s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
    step_word(&mut s, &mut m, 0x04BF_5020).unwrap();
    assert_eq!(s.xr(0), 32, "RDVL is the effective (streaming) length");
    step_word(&mut s, &mut m, 0x04BF_5820).unwrap();
    assert_eq!(s.xr(0), 32, "RDSVL is always the SMCR length");
    // addvl x0, x0, #1 from zero agrees with RDVL in streaming mode.
    s.set_xr(0, 0);
    step_word(&mut s, &mut m, 0x0420_5020).unwrap();
    assert_eq!(s.xr(0), 32, "ADDVL scales by the same length");
    // Leaving streaming mode brings the ZCR_EL1 length back.
    s.write_svcr(0, u64::from(SVCR_SM));
    step_word(&mut s, &mut m, 0x04BF_5020).unwrap();
    assert_eq!(
        s.xr(0),
        128,
        "RDVL is the ZCR_EL1 length outside streaming mode"
    );

    // The immediate scales the length, so #0 writes zero (the SIGILL probes use that form).
    s.write_svcr(0, u64::from(SVCR_SM));
    s.set_vl_bits(256).unwrap();
    step_word(&mut s, &mut m, 0x04BF_5000).unwrap();
    assert_eq!(s.xr(0), 0);
    step_word(&mut s, &mut m, 0x04BF_5800).unwrap();
    assert_eq!(s.xr(0), 0);
}

/// A state at `bits` VL with Z0..Z7 holding distinct byte patterns over all 2048 bits.
fn patterned(bits: u32) -> CpuState {
    let mut s = new_state();
    s.set_vl_bits(bits).unwrap();
    for r in 0..8u8 {
        let mut z = ZReg::ZERO;
        for b in 0..256 {
            z.set_lane(SveSize::B, b, u64::from(r) * 37 + u64::from(b) * 11 + 1);
        }
        s.set_zr(r, z);
    }
    s
}

#[test]
fn dup_and_cpy_immediate_cover_the_live_vl_only() {
    let mut s = patterned(256);
    let mut m = mem();
    step_word(&mut s, &mut m, 0x25b8_dfa1).unwrap(); // dup z1.s, #-3
    for e in 0..64 {
        let want = if e < 8 { 0xFFFF_FFFD } else { 0 };
        assert_eq!(s.zr(1).lane(SveSize::S, e), want, "dup lane {e}");
    }
    step_word(&mut s, &mut m, 0x2578_e062).unwrap(); // dup z2.h, #768
    assert_eq!(s.zr(2).lane(SveSize::H, 15), 768);
    s.set_pred(1, PReg::from_u32(0x0000_0101)); // .d elements 0 and 1, .s element 0, 2
    let old = s.zr(4);
    step_word(&mut s, &mut m, 0x0591_00e3).unwrap(); // mov z3.s, p1/z, #7
    assert_eq!(s.zr(3).lane(SveSize::S, 0), 7);
    assert_eq!(s.zr(3).lane(SveSize::S, 1), 0);
    assert_eq!(s.zr(3).lane(SveSize::S, 2), 7);
    step_word(&mut s, &mut m, 0x05d1_5004).unwrap(); // mov z4.d, p1/m, #-128
    assert_eq!(s.zr(4).lane(SveSize::D, 0), (-128i64) as u64);
    assert_eq!(s.zr(4).lane(SveSize::D, 1), (-128i64) as u64);
    assert_eq!(s.zr(4).lane(SveSize::D, 2), old.lane(SveSize::D, 2));
    assert_eq!(
        s.zr(4).lane(SveSize::D, 4),
        0,
        "storage above the VL is cleared"
    );
}

#[test]
fn dup_indexed_broadcasts_or_zeroes_beyond_the_vl() {
    let mut m = mem();
    let mut s = patterned(256);
    let src = s.zr(6);
    step_word(&mut s, &mut m, 0x053c_20c5).unwrap(); // mov z5.s, z6.s[3]
    for e in 0..8 {
        assert_eq!(s.zr(5).lane(SveSize::S, e), src.lane(SveSize::S, 3));
    }
    assert_eq!(s.zr(5).lane(SveSize::S, 8), 0);
    step_word(&mut s, &mut m, 0x0570_20c5).unwrap(); // mov z5.q, z6.q[1]
    assert_eq!(s.zr(5).lane(SveSize::D, 0), src.lane(SveSize::D, 2));
    assert_eq!(s.zr(5).lane(SveSize::D, 3), src.lane(SveSize::D, 3));
    // b[63] is beyond a 32-byte VL: the result is zero.
    step_word(&mut s, &mut m, 0x05ff_20c5).unwrap();
    assert_eq!(s.zr(5), ZReg::ZERO);
}

#[test]
fn fp_arith_immediate_uses_the_encoded_constant() {
    let mut m = mem();
    let mut s = new_state();
    let mut z = ZReg::ZERO;
    for e in 0..4 {
        z.set_lane(SveSize::D, e, (3.0f64 + e as f64).to_bits());
    }
    s.set_zr(0, z);
    s.set_pred(0, PReg::from_u32(0x0000_0101)); // .d elements 0 and 1
    step_word(&mut s, &mut m, 0x65da_8000).unwrap(); // fmul z0.d, p0/m, z0.d, #0.5
    assert_eq!(f64::from_bits(s.zr(0).lane(SveSize::D, 0)), 1.5);
    assert_eq!(f64::from_bits(s.zr(0).lane(SveSize::D, 1)), 2.0);
    assert_eq!(
        f64::from_bits(s.zr(0).lane(SveSize::D, 2)),
        5.0,
        "inactive merges"
    );
    let mut z = ZReg::ZERO;
    z.set_lane(SveSize::S, 0, u64::from(0.25f32.to_bits()));
    z.set_lane(SveSize::S, 1, u64::from((-2.0f32).to_bits()));
    s.set_zr(1, z);
    s.set_pred(1, PReg::from_u32(0x11));
    step_word(&mut s, &mut m, 0x659b_8421).unwrap(); // fsubr z1.s, p1/m, z1.s, #1.0
    assert_eq!(f32::from_bits(s.zr(1).lane(SveSize::S, 0) as u32), 0.75);
    assert_eq!(f32::from_bits(s.zr(1).lane(SveSize::S, 1) as u32), 3.0);
    s.set_zr(2, z);
    s.set_pred(0, PReg::from_u32(0xFFFF_FFFF));
    step_word(&mut s, &mut m, 0x659e_8002).unwrap(); // fmax z2.s, p0/m, z2.s, #0.0
    assert_eq!(f32::from_bits(s.zr(2).lane(SveSize::S, 0) as u32), 0.25);
    assert_eq!(f32::from_bits(s.zr(2).lane(SveSize::S, 1) as u32), 0.0);
}

#[test]
fn uaddv_d_sums_the_active_doublewords() {
    let mut m = mem();
    let mut s = new_state();
    let mut z = ZReg::ZERO;
    for e in 0..4 {
        z.set_lane(SveSize::D, e, u64::MAX - e as u64);
    }
    s.set_zr(4, z);
    s.set_pred(0, PReg::from_u32(0x0101_0001)); // elements 0, 2, 3
    step_word(&mut s, &mut m, 0x04c1_2083).unwrap(); // uaddv d3, p0, z4.d
    let want = u64::MAX
        .wrapping_add(u64::MAX - 2)
        .wrapping_add(u64::MAX - 3);
    assert_eq!(s.zr(3).lane(SveSize::D, 0), want);
    assert_eq!(s.zr(3).lane(SveSize::D, 1), 0);
}

#[test]
fn ldr_str_move_whole_registers_at_mul_vl_offsets() {
    for bits in [128u32, 256, 512] {
        let mut m = mem();
        let mut s = patterned(bits);
        let vl = u64::from(bits / 8);
        s.set_xr(1, DATA);
        for i in 0..(4 * vl) {
            m.write_u8(DATA + i, (i * 7 + 3) as u8).unwrap();
        }
        step_word(&mut s, &mut m, 0x8580_4825).unwrap(); // ldr z5, [x1, #2, mul vl]
        for b in 0..256u32 {
            let want = if u64::from(b) < vl {
                ((2 * vl + u64::from(b)) * 7 + 3) as u8
            } else {
                0
            };
            assert_eq!(
                s.zr(5).lane(SveSize::B, b) as u8,
                want,
                "vl {bits} byte {b}"
            );
        }
        // str p3, [sp, #-1, mul vl]: VL / 8 bytes below sp.
        s.sp = DATA + 0x800;
        let mut p = PReg::ZERO;
        for bit in 0..256 {
            p.set_bit(bit, bit % 3 == 0);
        }
        s.set_pred(3, p);
        step_word(&mut s, &mut m, 0xe5bf_1fe3).unwrap();
        let pl = vl / 8;
        for j in 0..pl {
            let byte = m.read_u8(DATA + 0x800 - pl + j).unwrap();
            let want = (0..8).fold(0u8, |acc, b| acc | (u8::from((j * 8 + b) % 3 == 0) << b));
            assert_eq!(byte, want, "vl {bits} predicate byte {j}");
        }
        assert_eq!(
            m.read_u8(DATA + 0x800).unwrap(),
            0,
            "nothing past the predicate"
        );
    }
}

#[test]
fn addvl_addpl_and_mul_immediate() {
    let mut m = mem();
    let mut s = patterned(512);
    s.sp = 0x8000;
    step_word(&mut s, &mut m, 0x043f_57a2).unwrap(); // addvl x2, sp, #-3
    assert_eq!(s.xr(2), 0x8000 - 3 * 64);
    s.set_xr(5, 100);
    step_word(&mut s, &mut m, 0x0465_53e4).unwrap(); // addpl x4, x5, #31
    assert_eq!(s.xr(4), 100 + 31 * 8);
    let src = s.zr(6);
    step_word(&mut s, &mut m, 0x2570_d386).unwrap(); // mul z6.h, z6.h, #-100
    for e in 0..32 {
        let want = (src.lane(SveSize::H, e) as u16).wrapping_mul((-100i16) as u16);
        assert_eq!(s.zr(6).lane(SveSize::H, e) as u16, want, "lane {e}");
    }
    assert_eq!(s.zr(6).lane(SveSize::H, 32), 0);
}

#[test]
fn widening_load_mul_vl_counts_memory_bytes() {
    // ld1sw {z7.d}, p0/z, [x1, #1, mul vl] at VL 128: two words per register, so #1 is 8
    // bytes, not the 16-byte VL.
    let mut m = mem();
    let mut s = new_state();
    s.set_vl_bits(128).unwrap();
    s.set_xr(1, DATA);
    for i in 0..8u64 {
        m.write_u32(DATA + 4 * i, (i as u32).wrapping_sub(2))
            .unwrap();
    }
    s.set_pred(0, PReg::from_u32(0xFFFF));
    step_word(&mut s, &mut m, 0xa481_a027).unwrap();
    assert_eq!(s.zr(7).lane(SveSize::D, 0), 0);
    assert_eq!(s.zr(7).lane(SveSize::D, 1), 1);
}
