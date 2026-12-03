//! T0 tests for the SME foundation: hand-encoded words executed through the real decoder.
//!
//! These pin the fixed-SVL contract, the SVCR side effects, the ZA tile layout for horizontal
//! and vertical slices, and the UNDEFINED cases. The encodings are the ones binutils 2.42
//! produces with `-march=armv8-a+sme`; the execution results are also compared against qemu
//! 8.2.2 by `crates/rox-difftest/tests/sme_differential.rs`.

use super::*;
use rox_a64::{Persona, SveSize, decode};
use rox_mem::FlatMemory;
use rox_softfloat::FPCR_DN;
use rox_state::{
    CpuState, ID_AA64PFR1_SME, ID_AA64PFR1_SME_IMPLEMENTED, ID_AA64SMFR0_IMPLEMENTED, PReg,
    SMCR_EZT0, SMCR_FA64, SMCR_RESET, SVCR_SM, SVCR_ZA, SVL_BYTES, ZReg, ZaArray,
};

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

/// Enter streaming mode with ZA enabled.
fn start_sme(s: &mut CpuState) {
    s.write_svcr(u64::from(SVCR_SM | SVCR_ZA), u64::from(SVCR_SM | SVCR_ZA));
}

/// Predicate bit for element `e` at `size` (SVL = 64 bytes).
fn bit(size: SveSize, e: u32) -> u32 {
    e * size.bytes()
}

/// Element count of one slice at SVL = 512 bits.
fn lanes(size: SveSize) -> u32 {
    SVL_BYTES / size.bytes()
}

/// Test value for element `e`, truncated to the element width.
fn lane_value(size: SveSize, e: u32) -> u64 {
    let mask = match size {
        SveSize::B => 0xff,
        SveSize::H => 0xffff,
        SveSize::S => 0xffff_ffff,
        SveSize::D => u64::MAX,
    };
    (0x1000 + u64::from(e)) & mask
}

fn ptrue_word(size: SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn read_za_lane(s: &CpuState, row: u32, column: u32, size: SveSize) -> u64 {
    let mut value = 0u64;
    for b in 0..size.bytes() {
        value |= u64::from(s.za.byte(row, column + b)) << (8 * b);
    }
    value
}

fn write_za_lane(s: &mut CpuState, row: u32, column: u32, size: SveSize, value: u64) {
    for b in 0..size.bytes() {
        s.za.set_byte(row, column + b, (value >> (8 * b)) as u8);
    }
}

#[test]
fn sme_svcr_transitions_and_undefined_za_accesses() {
    let mut s = new_state();
    let mut m = mem();
    // SMSTART (both) clears Z/P/FFR and enables streaming + ZA.
    s.set_z_lane(0, SveSize::B, 0, 0x11);
    s.set_pr(0, 0xffff_ffff);
    s.set_ffr(0xffff_ffff);
    step_word(&mut s, &mut m, 0xd503_477f).unwrap();
    assert!(s.streaming() && s.za_enabled());
    assert_eq!(s.svcr(), u64::from(SVCR_SM | SVCR_ZA));
    assert_eq!(s.zr(0), rox_state::ZReg::ZERO);
    assert_eq!(s.pr(0), 0);
    assert_eq!(s.ffr(), 0);
    assert_eq!(s.vl_bits(), 512, "streaming SVE uses the SVL");
    assert_eq!(s.vl_bytes(), 64);

    // SMSTOP SM clears Z/P/FFR but leaves ZA and PSTATE.ZA alone.
    s.za.set_byte(0, 0, 0x5a);
    step_word(&mut s, &mut m, 0xd503_427f).unwrap();
    assert!(!s.streaming());
    assert!(s.za_enabled());
    assert_eq!(s.za.byte(0, 0), 0x5a);
    assert_eq!(s.vl_bits(), 256, "leaving streaming restores ZCR_EL1's VL");

    // SMSTOP ZA makes ZA UNKNOWN (modelled as zero) and keeps SM as it is.
    step_word(&mut s, &mut m, 0xd503_447f).unwrap();
    assert!(!s.za_enabled());
    assert_eq!(s.za, ZaArray::ZERO);

    // ZERO needs ZA but not streaming mode.
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc008_00ff),
        Err(Trap::Undefined { .. })
    ));
    step_word(&mut s, &mut m, 0xd503_457f).unwrap(); // SMSTART ZA only
    assert!(!s.streaming() && s.za_enabled());
    step_word(&mut s, &mut m, 0xc008_00ff).unwrap();

    // MOVA and LD1/ST1 need both SM and ZA.
    let mova = 0xc000_0000;
    let ld1 = 0xe01f_0000;
    assert!(matches!(
        step_word(&mut s, &mut m, mova),
        Err(Trap::Undefined { .. })
    ));
    assert!(matches!(
        step_word(&mut s, &mut m, ld1),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme_zero_clears_the_selected_tiles() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    s.za.bytes.fill(0x5a);

    // ZERO {ZA0.S} is mask 0x11: rows whose index is a multiple of four.
    step_word(&mut s, &mut m, 0xc008_0011).unwrap();
    for row in 0..64u32 {
        if row % 4 == 0 {
            assert_eq!(s.za.row(row), &[0u8; 64][..], "row {row}");
        } else {
            assert_eq!(s.za.row(row), &[0x5au8; 64][..], "row {row}");
        }
    }
    // ZERO {ZA} clears the whole array.
    step_word(&mut s, &mut m, 0xc008_00ff).unwrap();
    assert_eq!(s.za, ZaArray::ZERO);
}

#[test]
fn sme_mova_horizontal_merges_both_directions() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    // Even S lanes are active: predicate bits 0, 8, 16, ... 60.
    for e in 0..lanes(SveSize::S) {
        s.set_pred_bit(0, bit(SveSize::S, e), e % 2 == 0);
    }
    let mut z0 = rox_state::ZReg::ZERO;
    for e in 0..lanes(SveSize::S) {
        z0.set_lane(SveSize::S, e, 0x1000 + u64::from(e));
    }
    s.set_zr(0, z0);
    s.za.row_mut(0).fill(0xaa);
    s.set_xr(12, 0);

    // MOVA za0h.s[w12, 0], p0/m, z0.s
    step_word(&mut s, &mut m, 0xc080_0000).unwrap();
    for e in 0..lanes(SveSize::S) {
        let column = e * 4;
        let expected = if e % 2 == 0 {
            0x1000 + u64::from(e)
        } else {
            0xaaaa_aaaa
        };
        assert_eq!(
            read_za_lane(&s, 0, column, SveSize::S),
            expected,
            "lane {e}"
        );
    }

    // Inactive lanes merge from the old destination on the way back.
    let mut z1 = rox_state::ZReg::ZERO;
    for e in 0..lanes(SveSize::S) {
        z1.set_lane(SveSize::S, e, 0xdead_0000 + u64::from(e));
    }
    s.set_zr(1, z1);
    // MOVA z1.s, p0/m, za0h.s[w12, 0]
    step_word(&mut s, &mut m, 0xc082_0001).unwrap();
    for e in 0..lanes(SveSize::S) {
        let expected = if e % 2 == 0 {
            0x1000 + u64::from(e)
        } else {
            0xdead_0000 + u64::from(e)
        };
        assert_eq!(s.z_lane(1, SveSize::S, e), expected, "lane {e}");
    }
}

#[test]
fn sme_mova_vertical_slice_mapping() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    // All S elements active.
    s.set_pred(0, PReg::ALL);
    let mut z0 = rox_state::ZReg::ZERO;
    for e in 0..lanes(SveSize::S) {
        z0.set_lane(SveSize::S, e, 0x2000 + u64::from(e));
    }
    s.set_zr(0, z0);
    s.set_xr(12, 0);

    // MOVA za0v.s[w12, 0], p0/m, z0.s: element e goes to row e * 4, column 0.
    step_word(&mut s, &mut m, 0xc080_8000).unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(
            read_za_lane(&s, e * 4, 0, SveSize::S),
            0x2000 + u64::from(e),
            "element {e}"
        );
    }
    assert_eq!(
        s.za.row(1),
        &[0u8; 64][..],
        "rows between elements untouched"
    );

    // MOVA z2.s, p0/m, za0v.s[w12, 0]
    let mut z2 = rox_state::ZReg::ZERO;
    for e in 0..lanes(SveSize::S) {
        z2.set_lane(SveSize::S, e, 0xbeef_0000 + u64::from(e));
    }
    s.set_zr(2, z2);
    step_word(&mut s, &mut m, 0xc082_8002).unwrap();
    for e in 0..lanes(SveSize::S) {
        assert_eq!(
            s.z_lane(2, SveSize::S, e),
            0x2000 + u64::from(e),
            "element {e}"
        );
    }
}

#[test]
fn sme_mova_selection_register_and_offset_address_the_right_slice() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    s.set_pred(0, PReg::ALL);
    // ZA1H.H[w14, 7]: index = (Ws + off) mod 32; row = 1 + index * 2.
    s.set_xr(14, 25);
    let mut z9 = rox_state::ZReg::ZERO;
    for e in 0..lanes(SveSize::H) {
        z9.set_lane(SveSize::H, e, 0x9000 + u64::from(e));
    }
    s.set_zr(9, z9);
    // mova za1h.h[w14, 7], p0/m, z9.h  (assembled word)
    step_word(&mut s, &mut m, 0xc040_412f).unwrap();
    // (25 + 7) % 32 == 0, so the slice is row 1 of ZA.
    for e in 0..lanes(SveSize::H) {
        assert_eq!(
            read_za_lane(&s, 1, e * 2, SveSize::H),
            0x9000 + u64::from(e),
            "element {e}"
        );
    }
}

#[test]
fn sme_ld1_horizontal_zeroes_inactive_elements() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    for e in 0..64u32 {
        m.write_u8(DATA + u64::from(e), (e as u8).wrapping_add(1))
            .unwrap();
    }
    // Elements 0, 2 and 4 active; the rest of the slice becomes zero.
    for e in [0, 2, 4] {
        s.set_pred_bit(0, e, true);
    }
    s.set_xr(0, DATA);
    // LD1B {za0h.b[w12, 0]}, P0/Z, [x0, xzr]
    step_word(&mut s, &mut m, 0xe01f_0000).unwrap();
    for e in 0..64u32 {
        let expected = if matches!(e, 0 | 2 | 4) {
            (e as u8).wrapping_add(1)
        } else {
            0
        };
        assert_eq!(s.za.byte(0, e), expected, "byte {e}");
    }
}

#[test]
fn sme_ld1_vertical_maps_elements_into_rows() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    for e in 0..64u32 {
        m.write_u8(DATA + u64::from(e), (e as u8) ^ 0x3c).unwrap();
    }
    s.set_pred(0, PReg::ALL);
    s.set_xr(0, DATA);
    // LD1B {za0v.b[w12, 0]}, P0/Z, [x0, xzr]
    step_word(&mut s, &mut m, 0xe01f_8000).unwrap();
    for e in 0..64u32 {
        assert_eq!(s.za.byte(e, 0), (e as u8) ^ 0x3c, "row {e}");
    }
}

#[test]
fn sme_ld1_vertical_zeroes_trailing_inactive_elements() {
    // Arm's LD1 pseudocode writes Zeros(esize) to *every* inactive element, including the
    // ones after the last active element. qemu 8.2.2's vertical helper leaves those trailing
    // elements unchanged; rox follows the architecture (see docs/SME.md).
    let mut m = mem();
    let mut s = new_state();
    start_sme(&mut s);
    for row in 0..64u32 {
        s.za.set_byte(row, 0, 0xcc);
    }
    for b in 0..64u32 {
        m.write_u8(DATA + u64::from(b), 0x11).unwrap();
    }
    s.set_pred_bit(0, 0, true); // only byte element 0 is active
    s.set_xr(0, DATA);
    // LD1B {za0v.b[w12, 0]}, P0/Z, [x0, xzr]
    step_word(&mut s, &mut m, 0xe01f_8000).unwrap();
    assert_eq!(s.za.byte(0, 0), 0x11, "active element is loaded");
    for row in 1..64u32 {
        assert_eq!(s.za.byte(row, 0), 0, "trailing element {row} is zeroed");
    }
}

#[test]
fn sme_ld1_scaled_register_addressing_and_predicate_bits() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    // LD1H {za1h.h[w13, 7]}, P3/Z, [x4, x5, lsl #1] with Ws=25 -> index 0, row 1.
    for e in 0..lanes(SveSize::H) {
        m.write_u16(DATA + 2 + u64::from(e) * 2, 0x8000 + e as u16)
            .unwrap();
    }
    // Active H elements 0, 3 and 5.
    for e in [0, 3, 5] {
        s.set_pred_bit(3, bit(SveSize::H, e), true);
    }
    s.set_xr(4, DATA);
    s.set_xr(5, 1);
    s.set_xr(13, 25);
    step_word(&mut s, &mut m, 0xe045_2c8f).unwrap();
    for e in 0..lanes(SveSize::H) {
        let expected = if matches!(e, 0 | 3 | 5) {
            0x8000 + u64::from(e)
        } else {
            0
        };
        assert_eq!(
            read_za_lane(&s, 1, e * 2, SveSize::H),
            expected,
            "element {e}"
        );
    }
}

#[test]
fn sme_st1_writes_only_active_elements() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    for e in 0..64u32 {
        s.za.set_byte(0, e, (e as u8) ^ 0x5a);
        m.write_u8(DATA + u64::from(e), 0xee).unwrap();
    }
    for e in [1, 3, 9] {
        s.set_pred_bit(0, e, true);
    }
    s.set_xr(0, DATA);
    // ST1B {za0h.b[w12, 0]}, P0, [x0, xzr]
    step_word(&mut s, &mut m, 0xe03f_0000).unwrap();
    for e in 0..64u32 {
        let expected = if matches!(e, 1 | 3 | 9) {
            (e as u8) ^ 0x5a
        } else {
            0xee
        };
        assert_eq!(
            m.read_u8(DATA + u64::from(e)).unwrap(),
            expected,
            "byte {e}"
        );
    }
}

#[test]
fn sme_mova_and_ldst_cover_every_element_size() {
    for size in [SveSize::B, SveSize::H, SveSize::S, SveSize::D] {
        let esz = size.log2_bytes();
        let tiles = 1u32 << esz;
        let n = lanes(size);

        // Horizontal MOVA, then tile to vector.
        let mut s = new_state();
        start_sme(&mut s);
        s.set_pred(0, PReg::ALL);
        let mut z0 = rox_state::ZReg::ZERO;
        for e in 0..n {
            z0.set_lane(size, e, 0x1000 + u64::from(e));
        }
        s.set_zr(0, z0);
        let v2t = 0xc000_0000 | (esz << 22); // za0h.<T>[w12, 0], p0/m, z0
        step_word(&mut s, &mut m_zero(), v2t).unwrap();
        for e in 0..n {
            assert_eq!(
                read_za_lane(&s, 0, e * size.bytes(), size),
                lane_value(size, e),
                "{size:?} horizontal element {e}"
            );
        }
        let t2v = 0xc002_0000 | (esz << 22) | 1; // z1.<T>, p0/m, za0h.<T>[w12, 0]
        step_word(&mut s, &mut m_zero(), t2v).unwrap();
        for e in 0..n {
            assert_eq!(
                s.z_lane(1, size, e),
                lane_value(size, e),
                "{size:?} read-back element {e}"
            );
        }

        // Vertical MOVA: element e is at row e * tiles, column 0.
        let mut s = new_state();
        start_sme(&mut s);
        s.set_pred(0, PReg::ALL);
        s.set_zr(0, z0);
        let v2t_v = v2t | (1 << 15);
        step_word(&mut s, &mut m_zero(), v2t_v).unwrap();
        for e in 0..n {
            assert_eq!(
                read_za_lane(&s, e * tiles, 0, size),
                lane_value(size, e),
                "{size:?} vertical element {e}"
            );
        }
        let t2v_v = t2v | (1 << 15);
        step_word(&mut s, &mut m_zero(), t2v_v).unwrap();
        for e in 0..n {
            assert_eq!(
                s.z_lane(1, size, e),
                lane_value(size, e),
                "{size:?} vertical read-back element {e}"
            );
        }

        // LD1 and ST1 horizontal at row 0 move the raw 64-byte row unchanged.
        let mut m = mem();
        for b in 0..64u32 {
            m.write_u8(DATA + u64::from(b), 0xa0 ^ b as u8).unwrap();
        }
        let mut s = new_state();
        start_sme(&mut s);
        s.set_pred(0, PReg::ALL);
        s.set_xr(0, DATA);
        let ld1 = 0xe000_0000 | (esz << 22) | (31 << 16); // [x0, xzr]
        step_word(&mut s, &mut m, ld1).unwrap();
        for b in 0..64u32 {
            assert_eq!(s.za.byte(0, b), 0xa0 ^ b as u8, "{size:?} LD1 byte {b}");
        }
        for b in 0..64u64 {
            m.write_u8(DATA + b, 0x5a).unwrap();
        }
        let st1 = ld1 | (1 << 21);
        step_word(&mut s, &mut m, st1).unwrap();
        for b in 0..64u32 {
            assert_eq!(
                m.read_u8(DATA + u64::from(b)).unwrap(),
                0xa0 ^ b as u8,
                "{size:?} ST1 byte {b}"
            );
        }
    }
}

/// A fresh memory for the MOVA-only checks.
fn m_zero() -> FlatMemory {
    FlatMemory::new(0x1000)
}

#[test]
fn sme_ld1_fault_leaves_za_unchanged() {
    let mut m = FlatMemory::new(0x3000);
    let mut s = new_state();
    start_sme(&mut s);
    s.za.row_mut(0).fill(0xcc);
    s.set_pred(0, PReg::ALL);
    // Points at the last 16 bytes, so the 64-byte active slice must fault.
    s.set_xr(0, 0x2ff0);
    assert!(matches!(
        step_word(&mut s, &mut m, 0xe01f_0000),
        Err(Trap::MemoryFault { .. })
    ));
    assert_eq!(
        s.za.row(0),
        &[0xccu8; 64][..],
        "staged load leaves ZA alone"
    );
}

#[test]
fn sme_st1_fault_probes_before_writing() {
    let mut m = FlatMemory::new(0x3000);
    let mut s = new_state();
    start_sme(&mut s);
    s.za.row_mut(0).fill(0x5a);
    s.set_pred(0, PReg::ALL);
    // Element 0 is in range, element 8 is not; the probe must stop the whole store.
    s.set_xr(0, 0x2ff8);
    for e in 0..8u32 {
        m.write_u8(0x2ff8 + u64::from(e), 0x11).unwrap();
    }
    assert!(matches!(
        step_word(&mut s, &mut m, 0xe03f_0000),
        Err(Trap::MemoryFault { .. })
    ));
    for e in 0..8u32 {
        assert_eq!(m.read_u8(0x2ff8 + u64::from(e)).unwrap(), 0x11);
    }
}

#[test]
fn sme_addha_addva_s_broadcast_the_active_vector_element() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z0 = rox_state::ZReg::ZERO;
    for e in 0..16u32 {
        z0.set_lane(SveSize::S, e, 0x1000 + u64::from(e));
    }
    s.set_zr(0, z0);
    s.set_pred(0, PReg::ALL);
    s.set_pred(1, PReg::ALL);

    // ADDHA: every active row adds the column's element Zn[c].
    step_word(&mut s, &mut m, 0xc090_2000).unwrap();
    for r in 0..16u32 {
        for c in 0..16u32 {
            assert_eq!(
                read_za_lane(&s, 4 * r, 4 * c, SveSize::S),
                0x1000 + u64::from(c),
                "addha row {r} column {c}"
            );
        }
    }
    // A horizontal tile row is the ZA row T + 4N, so rows not divisible by four stay clear.
    assert_eq!(s.za.row(1), &[0u8; 64][..]);
    assert_eq!(s.za.row(2), &[0u8; 64][..]);
    assert_eq!(s.za.row(3), &[0u8; 64][..]);

    // ADDVA: every active row adds its own element Zn[r].
    s.za.clear();
    step_word(&mut s, &mut m, 0xc091_2000).unwrap();
    for r in 0..16u32 {
        for c in 0..16u32 {
            assert_eq!(
                read_za_lane(&s, 4 * r, 4 * c, SveSize::S),
                0x1000 + u64::from(r),
                "addva row {r} column {c}"
            );
        }
    }

    // Predicates select rows and columns at element granularity.
    s.za.clear();
    s.set_pred(0, PReg::ZERO);
    s.set_pred(1, PReg::ZERO);
    for b in 4..6 {
        s.set_pred_bit(0, b, true); // only row 1 is active
    }
    s.set_pred_bit(1, 0, true); // only column 0 is active
    step_word(&mut s, &mut m, 0xc090_2000).unwrap();
    assert_eq!(
        read_za_lane(&s, 4, 0, SveSize::S),
        0x1000,
        "row 1, column 0"
    );
    assert_eq!(
        read_za_lane(&s, 4, 4, SveSize::S),
        0,
        "column 1 is inactive"
    );
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0, "row 0 is inactive");
}

#[test]
fn sme_addha_addva_d_use_64bit_elements() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z2 = rox_state::ZReg::ZERO;
    for e in 0..8u32 {
        z2.set_lane(SveSize::D, e, 0x2000 + u64::from(e));
    }
    s.set_zr(2, z2);
    s.set_pred(3, PReg::ALL);
    s.set_pred(4, PReg::ALL);

    // ADDHA za2.d, p3/m, p4/m, z2.d (FEAT_SME_I16I64).
    step_word(&mut s, &mut m, 0xc0d0_8c42).unwrap();
    for r in 0..8u32 {
        for c in 0..8u32 {
            assert_eq!(
                read_za_lane(&s, 2 + 8 * r, 8 * c, SveSize::D),
                0x2000 + u64::from(c),
                "addha.d row {r} column {c}"
            );
        }
    }
    // ADDVA za2.d, p3/m, p4/m, z2.d.
    s.za.clear();
    step_word(&mut s, &mut m, 0xc0d1_8c42).unwrap();
    for r in 0..8u32 {
        assert_eq!(
            read_za_lane(&s, 2 + 8 * r, 0, SveSize::D),
            0x2000 + u64::from(r),
            "addva.d row {r}"
        );
    }
}

#[test]
fn sme_integer_outer_product_uses_the_architectural_32bit_tile_layout() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z1 = rox_state::ZReg::ZERO;
    let mut z2 = rox_state::ZReg::ZERO;
    for e in 0..64u32 {
        z1.set_lane(SveSize::B, e, u64::from(e));
        z2.set_lane(SveSize::B, e, 1);
    }
    s.set_zr(1, z1);
    s.set_zr(2, z2);
    s.set_pred(0, PReg::ALL);
    s.set_pred(1, PReg::ALL);

    // SMOPA za0.s, p0/m, p1/m, z1.b, z2.b.
    step_word(&mut s, &mut m, 0xa082_2020).unwrap();
    for r in 0..16u32 {
        for c in 0..16u32 {
            assert_eq!(
                read_za_lane(&s, 4 * r, 4 * c, SveSize::S),
                16 * u64::from(r) + 6,
                "row {r} column {c}"
            );
        }
    }
    // Only horizontal tile rows (ZA row 0 mod 4 for ZA0.S) are written.
    for row in 1..4u32 {
        assert_eq!(s.za.row(row), &[0u8; 64][..], "row {row}");
    }
    assert_eq!(s.za.row(5), &[0u8; 64][..]);
}

#[test]
fn sme_integer_outer_product_predicates_per_source_element() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z1 = rox_state::ZReg::ZERO;
    let mut z2 = rox_state::ZReg::ZERO;
    for e in 0..64u32 {
        z1.set_lane(SveSize::B, e, 0xff);
        z2.set_lane(SveSize::B, e, 0xff);
    }
    s.set_zr(1, z1);
    s.set_zr(2, z2);
    // Row 1 contributes only its first two bytes; column 0 contributes all four.
    for b in 4..6 {
        s.set_pred_bit(0, b, true);
    }
    for b in 0..4 {
        s.set_pred_bit(1, b, true);
    }

    // SMOPA za0.s: two signed products, (-1) * (-1) each.
    step_word(&mut s, &mut m, 0xa082_2020).unwrap();
    assert_eq!(read_za_lane(&s, 4, 0, SveSize::S), 2, "row 1 column 0");
    assert_eq!(read_za_lane(&s, 4, 4, SveSize::S), 0, "column 1 inactive");
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0, "row 0 inactive");

    // UMOPA za0.s: the same bytes are 255 * 255.
    s.za.clear();
    step_word(&mut s, &mut m, 0xa1a2_2020).unwrap();
    assert_eq!(
        read_za_lane(&s, 4, 0, SveSize::S),
        2 * 255 * 255,
        "unsigned row 1 column 0"
    );

    // SMOPS wraps the subtraction into the 32-bit destination element.
    s.za.clear();
    let mut z3 = rox_state::ZReg::ZERO;
    let mut z4 = rox_state::ZReg::ZERO;
    for e in 0..64u32 {
        z3.set_lane(SveSize::B, e, 2);
        z4.set_lane(SveSize::B, e, 3);
    }
    s.set_zr(3, z3);
    s.set_zr(4, z4);
    s.set_pred(2, PReg::ALL);
    s.set_pred(3, PReg::ALL);
    // SMOPS za1.s, p2/m, p3/m, z3.b, z4.b.
    step_word(&mut s, &mut m, 0xa084_6871).unwrap();
    assert_eq!(
        read_za_lane(&s, 1, 0, SveSize::S),
        0u64.wrapping_sub(4 * 2 * 3) & 0xffff_ffff,
        "wrapping subtract"
    );
}

#[test]
fn sme_integer_outer_product_64bit_tile_from_halfwords() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z5 = rox_state::ZReg::ZERO;
    let mut z6 = rox_state::ZReg::ZERO;
    for e in 0..32u32 {
        z5.set_lane(SveSize::H, e, u64::from(e) + 1);
        z6.set_lane(SveSize::H, e, 1);
    }
    s.set_zr(5, z5);
    s.set_zr(6, z6);
    s.set_pred(4, PReg::ALL);
    s.set_pred(5, PReg::ALL);

    // SMOPA za2.d, p4/m, p5/m, z5.h, z6.h (FEAT_SME_I16I64).
    step_word(&mut s, &mut m, 0xa0c6_b0a2).unwrap();
    for r in 0..8u32 {
        for c in 0..8u32 {
            assert_eq!(
                read_za_lane(&s, 2 + 8 * r, 8 * c, SveSize::D),
                16 * u64::from(r) + 10,
                "row {r} column {c}"
            );
        }
    }

    // UMOPS za3.d, p6/m, p7/m, z7.h, z8.h treats 0xffff as 65535.
    s.za.clear();
    let mut z7 = rox_state::ZReg::ZERO;
    let mut z8 = rox_state::ZReg::ZERO;
    for e in 0..32u32 {
        z7.set_lane(SveSize::H, e, 0xffff);
        z8.set_lane(SveSize::H, e, 0xffff);
    }
    s.set_zr(7, z7);
    s.set_zr(8, z8);
    s.set_pred(6, PReg::ALL);
    s.set_pred(7, PReg::ALL);
    step_word(&mut s, &mut m, 0xa1e8_f8f3).unwrap();
    assert_eq!(
        read_za_lane(&s, 3, 0, SveSize::D),
        0u64.wrapping_sub(4 * 65535 * 65535),
        "unsigned subtract"
    );
}

#[test]
fn sme_sumopa_and_usmopa_mix_the_source_signedness() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    // 0xff is -1 as a signed byte and 255 as an unsigned one; 2 is 2 either way.
    let mut z1 = rox_state::ZReg::ZERO;
    let mut z2 = rox_state::ZReg::ZERO;
    for e in 0..64u32 {
        z1.set_lane(SveSize::B, e, 0xff);
        z2.set_lane(SveSize::B, e, 2);
    }
    s.set_zr(1, z1);
    s.set_zr(2, z2);
    s.set_pred(0, PReg::ALL);
    s.set_pred(1, PReg::ALL);

    // SUMOPA za0.s: four times (-1 * 2) = -8 into the 32-bit tile.
    step_word(&mut s, &mut m, 0xa0a2_2020).unwrap();
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0xffff_fff8);
    assert_eq!(read_za_lane(&s, 60, 60, SveSize::S), 0xffff_fff8);
    assert_eq!(s.za.row(1), &[0u8; 64][..], "only tile rows are written");

    // USMOPA za1.s: four times (255 * 2).
    step_word(&mut s, &mut m, 0xa182_2021).unwrap();
    assert_eq!(read_za_lane(&s, 1, 0, SveSize::S), 4 * 255 * 2);

    // SUMOPS za2.s subtracts the signed-by-unsigned product.
    step_word(&mut s, &mut m, 0xa0a2_2032).unwrap();
    assert_eq!(read_za_lane(&s, 2, 0, SveSize::S), 8);
    // USMOPS za3.s subtracts the unsigned-by-signed product.
    step_word(&mut s, &mut m, 0xa182_2033).unwrap();
    assert_eq!(
        read_za_lane(&s, 3, 0, SveSize::S),
        0u64.wrapping_sub(4 * 255 * 2) & 0xffff_ffff
    );

    // The same mixes at the FEAT_SME_I16I64 64-bit destination with 16-bit sources.
    s.za.clear();
    let mut z1 = rox_state::ZReg::ZERO;
    let mut z2 = rox_state::ZReg::ZERO;
    for e in 0..32u32 {
        z1.set_lane(SveSize::H, e, 0xffff); // -1 signed, 65535 unsigned
        z2.set_lane(SveSize::H, e, 2);
    }
    s.set_zr(1, z1);
    s.set_zr(2, z2);
    step_word(&mut s, &mut m, 0xa0e2_2021).unwrap(); // SUMOPA za1.d
    assert_eq!(read_za_lane(&s, 1, 0, SveSize::D), 0xffff_ffff_ffff_fff8);
    step_word(&mut s, &mut m, 0xa1c2_2022).unwrap(); // USMOPA za2.d
    assert_eq!(read_za_lane(&s, 2, 0, SveSize::D), 4 * 65535 * 2);
    step_word(&mut s, &mut m, 0xa0e2_2033).unwrap(); // SUMOPS za3.d
    assert_eq!(read_za_lane(&s, 3, 0, SveSize::D), 8);
    step_word(&mut s, &mut m, 0xa1c2_2034).unwrap(); // USMOPS za4.d
    assert_eq!(
        read_za_lane(&s, 4, 0, SveSize::D),
        0u64.wrapping_sub(4 * 65535 * 2)
    );
}

/// Set one bf16 (16-bit) element of a vector register.
fn set_bf16_lane(s: &mut CpuState, z: u8, lane: u32, bits: u16) {
    let mut value = s.zr(z);
    value.set_lane(SveSize::H, lane, u64::from(bits));
    s.set_zr(z, value);
}

#[test]
fn sme_bfmopa_widening_dot_products() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    // BFMOPA widens each bf16 and performs a two-way dot product per destination element:
    // ZA[r][c] += Zn[2r]*Zm[2c] + Zn[2r+1]*Zm[2c+1].
    s.set_zr(1, rox_state::ZReg::ZERO);
    s.set_zr(2, rox_state::ZReg::ZERO);
    for lane in 0..32u32 {
        set_bf16_lane(&mut s, 1, lane, 0x3f80); // 1.0
        set_bf16_lane(&mut s, 2, lane, 0x4000); // 2.0
    }
    s.set_pred(0, PReg::ALL);
    s.set_pred(1, PReg::ALL);
    step_word(&mut s, &mut m, 0x8182_2020).unwrap(); // BFMOPA za0.s, p0/m, p1/m, z1.h, z2.h
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0x4080_0000, "1*2 + 1*2");
    assert_eq!(read_za_lane(&s, 60, 60, SveSize::S), 0x4080_0000);

    // BFMOPS negates the row (Zn) elements: -(1*2) + -(1*2) = -4.0.
    step_word(&mut s, &mut m, 0x8182_2031).unwrap(); // BFMOPS za1.s
    assert_eq!(read_za_lane(&s, 1, 0, SveSize::S), 0xc080_0000);

    // Different pairs per row and column: 1.0*3.0 + 2.0*4.0 = 11.0.
    for lane in 0..32u32 {
        set_bf16_lane(&mut s, 1, lane, if lane % 2 == 0 { 0x3f80 } else { 0x4000 });
        set_bf16_lane(&mut s, 2, lane, if lane % 2 == 0 { 0x4040 } else { 0x4080 });
    }
    s.za.clear();
    step_word(&mut s, &mut m, 0x8182_2020).unwrap();
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0x4130_0000, "1*3 + 2*4");
    assert_eq!(read_za_lane(&s, 4, 4, SveSize::S), 0x4130_0000);

    // The BFDotAdd rounding: acc 1.0 plus (1.0*1.0) + (1.0*2^-25) is 2 + 2^-22 after the
    // two round-to-odd steps, i.e. 0x4000_0001.
    let mut one = rox_state::ZReg::ZERO;
    let mut mixed = rox_state::ZReg::ZERO;
    for lane in 0..32u32 {
        one.set_lane(SveSize::H, lane, 0x3f80); // 1.0
        mixed.set_lane(
            SveSize::H,
            lane,
            if lane % 2 == 0 { 0x3f80 } else { 0x3300 },
        );
    }
    s.set_zr(5, one);
    s.set_zr(6, mixed); // 2^-25 is 0x3300 in bf16
    s.za.clear();
    write_za_lane(&mut s, 0, 0, SveSize::S, 0x3f80_0000);
    step_word(&mut s, &mut m, 0x8186_20a0).unwrap(); // BFMOPA za0.s, p0/m, p1/m, z5.h, z6.h
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0x4000_0001);
    assert_eq!(
        read_za_lane(&s, 4, 4, SveSize::S),
        0x3f80_0001,
        "no accumulator"
    );
}

#[test]
fn sme_bfmopa_predicates_each_16bit_source_element() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    // Zn: row 0 pair (1.0, 2.0), row 1 pair (3.0, 4.0); Zm: column 0 (10.0, 20.0),
    // column 1 (30.0, 40.0).
    s.set_zr(3, rox_state::ZReg::ZERO);
    s.set_zr(4, rox_state::ZReg::ZERO);
    for (lane, value) in [(0u32, 0x3f80u16), (1, 0x4000), (2, 0x4040), (3, 0x4080)] {
        set_bf16_lane(&mut s, 3, lane, value);
    }
    for (lane, value) in [(0u32, 0x4120u16), (1, 0x41a0), (2, 0x41f0), (3, 0x4220)] {
        set_bf16_lane(&mut s, 4, lane, value);
    }
    // Row predicates (p2): row 0 both active, row 1 only the second element, row 2 neither.
    s.set_pred(2, PReg::ZERO);
    for bit in [0, 2, 6] {
        s.set_pred_bit(2, bit, true);
    }
    // Column predicates (p3): column 0 both active, column 1 only the first element,
    // column 2 neither.
    s.set_pred(3, PReg::ZERO);
    for bit in [0, 2, 4] {
        s.set_pred_bit(3, bit, true);
    }
    // Seed the destination elements that must remain untouched.
    write_za_lane(&mut s, 2 + 4, 4, SveSize::S, 0xdead_beef);
    write_za_lane(&mut s, 2 + 8, 0, SveSize::S, 0xdead_beef);
    write_za_lane(&mut s, 2, 8, SveSize::S, 0xdead_beef);

    step_word(&mut s, &mut m, 0x8184_6862).unwrap(); // BFMOPA za2.s, p2/m, p3/m, z3.h, z4.h
    assert_eq!(
        read_za_lane(&s, 2, 0, SveSize::S),
        0x4248_0000,
        "1*10 + 2*20"
    );
    assert_eq!(
        read_za_lane(&s, 2, 4, SveSize::S),
        0x41f0_0000,
        "1*30 + 2*0"
    );
    assert_eq!(
        read_za_lane(&s, 6, 0, SveSize::S),
        0x42a0_0000,
        "0*10 + 4*20"
    );
    assert_eq!(
        read_za_lane(&s, 6, 4, SveSize::S),
        0xdead_beef,
        "no active pair leaves the element alone"
    );
    assert_eq!(read_za_lane(&s, 10, 0, SveSize::S), 0xdead_beef);
    assert_eq!(read_za_lane(&s, 2, 8, SveSize::S), 0xdead_beef);

    // BFMOPS negates both (active) row elements.
    s.za.clear();
    step_word(&mut s, &mut m, 0x8184_6873).unwrap(); // BFMOPS za3.s
    assert_eq!(
        read_za_lane(&s, 3, 0, SveSize::S),
        0xc248_0000,
        "-1*10 + -2*20"
    );
    assert_eq!(
        read_za_lane(&s, 7, 0, SveSize::S),
        0xc2a0_0000,
        "-0*10 + -4*20"
    );
}

#[test]
fn sme_addha_addva_d_addresses_all_eight_tiles() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z1 = rox_state::ZReg::ZERO;
    for e in 0..8u32 {
        z1.set_lane(SveSize::D, e, 0x3000 + u64::from(e));
    }
    s.set_zr(1, z1);
    s.set_pred(2, PReg::ALL);
    s.set_pred(3, PReg::ALL);

    // ADDHA za5.d (the encoded tile number uses all three bits) and ADDVA za7.d.
    step_word(&mut s, &mut m, 0xc0d0_6825).unwrap();
    for r in 0..8u32 {
        for c in 0..8u32 {
            assert_eq!(
                read_za_lane(&s, 5 + 8 * r, 8 * c, SveSize::D),
                0x3000 + u64::from(c),
                "addha.d za5 row {r} column {c}"
            );
        }
    }
    step_word(&mut s, &mut m, 0xc0d1_6827).unwrap();
    for r in 0..8u32 {
        assert_eq!(
            read_za_lane(&s, 7 + 8 * r, 0, SveSize::D),
            0x3000 + u64::from(r),
            "addva.d za7 row {r}"
        );
    }
}

#[test]
fn sme_addha_and_outer_products_require_sm_and_za() {
    let words = [0xc090_2000u32, 0xa082_2020, 0xc0d0_8c42, 0xa0c6_b0a2];
    for word in words {
        // Neither streaming mode nor ZA.
        let mut s = new_state();
        let mut m = mem();
        assert!(
            matches!(step_word(&mut s, &mut m, word), Err(Trap::Undefined { .. })),
            "no SM/ZA: {word:#010x}"
        );
        // Streaming without ZA.
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(
            matches!(step_word(&mut s, &mut m, word), Err(Trap::Undefined { .. })),
            "no ZA: {word:#010x}"
        );
        // ZA without streaming mode.
        let both = u64::from(SVCR_SM | SVCR_ZA);
        s.write_svcr(0, both);
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert!(
            matches!(step_word(&mut s, &mut m, word), Err(Trap::Undefined { .. })),
            "no SM: {word:#010x}"
        );
    }
}

#[test]
fn sme_fp_outer_product_accumulates_with_one_rounding_step() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z0 = rox_state::ZReg::ZERO;
    let mut z1 = rox_state::ZReg::ZERO;
    for e in 0..16u32 {
        z0.set_lane(SveSize::S, e, u64::from(1.5f32.to_bits()));
        z1.set_lane(SveSize::S, e, u64::from(2.0f32.to_bits()));
    }
    s.set_zr(0, z0);
    s.set_zr(1, z1);
    s.set_pred(0, PReg::ALL);
    s.set_pred(1, PReg::ALL);
    write_za_lane(&mut s, 0, 0, SveSize::S, u64::from(3.0f32.to_bits()));

    // FMOPA za0.s, p0/m, p1/m, z0.s, z1.s.
    step_word(&mut s, &mut m, 0x8081_2000).unwrap();
    assert_eq!(
        read_za_lane(&s, 0, 0, SveSize::S),
        u64::from(6.0f32.to_bits()),
        "accumulating element"
    );
    assert_eq!(
        read_za_lane(&s, 4, 4, SveSize::S),
        u64::from(3.0f32.to_bits()),
        "fresh element"
    );

    // FMOPS flips the sign of Zn: -1.5 * 2 + 3 = +0.0.
    write_za_lane(&mut s, 0, 0, SveSize::S, u64::from(3.0f32.to_bits()));
    step_word(&mut s, &mut m, 0x8081_2010).unwrap();
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0, "FMOPS zero");
    assert_eq!(s.fpsr, 0, "outer products do not update FPSR");
}

#[test]
fn sme_fp_outer_product_honours_fpcr_dn_and_selects_elements() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z0 = rox_state::ZReg::ZERO;
    let mut z1 = rox_state::ZReg::ZERO;
    for e in 0..16u32 {
        z0.set_lane(SveSize::S, e, 0x7fc1_2345);
        z1.set_lane(SveSize::S, e, u64::from(1.0f32.to_bits()));
    }
    s.set_zr(0, z0);
    s.set_zr(1, z1);
    // Only row 1 and column 0 are active (one predicate bit per element).
    s.set_pred_bit(0, 4, true);
    s.set_pred_bit(1, 0, true);

    s.fpcr = FPCR_DN as u32;
    step_word(&mut s, &mut m, 0x8081_2000).unwrap();
    assert_eq!(
        read_za_lane(&s, 4, 0, SveSize::S),
        0x7fc0_0000,
        "FPCR.DN default NaN result"
    );
    assert_eq!(
        read_za_lane(&s, 0, 0, SveSize::S),
        0,
        "inactive row is untouched"
    );
    assert_eq!(
        read_za_lane(&s, 4, 4, SveSize::S),
        0,
        "inactive column is untouched"
    );

    // A signalling NaN also produces the default NaN and leaves FPSR alone.
    let mut z0 = rox_state::ZReg::ZERO;
    for e in 0..16u32 {
        z0.set_lane(SveSize::S, e, 0x7f80_0001);
    }
    s.set_zr(0, z0);
    s.set_pred(0, PReg::ALL);
    s.set_pred(1, PReg::ALL);
    s.fpcr = FPCR_DN as u32;
    s.fpsr = 0;
    step_word(&mut s, &mut m, 0x8081_2000).unwrap();
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0x7fc0_0000);
    assert_eq!(s.fpsr, 0, "SME outer products do not accumulate FPSR flags");
}

#[test]
fn sme_fp_outer_product_64bit_form() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z2 = rox_state::ZReg::ZERO;
    let mut z3 = rox_state::ZReg::ZERO;
    for e in 0..8u32 {
        z2.set_lane(SveSize::D, e, 1.5f64.to_bits());
        z3.set_lane(SveSize::D, e, 2.0f64.to_bits());
    }
    s.set_zr(2, z2);
    s.set_zr(3, z3);
    s.set_pred(3, PReg::ALL);
    s.set_pred(4, PReg::ALL);
    write_za_lane(&mut s, 2, 0, SveSize::D, 4.0f64.to_bits());

    // FMOPA za2.d, p3/m, p4/m, z2.d, z3.d.
    step_word(&mut s, &mut m, 0x80c3_8c42).unwrap();
    assert_eq!(
        read_za_lane(&s, 2, 0, SveSize::D),
        (1.5f64 * 2.0 + 4.0).to_bits(),
        "accumulating 64-bit element"
    );
    assert_eq!(
        read_za_lane(&s, 10, 8, SveSize::D),
        (1.5f64 * 2.0).to_bits(),
        "64-bit tile row 1 column 1"
    );

    // FMOPS za2.d: -1.5 * 2 + 4 = 1.0.
    write_za_lane(&mut s, 2, 0, SveSize::D, 4.0f64.to_bits());
    step_word(&mut s, &mut m, 0x80c3_8c52).unwrap();
    assert_eq!(read_za_lane(&s, 2, 0, SveSize::D), 1.0f64.to_bits());
}

#[test]
fn sme_fp_outer_products_require_sm_and_za() {
    for word in [0x8081_2000u32, 0x8081_2010, 0x80c3_8c42] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        let both = u64::from(SVCR_SM | SVCR_ZA);
        s.write_svcr(0, both);
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

fn read_za_q(s: &CpuState, row: u32, column: u32) -> u128 {
    let mut value = 0u128;
    for b in 0..16u32 {
        value |= u128::from(s.za.byte(row, column + b)) << (8 * b);
    }
    value
}

#[test]
fn sme_ldr_str_za_move_one_row_with_mul_vl_addressing() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut first = [0u8; 64];
    for (i, byte) in first.iter_mut().enumerate() {
        *byte = i as u8;
        m.write_u8(DATA + i as u64, *byte).unwrap();
    }
    s.set_xr(0, DATA);
    // LDR ZA[W12, 0], [X0].
    step_word(&mut s, &mut m, 0xe100_0000).unwrap();
    assert_eq!(s.za.row(0), &first[..]);

    // The immediate is both the row offset (13 + 2 = 15) and the address offset (2 * SVL).
    let mut second = [0u8; 64];
    for (i, byte) in second.iter_mut().enumerate() {
        *byte = 0x80u8.wrapping_add(i as u8);
        m.write_u8(DATA + 128 + i as u64, *byte).unwrap();
    }
    s.set_xr(3, DATA);
    s.set_xr(13, 13);
    step_word(&mut s, &mut m, 0xe100_2062).unwrap();
    assert_eq!(s.za.row(15), &second[..]);

    // STR ZA[W13, 2], [X3, #2, MUL VL] writes the same row back.
    s.za.row_mut(15).fill(0x5a);
    step_word(&mut s, &mut m, 0xe120_2062).unwrap();
    for i in 0..64u64 {
        assert_eq!(m.read_u8(DATA + 128 + i).unwrap(), 0x5a, "byte {i}");
    }

    // LDR/STR ZA only need PSTATE.ZA, not streaming mode.
    s.write_svcr(0, u64::from(SVCR_SM));
    assert!(s.za_enabled() && !s.streaming());
    s.za.row_mut(0).fill(0x33);
    s.set_xr(0, DATA);
    step_word(&mut s, &mut m, 0xe120_0000).unwrap();
    for i in 0..64u64 {
        assert_eq!(m.read_u8(DATA + i).unwrap(), 0x33, "non-streaming byte {i}");
    }
    step_word(&mut s, &mut m, 0xe100_0000).unwrap();
    assert_eq!(s.za.row(0), &[0x33u8; 64][..]);

    // A faulting load leaves ZA unchanged.
    s.set_xr(0, 0x000f_fff0);
    assert!(matches!(
        step_word(&mut s, &mut m, 0xe100_0000),
        Err(Trap::MemoryFault { .. })
    ));
    assert_eq!(s.za.row(0), &[0x33u8; 64][..]);
}

#[test]
fn sme_str_za_fault_probes_before_writing() {
    let mut m = FlatMemory::new(0x3000);
    let mut s = new_state();
    start_sme(&mut s);
    s.set_xr(0, 0x2ff0);
    s.za.row_mut(12).fill(0x77);
    // The 64-byte store crosses the end of memory; nothing may be written.
    assert!(matches!(
        step_word(&mut s, &mut m, 0xe120_0000),
        Err(Trap::MemoryFault { .. })
    ));
    for i in 0..16u64 {
        assert_eq!(m.read_u8(0x2ff0 + i).unwrap(), 0, "byte {i}");
    }
}

#[test]
fn sme_mova_q_horizontal_and_vertical_slices() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut z2 = rox_state::ZReg::ZERO;
    for e in 0..8u32 {
        z2.set_lane(SveSize::D, e, u64::from(e));
    }
    s.set_zr(2, z2);
    s.set_pred(0, PReg::ALL);
    s.set_xr(13, 0);

    // MOVA za5h.q[W13, 0], P0/M, Z2.Q with slice 0.
    step_word(&mut s, &mut m, 0xc0c1_2045).unwrap();
    for e in 0..4u32 {
        assert_eq!(
            read_za_q(&s, 5, e * 16),
            (u128::from(2 * e + 1) << 64) | u128::from(2 * e),
            "horizontal element {e}"
        );
    }
    // Slice 1 lands 16 rows later.
    s.set_xr(13, 1);
    step_word(&mut s, &mut m, 0xc0c1_2045).unwrap();
    for e in 0..4u32 {
        assert_eq!(
            read_za_q(&s, 21, e * 16),
            (u128::from(2 * e + 1) << 64) | u128::from(2 * e),
            "slice 1 element {e}"
        );
    }

    // MOVA Z2.Q, P0/M, za5h.q[W13, 0] merges inactive lanes.
    let mut old = rox_state::ZReg::ZERO;
    for e in 0..8u32 {
        old.set_lane(SveSize::D, e, 0xdead_0000 + u64::from(e));
    }
    s.set_zr(2, old);
    s.set_xr(13, 0);
    s.set_pred(0, PReg::ZERO);
    s.set_pred_bit(0, 16, true); // only quadword element 1 is active
    step_word(&mut s, &mut m, 0xc0c3_20a2).unwrap();
    assert_eq!(s.z_lane(2, SveSize::D, 0), 0xdead_0000, "inactive lane 0");
    assert_eq!(s.z_lane(2, SveSize::D, 1), 0xdead_0001, "inactive lane 1");
    assert_eq!(s.z_lane(2, SveSize::D, 2), 2, "active quadword element 1");
    assert_eq!(s.z_lane(2, SveSize::D, 3), 3, "active quadword element 1");
    assert_eq!(s.z_lane(2, SveSize::D, 4), 0xdead_0004, "inactive lane 4");

    // Vertical slice 3 puts element e in row 5 + 16e at column 48.
    s.za.clear();
    s.set_zr(2, z2);
    s.set_pred(0, PReg::ALL);
    s.set_xr(13, 3);
    step_word(&mut s, &mut m, 0xc0c1_a045).unwrap();
    for e in 0..4u32 {
        assert_eq!(
            read_za_q(&s, 5 + 16 * e, 48),
            (u128::from(2 * e + 1) << 64) | u128::from(2 * e),
            "vertical element {e}"
        );
    }
}

#[test]
fn sme_ld1q_st1q_scaled_addressing_and_predicates() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    let mut pattern = [0u8; 128];
    for (i, byte) in pattern.iter_mut().enumerate() {
        *byte = i as u8;
        m.write_u8(DATA + i as u64, *byte).unwrap();
    }
    s.set_pred(0, PReg::ALL);
    s.set_xr(0, DATA);
    s.set_xr(1, 0);

    // LD1Q {za5h.q[W12, 0]}, P0/Z, [X0, X1, LSL #4].
    step_word(&mut s, &mut m, 0xe1c1_0005).unwrap();
    assert_eq!(s.za.row(5), &pattern[..64]);

    // Only element 0 active: the rest of the slice is zeroed, not merged.
    s.za.row_mut(5).fill(0xff);
    s.set_pred(0, PReg::ZERO);
    s.set_pred_bit(0, 0, true);
    step_word(&mut s, &mut m, 0xe1c1_0005).unwrap();
    for (i, &byte) in pattern.iter().enumerate().take(64) {
        let expected = if i < 16 { byte } else { 0 };
        assert_eq!(s.za.byte(5, i as u32), expected, "zeroed byte {i}");
    }

    // [X0, X1, LSL #4] adds Xm * 16 to the address.
    s.set_xr(1, 1);
    s.set_pred(0, PReg::ALL);
    step_word(&mut s, &mut m, 0xe1c1_0005).unwrap();
    for e in 0..4u32 {
        assert_eq!(
            read_za_q(&s, 5, e * 16),
            u128::from_le_bytes(
                pattern[(16 + e as usize * 16)..(32 + e as usize * 16)]
                    .try_into()
                    .unwrap()
            ),
            "element {e}"
        );
    }

    // ST1Q {za5h.q[W12, 0]}, P0, [X0, X1, LSL #4].
    let out = 0x4000;
    s.set_xr(0, out);
    s.set_xr(1, 0);
    s.za.row_mut(5).fill(0x6b);
    step_word(&mut s, &mut m, 0xe1e1_0005).unwrap();
    for i in 0..64u64 {
        assert_eq!(m.read_u8(out + i).unwrap(), 0x6b, "stored byte {i}");
    }
}

#[test]
fn sme_quadword_and_za_memory_requirements() {
    // MOVA .Q and LD1Q require both SM and ZA.
    for word in [0xc0c1_2045u32, 0xe1c1_0005] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        let both = u64::from(SVCR_SM | SVCR_ZA);
        s.write_svcr(0, both);
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }

    // LDR/STR ZA need ZA only.
    for word in [0xe100_0000u32, 0xe120_0000] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(0, u64::from(SVCR_SM));
        s.write_svcr(u64::from(SVCR_ZA), u64::from(SVCR_ZA));
        assert!(!s.streaming() && s.za_enabled());
        step_word(&mut s, &mut m, word).unwrap();
    }
}

#[test]
fn streaming_mode_parenthesises_sve_predicate_widths() {
    let mut s = new_state();
    let mut m = mem();
    // Non-streaming: PTRUE builds 32 byte-lane bits at the reset 256-bit VL.
    step_word(&mut s, &mut m, ptrue_word(SveSize::B, 0, 0b11111)).unwrap();
    assert_eq!(s.pred(0).count_ones(), 32);
    // Streaming: the same word builds 64 bits at SVL = 512.
    start_sme(&mut s);
    step_word(&mut s, &mut m, ptrue_word(SveSize::B, 0, 0b11111)).unwrap();
    assert_eq!(s.pred(0).count_ones(), 64);
    // Leaving streaming restores the non-streaming width.
    s.write_svcr(0, u64::from(SVCR_SM));
    step_word(&mut s, &mut m, ptrue_word(SveSize::B, 0, 0b11111)).unwrap();
    assert_eq!(s.pred(0).count_ones(), 32);
}

#[test]
fn sme_sysregs_are_readable_and_writable() {
    let mut s = new_state();
    let mut m = mem();
    // SMCR_EL1 resets to SVL = 512 bits with FA64 enabled, LEN = 3.
    step_word(&mut s, &mut m, 0xd538_12c0).unwrap(); // mrs x0, smcr_el1
    assert_eq!(s.xr(0), u64::from(SMCR_RESET));
    assert_eq!(s.svl_bits(), 512);

    // LEN = 0 selects 128 bits; MRS reports the raw LEN field, not the effective SVL.
    s.set_xr(0, 0);
    step_word(&mut s, &mut m, 0xd518_12c0).unwrap(); // msr smcr_el1, x0
    assert_eq!(s.svl_bits(), 128);
    step_word(&mut s, &mut m, 0xd538_12c0).unwrap();
    assert_eq!(s.xr(0), 0);

    // SMCR_EL3.LEN bounds the effective SVL, and its FA64 is required as well.
    s.set_smcr_el1(u64::from(SMCR_FA64) | 3);
    s.set_xr(0, u64::from(SMCR_FA64) | 1);
    step_word(&mut s, &mut m, 0xd51e_12c0).unwrap(); // msr smcr_el3, x0
    assert_eq!(s.svl_bits(), 256);
    step_word(&mut s, &mut m, 0xd53e_12c0).unwrap(); // mrs x0, smcr_el3
    assert_eq!(s.xr(0), u64::from(SMCR_FA64) | 1);
    s.set_smcr_el3(1);
    assert!(!s.fa64_enabled());
    s.set_smcr_el3(u64::from(SMCR_FA64) | 3);
    s.set_smcr_el1(0);
    assert!(!s.fa64_enabled());
    s.set_smcr_el1(3);
    assert!(!s.fa64_enabled());

    // SVCR_EL1 MRS/MSR has the same SM/ZA side effects as SMSTART/SMSTOP.
    s.set_z_lane(0, SveSize::B, 0, 0x5a);
    s.set_xr(0, u64::from(SVCR_SM | SVCR_ZA));
    step_word(&mut s, &mut m, 0xd51b_4240).unwrap(); // msr svcr, x0
    assert!(s.streaming() && s.za_enabled());
    assert_eq!(s.zr(0), rox_state::ZReg::ZERO, "SM transition clears Z");
    step_word(&mut s, &mut m, 0xd53b_4240).unwrap(); // mrs x0, svcr
    assert_eq!(s.xr(0), u64::from(SVCR_SM | SVCR_ZA));
    s.set_xr(0, 0);
    step_word(&mut s, &mut m, 0xd51b_4240).unwrap();
    assert!(!s.streaming() && !s.za_enabled());

    // ZCR_EL1 is readable/writable too, and does not disturb the streaming length.
    s.set_xr(0, 7);
    step_word(&mut s, &mut m, 0xd518_1200).unwrap(); // msr zcr_el1, x0
    step_word(&mut s, &mut m, 0xd538_1200).unwrap(); // mrs x0, zcr_el1
    assert_eq!(s.xr(0), 7);
    assert_eq!(s.vl_bits(), 1024);
    assert_eq!(s.svl_bits(), 512);

    // The ID registers project the persona: absent for a baseline state, present for SME.
    step_word(&mut s, &mut m, 0xd538_04a0).unwrap(); // mrs x0, id_aa64smfr0_el1
    assert_eq!(s.xr(0), 0);
    s.set_sme_persona(true);
    step_word(&mut s, &mut m, 0xd538_04a0).unwrap();
    assert_eq!(s.xr(0), ID_AA64SMFR0_IMPLEMENTED);
    step_word(&mut s, &mut m, 0xd538_0420).unwrap(); // mrs x0, id_aa64pfr1_el1
    assert_eq!(s.xr(0) & ID_AA64PFR1_SME, ID_AA64PFR1_SME_IMPLEMENTED);
}

#[test]
fn streaming_mode_traps_advsimd_without_fa64() {
    let mut s = new_state();
    let mut m = mem();
    // Disable FA64 in both SMCRs, then enter streaming mode with ZA.
    s.set_smcr_el1(3);
    s.set_smcr_el3(3);
    step_word(&mut s, &mut m, 0xd503_477f).unwrap(); // smstart
    assert!(s.streaming() && !s.fa64_enabled());

    // Advanced SIMD data processing and structure loads are UNDEFINED.
    for word in [0x4e22_8420u32, 0x4c40_7000, 0x0e03_2c00, 0x1e7e_0000] {
        s.pc = PC;
        assert!(
            matches!(step_word(&mut s, &mut m, word), Err(Trap::Undefined { .. })),
            "{word:#010x} must trap while streaming without FA64"
        );
    }
    // Scalar FP, SIMD&FP LDR/STR, element-zero moves and the whole SVE surface stay legal.
    for word in [
        0x1e62_2820u32, // fadd d0, d1, d2
        0x3dc0_0000,    // ldr q0, [x0]
        0x0e01_2c00,    // smov w0, v0.b[0]
        0x0e01_3c00,    // umov w0, v0.b[0]
        0x0e04_3c00,    // umov w0, v0.s[0]
        0x5ea1_d820,    // frecpe s0, s1
        0x5ea1_f820,    // frecpx s0, s1
        0x5e22_dc20,    // fmulx s0, s1, s2
        0x5e22_fc20,    // frecps s0, s1, s2
        0x0400_0020,    // add z0.b, p0/m, z0.b, z1.b
    ] {
        s.pc = PC;
        assert!(
            step_word(&mut s, &mut m, word).is_ok(),
            "{word:#010x} must remain legal while streaming without FA64"
        );
    }

    // Enabling FA64 in both registers makes the full A64 SIMD surface legal.
    s.set_smcr_el1(u64::from(SMCR_FA64) | 3);
    s.set_smcr_el3(u64::from(SMCR_FA64) | 3);
    for word in [0x4e22_8420u32, 0x4c40_7000, 0x0e03_2c00, 0x1e7e_0000] {
        s.pc = PC;
        assert!(
            step_word(&mut s, &mut m, word).is_ok(),
            "{word:#010x} must execute with FA64 enabled"
        );
    }

    // ZA alone (PSTATE.SM = 0) never restricts Advanced SIMD, even with FA64 cleared.
    s.set_smcr_el1(3);
    s.set_smcr_el3(3);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xd503_427f).unwrap(); // smstop sm
    step_word(&mut s, &mut m, 0xd503_457f).unwrap(); // smstart za
    assert!(!s.streaming() && s.za_enabled());
    s.pc = PC;
    assert!(step_word(&mut s, &mut m, 0x4e22_8420).is_ok());
}

// ---------------------------------------------------------------------------
// FEAT_SME2: ZT0 movement, LUTI2/LUTI4 and the two-way outer products.
// ---------------------------------------------------------------------------

/// Enable ZT0 access in both SMCRs (FEAT_SME2's CheckSMEZT0Enabled) and restore SVL = 512.
fn enable_zt0(s: &mut CpuState) {
    let value = u64::from(SMCR_EZT0 | SMCR_FA64 | 3);
    s.set_smcr_el1(value);
    s.set_smcr_el3(value);
    assert!(s.ezt0_enabled());
}

fn set_zt0_entry(s: &mut CpuState, index: usize, value: u32) {
    let start = index * 4;
    s.zt0.bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn sme2_zt0_memory_and_zero_round_trip() {
    let mut s = new_state();
    let mut m = mem();
    enable_zt0(&mut s);
    // ZT0 movement needs neither PSTATE.SM nor PSTATE.ZA.
    assert!(!s.streaming() && !s.za_enabled());
    for i in 0..64 {
        s.zt0.bytes[i] = (i as u8).wrapping_mul(7).wrapping_add(3);
    }
    s.set_xr(0, DATA);
    step_word(&mut s, &mut m, 0xe13f_8000).unwrap(); // str zt0, [x0]
    for i in 0..64 {
        assert_eq!(
            m.read_u8(DATA + i as u64).unwrap(),
            s.zt0.bytes[i],
            "stored byte {i}"
        );
    }

    s.zt0.clear();
    step_word(&mut s, &mut m, 0xe11f_8000).unwrap(); // ldr zt0, [x0]
    for i in 0..64 {
        assert_eq!(
            s.zt0.bytes[i],
            m.read_u8(DATA + i as u64).unwrap(),
            "loaded byte {i}"
        );
    }

    step_word(&mut s, &mut m, 0xc048_0001).unwrap(); // zero {zt0}
    assert_eq!(s.zt0.bytes, [0u8; 64]);

    // A fault in either direction leaves ZT0 and memory unchanged (the 64 bytes at the end
    // of the 64 KiB flat memory are only partially mapped).
    for i in 0..64 {
        s.zt0.bytes[i] = 0x5a;
    }
    s.set_xr(0, 0xfff0);
    s.zt0.bytes[0] = 0x11;
    assert!(step_word(&mut s, &mut m, 0xe13f_8000).is_err());
    assert_eq!(s.zt0.bytes[0], 0x11, "faulting store leaves ZT0 unchanged");
    s.zt0.bytes[0] = 0x22;
    assert!(step_word(&mut s, &mut m, 0xe11f_8000).is_err());
    assert_eq!(s.zt0.bytes[0], 0x22, "faulting load leaves ZT0 unchanged");
}

#[test]
fn sme2_zt0_requires_both_ezt0_bits() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    // Reset SMCR has EZT0 clear in both registers.
    assert!(!s.ezt0_enabled());
    for word in [
        0xe11f_8000u32, // ldr zt0, [x0]
        0xe13f_8000,    // str zt0, [x0]
        0xc048_0001,    // zero {zt0}
        0xc04f_03e0,    // movt zt0[0, mul vl], z0
        0xc0cc_0040,    // luti2 z0.b, zt0, z2[0]
    ] {
        s.pc = PC;
        assert!(
            matches!(step_word(&mut s, &mut m, word), Err(Trap::Undefined { .. })),
            "{word:#010x} must require EZT0"
        );
    }

    // One register is not enough: CheckSMEZT0Enabled requires both.
    s.set_smcr_el1(u64::from(SMCR_EZT0 | SMCR_FA64 | 3));
    assert!(!s.ezt0_enabled());
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc048_0001),
        Err(Trap::Undefined { .. })
    ));
    s.set_smcr_el3(u64::from(SMCR_EZT0 | SMCR_FA64 | 3));
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc048_0001).unwrap();
}

#[test]
fn sme2_movt_vector_copies_svl_sized_slots() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    enable_zt0(&mut s);
    let mut source = ZReg::ZERO;
    for e in 0..64u32 {
        source.set_lane(SveSize::B, e, u64::from((e as u8) ^ 0x5a));
    }
    s.set_zr(3, source);

    // Index zero zeroes ZT0 first, then copies the whole 512-bit slot.
    s.zt0.bytes = [0xcc; 64];
    step_word(&mut s, &mut m, 0xc04f_03e3).unwrap(); // movt zt0[0, mul vl], z3
    assert_eq!(s.zt0.bytes, source.to_bytes()[..64]);

    // Narrowing to SVL = 256 makes two 32-byte slots. A non-zero index preserves the bits it
    // does not address; the slot is imm MOD (512 / SVL).
    let narrow = u64::from(SMCR_EZT0 | SMCR_FA64 | 1);
    s.set_smcr_el1(narrow);
    s.set_smcr_el3(narrow);
    assert_eq!(s.svl_bits(), 256);
    s.zt0.bytes = [0xaa; 64];
    step_word(&mut s, &mut m, 0xc04f_13e3).unwrap(); // movt zt0[1, mul vl], z3
    assert_eq!(&s.zt0.bytes[..32], &[0xaa; 32]);
    assert_eq!(&s.zt0.bytes[32..], &source.to_bytes()[..32]);

    // imm = 2 maps to slot 0 by the modulo, and still preserves the unaddressed upper slot.
    s.zt0.bytes = [0xaa; 64];
    step_word(&mut s, &mut m, 0xc04f_23e3).unwrap(); // movt zt0[2, mul vl], z3
    assert_eq!(&s.zt0.bytes[..32], &source.to_bytes()[..32]);
    assert_eq!(&s.zt0.bytes[32..], &[0xaa; 32]);

    // The vector MOVT is streaming-only.
    s.pc = PC;
    step_word(&mut s, &mut m, 0xd503_447f).unwrap(); // smstop za
    step_word(&mut s, &mut m, 0xd503_427f).unwrap(); // smstop sm
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc04f_03e3),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_scalar_movt_is_debug_only() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    enable_zt0(&mut s);
    s.zt0.bytes[0] = 0x5a;
    s.set_xr(0, 0x1122_3344_5566_7788);
    // MOVT ZT0[offs], Xt and MOVT Xt, ZT0[offs] are architecturally UNDEFINED in Non-debug
    // state, and rox has no Debug-state model.
    for word in [
        0xc04e_03e0u32, // movt zt0[0], x0
        0xc04e_73e0,    // movt zt0[56], x0
        0xc04c_03e0,    // movt x0, zt0[0]
        0xc04c_73e0,    // movt x0, zt0[56]
    ] {
        s.pc = PC;
        assert!(
            matches!(step_word(&mut s, &mut m, word), Err(Trap::Undefined { .. })),
            "{word:#010x} is debug-only"
        );
    }
    assert_eq!(s.zt0.bytes[0], 0x5a);
    assert_eq!(s.xr(0), 0x1122_3344_5566_7788);
}

#[test]
fn sme2_luti2_single_uses_packed_2bit_indices() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    enable_zt0(&mut s);
    for i in 0..16 {
        set_zt0_entry(&mut s, i, 0x100 + i as u32);
    }

    // LUTI2 z0.b, zt0, z2[0]: segment 0, base 0. Every destination element consumes one
    // 2-bit index from z2.
    let mut indexes = ZReg::ZERO;
    for e in 0..64usize {
        let bit = 2 * e;
        indexes.words[bit / 64] |= ((e as u64) & 3) << (bit % 64);
    }
    s.set_zr(2, indexes);
    step_word(&mut s, &mut m, 0xc0cc_0040).unwrap();
    for e in 0..64u32 {
        assert_eq!(
            s.zr(0).lane(SveSize::B, e),
            u64::from((e & 3) as u8),
            "lane {e}"
        );
    }

    // Index 15 reduces modulo 4 segments; the base moves to index 192, still inside the 512-bit
    // source vector.
    let mut indexes = ZReg::ZERO;
    for e in 0..64usize {
        let field = 192 + e;
        let bit = 2 * field;
        indexes.words[bit / 64] |= ((e as u64) & 3) << (bit % 64);
    }
    s.set_zr(2, indexes);
    step_word(&mut s, &mut m, 0xc0cf_c040).unwrap(); // luti2 z0.b, zt0, z2[15]
    for e in 0..64u32 {
        assert_eq!(s.zr(0).lane(SveSize::B, e), u64::from((e & 3) as u8));
    }
}

#[test]
fn sme2_luti2_two_register_segment_and_luti4_four_register() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    enable_zt0(&mut s);
    for i in 0..16 {
        set_zt0_entry(&mut s, i, 0x3000_0000 + i as u32);
    }

    // LUTI2 {z4.h-z5.h}, zt0, z6[3]: four segments of two destination registers, each
    // destination consuming 32 halfword elements from a 32-index source segment.
    let mut indexes = ZReg::ZERO;
    for r in 0..2usize {
        let base = (3 * 2 + r) * 32;
        for e in 0..32usize {
            let bit = (base + e) * 2;
            indexes.words[bit / 64] |= ((e as u64) & 3) << (bit % 64);
        }
    }
    s.set_zr(6, indexes);
    step_word(&mut s, &mut m, 0xc08d_d0c4).unwrap();
    for r in 0..2u32 {
        for e in 0..32u32 {
            assert_eq!(
                s.zr(4 + r as u8).lane(SveSize::H, e),
                u64::from((e & 3) as u16),
                "z{} lane {e}",
                4 + r
            );
        }
    }

    // LUTI4 {z0.h-z3.h}, zt0, z2[1]: one 32-index segment shared by four destination
    // registers, with 4-bit indices.
    let mut indexes = ZReg::ZERO;
    for r in 0..4usize {
        for e in 0..32usize {
            let bit = (r * 32 + e) * 4;
            indexes.words[bit / 64] |= ((e as u64) & 0xf) << (bit % 64);
        }
    }
    s.set_zr(2, indexes);
    step_word(&mut s, &mut m, 0xc08b_9040).unwrap();
    for r in 0..4u32 {
        for e in 0..32u32 {
            assert_eq!(
                s.zr(r as u8).lane(SveSize::H, e),
                u64::from((e & 0xf) as u16),
                "z{r} lane {e}"
            );
        }
    }
}

#[test]
fn sme2_luti4_single_and_two_register_forms() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    enable_zt0(&mut s);
    for i in 0..16 {
        set_zt0_entry(&mut s, i, 0x4000_0010 + i as u32);
    }

    // LUTI4 z5.s, zt0, z7[3]: eight four-word destination segments, 16 elements each.
    let mut indexes = ZReg::ZERO;
    for e in 0..16usize {
        let bit = (3 * 16 + e) * 4;
        indexes.words[bit / 64] |= ((e as u64) & 0xf) << (bit % 64);
    }
    s.set_zr(7, indexes);
    step_word(&mut s, &mut m, 0xc0ca_e0e5).unwrap();
    for e in 0..16u32 {
        assert_eq!(
            s.zr(5).lane(SveSize::S, e),
            u64::from(0x4000_0010u32 + (e & 0xf)),
            "lane {e}"
        );
    }

    // LUTI4 {z0.b-z1.b}, zt0, z2[3]: one segment shared by two byte destinations.
    let mut indexes = ZReg::ZERO;
    for r in 0..2usize {
        for e in 0..64usize {
            let bit = (r * 64 + e) * 4;
            indexes.words[bit / 64] |= ((e as u64) & 0xf) << (bit % 64);
        }
    }
    s.set_zr(2, indexes);
    step_word(&mut s, &mut m, 0xc08b_c040).unwrap();
    for r in 0..2u32 {
        for e in 0..64u32 {
            assert_eq!(
                s.zr(r as u8).lane(SveSize::B, e),
                u64::from((0x10 + (e & 0xf)) as u8),
                "z{r} lane {e}"
            );
        }
    }
}

#[test]
fn sme2_two_way_outer_product_matches_the_pseudocode() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    s.set_pred(0, PReg::ALL);
    s.set_pred(1, PReg::ALL);
    let mut zn = ZReg::ZERO;
    let mut zm = ZReg::ZERO;
    for e in 0..32u32 {
        zn.set_lane(SveSize::H, e, u64::from(e));
        zm.set_lane(SveSize::H, e, u64::from(100 + e));
    }
    s.set_zr(1, zn);
    s.set_zr(2, zm);
    step_word(&mut s, &mut m, 0xa082_2028).unwrap(); // smopa za0.s, p0/m, p1/m, z1.h, z2.h
    for row in 0..16u32 {
        for col in 0..16u32 {
            let expected = (u64::from(2 * row) * u64::from(100 + 2 * col)
                + u64::from(2 * row + 1) * u64::from(100 + 2 * col + 1))
                & 0xffff_ffff;
            assert_eq!(
                read_za_lane(&s, 4 * row, 4 * col, SveSize::S),
                expected,
                "za0.s[{row},{col}]"
            );
        }
    }

    // The predicate is per 16-bit source element: disabling term 0 of row 3 and term 1 of
    // column 5 leaves only the other term for those rows/columns, and no term at (3, 5).
    s.set_pred_bit(0, 3 * 4, false); // (2*3 + 0) * 2
    s.set_pred_bit(1, 5 * 4 + 2, false); // (2*5 + 1) * 2
    s.za.clear();
    s.pc = PC;
    step_word(&mut s, &mut m, 0xa082_2028).unwrap();
    let only_second = |row: u32, col: u32| -> u64 {
        (u64::from(2 * row + 1) * u64::from(100 + 2 * col + 1)) & 0xffff_ffff
    };
    let only_first = |row: u32, col: u32| -> u64 {
        (u64::from(2 * row) * u64::from(100 + 2 * col)) & 0xffff_ffff
    };
    assert_eq!(read_za_lane(&s, 4 * 3, 0, SveSize::S), only_second(3, 0));
    assert_eq!(read_za_lane(&s, 0, 4 * 5, SveSize::S), only_first(0, 5));
    assert_eq!(read_za_lane(&s, 4 * 3, 4 * 5, SveSize::S), 0);
}

#[test]
fn sme2_two_way_outer_product_signedness_and_subtract() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    for r in 2..4 {
        s.set_pred(r, PReg::ALL);
    }
    let mut all_ones = ZReg::ZERO;
    for e in 0..32u32 {
        all_ones.set_lane(SveSize::H, e, 0xffff);
    }
    s.set_zr(4, all_ones);
    s.set_zr(5, all_ones);
    // UMOPA treats 0xffff as 65535: two products add to 2 * 65535^2 mod 2^32.
    step_word(&mut s, &mut m, 0xa185_6889).unwrap(); // umopa za1.s, p2/m, p3/m, z4.h, z5.h
    let unsigned = (2u64 * 65535 * 65535) & 0xffff_ffff;
    assert_eq!(read_za_lane(&s, 1, 0, SveSize::S), unsigned);

    // SMOPA treats the same bits as -1, so the two products sum to 2.
    s.za.clear();
    s.pc = PC;
    step_word(&mut s, &mut m, 0xa085_6889).unwrap(); // smopa za1.s, p2/m, p3/m, z4.h, z5.h
    assert_eq!(read_za_lane(&s, 1, 0, SveSize::S), 2);

    // SMOPS subtracts the two-way dot product from the existing tile element.
    for r in 4..6 {
        s.set_pred(r, PReg::ALL);
    }
    let mut twos = ZReg::ZERO;
    let mut threes = ZReg::ZERO;
    for e in 0..32u32 {
        twos.set_lane(SveSize::H, e, 2);
        threes.set_lane(SveSize::H, e, 3);
    }
    s.set_zr(6, twos);
    s.set_zr(7, threes);
    write_za_lane(&mut s, 2, 0, SveSize::S, 10);
    step_word(&mut s, &mut m, 0xa087_b0da).unwrap(); // smops za2.s, p4/m, p5/m, z6.h, z7.h
    assert_eq!(
        read_za_lane(&s, 2, 0, SveSize::S),
        10u64.wrapping_sub(12) & 0xffff_ffff
    );

    // Both PSTATE.SM and PSTATE.ZA are required.
    s.pc = PC;
    step_word(&mut s, &mut m, 0xd503_447f).unwrap(); // smstop za
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xa085_6889),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_luti_and_movt_require_streaming_mode() {
    let mut s = new_state();
    let mut m = mem();
    enable_zt0(&mut s);
    assert!(!s.streaming());
    for word in [
        0xc0cc_0040u32, // luti2 z0.b, zt0, z2[0]
        0xc04f_03e3,    // movt zt0[0, mul vl], z3
    ] {
        s.pc = PC;
        assert!(
            matches!(step_word(&mut s, &mut m, word), Err(Trap::Undefined { .. })),
            "{word:#010x} is streaming-only"
        );
    }
}

// ---------------------------------------------------------------------------
// FEAT_SME2p1 multi-vector MOVA/MOVAZ, strided LUTI and FEAT_SME2p3/MOP4.
// ---------------------------------------------------------------------------

fn fill_z(s: &mut CpuState, reg: u8, size: SveSize, value: u64) {
    let mut z = ZReg::ZERO;
    for e in 0..lanes(size) {
        z.set_lane(size, e, value);
    }
    s.set_zr(reg, z);
}

fn set_index_bits(z: &mut ZReg, bit: usize, width: usize, value: u64) {
    for i in 0..width {
        if (value >> i) & 1 != 0 {
            let p = bit + i;
            z.words[p / 64] |= 1u64 << (p % 64);
        }
    }
}

fn set_stream_bits(zs: &mut [ZReg; 3], bit: usize, width: usize, value: u64) {
    for i in 0..width {
        if (value >> i) & 1 != 0 {
            let p = bit + i;
            let reg = p / 512;
            let offset = p % 512;
            zs[reg].words[offset / 64] |= 1u64 << (offset % 64);
        }
    }
}

#[test]
fn sme2p1_multi_vector_mova_and_movaz_execute() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);

    // Array to vector: SVL = 64 bytes, so a VGx4 group selects rows 0, 16, 32 and 48.
    for (row, value) in [(0u32, 0x10u8), (16, 0x20), (32, 0x30), (48, 0x40)] {
        s.za.set_byte(row, 0, value);
    }
    step_word(&mut s, &mut m, 0xc006_0c00).unwrap(); // mova {z0.d-z3.d}, za.d[w8, 0, vgx4]
    assert_eq!(s.zr(0).lane(SveSize::B, 0), 0x10);
    assert_eq!(s.zr(1).lane(SveSize::B, 0), 0x20);
    assert_eq!(s.zr(2).lane(SveSize::B, 0), 0x30);
    assert_eq!(s.zr(3).lane(SveSize::B, 0), 0x40);

    // MOVAZ reads the same rows and zeroes them.
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc006_0e00).unwrap(); // movaz {z0.d-z3.d}, za.d[w8, 0, vgx4]
    for row in [0u32, 16, 32, 48] {
        assert_eq!(s.za.byte(row, 0), 0);
    }

    // Vector to array writes the group back.
    for (reg, value) in [(0u8, 0x51u8), (1, 0x52), (2, 0x53), (3, 0x54)] {
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::B, 0, u64::from(value));
        s.set_zr(reg, z);
    }
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc004_0c00).unwrap(); // mova za.d[w8, 0, vgx4], {z0.d-z3.d}
    for (row, value) in [(0u32, 0x51u8), (16, 0x52), (32, 0x53), (48, 0x54)] {
        assert_eq!(s.za.byte(row, 0), value);
    }

    // Tile to vector, two-register vertical group: tile 1, slices 2 and 3.
    for e in 0..lanes(SveSize::H) {
        write_za_lane(&mut s, 1 + 2 * e, 4, SveSize::H, 0x1000 + u64::from(e));
        write_za_lane(&mut s, 1 + 2 * e, 6, SveSize::H, 0x2000 + u64::from(e));
    }
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc046_a0a0).unwrap(); // mova {z0.h-z1.h}, za1v.h[w13, 2:3]
    for e in 0..lanes(SveSize::H) {
        assert_eq!(s.zr(0).lane(SveSize::H, e), 0x1000 + u64::from(e));
        assert_eq!(s.zr(1).lane(SveSize::H, e), 0x2000 + u64::from(e));
    }

    // MOVAZ zeroes both slices after the read.
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc046_a2a0).unwrap(); // movaz {z0.h-z1.h}, za1v.h[w13, 2:3]
    for e in 0..lanes(SveSize::H) {
        assert_eq!(read_za_lane(&s, 1 + 2 * e, 4, SveSize::H), 0);
        assert_eq!(read_za_lane(&s, 1 + 2 * e, 6, SveSize::H), 0);
    }

    // Vector to tile, two-register vertical group.
    for (reg, base) in [(0u8, 0x3000u64), (1, 0x4000)] {
        let mut z = ZReg::ZERO;
        for e in 0..lanes(SveSize::H) {
            z.set_lane(SveSize::H, e, base + u64::from(e));
        }
        s.set_zr(reg, z);
    }
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc044_a005).unwrap(); // mova za1v.h[w13, 2:3], {z2.h-z3.h}
    for e in 0..lanes(SveSize::H) {
        assert_eq!(
            read_za_lane(&s, 1 + 2 * e, 4, SveSize::H),
            0x3000 + u64::from(e)
        );
        assert_eq!(
            read_za_lane(&s, 1 + 2 * e, 6, SveSize::H),
            0x4000 + u64::from(e)
        );
    }

    // MOVAZ single byte slice: tile 0 horizontal slice 5.
    for e in 0..lanes(SveSize::B) {
        s.za.set_byte(5, e, (e as u8).wrapping_add(1));
    }
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc002_02a0).unwrap(); // movaz z0.b, za0h.b[w12, 5]
    for e in 0..lanes(SveSize::B) {
        assert_eq!(
            s.zr(0).lane(SveSize::B, e),
            u64::from((e as u8).wrapping_add(1))
        );
        assert_eq!(s.za.byte(5, e), 0);
    }
}

#[test]
fn sme2p1_strided_luti_and_lutv2_execute() {
    let mut s = new_state();
    let mut m = mem();
    enable_zt0(&mut s);
    start_sme(&mut s);
    for i in 0..16 {
        set_zt0_entry(&mut s, i, 0x40 + i as u32);
    }

    // LUTI2 two-register strided B: Z0 and Z8, two-bit indices.
    let mut z7 = ZReg::ZERO;
    for e in 0..64usize {
        set_index_bits(&mut z7, e * 2, 2, (e % 4) as u64);
        set_index_bits(&mut z7, (64 + e) * 2, 2, (e % 4) as u64);
    }
    s.set_zr(7, z7);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc09c_40e0).unwrap(); // luti2 {z0.b, z8.b}, zt0, z7[0]
    for e in 0..64u32 {
        assert_eq!(s.zr(0).lane(SveSize::B, e), 0x40 + u64::from(e % 4));
        assert_eq!(s.zr(8).lane(SveSize::B, e), 0x40 + u64::from(e % 4));
    }

    // LUTI4 two-register strided B: four-bit indices.
    let mut z7 = ZReg::ZERO;
    for e in 0..64usize {
        set_index_bits(&mut z7, e * 4, 4, (e % 16) as u64);
        set_index_bits(&mut z7, (64 + e) * 4, 4, (e % 16) as u64);
    }
    s.set_zr(7, z7);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc09a_40e0).unwrap(); // luti4 {z0.b, z8.b}, zt0, z7[0]
    for e in 0..64u32 {
        assert_eq!(s.zr(0).lane(SveSize::B, e), 0x40 + u64::from(e % 16));
        assert_eq!(s.zr(8).lane(SveSize::B, e), 0x40 + u64::from(e % 16));
    }

    // FEAT_SME_LUTv2 four-register 8-bit consecutive: indices from Z2 and Z3.
    let mut z2 = ZReg::ZERO;
    let mut z3 = ZReg::ZERO;
    for idx in 0..256usize {
        let value = (idx % 16) as u64;
        if idx < 128 {
            set_index_bits(&mut z2, idx * 4, 4, value);
        } else {
            set_index_bits(&mut z3, (idx - 128) * 4, 4, value);
        }
    }
    s.set_zr(2, z2);
    s.set_zr(3, z3);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc08b_0040).unwrap(); // luti4 {z0.b-z3.b}, zt0, {z2-z3}
    for r in 0..4u32 {
        for e in 0..64u32 {
            assert_eq!(s.zr(r as u8).lane(SveSize::B, e), 0x40 + u64::from(e % 16));
        }
    }

    // The consecutive form wrote Z2 and Z3, so restore the index sources before the
    // strided form reuses them.
    let mut z2 = ZReg::ZERO;
    let mut z3 = ZReg::ZERO;
    for idx in 0..256usize {
        let value = (idx % 16) as u64;
        if idx < 128 {
            set_index_bits(&mut z2, idx * 4, 4, value);
        } else {
            set_index_bits(&mut z3, (idx - 128) * 4, 4, value);
        }
    }
    s.set_zr(2, z2);
    s.set_zr(3, z3);

    // Strided LUTv2 destinations: Z0, Z4, Z8 and Z12.
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc09b_0040).unwrap(); // luti4 {z0.b, z4.b, z8.b, z12.b}, zt0, {z2-z3}
    for r in 0..4u32 {
        for e in 0..64u32 {
            assert_eq!(
                s.zr(r as u8 * 4).lane(SveSize::B, e),
                0x40 + u64::from(e % 16)
            );
        }
    }
}

#[test]
fn sme2p3_luti6_table_executes() {
    let mut s = new_state();
    let mut m = mem();
    enable_zt0(&mut s);
    start_sme(&mut s);
    for i in 0..64 {
        s.zt0.bytes[i] = i as u8;
    }

    // Single destination: 64 six-bit indices from the bottom three quarters of Z0.
    let mut z0 = ZReg::ZERO;
    for e in 0..64usize {
        set_index_bits(&mut z0, e * 6, 6, (e % 64) as u64);
    }
    s.set_zr(0, z0);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc0c8_4000).unwrap(); // luti6 z0.b, zt0, z0
    for e in 0..64u32 {
        assert_eq!(s.zr(0).lane(SveSize::B, e), u64::from(e % 64));
    }

    // Four consecutive destinations: three source vectors supply 256 indices.
    let mut zs = [ZReg::ZERO; 3];
    for idx in 0..256usize {
        set_stream_bits(&mut zs, idx * 6, 6, (idx % 64) as u64);
    }
    s.set_zr(3, zs[0]);
    s.set_zr(4, zs[1]);
    s.set_zr(5, zs[2]);
    assert!(matches!(
        decode(0xc08a_0184, PC, &Persona::MAX).op,
        Op::SmeLuti6Table {
            nreg: 4,
            zd: 4,
            zn: 3,
            ..
        }
    ));
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc08a_0184).unwrap(); // luti6 {z4.b-z7.b}, zt0, {z3-z5}
    for r in 0..4u8 {
        for e in 0..64u32 {
            assert_eq!(s.zr(4 + r).lane(SveSize::B, e), u64::from(e));
        }
    }

    // Strided four-register destinations: Z19, Z23, Z27 and Z31. The four-register form
    // overwrote Z3-Z5, so repack the Z2-Z4 sources for this encoding.
    let mut zs = [ZReg::ZERO; 3];
    for idx in 0..256usize {
        set_stream_bits(&mut zs, idx * 6, 6, (idx % 64) as u64);
    }
    s.set_zr(2, zs[0]);
    s.set_zr(3, zs[1]);
    s.set_zr(4, zs[2]);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc09a_0113).unwrap(); // luti6 {z19.b, z23.b, z27.b, z31.b}, zt0, {z2-z4}
    for r in 0..4u8 {
        for e in 0..64u32 {
            assert_eq!(s.zr(19 + r * 4).lane(SveSize::B, e), u64::from(e));
        }
    }
}

#[test]
fn sme_mop4_integer_quarter_tile_outer_products() {
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    fill_z(&mut s, 2, SveSize::H, 2);
    fill_z(&mut s, 16, SveSize::H, 3);

    // 2-way SMOP4A: each 32-bit element is 2*2*3 = 12, across all four quarters.
    s.pc = PC;
    step_word(&mut s, &mut m, 0x8000_4048).unwrap(); // smop4a za0.s, z2.h, z16.h
    for (row, col) in [(0u32, 0u32), (32, 32), (60, 60)] {
        assert_eq!(read_za_lane(&s, row, col, SveSize::S), 12);
    }

    // 4-way SMOP4A byte sources: 4*2*3 = 24.
    s.za.clear();
    fill_z(&mut s, 2, SveSize::B, 2);
    fill_z(&mut s, 16, SveSize::B, 3);
    s.pc = PC;
    step_word(&mut s, &mut m, 0x8000_4040).unwrap(); // smop4a za0.s, z2.b, z16.b
    for (row, col) in [(0u32, 0u32), (32, 32), (60, 60)] {
        assert_eq!(read_za_lane(&s, row, col, SveSize::S), 24);
    }

    // 4-way H to D: 4*2*3 = 24 in the 64-bit tile.
    s.za.clear();
    fill_z(&mut s, 2, SveSize::H, 2);
    fill_z(&mut s, 16, SveSize::H, 3);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xa0c0_0048).unwrap(); // smop4a za0.d, z2.h, z16.h
    for (row, col) in [(0u32, 0u32), (32, 32), (56, 56)] {
        assert_eq!(read_za_lane(&s, row, col, SveSize::D), 24);
    }

    // Subtracting form: 100 - 12 = 88.
    s.za.clear();
    write_za_lane(&mut s, 0, 0, SveSize::S, 100);
    s.pc = PC;
    step_word(&mut s, &mut m, 0x8000_4058).unwrap(); // smop4s za0.s, z2.h, z16.h
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 88);

    // Unsigned 2-way form: 0xffff is 65535, so 2 * 65535^2 mod 2^32.
    s.za.clear();
    fill_z(&mut s, 2, SveSize::H, 0xffff);
    fill_z(&mut s, 16, SveSize::H, 0xffff);
    s.pc = PC;
    step_word(&mut s, &mut m, 0x8100_4048).unwrap(); // umop4a za0.s, z2.h, z16.h
    assert_eq!(
        read_za_lane(&s, 0, 0, SveSize::S),
        (2u64 * 65535 * 65535) & 0xffff_ffff
    );

    // Mixed signedness 4-way form: signed -1 by unsigned 255, four times.
    s.za.clear();
    fill_z(&mut s, 2, SveSize::B, 0xff);
    fill_z(&mut s, 16, SveSize::B, 0xff);
    s.pc = PC;
    step_word(&mut s, &mut m, 0x8020_4040).unwrap(); // sumop4a za0.s, z2.b, z16.b
    assert_eq!(
        read_za_lane(&s, 0, 0, SveSize::S),
        (-(4i64 * 255)) as u64 & 0xffff_ffff
    );

    // SM and ZA are both required.
    s.pc = PC;
    step_word(&mut s, &mut m, 0xd503_447f).unwrap(); // smstop za
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0x8000_4048),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_strided_multi_vector_load_store_and_nt_forms() {
    for len in [3u64, 1] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        let vl = s.svl_bytes() as usize;
        // All-active predicate-as-counter for the byte element size.
        s.set_pred(8, PReg::from_u32(0x8000 | 1));
        s.set_xr(0, DATA);
        for i in 0..2 * vl {
            m.write_u8(DATA + i as u64, (i as u8).wrapping_add(1))
                .unwrap();
        }

        // Two-register strided immediate form: z0 takes bytes 0..VL and z8 the next VL.
        s.pc = PC;
        step_word(&mut s, &mut m, 0xa140_0000).unwrap(); // ld1b {z0.b, z8.b}, pn8/z, [x0]
        for e in 0..vl as u32 {
            assert_eq!(
                s.zr(0).lane(SveSize::B, e),
                u64::from((e as u8).wrapping_add(1))
            );
            assert_eq!(
                s.zr(8).lane(SveSize::B, e),
                u64::from((vl as u8).wrapping_add(e as u8).wrapping_add(1))
            );
        }

        // Store the same two registers to a second buffer; the non-temporal form has the
        // same architectural effect.
        s.set_xr(1, DATA + 0x400);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xa160_0020).unwrap(); // st1b {z0.b, z8.b}, pn8, [x1]
        for i in 0..2 * vl {
            let expected = if i < vl {
                (i as u8).wrapping_add(1)
            } else {
                (vl as u8).wrapping_add((i - vl) as u8).wrapping_add(1)
            };
            assert_eq!(m.read_u8(DATA + 0x400 + i as u64).unwrap(), expected);
        }

        // Contiguous LDNT1B: the N bit is independent of the destination register number.
        s.set_xr(2, DATA);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xa040_0001).unwrap(); // ldnt1b {z0.b, z1.b}, pn8/z, [x2]
        for e in 0..vl as u32 {
            assert_eq!(
                s.zr(0).lane(SveSize::B, e),
                u64::from((e as u8).wrapping_add(1))
            );
        }
    }
}

#[test]
fn sme2_optional_fp_outer_products_and_predicates() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        let vl = s.svl_bytes();
        let dim_s = vl / 4;
        let dim_h = vl / 2;
        s.set_pred(0, PReg::ALL);
        s.set_pred(1, PReg::ALL);

        // FEAT_SME_F16F16 non-widening: 2.0 * 3.0 = 6.0 in the half-precision tile.
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 3, SveSize::H, 0x4200);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8183_2048).unwrap(); // fmopa za0.h, p0/m, p1/m, z2.h, z3.h
        assert_eq!(
            read_za_lane(&s, (dim_h - 1) * 2, (dim_h - 1) * 2, SveSize::H),
            0x4600
        );

        // FEAT_SME_B16B16 non-widening: the same product in bfloat16.
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 3, SveSize::H, 0x4040);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x81a3_2048).unwrap(); // bfmopa za0.h, p0/m, p1/m, z2.h, z3.h
        assert_eq!(
            read_za_lane(&s, (dim_h - 1) * 2, (dim_h - 1) * 2, SveSize::H),
            0x40c0
        );

        // FEAT_SME_F16F32 widening two-way dot product: 2*3 + 2*3 = 12.0.
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 3, SveSize::H, 0x4200);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x81a3_2040).unwrap(); // fmopa za0.s, p0/m, p1/m, z2.h, z3.h
        assert_eq!(
            read_za_lane(&s, (dim_s - 1) * 4, (dim_s - 1) * 4, SveSize::S),
            u64::from(12.0f32.to_bits())
        );

        // A partially active row pair treats the inactive halfword as +0.0.
        s.set_pred(0, PReg::ALL);
        let mut p0 = s.pred(0);
        p0.set_bit(2, false);
        s.set_pred(0, p0);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x81a3_2040).unwrap();
        assert_eq!(
            read_za_lane(&s, 0, 0, SveSize::S),
            u64::from(6.0f32.to_bits())
        );
        // With both pairs of the (0, 0) element inactive the destination is unchanged.
        let mut p0 = s.pred(0);
        p0.set_bit(0, false);
        s.set_pred(0, p0);
        let mut p1 = s.pred(1);
        p1.set_bit(0, false);
        p1.set_bit(2, false);
        s.set_pred(1, p1);
        write_za_lane(&mut s, 0, 0, SveSize::S, u64::from(99.0f32.to_bits()));
        s.pc = PC;
        step_word(&mut s, &mut m, 0x81a3_2040).unwrap();
        assert_eq!(
            read_za_lane(&s, 0, 0, SveSize::S),
            u64::from(99.0f32.to_bits())
        );
        s.set_pred(0, PReg::ALL);
        s.set_pred(1, PReg::ALL);

        // FEAT_SME_F8F16 and FEAT_SME_F8F32 with E4M3 sources selected by FPMR.
        crate::fpmr::write(&mut s, 0x9);
        fill_z(&mut s, 2, SveSize::B, 0x40);
        fill_z(&mut s, 3, SveSize::B, 0x44);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x80a3_2048).unwrap(); // fmopa za0.h, p0/m, p1/m, z2.b, z3.b
        assert_eq!(
            read_za_lane(&s, (dim_h - 1) * 2, (dim_h - 1) * 2, SveSize::H),
            0x4a00
        );
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x80a3_2040).unwrap(); // fmopa za0.s, p0/m, p1/m, z2.b, z3.b
        assert_eq!(
            read_za_lane(&s, (dim_s - 1) * 4, (dim_s - 1) * 4, SveSize::S),
            u64::from(24.0f32.to_bits())
        );

        // SM and ZA are both required.
        s.pc = PC;
        step_word(&mut s, &mut m, 0xd503_447f).unwrap(); // smstop za
        s.pc = PC;
        assert!(matches!(
            step_word(&mut s, &mut m, 0x81a3_2048),
            Err(Trap::Undefined { .. })
        ));
    }
}

#[test]
fn sme2_optional_mop4_fp_classes() {
    for len in [3u64, 1] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        let vl = s.svl_bytes();
        let dim_s = (vl / 2) / 4;
        let dim_d = (vl / 2) / 8;

        // F32F32: each 32-bit element is 2.0 * 3.0 = 6.0.
        fill_z(&mut s, 2, SveSize::S, u64::from(2.0f32.to_bits()));
        fill_z(&mut s, 16, SveSize::S, u64::from(3.0f32.to_bits()));
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8000_0040).unwrap(); // fmop4a za0.s, z2.s, z16.s
        for (row, col) in [
            (0u32, 0u32),
            (dim_s * 4, dim_s * 4),
            ((dim_s * 2 - 1) * 4, (dim_s * 2 - 1) * 4),
        ] {
            assert_eq!(
                read_za_lane(&s, row, col, SveSize::S),
                u64::from(6.0f32.to_bits())
            );
        }

        // F16F16 and Bf16B16 non-widening quarter tiles.
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 16, SveSize::H, 0x4200);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8100_0048).unwrap(); // fmop4a za0.h, z2.h, z16.h
        assert_eq!(read_za_lane(&s, 0, 0, SveSize::H), 0x4600);
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 16, SveSize::H, 0x4040);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8120_0048).unwrap(); // bfmop4a za0.h, z2.h, z16.h
        assert_eq!(read_za_lane(&s, 0, 0, SveSize::H), 0x40c0);

        // F16F32 and Bf16F32 two-way widening quarter tiles.
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 16, SveSize::H, 0x4200);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8120_0040).unwrap(); // fmop4a za0.s, z2.h, z16.h
        assert_eq!(
            read_za_lane(&s, 0, 0, SveSize::S),
            u64::from(12.0f32.to_bits())
        );
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 16, SveSize::H, 0x4040);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8100_0040).unwrap(); // bfmop4a za0.s, z2.h, z16.h
        assert_eq!(
            read_za_lane(&s, 0, 0, SveSize::S),
            u64::from(12.0f32.to_bits())
        );

        // FP8 E4M3 2-way and 4-way widening forms.
        crate::fpmr::write(&mut s, 0x9);
        fill_z(&mut s, 2, SveSize::B, 0x40);
        fill_z(&mut s, 16, SveSize::B, 0x44);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8020_0048).unwrap(); // fmop4a za0.h, z2.b, z16.b
        assert_eq!(read_za_lane(&s, 0, 0, SveSize::H), 0x4a00);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8020_0040).unwrap(); // fmop4a za0.s, z2.b, z16.b
        assert_eq!(
            read_za_lane(&s, 0, 0, SveSize::S),
            u64::from(24.0f32.to_bits())
        );

        // F64F64 in ZA5: 2.0 * 3.0 = 6.0.
        fill_z(&mut s, 0, SveSize::D, 0x4000_0000_0000_0000);
        fill_z(&mut s, 16, SveSize::D, 0x4008_0000_0000_0000);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0x80c0_000d).unwrap(); // fmop4a za5.d, z0.d, z16.d
        assert_eq!(read_za_lane(&s, 5, 0, SveSize::D), 0x4018_0000_0000_0000);
        assert_eq!(
            read_za_lane(&s, 5 + dim_d * 8, 0, SveSize::D),
            0x4018_0000_0000_0000
        );

        // The subtracting form adds the negated product: 100.0 - 6.0 = 94.0.
        fill_z(&mut s, 2, SveSize::S, u64::from(2.0f32.to_bits()));
        fill_z(&mut s, 16, SveSize::S, u64::from(3.0f32.to_bits()));
        s.za.clear();
        write_za_lane(&mut s, 0, 0, SveSize::S, u64::from(100.0f32.to_bits()));
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8000_0050).unwrap(); // fmop4s za0.s, z2.s, z16.s
        assert_eq!(
            read_za_lane(&s, 0, 0, SveSize::S),
            u64::from(94.0f32.to_bits())
        );
    }
}

#[test]
fn sme2p3_luti6_table_tracks_a_narrow_svl() {
    let mut s = new_state();
    let mut m = mem();
    // LEN = 1 selects SVL = 256 bits; the table forms have no architectural minimum VL.
    let value = u64::from(SMCR_EZT0 | SMCR_FA64 | 1);
    s.set_smcr_el1(value);
    s.set_smcr_el3(value);
    assert_eq!(s.svl_bits(), 256);
    start_sme(&mut s);
    for i in 0..64 {
        s.zt0.bytes[i] = i as u8;
    }
    let mut z0 = ZReg::ZERO;
    for e in 0..32usize {
        set_index_bits(&mut z0, e * 6, 6, (e % 64) as u64);
    }
    s.set_zr(0, z0);
    step_word(&mut s, &mut m, 0xc0c8_4000).unwrap(); // luti6 z0.b, zt0, z0
    for e in 0..32u32 {
        assert_eq!(s.zr(0).lane(SveSize::B, e), u64::from(e % 64));
    }
}

#[test]
fn sme2_multi_vector_add_z_registers() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        // The Z-register multi-vector ADD requires streaming mode but not PSTATE.ZA.
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(!s.za_enabled());
        let vl = s.svl_bytes();
        let lanes_h = vl / 2;

        // add {z20.h, z21.h}, {z20.h, z21.h}, z5.h: both group members add the same Zn
        // element with 16-bit wraparound.
        fill_z(&mut s, 20, SveSize::H, 0x1000);
        fill_z(&mut s, 21, SveSize::H, 0x2000);
        fill_z(&mut s, 5, SveSize::H, 0xffff);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc165_a314).unwrap();
        for e in 0..lanes_h {
            assert_eq!(s.zr(20).lane(SveSize::H, e), 0x0fff);
            assert_eq!(s.zr(21).lane(SveSize::H, e), 0x1fff);
        }
        // A register outside the group is untouched, and ZA stays clear.
        assert_eq!(s.zr(22).lane(SveSize::H, 0), 0);
        assert_eq!(s.za.byte(0, 0), 0);

        // Four registers at .S, with the second source inside the destination group: the
        // architecture stages results before writing, so every member sees the old Z1.
        fill_z(&mut s, 0, SveSize::S, 1);
        fill_z(&mut s, 1, SveSize::S, 2);
        fill_z(&mut s, 2, SveSize::S, 3);
        fill_z(&mut s, 3, SveSize::S, 4);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a1_ab00).unwrap(); // add {z0.s-z3.s}, {..}, z1.s
        for e in 0..vl / 4 {
            assert_eq!(s.zr(0).lane(SveSize::S, e), 3);
            assert_eq!(s.zr(1).lane(SveSize::S, e), 4);
            assert_eq!(s.zr(2).lane(SveSize::S, e), 5);
            assert_eq!(s.zr(3).lane(SveSize::S, e), 6);
        }
    }

    // Without streaming mode the instruction is UNDEFINED.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc165_a314),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_multi_vector_za_add_sub() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        let vl = s.svl_bytes();
        let vstride = vl / 2;
        let lanes_s = vl / 4;
        let lanes_h = vl / 2;

        // ADD (multiple and single): add za.s[w8, 0, vgx2], {z0.s, z1.s}, z0.s writes the
        // rows (W8 + 0) MOD (SVL/8/2) and that index plus SVL/8/2.
        s.set_xr(8, 0);
        fill_z(&mut s, 0, SveSize::S, 0x10);
        fill_z(&mut s, 1, SveSize::S, 0x20);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc120_1810).unwrap();
        for e in 0..lanes_s {
            assert_eq!(read_za_lane(&s, 0, e * 4, SveSize::S), 0x20);
            assert_eq!(read_za_lane(&s, vstride, e * 4, SveSize::S), 0x30);
        }
        assert_eq!(read_za_lane(&s, 1, 0, SveSize::S), 0);

        // SUB (multiple and single) wraps at the element width.
        fill_z(&mut s, 0, SveSize::S, 0);
        fill_z(&mut s, 1, SveSize::S, 0xffff_ffff);
        fill_z(&mut s, 2, SveSize::S, 1);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc122_1818).unwrap();
        assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0xffff_ffff);
        assert_eq!(read_za_lane(&s, vstride, 0, SveSize::S), 0xffff_fffe);

        // The four-register accumulate form adds each source group member into its own row.
        fill_z(&mut s, 0, SveSize::S, 0x10);
        fill_z(&mut s, 1, SveSize::S, 0x11);
        fill_z(&mut s, 2, SveSize::S, 0x12);
        fill_z(&mut s, 3, SveSize::S, 0x13);
        s.za.clear();
        for r in 0..4u32 {
            for e in 0..lanes_s {
                write_za_lane(&mut s, r * (vl / 4), e * 4, SveSize::S, 1);
            }
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a1_1c10).unwrap(); // add za.s[w8,0,vgx4], {z0.s-z3.s}
        for r in 0..4u32 {
            for e in 0..lanes_s {
                assert_eq!(
                    read_za_lane(&s, r * (vl / 4), e * 4, SveSize::S),
                    0x11 + u64::from(r)
                );
            }
        }

        // ADD (multiple vectors): the row is (W10 + 5) MOD (SVL/8/2) and the two source
        // groups are aligned pairs.
        s.set_xr(10, 3);
        fill_z(&mut s, 20, SveSize::S, 0x100);
        fill_z(&mut s, 21, SveSize::S, 0x200);
        fill_z(&mut s, 16, SveSize::S, 0x10);
        fill_z(&mut s, 17, SveSize::S, 0x20);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1b0_5a95).unwrap();
        let vec = ((3 + 5) % vstride) as u32;
        for e in 0..lanes_s {
            assert_eq!(read_za_lane(&s, vec, e * 4, SveSize::S), 0x110);
            assert_eq!(read_za_lane(&s, vec + vstride, e * 4, SveSize::S), 0x220);
        }

        // FADD .S accumulate: 1.5 + 2.25 = 3.75 and 1.5 + 4.0 = 5.5.
        fill_z(&mut s, 0, SveSize::S, 0x4010_0000); // 2.25
        fill_z(&mut s, 1, SveSize::S, 0x4080_0000); // 4.0
        s.za.clear();
        for e in 0..lanes_s {
            write_za_lane(&mut s, 0, e * 4, SveSize::S, 0x3fc0_0000); // 1.5
            write_za_lane(&mut s, vstride, e * 4, SveSize::S, 0x3fc0_0000);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a0_1c00).unwrap(); // fadd za.s[w8,0,vgx2], {z0.s,z1.s}
        assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0x4070_0000); // 3.75
        assert_eq!(read_za_lane(&s, vstride, 0, SveSize::S), 0x40b0_0000); // 5.5

        // FADD .H (FEAT_SME_F16F16) selects rows 4 and 4+SVL/16 at W9 = 1, offset 3.
        s.set_xr(9, 1);
        fill_z(&mut s, 6, SveSize::H, 0x4200); // 3.0
        fill_z(&mut s, 7, SveSize::H, 0x4400); // 4.0
        s.za.clear();
        for e in 0..lanes_h {
            write_za_lane(&mut s, 4, e * 2, SveSize::H, 0x4000); // 2.0
            write_za_lane(&mut s, 4 + vstride, e * 2, SveSize::H, 0x4000);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a4_3cc3).unwrap(); // fadd za.h[w9,3,vgx2], {z6.h,z7.h}
        assert_eq!(read_za_lane(&s, 4, 0, SveSize::H), 0x4500); // 5.0
        assert_eq!(read_za_lane(&s, 4 + vstride, 0, SveSize::H), 0x4600); // 6.0

        // BFADD .H (FEAT_SME_B16B16): the BF16 sum of each source pair, into the four rows
        // selected by (W8 + 5) MOD (SVL/32).
        fill_z(&mut s, 16, SveSize::H, 0x3fc0); // bf16 1.5
        fill_z(&mut s, 17, SveSize::H, 0x4020); // bf16 2.5
        fill_z(&mut s, 18, SveSize::H, 0x3f80); // bf16 1.0
        fill_z(&mut s, 19, SveSize::H, 0x4000); // bf16 2.0
        s.za.clear();
        s.set_xr(8, 0);
        let bf_vec = 5 % (vl / 4);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1e5_1e05).unwrap(); // bfadd za.h[w8,5,vgx4], {z16.h-z19.h}
        assert_eq!(read_za_lane(&s, bf_vec, 0, SveSize::H), 0x3fc0); // 1.5
        assert_eq!(read_za_lane(&s, bf_vec + vl / 4, 0, SveSize::H), 0x4020); // 2.5
        assert_eq!(read_za_lane(&s, bf_vec + vl / 2, 0, SveSize::H), 0x3f80); // 1.0
        assert_eq!(read_za_lane(&s, bf_vec + 3 * vl / 4, 0, SveSize::H), 0x4000); // 2.0

        // BFSUB .H: 2.0 - 1.5 = 0.5 on the first selected array vector.
        fill_z(&mut s, 12, SveSize::H, 0x3fc0); // bf16 1.5
        s.za.clear();
        for e in 0..lanes_h {
            write_za_lane(&mut s, 2, e * 2, SveSize::H, 0x4000);
        }
        s.set_xr(10, 0);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1e5_5d8a).unwrap(); // bfsub za.h[w10,2,vgx4], {z12.h-z15.h}
        assert_eq!(read_za_lane(&s, 2, 0, SveSize::H), 0x3f00); // 0.5

        // FSUB .D: ZA - Z, rows (W8 + 1) MOD ... and the next group member.
        fill_z(&mut s, 30, SveSize::D, 0x4000_0000_0000_0000); // 2.0
        fill_z(&mut s, 31, SveSize::D, 0x3ff4_0000_0000_0000); // 1.25
        s.za.clear();
        for e in 0..vl / 8 {
            write_za_lane(&mut s, 1, e * 8, SveSize::D, 0x4014_0000_0000_0000); // 5.0
            write_za_lane(
                &mut s,
                1 + vstride,
                e * 8,
                SveSize::D,
                0x4014_0000_0000_0000,
            );
        }
        s.set_xr(8, 0);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1e0_1fc9).unwrap(); // fsub za.d[w8,1,vgx2], {z30.d,z31.d}
        assert_eq!(read_za_lane(&s, 1, 0, SveSize::D), 0x4008_0000_0000_0000); // 3.0
        assert_eq!(
            read_za_lane(&s, 1 + vstride, 0, SveSize::D),
            0x400e_0000_0000_0000
        ); // 3.75
    }

    // Both streaming mode and PSTATE.ZA are required.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc120_1810),
        Err(Trap::Undefined { .. })
    ));
    s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc120_1810),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_multi_vector_minmax_shifts_and_clamp() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        s.fpcr = FPCR_DN as u32;
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        let vl = s.svl_bytes();
        let lanes_h = vl / 2;
        let lanes_s = vl / 4;
        let lanes_d = vl / 8;

        // SMAX .S, two registers: Zm is a single register.
        fill_z(&mut s, 20, SveSize::S, 0xffff_ffff);
        fill_z(&mut s, 21, SveSize::S, 7);
        fill_z(&mut s, 5, SveSize::S, 3);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a5_a014).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(20).lane(SveSize::S, e), 3);
            assert_eq!(s.zr(21).lane(SveSize::S, e), 7);
        }

        // UMAX .H, two registers with a group second source.
        fill_z(&mut s, 4, SveSize::H, 0xffff);
        fill_z(&mut s, 5, SveSize::H, 2);
        fill_z(&mut s, 10, SveSize::H, 1);
        fill_z(&mut s, 11, SveSize::H, 0x8000);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc16a_b005).unwrap();
        for e in 0..lanes_h {
            assert_eq!(s.zr(4).lane(SveSize::H, e), 0xffff);
            assert_eq!(s.zr(5).lane(SveSize::H, e), 0x8000);
        }

        // SMIN .D, four registers against another four-register group.
        for (r, v) in [(0u32, 5i64), (1, -7), (2, 0), (3, 1)] {
            fill_z(&mut s, r as u8, SveSize::D, v as u64);
        }
        for (r, v) in [(8u8, -3i64), (9, 0), (10, 2), (11, -1)] {
            fill_z(&mut s, r, SveSize::D, v as u64);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1e8_b820).unwrap();
        for e in 0..lanes_d {
            assert_eq!(s.zr(0).lane(SveSize::D, e), (-3i64) as u64);
            assert_eq!(s.zr(1).lane(SveSize::D, e), (-7i64) as u64);
            assert_eq!(s.zr(2).lane(SveSize::D, e), 0);
            assert_eq!(s.zr(3).lane(SveSize::D, e), (-1i64) as u64);
        }

        // FMAX .H propagates a NaN as the default NaN (FPCR.DN is set).
        fill_z(&mut s, 20, SveSize::H, 0x3e00); // 1.5
        fill_z(&mut s, 21, SveSize::H, 0x7e00); // quiet NaN
        fill_z(&mut s, 5, SveSize::H, 0x4100); // 2.5
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc165_a114).unwrap();
        assert_eq!(s.zr(20).lane(SveSize::H, 0), 0x4100);
        assert_eq!(s.zr(21).lane(SveSize::H, 0), 0x7e00);

        // BFMAX .H.
        fill_z(&mut s, 20, SveSize::H, 0x3fc0); // bf16 1.5
        fill_z(&mut s, 21, SveSize::H, 0x3f80); // bf16 1.0
        fill_z(&mut s, 5, SveSize::H, 0x4020); // bf16 2.5
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc125_a114).unwrap();
        for e in 0..lanes_h {
            assert_eq!(s.zr(20).lane(SveSize::H, e), 0x4020);
            assert_eq!(s.zr(21).lane(SveSize::H, e), 0x4020);
        }

        // FMINNM .S, four registers: the number form ignores the NaN operand.
        fill_z(&mut s, 0, SveSize::S, 0x7fc0_0000);
        fill_z(&mut s, 1, SveSize::S, 0x4040_0000); // 3.0
        fill_z(&mut s, 2, SveSize::S, 0xbf80_0000); // -1.0
        fill_z(&mut s, 3, SveSize::S, 0x40a0_0000); // 5.0
        fill_z(&mut s, 8, SveSize::S, 0x4000_0000); // 2.0
        fill_z(&mut s, 9, SveSize::S, 0x4080_0000); // 4.0
        fill_z(&mut s, 10, SveSize::S, 0);
        fill_z(&mut s, 11, SveSize::S, 0x7fc0_0000);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a8_b921).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::S, e), 0x4000_0000);
            assert_eq!(s.zr(1).lane(SveSize::S, e), 0x4040_0000);
            assert_eq!(s.zr(2).lane(SveSize::S, e), 0xbf80_0000);
            assert_eq!(s.zr(3).lane(SveSize::S, e), 0x40a0_0000);
        }

        // SQDMULH .S saturates at the element width.
        fill_z(&mut s, 20, SveSize::S, 0x7fff_ffff);
        fill_z(&mut s, 21, SveSize::S, 0x4000_0000);
        fill_z(&mut s, 5, SveSize::S, 0x7fff_ffff);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a5_a414).unwrap();
        for e in 0..lanes_s {
            // (2 * (2^31 - 1)^2) >> 32 == 0x7fff_fffe, still inside the signed range.
            assert_eq!(s.zr(20).lane(SveSize::S, e), 0x7fff_fffe);
            assert_eq!(s.zr(21).lane(SveSize::S, e), 0x3fff_ffff);
        }

        // SRSHL .H with a negative shift rounds to the right.
        fill_z(&mut s, 20, SveSize::H, 4);
        fill_z(&mut s, 21, SveSize::H, 0xfffc); // -4
        fill_z(&mut s, 5, SveSize::H, 0xffff); // -1
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc165_a234).unwrap();
        for e in 0..lanes_h {
            assert_eq!(s.zr(20).lane(SveSize::H, e), 2);
            assert_eq!(s.zr(21).lane(SveSize::H, e), 0xfffe); // -2
        }

        // URSHL .D, four registers with a mix of left and right shifts.
        fill_z(&mut s, 4, SveSize::D, 4);
        fill_z(&mut s, 5, SveSize::D, 0x8000_0000_0000_0000);
        fill_z(&mut s, 6, SveSize::D, 7);
        fill_z(&mut s, 7, SveSize::D, 0);
        fill_z(&mut s, 8, SveSize::D, u64::MAX); // -1
        fill_z(&mut s, 9, SveSize::D, 1);
        fill_z(&mut s, 10, SveSize::D, 2);
        fill_z(&mut s, 11, SveSize::D, 3);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1e8_ba25).unwrap();
        for e in 0..lanes_d {
            assert_eq!(s.zr(4).lane(SveSize::D, e), 2);
            // A left shift by one discards the top bit.
            assert_eq!(s.zr(5).lane(SveSize::D, e), 0);
            assert_eq!(s.zr(6).lane(SveSize::D, e), 28);
            assert_eq!(s.zr(7).lane(SveSize::D, e), 0);
        }

        // SCLAMP .H, two registers: -10/-20 clamp to the lower bound, 20 to the upper.
        fill_z(&mut s, 13, SveSize::H, 0xfff6); // -10
        fill_z(&mut s, 8, SveSize::H, 10);
        fill_z(&mut s, 22, SveSize::H, 0xffec); // -20
        fill_z(&mut s, 23, SveSize::H, 20);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc168_c5b6).unwrap();
        for e in 0..lanes_h {
            assert_eq!(s.zr(22).lane(SveSize::H, e), 0xfff6);
            assert_eq!(s.zr(23).lane(SveSize::H, e), 10);
        }

        // UCLAMP .S, four registers with the unsigned bound.
        fill_z(&mut s, 5, SveSize::S, 0);
        fill_z(&mut s, 6, SveSize::S, 100);
        fill_z(&mut s, 0, SveSize::S, 0xffff_ffff);
        fill_z(&mut s, 1, SveSize::S, 50);
        fill_z(&mut s, 2, SveSize::S, 0x8000_0000);
        fill_z(&mut s, 3, SveSize::S, 0);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1a6_cca1).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::S, e), 100);
            assert_eq!(s.zr(1).lane(SveSize::S, e), 50);
            assert_eq!(s.zr(2).lane(SveSize::S, e), 100);
            assert_eq!(s.zr(3).lane(SveSize::S, e), 0);
        }

        // FCLAMP .D, four registers with a NaN destination: the number operations ignore it.
        fill_z(&mut s, 13, SveSize::D, 0x3ff0_0000_0000_0000); // 1.0
        fill_z(&mut s, 8, SveSize::D, 0x4000_0000_0000_0000); // 2.0
        fill_z(&mut s, 28, SveSize::D, 0x4008_0000_0000_0000); // 3.0
        fill_z(&mut s, 29, SveSize::D, 0x3fe0_0000_0000_0000); // 0.5
        fill_z(&mut s, 30, SveSize::D, 0x7ff8_0000_0000_0000); // NaN
        fill_z(&mut s, 31, SveSize::D, 0x3ff8_0000_0000_0000); // 1.5
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1e8_c9bc).unwrap();
        for e in 0..lanes_d {
            assert_eq!(s.zr(28).lane(SveSize::D, e), 0x4000_0000_0000_0000);
            assert_eq!(s.zr(29).lane(SveSize::D, e), 0x3ff0_0000_0000_0000);
            assert_eq!(s.zr(30).lane(SveSize::D, e), 0x3ff0_0000_0000_0000);
            assert_eq!(s.zr(31).lane(SveSize::D, e), 0x3ff8_0000_0000_0000);
        }

        // BFCLAMP .H, four registers.
        fill_z(&mut s, 5, SveSize::H, 0x3fc0); // bf16 1.5
        fill_z(&mut s, 6, SveSize::H, 0x4020); // bf16 2.5
        fill_z(&mut s, 0, SveSize::H, 0x4060); // bf16 3.5
        fill_z(&mut s, 1, SveSize::H, 0x3f80); // bf16 1.0
        fill_z(&mut s, 2, SveSize::H, 0x7fc0); // bf16 NaN
        fill_z(&mut s, 3, SveSize::H, 0x4000); // bf16 2.0
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc126_c8a0).unwrap();
        for e in 0..lanes_h {
            assert_eq!(s.zr(0).lane(SveSize::H, e), 0x4020);
            assert_eq!(s.zr(1).lane(SveSize::H, e), 0x3fc0);
            assert_eq!(s.zr(2).lane(SveSize::H, e), 0x3fc0);
            assert_eq!(s.zr(3).lane(SveSize::H, e), 0x4000);
        }
    }

    // Min/max and clamp require streaming mode but not PSTATE.ZA.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc1a5_a014),
        Err(Trap::Undefined { .. })
    ));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc168_c5b6),
        Err(Trap::Undefined { .. })
    ));
}

/// The FEAT_SME2 multi-vector conversion groups at SVL 512, 256 and 128 bits.
///
/// The narrowing forms pack a two- or four-register source group into one destination
/// register, consecutively (FCVT, BFCVT, SQCVT, UQCVT, SQCVTU) or interleaved (FCVTN,
/// BFCVTN, SQCVTN, UQCVTN, SQCVTUN). The same-size group forms convert elementwise and the
/// widening FCVT splits its doubled result across two registers. Only streaming mode is
/// required; PSTATE.ZA stays clear throughout.
#[test]
fn sme2_multi_vector_conversions() {
    const F32_1_5: u64 = 0x3fc0_0000;
    const F32_2_5: u64 = 0x4020_0000;
    const F16_1_5: u64 = 0x3e00;
    const F16_2_5: u64 = 0x4100;
    const BF16_1_5: u64 = 0x3fc0;
    const BF16_2_5: u64 = 0x4020;

    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(!s.za_enabled());
        let vl = s.svl_bytes();
        let lanes_s = vl / 4;
        let lanes_b = vl;

        // FCVT <Z0>.H, { <Z0>.S-<Z1>.S }: consecutive narrowing.
        fill_z(&mut s, 0, SveSize::S, F32_1_5);
        fill_z(&mut s, 1, SveSize::S, F32_2_5);
        step_word(&mut s, &mut m, 0xc120_e000).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::H, e), F16_1_5);
            assert_eq!(s.zr(0).lane(SveSize::H, lanes_s + e), F16_2_5);
        }

        // FCVTN: the two results are interleaved.
        fill_z(&mut s, 0, SveSize::S, F32_1_5);
        fill_z(&mut s, 1, SveSize::S, F32_2_5);
        step_word(&mut s, &mut m, 0xc120_e020).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::H, 2 * e), F16_1_5);
            assert_eq!(s.zr(0).lane(SveSize::H, 2 * e + 1), F16_2_5);
        }

        // BFCVT/BFCVTN use the same packing with BFloat16 results.
        fill_z(&mut s, 0, SveSize::S, F32_1_5);
        fill_z(&mut s, 1, SveSize::S, F32_2_5);
        step_word(&mut s, &mut m, 0xc160_e000).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::H, e), BF16_1_5);
            assert_eq!(s.zr(0).lane(SveSize::H, lanes_s + e), BF16_2_5);
        }
        fill_z(&mut s, 0, SveSize::S, F32_1_5);
        fill_z(&mut s, 1, SveSize::S, F32_2_5);
        step_word(&mut s, &mut m, 0xc160_e020).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::H, 2 * e), BF16_1_5);
            assert_eq!(s.zr(0).lane(SveSize::H, 2 * e + 1), BF16_2_5);
        }

        // SQCVT saturates signed 32-bit to signed 16-bit; UQCVT saturates unsigned.
        fill_z(&mut s, 0, SveSize::S, 0x7fff_ffff);
        fill_z(&mut s, 1, SveSize::S, 0xffff_ffff);
        step_word(&mut s, &mut m, 0xc123_e000).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::H, e), 0x7fff);
            assert_eq!(s.zr(0).lane(SveSize::H, lanes_s + e), 0xffff);
        }
        fill_z(&mut s, 0, SveSize::S, 0xffff_ffff);
        fill_z(&mut s, 1, SveSize::S, 0x0001_0000);
        step_word(&mut s, &mut m, 0xc123_e020).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::H, e), 0xffff);
            assert_eq!(s.zr(0).lane(SveSize::H, lanes_s + e), 0xffff);
        }
        // SQCVTU saturates a signed source into an unsigned 16-bit result.
        fill_z(&mut s, 0, SveSize::S, 0xffff_ffff);
        fill_z(&mut s, 1, SveSize::S, 0x0001_0000);
        step_word(&mut s, &mut m, 0xc163_e000).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::H, e), 0);
            assert_eq!(s.zr(0).lane(SveSize::H, lanes_s + e), 0xffff);
        }

        // The four-register narrows: consecutive and interleaved byte packing from Z0-Z3.
        for r in 0..4u8 {
            let mut z = ZReg::ZERO;
            for e in 0..lanes_s {
                z.set_lane(SveSize::S, e, u64::from(r) * 10 + u64::from(e));
            }
            s.set_zr(r, z);
        }
        step_word(&mut s, &mut m, 0xc133_e000).unwrap();
        for r in 0..4u32 {
            for e in 0..lanes_s {
                let index = r * lanes_s + e;
                assert_eq!(
                    s.zr(0).lane(SveSize::B, index),
                    u64::from(r) * 10 + u64::from(e)
                );
            }
        }
        for r in 0..4u8 {
            let mut z = ZReg::ZERO;
            for e in 0..lanes_s {
                z.set_lane(SveSize::S, e, u64::from(r) * 10 + u64::from(e));
            }
            s.set_zr(r, z);
        }
        step_word(&mut s, &mut m, 0xc133_e040).unwrap();
        for r in 0..4u32 {
            for e in 0..lanes_s {
                assert_eq!(
                    s.zr(0).lane(SveSize::B, 4 * e + r),
                    u64::from(r) * 10 + u64::from(e)
                );
            }
        }
        // A four-register SQCVTU with negative sources narrows to zero.
        for r in 0..4u8 {
            fill_z(&mut s, r, SveSize::S, 0xffff_ffff);
        }
        step_word(&mut s, &mut m, 0xc173_e000).unwrap();
        for e in 0..lanes_b {
            assert_eq!(s.zr(0).lane(SveSize::B, e), 0);
        }

        // SQCVT <Zd>.H from four doubleword sources.
        for r in 0..4u8 {
            let mut z = ZReg::ZERO;
            for e in 0..(vl / 8) {
                z.set_lane(SveSize::D, e, u64::from(r) * 10 + u64::from(e));
            }
            s.set_zr(r, z);
        }
        step_word(&mut s, &mut m, 0xc1b3_e000).unwrap();
        for r in 0..4u32 {
            for e in 0..(vl / 8) {
                let index = r * (vl / 8) + e;
                assert_eq!(
                    s.zr(0).lane(SveSize::H, index),
                    u64::from(r) * 10 + u64::from(e)
                );
            }
        }

        // SCVTF/UCVTF and FCVTZS/FCVTZU on two-register groups.
        s.set_zr(0, ZReg::ZERO);
        s.set_zr(1, ZReg::ZERO);
        s.zr(0).lane(SveSize::S, 0);
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::S, 0, 0xffff_ffff);
        s.set_zr(0, z);
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::S, 0, 3);
        s.set_zr(1, z);
        step_word(&mut s, &mut m, 0xc122_e000).unwrap();
        assert_eq!(s.zr(0).lane(SveSize::S, 0), 0xbf80_0000);
        assert_eq!(s.zr(1).lane(SveSize::S, 0), 0x4040_0000);
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::S, 0, 0xffff_ffff);
        s.set_zr(0, z);
        step_word(&mut s, &mut m, 0xc122_e020).unwrap();
        assert_eq!(s.zr(0).lane(SveSize::S, 0), 0x4f80_0000);
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::S, 0, 0xbff3_3333); // -1.9
        s.set_zr(0, z);
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::S, 0, 0x4039_999a); // 2.9
        s.set_zr(1, z);
        step_word(&mut s, &mut m, 0xc121_e000).unwrap();
        assert_eq!(s.zr(0).lane(SveSize::S, 0), 0xffff_ffff);
        assert_eq!(s.zr(1).lane(SveSize::S, 0), 2);
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::S, 0, 0x4039_999a); // 2.9
        s.set_zr(0, z);
        let mut z = ZReg::ZERO;
        z.set_lane(SveSize::S, 0, 0x409c_cccd); // 4.9
        s.set_zr(1, z);
        step_word(&mut s, &mut m, 0xc121_e020).unwrap();
        assert_eq!(s.zr(0).lane(SveSize::S, 0), 2);
        assert_eq!(s.zr(1).lane(SveSize::S, 0), 4);

        // FRINTA/N/P/M on the same two-register shape.
        let cases = [
            (
                0xc1ac_e000u32,
                0x4020_0000u64,
                0x4040_0000u64,
                0xc020_0000,
                0xc040_0000,
            ),
            (
                0xc1a8_e000,
                0x4020_0000,
                0x4000_0000,
                0xc020_0000,
                0xc000_0000,
            ),
            (
                0xc1a9_e000,
                0x4006_6666,
                0x4040_0000,
                0xc006_6666,
                0xc000_0000,
            ),
            (
                0xc1aa_e000,
                0x4039_999a,
                0x4000_0000,
                0xc006_6666,
                0xc040_0000,
            ),
        ];
        for (word, in0, out0, in1, out1) in cases {
            let mut z = ZReg::ZERO;
            z.set_lane(SveSize::S, 0, in0);
            s.set_zr(0, z);
            let mut z = ZReg::ZERO;
            z.set_lane(SveSize::S, 0, in1);
            s.set_zr(1, z);
            step_word(&mut s, &mut m, word).unwrap();
            assert_eq!(s.zr(0).lane(SveSize::S, 0), out0, "word {word:#010x}");
            assert_eq!(s.zr(1).lane(SveSize::S, 0), out1, "word {word:#010x}");
        }

        // FCVT (widening) { <Z0>.S-<Z1>.S }, <Z0>.H: the doubled result is split across the
        // two destination registers.
        fill_z(&mut s, 0, SveSize::H, F16_1_5);
        step_word(&mut s, &mut m, 0xc1a0_e000).unwrap();
        for e in 0..lanes_s {
            assert_eq!(s.zr(0).lane(SveSize::S, e), F32_1_5);
            assert_eq!(s.zr(1).lane(SveSize::S, e), F32_1_5);
        }

        // Four-register SCVTF converts every element of Z0-Z3.
        for r in 0..4u8 {
            let mut z = ZReg::ZERO;
            z.set_lane(SveSize::S, 0, u64::from(r) + 1);
            s.set_zr(r, z);
        }
        step_word(&mut s, &mut m, 0xc132_e000).unwrap();
        for r in 0..4u8 {
            assert_eq!(
                s.zr(r).lane(SveSize::S, 0),
                match r {
                    0 => 0x3f80_0000,
                    1 => 0x4000_0000,
                    2 => 0x4040_0000,
                    _ => 0x4080_0000,
                }
            );
        }
        assert_eq!(s.za.byte(0, 0), 0, "the conversion groups never touch ZA");
    }

    // Every conversion form requires streaming mode.
    let mut s = new_state();
    let mut m = mem();
    for word in [
        0xc120_e000u32,
        0xc122_e000,
        0xc1ac_e000,
        0xc1a0_e000,
        0xc133_e000,
    ] {
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

/// The FEAT_SME2 ZA-array multiply-accumulate "multiple and single vector" forms.
///
/// Each destination vector row is (Wv + offs) MOD (SVL/8/nreg) and the members advance by
/// SVL/8/nreg; FMLA/FMLS take one fused rounding step and BFMLA/BFMLS use the BFloat16
/// non-widening rules. The test covers .H, .S and .D at SVL 512, 256 and 128 bits, the
/// four-register VGx4 walk and the SM/ZA UNDEFINED cases.
#[test]
fn sme2_za_multiply_accumulate() {
    const F32_1: u64 = 0x3f80_0000;
    const F32_2: u64 = 0x4000_0000;
    const F32_3: u64 = 0x4040_0000;
    const F32_7: u64 = 0x40e0_0000;
    const F32_10: u64 = 0x4120_0000;
    const F32_4: u64 = 0x4080_0000;

    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        s.set_xr(8, 0);
        s.set_xr(9, 0);
        let vl = s.svl_bytes();
        let vstride = vl / 2;
        let elements_s = vl / 4;
        let elements_h = vl / 2;
        let elements_d = vl / 8;

        // FMLA ZA.S[w8, 0, vgx2], { Z0.S, Z1.S }, Z2.S.
        fill_z(&mut s, 0, SveSize::S, F32_2);
        fill_z(&mut s, 1, SveSize::S, F32_2);
        fill_z(&mut s, 2, SveSize::S, F32_3);
        for r in 0..2u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, r * vstride, e * 4, SveSize::S, F32_1);
            }
        }
        step_word(&mut s, &mut m, 0xc122_1800).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 4, SveSize::S),
                    F32_7,
                    "len {len} row {} lane {e}",
                    r * vstride
                );
            }
        }

        // FMLS subtracts the product: 10 - 2 * 3.
        for r in 0..2u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, r * vstride, e * 4, SveSize::S, F32_10);
            }
        }
        step_word(&mut s, &mut m, 0xc122_1808).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 4, SveSize::S),
                    F32_4,
                    "len {len} fmls row {}",
                    r * vstride
                );
            }
        }

        // FMLA ZA.D[w8, 0, vgx2], { Z0.D, Z1.D }, Z2.D.
        const F64_1: u64 = 0x3ff0_0000_0000_0000;
        const F64_2: u64 = 0x4000_0000_0000_0000;
        const F64_3: u64 = 0x4008_0000_0000_0000;
        const F64_7: u64 = 0x401c_0000_0000_0000;
        fill_z(&mut s, 0, SveSize::D, F64_2);
        fill_z(&mut s, 1, SveSize::D, F64_2);
        fill_z(&mut s, 2, SveSize::D, F64_3);
        for r in 0..2u32 {
            for e in 0..elements_d {
                write_za_lane(&mut s, r * vstride, e * 8, SveSize::D, F64_1);
            }
        }
        step_word(&mut s, &mut m, 0xc162_1800).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_d {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 8, SveSize::D),
                    F64_7,
                    "len {len} fmla.d row {}",
                    r * vstride
                );
            }
        }

        // FMLA ZA.H and the FEAT_SME_B16B16 BFMLA/BFMLS.
        fill_z(&mut s, 0, SveSize::H, 0x4000); // 2.0
        fill_z(&mut s, 1, SveSize::H, 0x4000);
        fill_z(&mut s, 2, SveSize::H, 0x4200); // 3.0
        for r in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, r * vstride, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, 0xc122_1c00).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 2, SveSize::H),
                    0x4700,
                    "len {len} fmla.h row {}",
                    r * vstride
                );
            }
        }
        fill_z(&mut s, 0, SveSize::H, 0x3fc0); // 1.5
        fill_z(&mut s, 1, SveSize::H, 0x3fc0);
        fill_z(&mut s, 2, SveSize::H, 0x4020); // 2.5
        for r in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, r * vstride, e * 2, SveSize::H, 0x3f80);
            }
        }
        step_word(&mut s, &mut m, 0xc162_1c00).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 2, SveSize::H),
                    0x4098,
                    "len {len} bfmla row {}",
                    r * vstride
                );
            }
        }
        for r in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, r * vstride, e * 2, SveSize::H, 0x4120);
            }
        }
        step_word(&mut s, &mut m, 0xc162_1c08).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 2, SveSize::H),
                    0x40c8,
                    "len {len} bfmls row {}",
                    r * vstride
                );
            }
        }

        // The "multiple vectors" shape multiplies the matching members of the Zm group.
        fill_z(&mut s, 0, SveSize::S, F32_2);
        fill_z(&mut s, 1, SveSize::S, 0x4080_0000); // 4.0
        fill_z(&mut s, 2, SveSize::S, F32_3);
        fill_z(&mut s, 3, SveSize::S, 0x40a0_0000); // 5.0
        for r in 0..2u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, r * vstride, e * 4, SveSize::S, F32_1);
            }
        }
        step_word(&mut s, &mut m, 0xc1a2_1800).unwrap();
        for r in 0..2u32 {
            let expected = if r == 0 { F32_7 } else { 0x41a8_0000 };
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 4, SveSize::S),
                    expected,
                    "len {len} fmla multi row {}",
                    r * vstride
                );
            }
        }

        // FMLA ZA.S[w8, 0, vgx4], { Z0 - Z3 }, { Z0 - Z3 } multiplies matching members.
        let stride4 = vl / 4;
        fill_z(&mut s, 0, SveSize::S, F32_2);
        fill_z(&mut s, 1, SveSize::S, F32_3);
        fill_z(&mut s, 2, SveSize::S, 0x4080_0000); // 4.0
        fill_z(&mut s, 3, SveSize::S, 0x40a0_0000); // 5.0
        for r in 0..4u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, r * stride4, e * 4, SveSize::S, F32_1);
            }
        }
        step_word(&mut s, &mut m, 0xc1a1_1800).unwrap();
        let expected = [0x40a0_0000u64, 0x4120_0000, 0x4188_0000, 0x41d0_0000];
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * stride4, e * 4, SveSize::S),
                    expected[r as usize],
                    "len {len} fmla multi vgx4 row {}",
                    r * stride4
                );
            }
        }

        // FMLA ZA.H[w8, 0, vgx2], { Z0, Z1 }, { Z2, Z3 }.
        fill_z(&mut s, 0, SveSize::H, 0x4000);
        fill_z(&mut s, 1, SveSize::H, 0x4000);
        fill_z(&mut s, 2, SveSize::H, 0x4200);
        fill_z(&mut s, 3, SveSize::H, 0x4200);
        for r in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, r * vstride, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, 0xc1a2_1008).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 2, SveSize::H),
                    0x4700,
                    "len {len} fmla multi h row {}",
                    r * vstride
                );
            }
        }
        // FMLA ZA.S[w9, 3, vgx4], { Z0.S - Z3.S }, Z3.S: the VGx4 walk starts at offset 3.
        let stride4 = vl / 4;
        let base = 3 % stride4;
        fill_z(&mut s, 0, SveSize::S, F32_2);
        fill_z(&mut s, 1, SveSize::S, 0x4080_0000); // 4.0
        fill_z(&mut s, 2, SveSize::S, 0x40a0_0000); // 5.0
        fill_z(&mut s, 3, SveSize::S, F32_3);
        for r in 0..4u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, base + r * stride4, e * 4, SveSize::S, F32_1);
            }
        }
        step_word(&mut s, &mut m, 0xc133_3803).unwrap();
        let expected = [F32_7, 0x4150_0000, 0x4180_0000, 0x4120_0000];
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, base + r * stride4, e * 4, SveSize::S),
                    expected[r as usize],
                    "len {len} fmla vgx4 row {}",
                    base + r * stride4
                );
            }
        }
    }

    // Every form requires both streaming mode and PSTATE.ZA.
    for word in [0xc122_1800u32, 0xc162_1c00, 0xc133_3803] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

#[test]
fn sme2_indexed_za_multiply_accumulate() {
    // 3.0, 4.0, 5.0 and 6.0 in binary32, binary16, BFloat16 and binary64, with the
    // one-fused-rounding result 2*v + 1 (7, 9, 11, 13) and the subtract result 10 - 2*v
    // (4, 2, 0, -2). One value per 128-bit source segment proves that the indexed element is
    // picked per segment, not once for the whole vector.
    const S_SEL: [u64; 4] = [0x4040_0000, 0x4080_0000, 0x40a0_0000, 0x40c0_0000];
    const S_FMA: [u64; 4] = [0x40e0_0000, 0x4110_0000, 0x4130_0000, 0x4150_0000];
    const S_FMS: [u64; 4] = [0x4080_0000, 0x4000_0000, 0x0000_0000, 0xc000_0000];
    const H_SEL: [u64; 4] = [0x4200, 0x4400, 0x4500, 0x4600];
    const H_FMA: [u64; 4] = [0x4700, 0x4880, 0x4980, 0x4a80];
    const BF_SEL: [u64; 4] = [0x4040, 0x4080, 0x40a0, 0x40c0];
    const BF_FMA: [u64; 4] = [0x40e0, 0x4110, 0x4130, 0x4150];
    const D_SEL: [u64; 4] = [
        0x4008_0000_0000_0000,
        0x4010_0000_0000_0000,
        0x4014_0000_0000_0000,
        0x4018_0000_0000_0000,
    ];
    const D_FMA: [u64; 4] = [
        0x401c_0000_0000_0000,
        0x4022_0000_0000_0000,
        0x4026_0000_0000_0000,
        0x402a_0000_0000_0000,
    ];
    const F32_1: u64 = 0x3f80_0000;
    const F32_10: u64 = 0x4120_0000;
    const F64_1: u64 = 0x3ff0_0000_0000_0000;
    // A value that must never be selected by any index under test.
    const S_GARBAGE: u64 = 0x42c8_0000;
    const H_GARBAGE: u64 = 0x5640;

    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        s.set_xr(8, 0);
        let vl = s.svl_bytes();
        let vstride = vl / 2;
        let stride4 = vl / 4;
        let elements_s = vl / 4;
        let elements_h = vl / 2;
        let elements_d = vl / 8;

        // FMLA ZA.S[w8, 0, vgx2], { Z0.S, Z1.S }, Z2.S[1]: the indexed element is inside
        // every 128-bit (four-element) segment, so the whole segment uses Zm[4*seg + 1].
        let mut zm = ZReg::ZERO;
        for e in 0..elements_s {
            let seg = (e / 4) as usize;
            let value = if e % 4 == 1 { S_SEL[seg] } else { S_GARBAGE };
            zm.set_lane(SveSize::S, e, value);
        }
        s.set_zr(2, zm);
        fill_z(&mut s, 0, SveSize::S, 0x4000_0000);
        fill_z(&mut s, 1, SveSize::S, 0x4000_0000);
        for r in 0..2u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, r * vstride, e * 4, SveSize::S, F32_1);
            }
        }
        step_word(&mut s, &mut m, 0xc152_0400).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_s {
                let expected = S_FMA[(e / 4) as usize];
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 4, SveSize::S),
                    expected,
                    "len {len} fmla.s indexed row {} lane {e}",
                    r * vstride
                );
            }
        }

        // FMLS ZA.S[w8, 0, vgx2], { Z0.S, Z1.S }, Z2.S[2] subtracts the selected product.
        let mut zm = ZReg::ZERO;
        for e in 0..elements_s {
            let seg = (e / 4) as usize;
            let value = if e % 4 == 2 { S_SEL[seg] } else { S_GARBAGE };
            zm.set_lane(SveSize::S, e, value);
        }
        s.set_zr(2, zm);
        for r in 0..2u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, r * vstride, e * 4, SveSize::S, F32_10);
            }
        }
        step_word(&mut s, &mut m, 0xc152_0810).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_s {
                let expected = S_FMS[(e / 4) as usize];
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 4, SveSize::S),
                    expected,
                    "len {len} fmls.s indexed row {} lane {e}",
                    r * vstride
                );
            }
        }

        // FMLA ZA.H[w8, 2, vgx2], { Z0.H, Z1.H }, Z2.H[5]: eight 16-bit elements per
        // segment; the offset 2 moves the destination rows by two.
        let base = 2 % vstride;
        let mut zm = ZReg::ZERO;
        for e in 0..elements_h {
            let seg = (e / 8) as usize;
            let value = if e % 8 == 5 { H_SEL[seg] } else { H_GARBAGE };
            zm.set_lane(SveSize::H, e, value);
        }
        s.set_zr(2, zm);
        fill_z(&mut s, 0, SveSize::H, 0x4000);
        fill_z(&mut s, 1, SveSize::H, 0x4000);
        for r in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, base + r * vstride, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, 0xc112_180a).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                let expected = H_FMA[(e / 8) as usize];
                assert_eq!(
                    read_za_lane(&s, base + r * vstride, e * 2, SveSize::H),
                    expected,
                    "len {len} fmla.h indexed row {} lane {e}",
                    base + r * vstride
                );
            }
        }

        // BFMLA ZA.H[w9, 0, vgx2], { Z2.H, Z3.H }, Z4.H[1].
        let mut zm = ZReg::ZERO;
        for e in 0..elements_h {
            let seg = (e / 8) as usize;
            let value = if e % 8 == 1 { BF_SEL[seg] } else { H_GARBAGE };
            zm.set_lane(SveSize::H, e, value);
        }
        s.set_zr(4, zm);
        fill_z(&mut s, 2, SveSize::H, 0x4000);
        fill_z(&mut s, 3, SveSize::H, 0x4000);
        for r in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, r * vstride, e * 2, SveSize::H, 0x3f80);
            }
        }
        step_word(&mut s, &mut m, 0xc114_3068).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                let expected = BF_FMA[(e / 8) as usize];
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 2, SveSize::H),
                    expected,
                    "len {len} bfmla indexed row {} lane {e}",
                    r * vstride
                );
            }
        }

        // FMLA ZA.D[w8, 1, vgx2], { Z0.D, Z1.D }, Z2.D[1]: two 64-bit elements per segment.
        let base = 1 % vstride;
        let mut zm = ZReg::ZERO;
        for e in 0..elements_d {
            let seg = (e / 2) as usize;
            let value = if e % 2 == 1 {
                D_SEL[seg]
            } else {
                0x4059_0000_0000_0000
            };
            zm.set_lane(SveSize::D, e, value);
        }
        s.set_zr(2, zm);
        fill_z(&mut s, 0, SveSize::D, 0x4000_0000_0000_0000);
        fill_z(&mut s, 1, SveSize::D, 0x4000_0000_0000_0000);
        for r in 0..2u32 {
            for e in 0..elements_d {
                write_za_lane(&mut s, base + r * vstride, e * 8, SveSize::D, F64_1);
            }
        }
        step_word(&mut s, &mut m, 0xc1d2_0401).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_d {
                let expected = D_FMA[(e / 2) as usize];
                assert_eq!(
                    read_za_lane(&s, base + r * vstride, e * 8, SveSize::D),
                    expected,
                    "len {len} fmla.d indexed row {} lane {e}",
                    base + r * vstride
                );
            }
        }

        // FMLA ZA.S[w8, 3, vgx4], { Z4.S - Z7.S }, Z3.S[3]: the four members walk the
        // quarter-stride group starting at offset 3 MOD (SVL/4).
        let base = 3 % stride4;
        let mut zm = ZReg::ZERO;
        for e in 0..elements_s {
            let seg = (e / 4) as usize;
            let value = if e % 4 == 3 { S_SEL[seg] } else { S_GARBAGE };
            zm.set_lane(SveSize::S, e, value);
        }
        s.set_zr(3, zm);
        for r in 4..8u8 {
            fill_z(&mut s, r, SveSize::S, 0x4000_0000);
        }
        for r in 0..4u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, base + r * stride4, e * 4, SveSize::S, F32_1);
            }
        }
        step_word(&mut s, &mut m, 0xc153_8c83).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_s {
                let expected = S_FMA[(e / 4) as usize];
                assert_eq!(
                    read_za_lane(&s, base + r * stride4, e * 4, SveSize::S),
                    expected,
                    "len {len} fmla.s indexed vgx4 row {} lane {e}",
                    base + r * stride4
                );
            }
        }
    }

    // Every form requires both streaming mode and PSTATE.ZA.
    for word in [0xc152_0400u32, 0xc112_180a, 0xc1d2_0401] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

#[test]
fn sme2_f8f16_multiply_accumulate() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        s.set_xr(8, 0);
        let vl = s.svl_bytes();
        let vstride2 = vl / 2;
        let vstride4 = vl / 4;
        let elements_h = vl / 2;

        // FPMR.F8S1/F8S2 select E4M3; 0x3c is 1.5, 0x40 is 2.0, 0x44 is 3.0 and 0x7e the
        // E4M3 maximum normal (used as garbage in the unselected source lanes).
        crate::fpmr::write(&mut s, 0x9);
        fill_z(&mut s, 0, SveSize::B, 0x3c);
        fill_z(&mut s, 2, SveSize::B, 0x40);

        // FMLAL ZA.H[w8, 0:1], Z0.B, Z2.B: both rows of the double-vector group.
        for row in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, row, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, 0xc132_0c00).unwrap();
        for row in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, row, e * 2, SveSize::H),
                    0x4400,
                    "len {len} fmlal row {row} lane {e}"
                );
            }
        }

        // The vector-select offset moves the destination group: [w8, 2:3] starts at row 2.
        for row in 2..4u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, row, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, 0xc132_0c01).unwrap();
        for row in 2..4u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, row, e * 2, SveSize::H),
                    0x4400,
                    "len {len} fmlal offset row {row} lane {e}"
                );
            }
        }

        // The by-element form takes the indexed byte of Zm from every 128-bit segment:
        // index 7 selects the eighth byte of each 16-byte segment.
        let mut zm = ZReg::ZERO;
        for e in 0..vl {
            zm.set_lane(SveSize::B, e, if e % 16 == 7 { 0x40 } else { 0x7e });
        }
        s.set_zr(2, zm);
        for row in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, row, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, 0xc1c2_0c08).unwrap();
        for row in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, row, e * 2, SveSize::H),
                    0x4400,
                    "len {len} fmlal indexed row {row} lane {e}"
                );
            }
        }

        // The two-register group walks the half-stride group; both members use Zm2.
        fill_z(&mut s, 1, SveSize::B, 0x3c);
        fill_z(&mut s, 2, SveSize::B, 0x40);
        for r in 0..2u32 {
            for row in 0..2u32 {
                for e in 0..elements_h {
                    write_za_lane(&mut s, r * vstride2 + row, e * 2, SveSize::H, 0x3c00);
                }
            }
        }
        step_word(&mut s, &mut m, 0xc122_0804).unwrap();
        for r in 0..2u32 {
            for row in 0..2u32 {
                for e in 0..elements_h {
                    assert_eq!(
                        read_za_lane(&s, r * vstride2 + row, e * 2, SveSize::H),
                        0x4400,
                        "len {len} fmlal vgx2 group {r} row {row} lane {e}"
                    );
                }
            }
        }

        // The multiple-vectors shape multiplies the matching members of the Zm group:
        // Z2 is 2.0 and Z3 is 3.0, so the second member accumulates 1.0 + 1.5 * 3.0.
        fill_z(&mut s, 3, SveSize::B, 0x44);
        let base = 2 % vstride2;
        for r in 0..2u32 {
            for row in 0..2u32 {
                for e in 0..elements_h {
                    write_za_lane(&mut s, base + r * vstride2 + row, e * 2, SveSize::H, 0x3c00);
                }
            }
        }
        step_word(&mut s, &mut m, 0xc1a2_0821).unwrap();
        for r in 0..2u32 {
            let expected = if r == 0 { 0x4400 } else { 0x4580 };
            for row in 0..2u32 {
                for e in 0..elements_h {
                    assert_eq!(
                        read_za_lane(&s, base + r * vstride2 + row, e * 2, SveSize::H),
                        expected,
                        "len {len} fmlal multi group {r} row {row} lane {e}"
                    );
                }
            }
        }

        // The four-register group walks the quarter-stride group; the Zn group is
        // Z0-Z3 (1.5) and the Zm group Z4-Z7 (2.0).
        for r in 0..4u8 {
            fill_z(&mut s, r, SveSize::B, 0x3c);
        }
        for r in 4..8u8 {
            fill_z(&mut s, r, SveSize::B, 0x40);
        }
        for r in 0..4u32 {
            for row in 0..2u32 {
                for e in 0..elements_h {
                    write_za_lane(&mut s, r * vstride4 + row, e * 2, SveSize::H, 0x3c00);
                }
            }
        }
        step_word(&mut s, &mut m, 0xc1a5_0820).unwrap();
        for r in 0..4u32 {
            for row in 0..2u32 {
                for e in 0..elements_h {
                    assert_eq!(
                        read_za_lane(&s, r * vstride4 + row, e * 2, SveSize::H),
                        0x4400,
                        "len {len} fmlal vgx4 group {r} row {row} lane {e}"
                    );
                }
            }
        }

        // FPMR.LSCALE halves the product: 1.5 * 2.0 / 2 = 1.5, plus 1.0 = 2.5.
        crate::fpmr::write(&mut s, 0x1_0009);
        fill_z(&mut s, 0, SveSize::B, 0x3c);
        fill_z(&mut s, 2, SveSize::B, 0x40);
        for row in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, row, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, 0xc132_0c00).unwrap();
        for row in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, row, e * 2, SveSize::H),
                    0x4100,
                    "len {len} fmlal lscale row {row} lane {e}"
                );
            }
        }
    }

    // The form requires both streaming mode and PSTATE.ZA.
    for word in [0xc132_0c00u32, 0xc1c2_0c08, 0xc1a5_0820] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

#[test]
fn sme2_multi_vector_dot_products() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        let svl_bits = s.svl_bits();
        let svl = s.svl_bytes();
        let elements_s = svl_bits / 32;
        let elements_h = svl_bits / 16;
        let elements_d = svl_bits / 64;
        let vstride2 = svl / 2;
        let vstride4 = svl / 4;

        // SDOT ZA.S[w8, 0, VGx2], { Z0.B, Z1.B }, Z2.B: every destination element adds the
        // four bytes of Z0 (1,2,3,4) times Z2's four ones, so 10 and 20 per member.
        s.za.clear();
        for e in 0..elements_s {
            for i in 0..4u32 {
                let index = 4 * e + i;
                s.set_z_lane(0, SveSize::B, index, u64::from(i + 1));
                s.set_z_lane(1, SveSize::B, index, u64::from(2 * (i + 1)));
                s.set_z_lane(2, SveSize::B, index, 1);
            }
            write_za_lane(&mut s, 0, e * 4, SveSize::S, 0x100);
            write_za_lane(&mut s, vstride2, e * 4, SveSize::S, 0x100);
        }
        step_word(&mut s, &mut m, 0xc122_1400).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                0x10a,
                "len {len} sdot vgx2 row 0 lane {e}"
            );
            assert_eq!(
                read_za_lane(&s, vstride2, e * 4, SveSize::S),
                0x114,
                "len {len} sdot vgx2 row {vstride2} lane {e}"
            );
        }

        // The vector select register and offset select the destination rows:
        // (W8 + offs) MOD vstride, then stride by vstride.
        s.za.clear();
        s.set_xr(8, 1);
        for e in 0..elements_s {
            for i in 0..4u32 {
                s.set_z_lane(0, SveSize::B, 4 * e + i, 1);
                s.set_z_lane(1, SveSize::B, 4 * e + i, 1);
                s.set_z_lane(2, SveSize::B, 4 * e + i, 1);
            }
        }
        step_word(&mut s, &mut m, 0xc122_1402).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 3, e * 4, SveSize::S),
                4,
                "len {len} sdot selected row 3"
            );
            assert_eq!(
                read_za_lane(&s, 3 + vstride2, e * 4, SveSize::S),
                4,
                "len {len} sdot selected row {vstride2} + 3"
            );
        }
        s.set_xr(8, 0);

        // SDOT and UDOT 4-way, VGx4: 0xFF is -1 signed and 255 unsigned, so the same eight
        // products give -8 and 2040.
        for (word, unsigned) in [(0xc134_1400u32, false), (0xc134_1410, true)] {
            s.za.clear();
            for e in 0..elements_s {
                for i in 0..4u32 {
                    let index = 4 * e + i;
                    for reg in 0..4u8 {
                        s.set_z_lane(reg, SveSize::B, index, 0xff);
                    }
                    s.set_z_lane(4, SveSize::B, index, 2);
                }
            }
            step_word(&mut s, &mut m, word).unwrap();
            let expected = if unsigned {
                2040
            } else {
                u64::from(0xffff_fff8u32)
            };
            for r in 0..4u32 {
                for e in 0..elements_s {
                    assert_eq!(
                        read_za_lane(&s, r * vstride4, e * 4, SveSize::S),
                        expected,
                        "len {len} dot.vgx4 {word:#010x} member {r} lane {e}"
                    );
                }
            }
        }

        // SDOT 4-way .B with the multiple-vectors shape: member r of { Z0, Z1 } is dotted
        // with member r of { Z2, Z3 }, so the two rows receive 8 and 12.
        s.za.clear();
        for e in 0..elements_s {
            for i in 0..4u32 {
                let index = 4 * e + i;
                s.set_z_lane(0, SveSize::B, index, 1);
                s.set_z_lane(1, SveSize::B, index, 1);
                s.set_z_lane(2, SveSize::B, index, 2);
                s.set_z_lane(3, SveSize::B, index, 3);
            }
        }
        step_word(&mut s, &mut m, 0xc1a2_1400).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                8,
                "len {len} sdot multi member 0"
            );
            assert_eq!(
                read_za_lane(&s, vstride2, e * 4, SveSize::S),
                12,
                "len {len} sdot multi member 1"
            );
        }

        // USDOT is unsigned-by-signed and SUDOT signed-by-unsigned: 0xFF times 2 gives 510
        // or -2 per product, so 2040 or -8 per destination element.
        s.za.clear();
        for e in 0..elements_s {
            for i in 0..4u32 {
                let index = 4 * e + i;
                s.set_z_lane(0, SveSize::B, index, 0xff);
                s.set_z_lane(2, SveSize::B, index, 2);
            }
        }
        step_word(&mut s, &mut m, 0xc122_1408).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                2040,
                "len {len} usdot lane {e}"
            );
        }
        s.za.clear();
        step_word(&mut s, &mut m, 0xc122_1418).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                u64::from(0xffff_fff8u32),
                "len {len} sudot lane {e}"
            );
        }

        // SDOT 2-way .H to .S: 1*3 + 2*4 = 11 added to the accumulator.
        s.za.clear();
        for e in 0..elements_s {
            s.set_z_lane(0, SveSize::H, 2 * e, 1);
            s.set_z_lane(0, SveSize::H, 2 * e + 1, 2);
            s.set_z_lane(2, SveSize::H, 2 * e, 3);
            s.set_z_lane(2, SveSize::H, 2 * e + 1, 4);
            write_za_lane(&mut s, 0, e * 4, SveSize::S, 1);
        }
        step_word(&mut s, &mut m, 0xc162_1408).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                12,
                "len {len} sdot 2-way lane {e}"
            );
        }

        // SDOT 4-way .H to .D (FEAT_SME_I16I64): 1+2+3+4 = 10 added to a 64-bit element.
        s.za.clear();
        for e in 0..elements_d {
            for i in 0..4u32 {
                s.set_z_lane(0, SveSize::H, 4 * e + i, u64::from(i + 1));
                s.set_z_lane(2, SveSize::H, 4 * e + i, 1);
            }
            write_za_lane(&mut s, 0, e * 8, SveSize::D, 5);
        }
        step_word(&mut s, &mut m, 0xc162_1400).unwrap();
        for e in 0..elements_d {
            assert_eq!(
                read_za_lane(&s, 0, e * 8, SveSize::D),
                15,
                "len {len} sdot h-to-d lane {e}"
            );
        }

        // FDOT (2-way, FP16 to FP32): 1*3 + 2*5 = 13 plus 1.0 = 14.0.
        s.za.clear();
        for e in 0..elements_s {
            s.set_z_lane(0, SveSize::H, 2 * e, 0x3c00);
            s.set_z_lane(0, SveSize::H, 2 * e + 1, 0x4000);
            s.set_z_lane(2, SveSize::H, 2 * e, 0x4200);
            s.set_z_lane(2, SveSize::H, 2 * e + 1, 0x4500);
            write_za_lane(&mut s, 0, e * 4, SveSize::S, 0x3f80_0000);
        }
        step_word(&mut s, &mut m, 0xc122_1000).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                0x4160_0000,
                "len {len} fdot fp16 lane {e}"
            );
        }

        // BFDOT uses the SME2 BFloat16 dot add: 1*3 + 2*5 = 13 plus 1.0 = 14.0.
        s.za.clear();
        for e in 0..elements_s {
            s.set_z_lane(0, SveSize::H, 2 * e, 0x3f80);
            s.set_z_lane(0, SveSize::H, 2 * e + 1, 0x4000);
            s.set_z_lane(2, SveSize::H, 2 * e, 0x4040);
            s.set_z_lane(2, SveSize::H, 2 * e + 1, 0x40a0);
            write_za_lane(&mut s, 0, e * 4, SveSize::S, 0x3f80_0000);
        }
        step_word(&mut s, &mut m, 0xc122_1010).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                0x4160_0000,
                "len {len} bfdot lane {e}"
            );
        }

        // FDOT FP8 to .H with FPMR selecting E4M3 for both sources: 1*1 + 1*2 = 3.0 plus
        // 1.0 = 4.0.
        crate::fpmr::write(&mut s, 0x9);
        s.za.clear();
        for e in 0..elements_h {
            s.set_z_lane(0, SveSize::H, e, 0x3838);
            s.set_z_lane(2, SveSize::H, e, 0x4038);
            write_za_lane(&mut s, 0, e * 2, SveSize::H, 0x3c00);
        }
        step_word(&mut s, &mut m, 0xc122_1008).unwrap();
        for e in 0..elements_h {
            assert_eq!(
                read_za_lane(&s, 0, e * 2, SveSize::H),
                0x4400,
                "len {len} fdot fp8 to h lane {e}"
            );
        }

        // FDOT FP8 to .S (4-way): 1+1+1+2 = 5.0 plus 1.0 = 6.0.
        s.za.clear();
        for e in 0..elements_s {
            s.set_z_lane(0, SveSize::S, e, 0x3838_3838);
            s.set_z_lane(2, SveSize::S, e, 0x4038_3838);
            write_za_lane(&mut s, 0, e * 4, SveSize::S, 0x3f80_0000);
        }
        step_word(&mut s, &mut m, 0xc122_1018).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                0x40c0_0000,
                "len {len} fdot fp8 to s lane {e}"
            );
        }

        // FDOT 2-way, multiple vectors, VGx4: every Zn member is dotted with the matching
        // Zm member, and all four destination rows receive 1*2 + 1*2 = 4.0.
        crate::fpmr::write(&mut s, 0);
        s.za.clear();
        for e in 0..elements_s {
            for reg in 0..4u8 {
                s.set_z_lane(reg, SveSize::H, 2 * e, 0x3c00);
                s.set_z_lane(reg, SveSize::H, 2 * e + 1, 0x3c00);
                s.set_z_lane(reg + 4, SveSize::H, 2 * e, 0x4000);
                s.set_z_lane(reg + 4, SveSize::H, 2 * e + 1, 0x4000);
            }
        }
        step_word(&mut s, &mut m, 0xc1a5_1000).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * vstride4, e * 4, SveSize::S),
                    0x4080_0000,
                    "len {len} fdot multi member {r} lane {e}"
                );
            }
        }
    }

    // Every dot form requires streaming mode and PSTATE.ZA.
    for word in [
        0xc122_1400u32,
        0xc1a2_1400,
        0xc162_1408,
        0xc162_1400,
        0xc122_1000,
        0xc122_1010,
        0xc122_1008,
        0xc122_1018,
    ] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

/// The FEAT_SME2 by-element (indexed) integer dot products.
///
/// Each 128-bit source segment selects one element group by `index`; the destination walk is
/// `(Wv + offs) MOD (SVL/8/nreg)` as for the non-indexed forms. The horizontal classes
/// consume consecutive lanes per destination element, while the vertical
/// SVDOT/UVDOT/SUVDOT/USVDOT classes take lane 4e+r (2e+r for .H) of each of the four (two)
/// Zn group registers. The test covers .B, 2-way .H, 4-way .H-to-.D, VGx2/VGx4, all four
/// signedness classes, SVL 512/256/128 bits and the SM/ZA UNDEFINED cases.
#[test]
fn sme2_indexed_dot_products() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        let svl = s.svl_bytes();
        let svl_bits = s.svl_bits();
        let elements_s = svl_bits / 32;
        let elements_h = svl_bits / 16;
        let elements_d = svl_bits / 64;
        let vstride2 = svl / 2;
        let vstride4 = svl / 4;

        // SDOT ZA.S[w8, 0, vgx2], { Z0.B, Z1.B }, Z6.B[3]: every destination element adds
        // the four bytes of Zn at 4e..4e+3 times group 3 of each 128-bit Zm segment. The
        // unindexed groups are deliberately garbage.
        s.za.clear();
        s.set_xr(8, 0);
        for lane in 0..lanes(SveSize::B) {
            s.set_z_lane(6, SveSize::B, lane, 0x7f);
        }
        for e in 0..elements_s {
            for i in 0..4u32 {
                s.set_z_lane(0, SveSize::B, 4 * e + i, u64::from(i + 1));
                s.set_z_lane(1, SveSize::B, 4 * e + i, u64::from(2 * (i + 1)));
            }
            let sbase = 4 * (e / 4) + 3;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, 1);
            }
        }
        step_word(&mut s, &mut m, 0xc156_1c20).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                10,
                "len {len} sdot indexed vgx2 lane {e}"
            );
            assert_eq!(
                read_za_lane(&s, vstride2, e * 4, SveSize::S),
                20,
                "len {len} sdot indexed member 1 lane {e}"
            );
        }

        // UDOT is the unsigned class: 0xFF is 255 here and 2 per indexed lane, so four
        // products add 2040 to every destination element.
        s.za.clear();
        for lane in 0..lanes(SveSize::B) {
            s.set_z_lane(0, SveSize::B, lane, 0xff);
            s.set_z_lane(1, SveSize::B, lane, 0xff);
            s.set_z_lane(6, SveSize::B, lane, 0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 2;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, 2);
            }
        }
        step_word(&mut s, &mut m, 0xc156_1830).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                2040,
                "len {len} udot indexed lane {e}"
            );
        }

        // SUDOT is signed-by-unsigned: -1 * 2 = -2 per lane, -8 per element.
        s.za.clear();
        for lane in 0..lanes(SveSize::B) {
            s.set_z_lane(0, SveSize::B, lane, 0xff);
            s.set_z_lane(6, SveSize::B, lane, 0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 3;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, 2);
            }
        }
        step_word(&mut s, &mut m, 0xc156_1c38).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                u64::from(0xffff_fff8u32),
                "len {len} sudot indexed lane {e}"
            );
        }

        // USDOT is unsigned-by-signed: 255 * 2 = 510 per lane, 2040 per element.
        s.za.clear();
        for lane in 0..lanes(SveSize::B) {
            s.set_z_lane(0, SveSize::B, lane, 0xff);
            s.set_z_lane(6, SveSize::B, lane, 0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4);
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, 2);
            }
        }
        step_word(&mut s, &mut m, 0xc156_1028).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, 0, e * 4, SveSize::S),
                2040,
                "len {len} usdot indexed lane {e}"
            );
        }

        // SDOT ZA.S[w8, 0, vgx4], { Z0 - Z3 }, Z6.B[1]: member r of the Zn group uses Z[r],
        // so the four destination rows receive 4, 8, 12 and 16.
        s.za.clear();
        s.set_xr(8, 0);
        for lane in 0..lanes(SveSize::B) {
            s.set_z_lane(6, SveSize::B, lane, 0);
        }
        for r in 0..4u8 {
            for lane in 0..lanes(SveSize::B) {
                s.set_z_lane(r, SveSize::B, lane, u64::from(r) + 1);
            }
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 1;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, 1);
            }
        }
        step_word(&mut s, &mut m, 0xc156_9420).unwrap();
        let row = 0;
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride4, e * 4, SveSize::S),
                    4 * u64::from(r + 1),
                    "len {len} sdot indexed vgx4 member {r} lane {e}"
                );
            }
        }

        // SDOT ZA.S[w9, 6, vgx2], { Z4.H, Z5.H }, Z6.H[3]: the 2-way .H class and the
        // (Wv + offs) MOD (SVL/8/2) start row. W9 = 9 puts the group at row 15.
        s.za.clear();
        s.set_xr(9, 9);
        let row = (s.xr(9) as u32 + 6) % vstride2;
        for e in 0..elements_h {
            s.set_z_lane(4, SveSize::H, 2 * e, 5);
            s.set_z_lane(4, SveSize::H, 2 * e + 1, 6);
            s.set_z_lane(5, SveSize::H, 2 * e, 7);
            s.set_z_lane(5, SveSize::H, 2 * e + 1, 8);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 3;
            for i in 0..2u32 {
                s.set_z_lane(6, SveSize::H, 2 * sbase + i, 1);
            }
        }
        step_word(&mut s, &mut m, 0xc156_3c86).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, row, e * 4, SveSize::S),
                11,
                "len {len} sdot indexed 2-way h row {row} lane {e}"
            );
            assert_eq!(
                read_za_lane(&s, row + vstride2, e * 4, SveSize::S),
                15,
                "len {len} sdot indexed 2-way h member 1 lane {e}"
            );
        }

        // SDOT ZA.D[w9, 1, vgx2], { Z4.H, Z5.H }, Z6.H[1] (FEAT_SME_I16I64): four
        // halfwords per destination element and two indexed groups per segment.
        s.za.clear();
        let row = (s.xr(9) as u32 + 1) % vstride2;
        for lane in 0..lanes(SveSize::H) {
            s.set_z_lane(4, SveSize::H, lane, 1);
            s.set_z_lane(5, SveSize::H, lane, 2);
        }
        for e in 0..elements_d {
            let sbase = 2 * (e / 2) + 1;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::H, 4 * sbase + i, u64::from(i) + 2);
            }
        }
        step_word(&mut s, &mut m, 0xc1d6_2489).unwrap();
        for e in 0..elements_d {
            assert_eq!(
                read_za_lane(&s, row, e * 8, SveSize::D),
                14,
                "len {len} sdot indexed h-to-d row {row} lane {e}"
            );
            assert_eq!(
                read_za_lane(&s, row + vstride2, e * 8, SveSize::D),
                28,
                "len {len} sdot indexed h-to-d member 1 lane {e}"
            );
        }

        // SVDOT ZA.S[w8, 2, vgx4], { Z0 - Z3 }, Z6.B[2]: member r takes lane 4e+r from each
        // of the four group registers and multiplies the indexed group 2 of Zm. With
        // Z[i][4e+r] = (i + 1) + 10(r + 1) and Zm = i + 1 the row r sums to 30 + 100(r + 1).
        s.za.clear();
        s.set_xr(8, 5);
        let row = (s.xr(8) as u32 + 2) % vstride4;
        for i in 0..4u8 {
            for r in 0..4u32 {
                let value = u64::from(i) + 1 + 10 * u64::from(r + 1);
                for lane in 0..lanes(SveSize::B) {
                    if lane % 4 == r {
                        s.set_z_lane(i, SveSize::B, lane, value);
                    }
                }
            }
        }
        for lane in 0..lanes(SveSize::B) {
            s.set_z_lane(6, SveSize::B, lane, 0x7f);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 2;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, u64::from(i) + 1);
            }
        }
        step_word(&mut s, &mut m, 0xc156_8822).unwrap();
        for r in 0..4u32 {
            let expected = 130 + 100 * u64::from(r);
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride4, e * 4, SveSize::S),
                    expected,
                    "len {len} svdot member {r} lane {e}"
                );
            }
        }

        // UVDOT ZA.S[w8, 1, vgx2], { Z0.H, Z1.H }, Z6.H[1]: the vertical 2-way .H class.
        // Z0.H[2e] = 1, Z0.H[2e+1] = 2, Z1.H[2e] = 3, Z1.H[2e+1] = 4 and the indexed
        // group is [5, 7], so member 0 gets 1*5 + 3*7 = 26 and member 1 2*5 + 4*7 = 38.
        s.za.clear();
        let row = (s.xr(8) as u32 + 1) % vstride2;
        for e in 0..elements_h {
            s.set_z_lane(0, SveSize::H, 2 * e, 1);
            s.set_z_lane(0, SveSize::H, 2 * e + 1, 2);
            s.set_z_lane(1, SveSize::H, 2 * e, 3);
            s.set_z_lane(1, SveSize::H, 2 * e + 1, 4);
        }
        for lane in 0..lanes(SveSize::H) {
            s.set_z_lane(6, SveSize::H, lane, 0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 1;
            s.set_z_lane(6, SveSize::H, 2 * sbase, 5);
            s.set_z_lane(6, SveSize::H, 2 * sbase + 1, 7);
        }
        step_word(&mut s, &mut m, 0xc156_0431).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, row, e * 4, SveSize::S),
                26,
                "len {len} uvdot 2-way member 0 lane {e}"
            );
            assert_eq!(
                read_za_lane(&s, row + vstride2, e * 4, SveSize::S),
                38,
                "len {len} uvdot 2-way member 1 lane {e}"
            );
        }

        // SVDOT ZA.D[w8, 0, vgx4], { Z0.H - Z3.H }, Z6.H[1]: member r takes lane 4e+r of
        // every group register, so row r receives 10 * (r + 1).
        s.za.clear();
        let row = (s.xr(8) as u32) % vstride4;
        for i in 0..4u8 {
            for r in 0..4u32 {
                let value = (u64::from(i) + 1) * u64::from(r + 1);
                for lane in 0..lanes(SveSize::H) {
                    if lane % 4 == r {
                        s.set_z_lane(i, SveSize::H, lane, value);
                    }
                }
            }
        }
        for lane in 0..lanes(SveSize::H) {
            s.set_z_lane(6, SveSize::H, lane, 0);
        }
        for e in 0..elements_d {
            let sbase = 2 * (e / 2) + 1;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::H, 4 * sbase + i, 1);
            }
        }
        step_word(&mut s, &mut m, 0xc1d6_8c08).unwrap();
        for r in 0..4u32 {
            let expected = 10 * u64::from(r + 1);
            for e in 0..elements_d {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride4, e * 8, SveSize::D),
                    expected,
                    "len {len} svdot h-to-d member {r} lane {e}"
                );
            }
        }

        // SUVDOT is signed-by-unsigned and USVDOT unsigned-by-signed; both are 4-way .B.
        s.za.clear();
        let row = (s.xr(8) as u32) % vstride4;
        for lane in 0..lanes(SveSize::B) {
            for reg in 0..4u8 {
                s.set_z_lane(reg, SveSize::B, lane, 0xff);
            }
            s.set_z_lane(6, SveSize::B, lane, 0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 1;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, 2);
            }
        }
        step_word(&mut s, &mut m, 0xc156_8438).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, row, e * 4, SveSize::S),
                u64::from(0xffff_fff8u32),
                "len {len} suvdot lane {e}"
            );
        }

        s.za.clear();
        let row = (s.xr(8) as u32 + 3) % vstride4;
        for lane in 0..lanes(SveSize::B) {
            for reg in 0..4u8 {
                s.set_z_lane(reg, SveSize::B, lane, 0xff);
            }
            s.set_z_lane(6, SveSize::B, lane, 0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 3;
            for i in 0..4u32 {
                s.set_z_lane(6, SveSize::B, 4 * sbase + i, 0xff);
            }
        }
        step_word(&mut s, &mut m, 0xc156_8c2b).unwrap();
        for e in 0..elements_s {
            assert_eq!(
                read_za_lane(&s, row, e * 4, SveSize::S),
                u64::from(0xffff_fc04u32),
                "len {len} usvdot lane {e}"
            );
        }
    }

    // Every indexed dot form requires streaming mode and PSTATE.ZA.
    for word in [
        0xc156_1c20u32,
        0xc156_8822,
        0xc156_8438,
        0xc1d6_8c08,
        0xc1d6_2489,
    ] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

/// The FEAT_SME2 by-element (indexed) FP, BFloat16 and FP8 dot products.
///
/// Each 128-bit source segment selects one source group by `index`: the 2-way FP16/bf16 pair
/// and the 4-way FP8 group all use a two-bit index, while the 2-way FP8-to-FP16 form uses a
/// three-bit index. The test deliberately fills the non-indexed groups of Zm with garbage,
/// exercises VGx2 and VGx4 (all member rows), the (Wv + offs) MOD (SVL/8/nreg) destination
/// walk, the FPMR E4M3 selection and the SM/ZA UNDEFINED cases at SVL 512, 256 and 128 bits.
#[test]
fn sme2_indexed_fp_dot_products() {
    // fdot za.s[w9, 2, vgx2], { Z4.H, Z5.H }, Z6.H[1]
    const FDOT_H2: u32 = 0xc156_348a;
    // fdot za.s[w10, 5, vgx4], { Z24.H - Z27.H }, Z14.H[3]
    const FDOT_H4: u32 = 0xc15e_df0d;
    // bfdot za.s[w8, 6, vgx2], { Z8.H, Z9.H }, Z12.H[2]
    const BFDOT2: u32 = 0xc15c_191e;
    // bfdot za.s[w11, 7, vgx4], { Z28.H - Z31.H }, Z15.H[1]
    const BFDOT4: u32 = 0xc15f_f79f;
    // fdot za.h[w9, 3, vgx2], { Z4.B, Z5.B }, Z6.B[5]
    const FDOT_F8H2: u32 = 0xc1d6_28ab;
    // fdot za.h[w10, 5, vgx4], { Z12.B - Z15.B }, Z10.B[6]
    const FDOT_F8H4: u32 = 0xc11a_ddc5;
    // fdot za.s[w9, 2, vgx2], { Z4.B, Z5.B }, Z6.B[3]
    const FDOT_F8S2: u32 = 0xc156_2cba;
    // fdot za.s[w11, 7, vgx4], { Z28.B - Z31.B }, Z14.B[1]
    const FDOT_F8S4: u32 = 0xc15e_e78f;
    // binary16 1.0/2.0/3.0/4.0 and 2.0/4.0/6.0/8.0, as raw halfwords.
    const F16_ONE: [u64; 4] = [0x3c00, 0x4000, 0x4200, 0x4400];
    const F16_TWO: [u64; 4] = [0x4000, 0x4400, 0x4600, 0x4800];
    // BFloat16 1.0/2.0/3.0/4.0 and 2.0/4.0/6.0/8.0.
    const BF16_ONE: [u64; 4] = [0x3f80, 0x4000, 0x4040, 0x4080];
    const BF16_TWO: [u64; 4] = [0x4000, 0x4080, 0x40c0, 0x4100];

    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        let svl = s.svl_bytes();
        let svl_bits = s.svl_bits();
        let elements_s = svl_bits / 32;
        let elements_h = svl_bits / 16;
        let half_lanes = svl_bits / 16;
        let vstride2 = svl / 2;
        let vstride4 = svl / 4;

        // FDOT (2-way, FP16 to FP32), VGx2: index 1 selects the second halfword pair of
        // every 128-bit segment; every other group of Zm holds a large garbage value. Z4
        // carries 1.0/2.0 and Z5 2.0/4.0, so member 0 adds 1*3 + 2*5 = 13 and member 1
        // 2*3 + 4*5 = 26 to an accumulator of 1.0.
        s.za.clear();
        s.set_xr(9, 1);
        let row = (s.xr(9) as u32 + 2) % vstride2;
        for lane in 0..half_lanes {
            s.set_z_lane(6, SveSize::H, lane, 0x7c00);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 1;
            for i in 0..2u32 {
                let lane = 2 * e + i;
                s.set_z_lane(4, SveSize::H, lane, F16_ONE[i as usize]);
                s.set_z_lane(5, SveSize::H, lane, F16_TWO[i as usize]);
                s.set_z_lane(6, SveSize::H, 2 * sbase + i, [0x4200, 0x4500][i as usize]);
            }
            for r in 0..2u32 {
                write_za_lane(&mut s, row + r * vstride2, e * 4, SveSize::S, 0x3f80_0000);
            }
        }
        step_word(&mut s, &mut m, FDOT_H2).unwrap();
        for (r, expected) in [(0u32, 0x4160_0000u64), (1, 0x41d8_0000)] {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride2, e * 4, SveSize::S),
                    expected,
                    "len {len} fdot indexed vgx2 member {r} lane {e}"
                );
            }
        }

        // FDOT (2-way, FP16 to FP32), VGx4: member r uses Z[24+r] with (r+1) * (1.0, 2.0),
        // so row r receives 13(r+1) + 1.0.
        s.za.clear();
        s.set_xr(10, 5);
        let row = (s.xr(10) as u32 + 5) % vstride4;
        for lane in 0..half_lanes {
            s.set_z_lane(14, SveSize::H, lane, 0x7c00);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 3;
            for r in 0..4u8 {
                for i in 0..2u32 {
                    let lane = 2 * e + i;
                    s.set_z_lane(
                        24 + r,
                        SveSize::H,
                        lane,
                        if i == 0 {
                            F16_ONE[r as usize]
                        } else {
                            F16_TWO[r as usize]
                        },
                    );
                }
            }
            for i in 0..2u32 {
                s.set_z_lane(14, SveSize::H, 2 * sbase + i, [0x4200, 0x4500][i as usize]);
            }
            for r in 0..4u32 {
                write_za_lane(&mut s, row + r * vstride4, e * 4, SveSize::S, 0x3f80_0000);
            }
        }
        step_word(&mut s, &mut m, FDOT_H4).unwrap();
        for r in 0..4u32 {
            let expected = [0x4160_0000u64, 0x41d8_0000, 0x4220_0000, 0x4254_0000][r as usize];
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride4, e * 4, SveSize::S),
                    expected,
                    "len {len} fdot indexed vgx4 member {r} lane {e}"
                );
            }
        }

        // BFDOT, VGx2: 1*3 + 2*5 = 13 plus 1.0 with the second pair of each segment indexed.
        s.za.clear();
        s.set_xr(8, 4);
        let row = (s.xr(8) as u32 + 6) % vstride2;
        for lane in 0..half_lanes {
            s.set_z_lane(12, SveSize::H, lane, 0x7fc0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 2;
            for i in 0..2u32 {
                let lane = 2 * e + i;
                s.set_z_lane(8, SveSize::H, lane, BF16_ONE[i as usize]);
                s.set_z_lane(9, SveSize::H, lane, BF16_TWO[i as usize]);
                s.set_z_lane(12, SveSize::H, 2 * sbase + i, [0x4040, 0x40a0][i as usize]);
            }
            for r in 0..2u32 {
                write_za_lane(&mut s, row + r * vstride2, e * 4, SveSize::S, 0x3f80_0000);
            }
        }
        step_word(&mut s, &mut m, BFDOT2).unwrap();
        for (r, expected) in [(0u32, 0x4160_0000u64), (1, 0x41d8_0000)] {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride2, e * 4, SveSize::S),
                    expected,
                    "len {len} bfdot indexed vgx2 member {r} lane {e}"
                );
            }
        }

        // BFDOT, VGx4: all four members use the same pair values and add 13 + 1.0.
        s.za.clear();
        s.set_xr(11, 7);
        let row = (s.xr(11) as u32 + 7) % vstride4;
        for lane in 0..half_lanes {
            s.set_z_lane(15, SveSize::H, lane, 0x7fc0);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 1;
            for r in 0..4u8 {
                for i in 0..2u32 {
                    let lane = 2 * e + i;
                    s.set_z_lane(28 + r, SveSize::H, lane, BF16_ONE[i as usize]);
                }
            }
            for i in 0..2u32 {
                s.set_z_lane(15, SveSize::H, 2 * sbase + i, [0x4040, 0x40a0][i as usize]);
            }
            for r in 0..4u32 {
                write_za_lane(&mut s, row + r * vstride4, e * 4, SveSize::S, 0x3f80_0000);
            }
        }
        step_word(&mut s, &mut m, BFDOT4).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride4, e * 4, SveSize::S),
                    0x4160_0000,
                    "len {len} bfdot indexed vgx4 member {r} lane {e}"
                );
            }
        }

        // FDOT (2-way, FP8 to FP16), VGx2: E4M3 sources, index 5 picks the sixth 16-bit
        // group of each 128-bit segment. 1*1 + 1*2 = 3 plus 1.0 = 4.0.
        crate::fpmr::write(&mut s, 0x9);
        s.za.clear();
        s.set_xr(9, 1);
        let row = (s.xr(9) as u32 + 3) % vstride2;
        for lane in 0..elements_h {
            s.set_z_lane(6, SveSize::H, lane, 0x7e7e);
        }
        for e in 0..elements_h {
            let sbase = 8 * (e / 8) + 5;
            s.set_z_lane(4, SveSize::H, e, 0x3838);
            s.set_z_lane(5, SveSize::H, e, 0x3838);
            s.set_z_lane(6, SveSize::H, sbase, 0x4038);
        }
        for r in 0..2u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, row + r * vstride2, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, FDOT_F8H2).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride2, e * 2, SveSize::H),
                    0x4400,
                    "len {len} fdot fp8-to-h indexed vgx2 member {r} lane {e}"
                );
            }
        }

        // The same class in the VGx4 shape with the three-bit index 6.
        s.za.clear();
        s.set_xr(10, 5);
        let row = (s.xr(10) as u32 + 5) % vstride4;
        for lane in 0..elements_h {
            s.set_z_lane(10, SveSize::H, lane, 0x7e7e);
        }
        for e in 0..elements_h {
            let sbase = 8 * (e / 8) + 6;
            for r in 0..4u8 {
                s.set_z_lane(12 + r, SveSize::H, e, 0x3838);
            }
            s.set_z_lane(10, SveSize::H, sbase, 0x4038);
        }
        for r in 0..4u32 {
            for e in 0..elements_h {
                write_za_lane(&mut s, row + r * vstride4, e * 2, SveSize::H, 0x3c00);
            }
        }
        step_word(&mut s, &mut m, FDOT_F8H4).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride4, e * 2, SveSize::H),
                    0x4400,
                    "len {len} fdot fp8-to-h indexed vgx4 member {r} lane {e}"
                );
            }
        }

        // FDOT (4-way, FP8 to FP32), VGx2: 1+1+1+2 = 5 plus 1.0 = 6.0.
        s.za.clear();
        s.set_xr(9, 1);
        let row = (s.xr(9) as u32 + 2) % vstride2;
        for lane in 0..elements_s {
            s.set_z_lane(6, SveSize::S, lane, 0x7e7e_7e7e);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 3;
            s.set_z_lane(4, SveSize::S, e, 0x3838_3838);
            s.set_z_lane(5, SveSize::S, e, 0x3838_3838);
            s.set_z_lane(6, SveSize::S, sbase, 0x4038_3838);
        }
        for r in 0..2u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, row + r * vstride2, e * 4, SveSize::S, 0x3f80_0000);
            }
        }
        step_word(&mut s, &mut m, FDOT_F8S2).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride2, e * 4, SveSize::S),
                    0x40c0_0000,
                    "len {len} fdot fp8-to-s indexed vgx2 member {r} lane {e}"
                );
            }
        }

        // FDOT (4-way, FP8 to FP32), VGx4 with the two-bit index 1.
        s.za.clear();
        s.set_xr(11, 7);
        let row = (s.xr(11) as u32 + 7) % vstride4;
        for lane in 0..elements_s {
            s.set_z_lane(14, SveSize::S, lane, 0x7e7e_7e7e);
        }
        for e in 0..elements_s {
            let sbase = 4 * (e / 4) + 1;
            for r in 0..4u8 {
                s.set_z_lane(28 + r, SveSize::S, e, 0x3838_3838);
            }
            s.set_z_lane(14, SveSize::S, sbase, 0x4038_3838);
        }
        for r in 0..4u32 {
            for e in 0..elements_s {
                write_za_lane(&mut s, row + r * vstride4, e * 4, SveSize::S, 0x3f80_0000);
            }
        }
        step_word(&mut s, &mut m, FDOT_F8S4).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, row + r * vstride4, e * 4, SveSize::S),
                    0x40c0_0000,
                    "len {len} fdot fp8-to-s indexed vgx4 member {r} lane {e}"
                );
            }
        }
        crate::fpmr::write(&mut s, 0);
    }

    // Every indexed FP/BFloat16/FP8 dot form requires streaming mode and PSTATE.ZA.
    for word in [
        0xc156_348au32,
        0xc15e_df0d,
        0xc15c_191e,
        0xc15f_f79f,
        0xc1d6_28ab,
        0xc11e_ddc5,
        0xc156_2cba,
        0xc15e_e78f,
    ] {
        let mut s = new_state();
        let mut m = mem();
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        assert!(matches!(
            step_word(&mut s, &mut m, word),
            Err(Trap::Undefined { .. })
        ));
    }
}

/// The FEAT_SME2 widening multiply-accumulate long forms.
///
/// SMLAL/SMLSL/UMLAL/UMLSL widen each pair of 16-bit source elements into the 32-bit ZA
/// double-vector group: group row i (i = 0/1) consumes source lane 2*e+i of both sources.
/// The test pins the single-vector, multiple-and-single and multiple-vectors shapes at SVL
/// 512/256/128 bits, the signed/unsigned/subtracting classes, the vector-select register and
/// offset walk, the FP16 and BFloat16 widening FMLAL/BFMLSL fused forms, and the UNDEFINED
/// cases when streaming mode or PSTATE.ZA is clear.
#[test]
fn sme2_widening_multiply_accumulate_long() {
    // SMLAL ZA.S[w8, 0:1], Z0.H, Z1.H.
    const SMLAL: u32 = 0xc161_0c00;
    // SMLSL ZA.S[w8, 0:1], Z0.H, Z1.H.
    const SMLSL: u32 = 0xc161_0c08;
    // UMLAL ZA.S[w8, 0:1], Z0.H, Z1.H.
    const UMLAL: u32 = 0xc161_0c10;
    // UMLSL ZA.S[w8, 0:1], Z0.H, Z1.H.
    const UMLSL: u32 = 0xc161_0c18;
    // SMLAL ZA.S[w10, 4:5, vgx2], { Z0.H, Z1.H }, Z2.H.
    const SMLAL_MSS2: u32 = 0xc162_4802;
    // SMLAL ZA.S[w8, 0:1, vgx2], { Z0.H, Z1.H }, { Z2.H, Z3.H }.
    const SMLAL_MULTI2: u32 = 0xc1e2_0800;
    // SMLAL ZA.S[w9, 2:3], Z4.H, Z7.H: the offset and Wv walk, aligned to the group width.
    const SMLAL_OFF: u32 = 0xc167_2c81;

    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        let svl = s.svl_bytes();
        let svl_bits = s.svl_bits();
        let elements = svl_bits / 32;

        // Small distinct positive lane values keep the signed and unsigned products equal.
        for lane in 0..svl_bits / 16 {
            for r in 0..8u32 {
                s.set_z_lane(r as Reg, SveSize::H, lane, u64::from(lane * (r + 1) + 1));
            }
        }
        let src = |r: u32, lane: u32| i128::from(lane * (r + 1) + 1);

        // The single-vector shape writes the two rows of the double-vector group.
        for (word, sub) in [(SMLAL, false), (SMLSL, true), (UMLAL, false), (UMLSL, true)] {
            s.za.clear();
            step_word(&mut s, &mut m, word).unwrap();
            for i in 0..2u32 {
                for e in 0..elements {
                    let lane = 2 * e + i;
                    let product = src(0, lane) * src(1, lane);
                    let expected = if sub {
                        (-product) as u64 & 0xffff_ffff
                    } else {
                        product as u64 & 0xffff_ffff
                    };
                    assert_eq!(
                        read_za_lane(&s, i, e * 4, SveSize::S),
                        expected,
                        "len {len} word {word:#010x} row {i} lane {e}"
                    );
                }
            }
        }

        // The unsigned classes read the source bits without sign extension: 0xFFFF is 65535,
        // so the product is 0xFFFE0001 where the signed classes produce 1.
        s.za.clear();
        for lane in 0..svl_bits / 16 {
            s.set_z_lane(0, SveSize::H, lane, 0xffff);
            s.set_z_lane(1, SveSize::H, lane, 0xffff);
        }
        step_word(&mut s, &mut m, SMLAL).unwrap();
        for i in 0..2u32 {
            for e in 0..elements {
                assert_eq!(read_za_lane(&s, i, e * 4, SveSize::S), 1);
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, UMLAL).unwrap();
        for i in 0..2u32 {
            for e in 0..elements {
                assert_eq!(read_za_lane(&s, i, e * 4, SveSize::S), 0xfffe_0001);
            }
        }

        // "Multiple and single vector": member r uses Z[r] against the same Z2.
        for lane in 0..svl_bits / 16 {
            for r in 0..8u32 {
                s.set_z_lane(r as Reg, SveSize::H, lane, u64::from(lane * (r + 1) + 1));
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, SMLAL_MSS2).unwrap();
        let vstride = svl / 2;
        for r in 0..2u32 {
            for i in 0..2u32 {
                for e in 0..elements {
                    let lane = 2 * e + i;
                    let product = src(r, lane) * src(2, lane);
                    assert_eq!(
                        read_za_lane(&s, 4 + r * vstride + i, e * 4, SveSize::S),
                        product as u64 & 0xffff_ffff,
                        "len {len} mss member {r} row {i} lane {e}"
                    );
                }
            }
        }

        // "Multiple vectors": member r uses Z[r] and Z[2+r].
        s.za.clear();
        step_word(&mut s, &mut m, SMLAL_MULTI2).unwrap();
        for r in 0..2u32 {
            for i in 0..2u32 {
                for e in 0..elements {
                    let lane = 2 * e + i;
                    let product = src(r, lane) * src(2 + r, lane);
                    assert_eq!(
                        read_za_lane(&s, r * vstride + i, e * 4, SveSize::S),
                        product as u64 & 0xffff_ffff,
                        "len {len} multi member {r} row {i} lane {e}"
                    );
                }
            }
        }

        // Wv = 0 and offs = 2 select rows 2:3 of the double-vector group.
        s.za.clear();
        s.set_xr(9, 0);
        step_word(&mut s, &mut m, SMLAL_OFF).unwrap();
        for i in 0..2u32 {
            for e in 0..elements {
                let lane = 2 * e + i;
                let product = src(4, lane) * src(7, lane);
                assert_eq!(
                    read_za_lane(&s, 2 + i, e * 4, SveSize::S),
                    product as u64 & 0xffff_ffff,
                    "len {len} offs row {i} lane {e}"
                );
            }
        }

        // The by-element forms take the second lane from group 5 of each 128-bit segment:
        // sbase = e - e MOD 4, s = 2*sbase + 5.
        s.za.clear();
        step_word(&mut s, &mut m, 0xc1c1_9400).unwrap();
        for i in 0..2u32 {
            for e in 0..elements {
                let lane = 2 * e + i;
                let sbase = e - e % 4;
                let product = src(0, lane) * src(1, 2 * sbase + 5);
                assert_eq!(
                    read_za_lane(&s, i, e * 4, SveSize::S),
                    product as u64 & 0xffff_ffff,
                    "len {len} indexed row {i} lane {e}"
                );
            }
        }
        let vstride2 = svl / 2;
        s.za.clear();
        step_word(&mut s, &mut m, 0xc1d2_1804).unwrap();
        for r in 0..2u32 {
            for i in 0..2u32 {
                for e in 0..elements {
                    let lane = 2 * e + i;
                    let sbase = e - e % 4;
                    let product = src(r, lane) * src(2, 2 * sbase + 5);
                    assert_eq!(
                        read_za_lane(&s, r * vstride2 + i, e * 4, SveSize::S),
                        product as u64 & 0xffff_ffff,
                        "len {len} indexed vgx2 member {r} row {i} lane {e}"
                    );
                }
            }
        }
        let vstride4 = svl / 4;
        s.za.clear();
        step_word(&mut s, &mut m, 0xc1d2_9804).unwrap();
        for r in 0..4u32 {
            for i in 0..2u32 {
                for e in 0..elements {
                    let lane = 2 * e + i;
                    let sbase = e - e % 4;
                    let product = src(r, lane) * src(2, 2 * sbase + 5);
                    assert_eq!(
                        read_za_lane(&s, r * vstride4 + i, e * 4, SveSize::S),
                        product as u64 & 0xffff_ffff,
                        "len {len} indexed vgx4 member {r} row {i} lane {e}"
                    );
                }
            }
        }
    }

    // FMLAL/FMLSL widen FP16 to binary32 and use one fused rounding step; BFMLAL/BFMLSL do
    // the same for BFloat16.
    let mut s = new_state();
    let mut m = mem();
    start_sme(&mut s);
    s.za.clear();
    s.set_z_lane(0, SveSize::H, 0, 0x3e00); // 1.5
    s.set_z_lane(1, SveSize::H, 0, 0x4000); // 2.0
    step_word(&mut s, &mut m, 0xc121_0c00).unwrap(); // FMLAL
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0x4040_0000); // 3.0
    s.za.clear();
    step_word(&mut s, &mut m, 0xc121_0c08).unwrap(); // FMLSL
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0xc040_0000); // -3.0
    s.za.clear();
    s.set_z_lane(0, SveSize::H, 0, 0x3fc0); // BF16 1.5
    s.set_z_lane(1, SveSize::H, 0, 0x4000); // BF16 2.0
    step_word(&mut s, &mut m, 0xc121_0c10).unwrap(); // BFMLAL
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0x4040_0000);
    s.za.clear();
    step_word(&mut s, &mut m, 0xc121_0c18).unwrap(); // BFMLSL
    assert_eq!(read_za_lane(&s, 0, 0, SveSize::S), 0xc040_0000);

    // The widening classes require streaming mode and PSTATE.ZA.
    let mut plain = new_state();
    let mut plain_mem = mem();
    assert!(step_word(&mut plain, &mut plain_mem, SMLAL).is_err());
    plain.write_svcr(u64::from(rox_state::SVCR_SM), u64::from(rox_state::SVCR_SM));
    assert!(step_word(&mut plain, &mut plain_mem, SMLAL).is_err());
}

/// The FEAT_SME2 long-long widening multiply-accumulate classes.
///
/// SMLALL/SMLSLL/UMLALL/UMLSLL widen each 8-bit product into a 32-bit ZA element or each
/// 16-bit product into a 64-bit element. The destination is a quad-vector group: four ZA
/// rows starting at the aligned (Wv + offs) MOD (SVL/8/nreg) row, with group i consuming
/// source lane 4*e+i. The test covers the 8-to-32 and 16-to-64 classes, the signed and
/// unsigned products, the subtracting form, the multiple-and-single and multiple-vectors
/// groups at SVL 512, 256 and 128 bits.
#[test]
fn sme2_widening_multiply_accumulate_long_long() {
    // SMLALL ZA.S[w8, 0:3], Z0.B, Z1.B.
    const SMLALL_B: u32 = 0xc121_0400;
    // SMLSLL ZA.S[w8, 0:3], Z0.B, Z1.B.
    const SMLSLL_B: u32 = 0xc121_0408;
    // UMLALL ZA.S[w8, 0:3], Z0.B, Z1.B.
    const UMLALL_B: u32 = 0xc121_0410;
    // SMLALL ZA.D[w8, 0:3], Z0.H, Z1.H.
    const SMLALL_H: u32 = 0xc161_0400;
    // SMLALL ZA.S[w10, 4:7, vgx2], { Z6.B, Z7.B }, Z3.B.
    const SMLALL_B_MSS2: u32 = 0xc123_40c1;
    // SMLALL ZA.D[w10, 4:7, vgx4], { Z8.H - Z11.H }, { Z12.H - Z15.H }.
    const SMLALL_H_MULTI4: u32 = 0xc1ed_4101;

    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        s.set_smcr_el1(len);
        s.set_smcr_el3(len);
        start_sme(&mut s);
        let svl = s.svl_bytes();
        let svl_bits = s.svl_bits();
        let bsrc = |r: u32, lane: u32| i128::from((lane + 1 + r) & 0x7f);
        let hsrc = |r: u32, lane: u32| i128::from((lane + 1 + r) & 0x7fff);
        for lane in 0..svl {
            for r in 0..16u32 {
                s.set_z_lane(r as Reg, SveSize::B, lane, u64::from((lane + 1 + r) & 0x7f));
            }
        }

        // 8-bit to 32-bit, including the subtracting and unsigned classes.
        let elements_s = svl_bits / 32;
        for (word, sub) in [(SMLALL_B, false), (SMLSLL_B, true), (UMLALL_B, false)] {
            s.za.clear();
            step_word(&mut s, &mut m, word).unwrap();
            for i in 0..4u32 {
                for e in 0..elements_s {
                    let lane = 4 * e + i;
                    let product = bsrc(0, lane) * bsrc(1, lane);
                    let expected = if sub { -product } else { product } as u64 & 0xffff_ffff;
                    assert_eq!(
                        read_za_lane(&s, i, e * 4, SveSize::S),
                        expected,
                        "len {len} word {word:#010x} row {i} lane {e}"
                    );
                }
            }
        }

        // The unsigned classes do not sign-extend the byte before multiplying: 0xFF is 255,
        // so the product is 0xFE01 where the signed classes produce 1.
        s.za.clear();
        for lane in 0..svl {
            s.set_z_lane(0, SveSize::B, lane, 0xff);
            s.set_z_lane(1, SveSize::B, lane, 0xff);
        }
        step_word(&mut s, &mut m, SMLALL_B).unwrap();
        for i in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(read_za_lane(&s, i, e * 4, SveSize::S), 1);
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, UMLALL_B).unwrap();
        for i in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(read_za_lane(&s, i, e * 4, SveSize::S), 0xfe01);
            }
        }

        // 16-bit to 64-bit: Z0/Z1 are re-used as halfword sources here.
        for lane in 0..svl_bits / 16 {
            s.set_z_lane(0, SveSize::H, lane, u64::from((lane + 1) & 0x7fff));
            s.set_z_lane(1, SveSize::H, lane, u64::from((lane + 2) & 0x7fff));
        }
        let elements_d = svl_bits / 64;
        s.za.clear();
        step_word(&mut s, &mut m, SMLALL_H).unwrap();
        for i in 0..4u32 {
            for e in 0..elements_d {
                let lane = 4 * e + i;
                let product = hsrc(0, lane) * hsrc(1, lane);
                assert_eq!(
                    read_za_lane(&s, i, e * 8, SveSize::D),
                    product as u64,
                    "len {len} h-to-d row {i} lane {e}"
                );
            }
        }

        // "Multiple and single": VGx2, offset 4, member r uses Z[6+r] against Z3.
        s.za.clear();
        step_word(&mut s, &mut m, SMLALL_B_MSS2).unwrap();
        let vstride2 = svl / 2;
        for r in 0..2u32 {
            for i in 0..4u32 {
                for e in 0..elements_s {
                    let lane = 4 * e + i;
                    let product = bsrc(6 + r, lane) * bsrc(3, lane);
                    assert_eq!(
                        read_za_lane(&s, 4 + r * vstride2 + i, e * 4, SveSize::S),
                        product as u64 & 0xffff_ffff,
                        "len {len} ll mss member {r} row {i} lane {e}"
                    );
                }
            }
        }

        // "Multiple vectors": VGx4, offset 4, member r uses Z[8+r] and Z[12+r].
        for lane in 0..svl_bits / 16 {
            for r in 8..16u32 {
                s.set_z_lane(
                    r as Reg,
                    SveSize::H,
                    lane,
                    u64::from((lane + 1 + r) & 0x7fff),
                );
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, SMLALL_H_MULTI4).unwrap();
        let vstride4 = svl / 4;
        let base4 = 4 % vstride4;
        for r in 0..4u32 {
            for i in 0..4u32 {
                for e in 0..elements_d {
                    let lane = 4 * e + i;
                    let product = hsrc(8 + r, lane) * hsrc(12 + r, lane);
                    assert_eq!(
                        read_za_lane(&s, base4 + r * vstride4 + i, e * 8, SveSize::D),
                        product as u64,
                        "len {len} ll multi member {r} row {i} lane {e}"
                    );
                }
            }
        }

        // The by-element long-long forms select one element group of each 128-bit source
        // segment: s = 4*(e - e MOD 4) + index for the 8-bit class and
        // s = 4*(e - e MOD 2) + index for the 16-bit class.
        for lane in 0..svl {
            for r in 0..4u32 {
                s.set_z_lane(r as Reg, SveSize::B, lane, u64::from((lane + 1 + r) & 0x7f));
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, 0xc101_1c00).unwrap(); // index 7 single
        for i in 0..4u32 {
            for e in 0..elements_s {
                let sbase = e - e % 4;
                let product = bsrc(0, 4 * e + i) * bsrc(1, 4 * sbase + 7);
                assert_eq!(
                    read_za_lane(&s, i, e * 4, SveSize::S),
                    product as u64 & 0xffff_ffff,
                    "len {len} ll indexed b row {i} lane {e}"
                );
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, 0xc112_0c06).unwrap(); // VGx2, index 15
        for r in 0..2u32 {
            for i in 0..4u32 {
                for e in 0..elements_s {
                    let sbase = e - e % 4;
                    let product = bsrc(r, 4 * e + i) * bsrc(2, 4 * sbase + 15);
                    assert_eq!(
                        read_za_lane(&s, r * vstride2 + i, e * 4, SveSize::S),
                        product as u64 & 0xffff_ffff,
                        "len {len} ll indexed b vgx2 member {r} row {i} lane {e}"
                    );
                }
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, 0xc112_8802).unwrap(); // VGx4, index 9
        for r in 0..4u32 {
            for i in 0..4u32 {
                for e in 0..elements_s {
                    let sbase = e - e % 4;
                    let product = bsrc(r, 4 * e + i) * bsrc(2, 4 * sbase + 9);
                    assert_eq!(
                        read_za_lane(&s, r * vstride4 + i, e * 4, SveSize::S),
                        product as u64 & 0xffff_ffff,
                        "len {len} ll indexed b vgx4 member {r} row {i} lane {e}"
                    );
                }
            }
        }

        for lane in 0..svl_bits / 16 {
            for r in 0..4u32 {
                s.set_z_lane(
                    r as Reg,
                    SveSize::H,
                    lane,
                    u64::from((lane + 1 + r) & 0x7fff),
                );
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, 0xc181_8c00).unwrap(); // index 7 single
        for i in 0..4u32 {
            for e in 0..elements_d {
                let sbase = e - e % 2;
                let product = hsrc(0, 4 * e + i) * hsrc(1, 4 * sbase + 7);
                assert_eq!(
                    read_za_lane(&s, i, e * 8, SveSize::D),
                    product as u64,
                    "len {len} ll indexed h row {i} lane {e}"
                );
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, 0xc192_0402).unwrap(); // VGx2, index 5
        for r in 0..2u32 {
            for i in 0..4u32 {
                for e in 0..elements_d {
                    let sbase = e - e % 2;
                    let product = hsrc(r, 4 * e + i) * hsrc(2, 4 * sbase + 5);
                    assert_eq!(
                        read_za_lane(&s, r * vstride2 + i, e * 8, SveSize::D),
                        product as u64,
                        "len {len} ll indexed h vgx2 member {r} row {i} lane {e}"
                    );
                }
            }
        }
        s.za.clear();
        step_word(&mut s, &mut m, 0xc192_8006).unwrap(); // VGx4, index 3
        for r in 0..4u32 {
            for i in 0..4u32 {
                for e in 0..elements_d {
                    let sbase = e - e % 2;
                    let product = hsrc(r, 4 * e + i) * hsrc(2, 4 * sbase + 3);
                    assert_eq!(
                        read_za_lane(&s, r * vstride4 + i, e * 8, SveSize::D),
                        product as u64,
                        "len {len} ll indexed h vgx4 member {r} row {i} lane {e}"
                    );
                }
            }
        }
    }
}

#[test]
fn sme2_sel_zip_uzp_execute() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        // The permutes and SEL require streaming mode but not PSTATE.ZA.
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        let vl = s.svl_bytes();
        let lanes_b = vl as u32;
        let lanes_h = vl / 2;
        let lanes_s = vl / 4;

        // ZIP {z0.b, z1.b}, z2.b, z3.b: each destination takes one half of the interleave.
        let mut zn = ZReg::ZERO;
        let mut zm = ZReg::ZERO;
        for e in 0..lanes_b {
            zn.set_lane(SveSize::B, e, 0x10 + u64::from(e));
            zm.set_lane(SveSize::B, e, 0x80 + u64::from(e));
        }
        s.set_zr(2, zn);
        s.set_zr(3, zm);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc123_d040).unwrap();
        let pairs = lanes_b / 2;
        for r in 0..2u32 {
            let base = r * pairs;
            for p in 0..pairs {
                assert_eq!(
                    s.zr(r as u8).lane(SveSize::B, 2 * p),
                    0x10 + u64::from(base + p),
                    "len {len} zip b r{r} p{p}"
                );
                assert_eq!(
                    s.zr(r as u8).lane(SveSize::B, 2 * p + 1),
                    0x80 + u64::from(base + p),
                    "len {len} zip b r{r} p{p}"
                );
            }
        }

        // UZP {z4.h, z5.h}, z6.h, z7.h: destination 0 takes the even elements of each
        // source and destination 1 the odd ones, each filling one half of the destination.
        let mut zn = ZReg::ZERO;
        let mut zm = ZReg::ZERO;
        for e in 0..lanes_h {
            zn.set_lane(SveSize::H, e, 0x1000 + u64::from(e));
            zm.set_lane(SveSize::H, e, 0x2000 + u64::from(e));
        }
        s.set_zr(6, zn);
        s.set_zr(7, zm);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc167_d0c5).unwrap();
        let pairs = lanes_h / 2;
        for r in 0..2u32 {
            let operand = if r == 0 { &zn } else { &zm };
            let base = r * pairs;
            for p in 0..pairs {
                assert_eq!(
                    s.zr(4).lane(SveSize::H, base + p),
                    operand.lane(SveSize::H, 2 * p),
                    "len {len} uzp h even r{r} p{p}"
                );
                assert_eq!(
                    s.zr(5).lane(SveSize::H, base + p),
                    operand.lane(SveSize::H, 2 * p + 1),
                    "len {len} uzp h odd r{r} p{p}"
                );
            }
        }

        // ZIP {z8.s - z11.s}, {z12.s - z15.s}: the four-register class takes one source group.
        let mut sources = [ZReg::ZERO; 4];
        for (k, source) in sources.iter_mut().enumerate() {
            for e in 0..lanes_s {
                source.set_lane(SveSize::S, e, 0x100 * (k as u64 + 1) + u64::from(e));
            }
            s.set_zr(12 + k as u8, *source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1b6_e188).unwrap();
        let quads = lanes_s / 4;
        for r in 0..4u32 {
            let base = r * quads;
            for q in 0..quads {
                for k in 0..4u32 {
                    assert_eq!(
                        s.zr(8 + r as u8).lane(SveSize::S, 4 * q + k),
                        sources[k as usize].lane(SveSize::S, base + q),
                        "len {len} zip s vgx4 r{r} q{q} k{k}"
                    );
                }
            }
        }

        // UZP {z0.b - z3.b}, {z4.b - z7.b}: destination k takes the k-th of every group of
        // four, with each source filling one quarter of the destination.
        let mut sources = [ZReg::ZERO; 4];
        for (k, source) in sources.iter_mut().enumerate() {
            for e in 0..lanes_b {
                source.set_lane(SveSize::B, e, 0x40 * (k as u64 + 1) + u64::from(e));
            }
            s.set_zr(4 + k as u8, *source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc136_e082).unwrap();
        let quads = lanes_b / 4;
        for r in 0..4u32 {
            let base = r * quads;
            for q in 0..quads {
                for k in 0..4u32 {
                    assert_eq!(
                        s.zr(k as u8).lane(SveSize::B, base + q),
                        sources[r as usize].lane(SveSize::B, 4 * q + k),
                        "len {len} uzp b vgx4 r{r} q{q} k{k}"
                    );
                }
            }
        }

        // SEL {z0.h, z1.h}, pn8, {z2.h, z3.h}, {z4.h, z5.h} with a 16-bit counter of three
        // active elements: the first three destination elements take Zn, the rest take Zm,
        // and the second destination register is entirely Zm.
        let mut zn = ZReg::ZERO;
        let mut zm = ZReg::ZERO;
        for e in 0..lanes_h {
            zn.set_lane(SveSize::H, e, 0x2000 + u64::from(e));
            zm.set_lane(SveSize::H, e, 0x4000 + u64::from(e));
        }
        s.set_zr(2, zn);
        s.set_zr(3, zn);
        s.set_zr(4, zm);
        s.set_zr(5, zm);
        s.set_pr(8, 0x000e); // EncodePredCount(.H, count = 3)
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc164_8040).unwrap();
        for e in 0..lanes_h {
            let expected = if e < 3 {
                0x2000 + u64::from(e)
            } else {
                0x4000 + u64::from(e)
            };
            assert_eq!(
                s.zr(0).lane(SveSize::H, e),
                expected,
                "len {len} sel h z0 e{e}"
            );
            assert_eq!(
                s.zr(1).lane(SveSize::H, e),
                0x4000 + u64::from(e),
                "len {len} sel h z1 e{e}"
            );
        }
        // The invert bit makes the same counter select Zm for the first three elements and
        // Zn for the rest.
        s.set_pr(8, 0x800e);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc164_8040).unwrap();
        for e in 0..lanes_h {
            let expected = if e < 3 {
                0x4000 + u64::from(e)
            } else {
                0x2000 + u64::from(e)
            };
            assert_eq!(
                s.zr(0).lane(SveSize::H, e),
                expected,
                "len {len} sel inverted e{e}"
            );
            assert_eq!(s.zr(1).lane(SveSize::H, e), 0x2000 + u64::from(e));
        }

        // SEL four registers at .S: PN15 with a 32-bit counter of three active elements.
        for r in 0..4u32 {
            let mut a = ZReg::ZERO;
            let mut b = ZReg::ZERO;
            for e in 0..lanes_s {
                a.set_lane(SveSize::S, e, 0x1000 * (r as u64 + 1) + u64::from(e));
                b.set_lane(SveSize::S, e, 0x8000 * (r as u64 + 1) + u64::from(e));
            }
            s.set_zr(8 + r as u8, a);
            s.set_zr(12 + r as u8, b);
        }
        s.set_pr(15, 0x001c); // EncodePredCount(.S, count = 3)
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1ad_9d04).unwrap();
        // The expanded predicate spans the whole four-register group, so with three active
        // counter elements only the first three elements of the first destination register
        // take Zn; every other element takes Zm.
        for r in 0..4u32 {
            for e in 0..lanes_s {
                let expected = if r == 0 && e < 3 {
                    0x1000 * (r as u64 + 1) + u64::from(e)
                } else {
                    0x8000 * (r as u64 + 1) + u64::from(e)
                };
                assert_eq!(
                    s.zr(4 + r as u8).lane(SveSize::S, e),
                    expected,
                    "len {len} sel s vgx4 r{r} e{e}"
                );
            }
        }
    }

    // Without streaming mode both classes are UNDEFINED.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc123_d040),
        Err(Trap::Undefined { .. })
    ));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc164_8040),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_zip_128_bit_requires_enough_vector_length() {
    // At SVL = 128 bits the two-register 128-bit ZIP has fewer elements than it needs and
    // is UNDEFINED, and the four-register form is also UNDEFINED at SVL = 256.
    for len in [0u64, 1] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        s.pc = PC;
        assert!(matches!(
            step_word(&mut s, &mut m, 0xc137_e080),
            Err(Trap::Undefined { .. })
        ));
    }

    // At SVL = 256 the two-register form executes with one element per destination half.
    let mut s = new_state();
    let mut m = mem();
    let value = u64::from(SMCR_FA64) | 1;
    s.set_smcr_el1(value);
    s.set_smcr_el3(value);
    s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
    let mut zn = ZReg::ZERO;
    let mut zm = ZReg::ZERO;
    for i in 0..2u32 {
        let a = [0x11u8 + i as u8; 16];
        let b = [0x22u8 + i as u8; 16];
        let a_off = (i * 16) as usize;
        let b_off = (i * 16) as usize;
        zn.words[a_off / 8] = u64::from_le_bytes(a[..8].try_into().unwrap());
        zn.words[a_off / 8 + 1] = u64::from_le_bytes(a[8..].try_into().unwrap());
        zm.words[b_off / 8] = u64::from_le_bytes(b[..8].try_into().unwrap());
        zm.words[b_off / 8 + 1] = u64::from_le_bytes(b[8..].try_into().unwrap());
    }
    s.set_zr(2, zn);
    s.set_zr(3, zm);
    s.pc = PC;
    step_word(&mut s, &mut m, 0xc123_d440).unwrap(); // zip {z0.q, z1.q}, z2.q, z3.q
    let z0 = s.zr(0).to_bytes();
    let z1 = s.zr(1).to_bytes();
    let mut expect0 = [0u8; 32];
    expect0[..16].copy_from_slice(&[0x11u8; 16]);
    expect0[16..].copy_from_slice(&[0x22u8; 16]);
    assert_eq!(&z0[..32], &expect0[..]);
    assert_eq!(&z1[..16], &[0x12u8; 16][..]);
    assert_eq!(&z1[16..32], &[0x23u8; 16][..]);
}

#[test]
fn sme2_sunpk_uunpk_execute() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        let vl = s.svl_bytes();
        let lanes_b = vl as u32;

        // SUNPK {z0.h, z1.h}, z2.b: each destination half is one source half sign-extended.
        let mut source = ZReg::ZERO;
        for e in 0..lanes_b {
            source.set_lane(SveSize::B, e, 0x80 + u64::from(e));
        }
        s.set_zr(2, source);
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc165_e040).unwrap();
        let elements = lanes_b / 2;
        for r in 0..2u32 {
            for e in 0..elements {
                let byte = (0x80 + r * elements + e) as u8;
                let expected = (byte as i8 as i16 as u16) as u64;
                assert_eq!(
                    s.zr(r as u8).lane(SveSize::H, e),
                    expected,
                    "len {len} sunpk h r{r} e{e}"
                );
            }
        }

        // UUNPK {z0.h, z1.h}, z2.b: the same shape with zero extension.
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc165_e041).unwrap();
        for r in 0..2u32 {
            for e in 0..elements {
                let expected = 0x80 + u64::from(r * elements + e);
                assert_eq!(
                    s.zr(r as u8).lane(SveSize::H, e),
                    expected,
                    "len {len} uunpk h r{r} e{e}"
                );
            }
        }

        // SUNPK {z0.h - z3.h}, {z2.b, z3.b}: two source registers, one per destination pair.
        let mut sources = [ZReg::ZERO; 2];
        for (k, source) in sources.iter_mut().enumerate() {
            for e in 0..lanes_b {
                source.set_lane(SveSize::B, e, 0x40 * (k as u64 + 1) + u64::from(e));
            }
            s.set_zr(2 + k as u8, *source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc175_e040).unwrap();
        for r in 0..4u32 {
            let operand = &sources[(r / 2) as usize];
            for e in 0..elements {
                let byte = operand.lane(SveSize::B, (r % 2) * elements + e) as u8;
                let expected = (byte as i8 as i16 as u16) as u64;
                assert_eq!(
                    s.zr(r as u8).lane(SveSize::H, e),
                    expected,
                    "len {len} sunpk h vgx4 r{r} e{e}"
                );
            }
        }

        // SUNPK {z4.d - z7.d}, {z8.s, z9.s}: sign extension from 32 to 64 bits.
        let lanes_s = vl / 4;
        let mut sources = [ZReg::ZERO; 2];
        for (k, source) in sources.iter_mut().enumerate() {
            for e in 0..lanes_s {
                source.set_lane(
                    SveSize::S,
                    e,
                    0x8000_0000 + 0x1000 * k as u64 + u64::from(e),
                );
            }
            s.set_zr(8 + k as u8, *source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1f5_e104).unwrap();
        let elements_d = vl / 8;
        for r in 0..4u32 {
            let operand = &sources[(r / 2) as usize];
            for e in 0..elements_d {
                let raw = operand.lane(SveSize::S, (r % 2) * elements_d + e);
                let expected = (raw as u32 as i32 as i64) as u64;
                assert_eq!(
                    s.zr(4 + r as u8).lane(SveSize::D, e),
                    expected,
                    "len {len} sunpk d vgx4 r{r} e{e}"
                );
            }
        }
    }

    // Without streaming mode the unpack instructions are UNDEFINED.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc165_e040),
        Err(Trap::Undefined { .. })
    ));
}

/// Architectural expectation of one saturating rounding shift-right-narrow element.
fn rshr_expected(
    raw: u64,
    src: SveSize,
    dest: SveSize,
    shift: u32,
    unsigned_source: bool,
    unsigned_dest: bool,
) -> u64 {
    let bits = dest.bits();
    let max = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if unsigned_source {
        let value = u128::from(raw) + (1u128 << (shift - 1));
        let shifted = value >> shift;
        return shifted.min(u128::from(max)) as u64;
    }
    let sign = 64 - src.bits();
    let signed = ((raw << sign) as i64 >> sign) as i128;
    let rounded = (signed + (1i128 << (shift - 1))) >> shift;
    if unsigned_dest {
        rounded.clamp(0, i128::from(max)) as u64
    } else {
        let min = -(1i128 << (bits - 1));
        let smax = (1i128 << (bits - 1)) - 1;
        let clamped = rounded.clamp(min, smax) as i64 as u64;
        if bits == 64 { clamped } else { clamped & max }
    }
}

#[test]
#[allow(clippy::needless_range_loop)]
fn sme2_rshr_execute() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
        let vl = s.svl_bits();

        // SQRSHR z0.h, {z2.s, z3.s}, #3: signed 32-bit values rounded and saturated into
        // 16-bit halves, source register r filling dest elements r*elements..(r+1)*elements.
        let elements = (vl / 32) as usize;
        let mut sources = [ZReg::ZERO; 4];
        for (r, source) in sources.iter_mut().enumerate() {
            for e in 0..elements {
                let lane = match (r, e) {
                    (0, 0) => 0x7fff_ffffu64, // saturates positive
                    (0, 1) => 0x8000_0000,    // saturates negative
                    (0, 2) => 3,              // rounds down to 0
                    (0, 3) => 4,              // rounds up to 1
                    (0, _) => (-5i64) as u64, // arithmetic shift keeps -1
                    (_, e) => (0x1000 * (r as u64 + 1) + e as u64) & 0xffff_ffff,
                };
                source.set_lane(SveSize::S, e as u32, lane);
            }
            s.set_zr(2 + r as u8, *source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1ed_d440).unwrap();
        for r in 0..2usize {
            for e in 0..elements {
                let raw = sources[r].lane(SveSize::S, e as u32);
                let expected = rshr_expected(raw, SveSize::S, SveSize::H, 3, false, false);
                assert_eq!(
                    s.zr(0).lane(SveSize::H, (r * elements + e) as u32),
                    expected,
                    "len {len} sqrshr r{r} e{e}"
                );
            }
        }

        // SQRSHR z5.b, {z8.s-z11.s}, #7: four signed 32-bit sources into 8-bit quarters.
        for r in 0..4usize {
            let mut source = ZReg::ZERO;
            for e in 0..elements {
                let lane = match (r, e) {
                    (0, 0) => 0x7fff_ffffu64,
                    (0, 1) => 0xffff_ff80, // -128
                    (0, 2) => 0xffff_ff7f, // -129, saturates to -128
                    (1, 0) => 0x0000_00ff,
                    (2, 0) => 0x0000_0100, // rounds to 2
                    (_, _) => (0x0100_0000 * (r as u64 + 1) + e as u64) & 0xffff_ffff,
                };
                source.set_lane(SveSize::S, e as u32, lane);
            }
            s.set_zr(8 + r as u8, source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc179_d905).unwrap();
        for r in 0..4usize {
            for e in 0..elements {
                let raw = s.zr((8 + r) as u8).lane(SveSize::S, e as u32);
                let expected = rshr_expected(raw, SveSize::S, SveSize::B, 7, false, false);
                assert_eq!(
                    s.zr(5).lane(SveSize::B, (r * elements + e) as u32),
                    expected,
                    "len {len} sqrshr b vgx4 r{r} e{e}"
                );
            }
        }

        // SQRSHRU z10.h, {z12.s, z13.s}, #3: signed source, unsigned destination; negative
        // values saturate to zero.
        let mut sources = [ZReg::ZERO; 2];
        for (r, source) in sources.iter_mut().enumerate() {
            for e in 0..elements {
                let lane = match (r, e) {
                    (0, 0) => 0xffff_fff8u64, // -8 -> -1 -> 0
                    (0, 1) => 0x7fff_ffff,
                    (1, 0) => 0x0000_0020,
                    _ => (0x2000 * (r as u64 + 1) + e as u64) & 0xffff_ffff,
                };
                source.set_lane(SveSize::S, e as u32, lane);
            }
            s.set_zr(12 + r as u8, *source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1fd_d58a).unwrap();
        for r in 0..2usize {
            for e in 0..elements {
                let raw = sources[r].lane(SveSize::S, e as u32);
                let expected = rshr_expected(raw, SveSize::S, SveSize::H, 3, false, true);
                assert_eq!(
                    s.zr(10).lane(SveSize::H, (r * elements + e) as u32),
                    expected,
                    "len {len} sqrshru r{r} e{e}"
                );
            }
        }

        // UQRSHR z8.h, {z10.s, z11.s}, #16: unsigned source rounding.
        let mut sources = [ZReg::ZERO; 2];
        for (r, source) in sources.iter_mut().enumerate() {
            for e in 0..elements {
                source.set_lane(
                    SveSize::S,
                    e as u32,
                    0xffff_0000 + (r as u64) * 0x8000 + e as u64,
                );
            }
            s.set_zr(10 + r as u8, *source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1e0_d568).unwrap();
        for r in 0..2usize {
            for e in 0..elements {
                let raw = sources[r].lane(SveSize::S, e as u32);
                let expected = rshr_expected(raw, SveSize::S, SveSize::H, 16, true, true);
                assert_eq!(
                    s.zr(8).lane(SveSize::H, (r * elements + e) as u32),
                    expected,
                    "len {len} uqrshr r{r} e{e}"
                );
            }
        }

        // SQRSHRN z12.b, {z16.s-z19.s}, #5: four-way interleaved packing.
        for r in 0..4usize {
            let mut source = ZReg::ZERO;
            for e in 0..elements {
                source.set_lane(
                    SveSize::S,
                    e as u32,
                    (r as u64 + 1) * 0x0100_0000 + e as u64,
                );
            }
            s.set_zr(16 + r as u8, source);
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc17b_de0c).unwrap();
        for e in 0..elements {
            for r in 0..4usize {
                let raw = s.zr((16 + r) as u8).lane(SveSize::S, e as u32);
                let expected = rshr_expected(raw, SveSize::S, SveSize::B, 5, false, false);
                assert_eq!(
                    s.zr(12).lane(SveSize::B, (4 * e + r) as u32),
                    expected,
                    "len {len} sqrshrn e{e} r{r}"
                );
            }
        }

        // SQRSHR z6.h, {z8.d-z11.d}, #40 and #9: the two tsize encodings of the .D to .H
        // class, one per 32-value shift range.
        for (word, shift) in [(0xc1b8_d906u32, 40u32), (0xc1f7_d907, 9)] {
            let elements_d = (vl / 64) as usize;
            for r in 0..4usize {
                let mut source = ZReg::ZERO;
                for e in 0..elements_d {
                    let lane = (0x7000_0000u64 * (r as u64 + 1) + e as u64) & u64::MAX;
                    source.set_lane(SveSize::D, e as u32, lane);
                }
                s.set_zr(8 + r as u8, source);
            }
            s.pc = PC;
            step_word(&mut s, &mut m, word).unwrap();
            let zd = if shift == 40 { 6 } else { 7 };
            for r in 0..4usize {
                for e in 0..elements_d {
                    let raw = s.zr((8 + r) as u8).lane(SveSize::D, e as u32);
                    let expected = rshr_expected(raw, SveSize::D, SveSize::H, shift, false, false);
                    assert_eq!(
                        s.zr(zd).lane(SveSize::H, (r * elements_d + e) as u32),
                        expected,
                        "len {len} sqrshr d shift {shift} r{r} e{e}"
                    );
                }
            }
        }
    }

    // Without streaming mode the instruction is UNDEFINED.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc1ed_d440),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_sumlall_usmlall_execute() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        let vl = s.svl_bytes();
        let bits = s.svl_bits();
        let elements = bits / 32;
        let vstride = vl / 2;

        // Source bytes and the mixed-sign interpretation: SUMLALL reads the first source
        // signed and the second unsigned, USMLALL the other way round.
        let mut zn = [ZReg::ZERO; 2];
        let mut zm = ZReg::ZERO;
        for (r, source) in zn.iter_mut().enumerate() {
            for b in 0..vl {
                source.set_lane(
                    SveSize::B,
                    b,
                    ((b * (37 + 11 * r as u32) + 11) & 0xff) as u64,
                );
            }
            s.set_zr(r as u8, *source);
        }
        for b in 0..vl {
            zm.set_lane(SveSize::B, b, ((b * 29 + 200) & 0xff) as u64);
        }
        s.set_zr(2, zm);

        for (word, signed_n) in [(0xc122_0014u32, true), (0xc122_0004, false)] {
            s.za.clear();
            s.pc = PC;
            step_word(&mut s, &mut m, word).unwrap();
            for r in 0..2u32 {
                for i in 0..4u32 {
                    for e in 0..elements {
                        let lane = 4 * e + i;
                        let n = zn[r as usize].lane(SveSize::B, lane) as u8;
                        let mbyte = zm.lane(SveSize::B, lane) as u8;
                        let product = if signed_n {
                            i32::from(n as i8) * i32::from(mbyte)
                        } else {
                            i32::from(n) * i32::from(mbyte as i8)
                        };
                        let row = r * vstride + i;
                        assert_eq!(
                            read_za_lane(&s, row, e * 4, SveSize::S),
                            product as u32 as u64,
                            "len {len} mixed mac word {word:#010x} r{r} i{i} e{e}"
                        );
                    }
                }
            }
        }

        // Indexed VGx2 shapes take the second source from element 7 of every 128-bit
        // segment: SUMLALL (0xc112_0436) and USMLALL (0xc116_84a7, VGx4) at offset 4.
        let mut zm_idx = ZReg::ZERO;
        for b in 0..vl {
            zm_idx.set_lane(SveSize::B, b, ((b * 13 + 3) & 0xff) as u64);
        }
        s.set_zr(2, zm_idx);
        s.set_zr(6, zm_idx);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc112_0436).unwrap();
        for r in 0..2u32 {
            for i in 0..4u32 {
                for e in 0..elements {
                    let lane = 4 * e + i;
                    let n = zn[r as usize].lane(SveSize::B, lane) as u8;
                    let segment = e - e % 4;
                    let mbyte = zm_idx.lane(SveSize::B, 4 * segment + 7) as u8;
                    let product = i32::from(n as i8) * i32::from(mbyte);
                    assert_eq!(
                        read_za_lane(&s, r * vstride + i, e * 4, SveSize::S),
                        product as u32 as u64,
                        "len {len} sumlall indexed r{r} i{i} e{e}"
                    );
                }
            }
        }

        // USMLALL VGx4 indexed ({z0.b-z3.b}, Z6.B[7]) at offset 4: four ZA quad-vector groups starting at ZA row
        // (X[W8] + 4) MOD (SVL/8/4).
        let mut sources = [ZReg::ZERO; 4];
        for (r, source) in sources.iter_mut().enumerate() {
            for b in 0..vl {
                source.set_lane(SveSize::B, b, ((b + 31 * r as u32) & 0xff) as u64);
            }
            s.set_zr(r as u8, *source);
        }
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc116_8427).unwrap();
        let vstride4 = vl / 4;
        let base = 4u32 % vstride4;
        for r in 0..4u32 {
            for i in 0..4u32 {
                for e in 0..elements {
                    let lane = 4 * e + i;
                    let n = sources[r as usize].lane(SveSize::B, lane) as u8;
                    let segment = e - e % 4;
                    let mbyte = zm_idx.lane(SveSize::B, 4 * segment + 7) as u8;
                    let product = i32::from(n) * i32::from(mbyte as i8);
                    assert_eq!(
                        read_za_lane(&s, base + r * vstride4 + i, e * 4, SveSize::S),
                        product as u32 as u64,
                        "len {len} usmlall indexed vgx4 r{r} i{i} e{e}"
                    );
                }
            }
        }
    }

    // ZA and streaming mode are both required.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc122_0014),
        Err(Trap::Undefined { .. })
    ));
    s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc122_0014),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_fvdot_execute() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        let bits = s.svl_bits();
        let elements = bits / 32;
        let vstride = (bits / 8) / 2;

        // FP16: Z0 holds 1.0 at every even halfword and 7.0 at odd ones, Z1 holds 2.0 at
        // every even halfword and 9.0 at odd ones. The indexed pair from Z2 is (3.0, 4.0),
        // so member 0 computes 1*3 + 2*4 = 11 and member 1 computes 7*3 + 9*4 = 57.
        let mut z0 = ZReg::ZERO;
        let mut z1 = ZReg::ZERO;
        let mut zm = ZReg::ZERO;
        for e in 0..elements {
            z0.set_lane(SveSize::H, 2 * e, F16_ONE);
            z0.set_lane(SveSize::H, 2 * e + 1, F16_SEVEN);
            z1.set_lane(SveSize::H, 2 * e, F16_TWO);
            z1.set_lane(SveSize::H, 2 * e + 1, F16_NINE);
        }
        for e in 0..elements {
            // Every segment's indexed pair is (3.0, 4.0).
            zm.set_lane(SveSize::H, 2 * e, F16_THREE);
            zm.set_lane(SveSize::H, 2 * e + 1, F16_FOUR);
        }
        s.set_zr(0, z0);
        s.set_zr(1, z1);
        s.set_zr(2, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc152_0008).unwrap(); // fvdot za.s[w8, 0], {z0.h,z1.h}, z2.h[0]
        for r in 0..2u32 {
            let expected = if r == 0 { 11.0f32 } else { 57.0 };
            for e in 0..elements {
                assert_eq!(
                    read_za_lane(&s, r * vstride, e * 4, SveSize::S),
                    u64::from(expected.to_bits()),
                    "len {len} fvdot r{r} e{e}"
                );
            }
        }

        // Different index selects a different halfword pair. Set each segment's pair 3 to
        // (5.0, 6.0) and execute with index 3 at offset 4 on register W9.
        for e in 0..elements {
            zm.set_lane(SveSize::H, 2 * e + 3, F16_FIVE);
            zm.set_lane(SveSize::H, 2 * (e + 1) + 1, F16_SIX);
        }
        // Simpler and unambiguous: overwrite pair 3 of every 4-element segment.
        for segment in 0..(elements / 4) {
            let base = 4 * segment + 3;
            zm.set_lane(SveSize::H, 2 * base, F16_FIVE);
            zm.set_lane(SveSize::H, 2 * base + 1, F16_SIX);
        }
        s.set_zr(2, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc156_288d).unwrap(); // fvdot za.s[w9, 5], {z4.h,z5.h}, z6.h[2]
        // Z4/Z5/Z6 are all zero, so the result is zero regardless of the addressing.
        for r in 0..2u32 {
            for e in 0..elements {
                assert_eq!(read_za_lane(&s, r * vstride, e * 4, SveSize::S), 0);
            }
        }

        // BF16: Z8 holds 1.0/2.0 at the alternating halfwords of the pair, Z9 holds 1.0,
        // and the indexed pair from Z10 is (2.0, 3.0). Member 0 gives 1*2 + 1*3 = 5 and
        // member 1 gives 2*2 + 1*3 = 7.
        let mut z8 = ZReg::ZERO;
        let mut z9 = ZReg::ZERO;
        let mut z10 = ZReg::ZERO;
        for e in 0..elements {
            z8.set_lane(SveSize::H, 2 * e, BF16_ONE);
            z8.set_lane(SveSize::H, 2 * e + 1, BF16_TWO);
            z9.set_lane(SveSize::H, 2 * e, BF16_ONE);
            z9.set_lane(SveSize::H, 2 * e + 1, BF16_ONE);
            z10.set_lane(SveSize::H, 2 * e, BF16_TWO);
            z10.set_lane(SveSize::H, 2 * e + 1, BF16_THREE);
        }
        s.set_zr(8, z8);
        s.set_zr(9, z9);
        s.set_zr(10, z10);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc15a_451e).unwrap(); // bfvdot za.s[w10, 6], {z8.h,z9.h}, z10.h[1]
        // W10 + offset 6 selects ZA row 6 (and the second member SVL/16 rows on).
        let base = 6u32 % vstride;
        for r in 0..2u32 {
            let expected: f32 = if r == 0 { 5.0 } else { 7.0 };
            for e in 0..elements {
                assert_eq!(
                    read_za_lane(&s, base + r * vstride, e * 4, SveSize::S),
                    u64::from(expected.to_bits()),
                    "len {len} bfvdot r{r} e{e}"
                );
            }
        }
    }

    // Both streaming mode and PSTATE.ZA are required.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc152_0008),
        Err(Trap::Undefined { .. })
    ));
    s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc152_0008),
        Err(Trap::Undefined { .. })
    ));
}

#[test]
fn sme2_fvdot_fp8_execute() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        s.set_xr(8, 0);
        s.set_xr(9, 9);
        s.set_xr(10, 10);
        s.set_xr(11, 11);
        let vl = s.svl_bytes();
        let elements_h = vl / 2;
        let elements_s = vl / 4;
        let vstride2 = vl / 2;
        let vstride4 = vl / 4;

        // FPMR.F8S1/F8S2 select E4M3; 0x38/0x40/0x44/0x48/0x4a/0x4c are
        // 1.0/2.0/3.0/4.0/5.0/6.0. Both source vectors hold 1.0/2.0 at every byte.
        crate::fpmr::write(&mut s, 0x9);
        fill_z(&mut s, 0, SveSize::B, 0x38);
        fill_z(&mut s, 1, SveSize::B, 0x40);

        // FVDOT ZA.H[w8, 0], {z0.b-z1.b}, z2.b[0]: the indexed 16-bit pair at byte 0 of
        // every 128-bit segment is (3.0, 4.0), so every member computes 1*3 + 2*4 = 11.
        let mut zm = ZReg::ZERO;
        for segment in 0..(vl / 16) {
            zm.set_lane(SveSize::B, segment * 16, 0x44);
            zm.set_lane(SveSize::B, segment * 16 + 1, 0x48);
        }
        s.set_zr(2, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1d2_1020).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, r * vstride2, e * 2, SveSize::H),
                    0x4980,
                    "len {len} fvdot.h r{r} e{e}"
                );
            }
        }

        // FVDOT ZA.H[w9, 4], {z4.b-z5.b}, z6.b[3] selects the fourth 16-bit pair of each
        // segment (bytes 6 and 7) and starts at row (W9 + 4) MOD (SVL/16).
        fill_z(&mut s, 4, SveSize::B, 0x38);
        fill_z(&mut s, 5, SveSize::B, 0x40);
        let mut zm = ZReg::ZERO;
        for segment in 0..(vl / 16) {
            zm.set_lane(SveSize::B, segment * 16 + 6, 0x44);
            zm.set_lane(SveSize::B, segment * 16 + 7, 0x48);
        }
        s.set_zr(6, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1d6_34ac).unwrap();
        let base = (9 + 4) % vstride2;
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, base + r * vstride2, e * 2, SveSize::H),
                    0x4980,
                    "len {len} fvdot.h indexed r{r} e{e}"
                );
            }
        }

        // LSCALE[3:0] = 1 halves the FP8-to-FP16 sum: 11 / 2 = 5.5.
        crate::fpmr::write(&mut s, 0x9 | (1 << 16));
        let mut zm = ZReg::ZERO;
        for segment in 0..(vl / 16) {
            zm.set_lane(SveSize::B, segment * 16, 0x44);
            zm.set_lane(SveSize::B, segment * 16 + 1, 0x48);
        }
        s.set_zr(2, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1d2_1020).unwrap();
        for r in 0..2u32 {
            for e in 0..elements_h {
                assert_eq!(
                    read_za_lane(&s, r * vstride2, e * 2, SveSize::H),
                    0x4580,
                    "len {len} fvdot.h scaled r{r} e{e}"
                );
            }
        }
        crate::fpmr::write(&mut s, 0x9);

        // FVDOTB/FVDOTT ZA.S[w8, 0], {z0.b-z1.b}, z2.b[0]: each 128-bit segment's first
        // 32-bit group is (3.0, 4.0) bottom and (5.0, 6.0) top, giving 11 and 17.
        let mut zm = ZReg::ZERO;
        for segment in 0..(vl / 16) {
            zm.set_lane(SveSize::B, segment * 16, 0x44);
            zm.set_lane(SveSize::B, segment * 16 + 1, 0x48);
            zm.set_lane(SveSize::B, segment * 16 + 2, 0x4a);
            zm.set_lane(SveSize::B, segment * 16 + 3, 0x4c);
        }
        s.set_zr(2, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1d2_0800).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * vstride4, e * 4, SveSize::S),
                    u64::from(11.0f32.to_bits()),
                    "len {len} fvdotb r{r} e{e}"
                );
            }
        }
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1d2_0810).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * vstride4, e * 4, SveSize::S),
                    u64::from(17.0f32.to_bits()),
                    "len {len} fvdott r{r} e{e}"
                );
            }
        }

        // FVDOTB ZA.S[w10, 5], {z8.b-z9.b}, z10.b[0] moves the destination group to
        // (W10 + 5) MOD (SVL/32).
        fill_z(&mut s, 8, SveSize::B, 0x38);
        fill_z(&mut s, 9, SveSize::B, 0x40);
        s.set_zr(10, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1da_4905).unwrap();
        let base = (10 + 5) % vstride4;
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, base + r * vstride4, e * 4, SveSize::S),
                    u64::from(11.0f32.to_bits()),
                    "len {len} fvdotb offset r{r} e{e}"
                );
            }
        }

        // FVDOTT ZA.S[w11, 7], {z28.b-z29.b}, z14.b[2] uses the third 32-bit group of
        // every segment (bytes 8-11) and its top pair (5.0, 6.0), giving 17.
        fill_z(&mut s, 28, SveSize::B, 0x38);
        fill_z(&mut s, 29, SveSize::B, 0x40);
        let mut zm = ZReg::ZERO;
        for segment in 0..(vl / 16) {
            zm.set_lane(SveSize::B, segment * 16 + 8, 0x44);
            zm.set_lane(SveSize::B, segment * 16 + 9, 0x48);
            zm.set_lane(SveSize::B, segment * 16 + 10, 0x4a);
            zm.set_lane(SveSize::B, segment * 16 + 11, 0x4c);
        }
        s.set_zr(14, zm);
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1de_6f97).unwrap();
        let base = (11 + 7) % vstride4;
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, base + r * vstride4, e * 4, SveSize::S),
                    u64::from(17.0f32.to_bits()),
                    "len {len} fvdott indexed r{r} e{e}"
                );
            }
        }

        // FVDOTT and LSCALE = 1: 17 / 2 = 8.5.
        s.set_xr(8, 0);
        crate::fpmr::write(&mut s, 0x9 | (1 << 16));
        s.za.clear();
        s.pc = PC;
        step_word(&mut s, &mut m, 0xc1d2_0810).unwrap();
        for r in 0..4u32 {
            for e in 0..elements_s {
                assert_eq!(
                    read_za_lane(&s, r * vstride4, e * 4, SveSize::S),
                    u64::from(8.5f32.to_bits()),
                    "len {len} fvdott scaled r{r} e{e}"
                );
            }
        }
    }

    // Both streaming mode and PSTATE.ZA are required.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc1d2_1020),
        Err(Trap::Undefined { .. })
    ));
    s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc1d2_1020),
        Err(Trap::Undefined { .. })
    ));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0xc1d2_0800),
        Err(Trap::Undefined { .. })
    ));
}

const F16_ONE: u64 = 0x3c00;
const F16_TWO: u64 = 0x4000;
const F16_THREE: u64 = 0x4200;
const F16_FOUR: u64 = 0x4400;
const F16_FIVE: u64 = 0x4500;
const F16_SIX: u64 = 0x4600;
const F16_SEVEN: u64 = 0x4700;
const F16_NINE: u64 = 0x4880;
const BF16_ONE: u64 = 0x3f80;
const BF16_TWO: u64 = 0x4000;
const BF16_THREE: u64 = 0x4040;

#[test]
fn sme2_bmop_execute() {
    for len in [3u64, 1, 0] {
        let mut s = new_state();
        let mut m = mem();
        let value = u64::from(SMCR_FA64) | len;
        s.set_smcr_el1(value);
        s.set_smcr_el3(value);
        start_sme(&mut s);
        let bits = s.svl_bits();
        let dim = bits / 32;

        // Z12 holds row values, Z20 holds column values. P5 selects odd rows and P4 selects
        // every column.
        let mut zn = ZReg::ZERO;
        let mut zm = ZReg::ZERO;
        for e in 0..dim {
            zn.set_lane(SveSize::S, e, 0x0000_ffff * (e as u64 + 1));
            zm.set_lane(SveSize::S, e, 0xffff_0000u64 ^ (e as u64));
        }
        s.set_zr(12, zn);
        s.set_zr(20, zm);
        let mut p5 = PReg::ZERO;
        let mut p4 = PReg::ZERO;
        for e in 0..dim {
            if e % 2 == 1 {
                p5.set_bit(e * 4, true);
            }
            p4.set_bit(e * 4, true);
        }
        s.set_pred(5, p5);
        s.set_pred(4, p4);
        // Give the whole ZA a non-zero addend so the accumulate is visible.
        for row in 0..SVL_BYTES {
            for col in 0..SVL_BYTES {
                s.za.set_byte(row, col, 0x11);
            }
        }
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8094_959a).unwrap(); // bmops za2.s, p5/m, p4/m, z12.s, z20.s

        // Only tile 2 (ZA rows 2 + r*4) with odd r changes; every other row keeps 0x11111111.
        for row in 0..SVL_BYTES {
            for c in 0..dim {
                let unchanged = 0x1111_1111u64;
                let tile_row = row.checked_sub(2).filter(|v| v % 4 == 0);
                let r = tile_row.map(|v| v / 4);
                let expected = match r {
                    Some(r) if r < dim && r % 2 == 1 => {
                        let n = zn.lane(SveSize::S, r) as u32;
                        let mm = zm.lane(SveSize::S, c) as u32;
                        let count = (!(n ^ mm)).count_ones();
                        0x1111_1111u32.wrapping_sub(count) as u64
                    }
                    _ => unchanged,
                };
                assert_eq!(
                    read_za_lane(&s, row, c * 4, SveSize::S),
                    expected,
                    "len {len} bmops row {row} col {c}"
                );
            }
        }

        // BMOPA adds the count back: run it twice and the tile returns to the addend.
        s.pc = PC;
        step_word(&mut s, &mut m, 0x8094_958a).unwrap(); // bmopa za2.s, p5/m, p4/m, z12.s, z20.s
        for r in (1..dim).step_by(2) {
            for c in 0..dim {
                assert_eq!(
                    read_za_lane(&s, 2 + r * 4, c * 4, SveSize::S),
                    0x1111_1111,
                    "len {len} bmopa restores r{r} c{c}"
                );
            }
        }
    }

    // Both streaming mode and PSTATE.ZA are required.
    let mut s = new_state();
    let mut m = mem();
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0x8081_2008),
        Err(Trap::Undefined { .. })
    ));
    s.write_svcr(u64::from(SVCR_SM), u64::from(SVCR_SM));
    s.pc = PC;
    assert!(matches!(
        step_word(&mut s, &mut m, 0x8081_2008),
        Err(Trap::Undefined { .. })
    ));
}
