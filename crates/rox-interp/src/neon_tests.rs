//! Unit tests for the NEON classes implemented by raw-word dispatch in exec_simd.
//!
//! These pin the architectural semantics independently of the C fixture: multiple- and
//! single-structure loads/stores, TBL/TBX, SDOT/UDOT, SQDMULH/SQRDMULH saturation, SSHLL/USHLL,
//! SHRN, CNT/ADDV, the compare-against-zero family, modified immediates and UMOV/SMOV.

use super::*;
use rox_a64::Inst;
use rox_mem::FlatMemory;
use rox_state::CpuState;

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

fn run(s: &mut CpuState, m: &mut FlatMemory, word: u32) -> ExecResult {
    let inst = Inst {
        addr: s.pc,
        word,
        op: Op::Simd { word },
    };
    execute(s, m, &inst)
}

fn put(m: &mut FlatMemory, bytes: &[u8]) {
    m.write(DATA, bytes).unwrap();
}

fn get(m: &FlatMemory, out: &mut [u8]) {
    m.read(DATA, out).unwrap();
}

fn lane(value: u128, width: u32, index: u32) -> u64 {
    simd_lane(value, width, index)
}

fn pack16(values: &[u16]) -> u128 {
    let mut out = 0u128;
    for (i, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (i * 16);
    }
    out
}

fn pack32(values: &[u32]) -> u128 {
    let mut out = 0u128;
    for (i, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (i * 32);
    }
    out
}

#[test]
fn ld1_multiple_structures_and_post_index() {
    let mut s = new_state();
    let mut m = mem();
    let data: [u8; 32] = core::array::from_fn(|i| i as u8);
    put(&mut m, &data);
    s.set_xr(1, DATA);

    // ld1 {v1.16b-v2.16b}, [x1]
    run(&mut s, &mut m, 0x4C40_A021).unwrap();
    assert_eq!(
        s.vr(1),
        u128::from_le_bytes(data[0..16].try_into().unwrap())
    );
    assert_eq!(
        s.vr(2),
        u128::from_le_bytes(data[16..32].try_into().unwrap())
    );
    assert_eq!(
        s.xr(1),
        DATA,
        "a plain LD1 must not update the base register"
    );

    // ld1 {v0.16b}, [x1], #16
    s.set_xr(1, DATA);
    s.set_vr(0, 0);
    run(&mut s, &mut m, 0x4CDF_7020).unwrap();
    assert_eq!(
        s.vr(0),
        u128::from_le_bytes(data[0..16].try_into().unwrap())
    );
    assert_eq!(s.xr(1), DATA + 16);

    // ld1 {v0.16b}, [x1], x2
    s.set_xr(1, DATA);
    s.set_xr(2, 7);
    run(&mut s, &mut m, 0x4CC2_7020).unwrap();
    assert_eq!(s.xr(1), DATA + 7);

    // ld2 {v0.16b-v1.16b}, [x1]: even bytes to v0, odd bytes to v1.
    s.set_xr(1, DATA);
    run(&mut s, &mut m, 0x4C40_8020).unwrap();
    let mut even = [0u8; 16];
    let mut odd = [0u8; 16];
    for i in 0..16 {
        even[i] = data[2 * i];
        odd[i] = data[2 * i + 1];
    }
    assert_eq!(s.vr(0), u128::from_le_bytes(even));
    assert_eq!(s.vr(1), u128::from_le_bytes(odd));
}

#[test]
fn st1_multiple_structures_writes_consecutive_registers() {
    let mut s = new_state();
    let mut m = mem();
    let a = u128::from_le_bytes(core::array::from_fn(|i| (i as u8) * 2));
    let b = u128::from_le_bytes(core::array::from_fn(|i| (i as u8) * 2 + 1));
    s.set_vr(0, a);
    s.set_vr(1, b);
    s.set_xr(1, DATA);

    // st1 {v0.16b-v1.16b}, [x1]
    run(&mut s, &mut m, 0x4C00_A020).unwrap();
    let mut out = [0u8; 32];
    get(&m, &mut out);
    assert_eq!(&out[..16], &a.to_le_bytes());
    assert_eq!(&out[16..], &b.to_le_bytes());
}

#[test]
fn ld1_st1_multiple_with_64_bit_elements() {
    // `.1d` is reserved only for LD2-LD4; LD1/ST1 take one to four `.1d` registers (HotSpot
    // spills d8-d15 style registers with `st1 {v28.1d-v31.1d}, [sp], x8`).
    let mut s = new_state();
    let mut m = mem();
    for reg in 28..32u8 {
        s.set_vr(
            reg,
            (u128::from(reg) << 64) | u128::from(0x0101_0101_0101_0101u64 * u64::from(reg)),
        );
    }
    s.sp = DATA;
    s.set_xr(8, 64);
    // st1 {v28.1d-v31.1d}, [sp], x8
    run(&mut s, &mut m, 0x0C88_2FFC).unwrap();
    assert_eq!(s.sp, DATA + 64, "register post-index updates SP");
    let mut out = [0u8; 32];
    get(&m, &mut out);
    for (index, reg) in (28..32u64).enumerate() {
        let lane = u64::from_le_bytes(out[index * 8..index * 8 + 8].try_into().unwrap());
        assert_eq!(
            lane,
            0x0101_0101_0101_0101 * reg,
            "only the low lane of v{reg} is stored"
        );
    }

    // ld1 {v0.1d-v3.1d}, [x1]: four 8-byte registers, upper halves cleared.
    s.set_xr(1, DATA);
    for reg in 0..4u8 {
        s.set_vr(reg, u128::MAX);
    }
    run(&mut s, &mut m, 0x0C40_2C20).unwrap();
    for reg in 0..4u8 {
        assert_eq!(
            s.vr(reg),
            u128::from(0x0101_0101_0101_0101u64 * (28 + u64::from(reg)))
        );
    }
    // ld1 {v4.2d-v5.2d}, [x1]
    run(&mut s, &mut m, 0x4C40_AC24).unwrap();
    assert_eq!(s.vr(4) as u64, 0x0101_0101_0101_0101 * 28);
    assert_eq!((s.vr(5) >> 64) as u64, 0x0101_0101_0101_0101 * 31);
}

#[test]
fn ld1_single_structure_lane_and_post_index() {
    let mut s = new_state();
    let mut m = mem();
    put(&mut m, &[0xab]);
    s.set_xr(1, DATA);
    s.set_vr(0, u128::MAX);

    // ld1 {v0.b}[3], [x1]
    run(&mut s, &mut m, 0x0D40_0C20).unwrap();
    // Only lane 3 changes: Q only selects the lane, the upper 64 bits are kept (qemu agrees).
    assert_eq!(s.vr(0), u128::MAX & !(0xFFu128 << 24) | (0xABu128 << 24));
    assert_eq!(s.xr(1), DATA);

    // ld1 {v0.h}[1], [x1], #2
    put(&mut m, &[0x34, 0x12]);
    s.set_xr(1, DATA);
    s.set_vr(0, 0xFFFF_FFFF_FFFF_FFFF);
    run(&mut s, &mut m, 0x0DDF_4820).unwrap();
    assert_eq!(s.vr(0), 0xFFFF_FFFF_1234_FFFFu128);
    assert_eq!(s.xr(1), DATA + 2);

    // st1 {v0.d}[1], [x1]: stores the second 64-bit lane.
    s.set_xr(1, DATA);
    s.set_vr(0, 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00u128);
    run(&mut s, &mut m, 0x4D00_8420).unwrap();
    let mut out = [0u8; 8];
    get(&m, &mut out);
    assert_eq!(u64::from_le_bytes(out), 0x1122_3344_5566_7788);
}

#[test]
fn tbl_and_tbx_byte_lookup() {
    let mut s = new_state();
    let mut m = mem();
    let table0 = u128::from_le_bytes(core::array::from_fn(|i| 0x10 + i as u8));
    let table1 = u128::from_le_bytes(core::array::from_fn(|i| 0x20 + i as u8));
    let indices = [0u8, 15, 16, 31, 32, 255, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    s.set_vr(1, table0);
    s.set_vr(2, table1);
    s.set_vr(3, u128::from_le_bytes(indices));

    // tbl v0.8b, {v1.16b-v2.16b}, v3.8b: out-of-range indices give zero.
    run(&mut s, &mut m, 0x0E03_2020).unwrap();
    let expected = [
        0x10u8, 0x1f, 0x20, 0x2f, 0, 0, 0x11, 0x12, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(s.vr(0), u128::from_le_bytes(expected));

    // tbx keeps the destination byte for out-of-range indices.
    s.set_vr(0, u128::from_le_bytes([0xAA; 16]));
    run(&mut s, &mut m, 0x0E03_3020).unwrap();
    let expected = [
        0x10u8, 0x1f, 0x20, 0x2f, 0xAA, 0xAA, 0x11, 0x12, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(s.vr(0), u128::from_le_bytes(expected));
}

#[test]
fn sdot_and_udot_accumulate_four_byte_products() {
    let mut s = new_state();
    let mut m = mem();
    let a: [i8; 16] = [
        1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16,
    ];
    let b: [i8; 16] = [
        -1, 2, -3, 4, -5, 6, -7, 8, -9, 10, -11, 12, -13, 14, -15, 16,
    ];
    let mut abytes = [0u8; 16];
    let mut bbytes = [0u8; 16];
    for i in 0..16 {
        abytes[i] = a[i] as u8;
        bbytes[i] = b[i] as u8;
    }
    s.set_vr(1, u128::from_le_bytes(abytes));
    s.set_vr(2, u128::from_le_bytes(bbytes));
    let initial = [10u32, 20, 30, 40];
    s.set_vr(0, pack32(&initial));

    // sdot v0.4s, v1.16b, v2.16b
    run(&mut s, &mut m, 0x4E82_9420).unwrap();
    let mut expected = initial;
    for (lane, slot) in expected.iter_mut().enumerate() {
        let mut sum = 0i32;
        for k in 0..4 {
            let index = lane * 4 + k;
            sum = sum.wrapping_add(i32::from(a[index]) * i32::from(b[index]));
        }
        *slot = slot.wrapping_add(sum as u32);
    }
    assert_eq!(s.vr(0), pack32(&expected));

    // udot v0.4s, v1.16b, v2.16b with unsigned byte data.
    let ua: [u8; 16] = core::array::from_fn(|i| (i as u8) * 3 + 1);
    let ub: [u8; 16] = core::array::from_fn(|i| 200 - (i as u8) * 5);
    s.set_vr(1, u128::from_le_bytes(ua));
    s.set_vr(2, u128::from_le_bytes(ub));
    let initial = [1u32, 2, 3, 4];
    s.set_vr(0, pack32(&initial));
    run(&mut s, &mut m, 0x6E82_9420).unwrap();
    let mut expected = initial;
    for (lane, slot) in expected.iter_mut().enumerate() {
        let mut sum = 0u32;
        for k in 0..4 {
            let index = lane * 4 + k;
            sum = sum.wrapping_add(u32::from(ua[index]) * u32::from(ub[index]));
        }
        *slot = slot.wrapping_add(sum);
    }
    assert_eq!(s.vr(0), pack32(&expected));

    // The 64-bit form only touches two lanes and clears the upper half.
    s.set_vr(0, u128::MAX);
    run(&mut s, &mut m, 0x0E82_9420).unwrap();
    assert_eq!(s.vr(0) >> 64, 0);
}

#[test]
fn sqdmulh_saturates_and_sets_qc() {
    let mut s = new_state();
    let mut m = mem();
    // (-32768 * -32768 * 2) >> 16 = 32768, saturated to 32767 with QC set.
    s.set_vr(1, pack16(&[0x8000; 8]));
    s.set_vr(2, pack16(&[0x8000; 8]));
    run(&mut s, &mut m, 0x4E62_B420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x7fff; 8]));
    assert_eq!(s.fpsr, 1 << 27);

    // SQRDMULH rounds: 2*1*0x7fff + 0x8000 >> 16 = 1, while SQDMULH truncates to 0.
    s.fpsr = 0;
    s.set_vr(1, pack16(&[0x0001; 8]));
    s.set_vr(2, pack16(&[0x7fff; 8]));
    run(&mut s, &mut m, 0x4E62_B420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x0000; 8]));
    run(&mut s, &mut m, 0x6E62_B420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x0001; 8]));
    assert_eq!(s.fpsr, 0);

    // 0.5 * 0.5 in Q15: (0x4000 * 0x4000 * 2) >> 16 = 0x2000.
    s.set_vr(1, pack16(&[0x4000; 8]));
    s.set_vr(2, pack16(&[0x4000; 8]));
    run(&mut s, &mut m, 0x4E62_B420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x2000; 8]));
}

#[test]
fn sshll_ushll_and_shrn() {
    let mut s = new_state();
    let mut m = mem();
    let bytes: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    s.set_vr(
        1,
        u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8, 0xff, 0, 0, 0, 0, 0, 0, 0]),
    );

    // sshll v0.8h, v1.8b, #3
    run(&mut s, &mut m, 0x0F0B_A420).unwrap();
    assert_eq!(s.vr(0), pack16(&[8, 16, 24, 32, 40, 48, 56, 64]));

    // ushll v0.8h, v1.8b, #5, including a 0xff lane.
    run(&mut s, &mut m, 0x2F0D_A420).unwrap();
    let expected = [0x20u16, 0x40, 0x60, 0x80, 0xa0, 0xc0, 0xe0, 0x100];
    assert_eq!(s.vr(0), pack16(&expected));
    assert_eq!(bytes, [1, 2, 3, 4, 5, 6, 7, 8]);

    // shrn v2.8b, v1.8h, #4: arithmetic shift, result in the low half, upper half cleared.
    s.set_vr(
        1,
        pack16(&[
            0x0010, 0xfff0, 0x1234, 0x8000, 0x000f, 0x0000, 0x7fff, 0x0100,
        ]),
    );
    s.set_vr(2, u128::MAX);
    run(&mut s, &mut m, 0x0F0C_8422).unwrap();
    let expected = [
        0x01u8, 0xff, 0x23, 0x00, 0x00, 0x00, 0xff, 0x10, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(s.vr(2), u128::from_le_bytes(expected));

    // shrn2 v2.16b, v1.8h, #4: writes the high half and keeps the low half.
    s.set_vr(2, 0xAAAA_AAAA_AAAA_AAAA_5555_5555_5555_5555u128);
    run(&mut s, &mut m, 0x4F0C_8422).unwrap();
    let mut expected = [0u8; 16];
    expected[..8].copy_from_slice(&[0x55; 8]);
    expected[8..].copy_from_slice(&[0x01, 0xff, 0x23, 0x00, 0x00, 0x00, 0xff, 0x10]);
    assert_eq!(s.vr(2), u128::from_le_bytes(expected));
}

#[test]
#[allow(clippy::type_complexity)]
fn cnt_addv_and_compare_against_zero() {
    let mut s = new_state();
    let mut m = mem();
    let data: [u8; 16] = [
        0xff, 0x0f, 0x00, 0x01, 0x80, 0x7f, 0xaa, 0x55, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08,
    ];
    s.set_vr(1, u128::from_le_bytes(data));

    // cnt v0.16b, v1.16b
    run(&mut s, &mut m, 0x4E20_5820).unwrap();
    let counts: [u8; 16] = core::array::from_fn(|i| data[i].count_ones() as u8);
    assert_eq!(s.vr(0), u128::from_le_bytes(counts));

    // addv b0, v1.16b: sum of the bytes modulo 256 in lane 0.
    run(&mut s, &mut m, 0x4E31_B820).unwrap();
    let sum = data.iter().fold(0u8, |a, b| a.wrapping_add(*b));
    assert_eq!(s.vr(0), u128::from(sum));

    // cmeq v0.16b, v1.16b, #0
    run(&mut s, &mut m, 0x4E20_9820).unwrap();
    let mut mask = [0u8; 16];
    for i in 0..16 {
        mask[i] = if data[i] == 0 { 0xff } else { 0 };
    }
    assert_eq!(s.vr(0), u128::from_le_bytes(mask));

    // cmgt/cmge/cmle/cmlt against zero are signed comparisons.
    let signed: [u8; 16] = [
        0x00, 0x01, 0xff, 0x80, 0x7f, 0x00, 0x02, 0xfe, 0x00, 0x03, 0xfd, 0x00, 0x04, 0xfc, 0x00,
        0x05,
    ];
    s.set_vr(1, u128::from_le_bytes(signed));
    let cases: [(u32, fn(u8) -> bool); 4] = [
        (0x4E20_8820, |b| (b as i8) > 0),
        (0x6E20_8820, |b| (b as i8) >= 0),
        (0x6E20_9820, |b| (b as i8) <= 0),
        (0x4E20_A820, |b| (b as i8) < 0),
    ];
    for (word, predicate) in cases {
        run(&mut s, &mut m, word).unwrap();
        let mut mask = [0u8; 16];
        for i in 0..16 {
            mask[i] = if predicate(signed[i]) { 0xff } else { 0 };
        }
        assert_eq!(s.vr(0), u128::from_le_bytes(mask), "{word:#010x}");
    }
}

#[test]
fn mvni_and_64_bit_movi_immediates() {
    let mut s = new_state();
    let mut m = mem();
    // mvni v0.4s, #0x12, lsl #8
    run(&mut s, &mut m, 0x6F00_2640).unwrap();
    assert_eq!(s.vr(0), 0xFFFF_EDFF_FFFF_EDFF_FFFF_EDFF_FFFF_EDFFu128);

    // mvni v3.8h, #0x34
    run(&mut s, &mut m, 0x6F01_8683).unwrap();
    assert_eq!(s.vr(3), pack16(&[0xffcb; 8]));

    // movi v0.2d, #0xff00ff00ff00ff00
    run(&mut s, &mut m, 0x6F05_E540).unwrap();
    assert_eq!(s.vr(0), 0xFF00_FF00_FF00_FF00_FF00_FF00_FF00_FF00u128);
}

#[test]
fn umov_and_smov_extract_lanes() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, pack16(&[0x1111, 0x2222, 0x3333, 0x8001, 0, 0, 0, 0]));

    // umov w0, v1.h[3]: zero-extends.
    run(&mut s, &mut m, 0x0E0E_3C20).unwrap();
    assert_eq!(s.xr(0), 0x8001);

    // smov w0, v1.h[3]: sign-extends to 32 bits, then the W write zero-extends.
    run(&mut s, &mut m, 0x0E0E_2C20).unwrap();
    assert_eq!(s.xr(0), 0xFFFF_8001);

    // smov x0, v1.b[3] with byte 0x80.
    s.set_vr(
        1,
        u128::from_le_bytes([0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    run(&mut s, &mut m, 0x4E07_2C20).unwrap();
    assert_eq!(s.xr(0), 0xFFFF_FFFF_FFFF_FF80);

    // umov x0, v1.d[1]
    s.set_vr(1, 0x1111_2222_3333_4444_5555_6666_7777_8888u128);
    run(&mut s, &mut m, 0x4E18_3C20).unwrap();
    assert_eq!(s.xr(0), 0x1111_2222_3333_4444);
    assert_eq!(lane(s.vr(1), 64, 1), 0x1111_2222_3333_4444);
}

#[test]
fn shift_immediate_right_uses_twos_complement_amount() {
    let mut s = new_state();
    let mut m = mem();
    let input = pack32(&[0xffff_ffff, 16, 0xffff_ffef, 0x8000_0000]);
    let set = |s: &mut CpuState| s.set_vr(1, input);

    // sshr v1.4s, v1.4s, #4 (imm encodes 2*32-4 = 60)
    set(&mut s);
    run(&mut s, &mut m, 0x4F3C_0421).unwrap();
    assert_eq!(s.vr(1), pack32(&[0xffff_ffff, 1, 0xffff_fffe, 0xf800_0000]));

    // ushr v1.4s, v1.4s, #4
    set(&mut s);
    run(&mut s, &mut m, 0x6F3C_0421).unwrap();
    assert_eq!(s.vr(1), pack32(&[0x0fff_ffff, 1, 0x0fff_fffe, 0x0800_0000]));

    // A right shift by the full element width is legal.
    set(&mut s);
    run(&mut s, &mut m, 0x4F20_0421).unwrap();
    assert_eq!(s.vr(1), pack32(&[0xffff_ffff, 0, 0xffff_ffff, 0xffff_ffff]));
    set(&mut s);
    run(&mut s, &mut m, 0x6F20_0421).unwrap();
    assert_eq!(s.vr(1), 0);

    // shl v1.4s, v1.4s, #4 keeps the left-shift encoding (imm - esize).
    set(&mut s);
    run(&mut s, &mut m, 0x4F24_5421).unwrap();
    assert_eq!(s.vr(1), pack32(&[0xffff_fff0, 0x100, 0xffff_fef0, 0]));

    // sri v2.4s, v1.4s, #4 inserts the shifted source into the low bits of Vd.
    set(&mut s);
    s.set_vr(2, pack32(&[0x1234_5678; 4]));
    run(&mut s, &mut m, 0x6F3C_4422).unwrap();
    assert_eq!(
        s.vr(2),
        pack32(&[0x1fff_ffff, 0x1000_0001, 0x1fff_fffe, 0x1800_0000])
    );
}

#[test]
fn mla_and_mls_accumulate_into_the_destination() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, pack32(&[10, 20, 30, 40]));
    s.set_vr(1, pack32(&[1, 2, 3, 4]));
    s.set_vr(7, pack32(&[0xffff_ffff, 2, 0xffff_fffd, 4]));
    run(&mut s, &mut m, 0x4EA7_9420).unwrap();
    assert_eq!(s.vr(0), pack32(&[9, 24, 21, 56]));

    s.set_vr(0, pack32(&[10, 20, 30, 40]));
    s.set_vr(5, pack32(&[5, 6, 7, 8]));
    run(&mut s, &mut m, 0x6EA5_9420).unwrap();
    assert_eq!(s.vr(0), pack32(&[5, 8, 9, 8]));
}

#[test]
fn widening_multiplies_use_the_selected_source_half() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, pack32(&[2, 0xffff_fffd, 4, 0xffff_fffb]));
    s.set_vr(3, pack32(&[7, 9, 11, 13]));

    // smull v1.2d, v0.2s, v3.2s: low half, signed.
    run(&mut s, &mut m, 0x0EA3_C001).unwrap();
    assert_eq!(s.vr(1) as u64, 14);
    assert_eq!((s.vr(1) >> 64) as u64, (-27i64) as u64);

    // smull2 v4.2d, v0.4s, v3.4s: high half, signed.
    run(&mut s, &mut m, 0x4EA3_C004).unwrap();
    assert_eq!(s.vr(4) as u64, 44);
    assert_eq!((s.vr(4) >> 64) as u64, (-65i64) as u64);

    // umull v1.2d, v0.2s, v3.2s: the same low lanes, unsigned.
    run(&mut s, &mut m, 0x2EA3_C001).unwrap();
    assert_eq!(s.vr(1) as u64, 14);
    assert_eq!((s.vr(1) >> 64) as u64, 0x0000_0008_ffff_ffe5);
}

#[test]
fn uzp1_and_uzp2_take_even_and_odd_elements() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, pack32(&[1, 2, 3, 4]));
    s.set_vr(4, pack32(&[5, 6, 7, 8]));
    run(&mut s, &mut m, 0x4E84_5821).unwrap();
    assert_eq!(s.vr(1), pack32(&[2, 4, 6, 8]));
    s.set_vr(1, pack32(&[1, 2, 3, 4]));
    run(&mut s, &mut m, 0x4E84_1821).unwrap();
    assert_eq!(s.vr(1), pack32(&[1, 3, 5, 7]));
}

#[test]
fn fmov_d_lane_insert_and_extract() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, 0x1111_2222_3333_4444_5555_6666_7777_8888);
    s.set_xr(3, 0x0123_4567_89ab_cdef);
    // fmov v0.d[1], x3
    run(&mut s, &mut m, 0x9eaf_0060).unwrap();
    assert_eq!(s.vr(0), 0x0123_4567_89ab_cdef_5555_6666_7777_8888);
    // fmov x0, v0.d[1]
    run(&mut s, &mut m, 0x9eae_0000).unwrap();
    assert_eq!(s.xr(0), 0x0123_4567_89ab_cdef);
}

#[test]
fn ins_general_inserts_a_vector_lane() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, u128::MAX);
    s.set_xr(3, 0xdead_beef);
    // ins v0.s[1], w3
    run(&mut s, &mut m, 0x4e0c_1c60).unwrap();
    assert_eq!(s.vr(0), 0xffff_ffff_ffff_ffff_dead_beef_ffff_ffff);
}

#[test]
fn ins_element_copies_a_vector_lane() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0xdead_beef_1122_3344_5566_7788_99aa_bbcc);
    s.set_vr(0, 0x0101_0101_0101_0101_1111_1111_1111_1111);
    // mov v0.s[1], v1.s[0]
    run(&mut s, &mut m, 0x6e0c_0420).unwrap();
    assert_eq!(s.vr(0), 0x0101_0101_0101_0101_99aa_bbcc_1111_1111);
}

#[test]
fn uzp1_is_not_decoded_as_tbl() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);
    s.set_vr(1, 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110);
    // uzp1 v2.8b, v0.8b, v1.8b
    run(&mut s, &mut m, 0x0e01_1802).unwrap();
    assert_eq!(s.vr(2) & 0xffff_ffff_ffff_ffff, 0x1614_1210_0604_0200);
}

#[test]
fn ins_element_uses_a_nonzero_source_lane() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0x3333_3333_2222_2222_1111_1111_0000_0000);
    s.set_vr(0, 0);
    // mov v0.s[1], v1.s[3]
    run(&mut s, &mut m, 0x6e0c_6420).unwrap();
    assert_eq!(s.vr(0) & 0xffff_ffff_ffff_ffff, 0x3333_3333_0000_0000);
}

#[test]
fn orr_bic_modified_immediates_merge_the_destination() {
    let mut s = new_state();
    let mut m = mem();
    let initial = 0x5555_5555_5555_5555_5555_5555_5555_5555;
    // orr v0.4s, #0xab (cmode 1, op=0)
    s.set_vr(0, initial);
    run(&mut s, &mut m, 0x4f05_1560).unwrap();
    assert_eq!(s.vr(0), 0x5555_55ff_5555_55ff_5555_55ff_5555_55ff);
    // bic v0.4s, #0xab (cmode 1, op=1)
    s.set_vr(0, initial);
    run(&mut s, &mut m, 0x6f05_1560).unwrap();
    assert_eq!(s.vr(0), 0x5555_5554_5555_5554_5555_5554_5555_5554);
}

#[test]
fn sshl_2d_arithmetic_shift_sign_fills() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0xec00_0000_ec00_0000_ec00_0000_ec00_0000);
    s.set_vr(2, 0xc1);
    // sshl v0.2d, v1.2d, v2.2d: lane 0 shifts by -63 (arithmetic), lane 1 by 0.
    run(&mut s, &mut m, 0x4ee2_4420).unwrap();
    assert_eq!(
        s.vr(0),
        0xec00_0000_ec00_0000_ffff_ffff_ffff_ffff,
        "v1={:x} v2={:x}",
        s.vr(1),
        s.vr(2)
    );
}
