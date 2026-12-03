//! Unit tests for the integer Advanced SIMD families decoded in simd_int.
//!
//! The qemu differential fixture (tests/guests/simd_int.c) is the primary oracle; these tests
//! pin the same semantics without qemu, so a regression fails in the plain crate test run.
//! Every expected value was cross-checked against qemu-aarch64 8.2.2.

use super::*;
use rox_a64::{Inst, Op};
use rox_mem::FlatMemory;
use rox_state::{CpuState, ZREG_BYTES, ZReg};

extern crate std;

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

fn pack16(values: &[u16]) -> u128 {
    let mut out = 0u128;
    for (i, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (i * 16);
    }
    out
}

fn pack8(values: &[u8]) -> u128 {
    let mut out = 0u128;
    for (i, value) in values.iter().enumerate() {
        out |= u128::from(*value) << (i * 8);
    }
    out
}

#[test]
fn advsimd_writes_zero_the_upper_z_and_refresh_the_alias() {
    let mut s = new_state();
    let mut m = mem();
    // Seed the Z storage behind the V views with a pattern; the instruction must replace the
    // whole destination Z register, not just its low 128 bits.
    s.z[0] = ZReg::from_bytes(&[0xa5; ZREG_BYTES]);
    s.z[1] = ZReg::from_bytes(&[0x5a; ZREG_BYTES]);
    s.sync_v_from_z();
    s.set_zr(2, ZReg::from_words([9, 0, 0, 0]));
    let lhs = s.vr(1);
    let rhs = s.vr(2);
    let mut expected = 0u128;
    for lane in 0..4 {
        let value = ((lhs >> (32 * lane)) as u32).wrapping_add((rhs >> (32 * lane)) as u32);
        expected |= u128::from(value) << (32 * lane);
    }
    // add v0.4s, v1.4s, v2.4s
    run(&mut s, &mut m, 0x4E22_8420).unwrap();
    assert_eq!(s.vr(0), expected);
    assert_eq!(s.zr(0).low_u128(), s.vr(0));
    assert!(
        s.zr(0).words[2..].iter().all(|word| *word == 0),
        "Advanced SIMD writes zero Z above bit 127"
    );
    // Source registers keep their own Z storage; only the destination is rewritten.
    assert_eq!(s.zr(1).to_bytes()[16..], [0x5a; ZREG_BYTES - 16][..]);
    s.assert_vz_alias();
}

#[test]
fn saturating_three_same_sets_qc() {
    let mut s = new_state();
    let mut m = mem();
    // sqadd v0.16b, v1.16b, v2.16b: 0x7f + 0x01 saturates to 0x7f, -128 + -1 to -128.
    s.set_vr(
        1,
        pack8(&[0x7f, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    s.set_vr(
        2,
        pack8(&[0x01, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    run(&mut s, &mut m, 0x4E22_0C20).unwrap();
    assert_eq!(s.vr(0) as u8, 0x7f);
    assert_eq!((s.vr(0) >> 8) as u8, 0x80);
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");

    // uqadd v0.16b: 0xff + 1 saturates to 0xff.
    let mut s = new_state();
    s.set_vr(
        1,
        pack8(&[0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    s.set_vr(2, pack8(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    run(&mut s, &mut m, 0x6E22_0C20).unwrap();
    assert_eq!(s.vr(0) as u8, 0xff);
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");
}

#[test]
fn halving_and_rounding_variants() {
    let mut s = new_state();
    let mut m = mem();
    // shadd v0.8h: (0x8000 + 0x8000) >> 1 = 0x8000 (no saturation).
    s.set_vr(1, pack16(&[0x8000, 0x0001, 0x7fff, 0]));
    s.set_vr(2, pack16(&[0x8000, 0xffff, 0x7fff, 0]));
    run(&mut s, &mut m, 0x4E62_0420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x8000, 0x0000, 0x7fff, 0]));

    // srhadd v0.8h: (1 + 1 + 1) >> 1 = 1, (-2 + -2 + 1) >> 1 = -2.
    let mut s = new_state();
    s.set_vr(1, pack16(&[1, 0xfffe, 0, 0]));
    s.set_vr(2, pack16(&[1, 0xfffe, 0, 0]));
    run(&mut s, &mut m, 0x4E62_1420).unwrap();
    assert_eq!(s.vr(0), pack16(&[1, 0xfffe, 0, 0]));

    // urhadd v0.8h: (0xffff + 0xffff + 1) >> 1 = 0xffff.
    let mut s = new_state();
    s.set_vr(1, pack16(&[0xffff, 0, 0, 0]));
    s.set_vr(2, pack16(&[0xffff, 0, 0, 0]));
    run(&mut s, &mut m, 0x6E62_1420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0xffff, 0, 0, 0]));
}

#[test]
fn min_max_and_absolute_difference() {
    let mut s = new_state();
    let mut m = mem();
    // smax v0.4s: signed comparison, so 0x80000000 is the smallest.
    s.set_vr(
        1,
        u128::from(0x8000_0000u32) | (u128::from(0x0000_0007u32) << 32),
    );
    s.set_vr(
        2,
        u128::from(0x7fff_ffffu32) | (u128::from(0xffff_fff9u32) << 32),
    );
    run(&mut s, &mut m, 0x4EA2_6420).unwrap();
    assert_eq!(s.vr(0) as u32, 0x7fff_ffff);
    assert_eq!((s.vr(0) >> 32) as u32, 0x0000_0007);

    // uabd v0.4s: |0 - 0xffffffff| = 0xffffffff.
    let mut s = new_state();
    s.set_vr(1, 0);
    s.set_vr(2, u128::from(u32::MAX));
    run(&mut s, &mut m, 0x6EA2_7420).unwrap();
    assert_eq!(s.vr(0) as u32, u32::MAX);

    // saba v0.4s truncates: 0xffffffff + |127 - -128| = 0x000000fe.
    let mut s = new_state();
    s.set_vr(0, u128::from(u32::MAX));
    s.set_vr(1, u128::from(127u32));
    s.set_vr(2, u128::from(0xffff_ff80u32));
    run(&mut s, &mut m, 0x4EA2_7C20).unwrap();
    assert_eq!(s.vr(0) as u32, 0x0000_00fe);
    assert_eq!(s.fpsr & (1 << 27), 0, "SABA does not saturate");
}

#[test]
fn shift_by_register_saturates_at_the_element_width() {
    let mut s = new_state();
    let mut m = mem();
    // sqshl v0.8h with a shift of 16: everything saturates, zero stays zero.
    s.set_vr(1, pack16(&[1, 0xffff, 0, 0x7fff]));
    s.set_vr(2, pack16(&[16, 16, 16, 16]));
    run(&mut s, &mut m, 0x4E62_4C20).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x7fff, 0x8000, 0, 0x7fff]));
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");

    // sqshl by -16: arithmetic right shift of the whole width.
    let mut s = new_state();
    s.set_vr(1, pack16(&[0xffff, 0x0001, 0x8000, 0]));
    s.set_vr(2, pack16(&[0xfff0, 0xfff0, 0xfff0, 0xfff0]));
    run(&mut s, &mut m, 0x4E62_4C20).unwrap();
    assert_eq!(s.vr(0), pack16(&[0xffff, 0, 0xffff, 0]));

    // srshl by -1 rounds: (-3) >> 1 rounded = -1, 3 >> 1 rounded = 2.
    let mut s = new_state();
    s.set_vr(1, pack16(&[0xfffd, 3, 0, 0]));
    s.set_vr(2, pack16(&[0xffff, 0xffff, 0, 0]));
    run(&mut s, &mut m, 0x4E62_5420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0xffff, 2, 0, 0]));
}

#[test]
fn unary_miscellaneous_operations() {
    let mut s = new_state();
    let mut m = mem();
    // abs v0.8h and neg v0.8h.
    s.set_vr(1, pack16(&[0x8000, 0x0001, 0xffff, 0]));
    run(&mut s, &mut m, 0x4E60_B820).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x8000, 0x0001, 0x0001, 0]));
    run(&mut s, &mut m, 0x6E60_B820).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x8000, 0xffff, 0x0001, 0]));

    // sqabs saturates the most negative value and sets QC.
    let mut s = new_state();
    s.set_vr(1, pack16(&[0x8000, 0, 0, 0]));
    run(&mut s, &mut m, 0x4E60_7820).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x7fff, 0, 0, 0]));
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");
}

#[test]
fn count_leading_bits_and_reversals() {
    let mut s = new_state();
    let mut m = mem();
    // clz v0.16b: 0x00 -> 8, 0x01 -> 7, 0x80 -> 0, 0xff -> 0.
    s.set_vr(
        1,
        pack8(&[0x00, 0x01, 0x80, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    run(&mut s, &mut m, 0x6E20_4820).unwrap();
    assert_eq!(s.vr(0) as u8, 8);
    assert_eq!((s.vr(0) >> 8) as u8, 7);
    assert_eq!((s.vr(0) >> 16) as u8, 0);
    assert_eq!((s.vr(0) >> 24) as u8, 0);

    // cls v0.16b: 0x00 -> 7, 0x01 -> 6, 0xff -> 7, 0x7f -> 0.
    let mut s = new_state();
    s.set_vr(
        1,
        pack8(&[0x00, 0x01, 0xff, 0x7f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    );
    run(&mut s, &mut m, 0x4E20_4820).unwrap();
    assert_eq!(s.vr(0) as u8, 7);
    assert_eq!((s.vr(0) >> 8) as u8, 6);
    assert_eq!((s.vr(0) >> 16) as u8, 7);
    assert_eq!((s.vr(0) >> 24) as u8, 0);

    // rev32 v0.8h swaps the halfwords of every word.
    let mut s = new_state();
    s.set_vr(1, pack16(&[0x1111, 0x2222, 0x3333, 0x4444]));
    run(&mut s, &mut m, 0x6E60_0820).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x2222, 0x1111, 0x4444, 0x3333]));

    // rev64 v0.4s swaps the words of every doubleword.
    let mut s = new_state();
    s.set_vr(
        1,
        u128::from(0x1111_1111u32) | (u128::from(0x2222_2222u32) << 32),
    );
    run(&mut s, &mut m, 0x4E20_0820).unwrap();
    assert_eq!(s.vr(0) as u32, 0x2222_2222);
    assert_eq!((s.vr(0) >> 32) as u32, 0x1111_1111);

    // rbit v0.16b reverses the bits inside each byte.
    let mut s = new_state();
    s.set_vr(1, 0x01);
    run(&mut s, &mut m, 0x6E60_5820).unwrap();
    assert_eq!(s.vr(0) as u8, 0x80);

    // mvn v0.16b (the NOT alias).
    let mut s = new_state();
    s.set_vr(1, 0x0000_0000_0000_00ff);
    run(&mut s, &mut m, 0x6E20_5820).unwrap();
    assert_eq!(s.vr(0), u128::MAX - 0xff);
}

#[test]
fn narrowing_forms_read_the_whole_source() {
    let mut s = new_state();
    let mut m = mem();
    // xtn2 v0.16b, v1.8h copies the eight low halfword lanes into the high half of V0.
    s.set_vr(
        1,
        pack16(&[
            0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888,
        ]),
    );
    s.set_vr(0, 0xaaaa_aaaa_aaaa_aaaau128);
    run(&mut s, &mut m, 0x4E21_2820).unwrap();
    let high = (s.vr(0) >> 64) as u64;
    assert_eq!(high, 0x8877_6655_4433_2211);

    // uqxtn v0.8b, v1.8h reads the source as unsigned: 0x8000 saturates to 0xff.
    let mut s = new_state();
    s.set_vr(1, pack16(&[0x8000, 0x0000, 0x00ff, 0x0100]));
    run(&mut s, &mut m, 0x2E21_4820).unwrap();
    assert_eq!(s.vr(0) as u64 & 0xffff_ffff, 0x0000_0000_ffff_00ff);
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");
}

#[test]
fn addhn_clears_the_upper_half() {
    let mut s = new_state();
    let mut m = mem();
    // addhn v0.4h, v1.4s, v2.4s: (0x00010000 + 0x00010000) >> 16 = 2 per halfword.
    s.set_vr(
        1,
        u128::from(0x0001_0000u32) | (u128::from(0x0002_0000u32) << 32),
    );
    s.set_vr(
        2,
        u128::from(0x0001_0000u32) | (u128::from(0x0002_0000u32) << 32),
    );
    s.set_vr(0, u128::MAX);
    run(&mut s, &mut m, 0x0E62_4020).unwrap();
    assert_eq!((s.vr(0) >> 64) as u64, 0, "upper half cleared");
    assert_eq!(s.vr(0) as u16, 2);
}

#[test]
fn by_element_multiply_family() {
    let mut s = new_state();
    let mut m = mem();
    // mul v0.4s, v1.4s, v2.s[1]: the broadcast pair starts at Vm.s[2].
    s.set_vr(1, u128::from(2u32) | (u128::from(3u32) << 32));
    s.set_vr(
        2,
        u128::from(10u32) | (u128::from(20u32) << 32) | (u128::from(7u32) << 64),
    );
    run(&mut s, &mut m, 0x4FA2_8020).unwrap();
    assert_eq!(s.vr(0) as u32, 40);
    assert_eq!((s.vr(0) >> 32) as u32, 60);

    // sqdmlal v0.4s, v1.4h, v2.h[0]: 2 * a * b saturates and the addend is signed.
    let mut s = new_state();
    s.set_vr(0, 1);
    s.set_vr(1, pack16(&[0x8000, 0, 0, 0]));
    s.set_vr(2, pack16(&[0x8000, 0, 0, 0]));
    run(&mut s, &mut m, 0x0F42_3020).unwrap();
    assert_eq!(s.vr(0) as u32, 0x7fff_ffff);
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");
}

#[test]
fn copy_and_replicate_loads() {
    let mut s = new_state();
    let mut m = mem();
    // dup v0.4s, v1.s[2].
    s.set_vr(1, u128::from(0x11u64) << 64);
    run(&mut s, &mut m, 0x4E14_0420).unwrap();
    assert_eq!(
        s.vr(0),
        u128::from(0x11u64) * 0x0000_0001_0000_0001_0000_0001_0000_0001
    );

    // mov d0, v1.d[1] writes the 64-bit scalar and zeroes the rest of V0.
    let mut s = new_state();
    s.set_vr(0, u128::MAX);
    s.set_vr(1, u128::from(0xdead_beefu64) << 64);
    run(&mut s, &mut m, 0x5E18_0420).unwrap();
    assert_eq!(s.vr(0), u128::from(0xdead_beefu64));

    // ld1r {v0.4s}, [x1], #4 replicates one word and post-indexes by the element size.
    let mut s = new_state();
    let mut m = mem();
    m.write(DATA, &0x1234_5678u32.to_le_bytes()).unwrap();
    s.set_xr(1, DATA);
    run(&mut s, &mut m, 0x4DDF_C820).unwrap();
    assert_eq!(
        s.vr(0),
        u128::from(0x1234_5678u64) * 0x0000_0001_0000_0001_0000_0001_0000_0001
    );
    assert_eq!(s.xr(1), DATA + 4);
}

#[test]
fn saturating_narrowing_shifts() {
    let mut s = new_state();
    let mut m = mem();
    // sqshrn v0.8b, v1.8h, #4 saturates each halfword to a signed byte.
    s.set_vr(1, pack16(&[0x07ff, 0x0800, 0xf800, 0xf7ff, 0, 0, 0, 0]));
    run(&mut s, &mut m, 0x0F0C_9420).unwrap();
    let bytes = s.vr(0) as u64;
    assert_eq!(bytes as u8, 0x7f);
    assert_eq!((bytes >> 8) as u8, 0x7f);
    assert_eq!((bytes >> 16) as u8, 0x80);
    assert_eq!((bytes >> 24) as u8, 0x80);
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");
}

#[test]
fn sqrdmlah_and_sqrdmlsh_round_before_accumulating() {
    // sqrdmlah v0.8h, v1.8h, v2.8h with the maximum positive product and a zero addend:
    // (32767 * 32767 + 2^14) >> 15 is 32766, so this case does not saturate.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, pack16(&[0x7fff; 8]));
    s.set_vr(2, pack16(&[0x7fff; 8]));
    run(&mut s, &mut m, 0x6E42_8420).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x7ffe; 8]));
    assert_eq!(s.fpsr & (1 << 27), 0, "no saturation");

    // sqrdmlah v0.4s, v1.4s, v2.4s with INT32_MAX operands and a zero addend: the rounded
    // sum still fits, so this lane does not saturate.
    let mut s = new_state();
    let mut m = mem();
    let big = 0x7fff_ffff_7fff_ffff_7fff_ffff_7fff_ffffu128;
    s.set_vr(1, big);
    s.set_vr(2, big);
    run(&mut s, &mut m, 0x6E82_8420).unwrap();
    assert_eq!(s.vr(0), 0x7fff_fffe_7fff_fffe_7fff_fffe_7fff_fffe);
    assert_eq!(s.fpsr & (1 << 27), 0, "no saturation");

    // Adding the same doubling product to INT32_MAX overflows, saturating every lane to
    // INT32_MAX and setting QC.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, big);
    s.set_vr(1, big);
    s.set_vr(2, big);
    run(&mut s, &mut m, 0x6E82_8420).unwrap();
    assert_eq!(s.vr(0), big);
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");

    // sqrdmlsh v0.8h with the most negative operands saturates to INT16_MIN.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, pack16(&[0x8000; 8]));
    s.set_vr(1, pack16(&[0x8000; 8]));
    s.set_vr(2, pack16(&[0x8000; 8]));
    run(&mut s, &mut m, 0x6E42_8C20).unwrap();
    assert_eq!(s.vr(0), pack16(&[0x8000; 8]));
    assert_ne!(s.fpsr & (1 << 27), 0, "QC");
}

#[test]
fn sqrdmlah_by_element_accumulates_into_vd() {
    // sqrdmlah v0.8h, v1.8h, v2.h[0] with Vn = 0x7fff, Vm[0] = 1 and Vd = 1: the rounded
    // product is 1, so every destination element becomes 2.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, pack16(&[0x7fff; 8]));
    s.set_vr(2, pack16(&[1; 8]));
    s.set_vr(0, pack16(&[1; 8]));
    run(&mut s, &mut m, 0x6F42_D020).unwrap();
    assert_eq!(s.vr(0), pack16(&[2; 8]));

    // The scalar form writes h0 and clears the rest of the register.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, pack16(&[0x7fff; 8]));
    s.set_vr(2, pack16(&[1; 8]));
    s.set_vr(0, pack16(&[1; 8]));
    run(&mut s, &mut m, 0x7E42_8420).unwrap();
    assert_eq!(s.vr(0), 2);
}

#[test]
fn movi_msl16_is_a_move_not_an_orr() {
    // movi v0.4s, #0xbc, msl #16 (cmode 1101 is odd, but it is MOVI, not ORR): qemu-aarch64
    // writes 0x00bcffff to every lane whatever v0 held.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, u128::MAX);
    run(&mut s, &mut m, 0x4F05_D780).unwrap();
    assert_eq!(s.vr(0), 0x00bc_ffff_00bc_ffff_00bc_ffff_00bc_ffffu128);
    // mvni v0.2s, #0x56, msl #8: !0x000056ff in two lanes, upper half zero.
    s.set_vr(0, u128::MAX);
    run(&mut s, &mut m, 0x2F02_C6C0).unwrap();
    assert_eq!(s.vr(0), 0xffff_a900_ffff_a900u128);
}

#[test]
fn dup_element_index_ranges_over_the_whole_source_for_q0() {
    // dup v0.8b, v1.b[15]: the index names a byte of the whole 128-bit v1 even though the
    // destination is 64 bits wide (qemu-aarch64 agrees).
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0x9a00_0000_0000_0000_0000_0000_0000_0000u128);
    s.set_vr(0, u128::MAX);
    run(&mut s, &mut m, 0x0E1F_0420).unwrap();
    assert_eq!(s.vr(0), 0x9a9a_9a9a_9a9a_9a9au128);
}

#[test]
fn shll2_widens_the_upper_half_and_shifts_by_the_element_width() {
    // shll2 v24.8h, v22.16b, #8 (qemu-aarch64 agrees): each upper byte b becomes b << 8.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(22, 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128);
    run(&mut s, &mut m, 0x6E21_3AD8).unwrap();
    assert_eq!(s.vr(24), 0x0f00_0e00_0d00_0c00_0b00_0a00_0900_0800u128);
    // shll v0.2d, v1.2s, #32
    s.set_vr(1, 0xffff_ffff_ffff_ffff_8000_0001_7fff_ffffu128);
    run(&mut s, &mut m, 0x2EA1_3820).unwrap();
    assert_eq!(s.vr(0), 0x8000_0001_0000_0000_7fff_ffff_0000_0000u128);
}

#[test]
fn fmov_d_register_zeroes_the_upper_half() {
    // fmov d0, d1: only the 64-bit scalar moves; bits 127:64 of v0 become zero.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0x1111_2222_3333_4444_5555_6666_7777_8888u128);
    s.set_vr(0, u128::MAX);
    let word = 0x1E60_4020u32;
    let inst = rox_a64::decode(word, s.pc, &rox_a64::Persona::MAX);
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(s.vr(0), 0x5555_6666_7777_8888u128);
}

#[test]
fn fccmp_compares_when_the_condition_holds_and_loads_nzcv_otherwise() {
    // fccmp d1, d2, #0x4, eq (qemu-aarch64 agrees on both outcomes).
    let word = 0x1E62_0424u32;
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, u128::from(1.0f64.to_bits()));
    s.set_vr(2, u128::from(2.0f64.to_bits()));
    s.nzcv = rox_state::NZCV_Z; // EQ holds: compare 1.0 < 2.0 -> N
    run(&mut s, &mut m, word).unwrap();
    assert_eq!(s.nzcv, rox_state::NZCV_N);
    s.nzcv = 0; // EQ fails: the immediate #0x4 (Z)
    run(&mut s, &mut m, word).unwrap();
    assert_eq!(s.nzcv, rox_state::NZCV_Z);
}
