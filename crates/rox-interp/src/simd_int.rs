//! Advanced SIMD integer execution from raw encodings.
//!
//! The decoder leaves the whole Advanced SIMD space as Op::Simd { word }, so the interpreter
//! decodes the integer families itself. This module covers the vector and scalar integer
//! encodings that the earlier slices left out:
//!
//! * three same: SQADD/UQADD, SQSUB/UQSUB, SHADD/UHADD, SHSUB/UHSUB, SRHADD/URHADD,
//!   SMAX/UMAX, SMIN/UMIN, SABD/UABD, SABA/UABA and the shift-by-register group
//!   (SQSHL/UQSHL, SRSHL/URSHL, SQRSHL/UQRSHL);
//! * two register miscellaneous: ABS/NEG, MVN/NOT, RBIT, REV16/32/64, CLZ/CLS, SQABS/SQNEG,
//!   SUQADD/USQADD, SADDLP/UADDLP, SADALP/UADALP and the narrowing XTN/SQXTN/UQXTN/SQXTUN;
//! * three different: the widening and narrowing long forms (SADDW/SSUBW, SABAL, SABDL,
//!   SQDMULL, SQDMLAL, SQDMLSL, ADDHN/RADDHN, SUBHN/RSUBHN) plus the widening multiply family
//!   that the earlier slice already handled;
//! * shifts by immediate: SSRA/USRA, SRSRA/URSRA, SQSHLU, SQSHL/UQSHL and the saturating
//!   narrowing shifts SQSHRN/UQSHRN, SQRSHRN/UQRSHRN, SQSHRUN/SQRSHRUN;
//! * across lanes: SMAXV/UMAXV, SMINV/UMINV, SADDLV/UADDLV;
//! * vector x indexed element: MUL/MLA/MLS/SQDMULH/SQRDMULH and the widening
//!   SMULL/SMLAL/SMLSL/SQDMULL/SQDMLAL/SQDMLSL families;
//! * copy: DUP (element) and the scalar MOV from a vector lane;
//! * replicate structure loads: LD1R/LD2R/LD3R/LD4R.
//!
//! Saturation accumulates into FPSR.QC, once per instruction however many lanes saturate.
//! Scalar forms write the 64-bit scalar register and zero the rest of the vector, which is
//! what qemu does for sqadd b0, b1, b2 and mov d0, v1.d[1].

use super::*;

/// FPSR.QC, the cumulative saturation flag.
const QC: u32 = 1 << 27;

#[inline]
fn lane_mask(width: u32) -> u64 {
    simd_elem_mask(width)
}

/// Truncate an unbounded value into a width-bit lane.
#[inline]
fn wrap(value: i128, width: u32) -> u64 {
    (value as u64) & lane_mask(width)
}

/// The signed element as an unbounded integer.
#[inline]
fn signed(x: u64, width: u32) -> i128 {
    i128::from(sem::sign_extend(x, width) as i64)
}

/// SQRDMLAH/SQRDMLSH: signed saturating rounding doubling multiply-accumulate high half.
///
/// The product is doubled, a rounding constant is added before the arithmetic shift, and only
/// then is the addend applied, so subtraction rounds the negated product exactly as qemu's
/// do_sqrdmlah_h/do_sqrdmlah_s do. FPSR.QC reports a saturating lane.
fn sqrdml_lane(x: u64, y: u64, d: u64, width: u32, sub: bool) -> (u64, bool) {
    let mut product = signed(x, width) * signed(y, width);
    if sub {
        product = -product;
    }
    let total = product + (signed(d, width) << (width - 1)) + (1i128 << (width - 2));
    sat_signed(total >> (width - 1), width)
}

/// Signed saturate into width bits.
fn sat_signed(value: i128, width: u32) -> (u64, bool) {
    let min = -(1i128 << (width - 1));
    let max = (1i128 << (width - 1)) - 1;
    if value < min {
        (wrap(min, width), true)
    } else if value > max {
        (wrap(max, width), true)
    } else {
        (wrap(value, width), false)
    }
}

/// Unsigned saturate into width bits.
fn sat_unsigned(value: i128, width: u32) -> (u64, bool) {
    let max = if width >= 64 {
        i128::from(u64::MAX)
    } else {
        (1i128 << width) - 1
    };
    if value < 0 {
        (0, true)
    } else if value > max {
        (max as u64, true)
    } else {
        (value as u64, false)
    }
}

/// The largest signed value of a width-bit lane, as a bit pattern.
#[inline]
fn signed_max(width: u32) -> u64 {
    lane_mask(width) >> 1
}

/// The smallest signed value of a width-bit lane, as a bit pattern.
#[inline]
fn signed_min(width: u32) -> u64 {
    lane_mask(width) ^ signed_max(width)
}

/// The shift amount a shift-by-register lane encodes: the low byte, sign-extended.
#[inline]
fn shift_of(x: u64) -> i32 {
    i32::from(x as u8 as i8)
}

// ---------------------------------------------------------------------------
// three same, integer
// ---------------------------------------------------------------------------

/// One three-same lane operation: (destination, element 1, element 2, esize).
type Lane3 = fn(u64, u64, u64, u32) -> (u64, bool);

fn sqshl_lane(x: u64, y: u64, _d: u64, width: u32) -> (u64, bool) {
    let shift = shift_of(y);
    let value = signed(x, width);
    if shift >= width as i32 {
        if value == 0 {
            return (0, false);
        }
        let bound = if value > 0 {
            signed_max(width)
        } else {
            signed_min(width)
        };
        return (bound, true);
    }
    if shift <= -(width as i32) {
        return (wrap(if value < 0 { -1 } else { 0 }, width), false);
    }
    if shift < 0 {
        return (wrap(value >> (-shift), width), false);
    }
    sat_signed(value << shift, width)
}

fn uqshl_lane(x: u64, y: u64, _d: u64, width: u32) -> (u64, bool) {
    let shift = shift_of(y);
    if shift >= width as i32 {
        return if x == 0 {
            (0, false)
        } else {
            (lane_mask(width), true)
        };
    }
    if shift <= -(width as i32) {
        return (0, false);
    }
    if shift < 0 {
        return ((x >> (-shift)) & lane_mask(width), false);
    }
    sat_unsigned(i128::from(x) << shift, width)
}

fn srshl_lane(x: u64, y: u64, _d: u64, width: u32) -> (u64, bool) {
    let shift = shift_of(y);
    let value = signed(x, width);
    if shift >= width as i32 {
        return (0, false);
    }
    if shift >= 0 {
        return (wrap(value << shift, width), false);
    }
    let n = (-shift) as u32;
    if n > 63 {
        return (0, false);
    }
    (wrap((value + (1i128 << (n - 1))) >> n, width), false)
}

fn urshl_lane(x: u64, y: u64, _d: u64, width: u32) -> (u64, bool) {
    let shift = shift_of(y);
    if shift >= width as i32 {
        return (0, false);
    }
    if shift >= 0 {
        return ((x << shift) & lane_mask(width), false);
    }
    let n = (-shift) as u32;
    if n > 63 {
        return (0, false);
    }
    (
        ((u128::from(x) + (1u128 << (n - 1))) >> n) as u64 & lane_mask(width),
        false,
    )
}

fn sqrshl_lane(x: u64, y: u64, d: u64, width: u32) -> (u64, bool) {
    if shift_of(y) < 0 {
        srshl_lane(x, y, d, width)
    } else {
        sqshl_lane(x, y, d, width)
    }
}

fn uqrshl_lane(x: u64, y: u64, d: u64, width: u32) -> (u64, bool) {
    if shift_of(y) < 0 {
        urshl_lane(x, y, d, width)
    } else {
        uqshl_lane(x, y, d, width)
    }
}

/// The three-same integer lane table: (U, opcode) to a lane operation.
fn three_same_lane(u: bool, opcode: u32) -> Option<Lane3> {
    Some(match (u, opcode) {
        (false, 0x00) => |x, y, _d, w| (wrap((signed(x, w) + signed(y, w)) >> 1, w), false),
        (true, 0x00) => |x, y, _d, w| {
            (
                ((u128::from(x) + u128::from(y)) >> 1) as u64 & lane_mask(w),
                false,
            )
        },
        (false, 0x01) => |x, y, _d, w| sat_signed(signed(x, w) + signed(y, w), w),
        (true, 0x01) => |x, y, _d, w| sat_unsigned(i128::from(x) + i128::from(y), w),
        (false, 0x02) => |x, y, _d, w| (wrap((signed(x, w) + signed(y, w) + 1) >> 1, w), false),
        (true, 0x02) => |x, y, _d, w| {
            (
                ((u128::from(x) + u128::from(y) + 1) >> 1) as u64 & lane_mask(w),
                false,
            )
        },
        (false, 0x04) => |x, y, _d, w| (wrap((signed(x, w) - signed(y, w)) >> 1, w), false),
        (true, 0x04) => |x, y, _d, w| {
            (
                (((i128::from(x) - i128::from(y)) >> 1) as u64) & lane_mask(w),
                false,
            )
        },
        (false, 0x05) => |x, y, _d, w| sat_signed(signed(x, w) - signed(y, w), w),
        (true, 0x05) => |x, y, _d, w| sat_unsigned(i128::from(x) - i128::from(y), w),
        (false, 0x09) => sqshl_lane,
        (true, 0x09) => uqshl_lane,
        (false, 0x0a) => srshl_lane,
        (true, 0x0a) => urshl_lane,
        (false, 0x0b) => sqrshl_lane,
        (true, 0x0b) => uqrshl_lane,
        (false, 0x0c) => |x, y, _d, w| (if signed(x, w) >= signed(y, w) { x } else { y }, false),
        (true, 0x0c) => |x, y, _d, _w| (x.max(y), false),
        (false, 0x0d) => |x, y, _d, w| (if signed(x, w) <= signed(y, w) { x } else { y }, false),
        (true, 0x0d) => |x, y, _d, _w| (x.min(y), false),
        (false, 0x0e) => |x, y, _d, w| {
            let (a, b) = (signed(x, w), signed(y, w));
            (wrap(if a > b { a - b } else { b - a }, w), false)
        },
        (true, 0x0e) => |x, y, _d, _w| (x.abs_diff(y), false),
        // SABA/UABA accumulate without saturating: qemu confirms that 0xff + |127 - -128|
        // leaves 0xfe, so the sum truncates.
        (false, 0x0f) => |x, y, d, w| {
            let (a, b) = (signed(x, w), signed(y, w));
            let diff = (a - b).abs();
            (wrap(i128::from(d) + diff, w), false)
        },
        (true, 0x0f) => |x, y, d, w| {
            let diff = x.abs_diff(y);
            (wrap(i128::from(d) + i128::from(diff), w), false)
        },
        _ => return None,
    })
}

fn three_same(state: &mut CpuState, word: u32) -> bool {
    let scalar = word & (1 << 28) != 0;
    let (mask, value) = if scalar {
        (0xDF20_0400u32, 0x5E20_0400u32)
    } else {
        (0x1F20_0400u32, 0x0E20_0400u32)
    };
    if word & mask != value {
        return false;
    }
    let u = word & (1 << 29) != 0;
    let opcode = (word >> 11) & 0x1f;
    let width = 8u32 << ((word >> 22) & 3);
    let Some(op) = three_same_lane(u, opcode) else {
        return false;
    };
    let q = word & (1 << 30) != 0;
    if !scalar && !q && width == 64 {
        return false;
    }
    let lanes = if scalar { 1 } else { simd_lanes(q, width) };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let (a, b, d) = (state.vr(rn), state.vr(rm), state.vr(rd));
    let mut out = 0u128;
    let mut qc = false;
    for i in 0..lanes {
        let (value, saturated) = op(
            simd_lane(a, width, i),
            simd_lane(b, width, i),
            simd_lane(d, width, i),
            width,
        );
        qc |= saturated;
        simd_set_lane(&mut out, width, i, value);
    }
    if qc {
        state.fpsr |= QC;
    }
    let keep = if scalar {
        u128::from(lane_mask(width))
    } else {
        simd_vec_mask(q)
    };
    state.set_vr(rd, out & keep);
    true
}

// ---------------------------------------------------------------------------
// two register miscellaneous, integer
// ---------------------------------------------------------------------------

/// One unary lane operation: (destination, element, esize).
type Lane1 = fn(u64, u64, u32) -> (u64, bool);

fn abs_lane(x: u64, _d: u64, width: u32) -> (u64, bool) {
    let value = signed(x, width);
    (wrap(if value < 0 { -value } else { value }, width), false)
}

fn neg_lane(x: u64, _d: u64, width: u32) -> (u64, bool) {
    (wrap(-signed(x, width), width), false)
}

fn sqabs_lane(x: u64, _d: u64, width: u32) -> (u64, bool) {
    let value = signed(x, width);
    sat_signed(if value < 0 { -value } else { value }, width)
}

fn sqneg_lane(x: u64, _d: u64, width: u32) -> (u64, bool) {
    sat_signed(-signed(x, width), width)
}

fn mvn_lane(x: u64, _d: u64, width: u32) -> (u64, bool) {
    ((!x) & lane_mask(width), false)
}

fn clz_lane(x: u64, _d: u64, width: u32) -> (u64, bool) {
    (u64::from(x.leading_zeros() - (64 - width)), false)
}

fn cls_lane(x: u64, _d: u64, width: u32) -> (u64, bool) {
    // CLS counts the leading bits equal to the sign bit, minus one. Counting the leading
    // zeros of the complement gives the leading ones of the value.
    let sign = (x >> (width - 1)) & 1;
    let leading = if sign == 1 {
        ((!x) & lane_mask(width)).leading_zeros() - (64 - width)
    } else {
        x.leading_zeros() - (64 - width)
    };
    (u64::from(leading - 1), false)
}

fn suqadd_lane(x: u64, d: u64, width: u32) -> (u64, bool) {
    sat_signed(signed(d, width) + i128::from(x), width)
}

fn usqadd_lane(x: u64, d: u64, width: u32) -> (u64, bool) {
    sat_unsigned(i128::from(d) + signed(x, width), width)
}

/// The two-register miscellaneous unary table: (U, opcode) to a lane operation.
fn unary_lane(u: bool, opcode: u32, size: u32) -> Option<Lane1> {
    Some(match (u, opcode) {
        (true, 0x04) => clz_lane,
        (false, 0x04) => cls_lane,
        (true, 0x05) if size == 0 => mvn_lane,
        (false, 0x07) => sqabs_lane,
        (true, 0x07) => sqneg_lane,
        (false, 0x0b) => abs_lane,
        (true, 0x0b) => neg_lane,
        (false, 0x03) => suqadd_lane,
        (true, 0x03) => usqadd_lane,
        _ => return None,
    })
}

/// REV16/REV32/REV64 and RBIT work on whole registers rather than single lanes.
fn reverse_register(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x9F3E_0C00) != 0x0E20_0800 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let opcode = (word >> 12) & 0x1f;
    // The group size is the REV width (8, 4 or 2 bytes); the element size comes from the
    // size field, and the elements of each group are reversed inside it. REV32 Vd.8H swaps
    // the two halfwords of every word, not their bytes, and REV64 Vd.4S swaps whole words.
    let (group_bytes, element_bits, reverse_bits) = match (u, opcode, size) {
        (false, 0x00, 0..=2) => (8u32, 8u32 << size, false),
        (true, 0x00, 0..=1) => (4, 8u32 << size, false),
        (false, 0x01, 0) => (2, 8, false),
        (true, 0x05, 1) => (1, 8, true),
        _ => return false,
    };
    if element_bits > group_bytes * 8 {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src = state.vr(rn);
    let bits = if q { 128 } else { 64 };
    let per_group = group_bytes * 8 / element_bits;
    let mut out = 0u128;
    let mut index = 0u32;
    while index * element_bits < bits {
        let group = index / per_group;
        let within = index % per_group;
        let source = group * per_group + (per_group - 1 - within);
        let mut value = simd_lane(src, element_bits, source);
        if reverse_bits {
            value = u64::from((value as u8).reverse_bits());
        }
        simd_set_lane(&mut out, element_bits, index, value);
        index += 1;
    }
    state.set_vr(rd, out);
    true
}

/// SADDLP/UADDLP and SADALP/UADALP: pairwise add of adjacent elements, widened.
fn pairwise_long(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x9F3E_0C00) != 0x0E20_0800 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let opcode = (word >> 12) & 0x1f;
    if !matches!(opcode, 0x02 | 0x06) || size == 3 || (size == 2 && !q) {
        return false;
    }
    let src_bits = 8u32 << size;
    let dst_bits = src_bits * 2;
    let lanes = simd_lanes(q, src_bits);
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src = state.vr(rn);
    let accumulate = opcode == 0x06;
    let mut out = if accumulate { state.vr(rd) } else { 0u128 };
    for i in 0..lanes / 2 {
        let a = if u {
            i128::from(simd_lane(src, src_bits, 2 * i))
        } else {
            signed(simd_lane(src, src_bits, 2 * i), src_bits)
        };
        let b = if u {
            i128::from(simd_lane(src, src_bits, 2 * i + 1))
        } else {
            signed(simd_lane(src, src_bits, 2 * i + 1), src_bits)
        };
        let mut value = a + b;
        if accumulate {
            value += i128::from(simd_lane(out, dst_bits, i));
        }
        simd_set_lane(&mut out, dst_bits, i, wrap(value, dst_bits));
    }
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

/// XTN/SQXTN/UQXTN/SQXTUN: narrow each element, optionally saturating.
fn narrow(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x9F3E_0C00) != 0x0E20_0800 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let opcode = (word >> 12) & 0x1f;
    if !matches!(opcode, 0x12 | 0x14) || size == 3 {
        return false;
    }
    let src_bits = 8u32 << (size + 1);
    let dst_bits = src_bits / 2;
    // Vn holds a full 128-bit vector of source elements; Q only picks the half of Vd that
    // receives the narrowed elements.
    let lanes = 64 / dst_bits;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    // The narrowing forms read every lane of Vn; Q selects the destination half only
    // (qemu confirms that xtn2 and shrn2 take the low halfword lanes of Vn).
    let src = state.vr(rn);
    let mut out = if q { state.vr(rd) } else { 0u128 };
    let mut qc = false;
    for i in 0..lanes {
        let raw = ((src >> (i * src_bits)) as u64) & lane_mask(src_bits);
        let value = signed(raw, src_bits);
        let narrowed = match (u, opcode) {
            (false, 0x12) => wrap(value, dst_bits),
            (true, 0x12) => {
                let (v, hit) = sat_unsigned(value, dst_bits);
                qc |= hit;
                v
            }
            (false, 0x14) => {
                let (v, hit) = sat_signed(value, dst_bits);
                qc |= hit;
                v
            }
            // UQXTN reads the source as unsigned, so 0x8000 saturates to 0xff, not 0x00.
            _ => {
                let (v, hit) = sat_unsigned(i128::from(raw), dst_bits);
                qc |= hit;
                v
            }
        };
        let shift = (if q { 64 } else { 0 }) + i * dst_bits;
        let mask = u128::from(lane_mask(dst_bits)) << shift;
        out = (out & !mask) | ((u128::from(narrowed) << shift) & mask);
    }
    if qc {
        state.fpsr |= QC;
    }
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

fn two_reg_misc(state: &mut CpuState, word: u32) -> bool {
    // Both the vector (0 Q U 01110) and the scalar (0 1 U 11110) prefixes share the rest of
    // the pattern, so bit 28 stays out of the mask and selects the driver.
    if (word & 0x0F3E_0C00) != 0x0E20_0800 {
        return false;
    }
    let scalar = word & (1 << 28) != 0;
    // The scalar integer two-register miscellaneous group lives at 0 1 U 11110 (bit 30 set).
    // The same mask, which deliberately leaves the element size (bits 23:22) open, also
    // matches the FEAT_FP16 scalar space at 0 0 U 11110 with size 11; those words belong to
    // the floating-point path (fp16_scalar), not here.
    if scalar && word & (1 << 30) == 0 {
        return false;
    }
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let opcode = (word >> 12) & 0x1f;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    if scalar && matches!(opcode, 0x08..=0x0a) {
        // CMGT/CMGE/CMLT/CMLE/CMEQ (zero), scalar: the architecture allocates only the
        // 64-bit element here.
        if size != 3 || (opcode == 0x0a && u) {
            return false;
        }
        let value = sem::sign_extend(state.vr(rn) as u64, 64) as i64;
        let set = match (opcode, u) {
            (0x08, false) => value > 0,
            (0x08, true) => value >= 0,
            (0x09, false) => value < 0,
            (0x09, true) => value <= 0,
            _ => value == 0,
        };
        state.set_vr(rd, if set { u128::from(u64::MAX) } else { 0 });
        return true;
    }
    if !scalar && u && opcode == 0x13 {
        // SHLL/SHLL2 Vd.<2T>, Vn.<T>, #esize: widen the low (SHLL) or high (SHLL2) half of Vn
        // and shift every element left by its source width.
        if size == 3 {
            return false;
        }
        let width = 8u32 << size;
        let upper = word & (1 << 30) != 0;
        let src = if upper {
            state.vr(rn) >> 64
        } else {
            state.vr(rn)
        };
        let lanes = 64 / width;
        let mut out = 0u128;
        for i in 0..lanes {
            let value = simd_lane(src, width, i) << width;
            simd_set_lane(&mut out, 2 * width, i, value);
        }
        state.set_vr(rd, out);
        return true;
    }
    let Some(op) = unary_lane(u, opcode, size) else {
        return false;
    };
    if scalar {
        // SQABS/SQNEG, SUQADD/USQADD are allocated for every element size; the rest of the
        // scalar two-register miscellaneous group is 64-bit only.
        let width = 8u32 << size;
        if !matches!(opcode, 0x03 | 0x07) && size != 3 {
            return false;
        }
        let (value, qc) = op(
            state.vr(rn) as u64 & lane_mask(width),
            state.vr(rd) as u64 & lane_mask(width),
            width,
        );
        if qc {
            state.fpsr |= QC;
        }
        state.set_vr(rd, u128::from(value));
        return true;
    }
    let width = 8u32 << size;
    let q = word & (1 << 30) != 0;
    let lanes = simd_lanes(q, width);
    let (src, dst) = (state.vr(rn), state.vr(rd));
    let mut out = 0u128;
    let mut qc = false;
    for i in 0..lanes {
        let (value, hit) = op(simd_lane(src, width, i), simd_lane(dst, width, i), width);
        qc |= hit;
        simd_set_lane(&mut out, width, i, value);
    }
    if qc {
        state.fpsr |= QC;
    }
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

// ---------------------------------------------------------------------------
// three same extra
// ---------------------------------------------------------------------------

/// SQRDMLAH/SQRDMLSH (FEAT_RDM), vector and scalar.
///
/// These live in the "three same extra" encoding group, not the ordinary three-same one:
/// 0 Q U 01110 size 0 Rm 1 opcode(14:11) 1 Rn Rd. Only opcodes 0 (SQRDMLAH) and 1
/// (SQRDMLSH) with U set belong here, and only 16- and 32-bit elements are allocated.
fn three_same_extra(state: &mut CpuState, word: u32) -> bool {
    let scalar = word & (1 << 28) != 0;
    let (mask, value) = if scalar {
        (0xDF20_0400u32, 0x5E00_0400u32)
    } else {
        (0x9F20_0400u32, 0x0E00_0400u32)
    };
    if word & mask != value || word & (1 << 29) == 0 {
        return false;
    }
    let opcode = (word >> 11) & 0xf;
    if opcode > 1 {
        return false;
    }
    let size = (word >> 22) & 3;
    if !matches!(size, 1 | 2) {
        return false;
    }
    let width = 8u32 << size;
    let q = word & (1 << 30) != 0;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let n = state.vr(rn);
    let m = state.vr(rm);
    let d = state.vr(rd);
    let lanes = if scalar { 1 } else { simd_lanes(q, width) };
    let mut out = 0u128;
    let mut qc = false;
    for i in 0..lanes {
        let (value, saturated) = sqrdml_lane(
            simd_lane(n, width, i),
            simd_lane(m, width, i),
            simd_lane(d, width, i),
            width,
            opcode == 1,
        );
        qc |= saturated;
        simd_set_lane(&mut out, width, i, value);
    }
    if qc {
        state.fpsr |= QC;
    }
    let keep = if scalar {
        u128::from(lane_mask(width))
    } else {
        simd_vec_mask(q)
    };
    state.set_vr(rd, out & keep);
    true
}

// ---------------------------------------------------------------------------
// three different
// ---------------------------------------------------------------------------

fn three_diff(state: &mut CpuState, word: u32) -> bool {
    let scalar = word & (1 << 28) != 0;
    let (mask, value) = if scalar {
        (0xDF20_0C00u32, 0x5E20_0000u32)
    } else {
        (0x1F20_0C00u32, 0x0E20_0000u32)
    };
    if word & mask != value {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let opcode = (word >> 12) & 0xf;
    if size == 3 && opcode != 0xe {
        return false;
    }
    if opcode == 0xe {
        // PMULL/PMULL2 with 8-bit sources: polynomial multiply into 8 halfwords.
        if size != 0 || u {
            return false;
        }
        let rn = ((word >> 5) & 0x1f) as Reg;
        let rm = ((word >> 16) & 0x1f) as Reg;
        let rd = (word & 0x1f) as Reg;
        let a = if q { state.vr(rn) >> 64 } else { state.vr(rn) };
        let b = if q { state.vr(rm) >> 64 } else { state.vr(rm) };
        let mut out = 0u128;
        for i in 0..8u32 {
            let x = (a >> (i * 8)) as u64 & 0xff;
            let y = (b >> (i * 8)) as u64 & 0xff;
            let mut product = 0u64;
            for bit in 0..8u32 {
                if (y >> bit) & 1 != 0 {
                    product ^= x << bit;
                }
            }
            simd_set_lane(&mut out, 16, i, product & 0xffff);
        }
        state.set_vr(rd, out);
        return true;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src_bits = 8u32 << size;
    let dst_bits = src_bits * 2;
    let high = if scalar { false } else { q };
    match opcode {
        // SADDW/UADDW and SSUBW/USUBW: the first operand is destination width.
        0x1 | 0x3 => {
            let lanes = 64 / src_bits;
            let source = state.vr(rm);
            let vm = if high {
                (source >> 64) as u64
            } else {
                source as u64
            };
            let vn = state.vr(rn);
            let mut out = 0u128;
            for i in 0..lanes {
                let a = if u {
                    i128::from(simd_lane(vn, dst_bits, i))
                } else {
                    signed(simd_lane(vn, dst_bits, i), dst_bits)
                };
                let b = if u {
                    i128::from((vm >> (i * src_bits)) & lane_mask(src_bits))
                } else {
                    signed((vm >> (i * src_bits)) & lane_mask(src_bits), src_bits)
                };
                let value = if opcode == 0x1 { a + b } else { a - b };
                simd_set_lane(&mut out, dst_bits, i, wrap(value, dst_bits));
            }
            state.set_vr(rd, out);
            true
        }
        // ADDHN/RADDHN and SUBHN/RSUBHN: two destination-width operands narrowed into the
        // low (or, for the 2 forms, high) half of Vd.
        0x4 | 0x6 => {
            let lanes = 64 / src_bits;
            let vn = state.vr(rn);
            let vm = state.vr(rm);
            let mut out = state.vr(rd);
            for i in 0..lanes {
                let a = signed(simd_lane(vn, dst_bits, i), dst_bits);
                let b = signed(simd_lane(vm, dst_bits, i), dst_bits);
                let mut sum = if opcode == 0x4 { a + b } else { a - b };
                if u {
                    sum += 1i128 << (src_bits - 1);
                }
                let narrowed = wrap(sum >> src_bits, src_bits);
                let shift = (if high { 64 } else { 0 }) + i * src_bits;
                let lane = u128::from(lane_mask(src_bits)) << shift;
                out = (out & !lane) | ((u128::from(narrowed) << shift) & lane);
            }
            // The Q == 0 form writes the low half and clears the rest of the register.
            state.set_vr(rd, out & simd_vec_mask(high));
            true
        }
        // SABAL/UABAL, SABDL/UABDL, SQDMLAL/SQDMLSL, SQDMULL: half-width operands widen into
        // the full destination register.
        0x5 | 0x7 | 0x9 | 0xb | 0xd => {
            if (opcode == 0x9 || opcode == 0xb) && size == 0 {
                return false;
            }
            if opcode == 0xd && u {
                return false;
            }
            let lanes = if scalar { 1 } else { 64 / src_bits };
            let source_a = state.vr(rn);
            let source_b = state.vr(rm);
            let a = if high {
                (source_a >> 64) as u64
            } else {
                source_a as u64
            };
            let b = if high {
                (source_b >> 64) as u64
            } else {
                source_b as u64
            };
            let accumulate = matches!(opcode, 0x5 | 0x9 | 0xb);
            let mut out = if accumulate { state.vr(rd) } else { 0u128 };
            let mut qc = false;
            for i in 0..lanes {
                let av = (a >> (i * src_bits)) & lane_mask(src_bits);
                let bv = (b >> (i * src_bits)) & lane_mask(src_bits);
                let current = i128::from(simd_lane(out, dst_bits, i));
                let signed_current = signed(simd_lane(out, dst_bits, i), dst_bits);
                let value = match opcode {
                    0x5 | 0x7 => {
                        let (x, y) = if u {
                            (i128::from(av), i128::from(bv))
                        } else {
                            (signed(av, src_bits), signed(bv, src_bits))
                        };
                        let diff = if x > y { x - y } else { y - x };
                        if opcode == 0x5 {
                            wrap(current + diff, dst_bits)
                        } else {
                            wrap(diff, dst_bits)
                        }
                    }
                    0x9 | 0xb => {
                        // The saturated doubling accumulate reads the addend as a signed
                        // long, unlike SMLAL/UMLAL/SABAL which accumulate modularly.
                        let product = 2 * signed(av, src_bits) * signed(bv, src_bits);
                        let total = if opcode == 0x9 {
                            signed_current + product
                        } else {
                            signed_current - product
                        };
                        let (v, hit) = sat_signed(total, dst_bits);
                        qc |= hit;
                        v
                    }
                    _ => {
                        let (v, hit) =
                            sat_signed(2 * signed(av, src_bits) * signed(bv, src_bits), dst_bits);
                        qc |= hit;
                        v
                    }
                };
                simd_set_lane(&mut out, dst_bits, i, value);
            }
            if qc {
                state.fpsr |= QC;
            }
            let keep = if scalar {
                u128::from(lane_mask(dst_bits))
            } else {
                u128::MAX
            };
            state.set_vr(rd, out & keep);
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// shifts by immediate
// ---------------------------------------------------------------------------

fn shift_imm(state: &mut CpuState, word: u32) -> bool {
    let scalar = word & (1 << 28) != 0;
    let (mask, value) = if scalar {
        (0x9F80_0400u32, 0x1F00_0400u32)
    } else {
        (0x0F80_0400u32, 0x0F00_0400u32)
    };
    if word & mask != value {
        return false;
    }
    let imm = (word >> 16) & 0x7f;
    let opcode = (word >> 11) & 0x1f;
    let u = word & (1 << 29) != 0;
    let width = if imm >= 64 {
        64
    } else if imm >= 32 {
        32
    } else if imm >= 16 {
        16
    } else if imm >= 8 {
        8
    } else {
        return false;
    };
    // Left shifts encode the amount as imm - esize, right shifts as 2 * esize - imm.
    let left = matches!(opcode, 0x0c | 0x0e);
    let shift = if left {
        imm - width
    } else if imm > 2 * width || imm < width {
        return false;
    } else {
        2 * width - imm
    };
    let q = word & (1 << 30) != 0;
    let lanes = if scalar { 1 } else { simd_lanes(q, width) };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let (src, dst) = (state.vr(rn), state.vr(rd));
    let emask = lane_mask(width);
    let mut out = 0u128;
    let mut qc = false;
    for i in 0..lanes {
        let s = simd_lane(src, width, i);
        let d = simd_lane(dst, width, i);
        let (value, hit) = match opcode {
            // SSRA / USRA.
            0x02 => {
                let shifted = if u {
                    ((u128::from(s) >> shift) as u64) & emask
                } else {
                    wrap(signed(s, width) >> shift, width)
                };
                (d.wrapping_add(shifted) & emask, false)
            }
            // SRSHR / URSHR.
            0x04 => {
                let rounded = if u {
                    (((u128::from(s) + (1u128 << (shift - 1))) >> shift) as u64) & emask
                } else {
                    wrap((signed(s, width) + (1i128 << (shift - 1))) >> shift, width)
                };
                (rounded, false)
            }
            // SRSRA / URSRA.
            0x06 => {
                let rounded = if u {
                    (((u128::from(s) + (1u128 << (shift - 1))) >> shift) as u64) & emask
                } else {
                    wrap((signed(s, width) + (1i128 << (shift - 1))) >> shift, width)
                };
                (d.wrapping_add(rounded) & emask, false)
            }
            // SQSHLU.
            0x0c => {
                if !u {
                    return false;
                }
                sat_unsigned(signed(s, width) << shift, width)
            }
            // SQSHL / UQSHL (immediate).
            0x0e => {
                if u {
                    sat_unsigned(i128::from(s) << shift, width)
                } else {
                    sat_signed(signed(s, width) << shift, width)
                }
            }
            _ => return false,
        };
        qc |= hit;
        simd_set_lane(&mut out, width, i, value);
    }
    if qc {
        state.fpsr |= QC;
    }
    let keep = if scalar {
        u128::from(emask)
    } else {
        simd_vec_mask(q)
    };
    state.set_vr(rd, out & keep);
    true
}

// ---------------------------------------------------------------------------
// across lanes
// ---------------------------------------------------------------------------

fn across_lanes(state: &mut CpuState, word: u32) -> bool {
    // ADDP (scalar): 0101 1110 1 11011 10 00000 11011 10 Rn Rd, a single 64-bit lane.
    if (word & 0xFFFF_FC00) == 0x5EF1_B800 {
        let rn = ((word >> 5) & 0x1f) as Reg;
        let rd = (word & 0x1f) as Reg;
        let source = state.vr(rn);
        let sum = simd_lane(source, 64, 0).wrapping_add(simd_lane(source, 64, 1));
        let mut out = 0u128;
        simd_set_lane(&mut out, 64, 0, sum);
        state.set_vr(rd, out);
        return true;
    }
    if (word & 0x9F3E_0C00) != 0x0E30_0800 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let opcode = (word >> 12) & 0x1f;
    if !matches!(opcode, 0x0a | 0x1a | 0x03) || size == 3 || (size == 2 && !q) {
        return false;
    }
    let width = 8u32 << size;
    let lanes = simd_lanes(q, width);
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src = state.vr(rn);
    let mut out = 0u128;
    if opcode == 0x03 {
        let dst_bits = width * 2;
        let mut sum = 0i128;
        for i in 0..lanes {
            sum += if u {
                i128::from(simd_lane(src, width, i))
            } else {
                signed(simd_lane(src, width, i), width)
            };
        }
        simd_set_lane(&mut out, dst_bits, 0, wrap(sum, dst_bits));
        state.set_vr(rd, out);
        return true;
    }
    let mut acc = simd_lane(src, width, 0);
    for i in 1..lanes {
        let value = simd_lane(src, width, i);
        acc = match (u, opcode) {
            (false, 0x0a) => {
                if signed(value, width) > signed(acc, width) {
                    value
                } else {
                    acc
                }
            }
            (true, 0x0a) => acc.max(value),
            (false, 0x1a) => {
                if signed(value, width) < signed(acc, width) {
                    value
                } else {
                    acc
                }
            }
            _ => acc.min(value),
        };
    }
    simd_set_lane(&mut out, width, 0, acc);
    state.set_vr(rd, out);
    true
}

// ---------------------------------------------------------------------------
// copy: DUP (element) and MOV (scalar, from a vector lane)
// ---------------------------------------------------------------------------

fn copy_lane(state: &mut CpuState, word: u32) -> bool {
    let scalar = word & (1 << 28) != 0;
    let (mask, value) = if scalar {
        (0xDFE0_FC00u32, 0x5E00_0400u32)
    } else {
        (0xBFE0_FC00u32, 0x0E00_0400u32)
    };
    if word & mask != value {
        return false;
    }
    let imm5 = (word >> 16) & 0x1f;
    if imm5 == 0 {
        return false;
    }
    let tz = imm5.trailing_zeros();
    if tz >= 4 {
        return false;
    }
    let width = 8u32 << tz;
    let index = imm5 >> (tz + 1);
    let q = word & (1 << 30) != 0;
    if index >= 128 / width {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let value = simd_lane(state.vr(rn), width, index);
    if scalar {
        state.set_vr(rd, u128::from(value));
        return true;
    }
    // The source index ranges over the whole 128-bit Vn whatever Q is: Q only sets the
    // destination width (DUP Vd.8B, Vn.B[15] is valid).
    let lanes = simd_lanes(q, width);
    let mut out = 0u128;
    for i in 0..lanes {
        simd_set_lane(&mut out, width, i, value);
    }
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

// ---------------------------------------------------------------------------
// vector x indexed element
// ---------------------------------------------------------------------------

fn by_element(state: &mut CpuState, word: u32) -> bool {
    let scalar = word & (1 << 28) != 0;
    let (mask, value) = if scalar {
        (0x9F00_0400u32, 0x1F00_0000u32)
    } else {
        (0x0F00_0400u32, 0x0F00_0000u32)
    };
    if word & mask != value {
        return false;
    }
    let sz = (word >> 22) & 3;
    if sz != 1 && sz != 2 {
        // sz == 0 is the FP16 by-element group and sz == 3 the FP64 one.
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let opcode = (word >> 12) & 0xf;
    let l = (word >> 21) & 1;
    let m = (word >> 20) & 1;
    let n = (word >> 11) & 1;
    let (index, rm) = if sz == 1 {
        (n * 4 + l * 2 + m, ((word >> 16) & 0xf) as Reg)
    } else {
        (n * 2 + l, ((word >> 16) & 0x1f) as Reg)
    };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let src_bits = 8u32 << sz;
    let widen = matches!(opcode, 0x2 | 0x3 | 0x6 | 0x7 | 0xa | 0xb);
    // SQRDMLAH/SQRDMLSH (by element) reuse SQRDMULH's opcode slot with U set.
    let sqrdml = u && matches!(opcode, 0xd | 0xf) && matches!(sz, 1 | 2);
    let accumulate = matches!(opcode, 0x0 | 0x2 | 0x3 | 0x4 | 0x6 | 0x7) || sqrdml;
    if !widen && !accumulate && !sqrdml && !matches!(opcode, 0x8 | 0xc | 0xd) {
        return false;
    }
    // The same opcode slots carry the binary16 widening multiply-accumulate family
    // (FMLAL/FMLSL/FMLAL2/FMLSL2 by element), which the FP16 decoder owns.
    let fp16_slot = match opcode {
        0x0 | 0x4 => !u,
        0x8 | 0xc => u,
        _ => false,
    };
    if fp16_slot {
        return false;
    }
    if matches!(opcode, 0x3 | 0x7 | 0xb | 0xc) && u {
        return false;
    }
    let dst_bits = if widen { src_bits * 2 } else { src_bits };
    let lanes = if scalar {
        1
    } else if widen {
        64 / src_bits
    } else {
        simd_lanes(q, src_bits)
    };
    if index >= 128 / src_bits {
        return false;
    }
    let lane = simd_lane(state.vr(rm), src_bits, index);
    let source = state.vr(rn);
    let a = if widen && !scalar && q {
        source >> 64
    } else {
        source
    };
    let mut out = if accumulate && !scalar {
        state.vr(rd)
    } else {
        0u128
    };
    let mut qc = false;
    for i in 0..lanes {
        let av = if widen {
            ((a >> (i * src_bits)) as u64) & lane_mask(src_bits)
        } else {
            simd_lane(a, src_bits, i)
        };
        let destination = if scalar {
            if i == 0 {
                simd_lane(state.vr(rd), dst_bits, 0)
            } else {
                0
            }
        } else {
            simd_lane(out, dst_bits, i)
        };
        let current = i128::from(destination);
        let signed_current = signed(destination, dst_bits);
        let value = if sqrdml {
            // The product is doubled and rounded before the addend is applied; SQRDMLSH
            // negates the product rather than subtracting a separately rounded result.
            let mut product = signed(av, src_bits) * signed(lane, src_bits);
            if opcode == 0xf {
                product = -product;
            }
            let total = product + (signed_current << (src_bits - 1)) + (1i128 << (src_bits - 2));
            let (v, hit) = sat_signed(total >> (src_bits - 1), src_bits);
            qc |= hit;
            v
        } else {
            match opcode {
                // MLA / MLS.
                0x0 | 0x4 => {
                    let product = if u {
                        i128::from(av) * i128::from(lane)
                    } else {
                        signed(av, src_bits) * signed(lane, src_bits)
                    };
                    let delta = if opcode == 0x4 { -product } else { product };
                    wrap(current + delta, dst_bits)
                }
                // SMLAL / UMLAL and SMLSL / UMLSL.
                0x2 | 0x6 => {
                    let product = if u {
                        i128::from(av) * i128::from(lane)
                    } else {
                        signed(av, src_bits) * signed(lane, src_bits)
                    };
                    let delta = if opcode == 0x6 { -product } else { product };
                    wrap(current + delta, dst_bits)
                }
                // MUL.
                0x8 => {
                    let product = if u {
                        i128::from(av) * i128::from(lane)
                    } else {
                        signed(av, src_bits) * signed(lane, src_bits)
                    };
                    wrap(product, dst_bits)
                }
                // SMULL / UMULL.
                0xa => {
                    let product = if u {
                        i128::from(av) * i128::from(lane)
                    } else {
                        signed(av, src_bits) * signed(lane, src_bits)
                    };
                    wrap(product, dst_bits)
                }
                // SQDMLAL / SQDMLSL.
                0x3 | 0x7 => {
                    let product = 2 * signed(av, src_bits) * signed(lane, src_bits);
                    let total = if opcode == 0x3 {
                        signed_current + product
                    } else {
                        signed_current - product
                    };
                    let (v, hit) = sat_signed(total, dst_bits);
                    qc |= hit;
                    v
                }
                // SQDMULL.
                0xb => {
                    let (v, hit) =
                        sat_signed(2 * signed(av, src_bits) * signed(lane, src_bits), dst_bits);
                    qc |= hit;
                    v
                }
                // SQDMULH / SQRDMULH.
                0xc | 0xd => {
                    let product = 2 * signed(av, src_bits) * signed(lane, src_bits);
                    let rounded = if opcode == 0xd {
                        product + (1i128 << (src_bits - 1))
                    } else {
                        product
                    };
                    let (v, hit) = sat_signed(rounded >> src_bits, src_bits);
                    qc |= hit;
                    v
                }
                _ => return false,
            }
        };
        simd_set_lane(&mut out, dst_bits, i, value);
    }
    if qc {
        state.fpsr |= QC;
    }
    let keep = if scalar {
        u128::from(lane_mask(dst_bits))
    } else if widen {
        u128::MAX
    } else {
        simd_vec_mask(q)
    };
    state.set_vr(rd, out & keep);
    true
}

/// SHRN/RSHRN, SQSHRN/UQSHRN, SQRSHRN/UQRSHRN, SQSHRUN/SQRSHRUN: shift right and narrow,
/// optionally rounding and saturating to the destination element size.
fn narrowing_shift(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x0F80_0400) != 0x0F00_0400 {
        return false;
    }
    let opcode = (word >> 11) & 0x1f;
    if !matches!(opcode, 0x10..=0x13) {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let imm = (word >> 16) & 0x7f;
    let dst_bits = if imm >= 32 {
        32
    } else if imm >= 16 {
        16
    } else if imm >= 8 {
        8
    } else {
        return false;
    };
    let src_bits = dst_bits * 2;
    if imm < dst_bits || imm > src_bits {
        return false;
    }
    let shift = src_bits - imm;
    let rounded = opcode & 1 != 0;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let source = state.vr(rn);
    let mut out = if q { state.vr(rd) } else { 0u128 };
    let mut qc = false;
    for i in 0..64 / dst_bits {
        let raw = ((source >> (i * src_bits)) as u64) & lane_mask(src_bits);
        let value = signed(raw, src_bits);
        let biased = if rounded && shift > 0 {
            value + (1i128 << (shift - 1))
        } else {
            value
        };
        let shifted = biased >> shift;
        let narrowed = match (u, opcode & 2 != 0) {
            // SHRN / RSHRN.
            (false, false) => wrap(shifted, dst_bits),
            // SQSHRN / SQRSHRN.
            (false, true) => {
                let (v, hit) = sat_signed(shifted, dst_bits);
                qc |= hit;
                v
            }
            // SQSHRUN / SQRSHRUN: signed source, unsigned saturation.
            (true, false) => {
                let (v, hit) = sat_unsigned(shifted, dst_bits);
                qc |= hit;
                v
            }
            // UQSHRN / UQRSHRN: the source is read as unsigned.
            (true, true) => {
                let unsigned = (u128::from(raw)
                    + if rounded && shift > 0 {
                        1u128 << (shift - 1)
                    } else {
                        0
                    })
                    >> shift;
                let (v, hit) = sat_unsigned(unsigned as i128, dst_bits);
                qc |= hit;
                v
            }
        };
        let at = (if q { 64 } else { 0 }) + i * dst_bits;
        let lane = u128::from(lane_mask(dst_bits)) << at;
        out = (out & !lane) | ((u128::from(narrowed) << at) & lane);
    }
    if qc {
        state.fpsr |= QC;
    }
    state.set_vr(rd, out);
    true
}

/// The Advanced SIMD integer dispatcher, called from exec_simd before the older raw-word
/// decoders.
pub(crate) fn simd_int(state: &mut CpuState, word: u32) -> bool {
    three_same(state, word)
        || two_reg_misc(state, word)
        || reverse_register(state, word)
        || pairwise_long(state, word)
        || narrow(state, word)
        || three_same_extra(state, word)
        || three_diff(state, word)
        || shift_imm(state, word)
        || narrowing_shift(state, word)
        || across_lanes(state, word)
        || copy_lane(state, word)
        || by_element(state, word)
}

/// LD1R/LD2R/LD3R/LD4R: load one element per register and replicate it across the lanes.
///
/// 0 Q 001101 0 R 00000 opcode size Rn Rt. Bit 21 selects the second register of the
/// single/triple opcodes (LD2R from opcode 110, LD4R from 111); bit 23 requests the
/// post-index writeback, whose register is 31 for the implied count * esize increment.
pub(crate) fn simd_ldst_replicate(
    state: &mut CpuState,
    mem: &mut impl Memory,
    word: u32,
) -> Result<bool, Trap> {
    if (word & 0x3F40_0000) != 0x0D40_0000 {
        return Ok(false);
    }
    let opcode = (word >> 13) & 7;
    let count = match opcode {
        6 => {
            if word & (1 << 21) == 0 {
                1u32
            } else {
                2
            }
        }
        7 => {
            if word & (1 << 21) == 0 {
                3
            } else {
                4
            }
        }
        _ => return Ok(false),
    };
    let q = word & (1 << 30) != 0;
    let size = (word >> 10) & 3;
    if size == 3 && !q {
        return Ok(false);
    }
    let esize = 8u32 << size;
    let lanes = simd_lanes(q, esize);
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rt = (word & 0x1f) as Reg;
    let base = state.xr_sp(rn);
    let mut elements = [0u64; 4];
    for (index, element) in elements.iter_mut().enumerate().take(count as usize) {
        let at = base.wrapping_add((index as u64) * u64::from(esize / 8));
        *element = read_value(mem, at, (esize / 8) as u8)?;
    }
    for r in 0..count {
        let reg = ((u32::from(rt) + r) % 32) as Reg;
        let mut out = 0u128;
        for lane in 0..lanes {
            simd_set_lane(&mut out, esize, lane, elements[r as usize]);
        }
        state.set_vr(reg, out);
    }
    let rm = (word >> 16) & 0x1f;
    if word & (1 << 23) != 0 {
        let updated = if rm == 31 {
            base.wrapping_add(u64::from(count) * u64::from(esize / 8))
        } else {
            base.wrapping_add(state.xr(rm as Reg))
        };
        state.set_xr_sp(rn, updated);
    }
    Ok(true)
}
