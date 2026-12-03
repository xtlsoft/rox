//! The single source of instruction semantics: a small Rust-embedded DSL.
//!
//! Expanded into the T0 interpreter (rox-interp), the T2 lifter (rox-t2) and a symbolic
//! model for SMT checking of T1 templates and rewrite rules. See docs/design/03.
//!
//! T0 keeps the helpers here deliberately pure: they take values and return values, touch no
//! global state and never panic. The interpreter owns the execution loop and the architectural
//! state; this crate owns the arithmetic, flag and bit-mask rules so every tier can share one
//! definition. Everything is width-parametric: a 32-bit operation masks its operands and result
//! so a W-register write can be zero-extended by the caller.

#![no_std]

mod crypto;

pub use crypto::*;

use rox_a64::{Cond, Extend, Shift, ShiftType};

/// Mask of the low width bits, where is_64 selects 64-bit (true) or 32-bit (false).
#[inline]
pub const fn width_mask(is_64: bool) -> u64 {
    if is_64 { u64::MAX } else { 0xffff_ffff }
}

/// ones(bits): a value with the low bits bits set. bits >= 64 gives all ones.
#[inline]
pub const fn ones(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    }
}

/// Sign-extend the low bits bits of value to 64 bits.
#[inline]
pub const fn sign_extend(value: u64, bits: u32) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        value
    } else {
        let shift = 64 - bits;
        (((value << shift) as i64) >> shift) as u64
    }
}

/// Extract the low bits bits of value.
#[inline]
pub const fn zero_extend(value: u64, bits: u32) -> u64 {
    value & ones(bits)
}

/// Result of an Arm AddWithCarry operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AddResult {
    /// The truncated result, already masked to the operation width.
    pub value: u64,
    /// The carry out (for subtraction this is the no-borrow flag, i.e. Arm C).
    pub carry: bool,
    /// Signed overflow, i.e. Arm V.
    pub overflow: bool,
}

/// Arm AddWithCarry(x, y, carry_in) for 32- or 64-bit operands.
///
/// The operands are masked to the operation width first. carry is the carry out of the
/// width-limited sum and overflow is the signed overflow of the same sum.
#[inline]
pub fn add_with_carry(x: u64, y: u64, carry_in: bool, is_64: bool) -> AddResult {
    let width = if is_64 { 64 } else { 32 };
    let mask = width_mask(is_64);
    let x = x & mask;
    let y = y & mask;
    let carry = carry_in as u128;

    let unsigned_sum = x as u128 + y as u128 + carry;
    let value = (unsigned_sum as u64) & mask;
    let carry_out = (unsigned_sum >> width) & 1 != 0;

    let signed_sum = if is_64 {
        (x as i64 as i128) + (y as i64 as i128) + carry as i128
    } else {
        (x as u32 as i32 as i128) + (y as u32 as i32 as i128) + carry as i128
    };
    let signed_result = if is_64 {
        value as i64 as i128
    } else {
        value as u32 as i32 as i128
    };

    AddResult {
        value,
        carry: carry_out,
        overflow: signed_sum != signed_result,
    }
}

/// Arm subtraction: AddWithCarry(x, NOT(y), 1), so carry is the no-borrow flag.
#[inline]
pub fn sub_with_carry(x: u64, y: u64, is_64: bool) -> AddResult {
    let mask = width_mask(is_64);
    add_with_carry(x, !y & mask, true, is_64)
}

/// Build an NZCV word in architectural bit positions 31..28 from a result.
#[inline]
pub const fn nzcv_from(value: u64, carry: bool, overflow: bool, is_64: bool) -> u32 {
    let sign_bit = if is_64 { 63 } else { 31 };
    let mask = width_mask(is_64);
    let n = value & (1u64 << sign_bit) != 0;
    let z = value & mask == 0;
    (if n { 1 << 31 } else { 0 })
        | (if z { 1 << 30 } else { 0 })
        | (if carry { 1 << 29 } else { 0 })
        | (if overflow { 1 << 28 } else { 0 })
}

/// Evaluate an AArch64 condition against NZCV in architectural bit positions.
///
/// Nv behaves like Al here, matching the architectural always treatment used by the
/// reference interpreter (Cond::Nv is not the AArch32 never condition).
#[inline]
pub const fn condition(cond: Cond, nzcv: u32) -> bool {
    let n = nzcv & (1 << 31) != 0;
    let z = nzcv & (1 << 30) != 0;
    let c = nzcv & (1 << 29) != 0;
    let v = nzcv & (1 << 28) != 0;
    match cond {
        Cond::Eq => z,
        Cond::Ne => !z,
        Cond::Cs => c,
        Cond::Cc => !c,
        Cond::Mi => n,
        Cond::Pl => !n,
        Cond::Vs => v,
        Cond::Vc => !v,
        Cond::Hi => c && !z,
        Cond::Ls => !c || z,
        Cond::Ge => n == v,
        Cond::Lt => n != v,
        Cond::Gt => !z && (n == v),
        Cond::Le => z || (n != v),
        Cond::Al => true,
        Cond::Nv => true,
    }
}

/// Apply a fixed shift to a register value of the given width.
///
/// The shift amount is masked to width - 1, as the architectural variable-shift rules
/// require; callers with an already-decoded immediate shift also get the same tolerant
/// behaviour. The result is masked to the operation width.
#[inline]
pub fn shift_apply(value: u64, shift: Shift, is_64: bool) -> u64 {
    let width = if is_64 { 64u32 } else { 32u32 };
    let mask = width_mask(is_64);
    let v = value & mask;
    let amount = (shift.amount as u32) & (width - 1);
    let result = match shift.kind {
        ShiftType::Lsl => (v << amount) & mask,
        ShiftType::Lsr => (v >> amount) & mask,
        ShiftType::Asr => {
            if is_64 {
                ((v as i64) >> amount) as u64
            } else {
                (((v as u32) as i32) >> amount) as u32 as u64
            }
        }
        ShiftType::Ror => {
            if is_64 {
                v.rotate_right(amount)
            } else {
                ((v as u32).rotate_right(amount)) as u64
            }
        }
    };
    result & mask
}

/// Apply an extend operation (with its shift) to a register value.
///
/// For 32-bit operations the result is masked to 32 bits; for 64-bit operations the extend
/// produces a full 64-bit value. Uxtw/Sxtw source Wm; the byte and halfword forms source
/// the low bits of the register. Sxtx is a sign-extended 64-bit source, which is a no-op
/// apart from the shift.
#[inline]
pub fn extend_apply(value: u64, extend: Extend, is_64: bool) -> u64 {
    let amount = (extend.amount & 63) as u32;
    let raw = value;
    let extended = match extend.kind {
        rox_a64::ExtendType::Uxtb => zero_extend(raw, 8),
        rox_a64::ExtendType::Uxth => zero_extend(raw, 16),
        rox_a64::ExtendType::Uxtw => zero_extend(raw, 32),
        rox_a64::ExtendType::Uxtx => raw,
        rox_a64::ExtendType::Sxtb => sign_extend(raw, 8),
        rox_a64::ExtendType::Sxth => sign_extend(raw, 16),
        rox_a64::ExtendType::Sxtw => sign_extend(raw, 32),
        rox_a64::ExtendType::Sxtx => raw,
    };
    let shifted = extended.wrapping_shl(amount);
    shifted & width_mask(is_64)
}

/// Repeat the low esize bits of src across a register of the given width.
#[inline]
pub const fn replicate(src: u64, esize: u32, is_64: bool) -> u64 {
    let width = if is_64 { 64u32 } else { 32u32 };
    if esize == 0 || esize > width {
        return src & width_mask(is_64);
    }
    let pattern = src & ones(esize);
    let mut result = 0u64;
    let mut pos = 0u32;
    while pos < width {
        result |= pattern << pos;
        pos += esize;
    }
    result & width_mask(is_64)
}

/// Decode an AArch64 logical-immediate bitmask (DecodeBitMasks).
///
/// Returns (wmask, tmask) or None for a reserved encoding. immn, imms and immr are
/// the raw encoding fields; is_64 selects the 64-bit form. Logical instructions require
/// immediate = true, whose reserved check is included here.
#[inline]
pub fn decode_bit_masks(is_64: bool, immn: u8, imms: u8, immr: u8) -> Option<(u64, u64)> {
    let combined = ((immn as u32 & 1) << 6) | ((!imms as u32) & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros(); // highest set bit index, 0..=6
    if len < 1 || (!is_64 && len > 5) {
        return None;
    }
    let levels = ones(len) as u8;
    let s = (imms & levels) as u32;
    let r = (immr & levels) as u32;
    let diff = s.wrapping_sub(r) & levels as u32;
    let d = if len >= 6 {
        diff
    } else {
        diff & ones(len - 1) as u32
    };
    let esize = 1u32 << len;
    if esize > 64 {
        return None;
    }
    let welem = ones(s + 1);
    let telem = ones(d + 1);
    let pattern = welem & ones(esize);
    let rotated = if esize >= 64 {
        pattern.rotate_right(r & 63)
    } else if r == 0 {
        pattern
    } else {
        ((pattern >> r) | (pattern << (esize - r))) & ones(esize)
    };
    Some((
        replicate(rotated, esize, is_64),
        replicate(telem, esize, is_64),
    ))
}

/// AArch64 CRC32/CRC32C step, bitwise reference implementation.
///
/// size is the data width in bytes (1, 2, 4 or 8). The accumulator is always 32 bits; the
/// CRC32X/CRC32CX forms simply consume 8 data bytes. This is the raw reflected CRC Arm
/// specifies: no pre- or post-inversion, polynomial 0xEDB88320 (CRC32) or 0x82F63B78
/// (CRC32C), processing data bits LSB first.
#[inline]
pub fn crc32(crc: u32, data: u64, size: u8, crc32c: bool) -> u32 {
    let poly = if crc32c {
        0x82f6_3b78u32
    } else {
        0xedb8_8320u32
    };
    let bits = (size.min(8) as u32) * 8;
    let mut c = crc;
    let mut i = 0u32;
    while i < bits {
        let bit = ((data >> i) & 1) as u32;
        let lsb = c & 1;
        c >>= 1;
        if lsb != bit {
            c ^= poly;
        }
        i += 1;
    }
    c
}

/// Apply SBFM/BFM/UBFM semantics.
///
/// immr and imms are the raw encoding fields (the lsb and width fields of
/// rox_a64::Op::Bitfield). The function implements the architectural bitfield move,
/// including the imms < immr (insert-at-width - immr) cases that UBFIZ/SBFIZ/BFI use.
#[inline]
pub fn bitfield_move(
    op: rox_a64::BitfieldOp,
    dst: u64,
    src: u64,
    immr: u8,
    imms: u8,
    is_64: bool,
) -> u64 {
    use rox_a64::BitfieldOp;
    let width = if is_64 { 64u32 } else { 32u32 };
    let mask = width_mask(is_64);
    let src = src & mask;
    let dst = dst & mask;
    let immr = immr & 63;
    let imms = imms & 63;
    if imms as u32 >= width || immr as u32 >= width {
        return dst;
    }
    let result = if (imms as u32) >= (immr as u32) {
        let w = imms as u32 - immr as u32 + 1;
        let field = (src >> immr) & ones(w);
        match op {
            BitfieldOp::Ubfm => field,
            BitfieldOp::Sbfm => sign_extend(field, w) & mask,
            BitfieldOp::Bfm => {
                // BFM with imms >= immr is BFXIL: extract source[immr..imms] and
                // insert it at the low end of the destination, preserving the rest.
                (dst & !ones(w)) | field
            }
        }
    } else {
        let lsb = width - immr as u32;
        let w = imms as u32 + 1;
        let field = (src & ones(w)) << lsb;
        match op {
            BitfieldOp::Ubfm => field,
            BitfieldOp::Sbfm => sign_extend(field, w + lsb) & mask,
            BitfieldOp::Bfm => {
                let place = ones(w) << lsb;
                (dst & !place) | field
            }
        }
    };
    result & mask
}

/// High half of a signed or unsigned multiply, at 32 or 64 bits.
#[inline]
pub fn mul_high(x: u64, y: u64, signed: bool, is_64: bool) -> u64 {
    if is_64 {
        if signed {
            (((x as i64 as i128) * (y as i64 as i128)) >> 64) as u64
        } else {
            ((x as u128 * y as u128) >> 64) as u64
        }
    } else if signed {
        ((((x as u32 as i32) as i64) * ((y as u32 as i32) as i64)) >> 32) as u32 as u64
    } else {
        (((x as u32 as u64) * (y as u32 as u64)) >> 32) as u32 as u64
    }
}

/// AArch64 SMULL/UMULL/SMADDL/UMADDL: multiply the low 32 bits of two registers as signed or
/// unsigned 32-bit values and return the full 64-bit product.
#[inline]
pub fn mul_long(x: u64, y: u64, signed: bool) -> u64 {
    if signed {
        ((x as u32 as i32 as i64) * (y as u32 as i32 as i64)) as u64
    } else {
        (x as u32 as u64) * (y as u32 as u64)
    }
}

/// AArch64 SDIV/UDIV, including the two special cases: division by zero yields zero and
/// INT_MIN / -1 yields INT_MIN.
#[inline]
pub fn divide(x: u64, y: u64, signed: bool, is_64: bool) -> u64 {
    if is_64 {
        if signed {
            let a = x as i64;
            let b = y as i64;
            if b == 0 {
                0
            } else if a == i64::MIN && b == -1 {
                i64::MIN as u64
            } else {
                (a / b) as u64
            }
        } else if y == 0 {
            0
        } else {
            x / y
        }
    } else {
        let a = x as u32;
        let b = y as u32;
        if signed {
            let sa = a as i32;
            let sb = b as i32;
            if sb == 0 {
                0
            } else if sa == i32::MIN && sb == -1 {
                i32::MIN as u32 as u64
            } else {
                (sa / sb) as u32 as u64
            }
        } else if b == 0 {
            0
        } else {
            (a / b) as u64
        }
    }
}

/// Signed maximum of two values of the given width, returned zero-extended.
#[inline]
pub fn smax(a: u64, b: u64, is_64: bool) -> u64 {
    if is_64 {
        (a as i64).max(b as i64) as u64
    } else {
        (a as u32 as i32).max(b as u32 as i32) as u32 as u64
    }
}

/// Signed minimum of two values of the given width, returned zero-extended.
#[inline]
pub fn smin(a: u64, b: u64, is_64: bool) -> u64 {
    if is_64 {
        (a as i64).min(b as i64) as u64
    } else {
        (a as u32 as i32).min(b as u32 as i32) as u32 as u64
    }
}

/// Unsigned maximum of two values of the given width, returned zero-extended.
#[inline]
pub fn umax(a: u64, b: u64, is_64: bool) -> u64 {
    if is_64 {
        a.max(b)
    } else {
        (a as u32).max(b as u32) as u64
    }
}

/// Unsigned minimum of two values of the given width, returned zero-extended.
#[inline]
pub fn umin(a: u64, b: u64, is_64: bool) -> u64 {
    if is_64 {
        a.min(b)
    } else {
        (a as u32).min(b as u32) as u64
    }
}

/// Reinterpret the low `bits` of a lane as a signed value.
///
/// This is the SVE element interpretation used by SMAX/SMIN, SABD, SRHADD, ABS/NEG and the
/// saturating signed add. `bits` must be 8, 16, 32 or 64.
#[inline]
pub fn sve_signed(value: u64, bits: u32) -> i128 {
    match bits {
        8 => i128::from(value as u8 as i8),
        16 => i128::from(value as u16 as i16),
        32 => i128::from(value as u32 as i32),
        _ => i128::from(value as i64),
    }
}

/// Mask of the low `bits` of a lane (all ones for 64 or more).
#[inline]
pub const fn lane_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    }
}

/// SVE `SQADD`/`UQADD`: add two lanes and saturate at the element range.
///
/// SVE integer saturation is architectural `SignedSat`/`UnsignedSat`, which does **not**
/// update FPSR.QC (unlike the Advanced SIMD saturating instructions); the caller keeps FPSR
/// untouched.
#[inline]
pub fn sve_sat_add(a: u64, b: u64, bits: u32, signed: bool) -> u64 {
    if signed {
        let sum = sve_signed(a, bits) + sve_signed(b, bits);
        let min = -(1i128 << (bits - 1));
        let max = (1i128 << (bits - 1)) - 1;
        (sum.clamp(min, max) as u64) & lane_mask(bits)
    } else {
        let sum = u128::from(a & lane_mask(bits)) + u128::from(b & lane_mask(bits));
        sum.min(u128::from(lane_mask(bits))) as u64
    }
}

/// SVE `SABD`/`UABD`: absolute difference of two lanes, returned zero-extended.
#[inline]
pub fn sve_abs_diff(a: u64, b: u64, bits: u32, signed: bool) -> u64 {
    if signed {
        (sve_signed(a, bits) - sve_signed(b, bits)).unsigned_abs() as u64
    } else {
        (a & lane_mask(bits)).abs_diff(b & lane_mask(bits))
    }
}

/// SVE `SRHADD`: signed rounding halving add, `(a + b + 1) >> 1` at the element width.
#[inline]
pub fn sve_rhadd(a: u64, b: u64, bits: u32) -> u64 {
    (((sve_signed(a, bits) + sve_signed(b, bits) + 1) >> 1) as u64) & lane_mask(bits)
}

/// SVE `SHADD`/`UHADD`: halving add, `(a + b) >> 1` at the element width.
///
/// The signed form uses an arithmetic shift; both sums fit in one extra bit, so the result is
/// always representable and nothing saturates.
#[inline]
pub fn sve_hadd(a: u64, b: u64, bits: u32, signed: bool) -> u64 {
    if signed {
        (((sve_signed(a, bits) + sve_signed(b, bits)) >> 1) as u64) & lane_mask(bits)
    } else {
        ((u128::from(a & lane_mask(bits)) + u128::from(b & lane_mask(bits))) >> 1) as u64
    }
}

/// SVE `SHSUB`/`UHSUB`: halving subtract, `(a - b) >> 1`.
///
/// `SHSUB` interprets both lanes as signed and `UHSUB` as unsigned, but both form the
/// difference in one extra bit and shift it right arithmetically, so the result is the floor of
/// the exact half-difference and nothing saturates.
#[inline]
pub fn sve_hsub(a: u64, b: u64, bits: u32, signed: bool) -> u64 {
    let difference = if signed {
        sve_signed(a, bits) - sve_signed(b, bits)
    } else {
        i128::from(a & lane_mask(bits)) - i128::from(b & lane_mask(bits))
    };
    ((difference >> 1) as u64) & lane_mask(bits)
}

/// SVE `URHADD`: unsigned rounding halving add, `(a + b + 1) >> 1`.
#[inline]
pub fn sve_urhadd(a: u64, b: u64, bits: u32) -> u64 {
    let sum = u128::from(a & lane_mask(bits)) + u128::from(b & lane_mask(bits)) + 1;
    (sum >> 1) as u64
}

/// Architectural `SignedSat`: clamp a signed value into a `bits`-wide signed range.
#[inline]
pub fn sve_signed_sat(value: i128, bits: u32) -> u64 {
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    (value.clamp(min, max) as u64) & lane_mask(bits)
}

/// Architectural `UnsignedSat`: clamp a value into a `bits`-wide unsigned range.
#[inline]
pub fn sve_unsigned_sat(value: i128, bits: u32) -> u64 {
    let max = i128::from(lane_mask(bits));
    if value <= 0 {
        0
    } else if value >= max {
        lane_mask(bits)
    } else {
        value as u64
    }
}

/// SVE `SQDMULLB/T`: saturating doubling signed multiply, long.
///
/// `bits` is the *source* element width and the result is `2 * bits` wide, so the `i128`
/// intermediate covers the widest (`S`-source, `D`-destination) case. `INT_MIN * INT_MIN` is
/// the only saturation case.
#[inline]
pub fn sve_sat_dmul_long(a: u64, b: u64, bits: u32) -> u64 {
    let product = sve_signed(a, bits) * sve_signed(b, bits) * 2;
    sve_signed_sat(product, bits * 2)
}

/// SVE `SQDMLALB/T`/`SQDMLSLB/T`: saturating doubling multiply with accumulate, long.
#[inline]
pub fn sve_sat_dmul_long_acc(acc: u64, a: u64, b: u64, bits: u32, sub: bool) -> u64 {
    let wide = bits * 2;
    let product = sve_signed(a, bits) * sve_signed(b, bits) * 2;
    let accumulated = sve_signed(acc, wide);
    let value = if sub {
        accumulated - product
    } else {
        accumulated + product
    };
    sve_signed_sat(value, wide)
}

/// SVE `SQSUB`/`UQSUB`: subtract two lanes and saturate at the element range.
///
/// Like `sve_sat_add`, this is architectural `SignedSat`/`UnsignedSat` and does not touch
/// FPSR.QC.
#[inline]
pub fn sve_sat_sub(a: u64, b: u64, bits: u32, signed: bool) -> u64 {
    if signed {
        let difference = sve_signed(a, bits) - sve_signed(b, bits);
        let min = -(1i128 << (bits - 1));
        let max = (1i128 << (bits - 1)) - 1;
        (difference.clamp(min, max) as u64) & lane_mask(bits)
    } else {
        (a & lane_mask(bits))
            .saturating_sub(b & lane_mask(bits))
            .min(lane_mask(bits))
    }
}

/// SVE `SQABS`: saturating absolute value; the most negative element becomes the signed maximum.
#[inline]
pub fn sve_sat_abs(a: u64, bits: u32) -> u64 {
    let magnitude = sve_signed(a, bits).unsigned_abs();
    let max = ((1i128 << (bits - 1)) - 1) as u128;
    (magnitude.min(max) as u64) & lane_mask(bits)
}

/// SVE `SQNEG`: saturating negation; the most negative element becomes the signed maximum.
#[inline]
pub fn sve_sat_neg(a: u64, bits: u32) -> u64 {
    let value = -sve_signed(a, bits);
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    (value.clamp(min, max) as u64) & lane_mask(bits)
}

/// SVE2 `PMULLB/T`: carry-less polynomial multiply over GF(2), long.
///
/// `bits` is the source element width, so the destination element is `2 * bits` wide. The
/// product is the XOR of the shifted source for every set bit of the second operand.
#[inline]
pub fn sve_polymul(a: u64, b: u64, bits: u32) -> u64 {
    let mut result = 0u64;
    for i in 0..bits {
        if (b >> i) & 1 != 0 {
            result ^= a << i;
        }
    }
    result & lane_mask(bits * 2)
}

/// SVE `SQDMULH`/`SQRDMULH`: saturating doubling multiply returning the high half.
///
/// The operation is `SignedSat((2 * a * b [+ 2^(esize-1)]) >> esize)`. The `i128` intermediate
/// holds the full D-width product; the sole overflow is `INT_MIN * INT_MIN`, which saturates to
/// the signed maximum exactly like the architectural `SignedSat`.
#[inline]
/// `SRSHL`/`URSHL`: rounding shift left by the signed element of the second vector.
///
/// A non-negative amount shifts left and discards shifted-out bits. A negative amount is a
/// rounding right shift (add half of the shifted-out range before shifting right). The amount
/// is clamped to `bits + 1` in both directions, the same clamp the SVE shift path uses,
/// so the SVE and SME2 implementations of the operation agree.
pub fn sve_shift_rounding_left(value: u64, amount: u64, bits: u32, unsigned: bool) -> u64 {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let signed_amount = if bits == 64 {
        amount as i64 as i128
    } else {
        let shift = 64 - bits;
        i128::from(((amount << shift) as i64) >> shift)
    };
    let limit = i128::from(bits) + 1;
    let amount = signed_amount.clamp(-limit, limit);
    if amount >= 0 {
        let amount = amount as u32;
        if amount >= bits {
            0
        } else {
            (value << amount) & mask
        }
    } else {
        let amount = (-amount) as u32;
        let wide = if unsigned {
            i128::from(value & mask)
        } else if bits == 64 {
            i128::from(value as i64)
        } else {
            let shift = 64 - bits;
            i128::from(((value << shift) as i64) >> shift)
        };
        ((wide + (1i128 << (amount - 1))) >> amount) as u64 & mask
    }
}

pub fn sve_dmulh(a: u64, b: u64, bits: u32, rounding: bool) -> u64 {
    let product = sve_signed(a, bits) * sve_signed(b, bits);
    let numerator = product.checked_mul(2).and_then(|value| {
        if rounding {
            value.checked_add(1i128 << (bits - 1))
        } else {
            Some(value)
        }
    });
    let shifted = match numerator {
        Some(value) => value >> bits,
        None => 1i128 << (bits - 1),
    };
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    (shifted.clamp(min, max) as u64) & lane_mask(bits)
}

/// Reverse the bytes inside each group-byte block of a value.
#[inline]
pub fn rev_bytes(value: u64, group: u32, is_64: bool) -> u64 {
    let width = if is_64 { 64u32 } else { 32u32 };
    let mask = width_mask(is_64);
    if group == 0 || group > width {
        return value & mask;
    }
    let mut result = 0u64;
    let mut pos = 0u32;
    while pos < width {
        let mut b = 0u32;
        while b < group {
            let byte = (value >> (pos + b * 8)) & 0xff;
            result |= byte << (pos + (group - 1 - b) * 8);
            b += 1;
        }
        pos += group * 8;
    }
    result & mask
}

/// Reverse all bits of a value of the given width.
#[inline]
pub fn reverse_bits(value: u64, is_64: bool) -> u64 {
    if is_64 {
        value.reverse_bits()
    } else {
        (value as u32).reverse_bits() as u64
    }
}

/// Count leading zeros of a value of the given width.
#[inline]
pub fn count_leading_zeros(value: u64, is_64: bool) -> u64 {
    if is_64 {
        value.leading_zeros() as u64
    } else {
        (value as u32).leading_zeros() as u64
    }
}

/// CLS: number of leading bits equal to the sign bit, excluding the sign bit itself.
pub fn count_leading_sign_bits(value: u64, is_64: bool) -> u64 {
    let width = if is_64 { 64u32 } else { 32u32 };
    let leading = if is_64 {
        if value >> 63 == 0 {
            value.leading_zeros()
        } else {
            (!value).leading_zeros()
        }
    } else {
        let v = value as u32;
        if v >> 31 == 0 {
            v.leading_zeros()
        } else {
            (!v).leading_zeros()
        }
    };
    (leading as u64).saturating_sub(1).min((width - 1) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_a64::{ExtendType, ShiftType};

    #[test]
    fn sign_extend_widths() {
        assert_eq!(sign_extend(0xff, 8), u64::MAX);
        assert_eq!(sign_extend(0x7f, 8), 0x7f);
        assert_eq!(sign_extend(0x8000, 16), 0xffff_ffff_ffff_8000);
        assert_eq!(sign_extend(0x8000_0000, 32), 0xffff_ffff_8000_0000);
        assert_eq!(sign_extend(1, 0), 0);
        assert_eq!(sign_extend(0xdead_beef, 64), 0xdead_beef);
    }

    #[test]
    fn ones_and_masks() {
        assert_eq!(ones(0), 0);
        assert_eq!(ones(1), 1);
        assert_eq!(ones(32), 0xffff_ffff);
        assert_eq!(ones(64), u64::MAX);
        assert_eq!(ones(65), u64::MAX);
        assert_eq!(width_mask(true), u64::MAX);
        assert_eq!(width_mask(false), 0xffff_ffff);
    }

    #[test]
    fn add_carry_and_overflow_64() {
        let r = add_with_carry(u64::MAX, 1, false, true);
        assert_eq!(r.value, 0);
        assert!(r.carry);
        assert!(!r.overflow);

        let r = add_with_carry(i64::MAX as u64, 1, false, true);
        assert_eq!(r.value, i64::MIN as u64);
        assert!(!r.carry);
        assert!(r.overflow);

        let r = add_with_carry(u64::MAX, u64::MAX, true, true);
        assert_eq!(r.value, u64::MAX);
        assert!(r.carry);
        assert!(!r.overflow);
    }

    #[test]
    fn add_carry_32_is_width_limited() {
        let r = add_with_carry(0xffff_ffff, 1, false, false);
        assert_eq!(r.value, 0);
        assert!(r.carry);
        assert!(!r.overflow);

        let r = add_with_carry(0x8000_0000, 0x8000_0000, false, false);
        assert_eq!(r.value, 0);
        assert!(r.carry);
        assert!(r.overflow);

        let r = add_with_carry(0xffff_ffff_ffff_ffff, 1, false, false);
        assert_eq!(r.value, 0);
        assert!(r.carry);
    }

    #[test]
    fn sub_carry_is_no_borrow() {
        let r = sub_with_carry(5, 3, true);
        assert_eq!(r.value, 2);
        assert!(r.carry);
        assert!(!r.overflow);

        let r = sub_with_carry(3, 5, true);
        assert_eq!(r.value, u64::MAX - 1);
        assert!(!r.carry);
        assert!(!r.overflow);

        let r = sub_with_carry(i64::MIN as u64, 1, true);
        assert_eq!(r.value, i64::MAX as u64);
        assert!(r.carry);
        assert!(r.overflow);
    }

    #[test]
    fn nzcv_bits_architectural_positions() {
        assert_eq!(nzcv_from(1, false, false, true), 0);
        assert_eq!(nzcv_from(0, true, false, true), 0x6000_0000);
        assert_eq!(nzcv_from(1 << 63, false, true, true), 0x9000_0000);
        assert_eq!(nzcv_from(1, false, false, false), 0);
        assert_eq!(nzcv_from(0, true, false, false), 0x6000_0000);
        assert_eq!(nzcv_from(1 << 31, false, true, false), 0x9000_0000);
    }

    #[test]
    fn all_conditions() {
        // NZCV = 0
        assert!(!condition(Cond::Eq, 0));
        assert!(!condition(Cond::Cs, 0));
        // NZCV = C
        let f = 0x2000_0000;
        assert!(!condition(Cond::Eq, f));
        assert!(condition(Cond::Hi, f));
        assert!(!condition(Cond::Ls, f));
        // NZCV = N
        assert!(condition(Cond::Mi, 0x8000_0000));
        assert!(condition(Cond::Lt, 0x8000_0000));
        assert!(!condition(Cond::Ge, 0x8000_0000));
        // NZCV = N|V
        assert!(condition(Cond::Ge, 0x9000_0000));
        assert!(!condition(Cond::Lt, 0x9000_0000));
        // NZCV = N|V
        assert!(condition(Cond::Gt, 0x9000_0000));
        assert!(!condition(Cond::Le, 0x9000_0000));
        // complement pairs
        for (a, b) in [
            (Cond::Eq, Cond::Ne),
            (Cond::Cs, Cond::Cc),
            (Cond::Mi, Cond::Pl),
            (Cond::Vs, Cond::Vc),
            (Cond::Hi, Cond::Ls),
            (Cond::Ge, Cond::Lt),
            (Cond::Gt, Cond::Le),
        ] {
            for flags in 0..16u32 {
                let f = flags << 28;
                assert_eq!(condition(a, f), !condition(b, f), "{a:?}/{b:?} flags {f:x}");
            }
        }
    }

    #[test]
    fn shifts_at_width_boundaries() {
        let sh = |kind, amount| Shift { kind, amount };
        assert_eq!(shift_apply(1, sh(ShiftType::Lsl, 63), true), 1 << 63);
        assert_eq!(shift_apply(1, sh(ShiftType::Lsl, 0), false), 1);
        assert_eq!(shift_apply(0x8000_0000, sh(ShiftType::Lsr, 31), false), 1);
        assert_eq!(
            shift_apply(0x8000_0000, sh(ShiftType::Asr, 31), false),
            0xffff_ffff
        );
        assert_eq!(
            shift_apply(0x8000_0000_0000_0000, sh(ShiftType::Asr, 63), true),
            u64::MAX
        );
        assert_eq!(
            shift_apply(0x1234, sh(ShiftType::Ror, 8), true),
            0x3400_0000_0000_0012
        );
        assert_eq!(
            shift_apply(0x1234_5678, sh(ShiftType::Ror, 8), false),
            0x7812_3456
        );
        // A 32-bit shift amount is masked to five bits.
        assert_eq!(shift_apply(1, sh(ShiftType::Lsl, 32), false), 1);
    }

    #[test]
    fn extends() {
        let e = |kind, amount| Extend { kind, amount };
        assert_eq!(extend_apply(0x1ff, e(ExtendType::Uxtb, 0), true), 0xff);
        assert_eq!(extend_apply(0x1ff, e(ExtendType::Sxtb, 0), true), u64::MAX);
        assert_eq!(
            extend_apply(0xff, e(ExtendType::Sxtb, 4), true),
            0xffff_ffff_ffff_fff0
        );
        assert_eq!(
            extend_apply(0xffff_ffff, e(ExtendType::Sxtw, 0), true),
            u64::MAX
        );
        assert_eq!(
            extend_apply(0xffff_ffff, e(ExtendType::Uxtw, 0), false),
            0xffff_ffff
        );
        assert_eq!(extend_apply(0x1, e(ExtendType::Uxtx, 2), true), 4);
    }

    #[test]
    fn bitmask_examples() {
        // AND Xd, Xn, #0xffffffffffffffff.
        let (wmask, _) = decode_bit_masks(true, 1, 0x3f, 0).unwrap();
        assert_eq!(wmask, u64::MAX);
        // AND Wd, Wn, #0xff.
        let (wmask, _) = decode_bit_masks(false, 0, 0x07, 0).unwrap();
        assert_eq!(wmask, 0xff);
        // Reserved: N=0, imms=0x3f for a 32-bit operation.
        assert!(decode_bit_masks(false, 0, 0x3f, 0).is_none());
        // 0x5555555555555555 (replicated two bits).
        let (wmask, _) = decode_bit_masks(true, 0, 0x3c, 0).unwrap();
        assert_eq!(wmask, 0x5555_5555_5555_5555);
        // 0xaaaaaaaaaaaaaaaa.
        let (wmask, _) = decode_bit_masks(true, 0, 0x3c, 1).unwrap();
        assert_eq!(wmask, 0xaaaa_aaaa_aaaa_aaaa);
    }

    #[test]
    fn crc_matches_arm_results() {
        // Values captured from aarch64 code run under qemu-aarch64.
        assert_eq!(crc32(0x1234_5678, 0x9abc_def0, 4, false), 0xd7f2_cdbd);
        assert_eq!(crc32(0x1234_5678, 0x9abc_def0, 4, true), 0x796a_b9a9);
        assert_eq!(
            crc32(0x1234_5678, 0x0f1e_2d3c_4b5a_6978, 8, false),
            0x9740_a6cf
        );
        assert_eq!(
            crc32(0x1234_5678, 0x0f1e_2d3c_4b5a_6978, 8, true),
            0xf1e2_c275
        );
        assert_eq!(crc32(0, 1, 8, false), 0xccaa_009e);
    }

    #[test]
    fn bitfield_moves() {
        use rox_a64::BitfieldOp;
        // UBFX x0, x1, #8, #8  -> imms = 15, immr = 8.
        assert_eq!(
            bitfield_move(BitfieldOp::Ubfm, 0, 0x1234_5678_9abc_def0, 8, 15, true),
            0xde
        );
        // UBFIZ x0, x1, #8, #8 -> immr = 56, imms = 7.
        assert_eq!(
            bitfield_move(BitfieldOp::Ubfm, 0, 0xab, 56, 7, true),
            0xab00
        );
        // SXTB: SBFM x0, x1, #0, #7.
        assert_eq!(
            bitfield_move(BitfieldOp::Sbfm, 0, 0xff, 0, 7, true),
            u64::MAX
        );
        // SXTH.
        assert_eq!(
            bitfield_move(BitfieldOp::Sbfm, 0, 0x8000, 0, 15, true),
            0xffff_ffff_ffff_8000
        );
        // BFI: insert low 8 bits of 0xab at bit 8, preserving the rest.
        assert_eq!(
            bitfield_move(BitfieldOp::Bfm, 0xffff_0000_0000_00ff, 0xab, 56, 7, true),
            0xffff_0000_0000_abff
        );
        // BFXIL: copy x1[15:8] to the low byte of x0.
        assert_eq!(
            bitfield_move(BitfieldOp::Bfm, 0xffff_ffff_ffff_00ab, 0x1234, 8, 15, true),
            0xffff_ffff_ffff_0012
        );
        // BFXIL Wd, Wn, #4, #8: copy src[11:4] to the low byte.
        assert_eq!(
            bitfield_move(BitfieldOp::Bfm, 0xabcd, 0x1234, 4, 11, false),
            0xab23
        );
    }

    #[test]
    fn multiply_high() {
        assert_eq!(mul_high(u64::MAX, u64::MAX, false, true), u64::MAX - 1);
        assert_eq!(mul_high(u64::MAX, u64::MAX, true, true), 0);
        assert_eq!(
            mul_high(i64::MIN as u64, i64::MIN as u64, true, true),
            1 << 62
        );
        assert_eq!(
            mul_high(0xffff_ffff, 0xffff_ffff, false, false),
            0xffff_fffe
        );
        assert_eq!(mul_high(0xffff_ffff, 0xffff_ffff, true, false), 0);
    }

    #[test]
    fn multiply_long_uses_32_bit_operands() {
        // The high halves of the source registers belong to other values and must be ignored.
        assert_eq!(mul_long(0xdead_beef_ffff_ffff, 2, true), (-2i64) as u64);
        assert_eq!(
            mul_long(0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, true),
            1
        );
        assert_eq!(
            mul_long(0x0000_0000_ffff_ffff, 0xffff_ffff_0000_0002, false),
            0x0000_0001_ffff_fffe
        );
        // A negative signed product must sign-extend into the upper half; the old MADD
        // treatment zero-extended the W sources and produced 0x0000_0089_... instead.
        assert_eq!(
            mul_long(0x0000_00c4, 0xb38c_f9b1, true),
            0xffff_ffc5_77ef_2b84
        );
    }

    #[test]
    fn division_special_cases() {
        assert_eq!(divide(7, 2, true, true), 3);
        assert_eq!(divide((-7i64) as u64, 2, true, true), (-3i64) as u64);
        assert_eq!(divide(7, 0, true, true), 0);
        assert_eq!(
            divide(i64::MIN as u64, (-1i64) as u64, true, true),
            i64::MIN as u64
        );
        assert_eq!(divide(7, 0, false, false), 0);
        assert_eq!(divide(0xffff_ffff, 2, false, false), 0x7fff_ffff);
        assert_eq!(
            divide(i32::MIN as u64, (-1i32) as u64, true, false),
            i32::MIN as u32 as u64
        );
    }

    #[test]
    fn max_min_and_bit_reverse() {
        assert_eq!(smax((-1i64) as u64, 1, true), 1);
        assert_eq!(smin((-1i64) as u64, 1, true), (-1i64) as u64);
        assert_eq!(umax(1, 2, true), 2);
        assert_eq!(umin(1, 2, true), 1);
        assert_eq!(smax(0xffff_ffff, 1, false), 1);
        assert_eq!(
            rev_bytes(0x1122_3344_5566_7788, 8, true),
            0x8877_6655_4433_2211
        );
        assert_eq!(rev_bytes(0x1122_3344, 4, false), 0x4433_2211);
        assert_eq!(
            rev_bytes(0x1122_3344_5566_7788, 2, true),
            0x2211_4433_6655_8877
        );
        assert_eq!(reverse_bits(1, true), 1 << 63);
        assert_eq!(reverse_bits(1, false), 1 << 31);
        assert_eq!(count_leading_zeros(1, true), 63);
        assert_eq!(count_leading_zeros(1, false), 31);
        assert_eq!(count_leading_zeros(0, true), 64);
        assert_eq!(count_leading_sign_bits(0, true), 63);
        assert_eq!(count_leading_sign_bits(0x0123_4567_89ab_cdef, true), 6);
        assert_eq!(count_leading_sign_bits(u64::MAX, true), 63);
        assert_eq!(count_leading_sign_bits(1, false), 30);
    }

    #[test]
    fn sve_element_helpers() {
        // Signed reinterpretation at every element width.
        assert_eq!(sve_signed(0xff, 8), -1);
        assert_eq!(sve_signed(0x80, 8), -128);
        assert_eq!(sve_signed(0x8000, 16), -32768);
        assert_eq!(sve_signed(0x8000_0000, 32), -2147483648);
        assert_eq!(sve_signed(1 << 63, 64), i128::from(i64::MIN));

        // Unsigned saturation at the top, signed saturation at both ends.
        assert_eq!(sve_sat_add(0xffff_ffff, 1, 32, false), 0xffff_ffff);
        assert_eq!(sve_sat_add(0x7fff_ffff, 1, 32, true), 0x7fff_ffff);
        assert_eq!(sve_sat_add(0x8000_0000, 0xffff_ffff, 32, true), 0x8000_0000);
        assert_eq!(sve_sat_add(5, 3, 32, true), 8);

        // Absolute differences use the element width, not the host's.
        assert_eq!(
            sve_abs_diff(0x8000_0000, 0x7fff_ffff, 32, true),
            0xffff_ffff
        );
        assert_eq!(sve_abs_diff(0x8000_0000, 0x7fff_ffff, 32, false), 1);
        assert_eq!(sve_abs_diff(9, 5, 32, false), 4);

        // Rounding halving add keeps the sign.
        assert_eq!(sve_rhadd(0xffff_ffff, 0xffff_fffe, 32), 0xffff_ffff);
        assert_eq!(sve_rhadd(1, 2, 32), 2);
        assert_eq!(sve_rhadd(0x7f, 0x7f, 8), 0x7f);

        // Halving subtract: the difference is formed in one extra bit and floored.
        assert_eq!(sve_hsub(100, 0xce, 8, true), 75, "100 - (-50) halved");
        assert_eq!(sve_hsub(0, 0xff, 8, false), 0x80, "(0 - 255) >> 1 floors");
        assert_eq!(sve_hsub(0xff, 0, 8, false), 127);
        assert_eq!(sve_hsub(0x8000_0000, 0x7fff_ffff, 32, true), 0x8000_0000);
        assert_eq!(sve_hsub(0x7fff_ffff, 0x8000_0000, 32, true), 0x7fff_ffff);

        // Unsigned rounding halving add saturates nothing but never overflows.
        assert_eq!(sve_urhadd(0xff, 0xff, 8), 0xff);
        assert_eq!(sve_urhadd(1, 2, 8), 2);
        assert_eq!(sve_urhadd(0, 0, 8), 0);

        // Architectural SignedSat/UnsignedSat clamp at the element range.
        assert_eq!(sve_signed_sat(0x7fff, 16), 0x7fff);
        assert_eq!(sve_signed_sat(0x8000, 16), 0x7fff, "positive overflow");
        assert_eq!(sve_signed_sat(-0x8001, 16), 0x8000, "negative overflow");
        assert_eq!(sve_unsigned_sat(-1, 8), 0);
        assert_eq!(sve_unsigned_sat(0x100, 8), 0xff);
        assert_eq!(sve_unsigned_sat(0x7f, 8), 0x7f);

        // Doubling multiply, long: the saturated result is twice the source width.
        assert_eq!(sve_sat_dmul_long(2, 3, 8), 12);
        assert_eq!(sve_sat_dmul_long(0x80, 0x80, 8), 0x7fff, "INT_MIN squared");
        assert_eq!(sve_sat_dmul_long(0x8000_0000, 2, 32), 0xffff_fffe_0000_0000);
        assert_eq!(
            sve_sat_dmul_long_acc(0xaaaa, 2, 3, 8, false),
            0xaab6,
            "-21846 + 12"
        );
        assert_eq!(
            sve_sat_dmul_long_acc(0xaaaa, 2, 3, 8, true),
            0xaa9e,
            "-21846 - 12"
        );

        // Halving adds: signed uses an arithmetic shift, unsigned a logical one.
        assert_eq!(sve_hadd(0xffff_ffff, 0, 32, true), 0xffff_ffff);
        assert_eq!(sve_hadd(0x7fff_ffff, 0x7fff_ffff, 32, true), 0x7fff_ffff);
        assert_eq!(sve_hadd(0x8000_0000, 0, 32, true), 0xc000_0000);
        assert_eq!(sve_hadd(0xffff_ffff, 1, 32, false), 0x8000_0000);
        assert_eq!(sve_hadd(0xff, 0x01, 8, false), 0x80);

        // Saturating subtract at both signed ends and the unsigned floor.
        assert_eq!(sve_sat_sub(0x8000_0000, 1, 32, true), 0x8000_0000);
        assert_eq!(sve_sat_sub(0x7fff_ffff, 0xffff_ffff, 32, true), 0x7fff_ffff);
        assert_eq!(sve_sat_sub(5, 3, 32, true), 2);
        assert_eq!(sve_sat_sub(0, 1, 32, false), 0);
        assert_eq!(sve_sat_sub(0xffff_ffff, 0xffff_fffe, 32, false), 1);

        // Saturating unary forms clamp the most negative element to the signed maximum.
        assert_eq!(sve_sat_abs(0x8000_0000, 32), 0x7fff_ffff);
        assert_eq!(sve_sat_abs(0xffff_ffff, 32), 1);
        assert_eq!(sve_sat_abs(0x80, 8), 0x7f);
        assert_eq!(sve_sat_neg(0x8000_0000, 32), 0x7fff_ffff);
        assert_eq!(sve_sat_neg(0xffff_ffff, 32), 1);
        assert_eq!(sve_sat_neg(5, 32), 0xffff_fffb);

        // Saturating doubling multiply high, with and without rounding.
        assert_eq!(sve_dmulh(0x7f, 0x7f, 8, false), 0x7e);
        assert_eq!(sve_dmulh(0x7f, 0x7f, 8, true), 0x7e);
        assert_eq!(sve_dmulh(0x80, 0x80, 8, false), 0x7f);
        assert_eq!(sve_dmulh(0x80, 0x80, 8, true), 0x7f);
        assert_eq!(sve_dmulh(0xff, 0x7f, 8, false), 0xff);
        assert_eq!(sve_dmulh(0xff, 0x7f, 8, true), 0xff);
        assert_eq!(sve_dmulh(1, 0x7f, 8, true), 1);
        assert_eq!(sve_dmulh(1, 1, 8, true), 0);
        assert_eq!(
            sve_dmulh(0x8000_0000_0000_0000, 0x8000_0000_0000_0000, 64, false),
            0x7fff_ffff_ffff_ffff
        );
        assert_eq!(
            sve_dmulh(0x8000_0000_0000_0000, 0x8000_0000_0000_0000, 64, true),
            0x7fff_ffff_ffff_ffff
        );
        assert_eq!(sve_dmulh(0x8000_0000_0000_0000, 1, 64, false), u64::MAX);
        assert_eq!(
            sve_dmulh(0x7fff_ffff_ffff_ffff, 0x7fff_ffff_ffff_ffff, 64, false),
            0x7fff_ffff_ffff_fffe
        );
        assert_eq!(
            sve_dmulh(0x7fff_ffff_ffff_ffff, 0x7fff_ffff_ffff_ffff, 64, true),
            0x7fff_ffff_ffff_fffe
        );
    }
}
