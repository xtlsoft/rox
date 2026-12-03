//! Addition, subtraction, multiplication, division, square root and fused multiply-add.
//!
//! All arithmetic is exact integer arithmetic on the normalised representation from
//! crate::format: value = sig * 2^(exp - 63), with sig's most significant bit at bit 63.
//! Add/sub/fma use a 128-bit window whose least significant bit holds a sticky flag; a shifted
//! operand is truncated and the dropped bits become that sticky flag, which models the exact
//! result as "computed value + a positive residual below bit 0". round_pack then rounds once, so
//! every operation is correctly rounded with a single rounding error.

use core::cmp::Ordering;

use crate::flags::{FpEnv, FpFlags, RoundingMode};
use crate::format::{
    Format, Fp, default_nan, flush_input, nan_result1, nan_result2, nan_result3, round_pack, unpack,
};

/// Shift a 128-bit significand right, reporting whether any nonzero bit was dropped.
fn shift_right_trunc(sig: u128, d: u32) -> (u128, bool) {
    if d == 0 {
        (sig, false)
    } else if d >= 128 {
        (0, sig != 0)
    } else {
        (sig >> d, (sig & ((1u128 << d) - 1)) != 0)
    }
}

/// Shift a 128-bit significand right with a jam bit: the dropped bits are ORed into bit 0, so the
/// shifted value is strictly larger than the exact one (and at most one unit larger).
fn shift_right_jam(sig: u128, d: u32) -> (u128, bool) {
    let (mut q, dropped) = shift_right_trunc(sig, d);
    if dropped {
        q |= 1;
    }
    (q, dropped)
}

/// Compress a normalised 128-bit significand to a 64-bit one plus sticky information.
fn narrow(q: u128, sticky: bool) -> (u64, bool) {
    debug_assert!(
        (q >> 127) == 1,
        "narrow needs a normalised 128-bit significand"
    );
    let hi = (q >> 64) as u64;
    let lo = q as u64;
    (hi, sticky || lo != 0)
}

/// Compare the magnitudes of two finite nonzero values exactly.
fn mag_cmp(a: &Fp, b: &Fp) -> Ordering {
    a.exp.cmp(&b.exp).then(a.sig.cmp(&b.sig))
}

/// Named constants for the three signless kinds, used by the special-case ladders.
fn infinity(f: Format, neg: bool) -> u64 {
    f.pack(neg, f.exp_mask(), 0)
}

/// Floating-point addition, correctly rounded in the given environment.
pub(crate) fn add_bits(a_bits: u64, b_bits: u64, f: Format, env: FpEnv) -> (u64, FpFlags) {
    add_sub_bits(a_bits, b_bits, f, env, false)
}

/// Floating-point subtraction, correctly rounded in the given environment.
///
/// Subtraction is addition with the second operand's sign flipped, except that NaN operands keep
/// their original sign in the result (the architecture propagates the NaN as it is).
pub(crate) fn sub_bits(a_bits: u64, b_bits: u64, f: Format, env: FpEnv) -> (u64, FpFlags) {
    add_sub_bits(a_bits, b_bits, f, env, true)
}

fn add_sub_bits(a_bits: u64, b_bits: u64, f: Format, env: FpEnv, negate_b: bool) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let mut b_bits = flush_input(b_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);
    let mut ub = unpack(b_bits, f);

    if ua.is_nan() || ub.is_nan() {
        let (bits, extra) = nan_result2(&ua, &ub, f, env);
        return (bits, flags.union(extra));
    }
    if negate_b {
        b_bits = f.negate(b_bits);
        ub.neg = !ub.neg;
    }
    if ua.is_inf() || ub.is_inf() {
        if ua.is_inf() && ub.is_inf() && ua.neg != ub.neg {
            return (default_nan(f), flags.union(FpFlags::IOC));
        }
        let neg = if ua.is_inf() { ua.neg } else { ub.neg };
        return (infinity(f, neg), flags);
    }
    if ua.is_zero() && ub.is_zero() {
        // x + x keeps the sign of x; opposite-signed zeros give +0 except toward -inf.
        let neg = if ua.neg == ub.neg {
            ua.neg
        } else {
            env.rm == RoundingMode::TowardNegative
        };
        return (f.zero(neg), flags);
    }
    if ua.is_zero() {
        return (b_bits, flags);
    }
    if ub.is_zero() {
        return (a_bits, flags);
    }

    if ua.neg == ub.neg {
        // Add magnitudes: truncate the smaller operand and keep its dropped bits as sticky.
        let (big, small) = if ua.exp >= ub.exp { (ua, ub) } else { (ub, ua) };
        let d = (big.exp - small.exp) as u32;
        let a_wide = (big.sig as u128) << 64;
        let s_wide = (small.sig as u128) << 64;
        let (sw, dropped) = shift_right_trunc(s_wide, d);
        let (sum, carry) = a_wide.overflowing_add(sw);
        let (e, q, st) = if carry {
            // A carry out of bit 127: the true sum is 2^128 + sum, so the normalised
            // significand is 2^127 | (sum >> 1) and the shifted-out bit becomes sticky.
            let st = dropped || (sum & 1 != 0);
            (big.exp + 1, (1u128 << 127) | (sum >> 1), st)
        } else {
            (big.exp, sum, dropped)
        };
        let (hi, st2) = narrow(q, st);
        round_pack(f, big.neg, e, hi, st2, env)
    } else {
        // Subtract magnitudes: jam the smaller operand so the computed difference is strictly
        // below the exact one, then normalise.
        let (big, small) = match mag_cmp(&ua, &ub) {
            Ordering::Greater => (ua, ub),
            Ordering::Less => (ub, ua),
            Ordering::Equal => {
                let neg = env.rm == RoundingMode::TowardNegative;
                return (f.zero(neg), flags);
            }
        };
        let d = (big.exp - small.exp) as u32;
        let a_wide = (big.sig as u128) << 64;
        let s_wide = (small.sig as u128) << 64;
        let (sw, dropped) = shift_right_jam(s_wide, d);
        let diff = a_wide - sw;
        debug_assert!(diff != 0, "equal magnitudes must have been handled above");
        let lz = diff.leading_zeros();
        let (q, e) = if lz != 0 {
            (diff << lz, big.exp - lz as i32)
        } else {
            (diff, big.exp)
        };
        let (hi, st) = narrow(q, dropped);
        round_pack(f, big.neg, e, hi, st, env)
    }
}

/// Floating-point multiplication, correctly rounded in the given environment.
pub(crate) fn mul_bits(a_bits: u64, b_bits: u64, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let b_bits = flush_input(b_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);
    let ub = unpack(b_bits, f);

    if ua.is_nan() || ub.is_nan() {
        let (bits, extra) = nan_result2(&ua, &ub, f, env);
        return (bits, flags.union(extra));
    }
    let sign = ua.neg ^ ub.neg;
    if (ua.is_inf() && ub.is_zero()) || (ua.is_zero() && ub.is_inf()) {
        return (default_nan(f), flags.union(FpFlags::IOC));
    }
    if ua.is_inf() || ub.is_inf() {
        return (infinity(f, sign), flags);
    }
    if ua.is_zero() || ub.is_zero() {
        return (f.zero(sign), flags);
    }

    let product = (ua.sig as u128) * (ub.sig as u128);
    let mut e = ua.exp + ub.exp + 1;
    let mut q = product;
    if q >> 127 == 0 {
        q <<= 1;
        e -= 1;
    }
    let (hi, st) = narrow(q, false);
    round_pack(f, sign, e, hi, st, env)
}

/// Floating-point division, correctly rounded in the given environment.
pub(crate) fn div_bits(a_bits: u64, b_bits: u64, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let b_bits = flush_input(b_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);
    let ub = unpack(b_bits, f);

    if ua.is_nan() || ub.is_nan() {
        let (bits, extra) = nan_result2(&ua, &ub, f, env);
        return (bits, flags.union(extra));
    }
    let sign = ua.neg ^ ub.neg;
    if ua.is_inf() && ub.is_inf() {
        return (default_nan(f), flags.union(FpFlags::IOC));
    }
    if ub.is_inf() {
        return (f.zero(sign), flags);
    }
    if ua.is_inf() {
        return (infinity(f, sign), flags);
    }
    if ub.is_zero() {
        if ua.is_zero() {
            return (default_nan(f), flags.union(FpFlags::IOC));
        }
        return (infinity(f, sign), flags.union(FpFlags::DZC));
    }
    if ua.is_zero() {
        return (f.zero(sign), flags);
    }

    // Quotient scaled to 64 significant bits; the remainder supplies the sticky bit.
    let num = (ua.sig as u128) << 63;
    let den = ub.sig as u128;
    let mut q = num / den;
    let rem = num % den;
    let mut e = ua.exp - ub.exp;
    if q >> 63 == 0 {
        q <<= 1;
        e -= 1;
    }
    round_pack(f, sign, e, q as u64, rem != 0, env)
}

/// Integer square root of a 128-bit value: returns (floor(sqrt(n)), n is not a perfect square).
fn isqrt_u128(n: u128) -> (u128, bool) {
    let root = n.isqrt();
    // root <= 2^64 - 1, so the square cannot overflow a u128.
    (root, root * root != n)
}

/// Floating-point square root, correctly rounded in the given environment.
pub(crate) fn sqrt_bits(a_bits: u64, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);

    if ua.is_nan() {
        let (bits, extra) = nan_result1(&ua, f, env);
        return (bits, flags.union(extra));
    }
    if ua.is_zero() {
        return (a_bits, flags);
    }
    if ua.neg {
        return (default_nan(f), flags.union(FpFlags::IOC));
    }
    if ua.is_inf() {
        return (a_bits, flags);
    }

    // Scale so the radicand is an integer and its square root is a normalised 64-bit value.
    let e = ua.exp;
    let (radicand, root_exp) = if e & 1 != 0 {
        ((ua.sig as u128) << 64, 63 + (e - 127) / 2)
    } else {
        ((ua.sig as u128) << 63, 63 + (e - 126) / 2)
    };
    let (root, inexact) = isqrt_u128(radicand);
    round_pack(f, false, root_exp, root as u64, inexact, env)
}

/// The exact 106-bit (or 48-bit) product of two finite nonzero values, normalised to bit 127.
fn product_wide(ua: &Fp, ub: &Fp) -> (i32, u128) {
    let p = (ua.sig as u128) * (ub.sig as u128);
    let mut e = ua.exp + ub.exp + 1;
    let mut q = p;
    if q >> 127 == 0 {
        q <<= 1;
        e -= 1;
    }
    (e, q)
}

/// Fused multiply-add: round(a * b + c) with a single rounding error.
pub(crate) fn fma_bits(
    a_bits: u64,
    b_bits: u64,
    c_bits: u64,
    f: Format,
    env: FpEnv,
) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let b_bits = flush_input(b_bits, f, env, &mut flags);
    let c_bits = flush_input(c_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);
    let ub = unpack(b_bits, f);
    let uc = unpack(c_bits, f);

    let sign = ua.neg ^ ub.neg;
    let prod_inf = ua.is_inf() || ub.is_inf();
    let prod_zero = ua.is_zero() || ub.is_zero();

    if ua.is_nan() || ub.is_nan() || uc.is_nan() {
        // An infinity times a zero with a quiet NaN addend is the one fused case that returns
        // the default NaN instead of propagating the addend (FPProcessNaNs3).
        if prod_inf && prod_zero && uc.kind == crate::format::Kind::QNan {
            return (default_nan(f), flags.union(FpFlags::IOC));
        }
        let (bits, extra) = nan_result3(&ua, &ub, &uc, f, env);
        return (bits, flags.union(extra));
    }
    if prod_inf && prod_zero {
        return (default_nan(f), flags.union(FpFlags::IOC));
    }
    if prod_inf {
        if uc.is_inf() && uc.neg != sign {
            return (default_nan(f), flags.union(FpFlags::IOC));
        }
        return (infinity(f, sign), flags);
    }
    if prod_zero {
        if uc.is_inf() {
            return (infinity(f, uc.neg), flags);
        }
        if uc.is_zero() {
            // Both product and addend are zero. Same-sign zeros keep that sign; opposite-sign
            // zeros produce -0 only under round-toward-negative (Arm FPMulAdd exact-zero rule).
            let neg = if sign == uc.neg {
                sign
            } else {
                env.rm == RoundingMode::TowardNegative
            };
            return (f.zero(neg), flags);
        }
        return (c_bits, flags);
    }
    if uc.is_inf() {
        return (infinity(f, uc.neg), flags);
    }
    if uc.is_zero() {
        let (e, q) = product_wide(&ua, &ub);
        let (hi, st) = narrow(q, false);
        let (bits, extra) = round_pack(f, sign, e, hi, st, env);
        // The input flush runs before rounding, so its IDC must survive into the result flags.
        return (bits, extra.union(flags));
    }

    // Align the product and the addend in a 128-bit window. The operand with the smaller
    // exponent is shifted right; for subtraction it is jammed so the computed difference is
    // strictly below the exact one.
    let (e_p, p_sig) = product_wide(&ua, &ub);
    let e_c = uc.exp;
    let c_sig = (uc.sig as u128) << 64;
    let adding = sign == uc.neg;

    let (mut e, big, small, sign_z, inexact) = if e_p >= e_c {
        let d = (e_p - e_c) as u32;
        if !adding && e_p == e_c && c_sig > p_sig {
            // Same exponent, and the addend is the larger magnitude.
            (e_p, c_sig, p_sig, uc.neg, false)
        } else {
            let (shifted, dropped) = if adding {
                shift_right_trunc(c_sig, d)
            } else {
                shift_right_jam(c_sig, d)
            };
            (e_p, p_sig, shifted, sign, dropped)
        }
    } else {
        let d = (e_c - e_p) as u32;
        let (shifted, dropped) = if adding {
            shift_right_trunc(p_sig, d)
        } else {
            shift_right_jam(p_sig, d)
        };
        (e_c, c_sig, shifted, uc.neg, dropped)
    };

    if adding {
        let (sum, carry) = big.overflowing_add(small);
        let (q, st) = if carry {
            e += 1;
            let st = inexact || (sum & 1 != 0);
            ((1u128 << 127) | (sum >> 1), st)
        } else {
            (sum, inexact)
        };
        let (hi, st2) = narrow(q, st);
        let (bits, extra) = round_pack(f, sign_z, e, hi, st2, env);
        (bits, extra.union(flags))
    } else {
        let mut diff = big - small;
        if diff == 0 {
            if inexact {
                // Unreachable by construction: a jammed operand is far below the other, so the
                // aligned magnitudes cannot be equal. Report a conservative underflow instead of
                // returning a silently wrong sign.
                return (
                    f.zero(env.rm == RoundingMode::TowardNegative),
                    flags.union(FpFlags::UFC).union(FpFlags::IXC),
                );
            }
            let neg = env.rm == RoundingMode::TowardNegative;
            return (f.zero(neg), flags);
        }
        let lz = diff.leading_zeros();
        if lz != 0 {
            diff <<= lz;
            e -= lz as i32;
        }
        let (hi, st) = narrow(diff, inexact);
        let (bits, extra) = round_pack(f, sign_z, e, hi, st, env);
        (bits, extra.union(flags))
    }
}
