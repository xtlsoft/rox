//! Arm reciprocal and reciprocal-square-root estimates (FRECPE / FRSQRTE).
//!
//! These follow the AArch64 shared pseudocode (FPRecipEstimate, FPRSqrtEstimate and their
//! RecipEstimate / RecipSqrtEstimate helpers) exactly, including the 8-bit table arithmetic, the
//! exponent fix-ups for tiny results and the overflow-to-infinity rules. They are estimates, not
//! correctly rounded operations: the relative error is at most 2^-9 or so, which is what the
//! architecture promises.

use crate::flags::{FpEnv, FpFlags, RoundingMode};
use crate::format::{Format, Kind, flush_input, nan_result1, unpack};

/// RecipEstimate: reciprocal of a 9-bit fixed-point value in [0.5, 1.0), as 9 bits in [1.0, 2.0).
///
/// The arithmetic is written exactly as the pseudocode states it, including (b+1) DIVRM 2.
#[allow(clippy::manual_div_ceil)]
fn recip_estimate(scaled: u32) -> u32 {
    let a = scaled * 2 + 1;
    let b = (1u32 << 19) / a;
    (b + 1) / 2
}

/// RecipSqrtEstimate: reciprocal square root of a 9-bit fixed-point value in [0.25, 1.0).
#[allow(clippy::manual_div_ceil)]
fn recip_sqrt_estimate(scaled: u32) -> u32 {
    let mut a = scaled;
    if a < 256 {
        a = a * 2 + 1;
    } else {
        a = (a >> 1) << 1;
        a = (a + 1) * 2;
    }
    let mut b = 512u32;
    while (a as u64) * ((b + 1) as u64) * ((b + 1) as u64) < (1u64 << 28) {
        b += 1;
    }
    (b + 1) / 2
}

/// The largest finite value of the format with the requested sign.
fn max_normal(f: Format, neg: bool) -> u64 {
    f.pack(neg, f.exp_mask() - 1, f.frac_mask())
}

/// FPRecipEstimate: FRECPE.
pub(crate) fn recip_estimate_bits(a_bits: u64, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);

    if ua.is_nan() {
        let (bits, extra) = nan_result1(&ua, f, env);
        return (bits, flags.union(extra));
    }
    if ua.kind == Kind::Inf {
        return (f.zero(ua.neg), flags);
    }
    if ua.kind == Kind::Zero {
        return (f.pack(ua.neg, f.exp_mask(), 0), flags.union(FpFlags::DZC));
    }
    // |value| < 2^-128 (binary32) or 2^-1024 (binary64): the result overflows.
    let tiny_bound = if f.frac_bits == 23 { -128 } else { -1024 };
    if ua.exp < tiny_bound {
        let to_inf = match env.rm {
            RoundingMode::NearestEven => true,
            RoundingMode::TowardPositive => !ua.neg,
            RoundingMode::TowardNegative => ua.neg,
            RoundingMode::TowardZero | RoundingMode::Odd => false,
        };
        let bits = if to_inf {
            f.pack(ua.neg, f.exp_mask(), 0)
        } else {
            max_normal(f, ua.neg)
        };
        return (bits, flags.union(FpFlags::OFC).union(FpFlags::IXC));
    }
    // With flush-to-zero, a reciprocal that would be subnormal is flushed.
    let large_bound = if f.frac_bits == 23 { 126 } else { 1022 };
    if env.fz && ua.exp >= large_bound {
        return (f.zero(ua.neg), flags.union(FpFlags::UFC));
    }

    // Work from the raw encoding, as the pseudocode does.
    let mut fraction = (a_bits & f.frac_mask()) << (52 - f.frac_bits);
    let mut exp = ((a_bits >> f.frac_bits) & f.exp_mask()) as i32;
    if exp == 0 {
        if fraction & (1u64 << 51) == 0 {
            exp = -1;
            fraction = (fraction << 2) & ((1u64 << 52) - 1);
        } else {
            fraction = (fraction << 1) & ((1u64 << 52) - 1);
        }
    }

    let scaled = (256 + (fraction >> 44)) as u32;
    let estimate = recip_estimate(scaled);
    let mut result_exp = if f.frac_bits == 23 {
        253 - exp
    } else {
        2045 - exp
    };
    let mut frac_out = ((estimate & 0xFF) as u64) << 44;
    if result_exp == 0 {
        frac_out = (1u64 << 51) | (frac_out >> 1);
    } else if result_exp == -1 {
        frac_out = (1u64 << 50) | (frac_out >> 2);
        result_exp = 0;
    }
    let frac_field = frac_out >> (52 - f.frac_bits);
    (
        f.pack(ua.neg, result_exp as u64 & f.exp_mask(), frac_field),
        flags,
    )
}

/// FPRSqrtEstimate: FRSQRTE.
pub(crate) fn rsqrt_estimate_bits(a_bits: u64, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);

    if ua.is_nan() {
        let (bits, extra) = nan_result1(&ua, f, env);
        return (bits, flags.union(extra));
    }
    if ua.kind == Kind::Zero {
        return (f.pack(ua.neg, f.exp_mask(), 0), flags.union(FpFlags::DZC));
    }
    if ua.neg {
        return (f.default_nan(), flags.union(FpFlags::IOC));
    }
    if ua.kind == Kind::Inf {
        return (f.zero(false), flags);
    }

    // Normalise a subnormal operand: shift the fraction until bit 51 is set, tracking the
    // decrements of the (biased) exponent, then shift once more as the pseudocode does.
    let mut fraction = (a_bits & f.frac_mask()) << (52 - f.frac_bits);
    let mut exp = ((a_bits >> f.frac_bits) & f.exp_mask()) as i32;
    if exp == 0 {
        let mut steps = 0;
        while fraction & (1u64 << 51) == 0 && steps < 51 {
            fraction = (fraction << 1) & ((1u64 << 52) - 1);
            exp -= 1;
            steps += 1;
        }
        fraction = (fraction << 1) & ((1u64 << 52) - 1);
    }

    let scaled = if exp & 1 == 0 {
        (256 + (fraction >> 44)) as u32
    } else {
        (128 + (fraction >> 45)) as u32
    };
    let estimate = recip_sqrt_estimate(scaled);
    let result_exp = if f.frac_bits == 23 {
        (380 - exp).div_euclid(2)
    } else {
        (3068 - exp).div_euclid(2)
    };
    let frac_out = ((estimate & 0xFF) as u64) << 44;
    let frac_field = frac_out >> (52 - f.frac_bits);
    (
        f.pack(false, result_exp as u64 & f.exp_mask(), frac_field),
        flags,
    )
}
