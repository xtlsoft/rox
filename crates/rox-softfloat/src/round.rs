//! Round-to-integral (FRINT family) and floating-point-to-integer conversion.
//!
//! Semantics follow the AArch64 shared pseudocode: FPRoundInt for FRINTN/P/M/Z/A/X/I and
//! FPToFixed (with zero fractional bits) for FCVT{N,P,M,A}{S,U}. In particular:
//!
//! - FRINTN/P/M/Z/A do not raise Inexact; FRINTX and FRINTI do when the input is not an integer.
//! - FP-to-integer saturation raises Invalid Operation and suppresses Inexact; otherwise an
//!   inexact conversion raises Inexact.
//! - NaN converts to zero with Invalid Operation; infinity saturates with Invalid Operation.

use crate::flags::{FpEnv, FpFlags, IntRound};
use crate::format::{
    Format, Kind, flush_input, nan_result1, round_pack, round_up_int, split_round, unpack,
};

/// Round a floating-point value to an integral value, keeping the format.
///
/// exact selects FRINTX/FRINTI behaviour (raise Inexact when the input has a fractional part).
pub(crate) fn round_integral_bits(
    a_bits: u64,
    f: Format,
    mode: IntRound,
    exact: bool,
    env: FpEnv,
) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);

    match ua.kind {
        Kind::QNan | Kind::SNan => {
            let (bits, extra) = nan_result1(&ua, f, env);
            return (bits, flags.union(extra));
        }
        Kind::Inf | Kind::Zero => return (a_bits, flags),
        Kind::Finite => {}
    }

    // Values whose least significant bit is already at least 1.0 are integral.
    if ua.exp >= f.frac_bits as i32 {
        return (a_bits, flags);
    }

    let shift = (63 - ua.exp) as u32;
    let (keep, guard, rest, inexact) = split_round(ua.sig, shift, false);
    let up = round_up_int(mode, ua.neg, guard, rest, keep);
    let m = keep + up as u64;
    if inexact && exact {
        flags = flags.union(FpFlags::IXC);
    }
    if m == 0 {
        return (f.zero(ua.neg), flags);
    }
    let msb = 63 - m.leading_zeros();
    let sig = m << (63 - msb);
    let (bits, extra) = round_pack(f, ua.neg, msb as i32, sig, false, env);
    (bits, flags.union(extra))
}

/// Convert to an integer with saturation, returning the value in an i128 plus flags.
///
/// min and max are the inclusive representable range of the target integer type. On NaN the
/// result is zero with Invalid Operation; on out-of-range or unrepresentable values the result
/// saturates and Invalid Operation is raised (Inexact is then suppressed).
pub(crate) fn to_int_bits(
    a_bits: u64,
    f: Format,
    mode: IntRound,
    env: FpEnv,
    min: i128,
    max: i128,
) -> (i128, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, f, env, &mut flags);
    let ua = unpack(a_bits, f);

    if ua.is_nan() {
        return (0, flags.union(FpFlags::IOC));
    }
    if ua.kind == Kind::Inf {
        let sat = if ua.neg { min } else { max };
        return (sat, flags.union(FpFlags::IOC));
    }
    if ua.kind == Kind::Zero {
        return (0, flags);
    }

    let e = ua.exp;
    if e >= 64 {
        // Magnitude is at least 2^64: out of range for every target type.
        let sat = if ua.neg { min } else { max };
        return (sat, flags.union(FpFlags::IOC));
    }

    let shift = (63 - e) as u32;
    let (keep, guard, rest, inexact) = split_round(ua.sig, shift, false);
    let up = round_up_int(mode, ua.neg, guard, rest, keep);
    let magnitude = keep as u128 + up as u128;
    let value = if ua.neg {
        -(magnitude as i128)
    } else {
        magnitude as i128
    };
    if value < min || value > max {
        let sat = if ua.neg { min } else { max };
        return (sat, flags.union(FpFlags::IOC));
    }
    if inexact {
        flags = flags.union(FpFlags::IXC);
    }
    (value, flags)
}
