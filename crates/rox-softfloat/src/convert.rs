//! Conversions between formats and between integers and floating point.

use crate::flags::{FpEnv, FpFlags};
use crate::format::{Format, Kind, flush_input, round_pack, unpack};

/// Integer-to-float conversion of a magnitude, one rounding.
pub(crate) fn from_int_bits(mag: u64, neg: bool, f: Format, env: FpEnv) -> (u64, FpFlags) {
    if mag == 0 {
        return (f.zero(false), FpFlags::empty());
    }
    let msb = 63 - mag.leading_zeros();
    let sig = mag << (63 - msb);
    round_pack(f, neg, msb as i32, sig, false, env)
}

/// Encode a NaN of format src as a NaN of format dst, preserving the sign and the payload and
/// forcing the quiet bit (the source quiet bit is not part of the payload).
fn convert_nan_bits(a_bits: u64, src: Format, dst: Format) -> u64 {
    let neg = a_bits & src.sign_mask() != 0;
    let payload = a_bits & src.frac_mask() & !src.quiet_bit();
    let payload = if dst.frac_bits >= src.frac_bits {
        payload << (dst.frac_bits - src.frac_bits)
    } else {
        payload >> (src.frac_bits - dst.frac_bits)
    };
    dst.pack(neg, dst.exp_mask(), payload | dst.quiet_bit())
}

/// FCVT-style conversion between two IEEE formats.
///
/// Widening is exact; narrowing is correctly rounded, including overflow to infinity and
/// underflow to zero with FPCR.FZ. FPCR.FZ also flushes a subnormal source value.
pub(crate) fn convert_bits(a_bits: u64, src: Format, dst: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    let a_bits = flush_input(a_bits, src, env, &mut flags);
    let ua = unpack(a_bits, src);
    match ua.kind {
        Kind::QNan | Kind::SNan => {
            if ua.kind == Kind::SNan {
                flags = flags.union(FpFlags::IOC);
            }
            let bits = if env.dn {
                dst.default_nan()
            } else {
                convert_nan_bits(a_bits, src, dst)
            };
            (bits, flags)
        }
        Kind::Inf => (dst.pack(ua.neg, dst.exp_mask(), 0), flags),
        Kind::Zero => (dst.zero(ua.neg), flags),
        Kind::Finite => round_pack(dst, ua.neg, ua.exp, ua.sig, false, env),
    }
}
