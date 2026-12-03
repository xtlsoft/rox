//! Format description, unpack/pack and the shared rounding core.
//!
//! Every finite value is normalised into an (exponent, significand) pair so that
//! value = sig * 2^(exp - 63) with the significand's most significant bit at bit 63. That
//! representation is format independent: binary16 significands have 53, binary32 40 and
//! binary64 zero trailing zero bits, so the shared add/sub/fma path has enough guard bits for a
//! single correctly rounded result in every format.

use crate::flags::{FpEnv, FpFlags, IntRound, RoundingMode};

/// Description of an IEEE-754 binary interchange format.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Format {
    /// Number of exponent bits (5 for binary16, 8 for binary32, 11 for binary64).
    pub exp_bits: u32,
    /// Number of stored fraction bits (10 for binary16, 23 for binary32, 52 for binary64).
    pub frac_bits: u32,
}

impl Format {
    /// IEEE-754 binary16 (Arm half precision).
    pub const F16: Format = Format {
        exp_bits: 5,
        frac_bits: 10,
    };
    /// BFloat16: the top half of a binary32 (8 exponent bits, 7 fraction bits, same bias).
    /// It is not an IEEE storage format in its own right, but BFCVT/BFCVTNT round to it and
    /// the shared core handles it exactly like any other interchange format.
    pub const BF16: Format = Format {
        exp_bits: 8,
        frac_bits: 7,
    };
    /// IEEE-754 binary32.
    pub const F32: Format = Format {
        exp_bits: 8,
        frac_bits: 23,
    };
    /// IEEE-754 binary64.
    pub const F64: Format = Format {
        exp_bits: 11,
        frac_bits: 52,
    };

    /// Total number of bits in the encoding (16, 32 or 64).
    pub const fn width(self) -> u32 {
        1 + self.exp_bits + self.frac_bits
    }

    /// Mask of the sign bit.
    pub const fn sign_mask(self) -> u64 {
        1u64 << (self.width() - 1)
    }

    /// Mask of the stored fraction field.
    pub const fn frac_mask(self) -> u64 {
        (1u64 << self.frac_bits) - 1
    }

    /// Mask of the exponent field.
    pub const fn exp_mask(self) -> u64 {
        (1u64 << self.exp_bits) - 1
    }

    /// Exponent bias (15 / 127 / 1023).
    pub const fn bias(self) -> i32 {
        (1i32 << (self.exp_bits - 1)) - 1
    }

    /// Unbiased exponent of the smallest normal value (1 - bias).
    pub const fn min_exp(self) -> i32 {
        1 - self.bias()
    }

    /// Unbiased exponent of the largest finite value (bias).
    pub const fn max_exp(self) -> i32 {
        self.bias()
    }

    /// Number of significand bits including the hidden bit (11 / 24 / 53).
    pub const fn sig_bits(self) -> u32 {
        self.frac_bits + 1
    }

    /// The quiet bit of the fraction field.
    pub const fn quiet_bit(self) -> u64 {
        1u64 << (self.frac_bits - 1)
    }

    /// The positive default NaN (0x7e00 / 0x7fc00000 / 0x7ff8000000000000).
    pub const fn default_nan(self) -> u64 {
        (self.exp_mask() << self.frac_bits) | self.quiet_bit()
    }

    /// Positive infinity.
    pub const fn infinity(self) -> u64 {
        self.exp_mask() << self.frac_bits
    }

    /// Zero with the requested sign.
    pub const fn zero(self, neg: bool) -> u64 {
        if neg { self.sign_mask() } else { 0 }
    }

    /// Flip the sign bit.
    pub const fn negate(self, bits: u64) -> u64 {
        bits ^ self.sign_mask()
    }

    /// Clear the sign bit.
    pub const fn magnitude(self, bits: u64) -> u64 {
        bits & !self.sign_mask()
    }

    /// Assemble an encoding from its fields.
    pub const fn pack(self, neg: bool, exp_field: u64, frac: u64) -> u64 {
        (if neg { self.sign_mask() } else { 0 })
            | ((exp_field & self.exp_mask()) << self.frac_bits)
            | (frac & self.frac_mask())
    }

    /// True when the encoding is a subnormal (exponent field zero, fraction nonzero).
    pub const fn is_subnormal_bits(self, bits: u64) -> bool {
        (bits & self.exp_mask() << self.frac_bits) == 0 && (bits & self.frac_mask()) != 0
    }

    /// True when the encoding is any NaN.
    pub const fn is_nan_bits(self, bits: u64) -> bool {
        ((bits >> self.frac_bits) & self.exp_mask()) == self.exp_mask()
            && (bits & self.frac_mask()) != 0
    }
}

/// The five kinds of floating-point datum that the core distinguishes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// Signed zero.
    Zero,
    /// Finite nonzero value, including subnormals (which arrive normalised).
    Finite,
    /// Infinity of either sign.
    Inf,
    /// Quiet NaN.
    QNan,
    /// Signalling NaN.
    SNan,
}

/// A normalised floating-point value: value = (-1)^neg * sig * 2^(exp - 63).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fp {
    /// Sign bit.
    pub neg: bool,
    /// Datum kind.
    pub kind: Kind,
    /// Unbiased exponent of the most significant significand bit (finite values only).
    pub exp: i32,
    /// Significand with its most significant bit at bit 63 (NaN payloads are top aligned too).
    pub sig: u64,
}

impl Fp {
    /// True for quiet or signalling NaN.
    pub fn is_nan(self) -> bool {
        matches!(self.kind, Kind::QNan | Kind::SNan)
    }

    /// True for infinity.
    pub fn is_inf(self) -> bool {
        self.kind == Kind::Inf
    }

    /// True for either zero.
    pub fn is_zero(self) -> bool {
        self.kind == Kind::Zero
    }
}

/// Split an encoding into its normalised parts.
pub(crate) fn unpack(bits: u64, f: Format) -> Fp {
    let neg = bits & f.sign_mask() != 0;
    let exp_field = (bits >> f.frac_bits) & f.exp_mask();
    let frac = bits & f.frac_mask();
    if exp_field == f.exp_mask() {
        if frac == 0 {
            Fp {
                neg,
                kind: Kind::Inf,
                exp: 0,
                sig: 0,
            }
        } else {
            let kind = if frac & f.quiet_bit() != 0 {
                Kind::QNan
            } else {
                Kind::SNan
            };
            Fp {
                neg,
                kind,
                exp: 0,
                sig: frac << (64 - f.frac_bits),
            }
        }
    } else if exp_field == 0 {
        if frac == 0 {
            Fp {
                neg,
                kind: Kind::Zero,
                exp: 0,
                sig: 0,
            }
        } else {
            let lz = frac.leading_zeros() - (64 - f.frac_bits);
            let sig = frac << (64 - f.frac_bits + lz);
            let exp = -f.bias() - lz as i32;
            Fp {
                neg,
                kind: Kind::Finite,
                exp,
                sig,
            }
        }
    } else {
        let sig = (frac | (1u64 << f.frac_bits)) << (63 - f.frac_bits);
        Fp {
            neg,
            kind: Kind::Finite,
            exp: exp_field as i32 - f.bias(),
            sig,
        }
    }
}

/// The default NaN of the format, positive and quiet.
pub(crate) fn default_nan(f: Format) -> u64 {
    f.default_nan()
}

/// Encode a NaN result: the propagated payload (quieted) or, under FPCR.DN, the default NaN.
pub(crate) fn nan_result(fp: &Fp, f: Format, env: FpEnv) -> u64 {
    if env.dn {
        return f.default_nan();
    }
    let frac = (fp.sig >> (64 - f.frac_bits)) | f.quiet_bit();
    f.pack(fp.neg, f.exp_mask(), frac)
}

/// NaN processing for a unary operation.
pub(crate) fn nan_result1(fp: &Fp, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    if fp.kind == Kind::SNan {
        flags = FpFlags::IOC;
    }
    (nan_result(fp, f, env), flags)
}

/// NaN processing for a binary operation (a has priority over b).
pub(crate) fn nan_result2(a: &Fp, b: &Fp, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    if a.kind == Kind::SNan || b.kind == Kind::SNan {
        flags = FpFlags::IOC;
    }
    let chosen = if a.kind == Kind::SNan {
        a
    } else if b.kind == Kind::SNan {
        b
    } else if a.is_nan() {
        a
    } else {
        b
    };
    (nan_result(chosen, f, env), flags)
}

/// NaN processing for a fused multiply-add.
///
/// The architecture's FPProcessNaNs3 for a fused operation orders the operands (addend,
/// multiplicand, multiplier), so a NaN addend takes priority over a NaN product. The emulator's
/// arguments are (a, b, c) with c the addend.
pub(crate) fn nan_result3(a: &Fp, b: &Fp, c: &Fp, f: Format, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    if a.kind == Kind::SNan || b.kind == Kind::SNan || c.kind == Kind::SNan {
        flags = FpFlags::IOC;
    }
    let chosen = if c.kind == Kind::SNan {
        c
    } else if a.kind == Kind::SNan {
        a
    } else if b.kind == Kind::SNan {
        b
    } else if c.is_nan() {
        c
    } else if a.is_nan() {
        a
    } else {
        b
    };
    (nan_result(chosen, f, env), flags)
}

/// The flush-to-zero bit that governs a format: FPCR.FZ16 for binary16, FPCR.FZ otherwise.
///
/// The architecture has separate controls so that half precision can follow the
/// round-to-nearest-or-zero behaviour expected by AArch32 code while binary32/64 stay strict.
pub(crate) const fn flush_enabled(f: Format, env: FpEnv) -> bool {
    if f.exp_bits == Format::F16.exp_bits && f.frac_bits == Format::F16.frac_bits {
        env.fz16
    } else {
        env.fz
    }
}

/// Apply the format's flush-to-zero control to an input: a subnormal becomes a signed zero and
/// FPSR.IDC is raised.
pub(crate) fn flush_input(bits: u64, f: Format, env: FpEnv, flags: &mut FpFlags) -> u64 {
    if flush_enabled(f, env) && f.is_subnormal_bits(bits) {
        *flags |= FpFlags::IDC;
        f.zero(bits & f.sign_mask() != 0)
    } else {
        bits
    }
}

/// Drop `drop` low bits of a significand, reporting the guard bit, whether anything below the
/// guard is nonzero, and whether the value is inexact. An explicit sticky bit is folded in.
pub(crate) fn split_round(sig: u64, drop: u32, sticky: bool) -> (u64, bool, bool, bool) {
    if drop == 0 {
        return (sig, false, false, sticky);
    }
    if drop >= 64 {
        let guard = drop == 64 && (sig >> 63) & 1 != 0;
        let rest = if drop == 64 {
            (sig & !(1u64 << 63)) != 0
        } else {
            sig != 0
        };
        return (0, guard, rest || sticky, true);
    }
    let keep = sig >> drop;
    let guard = (sig >> (drop - 1)) & 1 != 0;
    let rest_mask = if drop >= 2 {
        (1u64 << (drop - 1)) - 1
    } else {
        0
    };
    let rest = (sig & rest_mask) != 0 || sticky;
    let inexact = guard || rest;
    (keep, guard, rest, inexact)
}

/// The IEEE round-up decision for a magnitude whose kept bits and guard/sticky information are
/// given. The sticky bit is already folded into `rest`.
pub(crate) fn round_up(rm: RoundingMode, neg: bool, guard: bool, rest: bool, keep: u64) -> bool {
    match rm {
        RoundingMode::NearestEven => guard && (rest || keep & 1 != 0),
        RoundingMode::TowardZero | RoundingMode::Odd => false,
        RoundingMode::TowardPositive => !neg && (guard || rest),
        RoundingMode::TowardNegative => neg && (guard || rest),
    }
}

/// The round-up decision for a floating-point-to-integer conversion.
pub(crate) fn round_up_int(mode: IntRound, neg: bool, guard: bool, rest: bool, keep: u64) -> bool {
    match mode {
        IntRound::NearestEven => guard && (rest || keep & 1 != 0),
        IntRound::TowardZero => false,
        IntRound::TowardPositive => !neg && (guard || rest),
        IntRound::TowardNegative => neg && (guard || rest),
        IntRound::Away => guard,
    }
}

/// The result of an overflow: infinity or the largest finite magnitude, depending on the mode.
pub(crate) fn overflow_result(f: Format, neg: bool, rm: RoundingMode) -> u64 {
    let max_finite = f.pack(neg, f.exp_mask() - 1, f.frac_mask());
    let inf = f.pack(neg, f.exp_mask(), 0);
    match rm {
        RoundingMode::NearestEven => inf,
        // Round-to-odd follows the Arm "overflow to normal" rule, like truncation.
        RoundingMode::TowardZero | RoundingMode::Odd => max_finite,
        RoundingMode::TowardPositive => {
            if neg {
                max_finite
            } else {
                inf
            }
        }
        RoundingMode::TowardNegative => {
            if neg {
                inf
            } else {
                max_finite
            }
        }
    }
}

/// Round a normalised significand to the destination format and pack it.
///
/// Preconditions: `sig` is nonzero with its most significant bit at bit 63, and `sticky`
/// indicates a positive residual strictly below bit 0 (the truncation model used by add/sub/fma).
/// Tininess is detected before rounding, as AArch64 requires.
pub(crate) fn round_pack(
    f: Format,
    neg: bool,
    exp: i32,
    sig: u64,
    sticky: bool,
    env: FpEnv,
) -> (u64, FpFlags) {
    debug_assert!(sig != 0, "round_pack needs a nonzero significand");
    debug_assert!(
        (sig >> 63) == 1,
        "round_pack needs a normalised significand"
    );
    let mut flags = FpFlags::empty();
    let mut e = exp;
    if e >= f.min_exp() {
        let sb = f.sig_bits();
        let (mut keep, guard, rest, inexact) = split_round(sig, 64 - sb, sticky);
        if round_up(env.rm, neg, guard, rest, keep) {
            keep += 1;
        }
        if env.rm == RoundingMode::Odd && inexact {
            // Round-to-odd: the truncated result keeps a sticky low bit instead of rounding.
            keep |= 1;
        }
        if keep >> sb != 0 {
            keep >>= 1;
            e += 1;
        }
        if inexact {
            flags = flags.union(FpFlags::IXC);
        }
        if e > f.max_exp() {
            // Overflow always signals inexact, even when the significand itself was exact.
            flags = flags.union(FpFlags::OFC).union(FpFlags::IXC);
            return (overflow_result(f, neg, env.rm), flags);
        }
        (
            f.pack(neg, (e + f.bias()) as u64, keep & f.frac_mask()),
            flags,
        )
    } else {
        let drop = (63 + f.min_exp() - f.frac_bits as i32 - e).max(0) as u32;
        let (mut keep, guard, rest, inexact) = split_round(sig, drop, sticky);
        if round_up(env.rm, neg, guard, rest, keep) {
            keep += 1;
        }
        if env.rm == RoundingMode::Odd && inexact {
            keep |= 1;
        }
        if flush_enabled(f, env) {
            // FPRoundBase flushes a tiny result to zero before rounding and raises only
            // Underflow ("flush-to-zero never generates a trapped exception", no Inexact).
            return (f.zero(neg), flags.union(FpFlags::UFC));
        }
        if inexact {
            // Tininess before rounding plus inexactness is the AArch64 underflow condition.
            flags = flags.union(FpFlags::IXC).union(FpFlags::UFC);
        }
        if keep >> f.frac_bits != 0 {
            (f.pack(neg, 1, 0), flags)
        } else {
            (f.pack(neg, 0, keep & f.frac_mask()), flags)
        }
    }
}
