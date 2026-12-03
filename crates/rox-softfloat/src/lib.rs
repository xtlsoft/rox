//! Arm-specialised IEEE-754 soft-float for binary16, binary32 and binary64.
//!
//! Default NaN (positive quiet: 0x7e00 / 0x7fc00000 / 0x7ff8000000000000), NaN payload
//! propagation, tininess before rounding, FPCR rounding modes, FPCR.FZ / FPCR.FZ16 / FPCR.DN,
//! and cumulative exception flags with AArch64 FPSR positions. Used by T0 and by the FP trap
//! handler that fixes up the rare cases where x86 and Arm results differ (see docs/design/06).
//!
//! # Representation
//!
//! All formats share one integer core: a value is (sign, exponent, 64-bit significand) with
//! value = sig * 2^(exp - 63) and the significand's most significant bit at bit 63. binary16 and
//! binary32 significands have 53 and 40 trailing zero bits respectively, which is what gives
//! add/sub/fma their wide guard region. Subnormals are normalised at unpack time, so every
//! operation handles them uniformly; the destination format's subnormal range is applied once,
//! when the result is packed.
//!
//! # Half precision
//!
//! F16 uses the same core and therefore the same rounding, NaN, infinity and subnormal rules as
//! F32/F64. It is the format FEAT_SVE and FEAT_FP16 instructions operate on, and FPCR.FZ16 (not
//! FPCR.FZ) controls its flush-to-zero behaviour. FCVT between any two of the three formats is
//! provided; widening is exact and narrowing is correctly rounded. Reciprocal estimates are not
//! offered for binary16 because the architecture has no scalar or SVE FRECPE/FRSQRTE for it.
//!
//! # Rounding
//!
//! Every operation produces an exact or "exact plus a positive residual below the last bit"
//! intermediate and then calls one rounding function, so each operation has exactly one rounding
//! error. Overflow, underflow and inexact are decided there, with tininess detected before
//! rounding and the Arm overflow-result rules per rounding mode.
//!
//! # Estimates
//!
//! FRECPE and FRSQRTE are implemented from FPRecipEstimate / FPRSqrtEstimate, including the
//! 8-bit table arithmetic (RecipEstimate / RecipSqrtEstimate), the tiny-input overflow rules and
//! the flush-to-zero behaviour for large inputs. They are estimates, not correctly rounded
//! results, and are checked against reference vectors captured from a reference Arm
//! implementation.
//!
//! # Tests
//!
//! cargo test -p rox-softfloat runs edge tables, flag tests, 100k-point differential tests
//! against the host for every binary operation in all rounding modes, and 1M-point sampled
//! square-root checks. Two exhaustive 2^32-input tests are marked ignored:
//! cargo test -p rox-softfloat --release -- --ignored
//!
//! # Usage
//!
//! Operations take an FpEnv (built from FPCR with FpEnv::from_fpcr) and return the result plus
//! the exception flags that the caller ORs into FPSR:
//!
//! ```ignore
//! let env = FpEnv::from_fpcr(fpcr);
//! let (sum, flags) = a.add(b, env);
//! fpsr.insert(flags);
//! ```

#![no_std]

#[cfg(test)]
extern crate std;

mod arith;
mod cmp;
mod convert;
mod estimate;
mod flags;
mod format;
mod minmax;
mod round;

use core::cmp::Ordering;

pub use flags::{
    FPCR_AHP, FPCR_DN, FPCR_FZ, FPCR_FZ16, FPCR_RMODE_SHIFT, FpEnv, FpFlags, IntRound,
    RoundingMode, fpcr_dn, fpcr_fz, fpcr_fz16, set_fpcr_dn, set_fpcr_fz, set_fpcr_fz16,
    set_fpcr_rmode,
};
pub use format::Format;

/// The ten AArch64 FCLASS classes, in FCLASS bit order.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum FpClass {
    /// -infinity (FCLASS bit 0).
    NegativeInfinity,
    /// Negative normal number (bit 1).
    NegativeNormal,
    /// Negative subnormal number (bit 2).
    NegativeSubnormal,
    /// -0.0 (bit 3).
    NegativeZero,
    /// +0.0 (bit 4).
    PositiveZero,
    /// Positive subnormal number (bit 5).
    PositiveSubnormal,
    /// Positive normal number (bit 6).
    PositiveNormal,
    /// +infinity (bit 7).
    PositiveInfinity,
    /// Signalling NaN (bit 8).
    SignalingNan,
    /// Quiet NaN (bit 9).
    QuietNan,
}

impl FpClass {
    /// The FCLASS bit mask corresponding to this class.
    pub const fn bit(self) -> u16 {
        1u16 << (self as u16)
    }
}

macro_rules! impl_float {
    ($ty:ident, $store:ty, $prim:ident, $fmt:expr, $to_prim:path) => {
        /// An IEEE-754 value stored as its raw bit pattern.
        ///
        /// Equality is bit equality (so +0.0 != -0.0 and NaN == NaN in the bit sense); numeric
        /// comparison is provided by compare and compare_signaling.
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $ty(
            /// Raw bit pattern.
            pub $store,
        );

        impl $ty {
            /// The all-zero encoding, +0.0.
            pub const ZERO: $ty = $ty(0);
            /// The sign-bit-only encoding, -0.0.
            pub const NEG_ZERO: $ty = $ty($fmt.sign_mask() as $store);
            /// The value 1.0.
            pub const ONE: $ty = $ty($fmt.pack(false, $fmt.bias() as u64, 0) as $store);
            /// Positive infinity.
            pub const INFINITY: $ty = $ty($fmt.infinity() as $store);
            /// Negative infinity.
            pub const NEG_INFINITY: $ty = $ty(($fmt.infinity() | $fmt.sign_mask()) as $store);
            /// The Arm default NaN: positive quiet NaN.
            pub const DEFAULT_NAN: $ty = $ty($fmt.default_nan() as $store);
            /// The largest finite value.
            pub const MAX: $ty =
                $ty($fmt.pack(false, $fmt.exp_mask() - 1, $fmt.frac_mask()) as $store);
            /// The most negative finite value.
            pub const MIN: $ty =
                $ty($fmt.pack(true, $fmt.exp_mask() - 1, $fmt.frac_mask()) as $store);
            /// The smallest positive normal value.
            pub const MIN_POSITIVE_NORMAL: $ty = $ty($fmt.pack(false, 1, 0) as $store);
            /// The smallest positive subnormal value.
            pub const MIN_POSITIVE_SUBNORMAL: $ty = $ty($fmt.pack(false, 0, 1) as $store);
            /// The difference between 1.0 and the next representable value (2^-23 / 2^-52).
            pub const EPSILON: $ty =
                $ty($fmt.pack(false, ($fmt.bias() as u64) - ($fmt.frac_bits as u64), 0) as $store);

            /// Build a value from its raw bit pattern.
            pub const fn from_bits(bits: $store) -> $ty {
                $ty(bits)
            }

            /// The raw bit pattern.
            pub const fn to_bits(self) -> $store {
                self.0
            }

            /// The format this type implements.
            pub const fn format() -> Format {
                $fmt
            }

            /// True when the sign bit is set (including for NaNs and zeros).
            pub const fn is_sign_negative(self) -> bool {
                self.0 & ($fmt.sign_mask() as $store) != 0
            }

            /// True when the sign bit is clear.
            pub const fn is_sign_positive(self) -> bool {
                !self.is_sign_negative()
            }

            /// True for +0.0 or -0.0.
            pub const fn is_zero(self) -> bool {
                (self.0 as u64) & !$fmt.sign_mask() == 0
            }

            /// True for +infinity or -infinity.
            pub const fn is_inf(self) -> bool {
                (self.0 as u64) & !$fmt.sign_mask() == $fmt.infinity()
            }

            /// True for any NaN.
            pub const fn is_nan(self) -> bool {
                $fmt.is_nan_bits(self.0 as u64)
            }

            /// True for a signalling NaN.
            pub const fn is_signaling_nan(self) -> bool {
                self.is_nan() && ((self.0 as u64) & $fmt.quiet_bit()) == 0
            }

            /// True for a quiet NaN.
            pub const fn is_quiet_nan(self) -> bool {
                self.is_nan() && !self.is_signaling_nan()
            }

            /// True for a finite value (normal, subnormal or zero).
            pub const fn is_finite(self) -> bool {
                ((self.0 as u64) >> $fmt.frac_bits) & $fmt.exp_mask() != $fmt.exp_mask()
            }

            /// True for a subnormal value (nonzero, exponent field zero).
            pub const fn is_subnormal(self) -> bool {
                $fmt.is_subnormal_bits(self.0 as u64)
            }

            /// True for a normal value (exponent field neither all-zero nor all-ones).
            pub const fn is_normal(self) -> bool {
                let e = ((self.0 as u64) >> $fmt.frac_bits) & $fmt.exp_mask();
                e != 0 && e != $fmt.exp_mask()
            }

            /// FABS: clear the sign bit (pure bit operation, NaN payload untouched).
            pub const fn abs(self) -> $ty {
                $ty(self.0 & !($fmt.sign_mask() as $store))
            }

            /// FNEG: flip the sign bit (pure bit operation, NaN payload untouched).
            pub const fn neg(self) -> $ty {
                $ty(self.0 ^ ($fmt.sign_mask() as $store))
            }

            /// FCLASS: the class of this value.
            pub const fn classify(self) -> FpClass {
                let neg = self.is_sign_negative();
                let bits = self.0 as u64;
                let exp = (bits >> $fmt.frac_bits) & $fmt.exp_mask();
                if exp == $fmt.exp_mask() {
                    if bits & $fmt.frac_mask() == 0 {
                        if neg {
                            FpClass::NegativeInfinity
                        } else {
                            FpClass::PositiveInfinity
                        }
                    } else if bits & $fmt.quiet_bit() == 0 {
                        FpClass::SignalingNan
                    } else {
                        FpClass::QuietNan
                    }
                } else if exp == 0 {
                    if bits & $fmt.frac_mask() == 0 {
                        if neg {
                            FpClass::NegativeZero
                        } else {
                            FpClass::PositiveZero
                        }
                    } else if neg {
                        FpClass::NegativeSubnormal
                    } else {
                        FpClass::PositiveSubnormal
                    }
                } else if neg {
                    FpClass::NegativeNormal
                } else {
                    FpClass::PositiveNormal
                }
            }

            /// FCLASS as the 10-bit result mask.
            pub const fn classify_bits(self) -> u16 {
                self.classify().bit()
            }

            /// FADD: correctly rounded addition.
            pub fn add(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = arith::add_bits(self.0 as u64, rhs.0 as u64, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// FSUB: correctly rounded subtraction.
            pub fn sub(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = arith::sub_bits(self.0 as u64, rhs.0 as u64, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// FMUL: correctly rounded multiplication.
            pub fn mul(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = arith::mul_bits(self.0 as u64, rhs.0 as u64, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// FDIV: correctly rounded division.
            pub fn div(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = arith::div_bits(self.0 as u64, rhs.0 as u64, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// FSQRT: correctly rounded square root.
            pub fn sqrt(self, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = arith::sqrt_bits(self.0 as u64, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// FMADD: fused multiply-add, round(self * b + c) with a single rounding error.
            pub fn fma(self, b: $ty, c: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    arith::fma_bits(self.0 as u64, b.0 as u64, c.0 as u64, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// FMADD spelled like the Rust intrinsic.
            pub fn mul_add(self, b: $ty, c: $ty, env: FpEnv) -> ($ty, FpFlags) {
                self.fma(b, c, env)
            }

            /// FCMP: quiet comparison. None means unordered (a NaN operand was present).
            pub fn compare(self, rhs: $ty, env: FpEnv) -> (Option<Ordering>, FpFlags) {
                cmp::compare_bits(self.0 as u64, rhs.0 as u64, $fmt, env, false)
            }

            /// FCMPE: signalling comparison (Invalid Operation for any NaN operand).
            pub fn compare_signaling(self, rhs: $ty, env: FpEnv) -> (Option<Ordering>, FpFlags) {
                cmp::compare_bits(self.0 as u64, rhs.0 as u64, $fmt, env, true)
            }

            /// Quiet equality (FCMEQ): false when unordered.
            pub fn compare_eq(self, rhs: $ty, env: FpEnv) -> (bool, FpFlags) {
                let (ord, flags) = self.compare(rhs, env);
                (ord == Some(Ordering::Equal), flags)
            }

            /// Quiet inequality (FCMNE): true when unordered.
            pub fn compare_ne(self, rhs: $ty, env: FpEnv) -> (bool, FpFlags) {
                let (ord, flags) = self.compare(rhs, env);
                (ord != Some(Ordering::Equal), flags)
            }

            /// Quiet less-than (FCMLT): false when unordered.
            pub fn compare_lt(self, rhs: $ty, env: FpEnv) -> (bool, FpFlags) {
                let (ord, flags) = self.compare(rhs, env);
                (ord == Some(Ordering::Less), flags)
            }

            /// Quiet less-than-or-equal (FCMLE): false when unordered.
            pub fn compare_le(self, rhs: $ty, env: FpEnv) -> (bool, FpFlags) {
                let (ord, flags) = self.compare(rhs, env);
                (matches!(ord, Some(Ordering::Less | Ordering::Equal)), flags)
            }

            /// Quiet greater-than (FCMGT): false when unordered.
            pub fn compare_gt(self, rhs: $ty, env: FpEnv) -> (bool, FpFlags) {
                let (ord, flags) = self.compare(rhs, env);
                (ord == Some(Ordering::Greater), flags)
            }

            /// Quiet greater-than-or-equal (FCMGE): false when unordered.
            pub fn compare_ge(self, rhs: $ty, env: FpEnv) -> (bool, FpFlags) {
                let (ord, flags) = self.compare(rhs, env);
                (
                    matches!(ord, Some(Ordering::Greater | Ordering::Equal)),
                    flags,
                )
            }

            /// FMAX: maximum, propagating NaN operands (quiet NaNs, with sNaN priority).
            pub fn max(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    minmax::minmax_bits(self.0 as u64, rhs.0 as u64, $fmt, env, true, false);
                ($ty(bits as $store), flags)
            }

            /// FMIN: minimum, propagating NaN operands.
            pub fn min(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    minmax::minmax_bits(self.0 as u64, rhs.0 as u64, $fmt, env, false, false);
                ($ty(bits as $store), flags)
            }

            /// FMAXNM: maximum number; a single quiet NaN operand is ignored.
            pub fn maxnum(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    minmax::minmax_bits(self.0 as u64, rhs.0 as u64, $fmt, env, true, true);
                ($ty(bits as $store), flags)
            }

            /// FMINNM: minimum number; a single quiet NaN operand is ignored.
            pub fn minnum(self, rhs: $ty, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    minmax::minmax_bits(self.0 as u64, rhs.0 as u64, $fmt, env, false, true);
                ($ty(bits as $store), flags)
            }

            /// Round to an integral floating-point value.
            ///
            /// exact selects FRINTX/FRINTI behaviour: raise Inexact when the input is not an
            /// integer. FRINTN/P/M/Z/A pass false.
            pub fn round_to_integral(
                self,
                mode: IntRound,
                exact: bool,
                env: FpEnv,
            ) -> ($ty, FpFlags) {
                let (bits, flags) =
                    round::round_integral_bits(self.0 as u64, $fmt, mode, exact, env);
                ($ty(bits as $store), flags)
            }

            /// FRINTN: round to nearest integral, ties to even. Does not raise Inexact.
            pub fn frintn(self, env: FpEnv) -> ($ty, FpFlags) {
                self.round_to_integral(IntRound::NearestEven, false, env)
            }

            /// FRINTP: round to integral toward +infinity. Does not raise Inexact.
            pub fn frintp(self, env: FpEnv) -> ($ty, FpFlags) {
                self.round_to_integral(IntRound::TowardPositive, false, env)
            }

            /// FRINTM: round to integral toward -infinity. Does not raise Inexact.
            pub fn frintm(self, env: FpEnv) -> ($ty, FpFlags) {
                self.round_to_integral(IntRound::TowardNegative, false, env)
            }

            /// FRINTZ: round to integral toward zero. Does not raise Inexact.
            pub fn frintz(self, env: FpEnv) -> ($ty, FpFlags) {
                self.round_to_integral(IntRound::TowardZero, false, env)
            }

            /// FRINTA: round to integral, ties away from zero. Does not raise Inexact.
            pub fn frinta(self, env: FpEnv) -> ($ty, FpFlags) {
                self.round_to_integral(IntRound::Away, false, env)
            }

            /// FRINTX: round to integral using FPCR.RMode, raising Inexact when not integral.
            pub fn frintx(self, env: FpEnv) -> ($ty, FpFlags) {
                self.round_to_integral(IntRound::from(env.rm), true, env)
            }

            /// FRINTI: round to integral using FPCR.RMode, raising Inexact when not integral.
            pub fn frinti(self, env: FpEnv) -> ($ty, FpFlags) {
                self.round_to_integral(IntRound::from(env.rm), true, env)
            }

            /// SCVTF (32-bit): signed integer to floating point.
            pub fn from_i32(v: i32, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    convert::from_int_bits(v.unsigned_abs() as u64, v < 0, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// UCVTF (32-bit): unsigned integer to floating point.
            pub fn from_u32(v: u32, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = convert::from_int_bits(v as u64, false, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// SCVTF (64-bit): signed integer to floating point.
            pub fn from_i64(v: i64, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = convert::from_int_bits(v.unsigned_abs(), v < 0, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// UCVTF (64-bit): unsigned integer to floating point.
            pub fn from_u64(v: u64, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) = convert::from_int_bits(v, false, $fmt, env);
                ($ty(bits as $store), flags)
            }

            /// Signed 16-bit conversion with saturation (the SVE half-precision FCVTZS form).
            pub fn to_i16(self, mode: IntRound, env: FpEnv) -> (i16, FpFlags) {
                let (v, flags) = round::to_int_bits(
                    self.0 as u64,
                    $fmt,
                    mode,
                    env,
                    i16::MIN as i128,
                    i16::MAX as i128,
                );
                (v as i16, flags)
            }

            /// Unsigned 16-bit conversion with saturation.
            pub fn to_u16(self, mode: IntRound, env: FpEnv) -> (u16, FpFlags) {
                let (v, flags) =
                    round::to_int_bits(self.0 as u64, $fmt, mode, env, 0, u16::MAX as i128);
                (v as u16, flags)
            }

            /// FCVTZS/FCVTNS/FCVTAS/FCVTPS/FCVTMS: signed 32-bit conversion with saturation.
            pub fn to_i32(self, mode: IntRound, env: FpEnv) -> (i32, FpFlags) {
                let (v, flags) = round::to_int_bits(
                    self.0 as u64,
                    $fmt,
                    mode,
                    env,
                    i32::MIN as i128,
                    i32::MAX as i128,
                );
                (v as i32, flags)
            }

            /// FCVTZU/FCVTNU/FCVTAU/FCVTPU/FCVTMU: unsigned 32-bit conversion with saturation.
            pub fn to_u32(self, mode: IntRound, env: FpEnv) -> (u32, FpFlags) {
                let (v, flags) =
                    round::to_int_bits(self.0 as u64, $fmt, mode, env, 0, u32::MAX as i128);
                (v as u32, flags)
            }

            /// Signed 64-bit conversion with saturation.
            pub fn to_i64(self, mode: IntRound, env: FpEnv) -> (i64, FpFlags) {
                let (v, flags) = round::to_int_bits(
                    self.0 as u64,
                    $fmt,
                    mode,
                    env,
                    i64::MIN as i128,
                    i64::MAX as i128,
                );
                (v as i64, flags)
            }

            /// Unsigned 64-bit conversion with saturation.
            pub fn to_u64(self, mode: IntRound, env: FpEnv) -> (u64, FpFlags) {
                let (v, flags) =
                    round::to_int_bits(self.0 as u64, $fmt, mode, env, 0, u64::MAX as i128);
                (v as u64, flags)
            }

            /// The numeric value, for tests and debugging. Round-trips through the host float of
            /// the same format, which is exact.
            pub fn to_primitive(self) -> $prim {
                $to_prim(self.0)
            }
        }

        impl Default for $ty {
            fn default() -> $ty {
                $ty::ZERO
            }
        }

        impl core::fmt::Debug for $ty {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(
                    f,
                    "{}(0x{:0width$x})",
                    stringify!($ty),
                    self.0,
                    width = ($fmt.width() / 4) as usize
                )
            }
        }

        impl core::fmt::Display for $ty {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                core::fmt::Display::fmt(&self.to_primitive(), f)
            }
        }
    };
}

/// Exact binary16 to binary64 conversion for tests and Debug/Display output.
///
/// The host has no stable f16 primitive, so the value is rebuilt in binary64 bit by bit. Every
/// binary16 datum is exactly representable in binary64, including the NaN payloads.
fn f16_to_f64(bits: u16) -> f64 {
    let sign = u64::from(bits & 0x8000) << 48;
    let exp = u64::from((bits >> 10) & 0x1f);
    let frac = u64::from(bits & 0x3ff);
    let magnitude = if exp == 0 {
        if frac == 0 {
            0
        } else {
            // Subnormal: value = frac * 2^-24, normalise the 10-bit fraction.
            let msb = 63 - frac.leading_zeros() as u64; // 0..=9
            let biased = 1023 + msb - 24;
            (biased << 52) | ((frac << (52 - msb)) & 0x000f_ffff_ffff_ffff)
        }
    } else if exp == 0x1f {
        0x7ff0_0000_0000_0000 | (frac << 42)
    } else {
        ((exp + 1023 - 15) << 52) | (frac << 42)
    };
    f64::from_bits(sign | magnitude)
}

impl_float!(F16, u16, f64, Format::F16, f16_to_f64);
impl_float!(F32, u32, f32, Format::F32, f32::from_bits);
impl_float!(F64, u64, f64, Format::F64, f64::from_bits);

macro_rules! impl_estimates {
    ($ty:ident, $store:ty) => {
        impl $ty {
            /// FRECPE: reciprocal estimate (an 8-bit estimate, not correctly rounded).
            pub fn recip_estimate(self, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    estimate::recip_estimate_bits(self.0 as u64, $ty::format(), env);
                ($ty(bits as $store), flags)
            }

            /// FRSQRTE: reciprocal square root estimate (an 8-bit estimate, not correctly
            /// rounded).
            pub fn rsqrt_estimate(self, env: FpEnv) -> ($ty, FpFlags) {
                let (bits, flags) =
                    estimate::rsqrt_estimate_bits(self.0 as u64, $ty::format(), env);
                ($ty(bits as $store), flags)
            }
        }
    };
}

// The architecture defines FRECPE/FRSQRTE only for binary32 and binary64; there is no binary16
// form in either the scalar or the SVE instruction set.
impl_estimates!(F32, u32);
impl_estimates!(F64, u64);

impl F16 {
    /// FCVT (half to single): exact widening, NaN payloads are widened.
    pub fn to_f32(self, env: FpEnv) -> (F32, FpFlags) {
        let (bits, flags) = convert::convert_bits(u64::from(self.0), Format::F16, Format::F32, env);
        (F32(bits as u32), flags)
    }

    /// FCVT (single to half) spelled as a constructor.
    pub fn from_f32(v: F32, env: FpEnv) -> (F16, FpFlags) {
        v.to_f16(env)
    }

    /// FCVT (half to double): exact widening, NaN payloads are widened.
    pub fn to_f64(self, env: FpEnv) -> (F64, FpFlags) {
        let (bits, flags) = convert::convert_bits(u64::from(self.0), Format::F16, Format::F64, env);
        (F64(bits), flags)
    }

    /// FCVT (double to half) spelled as a constructor.
    pub fn from_f64(v: F64, env: FpEnv) -> (F16, FpFlags) {
        v.to_f16(env)
    }
}

impl F32 {
    /// FCVT (single to double): exact widening, NaN payloads are widened.
    pub fn to_f64(self, env: FpEnv) -> (F64, FpFlags) {
        let (bits, flags) = convert::convert_bits(self.0 as u64, Format::F32, Format::F64, env);
        (F64(bits), flags)
    }

    /// FCVT (double to single) spelled as a constructor.
    pub fn from_f64(v: F64, env: FpEnv) -> (F32, FpFlags) {
        v.to_f32(env)
    }

    /// BFCVT (single to BFloat16): round to nearest even, independent of FPCR.RMode.
    ///
    /// The architecture defines BFCVT as always rounding to nearest even; the other dynamic
    /// bits (FZ, DN) still apply.
    pub fn to_bf16(self, env: FpEnv) -> (u16, FpFlags) {
        let env = FpEnv {
            rm: RoundingMode::NearestEven,
            ..env
        };
        let (bits, flags) =
            convert::convert_bits(u64::from(self.0), Format::F32, Format::BF16, env);
        (bits as u16, flags)
    }

    /// FCVT (single to half): correctly rounded narrowing, NaN payloads are truncated.
    pub fn to_f16(self, env: FpEnv) -> (F16, FpFlags) {
        let (bits, flags) = convert::convert_bits(u64::from(self.0), Format::F32, Format::F16, env);
        (F16(bits as u16), flags)
    }

    /// FCVT (half to single) spelled as a constructor.
    pub fn from_f16(v: F16, env: FpEnv) -> (F32, FpFlags) {
        v.to_f32(env)
    }
}

impl F64 {
    /// FCVT (double to single): correctly rounded narrowing, NaN payloads are truncated.
    pub fn to_f32(self, env: FpEnv) -> (F32, FpFlags) {
        let (bits, flags) = convert::convert_bits(self.0, Format::F64, Format::F32, env);
        (F32(bits as u32), flags)
    }

    /// FCVT (single to double) spelled as a constructor.
    pub fn from_f32(v: F32, env: FpEnv) -> (F64, FpFlags) {
        v.to_f64(env)
    }

    /// FCVTX (double to single with round-to-odd).
    pub fn to_f32_odd(self, env: FpEnv) -> (F32, FpFlags) {
        let env = FpEnv {
            rm: RoundingMode::Odd,
            ..env
        };
        let (bits, flags) = convert::convert_bits(self.0, Format::F64, Format::F32, env);
        (F32(bits as u32), flags)
    }

    /// FCVT (double to half): correctly rounded narrowing through binary64, NaN payloads are
    /// truncated (the double's quiet bit is not part of the payload).
    pub fn to_f16(self, env: FpEnv) -> (F16, FpFlags) {
        let (bits, flags) = convert::convert_bits(self.0, Format::F64, Format::F16, env);
        (F16(bits as u16), flags)
    }

    /// FCVT (half to double) spelled as a constructor.
    pub fn from_f16(v: F16, env: FpEnv) -> (F64, FpFlags) {
        v.to_f64(env)
    }
}

#[cfg(test)]
mod tests;
