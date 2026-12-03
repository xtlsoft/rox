//! FEAT_FP8 (E5M2 and E4M3) conversions, dot products and multiply-add.
//!
//! The helpers implement the Arm ARM 2025-12 `FP8ConvertFP`, `FP8ConvertBF`,
//! `FPConvertFP8`, `FP8Round`, `FP8DotAddFP` and `FP8MulAddFP` pseudocode. They are driven
//! by the writable `FPMR` image (`crate::fpmr`): F8S1/F8S2/F8D select the encodings, LSCALE,
//! LSCALE2 and NSCALE apply the architectural power-of-two scales, OSC selects infinity or the
//! format maximum on overflow of a down-convert, and OSM does the same for the dot and
//! multiply-add rounding.

use crate::fpmr::Fpmr;
use rox_a64::SveSize;
use rox_softfloat::{F16, F32, F64, FpEnv, FpFlags};

/// E5M2 default NaN (exp = all ones, frac = 10).
pub(crate) const E5M2_DEFAULT_NAN: u8 = 0x7e;
/// E5M2 infinity (exp = all ones, frac = 00).
pub(crate) const E5M2_INFINITY: u8 = 0x7c;
/// E5M2 maximum normal (exp = 11110, frac = 11).
pub(crate) const E5M2_MAX_NORMAL: u8 = 0x7b;
/// E4M3 default NaN / "infinity" representation (exp = all ones, frac = all ones).
pub(crate) const E4M3_DEFAULT_NAN: u8 = 0x7f;
/// E4M3 maximum normal (exp = all ones, frac = 110).
pub(crate) const E4M3_MAX_NORMAL: u8 = 0x7e;

/// The FP8 encoding selected by an FPMR F8S1/F8S2/F8D field.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fp8Type {
    E5M2,
    E4M3,
    Unsupported,
}

impl Fp8Type {
    /// Decode a three-bit F8S1/F8S2/F8D field.
    pub(crate) const fn from_field(field: u8) -> Fp8Type {
        match field & 7 {
            0 => Fp8Type::E5M2,
            1 => Fp8Type::E4M3,
            _ => Fp8Type::Unsupported,
        }
    }

    /// (minimum exponent, exponent bits, fraction bits).
    const fn bits(self) -> (i32, u32, u32) {
        match self {
            Fp8Type::E4M3 => (-6, 4, 3),
            // The unsupported encodings are never used to construct a finite value; treating
            // them as E5M2 keeps the helper total.
            _ => (-14, 5, 2),
        }
    }

    const fn default_nan(self) -> u8 {
        match self {
            Fp8Type::E4M3 => E4M3_DEFAULT_NAN,
            _ => E5M2_DEFAULT_NAN,
        }
    }

    const fn infinity(self, negative: bool) -> u8 {
        let magnitude = match self {
            // E4M3 has no infinity: the all-ones pattern is the reserved NaN encoding.
            Fp8Type::E4M3 => E4M3_DEFAULT_NAN,
            _ => E5M2_INFINITY,
        };
        magnitude | if negative { 0x80 } else { 0 }
    }

    const fn max_normal(self, negative: bool) -> u8 {
        let magnitude = match self {
            Fp8Type::E4M3 => E4M3_MAX_NORMAL,
            _ => E5M2_MAX_NORMAL,
        };
        magnitude | if negative { 0x80 } else { 0 }
    }
}

/// Classification of an FP8 byte, matching the `FP8Unpack` types.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fp8Class {
    Zero,
    Infinity,
    SNaN,
    QNaN,
    Finite,
}

/// Unpack an FP8 byte into (class, sign, integer significand, exponent) such that a finite
/// value is `(-1)^sign * mant * 2^exp`.
fn fp8_unpack(byte: u8, ty: Fp8Type) -> (Fp8Class, bool, u64, i32) {
    let negative = byte & 0x80 != 0;
    match ty {
        Fp8Type::E4M3 => {
            let exp = u32::from((byte >> 3) & 0xf);
            let frac = u64::from(byte & 7);
            if exp == 0 {
                if frac == 0 {
                    (Fp8Class::Zero, negative, 0, 0)
                } else {
                    (Fp8Class::Finite, negative, frac, -9)
                }
            } else if exp == 0xf && frac == 7 {
                // E4M3 has no infinity and every NaN encoding is signalling.
                (Fp8Class::SNaN, negative, 0, 0)
            } else {
                (Fp8Class::Finite, negative, 8 + frac, exp as i32 - 10)
            }
        }
        Fp8Type::E5M2 => {
            let exp = u32::from((byte >> 2) & 0x1f);
            let frac = u64::from(byte & 3);
            if exp == 0 {
                if frac == 0 {
                    (Fp8Class::Zero, negative, 0, 0)
                } else {
                    (Fp8Class::Finite, negative, frac, -16)
                }
            } else if exp == 0x1f {
                if frac == 0 {
                    (Fp8Class::Infinity, negative, 0, 0)
                } else if frac & 2 != 0 {
                    (Fp8Class::QNaN, negative, 0, 0)
                } else {
                    (Fp8Class::SNaN, negative, 0, 0)
                }
            } else {
                (Fp8Class::Finite, negative, 4 + frac, exp as i32 - 17)
            }
        }
        Fp8Type::Unsupported => (Fp8Class::SNaN, negative, 0, 0),
    }
}

#[inline]
fn pow2(exp: i32) -> f64 {
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// An exact f64 image of `mant * 2^exp`.
#[inline]
fn exact_f64(mant: u64, exp: i32) -> f64 {
    (mant as f64) * pow2(exp)
}

/// The destination of an FP8 up-convert.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum UpDest {
    F16,
    #[allow(dead_code)]
    F32,
    Bf16,
}

impl UpDest {
    #[inline]
    const fn is_16(self) -> bool {
        matches!(self, UpDest::F16)
    }

    #[inline]
    const fn default_nan(self) -> u32 {
        match self {
            UpDest::F16 => 0x7e00,
            UpDest::F32 => 0x7fc0_0000,
            // BF16 default NaN lives in the high half of the 32-bit form.
            UpDest::Bf16 => 0x7fc0,
        }
    }
}

/// The source register width of an FP8 down-convert.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DownSource {
    F16,
    F32,
    Bf16,
}

fn source_fields(bits: u64, source: DownSource) -> (bool, u64, u64, u32, u32, u32) {
    match source {
        DownSource::F16 => (
            bits & 0x8000 != 0,
            (bits >> 10) & 0x1f,
            bits & 0x3ff,
            5,
            10,
            16,
        ),
        DownSource::F32 => (
            bits & 0x8000_0000 != 0,
            (bits >> 23) & 0xff,
            bits & 0x007f_ffff,
            8,
            23,
            32,
        ),
        DownSource::Bf16 => (
            bits & 0x8000 != 0,
            (bits >> 7) & 0xff,
            bits & 0x7f,
            8,
            7,
            16,
        ),
    }
}

fn source_snan(frac: u64, fbits: u32) -> bool {
    frac & (1 << (fbits - 1)) == 0
}

/// Convert an FP8 byte to binary16, binary32 or BFloat16, applying `LSCALE`/`LSCALE2`.
///
/// The result is returned in the low 16 bits for the half-width destinations and in 32 bits for
/// `F32`, matching how the SVE destination lanes consume it.
pub(crate) fn fp8_up(byte: u8, issrc2: bool, fpmr: Fpmr, dest: UpDest) -> (u32, FpFlags) {
    let ty = Fp8Type::from_field(if issrc2 { fpmr.f8s2() } else { fpmr.f8s1() });
    let (class, negative, mant, exp) = fp8_unpack(byte, ty);
    let sign16 = if negative { 0x8000u32 } else { 0 };
    let sign32 = if negative { 0x8000_0000u32 } else { 0 };
    match class {
        Fp8Class::Infinity => {
            let bits = match dest {
                UpDest::F16 => 0x7c00,
                UpDest::F32 => 0x7f80_0000,
                UpDest::Bf16 => 0x7f80,
            };
            let sign = match dest {
                UpDest::F16 => sign16,
                UpDest::F32 => sign32,
                UpDest::Bf16 => sign16,
            };
            (bits | sign, FpFlags::empty())
        }
        Fp8Class::SNaN | Fp8Class::QNaN => {
            let flags = if class == Fp8Class::SNaN || ty == Fp8Type::Unsupported {
                FpFlags::IOC
            } else {
                FpFlags::empty()
            };
            (dest.default_nan(), flags)
        }
        Fp8Class::Zero => {
            let sign = match dest {
                UpDest::F16 | UpDest::Bf16 => sign16,
                UpDest::F32 => sign32,
            };
            (sign, FpFlags::empty())
        }
        Fp8Class::Finite => {
            let dscale = if dest.is_16() {
                if issrc2 {
                    fpmr.lscale2_16()
                } else {
                    fpmr.lscale16()
                }
            } else if issrc2 {
                fpmr.lscale2()
            } else {
                fpmr.lscale()
            };
            let value = exact_f64(mant, exp - dscale);
            let env = FpEnv::default();
            match dest {
                UpDest::F16 => {
                    let (r, flags) = F16::from_f64(F64::from_bits(value.to_bits()), env);
                    (u32::from(r.to_bits()), flags)
                }
                UpDest::F32 => {
                    let (r, flags) = F32::from_f64(F64::from_bits(value.to_bits()), env);
                    (r.to_bits(), flags)
                }
                UpDest::Bf16 => {
                    let (r, flags) = F32::from_f64(F64::from_bits(value.to_bits()), env);
                    let (b, bf) = r.to_bf16(env);
                    (u32::from(b), flags | bf)
                }
            }
        }
    }
}

/// Round a positive finite value to an FP8 format under RNE, following `FP8Round`.
fn round_fp8(value: f64, negative: bool, ty: Fp8Type, osc: bool) -> (u8, FpFlags) {
    let (minimum_exp, ebits, fbits) = ty.bits();
    let sign = if negative { 0x80 } else { 0 };
    let a = value.abs();
    let bits = a.to_bits();
    let ef = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent) = if ef != 0 {
        (1.0 + (frac as f64) / 4_503_599_627_370_496.0, ef - 1023)
    } else {
        let shift = frac.leading_zeros() as i32 - 11;
        (
            ((frac << shift) as f64) / 4_503_599_627_370_496.0,
            -1022 - shift,
        )
    };
    let biased = exponent - minimum_exp + 1;
    let mut flags = FpFlags::empty();
    let (mut int_mant, error, mut biased_exp) = if biased <= 0 {
        let scaled = mantissa * pow2(exponent - minimum_exp + fbits as i32);
        if scaled == 0.0 {
            return (sign, FpFlags::UFC | FpFlags::IXC);
        }
        let floor = scaled as i64 as f64;
        (floor as i64, scaled - floor, 0i32)
    } else {
        let scaled = mantissa * pow2(fbits as i32);
        let floor = scaled as i64 as f64;
        (floor as i64, scaled - floor, biased)
    };
    if biased_exp == 0 && error != 0.0 {
        flags |= FpFlags::UFC;
    }
    let round_up = error > 0.5 || (error == 0.5 && int_mant & 1 == 1);
    if round_up {
        int_mant += 1;
        if biased_exp == 0 && int_mant == 1 << fbits {
            biased_exp = 1;
        }
        if int_mant == 1 << (fbits + 1) {
            biased_exp += 1;
            int_mant >>= 1;
        }
    }
    let overflow = match ty {
        Fp8Type::E4M3 => {
            biased_exp >= 1 << ebits
                || (biased_exp == (1 << ebits) - 1 && int_mant == (1 << (fbits + 1)) - 1)
        }
        _ => biased_exp >= (1 << ebits) - 1,
    };
    if overflow {
        let result = if osc {
            ty.max_normal(negative)
        } else {
            ty.infinity(negative)
        };
        return (result, flags | FpFlags::OFC | FpFlags::IXC);
    }
    if error != 0.0 {
        flags |= FpFlags::IXC;
    }
    (
        sign | ((biased_exp as u8) << fbits) | (int_mant as u8 & ((1 << fbits) - 1)),
        flags,
    )
}

/// Convert a binary16, binary32 or BFloat16 value to FP8, applying `NSCALE` and `F8D`.
pub(crate) fn fp8_down(bits: u64, source: DownSource, fpmr: Fpmr) -> (u8, FpFlags) {
    let ty = Fp8Type::from_field(fpmr.f8d());
    if ty == Fp8Type::Unsupported {
        return (0xff, FpFlags::IOC);
    }
    let (negative, exp, frac, ebits, fbits, total) = source_fields(bits, source);
    let max_exp = (1u64 << ebits) - 1;
    let sign = if negative { 0x80 } else { 0 };
    if exp == max_exp {
        if frac == 0 {
            // FPConvertFP8 maps an infinity according to OSC; no exception is raised.
            let result = if fpmr.osc() {
                ty.max_normal(negative)
            } else {
                ty.infinity(negative)
            };
            return (result, FpFlags::empty());
        }
        let flags = if source_snan(frac, fbits) {
            FpFlags::IOC
        } else {
            FpFlags::empty()
        };
        return (ty.default_nan(), flags);
    }
    if exp == 0 && frac == 0 {
        return (sign, FpFlags::empty());
    }
    let value = match source {
        DownSource::F16 => F16::from_bits(bits as u16)
            .to_f64(FpEnv::default())
            .0
            .to_primitive(),
        DownSource::F32 => f64::from(f32::from_bits(bits as u32)),
        DownSource::Bf16 => f64::from(f32::from_bits((bits as u32) << 16)),
    };
    let scale = if total == 16 {
        fpmr.nscale16()
    } else {
        fpmr.nscale()
    };
    let scaled = value * pow2(scale);
    if scaled == 0.0 {
        return (sign, FpFlags::UFC | FpFlags::IXC);
    }
    round_fp8(scaled, negative, ty, fpmr.osc())
}

fn f16_class(bits: u16) -> (bool, bool, u64, i32) {
    let neg = bits & 0x8000 != 0;
    let exp = (bits >> 10) & 0x1f;
    let frac = u64::from(bits & 0x3ff);
    if exp == 0x1f {
        return (neg, frac != 0, 0, 0);
    }
    if exp == 0 {
        (neg, false, frac, -24)
    } else {
        (neg, false, 1024 + frac, i32::from(exp) - 25)
    }
}

fn f32_class(bits: u32) -> (bool, bool, u64, i32) {
    let neg = bits & 0x8000_0000 != 0;
    let exp = (bits >> 23) & 0xff;
    let frac = u64::from(bits & 0x007f_ffff);
    if exp == 0xff {
        return (neg, frac != 0, 0, 0);
    }
    if exp == 0 {
        (neg, false, frac, -149)
    } else {
        (neg, false, 0x0080_0000 + frac, exp as i32 - 150)
    }
}

/// Round `sum * 2^exp` to binary16, saturating to the maximum normal when `satoflo`.
fn round_f16(sum: i128, exp: i32, sticky: bool, satoflo: bool) -> (u16, FpFlags) {
    if sum == 0 {
        return (
            0,
            if sticky {
                FpFlags::UFC | FpFlags::IXC
            } else {
                FpFlags::empty()
            },
        );
    }
    let neg = sum < 0;
    let a = sum.unsigned_abs();
    let sign = if neg { 0x8000u16 } else { 0 };
    let length = 128 - a.leading_zeros();
    let mut biased = (exp + length as i32 - 1) + 15;
    if biased >= 31 {
        return (
            if satoflo {
                sign | 0x7bff
            } else {
                sign | 0x7c00
            },
            FpFlags::OFC | FpFlags::IXC,
        );
    }
    if biased <= 0 {
        let shift = exp + 24;
        let (mut q, rem, inexact) = if shift >= 0 {
            (a << shift as u32, 0u128, sticky)
        } else {
            let sh = (-shift) as u32;
            if sh >= 128 {
                (0u128, a, true)
            } else {
                (a >> sh, a & ((1u128 << sh) - 1), true)
            }
        };
        if shift < 0 && (rem != 0 || sticky) {
            let half = 1u128 << ((-shift) as u32 - 1);
            if rem > half || (rem == half && (sticky || q & 1 == 1)) {
                q += 1;
            }
        }
        let mut flags = FpFlags::empty();
        if inexact || sticky {
            flags |= FpFlags::IXC | FpFlags::UFC;
        }
        if q >= 1024 {
            return (sign | 0x0400, flags);
        }
        return (sign | q as u16, flags);
    }
    let mut q;
    let rem;
    if length > 11 {
        let shift = length - 11;
        q = a >> shift;
        rem = a & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rem > half || (rem == half && (sticky || q & 1 == 1)) {
            q += 1;
        }
    } else {
        q = a << (11 - length);
        rem = 0;
    }
    let mut flags = FpFlags::empty();
    if rem != 0 || sticky {
        flags |= FpFlags::IXC;
    }
    if q >= 2048 {
        q = 1024;
        biased += 1;
        if biased >= 31 {
            return (
                if satoflo {
                    sign | 0x7bff
                } else {
                    sign | 0x7c00
                },
                FpFlags::OFC | FpFlags::IXC,
            );
        }
    }
    (sign | ((biased as u16) << 10) | ((q as u16) & 0x3ff), flags)
}

/// Round `sum * 2^exp` to binary32, saturating to the maximum normal when `satoflo`.
fn round_f32(sum: i128, exp: i32, sticky: bool, satoflo: bool) -> (u32, FpFlags) {
    if sum == 0 {
        return (
            0,
            if sticky {
                FpFlags::UFC | FpFlags::IXC
            } else {
                FpFlags::empty()
            },
        );
    }
    let neg = sum < 0;
    let a = sum.unsigned_abs();
    let sign = if neg { 0x8000_0000u32 } else { 0 };
    let length = 128 - a.leading_zeros();
    let mut biased = (exp + length as i32 - 1) + 127;
    if biased >= 255 {
        return (
            if satoflo {
                sign | 0x7f7f_ffff
            } else {
                sign | 0x7f80_0000
            },
            FpFlags::OFC | FpFlags::IXC,
        );
    }
    if biased <= 0 {
        let shift = exp + 149;
        let (mut q, rem, inexact) = if shift >= 0 {
            (a << shift as u32, 0u128, sticky)
        } else {
            let sh = (-shift) as u32;
            if sh >= 128 {
                (0u128, a, true)
            } else {
                (a >> sh, a & ((1u128 << sh) - 1), true)
            }
        };
        if shift < 0 && (rem != 0 || sticky) {
            let half = 1u128 << ((-shift) as u32 - 1);
            if rem > half || (rem == half && (sticky || q & 1 == 1)) {
                q += 1;
            }
        }
        let mut flags = FpFlags::empty();
        if inexact || sticky {
            flags |= FpFlags::IXC | FpFlags::UFC;
        }
        if q >= 0x0080_0000 {
            return (sign | 0x0080_0000, flags);
        }
        return (sign | q as u32, flags);
    }
    let mut q;
    let rem;
    if length > 24 {
        let shift = length - 24;
        q = a >> shift;
        rem = a & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rem > half || (rem == half && (sticky || q & 1 == 1)) {
            q += 1;
        }
    } else {
        q = a << (24 - length);
        rem = 0;
    }
    let mut flags = FpFlags::empty();
    if rem != 0 || sticky {
        flags |= FpFlags::IXC;
    }
    if q >= 0x0100_0000 {
        q = 0x0080_0000;
        biased += 1;
        if biased >= 255 {
            return (
                if satoflo {
                    sign | 0x7f7f_ffff
                } else {
                    sign | 0x7f80_0000
                },
                FpFlags::OFC | FpFlags::IXC,
            );
        }
    }
    (
        sign | ((biased as u32) << 23) | ((q as u32) & 0x007f_ffff),
        flags,
    )
}

fn round_dest(dest: SveSize, sum: i128, exp: i32, sticky: bool, satoflo: bool) -> (u64, FpFlags) {
    match dest {
        SveSize::S => {
            let (v, f) = round_f32(sum, exp, sticky, satoflo);
            (u64::from(v), f)
        }
        _ => {
            let (v, f) = round_f16(sum, exp, sticky, satoflo);
            (u64::from(v), f)
        }
    }
}

/// Shared FP8DotAddFP/FP8MulAddFP core: `E` products plus one binary16 or binary32 addend,
/// accumulated exactly, scaled by `2^-LSCALE` and rounded once.
fn fp8_dot_add_bits(acc: u64, a: &[u8], b: &[u8], dest: SveSize, fpmr: Fpmr) -> (u64, FpFlags) {
    let is_f32 = dest == SveSize::S;
    let ty1 = Fp8Type::from_field(fpmr.f8s1());
    let ty2 = Fp8Type::from_field(fpmr.f8s2());
    let (acc_neg, acc_nan, acc_mant, acc_exp) = if is_f32 {
        f32_class(acc as u32)
    } else {
        f16_class(acc as u16)
    };
    let count = a.len();
    let mut any_nan = acc_nan;
    let mut pieces = [(Fp8Class::Zero, false, 0u64, 0i32); 4];
    for i in 0..count {
        pieces[i] = fp8_unpack(a[i], ty1);
        any_nan |= matches!(pieces[i].0, Fp8Class::SNaN | Fp8Class::QNaN);
        let other = fp8_unpack(b[i], ty2);
        any_nan |= matches!(other.0, Fp8Class::SNaN | Fp8Class::QNaN);
        pieces[i].0 = if matches!(pieces[i].0, Fp8Class::SNaN | Fp8Class::QNaN) {
            Fp8Class::SNaN
        } else {
            pieces[i].0
        };
    }
    // Re-unpack op2 after the NaN scan; keeping the two sources separate makes the invalid
    // operation rules below readable.
    let mut bpieces = [(Fp8Class::Zero, false, 0u64, 0i32); 4];
    for i in 0..count {
        bpieces[i] = fp8_unpack(b[i], ty2);
    }
    let nan_bits = if is_f32 { 0x7fc0_0000u64 } else { 0x7e00 };
    let inf_bits = if is_f32 { 0x7f80_0000u64 } else { 0x7c00 };
    let sign_bit = if is_f32 { 0x8000_0000u64 } else { 0x8000 };
    if any_nan {
        // FP8DotAddFP/FP8MulAddFP run with fpexc = FALSE: NaN inputs produce the default
        // NaN without updating FPSR, and so do the invalid-operation combinations below.
        return (nan_bits, FpFlags::empty());
    }
    let inf = |class: Fp8Class| class == Fp8Class::Infinity;
    let zero = |class: Fp8Class| class == Fp8Class::Zero;
    let acc_exp_mask = if is_f32 { 0x7f80_0000u64 } else { 0x7c00 };
    let acc_frac_mask = if is_f32 { 0x007f_ffffu64 } else { 0x3ff };
    let acc_inf = acc & acc_exp_mask == acc_exp_mask;
    let acc_zero = acc & (acc_exp_mask | acc_frac_mask) == 0;
    let mut pos_inf = acc_inf && !acc_neg;
    let mut neg_inf = acc_inf && acc_neg;
    let mut invalid = false;
    let mut zero_r = acc_zero;
    let mut product_inf = [false; 4];
    let mut product_sign = [false; 4];
    let mut product_zero = [false; 4];
    for i in 0..count {
        let (class1, sign1, _, _) = pieces[i];
        let (class2, sign2, _, _) = bpieces[i];
        product_sign[i] = sign1 ^ sign2;
        product_inf[i] = inf(class1) || inf(class2);
        product_zero[i] = zero(class1) || zero(class2);
        pos_inf |= product_inf[i] && !product_sign[i];
        neg_inf |= product_inf[i] && product_sign[i];
        zero_r = zero_r && product_zero[i] && (acc_neg == product_sign[i]);
        invalid |= (inf(class1) && zero(class2))
            || (zero(class1) && inf(class2))
            || (acc_inf && product_inf[i] && (acc_neg != product_sign[i]));
        for j in i + 1..count {
            invalid |= product_inf[i] && product_inf[j] && (product_sign[i] != product_sign[j]);
        }
    }
    if invalid {
        return (nan_bits, FpFlags::empty());
    }
    if pos_inf {
        return (inf_bits, FpFlags::empty());
    }
    if neg_inf {
        return (inf_bits | sign_bit, FpFlags::empty());
    }
    if zero_r {
        return (if acc_neg { sign_bit } else { 0 }, FpFlags::empty());
    }
    // Exact product sum, in a common fixed-point exponent.
    let mut terms = [(false, 0u64, 0i32); 4];
    let mut min_p = i32::MAX;
    for i in 0..count {
        if let (Fp8Class::Finite, neg1, mant1, exp1) = pieces[i]
            && let (Fp8Class::Finite, neg2, mant2, exp2) = bpieces[i]
        {
            let mant = mant1 * mant2;
            let exp = exp1 + exp2;
            terms[i] = (neg1 ^ neg2, mant, exp);
            if mant != 0 {
                min_p = min_p.min(exp);
            }
        }
    }
    let dscale = if is_f32 {
        fpmr.lscale()
    } else {
        fpmr.lscale16()
    };
    let mut psum: i128 = 0;
    if min_p != i32::MAX {
        for &(neg, mant, exp) in &terms {
            if mant == 0 {
                continue;
            }
            let value = (mant as i128) << ((exp - min_p) as u32);
            psum += if neg { -value } else { value };
        }
        min_p -= dscale;
    }
    // A zero product sum leaves the addend; a zero addend leaves the product sum.
    if psum == 0 {
        return (if acc_zero { 0 } else { acc }, FpFlags::empty());
    }
    if acc_zero || acc_mant == 0 {
        return (
            round_dest(dest, psum, min_p, false, fpmr.osm()).0,
            FpFlags::empty(),
        );
    }
    let max_exp = acc_exp.max(min_p);
    let min_exp = acc_exp.min(min_p);
    if max_exp - min_exp > 100 {
        if acc_exp > min_p {
            // The addend dominates and the products only make the sum inexact.
            return (acc, FpFlags::empty());
        }
        return (
            round_dest(dest, psum, min_p, true, fpmr.osm()).0,
            FpFlags::empty(),
        );
    }
    let base = min_exp;
    let p = psum << ((min_p - base) as u32);
    let a_term = (acc_mant as i128) << ((acc_exp - base) as u32);
    let sum = if acc_neg { -a_term } else { a_term } + p;
    (
        round_dest(dest, sum, base, false, fpmr.osm()).0,
        FpFlags::empty(),
    )
}

/// FDOT (2-way, FP8 to binary16): the `E = 2` case of FP8DotAddFP.
pub(crate) fn fp8_dot_f16(acc: u16, op1: u16, op2: u16, fpmr: Fpmr) -> (u16, FpFlags) {
    let a = [op1 as u8, (op1 >> 8) as u8];
    let b = [op2 as u8, (op2 >> 8) as u8];
    let (v, f) = fp8_dot_add_bits(u64::from(acc), &a, &b, SveSize::H, fpmr);
    (v as u16, f)
}

/// FDOT (4-way, FP8 to binary32): the `E = 4` case of FP8DotAddFP.
pub(crate) fn fp8_dot_f32(acc: u32, op1: u32, op2: u32, fpmr: Fpmr) -> (u32, FpFlags) {
    let a = [
        op1 as u8,
        (op1 >> 8) as u8,
        (op1 >> 16) as u8,
        (op1 >> 24) as u8,
    ];
    let b = [
        op2 as u8,
        (op2 >> 8) as u8,
        (op2 >> 16) as u8,
        (op2 >> 24) as u8,
    ];
    let (v, f) = fp8_dot_add_bits(u64::from(acc), &a, &b, SveSize::S, fpmr);
    (v as u32, f)
}

/// FVDOTB/FVDOTT (FP8 to binary32): the `E = 2` case of FP8DotAddFP with a
/// single-precision addend. `op1` and `op2` each hold two FP8 values; the vertical dot
/// product forms pack one byte from each of the two first-source vectors into the low and
/// high halves of `op1`.
pub(crate) fn fp8_dot2_f32(acc: u32, op1: u16, op2: u16, fpmr: Fpmr) -> (u32, FpFlags) {
    let a = [op1 as u8, (op1 >> 8) as u8];
    let b = [op2 as u8, (op2 >> 8) as u8];
    let (v, f) = fp8_dot_add_bits(u64::from(acc), &a, &b, SveSize::S, fpmr);
    (v as u32, f)
}

/// FMLALB/T (FP8): FP8MulAddFP with a binary16 addend (`E = 1`).
pub(crate) fn fp8_muladd_f16(acc: u16, a: u8, b: u8, fpmr: Fpmr) -> (u16, FpFlags) {
    let (v, f) = fp8_dot_add_bits(u64::from(acc), &[a], &[b], SveSize::H, fpmr);
    (v as u16, f)
}

/// FMLALLBB/BT/TB/TT (FP8): FP8MulAddFP with a binary32 addend (`E = 1`).
pub(crate) fn fp8_muladd_f32(acc: u32, a: u8, b: u8, fpmr: Fpmr) -> (u32, FpFlags) {
    let (v, f) = fp8_dot_add_bits(u64::from(acc), &[a], &[b], SveSize::S, fpmr);
    (v as u32, f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fpmr(bits: u64) -> Fpmr {
        Fpmr::from_bits(bits)
    }

    #[test]
    fn e4m3_upconverts_exactly() {
        // (E4M3 byte, binary16 bits, BFloat16 bits).
        for (byte, h, bf) in [
            (0x00u8, 0x0000u16, 0x0000u16),
            (0x80, 0x8000, 0x8000),
            (0x38, 0x3c00, 0x3f80),
            (0x30, 0x3800, 0x3f00),
            (0x3f, 0x3f80, 0x3ff0),
            (0x7e, 0x5f00, 0x43e0),
            (0x01, 0x1800, 0x3b00),
            (0x02, 0x1c00, 0x3b80),
        ] {
            let e4 = fpmr(1);
            assert_eq!(
                fp8_up(byte, false, e4, UpDest::F16),
                (u32::from(h), FpFlags::empty())
            );
            assert_eq!(
                fp8_up(byte, false, e4, UpDest::Bf16),
                (u32::from(bf), FpFlags::empty())
            );
        }
        // Every E4M3 NaN encoding is signalling.
        assert_eq!(
            fp8_up(0x7f, false, fpmr(1), UpDest::F16),
            (0x7e00, FpFlags::IOC)
        );
        assert_eq!(
            fp8_up(0xff, false, fpmr(1), UpDest::Bf16),
            (0x7fc0, FpFlags::IOC)
        );
        // Unsupported F8S1/F8S2 fields decode as a signalling NaN.
        assert_eq!(
            fp8_up(0x38, false, fpmr(2), UpDest::F16),
            (0x7e00, FpFlags::IOC)
        );
    }

    #[test]
    fn e4m3_downconverts_with_osc_and_nscale() {
        // 448 is the largest finite E4M3 value; 464 is its RNE tie and rounds back to 448.
        assert_eq!(
            fp8_down(0x5f00, DownSource::F16, fpmr(1 << 6)),
            (0x7e, FpFlags::empty())
        );
        assert_eq!(
            fp8_down(0x5f40, DownSource::F16, fpmr(1 << 6)),
            (0x7e, FpFlags::IXC)
        );
        let (byte, flags) = fp8_down(0x7bff, DownSource::F16, fpmr(1 << 6));
        assert_eq!(byte, 0x7f, "OSC = 0 produces the all-ones pattern");
        assert!(flags.contains(FpFlags::OFC | FpFlags::IXC));
        let (byte, flags) = fp8_down(0x7bff, DownSource::F16, fpmr((1 << 6) | (1 << 15)));
        assert_eq!(byte, 0x7e);
        assert!(flags.contains(FpFlags::OFC | FpFlags::IXC));
        // 2^-10 underflows the E4M3 subnormal grid (2^-9).
        let (byte, flags) = fp8_down(0x1400, DownSource::F16, fpmr(1 << 6));
        assert_eq!(byte, 0);
        assert!(flags.contains(FpFlags::UFC | FpFlags::IXC));
        // NSCALE = +1 doubles, -1 halves; a 5-bit negative value sign-extends.
        assert_eq!(
            fp8_down(0x3c00, DownSource::F16, fpmr((1 << 6) | (1 << 24))),
            (0x40, FpFlags::empty())
        );
        assert_eq!(
            fp8_down(0x3c00, DownSource::F16, fpmr((1 << 6) | (0x1f << 24))),
            (0x30, FpFlags::empty())
        );
        // An infinity input clamps to the maximum normal under OSC.
        assert_eq!(
            fp8_down(0x7c00, DownSource::F16, fpmr(1 << 6)),
            (0x7f, FpFlags::empty())
        );
        assert_eq!(
            fp8_down(0x7c00, DownSource::F16, fpmr((1 << 6) | (1 << 15))),
            (0x7e, FpFlags::empty())
        );
    }

    #[test]
    fn lscale_and_lscale2_shift_the_upconvert() {
        // LSCALE = 1 (bits 19:16) halves the first source; LSCALE2 = 2 quarters the second.
        assert_eq!(
            fp8_up(0x3c, false, fpmr(1 << 16), UpDest::F16),
            (0x3800, FpFlags::empty())
        );
        assert_eq!(
            fp8_up(0x40, true, fpmr(2 << 32), UpDest::F16),
            (0x3800, FpFlags::empty())
        );
        // A half-width destination only consumes the low four bits of the scale.
        assert_eq!(
            fp8_up(0x3c, false, fpmr(0x11 << 16), UpDest::F16),
            (0x3800, FpFlags::empty())
        );
        // A binary32 destination consumes all six bits of LSCALE.
        assert_eq!(
            fp8_up(0x3c, false, fpmr(0x11 << 16), UpDest::F32),
            (0x3700_0000, FpFlags::empty())
        );
    }

    #[test]
    fn fp8_two_way_dot_to_f32() {
        // FVDOTB/FVDOTT: two E4M3 products plus a binary32 addend. 1*2 + 3*4 = 14,
        // added to 1.0 gives 15.0.
        assert_eq!(
            fp8_dot2_f32(0x3f80_0000, 0x4438, 0x4840, fpmr(0x9)),
            (0x4170_0000, FpFlags::empty())
        );
        // LSCALE applies to the product sum only: 14 / 2 + 1 = 8.0.
        assert_eq!(
            fp8_dot2_f32(0x3f80_0000, 0x4438, 0x4840, fpmr(0x9 | (1 << 16))),
            (0x4100_0000, FpFlags::empty())
        );
        // The 2-way form consumes exactly the two bytes in each 16-bit operand: a zero
        // high byte is a zero product, not an extra source element.
        assert_eq!(
            fp8_dot2_f32(0, 0x0038, 0x0040, fpmr(0x9)),
            (0x4000_0000, FpFlags::empty())
        );
    }

    #[test]
    fn e4m3_dot_and_osm() {
        // E4M3 1.0 * E5M2 2.0 + binary16 1.0 = 3.0.
        assert_eq!(
            fp8_dot_f16(0x3c00, 0x3840, 0x4000, fpmr(1)),
            (0x4200, FpFlags::empty())
        );
        // LSCALE halves the product sum only.
        assert_eq!(
            fp8_dot_f16(0x3c00, 0x3840, 0x4000, fpmr(1 | (1 << 16))),
            (0x4000, FpFlags::empty())
        );
        // A saturating multiply-add clamps to binary16 maximum normal.
        // The FP8 dot/multiply-add forms run with fpexc = FALSE: no FPSR updates.
        assert_eq!(
            fp8_muladd_f16(0x7bff, 0x7b, 0x7b, fpmr(0)),
            (0x7c00, FpFlags::empty())
        );
        assert_eq!(
            fp8_muladd_f16(0x7bff, 0x7b, 0x7b, fpmr(1 << 14)),
            (0x7bff, FpFlags::empty())
        );
        // E4M3 has no infinity: the all-ones byte is a signalling NaN.
        assert_eq!(
            fp8_muladd_f16(0x3c00, 0x7f, 0x38, fpmr(1)),
            (0x7e00, FpFlags::empty())
        );
    }
}
