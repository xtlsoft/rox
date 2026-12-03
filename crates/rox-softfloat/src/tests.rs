//! Unit and differential tests for the soft-float core.

use crate::{F16, F32, F64, Format, FpClass, FpEnv, FpFlags, IntRound, RoundingMode};
use crate::{fpcr_dn, fpcr_fz, fpcr_fz16, set_fpcr_dn, set_fpcr_fz, set_fpcr_fz16, set_fpcr_rmode};

const NE: FpEnv = FpEnv::AARCH64_DEFAULT;
const RZ: FpEnv = FpEnv::new(RoundingMode::TowardZero, false, false);
const RP: FpEnv = FpEnv::new(RoundingMode::TowardPositive, false, false);
const RM: FpEnv = FpEnv::new(RoundingMode::TowardNegative, false, false);
const FZ: FpEnv = FpEnv::new(RoundingMode::NearestEven, true, false);
const DN: FpEnv = FpEnv::new(RoundingMode::NearestEven, false, true);

/// xorshift64* pseudo-random generator; deterministic so failures reproduce.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

fn f32b(bits: u32) -> F32 {
    F32::from_bits(bits)
}

fn f64b(bits: u64) -> F64 {
    F64::from_bits(bits)
}

fn f32v(v: f32) -> F32 {
    F32::from_bits(v.to_bits())
}

fn f64v(v: f64) -> F64 {
    F64::from_bits(v.to_bits())
}

// ---------------------------------------------------------------------------------------------
// Flags, environments and FPCR helpers
// ---------------------------------------------------------------------------------------------

#[test]
fn flags_bit_values() {
    assert_eq!(FpFlags::IOC.bits(), 1);
    assert_eq!(FpFlags::DZC.bits(), 2);
    assert_eq!(FpFlags::OFC.bits(), 4);
    assert_eq!(FpFlags::UFC.bits(), 8);
    assert_eq!(FpFlags::IXC.bits(), 16);
    assert_eq!(FpFlags::IDC.bits(), 32);
    assert_eq!(FpFlags::QC.bits(), 64);
    assert!(FpFlags::empty().is_empty());
    assert!(!FpFlags::IOC.is_empty());
}

#[test]
fn flags_union_and_contains() {
    let f = FpFlags::IOC | FpFlags::IXC;
    assert!(f.contains(FpFlags::IOC));
    assert!(f.contains(FpFlags::IXC));
    assert!(!f.contains(FpFlags::OFC));
    assert!(f.intersects(FpFlags::IOC));
    assert_eq!(f.union(FpFlags::OFC).bits(), 1 | 16 | 4);
    let mut g = FpFlags::empty();
    g |= FpFlags::UFC;
    assert_eq!(g, FpFlags::UFC);
    assert_eq!(FpFlags::from_bits_truncate(0xff).bits(), 0x7f);
    assert_eq!((f & FpFlags::IXC).bits(), 16);
}

#[test]
fn flags_fpsr_roundtrip() {
    let all = FpFlags::IOC
        | FpFlags::DZC
        | FpFlags::OFC
        | FpFlags::UFC
        | FpFlags::IXC
        | FpFlags::IDC
        | FpFlags::QC;
    let fpsr = all.to_fpsr_bits();
    assert_eq!(
        fpsr,
        (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 27)
    );
    assert_eq!(FpFlags::from_fpsr_bits(fpsr), all);
    assert_eq!(FpFlags::from_fpsr_bits(0), FpFlags::empty());
    // Round-trip every subset.
    for byte in 0u8..128 {
        let flags = FpFlags::from_bits_truncate(byte);
        assert_eq!(FpFlags::from_fpsr_bits(flags.to_fpsr_bits()), flags);
    }
}

#[test]
fn fpcr_rmode_decode_uses_arm_encoding() {
    assert_eq!(
        RoundingMode::from_fpcr_bits(0b00 << 22),
        RoundingMode::NearestEven
    );
    assert_eq!(
        RoundingMode::from_fpcr_bits(0b01 << 22),
        RoundingMode::TowardPositive
    );
    assert_eq!(
        RoundingMode::from_fpcr_bits(0b10 << 22),
        RoundingMode::TowardNegative
    );
    assert_eq!(
        RoundingMode::from_fpcr_bits(0b11 << 22),
        RoundingMode::TowardZero
    );
    for rm in [
        RoundingMode::NearestEven,
        RoundingMode::TowardPositive,
        RoundingMode::TowardNegative,
        RoundingMode::TowardZero,
    ] {
        let fpcr = set_fpcr_rmode(0xdead_beef_0000_0000, rm);
        assert_eq!(RoundingMode::from_fpcr_bits(fpcr), rm);
        assert_eq!(FpEnv::from_fpcr(fpcr).rm, rm);
    }
}

#[test]
fn fpcr_fz_dn_helpers() {
    assert!(!fpcr_fz(0));
    assert!(fpcr_fz(set_fpcr_fz(0, true)));
    assert!(!fpcr_fz(set_fpcr_fz(u64::MAX, false)));
    assert!(!fpcr_dn(0));
    assert!(fpcr_dn(set_fpcr_dn(0, true)));
    assert!(!fpcr_dn(set_fpcr_dn(u64::MAX, false)));
    let env = FpEnv::from_fpcr(set_fpcr_fz(set_fpcr_dn(0b10 << 22, true), true));
    assert_eq!(env.rm, RoundingMode::TowardNegative);
    assert!(env.fz);
    assert!(env.dn);
    assert_eq!(FpEnv::AARCH64_DEFAULT, FpEnv::default());
    assert_eq!(
        FpEnv::with_rm(RoundingMode::TowardZero).rm,
        RoundingMode::TowardZero
    );
    assert!(NE.flushing(true).fz);
    assert!(NE.default_nan(true).dn);
}

#[test]
fn int_round_maps_from_rounding_mode() {
    assert_eq!(
        IntRound::from(RoundingMode::NearestEven),
        IntRound::NearestEven
    );
    assert_eq!(
        IntRound::from(RoundingMode::TowardZero),
        IntRound::TowardZero
    );
    assert_eq!(
        IntRound::from(RoundingMode::TowardPositive),
        IntRound::TowardPositive
    );
    assert_eq!(
        IntRound::from(RoundingMode::TowardNegative),
        IntRound::TowardNegative
    );
    assert_eq!(IntRound::default(), IntRound::NearestEven);
}

// ---------------------------------------------------------------------------------------------
// Bit-level helpers: constants, abs/neg, classify
// ---------------------------------------------------------------------------------------------

#[test]
fn canonical_bit_patterns() {
    assert_eq!(F32::DEFAULT_NAN.to_bits(), 0x7fc0_0000);
    assert_eq!(F64::DEFAULT_NAN.to_bits(), 0x7ff8_0000_0000_0000);
    assert_eq!(F32::INFINITY.to_bits(), 0x7f80_0000);
    assert_eq!(F32::NEG_INFINITY.to_bits(), 0xff80_0000);
    assert_eq!(F64::INFINITY.to_bits(), 0x7ff0_0000_0000_0000);
    assert_eq!(F64::NEG_INFINITY.to_bits(), 0xfff0_0000_0000_0000);
    assert_eq!(F32::ONE.to_bits(), 1.0f32.to_bits());
    assert_eq!(F64::ONE.to_bits(), 1.0f64.to_bits());
    assert_eq!(F32::ZERO.to_bits(), 0.0f32.to_bits());
    assert_eq!(F32::NEG_ZERO.to_bits(), (-0.0f32).to_bits());
    assert_eq!(F32::MAX.to_primitive(), f32::MAX);
    assert_eq!(F32::MIN.to_primitive(), f32::MIN);
    assert_eq!(F64::MAX.to_primitive(), f64::MAX);
    assert_eq!(
        F32::MIN_POSITIVE_NORMAL.to_bits(),
        f32::MIN_POSITIVE.to_bits()
    );
    assert_eq!(
        F64::MIN_POSITIVE_NORMAL.to_bits(),
        f64::MIN_POSITIVE.to_bits()
    );
    assert_eq!(
        F32::MIN_POSITIVE_SUBNORMAL.to_primitive(),
        f32::from_bits(1)
    );
    assert_eq!(F32::EPSILON.to_primitive(), f32::EPSILON);
    assert_eq!(F64::EPSILON.to_primitive(), f64::EPSILON);
    assert_eq!(F32::format(), Format::F32);
    assert_eq!(F64::format(), Format::F64);
    assert_eq!(Format::F32.width(), 32);
    assert_eq!(Format::F64.width(), 64);
    assert_eq!(Format::F32.sig_bits(), 24);
    assert_eq!(Format::F64.sig_bits(), 53);
    assert_eq!(Format::F32.bias(), 127);
    assert_eq!(Format::F64.bias(), 1023);
}

#[test]
fn abs_neg_are_bit_exact() {
    let cases: [(u32, u32, u32); 8] = [
        (0x3f80_0000, 0x3f80_0000, 0xbf80_0000),
        (0xbf80_0000, 0x3f80_0000, 0x3f80_0000),
        (0x0000_0000, 0x0000_0000, 0x8000_0000),
        (0x8000_0000, 0x0000_0000, 0x0000_0000),
        (0x7f80_0000, 0x7f80_0000, 0xff80_0000),
        (0x7fc0_1234, 0x7fc0_1234, 0xffc0_1234),
        (0xffa0_0001, 0x7fa0_0001, 0x7fa0_0001),
        (0x0000_0001, 0x0000_0001, 0x8000_0001),
    ];
    for (v, abs, neg) in cases {
        assert_eq!(f32b(v).abs().to_bits(), abs, "abs of {v:#010x}");
        assert_eq!(f32b(v).neg().to_bits(), neg, "neg of {v:#010x}");
        assert!(!f32b(abs).is_sign_negative());
    }
    let d = 0xfff8_0000_0000_0001u64;
    assert_eq!(f64b(d).abs().to_bits(), 0x7ff8_0000_0000_0001);
    assert_eq!(f64b(d).neg().to_bits(), 0x7ff8_0000_0000_0001);
    assert_eq!(f64b(0x7ff8_0000_0000_0001).neg().to_bits(), d);
}

#[test]
fn classify_edge_table() {
    let cases: [(u32, FpClass); 12] = [
        (0xff80_0000, FpClass::NegativeInfinity),
        (0xff7f_ffff, FpClass::NegativeNormal),
        (0x8000_0001, FpClass::NegativeSubnormal),
        (0x8000_0000, FpClass::NegativeZero),
        (0x0000_0000, FpClass::PositiveZero),
        (0x0000_0001, FpClass::PositiveSubnormal),
        (0x0080_0000, FpClass::PositiveNormal),
        (0x7f7f_ffff, FpClass::PositiveNormal),
        (0x7f80_0000, FpClass::PositiveInfinity),
        (0x7f80_0001, FpClass::SignalingNan),
        (0x7fc0_0000, FpClass::QuietNan),
        (0xffc0_0000, FpClass::QuietNan),
    ];
    for (bits, class) in cases {
        let v = f32b(bits);
        assert_eq!(v.classify(), class, "classify {bits:#010x}");
        assert_eq!(v.classify_bits(), class.bit());
        assert_eq!(v.classify_bits().count_ones(), 1);
    }
    assert_eq!(FpClass::NegativeInfinity.bit(), 1);
    assert_eq!(FpClass::QuietNan.bit(), 1 << 9);
}

#[test]
fn classify_sampled_matches_host_predicates() {
    let mut rng = Rng::new(0x5eed_0001);
    for _ in 0..100_000 {
        let bits = rng.next_u32();
        let v = f32b(bits);
        let host = f32::from_bits(bits);
        assert_eq!(v.is_nan(), host.is_nan(), "is_nan {bits:#010x}");
        assert_eq!(v.is_inf(), host.is_infinite(), "is_inf {bits:#010x}");
        assert_eq!(v.is_finite(), host.is_finite(), "is_finite {bits:#010x}");
        assert_eq!(v.is_zero(), host == 0.0, "is_zero {bits:#010x}");
        assert_eq!(
            v.is_sign_negative(),
            host.is_sign_negative(),
            "sign {bits:#010x}"
        );
        assert_eq!(v.is_normal(), host.is_normal(), "is_normal {bits:#010x}");
        assert_eq!(
            v.is_subnormal(),
            host.is_subnormal(),
            "is_subnormal {bits:#010x}"
        );
        if v.is_nan() {
            assert!(!v.is_zero() && !v.is_inf() && !v.is_finite());
            assert!(v.is_quiet_nan() != v.is_signaling_nan());
        }
    }
}

#[test]
fn abs_neg_sampled_are_bit_operations() {
    let mut rng = Rng::new(0x5eed_0002);
    for _ in 0..1_000_000 {
        let bits = rng.next_u32();
        let v = f32b(bits);
        assert_eq!(v.abs().to_bits(), bits & 0x7fff_ffff);
        assert_eq!(v.neg().to_bits(), bits ^ 0x8000_0000);
        assert_eq!(v.neg().neg().to_bits(), bits);
        assert_eq!(v.abs().abs().to_bits(), bits & 0x7fff_ffff);
    }
    for _ in 0..200_000 {
        let bits = rng.next_u64();
        let v = f64b(bits);
        assert_eq!(v.abs().to_bits(), bits & 0x7fff_ffff_ffff_ffff);
        assert_eq!(v.neg().to_bits(), bits ^ 0x8000_0000_0000_0000);
    }
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run with --ignored --release"]
fn abs_neg_classify_exhaustive_f32() {
    for bits in 0u32..=u32::MAX {
        let v = f32b(bits);
        assert_eq!(v.abs().to_bits(), bits & 0x7fff_ffff);
        assert_eq!(v.neg().to_bits(), bits ^ 0x8000_0000);
        let class = v.classify();
        let expect = match bits {
            0xff80_0000 => FpClass::NegativeInfinity,
            0x8000_0000 => FpClass::NegativeZero,
            0x0000_0000 => FpClass::PositiveZero,
            0x7f80_0000 => FpClass::PositiveInfinity,
            _ => {
                let exp = (bits >> 23) & 0xff;
                let frac = bits & 0x7f_ffff;
                let neg = bits & 0x8000_0000 != 0;
                if exp == 0xff {
                    if frac & 0x40_0000 != 0 {
                        FpClass::QuietNan
                    } else {
                        FpClass::SignalingNan
                    }
                } else if exp == 0 {
                    if neg {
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
        };
        assert_eq!(class, expect, "classify {bits:#010x}");
    }
}

// ---------------------------------------------------------------------------------------------
// Addition and subtraction
// ---------------------------------------------------------------------------------------------

#[test]
fn add_zero_sign_rules() {
    let pz = F32::ZERO;
    let nz = F32::NEG_ZERO;
    assert_eq!(pz.add(pz, NE).0, pz);
    assert_eq!(nz.add(nz, NE).0, nz);
    assert_eq!(pz.add(nz, NE).0, pz);
    assert_eq!(nz.add(pz, NE).0, pz);
    assert_eq!(pz.add(nz, RM).0, nz);
    assert_eq!(nz.add(pz, RZ).0, pz);
    assert_eq!(f32v(1.0).sub(f32v(1.0), NE).0, pz);
    assert_eq!(f32v(1.0).sub(f32v(1.0), RM).0, nz);
    assert_eq!(f32v(-1.0).add(f32v(1.0), NE).0, pz);
    assert_eq!(f32v(-1.0).add(f32v(1.0), RM).0, nz);
    assert_eq!(nz.sub(pz, NE).0, nz);
    assert_eq!(pz.sub(nz, NE).0, pz);
    // Exact zero sums raise nothing.
    assert!(f32v(1.0).sub(f32v(1.0), NE).1.is_empty());
    assert!(pz.add(nz, NE).1.is_empty());
}

#[test]
fn add_infinity_cases() {
    let inf = F32::INFINITY;
    let ninf = F32::NEG_INFINITY;
    assert_eq!(inf.add(inf, NE).0, inf);
    assert_eq!(ninf.add(ninf, NE).0, ninf);
    let (r, f) = inf.add(ninf, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = inf.sub(inf, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    assert_eq!(inf.add(f32v(1.0), NE).0, inf);
    assert_eq!(inf.sub(f32v(1.0), NE).0, inf);
    let (r, f) = f32v(1.0).add(ninf, NE);
    assert_eq!(r, ninf);
    assert!(f.is_empty());
    // Infinities of the same sign after negation: (-inf) - (-inf) is invalid too.
    assert_eq!(ninf.sub(ninf, NE).1, FpFlags::IOC);
}

#[test]
fn add_nan_propagation() {
    let q1 = f32b(0x7fc0_0001);
    let q2 = f32b(0x7fc0_0002);
    let s1 = f32b(0x7f80_0001);
    let s2 = f32b(0x7f80_0002);
    let negq = f32b(0xffc0_0003);
    // A quiet NaN propagates with its payload and sign, and raises nothing.
    let (r, f) = q1.add(f32v(1.0), NE);
    assert_eq!(r.to_bits(), 0x7fc0_0001);
    assert!(f.is_empty());
    let (r, _) = negq.add(f32v(1.0), NE);
    assert_eq!(r.to_bits(), 0xffc0_0003);
    // The first operand wins between two quiet NaNs.
    assert_eq!(q1.add(q2, NE).0.to_bits(), 0x7fc0_0001);
    assert_eq!(q2.add(q1, NE).0.to_bits(), 0x7fc0_0002);
    // Signalling NaNs are quieted and raise IOC; sNaN priority is a then b.
    let (r, f) = s1.add(f32v(1.0), NE);
    assert_eq!(r.to_bits(), 0x7fc0_0001);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = q1.add(s2, NE);
    assert_eq!(r.to_bits(), 0x7fc0_0002);
    assert_eq!(f, FpFlags::IOC);
    // FPCR.DN replaces every NaN result with the positive default NaN.
    assert_eq!(q1.add(q2, DN).0, F32::DEFAULT_NAN);
    assert_eq!(negq.add(negq, DN).0, F32::DEFAULT_NAN);
    assert_eq!(s1.add(f32v(1.0), DN).1, FpFlags::IOC);
    // Subtracting a NaN still propagates it.
    assert_eq!(f32v(1.0).sub(q1, NE).0.to_bits(), 0x7fc0_0001);
}

#[test]
fn add_rounding_ties_f32_all_modes() {
    // 1.0 + 2^-24 is exactly halfway between 1.0 and 1.0 + 2^-23.
    let one = f32v(1.0);
    let half = f32b(1.0f32.to_bits() - 1); // 1.0 - 2^-24, not the half ulp
    let _ = half;
    let tiny = f32v(2.0f32.powi(-24));
    assert_eq!(tiny.to_bits(), 0x3380_0000);
    assert_eq!(one.add(tiny, NE).0.to_bits(), 1.0f32.to_bits());
    assert_eq!(one.add(tiny, NE).1, FpFlags::IXC);
    assert_eq!(one.add(tiny, RZ).0.to_bits(), 1.0f32.to_bits());
    assert_eq!(one.add(tiny, RP).0.to_bits(), 0x3f80_0001);
    assert_eq!(one.add(tiny, RM).0.to_bits(), 1.0f32.to_bits());
    // Ties to even: 1.0 + 2^-24 rounds to 1.0 because its low bit is 0.
    assert_eq!(one.add(tiny, NE).0.to_bits(), 0x3f80_0000);
    // 1.0 + 2^-23 is exactly representable.
    let step = f32v(2.0f32.powi(-23));
    let (r, f) = one.add(step, NE);
    assert_eq!(r.to_bits(), 0x3f80_0001);
    assert!(f.is_empty());
    // 1.0 + 2^-25 is below the midpoint.
    let quarter = f32v(2.0f32.powi(-25));
    assert_eq!(one.add(quarter, NE).0.to_bits(), 0x3f80_0000);
    assert_eq!(one.add(quarter, RP).0.to_bits(), 0x3f80_0001);
    assert_eq!(one.add(quarter, RM).0.to_bits(), 0x3f80_0000);
    assert_eq!(one.add(quarter, RZ).0.to_bits(), 0x3f80_0000);
    // Negative mirrors: RM rounds the magnitude up, RP truncates.
    let neg_one = f32v(-1.0);
    assert_eq!(
        neg_one.add(f32v(-2.0f32.powi(-24)), NE).0.to_bits(),
        0xbf80_0000
    );
    assert_eq!(
        neg_one.add(f32v(-2.0f32.powi(-24)), RM).0.to_bits(),
        0xbf80_0001
    );
    assert_eq!(
        neg_one.add(f32v(-2.0f32.powi(-24)), RP).0.to_bits(),
        0xbf80_0000
    );
    // Ties to even picks the even neighbour.
    let even = f32b(0x3f80_0002);
    let odd_half = f32v(2.0f32.powi(-24));
    assert_eq!(even.add(odd_half, NE).0.to_bits(), 0x3f80_0002);
    let odd = f32b(0x3f80_0001);
    assert_eq!(odd.add(odd_half, NE).0.to_bits(), 0x3f80_0002);
}

#[test]
fn add_f64_rounding_ties() {
    let one = f64v(1.0);
    let half = f64v(2.0f64.powi(-53));
    assert_eq!(one.add(half, NE).0.to_bits(), 1.0f64.to_bits());
    assert_eq!(one.add(half, RP).0.to_bits(), 0x3ff0_0000_0000_0001);
    assert_eq!(one.add(half, RM).0.to_bits(), 1.0f64.to_bits());
    assert_eq!(one.add(half, NE).1, FpFlags::IXC);
    let step = f64v(2.0f64.powi(-52));
    assert!(one.add(step, NE).1.is_empty());
    assert_eq!(one.add(step, NE).0.to_bits(), 0x3ff0_0000_0000_0001);
}

#[test]
fn add_overflow_modes() {
    let max = F32::MAX;
    let neg_max = F32::MIN;
    for (env, expect_pos, expect_neg) in [
        (NE, F32::INFINITY, F32::NEG_INFINITY),
        (RZ, F32::MAX, F32::MIN),
        (RP, F32::INFINITY, F32::MIN),
        (RM, F32::MAX, F32::NEG_INFINITY),
    ] {
        let (r, f) = max.add(max, env);
        assert_eq!(r, expect_pos, "positive overflow {:?}", env.rm);
        assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
        let (r, f) = neg_max.add(neg_max, env);
        assert_eq!(r, expect_neg, "negative overflow {:?}", env.rm);
        assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
        // Subtraction overflows symmetrically.
        let (r, _) = max.sub(neg_max, env);
        assert_eq!(r, expect_pos);
    }
    // f64 too.
    let (r, f) = F64::MAX.add(F64::MAX, NE);
    assert_eq!(r, F64::INFINITY);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
}

#[test]
fn add_underflow_and_subnormal_flags() {
    let min_sub = F32::MIN_POSITIVE_SUBNORMAL;
    // Adding zero to a subnormal is exact.
    let (r, f) = min_sub.add(F32::ZERO, NE);
    assert_eq!(r, min_sub);
    assert!(f.is_empty());
    // Half of the smallest subnormal underflows to zero, inexactly.
    let (r, f) = min_sub.div(f32v(2.0), NE);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
    // Directed rounding up rescues the smallest subnormal.
    let (r, f) = min_sub.div(f32v(2.0), RP);
    assert_eq!(r, min_sub);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
    let (r, f) = min_sub.div(f32v(2.0), RM);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
    let (r, _) = min_sub.div(f32v(2.0), RZ);
    assert_eq!(r, F32::ZERO);
    // A normal tiny result that is exactly representable as a subnormal raises nothing.
    let tiny = f32v(f32::MIN_POSITIVE / 2.0);
    assert!(tiny.is_subnormal());
    let (r, f) = tiny.mul(f32v(1.0), NE);
    assert_eq!(r, tiny);
    assert!(f.is_empty());
    // Subnormal plus subnormal can round exactly.
    let (r, f) = min_sub.add(min_sub, NE);
    assert_eq!(r.to_bits(), 2);
    assert!(f.is_empty());
}

#[test]
fn add_inexact_flag_table() {
    let cases = [
        (f32v(1.0), f32v(2.0), false),
        (f32v(1.0), f32v(2.0f32.powi(-30)), true),
        (f32v(1.0), f32v(2.0f32.powi(-23)), false),
    ];
    for (a, b, inexact) in cases {
        let (_, f) = a.add(b, NE);
        assert_eq!(f.contains(FpFlags::IXC), inexact, "{:?} + {:?}", a, b);
    }
    // 1/3 is inexact in both formats.
    assert_eq!(f32v(1.0).div(f32v(3.0), NE).1, FpFlags::IXC);
    assert_eq!(f64v(1.0).div(f64v(3.0), NE).1, FpFlags::IXC);
}

#[test]
fn fz_input_flush_sets_idc() {
    let min_sub = F32::MIN_POSITIVE_SUBNORMAL;
    let (r, f) = min_sub.add(f32v(1.0), FZ);
    assert_eq!(r, f32v(1.0));
    assert_eq!(f, FpFlags::IDC);
    // Two flushed subnormals add to exactly zero with only IDC.
    let (r, f) = min_sub.add(min_sub, FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::IDC);
    // Both inputs flushed still raises IDC once.
    assert_eq!(f.bits(), FpFlags::IDC.bits());
    // Without FZ the same addition is exact.
    assert!(min_sub.add(min_sub, NE).1.is_empty());
}

#[test]
fn fz_flushes_tiny_results() {
    // MIN_POSITIVE * 0.5 is exactly the largest subnormal: normal inputs, tiny result.
    let (r, f) = f32v(f32::MIN_POSITIVE).mul(f32v(0.5), FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC);
    // A negative tiny result is flushed to -0.
    let (r, f) = f32v(-f32::MIN_POSITIVE).mul(f32v(0.5), FZ);
    assert_eq!(r, F32::NEG_ZERO);
    assert_eq!(f, FpFlags::UFC);
    // Flush-to-zero raises Underflow only, even when the flushed result was inexact
    // (FPRoundBase flushes before rounding and does not report Inexact).
    let (r, f) = f32v(f32::MIN_POSITIVE).div(f32v(3.0), FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC);
}

#[test]
fn add_random_f64_matches_host() {
    let mut rng = Rng::new(0x0add_0000_0000_0001);
    let mut checked = 0u32;
    for _ in 0..100_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f64b(a).add(f64b(b), NE);
        let expect = fa + fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} + {fb:e}");
        checked += 1;
    }
    assert!(checked > 90_000);
}

#[test]
fn add_random_f32_matches_host() {
    let mut rng = Rng::new(0x0add_0000_0000_0002);
    let mut checked = 0u32;
    for _ in 0..100_000 {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f32b(a).add(f32b(b), NE);
        let expect = fa + fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} + {fb:e}");
        checked += 1;
    }
    assert!(checked > 90_000);
}

#[test]
fn sub_random_f64_matches_host() {
    let mut rng = Rng::new(0x0add_0000_0000_0003);
    for _ in 0..100_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f64b(a).sub(f64b(b), NE);
        let expect = fa - fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} - {fb:e}");
    }
}

#[test]
fn sub_random_f32_matches_host() {
    let mut rng = Rng::new(0x0add_0000_0000_0004);
    for _ in 0..100_000 {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f32b(a).sub(f32b(b), NE);
        let expect = fa - fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} - {fb:e}");
    }
}

#[test]
fn add_random_near_equal_cancellation() {
    // Force cancellation: a - b where b is a perturbed copy of a.
    let mut rng = Rng::new(0x0add_0000_0000_0005);
    for _ in 0..50_000 {
        let a = rng.next_u64() & 0x7fef_ffff_ffff_ffff;
        let fa = f64::from_bits(a);
        if !fa.is_finite() {
            continue;
        }
        let delta = (rng.next_u64() >> 40) & 0xffff;
        let b = a.wrapping_add(delta);
        let fb = f64::from_bits(b);
        if !fb.is_finite() {
            continue;
        }
        let (r, _) = f64b(a).sub(f64b(b), NE);
        let expect = fa - fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} - {fb:e}");
    }
}

// ---------------------------------------------------------------------------------------------
// Multiplication
// ---------------------------------------------------------------------------------------------

#[test]
fn mul_special_cases() {
    let inf = F32::INFINITY;
    let (r, f) = F32::ZERO.mul(inf, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = F32::NEG_ZERO.mul(inf, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    assert_eq!(F32::ZERO.mul(f32v(2.0), NE).0, F32::ZERO);
    assert_eq!(F32::NEG_ZERO.mul(f32v(2.0), NE).0, F32::NEG_ZERO);
    assert_eq!(F32::NEG_ZERO.mul(f32v(-2.0), NE).0, F32::ZERO);
    assert_eq!(inf.mul(f32v(2.0), NE).0, inf);
    assert_eq!(F32::NEG_INFINITY.mul(f32v(-2.0), NE).0, inf);
    let q = f32b(0x7fc0_0005);
    let (r, f) = q.mul(f32v(0.0), NE);
    assert_eq!(r.to_bits(), 0x7fc0_0005);
    assert!(f.is_empty());
    let (r, f) = f32b(0xff80_0005).mul(f32v(1.0), NE);
    assert_eq!(r.to_bits(), 0xffc0_0005);
    assert_eq!(f, FpFlags::IOC);
}

#[test]
fn mul_random_f64_matches_host() {
    let mut rng = Rng::new(0x0bad_0000_0000_0001);
    for _ in 0..100_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f64b(a).mul(f64b(b), NE);
        let expect = fa * fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} * {fb:e}");
    }
}

#[test]
fn mul_random_f32_matches_host() {
    let mut rng = Rng::new(0x0bad_0000_0000_0002);
    for _ in 0..100_000 {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f32b(a).mul(f32b(b), NE);
        let expect = fa * fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} * {fb:e}");
    }
}

#[test]
fn mul_overflow_and_underflow_flags() {
    let (r, f) = F32::MAX.mul(F32::MAX, NE);
    assert_eq!(r, F32::INFINITY);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    let (r, f) = F32::MAX.mul(f32v(2.0), RZ);
    assert_eq!(r, F32::MAX);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.mul(f32v(0.5), NE);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
    // Exact subnormal product.
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.mul(f32v(1.0), NE);
    assert_eq!(r, F32::MIN_POSITIVE_SUBNORMAL);
    assert!(f.is_empty());
    let (r, f) = F64::MAX.mul(f64v(2.0), NE);
    assert_eq!(r, F64::INFINITY);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
}

#[test]
fn mul_exact_powers_of_two() {
    let mut v = f32v(1.0);
    for _ in 0..20 {
        v = v.mul(f32v(2.0), NE).0;
    }
    assert_eq!(v.to_primitive(), 2.0f32.powi(20));
    let mut w = f64v(1.0);
    for _ in 0..40 {
        w = w.mul(f64v(0.5), NE).0;
    }
    assert_eq!(w.to_primitive(), 2.0f64.powi(-40));
    assert!(w.mul(f64v(2.0), NE).1.is_empty());
}

// ---------------------------------------------------------------------------------------------
// Division
// ---------------------------------------------------------------------------------------------

#[test]
fn div_special_cases() {
    let inf = F32::INFINITY;
    let (r, f) = F32::ZERO.div(F32::ZERO, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = inf.div(inf, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = f32v(1.0).div(F32::ZERO, NE);
    assert_eq!(r, inf);
    assert_eq!(f, FpFlags::DZC);
    let (r, f) = f32v(-1.0).div(F32::NEG_ZERO, NE);
    assert_eq!(r, inf);
    assert_eq!(f, FpFlags::DZC);
    let (r, f) = inf.div(F32::ZERO, NE);
    assert_eq!(r, inf);
    assert!(f.is_empty());
    assert_eq!(f32v(1.0).div(inf, NE).0, F32::ZERO);
    assert_eq!(f32v(-1.0).div(inf, NE).0, F32::NEG_ZERO);
    assert_eq!(F32::ZERO.div(f32v(-3.0), NE).0, F32::NEG_ZERO);
    assert_eq!(inf.div(f32v(-2.0), NE).0, F32::NEG_INFINITY);
    let q = f32b(0x7fc0_0007);
    assert_eq!(q.div(f32v(0.0), NE).0, q);
    assert_eq!(f32v(1.0).div(q, NE).0, q);
    assert_eq!(f32b(0x7f80_0007).div(f32v(1.0), NE).1, FpFlags::IOC);
}

#[test]
fn div_random_f64_matches_host() {
    let mut rng = Rng::new(0x0d17_0000_0000_0001);
    for _ in 0..100_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f64b(a).div(f64b(b), NE);
        let expect = fa / fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} / {fb:e}");
    }
}

#[test]
fn div_random_f32_matches_host() {
    let mut rng = Rng::new(0x0d17_0000_0000_0002);
    for _ in 0..100_000 {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let (r, _) = f32b(a).div(f32b(b), NE);
        let expect = fa / fb;
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} / {fb:e}");
    }
}

#[test]
fn div_rounding_and_flags() {
    let (r, f) = f32v(1.0).div(f32v(3.0), NE);
    assert_eq!(r.to_bits(), (1.0f32 / 3.0).to_bits());
    assert_eq!(f, FpFlags::IXC);
    let nearest = f32v(1.0).div(f32v(3.0), NE).0;
    let nearest_is_above = f64::from(nearest.to_primitive()) > 1.0 / 3.0;
    let (rp, frp) = f32v(1.0).div(f32v(3.0), RP);
    let (rm, frm) = f32v(1.0).div(f32v(3.0), RM);
    if nearest_is_above {
        assert_eq!(rp, nearest);
        assert_eq!(rm.to_bits(), nearest.to_bits() - 1);
    } else {
        assert_eq!(rp.to_bits(), nearest.to_bits() + 1);
        assert_eq!(rm, nearest);
    }
    assert_eq!(frp, FpFlags::IXC);
    assert_eq!(frm, FpFlags::IXC);
    // Exact division raises nothing.
    let (r, f) = f32v(1.0).div(f32v(4.0), NE);
    assert_eq!(r.to_primitive(), 0.25);
    assert!(f.is_empty());
    // Subnormal quotient.
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.div(f32v(4.0), NE);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
    // f64 ties: 1/2^1075 (half the smallest subnormal) rounds to zero.
    let (r, f) = F64::MIN_POSITIVE_SUBNORMAL.div(f64v(2.0), NE);
    assert_eq!(r, F64::ZERO);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
}

#[test]
fn div_subnormal_inputs_are_exact_without_fz() {
    let min_sub = F64::MIN_POSITIVE_SUBNORMAL;
    let (r, f) = min_sub.div(f64v(1.0), NE);
    assert_eq!(r, min_sub);
    assert!(f.is_empty());
    let (r, f) = min_sub.div(min_sub, NE);
    assert_eq!(r, F64::ONE);
    assert!(f.is_empty());
    let (r, f) = min_sub.mul(F64::ONE, NE);
    assert_eq!(r, min_sub);
    assert!(f.is_empty());
}

// ---------------------------------------------------------------------------------------------
// Square root
// ---------------------------------------------------------------------------------------------

#[test]
fn sqrt_special_cases() {
    assert_eq!(f32v(4.0).sqrt(NE).0, f32v(2.0));
    assert!(f32v(4.0).sqrt(NE).1.is_empty());
    assert_eq!(f32v(0.0).sqrt(NE).0, F32::ZERO);
    assert_eq!(F32::NEG_ZERO.sqrt(NE).0, F32::NEG_ZERO);
    assert_eq!(F32::INFINITY.sqrt(NE).0, F32::INFINITY);
    let (r, f) = f32v(-1.0).sqrt(NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    let q = f32b(0x7fc0_0009);
    assert_eq!(q.sqrt(NE).0, q);
    assert!(q.sqrt(NE).1.is_empty());
    let (r, f) = f32b(0x7f80_0009).sqrt(NE);
    assert_eq!(r.to_bits(), 0x7fc0_0009);
    assert_eq!(f, FpFlags::IOC);
    // Exact square root of the smallest subnormal.
    let (r, f) = F64::MIN_POSITIVE_SUBNORMAL.sqrt(NE);
    assert_eq!(r.to_bits(), 2.0f64.powi(-537).to_bits());
    assert!(f.is_empty());
}

#[test]
fn sqrt_flags_and_rounding() {
    let (r, f) = f32v(2.0).sqrt(NE);
    assert_eq!(r.to_bits(), 2.0f32.sqrt().to_bits());
    assert_eq!(f, FpFlags::IXC);
    let (r, f) = f64v(2.0).sqrt(NE);
    assert_eq!(r.to_bits(), 2.0f64.sqrt().to_bits());
    assert_eq!(f, FpFlags::IXC);
    // The square root of an exact square is exact.
    let (r, f) = f32v(1.5625e-2).sqrt(NE);
    assert_eq!(r.to_primitive(), 0.125);
    assert!(f.is_empty());
    // FZ flushes a subnormal input, raising IDC only.
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.sqrt(FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::IDC);
}

#[test]
fn sqrt_sampled_f32_matches_host() {
    let mut rng = Rng::new(0x5c47_0000_0000_0001);
    let mut checked = 0u32;
    for _ in 0..1_000_000 {
        let bits = rng.next_u32();
        let v = f32::from_bits(bits);
        if v.is_nan() || v.is_sign_negative() {
            continue;
        }
        let (r, _) = f32b(bits).sqrt(NE);
        let expect = v.sqrt();
        assert_eq!(r.to_bits(), expect.to_bits(), "sqrt({v:e})");
        checked += 1;
    }
    assert!(checked > 400_000);
}

#[test]
fn sqrt_sampled_f64_matches_host() {
    let mut rng = Rng::new(0x5c47_0000_0000_0002);
    let mut checked = 0u32;
    for _ in 0..200_000 {
        let bits = rng.next_u64();
        let v = f64::from_bits(bits);
        if v.is_nan() || v.is_sign_negative() {
            continue;
        }
        let (r, _) = f64b(bits).sqrt(NE);
        let expect = v.sqrt();
        assert_eq!(r.to_bits(), expect.to_bits(), "sqrt({v:e})");
        checked += 1;
    }
    assert!(checked > 90_000);
}

#[test]
#[ignore = "exhaustive over 2^32 inputs; run with --ignored --release"]
fn sqrt_exhaustive_f32() {
    for bits in 0u32..=u32::MAX {
        let v = f32::from_bits(bits);
        if v.is_nan() || v.is_sign_negative() {
            continue;
        }
        let (r, _) = f32b(bits).sqrt(NE);
        assert_eq!(r.to_bits(), v.sqrt().to_bits(), "sqrt({v:e})");
    }
}

// ---------------------------------------------------------------------------------------------
// Fused multiply-add
// ---------------------------------------------------------------------------------------------

#[test]
fn fma_special_cases() {
    let inf = F32::INFINITY;
    let ninf = F32::NEG_INFINITY;
    // 0 * inf is invalid when the addend is not a NaN.
    let (r, f) = F32::ZERO.fma(inf, f32v(1.0), NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    // The architecture orders fused NaNs (addend, multiplicand, multiplier), so a quiet NaN
    // addend is propagated over a NaN product. An infinity times zero with a quiet NaN addend
    // is still an invalid operation and returns the default NaN (FPProcessNaNs3).
    let q = f32b(0x7fc0_000b);
    let (r, f) = F32::ZERO.fma(inf, q, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    // Without the infinity-times-zero case the addend payload propagates.
    let (r, f) = f32v(1.0).fma(f32v(2.0), q, NE);
    assert_eq!(r, q);
    assert!(f.is_empty());
    // inf * 1 + (-inf) is invalid.
    let (r, f) = inf.fma(f32v(1.0), ninf, NE);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    // inf * 1 + inf is the infinity.
    assert_eq!(inf.fma(f32v(1.0), inf, NE).0, inf);
    assert_eq!(inf.fma(f32v(-1.0), ninf, NE).0, F32::NEG_INFINITY);
    // NaN priority for a fused operation is (addend, multiplicand, multiplier) with signalling
    // NaNs first, which is the order FPProcessNaNs3 uses for a fused multiply-add.
    let qa = f32b(0x7fc0_0011);
    let qb = f32b(0x7fc0_0012);
    let qc = f32b(0x7fc0_0013);
    let sc = f32b(0x7f80_0014);
    assert_eq!(qa.fma(qb, qc, NE).0, qc);
    assert_eq!(f32v(1.0).fma(qb, qc, NE).0, qc);
    assert_eq!(f32v(1.0).fma(f32v(1.0), qc, NE).0, qc);
    assert_eq!(qa.fma(qb, f32v(1.0), NE).0, qa);
    assert_eq!(qa.fma(f32v(1.0), f32v(1.0), NE).0, qa);
    assert_eq!(qa.fma(qb, sc, NE).0.to_bits(), 0x7fc0_0014);
    assert_eq!(qa.fma(qb, sc, NE).1, FpFlags::IOC);
    // Zero product and zero addend: sign is the AND of the signs.
    assert_eq!(F32::ZERO.fma(F32::NEG_ZERO, F32::ZERO, NE).0, F32::ZERO);
    assert_eq!(
        F32::ZERO.fma(F32::NEG_ZERO, F32::NEG_ZERO, NE).0,
        F32::NEG_ZERO
    );
    assert_eq!(
        F32::NEG_ZERO.fma(F32::ZERO, F32::NEG_ZERO, NE).0,
        F32::NEG_ZERO
    );
    assert_eq!(F32::NEG_ZERO.fma(F32::ZERO, F32::ZERO, NE).0, F32::ZERO);
    // Zero product with a finite addend returns the addend exactly.
    assert_eq!(F32::ZERO.fma(f32v(5.0), f32v(3.0), NE).0, f32v(3.0));
    // Cancellation to zero honours the rounding mode.
    assert_eq!(f32v(1.0).fma(f32v(1.0), f32v(-1.0), NE).0, F32::ZERO);
    assert_eq!(f32v(1.0).fma(f32v(1.0), f32v(-1.0), RM).0, F32::NEG_ZERO);
}

#[test]
fn fma_flushed_addend_reports_idc() {
    // The fused path flushes a, b and c before it rounds. A flushed addend with a nonzero
    // product reaches the final round_pack, which used to return its own flags alone and lose
    // the IDC. qemu-aarch64 8.2.2 reports 0x80 for these inputs with FPCR.FZ set.
    let fz = NE.flushing(true);
    let (r, f) = f32v(1.0).fma(f32v(1.0), F32::MIN_POSITIVE_SUBNORMAL, fz);
    assert_eq!(r, f32v(1.0));
    assert_eq!(f, FpFlags::IDC);
    let (r, f) = f64v(1.0).fma(f64v(1.0), F64::MIN_POSITIVE_SUBNORMAL, fz);
    assert_eq!(r, f64v(1.0));
    assert_eq!(f, FpFlags::IDC);
    // FPCR.FZ16 selects the binary16 flush, on the same final-rounding path.
    let fz16 = NE.flushing16(true);
    let (r, f) = f16b(0x3c00).fma(f16b(0x3c00), f16b(0x0001), fz16);
    assert_eq!(r.to_bits(), 0x3c00);
    assert_eq!(f, FpFlags::IDC);
    // Without the flush the same addend is kept and the sum is inexact instead.
    let (r, f) = f32v(1.0).fma(f32v(1.0), F32::MIN_POSITIVE_SUBNORMAL, NE);
    assert_eq!(r, f32v(1.0));
    assert_eq!(f, FpFlags::IXC);
}

#[test]
fn fma_single_rounding_differs_from_mul_add() {
    // (1 + 2^-52) * (1 - 2^-52) - 1 = -2^-104 exactly, which only fma produces.
    let a = f64v(1.0 + 2.0f64.powi(-52));
    let b = f64v(1.0 - 2.0f64.powi(-52));
    let (r, f) = a.fma(b, f64v(-1.0), NE);
    assert_eq!(r.to_bits(), (-(2.0f64.powi(-104))).to_bits());
    // The fused result is exact, so fma raises nothing here.
    assert!(f.is_empty());
    let separate = a.mul(b, NE).0.add(f64v(-1.0), NE).0;
    assert_eq!(separate, F64::ZERO);
    // The same with a zero addend must round the product once.
    let (r, f) = a.fma(b, F64::ZERO, NE);
    assert_eq!(r, a.mul(b, NE).0);
    assert_eq!(f, FpFlags::IXC);
}

#[test]
fn fma_cancellation_and_subnormals() {
    // Product exactly cancels a normal addend.
    let (r, f) = f64v(3.0).fma(f64v(1.0), f64v(-3.0), NE);
    assert_eq!(r, F64::ZERO);
    assert!(f.is_empty());
    // Subnormal result from a product plus addend.
    let (r, f) = F64::MIN_POSITIVE_SUBNORMAL.fma(F64::ONE, F64::ZERO, NE);
    assert_eq!(r, F64::MIN_POSITIVE_SUBNORMAL);
    assert!(f.is_empty());
    // Overflow via fma.
    let (r, f) = F64::MAX.fma(f64v(2.0), F64::ZERO, NE);
    assert_eq!(r, F64::INFINITY);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    // Underflow with a tiny product and no addend.
    let (r, f) = F64::MIN_POSITIVE_SUBNORMAL.fma(f64v(0.5), F64::ZERO, NE);
    assert_eq!(r, F64::ZERO);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
    // Cancellation against an addend 1 ulp below 1 leaves exactly that ulp.
    let c = f64v(-1.0 + 2.0f64.powi(-52));
    let (r, f) = f64v(1.0).fma(f64v(1.0), c, NE);
    assert_eq!(r.to_bits(), 2.0f64.powi(-52).to_bits());
    assert!(f.is_empty());
}

#[test]
fn fma_random_f64_matches_host() {
    let mut rng = Rng::new(0x0f0a_0000_0000_0001);
    let mut checked = 0u32;
    for _ in 0..100_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let c = rng.next_u64();
        let (fa, fb, fc) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
        if fa.is_nan() || fb.is_nan() || fc.is_nan() {
            continue;
        }
        // Avoid the implementation-defined 0 * inf + qNaN corner (not exercised here).
        let (r, _) = f64b(a).fma(f64b(b), f64b(c), NE);
        let expect = fa.mul_add(fb, fc);
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} * {fb:e} + {fc:e}");
        checked += 1;
    }
    assert!(checked > 90_000);
}

#[test]
fn fma_random_f32_matches_host() {
    let mut rng = Rng::new(0x0f0a_0000_0000_0002);
    let mut checked = 0u32;
    for _ in 0..100_000 {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let c = rng.next_u32();
        let (fa, fb, fc) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(c));
        if fa.is_nan() || fb.is_nan() || fc.is_nan() {
            continue;
        }
        let (r, _) = f32b(a).fma(f32b(b), f32b(c), NE);
        let expect = fa.mul_add(fb, fc);
        assert_eq!(r.to_bits(), expect.to_bits(), "{fa:e} * {fb:e} + {fc:e}");
        checked += 1;
    }
    assert!(checked > 90_000);
}

#[test]
fn fma_random_close_products() {
    // Force near-cancellation between product and addend, the hardest fma path.
    let mut rng = Rng::new(0x0f0a_0000_0000_0003);
    for _ in 0..100_000 {
        let a = f64::from_bits(rng.next_u64() & 0x3ff0_0000_0000_0000 | 0x3ff0_0000_0000_0000);
        let b = f64::from_bits(rng.next_u64() & 0x3ff0_0000_0000_0000 | 0x3ff0_0000_0000_0000);
        let c_bits = rng.next_u64() & 0xbff0_0000_0000_0000;
        let c = f64::from_bits(c_bits | 0x3ff0_0000_0000_0000);
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            continue;
        }
        let (r, _) = f64v(a).fma(f64v(b), f64v(c), NE);
        let expect = a.mul_add(b, c);
        assert_eq!(r.to_bits(), expect.to_bits(), "{a:e} * {b:e} + {c:e}");
    }
}

// ---------------------------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------------------------

#[test]
fn compare_edge_table() {
    use core::cmp::Ordering;
    assert_eq!(f32v(1.0).compare(f32v(1.0), NE).0, Some(Ordering::Equal));
    assert_eq!(f32v(-0.0).compare(f32v(0.0), NE).0, Some(Ordering::Equal));
    assert_eq!(f32v(0.0).compare(f32v(-0.0), NE).0, Some(Ordering::Equal));
    assert_eq!(f32v(1.0).compare(f32v(2.0), NE).0, Some(Ordering::Less));
    assert_eq!(f32v(2.0).compare(f32v(1.0), NE).0, Some(Ordering::Greater));
    assert_eq!(f32v(-2.0).compare(f32v(-1.0), NE).0, Some(Ordering::Less));
    assert_eq!(
        f32v(f32::INFINITY).compare(f32v(f32::MAX), NE).0,
        Some(Ordering::Greater)
    );
    assert_eq!(
        f32v(f32::NEG_INFINITY).compare(f32v(f32::MIN), NE).0,
        Some(Ordering::Less)
    );
    assert_eq!(
        f32v(f32::NEG_INFINITY)
            .compare(f32v(f32::NEG_INFINITY), NE)
            .0,
        Some(Ordering::Equal)
    );
    assert_eq!(f32v(0.0).compare(f32v(1e-45), NE).0, Some(Ordering::Less));
    assert_eq!(
        f64v(1.0).compare(f64v(1.0 + f64::EPSILON), NE).0,
        Some(Ordering::Less)
    );
    assert!(f32v(1.0).compare(f32v(1.0), NE).1.is_empty());
}

#[test]
fn compare_nan_flags() {
    let q = f32b(0x7fc0_0001);
    let s = f32b(0x7f80_0001);
    let one = f32v(1.0);
    assert_eq!(one.compare(q, NE).0, None);
    assert!(one.compare(q, NE).1.is_empty());
    assert_eq!(q.compare(one, NE).1, FpFlags::empty());
    assert_eq!(one.compare(s, NE).1, FpFlags::IOC);
    assert_eq!(s.compare(q, NE).1, FpFlags::IOC);
    // The signalling variant raises Invalid Operation for quiet NaNs too.
    assert_eq!(one.compare_signaling(q, NE).1, FpFlags::IOC);
    assert_eq!(one.compare_signaling(s, NE).1, FpFlags::IOC);
    assert_eq!(one.compare_signaling(one, NE).1, FpFlags::empty());
    assert_eq!(one.compare_signaling(q, NE).0, None);
}

#[test]
fn compare_helpers_match_ieee_predicates() {
    let one = f32v(1.0);
    let two = f32v(2.0);
    let q = f32b(0x7fc0_0001);
    assert!(one.compare_eq(one, NE).0);
    assert!(one.compare_ne(two, NE).0);
    assert!(one.compare_lt(two, NE).0);
    assert!(one.compare_le(one, NE).0);
    assert!(two.compare_gt(one, NE).0);
    assert!(two.compare_ge(one, NE).0);
    // Every ordered predicate is false for an unordered pair, inequality is true.
    assert!(!one.compare_eq(q, NE).0);
    assert!(one.compare_ne(q, NE).0);
    assert!(!one.compare_lt(q, NE).0);
    assert!(!one.compare_le(q, NE).0);
    assert!(!one.compare_gt(q, NE).0);
    assert!(!one.compare_ge(q, NE).0);
    assert!(!one.compare_lt(q, NE).1.contains(FpFlags::IOC));
    assert!(!q.compare_lt(s_to_q(), NE).0);
}

fn s_to_q() -> F32 {
    f32b(0x7fc0_0002)
}

#[test]
fn compare_random_matches_host() {
    let mut rng = Rng::new(0xc0de_0000_0000_0001);
    for _ in 0..100_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let expect = fa.partial_cmp(&fb);
        let (got, _) = f64b(a).compare(f64b(b), NE);
        assert_eq!(got, expect, "{fa:e} <=> {fb:e}");
    }
    for _ in 0..100_000 {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        if fa.is_nan() || fb.is_nan() {
            continue;
        }
        let expect = fa.partial_cmp(&fb);
        let (got, _) = f32b(a).compare(f32b(b), NE);
        assert_eq!(got, expect, "{fa:e} <=> {fb:e}");
    }
}

#[test]
fn compare_with_fz_flushes_subnormal_inputs() {
    let sub = F32::MIN_POSITIVE_SUBNORMAL;
    let (ord, flags) = sub.compare(F32::ZERO, FZ);
    assert_eq!(ord, Some(core::cmp::Ordering::Equal));
    assert_eq!(flags, FpFlags::IDC);
    let (ord, flags) = sub.compare(F32::ZERO, NE);
    assert_eq!(ord, Some(core::cmp::Ordering::Greater));
    assert!(flags.is_empty());
}

// ---------------------------------------------------------------------------------------------
// FMAX / FMIN / FMAXNM / FMINNM
// ---------------------------------------------------------------------------------------------

#[test]
fn minmax_nan_propagation() {
    let q1 = f32b(0x7fc0_0011);
    let q2 = f32b(0x7fc0_0012);
    let s1 = f32b(0x7f80_0013);
    let negq = f32b(0xffc0_0014);
    let one = f32v(1.0);
    // FMAX/FMIN propagate a quiet NaN operand, even when the other operand is numeric.
    assert_eq!(one.max(q1, NE).0, q1);
    assert_eq!(q1.max(one, NE).0, q1);
    assert_eq!(one.min(q1, NE).0, q1);
    assert_eq!(q1.min(one, NE).0, q1);
    assert_eq!(negq.max(one, NE).0, negq);
    // Two quiet NaNs: the first operand wins.
    assert_eq!(q1.max(q2, NE).0, q1);
    assert_eq!(q2.min(q1, NE).0, q2);
    // Signalling NaNs are quieted, keep their payload and sign, and raise Invalid Operation.
    let (r, f) = s1.max(one, NE);
    assert_eq!(r.to_bits(), 0x7fc0_0013);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = one.min(f32b(0xff80_0015), NE);
    assert_eq!(r.to_bits(), 0xffc0_0015);
    assert_eq!(f, FpFlags::IOC);
    // FPCR.DN replaces the propagated NaN.
    assert_eq!(one.max(q1, DN).0, F32::DEFAULT_NAN);
    // No Invalid Operation without a signalling NaN.
    assert!(one.max(q1, NE).1.is_empty());
}

#[test]
fn maxnum_minnum_semantics() {
    let q1 = f32b(0x7fc0_0021);
    let q2 = f32b(0x7fc0_0022);
    let s = f32b(0x7f80_0023);
    let three = f32v(3.0);
    let nz = F32::NEG_ZERO;
    // A single quiet NaN is replaced by the identity value, so the number wins.
    assert_eq!(q1.maxnum(three, NE).0, three);
    assert_eq!(three.maxnum(q1, NE).0, three);
    assert_eq!(q1.minnum(three, NE).0, three);
    assert_eq!(three.minnum(q1, NE).0, three);
    assert_eq!(q1.maxnum(F32::NEG_INFINITY, NE).0, F32::NEG_INFINITY);
    assert_eq!(q1.minnum(F32::INFINITY, NE).0, F32::INFINITY);
    // Both quiet NaNs still propagate the first one.
    assert_eq!(q1.maxnum(q2, NE).0, q1);
    assert_eq!(q1.minnum(q2, NE).0, q1);
    // A signalling NaN is not ignored: it is quieted and raises Invalid Operation.
    let (r, f) = s.maxnum(three, NE);
    assert_eq!(r.to_bits(), 0x7fc0_0023);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = three.minnum(s, NE);
    assert_eq!(r.to_bits(), 0x7fc0_0023);
    assert_eq!(f, FpFlags::IOC);
    // Zeros use the same rule as FMAX/FMIN.
    assert_eq!(nz.maxnum(F32::ZERO, NE).0, F32::ZERO);
    assert_eq!(F32::ZERO.minnum(nz, NE).0, nz);
}

#[test]
fn minmax_zero_signs() {
    let pz = F32::ZERO;
    let nz = F32::NEG_ZERO;
    assert_eq!(pz.max(nz, NE).0, pz);
    assert_eq!(nz.max(pz, NE).0, pz);
    assert_eq!(pz.min(nz, NE).0, nz);
    assert_eq!(nz.min(pz, NE).0, nz);
    assert_eq!(pz.maxnum(nz, NE).0, pz);
    assert_eq!(nz.minnum(pz, NE).0, nz);
    assert_eq!(nz.max(nz, NE).0, nz);
    assert_eq!(pz.min(pz, NE).0, pz);
    // Zero results raise nothing.
    assert!(pz.max(nz, NE).1.is_empty());
}

#[test]
fn minmax_random_matches_host() {
    let mut rng = Rng::new(0xc0de_0000_0000_0002);
    for _ in 0..100_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        if fa.is_nan() || fb.is_nan() || (fa == 0.0 && fb == 0.0) {
            continue;
        }
        let (mx, _) = f64b(a).max(f64b(b), NE);
        assert_eq!(mx.to_bits(), fa.max(fb).to_bits(), "max {fa:e} {fb:e}");
        let (mn, _) = f64b(a).min(f64b(b), NE);
        assert_eq!(mn.to_bits(), fa.min(fb).to_bits(), "min {fa:e} {fb:e}");
        let (mxn, _) = f64b(a).maxnum(f64b(b), NE);
        assert_eq!(mxn.to_bits(), fa.max(fb).to_bits());
        let (mnn, _) = f64b(a).minnum(f64b(b), NE);
        assert_eq!(mnn.to_bits(), fa.min(fb).to_bits());
    }
}

#[test]
fn minmax_equal_and_infinities() {
    assert_eq!(f32v(2.0).max(f32v(2.0), NE).0, f32v(2.0));
    assert_eq!(f32v(2.0).min(f32v(2.0), NE).0, f32v(2.0));
    let inf = F32::INFINITY;
    let ninf = F32::NEG_INFINITY;
    assert_eq!(inf.max(f32v(1.0), NE).0, inf);
    assert_eq!(inf.min(f32v(1.0), NE).0, f32v(1.0));
    assert_eq!(ninf.max(f32v(1.0), NE).0, f32v(1.0));
    assert_eq!(ninf.min(f32v(1.0), NE).0, ninf);
    assert_eq!(inf.max(ninf, NE).0, inf);
    assert_eq!(inf.min(ninf, NE).0, ninf);
    assert!(inf.max(f32v(1.0), NE).1.is_empty());
}

// ---------------------------------------------------------------------------------------------
// Round to integral
// ---------------------------------------------------------------------------------------------

#[test]
fn frintn_table() {
    let cases: [(f32, f32); 12] = [
        (1.5, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (-1.5, -2.0),
        (-2.5, -2.0),
        (0.5, 0.0),
        (-0.5, 0.0),
        (0.4, 0.0),
        (-0.4, 0.0),
        (2.0, 2.0),
        (-7.0, -7.0),
        (1e30, 1e30),
    ];
    for (input, expect) in cases {
        let (r, f) = f32v(input).frintn(NE);
        assert_eq!(r.to_primitive(), expect, "frintn({input})");
        assert!(f.is_empty(), "frintn({input}) raised {f:?}");
        // -0.4 and -0.5 round to -0, not +0.
        if input < 0.0 && expect == 0.0 {
            assert!(r.is_sign_negative(), "frintn({input}) sign");
        }
    }
    assert_eq!(f32v(-0.4).frintn(NE).0, F32::NEG_ZERO);
    assert_eq!(f32v(0.4).frintn(NE).0, F32::ZERO);
}

#[test]
fn frint_all_modes_f32() {
    // Positive 1.5: N=2, P=2, M=1, Z=1, A=2.
    assert_eq!(f32v(1.5).frintn(NE).0.to_primitive(), 2.0);
    assert_eq!(f32v(1.5).frintp(NE).0.to_primitive(), 2.0);
    assert_eq!(f32v(1.5).frintm(NE).0.to_primitive(), 1.0);
    assert_eq!(f32v(1.5).frintz(NE).0.to_primitive(), 1.0);
    assert_eq!(f32v(1.5).frinta(NE).0.to_primitive(), 2.0);
    // Negative 1.5: N=-2, P=-1, M=-2, Z=-1, A=-2.
    assert_eq!(f32v(-1.5).frintn(NE).0.to_primitive(), -2.0);
    assert_eq!(f32v(-1.5).frintp(NE).0.to_primitive(), -1.0);
    assert_eq!(f32v(-1.5).frintm(NE).0.to_primitive(), -2.0);
    assert_eq!(f32v(-1.5).frintz(NE).0.to_primitive(), -1.0);
    assert_eq!(f32v(-1.5).frinta(NE).0.to_primitive(), -2.0);
    // 0.5 rounds to 0 with ties-to-even but to 1 away from zero; -0.5 mirrors.
    assert_eq!(f32v(0.5).frintn(NE).0.to_primitive(), 0.0);
    assert_eq!(f32v(0.5).frinta(NE).0.to_primitive(), 1.0);
    assert_eq!(f32v(-0.5).frintn(NE).0, F32::NEG_ZERO);
    assert_eq!(f32v(-0.5).frinta(NE).0.to_primitive(), -1.0);
    // 0.4 with FRINTP is 1.
    assert_eq!(f32v(0.4).frintp(NE).0.to_primitive(), 1.0);
    assert_eq!(f32v(-0.4).frintm(NE).0.to_primitive(), -1.0);
    // f64 sanity.
    assert_eq!(f64v(2.5).frintn(NE).0.to_primitive(), 2.0);
    assert_eq!(f64v(-2.5).frinta(NE).0.to_primitive(), -3.0);
    assert_eq!(f64v(1.25).frintz(NE).0.to_primitive(), 1.0);
}

#[test]
fn frint_inexact_flags() {
    // FRINTN/P/M/Z/A never raise Inexact.
    for input in [1.5f32, -1.5, 0.4, -0.4, 1e20] {
        assert!(f32v(input).frintn(NE).1.is_empty(), "frintn {input}");
        assert!(f32v(input).frintp(NE).1.is_empty());
        assert!(f32v(input).frintm(NE).1.is_empty());
        assert!(f32v(input).frintz(NE).1.is_empty());
        assert!(f32v(input).frinta(NE).1.is_empty());
    }
    // FRINTX/FRINTI raise Inexact when the input is not integral.
    assert_eq!(f32v(1.5).frintx(NE).1, FpFlags::IXC);
    assert_eq!(f32v(-1.5).frinti(NE).1, FpFlags::IXC);
    assert!(f32v(2.0).frintx(NE).1.is_empty());
    assert!(f32v(1e30).frinti(NE).1.is_empty());
    // They use FPCR.RMode.
    let (r, _) = f32v(1.5).frintx(RP);
    assert_eq!(r.to_primitive(), 2.0);
    let (r, _) = f32v(-1.5).frintx(RM);
    assert_eq!(r.to_primitive(), -2.0);
    let (r, _) = f32v(1.5).frintx(RZ);
    assert_eq!(r.to_primitive(), 1.0);
    let (r, _) = f32v(1.5).frintx(NE);
    assert_eq!(r.to_primitive(), 2.0);
}

#[test]
fn frint_special_cases() {
    assert_eq!(F32::INFINITY.frintn(NE).0, F32::INFINITY);
    assert_eq!(F32::NEG_INFINITY.frintn(NE).0, F32::NEG_INFINITY);
    assert_eq!(F32::ZERO.frintn(NE).0, F32::ZERO);
    assert_eq!(F32::NEG_ZERO.frintn(NE).0, F32::NEG_ZERO);
    let q = f32b(0x7fc0_0031);
    assert_eq!(q.frintn(NE).0, q);
    assert!(q.frintn(NE).1.is_empty());
    let (r, f) = f32b(0x7f80_0032).frintx(NE);
    assert_eq!(r.to_bits(), 0x7fc0_0032);
    assert_eq!(f, FpFlags::IOC);
    assert_eq!(q.frintn(DN).0, F32::DEFAULT_NAN);
    // FZ flushes a subnormal input and raises only Input Denormal.
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.frintn(FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::IDC);
    // Subnormals round to signed zero without FZ.
    let (r, f) = f32v(-f32::MIN_POSITIVE).frintn(NE);
    assert_eq!(r, F32::NEG_ZERO);
    assert!(f.is_empty());
}

// ---------------------------------------------------------------------------------------------
// Integer to floating point
// ---------------------------------------------------------------------------------------------

#[test]
fn int_to_f32_boundaries() {
    assert_eq!(F32::from_i32(i32::MAX, NE).0.to_primitive(), 2147483648.0);
    assert_eq!(F32::from_i32(i32::MIN, NE).0.to_primitive(), -2147483648.0);
    assert_eq!(F32::from_u32(u32::MAX, NE).0.to_primitive(), 4294967296.0);
    assert_eq!(F32::from_i32(0, NE).0, F32::ZERO);
    assert_eq!(
        F32::from_i64(1i64 << 62, NE).0.to_primitive(),
        2.0f32.powi(62)
    );
    assert_eq!(
        F32::from_i64(i64::MIN, NE).0.to_primitive(),
        -9223372036854775808.0
    );
    assert_eq!(
        F32::from_u64(u64::MAX, NE).0.to_primitive(),
        18446744073709551616.0
    );
    // Powers of two are exact and raise nothing.
    let (r, f) = F32::from_u64(1u64 << 40, NE);
    assert_eq!(r.to_primitive(), 2.0f32.powi(40));
    assert!(f.is_empty());
    // Inexact conversions raise Inexact.
    assert_eq!(F32::from_u32(u32::MAX, NE).1, FpFlags::IXC);
    assert_eq!(F32::from_i32(16_777_217, NE).1, FpFlags::IXC);
}

#[test]
fn int_to_f64_exact_and_flags() {
    assert_eq!(
        F64::from_i64(i64::MIN, NE).0.to_primitive(),
        -9223372036854775808.0
    );
    assert_eq!(
        F64::from_u64(u64::MAX, NE).0.to_primitive(),
        18446744073709551616.0
    );
    // Every integer up to 2^53 is exact in binary64.
    let v = (1i64 << 53) - 1;
    let (r, f) = F64::from_i64(v, NE);
    assert_eq!(r.to_primitive(), v as f64);
    assert!(f.is_empty());
    assert_eq!(F64::from_i64(v + 2, NE).1, FpFlags::IXC);
    assert!(F64::from_i64(-v, NE).1.is_empty());
    // i64::MIN is exact (a power of two).
    assert!(F64::from_i64(i64::MIN, NE).1.is_empty());
}

#[test]
fn int_to_float_rounding_modes() {
    // u64::MAX is 2^64 - 1; binary32 has 24 significand bits, so the grid step at 2^64 is 2^40.
    let lower = 2.0f32.powi(64) - 2.0f32.powi(40);
    assert_eq!(
        F32::from_u64(u64::MAX, NE).0.to_primitive(),
        2.0f32.powi(64)
    );
    assert_eq!(F32::from_u64(u64::MAX, RZ).0.to_primitive(), lower);
    assert_eq!(
        F32::from_u64(u64::MAX, RP).0.to_primitive(),
        2.0f32.powi(64)
    );
    assert_eq!(F32::from_u64(u64::MAX, RM).0.to_primitive(), lower);
    // Negative values round toward -infinity in magnitude terms.
    let v = i64::MIN + 1; // -2^63 + 1, inexact in binary64? 2^63-1 needs 63 bits, so inexact.
    let (rn, _) = F64::from_i64(v, NE);
    let (rp, _) = F64::from_i64(v, RP);
    let (rm, _) = F64::from_i64(v, RM);
    // -(2^63 - 1) sits between -(2^63) and -(2^63 - 1024).
    assert_eq!(rn.to_primitive(), -9223372036854775808.0);
    assert_eq!(rp.to_primitive(), -9223372036854774784.0);
    assert_eq!(rm.to_primitive(), -9223372036854775808.0);
    // i32::MAX in binary32: exact grid at 2^31 is 2^7.
    assert_eq!(F32::from_i32(i32::MAX, NE).0.to_primitive(), 2147483648.0);
    assert_eq!(F32::from_i32(i32::MAX, RZ).0.to_primitive(), 2147483520.0);
    assert_eq!(F32::from_i32(i32::MAX, RM).0.to_primitive(), 2147483520.0);
    assert_eq!(F32::from_i32(-i32::MAX, RP).0.to_primitive(), -2147483520.0);
    assert_eq!(F32::from_i32(-i32::MAX, RZ).0.to_primitive(), -2147483520.0);
}

#[test]
fn int_to_float_random_matches_host() {
    let mut rng = Rng::new(0x1a2b_0000_0000_0001);
    for _ in 0..100_000 {
        let v = rng.next_u64() as i64;
        let (r32, _) = F32::from_i64(v, NE);
        assert_eq!(r32.to_bits(), (v as f32).to_bits(), "i64 {v} to f32");
        let (r64, _) = F64::from_i64(v, NE);
        assert_eq!(r64.to_bits(), (v as f64).to_bits(), "i64 {v} to f64");
    }
    for _ in 0..100_000 {
        let v = rng.next_u64();
        let (r32, _) = F32::from_u64(v, NE);
        assert_eq!(r32.to_bits(), (v as f32).to_bits(), "u64 {v} to f32");
        let (r64, _) = F64::from_u64(v, NE);
        assert_eq!(r64.to_bits(), (v as f64).to_bits(), "u64 {v} to f64");
        let w = rng.next_u32();
        assert_eq!(F32::from_u32(w, NE).0.to_bits(), (w as f32).to_bits());
        assert_eq!(F64::from_u32(w, NE).0.to_bits(), (w as f64).to_bits());
        let s = rng.next_u32() as i32;
        assert_eq!(F32::from_i32(s, NE).0.to_bits(), (s as f32).to_bits());
        assert_eq!(F64::from_i32(s, NE).0.to_bits(), (s as f64).to_bits());
    }
}

// ---------------------------------------------------------------------------------------------
// Floating point to integer
// ---------------------------------------------------------------------------------------------

#[test]
fn to_i32_boundaries() {
    assert_eq!(
        f64v(2147483647.0).to_i32(IntRound::TowardZero, NE).0,
        i32::MAX
    );
    assert_eq!(
        f64v(2147483648.0).to_i32(IntRound::TowardZero, NE).0,
        i32::MAX
    );
    assert_eq!(
        f64v(2147483648.0).to_i32(IntRound::TowardZero, NE).1,
        FpFlags::IOC
    );
    assert_eq!(
        f64v(-2147483648.0).to_i32(IntRound::TowardZero, NE).0,
        i32::MIN
    );
    assert_eq!(
        f64v(-2147483648.0).to_i32(IntRound::TowardZero, NE).1,
        FpFlags::empty()
    );
    assert_eq!(
        f64v(-2147483649.0).to_i32(IntRound::TowardZero, NE).0,
        i32::MIN
    );
    assert_eq!(
        f64v(-2147483649.0).to_i32(IntRound::TowardZero, NE).1,
        FpFlags::IOC
    );
    // NaN converts to zero with Invalid Operation, infinity saturates with Invalid Operation.
    assert_eq!(f64v(f64::NAN).to_i32(IntRound::TowardZero, NE).0, 0);
    assert_eq!(
        f64v(f64::NAN).to_i32(IntRound::TowardZero, NE).1,
        FpFlags::IOC
    );
    assert_eq!(
        f64v(f64::INFINITY).to_i32(IntRound::TowardZero, NE).0,
        i32::MAX
    );
    assert_eq!(
        f64v(f64::NEG_INFINITY).to_i32(IntRound::TowardZero, NE).0,
        i32::MIN
    );
    assert_eq!(
        f32v(f32::NAN).to_i32(IntRound::TowardZero, NE).1,
        FpFlags::IOC
    );
    // Overflow suppresses Inexact.
    let (v, f) = f64v(1e30).to_i32(IntRound::NearestEven, NE);
    assert_eq!(v, i32::MAX);
    assert_eq!(f, FpFlags::IOC);
}

#[test]
fn to_uint_boundaries_and_flags() {
    assert_eq!(
        f64v(4294967295.0).to_u32(IntRound::TowardZero, NE).0,
        u32::MAX
    );
    assert_eq!(
        f64v(4294967296.0).to_u32(IntRound::TowardZero, NE).0,
        u32::MAX
    );
    assert_eq!(
        f64v(4294967296.0).to_u32(IntRound::TowardZero, NE).1,
        FpFlags::IOC
    );
    assert_eq!(f64v(-0.5).to_u32(IntRound::TowardZero, NE).0, 0);
    assert_eq!(f64v(-0.5).to_u32(IntRound::TowardZero, NE).1, FpFlags::IXC);
    assert_eq!(f64v(-1.0).to_u32(IntRound::TowardZero, NE).0, 0);
    assert_eq!(f64v(-1.0).to_u32(IntRound::TowardZero, NE).1, FpFlags::IOC);
    assert_eq!(f64v(-1e30).to_u64(IntRound::TowardZero, NE).0, 0);
    assert_eq!(f64v(-1e30).to_u64(IntRound::TowardZero, NE).1, FpFlags::IOC);
    assert_eq!(f64v(0.0).to_u64(IntRound::TowardZero, NE).0, 0);
    assert!(f64v(0.0).to_u64(IntRound::TowardZero, NE).1.is_empty());
    assert_eq!(F64::NEG_ZERO.to_u64(IntRound::TowardZero, NE).0, 0);
    // 2^64 saturates.
    assert_eq!(
        f64v(18446744073709551616.0)
            .to_u64(IntRound::TowardZero, NE)
            .0,
        u64::MAX
    );
    assert_eq!(
        f64v(18446744073709551616.0)
            .to_u64(IntRound::TowardZero, NE)
            .1,
        FpFlags::IOC
    );
    // The largest representable f64 below 2^64 is exact.
    let below = 18446744073709547520.0f64;
    let (v, f) = f64v(below).to_u64(IntRound::TowardZero, NE);
    assert_eq!(v, below as u64);
    assert!(f.is_empty());
}

#[test]
fn to_i64_boundaries() {
    assert_eq!(
        f64v(9223372036854775807.0)
            .to_i64(IntRound::TowardZero, NE)
            .0,
        i64::MAX
    );
    assert_eq!(
        f64v(9223372036854775808.0)
            .to_i64(IntRound::TowardZero, NE)
            .1,
        FpFlags::IOC
    );
    assert_eq!(
        f64v(-9223372036854775808.0)
            .to_i64(IntRound::TowardZero, NE)
            .0,
        i64::MIN
    );
    assert_eq!(
        f64v(-9223372036854775808.0)
            .to_i64(IntRound::TowardZero, NE)
            .1,
        FpFlags::empty()
    );
    assert_eq!(f64v(1e300).to_i64(IntRound::TowardZero, NE).0, i64::MAX);
    assert_eq!(f64v(-1e300).to_i64(IntRound::TowardZero, NE).0, i64::MIN);
    assert_eq!(f32v(1e30).to_i64(IntRound::TowardZero, NE).0, i64::MAX);
    // Subnormal and small values.
    assert_eq!(
        F32::MIN_POSITIVE_SUBNORMAL
            .to_i32(IntRound::TowardZero, NE)
            .0,
        0
    );
    assert_eq!(f32v(0.75).to_i32(IntRound::TowardZero, NE).0, 0);
    assert_eq!(f32v(-0.75).to_i32(IntRound::TowardZero, NE).0, 0);
    assert_eq!(f32v(0.75).to_i32(IntRound::TowardZero, NE).1, FpFlags::IXC);
}

#[test]
fn to_int_rounding_modes() {
    let cases: [(f64, i32, i32, i32, i32, i32); 6] = [
        // value, nearest-even, toward-zero, +inf, -inf, away
        (1.5, 2, 1, 2, 1, 2),
        (2.5, 2, 2, 3, 2, 3),
        (-1.5, -2, -1, -1, -2, -2),
        (-2.5, -2, -2, -2, -3, -3),
        (0.5, 0, 0, 1, 0, 1),
        (-0.5, 0, 0, 0, -1, -1),
    ];
    for (v, ne, rz, rp, rm, ra) in cases {
        let x = f64v(v);
        assert_eq!(x.to_i32(IntRound::NearestEven, NE).0, ne, "{v} NE");
        assert_eq!(x.to_i32(IntRound::TowardZero, NE).0, rz, "{v} RZ");
        assert_eq!(x.to_i32(IntRound::TowardPositive, NE).0, rp, "{v} RP");
        assert_eq!(x.to_i32(IntRound::TowardNegative, NE).0, rm, "{v} RM");
        assert_eq!(x.to_i32(IntRound::Away, NE).0, ra, "{v} RA");
    }
    // Fractional conversions raise Inexact unless they saturate.
    assert_eq!(f64v(1.5).to_i32(IntRound::TowardZero, NE).1, FpFlags::IXC);
    assert!(f64v(2.0).to_i32(IntRound::TowardZero, NE).1.is_empty());
}

#[test]
fn to_int_random_trunc_matches_host() {
    let mut rng = Rng::new(0x1a2b_0000_0000_0002);
    for _ in 0..100_000 {
        let bits = rng.next_u64();
        let v = f64::from_bits(bits);
        let (i64v, _) = f64b(bits).to_i64(IntRound::TowardZero, NE);
        assert_eq!(i64v, v as i64, "f64 {v:e} to i64");
        let (u64v, _) = f64b(bits).to_u64(IntRound::TowardZero, NE);
        assert_eq!(u64v, v as u64, "f64 {v:e} to u64");
        let (i32v, _) = f64b(bits).to_i32(IntRound::TowardZero, NE);
        assert_eq!(i32v, v as i32, "f64 {v:e} to i32");
        let (u32v, _) = f64b(bits).to_u32(IntRound::TowardZero, NE);
        assert_eq!(u32v, v as u32, "f64 {v:e} to u32");
        let b32 = rng.next_u32();
        let w = f32::from_bits(b32);
        let (x, _) = f32b(b32).to_i32(IntRound::TowardZero, NE);
        assert_eq!(x, w as i32, "f32 {w:e} to i32");
        let (y, _) = f32b(b32).to_u64(IntRound::TowardZero, NE);
        assert_eq!(y, w as u64, "f32 {w:e} to u64");
    }
}

// ---------------------------------------------------------------------------------------------
// binary32 <-> binary64 conversion
// ---------------------------------------------------------------------------------------------

#[test]
fn f32_to_f64_is_exact() {
    let mut rng = Rng::new(0x3c0d_0000_0000_0001);
    for _ in 0..200_000 {
        let bits = rng.next_u32();
        let v = f32::from_bits(bits);
        if v.is_nan() {
            continue;
        }
        let (r, f) = f32b(bits).to_f64(NE);
        assert_eq!(r.to_bits(), (v as f64).to_bits(), "f32 {v:e} to f64");
        assert!(f.is_empty(), "f32 {v:e} to f64 flags {f:?}");
    }
    // Subnormals widen exactly and raise nothing.
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.to_f64(NE);
    assert_eq!(r.to_primitive(), 2.0f32.powi(-149) as f64);
    assert!(f.is_empty());
    assert_eq!(F32::NEG_ZERO.to_f64(NE).0, F64::NEG_ZERO);
    assert_eq!(F32::INFINITY.to_f64(NE).0, F64::INFINITY);
}

#[test]
fn f64_to_f32_matches_host() {
    let mut rng = Rng::new(0x3c0d_0000_0000_0002);
    for _ in 0..100_000 {
        let bits = rng.next_u64();
        let v = f64::from_bits(bits);
        if v.is_nan() {
            continue;
        }
        let (r, _) = f64b(bits).to_f32(NE);
        assert_eq!(r.to_bits(), (v as f32).to_bits(), "f64 {v:e} to f32");
    }
    // Specials.
    assert_eq!(F64::ZERO.to_f32(NE).0, F32::ZERO);
    assert_eq!(F64::NEG_ZERO.to_f32(NE).0, F32::NEG_ZERO);
    assert_eq!(F64::INFINITY.to_f32(NE).0, F32::INFINITY);
    assert_eq!(F64::NEG_INFINITY.to_f32(NE).0, F32::NEG_INFINITY);
}

#[test]
fn f64_to_f32_overflow_and_underflow() {
    let (r, f) = F64::MAX.to_f32(NE);
    assert_eq!(r, F32::INFINITY);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    let (r, f) = F64::MAX.to_f32(RZ);
    assert_eq!(r, F32::MAX);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    let (r, f) = F64::MAX.to_f32(RM);
    assert_eq!(r, F32::MAX);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    // The largest f32 is exactly representable in f64 and converts back exactly.
    let (r, f) = f64v(f32::MAX as f64).to_f32(NE);
    assert_eq!(r, F32::MAX);
    assert!(f.is_empty());
    // Half the smallest f32 normal is exactly the largest f32 subnormal.
    let half_normal = f64v(f32::MIN_POSITIVE as f64 / 2.0);
    let (r, f) = half_normal.to_f32(NE);
    // 2^-127 is exactly the subnormal with fraction bit 22 set.
    assert_eq!(r.to_bits(), 0x0040_0000);
    assert!(f.is_empty());
    // With FZ the subnormal result is flushed.
    let (r, f) = half_normal.to_f32(FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC);
    // A value below half the smallest subnormal underflows to zero with UF|IX.
    let (r, f) = f64v(2.0f64.powi(-150)).to_f32(NE);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC | FpFlags::IXC);
    // FZ flushes a subnormal source value when widening, raising only IDC.
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.to_f64(FZ);
    assert_eq!(r, F64::ZERO);
    assert_eq!(f, FpFlags::IDC);
}

#[test]
fn nan_conversion_payloads() {
    // Widening: payload << 29, quiet bit set, sign preserved.
    let (r, f) = f32b(0x7fc0_0001).to_f64(NE);
    assert_eq!(r.to_bits(), 0x7ff8_0000_2000_0000);
    assert!(f.is_empty());
    let (r, f) = f32b(0xffc0_1234).to_f64(NE);
    assert_eq!(r.to_bits(), 0xfff8_0246_8000_0000);
    assert!(f.is_empty());
    let (r, f) = f32b(0x7f80_0002).to_f64(NE);
    assert_eq!(r.to_bits(), 0x7ff8_0000_4000_0000);
    assert_eq!(f, FpFlags::IOC);
    // Narrowing: payload >> 29, quiet bit forced.
    let (r, f) = f64b(0x7ff8_0000_2000_0000).to_f32(NE);
    assert_eq!(r.to_bits(), 0x7fc0_0001);
    assert!(f.is_empty());
    let (r, _) = f64b(0x7ff8_0000_0000_0001).to_f32(NE);
    assert_eq!(r.to_bits(), 0x7fc0_0000);
    let (r, f) = f64b(0x7ff0_0000_2000_0000).to_f32(NE);
    assert_eq!(r.to_bits(), 0x7fc0_0001);
    assert_eq!(f, FpFlags::IOC);
    let (r, _) = f64b(0xfff8_0000_2000_0000).to_f32(NE);
    assert_eq!(r.to_bits(), 0xffc0_0001);
    // FPCR.DN returns the default NaN.
    assert_eq!(f32b(0x7fc0_1234).to_f64(DN).0, F64::DEFAULT_NAN);
    assert_eq!(f64b(0x7ff8_0000_2000_0000).to_f32(DN).0, F32::DEFAULT_NAN);
    // Signalling NaNs raise Invalid Operation but still propagate their payload.
    let (r, f) = f64b(0x7ff0_0000_2000_0000).to_f32(DN);
    assert_eq!(r, F32::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
}

// ---------------------------------------------------------------------------------------------
// FRECPE / FRSQRTE
// ---------------------------------------------------------------------------------------------

#[test]
fn recip_estimate_matches_arm_reference_f32() {
    // Reference vectors captured from qemu-aarch64 8.2.2, which implements FPRecipEstimate.
    let cases: [(u32, u32, u8); 12] = [
        (0x3f80_0000, 0x3f7f_8000, 0),    // 1.0
        (0x4000_0000, 0x3eff_8000, 0),    // 2.0
        (0x4040_0000, 0x3eaa_8000, 0),    // 3.0
        (0x3f00_0000, 0x3fff_8000, 0),    // 0.5
        (0x0080_0000, 0x7e7f_8000, 0),    // min normal
        (0x0000_0001, 0x7f80_0000, 0x14), // min subnormal: OFC|IXC
        (0x0000_0000, 0x7f80_0000, 0x02), // +0: DZC
        (0x7f80_0000, 0x0000_0000, 0),    // +inf -> +0
        (0xbf80_0000, 0xbf7f_8000, 0),    // -1.0
        (0x7fc0_0000, 0x7fc0_0000, 0),    // quiet NaN
        (0x7f80_0001, 0x7fc0_0001, 0x01), // signalling NaN: IOC
        (0x3f7f_ffff, 0x3f80_0000, 0),    // just below 1.0
    ];
    for (input, expect, flags) in cases {
        let (r, f) = f32b(input).recip_estimate(NE);
        assert_eq!(r.to_bits(), expect, "frecpe({input:#010x})");
        assert_eq!(f.bits(), flags, "frecpe({input:#010x}) flags {f:?}");
    }
}

#[test]
fn rsqrt_estimate_matches_arm_reference_f32() {
    let cases: [(u32, u32, u8); 10] = [
        (0x3f80_0000, 0x3f7f_8000, 0),    // 1.0
        (0x4080_0000, 0x3eff_8000, 0),    // 4.0
        (0x4000_0000, 0x3f34_8000, 0),    // 2.0
        (0x0000_0000, 0x7f80_0000, 0x02), // +0: DZC
        (0xbf80_0000, 0x7fc0_0000, 0x01), // -1.0: invalid
        (0x7f80_0000, 0x0000_0000, 0),    // +inf -> +0
        (0x7fc0_0000, 0x7fc0_0000, 0),    // quiet NaN
        (0x0080_0000, 0x5eff_8000, 0),    // min normal
        (0x0000_0001, 0x64b4_8000, 0),    // min subnormal
        (0x7f80_0001, 0x7fc0_0001, 0x01), // signalling NaN: IOC
    ];
    for (input, expect, flags) in cases {
        let (r, f) = f32b(input).rsqrt_estimate(NE);
        assert_eq!(r.to_bits(), expect, "frsqrte({input:#010x})");
        assert_eq!(f.bits(), flags, "frsqrte({input:#010x}) flags {f:?}");
    }
    // f64 vectors captured from the same reference implementation.
    let d: [(u64, u64); 8] = [
        (0x3ff0_0000_0000_0000, 0x3fef_f000_0000_0000), // 1.0
        (0x4000_0000_0000_0000, 0x3fe6_9000_0000_0000), // 2.0
        (0x4010_0000_0000_0000, 0x3fdf_f000_0000_0000), // 4.0
        (0x0010_0000_0000_0000, 0x5fdf_f000_0000_0000), // min normal
        (0x0000_0000_0000_0001, 0x617f_f000_0000_0000), // min subnormal
        (0xbff0_0000_0000_0000, 0x7ff8_0000_0000_0000), // -1.0
        (0x7ff0_0000_0000_0000, 0x0000_0000_0000_0000), // +inf
        (0x3ff0_0000_0000_0000, 0x3fef_f000_0000_0000),
    ];
    for (input, expect) in d {
        let (r, _) = f64b(input).rsqrt_estimate(NE);
        assert_eq!(r.to_bits(), expect, "frsqrte({input:#018x})");
    }
    let frecpe_d: [(u64, u64); 4] = [
        (0x3ff0_0000_0000_0000, 0x3fef_f000_0000_0000),
        (0x4008_0000_0000_0000, 0x3fd5_5000_0000_0000), // 3.0
        (0x0010_0000_0000_0000, 0x7fcf_f000_0000_0000), // min normal
        (0xc000_0000_0000_0000, 0xbfdf_f000_0000_0000), // -2.0
    ];
    for (input, expect) in frecpe_d {
        let (r, _) = f64b(input).recip_estimate(NE);
        assert_eq!(r.to_bits(), expect, "frecpe({input:#018x})");
    }
    // A tiny binary64 input overflows, with OFC|IXC.
    let (r, f) = f64b(1).recip_estimate(NE);
    assert_eq!(r, F64::INFINITY);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
}

#[test]
fn estimate_error_bounds() {
    // The architectural estimate has a relative error of at most 2^-8.
    let mut rng = Rng::new(0xe57_0000_0000_0001);
    for _ in 0..20_000 {
        let bits = (rng.next_u32() & 0x7f7f_ffff) | 0x0080_0000;
        let v = f32::from_bits(bits);
        if v.is_nan() || v.is_infinite() {
            continue;
        }
        let (r, _) = f32b(bits).recip_estimate(NE);
        let est = r.to_primitive() as f64;
        let want = 1.0 / v as f64;
        if want >= f32::MAX as f64 {
            continue;
        }
        assert!(
            (est - want).abs() <= want.abs() * (2.0f64.powi(-8)),
            "frecpe error {v:e} -> {est:e} (want {want:e})"
        );
        let (rs, _) = f32b(bits).rsqrt_estimate(NE);
        let est_s = rs.to_primitive() as f64;
        let want_s = 1.0 / (v as f64).sqrt();
        assert!(
            (est_s - want_s).abs() <= want_s.abs() * (2.0f64.powi(-7)),
            "frsqrte error {v:e} -> {est_s:e} (want {want_s:e})"
        );
    }
}

#[test]
fn fz_behaviour_matches_arm_reference() {
    // Vectors captured from qemu-aarch64 8.2.2 with FPCR.FZ set.
    let min_sub = F32::MIN_POSITIVE_SUBNORMAL;
    let (r, f) = min_sub.add(f32v(1.0), FZ);
    assert_eq!(r, f32v(1.0));
    assert_eq!(f, FpFlags::IDC);
    let (r, f) = f32v(f32::MIN_POSITIVE).mul(f32v(0.5), FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::UFC);
    let (r, f) = f32v(-f32::MIN_POSITIVE).mul(f32v(0.5), FZ);
    assert_eq!(r, F32::NEG_ZERO);
    assert_eq!(f, FpFlags::UFC);
    let (r, f) = min_sub.maxnum(f32v(1.0), FZ);
    assert_eq!(r, f32v(1.0));
    assert_eq!(f, FpFlags::IDC);
    let (r, f) = F64::MIN_POSITIVE_SUBNORMAL.to_f32(FZ);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::IDC);
    let (r, f) = min_sub.to_u32(IntRound::TowardZero, FZ);
    assert_eq!(r, 0);
    assert_eq!(f, FpFlags::IDC);
}

// ---------------------------------------------------------------------------------------------
// binary16
// ---------------------------------------------------------------------------------------------

fn f16b(bits: u16) -> F16 {
    F16::from_bits(bits)
}

/// Independent binary64-to-binary16 rounding reference for the arithmetic tests.
///
/// It works directly from the binary64 encoding, so it does not share any code with the
/// soft-float core under test. Only round-to-nearest-even and the three directed modes are
/// needed here, and every input comes from a binary16 operand, so the binary64 exponent is
/// always in the normal range.
fn ref_f16_from_f64(value: f64, rm: RoundingMode) -> (u16, bool) {
    let bits = value.to_bits();
    let neg = bits >> 63 != 0;
    let sign = (neg as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0xf_ffff_ffff_ffff;
    let round_units = |keep: u128, guard: bool, rest: bool| -> u128 {
        let up = match rm {
            RoundingMode::NearestEven => guard && (rest || keep & 1 != 0),
            RoundingMode::TowardZero => false,
            RoundingMode::TowardPositive => !neg && (guard || rest),
            RoundingMode::TowardNegative => neg && (guard || rest),
            RoundingMode::Odd => false,
        };
        keep + u128::from(up)
    };
    if exp == 0x7ff {
        return if frac == 0 {
            (sign | 0x7c00, false)
        } else {
            (sign | 0x7e00 | ((frac >> 42) as u16 & 0x3ff), false)
        };
    }
    if exp == 0 && frac == 0 {
        return (sign, false);
    }
    assert!(exp != 0, "reference expects a normal binary64 input");
    let mut e = exp - 1023;
    let mant = frac | (1 << 52);

    if e >= -14 {
        // Normal binary16 result: keep 11 of the 53 significand bits.
        let keep = u128::from(mant >> 42);
        let guard = (mant >> 41) & 1 != 0;
        let rest = mant & ((1u64 << 41) - 1) != 0;
        let inexact = guard || rest;
        let mut q = round_units(keep, guard, rest);
        if q >> 11 != 0 {
            q >>= 1;
            e += 1;
        }
        if e > 15 {
            let to_inf = match rm {
                RoundingMode::NearestEven => true,
                RoundingMode::TowardZero => false,
                RoundingMode::TowardPositive => !neg,
                RoundingMode::TowardNegative => neg,
                RoundingMode::Odd => false,
            };
            let magnitude = if to_inf { 0x7c00 } else { 0x7bff };
            return (sign | magnitude, true);
        }
        let exp_field = ((e + 15) as u16) << 10;
        return (sign | exp_field | (q as u16 & 0x3ff), inexact);
    }

    // Subnormal binary16 result on the 2^-24 grid: q = mant * 2^(e - 28).
    let shift = 28 - e;
    let (keep, guard, rest) = if shift >= 64 {
        (0u128, false, mant != 0)
    } else {
        let keep = u128::from(mant >> shift);
        let guard = (mant >> (shift - 1)) & 1 != 0;
        let rest = if shift >= 2 {
            mant & ((1u64 << (shift - 1)) - 1) != 0
        } else {
            false
        };
        (keep, guard, rest)
    };
    let inexact = guard || rest;
    let q = round_units(keep, guard, rest);
    if q >= 0x400 {
        (sign | 0x0400, inexact)
    } else {
        (sign | q as u16, inexact)
    }
}

#[test]
fn f16_canonical_bit_patterns() {
    assert_eq!(F16::ZERO.to_bits(), 0x0000);
    assert_eq!(F16::NEG_ZERO.to_bits(), 0x8000);
    assert_eq!(F16::ONE.to_bits(), 0x3c00);
    assert_eq!(F16::INFINITY.to_bits(), 0x7c00);
    assert_eq!(F16::NEG_INFINITY.to_bits(), 0xfc00);
    assert_eq!(F16::DEFAULT_NAN.to_bits(), 0x7e00);
    assert_eq!(F16::MAX.to_bits(), 0x7bff);
    assert_eq!(F16::MIN.to_bits(), 0xfbff);
    assert_eq!(F16::MIN_POSITIVE_NORMAL.to_bits(), 0x0400);
    assert_eq!(F16::MIN_POSITIVE_SUBNORMAL.to_bits(), 0x0001);
    assert_eq!(F16::EPSILON.to_bits(), 0x1400);
    assert_eq!(F16::format(), Format::F16);
}

#[test]
fn f16_classify_exhaustive() {
    for bits in 0..=0xffffu16 {
        let v = f16b(bits);
        let neg = bits & 0x8000 != 0;
        let exp = (bits >> 10) & 0x1f;
        let frac = bits & 0x3ff;
        let class = if exp == 0x1f {
            if frac == 0 {
                if neg {
                    FpClass::NegativeInfinity
                } else {
                    FpClass::PositiveInfinity
                }
            } else if frac & 0x200 == 0 {
                FpClass::SignalingNan
            } else {
                FpClass::QuietNan
            }
        } else if exp == 0 {
            if frac == 0 {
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
        };
        assert_eq!(v.classify(), class, "classify {bits:#06x}");
        assert_eq!(v.classify_bits(), class.bit(), "class bits {bits:#06x}");
        assert_eq!(
            v.is_nan(),
            class == FpClass::SignalingNan || class == FpClass::QuietNan
        );
        assert_eq!(
            v.is_signaling_nan(),
            class == FpClass::SignalingNan,
            "sNaN {bits:#06x}"
        );
        assert_eq!(v.is_quiet_nan(), class == FpClass::QuietNan);
        assert_eq!(
            v.is_inf(),
            matches!(class, FpClass::NegativeInfinity | FpClass::PositiveInfinity)
        );
        assert_eq!(
            v.is_zero(),
            matches!(class, FpClass::NegativeZero | FpClass::PositiveZero)
        );
        assert_eq!(
            v.is_subnormal(),
            matches!(
                class,
                FpClass::NegativeSubnormal | FpClass::PositiveSubnormal
            )
        );
        assert_eq!(
            v.is_normal(),
            matches!(class, FpClass::NegativeNormal | FpClass::PositiveNormal)
        );
        assert_eq!(
            v.is_finite(),
            !matches!(
                class,
                FpClass::NegativeInfinity
                    | FpClass::PositiveInfinity
                    | FpClass::SignalingNan
                    | FpClass::QuietNan
            )
        );
        assert_eq!(v.is_sign_negative(), neg);
        assert_eq!(v.abs().to_bits(), bits & 0x7fff);
        assert_eq!(v.neg().to_bits(), bits ^ 0x8000);
    }
}

#[test]
fn f16_widening_and_roundtrip_is_exact() {
    for bits in 0..=0xffffu16 {
        let v = f16b(bits);
        let (wide, flags) = v.to_f32(NE);
        if !v.is_nan() {
            assert_eq!(
                wide.to_primitive() as f64,
                v.to_primitive(),
                "f16 {bits:#06x} to f32"
            );
        }
        if !v.is_nan() {
            assert!(flags.is_empty(), "widening {bits:#06x} raised {flags:?}");
        }
        let (wide64, flags) = v.to_f64(NE);
        if !v.is_nan() {
            assert_eq!(wide64.to_primitive(), v.to_primitive());
            assert!(flags.is_empty());
        }
        if !v.is_signaling_nan() {
            let (back, flags) = wide.to_f16(NE);
            assert_eq!(back.to_bits(), bits, "f16 {bits:#06x} f32 roundtrip");
            assert!(flags.is_empty(), "roundtrip {bits:#06x} raised {flags:?}");
            let (back64, flags) = wide64.to_f16(NE);
            assert_eq!(back64.to_bits(), bits, "f16 {bits:#06x} f64 roundtrip");
            assert!(flags.is_empty());
        }
    }
    // A signalling NaN widens quietly and raises Invalid Operation.
    let (r, f) = f16b(0x7c01).to_f32(NE);
    assert_eq!(r.to_bits(), 0x7fc0_2000);
    assert_eq!(f, FpFlags::IOC);
    // Under FPCR.DN every widening NaN becomes the destination's default NaN.
    assert_eq!(f16b(0x7e01).to_f32(DN).0, F32::DEFAULT_NAN);
}

#[test]
fn f16_narrowing_edge_cases() {
    // Exact values.
    let (r, f) = F32::ONE.to_f16(NE);
    assert_eq!(r.to_bits(), 0x3c00);
    assert!(f.is_empty());
    let (r, f) = F16::MAX.to_f32(NE).0.to_f16(NE);
    assert_eq!(r.to_bits(), 0x7bff);
    assert!(f.is_empty());
    // The smallest subnormal and the tie below it.
    let min_sub = f16b(0x0001).to_f32(NE).0;
    assert_eq!(min_sub.to_f16(NE).0.to_bits(), 0x0001);
    assert!(min_sub.to_f16(NE).1.is_empty());
    let half_min_sub = f64v(2.0f64.powi(-25)).to_f16(NE);
    assert_eq!(half_min_sub.0.to_bits(), 0x0000);
    assert_eq!(half_min_sub.1, FpFlags::UFC | FpFlags::IXC);
    // A hair above the tie rounds up to the smallest subnormal.
    let above = f64v(2.0f64.powi(-25) * (1.0 + 2.0f64.powi(-11))).to_f16(NE);
    assert_eq!(above.0.to_bits(), 0x0001);
    assert_eq!(above.1, FpFlags::UFC | FpFlags::IXC);
    // Round-to-nearest-even: 1 + 2^-11 is a tie and goes to even (1.0).
    let tie = f64v(1.0 + 2.0f64.powi(-11)).to_f16(NE);
    assert_eq!(tie.0.to_bits(), 0x3c00);
    assert_eq!(tie.1, FpFlags::IXC);
    let above_tie = f64v(1.0 + 2.0f64.powi(-11) + 2.0f64.powi(-24)).to_f16(NE);
    assert_eq!(above_tie.0.to_bits(), 0x3c01);
    assert_eq!(above_tie.1, FpFlags::IXC);
    // Overflow: 65520 is the tie between 65504 and 2^16, and rounds to even (infinity).
    let (r, f) = f64v(65520.0).to_f16(NE);
    assert_eq!(r.to_bits(), 0x7c00);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    let (r, f) = f64v(65519.0).to_f16(NE);
    assert_eq!(r.to_bits(), 0x7bff);
    assert_eq!(f, FpFlags::IXC);
    let (r, f) = f64v(-70000.0).to_f16(NE);
    assert_eq!(r.to_bits(), 0xfc00);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    // Directed modes at the overflow boundary.
    assert_eq!(f64v(65519.0).to_f16(RZ).0.to_bits(), 0x7bff);
    assert_eq!(f64v(65520.0).to_f16(RZ).0.to_bits(), 0x7bff);
    assert_eq!(f64v(-65520.0).to_f16(RM).0.to_bits(), 0xfc00);
    assert_eq!(f64v(-65520.0).to_f16(RP).0.to_bits(), 0xfbff);
    // FPCR.DN gives the default NaN for a NaN source; the sign and payload propagate otherwise.
    let (r, _) = F32::DEFAULT_NAN.to_f16(NE);
    assert_eq!(r.to_bits(), 0x7e00);
    let (r, _) = f32b(0x7fc0_2400).to_f16(NE);
    assert_eq!(r.to_bits(), 0x7e01);
}

#[test]
fn f16_narrowing_matches_reference() {
    let mut rng = Rng::new(0x16f0_0000_0000_0001);
    for _ in 0..200_000 {
        let bits = rng.next_u64();
        let v = f64::from_bits(bits);
        // Binary64 subnormals are covered by the binary32/binary64 conversion tests; the
        // reference below assumes a normal binary64 input.
        if v.is_nan() || (bits & 0x7ff0_0000_0000_0000) == 0 {
            continue;
        }
        for rm in [
            RoundingMode::NearestEven,
            RoundingMode::TowardZero,
            RoundingMode::TowardPositive,
            RoundingMode::TowardNegative,
        ] {
            let (want, want_inexact) = ref_f16_from_f64(v, rm);
            let (got, flags) = f64b(bits).to_f16(FpEnv::with_rm(rm));
            assert_eq!(got.to_bits(), want, "f64 {v:e} to f16 under {rm:?}");
            assert_eq!(
                flags.contains(FpFlags::IXC),
                want_inexact,
                "inexact flag for {v:e} under {rm:?}"
            );
        }
    }
    // Narrowing through binary32 must agree with narrowing the same value from binary64: every
    // binary16 is exact in binary32, so converting a binary32 value is a single rounding.
    for _ in 0..100_000 {
        let bits = rng.next_u32();
        let v = f32::from_bits(bits);
        if v.is_nan() {
            continue;
        }
        let (want, _) = ref_f16_from_f64(f64::from(v), RoundingMode::NearestEven);
        let (got, _) = f32b(bits).to_f16(NE);
        assert_eq!(got.to_bits(), want, "f32 {v:e} to f16");
    }
}

#[test]
fn f16_arithmetic_matches_reference() {
    let mut rng = Rng::new(0x16a0_0000_0000_0002);
    let mut checked = 0;
    for _ in 0..100_000 {
        let a = f16b(rng.next_u32() as u16);
        let b = f16b(rng.next_u32() as u16);
        if a.is_nan() || b.is_nan() {
            continue;
        }
        let (x, y) = (a.to_primitive(), b.to_primitive());
        for (op, result) in [
            ("add", x + y),
            ("sub", x - y),
            ("mul", x * y),
            ("div", x / y),
        ] {
            let (want, want_inexact) = ref_f16_from_f64(result, RoundingMode::NearestEven);
            let (got, flags) = match op {
                "add" => a.add(b, NE),
                "sub" => a.sub(b, NE),
                "mul" => a.mul(b, NE),
                _ => a.div(b, NE),
            };
            if result.is_nan() {
                assert!(got.is_nan(), "f16 {a:?} {op} {b:?} produced {got:?}");
                assert!(flags.contains(FpFlags::IOC) || !(a.is_zero() && b.is_zero()));
                continue;
            }
            assert_eq!(
                got.to_bits(),
                want,
                "f16 {a:?} {op} {b:?}: got {got:?} want {want:#06x}"
            );
            assert_eq!(
                flags.contains(FpFlags::IXC),
                want_inexact,
                "inexact for {a:?} {op} {b:?}"
            );
            // Overflow and underflow follow from the exact value: tininess is detected before
            // rounding, so a product just below 2^-14 that rounds up to the smallest normal
            // still counts as tiny.
            let inf = want & 0x7fff == 0x7c00;
            let finite = x.is_finite() && y.is_finite();
            let tiny = result.abs() < 2.0f64.powi(-14);
            assert_eq!(
                flags.contains(FpFlags::OFC),
                inf && finite && !result.is_infinite(),
                "overflow for {a:?} {op} {b:?}"
            );
            assert_eq!(
                flags.contains(FpFlags::UFC),
                tiny && want_inexact && !inf,
                "underflow for {a:?} {op} {b:?}"
            );
            checked += 1;
        }
        // Square root uses the same reference: the exact square root of a binary16 value needs
        // at most 12 significand bits, far inside binary64, so widening and rounding is exact.
        if !a.is_sign_negative() {
            let (want, want_inexact) = ref_f16_from_f64(x.sqrt(), RoundingMode::NearestEven);
            let (got, flags) = a.sqrt(NE);
            assert_eq!(got.to_bits(), want, "f16 sqrt {a:?}");
            assert_eq!(flags.contains(FpFlags::IXC), want_inexact, "sqrt inexact");
        }
    }
    assert!(checked > 250_000, "only {checked} arithmetic cases");
}

#[test]
fn f16_arithmetic_special_cases() {
    let one = f16b(0x3c00);
    let two = f16b(0x4000);
    // NaN propagation: quiet payload, signalling quieted with IOC.
    let qnan = f16b(0x7e01);
    let (r, f) = qnan.add(one, NE);
    assert_eq!(r.to_bits(), 0x7e01);
    assert!(f.is_empty());
    let (r, f) = f16b(0x7c01).add(one, NE);
    assert_eq!(r.to_bits(), 0x7e01);
    assert_eq!(f, FpFlags::IOC);
    assert_eq!(qnan.add(one, DN).0, F16::DEFAULT_NAN);
    // Infinity and zero rules.
    let (r, f) = F16::INFINITY.sub(F16::INFINITY, NE);
    assert_eq!(r, F16::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    assert_eq!(
        F16::NEG_INFINITY.add(F16::NEG_ZERO, NE).0,
        F16::NEG_INFINITY
    );
    assert_eq!(one.mul(F16::INFINITY, NE).0, F16::INFINITY);
    let (r, f) = F16::ZERO.mul(F16::INFINITY, NE);
    assert_eq!(r, F16::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = one.div(F16::ZERO, NE);
    assert_eq!(r, F16::INFINITY);
    assert_eq!(f, FpFlags::DZC);
    let (r, f) = F16::ZERO.div(F16::ZERO, NE);
    assert_eq!(r, F16::DEFAULT_NAN);
    assert_eq!(f, FpFlags::IOC);
    let (r, f) = F16::NEG_ZERO.div(two, NE);
    assert_eq!(r, F16::NEG_ZERO);
    assert!(f.is_empty());
    // Square root.
    assert_eq!(two.sqrt(NE).0.to_bits(), 0x3da8); // sqrt(2) = 1.4140625
    assert_eq!(F16::NEG_ZERO.sqrt(NE).0, F16::NEG_ZERO);
    assert_eq!(f16b(0xbc00).sqrt(NE).0, F16::DEFAULT_NAN);
    assert_eq!(f16b(0xbc00).sqrt(NE).1, FpFlags::IOC);
    assert_eq!(F16::INFINITY.sqrt(NE).0, F16::INFINITY);
    // Fused multiply-add rounds once: 1 * 1 + (1 + 2^-10) is exactly halfway between 2.0 and
    // 2 + 2^-9, so ties-to-even gives 2.0 and raises Inexact.
    let next = f16b(0x3c01);
    let (r, f) = one.fma(one, next, NE);
    assert_eq!(r.to_bits(), 0x4000);
    assert_eq!(f, FpFlags::IXC);
    // (1 + 2^-10) * (1 - 2^-11) = 1 + 2^-11 - 2^-21. Subtracting 1 in the fused operation
    // yields the exact 2^-11 - 2^-21 (0x0ffe), while a split multiply would round the product to
    // 1 + 2^-11 first and then return 2^-11 (0x1000).
    let (r, f) = f16b(0x3c01).fma(f16b(0x3bff), f16b(0xbc00), NE);
    assert_eq!(r.to_bits(), 0x0ffe);
    assert!(f.is_empty());
    let (split, split_flags) = f16b(0x3c01).mul(f16b(0x3bff), NE);
    assert_eq!(split.to_bits(), 0x3c00);
    assert_eq!(split_flags, FpFlags::IXC);
    assert_eq!(split.sub(one, NE).0.to_bits(), 0x0000);
    // min/max follow the Arm NaN and signed-zero rules.
    assert_eq!(one.max(qnan, NE).0, qnan);
    assert_eq!(one.maxnum(qnan, NE).0, one);
    assert_eq!(F16::NEG_ZERO.max(F16::ZERO, NE).0, F16::ZERO);
    assert_eq!(F16::NEG_ZERO.min(F16::ZERO, NE).0, F16::NEG_ZERO);
    assert_eq!(one.min(two, NE).0, one);
    // FRINT family.
    assert_eq!(f16b(0x4100).frintn(NE).0.to_bits(), 0x4000); // 2.5 -> 2.0
    assert_eq!(f16b(0x4100).frinta(NE).0.to_bits(), 0x4200); // 2.5 -> 3.0
    assert_eq!(f16b(0xc100).frintm(NE).0.to_bits(), 0xc200); // -2.5 -> -3.0
    let (r, f) = f16b(0x4100).frintx(NE);
    assert_eq!(r.to_bits(), 0x4000);
    assert_eq!(f, FpFlags::IXC);
    assert_eq!(f16b(0x4100).frintn(NE).1, FpFlags::empty());
}

#[test]
fn f16_flush_to_zero_uses_fz16() {
    let min_sub = f16b(0x0001);
    let one = f16b(0x3c00);
    // FPCR.FZ alone does not flush binary16 operands or results: the tiny addend is kept and
    // the sum is simply inexact.
    let fz_only = NE.flushing(true);
    let (r, f) = min_sub.add(one, fz_only);
    assert_eq!(r, one);
    assert_eq!(f, FpFlags::IXC);
    let (r, f) = f16b(0x0400).mul(f16b(0x3800), fz_only); // min normal * 0.5
    assert_eq!(r.to_bits(), 0x0200);
    assert!(f.is_empty());
    // FPCR.FZ16 does.
    let fz16 = NE.flushing16(true);
    let (r, f) = min_sub.add(one, fz16);
    assert_eq!(r, one);
    assert_eq!(f, FpFlags::IDC);
    let (r, f) = f16b(0x0400).mul(f16b(0x3800), fz16);
    assert_eq!(r, F16::ZERO);
    assert_eq!(f, FpFlags::UFC);
    let (r, f) = f16b(0x0001).to_f32(fz16);
    assert_eq!(r, F32::ZERO);
    assert_eq!(f, FpFlags::IDC);
    // FPCR.FZ16 does not affect binary32 or binary64: the operand is kept (no IDC) and the sum
    // is merely inexact.
    let (r, f) = F32::MIN_POSITIVE_SUBNORMAL.add(f32v(1.0), fz16);
    assert_eq!(r, f32v(1.0));
    assert_eq!(f, FpFlags::IXC);
    // The FPCR helpers keep the two bits independent.
    assert!(fpcr_fz16(set_fpcr_fz16(0, true)));
    assert!(!fpcr_fz(set_fpcr_fz16(0, true)));
    assert!(fpcr_fz16(set_fpcr_fz(set_fpcr_fz16(0, true), true)));
    assert!(!fpcr_fz16(set_fpcr_fz16(set_fpcr_fz16(0, true), false)));
    assert_eq!(FpEnv::from_fpcr(0x0008_0000), NE.flushing16(true));
}

#[test]
fn f16_int_conversions_saturate() {
    // 70000 does not fit in binary16 (max 65504) and rounds to infinity.
    let big = f64v(70000.0).to_f16(NE).0;
    assert_eq!(big, F16::INFINITY);
    // FCVTZS on a half value narrower than i32.
    assert_eq!(f16b(0xc020).to_i32(IntRound::TowardZero, NE).0, -2);
    assert_eq!(f16b(0xbc00).to_i32(IntRound::TowardZero, NE).0, -1);
    assert_eq!(F16::INFINITY.to_i32(IntRound::TowardZero, NE).0, i32::MAX);
    assert_eq!(
        F16::INFINITY.to_i32(IntRound::TowardZero, NE).1,
        FpFlags::IOC
    );
    assert_eq!(f16b(0x7e01).to_i32(IntRound::TowardZero, NE).0, 0);
    let (r, f) = F16::from_i32(-3, NE);
    assert_eq!(r.to_bits(), 0xc200);
    assert!(f.is_empty());
    // 70000 rounds to infinity and raises overflow + inexact.
    let (r, f) = F16::from_u32(70000, NE);
    assert_eq!(r, F16::INFINITY);
    assert_eq!(f, FpFlags::OFC | FpFlags::IXC);
    // A half value converted to a 64-bit integer is exact.
    let (r, f) = f16b(0xc200).to_i64(IntRound::TowardZero, NE);
    assert_eq!(r, -3);
    assert!(f.is_empty());
}
