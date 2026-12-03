//! Regression probes for mismatches found by the Berkeley TestFloat replay.
//!
//! These probes pin the FMA exact-zero sign rule that the replay found; see docs/FUZZ.md for
//! the TestFloat method and the full match set.

use rox_softfloat::{F32, F64, FpEnv, RoundingMode};

fn rm() -> FpEnv {
    FpEnv::with_rm(RoundingMode::TowardNegative)
}

#[test]
fn f32_fma_exact_zero_sign_round_toward_negative() {
    // +0 * 5.0 + (-0) under RMode=10 is -0 in AArch64 (and in SoftFloat's TestFloat oracle).
    let five = F32::from_bits(0x40a0_0000);
    let (r, flags) = F32::ZERO.fma(five, F32::NEG_ZERO, rm());
    assert_eq!(r, F32::NEG_ZERO, "expected -0, got {:?}", r);
    assert_eq!(flags, rox_softfloat::FpFlags::empty());
}

#[test]
fn f64_fma_exact_zero_sign_round_toward_negative() {
    let five = F64::from_bits(0x4014_0000_0000_0000);
    let (r, flags) = F64::ZERO.fma(five, F64::NEG_ZERO, rm());
    assert_eq!(r, F64::NEG_ZERO, "expected -0, got {:?}", r);
    assert_eq!(flags, rox_softfloat::FpFlags::empty());
}

#[test]
fn fma_opposite_signs_round_toward_negative_is_negative_zero() {
    // The already-supported cancellation form: 1.0 * 1.0 + (-1.0).
    let (r, flags) = F32::ONE.fma(F32::ONE, F32::from_bits(0xbf80_0000), rm());
    assert_eq!(r, F32::NEG_ZERO);
    assert_eq!(flags, rox_softfloat::FpFlags::empty());
}
