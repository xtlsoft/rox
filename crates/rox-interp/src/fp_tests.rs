//! Scalar FP and FP-estimate tests that distinguish rox-softfloat from host floats.
//!
//! Every case here is a value or an FPSR flag that a host f32/f64 execution path gets wrong:
//! - the sign and payload of NaNs (Arm's default NaN is positive, x86's indefinite QNaN is
//!   negative),
//! - FPCR.DN, FPCR.FZ / IDC / UFC, FPCR.RMode,
//! - FMAX/FMIN NaN propagation vs FMAXNM/FMINNM number selection,
//! - FRINTX/FRINTI inexact reporting and FCVT saturation flags,
//! - the exact Architected FRECPE/FRSQRTE estimates,
//! - and one guest program executed with step() whose result bits differ from the host's SSE
//!   result for the same operation.

use super::*;
use rox_a64::{FpBinaryOp, FpConvertOp, FpTernaryOp, FpToIntOp, FpUnaryOp, Inst, Op};
use rox_mem::FlatMemory;
use rox_softfloat::{FPCR_DN, FPCR_FZ, RoundingMode};
use rox_state::CpuState;

const PC: u64 = 0x1000;

const FPSR_IOC_BIT: u32 = 1 << 0;
const FPSR_OFC_BIT: u32 = 1 << 2;
const FPSR_UFC_BIT: u32 = 1 << 3;
const FPSR_IXC_BIT: u32 = 1 << 4;
const FPSR_IDC_BIT: u32 = 1 << 7;

fn new_state() -> CpuState {
    let mut s = CpuState::new();
    s.pc = PC;
    s
}

fn mem() -> FlatMemory {
    FlatMemory::new(0x1_0000)
}

fn run(s: &mut CpuState, m: &mut FlatMemory, op: Op) -> ExecResult {
    let inst = Inst {
        addr: s.pc,
        word: 0,
        op,
    };
    execute(s, m, &inst)
}

fn f32_bits(s: &CpuState, r: Reg) -> u32 {
    s.vr(r) as u32
}

fn f64_bits(s: &CpuState, r: Reg) -> u64 {
    s.vr(r) as u64
}

fn set_f32_bits(s: &mut CpuState, r: Reg, bits: u32) {
    s.set_vr(r, bits as u128);
}

fn set_f64_bits(s: &mut CpuState, r: Reg, bits: u64) {
    s.set_vr(r, bits as u128);
}

fn set_rm(s: &mut CpuState, rm: RoundingMode) {
    s.fpcr = (s.fpcr & !(0b11 << 22)) | ((rm.fpcr_bits() as u32) << 22);
}

fn fp_bin(s: &mut CpuState, m: &mut FlatMemory, op: FpBinaryOp, double: bool) {
    run(
        s,
        m,
        Op::FpBinary {
            rd: 0,
            rn: 1,
            rm: 2,
            op,
            is_double: double,
        },
    )
    .unwrap();
}

fn fp_un(s: &mut CpuState, m: &mut FlatMemory, op: FpUnaryOp, double: bool) {
    run(
        s,
        m,
        Op::FpUnary {
            rd: 0,
            rn: 1,
            op,
            is_double: double,
        },
    )
    .unwrap();
}

// ---------------------------------------------------------------- default NaN

#[test]
fn invalid_operations_produce_the_positive_arm_default_nan() {
    let mut s = new_state();
    let mut m = mem();

    // 0.0 / 0.0. x86 SSE produces the "QNaN indefinite" 0xffc00000 (sign set); Arm produces the
    // positive quiet default NaN.
    set_f32_bits(&mut s, 1, 0);
    set_f32_bits(&mut s, 2, 0);
    fp_bin(&mut s, &mut m, FpBinaryOp::Div, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0000);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // +inf - +inf.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x7f80_0000);
    set_f32_bits(&mut s, 2, 0x7f80_0000);
    fp_bin(&mut s, &mut m, FpBinaryOp::Sub, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0000);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // sqrt(-1.0).
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0xbf80_0000);
    fp_un(&mut s, &mut m, FpUnaryOp::Sqrt, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0000);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // The binary64 default NaN.
    s.fpsr = 0;
    set_f64_bits(&mut s, 1, 0);
    set_f64_bits(&mut s, 2, 0);
    fp_bin(&mut s, &mut m, FpBinaryOp::Div, true);
    assert_eq!(f64_bits(&s, 0), 0x7ff8_0000_0000_0000);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);
}

#[test]
fn fpcr_dn_forces_the_default_nan_even_for_payload_carrying_inputs() {
    let mut s = new_state();
    let mut m = mem();
    s.fpcr = FPCR_DN as u32;
    // A negative quiet NaN with a payload would propagate unchanged without DN.
    set_f32_bits(&mut s, 1, 0xffc0_0003);
    set_f32_bits(&mut s, 2, 0x3f80_0000);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0000);
    // Quiet NaN input: no Invalid Operation.
    assert_eq!(s.fpsr, 0);

    // Without DN the sign and payload are kept (quieted). This is the propagation rule that
    // host x86 gets wrong by choosing the first operand's sign.
    s.fpcr = 0;
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, false);
    assert_eq!(f32_bits(&s, 0), 0xffc0_0003);
    assert_eq!(s.fpsr, 0);
}

// ---------------------------------------------------------------- FMAX / FMIN

#[test]
fn fmax_fmin_nan_rules_and_zero_signs() {
    let mut s = new_state();
    let mut m = mem();

    // FMAX propagates a quiet NaN with its sign and payload, raising nothing.
    set_f32_bits(&mut s, 1, 0x7fc0_0001);
    set_f32_bits(&mut s, 2, 0x3f80_0000);
    fp_bin(&mut s, &mut m, FpBinaryOp::Max, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0001);
    assert_eq!(s.fpsr, 0);
    // A lone quiet NaN on the second operand of FMIN propagates too, keeping its sign.
    set_f32_bits(&mut s, 1, 0x3f80_0000);
    set_f32_bits(&mut s, 2, 0xffc0_0002);
    fp_bin(&mut s, &mut m, FpBinaryOp::Min, false);
    assert_eq!(f32_bits(&s, 0), 0xffc0_0002);
    assert_eq!(s.fpsr, 0);

    // A signalling NaN is quieted with Invalid Operation, and takes priority over a quiet NaN.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x7fc0_0001);
    set_f32_bits(&mut s, 2, 0x7f80_0005);
    fp_bin(&mut s, &mut m, FpBinaryOp::Max, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0005);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // FMAXNM/FMINNM ignore a single quiet NaN and return the number.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x7fc0_0001);
    set_f32_bits(&mut s, 2, 0x4040_0000);
    fp_bin(&mut s, &mut m, FpBinaryOp::MaxNm, false);
    assert_eq!(f32_bits(&s, 0), 0x4040_0000);
    set_f32_bits(&mut s, 1, 0x4000_0000);
    set_f32_bits(&mut s, 2, 0xffc0_0002);
    fp_bin(&mut s, &mut m, FpBinaryOp::MinNm, false);
    assert_eq!(f32_bits(&s, 0), 0x4000_0000);
    assert_eq!(s.fpsr, 0);
    // ... but a signalling NaN is still propagated and signalled.
    set_f32_bits(&mut s, 2, 0x7f80_0005);
    fp_bin(&mut s, &mut m, FpBinaryOp::MinNm, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0005);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // Both quiet NaNs: the first operand wins for FMAXNM.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x7fc0_0007);
    set_f32_bits(&mut s, 2, 0x7fc0_0008);
    fp_bin(&mut s, &mut m, FpBinaryOp::MaxNm, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0007);

    // Zero signs: FMAX prefers +0, FMIN prefers -0, in either operand order.
    for (a, b) in [(0x8000_0000u32, 0u32), (0u32, 0x8000_0000)] {
        set_f32_bits(&mut s, 1, a);
        set_f32_bits(&mut s, 2, b);
        fp_bin(&mut s, &mut m, FpBinaryOp::Max, false);
        assert_eq!(f32_bits(&s, 0), 0, "fmax {a:#x} {b:#x}");
        fp_bin(&mut s, &mut m, FpBinaryOp::Min, false);
        assert_eq!(f32_bits(&s, 0), 0x8000_0000, "fmin {a:#x} {b:#x}");
    }
}

// ---------------------------------------------------------------- FZ

#[test]
fn fz_flushes_subnormal_inputs_with_idc() {
    let mut s = new_state();
    let mut m = mem();
    s.fpcr = FPCR_FZ as u32;

    // Smallest subnormal + 1.0: the input is flushed and Input Denormal is reported.
    set_f32_bits(&mut s, 1, 0x0000_0001);
    set_f32_bits(&mut s, 2, 0x3f80_0000);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, false);
    assert_eq!(f32_bits(&s, 0), 0x3f80_0000);
    assert_eq!(s.fpsr, FPSR_IDC_BIT);

    // Without FZ the subnormal is added exactly, but the sum rounds to 1.0 and is inexact.
    s.fpcr = 0;
    s.fpsr = 0;
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, false);
    assert_eq!(f32_bits(&s, 0), 0x3f80_0000);
    assert_eq!(s.fpsr, FPSR_IXC_BIT);

    // A subnormal result is flushed to zero with Underflow, and FZ flushing is exact here so
    // Inexact is not raised.
    s.fpcr = FPCR_FZ as u32;
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x0080_0000); // min normal
    set_f32_bits(&mut s, 2, 0x3f00_0000); // 0.5
    fp_bin(&mut s, &mut m, FpBinaryOp::Mul, false);
    assert_eq!(f32_bits(&s, 0), 0);
    assert_eq!(s.fpsr, FPSR_UFC_BIT);

    // The same product without FZ is the exact subnormal 2^-127.
    s.fpcr = 0;
    s.fpsr = 0;
    fp_bin(&mut s, &mut m, FpBinaryOp::Mul, false);
    assert_eq!(f32_bits(&s, 0), 0x0040_0000);
    assert_eq!(s.fpsr, 0);

    // FCMP flushes subnormal inputs too and reports IDC.
    s.fpcr = FPCR_FZ as u32;
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x0000_0001);
    set_f32_bits(&mut s, 2, 0);
    run(
        &mut s,
        &mut m,
        Op::FpCompare {
            rn: 1,
            rm: 2,
            signal: false,
            zero: false,
        },
    )
    .unwrap();
    let f = s.nzcv();
    assert!(f.z() && f.c(), "flushed operands must compare equal");
    assert_eq!(s.fpsr, FPSR_IDC_BIT);
}

// ---------------------------------------------------------------- rounding modes

#[test]
fn fpcr_rounding_modes_decide_ties() {
    let mut s = new_state();
    let mut m = mem();
    // 1.0 + 2^-53 is exactly halfway between 1.0 and the next binary64.
    set_f64_bits(&mut s, 1, 0x3ff0_0000_0000_0000);
    set_f64_bits(&mut s, 2, 0x3ca0_0000_0000_0000);

    set_rm(&mut s, RoundingMode::NearestEven);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, true);
    assert_eq!(f64_bits(&s, 0), 0x3ff0_0000_0000_0000);
    set_rm(&mut s, RoundingMode::TowardPositive);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, true);
    assert_eq!(f64_bits(&s, 0), 0x3ff0_0000_0000_0001);
    set_rm(&mut s, RoundingMode::TowardNegative);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, true);
    assert_eq!(f64_bits(&s, 0), 0x3ff0_0000_0000_0000);
    set_rm(&mut s, RoundingMode::TowardZero);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, true);
    assert_eq!(f64_bits(&s, 0), 0x3ff0_0000_0000_0000);

    // The negative tie mirrors: only round-toward-minus-infinity steps away from zero.
    set_f64_bits(&mut s, 1, 0xbff0_0000_0000_0000);
    set_f64_bits(&mut s, 2, 0xbca0_0000_0000_0000);
    set_rm(&mut s, RoundingMode::NearestEven);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, true);
    assert_eq!(f64_bits(&s, 0), 0xbff0_0000_0000_0000);
    set_rm(&mut s, RoundingMode::TowardNegative);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, true);
    assert_eq!(f64_bits(&s, 0), 0xbff0_0000_0000_0001);
    set_rm(&mut s, RoundingMode::TowardPositive);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, true);
    assert_eq!(f64_bits(&s, 0), 0xbff0_0000_0000_0000);

    // The binary32 tie: 1.0 + 2^-24.
    set_f32_bits(&mut s, 1, 0x3f80_0000);
    set_f32_bits(&mut s, 2, 0x3380_0000);
    set_rm(&mut s, RoundingMode::NearestEven);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, false);
    assert_eq!(f32_bits(&s, 0), 0x3f80_0000);
    set_rm(&mut s, RoundingMode::TowardPositive);
    fp_bin(&mut s, &mut m, FpBinaryOp::Add, false);
    assert_eq!(f32_bits(&s, 0), 0x3f80_0001);
    // Broken ties are inexact.
    assert_eq!(s.fpsr & FPSR_IXC_BIT, FPSR_IXC_BIT);
}

// ---------------------------------------------------------------- float to integer

#[test]
fn fcvtzs_saturates_and_reports_ioc_without_ixc() {
    let mut s = new_state();
    let mut m = mem();

    // 1e10 does not fit in u32: saturate to u32::MAX with Invalid Operation, no Inexact.
    set_f32_bits(&mut s, 1, 1.0e10f32.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: true,
            is_64: false,
            op: FpToIntOp::Z,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), u32::MAX as u64);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // A negative value converted to unsigned saturates to zero.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, (-1.0e10f32).to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: true,
            is_64: false,
            op: FpToIntOp::Z,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // NaN converts to zero with Invalid Operation.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x7fc0_0000);
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: true,
            op: FpToIntOp::Z,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // In-range but fractional: Inexact only.
    s.fpsr = 0;
    set_f64_bits(&mut s, 1, 2.5f64.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: true,
            op: FpToIntOp::Z,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 2);
    assert_eq!(s.fpsr, FPSR_IXC_BIT);

    // -2.5 truncates toward zero.
    s.fpsr = 0;
    set_f64_bits(&mut s, 1, (-2.5f64).to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: true,
            op: FpToIntOp::Z,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), (-2i64) as u64);
    assert_eq!(s.fpsr, FPSR_IXC_BIT);

    // 2^31 exactly is out of range for a signed 32-bit destination.
    s.fpsr = 0;
    set_f64_bits(&mut s, 1, 2147483648.0f64.to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: false,
            op: FpToIntOp::Z,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), i32::MAX as u32 as u64);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // -2^31 is representable and exact.
    s.fpsr = 0;
    set_f64_bits(&mut s, 1, (-2147483648.0f64).to_bits());
    run(
        &mut s,
        &mut m,
        Op::FpToInt {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: false,
            op: FpToIntOp::Z,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(s.xr(0), 0x8000_0000);
    assert_eq!(s.fpsr, 0);
}

#[test]
fn fcvtn_and_fcvta_rounding_and_flags() {
    let mut s = new_state();
    let mut m = mem();
    let cases = [
        (FpToIntOp::N, 2.5f32, 2i32),
        (FpToIntOp::N, 3.5, 4),
        (FpToIntOp::A, 2.5, 3),
        (FpToIntOp::A, -2.5, -3),
        (FpToIntOp::P, -2.5, -2),
        (FpToIntOp::M, 2.5, 2),
    ];
    for (op, value, expected) in cases {
        s.fpsr = 0;
        set_f32_bits(&mut s, 1, value.to_bits());
        run(
            &mut s,
            &mut m,
            Op::FpToInt {
                rd: 0,
                rn: 1,
                unsigned: false,
                is_64: false,
                op,
                is_double: false,
            },
        )
        .unwrap();
        assert_eq!(s.xr(0), expected as u32 as u64, "{op:?} {value}");
        assert_eq!(s.fpsr, FPSR_IXC_BIT, "{op:?} {value}");
    }
}

// ---------------------------------------------------------------- FRINT

#[test]
fn frintn_does_not_raise_inexact_but_frintx_does() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 2.5f32.to_bits());

    fp_un(&mut s, &mut m, FpUnaryOp::RoundN, false);
    assert_eq!(f32_bits(&s, 0), 2.0f32.to_bits());
    assert_eq!(s.fpsr, 0);

    fp_un(&mut s, &mut m, FpUnaryOp::RoundX, false);
    assert_eq!(f32_bits(&s, 0), 2.0f32.to_bits());
    assert_eq!(s.fpsr, FPSR_IXC_BIT);

    // FRINTX uses FPCR.RMode.
    s.fpsr = 0;
    set_rm(&mut s, RoundingMode::TowardPositive);
    fp_un(&mut s, &mut m, FpUnaryOp::RoundX, false);
    assert_eq!(f32_bits(&s, 0), 3.0f32.to_bits());
    assert_eq!(s.fpsr, FPSR_IXC_BIT);

    // FRINTI rounds 2.5 down in -inf mode too, but unlike FRINTX it does not report
    // Inexact (checked against qemu-aarch64 8.2.2).
    s.fpsr = 0;
    set_rm(&mut s, RoundingMode::TowardNegative);
    fp_un(&mut s, &mut m, FpUnaryOp::RoundI, false);
    assert_eq!(f32_bits(&s, 0), 2.0f32.to_bits());
    assert_eq!(s.fpsr, 0);

    // Integral input never raises Inexact.
    s.fpsr = 0;
    set_rm(&mut s, RoundingMode::NearestEven);
    set_f32_bits(&mut s, 1, 2.0f32.to_bits());
    fp_un(&mut s, &mut m, FpUnaryOp::RoundX, false);
    assert_eq!(s.fpsr, 0);

    // FRINTA rounds ties away from zero and does not raise Inexact.
    set_f32_bits(&mut s, 1, 2.5f32.to_bits());
    fp_un(&mut s, &mut m, FpUnaryOp::RoundA, false);
    assert_eq!(f32_bits(&s, 0), 3.0f32.to_bits());
    assert_eq!(s.fpsr, 0);

    // -2.5 with FRINTN rounds to -2 (ties to even), keeping the sign.
    set_f32_bits(&mut s, 1, (-2.5f32).to_bits());
    fp_un(&mut s, &mut m, FpUnaryOp::RoundN, false);
    assert_eq!(f32_bits(&s, 0), (-2.0f32).to_bits());
    assert_eq!(s.fpsr, 0);
}

// ---------------------------------------------------------------- conversions

#[test]
fn fp_compare_flags_follow_quiet_and_signalling_rules() {
    let mut s = new_state();
    let mut m = mem();
    // A quiet NaN sets NZCV=0011 without an exception.
    set_f32_bits(&mut s, 1, 0x7fc0_0001);
    set_f32_bits(&mut s, 2, 0x3f80_0000);
    run(
        &mut s,
        &mut m,
        Op::FpCompare {
            rn: 1,
            rm: 2,
            signal: false,
            zero: false,
        },
    )
    .unwrap();
    assert_eq!(s.fpsr, 0);
    let f = s.nzcv();
    assert!(!f.n() && !f.z() && f.c() && f.v());
    // FCMPE signals for the same quiet NaN.
    run(
        &mut s,
        &mut m,
        Op::FpCompare {
            rn: 1,
            rm: 2,
            signal: true,
            zero: false,
        },
    )
    .unwrap();
    assert_eq!(s.fpsr, FPSR_IOC_BIT);
    // FCMP still signals for a signalling NaN.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x7f80_0001);
    run(
        &mut s,
        &mut m,
        Op::FpCompare {
            rn: 1,
            rm: 2,
            signal: false,
            zero: false,
        },
    )
    .unwrap();
    assert_eq!(s.fpsr, FPSR_IOC_BIT);
}

#[test]
fn fp_convert_propagates_nan_payloads_and_honours_dn() {
    let mut s = new_state();
    let mut m = mem();
    // FCVT single -> double keeps the sign, widens the payload and quiets it.
    set_f32_bits(&mut s, 1, 0xffc0_1234);
    run(
        &mut s,
        &mut m,
        Op::FpConvert {
            rd: 0,
            rn: 1,
            op: FpConvertOp::Fp,
            from: 4,
            to: 8,
        },
    )
    .unwrap();
    let bits = f64_bits(&s, 0);
    assert_eq!(bits >> 63, 1);
    assert_eq!(bits & 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000);
    assert_eq!(bits & ((1u64 << 52) - 1), (0x1234u64 << 29) | (1 << 51));
    assert_eq!(s.fpsr, 0);

    // With DN the result is the default NaN regardless of the source payload.
    s.fpcr = FPCR_DN as u32;
    run(
        &mut s,
        &mut m,
        Op::FpConvert {
            rd: 0,
            rn: 1,
            op: FpConvertOp::Fp,
            from: 4,
            to: 8,
        },
    )
    .unwrap();
    assert_eq!(f64_bits(&s, 0), 0x7ff8_0000_0000_0000);

    // Narrowing rounds correctly: 1.0 + 2^-24 (halfway) to binary32.
    s.fpcr = 0;
    set_f64_bits(&mut s, 1, 1.0f64.to_bits() + 1);
    run(
        &mut s,
        &mut m,
        Op::FpConvert {
            rd: 0,
            rn: 1,
            op: FpConvertOp::Fp,
            from: 8,
            to: 4,
        },
    )
    .unwrap();
    // 1.0 + 2^-52 is far below half an f32 ulp, so it rounds to 1.0 with Inexact.
    assert_eq!(f32_bits(&s, 0), 1.0f32.to_bits());
    assert_eq!(s.fpsr, FPSR_IXC_BIT);
}

#[test]
fn int_to_fp_respects_the_rounding_mode() {
    let mut s = new_state();
    let mut m = mem();
    s.set_xr(1, i64::MAX as u64);
    set_rm(&mut s, RoundingMode::NearestEven);
    run(
        &mut s,
        &mut m,
        Op::IntToFp {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: true,
            op: rox_a64::IntToFpOp::S,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(f64_bits(&s, 0), 0x43e0_0000_0000_0000); // rounds up to 2^63
    assert_eq!(s.fpsr, FPSR_IXC_BIT);

    // Toward zero the same integer rounds down to the previous binary64.
    s.fpsr = 0;
    set_rm(&mut s, RoundingMode::TowardZero);
    run(
        &mut s,
        &mut m,
        Op::IntToFp {
            rd: 0,
            rn: 1,
            unsigned: false,
            is_64: true,
            op: rox_a64::IntToFpOp::S,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(f64_bits(&s, 0), 0x43df_ffff_ffff_ffff);
    assert_eq!(s.fpsr, FPSR_IXC_BIT);

    // A tiny unsigned value is exact.
    s.fpsr = 0;
    s.set_xr(1, 7);
    run(
        &mut s,
        &mut m,
        Op::IntToFp {
            rd: 0,
            rn: 1,
            unsigned: true,
            is_64: false,
            op: rox_a64::IntToFpOp::U,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 7.0f32.to_bits());
    assert_eq!(s.fpsr, 0);
}

// ---------------------------------------------------------------- estimates

#[test]
fn scalar_frecpe_frsqrte_use_the_architected_estimates() {
    let mut s = new_state();
    let mut m = mem();

    // FRECPE s0, s1 (encoding 0x5EA1D820); 1/3.0 estimates to 0x3eaa8000.
    set_f32_bits(&mut s, 1, 3.0f32.to_bits());
    run(&mut s, &mut m, Op::Simd { word: 0x5EA1_D820 }).unwrap();
    assert_eq!(f32_bits(&s, 0), 0x3eaa_8000);
    assert_eq!(s.fpsr, 0);

    // FRSQRTE s0, s1 (0x7EA1D820); 1/sqrt(2.0) estimates to 0x3f348000.
    set_f32_bits(&mut s, 1, 2.0f32.to_bits());
    run(&mut s, &mut m, Op::Simd { word: 0x7EA1_D820 }).unwrap();
    assert_eq!(f32_bits(&s, 0), 0x3f34_8000);

    // FRECPE d0, d1 (0x5EE1D820); 1/3.0.
    set_f64_bits(&mut s, 1, 3.0f64.to_bits());
    run(&mut s, &mut m, Op::Simd { word: 0x5EE1_D820 }).unwrap();
    assert_eq!(f64_bits(&s, 0), 0x3fd5_5000_0000_0000);

    // FRSQRTE d0, d1 (0x7EE1D820); 1/sqrt(4.0) = 0.5 exactly-ish.
    set_f64_bits(&mut s, 1, 4.0f64.to_bits());
    run(&mut s, &mut m, Op::Simd { word: 0x7EE1_D820 }).unwrap();
    assert_eq!(f64_bits(&s, 0), 0x3fdf_f000_0000_0000);

    // A tiny input overflows the estimate: +inf with OFC|IXC, which no host reciprocal does.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x0000_0001);
    run(&mut s, &mut m, Op::Simd { word: 0x5EA1_D820 }).unwrap();
    assert_eq!(f32_bits(&s, 0), 0x7f80_0000);
    assert_eq!(s.fpsr, FPSR_OFC_BIT | FPSR_IXC_BIT);

    // A signalling NaN is quieted with Invalid Operation; a quiet one propagates silently.
    s.fpsr = 0;
    set_f32_bits(&mut s, 1, 0x7f80_0001);
    run(&mut s, &mut m, Op::Simd { word: 0x5EA1_D820 }).unwrap();
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0001);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);
}

#[test]
fn vector_frecpe_frsqrte_run_per_lane() {
    let mut s = new_state();
    let mut m = mem();
    // Four single-precision lanes, all 3.0: FRECPE v0.4s, v1.4s (0x4EA1D820).
    let packed = (3.0f32.to_bits() as u128) * 0x1_0000_0001_0000_0001_0000_0001u128;
    s.set_vr(1, packed);
    run(&mut s, &mut m, Op::Simd { word: 0x4EA1_D820 }).unwrap();
    let lane = 0x3eaa_8000u128;
    assert_eq!(s.vr(0), lane | (lane << 32) | (lane << 64) | (lane << 96));

    // Two double lanes, both 4.0: FRSQRTE v0.2d, v1.2d (0x6EE1D820).
    s.set_vr(1, (4.0f64.to_bits() as u128) * 0x1_0000_0000_0000_0001u128);
    run(&mut s, &mut m, Op::Simd { word: 0x6EE1_D820 }).unwrap();
    let lane = 0x3fdf_f000_0000_0000u128;
    assert_eq!(s.vr(0), lane | (lane << 64));

    // A 64-bit vector clears the upper half.
    s.set_vr(0, u128::MAX);
    s.set_vr(1, (3.0f64.to_bits() as u128) * 0x1_0000_0000_0000_0001u128);
    run(&mut s, &mut m, Op::Simd { word: 0x0EE1_D820 }).unwrap();
    assert_eq!(s.vr(0), 0x3fd5_5000_0000_0000);
}

#[test]
fn fjcvtzs_matches_javascript_to_int32() {
    let mut s = new_state();
    let mut m = mem();
    let word = |rn: u32, rd: u32| 0x1E7E_0000 | (rn << 5) | rd;

    let cases: [(u64, u64, u32); 7] = [
        (2.5f64.to_bits(), 2, FPSR_IXC_BIT),
        (0.5f64.to_bits(), 0, FPSR_IXC_BIT),
        ((-0.5f64).to_bits(), 0, FPSR_IXC_BIT),
        (2147483648.0f64.to_bits(), 0x8000_0000, FPSR_IOC_BIT),
        ((-2147483648.0f64).to_bits(), 0x8000_0000, 0),
        (4294967297.0f64.to_bits(), 1, FPSR_IOC_BIT),
        (0x7ff8_0000_0000_0000, 0, FPSR_IOC_BIT), // NaN -> zero
    ];
    for (bits, expected, fpsr) in cases {
        s.fpsr = 0;
        set_f64_bits(&mut s, 1, bits);
        run(&mut s, &mut m, Op::Simd { word: word(1, 0) }).unwrap();
        assert_eq!(s.xr(0), expected, "fjcvtzs({bits:#018x})");
        assert_eq!(s.fpsr, fpsr, "fjcvtzs({bits:#018x}) flags");
    }

    // Values at or above 2^63 still produce the exact low 32 bits.
    s.fpsr = 0;
    set_f64_bits(&mut s, 1, 9223372036854775808.0f64.to_bits()); // 2^63
    run(&mut s, &mut m, Op::Simd { word: word(1, 0) }).unwrap();
    assert_eq!(s.xr(0), 0);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);

    // Infinities convert to zero as well.
    for bits in [f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits()] {
        s.fpsr = 0;
        set_f64_bits(&mut s, 1, bits);
        run(&mut s, &mut m, Op::Simd { word: word(1, 0) }).unwrap();
        assert_eq!(s.xr(0), 0, "fjcvtzs({bits:#018x})");
        assert_eq!(s.fpsr, FPSR_IOC_BIT);
    }
}

// ---------------------------------------------------------------- guest program

#[test]
fn guest_program_fp_bits_differ_from_the_host() {
    // fdiv s0, s1, s2 ; fmov w0, s0 ; brk #0
    // s1 = +0.0, s2 = +0.0. Arm returns the positive default NaN 0x7fc00000; x86 SSE's
    // invalid-operation result is the negative QNaN 0xffc00000.
    let mut s = new_state();
    let mut m = mem();
    m.write_u32(PC, 0x1E22_1820).unwrap();
    m.write_u32(PC + 4, 0x1E26_0000).unwrap();
    m.write_u32(PC + 8, 0xD420_0000).unwrap();
    set_f32_bits(&mut s, 1, 0);
    set_f32_bits(&mut s, 2, 0);
    step(&mut s, &mut m).unwrap();
    step(&mut s, &mut m).unwrap();
    assert_eq!(s.xr(0), 0x7fc0_0000);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);
    assert!(matches!(step(&mut s, &mut m), Err(Trap::Breakpoint { .. })));

    // Show that the host value really is different, so this test would fail if the interpreter
    // still executed the operation with host floats.
    #[cfg(target_arch = "x86_64")]
    {
        let a = core::hint::black_box(0.0f32);
        let b = core::hint::black_box(0.0f32);
        let host = a / b;
        assert_eq!(host.to_bits(), 0xffc0_0000);
    }

    // A second guest program: fsqrts3, s4 over -1.0 then fcvtzs w2, s3. The conversion of the
    // resulting default NaN yields zero with Invalid Operation.
    let mut s = new_state();
    let mut m = mem();
    m.write_u32(PC, 0x1E21_C083).unwrap(); // fsqrt s3, s4
    m.write_u32(PC + 4, 0x1E38_0062).unwrap(); // fcvtzs w2, s3
    m.write_u32(PC + 8, 0xD420_0000).unwrap();
    set_f32_bits(&mut s, 4, 0xbf80_0000);
    step(&mut s, &mut m).unwrap();
    step(&mut s, &mut m).unwrap();
    assert_eq!(f32_bits(&s, 3), 0x7fc0_0000);
    assert_eq!(s.xr(2), 0);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);
}

#[test]
fn fused_multiply_add_rounds_once() {
    let mut s = new_state();
    let mut m = mem();
    // (1 + 2^-23) * (1 - 2^-23) - 1 = -2^-46 exactly. A separate mul rounds the product to 1.0
    // first, so the host-float path returned +0.0 here.
    set_f32_bits(&mut s, 1, 0x3f80_0001);
    set_f32_bits(&mut s, 2, 0x3f7f_fffe);
    set_f32_bits(&mut s, 3, 0xbf80_0000);
    run(
        &mut s,
        &mut m,
        Op::FpTernary {
            rd: 0,
            rn: 1,
            rm: 2,
            ra: 3,
            op: FpTernaryOp::Madd,
            is_double: false,
        },
    )
    .unwrap();
    assert_eq!(f32_bits(&s, 0), 0xa880_0000);
    assert_eq!(s.fpsr, 0);

    // The same operands multiplied separately do round to 1.0, which is what makes the fused
    // result a real semantic difference.
    fp_bin(&mut s, &mut m, FpBinaryOp::Mul, false);
    assert_eq!(f32_bits(&s, 0), 0x3f80_0000);
}

#[test]
fn fma_flushed_addend_reports_idc() {
    // FPCR.FZ = 1: the subnormal addend flushes to zero before the fused add. The product is
    // nonzero, so fma_bits reaches its final rounding and must keep the flush's IDC. qemu
    // reports FPSR 0x80 for both widths with these inputs.
    for double in [false, true] {
        let mut s = new_state();
        let mut m = mem();
        s.fpcr = FPCR_FZ as u32;
        if double {
            set_f64_bits(&mut s, 1, 0x3ff0_0000_0000_0000);
            set_f64_bits(&mut s, 2, 0x3ff0_0000_0000_0000);
            set_f64_bits(&mut s, 3, 1);
        } else {
            set_f32_bits(&mut s, 1, 0x3f80_0000);
            set_f32_bits(&mut s, 2, 0x3f80_0000);
            set_f32_bits(&mut s, 3, 1);
        }
        run(
            &mut s,
            &mut m,
            Op::FpTernary {
                rd: 0,
                rn: 1,
                rm: 2,
                ra: 3,
                op: FpTernaryOp::Madd,
                is_double: double,
            },
        )
        .unwrap();
        if double {
            assert_eq!(f64_bits(&s, 0), 0x3ff0_0000_0000_0000);
        } else {
            assert_eq!(f32_bits(&s, 0), 0x3f80_0000);
        }
        assert_eq!(s.fpsr, FPSR_IDC_BIT, "double={double}");
    }
    // Without FZ the addend is kept and the same operation is merely inexact.
    let mut s = new_state();
    let mut m = mem();
    set_f64_bits(&mut s, 1, 0x3ff0_0000_0000_0000);
    set_f64_bits(&mut s, 2, 0x3ff0_0000_0000_0000);
    set_f64_bits(&mut s, 3, 1);
    run(
        &mut s,
        &mut m,
        Op::FpTernary {
            rd: 0,
            rn: 1,
            rm: 2,
            ra: 3,
            op: FpTernaryOp::Madd,
            is_double: true,
        },
    )
    .unwrap();
    assert_eq!(s.fpsr, FPSR_IXC_BIT);
}

#[test]
fn fmulx_flushes_a_denormal_before_infinity_times_zero() {
    // FPCR.FZ makes the denormal operand a signed zero first, so FMULX takes its infinity
    // times zero special case and returns 2.0 with IDC rather than the default NaN with IOC.
    // Values checked against qemu-aarch64 8.2.2.
    for double in [false, true] {
        let mut s = new_state();
        let mut m = mem();
        s.fpcr = FPCR_FZ as u32;
        if double {
            set_f64_bits(&mut s, 1, 1);
            set_f64_bits(&mut s, 2, 0x7ff0_0000_0000_0000);
        } else {
            set_f32_bits(&mut s, 1, 1);
            set_f32_bits(&mut s, 2, 0x7f80_0000);
        }
        fp_bin(&mut s, &mut m, FpBinaryOp::Fmulx, double);
        if double {
            assert_eq!(f64_bits(&s, 0), 0x4000_0000_0000_0000, "double");
        } else {
            assert_eq!(f32_bits(&s, 0), 0x4000_0000, "single");
        }
        assert_eq!(s.fpsr, FPSR_IDC_BIT, "double={double}");
    }
    // Without FZ the denormal is a real nonzero operand: the product is infinity and the
    // special case does not apply.
    let mut s = new_state();
    let mut m = mem();
    set_f64_bits(&mut s, 1, 1);
    set_f64_bits(&mut s, 2, 0x7ff0_0000_0000_0000);
    fp_bin(&mut s, &mut m, FpBinaryOp::Fmulx, true);
    assert_eq!(f64_bits(&s, 0), 0x7ff0_0000_0000_0000);
    assert_eq!(s.fpsr, 0);
}

#[test]
fn fmulx_turns_infinity_times_zero_into_two() {
    let mut s = new_state();
    let mut m = mem();
    set_f32_bits(&mut s, 1, 0x7f80_0000);
    set_f32_bits(&mut s, 2, 0);
    // FMUL raises Invalid Operation and produces the default NaN.
    fp_bin(&mut s, &mut m, FpBinaryOp::Mul, false);
    assert_eq!(f32_bits(&s, 0), 0x7fc0_0000);
    assert_eq!(s.fpsr, FPSR_IOC_BIT);
    // FMULX is the exact multiply of the reciprocal refinement: 2.0, no flags.
    s.fpsr = 0;
    fp_bin(&mut s, &mut m, FpBinaryOp::Fmulx, false);
    assert_eq!(f32_bits(&s, 0), 0x4000_0000);
    assert_eq!(s.fpsr, 0);
}

#[test]
fn scalar_fmulx_infinity_times_zero_keeps_the_product_sign() {
    // qemu-aarch64 8.2.2: the special case has magnitude 2.0 and the exclusive-or of the
    // operand signs. All four sign combinations, binary32 and binary64.
    for double in [false, true] {
        for (a_neg, b_neg) in [(false, false), (false, true), (true, false), (true, true)] {
            let sign = if a_neg ^ b_neg { 1u64 } else { 0 };
            let mut s = new_state();
            let mut m = mem();
            if double {
                set_f64_bits(&mut s, 1, 0x7ff0_0000_0000_0000 | (u64::from(a_neg) << 63));
                set_f64_bits(&mut s, 2, 0x8000_0000_0000_0000 & (u64::from(b_neg) << 63));
            } else {
                set_f32_bits(&mut s, 1, 0x7f80_0000 | (u32::from(a_neg) << 31));
                set_f32_bits(&mut s, 2, 0x8000_0000 & (u32::from(b_neg) << 31));
            }
            s.fpsr = 0;
            fp_bin(&mut s, &mut m, FpBinaryOp::Fmulx, double);
            if double {
                assert_eq!(
                    f64_bits(&s, 0),
                    0x4000_0000_0000_0000 | (sign << 63),
                    "double a_neg={a_neg} b_neg={b_neg}"
                );
            } else {
                assert_eq!(
                    f32_bits(&s, 0),
                    0x4000_0000 | ((sign as u32) << 31),
                    "single a_neg={a_neg} b_neg={b_neg}"
                );
            }
            assert_eq!(s.fpsr, 0, "FMULX must not raise Invalid Operation");
        }
    }
}

#[test]
fn fcmp_against_zero_uses_a_zero_operand_not_v0() {
    let mut s = new_state();
    let mut m = mem();
    // fcmp d0, #0.0
    let op = Op::FpCompare {
        rn: 0,
        rm: 0,
        signal: false,
        zero: true,
    };
    let inst = Inst {
        addr: PC,
        word: 0x1e60_2008,
        op,
    };
    set_f64_bits(&mut s, 0, 1.0f64.to_bits());
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(
        s.nzcv(),
        rox_state::Nzcv::from_flags(false, false, true, false)
    );
    set_f64_bits(&mut s, 0, 0.0f64.to_bits());
    execute(&mut s, &mut m, &inst).unwrap();
    assert_eq!(
        s.nzcv(),
        rox_state::Nzcv::from_flags(false, true, true, false)
    );
}
