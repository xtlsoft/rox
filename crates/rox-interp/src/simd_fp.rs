//! Advanced SIMD floating-point execution from raw encodings.
//!
//! The rox-a64 decoder deliberately leaves the Advanced SIMD (NEON) space as
//! `Op::Simd { word }`, so the interpreter decodes the floating-point families itself. Every
//! operation here works per element through rox-softfloat, which keeps NaN propagation,
//! FPCR rounding / `DN` / `FZ` and the cumulative FPSR flags identical to the scalar FP path.
//!
//! Three encoding groups cover the slice:
//!
//! * **three same** `0 Q U 01110 v sz 1 Rm opcode(15:11) 1 Rn Rd`, where bit 23 is the
//!   operation variant (FADD/FSUB, FMAX/FMIN, FMLA/FMLS, ...) and bit 22 is the lane format
//!   (0 = 2S/4S, 1 = 2D). The scalar forms use the `0111 1110` prefix and the same opcode
//!   field; only the operations the architecture defines on scalars appear there (FABD,
//!   FACGE, FACGT, FADDP and the FMULX/FRECPS/FRSQRTS refinement steps).
//! * **two register miscellaneous** `0 Q U 01110 ... opcode(23, 16:12) 10 Rn Rd`, with bits
//!   20:17 zero. Bit 23 folds into the opcode, which is why FABS (0x2F) and FRECPE (0x3D)
//!   differ in their top bit. The scalar forms use the `0101 1110` prefix (bit 28 set) and
//!   the same opcode; bit 22 is the lane format where the operation has one.
//! * **fixed-point VCVT** `0 Q U 01111 0 immh immb opcode(15:11) 1 Rn Rd` with opcode 11100
//!   (SCVTF/UCVTF) or 11111 (FCVTZS/FCVTZU); `immh` supplies the element size (32 or 64) and
//!   `fbits = 2 * esize - immh:immb`.
//!
//! Register comparisons write an all-ones / all-zeros element mask. FP-to-integer conversions
//! saturate, set IOC when the value is unrepresentable (NaN, infinity or out of range) and IXC
//! when the truncation dropped fractional bits.

use super::*;

/// The floating-point three-same operations. `Addp` is pairwise and only `Abd`, `AcGe`,
/// `AcGt`, the `CmEq`/`CmGe`/`CmGt` register compares, `Addp`, `Mulx`, `Recps` and `Rsqrts`
/// exist as scalar forms.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fp3 {
    Add,
    Sub,
    Mul,
    Mulx,
    Div,
    Max,
    Min,
    MaxNm,
    MinNm,
    Fmla,
    Fmls,
    Addp,
    Abd,
    CmEq,
    CmGe,
    CmGt,
    AcGe,
    AcGt,
    Recps,
    Rsqrts,
}

/// Decode the (opcode, variant, U) field of a three-same floating-point encoding.
///
/// `variant` is bit 23 and `u` bit 29. The reserved combinations return `None`, so an
/// unallocated word traps instead of executing some other operation.
fn fp3_op(u: bool, variant: bool, opcode: u32) -> Option<Fp3> {
    use Fp3::*;
    Some(match (opcode, variant, u) {
        (0x18, false, false) => MaxNm,
        (0x18, true, false) => MinNm,
        (0x19, false, false) => Fmla,
        (0x19, true, false) => Fmls,
        (0x1A, false, false) => Add,
        (0x1A, false, true) => Addp,
        (0x1A, true, false) => Sub,
        (0x1A, true, true) => Abd,
        (0x1B, false, false) => Mulx,
        (0x1B, false, true) => Mul,
        (0x1C, false, false) => CmEq,
        (0x1C, false, true) => CmGe,
        (0x1C, true, true) => CmGt,
        (0x1D, false, true) => AcGe,
        (0x1D, true, true) => AcGt,
        (0x1E, false, false) => Max,
        (0x1E, true, false) => Min,
        (0x1F, false, false) => Recps,
        (0x1F, false, true) => Div,
        (0x1F, true, false) => Rsqrts,
        _ => return None,
    })
}

/// An all-ones mask for a successful quiet comparison.
fn cmp32(result: (bool, FpFlags)) -> (u32, FpFlags) {
    (if result.0 { u32::MAX } else { 0 }, result.1)
}

fn cmp64(result: (bool, FpFlags)) -> (u64, FpFlags) {
    (if result.0 { u64::MAX } else { 0 }, result.1)
}

fn bits32(result: (F32, FpFlags)) -> (u32, FpFlags) {
    (result.0.to_bits(), result.1)
}

/// The ordering relations the vector compares encode (2 = EQ, 3 = GE, 4 = GT, 5 = LE,
/// 6 = LT).
fn relation_holds(ordering: Option<Ordering>, relation: u8) -> bool {
    match relation {
        2 => ordering == Some(Ordering::Equal),
        3 => matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
        4 => ordering == Some(Ordering::Greater),
        5 => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
        _ => ordering == Some(Ordering::Less),
    }
}

/// A signaling comparison. AdvSIMD raises Invalid Operation for *any* NaN operand in
/// FCMGE/FCMGT/FCMLE/FCMLT and the abs variants (FCMEQ and FCMEQ #0 are the quiet pair), while
/// FCMP and FCMPE remain the scalar quiet/signaling pair.
fn sig_cmp32(a: F32, b: F32, relation: u8, env: FpEnv) -> (u32, FpFlags) {
    let (ordering, flags) = a.compare_signaling(b, env);
    (
        if relation_holds(ordering, relation) {
            u32::MAX
        } else {
            0
        },
        flags,
    )
}

fn sig_cmp64(a: F64, b: F64, relation: u8, env: FpEnv) -> (u64, FpFlags) {
    let (ordering, flags) = a.compare_signaling(b, env);
    (
        if relation_holds(ordering, relation) {
            u64::MAX
        } else {
            0
        },
        flags,
    )
}

fn bits64(result: (F64, FpFlags)) -> (u64, FpFlags) {
    (result.0.to_bits(), result.1)
}

/// One binary32 element of a three-same operation. `d` is the destination element, used only
/// by the fused multiply-add family.
fn fp3_lane32(op: Fp3, a: u32, b: u32, d: u32, env: FpEnv) -> (u32, FpFlags) {
    let fa = F32::from_bits(a);
    let fb = F32::from_bits(b);
    let fd = F32::from_bits(d);
    use Fp3::*;
    match op {
        Add => bits32(fa.add(fb, env)),
        Sub => bits32(fa.sub(fb, env)),
        Mul => bits32(fa.mul(fb, env)),
        Mulx => bits32(fmulx32(fa, fb, env)),
        Div => bits32(fa.div(fb, env)),
        Max => bits32(fa.max(fb, env)),
        Min => bits32(fa.min(fb, env)),
        MaxNm => bits32(fa.maxnum(fb, env)),
        MinNm => bits32(fa.minnum(fb, env)),
        Fmla => bits32(fp_ternary32(FpTernaryOp::Madd, fa, fb, fd, env)),
        Fmls => bits32(fp_ternary32(FpTernaryOp::Msub, fa, fb, fd, env)),
        Recps => bits32(frecps32(fa, fb, env)),
        Rsqrts => bits32(frsqrts32(fa, fb, env)),
        // FABD is the absolute value of the subtraction, NaN processing included: a
        // propagated NaN has its sign cleared, which falls out of the abs.
        Abd => {
            let (diff, flags) = fa.sub(fb, env);
            (diff.abs().to_bits(), flags)
        }
        CmEq => cmp32(fa.compare_eq(fb, env)),
        CmGe => sig_cmp32(fa, fb, 3, env),
        CmGt => sig_cmp32(fa, fb, 4, env),
        AcGe => sig_cmp32(fa.abs(), fb.abs(), 3, env),
        AcGt => sig_cmp32(fa.abs(), fb.abs(), 4, env),
        Addp => unreachable!("pairwise add is executed by the caller"),
    }
}

/// One binary64 element of a three-same operation.
fn fp3_lane64(op: Fp3, a: u64, b: u64, d: u64, env: FpEnv) -> (u64, FpFlags) {
    let fa = F64::from_bits(a);
    let fb = F64::from_bits(b);
    let fd = F64::from_bits(d);
    use Fp3::*;
    match op {
        Add => bits64(fa.add(fb, env)),
        Sub => bits64(fa.sub(fb, env)),
        Mul => bits64(fa.mul(fb, env)),
        Mulx => bits64(fmulx64(fa, fb, env)),
        Div => bits64(fa.div(fb, env)),
        Max => bits64(fa.max(fb, env)),
        Min => bits64(fa.min(fb, env)),
        MaxNm => bits64(fa.maxnum(fb, env)),
        MinNm => bits64(fa.minnum(fb, env)),
        Fmla => bits64(fp_ternary64(FpTernaryOp::Madd, fa, fb, fd, env)),
        Fmls => bits64(fp_ternary64(FpTernaryOp::Msub, fa, fb, fd, env)),
        Recps => bits64(frecps64(fa, fb, env)),
        Rsqrts => bits64(frsqrts64(fa, fb, env)),
        Abd => {
            let (diff, flags) = fa.sub(fb, env);
            (diff.abs().to_bits(), flags)
        }
        CmEq => cmp64(fa.compare_eq(fb, env)),
        CmGe => sig_cmp64(fa, fb, 3, env),
        CmGt => sig_cmp64(fa, fb, 4, env),
        AcGe => sig_cmp64(fa.abs(), fb.abs(), 3, env),
        AcGt => sig_cmp64(fa.abs(), fb.abs(), 4, env),
        Addp => unreachable!("pairwise add is executed by the caller"),
    }
}

/// Execute one three-same element of either format.
fn fp3_lane(op: Fp3, double: bool, a: u64, b: u64, d: u64, env: FpEnv) -> (u64, FpFlags) {
    if double {
        fp3_lane64(op, a, b, d, env)
    } else {
        let (bits, flags) = fp3_lane32(op, a as u32, b as u32, d as u32, env);
        (u64::from(bits), flags)
    }
}

/// The sum of the two adjacent lanes of `value` at `base`.
fn fp3_pairwise(value: u128, width: u32, base: u32, double: bool, env: FpEnv) -> (u64, FpFlags) {
    let x = simd_lane(value, width, base);
    let y = simd_lane(value, width, base + 1);
    fp3_lane(Fp3::Add, double, x, y, 0, env)
}

/// Advanced SIMD three-same floating point, vector and scalar forms.
fn fp_three_same(state: &mut CpuState, word: u32) -> bool {
    // The vector class is 0 Q x 01110; forcing bit 28 clear keeps the scalar prefix
    // (0 1 1 11110) out of the vector path.
    let vector = (word & 0x1F20_0400) == 0x0E20_0400;
    let scalar = (word & 0xDF20_0400) == 0x5E20_0400;
    if !vector && !scalar {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let variant = word & (1 << 23) != 0;
    let double = word & (1 << 22) != 0;
    let Some(op) = fp3_op(u, variant, (word >> 11) & 0x1f) else {
        return false;
    };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let a = state.vr(rn);
    let b = state.vr(rm);
    let d = state.vr(rd);
    let width = if double { 64 } else { 32 };
    let mut flags = FpFlags::empty();

    if scalar {
        // The scalar space only carries the refinement steps and the absolute-difference
        // compares; the plain arithmetic forms live in the scalar two-source encoding, which
        // rox-a64 decodes directly.
        if !matches!(
            op,
            Fp3::Abd
                | Fp3::AcGe
                | Fp3::AcGt
                | Fp3::CmEq
                | Fp3::CmGe
                | Fp3::CmGt
                | Fp3::Mulx
                | Fp3::Recps
                | Fp3::Rsqrts
        ) {
            return false;
        }
        let mut out = 0u128;
        let x = simd_lane(a, width, 0);
        let y = simd_lane(b, width, 0);
        let z = simd_lane(d, width, 0);
        let (bits, extra) = fp3_lane(op, double, x, y, z, env);
        flags = extra;
        simd_set_lane(&mut out, width, 0, bits);
        fpsr_insert(state, flags);
        state.set_vr(rd, out);
        return true;
    }

    // A binary64 vector is always .2d.
    if double && !q {
        return false;
    }
    let lanes = simd_lanes(q, width);
    let mut out = 0u128;
    if op == Fp3::Addp {
        // Each half of the destination is the sum of adjacent pairs of one source: Vn for the
        // low half, Vm for the high half.
        let half = lanes / 2;
        let mut i = 0;
        while i < lanes {
            let src = if i < half { a } else { b };
            let base = (i % half) * 2;
            let (bits, extra) = fp3_pairwise(src, width, base, double, env);
            flags = flags.union(extra);
            simd_set_lane(&mut out, width, i, bits);
            i += 1;
        }
    } else {
        let mut i = 0;
        while i < lanes {
            let x = simd_lane(a, width, i);
            let y = simd_lane(b, width, i);
            let z = simd_lane(d, width, i);
            let (bits, extra) = fp3_lane(op, double, x, y, z, env);
            flags = flags.union(extra);
            simd_set_lane(&mut out, width, i, bits);
            i += 1;
        }
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

/// Advanced SIMD scalar pairwise: `FADDP <Sd>, <Vn>.2S` / `FADDP <Dd>, <Vn>.2D`.
///
/// The encoding is the scalar-pairwise group (`0111 1110 1 sz 1 0000 0 1101 1 0`), not the
/// scalar three-same group: bit 10 is clear and bits 20:16 are the fixed `10000` field.
fn fp_scalar_pairwise(state: &mut CpuState, word: u32) -> bool {
    if (word & 0xFF3F_FC00) != 0x7E30_D800 {
        return false;
    }
    let double = word & (1 << 22) != 0;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let width = if double { 64 } else { 32 };
    let src = state.vr(rn);
    let x = simd_lane(src, width, 0);
    let y = simd_lane(src, width, 1);
    let (bits, flags) = fp3_lane(Fp3::Add, double, x, y, 0, env);
    fpsr_insert(state, flags);
    let mut out = 0u128;
    simd_set_lane(&mut out, width, 0, bits);
    state.set_vr(rd, out);
    true
}

/// Advanced SIMD floating-point pairwise (`FADDP/FMAXP/FMINP/FMAXNMP/FMINNMP`), vector forms.
///
/// The encoding is the three-same group (`0 Q U 01110 size 1 Rm opcode 1 Rn Rd`, or the FP16
/// three-same group), selected by the (size, opcode, minimum) combination with U = 1: U = 0
/// is the lane-wise `FMAX`/`FMIN`/`FMAXNM`/`FMINNM` at either Q. Each result lane is the
/// operation over an adjacent source pair: the low half comes from Vn, the high half from Vm.
pub(crate) fn fp_pairwise(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x9F00_0C00) != 0x0E00_0400 {
        return false;
    }
    let q = word & (1 << 30) != 0;
    // The FP pairwise forms are the U = 1 half of the three-same space for every Q: with
    // U = 0 the same (size, opcode) pairs are the plain FMAX/FMIN/FMAXNM/FMINNM, which an
    // earlier "Q mirrors U" rule misread as pairwise for the 64-bit vectors (`fminnm
    // v0.2s, ...` computed FMINNMP; qemu-aarch64 agrees on the fix).
    if word & (1 << 29) == 0 {
        return false;
    }
    let size_code = (word >> 21) & 3;
    let opcode = (word >> 12) & 0xf;
    let minimum = word & (1 << 23) != 0;
    let op = match (size_code, opcode, minimum) {
        // FADDP already has a working adjacent-pair implementation in the three-same path;
        // leave it there instead of duplicating (and diverging from) that lane layout.
        (1, 0xD, false) | (2, 0x1, false) | (3, 0xD, false) => return false,
        (1, 0xF, false) | (2, 0x3, false) | (3, 0xF, false) => Fp3::Max,
        (1, 0xF, true) | (2, 0x3, true) | (3, 0xF, true) => Fp3::Min,
        (1, 0xC, false) | (2, 0x0, false) | (3, 0xC, false) => Fp3::MaxNm,
        (1, 0xC, true) | (2, 0x0, true) | (3, 0xC, true) => Fp3::MinNm,
        _ => return false,
    };
    let width = match size_code {
        1 => 32u32,
        2 => 16,
        3 => 64,
        _ => return false,
    };
    if width == 64 && !q {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let a = state.vr(rn);
    let b = state.vr(rm);
    let lanes = simd_lanes(q, width);
    let half = lanes / 2;
    let env = fp_env(state);
    let mut out = 0u128;
    let mut flags = FpFlags::empty();
    let mut i = 0;
    while i < lanes {
        let src = if i < half { a } else { b };
        let base = (i % half) * 2;
        let x = simd_lane(src, width, base);
        let y = simd_lane(src, width, base + 1);
        let (bits, extra) = match width {
            16 => {
                let (bits, extra) = fp3_lane16(op, x as u16, y as u16, 0, env);
                (u64::from(bits), extra)
            }
            64 => fp3_lane64(op, x, y, 0, env),
            _ => {
                let (bits, extra) = fp3_lane32(op, x as u32, y as u32, 0, env);
                (u64::from(bits), extra)
            }
        };
        flags = flags.union(extra);
        simd_set_lane(&mut out, width, i, bits);
        i += 1;
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, out);
    true
}

/// The two-register miscellaneous floating-point operations.
#[derive(Clone, Copy)]
enum Misc {
    Abs,
    Neg,
    Sqrt,
    Recpx,
    /// Compare against +0.0 with a quiet relation (2 = EQ, 3 = GE, 4 = GT, 5 = LE, 6 = LT).
    Cmp0(u8),
    /// Round to integral with the given mode id.
    Rint(u8),
    /// FP to integer with the given rounding mode id and signedness.
    ToInt(u8, bool),
    /// Integer to FP, unsigned when the flag is set.
    ToFp(bool),
    /// FCVTL .2s -> .2d.
    Widen,
    /// FCVTN .2d -> .2s.
    Narrow,
    /// FCVTXN .2d -> .2s with round-to-odd.
    NarrowOdd,
    /// FCVTL .4h/.8h -> .4s.
    WidenHalf,
    /// FCVTN .4s -> .4h/.8h.
    NarrowHalf,
}

fn rint_mode(id: u8) -> (IntRound, bool) {
    match id {
        0 => (IntRound::NearestEven, false),
        1 => (IntRound::TowardPositive, false),
        2 => (IntRound::TowardNegative, false),
        3 => (IntRound::TowardZero, false),
        4 => (IntRound::Away, false),
        5 => (IntRound::NearestEven, true),
        6 => (IntRound::TowardZero, true),
        _ => unreachable!(),
    }
}

/// FRINTX and FRINTI round with the FPCR mode; FRINTX reports Inexact and FRINTI does not.
fn rint_fpcr_mode(id: u8, env: FpEnv) -> (IntRound, bool) {
    match id {
        5 => (IntRound::from(env.rm), true),
        _ => (IntRound::from(env.rm), false),
    }
}

fn to_int_mode(id: u8) -> IntRound {
    match id {
        0 => IntRound::NearestEven,
        1 => IntRound::TowardPositive,
        2 => IntRound::TowardNegative,
        3 => IntRound::TowardZero,
        _ => IntRound::Away,
    }
}

/// Decode the six-bit two-register miscellaneous opcode (bit 23 and bits 16:12).
fn misc_op(op: u32, u: bool, sz: bool, scalar: bool) -> Option<Misc> {
    Some(match op {
        0x2F => {
            if u {
                Misc::Neg
            } else {
                Misc::Abs
            }
        }
        0x3F => {
            if u {
                Misc::Sqrt
            } else if scalar {
                // FRECPX exists only as a scalar instruction.
                Misc::Recpx
            } else {
                return None;
            }
        }
        0x2C => Misc::Cmp0(if u { 3 } else { 4 }),
        0x2D => Misc::Cmp0(if u { 5 } else { 2 }),
        0x2E => {
            if u {
                return None;
            }
            Misc::Cmp0(6)
        }
        0x18 => Misc::Rint(if u { 4 } else { 0 }),
        0x38 => {
            if u {
                return None;
            }
            Misc::Rint(1)
        }
        0x19 => Misc::Rint(if u { 5 } else { 2 }),
        0x39 => Misc::Rint(if u { 6 } else { 3 }),
        0x1A => Misc::ToInt(0, u),
        0x3A => Misc::ToInt(1, u),
        0x1B => Misc::ToInt(2, u),
        0x3B => Misc::ToInt(3, u),
        0x1C => Misc::ToInt(4, u),
        0x1D => Misc::ToFp(u),
        0x16 => match (scalar, sz, u) {
            // FCVTXN is the only scalar narrowing conversion: round-to-odd double to single.
            (true, true, true) => Misc::NarrowOdd,
            (true, _, _) => return None,
            (false, true, false) => Misc::Narrow,
            (false, true, true) => Misc::NarrowOdd,
            (false, false, false) => Misc::NarrowHalf,
            (false, false, true) => return None,
        },
        0x17 => {
            if scalar || u {
                return None;
            }
            if sz { Misc::Widen } else { Misc::WidenHalf }
        }
        _ => return None,
    })
}

/// The scalar-prefix two-register miscellaneous group (`0101 1110` / `0111 1110`).
fn is_scalar_two_reg_misc(word: u32) -> bool {
    (word & 0xDF20_0C00) == 0x5E20_0800 && (word & 0x001E_0000) == 0
}

fn is_vector_two_reg_misc(word: u32) -> bool {
    (word & 0x1F20_0C00) == 0x0E20_0800 && (word & 0x001E_0000) == 0
}

/// FRECPX: the reciprocal of the exponent, i.e. 2^(1 - E) with E clamped to the smallest
/// normal exponent. It is not a reciprocal: 1.0 returns 2.0 and 3.0 returns 1.0. Zero and
/// subnormal inputs use the clamped exponent, so they return +-2^127 (binary32) or +-2^1023
/// (binary64); infinities return +-0. NaN handling is the shared FPProcessNaN.
fn frecpx_bits(bits: u64, double: bool, env: FpEnv) -> (u64, FpFlags) {
    let mut flags = FpFlags::empty();
    if double {
        let value = crate::flush_fp64(F64::from_bits(bits), env.fz, &mut flags);
        let bits = value.to_bits();
        if value.is_nan() {
            // A self-add performs exactly FPProcessNaN (quieting, DN, IOC for sNaN).
            let (result, extra) = bits64(value.add(value, env));
            return (result, flags.union(extra));
        }
        let sign = bits & (1u64 << 63);
        if value.is_inf() {
            return (sign, flags);
        }
        let exp_field = ((bits >> 52) & 0x7ff) as i32;
        let e = if exp_field == 0 {
            -1022
        } else {
            exp_field - 1023
        };
        let result_exp = (1024 - e) as u64;
        return (sign | (result_exp << 52), flags);
    }
    let value = crate::flush_fp32(F32::from_bits(bits as u32), env.fz, &mut flags);
    let bits = u64::from(value.to_bits());
    if value.is_nan() {
        let (result, extra) = bits32(value.add(value, env));
        return (u64::from(result), flags.union(extra));
    }
    let sign = bits & (1u64 << 31);
    if value.is_inf() {
        return (sign, flags);
    }
    let exp_field = (((bits as u32) >> 23) & 0xff) as i32;
    let e = if exp_field == 0 {
        -126
    } else {
        exp_field - 127
    };
    let result_exp = (128 - e) as u64;
    (sign | (result_exp << 23), flags)
}

/// A quiet comparison of one element against +0.0.
fn cmp_zero32(bits: u32, relation: u8, env: FpEnv) -> (u32, FpFlags) {
    let value = F32::from_bits(bits);
    if relation == 2 {
        // FCMEQ #0 is the quiet compare; the ordering forms are signaling.
        return cmp32(value.compare_eq(F32::ZERO, env));
    }
    sig_cmp32(value, F32::ZERO, relation, env)
}

fn cmp_zero64(bits: u64, relation: u8, env: FpEnv) -> (u64, FpFlags) {
    let value = F64::from_bits(bits);
    if relation == 2 {
        return cmp64(value.compare_eq(F64::ZERO, env));
    }
    sig_cmp64(value, F64::ZERO, relation, env)
}

/// One element of a FP -> integer conversion, saturating and flagging like the scalar path.
fn fp_to_int_bits(
    bits: u64,
    double: bool,
    mode: IntRound,
    unsigned: bool,
    env: FpEnv,
) -> (u64, FpFlags) {
    if double {
        let value = F64::from_bits(bits);
        if unsigned {
            let (result, flags) = value.to_u64(mode, env);
            (result, flags)
        } else {
            let (result, flags) = value.to_i64(mode, env);
            (result as u64, flags)
        }
    } else {
        let value = F32::from_bits(bits as u32);
        if unsigned {
            let (result, flags) = value.to_u32(mode, env);
            (u64::from(result), flags)
        } else {
            let (result, flags) = value.to_i32(mode, env);
            (u64::from(result as u32), flags)
        }
    }
}

/// One element of an integer -> FP conversion. `int_bits` is the width of the integer
/// operand (from the encoding) and `fp_double` the width of the floating-point result, which
/// the scalar fixed-point forms keep separate.
fn int_to_fp_bits(
    bits: u64,
    int_bits: u32,
    fp_double: bool,
    unsigned: bool,
    env: FpEnv,
) -> (u64, FpFlags) {
    // The integer width comes from the encoding (32-bit GPR / 32-bit element vs 64-bit) and
    // is independent of the destination format: "scvtf s0, x1, #2" converts all 64 bits and
    // then rounds to binary32, while "scvtf d0, w1, #2" sign-extends W1 to 64 bits.
    let signed = if int_bits == 64 {
        bits as i64
    } else {
        bits as u32 as i32 as i64
    };
    let zero_extended = if int_bits == 64 {
        bits
    } else {
        bits & 0xffff_ffff
    };
    match (int_bits, fp_double, unsigned) {
        (64, true, true) => bits64(F64::from_u64(zero_extended, env)),
        (64, true, false) => bits64(F64::from_i64(signed, env)),
        (64, false, true) => {
            let (result, flags) = bits32(F32::from_u64(zero_extended, env));
            (u64::from(result), flags)
        }
        (64, false, false) => {
            let (result, flags) = bits32(F32::from_i64(signed, env));
            (u64::from(result), flags)
        }
        (_, true, true) => bits64(F64::from_u32(zero_extended as u32, env)),
        (_, true, false) => bits64(F64::from_i32(signed as i32, env)),
        (_, false, true) => {
            let (result, flags) = bits32(F32::from_u32(zero_extended as u32, env));
            (u64::from(result), flags)
        }
        (_, false, false) => {
            let (result, flags) = bits32(F32::from_i32(signed as i32, env));
            (u64::from(result), flags)
        }
    }
}

/// Execute a two-register miscellaneous floating-point word, vector or scalar.
fn fp_two_reg_misc(state: &mut CpuState, word: u32) -> bool {
    let vector = is_vector_two_reg_misc(word);
    let scalar = is_scalar_two_reg_misc(word);
    if !vector && !scalar {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let sz = word & (1 << 22) != 0;
    let op = (((word >> 23) & 1) << 5) | ((word >> 12) & 0x1f);
    let Some(op) = misc_op(op, u, sz, scalar) else {
        return false;
    };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let src = state.vr(rn);
    let dst = state.vr(rd);
    let width = if sz { 64 } else { 32 };
    let mut flags = FpFlags::empty();

    // FCVTL/FCVTN/FCVTXN do not follow the ordinary lane layout: `sz` is fixed to 1 and Q
    // selects which half of the source (widening) or destination (narrowing) is used.
    match op {
        Misc::Widen => {
            let base = if q { 2 } else { 0 };
            let mut out = 0u128;
            let mut i = 0;
            while i < 2 {
                let value = F32::from_bits(simd_lane(src, 32, base + i) as u32);
                let (bits, extra) = bits64(value.to_f64(env));
                flags = flags.union(extra);
                simd_set_lane(&mut out, 64, i, bits);
                i += 1;
            }
            fpsr_insert(state, flags);
            state.set_vr(rd, out);
            return true;
        }
        Misc::Narrow | Misc::NarrowOdd if scalar => {
            let value = F64::from_bits(simd_lane(src, 64, 0));
            let (result, extra) = if matches!(op, Misc::NarrowOdd) {
                value.to_f32_odd(env)
            } else {
                value.to_f32(env)
            };
            fpsr_insert(state, extra);
            state.set_vr(rd, u128::from(result.to_bits()));
            return true;
        }
        Misc::Narrow | Misc::NarrowOdd => {
            let base = if q { 2 } else { 0 };
            // FCVTN writes the low half and zeroes the rest; FCVTN2 merges into the high half.
            let mut out = if q { dst } else { 0u128 };
            let mut i = 0;
            while i < 2 {
                let value = F64::from_bits(simd_lane(src, 64, i));
                let (result, extra) = if matches!(op, Misc::NarrowOdd) {
                    value.to_f32_odd(env)
                } else {
                    value.to_f32(env)
                };
                flags = flags.union(extra);
                simd_set_lane(&mut out, 32, base + i, u64::from(result.to_bits()));
                i += 1;
            }
            fpsr_insert(state, flags);
            state.set_vr(rd, out);
            return true;
        }
        Misc::WidenHalf => {
            let base = if q { 4 } else { 0 };
            let mut out = 0u128;
            let mut i = 0;
            while i < 4 {
                let value = F16::from_bits(simd_lane(src, 16, base + i) as u16);
                let (bits, extra) = bits32(value.to_f32(env));
                flags = flags.union(extra);
                simd_set_lane(&mut out, 32, i, u64::from(bits));
                i += 1;
            }
            fpsr_insert(state, flags);
            state.set_vr(rd, out);
            return true;
        }
        Misc::NarrowHalf => {
            let base = if q { 4 } else { 0 };
            // FCVTN writes the low half and zeroes the rest; FCVTN2 merges into the high half.
            let mut out = if q { dst } else { 0u128 };
            let mut i = 0;
            while i < 4 {
                let value = F32::from_bits(simd_lane(src, 32, i) as u32);
                let (result, extra) = bits16(value.to_f16(env));
                flags = flags.union(extra);
                simd_set_lane(&mut out, 16, base + i, u64::from(result));
                i += 1;
            }
            fpsr_insert(state, flags);
            state.set_vr(rd, out);
            return true;
        }
        _ => {}
    }

    // A binary64 element form always needs Q = 1 in the vector space.
    if vector && sz && !q {
        return false;
    }
    let lanes = if vector { simd_lanes(q, width) } else { 1 };
    let mut out = 0u128;
    let mut i = 0;
    while i < lanes {
        let element = simd_lane(src, width, i);
        let (bits, extra) = match op {
            Misc::Abs => {
                if sz {
                    (F64::from_bits(element).abs().to_bits(), FpFlags::empty())
                } else {
                    (
                        u64::from(F32::from_bits(element as u32).abs().to_bits()),
                        FpFlags::empty(),
                    )
                }
            }
            Misc::Neg => {
                if sz {
                    (F64::from_bits(element).neg().to_bits(), FpFlags::empty())
                } else {
                    (
                        u64::from(F32::from_bits(element as u32).neg().to_bits()),
                        FpFlags::empty(),
                    )
                }
            }
            Misc::Sqrt => {
                if sz {
                    bits64(F64::from_bits(element).sqrt(env))
                } else {
                    let (result, flags) = bits32(F32::from_bits(element as u32).sqrt(env));
                    (u64::from(result), flags)
                }
            }
            Misc::Recpx => frecpx_bits(element, sz, env),
            Misc::Cmp0(relation) => {
                if sz {
                    cmp_zero64(element, relation, env)
                } else {
                    let (result, flags) = cmp_zero32(element as u32, relation, env);
                    (u64::from(result), flags)
                }
            }
            Misc::Rint(id) => {
                let (mode, exact) = if id >= 5 {
                    rint_fpcr_mode(id, env)
                } else {
                    rint_mode(id)
                };
                if sz {
                    bits64(F64::from_bits(element).round_to_integral(mode, exact, env))
                } else {
                    let (result, flags) =
                        bits32(F32::from_bits(element as u32).round_to_integral(mode, exact, env));
                    (u64::from(result), flags)
                }
            }
            Misc::ToInt(id, unsigned) => {
                fp_to_int_bits(element, sz, to_int_mode(id), unsigned, env)
            }
            Misc::ToFp(unsigned) => int_to_fp_bits(element, width, sz, unsigned, env),
            Misc::Widen | Misc::Narrow | Misc::NarrowOdd | Misc::WidenHalf | Misc::NarrowHalf => {
                unreachable!()
            }
        };
        flags = flags.union(extra);
        simd_set_lane(&mut out, width, i, bits);
        i += 1;
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, if vector { out & simd_vec_mask(q) } else { out });
    true
}

/// FPToFixed: `value * 2^fbits` truncated toward zero and saturated to the destination width.
///
/// The scaling happens exactly in integer arithmetic on the unpacked significand, which keeps
/// the flags identical to the architecture: IOC for NaN, infinity or out of range, and IXC only
/// when an in-range truncation dropped fractional bits (a multiplication by 2^fbits would
/// report a spurious overflow instead).
fn fp_to_fixed_bits(
    bits: u64,
    format: Format,
    int_bits: u32,
    fbits: u32,
    unsigned: bool,
) -> (u64, FpFlags) {
    let sign = bits & format.sign_mask() != 0;
    let exp_field = ((bits >> format.frac_bits) & format.exp_mask()) as i32;
    let frac = bits & format.frac_mask();
    let mant_bits = format.sig_bits();
    let bias = format.bias();
    let min_exp = format.min_exp();
    let max_exp = format.exp_mask() as i32;
    if exp_field == max_exp {
        if frac != 0 {
            return (0, FpFlags::IOC);
        }
        return (saturate(sign, unsigned, int_bits), FpFlags::IOC);
    }
    let mantissa = if exp_field == 0 {
        frac
    } else {
        frac | (1u64 << (mant_bits - 1))
    };
    if mantissa == 0 {
        return (0, FpFlags::empty());
    }
    let exponent = if exp_field == 0 {
        min_exp
    } else {
        exp_field - bias
    };
    // exact scaled value = mantissa * 2^shift
    let shift = exponent + fbits as i32 - (mant_bits as i32 - 1);
    let mut flags = FpFlags::empty();
    let integer: u128;
    if shift >= 0 {
        if shift >= 64 {
            return (saturate(sign, unsigned, int_bits), FpFlags::IOC);
        }
        integer = u128::from(mantissa) << shift;
    } else {
        let drop = (-shift) as u32;
        if drop >= 64 {
            integer = 0;
            flags = flags.union(FpFlags::IXC);
        } else {
            integer = u128::from(mantissa >> drop);
            if mantissa & ((1u64 << drop) - 1) != 0 {
                flags = flags.union(FpFlags::IXC);
            }
        }
    }
    let signed_min: i128 = if int_bits == 64 {
        i64::MIN as i128
    } else if int_bits == 32 {
        i32::MIN as i128
    } else {
        i16::MIN as i128
    };
    let signed_max: i128 = if int_bits == 64 {
        i64::MAX as i128
    } else if int_bits == 32 {
        i32::MAX as i128
    } else {
        i16::MAX as i128
    };
    let unsigned_max: u128 = match int_bits {
        64 => u64::MAX as u128,
        32 => u32::MAX as u128,
        _ => u16::MAX as u128,
    };
    // Range check first, then apply the sign: the truncation is toward zero, so `integer` is
    // the integer part of the magnitude.
    let negative = sign && integer != 0;
    if unsigned {
        if negative || integer > unsigned_max {
            return (saturate(sign, true, int_bits), FpFlags::IOC);
        }
        return (integer as u64, flags);
    }
    let value: i128 = if sign {
        -(integer as i128)
    } else {
        integer as i128
    };
    if value < signed_min || value > signed_max {
        return (saturate(sign, false, int_bits), FpFlags::IOC);
    }
    (value as u64, flags)
}

fn saturate(sign: bool, unsigned: bool, int_bits: u32) -> u64 {
    if unsigned {
        if sign {
            0
        } else {
            match int_bits {
                64 => u64::MAX,
                32 => u64::from(u32::MAX),
                _ => u64::from(u16::MAX),
            }
        }
    } else if sign {
        match int_bits {
            64 => i64::MIN as u64,
            32 => u64::from(i32::MIN as u32),
            _ => u64::from(i16::MIN as u16),
        }
    } else {
        match int_bits {
            64 => i64::MAX as u64,
            32 => u64::from(i32::MAX as u32),
            _ => u64::from(i16::MAX as u16),
        }
    }
}

/// VCVT between floating point and fixed point: `0 Q U 01111 0 immh immb opcode 1 Rn Rd`.
fn fp_fixed_vcvt(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x0F80_0400) != 0x0F00_0400 {
        return false;
    }
    let opcode = (word >> 11) & 0x1f;
    if opcode != 0x1c && opcode != 0x1f {
        return false;
    }
    let imm = (word >> 16) & 0x7f;
    if imm == 0 {
        return false;
    }
    let (esize, fbits) = if imm >= 64 {
        (64u32, 128 - imm)
    } else if imm >= 32 {
        (32u32, 64 - imm)
    } else if imm >= 16 {
        (16u32, 32 - imm)
    } else {
        return false;
    };
    let scalar = word & (1 << 28) != 0;
    let q = word & (1 << 30) != 0;
    let unsigned = word & (1 << 29) != 0;
    // A 64-bit element vector is always .2d.
    if !scalar && esize == 64 && !q {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let src = state.vr(rn);
    let lanes = if scalar {
        1
    } else if esize == 64 {
        2
    } else if esize == 16 {
        if q { 8 } else { 4 }
    } else if q {
        4
    } else {
        2
    };
    let width = esize;
    let mut out = 0u128;
    let mut flags = FpFlags::empty();
    let mut i = 0;
    while i < lanes {
        let element = simd_lane(src, width, i);
        let (bits, extra) = match (opcode, esize) {
            (0x1c, 16) => {
                // SCVTF/UCVTF from a 16-bit integer to binary16: widened exactly, scaled by
                // the power of two and rounded once into binary16.
                let (half, extra) = int_to_half_fixed(element, 16, fbits, unsigned, env);
                (u64::from(half), extra)
            }
            (0x1c, 64) => {
                // SCVTF/UCVTF: convert the integer, then scale by 2^-fbits (exact).
                let (fp_bits, conv) = int_to_fp_bits(element, esize, true, unsigned, env);
                let scale = F64::from_bits(((1023 - u64::from(fbits)) & 0x7ff) << 52);
                let (scaled, mul) = bits64(F64::from_bits(fp_bits).mul(scale, env));
                (scaled, conv.union(mul))
            }
            (0x1c, _) => {
                let (fp_bits, conv) = int_to_fp_bits(element, esize, false, unsigned, env);
                let scale = F32::from_bits(((127 - fbits) & 0xff) << 23);
                let (scaled, mul) = bits32(F32::from_bits(fp_bits as u32).mul(scale, env));
                (u64::from(scaled), conv.union(mul))
            }
            (0x1f, 16) => {
                let (integer, extra) = fp16_to_fixed(element as u16, fbits, unsigned, env);
                (u64::from(integer), extra)
            }
            (0x1f, 64) => fp_to_fixed_bits(element, Format::F64, esize, fbits, unsigned),
            (0x1f, _) => fp_to_fixed_bits(element, Format::F32, esize, fbits, unsigned),
            _ => unreachable!(),
        };
        flags = flags.union(extra);
        simd_set_lane(&mut out, width, i, bits);
        i += 1;
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, if scalar { out } else { out & simd_vec_mask(q) });
    true
}

/// Conversion between floating point and fixed point in the *scalar* (GPR) space:
/// `sf 0 0 1 1110 0 sz 1 0000 0 opcode(20:16) imm6(15:10) Rn Rd`, where
/// `fbits = 64 - imm6` and the opcode is 00010/00011 (SCVTF/UCVTF) or 11000/11001
/// (FCVTZS/FCVTZU). These share the Advanced SIMD class with the vector forms but move an
/// integer operand through a general-purpose register; busybox's fractional sleep uses
/// `scvtf d0, w0, #2`.
fn fp_scalar_fixed(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x7F00_0000) != 0x1E00_0000 || (word & 0x0020_0000) != 0 {
        return false;
    }
    let sf = word & 0x8000_0000 != 0;
    let type_bits = (word >> 22) & 3;
    if type_bits == 2 {
        // Type 10 is not an allocated floating-point format.
        return false;
    }
    let half = type_bits == 3;
    let sz = type_bits == 1;
    let opcode = (word >> 16) & 0x1f;
    let imm = (word >> 10) & 0x3f;
    let fbits = 64 - imm;
    // A binary32 operand holds at most 32 fractional bits; binary16 at most 16.
    if !sz && !half && fbits > 32 {
        return false;
    }
    if half && (fbits == 0 || fbits > 16) {
        return false;
    }
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let int_bits = if sf { 64 } else { 32 };
    match opcode {
        0x02 | 0x03 => {
            // SCVTF/UCVTF: GPR -> FP register, then the exact 2^-fbits scaling.
            let unsigned = opcode == 0x03;
            if half {
                let (bits, flags) = int_to_half_fixed(state.xr(rn), int_bits, fbits, unsigned, env);
                fpsr_insert(state, flags);
                state.set_vr(rd, u128::from(bits));
                return true;
            }
            let (fp_bits, conv) = int_to_fp_bits(state.xr(rn), int_bits, sz, unsigned, env);
            let (scaled, mul) = if sz {
                let scale = F64::from_bits(((1023 - u64::from(fbits)) & 0x7ff) << 52);
                bits64(F64::from_bits(fp_bits).mul(scale, env))
            } else {
                let scale = F32::from_bits(((127 - fbits) & 0xff) << 23);
                let (value, extra) = bits32(F32::from_bits(fp_bits as u32).mul(scale, env));
                (u64::from(value), extra)
            };
            fpsr_insert(state, conv.union(mul));
            state.set_vr(rd, u128::from(scaled));
        }
        0x18 | 0x19 => {
            // FCVTZS/FCVTZU: FP register -> GPR, scaling and saturating.
            let unsigned = opcode == 0x19;
            let (bits, flags) = if half {
                let half_bits = simd_lane(state.vr(rn), 16, 0) as u16;
                let (wide, conv) = bits32(F16::from_bits(half_bits).to_f32(env));
                let (value, fixed) =
                    fp_to_fixed_bits(u64::from(wide), Format::F32, int_bits, fbits, unsigned);
                (value, conv.union(fixed))
            } else {
                let width = if sz { 64 } else { 32 };
                let value = simd_lane(state.vr(rn), width, 0);
                let format = if sz { Format::F64 } else { Format::F32 };
                fp_to_fixed_bits(value, format, int_bits, fbits, unsigned)
            };
            fpsr_insert(state, flags);
            wb(state, rd, bits, sf);
        }
        _ => return false,
    }
    true
}

// ---------------------------------------------------------------- binary16 (FEAT_FP16)

/// The binary16 three-same operation table.
///
/// The half-precision form keeps the low three bits of the single/double opcode field; the
/// top two bits (part of the opcode for .4s/.2d) are zero. The U and variant bits mean the same
/// thing, so the table is derived from fp3_op.
fn fp3_op16(u: bool, variant: bool, opcode: u32) -> Option<Fp3> {
    if opcode > 7 {
        return None;
    }
    fp3_op(u, variant, 0x18 + opcode)
}

fn bits16(result: (F16, FpFlags)) -> (u16, FpFlags) {
    (result.0.to_bits(), result.1)
}

fn cmp16(result: (bool, FpFlags)) -> (u16, FpFlags) {
    (if result.0 { u16::MAX } else { 0 }, result.1)
}

/// A signaling binary16 comparison: any NaN operand raises Invalid Operation for every
/// relation except the quiet FCMEQ.
fn sig_cmp16(a: F16, b: F16, relation: u8, env: FpEnv) -> (u16, FpFlags) {
    let (ordering, flags) = a.compare_signaling(b, env);
    (
        if relation_holds(ordering, relation) {
            u16::MAX
        } else {
            0
        },
        flags,
    )
}

const F16_TWO: F16 = F16::from_bits(0x4000);

pub(crate) fn fmulx16(a: F16, b: F16, env: FpEnv) -> (F16, FpFlags) {
    // As for binary32/64, the FPCR.FZ16 input flush runs before the zero-times-infinity test.
    let mut flags = FpFlags::empty();
    let a = crate::flush_fp16(a, env.fz16, &mut flags);
    let b = crate::flush_fp16(b, env.fz16, &mut flags);
    if (a.is_inf() && b.is_zero()) || (a.is_zero() && b.is_inf()) {
        // The zero-times-infinity special case fixes the magnitude at 2.0 but keeps the
        // ordinary product sign, i.e. the exclusive-or of the operand signs.
        let sign = (a.0 ^ b.0) & 0x8000;
        (F16::from_bits(F16_TWO.0 | sign), flags)
    } else {
        let (result, extra) = a.mul(b, env);
        (result, flags.union(extra))
    }
}

/// One binary16 element of a three-same operation.
fn fp3_lane16(op: Fp3, a: u16, b: u16, d: u16, env: FpEnv) -> (u16, FpFlags) {
    let fa = F16::from_bits(a);
    let fb = F16::from_bits(b);
    let fd = F16::from_bits(d);
    use Fp3::*;
    match op {
        Add => bits16(fa.add(fb, env)),
        Sub => bits16(fa.sub(fb, env)),
        Mul => bits16(fa.mul(fb, env)),
        Mulx => bits16(fmulx16(fa, fb, env)),
        Div => bits16(fa.div(fb, env)),
        Max => bits16(fa.max(fb, env)),
        Min => bits16(fa.min(fb, env)),
        MaxNm => bits16(fa.maxnum(fb, env)),
        MinNm => bits16(fa.minnum(fb, env)),
        Fmla => bits16(fma16(fa, fb, fd, false, env)),
        Fmls => bits16(fma16(fa, fb, fd, true, env)),
        Recps => bits16(frecps16(fa, fb, env)),
        Rsqrts => bits16(frsqrts16(fa, fb, env)),
        Abd => {
            let (diff, flags) = fa.sub(fb, env);
            (diff.abs().to_bits(), flags)
        }
        CmEq => cmp16(fa.compare_eq(fb, env)),
        CmGe => sig_cmp16(fa, fb, 3, env),
        CmGt => sig_cmp16(fa, fb, 4, env),
        AcGe => sig_cmp16(fa.abs(), fb.abs(), 3, env),
        AcGt => sig_cmp16(fa.abs(), fb.abs(), 4, env),
        Addp => unreachable!("pairwise add is executed by the caller"),
    }
}

/// The sign of an exact zero produced by a fused multiply-add of a zero product and a zero
/// addend. Same-signed zeros keep their sign; opposite-signed zeros are -0 only when rounding
/// toward -infinity, which the softfloat addend rule already does for plain addition.
fn fma_zero_sign(product_negative: bool, addend_negative: bool, env: FpEnv) -> bool {
    if product_negative == addend_negative {
        product_negative
    } else {
        env.rm == RoundingMode::TowardNegative
    }
}

pub(crate) fn fma16(a: F16, b: F16, c: F16, negate_product: bool, env: FpEnv) -> (F16, FpFlags) {
    // The exact-zero sign rule only applies when the product really is zero: a zero
    // multiplicand times an infinity or NaN makes a NaN, and letting the shortcut swallow
    // that case lost the propagated NaN (the binary16 FCMLA NaN corner).
    let product_is_zero = (a.is_zero() && b.is_finite()) || (b.is_zero() && a.is_finite());
    if product_is_zero && c.is_zero() {
        let product_negative = (a.is_sign_negative() ^ b.is_sign_negative()) ^ negate_product;
        let sign = fma_zero_sign(product_negative, c.is_sign_negative(), env);
        return (
            F16::from_bits(if sign { 0x8000 } else { 0 }),
            FpFlags::empty(),
        );
    }
    if negate_product {
        a.neg().fma(b, c, env)
    } else {
        a.fma(b, c, env)
    }
}

fn fp_ternary16(op: FpTernaryOp, a: F16, b: F16, c: F16, env: FpEnv) -> (F16, FpFlags) {
    match op {
        FpTernaryOp::Madd => fma16(a, b, c, false, env),
        FpTernaryOp::Msub => fma16(a, b, c, true, env),
        FpTernaryOp::Nmadd => fma16(a, b, c.neg(), true, env),
        FpTernaryOp::Nmsub => fma16(a, b, c.neg(), false, env),
    }
}

/// Advanced SIMD three-same floating point in binary16 (.4h/.8h and the scalar forms).
///
/// The half encoding moves the fixed one at bit 21 into bit 22 and clears bit 21; the operation
/// keeps the low three opcode bits at 13:11. Everything else (Q, U, the variant at bit 23 and
/// the register fields) is in the same place as the single/double form.
fn fp16_three_same(state: &mut CpuState, word: u32) -> bool {
    // Bits 15:14 are the fixed top of the three-bit half opcode; they also keep the by-element
    // and dot-product groups (whose low opcode bits collide) out of this class.
    let vector = (word & 0x9F60_C400) == 0x0E40_0400;
    let scalar = (word & 0xDF60_C400) == 0x5E40_0400;
    if !vector && !scalar {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let variant = word & (1 << 23) != 0;
    let Some(op) = fp3_op16(u, variant, (word >> 11) & 7) else {
        return false;
    };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let a = state.vr(rn);
    let b = state.vr(rm);
    let d = state.vr(rd);
    let mut flags = FpFlags::empty();
    let mut out = 0u128;

    if scalar {
        if !matches!(
            op,
            Fp3::Abd
                | Fp3::AcGe
                | Fp3::AcGt
                | Fp3::Mulx
                | Fp3::Recps
                | Fp3::Rsqrts
                | Fp3::CmEq
                | Fp3::CmGe
                | Fp3::CmGt
        ) {
            return false;
        }
        let x = simd_lane(a, 16, 0) as u16;
        let y = simd_lane(b, 16, 0) as u16;
        let z = simd_lane(d, 16, 0) as u16;
        let (bits, extra) = fp3_lane16(op, x, y, z, env);
        flags = extra;
        simd_set_lane(&mut out, 16, 0, u64::from(bits));
        fpsr_insert(state, flags);
        state.set_vr(rd, out);
        return true;
    }

    let lanes = if q { 8 } else { 4 };
    if op == Fp3::Addp {
        let half = lanes / 2;
        let mut i = 0;
        while i < lanes {
            let src = if i < half { a } else { b };
            let base = (i % half) * 2;
            let x = simd_lane(src, 16, base) as u16;
            let y = simd_lane(src, 16, base + 1) as u16;
            let (bits, extra) = fp3_lane16(Fp3::Add, x, y, 0, env);
            flags = flags.union(extra);
            simd_set_lane(&mut out, 16, i, u64::from(bits));
            i += 1;
        }
    } else {
        let mut i = 0;
        while i < lanes {
            let x = simd_lane(a, 16, i) as u16;
            let y = simd_lane(b, 16, i) as u16;
            let z = simd_lane(d, 16, i) as u16;
            let (bits, extra) = fp3_lane16(op, x, y, z, env);
            flags = flags.union(extra);
            simd_set_lane(&mut out, 16, i, u64::from(bits));
            i += 1;
        }
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

/// A binary16 quiet comparison against +0.0 (FCMEQ #0 is quiet, the ordering forms signaling).
fn cmp_zero16(bits: u16, relation: u8, env: FpEnv) -> (u16, FpFlags) {
    let value = F16::from_bits(bits);
    if relation == 2 {
        return cmp16(value.compare_eq(F16::from_bits(0), env));
    }
    sig_cmp16(value, F16::from_bits(0), relation, env)
}

/// The half-precision two-register miscellaneous operation key.
///
/// The half family is 0 Q U 01110 1 1 1 1 0 0 0 s opcode 10 Rn Rd with the element size fixed
/// at binary16. The operation is the pair (bit 23, bit 16) plus the five-bit opcode in 15:11;
/// folding them into one key keeps the table readable.
fn misc16_op(key: u32, u: bool) -> Option<Misc> {
    Some(match key {
        0x5f => {
            if u {
                Misc::Neg
            } else {
                Misc::Abs
            }
        }
        0x7f => Misc::Sqrt,
        0x31 => Misc::Rint(if u { 4 } else { 0 }),
        0x71 => {
            if u {
                return None;
            }
            Misc::Rint(1)
        }
        0x33 => Misc::Rint(if u { 5 } else { 2 }),
        0x73 => Misc::Rint(if u { 6 } else { 3 }),
        0x59 => Misc::Cmp0(if u { 3 } else { 4 }),
        0x5b => Misc::Cmp0(if u { 5 } else { 2 }),
        0x5d => {
            if u {
                return None;
            }
            Misc::Cmp0(6)
        }
        0x35 => Misc::ToInt(0, u),
        0x75 => Misc::ToInt(1, u),
        0x37 => Misc::ToInt(2, u),
        0x77 => Misc::ToInt(3, u),
        0x39 => Misc::ToInt(4, u),
        0x3b => Misc::ToFp(u),
        _ => return None,
    })
}

/// Advanced SIMD two-register miscellaneous floating point in binary16.
///
/// The vector class (.4h/.8h) and the scalar half class share the operation key and the
/// lane semantics; the scalar class only has one lane and writes the 16-bit result into the
/// low half of the destination register.
fn fp16_two_reg_misc(state: &mut CpuState, word: u32) -> bool {
    let vector = (word & 0x9F7E_0400) == 0x0E78_0000;
    let scalar = (word & 0xDF7E_0400) == 0x5E78_0000;
    if !vector && !scalar {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let u = word & (1 << 29) != 0;
    let key = (((word >> 23) & 1) << 6) | (((word >> 16) & 1) << 5) | ((word >> 11) & 0x1f);
    let Some(op) = misc16_op(key, u) else {
        return false;
    };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let src = state.vr(rn);
    let lanes = if scalar {
        1
    } else if q {
        8
    } else {
        4
    };
    let mut out = 0u128;
    let mut flags = FpFlags::empty();
    let mut i = 0;
    while i < lanes {
        let element = simd_lane(src, 16, i) as u16;
        let (bits, extra) = match op {
            Misc::Abs => (F16::from_bits(element).abs().to_bits(), FpFlags::empty()),
            Misc::Neg => (F16::from_bits(element).neg().to_bits(), FpFlags::empty()),
            Misc::Sqrt => bits16(F16::from_bits(element).sqrt(env)),
            Misc::Rint(id) => {
                let (mode, exact) = if id >= 5 {
                    rint_fpcr_mode(id, env)
                } else {
                    rint_mode(id)
                };
                bits16(F16::from_bits(element).round_to_integral(mode, exact, env))
            }
            Misc::Cmp0(relation) => cmp_zero16(element, relation, env),
            Misc::ToInt(id, unsigned) => {
                let value = F16::from_bits(element);
                if unsigned {
                    let (v, f) = value.to_u16(to_int_mode(id), env);
                    (v, f)
                } else {
                    let (v, f) = value.to_i16(to_int_mode(id), env);
                    (v as u16, f)
                }
            }
            Misc::ToFp(unsigned) => {
                let (result, extra) = if unsigned {
                    F16::from_u32(u32::from(element), env)
                } else {
                    F16::from_i32(i32::from(element as i16), env)
                };
                bits16((result, extra))
            }
            Misc::Recpx
            | Misc::Widen
            | Misc::Narrow
            | Misc::NarrowOdd
            | Misc::WidenHalf
            | Misc::NarrowHalf => unreachable!(),
        };
        flags = flags.union(extra);
        simd_set_lane(&mut out, 16, i, u64::from(bits));
        i += 1;
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, if vector { out & simd_vec_mask(q) } else { out });
    true
}

/// Integer to binary16 with a fixed-point scale: round(value * 2^-fbits) in one rounding.
///
/// The integer is first converted to binary64 with round-to-odd, which keeps the sticky bits
/// the final rounding needs, then scaled by the exact power of two and rounded into binary16.
fn int_to_half_fixed(
    bits: u64,
    int_bits: u32,
    fbits: u32,
    unsigned: bool,
    env: FpEnv,
) -> (u16, FpFlags) {
    let odd = FpEnv {
        rm: RoundingMode::Odd,
        ..env
    };
    let signed = match int_bits {
        64 => bits as i64,
        32 => i64::from(bits as u32 as i32),
        _ => i64::from(bits as u16 as i16),
    };
    let (wide, f1) = if unsigned {
        let magnitude = match int_bits {
            64 => bits,
            32 => u64::from(bits as u32),
            _ => u64::from(bits as u16),
        };
        F64::from_u64(magnitude, odd)
    } else {
        F64::from_i64(signed, odd)
    };
    let scale = F64::from_bits(((1023 - u64::from(fbits)) & 0x7ff) << 52);
    let (scaled, f2) = wide.mul(scale, env);
    let (half, f3) = scaled.to_f16(env);
    (half.to_bits(), f1.union(f2).union(f3))
}

/// FCVTZS/FCVTZU from binary16 to a 16-bit integer: widen exactly to binary32 and reuse the
/// generic fixed-point converter.
fn fp16_to_fixed(bits: u16, fbits: u32, unsigned: bool, env: FpEnv) -> (u16, FpFlags) {
    let (wide, f1) = bits32(F16::from_bits(bits).to_f32(env));
    let (value, f2) = fp_to_fixed_bits(u64::from(wide), Format::F32, 16, fbits, unsigned);
    (value as u16, f1.union(f2))
}

/// The scalar binary16 forms, which arrive as Op::Simd because the decoder hands the whole
/// H-typed scalar space to the interpreter: arithmetic, the fused family, compares, the
/// precision conversions, FMOV and FCMP.
fn fp16_scalar(state: &mut CpuState, word: u32) -> bool {
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let key = word & 0xFFFF_FC00;

    // FMOV (scalar, immediate): h0, #imm.
    if (word & 0xFFE0_1FE0) == 0x1EE0_1000 {
        let imm8 = ((word >> 13) & 0xff) as u8;
        let bits = fp_expand_imm_size(imm8, rox_a64::SveSize::H);
        state.set_vr(rd, u128::from(bits));
        return true;
    }
    // FMOV between the H scalar register and a GPR, and the H register move.
    match key {
        0x1EE0_4000 => {
            let bits = simd_lane(state.vr(rn), 16, 0);
            state.set_vr(rd, u128::from(bits));
            return true;
        }
        0x1EE7_0000 | 0x9EE7_0000 => {
            let bits = state.xr(rn) & 0xffff;
            state.set_vr(rd, u128::from(bits));
            return true;
        }
        0x1EE6_0000 | 0x9EE6_0000 => {
            let bits = simd_lane(state.vr(rn), 16, 0);
            if rd != 31 {
                if word & 0x8000_0000 != 0 {
                    state.set_xr(rd, bits);
                } else {
                    state.set_wr(rd, bits as u32);
                }
            }
            return true;
        }
        _ => {}
    }

    // Scalar two-source arithmetic: fadd/fsub/fmul/fdiv/fmax/fmin/fmaxnm/fminnm.
    //
    // The opcode is `00011110 type 1 Rm opcode(15:12) 10 Rn Rd`, so the Rm field (20:16) is
    // part of the operand list and must be masked out of the key: the earlier key kept it and
    // only matched the Rm == 2 spelling (`fminnm h10, h1, h1` fell through to SIGILL).
    let binary = match word & 0xFFE0_FC00 {
        0x1EE0_0800 => Some(Fp3::Mul),
        0x1EE0_1800 => Some(Fp3::Div),
        0x1EE0_2800 => Some(Fp3::Add),
        0x1EE0_3800 => Some(Fp3::Sub),
        0x1EE0_4800 => Some(Fp3::Max),
        0x1EE0_5800 => Some(Fp3::Min),
        0x1EE0_6800 => Some(Fp3::MaxNm),
        0x1EE0_7800 => Some(Fp3::MinNm),
        _ => None,
    };
    if let Some(op) = binary {
        let x = simd_lane(state.vr(rn), 16, 0) as u16;
        let y = simd_lane(state.vr(rm), 16, 0) as u16;
        let (bits, flags) = fp3_lane16(op, x, y, 0, env);
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(bits));
        return true;
    }

    // Scalar fused multiply-add: fmadd/fmsub/fnmadd/fnmsub h0, h1, h2, h3.
    if (word & 0x5FC0_0000) == 0x1FC0_0000 {
        let negate = word & (1 << 21) != 0;
        let sub = word & (1 << 15) != 0;
        let op = match (negate, sub) {
            (false, false) => FpTernaryOp::Madd,
            (false, true) => FpTernaryOp::Msub,
            (true, false) => FpTernaryOp::Nmadd,
            (true, true) => FpTernaryOp::Nmsub,
        };
        let ra = ((word >> 10) & 0x1f) as Reg;
        let a = F16::from_bits(simd_lane(state.vr(rn), 16, 0) as u16);
        let b = F16::from_bits(simd_lane(state.vr(rm), 16, 0) as u16);
        let c = F16::from_bits(simd_lane(state.vr(ra), 16, 0) as u16);
        let (result, flags) = fp_ternary16(op, a, b, c, env);
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(result.to_bits()));
        return true;
    }

    // Scalar unary and rounding forms.
    let unary = match key {
        0x1EE0_C000 => Some(0u8),
        0x1EE1_4000 => Some(1),
        0x1EE1_C000 => Some(2),
        0x1EE4_4000 => Some(3),
        0x1EE4_C000 => Some(4),
        0x1EE5_4000 => Some(5),
        0x1EE5_C000 => Some(6),
        0x1EE6_4000 => Some(7),
        0x1EE7_4000 => Some(8),
        0x1EE7_C000 => Some(9),
        _ => None,
    };
    if let Some(kind) = unary {
        let value = F16::from_bits(simd_lane(state.vr(rn), 16, 0) as u16);
        let (result, flags) = match kind {
            0 => (value.abs(), FpFlags::empty()),
            1 => (value.neg(), FpFlags::empty()),
            2 => value.sqrt(env),
            3 => value.frintn(env),
            4 => value.frintp(env),
            5 => value.frintm(env),
            6 => value.frintz(env),
            7 => value.frinta(env),
            // FRINTX reports Inexact; FRINTI rounds with FPCR.RMode but does not.
            8 => value.round_to_integral(IntRound::from(env.rm), true, env),
            _ => value.round_to_integral(IntRound::from(env.rm), false, env),
        };
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(result.to_bits()));
        return true;
    }

    // Scalar FCMP/FCMPE against a register or against +0.0. The register form carries Rm in
    // 20:16, so that field is masked out too.
    let compare_key = word & 0xFFE0_FC18;
    let compare = match compare_key {
        0x1EE0_2000 => Some((false, false)),
        0x1EE0_2010 => Some((false, true)),
        0x1EE0_2008 => Some((true, false)),
        0x1EE0_2018 => Some((true, true)),
        _ => None,
    };
    if let Some((zero, signal)) = compare {
        let a = F16::from_bits(simd_lane(state.vr(rn), 16, 0) as u16);
        let b = if zero {
            F16::from_bits(0)
        } else {
            F16::from_bits(simd_lane(state.vr(rm), 16, 0) as u16)
        };
        let (ordering, flags) = if signal {
            a.compare_signaling(b, env)
        } else {
            a.compare(b, env)
        };
        fpsr_insert(state, flags);
        let (n, z, c, v) = match ordering {
            None => (false, false, true, true),
            Some(Ordering::Less) => (true, false, false, false),
            Some(Ordering::Equal) => (false, true, true, false),
            Some(Ordering::Greater) => (false, false, true, false),
        };
        state.set_nzcv(Nzcv::from_flags(n, z, c, v));
        return true;
    }

    // Scalar compare against +0.0 (register destination).
    let zero_compare = match key {
        0x5EF8_C800 => Some(4u8),
        0x7EF8_C800 => Some(3),
        0x5EF8_D800 => Some(2),
        0x7EF8_D800 => Some(5),
        0x5EF8_E800 => Some(6),
        _ => None,
    };
    if let Some(relation) = zero_compare {
        let element = simd_lane(state.vr(rn), 16, 0) as u16;
        let (bits, flags) = cmp_zero16(element, relation, env);
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(bits));
        return true;
    }

    // Scalar register compares (the two-register form of the same relations).
    let register_compare = match word & 0xFFE0_FC00 {
        0x5E40_2400 => Some(Fp3::CmEq),
        0x7E40_2400 => Some(Fp3::CmGe),
        0x7EC0_2400 => Some(Fp3::CmGt),
        0x7E40_2C00 => Some(Fp3::AcGe),
        0x7EC0_2C00 => Some(Fp3::AcGt),
        _ => None,
    };
    if let Some(op) = register_compare {
        let x = simd_lane(state.vr(rn), 16, 0) as u16;
        let y = simd_lane(state.vr(rm), 16, 0) as u16;
        let (bits, flags) = fp3_lane16(op, x, y, 0, env);
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(bits));
        return true;
    }

    // Scalar FADDP h0, v1.2h.
    if key == 0x5E30_D800 {
        let src = state.vr(rn);
        let x = simd_lane(src, 16, 0) as u16;
        let y = simd_lane(src, 16, 1) as u16;
        let (bits, flags) = fp3_lane16(Fp3::Add, x, y, 0, env);
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(bits));
        return true;
    }

    // Scalar integer <-> binary16 conversions. These share the scalar conversion group
    // (`sf 0 0 1 1110 0 11 ...`); the raw-word SIMD path owns the H-typed scalar space, so the
    // decoder never turns them into structured IntToFp/FpToInt operations.
    if (word & 0x7FFE_FC00) == 0x1EE2_0000 {
        // SCVTF/UCVTF <Hd>, <Wn|Xn>. Bit 16 selects unsigned, bit 31 the 64-bit source.
        let unsigned = word & (1 << 16) != 0;
        let is_64 = word & 0x8000_0000 != 0;
        let (result, flags) = if is_64 {
            if unsigned {
                F16::from_u64(state.xr(rn), env)
            } else {
                F16::from_i64(state.xr(rn) as i64, env)
            }
        } else if unsigned {
            F16::from_u32(state.xr(rn) as u32, env)
        } else {
            F16::from_i32(state.xr(rn) as u32 as i32, env)
        };
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(result.to_bits()));
        return true;
    }
    if (word & 0x7FE0_FC00) == 0x1EE0_0000 {
        // FCVT<N|P|M|Z|A><S|U> <Wd|Xd>, <Hn>. Bits 20:19 select the rounding direction and
        // bits 18:16 the signedness; the ties-away forms live in the rmode == 00 space.
        let sf = word & 0x8000_0000 != 0;
        let encoded = (word >> 16) & 0x1f;
        let rmode = encoded >> 3;
        let opcode = encoded & 7;
        let (round, unsigned) = match (rmode, opcode) {
            (0, 0) => (IntRound::NearestEven, false),
            (0, 1) => (IntRound::NearestEven, true),
            (0, 4) => (IntRound::Away, false),
            (0, 5) => (IntRound::Away, true),
            (1, 0) => (IntRound::TowardPositive, false),
            (1, 1) => (IntRound::TowardPositive, true),
            (2, 0) => (IntRound::TowardNegative, false),
            (2, 1) => (IntRound::TowardNegative, true),
            (3, 0) => (IntRound::TowardZero, false),
            (3, 1) => (IntRound::TowardZero, true),
            _ => return false,
        };
        let value = F16::from_bits(simd_lane(state.vr(rn), 16, 0) as u16);
        let (result, flags) = if sf {
            if unsigned {
                value.to_u64(round, env)
            } else {
                let (result, flags) = value.to_i64(round, env);
                (result as u64, flags)
            }
        } else if unsigned {
            let (result, flags) = value.to_u32(round, env);
            (u64::from(result), flags)
        } else {
            let (result, flags) = value.to_i32(round, env);
            (u64::from(result as u32), flags)
        };
        fpsr_insert(state, flags);
        if rd != 31 {
            if sf {
                state.set_xr(rd, result);
            } else {
                state.set_wr(rd, result as u32);
            }
        }
        return true;
    }

    // Scalar binary16 <-> binary32/binary64 conversions.
    match key {
        0x1E23_C000 => {
            let (result, flags) = F32::from_bits(simd_lane(state.vr(rn), 32, 0) as u32).to_f16(env);
            fpsr_insert(state, flags);
            state.set_vr(rd, u128::from(result.to_bits()));
            return true;
        }
        0x1E63_C000 => {
            let (result, flags) = F64::from_bits(simd_lane(state.vr(rn), 64, 0)).to_f16(env);
            fpsr_insert(state, flags);
            state.set_vr(rd, u128::from(result.to_bits()));
            return true;
        }
        0x1EE2_4000 => {
            let (result, flags) = F16::from_bits(simd_lane(state.vr(rn), 16, 0) as u16).to_f32(env);
            fpsr_insert(state, flags);
            state.set_vr(rd, u128::from(result.to_bits()));
            return true;
        }
        0x1EE2_C000 => {
            let (result, flags) = F16::from_bits(simd_lane(state.vr(rn), 16, 0) as u16).to_f64(env);
            fpsr_insert(state, flags);
            state.set_vr(rd, u128::from(result.to_bits()));
            return true;
        }
        _ => {}
    }

    false
}

/// FMLAL/FMLSL/FMLAL2/FMLSL2: widening half-precision multiply-accumulate into binary32.
///
/// The vector form reads four (or two) consecutive half lanes of both sources; the 2 variants
/// read the upper half of each source. The multiply-add rounds once in binary32, after the
/// halves have been widened exactly.
fn fp16_fmlal(state: &mut CpuState, word: u32) -> bool {
    let key = word & 0x9F20_FC00;
    // The low-half opcode pairs with U = 0 and the high-half opcode with U = 1; the U bit is
    // part of the three-same FP opcode field otherwise, so it must be checked here.
    let u = word & (1 << 29) != 0;
    let vector = (key == 0x0E20_EC00 && !u) || (key == 0x0E20_CC00 && u);
    // By element: 0 Q U 01111 0 0 L M Rm 0 H 0 0 0 opcode. The index is spread over bits
    // 21, 20 and 11.
    // By element: bits 13:12 and 10 are zero and bit 5 is set; bit 15 tracks the 2 variant
    // (bit 29), which keeps the integer by-element MUL/SQDMULH family out of this group.
    let indexed =
        (word & 0x9FC0_3420) == 0x0F80_0020 && (word & (1 << 15) != 0) == (word & (1 << 29) != 0);
    if !vector && !indexed {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let high = word & (1 << 29) != 0;
    let rn = ((word >> 5) & 0x1f) as Reg;
    // The by-element form has a four-bit Rm field at 19:16; the vector form uses 20:16.
    let rm = if indexed {
        ((word >> 16) & 0xf) as Reg
    } else {
        ((word >> 16) & 0x1f) as Reg
    };
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let a = state.vr(rn);
    let b = state.vr(rm);
    let d = state.vr(rd);
    let lanes = if q { 4 } else { 2 };
    let base = if high { lanes } else { 0 };
    let sub = if vector {
        word & (1 << 23) != 0
    } else {
        word & (1 << 14) != 0
    };
    let index = if indexed {
        (((word >> 11) & 1) << 2) | (((word >> 21) & 1) << 1) | ((word >> 20) & 1)
    } else {
        0
    };
    let mut out = d;
    let mut flags = FpFlags::empty();
    let mut i = 0;
    while i < lanes {
        let (x, f1) = bits32(F32::from_f16(
            F16::from_bits(simd_lane(a, 16, base + i) as u16),
            env,
        ));
        let source = if indexed {
            simd_lane(b, 16, index)
        } else {
            simd_lane(b, 16, base + i)
        };
        let (y, f2) = bits32(F32::from_f16(F16::from_bits(source as u16), env));
        let acc = F32::from_bits(simd_lane(d, 32, i) as u32);
        let x = F32::from_bits(x);
        let y = F32::from_bits(y);
        let (result, f3) = if (x.is_zero() || y.is_zero()) && acc.is_zero() {
            let product_negative = (x.is_sign_negative() ^ y.is_sign_negative()) ^ sub;
            let sign = fma_zero_sign(product_negative, acc.is_sign_negative(), env);
            (
                F32::from_bits(if sign { 0x8000_0000 } else { 0 }),
                FpFlags::empty(),
            )
        } else if sub {
            x.neg().fma(y, acc, env)
        } else {
            x.fma(y, acc, env)
        };
        flags = flags.union(f1).union(f2).union(f3);
        simd_set_lane(&mut out, 32, i, u64::from(result.to_bits()));
        i += 1;
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

/// SMMLA/UMMLA/USMMLA: signed, unsigned and unsigned-by-signed 8-bit matrix multiply and
/// accumulate into 32-bit elements.
///
/// Each source is one 128-bit segment: the first is a row-major 2x8 matrix (two rows of eight
/// bytes) and the second a column-major 8x2 matrix (two columns of eight bytes). The 2x2
/// result accumulates into Vd.4S in row-major order.
fn simd_matmul(state: &mut CpuState, word: u32) -> bool {
    let key = word & 0x9FE0_FC00;
    if key != 0x0E80_A400 && key != 0x0E80_AC00 {
        return false;
    }
    let first_unsigned = word & (1 << 29) != 0 || word & (1 << 11) != 0;
    let second_unsigned = word & (1 << 29) != 0;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let a = state.vr(rn);
    let b = state.vr(rm);
    let mut out = state.vr(rd);
    let mut row = 0;
    while row < 2 {
        let mut column = 0;
        while column < 2 {
            let mut sum = 0i64;
            let mut k = 0;
            while k < 8 {
                let x = simd_lane(a, 8, row * 8 + k) as u8;
                let y = simd_lane(b, 8, column * 8 + k) as u8;
                let x = if first_unsigned {
                    i64::from(x)
                } else {
                    i64::from(x as i8)
                };
                let y = if second_unsigned {
                    i64::from(y)
                } else {
                    i64::from(y as i8)
                };
                sum += x * y;
                k += 1;
            }
            let index = row * 2 + column;
            let acc = simd_lane(out, 32, index) as u32 as i32;
            simd_set_lane(
                &mut out,
                32,
                index,
                u64::from(acc.wrapping_add(sum as i32) as u32),
            );
            column += 1;
        }
        row += 1;
    }
    state.set_vr(rd, out);
    true
}

/// The Advanced SIMD floating-point dispatcher, called from `exec_simd` before the integer
/// NEON decoders.
/// Floating-point vector x indexed element: FMLA/FMLS/FMUL with a broadcast lane.
///
/// 0 Q U 01111 sz L M Rm opcode N 0 Rn Rd. Bit 10 is clear, which separates this group from
/// the shift-by-immediate group; sz is 00 for binary16, 10 for binary32 and 11 for binary64.
/// The index is three bits for binary16 (N:L:M), two for binary32 (N:L) and one for binary64
/// (N). Only U == 0 is allocated.
fn fp_by_element(state: &mut CpuState, word: u32) -> bool {
    let scalar = word & (1 << 28) != 0;
    // The vector form is 0 Q U 01111, so bit 28 is clear; the scalar form is 0 1 U 11110,
    // whose bit 30 is set. Both bits have to be checked: the old masks let the scalar
    // FMADD/FMSUB three-source encodings (0x1F...) fall into this handler, and also let the
    // scalar space collide with the vector space.
    let (mask, value) = if scalar {
        (0xDF00_0400u32, 0x5F00_0000u32)
    } else {
        (0x1F00_0400u32, 0x0F00_0000u32)
    };
    if word & mask != value {
        return false;
    }
    let u = word & (1 << 29) != 0;
    let op = match (word >> 12) & 0xf {
        0x1 => Fp3::Fmla,
        0x5 => Fp3::Fmls,
        0x9 => {
            // U selects FMULX, the refinement multiply; the plain FMUL by element has U == 0.
            if u { Fp3::Mulx } else { Fp3::Mul }
        }
        _ => return false,
    };
    if u && !matches!(op, Fp3::Mulx) {
        return false;
    }
    let sz = (word >> 22) & 3;
    let l = (word >> 21) & 1;
    let m = (word >> 20) & 1;
    let n = (word >> 11) & 1;
    let (index, rm) = match sz {
        0 => (n * 4 + l * 2 + m, ((word >> 16) & 0xf) as Reg),
        2 => (n * 2 + l, ((word >> 16) & 0x1f) as Reg),
        3 => (n, ((word >> 16) & 0x1f) as Reg),
        _ => return false,
    };
    let width = match sz {
        0 => 16u32,
        2 => 32,
        _ => 64,
    };
    if index >= 128 / width {
        return false;
    }
    let q = word & (1 << 30) != 0;
    if !scalar && sz == 3 && !q {
        return false;
    }
    let lanes = if scalar { 1 } else { simd_lanes(q, width) };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let lane = simd_lane(state.vr(rm), width, index);
    let source = state.vr(rn);
    let mut out = state.vr(rd);
    let mut flags = FpFlags::empty();
    let mut i = 0;
    while i < lanes {
        let x = simd_lane(source, width, i);
        let d = simd_lane(out, width, i);
        let (bits, extra) = match width {
            16 => {
                let (bits, extra) = fp3_lane16(op, x as u16, lane as u16, d as u16, env);
                (u64::from(bits), extra)
            }
            32 => {
                let (bits, extra) = fp3_lane32(op, x as u32, lane as u32, d as u32, env);
                (u64::from(bits), extra)
            }
            _ => fp3_lane64(op, x, lane, d, env),
        };
        flags = flags.union(extra);
        simd_set_lane(&mut out, width, i, bits);
        i += 1;
    }
    fpsr_insert(state, flags);
    let keep = if scalar {
        u128::from(simd_elem_mask(width))
    } else {
        simd_vec_mask(q)
    };
    state.set_vr(rd, out & keep);
    true
}

/// Floating-point across lanes: FMAXNMV/FMINNMV and FMAXV/FMINV.
///
/// 0 Q U 01110 size 11000 opcode 10 Rn Rd, where U selects the element size (0 = binary16,
/// 1 = binary32) and bit 23 selects the minimum. Opcodes 01100 and 01111 are the number and
/// propagating forms.
fn fp_across_lanes(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x0F3E_0C00) != 0x0E30_0800 {
        return false;
    }
    let opcode = (word >> 12) & 0x1f;
    if !matches!(opcode, 0x0c | 0x0f) {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let half = word & (1 << 29) == 0;
    let minimum = word & (1 << 23) != 0;
    let width = if half { 16u32 } else { 32 };
    let lanes = simd_lanes(q, width);
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let source = state.vr(rn);
    let op = match (opcode == 0x0f, minimum) {
        (false, false) => Fp3::MaxNm,
        (false, true) => Fp3::MinNm,
        (true, false) => Fp3::Max,
        (true, true) => Fp3::Min,
    };
    // The architecture's Reduce() is a balanced binary tree over adjacent element pairs, not a
    // left-to-right fold. The distinction is observable through NaN propagation: a quiet NaN
    // met early survives a later signalling NaN only when the two meet at the same tree node,
    // so a sequential accumulator selects a different payload from the one qemu and hardware
    // produce. qemu's do_reduction_op mirrors Reduce() for exactly this reason.
    let mut values = [0u64; 8];
    let lane_count = lanes as usize;
    for (index, slot) in values.iter_mut().enumerate().take(lane_count) {
        *slot = simd_lane(source, width, index as u32);
    }
    let mut count = lane_count;
    let mut flags = FpFlags::empty();
    while count > 1 {
        let mut pair = 0;
        while pair < count / 2 {
            let lo = values[pair * 2];
            let hi = values[pair * 2 + 1];
            let (bits, extra) = match width {
                16 => {
                    let (bits, extra) = fp3_lane16(op, lo as u16, hi as u16, 0, env);
                    (u64::from(bits), extra)
                }
                _ => {
                    let (bits, extra) = fp3_lane32(op, lo as u32, hi as u32, 0, env);
                    (u64::from(bits), extra)
                }
            };
            flags = flags.union(extra);
            values[pair] = bits;
            pair += 1;
        }
        count /= 2;
    }
    fpsr_insert(state, flags);
    let mut out = 0u128;
    simd_set_lane(&mut out, width, 0, values[0]);
    state.set_vr(rd, out);
    true
}

/// The complex-pair index of an FCMLA by-element encoding.
fn fcmla_index(word: u32, sz: u32) -> u32 {
    if sz == 1 {
        (((word >> 11) & 1) << 1) | ((word >> 21) & 1)
    } else {
        (word >> 11) & 1
    }
}

/// One lane of an FP three-same operation at an explicit element width.
fn fp3_lane_w(op: Fp3, width: u32, a: u64, b: u64, d: u64, env: FpEnv) -> (u64, FpFlags) {
    match width {
        16 => {
            let (bits, flags) = fp3_lane16(op, a as u16, b as u16, d as u16, env);
            (u64::from(bits), flags)
        }
        32 => {
            let (bits, flags) = fp3_lane32(op, a as u32, b as u32, d as u32, env);
            (u64::from(bits), flags)
        }
        _ => fp3_lane64(op, a, b, d, env),
    }
}

/// Flip the sign bit of a packed floating-point element (FPNeg).
fn fp_negate(width: u32, bits: u64) -> u64 {
    bits ^ (1u64 << (width - 1))
}

/// FRINT32Z/FRINT32X/FRINT64Z/FRINT64X (FEAT_FRINTTS).
///
/// Two-register miscellaneous with bit 23 clear: opcode 0x1E is FRINT32Z, 0x1F FRINT64Z, and
/// U turns both into the "use the FPCR rounding mode" variants. The rounded value is converted
/// to a 32- or 64-bit integer and back; NaN, infinity and out-of-range values produce the most
/// negative integer of the target width, which is what qemu does.
fn fp_frint_ts(state: &mut CpuState, word: u32) -> bool {
    if (word & 0x1F20_0C00) != 0x0E20_0800 || word & (1 << 23) != 0 {
        return false;
    }
    let opcode = (word >> 12) & 0x3f;
    if !matches!(opcode, 0x1e | 0x3e | 0x1f | 0x3f) {
        return false;
    }
    let to_64 = opcode & 1 != 0;
    let use_fpcr = opcode & 0x20 != 0;
    let scalar = word & (1 << 28) != 0;
    let sz = word & (1 << 22) != 0;
    let q = word & (1 << 30) != 0;
    if !scalar && sz && !q {
        return false;
    }
    let width = if sz { 64u32 } else { 32 };
    let lanes = if scalar { 1 } else { simd_lanes(q, width) };
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let src = state.vr(rn);
    let mut out = 0u128;
    let mut flags = FpFlags::empty();
    let (mode, report_inexact) = if use_fpcr {
        (IntRound::from(env.rm), true)
    } else {
        (IntRound::TowardZero, true)
    };
    for i in 0..lanes {
        let element = simd_lane(src, width, i);
        let (rounded, extra) = if sz {
            let (value, flags) =
                F64::from_bits(element).round_to_integral(mode, report_inexact, env);
            (value.to_bits(), flags)
        } else {
            let (result, flags) =
                F32::from_bits(element as u32).round_to_integral(mode, report_inexact, env);
            (u64::from(result.to_bits()), flags)
        };
        flags = flags.union(extra);
        let (value, iflags) = fp_to_int_bits(rounded, sz, IntRound::TowardZero, false, env);
        flags = flags.union(iflags);
        let int_bits = if to_64 {
            if iflags.contains(FpFlags::IOC) {
                i64::MIN as u64
            } else if sz {
                value
            } else {
                // The 32-bit float path returns the i32 result zero-extended.
                sem::sign_extend(value, 32)
            }
        } else if iflags.contains(FpFlags::IOC) {
            i64::from(i32::MIN) as u64
        } else {
            value & 0xffff_ffff
        };
        let int_width = if to_64 { 64 } else { 32 };
        let (back, back_flags) = int_to_fp_bits(int_bits, int_width, sz, false, env);
        flags = flags.union(back_flags);
        // A zero result keeps the sign of the rounded value: the integer round trip would
        // otherwise turn -0.0 into +0.0.
        let zero_magnitude = if width == 64 {
            u64::MAX >> 1
        } else {
            0x7fff_ffff
        };
        let back = if back & zero_magnitude == 0 {
            rounded
        } else {
            back
        };
        simd_set_lane(&mut out, width, i, back);
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, if scalar { out } else { out & simd_vec_mask(q) });
    true
}

/// FCMLA/FCADD (FEAT_FCMA), vector and by element.
///
/// FCMLA performs two chained FPMulAdd operations per output element, exactly as the
/// architecture describes: first the real partner product, then the (possibly negated)
/// imaginary one. The rotation selects the sign pattern of the multiplier pair.
fn fp_complex(state: &mut CpuState, word: u32) -> bool {
    let vector = (word & 0x2F20_0400) == 0x2E00_0400;
    let indexed = (word & 0x2F00_0400) == 0x2F00_0000;
    if !vector && !indexed {
        return false;
    }
    let q = word & (1 << 30) != 0;
    let sz = (word >> 22) & 3;
    if sz == 0 {
        // sz == 0 is the integer indexed-element space.
        return false;
    }
    if sz == 3 && !q {
        return false;
    }
    let width = 8u32 << sz;
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let env = fp_env(state);
    let src = state.vr(rn);
    let mut out = state.vr(rd);
    let mut flags = FpFlags::empty();

    let opcode = (word >> 12) & 0xf;
    if vector {
        // Only 1100/1101 (FCMLA) and 1110/1111 (FCADD) belong to the complex group; other
        // opcodes in this slot are the two-register miscellaneous compare family.
        if !matches!(opcode, 0xc..=0xf) {
            return false;
        }
        if opcode & 0xe == 0xe && word & (1 << 11) != 0 {
            // 1111 with bit 11 set is BFDOT, not FCADD.
            return false;
        }
    } else if !matches!(opcode, 1 | 3 | 5 | 7) {
        return false;
    }
    let (rot, add_only, rm, index) = if vector {
        let add_only = opcode & 0xe == 0xe;
        // FCMLA keeps the low rotation bit at 11 and the high one at 12; FCADD only has the
        // two-way 90/270 rotation, in bit 12.
        let rot = if add_only {
            (opcode & 1) as u8
        } else {
            (((opcode & 1) << 1) | ((word >> 11) & 1)) as u8
        };
        (rot, add_only, ((word >> 16) & 0x1f) as Reg, 0)
    } else {
        let rot = ((opcode - 1) / 2) as u8;
        (
            rot,
            false,
            ((word >> 16) & 0x1f) as Reg,
            fcmla_index(word, sz),
        )
    };
    let multiplier = state.vr(rm);
    let pair = index * 2;
    let lanes = simd_lanes(q, width);
    // FCMLA accumulates into Vd with one fused multiply-add per element; FCADD writes
    // Vn + rotate(Vm), so Vd is not an accumulator there.
    let addend = if add_only { src } else { out };
    let flip = rot % 2 == 1;
    let neg_real = rot == 1 || rot == 2;
    let neg_imag = rot >= 2;
    let mut i = 0;
    while i < lanes {
        let base = i & !1;
        let x = simd_lane(src, width, base);
        let y = simd_lane(src, width, base + 1);
        let (p, r) = if indexed {
            (
                simd_lane(multiplier, width, pair),
                simd_lane(multiplier, width, pair + 1),
            )
        } else {
            (
                simd_lane(multiplier, width, base),
                simd_lane(multiplier, width, base + 1),
            )
        };
        let current_real = simd_lane(addend, width, base);
        let current_imag = simd_lane(addend, width, base + 1);
        if add_only {
            // #90 rotates Vm by +i: (real - imag, imag + real).
            let (real, rf) = if flip {
                fp3_lane_w(Fp3::Add, width, current_real, r, 0, env)
            } else {
                fp3_lane_w(Fp3::Add, width, current_real, fp_negate(width, r), 0, env)
            };
            let (imag, imf) = if flip {
                fp3_lane_w(Fp3::Add, width, current_imag, fp_negate(width, p), 0, env)
            } else {
                fp3_lane_w(Fp3::Add, width, current_imag, p, 0, env)
            };
            flags = flags.union(rf).union(imf);
            simd_set_lane(&mut out, width, base, real);
            simd_set_lane(&mut out, width, base + 1, imag);
        } else {
            // One fused multiply-add per element: the rotation picks the multiplicand half
            // (real for #0/#180, imaginary for #90/#270) and the sign of both products.
            let multiplicand = if flip { y } else { x };
            let partner = if flip { r } else { p };
            let other = if flip { p } else { r };
            let real_factor = if neg_real {
                fp_negate(width, partner)
            } else {
                partner
            };
            let imag_factor = if neg_imag {
                fp_negate(width, other)
            } else {
                other
            };
            let (real, f1) = fp3_lane_w(
                Fp3::Fmla,
                width,
                multiplicand,
                real_factor,
                current_real,
                env,
            );
            let (imag, f2) = fp3_lane_w(
                Fp3::Fmla,
                width,
                multiplicand,
                imag_factor,
                current_imag,
                env,
            );
            flags = flags.union(f1).union(f2);
            simd_set_lane(&mut out, width, base, real);
            simd_set_lane(&mut out, width, base + 1, imag);
        }
        i += 2;
    }
    fpsr_insert(state, flags);
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

/// BFloat16 conversions and matrix/dot products (FEAT_BF16).
///
/// BFCVT rounds binary32 to bfloat16 in the same way as FCVT to a 16-bit format (round to
/// nearest even, quieting signalling NaNs). BFDOT and BFMMLA ignore FPCR: each bfloat16 is
/// widened exactly into binary32, then the two products are rounded separately, summed, and
/// only then added to the accumulator, all with round-to-odd (overflow to infinity), flush
/// to zero and the default NaN. That is the FEAT_BF16 EBF=0 rule and what qemu's bfdotadd
/// implements; a fused multiply-add would round once and differ in the last place.
fn fp_bf16(state: &mut CpuState, word: u32) -> bool {
    // BFCVT (scalar): 0001 1110 0110 0011 0100 0000 000 Rn Rd.
    if (word & 0xFFFF_FC00) == 0x1E63_4000 {
        let rn = ((word >> 5) & 0x1f) as Reg;
        let rd = (word & 0x1f) as Reg;
        let env = fp_env(state);
        let (value, flags) = F32::from_bits(state.vr(rn) as u32).to_bf16(env);
        fpsr_insert(state, flags);
        state.set_vr(rd, u128::from(value));
        return true;
    }
    // BFCVTN/BFCVTN2: 0 Q 0 01110 10 10000 10110 10 Rn Rd.
    if (word & 0xBFFF_FC00) == 0x0EA1_6800 {
        let q = word & (1 << 30) != 0;
        let rn = ((word >> 5) & 0x1f) as Reg;
        let rd = (word & 0x1f) as Reg;
        let env = fp_env(state);
        let src = state.vr(rn);
        let mut out = if q { state.vr(rd) } else { 0u128 };
        let mut flags = FpFlags::empty();
        for i in 0..4u32 {
            let (value, extra) = F32::from_bits(simd_lane(src, 32, i) as u32).to_bf16(env);
            flags = flags.union(extra);
            let at = (if q { 64 } else { 0 }) + i * 16;
            let lane = 0xffffu128 << at;
            out = (out & !lane) | ((u128::from(value) << at) & lane);
        }
        fpsr_insert(state, flags);
        state.set_vr(rd, out & if q { u128::MAX } else { u64::MAX as u128 });
        return true;
    }
    // BFDOT (vector): 0 Q 1 01110 01 0 Rm 1111 11 Rn Rd.
    if (word & 0xBFE0_FC00) == 0x2E40_FC00 {
        let q = word & (1 << 30) != 0;
        return bf16_dot(state, word, q, None);
    }
    // BFDOT (by element): 0 Q 0 01111 01 L M Rm 1111 H 0 Rn Rd, with the index split over
    // bits 21 and 11.
    if (word & 0xBF00_0400) == 0x0F00_0000 && (word >> 22) & 3 == 1 && (word >> 12) & 0xf == 0xf {
        let q = word & (1 << 30) != 0;
        let index = (((word >> 11) & 1) << 1) | ((word >> 21) & 1);
        return bf16_dot(state, word, q, Some(index));
    }
    // BFMMLA: 0110 1110 0100 0000 1110 1100 000 Rn Rd.
    if (word & 0xFFE0_FC00) == 0x6E40_EC00 {
        let rn = ((word >> 5) & 0x1f) as Reg;
        let rm = ((word >> 16) & 0x1f) as Reg;
        let rd = (word & 0x1f) as Reg;
        let a = state.vr(rn);
        let b = state.vr(rm);
        let mut out = state.vr(rd);
        // 2x4 by 4x2, one 128-bit segment: each output lane accumulates two bfdotadd
        // steps, and each step sums one bfloat16 pair of products before the addition.
        for row in 0..2u32 {
            for column in 0..2u32 {
                let mut acc = simd_lane(out, 32, row * 2 + column) as u32;
                for pair in 0..2u32 {
                    // Vm is column-major: column c occupies words 2c and 2c+1.
                    let n = simd_lane(a, 32, row * 2 + pair) as u32;
                    let m = simd_lane(b, 32, column * 2 + pair) as u32;
                    acc = bf16_dot_add(acc, n, m);
                }
                simd_set_lane(&mut out, 32, row * 2 + column, u64::from(acc));
            }
        }
        // FEAT_BF16 arithmetic ignores FPCR and raises no cumulative flags.
        state.set_vr(rd, out);
        return true;
    }
    false
}

/// The floating-point environment FEAT_BF16 arithmetic uses, independent of FPCR.
///
/// The architecture's EBF=0 rule (and qemu 8.2.2's bfdotadd) rounds to odd with overflow to
/// infinity, flushes subnormal inputs and results to zero, and returns the default NaN.
fn bf16_env() -> FpEnv {
    FpEnv {
        rm: RoundingMode::Odd,
        fz: true,
        fz16: false,
        dn: true,
    }
}

/// Round one BF16 arithmetic step to the fixed FEAT_BF16 environment.
///
/// rox-softfloat implements Arm round-to-odd as "overflow to the largest finite", which is
/// what FCVTXN needs; FEAT_BF16 instead overflows to infinity, so an Overflow flag turns the
/// saturated result back into an infinity of the same sign.
fn bf16_round(value: F32, flags: FpFlags) -> u32 {
    if flags.contains(FpFlags::OFC) {
        (value.to_bits() & 0x8000_0000) | 0x7f80_0000
    } else {
        value.to_bits()
    }
}

/// One BFDOT/BFMMLA step: two unfused bfloat16 products, their sum, then the accumulator.
///
/// n and m are pairs of bfloat16 values in the low and high halves of each word, exactly as
/// qemu's uint32_t view of the register: the low half becomes the first product.
pub(crate) fn bf16_dot_add(acc: u32, n: u32, m: u32) -> u32 {
    let env = bf16_env();
    let low = F32::from_bits(n << 16).mul(F32::from_bits(m << 16), env);
    let high = F32::from_bits(n & 0xffff_0000).mul(F32::from_bits(m & 0xffff_0000), env);
    let products = F32::from_bits(bf16_round(low.0, low.1))
        .add(F32::from_bits(bf16_round(high.0, high.1)), env);
    let total = F32::from_bits(acc).add(F32::from_bits(bf16_round(products.0, products.1)), env);
    bf16_round(total.0, total.1)
}

/// BFDOT: accumulate two bfloat16 products per binary32 lane, with an optional broadcast
/// pair for the by-element form.
fn bf16_dot(state: &mut CpuState, word: u32, q: bool, index: Option<u32>) -> bool {
    let rn = ((word >> 5) & 0x1f) as Reg;
    let rm = ((word >> 16) & 0x1f) as Reg;
    let rd = (word & 0x1f) as Reg;
    let a = state.vr(rn);
    let b = state.vr(rm);
    let mut out = state.vr(rd);
    let lanes = if q { 4u32 } else { 2 };
    for i in 0..lanes {
        let acc = simd_lane(out, 32, i) as u32;
        let n = simd_lane(a, 32, i) as u32;
        // The by-element form broadcasts Vm's 32-bit element index (a bfloat16 pair).
        let m = simd_lane(b, 32, index.unwrap_or(i)) as u32;
        simd_set_lane(&mut out, 32, i, u64::from(bf16_dot_add(acc, n, m)));
    }
    // FEAT_BF16 arithmetic ignores FPCR and raises no cumulative flags.
    // The Q == 0 form is a 64-bit destination write.
    state.set_vr(rd, out & simd_vec_mask(q));
    true
}

pub(crate) fn simd_fp(state: &mut CpuState, word: u32) -> bool {
    fp_pairwise(state, word)
        || fp_frint_ts(state, word)
        || fp_bf16(state, word)
        || fp_complex(state, word)
        || fp_by_element(state, word)
        || fp_across_lanes(state, word)
        || fp16_three_same(state, word)
        || fp16_scalar(state, word)
        || fp16_two_reg_misc(state, word)
        || fp16_fmlal(state, word)
        || simd_matmul(state, word)
        || fp_three_same(state, word)
        || fp_scalar_pairwise(state, word)
        || fp_two_reg_misc(state, word)
        || fp_fixed_vcvt(state, word)
        || fp_scalar_fixed(state, word)
}
