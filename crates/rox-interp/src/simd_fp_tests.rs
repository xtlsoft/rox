//! Tests for the Advanced SIMD floating-point slice decoded in `simd_fp`.
//!
//! Every encoding in the table below was checked against `aarch64-linux-gnu-as` (binutils
//! 2.42): the word to the left is exactly what the assembler emits for the mnemonic in the
//! comment. Semantics are pinned three ways:
//!
//! * arithmetic and conversions are compared per lane against the scalar softfloat path,
//! * the compare/NaN/flag cases carry the values `qemu-aarch64` 8.2.2 produces, and
//! * `tests/guests/simd_fp.c` runs all of them under both engines in the e2e sweep.

use super::*;
use rox_a64::{FpBinaryOp, FpTernaryOp, FpToIntOp, FpUnaryOp, Inst, IntToFpOp, Op};
use rox_mem::FlatMemory;
use rox_state::CpuState;

const PC: u64 = 0x1000;

fn new_state() -> CpuState {
    let mut s = CpuState::new();
    s.pc = PC;
    s
}

fn mem() -> FlatMemory {
    FlatMemory::new(0x1_0000)
}

fn simd(s: &mut CpuState, m: &mut FlatMemory, word: u32) -> ExecResult {
    let inst = Inst {
        addr: s.pc,
        word,
        op: Op::Simd { word },
    };
    execute(s, m, &inst)
}

fn scalar(s: &mut CpuState, m: &mut FlatMemory, op: Op) -> ExecResult {
    let inst = Inst {
        addr: s.pc,
        word: 0,
        op,
    };
    execute(s, m, &inst)
}

fn lane(value: u128, width: u32, index: u32) -> u64 {
    simd_lane(value, width, index)
}

/// Replicate one 32-bit pattern into all four single-precision lanes.
fn splat32(value: u32) -> u128 {
    u128::from(value) * 0x0000_0001_0000_0001_0000_0001_0000_0001u128
}

/// Every implemented encoding, with the assembler syntax it was checked against.
///
/// The words are grouped by encoding family; each one must execute (no trap) with zeroed
/// operands and advance the PC.
const ENCODINGS: &[(u32, &str)] = &[
    // three same, vector
    (0x0E22_D420, "fadd v0.2s, v1.2s, v2.2s"),
    (0x4E22_D420, "fadd v0.4s, v1.4s, v2.4s"),
    (0x4E62_D420, "fadd v0.2d, v1.2d, v2.2d"),
    (0x4EA2_D420, "fsub v0.4s, v1.4s, v2.4s"),
    (0x4EE2_D420, "fsub v0.2d, v1.2d, v2.2d"),
    (0x6E22_DC20, "fmul v0.4s, v1.4s, v2.4s"),
    (0x6E62_DC20, "fmul v0.2d, v1.2d, v2.2d"),
    (0x6E22_FC20, "fdiv v0.4s, v1.4s, v2.4s"),
    (0x6E62_FC20, "fdiv v0.2d, v1.2d, v2.2d"),
    (0x4E22_F420, "fmax v0.4s, v1.4s, v2.4s"),
    (0x4EA2_F420, "fmin v0.4s, v1.4s, v2.4s"),
    (0x4E62_F420, "fmax v0.2d, v1.2d, v2.2d"),
    (0x4E22_C420, "fmaxnm v0.4s, v1.4s, v2.4s"),
    (0x4EA2_C420, "fminnm v0.4s, v1.4s, v2.4s"),
    (0x4E62_C420, "fmaxnm v0.2d, v1.2d, v2.2d"),
    (0x4E22_CC20, "fmla v0.4s, v1.4s, v2.4s"),
    (0x4EA2_CC20, "fmls v0.4s, v1.4s, v2.4s"),
    (0x4E62_CC20, "fmla v0.2d, v1.2d, v2.2d"),
    (0x2E22_D420, "faddp v0.2s, v1.2s, v2.2s"),
    (0x6E22_D420, "faddp v0.4s, v1.4s, v2.4s"),
    (0x6E62_D420, "faddp v0.2d, v1.2d, v2.2d"),
    (0x6EA2_D420, "fabd v0.4s, v1.4s, v2.4s"),
    (0x6EE2_D420, "fabd v0.2d, v1.2d, v2.2d"),
    (0x4E22_FC20, "frecps v0.4s, v1.4s, v2.4s"),
    (0x4E62_FC20, "frecps v0.2d, v1.2d, v2.2d"),
    (0x4EA2_FC20, "frsqrts v0.4s, v1.4s, v2.4s"),
    (0x4EE2_FC20, "frsqrts v0.2d, v1.2d, v2.2d"),
    (0x4E22_DC20, "fmulx v0.4s, v1.4s, v2.4s"),
    (0x4E62_DC20, "fmulx v0.2d, v1.2d, v2.2d"),
    (0x4E22_E420, "fcmeq v0.4s, v1.4s, v2.4s"),
    (0x6E22_E420, "fcmge v0.4s, v1.4s, v2.4s"),
    (0x6EA2_E420, "fcmgt v0.4s, v1.4s, v2.4s"),
    (0x6E22_EC20, "facge v0.4s, v1.4s, v2.4s"),
    (0x6EA2_EC20, "facgt v0.4s, v1.4s, v2.4s"),
    (0x4E62_E420, "fcmeq v0.2d, v1.2d, v2.2d"),
    (0x6E62_E420, "fcmge v0.2d, v1.2d, v2.2d"),
    // three same, scalar
    (0x7EA2_D420, "fabd s0, s1, s2"),
    (0x7EE2_D420, "fabd d0, d1, d2"),
    (0x7E22_EC20, "facge s0, s1, s2"),
    (0x7E62_EC20, "facge d0, d1, d2"),
    (0x7EA2_EC20, "facgt s0, s1, s2"),
    (0x7EE2_EC20, "facgt d0, d1, d2"),
    (0x5E22_FC20, "frecps s0, s1, s2"),
    (0x5E62_FC20, "frecps d0, d1, d2"),
    (0x5EA2_FC20, "frsqrts s0, s1, s2"),
    (0x5EE2_FC20, "frsqrts d0, d1, d2"),
    (0x5E22_DC20, "fmulx s0, s1, s2"),
    (0x5E62_DC20, "fmulx d0, d1, d2"),
    // scalar pairwise
    (0x7E30_D820, "faddp s0, v1.2s"),
    (0x7E70_D820, "faddp d0, v1.2d"),
    // two register miscellaneous, vector
    (0x4EA0_F820, "fabs v0.4s, v1.4s"),
    (0x6EA0_F820, "fneg v0.4s, v1.4s"),
    (0x2EA1_F820, "fsqrt v0.2s, v1.2s"),
    (0x6EA1_F820, "fsqrt v0.4s, v1.4s"),
    (0x6EE1_F820, "fsqrt v0.2d, v1.2d"),
    (0x4E21_8820, "frintn v0.4s, v1.4s"),
    (0x4EA1_8820, "frintp v0.4s, v1.4s"),
    (0x4E21_9820, "frintm v0.4s, v1.4s"),
    (0x4EA1_9820, "frintz v0.4s, v1.4s"),
    (0x6E21_8820, "frinta v0.4s, v1.4s"),
    (0x6E21_9820, "frintx v0.4s, v1.4s"),
    (0x6EA1_9820, "frinti v0.4s, v1.4s"),
    (0x6EE1_9820, "frinti v0.2d, v1.2d"),
    (0x4E61_8820, "frintn v0.2d, v1.2d"),
    (0x4EA1_D820, "frecpe v0.4s, v1.4s"),
    (0x6EA1_D820, "frsqrte v0.4s, v1.4s"),
    (0x4EA0_C820, "fcmgt v0.4s, v1.4s, #0"),
    (0x6EA0_C820, "fcmge v0.4s, v1.4s, #0"),
    (0x4EA0_D820, "fcmeq v0.4s, v1.4s, #0"),
    (0x6EA0_D820, "fcmle v0.4s, v1.4s, #0"),
    (0x4EA0_E820, "fcmlt v0.4s, v1.4s, #0"),
    (0x4E21_A820, "fcvtns v0.4s, v1.4s"),
    (0x6E21_A820, "fcvtnu v0.4s, v1.4s"),
    (0x4EA1_A820, "fcvtps v0.4s, v1.4s"),
    (0x6EA1_A820, "fcvtpu v0.4s, v1.4s"),
    (0x4E21_B820, "fcvtms v0.4s, v1.4s"),
    (0x6E21_B820, "fcvtmu v0.4s, v1.4s"),
    (0x4E21_C820, "fcvtas v0.4s, v1.4s"),
    (0x6E21_C820, "fcvtau v0.4s, v1.4s"),
    (0x4EA1_B820, "fcvtzs v0.4s, v1.4s"),
    (0x6EA1_B820, "fcvtzu v0.4s, v1.4s"),
    (0x4E61_A820, "fcvtns v0.2d, v1.2d"),
    (0x4EE1_B820, "fcvtzs v0.2d, v1.2d"),
    (0x6EE1_B820, "fcvtzu v0.2d, v1.2d"),
    (0x4E21_D820, "scvtf v0.4s, v1.4s"),
    (0x6E21_D820, "ucvtf v0.4s, v1.4s"),
    (0x4E61_D820, "scvtf v0.2d, v1.2d"),
    (0x6E61_D820, "ucvtf v0.2d, v1.2d"),
    (0x0E61_6820, "fcvtn v0.2s, v1.2d"),
    (0x4E61_6820, "fcvtn2 v0.4s, v1.2d"),
    (0x2E61_6820, "fcvtxn v0.2s, v1.2d"),
    (0x6E61_6820, "fcvtxn2 v0.4s, v1.2d"),
    (0x0E61_7820, "fcvtl v0.2d, v1.2s"),
    (0x4E61_7820, "fcvtl2 v0.2d, v1.4s"),
    // two register miscellaneous, scalar
    (0x5EA1_F820, "frecpx s0, s1"),
    (0x5EE1_F820, "frecpx d0, d1"),
    (0x5EA0_C820, "fcmgt s0, s1, #0"),
    (0x5EA0_D820, "fcmeq s0, s1, #0"),
    (0x7EA0_D820, "fcmle s0, s1, #0"),
    (0x5EA0_E820, "fcmlt s0, s1, #0"),
    (0x7EE0_C820, "fcmge d0, d1, #0"),
    (0x5E21_A820, "fcvtns s0, s1"),
    (0x7E21_A820, "fcvtnu s0, s1"),
    (0x5E61_B820, "fcvtms d0, d1"),
    (0x5E21_B820, "fcvtms s0, s1"),
    (0x5EE1_B820, "fcvtzs d0, d1"),
    (0x5E21_D820, "scvtf s0, s1"),
    (0x5E61_D820, "scvtf d0, d1"),
    (0x7E61_D820, "ucvtf d0, d1"),
    (0x7E21_D820, "ucvtf s0, s1"),
    // fixed-point VCVT
    (0x4F3C_E420, "scvtf v0.4s, v1.4s, #4"),
    (0x6F3C_E420, "ucvtf v0.4s, v1.4s, #4"),
    (0x4F3C_FC20, "fcvtzs v0.4s, v1.4s, #4"),
    (0x6F3C_FC20, "fcvtzu v0.4s, v1.4s, #4"),
    (0x0F3C_E420, "scvtf v0.2s, v1.2s, #4"),
    (0x4F7C_E420, "scvtf v0.2d, v1.2d, #4"),
    (0x4F7C_FC20, "fcvtzs v0.2d, v1.2d, #4"),
    (0x5F3C_E420, "scvtf s0, s1, #4"),
    (0x5F3C_FC20, "fcvtzs s0, s1, #4"),
    (0x5F7C_E420, "scvtf d0, d1, #4"),
    (0x5F7C_FC20, "fcvtzs d0, d1, #4"),
    // scalar fixed-point conversions (GPR operand)
    (0x1E02_F820, "scvtf s0, w1, #2"),
    (0x9E02_F820, "scvtf s0, x1, #2"),
    (0x1E42_F820, "scvtf d0, w1, #2"),
    (0x9E42_0020, "scvtf d0, x1, #64"),
    (0x9E43_F820, "ucvtf d0, x1, #2"),
    (0x1E18_F820, "fcvtzs w0, s1, #2"),
    (0x1E58_F820, "fcvtzs w0, d1, #2"),
    (0x9E58_0020, "fcvtzs x0, d1, #64"),
    (0x9E59_F820, "fcvtzu x0, d1, #2"),
    (0x1E19_8020, "fcvtzu w0, s1, #32"),
    // FMOV (vector, immediate)
    (0x4F03_F600, "fmov v0.4s, #1.0"),
    (0x0F03_F600, "fmov v0.2s, #1.0"),
    (0x6F03_F600, "fmov v0.2d, #1.0"),
    (0x4F07_F700, "fmov v0.4s, #-1.5"),
    (0x0F07_FF00, "fmov v0.4h, #-1.5"),
    (0x4F02_FC00, "fmov v0.8h, #0.125"),
    (0x6F07_F700, "fmov v0.2d, #-1.5"),
    // binary16 three-same, vector and scalar (FEAT_FP16)
    (0x4E42_1420, "fadd v0.8h, v1.8h, v2.8h"),
    (0x0E42_1420, "fadd v0.4h, v1.4h, v2.4h"),
    (0x4EC2_1420, "fsub v0.8h, v1.8h, v2.8h"),
    (0x6E42_1C20, "fmul v0.8h, v1.8h, v2.8h"),
    (0x6E42_3C20, "fdiv v0.8h, v1.8h, v2.8h"),
    (0x4E42_0C20, "fmla v0.8h, v1.8h, v2.8h"),
    (0x4EC2_0C20, "fmls v0.8h, v1.8h, v2.8h"),
    (0x6E42_1420, "faddp v0.8h, v1.8h, v2.8h"),
    (0x6EC2_1420, "fabd v0.8h, v1.8h, v2.8h"),
    (0x4E42_2420, "fcmeq v0.8h, v1.8h, v2.8h"),
    (0x6E42_2420, "fcmge v0.8h, v1.8h, v2.8h"),
    (0x6EC2_2420, "fcmgt v0.8h, v1.8h, v2.8h"),
    (0x6E42_2C20, "facge v0.8h, v1.8h, v2.8h"),
    (0x6EC2_2C20, "facgt v0.8h, v1.8h, v2.8h"),
    (0x4E42_3C20, "frecps v0.8h, v1.8h, v2.8h"),
    (0x4EC2_3C20, "frsqrts v0.8h, v1.8h, v2.8h"),
    (0x4E42_1C20, "fmulx v0.8h, v1.8h, v2.8h"),
    (0x4E42_3420, "fmax v0.8h, v1.8h, v2.8h"),
    (0x4EC2_3420, "fmin v0.8h, v1.8h, v2.8h"),
    (0x4E42_0420, "fmaxnm v0.8h, v1.8h, v2.8h"),
    (0x4EC2_0420, "fminnm v0.8h, v1.8h, v2.8h"),
    (0x7EC2_1420, "fabd h0, h1, h2"),
    (0x5E42_2420, "fcmeq h0, h1, h2"),
    (0x7E42_2420, "fcmge h0, h1, h2"),
    (0x7EC2_2420, "fcmgt h0, h1, h2"),
    (0x7E42_2C20, "facge h0, h1, h2"),
    (0x7EC2_2C20, "facgt h0, h1, h2"),
    (0x5E42_3C20, "frecps h0, h1, h2"),
    (0x5EC2_3C20, "frsqrts h0, h1, h2"),
    (0x5E42_1C20, "fmulx h0, h1, h2"),
    // binary16 two-register miscellaneous and conversions
    (0x4EF8_F820, "fabs v0.8h, v1.8h"),
    (0x6EF8_F820, "fneg v0.8h, v1.8h"),
    (0x6EF9_F820, "fsqrt v0.8h, v1.8h"),
    (0x4E79_8820, "frintn v0.8h, v1.8h"),
    (0x4EF9_9820, "frintz v0.8h, v1.8h"),
    (0x4EF9_8820, "frintp v0.8h, v1.8h"),
    (0x4E79_9820, "frintm v0.8h, v1.8h"),
    (0x6E79_8820, "frinta v0.8h, v1.8h"),
    (0x6E79_9820, "frintx v0.8h, v1.8h"),
    (0x6EF9_9820, "frinti v0.8h, v1.8h"),
    (0x4EF8_D820, "fcmeq v0.8h, v1.8h, #0.0"),
    (0x6EF8_C820, "fcmge v0.8h, v1.8h, #0.0"),
    (0x4EF8_C820, "fcmgt v0.8h, v1.8h, #0.0"),
    (0x4EF8_E820, "fcmlt v0.8h, v1.8h, #0.0"),
    (0x6EF8_D820, "fcmle v0.8h, v1.8h, #0.0"),
    (0x4E79_A820, "fcvtns v0.8h, v1.8h"),
    (0x6E79_A820, "fcvtnu v0.8h, v1.8h"),
    (0x4EF9_A820, "fcvtps v0.8h, v1.8h"),
    (0x6EF9_A820, "fcvtpu v0.8h, v1.8h"),
    (0x4E79_B820, "fcvtms v0.8h, v1.8h"),
    (0x6E79_B820, "fcvtmu v0.8h, v1.8h"),
    (0x4EF9_B820, "fcvtzs v0.8h, v1.8h"),
    (0x6EF9_B820, "fcvtzu v0.8h, v1.8h"),
    (0x4E79_C820, "fcvtas v0.8h, v1.8h"),
    (0x6E79_C820, "fcvtau v0.8h, v1.8h"),
    (0x4E79_D820, "scvtf v0.8h, v1.8h"),
    (0x6E79_D820, "ucvtf v0.8h, v1.8h"),
    (0x0E21_6820, "fcvtn v0.4h, v1.4s"),
    (0x4E21_6820, "fcvtn2 v0.8h, v1.4s"),
    (0x0E21_7820, "fcvtl v0.4s, v1.4h"),
    (0x4E21_7820, "fcvtl2 v0.4s, v1.8h"),
    (0x0F1F_E420, "scvtf v0.4h, v1.4h, #1"),
    (0x6F1D_E420, "ucvtf v0.8h, v1.8h, #3"),
    (0x0F1F_FC20, "fcvtzs v0.4h, v1.4h, #1"),
    (0x6F1C_FC20, "fcvtzu v0.8h, v1.8h, #4"),
    (0x5F1F_E400, "scvtf h0, h0, #1"),
    (0x5F1D_FC00, "fcvtzs h0, h0, #3"),
    // binary16 scalar forms
    (0x1EE2_2820, "fadd h0, h1, h2"),
    (0x1EE2_3820, "fsub h0, h1, h2"),
    (0x1EE2_0820, "fmul h0, h1, h2"),
    (0x1EE2_1820, "fdiv h0, h1, h2"),
    (0x1EE2_4820, "fmax h0, h1, h2"),
    (0x1EE2_5820, "fmin h0, h1, h2"),
    (0x1EE2_6820, "fmaxnm h0, h1, h2"),
    (0x1EE2_7820, "fminnm h0, h1, h2"),
    (0x1FC2_0C20, "fmadd h0, h1, h2, h3"),
    (0x1FC2_8C20, "fmsub h0, h1, h2, h3"),
    (0x1FE2_0C20, "fnmadd h0, h1, h2, h3"),
    (0x1FE2_8C20, "fnmsub h0, h1, h2, h3"),
    (0x1EE0_C020, "fabs h0, h1"),
    (0x1EE1_4020, "fneg h0, h1"),
    (0x1EE1_C020, "fsqrt h0, h1"),
    (0x1EE4_4020, "frintn h0, h1"),
    (0x1EE4_C020, "frintp h0, h1"),
    (0x1EE5_4020, "frintm h0, h1"),
    (0x1EE5_C020, "frintz h0, h1"),
    (0x1EE6_4020, "frinta h0, h1"),
    (0x1EE7_4020, "frintx h0, h1"),
    (0x1EE7_C020, "frinti h0, h1"),
    (0x5EF8_D820, "fcmeq h0, h1, #0.0"),
    (0x7EF8_C820, "fcmge h0, h1, #0.0"),
    (0x5EF8_C820, "fcmgt h0, h1, #0.0"),
    (0x5EF8_E820, "fcmlt h0, h1, #0.0"),
    (0x7EF8_D820, "fcmle h0, h1, #0.0"),
    (0x5E30_D820, "faddp h0, v1.2h"),
    (0x1EE1_2000, "fcmp h0, h1"),
    (0x1EE1_2010, "fcmpe h0, h1"),
    (0x1EE0_2008, "fcmp h0, #0.0"),
    (0x1EE0_2018, "fcmpe h0, #0.0"),
    (0x1E23_C020, "fcvt h0, s1"),
    (0x1E63_C020, "fcvt h0, d1"),
    (0x1EE2_4020, "fcvt s0, h1"),
    (0x1EE2_C020, "fcvt d0, h1"),
    (0x1EE0_4020, "fmov h0, h1"),
    (0x1EE7_0020, "fmov h0, w1"),
    (0x1EE6_0020, "fmov w0, h1"),
    (0x9EE7_0020, "fmov h0, x1"),
    (0x9EE6_0020, "fmov x0, h1"),
    (0x1EEE_1000, "fmov h0, #1.0"),
    // widening half multiply-accumulate, vector and by element
    (0x4E22_EC20, "fmlal v0.4s, v1.4h, v2.4h"),
    (0x6E22_CC20, "fmlal2 v0.4s, v1.4h, v2.4h"),
    (0x4EA2_EC20, "fmlsl v0.4s, v1.4h, v2.4h"),
    (0x6EA2_CC20, "fmlsl2 v0.4s, v1.4h, v2.4h"),
    (0x0E22_EC20, "fmlal v0.2s, v1.2h, v2.2h"),
    (0x2E22_CC20, "fmlal2 v0.2s, v1.2h, v2.2h"),
    (0x0EA2_EC20, "fmlsl v0.2s, v1.2h, v2.2h"),
    (0x2EA2_CC20, "fmlsl2 v0.2s, v1.2h, v2.2h"),
    (0x4F82_0020, "fmlal v0.4s, v1.4h, v2.h[0]"),
    (0x4FB2_0820, "fmlal v0.4s, v1.4h, v2.h[7]"),
    (0x6FB2_8020, "fmlal2 v0.4s, v1.4h, v2.h[3]"),
    (0x4F92_4820, "fmlsl v0.4s, v1.4h, v2.h[5]"),
    (0x6FA2_C020, "fmlsl2 v0.4s, v1.4h, v2.h[2]"),
    (0x0F92_0020, "fmlal v0.2s, v1.2h, v2.h[1]"),
    (0x2FB2_8020, "fmlal2 v0.2s, v1.2h, v2.h[3]"),
    // FEAT_I8MM matrix multiply
    (0x4E82_A420, "smmla v0.4s, v1.16b, v2.16b"),
    (0x6E82_A420, "ummla v0.4s, v1.16b, v2.16b"),
    (0x4E82_AC20, "usmmla v0.4s, v1.16b, v2.16b"),
];

#[test]
fn every_encoding_executes() {
    for &(word, mnemonic) in ENCODINGS {
        let mut s = new_state();
        let mut m = mem();
        simd(&mut s, &mut m, word)
            .unwrap_or_else(|trap| panic!("{mnemonic} ({word:#010x}) trapped: {trap:?}"));
        assert_eq!(s.pc, PC + 4, "{mnemonic}");
    }
}

/// SCVTF/FCVTZS style lanes never write outside their element size.
#[test]
fn scalar_forms_zero_the_upper_vector_bits() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(0, u128::MAX);
    s.set_vr(1, u128::from(3u64));
    simd(&mut s, &mut m, 0x5E61_D821).unwrap(); // scvtf d1, d1
    assert_eq!(s.vr(1), u128::from(0x4008_0000_0000_0000u64));
    s.set_vr(0, u128::MAX);
    s.set_vr(1, u128::from(0x3FC0_0000u32)); // 1.5f
    simd(&mut s, &mut m, 0x5EA0_D820).unwrap(); // fcmeq s0, s1, #0
    assert_eq!(s.vr(0), 0);
}

/// The three-same arithmetic forms agree with the scalar softfloat path, lane by lane.
#[test]
fn three_same_matches_the_scalar_reference_per_lane() {
    const VALUES32: &[u32] = &[
        0x3F80_0000, // 1.0
        0xBF80_0000, // -1.0
        0x4040_0000, // 3.0
        0x7F7F_FFFF, // max
        0x0000_0001, // min subnormal
        0x7F80_0000, // infinity
        0xFF80_0000, // -infinity
        0x7FC0_0000, // qNaN
        0xFFC0_0001, // -qNaN with payload
        0x7F80_0001, // sNaN
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
    ];
    const BINARY: &[(u32, FpBinaryOp)] = &[
        (0x4E22_D420, FpBinaryOp::Add),
        (0x4EA2_D420, FpBinaryOp::Sub),
        (0x6E22_DC20, FpBinaryOp::Mul),
        (0x6E22_FC20, FpBinaryOp::Div),
        (0x4E22_F420, FpBinaryOp::Max),
        (0x4EA2_F420, FpBinaryOp::Min),
        (0x4E22_C420, FpBinaryOp::MaxNm),
        (0x4EA2_C420, FpBinaryOp::MinNm),
        (0x4E22_DC20, FpBinaryOp::Fmulx),
        (0x4E22_FC20, FpBinaryOp::Recps),
        (0x4EA2_FC20, FpBinaryOp::Rsqrts),
        (0x6E22_FC20, FpBinaryOp::Div),
    ];
    for &(word, op) in BINARY {
        for &a in VALUES32 {
            for &b in VALUES32 {
                let mut s = new_state();
                let mut m = mem();
                s.set_vr(0, 0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF);
                s.set_vr(1, splat32(a));
                s.set_vr(2, splat32(b));
                simd(&mut s, &mut m, word).unwrap();
                // Scalar reference: one lane through Op::FpBinary, same environment.
                let mut r = new_state();
                let mut rm = mem();
                r.set_vr(1, u128::from(a));
                r.set_vr(2, u128::from(b));
                scalar(
                    &mut r,
                    &mut rm,
                    Op::FpBinary {
                        rd: 0,
                        rn: 1,
                        rm: 2,
                        op,
                        is_double: false,
                    },
                )
                .unwrap();
                assert_eq!(
                    lane(s.vr(0), 32, 0),
                    lane(r.vr(0), 32, 0),
                    "{word:#010x} lane0 {a:#010x} {b:#010x}"
                );
                assert_eq!(s.fpsr, r.fpsr, "{word:#010x} fpsr {a:#010x} {b:#010x}");
            }
        }
    }
}

/// FMLA/FMLS use the fused scalar FpTernary path.
#[test]
fn fused_multiply_add_matches_scalar_fma() {
    const VALUES32: &[u32] = &[
        0x3F80_0000,
        0xBF80_0000,
        0x7FC0_0000,
        0x7F80_0000,
        0x0000_0000,
        0x8000_0000,
        0x7F7F_FFFF,
        0x4040_0000,
    ];
    for &(word, op) in &[
        (0x4E22_CC20u32, FpTernaryOp::Madd),
        (0x4EA2_CC20, FpTernaryOp::Msub),
    ] {
        for &a in VALUES32 {
            for &b in VALUES32 {
                for &c in VALUES32 {
                    let mut s = new_state();
                    let mut m = mem();
                    s.set_vr(0, splat32(c));
                    s.set_vr(1, splat32(a));
                    s.set_vr(2, splat32(b));
                    simd(&mut s, &mut m, word).unwrap();
                    let mut r = new_state();
                    let mut rm = mem();
                    r.set_vr(0, u128::from(c));
                    r.set_vr(1, u128::from(a));
                    r.set_vr(2, u128::from(b));
                    scalar(
                        &mut r,
                        &mut rm,
                        Op::FpTernary {
                            rd: 0,
                            rn: 1,
                            rm: 2,
                            ra: 0,
                            op,
                            is_double: false,
                        },
                    )
                    .unwrap();
                    assert_eq!(lane(s.vr(0), 32, 0), lane(r.vr(0), 32, 0));
                    assert_eq!(s.fpsr, r.fpsr);
                }
            }
        }
    }
}

/// FCVTZS/SCVTF compare with the scalar conversions, saturation and flags included.
#[test]
fn integer_conversions_match_the_scalar_path() {
    const FLOATS: &[u32] = &[
        0x3F80_0000, // 1.0
        0xBF80_0000, // -1.0
        0x3FC0_0000, // 1.5
        0xBF00_0000, // -0.5
        0x4F00_0000, // 2^31
        0xCF00_0000, // -2^31
        0x7F7F_FFFF, // max
        0x7F80_0000, // infinity
        0x7FC0_0000, // qNaN
        0x0000_0001, // min subnormal
    ];
    for &value in FLOATS {
        for &(word, op) in &[
            (0x4EA1_B820u32, FpToIntOp::Z),
            (0x6EA1_B820, FpToIntOp::Z),
            (0x4E21_A820, FpToIntOp::N),
            (0x4E21_C820, FpToIntOp::A),
            (0x4E21_B820, FpToIntOp::M),
            (0x4EA1_A820, FpToIntOp::P),
        ] {
            let unsigned = word & (1 << 29) != 0;
            let mut s = new_state();
            let mut m = mem();
            s.set_vr(1, splat32(value));
            simd(&mut s, &mut m, word).unwrap();
            let mut r = new_state();
            let mut rm = mem();
            r.set_vr(1, u128::from(value));
            scalar(
                &mut r,
                &mut rm,
                Op::FpToInt {
                    rd: 0,
                    rn: 1,
                    unsigned,
                    is_64: false,
                    op,
                    is_double: false,
                },
            )
            .unwrap();
            // The scalar conversion writes a GPR; the AdvSIMD one writes the low lane.
            assert_eq!(
                lane(s.vr(0), 32, 0),
                lane(u128::from(r.xr(0)), 32, 0),
                "{word:#010x} value {value:#010x}"
            );
            assert_eq!(s.fpsr, r.fpsr, "{word:#010x} value {value:#010x}");
        }
    }
}

/// The vector integer-to-FP conversion agrees with the scalar one.
#[test]
fn integer_input_conversions_match_the_scalar_path() {
    const INTS: &[u32] = &[0, 1, 3, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x0100_0001];
    for &value in INTS {
        for &(word, unsigned) in &[(0x4E21_D820u32, false), (0x6E21_D820, true)] {
            let mut s = new_state();
            let mut m = mem();
            s.set_vr(1, u128::from(value));
            simd(&mut s, &mut m, word).unwrap();
            let mut r = new_state();
            let mut rm = mem();
            r.set_xr(1, u64::from(value));
            scalar(
                &mut r,
                &mut rm,
                Op::IntToFp {
                    rd: 0,
                    rn: 1,
                    unsigned,
                    is_64: false,
                    op: if unsigned { IntToFpOp::U } else { IntToFpOp::S },
                    is_double: false,
                },
            )
            .unwrap();
            assert_eq!(
                lane(s.vr(0), 32, 0),
                lane(r.vr(0), 32, 0),
                "{word:#010x} {value:#x}"
            );
            assert_eq!(s.fpsr, r.fpsr);
        }
    }
}

/// FABS/FNEG/FSQRT/FRINT* agree with the scalar one-source instructions.
#[test]
fn unary_rounding_and_sqrt_match_the_scalar_path() {
    const FLOATS: &[u32] = &[
        0x3F80_0000,
        0x3FC0_0000,
        0xBF00_0000,
        0x4000_0001,
        0x7FC0_0000,
        0x7F80_0000,
        0x0000_0001,
        0x8000_0000,
    ];
    for &value in FLOATS {
        for &(word, op) in &[
            (0x4EA0_F820u32, FpUnaryOp::Abs),
            (0x6EA0_F820, FpUnaryOp::Neg),
            (0x6EA1_F820, FpUnaryOp::Sqrt),
            (0x4E21_8820, FpUnaryOp::RoundN),
            (0x4EA1_8820, FpUnaryOp::RoundP),
            (0x4E21_9820, FpUnaryOp::RoundM),
            (0x4EA1_9820, FpUnaryOp::RoundZ),
            (0x6E21_8820, FpUnaryOp::RoundA),
            (0x6E21_9820, FpUnaryOp::RoundX),
            (0x6EA1_9820, FpUnaryOp::RoundI),
        ] {
            let mut s = new_state();
            let mut m = mem();
            s.set_vr(0, 0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF);
            s.set_vr(1, splat32(value));
            simd(&mut s, &mut m, word).unwrap();
            let mut r = new_state();
            let mut rm = mem();
            r.set_vr(0, 0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF);
            r.set_vr(1, u128::from(value));
            scalar(
                &mut r,
                &mut rm,
                Op::FpUnary {
                    rd: 0,
                    rn: 1,
                    op,
                    is_double: false,
                },
            )
            .unwrap();
            assert_eq!(lane(s.vr(0), 32, 0), lane(r.vr(0), 32, 0), "{word:#010x}");
            assert_eq!(s.fpsr, r.fpsr, "{word:#010x}");
        }
    }
}

/// FRECPX values captured from qemu-aarch64 8.2.2: 2^(1-E) with the exponent clamped.
#[test]
fn frecpx_reciprocal_exponent() {
    let cases: &[(u32, u32)] = &[
        (0x3F80_0000, 0x4000_0000), // 1.0 -> 2.0
        (0x4000_0000, 0x3F80_0000), // 2.0 -> 1.0
        (0x4040_0000, 0x3F80_0000), // 3.0 -> 1.0
        (0x3F00_0000, 0x4080_0000), // 0.5 -> 4.0
        (0x4F00_0000, 0x3080_0000), // 2^31 -> 2^-30
        (0x7F7F_FFFF, 0x0080_0000), // max -> 2^-126
        (0x0000_0001, 0x7F00_0000), // min subnormal -> 2^127
        (0x0000_0000, 0x7F00_0000), // +0 -> 2^127
        (0x8000_0000, 0xFF00_0000), // -0 -> -2^127
        (0x7F80_0000, 0x0000_0000), // +inf -> +0
        (0xFF80_0000, 0x8000_0000), // -inf -> -0
        (0x7FC0_0000, 0x7FC0_0000), // qNaN propagates
        (0xFFC0_0001, 0xFFC0_0001), // -qNaN keeps its sign
        (0x7F80_0001, 0x7FC0_0001), // sNaN is quieted, IOC
    ];
    for &(input, expected) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(1, u128::from(input));
        simd(&mut s, &mut m, 0x5EA1_F820).unwrap(); // frecpx s0, s1
        assert_eq!(
            lane(s.vr(0), 32, 0) as u32,
            expected,
            "frecpx({input:#010x})"
        );
        let expected_flags = if input == 0x7F80_0001 { 1 } else { 0 };
        assert_eq!(s.fpsr, expected_flags, "frecpx({input:#010x}) flags");
    }
}

/// AdvSIMD ordering compares are signaling; FCMEQ and FCMEQ #0 are quiet.
#[test]
fn frecpx_flushes_a_denormal_source_with_idc() {
    // FPRecipExponent applies the source flush before deriving the exponent. The flushed zero
    // and the denormal share exponent field zero, so only IDC changes; qemu-aarch64 8.2.2
    // reports FPSR 0x80 for both widths.
    let mut s = new_state();
    let mut m = mem();
    s.fpcr = 1 << 24; // FPCR.FZ
    s.set_vr(1, 1); // 0x00000001, the minimum subnormal single
    simd(&mut s, &mut m, 0x5EA1_F820).unwrap(); // frecpx s0, s1
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x7F00_0000);
    assert_eq!(s.fpsr, 1 << 7, "single: the FZ flush raises IDC");

    s.fpsr = 0;
    s.set_vr(1, 1); // 0x0000000000000001, the minimum subnormal double
    simd(&mut s, &mut m, 0x5EE1_F820).unwrap(); // frecpx d0, d1
    assert_eq!(lane(s.vr(0), 64, 0), 0x7FE0_0000_0000_0000);
    assert_eq!(s.fpsr, 1 << 7, "double: the FZ flush raises IDC");

    // A normal source never raises IDC, and without FZ the denormal is not flushed at all.
    s.fpsr = 0;
    s.set_vr(1, 0x3F80_0000);
    simd(&mut s, &mut m, 0x5EA1_F820).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x4000_0000);
    assert_eq!(s.fpsr, 0);
    s.fpcr = 0;
    s.fpsr = 0;
    s.set_vr(1, 1);
    simd(&mut s, &mut m, 0x5EA1_F820).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x7F00_0000);
    assert_eq!(s.fpsr, 0);
}

#[test]
fn fmls_by_element_flushed_addend_reports_idc() {
    // fmls v22.4s, v26.4s, v8.s[0] with a subnormal lane-0 addend and an exact product: the
    // addend flushes to zero, so the result is exactly -1.0 and only IDC is raised. qemu
    // reports FPSR 0x80 for this shape.
    let mut s = new_state();
    let mut m = mem();
    s.fpcr = 1 << 24; // FPCR.FZ
    s.set_vr(26, splat32(0x3F80_0000));
    s.set_vr(8, u128::from(0x3F80_0000u32));
    s.set_vr(22, u128::from(1u32));
    simd(&mut s, &mut m, 0x4F88_5356).unwrap(); // fmls v22.4s, v26.4s, v8.s[0]
    for i in 0..4 {
        assert_eq!(lane(s.vr(22), 32, i) as u32, 0xBF80_0000, "lane {i}");
    }
    assert_eq!(s.fpsr, 1 << 7);
}

#[test]
fn fcmla_flushed_addend_reports_idc() {
    // fcmla v0.2d, v1.2d, v2.2d, #0: lane 0 computes minsubnormal + 1.0*1.0. Under FPCR.FZ
    // the addend flushes to zero, the product is exact 1.0, and IDC is the only flag.
    let mut s = new_state();
    let mut m = mem();
    s.fpcr = 1 << 24; // FPCR.FZ
    let mut v0 = 0u128;
    simd_set_lane(&mut v0, 64, 0, 1);
    s.set_vr(0, v0);
    let mut v1 = 0u128;
    simd_set_lane(&mut v1, 64, 0, 0x3FF0_0000_0000_0000);
    s.set_vr(1, v1);
    let mut v2 = 0u128;
    simd_set_lane(&mut v2, 64, 0, 0x3FF0_0000_0000_0000);
    s.set_vr(2, v2);
    simd(&mut s, &mut m, 0x6EC2_C420).unwrap(); // fcmla v0.2d, v1.2d, v2.2d, #0
    assert_eq!(lane(s.vr(0), 64, 0), 0x3FF0_0000_0000_0000);
    assert_eq!(lane(s.vr(0), 64, 1), 0);
    assert_eq!(s.fpsr, 1 << 7);
}

#[test]
fn fmulx_flushes_a_denormal_before_the_vector_special_case() {
    // The vector path shares the scalar FMULX helper: with FZ the subnormal lane 0 becomes a
    // zero, so lane 0 is the 0*infinity special case (2.0) and raises IDC. qemu-aarch64 8.2.2
    // gives 0x40000000 with FPSR 0x80.
    let mut s = new_state();
    let mut m = mem();
    s.fpcr = 1 << 24; // FPCR.FZ
    let mut v1 = 0u128;
    simd_set_lane(&mut v1, 32, 0, 1);
    s.set_vr(1, v1);
    let mut v2 = 0u128;
    simd_set_lane(&mut v2, 32, 0, 0x7F80_0000);
    s.set_vr(2, v2);
    simd(&mut s, &mut m, 0x4E22_DC20).unwrap(); // fmulx v0.4s, v1.4s, v2.4s
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x4000_0000);
    for i in 1..4 {
        assert_eq!(lane(s.vr(0), 32, i) as u32, 0, "lane {i}");
    }
    assert_eq!(s.fpsr, 1 << 7);
}

#[test]
fn compare_masks_and_nan_flags() {
    let qnan = 0x7FC0_0000u32;
    let snan = 0x7F80_0001u32;
    // (word, vn, vm, expected lane0 mask, expected lane1 mask, expected fpsr)
    let cases: &[(u32, u32, u32, u32, u32, u32)] = &[
        (0x4E22_E420, qnan, 0x3F80_0000, 0, 0, 0), // fcmeq: quiet
        (0x4E22_E420, snan, 0x3F80_0000, 0, 0, 1), // fcmeq: sNaN raises
        (0x6E22_E420, qnan, 0x3F80_0000, 0, 0, 1), // fcmge: signaling
        (0x6EA2_E420, qnan, 0x3F80_0000, 0, 0, 1), // fcmgt: signaling
        (0x6E22_EC20, 0xFFC0_0000, 0x3F80_0000, 0, 0, 1), // facge: signaling
        (0x6E22_E420, 0x3F80_0000, 0x3F80_0000, u32::MAX, u32::MAX, 0),
        (0x4E22_E420, 0x0000_0000, 0x8000_0000, u32::MAX, 0, 0), // +0 == -0
        (0x4EA0_C820, qnan, 0, 0, 0, 1),                         // fcmgt #0: signaling
        (0x4EA0_D820, qnan, 0, 0, 0, 0),                         // fcmeq #0: quiet
        (0x6EA0_D820, qnan, 0, 0, 0, 1),                         // fcmle #0: signaling
        (0x4EA0_E820, qnan, 0, 0, 0, 1),                         // fcmlt #0: signaling
    ];
    for &(word, a, b, lane0, _lane1, fpsr) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(1, splat32(a));
        s.set_vr(2, splat32(b));
        simd(&mut s, &mut m, word).unwrap();
        assert_eq!(lane(s.vr(0), 32, 0) as u32, lane0, "{word:#010x}");
        assert_eq!(lane(s.vr(0), 32, 1) as u32, lane0, "{word:#010x}");
        assert_eq!(s.fpsr, fpsr, "{word:#010x}");
    }
}

/// FABD is |Vn - Vm| with the propagated NaN sign cleared; FADDP sums adjacent lanes.
#[test]
fn fabd_and_pairwise_add() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(
        1,
        u128::from(0xFFC0_0000u32) | (u128::from(0x3F80_0000u32) << 32),
    );
    s.set_vr(
        2,
        u128::from(0x3F80_0000u32) | (u128::from(0x4000_0000u32) << 32),
    );
    simd(&mut s, &mut m, 0x6EA2_D420).unwrap(); // fabd v0.4s, v1.4s, v2.4s
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x7FC0_0000);
    assert_eq!(lane(s.vr(0), 32, 1) as u32, 0x3F80_0000);
    assert_eq!(s.fpsr, 0);

    // faddp v0.4s, v1.4s, v2.4s: [1+2, 3+4, 1+1, 0+0]
    s.fpsr = 0;
    let lanes =
        |w: [u32; 4]| -> u128 { (0..4).fold(0u128, |acc, i| acc | (u128::from(w[i]) << (32 * i))) };
    s.set_vr(
        1,
        lanes([0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000]),
    );
    s.set_vr(2, lanes([0x3F80_0000, 0x3F80_0000, 0, 0]));
    simd(&mut s, &mut m, 0x6E22_D420).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x4040_0000); // 1 + 2 = 3.0
    assert_eq!(lane(s.vr(0), 32, 1) as u32, 0x40E0_0000); // 3 + 4 = 7.0
    assert_eq!(lane(s.vr(0), 32, 2) as u32, 0x4000_0000); // 1 + 1 = 2.0
    assert_eq!(lane(s.vr(0), 32, 3) as u32, 0);

    // faddp s0, v1.2s
    s.set_vr(
        1,
        u128::from(0x3F80_0000u32) | (u128::from(0x4000_0000u32) << 32),
    );
    simd(&mut s, &mut m, 0x7E30_D820).unwrap();
    assert_eq!(s.vr(0), u128::from(0x4040_0000u32));
}

/// Fixed-point VCVT: scaling, truncation and the saturation flags, from qemu.
#[test]
fn fixed_point_vcvt() {
    // fcvtzs v0.4s, v1.4s, #4
    let cases: &[(u32, u32, u32)] = &[
        (0x3F80_0000, 16, 0),          // 1.0 -> 16
        (0x3FC0_0000, 24, 0),          // 1.5 -> 24
        (0x3F00_0001, 8, 0x10),        // 0.5000001 -> 8, IXC
        (0x7F7F_FFFF, 0x7FFF_FFFF, 1), // saturation, IOC
        (0xCF00_0000, 0x8000_0000, 1), // -2^31 * 16 out of range, IOC
        (0x7FC0_0000, 0, 1),           // NaN -> 0, IOC
        (0x7F80_0000, 0x7FFF_FFFF, 1), // infinity -> max, IOC
        (0x3380_0000, 0, 0x10),        // 2^-24 * 16 truncates, IXC
    ];
    for &(input, expected, fpsr) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(1, u128::from(input));
        simd(&mut s, &mut m, 0x4F3C_FC20).unwrap();
        assert_eq!(lane(s.vr(0), 32, 0) as u32, expected, "input {input:#010x}");
        assert_eq!(s.fpsr, fpsr, "input {input:#010x}");
    }
    // scvtf v0.4s, v1.4s, #4 scales by 2^-4 and reports inexact conversions.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, u128::from(0x7FFF_FFFFu32));
    simd(&mut s, &mut m, 0x4F3C_E420).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x4D00_0000); // 2^31/16 = 2^27
    assert_eq!(s.fpsr, 0x10);
}

/// FMOV (vector, immediate): the VFP expansion of the 8-bit immediate.
#[test]
fn fmov_vector_immediate() {
    // fmov v0.4s, #1.0
    let mut s = new_state();
    let mut m = mem();
    simd(&mut s, &mut m, 0x4F03_F600).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x3F80_0000);
    assert_eq!(lane(s.vr(0), 32, 2) as u32, 0x3F80_0000);
    // fmov v0.2d, #-1.5
    simd(&mut s, &mut m, 0x6F07_F700).unwrap();
    assert_eq!(lane(s.vr(0), 64, 0), 0xBFF8_0000_0000_0000);
    assert_eq!(lane(s.vr(0), 64, 1), 0xBFF8_0000_0000_0000);
    // fmov v0.4h, #-1.5 (FEAT_FP16)
    simd(&mut s, &mut m, 0x0F07_FF00).unwrap();
    assert_eq!(lane(s.vr(0), 16, 0) as u32, 0xBE00);
    assert_eq!(lane(s.vr(0), 16, 3) as u32, 0xBE00);
}

/// FCVTN/FCVTL: truncating precision conversion with the FPCR rounding mode.
#[test]
fn precision_conversions() {
    let mut s = new_state();
    let mut m = mem();
    // fcvtn2 v0.4s, v1.2d keeps the low half and writes the high half.
    s.set_vr(0, 0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEFu128);
    s.set_vr(
        1,
        u128::from(0x3FF0_0000_0000_0000u64) | (u128::from(0x4000_0000_0000_0000u64) << 64),
    );
    simd(&mut s, &mut m, 0x4E61_6820).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0xDEAD_BEEF);
    assert_eq!(lane(s.vr(0), 32, 2) as u32, 0x3F80_0000);
    assert_eq!(lane(s.vr(0), 32, 3) as u32, 0x4000_0000);
    // fcvtxn: round to odd on the narrowing conversion.
    s.set_vr(1, u128::from(0x3FF0_0000_0000_0001u64));
    s.fpsr = 0;
    simd(&mut s, &mut m, 0x2E61_6820).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x3F80_0001, "round to odd");
    // fcvtl2 v0.2d, v1.4s widens the high half.
    s.set_vr(
        1,
        u128::from(0x3F80_0000u32)
            | (u128::from(0xBF80_0000u32) << 32)
            | (u128::from(0x4040_0000u32) << 64)
            | (u128::from(0x0000_0000u32) << 96),
    );
    simd(&mut s, &mut m, 0x4E61_7820).unwrap();
    assert_eq!(lane(s.vr(0), 64, 0), 0x4008_0000_0000_0000); // 3.0
    assert_eq!(lane(s.vr(0), 64, 1), 0);
}

/// The two-source scalar refinements and the scalar FADDP.
#[test]
fn scalar_refinement_steps_and_pairwise() {
    let mut s = new_state();
    let mut m = mem();
    // frecps s0, s1, s2 with 0 * inf: the architecture returns exactly 2.0.
    s.set_vr(1, 0);
    s.set_vr(2, u128::from(0x7F80_0000u32));
    simd(&mut s, &mut m, 0x5E22_FC20).unwrap();
    assert_eq!(s.vr(0), u128::from(0x4000_0000u32));
    assert_eq!(s.fpsr, 0);
    // frsqrts d0, d1, d2 with inf * 0: exactly 1.5.
    s.set_vr(1, u128::from(0x7FF0_0000_0000_0000u64));
    s.set_vr(2, 0);
    simd(&mut s, &mut m, 0x5EE2_FC20).unwrap();
    assert_eq!(s.vr(0), u128::from(0x3FF8_0000_0000_0000u64));
    assert_eq!(s.fpsr, 0);
    // fabd s0, s1, s2 clears the sign of a propagated NaN.
    s.set_vr(1, u128::from(0xFFC0_0000u32));
    s.set_vr(2, u128::from(0x3F80_0000u32));
    s.fpsr = 0;
    simd(&mut s, &mut m, 0x7EA2_D420).unwrap();
    assert_eq!(s.vr(0), u128::from(0x7FC0_0000u32));
    // faddp d0, v1.2d
    s.set_vr(
        1,
        u128::from(0x3FF0_0000_0000_0000u64) | (u128::from(0x4000_0000_0000_0000u64) << 64),
    );
    simd(&mut s, &mut m, 0x7E70_D820).unwrap();
    assert_eq!(lane(s.vr(0), 64, 0), 0x4008_0000_0000_0000); // 3.0

    // frecps v0.2d / frsqrts v0.2d keep the 0 * inf special cases in the double lanes.
    s.set_vr(1, u128::from(0x7FF0_0000_0000_0000u64)); // +inf
    s.set_vr(2, 0);
    simd(&mut s, &mut m, 0x4E62_FC20).unwrap();
    assert_eq!(lane(s.vr(0), 64, 0), 0x4000_0000_0000_0000); // 2.0
    simd(&mut s, &mut m, 0x4EE2_FC20).unwrap();
    assert_eq!(lane(s.vr(0), 64, 0), 0x3FF8_0000_0000_0000); // 1.5

    // faddp v0.2s, v1.2s, v2.2s
    s.set_vr(
        1,
        u128::from(0x3F80_0000u32) | (u128::from(0x4000_0000u32) << 32),
    );
    s.set_vr(
        2,
        u128::from(0x4040_0000u32) | (u128::from(0x4080_0000u32) << 32),
    );
    simd(&mut s, &mut m, 0x2E22_D420).unwrap();
    assert_eq!(lane(s.vr(0), 32, 0) as u32, 0x4040_0000); // 1 + 2 = 3.0
    assert_eq!(lane(s.vr(0), 32, 1) as u32, 0x40E0_0000); // 3 + 4 = 7.0
}
/// The scalar (GPR) fixed-point conversions, whose values were captured from qemu-aarch64
/// 8.2.2. The 64-bit integer source is converted from all 64 bits even when the destination
/// is binary32.
#[test]
fn scalar_fixed_point_conversions() {
    // SCVTF/UCVTF: Wn/Xn -> Sd/Dd, value / 2^fbits.
    let to_fp: &[(u32, u64, u64, u32)] = &[
        (0x1E02_F820, 7, 0x3FE0_0000, 0),                     // 7/4 = 1.75
        (0x1E02_F820, 0x8000_0000, 0xCE00_0000, 0),           // -2^31/4 = -2^29
        (0x1E02_F820, 0x7FFF_FFFF, 0x4E00_0000, 0x10),        // max/4 rounds to 2^31, IXC
        (0x9E02_F820, 0xFFFF_FFFF_FFFF_FFFF, 0xBE80_0000, 0), // -1/4
        (0x9E02_F820, 0x7FFF_FFFF_FFFF_FFFF, 0x5E00_0000, 0x10), // 2^61, IXC
        (0x9E02_F820, 3, 0x3F40_0000, 0),                     // 3/4
        (0x1E42_F820, 7, 0x3FFC_0000_0000_0000, 0),
        (0x1E42_F820, 0x8000_0000, 0xC1C0_0000_0000_0000, 0),
        (0x9E42_0020, 0xFFFF_FFFF_FFFF_FFFF, 0xBBF0_0000_0000_0000, 0), // -2^-64
        (
            0x9E42_0020,
            0x7FFF_FFFF_FFFF_FFFF,
            0x3FE0_0000_0000_0000,
            0x10,
        ),
        (
            0x9E43_F820,
            0xFFFF_FFFF_FFFF_FFFF,
            0x43D0_0000_0000_0000,
            0x10,
        ),
    ];
    for &(word, input, expected, fpsr) in to_fp {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(0, u128::MAX);
        s.set_xr(1, input);
        simd(&mut s, &mut m, word).unwrap();
        assert_eq!(lane(s.vr(0), 64, 0), expected, "{word:#010x} {input:#x}");
        assert_eq!(s.fpsr, fpsr, "{word:#010x} {input:#x}");
    }
    // FCVTZS/FCVTZU: Ss/Dd -> Wd/Xd, saturating with IOC/IXC.
    let to_int: &[(u32, u64, u64, u32)] = &[
        (0x1E18_F820, 0x3FC0_0000, 6, 0),           // 1.5 * 4 = 6
        (0x1E18_F820, 0xBF00_0000, 0xFFFF_FFFE, 0), // -0.5 * 4 = -2
        (0x1E18_F820, 0x4F00_0000, 0x7FFF_FFFF, 1), // 2^31 * 4 saturates, IOC
        (0x1E18_F820, 0x7FC0_0000, 0, 1),           // NaN -> 0, IOC
        (0x1E18_F820, 0x3DCC_CCCD, 0, 0x10),        // 0.1 * 4 truncates, IXC
        (0x1E58_F820, 0x3FF8_0000_0000_0000, 6, 0),
        (0x1E58_F820, 0xBFE0_0000_0000_0000, 0xFFFF_FFFE, 0),
        (0x9E58_0020, 0x3FF0_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 1), // 2^64 out of range
        (0x9E58_0020, 0xBFF0_0000_0000_0000, 0x8000_0000_0000_0000, 1),
        (0x9E58_0020, 0x3FE0_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 1), // 2^63 out of range
        (0x9E59_F820, 0x3FF8_0000_0000_0000, 6, 0),
        (0x9E59_F820, 0xBFE0_0000_0000_0000, 0, 1), // -2 out of range for unsigned
        (0x1E19_8020, 0x3F80_0000, 0xFFFF_FFFF, 1), // 2^32 out of range
        (0x1E19_8020, 0xBF00_0000, 0, 1),
    ];
    for &(word, input, expected, fpsr) in to_int {
        let mut s = new_state();
        let mut m = mem();
        s.set_xr(0, 0xDEAD_BEEF_DEAD_BEEF);
        s.set_vr(1, u128::from(input));
        simd(&mut s, &mut m, word).unwrap();
        assert_eq!(s.xr(0), expected, "{word:#010x} {input:#x}");
        assert_eq!(s.fpsr, fpsr, "{word:#010x} {input:#x}");
    }
}
/// FCSEL (scalar, already decoded by rox-a64 as `Op::FpCondSelect`) selects on NZCV.
#[test]
fn fcsel_selects_between_scalar_operands() {
    // fcsel s0, s1, s2, eq / fcsel d0, d1, d2, ne / fcsel s0, s1, s2, gt
    let cases: &[(u32, bool, [bool; 4], u64)] = &[
        (0x1E22_0C20, false, [false, true, false, false], 0x3F80_0000), // Z set: Vn
        (
            0x1E22_0C20,
            false,
            [false, false, false, false],
            0x4040_0000,
        ), // Z clear: Vm
        (
            0x1E62_1C20,
            true,
            [false, false, false, false],
            0x3FF0_0000_0000_0000,
        ), // NE true: Vn
        (0x1E22_CC20, false, [false, false, true, true], 0x4040_0000),  // N=0,V=1 -> GT false
    ];
    for &(word, is_double, flags, expected) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_nzcv(rox_state::Nzcv::from_flags(
            flags[0], flags[1], flags[2], flags[3],
        ));
        s.set_vr(1, u128::from(0x3F80_0000u32));
        s.set_vr(2, u128::from(0x4040_0000u32));
        if is_double {
            s.set_vr(1, u128::from(0x3FF0_0000_0000_0000u64));
            s.set_vr(2, u128::from(0x4008_0000_0000_0000u64));
        }
        let inst = Inst {
            addr: PC,
            word,
            op: decode(word, PC, &rox_a64::Persona::baseline()).op,
        };
        execute(&mut s, &mut m, &inst).unwrap();
        assert_eq!(lane(s.vr(0), if is_double { 64 } else { 32 }, 0), expected);
    }
}

// ---------------------------------------------------------------- binary16 (FEAT_FP16)

fn f16(bits: u16) -> F16 {
    F16::from_bits(bits)
}

fn h16(value: u128, index: u32) -> u16 {
    simd_lane(value, 16, index) as u16
}

fn put16(value: &mut u128, index: u32, bits: u16) {
    simd_set_lane(value, 16, index, u64::from(bits));
}

fn bits16_lane(result: (F16, FpFlags)) -> (u16, FpFlags) {
    (result.0.to_bits(), result.1)
}

/// The binary16 three-same forms are compared lane by lane against the softfloat reference,
/// including the cumulative FPSR flags.
#[test]
#[allow(clippy::type_complexity)]
fn fp16_three_same_matches_softfloat() {
    let inputs = [
        (0x3C00_3C00_3C00_3C00u128, 0x4000_4000_4000_4000u128),
        (0x7C00_FC00_7E00_FE00, 0x0001_8001_3C00_BC00),
        (0x0000_8000_3C00_4000, 0x7C00_3C00_0001_7BFF),
    ];
    let binary: &[(u32, fn(F16, F16, FpEnv) -> (F16, FpFlags))] = &[
        (0x4E42_1420, F16::add),
        (0x4EC2_1420, F16::sub),
        (0x6E42_1C20, F16::mul),
        (0x6E42_3C20, F16::div),
        (0x4E42_3420, F16::max),
        (0x4EC2_3420, F16::min),
        (0x4E42_0420, F16::maxnum),
        (0x4EC2_0420, F16::minnum),
    ];
    for &(a, b) in &inputs {
        for &(word, op) in binary {
            let mut s = new_state();
            let mut m = mem();
            s.set_vr(1, a);
            s.set_vr(2, b);
            simd(&mut s, &mut m, word).unwrap();
            let env = FpEnv::default();
            let mut expected = 0u128;
            let mut flags = FpFlags::empty();
            for i in 0..8 {
                let (value, extra) = op(f16(h16(a, i)), f16(h16(b, i)), env);
                put16(&mut expected, i, value.to_bits());
                flags = flags.union(extra);
            }
            assert_eq!(s.vr(0), expected, "{word:08x}");
            assert_eq!(s.fpsr, flags.to_fpsr_bits() as u32, "{word:08x}");
        }
    }
}

fn ref_fmulx16(a: F16, b: F16, env: FpEnv) -> (F16, FpFlags) {
    if (a.is_inf() && b.is_zero()) || (a.is_zero() && b.is_inf()) {
        let sign = (a.0 ^ b.0) & 0x8000;
        (F16::from_bits(0x4000 | sign), FpFlags::empty())
    } else {
        a.mul(b, env)
    }
}

fn ref_frecps16(a: F16, b: F16, env: FpEnv) -> (F16, FpFlags) {
    if (a.is_inf() && b.is_zero()) || (b.is_inf() && a.is_zero()) {
        return (F16::from_bits(0x4000), FpFlags::empty());
    }
    a.neg().fma(b, F16::from_bits(0x4000), env)
}

fn ref_frsqrts16(a: F16, b: F16, env: FpEnv) -> (F16, FpFlags) {
    if (a.is_inf() && b.is_zero()) || (b.is_inf() && a.is_zero()) {
        return (F16::from_bits(0x3e00), FpFlags::empty());
    }
    let (t, f1) = a.neg().fma(b, F16::from_bits(0x4200), env);
    let (r, f2) = t.mul(F16::from_bits(0x3800), env);
    (r, f1.union(f2))
}

#[test]
#[allow(clippy::type_complexity)]
fn fp16_fused_and_refinement_forms_match_softfloat() {
    let a: u128 = 0x3C00_BC00_4000_0001_7C00_7E01_3C00_8000;
    let b: u128 = 0x4000_3C00_3C00_3C00_0001_3C00_BC00_0000;
    let d: u128 = 0x3C00_3C00_3C00_3C00_3C00_3C00_3C00_3C00;
    let cases: &[(u32, fn(u16, u16, u16) -> (u16, FpFlags))] = &[
        (0x4E42_0C20, |x, y, z| {
            bits16_lane(f16(x).fma(f16(y), f16(z), FpEnv::default()))
        }),
        (0x4EC2_0C20, |x, y, z| {
            bits16_lane(f16(x).neg().fma(f16(y), f16(z), FpEnv::default()))
        }),
        (0x4E42_3C20, |x, y, _| {
            bits16_lane(ref_frecps16(f16(x), f16(y), FpEnv::default()))
        }),
        (0x4EC2_3C20, |x, y, _| {
            bits16_lane(ref_frsqrts16(f16(x), f16(y), FpEnv::default()))
        }),
        (0x4E42_1C20, |x, y, _| {
            bits16_lane(ref_fmulx16(f16(x), f16(y), FpEnv::default()))
        }),
    ];
    for &(word, op) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(0, d);
        s.set_vr(1, a);
        s.set_vr(2, b);
        simd(&mut s, &mut m, word).unwrap();
        let mut expected = 0u128;
        let mut flags = FpFlags::empty();
        for i in 0..8 {
            let (bits, extra) = op(h16(a, i), h16(b, i), h16(d, i));
            put16(&mut expected, i, bits);
            flags = flags.union(extra);
        }
        assert_eq!(s.vr(0), expected, "{word:08x}");
        assert_eq!(s.fpsr, flags.to_fpsr_bits() as u32, "{word:08x}");
    }
}

/// The fused multiply-add zero-sign rule: a zero product plus a zero addend keeps the common
/// sign and is -0 for opposite signs only under round-toward-negative.
#[test]
fn fp16_fma_zero_sign_under_directed_rounding() {
    // -0 * 1.0 + +0 is +0 under nearest-even and -0 under round-toward-negative; +0 * 1.0 + +0
    // keeps +0 for both.
    for (fpcr, opposite) in [(0u32, 0x0000u16), (0x0080_0000, 0x8000u16)] {
        let mut s = new_state();
        let mut m = mem();
        s.fpcr = fpcr;
        s.set_vr(1, u128::from(0x8000u16));
        s.set_vr(2, u128::from(0x3C00u16));
        s.set_vr(3, u128::from(0x0000u16));
        simd(&mut s, &mut m, 0x1FC2_0C20).unwrap();
        assert_eq!(h16(s.vr(0), 0), opposite, "fpcr {fpcr:#x}");
        s.set_vr(1, u128::from(0x0000u16));
        simd(&mut s, &mut m, 0x1FC2_0C20).unwrap();
        assert_eq!(h16(s.vr(0), 0), 0, "fpcr {fpcr:#x}");
    }
}

#[test]
fn fp16_compares_and_pairwise() {
    let mut s = new_state();
    let mut m = mem();
    let a: u128 = 0x3C00_3C00_7E00_7C00_0000_8000_4000_3C00;
    let b: u128 = 0x3C00_4000_3C00_3C00_0000_0000_BC00_BC00;
    s.set_vr(1, a);
    s.set_vr(2, b);
    simd(&mut s, &mut m, 0x4E42_2420).unwrap();
    let env = FpEnv::default();
    for i in 0..8 {
        let expected = if f16(h16(a, i)).compare_eq(f16(h16(b, i)), env).0 {
            0xFFFF
        } else {
            0
        };
        assert_eq!(h16(s.vr(0), i), expected, "lane {i}");
    }
    s.fpsr = 0;
    simd(&mut s, &mut m, 0x6E42_2420).unwrap(); // fcmge is signaling
    assert_ne!(s.fpsr & 0x1, 0);

    s.fpsr = 0;
    s.set_vr(1, 0x4000_3C00_4000_3C00_4000_3C00_4000_3C00);
    s.set_vr(2, 0x4200_4100_4200_4100_4200_4100_4200_4100);
    simd(&mut s, &mut m, 0x6E42_1420).unwrap();
    assert_eq!(
        h16(s.vr(0), 0),
        f16(0x3C00).add(f16(0x4000), env).0.to_bits()
    );
}

#[test]
#[allow(clippy::type_complexity)]
fn fp16_two_reg_misc_matches_softfloat() {
    let env = FpEnv::default();
    let a: u128 = 0x3C00_BC00_7C00_0001_7E00_C000_4000_8000;
    let cases: &[(u32, fn(F16, FpEnv) -> (F16, FpFlags))] = &[
        (0x4EF8_F820, |v, _| (v.abs(), FpFlags::empty())),
        (0x6EF8_F820, |v, _| (v.neg(), FpFlags::empty())),
        (0x6EF9_F820, F16::sqrt),
        (0x4E79_8820, F16::frintn),
        (0x4EF9_9820, F16::frintz),
        (0x4EF9_8820, F16::frintp),
        (0x4E79_9820, F16::frintm),
        (0x6E79_8820, F16::frinta),
    ];
    for &(word, op) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(1, a);
        simd(&mut s, &mut m, word).unwrap();
        let mut expected = 0u128;
        let mut flags = FpFlags::empty();
        for i in 0..8 {
            let (value, extra) = op(f16(h16(a, i)), env);
            put16(&mut expected, i, value.to_bits());
            flags = flags.union(extra);
        }
        assert_eq!(s.vr(0), expected, "{word:08x}");
        assert_eq!(s.fpsr, flags.to_fpsr_bits() as u32, "{word:08x}");
    }

    // The integer conversions saturate to 16 bits.
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(
        1,
        u128::from(0x7C00u16) | (u128::from(0xFC00u16) << 16) | (u128::from(0x3C00u16) << 32),
    );
    simd(&mut s, &mut m, 0x4EF9_B820).unwrap();
    assert_eq!(h16(s.vr(0), 0), 0x7FFF);
    assert_eq!(h16(s.vr(0), 1), 0x8000);
    assert_eq!(h16(s.vr(0), 2), 1);
}

#[test]
fn fp16_conversions_and_fixed_point() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0x4000_3C00_BC00_3C00_3800_7C00_0001_7E00);
    simd(&mut s, &mut m, 0x0E21_7820).unwrap();
    assert_eq!(
        lane(s.vr(0), 32, 0),
        u64::from(F32::from_f16(f16(0x7E00), FpEnv::default()).0.to_bits())
    );

    s.set_vr(1, 0x4000_0000_3F80_0000_7FC0_0000_7F80_0000);
    simd(&mut s, &mut m, 0x0E21_6820).unwrap();
    assert_eq!(h16(s.vr(0), 0), 0x7C00);
    assert_eq!(h16(s.vr(0), 1), 0x7E00);

    s.set_vr(1, 0x0003_0002_0001_0000u128);
    simd(&mut s, &mut m, 0x0F1F_E420).unwrap();
    assert_eq!(h16(s.vr(0), 0), f16(0).to_bits());
    assert_eq!(h16(s.vr(0), 1), f16(0x3800).to_bits());
    assert_eq!(h16(s.vr(0), 2), f16(0x3C00).to_bits());
    assert_eq!(h16(s.vr(0), 3), f16(0x3E00).to_bits());

    s.set_vr(
        1,
        (u128::from(0x4200u16) << 48)
            | (u128::from(0xC200u16) << 32)
            | (u128::from(0x3E00u16) << 16),
    );
    simd(&mut s, &mut m, 0x0F1E_FC20).unwrap();
    assert_eq!(h16(s.vr(0), 0), 0);
    assert_eq!(h16(s.vr(0), 1), 6);
    assert_eq!(h16(s.vr(0), 2), 0xFFF4); // -3.0 * 4
    assert_eq!(h16(s.vr(0), 3), 12);
}

#[test]
fn fp16_fmlal_matches_reference() {
    let env = FpEnv::default();
    let a: u128 = 0x4000_3C00_BC00_3C00_3800_7C00_0001_7E00;
    let b: u128 = 0x3C00_4000_3C00_BC00_0001_7C00_3C00_3C00;
    let d: u128 = 0x3F80_0000_4000_0000_0000_0000_3F00_0000;
    let cases: &[(u32, bool, bool)] = &[
        (0x4E22_EC20, false, false),
        (0x6E22_CC20, true, false),
        (0x4EA2_EC20, false, true),
        (0x6EA2_CC20, true, true),
        (0x4F82_0020, false, false),
        (0x4FB2_0820, false, false),
        (0x0F92_0020, false, false),
    ];
    for &(word, upper, sub) in cases {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(0, d);
        s.set_vr(1, a);
        s.set_vr(2, b);
        simd(&mut s, &mut m, word).unwrap();
        let lanes = if word & (1 << 30) != 0 { 4 } else { 2 };
        let base = if upper { lanes } else { 0 };
        let index = (((word >> 11) & 1) << 2) | (((word >> 21) & 1) << 1) | ((word >> 20) & 1);
        let indexed = (word & 0x1F00_0000) == 0x0F00_0000;
        // A .2s destination is a 64-bit write, so the upper 64 bits are cleared.
        let mut expected = if word & (1 << 30) != 0 {
            d
        } else {
            d & u64::MAX as u128
        };
        for i in 0..lanes {
            let x = F32::from_f16(f16(h16(a, base + i)), env).0;
            let source = if indexed {
                h16(b, index)
            } else {
                h16(b, base + i)
            };
            let y = F32::from_f16(f16(source), env).0;
            let acc = F32::from_bits(simd_lane(d, 32, i) as u32);
            let value = if sub {
                x.neg().fma(y, acc, env).0
            } else {
                x.fma(y, acc, env).0
            };
            simd_set_lane(&mut expected, 32, i, u64::from(value.to_bits()));
        }
        assert_eq!(s.vr(0), expected, "{word:08x}");
    }
}

#[test]
fn smmla_matches_reference() {
    let make = |seed: i8| {
        let mut value = 0u128;
        for i in 0..16 {
            let byte = seed.wrapping_add(i as i8 * 3) as u8;
            simd_set_lane(&mut value, 8, i, u64::from(byte));
        }
        value
    };
    let n = make(-120);
    let mtx = make(100);
    let d: u128 = 0x0000_0005_FFFF_FFFE_0000_0001_0000_0002;
    for (word, first_unsigned, second_unsigned) in [
        (0x4E82_A420u32, false, false),
        (0x6E82_A420, true, true),
        (0x4E82_AC20, true, false),
    ] {
        let mut s = new_state();
        let mut m = mem();
        s.set_vr(0, d);
        s.set_vr(1, n);
        s.set_vr(2, mtx);
        simd(&mut s, &mut m, word).unwrap();
        let mut expected = d;
        for row in 0..2 {
            for column in 0..2 {
                let mut sum = 0i64;
                for k in 0..8 {
                    let x = simd_lane(n, 8, (row * 8 + k) as u32) as u8;
                    let y = simd_lane(mtx, 8, (column * 8 + k) as u32) as u8;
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
                }
                let index = (row * 2 + column) as u32;
                let acc = simd_lane(expected, 32, index) as u32 as i32;
                simd_set_lane(
                    &mut expected,
                    32,
                    index,
                    u64::from(acc.wrapping_add(sum as i32) as u32),
                );
            }
        }
        assert_eq!(s.vr(0), expected, "{word:08x}");
    }
}

/// FEAT_BF16 arithmetic ignores FPCR: round-to-odd with overflow to infinity, flush to
/// zero, default NaN, and no cumulative flags. The expected words are qemu 8.2.2's.
#[test]
fn bf16_dot_uses_the_fixed_feat_bf16_environment() {
    let mut s = new_state();
    let mut m = mem();
    // Two maximum bfloat16 products overflow binary32: round-to-odd with overflow to
    // infinity, not to the largest finite value.
    s.set_vr(1, 0x7F7F_7F7F_7F7F_7F7F_7F7F_7F7F_7F7F_7F7F);
    s.set_vr(2, 0x7F7F_7F7F_7F7F_7F7F_7F7F_7F7F_7F7F_7F7F);
    s.set_vr(0, 0);
    simd(&mut s, &mut m, 0x6E42_FC20).unwrap();
    assert_eq!(
        s.vr(0),
        0x7F80_0000_7F80_0000_7F80_0000_7F80_0000,
        "BFDOT overflow"
    );
    assert_eq!(s.fpsr, 0, "FEAT_BF16 never writes FPSR");

    // 1.0 + 2^-30 products, then 1.0: round-to-odd keeps one unit in the last place where
    // round-to-nearest would return 1.0 exactly.
    s.set_vr(1, 0x3080_3F80_3080_3F80_3080_3F80_3080_3F80);
    s.set_vr(2, 0x3F80_3F80_3F80_3F80_3F80_3F80_3F80_3F80);
    s.set_vr(0, 0);
    simd(&mut s, &mut m, 0x6E42_FC20).unwrap();
    assert_eq!(
        s.vr(0),
        0x3F80_0001_3F80_0001_3F80_0001_3F80_0001,
        "BFDOT round to odd"
    );

    // A quiet NaN times zero propagates as the default NaN, not as a zero.
    s.set_vr(1, 0x7FC0_7FC0_7FC0_7FC0_7FC0_7FC0_7FC0_7FC0);
    s.set_vr(2, 0);
    s.set_vr(0, 0);
    simd(&mut s, &mut m, 0x6E42_FC20).unwrap();
    assert_eq!(
        s.vr(0),
        0x7FC0_0000_7FC0_0000_7FC0_0000_7FC0_0000,
        "BFDOT NaN * 0"
    );
}

#[test]
fn bfmmla_is_a_two_by_four_by_four_by_two_column_major_product() {
    let mut s = new_state();
    let mut m = mem();
    // Vn rows: [0,1,0,0] and [0,0,1,0]. Vm columns: [2,1,4,1] and [3,4,4,6].
    // The four results are therefore [4, 1, 6, 1].
    s.set_vr(1, 0x3F80_0000_0000_0000_0000_0000_3F80_0000);
    s.set_vr(2, 0x40C0_4080_4080_4040_3F80_4080_3F80_4000);
    s.set_vr(0, 0);
    simd(&mut s, &mut m, 0x6E42_EC20).unwrap();
    assert_eq!(s.vr(0), 0x40C0_0000_3F80_0000_4080_0000_3F80_0000);
}

/// The binary16 FCMLA/FCADD NaN corner: a zero multiplicand with a NaN partner must still
/// propagate the NaN instead of taking the exact-zero sign shortcut. Expected values are
/// qemu 8.2.2's output for the same operands.
#[test]
fn fp16_complex_propagates_nan_from_a_zero_product() {
    let mut s = new_state();
    let mut m = mem();
    let v0 = 0xFFFF_8000_0000_7FFF_8000_7FFF_00FF_8001u128;
    let v1 = 0x8000_0000_FFFF_0000_7FFF_8000_FFFF_7FFFu128;
    let v2 = 0xFFFF_8000_0000_7FFF_FFFE_8001_7FFF_0000u128;
    s.set_vr(0, v0);
    s.set_vr(1, v1);
    s.set_vr(2, v2);
    simd(&mut s, &mut m, 0x2E42_C420).unwrap(); // fcmla v0.4h, v1.4h, v2.4h, #0
    assert_eq!(s.vr(0), 0x0000_0000_0000_0000_FFFE_7FFF_7FFF_7FFF);
    s.set_vr(0, v0);
    simd(&mut s, &mut m, 0x2E42_E420).unwrap(); // fcadd v0.4h, v1.4h, v2.4h, #90
    assert_eq!(s.vr(0), 0x0000_0000_0000_0000_7FFF_7FFE_FFFF_7FFF);
}

#[test]
fn fp16_scalar_two_source_and_compare_ignore_the_rm_field() {
    // The two-source opcode is `00011110 type 1 Rm opcode 10 Rn Rd`, so Rm is an operand, not
    // part of the opcode. The key used to fold bits 20:16 in and only matched the Rm == 2
    // spelling; `fminnm h10, h1, h1` (Rm = 1) was a SIGILL.
    let mut s = new_state();
    let mut m = mem();
    let mut v1 = 0u128;
    put16(&mut v1, 0, 0x3C00); // h1 = 1.0
    s.set_vr(1, v1);
    let mut v2 = 0u128;
    put16(&mut v2, 0, 0x0000); // h2 = +0.0
    s.set_vr(2, v2);
    let mut v3 = 0u128;
    put16(&mut v3, 0, 0x4000); // h3 = 2.0
    s.set_vr(3, v3);

    // fminnm h10, h1, h3 (Rm = 3).
    simd(&mut s, &mut m, 0x1EE3_782A).unwrap();
    assert_eq!(h16(s.vr(10), 0), 0x3C00);
    // The Rm == 2 spelling still works and now really uses h2.
    simd(&mut s, &mut m, 0x1EE2_782A).unwrap(); // fminnm h10, h1, h2
    assert_eq!(h16(s.vr(10), 0), 0x0000);
    // fminnm h10, h1, h1 (the fuzzer's word).
    simd(&mut s, &mut m, 0x1EE1_782A).unwrap();
    assert_eq!(h16(s.vr(10), 0), 0x3C00);

    // fcmp h5, h9 (Rm = 9, Rn = 5): 1.0 < 2.0 sets N.
    let mut v5 = 0u128;
    put16(&mut v5, 0, 0x3C00);
    s.set_vr(5, v5);
    let mut v9 = 0u128;
    put16(&mut v9, 0, 0x4000);
    s.set_vr(9, v9);
    s.set_nzcv(rox_state::Nzcv::from_flags(false, false, false, false));
    simd(&mut s, &mut m, 0x1EE9_20A0).unwrap(); // fcmp h5, h9
    assert_eq!(
        s.nzcv,
        rox_state::NZCV_N,
        "fcmp with Rm != 1 must decode and compare"
    );
    // fcmpe h3, h4 (Rm = 4, Rn = 3): 2.0 > 0.0 clears N and Z, sets C.
    s.set_vr(4, 0u128);
    s.set_nzcv(rox_state::Nzcv::from_flags(false, false, false, false));
    simd(&mut s, &mut m, 0x1EE4_2070).unwrap(); // fcmpe h3, h4
    assert_eq!(s.nzcv, rox_state::NZCV_C);
}

#[test]
fn fp16_scalar_forms_zero_the_upper_bits() {
    let mut s = new_state();
    let mut m = mem();
    s.set_vr(1, 0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF);
    simd(&mut s, &mut m, 0x1EE2_2820).unwrap();
    assert_eq!(
        h16(s.vr(0), 0),
        f16(0xFFFF).add(f16(0xFFFF), FpEnv::default()).0.to_bits()
    );
    assert_eq!(s.vr(0) >> 16, 0);
}

// ---------------------------------------------------------------------------------------------
// Known-gap regressions from the extended differential-fuzz campaign
// ---------------------------------------------------------------------------------------------

#[test]
fn scalar_fp16_integer_conversions_and_fcvtxn() {
    let mut s = new_state();
    let mut m = mem();
    // SCVTF/UCVTF <Hd>, <Wn>: the A64 scalar H space is dispatched through the raw SIMD path.
    s.set_wr(15, (-3i32) as u32);
    simd(&mut s, &mut m, 0x1EE2_01E5).unwrap(); // scvtf h5, w15
    assert_eq!(h16(s.vr(5), 0), 0xC200, "scvtf h5, w15");
    s.set_wr(15, 3);
    simd(&mut s, &mut m, 0x1EE3_01E5).unwrap(); // ucvtf h5, w15
    assert_eq!(h16(s.vr(5), 0), 0x4200);
    s.set_xr(15, u64::MAX);
    simd(&mut s, &mut m, 0x9EE2_01E5).unwrap(); // scvtf h5, x15
    assert_eq!(h16(s.vr(5), 0), 0xBC00, "-1.0");

    // FCVT<N|P|M|Z|A><S|U> <Wd>, <Hn>, including the ties-away forms.
    for (word, input, want) in [
        (0x1EE0_0096u32, 0x3E00u64, 2u32), // fcvtns w22, h4 (1.5 -> 2)
        (0x1EE1_0096, 0x3E00, 2),          // fcvtnu
        (0x1EE4_0096, 0x3E00, 2),          // fcvtas (ties away)
        (0x1EE5_0096, 0x3E00, 2),          // fcvtau
        (0x1EE8_0096, 0x3E00, 2),          // fcvtps
        (0x1EE9_0096, 0x3E00, 2),          // fcvtpu
        (0x1EF0_0096, 0x3E00, 1),          // fcvtms
        (0x1EF1_0096, 0x3E00, 1),          // fcvtmu
        (0x1EF8_0096, 0x3E00, 1),          // fcvtzs
        (0x1EF9_0096, 0x3E00, 1),          // fcvtzu
    ] {
        s.set_vr(4, u128::from(input));
        simd(&mut s, &mut m, word).unwrap();
        assert_eq!(s.wr(22), want, "word {word:08x}");
    }
    // Saturating and NaN cases still set IOC.
    s.fpsr = 0;
    s.set_vr(4, 0x7C00); // +inf
    simd(&mut s, &mut m, 0x1EF9_0096).unwrap();
    assert_eq!(s.wr(22), u32::MAX);
    assert_ne!(s.fpsr & 1, 0, "fcvtzu inf raises IOC");

    // Scalar FCVTXN Sd, Dn: round-to-odd double to single.
    s.set_vr(
        28,
        u128::from(1.0f64.to_bits()) | (u128::from(0.1f64.to_bits()) << 64),
    );
    simd(&mut s, &mut m, 0x7E61_6B8E).unwrap(); // fcvtxn s14, d28
    assert_eq!(s.vr(14) as u32, 1.0f32.to_bits());
}

#[test]
fn scalar_fp16_fma_is_not_taken_by_vector_by_element() {
    let mut s = new_state();
    let mut m = mem();
    let a = 0x3C00u16; // 1.0
    let b = 0x4000u16; // 2.0
    let c = 0x4200u16; // 3.0
    s.set_z_lane(18, rox_a64::SveSize::H, 0, u64::from(a));
    s.set_z_lane(22, rox_a64::SveSize::H, 0, u64::from(b));
    s.set_z_lane(11, rox_a64::SveSize::H, 0, u64::from(c));
    simd(&mut s, &mut m, 0x1FD6_5A4B).unwrap(); // fmadd h11, h18, h22, h22
    assert_eq!(h16(s.vr(11), 0), 0x4400, "1*2+2 = 4.0");
}

#[test]
fn fp_pairwise_uses_adjacent_pairs() {
    let mut s = new_state();
    let mut m = mem();
    // FMINP .8h: low half reduces Vn pairs, high half reduces Vm pairs.
    let mut a = 0u128;
    for (i, value) in [
        0x3C00u64, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800,
    ]
    .iter()
    .enumerate()
    {
        simd_set_lane(&mut a, 16, i as u32, *value);
    }
    let mut b = 0u128;
    for (i, value) in [
        0xBC00u64, 0xC000, 0xC200, 0xC400, 0xC500, 0xC600, 0xC700, 0xC800,
    ]
    .iter()
    .enumerate()
    {
        simd_set_lane(&mut b, 16, i as u32, *value);
    }
    s.set_vr(8, a);
    s.set_vr(23, b);
    simd(&mut s, &mut m, 0x6ED7_3506).unwrap(); // fminp v6.8h, v8.8h, v23.8h
    for (i, want) in [
        0x3C00u64, 0x4200, 0x4500, 0x4700, 0xC000, 0xC400, 0xC600, 0xC800,
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(h16(s.vr(6), i as u32), *want as u16, "lane {i}");
    }
    // FMAXP .2d and FMINP/MAXNMP/FMINNMP forms are decoded too.
    s.set_vr(
        26,
        u128::from((-1.0f64).to_bits()) | (u128::from(2.0f64.to_bits()) << 64),
    );
    s.set_vr(
        28,
        u128::from(3.0f64.to_bits()) | (u128::from((-4.0f64).to_bits()) << 64),
    );
    simd(&mut s, &mut m, 0x6E7C_F758).unwrap(); // fmaxp v24.2d, v26.2d, v28.2d
    assert_eq!((s.vr(24) as u64), 2.0f64.to_bits());
    assert_eq!(((s.vr(24) >> 64) as u64), 3.0f64.to_bits());
}

#[test]
fn fmulx_by_element_executes() {
    let mut s = new_state();
    let mut m = mem();
    // Lane 1 of V7 is 2.0; V13 lanes are 3.0.  FMULX is the plain multiply for finite inputs.
    let mut v7 = s.vr(7);
    simd_set_lane(&mut v7, 16, 1, 0x4000);
    s.set_vr(7, v7);
    let mut a = 0u128;
    for i in 0..8u32 {
        simd_set_lane(&mut a, 16, i, 0x4200);
    }
    s.set_vr(13, a);
    simd(&mut s, &mut m, 0x6F17_91A9).unwrap(); // fmulx v9.8h, v13.8h, v7.h[1]
    for i in 0..8u32 {
        assert_eq!(h16(s.vr(9), i), 0x4600, "lane {i}");
    }
}

#[test]
fn fmulx_infinity_times_zero_keeps_the_product_sign() {
    let mut s = new_state();
    let mut m = mem();
    // Vector .2d: (inf, -inf) * (+0, +0) -> (+2, -2).
    let mut v1 = 0u128;
    simd_set_lane(&mut v1, 64, 0, 0x7ff0_0000_0000_0000);
    simd_set_lane(&mut v1, 64, 1, 0xfff0_0000_0000_0000);
    s.set_vr(1, v1);
    s.set_vr(2, 0);
    simd(&mut s, &mut m, 0x4E62_DC20).unwrap(); // fmulx v0.2d, v1.2d, v2.2d
    assert_eq!(lane(s.vr(0), 64, 0), 0x4000_0000_0000_0000);
    assert_eq!(lane(s.vr(0), 64, 1), 0xc000_0000_0000_0000);

    // Vector .4s: the sign comes from the exclusive-or, not from the infinity operand alone.
    let mut v1 = 0u128;
    for (i, bits) in [0x7f80_0000u64, 0xff80_0000, 0x7f80_0000, 0xff80_0000]
        .iter()
        .enumerate()
    {
        simd_set_lane(&mut v1, 32, i as u32, *bits);
    }
    s.set_vr(1, v1);
    let mut v2 = 0u128;
    for (i, bits) in [0u64, 0x8000_0000, 0x8000_0000, 0].iter().enumerate() {
        simd_set_lane(&mut v2, 32, i as u32, *bits);
    }
    s.set_vr(2, v2);
    simd(&mut s, &mut m, 0x4E22_DC20).unwrap(); // fmulx v0.4s, v1.4s, v2.4s
    for (i, want) in [0x4000_0000u64, 0x4000_0000, 0xc000_0000, 0xc000_0000]
        .iter()
        .enumerate()
    {
        assert_eq!(lane(s.vr(0), 32, i as u32), *want, "s lane {i}");
    }

    // Vector .8h reaches the binary16 helper.
    let mut v1 = 0u128;
    simd_set_lane(&mut v1, 16, 0, 0x7c00);
    simd_set_lane(&mut v1, 16, 1, 0xfc00);
    s.set_vr(1, v1);
    let mut v2 = 0u128;
    simd_set_lane(&mut v2, 16, 0, 0);
    simd_set_lane(&mut v2, 16, 1, 0);
    s.set_vr(2, v2);
    simd(&mut s, &mut m, 0x4E42_1C20).unwrap(); // fmulx v0.8h, v1.8h, v2.8h
    assert_eq!(h16(s.vr(0), 0), 0x4000);
    assert_eq!(h16(s.vr(0), 1), 0xc000);

    // By-element .4s: v3.s[3] is +inf and the multiplicand lanes are (+0, -0, +0, -0).
    let mut v3 = 0u128;
    simd_set_lane(&mut v3, 32, 3, 0x7f80_0000);
    s.set_vr(3, v3);
    let mut v23 = 0u128;
    for i in 0..4u32 {
        let bits = if i % 2 == 0 { 0 } else { 0x8000_0000 };
        simd_set_lane(&mut v23, 32, i, bits);
    }
    s.set_vr(23, v23);
    s.fpsr = 0;
    simd(&mut s, &mut m, 0x6FA3_9AF3).unwrap(); // fmulx v19.4s, v23.4s, v3.s[3]
    for (i, want) in [0x4000_0000u64, 0xc000_0000, 0x4000_0000, 0xc000_0000]
        .iter()
        .enumerate()
    {
        assert_eq!(lane(s.vr(19), 32, i as u32), *want, "by-element lane {i}");
    }
    assert_eq!(s.fpsr, 0, "the special case raises no flags");
}

#[test]
fn fp16_vector_reciprocal_estimates() {
    let mut s = new_state();
    let mut m = mem();
    // qemu-aarch64 8.2.2 references: FRECPE of 3.0 -> 0x3554, 1.0 -> 0x3bfc, min subnormal
    // -> +inf; FRSQRTE of 3.0 -> 0x389c, 1.0 -> 0x3bfc, min subnormal -> 0x6bfc.
    for (lane, value) in [0x4200u64, 0x3C00, 0x0001, 0x0000].iter().enumerate() {
        s.set_z_lane(10, rox_a64::SveSize::H, lane as u32, *value);
    }
    simd(&mut s, &mut m, 0x4EF9_D95C).unwrap(); // frecpe v28.8h, v10.8h
    for (lane, want) in [0x3554u16, 0x3BFC, 0x7C00, 0x7C00].iter().enumerate() {
        assert_eq!(h16(s.vr(28), lane as u32), *want, "frecpe lane {lane}");
    }
    simd(&mut s, &mut m, 0x6EF9_D95C).unwrap(); // frsqrte v28.8h, v10.8h
    for (lane, want) in [0x389Cu16, 0x3BFC, 0x6BFC, 0x7C00].iter().enumerate() {
        assert_eq!(h16(s.vr(28), lane as u32), *want, "frsqrte lane {lane}");
    }
}

// ---------------------------------------------------------------------------------------------
// Known-gap round 2 regressions
// ---------------------------------------------------------------------------------------------

#[test]
fn scalar_fp16_fmax_fminnm_are_not_claimed_by_simd_int() {
    // 0x1EE0_4A95 (fmax h21, h20, h0) and 0x1EE0_78BF (fminnm h31, h5, h0) have size = 11
    // in bits 23:22. simd_int's two-register-miscellaneous mask leaves the size open, so these
    // words used to execute as integer unary operations instead of reaching fp16_scalar.
    let mut s = new_state();
    let mut m = mem();
    let mut v20 = 0u128;
    put16(&mut v20, 0, 0x1234);
    s.set_vr(20, v20);
    let mut v0 = 0u128;
    put16(&mut v0, 0, 0x5678);
    s.set_vr(0, v0);
    simd(&mut s, &mut m, 0x1EE0_4A95).unwrap(); // fmax h21, h20, h0
    assert_eq!(h16(s.vr(21), 0), 0x5678);

    let mut v5 = 0u128;
    put16(&mut v5, 0, 0x3C00); // 1.0
    s.set_vr(5, v5);
    let mut v0 = 0u128;
    put16(&mut v0, 0, 0x4000); // 2.0
    s.set_vr(0, v0);
    simd(&mut s, &mut m, 0x1EE0_78BF).unwrap(); // fminnm h31, h5, h0
    assert_eq!(h16(s.vr(31), 0), 0x3C00);
}

#[test]
fn frsqrts_halving_shares_the_multiply_add_rounding() {
    // (3 - a*b)/2 must round once. With FPCR.RMode = RZ the unhalved fused value overflows,
    // and rounding it before the halving returned max-half instead of max (qemu 8.2.2 agrees
    // with the single-rounding result).
    let rz = FpEnv {
        rm: RoundingMode::TowardZero,
        ..FpEnv::AARCH64_DEFAULT
    };
    let (h, _) = crate::frsqrts16(F16::from_bits(0xF839), F16::from_bits(0xEE83), rz);
    assert_eq!(h.to_bits(), 0xFBFF);
    let (s, _) = crate::frsqrts32(F32::from_bits(0x7F7F_FFFF), F32::from_bits(0x4000_0000), rz);
    assert_eq!(s.to_bits(), 0xFF7F_FFFE);
    let (d, _) = crate::frsqrts64(
        F64::from_bits(0x7FEF_FFFF_FFFF_FFFF),
        F64::from_bits(0x4000_0000_0000_0000),
        rz,
    );
    assert_eq!(d.to_bits(), 0xFFEF_FFFF_FFFF_FFFE);
}

#[test]
fn frsqrts_tiny_product_directed_correction_follows_the_product_sign() {
    use RoundingMode::*;
    // Both operands sit at the bottom of the format, so the exact result 1.5 - a*b/2 is one
    // representable step away from 1.5 and a directed mode must pick the side the *product*
    // lands on: positive just below 1.5, negative just above. Round-to-nearest already
    // returned 1.5. These are the qemu-aarch64 8.2.2 values for all four FPCR modes.
    let modes = [
        (NearestEven, 0x3e00u16, 0x3e00u16),
        (TowardPositive, 0x3e00, 0x3e01),
        (TowardNegative, 0x3dff, 0x3e00),
        (TowardZero, 0x3dff, 0x3e00),
        (Odd, 0x3dff, 0x3e01),
    ];
    let a = F16::from_bits(0x0001);
    let b = F16::from_bits(0x0001);
    let b_neg = F16::from_bits(0x8001);
    for &(rm, below, above) in &modes {
        let env = FpEnv {
            rm,
            ..FpEnv::AARCH64_DEFAULT
        };
        let (result, flags) = crate::frsqrts16(a, b, env);
        assert_eq!(result.to_bits(), below, "f16 positive product, {rm:?}");
        assert!(flags.contains(FpFlags::IXC), "f16 positive, {rm:?}");
        let (result, flags) = crate::frsqrts16(a, b_neg, env);
        assert_eq!(result.to_bits(), above, "f16 negative product, {rm:?}");
        assert!(flags.contains(FpFlags::IXC), "f16 negative, {rm:?}");
    }

    let f32_modes = [
        (NearestEven, 0x3fc0_0000u32, 0x3fc0_0000u32),
        (TowardPositive, 0x3fc0_0000, 0x3fc0_0001),
        (TowardNegative, 0x3fbf_ffff, 0x3fc0_0000),
        (TowardZero, 0x3fbf_ffff, 0x3fc0_0000),
        (Odd, 0x3fbf_ffff, 0x3fc0_0001),
    ];
    let a = F32::from_bits(0x0000_0001);
    let b = F32::from_bits(0x0000_0001);
    let b_neg = F32::from_bits(0x8000_0001);
    for &(rm, below, above) in &f32_modes {
        let env = FpEnv {
            rm,
            ..FpEnv::AARCH64_DEFAULT
        };
        let (result, flags) = crate::frsqrts32(a, b, env);
        assert_eq!(result.to_bits(), below, "f32 positive product, {rm:?}");
        assert!(flags.contains(FpFlags::IXC), "f32 positive, {rm:?}");
        let (result, flags) = crate::frsqrts32(a, b_neg, env);
        assert_eq!(result.to_bits(), above, "f32 negative product, {rm:?}");
        assert!(flags.contains(FpFlags::IXC), "f32 negative, {rm:?}");
    }

    let f64_modes = [
        (
            NearestEven,
            0x3ff8_0000_0000_0000u64,
            0x3ff8_0000_0000_0000u64,
        ),
        (TowardPositive, 0x3ff8_0000_0000_0000, 0x3ff8_0000_0000_0001),
        (TowardNegative, 0x3ff7_ffff_ffff_ffff, 0x3ff8_0000_0000_0000),
        (TowardZero, 0x3ff7_ffff_ffff_ffff, 0x3ff8_0000_0000_0000),
        (Odd, 0x3ff7_ffff_ffff_ffff, 0x3ff8_0000_0000_0001),
    ];
    let a = F64::from_bits(0x0002_0002_dbd8_c7d4);
    let b = F64::from_bits(0x0000_0002_6df7_57e9);
    let b_neg = F64::from_bits(0x8000_0002_6df7_57e9);
    for &(rm, below, above) in &f64_modes {
        let env = FpEnv {
            rm,
            ..FpEnv::AARCH64_DEFAULT
        };
        let (result, flags) = crate::frsqrts64(a, b, env);
        assert_eq!(result.to_bits(), below, "f64 positive product, {rm:?}");
        assert!(flags.contains(FpFlags::IXC), "f64 positive, {rm:?}");
        let (result, flags) = crate::frsqrts64(a, b_neg, env);
        assert_eq!(result.to_bits(), above, "f64 negative product, {rm:?}");
        assert!(flags.contains(FpFlags::IXC), "f64 negative, {rm:?}");
    }
}

#[test]
fn fmaxv_reduction_uses_the_architectural_tree_order() {
    // Reduce() is a balanced tree, not a left fold: lane 0 is a quiet NaN, lane 1 -inf,
    // lane 2 a signalling NaN. The tree pairs (0,1) and (2,3) first, so the first quiet NaN
    // (0xFFFB) wins the final FPProcessNaNs; a left fold would quiet the lane-2 sNaN (0x7EB9).
    let mut s = new_state();
    let mut m = mem();
    let mut v15 = 0u128;
    put16(&mut v15, 0, 0xFFFB); // quiet NaN
    put16(&mut v15, 1, 0xFC00); // -inf
    put16(&mut v15, 2, 0x7CB9); // signalling NaN
    put16(&mut v15, 3, 0xFC00); // -inf
    for lane in 4..8u32 {
        put16(&mut v15, lane, 0xFC00);
    }
    s.set_vr(15, v15);
    simd(&mut s, &mut m, 0x4E30_F9E7).unwrap(); // fmaxv h7, v15.8h
    assert_eq!(h16(s.vr(7), 0), 0xFFFB);
    assert_ne!(s.fpsr & (1 << 0), 0, "the sNaN operand raises IOC");
}

#[test]
fn fmla_zero_times_infinity_still_raises_invalid() {
    // 0 * inf is NaN even though the addend is zero: the exact-zero sign shortcut must not
    // swallow the Invalid Operation flag.
    let mut s = new_state();
    let mut m = mem();
    let mut v6 = 0u128;
    let mut v13 = 0u128;
    for lane in 0..4u32 {
        simd_set_lane(&mut v6, 32, lane, u64::from(0x7F80_0000u32)); // +inf
        simd_set_lane(&mut v13, 32, lane, 0); // +0
    }
    s.set_vr(6, v6);
    s.set_vr(13, v13);
    s.set_vr(20, 0);
    simd(&mut s, &mut m, 0x4E2D_CCD4).unwrap(); // fmla v20.4s, v6.4s, v13.4s
    assert!(lane_f32_is_nan(s.vr(20), 0));
    assert_ne!(s.fpsr & (1 << 0), 0, "0 * inf raises IOC");
}

fn lane_f32_is_nan(value: u128, index: u32) -> bool {
    let bits = lane(value, 32, index) as u32;
    bits & 0x7F80_0000 == 0x7F80_0000 && bits & 0x007F_FFFF != 0
}
