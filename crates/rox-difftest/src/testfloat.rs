//! Berkeley TestFloat vector harness for rox-softfloat.
//!
//! TestFloat's testfloat_gen writes one line per case: the operands, the expected result and the
//! expected exception flags, all in hexadecimal. This module maps those function names onto
//! rox-softfloat operations, replays every line through the soft-float core, and compares the
//! result bits and the exception flags.
//!
//! The expected flags use SoftFloat's numbering (inexact=1, underflow=2, overflow=4,
//! infinite=8, invalid=16), which is translated to the AArch64 FPSR flag bits. SoftFloat has no
//! input-denormal status; these vectors run with FPCR.FZ=0, where AArch64 does not raise IDC, but
//! IDC is still excluded from the equality test so an FZ=1 variant can be replayed.
//!
//! Two SoftFloat/AArch64 reference differences are accepted, and only when the flags match and
//! rox returns the architectural value:
//!
//! * NaN selection and default-NaN sign. IEEE 754 allows an implementation to choose either
//!   quiet NaN payload, and the Arm default NaN has the opposite sign from SoftFloat's. A
//!   differing result is accepted only when both results are NaN and the actual result is quiet.
//! * Invalid float-to-integer conversions. SoftFloat returns an indefinite value while AArch64
//!   returns 0 for NaN and saturates to the minimum or maximum. The exact AArch64 value is
//!   required, so a wrong rox saturation still fails.
//!
//! Everything else is compared strictly by bit pattern.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rox_softfloat::{F32, F64, FpEnv, FpFlags, IntRound, RoundingMode};

/// SoftFloat exception flag: inexact.
pub const TF_IXC: u8 = 1;
/// SoftFloat exception flag: underflow.
pub const TF_UFC: u8 = 2;
/// SoftFloat exception flag: overflow.
pub const TF_OFC: u8 = 4;
/// SoftFloat exception flag: divide by zero (infinite in SoftFloat's naming).
pub const TF_DZC: u8 = 8;
/// SoftFloat exception flag: invalid operation.
pub const TF_IOC: u8 = 16;

/// Translate a SoftFloat exception byte into rox-softfloat flags.
pub fn flags_from_testfloat(bits: u8) -> FpFlags {
    let mut flags = FpFlags::empty();
    if bits & TF_IXC != 0 {
        flags |= FpFlags::IXC;
    }
    if bits & TF_UFC != 0 {
        flags |= FpFlags::UFC;
    }
    if bits & TF_OFC != 0 {
        flags |= FpFlags::OFC;
    }
    if bits & TF_DZC != 0 {
        flags |= FpFlags::DZC;
    }
    if bits & TF_IOC != 0 {
        flags |= FpFlags::IOC;
    }
    flags
}

/// Floating-point format of a TestFloat operand or result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    /// binary32.
    F32,
    /// binary64.
    F64,
}

/// Integer width and signedness of a conversion operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntFmt {
    /// signed 32-bit.
    I32,
    /// signed 64-bit.
    I64,
    /// unsigned 32-bit.
    U32,
    /// unsigned 64-bit.
    U64,
}

/// The binary operations exercised by the harness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bin {
    /// addition.
    Add,
    /// subtraction.
    Sub,
    /// multiplication.
    Mul,
    /// division.
    Div,
}

/// One TestFloat operation mapped to a rox-softfloat entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// A binary arithmetic operation.
    Bin(Fmt, Bin),
    /// Square root.
    Sqrt(Fmt),
    /// Fused multiply-add.
    Fma(Fmt),
    /// A float-to-float conversion.
    Convert(Fmt, Fmt),
    /// FRINTN/P/M/Z/A according to the vector file's rounding tag.
    Round(Fmt),
    /// A float-to-integer conversion with a fixed rounding direction.
    ToInt(Fmt, IntFmt, IntRound),
    /// An integer-to-float conversion rounded by FPCR.RMode.
    FromInt(IntFmt, Fmt),
}

impl Op {
    /// The TestFloat function name this operation was generated from.
    pub fn testfloat_name(self) -> &'static str {
        match self {
            Op::Bin(Fmt::F32, Bin::Add) => "f32_add",
            Op::Bin(Fmt::F32, Bin::Sub) => "f32_sub",
            Op::Bin(Fmt::F32, Bin::Mul) => "f32_mul",
            Op::Bin(Fmt::F32, Bin::Div) => "f32_div",
            Op::Bin(Fmt::F64, Bin::Add) => "f64_add",
            Op::Bin(Fmt::F64, Bin::Sub) => "f64_sub",
            Op::Bin(Fmt::F64, Bin::Mul) => "f64_mul",
            Op::Bin(Fmt::F64, Bin::Div) => "f64_div",
            Op::Sqrt(Fmt::F32) => "f32_sqrt",
            Op::Sqrt(Fmt::F64) => "f64_sqrt",
            Op::Fma(Fmt::F32) => "f32_mulAdd",
            Op::Fma(Fmt::F64) => "f64_mulAdd",
            Op::Convert(Fmt::F32, Fmt::F64) => "f32_to_f64",
            Op::Convert(Fmt::F64, Fmt::F32) => "f64_to_f32",
            Op::Convert(..) => "convert",
            Op::Round(Fmt::F32) => "f32_roundToInt",
            Op::Round(Fmt::F64) => "f64_roundToInt",
            Op::ToInt(Fmt::F32, IntFmt::I32, _) => "f32_to_i32",
            Op::ToInt(Fmt::F32, IntFmt::I64, _) => "f32_to_i64",
            Op::ToInt(Fmt::F32, IntFmt::U32, _) => "f32_to_ui32",
            Op::ToInt(Fmt::F32, IntFmt::U64, _) => "f32_to_ui64",
            Op::ToInt(Fmt::F64, IntFmt::I32, _) => "f64_to_i32",
            Op::ToInt(Fmt::F64, IntFmt::I64, _) => "f64_to_i64",
            Op::ToInt(Fmt::F64, IntFmt::U32, _) => "f64_to_ui32",
            Op::ToInt(Fmt::F64, IntFmt::U64, _) => "f64_to_ui64",
            Op::FromInt(IntFmt::I32, Fmt::F32) => "i32_to_f32",
            Op::FromInt(IntFmt::I64, Fmt::F32) => "i64_to_f32",
            Op::FromInt(IntFmt::U32, Fmt::F32) => "ui32_to_f32",
            Op::FromInt(IntFmt::U64, Fmt::F32) => "ui64_to_f32",
            Op::FromInt(IntFmt::I32, Fmt::F64) => "i32_to_f64",
            Op::FromInt(IntFmt::I64, Fmt::F64) => "i64_to_f64",
            Op::FromInt(IntFmt::U32, Fmt::F64) => "ui32_to_f64",
            Op::FromInt(IntFmt::U64, Fmt::F64) => "ui64_to_f64",
        }
    }

    /// The number of operand columns before the result in a vector line.
    pub fn arity(self) -> usize {
        match self {
            Op::Bin(..) => 2,
            Op::Fma(_) => 3,
            _ => 1,
        }
    }

    /// The floating-point format of operand index, when it is a floating-point operand.
    pub fn operand_format(self, index: usize) -> Option<Fmt> {
        match self {
            Op::Bin(fmt, _) | Op::Sqrt(fmt) | Op::Fma(fmt) | Op::Round(fmt) => {
                if index < self.arity() {
                    Some(fmt)
                } else {
                    None
                }
            }
            Op::Convert(from, _) | Op::ToInt(from, _, _) => {
                if index == 0 {
                    Some(from)
                } else {
                    None
                }
            }
            Op::FromInt(..) => None,
        }
    }

    /// The integer format of operand index, when it is an integer operand.
    pub fn int_operand_format(self, index: usize) -> Option<IntFmt> {
        match self {
            Op::FromInt(int, _) if index == 0 => Some(int),
            _ => None,
        }
    }

    /// The floating-point format of the result, if the result is floating point.
    pub fn float_result(self) -> Option<Fmt> {
        match self {
            Op::Bin(fmt, _)
            | Op::Sqrt(fmt)
            | Op::Fma(fmt)
            | Op::Round(fmt)
            | Op::FromInt(_, fmt) => Some(fmt),
            Op::Convert(_, fmt) => Some(fmt),
            Op::ToInt(..) => None,
        }
    }
}

/// Parse a TestFloat function name.
pub fn parse_op(name: &str) -> Option<Op> {
    Some(match name {
        "f32_add" => Op::Bin(Fmt::F32, Bin::Add),
        "f32_sub" => Op::Bin(Fmt::F32, Bin::Sub),
        "f32_mul" => Op::Bin(Fmt::F32, Bin::Mul),
        "f32_div" => Op::Bin(Fmt::F32, Bin::Div),
        "f64_add" => Op::Bin(Fmt::F64, Bin::Add),
        "f64_sub" => Op::Bin(Fmt::F64, Bin::Sub),
        "f64_mul" => Op::Bin(Fmt::F64, Bin::Mul),
        "f64_div" => Op::Bin(Fmt::F64, Bin::Div),
        "f32_sqrt" => Op::Sqrt(Fmt::F32),
        "f64_sqrt" => Op::Sqrt(Fmt::F64),
        "f32_mulAdd" => Op::Fma(Fmt::F32),
        "f64_mulAdd" => Op::Fma(Fmt::F64),
        "f32_to_f64" => Op::Convert(Fmt::F32, Fmt::F64),
        "f64_to_f32" => Op::Convert(Fmt::F64, Fmt::F32),
        "f32_roundToInt" => Op::Round(Fmt::F32),
        "f64_roundToInt" => Op::Round(Fmt::F64),
        "f32_to_i32" => Op::ToInt(Fmt::F32, IntFmt::I32, IntRound::NearestEven),
        "f32_to_i32_r_minMag" => Op::ToInt(Fmt::F32, IntFmt::I32, IntRound::TowardZero),
        "f32_to_i64" => Op::ToInt(Fmt::F32, IntFmt::I64, IntRound::NearestEven),
        "f32_to_i64_r_minMag" => Op::ToInt(Fmt::F32, IntFmt::I64, IntRound::TowardZero),
        "f32_to_ui32" => Op::ToInt(Fmt::F32, IntFmt::U32, IntRound::NearestEven),
        "f32_to_ui32_r_minMag" => Op::ToInt(Fmt::F32, IntFmt::U32, IntRound::TowardZero),
        "f32_to_ui64" => Op::ToInt(Fmt::F32, IntFmt::U64, IntRound::NearestEven),
        "f32_to_ui64_r_minMag" => Op::ToInt(Fmt::F32, IntFmt::U64, IntRound::TowardZero),
        "f64_to_i32" => Op::ToInt(Fmt::F64, IntFmt::I32, IntRound::NearestEven),
        "f64_to_i32_r_minMag" => Op::ToInt(Fmt::F64, IntFmt::I32, IntRound::TowardZero),
        "f64_to_i64" => Op::ToInt(Fmt::F64, IntFmt::I64, IntRound::NearestEven),
        "f64_to_i64_r_minMag" => Op::ToInt(Fmt::F64, IntFmt::I64, IntRound::TowardZero),
        "f64_to_ui32" => Op::ToInt(Fmt::F64, IntFmt::U32, IntRound::NearestEven),
        "f64_to_ui32_r_minMag" => Op::ToInt(Fmt::F64, IntFmt::U32, IntRound::TowardZero),
        "f64_to_ui64" => Op::ToInt(Fmt::F64, IntFmt::U64, IntRound::NearestEven),
        "f64_to_ui64_r_minMag" => Op::ToInt(Fmt::F64, IntFmt::U64, IntRound::TowardZero),
        "i32_to_f32" => Op::FromInt(IntFmt::I32, Fmt::F32),
        "i64_to_f32" => Op::FromInt(IntFmt::I64, Fmt::F32),
        "ui32_to_f32" => Op::FromInt(IntFmt::U32, Fmt::F32),
        "ui64_to_f32" => Op::FromInt(IntFmt::U64, Fmt::F32),
        "i32_to_f64" => Op::FromInt(IntFmt::I32, Fmt::F64),
        "i64_to_f64" => Op::FromInt(IntFmt::I64, Fmt::F64),
        "ui32_to_f64" => Op::FromInt(IntFmt::U32, Fmt::F64),
        "ui64_to_f64" => Op::FromInt(IntFmt::U64, Fmt::F64),
        _ => return None,
    })
}

/// Parse a rounding-mode tag used in vector file names.
pub fn parse_rm_tag(tag: &str) -> Option<RoundingMode> {
    Some(match tag {
        "rne" => RoundingMode::NearestEven,
        "rtz" => RoundingMode::TowardZero,
        "rtp" => RoundingMode::TowardPositive,
        "rtn" => RoundingMode::TowardNegative,
        // TestFloat's -rnear_maxMag only applies to roundToInt, where the integer rounding is
        // ties-away-from-zero. The FPCR environment still reports round-to-nearest.
        "rna" => RoundingMode::NearestEven,
        _ => return None,
    })
}

/// The integer rounding direction selected by a vector file's rounding tag.
pub fn int_round_for_tag(tag: &str) -> Option<IntRound> {
    Some(match tag {
        "rne" => IntRound::NearestEven,
        "rtz" => IntRound::TowardZero,
        "rtp" => IntRound::TowardPositive,
        "rtn" => IntRound::TowardNegative,
        "rna" => IntRound::Away,
        _ => return None,
    })
}

fn f32_bits(v: F32) -> u64 {
    u64::from(v.to_bits())
}

fn f64_bits(v: F64) -> u64 {
    v.to_bits()
}

/// Execute one case and return the result bits and exception flags.
fn eval(op: Op, tag: &str, inputs: &[u64]) -> (u64, FpFlags) {
    let rm = parse_rm_tag(tag).expect("validated rounding tag");
    let env = FpEnv::with_rm(rm);
    match op {
        Op::Bin(Fmt::F32, bin) => {
            let a = F32::from_bits(inputs[0] as u32);
            let b = F32::from_bits(inputs[1] as u32);
            let (v, f) = match bin {
                Bin::Add => a.add(b, env),
                Bin::Sub => a.sub(b, env),
                Bin::Mul => a.mul(b, env),
                Bin::Div => a.div(b, env),
            };
            (f32_bits(v), f)
        }
        Op::Bin(Fmt::F64, bin) => {
            let a = F64::from_bits(inputs[0]);
            let b = F64::from_bits(inputs[1]);
            let (v, f) = match bin {
                Bin::Add => a.add(b, env),
                Bin::Sub => a.sub(b, env),
                Bin::Mul => a.mul(b, env),
                Bin::Div => a.div(b, env),
            };
            (f64_bits(v), f)
        }
        Op::Sqrt(Fmt::F32) => {
            let (v, f) = F32::from_bits(inputs[0] as u32).sqrt(env);
            (f32_bits(v), f)
        }
        Op::Sqrt(Fmt::F64) => {
            let (v, f) = F64::from_bits(inputs[0]).sqrt(env);
            (f64_bits(v), f)
        }
        Op::Fma(Fmt::F32) => {
            let a = F32::from_bits(inputs[0] as u32);
            let b = F32::from_bits(inputs[1] as u32);
            let c = F32::from_bits(inputs[2] as u32);
            let (v, f) = a.fma(b, c, env);
            (f32_bits(v), f)
        }
        Op::Fma(Fmt::F64) => {
            let a = F64::from_bits(inputs[0]);
            let b = F64::from_bits(inputs[1]);
            let c = F64::from_bits(inputs[2]);
            let (v, f) = a.fma(b, c, env);
            (f64_bits(v), f)
        }
        Op::Convert(Fmt::F32, Fmt::F64) => {
            let (v, f) = F32::from_bits(inputs[0] as u32).to_f64(env);
            (f64_bits(v), f)
        }
        Op::Convert(Fmt::F64, Fmt::F32) => {
            let (v, f) = F64::from_bits(inputs[0]).to_f32(env);
            (f32_bits(v), f)
        }
        Op::Round(fmt) => {
            let mode = int_round_for_tag(tag).expect("validated rounding tag");
            match fmt {
                Fmt::F32 => {
                    let (v, f) =
                        F32::from_bits(inputs[0] as u32).round_to_integral(mode, false, env);
                    (f32_bits(v), f)
                }
                Fmt::F64 => {
                    let (v, f) = F64::from_bits(inputs[0]).round_to_integral(mode, false, env);
                    (f64_bits(v), f)
                }
            }
        }
        Op::ToInt(fmt, int, round) => match (fmt, int) {
            (Fmt::F32, IntFmt::I32) => {
                let (v, f) = F32::from_bits(inputs[0] as u32).to_i32(round, env);
                (u64::from(v as u32), f)
            }
            (Fmt::F32, IntFmt::I64) => {
                let (v, f) = F32::from_bits(inputs[0] as u32).to_i64(round, env);
                (v as u64, f)
            }
            (Fmt::F32, IntFmt::U32) => {
                let (v, f) = F32::from_bits(inputs[0] as u32).to_u32(round, env);
                (u64::from(v), f)
            }
            (Fmt::F32, IntFmt::U64) => {
                let (v, f) = F32::from_bits(inputs[0] as u32).to_u64(round, env);
                (v, f)
            }
            (Fmt::F64, IntFmt::I32) => {
                let (v, f) = F64::from_bits(inputs[0]).to_i32(round, env);
                (u64::from(v as u32), f)
            }
            (Fmt::F64, IntFmt::I64) => {
                let (v, f) = F64::from_bits(inputs[0]).to_i64(round, env);
                (v as u64, f)
            }
            (Fmt::F64, IntFmt::U32) => {
                let (v, f) = F64::from_bits(inputs[0]).to_u32(round, env);
                (u64::from(v), f)
            }
            (Fmt::F64, IntFmt::U64) => {
                let (v, f) = F64::from_bits(inputs[0]).to_u64(round, env);
                (v, f)
            }
        },
        Op::FromInt(int, Fmt::F32) => {
            let (v, f) = match int {
                IntFmt::I32 => F32::from_i32(inputs[0] as u32 as i32, env),
                IntFmt::I64 => F32::from_i64(inputs[0] as i64, env),
                IntFmt::U32 => F32::from_u32(inputs[0] as u32, env),
                IntFmt::U64 => F32::from_u64(inputs[0], env),
            };
            (f32_bits(v), f)
        }
        Op::FromInt(int, Fmt::F64) => {
            let (v, f) = match int {
                IntFmt::I32 => F64::from_i32(inputs[0] as u32 as i32, env),
                IntFmt::I64 => F64::from_i64(inputs[0] as i64, env),
                IntFmt::U32 => F64::from_u32(inputs[0] as u32, env),
                IntFmt::U64 => F64::from_u64(inputs[0], env),
            };
            (f64_bits(v), f)
        }
        Op::Convert(..) => unreachable!("unsupported float conversion"),
    }
}

fn is_nan(fmt: Fmt, bits: u64) -> bool {
    match fmt {
        Fmt::F32 => bits & 0x7fff_ffff > 0x7f80_0000,
        Fmt::F64 => bits & 0x7fff_ffff_ffff_ffff > 0x7ff0_0000_0000_0000,
    }
}

fn is_inf(fmt: Fmt, bits: u64) -> bool {
    match fmt {
        Fmt::F32 => bits & 0x7fff_ffff == 0x7f80_0000,
        Fmt::F64 => bits & 0x7fff_ffff_ffff_ffff == 0x7ff0_0000_0000_0000,
    }
}

#[allow(dead_code)]
fn is_quiet_nan(fmt: Fmt, bits: u64) -> bool {
    match fmt {
        Fmt::F32 => bits & 0x7fff_ffff > 0x7f80_0000 && bits & 0x0040_0000 != 0,
        Fmt::F64 => {
            bits & 0x7fff_ffff_ffff_ffff > 0x7ff0_0000_0000_0000
                && bits & 0x0008_0000_0000_0000 != 0
        }
    }
}

/// The AArch64 result of an invalid float-to-integer conversion: 0 for NaN, the signed
/// minimum for a negative overflow, and the maximum for a positive overflow.
#[allow(dead_code)]
fn arm_invalid_int(fmt: Fmt, int: IntFmt, bits: u64) -> u64 {
    let negative = match fmt {
        Fmt::F32 => bits & 0x8000_0000 != 0,
        Fmt::F64 => bits & 0x8000_0000_0000_0000 != 0,
    };
    if is_nan(fmt, bits) {
        return 0;
    }
    match int {
        IntFmt::I32 => {
            if negative {
                0x8000_0000
            } else {
                0x7fff_ffff
            }
        }
        IntFmt::I64 => {
            if negative {
                0x8000_0000_0000_0000
            } else {
                0x7fff_ffff_ffff_ffff
            }
        }
        IntFmt::U32 => {
            if negative {
                0
            } else {
                0xffff_ffff
            }
        }
        IntFmt::U64 => {
            if negative {
                0
            } else {
                0xffff_ffff_ffff_ffff
            }
        }
    }
}

fn is_subnormal(fmt: Fmt, bits: u64) -> bool {
    match fmt {
        Fmt::F32 => bits & 0x7f80_0000 == 0 && bits & 0x007f_ffff != 0,
        Fmt::F64 => bits & 0x7ff0_0000_0000_0000 == 0 && bits & 0x000f_ffff_ffff_ffff != 0,
    }
}

/// Per-file coverage and pass/fail counters.
#[derive(Clone, Debug, Default)]
pub struct FileStats {
    /// Vector file name.
    pub file: String,
    /// TestFloat operation name.
    pub op: String,
    /// Rounding-mode tag from the file name.
    pub rm: String,
    /// Number of cases replayed.
    pub cases: u64,
    /// Cases whose result bits and flags both match.
    pub pass: u64,
    /// Result differed, flags matched.
    pub fail_result: u64,
    /// Result matched, flags differed.
    pub fail_flags: u64,
    /// Both differed.
    pub fail_both: u64,
    /// Mismatches where both expected and actual results are quiet NaN (allowed payload choice).
    pub nan_variation: u64,
    /// Float-to-integer invalid cases where rox returns the AArch64 saturation value and
    /// SoftFloat expects its own indefinite value.
    pub int_conversion_variation: u64,
    /// Cases where rox raised IDC (excluded from the flag comparison).
    pub idc: u64,
    /// Cases with a NaN operand.
    pub input_nan: u64,
    /// Cases with an infinity operand.
    pub input_inf: u64,
    /// Cases with a subnormal operand.
    pub input_subnormal: u64,
    /// Cases with a zero operand.
    pub input_zero: u64,
    /// Cases with an integer zero operand.
    pub int_zero: u64,
    /// Cases with an integer operand whose sign bit is set.
    pub int_negative: u64,
    /// Cases with an integer operand equal to the format's minimum or maximum.
    pub int_extreme: u64,
    /// Cases whose expected flags include IOC.
    pub flag_ioc: u64,
    /// Cases whose expected flags include DZC.
    pub flag_dzc: u64,
    /// Cases whose expected flags include OFC.
    pub flag_ofc: u64,
    /// Cases whose expected flags include UFC.
    pub flag_ufc: u64,
    /// Cases whose expected flags include IXC.
    pub flag_ixc: u64,
}

impl FileStats {
    /// Cases that did not fully pass.
    pub fn fail(&self) -> u64 {
        self.fail_result + self.fail_flags + self.fail_both
    }
}

/// A completed harness run.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Per-vector-file counters, in file-name order.
    pub files: Vec<FileStats>,
    /// The first max_report mismatches, formatted for a human.
    pub mismatches: Vec<String>,
    /// Number of mismatches omitted from mismatches.
    pub omitted_mismatches: u64,
}

impl Report {
    /// Total replayed cases.
    pub fn cases(&self) -> u64 {
        self.files.iter().map(|f| f.cases).sum()
    }

    /// Total passing cases.
    pub fn pass(&self) -> u64 {
        self.files.iter().map(|f| f.pass).sum()
    }

    /// Total failing cases.
    pub fn fail(&self) -> u64 {
        self.files.iter().map(|f| f.fail()).sum()
    }

    /// Total cases where both results are NaN but their bits differ.
    pub fn nan_variation(&self) -> u64 {
        self.files.iter().map(|f| f.nan_variation).sum()
    }

    /// Total invalid float-to-integer cases that use the AArch64 saturation convention.
    pub fn int_conversion_variation(&self) -> u64 {
        self.files.iter().map(|f| f.int_conversion_variation).sum()
    }
}

fn operand_width(op: Op, index: usize) -> usize {
    if let Some(fmt) = op.operand_format(index) {
        return match fmt {
            Fmt::F32 => 8,
            Fmt::F64 => 16,
        };
    }
    match op.int_operand_format(index) {
        Some(IntFmt::I32 | IntFmt::U32) => 8,
        _ => 16,
    }
}

fn result_width(op: Op) -> usize {
    match op {
        Op::ToInt(_, IntFmt::I32 | IntFmt::U32, _) => 8,
        Op::ToInt(..) => 16,
        Op::FromInt(_, Fmt::F32) => 8,
        Op::FromInt(_, Fmt::F64) => 16,
        Op::Convert(Fmt::F32, Fmt::F64) => 16,
        Op::Convert(..) => 8,
        Op::Bin(Fmt::F32, _) | Op::Sqrt(Fmt::F32) | Op::Fma(Fmt::F32) | Op::Round(Fmt::F32) => 8,
        Op::Bin(Fmt::F64, _) | Op::Sqrt(Fmt::F64) | Op::Fma(Fmt::F64) | Op::Round(Fmt::F64) => 16,
    }
}

fn parse_vector_file(
    path: &Path,
    name: &str,
    op: Op,
    tag: &str,
    max_report: usize,
) -> Result<(FileStats, Vec<String>, u64), String> {
    let file = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("{}: non-UTF-8 file name", path.display()))?;
    let mut stats = FileStats {
        file: file.to_string(),
        op: name.to_string(),
        rm: tag.to_string(),
        ..FileStats::default()
    };
    parse_rm_tag(tag)
        .ok_or_else(|| format!("{}: unknown rounding-mode tag {tag:?}", path.display()))?;
    let fh = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader = BufReader::new(fh);
    let arity = op.arity();
    let mut mismatches = Vec::new();
    let mut omitted = 0u64;
    for (lineno, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("{}: {}", path.display(), e))?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut values = [0u64; 5];
        let mut count = 0usize;
        for token in line.split_whitespace() {
            if count == values.len() {
                return Err(format!(
                    "{}:{}: too many columns",
                    path.display(),
                    lineno + 1
                ));
            }
            values[count] = u64::from_str_radix(token, 16).map_err(|_| {
                format!(
                    "{}:{}: non-hex column {token:?}",
                    path.display(),
                    lineno + 1
                )
            })?;
            count += 1;
        }
        if count != arity + 2 {
            return Err(format!(
                "{}:{}: expected {} columns, found {}",
                path.display(),
                lineno + 1,
                arity + 2,
                count
            ));
        }
        let expected_bits = values[arity];
        let expected_flags = flags_from_testfloat(values[arity + 1] as u8);
        let (actual_bits, actual_flags) = eval(op, tag, &values[..arity]);
        let actual_masked = FpFlags::from_bits_truncate(actual_flags.bits() & !FpFlags::IDC.bits());

        stats.cases += 1;
        if actual_flags.contains(FpFlags::IDC) {
            stats.idc += 1;
        }
        let tf_flags = values[arity + 1] as u8;
        for (bit, counter) in [
            (TF_IOC, &mut stats.flag_ioc),
            (TF_DZC, &mut stats.flag_dzc),
            (TF_OFC, &mut stats.flag_ofc),
            (TF_UFC, &mut stats.flag_ufc),
            (TF_IXC, &mut stats.flag_ixc),
        ] {
            if tf_flags & bit != 0 {
                *counter += 1;
            }
        }
        for (index, value) in values.iter().copied().enumerate().take(arity) {
            if let Some(fmt) = op.operand_format(index) {
                let bits = value;
                if is_nan(fmt, bits) {
                    stats.input_nan += 1;
                }
                if is_inf(fmt, bits) {
                    stats.input_inf += 1;
                }
                if is_subnormal(fmt, bits) {
                    stats.input_subnormal += 1;
                }
                if bits & 0x7fff_ffff_ffff_ffff == 0 {
                    stats.input_zero += 1;
                }
            } else if let Some(int) = op.int_operand_format(index) {
                let bits = value;
                if bits == 0 {
                    stats.int_zero += 1;
                }
                if match int {
                    IntFmt::I32 => bits & 0x8000_0000 != 0,
                    IntFmt::I64 => bits & 0x8000_0000_0000_0000 != 0,
                    IntFmt::U32 | IntFmt::U64 => false,
                } {
                    stats.int_negative += 1;
                }
                if match int {
                    IntFmt::I32 => bits == 0x7fff_ffff || bits == 0x8000_0000,
                    IntFmt::I64 => bits == 0x7fff_ffff_ffff_ffff || bits == 0x8000_0000_0000_0000,
                    IntFmt::U32 => bits == 0xffff_ffff,
                    IntFmt::U64 => bits == 0xffff_ffff_ffff_ffff,
                } {
                    stats.int_extreme += 1;
                }
            }
        }

        let flags_ok = actual_masked == expected_flags;
        let result_ok = actual_bits == expected_bits;
        let result_fmt = op.float_result();
        let both_nan = match result_fmt {
            Some(fmt) => is_nan(fmt, expected_bits) && is_nan(fmt, actual_bits),
            None => false,
        };
        let quiet_nan = match result_fmt {
            Some(fmt) => both_nan && is_quiet_nan(fmt, actual_bits),
            None => false,
        };
        if quiet_nan {
            stats.nan_variation += 1;
        }
        // SoftFloat's invalid float-to-integer result is its indefinite value, while AArch64
        // saturates. Accept only the exact AArch64 saturation value, with matching flags, so a
        // wrong rox value still fails.
        let int_variation = match op {
            Op::ToInt(fmt, int, _) if expected_flags.contains(FpFlags::IOC) && flags_ok => {
                actual_bits == arm_invalid_int(fmt, int, values[0])
            }
            _ => false,
        };
        if int_variation {
            stats.int_conversion_variation += 1;
        }
        if (flags_ok && (result_ok || quiet_nan)) || int_variation {
            stats.pass += 1;
            continue;
        }
        match (result_ok, flags_ok) {
            (false, true) => stats.fail_result += 1,
            (true, false) => stats.fail_flags += 1,
            _ => stats.fail_both += 1,
        }
        if mismatches.len() < max_report {
            let inputs = values[..arity]
                .iter()
                .enumerate()
                .map(|(i, v)| format!("{v:0width$x}", width = operand_width(op, i)))
                .collect::<Vec<_>>()
                .join(" ");
            mismatches.push(format!(
                "{}:{} {} {}: {} -> expected 0x{expected_bits:0width$x} {:?}, got 0x{actual_bits:0width$x} {:?}{}",
                file,
                lineno + 1,
                name,
                tag,
                inputs,
                expected_flags,
                actual_flags,
                if both_nan { " [both NaN]" } else { "" },
                width = result_width(op),
            ));
        } else {
            omitted += 1;
        }
    }
    Ok((stats, mismatches, omitted))
}

/// Replay every .vec file in dir.
pub fn run_vectors(dir: &Path, max_report: usize) -> Result<Report, String> {
    let mut files = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|s| s.to_str()) == Some("vec"))
        .collect::<Vec<_>>();
    files.sort();
    if files.is_empty() {
        return Err(format!("{}: no .vec files", dir.display()));
    }
    let mut report = Report::default();
    for path in files {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("{}: non-UTF-8 file name", path.display()))?;
        let (name, tag) = stem
            .rsplit_once('.')
            .ok_or_else(|| format!("{}: expected <function>.<rm>.vec", path.display()))?;
        let op = parse_op(name)
            .ok_or_else(|| format!("{}: unknown TestFloat function {name:?}", path.display()))?;
        let (stats, mut mismatches, omitted) = parse_vector_file(&path, name, op, tag, max_report)?;
        report.files.push(stats);
        report.mismatches.append(&mut mismatches);
        report.omitted_mismatches += omitted;
    }
    Ok(report)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn generated_at() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{secs}")
}

fn write_coverage_csv(path: &Path, report: &Report) -> Result<(), String> {
    let mut out = String::new();
    out.push_str("file,op,rm,cases,pass,fail_result,fail_flags,fail_both,nan_variation,int_conversion_variation,idc,input_nan,input_inf,input_subnormal,input_zero,int_zero,int_negative,int_extreme,flag_ioc,flag_dzc,flag_ofc,flag_ufc,flag_ixc\n");
    for f in &report.files {
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            f.file,
            f.op,
            f.rm,
            f.cases,
            f.pass,
            f.fail_result,
            f.fail_flags,
            f.fail_both,
            f.nan_variation,
            f.int_conversion_variation,
            f.idc,
            f.input_nan,
            f.input_inf,
            f.input_subnormal,
            f.input_zero,
            f.int_zero,
            f.int_negative,
            f.int_extreme,
            f.flag_ioc,
            f.flag_dzc,
            f.flag_ofc,
            f.flag_ufc,
            f.flag_ixc
        );
    }
    fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

/// Aggregate counters for one operation across rounding modes.
#[derive(Clone, Debug, Default)]
pub struct OpStats {
    /// TestFloat operation name.
    pub op: String,
    /// Vector files aggregated.
    pub files: u64,
    /// Cases.
    pub cases: u64,
    /// Passing cases.
    pub pass: u64,
    /// Failing cases.
    pub fail: u64,
    /// NaN-bit variations.
    pub nan_variation: u64,
    /// Invalid float-to-integer conversions that used the AArch64 saturation value.
    pub int_conversion_variation: u64,
    /// IOC coverage.
    pub flag_ioc: u64,
    /// DZC coverage.
    pub flag_dzc: u64,
    /// OFC coverage.
    pub flag_ofc: u64,
    /// UFC coverage.
    pub flag_ufc: u64,
    /// IXC coverage.
    pub flag_ixc: u64,
}

/// Aggregate the report per operation.
pub fn aggregate_by_op(report: &Report) -> Vec<OpStats> {
    let mut map: BTreeMap<&str, OpStats> = BTreeMap::new();
    for f in &report.files {
        let e = map.entry(f.op.as_str()).or_default();
        e.op = f.op.clone();
        e.files += 1;
        e.cases += f.cases;
        e.pass += f.pass;
        e.fail += f.fail();
        e.nan_variation += f.nan_variation;
        e.int_conversion_variation += f.int_conversion_variation;
        e.flag_ioc += f.flag_ioc;
        e.flag_dzc += f.flag_dzc;
        e.flag_ofc += f.flag_ofc;
        e.flag_ufc += f.flag_ufc;
        e.flag_ixc += f.flag_ixc;
    }
    map.into_values().collect()
}

fn write_summary_md(path: &Path, report: &Report, vector_dir: &Path) -> Result<(), String> {
    let mut out = String::new();
    let _ = writeln!(out, "# TestFloat replay summary\n");
    let _ = writeln!(out, "- vectors: {}", vector_dir.display());
    let _ = writeln!(out, "- generated: {}", generated_at());
    let _ = writeln!(
        out,
        "- cases: {} total, {} pass, {} fail ({} NaN-bit variations, {} integer saturation variations)\n",
        report.cases(),
        report.pass(),
        report.fail(),
        report.nan_variation(),
        report.int_conversion_variation()
    );
    out.push_str("| operation | files | cases | pass | fail | NaN variations | Int sat variations | IOC | DZC | OFC | UFC | IXC |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for s in aggregate_by_op(report) {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            s.op,
            s.files,
            s.cases,
            s.pass,
            s.fail,
            s.nan_variation,
            s.int_conversion_variation,
            s.flag_ioc,
            s.flag_dzc,
            s.flag_ofc,
            s.flag_ufc,
            s.flag_ixc
        );
    }
    fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_report_json(
    path: &Path,
    report: &Report,
    vector_dir: &Path,
    provenance: Option<&str>,
) -> Result<(), String> {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"tool\": \"rox-testfloat\",");
    let _ = writeln!(out, "  \"generated_at\": \"{}\",", generated_at());
    let _ = writeln!(
        out,
        "  \"vector_dir\": \"{}\",",
        json_escape(&vector_dir.display().to_string())
    );
    if let Some(p) = provenance {
        let _ = writeln!(out, "  \"provenance\": \"{}\",", json_escape(p.trim()));
    }
    let _ = writeln!(out, "  \"totals\": {{");
    let _ = writeln!(out, "    \"cases\": {},", report.cases());
    let _ = writeln!(out, "    \"pass\": {},", report.pass());
    let _ = writeln!(out, "    \"fail\": {},", report.fail());
    let _ = writeln!(out, "    \"nan_variation\": {},", report.nan_variation());
    let _ = writeln!(
        out,
        "    \"int_conversion_variation\": {}",
        report.int_conversion_variation()
    );
    let _ = writeln!(out, "  }},");
    out.push_str("  \"files\": [\n");
    for (index, f) in report.files.iter().enumerate() {
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "      \"file\": \"{}\",", json_escape(&f.file));
        let _ = writeln!(out, "      \"op\": \"{}\",", json_escape(&f.op));
        let _ = writeln!(out, "      \"rm\": \"{}\",", json_escape(&f.rm));
        let _ = writeln!(out, "      \"cases\": {},", f.cases);
        let _ = writeln!(out, "      \"pass\": {},", f.pass);
        let _ = writeln!(out, "      \"fail_result\": {},", f.fail_result);
        let _ = writeln!(out, "      \"fail_flags\": {},", f.fail_flags);
        let _ = writeln!(out, "      \"fail_both\": {},", f.fail_both);
        let _ = writeln!(out, "      \"nan_variation\": {},", f.nan_variation);
        let _ = writeln!(
            out,
            "      \"int_conversion_variation\": {},",
            f.int_conversion_variation
        );
        let _ = writeln!(out, "      \"idc\": {},", f.idc);
        let _ = writeln!(out, "      \"input_nan\": {},", f.input_nan);
        let _ = writeln!(out, "      \"input_inf\": {},", f.input_inf);
        let _ = writeln!(out, "      \"input_subnormal\": {},", f.input_subnormal);
        let _ = writeln!(out, "      \"input_zero\": {},", f.input_zero);
        let _ = writeln!(out, "      \"int_zero\": {},", f.int_zero);
        let _ = writeln!(out, "      \"int_negative\": {},", f.int_negative);
        let _ = writeln!(out, "      \"int_extreme\": {},", f.int_extreme);
        let _ = writeln!(out, "      \"flag_ioc\": {},", f.flag_ioc);
        let _ = writeln!(out, "      \"flag_dzc\": {},", f.flag_dzc);
        let _ = writeln!(out, "      \"flag_ofc\": {},", f.flag_ofc);
        let _ = writeln!(out, "      \"flag_ufc\": {},", f.flag_ufc);
        let _ = writeln!(out, "      \"flag_ixc\": {}", f.flag_ixc);
        let _ = writeln!(
            out,
            "    }}{}",
            if index + 1 == report.files.len() {
                ""
            } else {
                ","
            }
        );
    }
    out.push_str("  ],\n");
    out.push_str("  \"mismatches\": [\n");
    for (index, m) in report.mismatches.iter().enumerate() {
        let _ = writeln!(
            out,
            "    \"{}\"{}",
            json_escape(m),
            if index + 1 == report.mismatches.len() {
                ""
            } else {
                ","
            }
        );
    }
    out.push_str("  ],\n");
    let _ = writeln!(
        out,
        "  \"omitted_mismatches\": {}\n}}",
        report.omitted_mismatches
    );
    fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

/// Write report.json, coverage.csv, summary.md and mismatches.txt into out.
pub fn write_reports(
    out: &Path,
    report: &Report,
    vector_dir: &Path,
    provenance: Option<&str>,
) -> Result<PathBuf, String> {
    fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    write_coverage_csv(&out.join("coverage.csv"), report)?;
    write_summary_md(&out.join("summary.md"), report, vector_dir)?;
    write_report_json(&out.join("report.json"), report, vector_dir, provenance)?;
    let mut text = String::new();
    if report.mismatches.is_empty() {
        text.push_str("no mismatches\n");
    } else {
        for m in &report.mismatches {
            let _ = writeln!(text, "{m}");
        }
        if report.omitted_mismatches != 0 {
            let _ = writeln!(
                text,
                "({} further mismatches omitted)",
                report.omitted_mismatches
            );
        }
    }
    fs::write(out.join("mismatches.txt"), text).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(out.join("report.json"))
}

/// Command-line entry point. Returns the process exit code.
pub fn run_cli() -> i32 {
    let mut vectors: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut max_report = 20usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: rox-testfloat --vectors DIR [--out DIR] [--max-report N]\n\
                     \n\
                     Replays Berkeley TestFloat vectors through rox-softfloat. Exit codes: 0 all\n\
                     cases match, 1 mismatch, 2 harness error."
                );
                return 0;
            }
            "--vectors" => match args.next() {
                Some(v) => vectors = Some(PathBuf::from(v)),
                None => {
                    eprintln!("rox-testfloat: --vectors needs a directory");
                    return 2;
                }
            },
            "--out" => match args.next() {
                Some(v) => out = Some(PathBuf::from(v)),
                None => {
                    eprintln!("rox-testfloat: --out needs a directory");
                    return 2;
                }
            },
            "--max-report" => match args.next().and_then(|v| v.parse().ok()) {
                Some(v) => max_report = v,
                None => {
                    eprintln!("rox-testfloat: --max-report needs a number");
                    return 2;
                }
            },
            other => {
                eprintln!("rox-testfloat: unknown argument {other:?}");
                return 2;
            }
        }
    }
    let Some(vectors) = vectors else {
        eprintln!("rox-testfloat: --vectors DIR is required");
        return 2;
    };
    let report = match run_vectors(&vectors, max_report) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("rox-testfloat: {e}");
            return 2;
        }
    };
    let provenance = fs::read_to_string(vectors.join("PROVENANCE")).ok();
    if let Some(out) = &out
        && let Err(e) = write_reports(out, &report, &vectors, provenance.as_deref())
    {
        eprintln!("rox-testfloat: {e}");
        return 2;
    }
    println!(
        "rox-testfloat: {} cases, {} pass, {} fail ({} NaN-bit variations, {} integer saturation variations)",
        report.cases(),
        report.pass(),
        report.fail(),
        report.nan_variation(),
        report.int_conversion_variation()
    );
    for f in &report.files {
        if f.fail() != 0 {
            println!(
                "  FAIL {} {}: {}/{} pass (result {}, flags {}, both {})",
                f.op, f.rm, f.pass, f.cases, f.fail_result, f.fail_flags, f.fail_both
            );
        }
    }
    for m in report.mismatches.iter().take(10) {
        println!("  {m}");
    }
    if report.fail() == 0 { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rox-testfloat-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn flags_map_to_arm_positions() {
        assert_eq!(flags_from_testfloat(0), FpFlags::empty());
        assert_eq!(flags_from_testfloat(TF_IXC), FpFlags::IXC);
        assert_eq!(flags_from_testfloat(TF_UFC), FpFlags::UFC);
        assert_eq!(flags_from_testfloat(TF_OFC), FpFlags::OFC);
        assert_eq!(flags_from_testfloat(TF_DZC), FpFlags::DZC);
        assert_eq!(flags_from_testfloat(TF_IOC), FpFlags::IOC);
        assert_eq!(
            flags_from_testfloat(TF_IXC | TF_UFC | TF_DZC),
            FpFlags::IXC | FpFlags::UFC | FpFlags::DZC
        );
    }

    #[test]
    fn function_names_round_trip() {
        for name in [
            "f32_add",
            "f64_div",
            "f32_sqrt",
            "f64_mulAdd",
            "f32_to_f64",
            "f64_to_f32",
            "f32_roundToInt",
            "f32_to_i32",
            "i32_to_f32",
            "ui64_to_f64",
        ] {
            let op = parse_op(name).expect(name);
            assert_eq!(op.testfloat_name(), name);
        }
        assert_eq!(
            parse_op("f64_to_ui64_r_minMag"),
            Some(Op::ToInt(Fmt::F64, IntFmt::U64, IntRound::TowardZero))
        );
        assert!(parse_op("f64_rem").is_none());
        assert!(parse_rm_tag("rodd").is_none());
    }

    #[test]
    fn arities_match_column_counts() {
        assert_eq!(parse_op("f32_add").unwrap().arity(), 2);
        assert_eq!(parse_op("f64_mulAdd").unwrap().arity(), 3);
        assert_eq!(parse_op("f32_sqrt").unwrap().arity(), 1);
        assert_eq!(parse_op("f32_to_i32").unwrap().arity(), 1);
        assert_eq!(parse_op("i64_to_f64").unwrap().arity(), 1);
    }

    #[test]
    fn replays_a_passing_file() {
        let dir = temp_dir("pass");
        fs::write(
            dir.join("f32_add.rne.vec"),
            "3F800000 40000000 40400000 00\n\
             00000000 80000000 00000000 00\n",
        )
        .unwrap();
        let report = run_vectors(&dir, 10).unwrap();
        assert_eq!(report.cases(), 2);
        assert_eq!(report.pass(), 2);
        assert_eq!(report.fail(), 0);
        assert!(report.mismatches.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reports_result_and_flag_mismatches() {
        let dir = temp_dir("fail");
        fs::write(
            dir.join("f32_add.rne.vec"),
            "3F800000 40000000 3F800000 00\n\
             3F800000 3F800000 40000000 01\n",
        )
        .unwrap();
        let report = run_vectors(&dir, 10).unwrap();
        assert_eq!(report.cases(), 2);
        assert_eq!(report.pass(), 0);
        assert_eq!(report.fail(), 2);
        assert_eq!(report.files[0].fail_result, 1);
        assert_eq!(report.files[0].fail_flags, 1);
        assert_eq!(report.mismatches.len(), 2);
        assert!(report.mismatches[0].contains("f32_add"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn input_denormal_flag_is_not_compared() {
        let dir = temp_dir("idc");
        fs::write(
            dir.join("f32_add.rne.vec"),
            "00000001 00000000 00000001 00\n",
        )
        .unwrap();
        let report = run_vectors(&dir, 10).unwrap();
        assert_eq!(report.fail(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nan_payload_differences_are_accepted() {
        let dir = temp_dir("nan");
        // A quiet NaN plus 1.0: IEEE 754 allows either quiet NaN payload to be propagated.
        fs::write(
            dir.join("f32_add.rne.vec"),
            "7FC00001 3F800000 7FC00002 00\n",
        )
        .unwrap();
        let report = run_vectors(&dir, 10).unwrap();
        assert_eq!(report.fail(), 0);
        assert_eq!(report.pass(), 1);
        assert_eq!(report.nan_variation(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn integer_conversion_rounds_per_function_name() {
        let dir = temp_dir("int");
        fs::write(
            dir.join("f32_to_i32.rne.vec"),
            "C07F3FFF FFFFFFFC 01\n\
             3FC00000 00000002 01\n",
        )
        .unwrap();
        let report = run_vectors(&dir, 10).unwrap();
        assert_eq!(report.cases(), 2);
        assert_eq!(report.pass(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_integer_conversion_uses_arm_saturation() {
        let dir = temp_dir("intsat");
        // +1.5e9 is out of range: Arm returns INT_MAX, SoftFloat's oracle says INT_MIN.
        fs::write(
            dir.join("f32_to_i32.rne.vec"),
            "4F951295 80000000 10\n\
             7FFF0007 00000000 10\n",
        )
        .unwrap();
        let report = run_vectors(&dir, 10).unwrap();
        assert_eq!(report.fail(), 0);
        assert_eq!(report.pass(), 2);
        assert_eq!(report.int_conversion_variation(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_spurious_invalid_flag_is_not_a_variation() {
        let dir = temp_dir("intsatbad");
        // The oracle claims invalid for an in-range 1.0, while rox returns 1 with no flags.
        fs::write(dir.join("f32_to_i32.rne.vec"), "3F800000 80000000 10\n").unwrap();
        let report = run_vectors(&dir, 10).unwrap();
        assert_eq!(report.fail(), 1);
        assert_eq!(report.int_conversion_variation(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn arm_invalid_conversion_values_are_saturated() {
        assert_eq!(
            arm_invalid_int(Fmt::F32, IntFmt::I32, 0x4f95_1295),
            0x7fff_ffff
        );
        assert_eq!(arm_invalid_int(Fmt::F32, IntFmt::I32, 0x7fff_0007), 0);
        assert_eq!(arm_invalid_int(Fmt::F32, IntFmt::U32, 0xc07f_3fff), 0);
        assert_eq!(
            arm_invalid_int(Fmt::F64, IntFmt::I64, 0x43e0_0000_0000_0000),
            0x7fff_ffff_ffff_ffff
        );
    }

    #[test]
    fn unsupported_vectors_are_a_harness_error() {
        let dir = temp_dir("bad");
        fs::write(
            dir.join("f32_rem.rne.vec"),
            "3F800000 3F800000 3F800000 00\n",
        )
        .unwrap();
        let err = run_vectors(&dir, 10).unwrap_err();
        assert!(err.contains("unknown TestFloat function"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reports_are_written() {
        let dir = temp_dir("out");
        let vectors = dir.join("vectors");
        let out = dir.join("report");
        fs::create_dir_all(&vectors).unwrap();
        fs::write(
            vectors.join("f64_mul.rtz.vec"),
            "4000000000000000 3FF0000000000000 3FF0000000000000 00\n",
        )
        .unwrap();
        fs::write(vectors.join("PROVENANCE"), "test provenance\n").unwrap();
        let report = run_vectors(&vectors, 10).unwrap();
        let json = write_reports(&out, &report, &vectors, Some("test provenance")).unwrap();
        let text = fs::read_to_string(json).unwrap();
        assert!(text.contains("\"tool\": \"rox-testfloat\""));
        assert!(text.contains("\"op\": \"f64_mul\""));
        assert!(
            fs::read_to_string(out.join("coverage.csv"))
                .unwrap()
                .contains("f64_mul.rtz.vec")
        );
        assert!(
            fs::read_to_string(out.join("summary.md"))
                .unwrap()
                .contains("| f64_mul |")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
