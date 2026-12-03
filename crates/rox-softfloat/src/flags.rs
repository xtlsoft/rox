//! Exception flags, rounding modes and FPCR/FPSR bit helpers.
//!
//! The flag bits are the ones the emulator stores in FPSR (see docs/design/06 section 3.2),
//! renumbered IOC=1, DZC=2, OFC=4, UFC=8, IXC=16, IDC=32, QC=64 so that a set of flags fits in
//! one byte. AArch64 numbers the same exceptions 0, 1, 2, 3, 4, 7, 27, which
//! FpFlags::to_fpsr_bits and FpFlags::from_fpsr_bits translate.

use core::ops::{BitAnd, BitOr, BitOrAssign};

/// Cumulative floating-point exception flags (an Arm FPSR exception byte).
///
/// The flags are sticky: an operation returns the flags it raised and the caller is expected to
/// OR them into the architectural FPSR.
#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct FpFlags(u8);

impl FpFlags {
    /// Invalid operation (Arm FPSR.IOC, bit 0).
    pub const IOC: FpFlags = FpFlags(1);
    /// Divide by zero (Arm FPSR.DZC, bit 1).
    pub const DZC: FpFlags = FpFlags(2);
    /// Overflow (Arm FPSR.OFC, bit 2).
    pub const OFC: FpFlags = FpFlags(4);
    /// Underflow (Arm FPSR.UFC, bit 3).
    pub const UFC: FpFlags = FpFlags(8);
    /// Inexact (Arm FPSR.IXC, bit 4).
    pub const IXC: FpFlags = FpFlags(16);
    /// Input denormal (Arm FPSR.IDC, bit 7).
    pub const IDC: FpFlags = FpFlags(32);
    /// Cumulative saturation (Arm FPSR.QC, bit 27); unused by scalar FP.
    pub const QC: FpFlags = FpFlags(64);

    /// No flags raised.
    pub const fn empty() -> FpFlags {
        FpFlags(0)
    }

    /// The raw flag byte.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Build a flag set from a raw byte, discarding bits above FpFlags::QC.
    pub const fn from_bits_truncate(bits: u8) -> FpFlags {
        FpFlags(bits & 0x7f)
    }

    /// True when no flag is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True when every flag in other is set in self.
    pub const fn contains(self, other: FpFlags) -> bool {
        self.0 & other.0 == other.0
    }

    /// True when at least one flag in other is set in self.
    pub const fn intersects(self, other: FpFlags) -> bool {
        self.0 & other.0 != 0
    }

    /// The union of two flag sets.
    pub const fn union(self, other: FpFlags) -> FpFlags {
        FpFlags(self.0 | other.0)
    }

    /// Insert every flag of other into self.
    pub fn insert(&mut self, other: FpFlags) {
        self.0 |= other.0;
    }

    /// Translate to the AArch64 FPSR exception-byte bit positions.
    pub const fn to_fpsr_bits(self) -> u64 {
        let b = self.0 as u64;
        let mut out = 0u64;
        if b & 1 != 0 {
            out |= 1 << 0; // IOC
        }
        if b & 2 != 0 {
            out |= 1 << 1; // DZC
        }
        if b & 4 != 0 {
            out |= 1 << 2; // OFC
        }
        if b & 8 != 0 {
            out |= 1 << 3; // UFC
        }
        if b & 16 != 0 {
            out |= 1 << 4; // IXC
        }
        if b & 32 != 0 {
            out |= 1 << 7; // IDC
        }
        if b & 64 != 0 {
            out |= 1 << 27; // QC
        }
        out
    }

    /// Read the exception bits out of an AArch64 FPSR value.
    pub const fn from_fpsr_bits(fpsr: u64) -> FpFlags {
        let mut out = 0u8;
        if fpsr & (1 << 0) != 0 {
            out |= 1;
        }
        if fpsr & (1 << 1) != 0 {
            out |= 2;
        }
        if fpsr & (1 << 2) != 0 {
            out |= 4;
        }
        if fpsr & (1 << 3) != 0 {
            out |= 8;
        }
        if fpsr & (1 << 4) != 0 {
            out |= 16;
        }
        if fpsr & (1 << 7) != 0 {
            out |= 32;
        }
        if fpsr & (1 << 27) != 0 {
            out |= 64;
        }
        FpFlags(out)
    }
}

impl BitOr for FpFlags {
    type Output = FpFlags;
    fn bitor(self, rhs: FpFlags) -> FpFlags {
        FpFlags(self.0 | rhs.0)
    }
}

impl BitOrAssign for FpFlags {
    fn bitor_assign(&mut self, rhs: FpFlags) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for FpFlags {
    type Output = FpFlags;
    fn bitand(self, rhs: FpFlags) -> FpFlags {
        FpFlags(self.0 & rhs.0)
    }
}

impl core::fmt::Debug for FpFlags {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        const NAMES: [(u8, &str); 7] = [
            (1, "IOC"),
            (2, "DZC"),
            (4, "OFC"),
            (8, "UFC"),
            (16, "IXC"),
            (32, "IDC"),
            (64, "QC"),
        ];
        f.write_str("FpFlags(")?;
        let mut first = true;
        for (bit, name) in NAMES {
            if self.0 & bit != 0 {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("0")?;
        }
        f.write_str(")")
    }
}

/// IEEE-754 rounding-direction attribute, as selected by FPCR.RMode.
///
/// Note the Arm encoding: 01 is round toward +inf and 10 is round toward -inf (x86 uses the
/// opposite numbering, see docs/design/06 section 3.2).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum RoundingMode {
    /// Round to nearest, ties to even (Arm RMode = 00).
    #[default]
    NearestEven,
    /// Round toward zero, i.e. truncate (Arm RMode = 11).
    TowardZero,
    /// Round toward +inf (Arm RMode = 01).
    TowardPositive,
    /// Round toward -inf (Arm RMode = 10).
    TowardNegative,
    /// Round to odd: truncate, then force the least significant bit when the result is inexact.
    ///
    /// This is the mode FCVTX/FCVTXN use. It never appears in FPCR.RMode, so
    /// [`RoundingMode::fpcr_bits`] reports round-to-nearest for it.
    Odd,
}

/// FPCR.RMode occupies bits 23:22.
pub const FPCR_RMODE_SHIFT: u32 = 22;
/// FPCR bit 24: flush subnormal inputs and results to zero.
pub const FPCR_FZ: u64 = 1 << 24;
/// FPCR bit 25: default NaN.
pub const FPCR_DN: u64 = 1 << 25;
/// FPCR bit 26: alternative half-precision format (AArch32 only here).
pub const FPCR_AHP: u64 = 1 << 26;
/// FPCR bit 19: flush FP16 subnormal inputs and results to zero.
pub const FPCR_FZ16: u64 = 1 << 19;

impl RoundingMode {
    /// Decode FPCR.RMode.
    pub const fn from_fpcr_bits(fpcr: u64) -> RoundingMode {
        match (fpcr >> FPCR_RMODE_SHIFT) & 0b11 {
            0b00 => RoundingMode::NearestEven,
            0b01 => RoundingMode::TowardPositive,
            0b10 => RoundingMode::TowardNegative,
            _ => RoundingMode::TowardZero,
        }
    }

    /// The value of FPCR.RMode that selects this mode.
    pub const fn fpcr_bits(self) -> u64 {
        match self {
            RoundingMode::NearestEven => 0b00,
            RoundingMode::TowardPositive => 0b01,
            RoundingMode::TowardNegative => 0b10,
            RoundingMode::TowardZero => 0b11,
            // Round-to-odd has no FPCR encoding; the value is never written back to FPCR.
            RoundingMode::Odd => 0b00,
        }
    }
}

/// Rounding direction for floating-point-to-integer conversions.
///
/// AArch64 has five conversion directions: FCVTZS/ZU truncate, FCVTNS/NU round to nearest even,
/// FCVTAS/AU round to nearest with ties away from zero, FCVTPS/PU round toward +inf and
/// FCVTMS/MU round toward -inf. FPCR.RMode only supplies four of these, so this enum exists
/// alongside RoundingMode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum IntRound {
    /// Round to nearest, ties to even.
    #[default]
    NearestEven,
    /// Truncate toward zero.
    TowardZero,
    /// Round toward +inf.
    TowardPositive,
    /// Round toward -inf.
    TowardNegative,
    /// Round to nearest, ties away from zero (FCVTAS/FCVTAU/FRINTA).
    Away,
}

impl From<RoundingMode> for IntRound {
    fn from(rm: RoundingMode) -> IntRound {
        match rm {
            RoundingMode::NearestEven => IntRound::NearestEven,
            RoundingMode::TowardZero => IntRound::TowardZero,
            RoundingMode::TowardPositive => IntRound::TowardPositive,
            RoundingMode::TowardNegative => IntRound::TowardNegative,
            // Round-to-odd is only used by FCVTX, never by the integer conversions.
            RoundingMode::Odd => IntRound::TowardZero,
        }
    }
}

/// The dynamic floating-point environment an operation needs: rounding mode, flush-to-zero,
/// half-precision flush-to-zero and default-NaN.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct FpEnv {
    /// FPCR.RMode.
    pub rm: RoundingMode,
    /// FPCR.FZ: flush binary32/binary64 subnormal inputs and results to zero.
    pub fz: bool,
    /// FPCR.FZ16: flush binary16 subnormal inputs and results to zero.
    pub fz16: bool,
    /// FPCR.DN: return the default NaN for every NaN result.
    pub dn: bool,
}

impl FpEnv {
    /// Round-to-nearest-even, no flushing, NaN payloads propagated.
    pub const AARCH64_DEFAULT: FpEnv = FpEnv {
        rm: RoundingMode::NearestEven,
        fz: false,
        fz16: false,
        dn: false,
    };

    /// Build an environment from the dynamic bits, with FPCR.FZ16 left clear.
    pub const fn new(rm: RoundingMode, fz: bool, dn: bool) -> FpEnv {
        FpEnv {
            rm,
            fz,
            fz16: false,
            dn,
        }
    }

    /// Decode FPCR (rounding mode, FZ, FZ16 and DN).
    pub const fn from_fpcr(fpcr: u64) -> FpEnv {
        FpEnv {
            rm: RoundingMode::from_fpcr_bits(fpcr),
            fz: fpcr & FPCR_FZ != 0,
            fz16: fpcr & FPCR_FZ16 != 0,
            dn: fpcr & FPCR_DN != 0,
        }
    }

    /// Rounding-mode-only environment with flushing and default NaN disabled.
    pub const fn with_rm(rm: RoundingMode) -> FpEnv {
        FpEnv {
            rm,
            fz: false,
            fz16: false,
            dn: false,
        }
    }

    /// Return a copy of this environment with FPCR.FZ set to fz. FPCR.FZ16 is unchanged.
    pub const fn flushing(self, fz: bool) -> FpEnv {
        FpEnv { fz, ..self }
    }

    /// Return a copy of this environment with FPCR.FZ16 set to fz16.
    pub const fn flushing16(self, fz16: bool) -> FpEnv {
        FpEnv { fz16, ..self }
    }

    /// Return a copy of this environment with FPCR.DN set to dn.
    pub const fn default_nan(self, dn: bool) -> FpEnv {
        FpEnv { dn, ..self }
    }
}

impl Default for FpEnv {
    fn default() -> FpEnv {
        FpEnv::AARCH64_DEFAULT
    }
}

/// FPCR.FZ as a bool.
pub const fn fpcr_fz(fpcr: u64) -> bool {
    fpcr & FPCR_FZ != 0
}

/// FPCR.DN as a bool.
pub const fn fpcr_dn(fpcr: u64) -> bool {
    fpcr & FPCR_DN != 0
}

/// FPCR.FZ16 as a bool.
pub const fn fpcr_fz16(fpcr: u64) -> bool {
    fpcr & FPCR_FZ16 != 0
}

/// Set or clear FPCR.FZ16.
pub const fn set_fpcr_fz16(fpcr: u64, fz16: bool) -> u64 {
    if fz16 {
        fpcr | FPCR_FZ16
    } else {
        fpcr & !FPCR_FZ16
    }
}

/// Set or clear FPCR.FZ.
pub const fn set_fpcr_fz(fpcr: u64, fz: bool) -> u64 {
    if fz { fpcr | FPCR_FZ } else { fpcr & !FPCR_FZ }
}

/// Set or clear FPCR.DN.
pub const fn set_fpcr_dn(fpcr: u64, dn: bool) -> u64 {
    if dn { fpcr | FPCR_DN } else { fpcr & !FPCR_DN }
}

/// Replace FPCR.RMode.
pub const fn set_fpcr_rmode(fpcr: u64, rm: RoundingMode) -> u64 {
    (fpcr & !(0b11 << FPCR_RMODE_SHIFT)) | (rm.fpcr_bits() << FPCR_RMODE_SHIFT)
}
