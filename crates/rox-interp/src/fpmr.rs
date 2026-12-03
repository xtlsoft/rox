//! FEAT_FP8 floating-point mode register (FPMR) state.
//!
//! `rox-state` is outside this crate's edit scope and `CpuState` has no FPMR field, so the
//! register lives in the five reserved bytes at the end of the scalar block (`_reserved`,
//! offset 307). That keeps the 13696-byte layout and the reset value (all zero) intact; the
//! accessors below are the only code that interprets those bytes. Bits above 37 are RES0, as
//! are bits 23 and 13:9, so a write masks them away and a read returns zero there.

use rox_state::CpuState;

/// FPMR bits that are architecturally defined: 37:32, 31:24, 22:16, 15:14 and 8:0.
pub(crate) const FPMR_MASK: u64 = 0x3F_FF_7F_C1_FF;

/// A decoded FPMR image.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Fpmr {
    pub bits: u64,
}

impl Fpmr {
    /// Decode an architectural value; RES0 bits are discarded.
    pub(crate) const fn from_bits(bits: u64) -> Fpmr {
        Fpmr {
            bits: bits & FPMR_MASK,
        }
    }

    /// F8S1 (bits 2:0): format of the first FP8 source.
    pub(crate) const fn f8s1(self) -> u8 {
        (self.bits & 7) as u8
    }

    /// F8S2 (bits 5:3): format of the second FP8 source.
    pub(crate) const fn f8s2(self) -> u8 {
        ((self.bits >> 3) & 7) as u8
    }

    /// F8D (bits 8:6): format of the FP8 destination.
    pub(crate) const fn f8d(self) -> u8 {
        ((self.bits >> 6) & 7) as u8
    }

    /// LSCALE (bits 22:16): downscale applied by FP8 operations to their first source.
    pub(crate) const fn lscale(self) -> i32 {
        ((self.bits >> 16) & 0x7f) as i32
    }

    /// LSCALE2 (bits 37:32): downscale applied to the second source of a two-source
    /// up-convert.
    pub(crate) const fn lscale2(self) -> i32 {
        ((self.bits >> 32) & 0x3f) as i32
    }

    /// NSCALE (bits 31:24): signed scale applied by the down-convert.
    pub(crate) const fn nscale(self) -> i32 {
        ((self.bits >> 24) & 0xff) as u8 as i8 as i32
    }

    /// OSC (bit 15): overflow produces the format maximum instead of infinity.
    pub(crate) const fn osc(self) -> bool {
        self.bits & (1 << 15) != 0
    }

    /// OSM (bit 14): saturating overflow for the FP8 dot and multiply-add forms.
    pub(crate) const fn osm(self) -> bool {
        self.bits & (1 << 14) != 0
    }

    /// The 4-bit LSCALE used by binary16 destinations.
    pub(crate) const fn lscale16(self) -> i32 {
        self.lscale() & 0xf
    }

    /// The 4-bit LSCALE2 used by binary16 destinations.
    pub(crate) const fn lscale2_16(self) -> i32 {
        self.lscale2() & 0xf
    }

    /// The 5-bit signed NSCALE used by binary16 sources.
    pub(crate) const fn nscale16(self) -> i32 {
        let raw = ((self.bits >> 24) & 0x1f) as i32;
        if raw & 0x10 != 0 { raw - 0x20 } else { raw }
    }
}

/// Read FPMR from the reserved bytes of `CpuState`.
pub(crate) fn read(state: &CpuState) -> Fpmr {
    let mut bytes = [0u8; 8];
    bytes[..5].copy_from_slice(&state._reserved);
    Fpmr::from_bits(u64::from_le_bytes(bytes))
}

/// Write FPMR into the reserved bytes of `CpuState`.
pub(crate) fn write(state: &mut CpuState, value: u64) {
    let bytes = (value & FPMR_MASK).to_le_bytes();
    state._reserved.copy_from_slice(&bytes[..5]);
}
