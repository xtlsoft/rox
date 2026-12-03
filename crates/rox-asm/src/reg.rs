//! Operand widths and register operands.

use core::fmt;

use crate::Error;

/// Width of a general-purpose register or memory operand.
///
/// The discriminant is the width in bytes, so `size as u8` is also the number of immediate
/// bytes that form uses.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
pub enum Size {
    /// 8 bits: `al`..`r15b`.
    B8 = 1,
    /// 16 bits: `ax`..`r15w`.
    W16 = 2,
    /// 32 bits: `eax`..`r15d`.
    D32 = 4,
    /// 64 bits: `rax`..`r15`.
    Q64 = 8,
}

impl Size {
    /// Width in bits.
    pub const fn bits(self) -> u16 {
        (self as u16) * 8
    }

    /// Width in bytes.
    pub const fn bytes(self) -> u8 {
        self as u8
    }

    /// The size with the given width in bits, if it is one of 8, 16, 32 and 64.
    pub const fn from_bits(bits: u16) -> Option<Size> {
        match bits {
            8 => Some(Size::B8),
            16 => Some(Size::W16),
            32 => Some(Size::D32),
            64 => Some(Size::Q64),
            _ => None,
        }
    }
}

impl fmt::Display for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Size::B8 => "8-bit",
            Size::W16 => "16-bit",
            Size::D32 => "32-bit",
            Size::Q64 => "64-bit",
        })
    }
}

/// A general-purpose register operand: a number in `0..=15` plus the width it is used at.
///
/// The width is part of the operand rather than of the encoding call so that mismatched operands
/// can be rejected (`mov rax, ecx` is not a single x86 instruction) and so that
/// [`Reg::with_size`] can re-type a register for the register allocator.
///
/// High-byte registers (`ah`/`ch`/`dh`/`bh`) are represented by [`Reg::AH`] and friends;
/// they are only encodable when no REX prefix is needed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Reg {
    num: u8,
    size: Size,
    high: bool,
}

impl Reg {
    /// A low-byte or full register operand.
    ///
    /// Returns [`Error::BadRegister`] if `num` is not in `0..=15`.
    pub const fn new(num: u8, size: Size) -> Result<Reg, Error> {
        if num < 16 {
            Ok(Reg {
                num,
                size,
                high: false,
            })
        } else {
            Err(Error::BadRegister(num))
        }
    }

    /// Encoding helper for values known to be in range.
    pub(crate) const fn raw(num: u8, size: Size) -> Reg {
        Reg {
            num,
            size,
            high: false,
        }
    }

    /// The register number in `0..=15`.
    pub const fn num(self) -> u8 {
        self.num
    }

    /// The width this operand is used at.
    pub const fn size(self) -> Size {
        self.size
    }

    /// Whether this is one of `ah`/`ch`/`dh`/`bh`.
    pub const fn is_high_byte(self) -> bool {
        self.high
    }

    /// The same register viewed at a different width (`Reg::RAX.with_size(Size::D32) == Reg::EAX`).
    pub const fn with_size(self, size: Size) -> Reg {
        Reg { size, ..self }
    }

    /// The same register at another number, if that number is a valid GPR number.
    pub const fn with_num(self, num: u8) -> Result<Reg, Error> {
        if num < 16 {
            Ok(Reg { num, ..self })
        } else {
            Err(Error::BadRegister(num))
        }
    }
}

macro_rules! gprs {
    ($(($r64:ident, $r32:ident, $r16:ident, $r8:ident, $num:expr)),* $(,)?) => {
        impl Reg {
            $(
                #[doc = concat!("64-bit `", stringify!($r64), "`.")]
                pub const $r64: Reg = Reg { num: $num, size: Size::Q64, high: false };
                #[doc = concat!("32-bit `", stringify!($r32), "`.")]
                pub const $r32: Reg = Reg { num: $num, size: Size::D32, high: false };
                #[doc = concat!("16-bit `", stringify!($r16), "`.")]
                pub const $r16: Reg = Reg { num: $num, size: Size::W16, high: false };
                #[doc = concat!("8-bit `", stringify!($r8), "` (needs a REX prefix for 4..=7).")]
                pub const $r8: Reg = Reg { num: $num, size: Size::B8, high: false };
            )*
        }
    };
}

gprs!(
    (RAX, EAX, AX, AL, 0),
    (RCX, ECX, CX, CL, 1),
    (RDX, EDX, DX, DL, 2),
    (RBX, EBX, BX, BL, 3),
    (RSP, ESP, SP, SPL, 4),
    (RBP, EBP, BP, BPL, 5),
    (RSI, ESI, SI, SIL, 6),
    (RDI, EDI, DI, DIL, 7),
    (R8, R8D, R8W, R8B, 8),
    (R9, R9D, R9W, R9B, 9),
    (R10, R10D, R10W, R10B, 10),
    (R11, R11D, R11W, R11B, 11),
    (R12, R12D, R12W, R12B, 12),
    (R13, R13D, R13W, R13B, 13),
    (R14, R14D, R14W, R14B, 14),
    (R15, R15D, R15W, R15B, 15),
);

impl Reg {
    /// High-byte `ah` (encoding 4 with no REX prefix).
    pub const AH: Reg = Reg {
        num: 4,
        size: Size::B8,
        high: true,
    };
    /// High-byte `ch` (encoding 5 with no REX prefix).
    pub const CH: Reg = Reg {
        num: 5,
        size: Size::B8,
        high: true,
    };
    /// High-byte `dh` (encoding 6 with no REX prefix).
    pub const DH: Reg = Reg {
        num: 6,
        size: Size::B8,
        high: true,
    };
    /// High-byte `bh` (encoding 7 with no REX prefix).
    pub const BH: Reg = Reg {
        num: 7,
        size: Size::B8,
        high: true,
    };
}

/// An XMM register operand, numbered `0..=15`.
///
/// Only the 128-bit width exists on the VEX subset this crate encodes, so the width is not part
/// of the type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Xmm(u8);

impl Xmm {
    /// An XMM register by number.
    ///
    /// Returns [`Error::BadRegister`] if `num` is not in `0..=15`.
    pub const fn new(num: u8) -> Result<Xmm, Error> {
        if num < 16 {
            Ok(Xmm(num))
        } else {
            Err(Error::BadRegister(num))
        }
    }

    /// The register number in `0..=15`.
    pub const fn num(self) -> u8 {
        self.0
    }
}

macro_rules! xmms {
    ($(($name:ident, $num:expr)),* $(,)?) => {
        impl Xmm {
            $(
                #[doc = concat!("`xmm", stringify!($num), "`.")]
                pub const $name: Xmm = Xmm($num);
            )*
        }
    };
}

xmms!(
    (X0, 0),
    (X1, 1),
    (X2, 2),
    (X3, 3),
    (X4, 4),
    (X5, 5),
    (X6, 6),
    (X7, 7),
    (X8, 8),
    (X9, 9),
    (X10, 10),
    (X11, 11),
    (X12, 12),
    (X13, 13),
    (X14, 14),
    (X15, 15),
);
