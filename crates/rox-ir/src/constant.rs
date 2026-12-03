//! Constants.
//!
//! A constant is carried by an ordinary instruction, so it is a value like any other and needs no
//! special dominance rules. Integer constants are stored canonically masked to their type width;
//! vector constants are little-endian bytes with the unused tail zeroed.

use core::fmt;

use crate::ty::Type;

/// The payload of a `constant` instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Constant {
    /// An integer constant, masked to the type width.
    Int(u128),
    /// A floating-point constant: the raw IEEE-754 bit pattern in the low 32 (`f32`) or 64
    /// (`f64`) bits, with every bit above the format width zero.
    ///
    /// The bits are stored, not the value, so a constant can name `-0.0`, an infinity and a
    /// signalling NaN payload exactly. Constants never carry an FP environment: the IR's
    /// floating-point semantics are those of the AArch64 default environment (round to nearest,
    /// ties to even; no flush-to-zero; no default NaN), so a bit pattern always denotes the same
    /// number whatever the guest's FPCR holds.
    Float(u64),
    /// A vector constant, little-endian bytes. Unused trailing bytes must be zero.
    Vector([u8; 64]),
    /// An SVE predicate constant. Bit `n` corresponds to element `n`.
    Pred(u64),
}

impl Constant {
    /// A zero integer constant.
    pub const ZERO: Constant = Constant::Int(0);
    /// A one integer constant.
    pub const ONE: Constant = Constant::Int(1);

    /// Wraps an integer value.
    pub const fn int(value: u128) -> Self {
        Constant::Int(value)
    }

    /// Wraps a predicate mask.
    pub const fn pred(mask: u64) -> Self {
        Constant::Pred(mask)
    }

    /// A binary32 constant from its raw bit pattern.
    pub const fn f32_bits(bits: u32) -> Self {
        Constant::Float(bits as u64)
    }

    /// A binary64 constant from its raw bit pattern.
    pub const fn f64_bits(bits: u64) -> Self {
        Constant::Float(bits)
    }

    /// A binary16 constant from its raw bit pattern.
    ///
    /// The payload is the 16-bit encoding zero-extended into the shared `Float` carrier, so an
    /// `f16` constant can name `-0.0`, an infinity and an exact NaN payload like any other.
    pub const fn f16_bits(bits: u16) -> Self {
        Constant::Float(bits as u64)
    }

    /// A binary32 constant with value `value`.
    pub fn f32(value: f32) -> Self {
        Constant::Float(u64::from(value.to_bits()))
    }

    /// A binary64 constant with value `value`.
    pub fn f64(value: f64) -> Self {
        Constant::Float(value.to_bits())
    }

    /// The raw IEEE-754 bit pattern of a floating-point constant.
    pub const fn as_float_bits(self) -> Option<u64> {
        match self {
            Constant::Float(bits) => Some(bits),
            _ => None,
        }
    }

    /// The constant as an `f64` when it is a binary64 bit pattern.
    pub fn as_f64(self) -> Option<f64> {
        self.as_float_bits().map(f64::from_bits)
    }

    /// The raw binary16 bit pattern when the payload fits in 16 bits.
    pub fn as_f16_bits(self) -> Option<u16> {
        self.as_float_bits()
            .and_then(|bits| u16::try_from(bits).ok())
    }

    /// The constant as an `f32` when it is a binary32 bit pattern.
    pub fn as_f32(self) -> Option<f32> {
        self.as_float_bits()
            .and_then(|bits| u32::try_from(bits).ok())
            .map(f32::from_bits)
    }

    /// Builds a vector constant from little-endian bytes, rejecting more than 64 bytes.
    pub fn vector(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > 64 {
            return None;
        }
        let mut out = [0u8; 64];
        for (dst, src) in out.iter_mut().zip(bytes.iter()) {
            *dst = *src;
        }
        Some(Constant::Vector(out))
    }

    /// Returns the integer payload.
    pub const fn as_int(self) -> Option<u128> {
        match self {
            Constant::Int(value) => Some(value),
            _ => None,
        }
    }

    /// Returns the predicate payload.
    pub const fn as_pred(self) -> Option<u64> {
        match self {
            Constant::Pred(mask) => Some(mask),
            _ => None,
        }
    }

    /// Returns the vector payload.
    pub const fn as_vector(self) -> Option<[u8; 64]> {
        match self {
            Constant::Vector(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Masks an integer constant to `ty` and zeroes unused vector bytes.
    ///
    /// Returns `None` when the constant kind does not match the type kind.
    pub fn canonicalize(self, ty: Type) -> Option<Self> {
        if let Some(bits) = ty.int_bits() {
            return match self {
                Constant::Int(value) => Some(Constant::Int(mask_bits(value, bits))),
                _ => None,
            };
        }
        if let Some(bits) = ty.float_bits() {
            return match self {
                Constant::Float(value) => {
                    Some(Constant::Float(mask_bits(u128::from(value), bits) as u64))
                }
                _ => None,
            };
        }
        if ty.is_vector() {
            let bytes = match self {
                Constant::Vector(bytes) => bytes,
                _ => return None,
            };
            let len = ty.vector_bits().unwrap_or(0) as usize / 8;
            let mut out = [0u8; 64];
            let limit = if len > 64 { 64 } else { len };
            for (dst, src) in out.iter_mut().zip(bytes.iter()).take(limit) {
                *dst = *src;
            }
            return Some(Constant::Vector(out));
        }
        if ty.is_pred() {
            return match self {
                Constant::Pred(mask) => Some(Constant::Pred(mask)),
                _ => None,
            };
        }
        None
    }

    /// Checks whether this constant is canonical for `ty`.
    pub fn fits(self, ty: Type) -> bool {
        if let Some(bits) = ty.int_bits() {
            return match self {
                Constant::Int(value) => bits >= 128 || (value >> bits) == 0,
                _ => false,
            };
        }
        if let Some(bits) = ty.float_bits() {
            return match self {
                Constant::Float(value) => bits >= 64 || (value >> bits) == 0,
                _ => false,
            };
        }
        if ty.is_vector() {
            let bytes = match self {
                Constant::Vector(bytes) => bytes,
                _ => return false,
            };
            let len = ty.vector_bits().unwrap_or(0) as usize / 8;
            let limit = if len > 64 { 64 } else { len };
            return bytes.iter().skip(limit).all(|b| *b == 0);
        }
        if ty.is_pred() {
            return matches!(self, Constant::Pred(_));
        }
        false
    }

    /// The constant as an integer, if it is one.
    pub fn integer(self) -> Option<u128> {
        self.as_int()
    }
}

/// Masks `value` to the low `bits` bits. `bits == 128` returns the value unchanged.
pub const fn mask_bits(value: u128, bits: u16) -> u128 {
    if bits >= 128 {
        value
    } else {
        value & ((1u128 << bits) - 1)
    }
}

/// Sign-extends the low `bits` bits of `value` to a full `i128`.
pub const fn sign_extend(value: u128, bits: u16) -> i128 {
    if bits >= 128 {
        value as i128
    } else {
        let shift = 128 - bits;
        ((value << shift) as i128) >> shift
    }
}

impl fmt::Debug for Constant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Constant::Int(value) => write!(f, "int(0x{value:x})"),
            Constant::Float(bits) => write!(f, "float(0x{bits:x})"),
            Constant::Pred(mask) => write!(f, "pred(0x{mask:x})"),
            Constant::Vector(bytes) => {
                f.write_str("vec(")?;
                for byte in bytes.iter() {
                    write!(f, "{byte:02x}")?;
                }
                f.write_str(")")
            }
        }
    }
}
