//! The encoder error type.

use core::fmt;

use crate::reg::Size;

/// Everything that can go wrong while encoding an instruction.
///
/// Every emitter returns `Result<(), Error>`. No input, however malformed, makes the encoder
/// panic: the crate is used on untrusted guest code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Error {
    /// A register number is outside `0..=15` (x86-64 has sixteen GPRs and sixteen XMMs).
    BadRegister(u8),
    /// The two register operands of an instruction have different widths.
    SizeMismatch {
        /// Width of the destination (first) operand.
        dst: Size,
        /// Width of the source (second) operand.
        src: Size,
    },
    /// A single-operand instruction, or a fixed-width operand slot, got the wrong width.
    UnexpectedSize {
        /// Width the encoding requires.
        expected: Size,
        /// Width that was supplied.
        found: Size,
    },
    /// A SIB scale other than 1, 2, 4 or 8 was requested.
    BadScale(u8),
    /// `rsp` was used as a SIB index register. x86 encodes "no index" with the same field, so
    /// this is not expressible; `r12` as an index is fine and is encoded with REX.X.
    RspAsIndex,
    /// AH/CH/DH/BH was used where a REX prefix is required. With a REX prefix the same encoding
    /// bytes name `spl`/`bpl`/`sil`/`dil`, so the requested register cannot be encoded.
    HighByteWithRex,
    /// An immediate does not fit the encoding selected for this instruction form.
    ImmediateOutOfRange {
        /// The immediate that was supplied.
        value: i64,
        /// The operand width whose encoding was being used.
        size: Size,
    },
    /// A label referenced by a branch, a RIP-relative reference or a relocation was never bound.
    UnboundLabel(u32),
    /// [`Assembler::bind`](crate::Assembler::bind) was called twice for one label.
    LabelAlreadyBound(u32),
    /// A label id that this assembler never allocated was used.
    UnknownLabel(u32),
    /// A relative reference does not fit in the 32-bit field it must be written to.
    DisplacementOutOfRange,
    /// The emitted code would exceed `u32::MAX` bytes; relocation offsets are 32-bit.
    BufferTooLarge,
    /// The requested instruction form is not implemented by this encoder.
    Unsupported(&'static str),
    /// An internal invariant of the encoder was violated. This is a bug in `rox-asm`.
    Internal(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::BadRegister(n) => write!(f, "register number {n} is out of range (0..=15)"),
            Error::SizeMismatch { dst, src } => {
                write!(
                    f,
                    "operand size mismatch: destination is {dst}, source is {src}"
                )
            }
            Error::UnexpectedSize { expected, found } => {
                write!(f, "operand must be {expected}, found {found}")
            }
            Error::BadScale(s) => write!(f, "SIB scale {s} is not one of 1, 2, 4, 8"),
            Error::RspAsIndex => write!(f, "rsp cannot be used as a SIB index register"),
            Error::HighByteWithRex => {
                write!(
                    f,
                    "ah/ch/dh/bh cannot be encoded in an instruction that needs a REX prefix"
                )
            }
            Error::ImmediateOutOfRange { value, size } => {
                write!(f, "immediate {value} does not fit the {size} encoding")
            }
            Error::UnboundLabel(l) => write!(f, "label {l} is referenced but never bound"),
            Error::LabelAlreadyBound(l) => write!(f, "label {l} is already bound"),
            Error::UnknownLabel(l) => write!(f, "label {l} was not allocated by this assembler"),
            Error::DisplacementOutOfRange => {
                write!(f, "relative reference does not fit in 32 bits")
            }
            Error::BufferTooLarge => write!(f, "emitted code exceeds the 4 GiB relocation limit"),
            Error::Unsupported(what) => write!(f, "unsupported instruction form: {what}"),
            Error::Internal(what) => write!(f, "internal encoder error: {what}"),
        }
    }
}

impl core::error::Error for Error {}
