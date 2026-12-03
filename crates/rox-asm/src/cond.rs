//! x86 condition codes, shared by `jcc`, `setcc` and `cmovcc`.

/// An x86 condition code (the low nibble of the `jcc`/`setcc`/`cmovcc` opcode).
///
/// Names follow the Intel SDM where a mnemonic has several aliases; the alias is in the variant
/// doc. The condition is the *x86* condition, not the AArch64 one: `A`/`B` are unsigned
/// above/below and `G`/`L` are signed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Cond {
    /// Overflow (`o`).
    O = 0,
    /// No overflow (`no`).
    No = 1,
    /// Below, unsigned less than, carry set (`b`/`c`/`nae`).
    B = 2,
    /// Above or equal, carry clear (`ae`/`nb`/`nc`).
    Ae = 3,
    /// Equal, zero set (`e`/`z`).
    E = 4,
    /// Not equal, zero clear (`ne`/`nz`).
    Ne = 5,
    /// Below or equal, unsigned less or equal (`be`/`na`).
    Be = 6,
    /// Above, unsigned greater (`a`/`nbe`).
    A = 7,
    /// Sign (`s`).
    S = 8,
    /// No sign (`ns`).
    Ns = 9,
    /// Parity even (`p`/`pe`).
    P = 10,
    /// Parity odd (`np`/`po`).
    Np = 11,
    /// Less, signed (`l`/`nge`).
    L = 12,
    /// Greater or equal, signed (`ge`/`nl`).
    Ge = 13,
    /// Less or equal, signed (`le`/`ng`).
    Le = 14,
    /// Greater, signed (`g`/`nle`).
    G = 15,
}

impl Cond {
    /// The 4-bit condition code used in opcodes.
    pub const fn code(self) -> u8 {
        self as u8
    }
}
