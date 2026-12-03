//! Memory operands.

use crate::{Error, Reg};

/// A 64-bit memory operand: `[base + index*scale + disp]` or a RIP-relative `[rip + disp]`.
///
/// Build one with [`Mem::base`] and the `disp`/`index` builders. The register width in `base`
/// and `index` is ignored (addressing is always 64-bit); the identity of the register is what
/// matters.
///
/// ```
/// use rox_asm::{Mem, Reg};
/// let m = Mem::base(Reg::RAX).disp(8);
/// assert_eq!(m.base, Some(Reg::RAX));
/// assert_eq!(m.disp, 8);
/// # Ok::<(), rox_asm::Error>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Mem {
    /// Base register, if any.
    pub base: Option<Reg>,
    /// Index register, if any. `rsp` is rejected when encoding (it means "no index").
    pub index: Option<Reg>,
    /// Index scale: 1, 2, 4 or 8. Ignored when there is no index register.
    pub scale: u8,
    /// Displacement, always a signed 32-bit value.
    pub disp: i32,
    /// Whether this is a RIP-relative operand (no base, no index, disp32).
    pub rip: bool,
}

impl Mem {
    /// An empty operand, which encodes as `[disp32]`.
    pub const EMPTY: Mem = Mem {
        base: None,
        index: None,
        scale: 1,
        disp: 0,
        rip: false,
    };

    /// `[base]`.
    pub const fn base(base: Reg) -> Mem {
        Mem {
            base: Some(base),
            index: None,
            scale: 1,
            disp: 0,
            rip: false,
        }
    }

    /// `[base + disp]`.
    pub const fn base_disp(base: Reg, disp: i32) -> Mem {
        Mem {
            base: Some(base),
            index: None,
            scale: 1,
            disp,
            rip: false,
        }
    }

    /// `[base + index*scale]`.
    pub fn base_index(base: Reg, index: Reg, scale: u8) -> Result<Mem, Error> {
        Mem::base(base).index(index, scale)
    }

    /// `[rip + disp]`.
    pub const fn rip() -> Mem {
        Mem {
            base: None,
            index: None,
            scale: 1,
            disp: 0,
            rip: true,
        }
    }

    /// `[rip + disp]`.
    pub const fn rip_disp(disp: i32) -> Mem {
        Mem {
            base: None,
            index: None,
            scale: 1,
            disp,
            rip: true,
        }
    }

    /// Absolute `[disp32]`.
    pub const fn abs(disp: i32) -> Mem {
        Mem {
            base: None,
            index: None,
            scale: 1,
            disp,
            rip: false,
        }
    }

    /// The same operand with a different displacement.
    pub const fn disp(self, disp: i32) -> Mem {
        Mem { disp, ..self }
    }

    /// The same operand with an index register and scale, replacing any existing index.
    ///
    /// Fails with [`Error::BadScale`] for a scale other than 1, 2, 4 or 8 and with
    /// [`Error::RspAsIndex`] for `rsp`.
    pub fn index(self, index: Reg, scale: u8) -> Result<Mem, Error> {
        match scale {
            1 | 2 | 4 | 8 => {}
            other => return Err(Error::BadScale(other)),
        }
        if index.num() == 4 {
            return Err(Error::RspAsIndex);
        }
        if index.num() >= 16 {
            return Err(Error::BadRegister(index.num()));
        }
        Ok(Mem {
            index: Some(index),
            scale,
            ..self
        })
    }

    /// The same operand with no index register.
    pub const fn no_index(self) -> Mem {
        Mem {
            index: None,
            scale: 1,
            ..self
        }
    }
}
