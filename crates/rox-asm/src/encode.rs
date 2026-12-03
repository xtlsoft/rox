//! ModRM/SIB/displacement planning and the shared instruction emitter.

use crate::{Error, Mem, Reg, Size};

/// The r/m operand of an instruction.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Rm<'a> {
    /// A register encoded directly in ModRM.rm (no SIB).
    Reg(Reg),
    /// A memory operand.
    Mem(&'a Mem),
}

/// A planned ModRM/SIB/displacement tail plus the REX bits the operand forces.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RmPlan {
    /// REX.B: the direct r/m register or the SIB base is `r8`..`r15`.
    pub(crate) rex_b: bool,
    /// REX.X: the SIB index is `r8`..`r15`.
    pub(crate) rex_x: bool,
    bytes: [u8; 6],
    len: usize,
}

impl RmPlan {
    /// The ModRM (+SIB, +displacement) bytes.
    pub(crate) fn bytes(&self) -> &[u8] {
        let n = if self.len < 6 { self.len } else { 6 };
        &self.bytes[..n]
    }
}

/// One instruction, fully specified except for the REX byte the emitter derives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InstSpec<'a> {
    /// Operand size: drives the `0x66` operand-size prefix and REX.W.
    pub(crate) size: Size,
    /// Opcode bytes, including any `0F`/`0F 38` map escapes.
    pub(crate) opcode: &'a [u8],
    /// ModRM.reg field, as a register number or an opcode extension in `0..=7`.
    pub(crate) reg_field: u8,
    /// The planned r/m operand.
    pub(crate) plan: RmPlan,
    /// A byte-register operand in 4..=7 forces a REX prefix even with no REX bits set.
    pub(crate) force_rex: bool,
    /// A high-byte register operand makes any REX prefix an error.
    pub(crate) forbid_rex: bool,
    /// Immediate bytes (little-endian), only the first `imm_len` are emitted.
    pub(crate) imm: [u8; 8],
    /// Number of immediate bytes to emit.
    pub(crate) imm_len: u8,
}

/// Plan the ModRM bytes for `rm` with the given ModRM.reg field.
pub(crate) fn plan_rm(reg_field: u8, rm: Rm<'_>) -> Result<RmPlan, Error> {
    if reg_field > 15 {
        return Err(Error::BadRegister(reg_field));
    }
    let reg = (reg_field & 7) << 3;
    match rm {
        Rm::Reg(r) => {
            if r.num() >= 16 {
                return Err(Error::BadRegister(r.num()));
            }
            let mut bytes = [0u8; 6];
            bytes[0] = 0xC0 | reg | (r.num() & 7);
            Ok(RmPlan {
                rex_b: r.num() >= 8,
                rex_x: false,
                bytes,
                len: 1,
            })
        }
        Rm::Mem(m) => plan_mem(reg, m),
    }
}

/// Plan a memory operand; `reg` is already shifted into the ModRM.reg position.
fn plan_mem(reg: u8, m: &Mem) -> Result<RmPlan, Error> {
    if let Some(b) = m.base
        && b.num() >= 16
    {
        return Err(Error::BadRegister(b.num()));
    }
    if let Some(ix) = m.index {
        if ix.num() >= 16 {
            return Err(Error::BadRegister(ix.num()));
        }
        if ix.num() == 4 {
            return Err(Error::RspAsIndex);
        }
    }
    let mut bytes = [0u8; 6];

    if m.rip {
        if m.base.is_some() || m.index.is_some() {
            return Err(Error::Unsupported(
                "RIP-relative operand with a base or index register",
            ));
        }
        bytes[0] = 0x05 | reg;
        put_disp32(&mut bytes, 1, m.disp);
        return Ok(RmPlan {
            rex_b: false,
            rex_x: false,
            bytes,
            len: 5,
        });
    }

    let scale_bits = match (m.index, m.scale) {
        (None, _) => 0u8,
        (Some(_), 1) => 0,
        (Some(_), 2) => 1,
        (Some(_), 4) => 2,
        (Some(_), 8) => 3,
        (Some(_), other) => return Err(Error::BadScale(other)),
    };

    match (m.base, m.index) {
        (None, None) => {
            // [disp32]: the SIB form with no base and no index; mod=00 rm=101 would be RIP.
            bytes[0] = 0x04 | reg;
            bytes[1] = 0x25;
            put_disp32(&mut bytes, 2, m.disp);
            Ok(RmPlan {
                rex_b: false,
                rex_x: false,
                bytes,
                len: 6,
            })
        }
        (None, Some(ix)) => {
            // [index*scale + disp32]: SIB with base=101 and mod=00.
            bytes[0] = 0x04 | reg;
            bytes[1] = (scale_bits << 6) | ((ix.num() & 7) << 3) | 0x05;
            put_disp32(&mut bytes, 2, m.disp);
            Ok(RmPlan {
                rex_b: false,
                rex_x: ix.num() >= 8,
                bytes,
                len: 6,
            })
        }
        (Some(base), index) => {
            let bfield = base.num() & 7;
            let need_sib = bfield == 4 || index.is_some();
            // rbp/r13 as a base cannot use mod=00, which would mean "disp32, no base".
            let zero_disp_ok = bfield != 5;
            let fits8 = (-128..=127).contains(&m.disp);
            let (modb, dlen) = if m.disp == 0 && zero_disp_ok {
                (0u8, 0usize)
            } else if fits8 {
                (1u8, 1usize)
            } else {
                (2u8, 4usize)
            };
            let rm_field = if need_sib { 4 } else { bfield };
            bytes[0] = (modb << 6) | reg | rm_field;
            let mut at = 1usize;
            if need_sib {
                let ifield = match index {
                    Some(ix) => ix.num() & 7,
                    None => 4,
                };
                bytes[1] = (scale_bits << 6) | (ifield << 3) | bfield;
                at = 2;
            }
            match dlen {
                1 => bytes[at] = m.disp as i8 as u8,
                4 => put_disp32(&mut bytes, at, m.disp),
                _ => {}
            }
            Ok(RmPlan {
                rex_b: base.num() >= 8,
                rex_x: match index {
                    Some(ix) => ix.num() >= 8,
                    None => false,
                },
                bytes,
                len: if at + dlen < 6 { at + dlen } else { 6 },
            })
        }
    }
}

/// Write a little-endian disp32 at `at`, bounds-checked (never panics).
fn put_disp32(bytes: &mut [u8; 6], at: usize, disp: i32) {
    if let Some(slot) = bytes.get_mut(at..at.saturating_add(4)) {
        slot.copy_from_slice(&disp.to_le_bytes());
    }
}

/// Classify the explicit register operands of an instruction for REX byte-register rules.
///
/// Returns `(force_rex, forbid_rex)`: `force_rex` is set when an 8-bit operand is one of
/// `spl`/`bpl`/`sil`/`dil` or `r8b`..`r15b`, `forbid_rex` when one is `ah`/`ch`/`dh`/`bh`.
pub(crate) fn byte_rules(operands: &[Reg]) -> (bool, bool) {
    let mut force = false;
    let mut forbid = false;
    for r in operands {
        if r.size() == Size::B8 {
            if r.is_high_byte() {
                forbid = true;
            } else if r.num() >= 4 {
                force = true;
            }
        }
    }
    (force, forbid)
}

/// The two operands must have the same width; returns it.
pub(crate) fn same_size(a: Reg, b: Reg) -> Result<Size, Error> {
    if a.size() == b.size() {
        Ok(a.size())
    } else {
        Err(Error::SizeMismatch {
            dst: a.size(),
            src: b.size(),
        })
    }
}

/// An immediate as little-endian bytes, validated against the width of the encoding.
pub(crate) fn immediate(imm: i64, size: Size) -> Result<([u8; 8], u8), Error> {
    let fits = match size {
        Size::B8 => (-128..=255).contains(&imm),
        Size::W16 => (-32768..=65535).contains(&imm),
        Size::D32 => (i32::MIN as i64..=u32::MAX as i64).contains(&imm),
        // REX.W C7 /0 and 0x69 /r take a sign-extended imm32.
        Size::Q64 => (i32::MIN as i64..=i32::MAX as i64).contains(&imm),
    };
    if !fits {
        return Err(Error::ImmediateOutOfRange { value: imm, size });
    }
    // 64-bit immediate operands in the ModRM forms (C7 /0, 81 /r, 69 /r, F7 /0) are an imm32
    // that the CPU sign-extends, so only four bytes are emitted.
    let len = if size == Size::Q64 { 4 } else { size.bytes() };
    Ok((imm.to_le_bytes(), len))
}

/// Check the operand widths of `movzx`/`movsx`: a byte or word source, a wider destination.
pub(crate) fn check_extend(dst: Reg, src_size: Size) -> Result<(), Error> {
    if src_size != Size::B8 && src_size != Size::W16 {
        return Err(Error::Unsupported(
            "sign/zero extension from a source wider than 16 bits",
        ));
    }
    if dst.size() == Size::B8 {
        return Err(Error::UnexpectedSize {
            expected: Size::W16,
            found: dst.size(),
        });
    }
    if src_size == Size::W16 && dst.size() == Size::W16 {
        return Err(Error::UnexpectedSize {
            expected: Size::D32,
            found: dst.size(),
        });
    }
    Ok(())
}
