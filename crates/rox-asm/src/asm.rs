//! The [`Assembler`]: code buffer, labels, fixups, branches and data movement.

use alloc::vec::Vec;

use crate::code::{Code, RelocKind, Relocation};
use crate::cond::Cond;
use crate::encode::{InstSpec, Rm, byte_rules, check_extend, immediate, plan_rm, same_size};
use crate::error::Error;
use crate::label::Label;
use crate::mem::Mem;
use crate::reg::{Reg, Size};

/// A 32-bit self-relative fixup site, resolved by [`Assembler::finish`].
#[derive(Clone, Copy, Debug)]
struct Fixup {
    site: u32,
    label: Label,
    addend: i64,
}

/// Code cut out of an [Assembler] by [Assembler::cut], to be placed again by
/// [Assembler::paste]: its bytes with the labels bound inside it and the branch fixups and
/// relocations whose fields lie inside it, all relative to its first byte.
#[derive(Clone, Debug, Default)]
pub struct Chunk {
    bytes: Vec<u8>,
    labels: Vec<(u32, u32)>,
    fixups: Vec<Fixup>,
    relocations: Vec<Relocation>,
}

impl Chunk {
    /// The chunk's size in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// The chunk holds no code.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// An x86-64 code emitter with labels, self-relative fixups and absolute relocations.
///
/// `Assembler` owns a byte buffer; emitters append to it in program order. Labels are allocated
/// with [`Assembler::label`] and bound to the current offset with [`Assembler::bind`], so
/// forward and backward branches look the same. [`Assembler::finish`] resolves every 32-bit
/// self-relative reference and returns [`Code`].
///
/// All emitters return `Result<(), Error>`; the assembler never panics, whatever operands it is
/// given.
///
/// ```
/// use rox_asm::{Assembler, Reg};
///
/// let mut a = Assembler::new();
/// a.mov_rr(Reg::RAX, Reg::RCX)?;
/// a.add_ri(Reg::RAX, 4)?;
/// a.ret()?;
/// assert_eq!(a.bytes(), &[0x48, 0x89, 0xC8, 0x48, 0x83, 0xC0, 0x04, 0xC3]);
/// # Ok::<(), rox_asm::Error>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct Assembler {
    buf: Vec<u8>,
    labels: Vec<Option<u32>>,
    fixups: Vec<Fixup>,
    relocations: Vec<Relocation>,
    /// Labels bound by [`Assembler::mark`], in emission order, until taken.
    marks: Vec<Label>,
}

impl Assembler {
    /// A new, empty assembler.
    pub fn new() -> Assembler {
        Assembler::default()
    }

    /// A new assembler whose buffer has room for `capacity` bytes.
    pub fn with_capacity(capacity: usize) -> Assembler {
        Assembler {
            buf: Vec::with_capacity(capacity),
            labels: Vec::new(),
            fixups: Vec::new(),
            relocations: Vec::new(),
            marks: Vec::new(),
        }
    }

    /// Number of bytes emitted so far, which is also the current code offset.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether nothing has been emitted yet.
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// The bytes emitted so far. Branch displacements are placeholders until
    /// [`Assembler::finish`].
    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }

    // ---------------------------------------------------------------- labels

    /// Allocate a new, unbound label.
    pub fn label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label::from_id(id)
    }

    /// Bind `label` to the current code offset.
    ///
    /// Fails with [`Error::UnknownLabel`] if the label came from another assembler and with
    /// [`Error::LabelAlreadyBound`] if it is already bound.
    pub fn bind(&mut self, label: Label) -> Result<(), Error> {
        let offset = self.here()?;
        let slot = self
            .labels
            .get_mut(label.id() as usize)
            .ok_or(Error::UnknownLabel(label.id()))?;
        if slot.is_some() {
            return Err(Error::LabelAlreadyBound(label.id()));
        }
        *slot = Some(offset);
        Ok(())
    }

    /// Bind a fresh label here and remember it as a mark.
    ///
    /// A mark names the instruction emitted next, for a caller that needs a side table of
    /// interesting instruction offsets (for example, host instructions that may fault) from code
    /// it does not emit itself. Marks follow their code through [Assembler::cut] and
    /// [Assembler::paste] like any label; [Assembler::take_marks] hands them over.
    pub fn mark(&mut self) -> Result<Label, Error> {
        let label = self.label();
        self.bind(label)?;
        self.marks.push(label);
        Ok(label)
    }

    /// The marks recorded since the last call, oldest first.
    pub fn take_marks(&mut self) -> Vec<Label> {
        core::mem::take(&mut self.marks)
    }

    /// Remove the code from offset `from` to the end and return it as a [Chunk].
    ///
    /// Label-based branches stay correct in both directions once the chunk is pasted back
    /// (they are resolved at [Assembler::finish]); a label bound exactly at the end now names
    /// `from`, the code that follows. The caller must not have emitted position-dependent raw
    /// bytes in the range that point outside it (or into it from outside).
    pub fn cut(&mut self, from: usize) -> Result<Chunk, Error> {
        let end = self.here()?;
        let from = u32::try_from(from).map_err(|_| Error::BufferTooLarge)?;
        if from > end {
            return Err(Error::Internal("cut start past the end"));
        }
        let mut chunk = Chunk {
            bytes: self.buf.split_off(from as usize),
            ..Chunk::default()
        };
        for (id, slot) in self.labels.iter_mut().enumerate() {
            match *slot {
                Some(offset) if offset >= from && offset < end => {
                    chunk.labels.push((id as u32, offset - from));
                    *slot = None;
                }
                Some(offset) if offset == end => *slot = Some(from),
                _ => {}
            }
        }
        self.fixups.retain(|fixup| {
            if fixup.site >= from {
                chunk.fixups.push(Fixup {
                    site: fixup.site - from,
                    ..*fixup
                });
                false
            } else {
                true
            }
        });
        self.relocations.retain(|reloc| {
            if reloc.site >= from {
                chunk.relocations.push(Relocation {
                    site: reloc.site - from,
                    ..*reloc
                });
                false
            } else {
                true
            }
        });
        Ok(chunk)
    }

    /// Append a [Chunk] from [Assembler::cut] at the current end and return its new offset.
    pub fn paste(&mut self, chunk: Chunk) -> Result<usize, Error> {
        let base = self.here()?;
        self.extend(&chunk.bytes)?;
        for (id, offset) in chunk.labels {
            let slot = self
                .labels
                .get_mut(id as usize)
                .ok_or(Error::UnknownLabel(id))?;
            if slot.is_some() {
                return Err(Error::LabelAlreadyBound(id));
            }
            *slot = Some(base + offset);
        }
        for fixup in chunk.fixups {
            self.fixups.push(Fixup {
                site: base + fixup.site,
                ..fixup
            });
        }
        for reloc in chunk.relocations {
            self.relocations.push(Relocation {
                site: base + reloc.site,
                ..reloc
            });
        }
        Ok(base as usize)
    }

    /// The offset of a label, if it has been bound.
    pub fn label_offset(&self, label: Label) -> Option<u32> {
        self.labels.get(label.id() as usize).copied().flatten()
    }

    /// Finish the block: resolve every self-relative fixup and hand back the code.
    ///
    /// Fails with [`Error::UnboundLabel`] if a branch, RIP-relative reference or relocation names
    /// a label that was never bound, and with [`Error::DisplacementOutOfRange`] if a relative
    /// reference does not fit in 32 bits.
    pub fn finish(mut self) -> Result<Code, Error> {
        let fixups = core::mem::take(&mut self.fixups);
        for fixup in fixups {
            let target = self
                .labels
                .get(fixup.label.id() as usize)
                .copied()
                .flatten()
                .ok_or(Error::UnboundLabel(fixup.label.id()))?;
            let displacement = i64::from(target) + fixup.addend - (i64::from(fixup.site) + 4);
            let displacement =
                i32::try_from(displacement).map_err(|_| Error::DisplacementOutOfRange)?;
            let at = fixup.site as usize;
            let slot = self
                .buf
                .get_mut(at..at.saturating_add(4))
                .ok_or(Error::Internal("branch fixup site out of range"))?;
            slot.copy_from_slice(&displacement.to_le_bytes());
        }
        for reloc in &self.relocations {
            if self
                .labels
                .get(reloc.label.id() as usize)
                .copied()
                .flatten()
                .is_none()
            {
                return Err(Error::UnboundLabel(reloc.label.id()));
            }
        }
        Ok(Code::new(self.buf, self.labels, self.relocations))
    }

    // -------------------------------------------------------------- plumbing

    /// The current offset, or an error when the buffer is too large for 32-bit relocations.
    fn here(&self) -> Result<u32, Error> {
        u32::try_from(self.buf.len()).map_err(|_| Error::BufferTooLarge)
    }

    pub(crate) fn byte(&mut self, byte: u8) -> Result<(), Error> {
        if self.buf.len() >= u32::MAX as usize {
            return Err(Error::BufferTooLarge);
        }
        self.buf.push(byte);
        Ok(())
    }

    pub(crate) fn extend(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if self.buf.len().saturating_add(bytes.len()) > u32::MAX as usize {
            return Err(Error::BufferTooLarge);
        }
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    /// Append raw bytes: data tables, or an instruction the typed API does not cover.
    pub fn raw(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.extend(bytes)
    }

    fn check_label(&self, label: Label) -> Result<(), Error> {
        if self.labels.get(label.id() as usize).is_some() {
            Ok(())
        } else {
            Err(Error::UnknownLabel(label.id()))
        }
    }

    /// Emit a 4-byte self-relative field for `label` and record the fixup.
    pub(crate) fn rel32(&mut self, label: Label, addend: i64) -> Result<(), Error> {
        let site = self.here()?;
        self.extend(&[0u8; 4])?;
        self.fixups.push(Fixup {
            site,
            label,
            addend,
        });
        Ok(())
    }

    /// Emit one instruction from a full spec.
    pub(crate) fn emit_inst(&mut self, spec: &InstSpec<'_>) -> Result<(), Error> {
        if spec.size == Size::W16 {
            self.byte(0x66)?;
        }
        let mut rex = (spec.reg_field >> 3) << 2;
        if spec.size == Size::Q64 {
            rex |= 0x08;
        }
        if spec.plan.rex_x {
            rex |= 0x02;
        }
        if spec.plan.rex_b {
            rex |= 0x01;
        }
        if rex != 0 || spec.force_rex {
            if spec.forbid_rex {
                return Err(Error::HighByteWithRex);
            }
            self.byte(0x40 | rex)?;
        }
        self.extend(spec.opcode)?;
        self.extend(spec.plan.bytes())?;
        for imm_byte in spec.imm.iter().take(spec.imm_len as usize) {
            self.byte(*imm_byte)?;
        }
        Ok(())
    }

    /// Emit an instruction with a ModRM r/m operand and no immediate.
    pub(crate) fn enc(
        &mut self,
        size: Size,
        opcode: &[u8],
        reg_field: u8,
        rm: Rm<'_>,
        operands: &[Reg],
    ) -> Result<(), Error> {
        self.enc_imm(size, opcode, reg_field, rm, operands, [0u8; 8], 0)
    }

    /// Emit an instruction with a ModRM r/m operand and an immediate.
    // The operand list is explicit: this is the single place that assembles an InstSpec, and
    // grouping the pieces into a struct would only move the argument list to the callers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enc_imm(
        &mut self,
        size: Size,
        opcode: &[u8],
        reg_field: u8,
        rm: Rm<'_>,
        operands: &[Reg],
        imm: [u8; 8],
        imm_len: u8,
    ) -> Result<(), Error> {
        let plan = plan_rm(reg_field, rm)?;
        let (force_rex, forbid_rex) = byte_rules(operands);
        self.emit_inst(&InstSpec {
            size,
            opcode,
            reg_field,
            plan,
            force_rex,
            forbid_rex,
            imm,
            imm_len,
        })
    }

    /// Emit `B0+rb`/`B8+rd` plus an immediate, deriving REX.W and REX.B.
    fn imm_to_reg(
        &mut self,
        size: Size,
        opcode: u8,
        reg: Reg,
        imm: &[u8; 8],
        imm_len: u8,
    ) -> Result<(), Error> {
        if size == Size::W16 {
            self.byte(0x66)?;
        }
        let byte_reg_needs_rex = size == Size::B8 && !reg.is_high_byte() && reg.num() >= 4;
        let needs_rex = size == Size::Q64 || reg.num() >= 8 || byte_reg_needs_rex;
        if needs_rex {
            if reg.is_high_byte() {
                return Err(Error::HighByteWithRex);
            }
            let mut rex = 0u8;
            if size == Size::Q64 {
                rex |= 0x08;
            }
            if reg.num() >= 8 {
                rex |= 0x01;
            }
            self.byte(0x40 | rex)?;
        }
        self.byte(opcode | (reg.num() & 7))?;
        for imm_byte in imm.iter().take(imm_len as usize) {
            self.byte(*imm_byte)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------- branches

    /// `jmp rel32` to a label.
    pub fn jmp(&mut self, target: Label) -> Result<(), Error> {
        self.check_label(target)?;
        self.byte(0xE9)?;
        self.rel32(target, 0)
    }

    /// `jcc rel32` to a label. The long (32-bit displacement) form is always used, so the
    /// encoding does not depend on the distance and patches are always four bytes wide.
    pub fn jcc(&mut self, cond: Cond, target: Label) -> Result<(), Error> {
        self.check_label(target)?;
        self.extend(&[0x0F, 0x80 | cond.code()])?;
        self.rel32(target, 0)
    }

    /// `call rel32` to a label.
    pub fn call(&mut self, target: Label) -> Result<(), Error> {
        self.check_label(target)?;
        self.byte(0xE8)?;
        self.rel32(target, 0)
    }

    /// `jmp r64` (indirect).
    pub fn jmp_r(&mut self, target: Reg) -> Result<(), Error> {
        if target.size() != Size::Q64 {
            return Err(Error::UnexpectedSize {
                expected: Size::Q64,
                found: target.size(),
            });
        }
        self.enc(Size::D32, &[0xFF], 4, Rm::Reg(target), &[])
    }

    /// `jmp qword ptr [mem]` (indirect).
    pub fn jmp_m(&mut self, target: &Mem) -> Result<(), Error> {
        self.enc(Size::D32, &[0xFF], 4, Rm::Mem(target), &[])
    }

    /// `call r64` (indirect).
    pub fn call_r(&mut self, target: Reg) -> Result<(), Error> {
        if target.size() != Size::Q64 {
            return Err(Error::UnexpectedSize {
                expected: Size::Q64,
                found: target.size(),
            });
        }
        self.enc(Size::D32, &[0xFF], 2, Rm::Reg(target), &[])
    }

    /// `call qword ptr [mem]` (indirect).
    pub fn call_m(&mut self, target: &Mem) -> Result<(), Error> {
        self.enc(Size::D32, &[0xFF], 2, Rm::Mem(target), &[])
    }

    /// `ret`.
    pub fn ret(&mut self) -> Result<(), Error> {
        self.byte(0xC3)
    }

    /// `ret imm16`: pop the return address and add `bytes` to `rsp`.
    pub fn ret_imm(&mut self, bytes: u16) -> Result<(), Error> {
        self.byte(0xC2)?;
        self.extend(&bytes.to_le_bytes())
    }
    // -------------------------------------------------------- data movement

    /// `mov dst, src` between registers of the same width.
    pub fn mov_rr(&mut self, dst: Reg, src: Reg) -> Result<(), Error> {
        let size = same_size(dst, src)?;
        let opcode: &[u8] = if size == Size::B8 { &[0x88] } else { &[0x89] };
        self.enc(size, opcode, src.num(), Rm::Reg(dst), &[dst, src])
    }

    /// `mov dst, [src]` (load).
    pub fn mov_rm(&mut self, dst: Reg, src: &Mem) -> Result<(), Error> {
        let opcode: &[u8] = if dst.size() == Size::B8 {
            &[0x8A]
        } else {
            &[0x8B]
        };
        self.enc(dst.size(), opcode, dst.num(), Rm::Mem(src), &[dst])
    }

    /// `mov [dst], src` (store).
    pub fn mov_mr(&mut self, dst: &Mem, src: Reg) -> Result<(), Error> {
        let opcode: &[u8] = if src.size() == Size::B8 {
            &[0x88]
        } else {
            &[0x89]
        };
        self.enc(src.size(), opcode, src.num(), Rm::Mem(dst), &[src])
    }

    /// `mov dst, imm`.
    ///
    /// The shortest encoding that preserves the value is used:
    ///
    /// * 8/16/32-bit destinations: `B0+rb` / `B8+rd` with the full-width immediate;
    /// * 64-bit destinations with a value in `0..=u32::MAX`: the 32-bit `mov` form, which
    ///   zero-extends (5 bytes instead of 10);
    /// * 64-bit destinations with a value in `i32`: `REX.W C7 /0 id`, which sign-extends;
    /// * otherwise `REX.W B8+rd imm64`.
    pub fn mov_ri(&mut self, dst: Reg, imm: i64) -> Result<(), Error> {
        match dst.size() {
            Size::B8 => {
                let (bytes, len) = immediate(imm, Size::B8)?;
                self.imm_to_reg(Size::B8, 0xB0, dst, &bytes, len)
            }
            Size::W16 => {
                let (bytes, len) = immediate(imm, Size::W16)?;
                self.imm_to_reg(Size::W16, 0xB8, dst, &bytes, len)
            }
            Size::D32 => {
                let (bytes, len) = immediate(imm, Size::D32)?;
                self.imm_to_reg(Size::D32, 0xB8, dst, &bytes, len)
            }
            Size::Q64 => {
                if (0..=u32::MAX as i64).contains(&imm) {
                    // mov r32, imm32 zero-extends into the 64-bit register.
                    let narrow = dst.with_size(Size::D32);
                    self.imm_to_reg(Size::D32, 0xB8, narrow, &imm.to_le_bytes(), 4)
                } else if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) {
                    // REX.W C7 /0 id: the imm32 is sign-extended.
                    self.enc_imm(
                        Size::Q64,
                        &[0xC7],
                        0,
                        Rm::Reg(dst),
                        &[dst],
                        imm.to_le_bytes(),
                        4,
                    )
                } else {
                    self.imm_to_reg(Size::Q64, 0xB8, dst, &imm.to_le_bytes(), 8)
                }
            }
        }
    }

    /// `movabs dst, imm64`: always the 10-byte form, for values that change at patch time.
    pub fn movabs(&mut self, dst: Reg, imm: u64) -> Result<(), Error> {
        if dst.size() != Size::Q64 {
            return Err(Error::UnexpectedSize {
                expected: Size::Q64,
                found: dst.size(),
            });
        }
        self.imm_to_reg(Size::Q64, 0xB8, dst, &imm.to_le_bytes(), 8)
    }

    /// `movabs dst, label`: put the absolute address of a label in a register.
    ///
    /// The eight immediate bytes are left as zeroes and an [`RelocKind::Abs64`] relocation is
    /// recorded, to be applied by [`Code::resolve_absolute`] once the block has an address.
    pub fn mov_label_abs(&mut self, dst: Reg, label: Label) -> Result<(), Error> {
        if dst.size() != Size::Q64 {
            return Err(Error::UnexpectedSize {
                expected: Size::Q64,
                found: dst.size(),
            });
        }
        self.check_label(label)?;
        self.imm_to_reg(Size::Q64, 0xB8, dst, &[0u8; 8], 8)?;
        let site = self
            .here()?
            .checked_sub(8)
            .ok_or(Error::Internal("mov_label_abs site"))?;
        self.relocations.push(Relocation {
            site,
            label,
            addend: 0,
            kind: RelocKind::Abs64,
        });
        Ok(())
    }

    /// `mov dst32, label`: the low 32 bits of a label's address, as an absolute relocation.
    ///
    /// rox places guest code and the code cache below 1 GiB, so a 32-bit absolute address is
    /// usable there and saves five bytes over the `imm64` form. [`Code::resolve_absolute`]
    /// checks that the resolved value really fits in 32 bits.
    pub fn mov_label_abs32(&mut self, dst: Reg, label: Label) -> Result<(), Error> {
        if dst.size() != Size::D32 {
            return Err(Error::UnexpectedSize {
                expected: Size::D32,
                found: dst.size(),
            });
        }
        self.check_label(label)?;
        self.imm_to_reg(Size::D32, 0xB8, dst, &[0u8; 8], 4)?;
        let site = self
            .here()?
            .checked_sub(4)
            .ok_or(Error::Internal("mov_label_abs32 site"))?;
        self.relocations.push(Relocation {
            site,
            label,
            addend: 0,
            kind: RelocKind::Abs32,
        });
        Ok(())
    }

    /// `mov [dst], imm`.
    pub fn mov_mi(&mut self, dst: &Mem, imm: i64, size: Size) -> Result<(), Error> {
        let opcode: &[u8] = if size == Size::B8 { &[0xC6] } else { &[0xC7] };
        let (bytes, len) = immediate(imm, size)?;
        self.enc_imm(size, opcode, 0, Rm::Mem(dst), &[], bytes, len)
    }

    /// `lea dst, [src]`.
    pub fn lea(&mut self, dst: Reg, src: &Mem) -> Result<(), Error> {
        if dst.size() == Size::B8 {
            return Err(Error::UnexpectedSize {
                expected: Size::D32,
                found: dst.size(),
            });
        }
        self.enc(dst.size(), &[0x8D], dst.num(), Rm::Mem(src), &[dst])
    }

    /// `lea dst, [rip + label]`: the address of a label, as a 32-bit self-relative reference.
    pub fn lea_label(&mut self, dst: Reg, label: Label) -> Result<(), Error> {
        if dst.size() == Size::B8 {
            return Err(Error::UnexpectedSize {
                expected: Size::D32,
                found: dst.size(),
            });
        }
        self.check_label(label)?;
        let rip = Mem::rip();
        self.enc(dst.size(), &[0x8D], dst.num(), Rm::Mem(&rip), &[dst])?;
        let site = self
            .here()?
            .checked_sub(4)
            .ok_or(Error::Internal("lea_label site"))?;
        self.fixups.push(Fixup {
            site,
            label,
            addend: 0,
        });
        Ok(())
    }

    /// `movzx dst, src` from an 8- or 16-bit register.
    pub fn movzx_rr(&mut self, dst: Reg, src: Reg) -> Result<(), Error> {
        check_extend(dst, src.size())?;
        let opcode: &[u8] = if src.size() == Size::B8 {
            &[0x0F, 0xB6]
        } else {
            &[0x0F, 0xB7]
        };
        self.enc(dst.size(), opcode, dst.num(), Rm::Reg(src), &[dst, src])
    }

    /// `movzx dst, [src]` from an 8- or 16-bit memory operand.
    pub fn movzx_rm(&mut self, dst: Reg, src: &Mem, src_size: Size) -> Result<(), Error> {
        check_extend(dst, src_size)?;
        let opcode: &[u8] = if src_size == Size::B8 {
            &[0x0F, 0xB6]
        } else {
            &[0x0F, 0xB7]
        };
        self.enc(dst.size(), opcode, dst.num(), Rm::Mem(src), &[dst])
    }
    /// `movsx dst, src` from an 8- or 16-bit register.
    pub fn movsx_rr(&mut self, dst: Reg, src: Reg) -> Result<(), Error> {
        check_extend(dst, src.size())?;
        let opcode: &[u8] = if src.size() == Size::B8 {
            &[0x0F, 0xBE]
        } else {
            &[0x0F, 0xBF]
        };
        self.enc(dst.size(), opcode, dst.num(), Rm::Reg(src), &[dst, src])
    }

    /// `movsx dst, [src]` from an 8- or 16-bit memory operand.
    pub fn movsx_rm(&mut self, dst: Reg, src: &Mem, src_size: Size) -> Result<(), Error> {
        check_extend(dst, src_size)?;
        let opcode: &[u8] = if src_size == Size::B8 {
            &[0x0F, 0xBE]
        } else {
            &[0x0F, 0xBF]
        };
        self.enc(dst.size(), opcode, dst.num(), Rm::Mem(src), &[dst])
    }

    /// `movsxd dst, src`: sign-extend a 32-bit register into a 64-bit one.
    pub fn movsxd_rr(&mut self, dst: Reg, src: Reg) -> Result<(), Error> {
        if dst.size() != Size::Q64 || src.size() != Size::D32 {
            return Err(Error::UnexpectedSize {
                expected: Size::Q64,
                found: dst.size(),
            });
        }
        self.enc(Size::Q64, &[0x63], dst.num(), Rm::Reg(src), &[dst, src])
    }

    /// `movsxd dst, [src]`: sign-extend a 32-bit memory operand into a 64-bit register.
    pub fn movsxd_rm(&mut self, dst: Reg, src: &Mem) -> Result<(), Error> {
        if dst.size() != Size::Q64 {
            return Err(Error::UnexpectedSize {
                expected: Size::Q64,
                found: dst.size(),
            });
        }
        self.enc(Size::Q64, &[0x63], dst.num(), Rm::Mem(src), &[dst])
    }
}
