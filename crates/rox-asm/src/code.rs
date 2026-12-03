//! Finished code: bytes, label offsets and absolute relocations.

use alloc::vec::Vec;

use crate::{Error, Label};

/// Width and signedness of an absolute relocation site.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RelocKind {
    /// A 32-bit absolute address (`imm32` or `disp32` holding an address).
    Abs32,
    /// A 64-bit absolute address (`mov r64, imm64`).
    Abs64,
}

/// An absolute reference that can only be resolved once the code has a load address.
///
/// Relative references inside the block are already resolved by
/// [`Assembler::finish`](crate::Assembler::finish); these are the ones that need the address of
/// the code cache, a runtime helper, or a label the caller places itself.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Relocation {
    /// Byte offset of the field inside [`Code::bytes`].
    pub site: u32,
    /// The label whose final address must be written at `site`.
    pub label: Label,
    /// Constant added to the label address before it is written.
    pub addend: i64,
    /// Width of the field at `site`.
    pub kind: RelocKind,
}

/// Encoded code, with the offset of every label and the absolute relocations left to the caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Code {
    bytes: Vec<u8>,
    labels: Vec<Option<u32>>,
    relocations: Vec<Relocation>,
}

impl Code {
    pub(crate) fn new(
        bytes: Vec<u8>,
        labels: Vec<Option<u32>>,
        relocations: Vec<Relocation>,
    ) -> Code {
        Code {
            bytes,
            labels,
            relocations,
        }
    }

    /// The encoded bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Number of encoded bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether no bytes were emitted.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The offset of a bound label, or `None` if it was never bound.
    pub fn label_offset(&self, label: Label) -> Option<u32> {
        self.labels.get(label.id() as usize).copied().flatten()
    }

    /// The absolute address of a bound label, given the address the block was placed at.
    pub fn label_address(&self, label: Label, base: u64) -> Option<u64> {
        self.label_offset(label)
            .map(|off| base.wrapping_add(u64::from(off)))
    }

    /// The absolute relocations that still have to be applied.
    pub fn relocations(&self) -> &[Relocation] {
        &self.relocations
    }

    /// Consume the code and return its bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Patch every absolute relocation for a block placed at `base`.
    ///
    /// The value written is `base + label_offset + addend`. Relative fixups were already
    /// resolved by [`Assembler::finish`](crate::Assembler::finish), so this only has to be called
    /// once the caller knows where the block lives.
    pub fn resolve_absolute(&mut self, base: u64) -> Result<(), Error> {
        for reloc in &self.relocations {
            let offset = self
                .labels
                .get(reloc.label.id() as usize)
                .copied()
                .flatten()
                .ok_or(Error::UnboundLabel(reloc.label.id()))?;
            let value = base
                .wrapping_add(u64::from(offset))
                .wrapping_add(reloc.addend as u64);
            match reloc.kind {
                RelocKind::Abs64 => {
                    let at = reloc.site as usize;
                    let slot = self
                        .bytes
                        .get_mut(at..at.saturating_add(8))
                        .ok_or(Error::Internal("abs64 relocation site out of range"))?;
                    slot.copy_from_slice(&value.to_le_bytes());
                }
                RelocKind::Abs32 => {
                    let value = u32::try_from(value).map_err(|_| Error::DisplacementOutOfRange)?;
                    let at = reloc.site as usize;
                    let slot = self
                        .bytes
                        .get_mut(at..at.saturating_add(4))
                        .ok_or(Error::Internal("abs32 relocation site out of range"))?;
                    slot.copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        Ok(())
    }
}
