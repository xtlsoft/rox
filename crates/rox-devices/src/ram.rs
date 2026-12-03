//! A flat RAM region.
//!
//! System-mode memory keeps RAM out of the MMIO bus: it is the fast path, and only accesses
//! outside [`Ram::base`], [`Ram::end`)] are dispatched to devices. The helper deliberately
//! exposes bounds-checked slice access so a loader cannot write outside the configured region.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use rox_mem::{MemError, MemErrorKind};

/// A contiguous, zero-filled RAM region placed at a guest physical address.
#[derive(Clone)]
pub struct Ram {
    base: u64,
    bytes: Vec<u8>,
}

impl Ram {
    /// Allocate `len` bytes of zeroed RAM at `base`.
    pub fn new(base: u64, len: usize) -> Self {
        Ram {
            base,
            bytes: vec![0; len],
        }
    }

    /// Wrap an existing byte vector as RAM at `base`.
    pub fn from_bytes(base: u64, bytes: Vec<u8>) -> Self {
        Ram { base, bytes }
    }

    /// Guest physical address of the first byte.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Size in bytes.
    pub fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Whether the region is empty.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// First address past the region.
    pub fn end(&self) -> u64 {
        self.base + self.len()
    }

    /// Whether `[addr, addr + len)` lies entirely inside this region.
    pub fn contains(&self, addr: u64, len: u64) -> bool {
        addr >= self.base
            && addr
                .checked_sub(self.base)
                .and_then(|off| off.checked_add(len))
                .map(|end| end <= self.len())
                .unwrap_or(false)
    }

    /// Byte offset of `[addr, addr + len)`, or `None` when it is outside the region.
    pub fn offset_of(&self, addr: u64, len: u64) -> Option<usize> {
        if !self.contains(addr, len) {
            return None;
        }
        usize::try_from(addr - self.base).ok()
    }

    /// Read bytes from RAM.
    pub fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        let len = buf.len() as u64;
        let off = self
            .offset_of(addr, len)
            .ok_or_else(|| MemError::new(addr, MemErrorKind::Unmapped))?;
        buf.copy_from_slice(&self.bytes[off..off + buf.len()]);
        Ok(())
    }

    /// Write bytes into RAM.
    pub fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        let len = buf.len() as u64;
        let off = self
            .offset_of(addr, len)
            .ok_or_else(|| MemError::new(addr, MemErrorKind::Unmapped))?;
        self.bytes[off..off + buf.len()].copy_from_slice(buf);
        Ok(())
    }

    /// Borrow `len` bytes at `addr`.
    pub fn slice(&self, addr: u64, len: usize) -> Result<&[u8], MemError> {
        let off = self
            .offset_of(addr, len as u64)
            .ok_or_else(|| MemError::new(addr, MemErrorKind::Unmapped))?;
        Ok(&self.bytes[off..off + len])
    }

    /// Borrow `len` bytes at `addr` mutably.
    pub fn slice_mut(&mut self, addr: u64, len: usize) -> Result<&mut [u8], MemError> {
        let off = self
            .offset_of(addr, len as u64)
            .ok_or_else(|| MemError::new(addr, MemErrorKind::Unmapped))?;
        Ok(&mut self.bytes[off..off + len])
    }

    /// The whole region as a slice.
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// The whole region as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl fmt::Debug for Ram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ram")
            .field("base", &format_args!("{:#x}", self.base))
            .field("len", &format_args!("{:#x}", self.len()))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_and_round_trip() {
        let mut ram = Ram::new(0x4000_0000, 0x1000);
        assert!(ram.contains(0x4000_0000, 0x1000));
        assert!(!ram.contains(0x4000_0fff, 2));
        ram.write(0x4000_0100, b"hello").unwrap();
        let mut buf = [0u8; 5];
        ram.read(0x4000_0100, &mut buf).unwrap();
        assert_eq!(&buf, b"hello");
        assert_eq!(ram.slice(0x4000_0100, 5).unwrap(), b"hello");
        ram.slice_mut(0x4000_0100, 1).unwrap()[0] = b'H';
        assert_eq!(ram.slice(0x4000_0100, 5).unwrap(), b"Hello");
        assert_eq!(
            ram.read(0x4000_0fff, &mut [0u8; 2]).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
        assert_eq!(
            ram.write(0x3fff_ffff, &[0]).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
        assert_eq!(ram.end(), 0x4000_1000);
    }
}
