//! A minimal ELF64 AArch64 loader for system-mode images.
//!
//! Only `ET_EXEC` little-endian AArch64 images with `PT_LOAD` segments are accepted, which is
//! what a freestanding payload linked at `0x4000_0000` produces. Static PIE, dynamic linking
//! and relocations are deliberately out of scope; use the raw loader for flat binaries.

use alloc::vec::Vec;
use core::fmt;

const ELF_HEADER_SIZE: usize = 64;
const PROGRAM_HEADER_SIZE: usize = 56;
const PT_LOAD: u32 = 1;
const ET_EXEC: u16 = 2;
const EM_AARCH64: u16 = 183;

/// One loadable segment.
#[derive(Clone, Copy, Debug)]
pub struct ElfSegment<'a> {
    /// Guest physical address the segment is loaded at.
    pub addr: u64,
    /// Initialised bytes from the file.
    pub data: &'a [u8],
    /// Zero-filled bytes following `data` (bss).
    pub zero_len: u64,
}

/// A parsed ELF image.
#[derive(Clone, Debug)]
pub struct ElfImage<'a> {
    /// Entry point.
    pub entry: u64,
    /// Loadable segments in program-header order.
    pub segments: Vec<ElfSegment<'a>>,
}

/// Why an ELF image was rejected.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ElfError {
    /// The file is shorter than the ELF header.
    TooShort,
    /// Missing the `\x7fELF` magic.
    BadMagic,
    /// Not a 64-bit little-endian ELF file.
    UnsupportedFormat,
    /// Not an AArch64 executable.
    UnsupportedMachine,
    /// Not `ET_EXEC`.
    NotExecutable,
    /// A header field or program header is malformed.
    BadHeader,
    /// A segment points outside the file.
    SegmentOutOfFile,
    /// A segment address or size overflows.
    AddressOverflow,
    /// There is nothing to load.
    NoLoadableSegments,
}

impl fmt::Display for ElfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ElfError::TooShort => "ELF file is too short",
            ElfError::BadMagic => "not an ELF file",
            ElfError::UnsupportedFormat => "expected a 64-bit little-endian ELF file",
            ElfError::UnsupportedMachine => "expected an AArch64 executable",
            ElfError::NotExecutable => "expected an ET_EXEC image",
            ElfError::BadHeader => "malformed ELF header",
            ElfError::SegmentOutOfFile => "ELF segment extends past end of file",
            ElfError::AddressOverflow => "ELF segment address overflows",
            ElfError::NoLoadableSegments => "ELF image has no PT_LOAD segments",
        })
    }
}

fn u16_at(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
        data[offset + 4],
        data[offset + 5],
        data[offset + 6],
        data[offset + 7],
    ])
}

/// Parse an AArch64 `ET_EXEC` ELF image.
pub fn parse(image: &[u8]) -> Result<ElfImage<'_>, ElfError> {
    if image.len() < ELF_HEADER_SIZE {
        return Err(ElfError::TooShort);
    }
    if &image[0..4] != b"\x7fELF" {
        return Err(ElfError::BadMagic);
    }
    if image[4] != 2 || image[5] != 1 || image[6] != 1 {
        return Err(ElfError::UnsupportedFormat);
    }
    if u16_at(image, 16) != ET_EXEC {
        return Err(ElfError::NotExecutable);
    }
    if u16_at(image, 18) != EM_AARCH64 {
        return Err(ElfError::UnsupportedMachine);
    }
    let entry = u64_at(image, 24);
    let phoff = u64_at(image, 32);
    let phentsize = u16_at(image, 54) as usize;
    let phnum = u16_at(image, 56) as usize;
    if phentsize != PROGRAM_HEADER_SIZE || phnum == 0 {
        return Err(ElfError::BadHeader);
    }
    let table_len = phentsize.checked_mul(phnum).ok_or(ElfError::BadHeader)?;
    let table_start = usize::try_from(phoff).map_err(|_| ElfError::BadHeader)?;
    let table_end = table_start
        .checked_add(table_len)
        .ok_or(ElfError::BadHeader)?;
    if table_end > image.len() {
        return Err(ElfError::BadHeader);
    }

    let mut segments = Vec::new();
    for index in 0..phnum {
        let ph = table_start + index * phentsize;
        let p_type = u32_at(image, ph);
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset = u64_at(image, ph + 8);
        let p_vaddr = u64_at(image, ph + 16);
        let p_paddr = u64_at(image, ph + 24);
        let p_filesz = u64_at(image, ph + 32);
        let p_memsz = u64_at(image, ph + 40);
        if p_filesz > p_memsz {
            return Err(ElfError::BadHeader);
        }
        let start = usize::try_from(p_offset).map_err(|_| ElfError::SegmentOutOfFile)?;
        let filesz = usize::try_from(p_filesz).map_err(|_| ElfError::SegmentOutOfFile)?;
        let end = start
            .checked_add(filesz)
            .ok_or(ElfError::SegmentOutOfFile)?;
        if end > image.len() {
            return Err(ElfError::SegmentOutOfFile);
        }
        let addr = if p_paddr != 0 { p_paddr } else { p_vaddr };
        addr.checked_add(p_memsz).ok_or(ElfError::AddressOverflow)?;
        if p_memsz == 0 {
            continue;
        }
        segments.push(ElfSegment {
            addr,
            data: &image[start..end],
            zero_len: p_memsz - p_filesz,
        });
    }
    if segments.is_empty() {
        return Err(ElfError::NoLoadableSegments);
    }
    Ok(ElfImage { entry, segments })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(image: &mut [u8]) {
        image[0..4].copy_from_slice(b"\x7fELF");
        image[4] = 2;
        image[5] = 1;
        image[6] = 1;
        image[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        image[18..20].copy_from_slice(&EM_AARCH64.to_le_bytes());
        image[20..24].copy_from_slice(&1u32.to_le_bytes());
        image[52..54].copy_from_slice(&(ELF_HEADER_SIZE as u16).to_le_bytes());
        image[54..56].copy_from_slice(&(PROGRAM_HEADER_SIZE as u16).to_le_bytes());
        image[56..58].copy_from_slice(&1u16.to_le_bytes());
    }

    #[test]
    fn rejects_bad_images() {
        assert_eq!(parse(&[]).unwrap_err(), ElfError::TooShort);
        let mut image = [0u8; 128];
        assert_eq!(parse(&image).unwrap_err(), ElfError::BadMagic);
        header(&mut image);
        image[18..20].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(parse(&image).unwrap_err(), ElfError::UnsupportedMachine);
        header(&mut image);
        image[16..18].copy_from_slice(&3u16.to_le_bytes());
        assert_eq!(parse(&image).unwrap_err(), ElfError::NotExecutable);
    }

    #[test]
    fn parses_one_load_segment() {
        let mut image = [0u8; 128];
        header(&mut image);
        image[24..32].copy_from_slice(&0x4000_0000u64.to_le_bytes());
        image[32..40].copy_from_slice(&64u64.to_le_bytes());
        // Program header at 64: PT_LOAD, offset 120, vaddr/paddr 0x4000_0000,
        // filesz 4, memsz 8.
        let ph = 64;
        image[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        image[ph + 8..ph + 16].copy_from_slice(&120u64.to_le_bytes());
        image[ph + 16..ph + 24].copy_from_slice(&0x4000_0000u64.to_le_bytes());
        image[ph + 24..ph + 32].copy_from_slice(&0x4000_0000u64.to_le_bytes());
        image[ph + 32..ph + 40].copy_from_slice(&4u64.to_le_bytes());
        image[ph + 40..ph + 48].copy_from_slice(&8u64.to_le_bytes());
        image[120..124].copy_from_slice(b"\x01\x02\x03\x04");
        let parsed = parse(&image).unwrap();
        assert_eq!(parsed.entry, 0x4000_0000);
        assert_eq!(parsed.segments.len(), 1);
        assert_eq!(parsed.segments[0].addr, 0x4000_0000);
        assert_eq!(parsed.segments[0].data, b"\x01\x02\x03\x04");
        assert_eq!(parsed.segments[0].zero_len, 4);
    }
}
