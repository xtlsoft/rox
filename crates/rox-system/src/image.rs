//! The arm64 Linux `Image` boot-protocol header.
//!
//! The 64-byte header starts at offset 0 of the image. The first two words are executable
//! code; the fields the loader needs are:
//!
//! | Offset | Field |
//! |--------|-------|
//! | 0x08 | `text_offset` (u64) |
//! | 0x10 | `image_size` (u64) |
//! | 0x18 | `flags` (u64) |
//! | 0x38 | magic `ARM\x64` |
//!
//! `text_offset` is deprecated in modern kernels and is usually zero. It is used directly: a
//! modern Image with `text_offset = 0` loads at `RAM_BASE`, which must be 2 MiB aligned;
//! older kernels set 0x80000. The image's first instruction is the entry point.

use core::fmt;

/// Magic at image offset 0x38, little endian (`"ARM\x64"`).
pub const IMAGE_MAGIC: u32 = 0x644d_5241;
/// Size of the arm64 Image header.
pub const IMAGE_HEADER_SIZE: usize = 64;
/// Load offset used for a PE/EFI arm64 Image (2 MiB above RAM base).
pub const PE_LOAD_OFFSET: u64 = 0x20_0000;

/// Historical load offset used by older arm64 kernels (512 KiB).
///
/// Modern kernels set `text_offset = 0` and load at the start of RAM; this constant is kept
/// for documentation and callers that build old-style images.
pub const DEFAULT_TEXT_OFFSET: u64 = 0x8_0000;

/// Parsed arm64 `Image` header.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ImageHeader {
    /// `text_offset` as stored in the header (zero for modern kernels).
    pub text_offset: u64,
    /// Effective image size in bytes (header value, or the file length when zero).
    pub image_size: u64,
    /// Header flags (bit 0 is endianness, bit 1..3 page-size hints).
    pub flags: u64,
}

impl ImageHeader {
    /// Load offset from the beginning of RAM.
    pub const fn load_offset(&self) -> u64 {
        self.text_offset
    }

    /// Whether the image declares itself big-endian.
    pub const fn big_endian(&self) -> bool {
        self.flags & 1 != 0
    }
}

/// Why an `Image` was rejected.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImageError {
    /// The file is shorter than the 64-byte header.
    TooShort,
    /// The magic at offset 0x38 is not `ARM\x64`.
    BadMagic,
    /// The header declares a big-endian image.
    UnsupportedEndianness,
    /// The declared `image_size` is smaller than the header or larger than the file.
    BadImageSize {
        /// Declared (or effective) size.
        image_size: u64,
        /// Bytes actually available.
        file_size: u64,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::TooShort => {
                write!(f, "arm64 Image is shorter than {IMAGE_HEADER_SIZE} bytes")
            }
            ImageError::BadMagic => f.write_str("missing ARM\x64 Image magic at offset 0x38"),
            ImageError::UnsupportedEndianness => {
                f.write_str("big-endian arm64 Images are unsupported")
            }
            ImageError::BadImageSize {
                image_size,
                file_size,
            } => write!(
                f,
                "arm64 Image size {image_size:#x} is invalid for a {file_size:#x}-byte file"
            ),
        }
    }
}

fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

/// Parse and validate the arm64 `Image` header.
/// Whether the image is a PE/EFI container (`MZ`, `PE\0\0` at `e_lfanew`).
///
/// QEMU's arm64 boot path places such an Image at `RAM_BASE + 2 MiB` and enters at the
/// load base; the embedded arm64 Image header is still present at 0x38.
pub fn is_pe_image(bytes: &[u8]) -> bool {
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return false;
    }
    let e_lfanew = u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()) as usize;
    e_lfanew
        .checked_add(4)
        .is_some_and(|end| end <= bytes.len() && &bytes[e_lfanew..end] == b"PE\0\0")
}

pub fn parse(bytes: &[u8]) -> Result<ImageHeader, ImageError> {
    if bytes.len() < IMAGE_HEADER_SIZE {
        return Err(ImageError::TooShort);
    }
    let magic = u32::from_le_bytes(bytes[0x38..0x3c].try_into().unwrap());
    if magic != IMAGE_MAGIC {
        return Err(ImageError::BadMagic);
    }
    let text_offset = u64_at(bytes, 0x08);
    let declared_size = u64_at(bytes, 0x10);
    let flags = u64_at(bytes, 0x18);
    if flags & 1 != 0 {
        return Err(ImageError::UnsupportedEndianness);
    }
    let file_size = bytes.len() as u64;
    let image_size = if declared_size == 0 {
        file_size
    } else {
        declared_size
    };
    if image_size < IMAGE_HEADER_SIZE as u64 || image_size > file_size {
        return Err(ImageError::BadImageSize {
            image_size,
            file_size,
        });
    }
    Ok(ImageHeader {
        text_offset,
        image_size,
        flags,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(text_offset: u64, image_size: u64, flags: u64) -> Vec<u8> {
        let mut bytes = vec![0u8; IMAGE_HEADER_SIZE];
        bytes[0x08..0x10].copy_from_slice(&text_offset.to_le_bytes());
        bytes[0x10..0x18].copy_from_slice(&image_size.to_le_bytes());
        bytes[0x18..0x20].copy_from_slice(&flags.to_le_bytes());
        bytes[0x38..0x3c].copy_from_slice(&IMAGE_MAGIC.to_le_bytes());
        bytes
    }

    #[test]
    fn parses_header_and_text_offset() {
        let bytes = header(0, 0, 0);
        let parsed = parse(&bytes).unwrap();
        assert_eq!(parsed.text_offset, 0);
        assert_eq!(parsed.image_size, IMAGE_HEADER_SIZE as u64);
        assert_eq!(
            parsed.load_offset(),
            0,
            "modern text_offset=0 loads at RAM_BASE"
        );
        assert!(!parsed.big_endian());

        let mut bytes = header(0x20_0000, IMAGE_HEADER_SIZE as u64, 0);
        bytes.extend_from_slice(&[0u8; 16]);
        let parsed = parse(&bytes).unwrap();
        assert_eq!(parsed.load_offset(), 0x20_0000);
        assert_eq!(parsed.image_size, IMAGE_HEADER_SIZE as u64);
    }

    #[test]
    fn detects_pe_efi_containers() {
        let mut bytes = header(0, IMAGE_HEADER_SIZE as u64, 0);
        bytes.resize(0x44, 0);
        assert!(!is_pe_image(&bytes));
        bytes[0..2].copy_from_slice(b"MZ");
        bytes[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        bytes[0x40..0x44].copy_from_slice(b"PE\0\0");
        assert!(is_pe_image(&bytes));
    }

    #[test]
    fn rejects_bad_headers() {
        assert_eq!(parse(&[]).unwrap_err(), ImageError::TooShort);
        let mut bytes = header(0, 0, 0);
        bytes[0x38] = 0;
        assert_eq!(parse(&bytes).unwrap_err(), ImageError::BadMagic);
        let mut bytes = header(0, 0, 1);
        assert_eq!(
            parse(&bytes).unwrap_err(),
            ImageError::UnsupportedEndianness
        );
        bytes = header(0, 4096, 0);
        assert_eq!(
            parse(&bytes).unwrap_err(),
            ImageError::BadImageSize {
                image_size: 4096,
                file_size: IMAGE_HEADER_SIZE as u64
            }
        );
        bytes = header(0, 8, 0);
        assert_eq!(
            parse(&bytes).unwrap_err(),
            ImageError::BadImageSize {
                image_size: 8,
                file_size: IMAGE_HEADER_SIZE as u64
            }
        );
    }
}
