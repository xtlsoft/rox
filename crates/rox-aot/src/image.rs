//! ELF image geometry and identity, the unit the persistent cache validates.
//!
//! A cache trained on a dynamic program contains blocks from several images: the main
//! executable, the program interpreter (ld-linux), and every shared library the run executed.
//! T1 blocks are keyed by absolute guest PC and their bytes embed absolute guest PCs, so each
//! block is only meaningful for one image mapped at one load bias. This module parses just
//! enough ELF to describe that mapping and defines the ImageIdentity the cache records per
//! image.
//!
//! The parser is deliberately small and total: it reads the ELF64 little-endian program headers
//! of an AArch64 file and nothing else. It never allocates from file-controlled lengths beyond
//! one vector of segments, and it returns None for anything it does not fully understand, so a
//! caller can turn "not an image I can describe" into a cache miss instead of a panic.

/// Guest page size used by every mapping rox creates.
pub const PAGE: u64 = 4096;

/// Block-table tag for a block that belongs to no recorded image.
///
/// Such a block (a JIT page, a self-modifying guest's buffer) has no ELF identity; the loader
/// can only validate its guest words. It is never a valid image index.
pub const UNKNOWN_IMAGE: u16 = u16::MAX;

/// ELF machine number for AArch64.
const EM_AARCH64: u16 = 183;
/// PT_LOAD.
const PT_LOAD: u32 = 1;
/// ET_EXEC.
const ET_EXEC: u16 = 2;
/// ET_DYN.
const ET_DYN: u16 = 3;

/// One PT_LOAD segment, reduced to the geometry identity needs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LoadSegment {
    /// File offset of the segment.
    pub offset: u64,
    /// Virtual address of the segment.
    pub vaddr: u64,
    /// Bytes backed by the file.
    pub filesz: u64,
    /// Bytes occupied in memory (including zero fill).
    pub memsz: u64,
}

/// The mapping description of one ELF file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ElfImage {
    /// Whether the file is position independent (ET_DYN).
    pub pie: bool,
    /// Entry point as a virtual address.
    pub entry: u64,
    /// Loadable segments, in program-header order.
    pub segments: Vec<LoadSegment>,
}

impl ElfImage {
    /// Parse the ELF64/AArch64 program headers of the file bytes.
    ///
    /// Returns None for a non-ELF file, another architecture, a truncated header table, or a
    /// file without loadable segments. An ET_EXEC image is accepted as well: it is simply
    /// mapped at bias zero.
    pub fn parse(bytes: &[u8]) -> Option<ElfImage> {
        if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
            return None;
        }
        if bytes[4] != 2 || bytes[5] != 1 {
            // ELF64, little endian only: that is the only guest rox runs.
            return None;
        }
        let e_type = u16::from_le_bytes(bytes[16..18].try_into().ok()?);
        if e_type != ET_EXEC && e_type != ET_DYN {
            return None;
        }
        let machine = u16::from_le_bytes(bytes[18..20].try_into().ok()?);
        if machine != EM_AARCH64 {
            return None;
        }
        let entry = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
        let phoff = u64::from_le_bytes(bytes[32..40].try_into().ok()?) as usize;
        let phentsize = u16::from_le_bytes(bytes[54..56].try_into().ok()?) as usize;
        let phnum = u16::from_le_bytes(bytes[56..58].try_into().ok()?) as usize;
        if phentsize != 56 || phnum == 0 || phnum > 512 {
            return None;
        }
        let mut segments = Vec::new();
        for index in 0..phnum {
            let at = phoff.checked_add(index.checked_mul(phentsize)?)?;
            let header = bytes.get(at..at + 56)?;
            let p_type = u32::from_le_bytes(header[0..4].try_into().ok()?);
            if p_type != PT_LOAD {
                continue;
            }
            let offset = u64::from_le_bytes(header[8..16].try_into().ok()?);
            let vaddr = u64::from_le_bytes(header[16..24].try_into().ok()?);
            let filesz = u64::from_le_bytes(header[32..40].try_into().ok()?);
            let memsz = u64::from_le_bytes(header[40..48].try_into().ok()?);
            if memsz == 0 {
                continue;
            }
            segments.push(LoadSegment {
                offset,
                vaddr,
                filesz,
                memsz,
            });
        }
        if segments.is_empty() {
            return None;
        }
        Some(ElfImage {
            pie: e_type == ET_DYN,
            entry,
            segments,
        })
    }

    /// The page-aligned span [start, end) the image occupies when mapped at the bias.
    ///
    /// The span is a property of the file and the bias, so a loader that maps the same file at
    /// the same bias computes the same span. None means the arithmetic overflowed.
    pub fn span(&self, bias: u64) -> Option<(u64, u64)> {
        let mut start: Option<u64> = None;
        let mut end: u64 = 0;
        for segment in &self.segments {
            let lo = bias.checked_add(segment.vaddr)? & !(PAGE - 1);
            let hi = align_up(
                bias.checked_add(segment.vaddr)?
                    .checked_add(segment.memsz)?,
            )?;
            start = Some(start.map_or(lo, |current: u64| current.min(lo)));
            end = end.max(hi);
        }
        Some((start?, end))
    }

    /// The load bias of a mapping of this file at the address that starts at a file offset.
    ///
    /// A dynamic loader maps a page range of the file at the page-aligned address the segment
    /// describes. This inverts that relation, which is how the CLI turns an observed mmap into
    /// an image identity without waiting for the library to run. None when the offset is not
    /// covered by a loadable segment or the arithmetic does not fit.
    pub fn bias_at(&self, offset: u64, addr: u64) -> Option<u64> {
        // A loader maps one page range per segment, starting at the page containing p_offset.
        // Prefer the segment whose file page starts exactly at the observed offset; the fallback
        // covers the header page of a file whose first segment does not start at file offset 0.
        let page = offset & !(PAGE - 1);
        let segment = self
            .segments
            .iter()
            .find(|segment| (segment.offset & !(PAGE - 1)) == page)
            .or_else(|| {
                self.segments.iter().find(|segment| {
                    page >= (segment.offset & !(PAGE - 1))
                        && page
                            < align_up(segment.offset.saturating_add(segment.filesz))
                                .unwrap_or(u64::MAX)
                })
            })?;
        // The guest address of file offset O is bias + vaddr + (O - p_offset). An ELF requires
        // p_vaddr == p_offset mod p_align, so that page start is page aligned, which is what the
        // loader maps.
        let delta = i128::from(page) - i128::from(segment.offset);
        let vaddr = i128::from(segment.vaddr) + delta;
        if vaddr < 0 {
            return None;
        }
        let bias = i128::from(addr) - vaddr;
        if bias < 0 {
            return None;
        }
        let bias = u64::try_from(bias).ok()?;
        if bias % PAGE != 0 {
            return None;
        }
        Some(bias)
    }

    /// The absolute entry point when mapped at the bias.
    pub fn entry_at(&self, bias: u64) -> u64 {
        bias.wrapping_add(self.entry)
    }
}

/// Round a value up to a page boundary.
pub fn align_up(value: u64) -> Option<u64> {
    value.checked_add(PAGE - 1).map(|value| value & !(PAGE - 1))
}

/// Who one guest image is and where the loader put it.
///
/// The fields are exactly what makes a block's absolute guest PC meaningful: the file contents
/// (the hash), the mapping (the bias), the entry point and the page span. The name and path are
/// diagnostics, not identity: two images with the same layout and hash describe the same code.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ImageIdentity {
    /// FNV-1a hash of the ELF file.
    pub hash: u64,
    /// Load bias added to every virtual address.
    pub bias: u64,
    /// Absolute entry point.
    pub entry: u64,
    /// Lowest page the image occupies.
    pub map_start: u64,
    /// One past the highest page the image occupies.
    pub map_end: u64,
    /// Display name: main, a soname, or a file name.
    pub name: String,
    /// Host path the file was read from, when known.
    pub path: Option<String>,
}

impl ImageIdentity {
    /// Whether two identities describe the same code at the same addresses.
    ///
    /// The display name and the path are excluded: a library reached through a different path
    /// with the same bytes and the same mapping is the same code.
    pub fn same_layout(&self, other: &ImageIdentity) -> bool {
        self.hash == other.hash
            && self.bias == other.bias
            && self.entry == other.entry
            && self.map_start == other.map_start
            && self.map_end == other.map_end
    }

    /// Whether the image covers the page-aligned span [start, end).
    pub fn covers(&self, start: u64, end: u64) -> bool {
        start >= self.map_start && end <= self.map_end
    }

    /// Whether a PC lies inside the image's mapped span.
    pub fn contains(&self, pc: u64) -> bool {
        pc >= self.map_start && pc < self.map_end
    }

    /// A short description for diagnostics.
    pub fn describe(&self) -> String {
        format!(
            "{} (hash {:#018x}, bias {:#x}, span [{:#x}, {:#x}))",
            if self.name.is_empty() {
                "<unnamed>"
            } else {
                &self.name
            },
            self.hash,
            self.bias,
            self.map_start,
            self.map_end
        )
    }
}

/// The result of mapping a recorded identity onto the live process.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IdentityMatch {
    /// The same bytes are mapped at the same bias and span: the image is usable now.
    Live,
    /// The same bias is live, but the file or span differs.
    BiasLive,
    /// A live image with the same name exists, but elsewhere or with other bytes.
    NameLive,
    /// Nothing resembling the image is mapped.
    Absent,
}

/// Compare a recorded image with the live images, for diagnostics.
pub fn match_identity(recorded: &ImageIdentity, live: &[ImageIdentity]) -> IdentityMatch {
    if live.iter().any(|image| image.same_layout(recorded)) {
        return IdentityMatch::Live;
    }
    if live.iter().any(|image| image.bias == recorded.bias) {
        return IdentityMatch::BiasLive;
    }
    if !recorded.name.is_empty() && live.iter().any(|image| image.name == recorded.name) {
        return IdentityMatch::NameLive;
    }
    IdentityMatch::Absent
}

/// Choose the image that owns a PC, preferring the smallest span that contains it.
///
/// Spans of distinct images do not overlap in a normal process; taking the smallest keeps the
/// answer deterministic if a loader ever places one image inside another's hull.
pub fn image_of_pc(images: &[ImageIdentity], pc: u64) -> Option<usize> {
    let mut best: Option<(usize, u64)> = None;
    for (index, image) in images.iter().enumerate() {
        if !image.contains(pc) {
            continue;
        }
        let span = image.map_end.saturating_sub(image.map_start);
        if best.is_none_or(|(_, current)| span < current) {
            best = Some((index, span));
        }
    }
    best.map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal two-segment ET_DYN header with a phdr table at offset 64.
    fn dynamic_elf() -> Vec<u8> {
        let mut bytes = vec![0u8; 64 + 2 * 56];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
        bytes[18..20].copy_from_slice(&EM_AARCH64.to_le_bytes());
        bytes[24..32].copy_from_slice(&0x1234u64.to_le_bytes());
        bytes[32..40].copy_from_slice(&64u64.to_le_bytes());
        bytes[54..56].copy_from_slice(&56u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&2u16.to_le_bytes());
        let first = 64;
        bytes[first..first + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        bytes[first + 8..first + 16].copy_from_slice(&0u64.to_le_bytes());
        bytes[first + 16..first + 24].copy_from_slice(&0u64.to_le_bytes());
        bytes[first + 32..first + 40].copy_from_slice(&0x200u64.to_le_bytes());
        bytes[first + 40..first + 48].copy_from_slice(&0x200u64.to_le_bytes());
        let second = 64 + 56;
        bytes[second..second + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        bytes[second + 8..second + 16].copy_from_slice(&0x1000u64.to_le_bytes());
        bytes[second + 16..second + 24].copy_from_slice(&0x1000u64.to_le_bytes());
        bytes[second + 32..second + 40].copy_from_slice(&0x300u64.to_le_bytes());
        bytes[second + 40..second + 48].copy_from_slice(&0x500u64.to_le_bytes());
        bytes
    }

    #[test]
    fn parses_geometry_and_derives_the_bias_of_a_mapping() {
        let image = ElfImage::parse(&dynamic_elf()).expect("parse");
        assert!(image.pie);
        assert_eq!(image.entry_at(0x1_0000), 0x1_1234);
        assert_eq!(image.span(0x1_0000), Some((0x1_0000, 0x1_2000)));
        // The first segment covers file offset zero; mapping it at DYN_BASE names the bias.
        assert_eq!(image.bias_at(0, 0x1_0000), Some(0x1_0000));
        // The second segment starts at file offset 0x1000 and virtual address 0x1000.
        assert_eq!(image.bias_at(0x1000, 0x1_1000), Some(0x1_0000));
        assert_eq!(image.bias_at(0x4000, 0x1_4000), None);
    }

    #[test]
    fn rejects_other_architectures_and_truncation() {
        let mut bytes = dynamic_elf();
        bytes[18..20].copy_from_slice(&62u16.to_le_bytes());
        assert!(ElfImage::parse(&bytes).is_none());
        let bytes = dynamic_elf();
        assert!(ElfImage::parse(&bytes[..40]).is_none());
        assert!(ElfImage::parse(b"not an elf").is_none());
    }

    #[test]
    fn identity_matching_ignores_names_but_not_layout() {
        let image = ImageIdentity {
            hash: 7,
            bias: 0x1_0000,
            entry: 0x1_1234,
            map_start: 0x1_0000,
            map_end: 0x1_2000,
            name: "libc.so.6".into(),
            path: Some("/lib/libc.so.6".into()),
        };
        let mut renamed = image.clone();
        renamed.name = "other".into();
        renamed.path = None;
        assert!(image.same_layout(&renamed));
        assert_eq!(match_identity(&image, &[renamed]), IdentityMatch::Live);

        let mut moved = image.clone();
        moved.bias += 0x10_0000;
        moved.map_start += 0x10_0000;
        moved.map_end += 0x10_0000;
        assert_eq!(match_identity(&image, &[moved]), IdentityMatch::NameLive);

        let mut changed = image.clone();
        changed.hash ^= 1;
        assert_eq!(match_identity(&image, &[changed]), IdentityMatch::BiasLive);

        assert_eq!(match_identity(&image, &[]), IdentityMatch::Absent);
    }

    #[test]
    fn the_smallest_containing_span_wins() {
        let outer = ImageIdentity {
            hash: 1,
            bias: 0,
            entry: 0,
            map_start: 0x1000,
            map_end: 0x9000,
            name: "outer".into(),
            path: None,
        };
        let inner = ImageIdentity {
            map_start: 0x2000,
            map_end: 0x3000,
            ..outer.clone()
        };
        assert_eq!(image_of_pc(&[outer, inner], 0x2500), Some(1));
        assert_eq!(image_of_pc(&[], 0x2500), None);
    }
}
