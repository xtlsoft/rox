//! ELF64 little-endian AArch64 parsing and rejection rules.
//!
//! This module only inspects the file; mapping segments and building the stack live in
//! [`crate::loader`].

use crate::UserError;

pub const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;

/// Guest page size used for mapping decisions.
pub const PAGE_SIZE: u64 = 4096;

pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;
pub const EM_AARCH64: u16 = 183;

pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;
pub const PT_INTERP: u32 = 3;
pub const PT_PHDR: u32 = 6;
pub const PT_TLS: u32 = 7;
pub const PT_GNU_STACK: u32 = 0x6474_e551;
pub const PT_GNU_RELRO: u32 = 0x6474_e552;

pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

pub const DT_NULL: i64 = 0;
pub const DT_NEEDED: i64 = 1;
pub const DT_RELA: i64 = 7;
pub const DT_RELASZ: i64 = 8;
pub const DT_RELAENT: i64 = 9;
pub const DT_REL: i64 = 17;
pub const DT_RELSZ: i64 = 18;
pub const DT_RELENT: i64 = 19;
pub const DT_PLTRELSZ: i64 = 2;
pub const DT_HASH: i64 = 4;
pub const DT_STRTAB: i64 = 5;
pub const DT_SYMTAB: i64 = 6;
pub const DT_STRSZ: i64 = 10;
pub const DT_SYMENT: i64 = 11;
pub const DT_SONAME: i64 = 14;
pub const DT_RPATH: i64 = 15;
pub const DT_PLTREL: i64 = 20;
pub const DT_JMPREL: i64 = 23;
pub const DT_BIND_NOW: i64 = 24;
pub const DT_INIT_ARRAY: i64 = 25;
pub const DT_FINI_ARRAY: i64 = 26;
pub const DT_INIT_ARRAYSZ: i64 = 27;
pub const DT_FINI_ARRAYSZ: i64 = 28;
pub const DT_RUNPATH: i64 = 29;
pub const DT_FLAGS: i64 = 30;
pub const DT_RELRSZ: i64 = 35;
pub const DT_RELR: i64 = 36;
pub const DT_RELRENT: i64 = 37;
pub const DT_GNU_HASH: i64 = 0x6fff_fef5;
pub const DT_VERSYM: i64 = 0x6fff_fff0;
pub const DT_RELACOUNT: i64 = 0x6fff_fff9;
pub const DT_FLAGS_1: i64 = 0x6fff_fffb;
pub const DT_VERDEF: i64 = 0x6fff_fffc;
pub const DT_VERDEFNUM: i64 = 0x6fff_fffd;
pub const DT_VERNEED: i64 = 0x6fff_fffe;
pub const DT_VERNEEDNUM: i64 = 0x6fff_ffff;

/// `DT_FLAGS` bit: resolve all symbols at load time.
pub const DF_BIND_NOW: u64 = 0x8;
/// `DT_FLAGS_1` bit: symbol lookups are breadth first across the global scope.
pub const DF_1_NOW: u64 = 0x1;

pub const R_AARCH64_NONE: u32 = 0;
pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_GLOB_DAT: u32 = 1025;
pub const R_AARCH64_JUMP_SLOT: u32 = 1026;
pub const R_AARCH64_RELATIVE: u32 = 1027;
pub const R_AARCH64_ABS32: u32 = 258;
pub const R_AARCH64_TLS_DTPMOD64: u32 = 1028;
pub const R_AARCH64_TLS_DTPREL64: u32 = 1029;
pub const R_AARCH64_TLS_TPREL64: u32 = 1030;
pub const R_AARCH64_IRELATIVE: u32 = 1032;
pub const R_AARCH64_TLS_DTPMOD32: u32 = 1033;
pub const R_AARCH64_TLS_DTPREL32: u32 = 1034;
pub const R_AARCH64_TLS_TPREL32: u32 = 1035;

/// Symbol table index for an undefined symbol.
pub const SHN_UNDEF: u16 = 0;
pub const SHN_ABS: u16 = 0xfff1;
/// Symbol bindings.
pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;
pub const STB_WEAK: u8 = 2;
/// Symbol types.
pub const STT_NOTYPE: u8 = 0;
pub const STT_OBJECT: u8 = 1;
pub const STT_FUNC: u8 = 2;
pub const STT_TLS: u8 = 6;
/// Size of one ELF64 symbol table entry.
pub const SYM_ENT_SIZE: u64 = 24;
/// Size of one RELA entry on AArch64.
pub const RELA_ENT_SIZE: u64 = 24;

/// One ELF64 program header.
#[derive(Clone, Copy, Debug)]
pub struct ProgramHeader {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_paddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
    pub p_align: u64,
}

/// Dynamic table entry (tag, value).
#[derive(Clone, Copy, Debug)]
pub struct DynEntry {
    pub tag: i64,
    pub value: u64,
}

/// A parsed ELF64 AArch64 file.
#[derive(Debug)]
pub struct ElfFile<'a> {
    pub data: &'a [u8],
    pub e_type: u16,
    pub entry: u64,
    pub phoff: u64,
    pub phentsize: u16,
    pub phnum: u16,
    pub phdrs: Vec<ProgramHeader>,
    pub dynamic: Vec<DynEntry>,
    pub interp: Option<Vec<u8>>,
}

fn u16_at(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn u32_at(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn u64_at(bytes: &[u8], off: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[off..off + 8]);
    u64::from_le_bytes(b)
}

fn i64_at(bytes: &[u8], off: usize) -> i64 {
    u64_at(bytes, off) as i64
}

impl<'a> ElfFile<'a> {
    /// Parse and validate an ELF file.
    ///
    /// Rejects anything that is not a 64-bit little-endian AArch64 ET_EXEC/ET_DYN image.
    ///
    /// Dynamic images are accepted here: deciding whether an interpreter or an eager
    /// loader handles them is the loader's job.
    pub fn parse(data: &'a [u8]) -> Result<Self, UserError> {
        if data.len() < 4 || data[..4] != ELF_MAGIC {
            return Err(UserError::NotElf);
        }
        if data.len() < 64 {
            return Err(UserError::Truncated);
        }
        let class = data[4];
        if class != ELFCLASS64 {
            return Err(UserError::ElfClass(class));
        }
        let endian = data[5];
        if endian != ELFDATA2LSB {
            return Err(UserError::ElfEndian(endian));
        }
        if data[6] != EV_CURRENT {
            return Err(UserError::ElfIdent(
                "unsupported ELF identification version",
            ));
        }

        let e_type = u16_at(data, 16);
        if e_type != ET_EXEC && e_type != ET_DYN {
            return Err(UserError::ElfType(e_type));
        }
        let e_machine = u16_at(data, 18);
        if e_machine != EM_AARCH64 {
            return Err(UserError::ElfMachine(e_machine));
        }
        let e_version = u32_at(data, 20);
        if e_version != 1 {
            return Err(UserError::ElfIdent("unsupported ELF version"));
        }
        let entry = u64_at(data, 24);
        let phoff = u64_at(data, 32);
        let phentsize = u16_at(data, 54);
        let phnum = u16_at(data, 56);
        if phnum == 0 {
            return Err(UserError::Malformed("no program headers"));
        }
        if phentsize as usize != 56 {
            return Err(UserError::Malformed("e_phentsize is not 56"));
        }
        let phoff = usize::try_from(phoff)
            .map_err(|_| UserError::Malformed("program header offset overflows"))?;
        let table_len = (phentsize as usize)
            .checked_mul(phnum as usize)
            .ok_or(UserError::Malformed("program header table overflows"))?;
        let table_end = phoff
            .checked_add(table_len)
            .ok_or(UserError::Malformed("program header table overflows"))?;
        if table_end > data.len() {
            return Err(UserError::Truncated);
        }

        let mut phdrs = Vec::with_capacity(phnum as usize);
        for i in 0..phnum as usize {
            let off = phoff + i * phentsize as usize;
            let ph = ProgramHeader {
                p_type: u32_at(data, off),
                p_flags: u32_at(data, off + 4),
                p_offset: u64_at(data, off + 8),
                p_vaddr: u64_at(data, off + 16),
                p_paddr: u64_at(data, off + 24),
                p_filesz: u64_at(data, off + 32),
                p_memsz: u64_at(data, off + 40),
                p_align: u64_at(data, off + 48),
            };
            if ph.p_type == PT_LOAD {
                if ph.p_filesz > ph.p_memsz {
                    return Err(UserError::Malformed("PT_LOAD p_filesz exceeds p_memsz"));
                }
                let file_end = ph
                    .p_offset
                    .checked_add(ph.p_filesz)
                    .ok_or(UserError::Malformed("PT_LOAD file range overflows"))?;
                // A segment with no file bytes has nothing to read, so its p_offset is only
                // advisory. Linkers routinely emit a pure-BSS RW segment at an offset past the
                // end of the file (GNU ld with a 64 KiB maximum page size, for example, puts
                // p_offset at the next page boundary). Only a non-empty file range whose bytes
                // are missing is a truncated image.
                if ph.p_filesz != 0 && file_end > data.len() as u64 {
                    return Err(UserError::Truncated);
                }
                ph.p_vaddr
                    .checked_add(ph.p_memsz)
                    .ok_or(UserError::Malformed("PT_LOAD memory range overflows"))?;
                if ph.p_align > 1 && !ph.p_align.is_power_of_two() {
                    return Err(UserError::Malformed(
                        "PT_LOAD p_align is not a power of two",
                    ));
                }
            }
            phdrs.push(ph);
        }

        let mut interp = None;
        let mut dynamic = Vec::new();
        for ph in &phdrs {
            match ph.p_type {
                PT_INTERP => {
                    let start = ph.p_offset as usize;
                    let end = start + ph.p_filesz as usize;
                    if end > data.len() {
                        return Err(UserError::Truncated);
                    }
                    interp = Some(data[start..end].to_vec());
                }
                PT_DYNAMIC => {
                    let start = ph.p_offset as usize;
                    let end = start + ph.p_filesz as usize;
                    if end > data.len() {
                        return Err(UserError::Truncated);
                    }
                    let mut off = start;
                    while off + 16 <= end {
                        let tag = i64_at(data, off);
                        let value = u64_at(data, off + 8);
                        dynamic.push(DynEntry { tag, value });
                        if tag == DT_NULL {
                            break;
                        }
                        off += 16;
                    }
                }
                _ => {}
            }
        }

        if !phdrs.iter().any(|p| p.p_type == PT_LOAD) {
            return Err(UserError::Malformed("no PT_LOAD segments"));
        }

        Ok(ElfFile {
            data,
            e_type,
            entry,
            phoff: phoff as u64,
            phentsize,
            phnum,
            phdrs,
            dynamic,
            interp,
        })
    }

    /// Loaded address of the program header table given a load base.
    ///
    /// Prefers a PT_PHDR segment, then translates e_phoff through the PT_LOAD segment that
    /// contains it in the file. et_exec images linked above 0 do not map their headers at
    /// address 0, so the raw file offset is only a last-resort fallback.
    pub fn phdr_addr(&self, base: u64) -> u64 {
        if let Some(phdr) = self.pt_phdr() {
            return base.wrapping_add(phdr.p_vaddr);
        }
        let table_len = (self.phentsize as u64) * (self.phnum as u64);
        for ph in &self.phdrs {
            if ph.p_type == PT_LOAD
                && self.phoff >= ph.p_offset
                && self.phoff + table_len <= ph.p_offset + ph.p_filesz
            {
                return base.wrapping_add(ph.p_vaddr + (self.phoff - ph.p_offset));
            }
        }
        base.wrapping_add(self.phoff)
    }

    /// The `PT_PHDR` segment, if present.
    pub fn pt_phdr(&self) -> Option<ProgramHeader> {
        self.phdrs.iter().find(|p| p.p_type == PT_PHDR).copied()
    }

    /// Whether the file asks for thread-local storage.
    pub fn has_tls(&self) -> bool {
        self.tls_segment().is_some()
    }

    /// The `PT_TLS` segment, if present.
    pub fn tls_segment(&self) -> Option<ProgramHeader> {
        self.phdrs.iter().find(|p| p.p_type == PT_TLS).copied()
    }

    /// The `PT_GNU_RELRO` segment, if present.
    pub fn relro_segment(&self) -> Option<ProgramHeader> {
        self.phdrs
            .iter()
            .find(|p| p.p_type == PT_GNU_RELRO)
            .copied()
    }

    /// The interpreter path from `PT_INTERP`, without its trailing NUL.
    pub fn interp_path(&self) -> Option<&[u8]> {
        self.interp.as_deref().map(|bytes| match bytes.last() {
            Some(0) => &bytes[..bytes.len() - 1],
            _ => bytes,
        })
    }

    /// End of the highest `PT_LOAD` in virtual-address space, relative to the load bias.
    pub fn end_vaddr(&self) -> u64 {
        self.phdrs
            .iter()
            .filter(|p| p.p_type == PT_LOAD)
            .map(|p| p.p_vaddr.saturating_add(p.p_memsz))
            .max()
            .unwrap_or(0)
    }

    /// Largest `p_align` over the loadable segments, at least one page.
    pub fn max_load_align(&self) -> u64 {
        self.phdrs
            .iter()
            .filter(|p| p.p_type == PT_LOAD)
            .map(|p| p.p_align)
            .filter(|align| align.is_power_of_two())
            .max()
            .unwrap_or(1)
            .max(PAGE_SIZE)
    }

    /// Number of pages the image spans when mapped at a page-aligned bias.
    pub fn load_span(&self) -> u64 {
        let start = self.start_vaddr();
        let end = self.end_vaddr();
        end.saturating_sub(start).div_ceil(PAGE_SIZE) * PAGE_SIZE
    }

    /// Start of the lowest `PT_LOAD` in virtual-address space, relative to the load bias.
    pub fn start_vaddr(&self) -> u64 {
        self.phdrs
            .iter()
            .filter(|p| p.p_type == PT_LOAD)
            .map(|p| p.p_vaddr)
            .min()
            .unwrap_or(0)
    }

    /// Translate a virtual address to a file offset through the loadable segments.
    pub fn vaddr_to_offset(&self, vaddr: u64) -> Option<u64> {
        for ph in &self.phdrs {
            if ph.p_type != PT_LOAD || ph.p_filesz == 0 {
                continue;
            }
            if vaddr >= ph.p_vaddr && vaddr - ph.p_vaddr < ph.p_filesz {
                return Some(ph.p_offset + (vaddr - ph.p_vaddr));
            }
        }
        None
    }

    /// Read a NUL-terminated string from the dynamic string table by table offset.
    pub fn dyn_string(&self, offset: u64) -> Option<String> {
        let strtab = dyn_value(&self.dynamic, DT_STRTAB)?;
        let file_offset = self.vaddr_to_offset(strtab.checked_add(offset)?)?;
        let start = usize::try_from(file_offset).ok()?;
        let bytes = self.data.get(start..)?;
        let len = bytes.iter().position(|&b| b == 0)?;
        String::from_utf8(bytes[..len].to_vec()).ok()
    }

    /// Shared-object names this image lists in `DT_NEEDED`, in order.
    pub fn needed(&self) -> Vec<String> {
        self.dynamic
            .iter()
            .filter(|entry| entry.tag == DT_NEEDED)
            .filter_map(|entry| self.dyn_string(entry.value))
            .collect()
    }

    /// `DT_SONAME`, if present.
    pub fn soname(&self) -> Option<String> {
        let offset = dyn_value(&self.dynamic, DT_SONAME)?;
        self.dyn_string(offset)
    }

    /// The `DT_RPATH`/`DT_RUNPATH` search path split on colons.
    pub fn runpath(&self) -> Vec<String> {
        let mut out = Vec::new();
        for tag in [DT_RUNPATH, DT_RPATH] {
            if let Some(offset) = dyn_value(&self.dynamic, tag)
                && let Some(value) = self.dyn_string(offset)
            {
                let _ = offset;
                {
                    out.extend(
                        value
                            .split(':')
                            .filter(|part| !part.is_empty())
                            .map(str::to_string),
                    );
                    break;
                }
            }
        }
        out
    }
}

/// Find a dynamic-table value by tag.
pub fn dyn_value(dynamic: &[DynEntry], tag: i64) -> Option<u64> {
    dynamic.iter().find(|d| d.tag == tag).map(|d| d.value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{Seg, build, build_raw, executable, pie};

    fn code_segment() -> Seg {
        Seg::load(PF_R | PF_X, 0x40_0000, &[0x1f, 0x20, 0x03, 0xd5], 0x1000)
    }

    #[test]
    fn parse_accepts_aarch64_exec() {
        let bytes = executable(0x40_0000, &[code_segment()]);
        let elf = ElfFile::parse(&bytes).unwrap();
        assert_eq!(elf.e_type, ET_EXEC);
        assert_eq!(elf.entry, 0x40_0000);
        assert_eq!(elf.phentsize, 56);
        assert_eq!(elf.phnum, 2);
        assert_eq!(elf.phdrs.len(), 2);
        assert_eq!(elf.phdrs[0].p_type, PT_PHDR);
        assert_eq!(elf.phdrs[1].p_type, PT_LOAD);
        assert!(elf.interp.is_none());
    }

    #[test]
    fn parse_accepts_static_pie() {
        let bytes = pie(0, &[code_segment()]);
        let elf = ElfFile::parse(&bytes).unwrap();
        assert_eq!(elf.e_type, ET_DYN);
    }

    #[test]
    fn reject_not_elf() {
        let err = ElfFile::parse(b"hello world, definitely not an elf").unwrap_err();
        assert!(matches!(err, UserError::NotElf));
    }

    #[test]
    fn reject_32_bit() {
        let bytes = build_raw(
            1,
            ELFDATA2LSB,
            ET_EXEC,
            EM_AARCH64,
            0x40_0000,
            &[code_segment()],
        );
        let err = ElfFile::parse(&bytes).unwrap_err();
        assert!(matches!(err, UserError::ElfClass(1)));
        assert!(format!("{err}").contains("32-bit"));
    }

    #[test]
    fn reject_big_endian() {
        let bytes = build_raw(
            ELFCLASS64,
            2,
            ET_EXEC,
            EM_AARCH64,
            0x40_0000,
            &[code_segment()],
        );
        let err = ElfFile::parse(&bytes).unwrap_err();
        assert!(matches!(err, UserError::ElfEndian(2)));
        assert!(format!("{err}").contains("big-endian"));
    }

    #[test]
    fn reject_non_aarch64() {
        let bytes = build_raw(
            ELFCLASS64,
            ELFDATA2LSB,
            ET_EXEC,
            62,
            0x40_0000,
            &[code_segment()],
        );
        let err = ElfFile::parse(&bytes).unwrap_err();
        assert!(matches!(err, UserError::ElfMachine(62)));
        assert!(format!("{err}").contains("AArch64"));
    }

    #[test]
    fn reject_wrong_type() {
        let bytes = build_raw(ELFCLASS64, ELFDATA2LSB, 1, EM_AARCH64, 0, &[code_segment()]);
        let err = ElfFile::parse(&bytes).unwrap_err();
        assert!(matches!(err, UserError::ElfType(1)));
    }

    #[test]
    fn reject_truncated() {
        let bytes = executable(0x40_0000, &[code_segment()]);
        let err = ElfFile::parse(&bytes[..40]).unwrap_err();
        assert!(matches!(err, UserError::Truncated));
    }

    #[test]
    fn parse_accepts_pt_interp() {
        let mut segs = vec![code_segment()];
        segs.push(Seg {
            p_type: PT_INTERP,
            flags: PF_R,
            vaddr: 0x41_0000,
            data: b"/lib/ld-linux-aarch64.so.1\0".to_vec(),
            memsz: 28,
        });
        let bytes = executable(0x40_0000, &segs);
        let elf = ElfFile::parse(&bytes).unwrap();
        assert_eq!(elf.interp_path(), Some(&b"/lib/ld-linux-aarch64.so.1"[..]));
        assert!(elf.needed().is_empty());
    }

    #[test]
    fn parse_accepts_dt_needed_and_soname() {
        // Lay out a tiny string table plus dynamic table inside one PT_LOAD.
        let mut data = vec![0u8; 0x800];
        data[0x100..0x10c].copy_from_slice(b"libc.so.6\0\0\0");
        data[0x110..0x118].copy_from_slice(b"libx.so\0");
        let mut off = 0x300usize;
        let mut push = |tag: i64, value: u64| {
            data[off..off + 8].copy_from_slice(&tag.to_le_bytes());
            data[off + 8..off + 16].copy_from_slice(&value.to_le_bytes());
            off += 16;
        };
        push(DT_STRTAB, 0x40_0100);
        push(DT_STRSZ, 0x18);
        push(DT_NEEDED, 0);
        push(DT_SONAME, 0x10);
        push(DT_NULL, 0);
        let seg = Seg::load(PF_R | PF_W, 0x40_0000, &data, data.len() as u64);
        let mut segs = vec![seg];
        segs.push(Seg {
            p_type: PT_DYNAMIC,
            flags: PF_R,
            vaddr: 0x40_0300,
            data: data[0x300..off].to_vec(),
            memsz: (off - 0x300) as u64,
        });
        let bytes = executable(0x40_0000, &segs);
        let elf = ElfFile::parse(&bytes).unwrap();
        assert_eq!(elf.needed(), vec!["libc.so.6".to_string()]);
        assert_eq!(elf.soname().as_deref(), Some("libx.so"));
        assert_eq!(elf.runpath(), Vec::<String>::new());
    }

    /// Rewrite the p_offset field of the caller-provided segment at `index` (0-based).
    fn patch_segment_offset(bytes: &mut [u8], index: usize, offset: u64) {
        // PT_PHDR is program header 0; caller segments follow it.
        let at = 64 + (index + 1) * 56 + 8;
        bytes[at..at + 8].copy_from_slice(&offset.to_le_bytes());
    }

    #[test]
    fn bss_only_segment_accepts_offset_at_or_past_eof() {
        let bss = Seg::load(PF_R | PF_W, 0x41_0000, &[], 0x2000);
        for etype in [ET_EXEC, ET_DYN] {
            let entry = if etype == ET_EXEC { 0x40_0000 } else { 0 };
            let mut bytes = build(etype, entry, &[code_segment(), bss.clone()]);
            let end = bytes.len() as u64;
            for offset in [end, end + 0x1_0000] {
                patch_segment_offset(&mut bytes, 1, offset);
                let elf = ElfFile::parse(&bytes)
                    .unwrap_or_else(|error| panic!("etype {etype} offset {offset:#x}: {error}"));
                let segment = elf.phdrs[2];
                assert_eq!(segment.p_type, PT_LOAD);
                assert_eq!(segment.p_offset, offset);
                assert_eq!(segment.p_filesz, 0);
                assert_eq!(segment.p_memsz, 0x2000);
                assert_eq!(elf.e_type, etype);
            }
        }
    }

    #[test]
    fn reject_truncated_nonempty_segment() {
        let data = Seg::load(PF_R | PF_W, 0x41_0000, &[1, 2, 3, 4], 0x1000);
        let mut bytes = executable(0x40_0000, &[code_segment(), data]);
        let file_len = bytes.len() as u64;
        let header = 64 + 2 * 56;
        let offset = u64::from_le_bytes(bytes[header + 8..header + 16].try_into().unwrap());
        let missing = file_len - offset + 1;
        bytes[header + 32..header + 40].copy_from_slice(&missing.to_le_bytes());
        assert!(matches!(
            ElfFile::parse(&bytes).unwrap_err(),
            UserError::Truncated
        ));
    }

    #[test]
    fn reject_nonempty_segment_offset_past_eof() {
        let data = Seg::load(PF_R | PF_W, 0x41_0000, &[1, 2, 3, 4], 0x1000);
        let mut bytes = executable(0x40_0000, &[code_segment(), data]);
        let past = bytes.len() as u64 + 0x1000;
        patch_segment_offset(&mut bytes, 1, past);
        assert!(matches!(
            ElfFile::parse(&bytes).unwrap_err(),
            UserError::Truncated
        ));
    }

    #[test]
    fn tls_segment_and_load_geometry() {
        let mut segs = vec![code_segment()];
        segs.push(Seg {
            p_type: PT_TLS,
            flags: PF_R,
            vaddr: 0x40_0800,
            data: vec![0u8; 8],
            memsz: 24,
        });
        let bytes = executable(0x40_0000, &segs);
        let elf = ElfFile::parse(&bytes).unwrap();
        let tls = elf.tls_segment().unwrap();
        assert_eq!(tls.p_vaddr, 0x40_0800);
        assert_eq!(tls.p_memsz, 24);
        assert_eq!(elf.end_vaddr(), 0x40_1000);
        assert_eq!(elf.load_span(), 0x1000);
        assert_eq!(elf.max_load_align(), 0x1000);
        assert_eq!(elf.vaddr_to_offset(0x40_0000), Some(0xf0));
        assert_eq!(elf.vaddr_to_offset(0x40_1000), None);
    }
}
