//! Synthetic ELF images for the loader tests.

use crate::elf::{
    ELF_MAGIC, ELFCLASS64, ELFDATA2LSB, EM_AARCH64, ET_DYN, ET_EXEC, EV_CURRENT, PF_R, PF_W, PF_X,
    PT_PHDR,
};

/// One program header to place in a synthetic image.
#[derive(Clone, Debug, Default)]
pub struct Seg {
    pub p_type: u32,
    pub flags: u32,
    pub vaddr: u64,
    pub data: Vec<u8>,
    pub memsz: u64,
}

impl Seg {
    /// A PT_LOAD segment with the given flags and file bytes.
    pub fn load(flags: u32, vaddr: u64, data: &[u8], memsz: u64) -> Self {
        Seg {
            p_type: crate::elf::PT_LOAD,
            flags,
            vaddr,
            data: data.to_vec(),
            memsz: memsz.max(data.len() as u64),
        }
    }
}

fn put_u16(out: &mut [u8], off: usize, value: u16) {
    out[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut [u8], off: usize, value: u32) {
    out[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], off: usize, value: u64) {
    out[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

/// Build a little-endian ELF64 AArch64 image with the given segments.
pub fn build(etype: u16, entry: u64, segs: &[Seg]) -> Vec<u8> {
    build_raw(ELFCLASS64, ELFDATA2LSB, etype, EM_AARCH64, entry, segs)
}

/// Build an executable image (ET_EXEC).
pub fn executable(entry: u64, segs: &[Seg]) -> Vec<u8> {
    build(ET_EXEC, entry, segs)
}

/// Build a static-PIE style image (ET_DYN).
pub fn pie(entry: u64, segs: &[Seg]) -> Vec<u8> {
    build(ET_DYN, entry, segs)
}

/// Instruction words for a program that writes one word into a BSS-only segment, reads it
/// back, and exits 0 when it matches (1 otherwise). It uses adrp/add with a fixed +0x10000
/// page delta, so the BSS segment must sit exactly 16 pages above the text.
pub const BSS_PROBE: [u32; 13] = [
    0x9000_0081, // adrp x1, <bss page>
    0x9100_0021, // add  x1, x1, #0
    0x5280_0b42, // mov  w2, #0x5a
    0xb900_0022, // str  w2, [x1]
    0xb940_0023, // ldr  w3, [x1]
    0x6b02_007f, // cmp  w3, w2
    0x5400_0081, // b.ne <fail>
    0xd280_0000, // mov  x0, #0
    0xd280_0bc8, // mov  x8, #94 (exit_group)
    0xd400_0001, // svc  #0
    0xd280_0020, // mov  x0, #1  (fail)
    0xd280_0bc8, // mov  x8, #94
    0xd400_0001, // svc  #0
];

/// Build an image whose RW segment is pure BSS: p_filesz == 0, p_memsz == 0x2000 and a
/// p_offset past the end of the file, as GNU ld emits for a .bss-only segment with a large
/// maximum page size. The text is a copy of BSS_PROBE and the BSS must be exactly 0x10000
/// bytes above it.
pub fn bss_only(etype: u16, code_vaddr: u64, bss_vaddr: u64) -> Vec<u8> {
    let mut code = Vec::new();
    for word in BSS_PROBE {
        code.extend_from_slice(&word.to_le_bytes());
    }
    let text = Seg::load(PF_R | PF_X, code_vaddr, &code, 0x1000);
    let bss = Seg::load(PF_R | PF_W, bss_vaddr, &[], 0x2000);
    let entry = if etype == ET_EXEC { code_vaddr } else { 0 };
    let mut bytes = build(etype, entry, &[text, bss]);
    let past_eof = bytes.len() as u64 + 0x1_0000;
    // PT_PHDR is program header 0; the BSS segment is program header 2.
    let at = 64 + 2 * 56 + 8;
    bytes[at..at + 8].copy_from_slice(&past_eof.to_le_bytes());
    bytes
}

/// Build a static ET_EXEC image with a pure-BSS RW segment whose file offset is past EOF.
pub fn bss_only_exec() -> Vec<u8> {
    bss_only(ET_EXEC, 0x40_0000, 0x41_0000)
}

/// Build a static-PIE ET_DYN image with a pure-BSS RW segment whose file offset is past EOF.
pub fn bss_only_pie() -> Vec<u8> {
    bss_only(ET_DYN, 0, 0x1_0000)
}

/// Build an image with explicit identification bytes, for rejection tests.
pub fn build_raw(
    class: u8,
    data: u8,
    etype: u16,
    machine: u16,
    entry: u64,
    segs: &[Seg],
) -> Vec<u8> {
    // Every synthetic image carries a PT_PHDR so that AT_PHDR can be derived the way a real
    // linker-produced image allows.
    let phnum = segs.len() + 1;
    let header_len = 64 + 56 * phnum;
    let mut offsets = Vec::with_capacity(phnum);
    let mut cursor = (header_len + 15) & !15;
    for seg in segs {
        offsets.push(cursor);
        cursor = (cursor + seg.data.len() + 15) & !15;
    }
    let mut out = vec![0u8; cursor];
    out[..4].copy_from_slice(&ELF_MAGIC);
    out[4] = class;
    out[5] = data;
    out[6] = EV_CURRENT;
    put_u16(&mut out, 16, etype);
    put_u16(&mut out, 18, machine);
    put_u32(&mut out, 20, 1);
    put_u64(&mut out, 24, entry);
    put_u64(&mut out, 32, 64);
    put_u64(&mut out, 40, 0);
    put_u32(&mut out, 48, 0);
    put_u16(&mut out, 52, 64);
    put_u16(&mut out, 54, 56);
    put_u16(&mut out, 56, phnum as u16);
    put_u16(&mut out, 58, 0);
    put_u16(&mut out, 60, 0);
    put_u16(&mut out, 62, 0);
    let first_vaddr = segs.first().map(|s| s.vaddr).unwrap_or(0);
    let table_len = 56 * phnum as u64;
    put_u32(&mut out, 64, PT_PHDR);
    put_u32(&mut out, 68, PF_R);
    put_u64(&mut out, 72, 64);
    put_u64(&mut out, 80, first_vaddr + 64);
    put_u64(&mut out, 88, first_vaddr + 64);
    put_u64(&mut out, 96, table_len);
    put_u64(&mut out, 104, table_len);
    put_u64(&mut out, 112, 8);
    for (i, seg) in segs.iter().enumerate() {
        let off = 64 + (i + 1) * 56;
        put_u32(&mut out, off, seg.p_type);
        put_u32(&mut out, off + 4, seg.flags);
        put_u64(&mut out, off + 8, offsets[i] as u64);
        put_u64(&mut out, off + 16, seg.vaddr);
        put_u64(&mut out, off + 24, seg.vaddr);
        put_u64(&mut out, off + 32, seg.data.len() as u64);
        put_u64(&mut out, off + 40, seg.memsz.max(seg.data.len() as u64));
        put_u64(&mut out, off + 48, 0x1000);
        out[offsets[i]..offsets[i] + seg.data.len()].copy_from_slice(&seg.data);
    }
    out
}

/// One dynamic symbol for DynImage. Index 0 is always the null symbol.
#[derive(Clone, Debug)]
pub struct DynSym {
    /// Symbol name.
    pub name: &'static str,
    /// Symbol value: a virtual address, a TLS block offset, or an absolute value.
    pub value: u64,
    /// Symbol size.
    pub size: u64,
    /// st_info: binding in the high nibble, type in the low nibble.
    pub info: u8,
    /// Section index, or 0 for an undefined symbol. Undefined symbols must come first.
    pub shndx: u16,
}

/// One relocation for DynImage.
#[derive(Clone, Copy, Debug)]
pub struct DynReloc {
    /// Virtual address (relative to the image bias) that the relocation writes.
    pub offset: u64,
    /// AArch64 relocation type.
    pub kind: u32,
    /// Dynamic symbol index (0 for none).
    pub sym: u32,
    /// Relocation addend.
    pub addend: i64,
}

/// A synthetic dynamic ELF image with DT_NEEDED, a hash table, DT_RELA/DT_JMPREL and
/// optionally PT_TLS and DT_RELR. Everything lives in one 4 KiB R|W|X page at vaddr 0.
#[derive(Clone, Debug, Default)]
pub struct DynImage {
    /// ET_DYN (position independent) or ET_EXEC.
    pub etype: u16,
    /// Entry point virtual address.
    pub entry: u64,
    /// DT_NEEDED names.
    pub needed: Vec<String>,
    /// DT_SONAME.
    pub soname: Option<String>,
    /// DT_RUNPATH components (joined with ':' in the image).
    pub runpath: Vec<String>,
    /// Dynamic symbols after the null symbol.
    pub symbols: Vec<DynSym>,
    /// Relocations; R_AARCH64_JUMP_SLOT entries go to .rela.plt.
    pub relocs: Vec<DynReloc>,
    /// TLS initialization image and total block size.
    pub tls: Option<(Vec<u8>, u64)>,
    /// Use DT_HASH (SysV) instead of DT_GNU_HASH.
    pub sysv_hash: bool,
    /// Raw DT_RELR entries.
    pub relr: Vec<u64>,
    /// Raw bytes written at a virtual address inside the mapped page.
    pub patches: Vec<(u64, Vec<u8>)>,
}

const DYN_SYMTAB: u64 = 0x100;
const DYN_STRTAB: u64 = 0x300;
const DYN_HASH: u64 = 0x500;
const DYN_RELA: u64 = 0x600;
const DYN_JMPREL: u64 = 0x700;
const DYN_RELR: u64 = 0x780;
const DYN_DYNAMIC: u64 = 0x800;
const DYN_TLS: u64 = 0xa00;

fn put_u16_at(out: &mut [u8], off: usize, value: u16) {
    out[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32_at(out: &mut [u8], off: usize, value: u32) {
    out[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64_at(out: &mut [u8], off: usize, value: u64) {
    out[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

impl DynImage {
    /// A position-independent image with the given entry point.
    #[allow(dead_code)]
    pub fn pie(entry: u64) -> Self {
        DynImage {
            etype: ET_DYN,
            entry,
            ..DynImage::default()
        }
    }

    /// Build the ELF file bytes.
    pub fn build(&self) -> Vec<u8> {
        let mut data = vec![0u8; 0x1000];
        let mut strings = vec![0u8];
        let intern = |strings: &mut Vec<u8>, name: &str| -> u32 {
            if name.is_empty() {
                return 0;
            }
            let offset = strings.len() as u32;
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
            offset
        };

        // Symbol table.
        let mut sym_bytes = vec![0u8; 24];
        for symbol in &self.symbols {
            let offset = intern(&mut strings, symbol.name);
            let mut entry = vec![0u8; 24];
            put_u32_at(&mut entry, 0, offset);
            entry[4] = symbol.info;
            put_u16_at(&mut entry, 6, symbol.shndx);
            put_u64_at(&mut entry, 8, symbol.value);
            put_u64_at(&mut entry, 16, symbol.size);
            sym_bytes.extend_from_slice(&entry);
        }
        assert!(
            sym_bytes.len() <= (DYN_STRTAB - DYN_SYMTAB) as usize,
            "too many synthetic symbols"
        );
        data[DYN_SYMTAB as usize..DYN_SYMTAB as usize + sym_bytes.len()]
            .copy_from_slice(&sym_bytes);

        // String table (NEEDED/SONAME/RUNPATH appended after symbol names).
        let needed_offsets: Vec<u32> = self
            .needed
            .iter()
            .map(|name| intern(&mut strings, name))
            .collect();
        let soname_offset = self
            .soname
            .as_deref()
            .map(|name| intern(&mut strings, name));
        let runpath = self.runpath.join(":");
        let runpath_offset = if runpath.is_empty() {
            0
        } else {
            intern(&mut strings, &runpath)
        };
        assert!(
            strings.len() <= (DYN_HASH - DYN_STRTAB) as usize,
            "synthetic dynamic strings are too long"
        );
        data[DYN_STRTAB as usize..DYN_STRTAB as usize + strings.len()].copy_from_slice(&strings);

        // Hash table. Symbols must be ordered with undefined entries first.
        let nsyms = self.symbols.len() + 1;
        let first_defined = self
            .symbols
            .iter()
            .position(|symbol| symbol.shndx != 0)
            .map(|index| index + 1)
            .unwrap_or(nsyms);
        assert!(
            self.symbols[first_defined.saturating_sub(1)..]
                .iter()
                .all(|symbol| symbol.shndx != 0),
            "defined synthetic symbols must not precede undefined ones"
        );
        if self.sysv_hash {
            let nbucket = 1u32;
            let mut table = vec![0u8; 8 + 4 * nbucket as usize + 4 * nsyms];
            put_u32_at(&mut table, 0, nbucket);
            put_u32_at(&mut table, 4, nsyms as u32);
            let buckets = 8;
            let chains = buckets + 4 * nbucket as usize;
            for index in first_defined..nsyms {
                let name = self.symbols[index - 1].name;
                let hash = crate::dynlink::elf_hash(name.as_bytes()) as usize % nbucket as usize;
                let head = u32::from_le_bytes(
                    table[buckets + hash * 4..buckets + hash * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                put_u32_at(&mut table, chains + index * 4, head);
                put_u32_at(&mut table, buckets + hash * 4, index as u32);
            }
            data[DYN_HASH as usize..DYN_HASH as usize + table.len()].copy_from_slice(&table);
        } else {
            let nbuckets = 1u32;
            let symoffset = first_defined as u32;
            let bloom_shift = 6u32;
            let bloom_size = 1u32;
            let slots = nsyms.saturating_sub(first_defined);
            let mut table = vec![0u8; 16 + 8 * bloom_size as usize + 4 + 4 * slots];
            put_u32_at(&mut table, 0, nbuckets);
            put_u32_at(&mut table, 4, symoffset);
            put_u32_at(&mut table, 8, bloom_size);
            put_u32_at(&mut table, 12, bloom_shift);
            let bloom_at = 16;
            let buckets_at = bloom_at + 8 * bloom_size as usize;
            let chains_at = buckets_at + 4 * nbuckets as usize;
            let mut bloom = 0u64;
            if slots > 0 {
                put_u32_at(&mut table, buckets_at, symoffset);
            }
            for (slot, index) in (first_defined..nsyms).enumerate() {
                let hash = crate::dynlink::gnu_hash(self.symbols[index - 1].name.as_bytes());
                bloom |= 1u64 << (hash % 64);
                bloom |= 1u64 << ((hash >> bloom_shift) % 64);
                let last = slot + 1 == slots;
                // Bit 0 of a chain entry is the end-of-chain flag, so the hash itself is
                // stored with its low bit cleared (as real linkers do).
                let chain = (hash & !1) | u32::from(last);
                put_u32_at(&mut table, chains_at + slot * 4, chain);
            }
            put_u64_at(&mut table, bloom_at, bloom);
            data[DYN_HASH as usize..DYN_HASH as usize + table.len()].copy_from_slice(&table);
        }

        // Relocations, split by table.
        let (plt_relocs, dyn_relocs): (Vec<_>, Vec<_>) = self
            .relocs
            .iter()
            .partition(|reloc| reloc.kind == crate::elf::R_AARCH64_JUMP_SLOT);
        let mut write_rela = |base: u64, relocs: &[DynReloc]| -> u64 {
            for (index, reloc) in relocs.iter().enumerate() {
                let at = base as usize + index * 24;
                let info = (reloc.sym as u64) << 32 | reloc.kind as u64;
                put_u64_at(&mut data, at, reloc.offset);
                put_u64_at(&mut data, at + 8, info);
                put_u64_at(&mut data, at + 16, reloc.addend as u64);
            }
            relocs.len() as u64 * 24
        };
        let relasz = write_rela(DYN_RELA, &dyn_relocs);
        let pltrelsz = write_rela(DYN_JMPREL, &plt_relocs);
        for (index, entry) in self.relr.iter().enumerate() {
            let at = DYN_RELR as usize + index * 8;
            assert!(at < DYN_DYNAMIC as usize, "too many synthetic RELR entries");
            put_u64_at(&mut data, at, *entry);
        }

        // Apply raw data patches (relocation targets, TLS init images, ...).
        for (offset, bytes) in &self.patches {
            let at = *offset as usize;
            assert!(at + bytes.len() <= data.len(), "patch outside the page");
            data[at..at + bytes.len()].copy_from_slice(bytes);
        }
        if let Some((init, _memsz)) = &self.tls {
            let at = DYN_TLS as usize;
            assert!(at + init.len() <= data.len(), "TLS init image is too large");
            data[at..at + init.len()].copy_from_slice(init);
        }

        // Dynamic table.
        let mut dynamic: Vec<u8> = Vec::new();
        let mut push = |tag: i64, value: u64| {
            dynamic.extend_from_slice(&tag.to_le_bytes());
            dynamic.extend_from_slice(&value.to_le_bytes());
        };
        for offset in &needed_offsets {
            push(crate::elf::DT_NEEDED, *offset as u64);
        }
        if let Some(offset) = soname_offset {
            push(crate::elf::DT_SONAME, offset as u64);
        }
        if runpath_offset != 0 {
            push(crate::elf::DT_RUNPATH, runpath_offset as u64);
        }
        push(crate::elf::DT_STRTAB, DYN_STRTAB);
        push(crate::elf::DT_STRSZ, strings.len() as u64);
        push(crate::elf::DT_SYMTAB, DYN_SYMTAB);
        push(crate::elf::DT_SYMENT, 24);
        if self.sysv_hash {
            push(crate::elf::DT_HASH, DYN_HASH);
        } else {
            push(crate::elf::DT_GNU_HASH, DYN_HASH);
        }
        if relasz != 0 {
            push(crate::elf::DT_RELA, DYN_RELA);
            push(crate::elf::DT_RELASZ, relasz);
            push(crate::elf::DT_RELAENT, 24);
        }
        if pltrelsz != 0 {
            push(crate::elf::DT_JMPREL, DYN_JMPREL);
            push(crate::elf::DT_PLTRELSZ, pltrelsz);
            push(crate::elf::DT_PLTREL, crate::elf::DT_RELA as u64);
        }
        if !self.relr.is_empty() {
            push(crate::elf::DT_RELR, DYN_RELR);
            push(crate::elf::DT_RELRSZ, self.relr.len() as u64 * 8);
            push(crate::elf::DT_RELRENT, 8);
        }
        push(crate::elf::DT_NULL, 0);
        assert!(
            DYN_DYNAMIC as usize + dynamic.len() <= DYN_TLS as usize,
            "synthetic dynamic table is too large"
        );
        data[DYN_DYNAMIC as usize..DYN_DYNAMIC as usize + dynamic.len()].copy_from_slice(&dynamic);

        // Program headers: PT_LOAD, PT_DYNAMIC, optional PT_TLS.
        let phnum = 2 + usize::from(self.tls.is_some());
        let data_off = ((64 + 56 * phnum) + 15) & !15;
        let mut out = vec![0u8; data_off + data.len()];
        out[..4].copy_from_slice(&crate::elf::ELF_MAGIC);
        out[4] = crate::elf::ELFCLASS64;
        out[5] = crate::elf::ELFDATA2LSB;
        out[6] = crate::elf::EV_CURRENT;
        put_u16_at(&mut out, 16, self.etype);
        put_u16_at(&mut out, 18, crate::elf::EM_AARCH64);
        put_u32_at(&mut out, 20, 1);
        put_u64_at(&mut out, 24, self.entry);
        put_u64_at(&mut out, 32, 64);
        put_u16_at(&mut out, 52, 64);
        put_u16_at(&mut out, 54, 56);
        put_u16_at(&mut out, 56, phnum as u16);
        let mut ph = 64;
        let mut push_ph = |kind: u32,
                           flags: u32,
                           offset: u64,
                           vaddr: u64,
                           filesz: u64,
                           memsz: u64,
                           align: u64| {
            put_u32_at(&mut out, ph, kind);
            put_u32_at(&mut out, ph + 4, flags);
            put_u64_at(&mut out, ph + 8, offset);
            put_u64_at(&mut out, ph + 16, vaddr);
            put_u64_at(&mut out, ph + 24, vaddr);
            put_u64_at(&mut out, ph + 32, filesz);
            put_u64_at(&mut out, ph + 40, memsz);
            put_u64_at(&mut out, ph + 48, align);
            ph += 56;
        };
        push_ph(
            crate::elf::PT_LOAD,
            crate::elf::PF_R | crate::elf::PF_W | crate::elf::PF_X,
            data_off as u64,
            0,
            data.len() as u64,
            data.len() as u64,
            0x1000,
        );
        push_ph(
            crate::elf::PT_DYNAMIC,
            crate::elf::PF_R,
            data_off as u64 + DYN_DYNAMIC,
            DYN_DYNAMIC,
            dynamic.len() as u64,
            dynamic.len() as u64,
            8,
        );
        if let Some((init, memsz)) = &self.tls {
            push_ph(
                crate::elf::PT_TLS,
                crate::elf::PF_R,
                data_off as u64 + DYN_TLS,
                DYN_TLS,
                init.len() as u64,
                (*memsz).max(init.len() as u64),
                8,
            );
        }
        out[data_off..].copy_from_slice(&data);
        out
    }
}
