//! Minimal ELF64 reader used to recover a generated program's instruction words.
//!
//! The harness owns the generated source, but the assembler decides the final encodings. Reading
//! the symbol table back lets tests verify every sequence word with rox-a64::decode, and lets a
//! failure report name the exact word and disassembly.

/// One generated sequence as recovered from the linked ELF.
#[derive(Clone, Debug)]
pub struct SequenceInfo {
    /// Guest virtual address of the seq_start symbol.
    pub start: u64,
    /// Guest virtual address of the seq_end symbol.
    pub end: u64,
    /// Instruction words between the two symbols, in execution order.
    pub words: Vec<u32>,
}

struct Section {
    name: u32,
    kind: u32,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    entsize: u64,
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    let slice = bytes.get(at..at + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    let slice = bytes.get(at..at + 8)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn cstr(bytes: &[u8], at: usize) -> Option<&str> {
    let tail = bytes.get(at..)?;
    let end = tail.iter().position(|b| *b == 0)?;
    core::str::from_utf8(&tail[..end]).ok()
}

fn sections(bytes: &[u8]) -> Option<(Vec<Section>, usize)> {
    if bytes.get(..4)? != b"\x7fELF" || *bytes.get(4)? != 2 || *bytes.get(5)? != 1 {
        return None;
    }
    let shoff = u64_at(bytes, 0x28)? as usize;
    let shentsize = u16_at(bytes, 0x3a)? as usize;
    let shnum = u16_at(bytes, 0x3c)? as usize;
    let shstrndx = u16_at(bytes, 0x3e)? as usize;
    if shentsize < 64 || shstrndx >= shnum {
        return None;
    }
    let mut out = Vec::with_capacity(shnum);
    for index in 0..shnum {
        let base = shoff.checked_add(index.checked_mul(shentsize)?)?;
        out.push(Section {
            name: u32_at(bytes, base)?,
            kind: u32_at(bytes, base + 4)?,
            addr: u64_at(bytes, base + 16)?,
            offset: u64_at(bytes, base + 24)?,
            size: u64_at(bytes, base + 32)?,
            link: u32_at(bytes, base + 40)?,
            entsize: u64_at(bytes, base + 56)?,
        });
    }
    Some((out, shstrndx))
}

/// Read bytes at a guest virtual address from an ELF64's program headers.
///
/// This is used for diagnostics: when a trace diverges, the harness can decode the instruction
/// immediately before the divergent snapshot even though it only kept architectural state.
pub fn read_bytes_at(
    path: &std::path::Path,
    vaddr: u64,
    len: usize,
) -> Result<Option<Vec<u8>>, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    if bytes.get(..4) != Some(b"\x7fELF") || *bytes.get(4).unwrap_or(&0) != 2 {
        return Ok(None);
    }
    let phoff = u64_at(&bytes, 0x20).unwrap_or(0) as usize;
    let phentsize = u16_at(&bytes, 0x36).unwrap_or(0) as usize;
    let phnum = u16_at(&bytes, 0x38).unwrap_or(0) as usize;
    if phentsize < 56 {
        return Ok(None);
    }
    for index in 0..phnum {
        let base = phoff + index * phentsize;
        let kind = u32_at(&bytes, base).ok_or("truncated program header")?;
        if kind != 1 {
            continue;
        }
        let offset = u64_at(&bytes, base + 8).ok_or("truncated program header")?;
        let paddr = u64_at(&bytes, base + 16).ok_or("truncated program header")?;
        let filesz = u64_at(&bytes, base + 32).ok_or("truncated program header")?;
        if vaddr >= paddr && vaddr - paddr + len as u64 <= filesz {
            let at = (offset + (vaddr - paddr)) as usize;
            let Some(slice) = bytes.get(at..at + len) else {
                return Ok(None);
            };
            return Ok(Some(slice.to_vec()));
        }
    }
    Ok(None)
}

/// Read one 32-bit instruction word at a guest virtual address.
pub fn read_word_at(path: &std::path::Path, vaddr: u64) -> Result<Option<u32>, String> {
    Ok(read_bytes_at(path, vaddr, 4)?
        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])))
}

/// Read the instruction words between two global symbols from an ELF64 file.
///
/// Returns Ok(None) when the file is not an ELF64 or the symbols/sections are absent, so callers
/// can degrade to a smaller diagnostic instead of panicking.
pub fn read_sequence(
    path: &std::path::Path,
    start: &str,
    end: &str,
) -> Result<Option<SequenceInfo>, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let Some((sections, shstrndx)) = sections(&bytes) else {
        return Ok(None);
    };
    let shstr = &sections[shstrndx];
    let strings = bytes
        .get(shstr.offset as usize..(shstr.offset + shstr.size) as usize)
        .ok_or_else(|| "section-name string table is out of bounds".to_string())?;
    let mut text: Option<&Section> = None;
    let mut symtab: Option<&Section> = None;
    for section in &sections {
        let Some(name) = cstr(strings, section.name as usize) else {
            continue;
        };
        if name == ".text" {
            text = Some(section);
        } else if section.kind == 2 {
            symtab = Some(section);
        }
    }
    let (Some(text), Some(symtab)) = (text, symtab) else {
        return Ok(None);
    };
    if symtab.link as usize >= sections.len() {
        return Ok(None);
    }
    let strtab = &sections[symtab.link as usize];
    let symstr = bytes
        .get(strtab.offset as usize..(strtab.offset + strtab.size) as usize)
        .ok_or_else(|| "symbol string table is out of bounds".to_string())?;
    let entsize = if symtab.entsize == 0 {
        24
    } else {
        symtab.entsize as usize
    };
    let mut start_addr = None;
    let mut end_addr = None;
    let count = symtab.size as usize / entsize;
    for index in 0..count {
        let base = symtab.offset as usize + index * entsize;
        let Some(name) = u32_at(&bytes, base) else {
            break;
        };
        let Some(value) = u64_at(&bytes, base + 8) else {
            break;
        };
        let Some(sym_name) = cstr(symstr, name as usize) else {
            continue;
        };
        if sym_name == start {
            start_addr = Some(value);
        } else if sym_name == end {
            end_addr = Some(value);
        }
    }
    let (Some(start_addr), Some(end_addr)) = (start_addr, end_addr) else {
        return Ok(None);
    };
    if end_addr < start_addr {
        return Err(format!("symbol {end} is below {start}"));
    }
    let begin = text
        .offset
        .checked_add(
            start_addr
                .checked_sub(text.addr)
                .ok_or("seq_start is outside .text")?,
        )
        .ok_or("text offset overflow")? as usize;
    let stop = text
        .offset
        .checked_add(
            end_addr
                .checked_sub(text.addr)
                .ok_or("seq_end is outside .text")?,
        )
        .ok_or("text offset overflow")? as usize;
    if stop < begin || stop > bytes.len() {
        return Err("sequence range is outside the file".into());
    }
    let mut words = Vec::with_capacity((stop - begin) / 4);
    for chunk in bytes[begin..stop].chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(Some(SequenceInfo {
        start: start_addr,
        end: end_addr,
        words,
    }))
}
