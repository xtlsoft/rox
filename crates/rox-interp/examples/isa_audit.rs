//! ISA coverage audit: run every instruction word in the executable sections of AArch64 ELF
//! files through the rox decoder (with the MAX persona) and the T0 interpreter, and count the
//! words rox cannot decode or execute.
//!
//! Usage: `cargo run --release -p rox-interp --example isa_audit -- [--words OUT] PATH...`
//!
//! Each PATH is a file or a directory (walked recursively, symlinks not followed). The tool
//! prints per-path totals and, with `--words OUT`, writes every failing word as
//! `word count class files` lines so the caller can attribute them with objdump.
//!
//! A word is
//! - `undecoded` when the decoder returns `Op::Unallocated`;
//! - `unimpl` when it decodes but T0 returns `Trap::Unimplemented`;
//! - `undef` when it decodes but T0 returns `Trap::Undefined` both outside and inside
//!   streaming mode (an encoding gated off at execution time).
//!
//! Executable sections also hold literal pools and jump tables, so a few undecoded words per
//! binary are data, not instructions; objdump attribution separates the two.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use rox_a64::{Op, Persona, decode};
use rox_interp::{Trap, execute};
use rox_mem::FlatMemory;
use rox_state::CpuState;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Ok,
    Undecoded,
    Unimpl,
    Undef,
}

fn classify(word: u32) -> Class {
    const PC: u64 = 0x4000;
    let inst = decode(word, PC, &Persona::MAX);
    if inst.op == Op::Unallocated {
        return Class::Undecoded;
    }
    let mut last = Class::Ok;
    for svcr in [0u32, 3] {
        let result = std::panic::catch_unwind(|| {
            let mut state = CpuState::new();
            state.pc = PC;
            state.x = [0x8000; 31];
            state.sp = 0x8000;
            state.svcr = svcr;
            let mut memory = FlatMemory::new(0x1_0000);
            execute(&mut state, &mut memory, &inst)
        });
        last = match result {
            Ok(Err(Trap::Unimplemented { .. })) => Class::Unimpl,
            Ok(Err(Trap::Undefined { .. })) => Class::Undef,
            Err(_) => Class::Unimpl,
            Ok(_) => return Class::Ok,
        };
        if last == Class::Unimpl {
            return last;
        }
    }
    last
}

/// The executable byte ranges of an ELF64 little-endian AArch64 file.
fn exec_ranges(data: &[u8]) -> Vec<(usize, usize)> {
    let u16_at = |o: usize| u16::from_le_bytes([data[o], data[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
    if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 || data[5] != 1 {
        return Vec::new();
    }
    if u16_at(18) != 183 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let shoff = u64_at(40) as usize;
    let shentsize = u16_at(58) as usize;
    let shnum = u16_at(60) as usize;
    if shoff != 0 && shentsize >= 64 && shoff + shnum * shentsize <= data.len() {
        for i in 0..shnum {
            let s = shoff + i * shentsize;
            let sh_type = u32_at(s + 4);
            let flags = u64_at(s + 8);
            let off = u64_at(s + 24) as usize;
            let size = u64_at(s + 32) as usize;
            // SHT_PROGBITS with SHF_EXECINSTR.
            if sh_type == 1 && flags & 4 != 0 && off.saturating_add(size) <= data.len() {
                out.push((off, off + size));
            }
        }
    }
    if out.is_empty() {
        let phoff = u64_at(32) as usize;
        let phentsize = u16_at(54) as usize;
        let phnum = u16_at(56) as usize;
        for i in 0..phnum {
            let p = phoff + i * phentsize;
            if p + 56 > data.len() {
                break;
            }
            // PT_LOAD with PF_X.
            if u32_at(p) == 1 && u32_at(p + 4) & 1 != 0 {
                let off = u64_at(p + 8) as usize;
                let size = u64_at(p + 32) as usize;
                if off.saturating_add(size) <= data.len() {
                    out.push((off, off + size));
                }
            }
        }
    }
    out
}

fn walk(path: &Path, out: &mut Vec<PathBuf>) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.is_dir() {
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                walk(&entry.path(), out);
            }
        }
    } else if meta.is_file() && meta.len() > 64 {
        out.push(path.to_path_buf());
    }
}

#[derive(Default)]
struct FileWords {
    words: HashMap<u32, u64>,
    total: u64,
}

fn scan(path: &Path) -> Option<FileWords> {
    let mut head = [0u8; 20];
    {
        use std::io::Read;
        let mut file = fs::File::open(path).ok()?;
        file.read_exact(&mut head).ok()?;
    }
    if &head[0..4] != b"\x7fELF" || head[18] != 183 {
        return None;
    }
    let data = fs::read(path).ok()?;
    let mut fw = FileWords::default();
    for (start, end) in exec_ranges(&data) {
        for chunk in data[start..end].chunks_exact(4) {
            let word = u32::from_le_bytes(chunk.try_into().unwrap());
            *fw.words.entry(word).or_default() += 1;
            fw.total += 1;
        }
    }
    Some(fw)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut words_out = None;
    if args.first().map(String::as_str) == Some("--words") {
        words_out = Some(args[1].clone());
        args.drain(0..2);
    }
    let mut classes: HashMap<u32, Class> = HashMap::new();
    let mut report: Vec<String> = Vec::new();
    // word -> (count, class, sample files)
    let mut failing: HashMap<u32, (u64, Class, Vec<String>)> = HashMap::new();
    for root in &args {
        let mut files = Vec::new();
        walk(Path::new(root), &mut files);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = files.len().div_ceil(threads).max(1);
        let scanned: Vec<(PathBuf, FileWords)> = std::thread::scope(|s| {
            let handles: Vec<_> = files
                .chunks(chunk)
                .map(|part| {
                    s.spawn(move || {
                        part.iter()
                            .filter_map(|p| scan(p).map(|fw| (p.clone(), fw)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let mut new_words: Vec<u32> = scanned
            .iter()
            .flat_map(|(_, fw)| fw.words.keys().copied())
            .filter(|w| !classes.contains_key(w))
            .collect();
        new_words.sort_unstable();
        new_words.dedup();
        let chunk = new_words.len().div_ceil(threads).max(1);
        let classified: Vec<(u32, Class)> = std::thread::scope(|s| {
            let handles: Vec<_> = new_words
                .chunks(chunk)
                .map(|part| {
                    s.spawn(move || part.iter().map(|&w| (w, classify(w))).collect::<Vec<_>>())
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        classes.extend(classified);
        let (mut total, mut bad) = (0u64, [0u64; 4]);
        let mut bad_files = 0usize;
        for (path, fw) in &scanned {
            total += fw.total;
            let mut any = false;
            for (&w, &n) in &fw.words {
                let c = classes[&w];
                if c != Class::Ok {
                    any = true;
                    bad[c as usize] += n;
                    let e = failing.entry(w).or_insert((0, c, Vec::new()));
                    e.0 += n;
                    if e.2.len() < 3 {
                        e.2.push(path.display().to_string());
                    }
                }
            }
            bad_files += any as usize;
        }
        let line = format!(
            "{root}: {} ELF files, {total} words; undecoded {} unimpl {} undef {}; files with any: {bad_files}",
            scanned.len(),
            bad[Class::Undecoded as usize],
            bad[Class::Unimpl as usize],
            bad[Class::Undef as usize],
        );
        println!("{line}");
        report.push(line);
    }
    if let Some(out) = words_out {
        let mut rows: Vec<_> = failing.into_iter().collect();
        rows.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        let text: String = rows
            .iter()
            .map(|(w, (n, c, files))| format!("{w:08x} {n} {c:?} {}\n", files.join(",")))
            .collect();
        fs::write(out, text).expect("write words file");
    }
}
