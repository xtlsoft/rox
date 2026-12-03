//! The transparent code cache: translated T1 code kept on disk across processes.
//!
//! `ROX_CODE_CACHE=1` (or `--code-cache`) makes every process save the T1 blocks it
//! translated to a cache directory and load them in later processes that run the same
//! program: at start, after `execve`, in a fork child and whenever the translator changes
//! configuration. docs/design/11-code-cache.md is the design; this module holds
//!
//! * the process-wide options and the directory (keys, atomic writes, the size cap);
//! * the stat identity of an image file ([stat_identity]);
//! * the file format ([CacheFile]): an index searched in place and one checksummed record
//!   per block, so opening a file costs the same whatever its size and a process reads
//!   only the blocks it runs;
//! * the steps of one translator *generation* ([Generation], the `impl T1Jit` at the end):
//!   opening its file, replaying a block when the dispatcher first misses it, replaying a
//!   recorded tier-up window, and saving.
//!
//! Image identities are `rox-aot`'s ([ImageIdentity], with the stat identity as the hash)
//! and a block is the translator's persistent form ([CachedBlock]), fault sites included.

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime};

use rox_a64::Persona;
use rox_aot::ImageIdentity;
use rox_linux_user::HostSpace;
use rox_mem::Perms;
use rox_t1::CachedBlock;

use crate::images::SharedImages;
use crate::{JitStats, T1Jit, read_guest_words};

/// The `--code-cache` / `--no-code-cache` override: 0 follows the environment, 1 on, 2 off.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Turn the transparent code cache on or off for this process, overriding `ROX_CODE_CACHE`.
/// Call before the guest starts.
pub fn set_enabled(enabled: bool) {
    OVERRIDE.store(if enabled { 1 } else { 2 }, Ordering::Relaxed);
}

/// The process-wide settings, read once.
struct Options {
    dir: PathBuf,
    verbose: bool,
    /// Largest file a save writes or a load reads.
    max_file: u64,
    /// The directory's size cap.
    max_total: u64,
}

/// Whether the cache is on when neither the command line nor `ROX_CODE_CACHE` says: on,
/// unless the binary was built with `ROX_CODE_CACHE_DEFAULT=0` in the build environment.
const DEFAULT_ON: bool = match option_env!("ROX_CODE_CACHE_DEFAULT") {
    Some(value) => !(value.len() == 1 && value.as_bytes()[0] == b'0'),
    None => true,
};

/// Default cap of one cache file.
const DEFAULT_MAX_FILE: u64 = 256 << 20;
/// Default cap of the cache directory.
const DEFAULT_MAX_TOTAL: u64 = 2 << 30;
/// A file younger than this is not identified: its timestamps cannot tell two writes apart.
const RACY_WINDOW: Duration = Duration::from_secs(2);
/// A save needs this many new blocks, and at least one new block per this many loaded ones.
const MIN_NEW_BLOCKS: usize = 16;
const NEW_BLOCK_RATIO: usize = 32;
/// Profile windows one file keeps, and the hottest entries kept of each.
const MAX_WINDOWS: usize = 16;
const MAX_WINDOW_ENTRIES: usize = 8192;
/// Blocks of a recorded window replayed before its regions are decided again.
const REPLAY_BLOCKS: usize = 256;
/// The visit of a PC without a block on which the dispatchers ask the file: a block that
/// runs once is cheaper interpreted than replayed.
pub(crate) const REPLAY_VISIT: u32 = 2;
/// File name suffix of a cache file.
const SUFFIX: &str = ".roxcc";

fn options() -> Option<&'static Options> {
    static OPTIONS: OnceLock<Option<Options>> = OnceLock::new();
    OPTIONS
        .get_or_init(|| {
            let requested = match OVERRIDE.load(Ordering::Relaxed) {
                1 => true,
                2 => false,
                _ => match std::env::var("ROX_CODE_CACHE") {
                    Ok(value) if value.trim().is_empty() => DEFAULT_ON,
                    Ok(value) => matches!(value.trim(), "1" | "on" | "true" | "yes"),
                    Err(_) => DEFAULT_ON,
                },
            };
            if !requested {
                return None;
            }
            let dir = location()?;
            let size = |name: &str, default: u64| {
                std::env::var(name)
                    .ok()
                    .and_then(|value| crate::parse_size(&value))
                    .map_or(default, |size| size as u64)
            };
            Some(Options {
                dir,
                verbose: std::env::var_os("ROX_CODE_CACHE_VERBOSE").is_some_and(|v| v != "0"),
                max_file: size("ROX_CODE_CACHE_MAX_FILE", DEFAULT_MAX_FILE),
                max_total: size("ROX_CODE_CACHE_MAX", DEFAULT_MAX_TOTAL),
            })
        })
        .as_ref()
}

/// The directory the cache uses, whether or not it is on: `ROX_CODE_CACHE_DIR`, else
/// `$XDG_CACHE_HOME/rox/codecache`, else `$HOME/.cache/rox/codecache`. None when that is not
/// an absolute path (the cache is then off).
pub fn location() -> Option<PathBuf> {
    let dir = std::env::var_os("ROX_CODE_CACHE_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .filter(|value| !value.is_empty())
                .map(|base| PathBuf::from(base).join("rox/codecache"))
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join(".cache/rox/codecache"))
        })?;
    dir.is_absolute().then_some(dir)
}

/// The directory's size cap (`ROX_CODE_CACHE_MAX`, default 2 GiB).
pub fn size_cap() -> u64 {
    std::env::var("ROX_CODE_CACHE_MAX")
        .ok()
        .and_then(|value| crate::parse_size(&value))
        .map_or(DEFAULT_MAX_TOTAL, |size| size as u64)
}

/// The cache files in `dir` with their sizes. A missing directory has none.
pub fn files(dir: &Path) -> Vec<(PathBuf, u64)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(SUFFIX))
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            meta.is_file().then(|| (entry.path(), meta.len()))
        })
        .collect()
}

/// Whether the transparent code cache was requested and has a directory.
pub fn enabled() -> bool {
    options().is_some()
}

/// The cache directory, when the cache is on (for `rox doctor` and tests).
pub fn directory() -> Option<PathBuf> {
    options().map(|options| options.dir.clone())
}

fn note(args: std::fmt::Arguments<'_>) {
    if options().is_some_and(|options| options.verbose) {
        eprintln!("rox code cache: {args}");
    }
}

/// FNV-1a over a list of words.
fn fnv_words(words: &[u64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for word in words {
        for byte in word.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// A hash of this rox build: the GNU build ID of the running executable, read from its own
/// program headers in memory (no file access), else the stat identity of `/proc/self/exe`.
/// Computed once per process.
fn build_fingerprint() -> u64 {
    static ID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ID.get_or_init(|| match gnu_build_id() {
        Some(id) => {
            let words: Vec<u64> = id.iter().map(|&byte| u64::from(byte)).collect();
            fnv_words(&words)
        }
        None => fnv_words(&[stat_identity(Path::new("/proc/self/exe")), 0xb1d]),
    })
}

/// The `NT_GNU_BUILD_ID` note of the running executable, found through `__ehdr_start`
/// (the linker-defined address of the executable's own ELF header).
fn gnu_build_id() -> Option<&'static [u8]> {
    unsafe extern "C" {
        static __ehdr_start: u8;
    }
    const PT_LOAD: u32 = 1;
    const PT_NOTE: u32 = 4;
    const NT_GNU_BUILD_ID: u32 = 3;
    // SAFETY: `__ehdr_start` is the mapped ELF header of this executable, and its program
    // header table and PT_NOTE segments are mapped with it (they are in the first PT_LOAD
    // segment, which is how the dynamic loader and libc find them too). Every read below
    // stays inside the table and the note segment whose bounds the headers give.
    unsafe {
        let base = (&raw const __ehdr_start).cast::<u8>();
        let header = core::slice::from_raw_parts(base, 64);
        if header[..4] != *b"\x7fELF" || header[4] != 2 {
            return None;
        }
        let u16_at = |bytes: &[u8], at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let phoff = u64_at(header, 32) as usize;
        let phentsize = usize::from(u16_at(header, 54));
        let phnum = usize::from(u16_at(header, 56));
        if phentsize < 56 || phnum == 0 {
            return None;
        }
        let table = core::slice::from_raw_parts(base.add(phoff), phentsize * phnum);
        let entry = |index: usize| &table[index * phentsize..][..56];
        let kind = |entry: &[u8]| u32::from_le_bytes(entry[..4].try_into().unwrap());
        // The load bias: the header sits at the first loadable segment's (offset 0) address.
        let first = (0..phnum)
            .map(entry)
            .find(|entry| kind(entry) == PT_LOAD && u64_at(entry, 8) == 0)?;
        let bias = (base as usize).wrapping_sub(u64_at(first, 16) as usize);
        for index in 0..phnum {
            let segment = entry(index);
            if kind(segment) != PT_NOTE {
                continue;
            }
            let start = bias.wrapping_add(u64_at(segment, 16) as usize) as *const u8;
            let notes = core::slice::from_raw_parts(start, u64_at(segment, 32) as usize);
            let mut at = 0usize;
            while at + 12 <= notes.len() {
                let word = |at: usize| u32::from_le_bytes(notes[at..at + 4].try_into().unwrap());
                let (namesz, descsz, note) =
                    (word(at) as usize, word(at + 4) as usize, word(at + 8));
                let name = at + 12;
                let desc = name + namesz.next_multiple_of(4);
                let next = desc + descsz.next_multiple_of(4);
                if next > notes.len() {
                    break;
                }
                if note == NT_GNU_BUILD_ID && notes[name..name + namesz] == *b"GNU\0" && descsz > 0
                {
                    return Some(&notes[desc..desc + descsz]);
                }
                at = next;
            }
        }
        None
    }
}

/// The stat identity of the file at `path`: a hash of its device, inode, size, mtime and
/// ctime, or 0 when the file cannot be identified.
///
/// The transparent cache uses this where `rox aot` hashes the file's contents. A file whose
/// mtime or ctime is younger than [RACY_WINDOW] is not identified: a second write within the
/// same clock tick would leave the same timestamps on different contents.
pub(crate) fn stat_identity(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if !meta.is_file() {
        return 0;
    }
    let now = SystemTime::now();
    let young = |seconds: i64, nanos: i64| {
        let Ok(seconds) = u64::try_from(seconds) else {
            return false;
        };
        let stamp =
            SystemTime::UNIX_EPOCH + Duration::new(seconds, nanos.clamp(0, 999_999_999) as u32);
        // A timestamp in the future is as untrustworthy as a fresh one.
        now.duration_since(stamp).is_ok_and(|age| age < RACY_WINDOW) || stamp > now
    };
    if young(meta.mtime(), meta.mtime_nsec()) || young(meta.ctime(), meta.ctime_nsec()) {
        return 0;
    }
    let hash = fnv_words(&[
        meta.dev(),
        meta.ino(),
        meta.size(),
        meta.mtime() as u64,
        meta.mtime_nsec() as u64,
        meta.ctime() as u64,
        meta.ctime_nsec() as u64,
    ]);
    // 0 means "unidentified" everywhere.
    hash.max(1)
}

/// The CPUID feature words of this host (leaf 1 and leaf 7).
fn host_features() -> [u64; 2] {
    // SAFETY: CPUID is available on every x86-64 CPU.
    #[allow(unused_unsafe)]
    let (basic, extended) = unsafe {
        (
            core::arch::x86_64::__cpuid(1),
            core::arch::x86_64::__cpuid_count(7, 0),
        )
    };
    [
        u64::from(basic.ecx) << 32 | u64::from(basic.edx),
        u64::from(extended.ebx) << 32 | u64::from(extended.ecx),
    ]
}

/// The cache file of one (main image, persona, cache geometry, translator configuration).
fn file_path(
    options: &Options,
    main: &ImageIdentity,
    persona: &Persona,
    target: &Target,
) -> PathBuf {
    let mut words = vec![
        main.hash,
        main.bias,
        main.entry,
        main.map_start,
        main.map_end,
        target.cache_base,
        target.cache_capacity,
        u64::from(VERSION),
    ];
    // The host CPU's feature words: a cache directory may be shared between machines (a
    // network home, a copied container), and code generated for one CPU's extensions must
    // not be replayed on a CPU without them.
    words.extend(host_features());
    // Every persona field, present and future: two personas decode differently.
    let persona = format!("{persona:?}");
    words.extend(persona.bytes().map(u64::from));
    let key = fnv_words(&words);
    options
        .dir
        .join(format!("{key:016x}-{:016x}{SUFFIX}", target.config))
}

/// The effective user, as the owner of this process's `/proc` entry.
fn effective_uid() -> Option<u32> {
    static UID: OnceLock<Option<u32>> = OnceLock::new();
    *UID.get_or_init(|| std::fs::metadata("/proc/self").ok().map(|meta| meta.uid()))
}

/// A 64-bit checksum, eight bytes at a time. It detects damage; it is not a signature.
fn hash64(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut hash = K ^ bytes.len() as u64;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        hash = (hash ^ word).wrapping_mul(K);
        hash ^= hash >> 29;
    }
    let mut tail = [0u8; 8];
    let rest = chunks.remainder();
    tail[..rest.len()].copy_from_slice(rest);
    hash = (hash ^ u64::from_le_bytes(tail)).wrapping_mul(K);
    hash ^ (hash >> 32)
}

/// One tier-up profile window whose hot code became regions.
///
/// The cache stores no regions. It stores what the tier-up decided them from, so a later
/// process can decide again from live guest memory, without counting: the window's entry
/// counts, each counted block's guest extent (a superblock covers more than the run up to
/// its first branch), and the entry PCs of the regions the window produced. A window is
/// advice: everything compiled from it is derived from the guest's own instructions.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub(crate) struct ProfileWindow {
    /// Entry PCs of the regions the window produced.
    heads: Vec<u64>,
    /// `(guest PC, entries counted, guest bytes of the block)`, hottest first.
    entries: Vec<(u64, u64, u32)>,
}

// The file, little endian:
//
//   header (HEADER_LEN bytes)
//        0  magic            8  version           12  image count
//       16  cache base      24  cache capacity    32  config fingerprint
//       40  persona hash    48  block count (u32) 52  window count (u32)
//       56  layout end      64  meta length       72  file length
//       80  checksum of the header up to here and of the meta section
//   index: block count * { u64 guest pc, u64 record offset }, ascending guest pc
//   meta: the image table, then the profile windows
//   records, each RECORD_HEAD bytes, its exit sites, its fault sites and its code:
//        0  checksum of the rest of the record            8  record length (u32)
//       12  image index (u16)   14  block kind   15  flags (REGION_RECORD)
//       16  guest pc        24  cache offset (u32)   28  code length (u32)
//       32  guest bytes (u32)   36  body offset (u32)    40  guest word hash
//       48  paired callee (u64::MAX: none)   56  site count (u32)   60  fault count (u32)
//   and after the code of a call-inlining region (flag REGION_RECORD): range count (u32),
//   callee count (u32), the ranges as { u64 start, u64 end } and the callees as u64 guest
//   PCs. A region's guest word hash covers the words of all its ranges, in order.
//
// Only the header and the meta section are checked when a file is opened; the index is
// searched in place and each record carries its own checksum, verified when the record is
// used. Opening a file therefore costs the same whatever its size, and a process reads only
// the records of the blocks it runs.
const MAGIC: [u8; 8] = *b"ROXCC\0\0\x01";
const VERSION: u32 = 2;
const HEADER_LEN: usize = 88;
const INDEX_ENTRY: usize = 16;
const RECORD_HEAD: usize = 64;
const NO_CALLEE: u64 = u64::MAX;
/// Record flag: the record is a call-inlining region ([rox_t1::CachedRegion]).
const REGION_RECORD: u8 = 1;
/// Images one file may name; past it the file is rebuilt from the live blocks only.
const MAX_IMAGES: usize = 512;

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(bytes[at..at + 2].try_into().expect("two bytes"))
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

/// A bounds-checked cursor over the meta section.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(len)?;
        let slice = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(slice)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|bytes| u32_at(bytes, 0))
    }

    fn u64(&mut self) -> Option<u64> {
        self.take(8).map(|bytes| u64_at(bytes, 0))
    }
}

/// Encode one block, or the block of a call-inlining region with the region's ranges and
/// callees, as a file record.
fn encode_record(
    block: &CachedBlock,
    image: u16,
    region: Option<&rox_t1::CachedRegion>,
) -> Vec<u8> {
    let tail = region.map_or(0, |region| {
        8 + 16 * region.ranges.len() + 8 * region.calls.len()
    });
    let len = (RECORD_HEAD
        + 16 * block.sites.len()
        + 16 * block.fault_sites.len()
        + block.code.len()
        + tail)
        .next_multiple_of(8);
    let mut out = Vec::with_capacity(len);
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.extend_from_slice(&image.to_le_bytes());
    out.push(block.kind.as_u8());
    out.push(if region.is_some() { REGION_RECORD } else { 0 });
    out.extend_from_slice(&block.guest_pc.to_le_bytes());
    out.extend_from_slice(&block.offset.to_le_bytes());
    out.extend_from_slice(&block.code_len.to_le_bytes());
    out.extend_from_slice(&block.guest_bytes.to_le_bytes());
    out.extend_from_slice(&block.body_offset.to_le_bytes());
    out.extend_from_slice(&block.guest_words.to_le_bytes());
    out.extend_from_slice(&block.call_target.unwrap_or(NO_CALLEE).to_le_bytes());
    out.extend_from_slice(&(block.sites.len() as u32).to_le_bytes());
    out.extend_from_slice(&(block.fault_sites.len() as u32).to_le_bytes());
    for site in &block.sites {
        out.extend_from_slice(&site.target_pc.to_le_bytes());
        out.extend_from_slice(&site.offset.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
    }
    for fault in &block.fault_sites {
        out.extend_from_slice(&fault.site.to_le_bytes());
        out.extend_from_slice(&fault.resume.to_le_bytes());
        out.extend_from_slice(&fault.guest_pc.to_le_bytes());
    }
    out.extend_from_slice(&block.code);
    if let Some(region) = region {
        out.extend_from_slice(&(region.ranges.len() as u32).to_le_bytes());
        out.extend_from_slice(&(region.calls.len() as u32).to_le_bytes());
        for &(start, end) in &region.ranges {
            out.extend_from_slice(&start.to_le_bytes());
            out.extend_from_slice(&end.to_le_bytes());
        }
        for call in &region.calls {
            out.extend_from_slice(&call.to_le_bytes());
        }
    }
    out.resize(len, 0);
    let checksum = hash64(&out[8..]);
    out[..8].copy_from_slice(&checksum.to_le_bytes());
    out
}

/// Encode the image table and the profile windows.
fn encode_meta(images: &[ImageIdentity], windows: &[ProfileWindow]) -> Vec<u8> {
    let mut out = Vec::new();
    for image in images {
        let name = image.name.as_bytes();
        let path = image.path.as_deref().unwrap_or("").as_bytes();
        for word in [
            image.hash,
            image.bias,
            image.entry,
            image.map_start,
            image.map_end,
        ] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(path);
    }
    for window in windows {
        out.extend_from_slice(&(window.heads.len() as u32).to_le_bytes());
        out.extend_from_slice(&(window.entries.len() as u32).to_le_bytes());
        for head in &window.heads {
            out.extend_from_slice(&head.to_le_bytes());
        }
        for &(pc, count, bytes) in &window.entries {
            out.extend_from_slice(&pc.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&bytes.to_le_bytes());
        }
    }
    out
}

/// What a file is for: the geometry and configuration its code was generated under.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Target {
    cache_base: u64,
    cache_capacity: u64,
    config: u64,
    persona: u64,
}

/// Assemble a complete file from encoded records, `(guest pc, record)`.
fn encode_file(
    target: Target,
    images: &[ImageIdentity],
    windows: &[ProfileWindow],
    layout_end: u64,
    records: &mut [(u64, std::borrow::Cow<'_, [u8]>)],
) -> Vec<u8> {
    records.sort_unstable_by_key(|(pc, _)| *pc);
    let meta = encode_meta(images, windows);
    let index_len = records.len() * INDEX_ENTRY;
    let body: usize = records.iter().map(|(_, record)| record.len()).sum();
    let file_len = HEADER_LEN + index_len + meta.len() + body;
    let mut out = Vec::with_capacity(file_len);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(images.len() as u32).to_le_bytes());
    out.extend_from_slice(&target.cache_base.to_le_bytes());
    out.extend_from_slice(&target.cache_capacity.to_le_bytes());
    out.extend_from_slice(&target.config.to_le_bytes());
    out.extend_from_slice(&target.persona.to_le_bytes());
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    out.extend_from_slice(&(windows.len() as u32).to_le_bytes());
    out.extend_from_slice(&layout_end.to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    out.extend_from_slice(&(file_len as u64).to_le_bytes());
    let mut checked = out.clone();
    checked.extend_from_slice(&meta);
    out.extend_from_slice(&hash64(&checked).to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_LEN);
    let mut at = (HEADER_LEN + index_len + meta.len()) as u64;
    for (pc, record) in records.iter() {
        out.extend_from_slice(&pc.to_le_bytes());
        out.extend_from_slice(&at.to_le_bytes());
        at += record.len() as u64;
    }
    out.extend_from_slice(&meta);
    for (_, record) in records.iter() {
        out.extend_from_slice(record);
    }
    out
}

/// A region record's guest ranges and embedded callees.
type RegionTail = (Vec<(u64, u64)>, Vec<u64>);

/// One record of an open file, bounds-checked and checksummed.
struct Record<'a> {
    bytes: &'a [u8],
}

impl Record<'_> {
    fn image(&self) -> u16 {
        u16_at(self.bytes, 12)
    }

    fn guest_pc(&self) -> u64 {
        u64_at(self.bytes, 16)
    }

    fn offset(&self) -> u32 {
        u32_at(self.bytes, 24)
    }

    fn code_len(&self) -> u32 {
        u32_at(self.bytes, 28)
    }

    fn guest_bytes(&self) -> u32 {
        u32_at(self.bytes, 32)
    }

    fn guest_words(&self) -> u64 {
        u64_at(self.bytes, 40)
    }

    fn call_target(&self) -> Option<u64> {
        Some(u64_at(self.bytes, 48)).filter(|&target| target != NO_CALLEE)
    }

    /// Whether the record is a call-inlining region.
    fn is_region(&self) -> bool {
        self.bytes[15] & REGION_RECORD != 0
    }

    /// The offset of the record's code.
    fn code_at(&self) -> Option<usize> {
        let sites = u32_at(self.bytes, 56) as usize;
        let faults = u32_at(self.bytes, 60) as usize;
        RECORD_HEAD
            .checked_add(sites.checked_mul(16)?)?
            .checked_add(faults.checked_mul(16)?)
    }

    /// A region record's guest ranges and embedded callees.
    fn region(&self) -> Option<RegionTail> {
        if !self.is_region() {
            return None;
        }
        let at = self.code_at()?.checked_add(self.code_len() as usize)?;
        let mut cursor = Cursor {
            bytes: self.bytes,
            at,
        };
        let ranges = cursor.u32()? as usize;
        let calls = cursor.u32()? as usize;
        // Bounded by the record before anything is allocated.
        if ranges.checked_mul(16)?.checked_add(calls.checked_mul(8)?)?
            > self.bytes.len().saturating_sub(cursor.at)
        {
            return None;
        }
        let ranges = (0..ranges)
            .map(|_| Some((cursor.u64()?, cursor.u64()?)))
            .collect::<Option<Vec<_>>>()?;
        let calls = (0..calls)
            .map(|_| cursor.u64())
            .collect::<Option<Vec<_>>>()?;
        Some((ranges, calls))
    }

    /// The region record's dependencies besides [Record::call_target]: the callees it embeds.
    fn region_calls(&self) -> Vec<u64> {
        self.region().map(|(_, calls)| calls).unwrap_or_default()
    }

    /// Decode the record into the translator's block form.
    fn block(&self) -> Option<CachedBlock> {
        let bytes = self.bytes;
        let sites = u32_at(bytes, 56) as usize;
        let faults = u32_at(bytes, 60) as usize;
        let code_len = self.code_len() as usize;
        let sites_at = RECORD_HEAD;
        let faults_at = sites_at.checked_add(sites.checked_mul(16)?)?;
        let code_at = faults_at.checked_add(faults.checked_mul(16)?)?;
        let code = bytes.get(code_at..code_at.checked_add(code_len)?)?;
        Some(CachedBlock {
            guest_pc: self.guest_pc(),
            guest_bytes: self.guest_bytes(),
            offset: self.offset(),
            code_len: self.code_len(),
            body_offset: u32_at(bytes, 36),
            kind: rox_t1::BlockKind::from_u8(bytes[14])?,
            guest_words: self.guest_words(),
            call_target: self.call_target(),
            sites: (0..sites)
                .map(|index| {
                    let at = sites_at + 16 * index;
                    rox_t1::ChainPatch {
                        target_pc: u64_at(bytes, at),
                        offset: u32_at(bytes, at + 8),
                    }
                })
                .collect(),
            fault_sites: (0..faults)
                .map(|index| {
                    let at = faults_at + 16 * index;
                    rox_t1::FaultSite {
                        site: u32_at(bytes, at),
                        resume: u32_at(bytes, at + 4),
                        guest_pc: u64_at(bytes, at + 8),
                    }
                })
                .collect(),
            code: code.to_vec(),
        })
    }
}

/// An open cache file: the mapping, and the small parts decoded when it was opened.
pub(crate) struct CacheFile {
    bytes: rox_linux_user::FileBytes,
    target: Target,
    blocks: usize,
    layout_end: u64,
    images: Vec<ImageIdentity>,
    windows: Vec<ProfileWindow>,
}

impl CacheFile {
    /// Validate the header and the meta section of `bytes`.
    fn parse(bytes: rox_linux_user::FileBytes) -> Result<CacheFile, &'static str> {
        if bytes.len() < HEADER_LEN || bytes[..8] != MAGIC {
            return Err("not a code cache file");
        }
        if u32_at(&bytes, 8) != VERSION {
            return Err("another format version");
        }
        let image_count = u32_at(&bytes, 12) as usize;
        let blocks = u32_at(&bytes, 48) as usize;
        let window_count = u32_at(&bytes, 52) as usize;
        let layout_end = u64_at(&bytes, 56);
        let meta_len = usize::try_from(u64_at(&bytes, 64)).map_err(|_| "meta length")?;
        if u64_at(&bytes, 72) != bytes.len() as u64 {
            return Err("truncated");
        }
        let meta_at = blocks
            .checked_mul(INDEX_ENTRY)
            .and_then(|index| index.checked_add(HEADER_LEN))
            .ok_or("index length")?;
        let meta = meta_at
            .checked_add(meta_len)
            .and_then(|end| bytes.get(meta_at..end))
            .ok_or("meta section outside the file")?;
        let mut checked = bytes[..HEADER_LEN - 8].to_vec();
        checked.extend_from_slice(meta);
        if hash64(&checked) != u64_at(&bytes, HEADER_LEN - 8) {
            return Err("header checksum");
        }
        if image_count == 0 || image_count > MAX_IMAGES || window_count > MAX_WINDOWS {
            return Err("counts out of range");
        }
        let mut cursor = Cursor { bytes: meta, at: 0 };
        let mut parse = || -> Option<(Vec<ImageIdentity>, Vec<ProfileWindow>)> {
            let mut images = Vec::with_capacity(image_count);
            for _ in 0..image_count {
                let hash = cursor.u64()?;
                let bias = cursor.u64()?;
                let entry = cursor.u64()?;
                let map_start = cursor.u64()?;
                let map_end = cursor.u64()?;
                let name_len = cursor.u32()? as usize;
                let path_len = cursor.u32()? as usize;
                let name = String::from_utf8_lossy(cursor.take(name_len)?).into_owned();
                let path = String::from_utf8_lossy(cursor.take(path_len)?).into_owned();
                images.push(ImageIdentity {
                    hash,
                    bias,
                    entry,
                    map_start,
                    map_end,
                    name,
                    path: (!path.is_empty()).then_some(path),
                });
            }
            let mut windows = Vec::with_capacity(window_count);
            for _ in 0..window_count {
                let heads = cursor.u32()? as usize;
                let entries = cursor.u32()? as usize;
                if heads > MAX_WINDOW_ENTRIES || entries > MAX_WINDOW_ENTRIES {
                    return None;
                }
                let mut window = ProfileWindow::default();
                for _ in 0..heads {
                    window.heads.push(cursor.u64()?);
                }
                for _ in 0..entries {
                    window
                        .entries
                        .push((cursor.u64()?, cursor.u64()?, cursor.u32()?));
                }
                windows.push(window);
            }
            Some((images, windows))
        };
        let (images, windows) = parse().ok_or("meta section")?;
        if images
            .iter()
            .any(|image| image.hash == 0 || image.map_start >= image.map_end)
        {
            return Err("unidentified image");
        }
        Ok(CacheFile {
            target: Target {
                cache_base: u64_at(&bytes, 16),
                cache_capacity: u64_at(&bytes, 24),
                config: u64_at(&bytes, 32),
                persona: u64_at(&bytes, 40),
            },
            blocks,
            layout_end,
            images,
            windows,
            bytes,
        })
    }

    /// Open and validate the file at `path`. `None` is every kind of miss.
    ///
    /// A cache file is executable content: one that another user owns or could have written
    /// is ignored. A file that fails validation is deleted so the next save replaces it.
    fn open(options: &Options, path: &Path) -> Option<CacheFile> {
        let file = std::fs::File::open(path).ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file()
            || Some(meta.uid()) != effective_uid()
            || meta.mode() & 0o022 != 0
            || meta.len() > options.max_file
        {
            note(format_args!(
                "{}: ignored (owner, mode or size)",
                path.display()
            ));
            return None;
        }
        // "Recently used" for the size cap; one metadata write a day at most.
        if meta
            .modified()
            .ok()
            .and_then(|modified| modified.elapsed().ok())
            .is_some_and(|age| age > Duration::from_secs(86_400))
        {
            let _ = file.set_modified(SystemTime::now());
        }
        drop(file);
        let bytes = rox_linux_user::FileBytes::read(path).ok()?;
        match CacheFile::parse(bytes) {
            Ok(file) => Some(file),
            Err(why) => {
                note(format_args!("{}: {why}; removed", path.display()));
                let _ = std::fs::remove_file(path);
                None
            }
        }
    }

    /// The index entry at `slot`: `(guest pc, record offset)`.
    fn index(&self, slot: usize) -> (u64, u64) {
        let at = HEADER_LEN + slot * INDEX_ENTRY;
        (u64_at(&self.bytes, at), u64_at(&self.bytes, at + 8))
    }

    /// The record at file offset `at`, when it is whole and its checksum holds.
    fn record_at(&self, at: u64) -> Option<Record<'_>> {
        let at = usize::try_from(at).ok()?;
        let head = self.bytes.get(at..at.checked_add(RECORD_HEAD)?)?;
        let len = u32_at(head, 8) as usize;
        if len < RECORD_HEAD {
            return None;
        }
        let bytes = self.bytes.get(at..at.checked_add(len)?)?;
        (hash64(&bytes[8..]) == u64_at(bytes, 0)).then_some(Record { bytes })
    }

    /// The record of the block at guest `pc`.
    fn record(&self, pc: u64) -> Option<Record<'_>> {
        let (mut low, mut high) = (0usize, self.blocks);
        while low < high {
            let middle = low + (high - low) / 2;
            let (found, at) = self.index(middle);
            match found.cmp(&pc) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => {
                    return self.record_at(at).filter(|record| record.guest_pc() == pc);
                }
            }
        }
        None
    }

    /// Whether the index names a block at `pc` (the record itself is not looked at).
    fn has(&self, pc: u64) -> bool {
        let (mut low, mut high) = (0usize, self.blocks);
        while low < high {
            let middle = low + (high - low) / 2;
            match self.index(middle).0.cmp(&pc) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return true,
            }
        }
        false
    }
}

/// Write `bytes` to `path` atomically: a temporary file in the same directory, then a rename.
fn write_file(options: &Options, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    if !options.dir.is_dir() {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&options.dir)?;
    }
    let existed = path.exists();
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temp = options.dir.join(format!(
        "{name}.tmp.{}.{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)?;
        file.write_all(bytes)?;
        drop(file);
        std::fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
        return result;
    }
    // The directory only grows through new files; an occasional pass also catches growth
    // of existing ones.
    if !existed || std::process::id().is_multiple_of(32) {
        prune(options);
    }
    Ok(())
}

/// Enforce the directory's size cap: delete the least recently used cache files until the
/// total is below three quarters of the cap, and temporary files a writer left behind.
fn prune(options: &Options) {
    let Ok(entries) = std::fs::read_dir(&options.dir) else {
        return;
    };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        if name.contains(".tmp.") {
            if modified
                .elapsed()
                .is_ok_and(|age| age > Duration::from_secs(3600))
            {
                let _ = std::fs::remove_file(entry.path());
            }
            continue;
        }
        if !name.ends_with(SUFFIX) {
            continue;
        }
        total += meta.len();
        files.push((modified, meta.len(), entry.path()));
    }
    if total <= options.max_total {
        return;
    }
    files.sort();
    let goal = options.max_total / 4 * 3;
    for (_, size, path) in files {
        if total <= goal {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= size;
        }
    }
}

/// The transparent cache's view of one translator generation: one configuration over one
/// empty code cache, from a discard (or the process start) to the next.
pub(crate) struct Generation {
    /// The cache is not used by this run at all (a debugger, `rox aot`, a debug knob).
    pub(crate) off: bool,
    /// Nothing was translated yet in this generation, so its file can still be opened.
    pending_open: bool,
    /// The generation's file, once opened: blocks are replayed from it on demand, by the
    /// dispatcher and by the translator's eager callee translation ([FileSource]).
    file: Option<Arc<CacheFile>>,
    /// Blocks replayed from the file so far.
    loaded: usize,
    /// Blocks in the translator when a save was last considered: a later one needs more.
    considered: usize,
    /// The process the generation belongs to: a fork child gives it up before it translates.
    pid: u32,
    /// The live image list ([crate::images::ImageTracker::shared]).
    images: Option<SharedImages>,
    /// Every tier-up window this generation knows: the file's and its own. Saved again.
    profile: Vec<ProfileWindow>,
    /// The file's windows that were not replayed yet ([T1Jit::xcache_replay]).
    replay: Vec<ProfileWindow>,
    /// The region entry PCs of `replay`: a dispatcher miss at one of them replays its window.
    heads: HashSet<u64>,
}

impl Generation {
    /// A generation of a run that does not use the cache.
    pub(crate) fn disabled() -> Generation {
        Generation {
            off: true,
            pending_open: false,
            file: None,
            loaded: 0,
            considered: 0,
            pid: 0,
            images: None,
            profile: Vec::new(),
            replay: Vec::new(),
            heads: HashSet::new(),
        }
    }

    /// The first generation of a run that uses the cache, over `images`.
    pub(crate) fn new(images: SharedImages) -> Generation {
        Generation {
            off: !enabled(),
            pending_open: enabled(),
            pid: std::process::id(),
            images: Some(images),
            ..Generation::disabled()
        }
    }

    /// The code cache was emptied: the next dispatcher miss may open the file again.
    pub(crate) fn restart(&mut self) {
        self.pending_open = !self.off;
        self.file = None;
        self.loaded = 0;
        self.considered = 0;
        self.pid = std::process::id();
        self.profile.clear();
        self.replay.clear();
        self.heads.clear();
    }

    /// The code cache was emptied because it was full: this generation runs without a file.
    pub(crate) fn restart_without_file(&mut self) {
        self.restart();
        self.pending_open = false;
    }

    /// Whether any generation of this run can use the cache (the parallel runtime's
    /// lock-free hint; a generation without a file turns it off).
    pub(crate) fn usable_in_run(&self) -> bool {
        !self.off
    }

    /// Whether a dispatcher miss should ask the cache ([T1Jit::xcache_fetch]).
    #[inline]
    pub(crate) fn active(&self) -> bool {
        self.pending_open || self.file.is_some()
    }

    /// Whether a recorded window waits for a dispatcher miss at `pc`.
    #[inline]
    pub(crate) fn has_head(&self, pc: u64) -> bool {
        !self.heads.is_empty() && self.heads.contains(&pc)
    }

    /// A tier-up window of this process produced the regions at `heads`: keep what it was
    /// decided from, for the processes that load this generation's file.
    pub(crate) fn record_window(
        &mut self,
        heads: &[u64],
        counts: &[(u64, u64)],
        extents: &HashMap<u64, u32>,
    ) {
        let known: HashSet<u64> = self
            .profile
            .iter()
            .flat_map(|window| window.heads.iter().copied())
            .collect();
        if heads.iter().all(|head| known.contains(head)) || self.profile.len() >= MAX_WINDOWS {
            return;
        }
        self.profile.push(ProfileWindow {
            heads: heads.to_vec(),
            entries: counts
                .iter()
                .take(MAX_WINDOW_ENTRIES)
                .map(|&(pc, count)| (pc, count, extents.get(&pc).copied().unwrap_or(0)))
                .collect(),
        });
    }

    /// The identified live images, main executable first; `None` when the main executable
    /// has no identity or the list describes a program an `execve` replaced (the cache is
    /// not used then).
    fn identified(&self) -> Option<Vec<ImageIdentity>> {
        let images = self.images.as_ref()?;
        let images = images.lock().unwrap_or_else(|e| e.into_inner());
        let images = images.current()?;
        let main = images.first().filter(|main| main.hash != 0)?;
        let mut identified = vec![main.clone()];
        identified.extend(
            images
                .iter()
                .skip(1)
                .filter(|image| image.hash != 0)
                .cloned(),
        );
        Some(identified)
    }

    /// Whether the live image that contains `pc` is exactly `recorded`.
    fn image_is_live(&self, recorded: &ImageIdentity, pc: u64) -> bool {
        self.images
            .as_ref()
            .is_some_and(|images| image_is_live(images, recorded, pc))
    }
}

/// Whether the live image of `images` that contains `pc` is exactly `recorded`.
fn image_is_live(images: &SharedImages, recorded: &ImageIdentity, pc: u64) -> bool {
    let images = images.lock().unwrap_or_else(|e| e.into_inner());
    images.current().is_some_and(|images| {
        rox_aot::image_of_pc(images, pc)
            .is_some_and(|index| images[index].hash != 0 && images[index].same_layout(recorded))
    })
}

/// A generation's file as the translator's [rox_t1::BlockSource]: call pairing replays a
/// recorded callee instead of translating it. The translator checks the guest words and the
/// recorded offset; this checks that the block's image is the live one.
struct FileSource {
    file: Arc<CacheFile>,
    images: SharedImages,
}

impl rox_t1::BlockSource for FileSource {
    fn block(&mut self, pc: u64) -> Option<CachedBlock> {
        let record = self.file.record(pc).filter(|record| !record.is_region())?;
        let image = self.file.images.get(usize::from(record.image()))?;
        let end = pc.wrapping_add(u64::from(record.guest_bytes()));
        if !image.covers(pc, end) || !image_is_live(&self.images, image, pc) {
            return None;
        }
        record.block()
    }
}

/// [rox_t1::guest_words_hash] over the words of every range, in order: what a call-inlining
/// region's record pins.
fn ranges_words_hash(mem: &HostSpace, ranges: &[(u64, u64)]) -> Option<u64> {
    let mut words = Vec::new();
    for &(start, end) in ranges {
        let count = u32::try_from(end.checked_sub(start)? / 4).ok()?;
        words.extend(read_guest_words(mem, start, count)?);
    }
    Some(rox_t1::guest_words_hash(words))
}

/// Whether two images claim overlapping guest addresses without being the same image.
fn clashes(a: &ImageIdentity, b: &ImageIdentity) -> bool {
    !a.same_layout(b) && a.map_start < b.map_end && b.map_start < a.map_end
}

impl T1Jit {
    /// Whether this translator's configuration and persona can use the transparent cache.
    fn xcache_usable(&self) -> bool {
        let config = self.t1.config();
        !self.xcache.off
            && self.xcache.pid == std::process::id()
            // Blocks are specialised on the vector length and the streaming mode, which a
            // file does not record.
            && !self.persona.sve
            && !self.persona.sme
            // Conditional caller-flag exits depend on a bit only translation sets.
            && !config.caller_flags
            && !config.call_site_flags
            && !config.single_step
    }

    /// What this translator's code is generated for.
    fn xcache_target(&self) -> Target {
        Target {
            cache_base: self.cache.rx_addr(),
            cache_capacity: self.cache.capacity() as u64,
            // The translator's knobs, and the build: two rox builds with the same
            // CODEGEN_VERSION may still generate different code (or lay out CpuState
            // differently), so neither may load the other's translations.
            config: fnv_words(&[self.t1.config_fingerprint(), build_fingerprint()]),
            persona: rox_aot::persona_hash(&self.persona),
        }
    }

    /// The cooperative dispatcher has no block for `pc`: replay the recorded tier-up window
    /// whose region starts there, or the block itself. Returns whether a replayed window
    /// filled the code cache, which was then flushed (everything starts over).
    pub(crate) fn xcache_lookup(&mut self, pc: u64, mem: &HostSpace, stats: &mut JitStats) -> bool {
        if self.xcache.has_head(pc) {
            self.xcache_replay(pc, mem, stats);
            if self
                .tier
                .as_mut()
                .is_some_and(|tier| std::mem::take(&mut tier.cache_full))
            {
                self.flush_code_cache();
                return true;
            }
        }
        if !self.blocks.contains_key(&pc) {
            self.xcache_fetch(pc, mem, stats);
        }
        false
    }

    /// The dispatcher has no block for `pc`: replay it from the generation's file, if the
    /// file has it. Returns whether `pc` has a block now.
    ///
    /// The first call of a generation opens the file, which must happen before anything is
    /// translated (the file's blocks keep their recorded cache offsets, so its layout is
    /// reserved in the still empty cache). A block is replayed only when the image it was
    /// translated from is mapped at the recorded place, its guest words are the recorded
    /// ones, its pages are not writable and a callee whose entry it embeds was replayed too.
    #[cold]
    pub(crate) fn xcache_fetch(&mut self, pc: u64, mem: &HostSpace, stats: &mut JitStats) -> bool {
        if self.xcache.pending_open {
            self.xcache.pending_open = false;
            self.xcache_open();
        }
        self.xcache.file.is_some() && self.xcache_publish(pc, mem, stats, 0)
    }

    /// Open this generation's file and reserve its layout.
    fn xcache_open(&mut self) {
        let Some(options) = options() else {
            return;
        };
        if !self.xcache_usable()
            || self.cache.used() != 0
            || self.t1.guest_blocks().next().is_some()
            || !self.pending.is_empty()
        {
            return;
        }
        let Some(live) = self.xcache.identified() else {
            return;
        };
        let target = self.xcache_target();
        let path = file_path(options, &live[0], &self.persona, &target);
        let Some(file) = CacheFile::open(options, &path) else {
            return;
        };
        if file.target != target || !file.images[0].same_layout(&live[0]) {
            note(format_args!("{}: for another target", path.display()));
            return;
        }
        // A layout that has crept over half the cache (holes are never reused) starts over.
        if file.layout_end > target.cache_capacity / 2 {
            note(format_args!(
                "{}: layout too large; removed",
                path.display()
            ));
            let _ = std::fs::remove_file(&path);
            return;
        }
        if let Err(error) = self
            .t1
            .reserve_cached_layout(&mut self.cache, file.layout_end)
        {
            note(format_args!("{}: reserve: {error}", path.display()));
            return;
        }
        note(format_args!(
            "pid {} opened {} ({} block(s), {} image(s), {} window(s))",
            std::process::id(),
            path.display(),
            file.blocks,
            file.images.len(),
            file.windows.len()
        ));
        self.xcache.heads = file
            .windows
            .iter()
            .flat_map(|window| window.heads.iter().copied())
            .collect();
        self.xcache.replay = file.windows.clone();
        self.xcache.profile = file.windows.clone();
        let file = Arc::new(file);
        if let Some(images) = self.xcache.images.clone() {
            self.t1.set_block_source(Some(Box::new(FileSource {
                file: Arc::clone(&file),
                images,
            })));
        }
        self.xcache.file = Some(file);
    }

    /// Replay the file's block at `pc` (and, first, the callee it embeds).
    fn xcache_publish(
        &mut self,
        pc: u64,
        mem: &HostSpace,
        stats: &mut JitStats,
        depth: u32,
    ) -> bool {
        let Some(file) = self.xcache.file.as_ref() else {
            return false;
        };
        // The translator may have a block the dispatcher has not asked for yet (an eagerly
        // translated callee).
        if self.t1.body_entry(&self.cache, pc).is_some() {
            return false;
        }
        let Some(record) = file.record(pc) else {
            return false;
        };
        let Some(image) = file.images.get(usize::from(record.image())) else {
            return false;
        };
        let end = pc.wrapping_add(u64::from(record.guest_bytes()));
        if !image.covers(pc, end) || !self.xcache.image_is_live(image, pc) {
            return false;
        }
        let writable = |addr: u64| {
            mem.page_perms(addr)
                .is_none_or(|perms| perms.contains(Perms::WRITE))
        };
        if writable(pc) || writable(end.wrapping_sub(4)) {
            return false;
        }
        // A call-inlining region was translated from all of its ranges.
        let region = record.region();
        if record.is_region() != region.is_some() {
            return false;
        }
        let hash = match &region {
            Some((ranges, _)) => {
                if ranges.iter().any(|&(start, end)| {
                    start >= end
                        || !image.covers(start, end)
                        || writable(start)
                        || writable(end - 4)
                }) {
                    return false;
                }
                ranges_words_hash(mem, ranges)
            }
            None => {
                read_guest_words(mem, pc, record.guest_bytes() / 4).map(rox_t1::guest_words_hash)
            }
        };
        if hash != Some(record.guest_words()) {
            return false;
        }
        let Some(block) = record.block() else {
            return false;
        };
        // Every callee whose entry the code embeds replays first, at its recorded offset.
        let embedded = region
            .as_ref()
            .map_or(&[][..], |(_, calls)| calls.as_slice());
        for &callee in block.call_target.iter().chain(embedded) {
            if !self.t1.is_replayed(callee)
                && (depth >= 8 || !self.xcache_publish(callee, mem, stats, depth + 1))
            {
                return false;
            }
        }
        let published = match region {
            Some((ranges, calls)) => self.t1.publish_cached_region(
                &mut self.cache,
                &rox_t1::CachedRegion {
                    block,
                    ranges,
                    calls,
                },
            ),
            None => self.t1.publish_cached_block(&mut self.cache, &block, true),
        };
        match published {
            Ok(handle) => {
                self.guard.watch(&handle, mem);
                self.blocks.insert(pc, handle);
                self.published.insert(pc);
                self.xcache.loaded += 1;
                stats.aot_loaded += 1;
                true
            }
            Err(error) => {
                note(format_args!("block {pc:#x} not replayed: {error}"));
                false
            }
        }
    }

    /// The guest extents of the blocks a tier-up window counted, taken before the window's
    /// regions displace them; `None` when the window need not be recorded.
    pub(crate) fn xcache_window_extents(&self, counts: &[(u64, u64)]) -> Option<HashMap<u64, u32>> {
        if !enabled() || !self.xcache_usable() {
            return None;
        }
        let counted: HashSet<u64> = counts
            .iter()
            .take(MAX_WINDOW_ENTRIES)
            .map(|&(pc, _)| pc)
            .collect();
        Some(
            self.t1
                .guest_blocks()
                .filter(|(pc, _)| counted.contains(pc))
                .collect(),
        )
    }

    /// Replay the recorded tier-up window that produced a region at `pc`: decide its regions
    /// again, from the recorded counts and the live guest code, and publish them. The
    /// dispatcher calls this when it has no block for `pc` ([Generation::has_head]).
    #[cold]
    pub(crate) fn xcache_replay(&mut self, pc: u64, mem: &HostSpace, stats: &mut JitStats) {
        let Some(index) = self
            .xcache
            .replay
            .iter()
            .position(|window| window.heads.contains(&pc))
        else {
            self.xcache.heads.remove(&pc);
            return;
        };
        let window = self.xcache.replay.remove(index);
        self.xcache.heads = self
            .xcache
            .replay
            .iter()
            .flat_map(|window| window.heads.iter().copied())
            .collect();
        if self.unchained || self.tier.is_none() {
            return;
        }
        let started = std::time::Instant::now();
        // The tier-up looks at the translated blocks around a head (which callees a region
        // may call, how far a superblock runs): bring the window's blocks in first.
        // The hottest ones are enough: a loop's callees are at least as hot as the loop.
        for &(block, _, _) in window.entries.iter().take(REPLAY_BLOCKS) {
            if !self.blocks.contains_key(&block) && !window.heads.contains(&block) {
                self.xcache_publish(block, mem, stats, 0);
            }
        }
        let counts: Vec<(u64, u64)> = window
            .entries
            .iter()
            .map(|&(pc, count, _)| (pc, count))
            .collect();
        let recorded: Vec<(u64, u32)> = window
            .entries
            .iter()
            .filter(|&&(_, _, bytes)| bytes != 0)
            .map(|&(pc, _, bytes)| (pc, bytes))
            .collect();
        let Some(tier) = self.tier.as_mut() else {
            return;
        };
        let published = tier.promote_recorded(
            &mut self.t1,
            &mut self.cache,
            mem,
            self.persona,
            &counts,
            &recorded,
        );
        let regions = published.len();
        for region in published {
            for pc in &region.unlinked {
                self.blocks.remove(pc);
                self.guard.unwatch(*pc);
            }
            let block = region.block;
            self.blocks.insert(block.guest_pc, block);
            self.guard.watch_region(&block, &region.ranges, mem);
        }
        self.guard.sync_fresh(&mut self.t1, mem);
        stats.tier_ns += started.elapsed().as_nanos() as u64;
        note(format_args!(
            "pid {} replayed a window at {pc:#x}: {regions} of {} region(s) in {:.1} ms",
            std::process::id(),
            window.heads.len(),
            started.elapsed().as_secs_f64() * 1e3
        ));
    }

    /// Save this generation's blocks when it translated enough new ones.
    ///
    /// Called at a point where the block set is still and guest memory is the memory the
    /// blocks were translated from: the process's end, before an `execve` replaces the image,
    /// and before a configuration change drops the code. The new file is this generation's
    /// live blocks plus every block of the old file it did not replay.
    pub(crate) fn xcache_save(&mut self, mem: &HostSpace) {
        let Some(options) = options() else {
            return;
        };
        if !self.xcache_usable() {
            return;
        }
        let old_blocks = self.xcache.file.as_ref().map_or(0, |file| file.blocks);
        let enough =
            |fresh: usize| fresh >= MIN_NEW_BLOCKS && fresh >= old_blocks / NEW_BLOCK_RATIO;
        let total = self.t1.guest_blocks().count();
        // Replayed blocks are not new: the dispatcher's and the translator's eager ones.
        let loaded = self.xcache.loaded + self.t1.stats().source_replays as usize;
        note(format_args!(
            "pid {} holds {total} block(s), {loaded} replayed",
            std::process::id()
        ));
        if !enough(total.saturating_sub(loaded.max(self.xcache.considered))) {
            return;
        }
        // Whatever happens below, the same blocks are not considered again.
        self.xcache.considered = total;
        let Some(live) = self.xcache.identified() else {
            return;
        };
        let started = std::time::Instant::now();
        let image = match self.t1.cache_image(&self.cache) {
            Ok(image) => image,
            Err(error) => {
                note(format_args!("not saved: {error}"));
                return;
            }
        };
        // The image table: the old file's (its records name images by index), then the
        // live images it does not have.
        let old = self.xcache.file.as_ref();
        let mut images: Vec<ImageIdentity> = old.map_or_else(Vec::new, |file| file.images.clone());
        if images.is_empty() {
            images.push(live[0].clone());
        }
        for image in &live {
            if !images.iter().any(|known| known.same_layout(image)) {
                images.push(image.clone());
            }
        }
        if images.len() > MAX_IMAGES {
            note(format_args!("not saved: too many images"));
            return;
        }
        // Tier-up regions are not saved; the windows they were decided from are (`profile`). A
        // region's entry PC must stay without a block, so the next process's first visit
        // reaches the dispatcher and replays the window.
        let heads: HashSet<u64> = self
            .xcache
            .profile
            .iter()
            .flat_map(|window| window.heads.iter().copied())
            .collect();
        let mut writable: HashMap<u64, bool> = HashMap::new();
        let mut page_writable = |addr: u64| {
            *writable.entry(addr & !0xfff).or_insert_with(|| {
                mem.page_perms(addr)
                    .is_none_or(|perms| perms.contains(Perms::WRITE))
            })
        };
        // The call-inlining regions, each pinned by the words of all its ranges.
        let mut regions = match self.t1.cached_inline_regions(&self.cache) {
            Ok(regions) => regions,
            Err(error) => {
                note(format_args!("not saved: {error}"));
                return;
            }
        };
        regions.retain_mut(|region| {
            ranges_words_hash(mem, &region.ranges).is_some_and(|hash| {
                region.block.guest_words = hash;
                true
            })
        });
        let region_of: HashMap<u64, &rox_t1::CachedRegion> = regions
            .iter()
            .map(|region| (region.block.guest_pc, region))
            .collect();
        // This generation's blocks: only code of an identified, mapped file, on pages the
        // guest cannot write.
        let mut blocks: HashMap<u64, (&CachedBlock, u16)> = HashMap::new();
        for block in image
            .blocks
            .iter()
            .chain(regions.iter().map(|region| &region.block))
        {
            let start = block.guest_pc;
            let end = start + u64::from(block.guest_bytes);
            let Some(identity) = rox_aot::image_of_pc(&live, start).map(|index| &live[index])
            else {
                continue;
            };
            let ranges = region_of
                .get(&start)
                .map_or(&[][..], |region| region.ranges.as_slice());
            if !identity.covers(start, end)
                || heads.contains(&start)
                || page_writable(start)
                || page_writable(end - 4)
                || ranges.iter().any(|&(from, to)| {
                    !identity.covers(from, to) || page_writable(from) || page_writable(to - 4)
                })
            {
                continue;
            }
            let Some(index) = images.iter().position(|known| known.same_layout(identity)) else {
                continue;
            };
            blocks.insert(start, (block, index as u16));
        }
        // The old file's other blocks, unless a different image now lives where theirs was.
        let stale: Vec<bool> = images
            .iter()
            .map(|image| live.iter().any(|mapped| clashes(image, mapped)))
            .collect();
        let mut carried: HashMap<u64, Record<'_>> = HashMap::new();
        if let Some(file) = old {
            for slot in 0..file.blocks {
                let (pc, at) = file.index(slot);
                if blocks.contains_key(&pc) || heads.contains(&pc) {
                    continue;
                }
                let Some(record) = file.record_at(at).filter(|record| record.guest_pc() == pc)
                else {
                    continue;
                };
                if stale
                    .get(usize::from(record.image()))
                    .is_none_or(|stale| *stale)
                {
                    continue;
                }
                carried.insert(pc, record);
            }
        }
        // A paired call embeds its callee's cache address (and a region the entries of the
        // callees it calls or inlines): a caller stays only with its callees, at the offsets
        // the caller was generated against.
        let carried_calls: HashMap<u64, Vec<u64>> = carried
            .iter()
            .filter(|(_, record)| record.is_region())
            .map(|(&pc, record)| (pc, record.region_calls()))
            .collect();
        loop {
            let dropped: Vec<u64> = blocks
                .iter()
                .filter(|(pc, (block, _))| {
                    let embedded = region_of
                        .get(*pc)
                        .map_or(&[][..], |region| region.calls.as_slice());
                    block
                        .call_target
                        .iter()
                        .chain(embedded)
                        .any(|callee| !blocks.contains_key(callee))
                })
                .map(|(pc, _)| *pc)
                .collect();
            let lost: Vec<u64> = carried
                .iter()
                .filter(|(pc, record)| {
                    let embedded = carried_calls.get(*pc).map_or(&[][..], Vec::as_slice);
                    record.call_target().iter().chain(embedded).any(|&callee| {
                        !carried.contains_key(&callee)
                            && !blocks.get(&callee).is_some_and(|(block, _)| {
                                old.and_then(|file| file.record(callee))
                                    .is_some_and(|recorded| recorded.offset() == block.offset)
                            })
                    })
                })
                .map(|(pc, _)| *pc)
                .collect();
            if dropped.is_empty() && lost.is_empty() {
                break;
            }
            for pc in dropped {
                blocks.remove(&pc);
            }
            for pc in lost {
                carried.remove(&pc);
            }
        }
        let fresh = blocks
            .keys()
            .filter(|pc| !old.is_some_and(|file| file.has(**pc)))
            .count();
        if !enough(fresh) {
            return;
        }
        let mut layout_end = 0u64;
        let mut records: Vec<(u64, std::borrow::Cow<'_, [u8]>)> =
            Vec::with_capacity(blocks.len() + carried.len());
        for (&pc, &(block, index)) in &blocks {
            layout_end = layout_end.max(block.end());
            let region = region_of.get(&pc).copied();
            records.push((pc, encode_record(block, index, region).into()));
        }
        for (&pc, record) in &carried {
            layout_end = layout_end.max(u64::from(record.offset()) + u64::from(record.code_len()));
            records.push((pc, record.bytes.into()));
        }
        let target = self.xcache_target();
        let bytes = encode_file(
            target,
            &images,
            &self.xcache.profile,
            layout_end,
            &mut records,
        );
        if bytes.len() as u64 > options.max_file {
            note(format_args!(
                "not saved: {} bytes exceed the file cap",
                bytes.len()
            ));
            return;
        }
        let path = file_path(options, &live[0], &self.persona, &target);
        match write_file(options, &path, &bytes) {
            Ok(()) => note(format_args!(
                "pid {} saved {} block(s) ({fresh} new, {} carried, {} image(s), {} bytes) to {} in {:.1} ms",
                std::process::id(),
                records.len(),
                carried.len(),
                images.len(),
                bytes.len(),
                path.display(),
                started.elapsed().as_secs_f64() * 1e3
            )),
            Err(error) => note(format_args!("{}: not saved: {error}", path.display())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_file_has_no_stat_identity_and_an_old_one_a_stable_one() {
        let dir = std::env::temp_dir().join(format!("rox-xcache-stat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("image");
        std::fs::write(&path, b"contents").unwrap();
        assert_eq!(stat_identity(&path), 0, "a file written just now is racy");
        assert_eq!(stat_identity(&dir), 0, "a directory is not an image");
        assert_eq!(stat_identity(&dir.join("missing")), 0);
        let old = SystemTime::now() - Duration::from_secs(3600);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(old).unwrap();
        drop(file);
        // The ctime of the `utimensat` is still fresh.
        assert_eq!(stat_identity(&path), 0);
        std::thread::sleep(RACY_WINDOW + Duration::from_millis(100));
        let first = stat_identity(&path);
        assert_ne!(first, 0);
        assert_eq!(first, stat_identity(&path));
        std::fs::write(&path, b"other contents").unwrap();
        std::thread::sleep(RACY_WINDOW + Duration::from_millis(100));
        assert_ne!(
            stat_identity(&path),
            first,
            "a rewrite changes the identity"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_size_cap_removes_the_least_recently_used_files() {
        let dir = std::env::temp_dir().join(format!("rox-xcache-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let options = Options {
            dir: dir.clone(),
            verbose: false,
            max_file: 1 << 20,
            max_total: 4000,
        };
        let now = SystemTime::now();
        for index in 0..8u64 {
            let path = dir.join(format!("{index:016x}-0{SUFFIX}"));
            std::fs::write(&path, vec![0u8; 1000]).unwrap();
            let file = std::fs::File::options().write(true).open(&path).unwrap();
            file.set_modified(now - Duration::from_secs(1000 - index * 100))
                .unwrap();
        }
        let stale = dir.join(format!("x{SUFFIX}.tmp.1.0"));
        std::fs::write(&stale, b"torn").unwrap();
        let file = std::fs::File::options().write(true).open(&stale).unwrap();
        file.set_modified(now - Duration::from_secs(7200)).unwrap();
        drop(file);
        std::fs::write(dir.join("unrelated"), b"keep").unwrap();
        prune(&options);
        let mut left: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        // 8000 bytes against a 4000 cap: down to 3000, the three most recently used.
        assert_eq!(
            left,
            [
                format!("{:016x}-0{SUFFIX}", 5),
                format!("{:016x}-0{SUFFIX}", 6),
                format!("{:016x}-0{SUFFIX}", 7),
                "unrelated".to_string(),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn sample_block(guest_pc: u64, offset: u32, call_target: Option<u64>) -> CachedBlock {
        CachedBlock {
            guest_pc,
            guest_bytes: 12,
            offset,
            code_len: 21,
            body_offset: 5,
            kind: rox_t1::BlockKind::from_u8(0).unwrap(),
            guest_words: 0x1234_5678_9abc_def0 ^ guest_pc,
            call_target,
            sites: vec![rox_t1::ChainPatch {
                target_pc: guest_pc + 12,
                offset: 8 | rox_t1::ChainPatch::POLL,
            }],
            fault_sites: vec![rox_t1::FaultSite {
                site: 6,
                resume: offset + 16,
                guest_pc: guest_pc + 4,
            }],
            code: (0..21u8).map(|byte| byte ^ guest_pc as u8).collect(),
        }
    }

    fn sample_image(hash: u64, start: u64) -> ImageIdentity {
        ImageIdentity {
            hash,
            bias: start,
            entry: start + 0x40,
            map_start: start,
            map_end: start + 0x10000,
            name: format!("image-{hash}"),
            path: (hash != 1).then(|| format!("/lib/image-{hash}.so")),
        }
    }

    /// Write `bytes` to a scratch file and parse it the way a load does.
    fn parse(bytes: &[u8], label: &str) -> Result<CacheFile, &'static str> {
        let path =
            std::env::temp_dir().join(format!("rox-xcache-format-{}-{label}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mapped = rox_linux_user::FileBytes::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        CacheFile::parse(mapped)
    }

    #[test]
    fn the_build_fingerprint_is_the_executables_gnu_build_id() {
        // The test binary is linked like rox: its build ID is the one in its file.
        let id = gnu_build_id().expect("the executable carries a GNU build ID");
        assert!(id.len() >= 8, "{id:?}");
        let file = std::fs::read("/proc/self/exe").expect("read the executable");
        let mut note = b"GNU\0".to_vec();
        note.extend_from_slice(id);
        assert!(
            file.windows(note.len()).any(|window| window == note),
            "the in-memory build ID is not the file's"
        );
        let words: Vec<u64> = id.iter().map(|&byte| u64::from(byte)).collect();
        assert_eq!(build_fingerprint(), fnv_words(&words));
    }

    #[test]
    fn a_region_record_keeps_its_ranges_and_callees_and_is_no_plain_block() {
        let target = Target {
            cache_base: 0x1_0000_0000,
            cache_capacity: 1 << 29,
            config: 0xc0ffee,
            persona: 0xbeef,
        };
        let images = [sample_image(1, 0x40_0000)];
        let region = rox_t1::CachedRegion {
            block: sample_block(0x40_0300, 4096, None),
            ranges: vec![(0x40_0300, 0x40_030c), (0x40_0800, 0x40_0820)],
            calls: vec![0x40_0800, 0x40_0900],
        };
        let plain = sample_block(0x40_0800, 4160, None);
        let mut records: Vec<(u64, std::borrow::Cow<'_, [u8]>)> = vec![
            (
                0x40_0300,
                encode_record(&region.block, 0, Some(&region)).into(),
            ),
            (0x40_0800, encode_record(&plain, 0, None).into()),
        ];
        let bytes = encode_file(target, &images, &[], 4160 + 21, &mut records);
        let file = parse(&bytes, "region").expect("a fresh file parses");
        let record = file.record(0x40_0300).expect("the region is indexed");
        assert!(record.is_region());
        assert_eq!(record.block().as_ref(), Some(&region.block));
        assert_eq!(
            record.region(),
            Some((region.ranges.clone(), region.calls.clone()))
        );
        assert_eq!(record.region_calls(), region.calls);
        let record = file.record(0x40_0800).expect("the block is indexed");
        assert!(!record.is_region());
        assert_eq!(record.region(), None);
        assert_eq!(record.block().as_ref(), Some(&plain));
        // The translator's eager replay takes plain blocks only: a region needs its ranges
        // registered and checked, which only the dispatcher's replay does.
        let live =
            crate::images::ImageTracker::new(vec![images[0].clone()], crate::images::Hashing::Off);
        let mut source = FileSource {
            file: Arc::new(file),
            images: live.shared(),
        };
        assert_eq!(
            rox_t1::BlockSource::block(&mut source, 0x40_0800).as_ref(),
            Some(&plain)
        );
        assert!(rox_t1::BlockSource::block(&mut source, 0x40_0300).is_none());
    }

    #[test]
    fn a_file_round_trips_and_every_kind_of_damage_is_a_miss() {
        let target = Target {
            cache_base: 0x1_0000_0000,
            cache_capacity: 1 << 29,
            config: 0xc0ffee,
            persona: 0xbeef,
        };
        let images = [sample_image(1, 0x40_0000), sample_image(2, 0x7f00_0000)];
        let windows = [ProfileWindow {
            heads: vec![0x40_0100],
            entries: vec![(0x40_0100, 900, 12), (0x40_0200, 30, 0)],
        }];
        let blocks = [
            (sample_block(0x40_0200, 4096, Some(0x7f00_0040)), 0u16),
            (sample_block(0x7f00_0040, 4160, None), 1),
            (sample_block(0x40_0010, 8192, None), 0),
        ];
        let mut records: Vec<(u64, std::borrow::Cow<'_, [u8]>)> = blocks
            .iter()
            .map(|(block, image)| (block.guest_pc, encode_record(block, *image, None).into()))
            .collect();
        let bytes = encode_file(target, &images, &windows, 8192 + 21, &mut records);

        let file = parse(&bytes, "good").expect("a fresh file parses");
        assert_eq!(file.target, target);
        assert_eq!(file.blocks, 3);
        assert_eq!(file.layout_end, 8192 + 21);
        assert_eq!(file.images, images);
        assert_eq!(file.windows, windows);
        for (block, image) in &blocks {
            assert!(file.has(block.guest_pc));
            let record = file.record(block.guest_pc).expect("an indexed block");
            assert_eq!(record.image(), *image);
            assert_eq!(record.block().as_ref(), Some(block));
        }
        for missing in [0, 0x40_0000, 0x40_0204, 0x7f00_0044, u64::MAX] {
            assert!(!file.has(missing));
            assert!(file.record(missing).is_none());
        }
        // The index is in guest PC order whatever order the records came in.
        let order: Vec<u64> = (0..3).map(|slot| file.index(slot).0).collect();
        assert_eq!(order, [0x40_0010, 0x40_0200, 0x7f00_0040]);

        // Header and meta damage: the file is refused whole.
        for (label, at) in [("magic", 0), ("version", 8), ("base", 16), ("count", 48)] {
            let mut damaged = bytes.clone();
            damaged[at] ^= 0x10;
            assert!(parse(&damaged, label).is_err(), "{label}");
        }
        let meta_at = HEADER_LEN + 3 * INDEX_ENTRY;
        let mut damaged = bytes.clone();
        damaged[meta_at + 3] ^= 0x01;
        assert!(parse(&damaged, "meta").is_err());
        assert!(parse(&bytes[..bytes.len() - 1], "short").is_err());
        assert!(parse(&bytes[..HEADER_LEN - 1], "header-only").is_err());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(parse(&longer, "long").is_err());

        // Record damage: that block is a miss, the others are not.
        let record_at = file.index(1).1 as usize;
        let mut damaged = bytes.clone();
        damaged[record_at + RECORD_HEAD + 3] ^= 0x80;
        let file = parse(&damaged, "record").expect("records are checked when used");
        assert!(file.record(0x40_0200).is_none());
        assert!(file.record(0x40_0010).is_some());
        // An index entry that names another block's record, or no record at all.
        let mut damaged = bytes.clone();
        let other = damaged[HEADER_LEN + 8..HEADER_LEN + 16].to_vec();
        damaged[HEADER_LEN + INDEX_ENTRY + 8..HEADER_LEN + 2 * INDEX_ENTRY].copy_from_slice(&other);
        damaged[HEADER_LEN + 2 * INDEX_ENTRY + 8..HEADER_LEN + 3 * INDEX_ENTRY]
            .copy_from_slice(&u64::MAX.to_le_bytes());
        let file = parse(&damaged, "index").expect("the index is searched in place");
        assert!(file.record(0x40_0010).is_some());
        assert!(file.record(0x40_0200).is_none(), "another block's record");
        assert!(
            file.record(0x7f00_0040).is_none(),
            "a record outside the file"
        );
    }
}
