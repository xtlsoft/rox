//! Persistent T1 code cache: file format, validation and the save/load driver.
//!
//! T1 translates a guest basic block at a time and its generated code is position independent
//! inside one code cache: every inter-block edge is a relative `jmp` or `call`, and the only
//! host address the code reads (the shadow dispatch table) arrives through the per-invocation
//! `CallFrame`, not through an immediate. If the cache is mapped at the same base and every
//! block is replayed at its original offset, the bytes need no relocation at all. This crate
//! captures that state, writes it to a versioned file, validates it on load and hands the image
//! to [`T1::import_cache`](rox_t1::T1::import_cache), which rebuilds the chain map and the
//! shadow-dispatch table. A cached run then executes without calling
//! [`T1::compile`](rox_t1::T1::compile); a cache miss (a guest PC absent from the image) falls
//! back to normal translation.
//!
//! # File layout (format version 4, little endian)
//!
//! ```text
//! offset  size  field
//!      0     8  magic "ROXAOTC\0"
//!      8     4  format version (4)
//!     12     4  architecture (1 = AArch64)
//!     16     8  cache executable-view base
//!     24     8  cache view capacity
//!     32     8  T1 config fingerprint
//!     40     8  persona fingerprint
//!     48     8  roster hash (FNV-1a over the payload)
//!     56     4  block record count
//!     60     4  dispatch record count
//!     64     8  payload length
//!     72     8  main image fingerprint (FNV-1a of the ELF file; 0 if unknown)
//!     80     8  main image load bias
//!     88     8  main image entry point (relocated)
//!     96     8  main image mapped span start
//!    104     8  main image mapped span end
//!    112     4  image table record count
//!    116     4  reserved
//!    120     8  reserved
//!    128    ...  payload
//! ```
//!
//! The payload is the image table, then the block table, then the dispatch table. Blocks are
//! sorted by cache offset ascending. The image table starts with the record count (again, so the
//! payload is self-describing) and then one record per image:
//!
//! ```text
//! u64 hash  u64 bias  u64 entry  u64 map_start  u64 map_end
//! u32 name_len  u32 path_len  name bytes  path bytes
//! ```
//!
//! Image 0 is the main executable and duplicates the header's identity; the decoder requires
//! both copies to agree. Each block record is:
//!
//! ```text
//! u64 guest_pc       u32 offset        u32 code_len
//! u32 guest_bytes    u32 body_offset   u64 guest_words
//! u8 kind            u8 reserved       u16 image_index
//! u32 site_count     u64 call_target   u32 fault_count
//! site_count * { u64 target_pc, u32 site_offset, u32 reserved }
//! fault_count * { u32 host_offset, u32 resume_cache_offset, u64 guest_pc }
//! code_len bytes of generated code
//! ```
//!
//! and each dispatch record is `{ u64 guest_pc, u32 body_entry_offset, u32 reserved }`.
//! `site_offset` names the four-byte displacement of a chainable `jmp rel32`, relative to the
//! block's first byte; `body_offset` names the chained entry after the root prologue;
//! `guest_words` is the FNV-1a hash of the guest instruction words the block was translated from
//! (see [`rox_t1::guest_words_hash`]); `image_index` names the image whose mapping contains the
//! block (or [`image::UNKNOWN_IMAGE`] for a block with no ELF identity); and `call_target` is the
//! guest PC of a paired-call callee (`u64::MAX` when the block has none), because a paired call
//! embeds the callee's code-cache entry address.
//!
//! Blocks need not be contiguous: a cache exported after an invalidation has holes where dropped
//! blocks used to be, and the importer replays each hole as a padding allocation so every
//! surviving block keeps its original offset (and therefore every relative edge in its bytes).
//!
//! # Helper-call blocks
//!
//! A block that contains an SVE/SME single-instruction helper call is persisted exactly like
//! any other block and needs no extra record or relocation. The helper template puts the guest
//! PC and the raw instruction word in immediates and reads the trampoline out of the
//! per-invocation `CallFrame`, so the bytes contain no host address that would have to be
//! rewritten on replay; `tests/helper_replay.rs` trains a mixed SVE+SME loop, reimports it and
//! checks that the warm run translates zero blocks. A replayed block whose helper needs guest
//! memory still has to run through `run_block_with_mem` (the CLI dispatcher does); through
//! plain `run_block` it reports `HelperFault` instead of dereferencing a null memory object.
//!
//! # Validation
//!
//! [`load_file`] checks the magic, version, architecture, payload length, the roster hash, the
//! recorded cache geometry, the guest identity (bias and span alignment), block geometry
//! (alignment, ordering, non-overlap, body entry inside the code, a nonzero guest word hash),
//! exit-site bounds, dispatch targets (must be the body entry of a recorded block), duplicate
//! guest PCs and trailing bytes. [`T1::import_cache`](rox_t1::T1::import_cache) repeats the
//! structural checks that the replay depends on and additionally requires a fresh cache at the
//! recorded base and capacity. A corrupt, truncated, stale or mismatched file is rejected before
//! any generated code is executed, and the caller can fall back to translation.
//!
//! The roster hash is an integrity check, not a signature. A cache file is executable content:
//! only load files produced by a trusted rox build from a trusted guest binary.
//!
//! # Image identity: every image, at its own bias
//!
//! T1 blocks are keyed by **absolute** guest PC, and the generated bytes embed absolute guest PCs
//! and link-register immediates, so a cache describes a set of images, each mapped at one bias.
//! The header records the main executable ([GuestIdentity]); the image table records every image
//! the run mapped: the ELF fingerprint, the loader's load bias, the relocated entry point, the
//! mapped span, and a display name/path. A dynamic program's table therefore names the main
//! executable, `ld-linux` and every shared library that contributed a block, and every block
//! names its image.
//!
//! Reusing an image across a **different bias** would be unsound rather than merely useless: the
//! recorded guest PCs would name different bytes in the new mapping (and the old PCs could even
//! still be inside the new image), so a hit could execute code generated from other instructions.
//! A mismatched bias is therefore a hard fallback, and the CLI additionally refuses the cache
//! when `ROX_PIE_BASE` names a base the loader did not use. rox's Linux loader maps every
//! `ET_DYN` main image at `DYN_BASE` (and `ET_EXEC` at zero), so a static PIE trained once is
//! reusable; a loader with ASLR or an explicit base simply misses the check.
//!
//! # Loading a dynamic program: eager and deferred images
//!
//! At load time only the main executable and the program interpreter are mapped: a dynamic
//! guest's libraries are mapped later, by the guest's own `ld-linux`. [`CacheFile::plan_load`]
//! therefore splits the file against a live image list. An image found live is validated eagerly
//! and imported; an image that is not mapped yet becomes a [`PendingImage`] whose blocks keep
//! their recorded offsets but are not published. When the dispatcher first enters that image's
//! span it calls [`PendingImage::validate`] (identity against the now-live mapping, then every
//! block's guest words) and publishes the surviving blocks at their original offsets.
//!
//! A deferred block's bytes are not written until then, so nothing may branch into them earlier.
//! Chain sites are unpatched by the importer when their target is absent, and a paired-call
//! caller whose callee is deferred is dropped (a paired call embeds the callee's entry address,
//! so a caller is only valid when the callee is replayed in the same batch). [`FilterReport`]
//! counts both kinds of drop.
//!
//! # Code identity: the guest word hash
//!
//! Every block also records the hash of the guest instruction words it was translated from, and
//! [`CacheFile::retain_matching_words`] compares all of them with live guest memory before an
//! import. A block whose words changed is dropped (with its dispatch entry) instead of executed,
//! which covers self-modifying code, JIT pages that now hold different code, a changed shared
//! library that happens to land on the same addresses, and a block whose page is not even mapped
//! yet. The surviving blocks leave holes, which the importer replays.
//!
//! # Invalidation
//!
//! A cached run can still rewrite its own code. The header and the word hashes only describe the
//! state at load time, so the T1 dispatcher invalidates at run time exactly as it does for a
//! freshly translated run: an `IC IVAU` drops the blocks overlapping the line, an `IC IALLU`
//! drops everything, and a guest store into a writable page that holds translated code is
//! detected word for word. A dump after such a run exports only the live blocks, with holes; see
//! [`rox_t1::T1::invalidate_range`] and docs/aot-cache.md for the full contract.
//!
//! # Known limits
//!
//! * **Writes executed by T1 code**: a store the templates execute into a writable code page is
//!   not trapped (there is no write protection), so it becomes visible at the guest's next
//!   `IC IVAU`/`IC IALLU`. AArch64 requires that flush before the new code runs.
//! * **Dynamic libraries**: the cache covers only blocks the training run executed. Every image
//!   is identified (hash, bias, entry, span) and every block's words are checked, so a changed
//!   library falls back for that image; a *different call graph* still produces misses
//!   (translation on demand), and a caller whose paired callee is in a still-deferred image is
//!   imported only after translation.
//! * **Lazy mapping**: a library mapped after the first instruction can only be validated when
//!   execution reaches it. If the guest never enters it, its blocks stay unpublished.
//! * **Un-identity-checked blocks**: a block outside every recorded image (a JIT page) has no ELF
//!   identity and is validated by its guest words only.
//! * **Layout**: a self-modifying run's dump has holes and is larger than the live code; the
//!   bytes of dropped blocks are not reclaimed.
//! * **Host variation**: generated bytes target x86-64 and the compile-time T1 configuration.
//!   The header records the config fingerprint and the persona; both must match.
//!
//! # Driver
//!
//! [`save_file`] exports a live [`T1`] and [`rox_cache::Cache`]; [`load_file`] parses a file;
//! [`CacheFile::check_compatible`] compares the header with the current translator, persona,
//! guest image and cache geometry, and [`CacheFile::import`] performs the import. The CLI wires this behind
//! `ROX_AOT_CACHE` (load) and `ROX_AOT_DUMP` (save), and `rox aot <elf>` is the trainer.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt;
use std::io;
use std::path::Path;

use rox_a64::Persona;
use rox_cache::{Cache, CacheError};
use rox_t1::{
    CacheImage, CachedBlock, DispatchEntry, T1, T1Error, TranslatedBlock, guest_words_hash,
};

mod format;
mod image;

pub use format::{
    ARCH_AARCH64, DecodedImage, FORMAT_VERSION, FileHeader, HEADER_LEN, MAGIC, NO_CALL_TARGET,
    decode_header, decode_image, encode_image, fnv1a, identity_of,
};
pub use image::{
    ElfImage, IdentityMatch, ImageIdentity, LoadSegment, UNKNOWN_IMAGE, image_of_pc, match_identity,
};

/// Who the guest image is and where the loader put it.
///
/// T1 blocks are keyed by absolute guest PC and their generated code embeds absolute guest PCs
/// and link-register immediates, so a cache only describes **one image at one load bias**. This
/// struct is the identity a cache records and a run checks before importing anything:
///
/// * `hash` is the FNV-1a of the main ELF file, the existing image fingerprint;
/// * `bias` is the load bias the loader chose for the main image (`0` for a static `ET_EXEC`,
///   the loader's `DYN_BASE` for a static `ET_DYN`/PIE, and whatever an explicit
///   `ROX_PIE_BASE` pins it to);
/// * `entry` is the relocated entry point, so a different image that happens to share a hash
///   cannot pass;
/// * `map_start`/`map_end` are the image's mapped span, recorded so a loader can cross-check the
///   geometry it computed with the one the cache was trained against.
///
/// A mismatch is a normal fallback (translate from scratch), never corruption: the loader can
/// legitimately pick a different bias, and the cache must then be ignored rather than executed
/// against the wrong addresses.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct GuestIdentity {
    /// FNV-1a hash of the main ELF file.
    pub hash: u64,
    /// Load bias of the main image.
    pub bias: u64,
    /// Relocated entry point of the main image.
    pub entry: u64,
    /// Lowest guest address of the main image.
    pub map_start: u64,
    /// One past the highest guest address of the main image.
    pub map_end: u64,
}

impl GuestIdentity {
    /// Whether the image covers `[start, end)`, i.e. every address is inside its mapping.
    pub fn covers(&self, start: u64, end: u64) -> bool {
        start >= self.map_start && end <= self.map_end
    }
}

/// Everything that can go wrong while saving, loading or importing a persistent cache.
#[derive(Debug)]
pub enum AotError {
    /// Reading or writing the file failed.
    Io(io::Error),
    /// The file does not start with [`MAGIC`].
    BadMagic,
    /// The file uses a format version this build does not understand.
    UnsupportedVersion(u32),
    /// The file was produced for a different guest architecture.
    WrongArch(u32),
    /// The payload ends in the middle of a record.
    Truncated(&'static str),
    /// A structural invariant of the format does not hold.
    Malformed(&'static str),
    /// The payload bytes do not match the recorded roster hash.
    RosterMismatch,
    /// The file was produced with a different [`T1Config`](rox_t1::T1Config).
    ConfigMismatch { file: u64, current: u64 },
    /// The file was produced with a different [`Persona`].
    PersonaMismatch { file: u64, current: u64 },
    /// The file was trained for a different guest image.
    GuestMismatch { file: u64, current: u64 },
    /// The file was trained with the guest loaded at a different bias.
    ///
    /// Generated code embeds absolute guest PCs, so a cache is only valid for the same image at
    /// the same bias; the caller falls back to translation.
    BiasMismatch { file: u64, current: u64 },
    /// The file was trained with a different entry point (a different image at the same bias).
    EntryMismatch { file: u64, current: u64 },
    /// The main image's mapped span differs from the one the cache recorded.
    MapMismatch {
        file_start: u64,
        file_end: u64,
        current_start: u64,
        current_end: u64,
    },
    /// One recorded image (not the main executable) does not match this run.
    ///
    /// This is a per-image fallback: the image's blocks are dropped and the run translates that
    /// image's code on demand, while blocks from images that did match stay usable.
    ImageMismatch { name: String, detail: String },
    /// The cache is not mapped at the base the file records.
    CacheBaseMismatch { file: u64, cache: u64 },
    /// The cache capacity differs from the one the file records.
    CacheCapacityMismatch { file: u64, cache: u64 },
    /// The translator rejected the image (or could not export one).
    T1(T1Error),
    /// The code cache failed while importing.
    Cache(CacheError),
}

impl fmt::Display for AotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AotError::Io(error) => write!(f, "persistent cache I/O: {error}"),
            AotError::BadMagic => f.write_str("not a rox persistent code cache (bad magic)"),
            AotError::UnsupportedVersion(version) => {
                write!(f, "unsupported persistent cache version {version}")
            }
            AotError::WrongArch(arch) => write!(f, "persistent cache is for architecture {arch}"),
            AotError::Truncated(what) => write!(f, "persistent cache is truncated in {what}"),
            AotError::Malformed(what) => write!(f, "malformed persistent cache: {what}"),
            AotError::RosterMismatch => {
                f.write_str("persistent cache content does not match its roster hash")
            }
            AotError::ConfigMismatch { file, current } => write!(
                f,
                "persistent cache was built with T1 config {file:#x}, this run uses {current:#x}"
            ),
            AotError::PersonaMismatch { file, current } => write!(
                f,
                "persistent cache was built with persona {file:#x}, this run uses {current:#x}"
            ),
            AotError::GuestMismatch { file, current } => write!(
                f,
                "persistent cache was built for guest image {file:#x}, this run has {current:#x}"
            ),
            AotError::BiasMismatch { file, current } => write!(
                f,
                "persistent cache was trained at guest bias {file:#x}, this run loaded it at {current:#x}"
            ),
            AotError::EntryMismatch { file, current } => write!(
                f,
                "persistent cache was trained with entry {file:#x}, this run starts at {current:#x}"
            ),
            AotError::ImageMismatch { name, detail } => {
                write!(f, "image {name} does not match this run: {detail}")
            }
            AotError::MapMismatch {
                file_start,
                file_end,
                current_start,
                current_end,
            } => write!(
                f,
                "persistent cache was trained for guest map [{file_start:#x}, {file_end:#x}), this run maps [{current_start:#x}, {current_end:#x})"
            ),
            AotError::CacheBaseMismatch { file, cache } => write!(
                f,
                "persistent cache needs code cache base {file:#x}, this run mapped {cache:#x}"
            ),
            AotError::CacheCapacityMismatch { file, cache } => write!(
                f,
                "persistent cache needs a {file}-byte code cache, this run has {cache} bytes"
            ),
            AotError::T1(error) => write!(f, "{error}"),
            AotError::Cache(error) => write!(f, "code cache: {error}"),
        }
    }
}

impl std::error::Error for AotError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AotError::Io(error) => Some(error),
            AotError::T1(error) => Some(error),
            AotError::Cache(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for AotError {
    fn from(error: io::Error) -> Self {
        AotError::Io(error)
    }
}

impl From<T1Error> for AotError {
    fn from(error: T1Error) -> Self {
        AotError::T1(error)
    }
}

impl From<CacheError> for AotError {
    fn from(error: CacheError) -> Self {
        AotError::Cache(error)
    }
}

/// Summary of one successful save.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SaveReport {
    /// Translated blocks written.
    pub blocks: usize,
    /// Populated dispatch slots written.
    pub dispatch_entries: usize,
    /// Generated code bytes written (excluding the format records).
    pub code_bytes: u64,
    /// Size of the complete file.
    pub file_bytes: u64,
    /// Cache executable-view base recorded in the header.
    pub cache_base: u64,
    /// Roster hash recorded in the header.
    pub roster_hash: u64,
    /// Guest identity recorded in the header.
    pub guest: GuestIdentity,
    /// Number of image records written.
    pub images: usize,
}

/// A parsed, structurally valid cache file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CacheFile {
    /// The decoded image, ready for [`T1::import_cache`].
    pub image: CacheImage,
    /// Cache view capacity recorded in the header.
    pub cache_capacity: u64,
    /// T1 configuration fingerprint recorded in the header.
    pub config_hash: u64,
    /// Persona fingerprint recorded in the header.
    pub persona_hash: u64,
    /// Guest image fingerprint recorded in the header.
    pub guest_hash: u64,
    /// Guest load bias, entry point and mapped span recorded in the header.
    pub guest: GuestIdentity,
    /// Payload hash recorded in the header (already verified by [`load_file`]).
    pub roster_hash: u64,
    /// The recorded image table, image 0 being the main executable.
    pub images: Vec<ImageIdentity>,
    /// Image index of every block, parallel to [`CacheFile::image`]`.`[`CacheImage::blocks`].
    pub block_images: Vec<u16>,
}

impl CacheFile {
    /// Check that this file can run under `t1` on `cache` for `persona`.
    ///
    /// This is the caller-side half of validation: the file is internally consistent already,
    /// and this check compares it with the translator, persona, guest image and mapping the
    /// caller actually has.
    /// A mismatch is a normal fallback condition (translate from scratch), not corruption.
    pub fn check_compatible(
        &self,
        t1: &T1,
        persona: Persona,
        guest: GuestIdentity,
        cache: &Cache,
    ) -> Result<(), AotError> {
        let current = t1.config_fingerprint();
        if self.config_hash != current {
            return Err(AotError::ConfigMismatch {
                file: self.config_hash,
                current,
            });
        }
        let persona = persona_hash(&persona);
        if self.persona_hash != persona {
            return Err(AotError::PersonaMismatch {
                file: self.persona_hash,
                current: persona,
            });
        }
        if self.guest_hash != guest.hash {
            return Err(AotError::GuestMismatch {
                file: self.guest_hash,
                current: guest.hash,
            });
        }
        // Same bytes, same loader decision: only then do absolute guest PCs mean the same thing.
        if self.guest.bias != guest.bias {
            return Err(AotError::BiasMismatch {
                file: self.guest.bias,
                current: guest.bias,
            });
        }
        if self.guest.entry != guest.entry {
            return Err(AotError::EntryMismatch {
                file: self.guest.entry,
                current: guest.entry,
            });
        }
        if self.guest.map_start != guest.map_start || self.guest.map_end != guest.map_end {
            return Err(AotError::MapMismatch {
                file_start: self.guest.map_start,
                file_end: self.guest.map_end,
                current_start: guest.map_start,
                current_end: guest.map_end,
            });
        }
        if self.image.cache_base != cache.rx_addr() {
            return Err(AotError::CacheBaseMismatch {
                file: self.image.cache_base,
                cache: cache.rx_addr(),
            });
        }
        if self.cache_capacity != cache.capacity() as u64 {
            return Err(AotError::CacheCapacityMismatch {
                file: self.cache_capacity,
                cache: cache.capacity() as u64,
            });
        }
        Ok(())
    }

    /// Import the image into `t1` and `cache` after [`CacheFile::check_compatible`].
    ///
    /// Returns the root handles a dispatcher seeds its block map with. The cache must be empty;
    /// see [`T1::import_cache`].
    pub fn import(&self, t1: &mut T1, cache: &mut Cache) -> Result<Vec<TranslatedBlock>, AotError> {
        Ok(t1.import_cache(cache, &self.image)?)
    }
}

/// What a load-time filter dropped from an image.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FilterReport {
    /// Blocks kept for import.
    pub kept: usize,
    /// Blocks dropped because the live guest words differ.
    pub changed: usize,
    /// Blocks dropped because their guest words could not be read at all.
    pub unreadable: usize,
    /// Blocks dropped because a paired-call callee is not being published at its recorded
    /// offset. A paired call embeds the callee's cache entry, so such a caller cannot run from
    /// the image.
    pub unpaired: usize,
    /// Shadow-dispatch entries dropped together with their block.
    pub dispatch_dropped: usize,
}

impl FilterReport {
    /// Blocks dropped for any reason.
    pub fn dropped(&self) -> usize {
        self.changed + self.unreadable + self.unpaired
    }
}

impl CacheFile {
    /// Drop every block whose live guest words no longer match the recorded hash.
    ///
    /// This is the self-modifying-code and JIT-page half of the cache contract, and it also
    /// closes the "same guest addresses, different bytes" gap: the header identifies the main ELF
    /// and its bias, and this check identifies the *code words* of every block, so a changed
    /// shared library, a JIT page that now holds different code or a guest that patched itself
    /// after the training run cannot be executed through a stale block. Dispatch entries that
    /// named a dropped block are dropped with it, and the remaining blocks leave holes in the
    /// layout, which [T1::import_cache] replays.
    ///
    /// `words_at` returns the `count` live guest words at a PC, or `None` when they cannot be
    /// read (an unmapped page, a page whose contents changed since the loader ran). A block that
    /// cannot be verified is dropped: a cache is executable content and must fail closed.
    pub fn retain_matching_words<F>(&mut self, words_at: F) -> FilterReport
    where
        F: FnMut(u64, u32) -> Option<Vec<u32>>,
    {
        let mut report = filter_words(&mut self.image.blocks, &mut self.image.dispatch, words_at);
        let unpaired = retain_paired(&mut self.image.blocks, &BTreeSet::new());
        if unpaired != 0 {
            report.unpaired = unpaired;
            report.kept = self.image.blocks.len();
            report.dispatch_dropped +=
                retain_dispatch(&mut self.image.dispatch, &self.image.blocks);
        }
        report
    }
}

/// Drop every block whose live guest words differ, then the dispatch entries that named one.
fn filter_words<F>(
    blocks: &mut Vec<CachedBlock>,
    dispatch: &mut Vec<DispatchEntry>,
    mut words_at: F,
) -> FilterReport
where
    F: FnMut(u64, u32) -> Option<Vec<u32>>,
{
    let mut report = FilterReport::default();
    blocks.retain(|block| {
        let count = block.guest_bytes / 4;
        match words_at(block.guest_pc, count) {
            Some(words)
                if words.len() as u32 == count
                    && guest_words_hash(words.iter().copied()) == block.guest_words =>
            {
                report.kept += 1;
                true
            }
            Some(_) => {
                report.changed += 1;
                false
            }
            None => {
                report.unreadable += 1;
                false
            }
        }
    });
    report.dispatch_dropped = retain_dispatch(dispatch, blocks);
    report
}

/// Keep only the dispatch entries whose block is still in the batch.
fn retain_dispatch(dispatch: &mut Vec<DispatchEntry>, blocks: &[CachedBlock]) -> usize {
    let pcs: BTreeSet<u64> = blocks.iter().map(|block| block.guest_pc).collect();
    let before = dispatch.len();
    dispatch.retain(|entry| pcs.contains(&entry.guest_pc));
    before - dispatch.len()
}

/// Drop blocks whose paired-call callee is not published at its recorded offset.
///
/// A paired `BL` embeds the callee's code-cache entry address, so a caller is only valid when
/// the callee was replayed at the same offset in the same cache. The batch itself and the
/// already-published set are the only blocks that satisfy that. The relation is transitive: a
/// caller of a dropped caller is dropped too. Returns the number of blocks dropped.
fn retain_paired(blocks: &mut Vec<CachedBlock>, available: &BTreeSet<u64>) -> usize {
    let mut published: BTreeSet<u64> = available.clone();
    published.extend(blocks.iter().map(|block| block.guest_pc));
    let mut dropped = 0usize;
    loop {
        let victims: BTreeSet<u64> = blocks
            .iter()
            .filter(|block| {
                block
                    .call_target
                    .is_some_and(|target| !published.contains(&target))
            })
            .map(|block| block.guest_pc)
            .collect();
        if victims.is_empty() {
            break;
        }
        dropped += victims.len();
        published.retain(|pc| !victims.contains(pc));
        blocks.retain(|block| !victims.contains(&block.guest_pc));
    }
    dropped
}

/// How one recorded image fared while planning a load.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ImageReport {
    /// Index in the file's image table.
    pub index: usize,
    /// The recorded identity.
    pub identity: ImageIdentity,
    /// Blocks recorded for this image.
    pub blocks: usize,
    /// Blocks usable now (imported, or waiting in a [`PendingImage`]).
    pub retained: usize,
    /// Whether the image's mapping does not exist yet, so its blocks wait for the loader.
    pub deferred: bool,
    /// Word and paired-call filtering for an eager image; default for a deferred one.
    pub filter: FilterReport,
}

/// The images whose blocks are left for a later [`PendingImage::validate`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PendingImage {
    /// Index in the file's image table.
    pub index: usize,
    /// The recorded identity to match against the live process.
    pub identity: ImageIdentity,
    /// Blocks, still unfiltered.
    pub blocks: Vec<CachedBlock>,
    /// Dispatch entries that name one of those blocks.
    pub dispatch: Vec<DispatchEntry>,
}

impl PendingImage {
    /// Whether an entered PC belongs to this image.
    pub fn contains(&self, pc: u64) -> bool {
        self.identity.contains(pc)
    }

    /// Number of blocks waiting.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// One past the highest cache offset this image's blocks occupy.
    pub fn end(&self) -> u64 {
        self.blocks
            .iter()
            .map(|block| u64::from(block.offset) + u64::from(block.code_len))
            .max()
            .unwrap_or(0)
    }

    /// Validate the image against the live process and drop what does not match.
    ///
    /// This is the deferred half of [`CacheFile::plan_load`]: it runs when the loader has only
    /// just mapped the image, so the identity can finally be compared with the live mapping and
    /// every block's guest words are readable. A mismatched identity is `ImageMismatch`: the
    /// caller must translate this image's code instead of importing it.
    ///
    /// `available` names the blocks already published **from cache images at their recorded
    /// offsets**; it is what makes a retained paired call valid. `words_at` has the same
    /// contract as [`CacheFile::retain_matching_words`].
    pub fn validate<F>(
        &mut self,
        live: &[ImageIdentity],
        available: &BTreeSet<u64>,
        words_at: F,
    ) -> Result<FilterReport, AotError>
    where
        F: FnMut(u64, u32) -> Option<Vec<u32>>,
    {
        if !live.iter().any(|image| image.same_layout(&self.identity)) {
            return Err(AotError::ImageMismatch {
                name: self.identity.name.clone(),
                detail: describe_mismatch(&self.identity, live),
            });
        }
        let mut dispatch = std::mem::take(&mut self.dispatch);
        let mut report = filter_words(&mut self.blocks, &mut dispatch, words_at);
        let unpaired = retain_paired(&mut self.blocks, available);
        if unpaired != 0 {
            report.unpaired = unpaired;
            report.dispatch_dropped += retain_dispatch(&mut dispatch, &self.blocks);
        }
        report.kept = self.blocks.len();
        self.dispatch = dispatch;
        Ok(report)
    }
}

/// Explain why a recorded image does not match the live process.
fn describe_mismatch(recorded: &ImageIdentity, live: &[ImageIdentity]) -> String {
    match match_identity(recorded, live) {
        IdentityMatch::Live => "the image is mapped".to_string(),
        IdentityMatch::BiasLive => {
            let other = live
                .iter()
                .find(|image| image.bias == recorded.bias)
                .expect("BiasLive names a live image");
            format!(
                "bias {:#x} is mapped, but by {} at span [{:#x}, {:#x}) with hash {:#018x}",
                recorded.bias,
                if other.name.is_empty() {
                    "<unnamed>"
                } else {
                    &other.name
                },
                other.map_start,
                other.map_end,
                other.hash
            )
        }
        IdentityMatch::NameLive => {
            let other = live
                .iter()
                .find(|image| image.name == recorded.name)
                .expect("NameLive names a live image");
            format!(
                "{} is mapped at bias {:#x} with hash {:#018x}, the cache recorded bias {:#x} and hash {:#018x}",
                recorded.name, other.bias, other.hash, recorded.bias, recorded.hash
            )
        }
        IdentityMatch::Absent => {
            "no image with this hash, bias and span is mapped (a different library, or it was not loaded)".to_string()
        }
    }
}

/// A load plan: what can be imported now and what must wait for its mapping.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LoadPlan {
    /// The blocks whose image identities are already verified, as one combined image.
    ///
    /// The blocks keep their recorded offsets, so the importer can replay them exactly; blocks
    /// of deferred images are absent and leave holes, which the importer pads.
    pub eager: CacheImage,
    /// Images whose mapping did not exist yet, in file order.
    pub pending: Vec<PendingImage>,
    /// Per-image outcome, in file order.
    pub images: Vec<ImageReport>,
    /// Word filtering of the blocks that belong to no image (JIT pages).
    pub unknown: FilterReport,
    /// One past the highest cache offset any recorded block occupies.
    ///
    /// A deferred block is written at its recorded offset later, so the whole layout must stay
    /// reserved even though only the eager part is imported now.
    pub reserved_end: u64,
    /// Number of blocks in [`LoadPlan::eager`].
    pub eager_blocks: usize,
    /// Number of blocks waiting in [`LoadPlan::pending`].
    pub deferred_blocks: usize,
}

impl LoadPlan {
    /// Whether there is anything to import now.
    pub fn has_eager(&self) -> bool {
        !self.eager.blocks.is_empty()
    }

    /// Whether any image is waiting for its mapping.
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Total number of blocks the plan accounts for.
    pub fn total_blocks(&self) -> usize {
        self.eager_blocks + self.deferred_blocks
    }
}

impl CacheFile {
    /// The recorded image table.
    pub fn images(&self) -> &[ImageIdentity] {
        &self.images
    }

    /// The image index of the block at `index`, or [`UNKNOWN_IMAGE`].
    pub fn image_of_block(&self, index: usize) -> u16 {
        self.block_images
            .get(index)
            .copied()
            .unwrap_or(UNKNOWN_IMAGE)
    }

    /// Split the file into what can run now and what must wait for a mapping.
    ///
    /// `live` is the set of images the process has mapped: at load time that is the main
    /// executable and the program interpreter, both mapped by rox's own loader. Every recorded
    /// image found there is validated eagerly (identity and per-block guest words) and its
    /// blocks are returned in [`LoadPlan::eager`]. An image that is not mapped yet becomes a
    /// [`PendingImage`]: its blocks are kept untouched, because their guest words are not
    /// readable until the dynamic loader maps the file.
    ///
    /// The main executable (image 0) must match `live`; it is the image the header describes.
    /// A mismatch is an [`AotError::ImageMismatch`] and the caller falls back entirely.
    pub fn plan_load<F>(
        &self,
        live: &[ImageIdentity],
        mut words_at: F,
    ) -> Result<LoadPlan, AotError>
    where
        F: FnMut(u64, u32) -> Option<Vec<u32>>,
    {
        let Some(main) = self.images.first() else {
            return Err(AotError::Malformed("image table is empty"));
        };
        if !main.same_layout(&identity_of(self.guest)) {
            return Err(AotError::Malformed(
                "image table does not match the main guest identity",
            ));
        }
        if !live.iter().any(|image| image.same_layout(main)) {
            return Err(AotError::ImageMismatch {
                name: main.name.clone(),
                detail: describe_mismatch(main, live),
            });
        }
        let count = self.images.len();
        let mut per_image: Vec<Vec<CachedBlock>> = vec![Vec::new(); count];
        let mut unknown: Vec<CachedBlock> = Vec::new();
        for (index, block) in self.image.blocks.iter().enumerate() {
            match usize::from(self.image_of_block(index)) {
                index if index < count => per_image[index].push(block.clone()),
                index if index == usize::from(UNKNOWN_IMAGE) => unknown.push(block.clone()),
                _ => return Err(AotError::Malformed("block names an unknown image")),
            }
        }
        let dispatch_map: std::collections::BTreeMap<u64, DispatchEntry> = self
            .image
            .dispatch
            .iter()
            .map(|entry| (entry.guest_pc, *entry))
            .collect();
        let mut eager: Vec<CachedBlock> = Vec::new();
        let mut pending: Vec<PendingImage> = Vec::new();
        let mut deferred_flags: Vec<bool> = vec![false; count];
        let mut word_reports: Vec<FilterReport> = vec![FilterReport::default(); count];
        for (index, identity) in self.images.iter().enumerate() {
            let mut blocks = std::mem::take(&mut per_image[index]);
            if live.iter().any(|image| image.same_layout(identity)) {
                let mut dispatch: Vec<DispatchEntry> = blocks
                    .iter()
                    .filter_map(|block| dispatch_map.get(&block.guest_pc).copied())
                    .collect();
                word_reports[index] = filter_words(&mut blocks, &mut dispatch, &mut words_at);
                eager.extend(blocks);
            } else {
                deferred_flags[index] = true;
                // An image with no blocks needs no publication step; recording it in the table is
                // still useful (it documents the mapping the run used), but it must not look like
                // a deferred image waiting for validation.
                if !blocks.is_empty() {
                    let dispatch = blocks
                        .iter()
                        .filter_map(|block| dispatch_map.get(&block.guest_pc).copied())
                        .collect();
                    pending.push(PendingImage {
                        index,
                        identity: identity.clone(),
                        blocks,
                        dispatch,
                    });
                }
            }
        }
        let unknown_report = filter_words(&mut unknown, &mut Vec::new(), &mut words_at);
        eager.extend(unknown);
        // A paired call names the callee's cache entry, so the eager set can only keep a caller
        // whose callee is published with the same batch.
        retain_paired(&mut eager, &BTreeSet::new());
        eager.sort_by_key(|block| block.offset);
        let retained: BTreeSet<u64> = eager.iter().map(|block| block.guest_pc).collect();
        let mut eager_dispatch: Vec<DispatchEntry> = eager
            .iter()
            .filter_map(|block| dispatch_map.get(&block.guest_pc).copied())
            .collect();
        eager_dispatch.sort_by_key(|entry| entry.offset);
        let mut reports = Vec::with_capacity(count);
        for (index, identity) in self.images.iter().enumerate() {
            let deferred = deferred_flags[index];
            let blocks = per_image_blocks(&self.block_images, index);
            let retained_count = self
                .image
                .blocks
                .iter()
                .enumerate()
                .filter(|(position, _)| self.image_of_block(*position) as usize == index)
                .filter(|(_, block)| deferred || retained.contains(&block.guest_pc))
                .count();
            let mut filter = word_reports[index];
            if !deferred {
                filter.unpaired = filter.kept.saturating_sub(retained_count);
                filter.kept = retained_count;
            }
            reports.push(ImageReport {
                index,
                identity: identity.clone(),
                blocks,
                retained: retained_count,
                deferred,
                filter,
            });
        }
        let unknown_kept = self
            .image
            .blocks
            .iter()
            .enumerate()
            .filter(|(position, _)| self.image_of_block(*position) == UNKNOWN_IMAGE)
            .filter(|(_, block)| retained.contains(&block.guest_pc))
            .count();
        let mut unknown_report = unknown_report;
        unknown_report.unpaired = unknown_report.kept.saturating_sub(unknown_kept);
        unknown_report.kept = unknown_kept;
        let reserved_end = self
            .image
            .blocks
            .iter()
            .map(|block| u64::from(block.offset) + u64::from(block.code_len))
            .max()
            .unwrap_or(0);
        let eager_blocks = eager.len();
        let deferred_blocks = pending.iter().map(PendingImage::block_count).sum();
        let mut image = self.image.clone();
        image.blocks = eager;
        image.dispatch = eager_dispatch;
        Ok(LoadPlan {
            eager: image,
            pending,
            images: reports,
            unknown: unknown_report,
            reserved_end,
            eager_blocks,
            deferred_blocks,
        })
    }
}

/// Number of blocks recorded for an image index.
fn per_image_blocks(block_images: &[u16], index: usize) -> usize {
    block_images
        .iter()
        .filter(|tag| usize::from(**tag) == index)
        .count()
}

/// A stable fingerprint of a [`Persona`], for the cache header.
///
/// The fields are hashed by meaning, not by struct layout, in declaration order. Two personas
/// with the same fingerprint decode guest instructions identically, so T1 output is compatible.
pub fn persona_hash(persona: &Persona) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for enabled in [
        persona.lse,
        persona.lse2,
        persona.lrcpc,
        persona.crc,
        persona.crypto,
        persona.dotprod,
        persona.i8mm,
        persona.fp16,
        persona.bf16,
        persona.sve,
        persona.sve2,
        persona.sme,
        persona.mte,
        persona.pauth,
        persona.bti,
        persona.mops,
        persona.flagm,
        persona.jscvt,
        persona.rdm,
        persona.lrcpc2,
        persona.lrcpc3,
        persona.cssc,
        persona.sha3,
        persona.sm4,
        persona.rng,
        persona.flagm2,
        persona.v88_hints,
        persona.v85_misc,
        persona.sve2_ext,
    ] {
        hash = (hash ^ u64::from(enabled)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Encode `t1`'s translated blocks into a complete cache file.
///
/// `cache` must be the cache the blocks were compiled into, and `persona` the persona used
/// for those compilations. The result is the exact byte sequence [`load_file`] accepts.
pub fn encode(
    t1: &T1,
    cache: &Cache,
    persona: Persona,
    guest: GuestIdentity,
    images: &[ImageIdentity],
) -> Result<Vec<u8>, AotError> {
    let image = t1.cache_image(cache)?;
    encode_image(
        &image,
        t1.config_fingerprint(),
        persona_hash(&persona),
        guest,
        images,
    )
}

/// Decode and validate a complete cache file.
pub fn decode(bytes: &[u8]) -> Result<CacheFile, AotError> {
    let decoded = decode_image(bytes)?;
    let header = decoded.header;
    Ok(CacheFile {
        image: decoded.image,
        cache_capacity: header.cache_capacity,
        config_hash: header.config_hash,
        persona_hash: header.persona_hash,
        guest_hash: header.guest_hash,
        guest: GuestIdentity {
            hash: header.guest_hash,
            bias: header.guest_bias,
            entry: header.guest_entry,
            map_start: header.guest_map_start,
            map_end: header.guest_map_end,
        },
        roster_hash: header.roster_hash,
        images: decoded.images,
        block_images: decoded.block_images,
    })
}

/// Save a live translator's code cache to `path`.
///
/// The write goes to a temporary file next to `path` and is renamed into place, so a crash
/// never leaves a torn cache that a later run would try to load.
pub fn save_file(
    path: &Path,
    t1: &T1,
    cache: &Cache,
    persona: Persona,
    guest: GuestIdentity,
    images: &[ImageIdentity],
) -> Result<SaveReport, AotError> {
    let image = t1.cache_image(cache)?;
    let file_bytes = encode_image(
        &image,
        t1.config_fingerprint(),
        persona_hash(&persona),
        guest,
        images,
    )?;
    let temp = temp_path(path);
    if let Err(error) = std::fs::write(&temp, &file_bytes) {
        let _ = std::fs::remove_file(&temp);
        return Err(AotError::Io(error));
    }
    if let Err(error) = std::fs::rename(&temp, path) {
        let _ = std::fs::remove_file(&temp);
        return Err(AotError::Io(error));
    }
    let code_bytes: u64 = image
        .blocks
        .iter()
        .map(|block| u64::from(block.code_len))
        .sum();
    Ok(SaveReport {
        blocks: image.blocks.len(),
        dispatch_entries: image.dispatch.len(),
        code_bytes,
        file_bytes: file_bytes.len() as u64,
        cache_base: image.cache_base,
        roster_hash: fnv1a(&file_bytes[HEADER_LEN..]),
        guest,
        images: images.len(),
    })
}

/// Read and validate a cache file from `path`.
pub fn load_file(path: &Path) -> Result<CacheFile, AotError> {
    let bytes = std::fs::read(path)?;
    decode(&bytes)
}

/// A sibling temporary path for the atomic save.
fn temp_path(path: &Path) -> std::path::PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "rox-aot".into());
    let temp = format!(".{name}.tmp-{}", std::process::id());
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(temp),
        _ => std::path::PathBuf::from(temp),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_t1::{BlockKind, ChainPatch};

    fn main_image() -> ImageIdentity {
        ImageIdentity {
            hash: 5,
            bias: 0x1_0000,
            entry: 0x1_0100,
            map_start: 0x1_0000,
            map_end: 0x2_0000,
            name: "<main>".into(),
            path: None,
        }
    }

    fn library_image() -> ImageIdentity {
        ImageIdentity {
            hash: 6,
            bias: 0x30_0000,
            entry: 0x30_0100,
            map_start: 0x30_0000,
            map_end: 0x31_0000,
            name: "libc.so.6".into(),
            path: Some("/usr/lib/libc.so.6".into()),
        }
    }

    fn identity() -> GuestIdentity {
        GuestIdentity {
            hash: 5,
            bias: 0x1_0000,
            entry: 0x1_0100,
            map_start: 0x1_0000,
            map_end: 0x2_0000,
        }
    }

    fn words_hash() -> u64 {
        guest_words_hash([0x9100_0400u32, 0xd440_0000])
    }

    fn block(guest_pc: u64, offset: u32, call_target: Option<u64>) -> CachedBlock {
        CachedBlock {
            guest_pc,
            guest_bytes: 8,
            offset,
            code_len: 16,
            body_offset: 0,
            kind: BlockKind::Branch,
            guest_words: words_hash(),
            call_target,
            sites: Vec::new(),
            fault_sites: Vec::new(),
            code: vec![0x90; 16],
        }
    }

    fn image() -> CacheImage {
        let mut main = block(0x1_0040, 0, None);
        main.sites = vec![ChainPatch {
            target_pc: 0x1_0050,
            offset: 4,
        }];
        CacheImage {
            cache_base: 0x8000_0000,
            cache_capacity: 1 << 20,
            blocks: vec![main],
            dispatch: vec![DispatchEntry {
                guest_pc: 0x1_0040,
                offset: 0,
            }],
        }
    }

    /// A main-image caller whose paired call names a library callee, a main-only block, and the
    /// library callee.
    fn two_image() -> CacheImage {
        let caller = block(0x1_0040, 0, Some(0x30_0040));
        let main_only = block(0x1_0080, 16, None);
        let callee = block(0x30_0040, 32, None);
        CacheImage {
            cache_base: 0x8000_0000,
            cache_capacity: 1 << 20,
            blocks: vec![caller, main_only, callee],
            dispatch: vec![
                DispatchEntry {
                    guest_pc: 0x1_0040,
                    offset: 0,
                },
                DispatchEntry {
                    guest_pc: 0x1_0080,
                    offset: 16,
                },
                DispatchEntry {
                    guest_pc: 0x30_0040,
                    offset: 32,
                },
            ],
        }
    }

    fn images() -> Vec<ImageIdentity> {
        vec![main_image(), library_image()]
    }

    #[test]
    fn header_carries_geometry_hashes_and_the_image_table() {
        let bytes = encode_image(&two_image(), 3, 4, identity(), &images()).unwrap();
        let file = decode(&bytes).unwrap();
        assert_eq!(file.image, two_image());
        assert_eq!(file.config_hash, 3);
        assert_eq!(file.persona_hash, 4);
        assert_eq!(file.guest_hash, 5);
        assert_eq!(file.guest, identity());
        assert_eq!(file.cache_capacity, 1 << 20);
        assert_ne!(file.roster_hash, 0);
        assert_eq!(file.images.len(), 2);
        assert_eq!(file.images[0], main_image());
        assert_eq!(file.images[1], library_image());
        // Two main-image blocks and one library block.
        assert_eq!(file.block_images, vec![0, 0, 1]);
    }

    #[test]
    fn a_block_without_a_word_hash_is_rejected() {
        let mut image = image();
        image.blocks[0].guest_words = 0;
        assert!(matches!(
            encode_image(&image, 3, 4, identity(), &images()),
            Err(AotError::Malformed(_))
        ));
    }

    #[test]
    fn a_paired_call_target_must_be_part_of_the_image() {
        let mut image = two_image();
        image.blocks[0].call_target = Some(0x40_0000);
        assert!(matches!(
            encode_image(&image, 3, 4, identity(), &images()),
            Err(AotError::Malformed(_))
        ));
    }

    #[test]
    fn the_image_table_must_start_with_the_main_identity() {
        let mut table = images();
        table[0].hash = 0x42;
        assert!(matches!(
            encode_image(&image(), 3, 4, identity(), &table),
            Err(AotError::Malformed(_))
        ));
    }

    #[test]
    fn persona_hash_is_stable_and_sensitive() {
        let baseline = Persona::baseline();
        assert_eq!(persona_hash(&baseline), persona_hash(&Persona::baseline()));
        let mut other = baseline;
        other.crypto = !other.crypto;
        assert_ne!(persona_hash(&baseline), persona_hash(&other));
    }

    #[test]
    fn save_and_load_round_trip_through_disk() {
        let dir = std::env::temp_dir().join(format!("rox-aot-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.roxaot");
        std::fs::write(
            &path,
            encode_image(&image(), 3, 4, identity(), &images()).unwrap(),
        )
        .unwrap();
        let file = load_file(&path).unwrap();
        assert_eq!(file.image, image());
        assert_eq!(file.guest.bias, identity().bias);
        assert_eq!(file.images.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_word_filter_drops_blocks_whose_code_changed() {
        let bytes = encode_image(&image(), 3, 4, identity(), &images()).unwrap();
        let mut file = decode(&bytes).unwrap();
        // Matching words: nothing is dropped.
        let kept = file.retain_matching_words(|pc, count| {
            assert_eq!(pc, 0x1_0040);
            assert_eq!(count, 2);
            Some(vec![0x9100_0400, 0xd440_0000])
        });
        assert_eq!(kept.kept, 1);
        assert_eq!(kept.dropped(), 0);
        assert_eq!(file.image.blocks.len(), 1);

        // Different words: the block and the dispatch entry that named it are dropped.
        let mut file = decode(&bytes).unwrap();
        let dropped = file.retain_matching_words(|_, _| Some(vec![0xd503_201f, 0xd440_0000]));
        assert_eq!(dropped.changed, 1);
        assert_eq!(dropped.kept, 0);
        assert_eq!(dropped.dispatch_dropped, 1);
        assert!(file.image.blocks.is_empty());
        assert!(file.image.dispatch.is_empty());

        // Unreadable words also fail closed.
        let mut file = decode(&bytes).unwrap();
        let unreadable = file.retain_matching_words(|_, _| None);
        assert_eq!(unreadable.unreadable, 1);
        assert!(file.image.blocks.is_empty());
    }

    #[test]
    fn a_dropped_paired_callee_drops_its_caller() {
        let bytes = encode_image(&two_image(), 3, 4, identity(), &images()).unwrap();
        let mut file = decode(&bytes).unwrap();
        // The library block's words changed; the main-image caller must go with it, because its
        // bytes embed the callee's entry address.
        let report = file.retain_matching_words(|pc, _| {
            Some(if pc == 0x30_0040 {
                vec![0xd503_201f, 0xd440_0000]
            } else {
                vec![0x9100_0400, 0xd440_0000]
            })
        });
        assert_eq!(report.changed, 1, "the library block changed");
        assert_eq!(report.unpaired, 1, "its main-image caller went with it");
        assert_eq!(report.kept, 1, "the main-only block survives");
        assert_eq!(file.image.blocks.len(), 1);
        assert_eq!(file.image.blocks[0].guest_pc, 0x1_0080);
    }

    #[test]
    fn a_plan_imports_the_main_image_and_defers_the_library() {
        let bytes = encode_image(&two_image(), 3, 4, identity(), &images()).unwrap();
        let file = decode(&bytes).unwrap();
        let live = [main_image()];
        let plan = file
            .plan_load(&live, |_, _| Some(vec![0x9100_0400, 0xd440_0000]))
            .expect("plan");
        assert_eq!(plan.images.len(), 2);
        assert_eq!(plan.images[0].retained, 1);
        assert!(!plan.images[0].deferred);
        assert_eq!(plan.images[0].blocks, 2);
        assert_eq!(plan.images[1].retained, 1);
        assert!(plan.images[1].deferred);
        assert_eq!(plan.pending.len(), 1);
        assert_eq!(plan.pending[0].identity, library_image());
        // The main caller names a deferred callee, so it cannot be imported now; the main-only
        // block stays.
        assert_eq!(plan.eager_blocks, 1);
        assert_eq!(plan.deferred_blocks, 1);
        assert_eq!(plan.reserved_end, 48);
        assert_eq!(plan.eager.blocks[0].guest_pc, 0x1_0080);
    }

    #[test]
    fn a_pending_image_validates_its_identity_and_words() {
        let bytes = encode_image(&two_image(), 3, 4, identity(), &images()).unwrap();
        let file = decode(&bytes).unwrap();
        let plan = file
            .plan_load(&[main_image()], |_, _| Some(vec![0x9100_0400, 0xd440_0000]))
            .expect("plan");
        let mut pending = plan.pending.into_iter().next().expect("one pending image");

        // The loaded library is the same file at the same place: the block is publishable.
        let mut available = BTreeSet::new();
        available.insert(0x1_0080);
        let report = pending
            .validate(&[main_image(), library_image()], &available, |_, _| {
                Some(vec![0x9100_0400, 0xd440_0000])
            })
            .expect("match");
        assert_eq!(report.kept, 1);
        assert_eq!(pending.block_count(), 1);

        // A different file at the same bias is refused.
        let mut changed = library_image();
        changed.hash = 0x99;
        let mut pending = file
            .plan_load(&[main_image()], |_, _| Some(vec![0x9100_0400, 0xd440_0000]))
            .expect("plan")
            .pending
            .into_iter()
            .next()
            .expect("one pending image");
        let error = pending
            .validate(&[main_image(), changed], &BTreeSet::new(), |_, _| {
                Some(vec![0x9100_0400, 0xd440_0000])
            })
            .expect_err("a changed library must be refused");
        assert!(matches!(error, AotError::ImageMismatch { .. }));
        assert!(error.to_string().contains("libc.so.6"));
    }

    #[test]
    fn a_main_image_mismatch_is_refused() {
        let bytes = encode_image(&image(), 3, 4, identity(), &images()).unwrap();
        let file = decode(&bytes).unwrap();
        let mut other = main_image();
        other.hash = 0x77;
        let error = file
            .plan_load(&[other], |_, _| Some(vec![0x9100_0400, 0xd440_0000]))
            .expect_err("a different main image must be refused");
        assert!(matches!(error, AotError::ImageMismatch { .. }));
    }
}
