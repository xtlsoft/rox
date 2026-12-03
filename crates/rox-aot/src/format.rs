//! The on-disk format of a persistent T1 code cache.
//!
//! See the crate documentation for the byte layout and the integrity model. This module only
//! converts between the in-memory structures and bytes; it never touches a [rox_cache::Cache]
//! or executes code.

use rox_t1::{
    BlockKind, CacheImage, CachedBlock, ChainPatch, DispatchEntry, FaultSite, MAX_BLOCK_CODE,
};

use crate::image::{ImageIdentity, UNKNOWN_IMAGE, image_of_pc};
use crate::{AotError, GuestIdentity};

/// File magic: "ROXAOTC" plus a NUL, chosen so a text file or an ELF never matches.
pub const MAGIC: [u8; 8] = *b"ROXAOTC\0";
/// Current format version. Bumped whenever the layout changes incompatibly.
///
/// Version 3 added the image table: every block names the image (main executable, interpreter or
/// shared library) whose mapping it was translated for, and each image records its ELF hash,
/// load bias, entry point and mapped span. Block records also carry the guest PC of a paired-call
/// callee, because a paired call embeds the callee's entry address as an immediate.
///
/// Version 4 added each block's guest-memory fault sites (a count after the paired-call target
/// and one record per site after the exit sites), so a guest fault in a replayed block is
/// recoverable.
pub const FORMAT_VERSION: u32 = 4;
/// Architecture tag for AArch64 guest code.
pub const ARCH_AARCH64: u32 = 1;
/// Size of the fixed file header.
pub const HEADER_LEN: usize = 128;
/// Fixed part of one block record, before its exit sites and code bytes.
const BLOCK_RECORD_LEN: usize = 52;
/// Size of one fault-site record.
const FAULT_RECORD_LEN: usize = 16;
/// Fixed part of one image-table record, before its name and path.
const IMAGE_RECORD_LEN: usize = 48;
/// Size of one exit-site record.
const SITE_RECORD_LEN: usize = 16;
/// Size of one dispatch record.
const DISPATCH_RECORD_LEN: usize = 16;
/// Upper bound on blocks in one file; a sanity check against corrupt counts.
const MAX_BLOCKS: usize = 1 << 20;
/// Upper bound on dispatch records in one file.
const MAX_DISPATCH: usize = 1 << 20;
/// Upper bound on exit sites per block.
const MAX_SITES: usize = 1 << 20;
/// Upper bound on images in one file.
const MAX_IMAGES: usize = 4096;
/// Upper bound on one image name or path, in bytes.
const MAX_IMAGE_TEXT: usize = 4096;
/// Sentinel a block record uses for "no paired call".
pub const NO_CALL_TARGET: u64 = u64::MAX;

/// The decoded fixed header, for diagnostics and for tests that corrupt one field.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FileHeader {
    /// Format version.
    pub version: u32,
    /// Guest architecture tag ([ARCH_AARCH64]).
    pub arch: u32,
    /// Executable-view base the recorded code was compiled for.
    pub cache_base: u64,
    /// Capacity of one cache view.
    pub cache_capacity: u64,
    /// [rox_t1::T1::config_fingerprint] of the translator that produced the code.
    pub config_hash: u64,
    /// [crate::persona_hash] of the persona used at translation time.
    pub persona_hash: u64,
    /// FNV-1a hash of the guest image the cache was trained for (0 when unknown).
    pub guest_hash: u64,
    /// Load bias the main image was mapped at when the cache was trained.
    ///
    /// Blocks are keyed by absolute guest PC and embed absolute guest PCs, so a cache is only
    /// valid for the same image at the same bias.
    pub guest_bias: u64,
    /// Initial guest PC (the relocated entry point) at training time.
    pub guest_entry: u64,
    /// Lowest guest address the main image occupied at training time.
    pub guest_map_start: u64,
    /// One past the highest guest address the main image occupied at training time.
    pub guest_map_end: u64,
    /// Number of image-table records.
    pub image_count: u32,
    /// FNV-1a hash of the payload bytes.
    pub roster_hash: u64,
    /// Number of block records.
    pub block_count: u32,
    /// Number of dispatch records.
    pub dispatch_count: u32,
    /// Number of payload bytes after the header.
    pub payload_len: u64,
}

/// A completely decoded and validated cache file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DecodedImage {
    /// The fixed header.
    pub header: FileHeader,
    /// The decoded block and dispatch tables, ready for [rox_t1::T1::import_cache].
    pub image: CacheImage,
    /// The recorded image identities, image 0 being the main executable.
    pub images: Vec<ImageIdentity>,
    /// Image index of every block, parallel to [CacheImage::blocks].
    ///
    /// [UNKNOWN_IMAGE] marks a block that belongs to no ELF image (a JIT page or a
    /// self-modifying guest's buffer); such a block can only be validated by its guest words.
    pub block_images: Vec<u16>,
}

/// Parse and validate the fixed header, without decoding the payload.
pub fn decode_header(bytes: &[u8]) -> Result<FileHeader, AotError> {
    if bytes.len() < HEADER_LEN {
        return Err(AotError::Truncated("file header"));
    }
    if bytes[0..8] != MAGIC {
        return Err(AotError::BadMagic);
    }
    let version = read_u32(bytes, 8);
    if version != FORMAT_VERSION {
        return Err(AotError::UnsupportedVersion(version));
    }
    let arch = read_u32(bytes, 12);
    if arch != ARCH_AARCH64 {
        return Err(AotError::WrongArch(arch));
    }
    let header = FileHeader {
        version,
        arch,
        cache_base: read_u64(bytes, 16),
        cache_capacity: read_u64(bytes, 24),
        config_hash: read_u64(bytes, 32),
        persona_hash: read_u64(bytes, 40),
        guest_hash: read_u64(bytes, 72),
        guest_bias: read_u64(bytes, 80),
        guest_entry: read_u64(bytes, 88),
        guest_map_start: read_u64(bytes, 96),
        guest_map_end: read_u64(bytes, 104),
        image_count: read_u32(bytes, 112),
        roster_hash: read_u64(bytes, 48),
        block_count: read_u32(bytes, 56),
        dispatch_count: read_u32(bytes, 60),
        payload_len: read_u64(bytes, 64),
    };
    if header.cache_capacity == 0 || !header.cache_capacity.is_multiple_of(4096) {
        return Err(AotError::Malformed("cache capacity is not page aligned"));
    }
    if !header.cache_base.is_multiple_of(4096) {
        return Err(AotError::Malformed("cache base is not page aligned"));
    }
    if !header.guest_bias.is_multiple_of(4096) {
        return Err(AotError::Malformed("guest bias is not page aligned"));
    }
    if header.guest_map_end < header.guest_map_start {
        return Err(AotError::Malformed("guest image span is inverted"));
    }
    if header.image_count == 0 || header.image_count as usize > MAX_IMAGES {
        return Err(AotError::Malformed("image count is out of range"));
    }
    let expected = (bytes.len() - HEADER_LEN) as u64;
    if header.payload_len != expected {
        return Err(AotError::Malformed(
            "payload length does not match the file",
        ));
    }
    if header.block_count as usize > MAX_BLOCKS || header.dispatch_count as usize > MAX_DISPATCH {
        return Err(AotError::Malformed("record count is out of range"));
    }
    if header.block_count as usize > header.payload_len as usize / BLOCK_RECORD_LEN {
        return Err(AotError::Malformed("block count exceeds the payload"));
    }
    if header.dispatch_count as usize > header.payload_len as usize / DISPATCH_RECORD_LEN {
        return Err(AotError::Malformed("dispatch count exceeds the payload"));
    }
    let image_table_min = 4 + header.image_count as usize * IMAGE_RECORD_LEN;
    if image_table_min > header.payload_len as usize {
        return Err(AotError::Malformed("image table exceeds the payload"));
    }
    Ok(header)
}

/// Encode an image into a complete file.
///
/// The caller supplies the image table ([ImageIdentity], index 0 being the main executable) and
/// every block is classified into one of those images by its guest PC. A block that belongs to
/// no recorded image is tagged [UNKNOWN_IMAGE] and can only be validated by its guest word hash.
pub fn encode_image(
    image: &CacheImage,
    config_hash: u64,
    persona_hash: u64,
    guest: GuestIdentity,
    images: &[ImageIdentity],
) -> Result<Vec<u8>, AotError> {
    if image.blocks.is_empty() {
        return Err(AotError::Malformed("cannot save an image with no blocks"));
    }
    if image.blocks.len() > MAX_BLOCKS || image.dispatch.len() > MAX_DISPATCH {
        return Err(AotError::Malformed("too many records for the format"));
    }
    if image.cache_capacity == 0 || !image.cache_capacity.is_multiple_of(4096) {
        return Err(AotError::Malformed("cache capacity is not page aligned"));
    }
    if images.is_empty() || images.len() > MAX_IMAGES {
        return Err(AotError::Malformed("image table is empty or too large"));
    }
    if !images[0].same_layout(&identity_of(guest)) {
        return Err(AotError::Malformed(
            "image table does not start with the main guest identity",
        ));
    }
    for image_identity in images {
        check_image(image_identity)?;
    }
    let mut payload = Vec::new();
    push_u32(&mut payload, images.len() as u32);
    let mut names_len = 0usize;
    for identity in images {
        let name = identity.name.as_bytes();
        let path = identity.path.as_deref().unwrap_or("").as_bytes();
        push_u64(&mut payload, identity.hash);
        push_u64(&mut payload, identity.bias);
        push_u64(&mut payload, identity.entry);
        push_u64(&mut payload, identity.map_start);
        push_u64(&mut payload, identity.map_end);
        push_u32(&mut payload, name.len() as u32);
        push_u32(&mut payload, path.len() as u32);
        payload.extend_from_slice(name);
        payload.extend_from_slice(path);
        names_len += name.len() + path.len();
    }
    if names_len > MAX_IMAGE_TEXT * MAX_IMAGES {
        return Err(AotError::Malformed("image table text is too large"));
    }
    let mut block_images = Vec::with_capacity(image.blocks.len());
    for block in &image.blocks {
        let index = image_of_pc(images, block.guest_pc).unwrap_or(UNKNOWN_IMAGE as usize);
        if index != UNKNOWN_IMAGE as usize {
            let identity = &images[index];
            let end = block
                .guest_pc
                .checked_add(u64::from(block.guest_bytes))
                .ok_or(AotError::Malformed("block guest range overflows"))?;
            if !identity.covers(block.guest_pc, end) {
                return Err(AotError::Malformed("block crosses its image boundary"));
            }
        }
        block_images.push(index as u16);
    }
    let mut sorted_pcs: Vec<u64> = image.blocks.iter().map(|block| block.guest_pc).collect();
    sorted_pcs.sort_unstable();
    let mut previous_end = 0u64;
    for (position, block) in image.blocks.iter().enumerate() {
        if block.code_len == 0
            || block.code_len > MAX_BLOCK_CODE
            || block.code.len() != block.code_len as usize
        {
            return Err(AotError::Malformed("block code length is out of range"));
        }
        if block.guest_bytes == 0 || block.guest_bytes % 4 != 0 || block.guest_pc % 4 != 0 {
            return Err(AotError::Malformed("block guest geometry is out of range"));
        }
        if block.body_offset >= block.code_len {
            return Err(AotError::Malformed("body entry is outside the block"));
        }
        if block.guest_words == 0 {
            return Err(AotError::Malformed(
                "block carries no guest word hash (use T1::cache_image)",
            ));
        }
        if !(block.offset as usize).is_multiple_of(16) {
            return Err(AotError::Malformed("block offset is not 16-byte aligned"));
        }
        if position != 0 && u64::from(block.offset) < previous_end {
            return Err(AotError::Malformed(
                "blocks are not in ascending offset order",
            ));
        }
        previous_end = u64::from(block.offset) + u64::from(block.code_len);
        if previous_end > image.cache_capacity {
            return Err(AotError::Malformed("block is outside the cache capacity"));
        }
        if block.sites.len() > MAX_SITES {
            return Err(AotError::Malformed("too many exit sites in one block"));
        }
        if let Some(target) = block.call_target {
            if target % 4 != 0 {
                return Err(AotError::Malformed("paired call target is not aligned"));
            }
            if sorted_pcs.binary_search(&target).is_err() {
                return Err(AotError::Malformed(
                    "paired call target is not part of the image",
                ));
            }
        }
        for site in &block.sites {
            if site.offset % 4 != 0 || site.offset as u64 + 4 > u64::from(block.code_len) {
                return Err(AotError::Malformed("exit site is outside the block"));
            }
            if site.target_pc % 4 != 0 {
                return Err(AotError::Malformed("exit target is not 4-byte aligned"));
            }
        }
        push_u64(&mut payload, block.guest_pc);
        push_u32(&mut payload, block.offset);
        push_u32(&mut payload, block.code_len);
        push_u32(&mut payload, block.guest_bytes);
        push_u32(&mut payload, block.body_offset);
        push_u64(&mut payload, block.guest_words);
        payload.push(block.kind.as_u8());
        payload.push(0);
        push_u16(&mut payload, block_images[position]);
        push_u32(&mut payload, block.sites.len() as u32);
        push_u64(&mut payload, block.call_target.unwrap_or(NO_CALL_TARGET));
        push_u32(&mut payload, block.fault_sites.len() as u32);
        for site in &block.sites {
            push_u64(&mut payload, site.target_pc);
            push_u32(&mut payload, site.offset);
            push_u32(&mut payload, 0);
        }
        let mut previous = None;
        for fault in &block.fault_sites {
            if fault.site >= block.code_len
                || u64::from(fault.resume) >= image.cache_capacity
                || previous.is_some_and(|previous| previous >= fault.site)
            {
                return Err(AotError::Malformed("fault site is out of range"));
            }
            previous = Some(fault.site);
            push_u32(&mut payload, fault.site);
            push_u32(&mut payload, fault.resume);
            push_u64(&mut payload, fault.guest_pc);
        }
        payload.extend_from_slice(&block.code);
    }
    let mut tags: Vec<u64> = Vec::with_capacity(image.dispatch.len());
    for entry in &image.dispatch {
        if entry.guest_pc % 4 != 0 {
            return Err(AotError::Malformed("dispatch guest PC is not aligned"));
        }
        tags.push(entry.guest_pc);
        let index = image
            .blocks
            .partition_point(|block| u64::from(block.offset) <= u64::from(entry.offset));
        let Some(block) = index.checked_sub(1).map(|index| &image.blocks[index]) else {
            return Err(AotError::Malformed("dispatch entry is outside every block"));
        };
        if !block.contains(u64::from(entry.offset))
            || u64::from(entry.offset) != u64::from(block.offset) + u64::from(block.body_offset)
        {
            return Err(AotError::Malformed("dispatch entry is not a body entry"));
        }
        push_u64(&mut payload, entry.guest_pc);
        push_u32(&mut payload, entry.offset);
        push_u32(&mut payload, 0);
    }
    tags.sort_unstable();
    if tags.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(AotError::Malformed("duplicate dispatch guest PC"));
    }
    let roster_hash = fnv1a(&payload);
    let mut file = Vec::with_capacity(HEADER_LEN + payload.len());
    file.extend_from_slice(&MAGIC);
    push_u32(&mut file, FORMAT_VERSION);
    push_u32(&mut file, ARCH_AARCH64);
    push_u64(&mut file, image.cache_base);
    push_u64(&mut file, image.cache_capacity);
    push_u64(&mut file, config_hash);
    push_u64(&mut file, persona_hash);
    push_u64(&mut file, roster_hash);
    push_u32(&mut file, image.blocks.len() as u32);
    push_u32(&mut file, image.dispatch.len() as u32);
    push_u64(&mut file, payload.len() as u64);
    push_u64(&mut file, guest.hash);
    push_u64(&mut file, guest.bias);
    push_u64(&mut file, guest.entry);
    push_u64(&mut file, guest.map_start);
    push_u64(&mut file, guest.map_end);
    push_u32(&mut file, images.len() as u32);
    push_u32(&mut file, 0);
    push_u64(&mut file, 0);
    debug_assert_eq!(file.len(), HEADER_LEN);
    file.extend_from_slice(&payload);
    Ok(file)
}

/// Decode and fully validate a file.
///
/// Every structural invariant the importer relies on is checked here, before any cache
/// allocator runs: magic, version, architecture, payload length, roster hash, the image table,
/// block geometry and ordering, the image index of every block, paired-call targets, exit sites
/// and dispatch targets.
pub fn decode_image(bytes: &[u8]) -> Result<DecodedImage, AotError> {
    let header = decode_header(bytes)?;
    let payload = &bytes[HEADER_LEN..];
    if fnv1a(payload) != header.roster_hash {
        return Err(AotError::RosterMismatch);
    }
    let mut reader = Reader::new(payload);
    let count = reader.u32()? as usize;
    if count == 0 || count > MAX_IMAGES || count != header.image_count as usize {
        return Err(AotError::Malformed("image count does not match the header"));
    }
    let mut images = Vec::with_capacity(count);
    for _ in 0..count {
        let hash = reader.u64()?;
        let bias = reader.u64()?;
        let entry = reader.u64()?;
        let map_start = reader.u64()?;
        let map_end = reader.u64()?;
        let name_len = reader.u32()? as usize;
        let path_len = reader.u32()? as usize;
        if name_len > MAX_IMAGE_TEXT || path_len > MAX_IMAGE_TEXT {
            return Err(AotError::Malformed("image name or path is too long"));
        }
        let name = core::str::from_utf8(reader.bytes(name_len)?)
            .map_err(|_| AotError::Malformed("image name is not UTF-8"))?;
        let path = core::str::from_utf8(reader.bytes(path_len)?)
            .map_err(|_| AotError::Malformed("image path is not UTF-8"))?;
        let identity = ImageIdentity {
            hash,
            bias,
            entry,
            map_start,
            map_end,
            name: name.to_string(),
            path: (!path.is_empty()).then(|| path.to_string()),
        };
        check_image(&identity)?;
        images.push(identity);
    }
    // Image 0 is the main executable and duplicates the header's guest identity. Requiring the
    // two copies to agree means a hand-edited header cannot silently describe another main
    // image than the block table does.
    if !images[0].same_layout(&identity_of(GuestIdentity {
        hash: header.guest_hash,
        bias: header.guest_bias,
        entry: header.guest_entry,
        map_start: header.guest_map_start,
        map_end: header.guest_map_end,
    })) {
        return Err(AotError::Malformed(
            "image table does not match the main guest identity",
        ));
    }
    // Two different images must not overlap; an alias of the same file mapped twice is allowed
    // because the block table can still name it unambiguously by span size. The check uses a
    // sorted copy: the recorded order is what block image indices refer to and must not change.
    let mut spans: Vec<(u64, u64, u64)> = images
        .iter()
        .map(|image| (image.map_start, image.map_end, image.hash))
        .collect();
    spans.sort_unstable();
    if spans
        .windows(2)
        .any(|pair| pair[0].1 > pair[1].0 && pair[0].2 != pair[1].2)
    {
        return Err(AotError::Malformed("image spans overlap"));
    }
    let mut blocks = Vec::with_capacity(header.block_count as usize);
    let mut block_images = Vec::with_capacity(header.block_count as usize);
    let mut previous_end = 0u64;
    for _ in 0..header.block_count {
        let guest_pc = reader.u64()?;
        let offset = reader.u32()?;
        let code_len = reader.u32()?;
        let guest_bytes = reader.u32()?;
        let body_offset = reader.u32()?;
        let guest_words = reader.u64()?;
        let kind =
            BlockKind::from_u8(reader.u8()?).ok_or(AotError::Malformed("unknown block kind"))?;
        reader.skip(1)?;
        let image_index = reader.u16()?;
        let site_count = reader.u32()? as usize;
        let call_target = reader.u64()?;
        let fault_count = reader.u32()? as usize;
        if fault_count > code_len as usize || fault_count > reader.remaining() / FAULT_RECORD_LEN {
            return Err(AotError::Malformed("fault site count is out of range"));
        }
        if site_count > MAX_SITES
            || site_count > reader.remaining() / SITE_RECORD_LEN
            || site_count > code_len as usize
        {
            return Err(AotError::Malformed("exit site count is out of range"));
        }
        if code_len == 0 || code_len > MAX_BLOCK_CODE {
            return Err(AotError::Malformed("block code length is out of range"));
        }
        if guest_bytes == 0 || guest_bytes % 4 != 0 || guest_pc % 4 != 0 {
            return Err(AotError::Malformed("block guest geometry is out of range"));
        }
        if body_offset >= code_len {
            return Err(AotError::Malformed("body entry is outside the block"));
        }
        if !(offset as usize).is_multiple_of(16) {
            return Err(AotError::Malformed("block offset is not 16-byte aligned"));
        }
        if !blocks.is_empty() && u64::from(offset) < previous_end {
            return Err(AotError::Malformed(
                "blocks are not in ascending offset order",
            ));
        }
        previous_end = u64::from(offset) + u64::from(code_len);
        if previous_end > header.cache_capacity {
            return Err(AotError::Malformed("block is outside the cache capacity"));
        }
        if image_index != UNKNOWN_IMAGE {
            let Some(identity) = images.get(usize::from(image_index)) else {
                return Err(AotError::Malformed("block names an unknown image"));
            };
            let end = guest_pc
                .checked_add(u64::from(guest_bytes))
                .ok_or(AotError::Malformed("block guest range overflows"))?;
            if !identity.covers(guest_pc, end) {
                return Err(AotError::Malformed("block crosses its image boundary"));
            }
        } else if images.iter().any(|image| image.contains(guest_pc)) {
            return Err(AotError::Malformed(
                "a block inside an image claims no image",
            ));
        }
        let mut sites = Vec::with_capacity(site_count);
        for _ in 0..site_count {
            let target_pc = reader.u64()?;
            let site_offset = reader.u32()?;
            reader.u32()?;
            if site_offset % 4 != 0 || site_offset as u64 + 4 > u64::from(code_len) {
                return Err(AotError::Malformed("exit site is outside the block"));
            }
            if target_pc % 4 != 0 {
                return Err(AotError::Malformed("exit target is not 4-byte aligned"));
            }
            sites.push(ChainPatch {
                target_pc,
                offset: site_offset,
            });
        }
        let mut fault_sites = Vec::with_capacity(fault_count);
        for _ in 0..fault_count {
            let site = reader.u32()?;
            let resume = reader.u32()?;
            let fault_pc = reader.u64()?;
            if site >= code_len
                || u64::from(resume) >= header.cache_capacity
                || fault_sites
                    .last()
                    .is_some_and(|previous: &FaultSite| previous.site >= site)
            {
                return Err(AotError::Malformed("fault site is out of range"));
            }
            fault_sites.push(FaultSite {
                site,
                resume,
                guest_pc: fault_pc,
            });
        }
        if guest_words == 0 {
            return Err(AotError::Malformed("block carries no guest word hash"));
        }
        let call_target = if call_target == NO_CALL_TARGET {
            None
        } else {
            if call_target % 4 != 0 {
                return Err(AotError::Malformed("paired call target is not aligned"));
            }
            Some(call_target)
        };
        let code = reader.bytes(code_len as usize)?.to_vec();
        block_images.push(image_index);
        blocks.push(CachedBlock {
            guest_pc,
            guest_bytes,
            offset,
            code_len,
            body_offset,
            kind,
            guest_words,
            call_target,
            sites,
            fault_sites,
            code,
        });
    }
    for pair in blocks.windows(2) {
        if u64::from(pair[0].offset) + u64::from(pair[0].code_len) > u64::from(pair[1].offset) {
            return Err(AotError::Malformed("blocks overlap"));
        }
    }
    let mut pcs: Vec<u64> = blocks.iter().map(|block| block.guest_pc).collect();
    pcs.sort_unstable();
    if pcs.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(AotError::Malformed("duplicate guest PC"));
    }
    for block in &blocks {
        if let Some(target) = block.call_target
            && pcs.binary_search(&target).is_err()
        {
            return Err(AotError::Malformed(
                "paired call target is not part of the image",
            ));
        }
    }
    let mut dispatch = Vec::with_capacity(header.dispatch_count as usize);
    let mut seen_tags: Vec<u64> = Vec::with_capacity(header.dispatch_count as usize);
    for _ in 0..header.dispatch_count {
        let guest_pc = reader.u64()?;
        let offset = reader.u32()?;
        reader.u32()?;
        if guest_pc % 4 != 0 {
            return Err(AotError::Malformed("dispatch guest PC is not aligned"));
        }
        let index = blocks.partition_point(|block| u64::from(block.offset) <= u64::from(offset));
        let Some(block) = index.checked_sub(1).map(|index| &blocks[index]) else {
            return Err(AotError::Malformed("dispatch entry is outside every block"));
        };
        if !block.contains(u64::from(offset))
            || u64::from(offset) != u64::from(block.offset) + u64::from(block.body_offset)
        {
            return Err(AotError::Malformed("dispatch entry is not a body entry"));
        }
        seen_tags.push(guest_pc);
        dispatch.push(DispatchEntry { guest_pc, offset });
    }
    seen_tags.sort_unstable();
    if seen_tags.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(AotError::Malformed("duplicate dispatch guest PC"));
    }
    if reader.remaining() != 0 {
        return Err(AotError::Malformed("trailing bytes after the payload"));
    }
    Ok(DecodedImage {
        header,
        image: CacheImage {
            cache_base: header.cache_base,
            cache_capacity: header.cache_capacity,
            blocks,
            dispatch,
        },
        images,
        block_images,
    })
}

/// Convert a guest identity into an image identity with a display name.
pub fn identity_of(guest: GuestIdentity) -> ImageIdentity {
    ImageIdentity {
        hash: guest.hash,
        bias: guest.bias,
        entry: guest.entry,
        map_start: guest.map_start,
        map_end: guest.map_end,
        name: "<main>".to_string(),
        path: None,
    }
}

/// Validate one image-table record.
fn check_image(image: &ImageIdentity) -> Result<(), AotError> {
    if !image.bias.is_multiple_of(4096) {
        return Err(AotError::Malformed("image bias is not page aligned"));
    }
    if !image.entry.is_multiple_of(4) {
        return Err(AotError::Malformed("image entry is not aligned"));
    }
    if !image.map_start.is_multiple_of(4096)
        || !image.map_end.is_multiple_of(4096)
        || image.map_end <= image.map_start
    {
        return Err(AotError::Malformed("image span is not a page range"));
    }
    if image.name.len() > MAX_IMAGE_TEXT
        || image
            .path
            .as_deref()
            .is_some_and(|path| path.len() > MAX_IMAGE_TEXT)
    {
        return Err(AotError::Malformed("image name or path is too long"));
    }
    Ok(())
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("eight bytes"))
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// FNV-1a 64-bit, the format's non-cryptographic integrity hash.
///
/// It detects truncation, version mix-ups and accidental corruption. It is not a signature:
/// a cache file is executable content and must come from a trusted producer.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A bounds-checked little-endian reader over the payload.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes, at: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.at
    }

    fn u8(&mut self) -> Result<u8, AotError> {
        let byte = *self
            .bytes
            .get(self.at)
            .ok_or(AotError::Truncated("payload"))?;
        self.at += 1;
        Ok(byte)
    }

    fn u16(&mut self) -> Result<u16, AotError> {
        let bytes = self.bytes(2)?;
        Ok(u16::from_le_bytes(bytes.try_into().expect("two bytes")))
    }

    fn u32(&mut self) -> Result<u32, AotError> {
        let bytes = self.bytes(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("four bytes")))
    }

    fn u64(&mut self) -> Result<u64, AotError> {
        let bytes = self.bytes(8)?;
        Ok(u64::from_le_bytes(bytes.try_into().expect("eight bytes")))
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], AotError> {
        let end = self
            .at
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or(AotError::Truncated("payload"))?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn skip(&mut self, len: usize) -> Result<(), AotError> {
        self.bytes(len).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_t1::{BlockKind, CachedBlock, ChainPatch, DispatchEntry};

    fn identity() -> GuestIdentity {
        GuestIdentity {
            hash: 0x1234,
            bias: 0x1_0000,
            entry: 0x1_0080,
            map_start: 0x1_0000,
            map_end: 0x2_0000,
        }
    }

    fn library() -> ImageIdentity {
        ImageIdentity {
            hash: 0x5678,
            bias: 0x30_0000,
            entry: 0x30_0100,
            map_start: 0x30_0000,
            map_end: 0x31_0000,
            name: "libc.so.6".into(),
            path: Some("/usr/lib/libc.so.6".into()),
        }
    }

    fn images() -> Vec<ImageIdentity> {
        vec![crate::identity_of(identity()), library()]
    }

    fn image() -> CacheImage {
        CacheImage {
            cache_base: 0x8000_0000,
            cache_capacity: 1 << 20,
            blocks: vec![CachedBlock {
                guest_pc: 0x1_0040,
                guest_bytes: 8,
                offset: 0,
                code_len: 16,
                body_offset: 0,
                kind: BlockKind::Branch,
                guest_words: 0xabcd_ef01_2345_6789,
                call_target: None,
                sites: vec![ChainPatch {
                    target_pc: 0x1_0048,
                    offset: 4,
                }],
                fault_sites: Vec::new(),
                code: vec![0x90; 16],
            }],
            dispatch: vec![DispatchEntry {
                guest_pc: 0x1_0040,
                offset: 0,
            }],
        }
    }

    /// A main-image caller, a library callee, and the shared image table.
    fn two_image() -> CacheImage {
        let mut image = image();
        image.blocks[0].call_target = Some(0x30_0040);
        image.blocks[0].sites.clear();
        image.blocks.push(CachedBlock {
            guest_pc: 0x30_0040,
            guest_bytes: 8,
            offset: 32,
            code_len: 16,
            body_offset: 0,
            kind: BlockKind::Branch,
            guest_words: 0x1122_3344_5566_7788,
            call_target: None,
            sites: Vec::new(),
            fault_sites: Vec::new(),
            code: vec![0x90; 16],
        });
        image.dispatch.push(DispatchEntry {
            guest_pc: 0x30_0040,
            offset: 32,
        });
        image
    }

    #[test]
    fn round_trip_with_an_image_table() {
        let bytes = encode_image(&two_image(), 7, 9, identity(), &images()).unwrap();
        let header = decode_header(&bytes).unwrap();
        assert_eq!(header.version, FORMAT_VERSION);
        assert_eq!(header.block_count, 2);
        assert_eq!(header.image_count, 2);
        let decoded = decode_image(&bytes).unwrap();
        assert_eq!(decoded.header, header);
        assert_eq!(decoded.image, two_image());
        assert_eq!(decoded.images, images());
        assert_eq!(decoded.block_images, vec![0, 1]);
    }

    #[test]
    fn rejects_bad_magic_version_and_arch() {
        let bytes = encode_image(&image(), 7, 9, identity(), &images()).unwrap();
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(matches!(decode_image(&bad), Err(AotError::BadMagic)));

        let mut bad = bytes.clone();
        bad[8..12].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
        assert!(matches!(
            decode_image(&bad),
            Err(AotError::UnsupportedVersion(_))
        ));

        let mut bad = bytes.clone();
        bad[12..16].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(decode_image(&bad), Err(AotError::WrongArch(2))));
    }

    #[test]
    fn rejects_corruption_truncation_and_trailing_bytes() {
        let bytes = encode_image(&image(), 7, 9, identity(), &images()).unwrap();
        let mut corrupt = bytes.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0x55;
        assert!(matches!(
            decode_image(&corrupt),
            Err(AotError::RosterMismatch)
        ));

        let short = &bytes[..bytes.len() - 1];
        assert!(matches!(decode_image(short), Err(AotError::Malformed(_))));

        let mut long = bytes.clone();
        long.push(0);
        assert!(matches!(decode_image(&long), Err(AotError::Malformed(_))));
    }

    #[test]
    fn rejects_inconsistent_dispatch() {
        let mut image = image();
        image.dispatch[0].offset = 8;
        assert!(encode_image(&image, 7, 9, identity(), &images()).is_err());
    }

    /// Rewrite the roster hash after a test mutates the payload.
    fn reseal(bytes: &mut [u8]) {
        let hash = fnv1a(&bytes[HEADER_LEN..]);
        bytes[48..56].copy_from_slice(&hash.to_le_bytes());
    }

    /// Byte offset of the first block record's image index.
    fn first_block_image_index(images: &[ImageIdentity]) -> usize {
        let table = 4 + images
            .iter()
            .map(|image| {
                IMAGE_RECORD_LEN + image.name.len() + image.path.as_deref().unwrap_or("").len()
            })
            .sum::<usize>();
        HEADER_LEN + table + 34
    }

    #[test]
    fn rejects_a_block_that_names_an_unknown_image() {
        let mut bytes = encode_image(&image(), 7, 9, identity(), &images()).unwrap();
        let at = first_block_image_index(&images());
        bytes[at..at + 2].copy_from_slice(&999u16.to_le_bytes());
        reseal(&mut bytes);
        assert!(matches!(
            decode_image(&bytes),
            Err(AotError::Malformed("block names an unknown image"))
        ));
    }

    #[test]
    fn rejects_a_corrupt_image_record() {
        // An image name that is not UTF-8 must be refused even with a valid roster hash.
        let mut bytes = encode_image(&image(), 7, 9, identity(), &images()).unwrap();
        let name_at = HEADER_LEN + 4 + IMAGE_RECORD_LEN;
        bytes[name_at] = 0xff;
        reseal(&mut bytes);
        assert!(matches!(
            decode_image(&bytes),
            Err(AotError::Malformed("image name is not UTF-8"))
        ));

        // An image count that disagrees with the header is refused too.
        let mut bytes = encode_image(&image(), 7, 9, identity(), &images()).unwrap();
        bytes[112..116].copy_from_slice(&7u32.to_le_bytes());
        assert!(matches!(decode_image(&bytes), Err(AotError::Malformed(_))));
    }

    #[test]
    fn a_header_that_disagrees_with_the_image_table_is_refused() {
        let mut bytes = encode_image(&image(), 7, 9, identity(), &images()).unwrap();
        bytes[72..80].copy_from_slice(&0x9999u64.to_le_bytes());
        assert!(matches!(decode_image(&bytes), Err(AotError::Malformed(_))));
    }
}
