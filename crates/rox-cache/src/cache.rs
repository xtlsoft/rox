//! The double-mapped code cache: bump allocation, atomic patching and epoch reclamation.
//!
//! Layout follows the plan: the writable view starts at the cache base, and the executable
//! view is the same file mapped at base + capacity. A code offset is therefore valid in
//! both views, and two offsets that never overlap in the allocator never alias.
//!
//! Allocation is a bump pointer plus a first-fit free list of blocks reclaimed by
//! [Cache::reclaim]. Patching a chain or an inline literal is [Cache::patch_u32], a single
//! aligned atomic release store through the writable view, which the executable view sees
//! without any flush.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::PAGE_SIZE;
use crate::epoch::{Epoch, EpochClock, Participant};
use crate::error::CacheError;
use crate::region::DoubleMapped;

/// Bytes left over from a reclaimed block after satisfying an allocation. Smaller
/// remainders stay with the allocation instead of becoming unusable free-list entries.
const MIN_SPLIT: usize = 16;

/// Threads that may register with a cache created by [Cache::new].
pub(crate) const MAX_PARTICIPANTS: usize = 64;

/// A half-open byte range inside the cache: [start, end).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Block {
    /// First byte offset.
    pub start: usize,
    /// One past the last byte offset.
    pub end: usize,
}

impl Block {
    /// Build a block. Panics in debug builds if it is inverted.
    pub const fn new(start: usize, end: usize) -> Self {
        debug_assert!(start <= end);
        Block { start, end }
    }

    /// Length in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.end - self.start
    }

    /// True when the block covers no bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// True when offset lies in [start, end).
    #[inline]
    pub const fn contains(&self, offset: usize) -> bool {
        offset >= self.start && offset < self.end
    }

    /// True when the block and other overlap at all.
    #[inline]
    pub const fn overlaps(&self, other: &Block) -> bool {
        self.start < other.end && other.start < self.end
    }
}

#[derive(Debug)]
struct Retired {
    block: Block,
    epoch: Epoch,
}

/// An executable code region with a writable alias.
#[derive(Debug)]
pub struct Cache {
    mapping: DoubleMapped,
    capacity: usize,
    bump: usize,
    free: Vec<Block>,
    retired: Vec<Retired>,
    clock: EpochClock,
}

impl Cache {
    /// Create a cache of at least capacity bytes at the architectural code base
    /// ([crate::layout::CACHE_BASE]).
    pub fn new(capacity: usize) -> Result<Self, CacheError> {
        Self::new_at(crate::layout::CACHE_BASE, capacity)
    }

    /// Create a cache at an explicit base. Used by tests and by alternative address-space
    /// layouts; production code wants [Cache::new].
    ///
    /// The base must be page aligned and both views must stay addressable with a u32 code
    /// address, because the shadow map stores code addresses as u32.
    pub fn new_at(base: u64, capacity: usize) -> Result<Self, CacheError> {
        if capacity == 0 {
            return Err(CacheError::ZeroSize);
        }
        if !base.is_multiple_of(PAGE_SIZE as u64) {
            return Err(CacheError::BadAlignment(base as usize));
        }
        let capacity = page_align(capacity).ok_or(CacheError::Unsupported)?;
        let total = capacity.checked_mul(2).ok_or(CacheError::OutOfSpace {
            requested: capacity,
            available: 0,
        })?;
        let end = base.checked_add(total as u64).ok_or(CacheError::BadRange {
            offset: base as usize,
            len: total,
        })?;
        if end > (u32::MAX as u64) + 1 {
            // Code addresses are stored as u32 in the shadow map; both views must fit.
            return Err(CacheError::BadRange {
                offset: base as usize,
                len: total,
            });
        }
        let mapping = DoubleMapped::new_at(base, capacity)?;
        Ok(Cache {
            mapping,
            capacity,
            bump: 0,
            free: Vec::new(),
            retired: Vec::new(),
            clock: EpochClock::new(MAX_PARTICIPANTS),
        })
    }

    /// Size of one view in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes handed out by the bump allocator so far (the high-water mark).
    #[inline]
    pub fn used(&self) -> usize {
        self.bump
    }

    /// Host address of the writable view.
    #[inline]
    pub fn rw_addr(&self) -> u64 {
        self.mapping.rw() as u64
    }

    /// Host address of the executable view.
    #[inline]
    pub fn rx_addr(&self) -> u64 {
        self.mapping.rx() as u64
    }

    /// The executable address of a code offset, in the form the shadow map stores.
    ///
    /// Fails when the offset is outside the region. The result always fits in a u32
    /// because the constructor rejects regions that do not.
    pub fn code_addr(&self, offset: usize) -> Result<u32, CacheError> {
        if offset >= self.capacity {
            return Err(CacheError::BadRange { offset, len: 1 });
        }
        Ok((self.rx_addr() as usize + offset) as u32)
    }

    /// The reclamation clock. Register guest threads with [EpochClock::register] and call
    /// [EpochClock::safepoint] when they reach one.
    #[inline]
    pub fn epochs(&self) -> &EpochClock {
        &self.clock
    }

    /// Claim a participant slot for a thread that may execute cached code.
    pub fn register_participant(&self) -> Option<Participant> {
        self.clock.register()
    }

    /// Allocate size bytes aligned to align, returning a code offset.
    ///
    /// Reclaimed blocks are preferred over the bump pointer, best fit first; call
    /// [Cache::reclaim] after a safepoint sweep to make retired blocks available. Memory from a
    /// reclaimed block still contains the old code: emit over the whole block and only
    /// then publish an entry point to it (through [Cache::patch_u32] or the shadow map).
    pub fn alloc(&mut self, size: usize, align: usize) -> Result<usize, CacheError> {
        if size == 0 {
            return Err(CacheError::ZeroSize);
        }
        if !align.is_power_of_two() {
            return Err(CacheError::BadAlignment(align));
        }
        if size > self.capacity {
            return Err(CacheError::OutOfSpace {
                requested: size,
                available: self.capacity,
            });
        }
        if let Some(offset) = self.alloc_from_free(size, align) {
            return Ok(offset);
        }

        let start = align_up(self.bump, align).ok_or(CacheError::OutOfSpace {
            requested: size,
            available: 0,
        })?;
        let end = start.checked_add(size).ok_or(CacheError::OutOfSpace {
            requested: size,
            available: 0,
        })?;
        if end > self.capacity {
            return Err(CacheError::OutOfSpace {
                requested: size,
                available: self.capacity.saturating_sub(self.bump),
            });
        }
        self.bump = end;
        Ok(start)
    }

    /// First-fit (least waste) allocation out of reclaimed blocks.
    fn alloc_from_free(&mut self, size: usize, align: usize) -> Option<usize> {
        let mut best: Option<(usize, usize, usize)> = None; // (index, start, waste)
        for (index, block) in self.free.iter().enumerate() {
            let Some(start) = align_up(block.start, align) else {
                continue;
            };
            let Some(end) = start.checked_add(size) else {
                continue;
            };
            if end > block.end {
                continue;
            }
            let waste = (start - block.start) + (block.end - end);
            let better = match best {
                None => true,
                Some((_, _, best_waste)) => waste < best_waste,
            };
            if better {
                best = Some((index, start, waste));
            }
        }

        let (index, start, _) = best?;
        let block = self.free.swap_remove(index);
        let end = start + size;
        if start > block.start {
            // Alignment padding before the allocation stays available.
            self.free.push(Block::new(block.start, start));
        }
        if block.end - end >= MIN_SPLIT {
            self.free.push(Block::new(end, block.end));
        }
        Some(start)
    }

    /// Emit code into an allocated block.
    ///
    /// The caller is responsible for writing the whole block before publishing any entry
    /// point to it; publishing means [Cache::patch_u32] on a previously published stub or
    /// storing a code address into the [crate::ShadowMap].
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), CacheError> {
        let end = offset
            .checked_add(bytes.len())
            .ok_or(CacheError::BadRange {
                offset,
                len: bytes.len(),
            })?;
        if end > self.capacity {
            return Err(CacheError::BadRange {
                offset,
                len: bytes.len(),
            });
        }
        // SAFETY: offset..end is inside the writable view, which is exactly capacity bytes
        // and cannot overlap the returned slice because the borrow of self is exclusive.
        let destination =
            unsafe { core::slice::from_raw_parts_mut(self.mapping.rw().add(offset), bytes.len()) };
        destination.copy_from_slice(bytes);
        Ok(())
    }

    /// Read-only access to the writable view.
    ///
    /// Do not hold the returned slice across a concurrent [Cache::patch_u32]; use
    /// [Cache::read_u32] for that case.
    pub fn bytes_rw(&self, offset: usize, len: usize) -> Result<&[u8], CacheError> {
        self.view(self.mapping.rw() as *const u8, offset, len)
    }

    /// Read-only access to the executable view, for tests and for verifying that both
    /// views alias the same pages.
    pub fn bytes_rx(&self, offset: usize, len: usize) -> Result<&[u8], CacheError> {
        self.view(self.mapping.rx(), offset, len)
    }

    fn view(&self, base: *const u8, offset: usize, len: usize) -> Result<&[u8], CacheError> {
        let end = offset
            .checked_add(len)
            .ok_or(CacheError::BadRange { offset, len })?;
        if end > self.capacity {
            return Err(CacheError::BadRange { offset, len });
        }
        // SAFETY: offset..end is inside the view, which is valid for reads for the whole
        // capacity. The returned slice borrows self, so the region outlives it.
        Ok(unsafe { core::slice::from_raw_parts(base.add(offset), len) })
    }

    /// Atomically patch one 32-bit word of already-allocated code.
    ///
    /// This is the chaining primitive: an aligned release store through the writable view
    /// becomes visible to the executable view without mprotect or an instruction cache
    /// flush on x86-64.
    pub fn patch_u32(&self, offset: usize, value: u32) -> Result<(), CacheError> {
        if !offset.is_multiple_of(4) || offset.checked_add(4).is_none_or(|end| end > self.bump) {
            return Err(CacheError::BadRange { offset, len: 4 });
        }
        // SAFETY: offset is 4-byte aligned and inside the allocated part of the writable
        // view, so the pointer is a valid AtomicU32 for the lifetime of the cache. The
        // atomic store is safe to race with the executable view reading the same word.
        let slot = unsafe { &*(self.mapping.rw().add(offset) as *const AtomicU32) };
        slot.store(value, Ordering::Release);
        Ok(())
    }

    /// Atomically replace the two bytes at `offset` while other threads may be executing them.
    ///
    /// Returns `Ok(false)` without writing when the two bytes lie in different cache lines:
    /// only a store inside one line is a single atomic update for a core that is fetching
    /// the bytes as code. The caller makes the two bytes a whole instruction (a short jump),
    /// so a thread sees either the old instruction stream or the new one.
    pub fn patch_u16(&self, offset: usize, value: [u8; 2]) -> Result<bool, CacheError> {
        if offset.checked_add(2).is_none_or(|end| end > self.bump) {
            return Err(CacheError::BadRange { offset, len: 2 });
        }
        // The mapping is page aligned, so the offset decides the cache line.
        if offset % 64 == 63 {
            return Ok(false);
        }
        // SAFETY: the two bytes are inside the allocated part of the writable view. The
        // unaligned 16-bit store is one `mov` that stays inside a cache line, which is
        // atomic for every other core, like the aligned store of `patch_u32`.
        unsafe {
            self.mapping
                .rw()
                .add(offset)
                .cast::<u16>()
                .write_unaligned(u16::from_le_bytes(value));
        }
        Ok(true)
    }

    /// Read back a 32-bit word patched into the writable view.
    pub fn read_u32(&self, offset: usize) -> Result<u32, CacheError> {
        if !offset.is_multiple_of(4) || offset.checked_add(4).is_none_or(|end| end > self.bump) {
            return Err(CacheError::BadRange { offset, len: 4 });
        }
        // SAFETY: same reasoning as patch_u32.
        let slot = unsafe { &*(self.mapping.rw().add(offset) as *const AtomicU32) };
        Ok(slot.load(Ordering::Acquire))
    }

    /// Retire [offset, offset + len) until a grace period passes.
    ///
    /// Guest-visible invalidation is two steps: clear the shadow-map targets that point
    /// into the range ([crate::ShadowMap::clear_range]) so no new dispatch can enter it,
    /// then retire the code here so it is not reused until every thread has passed a
    /// safepoint.
    ///
    /// The range must be allocated and not already retired. Returns the epoch the range
    /// was retired at; [Cache::reclaim] frees it once every registered participant has
    /// published a safepoint at or after that epoch.
    pub fn invalidate(&mut self, offset: usize, len: usize) -> Result<Epoch, CacheError> {
        if len == 0 {
            return Err(CacheError::ZeroSize);
        }
        let end = offset
            .checked_add(len)
            .ok_or(CacheError::BadRange { offset, len })?;
        if end > self.bump {
            return Err(CacheError::BadRange { offset, len });
        }
        let block = Block::new(offset, end);
        if self
            .retired
            .iter()
            .any(|entry| entry.block.overlaps(&block))
            || self.free.iter().any(|entry| entry.overlaps(&block))
        {
            return Err(CacheError::BadRange { offset, len });
        }
        let epoch = self.clock.advance();
        self.retired.push(Retired { block, epoch });
        Ok(epoch)
    }

    /// Move all retired ranges whose grace period has passed onto the free list.
    ///
    /// Returns the number of bytes reclaimed. Call this after a safepoint sweep, or from
    /// the translation thread whenever it allocates.
    pub fn reclaim(&mut self) -> usize {
        let mut freed = 0;
        let mut index = 0;
        while index < self.retired.len() {
            if self.clock.is_reclaimable(self.retired[index].epoch) {
                let retired = self.retired.swap_remove(index);
                freed += retired.block.len();
                self.free.push(retired.block);
            } else {
                index += 1;
            }
        }
        freed
    }

    /// Bytes retired but not yet reclaimed.
    pub fn pending_bytes(&self) -> usize {
        self.retired.iter().map(|entry| entry.block.len()).sum()
    }

    /// Bytes on the free list.
    pub fn free_bytes(&self) -> usize {
        self.free.iter().map(|block| block.len()).sum()
    }

    /// Forget every allocation: the next [Cache::alloc] starts at offset zero again.
    ///
    /// This is the allocator half of a full code-cache flush (qemu's `tb_flush`). The caller
    /// must guarantee that no thread executes code in the cache and that nothing still holds
    /// an address into it: every translator table, chain patch, dispatch entry and host
    /// return address that points into the old code has to be dropped first. The bytes stay
    /// mapped (and committed) and are overwritten by the next translations.
    pub fn reset(&mut self) {
        self.bump = 0;
        self.free.clear();
        self.retired.clear();
    }

    /// Give this cache a fresh, private backing file at the same addresses and
    /// [reset](Cache::reset) it.
    ///
    /// A host fork child shares the parent's code memfd; it calls this before translating so
    /// its blocks never overwrite the parent's. The same contract as [Cache::reset] applies.
    pub fn renew(&mut self) -> Result<(), CacheError> {
        self.mapping.renew()?;
        self.reset();
        Ok(())
    }
}

/// Round value up to a multiple of align (a power of two), or None on overflow.
#[inline]
fn align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    value
        .checked_add(align - 1)
        .map(|value| value & !(align - 1))
}

/// Round size up to a whole number of pages, or None on overflow.
#[inline]
fn page_align(size: usize) -> Option<usize> {
    size.checked_add(PAGE_SIZE - 1)
        .map(|value| value & !(PAGE_SIZE - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = PAGE_SIZE;

    fn cache_at(base: u64, capacity: usize) -> Cache {
        match Cache::new_at(base, capacity) {
            Ok(cache) => cache,
            Err(error) => panic!("cache at {base:#x} with {capacity} bytes: {error}"),
        }
    }

    #[test]
    fn alloc_is_aligned_and_sequential() {
        let mut cache = cache_at(0x9000_0000, 4 * PAGE);
        let a = cache.alloc(24, 8).unwrap();
        assert_eq!(a, 0, "first allocation starts at the base of the region");
        let b = cache.alloc(8, 64).unwrap();
        assert_eq!(b % 64, 0);
        assert!(b >= a + 24);
        let c = cache.alloc(1, 1).unwrap();
        assert_eq!(c, b + 8);
        assert_eq!(cache.used(), c + 1);
    }

    #[test]
    fn zero_size_and_bad_alignment_are_errors() {
        let mut cache = cache_at(0x9020_0000, PAGE);
        assert_eq!(cache.alloc(0, 8), Err(CacheError::ZeroSize));
        assert_eq!(cache.alloc(8, 3), Err(CacheError::BadAlignment(3)));
        assert_eq!(cache.alloc(8, 0), Err(CacheError::BadAlignment(0)));
        assert_eq!(
            Cache::new_at(0x9020_0000, 0).err(),
            Some(CacheError::ZeroSize)
        );
        assert_eq!(
            Cache::new_at(0x9020_0001, PAGE).err(),
            Some(CacheError::BadAlignment(0x9020_0001))
        );
    }

    #[test]
    fn out_of_space_reports_available_bytes() {
        let mut cache = cache_at(0x9040_0000, 64 * 1024);
        let first = cache.alloc(48 * 1024, 16).unwrap();
        let error = cache.alloc(64 * 1024, 16).unwrap_err();
        match error {
            CacheError::OutOfSpace {
                requested,
                available,
            } => {
                assert_eq!(requested, 64 * 1024);
                assert!(available <= 64 * 1024 - 48 * 1024);
            }
            other => panic!("unexpected error {other:?}"),
        }
        // The failed allocation must not have advanced the bump pointer.
        assert_eq!(cache.used(), first + 48 * 1024);
    }

    #[test]
    fn both_views_alias_the_same_pages() {
        let cache = cache_at(0x9060_0000, 4 * PAGE);
        assert_eq!(cache.rx_addr(), cache.rw_addr() + cache.capacity() as u64);
        let mut cache = cache;
        let offset = cache.alloc(16, 16).unwrap();
        cache.write(offset, b"rox-code-cache!").unwrap();
        assert_eq!(cache.bytes_rw(offset, 15).unwrap(), b"rox-code-cache!");
        assert_eq!(cache.bytes_rx(offset, 15).unwrap(), b"rox-code-cache!");
    }

    #[test]
    fn patch_is_visible_through_both_views() {
        let mut cache = cache_at(0x9080_0000, 4 * PAGE);
        let offset = cache.alloc(8, 4).unwrap();
        cache.write(offset, &[0u8; 8]).unwrap();
        // A chain stub starts as a jump to the slow path.
        cache.patch_u32(offset, 0xe900_0000).unwrap();
        assert_eq!(cache.read_u32(offset).unwrap(), 0xe900_0000);
        let rx = cache.bytes_rx(offset, 4).unwrap();
        assert_eq!(u32::from_le_bytes(rx.try_into().unwrap()), 0xe900_0000);
        // Misaligned and out-of-allocated-range patches are rejected.
        assert!(cache.patch_u32(offset + 2, 0).is_err());
        assert!(cache.patch_u32(offset + 8, 0).is_err());
    }

    #[test]
    fn a_two_byte_patch_stays_inside_one_cache_line() {
        let mut cache = cache_at(0x9090_0000, 4 * PAGE);
        let offset = cache.alloc(128, 64).unwrap();
        cache.write(offset, &[0x90u8; 128]).unwrap();
        // Anywhere inside a line, at an odd or an even offset: the two bytes are replaced.
        for at in [0usize, 1, 31, 62] {
            assert!(cache.patch_u16(offset + at, [0xeb, 0x10]).unwrap());
            assert_eq!(cache.bytes_rx(offset + at, 2).unwrap(), [0xeb, 0x10]);
        }
        // The last byte of a line and the first of the next cannot change together.
        assert!(!cache.patch_u16(offset + 63, [0xeb, 0x10]).unwrap());
        assert_eq!(cache.bytes_rx(offset + 63, 2).unwrap(), [0x10, 0x90]);
        // Past the allocated part of the cache.
        assert!(cache.patch_u16(offset + 127, [0, 0]).is_err());
    }

    #[test]
    fn epoch_gates_reclamation() {
        let mut cache = cache_at(0x90a0_0000, 8 * PAGE);
        let participant = cache.register_participant().expect("participant slot");
        let offset = cache.alloc(100, 4).unwrap();
        let epoch = cache.invalidate(offset, 100).unwrap();
        assert_eq!(cache.pending_bytes(), 100);
        assert_eq!(cache.reclaim(), 0, "the grace period has not started");
        assert_eq!(cache.epochs().observed(participant), Epoch(0));
        cache.epochs().safepoint(participant);
        assert_eq!(cache.epochs().observed(participant), epoch);
        assert_eq!(cache.reclaim(), 100);
        assert_eq!(cache.pending_bytes(), 0);
        assert!(cache.free_bytes() >= 100);

        // The reclaimed block is reused before the bump pointer grows.
        let before = cache.used();
        let reused = cache.alloc(100, 4).unwrap();
        assert_eq!(reused, offset);
        assert_eq!(cache.used(), before);
    }

    #[test]
    fn invalidate_rejects_bad_and_overlapping_ranges() {
        let mut cache = cache_at(0x90c0_0000, 8 * PAGE);
        let offset = cache.alloc(64, 16).unwrap();
        assert_eq!(cache.invalidate(offset, 0), Err(CacheError::ZeroSize));
        assert!(matches!(
            cache.invalidate(offset, 65),
            Err(CacheError::BadRange { .. })
        ));
        cache.invalidate(offset, 32).unwrap();
        assert!(matches!(
            cache.invalidate(offset + 16, 16),
            Err(CacheError::BadRange { .. })
        ));
        cache.invalidate(offset + 32, 32).unwrap();
    }

    #[test]
    fn small_one_mib_region_at_the_architectural_base() {
        let mut cache = Cache::new(1 << 20).expect("1 MiB code cache");
        assert_eq!(cache.capacity(), 1 << 20);
        assert_eq!(cache.rw_addr(), crate::layout::CACHE_BASE);
        assert!(cache.rx_addr() >= crate::layout::CACHE_BASE);
        assert!(cache.rx_addr() + cache.capacity() as u64 <= crate::layout::CACHE_END);
        let offset = cache.alloc(4096, 4096).unwrap();
        let addr = cache.code_addr(offset).unwrap();
        assert_eq!(addr as u64, cache.rx_addr());
        assert!(u64::from(addr) < u64::from(u32::MAX));
        cache.write(offset, &[0xcc; 4096]).unwrap();
    }

    #[test]
    fn reset_reuses_the_region_from_offset_zero() {
        let mut cache = cache_at(0x9100_0000, 4 * PAGE);
        let first = cache.alloc(3 * PAGE, 16).unwrap();
        assert!(cache.alloc(2 * PAGE, 16).is_err(), "the region is full");
        cache.reset();
        assert_eq!(cache.used(), 0);
        let again = cache.alloc(2 * PAGE, 16).unwrap();
        assert_eq!(again, first, "a reset cache allocates from the base again");
    }

    #[test]
    fn renew_detaches_from_the_old_backing_file() {
        let mut cache = cache_at(0x9120_0000, 4 * PAGE);
        let offset = cache.alloc(16, 16).unwrap();
        cache.write(offset, b"old-code-bytes!!").unwrap();
        // A second mapping of the old file, standing in for the parent after a host fork,
        // would keep seeing the old bytes; here it is enough that the new file is empty.
        cache.renew().unwrap();
        assert_eq!(cache.used(), 0);
        assert_eq!(cache.bytes_rx(0, 16).unwrap(), &[0u8; 16]);
        let offset = cache.alloc(16, 16).unwrap();
        cache.write(offset, b"new-code-bytes!!").unwrap();
        assert_eq!(cache.bytes_rx(offset, 16).unwrap(), b"new-code-bytes!!");
    }

    #[test]
    fn executable_view_runs_stored_code() {
        let mut cache = cache_at(0x90e0_0000, 4 * PAGE);
        let offset = cache.alloc(16, 16).unwrap();
        // xor eax, eax; ret  == 31 c0 c3
        cache.write(offset, &[0x31, 0xc0, 0xc3]).unwrap();
        let entry = cache.rx_addr() + offset as u64;
        // SAFETY: the three bytes above are a complete function returning 0 in RAX with the
        // SysV C ABI, just written and mapped executable, and the call/return stack is
        // untouched by the callee.
        let f: extern "C" fn() -> u32 = unsafe { core::mem::transmute(entry as usize) };
        assert_eq!(f(), 0);
    }
}
