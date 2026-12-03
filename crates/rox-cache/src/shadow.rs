//! The shadow dispatch map at [1 GiB, 2 GiB): one u32 code address per 4-byte guest
//! instruction slot of the low code zone.
//!
//! docs/design/01 section 5.2: every guest indirect site ends in a per-site host indirect
//! jump that indexes this table with the guest target PC. The whole map is reserved
//! PROT_NONE, so the first guest branch into an untranslated page faults. The fault
//! handler fills that entire page with miss-stub addresses and then publishes real targets
//! with [ShadowMap::set_target]. The range check is mandatory: without it a wild target
//! would index arbitrary memory and become a host jump target.
//!
//! Entry i covers guest PC i * 4. A page therefore covers 1024 instruction slots, which is
//! exactly one 4 KiB host page of table entries for one 4 KiB page of guest code.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use crate::PAGE_SIZE;
use crate::error::CacheError;

/// An executable code address as stored in the shadow map.
///
/// Code addresses are absolute low-32-bit host addresses; the code cache lives below 4 GiB
/// precisely so that one u32 load can feed a host indirect jump.
pub type CodeAddr = u32;

/// Value stored for a slot with no translation. Zero is not a valid code address because
/// the cache never maps at address zero.
pub const NO_TARGET: CodeAddr = 0;

const ABSENT: u8 = 0;
const FILLING: u8 = 1;
const READY: u8 = 2;

/// Slots per table page: one per 4-byte guest instruction in a 4 KiB guest page.
pub const SLOTS_PER_PAGE: usize = PAGE_SIZE / 4;

/// The dispatch table.
#[derive(Debug)]
pub struct ShadowMap {
    base: u64,
    len: usize,
    /// One state byte per table page: absent, filling or ready.
    pages: Vec<AtomicU8>,
}

impl ShadowMap {
    /// Reserve the architectural shadow range [crate::layout::SHADOW_BASE,
    /// crate::layout::SHADOW_END).
    pub fn new() -> Result<Self, CacheError> {
        Self::with_base(crate::layout::SHADOW_BASE)
    }

    /// Reserve a table of the architectural size at an explicit page-aligned base.
    ///
    /// Only [ShadowMap::new] produces a table generated code can use, because the
    /// dispatch sequence hard-codes the architectural base. The explicit form exists for
    /// tests and for address-space layouts that relocate the whole zone.
    pub fn with_base(base: u64) -> Result<Self, CacheError> {
        if !base.is_multiple_of(PAGE_SIZE as u64) {
            return Err(CacheError::BadAlignment(base as usize));
        }
        let len = (crate::layout::SHADOW_END - crate::layout::SHADOW_BASE) as usize;
        let reserved = reserve_table(base, len)?;
        if reserved != base {
            // The kernel ignored the requested address; release it rather than leak.
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            {
                let _ = crate::linux::munmap(reserved, len);
            }
            return Err(CacheError::Unsupported);
        }
        let page_count = len / PAGE_SIZE;
        let mut pages = Vec::with_capacity(page_count);
        for _ in 0..page_count {
            pages.push(AtomicU8::new(ABSENT));
        }
        Ok(ShadowMap { base, len, pages })
    }

    /// Base address of the table.
    #[inline]
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Length of the table in bytes. A table is never empty; it always covers the whole
    /// shadow range.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.len
    }

    /// Number of table pages that have been filled.
    pub fn filled_pages(&self) -> usize {
        self.pages
            .iter()
            .filter(|state| state.load(Ordering::Acquire) == READY)
            .count()
    }

    /// True when pc is inside the covered guest code zone and 4-byte aligned.
    #[inline]
    pub fn covers(&self, pc: u64) -> bool {
        pc < crate::layout::CODE_END && pc.is_multiple_of(4)
    }

    /// True when the table page for pc has been filled with miss stubs.
    pub fn is_filled(&self, pc: u64) -> bool {
        let Some(index) = self.page_index(pc) else {
            return false;
        };
        self.pages[index].load(Ordering::Acquire) == READY
    }

    /// The host address of the u32 slot for pc, if pc is covered.
    pub fn entry_addr(&self, pc: u64) -> Option<u64> {
        if !self.covers(pc) {
            return None;
        }
        Some(self.base + (pc >> 2) * 4)
    }

    /// Fill the table page containing pc with miss, then mark it ready.
    ///
    /// Returns true when this call filled the page and false when another call (or thread)
    /// had already done so. Existing targets are never overwritten: callers fill exactly
    /// once per page, from the page-fault handler that observed the PROT_NONE page.
    pub fn fill_page(&self, pc: u64, miss: CodeAddr) -> Result<bool, CacheError> {
        let index = self.page_index(pc).ok_or(CacheError::BadPc(pc))?;
        loop {
            match self.pages[index].load(Ordering::Acquire) {
                READY => return Ok(false),
                FILLING => core::hint::spin_loop(),
                _ => {
                    if self.pages[index]
                        .compare_exchange(ABSENT, FILLING, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        break;
                    }
                }
            }
        }

        let page_addr = self.base + (pc & !(PAGE_SIZE as u64 - 1));
        match map_table_page(page_addr) {
            Ok(()) => {}
            Err(error) => {
                self.pages[index].store(ABSENT, Ordering::Release);
                return Err(error);
            }
        }
        for slot in 0..SLOTS_PER_PAGE {
            // SAFETY: the page was just mapped read-write at page_addr, which is page
            // aligned, and slot is in 0..SLOTS_PER_PAGE, so this 4-byte slot is inside the
            // page and naturally aligned for AtomicU32.
            let entry = unsafe { &*((page_addr + (slot * 4) as u64) as *const AtomicU32) };
            entry.store(miss, Ordering::Relaxed);
        }
        self.pages[index].store(READY, Ordering::Release);
        Ok(true)
    }

    /// Publish the translated code address for one guest PC.
    ///
    /// The page must have been filled with miss stubs first; publishing into an unfilled
    /// page would leave the other 1023 slots unmapped.
    pub fn set_target(&self, pc: u64, target: CodeAddr) -> Result<(), CacheError> {
        let index = self.page_index(pc).ok_or(CacheError::BadPc(pc))?;
        if self.pages[index].load(Ordering::Acquire) != READY {
            return Err(CacheError::PageAbsent(pc));
        }
        // SAFETY: the page is READY, hence mapped read-write and filled, and pc is covered
        // and aligned, so this slot is inside it and 4-byte aligned.
        let entry = unsafe { &*((self.base + (pc >> 2) * 4) as *const AtomicU32) };
        entry.store(target, Ordering::Release);
        Ok(())
    }

    /// Read the published target for pc, or None when the page is not filled yet.
    pub fn get_target(&self, pc: u64) -> Option<CodeAddr> {
        let index = self.page_index(pc)?;
        if self.pages[index].load(Ordering::Acquire) != READY {
            return None;
        }
        // SAFETY: as in set_target.
        let entry = unsafe { &*((self.base + (pc >> 2) * 4) as *const AtomicU32) };
        Some(entry.load(Ordering::Acquire))
    }

    /// Reset the slots in [from, to) to [NO_TARGET] on pages that are already filled.
    ///
    /// Used by invalidation: the miss stubs stay, the translations go.
    pub fn clear_range(&self, from: u64, to: u64) -> usize {
        if from >= to || from >= crate::layout::CODE_END {
            return 0;
        }
        let end = to.min(crate::layout::CODE_END);
        let mut first = (from >> 2) as usize;
        let last = ((end + 3) >> 2) as usize;
        let mut cleared = 0;
        while first < last {
            let pc = (first as u64) << 2;
            let Some(page) = self.page_index(pc) else {
                first += 1;
                continue;
            };
            if self.pages[page].load(Ordering::Acquire) != READY {
                // Skip the rest of the unfilled page.
                first = ((pc & !(PAGE_SIZE as u64 - 1)) >> 2) as usize + SLOTS_PER_PAGE;
                continue;
            }
            // SAFETY: READY page, slot inside it, 4-byte aligned.
            let entry = unsafe { &*((self.base + (pc >> 2) * 4) as *const AtomicU32) };
            entry.store(NO_TARGET, Ordering::Release);
            cleared += 1;
            first += 1;
        }
        cleared
    }

    #[inline]
    fn page_index(&self, pc: u64) -> Option<usize> {
        if !self.covers(pc) {
            return None;
        }
        Some((pc >> 12) as usize)
    }
}

impl Drop for ShadowMap {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let _ = crate::linux::munmap(self.base, self.len);
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn reserve_table(base: u64, len: usize) -> Result<u64, CacheError> {
    crate::linux::mmap(
        base,
        len,
        crate::linux::PROT_NONE,
        crate::linux::MAP_PRIVATE
            | crate::linux::MAP_ANONYMOUS
            | crate::linux::MAP_NORESERVE
            | crate::linux::MAP_FIXED_NOREPLACE,
        -1,
        0,
    )
    .map_err(|errno| CacheError::Syscall {
        op: "mmap(reserve shadow map)",
        errno,
    })
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn reserve_table(_base: u64, _len: usize) -> Result<u64, CacheError> {
    Err(CacheError::Unsupported)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn map_table_page(page_addr: u64) -> Result<(), CacheError> {
    let mapped = crate::linux::mmap(
        page_addr,
        PAGE_SIZE,
        crate::linux::PROT_READ | crate::linux::PROT_WRITE,
        crate::linux::MAP_PRIVATE | crate::linux::MAP_ANONYMOUS | crate::linux::MAP_FIXED,
        -1,
        0,
    )
    .map_err(|errno| CacheError::Syscall {
        op: "mmap(shadow table page)",
        errno,
    })?;
    if mapped != page_addr {
        return Err(CacheError::Unsupported);
    }
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn map_table_page(_page_addr: u64) -> Result<(), CacheError> {
    Err(CacheError::Unsupported)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guest PC at the start of the low code zone; code is loaded below 1 GiB.
    const PC: u64 = 0x1000_0000;

    fn shadow_at(base: u64) -> ShadowMap {
        match ShadowMap::with_base(base) {
            Ok(map) => map,
            Err(error) => panic!("shadow map at {base:#x}: {error}"),
        }
    }

    #[test]
    fn architectural_range_is_one_gib() {
        let map = ShadowMap::new().expect("shadow map");
        assert_eq!(map.base(), crate::layout::SHADOW_BASE);
        assert_eq!(map.byte_len(), (1 << 30) as usize);
        assert_eq!(map.base(), 1 << 30);
        assert_eq!(map.entry_addr(0), Some(map.base()));
        assert_eq!(map.entry_addr(4), Some(map.base() + 4));
    }

    #[test]
    fn range_and_alignment_checks_are_mandatory() {
        let map = shadow_at(0x2_0000_0000);
        assert_eq!(map.get_target(2), None);
        assert_eq!(map.set_target(2, 0x1234), Err(CacheError::BadPc(2)));
        assert_eq!(
            map.fill_page(crate::layout::CODE_END, 0x1234),
            Err(CacheError::BadPc(crate::layout::CODE_END))
        );
        assert_eq!(map.entry_addr(2), None);
        assert_eq!(map.clear_range(2, 0x100), 0);
    }

    #[test]
    fn fill_page_installs_miss_stubs_for_the_whole_page() {
        let map = shadow_at(0x2_8000_0000);
        let page_pc = PC & !(PAGE_SIZE as u64 - 1);
        assert!(!map.is_filled(page_pc));
        assert_eq!(map.get_target(page_pc), None);
        assert_eq!(map.fill_page(page_pc, 0xdead), Ok(true));
        assert!(map.is_filled(page_pc));
        assert_eq!(map.filled_pages(), 1);
        for off in [0, 4, 1024, PAGE_SIZE as u64 - 4] {
            assert_eq!(map.get_target(page_pc + off), Some(0xdead));
        }
        assert_eq!(map.get_target(page_pc + PAGE_SIZE as u64), None);
        // A second fill never overwrites published targets.
        map.set_target(page_pc + 8, 0xbeef).unwrap();
        assert_eq!(map.fill_page(page_pc, 0x1111), Ok(false));
        assert_eq!(map.get_target(page_pc + 8), Some(0xbeef));
    }

    #[test]
    fn targets_need_a_filled_page() {
        let map = shadow_at(0x3_0000_0000);
        assert_eq!(map.set_target(PC, 0xabc), Err(CacheError::PageAbsent(PC)));
        map.fill_page(PC, NO_TARGET).unwrap();
        map.set_target(PC, 0xabc).unwrap();
        assert_eq!(map.get_target(PC), Some(0xabc));
        assert_eq!(map.get_target(PC + 4), Some(NO_TARGET));
    }

    #[test]
    fn clear_range_resets_slots_across_pages() {
        let map = shadow_at(0x3_8000_0000);
        let page_pc = PC & !(PAGE_SIZE as u64 - 1);
        map.fill_page(page_pc, NO_TARGET).unwrap();
        map.fill_page(page_pc + PAGE_SIZE as u64, NO_TARGET)
            .unwrap();
        map.set_target(page_pc, 0x1000).unwrap();
        map.set_target(page_pc + 4, 0x1004).unwrap();
        map.set_target(page_pc + PAGE_SIZE as u64, 0x2000).unwrap();
        assert_eq!(
            map.clear_range(page_pc, page_pc + PAGE_SIZE as u64 + 4),
            PAGE_SIZE / 4 + 1
        );
        assert_eq!(map.get_target(page_pc), Some(NO_TARGET));
        assert_eq!(map.get_target(page_pc + 4), Some(NO_TARGET));
        assert_eq!(map.get_target(page_pc + PAGE_SIZE as u64), Some(NO_TARGET));
    }

    #[test]
    fn unfilled_pages_are_not_mapped() {
        let map = shadow_at(0x4_0000_0000);
        // Reading an unfilled page through the API is None, never a host fault.
        assert_eq!(map.get_target(0x7fff_f000), None);
        // A different page stays absent even after its neighbour is filled.
        map.fill_page(0x1000_0000, 0x4242).unwrap();
        assert!(!map.is_filled(0x1000_1000));
        assert_eq!(map.get_target(0x1000_1000), None);
    }

    #[test]
    fn targets_can_point_at_code_cache_stubs() {
        // The runtime fills an unfilled page with one miss-stub code address, then patches
        // in per-PC translations. This exercises that contract with real executable memory.
        let mut cache = crate::Cache::new_at(0x8200_0000, 64 * 1024).expect("code cache");
        let miss_offset = cache.alloc(4, 4).unwrap();
        cache.write(miss_offset, &[0xC3]).unwrap(); // ret
        let map = shadow_at(0x5_0000_0000);
        let miss = cache.code_addr(miss_offset).unwrap();
        assert_eq!(map.fill_page(PC, miss), Ok(true));
        assert_eq!(map.get_target(PC + 100 * 4), Some(miss));

        let translated_offset = cache.alloc(4, 4).unwrap();
        cache.write(translated_offset, &[0xC3]).unwrap();
        let target = cache.code_addr(translated_offset).unwrap();
        map.set_target(PC, target).unwrap();
        assert_eq!(map.get_target(PC), Some(target));

        // SAFETY: target addresses a single RET byte just written to the executable view,
        // so the call returns immediately and leaves the host stack balanced.
        let entry: extern "C" fn() = unsafe { core::mem::transmute(target as usize) };
        entry();
    }
}
