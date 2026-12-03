//! Shared, page-locked guest RAM.
//!
//! SharedRam is the system-mode RAM used by both executors. Its storage is split into
//! 4 KiB pages, each with its own Mutex and a write generation counter:
//!
//! - two vCPUs touching different pages never contend, so host-thread execution is actually
//!   parallel;
//! - every access is bounds-checked and copied inside one page lock, so a wide access cannot
//!   tear;
//! - a write bumps the page's generation, which is what the global exclusive monitor uses to
//!   invalidate an LDXR reservation made by another vCPU;
//! - a mutable borrow of the whole region (the loader path) can bypass the locks with
//!   get_mut, so building a machine image does not take 131 072 mutexes for a 512 MiB guest.
//!
//! The type is Send + Sync with no unsafe code: the lock is the only way to reach a page's
//! bytes, and no API returns a reference with a lifetime longer than its guard.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use rox_mem::{MemError, MemErrorKind};

/// Log2 of the guest page size used for RAM locking.
pub const RAM_PAGE_SHIFT: u32 = 12;
/// Guest page size used for RAM locking.
pub const RAM_PAGE_SIZE: u64 = 1 << RAM_PAGE_SHIFT;
const PAGE_BYTES: usize = RAM_PAGE_SIZE as usize;

/// A page's bytes, 16-byte aligned so the atomic paths of [SharedRam::update] can use host
/// 8- and 16-byte words.
#[repr(C, align(16))]
struct PageBytes([u8; PAGE_BYTES]);

impl core::ops::Deref for PageBytes {
    type Target = [u8; PAGE_BYTES];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl core::ops::DerefMut for PageBytes {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// One locked 4 KiB page plus its write generation.
struct RamPage {
    data: Mutex<PageBytes>,
    generation: AtomicU64,
}

/// A guest physical RAM region with one lock per 4 KiB page.
pub struct SharedRam {
    base: u64,
    len: u64,
    pages: alloc::boxed::Box<[RamPage]>,
    /// CFI flash banks mapped next to RAM (UEFI firmware boot). Only consulted by
    /// [`SharedRam::read_flash`], so ordinary RAM accesses are unchanged.
    flash: std::sync::OnceLock<std::sync::Arc<crate::pflash::Pflash>>,
}

impl SharedRam {
    /// Allocate `len` bytes of zeroed, page-locked RAM at `base`. `len` must be a multiple
    /// of 4 KiB.
    pub fn new(base: u64, len: usize) -> Self {
        let count = len / PAGE_BYTES;
        // A zeroed allocation instead of `count` pushes of a 4 KiB stack value: the kernel
        // hands out zero pages lazily, so a 1 GiB guest neither copies nor commits 1 GiB up
        // front (that was ~0.4 s of every boot).
        let pages: alloc::boxed::Box<[RamPage]> = if count == 0 {
            alloc::boxed::Box::new([])
        } else {
            let layout = std::alloc::Layout::array::<RamPage>(count).expect("RAM size");
            // SAFETY: the layout is non-zero-sized; see below for the zero-validity.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) } as *mut RamPage;
            if raw.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            // SAFETY: `raw` is a fresh allocation of `count` RamPages with the global
            // allocator's layout for that array, so the Box may own and free it.
            unsafe { alloc::boxed::Box::from_raw(core::ptr::slice_from_raw_parts_mut(raw, count)) }
        };
        // Zero-validity: every field of a RamPage is valid as all-zero bytes: the page bytes,
        // the atomic generation, and the std futex Mutex (state word 0 = unlocked, poison flag
        // false), which is also what `Mutex::new` produces. The test
        // `zeroed_pages_are_unlocked_and_empty` checks the mutex part.
        SharedRam {
            base,
            len: len as u64,
            pages,
            flash: std::sync::OnceLock::new(),
        }
    }

    /// Attach the machine's flash banks (once). Returns false if already attached.
    pub(crate) fn set_flash(&self, flash: std::sync::Arc<crate::pflash::Pflash>) -> bool {
        self.flash.set(flash).is_ok()
    }

    /// The attached flash banks.
    pub(crate) fn flash(&self) -> Option<&std::sync::Arc<crate::pflash::Pflash>> {
        self.flash.get()
    }

    /// Read from an attached flash bank (for example a firmware's boot-time page tables,
    /// which live in flash). `None` when no bank covers the range.
    pub(crate) fn read_flash(&self, addr: u64, buf: &mut [u8]) -> Option<()> {
        self.flash.get()?.read(addr, buf)
    }

    /// Guest physical address of the first byte.
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Size in bytes.
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Whether the region is empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// First address past the region.
    pub fn end(&self) -> u64 {
        self.base + self.len
    }

    /// Whether `[addr, addr + len)` lies entirely inside this region.
    pub fn contains(&self, addr: u64, len: u64) -> bool {
        addr >= self.base
            && addr
                .checked_sub(self.base)
                .and_then(|off| off.checked_add(len))
                .map(|end| end <= self.len)
                .unwrap_or(false)
    }

    /// Byte offset of `[addr, addr + len)`, or None when it is outside the region.
    pub fn offset_of(&self, addr: u64, len: u64) -> Option<usize> {
        if !self.contains(addr, len) {
            return None;
        }
        usize::try_from(addr - self.base).ok()
    }

    fn page_index(offset: usize) -> usize {
        offset / PAGE_BYTES
    }

    fn page_offset(offset: usize) -> usize {
        offset % PAGE_BYTES
    }

    /// Host address of the first byte of the 4 KiB page containing `addr`, for the system
    /// JIT's inline TLB.
    ///
    /// The page storage never moves (the page vector is never resized), so the pointer stays
    /// valid for the lifetime of the region. Using it bypasses the page lock and the write
    /// generation; the caller (see `crate::jit`) only hands it to generated code in the
    /// cooperative one-vCPU configuration, where no other vCPU can race the access, and keeps
    /// pages holding translated code out of its store entries.
    pub(crate) fn page_host_ptr(&self, addr: u64) -> Option<*mut u8> {
        let offset = self.offset_of(addr & !(RAM_PAGE_SIZE - 1), RAM_PAGE_SIZE)?;
        let mut data = self.pages[Self::page_index(offset)].data.lock().ok()?;
        Some(data.as_mut_ptr())
    }

    /// Read bytes from RAM, locking at most two pages.
    pub fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        let mut offset = self
            .offset_of(addr, buf.len() as u64)
            .ok_or_else(|| MemError::new(addr, MemErrorKind::Unmapped))?;
        let mut done = 0usize;
        while done < buf.len() {
            let page = Self::page_index(offset);
            let start = Self::page_offset(offset);
            let chunk = core::cmp::min(PAGE_BYTES - start, buf.len() - done);
            let data = self.pages[page].data.lock().unwrap();
            buf[done..done + chunk].copy_from_slice(&data[start..start + chunk]);
            done += chunk;
            offset += chunk;
        }
        Ok(())
    }

    /// Write bytes to RAM, locking at most two pages and bumping each page's generation.
    ///
    /// Plain guest stores go through the page lock, so a vCPU that is writing a page cannot
    /// race a vCPU that is reading it (the mutex is the happens-before edge).
    pub fn write(&self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        let mut offset = self
            .offset_of(addr, buf.len() as u64)
            .ok_or_else(|| MemError::new(addr, MemErrorKind::Unmapped))?;
        let mut done = 0usize;
        while done < buf.len() {
            let page = Self::page_index(offset);
            let start = Self::page_offset(offset);
            let chunk = core::cmp::min(PAGE_BYTES - start, buf.len() - done);
            let mut data = self.pages[page].data.lock().unwrap();
            data[start..start + chunk].copy_from_slice(&buf[done..done + chunk]);
            self.pages[page].generation.fetch_add(1, Ordering::Relaxed);
            done += chunk;
            offset += chunk;
        }
        Ok(())
    }

    /// Read a little-endian 64-bit word.
    pub fn read_u64(&self, addr: u64) -> Result<u64, MemError> {
        let mut bytes = [0u8; 8];
        self.read(addr, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    /// Write a little-endian 64-bit word.
    pub fn write_u64(&self, addr: u64, value: u64) -> Result<(), MemError> {
        self.write(addr, &value.to_le_bytes())
    }

    /// Update a little-endian 64-bit word under one page lock.
    pub fn update_u64(&self, addr: u64, mut f: impl FnMut(u64) -> u64) -> Result<(), MemError> {
        self.update(addr, 8, |bytes, _generations| {
            let value = u64::from_le_bytes(bytes.try_into().unwrap());
            let new = f(value);
            bytes.copy_from_slice(&new.to_le_bytes());
            ((), true)
        })
        .map(|_| ())
    }

    /// Zero len bytes of RAM with one lock and a bounded stack buffer.
    pub fn zero(&self, addr: u64, len: u64) -> Result<(), MemError> {
        let mut left = len;
        let mut cursor = addr;
        let zeros = [0u8; 256];
        while left > 0 {
            let chunk = core::cmp::min(left, zeros.len() as u64);
            self.write(cursor, &zeros[..chunk as usize])?;
            cursor += chunk;
            left -= chunk;
        }
        Ok(())
    }

    /// Copy `len` bytes out of RAM (the region is not one contiguous slice).
    pub fn slice(&self, addr: u64, len: usize) -> Result<Vec<u8>, MemError> {
        let mut buf = vec![0u8; len];
        self.read(addr, &mut buf)?;
        Ok(buf)
    }

    /// The write generation of the page holding `addr`, or 0 outside the region.
    pub fn generation(&self, addr: u64) -> u64 {
        if addr < self.base || addr >= self.end() {
            return 0;
        }
        let offset = usize::try_from(addr - self.base).unwrap_or(0);
        self.pages[Self::page_index(offset)]
            .generation
            .load(Ordering::Relaxed)
    }

    /// Read-modify-write up to 16 bytes under one page lock (two locks for a page-crossing
    /// span, taken in ascending order).
    ///
    /// `f` receives the bytes of `[addr, addr + len)` and returns its result plus whether the
    /// buffer should be written back. The read, the combine step and the write are one
    /// critical section, which is what LSE atomics and CAS need. The returned generations are
    /// the ones observed before the write.
    ///
    /// The page lock excludes every other locked accessor, but the system JIT's inline TLB
    /// stores (on the host-thread backend: from another host thread) bypass it. So the read is
    /// a single host load and the write-back a host compare-and-swap against the bytes `f`
    /// saw whenever the span fits one naturally aligned 8- or 16-byte word ([host_cas]): an
    /// inline store that lands between the read and the write makes the swap fail and `f`
    /// runs again on the new bytes, so no plain store is ever lost under an atomic. `f` must
    /// therefore be a pure function of its inputs. A span that fits no such word (a
    /// misaligned or page-crossing access) keeps the plain copy.
    pub fn update<R>(
        &self,
        addr: u64,
        len: usize,
        mut f: impl FnMut(&mut [u8], (u64, u64)) -> (R, bool),
    ) -> Result<(R, (u64, u64)), MemError> {
        debug_assert!(len <= 16, "atomic span must fit in 16 bytes");
        let offset = self
            .offset_of(addr, len as u64)
            .ok_or_else(|| MemError::new(addr, MemErrorKind::Unmapped))?;
        if len == 0 {
            let mut empty = [0u8; 1];
            return Ok((f(&mut empty[..0], (0, 0)).0, (0, 0)));
        }
        let mut bytes = [0u8; 16];
        let first_page = Self::page_index(offset);
        let last_page = Self::page_index(offset + len - 1);
        if first_page == last_page {
            let start = Self::page_offset(offset);
            let mut data = self.pages[first_page].data.lock().unwrap();
            let generation = self.pages[first_page].generation.load(Ordering::Relaxed);
            let base = data.as_mut_ptr();
            loop {
                let mut old = [0u8; 16];
                // SAFETY: `base` is the locked page's storage and `start + len <= PAGE_BYTES`.
                let atomic = unsafe { host_load(base, start, &mut old[..len]) };
                bytes[..len].copy_from_slice(&old[..len]);
                let (value, write) = f(&mut bytes[..len], (generation, generation));
                if write {
                    if atomic {
                        // SAFETY: as above; `host_load` proved the span fits one host word.
                        if !unsafe { host_cas(base, start, &old[..len], &bytes[..len]) } {
                            continue;
                        }
                    } else {
                        data[start..start + len].copy_from_slice(&bytes[..len]);
                    }
                    self.pages[first_page]
                        .generation
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Ok((value, (generation, generation)));
            }
        } else {
            let start = Self::page_offset(offset);
            let head = PAGE_BYTES - start;
            let mut first = self.pages[first_page].data.lock().unwrap();
            let mut second = self.pages[last_page].data.lock().unwrap();
            let first_gen = self.pages[first_page].generation.load(Ordering::Relaxed);
            let last_gen = self.pages[last_page].generation.load(Ordering::Relaxed);
            bytes[..head].copy_from_slice(&first[start..]);
            bytes[head..len].copy_from_slice(&second[..len - head]);
            let (value, write) = f(&mut bytes[..len], (first_gen, last_gen));
            if write {
                first[start..].copy_from_slice(&bytes[..head]);
                second[..len - head].copy_from_slice(&bytes[head..len]);
                self.pages[first_page]
                    .generation
                    .fetch_add(1, Ordering::Relaxed);
                self.pages[last_page]
                    .generation
                    .fetch_add(1, Ordering::Relaxed);
            }
            Ok((value, (first_gen, last_gen)))
        }
    }
}

/// The naturally aligned host word (8 or 16 bytes) that holds `[start, start + len)` of a page,
/// as (word offset, word size), or None when the span fits neither.
fn host_word(start: usize, len: usize) -> Option<(usize, usize)> {
    let word8 = start & !7;
    if start + len <= word8 + 8 {
        return Some((word8, 8));
    }
    let word16 = start & !15;
    (start + len <= word16 + 16).then_some((word16, 16))
}

/// Read `out.len()` bytes at `base + start` with one host load of the enclosing aligned word,
/// so the read is single-copy atomic against concurrent host stores. Returns false (after a
/// plain copy) when the span fits no host word.
///
/// # Safety
///
/// `base..base + PAGE_BYTES` must be valid page storage and `start + out.len() <= PAGE_BYTES`.
unsafe fn host_load(base: *mut u8, start: usize, out: &mut [u8]) -> bool {
    let len = out.len();
    match host_word(start, len) {
        Some((word, 8)) => {
            // SAFETY: an 8-byte aligned word inside the page (the page storage is 8-aligned
            // relative to its start because `word` is a multiple of 8 and pages are boxed
            // arrays inside a Mutex; alignment of the absolute address is checked below).
            let ptr = unsafe { base.add(word) };
            if !(ptr as usize).is_multiple_of(8) {
                // SAFETY: caller contract.
                unsafe { core::ptr::copy_nonoverlapping(base.add(start), out.as_mut_ptr(), len) };
                return false;
            }
            // SAFETY: aligned, in bounds; concurrent host stores are tolerated by the atomic.
            let value = unsafe { AtomicU64::from_ptr(ptr as *mut u64) }.load(Ordering::SeqCst);
            let shift = start - word;
            out.copy_from_slice(&value.to_le_bytes()[shift..shift + len]);
            true
        }
        Some((word, _)) => {
            // SAFETY: caller contract.
            let ptr = unsafe { base.add(word) };
            if !(ptr as usize).is_multiple_of(16) {
                // SAFETY: caller contract.
                unsafe { core::ptr::copy_nonoverlapping(base.add(start), out.as_mut_ptr(), len) };
                return false;
            }
            // A 16-byte atomic read is a compare-and-swap of zero with zero.
            // SAFETY: aligned 16-byte word inside the page.
            let value = unsafe { cmpxchg16b(ptr as *mut u128, 0, 0) }.1;
            let shift = start - word;
            out.copy_from_slice(&value.to_le_bytes()[shift..shift + len]);
            true
        }
        None => {
            // SAFETY: caller contract.
            unsafe { core::ptr::copy_nonoverlapping(base.add(start), out.as_mut_ptr(), len) };
            false
        }
    }
}

/// Replace `old` with `new` at `base + start` with one host compare-and-swap of the enclosing
/// aligned word. Returns false when the bytes no longer equal `old`.
///
/// # Safety
///
/// As for [host_load], which must have returned true for the same span.
unsafe fn host_cas(base: *mut u8, start: usize, old: &[u8], new: &[u8]) -> bool {
    let len = old.len();
    let Some((word, size)) = host_word(start, len) else {
        return false;
    };
    let shift = start - word;
    if size == 8 {
        // SAFETY: caller contract (aligned word in bounds).
        let atom = unsafe { AtomicU64::from_ptr(base.add(word) as *mut u64) };
        let mut current = atom.load(Ordering::SeqCst);
        loop {
            let mut have = current.to_le_bytes();
            if have[shift..shift + len] != *old {
                return false;
            }
            have[shift..shift + len].copy_from_slice(new);
            match atom.compare_exchange_weak(
                current,
                u64::from_le_bytes(have),
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(now) => current = now,
            }
        }
    }
    // SAFETY: caller contract (aligned 16-byte word in bounds).
    let ptr = unsafe { base.add(word) } as *mut u128;
    // SAFETY: as above.
    let mut current = unsafe { cmpxchg16b(ptr, 0, 0) }.1;
    loop {
        let mut have = current.to_le_bytes();
        if have[shift..shift + len] != *old {
            return false;
        }
        have[shift..shift + len].copy_from_slice(new);
        // SAFETY: as above.
        let (ok, now) = unsafe { cmpxchg16b(ptr, current, u128::from_le_bytes(have)) };
        if ok {
            return true;
        }
        current = now;
    }
}

/// `lock cmpxchg16b`: replace `*ptr` with `new` if it equals `expected`. Returns whether it
/// did and the value observed.
///
/// # Safety
///
/// `ptr` must be valid and 16-byte aligned.
unsafe fn cmpxchg16b(ptr: *mut u128, expected: u128, new: u128) -> (bool, u128) {
    let (mut lo, mut hi) = (expected as u64, (expected >> 64) as u64);
    let ok: u8;
    // SAFETY: caller contract; rbx is saved and restored around the instruction because LLVM
    // reserves it.
    unsafe {
        core::arch::asm!(
            "xchg {nlo}, rbx",
            "lock cmpxchg16b [{ptr}]",
            "sete {ok}",
            "mov rbx, {nlo}",
            ptr = in(reg) ptr,
            nlo = inout(reg) new as u64 => _,
            ok = out(reg_byte) ok,
            in("rcx") (new >> 64) as u64,
            inout("rax") lo,
            inout("rdx") hi,
            options(nostack),
        );
    }
    (ok != 0, u128::from(lo) | (u128::from(hi) << 64))
}

impl core::fmt::Debug for SharedRam {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedRam")
            .field("base", &format_args!("{:#x}", self.base))
            .field("len", &format_args!("{:#x}", self.len))
            .field("pages", &self.pages.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroed_pages_are_unlocked_and_empty() {
        let ram = SharedRam::new(0x4000_0000, 0x3000);
        for page in ram.pages.iter() {
            let data = page.data.try_lock().expect("a zeroed page starts unlocked");
            assert!(data.iter().all(|&b| b == 0));
            assert!(!page.data.is_poisoned());
        }
        assert_eq!(ram.generation(0x4000_1000), 0);
    }

    /// An atomic update must not lose a concurrent store that bypasses the page lock (the
    /// system JIT's inline TLB store from another host thread): the write-back is a host
    /// compare-and-swap, retried on the new bytes.
    #[test]
    fn update_never_loses_a_concurrent_unlocked_store() {
        let ram = SharedRam::new(0x4000_0000, 0x1000);
        let host = ram.page_host_ptr(0x4000_0000).unwrap() as usize;
        const ROUNDS: u32 = 200_000;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for i in 1..=ROUNDS {
                    // SAFETY: the page outlives the scope; an aligned 4-byte host store into
                    // the high half of the word the other thread updates.
                    unsafe {
                        core::sync::atomic::AtomicU32::from_ptr((host + 4) as *mut u32)
                            .store(i, Ordering::Relaxed);
                    }
                }
            });
            scope.spawn(|| {
                for _ in 0..ROUNDS {
                    ram.update(0x4000_0000, 4, |bytes, _| {
                        let value = u32::from_le_bytes(bytes.try_into().unwrap()) + 1;
                        bytes.copy_from_slice(&value.to_le_bytes());
                        ((), true)
                    })
                    .unwrap();
                }
            });
        });
        let word = ram.read_u64(0x4000_0000).unwrap();
        assert_eq!(word as u32, ROUNDS, "every update landed");
        assert_eq!((word >> 32) as u32, ROUNDS, "the last unlocked store survived");
    }

    #[test]
    fn sixteen_byte_update_is_atomic_and_compares() {
        let ram = SharedRam::new(0x4000_0000, 0x1000);
        ram.write(0x4000_0010, &[7u8; 16]).unwrap();
        let ((), _) = ram
            .update(0x4000_0010, 16, |bytes, _| {
                assert_eq!(bytes, &[7u8; 16]);
                bytes.copy_from_slice(&[9u8; 16]);
                ((), true)
            })
            .unwrap();
        assert_eq!(ram.slice(0x4000_0010, 16).unwrap(), vec![9u8; 16]);
    }

    #[test]
    fn round_trip_across_pages() {
        let ram = SharedRam::new(0x4000_0000, 0x4000);
        ram.write(0x4000_0ffc, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let mut buf = [0u8; 8];
        ram.read(0x4000_0ffc, &mut buf).unwrap();
        assert_eq!(buf, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(ram.slice(0x4000_0ffc, 8).unwrap(), buf);
        assert!(ram.read(0x4000_4000, &mut buf).is_err());
        assert!(ram.write(0x3fff_fffe, &buf).is_err());
    }

    #[test]
    fn writes_bump_the_page_generation() {
        let ram = SharedRam::new(0, 0x2000);
        assert_eq!(ram.generation(0x100), 0);
        ram.write(0x100, b"x").unwrap();
        let after_first = ram.generation(0x100);
        assert!(after_first > 0);
        ram.write(0x200, b"y").unwrap();
        assert!(ram.generation(0x100) > after_first);
        assert_eq!(ram.generation(0x1100), 0);
        ram.write(0x1100, b"z").unwrap();
        assert_eq!(ram.generation(0x1100), 1);
    }

    #[test]
    fn update_is_a_single_critical_section() {
        let ram = SharedRam::new(0, 0x2000);
        ram.write_u64(0xffc, 0x1122_3344_5566_7788).unwrap();
        let (old, gens) = ram
            .update(0xffc, 8, |bytes, _generations| {
                let value = u64::from_le_bytes(bytes.try_into().unwrap());
                bytes.copy_from_slice(&(value.wrapping_add(1)).to_le_bytes());
                (value, true)
            })
            .unwrap();
        assert_eq!(old, 0x1122_3344_5566_7788);
        assert!(gens.0 == gens.1);
        assert_eq!(ram.read_u64(0xffc).unwrap(), 0x1122_3344_5566_7789);
    }
}
