//! Guest memory abstractions: GuestAddr/GuestPtr (identity today, non-identity gs:-based mode
//! possible), address-space zones and policy. See docs/design/05.
//!
//! rox-mem deliberately knows nothing about the host OS. The user-mode and system-mode layers
//! implement the Memory trait over their own mappings. FlatMemory is the test implementation;
//! [`VmSpace`] is the page-granular sparse address space used by Linux user mode.

#![no_std]

extern crate alloc;

pub mod atomic;
#[cfg(target_os = "linux")]
mod host;
#[cfg(target_os = "linux")]
pub use host::{
    GUEST_HIGH_REGION, GUEST_LOW_REGION, GUEST_REGIONS, GUEST_STACK_SIZE, HostSpace,
    STACK_TOP_FALLBACKS,
};

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{BitOr, BitOrAssign};

/// A guest virtual address.
pub type GuestAddr = u64;

/// Guest page size. aarch64 Linux uses 4 KiB pages by default and rox advertises
/// `AT_PAGESZ=4096`, so guest pages are always 4 KiB.
pub const PAGE_SIZE: u64 = 4096;
/// log2 of [`PAGE_SIZE`].
pub const PAGE_SHIFT: u32 = 12;
/// Mask selecting the offset within a page.
pub const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Start of the guest-owned zone. Everything below 64 KiB is left unmapped so that wild
/// pointers are trapped.
pub const GUEST_MIN: u64 = 0x1_0000;
/// End (exclusive) of the guest zone.
///
/// The design memo quotes `2^45`; Linux user mode needs a synthetic stack near
/// `0x7fff_0000_0000` (the address QEMU user mode and the aarch64 Linux ABI make conventional),
/// which is below `2^47`. The zone is therefore `[64 KiB, 2^47)` and rox's own mappings live at
/// or above [`ROX_BASE`].
pub const GUEST_MAX: u64 = 1 << 47;
/// First address reserved for rox itself (above the guest zone).
pub const ROX_BASE: u64 = 1 << 47;
/// End (exclusive) of the low code zone, where guest code is loaded.
pub const CODE_END: u64 = 1 << 30;
/// Shadow dispatch map, one u32 per guest instruction slot.
pub const SHADOW_BASE: u64 = 1 << 30;
/// End (exclusive) of the shadow dispatch map.
pub const SHADOW_END: u64 = 2 << 30;
/// Code cache zone.
pub const CACHE_BASE: u64 = 2 << 30;
/// End (exclusive) of the code cache zone.
pub const CACHE_END: u64 = 4 << 30;

/// Conventional guest stack top for Linux user mode (16-byte and page aligned).
pub const USER_STACK_TOP: u64 = 0x7fff_0000_0000;

/// Top of the part of the guest zone that an identity-mapped space reserves eagerly.
///
/// # Guest/host address-space split (user mode)
///
/// This is the one place that decides which addresses belong to the guest and which to rox.
/// arm64 Linux gives a process a 48-bit user range, but on an x86-64 host user space ends at
/// `2^47` ([`GUEST_MAX`]), and the identity-mapped tiers (T1/T2, [`HostSpace`]) must share that
/// range with rox itself. The split is:
///
/// | range                               | owner                                              |
/// |-------------------------------------|----------------------------------------------------|
/// | `[0, 64 KiB)`                        | nobody (null-pointer guard, [`GUEST_MIN`])          |
/// | `[64 KiB, 1 GiB)`                    | guest: images, interpreter, low hints              |
/// | `[1 GiB, 4 GiB)`                     | rox: shadow map, code cache ([`SHADOW_BASE`]..[`CACHE_END`]) |
/// | `[4 GiB, GUEST_RESERVE_END)`         | guest, reserved PROT_NONE up front                 |
/// | `[GUEST_RESERVE_END, 2^47)`          | host first: rox binary/heap/threads/libs via the host kernel's top-down mmap area, the host stack and vDSO; the guest may map wherever the host left space free (`MAP_FIXED_NOREPLACE`) |
///
/// The rox binary itself (a PIE near `0x55xx_xxxx_xxxx`) and its brk heap sit inside the
/// eagerly reserved guest range; the reservation simply skips them and the guest sees those
/// few pages as taken. Rox code that needs a fixed host reservation must put it in
/// `[1 GiB, 4 GiB)` or let the host kernel choose (which places it above
/// `GUEST_RESERVE_END`); it must never use a fixed address elsewhere in the guest regions.
/// The page-store spaces (T0's `CowSpace`, [`VmSpace`]) withhold the same `[1 GiB, 4 GiB)`
/// window so every engine shows the guest the same layout.
///
/// Guest `mmap` without a usable hint places mappings top-down from `GUEST_RESERVE_END`, like
/// the kernel's top-down `mmap_base`, except code-like requests (executable, file-backed or a
/// PROT_NONE reservation of at most [`CODE_ZONE_MAX_REQUEST`]), which go bottom-up into the low
/// code zone `[64 KiB, 1 GiB)` while it has room, because the T1/T2 shadow-map dispatch only
/// covers that zone; a hint is used whenever the range is free; `MAP_FIXED`
/// and `MAP_FIXED_NOREPLACE` work anywhere in the guest regions that the host does not occupy.
/// Guest addresses at or above `2^47` (valid on arm64 with 48-bit VA) cannot be provided; such
/// requests fail like an occupied range, and hints there fall back to top-down placement.
///
/// 2 TiB below the top leaves the host kernel's randomised mmap area (up to 1 TiB below the
/// randomised stack with x86-64's default 28 bits of mmap entropy) entirely above it.
pub const GUEST_RESERVE_END: u64 = 0x7e00_0000_0000;

/// Largest code-like `mmap` request placed in the low code zone (see [`GUEST_RESERVE_END`]):
/// shared libraries and JIT code heaps fit, multi-GiB runtime reservations do not.
pub const CODE_ZONE_MAX_REQUEST: u64 = 256 << 20;

/// Round `addr` up to the next multiple of `align` (`align` must be a power of two).
///
/// Returns `None` on overflow.
pub const fn align_up(addr: GuestAddr, align: u64) -> Option<GuestAddr> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match addr.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Round `addr` down to a multiple of `align` (`align` must be a power of two).
pub const fn align_down(addr: GuestAddr, align: u64) -> GuestAddr {
    debug_assert!(align.is_power_of_two());
    addr & !(align - 1)
}

/// Page base of `addr`.
pub const fn page_base(addr: GuestAddr) -> GuestAddr {
    addr & !PAGE_MASK
}

/// Byte offset of `addr` within its page.
pub const fn page_offset(addr: GuestAddr) -> u64 {
    addr & PAGE_MASK
}

/// Round a byte length up to a whole number of pages. Returns `None` on overflow.
pub const fn page_len(len: u64) -> Option<u64> {
    align_up(len, PAGE_SIZE)
}

/// Why a guest memory access failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemErrorKind {
    /// No mapping covers the access.
    Unmapped,
    /// The mapping exists but does not permit this access.
    Permission,
    /// Address is outside the guest zone or overflows.
    BadAddress,
    /// Alignment required by the access kind (exclusives, atomics).
    Unaligned,
    /// Host I/O or implementation failure.
    Other,
    /// A mapping operation would overlap an existing mapping.
    MapConflict,
    /// The address space has no free room for the requested mapping.
    OutOfMemory,
}

/// A failed guest memory access.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemError {
    pub addr: GuestAddr,
    pub kind: MemErrorKind,
}

impl MemError {
    pub const fn new(addr: GuestAddr, kind: MemErrorKind) -> Self {
        MemError { addr, kind }
    }
}

impl fmt::Display for MemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "guest memory {:?} at {:#x}", self.kind, self.addr)
    }
}

/// Guest memory visible to an execution tier.
///
/// Implementations must be little-endian at the guest boundary. Reads and writes may straddle
/// pages; a fault reports the address of the first inaccessible byte.
pub trait Memory {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError>;
    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError>;

    #[inline]
    fn read_u8(&self, addr: GuestAddr) -> Result<u8, MemError> {
        let mut b = [0u8; 1];
        self.read(addr, &mut b)?;
        Ok(b[0])
    }

    #[inline]
    fn read_u16(&self, addr: GuestAddr) -> Result<u16, MemError> {
        let mut b = [0u8; 2];
        self.read(addr, &mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    fn read_u32(&self, addr: GuestAddr) -> Result<u32, MemError> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    fn read_u64(&self, addr: GuestAddr) -> Result<u64, MemError> {
        let mut b = [0u8; 8];
        self.read(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    #[inline]
    fn read_u128(&self, addr: GuestAddr) -> Result<u128, MemError> {
        let mut b = [0u8; 16];
        self.read(addr, &mut b)?;
        Ok(u128::from_le_bytes(b))
    }

    #[inline]
    fn write_u8(&mut self, addr: GuestAddr, value: u8) -> Result<(), MemError> {
        self.write(addr, &[value])
    }

    #[inline]
    fn write_u16(&mut self, addr: GuestAddr, value: u16) -> Result<(), MemError> {
        self.write(addr, &value.to_le_bytes())
    }

    #[inline]
    fn write_u32(&mut self, addr: GuestAddr, value: u32) -> Result<(), MemError> {
        self.write(addr, &value.to_le_bytes())
    }

    #[inline]
    fn write_u64(&mut self, addr: GuestAddr, value: u64) -> Result<(), MemError> {
        self.write(addr, &value.to_le_bytes())
    }

    #[inline]
    fn write_u128(&mut self, addr: GuestAddr, value: u128) -> Result<(), MemError> {
        self.write(addr, &value.to_le_bytes())
    }

    /// Load an unsigned little-endian value of 1, 2, 4 or 8 bytes.
    #[inline]
    fn load(&self, addr: GuestAddr, size: usize) -> Result<u64, MemError> {
        match size {
            1 => self.read_u8(addr).map(u64::from),
            2 => self.read_u16(addr).map(u64::from),
            4 => self.read_u32(addr).map(u64::from),
            8 => self.read_u64(addr),
            _ => Err(MemError::new(addr, MemErrorKind::BadAddress)),
        }
    }

    /// Store a little-endian value of 1, 2, 4 or 8 bytes.
    #[inline]
    fn store(&mut self, addr: GuestAddr, size: usize, value: u64) -> Result<(), MemError> {
        match size {
            1 => self.write_u8(addr, value as u8),
            2 => self.write_u16(addr, value as u16),
            4 => self.write_u32(addr, value as u32),
            8 => self.write_u64(addr, value),
            _ => Err(MemError::new(addr, MemErrorKind::BadAddress)),
        }
    }

    /// Fetch one instruction word. Implementations that track execute permission should
    /// override this; the default is a plain read.
    #[inline]
    fn fetch(&self, pc: GuestAddr) -> Result<u32, MemError> {
        self.read_u32(pc)
    }

    /// A counter that changes whenever the page map (the mapping set or any permission) changes.
    ///
    /// `None` (the default) means the implementation does not track one. An implementation that
    /// returns `Some` must also implement [Memory::access_span], and it promises that the counter
    /// is bumped by every change to the map, before the change becomes visible. Callers may then
    /// cache spans from [Memory::access_span] and re-check them by comparing the counter; the
    /// reference stays valid, at the same address, for as long as the memory object does not
    /// move.
    fn map_generation(&self) -> Option<&u64> {
        None
    }

    /// The span [start, end) around addr in which every byte is readable (and, with write, also
    /// writable) through [Memory::read] / [Memory::write] with no side effect beyond the copy.
    ///
    /// Only meaningful when [Memory::map_generation] is `Some`; the span is valid until the
    /// generation changes. `None` means addr is not accessible this way or no span is known.
    fn access_span(&self, addr: GuestAddr, write: bool) -> Option<(GuestAddr, GuestAddr)> {
        let _ = (addr, write);
        None
    }

    /// Compare the naturally aligned `size`-byte (1, 2, 4 or 8) value at `addr` with
    /// `expected` (truncated to `size` bytes) and, when equal, store `new`. Returns the old
    /// value, zero-extended.
    ///
    /// This is the primitive behind T0's CAS, LSE read-modify-write loops and store-exclusive.
    /// The default is a plain read-compare-write, which is only atomic for a memory that a
    /// single host thread uses. A memory that translated code on other host threads can touch
    /// concurrently ([`HostSpace`]) overrides it with a host `lock cmpxchg`, which also needs
    /// write permission when the comparison fails.
    fn compare_exchange(
        &mut self,
        addr: GuestAddr,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<u64, MemError> {
        let old = self.load(addr, size)?;
        let mask = if size >= 8 {
            u64::MAX
        } else {
            (1u64 << (size * 8)) - 1
        };
        if old == expected & mask {
            self.store(addr, size, new)?;
        }
        Ok(old)
    }

    /// The 16-byte form of [`Memory::compare_exchange`] (CASP with 64-bit registers, STXP).
    /// `addr` is 16-byte aligned.
    fn compare_exchange_u128(
        &mut self,
        addr: GuestAddr,
        expected: u128,
        new: u128,
    ) -> Result<u128, MemError> {
        let old = self.read_u128(addr)?;
        if old == expected {
            self.write_u128(addr, new)?;
        }
        Ok(old)
    }

    /// A full memory barrier for `DMB`/`DSB` (other than the load- and store-only forms, which
    /// x86's TSO already provides).
    fn barrier(&self) {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Operations the loader and syscall layer need from a guest address space.
///
/// Implemented by [`VmSpace`] (sparse heap pages, used for T0 tests and non-identity mode) and by
/// [`HostSpace`] (identity-mapped host pages, used to run T1-generated code). Code that only
/// needs to read and write guest memory should take [`Memory`]; mapping operations go through
/// this trait so both spaces can be driven by the same loader and syscall paths.
pub trait AddressSpace: Memory {
    /// Map len bytes at addr with perms and a VMA kind. The range must be free.
    fn map_fixed_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError>;

    /// Map at a fixed address, replacing existing mappings (mmap MAP_FIXED).
    fn map_fixed_replace_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError>;

    /// Map zeroed anonymous memory, choosing a free range.
    fn map_anon_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError>;

    /// Like [`AddressSpace::map_anon_kind`], preferring hint when it is free.
    fn map_anon_hint_kind(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError>;

    /// Change permissions on an already mapped range.
    fn mprotect(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError>;

    /// Remove mappings in [addr, addr + len).
    fn unmap(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError>;

    /// Set the program break base and reset the break to it.
    fn set_brk_base(&mut self, addr: GuestAddr) -> Result<(), MemError>;

    /// brk(2).
    fn brk(&mut self, new: GuestAddr) -> GuestAddr;

    /// Whether addr has a resident mapping.
    fn is_mapped(&self, addr: GuestAddr) -> bool;

    /// Permissions of the page containing addr.
    fn page_perms(&self, addr: GuestAddr) -> Option<Perms>;

    /// Current VMA list.
    fn vmas(&self) -> &[Vma];

    /// First guest address of the space.
    fn zone_start(&self) -> GuestAddr;

    /// End (exclusive) of the space.
    fn zone_end(&self) -> GuestAddr;

    /// Current break (may be unaligned).
    fn brk_current(&self) -> GuestAddr;

    /// Break at process start.
    fn brk_base(&self) -> GuestAddr;

    /// Top of the initial guest stack: the loader maps `[stack_top - size, stack_top)`.
    ///
    /// [`USER_STACK_TOP`] unless the space had to place the stack elsewhere (see
    /// [`crate::host::HostSpace::new`]).
    fn stack_top(&self) -> GuestAddr {
        USER_STACK_TOP
    }

    /// [`AddressSpace::map_fixed_kind`] with an anonymous VMA kind.
    fn map_fixed(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        self.map_fixed_kind(addr, len, perms, VmaKind::Anonymous)
    }

    /// [`AddressSpace::map_fixed_replace_kind`] with an anonymous VMA kind.
    fn map_fixed_replace(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
    ) -> Result<(), MemError> {
        self.map_fixed_replace_kind(addr, len, perms, VmaKind::Anonymous)
    }

    /// [`AddressSpace::map_anon_kind`] with an anonymous VMA kind.
    fn map_anon(&mut self, len: u64, perms: Perms) -> Result<GuestAddr, MemError> {
        self.map_anon_kind(len, perms, VmaKind::Anonymous)
    }

    /// [`AddressSpace::map_anon_hint_kind`] with an anonymous VMA kind.
    fn map_anon_hint(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
    ) -> Result<GuestAddr, MemError> {
        self.map_anon_hint_kind(hint, len, perms, VmaKind::Anonymous)
    }

    /// Whether a guest address is the host address of the same byte (an identity mapping).
    ///
    /// An identity-mapped space lets the syscall layer place host mappings (System V shared
    /// memory attaches) directly at the guest address with a host `MAP_FIXED`-style call.
    fn host_identity(&self) -> bool {
        false
    }

    /// Make the already mapped guest range `[addr, addr + len)` alias host memory at `host`.
    ///
    /// Used by page-store spaces for host-backed shared memory (System V `shmat`): every page
    /// of the range is replaced by a page whose bytes live at `host + (page - addr)`, so a
    /// guest store is visible to every other mapper of the host memory immediately. `owner`
    /// keeps the host mapping alive; the space drops its clones as the pages are unmapped and
    /// the last drop releases the host memory. The default reports that this space cannot
    /// alias host memory.
    ///
    /// # Safety contract
    ///
    /// The caller guarantees that `[host, host + len)` stays mapped readable (and writable
    /// when `addr` is writable) for as long as `owner` is alive.
    fn alias_host_memory(
        &mut self,
        addr: GuestAddr,
        len: u64,
        host: *mut u8,
        owner: alloc::rc::Rc<dyn core::any::Any>,
    ) -> Result<(), MemError> {
        let _ = (len, host, owner);
        Err(MemError::new(addr, MemErrorKind::Other))
    }
    /// Map code-like memory without a usable hint: the lowest free range of the low code zone
    /// (`[64 KiB, 1 GiB)`, below [`SHADOW_BASE`]), falling back to [`AddressSpace::map_anon_kind`]
    /// when the zone is full.
    ///
    /// Shared libraries and JIT code heaps want to live there: the T1/T2 dispatch fast path
    /// (the shadow map) covers exactly that zone, so indirect branches into code placed higher
    /// up return to the dispatcher instead. The default is the ordinary placement.
    fn map_code_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        self.map_anon_kind(len, perms, kind)
    }

    /// Replace the contents of the mapped, page-aligned range `[addr, addr + len)` with a
    /// private copy-on-write mapping of the host file `fd` at the page-aligned `offset`, as
    /// the kernel maps a program's segments. The range must lie inside one private mapping;
    /// its permissions and VMA bookkeeping are unchanged.
    ///
    /// Returns `Ok(false)` when the space cannot do this (the default); the caller then copies
    /// the bytes instead. A host failure may leave the range as fresh zeroed pages, so callers
    /// only use it on a range they have just mapped and not yet written. The ELF loader uses it so that a
    /// program's pages come from the page cache instead of a fault, a zero fill and a copy each.
    fn map_file_private(
        &mut self,
        addr: GuestAddr,
        len: u64,
        fd: i32,
        offset: u64,
    ) -> Result<bool, MemError> {
        let _ = (addr, len, fd, offset);
        Ok(false)
    }

    /// `MADV_DONTNEED` on private memory: the mapped pages of `[addr, addr + len)` keep their
    /// mapping and permissions but read as zero afterwards, as Linux guarantees for private
    /// anonymous memory (jemalloc probes for exactly this). Unmapped pages in the range are
    /// ignored. Spaces that track `MAP_SHARED` pages themselves leave those unchanged; the
    /// syscall layer excludes the ranges it recorded as shared or file-backed.
    ///
    /// The default reports that the space cannot discard, and the caller keeps the contents.
    fn discard(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        let _ = len;
        Err(MemError::new(addr, MemErrorKind::Other))
    }
}

impl AddressSpace for VmSpace {
    fn discard(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        let end = addr
            .checked_add(page_len(len).ok_or(MemError::new(addr, MemErrorKind::BadAddress))?)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        for page in self
            .pages
            .range_mut(page_base(addr)..end)
            .map(|(_, page)| page)
        {
            page.bytes.fill(0);
        }
        Ok(())
    }

    fn map_fixed_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        VmSpace::map_fixed_kind(self, addr, len, perms, kind)
    }

    fn map_fixed_replace_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        VmSpace::map_fixed_replace_kind(self, addr, len, perms, kind)
    }

    fn map_anon_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        VmSpace::map_anon_kind(self, len, perms, kind)
    }

    fn map_anon_hint_kind(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        VmSpace::map_anon_hint_kind(self, hint, len, perms, kind)
    }

    fn mprotect(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        VmSpace::mprotect(self, addr, len, perms)
    }

    fn unmap(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        VmSpace::unmap(self, addr, len)
    }

    fn set_brk_base(&mut self, addr: GuestAddr) -> Result<(), MemError> {
        VmSpace::set_brk_base(self, addr)
    }

    fn brk(&mut self, new: GuestAddr) -> GuestAddr {
        VmSpace::brk(self, new)
    }

    fn is_mapped(&self, addr: GuestAddr) -> bool {
        VmSpace::is_mapped(self, addr)
    }

    fn page_perms(&self, addr: GuestAddr) -> Option<Perms> {
        VmSpace::page_perms(self, addr)
    }

    fn vmas(&self) -> &[Vma] {
        VmSpace::vmas(self)
    }

    fn zone_start(&self) -> GuestAddr {
        VmSpace::zone_start(self)
    }

    fn zone_end(&self) -> GuestAddr {
        VmSpace::zone_end(self)
    }

    fn brk_current(&self) -> GuestAddr {
        VmSpace::brk_current(self)
    }

    fn brk_base(&self) -> GuestAddr {
        VmSpace::brk_base(self)
    }
}

/// A flat, fully readable/writable test address space.
#[derive(Clone, Debug, Default)]
pub struct FlatMemory {
    pub bytes: Vec<u8>,
}

impl FlatMemory {
    pub fn new(size: usize) -> Self {
        FlatMemory {
            bytes: alloc::vec![0; size],
        }
    }

    pub fn from_slice(data: &[u8]) -> Self {
        FlatMemory {
            bytes: data.to_vec(),
        }
    }

    fn check(&self, addr: GuestAddr, len: usize) -> Result<usize, MemError> {
        let start =
            usize::try_from(addr).map_err(|_| MemError::new(addr, MemErrorKind::BadAddress))?;
        let end = start
            .checked_add(len)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        if end > self.bytes.len() {
            return Err(MemError::new(addr, MemErrorKind::Unmapped));
        }
        Ok(start)
    }
}

impl Memory for FlatMemory {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        let start = self.check(addr, buf.len())?;
        buf.copy_from_slice(&self.bytes[start..start + buf.len()]);
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        let start = self.check(addr, buf.len())?;
        self.bytes[start..start + buf.len()].copy_from_slice(buf);
        Ok(())
    }
}

/// Permission bits on a guest page.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Perms(u8);

impl Perms {
    /// No access at all.
    pub const NONE: Perms = Perms(0);
    /// Readable.
    pub const READ: Perms = Perms(1);
    /// Writable.
    pub const WRITE: Perms = Perms(2);
    /// Executable.
    pub const EXEC: Perms = Perms(4);
    /// Readable and writable.
    pub const RW: Perms = Perms(1 | 2);
    /// Readable and executable.
    pub const RX: Perms = Perms(1 | 4);
    /// Readable, writable and executable.
    pub const RWX: Perms = Perms(1 | 2 | 4);

    /// Build permissions from raw bits (unknown bits are discarded).
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Perms(bits & 7)
    }

    /// Raw permission bits.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether every permission in `other` is present.
    pub const fn contains(self, other: Perms) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Whether any permission in `other` is present.
    pub const fn intersects(self, other: Perms) -> bool {
        (self.0 & other.0) != 0
    }

    /// Whether the page is readable.
    pub const fn can_read(self) -> bool {
        self.contains(Perms::READ)
    }

    /// Whether the page is writable.
    pub const fn can_write(self) -> bool {
        self.contains(Perms::WRITE)
    }

    /// Whether the page is executable.
    pub const fn can_exec(self) -> bool {
        self.contains(Perms::EXEC)
    }

    /// Whether the page has no permissions.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for Perms {
    type Output = Perms;
    fn bitor(self, rhs: Perms) -> Perms {
        Perms(self.0 | rhs.0)
    }
}

impl BitOrAssign for Perms {
    fn bitor_assign(&mut self, rhs: Perms) {
        self.0 |= rhs.0;
    }
}

impl fmt::Debug for Perms {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut flags = [b'-'; 3];
        if self.can_read() {
            flags[0] = b'r';
        }
        if self.can_write() {
            flags[1] = b'w';
        }
        if self.can_exec() {
            flags[2] = b'x';
        }
        // The array is always ASCII.
        f.write_str(core::str::from_utf8(&flags).unwrap_or("---"))
    }
}

/// What kind of mapping a range of guest pages represents. Informational: used by
/// `/proc/self/maps` and diagnostics.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VmaKind {
    /// Anonymous memory (mmap, stack, heap).
    Anonymous,
    /// A page backed by a loaded ELF segment.
    Image,
    /// The program break (brk) region.
    Heap,
    /// The initial process stack.
    Stack,
}

/// One contiguous mapped range with uniform permissions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Vma {
    /// First address in the range (page aligned).
    pub start: GuestAddr,
    /// End address, exclusive (page aligned).
    pub end: GuestAddr,
    /// Permissions shared by every page in the range.
    pub perms: Perms,
    /// What the range represents.
    pub kind: VmaKind,
}

impl Vma {
    /// Length in bytes.
    pub const fn len(self) -> u64 {
        self.end - self.start
    }

    /// Whether the range is empty.
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Whether `addr` falls inside the range.
    pub const fn contains(self, addr: GuestAddr) -> bool {
        addr >= self.start && addr < self.end
    }
}

/// One resident 4 KiB page.
struct Page {
    bytes: Box<[u8; PAGE_SIZE as usize]>,
    perms: Perms,
    kind: VmaKind,
}

impl Page {
    fn zeroed(perms: Perms, kind: VmaKind) -> Self {
        Page {
            bytes: Box::new([0u8; PAGE_SIZE as usize]),
            perms,
            kind,
        }
    }
}

impl fmt::Debug for Page {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Page")
            .field("perms", &self.perms)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

/// Access kind used for permission checks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    Write,
    Fetch,
}

impl Access {
    pub(crate) const fn allowed(self, perms: Perms) -> bool {
        match self {
            Access::Read => perms.can_read(),
            Access::Write => perms.can_write(),
            Access::Fetch => perms.can_exec(),
        }
    }
}

/// A page-granular sparse guest address space with per-page permissions and a derived VMA list.
///
/// Only pages that have been mapped occupy host memory. The address space covers the guest zone
/// (`[GUEST_MIN, GUEST_MAX)` by default). The shadow map and code cache ranges are withheld from
/// the guest: mapping them explicitly fails with [`MemErrorKind::BadAddress`].
///
/// This type implements [`Memory`], so the interpreter can execute directly against it.
pub struct VmSpace {
    pages: BTreeMap<GuestAddr, Page>,
    vmas: Vec<Vma>,
    zone_start: GuestAddr,
    zone_end: GuestAddr,
    anon_cursor: GuestAddr,
    brk_base: GuestAddr,
    brk: GuestAddr,
    reserved: Vec<(GuestAddr, GuestAddr)>,
}

impl VmSpace {
    /// Create an empty address space covering the standard guest zone.
    pub fn new() -> Self {
        Self::with_zone(GUEST_MIN, GUEST_MAX)
    }

    /// Create an empty address space covering `[zone_start, zone_end)`.
    ///
    /// Both bounds are rounded down to page boundaries. The shadow/code-cache ranges are
    /// withheld whenever they intersect the zone.
    pub fn with_zone(zone_start: GuestAddr, zone_end: GuestAddr) -> Self {
        let zone_start = align_down(zone_start, PAGE_SIZE);
        let zone_end = align_down(zone_end, PAGE_SIZE);
        let anon_cursor = if zone_start <= CACHE_END && zone_end > CACHE_END {
            CACHE_END
        } else {
            zone_start
        };
        let mut reserved = Vec::new();
        if zone_start <= SHADOW_BASE && zone_end > SHADOW_BASE {
            let start = SHADOW_BASE.max(zone_start);
            let end = CACHE_END.min(zone_end);
            if start < end {
                reserved.push((start, end));
            }
        }
        VmSpace {
            pages: BTreeMap::new(),
            vmas: Vec::new(),
            zone_start,
            zone_end,
            anon_cursor,
            brk_base: zone_start,
            brk: zone_start,
            reserved,
        }
    }

    /// First address of the address space.
    pub const fn zone_start(&self) -> GuestAddr {
        self.zone_start
    }

    /// End (exclusive) of the address space.
    pub const fn zone_end(&self) -> GuestAddr {
        self.zone_end
    }

    /// Current program break (may be unaligned; the last partial page is usable).
    pub const fn brk_current(&self) -> GuestAddr {
        self.brk
    }

    /// Program break at process start (page aligned).
    pub const fn brk_base(&self) -> GuestAddr {
        self.brk_base
    }

    /// Set the program break base, as the ELF loader does after mapping the image.
    ///
    /// The new base must be page aligned and inside the zone. The current break is reset to it.
    pub fn set_brk_base(&mut self, addr: GuestAddr) -> Result<(), MemError> {
        if addr & PAGE_MASK != 0 || addr < self.zone_start || addr > self.zone_end {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        self.brk_base = addr;
        self.brk = addr;
        Ok(())
    }

    /// Implement `brk(2)`: set the program break to `new`, returning the break actually in use.
    ///
    /// `new == 0` queries. Values below the base are refused by returning the current break, as
    /// Linux does.
    pub fn brk(&mut self, new: GuestAddr) -> GuestAddr {
        if new == 0 {
            return self.brk;
        }
        if new < self.brk_base {
            return self.brk;
        }
        let Some(new_page) = align_up(new, PAGE_SIZE) else {
            return self.brk;
        };
        let cur_page = align_up(self.brk, PAGE_SIZE).unwrap_or(self.brk);
        if new_page > cur_page {
            let len = new_page - cur_page;
            if self
                .map_fixed_kind(cur_page, len, Perms::RW, VmaKind::Heap)
                .is_err()
            {
                return self.brk;
            }
        } else if new_page < cur_page {
            let len = cur_page - new_page;
            let _ = self.unmap(new_page, len);
        }
        self.brk = new;
        self.brk
    }

    /// Number of resident pages.
    pub fn resident_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Bytes of host memory currently backing guest pages.
    pub fn resident_bytes(&self) -> usize {
        self.pages.len() * PAGE_SIZE as usize
    }

    /// Current VMA list, derived from per-page state and sorted by address.
    pub fn vmas(&self) -> &[Vma] {
        &self.vmas
    }

    /// Find the VMA containing `addr`.
    pub fn find_vma(&self, addr: GuestAddr) -> Option<Vma> {
        self.vmas
            .binary_search_by(|v| {
                if addr < v.start {
                    core::cmp::Ordering::Greater
                } else if addr >= v.end {
                    core::cmp::Ordering::Less
                } else {
                    core::cmp::Ordering::Equal
                }
            })
            .ok()
            .map(|i| self.vmas[i])
    }

    /// Whether `addr` has a resident mapping (regardless of permissions).
    pub fn is_mapped(&self, addr: GuestAddr) -> bool {
        self.pages.contains_key(&page_base(addr))
    }

    /// Permissions of the page containing `addr`.
    pub fn page_perms(&self, addr: GuestAddr) -> Option<Perms> {
        self.pages.get(&page_base(addr)).map(|p| p.perms)
    }

    /// Map `len` bytes at `addr` with `perms`. `addr` must be page aligned and the range must
    /// not overlap an existing mapping.
    pub fn map_fixed(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        self.map_fixed_kind(addr, len, perms, VmaKind::Anonymous)
    }

    /// Like [`VmSpace::map_fixed`] with an explicit [`VmaKind`].
    pub fn map_fixed_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        self.validate_map(addr, len)?;
        let end = addr + page_len(len).unwrap();
        if self.pages.range(addr..end).next().is_some() {
            return Err(MemError::new(addr, MemErrorKind::MapConflict));
        }
        self.insert_range(addr, len, perms, kind);
        Ok(())
    }

    /// Map at a fixed address, replacing any existing mappings in the range.
    ///
    /// This is the semantics of `mmap(..., MAP_FIXED, ...)`.
    pub fn map_fixed_replace(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
    ) -> Result<(), MemError> {
        self.map_fixed_replace_kind(addr, len, perms, VmaKind::Anonymous)
    }

    /// [`VmSpace::map_fixed_replace`] with an explicit [`VmaKind`].
    pub fn map_fixed_replace_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        self.validate_map(addr, len)?;
        let end = addr + page_len(len).unwrap();
        self.remove_range(addr, end);
        self.insert_range(addr, len, perms, kind);
        Ok(())
    }

    /// Map `len` bytes of zeroed anonymous memory, choosing a free range.
    pub fn map_anon(&mut self, len: u64, perms: Perms) -> Result<GuestAddr, MemError> {
        self.map_anon_kind(len, perms, VmaKind::Anonymous)
    }

    /// Like [`VmSpace::map_anon`] with an explicit [`VmaKind`].
    pub fn map_anon_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        let addr = self.find_free(len, self.anon_cursor)?;
        self.insert_range(addr, len, perms, kind);
        self.anon_cursor = addr + page_len(len).unwrap();
        Ok(addr)
    }

    /// Like [`VmSpace::map_anon`], preferring `hint` when that range is free and aligned.
    pub fn map_anon_hint(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
    ) -> Result<GuestAddr, MemError> {
        self.map_anon_hint_kind(hint, len, perms, VmaKind::Anonymous)
    }

    /// [`VmSpace::map_anon_hint`] with an explicit [`VmaKind`].
    pub fn map_anon_hint_kind(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        let rounded = page_len(len).ok_or(MemError::new(0, MemErrorKind::BadAddress))?;
        if let Some(hint) = hint {
            let aligned = align_down(hint, PAGE_SIZE);
            if aligned >= self.zone_start && self.is_range_free(aligned, rounded) {
                self.insert_range(aligned, len, perms, kind);
                return Ok(aligned);
            }
        }
        self.map_anon_kind(len, perms, kind)
    }

    /// Remove mappings in `[addr, addr + len)`.
    ///
    /// The range must be page aligned. Unmapped pages in the range are ignored, matching
    /// `munmap(2)`.
    pub fn unmap(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        self.remove_range(addr, end);
        Ok(())
    }

    /// Change permissions on `[addr, addr + len)`. Every page must already be mapped.
    ///
    /// A failure leaves permissions unchanged.
    pub fn mprotect(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        let mut missing = None;
        let mut page = addr;
        while page < end {
            match self.pages.get(&page) {
                Some(_) => page += PAGE_SIZE,
                None => {
                    missing = Some(page);
                    break;
                }
            }
        }
        if let Some(page) = missing {
            return Err(MemError::new(page, MemErrorKind::Unmapped));
        }
        let mut page = addr;
        while page < end {
            if let Some(p) = self.pages.get_mut(&page) {
                p.perms = perms;
            }
            page += PAGE_SIZE;
        }
        self.rebuild_vmas();
        Ok(())
    }

    fn validate_map(&self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        if len == 0 || addr & PAGE_MASK != 0 {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        let len = page_len(len).ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        let end = addr
            .checked_add(len)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        if addr < self.zone_start || end > self.zone_end {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        for &(start, stop) in &self.reserved {
            if addr < stop && start < end {
                return Err(MemError::new(addr, MemErrorKind::BadAddress));
            }
        }
        Ok(())
    }

    fn validate_unmap(&self, addr: GuestAddr, len: u64) -> Result<GuestAddr, MemError> {
        if len == 0 || addr & PAGE_MASK != 0 {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        let len = page_len(len).ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        let end = addr
            .checked_add(len)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        if addr < self.zone_start || end > self.zone_end {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        Ok(end)
    }

    fn insert_range(&mut self, addr: GuestAddr, len: u64, perms: Perms, kind: VmaKind) {
        let end = addr + page_len(len).unwrap_or(0);
        let mut page = addr;
        while page < end {
            self.pages.insert(page, Page::zeroed(perms, kind));
            page += PAGE_SIZE;
        }
        self.rebuild_vmas();
    }

    fn remove_range(&mut self, addr: GuestAddr, end: GuestAddr) {
        let mut page = addr;
        while page < end {
            self.pages.remove(&page);
            page += PAGE_SIZE;
        }
        self.rebuild_vmas();
    }

    fn rebuild_vmas(&mut self) {
        self.vmas.clear();
        let mut iter = self.pages.iter().peekable();
        while let Some((&base, page)) = iter.next() {
            let start = base;
            let mut end = base + PAGE_SIZE;
            let perms = page.perms;
            let kind = page.kind;
            while let Some(&(next, next_page)) = iter.peek() {
                if *next == end && next_page.perms == perms && next_page.kind == kind {
                    iter.next();
                    end += PAGE_SIZE;
                } else {
                    break;
                }
            }
            self.vmas.push(Vma {
                start,
                end,
                perms,
                kind,
            });
        }
    }

    /// Whether `[addr, addr + len)` has no mapping and no reserved range.
    fn is_range_free(&self, addr: GuestAddr, len: u64) -> bool {
        if addr < self.zone_start {
            return false;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        if end > self.zone_end {
            return false;
        }
        if self.pages.range(addr..end).next().is_some() {
            return false;
        }
        !self
            .reserved
            .iter()
            .any(|&(start, stop)| addr < stop && start < end)
    }

    fn find_free(&self, len: u64, from: GuestAddr) -> Result<GuestAddr, MemError> {
        let want = page_len(len).ok_or(MemError::new(from, MemErrorKind::BadAddress))?;
        if want == 0 {
            return Err(MemError::new(from, MemErrorKind::BadAddress));
        }
        let mut candidate = align_up(from.max(self.zone_start), PAGE_SIZE)
            .ok_or(MemError::new(from, MemErrorKind::OutOfMemory))?;
        loop {
            let end = candidate
                .checked_add(want)
                .ok_or(MemError::new(candidate, MemErrorKind::OutOfMemory))?;
            if end > self.zone_end {
                return Err(MemError::new(candidate, MemErrorKind::OutOfMemory));
            }
            if let Some(&(_, stop)) = self
                .reserved
                .iter()
                .find(|&&(start, stop)| candidate < stop && start < end)
            {
                candidate = align_up(stop, PAGE_SIZE)
                    .ok_or(MemError::new(candidate, MemErrorKind::OutOfMemory))?;
                continue;
            }
            if let Some((&page, _)) = self.pages.range(candidate..end).next() {
                candidate = align_up(page + PAGE_SIZE, PAGE_SIZE)
                    .ok_or(MemError::new(candidate, MemErrorKind::OutOfMemory))?;
                continue;
            }
            return Ok(candidate);
        }
    }

    fn check_range(&self, addr: GuestAddr, len: usize) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let end = addr
            .checked_add(len as u64)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        if addr < self.zone_start || end > self.zone_end {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        Ok(())
    }

    fn copy_out(&self, addr: GuestAddr, buf: &mut [u8], access: Access) -> Result<(), MemError> {
        self.check_range(addr, buf.len())?;
        let mut done = 0usize;
        while done < buf.len() {
            let cur = addr + done as u64;
            let base = page_base(cur);
            let off = page_offset(cur) as usize;
            let n = core::cmp::min(PAGE_SIZE as usize - off, buf.len() - done);
            let page = self
                .pages
                .get(&base)
                .ok_or(MemError::new(cur, MemErrorKind::Unmapped))?;
            if !access.allowed(page.perms) {
                return Err(MemError::new(cur, MemErrorKind::Permission));
            }
            buf[done..done + n].copy_from_slice(&page.bytes[off..off + n]);
            done += n;
        }
        Ok(())
    }

    fn copy_in(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        self.check_range(addr, buf.len())?;
        let mut done = 0usize;
        while done < buf.len() {
            let cur = addr + done as u64;
            let base = page_base(cur);
            let off = page_offset(cur) as usize;
            let n = core::cmp::min(PAGE_SIZE as usize - off, buf.len() - done);
            let page = self
                .pages
                .get_mut(&base)
                .ok_or(MemError::new(cur, MemErrorKind::Unmapped))?;
            if !page.perms.can_write() {
                return Err(MemError::new(cur, MemErrorKind::Permission));
            }
            page.bytes[off..off + n].copy_from_slice(&buf[done..done + n]);
            done += n;
        }
        Ok(())
    }
}

impl Default for VmSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for VmSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VmSpace")
            .field("zone", &(self.zone_start..self.zone_end))
            .field("pages", &self.pages.len())
            .field("vmas", &self.vmas)
            .field("brk", &self.brk)
            .finish_non_exhaustive()
    }
}

impl Memory for VmSpace {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        self.copy_out(addr, buf, Access::Read)
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        self.copy_in(addr, buf)
    }

    fn fetch(&self, pc: GuestAddr) -> Result<u32, MemError> {
        let mut b = [0u8; 4];
        self.copy_out(pc, &mut b, Access::Fetch)?;
        Ok(u32::from_le_bytes(b))
    }
}

/// Little-endian primitive that can be read from and written to guest memory.
///
/// Implemented for the unsigned integer widths a guest register or memory operand can hold.
pub trait GuestPod: Copy {
    /// Encoded size in bytes.
    const SIZE: usize;
    /// Decode from exactly [`GuestPod::SIZE`] little-endian bytes.
    fn read_le(bytes: &[u8]) -> Self;
    /// Encode to exactly [`GuestPod::SIZE`] little-endian bytes.
    fn write_le(self, out: &mut [u8]);
}

macro_rules! impl_guest_pod {
    ($($ty:ty),* $(,)?) => {
        $(
            impl GuestPod for $ty {
                const SIZE: usize = core::mem::size_of::<$ty>();
                fn read_le(bytes: &[u8]) -> Self {
                    let mut buf = [0u8; core::mem::size_of::<$ty>()];
                    buf.copy_from_slice(&bytes[..core::mem::size_of::<$ty>()]);
                    <$ty>::from_le_bytes(buf)
                }
                fn write_le(self, out: &mut [u8]) {
                    out[..core::mem::size_of::<$ty>()].copy_from_slice(&self.to_le_bytes());
                }
            }
        )*
    };
}

impl_guest_pod!(u8, u16, u32, u64, u128);

/// A checked guest pointer: an address tagged with the type a caller intends to access.
///
/// The pointer is just an address (memory is identity-mapped today), so all accesses go through
/// a [`Memory`] and are validated against that address space. This keeps non-identity mappings
/// possible later and makes wild guest pointers return [`MemError`] rather than faulting the host.
pub struct GuestPtr<T> {
    addr: GuestAddr,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for GuestPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for GuestPtr<T> {}

impl<T> PartialEq for GuestPtr<T> {
    fn eq(&self, other: &Self) -> bool {
        self.addr == other.addr
    }
}

impl<T> Eq for GuestPtr<T> {}

impl<T> fmt::Debug for GuestPtr<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GuestPtr({:#x})", self.addr)
    }
}

impl<T> GuestPtr<T> {
    /// Construct a pointer from a raw guest address.
    pub const fn new(addr: GuestAddr) -> Self {
        GuestPtr {
            addr,
            _marker: PhantomData,
        }
    }

    /// The null pointer.
    pub const fn null() -> Self {
        Self::new(0)
    }

    /// Raw guest address.
    pub const fn addr(self) -> GuestAddr {
        self.addr
    }

    /// Whether this is the null pointer.
    pub const fn is_null(self) -> bool {
        self.addr == 0
    }

    /// Return a pointer `delta` bytes away, or `None` if the address overflows.
    pub const fn offset(self, delta: i64) -> Option<Self> {
        let addr = if delta >= 0 {
            self.addr.checked_add(delta as u64)
        } else {
            self.addr.checked_sub(delta.unsigned_abs())
        };
        match addr {
            Some(addr) => Some(Self::new(addr)),
            None => None,
        }
    }

    /// Whether the address is a multiple of `align` (a power of two).
    pub const fn is_aligned(self, align: u64) -> bool {
        self.addr & (align - 1) == 0
    }
}

impl<T: GuestPod> GuestPtr<T> {
    /// Read a value of type `T` from guest memory.
    pub fn read(self, mem: &impl Memory) -> Result<T, MemError> {
        let mut bytes = [0u8; 16];
        let n = T::SIZE;
        mem.read(self.addr, &mut bytes[..n])?;
        Ok(T::read_le(&bytes[..n]))
    }

    /// Write a value of type `T` to guest memory.
    pub fn write(self, mem: &mut impl Memory, value: T) -> Result<(), MemError> {
        let mut bytes = [0u8; 16];
        let n = T::SIZE;
        value.write_le(&mut bytes[..n]);
        mem.write(self.addr, &bytes[..n])
    }
}

impl GuestPtr<u8> {
    /// Copy `out.len()` bytes from guest memory into `out`.
    pub fn read_bytes(self, mem: &impl Memory, out: &mut [u8]) -> Result<(), MemError> {
        mem.read(self.addr, out)
    }

    /// Copy `bytes` into guest memory.
    pub fn write_bytes(self, mem: &mut impl Memory, bytes: &[u8]) -> Result<(), MemError> {
        mem.write(self.addr, bytes)
    }

    /// Read a NUL-terminated byte string of at most `max` bytes (excluding the NUL).
    ///
    /// Returns [`MemErrorKind::BadAddress`] when no NUL is found within `max` bytes.
    pub fn read_cstr(self, mem: &impl Memory, max: usize) -> Result<Vec<u8>, MemError> {
        let mut out = Vec::new();
        let mut addr = self.addr;
        for _ in 0..max {
            let byte = mem.read_u8(addr)?;
            if byte == 0 {
                return Ok(out);
            }
            out.push(byte);
            addr = addr
                .checked_add(1)
                .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        }
        Err(MemError::new(self.addr, MemErrorKind::BadAddress))
    }
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    fn space() -> VmSpace {
        VmSpace::new()
    }

    #[test]
    fn flat_memory_roundtrip() {
        let mut m = FlatMemory::new(0x10000);
        m.write_u64(0x1000, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(m.read_u64(0x1000).unwrap(), 0x1122_3344_5566_7788);
        assert_eq!(m.load(0x1000, 2).unwrap(), 0x7788);
        m.store(0x1002, 2, 0xdead).unwrap();
        assert_eq!(m.read_u16(0x1002).unwrap(), 0xdead);
    }

    #[test]
    fn out_of_bounds_faults() {
        let m = FlatMemory::new(16);
        assert_eq!(m.read_u64(12).unwrap_err().kind, MemErrorKind::Unmapped);
        assert_eq!(
            m.read_u8(u64::MAX).unwrap_err().kind,
            MemErrorKind::BadAddress
        );
    }

    #[test]
    fn unaligned_access_is_allowed() {
        let mut m = FlatMemory::new(64);
        m.write_u64(3, 0x0102_0304_0506_0708).unwrap();
        assert_eq!(m.read_u32(3).unwrap(), 0x0506_0708);
    }

    #[test]
    fn vmspace_cross_page_read_write() {
        let mut vm = space();
        vm.map_fixed(0x20_0000, 2 * PAGE_SIZE, Perms::RW).unwrap();
        // An 8-byte store at page_end - 2 straddles into the next page.
        vm.write_u64(0x20_0000 + PAGE_SIZE - 2, 0x1122_3344_5566_7788)
            .unwrap();
        assert_eq!(
            vm.read_u64(0x20_0000 + PAGE_SIZE - 2).unwrap(),
            0x1122_3344_5566_7788
        );
        assert_eq!(vm.read_u16(0x20_0000 + PAGE_SIZE).unwrap(), 0x5566);
        // A 32-byte read that crosses the page boundary.
        let mut buf = [0u8; 32];
        vm.read(0x20_0000 + PAGE_SIZE - 16, &mut buf).unwrap();
        assert_eq!(&buf[..14], &[0u8; 14]);
        assert_eq!(buf[14], 0x88);
        assert_eq!(buf[15], 0x77);
        assert_eq!(buf[16], 0x66);
    }

    #[test]
    fn vmspace_unmapped_vs_permission_faults() {
        let mut vm = space();
        vm.map_fixed(0x30_0000, PAGE_SIZE, Perms::RX).unwrap();

        let err = vm.write_u64(0x30_0000, 1).unwrap_err();
        assert_eq!(err.kind, MemErrorKind::Permission);
        assert_eq!(err.addr, 0x30_0000);

        let err = vm.read_u64(0x30_1000).unwrap_err();
        assert_eq!(err.kind, MemErrorKind::Unmapped);
        assert_eq!(err.addr, 0x30_1000);

        // Below the guest window.
        let err = vm.read_u8(0).unwrap_err();
        assert_eq!(err.kind, MemErrorKind::BadAddress);

        // A cross-page access faults on the page that is not accessible.
        vm.map_fixed(0x30_1000, PAGE_SIZE, Perms::NONE).unwrap();
        let mut buf = [0u8; 8];
        let err = vm.read(0x30_0ffc, &mut buf).unwrap_err();
        assert_eq!(err.kind, MemErrorKind::Permission);
        assert_eq!(err.addr, 0x30_1000);
    }

    #[test]
    fn vmspace_mprotect_and_fetch_permission() {
        let mut vm = space();
        vm.map_fixed(0x40_0000, PAGE_SIZE, Perms::RW).unwrap();
        vm.write_u32(0x40_0000, 0xd503201f).unwrap();
        assert_eq!(
            vm.fetch(0x40_0000).unwrap_err().kind,
            MemErrorKind::Permission
        );

        vm.mprotect(0x40_0000, PAGE_SIZE, Perms::RX).unwrap();
        assert_eq!(vm.fetch(0x40_0000).unwrap(), 0xd503201f);
        assert_eq!(
            vm.write_u32(0x40_0000, 0).unwrap_err().kind,
            MemErrorKind::Permission
        );
        assert_eq!(vm.read_u32(0x40_0000).unwrap(), 0xd503201f);

        // mprotect on an unmapped page fails and leaves existing permissions alone.
        let err = vm
            .mprotect(0x40_0000, 2 * PAGE_SIZE, Perms::RW)
            .unwrap_err();
        assert_eq!(err.kind, MemErrorKind::Unmapped);
        assert_eq!(err.addr, 0x40_1000);
        assert_eq!(vm.page_perms(0x40_0000), Some(Perms::RX));
    }

    #[test]
    fn vmspace_munmap_and_vma_list() {
        let mut vm = space();
        vm.map_fixed(0x50_0000, 3 * PAGE_SIZE, Perms::RW).unwrap();
        assert_eq!(vm.vmas().len(), 1);
        assert_eq!(vm.vmas()[0].start, 0x50_0000);
        assert_eq!(vm.vmas()[0].end, 0x50_0000 + 3 * PAGE_SIZE);
        assert_eq!(vm.find_vma(0x50_1000).unwrap().kind, VmaKind::Anonymous);

        vm.unmap(0x50_1000, PAGE_SIZE).unwrap();
        assert_eq!(vm.vmas().len(), 2);
        assert!(vm.find_vma(0x50_1000).is_none());
        assert_eq!(
            vm.read_u8(0x50_1000).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
        assert_eq!(vm.resident_page_count(), 2);
    }

    #[test]
    fn vmspace_anon_allocations_do_not_overlap() {
        let mut vm = space();
        let a = vm.map_anon(3 * PAGE_SIZE, Perms::RW).unwrap();
        let b = vm.map_anon(PAGE_SIZE, Perms::RW).unwrap();
        assert_eq!(a % PAGE_SIZE, 0);
        assert_eq!(b % PAGE_SIZE, 0);
        assert!(a + 3 * PAGE_SIZE <= b || b + PAGE_SIZE <= a);
        assert!(a >= CACHE_END, "anon memory stays out of the code zone");
        vm.write_u8(b + PAGE_SIZE - 1, 0x5a).unwrap();
        assert_eq!(vm.read_u8(b + PAGE_SIZE - 1).unwrap(), 0x5a);

        let hinted = vm
            .map_anon_hint(Some(b + 16 * PAGE_SIZE), PAGE_SIZE, Perms::READ)
            .unwrap();
        assert_eq!(hinted, b + 16 * PAGE_SIZE);
    }

    #[test]
    fn vmspace_brk_grows_and_shrinks() {
        let mut vm = space();
        vm.set_brk_base(0x60_0000).unwrap();
        assert_eq!(vm.brk(0), 0x60_0000);

        assert_eq!(vm.brk(0x60_0123), 0x60_0123);
        vm.write_u8(0x60_0120, 7).unwrap();
        assert_eq!(vm.read_u8(0x60_0120).unwrap(), 7);
        assert_eq!(vm.page_perms(0x60_0000), Some(Perms::RW));
        assert_eq!(vm.find_vma(0x60_0000).unwrap().kind, VmaKind::Heap);

        // Shrinking unmaps the page and leaves the break exactly where asked.
        assert_eq!(vm.brk(0x60_0000), 0x60_0000);
        assert_eq!(
            vm.read_u8(0x60_0120).unwrap_err().kind,
            MemErrorKind::Unmapped
        );

        // Growing again works, and asking below the base is refused.
        assert_eq!(vm.brk(0x60_2000), 0x60_2000);
        assert_eq!(vm.brk(0x1_0000), 0x60_2000);
    }

    #[test]
    fn vmspace_map_conflicts_and_reserved_ranges() {
        let mut vm = space();
        vm.map_fixed(0x70_0000, PAGE_SIZE, Perms::RW).unwrap();
        let err = vm.map_fixed(0x70_0000, PAGE_SIZE, Perms::RW).unwrap_err();
        assert_eq!(err.kind, MemErrorKind::MapConflict);

        // Unaligned fixed mapping.
        assert_eq!(
            vm.map_fixed(0x70_0800, PAGE_SIZE, Perms::RW)
                .unwrap_err()
                .kind,
            MemErrorKind::BadAddress
        );

        // The shadow map / code cache is withheld from the guest.
        assert_eq!(
            vm.map_fixed(SHADOW_BASE, PAGE_SIZE, Perms::RW)
                .unwrap_err()
                .kind,
            MemErrorKind::BadAddress
        );

        // Outside the zone.
        assert_eq!(
            vm.map_fixed(GUEST_MAX, PAGE_SIZE, Perms::RW)
                .unwrap_err()
                .kind,
            MemErrorKind::BadAddress
        );

        // Replacing is allowed and gives fresh zeroed pages.
        vm.write_u64(0x70_0000, 0xdead).unwrap();
        vm.map_fixed_replace(0x70_0000, PAGE_SIZE, Perms::RW)
            .unwrap();
        assert_eq!(vm.read_u64(0x70_0000).unwrap(), 0);
    }

    #[test]
    fn vmspace_high_stack_address_is_inside_the_zone() {
        let mut vm = space();
        let top = USER_STACK_TOP;
        assert!(top < GUEST_MAX);
        let len = 8 * 1024 * 1024;
        vm.map_fixed(top - len, len, Perms::RW).unwrap();
        vm.write_u64(top - 16, 0xfeed).unwrap();
        assert_eq!(vm.read_u64(top - 16).unwrap(), 0xfeed);
        assert_eq!(vm.find_vma(top - 16).unwrap().kind, VmaKind::Anonymous);
    }

    #[test]
    fn guest_ptr_checks_and_strings() {
        let mut vm = space();
        vm.map_fixed(0x80_0000, PAGE_SIZE, Perms::RW).unwrap();

        let p = GuestPtr::<u32>::new(0x80_0010);
        p.write(&mut vm, 0xdead_beef).unwrap();
        assert_eq!(p.read(&vm).unwrap(), 0xdead_beef);
        assert_eq!(p.offset(4).unwrap().addr(), 0x80_0014);
        assert!(GuestPtr::<u8>::new(u64::MAX).offset(1).is_none());
        assert!(GuestPtr::<u8>::new(u64::MAX).offset(-1).is_some());

        let s = GuestPtr::<u8>::new(0x80_0100);
        s.write_bytes(&mut vm, b"hello\0").unwrap();
        assert_eq!(s.read_cstr(&vm, 64).unwrap(), b"hello");
        assert!(s.read_cstr(&vm, 3).is_err());

        // A pointer into an unmapped page reports Unmapped, not a host fault.
        let bad = GuestPtr::<u64>::new(0x90_0000);
        assert_eq!(bad.read(&vm).unwrap_err().kind, MemErrorKind::Unmapped);
    }

    #[test]
    fn vmspace_zone_bounds() {
        let mut vm = VmSpace::with_zone(0x10_0000, 0x20_0000);
        assert_eq!(vm.zone_start(), 0x10_0000);
        assert_eq!(vm.zone_end(), 0x20_0000);
        vm.map_fixed(0x1f_f000, PAGE_SIZE, Perms::RW).unwrap();
        assert_eq!(
            vm.map_fixed(0x20_0000, PAGE_SIZE, Perms::RW)
                .unwrap_err()
                .kind,
            MemErrorKind::BadAddress
        );
        // Anonymous allocation starts at the zone start when the standard reserved window is
        // not part of the zone.
        let a = vm.map_anon(PAGE_SIZE, Perms::RW).unwrap();
        assert_eq!(a, 0x10_0000);
    }
}
