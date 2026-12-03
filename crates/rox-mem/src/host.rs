//! Identity-mapped guest address space backed by host pages.
//!
//! T1-generated code dereferences guest addresses directly, so the guest view has to be the
//! host view. HostSpace reserves the guest zone in the host process with PROT_NONE, maps guest
//! pages with mmap at their guest addresses, and keeps the VMA table that the loader, syscall
//! layer and /proc/self/maps need.
//!
//! The layout is the guest/host split documented at [`crate::GUEST_RESERVE_END`]: the guest may
//! map anywhere in `[64 KiB, 2^47)` except rox's `[1 GiB, 4 GiB)` window. A normal Linux process
//! already has its own text, heap, shared libraries and stack in that range, so the constructor
//! finds the free parts of `[64 KiB, 1 GiB)` and `[4 GiB, GUEST_RESERVE_END)` with a bisection
//! over mmap(MAP_FIXED_NOREPLACE), reserves every free chunk PROT_NONE and reports the
//! host-occupied holes through unavailable_ranges(). Above `GUEST_RESERVE_END` the host keeps
//! its mmap area; a guest mapping there first claims its range with `MAP_FIXED_NOREPLACE`, so
//! it can never replace a host mapping, and the claimed range then belongs to the space like
//! the eager reservation (an unmap leaves a PROT_NONE placeholder, never a hole the host could
//! fill).
//!
//! # Fork and MAP_SHARED
//!
//! The T1/T2 dispatchers fork the emulator's own host process, and ordinary guest pages are
//! private host mappings, so the host fork gives them per-process copy-on-write semantics. A
//! guest range the syscall layer recorded as `MAP_SHARED` must instead stay *the same pages* in
//! parent and child. `share_fork_ranges` moves such a range onto a private memfd and remaps it
//! `MAP_SHARED` at the same guest address, copying the current contents into the file first, so
//! the host fork aliases the pages: a store through either process is visible to the other.
//! Private mappings are left alone and keep the kernel's own copy-on-write. The memfd is
//! created on first use with `MFD_CLOEXEC`, a fork child drops the inherited descriptor and
//! starts a fresh arena of its own (its inherited `MAP_SHARED` VMAs keep the old file alive), so
//! two processes can never allocate the same file offsets for different mappings.

use alloc::vec;
use alloc::vec::Vec;
use core::ffi::{c_char, c_int, c_uint, c_void};
use core::fmt;

use crate::{
    Access, AddressSpace, CACHE_END, GUEST_MAX, GUEST_MIN, GUEST_RESERVE_END, GuestAddr, MemError,
    MemErrorKind, Memory, PAGE_SIZE, Perms, SHADOW_BASE, USER_STACK_TOP, Vma, VmaKind, align_down,
    align_up, page_len,
};

/// Guest region below rox's low window: code and loaded images (`[64 KiB, 1 GiB)`).
pub const GUEST_LOW_REGION: (GuestAddr, GuestAddr) = (GUEST_MIN, SHADOW_BASE);
/// Guest region above rox's low window: everything else up to the 47-bit user limit
/// (`[4 GiB, 2^47)`). See the address-space split in the crate documentation.
pub const GUEST_HIGH_REGION: (GuestAddr, GuestAddr) = (CACHE_END, GUEST_MAX);
/// Size of the synthetic initial stack, mirrored from the loader.
pub const GUEST_STACK_SIZE: u64 = 8 * 1024 * 1024;

/// The guest regions of [`HostSpace::new`]: the whole user range minus rox's low window.
///
/// Only the parts below [`GUEST_RESERVE_END`] are reserved eagerly; above it the host keeps its
/// stack, vDSO and mmap area, and guest mappings there are placed only where the host left the
/// address free (`MAP_FIXED_NOREPLACE`), which is how a guest `MAP_FIXED` at
/// `0x7e00_0000_0000` or a hint near the top still works.
pub const GUEST_REGIONS: [(GuestAddr, GuestAddr); 2] = [GUEST_LOW_REGION, GUEST_HIGH_REGION];

const PROT_NONE: c_int = 0;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const PROT_EXEC: c_int = 4;
const MAP_SHARED: c_int = 0x01;
const MAP_PRIVATE: c_int = 0x02;
const MAP_FIXED: c_int = 0x10;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_NORESERVE: c_int = 0x4000;
const MAP_FIXED_NOREPLACE: c_int = 0x100_000;
const MFD_CLOEXEC: c_uint = 0x0001;
const MADV_DONTNEED: c_int = 4;
const EEXIST: c_int = 17;
const ENOMEM: c_int = 12;

/// Stack tops tried, in order, when the default stack window is not free on the host.
///
/// With ASLR the host stack (and the vDSO/vvar pages next to it) sit at a random place in the
/// top 16 GiB of the user address space, which contains the default window
/// `[USER_STACK_TOP - GUEST_STACK_SIZE, USER_STACK_TOP)`; roughly one launch in a thousand
/// found its stack there and failed with `MapConflict`. The alternatives are far below the
/// host's stack and mmap areas and above every other guest arena.
pub const STACK_TOP_FALLBACKS: [GuestAddr; 4] = [
    0x6fff_0000_0000,
    0x5fff_0000_0000,
    0x4fff_0000_0000,
    0x3fff_0000_0000,
];

/// Smallest chunk the zone reservation bisection splits to.
const MIN_RESERVE_CHUNK: u64 = 2 * 1024 * 1024;

type Size = usize;
type Off = i64;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: Size,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: Off,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: Size) -> c_int;
    fn madvise(addr: *mut c_void, len: Size, advice: c_int) -> c_int;
    fn mprotect(addr: *mut c_void, len: Size, prot: c_int) -> c_int;
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    fn ftruncate(fd: c_int, len: Off) -> c_int;
    fn pwrite(fd: c_int, buf: *const c_void, count: Size, offset: Off) -> isize;
    fn close(fd: c_int) -> c_int;
    fn __errno_location() -> *mut c_int;
}

fn host_errno() -> c_int {
    // SAFETY: the errno location is a valid thread-local pointer for the whole thread.
    unsafe { *__errno_location() }
}

fn prot_bits(perms: Perms) -> c_int {
    let mut prot = PROT_NONE;
    if perms.can_read() {
        prot |= PROT_READ;
    }
    if perms.can_write() {
        prot |= PROT_WRITE;
    }
    if perms.can_exec() {
        prot |= PROT_EXEC;
    }
    prot
}

fn host_mmap(addr: GuestAddr, len: u64, perms: Perms, flags: c_int) -> Result<(), c_int> {
    // SAFETY: the range is inside the guest zone and the caller owns the address space.
    let result = unsafe {
        mmap(
            addr as *mut c_void,
            len as Size,
            prot_bits(perms),
            flags | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
            -1,
            0,
        )
    };
    if result as usize == usize::MAX {
        Err(host_errno())
    } else if result as GuestAddr != addr {
        // SAFETY: result is a fresh mapping of len bytes owned by this call.
        let _ = unsafe { munmap(result, len as Size) };
        Err(ENOMEM)
    } else {
        Ok(())
    }
}

/// Map a span of the shared backing file at a fixed guest address.
fn host_mmap_shared(
    addr: GuestAddr,
    len: u64,
    perms: Perms,
    fd: c_int,
    offset: Off,
) -> Result<(), c_int> {
    // SAFETY: the caller owns the address range and the descriptor, and passes a page-aligned
    // file offset that the file covers.
    let result = unsafe {
        mmap(
            addr as *mut c_void,
            len as Size,
            prot_bits(perms),
            MAP_SHARED | MAP_FIXED | MAP_NORESERVE,
            fd,
            offset,
        )
    };
    if result as usize == usize::MAX {
        Err(host_errno())
    } else if result as GuestAddr != addr {
        // SAFETY: result is a fresh mapping of len bytes owned by this call.
        let _ = unsafe { munmap(result, len as Size) };
        Err(ENOMEM)
    } else {
        Ok(())
    }
}

fn host_munmap(addr: GuestAddr, len: u64) {
    // SAFETY: the caller owns this mapping and passes its exact base and length.
    let _ = unsafe { munmap(addr as *mut c_void, len as Size) };
}

fn host_mprotect(addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
    // SAFETY: the range is mapped and owned by the guest address space.
    let result = unsafe { mprotect(addr as *mut c_void, len as Size, prot_bits(perms)) };
    if result == 0 {
        Ok(())
    } else {
        Err(MemError::new(addr, MemErrorKind::Other))
    }
}

/// One guest range backed by `MAP_SHARED` pages of the space's memfd.
///
/// The span is page aligned and never overlaps another span. `offset` is its page-aligned
/// offset in the backing file; `end - start` bytes of the file belong to it.
#[derive(Clone, Copy)]
struct SharedSpan {
    start: GuestAddr,
    end: GuestAddr,
    offset: u64,
}

/// A guest address space whose pages are host pages at the same address.
///
/// Only one HostSpace can exist in a process at a time: its reservations are host mappings, so a
/// second instance sees the first one's arenas as occupied. It is also not thread-safe; the
/// runner owns it exclusively.
pub struct HostSpace {
    vmas: Vec<Vma>,
    /// Index of the VMA the last [HostSpace::find_vma] hit: instruction fetches and data
    /// accesses cluster, so it is usually the next answer too. Only a hint: a stale index
    /// (the VMA list changed) simply misses the range check.
    last_vma: core::sync::atomic::AtomicUsize,
    zone_start: GuestAddr,
    zone_end: GuestAddr,
    /// Top of the top-down search for mappings without a usable hint (the guest's
    /// `mmap_base`).
    mmap_top: GuestAddr,
    brk_base: GuestAddr,
    brk: GuestAddr,
    /// Where guest mappings may go: the zone minus rox's withheld windows. Sorted, disjoint.
    regions: Vec<(GuestAddr, GuestAddr)>,
    /// Host address ranges this space owns (PROT_NONE placeholders or guest pages). Sorted,
    /// disjoint and coalesced. Mapping inside them uses `MAP_FIXED`; anything outside is
    /// claimed first with `MAP_FIXED_NOREPLACE`, so a host mapping is never replaced.
    reserved: Vec<(GuestAddr, GuestAddr)>,
    unavailable: Vec<(GuestAddr, GuestAddr)>,
    /// Backing file for guest `MAP_SHARED` ranges, created on first use (-1 before that).
    shared_fd: c_int,
    /// Bytes of `shared_fd` that have been sized with `ftruncate`.
    shared_len: u64,
    /// Next free page-aligned offset in `shared_fd`.
    shared_cursor: u64,
    /// Guest ranges currently mapped `MAP_SHARED` from `shared_fd`, sorted by start.
    shared: Vec<SharedSpan>,
    /// Bumped on every VMA or permission change (see [Memory::map_generation]).
    map_generation: u64,
    /// Top of the initial guest stack (see [`HostSpace::place_stack`]).
    stack_top: GuestAddr,
}

impl HostSpace {
    /// Create a space with the default guest layout (see [`GUEST_REGIONS`] and the
    /// address-space split in the crate documentation).
    ///
    /// The free parts of the guest regions below [`GUEST_RESERVE_END`] are reserved PROT_NONE
    /// up front (a few large `MAP_NORESERVE` mappings, which cost no memory), so later host
    /// allocations cannot land there. The initial stack goes at [`USER_STACK_TOP`] when the host
    /// left that window free, otherwise at the first free [`STACK_TOP_FALLBACKS`] entry.
    pub fn new() -> Self {
        let reserve: Vec<(GuestAddr, GuestAddr)> = GUEST_REGIONS
            .iter()
            .map(|&(start, end)| (start, end.min(GUEST_RESERVE_END)))
            .collect();
        let mut space = Self::build(&GUEST_REGIONS, &reserve);
        space.mmap_top = GUEST_RESERVE_END;
        space.place_stack(USER_STACK_TOP, &STACK_TOP_FALLBACKS);
        space
    }

    /// Reserve the initial-stack window under the first candidate top that is completely free
    /// for the guest, and make sure it is a guest region.
    ///
    /// A candidate inside this space's own reservation is free when no guest mapping overlaps
    /// it. Otherwise the window is claimed from the host; one that is only partly free is
    /// released again and the next candidate is tried, so the loader never meets a host mapping
    /// inside its stack. If no candidate is free the default window is kept with its holes,
    /// which is the old behaviour.
    pub fn place_stack(&mut self, preferred: GuestAddr, fallbacks: &[GuestAddr]) {
        for top in core::iter::once(preferred).chain(fallbacks.iter().copied()) {
            let start = top - GUEST_STACK_SIZE;
            if self.is_reserved(start, top) && !self.range_has_vma(start, top) {
                self.add_region(start, top, Vec::new(), Vec::new());
                return;
            }
            if self.overlaps_reserved(start, top) {
                continue;
            }
            let (kept, holes) = reserve_zone(start, top);
            if holes.is_empty() {
                self.add_region(start, top, kept, Vec::new());
                return;
            }
            for (chunk_start, chunk_end) in kept {
                // SAFETY: this chunk was reserved PROT_NONE just above and holds nothing yet.
                unsafe {
                    munmap(
                        chunk_start as *mut c_void,
                        (chunk_end - chunk_start) as Size,
                    );
                }
            }
        }
        let start = preferred - GUEST_STACK_SIZE;
        let (kept, holes) = reserve_zone(start, preferred);
        self.add_region(start, preferred, kept, holes);
    }

    fn add_region(
        &mut self,
        start: GuestAddr,
        end: GuestAddr,
        kept: RangeList,
        mut holes: RangeList,
    ) {
        if !self
            .regions
            .iter()
            .any(|&(region_start, region_end)| region_start <= start && end <= region_end)
        {
            self.regions.push((start, end));
            self.regions.sort_unstable();
        }
        for (chunk_start, chunk_end) in kept {
            self.add_reserved(chunk_start, chunk_end);
        }
        self.unavailable.append(&mut holes);
        self.unavailable.sort_unstable();
        self.zone_start = self.zone_start.min(start);
        self.zone_end = self.zone_end.max(end);
        self.stack_top = end;
    }

    /// Top of the initial guest stack this space reserved.
    pub const fn initial_stack_top(&self) -> GuestAddr {
        self.stack_top
    }

    /// Create a space covering a single region [zone_start, zone_end) (rounded to pages).
    pub fn with_zone(zone_start: GuestAddr, zone_end: GuestAddr) -> Self {
        Self::with_regions(&[(zone_start, zone_end)])
    }

    /// Create a space reserving the given guest arenas. The address zone is the hull of the
    /// regions; mappings are only accepted inside the union of the regions.
    pub fn with_regions(regions: &[(GuestAddr, GuestAddr)]) -> Self {
        Self::build(regions, regions)
    }

    /// Create a space whose mappings may go anywhere in `regions`, reserving the free parts of
    /// `reserve` eagerly.
    fn build(regions: &[(GuestAddr, GuestAddr)], reserve: &[(GuestAddr, GuestAddr)]) -> Self {
        let page_ranges = |ranges: &[(GuestAddr, GuestAddr)]| -> Vec<(GuestAddr, GuestAddr)> {
            let mut out: Vec<(GuestAddr, GuestAddr)> = ranges
                .iter()
                .map(|(start, end)| (align_down(*start, PAGE_SIZE), align_down(*end, PAGE_SIZE)))
                .filter(|(start, end)| start < end)
                .collect();
            out.sort_unstable();
            out
        };
        let regions = page_ranges(regions);
        let zone_start = regions.first().map(|range| range.0).unwrap_or(GUEST_MIN);
        let zone_end = regions.last().map(|range| range.1).unwrap_or(GUEST_MIN);
        let mut space = HostSpace {
            vmas: Vec::new(),
            last_vma: core::sync::atomic::AtomicUsize::new(0),
            map_generation: 0,
            stack_top: USER_STACK_TOP,
            zone_start,
            zone_end,
            mmap_top: zone_end,
            brk_base: zone_start,
            brk: zone_start,
            regions,
            reserved: Vec::new(),
            unavailable: Vec::new(),
            shared_fd: -1,
            shared_len: 0,
            shared_cursor: 0,
            shared: Vec::new(),
        };
        for (start, end) in page_ranges(reserve) {
            let (kept, mut holes) = reserve_zone(start, end);
            for (chunk_start, chunk_end) in kept {
                space.add_reserved(chunk_start, chunk_end);
            }
            space.unavailable.append(&mut holes);
        }
        space.unavailable.sort_unstable();
        space
    }

    /// Record `[start, end)` as owned by this space, coalescing with neighbours.
    fn add_reserved(&mut self, start: GuestAddr, end: GuestAddr) {
        if start >= end {
            return;
        }
        let first = self.reserved.partition_point(|&(_, stop)| stop < start);
        let mut new_start = start;
        let mut new_end = end;
        let mut last = first;
        while last < self.reserved.len() && self.reserved[last].0 <= end {
            new_start = new_start.min(self.reserved[last].0);
            new_end = new_end.max(self.reserved[last].1);
            last += 1;
        }
        self.reserved
            .splice(first..last, core::iter::once((new_start, new_end)));
    }

    /// Whether any byte of `[start, end)` is owned by this space.
    fn overlaps_reserved(&self, start: GuestAddr, end: GuestAddr) -> bool {
        let index = self.reserved.partition_point(|&(_, stop)| stop <= start);
        self.reserved
            .get(index)
            .is_some_and(|&(chunk_start, _)| chunk_start < end)
    }

    /// The parts of `[start, end)` this space does not own yet.
    fn unreserved_pieces(&self, start: GuestAddr, end: GuestAddr) -> RangeList {
        let mut pieces = Vec::new();
        let mut cursor = start;
        let mut index = self.reserved.partition_point(|&(_, stop)| stop <= start);
        while cursor < end {
            match self.reserved.get(index) {
                Some(&(chunk_start, chunk_end)) if chunk_start < end => {
                    if chunk_start > cursor {
                        pieces.push((cursor, chunk_start));
                    }
                    cursor = cursor.max(chunk_end);
                    index += 1;
                }
                _ => {
                    pieces.push((cursor, end));
                    break;
                }
            }
        }
        pieces
    }

    /// Claim the parts of `[start, end)` this space does not own from the host with
    /// PROT_NONE `MAP_FIXED_NOREPLACE` placeholders. All or nothing: a host mapping anywhere
    /// in the range releases what was claimed and reports a conflict.
    fn claim(&mut self, start: GuestAddr, end: GuestAddr) -> Result<(), MemError> {
        let pieces = self.unreserved_pieces(start, end);
        for (index, &(piece_start, piece_end)) in pieces.iter().enumerate() {
            if let Err(errno) = host_mmap(
                piece_start,
                piece_end - piece_start,
                Perms::NONE,
                MAP_FIXED_NOREPLACE,
            ) {
                for &(done_start, done_end) in &pieces[..index] {
                    host_munmap(done_start, done_end - done_start);
                }
                return Err(MemError::new(
                    piece_start,
                    if errno == EEXIST || errno == ENOMEM {
                        MemErrorKind::MapConflict
                    } else {
                        MemErrorKind::Other
                    },
                ));
            }
        }
        for (piece_start, piece_end) in pieces {
            self.add_reserved(piece_start, piece_end);
        }
        Ok(())
    }

    /// Guest arenas this space can map into.
    pub fn guest_regions(&self) -> &[(GuestAddr, GuestAddr)] {
        &self.regions
    }

    /// Create a space over [GUEST_MIN, end) for tests that want a small zone.
    pub fn with_end(end: GuestAddr) -> Self {
        Self::with_zone(GUEST_MIN, end)
    }

    /// Guest zone start.
    pub const fn zone_start(&self) -> GuestAddr {
        self.zone_start
    }

    /// Guest zone end (exclusive).
    pub const fn zone_end(&self) -> GuestAddr {
        self.zone_end
    }

    /// Ranges of the guest zone that the host already occupies and that cannot hold guest pages.
    pub fn unavailable_ranges(&self) -> &[(GuestAddr, GuestAddr)] {
        &self.unavailable
    }

    /// Bytes of the guest zone successfully reserved with PROT_NONE.
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved.iter().map(|(start, end)| end - start).sum()
    }

    /// Reserved guest chunks, sorted.
    pub fn reserved_ranges(&self) -> &[(GuestAddr, GuestAddr)] {
        &self.reserved
    }

    /// Whether the page containing `addr` is a `MAP_SHARED` range backed by the fork arena.
    pub fn is_fork_shared(&self, addr: GuestAddr) -> bool {
        self.find_shared(addr).is_some()
    }

    /// Offset of the page containing `addr` in the fork arena, when it is fork-shared.
    pub fn shared_backing(&self, addr: GuestAddr) -> Option<u64> {
        self.find_shared(addr)
            .map(|span| span.offset + (align_down(addr, PAGE_SIZE) - span.start))
    }

    /// Bytes of guest memory currently backed by `MAP_SHARED` pages.
    pub fn fork_shared_bytes(&self) -> u64 {
        self.shared.iter().map(|span| span.end - span.start).sum()
    }

    /// Whether this space has created its shared backing file.
    pub fn has_shared_backing(&self) -> bool {
        self.shared_fd >= 0
    }

    /// Back the guest `MAP_SHARED` ranges in `ranges` with pages of the shared arena.
    ///
    /// The T1/T2 dispatchers call this immediately before they fork the host process. Every
    /// page-aligned range that is mapped and not yet shared is copied into a private memfd and
    /// remapped `MAP_SHARED` at its guest address, so the host fork inherits one mapping both
    /// processes alias. Pages outside `ranges` keep their private host mapping and therefore
    /// keep the kernel's copy-on-write behaviour across the fork. A range that is already
    /// shared is left alone: re-mapping it would break aliasing with children that forked
    /// earlier.
    ///
    /// A range that cannot be moved (no memfd, a refused `mprotect`/`mmap`) is left as a
    /// private mapping; the fork then keeps the historical semantics instead of failing.
    pub fn share_fork_ranges(&mut self, ranges: &[(GuestAddr, GuestAddr)]) {
        for &(start, end) in ranges {
            if end > start {
                self.share_range(start, end);
            }
        }
    }

    /// Drop the inherited shared backing file in a host-fork child.
    ///
    /// The child keeps its inherited `MAP_SHARED` VMAs (the mappings hold the file open), but
    /// it must not allocate file offsets the parent may allocate too. It therefore closes the
    /// inherited descriptor and starts a fresh arena; ranges it made shared before the fork
    /// stay shared with the parent and are never converted again.
    pub fn after_fork_child(&mut self) {
        if self.shared_fd >= 0 {
            // SAFETY: the descriptor belongs to this space and is closed exactly once.
            let _ = unsafe { close(self.shared_fd) };
        }
        self.shared_fd = -1;
        self.shared_len = 0;
        self.shared_cursor = 0;
    }

    fn find_shared(&self, addr: GuestAddr) -> Option<SharedSpan> {
        self.shared
            .binary_search_by(|span| {
                if addr < span.start {
                    core::cmp::Ordering::Greater
                } else if addr >= span.end {
                    core::cmp::Ordering::Less
                } else {
                    core::cmp::Ordering::Equal
                }
            })
            .ok()
            .map(|index| self.shared[index])
    }

    fn insert_shared(&mut self, start: GuestAddr, end: GuestAddr, offset: u64) {
        self.shared.push(SharedSpan { start, end, offset });
        self.shared.sort_unstable_by_key(|span| span.start);
    }

    fn forget_shared(&mut self, start: GuestAddr, end: GuestAddr) {
        if self.shared.is_empty() || end <= start {
            return;
        }
        let mut updated = Vec::with_capacity(self.shared.len() + 1);
        for span in self.shared.drain(..) {
            if span.end <= start || span.start >= end {
                updated.push(span);
                continue;
            }
            if span.start < start {
                updated.push(SharedSpan {
                    start: span.start,
                    end: start,
                    offset: span.offset,
                });
            }
            if span.end > end {
                updated.push(SharedSpan {
                    start: end,
                    end: span.end,
                    offset: span.offset + (end - span.start),
                });
            }
        }
        self.shared = updated;
    }

    /// Guest pages whose mapping must be moved onto the shared arena, grouped into runs.
    ///
    /// Consecutive unshared pages of one VMA share permissions and are converted by a single
    /// `mmap`, which keeps a large `MAP_SHARED` mapping to one host mapping per VMA piece.
    fn unshared_runs(
        &self,
        start: GuestAddr,
        end: GuestAddr,
    ) -> Vec<(GuestAddr, GuestAddr, Perms)> {
        let mut runs: Vec<(GuestAddr, GuestAddr, Perms)> = Vec::new();
        let mut page = start;
        while page < end {
            let vma = self.find_vma(page);
            let convert = match vma {
                Some(vma) if self.find_shared(page).is_none() => Some(vma.perms),
                _ => None,
            };
            match (convert, runs.last_mut()) {
                (Some(perms), Some(last)) if last.1 == page && last.2 == perms => {
                    last.1 = page + PAGE_SIZE;
                }
                (Some(perms), _) => runs.push((page, page + PAGE_SIZE, perms)),
                (None, _) => {}
            }
            page += PAGE_SIZE;
        }
        runs
    }

    fn share_range(&mut self, start: GuestAddr, end: GuestAddr) {
        let runs = self.unshared_runs(start, end);
        for (run_start, run_end, perms) in runs {
            let _ = self.share_span(run_start, run_end, perms);
        }
    }

    /// Allocate a page-aligned span of the shared file that covers `len` bytes.
    fn reserve_shared(&mut self, len: u64) -> Result<(c_int, u64), c_int> {
        if self.shared_fd < 0 {
            // SAFETY: the name is a live NUL-terminated byte string and MFD_CLOEXEC only
            // selects a creation flag.
            let fd = unsafe { memfd_create(c"rox-guest-shared".as_ptr(), MFD_CLOEXEC) };
            if fd < 0 {
                return Err(host_errno());
            }
            self.shared_fd = fd;
        }
        let offset = self.shared_cursor;
        let file_end = offset.checked_add(len).ok_or(ENOMEM)?;
        if file_end > self.shared_len {
            // SAFETY: the descriptor is open and the length is a positive byte count.
            if unsafe { ftruncate(self.shared_fd, file_end as Off) } != 0 {
                return Err(host_errno());
            }
            self.shared_len = file_end;
        }
        self.shared_cursor = file_end;
        Ok((self.shared_fd, offset))
    }

    /// Move `[start, end)` onto a `MAP_SHARED` span, preserving its current bytes.
    fn share_span(&mut self, start: GuestAddr, end: GuestAddr, perms: Perms) -> Result<(), ()> {
        let len = end - start;
        let (fd, offset) = self.reserve_shared(len).map_err(|_| ())?;
        // pwrite reads the current bytes through this process's mapping, so the private page
        // must be readable for the copy even when the guest only asked for write or execute.
        let readable = perms | Perms::READ;
        if host_mprotect(start, len, readable).is_err() {
            return Err(());
        }
        let mut done = 0u64;
        while done < len {
            // SAFETY: the source is the live guest mapping [start, end) and the destination is
            // the sized shared file; the ranges do not overlap.
            let written = unsafe {
                pwrite(
                    fd,
                    (start + done) as *const c_void,
                    (len - done) as Size,
                    (offset + done) as Off,
                )
            };
            if written <= 0 {
                let _ = host_mprotect(start, len, perms);
                return Err(());
            }
            done += written as u64;
        }
        if host_mmap_shared(start, len, perms, fd, offset as Off).is_err() {
            let _ = host_mprotect(start, len, perms);
            return Err(());
        }
        self.insert_shared(start, end, offset);
        Ok(())
    }

    /// Current VMA list, sorted by address.
    pub fn vmas(&self) -> &[Vma] {
        &self.vmas
    }

    /// Find the VMA containing addr.
    pub fn find_vma(&self, addr: GuestAddr) -> Option<Vma> {
        use core::sync::atomic::Ordering::Relaxed;
        if let Some(vma) = self.vmas.get(self.last_vma.load(Relaxed))
            && vma.start <= addr
            && addr < vma.end
        {
            return Some(*vma);
        }
        let found = self
            .vmas
            .binary_search_by(|vma| {
                if addr < vma.start {
                    core::cmp::Ordering::Greater
                } else if addr >= vma.end {
                    core::cmp::Ordering::Less
                } else {
                    core::cmp::Ordering::Equal
                }
            })
            .ok();
        found.map(|index| {
            self.last_vma.store(index, Relaxed);
            self.vmas[index]
        })
    }

    /// Whether addr has a resident guest mapping.
    pub fn is_mapped(&self, addr: GuestAddr) -> bool {
        self.find_vma(addr).is_some()
    }

    /// Permissions of the page containing addr.
    pub fn page_perms(&self, addr: GuestAddr) -> Option<Perms> {
        self.find_vma(addr).map(|vma| vma.perms)
    }

    /// Number of distinct VMAs.
    pub fn vma_count(&self) -> usize {
        self.vmas.len()
    }

    /// Current program break (may be unaligned).
    pub const fn brk_current(&self) -> GuestAddr {
        self.brk
    }

    /// Program break at process start.
    pub const fn brk_base(&self) -> GuestAddr {
        self.brk_base
    }

    /// Set the program break base and reset the break to it.
    pub fn set_brk_base(&mut self, addr: GuestAddr) -> Result<(), MemError> {
        if addr & (PAGE_SIZE - 1) != 0 || addr < self.zone_start || addr > self.zone_end {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        self.brk_base = addr;
        self.brk = addr;
        Ok(())
    }

    /// brk(2): set the break, returning the break in use.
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
        let current_page = align_up(self.brk, PAGE_SIZE).unwrap_or(self.brk);
        if new_page > current_page {
            let len = new_page - current_page;
            if self
                .map_fixed_kind(current_page, len, Perms::RW, VmaKind::Heap)
                .is_err()
            {
                return self.brk;
            }
        } else if new_page < current_page {
            let len = current_page - new_page;
            let _ = AddressSpace::unmap(self, new_page, len);
        }
        self.brk = new;
        self.brk
    }

    fn is_reserved(&self, start: GuestAddr, end: GuestAddr) -> bool {
        let index = self.reserved.partition_point(|&(_, stop)| stop <= start);
        self.reserved
            .get(index)
            .is_some_and(|&(chunk_start, chunk_end)| chunk_start <= start && end <= chunk_end)
    }

    fn range_has_vma(&self, start: GuestAddr, end: GuestAddr) -> bool {
        let index = self.vmas.partition_point(|vma| vma.end <= start);
        self.vmas.get(index).is_some_and(|vma| vma.start < end)
    }

    fn validate_map(&self, addr: GuestAddr, len: u64) -> Result<u64, MemError> {
        if len == 0 || addr & (PAGE_SIZE - 1) != 0 {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        let len = page_len(len).ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        let end = addr
            .checked_add(len)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        if addr < self.zone_start || end > self.zone_end {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        }
        if !self
            .regions
            .iter()
            .any(|(start, stop)| *start <= addr && end <= *stop)
        {
            // Inside the zone but outside the guest regions: rox's own low window. To the guest
            // the range is simply taken, as if another mapping were there.
            return Err(MemError::new(addr, MemErrorKind::MapConflict));
        }
        Ok(end)
    }

    fn validate_unmap(&self, addr: GuestAddr, len: u64) -> Result<GuestAddr, MemError> {
        if len == 0 || addr & (PAGE_SIZE - 1) != 0 {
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

    fn map_reserved(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        let end = self.validate_map(addr, len)?;
        if self.range_has_vma(addr, end) {
            return Err(MemError::new(addr, MemErrorKind::MapConflict));
        }
        // Take ownership of any part of the range the host has not handed out yet; a host
        // mapping in the way is a conflict and leaves everything unchanged.
        self.claim(addr, end)?;
        // A fresh private mapping replaces any shared span that used to cover the range.
        self.forget_shared(addr, end);
        match host_mmap(addr, end - addr, perms, MAP_FIXED) {
            Ok(()) => {}
            Err(errno) if errno == EEXIST || errno == ENOMEM => {
                return Err(MemError::new(addr, MemErrorKind::MapConflict));
            }
            Err(_) => return Err(MemError::new(addr, MemErrorKind::Other)),
        }
        self.insert_vma(addr, end, perms, kind);
        Ok(())
    }

    fn insert_vma(&mut self, start: GuestAddr, end: GuestAddr, perms: Perms, kind: VmaKind) {
        self.map_generation = self.map_generation.wrapping_add(1);
        self.vmas.push(Vma {
            start,
            end,
            perms,
            kind,
        });
        self.vmas.sort_unstable_by_key(|vma| vma.start);
        let mut merged: Vec<Vma> = Vec::with_capacity(self.vmas.len());
        for vma in self.vmas.drain(..) {
            match merged.last_mut() {
                Some(last)
                    if last.end == vma.start
                        && last.perms == vma.perms
                        && last.kind == vma.kind =>
                {
                    last.end = vma.end;
                }
                _ => merged.push(vma),
            }
        }
        self.vmas = merged;
    }

    fn remove_vma_range(&mut self, start: GuestAddr, end: GuestAddr) {
        self.map_generation = self.map_generation.wrapping_add(1);
        let mut updated = Vec::with_capacity(self.vmas.len() + 1);
        for vma in self.vmas.drain(..) {
            if vma.end <= start || vma.start >= end {
                updated.push(vma);
                continue;
            }
            if vma.start < start {
                updated.push(Vma {
                    start: vma.start,
                    end: start,
                    perms: vma.perms,
                    kind: vma.kind,
                });
            }
            if vma.end > end {
                updated.push(Vma {
                    start: end,
                    end: vma.end,
                    perms: vma.perms,
                    kind: vma.kind,
                });
            }
        }
        self.vmas = updated;
    }

    fn set_vma_perms(&mut self, start: GuestAddr, end: GuestAddr, perms: Perms) {
        self.map_generation = self.map_generation.wrapping_add(1);
        let mut updated = Vec::with_capacity(self.vmas.len() + 2);
        for vma in self.vmas.drain(..) {
            if vma.end <= start || vma.start >= end {
                updated.push(vma);
                continue;
            }
            if vma.start < start {
                updated.push(Vma {
                    start: vma.start,
                    end: start,
                    perms: vma.perms,
                    kind: vma.kind,
                });
            }
            updated.push(Vma {
                start: vma.start.max(start),
                end: vma.end.min(end),
                perms,
                kind: vma.kind,
            });
            if vma.end > end {
                updated.push(Vma {
                    start: end,
                    end: vma.end,
                    perms: vma.perms,
                    kind: vma.kind,
                });
            }
        }
        self.vmas = updated;
    }

    fn check_mapped(&self, addr: GuestAddr, len: usize, access: Access) -> Result<(), MemError> {
        if len == 0 {
            return Ok(());
        }
        let end = addr
            .checked_add(len as u64)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        let mut current = addr;
        while current < end {
            let vma = self
                .find_vma(current)
                .ok_or(MemError::new(current, MemErrorKind::Unmapped))?;
            if !access.allowed(vma.perms) {
                return Err(MemError::new(current, MemErrorKind::Permission));
            }
            current = vma.end.min(end);
        }
        Ok(())
    }

    fn raw_copy_out(&self, addr: GuestAddr, buf: &mut [u8]) {
        // SAFETY: check_mapped verified that every byte is readable guest memory, and the guest
        // view is the host view, so the pointer is valid for buf.len() bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, buf.as_mut_ptr(), buf.len());
        }
    }

    /// [Memory::write] through a shared reference, for guest threads that run on their own
    /// host threads (milestone M4b of docs/design/PARALLEL-THREADS.md): the store is a plain
    /// host store into guest memory, exactly what translated code does, and the VMA table is
    /// only read. The caller guarantees no thread changes the VMA table meanwhile.
    pub fn write_shared(&self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        self.check_mapped(addr, buf.len(), Access::Write)?;
        // SAFETY: check_mapped verified that every byte is writable guest memory, and the guest
        // view is the host view.
        unsafe { Self::raw_store_shared(addr, buf) };
        Ok(())
    }

    /// The store of [HostSpace::write_shared], a function of its own so that the
    /// ThreadSanitizer suppression for guest-memory races (tools/tsan/suppressions.txt) names
    /// the copy and not the VMA lookup before it.
    ///
    /// # Safety
    ///
    /// `addr..addr + buf.len()` is writable guest memory.
    #[inline]
    unsafe fn raw_store_shared(addr: GuestAddr, buf: &[u8]) {
        // SAFETY: the caller's contract.
        unsafe {
            core::ptr::copy_nonoverlapping(buf.as_ptr(), addr as *mut u8, buf.len());
        }
    }

    /// [Memory::compare_exchange] through a shared reference (see [HostSpace::write_shared]).
    pub fn compare_exchange_shared(
        &self,
        addr: GuestAddr,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<u64, MemError> {
        if !matches!(size, 1 | 2 | 4 | 8) || !addr.is_multiple_of(size as u64) {
            return Err(MemError::new(addr, MemErrorKind::Unaligned));
        }
        self.check_mapped(addr, size, Access::Read)?;
        self.check_mapped(addr, size, Access::Write)?;
        // SAFETY: the range is mapped readable and writable guest memory, which is host memory
        // at the same address, and naturally aligned.
        Ok(unsafe { crate::atomic::compare_exchange(addr as *mut u8, size, expected, new) })
    }

    /// [Memory::compare_exchange_u128] through a shared reference (see
    /// [HostSpace::write_shared]).
    pub fn compare_exchange_u128_shared(
        &self,
        addr: GuestAddr,
        expected: u128,
        new: u128,
    ) -> Result<u128, MemError> {
        if !addr.is_multiple_of(16) {
            return Err(MemError::new(addr, MemErrorKind::Unaligned));
        }
        self.check_mapped(addr, 16, Access::Read)?;
        self.check_mapped(addr, 16, Access::Write)?;
        // SAFETY: as above, for 16 aligned bytes.
        Ok(unsafe { crate::atomic::compare_exchange_u128(addr as *mut u8, expected, new) })
    }

    fn raw_copy_in(&mut self, addr: GuestAddr, buf: &[u8]) {
        // SAFETY: check_mapped verified that every byte is writable guest memory, and the guest
        // view is the host view.
        unsafe {
            core::ptr::copy_nonoverlapping(buf.as_ptr(), addr as *mut u8, buf.len());
        }
    }

    /// Highest free guest range of `len` bytes below the mmap base, inside this space's
    /// reservation: the kernel's top-down placement for `mmap` without a usable hint.
    fn find_free_range(&self, len: u64) -> Result<GuestAddr, MemError> {
        let len = page_len(len).ok_or(MemError::new(0, MemErrorKind::BadAddress))?;
        if len == 0 {
            return Err(MemError::new(0, MemErrorKind::BadAddress));
        }
        for &(chunk_start, chunk_end) in self.reserved.iter().rev() {
            let top = chunk_end.min(self.mmap_top);
            if top <= chunk_start || top - chunk_start < len {
                continue;
            }
            // Walk the gaps between guest mappings downwards from the top of the chunk.
            let mut gap_end = top;
            let mut index = self.vmas.partition_point(|vma| vma.start < top);
            while index > 0 {
                let vma = self.vmas[index - 1];
                if vma.end <= chunk_start {
                    break;
                }
                let gap_start = vma.end.max(chunk_start);
                if gap_end > gap_start && gap_end - gap_start >= len {
                    return Ok(gap_end - len);
                }
                gap_end = gap_end.min(vma.start);
                index -= 1;
            }
            if gap_end > chunk_start && gap_end - chunk_start >= len {
                return Ok(gap_end - len);
            }
        }
        Err(MemError::new(0, MemErrorKind::OutOfMemory))
    }

    /// Lowest free guest range of `len` bytes below `limit`, inside this space's reservation.
    fn find_free_low(&self, len: u64, limit: GuestAddr) -> Option<GuestAddr> {
        let len = page_len(len)?;
        for &(chunk_start, chunk_end) in &self.reserved {
            if chunk_start >= limit {
                break;
            }
            let chunk_end = chunk_end.min(limit);
            let mut candidate = chunk_start;
            let mut index = self.vmas.partition_point(|vma| vma.end <= candidate);
            while candidate.checked_add(len)? <= chunk_end {
                match self.vmas.get(index) {
                    Some(vma) if vma.start < candidate + len => {
                        candidate = candidate.max(vma.end);
                        index += 1;
                    }
                    _ => return Some(candidate),
                }
            }
        }
        None
    }

    /// `MADV_DONTNEED` on private memory: drop the contents of the guest-mapped pages of
    /// `[addr, addr + len)` so the next access sees zero-filled pages, as Linux does for
    /// private anonymous memory. Fork-shared (`MAP_SHARED`) pages keep their contents.
    /// [`AddressSpace::map_file_private`]: back `[addr, addr + len)`, which must lie inside
    /// one private (not fork-shared) VMA, with a private mapping of `fd` at `offset`.
    ///
    /// `Ok(false)`: the arguments do not qualify (the range is untouched), or the host refused
    /// the file mapping and fresh zeroed anonymous pages were put back. Only a failure to put
    /// them back is an error.
    pub fn map_file_private(
        &mut self,
        addr: GuestAddr,
        len: u64,
        fd: c_int,
        offset: u64,
    ) -> Result<bool, MemError> {
        let aligned = |value: u64| value & (PAGE_SIZE - 1) == 0;
        if len == 0 || !aligned(addr) || !aligned(len) || !aligned(offset) || fd < 0 {
            return Ok(false);
        }
        let Some(end) = addr.checked_add(len) else {
            return Ok(false);
        };
        let Some(vma) = self.find_vma(addr) else {
            return Ok(false);
        };
        if end > vma.end
            || self
                .shared
                .iter()
                .any(|span| span.start < end && addr < span.end)
        {
            return Ok(false);
        }
        let Ok(offset) = Off::try_from(offset) else {
            return Ok(false);
        };
        // SAFETY: `[addr, end)` is a private guest mapping owned by this space (checked above),
        // and the caller passes an open descriptor; MAP_FIXED replaces exactly that range.
        let result = unsafe {
            mmap(
                addr as *mut c_void,
                len as Size,
                prot_bits(vma.perms),
                MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE,
                fd,
                offset,
            )
        };
        if result as GuestAddr == addr {
            return Ok(true);
        }
        if result as usize != usize::MAX {
            // SAFETY: a mapping somewhere else that this call created; it is not guest memory.
            let _ = unsafe { munmap(result, len as Size) };
        }
        // A failed MAP_FIXED may already have removed the old pages: map fresh zeroed pages
        // again, which is what the range held (the loader fills it after mapping).
        host_mmap(addr, len, vma.perms, MAP_FIXED)
            .map(|()| false)
            .map_err(|_| MemError::new(addr, MemErrorKind::Other))
    }

    pub fn discard(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        let index = self.vmas.partition_point(|vma| vma.end <= addr);
        let pieces: Vec<(GuestAddr, GuestAddr)> = self.vmas[index..]
            .iter()
            .take_while(|vma| vma.start < end)
            .map(|vma| (vma.start.max(addr), vma.end.min(end)))
            .collect();
        for (start, stop) in pieces {
            let mut page = start;
            while page < stop {
                // Coalesce runs of pages that are not fork-shared.
                let shared = self.find_shared(page);
                let run_end = match shared {
                    Some(span) => span.end.min(stop),
                    None => {
                        let next = self
                            .shared
                            .iter()
                            .map(|span| span.start)
                            .filter(|&span_start| span_start > page)
                            .min()
                            .unwrap_or(stop);
                        next.min(stop)
                    }
                };
                if shared.is_none() {
                    // SAFETY: [page, run_end) is a private guest mapping owned by this space.
                    let result = unsafe {
                        madvise(page as *mut c_void, (run_end - page) as Size, MADV_DONTNEED)
                    };
                    if result != 0 {
                        return Err(MemError::new(page, MemErrorKind::Other));
                    }
                }
                page = run_end;
            }
        }
        Ok(())
    }
}

impl Default for HostSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for HostSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostSpace")
            .field("zone", &(self.zone_start..self.zone_end))
            .field("vmas", &self.vmas)
            .field("reserved_bytes", &self.reserved_bytes())
            .field("fork_shared_bytes", &self.fork_shared_bytes())
            .field("unavailable", &self.unavailable)
            .finish_non_exhaustive()
    }
}

impl Drop for HostSpace {
    fn drop(&mut self) {
        for vma in &self.vmas {
            host_munmap(vma.start, vma.len());
        }
        for (start, end) in &self.reserved {
            host_munmap(*start, end - start);
        }
        if self.shared_fd >= 0 {
            // SAFETY: the descriptor belongs to this space and is closed exactly once.
            let _ = unsafe { close(self.shared_fd) };
            self.shared_fd = -1;
        }
    }
}

impl Memory for HostSpace {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        self.check_mapped(addr, buf.len(), Access::Read)?;
        self.raw_copy_out(addr, buf);
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        self.check_mapped(addr, buf.len(), Access::Write)?;
        self.raw_copy_in(addr, buf);
        Ok(())
    }

    fn map_generation(&self) -> Option<&u64> {
        Some(&self.map_generation)
    }

    fn access_span(&self, addr: GuestAddr, write: bool) -> Option<(GuestAddr, GuestAddr)> {
        let vma = self.find_vma(addr)?;
        let allowed =
            Access::Read.allowed(vma.perms) && (!write || Access::Write.allowed(vma.perms));
        allowed.then_some((vma.start, vma.end))
    }

    fn fetch(&self, pc: GuestAddr) -> Result<u32, MemError> {
        self.check_mapped(pc, 4, Access::Fetch)?;
        let mut bytes = [0u8; 4];
        self.raw_copy_out(pc, &mut bytes);
        Ok(u32::from_le_bytes(bytes))
    }

    fn compare_exchange(
        &mut self,
        addr: GuestAddr,
        size: usize,
        expected: u64,
        new: u64,
    ) -> Result<u64, MemError> {
        if !matches!(size, 1 | 2 | 4 | 8) || !addr.is_multiple_of(size as u64) {
            return Err(MemError::new(addr, MemErrorKind::Unaligned));
        }
        self.check_mapped(addr, size, Access::Read)?;
        self.check_mapped(addr, size, Access::Write)?;
        // SAFETY: the range is mapped readable and writable guest memory, which is host memory
        // at the same address, and naturally aligned.
        Ok(unsafe { crate::atomic::compare_exchange(addr as *mut u8, size, expected, new) })
    }

    fn compare_exchange_u128(
        &mut self,
        addr: GuestAddr,
        expected: u128,
        new: u128,
    ) -> Result<u128, MemError> {
        if !addr.is_multiple_of(16) {
            return Err(MemError::new(addr, MemErrorKind::Unaligned));
        }
        self.check_mapped(addr, 16, Access::Read)?;
        self.check_mapped(addr, 16, Access::Write)?;
        // SAFETY: as above, for 16 aligned bytes.
        Ok(unsafe { crate::atomic::compare_exchange_u128(addr as *mut u8, expected, new) })
    }
}

impl AddressSpace for HostSpace {
    fn stack_top(&self) -> GuestAddr {
        self.stack_top
    }

    fn map_fixed_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        self.map_reserved(addr, len, perms, kind)
    }

    fn map_file_private(
        &mut self,
        addr: GuestAddr,
        len: u64,
        fd: i32,
        offset: u64,
    ) -> Result<bool, MemError> {
        HostSpace::map_file_private(self, addr, len, fd, offset)
    }

    fn map_fixed_replace_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        let end = self.validate_map(addr, len)?;
        let _ = AddressSpace::unmap(self, addr, len);
        self.map_reserved(addr, end - addr, perms, kind)
    }

    fn map_anon_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        let addr = self.find_free_range(len)?;
        self.map_reserved(addr, len, perms, kind)?;
        Ok(addr)
    }

    fn map_anon_hint_kind(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        if let Some(hint) = hint {
            let aligned = align_down(hint, PAGE_SIZE);
            // Linux uses a hint whenever the whole range is free; here that also means the
            // host has not mapped anything there (map_reserved claims it NOREPLACE).
            if let Some(end) = page_len(len).and_then(|len| aligned.checked_add(len))
                && aligned >= self.zone_start
                && end <= self.zone_end
                && !self.range_has_vma(aligned, end)
                && self.map_reserved(aligned, len, perms, kind).is_ok()
            {
                return Ok(aligned);
            }
        }
        self.map_anon_kind(len, perms, kind)
    }

    fn map_code_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        if let Some(addr) = self.find_free_low(len, SHADOW_BASE)
            && self.map_reserved(addr, len, perms, kind).is_ok()
        {
            return Ok(addr);
        }
        self.map_anon_kind(len, perms, kind)
    }

    fn mprotect(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        let mut page = addr;
        while page < end {
            if !self.is_mapped(page) {
                return Err(MemError::new(page, MemErrorKind::Unmapped));
            }
            page += PAGE_SIZE;
        }
        host_mprotect(addr, end - addr, perms)?;
        self.set_vma_perms(addr, end, perms);
        Ok(())
    }

    fn unmap(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        // Only touch the parts of the request that are actually guest-mapped. A partially
        // unmapped munmap is legal for a guest, and the unmapped part may be host memory that
        // must not be disturbed (MAP_FIXED on it would replace the host mapping).
        let mut pieces: Vec<(GuestAddr, GuestAddr)> = self
            .vmas
            .iter()
            .filter(|vma| vma.start < end && addr < vma.end)
            .map(|vma| (vma.start.max(addr), vma.end.min(end)))
            .collect();
        pieces.sort_unstable();
        for (start, stop) in pieces {
            // One `mmap(MAP_FIXED, PROT_NONE)` replaces the pages and keeps the range
            // reserved in a single step: with several host threads (parallel guest threads) a
            // `munmap` followed by a re-reservation would leave a window in which a host
            // allocation (a thread stack, a malloc arena) could land in guest space.
            if host_mmap(start, stop - start, Perms::NONE, MAP_FIXED).is_err() {
                host_munmap(start, stop - start);
            }
            self.remove_vma_range(start, stop);
            self.forget_shared(start, stop);
        }
        Ok(())
    }

    fn set_brk_base(&mut self, addr: GuestAddr) -> Result<(), MemError> {
        HostSpace::set_brk_base(self, addr)
    }

    fn brk(&mut self, new: GuestAddr) -> GuestAddr {
        HostSpace::brk(self, new)
    }

    fn is_mapped(&self, addr: GuestAddr) -> bool {
        HostSpace::is_mapped(self, addr)
    }

    fn page_perms(&self, addr: GuestAddr) -> Option<Perms> {
        HostSpace::page_perms(self, addr)
    }

    fn vmas(&self) -> &[Vma] {
        &self.vmas
    }

    fn zone_start(&self) -> GuestAddr {
        self.zone_start
    }

    fn zone_end(&self) -> GuestAddr {
        self.zone_end
    }

    fn brk_current(&self) -> GuestAddr {
        self.brk
    }

    fn brk_base(&self) -> GuestAddr {
        self.brk_base
    }

    fn host_identity(&self) -> bool {
        true
    }

    fn discard(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        HostSpace::discard(self, addr, len)
    }
}

/// A list of address ranges.
type RangeList = Vec<(GuestAddr, GuestAddr)>;

/// Reserve the free parts of [start, end) in the host process.
fn reserve_zone(start: GuestAddr, end: GuestAddr) -> (RangeList, RangeList) {
    let mut reserved = Vec::new();
    let mut unavailable = Vec::new();
    let mut pending = vec![(start, end)];
    #[cfg(rox_tsan)]
    tsan_skip_mapped(start, end, &mut pending, &mut unavailable);
    while let Some((chunk_start, chunk_end)) = pending.pop() {
        if chunk_start >= chunk_end {
            continue;
        }
        match host_mmap(
            chunk_start,
            chunk_end - chunk_start,
            Perms::NONE,
            MAP_FIXED_NOREPLACE,
        ) {
            Ok(()) => reserved.push((chunk_start, chunk_end)),
            Err(_) if chunk_end - chunk_start <= MIN_RESERVE_CHUNK => {
                unavailable.push((chunk_start, chunk_end));
            }
            Err(_) => {
                let span = chunk_end - chunk_start;
                let middle = align_down(chunk_start + span / 2, PAGE_SIZE);
                if middle <= chunk_start || middle >= chunk_end {
                    unavailable.push((chunk_start, chunk_end));
                } else {
                    pending.push((chunk_start, middle));
                    pending.push((middle, chunk_end));
                }
            }
        }
    }
    reserved.sort_unstable();
    unavailable.sort_unstable();
    (reserved, unavailable)
}

/// ThreadSanitizer builds only (`--cfg rox_tsan`, tools/tsan/tsan.sh): the sanitizer's shadow
/// and its protected gaps cover most of the address space, and bisecting a zone around them
/// costs two million failing `mmap` calls (19 s) per process. Take what the host already
/// mapped from `/proc/self/maps` and only probe the gaps.
#[cfg(rox_tsan)]
fn tsan_skip_mapped(
    start: GuestAddr,
    end: GuestAddr,
    pending: &mut Vec<(GuestAddr, GuestAddr)>,
    unavailable: &mut RangeList,
) {
    unsafe extern "C" {
        fn open(path: *const c_char, flags: c_int, ...) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: Size) -> isize;
    }
    let mut bytes: Vec<u8> = Vec::new();
    // SAFETY: a NUL-terminated path, a buffer of the stated size, and a descriptor this
    // function opened and closes.
    unsafe {
        let fd = open(c"/proc/self/maps".as_ptr(), 0);
        if fd < 0 {
            return;
        }
        let mut chunk = [0u8; 4096];
        loop {
            let got = read(fd, chunk.as_mut_ptr().cast(), chunk.len() as Size);
            if got <= 0 {
                break;
            }
            bytes.extend_from_slice(&chunk[..got as usize]);
        }
        close(fd);
    }
    let Ok(maps) = core::str::from_utf8(&bytes) else {
        return;
    };
    pending.clear();
    let mut cursor = start;
    for line in maps.lines() {
        let Some((low, high)) = line
            .split_whitespace()
            .next()
            .and_then(|range| range.split_once('-'))
            .and_then(|(low, high)| {
                Some((
                    u64::from_str_radix(low, 16).ok()?,
                    u64::from_str_radix(high, 16).ok()?,
                ))
            })
        else {
            continue;
        };
        let (low, high) = (low.max(start), high.min(end));
        if low >= high || high <= cursor {
            continue;
        }
        if low > cursor {
            pending.push((cursor, low));
        }
        unavailable.push((low.max(cursor), high));
        cursor = high;
    }
    if cursor < end {
        pending.push((cursor, end));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x10_0000_0000;

    fn space(offset: u64) -> HostSpace {
        HostSpace::with_zone(BASE + offset, BASE + offset + 0x20_0000)
    }

    #[test]
    fn reserves_free_zone_and_reports_host_holes() {
        let host = space(0);
        assert!(host.reserved_bytes() > 0);
        let reserved: u64 = host.reserved_bytes();
        let unavailable: u64 = host
            .unavailable_ranges()
            .iter()
            .map(|(start, end)| end - start)
            .sum();
        assert_eq!(reserved + unavailable, 0x20_0000);
    }

    #[test]
    fn compare_exchange_is_a_checked_host_atomic() {
        let mut host = space(0x160_0000);
        let addr = BASE + 0x160_0000 + 0x10000;
        if host.map_fixed(addr, PAGE_SIZE, Perms::RW).is_err()
            || host
                .map_fixed(addr + PAGE_SIZE, PAGE_SIZE, Perms::READ)
                .is_err()
        {
            return;
        }
        host.write_u64(addr, 5).unwrap();
        assert_eq!(host.compare_exchange(addr, 8, 5, 9), Ok(5));
        assert_eq!(host.read_u64(addr), Ok(9));
        assert_eq!(host.compare_exchange(addr, 4, 5, 1), Ok(9));
        assert_eq!(host.read_u64(addr), Ok(9));
        assert_eq!(
            host.compare_exchange(addr + 2, 4, 0, 1).unwrap_err().kind,
            MemErrorKind::Unaligned
        );
        assert_eq!(host.compare_exchange_u128(addr, 9, 3), Ok(9));
        assert_eq!(host.read_u64(addr), Ok(3));
        // Read-only memory faults even when the comparison would fail.
        assert_eq!(
            host.compare_exchange(addr + PAGE_SIZE, 8, 1, 2)
                .unwrap_err()
                .kind,
            MemErrorKind::Permission
        );
    }

    #[test]
    fn identity_mapping_is_host_memory() {
        let mut host = space(0x40_0000);
        let addr = BASE + 0x40_0000 + 0x10000;
        if host.map_fixed(addr, PAGE_SIZE, Perms::RW).is_err() {
            return;
        }
        host.write_u64(addr, 0x1122_3344_5566_7788).unwrap();
        // SAFETY: the identity mapping above means addr is readable host memory.
        let raw = unsafe { core::ptr::read_unaligned(addr as *const u64) };
        assert_eq!(raw, 0x1122_3344_5566_7788);
        // SAFETY: and writable.
        unsafe { core::ptr::write_unaligned(addr as *mut u64, 0xaa) };
        assert_eq!(host.read_u64(addr).unwrap(), 0xaa);
    }

    #[test]
    fn mprotect_unmap_and_fetch_permissions() {
        let mut host = space(0x60_0000);
        let addr = BASE + 0x60_0000 + 0x10000;
        if host.map_fixed(addr, 2 * PAGE_SIZE, Perms::RW).is_err() {
            return;
        }
        host.write_u32(addr, 0xd503_201f).unwrap();
        assert_eq!(host.fetch(addr).unwrap_err().kind, MemErrorKind::Permission);
        host.mprotect(addr, PAGE_SIZE, Perms::RX).unwrap();
        assert_eq!(host.fetch(addr).unwrap(), 0xd503_201f);
        assert_eq!(
            host.write_u8(addr, 0).unwrap_err().kind,
            MemErrorKind::Permission
        );
        assert_eq!(
            host.mprotect(addr + 2 * PAGE_SIZE, PAGE_SIZE, Perms::READ)
                .unwrap_err()
                .kind,
            MemErrorKind::Unmapped
        );
        host.unmap(addr, 2 * PAGE_SIZE).unwrap();
        assert_eq!(host.read_u8(addr).unwrap_err().kind, MemErrorKind::Unmapped);
        assert!(!host.is_mapped(addr));
        host.map_fixed(addr, PAGE_SIZE, Perms::RW).unwrap();
        assert_eq!(host.read_u64(addr).unwrap(), 0);
    }

    #[test]
    fn anon_allocations_avoid_each_other() {
        let mut host = space(0x80_0000);
        let first = host.map_anon(3 * PAGE_SIZE, Perms::RW).unwrap();
        let second = host.map_anon(PAGE_SIZE, Perms::RW).unwrap();
        assert_eq!(first % PAGE_SIZE, 0);
        assert!(first + 3 * PAGE_SIZE <= second || second + PAGE_SIZE <= first);
        host.write_u8(first, 1).unwrap();
        host.write_u8(second, 2).unwrap();
        assert_eq!(host.read_u8(first).unwrap(), 1);
        assert_eq!(host.read_u8(second).unwrap(), 2);
        // Placement is top-down, so free space lies below both mappings.
        let below = first.min(second) - 8 * PAGE_SIZE;
        let hinted = host
            .map_anon_hint(Some(below), PAGE_SIZE, Perms::READ)
            .unwrap();
        assert_eq!(hinted, below);
    }

    #[test]
    fn brk_grows_and_shrinks() {
        let mut host = space(0xa0_0000);
        host.set_brk_base(BASE + 0xa0_0000 + 0x10000).unwrap();
        let base = host.brk(0);
        let grown = base + 0x2000;
        assert_eq!(host.brk(grown), grown);
        assert_eq!(host.read_u8(grown - 1).unwrap(), 0);
        host.write_u8(grown - 1, 7).unwrap();
        assert_eq!(host.read_u8(grown - 1).unwrap(), 7);
        assert_eq!(host.brk(base), base);
        assert_eq!(
            host.read_u8(grown - 1).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
        assert_eq!(host.brk(BASE), host.brk(0));
    }

    /// The permission/flags column of /proc/self/maps for the mapping holding `addr`.
    fn host_map_flags(addr: GuestAddr) -> Option<std::string::String> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        maps.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            let range = fields.next()?;
            let (start, end) = range.split_once('-')?;
            let start = u64::from_str_radix(start, 16).ok()?;
            let end = u64::from_str_radix(end, 16).ok()?;
            if addr >= start && addr < end {
                fields.next().map(std::string::String::from)
            } else {
                None
            }
        })
    }

    #[test]
    fn map_shared_ranges_move_to_a_shared_memfd() {
        let mut host = space(0xe0_0000);
        let shared = BASE + 0xe0_0000 + 0x10000;
        let private = shared + 2 * PAGE_SIZE;
        if host.map_fixed(shared, 2 * PAGE_SIZE, Perms::RW).is_err()
            || host.map_fixed(private, PAGE_SIZE, Perms::RW).is_err()
        {
            return;
        }
        host.write_u64(shared, 0x1122_3344_5566_7788).unwrap();
        host.write_u64(shared + PAGE_SIZE, 0x99aa_bbcc_ddee_ff00)
            .unwrap();
        host.write_u64(private, 0x5a5a).unwrap();

        host.share_fork_ranges(&[(shared, shared + 2 * PAGE_SIZE)]);

        assert!(host.is_fork_shared(shared));
        assert!(host.is_fork_shared(shared + PAGE_SIZE - 1));
        assert!(!host.is_fork_shared(private));
        assert_eq!(host.fork_shared_bytes(), 2 * PAGE_SIZE);
        assert_eq!(host.read_u64(shared).unwrap(), 0x1122_3344_5566_7788);
        assert_eq!(
            host.read_u64(shared + PAGE_SIZE).unwrap(),
            0x99aa_bbcc_ddee_ff00
        );
        assert_eq!(host.read_u64(private).unwrap(), 0x5a5a);
        // The remapped pages are still ordinary writable guest memory.
        host.write_u64(shared + 8, 7).unwrap();
        assert_eq!(host.read_u64(shared + 8).unwrap(), 7);
        // And the host kernel really sees a shared mapping for them, private for the other.
        assert_eq!(
            host_map_flags(shared)
                .as_deref()
                .map(|flags| flags.ends_with('s')),
            Some(true)
        );
        assert_eq!(
            host_map_flags(private)
                .as_deref()
                .map(|flags| flags.ends_with('p')),
            Some(true)
        );
    }

    #[test]
    fn sharing_a_range_again_keeps_its_backing() {
        let mut host = space(0x100_0000);
        let addr = BASE + 0x100_0000 + 0x10000;
        if host.map_fixed(addr, 2 * PAGE_SIZE, Perms::RW).is_err() {
            return;
        }
        host.write_u64(addr, 0xfeed).unwrap();
        host.share_fork_ranges(&[(addr, addr + 2 * PAGE_SIZE)]);
        let offset = host.shared_backing(addr).expect("shared backing");
        // A later fork must not move already-shared pages to a new segment: that would break
        // aliasing with children that forked earlier.
        host.share_fork_ranges(&[(addr, addr + 2 * PAGE_SIZE)]);
        assert_eq!(host.shared_backing(addr), Some(offset));
        assert_eq!(host.fork_shared_bytes(), 2 * PAGE_SIZE);
        assert_eq!(host.read_u64(addr).unwrap(), 0xfeed);

        // An mprotect split does not turn the pages private again.
        host.mprotect(addr, PAGE_SIZE, Perms::READ).unwrap();
        host.share_fork_ranges(&[(addr, addr + 2 * PAGE_SIZE)]);
        assert_eq!(host.shared_backing(addr), Some(offset));
        assert!(host.is_fork_shared(addr + PAGE_SIZE));
        assert_eq!(host.read_u64(addr).unwrap(), 0xfeed);
    }

    #[test]
    fn a_fork_child_starts_a_fresh_shared_arena() {
        let mut host = space(0x120_0000);
        let inherited = BASE + 0x120_0000 + 0x10000;
        let fresh = inherited + PAGE_SIZE;
        if host.map_fixed(inherited, PAGE_SIZE, Perms::RW).is_err()
            || host.map_fixed(fresh, PAGE_SIZE, Perms::RW).is_err()
        {
            return;
        }
        host.write_u64(inherited, 0xc0ffee).unwrap();
        host.share_fork_ranges(&[(inherited, inherited + PAGE_SIZE)]);
        assert!(host.has_shared_backing());

        // What a host-fork child does before it maps anything of its own.
        host.after_fork_child();
        assert!(!host.has_shared_backing());
        assert!(host.is_fork_shared(inherited));
        assert_eq!(host.read_u64(inherited).unwrap(), 0xc0ffee);

        host.share_fork_ranges(&[(fresh, fresh + PAGE_SIZE)]);
        assert!(host.has_shared_backing());
        // The child's own arena is separate: its first segment starts at offset zero and can
        // never collide with an offset the parent allocates later.
        assert_eq!(host.shared_backing(fresh), Some(0));
        assert!(host.is_fork_shared(inherited));
    }

    #[test]
    fn unmapping_forgets_a_shared_span() {
        let mut host = space(0x140_0000);
        let addr = BASE + 0x140_0000 + 0x10000;
        if host.map_fixed(addr, 2 * PAGE_SIZE, Perms::RW).is_err() {
            return;
        }
        host.write_u64(addr, 1).unwrap();
        host.share_fork_ranges(&[(addr, addr + 2 * PAGE_SIZE)]);
        let offset = host.shared_backing(addr).unwrap();

        host.unmap(addr + PAGE_SIZE, PAGE_SIZE).unwrap();
        assert!(host.is_fork_shared(addr));
        assert!(!host.is_fork_shared(addr + PAGE_SIZE));
        assert_eq!(host.fork_shared_bytes(), PAGE_SIZE);

        // A fresh private mapping at the same address is not shared until it is asked to be.
        host.map_fixed(addr + PAGE_SIZE, PAGE_SIZE, Perms::RW)
            .unwrap();
        assert!(!host.is_fork_shared(addr + PAGE_SIZE));
        host.write_u64(addr + PAGE_SIZE, 2).unwrap();
        host.share_fork_ranges(&[(addr + PAGE_SIZE, addr + 2 * PAGE_SIZE)]);
        assert!(host.is_fork_shared(addr + PAGE_SIZE));
        assert_ne!(
            host.shared_backing(addr + PAGE_SIZE),
            Some(offset + PAGE_SIZE)
        );
        assert_eq!(host.read_u64(addr + PAGE_SIZE).unwrap(), 2);
    }

    #[test]
    fn rejects_conflicts_and_out_of_zone() {
        let mut host = space(0xc0_0000);
        let addr = BASE + 0xc0_0000 + 0x10000;
        if host.map_fixed(addr, PAGE_SIZE, Perms::RW).is_err() {
            return;
        }
        assert_eq!(
            host.map_fixed(addr, PAGE_SIZE, Perms::RW).unwrap_err().kind,
            MemErrorKind::MapConflict
        );
        assert_eq!(
            host.map_fixed(addr + 0x800, PAGE_SIZE, Perms::RW)
                .unwrap_err()
                .kind,
            MemErrorKind::BadAddress
        );
        assert_eq!(
            host.map_fixed(0, PAGE_SIZE, Perms::RW).unwrap_err().kind,
            MemErrorKind::BadAddress
        );
        host.map_fixed_replace(addr, PAGE_SIZE, Perms::RW).unwrap();
        assert_eq!(host.read_u64(addr).unwrap(), 0);
    }
}
