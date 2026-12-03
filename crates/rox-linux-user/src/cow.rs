//! Copy-on-write guest address space.
//!
//! VmSpace stores every resident page in a private box and has no hook for sharing one page
//! between two address spaces. The linux-user process model needs that hook for fork, so this
//! module provides a second implementation of the AddressSpace/Memory contract with a
//! copy-on-write page store:
//!
//! * a page is **private** (Box<[u8; 4096]>), **fork-shared** (Arc<Box<[u8; 4096]>>) or
//!   **externally shared** (Rc<SharedPage>: a MAP_SHARED mapping whose writes every process
//!   that maps it must observe);
//! * fork converts every private page of the parent to a fork-shared page in place (moving the
//!   box into the Arc, not copying its bytes) and gives the child a map entry that points at the
//!   same Arc; the reference count is the Arc strong count;
//! * a guest write to a fork-shared page first *privatises* it: a sole owner takes the box back
//!   through Arc::try_unwrap, otherwise the bytes are copied once into a new box;
//! * a guest write to an externally shared page is applied in place, so a child's write to a
//!   MAP_SHARED mapping is visible to its parent (and to every later fork);
//! * unmapping a range drops the map entries and therefore the references, so the last user of
//!   a page frees it; exiting a process drops its whole CowSpace.
//!
//! Mapping metadata (VMAs, permissions, the program break, the anonymous cursor and the
//! reserved shadow/code-cache ranges) is per process and is recreated on fork; only page
//! *contents* are shared. This keeps mprotect and munmap local to one process, exactly as the
//! kernel's per-process page tables do.
//!
//! The externally shared model covers exactly the LTP-relevant case: a mapping the guest marked
//! MAP_SHARED, inherited by processes that fork after it was created. It is not a page cache.
//! A file-backed mapping is filled from the file once; `msync(MS_SYNC|MS_ASYNC)` writes the
//! shared pages back over the file's current size and `msync(MS_INVALIDATE)` re-reads them, but
//! `munmap`, a write through a separately opened file descriptor and two independent mmaps of
//! the same file are not coherent with the mapping, and a write-back is not tracked page by page.
//! A shared mapping created after a fork is not visible in the child, as on Linux, and only
//! pages inside a recorded MAP_SHARED range stay coherent across forks.
//!
//! The rest of the address-space contract is a copy of the VmSpace implementation: the same
//! zone, the same permission checks, the same brk bookkeeping and the same VMA derivation.
//! Keeping the page store here means the T1/T2 identity-mapped HostSpace and every existing
//! VmSpace user keep their current guarantees; the runner simply loads T0 images into a CowSpace
//! instead. The T1/T2 bridge solves the same problem at the host-kernel level: before it forks
//! the emulator it remaps the guest's MAP_SHARED ranges onto a memfd using `MAP_SHARED`, so the
//! host fork aliases exactly those pages (see `rox_mem::HostSpace::share_fork_ranges`).

use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use rox_mem::{
    AddressSpace, CACHE_END, GUEST_MAX, GUEST_MIN, GUEST_RESERVE_END, GuestAddr, MemError,
    MemErrorKind, Memory, PAGE_SIZE, Perms, SHADOW_BASE, Vma, VmaKind, align_down, align_up,
    page_base, page_len, page_offset,
};

use crate::process::ProcessSpace;

const PAGE_BYTES: usize = PAGE_SIZE as usize;

/// One resident page's contents.
// The Box inside the Arc is deliberate: on a sole-owner write Arc::try_unwrap returns the Box
// without copying the 4 KiB page into a new allocation, whereas Arc<[u8; N]> would have to move
// the array through the stack. Clippy's redundant_allocation lint does not model that.
#[allow(clippy::redundant_allocation)]
enum PageData {
    /// Transient placeholder used while a page is being converted; never observable.
    Empty,
    /// Contents owned by this address space alone.
    Private(Box<[u8; PAGE_BYTES]>),
    /// Contents shared copy-on-write after a fork. The Arc strong count is the number of
    /// address spaces mapping this page; the first write in each makes a private copy.
    Shared(Arc<Box<[u8; PAGE_BYTES]>>),
    /// A MAP_SHARED page: every address space that maps it aliases the same bytes, and a write
    /// through any of them is visible to all of them immediately. The reference is an `Rc`
    /// because a guest address space is owned by the single-threaded runner.
    External(Rc<SharedPage>),
}

/// The contents of one externally shared page.
///
/// The raw pointer is what makes writes through two address spaces alias. It is sound here
/// because one emulator host thread drives every guest process: an externally shared page is
/// never accessed concurrently, and every access goes through the raw pointer instead of
/// holding a `&mut` borrow across the two address spaces.
///
/// The bytes either live in a heap page this value owns (a converted private or fork-shared
/// page keeps its existing allocation instead of copying the 4 KiB array through the stack)
/// or in host memory another owner keeps mapped: a System V shared memory attach, whose pages
/// must stay coherent with every other host process that attached the segment.
struct SharedPage {
    bytes: *mut [u8; PAGE_BYTES],
    /// `None` when `bytes` came from `Box::into_raw` and is freed with this value; otherwise
    /// the owner that keeps the host memory mapped.
    host_owner: Option<Rc<dyn core::any::Any>>,
}

impl SharedPage {
    fn from_box(bytes: Box<[u8; PAGE_BYTES]>) -> Self {
        SharedPage {
            bytes: Box::into_raw(bytes),
            host_owner: None,
        }
    }
}

impl Drop for SharedPage {
    fn drop(&mut self) {
        if self.host_owner.is_none() {
            // SAFETY: a page without a host owner was created from Box::into_raw in from_box
            // and is freed exactly once, here.
            drop(unsafe { Box::from_raw(self.bytes) });
        }
    }
}

impl PageData {
    fn zeroed() -> Self {
        PageData::Private(Box::new([0u8; PAGE_BYTES]))
    }

    fn bytes(&self) -> &[u8; PAGE_BYTES] {
        match self {
            PageData::Private(bytes) => bytes,
            PageData::Shared(bytes) => bytes,
            // SAFETY: see SharedPage: the runner is single-threaded, so no other address space
            // can be writing this page while the borrow is live.
            PageData::External(page) => unsafe { &*page.bytes },
            PageData::Empty => unreachable!("a page is never observed while Empty"),
        }
    }
}

/// All-zero page contents for reads of mapped pages that were never written.
static ZERO_PAGE: [u8; PAGE_BYTES] = [0u8; PAGE_BYTES];

/// A sparse address space whose resident pages are shared copy-on-write.
///
/// This is the address space the T0 runner loads images into. Its public behaviour is the same
/// as VmSpace: the guest zone, page-aligned mappings, per-page permissions, a VMA list and
/// brk(2) bookkeeping.
///
/// The VMA list is the authority for what is mapped and with which permissions. Page contents
/// are materialised on the first write (or when a page must be shared): a mapped page without
/// an entry in `pages` reads as zeros. A 12 GiB `PROT_NONE` reservation therefore costs one
/// VMA, not three million page boxes, exactly like the kernel's demand paging.
pub struct CowSpace {
    pages: BTreeMap<GuestAddr, PageData>,
    vmas: Vec<Vma>,
    zone_start: GuestAddr,
    zone_end: GuestAddr,
    /// Top of the top-down placement for mappings without a usable hint.
    mmap_top: GuestAddr,
    brk_base: GuestAddr,
    brk: GuestAddr,
    reserved: Vec<(GuestAddr, GuestAddr)>,
}

impl CowSpace {
    /// Create an empty address space covering the standard guest zone.
    pub fn new() -> Self {
        Self::with_zone(GUEST_MIN, GUEST_MAX)
    }

    /// Create an empty address space covering [zone_start, zone_end).
    ///
    /// rox's low window (`[SHADOW_BASE, CACHE_END)`) is withheld whenever it intersects the
    /// zone, so T0 shows the guest the same layout as the identity-mapped tiers (see
    /// [`rox_mem::GUEST_RESERVE_END`]); mappings without a hint go top-down from
    /// `GUEST_RESERVE_END` (or the zone end, when that is lower).
    pub fn with_zone(zone_start: GuestAddr, zone_end: GuestAddr) -> Self {
        let zone_start = align_down(zone_start, PAGE_SIZE);
        let zone_end = align_down(zone_end, PAGE_SIZE);
        let mut reserved = Vec::new();
        if zone_start < CACHE_END && zone_end > SHADOW_BASE {
            let start = SHADOW_BASE.max(zone_start);
            let end = CACHE_END.min(zone_end);
            if start < end {
                reserved.push((start, end));
            }
        }
        CowSpace {
            pages: BTreeMap::new(),
            vmas: Vec::new(),
            zone_start,
            zone_end,
            mmap_top: zone_end.min(GUEST_RESERVE_END).max(zone_start),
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

    /// Current program break.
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

    /// Implement brk(2).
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

    /// Number of resident (materialised) pages, private and shared.
    pub fn resident_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Bytes of guest page contents this space owns privately.
    pub fn resident_bytes(&self) -> usize {
        self.private_page_count() * PAGE_BYTES
    }

    /// Number of pages currently shared with another address space, including the
    /// externally shared pages of a MAP_SHARED mapping.
    pub fn shared_page_count(&self) -> usize {
        self.pages
            .values()
            .filter(|page| matches!(page, PageData::Shared(_) | PageData::External(_)))
            .count()
    }

    /// Number of pages that are externally shared through a MAP_SHARED mapping.
    pub fn external_page_count(&self) -> usize {
        self.pages
            .values()
            .filter(|page| matches!(page, PageData::External(_)))
            .count()
    }

    /// Number of pages owned privately.
    pub fn private_page_count(&self) -> usize {
        self.pages
            .values()
            .filter(|page| matches!(page, PageData::Private(_)))
            .count()
    }

    /// Current VMA list.
    pub fn vmas(&self) -> &[Vma] {
        &self.vmas
    }

    /// Find the VMA containing addr.
    pub fn find_vma(&self, addr: GuestAddr) -> Option<Vma> {
        let index = self.vmas.partition_point(|vma| vma.end <= addr);
        self.vmas
            .get(index)
            .filter(|vma| vma.start <= addr)
            .copied()
    }

    /// Whether addr has a mapping (resident or not yet touched).
    pub fn is_mapped(&self, addr: GuestAddr) -> bool {
        self.find_vma(addr).is_some()
    }

    /// Permissions of the page containing addr.
    pub fn page_perms(&self, addr: GuestAddr) -> Option<Perms> {
        self.find_vma(addr).map(|vma| vma.perms)
    }

    /// Map len bytes at addr with an anonymous VMA kind.
    pub fn map_fixed(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        self.map_fixed_kind(addr, len, perms, VmaKind::Anonymous)
    }

    /// Map len bytes at addr, refusing an overlap.
    pub fn map_fixed_kind(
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
        self.insert_range(addr, end, perms, kind);
        Ok(())
    }

    /// Map at a fixed address, replacing existing mappings.
    pub fn map_fixed_replace(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
    ) -> Result<(), MemError> {
        self.map_fixed_replace_kind(addr, len, perms, VmaKind::Anonymous)
    }

    /// Map at a fixed address, replacing existing mappings, with an explicit VMA kind.
    pub fn map_fixed_replace_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        let end = self.validate_map(addr, len)?;
        self.remove_range(addr, end);
        self.insert_range(addr, end, perms, kind);
        Ok(())
    }

    /// Map zeroed anonymous memory, choosing a free range.
    pub fn map_anon(&mut self, len: u64, perms: Perms) -> Result<GuestAddr, MemError> {
        self.map_anon_kind(len, perms, VmaKind::Anonymous)
    }

    /// Map zeroed anonymous memory with an explicit VMA kind, placed top-down.
    pub fn map_anon_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        let want = page_len(len).ok_or(MemError::new(0, MemErrorKind::BadAddress))?;
        let addr = self.find_free(want)?;
        self.insert_range(addr, addr + want, perms, kind);
        Ok(addr)
    }

    /// Like map_anon, preferring hint when that range is free.
    pub fn map_anon_hint(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
    ) -> Result<GuestAddr, MemError> {
        self.map_anon_hint_kind(hint, len, perms, VmaKind::Anonymous)
    }

    /// Like map_anon, preferring hint when that range is free.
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
                self.insert_range(aligned, aligned + rounded, perms, kind);
                return Ok(aligned);
            }
        }
        self.map_anon_kind(len, perms, kind)
    }

    /// Remove mappings in [addr, addr + len).
    pub fn unmap(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        self.remove_range(addr, end);
        Ok(())
    }

    /// Change permissions on an already mapped range.
    pub fn mprotect(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        if let Some(hole) = self.first_hole(addr, end) {
            return Err(MemError::new(hole, MemErrorKind::Unmapped));
        }
        let kinds: Vec<(GuestAddr, GuestAddr, VmaKind)> = self
            .overlapping(addr, end)
            .map(|vma| (vma.start.max(addr), vma.end.min(end), vma.kind))
            .collect();
        self.cut_vmas(addr, end);
        for (start, stop, kind) in kinds {
            self.add_vma(start, stop, perms, kind);
        }
        Ok(())
    }

    /// `MADV_DONTNEED`: forget the contents of the private pages in `[addr, addr + len)`, so
    /// they read as zero again. Externally shared (MAP_SHARED) pages keep their contents.
    pub fn discard(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        let end = self.validate_unmap(addr, len)?;
        let doomed: Vec<GuestAddr> = self
            .pages
            .range(addr..end)
            .filter(|(_, page)| !matches!(page, PageData::External(_)))
            .map(|(&base, _)| base)
            .collect();
        for base in doomed {
            self.pages.remove(&base);
        }
        Ok(())
    }

    /// Create a child address space that shares every resident page copy-on-write.
    ///
    /// The parent's pages are converted to shared pages without copying their contents; the
    /// child receives map entries pointing at the same Arcs. The returned space has its own
    /// VMA metadata, permissions and break bookkeeping. Pages never written stay
    /// unmaterialised in both.
    pub fn fork_cow(&mut self) -> CowSpace {
        let mut child = CowSpace {
            pages: BTreeMap::new(),
            vmas: self.vmas.clone(),
            zone_start: self.zone_start,
            zone_end: self.zone_end,
            mmap_top: self.mmap_top,
            brk_base: self.brk_base,
            brk: self.brk,
            reserved: self.reserved.clone(),
        };
        for (&base, page) in self.pages.iter_mut() {
            let old = core::mem::replace(page, PageData::Empty);
            // An externally shared page stays externally shared: both processes keep aliasing
            // the very same bytes, so a write through either mapping is visible to the other.
            let (parent, child_page) = match old {
                PageData::Private(bytes) => {
                    let shared = Arc::new(bytes);
                    (
                        PageData::Shared(Arc::clone(&shared)),
                        PageData::Shared(shared),
                    )
                }
                PageData::Shared(shared) => (
                    PageData::Shared(Arc::clone(&shared)),
                    PageData::Shared(shared),
                ),
                PageData::External(shared) => (
                    PageData::External(Rc::clone(&shared)),
                    PageData::External(shared),
                ),
                PageData::Empty => unreachable!("resident page is never Empty"),
            };
            *page = parent;
            child.pages.insert(base, child_page);
        }
        child
    }

    /// Turn every mapped page of `[addr, addr + len)` into an externally shared page.
    ///
    /// The syscall layer records MAP_SHARED mappings, and the runner calls this for those
    /// ranges before it forks: a page that was private or fork-shared is moved into an
    /// `Rc<SharedPage>` without copying its bytes (a fork-shared page is reclaimed through
    /// `Arc::try_unwrap` when this space is the only owner), and a mapped page that was never
    /// written is materialised first so both processes alias the same bytes. Marking a range
    /// that is already externally shared is a no-op, so calling this before every fork is
    /// cheap and keeps a later mapping at the same address consistent.
    pub fn mark_shared(&mut self, addr: GuestAddr, len: u64) {
        let Some(len) = page_len(len) else {
            return;
        };
        let start = align_down(addr, PAGE_SIZE);
        let end = addr.saturating_add(len);
        let spans: Vec<(GuestAddr, GuestAddr)> = self
            .overlapping(start, end)
            .map(|vma| (vma.start.max(start), vma.end.min(end)))
            .collect();
        for (span_start, span_end) in spans {
            let mut page = span_start;
            while page < span_end {
                let entry = self.pages.entry(page).or_insert_with(PageData::zeroed);
                if !matches!(entry, PageData::External(_)) {
                    let old = core::mem::replace(entry, PageData::Empty);
                    let boxed = match old {
                        PageData::Private(bytes) => bytes,
                        PageData::Shared(shared) => match Arc::try_unwrap(shared) {
                            Ok(bytes) => bytes,
                            Err(shared) => Box::new(**shared),
                        },
                        PageData::External(_) | PageData::Empty => {
                            unreachable!("checked above")
                        }
                    };
                    *entry = PageData::External(Rc::new(SharedPage::from_box(boxed)));
                }
                page += PAGE_SIZE;
            }
        }
    }

    /// Replace every page of the mapped range `[addr, addr + len)` with an externally shared
    /// page whose bytes live in host memory at `host + (page - addr)`.
    ///
    /// The pages keep their permissions and kind; `owner` is cloned into every page, so the
    /// host memory stays mapped until the last page referencing it is unmapped in every
    /// address space (a fork shares the pages like any other externally shared page).
    pub fn alias_host(
        &mut self,
        addr: GuestAddr,
        len: u64,
        host: *mut u8,
        owner: Rc<dyn core::any::Any>,
    ) -> Result<(), MemError> {
        if addr & (PAGE_SIZE - 1) != 0 || (host as u64) & (PAGE_SIZE - 1) != 0 {
            return Err(MemError::new(addr, MemErrorKind::Unaligned));
        }
        let len = page_len(len).ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        let end = addr
            .checked_add(len)
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        if let Some(hole) = self.first_hole(addr, end) {
            return Err(MemError::new(hole, MemErrorKind::Unmapped));
        }
        let mut page = addr;
        while page < end {
            let bytes = host.wrapping_add((page - addr) as usize) as *mut [u8; PAGE_BYTES];
            self.pages.insert(
                page,
                PageData::External(Rc::new(SharedPage {
                    bytes,
                    host_owner: Some(Rc::clone(&owner)),
                })),
            );
            page += PAGE_SIZE;
        }
        Ok(())
    }

    /// The number of address spaces mapping the page containing addr (0 when unmapped).
    pub fn share_count(&self, addr: GuestAddr) -> usize {
        match self.pages.get(&page_base(addr)) {
            Some(PageData::Shared(shared)) => Arc::strong_count(shared),
            Some(PageData::External(shared)) => Rc::strong_count(shared),
            Some(_) => 1,
            None => usize::from(self.is_mapped(addr)),
        }
    }

    /// The private, writable contents of the mapped page at `base`: a shared page is copied
    /// (or reclaimed when this space is its only owner) and an untouched page materialised.
    fn private_page(&mut self, base: GuestAddr) -> &mut [u8; PAGE_BYTES] {
        let page = self.pages.entry(base).or_insert_with(PageData::zeroed);
        if matches!(page, PageData::Shared(_)) {
            let old = core::mem::replace(page, PageData::Empty);
            *page = match old {
                PageData::Shared(shared) => match Arc::try_unwrap(shared) {
                    Ok(bytes) => PageData::Private(bytes),
                    Err(shared) => PageData::Private(Box::new(**shared)),
                },
                _ => unreachable!("a shared page was just replaced"),
            };
        }
        match page {
            PageData::Private(bytes) => bytes,
            // SAFETY: see SharedPage: the emulator is single-threaded, so this is the only live
            // access to the page while the raw borrow exists.
            PageData::External(shared) => unsafe { &mut *shared.bytes },
            _ => unreachable!("a page is private or external here"),
        }
    }

    fn validate_map(&self, addr: GuestAddr, len: u64) -> Result<GuestAddr, MemError> {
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
        for &(start, stop) in &self.reserved {
            if addr < stop && start < end {
                // rox's low window: taken, as on the identity-mapped tiers.
                return Err(MemError::new(addr, MemErrorKind::MapConflict));
            }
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

    /// VMAs overlapping `[start, end)`, in address order.
    fn overlapping(&self, start: GuestAddr, end: GuestAddr) -> impl Iterator<Item = &Vma> {
        let index = self.vmas.partition_point(|vma| vma.end <= start);
        self.vmas[index..]
            .iter()
            .take_while(move |vma| vma.start < end)
    }

    fn range_has_vma(&self, start: GuestAddr, end: GuestAddr) -> bool {
        self.overlapping(start, end).next().is_some()
    }

    /// The first address of `[start, end)` no VMA covers.
    fn first_hole(&self, start: GuestAddr, end: GuestAddr) -> Option<GuestAddr> {
        let mut cursor = start;
        for vma in self.overlapping(start, end) {
            if vma.start > cursor {
                return Some(cursor);
            }
            cursor = vma.end;
        }
        (cursor < end).then_some(cursor)
    }

    /// Remove `[start, end)` from the VMA list, splitting VMAs at the edges.
    fn cut_vmas(&mut self, start: GuestAddr, end: GuestAddr) {
        let first = self.vmas.partition_point(|vma| vma.end <= start);
        let mut last = first;
        let mut keep = Vec::new();
        while last < self.vmas.len() && self.vmas[last].start < end {
            let vma = self.vmas[last];
            if vma.start < start {
                keep.push(Vma { end: start, ..vma });
            }
            if vma.end > end {
                keep.push(Vma { start: end, ..vma });
            }
            last += 1;
        }
        self.vmas.splice(first..last, keep);
    }

    /// Insert a VMA over a hole, merging with equal neighbours.
    fn add_vma(&mut self, start: GuestAddr, end: GuestAddr, perms: Perms, kind: VmaKind) {
        let index = self.vmas.partition_point(|vma| vma.end <= start);
        let mut vma = Vma {
            start,
            end,
            perms,
            kind,
        };
        let mut from = index;
        let mut to = index;
        if index > 0 {
            let prev = self.vmas[index - 1];
            if prev.end == start && prev.perms == perms && prev.kind == kind {
                vma.start = prev.start;
                from = index - 1;
            }
        }
        if let Some(next) = self.vmas.get(index)
            && next.start == end
            && next.perms == perms
            && next.kind == kind
        {
            vma.end = next.end;
            to = index + 1;
        }
        self.vmas.splice(from..to, core::iter::once(vma));
    }

    fn insert_range(&mut self, addr: GuestAddr, end: GuestAddr, perms: Perms, kind: VmaKind) {
        self.drop_pages(addr, end);
        self.add_vma(addr, end, perms, kind);
    }

    fn remove_range(&mut self, addr: GuestAddr, end: GuestAddr) {
        self.drop_pages(addr, end);
        self.cut_vmas(addr, end);
    }

    fn drop_pages(&mut self, addr: GuestAddr, end: GuestAddr) {
        if self.pages.range(addr..end).next().is_none() {
            return;
        }
        let mut tail = self.pages.split_off(&addr);
        let mut rest = tail.split_off(&end);
        self.pages.append(&mut rest);
    }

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
        if self.range_has_vma(addr, end) {
            return false;
        }
        !self
            .reserved
            .iter()
            .any(|&(start, stop)| addr < stop && start < end)
    }

    /// Lowest free range of `want` bytes in the low code zone (below rox's window).
    fn find_free_low(&self, want: u64) -> Option<GuestAddr> {
        let mut candidate = self.zone_start;
        let limit = SHADOW_BASE.min(self.zone_end);
        let mut index = self.vmas.partition_point(|vma| vma.end <= candidate);
        while candidate.checked_add(want)? <= limit {
            match self.vmas.get(index) {
                Some(vma) if vma.start < candidate + want => {
                    candidate = candidate.max(vma.end);
                    index += 1;
                }
                _ => return Some(candidate),
            }
        }
        None
    }

    /// Highest free range of `want` bytes below the mmap base (the kernel's top-down
    /// placement), skipping rox's withheld window.
    fn find_free(&self, want: u64) -> Result<GuestAddr, MemError> {
        if want == 0 {
            return Err(MemError::new(0, MemErrorKind::BadAddress));
        }
        // Obstacles below the top: guest VMAs and the withheld windows, walked downwards.
        let mut gap_end = self.mmap_top;
        let mut vma_index = self.vmas.partition_point(|vma| vma.start < gap_end);
        loop {
            let vma_top = vma_index
                .checked_sub(1)
                .map(|index| (self.vmas[index].start, self.vmas[index].end));
            let reserved_top = self
                .reserved
                .iter()
                .filter(|&&(start, _)| start < gap_end)
                .max_by_key(|&&(start, _)| start)
                .copied();
            let obstacle = match (vma_top, reserved_top) {
                (Some(vma), Some(window)) => Some(if vma.1 >= window.1 { vma } else { window }),
                (Some(vma), None) => Some(vma),
                (None, Some(window)) => Some(window),
                (None, None) => None,
            };
            let gap_start = obstacle
                .map(|(_, end)| end.min(gap_end))
                .unwrap_or(self.zone_start)
                .max(self.zone_start);
            if gap_end > gap_start && gap_end - gap_start >= want {
                return Ok(gap_end - want);
            }
            let Some((start, _)) = obstacle else {
                return Err(MemError::new(0, MemErrorKind::OutOfMemory));
            };
            if vma_top.is_some_and(|vma| vma.0 == start) {
                vma_index -= 1;
            }
            gap_end = gap_end.min(start);
            if gap_end <= self.zone_start {
                return Err(MemError::new(0, MemErrorKind::OutOfMemory));
            }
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

    fn copy_out(&self, addr: GuestAddr, buf: &mut [u8], fetch: bool) -> Result<(), MemError> {
        self.check_range(addr, buf.len())?;
        let mut done = 0usize;
        while done < buf.len() {
            let cur = addr + done as u64;
            let vma = self
                .find_vma(cur)
                .ok_or(MemError::new(cur, MemErrorKind::Unmapped))?;
            let allowed = if fetch {
                vma.perms.can_exec()
            } else {
                vma.perms.can_read()
            };
            if !allowed {
                return Err(MemError::new(cur, MemErrorKind::Permission));
            }
            let span_end = vma.end.min(addr + buf.len() as u64);
            while done < buf.len() && addr + (done as u64) < span_end {
                let cur = addr + done as u64;
                let base = page_base(cur);
                let off = page_offset(cur) as usize;
                let n = core::cmp::min(PAGE_BYTES - off, buf.len() - done);
                let bytes = self.pages.get(&base).map_or(&ZERO_PAGE, PageData::bytes);
                buf[done..done + n].copy_from_slice(&bytes[off..off + n]);
                done += n;
            }
        }
        Ok(())
    }

    fn copy_in(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        self.check_range(addr, buf.len())?;
        // Check the whole range first so a fault leaves memory unchanged.
        let end = addr + buf.len() as u64;
        let mut cursor = addr;
        while cursor < end {
            let vma = self
                .find_vma(cursor)
                .ok_or(MemError::new(cursor, MemErrorKind::Unmapped))?;
            if !vma.perms.can_write() {
                return Err(MemError::new(cursor, MemErrorKind::Permission));
            }
            cursor = vma.end;
        }
        let mut done = 0usize;
        while done < buf.len() {
            let cur = addr + done as u64;
            let base = page_base(cur);
            let off = page_offset(cur) as usize;
            let n = core::cmp::min(PAGE_BYTES - off, buf.len() - done);
            // An externally shared page is mutated in place: every process mapping it must
            // observe this write. A fork-shared page is copied before the first write so the
            // other address spaces keep observing the pre-fork contents.
            let bytes = self.private_page(base);
            bytes[off..off + n].copy_from_slice(&buf[done..done + n]);
            done += n;
        }
        Ok(())
    }
}

impl Default for CowSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for CowSpace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CowSpace")
            .field("zone", &(self.zone_start..self.zone_end))
            .field("pages", &self.pages.len())
            .field("shared", &self.shared_page_count())
            .field("vmas", &self.vmas)
            .field("brk", &self.brk)
            .finish_non_exhaustive()
    }
}

impl Memory for CowSpace {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        self.copy_out(addr, buf, false)
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        self.copy_in(addr, buf)
    }

    fn fetch(&self, pc: GuestAddr) -> Result<u32, MemError> {
        let mut bytes = [0u8; 4];
        self.copy_out(pc, &mut bytes, true)?;
        Ok(u32::from_le_bytes(bytes))
    }
}

impl AddressSpace for CowSpace {
    fn map_fixed_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        CowSpace::map_fixed_kind(self, addr, len, perms, kind)
    }

    fn map_fixed_replace_kind(
        &mut self,
        addr: GuestAddr,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<(), MemError> {
        CowSpace::map_fixed_replace_kind(self, addr, len, perms, kind)
    }

    fn map_anon_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        CowSpace::map_anon_kind(self, len, perms, kind)
    }

    fn map_anon_hint_kind(
        &mut self,
        hint: Option<GuestAddr>,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        CowSpace::map_anon_hint_kind(self, hint, len, perms, kind)
    }

    fn map_code_kind(
        &mut self,
        len: u64,
        perms: Perms,
        kind: VmaKind,
    ) -> Result<GuestAddr, MemError> {
        let want = page_len(len).ok_or(MemError::new(0, MemErrorKind::BadAddress))?;
        if want > 0
            && let Some(addr) = self.find_free_low(want)
        {
            self.insert_range(addr, addr + want, perms, kind);
            return Ok(addr);
        }
        CowSpace::map_anon_kind(self, len, perms, kind)
    }

    fn mprotect(&mut self, addr: GuestAddr, len: u64, perms: Perms) -> Result<(), MemError> {
        CowSpace::mprotect(self, addr, len, perms)
    }

    fn unmap(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        CowSpace::unmap(self, addr, len)
    }

    fn set_brk_base(&mut self, addr: GuestAddr) -> Result<(), MemError> {
        CowSpace::set_brk_base(self, addr)
    }

    fn brk(&mut self, new: GuestAddr) -> GuestAddr {
        CowSpace::brk(self, new)
    }

    fn is_mapped(&self, addr: GuestAddr) -> bool {
        CowSpace::is_mapped(self, addr)
    }

    fn page_perms(&self, addr: GuestAddr) -> Option<Perms> {
        CowSpace::page_perms(self, addr)
    }

    fn vmas(&self) -> &[Vma] {
        CowSpace::vmas(self)
    }

    fn zone_start(&self) -> GuestAddr {
        CowSpace::zone_start(self)
    }

    fn zone_end(&self) -> GuestAddr {
        CowSpace::zone_end(self)
    }

    fn brk_current(&self) -> GuestAddr {
        CowSpace::brk_current(self)
    }

    fn brk_base(&self) -> GuestAddr {
        CowSpace::brk_base(self)
    }

    fn alias_host_memory(
        &mut self,
        addr: GuestAddr,
        len: u64,
        host: *mut u8,
        owner: Rc<dyn core::any::Any>,
    ) -> Result<(), MemError> {
        self.alias_host(addr, len, host, owner)
    }

    fn discard(&mut self, addr: GuestAddr, len: u64) -> Result<(), MemError> {
        CowSpace::discard(self, addr, len)
    }
}

impl ProcessSpace for CowSpace {
    fn exec_space() -> Option<Self> {
        Some(CowSpace::new())
    }

    fn fork_copy(&mut self) -> Option<Result<Self, crate::UserError>> {
        Some(Ok(self.fork_cow()))
    }

    fn prepare_fork_sharing(&mut self, ranges: &[(u64, u64)]) {
        for &(start, end) in ranges {
            if end > start {
                self.mark_shared(start, end - start);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Host memory standing in for a System V attach; records when the last page lets go.
    struct HostBlock {
        bytes: core::cell::UnsafeCell<Box<[u8; 2 * PAGE_BYTES]>>,
        dropped: Rc<core::cell::Cell<bool>>,
    }

    impl Drop for HostBlock {
        fn drop(&mut self) {
            self.dropped.set(true);
        }
    }

    #[test]
    fn host_aliased_pages_are_shared_across_fork_and_released_by_the_last_unmap() {
        // Page-aligned host memory: a boxed array of two pages inside a larger allocation.
        let dropped = Rc::new(core::cell::Cell::new(false));
        let block = Rc::new(HostBlock {
            bytes: core::cell::UnsafeCell::new(Box::new([0u8; 2 * PAGE_BYTES])),
            dropped: Rc::clone(&dropped),
        });
        // SAFETY: the test owns the block; the address is only used while it is alive.
        let base = unsafe { (*block.bytes.get()).as_mut_ptr() };
        let aligned = ((base as u64 + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)) as *mut u8;
        let usable = if aligned == base { 2 } else { 1 };
        let len = usable * PAGE_SIZE;

        let mut parent = CowSpace::new();
        parent.map_fixed(0x40_0000, len, Perms::RW).unwrap();
        let owner: Rc<dyn core::any::Any> = block.clone();
        parent.alias_host(0x40_0000, len, aligned, owner).unwrap();
        drop(block);
        parent.write(0x40_0010, &[7, 8]).unwrap();
        // SAFETY: aligned points into the live block.
        let stored = unsafe { *aligned.add(0x10) };
        assert_eq!(stored, 7, "guest store lands in host memory");
        // SAFETY: as above.
        unsafe { *aligned.add(0x20) = 0x55 };
        let mut got = [0u8; 1];
        parent.read(0x40_0020, &mut got).unwrap();
        assert_eq!(got, [0x55], "host store is visible to the guest");

        let mut child = parent.fork_cow();
        child.write(0x40_0030, &[0x66]).unwrap();
        parent.read(0x40_0030, &mut got).unwrap();
        assert_eq!(got, [0x66], "a child's write is visible to the parent");

        parent.unmap(0x40_0000, len).unwrap();
        assert!(!dropped.get(), "the child still maps the pages");
        child.unmap(0x40_0000, len).unwrap();
        assert!(dropped.get(), "the last unmap releases the host memory");
    }

    #[test]
    fn a_forked_space_shares_pages_until_one_side_writes() {
        let mut parent = CowSpace::new();
        parent.map_fixed(0x40_0000, 0x2000, Perms::RW).unwrap();
        parent.write(0x40_0000, &[1, 2, 3, 4]).unwrap();
        parent.write(0x40_1000, &[9, 9, 9, 9]).unwrap();
        assert_eq!(parent.private_page_count(), 2);
        assert_eq!(parent.shared_page_count(), 0);

        let child = parent.fork_cow();
        assert_eq!(parent.shared_page_count(), 2);
        assert_eq!(child.shared_page_count(), 2);
        assert_eq!(parent.share_count(0x40_0000), 2);
        assert_eq!(child.share_count(0x40_0000), 2);

        parent.write(0x40_0000, &[0xaa]).unwrap();
        assert_eq!(parent.private_page_count(), 1);
        assert_eq!(child.shared_page_count(), 2);
        assert_eq!(parent.share_count(0x40_0000), 1);

        let mut got = [0u8; 4];
        child.read(0x40_0000, &mut got).unwrap();
        assert_eq!(got, [1, 2, 3, 4], "child keeps the pre-fork contents");
        parent.read(0x40_0000, &mut got).unwrap();
        assert_eq!(got, [0xaa, 2, 3, 4]);
        child.read(0x40_1000, &mut got).unwrap();
        assert_eq!(got, [9, 9, 9, 9], "untouched page stays shared");
    }

    #[test]
    fn a_second_fork_chain_privatises_only_on_write() {
        let mut a = CowSpace::new();
        a.map_fixed(0x50_0000, 0x1000, Perms::RW).unwrap();
        a.write(0x50_0000, b"abc").unwrap();
        let mut b = a.fork_cow();
        let mut c = b.fork_cow();
        assert_eq!(a.share_count(0x50_0000), 3);
        c.write(0x50_0000, b"xyz").unwrap();
        assert_eq!(c.share_count(0x50_0000), 1);
        assert_eq!(a.share_count(0x50_0000), 2);
        let mut got = [0u8; 3];
        a.read(0x50_0000, &mut got).unwrap();
        assert_eq!(&got, b"abc");
        b.read(0x50_0000, &mut got).unwrap();
        assert_eq!(&got, b"abc");
        c.read(0x50_0000, &mut got).unwrap();
        assert_eq!(&got, b"xyz");
        let _ = b;
    }

    #[test]
    fn externally_shared_pages_stay_visible_across_fork() {
        let mut parent = CowSpace::new();
        parent.map_fixed(0x70_0000, 0x2000, Perms::RW).unwrap();
        parent.write(0x70_0000, b"before").unwrap();
        parent.write(0x70_1000, b"private").unwrap();
        parent.mark_shared(0x70_0000, 0x1000);
        assert_eq!(parent.external_page_count(), 1);
        assert_eq!(parent.private_page_count(), 1);

        let mut child = parent.fork_cow();
        assert_eq!(parent.share_count(0x70_0000), 2);
        assert_eq!(child.share_count(0x70_0000), 2);
        assert_eq!(child.external_page_count(), 1);

        // A MAP_SHARED page is written in place: the parent observes the child's write even
        // though every other page stays copy-on-write.
        child.write(0x70_0000, b"child").unwrap();
        let mut got = [0u8; 16];
        parent.read(0x70_0000, &mut got[..5]).unwrap();
        assert_eq!(&got[..5], b"child");
        parent.write(0x70_0000, b"parent").unwrap();
        child.read(0x70_0000, &mut got[..6]).unwrap();
        assert_eq!(&got[..6], b"parent");

        // A page outside the marked range still forks copy-on-write.
        child.write(0x70_1000, b"child").unwrap();
        parent.read(0x70_1000, &mut got[..7]).unwrap();
        assert_eq!(&got[..7], b"private");
        assert_eq!(child.private_page_count(), 1);

        // A further fork keeps aliasing the same externally shared page.
        let mut grandchild = child.fork_cow();
        grandchild.write(0x70_0000, b"grand").unwrap();
        parent.read(0x70_0000, &mut got[..5]).unwrap();
        assert_eq!(&got[..5], b"grand");
        assert_eq!(parent.share_count(0x70_0000), 3);
    }

    #[test]
    fn unmap_and_drop_release_shared_references() {
        let mut parent = CowSpace::new();
        parent.map_fixed(0x60_0000, 0x1000, Perms::RW).unwrap();
        parent.write(0x60_0000, b"x").unwrap();
        let mut child = parent.fork_cow();
        assert_eq!(child.share_count(0x60_0000), 2);
        child.unmap(0x60_0000, 0x1000).unwrap();
        assert!(!child.is_mapped(0x60_0000));
        assert_eq!(parent.share_count(0x60_0000), 1);
        parent.unmap(0x60_0000, 0x1000).unwrap();
        assert_eq!(parent.resident_page_count(), 0);
    }

    #[test]
    fn cow_fork_preserves_vmas_permissions_and_break() {
        let mut parent = CowSpace::new();
        parent.map_fixed(0x40_0000, 0x1000, Perms::RX).unwrap();
        parent.map_fixed(0x50_0000, 0x1000, Perms::RW).unwrap();
        parent.set_brk_base(0x60_0000).unwrap();
        parent.brk(0x60_2000);
        let mut child = parent.fork_cow();
        assert_eq!(child.vmas(), parent.vmas());
        assert_eq!(child.brk_base(), 0x60_0000);
        assert_eq!(child.brk_current(), 0x60_2000);
        assert_eq!(
            child.write(0x40_0000, &[0]).unwrap_err().kind,
            MemErrorKind::Permission
        );
        assert_eq!(child.find_vma(0x40_0000).map(|v| v.perms), Some(Perms::RX));
    }

    #[test]
    fn huge_reservations_are_lazy_and_commit_on_write() {
        let mut space = CowSpace::new();
        let size = 12u64 << 30;
        let heap = space.map_anon(size, Perms::NONE).unwrap();
        assert_eq!(
            space.resident_page_count(),
            0,
            "a reservation materialises nothing"
        );
        assert!(heap >= CACHE_END && heap + size <= GUEST_RESERVE_END);
        space.map_fixed_replace(heap, 8 << 20, Perms::RW).unwrap();
        space
            .mprotect(heap + size - 0x2000, 0x2000, Perms::RW)
            .unwrap();
        let mut got = [7u8; 4];
        space.read(heap + 0x1000, &mut got).unwrap();
        assert_eq!(got, [0; 4], "an untouched page reads as zero");
        assert_eq!(
            space.resident_page_count(),
            0,
            "a read does not materialise"
        );
        space.write(heap + (8 << 20) - 1, &[5]).unwrap();
        space.write(heap + size - 1, &[6]).unwrap();
        assert_eq!(space.resident_page_count(), 2);
        assert_eq!(
            space.write(heap + (8 << 20), &[1]).unwrap_err().kind,
            MemErrorKind::Permission
        );
        // Three VMAs: the RW head, the PROT_NONE middle and the RW tail.
        assert_eq!(space.vmas().len(), 3);
        space.unmap(heap, size).unwrap();
        assert_eq!(space.resident_page_count(), 0);
        assert!(space.vmas().is_empty());
    }

    #[test]
    fn placement_is_top_down_and_hints_are_honoured() {
        let mut space = CowSpace::new();
        let first = space.map_anon(0x10000, Perms::RW).unwrap();
        let second = space.map_anon(0x1000, Perms::RW).unwrap();
        assert_eq!(first + 0x10000, GUEST_RESERVE_END);
        assert_eq!(second + 0x1000, first);
        let hint = 0x0040_0000_0000;
        assert_eq!(
            space.map_anon_hint(Some(hint), 0x1000, Perms::RW).unwrap(),
            hint
        );
        // A hint into rox's low window falls back; MAP_FIXED there is a conflict.
        let fallback = space
            .map_anon_hint(Some(SHADOW_BASE), 0x1000, Perms::RW)
            .unwrap();
        assert!(!(SHADOW_BASE..CACHE_END).contains(&fallback));
        assert_eq!(
            space
                .map_fixed(SHADOW_BASE, 0x1000, Perms::RW)
                .unwrap_err()
                .kind,
            MemErrorKind::MapConflict
        );
        // Code-like mappings fill the low code zone bottom-up.
        let code =
            AddressSpace::map_code_kind(&mut space, 0x3000, Perms::RX, VmaKind::Anonymous).unwrap();
        assert_eq!(code, GUEST_MIN);
        // Fixed maps work up to the 47-bit limit.
        space
            .map_fixed(0x7e00_0000_0000, 0x1000, Perms::RW)
            .unwrap();
        space
            .map_fixed(GUEST_MAX - 0x1000, 0x1000, Perms::RW)
            .unwrap();
    }

    #[test]
    fn discard_zeroes_private_pages_but_keeps_shared_ones() {
        let mut space = CowSpace::new();
        space.map_fixed(0x40_0000, 0x3000, Perms::RW).unwrap();
        space.write(0x40_0000, &[1; 0x3000]).unwrap();
        space.mark_shared(0x40_2000, 0x1000);
        let mut child = space.fork_cow();
        space.discard(0x40_0000, 0x3000).unwrap();
        let mut got = [9u8; 1];
        space.read(0x40_0000, &mut got).unwrap();
        assert_eq!(got, [0], "a private page reads zero after MADV_DONTNEED");
        space.read(0x40_2000, &mut got).unwrap();
        assert_eq!(got, [1], "a MAP_SHARED page keeps its contents");
        child.read(0x40_0000, &mut got).unwrap();
        assert_eq!(got, [1], "the fork child's copy is unaffected");
        assert_eq!(
            space.page_perms(0x40_1000),
            Some(Perms::RW),
            "the mapping stays"
        );
        child.write(0x40_0000, &[2]).unwrap();
    }

    #[test]
    fn mark_shared_materialises_untouched_pages_so_fork_aliases_them() {
        let mut parent = CowSpace::new();
        parent.map_fixed(0x50_0000, 0x2000, Perms::RW).unwrap();
        parent.mark_shared(0x50_0000, 0x2000);
        assert_eq!(parent.external_page_count(), 2);
        let mut child = parent.fork_cow();
        child.write(0x50_1000, &[3]).unwrap();
        let mut got = [0u8; 1];
        parent.read(0x50_1000, &mut got).unwrap();
        assert_eq!(got, [3]);
    }

    #[test]
    fn execute_only_pages_are_fetched_but_not_read() {
        let mut space = CowSpace::new();
        space.map_fixed(0x40_0000, 0x1000, Perms::RW).unwrap();
        space
            .write(0x40_0000, &0xd280_0540u32.to_le_bytes())
            .unwrap();
        space.mprotect(0x40_0000, 0x1000, Perms::EXEC).unwrap();
        let value = space.fetch(0x40_0000).unwrap();
        assert_eq!(value, 0xd280_0540);
        let mut byte = [0u8; 1];
        assert_eq!(
            space.read(0x40_0000, &mut byte).unwrap_err().kind,
            MemErrorKind::Permission
        );
    }
}
