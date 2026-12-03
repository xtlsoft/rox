//! Guest-page probing for guarded T2 memory accesses.
//!
//! T2 generated code addresses guest memory as guest_base + guest_address and, by default,
//! dereferences that host address directly: an unmapped guest page is a host SIGSEGV, not an
//! architectural data abort. This module is the opt-in fix. A [MemoryGuard] wraps a
//! [rox_mem::Memory] object -- the authoritative page map of the run -- and the backend can
//! compile a region in *guarded* mode ([crate::backend::BackendConfig::with_memory_guard]):
//!
//! * every guest load/store in generated code probes the range through the thunk before it
//!   touches the host address;
//! * a failed probe branches to a cold recovery stub that materialises the access's
//!   [rox_ir::RecoveryMap] into CpuState, writes the faulting guest PC to state.pc and
//!   returns the data-abort exit ([crate::backend::GuardedExit]).
//!
//! The probe is the only interface the trait offers: the trait has just read/write, so the
//! thunk walks every page the access covers and reads (and, for a store, writes back unchanged)
//! the first byte of each page. A page the [Memory] implementation rejects is a fault, and the
//! recovery path runs instead of the host dereference.
//!
//! When the memory object reports a map generation ([Memory::map_generation]), a successful
//! probe also caches the VMA it hit, per access kind. Generated code checks the most recent
//! range inline (one subtract and one compare, see [CachedRange]), the older one in its slow
//! stub, and calls the thunk only when both miss, so the common access costs a few instructions
//! instead of a call. Any mmap, munmap, mprotect or brk bumps the generation. Each region
//! compares the generation once, in its prologue, and empties a stale cache in place: the guest
//! map only changes in the runtime (a syscall), never while generated code runs, and every
//! entry into generated code from the runtime passes a region prologue. A user of the guard
//! must keep that property: nothing reachable from generated code (the thunk, the helpers) may
//! change the memory object's map.
//!
//! # Lifetime
//!
//! The address of the guard's boxed state is embedded in the generated code, exactly like
//! [crate::backend::DispatchTable::base]. The [MemoryGuard] handle must be alive for as long as
//! any guarded code can run (moving the handle is fine; dropping it invalidates the pointer),
//! and the [Memory] object behind it must outlive the guard. It is per invocation (or per
//! process for a shared address space), never global: two vCPUs on two host threads each pass
//! their own.
//!
//! # Aliasing
//!
//! The guard holds a raw pointer to the memory object. While generated code runs, the caller
//! must not hold a live mutable borrow of that object: the guard's probe and the generated
//! access touch the same bytes, one after the other, through raw pointers. The guest base the
//! caller passes to the runner must describe the same mapping the guard does, which is the
//! contract the direct path already relies on.

#![allow(unsafe_code)] // the probe hands raw pointers to the generated code

use alloc::boxed::Box;
use core::cell::Cell;
use core::mem::offset_of;

use rox_mem::Memory;

/// Byte offset of the probe thunk inside the guard's boxed state.
pub(crate) const GUARD_PROBE_OFF: i32 = offset_of!(GuardInner, probe) as i32;

/// Byte offset of the map-generation pointer inside the guard's boxed state.
pub(crate) const GUARD_GEN_PTR_OFF: i32 = offset_of!(GuardInner, generation_ptr) as i32;

/// Byte offset of the generation the range cache was filled under.
pub(crate) const GUARD_GEN_OFF: i32 = offset_of!(GuardInner, cached_generation) as i32;

/// Byte offset of the validated read ranges ([GUARD_CACHE_WAYS] `[lo, hi)` pairs).
pub(crate) const GUARD_READ_OFF: i32 = offset_of!(GuardInner, read) as i32;

/// Byte offset of the validated write ranges ([GUARD_CACHE_WAYS] `[lo, hi)` pairs).
pub(crate) const GUARD_WRITE_OFF: i32 = offset_of!(GuardInner, write) as i32;

/// Number of validated ranges the guard keeps per access kind.
///
/// Generated code checks the most recent way inline, the next one in the access's slow stub and
/// the rest in a per-region routine that moves a hit to the front (as the probe thunk also
/// does) before it calls the thunk. Each way
/// is one VMA; four cover a program that works on its stack, its heap, its static data and one
/// mapping at the same time (with two, a recursive allocator-heavy workload spent most of its
/// time in the thunk's VMA lookup).
pub(crate) const GUARD_CACHE_WAYS: usize = 4;

/// Host page size the probe steps by.
///
/// Guest mappings are page-granular, so checking the first byte of every page a range touches is
/// enough to prove the whole range is mapped. The guest page size is 4 KiB (docs/design/05).
const PROBE_PAGE: u64 = 4096;

/// A generation no memory object reports first: the cache starts (and, for a memory type without
/// a generation, stays) invalid. Its address is the generation pointer of such guards.
static NO_GENERATION: u64 = u64::MAX;

/// One memory type's page probe, as a plain function pointer.
///
/// The arguments are (guard, addr, len, write), where guard is the guard's boxed state. It
/// returns 0 when every byte of [addr, addr+len) lies in a mapped, readable page (and, when write
/// is nonzero, that the page also accepts a write back of the byte the probe read). It returns 1
/// when the range is not safely accessible, so generated code can take its recovery exit before
/// touching the host address.
pub type ProbeThunk = unsafe extern "sysv64" fn(*const (), u64, u64, u64) -> u64;

/// The longest access the cache answers for. Longer ones always take the thunk.
pub(crate) const GUARD_MAX_ACCESS: u64 = 16;

/// One validated range, kept in the form the inline check wants.
///
/// The range `[lo, hi)` is stored as `lo` and `limit = hi - lo - (GUARD_MAX_ACCESS - 1)`: an
/// access of at most [GUARD_MAX_ACCESS] bytes at `addr` lies inside the range when
/// `addr - lo < limit` (unsigned, wrapping). That is one subtract and one compare, with no
/// separate overflow check: an address below `lo` wraps to a huge difference, and the last
/// `GUARD_MAX_ACCESS - 1` bytes of the range are left to the thunk. An empty way has
/// `limit = 0`, which no access satisfies.
#[repr(C)]
pub(crate) struct CachedRange {
    lo: Cell<u64>,
    limit: Cell<u64>,
}

impl CachedRange {
    const fn empty() -> CachedRange {
        CachedRange {
            lo: Cell::new(0),
            limit: Cell::new(0),
        }
    }

    fn clear(&self) {
        self.lo.set(0);
        self.limit.set(0);
    }

    fn set(&self, lo: u64, hi: u64) {
        let span = hi.saturating_sub(lo);
        self.lo.set(lo);
        self.limit.set(span.saturating_sub(GUARD_MAX_ACCESS - 1));
    }

    fn copy_from(&self, other: &CachedRange) {
        self.lo.set(other.lo.get());
        self.limit.set(other.limit.get());
    }

    fn contains(&self, addr: u64, len: u64) -> bool {
        len <= GUARD_MAX_ACCESS && addr.wrapping_sub(self.lo.get()) < self.limit.get()
    }
}

/// Byte offset of `limit` inside one [CachedRange].
pub(crate) const RANGE_LIMIT_OFF: i32 = offset_of!(CachedRange, limit) as i32;

/// Size of one [CachedRange].
pub(crate) const RANGE_SIZE: i32 = core::mem::size_of::<CachedRange>() as i32;

/// The state [MemoryGuard] boxes so its address stays stable when the handle moves.
///
/// Besides the memory object and its thunk it holds a small cache of validated ranges, one set
/// per access kind. A range is a whole VMA the memory object reported as readable (or readable
/// and writable), and it is valid only while the object's map generation
/// ([Memory::map_generation]) still equals `cached_generation`: any mmap, munmap, mprotect or brk
/// bumps that counter, and every region compares it at entry (emptying a stale cache) before
/// trusting a range. A memory type without a generation never fills the cache.
pub(crate) struct GuardInner {
    /// The *mut M handed to [MemoryGuard::new].
    mem: *mut (),
    /// The monomorphic probe thunk for M.
    probe: ProbeThunk,
    /// Where the live map generation is read from.
    generation_ptr: *const u64,
    /// The generation the cached ranges were validated under.
    cached_generation: Cell<u64>,
    /// Validated read ranges, most recently filled first.
    read: [CachedRange; GUARD_CACHE_WAYS],
    /// Validated read+write ranges, most recently filled first.
    write: [CachedRange; GUARD_CACHE_WAYS],
}

impl GuardInner {
    fn new(mem: *mut (), probe: ProbeThunk, generation_ptr: *const u64) -> GuardInner {
        GuardInner {
            mem,
            probe,
            generation_ptr,
            // Never equal to NO_GENERATION, and refreshed before the first fill otherwise.
            cached_generation: Cell::new(0),
            read: [const { CachedRange::empty() }; GUARD_CACHE_WAYS],
            write: [const { CachedRange::empty() }; GUARD_CACHE_WAYS],
        }
    }

    /// Whether the `len`-byte access at `addr` lies in a cached range of the given kind under
    /// the live generation.
    ///
    /// # Safety
    ///
    /// generation_ptr is valid (the memory object is alive).
    unsafe fn cache_hit(&self, addr: u64, len: u64, write: bool) -> bool {
        // SAFETY: the caller keeps the memory object alive.
        if unsafe { *self.generation_ptr } != self.cached_generation.get() {
            return false;
        }
        let ways = if write { &self.write } else { &self.read };
        let Some(hit) = ways.iter().position(|way| way.contains(addr, len)) else {
            return false;
        };
        // Move the hit to the front: generated code checks way 0 inline and way 1 in its slow
        // stub, so a working set that is now in use stops calling the thunk.
        if hit > 1 {
            let lo = ways[hit].lo.get();
            let limit = ways[hit].limit.get();
            for index in (1..=hit).rev() {
                ways[index].copy_from(&ways[index - 1]);
            }
            ways[0].lo.set(lo);
            ways[0].limit.set(limit);
        }
        true
    }

    /// Records [lo, hi) as validated for the access kind under generation, as the most recent
    /// way (the one generated code checks inline).
    fn fill(&self, generation: u64, lo: u64, hi: u64, write: bool) {
        if self.cached_generation.get() != generation {
            for way in self.read.iter().chain(self.write.iter()) {
                way.clear();
            }
            self.cached_generation.set(generation);
        }
        let ways = if write { &self.write } else { &self.read };
        // A range that is already cached in another way moves to the front instead of being
        // duplicated.
        let last = ways
            .iter()
            .position(|way| way.lo.get() == lo && way.limit.get() != 0)
            .unwrap_or(GUARD_CACHE_WAYS - 1);
        for index in (1..=last).rev() {
            ways[index].copy_from(&ways[index - 1]);
        }
        ways[0].set(lo, hi);
    }
}

/// The per-run page map a guarded region probes before every guest access.
///
/// The probe state is boxed: generated code embeds the box allocation's address, so moving the
/// [MemoryGuard] handle (for example into a JIT context) does not invalidate any compiled code.
/// Dropping the guard does. See the module documentation for the lifetime and aliasing rules.
pub struct MemoryGuard {
    inner: Box<GuardInner>,
}

impl MemoryGuard {
    /// Builds a guard over mem.
    ///
    /// The caller keeps mem alive for as long as the guard (and any code compiled with it) is
    /// used, and must not access it mutably while guarded code runs.
    pub fn new<M: Memory>(mem: &mut M) -> MemoryGuard {
        let generation_ptr = mem
            .map_generation()
            .map(|generation| generation as *const u64)
            .unwrap_or(&NO_GENERATION as *const u64);
        MemoryGuard {
            inner: Box::new(GuardInner::new(
                mem as *mut M as *mut (),
                probe_thunk::<M>,
                generation_ptr,
            )),
        }
    }

    /// A guard that reports every access as unmapped.
    ///
    /// Useful for a run whose guest memory is unavailable: guarded code then takes its recovery
    /// exit for every load and store instead of dereferencing an address.
    pub fn unavailable() -> MemoryGuard {
        MemoryGuard {
            inner: Box::new(GuardInner::new(
                core::ptr::null_mut(),
                probe_unavailable,
                &NO_GENERATION as *const u64,
            )),
        }
    }

    /// The stable address generated code bakes in.
    pub(crate) fn base(&self) -> u64 {
        &*self.inner as *const GuardInner as u64
    }
}

impl core::fmt::Debug for MemoryGuard {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MemoryGuard")
            .field("base", &self.base())
            .field("mem", &self.inner.mem)
            .field("probe", &(self.inner.probe as usize))
            .finish()
    }
}

/// Probes the range through the guard at guard, or reports unmapped when it is null.
///
/// This is the entry point the single-instruction helper uses: the helper owns an identity
/// mapping, not the [Memory] object, so it asks the same guard the generated code uses.
///
/// # Safety
///
/// guard is null or points to the boxed state of a [MemoryGuard] that outlives the call and
/// whose memory object is not mutably borrowed.
pub(crate) unsafe fn probe_guard(
    guard: *const GuardInner,
    addr: u64,
    len: u64,
    write: bool,
) -> bool {
    if guard.is_null() {
        return false;
    }
    // SAFETY: the caller promises the pointer is valid for the call.
    unsafe { ((*guard).probe)(guard as *const (), addr, len, u64::from(write)) == 0 }
}

/// The page probe for one concrete memory type.
///
/// A range inside a cached VMA succeeds at once. Otherwise the range is walked from addr to the
/// first page boundary after it, then one byte per page start. Only addresses the access actually
/// covers are touched, so an identity mapping whose host base is not page-aligned probes
/// successfully. A store probe reads the byte and writes the same value back: that is the closest
/// check the [Memory] trait can make for write permission, and it leaves the byte unchanged.
///
/// After a successful probe of a memory type with a map generation, the VMA holding the range is
/// cached so the next access to it (in generated code or here) skips the walk.
unsafe extern "sysv64" fn probe_thunk<M: Memory>(
    guard: *const (),
    addr: u64,
    len: u64,
    write: u64,
) -> u64 {
    if guard.is_null() {
        return 1;
    }
    // SAFETY: generated code and probe_guard pass the guard's own boxed state, which outlives
    // every call.
    let guard = unsafe { &*(guard as *const GuardInner) };
    let mem = guard.mem;
    if mem.is_null() || len == 0 {
        return u64::from(mem.is_null());
    }
    let Some(end) = addr.checked_add(len - 1) else {
        return 1;
    };
    let write = write != 0;
    // SAFETY: the memory object is alive while the guard is.
    if unsafe { guard.cache_hit(addr, len, write) } {
        return 0;
    }
    // SAFETY: generated code passes the context's own *mut M, which the guard's owner keeps
    // alive and does not mutably borrow while the probe runs.
    let mem = unsafe { &mut *(mem as *mut M) };
    let mut at = addr;
    loop {
        let mut byte = [0u8; 1];
        if mem.read(at, &mut byte).is_err() {
            return 1;
        }
        if write && mem.write(at, &byte).is_err() {
            return 1;
        }
        if at >= end {
            break;
        }
        let boundary = (at | (PROBE_PAGE - 1)).checked_add(1);
        match boundary {
            Some(next) if next <= end => at = next,
            _ => break,
        }
    }
    if let Some(&generation) = mem.map_generation()
        && let Some((lo, hi)) = mem.access_span(addr, write)
        && lo <= addr
        && end < hi
    {
        guard.fill(generation, lo, hi, write);
    }
    0
}

/// A probe for a guard with no memory object: every access is unmapped.
unsafe extern "sysv64" fn probe_unavailable(
    _guard: *const (),
    _addr: u64,
    _len: u64,
    _write: u64,
) -> u64 {
    1
}
