//! The shadow-map indirect dispatch table.
//!
//! A guest indirect branch (`BR`, `BLR`, an indirect `RET`) has no compile-time target, so the
//! template cannot patch a direct jump into the successor the way [crate::chain] does for a
//! direct branch. Instead each such site ends in a small **probe**: the generated code hashes
//! the target guest PC into a T1-owned table, checks that the slot names exactly that PC, and
//! jumps straight to the translated block's entry when it does. A miss falls through to the
//! ordinary dispatcher exit (the block writes `CpuState::pc = target` and returns), so Rust
//! compiles the block and retries -- exactly the pre-dispatch path.
//!
//! # Geometry
//!
//! The table is a **direct-mapped**, power-of-two array of [`TABLE_ENTRIES`] (64 Ki) slots. Each
//! slot is a 16-byte *(tag, entry)* pair, so one probe touches one cache line and one page:
//! the tag at `base + 16 * index`, the entry at `base + 16 * index + 8`. A tag is the full
//! 64-bit guest PC, so a hit is exact for *any* PC, aligned or not; a slot holding a different
//! PC simply misses and never jumps into the wrong block. Collisions are resolved by
//! replacement: the newest published block owns the slot and the older one is only reachable
//! through the dispatcher again.
//!
//! The index is
//!
//! ```text
//! index = (pc >> 2) & (TABLE_ENTRIES - 1)
//! ```
//!
//! i.e. the 4-byte instruction slot, unhashed. The probe sits on the critical path of every
//! indirect branch (the host `jmp` cannot resolve before the slot is loaded), so the index is
//! one `and` instead of a multiply: generated code computes `pc & (TABLE_MASK << 2)` and
//! scales it by 4. Code within one 256 KiB window never collides with itself, and the targets
//! of one site (an interpreter's opcode handlers, a switch) land on neighbouring slots, i.e.
//! on a few cache lines and pages instead of one page per target. Two PCs a multiple of
//! 256 KiB apart collide. The index never traps: the mask bounds it, so a wild guest PC can
//! only miss. [`dispatch_index`] is the same function in Rust, used by
//! [`IndirectMap::publish`] and by the tests.
//!
//! # Empty slots
//!
//! A tag match alone proves the slot is populated, so the probe is `cmp tag; jne miss;
//! jmp [entry]` with no test of the entry. An empty slot therefore holds a tag that no probe
//! of *that slot* can present: [`empty_tag`], a PC that indexes a different slot (0 everywhere
//! except slot 0, whose own index is 0).
//!
//! # Lifetime
//!
//! An entry is an executable address inside one [rox_cache::Cache]. The map remembers the
//! cache it was bound to and empties itself when a different cache is handed to
//! [crate::T1], because the old addresses would be wild jumps. [crate::T1::reset_chains]
//! clears it too (the caller retires code then), and a stale entry is at worst a miss: the
//! tag check rejects a PC whose block this table does not map.
//!
//! # Publication order
//!
//! [`IndirectMap::publish`] empties the tag, stores the entry, and only then stores the new
//! tag, so a slot never pairs a tag with another block's entry.

use alloc::vec::Vec;
use core::cell::Cell;

use rox_cache::Cache;

/// log2 of the number of slots in the dispatch table.
pub const TABLE_BITS: u32 = 16;

/// Number of slots in the dispatch table (64 Ki).
pub const TABLE_ENTRIES: usize = 1 << TABLE_BITS;

/// Mask applied to the hashed index, `TABLE_ENTRIES - 1`.
pub const TABLE_MASK: u64 = (TABLE_ENTRIES as u64) - 1;

/// log2 of the size of one `(tag, entry)` slot in bytes.
pub const SLOT_SHIFT: u32 = 4;

/// Byte offset of the entry inside a slot (the tag comes first).
pub const ENTRY_OFF: i32 = 8;

/// The mask generated code applies to the guest PC itself: the index, still shifted left by
/// the two alignment bits. Scaled by 4 it is the slot's byte offset.
pub const PC_MASK: i64 = (TABLE_MASK << 2) as i64;

/// The dispatch slot a guest PC indexes.
///
/// This is the exact function the generated probe evaluates, so tests and diagnostics can
/// predict (and deliberately collide) slots.
pub fn dispatch_index(pc: u64) -> usize {
    ((pc >> 2) & TABLE_MASK) as usize
}

/// The tag an empty slot holds: a PC that indexes some other slot, so no probe matches it.
const fn empty_tag(index: usize) -> u64 {
    if index == 0 { 4 } else { 0 }
}

/// Translation-time and run-time counters for shadow-map indirect dispatch.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct IndirectStats {
    /// `BR`/`BLR`/`RET` exits emitted with a table probe.
    pub sites: u64,
    /// Probes that jumped straight into a translated block.
    pub hits: u64,
    /// Probes that fell back to the dispatcher.
    pub misses: u64,
}

/// The direct-mapped indirect dispatch table and its two counter pairs.
pub struct IndirectMap {
    /// Executable-view base of the cache the entries describe; 0 when unbound.
    cache_base: u64,
    /// [`TABLE_ENTRIES`] `(guest PC, block entry)` pairs.
    ///
    /// Empty when indirect dispatch is disabled, in which case no template probes it.
    slots: Vec<u64>,
    /// Slots currently populated (a reset or cache change clears it).
    filled: Cell<u64>,
    /// Probes that hit, accumulated across [crate::T1::run_block] calls.
    hits: Cell<u64>,
    /// Probes that missed, accumulated across [crate::T1::run_block] calls.
    misses: Cell<u64>,
    /// Blocks below this guest PC are never published
    /// ([crate::T1Config::system_page_local_below]); 0 publishes every block.
    min_pc: u64,
}

/// Zero the `words` 64-bit words at `table`, which may be uninitialised.
///
/// The table is one MiB of anonymous memory of which a thread uses a few pages. Giving the
/// whole pages back (`MADV_DONTNEED`: they read as zeroes again and are mapped on the next
/// write) costs one system call instead of a write to every byte. It matters most where the
/// bytes are not fresh from the kernel: glibc stops serving a block of this size with a new
/// mapping once one such block was freed (a guest thread ended, a fork child rebuilt its
/// translator), so `calloc` clears it by hand, 256 page faults; and in a fork child every
/// page of an inherited table is copy-on-write (0.45 ms per translator, measured).
///
/// # Safety
///
/// `table` is valid for writes of `words` words, exclusively owned, and private anonymous
/// memory (the heap or an anonymous mapping).
unsafe fn zero_table(table: *mut u64, words: usize) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64", not(miri)))]
    {
        const PAGE: usize = 4096;
        const SYS_MADVISE: isize = 28;
        const MADV_DONTNEED: usize = 4;
        let start = table as usize;
        let end = start + 8 * words;
        let low = (start + PAGE - 1) & !(PAGE - 1);
        let high = end & !(PAGE - 1);
        if high > low {
            let result: isize;
            // SAFETY: the range is whole pages inside the caller's allocation, so the
            // call's only effect is that those pages read as zeroes.
            unsafe {
                core::arch::asm!(
                    "syscall",
                    inlateout("rax") SYS_MADVISE => result,
                    in("rdi") low,
                    in("rsi") high - low,
                    in("rdx") MADV_DONTNEED,
                    lateout("rcx") _,
                    lateout("r11") _,
                    options(nostack),
                );
            }
            if result == 0 {
                // SAFETY: both ranges are inside the allocation.
                unsafe {
                    core::ptr::write_bytes(table, 0, (low - start) / 8);
                    core::ptr::write_bytes(high as *mut u64, 0, (end - high) / 8);
                }
                return;
            }
        }
    }
    // SAFETY: the caller's contract.
    unsafe { core::ptr::write_bytes(table, 0, words) };
}

/// A zeroed table of `words` words whose untouched pages are not mapped ([zero_table]).
fn zeroed_table(words: usize) -> Vec<u64> {
    let mut table: Vec<u64> = Vec::with_capacity(words);
    // SAFETY: the buffer is this vector's own, of `words` words, and from the global
    // allocator; every word is initialised (to zero) before the length covers it.
    unsafe {
        zero_table(table.as_mut_ptr(), words);
        table.set_len(words);
    }
    table
}

impl IndirectMap {
    /// An empty map. `enabled` allocates the table; a disabled map never has probes to serve.
    pub(crate) fn new(enabled: bool) -> IndirectMap {
        let mut map = IndirectMap {
            cache_base: 0,
            // Zeroed (and therefore lazily mapped): every slot but the first is already empty.
            slots: if enabled {
                zeroed_table(2 * TABLE_ENTRIES)
            } else {
                Vec::new()
            },
            filled: Cell::new(0),
            hits: Cell::new(0),
            misses: Cell::new(0),
            min_pc: 0,
        };
        map.clear_slots(false);
        map
    }

    /// Never publish a block below `pc` ([crate::T1Config::system_page_local_below]).
    pub(crate) fn set_min_pc(&mut self, pc: u64) {
        self.min_pc = pc;
    }

    /// Empty every slot. `touched` is false for a table that is still all zeroes, which only
    /// needs slot 0's tag.
    fn clear_slots(&mut self, touched: bool) {
        if self.slots.is_empty() {
            return;
        }
        if touched {
            // SAFETY: the vector's own buffer.
            unsafe { zero_table(self.slots.as_mut_ptr(), self.slots.len()) };
        }
        self.slots[0] = empty_tag(0);
    }

    /// Whether this map owns a table at all.
    pub(crate) fn is_enabled(&self) -> bool {
        !self.slots.is_empty()
    }

    /// The base address generated code probes through `CallFrame`; 0 when disabled.
    pub(crate) fn base(&self) -> u64 {
        self.slots.as_ptr() as u64
    }

    /// Drop every entry, keeping the allocation (the address embedded in live blocks).
    pub(crate) fn reset(&mut self) {
        // A table nothing was ever entered into is still all zeroes (and unmapped).
        self.clear_slots(self.filled.get() != 0);
        self.cache_base = 0;
        self.filled.set(0);
    }

    /// Bind the map to `cache`, clearing it when the cache changed.
    ///
    /// Returns `true` when entries had to be dropped.
    pub(crate) fn bind(&mut self, cache: &Cache) -> bool {
        if self.slots.is_empty() || self.cache_base == cache.rx_addr() {
            return false;
        }
        let dropped = self.filled.get();
        // A brand-new table is already zero and a reset zeroes it, so there is nothing to clear
        // when no slot was ever populated. This matters at startup: the table is one MiB and the
        // first compile would otherwise write every byte of it again.
        if dropped != 0 {
            self.clear_slots(true);
        }
        self.cache_base = cache.rx_addr();
        self.filled.set(0);
        dropped != 0
    }

    /// Publish the block for `pc` at executable address `entry`.
    ///
    /// The slot is emptied before the entry changes and tagged last (see the module docs).
    pub(crate) fn publish(&mut self, cache: &Cache, pc: u64, entry: u32) {
        if pc < self.min_pc {
            return;
        }
        self.publish_below_min(cache, pc, entry);
    }

    /// [IndirectMap::publish] even below the page-local bound: the dispatcher vouches for the
    /// block's pages until it withdraws the entry ([crate::T1::allow_cross_page]).
    pub(crate) fn publish_below_min(&mut self, cache: &Cache, pc: u64, entry: u32) {
        if !self.is_enabled() {
            return;
        }
        self.bind(cache);
        let index = dispatch_index(pc);
        let had = self.slots[2 * index + 1] != 0;
        self.slots[2 * index] = empty_tag(index);
        self.slots[2 * index + 1] = u64::from(entry);
        self.slots[2 * index] = pc;
        if !had {
            self.filled.set(self.filled.get() + 1);
        }
    }

    /// [IndirectMap::publish] for a caller that only knows the cache's executable-view base
    /// (a parallel dispatcher's thread, which must not touch the cache object another thread
    /// may be translating into).
    pub(crate) fn publish_at(&mut self, cache_base: u64, pc: u64, entry: u32) {
        if !self.is_enabled() || pc < self.min_pc {
            return;
        }
        if self.cache_base != cache_base {
            if self.filled.get() != 0 {
                self.clear_slots(true);
            }
            self.cache_base = cache_base;
            self.filled.set(0);
        }
        let index = dispatch_index(pc);
        let had = self.slots[2 * index + 1] != 0;
        self.slots[2 * index] = empty_tag(index);
        self.slots[2 * index + 1] = u64::from(entry);
        self.slots[2 * index] = pc;
        if !had {
            self.filled.set(self.filled.get() + 1);
        }
    }

    /// Clear the slot for `pc` if it still names that PC.
    pub(crate) fn remove(&mut self, pc: u64) {
        if !self.is_enabled() {
            return;
        }
        let index = dispatch_index(pc);
        if self.slots[2 * index] == pc && self.slots[2 * index + 1] != 0 {
            self.slots[2 * index] = empty_tag(index);
            self.slots[2 * index + 1] = 0;
            self.filled.set(self.filled.get().saturating_sub(1));
        }
    }

    /// Number of populated slots.
    pub(crate) fn entries(&self) -> u64 {
        self.filled.get()
    }

    /// Copy every populated `(tag, entry)` slot, for the persistent cache image.
    ///
    /// The result is empty when the table is disabled. Entries are raw executable addresses;
    /// the caller validates and converts them to cache offsets.
    pub(crate) fn snapshot(&self) -> Vec<(u64, u64)> {
        let mut entries = Vec::with_capacity(self.filled.get() as usize);
        if self.is_enabled() {
            for slot in self.slots.chunks_exact(2) {
                if slot[1] != 0 {
                    entries.push((slot[0], slot[1]));
                }
            }
        }
        entries
    }

    /// Probes that hit.
    pub(crate) fn hits(&self) -> u64 {
        self.hits.get()
    }

    /// Probes that missed.
    pub(crate) fn misses(&self) -> u64 {
        self.misses.get()
    }

    /// Add one invocation's probe counters.
    pub(crate) fn record(&self, hits: u64, misses: u64) {
        if hits != 0 {
            self.hits.set(self.hits.get() + hits);
        }
        if misses != 0 {
            self.misses.set(self.misses.get() + misses);
        }
    }
}

impl core::fmt::Debug for IndirectMap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IndirectMap")
            .field("enabled", &self.is_enabled())
            .field("cache_base", &format_args!("{:#x}", self.cache_base))
            .field("entries", &self.entries())
            .field("hits", &self.hits())
            .field("misses", &self.misses())
            .finish()
    }
}

/// The always-miss table an interrupt request swaps in ([`kick`]): zero tags everywhere, which
/// is [`empty_tag`] for every slot but slot 0. Slot 0's tag is set to 4 on first use, so it
/// lives in `.bss` and costs no binary size; its pages stay the shared zero page.
static MISS_TABLE: [core::sync::atomic::AtomicU64; 2 * TABLE_ENTRIES] =
    [const { core::sync::atomic::AtomicU64::new(0) }; 2 * TABLE_ENTRIES];

/// Base of the always-miss table (see [`MISS_TABLE`]).
pub(crate) fn miss_table() -> u64 {
    use core::sync::atomic::Ordering;
    MISS_TABLE[0].store(empty_tag(0), Ordering::Relaxed);
    MISS_TABLE.as_ptr() as u64
}

/// Ask the thread that runs `state` to return to its dispatcher, from any host thread.
///
/// Sets `CpuState::interrupt` (which the body-entry, back-edge and loop-head polls test) and
/// then swaps `CpuState::indirect_base` for an always-miss table, so a cycle closed only by
/// indirect branches leaves at its next probe ([`crate::T1Config::poll_entry`]). The owner
/// clears the byte when it handles the request; the next `run_block*` call re-arms the real
/// table. The order (byte, then base, both sequentially consistent) pairs with that re-arm:
/// either the owner sees the byte, or the swap lands after its store.
///
/// # Safety
///
/// `state` must point to a live `CpuState` for the duration of the call. Only the two fields
/// named above are written, atomically.
pub unsafe fn kick(state: *mut rox_state::CpuState) {
    use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};
    // SAFETY: the caller guarantees `state` is live; both fields are naturally aligned and
    // only ever accessed atomically while another thread may run the state.
    unsafe {
        let interrupt = &*(core::ptr::addr_of_mut!((*state).interrupt) as *const AtomicU8);
        let base = &*(core::ptr::addr_of_mut!((*state).indirect_base) as *const AtomicU64);
        interrupt.store(1, Ordering::SeqCst);
        base.store(miss_table(), Ordering::SeqCst);
    }
}

/// The owner's half of [`kick`], before every entry into generated code built with
/// [`crate::T1Config::poll_entry`]: point `CpuState::indirect_base` at `real` (the runner's
/// table) unless a request is pending, in which case at the always-miss table.
pub(crate) fn arm_indirect_base(state: &mut rox_state::CpuState, real: u64) {
    use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};
    // SAFETY: `state` is exclusively borrowed by the owner, but a kicker may store the two
    // fields concurrently through a raw pointer, so they are accessed atomically here.
    let (interrupt, base) = unsafe {
        (
            &*(core::ptr::addr_of_mut!(state.interrupt) as *const AtomicU8),
            &*(core::ptr::addr_of_mut!(state.indirect_base) as *const AtomicU64),
        )
    };
    let want = if interrupt.load(Ordering::Relaxed) != 0 {
        miss_table()
    } else {
        real
    };
    if base.load(Ordering::Relaxed) == want {
        return;
    }
    base.store(want, Ordering::SeqCst);
    if want == real && interrupt.load(Ordering::SeqCst) != 0 {
        // A request raced with the store above and its swap may have landed first.
        base.store(miss_table(), Ordering::SeqCst);
    }
}
