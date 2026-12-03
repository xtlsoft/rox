//! Self-modifying-code invalidation for the T1 dispatcher.
//!
//! AArch64 requires a guest that changes its own code to execute `IC IVAU` (one line) or
//! `IC IALLU` (everything) followed by `ISB` before the new instructions run. rox's contract is
//! the same, plus one improvement: a **store that the T0 fallback executes** into a writable page
//! holding translated code is noticed immediately, so a guest that patches code and only then
//! flushes finds the new bytes even if a stale block would otherwise have run first.
//!
//! # What is watched
//!
//! Only blocks whose guest page is mapped **writable** are watched. A block in a read-only page
//! cannot be changed by the guest (a store would be a host fault, which the T1 path reports as a
//! crash), so watching it would cost a comparison per fallback step for nothing. That is what
//! keeps a normal program's text free of invalidation overhead: its text is `R-X`, so the watched
//! set is empty and every hook below is a single `is_empty` test.
//!
//! A page that becomes writable later (`mprotect`, a fresh `mmap`) is picked up after the
//! syscall that changed it, so a JIT that allocates its code page after the first translation is
//! still covered.
//!
//! # What is checked, and when
//!
//! Each watched block stores the guest words it was translated from. After every instruction the
//! T0 fallback executes (and after every syscall, which can write guest memory through `read`,
//! `mmap` or `mprotect`) the watched words are compared with the live ones; a block whose words
//! changed is reported to the dispatcher, which calls [rox_t1::T1::invalidate_range] for its guest
//! range. `IC IVAU` invalidates the 64-byte line it names; `IC IALLU`/`IC IALLUIS` invalidates
//! everything.
//!
//! # The documented limit
//!
//! A store executed by **T1-translated** code into a writable page is not trapped: rox does not
//! write-protect guest code pages (see docs/design/01 section 7). Such a store becomes visible at
//! the guest's next `IC IVAU`/`IC IALLU`, which the architecture requires before the new code may
//! execute, and the flush invalidates unconditionally. A guest that patches code and executes it
//! with no flush at all is relying on behaviour AArch64 leaves unspecified.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use rox_a64::{CacheOp, Op, Persona, SysOp, decode};
use rox_mem::{AddressSpace, PAGE_SIZE, Perms};
use rox_state::CpuState;
use rox_t1::{T1, TranslatedBlock};

/// Size of one guest instruction-cache line: the granularity `IC IVAU` invalidates.
pub const ICACHE_LINE: u64 = 64;

/// What a cache-maintenance instruction asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Flush {
    /// Not a flush.
    None,
    /// Invalidate the translations overlapping this cache line.
    Line(u64),
    /// Invalidate every translation (`IC IALLU`/`IC IALLUIS`).
    All,
}

/// Decode a guest instruction word into a flush request.
///
/// `state` supplies the address register for `IC IVAU`. Both the decoded form (rox-a64 decodes
/// `IC IVAU`) and the raw `IC IALLU`/`IC IALLUIS` encodings are recognized, because the decoder
/// does not name the `IALLU` forms.
pub fn decode_flush(word: u32, pc: u64, state: &CpuState, persona: &Persona) -> Flush {
    // IC IALLU is SYS #0, C7, C5, #0; IC IALLUIS sets bit 7 of the CRm/op2 field.
    if (word & 0xFFFF_FF7F) == 0xD508_751F {
        return Flush::All;
    }
    match decode(word, pc, persona).op {
        Op::System {
            op:
                SysOp::Cache {
                    rt,
                    op: CacheOp::IcIvau,
                },
        } => Flush::Line(state.xr(rt) & !(ICACHE_LINE - 1)),
        _ => Flush::None,
    }
}

/// Whether `word` is a data-cache maintenance instruction that leaves memory contents alone:
/// `DC CVAC`, `CVAU`, `CVAP`, `CVADP` or `CIVAC` (SYS with C7 and C10..C14). A T0 step of
/// one cannot have changed watched code; HotSpot issues one per line of every method it
/// installs, next to the `IC IVAU`.
pub fn is_cache_clean(word: u32) -> bool {
    let sys = word & 0xfff8_0000 == 0xd508_0000;
    let (crn, crm) = ((word >> 12) & 15, (word >> 8) & 15);
    sys && crn == 7 && (10..=14).contains(&crm)
}

/// One watched block: the guest words it was translated from, one segment per guest range.
///
/// A T1 block has one segment (`pc`). A region has one per range of its plan, so a write into
/// any constituent block of the region invalidates it.
#[derive(Debug)]
struct Watched {
    segments: Vec<(u64, Vec<u32>)>,
}

/// The set of translated blocks whose guest page is writable.
#[derive(Debug, Default)]
pub struct CodeGuard {
    /// Guest PC to the words it was translated from.
    watched: BTreeMap<u64, Watched>,
    /// Guest page to "is writable", refreshed after a mapping syscall.
    pages: BTreeMap<u64, bool>,
    /// Blocks watched since the guard was created.
    watched_total: u64,
    /// Guest ranges `[start, end)` of region blocks, keyed by the region's entry PC. They stay
    /// until the block is dropped ([`CodeGuard::unwatch`]/[`CodeGuard::clear`]), so a rescan
    /// that re-adds the block (a page that became writable) covers every range again.
    regions: BTreeMap<u64, Vec<(u64, u64)>>,
    /// An upper bound on the bytes a watched block covers from its PC (it only grows).
    span: u64,
    /// The watched blocks that are not one run of words starting at their PC (regions): the
    /// PC order says nothing about where their words are, so a ranged check looks at each
    /// of them. An entry may outlive its block's watch.
    scattered: BTreeSet<u64>,
}

/// A summary of where watched code is, for readers that do not hold the translator: one bit
/// per hashed 2 MiB granule that has held a watched word since the last [CodeGuard::clear].
///
/// The parallel runtime asks it after a syscall that wrote a known guest range: a range whose
/// granules have no bit cannot have changed watched code, so the translator lock (and the
/// comparison under it) is skipped. A bit is set before the watch that needs it exists, and
/// bits are only cleared when nothing is watched, so a stale answer is always "maybe".
/// There is one translator per process; a second guard in the same process (tests) only adds
/// bits.
static SUMMARY: [AtomicU64; SUMMARY_WORDS] = [const { AtomicU64::new(0) }; SUMMARY_WORDS];
const SUMMARY_WORDS: usize = 64;
const SUMMARY_SHIFT: u32 = 21;
/// Ranges wider than this many granules are not looked up: the answer is "maybe".
const SUMMARY_SPAN: u64 = 64;

fn summary_slot(granule: u64) -> (usize, u64) {
    let hash = granule.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52;
    ((hash >> 6) as usize % SUMMARY_WORDS, 1 << (hash & 63))
}

fn summary_mark(start: u64, end: u64) {
    let last = end.saturating_sub(1).max(start) >> SUMMARY_SHIFT;
    for granule in (start >> SUMMARY_SHIFT)..=last {
        let (word, bit) = summary_slot(granule);
        SUMMARY[word].fetch_or(bit, Ordering::SeqCst);
    }
}

/// Whether `[start, end)` may hold watched code (see [SUMMARY]). Callable without any lock.
pub fn may_be_watched(start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let first = start >> SUMMARY_SHIFT;
    let last = (end - 1) >> SUMMARY_SHIFT;
    if last - first >= SUMMARY_SPAN {
        return true;
    }
    (first..=last).any(|granule| {
        let (word, bit) = summary_slot(granule);
        SUMMARY[word].load(Ordering::SeqCst) & bit != 0
    })
}

impl Watched {
    /// Whether guest memory still holds the words this block was translated from; `live`
    /// is scratch space.
    fn same<M: AddressSpace>(&self, mem: &M, live: &mut Vec<u8>) -> bool {
        self.segments.iter().all(|(start, words)| {
            live.resize(words.len() * 4, 0);
            mem.read(*start, live).is_ok()
                && live
                    .chunks_exact(4)
                    .zip(words)
                    .all(|(bytes, word)| bytes == word.to_le_bytes())
        })
    }
}

impl CodeGuard {
    /// An empty guard.
    pub fn new() -> CodeGuard {
        CodeGuard::default()
    }

    /// Number of blocks currently watched.
    pub fn len(&self) -> usize {
        self.watched.len()
    }

    /// Whether nothing is watched (the fast path of every hook).
    pub fn is_empty(&self) -> bool {
        self.watched.is_empty()
    }

    /// Blocks watched since the guard was created.
    pub fn watched_total(&self) -> u64 {
        self.watched_total
    }

    /// The guest PCs currently watched.
    pub fn pcs(&self) -> impl Iterator<Item = u64> + '_ {
        self.watched.keys().copied()
    }

    /// Stop watching `pc` (the dispatcher dropped its block).
    pub fn unwatch(&mut self, pc: u64) {
        self.watched.remove(&pc);
        self.regions.remove(&pc);
        self.scattered.remove(&pc);
    }

    /// Forget every watched block (a full invalidation).
    pub fn clear(&mut self) {
        for word in &SUMMARY {
            word.store(0, Ordering::SeqCst);
        }
        self.watched.clear();
        self.regions.clear();
        self.scattered.clear();
    }

    /// Re-read every page's writability, keeping the blocks that are still writable.
    ///
    /// Called after a syscall that can change mappings. A block whose page became read-only is
    /// dropped from the watch set; a block whose page became writable is added by [CodeGuard::sync].
    pub fn refresh_pages<M: AddressSpace>(&mut self, mem: &M) {
        self.pages.clear();
        let pcs: Vec<u64> = self.watched.keys().copied().collect();
        for pc in pcs {
            let ranges = self.ranges_of(pc, 4);
            if !ranges
                .iter()
                .any(|&(start, _)| self.page_writable(mem, start))
            {
                self.watched.remove(&pc);
            }
        }
    }

    /// [CodeGuard::refresh_pages] after a call that can only have changed the pages of
    /// `[start, end)` (page aligned): the cached writability of those pages is dropped and
    /// only the watched blocks that start there, and the regions, are looked at again.
    pub fn refresh_pages_in<M: AddressSpace>(&mut self, mem: &M, start: u64, end: u64) {
        let stale: Vec<u64> = self
            .pages
            .range(start..end)
            .map(|(page, _)| *page)
            .collect();
        for page in stale {
            self.pages.remove(&page);
        }
        let mut pcs: Vec<u64> = self.watched.range(start..end).map(|(pc, _)| *pc).collect();
        pcs.extend(
            self.scattered
                .iter()
                .filter(|pc| !(start..end).contains(pc) && self.watched.contains_key(pc)),
        );
        for pc in pcs {
            let ranges = self.ranges_of(pc, 4);
            if !ranges
                .iter()
                .any(|&(start, _)| self.page_writable(mem, start))
            {
                self.watched.remove(&pc);
            }
        }
    }

    /// Add every block of `t1` that is not watched yet and sits in a writable page.
    pub fn sync<M: AddressSpace>(&mut self, t1: &T1, mem: &M) {
        for (pc, guest_bytes) in t1.guest_blocks() {
            self.add(mem, pc, guest_bytes);
        }
    }

    /// [CodeGuard::sync] after a call that can only have changed the pages of
    /// `[start, end)` (an `mprotect`, a fixed `mmap`): linear in the blocks there.
    pub fn sync_range<M: AddressSpace>(&mut self, t1: &T1, mem: &M, start: u64, end: u64) {
        for (pc, guest_bytes) in t1.guest_blocks_near(start, end) {
            self.add(mem, pc, guest_bytes);
        }
    }

    /// Watch the blocks translated since the last call (see [`T1::take_fresh_blocks`]): the
    /// per-compile form of [`CodeGuard::sync`], linear in the new blocks only.
    pub fn sync_fresh<M: AddressSpace>(&mut self, t1: &mut T1, mem: &M) {
        for (pc, guest_bytes) in t1.take_fresh_blocks() {
            self.add(mem, pc, guest_bytes);
        }
    }

    /// [CodeGuard::sync_fresh] for a caller that took the fresh blocks itself.
    pub fn sync_blocks<M: AddressSpace>(&mut self, mem: &M, blocks: &[(u64, u32)]) {
        for &(pc, guest_bytes) in blocks {
            self.add(mem, pc, guest_bytes);
        }
    }

    /// The guest ranges of the block at `pc`: its region ranges, or `[pc, pc + guest_bytes)`.
    fn ranges_of(&self, pc: u64, guest_bytes: u64) -> Vec<(u64, u64)> {
        match self.regions.get(&pc) {
            Some(ranges) => ranges.clone(),
            None => vec![(pc, pc + guest_bytes)],
        }
    }

    /// Watch the block at `pc` over `ranges` when any of its pages is writable.
    fn add_ranges<M: AddressSpace>(&mut self, mem: &M, pc: u64, ranges: &[(u64, u64)]) -> bool {
        if self.watched.contains_key(&pc) {
            return true;
        }
        if ranges.is_empty()
            || ranges.iter().any(|&(start, end)| start >= end)
            || !ranges
                .iter()
                .any(|&(start, _)| self.page_writable(mem, start))
        {
            return false;
        }
        let mut segments = Vec::with_capacity(ranges.len());
        for &(start, end) in ranges {
            // Before the words are read: a writer that misses the bit wrote before this.
            summary_mark(start, end);
            let Some(words) = read_words(mem, start, ((end - start) / 4) as u32) else {
                return false;
            };
            segments.push((start, words));
        }
        match segments.as_slice() {
            [(start, words)] if *start == pc => {
                self.span = self.span.max(words.len() as u64 * 4);
            }
            _ => {
                self.scattered.insert(pc);
            }
        }
        self.watched.insert(pc, Watched { segments });
        self.watched_total += 1;
        true
    }

    /// Watch a block by its recorded size, region ranges taking precedence.
    fn add<M: AddressSpace>(&mut self, mem: &M, pc: u64, guest_bytes: u32) {
        if (guest_bytes == 0 && !self.regions.contains_key(&pc)) || self.watched.contains_key(&pc) {
            return;
        }
        let ranges = self.ranges_of(pc, u64::from(guest_bytes));
        self.add_ranges(mem, pc, &ranges);
    }

    /// Watch a region block over every guest range of its plan (replacing the head-only watch
    /// a T1 block at the same PC had). Returns whether it is watched (some page is writable).
    pub fn watch_region<M: AddressSpace>(
        &mut self,
        block: &TranslatedBlock,
        ranges: &[(u64, u64)],
        mem: &M,
    ) -> bool {
        let pc = block.guest_pc;
        self.watched.remove(&pc);
        self.regions.insert(pc, ranges.to_vec());
        self.add_ranges(mem, pc, ranges)
    }

    /// Watch one block if its page is writable. Returns whether it is watched.
    pub fn watch<M: AddressSpace>(&mut self, block: &TranslatedBlock, mem: &M) -> bool {
        let pc = block.guest_pc;
        if self.watched.contains_key(&pc) {
            return true;
        }
        if block.guest_bytes == 0 && !self.regions.contains_key(&pc) {
            return false;
        }
        let ranges = self.ranges_of(pc, block.guest_bytes);
        self.add_ranges(mem, pc, &ranges)
    }

    /// Watched PCs whose live guest words no longer match what was translated.
    ///
    /// A block that vanished (its page is gone or unreadable) is reported too: it cannot be run
    /// correctly from the translated bytes, so the dispatcher re-translates it and fails the same
    /// way the interpreter would.
    pub fn changed<M: AddressSpace>(&self, mem: &M) -> Vec<u64> {
        let mut live = Vec::new();
        self.watched
            .iter()
            .filter(|(_, watched)| !watched.same(mem, &mut live))
            .map(|(pc, _)| *pc)
            .collect()
    }

    /// [CodeGuard::changed] for a caller that knows the only guest bytes written since the
    /// last check are inside `ranges` (`[start, end)` each): only the blocks that can
    /// overlap them are compared.
    pub fn changed_in<M: AddressSpace>(&self, mem: &M, ranges: &[(u64, u64)]) -> Vec<u64> {
        let mut live = Vec::new();
        let mut changed = Vec::new();
        for &(start, end) in ranges {
            if start >= end {
                continue;
            }
            let first = start.saturating_sub(self.span);
            for (pc, watched) in self.watched.range(first..end) {
                if !watched.same(mem, &mut live) && !changed.contains(pc) {
                    changed.push(*pc);
                }
            }
        }
        for pc in &self.scattered {
            let Some(watched) = self.watched.get(pc) else {
                continue;
            };
            let touched = watched.segments.iter().any(|(at, words)| {
                let until = at + words.len() as u64 * 4;
                ranges
                    .iter()
                    .any(|&(start, end)| *at < end && start < until)
            });
            if touched && !watched.same(mem, &mut live) && !changed.contains(pc) {
                changed.push(*pc);
            }
        }
        changed
    }

    /// Whether the page holding `pc` is writable, cached per page.
    fn page_writable<M: AddressSpace>(&mut self, mem: &M, pc: u64) -> bool {
        let key = pc & !(PAGE_SIZE - 1);
        if let Some(writable) = self.pages.get(&key) {
            return *writable;
        }
        let writable = mem
            .page_perms(pc)
            .is_some_and(|perms| perms.contains(Perms::WRITE));
        self.pages.insert(key, writable);
        writable
    }
}

/// Read `count` guest words starting at `pc`, or `None` when the range is unreadable.
fn read_words<M: AddressSpace>(mem: &M, pc: u64, count: u32) -> Option<Vec<u32>> {
    let mut bytes = vec![0u8; count as usize * 4];
    mem.read(pc, &mut bytes).ok()?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect(),
    )
}
