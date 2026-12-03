//! Block chaining: the per-PC block map and the patchable exit jumps.
//!
//! T1 translates one guest basic block at a time, and a dispatcher normally bounces through
//! Rust between blocks. That costs more than the translated code itself in tight guest loops
//! (a hash-map lookup, a call, a ret and the per-block flag round trip for a handful of guest
//! instructions). Chaining removes the round trip: when a block exits to a guest PC whose block
//! is already translated, the exit's `jmp` is patched to jump straight into the successor's
//! entry instead of the shared epilogue, and the successor returns to the *original* caller.
//!
//! Nothing about the generated code's contract changes. Every block is still:
//!
//! * entered with `RDI` holding `*mut CpuState` (and, when it needs them, EFLAGS holding the
//!   canonical NZCV image, or `CpuState::nzcv` holding it);
//! * left through a path that writes `CpuState::pc` and returns one of the `EXIT_*` codes —
//!   unless the exit was chained, in which case the successor's own exit does that;
//! * self-contained at its body entry: the static [crate::RegisterMap::t1_default] homes are
//!   shared by every block of an invocation, so jumping into a successor's body is exactly
//!   what a chained edge should do. The successor's root prologue is skipped (the homes are
//!   already live); the last block of the chain spills them in the shared epilogue.
//!
//! A chain adds nothing to the host stack: the only long-lived pushes are the root prologue's
//! saved host registers, which the shared epilogue pops, and the only other traffic is balanced
//! `pushfq`/`popfq` pairs. The last block of a chain therefore returns straight to the Rust
//! caller of the first one.
//!
//! # Safety of appending to the cache and of late blocks
//!
//! A block is published here *after* its bytes have been written. Patching is a 4-byte aligned
//! atomic store through the cache's writable view ([rox_cache::Cache::patch_u32]), so a thread
//! already executing the block sees either the old or the new displacement, never a torn one.
//! Two orders therefore work:
//!
//! * the successor exists first: its entry is in the map, so the new site is patched at once;
//! * the predecessor exists first: the site is parked in `pending` under the target PC and
//!   patched when that PC is translated.
//!
//! # Lifetime and invalidation
//!
//! The map is tied to one [rox_cache::Cache] (its executable view's base address). Handing
//! [crate::T1] a different cache clears the map. If the caller retires and reclaims code, it
//! must call [crate::T1::reset_chains] first: a patched jump into a freed block is a wild jump.
//! Nothing in T1 caches guest-code contents either, so a self-modifying guest needs the same
//! reset it already needs for the translated blocks themselves.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use rox_cache::Cache;

use crate::error::T1Error;
use crate::pool::StubPool;

/// One patchable `jmp rel32` site inside a translated block.
///
/// The site starts out pointing at its cold half: the per-PC pool entry when
/// [crate::T1Config::stub_pool] built one (a five-byte jump to the entry, which materialises the
/// guest PC for the shared stub), or the fall-through to the inline cold stub otherwise. Either
/// way it writes `CpuState::pc` and returns the exit code. Chaining rewrites the displacement so
/// the jump lands on the successor block's entry instead, skipping the cold half.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ChainSite {
    /// Guest PC the exit transfers to.
    pub target_pc: u64,
    /// Byte offset of the 4-byte displacement field, relative to the block's first byte.
    pub offset: usize,
    /// Link to the target's poll entry instead of its body entry (a backward edge under
    /// [crate::T1Config::poll_entry]). A target without one leaves the site on its cold
    /// half, which reaches the dispatcher.
    pub poll: bool,
}

/// Marks a site offset in [ChainMap]'s lists as linking to the poll entry.
const POLL_LINK: usize = 1 << (usize::BITS - 1);

impl ChainSite {
    /// The site's cache offset (for a block at `block_offset`), with the poll flag folded in.
    fn key(&self, block_offset: usize) -> usize {
        (block_offset + self.offset) | if self.poll { POLL_LINK } else { 0 }
    }
}

/// Counters for chaining, for verbose logs and tests.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct ChainStats {
    /// Blocks published to the map.
    pub blocks: u64,
    /// Patchable exit sites emitted.
    pub sites: u64,
    /// Sites patched to a direct jump.
    pub patches: u64,
}

/// The per-PC block map and its pending exit sites.
#[derive(Debug, Default)]
pub struct ChainMap {
    /// Executable-view base of the cache this map describes; 0 when unbound.
    cache_base: u64,
    /// Guest PC to the executable address of the block's entry (the cache's `code_addr` form).
    blocks: BTreeMap<u64, u32>,
    /// Guest PC to the executable address of the block's poll entry, for the blocks that have
    /// one ([crate::T1Config::poll_entry]).
    polls: BTreeMap<u64, u32>,
    /// Guest PC to cache offsets of exit sites waiting for that PC to be translated.
    pending: BTreeMap<u64, Vec<usize>>,
    /// Guest PC to cache offsets of exit sites currently patched into that PC's block, so one
    /// block can be unlinked ([ChainMap::remove]) without republishing every survivor.
    patched: BTreeMap<u64, Vec<usize>>,
    stats: ChainStats,
    /// [crate::T1Config::system_page_local_below]: edges touching guest PCs below this bound
    /// are only linked within one page. 0 links every edge.
    page_local_below: u64,
    /// The largest guest span one block can cover, so a page-local target is known not to
    /// straddle into the next page.
    max_block_bytes: u64,
    /// Cross-page sites below the page-local bound, by target PC, that are not linked: their
    /// target is not (yet) in `xpage_live`. See [ChainMap::allow_cross_page].
    xpage_pending: BTreeMap<u64, Vec<usize>>,
    /// Cross-page sites below the page-local bound currently patched into their target.
    xpage_patched: BTreeMap<u64, Vec<usize>>,
    /// Targets below the page-local bound whose pages the dispatcher checked in its current
    /// epoch, so a cross-page edge may reach them ([ChainMap::allow_cross_page]).
    xpage_live: BTreeSet<u64>,
}

impl ChainMap {
    /// An empty map whose edges below `bound` stay page-local
    /// ([crate::T1Config::system_page_local_below]); `max_block_bytes` is the largest guest
    /// span of one block.
    pub fn page_local(bound: u64, max_block_bytes: u64) -> ChainMap {
        ChainMap {
            page_local_below: bound,
            max_block_bytes,
            ..ChainMap::default()
        }
    }

    /// Whether an exit of the block at `from` may be linked to the block at `to`.
    ///
    /// Above the page-local bound every edge links. Below it the dispatcher checks a block's
    /// page(s) when it enters the block, so translated code may only reach a block whose pages
    /// are the entry page of its predecessor: the same 4 KiB page, starting far enough from the
    /// page end that no block there can straddle into the next one.
    #[inline]
    pub fn may_link(&self, from: u64, to: u64) -> bool {
        if from >= self.page_local_below && to >= self.page_local_below {
            return true;
        }
        const PAGE: u64 = 4096;
        from & !(PAGE - 1) == to & !(PAGE - 1)
            && (to & (PAGE - 1)).saturating_add(self.max_block_bytes) <= PAGE
    }

    /// Forget every block and pending site.
    pub fn reset(&mut self) {
        self.cache_base = 0;
        self.blocks.clear();
        self.polls.clear();
        self.pending.clear();
        self.patched.clear();
        self.xpage_pending.clear();
        self.xpage_patched.clear();
        self.xpage_live.clear();
        self.stats = ChainStats::default();
    }

    /// Bind the map to `cache`, clearing it when the cache changed.
    ///
    /// Returns `true` when an existing map had to be dropped.
    pub fn bind(&mut self, cache: &Cache) -> bool {
        if self.cache_base == cache.rx_addr() {
            return false;
        }
        let had_entries = !self.blocks.is_empty() || !self.pending.is_empty();
        self.blocks.clear();
        self.polls.clear();
        self.pending.clear();
        self.patched.clear();
        self.xpage_pending.clear();
        self.xpage_patched.clear();
        self.xpage_live.clear();
        self.cache_base = cache.rx_addr();
        had_entries
    }

    /// Chaining counters.
    pub fn stats(&self) -> ChainStats {
        self.stats
    }

    /// Number of blocks currently published.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// The executable entry of the block published for `pc`, if any.
    pub fn entry(&self, pc: u64) -> Option<u32> {
        self.blocks.get(&pc).copied()
    }

    /// The executable address of the poll entry of the block published for `pc`, if it has one.
    pub fn poll_entry(&self, pc: u64) -> Option<u32> {
        self.polls.get(&pc).copied()
    }

    /// Where a site with key `key` jumps into the block for `pc`: its poll entry for a poll
    /// link, its body entry otherwise; `None` when that entry does not exist.
    fn link_target(&self, key: usize, pc: u64) -> Option<u32> {
        if key & POLL_LINK != 0 {
            self.polls.get(&pc).copied()
        } else {
            self.blocks.get(&pc).copied()
        }
    }

    /// Publish a freshly written block and chain every exit that now has a target.
    ///
    /// `block_offset` is the block's offset in the cache (from [rox_cache::Cache::alloc]),
    /// `entry_pc` is the guest PC it translates, `entry` its executable address as returned by
    /// [rox_cache::Cache::code_addr], `sites` the patchable exits it emitted, and `pool` the
    /// cold-stub entries an unpatched site is restored to. A site whose PC has no entry falls
    /// through to its inline cold half, which is what the kill-switch form emits. `poll` is the
    /// executable address of the block's poll entry, when it has one.
    #[allow(clippy::too_many_arguments)]
    pub fn publish(
        &mut self,
        cache: &Cache,
        block_offset: usize,
        entry_pc: u64,
        entry: u32,
        poll: Option<u32>,
        sites: &[ChainSite],
        pool: &StubPool,
    ) -> Result<(), T1Error> {
        self.bind(cache);
        self.blocks.insert(entry_pc, entry);
        match poll {
            Some(poll) => self.polls.insert(entry_pc, poll),
            None => self.polls.remove(&entry_pc),
        };
        self.stats.blocks += 1;
        for site in sites {
            self.stats.sites += 1;
            let key = site.key(block_offset);
            if !self.may_link(entry_pc, site.target_pc) {
                // Not linked now: the exit reaches the dispatcher, which checks the target's
                // page first. A low-to-low edge is linked once the dispatcher vouches for the
                // target's pages in its current epoch ([ChainMap::allow_cross_page]).
                let low =
                    entry_pc < self.page_local_below && site.target_pc < self.page_local_below;
                match self.link_target(key, site.target_pc) {
                    Some(target) if low && self.xpage_live.contains(&site.target_pc) => {
                        patch(cache, key, target)?;
                        self.xpage_patched
                            .entry(site.target_pc)
                            .or_default()
                            .push(key);
                        self.stats.patches += 1;
                    }
                    _ => {
                        unpatch(cache, key, pool.entry(site.target_pc))?;
                        if low {
                            self.xpage_pending
                                .entry(site.target_pc)
                                .or_default()
                                .push(key);
                        }
                    }
                }
                continue;
            }
            match self.link_target(key, site.target_pc) {
                Some(target) => {
                    patch(cache, key, target)?;
                    self.patched.entry(site.target_pc).or_default().push(key);
                    self.stats.patches += 1;
                }
                None => {
                    // The target has no block (never translated, or dropped by an invalidation).
                    // Make sure the site is on its cold half: a surviving predecessor may still
                    // carry a displacement into the dropped block's bytes from before it was
                    // invalidated, and that jump must not be taken.
                    unpatch(cache, key, pool.entry(site.target_pc))?;
                    self.pending.entry(site.target_pc).or_default().push(key);
                }
            }
        }
        // A block that was compiled after its predecessors: patch every exit waiting for it.
        if let Some(waiting) = self.pending.remove(&entry_pc) {
            let mut still = Vec::new();
            for key in waiting {
                match self.link_target(key, entry_pc) {
                    Some(target) => {
                        patch(cache, key, target)?;
                        self.stats.patches += 1;
                        self.patched.entry(entry_pc).or_default().push(key);
                    }
                    // A poll link to a block without a poll entry stays on its cold half.
                    None => still.push(key),
                }
            }
            if !still.is_empty() {
                self.pending.insert(entry_pc, still);
            }
        }
        Ok(())
    }

    /// Unlink the block published for `pc`: every site patched into it goes back to its cold
    /// half and waits for a new translation of `pc`.
    ///
    /// The block's own exit sites stay recorded under their targets; its bytes are dead (the
    /// cache never reuses them), so a later patch of those offsets is harmless.
    pub fn remove(&mut self, cache: &Cache, pc: u64, pool: &StubPool) -> Result<(), T1Error> {
        if self.blocks.remove(&pc).is_none() {
            return Ok(());
        }
        self.polls.remove(&pc);
        if let Some(sites) = self.patched.remove(&pc) {
            for offset in &sites {
                unpatch(cache, *offset, pool.entry(pc))?;
            }
            self.pending.entry(pc).or_default().extend(sites);
        }
        self.xpage_live.remove(&pc);
        self.revoke_one(cache, pc, pool)?;
        Ok(())
    }

    /// Let cross-page edges below the page-local bound reach the block for `pc`.
    ///
    /// The dispatcher calls this once it has checked, in its current epoch, every page the
    /// block at `pc` touches: until the epoch ends ([ChainMap::revoke_cross_page]) or one of
    /// those pages goes stale ([ChainMap::revoke_cross_page_range]), any block may jump
    /// straight into it. Returns whether `pc` was not live before (and has a block).
    pub fn allow_cross_page(&mut self, cache: &Cache, pc: u64) -> Result<bool, T1Error> {
        if self.page_local_below == 0
            || pc >= self.page_local_below
            || !self.blocks.contains_key(&pc)
        {
            return Ok(false);
        }
        if !self.xpage_live.insert(pc) {
            return Ok(false);
        }
        if let Some(waiting) = self.xpage_pending.remove(&pc) {
            let mut still = Vec::new();
            let mut linked = Vec::new();
            for key in waiting {
                match self.link_target(key, pc) {
                    Some(target) => {
                        patch(cache, key, target)?;
                        self.stats.patches += 1;
                        linked.push(key);
                    }
                    None => still.push(key),
                }
            }
            if !linked.is_empty() {
                self.xpage_patched.entry(pc).or_default().extend(linked);
            }
            if !still.is_empty() {
                self.xpage_pending.insert(pc, still);
            }
        }
        Ok(true)
    }

    /// Unlink every cross-page edge below the page-local bound (the dispatcher's epoch ended:
    /// another address space, exception level or a whole-TLB invalidation). Returns the PCs
    /// that were live, so their other entry points (the indirect table) can be withdrawn too.
    pub fn revoke_cross_page(
        &mut self,
        cache: &Cache,
        pool: &StubPool,
    ) -> Result<Vec<u64>, T1Error> {
        let live: Vec<u64> = core::mem::take(&mut self.xpage_live).into_iter().collect();
        let patched = core::mem::take(&mut self.xpage_patched);
        for (pc, sites) in patched {
            for offset in &sites {
                unpatch(cache, *offset, pool.entry(pc))?;
            }
            self.xpage_pending.entry(pc).or_default().extend(sites);
        }
        Ok(live)
    }

    /// [ChainMap::revoke_cross_page] for the live targets in `[start, end)` only (a page that
    /// went stale). Returns the PCs that were live.
    pub fn revoke_cross_page_range(
        &mut self,
        cache: &Cache,
        start: u64,
        end: u64,
        pool: &StubPool,
    ) -> Result<Vec<u64>, T1Error> {
        let live: Vec<u64> = self.xpage_live.range(start..end).copied().collect();
        for pc in &live {
            self.xpage_live.remove(pc);
            self.revoke_one(cache, *pc, pool)?;
        }
        Ok(live)
    }

    /// Unpatch the cross-page sites linked into `pc` and park them as pending.
    fn revoke_one(&mut self, cache: &Cache, pc: u64, pool: &StubPool) -> Result<(), T1Error> {
        if let Some(sites) = self.xpage_patched.remove(&pc) {
            for offset in &sites {
                unpatch(cache, *offset, pool.entry(pc))?;
            }
            self.xpage_pending.entry(pc).or_default().extend(sites);
        }
        Ok(())
    }
}

/// Point the `jmp rel32` at `offset` (a cache offset of the displacement field) at `target`.
///
/// A target outside the ±2 GiB range of the instruction is left unpatched: the exit keeps its
/// cold stub, which is slower but always correct.
/// Point the `jmp rel32` at `offset` back at its cold half.
///
/// With a pool entry (`cold`) the jump goes there; without one it falls through to the inline
/// stub that follows the instruction, which is a zero displacement. Either form writes
/// `CpuState::pc` and returns the exit code to the dispatcher, and restoring it is how an exit
/// whose target block was invalidated stops reaching into the stale bytes.
fn unpatch(cache: &Cache, offset: usize, cold: Option<u32>) -> Result<(), T1Error> {
    let offset = offset & !POLL_LINK;
    let Some(target) = cold else {
        cache.patch_u32(offset, 0)?;
        return Ok(());
    };
    let site = cache.code_addr(offset)?;
    let relative = i64::from(target) - (i64::from(site) + 4);
    let relative = i32::try_from(relative)
        .map_err(|_| T1Error::CacheImage("cold-stub pool entry out of range"))?;
    cache.patch_u32(offset, relative as u32)?;
    Ok(())
}

/// `offset` may carry [POLL_LINK]; `target` is already the entry it selects.
fn patch(cache: &Cache, offset: usize, target: u32) -> Result<(), T1Error> {
    let offset = offset & !POLL_LINK;
    let site = cache.code_addr(offset)?;
    let relative = i64::from(target) - (i64::from(site) + 4);
    let Ok(relative) = i32::try_from(relative) else {
        return Ok(());
    };
    cache.patch_u32(offset, relative as u32)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::ChainMap;

    /// Below the page-local bound an edge links only inside one page, and only to a target far
    /// enough from the page end that its block cannot straddle into the next page; above it
    /// (and with the bound off) every edge links.
    #[test]
    fn page_local_links_stay_inside_one_page() {
        let off = ChainMap::default();
        assert!(off.may_link(0x1000, 0x9000));
        let map = ChainMap::page_local(1 << 55, 256);
        assert!(map.may_link(0x1000, 0x1100));
        assert!(map.may_link(0x1ef0, 0x1000));
        assert!(map.may_link(0x1000, 0x1f00));
        assert!(
            !map.may_link(0x1000, 0x1f04),
            "target could straddle into the next page"
        );
        assert!(!map.may_link(0x1ffc, 0x2000), "next page");
        assert!(!map.may_link(0x2000, 0x1ff0), "previous page");
        let high = 0xffff_8000_8000_0000u64;
        assert!(
            map.may_link(high, high + 0x10_0000),
            "kernel edges link freely"
        );
        assert!(
            !map.may_link(high, 0x1000),
            "an edge into the low half stays page-local"
        );
    }
}
