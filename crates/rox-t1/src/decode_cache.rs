//! Per-PC cache of decoded guest blocks.
//!
//! Translating one guest block needs its decoded instructions twice: once to emit the x86
//! templates, and once to summarise what the block does to the condition flags. Decoding the
//! same guest words twice used to be a large part of T1's translation time on CoreMark. This
//! cache decodes a block once per guest PC and keeps the decoded [`Inst`] list (borrowed by the
//! compiler, so a hit allocates nothing) plus the decode-dependent flag summary
//! [`BlockFlags`].
//!
//! The cache is owned by one [crate::T1] and keyed by guest PC. It deliberately holds no host
//! addresses, so a cache entry can never point into a retired code cache; it does, however,
//! share the chain map's invalidation contract:
//!
//! * [crate::T1::reset_chains] clears it. A guest that rewrites its own code (SMC is not
//!   supported) must call that, exactly as it must for translated blocks and flag summaries;
//! * handing [crate::T1] a different [rox_cache::Cache] clears it as well, so a decode cache
//!   never spans two code caches;
//! * it is per [crate::T1], so it can never cross translator instances either;
//! * [crate::T1Config::decode_cache] turns it off entirely. The kill switch does not change
//!   translation: every lookup then decodes the block again and nothing is retained.
//!
//! Entries are only inserted after a successful decode. A fetch failure is not memoised,
//! because the guest address space can change independently of the code cache.

use alloc::vec;
use alloc::vec::Vec;

use rox_a64::{Inst, Persona};
use rox_cache::Cache;
use rox_mem::Memory;

use crate::compiler::{decode_block_into, decode_block_limited};
use crate::error::T1Error;
use crate::flags::{BlockFlags, summarize};

/// One entry of the decoded-block cache: a span of the shared instruction arena plus the
/// metadata derived from it.
#[derive(Clone, Copy, Debug)]
struct DecodedBlock {
    /// First instruction in [`DecodeCache::insts`].
    start: usize,
    /// Number of instructions in the block.
    len: usize,
    /// What the block does to the condition flags, computed when it was decoded.
    flags: BlockFlags,
}

/// The result of a cache lookup.
pub(crate) enum DecodedLookup {
    /// The block is resident; its metadata is copied out and `index` names the instruction
    /// list for [`DecodeCache::insts_at`].
    Cached {
        /// The block's flag summary.
        flags: BlockFlags,
        /// Index of the resident block in the cache.
        index: usize,
    },
    /// The cache is disabled, so the freshly decoded list is handed to the caller. Nothing is
    /// retained.
    Owned(Vec<Inst>, BlockFlags),
}

impl DecodedLookup {
    /// The block's flag summary.
    pub(crate) fn flags(&self) -> BlockFlags {
        match self {
            DecodedLookup::Cached { flags, .. } | DecodedLookup::Owned(_, flags) => *flags,
        }
    }
}

/// Counters for the decoded-block cache.
///
/// `hits` and `misses` count every lookup (translation and flag-summary queries alike), while
/// `entries` is the number of blocks currently held. [crate::T1::reset_chains] clears all three,
/// and a cache rebinding drops the entries (the counters keep accumulating).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct DecodeCacheStats {
    /// Lookups served from the cache.
    pub hits: u64,
    /// Lookups that had to decode the block (or that ran with the cache disabled).
    pub misses: u64,
    /// Blocks currently held.
    pub entries: u64,
}

/// The per-PC decoded-block cache behind [crate::T1::compile].
#[derive(Debug)]
pub(crate) struct DecodeCache {
    /// Whether lookups may store and reuse entries ([crate::T1Config::decode_cache]).
    enabled: bool,
    /// Instruction limit shared with translation.
    max_insns: usize,
    /// Whether a block ends just before an instruction T1 has no template for.
    split_at_unsupported: bool,
    /// Which helper-lifted instruction classes keep a block going instead of ending it.
    helpers: crate::helper::Coverage,
    /// Executable-view base of the cache this decode cache was last used with; 0 when unbound.
    cache_base: u64,
    /// Persona the entries were decoded with, if any.
    ///
    /// T1 is normally used with one persona for its whole life, but a changed persona can
    /// change decoding, so it invalidates the entries rather than silently mixing them.
    persona: Option<Persona>,
    /// Guest PC to an index in `entries`.
    ///
    /// A flat open-addressing table is used instead of a tree because translation performs one
    /// lookup per guest block and one per flag-summary query; at this size the tree's pointer
    /// chasing and per-node allocation cost more than the decode it saves.
    blocks: PcMap,
    /// Decoded block spans, indexed by `blocks`.
    entries: Vec<DecodedBlock>,
    /// One contiguous arena holding every cached block's instructions.
    ///
    /// Blocks are decoded straight into it, so a cache-on translation allocates no per-block
    /// instruction buffer and the compiler walks memory in address order.
    insts: Vec<Inst>,
    /// Lookups served from `blocks`.
    hits: u64,
    /// Lookups that decoded the block.
    misses: u64,
    /// Mid-block conditional branches a block may continue past ([crate::T1Config::superblocks]).
    side_exits: usize,
}

/// Instructions the arena holds before it first grows; see [`DecodeCache::new`].
const INITIAL_INSTS: usize = 8192;
/// Blocks the entry table holds before it first grows.
const INITIAL_BLOCKS: usize = 1024;

impl DecodeCache {
    /// An empty cache. `enabled == false` makes every lookup decode afresh (the kill switch).
    pub(crate) fn new(
        enabled: bool,
        max_insns: usize,
        split_at_unsupported: bool,
        helpers: crate::helper::Coverage,
    ) -> DecodeCache {
        DecodeCache {
            enabled,
            max_insns,
            split_at_unsupported,
            helpers,
            cache_base: 0,
            persona: None,
            blocks: PcMap::new(),
            entries: if enabled {
                Vec::with_capacity(INITIAL_BLOCKS)
            } else {
                Vec::new()
            },
            // Sized for a typical program start (a few thousand instructions) up front: the
            // allocation is large enough to come from fresh lazily mapped pages, so only the
            // part in use is ever touched, where growing from a small arena copied it at every
            // doubling while the startup code was being translated.
            insts: if enabled {
                Vec::with_capacity(INITIAL_INSTS)
            } else {
                Vec::new()
            },
            hits: 0,
            misses: 0,
            side_exits: 0,
        }
    }

    /// Let a block continue past up to `count` forward conditional branches.
    pub(crate) fn set_side_exits(&mut self, count: usize) {
        self.side_exits = count;
    }

    /// Forget every entry but keep the counters, for a guest-code invalidation.
    ///
    /// A decoded block describes guest instruction words, so a write to those words makes every
    /// entry suspect; the entries live in one arena, so dropping all of them is both simpler and
    /// cheaper than compacting. The counters stay cumulative because they measure how much
    /// decoding the cache saved, not what is resident.
    pub(crate) fn invalidate_all(&mut self) {
        self.clear_entries();
    }

    /// Forget every block and reset the counters, as [crate::T1::reset_chains] requires.
    pub(crate) fn reset(&mut self) {
        self.clear_entries();
        self.cache_base = 0;
        self.persona = None;
        self.hits = 0;
        self.misses = 0;
    }

    /// Bind to `cache`, dropping every entry when it is a different code cache.
    ///
    /// Entries hold no host addresses, but invalidating here keeps the decode cache on the same
    /// contract as the chain map and the indirect dispatch table: a new cache means the caller
    /// retired the old code and may have changed the guest words.
    pub(crate) fn bind(&mut self, cache: &Cache) -> bool {
        if !self.enabled || self.cache_base == cache.rx_addr() {
            return false;
        }
        let dropped = !self.entries.is_empty();
        self.clear_entries();
        self.cache_base = cache.rx_addr();
        dropped
    }

    /// Decode the block at `pc`, or return the cached decoding of it.
    ///
    /// A miss calls [`decode_block_limited`] exactly once and computes [`summarize`] from that
    /// same list, so the flag analysis never has to decode the words again. With the cache
    /// disabled the block is decoded and summarised per call and nothing is stored.
    pub(crate) fn lookup<M: Memory>(
        &mut self,
        mem: &M,
        pc: u64,
        persona: Persona,
    ) -> Result<DecodedLookup, T1Error> {
        if !self.enabled {
            self.misses += 1;
            let insts = decode_block_limited(
                mem,
                pc,
                self.max_insns,
                &persona,
                self.split_at_unsupported,
                self.helpers,
                self.side_exits,
            )?;
            let flags = summarize(&insts);
            return Ok(DecodedLookup::Owned(insts, flags));
        }
        self.bind_persona(persona);
        if let Some(index) = self.blocks.get(pc) {
            self.hits += 1;
            return Ok(DecodedLookup::Cached {
                flags: self.entries[index].flags,
                index,
            });
        }
        self.misses += 1;
        let start = self.insts.len();
        decode_block_into(
            mem,
            pc,
            self.max_insns,
            &persona,
            &mut self.insts,
            self.split_at_unsupported,
            self.helpers,
            self.side_exits,
        )?;
        let len = self.insts.len() - start;
        let flags = summarize(&self.insts[start..start + len]);
        let index = self.entries.len();
        self.blocks.insert(pc, index);
        self.entries.push(DecodedBlock { start, len, flags });
        Ok(DecodedLookup::Cached { flags, index })
    }

    /// The decoded instruction list of the resident block at `index`.
    pub(crate) fn insts_at(&self, index: usize) -> &[Inst] {
        let block = self.entries[index];
        &self.insts[block.start..block.start + block.len]
    }

    /// Drop every entry when the decoder persona changed.
    fn bind_persona(&mut self, persona: Persona) {
        if self.persona == Some(persona) {
            return;
        }
        self.clear_entries();
        self.persona = Some(persona);
    }

    /// Release every decoded block and index slot.
    fn clear_entries(&mut self) {
        self.blocks.clear();
        if self.entries.is_empty() && self.insts.is_empty() {
            // Nothing cached (the first bind to a code cache): keep the startup-sized arena.
            return;
        }
        self.entries = if self.enabled {
            Vec::with_capacity(INITIAL_BLOCKS)
        } else {
            Vec::new()
        };
        self.insts = if self.enabled {
            Vec::with_capacity(INITIAL_INSTS)
        } else {
            Vec::new()
        };
    }

    /// The current counters.
    pub(crate) fn stats(&self) -> DecodeCacheStats {
        DecodeCacheStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.entries.len() as u64,
        }
    }
}

/// The PC-to-entry index of the decode cache.
///
/// Power-of-two open addressing with linear probing. Slots hold the full 64-bit PC, so a hash
/// collision can never hand out the wrong block; the table grows at 75% load. It stores only a
/// PC and an index per slot, while the decoded blocks themselves live in one contiguous
/// [`Vec`].
#[derive(Debug)]
struct PcMap {
    slots: Vec<Slot>,
    len: usize,
}

/// One slot of [`PcMap`].
#[derive(Clone, Copy, Default, Debug)]
struct Slot {
    /// The guest PC, valid when `used` is set.
    tag: u64,
    /// Index into the cache's `entries`.
    index: usize,
    /// Whether this slot has ever been filled.
    used: bool,
}

impl PcMap {
    /// An empty map with no allocation.
    fn new() -> PcMap {
        PcMap {
            slots: Vec::new(),
            len: 0,
        }
    }

    /// The slot a PC probes first.
    fn home(pc: u64, mask: usize) -> usize {
        // A 64-bit multiplicative mix; the high bits spread nearby PCs across the mask better
        // than the low bits do.
        ((pc >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask
    }

    /// The entry index for `pc`, if present.
    fn get(&self, pc: u64) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut index = Self::home(pc, mask);
        loop {
            let slot = self.slots[index];
            if !slot.used {
                return None;
            }
            if slot.tag == pc {
                return Some(slot.index);
            }
            index = (index + 1) & mask;
        }
    }

    /// Insert `pc -> entry`; the caller guarantees the PC is not already present.
    fn insert(&mut self, pc: u64, entry: usize) {
        if self.slots.is_empty() {
            self.slots = vec![Slot::default(); 256];
        } else if (self.len + 1) * 4 >= self.slots.len() * 3 {
            self.grow();
        }
        self.insert_into_current(pc, entry);
    }

    /// Drop every mapping, releasing the slot array.
    fn clear(&mut self) {
        self.slots = Vec::new();
        self.len = 0;
    }

    /// Double the table and reinsert every live slot.
    fn grow(&mut self) {
        let old = core::mem::take(&mut self.slots);
        self.slots = vec![Slot::default(); old.len() * 2];
        self.len = 0;
        for slot in old {
            if slot.used {
                self.insert_into_current(slot.tag, slot.index);
            }
        }
    }

    /// Probe for an empty slot and store there; the load factor keeps a probe terminating.
    fn insert_into_current(&mut self, pc: u64, entry: usize) {
        let mask = self.slots.len() - 1;
        let mut index = Self::home(pc, mask);
        loop {
            if !self.slots[index].used {
                self.slots[index] = Slot {
                    tag: pc,
                    index: entry,
                    used: true,
                };
                self.len += 1;
                return;
            }
            index = (index + 1) & mask;
        }
    }
}
