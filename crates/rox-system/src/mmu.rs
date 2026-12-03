//! Stage-1 EL1 translation: 4 KiB granule page-table walks and permission checks.
//!
//! The MMU is deliberately simple and honest:
//!
//! - 4 KiB granule only, `TTBR0_EL1` and `TTBR1_EL1`, selected by `TCR_EL1.T0SZ/T1SZ`.
//! - `TCR_EL1` geometry: T0SZ/T1SZ, TG0/TG1, IPS, EPD0/EPD1; SH/ORGN/IRGN and the descriptor
//!   shareability bits are decoded and reported but do not affect a functional emulator.
//! - `MAIR_EL1` attributes are decoded into Device/Normal; Device accesses must be naturally
//!   aligned and Normal accesses are checked according to `SCTLR_EL1.A`.
//! - Page descriptors, 2 MiB/L1/L0 block descriptors, AF setting, AP read-only, XN and UXN.
//! - A per-vCPU [`Tlb`] caches 4 KiB pages, 2 MiB blocks and 1 GiB blocks in a 2-way
//!   set-associative layout. Entries are tagged by the full TTBR0/TTBR1 value (base address
//!   plus ASID), the TTBR selector and the exception level, so a context switch keeps
//!   translations that are still valid. A decoded guest [`TlbInvalidate`] drops only the
//!   matching entries (VA and/or ASID); whole-TLB forms bump a global epoch and walk-affecting
//!   local regime changes (SCTLR/TCR/MAIR/EL) clear the local cache. A hit takes no
//!   page-table lock and no store; a miss walks the tables.
//!
//! The walker only reads page tables from RAM. A table address outside RAM is a translation
//! fault, as are invalid descriptors and disabled walks. Faults carry the synthesised
//! `ESR_EL1` value for the trap layer; `FAR_EL1` is the faulting virtual address.

use crate::shared_ram::SharedRam;

/// Guest page size for the 4 KiB granule.
pub const PAGE_SIZE: u64 = 4096;
/// Mask selecting the offset within a page.
pub const PAGE_MASK: u64 = PAGE_SIZE - 1;
const PAGE_SHIFT: u32 = 12;

const DESC_TYPE_MASK: u64 = 0b11;
const DESC_BLOCK: u64 = 0b01;
const DESC_TABLE: u64 = 0b11;
const DESC_ADDR_MASK_48: u64 = 0x0000_ffff_ffff_f000;
const DESC_ADDR_MASK_52: u64 = 0x000f_ffff_ffff_f000;
const DESC_AF: u64 = 1 << 10;
const DESC_AP_RO: u64 = 1 << 7;
const DESC_AP_USER: u64 = 1 << 6;
const DESC_PXN: u64 = 1 << 53;
const DESC_UXN: u64 = 1 << 54;
const DESC_SH_SHIFT: u32 = 8;
const DESC_ATTR_SHIFT: u32 = 2;

/// `SCTLR_EL1.M`: stage-1 translation enable.
pub const SCTLR_M: u64 = 1 << 0;
/// `SCTLR_EL1.A`: alignment check enable for data accesses.
pub const SCTLR_A: u64 = 1 << 1;
/// `SCTLR_EL1.C`: data cache enable (functional no-op here).
pub const SCTLR_C: u64 = 1 << 2;

/// The translation configuration sampled from the system registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmuConfig {
    /// `SCTLR_EL1`.
    pub sctlr: u64,
    /// `TTBR0_EL1`.
    pub ttbr0: u64,
    /// `TTBR1_EL1`.
    pub ttbr1: u64,
    /// `TCR_EL1`.
    pub tcr: u64,
    /// `MAIR_EL1`.
    pub mair: u64,
}

impl Default for MmuConfig {
    fn default() -> Self {
        MmuConfig::disabled()
    }
}

impl MmuConfig {
    /// A configuration with translation disabled.
    pub const fn disabled() -> Self {
        MmuConfig {
            sctlr: 0,
            ttbr0: 0,
            ttbr1: 0,
            tcr: 0,
            mair: 0,
        }
    }

    /// Sample the configuration from the system-register values.
    pub const fn from_sysregs(sctlr: u64, ttbr0: u64, ttbr1: u64, tcr: u64, mair: u64) -> Self {
        MmuConfig {
            sctlr,
            ttbr0,
            ttbr1,
            tcr,
            mair,
        }
    }

    /// Whether stage-1 translation is enabled.
    pub const fn enabled(&self) -> bool {
        self.sctlr & SCTLR_M != 0
    }

    /// Whether alignment checking is enabled for data accesses.
    pub const fn alignment_check(&self) -> bool {
        self.sctlr & SCTLR_A != 0
    }

    /// `TCR_EL1.T0SZ`.
    pub const fn t0sz(&self) -> u32 {
        (self.tcr & 0x3f) as u32
    }

    /// `TCR_EL1.T1SZ`.
    pub const fn t1sz(&self) -> u32 {
        ((self.tcr >> 16) & 0x3f) as u32
    }

    /// `TCR_EL1.TG0` (0 means 4 KiB).
    pub const fn tg0(&self) -> u32 {
        ((self.tcr >> 14) & 0x3) as u32
    }

    /// `TCR_EL1.TG1` (2 means 4 KiB).
    pub const fn tg1(&self) -> u32 {
        ((self.tcr >> 30) & 0x3) as u32
    }

    /// `TCR_EL1.IPS` (physical address size).
    pub const fn ips(&self) -> u32 {
        ((self.tcr >> 32) & 0x7) as u32
    }

    /// `TCR_EL1.EPD0`: TTBR0 walks disabled.
    pub const fn epd0(&self) -> bool {
        self.tcr & (1 << 7) != 0
    }

    /// `TCR_EL1.EPD1`: TTBR1 walks disabled.
    pub const fn epd1(&self) -> bool {
        self.tcr & (1 << 23) != 0
    }

    /// `TCR_EL1.SH0`.
    pub const fn sh0(&self) -> u32 {
        ((self.tcr >> 12) & 0x3) as u32
    }

    /// `TCR_EL1.ORGN0`.
    pub const fn orgn0(&self) -> u32 {
        ((self.tcr >> 10) & 0x3) as u32
    }

    /// `TCR_EL1.IRGN0`.
    pub const fn irgn0(&self) -> u32 {
        ((self.tcr >> 8) & 0x3) as u32
    }

    /// `TCR_EL1.SH1`.
    pub const fn sh1(&self) -> u32 {
        ((self.tcr >> 28) & 0x3) as u32
    }

    /// `TCR_EL1.ORGN1`.
    pub const fn orgn1(&self) -> u32 {
        ((self.tcr >> 26) & 0x3) as u32
    }

    /// `TCR_EL1.IRGN1`.
    pub const fn irgn1(&self) -> u32 {
        ((self.tcr >> 24) & 0x3) as u32
    }

    const fn ips_bits(&self) -> Option<u32> {
        Some(match self.ips() {
            0 => 32,
            1 => 36,
            2 => 40,
            3 => 42,
            4 => 44,
            5 => 48,
            6 => 52,
            _ => return None,
        })
    }

    fn uses_ttbr1(&self, va: u64) -> bool {
        let t1sz = self.t1sz();
        if t1sz == 0 || t1sz >= 64 {
            return false;
        }
        let top = (1u64 << t1sz) - 1;
        (va >> (64 - t1sz)) == top
    }
}

/// Why the MMU walked/failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    /// Data read.
    Read,
    /// Data write.
    Write,
    /// Instruction fetch.
    Execute,
}

/// Memory attributes decoded from `MAIR_EL1`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryAttributes {
    /// Device memory (nGnRnE/nGnRE/nGRE/GRE).
    Device,
    /// Normal memory.
    Normal,
}

impl MemoryAttributes {
    /// Decode one `MAIR_EL1` attribute byte.
    pub const fn from_mair(attr: u8) -> Self {
        // Device encodings have the high nibble zero; Normal encodings have bit 6 or bit 7 set.
        if attr & 0xf0 == 0 {
            MemoryAttributes::Device
        } else {
            MemoryAttributes::Normal
        }
    }
}

/// A successful translation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Translation {
    /// Physical address of the first byte.
    pub pa: u64,
    /// Decoded MAIR attribute.
    pub memattr: MemoryAttributes,
    /// Whether EL1 is allowed to write.
    pub writable: bool,
    /// Whether EL1 instruction fetch is allowed.
    pub executable: bool,
    /// Whether EL0 is allowed to access (`AP[1]`).
    pub user_accessible: bool,
    /// Whether EL0 instruction fetch is allowed (UXN inverted).
    pub user_executable: bool,
    /// Descriptor shareability bits.
    pub shareable: u8,
    /// Descriptor global bit (nG inverted).
    pub global: bool,
    /// Lookup level of the leaf descriptor: 3 for a 4 KiB page (and for the identity
    /// mapping), 2 for a 2 MiB block, 1 for a 1 GiB block.
    pub level: u8,
}

impl Translation {
    pub(crate) const fn identity(va: u64) -> Self {
        Translation {
            pa: va,
            memattr: MemoryAttributes::Normal,
            writable: true,
            executable: true,
            user_accessible: true,
            user_executable: true,
            shareable: 0,
            global: true,
            level: 3,
        }
    }
}

/// Kind of translation/permission failure.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FaultKind {
    /// Invalid descriptor or a table outside RAM.
    Translation,
    /// AP/XN rejected the access.
    Permission,
    /// AF was zero (normally set by hardware, kept for completeness).
    AccessFlag,
    /// Misaligned Device/checked access.
    Alignment,
    /// VA or PA outside the configured width.
    AddressSize,
}

/// A stage-1 fault with enough information to synthesise `FAR_EL1` and `ESR_EL1`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MmuFault {
    /// Faulting virtual address (`FAR_EL1`).
    pub far: u64,
    /// Fault class.
    pub kind: FaultKind,
    /// Translation level (0..3), or 0 for alignment/address-size faults.
    pub level: u8,
    /// Whether the fault was an instruction fetch.
    pub instruction: bool,
    /// Whether a data fault was a write (sets ESR.WnR).
    pub write: bool,
}

impl MmuFault {
    /// The synthesised `ESR_EL1` value.
    ///
    /// `EC` is 0x25 for a Data Abort from the same EL and 0x21 for an Instruction Abort from
    /// the same EL. `ISS` carries the WnR bit for data aborts and the DFSC/IFSC code.
    pub const fn esr(&self) -> u32 {
        let ec: u32 = if self.instruction { 0x21 } else { 0x25 };
        let fsc: u32 = match self.kind {
            FaultKind::Translation => 0b000100 | (self.level as u32 & 3),
            FaultKind::Permission => 0b001100 | (self.level as u32 & 3),
            FaultKind::AccessFlag => 0b001000 | (self.level as u32 & 3),
            FaultKind::AddressSize => self.level as u32 & 3,
            FaultKind::Alignment => 0b100001,
        };
        let wnr: u32 = if !self.instruction && self.write {
            1 << 6
        } else {
            0
        };
        // All AArch64 instructions are 32-bit, so ESR.IL is set for both data and
        // instruction aborts. Linux's do_page_fault/do_mem_abort paths expect it.
        (ec << 26) | (1 << 25) | wnr | fsc
    }
}

/// Ways per set. The per-vCPU TLB is 2-way set-associative so two hot translations that
/// hash to the same set stay cached together instead of evicting each other (a direct-mapped
/// cache loses whichever entry is not touched on every alternation).
pub const TLB_WAYS: usize = 2;
/// Number of sets in the per-vCPU TLB.
pub const TLB_SETS: usize = 128;
/// Total entries in a per-vCPU stage-1 TLB.
pub const TLB_ENTRIES: usize = TLB_SETS * TLB_WAYS;

// Entry tag bits. A two-way set is 80 bytes: the hot way is one cache line.
const FLAG_TTBR1: u16 = 1 << 0;
const FLAG_EL0: u16 = 1 << 1;
const FLAG_TAG_MASK: u16 = FLAG_TTBR1 | FLAG_EL0;
/// The leaf is global (`nG` clear): it matches under every ASID.
const FLAG_GLOBAL: u16 = 1 << 2;

/// `TCR_EL1.A1`: the current ASID is `TTBR1_EL1`'s (Linux), not `TTBR0_EL1`'s.
const TCR_A1: u64 = 1 << 22;
/// The ASID field of a TTBR, which is also where a [TlbEntry] tag keeps the ASID.
const TAG_ASID_MASK: u64 = 0xffff_0000_0000_0000;
/// The translation-table base bits of a TTBR (BADDR, with the 52-bit extension).
const TAG_BASE_MASK: u64 = 0x0000_ffff_ffff_f03c;

/// One cached stage-1 leaf translation.
///
/// The generation doubles as the valid bit (0 means invalid), so a cleared TLB needs no
/// entry sweep. The ASID is not stored separately: it lives in the top 16 bits of the TTBR,
/// which is already part of the tag.
#[derive(Clone, Copy, Debug)]
struct TlbEntry {
    va_base: u64,
    ttbr: u64,
    /// The cached permission/attribute set; its physical address field holds the leaf base.
    translation: Translation,
    generation: u32,
    shift: u8,
    level: u8,
    flags: u16,
}

impl Default for TlbEntry {
    fn default() -> Self {
        TlbEntry {
            va_base: 0,
            ttbr: 0,
            translation: Translation::identity(0),
            generation: 0,
            shift: PAGE_SHIFT as u8,
            level: 3,
            flags: 0,
        }
    }
}

impl TlbEntry {
    /// Whether this entry translates the VA under the given TTBR and regime tag.
    #[inline(always)]
    fn matches(&self, generation: u32, va: u64, ttbr: u64, tag: u16) -> bool {
        self.generation == generation
            && (self.ttbr == ttbr
                || (self.flags & FLAG_GLOBAL != 0 && (self.ttbr ^ ttbr) & TAG_BASE_MASK == 0))
            && self.flags & FLAG_TAG_MASK == tag
            && (va ^ self.va_base) >> self.shift == 0
    }

    /// Reconstruct the translation for an address inside this entry's leaf.
    #[inline(always)]
    fn translation(&self, va: u64) -> Translation {
        let mut translation = self.translation;
        translation.pa = self.translation.pa | (va & ((1u64 << self.shift) - 1));
        translation
    }

    /// The ASID this entry was cached under (the tag's ASID field).
    const fn asid(&self) -> u16 {
        ((self.ttbr >> 48) & 0xffff) as u16
    }
}

/// A fine-grained invalidation requested by a guest `TLBI`.
///
/// Operands are decoded in [`crate::cpu`]. A record is published to the machine (see
/// [`crate::memory::SystemMemory::invalidate_va`]) so that a precise invalidation on one vCPU
/// also drops a sibling vCPU's matching entry at its next translation, while leaving the
/// sibling's other entries cached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlbInvalidate {
    /// Every stage-1 EL1&0 entry (`TLBI VMALLE1`/`TLBI VMALLE1IS`). At EL1 there is no
    /// VMID partition, so this is a whole-machine flush.
    All,
    /// The cached translation covering `va`, optionally restricted to one ASID
    /// (`TLBI VAE1`/`VAAE1`). `leaf_only` is set for the last-level `VALE1`/`VAALE1`
    /// forms, which match a 4 KiB leaf but not a cached 2 MiB/1 GiB block.
    Va {
        /// Faulting-address-style virtual address (the operand's VA[55:12] `<< 12`).
        va: u64,
        /// `Some(asid)` for the ASID-scoped forms, `None` for the all-ASID forms.
        asid: Option<u16>,
        /// Whether only a level-3 (4 KiB) entry may be dropped.
        leaf_only: bool,
    },
    /// Every entry tagged with `asid` (`TLBI ASIDE1`/`TLBI ASIDE1IS`).
    Asid {
        /// Address-space identifier from the operand's bits[63:48].
        asid: u16,
    },
    /// A `TLBI` form this model does not decode (EL2/EL3 VMID forms, range forms,
    /// reserved encodings). The executor falls back to a global flush, which is correct but
    /// conservative.
    Unsupported,
}

/// A per-vCPU stage-1 translation cache.
///
/// Entries are tagged by the selected TTBR's table base plus the current ASID (the one
/// `TCR_EL1.A1` selects, whichever TTBR the entry was walked from), the TTBR selector and the
/// exception level; a global leaf (`nG` clear) matches under every ASID, so kernel
/// translations survive a context switch. The 2-way set-associative layout tolerates the
/// two hot leaves of a loop hashing to the same set. Entries are invalidated by:
///
/// - a global translation epoch bump (machine-wide flushes: `TLBI VMALLE1`, boot, an
///   explicit [`crate::memory::SystemMemory::invalidate_translations`]),
/// - a published fine-grained `TLBI` record ([`TlbInvalidate`]), replayed by the owning
///   vCPU before its next translation,
/// - a local regime change that alters SCTLR/TCR/MAIR/EL (see `CpuMemState::set_regime`),
/// - natural set-associative eviction.
///
/// 4 KiB pages, 2 MiB blocks and 1 GiB blocks all use the same entry shape; the entry's
/// span shift reconstructs the physical address inside the cached leaf.
///
/// The owning vCPU compares one machine control word (global epoch in the high 32 bits,
/// journal sequence in the low 32) before a translation. Only when that word changed does it
/// enter the cold [`crate::memory::SystemMemory::sync_translations`] path; the hit path
/// itself performs no atomic, no lock and no store.
#[derive(Debug)]
pub struct Tlb {
    entries: [[TlbEntry; TLB_WAYS]; TLB_SETS],
    /// Preferred victim way per set (round-robin). Only written on insert.
    next: [u8; TLB_SETS],
    /// Local invalidation generation; 0 is reserved for "never inserted".
    generation: u32,
    /// Machine translation-control word this TLB is synchronised with.
    control: u64,
    /// Journal sequence number of the last fine-grained record this TLB applied.
    pending: u32,
    hits: u64,
    misses: u64,
    invalidated: u64,
}

impl Default for Tlb {
    fn default() -> Self {
        Tlb::new()
    }
}

impl Tlb {
    /// An empty TLB.
    pub fn new() -> Self {
        Tlb {
            entries: [[TlbEntry::default(); TLB_WAYS]; TLB_SETS],
            next: [0; TLB_SETS],
            generation: 1,
            control: u64::MAX,
            pending: 0,
            hits: 0,
            misses: 0,
            invalidated: 0,
        }
    }

    /// Invalidate every entry (a local regime change or a machine-wide flush).
    #[inline]
    pub fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
        }
    }

    /// Successful lookups since creation.
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Table walks since creation.
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Entries dropped by a fine-grained `TLBI` since creation.
    pub const fn invalidated(&self) -> u64 {
        self.invalidated
    }

    /// Machine translation-control word this TLB last synchronised with.
    pub const fn control(&self) -> u64 {
        self.control
    }

    /// Record the machine translation-control word this TLB is synchronised with.
    pub fn set_control(&mut self, control: u64) {
        self.control = control;
    }

    /// Sequence number of the last applied fine-grained invalidation.
    pub const fn pending(&self) -> u32 {
        self.pending
    }

    /// Record that fine-grained records up to `pending` have been applied.
    pub fn set_pending(&mut self, pending: u32) {
        self.pending = pending;
    }

    /// Discard the hit/miss counters (keeps the cached entries).
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.invalidated = 0;
    }

    #[inline(always)]
    fn index(va: u64, ttbr: u64) -> usize {
        // Fold the page number, the block-select bits and the table base, so a block entry
        // is spread over the sets its addresses hash to and two address spaces use
        // different sets for the same VA. The ASID is not part of the hash: a global
        // (kernel) leaf must be found again after a context switch, which changes the ASID
        // but not the kernel's table.
        let hash = (va >> PAGE_SHIFT) ^ (va >> 21) ^ ((ttbr & TAG_BASE_MASK) >> PAGE_SHIFT);
        (hash as usize) & (TLB_SETS - 1)
    }

    /// Look up `va`, returning the reconstructed translation and its walk level.
    ///
    /// Both ways of one set share a cache line, so a way-1 hit costs one extra compare and
    /// no additional memory reference.
    #[inline(always)]
    fn lookup(&self, va: u64, ttbr: u64, ttbr1: bool, el: u8) -> Option<(Translation, u8)> {
        let tag = (if ttbr1 { FLAG_TTBR1 } else { 0 }) | (if el == 0 { FLAG_EL0 } else { 0 });
        let ways = &self.entries[Self::index(va, ttbr)];
        let first = ways[0];
        if first.matches(self.generation, va, ttbr, tag) {
            return Some((first.translation(va), first.level));
        }
        let second = ways[1];
        if second.matches(self.generation, va, ttbr, tag) {
            return Some((second.translation(va), second.level));
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        va: u64,
        ttbr: u64,
        ttbr1: bool,
        el: u8,
        translation: Translation,
        level: u8,
        shift: u32,
    ) {
        let set = Self::index(va, ttbr);
        // Prefer a dead way; otherwise alternate the victim. Hits never touch this cursor.
        let way = if self.entries[set][0].generation != self.generation {
            0
        } else if self.entries[set][1].generation != self.generation {
            1
        } else {
            usize::from(self.next[set] & 1)
        };
        let mut flags = 0u16;
        if ttbr1 {
            flags |= FLAG_TTBR1;
        }
        if el == 0 {
            flags |= FLAG_EL0;
        }
        if translation.global {
            flags |= FLAG_GLOBAL;
        }
        let mask = (1u64 << shift) - 1;
        let mut cached = translation;
        cached.pa = translation.pa & !mask;
        self.entries[set][way] = TlbEntry {
            va_base: va & !mask,
            ttbr,
            translation: cached,
            generation: self.generation,
            shift: shift as u8,
            level,
            flags,
        };
        self.next[set] = (way as u8) ^ 1;
    }

    /// Drop cached entries covering `va`, optionally restricted to one ASID or to a 4 KiB
    /// leaf. Returns the number of entries dropped.
    pub fn invalidate_va(&mut self, va: u64, asid: Option<u16>, leaf_only: bool) -> usize {
        let mut dropped = 0;
        for set in 0..TLB_SETS {
            for way in 0..TLB_WAYS {
                let entry = &mut self.entries[set][way];
                if entry.generation != self.generation {
                    continue;
                }
                // A global leaf matches every ASID, so an ASID-scoped form drops it too.
                if let Some(asid) = asid
                    && entry.asid() != asid
                    && entry.flags & FLAG_GLOBAL == 0
                {
                    continue;
                }
                if leaf_only && entry.shift != PAGE_SHIFT as u8 {
                    continue;
                }
                if (va ^ entry.va_base) >> entry.shift != 0 {
                    continue;
                }
                entry.generation = 0;
                dropped += 1;
            }
        }
        self.invalidated += dropped as u64;
        dropped
    }

    /// Drop every cached entry tagged with `asid`. Returns the number of entries dropped.
    pub fn invalidate_asid(&mut self, asid: u16) -> usize {
        let mut dropped = 0;
        for set in 0..TLB_SETS {
            for way in 0..TLB_WAYS {
                let entry = &mut self.entries[set][way];
                // Global leaves are not ASID-tagged: `TLBI ASIDE1` leaves them alone.
                if entry.generation != self.generation
                    || entry.asid() != asid
                    || entry.flags & FLAG_GLOBAL != 0
                {
                    continue;
                }
                entry.generation = 0;
                dropped += 1;
            }
        }
        self.invalidated += dropped as u64;
        dropped
    }

    /// Drop entries for `asid` that were cached under a different TTBR (an ASID reused for a
    /// new address space, for example after a rollover). Entries for the new `ttbr` survive.
    /// Returns the number of entries dropped.
    pub fn invalidate_asid_reuse(&mut self, asid: u16, ttbr: u64) -> usize {
        let mut dropped = 0;
        for set in 0..TLB_SETS {
            for way in 0..TLB_WAYS {
                let entry = &mut self.entries[set][way];
                if entry.generation != self.generation
                    || entry.asid() != asid
                    || entry.flags & FLAG_GLOBAL != 0
                    || (entry.ttbr ^ ttbr) & TAG_BASE_MASK == 0
                {
                    continue;
                }
                entry.generation = 0;
                dropped += 1;
            }
        }
        self.invalidated += dropped as u64;
        dropped
    }

    /// Number of live entries (testing and diagnostics).
    pub fn live_entries(&self) -> usize {
        self.entries
            .iter()
            .flatten()
            .filter(|entry| entry.generation == self.generation)
            .count()
    }
}

/// Stage-1 MMU state: a configuration and a page-table walker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Mmu {
    config: MmuConfig,
    el: u8,
}

impl Mmu {
    /// An MMU with translation disabled.
    pub const fn new() -> Self {
        Mmu {
            config: MmuConfig::disabled(),
            el: 1,
        }
    }

    /// Select the exception level used for permission checks (0 = EL0, 1 = EL1).
    pub fn set_el(&mut self, el: u8) {
        self.el = el;
    }

    /// Exception level used for permission checks.
    pub const fn el(&self) -> u8 {
        self.el
    }

    /// Install a translation configuration.
    pub fn configure(&mut self, config: MmuConfig) {
        self.config = config;
    }

    /// Current configuration.
    pub const fn config(&self) -> MmuConfig {
        self.config
    }

    /// Whether translation is enabled.
    pub const fn enabled(&self) -> bool {
        self.config.enabled()
    }

    /// Translate va for one access of size bytes.
    ///
    /// With translation disabled this is the identity mapping. With translation enabled it
    /// walks the stage-1 tables in ram; AF=0 descriptors are updated in place. This is the
    /// uncached entry point used by the machine-level API and by tests.
    pub fn translate(
        &self,
        ram: &SharedRam,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<Translation, MmuFault> {
        self.translate_level(ram, va, access, size)
            .map(|(translation, _)| translation)
    }

    /// Translate through a per-vCPU TLB, walking the tables only on a miss.
    ///
    /// The caller has already synchronised the TLB with the machine control word (see
    /// CpuMemState::translate), so the hit path is a plain lookup: no atomic, no lock and
    /// no store. A cached entry is re-checked for permissions and alignment, because the same
    /// VA may be accessed read-only and then written.
    #[inline]
    pub fn translate_cached(
        &self,
        ram: &SharedRam,
        tlb: &mut Tlb,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<Translation, MmuFault> {
        if !self.config.enabled() {
            return Ok(Translation::identity(va));
        }
        self.translate_enabled(ram, tlb, va, access, size)
    }

    /// Translation for a caller that already tested whether translation is enabled.
    #[inline]
    pub(crate) fn translate_enabled(
        &self,
        ram: &SharedRam,
        tlb: &mut Tlb,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<Translation, MmuFault> {
        let use_ttbr1 = self.config.uses_ttbr1(va);
        let ttbr = if use_ttbr1 {
            self.config.ttbr1
        } else {
            self.config.ttbr0
        };
        // The entry tag: the selected table's base plus the current ASID, which TCR_EL1.A1
        // takes from either TTBR. Linux keeps it in TTBR1 (A1 = 1), so tagging a TTBR0 entry
        // with TTBR0's own (zero) ASID field would hide it from `TLBI ASIDE1`/`VAE1`.
        let asid_source = if self.config.tcr & TCR_A1 != 0 {
            self.config.ttbr1
        } else {
            self.config.ttbr0
        };
        let ttbr = (ttbr & TAG_BASE_MASK) | (asid_source & TAG_ASID_MASK);
        if let Some((translation, level)) = tlb.lookup(va, ttbr, use_ttbr1, self.el) {
            tlb.hits += 1;
            self.check_translation(translation, level, va, access, size)?;
            return Ok(translation);
        }
        self.translate_cached_miss(ram, tlb, va, access, size, ttbr, use_ttbr1)
    }

    /// Walk the tables and fill the TLB. Kept out of line and cold so the hit path stays
    /// small and branch-predictable.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn translate_cached_miss(
        &self,
        ram: &SharedRam,
        tlb: &mut Tlb,
        va: u64,
        access: Access,
        size: u64,
        ttbr: u64,
        use_ttbr1: bool,
    ) -> Result<Translation, MmuFault> {
        tlb.misses += 1;
        let (translation, level) = self.translate_level(ram, va, access, size)?;
        let shift = match level {
            1 => 30,
            2 => 21,
            _ => PAGE_SHIFT,
        };
        tlb.insert(va, ttbr, use_ttbr1, self.el, translation, level, shift);
        Ok(translation)
    }

    fn translate_level(
        &self,
        ram: &SharedRam,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<(Translation, u8), MmuFault> {
        if !self.config.enabled() {
            return Ok((Translation::identity(va), 3));
        }
        let use_ttbr1 = self.config.uses_ttbr1(va);
        let (ttbr, tsz, epd) = if use_ttbr1 {
            (self.config.ttbr1, self.config.t1sz(), self.config.epd1())
        } else {
            (self.config.ttbr0, self.config.t0sz(), self.config.epd0())
        };
        let level0 = |kind| fault(va, kind, 0, access);
        if epd {
            return Err(level0(FaultKind::Translation));
        }
        let tg = if use_ttbr1 {
            self.config.tg1()
        } else {
            self.config.tg0()
        };
        let tg_ok = if use_ttbr1 { tg == 2 } else { tg == 0 };
        if !tg_ok {
            return Err(level0(FaultKind::Translation));
        }
        let max_pa_bits = self
            .config
            .ips_bits()
            .ok_or_else(|| level0(FaultKind::AddressSize))?;
        let addr_mask = if max_pa_bits > 48 {
            DESC_ADDR_MASK_52
        } else {
            DESC_ADDR_MASK_48
        };
        let (start_level, va_bits) = match translate_geometry(tsz) {
            Some(geometry) => geometry,
            None => return Err(level0(FaultKind::AddressSize)),
        };
        // Canonical address check for the selected TTBR. arm64 uses a split regime:
        // TTBR0 covers addresses whose top va_bits are zero, TTBR1 addresses whose top va_bits
        // are all ones. Bit va_bits-1 belongs to the 48-bit VA (Linux PAGE_OFFSET is
        // 0xffff0000_00000000), so it is *not* part of the sign check.
        let top = !((1u64 << va_bits) - 1);
        if use_ttbr1 {
            if va & top != top {
                return Err(level0(FaultKind::AddressSize));
            }
        } else if va & top != 0 {
            return Err(level0(FaultKind::AddressSize));
        }

        let mut table = ttbr & addr_mask;
        let mut level = start_level;
        loop {
            let shift = PAGE_SHIFT + 9 * (3 - level as u32);
            let index = (va >> shift) & 0x1ff;
            let desc_addr = table + index * 8;
            let desc = read_desc(ram, desc_addr)
                .map_err(|()| fault(va, FaultKind::Translation, level, access))?;
            let kind = desc & DESC_TYPE_MASK;
            if kind == 0 || kind == 0b10 {
                return Err(fault(va, FaultKind::Translation, level, access));
            }
            if level < 3 && kind == DESC_TABLE {
                table = desc & addr_mask;
                level += 1;
                continue;
            }
            if level < 3 && kind == DESC_BLOCK {
                let base = desc & addr_mask & !((1u64 << shift) - 1);
                let pa = base | (va & ((1u64 << shift) - 1));
                return self.finish_leaf(
                    ram,
                    desc_addr,
                    desc,
                    pa,
                    va,
                    access,
                    size,
                    level,
                    max_pa_bits,
                );
            }
            if level == 3 && kind == DESC_TABLE {
                let pa = (desc & addr_mask) | (va & PAGE_MASK);
                return self.finish_leaf(
                    ram,
                    desc_addr,
                    desc,
                    pa,
                    va,
                    access,
                    size,
                    level,
                    max_pa_bits,
                );
            }
            return Err(fault(va, FaultKind::Translation, level, access));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_leaf(
        &self,
        ram: &SharedRam,
        desc_addr: u64,
        mut desc: u64,
        pa: u64,
        va: u64,
        access: Access,
        size: u64,
        level: u8,
        max_pa_bits: u32,
    ) -> Result<(Translation, u8), MmuFault> {
        if pa >> max_pa_bits != 0 {
            return Err(fault(va, FaultKind::AddressSize, level, access));
        }
        if desc & DESC_AF == 0 {
            // Hardware AF update for stage 1.
            desc |= DESC_AF;
            write_desc(ram, desc_addr, desc)
                .map_err(|()| fault(va, FaultKind::Translation, level, access))?;
        }

        let attr_index = ((desc >> DESC_ATTR_SHIFT) & 0x7) as u32;
        let attr_byte = ((self.config.mair >> (attr_index * 8)) & 0xff) as u8;
        let memattr = MemoryAttributes::from_mair(attr_byte);
        let translation = Translation {
            pa,
            memattr,
            writable: desc & DESC_AP_RO == 0,
            executable: desc & DESC_PXN == 0,
            user_accessible: desc & DESC_AP_USER != 0,
            user_executable: desc & DESC_UXN == 0,
            shareable: ((desc >> DESC_SH_SHIFT) & 0x3) as u8,
            global: desc & (1 << 11) == 0,
            level,
        };
        self.check_translation(translation, level, va, access, size)?;
        Ok((translation, level))
    }

    /// Re-check permissions and alignment for a cached or freshly walked leaf.
    fn check_translation(
        &self,
        translation: Translation,
        level: u8,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<(), MmuFault> {
        if self.el == 0 {
            if !translation.user_accessible {
                return Err(fault(va, FaultKind::Permission, level, access));
            }
            if access == Access::Write && !translation.writable {
                return Err(fault(va, FaultKind::Permission, level, access));
            }
            if access == Access::Execute && !translation.user_executable {
                return Err(fault(va, FaultKind::Permission, level, access));
            }
        } else {
            if access == Access::Write && !translation.writable {
                return Err(fault(va, FaultKind::Permission, level, access));
            }
            if access == Access::Execute && !translation.executable {
                return Err(fault(va, FaultKind::Permission, level, access));
            }
        }
        if access == Access::Execute {
            if va & 3 != 0 {
                return Err(fault(va, FaultKind::Alignment, level, access));
            }
        } else if size > 1
            && va & (size - 1) != 0
            && size.is_power_of_two()
            && (self.config.alignment_check() || translation.memattr == MemoryAttributes::Device)
        {
            return Err(fault(va, FaultKind::Alignment, level, access));
        }
        Ok(())
    }
}

fn translate_geometry(tsz: u32) -> Option<(u8, u32)> {
    if !(16..=48).contains(&tsz) {
        return None;
    }
    let va_bits = 64 - tsz;
    let start_level = if tsz <= 24 {
        0
    } else if tsz <= 33 {
        1
    } else if tsz <= 42 {
        2
    } else {
        3
    };
    Some((start_level, va_bits))
}

fn fault(va: u64, kind: FaultKind, level: u8, access: Access) -> MmuFault {
    MmuFault {
        far: va,
        kind,
        level,
        instruction: access == Access::Execute,
        write: access == Access::Write,
    }
}

fn read_desc(ram: &SharedRam, addr: u64) -> Result<u64, ()> {
    let mut bytes = [0u8; 8];
    if ram.read(addr, &mut bytes).is_err() {
        // Firmware boot-time tables can live in flash (EDK2 ArmVirtQemu's early ID map).
        ram.read_flash(addr, &mut bytes).ok_or(())?;
    }
    Ok(u64::from_le_bytes(bytes))
}

fn write_desc(ram: &SharedRam, addr: u64, value: u64) -> Result<(), ()> {
    ram.write(addr, &value.to_le_bytes()).map_err(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAM_BASE: u64 = 0x4000_0000;
    const L0: u64 = RAM_BASE + 0x1_0000;
    const L1: u64 = RAM_BASE + 0x1_1000;
    const L2: u64 = RAM_BASE + 0x1_2000;
    const L3: u64 = RAM_BASE + 0x1_3000;
    const DATA: u64 = RAM_BASE + 0x2_0000;

    const MAP_RWX: u64 = 0x1000;
    const MAP_RO: u64 = 0x2000;
    const MAP_XN: u64 = 0x3000;
    const MAP_NONE: u64 = 0x4000;
    const MAP_NO_AF: u64 = 0x5000;
    const MAP_UXN: u64 = 0x6000;
    const DATA_RWX: u64 = DATA;
    const DATA_RO: u64 = DATA + 0x1000;
    const DATA_XN: u64 = DATA + 0x2000;
    const DATA_NO_AF: u64 = DATA + 0x3000;
    const DATA_UXN: u64 = DATA + 0x4000;

    fn put(ram: &SharedRam, addr: u64, value: u64) {
        ram.write(addr, &value.to_le_bytes()).unwrap();
    }

    fn page(pa: u64, flags: u64) -> u64 {
        (pa & DESC_ADDR_MASK_48) | flags | DESC_TABLE
    }

    fn test_tables(ram: &SharedRam) {
        // Root -> L1 -> L2 -> L3, mapping the low 2 MiB of VA space.
        put(ram, L0, L1 | DESC_TABLE);
        put(ram, L1, L2 | DESC_TABLE);
        put(ram, L2, L3 | DESC_TABLE);
        put(ram, L3 + MAP_RWX / 0x1000 * 8, page(DATA_RWX, DESC_AF));
        put(
            ram,
            L3 + MAP_RO / 0x1000 * 8,
            page(DATA_RO, DESC_AF | DESC_AP_RO),
        );
        put(
            ram,
            L3 + MAP_XN / 0x1000 * 8,
            page(DATA_XN, DESC_AF | DESC_PXN),
        );
        put(ram, L3 + MAP_NONE / 0x1000 * 8, 0);
        put(ram, L3 + MAP_NO_AF / 0x1000 * 8, page(DATA_NO_AF, 0));
        put(
            ram,
            L3 + MAP_UXN / 0x1000 * 8,
            page(DATA_UXN, DESC_AF | DESC_UXN),
        );
        // Contents used by read tests.
        put(ram, DATA_RWX, 0x1122_3344_5566_7788);
        put(ram, DATA_XN, 0xaabb_ccdd_eeff_0011);
    }

    fn config(ttbr0: u64, sctlr: u64, mair: u64) -> MmuConfig {
        let tcr = 16 | ((5u64) << 32);
        MmuConfig::from_sysregs(sctlr, ttbr0, 0, tcr, mair)
    }

    fn make_mmu(ttbr0: u64, sctlr: u64, mair: u64) -> Mmu {
        let mut mmu = Mmu::new();
        mmu.configure(config(ttbr0, sctlr, mair));
        mmu
    }

    #[test]
    fn walks_pages_and_sets_access_flag() {
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        test_tables(&ram);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);

        let read = mmu.translate(&ram, MAP_RWX, Access::Read, 8).unwrap();
        assert_eq!(read.pa, DATA_RWX);
        assert_eq!(read.memattr, MemoryAttributes::Normal);
        assert!(read.writable && read.executable);

        let write = mmu.translate(&ram, MAP_RWX, Access::Write, 8).unwrap();
        assert_eq!(write.pa, DATA_RWX);

        // AF was set in the descriptor in place.
        let before = read_desc(&ram, L3 + MAP_NO_AF / 0x1000 * 8).unwrap();
        assert_eq!(before & DESC_AF, 0);
        let translated = mmu.translate(&ram, MAP_NO_AF, Access::Read, 4).unwrap();
        assert_eq!(translated.pa, DATA_NO_AF);
        let after = read_desc(&ram, L3 + MAP_NO_AF / 0x1000 * 8).unwrap();
        assert_ne!(after & DESC_AF, 0);
    }

    #[test]
    fn enforces_el1_read_write_and_execute_permissions() {
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        test_tables(&ram);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);

        assert!(mmu.translate(&ram, MAP_RO, Access::Read, 8).is_ok());
        let fault = mmu.translate(&ram, MAP_RO, Access::Write, 8).unwrap_err();
        assert_eq!(fault.kind, FaultKind::Permission);
        assert_eq!(fault.level, 3);
        assert_eq!(fault.esr() & 0x3f, 0x0f);
        assert_ne!(fault.esr() & (1 << 6), 0, "WnR");

        assert!(mmu.translate(&ram, MAP_XN, Access::Read, 8).is_ok());
        let fault = mmu.translate(&ram, MAP_XN, Access::Execute, 4).unwrap_err();
        assert_eq!(fault.kind, FaultKind::Permission);
        assert_eq!(fault.esr() >> 26, 0x21);
    }

    #[test]
    fn el1_execute_honours_pxn_not_uxn() {
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        test_tables(&ram);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);
        let tr = mmu.translate(&ram, MAP_UXN, Access::Execute, 4).unwrap();
        assert!(tr.executable, "UXN alone must not block EL1 execution");
        assert!(!tr.user_executable, "UXN still blocks EL0 execution");
        let fault = mmu.translate(&ram, MAP_XN, Access::Execute, 4).unwrap_err();
        assert_eq!(fault.kind, FaultKind::Permission);
    }

    #[test]
    fn unmapped_descriptor_and_unaligned_address_fault() {
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        test_tables(&ram);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);

        let fault = mmu.translate(&ram, MAP_NONE, Access::Read, 8).unwrap_err();
        assert_eq!(fault.kind, FaultKind::Translation);
        assert_eq!(fault.level, 3);
        assert_eq!(fault.esr() & 0x3f, 0x07);

        // TTBR0=0 / no table: walk from address zero fails as a translation fault.
        let no_table = SharedRam::new(RAM_BASE, 0x4_0000);
        let mmu = make_mmu(0, SCTLR_M, 0xff);
        let fault = mmu
            .translate(&no_table, MAP_RWX, Access::Read, 4)
            .unwrap_err();
        assert_eq!(fault.kind, FaultKind::Translation);

        // SCTLR.A makes an unaligned Normal access an alignment fault.
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        test_tables(&ram);
        let mmu = make_mmu(L0, SCTLR_M | SCTLR_A, 0xff);
        let fault = mmu
            .translate(&ram, MAP_RWX + 1, Access::Read, 2)
            .unwrap_err();
        assert_eq!(fault.kind, FaultKind::Alignment);
        assert_eq!(fault.esr() & 0x3f, 0x21);
        // Without A, unaligned Normal accesses are allowed.
        let mmu = make_mmu(L0, SCTLR_M, 0xff);
        assert!(mmu.translate(&ram, MAP_RWX + 1, Access::Read, 2).is_ok());

        // Device memory is always alignment checked.
        let mmu = make_mmu(L0, SCTLR_M, 0x00);
        let fault = mmu
            .translate(&ram, MAP_RWX + 1, Access::Read, 2)
            .unwrap_err();
        assert_eq!(fault.kind, FaultKind::Alignment);
    }

    #[test]
    fn ttbr1_high_addresses_use_t1sz_and_tg1() {
        const L0_HI: u64 = RAM_BASE + 0x1_4000;
        const L1_HI: u64 = RAM_BASE + 0x1_5000;
        const L2_HI: u64 = RAM_BASE + 0x1_6000;
        const L3_HI: u64 = RAM_BASE + 0x1_7000;
        const DATA_HI: u64 = DATA + 0x4000;
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        put(&ram, L1_HI, L2_HI | DESC_TABLE);
        put(&ram, L2_HI, L3_HI | DESC_TABLE);
        put(&ram, L3_HI + 8, page(DATA_HI, DESC_AF));
        put(&ram, DATA_HI, 0xfeed_face_dead_beef);

        let tcr = 16 | (16u64 << 16) | (2u64 << 30) | (5u64 << 32);
        put(&ram, L0_HI, L1_HI | DESC_TABLE);
        let mmu = {
            let mut m = Mmu::new();
            m.configure(MmuConfig::from_sysregs(SCTLR_M, 0, L0_HI, tcr, 0xff));
            m
        };
        let va = 0xffff_0000_0000_1000;
        let tr = mmu.translate(&ram, va, Access::Read, 8).unwrap();
        assert_eq!(tr.pa, DATA_HI);
    }

    #[test]
    fn l2_block_descriptor_maps_two_mib() {
        const BLOCK: u64 = RAM_BASE + 0x20_0000;
        let ram = SharedRam::new(RAM_BASE, 0x40_0000);
        put(&ram, L0, L1 | DESC_TABLE);
        put(&ram, L1, L2 | DESC_TABLE);
        put(&ram, L2, (BLOCK & DESC_ADDR_MASK_48) | DESC_AF | DESC_BLOCK);
        put(&ram, BLOCK + 0x1234, 0xdead_beef_1234_5678);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);
        let tr = mmu.translate(&ram, 0x1234, Access::Read, 8).unwrap();
        assert_eq!(tr.pa, BLOCK + 0x1234);
        assert!(tr.writable && tr.executable);
    }

    #[test]
    fn ttbr1_accepts_linear_map_addresses() {
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        put(&ram, L0, L1 | DESC_TABLE);
        put(&ram, L1, L2 | DESC_TABLE);
        put(&ram, L2, L3 | DESC_TABLE);
        put(&ram, L3 + 8, page(DATA, DESC_AF));
        let tcr = 16 | (16u64 << 16) | (2u64 << 30) | (5u64 << 32);
        let mut mmu = Mmu::new();
        mmu.configure(MmuConfig::from_sysregs(SCTLR_M, 0, L0, tcr, 0xff));
        // 0xffff0000_0000_1000 is PAGE_OFFSET + 4 KiB, a valid TTBR1 linear-map VA.
        assert!(
            mmu.translate(&ram, 0xffff_0000_0000_1000, Access::Read, 4)
                .is_ok()
        );
        // A TTBR0 address with a nonzero top word is outside the 48-bit VA.
        let fault = mmu
            .translate(&ram, 0x0001_0000_0000_0000, Access::Read, 4)
            .unwrap_err();
        assert_eq!(fault.kind, FaultKind::AddressSize);
    }

    #[test]
    fn translation_disabled_is_identity() {
        let ram = SharedRam::new(RAM_BASE, 0x1000);
        let mmu = Mmu::new();
        let tr = mmu.translate(&ram, 0x1234, Access::Read, 4).unwrap();
        assert_eq!(tr.pa, 0x1234);
    }

    #[test]
    fn tlb_caches_4k_2m_and_1g_leaves() {
        const L0_B: u64 = RAM_BASE + 0x1_8000;
        const L1_B: u64 = RAM_BASE + 0x1_9000;
        const L2_2M: u64 = RAM_BASE + 0x1_a000;
        const L2_4K: u64 = RAM_BASE + 0x1_b000;
        const L3_4K: u64 = RAM_BASE + 0x1_c000;
        let ram = SharedRam::new(RAM_BASE, 0x40_0000);
        put(&ram, L0_B, L1_B | DESC_TABLE);
        // 1 GiB block at VA 0x4000_0000.
        put(
            &ram,
            L1_B + 8,
            (RAM_BASE & DESC_ADDR_MASK_48) | DESC_AF | DESC_BLOCK,
        );
        // 2 MiB block at VA 0x8000_0000.
        put(&ram, L1_B + 16, L2_2M | DESC_TABLE);
        put(&ram, L2_2M, 0x5000_0000 | DESC_AF | DESC_BLOCK);
        // 4 KiB page at VA 0xc000_0000.
        put(&ram, L1_B + 24, L2_4K | DESC_TABLE);
        put(&ram, L2_4K, L3_4K | DESC_TABLE);
        put(&ram, L3_4K, 0x6000_0000 | DESC_AF | DESC_TABLE);

        let mmu = make_mmu(L0_B, SCTLR_M, 0xff);
        let mut tlb = Tlb::new();
        let cases = [
            (0x4000_2345u64, 0x4000_2345u64),
            (0x8000_1234, 0x5000_1234),
            (0xc000_0123, 0x6000_0123),
        ];
        for (va, pa) in cases {
            let first = mmu
                .translate_cached(&ram, &mut tlb, va, Access::Read, 8)
                .unwrap();
            assert_eq!(first.pa, pa, "first translation of {va:#x}");
            let second = mmu
                .translate_cached(&ram, &mut tlb, va, Access::Read, 8)
                .unwrap();
            assert_eq!(second.pa, pa, "cached translation of {va:#x}");
        }
        assert_eq!(tlb.misses(), 3, "one walk per leaf size");
        assert_eq!(tlb.hits(), 3, "the second access to each leaf hits");
    }

    #[test]
    fn tlb_clear_invalidates_every_entry() {
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        test_tables(&ram);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);
        let mut tlb = Tlb::new();
        mmu.translate_cached(&ram, &mut tlb, MAP_RWX, Access::Read, 8)
            .unwrap();
        mmu.translate_cached(&ram, &mut tlb, MAP_RWX, Access::Read, 8)
            .unwrap();
        assert_eq!((tlb.misses(), tlb.hits()), (1, 1));
        // A local (regime-change) flush invalidates every entry: the next access re-walks.
        tlb.clear();
        mmu.translate_cached(&ram, &mut tlb, MAP_RWX, Access::Read, 8)
            .unwrap();
        assert_eq!((tlb.misses(), tlb.hits()), (2, 1));
    }

    #[test]
    fn tlb_is_tagged_by_asid_and_ttbr() {
        const L0_A: u64 = RAM_BASE + 0x2_0000;
        const L1_A: u64 = RAM_BASE + 0x2_1000;
        const L2_A: u64 = RAM_BASE + 0x2_2000;
        const L3_A: u64 = RAM_BASE + 0x2_3000;
        const L0_B: u64 = RAM_BASE + 0x2_4000;
        const L1_B: u64 = RAM_BASE + 0x2_5000;
        const L2_B: u64 = RAM_BASE + 0x2_6000;
        const L3_B: u64 = RAM_BASE + 0x2_7000;
        const DATA_A: u64 = RAM_BASE + 0x3_0000;
        const DATA_B: u64 = RAM_BASE + 0x3_1000;
        const VA: u64 = 0x1000;
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        for (l0, l1, l2, l3, data) in [
            (L0_A, L1_A, L2_A, L3_A, DATA_A),
            (L0_B, L1_B, L2_B, L3_B, DATA_B),
        ] {
            put(&ram, l0, l1 | DESC_TABLE);
            put(&ram, l1, l2 | DESC_TABLE);
            put(&ram, l2, l3 | DESC_TABLE);
            put(&ram, l3 + 8, page(data, DESC_AF));
        }
        // The two address spaces use different sets, so the final access to A proves the
        // entry is tagged rather than merely re-walked.
        let (asid_a, asid_b) = (1u64, 2u64);
        let ttbr_a = L0_A | (asid_a << 48);
        let ttbr_b = L0_B | (asid_b << 48);
        let mut mmu = make_mmu(ttbr_a, SCTLR_M, 0xff);
        let mut tlb = Tlb::new();
        assert_eq!(
            mmu.translate_cached(&ram, &mut tlb, VA, Access::Read, 8)
                .unwrap()
                .pa,
            DATA_A
        );
        mmu.configure(config(ttbr_b, SCTLR_M, 0xff));
        assert_eq!(
            mmu.translate_cached(&ram, &mut tlb, VA, Access::Read, 8)
                .unwrap()
                .pa,
            DATA_B,
            "a different ASID must translate the same VA through its own tables"
        );
        mmu.configure(config(ttbr_a, SCTLR_M, 0xff));
        let switched = mmu
            .translate_cached(&ram, &mut tlb, VA, Access::Read, 8)
            .unwrap();
        assert_eq!(switched.pa, DATA_A);
        assert_eq!(tlb.hits(), 1, "switching back to ASID A must hit");
        assert_eq!(tlb.misses(), 2);
    }
    #[test]
    fn tcr_fields_are_decoded() {
        let cfg = MmuConfig::from_sysregs(
            SCTLR_M | SCTLR_A | SCTLR_C,
            0x4000_0000,
            0xffff_0000_0000_0000,
            0x0000_0005_8010_0010,
            0xff,
        );
        assert!(cfg.enabled());
        assert!(cfg.alignment_check());
        assert_eq!(cfg.t0sz(), 16);
        assert_eq!(cfg.t1sz(), 16);
        assert_eq!(cfg.tg0(), 0);
        assert_eq!(cfg.tg1(), 2);
        assert_eq!(cfg.ips(), 5);
        assert!(!cfg.epd0());
        assert!(!cfg.epd1());
    }

    // --- precise invalidation and set associativity ---------------------------

    /// `VAE1` drops only the entry covering its operand; a neighbouring cached page keeps
    /// serving the old translation even after its descriptor was rewritten.
    #[test]
    fn tlb_va_invalidation_drops_only_the_matching_page() {
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        test_tables(&ram);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);
        let mut tlb = Tlb::new();
        for va in [MAP_RWX, MAP_RO] {
            mmu.translate_cached(&ram, &mut tlb, va, Access::Read, 8)
                .unwrap();
        }
        assert_eq!((tlb.misses(), tlb.hits()), (2, 0));

        // Rewrite both descriptors to point at other physical pages.
        put(&ram, L3 + MAP_RWX / 0x1000 * 8, page(DATA_XN, DESC_AF));
        put(&ram, L3 + MAP_RO / 0x1000 * 8, page(DATA_UXN, DESC_AF));

        assert_eq!(tlb.invalidate_va(MAP_RWX, Some(0), false), 1);
        assert_eq!(tlb.invalidated(), 1);
        assert_eq!(tlb.live_entries(), 1);
        let rwx = mmu
            .translate_cached(&ram, &mut tlb, MAP_RWX, Access::Read, 8)
            .unwrap();
        assert_eq!(rwx.pa, DATA_XN, "the invalidated page must re-walk");
        let ro = mmu
            .translate_cached(&ram, &mut tlb, MAP_RO, Access::Read, 8)
            .unwrap();
        assert_eq!(ro.pa, DATA_RO, "an unrelated entry must stay cached");
        assert_eq!((tlb.misses(), tlb.hits()), (3, 1));
    }

    /// `VALE1` targets a last-level leaf only, so a cached 2 MiB block must survive it and
    /// `VAE1` must still drop it.
    #[test]
    fn tlb_leaf_only_invalidation_keeps_a_cached_block() {
        const BLOCK: u64 = RAM_BASE + 0x20_0000;
        let ram = SharedRam::new(RAM_BASE, 0x40_0000);
        put(&ram, L0, L1 | DESC_TABLE);
        put(&ram, L1, L2 | DESC_TABLE);
        put(&ram, L2, (BLOCK & DESC_ADDR_MASK_48) | DESC_AF | DESC_BLOCK);
        let mmu = make_mmu(L0, SCTLR_M, 0xff);
        let mut tlb = Tlb::new();
        let va = 0x1234;
        let first = mmu
            .translate_cached(&ram, &mut tlb, va, Access::Read, 8)
            .unwrap();
        assert_eq!(first.pa, BLOCK + 0x1234);
        assert_eq!(tlb.live_entries(), 1);

        assert_eq!(
            tlb.invalidate_va(va, None, true),
            0,
            "VALE1 must not drop a cached block leaf"
        );
        let cached = mmu
            .translate_cached(&ram, &mut tlb, va, Access::Read, 8)
            .unwrap();
        assert_eq!(cached.pa, BLOCK + 0x1234);
        assert_eq!((tlb.hits(), tlb.misses()), (1, 1));

        assert_eq!(tlb.invalidate_va(va, None, false), 1);
        let walked = mmu
            .translate_cached(&ram, &mut tlb, va, Access::Read, 8)
            .unwrap();
        assert_eq!(walked.pa, BLOCK + 0x1234);
        assert_eq!((tlb.hits(), tlb.misses()), (1, 2));
    }

    /// `ASIDE1` drops exactly the entries tagged with its ASID.
    #[test]
    fn tlb_asid_invalidation_is_scoped_to_one_address_space() {
        // Per-process (non-global) pages: only those are ASID-tagged.
        const NG: u64 = 1 << 11;
        const L0_A: u64 = RAM_BASE + 0x2_0000;
        const L1_A: u64 = RAM_BASE + 0x2_1000;
        const L2_A: u64 = RAM_BASE + 0x2_2000;
        const L3_A: u64 = RAM_BASE + 0x2_3000;
        const L0_B: u64 = RAM_BASE + 0x2_4000;
        const L1_B: u64 = RAM_BASE + 0x2_5000;
        const L2_B: u64 = RAM_BASE + 0x2_6000;
        const L3_B: u64 = RAM_BASE + 0x2_7000;
        const DATA_A: u64 = RAM_BASE + 0x3_0000;
        const DATA_A2: u64 = RAM_BASE + 0x3_1000;
        const DATA_B: u64 = RAM_BASE + 0x3_2000;
        const DATA_B2: u64 = RAM_BASE + 0x3_3000;
        const VA: u64 = 0x1000;
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        for (l0, l1, l2, l3, data) in [
            (L0_A, L1_A, L2_A, L3_A, DATA_A),
            (L0_B, L1_B, L2_B, L3_B, DATA_B),
        ] {
            put(&ram, l0, l1 | DESC_TABLE);
            put(&ram, l1, l2 | DESC_TABLE);
            put(&ram, l2, l3 | DESC_TABLE);
            put(&ram, l3 + 8, page(data, DESC_AF | NG));
        }
        let ttbr_a = L0_A | (1u64 << 48);
        let ttbr_b = L0_B | (2u64 << 48);
        let mut mmu = make_mmu(ttbr_a, SCTLR_M, 0xff);
        let mut tlb = Tlb::new();
        assert_eq!(
            mmu.translate_cached(&ram, &mut tlb, VA, Access::Read, 8)
                .unwrap()
                .pa,
            DATA_A
        );
        mmu.configure(config(ttbr_b, SCTLR_M, 0xff));
        assert_eq!(
            mmu.translate_cached(&ram, &mut tlb, VA, Access::Read, 8)
                .unwrap()
                .pa,
            DATA_B
        );
        assert_eq!(tlb.live_entries(), 2);

        // Rewrite both descriptors, then invalidate only ASID 1.
        put(&ram, L3_A + 8, page(DATA_A2, DESC_AF | NG));
        put(&ram, L3_B + 8, page(DATA_B2, DESC_AF | NG));
        assert_eq!(tlb.invalidate_asid(1), 1);
        mmu.configure(config(ttbr_a, SCTLR_M, 0xff));
        assert_eq!(
            mmu.translate_cached(&ram, &mut tlb, VA, Access::Read, 8)
                .unwrap()
                .pa,
            DATA_A2,
            "the addressed ASID must re-walk"
        );
        mmu.configure(config(ttbr_b, SCTLR_M, 0xff));
        assert_eq!(
            mmu.translate_cached(&ram, &mut tlb, VA, Access::Read, 8)
                .unwrap()
                .pa,
            DATA_B,
            "the other ASID must keep its cached translation"
        );
        assert_eq!(tlb.hits(), 1);
        assert_eq!(tlb.misses(), 3);

        // A reuse of ASID 1 with another TTBR drops the old namespace's entries.
        assert_eq!(
            tlb.invalidate_asid_reuse(1, L0_B | (1u64 << 48)),
            1,
            "the entry tagged ASID 1 with a different TTBR is dead"
        );
        assert_eq!(tlb.live_entries(), 1);
    }

    /// Two hot pages whose hashes collide must both stay cached in a 2-way set; a
    /// direct-mapped TLB would alternate between two walks on every access.
    #[test]
    fn two_way_tlb_keeps_two_colliding_pages_cached() {
        const VA1: u64 = 0x1000;
        const VA2: u64 = 0x81_000; // 128 pages later: the same set for this hash
        let ram = SharedRam::new(RAM_BASE, 0x4_0000);
        put(&ram, L0, L1 | DESC_TABLE);
        put(&ram, L1, L2 | DESC_TABLE);
        put(&ram, L2, L3 | DESC_TABLE);
        put(&ram, L3 + (VA1 >> 12) * 8, page(DATA_RWX, DESC_AF));
        put(&ram, L3 + (VA2 >> 12) * 8, page(DATA_RO, DESC_AF));
        assert_eq!(
            Tlb::index(VA1, L0),
            Tlb::index(VA2, L0),
            "the test needs two VAs in the same set"
        );

        let mmu = make_mmu(L0, SCTLR_M, 0xff);
        let mut tlb = Tlb::new();
        for va in [VA1, VA2] {
            mmu.translate_cached(&ram, &mut tlb, va, Access::Read, 8)
                .unwrap();
        }
        assert_eq!(tlb.live_entries(), 2);
        for _ in 0..2 {
            for va in [VA1, VA2] {
                let translation = mmu
                    .translate_cached(&ram, &mut tlb, va, Access::Read, 8)
                    .unwrap();
                let expected = if va == VA1 { DATA_RWX } else { DATA_RO };
                assert_eq!(translation.pa, expected);
            }
        }
        assert_eq!(
            (tlb.misses(), tlb.hits()),
            (2, 4),
            "both ways must hit after the initial fill"
        );
    }
}
