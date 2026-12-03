//! The block-local host value cache.
//!
//! A guest register without a static home lives in [`rox_state::CpuState`]. Folding it into an
//! x86 memory operand keeps the instruction count down, but every value a template computes
//! then travels to its next reader through a store and a store-forwarded load (about five
//! cycles instead of none), and compiled code is full of such chains: `lsr w6, w0, #4;
//! lsl w2, w6, #1; ...` on registers the map cannot home. This module keeps the most recently
//! written of those registers in a caller-saved host register as well, so the next reader
//! takes a register operand.
//!
//! # What it holds
//!
//! Only guest registers that have no static home ([`crate::RegisterMap::home`] returns `None`).
//! x0..x4, x19, x20 and SP already live in host registers every block shares.
//!
//! # Write-through: the cache is a mirror
//!
//! A slot never is the only copy of a guest value across an instruction boundary. A template
//! that writes a cached register either stores to `CpuState` and copies the result into the
//! slot (`Compiler::writeback_zr`), or writes the slot and has it stored at the end of the
//! same instruction (`Compiler::end_value_inst`). Between instructions every slot equals its
//! `CpuState` copy, which is what keeps the rest of the translator simple:
//!
//! * an exit, a side exit, a helper call, a paired call and a fault stub have nothing to
//!   write back (a stub for a fault *inside* an instruction writes back what that instruction
//!   had already changed, exactly like the dirty-slot snapshot it is built from);
//! * replacing a slot or dropping the whole cache is free, so an instruction whose template
//!   is not known to leave the cache registers alone simply starts from an empty cache
//!   (`value_cache_safe` in the compiler lists the templates that keep it);
//! * a template that reads or writes `CpuState` directly is still correct: a direct read sees
//!   the current value, and a direct write is detected at the end of the instruction (the
//!   register was written but not through the cache) and drops the stale slot.
//!
//! The price is that the store stays where the memory-only template had it. That is the cheap
//! half: the store is off the dependency chain, the reload was on it.
//!
//! # When a register is promoted
//!
//! * At a full write (`Compiler::write_reg`, `Compiler::writeback_zr`) when a later instruction
//!   of the block reads the register before it is rewritten and before an instruction the
//!   cache does not survive.
//! * At a read that has to load the value into a host register anyway (an address base, a
//!   store source), under the same condition: the promotion is the load the template would
//!   have emitted.
//!
//! When every slot is taken, the slot whose value is needed furthest in the future is
//! replaced, if that is later than the new value's next read.
//!
//! # Host registers
//!
//! [`CACHE_HOSTS`] minus whatever the static map uses: `r11` and `r10` under the shipped map.
//! `r11` is also the writeback-address and bit-swap-mask scratch of a few templates, which
//! take it back for the instruction that needs it; `r10` is handed to the `lahf` flag save or
//! a loop home (see `Compiler::setup_loop_registers`) for the whole block when the block has
//! one, and to the register flag save from the point the block first needs it. A region
//! ([`crate::region`]) owns its host registers through its plan and does not use the cache.
//!
//! # Kill switch
//!
//! [`crate::T1Config::value_cache`] = `false` disables the whole mechanism: every accessor takes
//! the memory path and no host register is borrowed. The differential tests run every program
//! both ways.

use rox_asm::Reg as HostReg;

use crate::abi::XZR;
use crate::regmap::RegisterMap;

/// Host registers the cache may borrow, in allocation order.
///
/// Caller-saved on purpose: a block never has to preserve them across a host call or a return to
/// Rust. `r8`/`r9` and `rsi` are only available under a map that does not home a guest register
/// there (the default map homes x30 in `rsi`).
pub(crate) const CACHE_HOSTS: [HostReg; 5] = [
    HostReg::R11,
    HostReg::R10,
    HostReg::R8,
    HostReg::R9,
    HostReg::RSI,
];

/// Number of slots the cache can hold.
const SLOTS: usize = CACHE_HOSTS.len();

/// One guest register held in a host cache slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Slot {
    /// Guest register number (never 31: XZR and SP are not cacheable).
    guest: u8,
    /// Whether the cached value differs from the `CpuState` copy and must be written back.
    dirty: bool,
}

/// The block-local map from guest registers to caller-saved host registers.
///
/// See the module docs for the policy. The value is `Copy` so a compiler can snapshot it around
/// a forking exit (both arms must write back the same slots).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ValueCache {
    /// Host registers this cache may use; only the first `len` entries are valid.
    hosts: [HostReg; SLOTS],
    /// Number of usable hosts (the map may have taken some, the kill switch takes all).
    len: u8,
    /// The occupied slots, in allocation order.
    slots: [Option<Slot>; SLOTS],
    /// Guest registers currently held, as a bitmask over x0..x30.
    ///
    /// The lookup fast path: most accesses in most blocks miss, and a mask test answers that in
    /// one instruction instead of scanning the slots.
    held: u32,
}

impl ValueCache {
    /// A cache for one block: `enabled` is the kill switch, `map` the static home assignment.
    ///
    /// A host register that `map` already uses as a home is left out, so a custom map can never
    /// collide with the cache.
    pub(crate) fn new(enabled: bool, map: &RegisterMap) -> ValueCache {
        let mut hosts = [CACHE_HOSTS[0]; SLOTS];
        let mut len = 0usize;
        if enabled {
            for host in CACHE_HOSTS {
                if !map_uses_host(map, host) {
                    hosts[len] = host;
                    len += 1;
                }
            }
        }
        ValueCache {
            hosts,
            len: len as u8,
            slots: [None; SLOTS],
            held: 0,
        }
    }

    /// Whether the cache owns any host register at all.
    pub(crate) fn is_enabled(&self) -> bool {
        self.len > 0
    }

    /// The host register currently holding `guest`, if any.
    pub(crate) fn lookup(&self, guest: u8) -> Option<HostReg> {
        if self.held & (1u32 << guest) == 0 {
            return None;
        }
        self.slot_index(guest).map(|index| self.hosts[index])
    }

    /// Whether `guest` is currently held in a slot (clean or dirty).
    pub(crate) fn holds(&self, guest: u8) -> bool {
        self.held & (1u32 << guest) != 0
    }

    /// Whether this cache may hold `guest` at all.
    pub(crate) fn may_hold(&self, guest: u8) -> bool {
        self.is_enabled() && guest < XZR
    }

    /// Number of host registers the cache owns (occupied or not).
    pub(crate) fn host_count(&self) -> usize {
        usize::from(self.len)
    }

    /// The host register behind slot `index`.
    pub(crate) fn host_at(&self, index: usize) -> HostReg {
        self.hosts[index]
    }

    /// The guest register slot `index` holds, if any.
    pub(crate) fn guest_at(&self, index: usize) -> Option<u8> {
        self.slots[index].map(|slot| slot.guest)
    }

    /// Put `guest` into the empty slot `index` (clean) and return its host register.
    pub(crate) fn insert_at(&mut self, index: usize, guest: u8) -> HostReg {
        debug_assert!(index < self.host_count() && self.slots[index].is_none());
        debug_assert!(!self.holds(guest));
        self.slots[index] = Some(Slot {
            guest,
            dirty: false,
        });
        self.held |= 1u32 << guest;
        self.hosts[index]
    }

    /// Take `host` out of the pool for the rest of the block (another mechanism owns it: the
    /// `lahf` flag save or a loop home). A value held there is forgotten, so the caller must
    /// only do this while that slot is clean.
    pub(crate) fn drop_host(&mut self, host: HostReg) {
        let len = self.host_count();
        let Some(index) = self.hosts[..len]
            .iter()
            .position(|candidate| candidate.num() == host.num())
        else {
            return;
        };
        if let Some(slot) = self.slots[index] {
            debug_assert!(!slot.dirty, "dropping a dirty value-cache slot");
            self.held &= !(1u32 << slot.guest);
        }
        for i in index..len - 1 {
            self.hosts[i] = self.hosts[i + 1];
            self.slots[i] = self.slots[i + 1];
        }
        self.slots[len - 1] = None;
        self.len -= 1;
    }

    /// Whether any slot differs from its `CpuState` copy.
    pub(crate) fn has_dirty(&self) -> bool {
        self.slots.iter().flatten().any(|slot| slot.dirty)
    }

    /// This cache with the clean slots and the slots of `skip` (a guest-register mask)
    /// forgotten: exactly what a cold path that leaves the block has to write back.
    pub(crate) fn dirty_only(&self, skip: u32) -> ValueCache {
        let mut out = *self;
        for index in 0..SLOTS {
            if let Some(slot) = out.slots[index]
                && (!slot.dirty || skip & (1u32 << slot.guest) != 0)
            {
                out.slots[index] = None;
                out.held &= !(1u32 << slot.guest);
            }
        }
        out
    }

    /// Whether the slot holding the guest register is cached and differs from CpuState.
    pub(crate) fn is_dirty(&self, guest: u8) -> bool {
        self.slot_index(guest)
            .is_some_and(|index| self.slots[index].is_some_and(|slot| slot.dirty))
    }

    /// Drop the slot holding the guest register, if any.
    ///
    /// Used when the compiler decides that keeping the register is not worth a write-back: it
    /// then writes CpuState directly, which makes the memory copy current again and leaves the
    /// slot free for another register.
    pub(crate) fn remove(&mut self, guest: u8) {
        if let Some(index) = self.slot_index(guest) {
            self.slots[index] = None;
        }
        self.held &= !(1u32 << guest);
    }

    /// Mark the slot holding `guest` dirty (the cached value now differs from `CpuState`).
    ///
    /// Does nothing for a register that is not cached, which is what lets the compiler call it
    /// unconditionally after a write.
    pub(crate) fn mark_dirty(&mut self, guest: u8) {
        if let Some(index) = self.slot_index(guest)
            && let Some(slot) = self.slots[index].as_mut()
        {
            slot.dirty = true;
        }
    }

    /// The dirty slots that must be written back, as `(guest, host)` pairs.
    ///
    /// Returned by value so a caller can iterate while emitting code through `&mut` state.
    /// Unused entries hold guest 31 (XZR), which no slot can hold, so a caller can skip them.
    pub(crate) fn dirty_slots(&self) -> [(u8, HostReg); SLOTS] {
        let mut out = [(XZR, self.hosts[0]); SLOTS];
        for (index, slot) in self.slots.iter().enumerate() {
            if let Some(slot) = slot
                && slot.dirty
            {
                out[index] = (slot.guest, self.hosts[index]);
            }
        }
        out
    }

    /// Forget every dirty mark: the values are back in `CpuState`.
    pub(crate) fn clear_dirty(&mut self) {
        for slot in self.slots.iter_mut().flatten() {
            slot.dirty = false;
        }
    }

    /// Forget every slot, which is what a paired host call requires.
    ///
    /// The callee is an independently translated block: it starts with an empty cache, it may
    /// use these host registers for its own values, and it spills nothing on return. The caller
    /// must therefore reload anything it still wants, and must not write back a slot it no
    /// longer owns.
    pub(crate) fn reset(&mut self) {
        self.slots = [None; SLOTS];
        self.held = 0;
    }

    /// The cache state valid at a point two paths join: the slots both hold, with the same
    /// guest register in the same host register.
    ///
    /// Every slot is a clean mirror of `CpuState` at an instruction boundary, so a slot that
    /// both paths agree on holds the value on either path, whatever the other instructions of
    /// the paths did. `None` when the two caches do not own the same host registers, or when
    /// either has a dirty slot (not an instruction boundary).
    pub(crate) fn join(&self, other: &ValueCache) -> Option<ValueCache> {
        if self.len != other.len
            || self.hosts[..self.host_count()]
                .iter()
                .zip(&other.hosts[..other.host_count()])
                .any(|(a, b)| a.num() != b.num())
            || self.has_dirty()
            || other.has_dirty()
        {
            return None;
        }
        let mut out = *self;
        for index in 0..SLOTS {
            if out.slots[index] != other.slots[index]
                && let Some(slot) = out.slots[index]
            {
                out.slots[index] = None;
                out.held &= !(1u32 << slot.guest);
            }
        }
        Some(out)
    }

    /// The slot index holding `guest`, if any.
    fn slot_index(&self, guest: u8) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.is_some_and(|slot| slot.guest == guest))
    }
}

/// Whether the static map already borrows `host`.
fn map_uses_host(map: &RegisterMap, host: HostReg) -> bool {
    map.sp_home().is_some_and(|home| home.num() == host.num())
        || map.mapped().any(|(_, home)| home.num() == host.num())
}
