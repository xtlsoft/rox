//! Load/store exclusive and LSE atomics for the S executor.
//!
//! Cooperative mode could get away with a per-CPU exclusive monitor: only one vCPU ran a
//! guest instruction at a time. Host-thread mode cannot. This module therefore implements a
//! machine-wide monitor keyed by *physical* address and size, with a page-generation check
//! supplied by [`crate::shared_ram::SharedRam`]:
//!
//! - `LDXR`/`LDAXR`/`LDXP` records `(owner, physical address, size, page generations)` in
//!   [`GlobalMonitor`]. A reservation of another vCPU on the same address is dropped, so at
//!   most one vCPU holds the monitor for an address (the architecture has one global
//!   monitor per address).
//! - `STXR`/`STLXR`/`STXP` succeeds only if this vCPU still owns the reservation and neither
//!   page it covers was written since. A successful or failed store clears the reservation.
//! - Any plain store bumps the page generation (see `SharedRam::write`), so a sibling's
//!   store breaks the reservation even if the sibling never touches the monitor.
//!
//! The generation check is stricter than the architecture (a store anywhere in the same
//! 4 KiB page breaks a reservation) and `STXR` is allowed to fail spuriously, so this is
//! architecturally valid. It also avoids the value-comparison ABA approximation the
//! user-mode interpreter uses, which two vCPUs could defeat.
//!
//! LSE atomics (`LDADD`, `SWP`, `CAS`, ...) are scalar read-modify-writes. They are executed
//! as one `SharedRam::update` critical section so two vCPUs incrementing the same word
//! cannot lose an update. Their virtual address is translated with the vCPU's own stage-1
//! regime, which is what makes them per-process.

use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rox_a64::{AtomicOp, Inst, Op, Persona, decode};
use rox_mem::{MemError, MemErrorKind, Memory};

use crate::cpu::{ArmCpu, StepContext};
use crate::memory::{CpuMemState, SystemMemory};
use crate::mmu::{Access, FaultKind, MmuFault, Translation};
use crate::trap::SystemTrap;
use rox_state::CpuState;

/// Maximum number of vCPUs the monitor tracks (matches the machine limit).
pub const MONITOR_CPUS: usize = crate::machine::MAX_VCPUS;

/// What a store-exclusive needs from its reservation: the page generations and the bytes
/// the load observed (when recorded).
pub type ReservedStore = ((u64, u64), Option<[u8; 16]>);

/// One vCPU's exclusive reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reservation {
    addr: u64,
    size: u8,
    generations: (u64, u64),
    /// The bytes the load-exclusive observed, when its caller recorded them: the store
    /// re-checks them in its compare-and-swap, so a store that bypassed the page generations
    /// (an inline JIT store on another host thread) still fails the store-exclusive.
    value: Option<[u8; 16]>,
}

impl Reservation {
    fn matches(&self, addr: u64, size: u8) -> bool {
        self.addr == addr && self.size == size
    }
}

/// Number of address-hashed shards. Two vCPUs reserving counters in different pages hit
/// different shards and never contend; the same address always hits one shard, which is the
/// serialization the architecture requires.
const MONITOR_SHARDS: usize = 64;

/// One shard: a reservation slot per vCPU.
#[derive(Debug)]
struct Shard {
    slots: [Option<Reservation>; MONITOR_CPUS],
}

impl Shard {
    const fn new() -> Self {
        Shard {
            slots: [None; MONITOR_CPUS],
        }
    }
}

/// The machine-wide exclusive monitor.
///
/// One reservation slot per vCPU per address shard, keyed by physical address. A shard mutex
/// is the linearization point for LDXR/STXR on that address; it is only touched by
/// exclusive/atomic instructions, and the hash keeps unrelated addresses off the same lock.
#[derive(Debug)]
pub struct GlobalMonitor {
    shards: [Mutex<Shard>; MONITOR_SHARDS],
    /// Number of successful store-exclusives (diagnostics and tests).
    successes: AtomicU64,
    /// Number of failed store-exclusives (diagnostics and tests).
    failures: AtomicU64,
    /// Number of occupied reservation slots, maintained under the shard locks.
    active: AtomicUsize,
    /// Occupied reservation slots per shard. A shard is a function of the physical page, so a
    /// zero count proves no reservation covers any page that hashes to it.
    ///
    /// The cooperative system JIT's inline TLB stores bypass the page write generations this
    /// monitor checks, so a store may only use an inline entry for a page whose shard holds no
    /// reservation (see `crate::jit::FastTlb`).
    shard_active: [AtomicU32; MONITOR_SHARDS],
    /// Bit `s` is set while shard `s` holds a reservation ([GlobalMonitor::reserved_shards]).
    /// Each bit is only changed under its shard's lock.
    shard_mask: AtomicU64,
    /// Bumped by every load-exclusive, so an inline TLB knows when to re-check its store tags.
    epoch: AtomicU64,
}

const fn empty_shards() -> [Mutex<Shard>; MONITOR_SHARDS] {
    [const { Mutex::new(Shard::new()) }; MONITOR_SHARDS]
}

impl GlobalMonitor {
    /// An empty monitor.
    pub const fn new() -> Self {
        GlobalMonitor {
            shards: empty_shards(),
            successes: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            shard_active: [const { AtomicU32::new(0) }; MONITOR_SHARDS],
            shard_mask: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
        }
    }

    fn occupy(&self, shard: usize) {
        self.active.fetch_add(1, Ordering::Relaxed);
        self.shard_active[shard].fetch_add(1, Ordering::Relaxed);
        self.shard_mask.fetch_or(1 << shard, Ordering::Relaxed);
    }

    fn vacate(&self, shard: usize, count: usize) {
        self.active.fetch_sub(count, Ordering::Relaxed);
        if self.shard_active[shard].fetch_sub(count as u32, Ordering::Relaxed) == count as u32 {
            self.shard_mask.fetch_and(!(1 << shard), Ordering::Relaxed);
        }
    }

    fn shard(addr: u64) -> usize {
        ((addr >> 12) as usize) % MONITOR_SHARDS
    }

    /// Record a load-exclusive reservation for \`cpu\`.
    ///
    /// Any other vCPU's reservation on the same address is dropped: the architecture has a
    /// single global monitor for a given address, so the newer load owns it.
    pub fn load(&self, cpu: usize, addr: u64, size: u8, generations: (u64, u64)) {
        self.load_value(cpu, addr, size, generations, None);
    }

    /// [GlobalMonitor::load], also recording the bytes the load observed
    /// ([GlobalMonitor::take_value] returns them for the store's value check).
    pub fn load_value(
        &self,
        cpu: usize,
        addr: u64,
        size: u8,
        generations: (u64, u64),
        value: Option<[u8; 16]>,
    ) {
        let index_of = Self::shard(addr);
        let mut shard = self.shards[index_of].lock().unwrap();
        for (index, slot) in shard.slots.iter_mut().enumerate() {
            if index != cpu
                && let Some(reservation) = slot
                && reservation.matches(addr, size)
            {
                *slot = None;
                self.vacate(index_of, 1);
            }
        }
        if shard.slots[cpu].is_none() {
            self.occupy(index_of);
        }
        self.epoch.fetch_add(1, Ordering::Relaxed);
        shard.slots[cpu] = Some(Reservation {
            addr,
            size,
            generations,
            value,
        });
    }

    /// Consume \`cpu\`'s reservation for \`(addr, size)\`, returning the generations recorded at
    /// the load.
    ///
    /// The caller then performs the store inside a page-locked critical section that
    /// re-checks those generations (see \`StepContext::write_checked\`), which is what makes
    /// the check and the store atomic with respect to plain stores and to other vCPUs.
    pub fn take(&self, cpu: usize, addr: u64, size: u8) -> Option<(u64, u64)> {
        self.take_value(cpu, addr, size).map(|(generations, _)| generations)
    }

    /// [GlobalMonitor::take], also returning the bytes recorded by
    /// [GlobalMonitor::load_value].
    pub fn take_value(
        &self,
        cpu: usize,
        addr: u64,
        size: u8,
    ) -> Option<ReservedStore> {
        let index_of = Self::shard(addr);
        let mut shard = self.shards[index_of].lock().unwrap();
        let reservation = shard.slots[cpu].take()?;
        self.vacate(index_of, 1);
        if reservation.matches(addr, size) {
            Some((reservation.generations, reservation.value))
        } else {
            None
        }
    }

    /// Whether \`cpu\` still holds a reservation for \`(addr, size)\`, and the bytes its
    /// load observed (when recorded). Non-destructive: a \`WFE\` polls this while it waits for
    /// the reservation to be lost.
    pub fn peek_value(&self, cpu: usize, addr: u64, size: u8) -> Option<Option<[u8; 16]>> {
        let shard = self.shards[Self::shard(addr)].lock().unwrap();
        shard.slots[cpu]
            .filter(|reservation| reservation.matches(addr, size))
            .map(|reservation| reservation.value)
    }

    /// Record the outcome of one store-exclusive (diagnostics and tests).
    pub fn note(&self, success: bool) {
        if success {
            self.successes.fetch_add(1, Ordering::Relaxed);
        } else {
            self.failures.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Non-destructive store-exclusive check used by unit tests: succeeds when this vCPU owns
    /// the reservation for \`(addr, size)\` and the generations are unchanged.
    pub fn store(&self, cpu: usize, addr: u64, size: u8, generations: (u64, u64)) -> bool {
        let success = self
            .take(cpu, addr, size)
            .is_some_and(|recorded| recorded == generations);
        self.note(success);
        success
    }

    /// Drop \`cpu\`'s reservation (\`CLREX\`, exception entry, or a vCPU reset).
    pub fn clear(&self, cpu: usize) {
        // Nothing to drop is the common case (an exception entry with no reservation), and the
        // count makes it free of the 64 shard locks.
        if self.active.load(Ordering::Relaxed) == 0 {
            return;
        }
        for (index_of, shard) in self.shards.iter().enumerate() {
            if let Some(slot) = shard.lock().unwrap().slots.get_mut(cpu)
                && slot.take().is_some()
            {
                self.vacate(index_of, 1);
            }
        }
    }

    /// Drop every reservation (machine reset).
    pub fn clear_all(&self) {
        for (index_of, shard) in self.shards.iter().enumerate() {
            let mut shard = shard.lock().unwrap();
            let held = shard.slots.iter().filter(|slot| slot.is_some()).count();
            shard.slots = [None; MONITOR_CPUS];
            self.vacate(index_of, held);
        }
    }

    /// Whether a reservation may cover the physical page holding `pa` (conservative: any
    /// reservation in the page's shard counts).
    pub fn may_reserve_page(&self, pa: u64) -> bool {
        self.shard_active[Self::shard(pa)].load(Ordering::Relaxed) != 0
    }

    /// The monitor shard a physical address belongs to (a function of its page).
    pub fn shard_of(pa: u64) -> usize {
        Self::shard(pa)
    }

    /// Bit `s` is set when shard `s` holds a reservation: the pages for which
    /// [GlobalMonitor::may_reserve_page] is true are exactly those whose shard bit is set.
    pub fn reserved_shards(&self) -> u64 {
        self.shard_mask.load(Ordering::Relaxed)
    }

    /// The load-exclusive epoch: it changes whenever a new reservation is taken.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// The address and size \`cpu\` currently has reserved, if any.
    pub fn reservation(&self, cpu: usize) -> Option<(u64, u8)> {
        for shard in &self.shards {
            if let Some(reservation) = shard.lock().unwrap().slots.get(cpu).copied().flatten() {
                return Some((reservation.addr, reservation.size));
            }
        }
        None
    }

    /// Successful and failed store-exclusive counts.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.successes.load(Ordering::Relaxed),
            self.failures.load(Ordering::Relaxed),
        )
    }
}

impl Default for GlobalMonitor {
    fn default() -> Self {
        GlobalMonitor::new()
    }
}

/// Shared handle to the machine monitor.
pub type SharedExclusiveMonitor = Arc<GlobalMonitor>;

fn mem_error(fault: MmuFault) -> MemError {
    let kind = match fault.kind {
        FaultKind::Permission => MemErrorKind::Permission,
        FaultKind::Alignment => MemErrorKind::Unaligned,
        FaultKind::Translation | FaultKind::AddressSize | FaultKind::AccessFlag => {
            MemErrorKind::Unmapped
        }
    };
    MemError::new(fault.far, kind)
}

fn aligned(addr: u64, size: u64) -> bool {
    addr & (size - 1) == 0
}

fn le(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    buf[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(buf)
}

fn mask(size: u8) -> u64 {
    if size >= 8 {
        u64::MAX
    } else {
        (1u64 << (size as u32 * 8)) - 1
    }
}

fn sign_extend(value: u64, bits: u32) -> i64 {
    ((value << (64 - bits)) as i64) >> (64 - bits)
}

/// Translate one guest access and record a translation fault on the vCPU.
///
/// Free functions rather than [StepContext] methods: the machine-wide exclusive path used by a
/// translated block has the vCPU's [CpuMemState] and [SystemMemory] without an `ArmCpu` to
/// build a [StepContext] from, and both callers must run exactly the same translation.
fn translate_in(
    state: &CpuMemState,
    memory: &SystemMemory,
    va: u64,
    access: Access,
    size: u64,
) -> Result<Translation, MemError> {
    match state.translate(memory, va, access, size) {
        Ok(translation) => Ok(translation),
        Err(fault) => {
            state.note_fault(fault);
            Err(mem_error(fault))
        }
    }
}

/// Read up to 8 bytes and the page generations atomically, under the page lock.
fn snapshot8_in(memory: &SystemMemory, pa: u64, size: u8) -> Result<(u64, (u64, u64)), MemError> {
    let (value, gens) = memory
        .ram()
        .update(pa, size as usize, |bytes, _gens| (le(bytes), false))?;
    Ok((value, gens))
}

/// Read 16 bytes and the page generations atomically, under the page lock.
fn snapshot16_in(memory: &SystemMemory, pa: u64) -> Result<([u8; 16], (u64, u64)), MemError> {
    memory.ram().update(pa, 16, |bytes, _gens| {
        let mut value = [0u8; 16];
        value.copy_from_slice(bytes);
        (value, false)
    })
}

/// Write \`bytes\` only if the page generations still match \`expected\` (and, with
/// \`old\`, the memory still holds the bytes the load-exclusive observed).
///
/// The generation check and the store happen inside one page-locked critical section, so no
/// plain store (which bumps the generation) and no other exclusive store can slip between the
/// check and the write. An inline JIT store does not take the page lock or bump the
/// generation; the value check plus [crate::shared_ram::SharedRam::update]'s host
/// compare-and-swap catch it whenever it changed the bytes. Returns whether the store
/// happened.
fn write_checked_in(
    memory: &SystemMemory,
    pa: u64,
    bytes: &[u8],
    expected: (u64, u64),
    old: Option<&[u8; 16]>,
) -> Result<bool, MemError> {
    let (written, _) = memory.ram().update(pa, bytes.len(), |memory, gens| {
        if gens != expected || old.is_some_and(|old| old[..memory.len()] != *memory) {
            (false, false)
        } else {
            memory.copy_from_slice(bytes);
            (true, true)
        }
    })?;
    Ok(written)
}

/// Whether \`word\` is an exclusive pair (`LDXP`/`STXP` and acquire/release forms), returning its
/// virtual address, access size and direction. `rox-a64` reports these as unallocated.
fn pair_shape(state: &CpuState, word: u32) -> Option<(u64, u64, bool)> {
    let load_word = word & 0xFFFF_8000;
    let store_word = word & 0xFFE0_8000;
    let load64 = load_word == 0xC87F_0000 || load_word == 0xC87F_8000;
    let load32 = load_word == 0x887F_0000 || load_word == 0x887F_8000;
    let store64 = store_word == 0xC820_0000 || store_word == 0xC820_8000;
    let store32 = store_word == 0x8820_0000 || store_word == 0x8820_8000;
    if !(load64 || load32 || store64 || store32) {
        return None;
    }
    let rn = ((word >> 5) & 31) as u8;
    let width = if load64 || store64 { 8u64 } else { 4 };
    Some((state.xr_sp(rn), width * 2, store64 || store32))
}

/// A single-register exclusive's virtual address, access size and direction. Used by the
/// translated path to reject a store into translated code before it writes; the executor below
/// repeats the parse so both paths share one source of truth for the semantics.
pub(crate) fn exclusive_access(state: &CpuState, word: u32) -> Option<(u64, u64, bool)> {
    if let Some(shape) = pair_shape(state, word) {
        return Some(shape);
    }
    let inst = decode(word, state.pc, &Persona::baseline());
    match inst.op {
        Op::LoadStoreExclusive {
            rn,
            size,
            load,
            pair: false,
            vector,
            ..
        } => {
            let total = if vector { 16 } else { size } as u64;
            Some((state.xr_sp(rn), total, !load))
        }
        _ => None,
    }
}

/// Execute one exclusive instruction from a translated block through the machine-wide monitor.
///
/// `state` is the architectural register file, `mem_state`/`memory` are the vCPU's stage-1 view,
/// and `monitor`/`cpu` are the machine-wide reservation table. The function retires the
/// instruction on success (`state.pc = pc + 4`); the caller advances the architectural counter
/// at the block boundary, exactly as it does for every other helper.
pub(crate) fn exec_exclusive_word(
    state: &mut CpuState,
    mem_state: &CpuMemState,
    memory: &SystemMemory,
    monitor: &GlobalMonitor,
    cpu: usize,
    word: u32,
) -> Result<(), SystemTrap> {
    // `CLREX` is the monitor's explicit clear: it has no memory operand and no side effect
    // outside the reservation table, so it belongs to the same thunk as the accesses it
    // orders. The block may continue after it; a later exclusive in the same block calls this
    // thunk again and observes the cleared monitor in program order.
    let pc = state.pc;
    // The common single-register general-purpose form (`LDXR`/`LDAXR`/`STXR`/`STLXR` and the
    // byte/halfword sizes): size(31:30) 001000 o2=0 L o1=0 Rs o0 Rt2=11111 Rn Rt. Parsed
    // here instead of through the decoder (the rest of this thunk costs less than a decode),
    // with exactly the operands the decoder reports for it.
    if let Some((rt, rs, rn, size, load)) = single_exclusive_fields(word) {
        return exec_exclusive_single(
            state, mem_state, memory, monitor, cpu, pc, rt, rs, rn, size, load, false,
        );
    }
    // Only a `CLREX` encoding (any CRm) can decode as one, so every load/store exclusive
    // skips that first decode: it was a third of this thunk's cost.
    if word & 0xFFFF_F0FF == 0xD503_305F
        && matches!(
            decode(word, pc, &Persona::baseline()).op,
            Op::System {
                op: rox_a64::SysOp::Clrex
            }
        )
    {
        monitor.clear(cpu);
        state.exclusive_valid = false;
        state.pc = pc.wrapping_add(4);
        return Ok(());
    }
    if let Some(result) = exec_exclusive_pair(state, mem_state, memory, monitor, cpu, word) {
        return result;
    }
    let inst = decode(word, pc, &Persona::baseline());
    match inst.op {
        Op::LoadStoreExclusive {
            rt,
            rs,
            rn,
            size,
            load,
            pair: false,
            vector,
            ..
        } => exec_exclusive_single(
            state, mem_state, memory, monitor, cpu, pc, rt, rs, rn, size, load, vector,
        ),
        _ => Err(SystemTrap::Unimplemented { pc, word }),
    }
}

/// `(rt, rs, rn, size in bytes, load)` of a single-register general-purpose load/store
/// exclusive (`LDXR`/`LDAXR`/`STXR`/`STLXR`, any size), the operands the decoder reports for
/// it; `None` for every other word.
fn single_exclusive_fields(word: u32) -> Option<(u8, u8, u8, u8, bool)> {
    if word & 0x3FA0_7C00 != 0x0800_7C00 {
        return None;
    }
    let load = word & (1 << 22) != 0;
    // A load's Rs field is ignored (should be 0b11111); the decoder reports it as 31.
    let rs = if load { 31 } else { ((word >> 16) & 31) as u8 };
    Some((
        (word & 31) as u8,
        rs,
        ((word >> 5) & 31) as u8,
        1 << (word >> 30),
        load,
    ))
}

/// Execute one `LDXP`/`STXP` (or acquire/release form) if `word` is one.
fn exec_exclusive_pair(
    state: &mut CpuState,
    mem_state: &CpuMemState,
    memory: &SystemMemory,
    monitor: &GlobalMonitor,
    cpu: usize,
    word: u32,
) -> Option<Result<(), SystemTrap>> {
    let (va, total, is_store) = pair_shape(state, word)?;
    let pc = state.pc;
    let load64 = word & 0xFFFF_8000 == 0xC87F_0000 || word & 0xFFFF_8000 == 0xC87F_8000;
    let is_64 = load64 || word & 0xFFE0_8000 == 0xC820_0000 || word & 0xFFE0_8000 == 0xC820_8000;
    let rt = (word & 31) as u8;
    let rn = ((word >> 5) & 31) as u8;
    let rt2 = ((word >> 10) & 31) as u8;
    let rs = ((word >> 16) & 31) as u8;
    if !aligned(va, total) {
        return Some(Err(SystemTrap::MemoryFault {
            pc,
            error: MemError::new(va, MemErrorKind::Unaligned),
        }));
    }
    let _ = rn;
    let access = if is_store {
        Access::Write
    } else {
        Access::Read
    };
    let pa = match translate_in(mem_state, memory, va, access, total) {
        Ok(translation) => translation.pa,
        Err(error) => return Some(Err(SystemTrap::MemoryFault { pc, error })),
    };
    if is_store {
        let v1 = if is_64 {
            state.xr(rt)
        } else {
            state.wr(rt) as u64
        };
        let v2 = if is_64 {
            state.xr(rt2)
        } else {
            state.wr(rt2) as u64
        };
        let mut bytes = [0u8; 16];
        if is_64 {
            bytes[..8].copy_from_slice(&v1.to_le_bytes());
            bytes[8..16].copy_from_slice(&v2.to_le_bytes());
        } else {
            bytes[..4].copy_from_slice(&(v1 as u32).to_le_bytes());
            bytes[4..8].copy_from_slice(&(v2 as u32).to_le_bytes());
        }
        let reserved = monitor.take_value(cpu, pa, total as u8);
        let written = match reserved {
            Some((gens, old)) => match write_checked_in(
                memory,
                pa,
                &bytes[..total as usize],
                gens,
                old.as_ref(),
            ) {
                Ok(written) => written,
                Err(error) => return Some(Err(SystemTrap::MemoryFault { pc, error })),
            },
            None => false,
        };
        monitor.note(written);
        state.exclusive_valid = false;
        if rs != 31 {
            state.set_xr(rs, if written { 0 } else { 1 });
        }
    } else {
        let (values, gens) = match snapshot16_in(memory, pa) {
            Ok(snapshot) => snapshot,
            Err(error) => return Some(Err(SystemTrap::MemoryFault { pc, error })),
        };
        let v1 = if is_64 {
            u64::from_le_bytes(values[..8].try_into().unwrap())
        } else {
            u32::from_le_bytes(values[..4].try_into().unwrap()) as u64
        };
        let v2 = if is_64 {
            u64::from_le_bytes(values[8..].try_into().unwrap())
        } else {
            u32::from_le_bytes(values[4..8].try_into().unwrap()) as u64
        };
        if rt != 31 {
            state.set_xr(rt, v1);
        }
        if rt2 != 31 {
            state.set_xr(rt2, v2);
        }
        monitor.load_value(cpu, pa, total as u8, gens, Some(values));
        state.exclusive_addr = va;
        state.exclusive_value = v1;
        state.exclusive_size = total as u8;
        state.exclusive_valid = true;
    }
    state.pc = pc.wrapping_add(4);
    Some(Ok(()))
}

/// Execute one single-register exclusive (`LDXR`/`LDAXR`/`STXR`/`STLXR` and the byte/halfword
/// and SIMD forms) through the machine-wide monitor.
#[allow(clippy::too_many_arguments)]
fn exec_exclusive_single(
    state: &mut CpuState,
    mem_state: &CpuMemState,
    memory: &SystemMemory,
    monitor: &GlobalMonitor,
    cpu: usize,
    pc: u64,
    rt: u8,
    rs: u8,
    rn: u8,
    size: u8,
    load: bool,
    vector: bool,
) -> Result<(), SystemTrap> {
    let va = state.xr_sp(rn);
    let total = if vector { 16 } else { size };
    if !matches!(total, 1 | 2 | 4 | 8 | 16) || !aligned(va, total as u64) {
        return Err(SystemTrap::MemoryFault {
            pc,
            error: MemError::new(va, MemErrorKind::Unaligned),
        });
    }
    let access = if load { Access::Read } else { Access::Write };
    let pa = translate_in(mem_state, memory, va, access, total as u64)
        .map_err(|error| SystemTrap::MemoryFault { pc, error })?
        .pa;
    if load {
        if vector {
            let (value, gens) =
                snapshot16_in(memory, pa).map_err(|error| SystemTrap::MemoryFault { pc, error })?;
            if rt != 31 {
                state.set_vr(rt, u128::from_le_bytes(value));
            }
            monitor.load_value(cpu, pa, total, gens, Some(value));
        } else {
            let (value, gens) = snapshot8_in(memory, pa, size)
                .map_err(|error| SystemTrap::MemoryFault { pc, error })?;
            if rt != 31 {
                state.set_xr(rt, value);
            }
            let mut observed = [0u8; 16];
            observed[..8].copy_from_slice(&value.to_le_bytes());
            monitor.load_value(cpu, pa, total, gens, Some(observed));
        }
        state.exclusive_addr = va;
        state.exclusive_size = total;
        state.exclusive_value = 0;
        state.exclusive_valid = true;
    } else {
        let reserved = monitor.take_value(cpu, pa, total);
        let success = match reserved {
            Some((gens, old)) => {
                let mut bytes = [0u8; 16];
                if vector {
                    bytes.copy_from_slice(&state.vr(rt).to_le_bytes());
                } else {
                    bytes[..size as usize]
                        .copy_from_slice(&state.xr(rt).to_le_bytes()[..size as usize]);
                }
                write_checked_in(memory, pa, &bytes[..total as usize], gens, old.as_ref())
                    .map_err(|error| SystemTrap::MemoryFault { pc, error })?
            }
            None => false,
        };
        monitor.note(success);
        state.exclusive_valid = false;
        if rs != 31 {
            state.set_wr(rs, if success { 0 } else { 1 });
        }
    }
    state.pc = pc.wrapping_add(4);
    Ok(())
}

impl StepContext<'_> {
    /// Translate \`va\` for this vCPU and record a fault if the walk fails.
    fn translate(&self, va: u64, access: Access, size: u64) -> Result<Translation, MemError> {
        translate_in(self.state, self.memory, va, access, size)
    }

    /// Read 16 bytes and the page generations atomically, under the page lock.
    fn snapshot16(&self, pa: u64) -> Result<([u8; 16], (u64, u64)), MemError> {
        snapshot16_in(self.memory, pa)
    }

    /// Write \`bytes\` only if the page generations still match \`expected\`.
    fn write_checked(
        &self,
        pa: u64,
        bytes: &[u8],
        expected: (u64, u64),
        old: Option<&[u8; 16]>,
    ) -> Result<bool, MemError> {
        write_checked_in(self.memory, pa, bytes, expected, old)
    }
}

impl ArmCpu {
    /// Execute an \`LDXP\`/\`STXP\` family instruction if \`word\` is one.
    ///
    /// Returns \`None\` when the word is not a pair exclusive, so the normal decoder can run.
    /// With a [\`StepContext\`] the reservation lives in the machine-wide monitor and addresses
    /// are physical; without one (unit tests) the per-CPU \`CpuState\` monitor is used.
    pub(crate) fn exec_exclusive_pair(
        &mut self,
        word: u32,
        mem: &mut impl Memory,
        ctx: Option<&StepContext<'_>>,
    ) -> Option<Result<(), SystemTrap>> {
        let load_word = word & 0xFFFF_8000;
        let store_word = word & 0xFFE0_8000;
        let load64 = load_word == 0xC87F_0000 || load_word == 0xC87F_8000;
        let load32 = load_word == 0x887F_0000 || load_word == 0x887F_8000;
        let store64 = store_word == 0xC820_0000 || store_word == 0xC820_8000;
        let store32 = store_word == 0x8820_0000 || store_word == 0x8820_8000;
        if !(load64 || load32 || store64 || store32) {
            return None;
        }

        // The machine-wide path is the same function a translated block calls through the
        // exclusive helper thunk, so the interpreter and the JIT cannot diverge on monitor or
        // page-generation semantics.
        if let Some(ctx) = ctx {
            let cpu = self.gic_cpu() as usize;
            let result = exec_exclusive_pair(
                self.state_mut(),
                ctx.state,
                ctx.memory,
                ctx.monitor,
                cpu,
                word,
            );
            if let Some(result) = result {
                if result.is_ok() {
                    self.sysregs_mut().advance_counter();
                }
                return Some(result);
            }
            return None;
        }

        let pc = self.state().pc;
        let is_64 = load64 || store64;
        let is_store = store64 || store32;
        let rt = (word & 31) as u8;
        let rn = ((word >> 5) & 31) as u8;
        let rt2 = ((word >> 10) & 31) as u8;
        let rs = ((word >> 16) & 31) as u8;
        let va = self.state().xr_sp(rn);
        let width = if is_64 { 8 } else { 4 };
        let total = (width * 2) as u8;
        if !aligned(va, total as u64) {
            return Some(Err(SystemTrap::MemoryFault {
                pc,
                error: MemError::new(va, MemErrorKind::Unaligned),
            }));
        }
        let pa = match ctx {
            Some(ctx) => match ctx.translate(
                va,
                if is_store {
                    Access::Write
                } else {
                    Access::Read
                },
                total as u64,
            ) {
                Ok(translation) => translation.pa,
                Err(error) => return Some(Err(SystemTrap::MemoryFault { pc, error })),
            },
            None => va,
        };

        if is_store {
            let v1 = if is_64 {
                self.state().xr(rt)
            } else {
                self.state().wr(rt) as u64
            };
            let v2 = if is_64 {
                self.state().xr(rt2)
            } else {
                self.state().wr(rt2) as u64
            };
            let mut bytes = [0u8; 16];
            if is_64 {
                bytes[..8].copy_from_slice(&v1.to_le_bytes());
                bytes[8..16].copy_from_slice(&v2.to_le_bytes());
            } else {
                bytes[..4].copy_from_slice(&(v1 as u32).to_le_bytes());
                bytes[4..8].copy_from_slice(&(v2 as u32).to_le_bytes());
            }
            let success = match ctx {
                Some(ctx) => {
                    let reserved = ctx.monitor.take_value(self.gic_cpu() as usize, pa, total);
                    let written = match reserved {
                        Some((gens, old)) => match ctx.write_checked(
                            pa,
                            &bytes[..total as usize],
                            gens,
                            old.as_ref(),
                        ) {
                            Ok(written) => written,
                            Err(error) => {
                                return Some(Err(SystemTrap::MemoryFault { pc, error }));
                            }
                        },
                        None => false,
                    };
                    ctx.monitor.note(written);
                    written
                }
                None => {
                    let success = self.state().exclusive_valid
                        && self.state().exclusive_addr == va
                        && self.state().exclusive_size == total;
                    if success {
                        let result = if is_64 {
                            mem.write_u64(va, v1)
                                .and_then(|()| mem.write_u64(va + 8, v2))
                        } else {
                            mem.write_u32(va, v1 as u32)
                                .and_then(|()| mem.write_u32(va + 4, v2 as u32))
                        };
                        if let Err(error) = result {
                            return Some(Err(SystemTrap::MemoryFault { pc, error }));
                        }
                    }
                    success
                }
            };
            if success {
                self.state_mut().exclusive_valid = false;
            }
            if rs != 31 {
                self.state_mut().set_xr(rs, if success { 0 } else { 1 });
            }
            self.retire(pc);
            return Some(Ok(()));
        }

        // Load pair: read the 16 (or 8) bytes and the generations under one page lock.
        let (values, gens) = match ctx {
            Some(ctx) => match ctx.snapshot16(pa) {
                Ok(snapshot) => snapshot,
                Err(error) => return Some(Err(SystemTrap::MemoryFault { pc, error })),
            },
            None => {
                let mut bytes = [0u8; 16];
                let result = if is_64 {
                    mem.read_u64(va).and_then(|a| {
                        mem.read_u64(va + 8).map(|b| {
                            bytes[..8].copy_from_slice(&a.to_le_bytes());
                            bytes[8..].copy_from_slice(&b.to_le_bytes());
                        })
                    })
                } else {
                    mem.read_u32(va).and_then(|a| {
                        mem.read_u32(va + 4).map(|b| {
                            bytes[..4].copy_from_slice(&a.to_le_bytes());
                            bytes[4..8].copy_from_slice(&b.to_le_bytes());
                        })
                    })
                };
                if let Err(error) = result {
                    return Some(Err(SystemTrap::MemoryFault { pc, error }));
                }
                (bytes, (0, 0))
            }
        };
        let v1 = if is_64 {
            u64::from_le_bytes(values[..8].try_into().unwrap())
        } else {
            u32::from_le_bytes(values[..4].try_into().unwrap()) as u64
        };
        let v2 = if is_64 {
            u64::from_le_bytes(values[8..].try_into().unwrap())
        } else {
            u32::from_le_bytes(values[4..8].try_into().unwrap()) as u64
        };
        if rt != 31 {
            self.state_mut().set_xr(rt, v1);
        }
        if rt2 != 31 {
            self.state_mut().set_xr(rt2, v2);
        }
        if let Some(ctx) = ctx {
            ctx.monitor
                .load_value(self.gic_cpu() as usize, pa, total, gens, Some(values));
        }
        let state = self.state_mut();
        state.exclusive_addr = va;
        state.exclusive_value = v1;
        state.exclusive_size = total;
        state.exclusive_valid = true;
        self.exclusive_pair_high = v2;
        self.retire(pc);
        Some(Ok(()))
    }

    /// Execute one single-register exclusive through the machine-wide monitor.
    ///
    /// The load records a snapshot of the value and the page generations, and the store
    /// re-checks those generations and writes in one page-locked critical section. A plain
    /// store from either vCPU bumps the generation, which breaks the reservation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_exclusive_single(
        &mut self,
        inst: &Inst,
        _mem: &mut impl Memory,
        ctx: &StepContext<'_>,
        rt: u8,
        rs: u8,
        rn: u8,
        size: u8,
        load: bool,
        vector: bool,
    ) -> Result<(), SystemTrap> {
        let cpu = self.gic_cpu() as usize;
        let result = exec_exclusive_single(
            self.state_mut(),
            ctx.state,
            ctx.memory,
            ctx.monitor,
            cpu,
            inst.addr,
            rt,
            rs,
            rn,
            size,
            load,
            vector,
        );
        if result.is_ok() {
            self.sysregs_mut().advance_counter();
        }
        result
    }

    /// Execute an LSE atomic read-modify-write as one page-locked critical section.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_atomic_system(
        &mut self,
        inst: &Inst,
        ctx: &StepContext<'_>,
        rs: u8,
        rt: u8,
        rn: u8,
        size: u8,
        op: AtomicOp,
    ) -> Result<(), SystemTrap> {
        let pc = inst.addr;
        let va = self.state().xr_sp(rn);
        let pair = op == AtomicOp::Casp;
        let total = if pair { size.saturating_mul(2) } else { size };
        if !matches!(total, 1 | 2 | 4 | 8 | 16) || !aligned(va, total as u64) {
            return Err(SystemTrap::MemoryFault {
                pc,
                error: MemError::new(va, MemErrorKind::Unaligned),
            });
        }
        let pa = ctx
            .translate(va, Access::Write, total as u64)
            .map_err(|error| SystemTrap::MemoryFault { pc, error })?
            .pa;
        if !ctx.memory.ram().contains(pa, total as u64) {
            return Err(SystemTrap::MemoryFault {
                pc,
                error: MemError::new(va, MemErrorKind::Unmapped),
            });
        }

        let bits = size as u32 * 8;
        let mask = mask(size);
        if pair {
            let expected1 = self.state().xr(rs) & mask;
            let expected2 = self.state().xr((rs + 1) & 31) & mask;
            let new1 = self.state().xr(rt) & mask;
            let new2 = self.state().xr((rt + 1) & 31) & mask;
            let result = ctx
                .memory
                .ram()
                .update(pa, total as usize, |bytes, _generations| {
                    let old1 = le(&bytes[..size as usize]) & mask;
                    let old2 = le(&bytes[size as usize..(size as usize) * 2]) & mask;
                    let matched = old1 == expected1 && old2 == expected2;
                    if matched {
                        bytes[..size as usize]
                            .copy_from_slice(&new1.to_le_bytes()[..size as usize]);
                        bytes[size as usize..(size as usize) * 2]
                            .copy_from_slice(&new2.to_le_bytes()[..size as usize]);
                    }
                    ((old1, old2), matched)
                });
            let ((old1, old2), _) = match result {
                Ok(value) => value,
                Err(error) => return Err(SystemTrap::MemoryFault { pc, error }),
            };
            if rs != 31 {
                self.state_mut().set_xr(rs, old1);
            }
            if ((rs + 1) & 31) != 31 {
                self.state_mut().set_xr((rs + 1) & 31, old2);
            }
            self.retire(pc);
            return Ok(());
        }

        let operand = self.state().xr(rs) & mask;
        let source = if op == AtomicOp::Cas {
            self.state().xr(rt) & mask
        } else {
            operand
        };
        let result = ctx
            .memory
            .ram()
            .update(pa, size as usize, |bytes, _generations| {
                let old = le(bytes) & mask;
                let new_value = match op {
                    AtomicOp::Cas => {
                        if old == operand {
                            source
                        } else {
                            old
                        }
                    }
                    AtomicOp::Add => old.wrapping_add(operand) & mask,
                    AtomicOp::Clr => old & !operand & mask,
                    AtomicOp::Set => old | operand,
                    AtomicOp::Eor => old ^ operand,
                    AtomicOp::Swp => operand,
                    AtomicOp::SMax => {
                        (sign_extend(old, bits).max(sign_extend(operand, bits)) as u64) & mask
                    }
                    AtomicOp::SMin => {
                        (sign_extend(old, bits).min(sign_extend(operand, bits)) as u64) & mask
                    }
                    AtomicOp::UMax => old.max(operand) & mask,
                    AtomicOp::UMin => old.min(operand) & mask,
                    AtomicOp::Casp => old,
                };
                let changed = op == AtomicOp::Cas && old != operand;
                if !changed {
                    bytes.copy_from_slice(&new_value.to_le_bytes()[..size as usize]);
                }
                (old, !changed)
            });
        let (old, _) = match result {
            Ok(value) => value,
            Err(error) => return Err(SystemTrap::MemoryFault { pc, error }),
        };
        if op == AtomicOp::Cas {
            if rs != 31 {
                self.state_mut().set_xr(rs, old);
            }
        } else if rt != 31 {
            self.state_mut().set_xr(rt, old);
        }
        self.retire(pc);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn single_exclusive_parse_matches_the_decoder() {
        let mut checked = 0;
        for size in 0..4u32 {
            for flags in 0..8u32 {
                // L (22), o0 (15) and the reserved o1/o2 bits through `flags`.
                let (load, o0, odd) = (flags & 1, (flags >> 1) & 1, flags >> 2);
                for (rs, rn, rt) in [(0u32, 1u32, 2u32), (31, 31, 31), (5, 31, 0), (17, 3, 30)] {
                    let mut word = (size << 30)
                        | 0x0800_0000
                        | (load << 22)
                        | (rs << 16)
                        | (o0 << 15)
                        | (0x1F << 10)
                        | (rn << 5)
                        | rt;
                    if odd == 1 {
                        word |= 1 << 21; // a pair form
                    }
                    let fast = super::single_exclusive_fields(word);
                    let decoded = match decode(word, 0x1000, &Persona::baseline()).op {
                        Op::LoadStoreExclusive {
                            rt,
                            rs,
                            rn,
                            size,
                            load,
                            pair: false,
                            vector: false,
                            ..
                        } => Some((rt, rs, rn, size, load)),
                        _ => None,
                    };
                    if odd == 1 {
                        assert_eq!(fast, None, "{word:#010x}");
                    } else {
                        assert_eq!(fast, decoded, "{word:#010x}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 4 * 4 * 4);
        // Rt2 != 31 and the LDAR/STLR (o2 = 1) class are not this form.
        assert_eq!(
            super::single_exclusive_fields(0xC85F_7C00 & !(1 << 10)),
            None
        );
        assert_eq!(super::single_exclusive_fields(0xC8DF_FC00), None);
    }

    /// A store-exclusive fails when the reserved bytes changed even though the page
    /// generation did not (a store that bypassed the page lock, like an inline JIT store on
    /// another host thread), and succeeds when they are unchanged.
    #[test]
    fn store_exclusive_rechecks_the_loaded_value() {
        let memory = SystemMemory::new(0x4000_0000, 0x1000);
        let pa = 0x4000_0100;
        memory.ram().write_u64(pa, 5).unwrap();
        let (value, gens) = snapshot8_in(&memory, pa, 8).unwrap();
        let mut observed = [0u8; 16];
        observed[..8].copy_from_slice(&value.to_le_bytes());
        let host = memory.ram().page_host_ptr(pa).unwrap();
        // SAFETY: an aligned 8-byte store into the live page, bypassing the lock.
        unsafe { (host.add(0x100) as *mut u64).write_volatile(6) };
        let written =
            write_checked_in(&memory, pa, &7u64.to_le_bytes(), gens, Some(&observed)).unwrap();
        assert!(!written, "the value changed behind the generation check");
        assert_eq!(memory.ram().read_u64(pa).unwrap(), 6);
        let (value, gens) = snapshot8_in(&memory, pa, 8).unwrap();
        observed[..8].copy_from_slice(&value.to_le_bytes());
        let written =
            write_checked_in(&memory, pa, &7u64.to_le_bytes(), gens, Some(&observed)).unwrap();
        assert!(written);
        assert_eq!(memory.ram().read_u64(pa).unwrap(), 7);
    }

    use super::*;
    use rox_mem::FlatMemory;

    #[test]
    fn ldxp_then_stxp_round_trips() {
        let mut cpu = ArmCpu::new(0);
        cpu.state_mut().pc = 0;
        cpu.state_mut().set_xr(6, 0x1000);
        let mut mem = FlatMemory::new(0x2000);
        mem.write_u64(0x1000, 0x1111).unwrap();
        mem.write_u64(0x1008, 0x2222).unwrap();

        // ldxp x0, x1, [x6]
        cpu.exec_exclusive_pair(0xC87F_04C0, &mut mem, None)
            .unwrap()
            .unwrap();
        assert_eq!(cpu.state().xr(0), 0x1111);
        assert_eq!(cpu.state().xr(1), 0x2222);

        cpu.state_mut().set_xr(0, 0x3333);
        cpu.state_mut().set_xr(1, 0x4444);
        // stxp w7, x0, x1, [x6]
        cpu.exec_exclusive_pair(0xC827_04C0, &mut mem, None)
            .unwrap()
            .unwrap();
        assert_eq!(cpu.state().xr(7), 0);
        assert_eq!(mem.read_u64(0x1000).unwrap(), 0x3333);
        assert_eq!(mem.read_u64(0x1008).unwrap(), 0x4444);
    }

    #[test]
    fn stxp_without_monitor_fails_cleanly() {
        let mut cpu = ArmCpu::new(0);
        cpu.state_mut().set_xr(6, 0x1000);
        cpu.state_mut().set_xr(0, 0x55);
        cpu.state_mut().set_xr(1, 0x66);
        let mut mem = FlatMemory::new(0x2000);
        cpu.exec_exclusive_pair(0xC827_04C0, &mut mem, None)
            .unwrap()
            .unwrap();
        assert_eq!(cpu.state().xr(7), 1);
        assert_eq!(mem.read_u64(0x1000).unwrap(), 0);
    }

    #[test]
    fn monitor_allows_one_reservation_per_address() {
        let monitor = GlobalMonitor::new();
        monitor.load(0, 0x1000, 8, (1, 1));
        monitor.load(1, 0x1000, 8, (1, 1));
        assert_eq!(monitor.reservation(0), None, "the newer load owns it");
        assert_eq!(monitor.reservation(1), Some((0x1000, 8)));
        assert!(
            !monitor.store(0, 0x1000, 8, (1, 1)),
            "CPU 0 lost the monitor"
        );
        assert!(monitor.store(1, 0x1000, 8, (1, 1)));
        assert_eq!(monitor.reservation(1), None);
    }

    #[test]
    fn monitor_rejects_stale_and_wrong_size_stores() {
        let monitor = GlobalMonitor::new();
        monitor.load(0, 0x2000, 8, (7, 8));
        assert!(!monitor.store(0, 0x2000, 4, (7, 8)));
        monitor.load(0, 0x2000, 8, (7, 8));
        assert!(!monitor.store(0, 0x2004, 8, (7, 8)));
        monitor.load(0, 0x2000, 8, (7, 8));
        assert!(!monitor.store(0, 0x2000, 8, (7, 9)));
        monitor.load(0, 0x2000, 8, (7, 8));
        assert!(monitor.store(0, 0x2000, 8, (7, 8)));
        assert!(!monitor.store(0, 0x2000, 8, (7, 8)), "consumed");
        assert_eq!(monitor.stats(), (1, 4));
    }

    #[test]
    fn different_cpus_hold_different_addresses() {
        let monitor = GlobalMonitor::new();
        monitor.load(0, 0x3000, 8, (1, 1));
        monitor.load(1, 0x4000, 8, (2, 2));
        assert!(monitor.store(1, 0x4000, 8, (2, 2)));
        assert!(monitor.store(0, 0x3000, 8, (1, 1)));
        assert!(monitor.reservation(0).is_none());
        assert!(monitor.reservation(1).is_none());
    }
}
