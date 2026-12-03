//! Guest physical and translated memory: RAM plus the MMIO bus.
//!
//! [`SystemMemory`] is the shared machine memory. It is split into three independently
//! locked pieces so vCPUs can run concurrently:
//!
//! - `ram`: a [`SharedRam`] with one mutex per 4 KiB page (see `shared_ram`). Reads and
//!   writes need only the lock of the page they touch, so two vCPUs working on different
//!   pages genuinely overlap. Guest RAM is the only state a hot guest loop touches.
//! - `bus`: the [`MmioBus`] behind one mutex. Device register state stays a plain
//!   `&mut self` state machine, and the mutex gives it the per-device serialization it had
//!   before; MMIO is rare relative to RAM, so one lock is enough.
//! - `regime`: the stage-1 configuration last published by a vCPU. Every vCPU also has its
//!   own [`CpuMemState`] and runs through a [`CpuMemory`] view that carries that vCPU's
//!   `Mmu` and fault slot, so two vCPUs can execute with different page tables and at
//!   different exception levels at the same time.
//!
//! `regime` exists for the machine-level `read`/`write`/`fetch` API and for tests; the
//! executors always use a per-vCPU view.
//!
//! When stage-1 translation is enabled, every access goes through the vCPU's own TLB,
//! walking the guest's tables only on a miss, and the resulting physical address is served by
//! the same RAM/MMIO path. Instruction fetch checks XN and is otherwise read-only. A guest
//! `TLBI` is decoded into a [`TlbInvalidate`]: whole-TLB forms bump the machine epoch,
//! while VA/ASID forms are appended to a sequence-numbered journal that every vCPU replays
//! before its next translation, so only the matching cached entries are dropped. Without a
//! TLBI a cached entry stays visible (the architectural behaviour).
//!
//! Translation faults are exposed through [`CpuMemory::take_fault`]; the machine loop turns
//! them into `DataAbort`/`InstructionAbort` traps with `FAR_EL1` and `ESR_EL1`.

use core::cell::{Cell, RefCell};
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use rox_devices::{AccessSize, MmioBus, MmioError, MmioErrorKind};
use rox_mem::{MemError, MemErrorKind, Memory};

use crate::mmu::{
    Access, FaultKind, Mmu, MmuConfig, MmuFault, PAGE_SIZE, Tlb, TlbInvalidate, Translation,
};
use crate::shared_ram::SharedRam;

/// Capacity of the fine-grained TLB invalidation ring.
///
/// Every vCPU replays the records it has not seen before its next translation. The ring is
/// far deeper than the number of pending records a running vCPU can accumulate, but if a
/// powered-off vCPU falls behind and a record is overwritten the replay conservatively flushes
/// its whole TLB before applying the surviving records.
const INVALIDATION_RING: usize = 64;

/// Wakeup channel for the host-thread device poller.
///
/// The poller thread owns the console input queue and the virtio-blk queue, so it must be
/// independent of every vCPU thread. Guest MMIO writes (a UART control write or a virtio
/// queue kick) call [`DeviceWakeup::notify`]; the poller waits on the condvar with a short
/// timeout so host-side input queued between runs is still serviced without a busy loop.
#[derive(Debug, Default)]
pub struct DeviceWakeup {
    sequence: Mutex<u64>,
    changed: Condvar,
}

impl DeviceWakeup {
    /// Wake the device poller.
    pub fn notify(&self) {
        let mut sequence = self.sequence.lock().unwrap();
        *sequence = sequence.wrapping_add(1);
        self.changed.notify_all();
    }

    /// Current wakeup sequence.
    pub fn sequence(&self) -> u64 {
        *self.sequence.lock().unwrap()
    }

    /// Wait until the sequence differs from `seen`, or until `timeout` elapses.
    ///
    /// Returns the observed sequence. A notification that arrives between the caller's
    /// previous poll and this wait makes the wait return immediately, so no wakeup is lost.
    pub fn wait_for_change(&self, seen: u64, timeout: Duration) -> u64 {
        let guard = self.sequence.lock().unwrap();
        if *guard != seen {
            return *guard;
        }
        let (guard, _) = self
            .changed
            .wait_timeout_while(guard, timeout, |sequence| *sequence == seen)
            .unwrap();
        *guard
    }
}

/// The fine-grained `TLBI` records that every vCPU has not necessarily applied yet.
///
/// It is a sequence-numbered ring: [`SystemMemory::publish_invalidation`] appends a record
/// and [`SystemMemory::replay_invalidations`] applies the records a vCPU missed, so a
/// `TLBI VAE1` on one vCPU drops exactly the matching translation on every vCPU without
/// discarding the rest of their TLBs. Records are published under this mutex and the
/// sequence number is stored with release ordering, so a vCPU that observes the new sequence
/// also observes the record.
#[derive(Debug)]
struct InvalidationJournal {
    /// Sequence number of the next record to publish.
    next_seq: u64,
    /// Sequence number of the oldest record still in the ring; a vCPU below this must flush
    /// its whole TLB because the record it needed was overwritten.
    drained_seq: u64,
    ring: [Option<TlbInvalidate>; INVALIDATION_RING],
    /// Number of times a record reused the slot of an older one (ring wrap).
    wrapped: u64,
}

impl Default for InvalidationJournal {
    fn default() -> Self {
        InvalidationJournal {
            next_seq: 0,
            drained_seq: 0,
            ring: [None; INVALIDATION_RING],
            wrapped: 0,
        }
    }
}

impl InvalidationJournal {
    fn push(&mut self, record: TlbInvalidate) {
        let slot = (self.next_seq % INVALIDATION_RING as u64) as usize;
        if self.next_seq >= INVALIDATION_RING as u64 {
            self.wrapped = self.wrapped.wrapping_add(1);
        }
        self.ring[slot] = Some(record);
        self.next_seq = self.next_seq.wrapping_add(1);
        self.drained_seq = self.next_seq.saturating_sub(INVALIDATION_RING as u64);
    }
}

/// Counts of guest `TLBI` instructions by decoded form.
///
/// `global` counts the whole-TLB forms and any machine-level invalidation request;
/// `va`/`asid` count the fine-grained forms; `unsupported` counts forms the model does
/// not decode (they take the global fallback). `ring_wraps` counts records that reused a
/// ring slot and `overflow_flushes` counts the whole-TLB flushes a replay needed because a
/// vCPU had fallen more than [`INVALIDATION_RING`] records behind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlbInvalidationStats {
    /// Whole-TLB invalidations.
    pub global: u64,
    /// VA-scoped invalidations (`VAE1`/`VAAE1`/`VALE1`/`VAALE1`).
    pub va: u64,
    /// ASID-scoped invalidations (`ASIDE1`).
    pub asid: u64,
    /// TLBI forms that took the global fallback.
    pub unsupported: u64,
    /// Ring slots reused by a newer record.
    pub ring_wraps: u64,
    /// A replay that had to flush the whole TLB because its record was overwritten.
    pub overflow_flushes: u64,
}

/// Physical and translated memory of the machine, shared by every vCPU.
#[derive(Debug)]
pub struct SystemMemory {
    ram: SharedRam,
    bus: Mutex<MmioBus>,
    /// Stage-1 regime published by the machine-level API (the executors use per-vCPU views).
    regime: Mutex<PublishedRegime>,
    fault: Mutex<Option<MmuFault>>,
    /// Machine translation-control word: the high 32 bits are the global epoch and the low
    /// 32 bits are the published fine-grained invalidation sequence. A per-vCPU TLB compares
    /// this one atomic on each translation; if it changed, it discards its entries when the
    /// epoch advanced and replays the journal records it has not applied. A plain TTBR/ASID
    /// switch needs no update because entries are tagged by the full TTBR value.
    control: AtomicU64,
    /// Fine-grained invalidation records shared by every vCPU.
    invalidations: Mutex<InvalidationJournal>,
    /// Machine-wide invalidation counters (see [`TlbInvalidationStats`]).
    global_invalidations: AtomicU64,
    va_invalidations: AtomicU64,
    asid_invalidations: AtomicU64,
    unsupported_invalidations: AtomicU64,
    /// Replays that had to flush a whole TLB because the ring had overwritten a record.
    overflow_flushes: AtomicU64,
    /// Wakeup channel for the dedicated device-polling thread.
    device_wakeup: DeviceWakeup,
}

#[derive(Clone, Copy, Debug)]
struct PublishedRegime {
    mmu: Mmu,
}

impl Default for PublishedRegime {
    fn default() -> Self {
        PublishedRegime { mmu: Mmu::new() }
    }
}

impl SystemMemory {
    /// Create a machine memory with `ram_size` zero-filled bytes at `ram_base` and no devices.
    pub fn new(ram_base: u64, ram_size: u64) -> Self {
        let len = usize::try_from(ram_size).unwrap_or(0);
        SystemMemory {
            ram: SharedRam::new(ram_base, len),
            bus: Mutex::new(MmioBus::new()),
            regime: Mutex::new(PublishedRegime::default()),
            fault: Mutex::new(None),
            control: AtomicU64::new(0),
            invalidations: Mutex::new(InvalidationJournal::default()),
            global_invalidations: AtomicU64::new(0),
            va_invalidations: AtomicU64::new(0),
            asid_invalidations: AtomicU64::new(0),
            unsupported_invalidations: AtomicU64::new(0),
            overflow_flushes: AtomicU64::new(0),
            device_wakeup: DeviceWakeup::default(),
        }
    }

    /// Map CFI flash banks. Physical reads, writes and instruction fetches that miss RAM and
    /// fall inside a bank are served by it (firmware executes in place from flash). Returns
    /// false if flash was already mapped.
    pub fn set_flash(&self, flash: std::sync::Arc<crate::pflash::Pflash>) -> bool {
        self.ram.set_flash(flash)
    }

    /// The mapped flash banks, if any.
    pub fn flash(&self) -> Option<&std::sync::Arc<crate::pflash::Pflash>> {
        self.ram.flash()
    }

    fn flash_contains(&self, pa: u64, len: u64) -> bool {
        self.ram
            .flash()
            .is_some_and(|flash| flash.contains(pa, len))
    }

    /// The RAM region.
    pub fn ram(&self) -> &SharedRam {
        &self.ram
    }

    /// The RAM region, mutably (used by loaders and page-table construction).
    pub fn ram_mut(&mut self) -> &mut SharedRam {
        &mut self.ram
    }

    /// The MMIO bus, locked. Device access is serialized by this mutex.
    pub fn bus(&self) -> MutexGuard<'_, MmioBus> {
        self.bus.lock().unwrap()
    }

    /// The MMIO bus, mutably without taking the lock (used to register devices and by tests
    /// that own the whole machine).
    pub fn bus_mut(&mut self) -> &mut MmioBus {
        self.bus.get_mut().unwrap()
    }

    /// Install a stage-1 translation configuration in the published regime.
    pub fn set_mmu(&self, config: MmuConfig) {
        let mut regime = self.regime.lock().unwrap();
        regime.mmu.configure(config);
    }

    /// Select the exception level used for the published regime's permission checks.
    pub fn set_el(&self, el: u8) {
        let mut regime = self.regime.lock().unwrap();
        regime.mmu.set_el(el);
    }

    /// The exception level of the published regime.
    pub fn el(&self) -> u8 {
        self.regime.lock().unwrap().mmu.el()
    }

    /// Bump the translation epoch, invalidating every cached translation.
    pub fn invalidate_translations(&self) {
        self.control.fetch_add(1 << 32, Ordering::Relaxed);
    }

    /// Current translation epoch.
    pub fn translation_epoch(&self) -> u64 {
        self.control.load(Ordering::Relaxed) >> 32
    }

    /// Current machine translation-control word (epoch in the high half, fine-grained
    /// invalidation sequence in the low half).
    pub fn translation_control(&self) -> u64 {
        self.control.load(Ordering::Relaxed)
    }

    /// Sequence number of the last published fine-grained invalidation record.
    pub fn invalidation_seq(&self) -> u64 {
        self.control.load(Ordering::Relaxed) & 0xffff_ffff
    }

    /// Apply a decoded guest `TLBI` on behalf of the vCPU that executed it.
    ///
    /// Whole-TLB forms bump the translation epoch, which every vCPU observes with the
    /// existing one-atomic-load fast path. Fine-grained forms are published to the journal,
    /// where each vCPU drops only the matching cached entries.
    pub(crate) fn apply_invalidation(&self, invalidation: TlbInvalidate) {
        match invalidation {
            TlbInvalidate::All => {
                self.global_invalidations.fetch_add(1, Ordering::Relaxed);
                self.invalidate_translations();
            }
            TlbInvalidate::Unsupported => {
                self.unsupported_invalidations
                    .fetch_add(1, Ordering::Relaxed);
                self.invalidate_translations();
            }
            TlbInvalidate::Va {
                va,
                asid,
                leaf_only,
            } => self.invalidate_va(va, asid, leaf_only),
            TlbInvalidate::Asid { asid } => self.invalidate_asid(asid),
        }
    }

    /// Invalidate the cached translation covering `va`, optionally only for one ASID and
    /// optionally only for a 4 KiB last-level leaf.
    ///
    /// The record is visible to every vCPU before its next translation: the publishing vCPU
    /// includes itself, so the invalidation takes effect no later than the next instruction.
    pub fn invalidate_va(&self, va: u64, asid: Option<u16>, leaf_only: bool) {
        self.va_invalidations.fetch_add(1, Ordering::Relaxed);
        self.publish_invalidation(TlbInvalidate::Va {
            va,
            asid,
            leaf_only,
        });
    }

    /// Invalidate every cached translation tagged with `asid`.
    pub fn invalidate_asid(&self, asid: u16) {
        self.asid_invalidations.fetch_add(1, Ordering::Relaxed);
        self.publish_invalidation(TlbInvalidate::Asid { asid });
    }

    fn publish_invalidation(&self, record: TlbInvalidate) {
        let mut journal = self.invalidations.lock().unwrap();
        journal.push(record);
        let seq = journal.next_seq;
        // Publish while still holding the journal lock. Two publishers must not be able to
        // install their sequence numbers out of order: if a later record's sequence were
        // overwritten by an earlier publisher's retry, a vCPU whose applied sequence equals
        // the stale value would never replay the later record. Holding the lock serialises
        // publishers, so the sequence only moves forward; the CAS loop remains to preserve a
        // concurrent whole-TLB epoch bump.
        let mut current = self.control.load(Ordering::Relaxed);
        loop {
            let epoch = current & 0xffff_ffff_0000_0000;
            let next = epoch | (seq as u32 as u64);
            match self.control.compare_exchange_weak(
                current,
                next,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        drop(journal);
    }

    /// Synchronise a per-vCPU TLB with the machine translation-control word.
    ///
    /// The epoch half discards every entry when it advanced (a whole-TLB flush); the
    /// sequence half replays the fine-grained records the vCPU has not applied. The caller
    /// only enters here after the single control-word compare failed, so the hot path pays
    /// nothing for the journal mutex below.
    #[cold]
    #[inline(never)]
    pub(crate) fn sync_translations(&self, tlb: &mut Tlb, control: u64) {
        if (tlb.control() >> 32) != (control >> 32) {
            tlb.clear();
        }
        if tlb.pending() != control as u32 {
            self.replay_invalidations(tlb);
        }
        tlb.set_control(control);
    }

    /// Apply every fine-grained invalidation record this TLB has not seen yet.
    ///
    /// Called by the owning vCPU from the cold synchronisation path whenever the published
    /// sequence changed. Records are idempotent, so a record applied twice is harmless.
    #[cold]
    #[inline(never)]
    pub(crate) fn replay_invalidations(&self, tlb: &mut Tlb) {
        let journal = self.invalidations.lock().unwrap();
        let mut seq = u64::from(tlb.pending());
        if seq < journal.drained_seq {
            // The record this vCPU needed has been overwritten; the only safe reconstruction
            // is a whole-TLB flush, followed by the records that still survive.
            tlb.clear();
            self.overflow_flushes.fetch_add(1, Ordering::Relaxed);
            seq = journal.drained_seq;
        }
        while seq < journal.next_seq {
            match journal.ring[(seq % INVALIDATION_RING as u64) as usize] {
                Some(TlbInvalidate::All | TlbInvalidate::Unsupported) => tlb.clear(),
                Some(TlbInvalidate::Va {
                    va,
                    asid,
                    leaf_only,
                }) => {
                    tlb.invalidate_va(va, asid, leaf_only);
                }
                Some(TlbInvalidate::Asid { asid }) => {
                    tlb.invalidate_asid(asid);
                }
                None => {}
            }
            seq += 1;
        }
        tlb.set_pending(journal.next_seq as u32);
    }

    /// Hand `apply` the fine-grained `TLBI` records published after sequence number
    /// `applied`, oldest first, and return whether none was missed plus the sequence number
    /// to pass next time.
    ///
    /// This is the journal replay for a translation cache other than the per-vCPU [`Tlb`]
    /// (the system JIT's inline TLB). `false` means a record the caller needed has been
    /// overwritten: it must drop everything it caches (the surviving records were still
    /// handed over, which is harmless).
    pub(crate) fn invalidations_since(
        &self,
        applied: u32,
        mut apply: impl FnMut(TlbInvalidate),
    ) -> (bool, u32) {
        let journal = self.invalidations.lock().unwrap();
        let mut seq = u64::from(applied);
        let complete = seq >= journal.drained_seq && seq <= journal.next_seq;
        if !complete {
            seq = journal.drained_seq;
        }
        while seq < journal.next_seq {
            if let Some(record) = journal.ring[(seq % INVALIDATION_RING as u64) as usize] {
                apply(record);
            }
            seq += 1;
        }
        (complete, journal.next_seq as u32)
    }

    pub fn invalidation_stats(&self) -> TlbInvalidationStats {
        TlbInvalidationStats {
            global: self.global_invalidations.load(Ordering::Relaxed),
            va: self.va_invalidations.load(Ordering::Relaxed),
            asid: self.asid_invalidations.load(Ordering::Relaxed),
            unsupported: self.unsupported_invalidations.load(Ordering::Relaxed),
            ring_wraps: self.invalidations.lock().unwrap().wrapped,
            overflow_flushes: self.overflow_flushes.load(Ordering::Relaxed),
        }
    }

    /// Wakeup channel used by the dedicated host-thread device poller.
    pub fn device_wakeup(&self) -> &DeviceWakeup {
        &self.device_wakeup
    }

    /// Current stage-1 translation configuration of the published regime.
    pub fn mmu_config(&self) -> MmuConfig {
        self.regime.lock().unwrap().mmu.config()
    }

    /// Whether stage-1 translation is enabled in the published regime.
    pub fn mmu_enabled(&self) -> bool {
        self.regime.lock().unwrap().mmu.enabled()
    }

    /// Take the most recent translation fault recorded by the machine-level view.
    pub fn take_fault(&self) -> Option<MmuFault> {
        self.fault.lock().unwrap().take()
    }

    /// Discard any pending translation fault.
    pub fn clear_fault(&self) {
        *self.fault.lock().unwrap() = None;
    }

    pub(crate) fn physical_read(&self, pa: u64, buf: &mut [u8]) -> Result<(), MemError> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.ram.contains(pa, buf.len() as u64) {
            return self.ram.read(pa, buf);
        }
        if let Some(flash) = self.ram.flash()
            && flash.read(pa, buf).is_some()
        {
            return Ok(());
        }
        let size = AccessSize::from_len(buf.len())
            .ok_or_else(|| MemError::new(pa, MemErrorKind::BadAddress))?;
        let value = self.bus().read(pa, size).map_err(Self::mmio_err)?;
        let bytes = value.to_le_bytes();
        buf.copy_from_slice(&bytes[..buf.len()]);
        Ok(())
    }

    pub(crate) fn physical_write(&self, pa: u64, buf: &[u8]) -> Result<(), MemError> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.ram.contains(pa, buf.len() as u64) {
            return self.ram.write(pa, buf);
        }
        if let Some(flash) = self.ram.flash()
            && flash.write(pa, buf).is_some()
        {
            return Ok(());
        }
        let size = AccessSize::from_len(buf.len())
            .ok_or_else(|| MemError::new(pa, MemErrorKind::BadAddress))?;
        let mut bytes = [0u8; 8];
        bytes[..buf.len()].copy_from_slice(buf);
        self.bus()
            .write(pa, size, u64::from_le_bytes(bytes))
            .map_err(Self::mmio_err)?;
        // A guest UART/virtio register write can make the device want service (for example
        // a virtio queue kick). Wake the dedicated poller instead of waiting for its
        // timeout. RAM stores never take this path.
        self.device_wakeup.notify();
        Ok(())
    }

    pub(crate) fn physical_fetch(&self, pa: u64) -> Result<u32, MemError> {
        if self.ram.contains(pa, 4) {
            let mut bytes = [0u8; 4];
            self.ram.read(pa, &mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        } else if let Some(flash) = self.ram.flash()
            && pa & 3 == 0
            && flash.contains(pa, 4)
        {
            let mut bytes = [0u8; 4];
            flash.read(pa, &mut bytes);
            Ok(u32::from_le_bytes(bytes))
        } else {
            Err(MemError::new(pa, MemErrorKind::Permission))
        }
    }

    fn mmio_err(error: MmioError) -> MemError {
        let kind = match error.kind {
            MmioErrorKind::Unmapped => MemErrorKind::Unmapped,
            MmioErrorKind::Misaligned => MemErrorKind::Unaligned,
            MmioErrorKind::BadSize | MmioErrorKind::BadAddress => MemErrorKind::BadAddress,
            MmioErrorKind::Overlap => MemErrorKind::Other,
        };
        MemError::new(error.addr, kind)
    }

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

    fn note_physical_fault(&self, va: u64, instruction: bool, write: bool) {
        *self.fault.lock().unwrap() = Some(MmuFault {
            far: va,
            kind: FaultKind::Translation,
            level: 3,
            instruction,
            write,
        });
    }

    fn read_with(&self, mmu: Mmu, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        if buf.is_empty() {
            return Ok(());
        }
        if !mmu.enabled() {
            return self.physical_read(addr, buf);
        }
        let mut done = 0usize;
        while done < buf.len() {
            let va = addr.wrapping_add(done as u64);
            let page_left = (PAGE_SIZE - (va & (PAGE_SIZE - 1))) as usize;
            let chunk = core::cmp::min(buf.len() - done, page_left);
            let translation = match mmu.translate(self.ram(), va, Access::Read, chunk as u64) {
                Ok(translation) => translation,
                Err(fault) => {
                    *self.fault.lock().unwrap() = Some(fault);
                    return Err(Self::mem_error(fault));
                }
            };
            if let Err(error) = self.physical_read(translation.pa, &mut buf[done..done + chunk]) {
                self.note_physical_fault(va, false, false);
                return Err(error);
            }
            done += chunk;
        }
        Ok(())
    }

    fn write_with(&self, mmu: Mmu, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        if buf.is_empty() {
            return Ok(());
        }
        if !mmu.enabled() {
            return self.physical_write(addr, buf);
        }
        let mut done = 0usize;
        while done < buf.len() {
            let va = addr.wrapping_add(done as u64);
            let page_left = (PAGE_SIZE - (va & (PAGE_SIZE - 1))) as usize;
            let chunk = core::cmp::min(buf.len() - done, page_left);
            let translation = match mmu.translate(self.ram(), va, Access::Write, chunk as u64) {
                Ok(translation) => translation,
                Err(fault) => {
                    *self.fault.lock().unwrap() = Some(fault);
                    return Err(Self::mem_error(fault));
                }
            };
            if let Err(error) = self.physical_write(translation.pa, &buf[done..done + chunk]) {
                self.note_physical_fault(va, false, true);
                return Err(error);
            }
            done += chunk;
        }
        Ok(())
    }

    fn fetch_with(&self, mmu: Mmu, pc: u64) -> Result<u32, MemError> {
        if !mmu.enabled() {
            if self.ram.contains(pc, 4) || self.flash_contains(pc, 4) {
                return self.physical_fetch(pc);
            }
            self.note_physical_fault(pc, true, false);
            return Err(MemError::new(pc, MemErrorKind::Permission));
        }
        let translation = match mmu.translate(self.ram(), pc, Access::Execute, 4) {
            Ok(translation) => translation,
            Err(fault) => {
                *self.fault.lock().unwrap() = Some(fault);
                return Err(Self::mem_error(fault));
            }
        };
        let mut bytes = [0u8; 4];
        if let Err(error) = self.physical_read(translation.pa, &mut bytes) {
            self.note_physical_fault(pc, true, false);
            return Err(error);
        }
        Ok(u32::from_le_bytes(bytes))
    }
}

impl Memory for SystemMemory {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.clear_fault();
        let mmu = self.regime.lock().unwrap().mmu;
        self.read_with(mmu, addr, buf)
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.clear_fault();
        let mmu = self.regime.lock().unwrap().mmu;
        self.write_with(mmu, addr, buf)
    }

    fn fetch(&self, pc: u64) -> Result<u32, MemError> {
        self.clear_fault();
        let mmu = self.regime.lock().unwrap().mmu;
        self.fetch_with(mmu, pc)
    }
}

/// Per-vCPU stage-1 state: the vCPU's own translation regime and its last fault.
///
/// This lives in the vCPU (not in [`SystemMemory`]), which is what lets two vCPUs run
/// different processes (TTBR0/TTBR1), at different exception levels, at the same time.
#[derive(Debug)]
pub struct CpuMemState {
    mmu: Mmu,
    fault: Cell<Option<MmuFault>>,
    /// Regime changes observed by the vCPU (diagnostics and epoch bookkeeping).
    epoch: u64,
    /// One-page instruction cache: the last code page this vCPU fetched from, the page's
    /// write generation when it was copied, and the bytes. A page-generation change (any
    /// write by any vCPU, including self-modifying code) invalidates it, so code visibility
    /// is unchanged while the hot fetch path takes no lock at all.
    fetch: RefCell<FetchCache>,
    /// This vCPU's stage-1 TLB. Owned by the vCPU, so two vCPUs never share a translation
    /// entry and a hit takes no lock.
    tlb: RefCell<Tlb>,
    /// ASID reuse tracking for this vCPU's TTBR0/TTBR1 values.
    asids: AsidNamespace,
}

#[derive(Debug)]
struct FetchCache {
    page: u64,
    generation: u64,
    valid: bool,
    bytes: Vec<u8>,
}

/// The ASID namespace observed by one vCPU.
///
/// The TLB tags entries with the full TTBR (base plus ASID), so two address spaces can never
/// alias on the base address. This table adds the namespace bookkeeping the architecture
/// requires: when an ASID is assigned to a *different* TTBR base than the one it was last
/// seen with, the previous address space's entries for that ASID are dead and are dropped.
/// That is the ASID-reuse case a rollover produces when the guest starts handing out the
/// same numbers again.
///
/// The table is direct-mapped on the low eight ASID bits with an explicit tag, so a 16-bit
/// ASID either hits its own slot or replaces an unrelated one; a missed reuse is harmless
/// (the full-TTBR tag already prevents aliasing), it only leaves dead entries to age out.
#[derive(Debug)]
struct AsidNamespace {
    ttbr0_bases: [u64; ASID_SLOTS],
    ttbr0_tags: [u16; ASID_SLOTS],
    ttbr1_bases: [u64; ASID_SLOTS],
    ttbr1_tags: [u16; ASID_SLOTS],
    reuses: u64,
}

/// Slots in the per-vCPU ASID namespace table.
const ASID_SLOTS: usize = 256;

/// TTBR bits that select the translation table base, with the ASID field excluded.
///
/// BADDR[47:12] live in bits 47:12 and, with FEAT_LPA, BADDR[51:48] live in bits 5:2, so the
/// mask keeps both and drops the ASID (bits 63:48) and the CnP/SK64 control bits. A 52-bit PA
/// table is therefore not mistaken for a new address space.
const TTBR_BASE_MASK: u64 = 0x0000_ffff_ffff_f000 | 0x3c;

impl Default for AsidNamespace {
    fn default() -> Self {
        AsidNamespace {
            ttbr0_bases: [0; ASID_SLOTS],
            ttbr0_tags: [0; ASID_SLOTS],
            ttbr1_bases: [0; ASID_SLOTS],
            ttbr1_tags: [0; ASID_SLOTS],
            reuses: 0,
        }
    }
}

impl AsidNamespace {
    /// Record that `ttbr` was installed for `asid`. Returns `Some(previous_base)` when the
    /// ASID moved to a different base, which is an ASID reuse.
    fn observe(&mut self, ttbr1: bool, asid: u16, base: u64) -> Option<u64> {
        let slot = (asid as usize) & (ASID_SLOTS - 1);
        let (bases, tags) = if ttbr1 {
            (&mut self.ttbr1_bases, &mut self.ttbr1_tags)
        } else {
            (&mut self.ttbr0_bases, &mut self.ttbr0_tags)
        };
        let reuse = if tags[slot] == asid && bases[slot] != 0 && bases[slot] != base {
            self.reuses = self.reuses.wrapping_add(1);
            Some(bases[slot])
        } else {
            None
        };
        tags[slot] = asid;
        bases[slot] = base;
        reuse
    }
}

impl CpuMemState {
    /// A vCPU view with translation disabled.
    pub fn new() -> Self {
        CpuMemState {
            mmu: Mmu::new(),
            fault: Cell::new(None),
            epoch: 0,
            fetch: RefCell::new(FetchCache {
                page: 0,
                generation: 0,
                valid: false,
                bytes: alloc::vec![0u8; PAGE_SIZE as usize],
            }),
            tlb: RefCell::new(Tlb::new()),
            asids: AsidNamespace::default(),
        }
    }

    /// Install the vCPU's stage-1 configuration and exception level.
    ///
    /// Returns true when the regime changed. The common case -- no translation-register write
    /// and no exception-level change since the previous step -- is a compare-and-return, kept
    /// inlined into the executor's per-instruction loop; the invalidation work lives in a cold
    /// helper so it never bloats that loop.
    #[inline]
    /// Regime changes this vCPU has applied (bumped by every `set_regime` that changed
    /// anything, TTBR switches included).
    pub(crate) fn regime_epoch(&self) -> u64 {
        self.epoch
    }

    /// Forget the one-page instruction-fetch cache, so the next fetch re-reads RAM.
    ///
    /// The system JIT's inline TLB stores do not bump the page generation the cache keys on,
    /// so the dispatcher calls this before anything that fetches through it.
    pub(crate) fn invalidate_fetch_cache(&self) {
        self.fetch.borrow_mut().valid = false;
    }

    pub fn set_regime(&mut self, config: MmuConfig, el: u8) -> bool {
        if self.mmu.config() == config && self.mmu.el() == el {
            return false;
        }
        self.apply_regime(config, el);
        true
    }

    /// Apply a translation-regime change and invalidate the entries it makes stale.
    #[cold]
    #[inline(never)]
    fn apply_regime(&mut self, config: MmuConfig, el: u8) {
        let previous = self.mmu;
        self.mmu.configure(config);
        self.mmu.set_el(el);
        self.epoch = self.epoch.wrapping_add(1);
        // TTBR0/TTBR1 changes are tagged in the TLB (base address plus ASID), so a context
        // switch keeps the entries, and so does an exception-level change: entries carry
        // their level in the tag and every hit re-checks the permissions for the current
        // one, so a syscall or an interrupt does not cost a TLB refill on each side.
        // Anything that changes how the walker decodes descriptors -- SCTLR, TCR or MAIR --
        // must discard them.
        let walk_changed = previous.config().sctlr != config.sctlr
            || previous.config().tcr != config.tcr
            || previous.config().mair != config.mair;
        if walk_changed {
            self.tlb.borrow_mut().clear();
        }
        // ASID namespace bookkeeping: a reused ASID invalidates its dead entries, and a new
        // ASID needs no flush (entries are tagged by the full TTBR).
        if previous.config().ttbr0 != config.ttbr0 {
            let asid = ((config.ttbr0 >> 48) & 0xffff) as u16;
            let base = config.ttbr0 & TTBR_BASE_MASK;
            if self.asids.observe(false, asid, base).is_some() {
                self.tlb
                    .borrow_mut()
                    .invalidate_asid_reuse(asid, config.ttbr0);
            }
        }
        if previous.config().ttbr1 != config.ttbr1 {
            let asid = ((config.ttbr1 >> 48) & 0xffff) as u16;
            let base = config.ttbr1 & TTBR_BASE_MASK;
            if self.asids.observe(true, asid, base).is_some() {
                self.tlb
                    .borrow_mut()
                    .invalidate_asid_reuse(asid, config.ttbr1);
            }
        }
    }

    /// Discard every translation-cache artefact for a PE reset (PSCI CPU_ON or boot).
    ///
    /// This clears the TLB, the ASID namespace and the pending fault. The next translation
    /// replays any fine-grained invalidation records that are still in the machine journal,
    /// which is harmless for a fresh TLB.
    pub fn reset_translation(&mut self) {
        self.tlb.borrow_mut().clear();
        self.asids = AsidNamespace::default();
        self.fault.set(None);
    }

    /// Number of ASID reuses (rollovers) this vCPU observed.
    pub const fn asid_reuses(&self) -> u64 {
        self.asids.reuses
    }

    /// Entries dropped by fine-grained invalidations on this vCPU.
    pub fn tlb_invalidated(&self) -> u64 {
        self.tlb.borrow().invalidated()
    }

    /// The vCPU's translation configuration.
    pub const fn config(&self) -> MmuConfig {
        self.mmu.config()
    }

    /// The vCPU's exception level.
    pub const fn el(&self) -> u8 {
        self.mmu.el()
    }

    /// Whether translation is on for this vCPU.
    pub const fn enabled(&self) -> bool {
        self.mmu.enabled()
    }

    /// The vCPU's MMU (a copy; the walker is stateless).
    pub const fn mmu(&self) -> Mmu {
        self.mmu
    }

    /// Regime-change counter for this vCPU.
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// This vCPU's TLB hit and miss counts.
    pub fn tlb_stats(&self) -> (u64, u64) {
        let tlb = self.tlb.borrow();
        (tlb.hits(), tlb.misses())
    }

    /// Discard this vCPU's cached translations without changing the global epoch.
    pub fn clear_tlb(&self) {
        self.tlb.borrow_mut().clear();
    }

    /// Translate through this vCPU's TLB.
    ///
    /// One relaxed atomic load of the machine control word (global epoch in the high 32 bits,
    /// journal sequence in the low 32) guards the hit path. Only a changed word enters the
    /// cold synchronisation path; a hit then takes no lock and no store.
    #[inline]
    pub(crate) fn translate(
        &self,
        system: &SystemMemory,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<Translation, MmuFault> {
        if !self.mmu.enabled() {
            return Ok(Translation::identity(va));
        }
        let mut tlb = self.tlb.borrow_mut();
        let control = system.translation_control();
        if tlb.control() != control {
            system.sync_translations(&mut tlb, control);
        }
        self.mmu
            .translate_enabled(system.ram(), &mut tlb, va, access, size)
    }

    /// Take this vCPU's most recent translation fault.
    pub fn take_fault(&self) -> Option<MmuFault> {
        self.fault.take()
    }

    /// Discard this vCPU's pending fault.
    pub fn clear_fault(&self) {
        self.fault.set(None);
    }

    /// Fetch one instruction word from physical page \`pa\`, using this vCPU's instruction
    /// page cache.
    ///
    /// The cache is validated by the page's write generation, so a store to the page (from
    /// this vCPU or a sibling) invalidates it and the next fetch copies the page again.
    pub(crate) fn fetch_word(&self, system: &SystemMemory, pa: u64) -> Result<u32, MemError> {
        let page = pa & !(PAGE_SIZE - 1);
        let ram = system.ram();
        if !ram.contains(page, PAGE_SIZE) {
            // A page that is not fully inside RAM cannot be a code page.
            return system.physical_fetch(pa);
        }
        let generation = ram.generation(page);
        {
            let cache = self.fetch.borrow();
            if cache.valid && cache.page == page && cache.generation == generation {
                let offset = (pa & (PAGE_SIZE - 1)) as usize;
                return Ok(u32::from_le_bytes(
                    cache.bytes[offset..offset + 4].try_into().unwrap(),
                ));
            }
        }
        let mut cache = self.fetch.borrow_mut();
        if cache.bytes.len() < PAGE_SIZE as usize {
            cache.bytes.resize(PAGE_SIZE as usize, 0);
        }
        ram.read(page, &mut cache.bytes)?;
        cache.page = page;
        cache.generation = generation;
        cache.valid = true;
        let offset = (pa & (PAGE_SIZE - 1)) as usize;
        Ok(u32::from_le_bytes(
            cache.bytes[offset..offset + 4].try_into().unwrap(),
        ))
    }

    pub(crate) fn note_fault(&self, fault: MmuFault) {
        self.fault.set(Some(fault));
    }
}

impl Default for CpuMemState {
    fn default() -> Self {
        CpuMemState::new()
    }
}

/// A per-vCPU [`rox_mem::Memory`] view over the shared machine memory.
///
/// The view carries the vCPU's own `Mmu`, so concurrent vCPUs can translate through
/// different page tables. Everything it touches underneath (RAM pages and the MMIO bus) is
/// shared and internally locked; the view itself is owned by the vCPU thread.
#[derive(Debug)]
pub struct CpuMemory<'a> {
    system: &'a SystemMemory,
    state: &'a CpuMemState,
}

impl<'a> CpuMemory<'a> {
    /// Build a view for `state` over `system`.
    pub fn new(system: &'a SystemMemory, state: &'a CpuMemState) -> Self {
        CpuMemory { system, state }
    }

    /// The shared machine memory behind this view.
    pub fn system(&self) -> &'a SystemMemory {
        self.system
    }

    /// The vCPU's stage-1 state.
    pub fn state(&self) -> &'a CpuMemState {
        self.state
    }

    /// The vCPU's translation configuration.
    pub const fn config(&self) -> MmuConfig {
        self.state.config()
    }

    /// The vCPU's exception level.
    pub const fn el(&self) -> u8 {
        self.state.el()
    }

    /// Whether this vCPU has translation enabled.
    pub const fn enabled(&self) -> bool {
        self.state.enabled()
    }

    /// Take this vCPU's most recent translation fault.
    pub fn take_fault(&self) -> Option<MmuFault> {
        self.state.take_fault()
    }

    /// Discard this vCPU's pending fault.
    pub fn clear_fault(&self) {
        self.state.clear_fault();
    }

    /// Translate one guest access through this vCPU's stage-1 regime.
    ///
    /// This is the same path Memory::read/Memory::write take; the system JIT uses it to learn
    /// the physical address of an access before deciding whether to perform it directly (RAM),
    /// delegate it (MMIO) or abort the block (a store into translated code).
    pub(crate) fn translate_va(
        &self,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<crate::mmu::Translation, MemError> {
        self.translate(va, access, size)
    }

    fn translate(
        &self,
        va: u64,
        access: Access,
        size: u64,
    ) -> Result<crate::mmu::Translation, MemError> {
        match self.state.translate(self.system, va, access, size) {
            Ok(translation) => Ok(translation),
            Err(fault) => {
                self.state.note_fault(fault);
                Err(SystemMemory::mem_error(fault))
            }
        }
    }
}

impl Memory for CpuMemory<'_> {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.clear_fault();
        if buf.is_empty() {
            return Ok(());
        }
        if !self.enabled() {
            return self.system.physical_read(addr, buf);
        }
        let mut done = 0usize;
        while done < buf.len() {
            let va = addr.wrapping_add(done as u64);
            let page_left = (PAGE_SIZE - (va & (PAGE_SIZE - 1))) as usize;
            let chunk = core::cmp::min(buf.len() - done, page_left);
            let translation = self.translate(va, Access::Read, chunk as u64)?;
            if let Err(error) = self
                .system
                .physical_read(translation.pa, &mut buf[done..done + chunk])
            {
                self.state.note_fault(MmuFault {
                    far: va,
                    kind: FaultKind::Translation,
                    level: 3,
                    instruction: false,
                    write: false,
                });
                return Err(error);
            }
            done += chunk;
        }
        Ok(())
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.clear_fault();
        if buf.is_empty() {
            return Ok(());
        }
        if !self.enabled() {
            return self.system.physical_write(addr, buf);
        }
        let mut done = 0usize;
        while done < buf.len() {
            let va = addr.wrapping_add(done as u64);
            let page_left = (PAGE_SIZE - (va & (PAGE_SIZE - 1))) as usize;
            let chunk = core::cmp::min(buf.len() - done, page_left);
            let translation = self.translate(va, Access::Write, chunk as u64)?;
            if let Err(error) = self
                .system
                .physical_write(translation.pa, &buf[done..done + chunk])
            {
                self.state.note_fault(MmuFault {
                    far: va,
                    kind: FaultKind::Translation,
                    level: 3,
                    instruction: false,
                    write: true,
                });
                return Err(error);
            }
            done += chunk;
        }
        Ok(())
    }

    fn fetch(&self, pc: u64) -> Result<u32, MemError> {
        self.clear_fault();
        let pa = if !self.enabled() {
            if !self.system.ram().contains(pc, 4) && !self.system.flash_contains(pc, 4) {
                self.state.note_fault(MmuFault {
                    far: pc,
                    kind: FaultKind::Translation,
                    level: 3,
                    instruction: true,
                    write: false,
                });
                return Err(MemError::new(pc, MemErrorKind::Permission));
            }
            pc
        } else {
            self.translate(pc, Access::Execute, 4)?.pa
        };
        match self.state.fetch_word(self.system, pa) {
            Ok(word) => Ok(word),
            Err(error) => {
                self.state.note_fault(MmuFault {
                    far: pc,
                    kind: FaultKind::Translation,
                    level: 3,
                    instruction: true,
                    write: false,
                });
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use rox_devices::{Pl011, Pl011Register, Pl031, Placeholder};

    const RAM: u64 = 0x4000_0000;
    const UART: u64 = 0x0900_0000;
    const RTC: u64 = 0x0901_0000;

    fn memory() -> SystemMemory {
        let mut mem = SystemMemory::new(RAM, 0x10_0000);
        mem.bus_mut()
            .register(UART, 0x1000, Box::new(Pl011::new()))
            .unwrap();
        mem.bus_mut()
            .register(RTC, 0x1000, Box::new(Pl031::new()))
            .unwrap();
        mem
    }

    #[test]
    fn ram_round_trip_and_unmapped_fault() {
        let mut mem = memory();
        mem.write(RAM + 0x100, b"hello").unwrap();
        let mut buf = [0u8; 5];
        mem.read(RAM + 0x100, &mut buf).unwrap();
        assert_eq!(&buf, b"hello");
        assert_eq!(
            mem.read(RAM + 0x10_0000, &mut [0u8; 4]).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
        assert_eq!(
            mem.write(RAM + 0x10_0000, &[0u8; 4]).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
    }

    #[test]
    fn mmio_writes_reach_pl011() {
        let mut mem = memory();
        mem.write_u32(UART + Pl011Register::Cr.offset(), 0x301)
            .unwrap();
        for byte in b"ok" {
            mem.write_u8(UART + Pl011Register::Dr.offset(), *byte)
                .unwrap();
        }
        let output = mem
            .bus()
            .with_device::<Pl011, _>(UART, |uart| uart.output().to_vec())
            .unwrap();
        assert_eq!(output, b"ok");
        let fr = mem.read_u32(UART + Pl011Register::Fr.offset()).unwrap();
        assert_ne!(fr & 0x80, 0, "TXFE must be set");
    }

    #[test]
    fn mmio_reads_are_not_cached() {
        let mut mem = memory();
        assert_eq!(mem.read_u32(RTC).unwrap(), 0);
        mem.bus_mut()
            .device_mut::<Pl031>(RTC)
            .unwrap()
            .set_counter(111);
        assert_eq!(mem.read_u32(RTC).unwrap(), 111);
        mem.bus_mut()
            .device_mut::<Pl031>(RTC)
            .unwrap()
            .set_counter(222);
        assert_eq!(mem.read_u32(RTC).unwrap(), 222);
    }

    #[test]
    fn instruction_fetch_is_ram_only() {
        let mem = memory();
        assert_eq!(mem.fetch(UART).unwrap_err().kind, MemErrorKind::Permission);
        assert!(mem.fetch(RAM).unwrap() == 0);
    }

    #[test]
    fn mmio_access_must_fit_inside_one_range() {
        let mem = memory();
        assert_eq!(
            mem.read_u32(UART + 0xffe).unwrap_err().kind,
            MemErrorKind::Unaligned
        );
        assert_eq!(
            mem.read_u32(UART + 0x1000).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
        assert_eq!(
            mem.read(u64::MAX - 3, &mut [0u8; 4]).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
    }

    #[test]
    fn placeholders_do_not_fault() {
        let mut mem = SystemMemory::new(RAM, 0x10_0000);
        mem.bus_mut()
            .register(0x0800_0000, 0x1000, Box::new(Placeholder::new("gicd")))
            .unwrap();
        assert_eq!(mem.read_u32(0x0800_0000).unwrap(), 0);
        mem.write_u32(0x0800_0000, 0xdead_beef).unwrap();
        assert_eq!(mem.read_u32(0x0800_0000).unwrap(), 0);
    }

    // --- stage-1 translation integration ---------------------------------

    const L0: u64 = RAM + 0x1_0000;
    const L1: u64 = RAM + 0x1_1000;
    const L2: u64 = RAM + 0x1_2000;
    const L3: u64 = RAM + 0x1_3000;
    const DATA: u64 = RAM + 0x2_0000;
    const DATA_XN: u64 = RAM + 0x2_1000;
    const VA_DATA: u64 = 0x1000;
    const VA_UART: u64 = 0x2000;
    const VA_XN: u64 = 0x3000;
    const VA_NONE: u64 = 0x4000;

    const DESC_AF: u64 = 1 << 10;
    const DESC_PXN: u64 = 1 << 53;

    fn put(ram: &SharedRam, addr: u64, value: u64) {
        ram.write(addr, &value.to_le_bytes()).unwrap();
    }

    fn page(pa: u64, flags: u64) -> u64 {
        (pa & 0x0000_ffff_ffff_f000) | flags | 0b11
    }

    fn mapped_memory() -> SystemMemory {
        let mut mem = SystemMemory::new(RAM, 0x4_0000);
        mem.bus_mut()
            .register(UART, 0x1000, Box::new(Pl011::new()))
            .unwrap();
        {
            let ram = mem.ram_mut();
            put(ram, L0, L1 | 0b11);
            put(ram, L1, L2 | 0b11);
            put(ram, L2, L3 | 0b11);
            put(ram, L3 + 8, page(DATA, DESC_AF));
            put(ram, L3 + 16, page(UART, DESC_AF | (1 << 2)));
            put(ram, L3 + 24, page(DATA_XN, DESC_AF | DESC_PXN));
            put(ram, L3 + 32, 0);
            put(ram, DATA, 0x1400_0000);
            put(ram, DATA_XN, 0x1400_0000);
        }
        let tcr = 16 | (5u64 << 32);
        mem.set_mmu(MmuConfig::from_sysregs(1, L0, 0, tcr, 0x00ff));
        mem
    }

    #[test]
    fn translated_read_write_reaches_physical_ram() {
        let mut mem = mapped_memory();
        assert_eq!(mem.fetch(VA_DATA).unwrap(), 0x1400_0000);
        mem.write(VA_DATA, b"xyz").unwrap();
        let mut buf = [0u8; 3];
        mem.read(VA_DATA, &mut buf).unwrap();
        assert_eq!(&buf, b"xyz");
        assert_eq!(
            &mem.ram().slice(DATA, 3).unwrap()[..],
            b"xyz",
            "translated write must reach the mapped physical page"
        );
    }

    #[test]
    fn translated_mmio_is_dispatched_to_the_bus() {
        let mut mem = mapped_memory();
        mem.write_u32(VA_UART + Pl011Register::Cr.offset(), 0x301)
            .unwrap();
        mem.write_u8(VA_UART + Pl011Register::Dr.offset(), b'Q')
            .unwrap();
        let output = mem
            .bus()
            .with_device::<Pl011, _>(UART, |uart| uart.output().to_vec())
            .unwrap();
        assert_eq!(output, b"Q");
        let fr = mem.read_u32(VA_UART + Pl011Register::Fr.offset()).unwrap();
        assert_ne!(fr & 0x80, 0);
    }

    #[test]
    fn translate_faults_are_reported_with_far_and_esr() {
        let mem = mapped_memory();
        assert_eq!(
            mem.read_u32(VA_NONE).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
        let fault = mem.take_fault().unwrap();
        assert_eq!(fault.far, VA_NONE);
        assert_eq!(fault.kind, FaultKind::Translation);
        assert!(!fault.instruction);
        assert_eq!(fault.esr() & 0x3f, 0x07);

        assert_eq!(mem.fetch(VA_XN).unwrap_err().kind, MemErrorKind::Permission);
        let fault = mem.take_fault().unwrap();
        assert_eq!(fault.far, VA_XN);
        assert_eq!(fault.kind, FaultKind::Permission);
        assert!(fault.instruction);
        assert_eq!(fault.esr() >> 26, 0x21);
    }

    #[test]
    fn translated_page_crossing_is_split_at_page_boundaries() {
        const DATA2: u64 = RAM + 0x2_2000;
        let mut mem = mapped_memory();
        {
            let ram = mem.ram_mut();
            put(ram, L3 + 16, page(DATA2, DESC_AF));
            ram.write(DATA + 0xffc, &[0x11; 4]).unwrap();
            ram.write(DATA2, &[0x22; 4]).unwrap();
        }
        let mut buf = [0u8; 8];
        mem.read(VA_DATA + 0xffc, &mut buf).unwrap();
        assert_eq!(&buf[..4], &[0x11; 4]);
        assert_eq!(&buf[4..], &[0x22; 4]);
    }

    #[test]
    fn per_vcpu_views_translate_independently() {
        // Two vCPUs, two page tables mapping the same VA to different physical pages.
        const L0_B: u64 = RAM + 0x3_0000;
        const L1_B: u64 = RAM + 0x3_1000;
        const L2_B: u64 = RAM + 0x3_2000;
        const L3_B: u64 = RAM + 0x3_3000;
        const DATA_B: u64 = RAM + 0x3_4000;
        let mut mem = mapped_memory();
        {
            let ram = mem.ram_mut();
            put(ram, L0_B, L1_B | 0b11);
            put(ram, L1_B, L2_B | 0b11);
            put(ram, L2_B, L3_B | 0b11);
            put(ram, L3_B + 8, page(DATA_B, DESC_AF));
        }
        mem.ram()
            .write(DATA_B, &0xbbbb_bbbbu32.to_le_bytes())
            .unwrap();
        let mut a = CpuMemState::new();
        let mut b = CpuMemState::new();
        let tcr = 16 | (5u64 << 32);
        a.set_regime(MmuConfig::from_sysregs(1, L0, 0, tcr, 0x00ff), 1);
        b.set_regime(MmuConfig::from_sysregs(1, L0_B, 0, tcr, 0x00ff), 1);
        let view_a = CpuMemory::new(&mem, &a);
        let view_b = CpuMemory::new(&mem, &b);
        assert_eq!(view_a.read_u32(VA_DATA).unwrap(), 0x1400_0000);
        assert_eq!(view_b.read_u32(VA_DATA).unwrap(), 0xbbbb_bbbb);
        assert_eq!(view_a.config(), a.config());
        assert_ne!(view_a.config(), view_b.config());
    }

    #[test]
    fn per_vcpu_tlb_keeps_self_modifying_code_visible_and_honours_invalidation() {
        let mem = mapped_memory();
        let mut state = CpuMemState::new();
        let tcr = 16 | (5u64 << 32);
        state.set_regime(MmuConfig::from_sysregs(1, L0, 0, tcr, 0x00ff), 1);
        let mut view = CpuMemory::new(&mem, &state);

        // The code page starts as a branch; a data store through the same stage-1
        // mapping replaces it with another instruction.
        assert_eq!(view.fetch(VA_DATA).unwrap(), 0x1400_0000);
        let replacement = 0xd280_0020u32; // mov x0, #1
        view.write(VA_DATA, &replacement.to_le_bytes()).unwrap();
        assert_eq!(
            view.fetch(VA_DATA).unwrap(),
            replacement,
            "a store must invalidate the page-generation-validated fetch cache"
        );
        let (hits, misses) = state.tlb_stats();
        assert!(
            misses >= 1 && hits >= 1,
            "the TLB must be on the fetch path"
        );

        // Remap VA_DATA to another physical page. Without an invalidation the cached
        // translation stays visible (architectural), so the old code still executes.
        put(mem.ram(), L3 + 8, page(DATA_XN, DESC_AF));
        assert_eq!(
            view.fetch(VA_DATA).unwrap(),
            replacement,
            "a mapping change without TLBI must keep the cached translation"
        );
        // A TLBI is a global epoch bump; the next translation walks the tables again.
        mem.invalidate_translations();
        assert_eq!(
            view.fetch(VA_DATA).unwrap(),
            0x1400_0000,
            "the epoch bump must discard the cached translation"
        );
    }

    /// A VA/ASID-scoped invalidation published by the machine reaches every vCPU and drops
    /// only the matching entry: another page and another ASID keep their cached
    /// translations even after their descriptors are rewritten.
    #[test]
    fn fine_grained_invalidation_is_precise_across_vcpus() {
        // Per-process (non-global) pages: only those are ASID-tagged.
        const NG: u64 = 1 << 11;
        let mut mem = mapped_memory();
        put(mem.ram(), L3 + 8, page(DATA, DESC_AF | NG));
        put(mem.ram(), L3 + 24, page(DATA_XN, DESC_AF | DESC_PXN | NG));
        mem.ram_mut()
            .write(DATA, &0x1111_1111u32.to_le_bytes())
            .unwrap();
        mem.ram_mut()
            .write(DATA_XN, &0x2222_2222u32.to_le_bytes())
            .unwrap();
        let tcr = 16 | (5u64 << 32);
        let mut a = CpuMemState::new();
        let mut b = CpuMemState::new();
        a.set_regime(
            MmuConfig::from_sysregs(1, L0 | (1u64 << 48), 0, tcr, 0x00ff),
            1,
        );
        b.set_regime(
            MmuConfig::from_sysregs(1, L0 | (2u64 << 48), 0, tcr, 0x00ff),
            1,
        );
        let view_a = CpuMemory::new(&mem, &a);
        let view_b = CpuMemory::new(&mem, &b);
        for view in [&view_a, &view_b] {
            assert_eq!(view.read_u32(VA_DATA).unwrap(), 0x1111_1111);
            assert_eq!(view.read_u32(VA_XN).unwrap(), 0x2222_2222);
        }

        // Rewrite both descriptors: VA_DATA -> the old DATA_XN page, VA_XN -> the old DATA.
        put(mem.ram(), L3 + 8, page(DATA_XN, DESC_AF | NG));
        put(mem.ram(), L3 + 24, page(DATA, DESC_AF | NG));

        // ASID 1's VA_DATA is invalidated on vCPU A; vCPU B uses ASID 2.
        mem.invalidate_va(VA_DATA, Some(1), false);
        assert_eq!(
            view_a.read_u32(VA_DATA).unwrap(),
            0x2222_2222,
            "the addressed vCPU/ASID must re-walk"
        );
        assert_eq!(
            view_b.read_u32(VA_DATA).unwrap(),
            0x1111_1111,
            "a different ASID must keep its cached translation"
        );
        assert_eq!(
            view_a.read_u32(VA_XN).unwrap(),
            0x2222_2222,
            "a different VA must keep its cached translation"
        );
        assert_eq!(mem.invalidation_stats().va, 1);

        // ASID 2's whole namespace is invalidated: both its entries re-walk.
        mem.invalidate_asid(2);
        assert_eq!(mem.invalidation_stats().asid, 1);
        assert_eq!(view_b.read_u32(VA_DATA).unwrap(), 0x2222_2222);
        assert_eq!(view_b.read_u32(VA_XN).unwrap(), 0x1111_1111);
        assert_eq!(
            view_a.read_u32(VA_XN).unwrap(),
            0x2222_2222,
            "ASID 1 is untouched by an ASID 2 invalidation"
        );
    }

    /// Reusing an ASID for a different TTBR base drops that ASID's dead entries, and a fresh
    /// ASID is not mistaken for a reuse.
    #[test]
    fn asid_reuse_flushes_the_previous_namespace() {
        // Per-process (non-global) pages: only those are ASID-tagged.
        const NG: u64 = 1 << 11;
        const L0_B: u64 = RAM + 0x3_0000;
        const L1_B: u64 = RAM + 0x3_1000;
        const L2_B: u64 = RAM + 0x3_2000;
        const L3_B: u64 = RAM + 0x3_3000;
        const DATA_B: u64 = RAM + 0x3_4000;
        let mut mem = mapped_memory();
        put(mem.ram(), L3 + 8, page(DATA, DESC_AF | NG));
        {
            let ram = mem.ram_mut();
            put(ram, L0_B, L1_B | 0b11);
            put(ram, L1_B, L2_B | 0b11);
            put(ram, L2_B, L3_B | 0b11);
            put(ram, L3_B + 8, page(DATA_B, DESC_AF | NG));
            ram.write(DATA_B, &0xbbbb_bbbbu32.to_le_bytes()).unwrap();
        }
        let tcr = 16 | (5u64 << 32);
        let config =
            |root: u64, asid: u64| MmuConfig::from_sysregs(1, root | (asid << 48), 0, tcr, 0x00ff);
        mem.ram_mut()
            .write(DATA, &0x1111_1111u32.to_le_bytes())
            .unwrap();
        let mut state = CpuMemState::new();
        state.set_regime(config(L0, 7), 1);
        assert_eq!(
            CpuMemory::new(&mem, &state).read_u32(VA_DATA).unwrap(),
            0x1111_1111
        );
        assert_eq!(state.asid_reuses(), 0);

        // Same ASID, different root: the previous namespace's entry is dead.
        state.set_regime(config(L0_B, 7), 1);
        assert_eq!(state.asid_reuses(), 1);
        assert_eq!(state.tlb_invalidated(), 1);
        assert_eq!(
            CpuMemory::new(&mem, &state).read_u32(VA_DATA).unwrap(),
            0xbbbb_bbbb
        );

        // A fresh ASID is a context switch, not a reuse.
        state.set_regime(config(L0, 8), 1);
        assert_eq!(state.asid_reuses(), 1);
        assert_eq!(
            CpuMemory::new(&mem, &state).read_u32(VA_DATA).unwrap(),
            0x1111_1111
        );

        // Going back to ASID 7 with the first root is another reuse.
        state.set_regime(config(L0, 7), 1);
        assert_eq!(state.asid_reuses(), 2);
        assert_eq!(state.tlb_invalidated(), 2);
        assert_eq!(
            CpuMemory::new(&mem, &state).read_u32(VA_DATA).unwrap(),
            0x1111_1111
        );
    }

    /// A vCPU that falls more than the journal depth behind a stream of fine-grained
    /// invalidations cannot reconstruct the individual records; it must flush its whole TLB
    /// and then apply the surviving records, and the machine must account for it.
    #[test]
    fn journal_overflow_flushes_a_lagging_tlb() {
        let mut mem = mapped_memory();
        mem.ram_mut()
            .write(DATA, &0x1111_1111u32.to_le_bytes())
            .unwrap();
        let tcr = 16 | (5u64 << 32);
        let mut state = CpuMemState::new();
        state.set_regime(MmuConfig::from_sysregs(1, L0, 0, tcr, 0x00ff), 1);
        let view = CpuMemory::new(&mem, &state);
        assert_eq!(view.read_u32(VA_DATA).unwrap(), 0x1111_1111);
        // Rewrite the descriptor, then publish more records than the ring holds without
        // letting the vCPU translate in between.
        put(mem.ram(), L3 + 8, page(DATA_XN, DESC_AF));
        for _ in 0..(INVALIDATION_RING + 8) {
            mem.invalidate_va(VA_DATA, None, false);
        }
        assert!(mem.invalidation_stats().ring_wraps > 0);
        assert_eq!(
            view.read_u32(VA_DATA).unwrap(),
            0x1400_0000,
            "a lagging vCPU must flush and then observe the new mapping"
        );
        assert_eq!(mem.invalidation_stats().overflow_flushes, 1);
    }

    /// The published sequence never moves backwards, so a vCPU that applied a record can
    /// never be told it is still up to date by a racing publisher.
    #[test]
    fn invalidation_sequence_is_monotonic() {
        let mem = SystemMemory::new(RAM, 0x1_0000);
        let mut last = mem.invalidation_seq();
        for index in 0..1_000u64 {
            match index % 3 {
                0 => mem.invalidate_va(0x1000, Some(1), false),
                1 => mem.invalidate_va(0x2000, None, true),
                _ => mem.invalidate_asid(2),
            }
            let seq = mem.invalidation_seq();
            assert!(
                seq > last,
                "sequence went backwards: {seq} after {last} at record {index}"
            );
            assert!(seq <= 1_000);
            last = seq;
        }
    }
}
