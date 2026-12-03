//! A GICv3 ITS (Interrupt Translation Service) for PCIe MSI/MSI-X.
//!
//! The model implements what a Linux guest needs to route PCIe message interrupts as LPIs:
//!
//! - the ITS register file (`GITS_CTLR`, `GITS_IIDR`, `GITS_TYPER`, `GITS_CBASER`,
//!   `GITS_CWRITER`, `GITS_CREADR`, `GITS_BASER<n>` and the `GITS_TRANSLATER` doorbell);
//! - a command queue in guest RAM consumed when the guest advances `GITS_CWRITER`
//!   (`MAPD`, `MAPC`, `MAPTI`, `MOVI`, `INT`, `CLEAR`, `DISCARD`, `INV`, `INVALL`,
//!   `SYNC`);
//! - the device table, collection table and per-device interrupt translation tables. The
//!   guest owns the backing memory (Linux allocates it and programs `GITS_BASER<n>`); the
//!   model keeps the architectural state in host maps because no other agent reads those
//!   tables, exactly like the redistributor keeps LPI pending bits in host memory;
//! - `GITS_TRANSLATER` writes from the PCIe host bridge, which translate
//!   (DeviceID, EventID) to an LPI and make it pending on the target redistributor.
//!
//! `GITS_TYPER.PTA` is clear, so a collection's target is the linear CPU number from
//! `GICR_TYPER` shifted into bits [31:16] (the value Linux computes when `PTA == 0`). The
//! machine passes the PCIe requester ID (bus/device/function) in the high 32 bits of a
//! `GITS_TRANSLATER` write and the EventID in the low 32 bits; the guest-visible MSI data
//! stays the 32-bit EventID, matching the architecture (a real ITS takes the DeviceID from
//! the write's requester).
//!
//! Command processing is driven by [`Its::kick`]: a `GITS_CWRITER` write raises the shared
//! flag, and the machine services the queue from its bounded device-poll path. The queue is
//! therefore never walked from inside an MMIO write, which keeps the bus lock free of
//! guest-RAM accesses.

use core::any::Any;
use core::sync::atomic::{AtomicBool, Ordering};
use std::collections::BTreeMap;
use std::sync::Arc;

use rox_devices::{AccessSize, MmioDevice, read_register};

use crate::gic::SharedGic;
use crate::shared_ram::SharedRam;

/// Size of the ITS MMIO window: control registers plus the translation doorbell.
pub const GITS_SIZE: u64 = 0x2_0000;
/// Offset of `GITS_TRANSLATER` inside the ITS window.
pub const GITS_TRANSLATER: u64 = 0x1_0040;
/// One command queue entry (four 64-bit words).
const CMD_SIZE: usize = 32;
/// Upper bound on commands executed per device poll, so a malicious or buggy guest cannot
/// stall the machine loop with an unbounded queue.
pub const MAX_COMMANDS_PER_POLL: usize = 64;

/// `GITS_CTLR.Enable`.
pub const GITS_CTLR_ENABLE: u32 = 1 << 0;
/// `GITS_CTLR.ImDe` (GICv4; writable but without visible effect here).
pub const GITS_CTLR_IMDE: u32 = 1 << 1;
/// `GITS_CTLR.Quiescent` (read-only).
pub const GITS_CTLR_QUIESCENT: u32 = 1 << 31;

/// `GITS_TYPER`: physical LPIs, 12-byte ITT entries, 16 ID bits, 16 DeviceID bits,
/// 16 CollectionID bits and the collection-ID limit (CIL) bit set.
pub const GITS_TYPER: u64 = 1 | (11 << 4) | (15 << 8) | (15 << 13) | (15 << 32) | (1 << 36);

/// `GITS_CBASER.Valid`.
const GITS_CBASER_VALID: u64 = 1 << 63;
/// Type field (bits 58:56) plus entry-size field (bits 52:48), which are read-only.
const GITS_BASER_RO_MASK: u64 = (7 << 56) | (0x1f << 48);
/// 64 KiB page size encoding.
const GITS_BASER_PAGE_SIZE_64K: u64 = 2 << 8;

const BASER_TYPE_DEVICE: u64 = 1;
const BASER_TYPE_COLLECTION: u64 = 4;
const BASER_ENTRY_SIZE_8: u64 = 7 << 48;

const GITS_CMD_MAPD: u8 = 0x08;
const GITS_CMD_MAPC: u8 = 0x09;
const GITS_CMD_MAPTI: u8 = 0x0a;
const GITS_CMD_MOVI: u8 = 0x01;
const GITS_CMD_INT: u8 = 0x03;
const GITS_CMD_CLEAR: u8 = 0x04;
const GITS_CMD_SYNC: u8 = 0x05;
const GITS_CMD_DISCARD: u8 = 0x0f;
const GITS_CMD_INV: u8 = 0x0c;
const GITS_CMD_INVALL: u8 = 0x0d;

/// Counters describing the ITS work a guest performed (tests and boot measurements).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ItsStats {
    /// Commands consumed from the queue.
    pub commands: u64,
    /// `MAPD` commands executed.
    pub mapd: u64,
    /// `MAPC` commands executed.
    pub mapc: u64,
    /// `MAPTI` commands executed.
    pub mapti: u64,
    /// `MOVI` commands executed.
    pub movi: u64,
    /// `INT` commands executed.
    pub int: u64,
    /// `GITS_TRANSLATER` doorbell writes translated to an LPI.
    pub msi: u64,
    /// Doorbell writes that did not translate (unmapped DeviceID/EventID).
    pub msi_dropped: u64,
    /// Commands ignored because they named an unmapped device/collection/event.
    pub ignored: u64,
    /// Queue reads that failed (the queue is left stalled, as the architecture allows).
    pub stalled: u64,
}

#[derive(Clone, Copy, Debug)]
struct DeviceEntry {
    valid: bool,
    /// Interrupt translation table base (guest physical; recorded, not dereferenced).
    itt_addr: u64,
    /// Number of event IDs the ITT covers.
    nr_ites: u32,
}

#[derive(Clone, Copy, Debug)]
struct CollectionEntry {
    valid: bool,
    /// Target CPU number in bits [31:16] (PTA == 0).
    target: u64,
}

#[derive(Clone, Copy, Debug)]
struct EventEntry {
    intid: u32,
    collection: u16,
}

/// The GICv3 ITS.
pub struct Its {
    gic: SharedGic,
    ctlr: u32,
    cbaser: u64,
    cwriter: u64,
    creadr: u64,
    baser: [u64; 8],
    devices: BTreeMap<u32, DeviceEntry>,
    collections: BTreeMap<u16, CollectionEntry>,
    events: BTreeMap<(u32, u32), EventEntry>,
    kick: Arc<AtomicBool>,
    stats: ItsStats,
}

impl core::fmt::Debug for Its {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Its")
            .field("ctlr", &self.ctlr)
            .field("cbaser", &self.cbaser)
            .field("cwriter", &self.cwriter)
            .field("creadr", &self.creadr)
            .field("devices", &self.devices.len())
            .field("collections", &self.collections.len())
            .field("events", &self.events.len())
            .field("stats", &self.stats)
            .finish()
    }
}

impl Its {
    /// Create a reset ITS that delivers LPIs through `gic`.
    pub fn new(gic: SharedGic) -> Self {
        let mut baser = [0u64; 8];
        baser[0] = (BASER_TYPE_DEVICE << 56) | BASER_ENTRY_SIZE_8 | GITS_BASER_PAGE_SIZE_64K;
        baser[1] = (BASER_TYPE_COLLECTION << 56) | BASER_ENTRY_SIZE_8 | GITS_BASER_PAGE_SIZE_64K;
        Its {
            gic,
            ctlr: 0,
            cbaser: 0,
            cwriter: 0,
            creadr: 0,
            baser,
            devices: BTreeMap::new(),
            collections: BTreeMap::new(),
            events: BTreeMap::new(),
            kick: Arc::new(AtomicBool::new(false)),
            stats: ItsStats::default(),
        }
    }

    /// Shared flag raised when the guest posts commands or enables the queue.
    pub fn kick_flag(&self) -> Arc<AtomicBool> {
        self.kick.clone()
    }

    /// Whether the guest has work queued for [`Its::process_commands`].
    pub fn has_pending_commands(&self) -> bool {
        self.ctlr & GITS_CTLR_ENABLE != 0
            && self.cbaser & GITS_CBASER_VALID != 0
            && self.cwriter != self.creadr
    }

    /// Counters since the last reset.
    pub const fn stats(&self) -> ItsStats {
        self.stats
    }

    /// Recorded interrupt translation table base for `devid`, if the device is mapped.
    pub fn device_itt(&self, devid: u32) -> Option<u64> {
        self.devices
            .get(&devid)
            .filter(|device| device.valid)
            .map(|device| device.itt_addr)
    }

    /// Recorded target of collection `collection`, if mapped.
    pub fn collection_target(&self, collection: u16) -> Option<u64> {
        self.collections
            .get(&collection)
            .filter(|entry| entry.valid)
            .map(|entry| entry.target)
    }

    /// Reset the ITS, keeping the shared GIC handle and the machine's kick flag.
    pub fn reset(&mut self) {
        let gic = self.gic.clone();
        let kick = self.kick.clone();
        *self = Its::new(gic);
        self.kick = kick;
        self.kick.store(false, Ordering::Relaxed);
    }

    fn queue_size(&self) -> u64 {
        ((self.cbaser & 0xff) + 1) * 0x1000
    }

    fn queue_base(&self) -> u64 {
        self.cbaser & 0x000f_ffff_ffff_f000
    }

    fn enabled(&self) -> bool {
        self.ctlr & GITS_CTLR_ENABLE != 0
    }

    /// Consume up to [`MAX_COMMANDS_PER_POLL`] command-queue entries from guest RAM.
    ///
    /// Returns the number of commands executed. A failed RAM read leaves `GITS_CREADR`
    /// unchanged (the queue stalls) and is counted in [`ItsStats::stalled`].
    pub fn process_commands(&mut self, ram: &SharedRam) -> usize {
        if !self.has_pending_commands() {
            self.kick.store(false, Ordering::Relaxed);
            return 0;
        }
        let queue_size = self.queue_size();
        let base = self.queue_base();
        if queue_size == 0 || queue_size > 0x10_0000 {
            return 0;
        }
        let mut executed = 0usize;
        let mut buffer = [0u8; CMD_SIZE];
        while executed < MAX_COMMANDS_PER_POLL && self.creadr != self.cwriter {
            let offset = self.creadr % queue_size;
            if ram.read(base + offset, &mut buffer).is_err() {
                self.stats.stalled += 1;
                self.kick.store(false, Ordering::Relaxed);
                return executed;
            }
            let mut words = [0u64; 4];
            for (index, word) in words.iter_mut().enumerate() {
                *word = u64::from_le_bytes(buffer[index * 8..index * 8 + 8].try_into().unwrap());
            }
            self.execute(words);
            self.stats.commands += 1;
            self.creadr = (self.creadr + CMD_SIZE as u64) % queue_size;
            executed += 1;
        }
        self.kick
            .store(self.creadr != self.cwriter, Ordering::Relaxed);
        executed
    }

    fn execute(&mut self, cmd: [u64; 4]) {
        let op = (cmd[0] & 0xff) as u8;
        let devid = (cmd[0] >> 32) as u32;
        let event = cmd[1] as u32;
        let collection = (cmd[2] & 0xffff) as u16;
        let valid = cmd[2] >> 63 != 0;
        match op {
            GITS_CMD_MAPD => {
                let size = (cmd[1] & 0x1f) as u32;
                let itt = cmd[2] & 0x000f_ffff_ffff_ff00;
                self.stats.mapd += 1;
                if valid {
                    let nr_ites = 1u32 << (size + 1).min(20);
                    self.devices.insert(
                        devid,
                        DeviceEntry {
                            valid: true,
                            itt_addr: itt,
                            nr_ites,
                        },
                    );
                } else {
                    self.devices.remove(&devid);
                    self.events.retain(|(device, _), _| *device != devid);
                }
            }
            GITS_CMD_MAPC => {
                let target = ((cmd[2] >> 16) & 0x000f_ffff_ffff) << 16;
                self.stats.mapc += 1;
                if valid {
                    self.collections.insert(
                        collection,
                        CollectionEntry {
                            valid: true,
                            target,
                        },
                    );
                } else {
                    self.collections.remove(&collection);
                }
            }
            GITS_CMD_MAPTI => {
                let phys_id = (cmd[1] >> 32) as u32;
                self.stats.mapti += 1;
                if self.device_accepts(devid, event) && self.collection_valid(collection) {
                    self.events.insert(
                        (devid, event),
                        EventEntry {
                            intid: phys_id,
                            collection,
                        },
                    );
                } else {
                    self.stats.ignored += 1;
                }
            }
            GITS_CMD_MOVI => {
                self.stats.movi += 1;
                let Some(entry) = self.events.get_mut(&(devid, event)).copied() else {
                    self.stats.ignored += 1;
                    return;
                };
                if !self.collection_valid(collection) {
                    self.stats.ignored += 1;
                    return;
                }
                self.events.insert(
                    (devid, event),
                    EventEntry {
                        intid: entry.intid,
                        collection,
                    },
                );
            }
            GITS_CMD_INT => {
                self.stats.int += 1;
                if !self.translate_event(devid, event) {
                    self.stats.ignored += 1;
                }
            }
            GITS_CMD_CLEAR => {
                if let Some(entry) = self.events.get(&(devid, event)).copied()
                    && let Some(cpu) = self.collection_cpu(entry.collection)
                {
                    self.gic.lock().unwrap().clear_lpi_pending(cpu, entry.intid);
                }
            }
            GITS_CMD_DISCARD => {
                self.events.remove(&(devid, event));
            }
            GITS_CMD_SYNC | GITS_CMD_INV | GITS_CMD_INVALL => {
                // Translations are resolved synchronously; there is no ITS cache to sync.
            }
            _ => {
                // VMAPP/VMOVP/VINVALL and reserved commands: no GICv4 support advertised.
                self.stats.ignored += 1;
            }
        }
    }

    fn device_accepts(&self, devid: u32, event: u32) -> bool {
        self.devices
            .get(&devid)
            .is_some_and(|device| device.valid && event < device.nr_ites)
    }

    fn collection_valid(&self, collection: u16) -> bool {
        self.collections
            .get(&collection)
            .is_some_and(|entry| entry.valid)
    }

    fn collection_cpu(&self, collection: u16) -> Option<usize> {
        let entry = self.collections.get(&collection)?;
        if !entry.valid {
            return None;
        }
        let cpu = ((entry.target >> 16) & 0xffff) as usize;
        (cpu < self.gic.lock().unwrap().cpu_count()).then_some(cpu)
    }

    /// Translate (DeviceID, EventID) and make the resulting LPI pending.
    fn translate_event(&mut self, devid: u32, event: u32) -> bool {
        let Some(entry) = self.events.get(&(devid, event)).copied() else {
            return false;
        };
        if !self.collection_valid(entry.collection) {
            return false;
        }
        let Some(cpu) = self.collection_cpu(entry.collection) else {
            return false;
        };
        self.gic.lock().unwrap().set_lpi_pending(cpu, entry.intid)
    }

    fn translate(&mut self, value: u64) -> bool {
        let event = value as u32;
        let devid = (value >> 32) as u32;
        if self.translate_event(devid, event) {
            self.stats.msi += 1;
            true
        } else {
            self.stats.msi_dropped += 1;
            false
        }
    }

    fn read_register64(&self, base: u64, offset: u64, size: AccessSize, value: u64) -> u64 {
        let shift = (offset - base) * 8;
        if shift >= 64 {
            return 0;
        }
        (value >> shift) & size.mask()
    }
}

impl MmioDevice for Its {
    fn name(&self) -> &'static str {
        "gicv3-its"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        match offset {
            0x0000 => read_register(
                self.ctlr
                    | if self.enabled() {
                        0
                    } else {
                        GITS_CTLR_QUIESCENT
                    },
                size,
            ),
            0x0004 => read_register(0x0000_043b, size),
            0x0008..=0x000f => self.read_register64(0x0008, offset, size, GITS_TYPER),
            0x0080..=0x0087 => self.read_register64(0x0080, offset, size, self.cbaser),
            0x0088..=0x008f => self.read_register64(0x0088, offset, size, self.cwriter),
            0x0090..=0x0097 => self.read_register64(0x0090, offset, size, self.creadr),
            0x0100..=0x013f => {
                let index = ((offset - 0x0100) / 8) as usize;
                let value = self.baser.get(index).copied().unwrap_or(0);
                self.read_register64(0x0100 + index as u64 * 8, offset, size, value)
            }
            0xffd0 => 0x04,
            0xffe0 => 0x92,
            0xffe4 => 0xb4,
            0xffe8 => 0x3b,
            0xffec => 0x00,
            0xfff0 => 0x0d,
            0xfff4 => 0xf0,
            0xfff8 => 0x05,
            0xfffc => 0xb1,
            _ => 0,
        }
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        match offset {
            0x0000 => {
                self.ctlr = ((self.ctlr & !(GITS_CTLR_ENABLE | GITS_CTLR_IMDE))
                    | (value as u32 & (GITS_CTLR_ENABLE | GITS_CTLR_IMDE)))
                    & !GITS_CTLR_QUIESCENT;
                if self.enabled() && self.cwriter != self.creadr {
                    self.kick.store(true, Ordering::Relaxed);
                }
            }
            0x0080..=0x0087 => {
                if !self.enabled() {
                    let shift = (offset - 0x0080) * 8;
                    let mask = size.mask() << shift;
                    self.cbaser = (self.cbaser & !mask) | ((value & size.mask()) << shift);
                    self.creadr = 0;
                    if self.cwriter != self.creadr {
                        self.kick.store(true, Ordering::Relaxed);
                    }
                }
            }
            0x0088..=0x008f => {
                let shift = (offset - 0x0088) * 8;
                let mask = size.mask() << shift;
                self.cwriter = ((self.cwriter & !mask) | ((value & size.mask()) << shift)) & !1;
                if self.cwriter != self.creadr {
                    self.kick.store(true, Ordering::Relaxed);
                }
            }
            0x0100..=0x013f => {
                if self.enabled() {
                    return;
                }
                let index = ((offset - 0x0100) / 8) as usize;
                if index >= self.baser.len() || self.baser[index] == 0 {
                    return;
                }
                let base = 0x0100 + index as u64 * 8;
                let shift = (offset - base) * 8;
                if shift >= 64 {
                    return;
                }
                let mask = size.mask() << shift;
                let ro = self.baser[index] & GITS_BASER_RO_MASK;
                let writable = (self.baser[index] & !GITS_BASER_RO_MASK) & !mask
                    | ((value & size.mask()) << shift & mask);
                self.baser[index] = ro | writable;
            }
            0x0004 | 0x0008..=0x000f | 0x0090..=0x0097 => {}
            offset if offset == GITS_TRANSLATER => {
                self.translate(value);
            }
            _ => {}
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gic::{
        GICR_CTLR_ENABLE_LPIS, Gic, ICC_EOIR1_EL1, ICC_IAR1_EL1, ICC_IGRPEN1_EL1, ICC_PMR_EL1,
    };
    use std::sync::Mutex;

    const RAM_BASE: u64 = 0x4000_0000;
    const DEVID: u32 = 8;
    const LPI: u32 = crate::gic::LPI_BASE;

    fn cmd(words: [u64; 4]) -> [u8; CMD_SIZE] {
        let mut out = [0u8; CMD_SIZE];
        for (index, word) in words.iter().enumerate() {
            out[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn mapd(devid: u32, itt: u64, nr_ites: u32, valid: bool) -> [u8; CMD_SIZE] {
        let size = nr_ites.trailing_zeros() - 1;
        cmd([
            u64::from(GITS_CMD_MAPD) | (u64::from(devid) << 32),
            u64::from(size),
            (itt & 0x000f_ffff_ffff_ff00) | (u64::from(valid) << 63),
            0,
        ])
    }

    fn mapc(collection: u16, target: u64, valid: bool) -> [u8; CMD_SIZE] {
        cmd([
            u64::from(GITS_CMD_MAPC),
            0,
            (collection as u64) | ((target >> 16) << 16) | (u64::from(valid) << 63),
            0,
        ])
    }

    fn mapti(devid: u32, event: u32, intid: u32, collection: u16) -> [u8; CMD_SIZE] {
        cmd([
            u64::from(GITS_CMD_MAPTI) | (u64::from(devid) << 32),
            u64::from(event) | (u64::from(intid) << 32),
            collection as u64,
            0,
        ])
    }

    fn event_cmd(op: u8, devid: u32, event: u32) -> [u8; CMD_SIZE] {
        cmd([
            u64::from(op) | (u64::from(devid) << 32),
            u64::from(event),
            0,
            0,
        ])
    }

    fn sync() -> [u8; CMD_SIZE] {
        cmd([u64::from(GITS_CMD_SYNC), 0, 0, 0])
    }

    struct Fixture {
        ram: SharedRam,
        gic: SharedGic,
        its: Its,
        cursor: u64,
    }

    impl Fixture {
        fn new() -> Self {
            let ram = SharedRam::new(RAM_BASE, 0x2_0000);
            let gic = Arc::new(Mutex::new(Gic::with_cpus(2)));
            {
                let mut gic = gic.lock().unwrap();
                for cpu in 0..2 {
                    gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
                    gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
                    gic.write_redist_at(
                        cpu,
                        0x0000,
                        AccessSize::U32,
                        u64::from(GICR_CTLR_ENABLE_LPIS),
                    );
                }
            }
            let mut its = Its::new(gic.clone());
            // A 64 KiB command queue at the start of the test RAM.
            its.write(0x0080, AccessSize::U64, RAM_BASE | 0xf | GITS_CBASER_VALID);
            its.write(0x0088, AccessSize::U64, 0);
            its.write(0x0000, AccessSize::U32, u64::from(GITS_CTLR_ENABLE));
            Fixture {
                ram,
                gic,
                its,
                cursor: 0,
            }
        }

        fn push(&mut self, command: [u8; CMD_SIZE]) {
            self.ram.write(RAM_BASE + self.cursor, &command).unwrap();
            self.cursor += CMD_SIZE as u64;
        }

        fn post(&mut self) -> usize {
            let before = self.its.stats().commands;
            self.its.write(0x0088, AccessSize::U64, self.cursor);
            let processed = self.its.process_commands(&self.ram);
            assert_eq!(processed as u64, self.cursor / CMD_SIZE as u64 - before);
            processed
        }
    }

    #[test]
    fn command_queue_maps_devices_collections_and_lpis() {
        let mut f = Fixture::new();
        f.push(mapd(DEVID, 0x4000_1000, 2, true));
        f.push(mapc(0, 1 << 16, true));
        f.push(mapti(DEVID, 0, LPI, 0));
        f.push(event_cmd(GITS_CMD_INT, DEVID, 0));
        f.push(sync());
        f.post();
        assert_eq!(f.its.device_itt(DEVID), Some(0x4000_1000));
        assert_eq!(f.its.collection_target(0), Some(1 << 16));
        let stats = f.its.stats();
        assert_eq!(stats.mapd, 1);
        assert_eq!(stats.mapc, 1);
        assert_eq!(stats.mapti, 1);
        assert_eq!(stats.int, 1);
        assert_eq!(stats.commands, 5);
        // Collection 0 targets CPU 1, so the LPI is pending there and not on CPU 0.
        assert!(f.gic.lock().unwrap().lpi_pending_cpu(1, LPI));
        assert!(!f.gic.lock().unwrap().lpi_pending_cpu(0, LPI));
        assert_eq!(
            f.gic.lock().unwrap().read_icc_cpu(1, ICC_IAR1_EL1),
            u64::from(LPI)
        );
        assert!(!f.gic.lock().unwrap().lpi_pending_cpu(1, LPI));
        f.gic
            .lock()
            .unwrap()
            .write_icc_cpu(1, ICC_EOIR1_EL1, u64::from(LPI));
        // MOVI moves the event to collection 1 (CPU 0); the next INT lands there.
        f.push(mapc(1, 0, true));
        f.push(cmd([
            u64::from(GITS_CMD_MOVI) | (u64::from(DEVID) << 32),
            0,
            1,
            0,
        ]));
        f.push(event_cmd(GITS_CMD_INT, DEVID, 0));
        f.post();
        assert!(f.gic.lock().unwrap().lpi_pending_cpu(0, LPI));
        assert!(!f.gic.lock().unwrap().lpi_pending_cpu(1, LPI));
    }

    #[test]
    fn translater_doorbell_delivers_msis_and_counts_drops() {
        let mut f = Fixture::new();
        f.push(mapd(DEVID, 0x4000_1000, 4, true));
        f.push(mapc(0, 1 << 16, true));
        f.push(mapti(DEVID, 3, LPI + 3, 0));
        f.post();
        // The PCIe host bridge supplies the requester DeviceID in the high half.
        f.its.write(
            GITS_TRANSLATER,
            AccessSize::U64,
            (u64::from(DEVID) << 32) | 3,
        );
        assert!(f.gic.lock().unwrap().lpi_pending_cpu(1, LPI + 3));
        assert_eq!(f.its.stats().msi, 1);
        // An unmapped event is dropped, not misdelivered.
        f.its.write(
            GITS_TRANSLATER,
            AccessSize::U64,
            (u64::from(DEVID) << 32) | 7,
        );
        assert_eq!(f.its.stats().msi, 1);
        assert_eq!(f.its.stats().msi_dropped, 1);
        // DISCARD removes the mapping; a later doorbell is dropped.
        f.push(event_cmd(GITS_CMD_DISCARD, DEVID, 3));
        f.post();
        f.its.write(
            GITS_TRANSLATER,
            AccessSize::U64,
            (u64::from(DEVID) << 32) | 3,
        );
        assert_eq!(f.its.stats().msi, 1);
        assert_eq!(f.its.stats().msi_dropped, 2);
    }

    #[test]
    fn registers_report_typer_baser_and_quiescence() {
        let gic = Arc::new(Mutex::new(Gic::new()));
        let mut its = Its::new(gic);
        // Quiescent while disabled, and the enable bit is writable.
        assert_ne!(
            its.read(0x0000, AccessSize::U32) & u64::from(GITS_CTLR_QUIESCENT),
            0
        );
        // CBASER is writable only while disabled.
        its.write(0x0080, AccessSize::U64, 0x1234_5000);
        assert_eq!(its.read(0x0080, AccessSize::U64), 0x1234_5000);
        its.write(0x0000, AccessSize::U32, u64::from(GITS_CTLR_ENABLE));
        assert_eq!(
            its.read(0x0000, AccessSize::U32) & u64::from(GITS_CTLR_QUIESCENT),
            0
        );
        its.write(0x0080, AccessSize::U64, 0xdead_0000);
        assert_eq!(its.read(0x0080, AccessSize::U64), 0x1234_5000);
        // TYPER: physical LPIs, 16 ID/Device/Collection bits.
        let typer = its.read(0x0008, AccessSize::U64);
        assert_eq!(typer, GITS_TYPER);
        assert_eq!(its.read(0x000c, AccessSize::U32), GITS_TYPER >> 32);
        // BASER0 is a Device table with 8-byte entries and 64 KiB pages; its type and entry
        // size are read-only even after the guest's reset writes zero.
        let baser0 = its.read(0x0100, AccessSize::U64);
        assert_eq!((baser0 >> 56) & 7, 1);
        assert_eq!((baser0 >> 48) & 0x1f, 7);
        assert_eq!((baser0 >> 8) & 3, 2);
        // BASER1 is the collection table; BASER2..7 are unimplemented (RAZ/WI).
        assert_eq!((its.read(0x0108, AccessSize::U64) >> 56) & 7, 4);
        its.write(0x0110, AccessSize::U64, 0xffff_ffff_ffff_ffff);
        assert_eq!(its.read(0x0110, AccessSize::U64), 0);
    }

    #[test]
    fn queue_stalls_on_an_unmapped_command_base() {
        let ram = SharedRam::new(RAM_BASE, 0x1000);
        let gic = Arc::new(Mutex::new(Gic::new()));
        let mut its = Its::new(gic);
        // The queue base is outside RAM, so the first read fails and CREADR stays put.
        its.write(0x0080, AccessSize::U64, 0x8000_0000 | GITS_CBASER_VALID);
        its.write(0x0000, AccessSize::U32, u64::from(GITS_CTLR_ENABLE));
        its.write(0x0088, AccessSize::U64, 32);
        assert_eq!(its.process_commands(&ram), 0);
        assert_eq!(its.read(0x0090, AccessSize::U64), 0);
        assert_eq!(its.stats().stalled, 1);
    }

    #[test]
    fn msi_doorbell_to_lpi_latency_is_bounded() {
        let mut f = Fixture::new();
        f.push(mapd(DEVID, 0x4000_1000, 2, true));
        f.push(mapc(0, 1 << 16, true));
        f.push(mapti(DEVID, 0, LPI, 0));
        f.post();
        let iterations = 1000u32;
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            f.its
                .write(GITS_TRANSLATER, AccessSize::U64, u64::from(DEVID) << 32);
            let mut gic = f.gic.lock().unwrap();
            assert!(gic.lpi_pending_cpu(1, LPI));
            assert_eq!(gic.read_icc_cpu(1, ICC_IAR1_EL1), u64::from(LPI));
            gic.write_icc_cpu(1, ICC_EOIR1_EL1, u64::from(LPI));
        }
        let elapsed = start.elapsed();
        eprintln!(
            "ITS MSI doorbell -> LPI pending + ack + EOI: {} ns/interrupt",
            elapsed.as_nanos() / u128::from(iterations)
        );
        // The translation is pure host-side map lookups; a thousand interrupts must stay
        // far below a millisecond each even on a slow debug build.
        assert!(elapsed < std::time::Duration::from_millis(500));
        assert_eq!(f.its.stats().msi, u64::from(iterations));
    }
}
