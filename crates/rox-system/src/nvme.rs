//! NVMe 1.4 controller on the PCIe host bridge, backed by a host file.
//!
//! One namespace (NSID 1, 512-byte LBAs), an admin queue pair plus up to [MAX_IO_QUEUES]
//! I/O queue pairs, PRP lists (no SGLs), MSI-X with one vector per completion queue and the
//! INTx fallback. Admin: Identify (controller, namespace, active NS list, NS descriptors),
//! Get/Set Features, Create/Delete I/O SQ/CQ, Get Log Page, Abort, Asynchronous Event
//! Request (held), Keep Alive. I/O: Read, Write, Flush, Write Zeroes, Dataset Management.
//! This is what Linux's nvme driver, EDK2's NvmExpressDxe and Windows' inbox stornvme use.
//!
//! Doorbell writes only record the new tail/head; the commands run in [PciFunction::poll]
//! on the machine's device-polling path, which has guest RAM access for the DMA.

use std::any::Any;
use std::fs::File;
use std::os::unix::fs::FileExt;

use rox_devices::{AccessSize, DmaMemory, PciFunction};

use crate::pcidev::PciConfig;

/// PCI vendor/device: the Red Hat/QEMU NVMe IDs (drivers bind by class code 01/08/02).
pub const NVME_VENDOR_ID: u16 = 0x1b36;
/// PCI device ID.
pub const NVME_DEVICE_ID: u16 = 0x0010;
/// BAR 0 size: registers, doorbells and the MSI-X table.
pub const NVME_BAR_SIZE: u32 = 0x4000;
/// Number of I/O queue pairs offered.
pub const MAX_IO_QUEUES: usize = 16;
const QUEUES: usize = MAX_IO_QUEUES + 1;
const MSIX_VECTORS: u16 = QUEUES as u16;
const MSIX_TABLE: u32 = 0x3000;
const MSIX_PBA: u32 = 0x3800;
const DOORBELL: u64 = 0x1000;
const LBA_SHIFT: u32 = 9;
/// Maximum data transfer: 2^MDTS pages.
const MDTS: u8 = 7;
const MQES: u16 = 1023;

// Status codes (SCT << 8 | SC).
const SC_SUCCESS: u16 = 0x000;
const SC_INVALID_OPCODE: u16 = 0x001;
const SC_INVALID_FIELD: u16 = 0x002;
const SC_DATA_TRANSFER: u16 = 0x004;
const SC_INVALID_NS: u16 = 0x00b;
const SC_WRITE_PROTECTED: u16 = 0x020;
const SC_LBA_RANGE: u16 = 0x080;
const SC_INVALID_CQ: u16 = 0x100;
const SC_INVALID_QID: u16 = 0x101;
const SC_INVALID_QSIZE: u16 = 0x102;
const SC_INVALID_VECTOR: u16 = 0x108;
const SC_DNR: u16 = 0x4000;

#[derive(Clone, Copy, Debug, Default)]
struct Sq {
    base: u64,
    size: u16,
    head: u16,
    tail: u16,
    cqid: u16,
    live: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Cq {
    base: u64,
    size: u16,
    head: u16,
    tail: u16,
    phase: bool,
    ien: bool,
    vector: u16,
    live: bool,
}

/// Counters for tests and `--verbose`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvmeStats {
    /// Admin commands completed.
    pub admin: u64,
    /// Read commands completed.
    pub reads: u64,
    /// Write commands completed.
    pub writes: u64,
    /// Flush commands completed.
    pub flushes: u64,
    /// Commands that completed with an error status.
    pub errors: u64,
}

/// The NVMe controller.
#[derive(Debug)]
pub struct Nvme {
    pci: PciConfig,
    file: File,
    sectors: u64,
    read_only: bool,
    serial: String,
    cc: u32,
    csts: u32,
    aqa: u32,
    asq: u64,
    acq: u64,
    intms: u32,
    sq: [Sq; QUEUES],
    cq: [Cq; QUEUES],
    kicked: bool,
    features: [u32; 32],
    aer_pending: u32,
    stats: NvmeStats,
}

fn put_str(buf: &mut [u8], text: &str) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b = text.as_bytes().get(i).copied().unwrap_or(b' ');
    }
}

impl Nvme {
    /// A controller serving `file` (its length rounded down to 512-byte sectors).
    pub fn new(file: File, read_only: bool) -> std::io::Result<Self> {
        let len = file.metadata()?.len();
        let mut pci = PciConfig::new(NVME_VENDOR_ID, NVME_DEVICE_ID, 0x01_08_02, 2);
        pci.add_bar(0, NVME_BAR_SIZE);
        pci.add_msix(MSIX_VECTORS, 0, MSIX_TABLE, MSIX_PBA);
        let mut features = [0u32; 32];
        features[0x06] = 1; // volatile write cache enabled
        features[0x07] = ((MAX_IO_QUEUES as u32 - 1) << 16) | (MAX_IO_QUEUES as u32 - 1);
        Ok(Nvme {
            pci,
            file,
            sectors: len >> LBA_SHIFT,
            read_only,
            serial: format!("ROX{:08X}", len as u32 ^ 0x5a5a),
            cc: 0,
            csts: 0,
            aqa: 0,
            asq: 0,
            acq: 0,
            intms: 0,
            sq: [Sq::default(); QUEUES],
            cq: [Cq::default(); QUEUES],
            kicked: false,
            features,
            aer_pending: 0,
            stats: NvmeStats::default(),
        })
    }

    /// Namespace size in 512-byte sectors.
    pub const fn sectors(&self) -> u64 {
        self.sectors
    }

    /// Command counters.
    pub const fn stats(&self) -> NvmeStats {
        self.stats
    }

    const fn cap() -> u64 {
        (MQES as u64) | (1 << 16) | (0x0f << 24) | (1 << 37)
    }

    fn page_size(&self) -> u64 {
        4096 << ((self.cc >> 7) & 0xf)
    }

    fn reset_controller(&mut self) {
        self.sq = [Sq::default(); QUEUES];
        self.cq = [Cq::default(); QUEUES];
        self.csts = 0;
        self.kicked = false;
        self.aer_pending = 0;
    }

    fn write_cc(&mut self, value: u32) {
        let was = self.cc & 1 != 0;
        self.cc = value;
        let now = value & 1 != 0;
        if was && !now {
            self.reset_controller();
        } else if !was && now {
            let asqs = (self.aqa & 0xfff) as u16 + 1;
            let acqs = ((self.aqa >> 16) & 0xfff) as u16 + 1;
            self.sq[0] = Sq {
                base: self.asq & !0xfff,
                size: asqs,
                live: true,
                ..Sq::default()
            };
            self.cq[0] = Cq {
                base: self.acq & !0xfff,
                size: acqs,
                phase: true,
                ien: true,
                live: true,
                ..Cq::default()
            };
            self.csts |= 1;
        }
        if (value >> 14) & 3 != 0 {
            // Shutdown notification: report shutdown processing complete.
            self.csts = (self.csts & !0xc) | (2 << 2);
        } else {
            self.csts &= !0xc;
        }
    }

    fn reg_read(&self, offset: u64, size: AccessSize) -> u64 {
        let reg64 = |v: u64, base: u64| v >> ((offset - base) * 8);
        let value = match offset {
            0x00..=0x07 => reg64(Self::cap(), 0),
            0x08..=0x0b => reg64(0x0001_0400, 0x08),
            0x0c..=0x13 => u64::from(self.intms),
            0x14..=0x17 => reg64(u64::from(self.cc), 0x14),
            0x1c..=0x1f => reg64(u64::from(self.csts), 0x1c),
            0x24..=0x27 => reg64(u64::from(self.aqa), 0x24),
            0x28..=0x2f => reg64(self.asq, 0x28),
            0x30..=0x37 => reg64(self.acq, 0x30),
            _ => 0,
        };
        value & size.mask()
    }

    fn set64(reg: &mut u64, offset: u64, base: u64, size: AccessSize, value: u64) {
        let shift = (offset - base) * 8;
        let mask = size.mask() << shift;
        *reg = (*reg & !mask) | ((value << shift) & mask);
    }

    fn reg_write(&mut self, offset: u64, size: AccessSize, value: u64) {
        match offset {
            0x0c => self.intms |= value as u32,
            0x10 => self.intms &= !(value as u32),
            0x14 => self.write_cc(value as u32),
            0x24 => self.aqa = value as u32,
            0x28..=0x2f => Self::set64(&mut self.asq, offset, 0x28, size, value),
            0x30..=0x37 => Self::set64(&mut self.acq, offset, 0x30, size, value),
            o if o >= DOORBELL && o < DOORBELL + 8 * QUEUES as u64 => {
                let index = ((o - DOORBELL) / 4) as usize;
                let qid = index / 2;
                let v = value as u16;
                if index.is_multiple_of(2) {
                    if self.sq[qid].live && v < self.sq[qid].size {
                        self.sq[qid].tail = v;
                        self.kicked = true;
                    }
                } else if self.cq[qid].live && v < self.cq[qid].size {
                    self.cq[qid].head = v;
                    // A consumed CQ may unblock submission queues that were waiting on it.
                    self.kicked = true;
                }
            }
            _ => {}
        }
    }

    /// Scatter list (guest address, length) for a PRP1/PRP2 transfer of `len` bytes.
    fn prps(&self, dma: &dyn DmaMemory, prp1: u64, prp2: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        let page = self.page_size();
        let first = len.min(page - (prp1 & (page - 1)));
        let mut list = vec![(prp1, first)];
        let mut left = len - first;
        if left == 0 {
            return Some(list);
        }
        if left <= page {
            list.push((prp2, left));
            return Some(list);
        }
        let per_page = page / 8;
        let mut table = prp2;
        loop {
            let entries = (page - (table & (page - 1))) / 8;
            let mut raw = vec![0u8; (entries.min(per_page) * 8) as usize];
            if !dma.dma_read(table, &mut raw) {
                return None;
            }
            let count = raw.len() / 8;
            for i in 0..count {
                let entry = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
                if i == count - 1 && left > page {
                    table = entry;
                    break;
                }
                let n = left.min(page);
                list.push((entry, n));
                left -= n;
                if left == 0 {
                    return Some(list);
                }
            }
            if list.len() > 1 << 20 {
                return None;
            }
        }
    }

    fn dma_out(&self, dma: &dyn DmaMemory, cmd: &[u32; 16], data: &[u8]) -> bool {
        let prp1 = u64::from(cmd[6]) | u64::from(cmd[7]) << 32;
        let prp2 = u64::from(cmd[8]) | u64::from(cmd[9]) << 32;
        let Some(list) = self.prps(dma, prp1, prp2, data.len() as u64) else {
            return false;
        };
        let mut at = 0usize;
        for (address, n) in list {
            if !dma.dma_write(address, &data[at..at + n as usize]) {
                return false;
            }
            at += n as usize;
        }
        true
    }

    fn dma_in(&self, dma: &dyn DmaMemory, cmd: &[u32; 16], data: &mut [u8]) -> bool {
        let prp1 = u64::from(cmd[6]) | u64::from(cmd[7]) << 32;
        let prp2 = u64::from(cmd[8]) | u64::from(cmd[9]) << 32;
        let Some(list) = self.prps(dma, prp1, prp2, data.len() as u64) else {
            return false;
        };
        let mut at = 0usize;
        for (address, n) in list {
            if !dma.dma_read(address, &mut data[at..at + n as usize]) {
                return false;
            }
            at += n as usize;
        }
        true
    }

    fn identify_controller(&self) -> Vec<u8> {
        let mut d = vec![0u8; 4096];
        d[0..2].copy_from_slice(&NVME_VENDOR_ID.to_le_bytes());
        d[2..4].copy_from_slice(&NVME_VENDOR_ID.to_le_bytes());
        put_str(&mut d[4..24], &self.serial);
        put_str(&mut d[24..64], "rox NVMe Ctrl");
        put_str(&mut d[64..72], "1.0");
        d[72] = 6; // RAB
        d[73..76].copy_from_slice(&[0x00, 0x54, 0x52]);
        d[77] = MDTS;
        d[80..84].copy_from_slice(&0x0001_0400u32.to_le_bytes());
        d[111] = 1; // CNTRLTYPE: I/O controller
        d[258] = 3; // ACL
        d[259] = 3; // AERL
        d[260] = 0x02; // FRMW: one slot
        d[512] = 0x66; // SQES
        d[513] = 0x44; // CQES
        d[516..520].copy_from_slice(&1u32.to_le_bytes()); // NN
        d[520..522].copy_from_slice(&0x000cu16.to_le_bytes()); // ONCS: DSM, Write Zeroes
        d[525] = 1; // VWC present
        put_str(&mut d[768..1024], "");
        let nqn = format!("nqn.2026-12.dev.rox:nvme:{}", self.serial);
        d[768..768 + nqn.len()].copy_from_slice(nqn.as_bytes());
        for b in &mut d[768 + nqn.len()..1024] {
            *b = 0;
        }
        d[2048..2050].copy_from_slice(&2500u16.to_le_bytes()); // PSD0 max power 25 W
        d
    }

    fn eui64(&self) -> [u8; 8] {
        let mut e = [0x52, 0x4f, 0x58, 0, 0, 0, 0, 1];
        e[3..7].copy_from_slice(&(self.sectors as u32).to_be_bytes());
        e
    }

    fn identify_namespace(&self) -> Vec<u8> {
        let mut d = vec![0u8; 4096];
        for at in [0, 8, 16] {
            d[at..at + 8].copy_from_slice(&self.sectors.to_le_bytes());
        }
        d[25] = 0; // NLBAF: one format
        d[26] = 0; // FLBAS
        d[120..128].copy_from_slice(&self.eui64());
        d[128 + 2] = LBA_SHIFT as u8; // LBAF0: LBADS
        d
    }

    fn admin(&mut self, dma: &dyn DmaMemory, cmd: &[u32; 16]) -> Option<(u16, u32)> {
        let opcode = cmd[0] as u8;
        let cdw10 = cmd[10];
        let cdw11 = cmd[11];
        self.stats.admin += 1;
        let ok = Some((SC_SUCCESS, 0));
        match opcode {
            0x00 => {
                let qid = (cdw10 & 0xffff) as usize;
                if qid == 0 || qid >= QUEUES || !self.sq[qid].live {
                    return Some((SC_INVALID_QID | SC_DNR, 0));
                }
                self.sq[qid] = Sq::default();
                ok
            }
            0x01 => {
                let qid = (cdw10 & 0xffff) as usize;
                let size = (cdw10 >> 16) as u16;
                let cqid = (cdw11 >> 16) as u16;
                if qid == 0 || qid >= QUEUES || self.sq[qid].live {
                    return Some((SC_INVALID_QID | SC_DNR, 0));
                }
                if size == 0 || size > MQES {
                    return Some((SC_INVALID_QSIZE | SC_DNR, 0));
                }
                if cqid == 0 || usize::from(cqid) >= QUEUES || !self.cq[usize::from(cqid)].live {
                    return Some((SC_INVALID_CQ | SC_DNR, 0));
                }
                if cdw11 & 1 == 0 {
                    return Some((SC_INVALID_FIELD | SC_DNR, 0));
                }
                self.sq[qid] = Sq {
                    base: (u64::from(cmd[6]) | u64::from(cmd[7]) << 32) & !0xfff,
                    size: size + 1,
                    cqid,
                    live: true,
                    ..Sq::default()
                };
                ok
            }
            0x02 => {
                let numd = ((cdw10 >> 16) | (cmd[11] & 0xffff) << 16) as usize + 1;
                let data = vec![0u8; (numd * 4).min(1 << 20)];
                if self.dma_out(dma, cmd, &data) {
                    ok
                } else {
                    Some((SC_DATA_TRANSFER, 0))
                }
            }
            0x04 => {
                let qid = (cdw10 & 0xffff) as usize;
                if qid == 0 || qid >= QUEUES || !self.cq[qid].live {
                    return Some((SC_INVALID_QID | SC_DNR, 0));
                }
                if self.sq.iter().any(|sq| sq.live && usize::from(sq.cqid) == qid) {
                    // Invalid Queue Deletion.
                    return Some((0x10c | SC_DNR, 0));
                }
                self.cq[qid] = Cq::default();
                ok
            }
            0x05 => {
                let qid = (cdw10 & 0xffff) as usize;
                let size = (cdw10 >> 16) as u16;
                let vector = (cdw11 >> 16) as u16;
                if qid == 0 || qid >= QUEUES || self.cq[qid].live {
                    return Some((SC_INVALID_QID | SC_DNR, 0));
                }
                if size == 0 || size > MQES {
                    return Some((SC_INVALID_QSIZE | SC_DNR, 0));
                }
                if vector >= MSIX_VECTORS {
                    return Some((SC_INVALID_VECTOR | SC_DNR, 0));
                }
                if cdw11 & 1 == 0 {
                    return Some((SC_INVALID_FIELD | SC_DNR, 0));
                }
                self.cq[qid] = Cq {
                    base: (u64::from(cmd[6]) | u64::from(cmd[7]) << 32) & !0xfff,
                    size: size + 1,
                    phase: true,
                    ien: cdw11 & 2 != 0,
                    vector,
                    live: true,
                    ..Cq::default()
                };
                ok
            }
            0x06 => {
                let cns = cdw10 & 0xff;
                let nsid = cmd[1];
                let data = match cns {
                    0x00 if nsid == 1 => self.identify_namespace(),
                    0x00 if nsid == 0 || nsid == 0xffff_ffff => vec![0u8; 4096],
                    0x00 => return Some((SC_INVALID_NS | SC_DNR, 0)),
                    0x01 => self.identify_controller(),
                    0x02 => {
                        let mut d = vec![0u8; 4096];
                        if nsid < 1 {
                            d[0..4].copy_from_slice(&1u32.to_le_bytes());
                        }
                        d
                    }
                    0x03 if nsid == 1 => {
                        let mut d = vec![0u8; 4096];
                        d[0] = 1; // NIDT: EUI-64
                        d[1] = 8;
                        d[4..12].copy_from_slice(&self.eui64());
                        d
                    }
                    0x03 => return Some((SC_INVALID_NS | SC_DNR, 0)),
                    _ => return Some((SC_INVALID_FIELD | SC_DNR, 0)),
                };
                if self.dma_out(dma, cmd, &data) {
                    ok
                } else {
                    Some((SC_DATA_TRANSFER, 0))
                }
            }
            0x08 => Some((SC_SUCCESS, 1)), // Abort: command not aborted
            0x09 => {
                let fid = (cdw10 & 0xff) as usize;
                match fid {
                    0x07 => {
                        let n = MAX_IO_QUEUES as u32 - 1;
                        Some((SC_SUCCESS, (n << 16) | n))
                    }
                    0x01..=0x0b if fid != 0x03 => {
                        self.features[fid] = cdw11;
                        ok
                    }
                    _ => Some((SC_INVALID_FIELD | SC_DNR, 0)),
                }
            }
            0x0a => {
                let fid = (cdw10 & 0xff) as usize;
                match fid {
                    0x01..=0x0b if fid != 0x03 => Some((SC_SUCCESS, self.features[fid])),
                    _ => Some((SC_INVALID_FIELD | SC_DNR, 0)),
                }
            }
            0x0c => {
                // Asynchronous Event Request: held until an event occurs (none are generated).
                if self.aer_pending >= 4 {
                    return Some((0x105 | SC_DNR, 0)); // AER limit exceeded
                }
                self.aer_pending += 1;
                None
            }
            0x18 => ok,
            _ => Some((SC_INVALID_OPCODE | SC_DNR, 0)),
        }
    }

    fn io(&mut self, dma: &dyn DmaMemory, cmd: &[u32; 16]) -> (u16, u32) {
        let opcode = cmd[0] as u8;
        if cmd[1] != 1 && opcode != 0x00 {
            return (SC_INVALID_NS | SC_DNR, 0);
        }
        let slba = u64::from(cmd[10]) | u64::from(cmd[11]) << 32;
        let nlb = u64::from(cmd[12] & 0xffff) + 1;
        let in_range = slba.checked_add(nlb).is_some_and(|end| end <= self.sectors);
        match opcode {
            0x00 => {
                if !self.read_only {
                    let _ = self.file.sync_data();
                }
                self.stats.flushes += 1;
                (SC_SUCCESS, 0)
            }
            0x01 | 0x02 | 0x08 => {
                if !in_range {
                    return (SC_LBA_RANGE | SC_DNR, 0);
                }
                if opcode != 0x02 && self.read_only {
                    return (SC_WRITE_PROTECTED | SC_DNR, 0);
                }
                let len = (nlb << LBA_SHIFT) as usize;
                if opcode != 0x08 && len as u64 > self.page_size() << MDTS {
                    return (SC_INVALID_FIELD | SC_DNR, 0);
                }
                let mut data = vec![0u8; len];
                let offset = slba << LBA_SHIFT;
                match opcode {
                    0x02 => {
                        if self.file.read_exact_at(&mut data, offset).is_err() {
                            return (0x281, 0); // Unrecovered Read Error
                        }
                        if !self.dma_out(dma, cmd, &data) {
                            return (SC_DATA_TRANSFER, 0);
                        }
                        self.stats.reads += 1;
                    }
                    0x01 => {
                        if !self.dma_in(dma, cmd, &mut data) {
                            return (SC_DATA_TRANSFER, 0);
                        }
                        if self.file.write_all_at(&data, offset).is_err() {
                            return (0x280, 0); // Write Fault
                        }
                        self.stats.writes += 1;
                    }
                    _ => {
                        if self.file.write_all_at(&data, offset).is_err() {
                            return (0x280, 0);
                        }
                        self.stats.writes += 1;
                    }
                }
                (SC_SUCCESS, 0)
            }
            0x09 => (SC_SUCCESS, 0),
            _ => (SC_INVALID_OPCODE | SC_DNR, 0),
        }
    }

    /// Post a completion; false when the completion queue is full.
    fn complete(&mut self, dma: &dyn DmaMemory, sqid: usize, cid: u16, status: u16, dw0: u32) {
        let cqid = usize::from(self.sq[sqid].cqid);
        let sq_head = self.sq[sqid].head;
        let cq = &mut self.cq[cqid];
        let mut entry = [0u8; 16];
        entry[0..4].copy_from_slice(&dw0.to_le_bytes());
        entry[8..10].copy_from_slice(&sq_head.to_le_bytes());
        entry[10..12].copy_from_slice(&(sqid as u16).to_le_bytes());
        let dw3 = u32::from(cid) | u32::from(cq.phase) << 16 | u32::from(status) << 17;
        entry[12..16].copy_from_slice(&dw3.to_le_bytes());
        let _ = dma.dma_write(cq.base + u64::from(cq.tail) * 16, &entry);
        cq.tail += 1;
        if cq.tail == cq.size {
            cq.tail = 0;
            cq.phase = !cq.phase;
        }
        if status != SC_SUCCESS {
            self.stats.errors += 1;
        }
        if cq.ien {
            let vector = cq.vector;
            self.pci.raise_msix(vector);
        }
    }

    fn cq_full(&self, cqid: usize) -> bool {
        let cq = &self.cq[cqid];
        (cq.tail + 1) % cq.size == cq.head
    }

    fn process(&mut self, dma: &dyn DmaMemory) {
        for qid in 0..QUEUES {
            let mut budget = 256;
            while self.sq[qid].live && self.sq[qid].head != self.sq[qid].tail && budget > 0 {
                let cqid = usize::from(self.sq[qid].cqid);
                if !self.cq[cqid].live || self.cq_full(cqid) {
                    break;
                }
                budget -= 1;
                let sq = self.sq[qid];
                let mut raw = [0u8; 64];
                if !dma.dma_read(sq.base + u64::from(sq.head) * 64, &mut raw) {
                    self.csts |= 2; // controller fatal status
                    return;
                }
                self.sq[qid].head = (sq.head + 1) % sq.size;
                let mut cmd = [0u32; 16];
                for (i, w) in cmd.iter_mut().enumerate() {
                    *w = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
                }
                let cid = (cmd[0] >> 16) as u16;
                let result = if qid == 0 {
                    self.admin(dma, &cmd)
                } else {
                    Some(self.io(dma, &cmd))
                };
                if let Some((status, dw0)) = result {
                    self.complete(dma, qid, cid, status, dw0);
                }
            }
            if budget == 0 {
                self.kicked = true;
            }
        }
    }
}

impl PciFunction for Nvme {
    fn config_read(&mut self, reg: u16, size: AccessSize) -> u64 {
        self.pci.config_read(reg, size)
    }

    fn config_write(&mut self, reg: u16, size: AccessSize, value: u64) {
        self.pci.config_write(reg, size, value);
    }

    fn mmio_read(&mut self, address: u64, size: AccessSize) -> Option<u64> {
        let (bar, offset) = self.pci.decode(address, size.bytes())?;
        if let Some(value) = self.pci.msix_read(bar, offset, size) {
            return Some(value);
        }
        Some(self.reg_read(offset, size))
    }

    fn mmio_write(&mut self, address: u64, size: AccessSize, value: u64) -> bool {
        let Some((bar, offset)) = self.pci.decode(address, size.bytes()) else {
            return false;
        };
        if !self.pci.msix_write(bar, offset, size, value) {
            self.reg_write(offset, size, value);
        }
        true
    }

    fn set_slot(&mut self, slot: u8) {
        self.pci.set_slot(slot);
    }

    fn reset(&mut self) {
        self.pci.reset();
        self.cc = 0;
        self.aqa = 0;
        self.asq = 0;
        self.acq = 0;
        self.intms = 0;
        self.reset_controller();
    }

    fn disable_msix(&mut self) {
        self.pci.disable_msix();
    }

    fn irq_level(&self) -> bool {
        if self.pci.msix_enabled() || self.pci.intx_disabled() {
            return false;
        }
        self.cq.iter().any(|cq| {
            cq.live && cq.ien && cq.head != cq.tail && self.intms & (1 << cq.vector.min(31)) == 0
        })
    }

    fn poll(&mut self, dma: &dyn DmaMemory) {
        if !self.kicked || self.cc & 1 == 0 || !self.pci.bus_master() {
            return;
        }
        self.kicked = false;
        self.process(dma);
    }

    fn take_msi(&mut self) -> Option<(u64, u32, u32)> {
        self.pci.take_msi()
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
    use std::cell::RefCell;

    /// Flat test memory at physical address 0.
    struct Mem(RefCell<Vec<u8>>);

    impl DmaMemory for Mem {
        fn dma_read(&self, address: u64, buf: &mut [u8]) -> bool {
            let m = self.0.borrow();
            let a = address as usize;
            if a + buf.len() > m.len() {
                return false;
            }
            buf.copy_from_slice(&m[a..a + buf.len()]);
            true
        }
        fn dma_write(&self, address: u64, buf: &[u8]) -> bool {
            let mut m = self.0.borrow_mut();
            let a = address as usize;
            if a + buf.len() > m.len() {
                return false;
            }
            m[a..a + buf.len()].copy_from_slice(buf);
            true
        }
    }

    const BAR: u64 = 0x1000_0000;

    fn controller(name: &str, sectors: u64) -> (Nvme, std::path::PathBuf) {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("rox-nvme-{name}-{}", std::process::id()));
        let mut data = vec![0u8; (sectors * 512) as usize];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i / 512) as u8;
        }
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let mut n = Nvme::new(file, false).unwrap();
        n.set_slot(2);
        n.config_write(0x10, AccessSize::U32, BAR);
        n.config_write(0x04, AccessSize::U16, 0x6);
        (n, path)
    }

    fn w32(n: &mut Nvme, off: u64, v: u32) {
        assert!(n.mmio_write(BAR + off, AccessSize::U32, u64::from(v)));
    }

    fn submit(n: &mut Nvme, mem: &Mem, qid: usize, slot: u16, cmd: [u32; 16], tail: u16) {
        let base = if qid == 0 { 0x1_0000 } else { 0x3_0000 };
        let mut raw = [0u8; 64];
        for (i, w) in cmd.iter().enumerate() {
            raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        mem.dma_write(base + u64::from(slot) * 64, &raw);
        w32(n, DOORBELL + (qid as u64 * 8), u32::from(tail));
        n.poll(mem);
    }

    fn cqe(mem: &Mem, base: u64, slot: u64) -> (u32, u16, u16, bool) {
        let mut e = [0u8; 16];
        mem.dma_read(base + slot * 16, &mut e);
        let dw3 = u32::from_le_bytes(e[12..16].try_into().unwrap());
        (
            u32::from_le_bytes(e[0..4].try_into().unwrap()),
            dw3 as u16,
            (dw3 >> 17) as u16,
            dw3 & 0x10000 != 0,
        )
    }

    #[test]
    fn admin_identify_queue_setup_and_io() {
        let (mut n, path) = controller("io", 64);
        let mem = Mem(RefCell::new(vec![0u8; 0x10_0000]));
        assert_eq!(n.mmio_read(BAR + 0x08, AccessSize::U32), Some(0x10400));
        w32(&mut n, 0x24, (15 << 16) | 15);
        w32(&mut n, 0x28, 0x1_0000);
        w32(&mut n, 0x30, 0x2_0000);
        w32(&mut n, 0x14, 0x0046_0001);
        assert_eq!(n.mmio_read(BAR + 0x1c, AccessSize::U32), Some(1));
        // Identify controller to 0x5000.
        let mut cmd = [0u32; 16];
        cmd[0] = 0x06 | (7 << 16);
        cmd[6] = 0x5000;
        cmd[10] = 1;
        submit(&mut n, &mem, 0, 0, cmd, 1);
        assert_eq!(cqe(&mem, 0x2_0000, 0), (0, 7, 0, true));
        let mut id = [0u8; 4];
        mem.dma_read(0x5000 + 516, &mut id);
        assert_eq!(u32::from_le_bytes(id), 1, "one namespace");
        assert!(n.irq_level(), "INTx while the CQE is unconsumed");
        w32(&mut n, DOORBELL + 4, 1);
        assert!(!n.irq_level());
        // Identify namespace 1 -> size.
        cmd = [0u32; 16];
        cmd[0] = 0x06 | (8 << 16);
        cmd[1] = 1;
        cmd[6] = 0x6000;
        submit(&mut n, &mem, 0, 1, cmd, 2);
        let mut nsze = [0u8; 8];
        mem.dma_read(0x6000, &mut nsze);
        assert_eq!(u64::from_le_bytes(nsze), 64);
        // Create CQ 1 at 0x40000 (vector 1, IEN) and SQ 1 at 0x30000.
        cmd = [0u32; 16];
        cmd[0] = 0x05 | (9 << 16);
        cmd[6] = 0x4_0000;
        cmd[10] = (15 << 16) | 1;
        cmd[11] = (1 << 16) | 3;
        submit(&mut n, &mem, 0, 2, cmd, 3);
        cmd[0] = 0x01 | (10 << 16);
        cmd[6] = 0x3_0000;
        cmd[11] = (1 << 16) | 1;
        submit(&mut n, &mem, 0, 3, cmd, 4);
        assert_eq!(cqe(&mem, 0x2_0000, 3).2, 0, "create SQ ok");
        // Read 16 sectors (8 KiB, spans 2 pages + PRP2 direct) starting at LBA 3.
        cmd = [0u32; 16];
        cmd[0] = 0x02 | (1 << 16);
        cmd[1] = 1;
        cmd[6] = 0x8800; // unaligned: 0x800 bytes in the first page
        cmd[8] = 0xa000; // PRP list
        mem.dma_write(0xa000, &0x9000u64.to_le_bytes());
        mem.dma_write(0xa008, &0xc000u64.to_le_bytes());
        cmd[10] = 3;
        cmd[12] = 15;
        submit(&mut n, &mem, 1, 0, cmd, 1);
        assert_eq!(cqe(&mem, 0x4_0000, 0), (0, 1, 0, true));
        let mut b = [0u8; 1];
        mem.dma_read(0x8800, &mut b);
        assert_eq!(b[0], 3);
        mem.dma_read(0x9000, &mut b);
        assert_eq!(b[0], 7, "second chunk starts at LBA 3 + 4");
        mem.dma_read(0xc000 + 0x7ff, &mut b);
        assert_eq!(b[0], 18, "last byte of LBA 18");
        // Write 1 sector from 0x8800 to LBA 60, then out of range.
        cmd[0] = 0x01 | (2 << 16);
        cmd[10] = 60;
        cmd[12] = 0;
        submit(&mut n, &mem, 1, 1, cmd, 2);
        assert_eq!(cqe(&mem, 0x4_0000, 1).2, 0);
        cmd[0] = 0x02 | (3 << 16);
        cmd[10] = 64;
        submit(&mut n, &mem, 1, 2, cmd, 3);
        assert_eq!(cqe(&mem, 0x4_0000, 2).2 & 0xff, 0x80, "LBA out of range");
        let disk = std::fs::read(&path).unwrap();
        assert_eq!(disk[60 * 512], 3);
        assert_eq!(n.stats().reads, 1);
        assert_eq!(n.stats().writes, 1);
        // Disable resets the controller.
        w32(&mut n, 0x14, 0);
        assert_eq!(n.mmio_read(BAR + 0x1c, AccessSize::U32), Some(0));
        std::fs::remove_file(path).ok();
    }
}
