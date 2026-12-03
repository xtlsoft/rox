//! Shared PCI type-0 configuration space for the non-virtio PCIe functions (NVMe, xHCI).
//!
//! [PciConfig] owns the 256-byte header, up to six 32-bit memory BARs and an optional MSI-X
//! capability whose table and PBA live inside one of the BARs. A device model embeds one,
//! forwards ECAM accesses to [PciConfig::config_read]/[PciConfig::config_write], asks
//! [PciConfig::decode] which BAR an absolute address hits, and lets
//! [PciConfig::msix_read]/[PciConfig::msix_write] claim the table range first.

use rox_devices::{AccessSize, DmaMemory};

use crate::SharedRam;

const PCI_COMMAND_MEMORY: u16 = 1 << 1;
const PCI_COMMAND_MASTER: u16 = 1 << 2;
const PCI_COMMAND_INTX_DISABLE: u16 = 1 << 10;
const PCI_STATUS_CAP_LIST: u16 = 1 << 4;
/// Offset of the MSI-X capability (the only capability in the list).
const CAP_MSIX: usize = 0x40;
const MSIX_ENTRY: usize = 16;

/// DMA through the machine's shared RAM.
impl DmaMemory for SharedRam {
    fn dma_read(&self, address: u64, buf: &mut [u8]) -> bool {
        self.read(address, buf).is_ok()
    }

    fn dma_write(&self, address: u64, buf: &[u8]) -> bool {
        self.write(address, buf).is_ok()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Bar {
    size: u32,
    address: u32,
}

#[derive(Debug)]
struct Msix {
    bar: usize,
    table: u32,
    pba: u32,
    vectors: u16,
    control: u16,
    entries: Vec<u8>,
    pba_bits: u64,
    pending: u64,
}

/// A PCI type-0 header with 32-bit memory BARs and optional MSI-X.
#[derive(Debug)]
pub struct PciConfig {
    config: [u8; 256],
    bars: [Bar; 6],
    slot: u8,
    msix: Option<Msix>,
    msix_supported: bool,
}

fn put16(cfg: &mut [u8; 256], at: usize, v: u16) {
    cfg[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn get16(cfg: &[u8; 256], at: usize) -> u16 {
    u16::from_le_bytes([cfg[at], cfg[at + 1]])
}

impl PciConfig {
    /// A header with the given IDs and class code (`class << 16 | subclass << 8 | prog_if`).
    pub fn new(vendor: u16, device: u16, class_code: u32, revision: u8) -> Self {
        let mut config = [0u8; 256];
        put16(&mut config, 0x00, vendor);
        put16(&mut config, 0x02, device);
        config[0x08] = revision;
        config[0x09] = class_code as u8;
        config[0x0a] = (class_code >> 8) as u8;
        config[0x0b] = (class_code >> 16) as u8;
        put16(&mut config, 0x2c, vendor);
        put16(&mut config, 0x2e, device);
        config[0x3d] = 1;
        PciConfig {
            config,
            bars: [Bar::default(); 6],
            slot: 0,
            msix: None,
            msix_supported: true,
        }
    }

    /// Declare BAR `index` as 32-bit non-prefetchable memory of `size` bytes (a power of two).
    pub fn add_bar(&mut self, index: usize, size: u32) {
        debug_assert!(size.is_power_of_two() && size >= 16);
        self.bars[index].size = size;
    }

    /// Add an MSI-X capability with `vectors` entries; table and PBA at the given BAR offsets.
    pub fn add_msix(&mut self, vectors: u16, bar: usize, table: u32, pba: u32) {
        let cfg = &mut self.config;
        put16(cfg, 0x06, PCI_STATUS_CAP_LIST);
        cfg[0x34] = CAP_MSIX as u8;
        cfg[CAP_MSIX] = 0x11;
        cfg[CAP_MSIX + 1] = 0;
        put16(cfg, CAP_MSIX + 2, vectors - 1);
        cfg[CAP_MSIX + 4..CAP_MSIX + 8].copy_from_slice(&(table | bar as u32).to_le_bytes());
        cfg[CAP_MSIX + 8..CAP_MSIX + 12].copy_from_slice(&(pba | bar as u32).to_le_bytes());
        self.msix = Some(Msix {
            bar,
            table,
            pba,
            vectors,
            control: vectors - 1,
            entries: vec![0; usize::from(vectors) * MSIX_ENTRY],
            pba_bits: 0,
            pending: 0,
        });
    }

    /// Set a read-only device-specific config byte (e.g. xHCI SBRN at 0x60).
    pub fn set_byte(&mut self, reg: usize, value: u8) {
        self.config[reg] = value;
    }

    /// Hide the MSI-X capability (tests of the INTx path).
    pub fn disable_msix(&mut self) {
        self.msix_supported = false;
        self.config[0x34] = 0;
        put16(&mut self.config, 0x06, 0);
        if let Some(m) = self.msix.as_mut() {
            m.control &= 0x7ff;
            m.pending = 0;
        }
    }

    /// Record the device number: INTx pin and MSI requester ID follow it.
    pub fn set_slot(&mut self, slot: u8) {
        self.slot = slot;
        self.config[0x3d] = (slot.saturating_sub(1) % 4) + 1;
    }

    /// MSI requester ID (bus 0, function 0).
    pub const fn devid(&self) -> u32 {
        (self.slot as u32) << 3
    }

    /// Power-on reset: BARs unassigned, command register clear, MSI-X disabled.
    pub fn reset(&mut self) {
        for bar in &mut self.bars {
            bar.address = 0;
        }
        put16(&mut self.config, 0x04, 0);
        if let Some(m) = self.msix.as_mut() {
            m.control = m.vectors - 1;
            m.entries.fill(0);
            m.pba_bits = 0;
            m.pending = 0;
            let control = m.control;
            put16(&mut self.config, CAP_MSIX + 2, control);
        }
    }

    fn command(&self) -> u16 {
        get16(&self.config, 0x04)
    }

    /// Whether the function may master the bus (DMA).
    pub fn bus_master(&self) -> bool {
        self.command() & PCI_COMMAND_MASTER != 0
    }

    /// Whether INTx is masked by the command register.
    pub fn intx_disabled(&self) -> bool {
        self.command() & PCI_COMMAND_INTX_DISABLE != 0
    }

    /// Whether MSI-X is enabled.
    pub fn msix_enabled(&self) -> bool {
        self.msix_supported && self.msix.as_ref().is_some_and(|m| m.control & 0x8000 != 0)
    }

    fn config_byte(&self, reg: usize) -> u8 {
        if (0x10..0x28).contains(&reg) {
            let bar = self.bars[(reg - 0x10) / 4];
            return (bar.address >> ((reg % 4) * 8)) as u8;
        }
        self.config.get(reg).copied().unwrap_or(0)
    }

    /// Read config space.
    pub fn config_read(&self, reg: u16, size: AccessSize) -> u64 {
        let mut value = 0u64;
        for i in 0..size.bytes() as usize {
            value |= u64::from(self.config_byte(usize::from(reg) + i)) << (i * 8);
        }
        value
    }

    /// Write config space.
    pub fn config_write(&mut self, reg: u16, size: AccessSize, value: u64) {
        let reg = usize::from(reg);
        if (0x10..0x28).contains(&reg) {
            let bar = &mut self.bars[(reg - 0x10) / 4];
            if bar.size == 0 {
                return;
            }
            // Merge partial writes into the address, then apply the size mask: writing all
            // ones reads back the size mask, as the BAR sizing protocol expects.
            let shift = (reg % 4) * 8;
            let mask = (size.mask() as u32).wrapping_shl(shift as u32);
            let merged = (bar.address & !mask) | (((value as u32) << shift) & mask);
            bar.address = merged & !(bar.size - 1);
            return;
        }
        if let Some(m) = self.msix.as_mut()
            && self.msix_supported
            && (CAP_MSIX + 2..CAP_MSIX + 4).contains(&reg)
        {
            let shift = (reg - CAP_MSIX - 2) * 8;
            let mask = (size.mask() as u16).wrapping_shl(shift as u32);
            let bits = (value as u16).wrapping_shl(shift as u32) & mask;
            m.control = ((m.control & !mask) | bits) & 0xc000 | (m.vectors - 1);
            if m.control & 0x8000 == 0 {
                m.pending = 0;
            }
            let control = m.control;
            put16(&mut self.config, CAP_MSIX + 2, control);
            self.refresh_msix();
            return;
        }
        match reg {
            0x04 => {
                let keep = PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER | PCI_COMMAND_INTX_DISABLE;
                let mut command = self.command();
                for i in 0..size.bytes().min(2) as usize {
                    let byte_mask = 0xffu16 << (i * 8);
                    command = (command & !byte_mask) | (((value >> (i * 8)) as u16) << (i * 8));
                }
                put16(&mut self.config, 0x04, command & keep);
            }
            0x0c | 0x0d | 0x3c => self.config[reg] = value as u8,
            _ => {}
        }
    }

    /// The BAR and offset an absolute address of `len` bytes hits, if memory decode is on.
    pub fn decode(&self, address: u64, len: u64) -> Option<(usize, u64)> {
        if self.command() & PCI_COMMAND_MEMORY == 0 {
            return None;
        }
        self.bars.iter().enumerate().find_map(|(i, bar)| {
            let base = u64::from(bar.address);
            (bar.size != 0
                && bar.address != 0
                && address >= base
                && address + len <= base + u64::from(bar.size))
            .then(|| (i, address - base))
        })
    }

    fn msix_ranges(&self, bar: usize, offset: u64) -> Option<(bool, u64)> {
        let m = self.msix.as_ref()?;
        if bar != m.bar {
            return None;
        }
        let table_len = u64::from(m.vectors) * MSIX_ENTRY as u64;
        let table = u64::from(m.table);
        let pba = u64::from(m.pba);
        if (table..table + table_len).contains(&offset) {
            Some((true, offset - table))
        } else if (pba..pba + 8).contains(&offset) {
            Some((false, offset - pba))
        } else {
            None
        }
    }

    /// Read the MSI-X table/PBA when (`bar`, `offset`) falls in it.
    pub fn msix_read(&self, bar: usize, offset: u64, size: AccessSize) -> Option<u64> {
        let (table, at) = self.msix_ranges(bar, offset)?;
        let m = self.msix.as_ref()?;
        let bytes: &[u8] = if table {
            &m.entries
        } else {
            return Some((m.pba_bits >> (at * 8)) & size.mask());
        };
        let mut value = 0u64;
        for i in 0..size.bytes() as usize {
            value |= u64::from(bytes.get(at as usize + i).copied().unwrap_or(0)) << (i * 8);
        }
        Some(value)
    }

    /// Write the MSI-X table when (`bar`, `offset`) falls in it; true when claimed.
    pub fn msix_write(&mut self, bar: usize, offset: u64, size: AccessSize, value: u64) -> bool {
        let Some((table, at)) = self.msix_ranges(bar, offset) else {
            return false;
        };
        if table && let Some(m) = self.msix.as_mut() {
            for i in 0..size.bytes() as usize {
                if let Some(b) = m.entries.get_mut(at as usize + i) {
                    *b = (value >> (i * 8)) as u8;
                }
            }
            self.refresh_msix();
        }
        true
    }

    fn vector_masked(m: &Msix, vector: u16) -> bool {
        m.entries[usize::from(vector) * MSIX_ENTRY + 12] & 1 != 0
    }

    fn refresh_msix(&mut self) {
        if !self.msix_enabled() {
            return;
        }
        let Some(m) = self.msix.as_mut() else { return };
        if m.control & 0x4000 != 0 {
            return;
        }
        for v in 0..m.vectors {
            let bit = 1u64 << v;
            if m.pba_bits & bit != 0 && !Self::vector_masked(m, v) {
                m.pba_bits &= !bit;
                m.pending |= bit;
            }
        }
    }

    /// Signal MSI-X `vector`. Returns false when MSI-X is off (the caller uses INTx).
    pub fn raise_msix(&mut self, vector: u16) -> bool {
        if !self.msix_enabled() {
            return false;
        }
        let Some(m) = self.msix.as_mut() else {
            return false;
        };
        let vector = vector.min(m.vectors - 1);
        let bit = 1u64 << vector;
        if m.control & 0x4000 != 0 || Self::vector_masked(m, vector) {
            m.pba_bits |= bit;
        } else {
            m.pending |= bit;
        }
        true
    }

    /// Next MSI-X message ready for delivery: (address, data, requester id).
    pub fn take_msi(&mut self) -> Option<(u64, u32, u32)> {
        if !self.msix_enabled() {
            return None;
        }
        let devid = self.devid();
        let m = self.msix.as_mut()?;
        while m.pending != 0 {
            let v = m.pending.trailing_zeros() as usize;
            m.pending &= !(1u64 << v);
            let e = &m.entries[v * MSIX_ENTRY..v * MSIX_ENTRY + 12];
            let address = u64::from_le_bytes(e[0..8].try_into().unwrap());
            let data = u32::from_le_bytes(e[8..12].try_into().unwrap());
            if address != 0 {
                return Some((address, data, devid));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_sizing_and_decode() {
        let mut c = PciConfig::new(0x1234, 0x5678, 0x010802, 2);
        c.add_bar(0, 0x4000);
        c.config_write(0x10, AccessSize::U32, 0xffff_ffff);
        assert_eq!(c.config_read(0x10, AccessSize::U32), 0xffff_c000);
        c.config_write(0x10, AccessSize::U32, 0x0b00_4000);
        assert_eq!(c.decode(0x0b00_4010, 4), None, "memory decode is off");
        c.config_write(0x04, AccessSize::U16, 0x6);
        assert_eq!(c.decode(0x0b00_4010, 4), Some((0, 0x10)));
        assert_eq!(c.config_read(0x14, AccessSize::U32), 0, "unused BAR");
        assert_eq!(c.config_read(0x08, AccessSize::U32), 0x0108_0202);
    }

    #[test]
    fn msix_delivery_honours_masks() {
        let mut c = PciConfig::new(1, 2, 0, 0);
        c.add_bar(0, 0x4000);
        c.add_msix(4, 0, 0x3000, 0x3800);
        c.set_slot(3);
        assert!(!c.raise_msix(0), "MSI-X disabled");
        c.config_write(0x42, AccessSize::U16, 0x8000);
        c.msix_write(0, 0x3010, AccessSize::U64, 0x0808_0040);
        c.msix_write(0, 0x3018, AccessSize::U32, 7);
        c.msix_write(0, 0x301c, AccessSize::U32, 1); // masked
        assert!(c.raise_msix(1));
        assert_eq!(c.take_msi(), None);
        assert_eq!(c.msix_read(0, 0x3800, AccessSize::U64), Some(2));
        c.msix_write(0, 0x301c, AccessSize::U32, 0);
        assert_eq!(c.take_msi(), Some((0x0808_0040, 7, 3 << 3)));
    }
}
