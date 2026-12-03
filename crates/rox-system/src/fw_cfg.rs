//! QEMU firmware configuration interface (`fw_cfg`), MMIO flavour with the DMA interface.
//!
//! EDK2's ArmVirtQemu discovers the device through the `qemu,fw-cfg-mmio` device-tree node
//! and reads from it: the ACPI tables (`etc/acpi/tables`, `etc/acpi/rsdp` and the
//! `etc/table-loader` linker script), the boot order, the direct-boot kernel, initrd and
//! command line, and writes `etc/ramfb` to configure the RAM framebuffer.
//!
//! Register layout at [`crate::memmap::FW_CFG_BASE`] (QEMU `virt`):
//!
//! | Offset | Width | Register |
//! |--------|-------|----------|
//! | 0x00 | 1-8 | data: the selected item's bytes, in order |
//! | 0x08 | 2 | selector (big-endian) |
//! | 0x10 | 8 (or 4+4) | DMA descriptor address (big-endian; the low-half write starts it) |
//!
//! A DMA descriptor is `{control: be32, length: be32, address: be64}` in guest RAM. A write of
//! its address only records it and raises the kick flag; the machine then runs
//! [`FwCfg::run_dma`] against guest RAM right after the writing instruction (the same
//! deterministic point the ITS command queue is drained at) and the guest, which polls the
//! descriptor's control word, sees it complete.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rox_devices::{AccessSize, MmioDevice};

use crate::shared_ram::SharedRam;

/// `FW_CFG_SIGNATURE`: the bytes "QEMU".
pub const FW_CFG_SIGNATURE: u16 = 0x00;
/// `FW_CFG_ID`: feature bits (bit 0 traditional interface, bit 1 DMA).
pub const FW_CFG_ID: u16 = 0x01;
/// `FW_CFG_NB_CPUS`.
pub const FW_CFG_NB_CPUS: u16 = 0x05;
/// `FW_CFG_KERNEL_SIZE`.
pub const FW_CFG_KERNEL_SIZE: u16 = 0x08;
/// `FW_CFG_INITRD_SIZE`.
pub const FW_CFG_INITRD_SIZE: u16 = 0x0b;
/// `FW_CFG_MAX_CPUS`.
pub const FW_CFG_MAX_CPUS: u16 = 0x0f;
/// `FW_CFG_KERNEL_DATA`.
pub const FW_CFG_KERNEL_DATA: u16 = 0x11;
/// `FW_CFG_INITRD_DATA`.
pub const FW_CFG_INITRD_DATA: u16 = 0x12;
/// `FW_CFG_CMDLINE_SIZE`.
pub const FW_CFG_CMDLINE_SIZE: u16 = 0x14;
/// `FW_CFG_CMDLINE_DATA`.
pub const FW_CFG_CMDLINE_DATA: u16 = 0x15;
/// `FW_CFG_SETUP_SIZE` (x86 only; reported as zero).
pub const FW_CFG_SETUP_SIZE: u16 = 0x17;
/// `FW_CFG_FILE_DIR`: the directory of named files.
pub const FW_CFG_FILE_DIR: u16 = 0x19;
/// First selector given to a named file.
pub const FW_CFG_FILE_FIRST: u16 = 0x20;

/// DMA control: error (set by the device).
pub const DMA_CTL_ERROR: u32 = 0x01;
/// DMA control: read from the item into guest memory.
pub const DMA_CTL_READ: u32 = 0x02;
/// DMA control: skip `length` bytes of the item.
pub const DMA_CTL_SKIP: u32 = 0x04;
/// DMA control: select the item in the high 16 bits first.
pub const DMA_CTL_SELECT: u32 = 0x08;
/// DMA control: write guest memory into the item.
pub const DMA_CTL_WRITE: u32 = 0x10;

/// The value the DMA address register reads as: "QEMU CFG" (big-endian).
const DMA_SIGNATURE: u64 = 0x5145_4d55_2043_4647;
/// Longest file name in the directory, including the terminating NUL.
const FILE_NAME_LEN: usize = 56;

#[derive(Clone, Debug, Default)]
struct Item {
    data: Vec<u8>,
    writable: bool,
}

/// The fw_cfg device: numbered items, a file directory and one pending DMA request.
#[derive(Debug)]
pub struct FwCfg {
    items: BTreeMap<u16, Item>,
    files: Vec<(String, u16)>,
    selected: u16,
    offset: usize,
    dma_high: u32,
    pending: Option<u64>,
    kick: Arc<AtomicBool>,
    /// DMA descriptors processed (diagnostics and tests).
    pub dma_requests: u64,
}

impl Default for FwCfg {
    fn default() -> Self {
        FwCfg::new()
    }
}

impl FwCfg {
    /// A device with the signature, the feature word (traditional + DMA) and an empty file
    /// directory.
    pub fn new() -> Self {
        let mut cfg = FwCfg {
            items: BTreeMap::new(),
            files: Vec::new(),
            selected: 0,
            offset: 0,
            dma_high: 0,
            pending: None,
            kick: Arc::new(AtomicBool::new(false)),
            dma_requests: 0,
        };
        cfg.add_item(FW_CFG_SIGNATURE, b"QEMU".to_vec());
        cfg.add_item(FW_CFG_ID, 3u32.to_le_bytes().to_vec());
        cfg.rebuild_directory();
        cfg
    }

    /// The flag raised when the guest posts a DMA descriptor.
    pub fn kick_flag(&self) -> Arc<AtomicBool> {
        self.kick.clone()
    }

    /// Set a numbered (non-file) item. Numeric items are little-endian, as QEMU stores them.
    pub fn add_item(&mut self, key: u16, data: Vec<u8>) {
        self.items.insert(
            key,
            Item {
                data,
                writable: false,
            },
        );
    }

    /// Set a little-endian 32-bit numbered item.
    pub fn add_u32(&mut self, key: u16, value: u32) {
        self.add_item(key, value.to_le_bytes().to_vec());
    }

    /// Add (or replace) a named file and return its selector.
    pub fn add_file(&mut self, name: &str, data: Vec<u8>, writable: bool) -> u16 {
        assert!(name.len() < FILE_NAME_LEN, "fw_cfg file name too long");
        let key = match self.files.iter().find(|(n, _)| n == name) {
            Some((_, key)) => *key,
            None => {
                let key = FW_CFG_FILE_FIRST + self.files.len() as u16;
                self.files.push((name.to_string(), key));
                key
            }
        };
        self.items.insert(key, Item { data, writable });
        self.rebuild_directory();
        key
    }

    /// The current contents of a named file.
    pub fn file(&self, name: &str) -> Option<&[u8]> {
        let (_, key) = self.files.iter().find(|(n, _)| n == name)?;
        self.items.get(key).map(|item| item.data.as_slice())
    }

    /// Names of the files in the directory, in selector order.
    pub fn file_names(&self) -> impl Iterator<Item = &str> {
        self.files.iter().map(|(name, _)| name.as_str())
    }

    fn rebuild_directory(&mut self) {
        // QEMU lists files sorted by name; the selectors stay in insertion order.
        let mut files = self.files.clone();
        files.sort();
        let mut dir = Vec::with_capacity(4 + files.len() * 64);
        dir.extend_from_slice(&(files.len() as u32).to_be_bytes());
        for (name, key) in &files {
            let size = self.items.get(key).map_or(0, |item| item.data.len());
            dir.extend_from_slice(&(size as u32).to_be_bytes());
            dir.extend_from_slice(&key.to_be_bytes());
            dir.extend_from_slice(&0u16.to_be_bytes());
            let mut field = [0u8; FILE_NAME_LEN];
            field[..name.len()].copy_from_slice(name.as_bytes());
            dir.extend_from_slice(&field);
        }
        self.items.insert(
            FW_CFG_FILE_DIR,
            Item {
                data: dir,
                writable: false,
            },
        );
    }

    fn select(&mut self, key: u16) {
        if std::env::var_os("ROX_FWCFG_TRACE").is_some() {
            eprintln!("fw_cfg: select {key:#x}");
        }
        // Bit 14 is QEMU's legacy "write" flag; it does not change the item.
        self.selected = key & !0x4000;
        self.offset = 0;
    }

    fn next_byte(&mut self) -> u8 {
        let byte = self
            .items
            .get(&self.selected)
            .and_then(|item| item.data.get(self.offset).copied())
            .unwrap_or(0);
        self.offset = self.offset.saturating_add(1);
        byte
    }

    /// Process the pending DMA descriptor, if any, against guest RAM.
    ///
    /// Returns whether a descriptor was processed.
    pub fn run_dma(&mut self, ram: &SharedRam) -> bool {
        let Some(address) = self.pending.take() else {
            return false;
        };
        self.kick.store(false, Ordering::Relaxed);
        self.dma_requests += 1;
        let mut desc = [0u8; 16];
        if ram.read(address, &mut desc).is_err() {
            return true;
        }
        let control = u32::from_be_bytes(desc[0..4].try_into().unwrap());
        let length = u32::from_be_bytes(desc[4..8].try_into().unwrap()) as usize;
        let target = u64::from_be_bytes(desc[8..16].try_into().unwrap());
        let status = self.transfer(ram, control, length, target);
        if std::env::var_os("ROX_FWCFG_TRACE").is_some() {
            let name = self
                .files
                .iter()
                .find(|(_, key)| *key == self.selected)
                .map_or("", |(name, _)| name.as_str());
            eprintln!(
                "fw_cfg: dma ctl={control:#x} len={length:#x} -> {target:#x} item={:#x} {name} status={status}",
                self.selected
            );
        }
        let _ = ram.write(address, &status.to_be_bytes());
        true
    }

    fn transfer(&mut self, ram: &SharedRam, control: u32, length: usize, target: u64) -> u32 {
        if control & DMA_CTL_SELECT != 0 {
            self.select((control >> 16) as u16);
        }
        let item = self.items.get(&self.selected);
        if control & DMA_CTL_READ != 0 {
            let mut buf = vec![0u8; length];
            if let Some(item) = item {
                let start = self.offset.min(item.data.len());
                let n = (item.data.len() - start).min(length);
                buf[..n].copy_from_slice(&item.data[start..start + n]);
            }
            self.offset = self.offset.saturating_add(length);
            if ram.write(target, &buf).is_err() {
                return DMA_CTL_ERROR;
            }
        } else if control & DMA_CTL_WRITE != 0 {
            let mut buf = vec![0u8; length];
            if ram.read(target, &mut buf).is_err() {
                return DMA_CTL_ERROR;
            }
            let offset = self.offset;
            let Some(item) = self
                .items
                .get_mut(&self.selected)
                .filter(|item| item.writable)
            else {
                return DMA_CTL_ERROR;
            };
            if offset + length > item.data.len() {
                return DMA_CTL_ERROR;
            }
            item.data[offset..offset + length].copy_from_slice(&buf);
            self.offset += length;
        } else if control & DMA_CTL_SKIP != 0 {
            self.offset = self.offset.saturating_add(length);
        }
        0
    }

    fn post_dma(&mut self, address: u64) {
        self.pending = Some(address);
        self.kick.store(true, Ordering::Relaxed);
    }
}

impl MmioDevice for FwCfg {
    fn name(&self) -> &'static str {
        "fw_cfg"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        match offset {
            0..=7 => {
                let mut bytes = [0u8; 8];
                for byte in bytes.iter_mut().take(size.bytes() as usize) {
                    *byte = self.next_byte();
                }
                u64::from_le_bytes(bytes)
            }
            0x10..=0x17 => {
                // Reading the DMA register returns the signature, big-endian in memory.
                let bytes = DMA_SIGNATURE.to_be_bytes();
                let start = (offset - 0x10) as usize;
                let mut out = [0u8; 8];
                let n = (size.bytes() as usize).min(8 - start);
                out[..n].copy_from_slice(&bytes[start..start + n]);
                u64::from_le_bytes(out)
            }
            _ => 0,
        }
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        match (offset, size) {
            (0x08, AccessSize::U16) => self.select((value as u16).swap_bytes()),
            (0x10, AccessSize::U64) => self.post_dma(value.swap_bytes()),
            (0x10, AccessSize::U32) => self.dma_high = (value as u32).swap_bytes(),
            (0x14, AccessSize::U32) => {
                let address =
                    (u64::from(self.dma_high) << 32) | u64::from((value as u32).swap_bytes());
                self.post_dma(address);
            }
            // Data writes are deprecated (QEMU ignores them since 2.4).
            _ => {}
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAM: u64 = 0x4000_0000;

    fn select(cfg: &mut FwCfg, key: u16) {
        cfg.write(0x08, AccessSize::U16, u64::from(key.swap_bytes()));
    }

    fn read_bytes(cfg: &mut FwCfg, n: usize) -> Vec<u8> {
        (0..n).map(|_| cfg.read(0, AccessSize::U8) as u8).collect()
    }

    #[test]
    fn signature_id_and_wide_data_reads() {
        let mut cfg = FwCfg::new();
        select(&mut cfg, FW_CFG_SIGNATURE);
        assert_eq!(read_bytes(&mut cfg, 4), b"QEMU");
        select(&mut cfg, FW_CFG_SIGNATURE);
        // A 4-byte load sees the bytes in stream order.
        assert_eq!(cfg.read(0, AccessSize::U32).to_le_bytes()[..4], *b"QEMU");
        select(&mut cfg, FW_CFG_ID);
        assert_eq!(cfg.read(0, AccessSize::U32), 3);
        // Past the end reads as zero.
        assert_eq!(cfg.read(0, AccessSize::U32), 0);
        assert_eq!(cfg.read(0x10, AccessSize::U64).to_le_bytes(), *b"QEMU CFG");
    }

    #[test]
    fn file_directory_is_big_endian_and_sorted() {
        let mut cfg = FwCfg::new();
        let b = cfg.add_file("etc/b", vec![1, 2, 3], false);
        let a = cfg.add_file("etc/a", vec![9; 10], false);
        assert_eq!((b, a), (0x20, 0x21));
        select(&mut cfg, FW_CFG_FILE_DIR);
        let dir = read_bytes(&mut cfg, 4 + 2 * 64);
        assert_eq!(u32::from_be_bytes(dir[0..4].try_into().unwrap()), 2);
        let entry = &dir[4..68];
        assert_eq!(u32::from_be_bytes(entry[0..4].try_into().unwrap()), 10);
        assert_eq!(u16::from_be_bytes(entry[4..6].try_into().unwrap()), 0x21);
        assert_eq!(&entry[8..13], b"etc/a");
        assert_eq!(entry[13], 0);
        // Replacing a file keeps its selector.
        assert_eq!(cfg.add_file("etc/b", vec![4], false), 0x20);
        assert_eq!(cfg.file("etc/b"), Some(&[4u8][..]));
    }

    fn post(cfg: &mut FwCfg, ram: &SharedRam, desc_at: u64, control: u32, len: u32, target: u64) {
        let mut desc = Vec::new();
        desc.extend_from_slice(&control.to_be_bytes());
        desc.extend_from_slice(&len.to_be_bytes());
        desc.extend_from_slice(&target.to_be_bytes());
        ram.write(desc_at, &desc).unwrap();
        // EDK2 writes the address as one byte-swapped 64-bit store.
        cfg.write(0x10, AccessSize::U64, desc_at.swap_bytes());
        assert!(cfg.kick_flag().load(Ordering::Relaxed));
        assert!(cfg.run_dma(ram));
        assert!(!cfg.kick_flag().load(Ordering::Relaxed));
    }

    fn control_word(ram: &SharedRam, at: u64) -> u32 {
        let mut b = [0u8; 4];
        ram.read(at, &mut b).unwrap();
        u32::from_be_bytes(b)
    }

    #[test]
    fn dma_select_read_skip_and_zero_fill() {
        let ram = SharedRam::new(RAM, 0x10000);
        let mut cfg = FwCfg::new();
        let key = cfg.add_file("etc/x", (0u8..32).collect(), false);
        let control = (u32::from(key) << 16) | DMA_CTL_SELECT | DMA_CTL_SKIP;
        post(&mut cfg, &ram, RAM, control, 4, 0);
        assert_eq!(control_word(&ram, RAM), 0);
        post(&mut cfg, &ram, RAM, DMA_CTL_READ, 8, RAM + 0x100);
        let mut out = [0u8; 8];
        ram.read(RAM + 0x100, &mut out).unwrap();
        assert_eq!(out, [4, 5, 6, 7, 8, 9, 10, 11]);
        // Reading past the end zero-fills.
        ram.write(RAM + 0x200, &[0xee; 32]).unwrap();
        post(&mut cfg, &ram, RAM, DMA_CTL_READ, 32, RAM + 0x200);
        let mut out = [0u8; 32];
        ram.read(RAM + 0x200, &mut out).unwrap();
        assert_eq!(&out[..20], &(12u8..32).collect::<Vec<_>>()[..]);
        assert!(out[20..].iter().all(|&b| b == 0));
    }

    #[test]
    fn dma_write_needs_a_writable_item_and_split_address_writes_work() {
        let ram = SharedRam::new(RAM, 0x10000);
        let mut cfg = FwCfg::new();
        let ro = cfg.add_file("etc/ro", vec![0; 4], false);
        let rw = cfg.add_file("etc/ramfb", vec![0; 28], true);
        ram.write(RAM + 0x100, &[7u8; 28]).unwrap();
        let control = (u32::from(ro) << 16) | DMA_CTL_SELECT | DMA_CTL_WRITE;
        post(&mut cfg, &ram, RAM, control, 4, RAM + 0x100);
        assert_eq!(control_word(&ram, RAM), DMA_CTL_ERROR);
        // The 32-bit split form: high half first, the low half starts the transfer.
        let control = (u32::from(rw) << 16) | DMA_CTL_SELECT | DMA_CTL_WRITE;
        let mut desc = Vec::new();
        desc.extend_from_slice(&control.to_be_bytes());
        desc.extend_from_slice(&28u32.to_be_bytes());
        desc.extend_from_slice(&(RAM + 0x100).to_be_bytes());
        ram.write(RAM + 0x40, &desc).unwrap();
        let address = RAM + 0x40;
        cfg.write(
            0x10,
            AccessSize::U32,
            u64::from(((address >> 32) as u32).swap_bytes()),
        );
        assert!(!cfg.kick_flag().load(Ordering::Relaxed));
        cfg.write(
            0x14,
            AccessSize::U32,
            u64::from((address as u32).swap_bytes()),
        );
        assert!(cfg.run_dma(&ram));
        assert_eq!(control_word(&ram, RAM + 0x40), 0);
        assert_eq!(cfg.file("etc/ramfb"), Some(&[7u8; 28][..]));
        assert_eq!(cfg.dma_requests, 2);
    }
}
