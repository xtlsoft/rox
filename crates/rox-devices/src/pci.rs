//! A PCIe ECAM host bridge and the modern virtio-pci transport.
//!
//! The bridge models the small part of PCI Express a Linux guest needs for virtio: a
//! pci-host-ecam-generic config-space window, one 32-bit memory BAR per function, the
//! conventional header and vendor capabilities, an MSI-X capability whose table and PBA live
//! in BAR 0, and INTx (INTA..INTD) interrupt pins.
//!
//! MSI-X is the primary interrupt path: the guest programs table entries with the GICv3 ITS
//! translation doorbell address and an EventID, enables MSI-X, and the function hands the
//! machine a message `(address, data, requester_id)` when a queue completes. The machine
//! writes it to the ITS, which translates it into an LPI. When MSI-X is disabled (or the
//! capability is hidden), the function falls back to the legacy INTx level and the machine
//! drives the INTA..INTD SPI as before, so the same device model works with or without an
//! ITS. PCIe root ports, bridges, PIO and non-X MSI are still not modelled.
//!
//! A function is a VirtioPci wrapping the same VirtioMmio negotiation core used by the MMIO
//! transport. The PCI-specific pieces are the four modern capabilities (COMMON_CFG,
//! NOTIFY_CFG, ISR_CFG, DEVICE_CFG), the common-configuration register layout, a doorbell in
//! the notify region and the read-to-clear ISR byte. Request processing stays in the machine
//! and reaches the core through VirtioTransport, so virtio-blk/net/9P behave identically on
//! either transport.
//!
//! BAR assignment is dynamic: a guest probes the BAR size by writing all ones, then programs
//! the address it allocated from the host bridge's memory window. The bridge routes accesses
//! inside that window to whichever function currently owns the address, so the same device
//! model works before and after firmware/kernel resource assignment.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::any::Any;

use crate::bus::{AccessSize, MmioDevice};
use crate::virtio::{
    CONFIG_OFFSET, MAX_QUEUES, VirtioConsoleConfig, VirtioInputConfig, VirtioMmio,
    VirtioQueueState, VirtioTransport,
};

/// PCI vendor ID of the virtio devices (Red Hat / the virtio specification).
pub const PCI_VENDOR_ID: u16 = 0x1af4;
/// Base of the modern virtio PCI device IDs: 0x1040 + virtio device ID.
pub const PCI_DEVICE_ID_BASE: u16 = 0x1040;
/// Size of the single 32-bit memory BAR each function exposes.
///
/// The virtio capabilities occupy the first 16 KiB; the MSI-X table and PBA live in the
/// upper half of the same BAR, as the PCI MSI-X specification requires.
pub const PCI_BAR_SIZE: u32 = 0x8000;
/// Index of the BAR carrying the virtio capabilities.
pub const PCI_BAR_INDEX: u8 = 0;
/// Offset of the modern common configuration inside BAR 0.
pub const COMMON_CFG_OFFSET: u32 = 0x0000;
/// Size of the common configuration structure (virtio 1.2 is 0x38, round up).
pub const COMMON_CFG_SIZE: u32 = 0x40;
/// Offset of the ISR status byte inside BAR 0.
pub const ISR_CFG_OFFSET: u32 = 0x1000;
/// Offset of the device-specific configuration inside BAR 0.
pub const DEVICE_CFG_OFFSET: u32 = 0x2000;
/// Size of the device-specific configuration window (fits the 9P mount tag).
pub const DEVICE_CFG_SIZE: u32 = 0x200;
/// Offset of the queue notify doorbells inside BAR 0.
pub const NOTIFY_CFG_OFFSET: u32 = 0x3000;
/// Size of the queue notify region.
pub const NOTIFY_CFG_SIZE: u32 = 0x100;
/// Upper bound on the number of functions the bridge exposes (one per device slot).
pub const PCI_MAX_FUNCTIONS: usize = 8;

/// PCI_CAP_ID_MSIX.
pub const PCI_CAP_ID_MSIX: u8 = 0x11;
/// Offset of the MSI-X table inside BAR 0 (8-byte aligned, 16 bytes per vector).
pub const MSIX_TABLE_OFFSET: u32 = 0x4000;
/// Offset of the MSI-X PBA inside BAR 0.
pub const MSIX_PBA_OFFSET: u32 = 0x5000;
/// Maximum MSI-X vectors a function offers (one per queue plus a config vector).
pub const MSIX_MAX_VECTORS: usize = 8;
/// Size of one MSI-X table entry.
const MSIX_ENTRY_SIZE: usize = 16;
/// Bytes of MSI-X table state kept in the function.
const MSIX_TABLE_SIZE: usize = MSIX_MAX_VECTORS * MSIX_ENTRY_SIZE;
/// Bytes of pending-bit-array state (one bit per vector, rounded up).
const MSIX_PBA_SIZE: usize = MSIX_MAX_VECTORS.div_ceil(8);

/// PCI_CAP_ID_VNDR (the vendor-specific capability used by virtio).
pub const PCI_CAP_ID_VENDOR: u8 = 0x09;
/// VIRTIO_PCI_CAP_COMMON_CFG.
pub const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
/// VIRTIO_PCI_CAP_NOTIFY_CFG.
pub const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
/// VIRTIO_PCI_CAP_ISR_CFG.
pub const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
/// VIRTIO_PCI_CAP_DEVICE_CFG.
pub const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;
/// PCI_COMMAND_MEMORY.
pub const PCI_COMMAND_MEMORY: u16 = 1 << 1;
/// PCI_COMMAND_MASTER.
pub const PCI_COMMAND_MASTER: u16 = 1 << 2;
/// PCI_COMMAND_INTX_DISABLE.
pub const PCI_COMMAND_INTX_DISABLE: u16 = 1 << 10;
/// PCI_STATUS_CAP_LIST.
pub const PCI_STATUS_CAP_LIST: u16 = 1 << 4;
/// Number of legacy INTx pins (INTA..INTD).
pub const PCI_INTX_PINS: u8 = 4;

/// Offset of the first vendor capability in config space.
const CAP_COMMON: u8 = 0x40;
const CAP_NOTIFY: u8 = 0x50;
const CAP_ISR: u8 = 0x64;
const CAP_DEVICE: u8 = 0x74;
const CAP_MSIX: u8 = 0x90;
/// Queue notify multiplier: queue n writes the doorbell at NOTIFY_CFG_OFFSET + n * 2.
const NOTIFY_OFF_MULTIPLIER: u32 = 2;

fn write_u16(cfg: &mut [u8; 256], offset: usize, value: u16) {
    cfg[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn write_u32(cfg: &mut [u8; 256], offset: usize, value: u32) {
    cfg[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn read_u16(cfg: &[u8; 256], offset: usize) -> u16 {
    u16::from_le_bytes([cfg[offset], cfg[offset + 1]])
}

/// Add one vendor-specific virtio capability to a config space.
fn push_cap(
    cfg: &mut [u8; 256],
    offset: u8,
    next: u8,
    cap_type: u8,
    region_offset: u32,
    region_size: u32,
) {
    let at = usize::from(offset);
    cfg[at] = PCI_CAP_ID_VENDOR;
    cfg[at + 1] = next;
    cfg[at + 2] = if cap_type == VIRTIO_PCI_CAP_NOTIFY_CFG {
        20
    } else {
        16
    };
    cfg[at + 3] = cap_type;
    cfg[at + 4] = PCI_BAR_INDEX;
    cfg[at + 5] = 0;
    cfg[at + 6] = 0;
    cfg[at + 7] = 0;
    write_u32(cfg, at + 8, region_offset);
    write_u32(cfg, at + 12, region_size);
    if cap_type == VIRTIO_PCI_CAP_NOTIFY_CFG {
        write_u32(cfg, at + 16, NOTIFY_OFF_MULTIPLIER);
    }
}

/// A virtio function attached to the PCIe host bridge.
#[derive(Debug)]
pub struct VirtioPci {
    /// Transport negotiation and device config shared with virtio-mmio.
    core: VirtioMmio,
    /// PCI device number (slot) assigned by the host bridge.
    slot: u8,
    /// INTx pin, 1..=4 (INTA..INTD).
    pin: u8,
    /// Programmed 32-bit memory BAR address (zero until the guest assigns one).
    bar: u32,
    /// Whether the last BAR write was the all-ones size probe.
    bar_probe: bool,
    /// 256-byte type-0 PCI configuration header plus capabilities.
    config: [u8; 256],
    /// msix_config word (config-vector index, VIRTIO_MSI_NO_VECTOR when unused).
    msix_config: u16,
    /// Per-queue queue_msix_vector words.
    queue_msix: [u16; MAX_QUEUES],
    /// Whether the MSI-X capability is exposed (tests hide it to exercise INTx).
    msix_supported: bool,
    /// MSI-X Message Control: table size in bits 10:0, function mask in bit 14, enable in
    /// bit 15. The table-size field is read-only.
    msix_control: u16,
    /// Raw MSI-X table bytes: address, data and vector-control words per vector.
    msix_table: [u8; MSIX_TABLE_SIZE],
    /// MSI-X pending bits: a vector whose message was suppressed by its mask.
    msix_pba: u32,
    /// Vectors with a message waiting to be taken by the machine.
    msix_pending: u32,
}

impl VirtioPci {
    fn new(core: VirtioMmio) -> Self {
        let mut config = [0u8; 256];
        let device_id = PCI_DEVICE_ID_BASE + core.device_id() as u16;
        write_u16(&mut config, 0x00, PCI_VENDOR_ID);
        write_u16(&mut config, 0x02, device_id);
        write_u16(&mut config, 0x06, PCI_STATUS_CAP_LIST);
        config[0x08] = 1; // revision
        let (class, subclass) = match core.device_id() {
            crate::virtio::DEVICE_ID_BLOCK => (0x01, 0x00),
            crate::virtio::DEVICE_ID_NET => (0x02, 0x00),
            crate::virtio::DEVICE_ID_CONSOLE => (0x07, 0x80),
            // PCI_CLASS_INPUT_OTHER: input devices are class 09, subclass 80.
            crate::virtio::DEVICE_ID_INPUT => (0x09, 0x80),
            // PCI_CLASS_MEMORY_OTHER: the balloon is a memory controller (05/80).
            crate::virtio::DEVICE_ID_BALLOON => (0x05, 0x80),
            _ => (0xff, 0x00),
        };
        config[0x0a] = subclass;
        config[0x0b] = class;
        // Type-0 header, single function.
        config[0x0e] = 0;
        write_u16(&mut config, 0x2c, PCI_VENDOR_ID);
        write_u16(&mut config, 0x2e, device_id);
        config[0x34] = CAP_COMMON;
        push_cap(
            &mut config,
            CAP_COMMON,
            CAP_NOTIFY,
            VIRTIO_PCI_CAP_COMMON_CFG,
            COMMON_CFG_OFFSET,
            COMMON_CFG_SIZE,
        );
        push_cap(
            &mut config,
            CAP_NOTIFY,
            CAP_ISR,
            VIRTIO_PCI_CAP_NOTIFY_CFG,
            NOTIFY_CFG_OFFSET,
            NOTIFY_CFG_SIZE,
        );
        push_cap(
            &mut config,
            CAP_ISR,
            CAP_DEVICE,
            VIRTIO_PCI_CAP_ISR_CFG,
            ISR_CFG_OFFSET,
            1,
        );
        push_cap(
            &mut config,
            CAP_DEVICE,
            CAP_MSIX,
            VIRTIO_PCI_CAP_DEVICE_CFG,
            DEVICE_CFG_OFFSET,
            DEVICE_CFG_SIZE,
        );
        // MSI-X capability: table size = one vector per queue plus a config vector, table
        // and PBA in BAR 0. Linux's virtio-pci driver allocates exactly this many vectors.
        let vectors = (core.queue_count() as usize + 1).min(MSIX_MAX_VECTORS);
        let msix_control = (vectors as u16 - 1) & 0x7ff;
        config[usize::from(CAP_MSIX)] = PCI_CAP_ID_MSIX;
        config[usize::from(CAP_MSIX) + 1] = 0;
        write_u16(&mut config, usize::from(CAP_MSIX) + 2, msix_control);
        write_u32(&mut config, usize::from(CAP_MSIX) + 4, MSIX_TABLE_OFFSET);
        write_u32(&mut config, usize::from(CAP_MSIX) + 8, MSIX_PBA_OFFSET);
        VirtioPci {
            core,
            slot: 0,
            pin: 1,
            bar: 0,
            bar_probe: false,
            config,
            msix_config: 0xffff,
            queue_msix: [0xffff; MAX_QUEUES],
            msix_supported: true,
            msix_control,
            msix_table: [0; MSIX_TABLE_SIZE],
            msix_pba: 0,
            msix_pending: 0,
        }
    }

    /// Number of MSI-X vectors this function offers.
    pub fn msix_vectors(&self) -> usize {
        (self.core.queue_count() as usize + 1).min(MSIX_MAX_VECTORS)
    }

    /// Whether the MSI-X capability is exposed in config space.
    pub const fn msix_supported(&self) -> bool {
        self.msix_supported
    }

    /// Whether the guest enabled MSI-X (Message Control.Enable).
    pub const fn msix_enabled(&self) -> bool {
        self.msix_supported && self.msix_control & (1 << 15) != 0
    }

    /// Whether the guest masked every vector (Message Control.Function Mask).
    pub const fn msix_function_masked(&self) -> bool {
        self.msix_control & (1 << 14) != 0
    }

    /// The PCIe requester ID (DeviceID) the ITS sees for this function.
    ///
    /// Bus 0, function 0: `(device << 3) | function`.
    pub const fn msi_devid(&self) -> u32 {
        (self.slot as u32) << 3
    }

    /// Expose or hide the MSI-X capability.
    ///
    /// Hiding it is how tests (and a guest without an ITS) exercise the INTx fallback: the
    /// capability disappears from the chain and the function keeps its level interrupt.
    pub fn set_msix_supported(&mut self, supported: bool) {
        self.msix_supported = supported;
        if supported {
            self.config[usize::from(CAP_DEVICE) + 1] = CAP_MSIX;
        } else {
            self.config[usize::from(CAP_DEVICE) + 1] = 0;
            self.msix_control &= 0x7ff;
            self.msix_pending = 0;
            self.msix_pba = 0;
        }
        write_u16(
            &mut self.config,
            usize::from(CAP_MSIX) + 2,
            self.msix_control,
        );
    }

    /// Reset the MSI-X function state (device reset).
    pub fn reset_msix(&mut self) {
        self.msix_control = (self.msix_vectors() as u16 - 1) & 0x7ff;
        self.msix_table = [0; MSIX_TABLE_SIZE];
        self.msix_pba = 0;
        self.msix_pending = 0;
        write_u16(
            &mut self.config,
            usize::from(CAP_MSIX) + 2,
            self.msix_control,
        );
    }

    fn msix_vector_masked(&self, vector: u16) -> bool {
        let base = vector as usize * MSIX_ENTRY_SIZE;
        self.msix_table[base + 12] & 1 != 0
    }

    fn msix_entry(&self, vector: u16) -> (u64, u32) {
        let base = vector as usize * MSIX_ENTRY_SIZE;
        let mut address = [0u8; 8];
        address.copy_from_slice(&self.msix_table[base..base + 8]);
        let mut data = [0u8; 4];
        data.copy_from_slice(&self.msix_table[base + 8..base + 12]);
        (u64::from_le_bytes(address), u32::from_le_bytes(data))
    }

    /// Queue a message for `vector`, or set its pending bit when masked.
    fn raise_msix_vector(&mut self, vector: u16) {
        if vector as usize >= self.msix_vectors() {
            return;
        }
        let bit = 1u32 << vector;
        if self.msix_function_masked() || self.msix_vector_masked(vector) {
            self.msix_pba |= bit;
        } else {
            self.msix_pending |= bit;
        }
    }

    /// Move a masked vector's pending bit into the delivery set after it is unmasked.
    fn refresh_msix_masks(&mut self) {
        if !self.msix_enabled() || self.msix_function_masked() {
            return;
        }
        for vector in 0..self.msix_vectors() as u16 {
            let bit = 1u32 << vector;
            if self.msix_pba & bit != 0 && !self.msix_vector_masked(vector) {
                self.msix_pba &= !bit;
                self.msix_pending |= bit;
            }
        }
    }

    fn read_table_bytes(&self, base: u32, bytes: &[u8], offset: u64, size: AccessSize) -> u64 {
        let start = (offset - u64::from(base)) as usize;
        let count = (size.bytes() as usize).min(8);
        let mut value = 0u64;
        for index in 0..count {
            if let Some(byte) = bytes.get(start + index) {
                value |= u64::from(*byte) << (index * 8);
            }
        }
        value
    }

    /// A modern virtio block function.
    pub fn block(capacity_sectors: u64, read_only: bool) -> Self {
        Self::new(VirtioMmio::block(capacity_sectors, read_only))
    }

    /// A modern virtio network function.
    pub fn net(mac: [u8; 6]) -> Self {
        Self::new(VirtioMmio::net(mac))
    }

    /// A modern virtio 9P function with a mount tag.
    pub fn ninep(tag: &[u8]) -> Option<Self> {
        VirtioMmio::ninep(tag).map(Self::new)
    }

    /// A modern multiport virtio console function.
    pub fn console(config: VirtioConsoleConfig) -> Self {
        Self::new(VirtioMmio::console(config))
    }

    /// A modern virtio entropy function.
    pub fn rng() -> Self {
        Self::new(VirtioMmio::rng())
    }

    /// A modern virtio memory balloon function with the given host target.
    pub fn balloon(num_pages: u32) -> Self {
        Self::new(VirtioMmio::balloon(num_pages))
    }

    /// A modern virtio input function (keyboard or pointer/tablet).
    pub fn input(config: VirtioInputConfig) -> Self {
        Self::new(VirtioMmio::input(config))
    }

    /// Assign the PCI device slot and its INTx pin (called by the host bridge).
    pub fn set_slot(&mut self, slot: u8) {
        self.slot = slot;
        self.pin = (slot.saturating_sub(1) % PCI_INTX_PINS) + 1;
        self.config[0x3d] = self.pin;
    }

    /// The PCI device number this function uses.
    pub const fn slot(&self) -> u8 {
        self.slot
    }

    /// The INTx pin this function asserts (1 = INTA).
    pub const fn intx_pin(&self) -> u8 {
        self.pin
    }

    /// The programmed BAR address, or None before the guest assigns one.
    pub const fn bar_address(&self) -> Option<u32> {
        if self.bar == 0 { None } else { Some(self.bar) }
    }

    /// Whether the function currently decodes its memory BAR.
    pub fn memory_enabled(&self) -> bool {
        read_u16(&self.config, 0x04) & PCI_COMMAND_MEMORY != 0 && self.bar != 0
    }

    /// The negotiated transport core.
    pub const fn core(&self) -> &VirtioMmio {
        &self.core
    }

    /// The negotiated transport core, mutably.
    pub const fn core_mut(&mut self) -> &mut VirtioMmio {
        &mut self.core
    }

    const fn bar_mask(&self) -> u32 {
        !(PCI_BAR_SIZE - 1)
    }

    fn config_byte(&self, offset: u16) -> u8 {
        if (0x10..0x14).contains(&offset) {
            let value = if self.bar_probe {
                self.bar_mask()
            } else {
                self.bar
            };
            return (value >> ((offset - 0x10) * 8)) as u8;
        }
        if usize::from(offset) < self.config.len() {
            self.config[usize::from(offset)]
        } else {
            0
        }
    }

    /// Read a little-endian value from the type-0 config space. Absent bytes read as zero.
    pub fn config_read(&self, offset: u16, size: AccessSize) -> u64 {
        let mut value = 0u64;
        for index in 0..size.bytes() as u16 {
            value |= u64::from(self.config_byte(offset.wrapping_add(index))) << (index * 8);
        }
        value & size.mask()
    }

    /// Write the type-0 config space, implementing BAR sizing and the writable header fields.
    pub fn config_write(&mut self, offset: u16, size: AccessSize, value: u64) {
        if (0x10..0x14).contains(&offset) {
            // Linux probes a BAR by writing all ones and reading the size mask, then writes
            // the assigned address. Only 32-bit BAR0 writes occur for this layout.
            if size == AccessSize::U32 && offset == 0x10 {
                let value = value as u32;
                if value == 0xffff_ffff {
                    self.bar_probe = true;
                } else {
                    self.bar = value & self.bar_mask();
                    self.bar_probe = false;
                    self.config[0x10..0x14].copy_from_slice(&self.bar.to_le_bytes());
                }
            }
            return;
        }
        if offset >= 0x100 {
            return;
        }
        // MSI-X Message Control is the only writable field of the capability. The table
        // size is read-only; Linux writes enable/function-mask through a 16-bit store.
        let msix_control = u16::from(CAP_MSIX) + 2;
        if self.msix_supported && (msix_control..msix_control + 2).contains(&offset) {
            let shift = u32::from(offset - msix_control) * 8;
            let mask = (size.mask() as u16) << shift;
            let bits = ((value as u16) & size.mask() as u16) << shift;
            let size_field = self.msix_control & 0x7ff;
            self.msix_control = (self.msix_control & !mask) | bits;
            self.msix_control = (self.msix_control & !0x7ff) | size_field;
            if !self.msix_enabled() {
                self.msix_pending = 0;
            }
            write_u16(
                &mut self.config,
                usize::from(CAP_MSIX) + 2,
                self.msix_control,
            );
            self.refresh_msix_masks();
            return;
        }
        match offset {
            0x04 => {
                let command = (value as u16)
                    & (PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER | PCI_COMMAND_INTX_DISABLE);
                self.config[0x04..0x06].copy_from_slice(&command.to_le_bytes());
            }
            0x06 => {
                // Status bits are write-one-to-clear; CAP_LIST is permanently set.
                let current = read_u16(&self.config, 0x06);
                let cleared = current & !(value as u16);
                write_u16(&mut self.config, 0x06, cleared | PCI_STATUS_CAP_LIST);
            }
            0x0c | 0x0d | 0x3c => {
                self.config[usize::from(offset)] = value as u8;
            }
            _ => {
                // Byte and halfword writes to the remaining writable low header words.
                if size == AccessSize::U8 {
                    self.config[usize::from(offset)] = value as u8;
                }
            }
        }
    }

    fn selected_queue(&mut self) -> u32 {
        self.core.read(0x030, AccessSize::U32) as u32
    }

    fn queue_selected(&mut self) -> bool {
        self.selected_queue() < self.core.queue_count()
    }

    fn queue_state(&mut self) -> VirtioQueueState {
        let index = self.selected_queue();
        self.core.queue_state(index)
    }

    fn common_byte(&mut self, offset: u32) -> u8 {
        let byte = |value: u64, base: u32, width: u32| {
            let index = offset.saturating_sub(base);
            if index < width {
                ((value >> (index * 8)) & 0xff) as u8
            } else {
                0
            }
        };
        match offset {
            0x000..=0x003 => byte(self.core.read(0x014, AccessSize::U32), 0x000, 4),
            0x004..=0x007 => byte(self.core.read(0x010, AccessSize::U32), 0x004, 4),
            0x008..=0x00b => byte(self.core.read(0x024, AccessSize::U32), 0x008, 4),
            0x00c..=0x00f => byte(self.core.read(0x020, AccessSize::U32), 0x00c, 4),
            0x010..=0x011 => byte(u64::from(self.msix_config), 0x010, 2),
            0x012..=0x013 => byte(u64::from(self.core.queue_count() as u16), 0x012, 2),
            0x014 => self.core.read(0x070, AccessSize::U32) as u8,
            0x015 => self.core.read(0x0fc, AccessSize::U32) as u8,
            0x016..=0x017 => byte(
                u64::from(self.core.read(0x030, AccessSize::U32) as u16),
                0x016,
                2,
            ),
            0x018..=0x019 => {
                // queue_size reports the maximum supported size before the driver programs
                // a queue; the PCI common config has no separate QueueNumMax register.
                let state = self.queue_state();
                let size = if state.num == 0 {
                    self.core.read(0x034, AccessSize::U32) as u16
                } else {
                    state.num as u16
                };
                byte(u64::from(size), 0x018, 2)
            }
            0x01a..=0x01b => {
                let index = self.selected_queue() as usize;
                let value = self.queue_msix.get(index).copied().unwrap_or(0xffff);
                byte(u64::from(value), 0x01a, 2)
            }
            0x01c..=0x01d => byte(
                u64::from(self.core.read(0x044, AccessSize::U32) as u16),
                0x01c,
                2,
            ),
            0x01e..=0x01f => {
                let value = if self.queue_selected() {
                    self.selected_queue() as u16
                } else {
                    0
                };
                byte(u64::from(value), 0x01e, 2)
            }
            0x020..=0x027 => byte(self.queue_state().desc, 0x020, 8),
            0x028..=0x02f => byte(self.queue_state().driver, 0x028, 8),
            0x030..=0x037 => byte(self.queue_state().device, 0x030, 8),
            _ => 0,
        }
    }

    fn common_read(&mut self, offset: u32, size: AccessSize) -> u64 {
        let mut value = 0u64;
        for index in 0..size.bytes() as u32 {
            value |= u64::from(self.common_byte(offset.wrapping_add(index))) << (index * 8);
        }
        value & size.mask()
    }

    fn select_queue(index: u32) -> usize {
        if index < MAX_QUEUES as u32 {
            index as usize
        } else {
            MAX_QUEUES
        }
    }

    fn common_write(&mut self, offset: u32, size: AccessSize, value: u64) {
        let value32 = value as u32;
        match offset {
            0x000 => self.core.write(0x014, AccessSize::U32, u64::from(value32)),
            0x008 => self.core.write(0x024, AccessSize::U32, u64::from(value32)),
            0x00c => self.core.write(0x020, AccessSize::U32, u64::from(value32)),
            0x010 => self.msix_config = value32 as u16,
            0x014 => self.core.write(0x070, AccessSize::U8, u64::from(value32)),
            0x016 => self.core.write(0x030, AccessSize::U32, u64::from(value32)),
            0x018 => self.core.write(0x038, AccessSize::U32, u64::from(value32)),
            0x01a => {
                let selected = self.selected_queue();
                let index = Self::select_queue(selected);
                if index < MAX_QUEUES {
                    self.queue_msix[index] = value32 as u16;
                }
            }
            0x01c => self.core.write(0x044, AccessSize::U32, u64::from(value32)),
            0x020 => {
                self.core.write(0x080, AccessSize::U32, u64::from(value32));
                if size == AccessSize::U64 {
                    self.core
                        .write(0x084, AccessSize::U32, u64::from((value >> 32) as u32));
                }
            }
            0x024 => self.core.write(0x084, AccessSize::U32, u64::from(value32)),
            0x028 => {
                self.core.write(0x090, AccessSize::U32, u64::from(value32));
                if size == AccessSize::U64 {
                    self.core
                        .write(0x094, AccessSize::U32, u64::from((value >> 32) as u32));
                }
            }
            0x02c => self.core.write(0x094, AccessSize::U32, u64::from(value32)),
            0x030 => {
                self.core.write(0x0a0, AccessSize::U32, u64::from(value32));
                if size == AccessSize::U64 {
                    self.core
                        .write(0x0a4, AccessSize::U32, u64::from((value >> 32) as u32));
                }
            }
            0x034 => self.core.write(0x0a4, AccessSize::U32, u64::from(value32)),
            _ => {}
        }
    }

    fn device_read(&mut self, offset: u32, size: AccessSize) -> u64 {
        if offset >= DEVICE_CFG_SIZE {
            return 0;
        }
        self.core.read(CONFIG_OFFSET + u64::from(offset), size)
    }

    fn isr_read(&mut self, size: AccessSize) -> u64 {
        let status = self.core.interrupt_status();
        if status != 0 {
            self.core.write(0x064, AccessSize::U32, u64::from(status));
        }
        u64::from(status & 0xff) & size.mask()
    }

    /// Read a register in the BAR window (offset relative to the BAR base).
    pub fn bar_read(&mut self, offset: u64, size: AccessSize) -> u64 {
        match offset {
            o if o < u64::from(COMMON_CFG_SIZE) => self.common_read(o as u32, size),
            o if o == u64::from(ISR_CFG_OFFSET) => self.isr_read(size),
            o if (u64::from(DEVICE_CFG_OFFSET)..u64::from(DEVICE_CFG_OFFSET + DEVICE_CFG_SIZE))
                .contains(&o) =>
            {
                self.device_read((o - u64::from(DEVICE_CFG_OFFSET)) as u32, size)
            }
            o if (u64::from(MSIX_TABLE_OFFSET)
                ..u64::from(MSIX_TABLE_OFFSET) + MSIX_TABLE_SIZE as u64)
                .contains(&o) =>
            {
                self.read_table_bytes(MSIX_TABLE_OFFSET, &self.msix_table, o, size)
            }
            o if (u64::from(MSIX_PBA_OFFSET)
                ..u64::from(MSIX_PBA_OFFSET) + MSIX_PBA_SIZE as u64)
                .contains(&o) =>
            {
                let pba = self.msix_pba.to_le_bytes();
                self.read_table_bytes(MSIX_PBA_OFFSET, &pba, o, size)
            }
            _ => 0,
        }
    }

    /// Write a register in the BAR window (offset relative to the BAR base).
    pub fn bar_write(&mut self, offset: u64, size: AccessSize, value: u64) {
        if offset < u64::from(COMMON_CFG_SIZE) {
            self.common_write(offset as u32, size, value);
        } else if (u64::from(NOTIFY_CFG_OFFSET)..u64::from(NOTIFY_CFG_OFFSET + NOTIFY_CFG_SIZE))
            .contains(&offset)
        {
            // The driver writes the queue index into queue n's 16-bit doorbell. The value
            // is authoritative; the address is a fallback for drivers that write another
            // value with the documented multiplier.
            let written = value as u32;
            let queue = if written < self.core.queue_count() {
                written
            } else {
                (offset.saturating_sub(u64::from(NOTIFY_CFG_OFFSET)) / 2) as u32
            };
            if queue < self.core.queue_count() {
                self.core.write(0x050, AccessSize::U32, u64::from(queue));
            }
        } else if (u64::from(DEVICE_CFG_OFFSET)..u64::from(DEVICE_CFG_OFFSET + DEVICE_CFG_SIZE))
            .contains(&offset)
        {
            // The device-specific config space is read-only for most devices, but
            // virtio-input exposes writable `select`/`subsel` bytes here.
            self.core.write(
                CONFIG_OFFSET + (offset - u64::from(DEVICE_CFG_OFFSET)),
                size,
                value,
            );
        } else if (u64::from(MSIX_TABLE_OFFSET)
            ..u64::from(MSIX_TABLE_OFFSET) + MSIX_TABLE_SIZE as u64)
            .contains(&offset)
        {
            // The table is plain memory owned by the guest; partial writes (address/data/
            // control words) must be preserved byte-for-byte.
            let start = (offset - u64::from(MSIX_TABLE_OFFSET)) as usize;
            for index in 0..size.bytes() as usize {
                if let Some(byte) = self.msix_table.get_mut(start + index) {
                    *byte = (value >> (index * 8)) as u8;
                }
            }
            self.refresh_msix_masks();
        }
        // The ISR, device config and PBA regions are read-only.
    }
}

impl VirtioTransport for VirtioPci {
    fn device_id(&self) -> u32 {
        self.core.device_id()
    }

    fn features(&self) -> u64 {
        self.core.features()
    }

    fn status(&self) -> u32 {
        self.core.status()
    }

    fn driver_ready(&self) -> bool {
        self.core.driver_ready()
    }

    fn queue_count(&self) -> u32 {
        self.core.queue_count()
    }

    fn queue_state(&self, index: u32) -> VirtioQueueState {
        self.core.queue_state(index)
    }

    fn take_notification(&mut self) -> bool {
        self.core.take_notification()
    }

    fn take_notifications(&mut self) -> u32 {
        self.core.take_notifications()
    }

    fn signal_used(&mut self) {
        self.core.signal_used();
    }

    fn signal_used_queue(&mut self, queue: u32) {
        self.core.signal_used();
        if !self.msix_enabled() {
            return;
        }
        let vector = self
            .queue_msix
            .get(queue as usize)
            .copied()
            .unwrap_or(0xffff);
        self.raise_msix_vector(vector);
    }

    fn take_msi(&mut self) -> Option<(u64, u32, u32)> {
        if !self.msix_enabled() || self.msix_pending == 0 {
            return None;
        }
        let vector = self.msix_pending.trailing_zeros() as u16;
        self.msix_pending &= !(1u32 << vector);
        let (address, data) = self.msix_entry(vector);
        if address == 0 {
            // The driver enabled MSI-X before programming this vector's message.
            return None;
        }
        Some((address, data, self.msi_devid()))
    }

    fn irq_level(&self) -> bool {
        // MSI-X and INTx are mutually exclusive: while MSI-X is enabled the function must
        // not assert its legacy pin, and INTx_DISABLE masks it when the guest asks.
        !self.msix_enabled()
            && self.core.irq_level()
            && read_u16(&self.config, 0x04) & PCI_COMMAND_INTX_DISABLE == 0
    }

    fn reset(&mut self) {
        self.core.reset();
    }

    fn is_block(&self) -> bool {
        self.core.is_block()
    }

    fn is_net(&self) -> bool {
        self.core.is_net()
    }

    fn is_9p(&self) -> bool {
        self.core.is_9p()
    }

    fn is_console(&self) -> bool {
        self.core.is_console()
    }

    fn is_rng(&self) -> bool {
        self.core.is_rng()
    }

    fn is_input(&self) -> bool {
        self.core.is_input()
    }

    fn is_balloon(&self) -> bool {
        self.core.is_balloon()
    }

    fn balloon_config(&self) -> Option<(u32, u32)> {
        self.core
            .balloon_config()
            .map(|config| (config.num_pages, config.actual))
    }

    fn set_balloon_target(&mut self, num_pages: u32) {
        self.core.set_balloon_target(num_pages);
    }

    fn set_balloon_actual(&mut self, actual: u32) {
        self.core.set_balloon_actual(actual);
    }

    fn signal_config_change(&mut self) {
        self.core.signal_config_change();
        if !self.msix_enabled() {
            return;
        }
        let vector = self.msix_config;
        self.raise_msix_vector(vector);
    }
}


/// Bus-master (DMA) access to guest physical memory for a [PciFunction].
pub trait DmaMemory {
    /// Read guest memory at `address`; false when the range is not RAM.
    fn dma_read(&self, address: u64, buf: &mut [u8]) -> bool;
    /// Write guest memory at `address`; false when the range is not RAM.
    fn dma_write(&self, address: u64, buf: &[u8]) -> bool;
}

/// A non-virtio PCI function (NVMe, xHCI, ...) attached to the [PciHost].
///
/// The host decodes ECAM and forwards config accesses for the function's slot; BAR accesses
/// are offered to every function with absolute addresses. Device work that needs guest
/// memory runs in [PciFunction::poll], called by the machine outside any vCPU's MMIO access.
pub trait PciFunction: core::fmt::Debug + Send + Any {
    /// Read `size` bytes of config space at `reg` (below 0x100).
    fn config_read(&mut self, reg: u16, size: AccessSize) -> u64;
    /// Write config space.
    fn config_write(&mut self, reg: u16, size: AccessSize, value: u64);
    /// Read an absolute bus address if one of the function's BARs decodes it.
    fn mmio_read(&mut self, address: u64, size: AccessSize) -> Option<u64>;
    /// Write an absolute bus address; false when no BAR decodes it.
    fn mmio_write(&mut self, address: u64, size: AccessSize, value: u64) -> bool;
    /// Record the device number the function sits at (sets the INTx pin and requester ID).
    fn set_slot(&mut self, slot: u8);
    /// Power-on reset, including BAR assignment.
    fn reset(&mut self);
    /// Hide MSI-X so the legacy INTx path is used.
    fn disable_msix(&mut self) {}
    /// Whether the function asserts its INTx line.
    fn irq_level(&self) -> bool;
    /// Run pending device work against guest memory.
    fn poll(&mut self, dma: &dyn DmaMemory);
    /// Next pending MSI-X message as (address, data, requester id).
    fn take_msi(&mut self) -> Option<(u64, u32, u32)>;
    /// Upcast for downcasting to the concrete device.
    fn as_any(&self) -> &dyn Any;
    /// Upcast for downcasting to the concrete device, mutably.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// A PCIe ECAM host bridge with a flat 32-bit memory window for function BARs.
#[derive(Debug)]
pub struct PciHost {
    mmio_base: u64,
    ecam_offset: u64,
    ecam_size: u64,
    functions: Vec<Option<VirtioPci>>,
    /// Non-virtio functions by function index (their `functions` entry stays None).
    others: Vec<(usize, Box<dyn PciFunction>)>,
}

impl PciHost {
    /// Create a bridge whose config window starts at ecam_offset inside the registered
    /// MMIO range and whose function BARs live at absolute addresses in [mmio_base, ...).
    pub fn new(mmio_base: u64, ecam_offset: u64, ecam_size: u64) -> Self {
        PciHost {
            mmio_base,
            ecam_offset,
            ecam_size,
            functions: Vec::new(),
            others: Vec::new(),
        }
    }

    /// Attach a non-virtio function in the next free slot. Returns its function index.
    pub fn add_function(&mut self, mut function: Box<dyn PciFunction>) -> Option<usize> {
        if self.functions.len() >= PCI_MAX_FUNCTIONS {
            return None;
        }
        let index = self.functions.len();
        function.set_slot((index + 1) as u8);
        self.functions.push(None);
        self.others.push((index, function));
        Some(index)
    }

    /// Detach the non-virtio function at index.
    pub fn remove_function(&mut self, index: usize) {
        self.others.retain(|(at, _)| *at != index);
    }

    /// The non-virtio function at index, downcast to its concrete type.
    pub fn function_mut<T: PciFunction>(&mut self, index: usize) -> Option<&mut T> {
        self.others
            .iter_mut()
            .find(|(at, _)| *at == index)
            .and_then(|(_, f)| f.as_any_mut().downcast_mut::<T>())
    }

    /// The first non-virtio function of type `T`, with its function index.
    pub fn find_function_mut<T: PciFunction>(&mut self) -> Option<(usize, &mut T)> {
        self.others
            .iter_mut()
            .find_map(|(at, f)| f.as_any_mut().downcast_mut::<T>().map(|f| (*at, f)))
    }

    /// Whether any non-virtio function is attached.
    pub fn has_functions(&self) -> bool {
        !self.others.is_empty()
    }

    /// Poll every non-virtio function and collect their MSI messages and INTx levels.
    ///
    /// Returns (messages, levels) where levels holds (function index, INTx level).
    #[allow(clippy::type_complexity)]
    pub fn poll_functions(
        &mut self,
        dma: &dyn DmaMemory,
    ) -> (Vec<(u64, u32, u32)>, Vec<(usize, bool)>) {
        let mut messages = Vec::new();
        let mut levels = Vec::new();
        for (index, function) in &mut self.others {
            function.poll(dma);
            while let Some(message) = function.take_msi() {
                messages.push(message);
            }
            levels.push((*index, function.irq_level()));
        }
        (messages, levels)
    }

    fn other_mut(&mut self, index: usize) -> Option<&mut Box<dyn PciFunction>> {
        self.others
            .iter_mut()
            .find(|(at, _)| *at == index)
            .map(|(_, f)| f)
    }

    /// Attach a virtio function in the next free slot. Returns its function index.
    pub fn add_virtio(&mut self, mut device: VirtioPci) -> Option<usize> {
        if self.functions.len() >= PCI_MAX_FUNCTIONS {
            return None;
        }
        let index = self.functions.len();
        device.set_slot((index + 1) as u8);
        self.functions.push(Some(device));
        Some(index)
    }

    /// Detach the function at index, keeping later function indexes stable.
    pub fn remove_virtio(&mut self, index: usize) {
        if let Some(slot) = self.functions.get_mut(index) {
            *slot = None;
        }
    }

    /// The virtio function at index.
    pub fn virtio(&self, index: usize) -> Option<&VirtioPci> {
        self.functions.get(index).and_then(Option::as_ref)
    }

    /// The virtio function at index, mutably.
    pub fn virtio_mut(&mut self, index: usize) -> Option<&mut VirtioPci> {
        self.functions.get_mut(index).and_then(Option::as_mut)
    }

    /// Number of function slots ever allocated (including detached ones).
    pub fn function_count(&self) -> usize {
        self.functions.len()
    }

    /// Reset every function to its power-on transport state, including BAR assignment.
    ///
    /// A machine boot is a device reset: the guest re-enumerates the bus and programs the
    /// BARs again, so stale addresses must not survive.
    pub fn reset_all(&mut self) {
        for function in self.functions.iter_mut().flatten() {
            function.core.reset();
            function.reset_msix();
            function.bar = 0;
            function.bar_probe = false;
            function.config[0x04..0x06].copy_from_slice(&0u16.to_le_bytes());
            function.config[0x10..0x14].copy_from_slice(&0u32.to_le_bytes());
        }
        for (_, function) in &mut self.others {
            function.reset();
        }
    }

    /// Hide MSI-X on every function, leaving the legacy INTx path in charge.
    ///
    /// Tests and guests without an ITS use this to prove the fallback; a guest that never
    /// enables MSI-X also stays on INTx automatically.
    pub fn disable_msix(&mut self) {
        for function in self.functions.iter_mut().flatten() {
            function.set_msix_supported(false);
        }
        for (_, function) in &mut self.others {
            function.disable_msix();
        }
    }

    /// Whether a function currently asserts its INTx line.
    pub fn irq_level(&self, index: usize) -> bool {
        self.functions
            .get(index)
            .and_then(Option::as_ref)
            .is_some_and(|device| device.irq_level())
    }

    /// Absolute base of the configuration (ECAM) window.
    ///
    /// Firmware descriptions (the ACPI MCFG entry, the device tree's `pci-host-ecam-generic`
    /// node) must name this address, not a copy of the constants the machine was built
    /// with, so a bridge placed elsewhere is still described correctly.
    pub const fn ecam_base(&self) -> u64 {
        self.mmio_base + self.ecam_offset
    }

    /// Size of the configuration (ECAM) window in bytes.
    pub const fn ecam_size(&self) -> u64 {
        self.ecam_size
    }

    /// Number of PCI buses the ECAM window covers (one MiB per bus, clamped to 1..=256).
    ///
    /// The MCFG allocation structure records the end bus as `start + bus_count - 1`, and the
    /// configuration decoder in [PciHost::config_read] uses the same one-MiB-per-bus layout.
    pub fn bus_count(&self) -> u16 {
        (self.ecam_size / 0x10_0000).clamp(1, 256) as u16
    }

    fn config_read(&mut self, offset: u64, size: AccessSize) -> u64 {
        if offset >= self.ecam_size {
            return 0;
        }
        let bus = (offset >> 20) & 0xff;
        let dev = ((offset >> 15) & 0x1f) as usize;
        let func = ((offset >> 12) & 0x7) as usize;
        let reg = (offset & 0xfff) as u16;
        if bus != 0 || func != 0 || reg >= 0x100 {
            return size.mask();
        }
        let Some(index) = dev.checked_sub(1) else {
            return size.mask();
        };
        match self.functions.get_mut(index).and_then(Option::as_mut) {
            Some(device) => device.config_read(reg, size),
            None => match self.other_mut(index) {
                Some(function) => function.config_read(reg, size),
                None => size.mask(),
            },
        }
    }

    fn config_write(&mut self, offset: u64, size: AccessSize, value: u64) {
        if offset >= self.ecam_size {
            return;
        }
        let bus = (offset >> 20) & 0xff;
        let dev = ((offset >> 15) & 0x1f) as usize;
        let func = ((offset >> 12) & 0x7) as usize;
        let reg = (offset & 0xfff) as u16;
        if bus != 0 || func != 0 || reg >= 0x100 {
            return;
        }
        let Some(index) = dev.checked_sub(1) else {
            return;
        };
        if let Some(device) = self.functions.get_mut(index).and_then(Option::as_mut) {
            device.config_write(reg, size, value);
        } else if let Some(function) = self.other_mut(index) {
            function.config_write(reg, size, value);
        }
    }

    fn bar_read(&mut self, offset: u64, size: AccessSize) -> u64 {
        let address = self.mmio_base + offset;
        for slot in self.functions.iter_mut().flatten() {
            if !slot.memory_enabled() {
                continue;
            }
            let base = u64::from(slot.bar);
            if address >= base && address + size.bytes() <= base + u64::from(PCI_BAR_SIZE) {
                return slot.bar_read(address - base, size);
            }
        }
        for (_, function) in &mut self.others {
            if let Some(value) = function.mmio_read(address, size) {
                return value;
            }
        }
        0
    }

    fn bar_write(&mut self, offset: u64, size: AccessSize, value: u64) {
        let address = self.mmio_base + offset;
        for slot in self.functions.iter_mut().flatten() {
            if !slot.memory_enabled() {
                continue;
            }
            let base = u64::from(slot.bar);
            if address >= base && address + size.bytes() <= base + u64::from(PCI_BAR_SIZE) {
                slot.bar_write(address - base, size, value);
                return;
            }
        }
        for (_, function) in &mut self.others {
            if function.mmio_write(address, size, value) {
                return;
            }
        }
    }
}

impl MmioDevice for PciHost {
    fn name(&self) -> &'static str {
        "pcie-ecam"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        if offset >= self.ecam_offset {
            self.config_read(offset - self.ecam_offset, size)
        } else {
            self.bar_read(offset, size)
        }
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        if offset >= self.ecam_offset {
            self.config_write(offset - self.ecam_offset, size, value);
        } else {
            self.bar_write(offset, size, value);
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

    const MMIO_BASE: u64 = 0x1000_0000;

    /// Read 32 bits at an absolute BAR address through the bridge's device-relative bus view.
    fn read32(host: &mut PciHost, address: u64) -> u32 {
        host.read(address - MMIO_BASE, AccessSize::U32) as u32
    }

    fn write_bar(host: &mut PciHost, address: u64, size: AccessSize, value: u64) {
        host.write(address - MMIO_BASE, size, value);
    }

    fn config_write32(host: &mut PciHost, dev: u8, reg: u16, value: u32) {
        let ecam = host.ecam_offset;
        let address = ecam + (u64::from(dev) << 15) + u64::from(reg);
        host.write(address, AccessSize::U32, u64::from(value));
    }

    fn config_read32(host: &mut PciHost, dev: u8, reg: u16) -> u32 {
        let ecam = host.ecam_offset;
        let address = ecam + (u64::from(dev) << 15) + u64::from(reg);
        host.read(address, AccessSize::U32) as u32
    }

    fn assign_bar(host: &mut PciHost, dev: u8, address: u32) {
        config_write32(host, dev, 0x10, 0xffff_ffff);
        assert_eq!(config_read32(host, dev, 0x10), !(PCI_BAR_SIZE - 1));
        config_write32(host, dev, 0x10, address);
        config_write32(
            host,
            dev,
            0x04,
            u32::from(PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER),
        );
    }

    #[test]
    fn header_and_vendor_capabilities_are_visible() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::block(64, false)).unwrap();
        assert_eq!(
            config_read32(&mut host, 1, 0x00) & 0xffff,
            u32::from(PCI_VENDOR_ID)
        );
        assert_eq!(
            config_read32(&mut host, 1, 0x00) >> 16,
            u32::from(PCI_DEVICE_ID_BASE + 2)
        );
        assert_eq!(config_read32(&mut host, 1, 0x08), 0x0100_0001);
        assert_eq!(
            config_read32(&mut host, 1, 0x34) & 0xff,
            u32::from(CAP_COMMON)
        );
        // The capability chain ends at the device-specific capability.
        let mut cap = (config_read32(&mut host, 1, 0x34) & 0xff) as usize;
        let mut types = Vec::new();
        for _ in 0..4 {
            let header = config_read32(&mut host, 1, cap as u16);
            assert_eq!(header & 0xff, u32::from(PCI_CAP_ID_VENDOR));
            types.push(((header >> 24) & 0xff) as u8);
            let next = ((header >> 8) & 0xff) as usize;
            if next == 0 {
                break;
            }
            cap = next;
        }
        assert_eq!(
            types,
            [
                VIRTIO_PCI_CAP_COMMON_CFG,
                VIRTIO_PCI_CAP_NOTIFY_CFG,
                VIRTIO_PCI_CAP_ISR_CFG,
                VIRTIO_PCI_CAP_DEVICE_CFG
            ]
        );
        assert_eq!(config_read32(&mut host, 2, 0x00), 0xffff_ffff);
    }

    #[test]
    fn bar_sizing_assignment_and_routing() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::block(64, false)).unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        assert_eq!(config_read32(&mut host, 1, 0x10), 0x1000_0000);
        // Feature selection through the BAR reaches the shared core.
        write_bar(&mut host, 0x1000_0000, AccessSize::U32, 0);
        assert_eq!(read32(&mut host, 0x1000_0000), 0);
        write_bar(&mut host, 0x1000_0000, AccessSize::U32, 1);
        // Device feature word 1 has VIRTIO_F_VERSION_1 in bit 0.
        assert_eq!(read32(&mut host, 0x1000_0004), 1);
        // A second function is invisible until its own BAR is assigned.
        host.add_virtio(VirtioPci::net([1, 2, 3, 4, 5, 6])).unwrap();
        assert_eq!(read32(&mut host, 0x1001_0000), 0);
        assign_bar(&mut host, 2, 0x1001_0000);
        assert_eq!(config_read32(&mut host, 2, 0x10), 0x1001_0000);
        assert_eq!(config_read32(&mut host, 1, 0x10), 0x1000_0000);
    }

    #[test]
    fn common_config_negotiates_features_status_and_queues() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::block(128, false)).unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        let common = 0x1000_0000;
        assert_eq!(read32(&mut host, common + 0x12) & 0xffff, 1);
        // Device feature bits: select word 1, read VERSION_1.
        write_bar(&mut host, common, AccessSize::U32, 1);
        assert_eq!(read32(&mut host, common + 0x04), 1);
        // Accept VERSION_1.
        write_bar(&mut host, common + 0x08, AccessSize::U32, 1);
        write_bar(&mut host, common + 0x0c, AccessSize::U32, 1);
        write_bar(&mut host, common + 0x14, AccessSize::U8, 0x0b);
        assert_eq!(read32(&mut host, common + 0x14) & 0xff, 0x0b);
        // Program queue 0 with 64-bit physical addresses.
        write_bar(&mut host, common + 0x16, AccessSize::U16, 0);
        write_bar(&mut host, common + 0x18, AccessSize::U16, 16);
        write_bar(&mut host, common + 0x20, AccessSize::U64, 0x1_2000_0000);
        write_bar(&mut host, common + 0x28, AccessSize::U64, 0x1_2000_1000);
        write_bar(&mut host, common + 0x30, AccessSize::U64, 0x1_2000_2000);
        write_bar(&mut host, common + 0x1c, AccessSize::U16, 1);
        let core = host.virtio(0).unwrap().core();
        let queue = core.queue_state(0);
        assert!(queue.ready);
        assert_eq!(queue.num, 16);
        assert_eq!(queue.desc, 0x1_2000_0000);
        assert_eq!(queue.driver, 0x1_2000_1000);
        assert_eq!(queue.device, 0x1_2000_2000);
        // Notify queue 0 through its doorbell.
        write_bar(&mut host, common + 0x3000, AccessSize::U16, 0);
        assert!(host.virtio_mut(0).unwrap().take_notification());
        // Used-ring interrupt: ISR read reports and clears it.
        host.virtio_mut(0).unwrap().signal_used();
        assert!(host.virtio(0).unwrap().irq_level());
        assert_eq!(read32(&mut host, common + 0x1000) & 0xff, 1);
        assert!(!host.virtio(0).unwrap().irq_level());
    }

    #[test]
    fn ninep_device_config_window_carries_the_tag() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::ninep(b"roxshare").unwrap())
            .unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        assert_eq!(host.read(0x2000, AccessSize::U16), 8);
        assert_eq!(
            host.read(0x2002, AccessSize::U64),
            u64::from_le_bytes(*b"roxshare")
        );
    }

    #[test]
    fn input_function_exposes_its_config_and_two_queues() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::input(VirtioInputConfig::tablet()))
            .unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        // Device ID is 0x1040 + 18 and the class is PCI_CLASS_INPUT_OTHER (09/80).
        assert_eq!(config_read32(&mut host, 1, 0x00) >> 16, 0x1052);
        assert_eq!((config_read32(&mut host, 1, 0x08) >> 24) & 0xff, 0x09);
        assert_eq!((config_read32(&mut host, 1, 0x08) >> 16) & 0xff, 0x80);
        // Two queues plus a config vector.
        assert_eq!((config_read32(&mut host, 1, 0x90) >> 16) & 0x7ff, 2);
        let common = 0x1000_0000;
        assert_eq!(read32(&mut host, common + 0x12) & 0xffff, 2);
        // The device-specific window carries struct virtio_input_config.
        write_bar(&mut host, common + 0x2000, AccessSize::U8, 1);
        write_bar(&mut host, common + 0x2001, AccessSize::U8, 0);
        let name = VirtioInputConfig::tablet().name();
        assert_eq!(read32(&mut host, common + 0x2002) & 0xff, name.len() as u32);
        for (index, byte) in name.as_bytes().iter().enumerate() {
            assert_eq!(
                read32(&mut host, common + 0x2008 + index as u64) & 0xff,
                u32::from(*byte)
            );
        }
        // ABS_INFO through the same window: ABS_PRESSURE max is 255.
        write_bar(&mut host, common + 0x2000, AccessSize::U8, 0x12);
        write_bar(&mut host, common + 0x2001, AccessSize::U8, 0x18);
        assert_eq!(read32(&mut host, common + 0x2002) & 0xff, 20);
        assert_eq!(read32(&mut host, common + 0x200c), 255);
    }

    fn msix_control_write(host: &mut PciHost, dev: u8, value: u16) {
        let ecam = host.ecam_offset;
        let address = ecam + (u64::from(dev) << 15) + 0x92;
        host.write(address, AccessSize::U16, u64::from(value));
    }

    fn msix_table_write(
        host: &mut PciHost,
        bar: u32,
        vector: usize,
        offset: u64,
        size: AccessSize,
        value: u64,
    ) {
        let address = u64::from(bar)
            + u64::from(MSIX_TABLE_OFFSET)
            + (vector * MSIX_ENTRY_SIZE) as u64
            + offset;
        write_bar(host, address, size, value);
    }

    fn program_msix_vector(host: &mut PciHost, bar: u32, vector: usize, address: u64, data: u32) {
        msix_table_write(host, bar, vector, 0, AccessSize::U64, address);
        msix_table_write(host, bar, vector, 8, AccessSize::U32, u64::from(data));
        msix_table_write(host, bar, vector, 12, AccessSize::U32, 0);
    }

    #[test]
    fn msix_capability_table_and_message_are_visible() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::block(64, false)).unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        // The capability follows the four virtio capabilities and reports two vectors
        // (queue 0 + config), table 0 at 0x4000 and PBA at 0x5000, both in BAR 0.
        assert_eq!(
            config_read32(&mut host, 1, 0x90) & 0xff,
            u32::from(PCI_CAP_ID_MSIX)
        );
        assert_eq!((config_read32(&mut host, 1, 0x90) >> 16) & 0x7ff, 1);
        assert_eq!(config_read32(&mut host, 1, 0x94), MSIX_TABLE_OFFSET);
        assert_eq!(config_read32(&mut host, 1, 0x98), MSIX_PBA_OFFSET);
        // Program vector 0 with the ITS translation doorbell and EventID 7, then enable.
        program_msix_vector(&mut host, 0x1000_0000, 0, 0x0808_0000 + 0x1_0040, 7);
        write_bar(&mut host, 0x1000_0000 + 0x1a, AccessSize::U16, 0);
        msix_control_write(&mut host, 1, 0x8000);
        assert!(host.virtio(0).unwrap().msix_enabled());
        // A completed queue raises the programmed message instead of INTx.
        host.virtio_mut(0).unwrap().signal_used_queue(0);
        assert!(!host.virtio(0).unwrap().irq_level());
        assert_eq!(
            host.virtio_mut(0).unwrap().take_msi(),
            Some((0x0808_0000 + 0x1_0040, 7, 8))
        );
        assert_eq!(host.virtio_mut(0).unwrap().take_msi(), None);
    }

    #[test]
    fn msix_vector_mask_sets_pba_and_unmask_delivers() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::block(64, false)).unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        program_msix_vector(&mut host, 0x1000_0000, 0, 0x0808_0000 + 0x1_0040, 3);
        write_bar(&mut host, 0x1000_0000 + 0x1a, AccessSize::U16, 0);
        // Mask vector 0, enable MSI-X, then signal: the message is held in the PBA.
        msix_table_write(&mut host, 0x1000_0000, 0, 12, AccessSize::U32, 1);
        msix_control_write(&mut host, 1, 0x8000);
        host.virtio_mut(0).unwrap().signal_used_queue(0);
        assert_eq!(host.virtio_mut(0).unwrap().take_msi(), None);
        assert_eq!(read32(&mut host, 0x1000_5000) & 1, 1);
        // Unmasking releases the pending message.
        msix_table_write(&mut host, 0x1000_0000, 0, 12, AccessSize::U32, 0);
        assert_eq!(
            host.virtio_mut(0).unwrap().take_msi(),
            Some((0x0808_0000 + 0x1_0040, 3, 8))
        );
        assert_eq!(read32(&mut host, 0x1000_5000) & 1, 0);
        // The function mask holds messages too, and disabling MSI-X returns to INTx.
        msix_control_write(&mut host, 1, 0x8000 | 0x4000);
        host.virtio_mut(0).unwrap().signal_used_queue(0);
        assert_eq!(host.virtio_mut(0).unwrap().take_msi(), None);
        msix_control_write(&mut host, 1, 0);
        assert!(!host.virtio(0).unwrap().msix_enabled());
        assert!(host.virtio(0).unwrap().irq_level());
        assert_eq!(host.virtio_mut(0).unwrap().take_msi(), None);
    }

    #[test]
    fn hidden_msix_keeps_the_intx_fallback() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::block(64, false)).unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        host.disable_msix();
        // The capability chain now ends at the device-specific capability.
        assert_eq!(
            config_read32(&mut host, 1, 0x74) >> 8 & 0xff,
            0,
            "MSI-X capability must disappear from the chain"
        );
        assert!(!host.virtio(0).unwrap().msix_supported());
        host.virtio_mut(0).unwrap().signal_used_queue(0);
        assert!(host.virtio(0).unwrap().irq_level());
        assert_eq!(host.virtio_mut(0).unwrap().take_msi(), None);
        // INTx_DISABLE masks the legacy pin even without MSI-X.
        config_write32(
            &mut host,
            1,
            0x04,
            u32::from(PCI_COMMAND_MEMORY | PCI_COMMAND_INTX_DISABLE),
        );
        assert!(!host.virtio(0).unwrap().irq_level());
    }

    #[test]
    fn detached_function_reads_as_absent() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::rng()).unwrap();
        assert_eq!(config_read32(&mut host, 1, 0x00), 0x1044_1af4);
        host.remove_virtio(0);
        assert_eq!(config_read32(&mut host, 1, 0x00), 0xffff_ffff);
        assert!(host.virtio(0).is_none());
    }

    #[test]
    fn ecam_window_accessors_describe_the_configured_bridge() {
        // The machine registers the whole 16 MiB BAR window and places ECAM one MiB into it.
        let host = PciHost::new(0x0b00_0000, 0x0100_0000, 0x0010_0000);
        assert_eq!(host.ecam_base(), 0x0c00_0000);
        assert_eq!(host.ecam_size(), 0x0010_0000);
        assert_eq!(host.bus_count(), 1);

        // One MiB covers one bus; a larger window covers more, capped at the 8-bit bus space.
        let host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x0020_0000);
        assert_eq!(host.ecam_base(), 0x3f00_0000);
        assert_eq!(host.bus_count(), 2);
        let host = PciHost::new(0, 0x2000_0000, 0x2000_0000);
        assert_eq!(host.ecam_base(), 0x2000_0000);
        assert_eq!(host.bus_count(), 256);
        // A window smaller than one bus still describes bus 0, matching [config_read].
        let host = PciHost::new(0, 0x2000_0000, 0x8000);
        assert_eq!(host.bus_count(), 1);
    }

    #[test]
    fn balloon_function_exposes_config_and_three_queues() {
        let mut host = PciHost::new(0x1000_0000, 0x2f00_0000, 0x10_0000);
        host.add_virtio(VirtioPci::balloon(64)).unwrap();
        assign_bar(&mut host, 1, 0x1000_0000);
        // Device ID 0x1040 + 5; class 05/80 (memory controller, other).
        assert_eq!(config_read32(&mut host, 1, 0x00) >> 16, 0x1045);
        assert_eq!((config_read32(&mut host, 1, 0x08) >> 24) & 0xff, 0x05);
        // Three queues plus the config vector.
        assert_eq!((config_read32(&mut host, 1, 0x90) >> 16) & 0x7ff, 3);
        let common = 0x1000_0000;
        assert_eq!(read32(&mut host, common + 0x12) & 0xffff, 3);
        // struct virtio_balloon_config through the device-specific window.
        assert_eq!(read32(&mut host, common + 0x2000), 64);
        assert_eq!(read32(&mut host, common + 0x2004), 0);
        write_bar(&mut host, common + 0x2004, AccessSize::U32, 32);
        assert_eq!(read32(&mut host, common + 0x2004), 32);
        // A config change selects the config MSI-X vector (index 3) instead of a queue.
        program_msix_vector(&mut host, 0x1000_0000, 3, 0x0808_0000 + 0x1_0040, 9);
        write_bar(&mut host, common + 0x10, AccessSize::U16, 3);
        msix_control_write(&mut host, 1, 0x8000);
        host.virtio_mut(0).unwrap().signal_config_change();
        assert_eq!(
            host.virtio_mut(0).unwrap().take_msi(),
            Some((0x0808_0000 + 0x1_0040, 9, 8))
        );
    }
}
