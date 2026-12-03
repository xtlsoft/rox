//! The QEMU `virt` compatible machine memory map.
//!
//! Addresses match QEMU's `virt` machine so existing bare-metal payloads, device-tree bindings
//! and Linux are usable unchanged. The GICv3 windows are backed by the minimal model in
//! [`crate::gic`]; each virtio-mmio slot has a modern transport header and slot 0 can carry a
//! host-file-backed virtio block device.
//!
//! | Range | Base | Size | Model |
//! |-------|------|------|-------|
//! | RAM | `0x4000_0000` | configurable, default 128 MiB | [`crate::SystemMemory`] |
//! | GIC distributor | `0x0800_0000` | 64 KiB | [`crate::gic`] |
//! | GIC redistributor | `0x080a_0000` | 984 KiB | [`crate::gic`] |
//! | GICv3 ITS | `0x0808_0000` | 128 KiB | [`crate::its`] (PCIe MSI/MSI-X) |
//! | PL011 UART | `0x0900_0000` | 4 KiB | [`rox_devices::Pl011`] |
//! | PL031 RTC | `0x0901_0000` | 4 KiB | [`rox_devices::Pl031`] |
//! | virtio-mmio | `0x0a00_0000` | 32 slots x 512 B | modern transport; slot 0 virtio-blk, slot 1 virtio-net, slot 2 virtio-9p, slot 3 virtio-console, slot 4 virtio-rng, slot 5 virtio-input keyboard, slot 6 virtio-input tablet, slot 7 virtio-balloon |
//! | PCIe MMIO | `0x0b00_0000` | 16 MiB | 32-bit memory BAR window for virtio-pci functions |
//! | PCIe ECAM | `0x0c00_0000` | 1 MiB (bus 0) | `pci-host-ecam-generic`; config space for up to 32 device slots |

/// Base of guest RAM.
pub const RAM_BASE: u64 = 0x4000_0000;
/// Default RAM size: 128 MiB, matching the usual `virt` default.
pub const DEFAULT_RAM_SIZE: u64 = 128 * 1024 * 1024;
/// Smallest RAM size the machine accepts.
pub const MIN_RAM_SIZE: u64 = 2 * 1024 * 1024;

/// GICv3 distributor base.
pub const GICD_BASE: u64 = 0x0800_0000;
/// GICv3 distributor window size.
pub const GICD_SIZE: u64 = 0x1_0000;
/// GICv3 redistributor base.
pub const GICR_BASE: u64 = 0x080a_0000;
/// GICv3 redistributor window size: QEMU `virt`'s 0xF6_0000, from GICR_BASE up to the
/// PL011, room for 123 redistributor frames of 128 KiB (the machine uses one per vCPU, at most
/// [`crate::MAX_VCPUS`]).
pub const GICR_SIZE: u64 = 0x00f6_0000;
/// GICv3 ITS base (QEMU `virt` places it between the distributor and the redistributors).
pub const GICITS_BASE: u64 = 0x0808_0000;
/// GICv3 ITS window size (control registers plus the translation doorbell).
pub const GICITS_SIZE: u64 = 0x2_0000;

/// PL011 UART base.
pub const PL011_BASE: u64 = 0x0900_0000;
/// PL011 UART window size.
pub const PL011_SIZE: u64 = 0x1000;
/// PL031 RTC base.
pub const PL031_BASE: u64 = 0x0901_0000;
/// PL031 RTC window size.
pub const PL031_SIZE: u64 = 0x1000;

/// First virtio-mmio slot.
pub const VIRTIO_MMIO_BASE: u64 = 0x0a00_0000;
/// Stride between virtio-mmio slots.
pub const VIRTIO_MMIO_STRIDE: u64 = 0x200;
/// Number of virtio-mmio slots.
pub const VIRTIO_MMIO_COUNT: u32 = 32;
/// Size of the whole virtio-mmio window.
pub const VIRTIO_MMIO_WINDOW_SIZE: u64 = VIRTIO_MMIO_STRIDE * VIRTIO_MMIO_COUNT as u64;

/// virtio-mmio slot carrying the network device when one is attached.
///
/// Slot 0 is the block device, so the net device takes the next slot. The device tree names
/// this slot's MAC address unless the caller attaches a different one.
pub const VIRTIO_NET_SLOT: u32 = 1;
/// Default MAC address of the virtio-net device (QEMU's 52:54:00 prefix).
pub const VIRTIO_NET_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
/// virtio-mmio slot carrying the 9P file server when one is attached.
///
/// Slots 0 and 1 carry the block and network devices, so the 9P transport takes slot 2. The
/// mount tag is read from the virtio config space; the device tree records it as a
/// `mount-tag` property for firmware-style discovery.
pub const VIRTIO_9P_SLOT: u32 = 2;
/// virtio-mmio slot carrying the multiport console when one is attached.
///
/// Slots 0-2 carry block, network and 9P, so the console takes slot 3. Its four queues are
/// the port receive/transmit pair followed by the control receive/transmit pair.
pub const VIRTIO_CONSOLE_SLOT: u32 = 3;
/// virtio-mmio slot carrying the entropy device when one is attached.
///
/// Slots 0-3 carry block, network, 9P and console, so the entropy device takes slot 4. It
/// uses one request queue and has no device-specific config space.
pub const VIRTIO_RNG_SLOT: u32 = 4;
/// virtio-mmio slot carrying the virtio-input keyboard when one is attached.
///
/// Slots 0-4 carry block, network, 9P, console and entropy, so the keyboard takes slot 5.
/// It has two queues: 0 carries input events to the guest, 1 carries guest status events.
pub const VIRTIO_INPUT_KEYBOARD_SLOT: u32 = 5;
/// virtio-mmio slot carrying the virtio-input pointer/tablet when one is attached.
///
/// Slot 6 follows the keyboard; the two devices are independent transports so a guest
/// registers separate `/dev/input/event*` nodes for them.
pub const VIRTIO_INPUT_TABLET_SLOT: u32 = 6;
/// virtio-mmio slot carrying the memory balloon when one is attached.
///
/// Slots 0-6 carry block, network, 9P, console, entropy, keyboard and tablet, so the
/// balloon takes slot 7. It has three queues: 0 = inflate, 1 = deflate, 2 = statistics.
pub const VIRTIO_BALLOON_SLOT: u32 = 7;
/// MAC address the user-mode backend uses for the synthetic gateway.
pub const VIRTIO_NET_GATEWAY_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x57];

/// UART interrupt: SPI 1, so GIC INTID 33.
pub const PL011_IRQ: u32 = 1;
/// RTC interrupt: SPI 2, so GIC INTID 34.
pub const PL031_IRQ: u32 = 2;
/// First virtio-mmio interrupt: SPI 16.
pub const VIRTIO_IRQ_BASE: u32 = 16;
/// PL011 GIC INTID: SPI 1 plus the 32 shared-interrupt base.
pub const PL011_INTID: u32 = 32 + PL011_IRQ;
/// First virtio-mmio GIC INTID (SPI 16 plus the 32 shared-interrupt base).
pub const VIRTIO_INTID_BASE: u32 = 32 + VIRTIO_IRQ_BASE;

/// Base of the PCIe 32-bit memory BAR window.
///
/// It sits in the gap between the virtio-mmio slots and RAM, so common unmapped test
/// addresses such as 0x2000_0000 keep faulting.
pub const PCI_MMIO_BASE: u64 = 0x0b00_0000;
/// Size of the PCIe memory BAR window. It ends exactly at [`PCI_ECAM_BASE`].
pub const PCI_MMIO_SIZE: u64 = PCI_ECAM_BASE - PCI_MMIO_BASE;
/// Base of the PCIe ECAM configuration window (bus 0 only).
pub const PCI_ECAM_BASE: u64 = 0x0c00_0000;
/// Size of the ECAM window: one MiB covers bus 0 (32 devices x 8 functions).
pub const PCI_ECAM_SIZE: u64 = 0x0010_0000;
/// Size of the single bus region registered for the PCIe host bridge: the BAR window
/// followed by the ECAM configuration window.
pub const PCI_WINDOW_SIZE: u64 = PCI_MMIO_SIZE + PCI_ECAM_SIZE;

/// First PCIe INTx interrupt (INTA), as an SPI number (SPI 3, matching QEMU `virt`).
pub const PCI_INTX_IRQ_BASE: u32 = 3;
/// GIC INTID of PCIe INTA (SPI 3 plus the 32 shared-interrupt base). INTB..INTD follow.
pub const PCI_INTX_INTID_BASE: u32 = 32 + PCI_INTX_IRQ_BASE;

/// Bytes reserved at the top of RAM for the device tree blob.
pub const DTB_RESERVE: u64 = 0x10_0000;

/// Historical arm64 Linux `Image` load offset (512 KiB).
///
/// Modern kernels set `text_offset = 0`; callers should use the header value directly.
pub const IMAGE_TEXT_OFFSET: u64 = 0x8_0000;
/// Minimum DTB address for a Linux `Image` boot: 16 MiB above the RAM base.
pub const IMAGE_DTB_OFFSET: u64 = 0x100_0000;

/// First address past RAM.
pub const fn ram_end(ram_size: u64) -> u64 {
    RAM_BASE + ram_size
}

/// Address at which the generated device tree is placed.
///
/// The DTB lives one MiB below the top of RAM, so the low part of RAM is free for the payload
/// and the initial stack (which starts at the top and grows down) has one MiB of headroom
/// before it reaches the DTB. `ram_size` must be at least [`MIN_RAM_SIZE`].
pub const fn dtb_address(ram_size: u64) -> u64 {
    (ram_end(ram_size) - DTB_RESERVE) & !7
}

/// Address for the DTB when booting a Linux `Image`.
///
/// The normal top-of-RAM placement is used when it is at or above
/// `RAM_BASE + IMAGE_DTB_OFFSET`; otherwise the fixed 16 MiB offset is used. Callers must
/// check that the resulting DTB fits in RAM ([`crate::Machine::boot_image`] does).
pub const fn image_dtb_address(ram_size: u64) -> u64 {
    let high = RAM_BASE + IMAGE_DTB_OFFSET;
    let top = dtb_address(ram_size);
    if top > high { top } else { high }
}

/// Flash bank 0 (UEFI firmware code, `--bios`), CFI pflash as QEMU `virt`.
pub const FLASH0_BASE: u64 = 0x0000_0000;
/// Flash bank 1 (UEFI variable store, `--vars`).
pub const FLASH1_BASE: u64 = 0x0400_0000;
/// Size of each flash bank (64 MiB).
pub const FLASH_BANK_SIZE: u64 = 0x0400_0000;
/// QEMU firmware configuration interface (MMIO with DMA), as QEMU `virt`.
pub const FW_CFG_BASE: u64 = 0x0902_0000;
/// Size of the fw_cfg register window (data, selector, DMA address).
pub const FW_CFG_SIZE: u64 = 0x18;

/// TPM 2.0 TIS (FIFO) MMIO window, right after the PCIe ECAM window (`--tpm`).
pub const TPM_TIS_BASE: u64 = 0x0c10_0000;
/// Size of the TPM TIS window (five 4 KiB localities).
pub const TPM_TIS_SIZE: u64 = 0x5000;
