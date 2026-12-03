//! Device models and the memory-mapped I/O bus.
//!
//! The crate is `no_std` + `alloc`: device state is fixed-size or a small `Vec`, and the bus
//! allocates only when a device range is registered. An MMIO access never allocates and is
//! dispatched to the device on every access (MMIO is never cached).
//!
//! Implemented today:
//!
//! - [`Pl011`]: ARM PrimeCell PL011 UART (TX only, plus an RX FIFO that the machine can feed
//!   and that raises the RX interrupt in `RIS`/`MIS`).
//! - [`Pl031`]: ARM PrimeCell PL031 RTC stub with a settable counter.
//! - [`VirtioMmio`]: a modern (version 2) virtio-mmio transport with a block-device,
//!   network, 9P, multiport-console or entropy config space, feature negotiation,
//!   split-virtqueue addressing (one queue for block/9P/RNG, RX/TX queues for net, four
//!   queues for console), status and interrupt registers.
//! - [`Ram`]: a flat RAM region helper used by system-mode memory.
//! - [`MmioBus`]: device-range registration and dispatch with an unmapped-access fault.
//! - [`Placeholder`]: a read-as-zero/write-ignored device for unimplemented machine ranges.
//! - [`PciHost`]: a PCIe ECAM host bridge with a flat memory window for function BARs, and
//!   [`VirtioPci`]: the modern (virtio 1.x) PCI transport for block, network and 9P devices.
//!
//! The GIC lives in `rox-system` (it shares state with the CPU interface).

#![no_std]

extern crate alloc;

pub mod bus;
pub mod pci;
pub mod pl011;
pub mod pl031;
pub mod ram;
pub mod virtio;

pub use bus::{
    AccessSize, MmioBus, MmioDevice, MmioError, MmioErrorKind, Placeholder, read_register,
    write_register,
};
pub use pci::{
    MSIX_MAX_VECTORS, MSIX_PBA_OFFSET, MSIX_TABLE_OFFSET, PCI_BAR_INDEX, PCI_BAR_SIZE,
    PCI_CAP_ID_MSIX, PCI_CAP_ID_VENDOR, PCI_COMMAND_INTX_DISABLE, PCI_COMMAND_MASTER,
    PCI_COMMAND_MEMORY, PCI_DEVICE_ID_BASE, PCI_INTX_PINS, PCI_MAX_FUNCTIONS, PCI_STATUS_CAP_LIST,
    PCI_VENDOR_ID, DmaMemory, PciFunction, PciHost, VIRTIO_PCI_CAP_COMMON_CFG, VIRTIO_PCI_CAP_DEVICE_CFG,
    VIRTIO_PCI_CAP_ISR_CFG, VIRTIO_PCI_CAP_NOTIFY_CFG, VirtioPci,
};
pub use pl011::{Pl011, Pl011Register};
pub use pl031::{Pl031, Pl031Register};
pub use ram::Ram;
pub use virtio::{
    ABS_PRESSURE, ABS_X, ABS_Y, BALLOON_CFG_LEN, BALLOON_QUEUE_COUNT, BALLOON_STAT_LEN,
    BLOCK_SEG_MAX, BLOCK_SIZE_MAX, BTN_LEFT, BTN_RIGHT, BTN_TOUCH, CONSOLE_QUEUE_COUNT,
    DEVICE_ID_9P, DEVICE_ID_BALLOON, DEVICE_ID_BLOCK, DEVICE_ID_CONSOLE, DEVICE_ID_INPUT,
    DEVICE_ID_NET, DEVICE_ID_NONE, DEVICE_ID_RNG, EV_ABS, EV_KEY, EV_REL, EV_SYN, INPUT_CFG_DATA,
    INPUT_CFG_LEN, INPUT_CFG_SELECT, INPUT_CFG_SIZE, INPUT_CFG_SUBSEL, INPUT_EVENT_LEN,
    INPUT_QUEUE_COUNT, KEY_A, KEY_B, KEY_BACKSPACE, KEY_ENTER, KEY_ESC, KEY_LEFTCTRL,
    KEY_LEFTSHIFT, KEY_SPACE, KEY_TAB, MAX_QUEUES, NET_FRAME_MAX, NET_MTU, NET_QUEUE_COUNT,
    NINEP_TAG_MAX, QUEUE_NUM_MAX, REL_WHEEL, REL_X, REL_Y, SYN_REPORT, VIRTIO_9P_MOUNT_TAG,
    VIRTIO_BALLOON_F_DEFLATE_ON_OOM, VIRTIO_BALLOON_F_MUST_TELL_HOST, VIRTIO_BALLOON_F_STATS_VQ,
    VIRTIO_BALLOON_S_MAJFLT, VIRTIO_BALLOON_S_MEMFREE, VIRTIO_BALLOON_S_MEMTOTAL,
    VIRTIO_BALLOON_S_MINFLT, VIRTIO_BALLOON_S_SWAP_IN, VIRTIO_BALLOON_S_SWAP_OUT,
    VIRTIO_BLK_F_BLK_SIZE, VIRTIO_BLK_F_FLUSH, VIRTIO_BLK_F_RO, VIRTIO_BLK_F_SEG_MAX,
    VIRTIO_BLK_F_SIZE_MAX, VIRTIO_CONSOLE_F_MULTIPORT, VIRTIO_CONSOLE_F_SIZE, VIRTIO_F_VERSION_1,
    VIRTIO_INPUT_CFG_ABS_INFO, VIRTIO_INPUT_CFG_EV_BITS, VIRTIO_INPUT_CFG_ID_DEVIDS,
    VIRTIO_INPUT_CFG_ID_NAME, VIRTIO_INPUT_CFG_ID_SERIAL, VIRTIO_INPUT_CFG_PROP_BITS,
    VIRTIO_INPUT_CFG_UNSET, VIRTIO_NET_F_MAC, VIRTIO_NET_F_STATUS, VIRTIO_NET_HDR_LEN,
    VIRTIO_NET_S_LINK_UP, Virtio9pConfig, VirtioBalloonConfig, VirtioBlockConfig,
    VirtioConsoleConfig, VirtioInputConfig, VirtioInputKind, VirtioMmio, VirtioNetConfig,
    VirtioQueueState, VirtioTransport,
};
