//! A virtio-mmio transport (modern, version 2) with a block-device config space.
//!
//! The transport implements the register file of the virtio 1.x MMIO device: the magic,
//! version, device and vendor IDs, the feature-selection registers, the modern split-virtqueue
//! address registers, queue notification, interrupt status/ack and the device status
//! handshake. Version 2 is advertised because Linux's virtio-mmio driver prefers the modern
//! layout; the legacy GuestPageSize, QueueAlign and QueuePFN registers are present and
//! readable/writable but are reserved in a version-2 device (the queue is addressed by
//! descriptor/driver/device physical addresses instead).
//!
//! This type models only the transport. Request processing needs DMA into guest RAM, which an
//! [crate::bus::MmioDevice] does not own, so the machine services a notified queue itself and
//! then calls [VirtioMmio::signal_used]. The machine map registers one transport per virtio-mmio
//! slot; slots without a backing device report [DEVICE_ID_NONE] and a valid header, so a guest
//! enumerating the bus sees "no device" rather than a bad magic value.
//!
//! The same transport carries a block device ([DEVICE_ID_BLOCK], one queue), a network device
//! ([DEVICE_ID_NET], two queues: 0 = receive, 1 = transmit), a 9P file server
//! ([DEVICE_ID_9P], one request queue), a multiport console ([DEVICE_ID_CONSOLE], four
//! queues: 0 = receive, 1 = transmit, 2 = control receive, 3 = control transmit), an
//! entropy device ([DEVICE_ID_RNG], one request queue), a virtio-input device
//! ([DEVICE_ID_INPUT], two queues) or a memory balloon ([DEVICE_ID_BALLOON], three queues:
//! 0 = inflate, 1 = deflate, 2 = statistics). The net
//! config space exposes the MAC address and link status, and the device offers only
//! `VIRTIO_F_VERSION_1`, `VIRTIO_NET_F_MAC` and `VIRTIO_NET_F_STATUS`; no
//! mergeable-RX-buffer or checksum-offload feature is advertised. The 9P config space
//! exposes a length-prefixed mount tag (`struct virtio_9p_config`) and offers
//! `VIRTIO_F_VERSION_1` plus `VIRTIO_9P_MOUNT_TAG`. The console config space exposes
//! `struct virtio_console_config` and offers `VIRTIO_F_VERSION_1`,
//! `VIRTIO_CONSOLE_F_SIZE` and `VIRTIO_CONSOLE_F_MULTIPORT`.

use crate::bus::{AccessSize, MmioDevice, read_register};

/// Virtio-mmio MagicValue: the little-endian bytes "virt".
pub const MAGIC: u32 = 0x7472_6976;
/// The modern virtio-mmio transport version implemented here.
pub const VERSION: u32 = 2;
/// Vendor ID reported in VendorID ("rox").
pub const VENDOR_ID: u32 = 0x0072_6f78;
/// DeviceID for a slot with no device.
pub const DEVICE_ID_NONE: u32 = 0;
/// DeviceID for the virtio network device.
pub const DEVICE_ID_NET: u32 = 1;
/// DeviceID for the virtio block device.
pub const DEVICE_ID_BLOCK: u32 = 2;
/// DeviceID for the virtio 9P transport (9P2000.L file server).
pub const DEVICE_ID_9P: u32 = 9;
/// DeviceID for the virtio console (multiport).
pub const DEVICE_ID_CONSOLE: u32 = 3;
/// DeviceID for the virtio entropy device.
pub const DEVICE_ID_RNG: u32 = 4;
/// DeviceID for the virtio input device (keyboard, pointer or tablet).
pub const DEVICE_ID_INPUT: u32 = 18;
/// DeviceID for the virtio memory balloon.
pub const DEVICE_ID_BALLOON: u32 = 5;

/// VIRTIO_F_VERSION_1 in the high feature word.
pub const VIRTIO_F_VERSION_1: u64 = 1 << 32;
/// VIRTIO_BLK_F_SIZE_MAX: `size_max` is valid in the config space.
pub const VIRTIO_BLK_F_SIZE_MAX: u64 = 1 << 1;
/// VIRTIO_BLK_F_SEG_MAX: `seg_max` is valid in the config space.
pub const VIRTIO_BLK_F_SEG_MAX: u64 = 1 << 2;
/// VIRTIO_BLK_F_RO: the backing file is read-only.
pub const VIRTIO_BLK_F_RO: u64 = 1 << 5;
/// VIRTIO_BLK_F_BLK_SIZE: blk_size is valid in the config space.
pub const VIRTIO_BLK_F_BLK_SIZE: u64 = 1 << 6;
/// VIRTIO_BLK_F_FLUSH: the device supports a `FLUSH` request.
pub const VIRTIO_BLK_F_FLUSH: u64 = 1 << 9;

/// VIRTIO_9P_MOUNT_TAG: the config space carries the mount tag.
pub const VIRTIO_9P_MOUNT_TAG: u64 = 1 << 0;
/// VIRTIO_CONSOLE_F_SIZE: the config space carries console rows/columns.
pub const VIRTIO_CONSOLE_F_SIZE: u64 = 1 << 0;
/// VIRTIO_CONSOLE_F_MULTIPORT: the device uses the four-queue multiport layout.
pub const VIRTIO_CONSOLE_F_MULTIPORT: u64 = 1 << 1;
/// VIRTIO_BALLOON_F_MUST_TELL_HOST: the host promises to tell the guest before it
/// reuses an inflated page. This model always completes inflate/deflate buffers.
pub const VIRTIO_BALLOON_F_MUST_TELL_HOST: u64 = 1 << 0;
/// VIRTIO_BALLOON_F_STATS_VQ: queue 2 carries guest memory statistics to the host.
pub const VIRTIO_BALLOON_F_STATS_VQ: u64 = 1 << 1;
/// VIRTIO_BALLOON_F_DEFLATE_ON_OOM: the guest may deflate the balloon under pressure.
pub const VIRTIO_BALLOON_F_DEFLATE_ON_OOM: u64 = 1 << 2;
/// virtio-balloon statistic tag: bytes swapped in.
pub const VIRTIO_BALLOON_S_SWAP_IN: u16 = 0;
/// virtio-balloon statistic tag: bytes swapped out.
pub const VIRTIO_BALLOON_S_SWAP_OUT: u16 = 1;
/// virtio-balloon statistic tag: major page faults.
pub const VIRTIO_BALLOON_S_MAJFLT: u16 = 2;
/// virtio-balloon statistic tag: minor page faults.
pub const VIRTIO_BALLOON_S_MINFLT: u16 = 3;
/// virtio-balloon statistic tag: free memory in bytes.
pub const VIRTIO_BALLOON_S_MEMFREE: u16 = 4;
/// virtio-balloon statistic tag: total memory in bytes.
pub const VIRTIO_BALLOON_S_MEMTOTAL: u16 = 5;
/// Wire size of one packed virtio balloon statistic (tag + value).
pub const BALLOON_STAT_LEN: u32 = 10;

/// VIRTIO_NET_F_MAC: the config space carries a device MAC address.
pub const VIRTIO_NET_F_MAC: u64 = 1 << 5;
/// VIRTIO_NET_F_STATUS: the config space carries a link-status word.
pub const VIRTIO_NET_F_STATUS: u64 = 1 << 16;
/// VIRTIO_NET_S_LINK_UP: the link-status word reports a carrier.
pub const VIRTIO_NET_S_LINK_UP: u16 = 1;
/// Size of the modern virtio-net packet header.
///
/// A version-1 device uses `struct virtio_net_hdr_mrg_rxbuf` (12 bytes: the ten legacy
/// header bytes plus `num_buffers`). Linux selects the 12-byte form whenever
/// `VIRTIO_F_VERSION_1` is negotiated even if mergeable RX buffers are not offered.
pub const VIRTIO_NET_HDR_LEN: u32 = 12;
/// Largest Ethernet frame the device accepts or delivers (payload + header).
pub const NET_FRAME_MAX: usize = 1514;
/// Default maximum transmission unit advertised in the config space.
pub const NET_MTU: u32 = 1500;
/// Number of virtqueues the net device exposes (0 = receive, 1 = transmit).
pub const NET_QUEUE_COUNT: u32 = 2;
/// Number of virtqueues a multiport console exposes.
///
/// 0 = receive, 1 = transmit, 2 = control receive, 3 = control transmit.
pub const CONSOLE_QUEUE_COUNT: u32 = 4;
/// Largest number of queues any device on this transport exposes.
pub const MAX_QUEUES: usize = 4;
/// Longest mount tag the 9P config space carries (the length field itself is 16 bits).
pub const NINEP_TAG_MAX: usize = 255;

/// Number of virtqueues a virtio-input device exposes (0 = events, 1 = status).
pub const INPUT_QUEUE_COUNT: u32 = 2;
/// Number of virtqueues a virtio-balloon device exposes.
///
/// 0 = inflate, 1 = deflate, 2 = statistics.
pub const BALLOON_QUEUE_COUNT: u32 = 3;
/// Size of the modern `struct virtio_balloon_config` (four little-endian words).
pub const BALLOON_CFG_LEN: usize = 16;

// Layout of `struct virtio_input_config` inside the device-specific config space:
// select @0, subsel @1, size @2, five reserved bytes, then a 128-byte union @8.
/// Offset of the writable `select` field in the virtio-input config space.
pub const INPUT_CFG_SELECT: u64 = 0;
/// Offset of the writable `subsel` field in the virtio-input config space.
pub const INPUT_CFG_SUBSEL: u64 = 1;
/// Offset of the read-only `size` field in the virtio-input config space.
pub const INPUT_CFG_SIZE: u64 = 2;
/// Offset of the configuration union (string, bitmap or absinfo) in the config space.
pub const INPUT_CFG_DATA: u64 = 8;
/// Size of `struct virtio_input_config`, including the union.
pub const INPUT_CFG_LEN: usize = 136;

/// virtio-input config select: no selection.
pub const VIRTIO_INPUT_CFG_UNSET: u8 = 0x00;
/// virtio-input config select: the device name string.
pub const VIRTIO_INPUT_CFG_ID_NAME: u8 = 0x01;
/// virtio-input config select: the device serial string.
pub const VIRTIO_INPUT_CFG_ID_SERIAL: u8 = 0x02;
/// virtio-input config select: `struct virtio_input_devids`.
pub const VIRTIO_INPUT_CFG_ID_DEVIDS: u8 = 0x03;
/// virtio-input config select: property bitmap.
pub const VIRTIO_INPUT_CFG_PROP_BITS: u8 = 0x10;
/// virtio-input config select: event-type bitmap, `subsel` is the EV_* type.
pub const VIRTIO_INPUT_CFG_EV_BITS: u8 = 0x11;
/// virtio-input config select: `struct virtio_input_absinfo`, `subsel` is the ABS_* axis.
pub const VIRTIO_INPUT_CFG_ABS_INFO: u8 = 0x12;

/// EV_SYN event type.
pub const EV_SYN: u8 = 0x00;
/// EV_KEY event type.
pub const EV_KEY: u8 = 0x01;
/// EV_REL event type.
pub const EV_REL: u8 = 0x02;
/// EV_ABS event type.
pub const EV_ABS: u8 = 0x03;

// Key/button/axis codes the input devices advertise through EV_BITS. The numbers are the
// Linux UAPI values (include/uapi/linux/input-event-codes.h).
/// KEY_ESC.
pub const KEY_ESC: u16 = 1;
/// KEY_BACKSPACE.
pub const KEY_BACKSPACE: u16 = 14;
/// KEY_TAB.
pub const KEY_TAB: u16 = 15;
/// KEY_ENTER.
pub const KEY_ENTER: u16 = 28;
/// KEY_LEFTCTRL.
pub const KEY_LEFTCTRL: u16 = 29;
/// KEY_A.
pub const KEY_A: u16 = 30;
/// KEY_LEFTSHIFT.
pub const KEY_LEFTSHIFT: u16 = 42;
/// KEY_B.
pub const KEY_B: u16 = 48;
/// KEY_SPACE.
pub const KEY_SPACE: u16 = 57;
/// BTN_LEFT.
pub const BTN_LEFT: u16 = 0x110;
/// BTN_RIGHT.
pub const BTN_RIGHT: u16 = 0x111;
/// BTN_TOUCH.
pub const BTN_TOUCH: u16 = 0x14a;
/// REL_X.
pub const REL_X: u16 = 0x00;
/// REL_Y.
pub const REL_Y: u16 = 0x01;
/// REL_WHEEL.
pub const REL_WHEEL: u16 = 0x08;
/// ABS_X.
pub const ABS_X: u16 = 0x00;
/// ABS_Y.
pub const ABS_Y: u16 = 0x01;
/// ABS_PRESSURE.
pub const ABS_PRESSURE: u16 = 0x18;
/// SYN_REPORT.
pub const SYN_REPORT: u16 = 0x00;

/// Physical size of one `struct virtio_input_event` (type, code, value).
pub const INPUT_EVENT_LEN: u32 = 8;

/// Largest payload the block backend accepts in one request (`size_max`).
///
/// The request executor also uses this as its host-allocation bound.
pub const BLOCK_SIZE_MAX: u32 = 4 * 1024 * 1024;
/// Largest number of data descriptors in one request (`seg_max`).
pub const BLOCK_SEG_MAX: u32 = 126;

/// Size of the virtio-mmio register window (one slot).
pub const WINDOW_SIZE: u64 = 0x200;
/// Offset of the device-specific config space.
pub const CONFIG_OFFSET: u64 = 0x100;
/// Maximum queue size reported in QueueNumMax.
pub const QUEUE_NUM_MAX: u32 = 256;

/// Status bit: driver has acknowledged the device.
pub const STATUS_ACKNOWLEDGE: u32 = 1;
/// Status bit: driver loaded.
pub const STATUS_DRIVER: u32 = 2;
/// Status bit: driver accepts the offered feature set.
pub const STATUS_FEATURES_OK: u32 = 8;
/// Status bit: driver is ready for requests.
pub const STATUS_DRIVER_OK: u32 = 4;
/// Status bit: device detected a fatal error.
pub const STATUS_FAILED: u32 = 0x80;

/// InterruptStatus bit: the used ring was updated.
pub const INT_USED_RING: u32 = 1;
/// InterruptStatus bit: the device configuration changed.
pub const INT_CONFIG_CHANGE: u32 = 2;

/// Block-device configuration exposed through the MMIO config space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioBlockConfig {
    /// Device capacity in 512-byte sectors.
    pub capacity_sectors: u64,
    /// Maximum number of bytes in one request.
    pub size_max: u32,
    /// Maximum number of data segments in one request.
    pub seg_max: u32,
    /// Logical block size in bytes.
    pub blk_size: u32,
    /// Whether write requests are rejected.
    pub read_only: bool,
}

impl VirtioBlockConfig {
    /// An empty (zero-capacity) block device.
    pub const fn empty() -> Self {
        VirtioBlockConfig {
            capacity_sectors: 0,
            size_max: BLOCK_SIZE_MAX,
            seg_max: BLOCK_SEG_MAX,
            blk_size: 512,
            read_only: false,
        }
    }
}

/// Net-device configuration exposed through the MMIO config space.
///
/// This is the head of `struct virtio_net_config`: the MAC address, the link status word
/// (when `VIRTIO_NET_F_STATUS` is offered), the number of queue pairs and the MTU. Only the
/// features this transport advertises are meaningful; the remaining words are informational.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioNetConfig {
    /// Device MAC address.
    pub mac: [u8; 6],
    /// Link status (`VIRTIO_NET_S_*`).
    pub status: u16,
    /// Number of virtqueue pairs.
    pub max_virtqueue_pairs: u16,
    /// Maximum transmission unit.
    pub mtu: u16,
}

impl VirtioNetConfig {
    /// A link-up Ethernet device with the given MAC address.
    pub const fn new(mac: [u8; 6]) -> Self {
        VirtioNetConfig {
            mac,
            status: VIRTIO_NET_S_LINK_UP,
            max_virtqueue_pairs: 1,
            mtu: NET_MTU as u16,
        }
    }
}

/// Multiport console configuration exposed through the MMIO config space.
///
/// This mirrors `struct virtio_console_config`: columns, rows, the number of ports and
/// the emergency-write word. The transport advertises one port, so a guest allocates the
/// four queues of the multiport layout and speaks the control protocol on queues 2 and 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioConsoleConfig {
    /// Console width in columns.
    pub cols: u16,
    /// Console height in rows.
    pub rows: u16,
    /// Number of ports the device exposes (1 for the host-stdio backend).
    pub max_nr_ports: u16,
    /// Emergency-write word (unused without VIRTIO_CONSOLE_F_EMERG_WRITE).
    pub emerg_wr: u16,
}

impl VirtioConsoleConfig {
    /// A single-port 80x24 console.
    pub const fn new() -> Self {
        VirtioConsoleConfig {
            cols: 80,
            rows: 24,
            max_nr_ports: 1,
            emerg_wr: 0,
        }
    }
}

impl Default for VirtioConsoleConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// virtio-balloon configuration exposed through the device config space.
///
/// This is the head of `struct virtio_balloon_config`. `num_pages` is the target the host
/// wants the guest to give up; `actual` is the guest's report of the pages currently in the
/// balloon. Only the first two words are meaningful without free-page hinting or page
/// poisoning, and the remainder of the config window reads as zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtioBalloonConfig {
    /// Pages the host wants the guest to inflate.
    pub num_pages: u32,
    /// Pages the guest currently reports as inflated.
    pub actual: u32,
}

impl VirtioBalloonConfig {
    /// A balloon with the given host target and no inflated pages yet.
    pub const fn new(num_pages: u32) -> Self {
        VirtioBalloonConfig {
            num_pages,
            actual: 0,
        }
    }
}

/// Which kind of input device a virtio-input transport carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtioInputKind {
    /// A keyboard: EV_KEY plus EV_SYN, with the usual editing keys.
    Keyboard,
    /// A pointer/tablet: EV_KEY buttons, EV_REL movement and EV_ABS coordinates.
    Tablet,
}

/// virtio-input configuration advertised through the device config space.
///
/// The config space is not a plain struct: the driver writes `select` and `subsel`, reads
/// `size`, and then reads that many bytes of the union at [`INPUT_CFG_DATA`]. This type owns
/// the immutable description the transport derives those answers from: the name/serial, the
/// input IDs, and the EV_BITS/ABS_INFO tables Linux enumerates during probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtioInputConfig {
    kind: VirtioInputKind,
}

impl VirtioInputConfig {
    /// A keyboard.
    pub const fn keyboard() -> Self {
        VirtioInputConfig {
            kind: VirtioInputKind::Keyboard,
        }
    }

    /// A pointer/tablet with relative and absolute axes.
    pub const fn tablet() -> Self {
        VirtioInputConfig {
            kind: VirtioInputKind::Tablet,
        }
    }

    /// The device kind.
    pub const fn kind(&self) -> VirtioInputKind {
        self.kind
    }

    /// Human-readable device name (VIRTIO_INPUT_CFG_ID_NAME).
    pub const fn name(&self) -> &'static str {
        match self.kind {
            VirtioInputKind::Keyboard => "rox virtio keyboard",
            VirtioInputKind::Tablet => "rox virtio tablet",
        }
    }

    /// Device serial (VIRTIO_INPUT_CFG_ID_SERIAL).
    pub const fn serial(&self) -> &'static str {
        match self.kind {
            VirtioInputKind::Keyboard => "rox-keyboard-0",
            VirtioInputKind::Tablet => "rox-tablet-0",
        }
    }

    /// Keys/buttons advertised through EV_KEY.
    fn keys(&self) -> &'static [u16] {
        // Every standard key code (KEY_ESC = 1 through KEY_MICMUTE = 248), so a full host
        // keyboard (for example a VNC viewer) reaches the guest; Linux drops EV_KEY codes a
        // device did not advertise.
        const KEYBOARD: [u16; 248] = {
            let mut keys = [0u16; 248];
            let mut i = 0;
            while i < keys.len() {
                keys[i] = i as u16 + 1;
                i += 1;
            }
            keys
        };
        const TABLET: [u16; 4] = [BTN_LEFT, BTN_RIGHT, 0x112, BTN_TOUCH]; // 0x112 = BTN_MIDDLE
        match self.kind {
            VirtioInputKind::Keyboard => &KEYBOARD,
            VirtioInputKind::Tablet => &TABLET,
        }
    }

    /// Relative axes advertised through EV_REL.
    const fn relative_axes(&self) -> &'static [u16] {
        const TABLET: [u16; 3] = [REL_X, REL_Y, REL_WHEEL];
        match self.kind {
            VirtioInputKind::Keyboard => &[],
            VirtioInputKind::Tablet => &TABLET,
        }
    }

    /// Absolute axes advertised through EV_ABS.
    const fn absolute_axes(&self) -> &'static [u16] {
        const TABLET: [u16; 3] = [ABS_X, ABS_Y, ABS_PRESSURE];
        match self.kind {
            VirtioInputKind::Keyboard => &[],
            VirtioInputKind::Tablet => &TABLET,
        }
    }

    /// The VIRTIO_INPUT_CFG_ID_DEVIDS payload (bustype, vendor, product, version).
    fn devids(&self) -> [u8; 8] {
        let product = match self.kind {
            VirtioInputKind::Keyboard => 0x0001u16,
            VirtioInputKind::Tablet => 0x0002,
        };
        let mut bytes = [0u8; 8];
        bytes[0..2].copy_from_slice(&0x06u16.to_le_bytes()); // BUS_VIRTUAL
        bytes[2..4].copy_from_slice(&0x726fu16.to_le_bytes()); // "ro"
        bytes[4..6].copy_from_slice(&product.to_le_bytes());
        bytes[6..8].copy_from_slice(&1u16.to_le_bytes());
        bytes
    }

    /// Build an EV_BITS bitmap and return its length in bytes.
    fn event_bitmap(&self, event_type: u8) -> (u8, [u8; 128]) {
        let mut data = [0u8; 128];
        let codes: &[u16] = match event_type {
            EV_SYN => &[SYN_REPORT],
            EV_KEY => self.keys(),
            EV_REL => self.relative_axes(),
            EV_ABS => self.absolute_axes(),
            _ => return (0, data),
        };
        if codes.is_empty() {
            return (0, data);
        }
        let mut highest = 0u16;
        for code in codes {
            highest = highest.max(*code);
            let bit = usize::from(*code);
            data[bit / 8] |= 1 << (bit % 8);
        }
        let len = usize::from(highest) / 8 + 1;
        (len as u8, data)
    }

    /// The ABS_INFO payload for one axis, or None when the axis is not advertised.
    fn abs_info(&self, axis: u8) -> Option<[u8; 20]> {
        let (min, max) = match (self.kind, axis) {
            (VirtioInputKind::Tablet, 0x00) | (VirtioInputKind::Tablet, 0x01) => (0u32, 0x7fffu32),
            (VirtioInputKind::Tablet, 0x18) => (0, 255),
            _ => return None,
        };
        let mut bytes = [0u8; 20];
        bytes[0..4].copy_from_slice(&min.to_le_bytes());
        bytes[4..8].copy_from_slice(&max.to_le_bytes());
        // fuzz @8, flat @12 and res @16 are all zero: an emulated device has no noise or
        // physical resolution to report.
        Some(bytes)
    }

    /// Fill the config union for a `(select, subsel)` pair and return the `size` field.
    ///
    /// This is the single source of truth for both transports (virtio-mmio and virtio-pci).
    pub fn fill_config(&self, select: u8, subsel: u8, data: &mut [u8; 128]) -> u8 {
        data.fill(0);
        match select {
            VIRTIO_INPUT_CFG_ID_NAME => {
                let name = self.name().as_bytes();
                data[..name.len()].copy_from_slice(name);
                name.len() as u8
            }
            VIRTIO_INPUT_CFG_ID_SERIAL => {
                let serial = self.serial().as_bytes();
                data[..serial.len()].copy_from_slice(serial);
                serial.len() as u8
            }
            VIRTIO_INPUT_CFG_ID_DEVIDS => {
                data[..8].copy_from_slice(&self.devids());
                8
            }
            VIRTIO_INPUT_CFG_PROP_BITS => 0,
            VIRTIO_INPUT_CFG_EV_BITS => {
                let (len, bitmap) = self.event_bitmap(subsel);
                data.copy_from_slice(&bitmap);
                len
            }
            VIRTIO_INPUT_CFG_ABS_INFO => match self.abs_info(subsel) {
                Some(info) => {
                    data[..20].copy_from_slice(&info);
                    20
                }
                None => 0,
            },
            _ => 0,
        }
    }
}

/// 9P transport configuration exposed through the MMIO config space.
///
/// This mirrors `struct virtio_9p_config`: a 16-bit tag length followed by the tag bytes
/// (not NUL terminated). The tag is the name a guest passes to `mount -t 9p -o trans=virtio`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Virtio9pConfig {
    tag_len: u16,
    tag: [u8; NINEP_TAG_MAX],
}

impl Virtio9pConfig {
    /// Build a configuration from a non-empty mount tag.
    pub fn new(tag: &[u8]) -> Option<Self> {
        if tag.is_empty() || tag.len() > NINEP_TAG_MAX || tag.contains(&0) {
            return None;
        }
        let mut bytes = [0u8; NINEP_TAG_MAX];
        bytes[..tag.len()].copy_from_slice(tag);
        Some(Virtio9pConfig {
            tag_len: tag.len() as u16,
            tag: bytes,
        })
    }

    /// The mount tag bytes.
    pub fn tag(&self) -> &[u8] {
        &self.tag[..usize::from(self.tag_len)]
    }
}

/// Modern split-virtqueue addressing state for one queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtioQueueState {
    /// Number of descriptors configured by the driver.
    pub num: u32,
    /// Whether the driver has set QueueReady.
    pub ready: bool,
    /// Physical address of the descriptor table.
    pub desc: u64,
    /// Physical address of the available ring.
    pub driver: u64,
    /// Physical address of the used ring.
    pub device: u64,
    /// Legacy queue alignment (reserved in a version-2 device).
    pub align: u32,
    /// Legacy queue page frame number (reserved in a version-2 device).
    pub pfn: u32,
}

impl VirtioQueueState {
    /// A queue that has not been configured.
    pub const EMPTY: Self = VirtioQueueState {
        num: 0,
        ready: false,
        desc: 0,
        driver: 0,
        device: 0,
        align: 0,
        pfn: 0,
    };
}

/// A virtio-mmio transport instance for one machine slot.
#[derive(Clone, Debug)]
pub struct VirtioMmio {
    device_id: u32,
    vendor_id: u32,
    device_features: u64,
    driver_features_sel: u32,
    device_features_sel: u32,
    driver_features: u64,
    status: u32,
    guest_page_size: u32,
    queue_sel: u32,
    queue_num_max: u32,
    /// Per-queue addressing state (index 0 = first queue of the device).
    queues: [VirtioQueueState; MAX_QUEUES],
    interrupt_status: u32,
    config_generation: u32,
    block: Option<VirtioBlockConfig>,
    net: Option<VirtioNetConfig>,
    ninep: Option<Virtio9pConfig>,
    console: Option<VirtioConsoleConfig>,
    input: Option<VirtioInputConfig>,
    /// Writable virtio-input config selector.
    input_select: u8,
    /// Writable virtio-input config sub-selector (event type or ABS axis).
    input_subsel: u8,
    /// Whether the entropy device is attached (it has no config space).
    rng: bool,
    /// Balloon target and guest-reported actual page count, if attached.
    balloon: Option<VirtioBalloonConfig>,
    /// Bitmask of queues written to QueueNotify since the last read.
    notified: u32,
}

impl Default for VirtioMmio {
    fn default() -> Self {
        Self::none()
    }
}

impl VirtioMmio {
    /// A valid transport with no device attached (DeviceID == 0).
    pub const fn none() -> Self {
        VirtioMmio {
            device_id: DEVICE_ID_NONE,
            vendor_id: VENDOR_ID,
            device_features: 0,
            driver_features_sel: 0,
            device_features_sel: 0,
            driver_features: 0,
            status: 0,
            guest_page_size: 0,
            queue_sel: 0,
            queue_num_max: 0,
            queues: [VirtioQueueState::EMPTY; MAX_QUEUES],
            interrupt_status: 0,
            config_generation: 0,
            block: None,
            net: None,
            ninep: None,
            console: None,
            input: None,
            input_select: 0,
            input_subsel: 0,
            rng: false,
            balloon: None,
            notified: 0,
        }
    }

    /// A virtio block device with capacity_sectors 512-byte sectors.
    pub fn block(capacity_sectors: u64, read_only: bool) -> Self {
        let mut device = Self::none();
        device.configure_block(capacity_sectors, read_only);
        device
    }

    /// Replace this slot's device with a block device and reset its transport state.
    pub fn configure_block(&mut self, capacity_sectors: u64, read_only: bool) {
        self.device_id = DEVICE_ID_BLOCK;
        self.net = None;
        self.ninep = None;
        self.console = None;
        self.input = None;
        self.rng = false;
        self.balloon = None;
        self.block = Some(VirtioBlockConfig {
            capacity_sectors,
            size_max: BLOCK_SIZE_MAX,
            seg_max: BLOCK_SEG_MAX,
            blk_size: 512,
            read_only,
        });
        self.device_features = VIRTIO_F_VERSION_1
            | VIRTIO_BLK_F_SIZE_MAX
            | VIRTIO_BLK_F_SEG_MAX
            | VIRTIO_BLK_F_BLK_SIZE
            | VIRTIO_BLK_F_FLUSH;
        if read_only {
            self.device_features |= VIRTIO_BLK_F_RO;
        }
        self.queue_num_max = QUEUE_NUM_MAX;
        self.reset_transport();
    }

    /// A virtio network device with the given MAC address.
    pub fn net(mac: [u8; 6]) -> Self {
        let mut device = Self::none();
        device.configure_net(mac);
        device
    }

    /// Replace this slot's device with a network device and reset its transport state.
    ///
    /// The device offers `VIRTIO_F_VERSION_1`, `VIRTIO_NET_F_MAC` and
    /// `VIRTIO_NET_F_STATUS` over two split virtqueues (0 = receive, 1 = transmit). No
    /// mergeable-RX-buffer or checksum-offload feature is offered. Because the transport
    /// advertises `VIRTIO_F_VERSION_1`, the packet header is the 12-byte
    /// `struct virtio_net_hdr_mrg_rxbuf` form (Linux selects it for version-1 devices even
    /// without mergeable buffers).
    pub fn configure_net(&mut self, mac: [u8; 6]) {
        self.device_id = DEVICE_ID_NET;
        self.block = None;
        self.ninep = None;
        self.console = None;
        self.input = None;
        self.rng = false;
        self.balloon = None;
        self.net = Some(VirtioNetConfig::new(mac));
        self.device_features = VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS;
        self.queue_num_max = QUEUE_NUM_MAX;
        self.reset_transport();
    }

    /// A virtio 9P transport with the given mount tag.
    pub fn ninep(tag: &[u8]) -> Option<Self> {
        let mut device = Self::none();
        device.configure_9p(tag)?;
        Some(device)
    }

    /// Replace this slot's device with a virtio 9P transport and reset its state.
    ///
    /// The device offers `VIRTIO_F_VERSION_1` and `VIRTIO_9P_MOUNT_TAG` over one
    /// request virtqueue. The config space carries the tag the guest names in its mount.
    pub fn configure_9p(&mut self, tag: &[u8]) -> Option<()> {
        let config = Virtio9pConfig::new(tag)?;
        self.device_id = DEVICE_ID_9P;
        self.block = None;
        self.net = None;
        self.console = None;
        self.input = None;
        self.rng = false;
        self.balloon = None;
        self.ninep = Some(config);
        self.device_features = VIRTIO_F_VERSION_1 | VIRTIO_9P_MOUNT_TAG;
        self.queue_num_max = QUEUE_NUM_MAX;
        self.reset_transport();
        Some(())
    }

    /// A virtio multiport console with one port and the given size.
    pub fn console(config: VirtioConsoleConfig) -> Self {
        let mut device = Self::none();
        device.configure_console(config);
        device
    }

    /// Replace this slot's device with a multiport console and reset its transport state.
    ///
    /// The device offers `VIRTIO_F_VERSION_1`, `VIRTIO_CONSOLE_F_SIZE` and
    /// `VIRTIO_CONSOLE_F_MULTIPORT` over four split virtqueues. A guest that negotiates
    /// MULTIPORT allocates one receive/transmit pair for port 0 plus the control pair.
    pub fn configure_console(&mut self, config: VirtioConsoleConfig) {
        self.device_id = DEVICE_ID_CONSOLE;
        self.block = None;
        self.net = None;
        self.ninep = None;
        self.input = None;
        self.rng = false;
        self.balloon = None;
        self.console = Some(VirtioConsoleConfig {
            max_nr_ports: config.max_nr_ports.max(1),
            ..config
        });
        self.device_features =
            VIRTIO_F_VERSION_1 | VIRTIO_CONSOLE_F_SIZE | VIRTIO_CONSOLE_F_MULTIPORT;
        self.queue_num_max = QUEUE_NUM_MAX;
        self.reset_transport();
    }

    /// A virtio entropy device.
    pub fn rng() -> Self {
        let mut device = Self::none();
        device.configure_rng();
        device
    }

    /// Replace this slot's device with an entropy device and reset its transport state.
    ///
    /// The device offers only `VIRTIO_F_VERSION_1` over one request virtqueue. It has no
    /// device-specific config space: a driver posts writable buffers and the device fills
    /// them with random bytes.
    pub fn configure_rng(&mut self) {
        self.device_id = DEVICE_ID_RNG;
        self.block = None;
        self.net = None;
        self.ninep = None;
        self.console = None;
        self.rng = true;
        self.balloon = None;
        self.device_features = VIRTIO_F_VERSION_1;
        self.queue_num_max = QUEUE_NUM_MAX;
        self.reset_transport();
    }

    /// A virtio memory balloon with the given host target.
    pub fn balloon(num_pages: u32) -> Self {
        let mut device = Self::none();
        device.configure_balloon(num_pages);
        device
    }

    /// Replace this slot's device with a memory balloon and reset its transport state.
    ///
    /// The device offers `VIRTIO_F_VERSION_1` and `VIRTIO_BALLOON_F_STATS_VQ` over three
    /// split virtqueues: 0 = inflate, 1 = deflate, 2 = statistics. The config space is
    /// `struct virtio_balloon_config`: the host writes `num_pages` (the target), and the
    /// driver writes `actual` after it inflates or deflates pages.
    pub fn configure_balloon(&mut self, num_pages: u32) {
        self.device_id = DEVICE_ID_BALLOON;
        self.block = None;
        self.net = None;
        self.ninep = None;
        self.console = None;
        self.input = None;
        self.rng = false;
        self.balloon = Some(VirtioBalloonConfig::new(num_pages));
        self.device_features = VIRTIO_F_VERSION_1 | VIRTIO_BALLOON_F_STATS_VQ;
        self.queue_num_max = QUEUE_NUM_MAX;
        self.reset_transport();
    }

    /// A virtio input device of the requested kind.
    pub fn input(config: VirtioInputConfig) -> Self {
        let mut device = Self::none();
        device.configure_input(config);
        device
    }

    /// Replace this slot's device with a virtio input device and reset its transport state.
    ///
    /// The device offers only `VIRTIO_F_VERSION_1` over two split virtqueues: queue 0
    /// carries 8-byte `virtio_input_event` records from the device to the guest (the driver
    /// posts empty buffers) and queue 1 carries guest status events such as LED updates.
    /// The config space follows `struct virtio_input_config`: the driver writes `select` and
    /// `subsel` and then reads `size` bytes of the union.
    pub fn configure_input(&mut self, config: VirtioInputConfig) {
        self.device_id = DEVICE_ID_INPUT;
        self.block = None;
        self.net = None;
        self.ninep = None;
        self.console = None;
        self.rng = false;
        self.balloon = None;
        self.input = Some(config);
        self.device_features = VIRTIO_F_VERSION_1;
        self.queue_num_max = QUEUE_NUM_MAX;
        self.reset_transport();
    }

    /// Detach the device, leaving a valid header with DeviceID == 0.
    pub fn remove_device(&mut self) {
        self.device_id = DEVICE_ID_NONE;
        self.block = None;
        self.net = None;
        self.ninep = None;
        self.console = None;
        self.input = None;
        self.rng = false;
        self.balloon = None;
        self.device_features = 0;
        self.queue_num_max = 0;
        self.reset_transport();
    }

    /// The device ID reported at offset 0x008.
    pub const fn device_id(&self) -> u32 {
        self.device_id
    }

    /// The negotiated device status.
    pub const fn status(&self) -> u32 {
        self.status
    }

    /// The features offered by the attached device.
    pub const fn features(&self) -> u64 {
        self.device_features
    }

    /// The configured block capacity in 512-byte sectors, if this is a block device.
    pub fn capacity_sectors(&self) -> Option<u64> {
        self.block.map(|config| config.capacity_sectors)
    }

    /// Whether the device is a block device.
    pub const fn is_block(&self) -> bool {
        self.block.is_some()
    }

    /// Whether the device is a network device.
    pub const fn is_net(&self) -> bool {
        self.net.is_some()
    }

    /// Whether the device is a 9P transport.
    pub const fn is_9p(&self) -> bool {
        self.ninep.is_some()
    }

    /// Whether the device is a multiport console.
    pub const fn is_console(&self) -> bool {
        self.console.is_some()
    }

    /// Whether the device is an entropy device.
    pub const fn is_rng(&self) -> bool {
        self.rng
    }

    /// Whether the device is a virtio input device.
    pub const fn is_input(&self) -> bool {
        self.input.is_some()
    }

    /// Whether the device is a virtio memory balloon.
    pub const fn is_balloon(&self) -> bool {
        self.balloon.is_some()
    }

    /// The balloon configuration, if this is a memory balloon.
    pub const fn balloon_config(&self) -> Option<VirtioBalloonConfig> {
        self.balloon
    }

    /// The host target in pages, if this is a memory balloon.
    pub const fn balloon_target(&self) -> Option<u32> {
        match self.balloon {
            Some(config) => Some(config.num_pages),
            None => None,
        }
    }

    /// The guest-reported inflated page count, if this is a memory balloon.
    pub const fn balloon_actual(&self) -> Option<u32> {
        match self.balloon {
            Some(config) => Some(config.actual),
            None => None,
        }
    }

    /// Set the balloon target the host wants the guest to reach.
    pub fn set_balloon_target(&mut self, num_pages: u32) {
        if let Some(config) = self.balloon.as_mut() {
            config.num_pages = num_pages;
        }
    }

    /// Record the guest-visible inflated page count.
    pub fn set_balloon_actual(&mut self, actual: u32) {
        if let Some(config) = self.balloon.as_mut() {
            config.actual = actual;
        }
    }

    /// The configured input device description, if this is a virtio input device.
    pub const fn input_config(&self) -> Option<VirtioInputConfig> {
        self.input
    }

    /// The configured console size and port count, if this is a console.
    pub const fn console_config(&self) -> Option<VirtioConsoleConfig> {
        self.console
    }

    /// The configured 9P mount tag, if this is a 9P transport.
    pub fn ninep_tag(&self) -> Option<&[u8]> {
        self.ninep.as_ref().map(Virtio9pConfig::tag)
    }

    /// The configured MAC address, if this is a network device.
    pub const fn mac(&self) -> Option<[u8; 6]> {
        match self.net {
            Some(config) => Some(config.mac),
            None => None,
        }
    }

    /// The link-status word, if this is a network device.
    pub const fn net_status(&self) -> Option<u16> {
        match self.net {
            Some(config) => Some(config.status),
            None => None,
        }
    }

    /// Number of virtqueues the attached device exposes.
    pub const fn queue_count(&self) -> u32 {
        if self.net.is_some() {
            NET_QUEUE_COUNT
        } else if self.console.is_some() {
            CONSOLE_QUEUE_COUNT
        } else if self.input.is_some() {
            INPUT_QUEUE_COUNT
        } else if self.balloon.is_some() {
            BALLOON_QUEUE_COUNT
        } else if self.block.is_some() || self.ninep.is_some() || self.rng {
            1
        } else {
            0
        }
    }

    /// The current queue state for queue index, or an empty state when it does not exist.
    pub const fn queue_state(&self, index: u32) -> VirtioQueueState {
        if index >= self.queue_count() || index as usize >= MAX_QUEUES {
            return VirtioQueueState::EMPTY;
        }
        self.queues[index as usize]
    }

    /// Take the bitmask of queues notified since the last call.
    ///
    /// Bit `n` is set when the driver kicked queue `n`. The caller can then service every
    /// advertised queue without consuming notifications one at a time.
    pub fn take_notifications(&mut self) -> u32 {
        core::mem::take(&mut self.notified)
    }

    /// Whether queue 0 was notified since the last call (the block-device convenience form).
    pub fn take_notification(&mut self) -> bool {
        let first = self.notified & 1 != 0;
        self.notified &= !1;
        first
    }

    /// Record that the device wrote used-ring entries and raise INT_USED_RING.
    pub fn signal_used(&mut self) {
        self.interrupt_status |= INT_USED_RING;
    }

    /// Record that the device config space changed and raise INT_CONFIG_CHANGE.
    pub fn signal_config_change(&mut self) {
        self.interrupt_status |= INT_CONFIG_CHANGE;
    }

    /// Current interrupt status bits.
    pub const fn interrupt_status(&self) -> u32 {
        self.interrupt_status
    }

    /// Whether the device's interrupt line is asserted (any InterruptStatus bit set).
    pub const fn irq_level(&self) -> bool {
        self.interrupt_status != 0
    }

    /// Whether the driver completed the feature/status handshake and can receive requests.
    pub const fn driver_ready(&self) -> bool {
        self.status & (STATUS_FEATURES_OK | STATUS_DRIVER_OK)
            == (STATUS_FEATURES_OK | STATUS_DRIVER_OK)
    }

    /// Clear all transport state, keeping the device identity and config space.
    fn reset_transport(&mut self) {
        self.driver_features_sel = 0;
        self.device_features_sel = 0;
        self.driver_features = 0;
        self.status = 0;
        self.guest_page_size = 0;
        self.queue_sel = 0;
        self.queues = [VirtioQueueState::EMPTY; MAX_QUEUES];
        self.interrupt_status = 0;
        self.config_generation = 0;
        self.input_select = 0;
        self.input_subsel = 0;
        self.notified = 0;
    }

    /// Reset the transport to its power-on state, keeping the device identity and config.
    pub fn reset(&mut self) {
        self.reset_transport();
        // The host target is policy that survives a device reset; the inflated count is
        // device/driver state and starts over.
        if let Some(config) = self.balloon.as_mut() {
            config.actual = 0;
        }
        self.queue_num_max = if self.device_id == DEVICE_ID_NONE {
            0
        } else {
            QUEUE_NUM_MAX
        };
    }

    /// Whether QueueSel names a queue this transport implements.
    const fn queue_selected(&self) -> bool {
        self.queue_sel < self.queue_count()
    }

    /// The queue named by QueueSel. Only call with `queue_selected` true.
    const fn queue(&self) -> &VirtioQueueState {
        &self.queues[self.queue_sel as usize]
    }

    /// The mutable queue named by QueueSel. Only call with `queue_selected` true.
    fn queue_mut(&mut self) -> &mut VirtioQueueState {
        &mut self.queues[self.queue_sel as usize]
    }

    fn feature_word(features: u64, sel: u32) -> u32 {
        match sel {
            0 => features as u32,
            1 => (features >> 32) as u32,
            _ => 0,
        }
    }

    fn set_feature_word(features: &mut u64, sel: u32, value: u32) {
        match sel {
            0 => *features = (*features & !0xffff_ffff) | u64::from(value),
            1 => *features = (*features & 0xffff_ffff) | (u64::from(value) << 32),
            _ => {}
        }
    }

    /// Copy one little-endian register-sized slice out of a device config space.
    fn read_config_bytes(bytes: &[u8], offset: u64, size: AccessSize) -> Option<u64> {
        let start = usize::try_from(offset.checked_sub(CONFIG_OFFSET)?).ok()?;
        let len = usize::try_from(size.bytes()).ok()?;
        let end = start.checked_add(len)?;
        if end > bytes.len() {
            return None;
        }
        let mut value = [0u8; 8];
        value[..len].copy_from_slice(&bytes[start..end]);
        Some(u64::from_le_bytes(value))
    }

    fn read_block_config(&self, offset: u64, size: AccessSize) -> Option<u64> {
        let config = self.block?;
        // Linux `struct virtio_blk_config`: capacity @0, size_max @8, seg_max @12,
        // geometry @16, blk_size @20, topology @24, writeback @32. The old layout put
        // blk_size at offset 8, so a Linux driver read size_max as the logical block size
        // and then read 0 for blk_size at 20, rejecting the device.
        let mut bytes = [0u8; 36];
        bytes[0..8].copy_from_slice(&config.capacity_sectors.to_le_bytes());
        bytes[8..12].copy_from_slice(&config.size_max.to_le_bytes());
        bytes[12..16].copy_from_slice(&config.seg_max.to_le_bytes());
        bytes[20..24].copy_from_slice(&config.blk_size.to_le_bytes());
        bytes[32] = 1; // writeback cache enabled (feature not offered)
        Self::read_config_bytes(&bytes, offset, size)
    }

    fn read_net_config(&self, offset: u64, size: AccessSize) -> Option<u64> {
        let config = self.net?;
        // `struct virtio_net_config`: mac @0 (6 bytes), status @6, max_virtqueue_pairs @8,
        // mtu @10, then speed/duplex fields the device does not advertise.
        let mut bytes = [0u8; 32];
        bytes[0..6].copy_from_slice(&config.mac);
        bytes[6..8].copy_from_slice(&config.status.to_le_bytes());
        bytes[8..10].copy_from_slice(&config.max_virtqueue_pairs.to_le_bytes());
        bytes[10..12].copy_from_slice(&config.mtu.to_le_bytes());
        Self::read_config_bytes(&bytes, offset, size)
    }

    fn read_console_config(&self, offset: u64, size: AccessSize) -> Option<u64> {
        let config = self.console?;
        // UAPI `struct virtio_console_config` is packed and has u32 max_nr_ports and
        // emerg_wr, so it is 12 bytes: cols @0, rows @2, max_nr_ports @4, emerg_wr @8.
        let mut bytes = [0u8; 12];
        bytes[0..2].copy_from_slice(&config.cols.to_le_bytes());
        bytes[2..4].copy_from_slice(&config.rows.to_le_bytes());
        bytes[4..8].copy_from_slice(&u32::from(config.max_nr_ports).to_le_bytes());
        bytes[8..12].copy_from_slice(&u32::from(config.emerg_wr).to_le_bytes());
        Self::read_config_bytes(&bytes, offset, size)
    }

    fn read_input_config(&self, offset: u64, size: AccessSize) -> Option<u64> {
        let config = self.input?;
        // `struct virtio_input_config`: select @0, subsel @1, size @2, reserved @3..8,
        // then the union @8. The driver reads `size` and then exactly that many bytes.
        let mut bytes = [0u8; INPUT_CFG_LEN];
        let mut data = [0u8; 128];
        let len = config.fill_config(self.input_select, self.input_subsel, &mut data);
        bytes[0] = self.input_select;
        bytes[1] = self.input_subsel;
        bytes[2] = len;
        bytes[8..8 + data.len()].copy_from_slice(&data);
        Self::read_config_bytes(&bytes, offset, size)
    }

    fn write_input_config(&mut self, offset: u64, size: AccessSize, value: u64) {
        let start = usize::try_from(offset.saturating_sub(CONFIG_OFFSET)).unwrap_or(usize::MAX);
        if start > 1 {
            return;
        }
        for index in start..start + size.bytes() as usize {
            let byte = (value >> ((index - start) * 8)) as u8;
            match index {
                0 => self.input_select = byte,
                1 => self.input_subsel = byte,
                _ => {}
            }
        }
    }

    fn read_balloon_config(&self, offset: u64, size: AccessSize) -> Option<u64> {
        let config = self.balloon?;
        // `struct virtio_balloon_config`: num_pages @0, actual @4, then the free-page-hint
        // command id and poison word, which stay zero because neither feature is offered.
        let mut bytes = [0u8; BALLOON_CFG_LEN];
        bytes[0..4].copy_from_slice(&config.num_pages.to_le_bytes());
        bytes[4..8].copy_from_slice(&config.actual.to_le_bytes());
        Self::read_config_bytes(&bytes, offset, size)
    }

    fn write_balloon_config(&mut self, offset: u64, size: AccessSize, value: u64) {
        let start = usize::try_from(offset.saturating_sub(CONFIG_OFFSET)).unwrap_or(usize::MAX);
        if start >= 8 {
            return;
        }
        let Some(config) = self.balloon.as_mut() else {
            return;
        };
        for index in start..start + size.bytes() as usize {
            let byte = (value >> ((index - start) * 8)) as u8;
            let word = if index < 4 {
                &mut config.num_pages
            } else {
                &mut config.actual
            };
            let shift = (index % 4) * 8;
            *word = (*word & !(0xff << shift)) | (u32::from(byte) << shift);
        }
    }

    fn read_9p_config(&self, offset: u64, size: AccessSize) -> Option<u64> {
        let config = self.ninep?;
        // `struct virtio_9p_config`: tag_len @0 (little-endian u16), tag bytes @2.
        let mut bytes = [0u8; 2 + NINEP_TAG_MAX];
        bytes[0..2].copy_from_slice(&config.tag_len.to_le_bytes());
        bytes[2..2 + config.tag().len()].copy_from_slice(config.tag());
        Self::read_config_bytes(&bytes, offset, size)
    }

    fn write_status(&mut self, value: u32) {
        if value == 0 {
            self.reset();
            return;
        }
        self.status = value;
        if value & STATUS_FEATURES_OK != 0 && self.driver_features & !self.device_features != 0 {
            // The driver selected a feature this device did not offer. The transport must
            // clear FEATURES_OK so the driver can fall back or fail cleanly.
            self.status &= !STATUS_FEATURES_OK;
        }
    }
}

impl MmioDevice for VirtioMmio {
    fn name(&self) -> &'static str {
        "virtio-mmio"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        match offset {
            0x000 => read_register(MAGIC, size),
            0x004 => read_register(VERSION, size),
            0x008 => read_register(self.device_id, size),
            0x00c => read_register(self.vendor_id, size),
            0x010 => {
                if size == AccessSize::U64 {
                    self.device_features
                } else {
                    u64::from(Self::feature_word(
                        self.device_features,
                        self.device_features_sel,
                    ))
                }
            }
            0x014 => read_register(self.device_features_sel, size),
            0x020 => {
                if size == AccessSize::U64 {
                    self.driver_features
                } else {
                    u64::from(Self::feature_word(
                        self.driver_features,
                        self.driver_features_sel,
                    ))
                }
            }
            0x024 => read_register(self.driver_features_sel, size),
            0x028 => read_register(self.guest_page_size, size),
            0x030 => read_register(self.queue_sel, size),
            0x034 if self.queue_selected() => read_register(self.queue_num_max, size),
            0x038 if self.queue_selected() => read_register(self.queue().num, size),
            0x03c if self.queue_selected() => read_register(self.queue().align, size),
            0x040 if self.queue_selected() => read_register(self.queue().pfn, size),
            0x044 if self.queue_selected() => read_register(u32::from(self.queue().ready), size),
            0x050 => 0, // write-only
            0x060 => read_register(self.interrupt_status, size),
            0x064 => 0, // write-only
            0x070 => read_register(self.status, size),
            0x080 if self.queue_selected() => read_register(self.queue().desc as u32, size),
            0x084 if self.queue_selected() => read_register((self.queue().desc >> 32) as u32, size),
            0x090 if self.queue_selected() => read_register(self.queue().driver as u32, size),
            0x094 if self.queue_selected() => {
                read_register((self.queue().driver >> 32) as u32, size)
            }
            0x0a0 if self.queue_selected() => read_register(self.queue().device as u32, size),
            0x0a4 if self.queue_selected() => {
                read_register((self.queue().device >> 32) as u32, size)
            }
            0x0fc => read_register(self.config_generation, size),
            offset if offset >= CONFIG_OFFSET => if self.block.is_some() {
                self.read_block_config(offset, size)
            } else if self.net.is_some() {
                self.read_net_config(offset, size)
            } else if self.console.is_some() {
                self.read_console_config(offset, size)
            } else if self.input.is_some() {
                self.read_input_config(offset, size)
            } else if self.balloon.is_some() {
                self.read_balloon_config(offset, size)
            } else {
                self.read_9p_config(offset, size)
            }
            .unwrap_or(0),
            _ => 0,
        }
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        let value32 = (value & size.mask()) as u32;
        match offset {
            0x014 => self.device_features_sel = value32,
            0x024 => self.driver_features_sel = value32,
            0x020 => {
                Self::set_feature_word(&mut self.driver_features, self.driver_features_sel, value32)
            }
            0x028 => self.guest_page_size = value32,
            0x030 => self.queue_sel = value32,
            0x038 if self.queue_selected() => {
                let max = self.queue_num_max;
                let queue = self.queue_mut();
                if !queue.ready && value32 <= max {
                    queue.num = value32;
                }
            }
            0x03c if self.queue_selected() => self.queue_mut().align = value32,
            0x040 if self.queue_selected() => self.queue_mut().pfn = value32,
            0x044 if self.queue_selected() => {
                let queue = self.queue_mut();
                if value32 & 1 == 0 {
                    queue.ready = false;
                } else if queue.num != 0 {
                    queue.ready = true;
                }
            }
            0x050 => {
                // QueueNotify carries the queue index, independently of QueueSel.
                if value32 < self.queue_count() && self.device_id != DEVICE_ID_NONE {
                    self.notified |= 1 << value32;
                }
            }
            0x064 => self.interrupt_status &= !value32,
            0x070 => self.write_status(value32),
            0x080 if self.queue_selected() && !self.queue().ready => {
                let queue = self.queue_mut();
                queue.desc = (queue.desc & !0xffff_ffff) | u64::from(value32);
            }
            0x084 if self.queue_selected() && !self.queue().ready => {
                let queue = self.queue_mut();
                queue.desc = (queue.desc & 0xffff_ffff) | (u64::from(value32) << 32);
            }
            0x090 if self.queue_selected() && !self.queue().ready => {
                let queue = self.queue_mut();
                queue.driver = (queue.driver & !0xffff_ffff) | u64::from(value32);
            }
            0x094 if self.queue_selected() && !self.queue().ready => {
                let queue = self.queue_mut();
                queue.driver = (queue.driver & 0xffff_ffff) | (u64::from(value32) << 32);
            }
            0x0a0 if self.queue_selected() && !self.queue().ready => {
                let queue = self.queue_mut();
                queue.device = (queue.device & !0xffff_ffff) | u64::from(value32);
            }
            0x0a4 if self.queue_selected() && !self.queue().ready => {
                let queue = self.queue_mut();
                queue.device = (queue.device & 0xffff_ffff) | (u64::from(value32) << 32);
            }
            // The virtio-input config space has two writable selector bytes; every other
            // device config space is read-only.
            offset if offset >= CONFIG_OFFSET && self.input.is_some() => {
                self.write_input_config(offset, size, value);
            }
            offset if offset >= CONFIG_OFFSET && self.balloon.is_some() => {
                self.write_balloon_config(offset, size, value);
            }
            // The remaining config space and identification registers are read-only.
            _ => {}
        }
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }
}

/// Transport-independent virtio device view used by the machine's queue servicers.
///
/// A machine can expose a device over virtio-mmio or virtio-pci; the request processors only
/// need the negotiated feature/status handshake, the per-queue addresses and the interrupt
/// state. Keeping those behind one trait means a backing device (block, net, 9P, ...) is
/// serviced identically on either transport.
pub trait VirtioTransport: Send {
    /// The virtio device ID (block, net, 9P, ...).
    fn device_id(&self) -> u32;
    /// The features the device offers.
    fn features(&self) -> u64;
    /// The driver-written device status byte.
    fn status(&self) -> u32;
    /// Whether the driver completed FEATURES_OK and DRIVER_OK.
    fn driver_ready(&self) -> bool;
    /// Number of virtqueues the attached device exposes.
    fn queue_count(&self) -> u32;
    /// The current state of queue `index`, or an empty state when it does not exist.
    fn queue_state(&self, index: u32) -> VirtioQueueState;
    /// Whether queue 0 was notified since the last call.
    fn take_notification(&mut self) -> bool;
    /// Take every queue notification seen since the last call (bit `n` = queue `n`).
    fn take_notifications(&mut self) -> u32;
    /// Record that used-ring entries were written and raise the used-ring interrupt.
    fn signal_used(&mut self);
    /// Record that queue `queue` produced used entries.
    ///
    /// virtio-pci uses this to select the queue's MSI-X vector; transports without MSI-X
    /// simply raise their level interrupt.
    fn signal_used_queue(&mut self, queue: u32) {
        let _ = queue;
        self.signal_used();
    }
    /// Take a pending MSI message as `(address, data, requester_id)`.
    ///
    /// Only virtio-pci with MSI-X enabled returns a message. The machine delivers it to the
    /// address (the ITS translation doorbell) with the requester ID in the high half of a
    /// 64-bit write, which is how the ITS learns the PCIe DeviceID.
    fn take_msi(&mut self) -> Option<(u64, u32, u32)> {
        None
    }
    /// Whether the transport interrupt line is asserted.
    fn irq_level(&self) -> bool;
    /// Reset the transport handshake and queue state, keeping the device identity.
    fn reset(&mut self);
    /// Whether the attached device is a block device.
    fn is_block(&self) -> bool;
    /// Whether the attached device is a network device.
    fn is_net(&self) -> bool;
    /// Whether the attached device is a 9P file server.
    fn is_9p(&self) -> bool;
    /// Whether the attached device is a multiport console.
    fn is_console(&self) -> bool;
    /// Whether the attached device is an entropy source.
    fn is_rng(&self) -> bool;
    /// Whether the attached device is a virtio input device.
    fn is_input(&self) -> bool;
    /// Whether the attached device is a virtio memory balloon.
    fn is_balloon(&self) -> bool;
    /// The balloon `(num_pages, actual)` pair, when this is a balloon.
    fn balloon_config(&self) -> Option<(u32, u32)> {
        None
    }
    /// Set the host balloon target in pages.
    fn set_balloon_target(&mut self, num_pages: u32) {
        let _ = num_pages;
    }
    /// Record the guest-visible inflated page count.
    fn set_balloon_actual(&mut self, actual: u32) {
        let _ = actual;
    }
    /// Raise the configuration-change interrupt, selecting the MSI-X config vector when
    /// the transport has one.
    fn signal_config_change(&mut self) {
        self.signal_used();
    }
}

impl VirtioTransport for VirtioMmio {
    fn device_id(&self) -> u32 {
        VirtioMmio::device_id(self)
    }

    fn features(&self) -> u64 {
        VirtioMmio::features(self)
    }

    fn status(&self) -> u32 {
        VirtioMmio::status(self)
    }

    fn driver_ready(&self) -> bool {
        VirtioMmio::driver_ready(self)
    }

    fn queue_count(&self) -> u32 {
        VirtioMmio::queue_count(self)
    }

    fn queue_state(&self, index: u32) -> VirtioQueueState {
        VirtioMmio::queue_state(self, index)
    }

    fn take_notification(&mut self) -> bool {
        VirtioMmio::take_notification(self)
    }

    fn take_notifications(&mut self) -> u32 {
        VirtioMmio::take_notifications(self)
    }

    fn signal_used(&mut self) {
        VirtioMmio::signal_used(self)
    }

    fn irq_level(&self) -> bool {
        VirtioMmio::irq_level(self)
    }

    fn reset(&mut self) {
        VirtioMmio::reset(self)
    }

    fn is_block(&self) -> bool {
        VirtioMmio::is_block(self)
    }

    fn is_net(&self) -> bool {
        VirtioMmio::is_net(self)
    }

    fn is_9p(&self) -> bool {
        VirtioMmio::is_9p(self)
    }

    fn is_console(&self) -> bool {
        VirtioMmio::is_console(self)
    }

    fn is_rng(&self) -> bool {
        VirtioMmio::is_rng(self)
    }

    fn is_input(&self) -> bool {
        VirtioMmio::is_input(self)
    }

    fn is_balloon(&self) -> bool {
        VirtioMmio::is_balloon(self)
    }

    fn balloon_config(&self) -> Option<(u32, u32)> {
        VirtioMmio::balloon_config(self).map(|config| (config.num_pages, config.actual))
    }

    fn set_balloon_target(&mut self, num_pages: u32) {
        VirtioMmio::set_balloon_target(self, num_pages);
    }

    fn set_balloon_actual(&mut self, actual: u32) {
        VirtioMmio::set_balloon_actual(self, actual);
    }

    fn signal_config_change(&mut self) {
        VirtioMmio::signal_config_change(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read32(device: &mut VirtioMmio, offset: u64) -> u32 {
        device.read(offset, AccessSize::U32) as u32
    }

    #[test]
    fn header_identifies_a_modern_block_device() {
        let mut device = VirtioMmio::block(40, false);
        assert_eq!(read32(&mut device, 0x000), MAGIC);
        assert_eq!(read32(&mut device, 0x004), VERSION);
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_BLOCK);
        assert_eq!(read32(&mut device, 0x00c), VENDOR_ID);
        assert_eq!(read32(&mut device, 0x0fc), 0);
        // Capacity is a little-endian u64 at config offset 0 and is readable in pieces.
        assert_eq!(device.read(0x100, AccessSize::U64), 40);
        assert_eq!(device.read(0x100, AccessSize::U32), 40);
        assert_eq!(device.read(0x104, AccessSize::U32), 0);
        // The rest of the config space follows `struct virtio_blk_config`: size_max and
        // seg_max follow capacity, geometry occupies 16..20 and blk_size is at 20.
        assert_eq!(
            device.read(0x108, AccessSize::U32),
            u64::from(BLOCK_SIZE_MAX)
        );
        assert_eq!(
            device.read(0x10c, AccessSize::U32),
            u64::from(BLOCK_SEG_MAX)
        );
        assert_eq!(device.read(0x110, AccessSize::U32), 0);
        assert_eq!(device.read(0x114, AccessSize::U32), 512);
    }

    #[test]
    fn empty_slot_still_has_a_valid_header() {
        let mut device = VirtioMmio::none();
        assert_eq!(read32(&mut device, 0x000), MAGIC);
        assert_eq!(read32(&mut device, 0x004), VERSION);
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_NONE);
        assert_eq!(read32(&mut device, 0x034), 0);
        assert_eq!(device.read(0x100, AccessSize::U64), 0);
    }

    #[test]
    fn device_features_are_selected_by_sel() {
        let mut device = VirtioMmio::block(0, false);
        assert_eq!(read32(&mut device, 0x010) & 1, 0);
        assert_eq!(
            device.read(0x010, AccessSize::U64),
            VIRTIO_F_VERSION_1
                | VIRTIO_BLK_F_SIZE_MAX
                | VIRTIO_BLK_F_SEG_MAX
                | VIRTIO_BLK_F_BLK_SIZE
                | VIRTIO_BLK_F_FLUSH
        );
        device.write(0x014, AccessSize::U32, 1);
        assert_eq!(read32(&mut device, 0x010), 1);
        device.write(0x024, AccessSize::U32, 1);
        device.write(0x020, AccessSize::U32, 1);
        assert_eq!(device.read(0x020, AccessSize::U64), 1 << 32);
    }

    #[test]
    fn features_ok_is_rejected_for_unsupported_bits() {
        let mut device = VirtioMmio::block(0, false);
        device.write(
            0x070,
            AccessSize::U32,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER) as u64,
        );
        // Select and accept only VERSION_1.
        device.write(0x024, AccessSize::U32, 1);
        device.write(0x020, AccessSize::U32, 1);
        device.write(
            0x070,
            AccessSize::U32,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK) as u64,
        );
        assert_ne!(device.status() & STATUS_FEATURES_OK, 0);

        // A second device where the driver requests a bit the device did not offer.
        let mut bad = VirtioMmio::block(0, false);
        bad.write(0x024, AccessSize::U32, 0);
        bad.write(0x020, AccessSize::U32, 1 << 3);
        bad.write(0x070, AccessSize::U32, STATUS_FEATURES_OK as u64);
        assert_eq!(bad.status() & STATUS_FEATURES_OK, 0);
    }

    #[test]
    fn queue_registers_negotiate_before_ready() {
        let mut device = VirtioMmio::block(8, false);
        assert_eq!(read32(&mut device, 0x034), QUEUE_NUM_MAX);
        device.write(0x030, AccessSize::U32, 0);
        device.write(0x038, AccessSize::U32, 8);
        assert_eq!(read32(&mut device, 0x038), 8);
        // Address halves assemble into a 64-bit physical address.
        device.write(0x080, AccessSize::U32, 0x1234_5000);
        device.write(0x084, AccessSize::U32, 0x0000_0001);
        device.write(0x090, AccessSize::U32, 0x2000);
        device.write(0x094, AccessSize::U32, 0);
        device.write(0x0a0, AccessSize::U32, 0x3000);
        device.write(0x0a4, AccessSize::U32, 0);
        let queue = device.queue_state(0);
        assert_eq!(queue.desc, 0x1_1234_5000);
        assert_eq!(queue.driver, 0x2000);
        assert_eq!(queue.device, 0x3000);
        assert!(!queue.ready);
        // Num is frozen once the queue is ready, and ready requires a non-zero size.
        device.write(0x044, AccessSize::U32, 1);
        assert!(device.queue_state(0).ready);
        device.write(0x038, AccessSize::U32, 4);
        assert_eq!(device.queue_state(0).num, 8);
        // Queue registers read as zero for the non-existent queue 1, while QueueNotify uses
        // the queue index in its value independently of QueueSel.
        device.write(0x030, AccessSize::U32, 1);
        assert_eq!(read32(&mut device, 0x034), 0);
        assert_eq!(read32(&mut device, 0x038), 0);
        device.write(0x050, AccessSize::U32, 1);
        assert!(!device.take_notification(), "queue 1 does not exist");
        device.write(0x050, AccessSize::U32, 0);
        assert!(device.take_notification(), "notify names queue 0");
        device.write(0x030, AccessSize::U32, 0);
        device.write(0x050, AccessSize::U32, 0);
        assert!(device.take_notification());
        assert!(!device.take_notification());
    }

    #[test]
    fn reset_clears_queue_and_features() {
        let mut device = VirtioMmio::block(0, false);
        device.write(0x024, AccessSize::U32, 1);
        device.write(0x020, AccessSize::U32, 1);
        device.write(0x038, AccessSize::U32, 4);
        device.write(0x044, AccessSize::U32, 1);
        device.signal_used();
        device.write(0x070, AccessSize::U32, 0);
        assert_eq!(device.status(), 0);
        assert_eq!(device.queue_state(0), VirtioQueueState::default());
        assert!(!device.irq_level());
        assert_eq!(device.read(0x020, AccessSize::U64), 0);
        assert_eq!(device.device_id(), DEVICE_ID_BLOCK);
    }

    #[test]
    fn interrupt_status_is_w1c_and_drives_the_line() {
        let mut device = VirtioMmio::block(0, false);
        assert!(!device.irq_level());
        device.signal_used();
        assert!(device.irq_level());
        assert_eq!(read32(&mut device, 0x060), INT_USED_RING);
        device.write(0x064, AccessSize::U32, INT_USED_RING as u64);
        assert_eq!(read32(&mut device, 0x060), 0);
        assert!(!device.irq_level());
        // Acking an unrelated bit leaves the used-ring bit alone.
        device.signal_used();
        device.write(0x064, AccessSize::U32, INT_CONFIG_CHANGE as u64);
        assert_eq!(read32(&mut device, 0x060), INT_USED_RING);
    }

    #[test]
    fn status_is_readable_and_config_is_read_only() {
        let mut device = VirtioMmio::block(0, false);
        for status in [
            STATUS_ACKNOWLEDGE,
            STATUS_ACKNOWLEDGE | STATUS_DRIVER,
            STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK,
            STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK | STATUS_DRIVER_OK,
        ] {
            device.write(0x070, AccessSize::U32, status as u64);
            assert_eq!(read32(&mut device, 0x070), status);
        }
        device.write(0x100, AccessSize::U64, 99);
        assert_eq!(device.capacity_sectors(), Some(0));
    }

    #[test]
    fn net_device_exposes_mac_status_and_two_queues() {
        let mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        let mut device = VirtioMmio::net(mac);
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_NET);
        assert!(device.is_net());
        assert!(!device.is_block());
        assert_eq!(device.mac(), Some(mac));
        assert_eq!(device.net_status(), Some(VIRTIO_NET_S_LINK_UP));
        assert_eq!(device.queue_count(), NET_QUEUE_COUNT);
        assert_eq!(
            device.features(),
            VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS
        );
        // Config space: six MAC bytes, then the link-status word.
        assert_eq!(
            device.read(0x100, AccessSize::U64),
            u64::from_le_bytes([mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], 1, 0])
        );
        assert_eq!(
            device.read(0x106, AccessSize::U16),
            u64::from(VIRTIO_NET_S_LINK_UP)
        );
        assert_eq!(device.read(0x108, AccessSize::U16), 1);
        assert_eq!(device.read(0x10a, AccessSize::U16), u64::from(NET_MTU));
    }

    #[test]
    fn net_queues_are_independently_addressable_and_notified() {
        let mut device = VirtioMmio::net([1, 2, 3, 4, 5, 6]);
        for (index, desc) in [(0u32, 0x1000u64), (1, 0x2000)] {
            device.write(0x030, AccessSize::U32, u64::from(index));
            assert_eq!(read32(&mut device, 0x034), QUEUE_NUM_MAX);
            device.write(0x038, AccessSize::U32, 8);
            device.write(0x080, AccessSize::U32, desc);
            device.write(0x090, AccessSize::U32, desc + 0x100);
            device.write(0x0a0, AccessSize::U32, desc + 0x200);
            device.write(0x044, AccessSize::U32, 1);
            let queue = device.queue_state(index);
            assert!(queue.ready);
            assert_eq!(queue.desc, desc);
            assert_eq!(queue.driver, desc + 0x100);
            assert_eq!(queue.device, desc + 0x200);
        }
        // Queue 2 does not exist, but its notification bit must be ignored.
        device.write(0x030, AccessSize::U32, 2);
        assert_eq!(read32(&mut device, 0x038), 0);
        device.write(0x050, AccessSize::U32, 2);
        assert_eq!(device.take_notifications(), 0);
        // Both real queues notify through one bitmask.
        device.write(0x050, AccessSize::U32, 0);
        device.write(0x050, AccessSize::U32, 1);
        assert_eq!(device.take_notifications(), 0b11);
        assert_eq!(device.take_notifications(), 0);
        // The block convenience form only consumes bit 0.
        device.write(0x050, AccessSize::U32, 1);
        device.write(0x050, AccessSize::U32, 0);
        assert!(device.take_notification());
        assert_eq!(device.take_notifications(), 0b10);
    }

    #[test]
    fn ninep_device_exposes_its_mount_tag_and_one_queue() {
        let mut device = VirtioMmio::ninep(b"roxshare").unwrap();
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_9P);
        assert!(device.is_9p());
        assert!(!device.is_block());
        assert!(!device.is_net());
        assert_eq!(device.ninep_tag(), Some(&b"roxshare"[..]));
        assert_eq!(device.queue_count(), 1);
        assert_eq!(device.features(), VIRTIO_F_VERSION_1 | VIRTIO_9P_MOUNT_TAG);
        // struct virtio_9p_config: tag_len (little-endian u16) then the tag bytes.
        assert_eq!(device.read(0x100, AccessSize::U16), 8);
        assert_eq!(
            device.read(0x102, AccessSize::U64),
            u64::from_le_bytes(*b"roxshare")
        );
        // Only queue 0 exists; queue 1 reads as an empty transport.
        device.write(0x030, AccessSize::U32, 0);
        assert_eq!(read32(&mut device, 0x034), QUEUE_NUM_MAX);
        device.write(0x030, AccessSize::U32, 1);
        assert_eq!(read32(&mut device, 0x034), 0);
    }

    #[test]
    fn ninep_tags_are_validated_and_survive_reset() {
        assert!(Virtio9pConfig::new(b"").is_none());
        assert!(Virtio9pConfig::new(&[b'a'; NINEP_TAG_MAX + 1]).is_none());
        assert!(Virtio9pConfig::new(b"bad\0tag").is_none());
        let mut device = VirtioMmio::ninep(&[b'x'; NINEP_TAG_MAX]).unwrap();
        assert_eq!(device.ninep_tag().unwrap().len(), NINEP_TAG_MAX);
        device.write(0x030, AccessSize::U32, 0);
        device.write(0x038, AccessSize::U32, 4);
        device.write(0x044, AccessSize::U32, 1);
        assert!(device.queue_state(0).ready);
        device.write(0x070, AccessSize::U32, 0);
        assert_eq!(device.queue_state(0), VirtioQueueState::default());
        assert_eq!(device.ninep_tag().unwrap().len(), NINEP_TAG_MAX);
        device.remove_device();
        assert!(!device.is_9p());
        assert_eq!(device.device_id(), DEVICE_ID_NONE);
    }

    #[test]
    fn console_device_exposes_size_ports_and_four_queues() {
        let mut device = VirtioMmio::console(VirtioConsoleConfig {
            cols: 132,
            rows: 43,
            max_nr_ports: 1,
            emerg_wr: 0,
        });
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_CONSOLE);
        assert!(device.is_console());
        assert!(!device.is_block());
        assert!(!device.is_net());
        assert!(!device.is_9p());
        assert_eq!(device.queue_count(), CONSOLE_QUEUE_COUNT);
        assert_eq!(
            device.features(),
            VIRTIO_F_VERSION_1 | VIRTIO_CONSOLE_F_SIZE | VIRTIO_CONSOLE_F_MULTIPORT
        );
        // struct virtio_console_config: cols, rows, max_nr_ports, emerg_wr.
        assert_eq!(
            device.read(0x100, AccessSize::U64),
            u64::from_le_bytes([132, 0, 43, 0, 1, 0, 0, 0])
        );
        assert_eq!(device.read(0x104, AccessSize::U16), 1);
        // The multiport layout addresses four independent queues.
        for index in 0..CONSOLE_QUEUE_COUNT {
            device.write(0x030, AccessSize::U32, u64::from(index));
            assert_eq!(read32(&mut device, 0x034), QUEUE_NUM_MAX);
        }
        device.write(0x030, AccessSize::U32, u64::from(CONSOLE_QUEUE_COUNT));
        assert_eq!(read32(&mut device, 0x034), 0);
    }

    #[test]
    fn console_queues_are_independently_addressable_and_notified() {
        let mut device = VirtioMmio::console(VirtioConsoleConfig::new());
        for index in 0..CONSOLE_QUEUE_COUNT {
            let desc = 0x1000 + u64::from(index) * 0x1000;
            device.write(0x030, AccessSize::U32, u64::from(index));
            device.write(0x038, AccessSize::U32, 8);
            device.write(0x080, AccessSize::U32, desc);
            device.write(0x090, AccessSize::U32, desc + 0x100);
            device.write(0x0a0, AccessSize::U32, desc + 0x200);
            device.write(0x044, AccessSize::U32, 1);
            let queue = device.queue_state(index);
            assert!(queue.ready);
            assert_eq!(queue.desc, desc);
            assert_eq!(queue.driver, desc + 0x100);
            assert_eq!(queue.device, desc + 0x200);
        }
        for index in 0..CONSOLE_QUEUE_COUNT {
            device.write(0x050, AccessSize::U32, u64::from(index));
        }
        assert_eq!(device.take_notifications(), 0b1111);
        device.write(0x070, AccessSize::U32, 0);
        for index in 0..CONSOLE_QUEUE_COUNT {
            assert_eq!(device.queue_state(index), VirtioQueueState::default());
        }
        assert!(device.is_console());
    }

    #[test]
    fn rng_device_exposes_one_bare_queue_and_no_config_space() {
        let mut device = VirtioMmio::rng();
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_RNG);
        assert_eq!(read32(&mut device, 0x004), VERSION);
        assert!(device.is_rng());
        assert!(!device.is_9p() && !device.is_console() && !device.is_net());
        assert_eq!(device.queue_count(), 1);
        assert_eq!(device.features(), VIRTIO_F_VERSION_1);
        assert_eq!(read32(&mut device, 0x034), QUEUE_NUM_MAX);
        // The entropy device has no device-specific config space.
        assert_eq!(device.read(0x100, AccessSize::U64), 0);
        device.write(0x030, AccessSize::U32, 1);
        assert_eq!(read32(&mut device, 0x034), 0);
        device.write(0x050, AccessSize::U32, 0);
        assert!(device.take_notification());
    }

    #[test]
    fn input_device_exposes_two_queues_and_negotiates() {
        let mut device = VirtioMmio::input(VirtioInputConfig::keyboard());
        assert_eq!(read32(&mut device, 0x000), MAGIC);
        assert_eq!(read32(&mut device, 0x004), VERSION);
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_INPUT);
        assert!(device.is_input());
        assert!(!device.is_block() && !device.is_net() && !device.is_9p());
        assert!(!device.is_console() && !device.is_rng());
        assert_eq!(device.queue_count(), INPUT_QUEUE_COUNT);
        assert_eq!(device.features(), VIRTIO_F_VERSION_1);
        for index in 0..INPUT_QUEUE_COUNT {
            device.write(0x030, AccessSize::U32, u64::from(index));
            assert_eq!(read32(&mut device, 0x034), QUEUE_NUM_MAX);
        }
        device.write(0x030, AccessSize::U32, u64::from(INPUT_QUEUE_COUNT));
        assert_eq!(read32(&mut device, 0x034), 0);
    }

    /// A VNC/host keyboard sends every key: letters, digits, F-keys and arrows must all be
    /// advertised or Linux drops their events.
    #[test]
    fn keyboard_advertises_the_full_key_range() {
        let mut device = VirtioMmio::input(VirtioInputConfig::keyboard());
        device.write(0x100, AccessSize::U8, u64::from(VIRTIO_INPUT_CFG_EV_BITS));
        device.write(0x101, AccessSize::U8, u64::from(EV_KEY));
        assert!(device.read(0x102, AccessSize::U8) >= 31);
        for key in [2u16, 16, 19, 44, 45, 57, 59, 88, 103, 108, 125] {
            let byte = device.read(0x108 + u64::from(key / 8), AccessSize::U8);
            assert_ne!(byte & (1 << (key % 8)), 0, "key {key} not advertised");
        }
    }

    #[test]
    fn input_config_selects_name_ev_bits_and_abs_info() {
        let mut device = VirtioMmio::input(VirtioInputConfig::keyboard());
        // ID_NAME: select @0, subsel @1, size @2, string @8.
        device.write(0x100, AccessSize::U8, u64::from(VIRTIO_INPUT_CFG_ID_NAME));
        device.write(0x101, AccessSize::U8, 0);
        let name = VirtioInputConfig::keyboard().name();
        assert_eq!(device.read(0x102, AccessSize::U8), name.len() as u64);
        for (index, byte) in name.as_bytes().iter().enumerate() {
            assert_eq!(
                device.read(0x108 + index as u64, AccessSize::U8),
                u64::from(*byte)
            );
        }
        // ID_SERIAL and ID_DEVIDS are separate selections.
        device.write(0x100, AccessSize::U8, u64::from(VIRTIO_INPUT_CFG_ID_SERIAL));
        let serial = VirtioInputConfig::keyboard().serial();
        assert_eq!(device.read(0x102, AccessSize::U8), serial.len() as u64);
        device.write(0x100, AccessSize::U8, u64::from(VIRTIO_INPUT_CFG_ID_DEVIDS));
        assert_eq!(device.read(0x102, AccessSize::U8), 8);
        assert_eq!(device.read(0x108, AccessSize::U16), 0x0006);

        // EV_KEY: the size covers KEY_A and its bit is set in the bitmap.
        device.write(0x100, AccessSize::U8, u64::from(VIRTIO_INPUT_CFG_EV_BITS));
        device.write(0x101, AccessSize::U8, u64::from(EV_KEY));
        let bytes = device.read(0x102, AccessSize::U8);
        assert!(bytes >= 4, "EV_KEY bitmap must cover KEY_A");
        assert_eq!(
            device.read(0x108 + u64::from(KEY_A) / 8, AccessSize::U8) & (1 << (KEY_A % 8)),
            1 << (KEY_A % 8)
        );
        // A keyboard has no absolute axes, so EV_ABS has size zero.
        device.write(0x101, AccessSize::U8, u64::from(EV_ABS));
        assert_eq!(device.read(0x102, AccessSize::U8), 0);

        device.write(0x070, AccessSize::U32, 0);
        // Reset clears the writable selectors but keeps the device identity.
        assert_eq!(device.read(0x102, AccessSize::U8), 0);
        assert_eq!(device.device_id(), DEVICE_ID_INPUT);
        assert!(device.is_input());
    }

    #[test]
    fn tablet_input_config_exposes_relative_and_absolute_axes() {
        let mut device = VirtioMmio::input(VirtioInputConfig::tablet());
        device.write(0x100, AccessSize::U8, u64::from(VIRTIO_INPUT_CFG_EV_BITS));
        device.write(0x101, AccessSize::U8, u64::from(EV_REL));
        let rel_bytes = device.read(0x102, AccessSize::U8);
        assert_eq!(rel_bytes, 2, "REL_WHEEL is bit 8");
        device.write(0x101, AccessSize::U8, u64::from(EV_ABS));
        assert_eq!(device.read(0x102, AccessSize::U8), 4);
        // ABS_PRESSURE is bit 24, the last advertised axis.
        assert_eq!(
            device.read(0x108 + u64::from(ABS_PRESSURE) / 8, AccessSize::U8) & 1,
            1
        );
        // ABS_INFO for ABS_X: min @8, max @12, fuzz/flat/res zero.
        device.write(0x100, AccessSize::U8, u64::from(VIRTIO_INPUT_CFG_ABS_INFO));
        device.write(0x101, AccessSize::U8, u64::from(ABS_X));
        assert_eq!(device.read(0x102, AccessSize::U8), 20);
        assert_eq!(device.read(0x108, AccessSize::U32), 0);
        assert_eq!(device.read(0x10c, AccessSize::U32), 0x7fff);
        // ABS_PRESSURE has its own range; an unadvertised axis has size zero.
        device.write(0x101, AccessSize::U8, u64::from(ABS_PRESSURE));
        assert_eq!(device.read(0x10c, AccessSize::U32), 255);
        device.write(0x101, AccessSize::U8, 0x3f);
        assert_eq!(device.read(0x102, AccessSize::U8), 0);
    }

    #[test]
    fn input_select_and_subsel_accept_a_single_wide_write() {
        let mut device = VirtioMmio::input(VirtioInputConfig::tablet());
        // A halfword write at select carries select|subsel<<8.
        let value = u64::from(VIRTIO_INPUT_CFG_EV_BITS) | (u64::from(EV_ABS) << 8);
        device.write(0x100, AccessSize::U16, value);
        assert_eq!(device.read(0x102, AccessSize::U8), 4);
        // Only the selectors are writable; the size field ignores stores.
        device.write(0x102, AccessSize::U8, 99);
        assert_eq!(device.read(0x102, AccessSize::U8), 4);
        device.remove_device();
        assert!(!device.is_input());
        assert_eq!(device.device_id(), DEVICE_ID_NONE);
        assert_eq!(device.queue_count(), 0);
    }

    #[test]
    fn resetting_a_net_transport_keeps_the_mac_and_clears_both_queues() {
        let mac = [0x52, 0x54, 0x00, 0xaa, 0xbb, 0xcc];
        let mut device = VirtioMmio::net(mac);
        device.write(0x030, AccessSize::U32, 1);
        device.write(0x038, AccessSize::U32, 16);
        device.write(0x044, AccessSize::U32, 1);
        assert!(device.queue_state(1).ready);
        device.write(0x070, AccessSize::U32, 0);
        assert_eq!(device.queue_state(0), VirtioQueueState::default());
        assert_eq!(device.queue_state(1), VirtioQueueState::default());
        assert_eq!(device.mac(), Some(mac));
        assert_eq!(device.net_status(), Some(VIRTIO_NET_S_LINK_UP));
    }

    #[test]
    fn balloon_exposes_three_queues_stats_and_a_writable_config() {
        let mut device = VirtioMmio::balloon(96);
        assert_eq!(read32(&mut device, 0x008), DEVICE_ID_BALLOON);
        assert_eq!(device.queue_count(), BALLOON_QUEUE_COUNT);
        assert_eq!(
            device.features(),
            VIRTIO_F_VERSION_1 | VIRTIO_BALLOON_F_STATS_VQ
        );
        assert!(device.is_balloon());
        assert_eq!(
            device.balloon_config(),
            Some(VirtioBalloonConfig {
                num_pages: 96,
                actual: 0
            })
        );
        // struct virtio_balloon_config: num_pages @0x100 and actual @0x104.
        assert_eq!(device.read(0x100, AccessSize::U32), 96);
        assert_eq!(device.read(0x104, AccessSize::U32), 0);
        assert_eq!(device.read(0x108, AccessSize::U32), 0);
        // The driver reports actual through the config space.
        device.write(0x104, AccessSize::U32, 64);
        assert_eq!(device.balloon_config().unwrap().actual, 64);
        assert_eq!(device.read(0x104, AccessSize::U32), 64);
        // A reset clears the reported count but keeps the host target.
        device.write(0x070, AccessSize::U32, 1);
        device.write(0x070, AccessSize::U32, 0);
        assert_eq!(
            device.balloon_config(),
            Some(VirtioBalloonConfig {
                num_pages: 96,
                actual: 0
            })
        );
        // Queue 2 is the statistics queue.
        device.write(0x030, AccessSize::U32, 2);
        device.write(0x038, AccessSize::U32, 16);
        device.write(0x044, AccessSize::U32, 1);
        assert!(device.queue_state(2).ready);
    }
}
