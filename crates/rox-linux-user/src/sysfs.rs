//! A small emulated sysfs.
//!
//! The tree describes the guest's own devices, never the host's:
//!
//! * the CPU tree (`/sys/devices/system/cpu`) with its online/possible/present/offline lists,
//!   the cpu0 topology attributes and the identification registers;
//! * the device classes `/sys/class/net`, `/sys/class/block`, `/sys/class/misc` and the
//!   `/sys/block` alias, backed by the guest device table ([`GuestDevices`]);
//! * the same devices under their physical paths in `/sys/devices/virtual`, which is where the
//!   class entries point.
//!
//! A user-mode guest starts with one loopback interface and no block or misc devices, because
//! that is exactly what the emulator exposes; a runner that also gives the guest virtio devices
//! records them in [`GuestDevices`] and they appear under `/sys/block` and `/sys/class/net`
//! like real ones. A device's attributes are generated from that table (MAC address, MTU, size,
//! major:minor), so the class entries and the stat/statfs view cannot disagree.
//!
//! Everything under `/sys` that is not in this tree is "missing" (`ENOENT`) rather than falling
//! back to the host, for the same reason procfs does not fall back: a guest that lists
//! `/sys/block` must see the guest's disks, not the emulator's. The tree is read-only (0444
//! files, 0555 directories), class aliases are reported as symlinks, and `statx`/`readlinkat`
//! are served from the same targets as `open`.

use crate::host;
use crate::procfs::{self, S_IFDIR, S_IFREG};
use crate::vfs::DirEntry;

/// The emulated `MIDR_EL1`: implementer `0x41` (Arm), variant `0x0`, architecture `0xf`,
/// part `0xd0c` (Neoverse N1) and revision `0x0`.
///
/// The value matches the identity registers the interpreter reports, so a guest that reads
/// `/proc/cpuinfo`, the sysfs identification register and the ELF auxiliary vector sees one CPU.
pub const MIDR_EL1: u32 = 0x410f_d0c0;

/// S_IFLNK.
const S_IFLNK: u16 = 0o120_000;
/// The size a sysfs attribute reports, as kernfs does for every attribute file.
const ATTR_SIZE: u64 = 4096;
/// Largest device name sysfs accepts (IFNAMSIZ is 16 including the NUL).
const DEVICE_NAME_MAX: usize = 15;

/// The files below the CPU tree.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SysFileKind {
    /// `/sys/devices/system/cpu/online`.
    CpuOnline,
    /// `/sys/devices/system/cpu/possible`.
    CpuPossible,
    /// `/sys/devices/system/cpu/present`.
    CpuPresent,
    /// `/sys/devices/system/cpu/offline`.
    CpuOffline,
    /// `cpu0/topology/core_id`.
    CoreId,
    /// `cpu0/topology/physical_package_id`.
    PhysicalPackageId,
    /// `cpu0/topology/core_siblings`.
    CoreSiblings,
    /// `cpu0/topology/core_siblings_list`.
    CoreSiblingsList,
    /// `cpu0/topology/thread_siblings`.
    ThreadSiblings,
    /// `cpu0/topology/thread_siblings_list`.
    ThreadSiblingsList,
    /// `cpu0/regs/identification/midr_el1`.
    MidrEl1,
}

impl SysFileKind {
    /// A stable inode number, distinct from every directory inode.
    const fn ino(self) -> u64 {
        match self {
            SysFileKind::CpuOnline => 41,
            SysFileKind::CpuPossible => 42,
            SysFileKind::CpuPresent => 43,
            SysFileKind::CpuOffline => 44,
            SysFileKind::CoreId => 45,
            SysFileKind::PhysicalPackageId => 46,
            SysFileKind::CoreSiblings => 47,
            SysFileKind::CoreSiblingsList => 48,
            SysFileKind::ThreadSiblings => 49,
            SysFileKind::ThreadSiblingsList => 50,
            SysFileKind::MidrEl1 => 51,
        }
    }

    /// The bytes the kernel would report for this attribute on a one-CPU machine.
    pub fn content(self) -> Vec<u8> {
        match self {
            SysFileKind::CpuOnline | SysFileKind::CpuPossible | SysFileKind::CpuPresent => {
                match crate::hostproc::guest_cpus() {
                    1 => b"0\n".to_vec(),
                    count => format!("0-{}\n", count - 1).into_bytes(),
                }
            }
            // The kernel prints one newline for "no CPU is offline".
            SysFileKind::CpuOffline => b"\n".to_vec(),
            SysFileKind::CoreId | SysFileKind::PhysicalPackageId => b"0\n".to_vec(),
            // A cpumask file is the bitmap in hex, sized to the machine's CPU count: one CPU
            // is one byte's worth of digits.
            SysFileKind::CoreSiblings | SysFileKind::ThreadSiblings => b"1\n".to_vec(),
            // The same mask as a CPU list.
            SysFileKind::CoreSiblingsList | SysFileKind::ThreadSiblingsList => b"0\n".to_vec(),
            SysFileKind::MidrEl1 => format!("0x{MIDR_EL1:08x}\n").into_bytes(),
        }
    }
}

/// The attributes of one network interface.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NetAttr {
    /// `address`: the MAC address.
    Address,
    /// `addr_len`.
    AddrLen,
    /// `type`: the ARPHRD_* hardware type.
    Type,
    /// `flags`: the IFF_* flags in hex.
    Flags,
    /// `mtu`.
    Mtu,
    /// `ifindex`.
    Ifindex,
    /// `iflink`.
    Iflink,
    /// `dev_id`.
    DevId,
    /// `operstate`.
    Operstate,
    /// `carrier`.
    Carrier,
    /// `uevent`.
    Uevent,
}

impl NetAttr {
    /// The attribute file name.
    pub const fn name(self) -> &'static str {
        match self {
            NetAttr::Address => "address",
            NetAttr::AddrLen => "addr_len",
            NetAttr::Type => "type",
            NetAttr::Flags => "flags",
            NetAttr::Mtu => "mtu",
            NetAttr::Ifindex => "ifindex",
            NetAttr::Iflink => "iflink",
            NetAttr::DevId => "dev_id",
            NetAttr::Operstate => "operstate",
            NetAttr::Carrier => "carrier",
            NetAttr::Uevent => "uevent",
        }
    }

    fn from_name(name: &[u8]) -> Option<NetAttr> {
        Some(match name {
            b"address" => NetAttr::Address,
            b"addr_len" => NetAttr::AddrLen,
            b"type" => NetAttr::Type,
            b"flags" => NetAttr::Flags,
            b"mtu" => NetAttr::Mtu,
            b"ifindex" => NetAttr::Ifindex,
            b"iflink" => NetAttr::Iflink,
            b"dev_id" => NetAttr::DevId,
            b"operstate" => NetAttr::Operstate,
            b"carrier" => NetAttr::Carrier,
            b"uevent" => NetAttr::Uevent,
            _ => return None,
        })
    }

    /// The attribute files a network interface exposes, in listing order.
    const ALL: [NetAttr; 11] = [
        NetAttr::Address,
        NetAttr::AddrLen,
        NetAttr::Type,
        NetAttr::Flags,
        NetAttr::Mtu,
        NetAttr::Ifindex,
        NetAttr::Iflink,
        NetAttr::DevId,
        NetAttr::Operstate,
        NetAttr::Carrier,
        NetAttr::Uevent,
    ];
}

/// One of the per-interface statistics files.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NetStat {
    /// `rx_bytes`.
    RxBytes,
    /// `tx_bytes`.
    TxBytes,
    /// `rx_packets`.
    RxPackets,
    /// `tx_packets`.
    TxPackets,
}

impl NetStat {
    /// The attribute file name.
    pub const fn name(self) -> &'static str {
        match self {
            NetStat::RxBytes => "rx_bytes",
            NetStat::TxBytes => "tx_bytes",
            NetStat::RxPackets => "rx_packets",
            NetStat::TxPackets => "tx_packets",
        }
    }

    fn from_name(name: &[u8]) -> Option<NetStat> {
        Some(match name {
            b"rx_bytes" => NetStat::RxBytes,
            b"tx_bytes" => NetStat::TxBytes,
            b"rx_packets" => NetStat::RxPackets,
            b"tx_packets" => NetStat::TxPackets,
            _ => return None,
        })
    }

    /// The statistics files a network interface exposes.
    const ALL: [NetStat; 4] = [
        NetStat::RxBytes,
        NetStat::TxBytes,
        NetStat::RxPackets,
        NetStat::TxPackets,
    ];
}

/// The attributes of one block device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockAttr {
    /// `dev`: major:minor.
    Dev,
    /// `size`: the capacity in 512-byte sectors.
    Size,
    /// `ro`.
    Ro,
    /// `removable`.
    Removable,
    /// `stat`: the eleven I/O counters.
    Stat,
    /// `uevent`.
    Uevent,
}

impl BlockAttr {
    /// The attribute file name.
    pub const fn name(self) -> &'static str {
        match self {
            BlockAttr::Dev => "dev",
            BlockAttr::Size => "size",
            BlockAttr::Ro => "ro",
            BlockAttr::Removable => "removable",
            BlockAttr::Stat => "stat",
            BlockAttr::Uevent => "uevent",
        }
    }

    fn from_name(name: &[u8]) -> Option<BlockAttr> {
        Some(match name {
            b"dev" => BlockAttr::Dev,
            b"size" => BlockAttr::Size,
            b"ro" => BlockAttr::Ro,
            b"removable" => BlockAttr::Removable,
            b"stat" => BlockAttr::Stat,
            b"uevent" => BlockAttr::Uevent,
            _ => return None,
        })
    }

    /// The attribute files a block device exposes.
    const ALL: [BlockAttr; 6] = [
        BlockAttr::Dev,
        BlockAttr::Size,
        BlockAttr::Ro,
        BlockAttr::Removable,
        BlockAttr::Stat,
        BlockAttr::Uevent,
    ];
}

/// The attributes of a block device's request queue.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueueAttr {
    /// `logical_block_size`.
    LogicalBlockSize,
    /// `physical_block_size`.
    PhysicalBlockSize,
    /// `rotational`.
    Rotational,
    /// `scheduler`.
    Scheduler,
}

impl QueueAttr {
    /// The attribute file name.
    pub const fn name(self) -> &'static str {
        match self {
            QueueAttr::LogicalBlockSize => "logical_block_size",
            QueueAttr::PhysicalBlockSize => "physical_block_size",
            QueueAttr::Rotational => "rotational",
            QueueAttr::Scheduler => "scheduler",
        }
    }

    fn from_name(name: &[u8]) -> Option<QueueAttr> {
        Some(match name {
            b"logical_block_size" => QueueAttr::LogicalBlockSize,
            b"physical_block_size" => QueueAttr::PhysicalBlockSize,
            b"rotational" => QueueAttr::Rotational,
            b"scheduler" => QueueAttr::Scheduler,
            _ => return None,
        })
    }

    /// The queue attribute files a block device exposes.
    const ALL: [QueueAttr; 4] = [
        QueueAttr::LogicalBlockSize,
        QueueAttr::PhysicalBlockSize,
        QueueAttr::Rotational,
        QueueAttr::Scheduler,
    ];
}

/// The attributes of one misc device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MiscAttr {
    /// `dev`: major:minor.
    Dev,
    /// `uevent`.
    Uevent,
}

impl MiscAttr {
    /// The attribute file name.
    pub const fn name(self) -> &'static str {
        match self {
            MiscAttr::Dev => "dev",
            MiscAttr::Uevent => "uevent",
        }
    }

    fn from_name(name: &[u8]) -> Option<MiscAttr> {
        Some(match name {
            b"dev" => MiscAttr::Dev,
            b"uevent" => MiscAttr::Uevent,
            _ => return None,
        })
    }

    /// The attribute files a misc device exposes.
    const ALL: [MiscAttr; 2] = [MiscAttr::Dev, MiscAttr::Uevent];
}

/// One network interface in the guest device table.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NetDevice {
    /// Interface name (at most 15 bytes).
    pub name: String,
    /// MAC address.
    pub mac: [u8; 6],
    /// Interface MTU.
    pub mtu: u32,
    /// Whether this is the loopback interface (ARPHRD_LOOPBACK, unknown operstate).
    pub loopback: bool,
}

impl NetDevice {
    /// The loopback interface every guest network namespace starts with.
    pub fn loopback() -> Self {
        NetDevice {
            name: "lo".to_string(),
            mac: [0; 6],
            mtu: 65536,
            loopback: true,
        }
    }

    /// A virtio-net NIC with the given name and MAC address.
    pub fn virtio(name: &str, mac: [u8; 6]) -> Self {
        NetDevice {
            name: name.to_string(),
            mac,
            mtu: 1500,
            loopback: false,
        }
    }

    /// The ARPHRD_* hardware type sysfs reports.
    const fn hardware_type(&self) -> u16 {
        if self.loopback { 772 } else { 1 }
    }

    /// The IFF_* flags sysfs reports: IFF_UP|IFF_LOOPBACK or IFF_UP|IFF_BROADCAST|IFF_MULTICAST.
    const fn flags(&self) -> u32 {
        if self.loopback { 0x9 } else { 0x1003 }
    }
}

/// One virtio block device in the guest device table.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BlockDevice {
    /// Device name, such as `vda`.
    pub name: String,
    /// Block major number (254 for virtio-blk).
    pub major: u32,
    /// Block minor number.
    pub minor: u32,
    /// Capacity in bytes.
    pub size_bytes: u64,
    /// Whether the device is read-only.
    pub read_only: bool,
}

impl BlockDevice {
    /// A virtio-blk disk with the given name, minor and capacity.
    ///
    /// virtio-blk devices use block major 254, so the first disk is `vda` at 254:0.
    pub fn virtio(name: &str, minor: u32, size_bytes: u64) -> Self {
        BlockDevice {
            name: name.to_string(),
            major: 254,
            minor,
            size_bytes,
            read_only: false,
        }
    }
}

/// One misc (major 10) device in the guest device table.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MiscDevice {
    /// Device name under /sys/class/misc.
    pub name: String,
    /// Misc minor number.
    pub minor: u32,
}

impl MiscDevice {
    /// A misc device with the given name and minor number.
    pub fn new(name: &str, minor: u32) -> Self {
        MiscDevice {
            name: name.to_string(),
            minor,
        }
    }

    /// The misc major number.
    pub const MAJOR: u32 = 10;
}

/// The guest's device table, the single source of truth for the device-class sysfs trees.
///
/// The default table is [`GuestDevices::user_mode`]: the loopback interface that every network
/// namespace has, and no disks or misc devices. A runner that attaches virtio devices adds them
/// with [`GuestDevices::add_net`], [`GuestDevices::add_block`] and [`GuestDevices::add_misc`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GuestDevices {
    /// Network interfaces, in the order the kernel assigns ifindex values.
    pub net: Vec<NetDevice>,
    /// Block devices.
    pub block: Vec<BlockDevice>,
    /// Misc devices.
    pub misc: Vec<MiscDevice>,
}

impl Default for GuestDevices {
    fn default() -> Self {
        GuestDevices::user_mode()
    }
}

impl GuestDevices {
    /// A guest with no devices at all.
    pub fn empty() -> Self {
        GuestDevices {
            net: Vec::new(),
            block: Vec::new(),
            misc: Vec::new(),
        }
    }

    /// The devices a plain user-mode guest has: loopback only.
    pub fn user_mode() -> Self {
        GuestDevices {
            net: vec![NetDevice::loopback()],
            block: Vec::new(),
            misc: Vec::new(),
        }
    }

    /// Add a network interface; false when the name is invalid or already present.
    pub fn add_net(&mut self, device: NetDevice) -> bool {
        if !valid_device_name(&device.name) || self.net(&device.name).is_some() {
            return false;
        }
        self.net.push(device);
        true
    }

    /// Add a block device; false when the name is invalid, already present or the major:minor
    /// is already taken.
    pub fn add_block(&mut self, device: BlockDevice) -> bool {
        if !valid_device_name(&device.name)
            || self.block(&device.name).is_some()
            || self
                .block
                .iter()
                .any(|other| other.major == device.major && other.minor == device.minor)
        {
            return false;
        }
        self.block.push(device);
        true
    }

    /// Add a misc device; false when the name is invalid, already present or the minor is taken.
    pub fn add_misc(&mut self, device: MiscDevice) -> bool {
        if !valid_device_name(&device.name)
            || self.misc(&device.name).is_some()
            || self.misc.iter().any(|other| other.minor == device.minor)
        {
            return false;
        }
        self.misc.push(device);
        true
    }

    /// The interface named `name`.
    pub fn net(&self, name: &str) -> Option<&NetDevice> {
        self.net.iter().find(|device| device.name == name)
    }

    /// The block device named `name`.
    pub fn block(&self, name: &str) -> Option<&BlockDevice> {
        self.block.iter().find(|device| device.name == name)
    }

    /// The misc device named `name`.
    pub fn misc(&self, name: &str) -> Option<&MiscDevice> {
        self.misc.iter().find(|device| device.name == name)
    }

    /// The ifindex of an interface: its 1-based position, as the kernel assigns them.
    fn ifindex(&self, name: &str) -> Option<u32> {
        self.net
            .iter()
            .position(|device| device.name == name)
            .map(|index| index as u32 + 1)
    }
}

/// Whether a string can name a sysfs device directory.
fn valid_device_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= DEVICE_NAME_MAX
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

/// Parse one device-name path component.
fn device_name(raw: &[u8]) -> Option<String> {
    let name = std::str::from_utf8(raw).ok()?;
    valid_device_name(name).then(|| name.to_string())
}

/// Which class symlink spelling a device target came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeviceView {
    /// `/sys/devices/virtual/...`: the device itself.
    Devices,
    /// `/sys/class/...`: a symlink to the device.
    Class,
    /// `/sys/block/...`: a symlink to the block device.
    Block,
}

/// Which device class a target belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeviceClass {
    /// `class/net`.
    Net,
    /// `class/block` (and `/sys/block`).
    Block,
    /// `class/misc`.
    Misc,
}

impl DeviceClass {
    /// The name of the class directory.
    const fn name(self) -> &'static str {
        match self {
            DeviceClass::Net => "net",
            DeviceClass::Block => "block",
            DeviceClass::Misc => "misc",
        }
    }
}

/// One device directory reached through one of its spellings.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeviceRef {
    /// Device class.
    pub class: DeviceClass,
    /// Device name.
    pub name: String,
    /// Which spelling this path used.
    pub view: DeviceView,
}

impl DeviceRef {
    /// Whether this path is a class (or /sys/block) symlink rather than the device directory.
    pub fn is_link(&self) -> bool {
        self.view != DeviceView::Devices
    }

    /// The kernel-relative target of the symlink, when this is one.
    fn link_target(&self) -> Option<String> {
        match (self.class, self.view) {
            (DeviceClass::Block, DeviceView::Block) => {
                Some(format!("../devices/virtual/block/{}", self.name))
            }
            (class, DeviceView::Class) => Some(format!(
                "../../devices/virtual/{}/{}",
                class.name(),
                self.name
            )),
            _ => None,
        }
    }

    /// The guest path this target was reached as.
    fn path(&self) -> String {
        match (self.class, self.view) {
            (class, DeviceView::Devices) => {
                format!("/sys/devices/virtual/{}/{}", class.name(), self.name)
            }
            (DeviceClass::Block, DeviceView::Block) => format!("/sys/block/{}", self.name),
            (class, _) => format!("/sys/class/{}/{}", class.name(), self.name),
        }
    }
}

/// What a guest path under `/sys` names.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SysTarget {
    /// `/sys`.
    SysDir,
    /// `/sys/devices`.
    DevicesDir,
    /// `/sys/devices/system`.
    SystemDir,
    /// `/sys/devices/system/cpu`.
    CpuDir,
    /// `/sys/devices/system/cpu/cpu0`.
    Cpu0Dir,
    /// `cpu0/topology`.
    TopologyDir,
    /// `cpu0/regs`.
    RegsDir,
    /// `cpu0/regs/identification`.
    IdentificationDir,
    /// `/sys/class`.
    ClassDir,
    /// `/sys/class/net`.
    ClassNetDir,
    /// `/sys/class/block`.
    ClassBlockDir,
    /// `/sys/class/misc`.
    ClassMiscDir,
    /// `/sys/block`.
    BlockDir,
    /// `/sys/devices/virtual`.
    VirtualDir,
    /// `/sys/devices/virtual/net`.
    VirtualNetDir,
    /// `/sys/devices/virtual/block`.
    VirtualBlockDir,
    /// `/sys/devices/virtual/misc`.
    VirtualMiscDir,
    /// One generated attribute file of the CPU tree.
    File(SysFileKind),
    /// One network interface directory.
    NetDev(DeviceRef),
    /// One network interface attribute.
    NetAttr(DeviceRef, NetAttr),
    /// The `statistics` directory of one interface.
    NetStatisticsDir(DeviceRef),
    /// One interface statistics file.
    NetStat(DeviceRef, NetStat),
    /// One block device directory.
    BlockDev(DeviceRef),
    /// One block device attribute.
    BlockAttr(DeviceRef, BlockAttr),
    /// The `queue` directory of one block device.
    BlockQueueDir(DeviceRef),
    /// One queue attribute.
    BlockQueueAttr(DeviceRef, QueueAttr),
    /// One misc device directory.
    MiscDev(DeviceRef),
    /// One misc device attribute.
    MiscAttr(DeviceRef, MiscAttr),
    /// A `/sys` path the emulator deliberately does not provide.
    Missing,
}

impl SysTarget {
    /// Whether this target is a directory.
    pub fn is_dir(&self) -> bool {
        matches!(
            self,
            SysTarget::SysDir
                | SysTarget::DevicesDir
                | SysTarget::SystemDir
                | SysTarget::CpuDir
                | SysTarget::Cpu0Dir
                | SysTarget::TopologyDir
                | SysTarget::RegsDir
                | SysTarget::IdentificationDir
                | SysTarget::ClassDir
                | SysTarget::ClassNetDir
                | SysTarget::ClassBlockDir
                | SysTarget::ClassMiscDir
                | SysTarget::BlockDir
                | SysTarget::VirtualDir
                | SysTarget::VirtualNetDir
                | SysTarget::VirtualBlockDir
                | SysTarget::VirtualMiscDir
                | SysTarget::NetDev(_)
                | SysTarget::NetStatisticsDir(_)
                | SysTarget::BlockDev(_)
                | SysTarget::BlockQueueDir(_)
                | SysTarget::MiscDev(_)
        )
    }

    /// Whether this target is a class symlink.
    pub fn is_link(&self) -> bool {
        match self {
            SysTarget::NetDev(device)
            | SysTarget::BlockDev(device)
            | SysTarget::MiscDev(device) => device.is_link(),
            _ => false,
        }
    }

    /// The fixed inode number of a built-in directory.
    fn dir_ino(&self) -> u64 {
        match self {
            SysTarget::SysDir => 31,
            SysTarget::DevicesDir => 32,
            SysTarget::SystemDir => 33,
            SysTarget::CpuDir => 34,
            SysTarget::Cpu0Dir => 35,
            SysTarget::TopologyDir => 36,
            SysTarget::RegsDir => 37,
            SysTarget::IdentificationDir => 38,
            SysTarget::ClassDir => 39,
            SysTarget::ClassNetDir => 52,
            SysTarget::ClassBlockDir => 53,
            SysTarget::ClassMiscDir => 54,
            SysTarget::BlockDir => 55,
            SysTarget::VirtualDir => 56,
            SysTarget::VirtualNetDir => 57,
            SysTarget::VirtualBlockDir => 58,
            SysTarget::VirtualMiscDir => 59,
            _ => 0,
        }
    }

    /// The guest path this target was classified from.
    fn path(&self) -> Option<String> {
        Some(match self {
            SysTarget::SysDir => "/sys".to_string(),
            SysTarget::DevicesDir => "/sys/devices".to_string(),
            SysTarget::SystemDir => "/sys/devices/system".to_string(),
            SysTarget::CpuDir => "/sys/devices/system/cpu".to_string(),
            SysTarget::Cpu0Dir => "/sys/devices/system/cpu/cpu0".to_string(),
            SysTarget::TopologyDir => "/sys/devices/system/cpu/cpu0/topology".to_string(),
            SysTarget::RegsDir => "/sys/devices/system/cpu/cpu0/regs".to_string(),
            SysTarget::IdentificationDir => {
                "/sys/devices/system/cpu/cpu0/regs/identification".to_string()
            }
            SysTarget::ClassDir => "/sys/class".to_string(),
            SysTarget::ClassNetDir => "/sys/class/net".to_string(),
            SysTarget::ClassBlockDir => "/sys/class/block".to_string(),
            SysTarget::ClassMiscDir => "/sys/class/misc".to_string(),
            SysTarget::BlockDir => "/sys/block".to_string(),
            SysTarget::VirtualDir => "/sys/devices/virtual".to_string(),
            SysTarget::VirtualNetDir => "/sys/devices/virtual/net".to_string(),
            SysTarget::VirtualBlockDir => "/sys/devices/virtual/block".to_string(),
            SysTarget::VirtualMiscDir => "/sys/devices/virtual/misc".to_string(),
            SysTarget::NetDev(device) => device.path(),
            SysTarget::NetAttr(device, attr) => format!("{}/{}", device.path(), attr.name()),
            SysTarget::NetStatisticsDir(device) => format!("{}/statistics", device.path()),
            SysTarget::NetStat(device, stat) => {
                format!("{}/statistics/{}", device.path(), stat.name())
            }
            SysTarget::BlockDev(device) => device.path(),
            SysTarget::BlockAttr(device, attr) => format!("{}/{}", device.path(), attr.name()),
            SysTarget::BlockQueueDir(device) => format!("{}/queue", device.path()),
            SysTarget::BlockQueueAttr(device, attr) => {
                format!("{}/queue/{}", device.path(), attr.name())
            }
            SysTarget::MiscDev(device) => device.path(),
            SysTarget::MiscAttr(device, attr) => format!("{}/{}", device.path(), attr.name()),
            SysTarget::File(_) | SysTarget::Missing => return None,
        })
    }

    /// A stable inode number for a device or attribute, derived from its canonical path.
    fn dev_ino(&self) -> Option<u64> {
        let path = self.path()?;
        // FNV-1a, with the high bit set so dynamic inodes never collide with the small fixed
        // inode numbers above.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in path.bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Some(0x8000_0000_0000_0000 | (hash & 0x7fff_ffff_ffff_ffff))
    }
}

fn net_dev(raw: &[u8], view: DeviceView) -> SysTarget {
    match device_name(raw) {
        Some(name) => SysTarget::NetDev(DeviceRef {
            class: DeviceClass::Net,
            name,
            view,
        }),
        None => SysTarget::Missing,
    }
}

fn block_dev(raw: &[u8], view: DeviceView) -> SysTarget {
    match device_name(raw) {
        Some(name) => SysTarget::BlockDev(DeviceRef {
            class: DeviceClass::Block,
            name,
            view,
        }),
        None => SysTarget::Missing,
    }
}

fn misc_dev(raw: &[u8], view: DeviceView) -> SysTarget {
    match device_name(raw) {
        Some(name) => SysTarget::MiscDev(DeviceRef {
            class: DeviceClass::Misc,
            name,
            view,
        }),
        None => SysTarget::Missing,
    }
}

fn net_attr(raw_name: &[u8], raw_attr: &[u8], view: DeviceView) -> SysTarget {
    let (Some(name), Some(attr)) = (device_name(raw_name), NetAttr::from_name(raw_attr)) else {
        return SysTarget::Missing;
    };
    SysTarget::NetAttr(
        DeviceRef {
            class: DeviceClass::Net,
            name,
            view,
        },
        attr,
    )
}

fn net_stat(raw_name: &[u8], raw_stat: &[u8], view: DeviceView) -> SysTarget {
    let (Some(name), Some(stat)) = (device_name(raw_name), NetStat::from_name(raw_stat)) else {
        return SysTarget::Missing;
    };
    SysTarget::NetStat(
        DeviceRef {
            class: DeviceClass::Net,
            name,
            view,
        },
        stat,
    )
}

fn block_attr(raw_name: &[u8], raw_attr: &[u8], view: DeviceView) -> SysTarget {
    let (Some(name), Some(attr)) = (device_name(raw_name), BlockAttr::from_name(raw_attr)) else {
        return SysTarget::Missing;
    };
    SysTarget::BlockAttr(
        DeviceRef {
            class: DeviceClass::Block,
            name,
            view,
        },
        attr,
    )
}

fn queue_attr(raw_name: &[u8], raw_attr: &[u8], view: DeviceView) -> SysTarget {
    let (Some(name), Some(attr)) = (device_name(raw_name), QueueAttr::from_name(raw_attr)) else {
        return SysTarget::Missing;
    };
    SysTarget::BlockQueueAttr(
        DeviceRef {
            class: DeviceClass::Block,
            name,
            view,
        },
        attr,
    )
}

fn misc_attr(raw_name: &[u8], raw_attr: &[u8], view: DeviceView) -> SysTarget {
    let (Some(name), Some(attr)) = (device_name(raw_name), MiscAttr::from_name(raw_attr)) else {
        return SysTarget::Missing;
    };
    SysTarget::MiscAttr(
        DeviceRef {
            class: DeviceClass::Misc,
            name,
            view,
        },
        attr,
    )
}

fn statistics_dir(raw_name: &[u8], view: DeviceView) -> SysTarget {
    match device_name(raw_name) {
        Some(name) => SysTarget::NetStatisticsDir(DeviceRef {
            class: DeviceClass::Net,
            name,
            view,
        }),
        None => SysTarget::Missing,
    }
}

fn queue_dir(raw_name: &[u8], view: DeviceView) -> SysTarget {
    match device_name(raw_name) {
        Some(name) => SysTarget::BlockQueueDir(DeviceRef {
            class: DeviceClass::Block,
            name,
            view,
        }),
        None => SysTarget::Missing,
    }
}

/// Recognise a guest path under `/sys`.
///
/// Returns None when the path is not under `/sys` at all (the caller then uses the ordinary host
/// path), and Some([`SysTarget::Missing`]) for a `/sys` path this emulator does not implement, so
/// the host's own sysfs can never leak into the guest. Device names are recognised structurally;
/// whether the named device exists is answered by [`exists`] against the guest device table.
pub fn classify(path: &[u8]) -> Option<SysTarget> {
    if !path.starts_with(b"/sys") {
        return None;
    }
    let mut end = path.len();
    while end > 4 && path[end - 1] == b'/' {
        end -= 1;
    }
    let rest = &path[4..end];
    if rest.is_empty() {
        return Some(SysTarget::SysDir);
    }
    if !rest.starts_with(b"/") {
        return None;
    }
    let parts: Vec<&[u8]> = rest[1..].split(|&byte| byte == b'/').collect();
    Some(match parts.as_slice() {
        [b"devices"] => SysTarget::DevicesDir,
        [b"devices", b"system"] => SysTarget::SystemDir,
        [b"devices", b"system", b"cpu"] => SysTarget::CpuDir,
        [b"devices", b"system", b"cpu", b"online"] => SysTarget::File(SysFileKind::CpuOnline),
        [b"devices", b"system", b"cpu", b"possible"] => SysTarget::File(SysFileKind::CpuPossible),
        [b"devices", b"system", b"cpu", b"present"] => SysTarget::File(SysFileKind::CpuPresent),
        [b"devices", b"system", b"cpu", b"offline"] => SysTarget::File(SysFileKind::CpuOffline),
        [b"devices", b"system", b"cpu", b"cpu0"] => SysTarget::Cpu0Dir,
        [b"devices", b"system", b"cpu", b"cpu0", b"topology"] => SysTarget::TopologyDir,
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"topology",
            b"core_id",
        ] => SysTarget::File(SysFileKind::CoreId),
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"topology",
            b"physical_package_id",
        ] => SysTarget::File(SysFileKind::PhysicalPackageId),
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"topology",
            b"core_siblings",
        ] => SysTarget::File(SysFileKind::CoreSiblings),
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"topology",
            b"core_siblings_list",
        ] => SysTarget::File(SysFileKind::CoreSiblingsList),
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"topology",
            b"thread_siblings",
        ] => SysTarget::File(SysFileKind::ThreadSiblings),
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"topology",
            b"thread_siblings_list",
        ] => SysTarget::File(SysFileKind::ThreadSiblingsList),
        [b"devices", b"system", b"cpu", b"cpu0", b"regs"] => SysTarget::RegsDir,
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"regs",
            b"identification",
        ] => SysTarget::IdentificationDir,
        [
            b"devices",
            b"system",
            b"cpu",
            b"cpu0",
            b"regs",
            b"identification",
            b"midr_el1",
        ] => SysTarget::File(SysFileKind::MidrEl1),
        [b"devices", b"virtual"] => SysTarget::VirtualDir,
        [b"devices", b"virtual", b"net"] => SysTarget::VirtualNetDir,
        [b"devices", b"virtual", b"net", name] => net_dev(name, DeviceView::Devices),
        [b"devices", b"virtual", b"net", name, b"statistics"] => {
            statistics_dir(name, DeviceView::Devices)
        }
        [b"devices", b"virtual", b"net", name, b"statistics", stat] => {
            net_stat(name, stat, DeviceView::Devices)
        }
        [b"devices", b"virtual", b"net", name, attr] => net_attr(name, attr, DeviceView::Devices),
        [b"devices", b"virtual", b"block"] => SysTarget::VirtualBlockDir,
        [b"devices", b"virtual", b"block", name] => block_dev(name, DeviceView::Devices),
        [b"devices", b"virtual", b"block", name, b"queue"] => queue_dir(name, DeviceView::Devices),
        [b"devices", b"virtual", b"block", name, b"queue", attr] => {
            queue_attr(name, attr, DeviceView::Devices)
        }
        [b"devices", b"virtual", b"block", name, attr] => {
            block_attr(name, attr, DeviceView::Devices)
        }
        [b"devices", b"virtual", b"misc"] => SysTarget::VirtualMiscDir,
        [b"devices", b"virtual", b"misc", name] => misc_dev(name, DeviceView::Devices),
        [b"devices", b"virtual", b"misc", name, attr] => misc_attr(name, attr, DeviceView::Devices),
        [b"class"] => SysTarget::ClassDir,
        [b"class", b"net"] => SysTarget::ClassNetDir,
        [b"class", b"net", name] => net_dev(name, DeviceView::Class),
        [b"class", b"net", name, b"statistics"] => statistics_dir(name, DeviceView::Class),
        [b"class", b"net", name, b"statistics", stat] => net_stat(name, stat, DeviceView::Class),
        [b"class", b"net", name, attr] => net_attr(name, attr, DeviceView::Class),
        [b"class", b"block"] => SysTarget::ClassBlockDir,
        [b"class", b"block", name] => block_dev(name, DeviceView::Class),
        [b"class", b"block", name, b"queue"] => queue_dir(name, DeviceView::Class),
        [b"class", b"block", name, b"queue", attr] => queue_attr(name, attr, DeviceView::Class),
        [b"class", b"block", name, attr] => block_attr(name, attr, DeviceView::Class),
        [b"class", b"misc"] => SysTarget::ClassMiscDir,
        [b"class", b"misc", name] => misc_dev(name, DeviceView::Class),
        [b"class", b"misc", name, attr] => misc_attr(name, attr, DeviceView::Class),
        [b"block"] => SysTarget::BlockDir,
        [b"block", name] => block_dev(name, DeviceView::Block),
        [b"block", name, b"queue"] => queue_dir(name, DeviceView::Block),
        [b"block", name, b"queue", attr] => queue_attr(name, attr, DeviceView::Block),
        [b"block", name, attr] => block_attr(name, attr, DeviceView::Block),
        _ => SysTarget::Missing,
    })
}

/// Whether a target exists in the guest device table.
pub fn exists(target: &SysTarget, devices: &GuestDevices) -> bool {
    match target {
        SysTarget::Missing => false,
        SysTarget::NetDev(device) => devices.net(&device.name).is_some(),
        SysTarget::NetAttr(device, _)
        | SysTarget::NetStatisticsDir(device)
        | SysTarget::NetStat(device, _) => devices.net(&device.name).is_some(),
        SysTarget::BlockDev(device) => devices.block(&device.name).is_some(),
        SysTarget::BlockAttr(device, _)
        | SysTarget::BlockQueueDir(device)
        | SysTarget::BlockQueueAttr(device, _) => devices.block(&device.name).is_some(),
        SysTarget::MiscDev(device) => devices.misc(&device.name).is_some(),
        SysTarget::MiscAttr(device, _) => devices.misc(&device.name).is_some(),
        // A virtual class directory only exists when it has at least one device, which is what
        // the kernel does for /sys/devices/virtual/block and /sys/devices/virtual/misc.
        SysTarget::VirtualBlockDir => !devices.block.is_empty(),
        SysTarget::VirtualMiscDir => !devices.misc.is_empty(),
        SysTarget::VirtualNetDir => true,
        SysTarget::SysDir
        | SysTarget::DevicesDir
        | SysTarget::SystemDir
        | SysTarget::CpuDir
        | SysTarget::Cpu0Dir
        | SysTarget::TopologyDir
        | SysTarget::RegsDir
        | SysTarget::IdentificationDir
        | SysTarget::ClassDir
        | SysTarget::ClassNetDir
        | SysTarget::ClassBlockDir
        | SysTarget::ClassMiscDir
        | SysTarget::BlockDir
        | SysTarget::VirtualDir
        | SysTarget::File(_) => true,
    }
}

/// The bytes of a generated sysfs file.
pub fn content(target: &SysTarget, devices: &GuestDevices) -> Option<Vec<u8>> {
    if !exists(target, devices) {
        return None;
    }
    Some(match target {
        SysTarget::File(kind) => kind.content(),
        SysTarget::NetAttr(device, attr) => {
            let net = devices.net(&device.name)?;
            net_attr_content(devices, net, *attr)
        }
        SysTarget::NetStat(_, _) => b"0\n".to_vec(),
        SysTarget::BlockAttr(device, attr) => {
            let block = devices.block(&device.name)?;
            block_attr_content(block, *attr)
        }
        SysTarget::BlockQueueAttr(_, attr) => queue_attr_content(*attr),
        SysTarget::MiscAttr(device, attr) => {
            let misc = devices.misc(&device.name)?;
            misc_attr_content(misc, *attr)
        }
        _ => return None,
    })
}

fn net_attr_content(devices: &GuestDevices, net: &NetDevice, attr: NetAttr) -> Vec<u8> {
    match attr {
        NetAttr::Address => format!(
            "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}\n",
            net.mac[0], net.mac[1], net.mac[2], net.mac[3], net.mac[4], net.mac[5]
        )
        .into_bytes(),
        NetAttr::AddrLen => b"6\n".to_vec(),
        NetAttr::Type => format!("{}\n", net.hardware_type()).into_bytes(),
        NetAttr::Flags => format!("0x{:x}\n", net.flags()).into_bytes(),
        NetAttr::Mtu => format!("{}\n", net.mtu).into_bytes(),
        NetAttr::Ifindex => {
            let index = devices.ifindex(&net.name).unwrap_or(1);
            format!("{index}\n").into_bytes()
        }
        NetAttr::Iflink => {
            let index = devices.ifindex(&net.name).unwrap_or(1);
            format!("{index}\n").into_bytes()
        }
        NetAttr::DevId => b"0x0\n".to_vec(),
        NetAttr::Operstate => {
            if net.loopback {
                b"unknown\n".to_vec()
            } else {
                b"up\n".to_vec()
            }
        }
        NetAttr::Carrier => b"1\n".to_vec(),
        NetAttr::Uevent => format!(
            "INTERFACE={}\nIFINDEX={}\n",
            net.name,
            devices.ifindex(&net.name).unwrap_or(1)
        )
        .into_bytes(),
    }
}

fn block_attr_content(block: &BlockDevice, attr: BlockAttr) -> Vec<u8> {
    match attr {
        BlockAttr::Dev => format!("{}:{}\n", block.major, block.minor).into_bytes(),
        // The kernel's size attribute counts 512-byte sectors.
        BlockAttr::Size => format!("{}\n", block.size_bytes / 512).into_bytes(),
        BlockAttr::Ro => format!("{}\n", u8::from(block.read_only)).into_bytes(),
        // Every device in this table is a fixed virtio disk, never removable media.
        BlockAttr::Removable => b"0\n".to_vec(),
        BlockAttr::Stat => b"0 0 0 0 0 0 0 0 0 0 0\n".to_vec(),
        BlockAttr::Uevent => format!(
            "MAJOR={}\nMINOR={}\nDEVNAME={}\nDEVTYPE=disk\n",
            block.major, block.minor, block.name
        )
        .into_bytes(),
    }
}

fn queue_attr_content(attr: QueueAttr) -> Vec<u8> {
    match attr {
        QueueAttr::LogicalBlockSize | QueueAttr::PhysicalBlockSize => b"512\n".to_vec(),
        // virtio-blk advertises no rotational flag, so the kernel keeps the conservative
        // "rotational" default for it.
        QueueAttr::Rotational => b"1\n".to_vec(),
        QueueAttr::Scheduler => b"none\n".to_vec(),
    }
}

fn misc_attr_content(misc: &MiscDevice, attr: MiscAttr) -> Vec<u8> {
    match attr {
        MiscAttr::Dev => format!("{}:{}\n", MiscDevice::MAJOR, misc.minor).into_bytes(),
        MiscAttr::Uevent => format!(
            "MAJOR={}\nMINOR={}\nDEVNAME=misc/{}\n",
            MiscDevice::MAJOR,
            misc.minor,
            misc.name
        )
        .into_bytes(),
    }
}

/// Directory entries of a sysfs target, including "." and "..".
pub fn entries(target: &SysTarget, devices: &GuestDevices) -> Option<Vec<DirEntry>> {
    if !exists(target, devices) {
        return None;
    }
    let names: Vec<DirEntry> = match target {
        SysTarget::SysDir => vec![
            DirEntry::dir("block"),
            DirEntry::dir("class"),
            DirEntry::dir("devices"),
        ],
        SysTarget::DevicesDir => vec![DirEntry::dir("system"), DirEntry::dir("virtual")],
        SysTarget::SystemDir => vec![DirEntry::dir("cpu")],
        SysTarget::CpuDir => vec![
            DirEntry::file("online"),
            DirEntry::file("possible"),
            DirEntry::file("present"),
            DirEntry::file("offline"),
            DirEntry::dir("cpu0"),
        ],
        SysTarget::Cpu0Dir => vec![DirEntry::dir("topology"), DirEntry::dir("regs")],
        SysTarget::TopologyDir => vec![
            DirEntry::file("core_id"),
            DirEntry::file("physical_package_id"),
            DirEntry::file("core_siblings"),
            DirEntry::file("core_siblings_list"),
            DirEntry::file("thread_siblings"),
            DirEntry::file("thread_siblings_list"),
        ],
        SysTarget::RegsDir => vec![DirEntry::dir("identification")],
        SysTarget::IdentificationDir => vec![DirEntry::file("midr_el1")],
        SysTarget::ClassDir => vec![
            DirEntry::dir("block"),
            DirEntry::dir("misc"),
            DirEntry::dir("net"),
        ],
        SysTarget::ClassNetDir => devices
            .net
            .iter()
            .map(|device| DirEntry::link(&device.name))
            .collect(),
        SysTarget::ClassBlockDir | SysTarget::BlockDir => devices
            .block
            .iter()
            .map(|device| DirEntry::link(&device.name))
            .collect(),
        SysTarget::ClassMiscDir => devices
            .misc
            .iter()
            .map(|device| DirEntry::link(&device.name))
            .collect(),
        SysTarget::VirtualDir => {
            let mut names = vec![DirEntry::dir("net")];
            if !devices.block.is_empty() {
                names.push(DirEntry::dir("block"));
            }
            if !devices.misc.is_empty() {
                names.push(DirEntry::dir("misc"));
            }
            names
        }
        SysTarget::VirtualNetDir => devices
            .net
            .iter()
            .map(|device| DirEntry::dir(&device.name))
            .collect(),
        SysTarget::VirtualBlockDir => devices
            .block
            .iter()
            .map(|device| DirEntry::dir(&device.name))
            .collect(),
        SysTarget::VirtualMiscDir => devices
            .misc
            .iter()
            .map(|device| DirEntry::dir(&device.name))
            .collect(),
        SysTarget::NetDev(_) => NetAttr::ALL
            .iter()
            .map(|attr| DirEntry::file(attr.name()))
            .chain(std::iter::once(DirEntry::dir("statistics")))
            .collect(),
        SysTarget::NetStatisticsDir(_) => NetStat::ALL
            .iter()
            .map(|stat| DirEntry::file(stat.name()))
            .collect(),
        SysTarget::BlockDev(_) => BlockAttr::ALL
            .iter()
            .map(|attr| DirEntry::file(attr.name()))
            .chain(std::iter::once(DirEntry::dir("queue")))
            .collect(),
        SysTarget::BlockQueueDir(_) => QueueAttr::ALL
            .iter()
            .map(|attr| DirEntry::file(attr.name()))
            .collect(),
        SysTarget::MiscDev(_) => MiscAttr::ALL
            .iter()
            .map(|attr| DirEntry::file(attr.name()))
            .collect(),
        _ => return None,
    };
    let mut out = Vec::with_capacity(names.len() + 2);
    out.push(DirEntry::dir("."));
    out.push(DirEntry::dir(".."));
    out.extend(names);
    Some(out)
}

/// The kernel-relative target of a class symlink, when the path names one.
pub fn readlink(target: &SysTarget, devices: &GuestDevices) -> Option<Vec<u8>> {
    if !exists(target, devices) {
        return None;
    }
    match target {
        SysTarget::NetDev(device) | SysTarget::BlockDev(device) | SysTarget::MiscDev(device) => {
            device.link_target().map(String::into_bytes)
        }
        _ => None,
    }
}

/// The statx a sysfs target reports.
///
/// A class entry is a symlink: with `follow` false it stats as S_IFLNK, otherwise as the device
/// directory it points at. Attribute files are 0444 regular files of size 4096, directories are
/// 0555, exactly as kernfs reports them.
pub fn statx(
    target: &SysTarget,
    devices: &GuestDevices,
    follow: bool,
    uid: u32,
    gid: u32,
) -> Option<host::Statx> {
    if !exists(target, devices) {
        return None;
    }
    if target.is_link() && !follow {
        let link = readlink(target, devices)?;
        let mut stx = procfs::synthetic_statx(S_IFLNK | 0o777, 1, ino_of(target), uid, gid);
        stx.size = link.len() as u64;
        return Some(stx);
    }
    if target.is_dir() {
        return Some(procfs::synthetic_statx(
            S_IFDIR | 0o555,
            2,
            ino_of(target),
            uid,
            gid,
        ));
    }
    let mut stx = procfs::synthetic_statx(S_IFREG | 0o444, 1, ino_of(target), uid, gid);
    stx.size = ATTR_SIZE;
    Some(stx)
}

/// The inode number of a target: fixed for the built-in tree, path-derived for devices.
fn ino_of(target: &SysTarget) -> u64 {
    match target {
        SysTarget::File(kind) => kind.ino(),
        SysTarget::Missing => 0,
        SysTarget::NetDev(_)
        | SysTarget::NetAttr(_, _)
        | SysTarget::NetStatisticsDir(_)
        | SysTarget::NetStat(_, _)
        | SysTarget::BlockDev(_)
        | SysTarget::BlockAttr(_, _)
        | SysTarget::BlockQueueDir(_)
        | SysTarget::BlockQueueAttr(_, _)
        | SysTarget::MiscDev(_)
        | SysTarget::MiscAttr(_, _) => target.dev_ino().unwrap_or(0),
        dir => dir.dir_ino(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::{DT_DIR, DT_LNK};

    fn names(target: &SysTarget, devices: &GuestDevices) -> Vec<String> {
        entries(target, devices)
            .unwrap()
            .into_iter()
            .filter(|entry| entry.name.as_slice() != b"." && entry.name.as_slice() != b"..")
            .map(|entry| String::from_utf8(entry.name).unwrap())
            .collect()
    }

    fn read(path: &[u8], devices: &GuestDevices) -> String {
        let target = classify(path).unwrap();
        String::from_utf8(content(&target, devices).unwrap()).unwrap()
    }

    #[test]
    fn the_cpu_tree_is_classified_and_nothing_else_leaks() {
        assert_eq!(classify(b"/sys"), Some(SysTarget::SysDir));
        assert_eq!(classify(b"/sys/"), Some(SysTarget::SysDir));
        assert_eq!(
            classify(b"/sys/devices/system/cpu"),
            Some(SysTarget::CpuDir)
        );
        assert_eq!(
            classify(b"/sys/devices/system/cpu/"),
            Some(SysTarget::CpuDir)
        );
        assert_eq!(
            classify(b"/sys/devices/system/cpu/online"),
            Some(SysTarget::File(SysFileKind::CpuOnline))
        );
        assert_eq!(
            classify(b"/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"),
            Some(SysTarget::File(SysFileKind::MidrEl1))
        );
        // A path outside /sys is not this filesystem's business.
        assert_eq!(classify(b"/proc/cpuinfo"), None);
        assert_eq!(classify(b"/sysfoo"), None);
        // Everything else under /sys is deliberately absent.
        assert_eq!(
            classify(b"/sys/devices/system/cpu/cpu1"),
            Some(SysTarget::Missing)
        );
        assert_eq!(
            classify(b"/sys/devices/system/node"),
            Some(SysTarget::Missing)
        );
        assert_eq!(classify(b"/sys/class/tty"), Some(SysTarget::Missing));
        assert_eq!(classify(b"/sys/kernel/debug"), Some(SysTarget::Missing));
    }

    #[test]
    fn one_cpu_is_reported_in_the_kernels_spelling() {
        let devices = GuestDevices::user_mode();
        assert_eq!(read(b"/sys/devices/system/cpu/online", &devices), "0\n");
        assert_eq!(read(b"/sys/devices/system/cpu/possible", &devices), "0\n");
        assert_eq!(read(b"/sys/devices/system/cpu/present", &devices), "0\n");
        assert_eq!(read(b"/sys/devices/system/cpu/offline", &devices), "\n");
        assert_eq!(
            read(b"/sys/devices/system/cpu/cpu0/topology/core_id", &devices),
            "0\n"
        );
        assert_eq!(
            read(
                b"/sys/devices/system/cpu/cpu0/topology/physical_package_id",
                &devices
            ),
            "0\n"
        );
        assert_eq!(
            read(
                b"/sys/devices/system/cpu/cpu0/topology/core_siblings",
                &devices
            ),
            "1\n"
        );
        assert_eq!(
            read(
                b"/sys/devices/system/cpu/cpu0/topology/thread_siblings_list",
                &devices
            ),
            "0\n"
        );
        assert_eq!(
            read(
                b"/sys/devices/system/cpu/cpu0/regs/identification/midr_el1",
                &devices
            ),
            "0x410fd0c0\n"
        );
    }

    #[test]
    fn a_user_mode_guest_has_loopback_and_no_disks() {
        let devices = GuestDevices::user_mode();
        assert_eq!(names(&SysTarget::ClassNetDir, &devices), vec!["lo"]);
        assert!(names(&SysTarget::ClassBlockDir, &devices).is_empty());
        assert!(names(&SysTarget::ClassMiscDir, &devices).is_empty());
        assert!(names(&SysTarget::BlockDir, &devices).is_empty());
        assert_eq!(
            names(&SysTarget::VirtualDir, &devices),
            vec!["net"],
            "virtual/block and virtual/misc only exist when they have devices"
        );
        assert_eq!(names(&SysTarget::VirtualNetDir, &devices), vec!["lo"]);
        assert_eq!(
            read(b"/sys/class/net/lo/address", &devices),
            "00:00:00:00:00:00\n"
        );
        assert_eq!(read(b"/sys/class/net/lo/type", &devices), "772\n");
        assert_eq!(read(b"/sys/class/net/lo/mtu", &devices), "65536\n");
        assert_eq!(read(b"/sys/class/net/lo/ifindex", &devices), "1\n");
        assert_eq!(read(b"/sys/class/net/lo/flags", &devices), "0x9\n");
        assert_eq!(read(b"/sys/class/net/lo/operstate", &devices), "unknown\n");
        assert_eq!(
            read(b"/sys/class/net/lo/uevent", &devices),
            "INTERFACE=lo\nIFINDEX=1\n"
        );
        // A device the table does not contain is ENOENT, not a host fallback.
        let missing = classify(b"/sys/class/net/eth0").unwrap();
        assert!(!exists(&missing, &devices));
        assert!(content(&missing, &devices).is_none());
        assert!(statx(&missing, &devices, true, 0, 0).is_none());
    }

    #[test]
    fn the_device_table_backs_every_class_tree() {
        let mut devices = GuestDevices::user_mode();
        assert!(devices.add_net(NetDevice::virtio("eth0", [0x52, 0x54, 0, 0x12, 0x34, 0x56])));
        assert!(devices.add_block(BlockDevice::virtio("vda", 0, 64 * 1024 * 1024)));
        assert!(devices.add_misc(MiscDevice::new("hwrng", 183)));
        // Duplicate or invalid entries are refused.
        assert!(!devices.add_net(NetDevice::virtio("eth0", [0; 6])));
        assert!(!devices.add_net(NetDevice::virtio("this-name-is-way-too-long", [0; 6])));
        assert!(!devices.add_block(BlockDevice::virtio("vdb", 0, 4096)));

        assert_eq!(names(&SysTarget::ClassNetDir, &devices), vec!["lo", "eth0"]);
        assert_eq!(names(&SysTarget::BlockDir, &devices), vec!["vda"]);
        assert_eq!(names(&SysTarget::ClassMiscDir, &devices), vec!["hwrng"]);
        assert_eq!(
            names(&SysTarget::VirtualDir, &devices),
            vec!["net", "block", "misc"]
        );
        assert_eq!(
            read(b"/sys/class/net/eth0/address", &devices),
            "52:54:00:12:34:56\n"
        );
        assert_eq!(read(b"/sys/class/net/eth0/type", &devices), "1\n");
        assert_eq!(read(b"/sys/class/net/eth0/mtu", &devices), "1500\n");
        assert_eq!(read(b"/sys/class/net/eth0/ifindex", &devices), "2\n");
        assert_eq!(read(b"/sys/class/net/eth0/flags", &devices), "0x1003\n");
        assert_eq!(read(b"/sys/class/net/eth0/carrier", &devices), "1\n");
        assert_eq!(read(b"/sys/class/net/eth0/operstate", &devices), "up\n");
        assert_eq!(read(b"/sys/block/vda/dev", &devices), "254:0\n");
        assert_eq!(read(b"/sys/block/vda/size", &devices), "131072\n");
        assert_eq!(read(b"/sys/block/vda/ro", &devices), "0\n");
        assert_eq!(read(b"/sys/block/vda/removable", &devices), "0\n");
        assert_eq!(
            read(b"/sys/block/vda/stat", &devices),
            "0 0 0 0 0 0 0 0 0 0 0\n"
        );
        assert_eq!(
            read(b"/sys/block/vda/queue/logical_block_size", &devices),
            "512\n"
        );
        assert_eq!(read(b"/sys/block/vda/queue/rotational", &devices), "1\n");
        assert_eq!(
            read(b"/sys/block/vda/uevent", &devices),
            "MAJOR=254\nMINOR=0\nDEVNAME=vda\nDEVTYPE=disk\n"
        );
        assert_eq!(read(b"/sys/class/misc/hwrng/dev", &devices), "10:183\n");
        assert_eq!(
            read(b"/sys/class/misc/hwrng/uevent", &devices),
            "MAJOR=10\nMINOR=183\nDEVNAME=misc/hwrng\n"
        );
    }

    #[test]
    fn class_entries_are_symlinks_to_the_device_directories() {
        let devices = GuestDevices::user_mode();
        let link = classify(b"/sys/class/net/lo").unwrap();
        assert!(link.is_link());
        assert_eq!(
            readlink(&link, &devices).unwrap(),
            b"../../devices/virtual/net/lo"
        );
        let device = classify(b"/sys/devices/virtual/net/lo").unwrap();
        assert!(!device.is_link());
        assert!(readlink(&device, &devices).is_none());
        // lstat sees a link, stat follows to the directory.
        let lstat = statx(&link, &devices, false, 1000, 1000).unwrap();
        assert_eq!(lstat.mode & 0o170000, S_IFLNK);
        assert_eq!(lstat.size, "../../devices/virtual/net/lo".len() as u64);
        let stat = statx(&link, &devices, true, 1000, 1000).unwrap();
        assert_eq!(stat.mode & 0o170000, S_IFDIR);
        // The device directory is reachable through the class listing too.
        let mut found = false;
        for entry in entries(&SysTarget::ClassNetDir, &devices).unwrap() {
            if entry.name == b"lo" {
                assert_eq!(entry.dtype, DT_LNK);
                found = true;
            }
        }
        assert!(found);
        // /sys/block entries are links with a different relative target.
        let mut devices = devices;
        devices.add_block(BlockDevice::virtio("vda", 0, 4096));
        let block = classify(b"/sys/block/vda").unwrap();
        assert_eq!(
            readlink(&block, &devices).unwrap(),
            b"../devices/virtual/block/vda"
        );
        assert_eq!(
            readlink(&classify(b"/sys/class/block/vda").unwrap(), &devices).unwrap(),
            b"../../devices/virtual/block/vda"
        );
    }

    #[test]
    fn directory_entries_name_every_child_and_classify_back() {
        let mut devices = GuestDevices::user_mode();
        devices.add_block(BlockDevice::virtio("vda", 0, 4096));
        devices.add_misc(MiscDevice::new("hwrng", 183));
        for target in [
            SysTarget::SysDir,
            SysTarget::DevicesDir,
            SysTarget::SystemDir,
            SysTarget::CpuDir,
            SysTarget::Cpu0Dir,
            SysTarget::TopologyDir,
            SysTarget::RegsDir,
            SysTarget::IdentificationDir,
            SysTarget::ClassDir,
            SysTarget::ClassNetDir,
            SysTarget::ClassBlockDir,
            SysTarget::ClassMiscDir,
            SysTarget::BlockDir,
            SysTarget::VirtualDir,
            SysTarget::VirtualNetDir,
            SysTarget::VirtualBlockDir,
            SysTarget::VirtualMiscDir,
            classify(b"/sys/class/net/lo").unwrap(),
            classify(b"/sys/class/net/lo/statistics").unwrap(),
            classify(b"/sys/block/vda").unwrap(),
            classify(b"/sys/block/vda/queue").unwrap(),
            classify(b"/sys/class/misc/hwrng").unwrap(),
        ] {
            let path = target.path().unwrap();
            let listed = entries(&target, &devices).unwrap();
            for name in names(&target, &devices) {
                let child = classify(format!("{path}/{name}").as_bytes()).unwrap();
                assert_ne!(child, SysTarget::Missing, "{path}/{name}");
                let entry = listed
                    .iter()
                    .find(|entry| entry.name == name.as_bytes())
                    .unwrap();
                if entry.dtype == DT_LNK {
                    assert!(child.is_link(), "{path}/{name}");
                } else {
                    assert_eq!(child.is_dir(), entry.dtype == DT_DIR, "{path}/{name}");
                }
            }
        }
    }

    #[test]
    fn every_inode_in_the_tree_is_distinct() {
        let mut devices = GuestDevices::user_mode();
        devices.add_net(NetDevice::virtio("eth0", [1, 2, 3, 4, 5, 6]));
        devices.add_block(BlockDevice::virtio("vda", 0, 4096));
        devices.add_misc(MiscDevice::new("hwrng", 183));
        let mut inos = Vec::new();
        for target in [
            SysTarget::SysDir,
            SysTarget::DevicesDir,
            SysTarget::SystemDir,
            SysTarget::CpuDir,
            SysTarget::Cpu0Dir,
            SysTarget::TopologyDir,
            SysTarget::RegsDir,
            SysTarget::IdentificationDir,
            SysTarget::ClassDir,
            SysTarget::ClassNetDir,
            SysTarget::ClassBlockDir,
            SysTarget::ClassMiscDir,
            SysTarget::BlockDir,
            SysTarget::VirtualDir,
            SysTarget::VirtualNetDir,
            SysTarget::VirtualBlockDir,
            SysTarget::VirtualMiscDir,
            SysTarget::File(SysFileKind::CpuOnline),
            SysTarget::File(SysFileKind::MidrEl1),
        ] {
            inos.push(ino_of(&target));
        }
        for path in [
            "/sys/class/net/lo",
            "/sys/class/net/eth0",
            "/sys/devices/virtual/net/lo",
            "/sys/class/net/lo/address",
            "/sys/class/net/lo/statistics/rx_bytes",
            "/sys/block/vda",
            "/sys/block/vda/size",
            "/sys/block/vda/queue/logical_block_size",
            "/sys/class/block/vda",
            "/sys/class/misc/hwrng",
            "/sys/class/misc/hwrng/dev",
        ] {
            inos.push(ino_of(&classify(path.as_bytes()).unwrap()));
        }
        let mut sorted = inos.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), inos.len(), "duplicate sysfs inode");
    }

    #[test]
    fn statx_reports_read_only_files_directories_and_links() {
        let devices = GuestDevices::user_mode();
        let file = statx(
            &SysTarget::File(SysFileKind::CpuOnline),
            &devices,
            true,
            1000,
            1000,
        )
        .unwrap();
        assert_eq!(file.mode & 0o170000, S_IFREG);
        assert_eq!(file.mode & 0o777, 0o444);
        assert_eq!(file.nlink, 1);
        assert_eq!(file.size, 4096);
        let dir = statx(&SysTarget::CpuDir, &devices, true, 1000, 1000).unwrap();
        assert_eq!(dir.mode & 0o170000, S_IFDIR);
        assert_eq!(dir.mode & 0o777, 0o555);
        assert!(statx(&SysTarget::Missing, &devices, true, 1000, 1000).is_none());
        let device = statx(
            &classify(b"/sys/devices/virtual/net/lo").unwrap(),
            &devices,
            true,
            1000,
            1000,
        )
        .unwrap();
        assert_eq!(device.mode & 0o170000, S_IFDIR);
    }

    #[test]
    fn malformed_paths_never_escape_the_tree() {
        let devices = GuestDevices::user_mode();
        for path in [
            b"/sys/class/net/../devices".as_slice(),
            b"/sys//class".as_slice(),
            b"/sys/class/net/lo/address/extra".as_slice(),
            b"/sys/block/../vda".as_slice(),
        ] {
            let target = classify(path).unwrap();
            assert!(!exists(&target, &devices), "{path:?}");
        }
    }
}
