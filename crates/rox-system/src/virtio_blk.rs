//! virtio-blk request processing over guest physical RAM.
//!
//! The transport registers live in [rox_devices::VirtioMmio]; this module owns the part that
//! needs guest memory: walking the modern split virtqueue, reading request headers and data
//! descriptors from RAM, moving sectors between RAM and an optional host file, writing the
//! used ring and reporting completion so the machine can raise the virtio interrupt. The
//! host file is a flat disk image; [`crate::rootfs`] builds the ext4 rootfs image that the
//! real-rootfs boot test attaches here.
//!
//! The guest programs physical DMA addresses (there is no IOMMU in the machine), so queue and
//! buffer accesses bypass stage-1 translation and read/write RAM directly. Every descriptor is
//! bounds-checked against RAM; a malformed or out-of-range request completes with
//! VIRTIO_BLK_S_IOERR/UNSUPP instead of faulting the host.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use rox_devices::{BLOCK_SIZE_MAX, VirtioQueueState};

use crate::memory::SystemMemory;

/// Descriptor flag: the next descriptor in the chain is at 'next'.
const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: the device writes this buffer (guest-readable from the device's view).
const VRING_DESC_F_WRITE: u16 = 2;
/// Descriptor flag: indirect descriptor table (not negotiated).
const VRING_DESC_F_INDIRECT: u16 = 4;

/// Block request types.
const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;
const VIRTIO_BLK_T_GET_ID: u32 = 8;

/// Request status bytes.
const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 2;

/// Largest payload accepted from one request, to bound host allocations.
const MAX_REQUEST_BYTES: u64 = BLOCK_SIZE_MAX as u64;
/// Sector size of the block device.
const SECTOR_SIZE: u64 = 512;
/// Device serial returned for GET_ID.
const SERIAL: &[u8] = b"rox-virtio-blk\0";

/// A host-file-backed virtio block device.
#[derive(Debug)]
pub(crate) struct BlockDisk {
    file: File,
    len: u64,
    read_only: bool,
}

impl BlockDisk {
    /// Open a host file as a virtio block backing store.
    pub(crate) fn open(path: &Path, read_only: bool) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(!read_only).open(path)?;
        let len = file.metadata()?.len();
        Ok(BlockDisk {
            file,
            len,
            read_only,
        })
    }

    /// Capacity in 512-byte sectors (a partial trailing sector is not addressable).
    pub(crate) const fn capacity_sectors(&self) -> u64 {
        self.len / SECTOR_SIZE
    }

    /// Whether write requests are rejected.
    pub(crate) const fn read_only(&self) -> bool {
        self.read_only
    }

    /// Backing file length in bytes.
    pub(crate) const fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read past end of block device",
            ));
        }
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(buf)
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> io::Result<()> {
        if self.read_only {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "block device is read-only",
            ));
        }
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "write past end of block device",
            ));
        }
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        // `FLUSH` must reach stable storage, not just the host's stdio buffer. `File`'s
        // `flush` is a no-op, so use fsync-on-data (the superblock/journal writes that
        // matter here are data writes from the guest's point of view).
        self.file.sync_data()
    }
}

/// One virtio split-virtqueue descriptor.
#[derive(Clone, Copy, Debug)]
struct Descriptor {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

/// Host-side progress through the block device's request queue.
#[derive(Debug, Default)]
pub(crate) struct VirtioBlockQueue {
    last_avail: u16,
    used_idx: u16,
    processed: u64,
    /// Ring addresses the progress above belongs to. A driver that reset the device and
    /// set up new rings between two polls (firmware handing the device to the OS) must not
    /// inherit the old indices.
    rings: (u64, u64, u64),
}

impl VirtioBlockQueue {
    /// Forget queue progress after a device reset or ring reconfiguration.
    pub(crate) fn reset(&mut self) {
        self.last_avail = 0;
        self.used_idx = 0;
        self.processed = 0;
    }

    /// Number of requests completed since the last reset (diagnostics).
    pub(crate) const fn processed(&self) -> u64 {
        self.processed
    }

    /// Service every request the driver has made available.
    ///
    /// Returns true when at least one used-ring entry was written, so the caller can raise
    /// the used-ring interrupt. 'disk' is 'None' for an unattached block device; requests then
    /// complete with IOERR.
    pub(crate) fn process(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        mut disk: Option<&mut BlockDisk>,
    ) -> bool {
        if !queue.ready {
            self.reset();
            return false;
        }
        let rings = (queue.desc, queue.driver, queue.device);
        if rings != self.rings {
            self.reset();
            self.rings = rings;
        }
        if queue.num == 0
            || queue.num > 256
            || !queue.num.is_power_of_two()
            || queue.desc == 0
            || queue.driver == 0
            || queue.device == 0
            || !queue.desc.is_multiple_of(16)
            || !queue.driver.is_multiple_of(2)
            || !queue.device.is_multiple_of(4)
        {
            return false;
        }
        let Ok(avail_idx) = read_u16(memory, queue.driver.wrapping_add(2)) else {
            return false;
        };
        let mut completed = false;
        // The driver can only publish at most 'num' new entries before the ring wraps; bound
        // the loop even if a stale last_avail would otherwise chase it forever.
        for _ in 0..queue.num {
            if self.last_avail == avail_idx {
                break;
            }
            let slot = u64::from(self.last_avail % queue.num as u16);
            let Ok(head) = read_u16(memory, queue.driver.wrapping_add(4 + slot * 2)) else {
                break;
            };
            let written = self.execute(memory, queue, disk.as_deref_mut(), head);
            let used_slot = u64::from(self.used_idx % queue.num as u16);
            let used_entry = queue.device.wrapping_add(4 + used_slot * 8);
            if write_u32(memory, used_entry, u32::from(head)).is_err()
                || write_u32(memory, used_entry + 4, written).is_err()
            {
                break;
            }
            self.used_idx = self.used_idx.wrapping_add(1);
            self.last_avail = self.last_avail.wrapping_add(1);
            self.processed = self.processed.wrapping_add(1);
            completed = true;
        }
        if completed {
            let _ = write_u16(memory, queue.device.wrapping_add(2), self.used_idx);
        }
        completed
    }

    fn execute(
        &self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        disk: Option<&mut BlockDisk>,
        head: u16,
    ) -> u32 {
        let Some(chain) = self.chain(memory, queue, head) else {
            return 0;
        };
        let Some(header_desc) = chain.first().copied() else {
            return 0;
        };
        // Virtio-blk puts a read-only 16-byte header first and a writable status byte last.
        let Some(status_desc) = chain.last().copied() else {
            return 0;
        };
        if chain.len() < 2
            || header_desc.flags & VRING_DESC_F_WRITE != 0
            || header_desc.len < 16
            || status_desc.flags & VRING_DESC_F_WRITE == 0
            || status_desc.len == 0
        {
            return 0;
        }
        let mut header = [0u8; 16];
        if read_ram(memory, header_desc.addr, &mut header).is_err() {
            return 0;
        }
        let request_type = u32::from_le_bytes(header[0..4].try_into().unwrap());
        let sector = u64::from_le_bytes(header[8..16].try_into().unwrap());
        let data = &chain[1..chain.len() - 1];
        let data_bytes = data_size(data).unwrap_or(0);
        let mut written = 0u32;
        let status = match request_type {
            VIRTIO_BLK_T_IN => self.read_request(memory, data, sector, disk, &mut written),
            VIRTIO_BLK_T_OUT => self.write_request(memory, data, sector, disk),
            VIRTIO_BLK_T_FLUSH => match disk {
                Some(disk) => match disk.flush() {
                    Ok(()) => VIRTIO_BLK_S_OK,
                    Err(_) => VIRTIO_BLK_S_IOERR,
                },
                None => VIRTIO_BLK_S_IOERR,
            },
            VIRTIO_BLK_T_GET_ID => self.get_id(memory, data, &mut written),
            _ => VIRTIO_BLK_S_UNSUPP,
        };
        if write_ram(memory, status_desc.addr, &[status]).is_ok() {
            written += 1;
        }
        if std::env::var_os("ROX_BLK_TRACE").is_some() {
            eprintln!(
                "BLK type={request_type} sector={sector} data={data_bytes} descs={} status={status} written={written}",
                chain.len() - 2
            );
        }
        written
    }

    fn chain(
        &self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        head: u16,
    ) -> Option<Vec<Descriptor>> {
        if u32::from(head) >= queue.num {
            return None;
        }
        let mut chain = Vec::new();
        let mut index = head;
        for _ in 0..queue.num {
            if u32::from(index) >= queue.num {
                return None;
            }
            let addr = queue.desc.wrapping_add(u64::from(index) * 16);
            let mut bytes = [0u8; 16];
            read_ram(memory, addr, &mut bytes).ok()?;
            let descriptor = Descriptor {
                addr: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
                len: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
                flags: u16::from_le_bytes(bytes[12..14].try_into().unwrap()),
                next: u16::from_le_bytes(bytes[14..16].try_into().unwrap()),
            };
            if descriptor.flags & VRING_DESC_F_INDIRECT != 0 {
                // The indirect feature is not offered, so a driver must not use it.
                return None;
            }
            chain.push(descriptor);
            if descriptor.flags & VRING_DESC_F_NEXT == 0 {
                return Some(chain);
            }
            index = descriptor.next;
        }
        None
    }

    fn read_request(
        &self,
        memory: &SystemMemory,
        data: &[Descriptor],
        sector: u64,
        disk: Option<&mut BlockDisk>,
        written: &mut u32,
    ) -> u8 {
        let Some(total) = data_size(data) else {
            return VIRTIO_BLK_S_IOERR;
        };
        if data
            .iter()
            .any(|descriptor| descriptor.flags & VRING_DESC_F_WRITE == 0)
        {
            return VIRTIO_BLK_S_IOERR;
        }
        let Some(disk) = disk else {
            return VIRTIO_BLK_S_IOERR;
        };
        let Some(offset) = sector.checked_mul(SECTOR_SIZE) else {
            return VIRTIO_BLK_S_IOERR;
        };
        let Some(end) = offset.checked_add(total) else {
            return VIRTIO_BLK_S_IOERR;
        };
        if end > disk.len() {
            return VIRTIO_BLK_S_IOERR;
        }
        let Ok(total) = usize::try_from(total) else {
            return VIRTIO_BLK_S_IOERR;
        };
        let mut buffer = vec![0u8; total];
        if disk.read_at(offset, &mut buffer).is_err() {
            return VIRTIO_BLK_S_IOERR;
        }
        let mut start = 0usize;
        for descriptor in data {
            let len = descriptor.len as usize;
            if write_ram(memory, descriptor.addr, &buffer[start..start + len]).is_err() {
                return VIRTIO_BLK_S_IOERR;
            }
            start += len;
        }
        *written = total as u32;
        VIRTIO_BLK_S_OK
    }

    fn write_request(
        &self,
        memory: &SystemMemory,
        data: &[Descriptor],
        sector: u64,
        disk: Option<&mut BlockDisk>,
    ) -> u8 {
        let Some(total) = data_size(data) else {
            return VIRTIO_BLK_S_IOERR;
        };
        if data
            .iter()
            .any(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
        {
            return VIRTIO_BLK_S_IOERR;
        }
        let Some(disk) = disk else {
            return VIRTIO_BLK_S_IOERR;
        };
        let Some(offset) = sector.checked_mul(SECTOR_SIZE) else {
            return VIRTIO_BLK_S_IOERR;
        };
        let Some(end) = offset.checked_add(total) else {
            return VIRTIO_BLK_S_IOERR;
        };
        if end > disk.len() {
            return VIRTIO_BLK_S_IOERR;
        }
        let Ok(total) = usize::try_from(total) else {
            return VIRTIO_BLK_S_IOERR;
        };
        let mut buffer = vec![0u8; total];
        let mut start = 0usize;
        for descriptor in data {
            let len = descriptor.len as usize;
            if read_ram(memory, descriptor.addr, &mut buffer[start..start + len]).is_err() {
                return VIRTIO_BLK_S_IOERR;
            }
            start += len;
        }
        if disk.write_at(offset, &buffer).is_err() {
            return VIRTIO_BLK_S_IOERR;
        }
        VIRTIO_BLK_S_OK
    }

    fn get_id(&self, memory: &SystemMemory, data: &[Descriptor], written: &mut u32) -> u8 {
        let Some(descriptor) = data.first() else {
            return VIRTIO_BLK_S_IOERR;
        };
        if descriptor.flags & VRING_DESC_F_WRITE == 0 {
            return VIRTIO_BLK_S_IOERR;
        }
        let len = usize::try_from(descriptor.len)
            .unwrap_or(0)
            .min(SERIAL.len());
        if write_ram(memory, descriptor.addr, &SERIAL[..len]).is_err() {
            return VIRTIO_BLK_S_IOERR;
        }
        *written = len as u32;
        VIRTIO_BLK_S_OK
    }
}

fn data_size(data: &[Descriptor]) -> Option<u64> {
    let mut total = 0u64;
    for descriptor in data {
        total = total.checked_add(u64::from(descriptor.len))?;
        if total > MAX_REQUEST_BYTES {
            return None;
        }
    }
    Some(total)
}

fn read_ram(memory: &SystemMemory, addr: u64, buf: &mut [u8]) -> Result<(), ()> {
    memory.ram().read(addr, buf).map_err(|_| ())
}

fn write_ram(memory: &SystemMemory, addr: u64, buf: &[u8]) -> Result<(), ()> {
    memory.ram().write(addr, buf).map_err(|_| ())
}

fn read_u16(memory: &SystemMemory, addr: u64) -> Result<u16, ()> {
    let mut bytes = [0u8; 2];
    read_ram(memory, addr, &mut bytes)?;
    Ok(u16::from_le_bytes(bytes))
}

fn write_u16(memory: &SystemMemory, addr: u64, value: u16) -> Result<(), ()> {
    write_ram(memory, addr, &value.to_le_bytes())
}

fn write_u32(memory: &SystemMemory, addr: u64, value: u32) -> Result<(), ()> {
    write_ram(memory, addr, &value.to_le_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAM: u64 = 0x4000_0000;
    const DESC: u64 = RAM + 0x1_0000;
    const AVAIL: u64 = RAM + 0x1_1000;
    const USED: u64 = RAM + 0x1_2000;
    const HEADER: u64 = RAM + 0x1_3000;
    const DATA: u64 = RAM + 0x1_4000;
    const STATUS: u64 = RAM + 0x1_5000;

    fn temp_disk(name: &str, contents: &[u8]) -> (std::path::PathBuf, BlockDisk) {
        let path =
            std::env::temp_dir().join(format!("rox-virtio-blk-{}-{name}", std::process::id()));
        std::fs::write(&path, contents).unwrap();
        let disk = BlockDisk::open(&path, false).unwrap();
        (path, disk)
    }

    fn memory() -> SystemMemory {
        SystemMemory::new(RAM, 0x10_0000)
    }

    fn put_u16(memory: &SystemMemory, addr: u64, value: u16) {
        memory.ram().write(addr, &value.to_le_bytes()).unwrap();
    }

    fn put_desc(memory: &SystemMemory, index: u16, addr: u64, len: u32, flags: u16, next: u16) {
        let at = DESC + u64::from(index) * 16;
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&addr.to_le_bytes());
        bytes[8..12].copy_from_slice(&len.to_le_bytes());
        bytes[12..14].copy_from_slice(&flags.to_le_bytes());
        bytes[14..16].copy_from_slice(&next.to_le_bytes());
        memory.ram().write(at, &bytes).unwrap();
    }

    fn request(memory: &SystemMemory, request_type: u32, sector: u64) {
        let mut header = [0u8; 16];
        header[0..4].copy_from_slice(&request_type.to_le_bytes());
        header[8..16].copy_from_slice(&sector.to_le_bytes());
        memory.ram().write(HEADER, &header).unwrap();
    }

    fn queue_state() -> VirtioQueueState {
        VirtioQueueState {
            num: 8,
            ready: true,
            desc: DESC,
            driver: AVAIL,
            device: USED,
            align: 0,
            pfn: 0,
        }
    }

    fn publish(memory: &SystemMemory, avail_idx: u16, head: u16) {
        put_u16(memory, AVAIL + 2, avail_idx);
        let slot = u64::from((avail_idx - 1) % 8);
        put_u16(memory, AVAIL + 4 + slot * 2, head);
    }

    fn used_idx(memory: &SystemMemory) -> u16 {
        let mut bytes = [0u8; 2];
        memory.ram().read(USED + 2, &mut bytes).unwrap();
        u16::from_le_bytes(bytes)
    }

    fn used_entry(memory: &SystemMemory, slot: u64) -> (u32, u32) {
        let mut bytes = [0u8; 8];
        memory.ram().read(USED + 4 + slot * 8, &mut bytes).unwrap();
        (
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        )
    }

    fn prepare_read(memory: &SystemMemory) {
        request(memory, VIRTIO_BLK_T_IN, 1);
        put_desc(memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 1);
        put_desc(
            memory,
            1,
            DATA,
            512,
            VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
            2,
        );
        put_desc(memory, 2, STATUS, 1, VRING_DESC_F_WRITE, 0);
        put_u16(memory, AVAIL, 0);
        publish(memory, 1, 0);
    }

    #[test]
    fn read_request_copies_a_sector_and_writes_the_used_ring() {
        let mut contents = vec![0u8; 1024];
        for (index, byte) in contents.iter_mut().enumerate() {
            *byte = (index % 251) as u8;
        }
        let (path, mut disk) = temp_disk("read", &contents);
        let mut memory = memory();
        prepare_read(&mut memory);

        let mut queue = VirtioBlockQueue::default();
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        assert_eq!(used_idx(&memory), 1);
        assert_eq!(used_entry(&memory, 0), (0, 513));
        let mut sector = [0u8; 512];
        memory.ram().read(DATA, &mut sector).unwrap();
        assert_eq!(&sector[..], &contents[512..1024]);
        let mut status = [0xffu8; 1];
        memory.ram().read(STATUS, &mut status).unwrap();
        assert_eq!(status[0], VIRTIO_BLK_S_OK);
        assert!(!queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        let _ = std::fs::remove_file(path);
    }

    /// Firmware (EDK2) used the device, then the OS reset it and set up new rings between
    /// two polls: progress must restart at index 0 on the new rings, not continue the old
    /// indices (Linux reported "id 0 is not a head!").
    #[test]
    fn new_rings_after_a_driver_reset_restart_progress() {
        let (path, mut disk) = temp_disk("rings", &[7u8; 1024]);
        let mut memory = memory();
        prepare_read(&mut memory);
        let mut queue = VirtioBlockQueue::default();
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        // The new driver: fresh used ring at another address, avail index restarts at 1.
        let moved = VirtioQueueState {
            device: USED + 0x800,
            ..queue_state()
        };
        publish(&memory, 1, 0);
        assert!(queue.process(&mut memory, &moved, Some(&mut disk)));
        let mut idx = [0u8; 2];
        memory.ram().read(USED + 0x800 + 2, &mut idx).unwrap();
        assert_eq!(u16::from_le_bytes(idx), 1);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn write_request_moves_guest_data_to_the_file() {
        let (path, mut disk) = temp_disk("write", &[0u8; 1024]);
        let mut memory = memory();
        request(&mut memory, VIRTIO_BLK_T_OUT, 0);
        put_desc(&mut memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 1);
        put_desc(&mut memory, 1, DATA, 512, VRING_DESC_F_NEXT, 2);
        put_desc(&mut memory, 2, STATUS, 1, VRING_DESC_F_WRITE, 0);
        let payload: Vec<u8> = (0..512).map(|i| (i % 247) as u8).collect();
        memory.ram().write(DATA, &payload).unwrap();
        put_u16(&mut memory, AVAIL, 0);
        publish(&mut memory, 1, 0);

        let mut queue = VirtioBlockQueue::default();
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        assert_eq!(used_entry(&memory, 0), (0, 1));
        let mut status = [0xffu8; 1];
        memory.ram().read(STATUS, &mut status).unwrap();
        assert_eq!(status[0], VIRTIO_BLK_S_OK);
        let stored = std::fs::read(&path).unwrap();
        assert_eq!(&stored[..512], &payload[..]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn out_of_range_and_missing_disk_complete_with_ioerr() {
        let (path, mut disk) = temp_disk("range", &[0u8; 512]);
        let mut memory = memory();
        request(&mut memory, VIRTIO_BLK_T_IN, 2);
        put_desc(&mut memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 1);
        put_desc(
            &mut memory,
            1,
            DATA,
            512,
            VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
            2,
        );
        put_desc(&mut memory, 2, STATUS, 1, VRING_DESC_F_WRITE, 0);
        put_u16(&mut memory, AVAIL, 0);
        publish(&mut memory, 1, 0);
        let mut queue = VirtioBlockQueue::default();
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        let mut status = [0u8; 1];
        memory.ram().read(STATUS, &mut status).unwrap();
        assert_eq!(status[0], VIRTIO_BLK_S_IOERR);

        // Detach the disk and make a second request: it must complete, not hang.
        publish(&mut memory, 2, 0);
        request(&mut memory, VIRTIO_BLK_T_IN, 0);
        assert!(queue.process(&mut memory, &queue_state(), None));
        memory.ram().read(STATUS, &mut status).unwrap();
        assert_eq!(status[0], VIRTIO_BLK_S_IOERR);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn malformed_queues_and_chains_are_ignored_without_panicking() {
        let mut memory = memory();
        let mut queue = VirtioBlockQueue::default();
        let mut not_ready = queue_state();
        not_ready.ready = false;
        assert!(!queue.process(&mut memory, &not_ready, None));

        let mut bad_num = queue_state();
        bad_num.num = 3;
        assert!(!queue.process(&mut memory, &bad_num, None));

        // A descriptor chain that points at itself is rejected after the descriptor limit;
        // the used ring still records the head so the driver is not stuck.
        put_desc(&mut memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 0);
        request(&mut memory, VIRTIO_BLK_T_IN, 0);
        put_u16(&mut memory, AVAIL, 0);
        publish(&mut memory, 1, 0);
        assert!(queue.process(&mut memory, &queue_state(), None));
        assert_eq!(used_idx(&memory), 1);
    }

    #[test]
    fn chunked_read_scatters_across_data_descriptors() {
        let mut contents = vec![0u8; 1024];
        for (index, byte) in contents.iter_mut().enumerate() {
            *byte = (index % 239) as u8;
        }
        let (path, mut disk) = temp_disk("chunked", &contents);
        let mut memory = memory();
        request(&mut memory, VIRTIO_BLK_T_IN, 1);
        put_desc(&mut memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 1);
        put_desc(
            &mut memory,
            1,
            DATA,
            256,
            VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
            2,
        );
        put_desc(
            &mut memory,
            2,
            DATA + 256,
            256,
            VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
            3,
        );
        put_desc(&mut memory, 3, STATUS, 1, VRING_DESC_F_WRITE, 0);
        put_u16(&mut memory, AVAIL, 0);
        publish(&mut memory, 1, 0);
        let mut queue = VirtioBlockQueue::default();
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        assert_eq!(used_entry(&memory, 0), (0, 513));
        let mut data = [0u8; 512];
        memory.ram().read(DATA, &mut data).unwrap();
        assert_eq!(&data[..], &contents[512..1024]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn get_id_and_flush_requests_complete() {
        let (path, mut disk) = temp_disk("misc", &[0u8; 512]);
        let mut memory = memory();
        // GET_ID writes the device serial into the writable data descriptor.
        request(&mut memory, VIRTIO_BLK_T_GET_ID, 0);
        put_desc(&mut memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 1);
        put_desc(
            &mut memory,
            1,
            DATA,
            32,
            VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
            2,
        );
        put_desc(&mut memory, 2, STATUS, 1, VRING_DESC_F_WRITE, 0);
        put_u16(&mut memory, AVAIL, 0);
        publish(&mut memory, 1, 0);
        let mut queue = VirtioBlockQueue::default();
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        let mut serial = [0u8; 32];
        memory.ram().read(DATA, &mut serial).unwrap();
        assert_eq!(&serial[..SERIAL.len()], SERIAL);
        assert_eq!(used_entry(&memory, 0), (0, SERIAL.len() as u32 + 1));

        // FLUSH has only the header and status descriptors.
        request(&mut memory, VIRTIO_BLK_T_FLUSH, 0);
        put_desc(&mut memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 1);
        put_desc(&mut memory, 1, STATUS, 1, VRING_DESC_F_WRITE, 0);
        publish(&mut memory, 2, 0);
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        let mut status = [0xffu8; 1];
        memory.ram().read(STATUS, &mut status).unwrap();
        assert_eq!(status[0], VIRTIO_BLK_S_OK);
        assert_eq!(used_entry(&memory, 1), (0, 1));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn reads_an_ext4_superblock_through_the_block_backend() {
        // End-to-end (but still fast) check of the image builder plus virtio-blk: build a
        // real ext4 filesystem, attach its file as the disk and read logical block 1 (the
        // 1024-byte superblock lives at byte offset 1024, i.e. sector 2) through a guest
        // read request. The guest must see the ext4 magic and 4 KiB block size.
        let base = std::env::temp_dir().join(format!(
            "rox-ext4-blk-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("root/etc")).unwrap();
        std::fs::write(base.join("root/etc/alpine-release"), b"3.20.9\n").unwrap();
        let image =
            match crate::rootfs::build_ext4_image(base.join("root"), base.join("rootfs.ext4")) {
                Ok(image) => image,
                Err(error) if error.to_string().contains("could not run mke2fs") => {
                    eprintln!(
                        "skipping reads_an_ext4_superblock_through_the_block_backend: {error}"
                    );
                    let _ = std::fs::remove_dir_all(base);
                    return;
                }
                Err(error) => panic!("build ext4 image: {error}"),
            };
        assert_eq!(
            image.blocks * u64::from(image.block_size),
            image.size_bytes,
            "image geometry must cover the whole file"
        );

        let mut memory = memory();
        let mut disk = BlockDisk::open(&image.path, true).unwrap();
        request(&mut memory, VIRTIO_BLK_T_IN, 2);
        put_desc(&mut memory, 0, HEADER, 16, VRING_DESC_F_NEXT, 1);
        put_desc(
            &mut memory,
            1,
            DATA,
            1024,
            VRING_DESC_F_WRITE | VRING_DESC_F_NEXT,
            2,
        );
        put_desc(&mut memory, 2, STATUS, 1, VRING_DESC_F_WRITE, 0);
        put_u16(&mut memory, AVAIL, 0);
        publish(&mut memory, 1, 0);
        let mut queue = VirtioBlockQueue::default();
        assert!(queue.process(&mut memory, &queue_state(), Some(&mut disk)));
        assert_eq!(used_entry(&memory, 0), (0, 1025));
        let mut status = [0xffu8; 1];
        memory.ram().read(STATUS, &mut status).unwrap();
        assert_eq!(status[0], VIRTIO_BLK_S_OK);
        let mut superblock = [0u8; 1024];
        memory.ram().read(DATA, &mut superblock).unwrap();
        assert_eq!(
            u16::from_le_bytes(superblock[0x38..0x3a].try_into().unwrap()),
            0xef53,
            "missing ext4 superblock magic"
        );
        assert_eq!(
            1024u32 << u32::from_le_bytes(superblock[0x18..0x1c].try_into().unwrap()),
            4096,
            "expected 4096-byte blocks"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn capacity_is_reported_in_sectors() {
        let (path, disk) = temp_disk("capacity", &[0u8; 1536]);
        assert_eq!(disk.capacity_sectors(), 3);
        assert_eq!(disk.len(), 1536);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn raw_ram_helpers_reject_out_of_range_addresses() {
        let memory = memory();
        let mut bytes = [0u8; 4];
        assert!(read_ram(&memory, RAM + 0x20_0000, &mut bytes).is_err());
        assert!(write_ram(&memory, RAM + 0x20_0000, &bytes).is_err());
    }
}
