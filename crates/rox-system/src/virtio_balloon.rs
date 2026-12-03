//! virtio-balloon queue processing and the host-side page model.
//!
//! The transport registers live in [rox_devices::VirtioMmio]; this module owns the three
//! split virtqueues and the host's view of the inflated pages.
//!
//! * Queue 0 (inflate) carries an array of little-endian 32-bit guest PFNs. Each page is
//!   zeroed in guest RAM and remembered as inflated, then the buffer is completed with a
//!   used length of zero.
//! * Queue 1 (deflate) carries the same PFN array in the other direction. The page leaves
//!   the balloon, is zeroed, and the buffer is completed.
//! * Queue 2 (stats) works in reverse: the driver posts device-readable
//!   `struct virtio_balloon_stat` records and the device reads them. The device asks for a
//!   fresh sample by completing the buffer it holds; the driver's callback then refills the
//!   buffer with current values and posts it again.
//!
//! The machine has no per-page unmap primitive: guest RAM is a flat page-locked region.
//! The model therefore zeroes an inflated page and subtracts it from a tracked free-page
//! count. [BalloonStats::free_bytes] and [BalloonStats::total_bytes] are derived from RAM
//! usage, while the guest's own MEMFREE/MEMTOTAL samples are recorded separately.

use std::collections::BTreeSet;

use rox_devices::{
    BALLOON_STAT_LEN, VIRTIO_BALLOON_S_MEMFREE, VIRTIO_BALLOON_S_MEMTOTAL, VirtioQueueState,
};

use crate::memory::SystemMemory;

/// Descriptor flag: the next descriptor in the chain is at `next`.
const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: the device writes this buffer.
const VRING_DESC_F_WRITE: u16 = 2;
/// Descriptor flag: indirect descriptor table (not negotiated).
const VRING_DESC_F_INDIRECT: u16 = 4;
/// Guest page size used by the balloon interface ( `VIRTIO_BALLOON_PFN_SHIFT` is 12).
pub const BALLOON_PAGE_SIZE: u64 = 4096;

/// Counters and RAM-derived statistics for one balloon device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BalloonStats {
    /// Total guest RAM in bytes.
    pub total_bytes: u64,
    /// RAM bytes not currently in the balloon.
    pub free_bytes: u64,
    /// Pages currently remembered as inflated.
    pub pages_inflated: u64,
    /// Pages returned to the guest since reset.
    pub pages_deflated: u64,
    /// PFNs accepted from inflate buffers.
    pub pages_accepted: u64,
    /// PFNs rejected because they were outside RAM.
    pub pages_rejected: u64,
    /// PFNs inflated while already in the balloon.
    pub duplicate_inflates: u64,
    /// PFNs deflated while not in the balloon.
    pub unknown_deflates: u64,
    /// Inflate buffers completed.
    pub inflate_buffers: u64,
    /// Deflate buffers completed.
    pub deflate_buffers: u64,
    /// Times a stats buffer was completed to ask the driver for a fresh sample.
    pub stats_requests: u64,
    /// Stats buffers read from the driver.
    pub stats_reports: u64,
    /// Last MEMFREE value reported by the guest, if any.
    pub guest_memfree: Option<u64>,
    /// Last MEMTOTAL value reported by the guest, if any.
    pub guest_memtotal: Option<u64>,
    /// Malformed chains, short records or unreadable guest memory.
    pub errors: u64,
}

/// Host-side state of one virtio-balloon device.
#[derive(Debug)]
pub struct VirtioBalloon {
    total_bytes: u64,
    inflated: BTreeSet<u64>,
    stats: BalloonStats,
    stats_wanted: bool,
}

impl VirtioBalloon {
    /// A balloon with no inflated pages.
    pub fn new(total_bytes: u64) -> Self {
        let mut balloon = VirtioBalloon {
            total_bytes,
            inflated: BTreeSet::new(),
            stats: BalloonStats::default(),
            stats_wanted: true,
        };
        balloon.refresh();
        balloon
    }

    /// Guest RAM size in bytes.
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Bytes currently held by the balloon.
    pub fn inflated_bytes(&self) -> u64 {
        self.inflated.len() as u64 * BALLOON_PAGE_SIZE
    }

    /// Pages currently held by the balloon.
    pub fn pages_inflated(&self) -> u64 {
        self.inflated.len() as u64
    }

    /// Current counters and RAM-derived statistics.
    pub const fn stats(&self) -> BalloonStats {
        self.stats
    }

    /// Forget inflated pages and counters (device or machine reset).
    pub fn reset(&mut self) {
        self.inflated.clear();
        self.stats = BalloonStats::default();
        self.stats_wanted = true;
        self.refresh();
    }

    /// Ask the device to request a fresh statistics sample from the driver.
    pub fn request_stats(&mut self) {
        self.stats_wanted = true;
    }

    fn wants_stats(&self) -> bool {
        self.stats_wanted
    }

    fn take_stats_request(&mut self) -> bool {
        core::mem::take(&mut self.stats_wanted)
    }

    fn refresh(&mut self) {
        let inflated = self.inflated_bytes();
        self.stats.total_bytes = self.total_bytes;
        self.stats.free_bytes = self.total_bytes.saturating_sub(inflated);
        self.stats.pages_inflated = self.pages_inflated();
    }

    fn error(&mut self) {
        self.stats.errors = self.stats.errors.wrapping_add(1);
    }

    fn inflate_page(&mut self, memory: &SystemMemory, pfn: u32) -> bool {
        if !self.inflated.insert(u64::from(pfn)) {
            self.stats.duplicate_inflates = self.stats.duplicate_inflates.wrapping_add(1);
            return false;
        }
        let addr = u64::from(pfn) << 12;
        if !memory.ram().contains(addr, BALLOON_PAGE_SIZE)
            || memory.ram().zero(addr, BALLOON_PAGE_SIZE).is_err()
        {
            self.inflated.remove(&u64::from(pfn));
            self.stats.pages_rejected = self.stats.pages_rejected.wrapping_add(1);
            self.refresh();
            return false;
        }
        self.stats.pages_accepted = self.stats.pages_accepted.wrapping_add(1);
        self.stats_wanted = true;
        self.refresh();
        true
    }

    fn deflate_page(&mut self, memory: &SystemMemory, pfn: u32) -> bool {
        if !self.inflated.remove(&u64::from(pfn)) {
            self.stats.unknown_deflates = self.stats.unknown_deflates.wrapping_add(1);
            return false;
        }
        let addr = u64::from(pfn) << 12;
        if memory.ram().contains(addr, BALLOON_PAGE_SIZE) {
            let _ = memory.ram().zero(addr, BALLOON_PAGE_SIZE);
        }
        self.stats.pages_deflated = self.stats.pages_deflated.wrapping_add(1);
        self.stats_wanted = true;
        self.refresh();
        true
    }

    fn record_stat(&mut self, tag: u16, value: u64) {
        match tag {
            VIRTIO_BALLOON_S_MEMFREE => self.stats.guest_memfree = Some(value),
            VIRTIO_BALLOON_S_MEMTOTAL => self.stats.guest_memtotal = Some(value),
            _ => {}
        }
    }
}

/// Whether each balloon queue produced used-ring entries during one poll.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BalloonCompletion {
    /// At least one inflate buffer was completed.
    pub inflate: bool,
    /// At least one deflate buffer was completed.
    pub deflate: bool,
    /// A statistics buffer was completed to request a fresh sample.
    pub stats: bool,
}

/// Host-side progress through the three virtio-balloon queues.
#[derive(Debug, Default)]
pub(crate) struct VirtioBalloonQueue {
    inflate_last_avail: u16,
    inflate_used: u16,
    deflate_last_avail: u16,
    deflate_used: u16,
    stats_last_avail: u16,
    stats_used: u16,
    /// A statistics buffer the device has read and is holding until it wants a new sample.
    stats_held: Option<u16>,
}

impl VirtioBalloonQueue {
    /// An empty queue-progress record.
    pub(crate) const fn new() -> Self {
        VirtioBalloonQueue {
            inflate_last_avail: 0,
            inflate_used: 0,
            deflate_last_avail: 0,
            deflate_used: 0,
            stats_last_avail: 0,
            stats_used: 0,
            stats_held: None,
        }
    }

    /// Forget queue progress after a reset.
    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    /// Service every available chain in the three queues.
    pub(crate) fn process(
        &mut self,
        memory: &SystemMemory,
        inflate: Option<&VirtioQueueState>,
        deflate: Option<&VirtioQueueState>,
        stats: Option<&VirtioQueueState>,
        balloon: &mut VirtioBalloon,
    ) -> BalloonCompletion {
        let mut completion = BalloonCompletion::default();
        if let Some(queue) = inflate
            && queue_valid(queue)
        {
            completion.inflate = self.process_inflate(memory, queue, balloon);
        }
        if let Some(queue) = deflate
            && queue_valid(queue)
        {
            completion.deflate = self.process_deflate(memory, queue, balloon);
        }
        if let Some(queue) = stats
            && queue_valid(queue)
        {
            completion.stats = self.process_stats(memory, queue, balloon);
        }
        completion
    }

    fn process_inflate(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        balloon: &mut VirtioBalloon,
    ) -> bool {
        let mut completed = false;
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.inflate_last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                balloon.error();
                break;
            };
            for descriptor in chain.iter().filter(|d| d.flags & VRING_DESC_F_WRITE == 0) {
                read_pfns(memory, descriptor, |pfn| {
                    balloon.inflate_page(memory, pfn);
                });
                balloon.stats.inflate_buffers = balloon.stats.inflate_buffers.wrapping_add(1);
            }
            if !complete(memory, queue, &mut self.inflate_used, head, 0) {
                break;
            }
            self.inflate_last_avail = next;
            completed = true;
        }
        completed
    }

    fn process_deflate(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        balloon: &mut VirtioBalloon,
    ) -> bool {
        let mut completed = false;
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.deflate_last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                balloon.error();
                break;
            };
            for descriptor in chain.iter().filter(|d| d.flags & VRING_DESC_F_WRITE == 0) {
                read_pfns(memory, descriptor, |pfn| {
                    balloon.deflate_page(memory, pfn);
                });
                balloon.stats.deflate_buffers = balloon.stats.deflate_buffers.wrapping_add(1);
            }
            if !complete(memory, queue, &mut self.deflate_used, head, 0) {
                break;
            }
            self.deflate_last_avail = next;
            completed = true;
        }
        completed
    }

    fn process_stats(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        balloon: &mut VirtioBalloon,
    ) -> bool {
        let mut completed = false;
        // A previously read buffer is the device's lever: completing it makes the driver
        // run its stats callback, which refills the buffer and hands it back.
        if let Some(head) = self.stats_held
            && balloon.wants_stats()
        {
            if !complete(memory, queue, &mut self.stats_used, head, 0) {
                return completed;
            }
            self.stats_held = None;
            balloon.stats.stats_requests = balloon.stats.stats_requests.wrapping_add(1);
            balloon.take_stats_request();
            completed = true;
        }
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.stats_last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                balloon.error();
                break;
            };
            read_stats(memory, &chain, balloon);
            balloon.stats.stats_reports = balloon.stats.stats_reports.wrapping_add(1);
            self.stats_last_avail = next;
            self.stats_held = Some(head);
            // The first sample primes the queue; after an inflate/deflate a fresh sample is
            // requested immediately. A sample that arrives without a request is held.
            if balloon.wants_stats() {
                if !complete(memory, queue, &mut self.stats_used, head, 0) {
                    break;
                }
                self.stats_held = None;
                balloon.stats.stats_requests = balloon.stats.stats_requests.wrapping_add(1);
                balloon.take_stats_request();
                completed = true;
                continue;
            }
            break;
        }
        completed
    }
}

fn queue_valid(queue: &VirtioQueueState) -> bool {
    queue.ready
        && queue.num != 0
        && queue.num <= 256
        && queue.num.is_power_of_two()
        && queue.desc != 0
        && queue.driver != 0
        && queue.device != 0
        && queue.desc.is_multiple_of(16)
        && queue.driver.is_multiple_of(2)
        && queue.device.is_multiple_of(4)
}

#[derive(Clone, Copy, Debug)]
struct Descriptor {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

fn peek_avail(
    memory: &SystemMemory,
    queue: &VirtioQueueState,
    last_avail: u16,
) -> Option<(u16, u16)> {
    let avail_idx = read_u16(memory, queue.driver.wrapping_add(2)).ok()?;
    if last_avail == avail_idx {
        return None;
    }
    let slot = u64::from(last_avail % queue.num as u16);
    let head = read_u16(memory, queue.driver.wrapping_add(4 + slot * 2)).ok()?;
    if u32::from(head) >= queue.num {
        return None;
    }
    Some((head, last_avail.wrapping_add(1)))
}

fn complete(
    memory: &SystemMemory,
    queue: &VirtioQueueState,
    used_idx: &mut u16,
    head: u16,
    written: u32,
) -> bool {
    let used_slot = u64::from(*used_idx % queue.num as u16);
    let entry = queue.device.wrapping_add(4 + used_slot * 8);
    if write_u32(memory, entry, u32::from(head)).is_err()
        || write_u32(memory, entry + 4, written).is_err()
    {
        return false;
    }
    *used_idx = used_idx.wrapping_add(1);
    write_u16(memory, queue.device.wrapping_add(2), *used_idx).is_ok()
}

fn chain(memory: &SystemMemory, queue: &VirtioQueueState, head: u16) -> Option<Vec<Descriptor>> {
    if u32::from(head) >= queue.num {
        return None;
    }
    let mut descriptors = Vec::new();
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
            return None;
        }
        descriptors.push(descriptor);
        if descriptor.flags & VRING_DESC_F_NEXT == 0 {
            return Some(descriptors);
        }
        index = descriptor.next;
    }
    None
}

/// Read 32-bit PFNs from one device-readable descriptor, four bytes at a time.
fn read_pfns(memory: &SystemMemory, descriptor: &Descriptor, mut each: impl FnMut(u32)) {
    let mut offset = 0u32;
    while u64::from(offset) + 4 <= u64::from(descriptor.len) {
        let mut bytes = [0u8; 4];
        if read_ram(
            memory,
            descriptor.addr.wrapping_add(u64::from(offset)),
            &mut bytes,
        )
        .is_err()
        {
            return;
        }
        each(u32::from_le_bytes(bytes));
        offset += 4;
    }
}

/// Read the packed 10-byte statistics records from a chain and record the tags of interest.
fn read_stats(memory: &SystemMemory, chain: &[Descriptor], balloon: &mut VirtioBalloon) {
    for descriptor in chain.iter().filter(|d| d.flags & VRING_DESC_F_WRITE == 0) {
        let mut offset = 0u32;
        while u64::from(offset) + u64::from(BALLOON_STAT_LEN) <= u64::from(descriptor.len) {
            let mut bytes = [0u8; BALLOON_STAT_LEN as usize];
            if read_ram(
                memory,
                descriptor.addr.wrapping_add(u64::from(offset)),
                &mut bytes,
            )
            .is_err()
            {
                balloon.error();
                return;
            }
            let tag = u16::from_le_bytes([bytes[0], bytes[1]]);
            let value = u64::from_le_bytes(bytes[2..10].try_into().unwrap());
            balloon.record_stat(tag, value);
            offset += BALLOON_STAT_LEN;
        }
        if offset != descriptor.len {
            balloon.error();
        }
    }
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

fn read_ram(memory: &SystemMemory, addr: u64, buf: &mut [u8]) -> Result<(), ()> {
    memory.ram().read(addr, buf).map_err(|_| ())
}

fn write_ram(memory: &SystemMemory, addr: u64, buf: &[u8]) -> Result<(), ()> {
    memory.ram().write(addr, buf).map_err(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAM: u64 = 0x4000_0000;
    const RAM_SIZE: u64 = 0x10_0000;
    /// First guest PFN of RAM (0x4000_0000 >> 12).
    const RAM_PFN: u32 = 0x4_0000;
    const QUEUE_NUM: u16 = 8;
    const DATA: u64 = RAM + 0x8_0000;
    const STATS_DATA: u64 = RAM + 0x8_2000;

    struct Fixture {
        memory: SystemMemory,
        inflate: VirtioQueueState,
        deflate: VirtioQueueState,
        stats: VirtioQueueState,
        next_inflate: u16,
        next_deflate: u16,
        next_stats: u16,
        balloon: VirtioBalloon,
        queue: VirtioBalloonQueue,
    }

    impl Fixture {
        fn new() -> Self {
            let mut memory = SystemMemory::new(RAM, RAM_SIZE);
            memory.ram_mut().write(RAM, &[0u8; 0x100]).unwrap();
            let queue_state = |desc: u64, driver: u64, device: u64| VirtioQueueState {
                num: u32::from(QUEUE_NUM),
                ready: true,
                desc,
                driver,
                device,
                align: 0,
                pfn: 0,
            };
            Fixture {
                memory,
                inflate: queue_state(RAM + 0x1000, RAM + 0x2000, RAM + 0x3000),
                deflate: queue_state(RAM + 0x4000, RAM + 0x5000, RAM + 0x6000),
                stats: queue_state(RAM + 0x7000, RAM + 0x8000, RAM + 0x9000),
                next_inflate: 0,
                next_deflate: 0,
                next_stats: 0,
                balloon: VirtioBalloon::new(RAM_SIZE),
                queue: VirtioBalloonQueue::new(),
            }
        }

        fn post(
            memory: &mut SystemMemory,
            queue: &VirtioQueueState,
            next_avail: &mut u16,
            buffers: &[(u64, u32, u16)],
        ) {
            let start = *next_avail % QUEUE_NUM;
            for (index, (addr, len, flags)) in buffers.iter().enumerate() {
                let slot = (u32::from(start) + index as u32) % u32::from(QUEUE_NUM);
                let mut entry = [0u8; 16];
                entry[0..8].copy_from_slice(&addr.to_le_bytes());
                entry[8..12].copy_from_slice(&len.to_le_bytes());
                entry[12..14].copy_from_slice(&flags.to_le_bytes());
                memory
                    .ram_mut()
                    .write(queue.desc + u64::from(slot) * 16, &entry)
                    .unwrap();
            }
            let slot = u64::from(*next_avail % QUEUE_NUM);
            memory
                .ram_mut()
                .write(
                    queue.driver + 4 + slot * 2,
                    &((u32::from(start) & 0xffff) as u16).to_le_bytes(),
                )
                .unwrap();
            *next_avail = next_avail.wrapping_add(1);
            memory
                .ram_mut()
                .write(queue.driver + 2, &next_avail.to_le_bytes())
                .unwrap();
        }

        fn inflate(&mut self, pfns: &[u32]) {
            let mut bytes = Vec::new();
            for pfn in pfns {
                bytes.extend_from_slice(&pfn.to_le_bytes());
            }
            self.memory.ram_mut().write(DATA, &bytes).unwrap();
            Self::post(
                &mut self.memory,
                &self.inflate,
                &mut self.next_inflate,
                &[(DATA, bytes.len() as u32, 0)],
            );
        }

        fn deflate(&mut self, pfns: &[u32]) {
            let mut bytes = Vec::new();
            for pfn in pfns {
                bytes.extend_from_slice(&pfn.to_le_bytes());
            }
            self.memory.ram_mut().write(DATA, &bytes).unwrap();
            Self::post(
                &mut self.memory,
                &self.deflate,
                &mut self.next_deflate,
                &[(DATA, bytes.len() as u32, 0)],
            );
        }

        fn post_stats(&mut self, memfree: u64, memtotal: u64) {
            let mut bytes = Vec::new();
            for (tag, value) in [
                (VIRTIO_BALLOON_S_MEMFREE, memfree),
                (VIRTIO_BALLOON_S_MEMTOTAL, memtotal),
            ] {
                bytes.extend_from_slice(&tag.to_le_bytes());
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            self.memory.ram_mut().write(STATS_DATA, &bytes).unwrap();
            Self::post(
                &mut self.memory,
                &self.stats,
                &mut self.next_stats,
                &[(STATS_DATA, bytes.len() as u32, 0)],
            );
        }

        fn run(&mut self) -> BalloonCompletion {
            self.queue.process(
                &self.memory,
                Some(&self.inflate),
                Some(&self.deflate),
                Some(&self.stats),
                &mut self.balloon,
            )
        }

        fn used_entry(&self, base: u64, index: u16) -> (u32, u32) {
            let mut entry = [0u8; 8];
            self.memory
                .ram()
                .read(base + 4 + u64::from(index) * 8, &mut entry)
                .unwrap();
            (
                u32::from_le_bytes(entry[0..4].try_into().unwrap()),
                u32::from_le_bytes(entry[4..8].try_into().unwrap()),
            )
        }
    }

    #[test]
    fn inflate_zeroes_and_tracks_pages_and_deflate_returns_them() {
        let mut fixture = Fixture::new();
        let pfn = RAM_PFN + 0x42;
        let page = u64::from(pfn) << 12;
        fixture
            .memory
            .ram_mut()
            .write(page, &[0xa5u8; 0x1000])
            .unwrap();
        fixture.inflate(&[pfn, pfn + 1]);
        assert!(fixture.run().inflate);
        assert_eq!(fixture.balloon.pages_inflated(), 2);
        assert_eq!(fixture.balloon.stats().pages_accepted, 2);
        assert_eq!(fixture.balloon.inflated_bytes(), 2 * BALLOON_PAGE_SIZE);
        assert_eq!(
            fixture.balloon.stats().free_bytes,
            RAM_SIZE - 2 * BALLOON_PAGE_SIZE
        );
        // The inflated page is zeroed and its buffer completes with used length 0.
        let mut bytes = [0xffu8; 0x1000];
        fixture.memory.ram().read(page, &mut bytes).unwrap();
        assert!(bytes.iter().all(|byte| *byte == 0));
        assert_eq!(fixture.used_entry(RAM + 0x3000, 0), (0, 0));
        // A duplicate PFN is acknowledged but not counted twice.
        fixture.inflate(&[pfn]);
        assert!(fixture.run().inflate);
        assert_eq!(fixture.balloon.pages_inflated(), 2);
        assert_eq!(fixture.balloon.stats().duplicate_inflates, 1);
        // Deflate returns the page and restores the free count.
        fixture.deflate(&[pfn]);
        assert!(fixture.run().deflate);
        assert_eq!(fixture.balloon.pages_inflated(), 1);
        assert_eq!(fixture.balloon.stats().pages_deflated, 1);
        assert_eq!(
            fixture.balloon.stats().free_bytes,
            RAM_SIZE - BALLOON_PAGE_SIZE
        );
        assert_eq!(fixture.used_entry(RAM + 0x6000, 0), (0, 0));
    }

    #[test]
    fn out_of_range_pfns_are_rejected_without_losing_the_buffer() {
        let mut fixture = Fixture::new();
        let total_pages = RAM_SIZE / BALLOON_PAGE_SIZE;
        fixture.inflate(&[u32::try_from(total_pages).unwrap(), 0xffff_ffff]);
        assert!(fixture.run().inflate);
        assert_eq!(fixture.balloon.pages_inflated(), 0);
        assert_eq!(fixture.balloon.stats().pages_rejected, 2);
        assert_eq!(fixture.balloon.stats().free_bytes, RAM_SIZE);
        assert_eq!(fixture.balloon.stats().pages_accepted, 0);
    }

    #[test]
    fn stats_queue_reads_memfree_and_memtotal_and_requests_fresh_samples() {
        let mut fixture = Fixture::new();
        fixture.post_stats(7000, 9000);
        assert!(fixture.run().stats);
        // The first sample primes the queue and immediately asks for a current one.
        assert_eq!(fixture.balloon.stats().stats_reports, 1);
        assert_eq!(fixture.balloon.stats().stats_requests, 1);
        assert_eq!(fixture.balloon.stats().guest_memfree, Some(7000));
        assert_eq!(fixture.balloon.stats().guest_memtotal, Some(9000));
        // The driver refills the buffer; it is read and held, not completed.
        fixture.post_stats(6000, 9000);
        assert!(!fixture.run().stats);
        assert_eq!(fixture.balloon.stats().stats_reports, 2);
        assert_eq!(fixture.balloon.stats().stats_requests, 1);
        assert_eq!(fixture.balloon.stats().guest_memfree, Some(6000));
        // An inflate makes the next poll complete the held buffer and ask for a new sample.
        fixture.inflate(&[RAM_PFN + 0x10]);
        let completion = fixture.run();
        assert!(completion.inflate);
        assert!(completion.stats);
        assert_eq!(fixture.balloon.stats().stats_requests, 2);
    }

    #[test]
    fn reset_clears_pages_counters_and_reprimes_stats() {
        let mut balloon = VirtioBalloon::new(RAM_SIZE);
        let memory = SystemMemory::new(RAM, RAM_SIZE);
        assert!(balloon.inflate_page(&memory, RAM_PFN + 0x10));
        assert!(balloon.inflate_page(&memory, RAM_PFN + 0x11));
        balloon.stats.guest_memfree = Some(123);
        assert_eq!(balloon.pages_inflated(), 2);
        balloon.reset();
        assert_eq!(balloon.pages_inflated(), 0);
        assert_eq!(balloon.inflated_bytes(), 0);
        assert_eq!(balloon.stats().free_bytes, RAM_SIZE);
        assert_eq!(balloon.stats().total_bytes, RAM_SIZE);
        assert!(balloon.wants_stats());
    }
}
