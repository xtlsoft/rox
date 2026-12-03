//! virtio entropy device request processing.
//!
//! The transport registers live in [rox_devices::VirtioMmio]; this module owns the single
//! request virtqueue and the pseudo-random byte source. A driver posts writable buffers and
//! kicks the queue; the device fills every writable descriptor with entropy and completes
//! the chain with the number of bytes written. There is no device-specific config space.
//!
//! The byte source is a SplitMix64 stream seeded from the host's `/dev/urandom` when it is
//! available (falling back to the wall clock and process id). It is an emulated device model,
//! not a cryptographic service: tests can pin the seed with [VirtioRng::with_seed] so a guest
//! read is reproducible.

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};

use rox_devices::VirtioQueueState;

use crate::memory::SystemMemory;

/// Descriptor flag: the next descriptor in the chain is at `next`.
const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: the device writes this buffer.
const VRING_DESC_F_WRITE: u16 = 2;
/// Descriptor flag: indirect descriptor table (not negotiated).
const VRING_DESC_F_INDIRECT: u16 = 4;

/// Largest number of entropy bytes the device produces for one request.
///
/// Linux asks for a few dozen bytes per `/dev/hwrng` read; the bound stops a malformed chain
/// from making the device generate an unbounded amount of data.
const MAX_REQUEST_BYTES: usize = 1024 * 1024;
/// Scratch buffer used to move entropy into guest RAM.
const FILL_CHUNK: usize = 4096;

/// Counters for the entropy device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RngStats {
    /// Request chains completed.
    pub requests: u64,
    /// Entropy bytes delivered to the guest.
    pub bytes: u64,
    /// Chains rejected before completion (malformed rings or descriptors).
    pub errors: u64,
}

/// A deterministic SplitMix64 byte stream.
#[derive(Clone, Debug)]
pub struct VirtioRng {
    state: u64,
}

impl Default for VirtioRng {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtioRng {
    /// A generator seeded from host entropy.
    pub fn new() -> Self {
        VirtioRng { state: host_seed() }
    }

    /// A generator with a caller-supplied seed (used by deterministic tests).
    pub const fn with_seed(seed: u64) -> Self {
        VirtioRng { state: seed }
    }

    /// Fill `bytes` from the stream.
    pub fn fill_bytes(&mut self, bytes: &mut [u8]) {
        let mut offset = 0;
        while offset < bytes.len() {
            let word = self.next_u64().to_le_bytes();
            let len = (bytes.len() - offset).min(8);
            bytes[offset..offset + len].copy_from_slice(&word[..len]);
            offset += len;
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
}

fn host_seed() -> u64 {
    static FALLBACK: AtomicU64 = AtomicU64::new(0x726f_782d_726e_6701);
    let mut seed = [0u8; 8];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut seed))
        .is_ok()
    {
        return u64::from_le_bytes(seed);
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let counter = FALLBACK.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    now ^ (u64::from(std::process::id()) << 32) ^ counter
}

/// Host-side progress through the entropy request queue.
#[derive(Debug, Default)]
pub(crate) struct VirtioRngQueue {
    last_avail: u16,
    used_idx: u16,
    processed: u64,
    stats: RngStats,
    /// Ring addresses the indices belong to (see `VirtioBlockQueue::rings`).
    rings: (u64, u64, u64),
}

impl VirtioRngQueue {
    /// Forget queue progress and counters after a reset.
    pub(crate) fn reset(&mut self) {
        self.last_avail = 0;
        self.used_idx = 0;
        self.processed = 0;
        self.stats = RngStats::default();
    }

    /// Number of request chains completed so far.
    pub(crate) const fn processed(&self) -> u64 {
        self.processed
    }

    /// Counters for the entropy device.
    pub(crate) const fn stats(&self) -> RngStats {
        self.stats
    }

    /// Service every chain the driver has made available.
    ///
    /// Returns true when at least one used-ring entry was written, so the caller can raise
    /// the used-ring interrupt.
    pub(crate) fn process(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        rng: &mut VirtioRng,
    ) -> bool {
        if !queue_valid(queue) {
            return false;
        }
        let rings = (queue.desc, queue.driver, queue.device);
        if rings != self.rings {
            // New rings: the driver reset the device (firmware handing it to the OS).
            self.last_avail = 0;
            self.used_idx = 0;
            self.rings = rings;
        }
        let mut completed = false;
        let mut buffer = [0u8; FILL_CHUNK];
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                self.stats.errors = self.stats.errors.wrapping_add(1);
                break;
            };
            let total: usize = chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
                .map(|descriptor| descriptor.len as usize)
                .sum::<usize>()
                .min(MAX_REQUEST_BYTES);
            if total == 0 {
                // A chain without a writable buffer still has to be consumed, otherwise the
                // queue stalls forever.
                if !complete(memory, queue, &mut self.used_idx, head, 0) {
                    break;
                }
                self.last_avail = next;
                self.processed = self.processed.wrapping_add(1);
                self.stats.requests = self.stats.requests.wrapping_add(1);
                completed = true;
                continue;
            }
            let mut written = 0usize;
            let mut ok = true;
            for descriptor in chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
            {
                if written >= total {
                    break;
                }
                let len = (descriptor.len as usize).min(total - written);
                let mut offset = 0usize;
                while offset < len {
                    let chunk = (len - offset).min(buffer.len());
                    rng.fill_bytes(&mut buffer[..chunk]);
                    if write_ram(memory, descriptor.addr + offset as u64, &buffer[..chunk]).is_err()
                    {
                        ok = false;
                        break;
                    }
                    offset += chunk;
                }
                if !ok {
                    break;
                }
                written += len;
            }
            if !ok {
                self.stats.errors = self.stats.errors.wrapping_add(1);
                break;
            }
            if !complete(memory, queue, &mut self.used_idx, head, written as u32) {
                break;
            }
            self.last_avail = next;
            self.processed = self.processed.wrapping_add(1);
            self.stats.requests = self.stats.requests.wrapping_add(1);
            self.stats.bytes = self.stats.bytes.wrapping_add(written as u64);
            completed = true;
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
    const QUEUE_NUM: u16 = 8;

    struct Fixture {
        memory: SystemMemory,
        queue: VirtioQueueState,
        next_avail: u16,
        rng: VirtioRng,
        state: VirtioRngQueue,
    }

    impl Fixture {
        fn new() -> Self {
            let mut memory = SystemMemory::new(RAM, 0x10_0000);
            let queue = VirtioQueueState {
                num: u32::from(QUEUE_NUM),
                ready: true,
                desc: RAM + 0x1000,
                driver: RAM + 0x2000,
                device: RAM + 0x3000,
                align: 0,
                pfn: 0,
            };
            memory.ram_mut().write(RAM, &[0u8; 0x100]).unwrap();
            Fixture {
                memory,
                queue,
                next_avail: 0,
                rng: VirtioRng::with_seed(1),
                state: VirtioRngQueue::default(),
            }
        }

        fn post(&mut self, buffers: &[(u64, u32)]) {
            assert!(buffers.len() <= usize::from(QUEUE_NUM));
            let start = self.next_avail % QUEUE_NUM;
            for (index, (addr, len)) in buffers.iter().enumerate() {
                let slot = (u32::from(start) + index as u32) % u32::from(QUEUE_NUM);
                let mut entry = [0u8; 16];
                entry[0..8].copy_from_slice(&addr.to_le_bytes());
                entry[8..12].copy_from_slice(&len.to_le_bytes());
                let mut flags = VRING_DESC_F_WRITE;
                if index + 1 < buffers.len() {
                    flags |= VRING_DESC_F_NEXT;
                    entry[14..16]
                        .copy_from_slice(&((start + 1 + index as u16) % QUEUE_NUM).to_le_bytes());
                }
                entry[12..14].copy_from_slice(&flags.to_le_bytes());
                self.memory
                    .ram_mut()
                    .write(self.queue.desc + u64::from(slot) * 16, &entry)
                    .unwrap();
            }
            let slot = u64::from(self.next_avail % QUEUE_NUM);
            self.memory
                .ram_mut()
                .write(
                    self.queue.driver + 4 + slot * 2,
                    &((u32::from(start) & 0xffff) as u16).to_le_bytes(),
                )
                .unwrap();
            self.next_avail = self.next_avail.wrapping_add(1);
            self.memory
                .ram_mut()
                .write(self.queue.driver + 2, &self.next_avail.to_le_bytes())
                .unwrap();
        }

        fn run(&mut self) -> bool {
            self.state.process(&self.memory, &self.queue, &mut self.rng)
        }

        fn read(&self, addr: u64, len: usize) -> Vec<u8> {
            let mut bytes = vec![0u8; len];
            self.memory.ram().read(addr, &mut bytes).unwrap();
            bytes
        }
    }

    #[test]
    fn request_fills_writable_buffers_and_advances_the_rings() {
        let mut fixture = Fixture::new();
        fixture.post(&[(RAM + 0x8_0000, 32), (RAM + 0x8_0100, 64)]);
        assert!(fixture.run());
        assert_eq!(fixture.state.stats().requests, 1);
        assert_eq!(fixture.state.stats().bytes, 96);
        let first = fixture.read(RAM + 0x8_0000, 32);
        let second = fixture.read(RAM + 0x8_0100, 64);
        assert!(first.iter().any(|byte| *byte != 0));
        assert_ne!(first.as_slice(), &second[..32]);
        let used = fixture.read(RAM + 0x3004, 4);
        assert_eq!(u32::from_le_bytes(used.try_into().unwrap()), 0);
        let used_len = fixture.read(RAM + 0x3008, 4);
        assert_eq!(u32::from_le_bytes(used_len.try_into().unwrap()), 96);
        let used_idx = fixture.read(RAM + 0x3002, 2);
        assert_eq!(u16::from_le_bytes(used_idx.try_into().unwrap()), 1);
        // No second kick: the queue is drained.
        assert!(!fixture.run());
    }

    #[test]
    fn a_seeded_stream_is_reproducible_and_pinned() {
        let mut first = Fixture::new();
        first.post(&[(RAM + 0x8_0000, 64)]);
        assert!(first.run());
        let bytes = first.read(RAM + 0x8_0000, 64);

        let mut second = Fixture::new();
        second.post(&[(RAM + 0x8_0000, 64)]);
        assert!(second.run());
        assert_eq!(bytes, second.read(RAM + 0x8_0000, 64));

        let mut other = VirtioRng::with_seed(2);
        let mut other_bytes = vec![0u8; 64];
        other.fill_bytes(&mut other_bytes);
        assert_ne!(bytes, other_bytes);
    }

    #[test]
    fn empty_and_malformed_chains_are_consumed_without_panicking() {
        let mut fixture = Fixture::new();
        fixture.post(&[(RAM + 0x8_0000, 0)]);
        assert!(fixture.run());
        assert_eq!(fixture.state.stats().requests, 1);
        assert_eq!(fixture.state.stats().bytes, 0);

        // A descriptor table entry outside RAM must not panic; the queue stays quiescent.
        let mut broken = Fixture::new();
        broken.post(&[(RAM + 0x8_0000, 8)]);
        broken.queue.desc = 0xffff_ffff_ffff_fff0;
        assert!(!broken.run());
        assert_eq!(broken.read(RAM + 0x3002, 2), [0, 0]);
    }

    #[test]
    fn unconfigured_queue_is_ignored() {
        let mut fixture = Fixture::new();
        fixture.queue.ready = false;
        fixture.post(&[(RAM + 0x8_0000, 8)]);
        assert!(!fixture.run());
        assert_eq!(fixture.state.stats(), RngStats::default());
    }
}
