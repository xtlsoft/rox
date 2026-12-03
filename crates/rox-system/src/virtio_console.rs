//! virtio-console multiport request processing with a host-stdio backend.
//!
//! The transport registers live in [rox_devices::VirtioMmio]; this module owns the split
//! virtqueues, the virtio-console control protocol and the host byte stream. The device is
//! a single-port multiport console: queue 0 is the port's receive queue (host -> guest),
//! queue 1 its transmit queue (guest -> host), queue 2 the device-to-guest control queue
//! and queue 3 the guest-to-device control queue.
//!
//! # Protocol
//!
//! After the guest posts control receive buffers and sends `DEVICE_READY`, the device
//! answers the guest's `PORT_READY` for port 0 with `CONSOLE_PORT`, `PORT_NAME` and
//! `PORT_OPEN` control messages. Data is only moved while the guest has reported the port
//! open with `PORT_OPEN`; host bytes queue in [HostConsole] until the guest provides a
//! receive buffer. This is the same ordering QEMU's virtio-serial device uses, so Linux's
//! `virtio_console` driver creates `hvc0` and the host-stdio backend can be its peer.
//!
//! The host backend is non-blocking in the device poll: stdin is drained by a small reader
//! thread into a channel, and stdout writes are best-effort. A test or embedding caller can
//! instead use [HostConsole::new] and [HostConsole::push_input], keeping the guest's output
//! in memory.

use core::fmt;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::mpsc::{self, Receiver};

use rox_devices::{CONSOLE_QUEUE_COUNT, VirtioQueueState};

use crate::memory::SystemMemory;

/// Descriptor flag: the next descriptor in the chain is at 'next'.
const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: the device writes this buffer.
const VRING_DESC_F_WRITE: u16 = 2;
/// Descriptor flag: indirect descriptor table (not negotiated).
const VRING_DESC_F_INDIRECT: u16 = 4;

// Event values are the UAPI numbers from `include/uapi/linux/virtio_console.h`:
// DEVICE_READY = 0, PORT_ADD = 1, PORT_REMOVE = 2, PORT_READY = 3, CONSOLE_PORT = 4,
// RESIZE = 5, PORT_OPEN = 6, PORT_NAME = 7. They are deliberately *not* the
// feature-bit values.
/// virtio-console control event: the guest is ready for control traffic.
const VIRTIO_CONSOLE_DEVICE_READY: u16 = 0;
/// virtio-console control event: add a port.
const VIRTIO_CONSOLE_PORT_ADD: u16 = 1;
/// virtio-console control event: remove a port.
const VIRTIO_CONSOLE_PORT_REMOVE: u16 = 2;
/// virtio-console control event: the guest finished adding a port.
const VIRTIO_CONSOLE_PORT_READY: u16 = 3;
/// virtio-console control event: the port is a console.
const VIRTIO_CONSOLE_CONSOLE_PORT: u16 = 4;
/// virtio-console control event: host-side port connection state.
const VIRTIO_CONSOLE_PORT_OPEN: u16 = 6;
/// virtio-console control event: human-readable port name.
const VIRTIO_CONSOLE_PORT_NAME: u16 = 7;

/// Size of `struct virtio_console_control`.
const CONTROL_HEADER_LEN: usize = 8;
/// Largest control payload accepted from the guest, bounding host allocations.
const MAX_CONTROL_BYTES: usize = 256;
/// Largest console byte buffer retained while the guest has no receive buffer.
const MAX_PENDING_INPUT: usize = 64 * 1024;
/// Largest captured host output when no writer is installed (test/diagnostic mode).
const MAX_CAPTURED_OUTPUT: usize = 4 * 1024 * 1024;

/// Counters for the console device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConsoleStats {
    /// Bytes moved from the host to the guest.
    pub bytes_in: u64,
    /// Bytes moved from the guest to the host.
    pub bytes_out: u64,
    /// Control messages received from the guest.
    pub control_messages: u64,
    /// Receive-queue buffers completed.
    pub rx_frames: u64,
    /// Transmit-queue buffers completed.
    pub tx_frames: u64,
    /// Whether the guest reported the port open.
    pub guest_connected: bool,
}

/// A host byte stream attached to the console port.
///
/// [HostConsole::stdio] wires the process's stdin/stdout through a reader thread, so the
/// device poll never blocks on host input. [HostConsole::new] leaves both ends in memory:
/// [HostConsole::push_input] queues host bytes and [HostConsole::output] returns what the
/// guest wrote.
pub struct HostConsole {
    input: VecDeque<u8>,
    output: Vec<u8>,
    rx: Option<Receiver<Vec<u8>>>,
    writer: Option<Box<dyn Write + Send>>,
    stats: ConsoleStats,
}

impl Default for HostConsole {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for HostConsole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostConsole")
            .field("input_pending", &self.input.len())
            .field("captured_output", &self.output.len())
            .field("has_reader", &self.rx.is_some())
            .field("has_writer", &self.writer.is_some())
            .field("stats", &self.stats)
            .finish()
    }
}

impl HostConsole {
    /// An in-memory console with no host reader or writer.
    pub fn new() -> Self {
        HostConsole {
            input: VecDeque::new(),
            output: Vec::new(),
            rx: None,
            writer: None,
            stats: ConsoleStats::default(),
        }
    }

    /// A console backed by the process's stdin and stdout.
    pub fn stdio() -> std::io::Result<Self> {
        let (sender, receiver) = mpsc::channel();
        std::thread::Builder::new()
            .name("rox-console-stdin".into())
            .spawn(move || {
                let stdin = std::io::stdin();
                let mut stdin = stdin.lock();
                let mut buffer = [0u8; 512];
                loop {
                    match stdin.read(&mut buffer) {
                        Ok(0) => break,
                        Ok(len) => {
                            if sender.send(buffer[..len].to_vec()).is_err() {
                                break;
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })?;
        let mut console = HostConsole::new();
        console.rx = Some(receiver);
        console.writer = Some(Box::new(std::io::stdout()));
        Ok(console)
    }

    /// A console reading from an arbitrary blocking reader and writing to an arbitrary
    /// writer. The reader is drained by a background thread.
    pub fn with_reader<R: Read + Send + 'static, W: Write + Send + 'static>(
        reader: R,
        writer: W,
    ) -> Self {
        let (sender, receiver) = mpsc::channel();
        std::thread::Builder::new()
            .name("rox-console-reader".into())
            .spawn(move || {
                let mut reader = reader;
                let mut buffer = [0u8; 512];
                loop {
                    match reader.read(&mut buffer) {
                        Ok(0) => break,
                        Ok(len) => {
                            if sender.send(buffer[..len].to_vec()).is_err() {
                                break;
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })
            .ok();
        let mut console = HostConsole::new();
        console.rx = Some(receiver);
        console.writer = Some(Box::new(writer));
        console
    }

    /// Queue host bytes for the guest.
    pub fn push_input(&mut self, bytes: &[u8]) {
        let room = MAX_PENDING_INPUT.saturating_sub(self.input.len());
        self.input.extend(bytes.iter().take(room).copied());
    }

    /// Number of host bytes waiting for a guest receive buffer.
    pub fn input_pending(&self) -> usize {
        self.input.len()
    }

    /// Bytes the guest wrote when no writer is installed.
    pub fn output(&self) -> &[u8] {
        &self.output
    }

    /// Take the captured guest output.
    pub fn take_output(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.output)
    }

    /// Counters for the console.
    pub const fn stats(&self) -> ConsoleStats {
        self.stats
    }

    /// Drain the host reader and flush any accumulated output.
    pub fn poll_host(&mut self) {
        let mut chunks = Vec::new();
        if let Some(receiver) = &self.rx {
            while let Ok(chunk) = receiver.try_recv() {
                chunks.push(chunk);
            }
        }
        for chunk in chunks {
            self.push_input(&chunk);
        }
    }

    fn take_input(&mut self, max: usize) -> Vec<u8> {
        let len = max.min(self.input.len());
        self.input.drain(..len).collect()
    }

    fn write_output(&mut self, bytes: &[u8]) {
        self.stats.bytes_out = self.stats.bytes_out.wrapping_add(bytes.len() as u64);
        if let Some(writer) = &mut self.writer {
            let _ = writer.write_all(bytes);
            let _ = writer.flush();
            return;
        }
        self.output.extend_from_slice(bytes);
        if self.output.len() > MAX_CAPTURED_OUTPUT {
            let excess = self.output.len() - MAX_CAPTURED_OUTPUT;
            self.output.drain(..excess);
        }
    }
}

/// One split-virtqueue descriptor.
#[derive(Clone, Copy, Debug)]
struct Descriptor {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

/// Host-side cursor for one queue.
#[derive(Clone, Copy, Debug, Default)]
struct Ring {
    last_avail: u16,
    used_idx: u16,
}

/// Host-side progress through the four multiport console queues.
#[derive(Debug, Default)]
pub(crate) struct VirtioConsoleQueue {
    rings: [Ring; CONSOLE_QUEUE_COUNT as usize],
    processed: u64,
    device_ready: bool,
    port_ready: bool,
    port_added: bool,
    guest_connected: bool,
    pending_control: VecDeque<Vec<u8>>,
    stats: ConsoleStats,
}

impl VirtioConsoleQueue {
    /// Forget queue progress and protocol state after a reset.
    pub(crate) fn reset(&mut self) {
        self.rings = [Ring::default(); CONSOLE_QUEUE_COUNT as usize];
        self.processed = 0;
        self.device_ready = false;
        self.port_ready = false;
        self.port_added = false;
        self.guest_connected = false;
        self.pending_control.clear();
        self.stats = ConsoleStats::default();
    }

    /// Counters for the console.
    pub(crate) const fn stats(&self) -> ConsoleStats {
        self.stats
    }

    /// Service every queue the driver has made available.
    ///
    /// Returns true when at least one used-ring entry was written, so the caller can raise
    /// the used-ring interrupt.
    pub(crate) fn process(
        &mut self,
        memory: &SystemMemory,
        queues: &[VirtioQueueState; CONSOLE_QUEUE_COUNT as usize],
        console: &mut HostConsole,
    ) -> bool {
        let mut completed = false;
        // The guest announces itself on the control transmit queue. Process that first so
        // PORT_ADD and the port handshake can use control receive buffers posted earlier in
        // the same poll.
        if queue_valid(&queues[3]) {
            completed |= self.control_transmit(memory, &queues[3], console);
        }
        if queue_valid(&queues[2]) {
            completed |= self.control_receive(memory, &queues[2]);
        }
        if queue_valid(&queues[0]) {
            completed |= self.data_receive(memory, &queues[0], console);
        }
        if queue_valid(&queues[1]) {
            completed |= self.data_transmit(memory, &queues[1], console);
        }
        self.stats.guest_connected = self.guest_connected;
        if std::env::var_os("ROX_CONSOLE_TRACE").is_some()
            && (completed || !self.pending_control.is_empty())
        {
            eprintln!(
                "CONSOLE queues ready={:?} pending_control={} connected={} stats={:?}",
                queues.iter().map(|queue| queue.ready).collect::<Vec<_>>(),
                self.pending_control.len(),
                self.guest_connected,
                self.stats
            );
        }
        completed
    }

    fn data_receive(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        console: &mut HostConsole,
    ) -> bool {
        if !self.guest_connected {
            return false;
        }
        let mut completed = false;
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.rings[0].last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                break;
            };
            let capacity: usize = chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
                .map(|descriptor| descriptor.len as usize)
                .sum();
            if capacity == 0 {
                // A malformed empty chain would otherwise pin the receive queue forever.
                if !complete(memory, queue, &mut self.rings[0], head, 0) {
                    break;
                }
                completed = true;
                continue;
            }
            let bytes = console.take_input(capacity);
            if bytes.is_empty() {
                // Leave the buffer pending until the host produces data.
                break;
            }
            let mut offset = 0usize;
            for descriptor in chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
            {
                if offset >= bytes.len() {
                    break;
                }
                let len = usize::try_from(descriptor.len)
                    .unwrap_or(0)
                    .min(bytes.len() - offset);
                if write_ram(memory, descriptor.addr, &bytes[offset..offset + len]).is_err() {
                    break;
                }
                offset += len;
            }
            if !complete(memory, queue, &mut self.rings[0], head, offset as u32) {
                break;
            }
            self.stats.bytes_in = self.stats.bytes_in.wrapping_add(offset as u64);
            self.stats.rx_frames = self.stats.rx_frames.wrapping_add(1);
            self.rings[0].last_avail = next;
            self.processed = self.processed.wrapping_add(1);
            completed = true;
        }
        completed
    }

    fn data_transmit(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        console: &mut HostConsole,
    ) -> bool {
        let mut completed = false;
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.rings[1].last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                break;
            };
            let mut data = Vec::new();
            let mut ok = true;
            for descriptor in chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE == 0)
            {
                let len = usize::try_from(descriptor.len).unwrap_or(0);
                if data.len().saturating_add(len) > 1024 * 1024 {
                    ok = false;
                    break;
                }
                let start = data.len();
                data.resize(start + len, 0);
                if read_ram(memory, descriptor.addr, &mut data[start..]).is_err() {
                    ok = false;
                    break;
                }
            }
            if ok && !data.is_empty() {
                console.write_output(&data);
                self.stats.bytes_out = self.stats.bytes_out.wrapping_add(data.len() as u64);
                self.stats.tx_frames = self.stats.tx_frames.wrapping_add(1);
            }
            if !complete(memory, queue, &mut self.rings[1], head, 0) {
                break;
            }
            self.rings[1].last_avail = next;
            self.processed = self.processed.wrapping_add(1);
            completed = true;
        }
        completed
    }

    fn control_transmit(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        _console: &mut HostConsole,
    ) -> bool {
        let mut completed = false;
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.rings[3].last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                break;
            };
            let mut message = Vec::new();
            for descriptor in chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE == 0)
            {
                let len = usize::try_from(descriptor.len).unwrap_or(0);
                if message.len().saturating_add(len) > MAX_CONTROL_BYTES {
                    break;
                }
                let start = message.len();
                message.resize(start + len, 0);
                if read_ram(memory, descriptor.addr, &mut message[start..]).is_err() {
                    message.clear();
                    break;
                }
            }
            let len = message.len() as u32;
            self.handle_control(&message);
            if !complete(memory, queue, &mut self.rings[3], head, len) {
                break;
            }
            self.rings[3].last_avail = next;
            self.processed = self.processed.wrapping_add(1);
            completed = true;
        }
        completed
    }

    fn control_receive(&mut self, memory: &SystemMemory, queue: &VirtioQueueState) -> bool {
        let mut completed = false;
        while let Some(message) = self.pending_control.pop_front() {
            let Some((head, next)) = peek_avail(memory, queue, self.rings[2].last_avail) else {
                if std::env::var_os("ROX_CONSOLE_TRACE").is_some() {
                    eprintln!(
                        "CONSOLE control rx blocked: no avail (last={} num={})",
                        self.rings[2].last_avail, queue.num
                    );
                }
                self.pending_control.push_front(message);
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                self.pending_control.push_front(message);
                break;
            };
            let capacity: usize = chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
                .map(|descriptor| descriptor.len as usize)
                .sum();
            if capacity < message.len() {
                self.pending_control.push_front(message);
                break;
            }
            let mut offset = 0usize;
            let mut ok = true;
            for descriptor in chain
                .iter()
                .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
            {
                if offset >= message.len() {
                    break;
                }
                let len = usize::try_from(descriptor.len)
                    .unwrap_or(0)
                    .min(message.len() - offset);
                if write_ram(memory, descriptor.addr, &message[offset..offset + len]).is_err() {
                    ok = false;
                    break;
                }
                offset += len;
            }
            if !ok {
                self.pending_control.push_front(message);
                break;
            }
            if !complete(memory, queue, &mut self.rings[2], head, offset as u32) {
                self.pending_control.push_front(message);
                break;
            }
            self.rings[2].last_avail = next;
            self.processed = self.processed.wrapping_add(1);
            completed = true;
        }
        completed
    }

    fn handle_control(&mut self, message: &[u8]) {
        if message.len() < CONTROL_HEADER_LEN {
            return;
        }
        let id = u32::from_le_bytes(message[0..4].try_into().unwrap());
        let event = u16::from_le_bytes(message[4..6].try_into().unwrap());
        let value = u16::from_le_bytes(message[6..8].try_into().unwrap());
        self.stats.control_messages = self.stats.control_messages.wrapping_add(1);
        if std::env::var_os("ROX_CONSOLE_TRACE").is_some() {
            eprintln!(
                "CONSOLE control id={id} event={event} value={value} device_ready={} port_added={} port_ready={} connected={}",
                self.device_ready, self.port_added, self.port_ready, self.guest_connected
            );
        }
        match event {
            VIRTIO_CONSOLE_DEVICE_READY => {
                if value != 0 && !self.device_ready {
                    self.device_ready = true;
                    // Like QEMU, advertise every port once the device is ready.
                    self.queue_control(0, VIRTIO_CONSOLE_PORT_ADD, 1);
                    self.port_added = true;
                }
            }
            VIRTIO_CONSOLE_PORT_READY => {
                if id == 0 && value != 0 && self.port_added && !self.port_ready {
                    self.port_ready = true;
                    self.queue_control(0, VIRTIO_CONSOLE_CONSOLE_PORT, 1);
                    let name = b"console\0";
                    let mut message = control_message(0, VIRTIO_CONSOLE_PORT_NAME, 1);
                    message.extend_from_slice(name);
                    self.pending_control.push_back(message);
                    self.queue_control(0, VIRTIO_CONSOLE_PORT_OPEN, 1);
                }
            }
            VIRTIO_CONSOLE_PORT_OPEN => {
                if id == 0 {
                    self.guest_connected = value != 0;
                }
            }
            VIRTIO_CONSOLE_PORT_REMOVE => {
                if id == 0 {
                    self.port_added = false;
                    self.port_ready = false;
                    self.guest_connected = false;
                }
            }
            _ => {}
        }
    }

    fn queue_control(&mut self, id: u32, event: u16, value: u16) {
        self.pending_control
            .push_back(control_message(id, event, value));
    }
}

fn control_message(id: u32, event: u16, value: u16) -> Vec<u8> {
    let mut message = Vec::with_capacity(CONTROL_HEADER_LEN);
    message.extend_from_slice(&id.to_le_bytes());
    message.extend_from_slice(&event.to_le_bytes());
    message.extend_from_slice(&value.to_le_bytes());
    message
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
    // Reject a head outside the descriptor table before walking it.
    if u32::from(head) >= queue.num {
        return None;
    }
    Some((head, last_avail.wrapping_add(1)))
}

fn complete(
    memory: &SystemMemory,
    queue: &VirtioQueueState,
    ring: &mut Ring,
    head: u16,
    written: u32,
) -> bool {
    let used_slot = u64::from(ring.used_idx % queue.num as u16);
    let entry = queue.device.wrapping_add(4 + used_slot * 8);
    if write_u32(memory, entry, u32::from(head)).is_err()
        || write_u32(memory, entry + 4, written).is_err()
    {
        return false;
    }
    ring.used_idx = ring.used_idx.wrapping_add(1);
    write_u16(memory, queue.device.wrapping_add(2), ring.used_idx).is_ok()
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
    use rox_devices::VirtioQueueState;

    const RAM: u64 = 0x4000_0000;
    const QUEUE_NUM: u16 = 8;

    struct Queue {
        state: VirtioQueueState,
        next_avail: u16,
    }

    impl Queue {
        fn new(base: u64) -> Self {
            Queue {
                state: VirtioQueueState {
                    num: u32::from(QUEUE_NUM),
                    ready: true,
                    desc: base,
                    driver: base + 0x1000,
                    device: base + 0x2000,
                    align: 0,
                    pfn: 0,
                },
                next_avail: 0,
            }
        }

        fn post(&mut self, memory: &SystemMemory, descriptors: &[(u64, u32, bool)]) {
            assert!(descriptors.len() <= usize::from(QUEUE_NUM));
            let start = self.next_avail % QUEUE_NUM;
            for (index, (addr, len, write)) in descriptors.iter().enumerate() {
                let slot = (u32::from(start) + index as u32) % u32::from(QUEUE_NUM);
                let mut entry = [0u8; 16];
                entry[0..8].copy_from_slice(&addr.to_le_bytes());
                entry[8..12].copy_from_slice(&len.to_le_bytes());
                let mut flags = if *write { VRING_DESC_F_WRITE } else { 0 };
                if index + 1 < descriptors.len() {
                    flags |= VRING_DESC_F_NEXT;
                }
                entry[12..14].copy_from_slice(&flags.to_le_bytes());
                entry[14..16]
                    .copy_from_slice(&(((slot + 1) % u32::from(QUEUE_NUM)) as u16).to_le_bytes());
                memory
                    .ram()
                    .write(self.state.desc + u64::from(slot) * 16, &entry)
                    .unwrap();
            }
            let slot = (self.next_avail % QUEUE_NUM) as u64;
            memory
                .ram()
                .write(self.state.driver + 4 + slot * 2, &start.to_le_bytes())
                .unwrap();
            self.next_avail = self.next_avail.wrapping_add(1);
            memory
                .ram()
                .write(self.state.driver + 2, &self.next_avail.to_le_bytes())
                .unwrap();
        }

        fn used(&self, memory: &SystemMemory) -> (u32, u32) {
            let mut idx = [0u8; 2];
            memory.ram().read(self.state.device + 2, &mut idx).unwrap();
            let idx = u16::from_le_bytes(idx);
            assert!(idx > 0);
            let slot = u64::from((idx - 1) % QUEUE_NUM);
            let mut entry = [0u8; 8];
            memory
                .ram()
                .read(self.state.device + 4 + slot * 8, &mut entry)
                .unwrap();
            (
                u32::from_le_bytes(entry[0..4].try_into().unwrap()),
                u32::from_le_bytes(entry[4..8].try_into().unwrap()),
            )
        }
    }

    struct Fixture {
        memory: SystemMemory,
        console: HostConsole,
        queue: VirtioConsoleQueue,
        q: [Queue; 4],
    }

    impl Fixture {
        fn new() -> Self {
            let base = RAM + 0x10_0000;
            Fixture {
                memory: SystemMemory::new(RAM, 0x80_0000),
                console: HostConsole::new(),
                queue: VirtioConsoleQueue::default(),
                q: [
                    Queue::new(base),
                    Queue::new(base + 0x10_0000),
                    Queue::new(base + 0x20_0000),
                    Queue::new(base + 0x30_0000),
                ],
            }
        }

        fn states(&self) -> [VirtioQueueState; 4] {
            [
                self.q[0].state,
                self.q[1].state,
                self.q[2].state,
                self.q[3].state,
            ]
        }

        fn process(&mut self) {
            let states = self.states();
            self.queue.process(&self.memory, &states, &mut self.console);
        }

        fn send_control(&mut self, message: &[u8]) {
            let addr = RAM + 0x1000;
            self.memory.ram().write(addr, message).unwrap();
            self.q[3].post(&self.memory, &[(addr, message.len() as u32, false)]);
            self.process();
        }

        fn post_control_rx(&mut self, addr: u64, len: u32) {
            self.q[2].post(&self.memory, &[(addr, len, true)]);
        }

        fn post_data_rx(&mut self, addr: u64, len: u32) {
            self.q[0].post(&self.memory, &[(addr, len, true)]);
        }

        fn post_data_tx(&mut self, addr: u64, len: u32) {
            self.q[1].post(&self.memory, &[(addr, len, false)]);
        }

        fn read_used(&self, queue: usize, addr: u64, len: usize) -> Vec<u8> {
            let (_, used) = self.q[queue].used(&self.memory);
            assert!(used as usize >= len);
            self.read_buffer(addr, len)
        }

        fn read_buffer(&self, addr: u64, len: usize) -> Vec<u8> {
            let mut data = vec![0u8; len];
            self.memory.ram().read(addr, &mut data).unwrap();
            data
        }

        fn used_idx(&self, queue: usize) -> u16 {
            let mut idx = [0u8; 2];
            self.memory
                .ram()
                .read(self.q[queue].state.device + 2, &mut idx)
                .unwrap();
            u16::from_le_bytes(idx)
        }
    }

    #[test]
    fn multiport_handshake_adds_console_port_and_opens_it() {
        let mut fixture = Fixture::new();
        fixture.post_control_rx(RAM + 0x2000, 256);
        let ready = control_message(0xffff_ffff, VIRTIO_CONSOLE_DEVICE_READY, 1);
        fixture.send_control(&ready);
        assert_eq!(fixture.q[2].used(&fixture.memory).1, 8);
        let add = fixture.read_used(2, RAM + 0x2000, 8);
        assert_eq!(
            add,
            control_message(0, VIRTIO_CONSOLE_PORT_ADD, 1),
            "DEVICE_READY must be answered with PORT_ADD"
        );

        fixture.post_control_rx(RAM + 0x2400, 256);
        fixture.post_control_rx(RAM + 0x2500, 256);
        fixture.post_control_rx(RAM + 0x2600, 256);
        let port_ready = control_message(0, VIRTIO_CONSOLE_PORT_READY, 1);
        fixture.send_control(&port_ready);
        let console = fixture.read_used(2, RAM + 0x2400, 8);
        assert_eq!(console, control_message(0, VIRTIO_CONSOLE_CONSOLE_PORT, 1));
        assert_eq!(fixture.used_idx(2), 4, "console/name/open messages");
        let name = fixture.read_buffer(RAM + 0x2500, 20);
        assert_eq!(
            &name[..8],
            &control_message(0, VIRTIO_CONSOLE_PORT_NAME, 1)[..]
        );
        assert_eq!(&name[8..16], b"console\0");
        let open = fixture.read_buffer(RAM + 0x2600, 8);
        assert_eq!(open, control_message(0, VIRTIO_CONSOLE_PORT_OPEN, 1));
        assert!(fixture.queue.port_ready);
    }

    #[test]
    fn host_input_waits_for_a_receive_buffer_and_guest_output_reaches_the_host() {
        let mut fixture = Fixture::new();
        fixture.post_control_rx(RAM + 0x2000, 256);
        fixture.send_control(&control_message(
            0xffff_ffff,
            VIRTIO_CONSOLE_DEVICE_READY,
            1,
        ));
        fixture.post_control_rx(RAM + 0x2400, 256);
        fixture.send_control(&control_message(0, VIRTIO_CONSOLE_PORT_READY, 1));
        fixture.send_control(&control_message(0, VIRTIO_CONSOLE_PORT_OPEN, 1));

        fixture.console.push_input(b"hello from host");
        assert_eq!(fixture.console.input_pending(), 15);
        fixture.process();
        assert_eq!(fixture.console.input_pending(), 15, "no receive buffer yet");

        fixture.post_data_rx(RAM + 0x3000, 64);
        fixture.process();
        assert_eq!(
            fixture.q[0].used(&fixture.memory).1,
            15,
            "receive buffer must be completed with the host bytes"
        );
        assert_eq!(fixture.read_used(0, RAM + 0x3000, 15), b"hello from host");
        assert_eq!(fixture.console.input_pending(), 0);

        let addr = RAM + 0x4000;
        fixture.memory.ram().write(addr, b"guest says hi").unwrap();
        fixture.q[1].post(&fixture.memory, &[(addr, 13, false)]);
        fixture.process();
        assert_eq!(fixture.console.output(), b"guest says hi");
        assert_eq!(fixture.queue.stats().bytes_in, 15);
        assert_eq!(fixture.queue.stats().bytes_out, 13);
        assert_eq!(fixture.console.stats().bytes_out, 13);
    }

    #[test]
    fn host_reader_thread_feeds_the_console_input() {
        use std::io::Write;

        let (mut writer, reader) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut console = HostConsole::with_reader(reader, std::io::sink());
        writer.write_all(b"host bytes").unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while console.input_pending() == 0 && std::time::Instant::now() < deadline {
            console.poll_host();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(console.input_pending(), 10);
        assert_eq!(console.take_input(10), b"host bytes");
    }

    #[test]
    fn malformed_control_messages_complete_without_panicking() {
        let mut fixture = Fixture::new();
        let addr = RAM + 0x1000;
        fixture.memory.ram().write(addr, &[1, 2]).unwrap();
        fixture.q[3].post(&fixture.memory, &[(addr, 2, false)]);
        fixture.post_data_tx(addr, 2);
        fixture.process();
        assert_eq!(fixture.queue.stats().control_messages, 0);
        assert_eq!(fixture.q[3].used(&fixture.memory).1, 2);
    }
}
