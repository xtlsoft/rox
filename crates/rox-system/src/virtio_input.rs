//! virtio-input event and status queue processing.
//!
//! The transport registers live in [rox_devices::VirtioMmio]; this module owns the two
//! split virtqueues and the host-side event stream. Queue 0 carries `struct
//! virtio_input_event` records from the device to the guest: the driver posts empty 8-byte
//! buffers, the device copies one event into each and completes it with `len = 8`. Queue 1
//! carries status events from the guest (LED and sound updates), which this model consumes
//! and records but does not otherwise act on.
//!
//! Events are queued by the host frontend with [VirtioInput::push] or the typed helpers
//! ([VirtioInput::push_key], [VirtioInput::push_rel], [VirtioInput::push_abs]). The typed
//! helpers append the `EV_SYN/SYN_REPORT` separator themselves, so an evdev client sees one
//! complete event frame. The machine polls the queue (there is no host-side interrupt) and
//! forwards the transport's used-ring interrupt to the GIC.
//!
//! The device never drops an event because the guest has not posted buffers yet: pending
//! events wait in this structure and are delivered as soon as the event queue has an
//! available chain. [MAX_PENDING_EVENTS] bounds the host allocation if no driver ever reads.

use std::collections::VecDeque;

use rox_devices::{INPUT_EVENT_LEN, VirtioQueueState};

use crate::memory::SystemMemory;

/// Descriptor flag: the next descriptor in the chain is at `next`.
const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: the device writes this buffer.
const VRING_DESC_F_WRITE: u16 = 2;
/// Descriptor flag: indirect descriptor table (not negotiated).
const VRING_DESC_F_INDIRECT: u16 = 4;

/// EV_SYN event type.
pub const EV_SYN: u16 = 0x00;
/// EV_KEY event type.
pub const EV_KEY: u16 = 0x01;
/// EV_REL event type.
pub const EV_REL: u16 = 0x02;
/// EV_ABS event type.
pub const EV_ABS: u16 = 0x03;
/// EV_MSC event type (accepted from the guest's status queue).
pub const EV_MSC: u16 = 0x04;
/// EV_LED event type.
pub const EV_LED: u16 = 0x11;

/// SYN_REPORT event code.
pub const SYN_REPORT: u16 = 0x00;
/// LED_NUML event code.
pub const LED_NUML: u16 = 0x00;
/// LED_CAPSL event code.
pub const LED_CAPSL: u16 = 0x01;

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

/// Largest number of events buffered while the guest has not posted event buffers.
pub const MAX_PENDING_EVENTS: usize = 4096;

/// One `struct virtio_input_event`: type, code and signed value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputEvent {
    /// Event type (EV_*).
    pub event_type: u16,
    /// Event code (KEY_*, REL_*, ABS_*, ...).
    pub code: u16,
    /// Event value (1/0 for keys, a delta or an absolute coordinate).
    pub value: i32,
}

impl InputEvent {
    /// An event record.
    pub const fn new(event_type: u16, code: u16, value: i32) -> Self {
        InputEvent {
            event_type,
            code,
            value,
        }
    }

    /// Little-endian wire form (8 bytes).
    pub fn to_le_bytes(self) -> [u8; INPUT_EVENT_LEN as usize] {
        let mut bytes = [0u8; INPUT_EVENT_LEN as usize];
        bytes[0..2].copy_from_slice(&self.event_type.to_le_bytes());
        bytes[2..4].copy_from_slice(&self.code.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.value.to_le_bytes());
        bytes
    }

    /// Decode the little-endian wire form.
    pub fn from_le_bytes(bytes: [u8; INPUT_EVENT_LEN as usize]) -> Self {
        InputEvent {
            event_type: u16::from_le_bytes([bytes[0], bytes[1]]),
            code: u16::from_le_bytes([bytes[2], bytes[3]]),
            value: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        }
    }
}

/// Counters for one virtio-input device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputStats {
    /// Events accepted from the host frontend.
    pub events_queued: u64,
    /// Event records written to guest buffers.
    pub events_delivered: u64,
    /// Status records consumed from the guest's status queue.
    pub status_events: u64,
    /// Malformed chains or buffers that were consumed without delivering an event.
    pub errors: u64,
}

/// A host-side virtio-input event source.
#[derive(Debug, Default)]
pub struct VirtioInput {
    pending: VecDeque<InputEvent>,
    stats: InputStats,
    last_status: Option<InputEvent>,
}

impl VirtioInput {
    /// An input device with no pending events.
    pub fn new() -> Self {
        Self::default()
    }

    /// Queue one raw event record.
    ///
    /// Returns false when the pending queue is full; the event is dropped and counted.
    pub fn push(&mut self, event: InputEvent) -> bool {
        if self.pending.len() >= MAX_PENDING_EVENTS {
            self.stats.errors = self.stats.errors.wrapping_add(1);
            return false;
        }
        self.pending.push_back(event);
        self.stats.events_queued = self.stats.events_queued.wrapping_add(1);
        true
    }

    /// Queue one EV_KEY frame: the key event followed by EV_SYN/SYN_REPORT.
    pub fn push_key(&mut self, code: u16, value: i32) -> bool {
        let key = self.push(InputEvent::new(EV_KEY, code, value));
        let sync = self.push(InputEvent::new(EV_SYN, SYN_REPORT, 0));
        key && sync
    }

    /// Queue one EV_REL frame: the relative delta followed by EV_SYN/SYN_REPORT.
    pub fn push_rel(&mut self, code: u16, value: i32) -> bool {
        let rel = self.push(InputEvent::new(EV_REL, code, value));
        let sync = self.push(InputEvent::new(EV_SYN, SYN_REPORT, 0));
        rel && sync
    }

    /// Queue one EV_ABS frame: the absolute coordinate followed by EV_SYN/SYN_REPORT.
    pub fn push_abs(&mut self, code: u16, value: i32) -> bool {
        let abs = self.push(InputEvent::new(EV_ABS, code, value));
        let sync = self.push(InputEvent::new(EV_SYN, SYN_REPORT, 0));
        abs && sync
    }

    /// Queue one raw key/button record without the trailing synchronisation event.
    pub fn push_raw_key(&mut self, code: u16, value: i32) -> bool {
        self.push(InputEvent::new(EV_KEY, code, value))
    }

    /// Number of events still waiting for a guest buffer.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Counters for this device.
    pub const fn stats(&self) -> InputStats {
        self.stats
    }

    /// The last status event received from the guest (LED/sound update).
    pub const fn last_status(&self) -> Option<InputEvent> {
        self.last_status
    }

    /// Forget pending events and counters (device or machine reset).
    pub fn reset(&mut self) {
        self.pending.clear();
        self.stats = InputStats::default();
        self.last_status = None;
    }
}

/// Whether the event and status queue produced used-ring entries during one poll.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct InputCompletion {
    /// At least one event buffer was completed.
    pub events: bool,
    /// At least one status buffer was completed.
    pub status: bool,
}

/// Host-side progress through the two virtio-input queues.
#[derive(Debug, Default)]
pub(crate) struct VirtioInputQueue {
    event_last_avail: u16,
    event_used: u16,
    status_last_avail: u16,
    status_used: u16,
}

impl VirtioInputQueue {
    /// An empty queue-progress record.
    pub(crate) const fn new() -> Self {
        VirtioInputQueue {
            event_last_avail: 0,
            event_used: 0,
            status_last_avail: 0,
            status_used: 0,
        }
    }

    /// Forget queue progress after a reset.
    pub(crate) fn reset(&mut self) {
        self.event_last_avail = 0;
        self.event_used = 0;
        self.status_last_avail = 0;
        self.status_used = 0;
    }

    /// Service every available chain in both queues.
    ///
    /// Event buffers are only consumed while an event is pending, so the driver's posted
    /// buffers stay owned by the guest until the device has something to say. The result
    /// tells the caller which queue needs its used-ring interrupt.
    pub(crate) fn process(
        &mut self,
        memory: &SystemMemory,
        event_queue: Option<&VirtioQueueState>,
        status_queue: Option<&VirtioQueueState>,
        input: &mut VirtioInput,
    ) -> InputCompletion {
        let mut completion = InputCompletion::default();
        if let Some(queue) = event_queue
            && queue_valid(queue)
        {
            completion.events = self.process_events(memory, queue, input);
        }
        if let Some(queue) = status_queue
            && queue_valid(queue)
        {
            completion.status = self.process_status(memory, queue, input);
        }
        completion
    }

    fn process_events(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        input: &mut VirtioInput,
    ) -> bool {
        let mut completed = false;
        while !input.pending.is_empty() {
            let Some((head, next)) = peek_avail(memory, queue, self.event_last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                input.stats.errors = input.stats.errors.wrapping_add(1);
                break;
            };
            let event = *input.pending.front().expect("checked non-empty");
            let written = write_event(memory, &chain, &event.to_le_bytes());
            let len = if written { INPUT_EVENT_LEN } else { 0 };
            if !written {
                input.stats.errors = input.stats.errors.wrapping_add(1);
            }
            if !complete(memory, queue, &mut self.event_used, head, len) {
                break;
            }
            input.pending.pop_front();
            self.event_last_avail = next;
            if written {
                input.stats.events_delivered = input.stats.events_delivered.wrapping_add(1);
            }
            completed = true;
        }
        completed
    }

    fn process_status(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        input: &mut VirtioInput,
    ) -> bool {
        let mut completed = false;
        loop {
            let Some((head, next)) = peek_avail(memory, queue, self.status_last_avail) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                input.stats.errors = input.stats.errors.wrapping_add(1);
                break;
            };
            if let Some(event) = read_event(memory, &chain) {
                input.stats.status_events = input.stats.status_events.wrapping_add(1);
                if matches!(event.event_type, EV_LED | EV_MSC) {
                    input.last_status = Some(event);
                }
            } else {
                input.stats.errors = input.stats.errors.wrapping_add(1);
            }
            if !complete(memory, queue, &mut self.status_used, head, 0) {
                break;
            }
            self.status_last_avail = next;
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

/// Copy one event into the first writable bytes of the chain.
///
/// Linux posts exactly one 8-byte writable descriptor per event buffer. Spreading across
/// several writable descriptors keeps a hand-built chain working as well.
fn write_event(memory: &SystemMemory, chain: &[Descriptor], event: &[u8; 8]) -> bool {
    let mut offset = 0usize;
    for descriptor in chain
        .iter()
        .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE != 0)
    {
        if offset >= event.len() {
            break;
        }
        let len = (descriptor.len as usize).min(event.len() - offset);
        if write_ram(memory, descriptor.addr, &event[offset..offset + len]).is_err() {
            return false;
        }
        offset += len;
    }
    offset == event.len()
}

fn read_event(memory: &SystemMemory, chain: &[Descriptor]) -> Option<InputEvent> {
    let mut bytes = [0u8; 8];
    let mut offset = 0usize;
    for descriptor in chain
        .iter()
        .filter(|descriptor| descriptor.flags & VRING_DESC_F_WRITE == 0)
    {
        if offset >= bytes.len() {
            break;
        }
        let len = (descriptor.len as usize).min(bytes.len() - offset);
        read_ram(memory, descriptor.addr, &mut bytes[offset..offset + len]).ok()?;
        offset += len;
    }
    (offset == bytes.len()).then(|| InputEvent::from_le_bytes(bytes))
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
        event: VirtioQueueState,
        status: VirtioQueueState,
        next_event: u16,
        next_status: u16,
        input: VirtioInput,
        state: VirtioInputQueue,
    }

    impl Fixture {
        fn new() -> Self {
            let mut memory = SystemMemory::new(RAM, 0x10_0000);
            memory.ram_mut().write(RAM, &[0u8; 0x100]).unwrap();
            let event = VirtioQueueState {
                num: u32::from(QUEUE_NUM),
                ready: true,
                desc: RAM + 0x1000,
                driver: RAM + 0x2000,
                device: RAM + 0x3000,
                align: 0,
                pfn: 0,
            };
            let status = VirtioQueueState {
                num: u32::from(QUEUE_NUM),
                ready: true,
                desc: RAM + 0x4000,
                driver: RAM + 0x5000,
                device: RAM + 0x6000,
                align: 0,
                pfn: 0,
            };
            Fixture {
                memory,
                event,
                status,
                next_event: 0,
                next_status: 0,
                input: VirtioInput::new(),
                state: VirtioInputQueue::default(),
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

        fn post_events(&mut self, buffers: &[(u64, u32)]) {
            for (addr, len) in buffers {
                Self::post(
                    &mut self.memory,
                    &self.event,
                    &mut self.next_event,
                    &[(*addr, *len, VRING_DESC_F_WRITE)],
                );
            }
        }

        fn post_status(&mut self, addr: u64, len: u32) {
            Self::post(
                &mut self.memory,
                &self.status,
                &mut self.next_status,
                &[(addr, len, 0)],
            );
        }

        fn run(&mut self) -> InputCompletion {
            self.state.process(
                &self.memory,
                Some(&self.event),
                Some(&self.status),
                &mut self.input,
            )
        }

        fn read(&self, addr: u64, len: usize) -> Vec<u8> {
            let mut bytes = vec![0u8; len];
            self.memory.ram().read(addr, &mut bytes).unwrap();
            bytes
        }

        fn used_entry(&self, base: u64, index: u16) -> (u32, u32) {
            let entry = self.read(base + 4 + u64::from(index) * 8, 8);
            (
                u32::from_le_bytes(entry[0..4].try_into().unwrap()),
                u32::from_le_bytes(entry[4..8].try_into().unwrap()),
            )
        }
    }

    #[test]
    fn pending_events_wait_for_driver_buffers_then_complete_in_order() {
        let mut fixture = Fixture::new();
        assert!(fixture.input.push_key(KEY_A, 1));
        assert_eq!(fixture.input.pending(), 2);
        // No driver buffers yet: the device must not consume the event.
        assert_eq!(fixture.run(), InputCompletion::default());
        assert_eq!(fixture.input.pending(), 2);

        fixture.post_events(&[(RAM + 0x8_0000, 8), (RAM + 0x8_0100, 8)]);
        let completion = fixture.run();
        assert_eq!(
            completion,
            InputCompletion {
                events: true,
                status: false
            }
        );
        assert_eq!(fixture.input.pending(), 0);
        assert_eq!(fixture.input.stats().events_delivered, 2);
        assert_eq!(
            InputEvent::from_le_bytes(fixture.read(RAM + 0x8_0000, 8).try_into().unwrap()),
            InputEvent::new(EV_KEY, KEY_A, 1)
        );
        assert_eq!(
            InputEvent::from_le_bytes(fixture.read(RAM + 0x8_0100, 8).try_into().unwrap()),
            InputEvent::new(EV_SYN, SYN_REPORT, 0)
        );
        // Used ring: one entry per event, both reporting the full 8-byte record.
        assert_eq!(fixture.used_entry(RAM + 0x3000, 0), (0, 8));
        assert_eq!(fixture.used_entry(RAM + 0x3000, 1), (1, 8));
        assert_eq!(fixture.read(RAM + 0x3002, 2), [2, 0]);
        // No more pending events, so a second poll is a no-op.
        assert!(!fixture.run().events);
    }

    #[test]
    fn status_queue_consumes_led_records_and_reports_the_last_one() {
        let mut fixture = Fixture::new();
        let record = InputEvent::new(EV_LED, LED_CAPSL, 1).to_le_bytes();
        fixture
            .memory
            .ram_mut()
            .write(RAM + 0x8_0200, &record)
            .unwrap();
        fixture.post_status(RAM + 0x8_0200, 8);
        let completion = fixture.run();
        assert!(completion.status);
        assert!(!completion.events);
        assert_eq!(fixture.input.stats().status_events, 1);
        assert_eq!(
            fixture.input.last_status(),
            Some(InputEvent::new(EV_LED, LED_CAPSL, 1))
        );
        assert_eq!(fixture.read(RAM + 0x6002, 2), [1, 0]);
    }

    #[test]
    fn short_or_malformed_event_buffers_are_consumed_and_counted() {
        let mut fixture = Fixture::new();
        fixture.input.push_raw_key(KEY_B, 0);
        fixture.post_events(&[(RAM + 0x8_0000, 4)]);
        assert!(fixture.run().events);
        assert_eq!(fixture.input.pending(), 0);
        assert_eq!(fixture.input.stats().events_delivered, 0);
        assert_eq!(fixture.input.stats().errors, 1);
        assert_eq!(fixture.used_entry(RAM + 0x3000, 0), (0, 0));

        // A descriptor table outside RAM must not panic; the queue stays quiescent.
        let mut broken = Fixture::new();
        broken.input.push_raw_key(KEY_A, 1);
        broken.post_events(&[(RAM + 0x8_0000, 8)]);
        broken.event.desc = 0xffff_ffff_ffff_fff0;
        assert!(!broken.run().events);
        assert_eq!(broken.input.pending(), 1);
    }

    #[test]
    fn typed_helpers_emit_the_synchronisation_event_and_reset_clears_state() {
        let mut input = VirtioInput::new();
        assert!(input.push_rel(REL_X, -4));
        assert!(input.push_abs(ABS_Y, 100));
        assert_eq!(input.stats().events_queued, 4);
        // Fill and drain once so reset has something to clear.
        let mut fixture = Fixture::new();
        fixture.input = input;
        fixture.post_events(&[(RAM + 0x8_0000, 8), (RAM + 0x8_0100, 8)]);
        fixture.post_events(&[(RAM + 0x8_0200, 8), (RAM + 0x8_0300, 8)]);
        assert!(fixture.run().events);
        assert_eq!(fixture.input.pending(), 0);
        assert!(fixture.input.last_status().is_none());
        fixture.input.reset();
        assert_eq!(fixture.input.stats(), InputStats::default());
        assert_eq!(fixture.input.pending(), 0);
    }
}
