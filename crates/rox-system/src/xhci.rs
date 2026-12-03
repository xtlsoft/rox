//! xHCI 1.0 USB host controller on the PCIe host bridge.
//!
//! Four USB 2.0 root-hub ports (plus four empty USB 3 ports), eight device slots, one interrupter with MSI-X (INTx
//! fallback), 32-byte contexts and 64-bit addressing. Commands: Enable/Disable Slot, Address
//! Device, Configure Endpoint, Evaluate Context, Reset/Stop Endpoint, Set TR Dequeue Pointer,
//! Reset Device, No-Op. Transfers: control (Setup/Data/Status TDs), bulk and interrupt
//! Normal TRBs; no isochronous or streams. Attached devices live in [`crate::usb`].
//!
//! Register writes only latch state and doorbells; rings are walked in
//! [PciFunction::poll], which has guest-RAM access for the DMA.

use std::any::Any;
use std::collections::VecDeque;
use std::time::Instant;

use rox_devices::{AccessSize, DmaMemory, PciFunction};

use crate::pcidev::PciConfig;
use crate::usb::{Setup, UsbDevice};

/// PCI IDs: the Red Hat/QEMU xHCI (drivers bind by class 0c/03/30).
pub const XHCI_VENDOR_ID: u16 = 0x1b36;
/// PCI device ID.
pub const XHCI_DEVICE_ID: u16 = 0x000d;
/// BAR 0 size.
pub const XHCI_BAR_SIZE: u32 = 0x1_0000;
/// Root-hub ports: 1..=4 are USB 2.0 (where the devices sit), 5..=8 empty USB 3.
pub const XHCI_PORTS: usize = 8;
const USB2_PORTS: u32 = 4;
const SLOTS: usize = 8;
const OP: u64 = 0x40;
const PORT_BASE: u64 = OP + 0x400;
const XECP: u64 = 0x500;
const RUNTIME: u64 = 0x1000;
const DOORBELLS: u64 = 0x2000;
const MSIX_TABLE: u32 = 0x3000;
const MSIX_PBA: u32 = 0x3800;

// TRB types.
const TRB_NORMAL: u32 = 1;
const TRB_SETUP: u32 = 2;
const TRB_DATA: u32 = 3;
const TRB_STATUS: u32 = 4;
const TRB_LINK: u32 = 6;
const TRB_EVENT_DATA: u32 = 7;
const TRB_NOOP: u32 = 8;
const EV_TRANSFER: u32 = 32;
const EV_COMMAND: u32 = 33;
const EV_PORT: u32 = 34;

// Completion codes.
const CC_SUCCESS: u32 = 1;
const CC_TRB_ERROR: u32 = 5;
const CC_STALL: u32 = 6;
const CC_NO_SLOTS: u32 = 9;
const CC_SLOT_NOT_ENABLED: u32 = 11;
const CC_SHORT: u32 = 13;
const CC_CONTEXT_STATE: u32 = 19;

const PORTSC_CCS: u32 = 1 << 0;
const PORTSC_PED: u32 = 1 << 1;
const PORTSC_PR: u32 = 1 << 4;
const PORTSC_PP: u32 = 1 << 9;
const PORTSC_CHANGE: u32 = 0x00fe_0000; // CSC PEC WRC OCC PRC PLC CEC
const PORTSC_CSC: u32 = 1 << 17;
const PORTSC_PRC: u32 = 1 << 21;

#[derive(Clone, Copy, Debug)]
struct Trb {
    param: u64,
    status: u32,
    control: u32,
}

impl Trb {
    const fn kind(&self) -> u32 {
        (self.control >> 10) & 0x3f
    }
    const fn cycle(&self) -> bool {
        self.control & 1 != 0
    }
    const fn ioc(&self) -> bool {
        self.control & (1 << 5) != 0
    }
    const fn isp(&self) -> bool {
        self.control & (1 << 2) != 0
    }
    const fn chain(&self) -> bool {
        self.control & (1 << 4) != 0
    }
    const fn idt(&self) -> bool {
        self.control & (1 << 6) != 0
    }
    const fn len(&self) -> usize {
        (self.status & 0x1_ffff) as usize
    }
}

fn read_trb(dma: &dyn DmaMemory, address: u64) -> Option<Trb> {
    let mut raw = [0u8; 16];
    dma.dma_read(address, &mut raw).then(|| Trb {
        param: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
        status: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
        control: u32::from_le_bytes(raw[12..16].try_into().unwrap()),
    })
}

/// A consumer position on a TRB ring.
#[derive(Clone, Copy, Debug, Default)]
struct Ring {
    dequeue: u64,
    cycle: bool,
}

impl Ring {
    /// The next TRB owned by the controller, following Link TRBs.
    fn peek(&mut self, dma: &dyn DmaMemory) -> Option<(u64, Trb)> {
        for _ in 0..4 {
            let trb = read_trb(dma, self.dequeue)?;
            if trb.cycle() != self.cycle {
                return None;
            }
            if trb.kind() == TRB_LINK {
                self.dequeue = trb.param & !0xf;
                if trb.control & 2 != 0 {
                    self.cycle = !self.cycle;
                }
                continue;
            }
            return Some((self.dequeue, trb));
        }
        None
    }

    fn advance(&mut self) {
        self.dequeue += 16;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Endpoint {
    /// 0 disabled, 1 running, 2 halted, 3 stopped.
    state: u32,
    ring: Ring,
    /// Doorbell rung (or transfers pending): walk the ring on the next poll.
    armed: bool,
}

#[derive(Debug, Default)]
struct Slot {
    enabled: bool,
    port: usize,
    context: u64,
    endpoints: [Endpoint; 32],
}

#[derive(Debug)]
struct Port {
    portsc: u32,
    device: Option<Box<dyn UsbDevice>>,
}

/// Counters for tests and diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XhciStats {
    /// Commands completed.
    pub commands: u64,
    /// Transfer events posted.
    pub transfers: u64,
    /// Interrupts signalled (MSI-X messages or INTx assertions).
    pub interrupts: u64,
}

/// The xHCI controller.
#[derive(Debug)]
pub struct Xhci {
    pci: PciConfig,
    usbcmd: u32,
    usbsts: u32,
    dnctrl: u32,
    crcr: u64,
    command_ring: Ring,
    command_kick: bool,
    dcbaap: u64,
    config: u32,
    ports: Vec<Port>,
    slots: Vec<Slot>,
    iman: u32,
    imod: u32,
    erstsz: u32,
    erstba: u64,
    erdp: u64,
    /// Event ring producer: segment index, TRB index, cycle state.
    ev_segment: u32,
    ev_index: u32,
    ev_cycle: bool,
    events: VecDeque<Trb>,
    kicked: bool,
    epoch: Instant,
    stats: XhciStats,
}

impl Xhci {
    /// A controller with empty ports.
    pub fn new() -> Self {
        let mut pci = PciConfig::new(XHCI_VENDOR_ID, XHCI_DEVICE_ID, 0x0c_03_30, 1);
        pci.add_bar(0, XHCI_BAR_SIZE);
        pci.add_msix(1, 0, MSIX_TABLE, MSIX_PBA);
        pci.set_byte(0x60, 0x30); // SBRN: USB 3.0 release
        pci.set_byte(0x61, 0x20); // FLADJ default
        let ports = (0..XHCI_PORTS)
            .map(|_| Port {
                portsc: PORTSC_PP | (5 << 5),
                device: None,
            })
            .collect();
        Xhci {
            pci,
            usbcmd: 0,
            usbsts: 1,
            dnctrl: 0,
            crcr: 0,
            command_ring: Ring::default(),
            command_kick: false,
            dcbaap: 0,
            config: 0,
            ports,
            slots: (0..=SLOTS).map(|_| Slot::default()).collect(),
            iman: 0,
            imod: 0,
            erstsz: 0,
            erstba: 0,
            erdp: 0,
            ev_segment: 0,
            ev_index: 0,
            ev_cycle: true,
            events: VecDeque::new(),
            kicked: false,
            epoch: Instant::now(),
            stats: XhciStats::default(),
        }
    }

    /// Plug `device` into root-hub port `port` (1-based). False when the port is taken.
    pub fn attach(&mut self, port: usize, device: Box<dyn UsbDevice>) -> bool {
        if port == 0 || port > USB2_PORTS as usize {
            return false;
        }
        let Some(p) = self.ports.get_mut(port - 1) else {
            return false;
        };
        if p.device.is_some() {
            return false;
        }
        p.device = Some(device);
        p.portsc = PORTSC_PP | PORTSC_CCS | PORTSC_CSC | (5 << 5);
        true
    }

    /// Run `f` on the first attached device of type `T`.
    pub fn device_mut<T: UsbDevice + 'static, R>(&mut self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let device = self.ports.iter_mut().find_map(|p| {
            p.device
                .as_mut()
                .and_then(|d| d.as_any_mut().downcast_mut::<T>())
        })?;
        let result = f(device);
        // Interrupt endpoints may now have data for a waiting transfer.
        self.kicked = true;
        Some(result)
    }

    /// Counters.
    pub const fn stats(&self) -> XhciStats {
        self.stats
    }

    fn running(&self) -> bool {
        self.usbcmd & 1 != 0
    }

    fn host_reset(&mut self) {
        self.usbcmd = 0;
        self.usbsts = 1;
        self.dnctrl = 0;
        self.crcr = 0;
        self.command_ring = Ring::default();
        self.dcbaap = 0;
        self.config = 0;
        self.iman = 0;
        self.imod = 0;
        self.erstsz = 0;
        self.erstba = 0;
        self.erdp = 0;
        self.ev_segment = 0;
        self.ev_index = 0;
        self.ev_cycle = true;
        self.events.clear();
        for slot in &mut self.slots {
            *slot = Slot::default();
        }
        for port in &mut self.ports {
            port.portsc = PORTSC_PP | (5 << 5);
            if let Some(device) = port.device.as_mut() {
                device.reset();
                port.portsc |= PORTSC_CCS | PORTSC_CSC | (5 << 5);
            }
        }
    }

    // ---- registers ----

    fn cap_read(offset: u64) -> u32 {
        match offset {
            0x00 => 0x0100_0040, // HCIVERSION 1.0, CAPLENGTH 0x40
            0x04 => (XHCI_PORTS as u32) << 24 | 1 << 8 | SLOTS as u32,
            0x08 => 0x0000_00f1, // ERST max 2^15, IST 1 frame
            0x0c => 0,
            0x10 => ((XECP / 4) as u32) << 16 | 1, // xECP, AC64
            0x14 => DOORBELLS as u32,
            0x18 => RUNTIME as u32,
            _ => 0,
        }
    }

    fn xecp_read(offset: u64) -> u32 {
        // Supported Protocol capabilities: USB 2.0 on ports 1..=4, USB 3.0 on ports 5..=8.
        let usb3 = XHCI_PORTS as u32 - USB2_PORTS;
        match offset {
            0x00 => 0x0200_0402,
            0x04 | 0x14 => u32::from_le_bytes(*b"USB "),
            0x08 => USB2_PORTS << 8 | 1,
            0x10 => 0x0300_0002,
            0x18 => usb3 << 8 | (USB2_PORTS + 1),
            _ => 0,
        }
    }

    fn reg_read32(&mut self, offset: u64) -> u32 {
        match offset {
            0x00..0x40 => Self::cap_read(offset),
            o if (OP..OP + 0x40).contains(&o) => match o - OP {
                0x00 => self.usbcmd,
                0x04 => self.usbsts,
                0x08 => 1,
                0x14 => self.dnctrl,
                0x18 => u32::from(!self.command_ring_idle()) << 3,
                0x1c => 0,
                0x30 => self.dcbaap as u32,
                0x34 => (self.dcbaap >> 32) as u32,
                0x38 => self.config,
                _ => 0,
            },
            o if (PORT_BASE..PORT_BASE + 0x10 * XHCI_PORTS as u64).contains(&o) => {
                let port = ((o - PORT_BASE) / 0x10) as usize;
                if (o - PORT_BASE).is_multiple_of(0x10) {
                    self.ports[port].portsc
                } else {
                    0
                }
            }
            o if (XECP..XECP + 0x20).contains(&o) => Self::xecp_read(o - XECP),
            o if o == RUNTIME => ((self.epoch.elapsed().as_nanos() / 125_000) & 0x3fff) as u32,
            o if (RUNTIME + 0x20..RUNTIME + 0x40).contains(&o) => match o - RUNTIME - 0x20 {
                0x00 => self.iman,
                0x04 => self.imod,
                0x08 => self.erstsz,
                0x10 => self.erstba as u32,
                0x14 => (self.erstba >> 32) as u32,
                0x18 => self.erdp as u32,
                0x1c => (self.erdp >> 32) as u32,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn command_ring_idle(&self) -> bool {
        !self.command_kick
    }

    fn reg_write32(&mut self, offset: u64, value: u32) {
        match offset {
            o if (OP..OP + 0x40).contains(&o) => match o - OP {
                0x00 => {
                    if value & 2 != 0 {
                        self.host_reset();
                        return;
                    }
                    let was = self.running();
                    self.usbcmd = value & 0x0000_3f0d;
                    if self.running() {
                        self.usbsts &= !1;
                        if !was {
                            for port in 0..XHCI_PORTS {
                                if self.ports[port].portsc & PORTSC_CHANGE != 0 {
                                    self.port_event(port);
                                }
                            }
                        }
                    } else {
                        self.usbsts |= 1;
                    }
                    self.kicked = true;
                }
                0x04 => {
                    // EINT, PCD, HSE, SRE are write-one-to-clear.
                    self.usbsts &= !(value & 0x041c);
                }
                0x14 => self.dnctrl = value,
                0x18 => {
                    if self.command_ring_idle() {
                        self.crcr = (self.crcr & !0xffff_ffff) | u64::from(value);
                        self.command_ring = Ring {
                            dequeue: self.crcr & !0x3f,
                            cycle: value & 1 != 0,
                        };
                    }
                }
                0x1c => {
                    if self.command_ring_idle() {
                        self.crcr = (self.crcr & 0xffff_ffff) | u64::from(value) << 32;
                        self.command_ring.dequeue = self.crcr & !0x3f;
                    }
                }
                0x30 => self.dcbaap = (self.dcbaap & !0xffff_ffff) | u64::from(value & !0x3f),
                0x34 => self.dcbaap = (self.dcbaap & 0xffff_ffff) | u64::from(value) << 32,
                0x38 => self.config = value & 0xff,
                _ => {}
            },
            o if (PORT_BASE..PORT_BASE + 0x10 * XHCI_PORTS as u64).contains(&o) => {
                let port = ((o - PORT_BASE) / 0x10) as usize;
                if (o - PORT_BASE).is_multiple_of(0x10) {
                    self.write_portsc(port, value);
                }
            }
            o if (RUNTIME + 0x20..RUNTIME + 0x40).contains(&o) => match o - RUNTIME - 0x20 {
                0x00 => {
                    let ip = self.iman & 1 & !(value & 1);
                    self.iman = ip | (value & 2);
                }
                0x04 => self.imod = value,
                0x08 => self.erstsz = value & 0xffff,
                0x10 => {
                    self.erstba = (self.erstba & !0xffff_ffff) | u64::from(value & !0x3f);
                    self.reset_event_ring();
                }
                0x14 => {
                    self.erstba = (self.erstba & 0xffff_ffff) | u64::from(value) << 32;
                    self.reset_event_ring();
                }
                0x18 => {
                    // EHB (bit 3) is write-one-to-clear.
                    let ehb = self.erdp & 8 & !(u64::from(value) & 8);
                    self.erdp = (self.erdp & !0xffff_ffff) | u64::from(value & !0xf) | ehb;
                    self.kicked = true;
                }
                0x1c => self.erdp = (self.erdp & 0xffff_ffff) | u64::from(value) << 32,
                _ => {}
            },
            o if (DOORBELLS..DOORBELLS + 4 * (SLOTS as u64 + 1)).contains(&o) => {
                let slot = ((o - DOORBELLS) / 4) as usize;
                if slot == 0 {
                    self.command_kick = true;
                } else {
                    let dci = (value & 0xff) as usize;
                    if (1..32).contains(&dci) && self.slots[slot].enabled {
                        self.slots[slot].endpoints[dci].armed = true;
                    }
                }
                self.kicked = true;
            }
            _ => {}
        }
    }

    fn write_portsc(&mut self, port: usize, value: u32) {
        let p = &mut self.ports[port];
        let mut sc = p.portsc;
        sc &= !(value & PORTSC_CHANGE);
        if value & PORTSC_PED != 0 {
            sc &= !PORTSC_PED;
        }
        if value & PORTSC_PP == 0 {
            // Port power off is not modelled: keep ports powered.
        }
        if value & (1 << 16) != 0 {
            sc = (sc & !(0xf << 5)) | (value & (0xf << 5));
        }
        sc = (sc & !(0xe << 24)) | (value & (0xe << 24)); // wake enables
        let mut event = false;
        if value & PORTSC_PR != 0 && sc & PORTSC_CCS != 0 {
            if let Some(device) = p.device.as_mut() {
                device.reset();
            }
            // Reset completes at once: enabled, U0, high speed.
            sc = (sc & !(0xf << 5) & !(0xf << 10)) | PORTSC_PED | PORTSC_PRC | (3 << 10);
            event = true;
        }
        p.portsc = sc;
        if event {
            self.port_event(port);
        }
    }

    fn port_event(&mut self, port: usize) {
        if self.running() {
            self.post(Trb {
                param: ((port as u64) + 1) << 24,
                status: CC_SUCCESS << 24,
                control: EV_PORT << 10,
            });
            self.usbsts |= 1 << 4; // PCD
        }
    }

    // ---- event ring ----

    fn reset_event_ring(&mut self) {
        self.ev_segment = 0;
        self.ev_index = 0;
        self.ev_cycle = true;
    }

    fn post(&mut self, trb: Trb) {
        self.events.push_back(trb);
        self.kicked = true;
    }

    fn erst_entry(&self, dma: &dyn DmaMemory, segment: u32) -> Option<(u64, u32)> {
        let mut raw = [0u8; 16];
        dma.dma_read(self.erstba + u64::from(segment) * 16, &mut raw)
            .then(|| {
                (
                    u64::from_le_bytes(raw[0..8].try_into().unwrap()) & !0x3f,
                    u32::from_le_bytes(raw[8..12].try_into().unwrap()) & 0xffff,
                )
            })
    }

    /// Write queued events to the guest's event ring; true when any was written.
    fn flush_events(&mut self, dma: &dyn DmaMemory) -> bool {
        if self.erstsz == 0 || self.erstba == 0 {
            return false;
        }
        let mut wrote = false;
        while let Some(event) = self.events.front().copied() {
            let Some((base, size)) = self.erst_entry(dma, self.ev_segment) else {
                break;
            };
            if size == 0 {
                break;
            }
            let address = base + u64::from(self.ev_index) * 16;
            // Next producer position, to detect a full ring (enqueue would reach ERDP).
            let (mut seg, mut idx) = (self.ev_segment, self.ev_index + 1);
            if idx >= size {
                idx = 0;
                seg = (seg + 1) % self.erstsz.max(1);
            }
            let next = self
                .erst_entry(dma, seg)
                .map_or(0, |(b, _)| b + u64::from(idx) * 16);
            if next == self.erdp & !0xf {
                break;
            }
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&event.param.to_le_bytes());
            raw[8..12].copy_from_slice(&event.status.to_le_bytes());
            let control = (event.control & !1) | u32::from(self.ev_cycle);
            raw[12..16].copy_from_slice(&control.to_le_bytes());
            if !dma.dma_write(address, &raw) {
                break;
            }
            self.events.pop_front();
            wrote = true;
            if seg == 0 && idx == 0 {
                self.ev_cycle = !self.ev_cycle;
            }
            self.ev_segment = seg;
            self.ev_index = idx;
        }
        if wrote {
            self.usbsts |= 1 << 3; // EINT
            self.erdp |= 8; // EHB
            if self.iman & 2 != 0 && self.usbcmd & 4 != 0 {
                if self.pci.raise_msix(0) {
                    // MSI-X: IP clears once the message is sent.
                    self.iman &= !1;
                } else {
                    self.iman |= 1;
                }
                self.stats.interrupts += 1;
            } else {
                self.iman |= 1;
            }
        }
        wrote
    }

    // ---- contexts ----

    fn ctx_read(dma: &dyn DmaMemory, address: u64) -> [u32; 8] {
        let mut raw = [0u8; 32];
        dma.dma_read(address, &mut raw);
        core::array::from_fn(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
    }

    fn ctx_write(dma: &dyn DmaMemory, address: u64, ctx: &[u32; 8]) {
        let mut raw = [0u8; 32];
        for (i, w) in ctx.iter().enumerate() {
            raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        dma.dma_write(address, &raw);
    }

    fn device_context(&self, dma: &dyn DmaMemory, slot: usize) -> u64 {
        let mut raw = [0u8; 8];
        dma.dma_read(self.dcbaap + slot as u64 * 8, &mut raw);
        u64::from_le_bytes(raw) & !0x3f
    }

    /// Mirror an endpoint's state and dequeue pointer into the output device context.
    fn sync_endpoint(&self, dma: &dyn DmaMemory, slot: usize, dci: usize) {
        let s = &self.slots[slot];
        if s.context == 0 {
            return;
        }
        let address = s.context + dci as u64 * 32;
        let mut ctx = Self::ctx_read(dma, address);
        let ep = s.endpoints[dci];
        ctx[0] = (ctx[0] & !7) | ep.state;
        let dq = ep.ring.dequeue | u64::from(ep.ring.cycle);
        ctx[2] = dq as u32;
        ctx[3] = (dq >> 32) as u32;
        Self::ctx_write(dma, address, &ctx);
    }

    fn set_slot_state(dma: &dyn DmaMemory, context: u64, state: u32, address: u32) {
        let mut ctx = Self::ctx_read(dma, context);
        ctx[3] = (state << 27) | (address & 0xff);
        Self::ctx_write(dma, context, &ctx);
    }

    // ---- commands ----

    fn command(&mut self, dma: &dyn DmaMemory, trb: &Trb) -> (u32, u32) {
        let slot = (trb.control >> 24) as usize;
        let kind = trb.kind();
        let slot_ok = (1..=SLOTS).contains(&slot) && self.slots[slot].enabled;
        match kind {
            9 => match (1..=SLOTS).find(|&s| !self.slots[s].enabled) {
                Some(s) => {
                    self.slots[s] = Slot {
                        enabled: true,
                        ..Slot::default()
                    };
                    (CC_SUCCESS, s as u32)
                }
                None => (CC_NO_SLOTS, 0),
            },
            10 if slot_ok => {
                self.slots[slot] = Slot::default();
                (CC_SUCCESS, slot as u32)
            }
            11 if slot_ok => {
                let input = trb.param & !0xf;
                let bsr = trb.control & (1 << 9) != 0;
                let slot_ctx = Self::ctx_read(dma, input + 32);
                let ep0 = Self::ctx_read(dma, input + 64);
                let port = ((slot_ctx[1] >> 16) & 0xff) as usize;
                if port == 0 || port > XHCI_PORTS || self.ports[port - 1].device.is_none() {
                    return (CC_TRB_ERROR, slot as u32);
                }
                let context = self.device_context(dma, slot);
                let s = &mut self.slots[slot];
                s.port = port;
                s.context = context;
                s.endpoints[1] = Endpoint {
                    state: 1,
                    ring: Ring {
                        dequeue: (u64::from(ep0[2]) | u64::from(ep0[3]) << 32) & !0xf,
                        cycle: ep0[2] & 1 != 0,
                    },
                    armed: false,
                };
                Self::ctx_write(dma, context, &slot_ctx);
                Self::ctx_write(dma, context + 32, &ep0);
                let (state, address) = if bsr { (1, 0) } else { (2, slot as u32) };
                Self::set_slot_state(dma, context, state, address);
                self.sync_endpoint(dma, slot, 1);
                (CC_SUCCESS, slot as u32)
            }
            12 if slot_ok => {
                let input = trb.param & !0xf;
                let context = self.slots[slot].context;
                if trb.control & (1 << 9) != 0 {
                    for dci in 2..32 {
                        self.slots[slot].endpoints[dci] = Endpoint::default();
                        self.sync_endpoint(dma, slot, dci);
                    }
                    Self::set_slot_state(dma, context, 2, slot as u32);
                    return (CC_SUCCESS, slot as u32);
                }
                let icc = Self::ctx_read(dma, input);
                let (drop, add) = (icc[0], icc[1]);
                for dci in 2..32 {
                    if drop & (1 << dci) != 0 {
                        self.slots[slot].endpoints[dci] = Endpoint::default();
                        self.sync_endpoint(dma, slot, dci);
                    }
                    if add & (1 << dci) != 0 {
                        let ep = Self::ctx_read(dma, input + 32 * (dci as u64 + 1));
                        Self::ctx_write(dma, context + 32 * dci as u64, &ep);
                        self.slots[slot].endpoints[dci] = Endpoint {
                            state: 1,
                            ring: Ring {
                                dequeue: (u64::from(ep[2]) | u64::from(ep[3]) << 32) & !0xf,
                                cycle: ep[2] & 1 != 0,
                            },
                            armed: false,
                        };
                        self.sync_endpoint(dma, slot, dci);
                    }
                }
                if add & 1 != 0 {
                    let mut new = Self::ctx_read(dma, input + 32);
                    let old = Self::ctx_read(dma, context);
                    new[3] = old[3];
                    Self::ctx_write(dma, context, &new);
                }
                Self::set_slot_state(dma, context, 3, slot as u32);
                (CC_SUCCESS, slot as u32)
            }
            13 if slot_ok => {
                let input = trb.param & !0xf;
                let icc = Self::ctx_read(dma, input);
                let context = self.slots[slot].context;
                if icc[1] & 2 != 0 {
                    // EP0 max packet size.
                    let new = Self::ctx_read(dma, input + 64);
                    let mut out = Self::ctx_read(dma, context + 32);
                    out[1] = (out[1] & 0xffff) | (new[1] & 0xffff_0000);
                    Self::ctx_write(dma, context + 32, &out);
                }
                if icc[1] & 1 != 0 {
                    let new = Self::ctx_read(dma, input + 32);
                    let mut out = Self::ctx_read(dma, context);
                    out[1] = (out[1] & !0xffff) | (new[1] & 0xffff);
                    out[2] = (out[2] & 0x003f_ffff) | (new[2] & 0xffc0_0000);
                    Self::ctx_write(dma, context, &out);
                }
                (CC_SUCCESS, slot as u32)
            }
            14..=16 if slot_ok => {
                let dci = ((trb.control >> 16) & 0x1f) as usize;
                if dci == 0 {
                    return (CC_TRB_ERROR, slot as u32);
                }
                let ep = &mut self.slots[slot].endpoints[dci];
                match kind {
                    14 => {
                        if ep.state != 2 {
                            return (CC_CONTEXT_STATE, slot as u32);
                        }
                        ep.state = 3;
                    }
                    15 => {
                        if ep.state == 0 {
                            return (CC_CONTEXT_STATE, slot as u32);
                        }
                        ep.state = 3;
                        ep.armed = false;
                    }
                    _ => {
                        if ep.state != 3 && ep.state != 2 {
                            return (CC_CONTEXT_STATE, slot as u32);
                        }
                        ep.ring = Ring {
                            dequeue: trb.param & !0xf,
                            cycle: trb.param & 1 != 0,
                        };
                        ep.state = 3;
                    }
                }
                self.sync_endpoint(dma, slot, dci);
                (CC_SUCCESS, slot as u32)
            }
            17 if slot_ok => {
                for dci in 2..32 {
                    self.slots[slot].endpoints[dci] = Endpoint::default();
                    self.sync_endpoint(dma, slot, dci);
                }
                let context = self.slots[slot].context;
                if let Some(device) = self.ports[self.slots[slot].port - 1].device.as_mut() {
                    device.reset();
                }
                Self::set_slot_state(dma, context, 1, 0);
                (CC_SUCCESS, slot as u32)
            }
            10..=17 => (CC_SLOT_NOT_ENABLED, slot as u32),
            23 => (CC_SUCCESS, 0),
            _ => (CC_TRB_ERROR, 0),
        }
    }

    fn process_commands(&mut self, dma: &dyn DmaMemory) {
        if !self.command_kick {
            return;
        }
        for _ in 0..64 {
            let mut ring = self.command_ring;
            let Some((address, trb)) = ring.peek(dma) else {
                self.command_ring = ring;
                self.command_kick = false;
                return;
            };
            ring.advance();
            self.command_ring = ring;
            let (code, slot) = self.command(dma, &trb);
            self.stats.commands += 1;
            self.post(Trb {
                param: address,
                status: code << 24,
                control: EV_COMMAND << 10 | slot << 24,
            });
        }
    }

    // ---- transfers ----

    fn transfer_event(&mut self, address: u64, code: u32, residual: usize, slot: usize, dci: usize) {
        self.stats.transfers += 1;
        self.post(Trb {
            param: address,
            status: code << 24 | (residual as u32 & 0xff_ffff),
            control: EV_TRANSFER << 10 | (dci as u32) << 16 | (slot as u32) << 24,
        });
    }

    /// Run one control TD (Setup [Data] Status) on EP0; false if the TD is not complete yet.
    fn control_td(&mut self, dma: &dyn DmaMemory, slot: usize) -> bool {
        let mut ring = self.slots[slot].endpoints[1].ring;
        let Some((setup_at, setup_trb)) = ring.peek(dma) else {
            return false;
        };
        if setup_trb.kind() != TRB_SETUP {
            // Stray TRB (No-Op, Event Data, ...): consume it.
            ring.advance();
            self.slots[slot].endpoints[1].ring = ring;
            if setup_trb.ioc() {
                self.transfer_event(setup_at, CC_SUCCESS, 0, slot, 1);
            }
            return true;
        }
        ring.advance();
        let mut trbs = vec![(setup_at, setup_trb)];
        loop {
            let Some((at, trb)) = ring.peek(dma) else {
                return false; // the driver is still writing the TD
            };
            ring.advance();
            trbs.push((at, trb));
            if trb.kind() == TRB_STATUS {
                break;
            }
            if trbs.len() > 64 {
                break;
            }
        }
        self.slots[slot].endpoints[1].ring = ring;
        let setup = Setup::from_u64(setup_trb.param);
        // Gather the OUT data stage.
        let mut out = Vec::new();
        for (_, trb) in &trbs[1..] {
            if (trb.kind() == TRB_DATA || trb.kind() == TRB_NORMAL) && !setup.is_in() {
                let mut buf = vec![0u8; trb.len()];
                if trb.idt() {
                    let bytes = trb.param.to_le_bytes();
                    let n = buf.len().min(8);
                    buf[..n].copy_from_slice(&bytes[..n]);
                } else {
                    dma.dma_read(trb.param, &mut buf);
                }
                out.extend_from_slice(&buf);
            }
        }
        let port = self.slots[slot].port;
        let result = match self.ports.get_mut(port.wrapping_sub(1)).and_then(|p| p.device.as_mut()) {
            Some(device) => device.control(setup, &out),
            None => Err(()),
        };
        let mut data = match result {
            Ok(data) => data,
            Err(()) => {
                // STALL: report it on the last TRB, halt EP0 until Reset Endpoint.
                let (at, _) = *trbs.last().unwrap();
                self.slots[slot].endpoints[1].state = 2;
                self.sync_endpoint(dma, slot, 1);
                self.transfer_event(at, CC_STALL, 0, slot, 1);
                return true;
            }
        };
        data.truncate(usize::from(setup.length));
        // EDK2 sets IOC on the Setup TRB too and waits for both first- and last-TRB events.
        if setup_trb.ioc() {
            self.transfer_event(setup_at, CC_SUCCESS, 0, slot, 1);
        }
        let mut offset = 0usize;
        for (at, trb) in &trbs[1..] {
            match trb.kind() {
                TRB_DATA | TRB_NORMAL => {
                    let len = trb.len();
                    let (done, code) = if setup.is_in() {
                        let n = len.min(data.len().saturating_sub(offset));
                        dma.dma_write(trb.param, &data[offset..offset + n]);
                        offset += n;
                        (n, if n < len { CC_SHORT } else { CC_SUCCESS })
                    } else {
                        (len, CC_SUCCESS)
                    };
                    if trb.ioc() || (code == CC_SHORT && trb.isp()) {
                        self.transfer_event(*at, code, len - done, slot, 1);
                    }
                }
                TRB_STATUS => {
                    if trb.ioc() {
                        self.transfer_event(*at, CC_SUCCESS, 0, slot, 1);
                    }
                }
                TRB_EVENT_DATA if trb.ioc() => {
                    self.transfer_event(trb.param, CC_SUCCESS, 0, slot, 1);
                }
                _ => {}
            }
        }
        true
    }

    /// Walk a bulk/interrupt ring; false when the endpoint waits for device data (NAK).
    fn normal_td(&mut self, dma: &dyn DmaMemory, slot: usize, dci: usize) -> bool {
        let mut ring = self.slots[slot].endpoints[dci].ring;
        let Some((at, trb)) = ring.peek(dma) else {
            return false;
        };
        let ep = (dci / 2) as u8;
        let dir_in = dci % 2 == 1;
        let port = self.slots[slot].port;
        let Some(device) = self.ports.get_mut(port.wrapping_sub(1)).and_then(|p| p.device.as_mut()) else {
            return false;
        };
        match trb.kind() {
            TRB_NORMAL => {
                let len = trb.len();
                let (done, code) = if dir_in {
                    let Some(data) = device.data_in(ep, len) else {
                        self.slots[slot].endpoints[dci].ring = ring;
                        return false;
                    };
                    dma.dma_write(trb.param, &data);
                    (data.len(), if data.len() < len { CC_SHORT } else { CC_SUCCESS })
                } else {
                    let mut buf = vec![0u8; len];
                    if trb.idt() {
                        let bytes = trb.param.to_le_bytes();
                        let n = len.min(8);
                        buf[..n].copy_from_slice(&bytes[..n]);
                    } else {
                        dma.dma_read(trb.param, &mut buf);
                    }
                    if device.data_out(ep, &buf) {
                        (len, CC_SUCCESS)
                    } else {
                        (0, CC_STALL)
                    }
                };
                ring.advance();
                if code == CC_STALL {
                    self.slots[slot].endpoints[dci].ring = ring;
                    self.slots[slot].endpoints[dci].state = 2;
                    self.sync_endpoint(dma, slot, dci);
                    self.transfer_event(at, CC_STALL, len, slot, dci);
                    return false;
                }
                if code == CC_SHORT {
                    // Skip the rest of a chained TD; the short-packet event completes it.
                    let mut chain = trb.chain();
                    while chain {
                        match ring.peek(dma) {
                            Some((_, next)) => {
                                ring.advance();
                                chain = next.chain();
                            }
                            None => break,
                        }
                    }
                    self.transfer_event(at, CC_SHORT, len - done, slot, dci);
                } else if trb.ioc() {
                    self.transfer_event(at, CC_SUCCESS, 0, slot, dci);
                }
            }
            TRB_EVENT_DATA => {
                ring.advance();
                if trb.ioc() {
                    self.transfer_event(trb.param, CC_SUCCESS, 0, slot, dci);
                }
            }
            _ => {
                // No-Op and anything unexpected: consume.
                ring.advance();
                if trb.ioc() || trb.kind() != TRB_NOOP {
                    let code = if trb.kind() == TRB_NOOP { CC_SUCCESS } else { CC_TRB_ERROR };
                    self.transfer_event(at, code, 0, slot, dci);
                }
            }
        }
        self.slots[slot].endpoints[dci].ring = ring;
        true
    }

    fn process_transfers(&mut self, dma: &dyn DmaMemory) {
        for slot in 1..=SLOTS {
            if !self.slots[slot].enabled {
                continue;
            }
            for dci in 1..32 {
                let ep = self.slots[slot].endpoints[dci];
                if !ep.armed || ep.state != 1 {
                    continue;
                }
                let mut progressed = false;
                for _ in 0..128 {
                    let more = if dci == 1 {
                        self.control_td(dma, slot)
                    } else {
                        self.normal_td(dma, slot, dci)
                    };
                    if !more {
                        break;
                    }
                    progressed = true;
                }
                if progressed {
                    self.sync_endpoint(dma, slot, dci);
                }
                // Control and OUT endpoints disarm once drained; IN endpoints stay armed so
                // a NAKed transfer completes when the device gets data.
                let state = self.slots[slot].endpoints[dci].state;
                let mut ring = self.slots[slot].endpoints[dci].ring;
                let pending = ring.peek(dma).is_some();
                if state != 1 || !pending {
                    self.slots[slot].endpoints[dci].armed = false;
                }
            }
        }
    }
}

impl Default for Xhci {
    fn default() -> Self {
        Self::new()
    }
}

impl PciFunction for Xhci {
    fn config_read(&mut self, reg: u16, size: AccessSize) -> u64 {
        self.pci.config_read(reg, size)
    }

    fn config_write(&mut self, reg: u16, size: AccessSize, value: u64) {
        self.pci.config_write(reg, size, value);
    }

    fn mmio_read(&mut self, address: u64, size: AccessSize) -> Option<u64> {
        let (bar, offset) = self.pci.decode(address, size.bytes())?;
        if let Some(value) = self.pci.msix_read(bar, offset, size) {
            return Some(value);
        }
        let aligned = offset & !3;
        let mut value = u64::from(self.reg_read32(aligned)) >> ((offset & 3) * 8);
        if size == AccessSize::U64 {
            value |= u64::from(self.reg_read32(aligned + 4)) << 32;
        }
        Some(value & size.mask())
    }

    fn mmio_write(&mut self, address: u64, size: AccessSize, value: u64) -> bool {
        let Some((bar, offset)) = self.pci.decode(address, size.bytes()) else {
            return false;
        };
        if self.pci.msix_write(bar, offset, size, value) {
            return true;
        }
        match size {
            AccessSize::U64 => {
                self.reg_write32(offset, value as u32);
                self.reg_write32(offset + 4, (value >> 32) as u32);
            }
            AccessSize::U32 => self.reg_write32(offset, value as u32),
            _ => {
                // Sub-word writes: merge into the containing register.
                let aligned = offset & !3;
                let shift = (offset & 3) * 8;
                let old = u64::from(self.reg_read32(aligned));
                let mask = size.mask() << shift;
                let merged = (old & !mask) | ((value << shift) & mask);
                self.reg_write32(aligned, merged as u32);
            }
        }
        true
    }

    fn set_slot(&mut self, slot: u8) {
        self.pci.set_slot(slot);
    }

    fn reset(&mut self) {
        self.pci.reset();
        self.host_reset();
    }

    fn disable_msix(&mut self) {
        self.pci.disable_msix();
    }

    fn irq_level(&self) -> bool {
        !self.pci.msix_enabled()
            && !self.pci.intx_disabled()
            && self.iman & 3 == 3
            && self.usbcmd & 4 != 0
    }

    fn poll(&mut self, dma: &dyn DmaMemory) {
        let armed = self
            .slots
            .iter()
            .any(|s| s.endpoints.iter().any(|e| e.armed));
        if !(self.kicked || armed) || !self.pci.bus_master() {
            return;
        }
        self.kicked = false;
        if self.running() {
            self.process_commands(dma);
            self.process_transfers(dma);
        }
        if !self.events.is_empty() {
            self.flush_events(dma);
            if !self.events.is_empty() {
                self.kicked = true;
            }
        }
    }

    fn take_msi(&mut self) -> Option<(u64, u32, u32)> {
        self.pci.take_msi()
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
    use crate::usb::UsbKeyboard;
    use std::cell::RefCell;

    struct Mem(RefCell<Vec<u8>>);

    impl DmaMemory for Mem {
        fn dma_read(&self, address: u64, buf: &mut [u8]) -> bool {
            let m = self.0.borrow();
            let a = address as usize;
            if a + buf.len() > m.len() {
                return false;
            }
            buf.copy_from_slice(&m[a..a + buf.len()]);
            true
        }
        fn dma_write(&self, address: u64, buf: &[u8]) -> bool {
            let mut m = self.0.borrow_mut();
            let a = address as usize;
            if a + buf.len() > m.len() {
                return false;
            }
            m[a..a + buf.len()].copy_from_slice(buf);
            true
        }
    }

    const BAR: u64 = 0x1000_0000;
    const DCBAA: u64 = 0x1000;
    const CMD_RING: u64 = 0x2000;
    const ERST: u64 = 0x3000;
    const EV_RING: u64 = 0x4000;
    const OUT_CTX: u64 = 0x5000;
    const IN_CTX: u64 = 0x6000;
    const EP0_RING: u64 = 0x7000;
    const EP1_RING: u64 = 0x8000;
    const BUF: u64 = 0x9000;

    struct Driver {
        x: Xhci,
        mem: Mem,
        cmd_slot: u64,
        ev_slot: u64,
    }

    impl Driver {
        fn w32(&mut self, off: u64, v: u32) {
            assert!(self.x.mmio_write(BAR + off, AccessSize::U32, u64::from(v)));
        }
        fn r32(&mut self, off: u64) -> u32 {
            self.x.mmio_read(BAR + off, AccessSize::U32).unwrap() as u32
        }
        fn trb(&self, at: u64, param: u64, status: u32, control: u32) {
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&param.to_le_bytes());
            raw[8..12].copy_from_slice(&status.to_le_bytes());
            raw[12..16].copy_from_slice(&(control | 1).to_le_bytes());
            self.mem.dma_write(at, &raw);
        }
        fn command(&mut self, param: u64, control: u32) -> (u32, u32) {
            self.trb(CMD_RING + self.cmd_slot * 16, param, 0, control);
            self.cmd_slot += 1;
            self.w32(DOORBELLS, 0);
            self.x.poll(&self.mem);
            let e = self.event();
            assert_eq!((e.2 >> 10) & 0x3f, EV_COMMAND);
            (e.1 >> 24, e.2 >> 24)
        }
        fn event(&mut self) -> (u64, u32, u32) {
            let mut raw = [0u8; 16];
            self.mem.dma_read(EV_RING + self.ev_slot * 16, &mut raw);
            self.ev_slot += 1;
            let control = u32::from_le_bytes(raw[12..16].try_into().unwrap());
            assert_eq!(control & 1, 1, "event owned by software");
            (
                u64::from_le_bytes(raw[0..8].try_into().unwrap()),
                u32::from_le_bytes(raw[8..12].try_into().unwrap()),
                control,
            )
        }
        fn ctx(&self, at: u64, words: &[(usize, u32)]) {
            for &(i, w) in words {
                self.mem.dma_write(at + i as u64 * 4, &w.to_le_bytes());
            }
        }
    }

    #[test]
    fn enumerates_a_keyboard_and_delivers_a_report() {
        let mut x = Xhci::new();
        assert!(x.attach(1, Box::new(UsbKeyboard::new())));
        assert!(!x.attach(5, Box::new(UsbKeyboard::new())), "USB 3 ports stay empty");
        x.set_slot(1);
        x.config_write(0x10, AccessSize::U32, BAR);
        x.config_write(0x04, AccessSize::U16, 0x6);
        let mut d = Driver { x, mem: Mem(RefCell::new(vec![0; 0x10000])), cmd_slot: 0, ev_slot: 0 };
        assert_eq!(d.r32(0) & 0xff, 0x40);
        assert_eq!(d.r32(PORT_BASE) & 1, 1, "port 1 connected");
        d.mem.dma_write(DCBAA + 8, &OUT_CTX.to_le_bytes());
        d.mem.dma_write(ERST, &EV_RING.to_le_bytes());
        d.mem.dma_write(ERST + 8, &64u32.to_le_bytes());
        d.w32(OP + 0x30, DCBAA as u32);
        d.w32(OP + 0x18, CMD_RING as u32 | 1);
        d.w32(RUNTIME + 0x28, 1);
        d.w32(RUNTIME + 0x30, ERST as u32);
        d.w32(RUNTIME + 0x20, 2); // IE
        d.w32(OP, 5); // R/S + INTE
        d.x.poll(&d.mem);
        let e = d.event();
        assert_eq!(((e.2 >> 10) & 0x3f, e.0 >> 24), (EV_PORT, 1), "connect change");
        assert!(d.x.irq_level(), "INTx with MSI-X off");
        // Port reset.
        d.w32(PORT_BASE, PORTSC_PP | PORTSC_PR);
        d.x.poll(&d.mem);
        assert_eq!(d.event().0 >> 24, 1);
        assert_eq!((d.r32(PORT_BASE) >> 10) & 0xf, 3, "high speed");
        assert_eq!(d.command(0, 9 << 10), (CC_SUCCESS, 1), "enable slot");
        // Address Device: slot ctx root port 1, EP0 ring.
        d.ctx(IN_CTX, &[(1, 3)]);
        d.ctx(IN_CTX + 32, &[(0, 1 << 27 | 3 << 20), (1, 1 << 16)]);
        d.ctx(IN_CTX + 64, &[(1, 64 << 16 | 4 << 3), (2, EP0_RING as u32 | 1)]);
        assert_eq!(d.command(IN_CTX, 11 << 10 | 1 << 24).0, CC_SUCCESS);
        // GET_DESCRIPTOR(device, 18) control TD.
        d.trb(EP0_RING, 0x0012_0000_0100_0680, 8, TRB_SETUP << 10 | 1 << 6 | 3 << 16);
        d.trb(EP0_RING + 16, BUF, 18, TRB_DATA << 10 | 1 << 16);
        d.trb(EP0_RING + 32, 0, 0, TRB_STATUS << 10 | 1 << 5);
        d.w32(DOORBELLS + 4, 1);
        d.x.poll(&d.mem);
        let e = d.event();
        assert_eq!((e.0, e.1 >> 24), (EP0_RING + 32, CC_SUCCESS));
        let mut desc = [0u8; 18];
        d.mem.dma_read(BUF, &mut desc);
        assert_eq!(&desc[8..12], &[0x09, 0x12, 0x01, 0x72]);
        // Configure EP1 IN interrupt (DCI 3).
        d.mem.dma_write(IN_CTX, &[0u8; 32 * 5]);
        d.ctx(IN_CTX, &[(1, 1 | 1 << 3)]);
        d.ctx(IN_CTX + 32, &[(0, 3 << 27), (1, 1 << 16)]);
        d.ctx(IN_CTX + 32 * 4, &[(1, 8 << 16 | 7 << 3), (2, EP1_RING as u32 | 1)]);
        assert_eq!(d.command(IN_CTX, 12 << 10 | 1 << 24).0, CC_SUCCESS);
        // Queue an 8-byte interrupt IN transfer: NAK until a key is pressed.
        d.trb(EP1_RING, BUF + 0x100, 8, TRB_NORMAL << 10 | 1 << 5 | 1 << 2);
        d.w32(DOORBELLS + 4, 3);
        d.x.poll(&d.mem);
        let mut raw = [0u8; 16];
        d.mem.dma_read(EV_RING + d.ev_slot * 16, &mut raw);
        assert_eq!(raw[12] & 1, 0, "no event while the keyboard is idle");
        d.x.device_mut::<UsbKeyboard, _>(|k| k.key(30, 1)).unwrap();
        d.x.poll(&d.mem);
        let e = d.event();
        assert_eq!((e.0, e.1 >> 24, (e.2 >> 16) & 0x1f), (EP1_RING, CC_SUCCESS, 3));
        let mut report = [0u8; 8];
        d.mem.dma_read(BUF + 0x100, &mut report);
        assert_eq!(report, [0, 0, 4, 0, 0, 0, 0, 0]);
        // The output context mirrors the advanced dequeue pointer.
        let mut dq = [0u8; 8];
        d.mem.dma_read(OUT_CTX + 3 * 32 + 8, &mut dq);
        assert_eq!(u64::from_le_bytes(dq), (EP1_RING + 16) | 1);
        assert!(d.x.stats().transfers >= 2);
    }
}
