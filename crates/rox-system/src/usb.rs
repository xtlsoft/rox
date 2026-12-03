//! USB device models behind the xHCI controller: HID boot keyboard, HID absolute tablet and a
//! Bulk-Only Transport mass-storage disk (SCSI transparent command set).
//!
//! All devices are high-speed USB 2.0 functions with a 64-byte control endpoint. The xHCI
//! model ([`crate::xhci`]) moves whole transfers: control requests arrive as a setup packet
//! plus the OUT data stage, and bulk/interrupt transfers as byte buffers. A `None` from
//! [UsbDevice::data_in] is a NAK: the transfer stays queued until the device has data.

use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::FileExt;

/// A USB SETUP packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Setup {
    /// bmRequestType.
    pub request_type: u8,
    /// bRequest.
    pub request: u8,
    /// wValue.
    pub value: u16,
    /// wIndex.
    pub index: u16,
    /// wLength.
    pub length: u16,
}

impl Setup {
    /// Decode the 8-byte little-endian packet.
    pub fn from_u64(raw: u64) -> Self {
        Setup {
            request_type: raw as u8,
            request: (raw >> 8) as u8,
            value: (raw >> 16) as u16,
            index: (raw >> 32) as u16,
            length: (raw >> 48) as u16,
        }
    }

    /// Whether the data stage goes device-to-host.
    pub const fn is_in(&self) -> bool {
        self.request_type & 0x80 != 0
    }
}

/// Result of a control request: IN data (possibly empty) or a STALL.
pub type ControlResult = Result<Vec<u8>, ()>;

/// A USB function attached to a root-hub port.
#[allow(clippy::result_unit_err)]
pub trait UsbDevice: std::fmt::Debug + Send {
    /// Handle a control request (standard requests are answered by [standard_request]).
    fn control(&mut self, setup: Setup, data: &[u8]) -> ControlResult;
    /// Up to `max` bytes from IN endpoint `ep`, or None (NAK) when nothing is ready.
    fn data_in(&mut self, ep: u8, max: usize) -> Option<Vec<u8>>;
    /// Bytes to OUT endpoint `ep`; false stalls the endpoint.
    fn data_out(&mut self, ep: u8, data: &[u8]) -> bool;
    /// USB bus reset.
    fn reset(&mut self);
    /// Downcast support for host-event injection.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

const VENDOR: u16 = 0x1209;

fn device_descriptor(product_id: u16) -> Vec<u8> {
    let mut d = vec![
        18, 1, 0x00, 0x02, 0, 0, 0, 64, 0, 0, 0, 0, 0x00, 0x01, 1, 2, 3, 1,
    ];
    d[8..10].copy_from_slice(&VENDOR.to_le_bytes());
    d[10..12].copy_from_slice(&product_id.to_le_bytes());
    d
}

fn string_descriptor(index: u8, product: &str, serial: &str) -> Option<Vec<u8>> {
    let text = match index {
        0 => return Some(vec![4, 3, 0x09, 0x04]),
        1 => "rox",
        2 => product,
        3 => serial,
        _ => return None,
    };
    let mut d = vec![0, 3];
    for unit in text.encode_utf16() {
        d.extend_from_slice(&unit.to_le_bytes());
    }
    d[0] = d.len() as u8;
    Some(d)
}

/// Shared answers to the USB 2.0 chapter 9 standard requests.
///
/// Returns None for requests the device must answer itself (class/vendor requests and
/// GET_DESCRIPTOR types other than device/configuration/string).
fn standard_request(
    setup: Setup,
    product_id: u16,
    config: &[u8],
    product: &str,
    configured: &mut u8,
) -> Option<ControlResult> {
    if setup.request_type & 0x60 != 0 {
        return None;
    }
    let reply = match (setup.request_type & 0x1f, setup.request) {
        (_, 0x00) => Ok(vec![0, 0]), // GET_STATUS
        (_, 0x01) | (_, 0x03) => Ok(Vec::new()), // CLEAR/SET_FEATURE
        (0, 0x05) => Ok(Vec::new()), // SET_ADDRESS (done by the xHC)
        (0, 0x06) => match (setup.value >> 8) as u8 {
            1 => Ok(device_descriptor(product_id)),
            2 => Ok(config.to_vec()),
            3 => string_descriptor(setup.value as u8, product, "ROX0001").ok_or(()),
            // Device qualifier / other-speed: a high-speed-only device may stall these.
            _ => return None,
        },
        (0, 0x08) => Ok(vec![*configured]),
        (0, 0x09) => {
            *configured = setup.value as u8;
            Ok(Vec::new())
        }
        (1, 0x0a) => Ok(vec![0]),        // GET_INTERFACE
        (1, 0x0b) => Ok(Vec::new()),     // SET_INTERFACE
        _ => return None,
    };
    Some(reply)
}

/// HID descriptor block plus one interrupt-IN endpoint.
fn hid_config(protocol: (u8, u8), report_len: usize, packet: u8) -> Vec<u8> {
    let mut c = vec![
        9, 2, 0, 0, 1, 1, 0, 0xa0, 50, // configuration (remote wakeup, 100 mA)
        9, 4, 0, 0, 1, 3, protocol.0, protocol.1, 0, // interface: HID
        9, 0x21, 0x11, 0x01, 0, 1, 0x22, report_len as u8, (report_len >> 8) as u8,
        7, 5, 0x81, 3, packet, 0, 4, // EP1 IN interrupt, 1 ms (HS bInterval 4)
    ];
    let total = c.len() as u16;
    c[2..4].copy_from_slice(&total.to_le_bytes());
    c
}

/// Boot-protocol keyboard report descriptor (HID 1.11 appendix B.1).
const KEYBOARD_REPORT: [u8; 63] = [
    0x05, 0x01, 0x09, 0x06, 0xa1, 0x01, 0x05, 0x07, 0x19, 0xe0, 0x29, 0xe7, 0x15, 0x00, 0x25,
    0x01, 0x75, 0x01, 0x95, 0x08, 0x81, 0x02, 0x95, 0x01, 0x75, 0x08, 0x81, 0x01, 0x95, 0x05,
    0x75, 0x01, 0x05, 0x08, 0x19, 0x01, 0x29, 0x05, 0x91, 0x02, 0x95, 0x01, 0x75, 0x03, 0x91,
    0x01, 0x95, 0x06, 0x75, 0x08, 0x15, 0x00, 0x25, 0x65, 0x05, 0x07, 0x19, 0x00, 0x29, 0x65,
    0x81, 0x00, 0xc0,
];

/// Absolute pointer: 3 buttons, 16-bit X/Y in 0..=0x7fff, relative wheel.
const TABLET_REPORT: [u8; 74] = [
    0x05, 0x01, 0x09, 0x02, 0xa1, 0x01, 0x09, 0x01, 0xa1, 0x00, 0x05, 0x09, 0x19, 0x01, 0x29,
    0x03, 0x15, 0x00, 0x25, 0x01, 0x95, 0x03, 0x75, 0x01, 0x81, 0x02, 0x95, 0x01, 0x75, 0x05,
    0x81, 0x01, 0x05, 0x01, 0x09, 0x30, 0x09, 0x31, 0x15, 0x00, 0x26, 0xff, 0x7f, 0x35, 0x00,
    0x46, 0xff, 0x7f, 0x75, 0x10, 0x95, 0x02, 0x81, 0x02, 0x05, 0x01, 0x09, 0x38, 0x15, 0x81,
    0x25, 0x7f, 0x35, 0x00, 0x45, 0x00, 0x75, 0x08, 0x95, 0x01, 0x81, 0x06, 0xc0, 0xc0,
];

/// HID usage (keyboard page) for a Linux KEY_* code; 0xe0..0xe7 are the modifiers.
pub fn evdev_to_hid(code: u16) -> Option<u8> {
    const LOW: [u8; 89] = [
        0, 0x29, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2d, 0x2e, 0x2a,
        0x2b, 0x14, 0x1a, 0x08, 0x15, 0x17, 0x1c, 0x18, 0x0c, 0x12, 0x13, 0x2f, 0x30, 0x28,
        0xe0, 0x04, 0x16, 0x07, 0x09, 0x0a, 0x0b, 0x0d, 0x0e, 0x0f, 0x33, 0x34, 0x35, 0xe1,
        0x31, 0x1d, 0x1b, 0x06, 0x19, 0x05, 0x11, 0x10, 0x36, 0x37, 0x38, 0xe5, 0x55, 0xe2,
        0x2c, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f, 0x40, 0x41, 0x42, 0x43, 0x53, 0x47,
        0x5f, 0x60, 0x61, 0x56, 0x5c, 0x5d, 0x5e, 0x57, 0x59, 0x5a, 0x5b, 0x62, 0x63, 0, 0,
        0x64, 0x44, 0x45,
    ];
    let usage = match code {
        0..=88 => LOW[usize::from(code)],
        96 => 0x58,
        97 => 0xe4,
        98 => 0x54,
        99 => 0x46,
        100 => 0xe6,
        102 => 0x4a,
        103 => 0x52,
        104 => 0x4b,
        105 => 0x50,
        106 => 0x4f,
        107 => 0x4d,
        108 => 0x51,
        109 => 0x4e,
        110 => 0x49,
        111 => 0x4c,
        119 => 0x48,
        125 => 0xe3,
        126 => 0xe7,
        127 => 0x65,
        _ => 0,
    };
    (usage != 0).then_some(usage)
}

/// Host-side HID state shared by keyboard and tablet: queued input reports and idle/protocol.
#[derive(Debug, Default)]
struct HidCore {
    configured: u8,
    protocol: u8,
    idle: u8,
    reports: VecDeque<Vec<u8>>,
    last: Vec<u8>,
}

impl HidCore {
    fn class_request(&mut self, setup: Setup, report: &[u8]) -> Option<ControlResult> {
        let reply = match (setup.request_type, setup.request) {
            (0x81, 0x06) if setup.value >> 8 == 0x22 => Ok(report.to_vec()),
            (0x81, 0x06) if setup.value >> 8 == 0x21 => Ok(vec![9, 0x21, 0x11, 1, 0, 1, 0x22, report.len() as u8, (report.len() >> 8) as u8]),
            (0xa1, 0x01) => Ok(self.last.clone()), // GET_REPORT
            (0xa1, 0x02) => Ok(vec![self.idle]),   // GET_IDLE
            (0xa1, 0x03) => Ok(vec![self.protocol]), // GET_PROTOCOL
            (0x21, 0x09) => Ok(Vec::new()),        // SET_REPORT (LEDs)
            (0x21, 0x0a) => {
                self.idle = (setup.value >> 8) as u8;
                Ok(Vec::new())
            }
            (0x21, 0x0b) => {
                self.protocol = setup.value as u8;
                Ok(Vec::new())
            }
            _ => return None,
        };
        Some(reply)
    }

    fn push(&mut self, report: Vec<u8>) {
        if self.reports.len() >= 256 {
            self.reports.pop_front();
        }
        self.last = report.clone();
        self.reports.push_back(report);
    }

    fn take(&mut self, max: usize) -> Option<Vec<u8>> {
        let mut report = self.reports.pop_front()?;
        report.truncate(max);
        Some(report)
    }
}

/// USB HID boot keyboard.
#[derive(Debug, Default)]
pub struct UsbKeyboard {
    hid: HidCore,
    modifiers: u8,
    keys: Vec<u8>,
}

impl UsbKeyboard {
    /// A keyboard with no keys held.
    pub fn new() -> Self {
        let mut k = Self::default();
        k.hid.protocol = 1;
        k.hid.last = vec![0; 8];
        k
    }

    /// Press (value 1/2) or release (0) a Linux KEY_* code; false for unmapped keys.
    pub fn key(&mut self, code: u16, value: i32) -> bool {
        let Some(usage) = evdev_to_hid(code) else {
            return false;
        };
        if value == 2 {
            return true; // autorepeat is the host's job
        }
        if (0xe0..=0xe7).contains(&usage) {
            let bit = 1 << (usage - 0xe0);
            if value != 0 {
                self.modifiers |= bit;
            } else {
                self.modifiers &= !bit;
            }
        } else if value != 0 {
            if !self.keys.contains(&usage) {
                self.keys.push(usage);
            }
        } else {
            self.keys.retain(|&k| k != usage);
        }
        let mut report = vec![self.modifiers, 0, 0, 0, 0, 0, 0, 0];
        if self.keys.len() > 6 {
            report[2..8].fill(1); // ErrorRollOver
        } else {
            report[2..2 + self.keys.len()].copy_from_slice(&self.keys);
        }
        self.hid.push(report);
        true
    }

    /// Queued reports not yet fetched by the guest.
    pub fn pending(&self) -> usize {
        self.hid.reports.len()
    }
}

impl UsbDevice for UsbKeyboard {
    fn control(&mut self, setup: Setup, _data: &[u8]) -> ControlResult {
        let config = hid_config((1, 1), KEYBOARD_REPORT.len(), 8);
        if let Some(r) = standard_request(setup, 0x7201, &config, "rox USB Keyboard", &mut self.hid.configured) {
            return r;
        }
        self.hid.class_request(setup, &KEYBOARD_REPORT).unwrap_or(Err(()))
    }

    fn data_in(&mut self, ep: u8, max: usize) -> Option<Vec<u8>> {
        (ep == 1).then(|| self.hid.take(max)).flatten()
    }

    fn data_out(&mut self, _ep: u8, _data: &[u8]) -> bool {
        false
    }

    fn reset(&mut self) {
        self.hid.configured = 0;
        self.hid.protocol = 1;
        self.hid.reports.clear();
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// USB HID absolute pointer (tablet), as VNC viewers need.
#[derive(Debug, Default)]
pub struct UsbTablet {
    hid: HidCore,
    buttons: u8,
    x: u16,
    y: u16,
}

impl UsbTablet {
    /// A tablet at (0, 0) with no buttons held.
    pub fn new() -> Self {
        let mut t = Self::default();
        t.hid.last = vec![0; 6];
        t
    }

    fn report(&mut self, wheel: i8) {
        let [xl, xh] = self.x.to_le_bytes();
        let [yl, yh] = self.y.to_le_bytes();
        self.hid.push(vec![self.buttons, xl, xh, yl, yh, wheel as u8]);
    }

    /// Absolute move: Linux ABS_X (0) / ABS_Y (1) in 0..=0x7fff.
    pub fn abs(&mut self, code: u16, value: i32) -> bool {
        let v = value.clamp(0, 0x7fff) as u16;
        match code {
            0 => self.x = v,
            1 => self.y = v,
            _ => return false,
        }
        self.report(0);
        true
    }

    /// Button: BTN_LEFT/RIGHT/MIDDLE (0x110..0x112).
    pub fn button(&mut self, code: u16, value: i32) -> bool {
        let bit = match code {
            0x110 => 1,
            0x111 => 2,
            0x112 => 4,
            _ => return false,
        };
        if value != 0 {
            self.buttons |= bit;
        } else {
            self.buttons &= !bit;
        }
        self.report(0);
        true
    }

    /// Relative wheel (REL_WHEEL = 8).
    pub fn wheel(&mut self, code: u16, value: i32) -> bool {
        if code != 8 {
            return false;
        }
        self.report(value.clamp(-127, 127) as i8);
        true
    }

    /// Queued reports not yet fetched by the guest.
    pub fn pending(&self) -> usize {
        self.hid.reports.len()
    }
}

impl UsbDevice for UsbTablet {
    fn control(&mut self, setup: Setup, _data: &[u8]) -> ControlResult {
        let config = hid_config((0, 0), TABLET_REPORT.len(), 8);
        if let Some(r) = standard_request(setup, 0x7202, &config, "rox USB Tablet", &mut self.hid.configured) {
            return r;
        }
        self.hid.class_request(setup, &TABLET_REPORT).unwrap_or(Err(()))
    }

    fn data_in(&mut self, ep: u8, max: usize) -> Option<Vec<u8>> {
        (ep == 1).then(|| self.hid.take(max)).flatten()
    }

    fn data_out(&mut self, _ep: u8, _data: &[u8]) -> bool {
        false
    }

    fn reset(&mut self) {
        self.hid.configured = 0;
        self.hid.reports.clear();
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[derive(Debug)]
enum BotState {
    /// Waiting for a CBW on the bulk-OUT endpoint.
    Command,
    /// Host reads `data`; then the CSW.
    DataIn { data: Vec<u8>, at: usize },
    /// Host writes `want` bytes for the WRITE at `lba`.
    DataOut { lba: u64, want: usize, got: Vec<u8> },
    /// CSW ready on the bulk-IN endpoint.
    Status,
}

/// USB mass storage (Bulk-Only Transport, SCSI) backed by a host file.
#[derive(Debug)]
pub struct UsbStorage {
    file: File,
    blocks: u64,
    read_only: bool,
    configured: u8,
    state: BotState,
    tag: u32,
    expected: u32,
    transferred: u32,
    status: u8,
    sense: (u8, u8, u8),
    /// READ/WRITE commands served.
    pub io_commands: u64,
}

const BLOCK: u64 = 512;

impl UsbStorage {
    /// A disk serving `file` (rounded down to 512-byte blocks).
    pub fn new(file: File, read_only: bool) -> std::io::Result<Self> {
        let blocks = file.metadata()?.len() / BLOCK;
        Ok(UsbStorage {
            file,
            blocks,
            read_only,
            configured: 0,
            state: BotState::Command,
            tag: 0,
            expected: 0,
            transferred: 0,
            status: 0,
            sense: (0, 0, 0),
            io_commands: 0,
        })
    }

    fn config() -> Vec<u8> {
        let mut c = vec![
            9, 2, 0, 0, 1, 1, 0, 0x80, 50, // configuration
            9, 4, 0, 0, 2, 8, 6, 0x50, 0, // interface: mass storage, SCSI, BOT
            7, 5, 0x81, 2, 0x00, 0x02, 0, // EP1 IN bulk 512
            7, 5, 0x02, 2, 0x00, 0x02, 0, // EP2 OUT bulk 512
        ];
        let total = c.len() as u16;
        c[2..4].copy_from_slice(&total.to_le_bytes());
        c
    }

    fn fail(&mut self, key: u8, asc: u8, ascq: u8) {
        self.status = 1;
        self.sense = (key, asc, ascq);
        self.state = BotState::Status;
    }

    fn reply(&mut self, mut data: Vec<u8>) {
        data.truncate(self.expected as usize);
        self.status = 0;
        self.sense = (0, 0, 0);
        self.state = if data.is_empty() {
            BotState::Status
        } else {
            BotState::DataIn { data, at: 0 }
        };
    }

    fn rw_range(cdb: &[u8]) -> (u64, u64) {
        match cdb[0] {
            0x28 | 0x2a | 0x2f => (
                u64::from(u32::from_be_bytes(cdb[2..6].try_into().unwrap())),
                u64::from(u16::from_be_bytes(cdb[7..9].try_into().unwrap())),
            ),
            _ => (
                u64::from_be_bytes(cdb[2..10].try_into().unwrap()),
                u64::from(u32::from_be_bytes(cdb[10..14].try_into().unwrap())),
            ),
        }
    }

    fn scsi(&mut self, cdb: &[u8]) {
        let last = self.blocks.saturating_sub(1);
        match cdb[0] {
            0x00 | 0x1b | 0x1e | 0x35 | 0x91 | 0x2f => {
                if cdb[0] == 0x35 || cdb[0] == 0x91 {
                    let _ = self.file.sync_data();
                }
                self.reply(Vec::new());
            }
            0x03 => {
                let (key, asc, ascq) = self.sense;
                let mut d = vec![0u8; 18];
                d[0] = 0x70;
                d[2] = key;
                d[7] = 10;
                d[12] = asc;
                d[13] = ascq;
                self.reply(d);
            }
            0x12 => {
                let mut d = vec![0u8; 36];
                if cdb[1] & 1 != 0 {
                    // VPD: only the supported-pages page.
                    d.truncate(5);
                    d[1] = cdb[2];
                    if cdb[2] != 0 {
                        return self.fail(5, 0x24, 0);
                    }
                    d[3] = 1;
                } else {
                    d[1] = 0x00; // not removable: Windows treats it as a fixed disk
                    d[2] = 0x05; // SPC-3
                    d[3] = 0x02;
                    d[4] = 31;
                    d[8..16].copy_from_slice(b"rox     ");
                    d[16..32].copy_from_slice(b"USB Disk        ");
                    d[32..36].copy_from_slice(b"1.00");
                }
                self.reply(d);
            }
            0x1a | 0x5a => {
                let wp = if self.read_only { 0x80 } else { 0 };
                let d = if cdb[0] == 0x1a {
                    vec![3, 0, wp, 0]
                } else {
                    vec![0, 6, 0, wp, 0, 0, 0, 0]
                };
                self.reply(d);
            }
            0x23 => {
                // READ FORMAT CAPACITIES: one current/maximum descriptor.
                let mut d = vec![0, 0, 0, 8];
                d.extend_from_slice(&(self.blocks as u32).to_be_bytes());
                d.extend_from_slice(&[2, 0, 0x02, 0x00]);
                self.reply(d);
            }
            0x25 => {
                let mut d = (last.min(0xffff_ffff) as u32).to_be_bytes().to_vec();
                d.extend_from_slice(&(BLOCK as u32).to_be_bytes());
                self.reply(d);
            }
            0x9e if cdb[1] & 0x1f == 0x10 => {
                let mut d = vec![0u8; 32];
                d[0..8].copy_from_slice(&last.to_be_bytes());
                d[8..12].copy_from_slice(&(BLOCK as u32).to_be_bytes());
                self.reply(d);
            }
            0xa0 => {
                let mut d = vec![0u8; 16];
                d[3] = 8;
                self.reply(d);
            }
            0x28 | 0x88 => {
                let (lba, count) = Self::rw_range(cdb);
                if lba + count > self.blocks {
                    return self.fail(5, 0x21, 0);
                }
                let mut d = vec![0u8; (count * BLOCK) as usize];
                if self.file.read_exact_at(&mut d, lba * BLOCK).is_err() {
                    return self.fail(3, 0x11, 0);
                }
                self.io_commands += 1;
                self.reply(d);
            }
            0x2a | 0x8a => {
                let (lba, count) = Self::rw_range(cdb);
                if self.read_only {
                    return self.fail(7, 0x27, 0);
                }
                if lba + count > self.blocks {
                    return self.fail(5, 0x21, 0);
                }
                let want = (count * BLOCK) as usize;
                self.status = 0;
                self.state = if want == 0 {
                    BotState::Status
                } else {
                    BotState::DataOut { lba, want, got: Vec::with_capacity(want) }
                };
            }
            _ => self.fail(5, 0x20, 0),
        }
    }

    fn csw(&mut self) -> Vec<u8> {
        let mut c = vec![0x55, 0x53, 0x42, 0x53];
        c.extend_from_slice(&self.tag.to_le_bytes());
        c.extend_from_slice(&self.expected.saturating_sub(self.transferred).to_le_bytes());
        c.push(self.status);
        self.state = BotState::Command;
        c
    }
}

impl UsbDevice for UsbStorage {
    fn control(&mut self, setup: Setup, _data: &[u8]) -> ControlResult {
        if let Some(r) = standard_request(setup, 0x7203, &Self::config(), "rox USB Disk", &mut self.configured) {
            return r;
        }
        match (setup.request_type, setup.request) {
            (0xa1, 0xfe) => Ok(vec![0]), // Get Max LUN
            (0x21, 0xff) => {
                self.state = BotState::Command; // Bulk-Only Mass Storage Reset
                Ok(Vec::new())
            }
            _ => Err(()),
        }
    }

    fn data_in(&mut self, ep: u8, max: usize) -> Option<Vec<u8>> {
        if ep != 1 {
            return None;
        }
        match &mut self.state {
            BotState::Command | BotState::DataOut { .. } => None,
            BotState::DataIn { data, at } => {
                let n = max.min(data.len() - *at);
                let chunk = data[*at..*at + n].to_vec();
                *at += n;
                self.transferred += n as u32;
                if *at == data.len() {
                    self.state = BotState::Status;
                }
                Some(chunk)
            }
            BotState::Status => Some(self.csw()),
        }
    }

    fn data_out(&mut self, ep: u8, data: &[u8]) -> bool {
        if ep != 2 {
            return false;
        }
        match &mut self.state {
            BotState::Command => {
                if data.len() < 31 || data[0..4] != *b"USBC" {
                    return false;
                }
                self.tag = u32::from_le_bytes(data[4..8].try_into().unwrap());
                self.expected = u32::from_le_bytes(data[8..12].try_into().unwrap());
                self.transferred = 0;
                let len = usize::from(data[14] & 0x1f).clamp(6, 16);
                let mut cdb = [0u8; 16];
                cdb[..len].copy_from_slice(&data[15..15 + len]);
                self.scsi(&cdb);
                true
            }
            BotState::DataOut { lba, want, got } => {
                let take = data.len().min(*want - got.len());
                got.extend_from_slice(&data[..take]);
                self.transferred += take as u32;
                if got.len() == *want {
                    let (lba, buf) = (*lba, std::mem::take(got));
                    if self.file.write_all_at(&buf, lba * BLOCK).is_err() {
                        self.fail(3, 0x0c, 0);
                    } else {
                        self.io_commands += 1;
                        self.state = BotState::Status;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn reset(&mut self) {
        self.configured = 0;
        self.state = BotState::Command;
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(dev: &mut dyn UsbDevice, rt: u8, req: u8, value: u16, len: u16) -> ControlResult {
        dev.control(Setup { request_type: rt, request: req, value, index: 0, length: len }, &[])
    }

    #[test]
    fn keyboard_descriptors_and_reports() {
        let mut k = UsbKeyboard::new();
        let d = get(&mut k, 0x80, 6, 0x0100, 18).unwrap();
        assert_eq!((d[0], d[1], d[7]), (18, 1, 64));
        let c = get(&mut k, 0x80, 6, 0x0200, 255).unwrap();
        assert_eq!(u16::from_le_bytes([c[2], c[3]]) as usize, c.len());
        assert_eq!(get(&mut k, 0x81, 6, 0x2200, 63).unwrap(), KEYBOARD_REPORT);
        assert!(k.data_in(1, 8).is_none(), "NAK without input");
        k.key(42, 1); // left shift
        k.key(30, 1); // a
        k.key(30, 0);
        assert_eq!(k.data_in(1, 8).unwrap(), vec![2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(k.data_in(1, 8).unwrap(), vec![2, 0, 4, 0, 0, 0, 0, 0]);
        assert_eq!(k.data_in(1, 8).unwrap(), vec![2, 0, 0, 0, 0, 0, 0, 0]);
        let s = get(&mut k, 0x80, 6, 0x0302, 255).unwrap();
        assert_eq!(s[1], 3);
    }

    #[test]
    fn tablet_reports_absolute_positions() {
        let mut t = UsbTablet::new();
        t.abs(0, 0x4000);
        t.abs(1, 0x7fff);
        t.button(0x110, 1);
        t.data_in(1, 8);
        t.data_in(1, 8);
        assert_eq!(t.data_in(1, 8).unwrap(), vec![1, 0x00, 0x40, 0xff, 0x7f, 0]);
    }

    #[test]
    fn storage_bot_read_write_and_sense() {
        let path = std::env::temp_dir().join(format!("rox-usb-msc-{}", std::process::id()));
        std::fs::write(&path, vec![7u8; 4096]).unwrap();
        let file = std::fs::OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut s = UsbStorage::new(file, false).unwrap();
        let cbw = |tag: u32, len: u32, dir_in: bool, cdb: &[u8]| {
            let mut c = vec![0u8; 31];
            c[0..4].copy_from_slice(b"USBC");
            c[4..8].copy_from_slice(&tag.to_le_bytes());
            c[8..12].copy_from_slice(&len.to_le_bytes());
            c[12] = if dir_in { 0x80 } else { 0 };
            c[14] = cdb.len() as u8;
            c[15..15 + cdb.len()].copy_from_slice(cdb);
            c
        };
        // READ CAPACITY(10)
        assert!(s.data_out(2, &cbw(1, 8, true, &[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0])));
        assert_eq!(s.data_in(1, 512).unwrap(), vec![0, 0, 0, 7, 0, 0, 2, 0]);
        let csw = s.data_in(1, 13).unwrap();
        assert_eq!((&csw[0..4], csw[12]), (&b"USBS"[..], 0));
        // WRITE(10) one block at LBA 2, then READ(10) it back.
        assert!(s.data_out(2, &cbw(2, 512, false, &[0x2a, 0, 0, 0, 0, 2, 0, 0, 1, 0])));
        assert!(s.data_out(2, &[9u8; 512]));
        assert_eq!(s.data_in(1, 13).unwrap()[12], 0);
        assert!(s.data_out(2, &cbw(3, 512, true, &[0x28, 0, 0, 0, 0, 2, 0, 0, 1, 0])));
        assert_eq!(s.data_in(1, 512).unwrap(), vec![9u8; 512]);
        assert_eq!(s.data_in(1, 13).unwrap()[12], 0);
        // Out of range -> CHECK CONDITION, then REQUEST SENSE reports ILLEGAL REQUEST.
        assert!(s.data_out(2, &cbw(4, 512, true, &[0x28, 0, 0, 0, 0, 8, 0, 0, 1, 0])));
        assert_eq!(s.data_in(1, 13).unwrap()[12], 1);
        assert!(s.data_out(2, &cbw(5, 18, true, &[0x03, 0, 0, 0, 18, 0])));
        assert_eq!(s.data_in(1, 18).unwrap()[2], 5);
        std::fs::remove_file(path).ok();
    }
}
