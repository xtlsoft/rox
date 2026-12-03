//! TPM 2.0 behind the TCG TIS (FIFO) MMIO interface, as QEMU's `tpm-tis-device` on Arm.
//!
//! Guests find it through the device tree (`tcg,tpm-tis-mmio`, used by Linux and EDK2) or
//! the ACPI TPM2 table (start method 6, MMIO) plus a `MSFT0101` DSDT device (Windows).
//! Only locality 0 is backed; the interface is polled (no interrupt).
//!
//! The command engine is a [TpmBackend]: either a `swtpm` data socket ([SwtpmSocket], the
//! full TPM Windows needs) or [MiniTpm], a small built-in TPM 2.0 that answers the commands
//! firmware and Linux use to probe and measure (Startup, SelfTest, GetCapability, GetRandom,
//! PCR_Read/Extend with SHA-1/SHA-256, hierarchy controls). MiniTpm has no keys, NV storage
//! or sessions beyond password authorisation: enough to detect a TPM 2.0 and keep a
//! measured-boot log, not to satisfy BitLocker or Windows' TPM health checks.

use std::any::Any;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;

use rox_devices::{AccessSize, MmioDevice};

/// Size of the TIS window (localities 0..=4, 4 KiB each).
pub const TPM_TIS_SIZE: u64 = 0x5000;
const MAX_BUFFER: usize = 4096;

/// A TPM 2.0 command engine: takes a marshalled command, returns the response.
pub trait TpmBackend: std::fmt::Debug + Send {
    /// Execute one command.
    fn execute(&mut self, command: &[u8]) -> Vec<u8>;
}

fn response(tag: u16, rc: u32, body: &[u8]) -> Vec<u8> {
    let mut r = Vec::with_capacity(10 + body.len());
    r.extend_from_slice(&tag.to_be_bytes());
    r.extend_from_slice(&((10 + body.len()) as u32).to_be_bytes());
    r.extend_from_slice(&rc.to_be_bytes());
    r.extend_from_slice(body);
    r
}

/// A `swtpm socket --tpm2 --server type=unixio,path=PATH --flags not-need-init,startup-clear`
/// data channel.
#[derive(Debug)]
pub struct SwtpmSocket {
    stream: UnixStream,
}

impl SwtpmSocket {
    /// Connect to the swtpm data socket at `path`.
    pub fn connect(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let stream = UnixStream::connect(path)?;
        stream.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
        Ok(SwtpmSocket { stream })
    }
}

impl TpmBackend for SwtpmSocket {
    fn execute(&mut self, command: &[u8]) -> Vec<u8> {
        let fail = || response(0x8001, 0x101, &[]); // TPM_RC_FAILURE
        if self.stream.write_all(command).is_err() {
            return fail();
        }
        let mut header = [0u8; 10];
        if self.stream.read_exact(&mut header).is_err() {
            return fail();
        }
        let size = u32::from_be_bytes(header[2..6].try_into().unwrap()) as usize;
        let mut out = header.to_vec();
        if size > 10 && size <= 64 * 1024 {
            out.resize(size, 0);
            if self.stream.read_exact(&mut out[10..]).is_err() {
                return fail();
            }
        }
        out
    }
}

// ---- hashes for PCR banks ----

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    for block in pad(data, false).chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    for block in pad(data, false).chunks(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5a827999),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn pad(data: &[u8], _little: bool) -> Vec<u8> {
    let mut m = data.to_vec();
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    m
}

const ALG_SHA1: u16 = 0x0004;
const ALG_SHA256: u16 = 0x000b;
const RC_SUCCESS: u32 = 0;
const RC_INITIALIZE: u32 = 0x100;
const RC_COMMAND_CODE: u32 = 0x143;
const RC_VALUE: u32 = 0x084;
const RC_SIZE: u32 = 0x095;
const PCRS: usize = 24;

/// Commands MiniTpm implements, for TPM_CAP_COMMANDS.
const COMMANDS: [u32; 18] = [
    0x121, 0x127, 0x129, 0x12b, 0x139, 0x13a, 0x142, 0x143, 0x144, 0x145, 0x17a, 0x17b,
    0x17c, 0x17e, 0x181, 0x182, 0x12e, 0x126,
];

/// The built-in minimal TPM 2.0 (see the module docs for its scope).
#[derive(Debug)]
pub struct MiniTpm {
    started: bool,
    sha1: [[u8; 20]; PCRS],
    sha256: [[u8; 32]; PCRS],
    update_counter: u32,
    /// Commands executed (any result).
    pub commands: u64,
}

impl Default for MiniTpm {
    fn default() -> Self {
        Self::new()
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn u8(&mut self) -> Option<u8> {
        let v = *self.data.get(self.at)?;
        self.at += 1;
        Some(v)
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from(self.u8()?) << 8 | u16::from(self.u8()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from(self.u16()?) << 16 | u32::from(self.u16()?))
    }
    fn bytes(&mut self, n: usize) -> Option<&[u8]> {
        let v = self.data.get(self.at..self.at + n)?;
        self.at += n;
        Some(v)
    }
}

impl MiniTpm {
    /// A TPM in the power-on state (TPM2_Startup required).
    pub fn new() -> Self {
        MiniTpm {
            started: false,
            sha1: [[0; 20]; PCRS],
            sha256: [[0; 32]; PCRS],
            update_counter: 0,
            commands: 0,
        }
    }

    /// The SHA-256 bank value of `pcr`.
    pub fn pcr_sha256(&self, pcr: usize) -> [u8; 32] {
        self.sha256[pcr]
    }

    fn property(p: u32) -> Option<u32> {
        let v = match p {
            0x100 => 0x322e_3000, // "2.0"
            0x101 => 0,
            0x102 => 159,
            0x103 => 1,
            0x104 => 2026,
            0x105 => 0x524f_5820, // "ROX "
            0x106 => 0x4d69_6e69, // "Mini"
            0x107 => 0x5450_4d00, // "TPM"
            0x108 | 0x109 => 0,
            0x10a => 1,
            0x10b => 0x0001_0000,
            0x10c => 0,
            0x10d => 1024,
            0x10e => 3,
            0x10f => 7,
            0x110 => 3,
            0x111 => 64,
            0x112 => PCRS as u32,
            0x113 => 3,
            0x114 => 0xffff,
            0x116 => 8,
            0x117 => 64,
            0x118 => 0,
            0x119 => 1000,
            0x11a => u32::from(ALG_SHA256),
            0x11b => 0x0006,
            0x11c => 128,
            0x11d => 0,
            0x11e | 0x11f => MAX_BUFFER as u32,
            0x120 => 32,
            0x121 | 0x122 => 0x1000,
            0x123 => 1,
            0x124..=0x128 => 0,
            0x129 | 0x12a => COMMANDS.len() as u32,
            0x12b => 0,
            0x12c => 1024,
            0x200 => 0,
            0x201 => 0x8000_000f, // ph/sh/eh enabled, phEnableNV, orderly
            0x202..=0x210 => 0,
            _ => return None,
        };
        Some(v)
    }

    fn get_capability(&self, c: &mut Cursor<'_>) -> Option<(u32, Vec<u8>)> {
        let capability = c.u32()?;
        let property = c.u32()?;
        let count = c.u32()?.min(64);
        let mut body = vec![0u8]; // moreData
        body.extend_from_slice(&capability.to_be_bytes());
        match capability {
            0 => {
                let algs = [(ALG_SHA1, 0x4u32), (ALG_SHA256, 0x4)];
                let list: Vec<_> = algs.iter().filter(|a| u32::from(a.0) >= property).take(count as usize).collect();
                body.extend_from_slice(&(list.len() as u32).to_be_bytes());
                for (alg, attrs) in list {
                    body.extend_from_slice(&alg.to_be_bytes());
                    body.extend_from_slice(&attrs.to_be_bytes());
                }
            }
            2 => {
                let mut list: Vec<u32> = COMMANDS.iter().copied().filter(|&cc| cc >= property).collect();
                list.sort_unstable();
                list.truncate(count as usize);
                body.extend_from_slice(&(list.len() as u32).to_be_bytes());
                for cc in list {
                    body.extend_from_slice(&cc.to_be_bytes());
                }
            }
            5 => {
                body.extend_from_slice(&2u32.to_be_bytes());
                for alg in [ALG_SHA1, ALG_SHA256] {
                    body.extend_from_slice(&alg.to_be_bytes());
                    body.extend_from_slice(&[3, 0xff, 0xff, 0xff]);
                }
            }
            6 => {
                let mut list = Vec::new();
                let mut p = property;
                while list.len() < count as usize && p < 0x300 {
                    if let Some(v) = Self::property(p) {
                        list.push((p, v));
                    }
                    p += 1;
                }
                body.extend_from_slice(&(list.len() as u32).to_be_bytes());
                for (p, v) in list {
                    body.extend_from_slice(&p.to_be_bytes());
                    body.extend_from_slice(&v.to_be_bytes());
                }
            }
            _ => body.extend_from_slice(&0u32.to_be_bytes()),
        }
        Some((RC_SUCCESS, body))
    }

    fn pcr_read(&self, c: &mut Cursor<'_>) -> Option<(u32, Vec<u8>)> {
        let banks = c.u32()?;
        let mut selection_out = Vec::new();
        let mut digests = Vec::new();
        for _ in 0..banks.min(4) {
            let alg = c.u16()?;
            let size = usize::from(c.u8()?);
            let select = c.bytes(size)?.to_vec();
            let mut out_select = vec![0u8; size];
            for (byte, bits) in select.iter().enumerate() {
                for bit in 0..8 {
                    let pcr = byte * 8 + bit;
                    if bits & (1 << bit) == 0 || pcr >= PCRS || digests.len() >= 8 {
                        continue;
                    }
                    let value: &[u8] = match alg {
                        ALG_SHA1 => &self.sha1[pcr],
                        ALG_SHA256 => &self.sha256[pcr],
                        _ => continue,
                    };
                    out_select[byte] |= 1 << bit;
                    digests.push(value.to_vec());
                }
            }
            selection_out.push((alg, out_select));
        }
        let mut body = self.update_counter.to_be_bytes().to_vec();
        body.extend_from_slice(&(selection_out.len() as u32).to_be_bytes());
        for (alg, select) in selection_out {
            body.extend_from_slice(&alg.to_be_bytes());
            body.push(select.len() as u8);
            body.extend_from_slice(&select);
        }
        body.extend_from_slice(&(digests.len() as u32).to_be_bytes());
        for d in digests {
            body.extend_from_slice(&(d.len() as u16).to_be_bytes());
            body.extend_from_slice(&d);
        }
        Some((RC_SUCCESS, body))
    }

    /// Skip the authorization area of a session command; returns the number of sessions.
    fn skip_auth(c: &mut Cursor<'_>) -> Option<usize> {
        let size = c.u32()? as usize;
        let end = c.at + size;
        let mut sessions = 0;
        while c.at < end {
            c.u32()?; // handle
            let n = usize::from(c.u16()?);
            c.bytes(n)?; // nonce
            c.u8()?; // attributes
            let n = usize::from(c.u16()?);
            c.bytes(n)?; // hmac
            sessions += 1;
        }
        Some(sessions)
    }

    fn run(&mut self, command: &[u8]) -> Option<(u16, u32, Vec<u8>)> {
        let mut c = Cursor { data: command, at: 0 };
        let tag = c.u16()?;
        let size = c.u32()? as usize;
        let code = c.u32()?;
        if size != command.len() {
            return Some((0x8001, RC_SIZE, Vec::new()));
        }
        if !self.started && code != 0x144 {
            return Some((0x8001, RC_INITIALIZE, Vec::new()));
        }
        let sessions = tag == 0x8002;
        // Handles in the handle area, per command.
        let handles = match code {
            0x182 | 0x121 | 0x127 | 0x129 | 0x139 | 0x13a | 0x12b | 0x12e | 0x126 => 1,
            _ => 0,
        };
        let mut first_handle = 0;
        for i in 0..handles {
            let h = c.u32()?;
            if i == 0 {
                first_handle = h;
            }
        }
        let session_count = if sessions { Self::skip_auth(&mut c)? } else { 0 };
        let (rc, body) = match code {
            0x144 => {
                if self.started {
                    (RC_INITIALIZE, Vec::new())
                } else {
                    self.started = true;
                    (RC_SUCCESS, Vec::new())
                }
            }
            0x145 | 0x143 => (RC_SUCCESS, Vec::new()),
            0x142 => (RC_SUCCESS, 0u32.to_be_bytes().to_vec()),
            0x17c => (RC_SUCCESS, vec![0, 0, 0, 0, 0, 0]),
            0x17b => {
                let n = usize::from(c.u16()?).min(32);
                let mut bytes = vec![0u8; n];
                if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                    let _ = f.read_exact(&mut bytes);
                }
                let mut body = (n as u16).to_be_bytes().to_vec();
                body.extend_from_slice(&bytes);
                (RC_SUCCESS, body)
            }
            0x17a => self.get_capability(&mut c)?,
            0x17e => self.pcr_read(&mut c)?,
            0x181 => {
                let mut body = vec![0u8; 8 + 8 + 4 + 4 + 1];
                body[24] = 1;
                (RC_SUCCESS, body)
            }
            0x182 => {
                let pcr = first_handle as usize;
                if pcr >= PCRS {
                    return Some((0x8001, RC_VALUE | 0x100, Vec::new()));
                }
                let count = c.u32()?;
                for _ in 0..count.min(4) {
                    match c.u16()? {
                        ALG_SHA1 => {
                            let d = c.bytes(20)?;
                            let mut m = self.sha1[pcr].to_vec();
                            m.extend_from_slice(d);
                            self.sha1[pcr] = sha1(&m);
                        }
                        ALG_SHA256 => {
                            let d = c.bytes(32)?;
                            let mut m = self.sha256[pcr].to_vec();
                            m.extend_from_slice(d);
                            self.sha256[pcr] = sha256(&m);
                        }
                        _ => return Some((0x8001, 0x2c3, Vec::new())), // TPM_RC_HASH
                    }
                }
                self.update_counter += 1;
                (RC_SUCCESS, Vec::new())
            }
            // Hierarchy and dictionary-attack controls: accepted, no state to change.
            0x121 | 0x127 | 0x129 | 0x139 | 0x13a | 0x12e | 0x126 => (RC_SUCCESS, Vec::new()),
            0x12b => (RC_SUCCESS, vec![1, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0]),
            _ => return Some((0x8001, RC_COMMAND_CODE, Vec::new())),
        };
        if rc != RC_SUCCESS || !sessions {
            return Some((0x8001, rc, body));
        }
        // Session response: parameterSize, parameters, one empty password auth per session.
        let mut out = (body.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(&body);
        for _ in 0..session_count {
            out.extend_from_slice(&[0, 0, 1, 0, 0]);
        }
        Some((0x8002, RC_SUCCESS, out))
    }
}

impl TpmBackend for MiniTpm {
    fn execute(&mut self, command: &[u8]) -> Vec<u8> {
        self.commands += 1;
        match self.run(command) {
            Some((tag, rc, body)) => response(tag, rc, &body),
            None => response(0x8001, RC_SIZE, &[]),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TisState {
    Idle,
    Ready,
    Reception,
    Completion,
}

/// The TIS MMIO front end.
#[derive(Debug)]
pub struct TpmTis {
    backend: Box<dyn TpmBackend>,
    state: TisState,
    active: bool,
    int_enable: u32,
    command: Vec<u8>,
    response: Vec<u8>,
    read_at: usize,
}

const STS_VALID: u32 = 1 << 7;
const STS_COMMAND_READY: u32 = 1 << 6;
const STS_GO: u32 = 1 << 5;
const STS_DATA_AVAIL: u32 = 1 << 4;
const STS_EXPECT: u32 = 1 << 3;
const STS_SELFTEST_DONE: u32 = 1 << 2;
const STS_RETRY: u32 = 1 << 1;
const STS_FAMILY_TPM2: u32 = 1 << 26;

impl TpmTis {
    /// A TIS interface in front of `backend`.
    pub fn new(backend: Box<dyn TpmBackend>) -> Self {
        TpmTis {
            backend,
            state: TisState::Idle,
            active: false,
            int_enable: 0,
            command: Vec::new(),
            response: Vec::new(),
            read_at: 0,
        }
    }

    fn expected_len(&self) -> Option<usize> {
        (self.command.len() >= 6)
            .then(|| u32::from_be_bytes(self.command[2..6].try_into().unwrap()) as usize)
    }

    fn sts(&self) -> u32 {
        let mut sts = STS_VALID | STS_SELFTEST_DONE | STS_FAMILY_TPM2;
        let burst: u32 = match self.state {
            TisState::Idle => 0,
            TisState::Ready => {
                sts |= STS_COMMAND_READY;
                64
            }
            TisState::Reception => {
                if self.expected_len().is_none_or(|n| self.command.len() < n) {
                    sts |= STS_EXPECT;
                }
                64
            }
            TisState::Completion => {
                let left = self.response.len() - self.read_at;
                if left > 0 {
                    sts |= STS_DATA_AVAIL;
                }
                left.min(64) as u32
            }
        };
        sts | burst << 8
    }

    fn write_sts(&mut self, value: u32) {
        if value & STS_COMMAND_READY != 0 {
            self.command.clear();
            self.response.clear();
            self.read_at = 0;
            self.state = TisState::Ready;
        } else if value & STS_GO != 0 && self.state == TisState::Reception {
            let expected = self.expected_len().unwrap_or(0);
            if self.command.len() >= expected && expected >= 10 {
                self.command.truncate(expected);
                self.response = self.backend.execute(&self.command);
                self.read_at = 0;
                self.state = TisState::Completion;
            }
        } else if value & STS_RETRY != 0 && self.state == TisState::Completion {
            self.read_at = 0;
        }
    }

    fn fifo_write(&mut self, value: u64, bytes: usize) {
        if self.state == TisState::Ready {
            self.state = TisState::Reception;
        }
        if self.state != TisState::Reception {
            return;
        }
        for i in 0..bytes {
            if self.command.len() < MAX_BUFFER {
                self.command.push((value >> (i * 8)) as u8);
            }
        }
    }

    fn fifo_read(&mut self, bytes: usize) -> u64 {
        let mut value = 0u64;
        if self.state == TisState::Completion {
            for i in 0..bytes {
                if let Some(&b) = self.response.get(self.read_at) {
                    value |= u64::from(b) << (i * 8);
                    self.read_at += 1;
                }
            }
        }
        value
    }
}

impl MmioDevice for TpmTis {
    fn name(&self) -> &'static str {
        "tpm-tis"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        // Only locality 0 exists; the others read as "no register valid".
        if offset >= 0x1000 {
            return if offset & 0xfff == 0 { 0 } else { size.mask() };
        }
        let bytes = size.bytes() as usize;
        let value = match offset {
            0x00 => 0x80 | u64::from(self.active) << 5 | 1,
            0x08 => u64::from(self.int_enable),
            0x0c | 0x10 => 0,
            0x14 => 0x3000_0600, // TIS 1.3 for TPM 2.0, 64-byte transfers, polled
            0x18..=0x1b => u64::from(self.sts()) >> ((offset - 0x18) * 8),
            0x24..=0x27 | 0x80..=0x83 => self.fifo_read(bytes),
            0x30 => 0xffff_ffff,
            0xf00 => 0x0001_1014,
            0xf04 => 1,
            _ => 0,
        };
        value & size.mask()
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        if offset >= 0x1000 {
            return;
        }
        match offset {
            0x00 => {
                if value & 0x02 != 0 {
                    self.active = true; // requestUse: granted at once
                }
                if value & 0x20 != 0 {
                    self.active = false; // activeLocality: relinquish
                }
            }
            0x08 => self.int_enable = value as u32,
            0x18..=0x1b => self.write_sts((value as u32) << ((offset - 0x18) * 8)),
            0x24..=0x27 | 0x80..=0x83 => self.fifo_write(value, size.bytes() as usize),
            _ => {}
        }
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

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn hashes_match_known_vectors() {
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(&sha1(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(&sha256(&[0u8; 64]))[..8].len(), 8);
    }

    fn cmd(tis: &mut TpmTis, bytes: &[u8]) -> Vec<u8> {
        tis.write(0x00, AccessSize::U8, 0x02);
        assert_eq!(tis.read(0x00, AccessSize::U8) & 0x20, 0x20);
        tis.write(0x18, AccessSize::U32, u64::from(STS_COMMAND_READY));
        assert_ne!(tis.read(0x18, AccessSize::U32) as u32 & STS_COMMAND_READY, 0);
        for &b in bytes {
            tis.write(0x24, AccessSize::U8, u64::from(b));
        }
        assert_eq!(tis.read(0x18, AccessSize::U32) as u32 & STS_EXPECT, 0);
        tis.write(0x18, AccessSize::U32, u64::from(STS_GO));
        let mut out = Vec::new();
        while tis.read(0x18, AccessSize::U32) as u32 & STS_DATA_AVAIL != 0 {
            out.push(tis.read(0x24, AccessSize::U8) as u8);
        }
        out
    }

    #[test]
    fn tis_fifo_startup_capability_and_pcr_extend() {
        let mut tis = TpmTis::new(Box::new(MiniTpm::new()));
        assert_eq!(tis.read(0xf00, AccessSize::U32), 0x0001_1014);
        // Before Startup: TPM_RC_INITIALIZE.
        let r = cmd(&mut tis, &[0x80, 1, 0, 0, 0, 10, 0, 0, 1, 0x43]);
        assert_eq!(&r[6..10], &[0, 0, 1, 0]);
        let r = cmd(&mut tis, &[0x80, 1, 0, 0, 0, 12, 0, 0, 1, 0x44, 0, 0]);
        assert_eq!(&r[6..10], &[0, 0, 0, 0]);
        // GetCapability(TPM_PROPERTIES, PT_FAMILY_INDICATOR, 1).
        let r = cmd(
            &mut tis,
            &[0x80, 1, 0, 0, 0, 22, 0, 0, 1, 0x7a, 0, 0, 0, 6, 0, 0, 1, 0, 0, 0, 0, 1],
        );
        assert_eq!(&r[6..10], &[0, 0, 0, 0]);
        assert_eq!(&r[r.len() - 4..], &[0x32, 0x2e, 0x30, 0]);
        // PCR_Extend(PCR 0, SHA-256 of zeros) with a password session.
        let mut c = vec![0x80, 2, 0, 0, 0, 0, 0, 0, 1, 0x82, 0, 0, 0, 0];
        c.extend_from_slice(&[0, 0, 0, 9, 0x40, 0, 0, 9, 0, 0, 1, 0, 0]);
        c.extend_from_slice(&[0, 0, 0, 1, 0, 0x0b]);
        c.extend_from_slice(&[0u8; 32]);
        let n = c.len() as u32;
        c[2..6].copy_from_slice(&n.to_be_bytes());
        let r = cmd(&mut tis, &c);
        assert_eq!((&r[0..2], &r[6..10]), (&[0x80u8, 2][..], &[0u8, 0, 0, 0][..]));
        // PCR_Read(SHA-256, PCR 0) = SHA-256(32 zero bytes || 32 zero bytes).
        let r = cmd(
            &mut tis,
            &[0x80, 1, 0, 0, 0, 20, 0, 0, 1, 0x7e, 0, 0, 0, 1, 0, 0x0b, 3, 1, 0, 0],
        );
        assert_eq!(&r[r.len() - 32..], &sha256(&[0u8; 64]));
    }
}
