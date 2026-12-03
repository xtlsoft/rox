//! A GDB remote serial protocol (RSP) stub for rox's user-mode engines.
//!
//! The stub owns the connection, the breakpoint and watchpoint sets and the packet handling; the
//! engine owns execution. The engine calls [`Stub::stop`] whenever the guest stops (the first
//! instruction, a breakpoint, a finished single step, a watchpoint, a signal, a Ctrl-C) and gets
//! back how to resume. Between stops it consults [`Stub::is_breakpoint`], [`Stub::watches`] and
//! [`Stub::take_new_breakpoints`] to decide which code must not run translated.
//!
//! Supported: `qSupported`, `?`, `g`/`G`, `p`/`P`, `m`/`M`/`X`, `Z0`-`Z4`/`z0`-`z4`, `c`/`C`/`s`/`S`,
//! `vCont`, `H`, `T`, `qfThreadInfo`/`qsThreadInfo`, `qC`, `qAttached`, `QStartNoAckMode`,
//! `qXfer:features:read` (aarch64 core + fpu, or core + SVE), `qXfer:auxv:read`,
//! `qXfer:exec-file:read`, `D`, `k`/`vKill`, and the Ctrl-C interrupt byte.

use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};

use rox_state::{CpuState, PReg, ZReg};

/// Linux SIGTRAP.
pub const SIGTRAP: i32 = 5;
/// Linux SIGINT.
pub const SIGINT: i32 = 2;

/// What the engine exposes to the stub while the guest is stopped.
pub trait Target {
    /// Live guest thread ids.
    fn threads(&self) -> Vec<u32>;
    /// The thread that stopped (whose registers the engine holds live).
    fn current_thread(&self) -> u32;
    /// The architectural state of thread `tid`.
    fn cpu(&mut self, tid: u32) -> Option<&mut CpuState>;
    /// Read guest memory; false if any byte is not readable.
    fn read_memory(&mut self, addr: u64, buf: &mut [u8]) -> bool;
    /// Write guest memory (also read-only code, as a debugger may); false on failure.
    fn write_memory(&mut self, addr: u64, data: &[u8]) -> bool;
    /// The auxiliary vector image (pairs of little-endian u64, ending with AT_NULL).
    fn auxv(&self) -> Vec<u8>;
    /// Path of the executable.
    fn exec_file(&self) -> String;
    /// The SVE vector length in bytes, or None when the persona has no SVE.
    fn sve_vl_bytes(&self) -> Option<u32>;
}

/// Why the guest stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Stopped by a Linux signal (SIGTRAP for the initial stop and a finished step).
    Signal(i32),
    /// A software breakpoint (Z0) was reached.
    SwBreak,
    /// A hardware breakpoint (Z1) was reached.
    HwBreak,
    /// A watchpoint fired on an access to `addr`.
    Watch { kind: WatchKind, addr: u64 },
}

/// The access a watchpoint observes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchKind {
    /// Z2: stores.
    Write,
    /// Z3: loads.
    Read,
    /// Z4: loads and stores.
    Access,
}

/// One watchpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Watch {
    pub addr: u64,
    pub len: u64,
    pub kind: WatchKind,
}

impl Watch {
    /// Whether an access of `len` bytes at `addr` (a store when `write`) matches.
    pub fn hit(&self, addr: u64, len: u64, write: bool) -> bool {
        let kind_ok = match self.kind {
            WatchKind::Write => write,
            WatchKind::Read => !write,
            WatchKind::Access => true,
        };
        kind_ok && addr < self.addr.saturating_add(self.len) && self.addr < addr.saturating_add(len)
    }
}

/// How the engine resumes after a stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resume {
    /// Run, delivering `signal` (Linux number) first if given.
    Continue { signal: Option<i32> },
    /// Execute one instruction, delivering `signal` first if given.
    Step { signal: Option<i32> },
    /// The debugger detached: run freely to the end.
    Detach,
    /// The debugger killed the program.
    Kill,
}

/// Linux signal number to GDB's protocol signal number.
pub fn to_gdb_signal(linux: i32) -> u8 {
    match linux {
        7 => 10,  // SIGBUS
        10 => 30, // SIGUSR1
        12 => 31, // SIGUSR2
        16 => 0,  // SIGSTKFLT: no GDB equivalent
        17 => 20, // SIGCHLD
        18 => 19, // SIGCONT
        19 => 17, // SIGSTOP
        20 => 18, // SIGTSTP
        23 => 16, // SIGURG
        29 => 23, // SIGIO
        30 => 32, // SIGPWR
        31 => 12, // SIGSYS
        n if (0..=63).contains(&n) => n as u8,
        _ => 0,
    }
}

/// GDB's protocol signal number to Linux.
pub fn from_gdb_signal(gdb: u8) -> i32 {
    match gdb {
        10 => 7,
        30 => 10,
        31 => 12,
        20 => 17,
        19 => 18,
        17 => 19,
        18 => 20,
        16 => 23,
        23 => 29,
        32 => 30,
        12 => 31,
        n => n as i32,
    }
}

/// The debugger connection and its breakpoint state.
#[derive(Debug)]
pub struct Stub {
    stream: TcpStream,
    no_ack: bool,
    sw_breaks: BTreeSet<u64>,
    hw_breaks: BTreeSet<u64>,
    watches: Vec<Watch>,
    /// Breakpoints added since the engine last asked (it must drop translations covering them).
    added: Vec<u64>,
    /// The breakpoint set changed since the engine last asked.
    changed: bool,
    /// Thread selected by `Hg` (0 or -1 mean the current thread).
    g_thread: u32,
    last_stop: Option<(StopReason, u32)>,
    rx: Vec<u8>,
}

/// Maximum packet payload advertised in qSupported.
const PACKET_SIZE: usize = 0x8000;

impl Stub {
    /// Bind `address` (`PORT`, `:PORT` or `HOST:PORT`) and wait for one debugger connection.
    pub fn listen(address: &str) -> io::Result<Stub> {
        let address = if address.contains(':') {
            if address.starts_with(':') {
                format!("127.0.0.1{address}")
            } else {
                address.to_string()
            }
        } else {
            format!("127.0.0.1:{address}")
        };
        let addrs: Vec<_> = address.to_socket_addrs()?.collect();
        let listener = TcpListener::bind(&addrs[..])?;
        let local = listener.local_addr()?;
        eprintln!("rox: waiting for gdb on {local} (target remote {local})");
        let (stream, _) = listener.accept()?;
        Stub::from_stream(stream)
    }

    /// Use an already connected stream.
    pub fn from_stream(stream: TcpStream) -> io::Result<Stub> {
        stream.set_nodelay(true)?;
        Ok(Stub {
            stream,
            no_ack: false,
            sw_breaks: BTreeSet::new(),
            hw_breaks: BTreeSet::new(),
            watches: Vec::new(),
            added: Vec::new(),
            changed: false,
            g_thread: 0,
            last_stop: None,
            rx: Vec::new(),
        })
    }

    /// Whether a software or hardware breakpoint is set at `pc`.
    pub fn is_breakpoint(&self, pc: u64) -> Option<StopReason> {
        if self.sw_breaks.contains(&pc) {
            Some(StopReason::SwBreak)
        } else if self.hw_breaks.contains(&pc) {
            Some(StopReason::HwBreak)
        } else {
            None
        }
    }

    /// Whether any breakpoint is set.
    pub fn has_breakpoints(&self) -> bool {
        !self.sw_breaks.is_empty() || !self.hw_breaks.is_empty()
    }

    /// Every breakpoint address.
    pub fn breakpoints(&self) -> impl Iterator<Item = u64> + '_ {
        self.sw_breaks.iter().chain(self.hw_breaks.iter()).copied()
    }

    /// The active watchpoints.
    pub fn watches(&self) -> &[Watch] {
        &self.watches
    }

    /// The breakpoints added since the last call, and whether the set changed at all.
    pub fn take_new_breakpoints(&mut self) -> (Vec<u64>, bool) {
        let changed = std::mem::take(&mut self.changed);
        (std::mem::take(&mut self.added), changed)
    }

    /// Check, without blocking, whether the debugger sent the interrupt byte (Ctrl-C).
    pub fn poll_interrupt(&mut self) -> bool {
        if self.stream.set_nonblocking(true).is_err() {
            return false;
        }
        let mut buf = [0u8; 64];
        let mut interrupted = false;
        loop {
            match self.stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    for &byte in &buf[..n] {
                        if byte == 0x03 {
                            interrupted = true;
                        } else {
                            self.rx.push(byte);
                        }
                    }
                }
                Err(_) => break,
            }
        }
        let _ = self.stream.set_nonblocking(false);
        interrupted
    }

    /// Report the guest's exit with `code` and close the session.
    pub fn exited(&mut self, code: u8) {
        let _ = self.send(&format!("W{code:02x}"));
    }

    /// Report the guest's death by Linux signal `signo` and close the session.
    pub fn signaled(&mut self, signo: i32) {
        let _ = self.send(&format!("X{:02x}", to_gdb_signal(signo)));
    }

    /// The guest stopped. Report it (unless this is the initial stop, which gdb asks for with
    /// `?`) and serve the debugger until it resumes the guest.
    pub fn stop(&mut self, reason: StopReason, target: &mut dyn Target) -> Resume {
        let tid = target.current_thread();
        let initial = self.last_stop.is_none();
        self.last_stop = Some((reason, tid));
        self.g_thread = 0;
        if !initial && self.send(&stop_reply(reason, tid)).is_err() {
            return Resume::Detach;
        }
        loop {
            let packet = match self.recv() {
                Ok(Some(packet)) => packet,
                // A bare interrupt byte while stopped: report the stop again.
                Ok(None) => {
                    let _ = self.send(&stop_reply(reason, tid));
                    continue;
                }
                Err(_) => return Resume::Detach,
            };
            match self.handle(&packet, target) {
                Ok(Some(resume)) => return resume,
                Ok(None) => {}
                Err(_) => return Resume::Detach,
            }
        }
    }

    fn handle(&mut self, packet: &[u8], target: &mut dyn Target) -> io::Result<Option<Resume>> {
        let text = String::from_utf8_lossy(packet).into_owned();
        let (head, rest) = text.split_at(text.len().min(1));
        match head {
            "?" => {
                let (reason, tid) = self.last_stop.unwrap_or((StopReason::Signal(SIGTRAP), 0));
                self.send(&stop_reply(reason, tid))?;
            }
            "g" => {
                let tid = self.selected(target);
                let vl = target.sve_vl_bytes();
                let reply = match target.cpu(tid) {
                    Some(cpu) => hex(&all_registers(cpu, vl)),
                    None => "E01".into(),
                };
                self.send(&reply)?;
            }
            "G" => {
                let tid = self.selected(target);
                let vl = target.sve_vl_bytes();
                let bytes = unhex(rest);
                let ok = match (bytes, target.cpu(tid)) {
                    (Some(bytes), Some(cpu)) => {
                        set_all_registers(cpu, &bytes, vl);
                        true
                    }
                    _ => false,
                };
                self.send(if ok { "OK" } else { "E01" })?;
            }
            "p" => {
                let tid = self.selected(target);
                let vl = target.sve_vl_bytes();
                let reply = match (u32::from_str_radix(rest, 16), target.cpu(tid)) {
                    (Ok(n), Some(cpu)) => match register(cpu, n, vl) {
                        Some(bytes) => hex(&bytes),
                        None => "E01".into(),
                    },
                    _ => "E01".into(),
                };
                self.send(&reply)?;
            }
            "P" => {
                let tid = self.selected(target);
                let vl = target.sve_vl_bytes();
                let ok = rest.split_once('=').and_then(|(n, value)| {
                    let n = u32::from_str_radix(n, 16).ok()?;
                    let bytes = unhex(value)?;
                    let cpu = target.cpu(tid)?;
                    set_register(cpu, n, &bytes, vl).then_some(())
                });
                self.send(if ok.is_some() { "OK" } else { "E01" })?;
            }
            "m" => {
                let reply = parse_addr_len(rest)
                    .map(|(addr, len)| {
                        let len = len.min(PACKET_SIZE as u64 / 2) as usize;
                        let mut buf = vec![0u8; len];
                        if target.read_memory(addr, &mut buf) {
                            return hex(&buf);
                        }
                        // A partial read returns what is readable.
                        let mut got = Vec::new();
                        for i in 0..len as u64 {
                            let mut byte = [0u8];
                            if !target.read_memory(addr + i, &mut byte) {
                                break;
                            }
                            got.push(byte[0]);
                        }
                        if got.is_empty() {
                            "E14".into()
                        } else {
                            hex(&got)
                        }
                    })
                    .unwrap_or_else(|| "E01".into());
                self.send(&reply)?;
            }
            "M" => {
                let ok = rest.split_once(':').and_then(|(range, data)| {
                    let (addr, len) = parse_addr_len(range)?;
                    let bytes = unhex(data)?;
                    (bytes.len() as u64 == len && target.write_memory(addr, &bytes)).then_some(())
                });
                self.send(if ok.is_some() { "OK" } else { "E14" })?;
            }
            "X" => {
                // Binary data: find the ':' in the raw packet, not the lossy text.
                let ok = packet.iter().position(|&b| b == b':').and_then(|colon| {
                    let range = std::str::from_utf8(&packet[1..colon]).ok()?;
                    let (addr, len) = parse_addr_len(range)?;
                    let data = unescape(&packet[colon + 1..]);
                    if data.len() as u64 != len {
                        return None;
                    }
                    (len == 0 || target.write_memory(addr, &data)).then_some(())
                });
                self.send(if ok.is_some() { "OK" } else { "E14" })?;
            }
            "Z" | "z" => {
                let reply = self.breakpoint_packet(head == "Z", rest);
                self.send(reply)?;
            }
            "c" | "s" => {
                if let Some(pc) = parse_hex(rest)
                    && let Some(cpu) = target.cpu(target.current_thread())
                {
                    cpu.pc = pc;
                }
                return Ok(Some(if head == "c" {
                    Resume::Continue { signal: None }
                } else {
                    Resume::Step { signal: None }
                }));
            }
            "C" | "S" => {
                let mut parts = rest.split(';');
                let signal = parts
                    .next()
                    .and_then(|s| u8::from_str_radix(s, 16).ok())
                    .map(from_gdb_signal)
                    .filter(|&s| s != 0);
                if let Some(pc) = parts.next().and_then(parse_hex)
                    && let Some(cpu) = target.cpu(target.current_thread())
                {
                    cpu.pc = pc;
                }
                return Ok(Some(if head == "C" {
                    Resume::Continue { signal }
                } else {
                    Resume::Step { signal }
                }));
            }
            "H" => {
                // Hg selects the thread for register access; Hc is accepted (the engine
                // resumes every thread on continue and the stopped one on step).
                if let Some(tid) = rest.strip_prefix('g') {
                    self.g_thread = parse_thread(tid);
                }
                self.send("OK")?;
            }
            "T" => {
                let tid = parse_thread(rest);
                let alive = target.threads().contains(&tid);
                self.send(if alive { "OK" } else { "E01" })?;
            }
            "D" => {
                self.clear_all();
                self.send("OK")?;
                return Ok(Some(Resume::Detach));
            }
            "k" => return Ok(Some(Resume::Kill)),
            "q" | "Q" => self.query(&text, target)?,
            "v" => return self.v_packet(&text, target),
            _ => self.send("")?,
        }
        Ok(None)
    }

    fn selected(&self, target: &dyn Target) -> u32 {
        if self.g_thread == 0 || self.g_thread == u32::MAX {
            target.current_thread()
        } else {
            self.g_thread
        }
    }

    fn clear_all(&mut self) {
        self.sw_breaks.clear();
        self.hw_breaks.clear();
        self.watches.clear();
        self.changed = true;
    }

    fn breakpoint_packet(&mut self, insert: bool, rest: &str) -> &'static str {
        let mut parts = rest.split([',', ';']);
        let (Some(kind), Some(addr), Some(len)) = (
            parts.next(),
            parts.next().and_then(parse_hex),
            parts.next().and_then(parse_hex),
        ) else {
            return "E01";
        };
        match kind {
            "0" | "1" => {
                let set = if kind == "0" {
                    &mut self.sw_breaks
                } else {
                    &mut self.hw_breaks
                };
                if insert {
                    if set.insert(addr) {
                        self.added.push(addr);
                    }
                } else {
                    set.remove(&addr);
                }
                self.changed = true;
                "OK"
            }
            "2" | "3" | "4" => {
                let kind = match kind {
                    "2" => WatchKind::Write,
                    "3" => WatchKind::Read,
                    _ => WatchKind::Access,
                };
                let watch = Watch { addr, len, kind };
                if insert {
                    if !self.watches.contains(&watch) {
                        self.watches.push(watch);
                    }
                } else {
                    self.watches.retain(|w| *w != watch);
                }
                self.changed = true;
                "OK"
            }
            _ => "",
        }
    }

    fn query(&mut self, text: &str, target: &mut dyn Target) -> io::Result<()> {
        if text.starts_with("qSupported") {
            return self.send(&format!(
                "PacketSize={PACKET_SIZE:x};qXfer:features:read+;qXfer:auxv:read+;\
                 qXfer:exec-file:read+;swbreak+;hwbreak+;vContSupported+;QStartNoAckMode+"
            ));
        }
        if text == "QStartNoAckMode" {
            self.send("OK")?;
            self.no_ack = true;
            return Ok(());
        }
        if text == "qfThreadInfo" {
            let tids: Vec<String> = target.threads().iter().map(|t| format!("{t:x}")).collect();
            return self.send(&format!("m{}", tids.join(",")));
        }
        if text == "qsThreadInfo" {
            return self.send("l");
        }
        if text == "qC" {
            return self.send(&format!("QC{:x}", target.current_thread()));
        }
        if text == "qAttached" || text.starts_with("qAttached:") {
            // rox started the program, so quitting gdb kills it.
            return self.send("0");
        }
        if let Some(rest) = text.strip_prefix("qXfer:") {
            let mut parts = rest.splitn(4, ':');
            let (object, op, annex, range) = (
                parts.next().unwrap_or(""),
                parts.next().unwrap_or(""),
                parts.next().unwrap_or(""),
                parts.next().unwrap_or(""),
            );
            if op != "read" {
                return self.send("");
            }
            let data: Option<Vec<u8>> = match object {
                "features" => feature_xml(annex, target.sve_vl_bytes()).map(String::into_bytes),
                "auxv" => Some(target.auxv()),
                "exec-file" => Some(target.exec_file().into_bytes()),
                _ => return self.send(""),
            };
            let Some(data) = data else {
                return self.send("E00");
            };
            let Some((offset, len)) = parse_addr_len(range) else {
                return self.send("E01");
            };
            let offset = (offset as usize).min(data.len());
            let end = offset.saturating_add(len as usize).min(data.len());
            let mut reply = vec![if end == data.len() { b'l' } else { b'm' }];
            reply.extend(escape(&data[offset..end]));
            return self.send_bytes(&reply);
        }
        self.send("")
    }

    fn v_packet(&mut self, text: &str, target: &mut dyn Target) -> io::Result<Option<Resume>> {
        if text == "vCont?" {
            self.send("vCont;c;C;s;S")?;
            return Ok(None);
        }
        if let Some(actions) = text.strip_prefix("vCont;") {
            let current = target.current_thread();
            // The action that applies to the stopped thread decides: a step of it steps, else
            // the guest continues (with a signal if the action carries one).
            let mut chosen: Option<Resume> = None;
            for action in actions.split(';') {
                let (what, thread) = match action.split_once(':') {
                    Some((what, thread)) => (what, Some(parse_thread(thread))),
                    None => (action, None),
                };
                let applies = thread.is_none_or(|t| t == current || t == 0 || t == u32::MAX);
                if !applies || chosen.is_some() {
                    continue;
                }
                let signal = || {
                    u8::from_str_radix(&what[1..], 16)
                        .ok()
                        .map(from_gdb_signal)
                        .filter(|&s| s != 0)
                };
                chosen = match what.as_bytes().first() {
                    Some(b'c') => Some(Resume::Continue { signal: None }),
                    Some(b's') => Some(Resume::Step { signal: None }),
                    Some(b'C') => Some(Resume::Continue { signal: signal() }),
                    Some(b'S') => Some(Resume::Step { signal: signal() }),
                    _ => None,
                };
            }
            return match chosen {
                Some(resume) => Ok(Some(resume)),
                None => {
                    self.send("E01")?;
                    Ok(None)
                }
            };
        }
        if text.starts_with("vKill") {
            self.send("OK")?;
            return Ok(Some(Resume::Kill));
        }
        if text.starts_with("vMustReplyEmpty") {
            self.send("")?;
            return Ok(None);
        }
        self.send("")?;
        Ok(None)
    }

    /// Receive one packet. `Ok(None)` is a bare interrupt byte.
    fn recv(&mut self) -> io::Result<Option<Vec<u8>>> {
        loop {
            // Skip to the start of a packet.
            while let Some(&byte) = self.rx.first() {
                if byte == b'$' {
                    break;
                }
                self.rx.remove(0);
                if byte == 0x03 {
                    return Ok(None);
                }
            }
            if let Some(hash) = self.rx.iter().position(|&b| b == b'#')
                && self.rx.len() >= hash + 3
            {
                let body = self.rx[1..hash].to_vec();
                let sum = std::str::from_utf8(&self.rx[hash + 1..hash + 3])
                    .ok()
                    .and_then(|s| u8::from_str_radix(s, 16).ok());
                self.rx.drain(..hash + 3);
                let ok = sum == Some(checksum(&body));
                if !self.no_ack {
                    self.stream.write_all(if ok { b"+" } else { b"-" })?;
                }
                if ok {
                    return Ok(Some(body));
                }
                continue;
            }
            let mut buf = [0u8; 4096];
            let n = self.stream.read(&mut buf)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "gdb disconnected",
                ));
            }
            self.rx.extend_from_slice(&buf[..n]);
        }
    }

    fn send(&mut self, body: &str) -> io::Result<()> {
        self.send_bytes(body.as_bytes())
    }

    fn send_bytes(&mut self, body: &[u8]) -> io::Result<()> {
        let mut packet = Vec::with_capacity(body.len() + 4);
        packet.push(b'$');
        packet.extend_from_slice(body);
        packet.extend_from_slice(format!("#{:02x}", checksum(body)).as_bytes());
        loop {
            self.stream.write_all(&packet)?;
            if self.no_ack {
                return Ok(());
            }
            // Wait for the acknowledgement, keeping any following bytes.
            loop {
                if let Some(pos) = self.rx.iter().position(|&b| b == b'+' || b == b'-') {
                    let ack = self.rx[pos];
                    // Bytes before the ack (an interrupt) are not part of a packet.
                    self.rx.drain(..=pos);
                    if ack == b'+' {
                        return Ok(());
                    }
                    break;
                }
                let mut buf = [0u8; 4096];
                let n = self.stream.read(&mut buf)?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "gdb disconnected",
                    ));
                }
                self.rx.extend_from_slice(&buf[..n]);
            }
        }
    }
}

fn stop_reply(reason: StopReason, tid: u32) -> String {
    let thread = format!("thread:{tid:x};");
    match reason {
        StopReason::Signal(signo) => format!("T{:02x}{thread}", to_gdb_signal(signo)),
        StopReason::SwBreak => format!("T05swbreak:;{thread}"),
        StopReason::HwBreak => format!("T05hwbreak:;{thread}"),
        StopReason::Watch { kind, addr } => {
            let name = match kind {
                WatchKind::Write => "watch",
                WatchKind::Read => "rwatch",
                WatchKind::Access => "awatch",
            };
            format!("T05{name}:{addr:x};{thread}")
        }
    }
}

fn checksum(body: &[u8]) -> u8 {
    body.iter().fold(0u8, |sum, &b| sum.wrapping_add(b))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(text.get(i..i + 2)?, 16).ok())
        .collect()
}

fn parse_hex(text: &str) -> Option<u64> {
    if text.is_empty() {
        return None;
    }
    u64::from_str_radix(text, 16).ok()
}

fn parse_addr_len(text: &str) -> Option<(u64, u64)> {
    let (addr, len) = text.split_once(',')?;
    Some((parse_hex(addr)?, parse_hex(len)?))
}

/// A thread id: hex, `-1` (all) or `0` (any).
fn parse_thread(text: &str) -> u32 {
    if text == "-1" {
        u32::MAX
    } else {
        u32::from_str_radix(text, 16).unwrap_or(0)
    }
}

/// Escape binary data for a reply (`#`, `$`, `}` and `*`).
fn escape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for &byte in data {
        if matches!(byte, b'#' | b'$' | b'}' | b'*') {
            out.push(b'}');
            out.push(byte ^ 0x20);
        } else {
            out.push(byte);
        }
    }
    out
}

fn unescape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut iter = data.iter();
    while let Some(&byte) = iter.next() {
        if byte == b'}' {
            if let Some(&next) = iter.next() {
                out.push(next ^ 0x20);
            }
        } else {
            out.push(byte);
        }
    }
    out
}

// ---- registers -------------------------------------------------------------------------

/// GDB register numbers (the aarch64 numbering shared by the fpu and SVE layouts).
const SP: u32 = 31;
const PC: u32 = 32;
const CPSR: u32 = 33;
const V0: u32 = 34;
const FPSR: u32 = 66;
const FPCR: u32 = 67;
const P0: u32 = 68;
const FFR: u32 = 84;
const VG: u32 = 85;

fn last_register(vl: Option<u32>) -> u32 {
    if vl.is_some() { VG } else { FPCR }
}

fn register(cpu: &CpuState, n: u32, vl: Option<u32>) -> Option<Vec<u8>> {
    Some(match n {
        0..=30 => cpu.x[n as usize].to_le_bytes().to_vec(),
        SP => cpu.sp.to_le_bytes().to_vec(),
        PC => cpu.pc.to_le_bytes().to_vec(),
        CPSR => cpu.nzcv.to_le_bytes().to_vec(),
        34..=65 => {
            let index = (n - V0) as usize;
            match vl {
                None => cpu.v[index].to_le_bytes().to_vec(),
                Some(bytes) => cpu.z[index].to_bytes()[..bytes as usize].to_vec(),
            }
        }
        FPSR => cpu.fpsr.to_le_bytes().to_vec(),
        FPCR => cpu.fpcr.to_le_bytes().to_vec(),
        68..=83 | FFR => {
            let bytes = vl? as usize;
            let p = if n == FFR {
                cpu.ffr
            } else {
                cpu.p[(n - P0) as usize]
            };
            preg_bytes(&p)[..bytes / 8].to_vec()
        }
        VG => u64::from(vl? / 8).to_le_bytes().to_vec(),
        _ => return None,
    })
}

fn preg_bytes(p: &PReg) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, word) in p.words.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn set_register(cpu: &mut CpuState, n: u32, bytes: &[u8], vl: Option<u32>) -> bool {
    let Some(expected) = register(cpu, n, vl).map(|r| r.len()) else {
        return false;
    };
    if bytes.len() != expected {
        return false;
    }
    let u64_of = |b: &[u8]| u64::from_le_bytes(b[..8].try_into().unwrap());
    let u32_of = |b: &[u8]| u32::from_le_bytes(b[..4].try_into().unwrap());
    match n {
        0..=30 => cpu.x[n as usize] = u64_of(bytes),
        SP => cpu.sp = u64_of(bytes),
        PC => cpu.pc = u64_of(bytes),
        CPSR => cpu.nzcv = u32_of(bytes) & 0xf000_0000,
        34..=65 => {
            let index = (n - V0) as u8;
            match vl {
                None => cpu.set_vr(index, u128::from_le_bytes(bytes[..16].try_into().unwrap())),
                Some(_) => {
                    let mut z = cpu.z[index as usize].to_bytes();
                    z[..bytes.len()].copy_from_slice(bytes);
                    cpu.set_zr(index, ZReg::from_bytes(&z));
                }
            }
        }
        FPSR => cpu.fpsr = u32_of(bytes),
        FPCR => cpu.fpcr = u32_of(bytes),
        68..=83 | FFR => {
            let mut all = preg_bytes(if n == FFR {
                &cpu.ffr
            } else {
                &cpu.p[(n - P0) as usize]
            });
            all[..bytes.len()].copy_from_slice(bytes);
            let mut p = PReg::default();
            for (i, word) in p.words.iter_mut().enumerate() {
                *word = u64::from_le_bytes(all[i * 8..i * 8 + 8].try_into().unwrap());
            }
            if n == FFR {
                cpu.ffr = p;
            } else {
                cpu.p[(n - P0) as usize] = p;
            }
        }
        // The vector length is fixed by the persona.
        VG => {}
        _ => return false,
    }
    true
}

fn all_registers(cpu: &CpuState, vl: Option<u32>) -> Vec<u8> {
    let mut out = Vec::new();
    for n in 0..=last_register(vl) {
        if let Some(bytes) = register(cpu, n, vl) {
            out.extend(bytes);
        }
    }
    out
}

fn set_all_registers(cpu: &mut CpuState, bytes: &[u8], vl: Option<u32>) {
    let mut at = 0;
    for n in 0..=last_register(vl) {
        let Some(len) = register(cpu, n, vl).map(|r| r.len()) else {
            continue;
        };
        if at + len > bytes.len() {
            break;
        }
        set_register(cpu, n, &bytes[at..at + len], vl);
        at += len;
    }
}

/// The target description documents.
fn feature_xml(annex: &str, vl: Option<u32>) -> Option<String> {
    match annex {
        "target.xml" => {
            let vector = if vl.is_some() { "sve" } else { "fpu" };
            Some(format!(
                r#"<?xml version="1.0"?>
<!DOCTYPE target SYSTEM "gdb-target.dtd">
<target version="1.0">
  <architecture>aarch64</architecture>
  <osabi>GNU/Linux</osabi>
  <xi:include href="aarch64-core.xml"/>
  <xi:include href="aarch64-{vector}.xml"/>
</target>
"#
            ))
        }
        "aarch64-core.xml" => {
            let mut xml = String::from(
                r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.aarch64.core">
  <flags id="cpsr_flags" size="4">
    <field name="SP" start="0" end="0"/>
    <field name="EL" start="2" end="3"/>
    <field name="nRW" start="4" end="4"/>
    <field name="F" start="6" end="6"/>
    <field name="I" start="7" end="7"/>
    <field name="A" start="8" end="8"/>
    <field name="D" start="9" end="9"/>
    <field name="IL" start="20" end="20"/>
    <field name="SS" start="21" end="21"/>
    <field name="V" start="28" end="28"/>
    <field name="C" start="29" end="29"/>
    <field name="Z" start="30" end="30"/>
    <field name="N" start="31" end="31"/>
  </flags>
"#,
            );
            for i in 0..31 {
                xml.push_str(&format!(
                    "  <reg name=\"x{i}\" bitsize=\"64\" type=\"int\" regnum=\"{i}\"/>\n"
                ));
            }
            xml.push_str(
                r#"  <reg name="sp" bitsize="64" type="data_ptr" regnum="31"/>
  <reg name="pc" bitsize="64" type="code_ptr" regnum="32"/>
  <reg name="cpsr" bitsize="32" type="cpsr_flags" regnum="33"/>
</feature>
"#,
            );
            Some(xml)
        }
        "aarch64-fpu.xml" => {
            let mut xml = String::from(
                r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.aarch64.fpu">
  <vector id="v2d" type="ieee_double" count="2"/>
  <vector id="v2u" type="uint64" count="2"/>
  <vector id="v2i" type="int64" count="2"/>
  <vector id="v4f" type="ieee_single" count="4"/>
  <vector id="v4u" type="uint32" count="4"/>
  <vector id="v4i" type="int32" count="4"/>
  <vector id="v8u" type="uint16" count="8"/>
  <vector id="v8i" type="int16" count="8"/>
  <vector id="v16u" type="uint8" count="16"/>
  <vector id="v16i" type="int8" count="16"/>
  <vector id="v1u" type="uint128" count="1"/>
  <vector id="v1i" type="int128" count="1"/>
  <union id="vnd"><field name="f" type="v2d"/><field name="u" type="v2u"/><field name="s" type="v2i"/></union>
  <union id="vns"><field name="f" type="v4f"/><field name="u" type="v4u"/><field name="s" type="v4i"/></union>
  <union id="vnh"><field name="u" type="v8u"/><field name="s" type="v8i"/></union>
  <union id="vnb"><field name="u" type="v16u"/><field name="s" type="v16i"/></union>
  <union id="vnq"><field name="u" type="v1u"/><field name="s" type="v1i"/></union>
  <union id="aarch64v">
    <field name="d" type="vnd"/><field name="s" type="vns"/><field name="h" type="vnh"/>
    <field name="b" type="vnb"/><field name="q" type="vnq"/>
  </union>
"#,
            );
            for i in 0..32 {
                xml.push_str(&format!(
                    "  <reg name=\"v{i}\" bitsize=\"128\" type=\"aarch64v\" regnum=\"{}\"/>\n",
                    V0 + i
                ));
            }
            xml.push_str(
                r#"  <reg name="fpsr" bitsize="32" regnum="66"/>
  <reg name="fpcr" bitsize="32" regnum="67"/>
</feature>
"#,
            );
            Some(xml)
        }
        "aarch64-sve.xml" => {
            let bytes = vl?;
            let (d, s, h, b, q) = (bytes / 8, bytes / 4, bytes / 2, bytes, bytes / 16);
            let mut xml = format!(
                r#"<?xml version="1.0"?>
<!DOCTYPE feature SYSTEM "gdb-target.dtd">
<feature name="org.gnu.gdb.aarch64.sve">
  <vector id="svevdf" type="ieee_double" count="{d}"/>
  <vector id="svevdu" type="uint64" count="{d}"/>
  <vector id="svevds" type="int64" count="{d}"/>
  <vector id="svevsf" type="ieee_single" count="{s}"/>
  <vector id="svevsu" type="uint32" count="{s}"/>
  <vector id="svevss" type="int32" count="{s}"/>
  <vector id="svevhu" type="uint16" count="{h}"/>
  <vector id="svevhs" type="int16" count="{h}"/>
  <vector id="svevbu" type="uint8" count="{b}"/>
  <vector id="svevbs" type="int8" count="{b}"/>
  <vector id="svevqu" type="uint128" count="{q}"/>
  <vector id="svevqs" type="int128" count="{q}"/>
  <union id="svevnd"><field name="f" type="svevdf"/><field name="u" type="svevdu"/><field name="s" type="svevds"/></union>
  <union id="svevns"><field name="f" type="svevsf"/><field name="u" type="svevsu"/><field name="s" type="svevss"/></union>
  <union id="svevnh"><field name="u" type="svevhu"/><field name="s" type="svevhs"/></union>
  <union id="svevnb"><field name="u" type="svevbu"/><field name="s" type="svevbs"/></union>
  <union id="svevnq"><field name="u" type="svevqu"/><field name="s" type="svevqs"/></union>
  <union id="svev">
    <field name="q" type="svevnq"/><field name="d" type="svevnd"/><field name="s" type="svevns"/>
    <field name="h" type="svevnh"/><field name="b" type="svevnb"/>
  </union>
  <vector id="svep" type="uint8" count="{p}"/>
"#,
                p = bytes / 8
            );
            for i in 0..32 {
                xml.push_str(&format!(
                    "  <reg name=\"z{i}\" bitsize=\"{}\" type=\"svev\" regnum=\"{}\"/>\n",
                    bytes * 8,
                    V0 + i
                ));
            }
            xml.push_str("  <reg name=\"fpsr\" bitsize=\"32\" type=\"int\" regnum=\"66\"/>\n");
            xml.push_str("  <reg name=\"fpcr\" bitsize=\"32\" type=\"int\" regnum=\"67\"/>\n");
            for i in 0..16 {
                xml.push_str(&format!(
                    "  <reg name=\"p{i}\" bitsize=\"{}\" type=\"svep\" regnum=\"{}\"/>\n",
                    bytes,
                    P0 + i
                ));
            }
            xml.push_str(&format!(
                "  <reg name=\"ffr\" bitsize=\"{bytes}\" type=\"svep\" regnum=\"84\"/>\n\
                 \x20 <reg name=\"vg\" bitsize=\"64\" type=\"int\" regnum=\"85\"/>\n</feature>\n"
            ));
            Some(xml)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_round_trip() {
        assert_eq!(checksum(b"OK"), 0x9a);
        assert_eq!(unhex("00ff10"), Some(vec![0, 0xff, 0x10]));
        assert_eq!(unescape(&escape(b"a#b}c$*")), b"a#b}c$*");
        assert_eq!(parse_addr_len("4000,10"), Some((0x4000, 0x10)));
        assert_eq!(
            stop_reply(StopReason::SwBreak, 0x2a),
            "T05swbreak:;thread:2a;"
        );
        assert_eq!(stop_reply(StopReason::Signal(7), 1), "T0athread:1;");
    }

    #[test]
    fn registers_cover_core_fpu_and_sve() {
        let mut cpu = CpuState::new();
        cpu.x[3] = 0x1122;
        cpu.pc = 0x40_0000;
        cpu.set_vr(1, 0xabcd);
        let regs = all_registers(&cpu, None);
        assert_eq!(regs.len(), 31 * 8 + 8 + 8 + 4 + 32 * 16 + 4 + 4);
        let mut other = CpuState::new();
        set_all_registers(&mut other, &regs, None);
        assert_eq!(
            (other.x[3], other.pc, other.v[1]),
            (0x1122, 0x40_0000, 0xabcd)
        );
        let sve = all_registers(&cpu, Some(32));
        assert_eq!(sve.len(), 31 * 8 + 8 + 8 + 4 + 32 * 32 + 4 + 4 + 17 * 4 + 8);
        assert_eq!(
            register(&cpu, VG, Some(32)),
            Some(4u64.to_le_bytes().to_vec())
        );
        assert!(set_register(&mut other, V0 + 2, &[7u8; 32], Some(32)));
        assert_eq!(other.v[2], u128::from_le_bytes([7u8; 16]));
        assert!(
            feature_xml("aarch64-sve.xml", Some(32))
                .unwrap()
                .contains("z31")
        );
        assert!(feature_xml("aarch64-sve.xml", None).is_none());
    }

    #[test]
    fn signals_map_both_ways() {
        for linux in 1..32 {
            if linux == 16 {
                continue;
            }
            assert_eq!(from_gdb_signal(to_gdb_signal(linux)), linux, "{linux}");
        }
    }
}
