//! A minimal, dependency-free VNC (RFB 3.8) server for the guest framebuffer.
//!
//! The server owns no guest state. The front end [`VncServer::publish`]es frames (a copy of
//! the ramfb pixels, 32-bit xRGB little-endian) and drains [`VncServer::take_input`] for key
//! and pointer events, which it feeds into virtio-input. One host thread accepts clients on
//! `127.0.0.1:port`; each client gets a thread that answers `FramebufferUpdateRequest`s with
//! raw-encoded rectangles (the whole requested area when the frame changed) and a
//! `DesktopSize` pseudo-rectangle when the guest changes resolution and the client supports it.
//!
//! Security type "None" only, bound to loopback: tunnel it (ssh -L) to view remotely.

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// One input event from a viewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VncInput {
    /// An X11 keysym went down or up.
    Key {
        /// X11 keysym.
        keysym: u32,
        /// Pressed (true) or released.
        down: bool,
    },
    /// Pointer position (framebuffer pixels) and button mask (bit 0 left, 1 middle, 2 right,
    /// 3/4 wheel up/down).
    Pointer {
        /// X in pixels.
        x: u16,
        /// Y in pixels.
        y: u16,
        /// RFB button mask.
        buttons: u8,
    },
}

#[derive(Debug, Default)]
struct Frame {
    width: u32,
    height: u32,
    /// xRGB pixels, `width * height`.
    pixels: Vec<u32>,
    /// Bumped on every change.
    serial: u64,
}

#[derive(Debug, Default)]
struct Shared {
    frame: Mutex<Frame>,
    changed: Condvar,
    input: Mutex<Vec<VncInput>>,
    clients: Mutex<u32>,
}

/// A running VNC server.
#[derive(Debug, Clone)]
pub struct VncServer {
    shared: Arc<Shared>,
    port: u16,
}

impl VncServer {
    /// Listen on `127.0.0.1:port` (0 picks a free port) and serve clients in the background.
    pub fn start(port: u16) -> io::Result<VncServer> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let port = listener.local_addr()?.port();
        let shared = Arc::new(Shared::default());
        {
            let mut frame = shared.frame.lock().unwrap();
            frame.width = 640;
            frame.height = 480;
            frame.pixels = vec![0; 640 * 480];
        }
        let accept = shared.clone();
        std::thread::Builder::new()
            .name("rox-vnc".into())
            .spawn(move || {
                for stream in listener.incoming().flatten() {
                    let shared = accept.clone();
                    let _ = std::thread::Builder::new()
                        .name("rox-vnc-client".into())
                        .spawn(move || {
                            *shared.clients.lock().unwrap() += 1;
                            let _ = serve(stream, &shared);
                            *shared.clients.lock().unwrap() -= 1;
                        });
                }
            })?;
        Ok(VncServer { shared, port })
    }

    /// The TCP port the server listens on.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Number of connected viewers (the front end can skip copying frames when zero).
    pub fn clients(&self) -> u32 {
        *self.shared.clients.lock().unwrap()
    }

    /// Publish a frame of 32-bit little-endian xRGB pixels with `stride` bytes per line.
    /// Viewers are only woken when the pixels or the size changed.
    pub fn publish(&self, width: u32, height: u32, stride: u32, bytes: &[u8]) {
        let mut pixels = Vec::with_capacity((width * height) as usize);
        for row in 0..height as usize {
            let start = row * stride as usize;
            let line = bytes.get(start..start + width as usize * 4).unwrap_or(&[]);
            pixels.extend(
                line.chunks_exact(4)
                    .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
            );
        }
        pixels.resize((width * height) as usize, 0);
        let mut frame = self.shared.frame.lock().unwrap();
        if frame.width == width && frame.height == height && frame.pixels == pixels {
            return;
        }
        frame.width = width;
        frame.height = height;
        frame.pixels = pixels;
        frame.serial += 1;
        self.shared.changed.notify_all();
    }

    /// Take the input events received since the last call.
    pub fn take_input(&self) -> Vec<VncInput> {
        core::mem::take(&mut *self.shared.input.lock().unwrap())
    }
}

#[derive(Clone, Copy, Debug)]
struct PixelFormat {
    bpp: u8,
    big_endian: bool,
    red_max: u16,
    green_max: u16,
    blue_max: u16,
    red_shift: u8,
    green_shift: u8,
    blue_shift: u8,
}

impl PixelFormat {
    const SERVER: PixelFormat = PixelFormat {
        bpp: 32,
        big_endian: false,
        red_max: 255,
        green_max: 255,
        blue_max: 255,
        red_shift: 16,
        green_shift: 8,
        blue_shift: 0,
    };

    fn encode(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0] = self.bpp;
        out[1] = if self.bpp == 32 { 24 } else { self.bpp };
        out[2] = u8::from(self.big_endian);
        out[3] = 1; // true colour
        out[4..6].copy_from_slice(&self.red_max.to_be_bytes());
        out[6..8].copy_from_slice(&self.green_max.to_be_bytes());
        out[8..10].copy_from_slice(&self.blue_max.to_be_bytes());
        out[10] = self.red_shift;
        out[11] = self.green_shift;
        out[12] = self.blue_shift;
        out
    }

    fn decode(b: &[u8]) -> PixelFormat {
        PixelFormat {
            bpp: b[0],
            big_endian: b[2] != 0,
            red_max: u16::from_be_bytes([b[4], b[5]]),
            green_max: u16::from_be_bytes([b[6], b[7]]),
            blue_max: u16::from_be_bytes([b[8], b[9]]),
            red_shift: b[10],
            green_shift: b[11],
            blue_shift: b[12],
        }
    }

    /// Append one xRGB pixel in this format.
    fn put(&self, out: &mut Vec<u8>, xrgb: u32) {
        let (r, g, b) = ((xrgb >> 16) & 0xff, (xrgb >> 8) & 0xff, xrgb & 0xff);
        let scale = |c: u32, max: u16| c * u32::from(max) / 255;
        let value = (scale(r, self.red_max) << self.red_shift)
            | (scale(g, self.green_max) << self.green_shift)
            | (scale(b, self.blue_max) << self.blue_shift);
        match (self.bpp, self.big_endian) {
            (8, _) => out.push(value as u8),
            (16, false) => out.extend_from_slice(&(value as u16).to_le_bytes()),
            (16, true) => out.extend_from_slice(&(value as u16).to_be_bytes()),
            (_, false) => out.extend_from_slice(&value.to_le_bytes()),
            (_, true) => out.extend_from_slice(&value.to_be_bytes()),
        }
    }
}

const ENCODING_DESKTOP_SIZE: i32 = -223;

/// Messages a client thread forwards from its reader.
enum ClientMsg {
    Update { incremental: bool },
    Format(PixelFormat),
    DesktopSize,
}

fn serve(mut stream: TcpStream, shared: &Arc<Shared>) -> io::Result<()> {
    stream.set_nodelay(true)?;
    stream.write_all(b"RFB 003.008\n")?;
    let mut version = [0u8; 12];
    stream.read_exact(&mut version)?;
    if &version[..4] != b"RFB " {
        return Ok(());
    }
    let v38 = &version[..11] >= b"RFB 003.007";
    if v38 {
        stream.write_all(&[1, 1])?; // one security type: None
        let mut choice = [0u8; 1];
        stream.read_exact(&mut choice)?;
        stream.write_all(&0u32.to_be_bytes())?; // SecurityResult OK
    } else {
        stream.write_all(&1u32.to_be_bytes())?; // RFB 3.3: server picks None
    }
    let mut shared_flag = [0u8; 1];
    stream.read_exact(&mut shared_flag)?;
    let (width, height) = {
        let frame = shared.frame.lock().unwrap();
        (frame.width, frame.height)
    };
    let name = b"rox";
    let mut init = Vec::new();
    init.extend_from_slice(&(width as u16).to_be_bytes());
    init.extend_from_slice(&(height as u16).to_be_bytes());
    init.extend_from_slice(&PixelFormat::SERVER.encode());
    init.extend_from_slice(&(name.len() as u32).to_be_bytes());
    init.extend_from_slice(name);
    stream.write_all(&init)?;

    // The reader thread parses client messages; this thread writes updates.
    let (tx, rx) = std::sync::mpsc::channel::<ClientMsg>();
    let mut reader = stream.try_clone()?;
    let input_shared = shared.clone();
    let wake = shared.clone();
    std::thread::spawn(move || {
        let _ = read_client(&mut reader, &tx, &input_shared);
        drop(tx);
        wake.changed.notify_all();
    });

    let mut format = PixelFormat::SERVER;
    let mut desktop_size = false;
    let mut sent_serial = u64::MAX;
    let (mut sent_w, mut sent_h) = (width, height);
    let mut pending: Option<bool> = None;
    loop {
        // Drain client messages.
        loop {
            match rx.try_recv() {
                Ok(ClientMsg::Format(f)) => format = f,
                Ok(ClientMsg::DesktopSize) => desktop_size = true,
                Ok(ClientMsg::Update { incremental }) => {
                    pending = Some(pending.map_or(incremental, |p| p && incremental));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => return Ok(()),
            }
        }
        let Some(incremental) = pending else {
            // Wait for a request.
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(ClientMsg::Format(f)) => format = f,
                Ok(ClientMsg::DesktopSize) => desktop_size = true,
                Ok(ClientMsg::Update { incremental }) => pending = Some(incremental),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            }
            continue;
        };
        let frame = shared.frame.lock().unwrap();
        if incremental && frame.serial == sent_serial {
            // Nothing new: wait for a change (bounded, so new client messages are seen).
            let _ = shared
                .changed
                .wait_timeout(frame, Duration::from_millis(50))
                .unwrap();
            continue;
        }
        let mut out = Vec::with_capacity(16 + frame.pixels.len() * 4);
        let resized = frame.width != sent_w || frame.height != sent_h;
        let rects: u16 = if resized && desktop_size { 2 } else { 1 };
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&rects.to_be_bytes());
        if resized && desktop_size {
            out.extend_from_slice(&[0, 0, 0, 0]);
            out.extend_from_slice(&(frame.width as u16).to_be_bytes());
            out.extend_from_slice(&(frame.height as u16).to_be_bytes());
            out.extend_from_slice(&ENCODING_DESKTOP_SIZE.to_be_bytes());
            sent_w = frame.width;
            sent_h = frame.height;
        }
        // Raw rectangle clipped to the size the client knows.
        let (w, h) = (frame.width.min(sent_w), frame.height.min(sent_h));
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&0i32.to_be_bytes());
        for row in 0..h as usize {
            let line = &frame.pixels[row * frame.width as usize..][..w as usize];
            for &pixel in line {
                format.put(&mut out, pixel);
            }
        }
        sent_serial = frame.serial;
        drop(frame);
        pending = None;
        stream.write_all(&out)?;
    }
}

fn read_client(
    stream: &mut TcpStream,
    tx: &std::sync::mpsc::Sender<ClientMsg>,
    shared: &Shared,
) -> io::Result<()> {
    loop {
        let mut kind = [0u8; 1];
        stream.read_exact(&mut kind)?;
        match kind[0] {
            0 => {
                let mut b = [0u8; 19];
                stream.read_exact(&mut b)?;
                let format = PixelFormat::decode(&b[3..]);
                if matches!(format.bpp, 8 | 16 | 32) {
                    let _ = tx.send(ClientMsg::Format(format));
                }
            }
            2 => {
                let mut b = [0u8; 3];
                stream.read_exact(&mut b)?;
                let count = u16::from_be_bytes([b[1], b[2]]) as usize;
                let mut list = vec![0u8; count * 4];
                stream.read_exact(&mut list)?;
                if list
                    .chunks_exact(4)
                    .any(|e| i32::from_be_bytes([e[0], e[1], e[2], e[3]]) == ENCODING_DESKTOP_SIZE)
                {
                    let _ = tx.send(ClientMsg::DesktopSize);
                }
            }
            3 => {
                let mut b = [0u8; 9];
                stream.read_exact(&mut b)?;
                let _ = tx.send(ClientMsg::Update {
                    incremental: b[0] != 0,
                });
            }
            4 => {
                let mut b = [0u8; 7];
                stream.read_exact(&mut b)?;
                shared.input.lock().unwrap().push(VncInput::Key {
                    keysym: u32::from_be_bytes([b[3], b[4], b[5], b[6]]),
                    down: b[0] != 0,
                });
            }
            5 => {
                let mut b = [0u8; 5];
                stream.read_exact(&mut b)?;
                shared.input.lock().unwrap().push(VncInput::Pointer {
                    buttons: b[0],
                    x: u16::from_be_bytes([b[1], b[2]]),
                    y: u16::from_be_bytes([b[3], b[4]]),
                });
            }
            6 => {
                let mut b = [0u8; 7];
                stream.read_exact(&mut b)?;
                let len = u32::from_be_bytes([b[3], b[4], b[5], b[6]]) as usize;
                let mut text = vec![0u8; len.min(1 << 20)];
                stream.read_exact(&mut text)?;
            }
            _ => return Ok(()), // unknown message: we cannot resynchronise
        }
    }
}

/// Map an X11 keysym to a Linux evdev key code (US layout). `None` for unmapped keys.
pub fn keysym_to_evdev(keysym: u32) -> Option<u16> {
    const ROW1: &[u8] = b"1234567890-=";
    const ROW1_SHIFT: &[u8] = b"!@#$%^&*()_+";
    const ROW2: &[u8] = b"qwertyuiop[]";
    const ROW2_SHIFT: &[u8] = b"QWERTYUIOP{}";
    const ROW3: &[u8] = b"asdfghjkl;'`";
    const ROW3_SHIFT: &[u8] = b"ASDFGHJKL:\"~";
    const ROW4: &[u8] = b"zxcvbnm,./";
    const ROW4_SHIFT: &[u8] = b"ZXCVBNM<>?";
    if keysym < 0x80 {
        let c = keysym as u8;
        let find = |row: &[u8], shifted: &[u8], base: u16| {
            row.iter()
                .position(|&k| k == c)
                .or_else(|| shifted.iter().position(|&k| k == c))
                .map(|i| base + i as u16)
        };
        return match c {
            b' ' => Some(57),
            b'\\' | b'|' => Some(43),
            _ => find(ROW1, ROW1_SHIFT, 2)
                .or_else(|| find(ROW2, ROW2_SHIFT, 16))
                .or_else(|| find(ROW3, ROW3_SHIFT, 30))
                .or_else(|| find(ROW4, ROW4_SHIFT, 44)),
        };
    }
    Some(match keysym {
        0xff08 => 14,                                     // BackSpace
        0xff09 => 15,                                     // Tab
        0xff0d => 28,                                     // Return
        0xff1b => 1,                                      // Escape
        0xffff => 111,                                    // Delete
        0xff50 => 102,                                    // Home
        0xff51 => 105,                                    // Left
        0xff52 => 103,                                    // Up
        0xff53 => 106,                                    // Right
        0xff54 => 108,                                    // Down
        0xff55 => 104,                                    // Page_Up
        0xff56 => 109,                                    // Page_Down
        0xff57 => 107,                                    // End
        0xff63 => 110,                                    // Insert
        0xffbe..=0xffc7 => 59 + (keysym - 0xffbe) as u16, // F1..F10
        0xffc8 => 87,                                     // F11
        0xffc9 => 88,                                     // F12
        0xffe1 => 42,                                     // Shift_L
        0xffe2 => 54,                                     // Shift_R
        0xffe3 => 29,                                     // Control_L
        0xffe4 => 97,                                     // Control_R
        0xffe5 => 58,                                     // Caps_Lock
        0xffe9 => 56,                                     // Alt_L
        0xffea => 100,                                    // Alt_R
        0xffeb => 125,                                    // Super_L
        0xffec => 126,                                    // Super_R
        0xff8d => 96,                                     // KP_Enter
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_n(stream: &mut TcpStream, n: usize) -> Vec<u8> {
        let mut buf = vec![0u8; n];
        stream.read_exact(&mut buf).unwrap();
        buf
    }

    #[test]
    fn handshake_update_and_input_round_trip() {
        let server = VncServer::start(0).unwrap();
        // A 2x2 frame before the client connects.
        let pixels: Vec<u8> = [0x00ff_0000u32, 0x0000_ff00, 0x0000_00ff, 0x00ff_ffff]
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect();
        server.publish(2, 2, 8, &pixels);
        let mut c = TcpStream::connect(("127.0.0.1", server.port())).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        assert_eq!(read_n(&mut c, 12), b"RFB 003.008\n");
        c.write_all(b"RFB 003.008\n").unwrap();
        assert_eq!(read_n(&mut c, 2), [1, 1]);
        c.write_all(&[1]).unwrap();
        assert_eq!(read_n(&mut c, 4), [0, 0, 0, 0]);
        c.write_all(&[1]).unwrap(); // shared
        let init = read_n(&mut c, 24);
        assert_eq!(&init[0..4], &[0, 2, 0, 2]);
        assert_eq!(init[4], 32);
        let name_len = u32::from_be_bytes(init[20..24].try_into().unwrap()) as usize;
        assert_eq!(read_n(&mut c, name_len), b"rox");
        // Full update request.
        c.write_all(&[3, 0, 0, 0, 0, 0, 0, 2, 0, 2]).unwrap();
        let header = read_n(&mut c, 4 + 12);
        assert_eq!(&header[2..4], &[0, 1]);
        assert_eq!(&header[8..12], &[0, 2, 0, 2]);
        let body = read_n(&mut c, 16);
        assert_eq!(&body[0..4], &0x00ff_0000u32.to_le_bytes());
        assert_eq!(&body[12..16], &0x00ff_ffffu32.to_le_bytes());
        // Key 'a' down, then a click at (1, 1).
        c.write_all(&[4, 1, 0, 0, 0, 0, 0, b'a']).unwrap();
        c.write_all(&[5, 1, 0, 1, 0, 1]).unwrap();
        let mut events = Vec::new();
        for _ in 0..100 {
            events.extend(server.take_input());
            if events.len() >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            events,
            [
                VncInput::Key {
                    keysym: u32::from(b'a'),
                    down: true
                },
                VncInput::Pointer {
                    x: 1,
                    y: 1,
                    buttons: 1
                }
            ]
        );
        // An incremental request is answered once the frame changes.
        c.write_all(&[3, 1, 0, 0, 0, 0, 0, 2, 0, 2]).unwrap();
        let changed: Vec<u8> = [0x0012_3456u32; 4]
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect();
        server.publish(2, 2, 8, &changed);
        let _ = read_n(&mut c, 16);
        assert_eq!(&read_n(&mut c, 4), &0x0012_3456u32.to_le_bytes());
    }

    #[test]
    fn keysyms_map_to_evdev() {
        assert_eq!(keysym_to_evdev(u32::from(b'a')), Some(30));
        assert_eq!(keysym_to_evdev(u32::from(b'A')), Some(30));
        assert_eq!(keysym_to_evdev(u32::from(b'1')), Some(2));
        assert_eq!(keysym_to_evdev(u32::from(b'!')), Some(2));
        assert_eq!(keysym_to_evdev(u32::from(b'q')), Some(16));
        assert_eq!(keysym_to_evdev(u32::from(b'/')), Some(53));
        assert_eq!(keysym_to_evdev(0xff0d), Some(28));
        assert_eq!(keysym_to_evdev(0xffbf), Some(60));
        assert_eq!(keysym_to_evdev(0x1234), None);
    }
}
