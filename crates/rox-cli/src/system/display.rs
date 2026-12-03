//! `--display vnc`: serve the guest's RAM framebuffer over VNC and feed input to virtio-input.

use std::time::{Duration, Instant};

use rox_system::Machine;
use rox_system::vnc::{VncInput, VncServer, keysym_to_evdev};

/// Linux BTN_LEFT/BTN_RIGHT/BTN_MIDDLE and REL_WHEEL / ABS_X / ABS_Y.
const BUTTONS: [(u8, u16); 3] = [(1, 0x110), (2, 0x112), (4, 0x111)];
const REL_WHEEL: u16 = 0x08;
const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
/// The virtio tablet's axis range (0..=0x7fff).
const ABS_MAX: u32 = 0x7fff;
/// How often the framebuffer is sampled while a viewer is connected.
const FRAME_INTERVAL: Duration = Duration::from_millis(40);
/// How often it is sampled with no viewer connected.
const IDLE_FRAME_INTERVAL: Duration = Duration::from_secs(1);

pub(crate) struct Display {
    server: VncServer,
    last_frame: Instant,
    buttons: u8,
    size: (u32, u32),
}

impl Display {
    pub(crate) fn start(port: u16) -> std::io::Result<Display> {
        let server = VncServer::start(port)?;
        eprintln!(
            "rox: VNC display on 127.0.0.1:{} (vncviewer 127.0.0.1::{})",
            server.port(),
            server.port()
        );
        Ok(Display {
            server,
            last_frame: Instant::now(),
            buttons: 0,
            size: (640, 480),
        })
    }

    /// Copy a new frame to the viewers (rate-limited) and inject their input.
    pub(crate) fn pump(&mut self, machine: &mut Machine) {
        for event in self.server.take_input() {
            match event {
                VncInput::Key { keysym, down } => {
                    if let Some(code) = keysym_to_evdev(keysym) {
                        machine.push_key(code, i32::from(down));
                    }
                }
                VncInput::Pointer { x, y, buttons } => {
                    let (w, h) = self.size;
                    let scale = |v: u16, extent: u32| {
                        (u32::from(v).min(extent.saturating_sub(1)) * ABS_MAX
                            / extent.saturating_sub(1).max(1)) as i32
                    };
                    machine.push_tablet_abs(ABS_X, scale(x, w));
                    machine.push_tablet_abs(ABS_Y, scale(y, h));
                    for (bit, code) in BUTTONS {
                        if (buttons ^ self.buttons) & bit != 0 {
                            machine.push_tablet_key(code, i32::from(buttons & bit != 0));
                        }
                    }
                    // Wheel "buttons" are press/release pairs: count the presses.
                    if buttons & 8 != 0 && self.buttons & 8 == 0 {
                        machine.push_tablet_rel(REL_WHEEL, 1);
                    }
                    if buttons & 16 != 0 && self.buttons & 16 == 0 {
                        machine.push_tablet_rel(REL_WHEEL, -1);
                    }
                    self.buttons = buttons;
                }
            }
        }
        // Without viewers, refresh rarely: just enough for a new viewer's ServerInit to
        // announce the current resolution.
        let interval = if self.server.clients() == 0 {
            IDLE_FRAME_INTERVAL
        } else {
            FRAME_INTERVAL
        };
        if self.last_frame.elapsed() < interval {
            return;
        }
        self.last_frame = Instant::now();
        let Some(fb) = machine.ramfb() else {
            return;
        };
        // XR24/AR24 (32-bit xRGB) is what EDK2's QemuRamfbDxe and Linux's ramfb driver use.
        if fb.width > 4096 || fb.height > 4096 || fb.stride < fb.width * 4 {
            return;
        }
        let len = fb.stride as usize * fb.height as usize;
        if let Ok(bytes) = machine.memory().ram().slice(fb.addr, len) {
            self.size = (fb.width, fb.height);
            self.server.publish(fb.width, fb.height, fb.stride, &bytes);
        }
    }
}
