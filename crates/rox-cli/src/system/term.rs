//! Terminal handling for the guest console: raw mode on a tty, restored on every exit path.
//!
//! Raw mode follows qemu's `-nographic` stdio backend: no echo, no line editing, no
//! signal keys (Ctrl-C reaches the guest), output post-processing left on. The saved settings
//! are restored when the [`RawGuard`] drops, from the panic hook, and from a handler for the
//! termination signals (SIGTERM, SIGHUP, SIGQUIT) that then re-raises the signal so the exit
//! status still says how rox died.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// glibc's `struct termios` on Linux (x86-64 and aarch64).
#[repr(C)]
#[derive(Clone, Copy)]
struct Termios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; 32],
    c_ispeed: u32,
    c_ospeed: u32,
}

const TCSANOW: i32 = 0;
const IGNBRK: u32 = 0o1;
const BRKINT: u32 = 0o2;
const PARMRK: u32 = 0o10;
const ISTRIP: u32 = 0o40;
const INLCR: u32 = 0o100;
const IGNCR: u32 = 0o200;
const ICRNL: u32 = 0o400;
const IXON: u32 = 0o2000;
const OPOST: u32 = 0o1;
const ISIG: u32 = 0o1;
const ICANON: u32 = 0o2;
const ECHO: u32 = 0o10;
const ECHONL: u32 = 0o100;
const IEXTEN: u32 = 0o100000;
const VTIME: usize = 5;
const VMIN: usize = 6;

const SIGHUP: i32 = 1;
const SIGQUIT: i32 = 3;
const SIGTERM: i32 = 15;
const SIG_DFL: usize = 0;

unsafe extern "C" {
    fn isatty(fd: i32) -> i32;
    fn tcgetattr(fd: i32, termios: *mut Termios) -> i32;
    fn tcsetattr(fd: i32, action: i32, termios: *const Termios) -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
    fn raise(sig: i32) -> i32;
}

static SAVED: OnceLock<Termios> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Put the original terminal settings back (idempotent, async-signal-safe).
fn restore() {
    if ACTIVE.swap(false, Ordering::SeqCst)
        && let Some(saved) = SAVED.get()
    {
        // SAFETY: `saved` is a valid termios read by tcgetattr; tcsetattr is
        // async-signal-safe.
        unsafe { tcsetattr(0, TCSANOW, saved) };
    }
}

extern "C" fn on_signal(sig: i32) {
    restore();
    // SAFETY: resetting the disposition and re-raising are async-signal-safe.
    unsafe {
        signal(sig, SIG_DFL);
        raise(sig);
    }
}

/// Whether stdin is a terminal (a person typing rather than a script).
pub(crate) fn stdin_is_tty() -> bool {
    // SAFETY: isatty only inspects the descriptor.
    unsafe { isatty(0) == 1 }
}

/// Raw mode for as long as the guard lives; a no-op when stdin is not a terminal.
pub(crate) struct RawGuard {
    active: bool,
}

impl RawGuard {
    pub(crate) fn enter() -> RawGuard {
        // SAFETY: isatty only inspects the descriptor.
        if unsafe { isatty(0) } != 1 {
            return RawGuard { active: false };
        }
        // SAFETY: Termios is plain old data; tcgetattr fills it.
        let mut tio: Termios = unsafe { std::mem::zeroed() };
        // SAFETY: fd 0 is a terminal and `tio` is writable.
        if unsafe { tcgetattr(0, &mut tio) } != 0 {
            return RawGuard { active: false };
        }
        let _ = SAVED.set(tio);
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore();
            previous(info);
        }));
        for sig in [SIGHUP, SIGQUIT, SIGTERM] {
            // SAFETY: `on_signal` only calls async-signal-safe functions.
            unsafe { signal(sig, on_signal as extern "C" fn(i32) as usize) };
        }
        let mut raw = tio;
        raw.c_iflag &= !(IGNBRK | BRKINT | PARMRK | ISTRIP | INLCR | IGNCR | ICRNL | IXON);
        raw.c_oflag |= OPOST;
        raw.c_lflag &= !(ECHO | ECHONL | ICANON | ISIG | IEXTEN);
        raw.c_cc[VMIN] = 1;
        raw.c_cc[VTIME] = 0;
        ACTIVE.store(true, Ordering::SeqCst);
        // SAFETY: `raw` is a valid termios derived from the current one.
        if unsafe { tcsetattr(0, TCSANOW, &raw) } != 0 {
            ACTIVE.store(false, Ordering::SeqCst);
            return RawGuard { active: false };
        }
        RawGuard { active: true }
    }
}

impl Drop for RawGuard {
    fn drop(&mut self) {
        if self.active {
            restore();
        }
    }
}

/// Print a status line to stderr (output post-processing stays on in raw mode, so `\n` is
/// enough).
pub(crate) fn eprint_raw(text: &str) {
    use std::io::Write;
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(text.as_bytes());
    let _ = err.flush();
}
