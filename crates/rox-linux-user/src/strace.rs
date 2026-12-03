//! Engine-independent system call tracing (`rox --strace`).
//!
//! Every engine funnels guest system calls through the shared syscall layer, so the tracer sits
//! there too: [`enter`] formats the call before it runs and [`exit`] prints it with the result,
//! in qemu's `-strace` style:
//!
//! ```text
//! 1234 openat(AT_FDCWD,"/etc/passwd",O_RDONLY|O_CLOEXEC) = 3
//! 1234 read(3,"root:x:0:0:root:/root:/bin/ash\n"...,4096) = 1024
//! 1234 openat(AT_FDCWD,"/nope",O_RDONLY) = -1 errno=2 (No such file or directory)
//! 1234 exit_group(0)
//! ```
//!
//! Tracing is off unless [`init`] enabled it; the hot path then costs one relaxed atomic load
//! per system call ([`enabled`]). Output goes to stderr or to the file given to [`init`]; each
//! call is a single `write` so lines from forked guest processes do not interleave.

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use rox_mem::Memory;

use crate::syscall::{SyscallOutcome, syscall_name};

static ENABLED: AtomicBool = AtomicBool::new(false);
static SINK: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// Longest prefix of a data buffer shown in a trace line.
const BUF_SHOWN: usize = 32;
/// Longest C string read from guest memory.
const STR_MAX: usize = 4096;
/// Most argv/envp entries shown for execve.
const VEC_SHOWN: usize = 32;

/// Turn tracing on, writing to `path` (appending) or to stderr when `path` is `None`.
pub fn init(path: Option<&std::path::Path>) -> std::io::Result<()> {
    if let Some(path) = path {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        *SINK.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
    }
    ENABLED.store(true, Ordering::Relaxed);
    Ok(())
}

/// Whether tracing is on. This is the only check on the untraced path.
#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Write one finished line to the trace sink.
fn emit(line: &str) {
    let mut sink = SINK.lock().unwrap_or_else(|e| e.into_inner());
    match sink.as_mut() {
        Some(file) => {
            let _ = file.write_all(line.as_bytes());
        }
        None => {
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
    }
}

/// A call formatted at entry, waiting for its result.
#[derive(Debug, Clone)]
pub struct Pending {
    pid: u32,
    nr: u64,
    args: [u64; 6],
    /// The formatted argument list, or `None` when it is formatted at exit (calls whose
    /// arguments include an output buffer).
    text: Option<String>,
}

/// Argument renderings.
#[derive(Clone, Copy)]
enum A {
    /// Signed decimal.
    D,
    /// Hexadecimal.
    X,
    /// Pointer: hex, or NULL.
    P,
    /// Directory descriptor: AT_FDCWD or decimal.
    Dfd,
    /// NUL-terminated string.
    S,
    /// Input buffer whose length is argument `n`.
    In(usize),
    /// Output buffer filled by the call; its length is the return value.
    Out,
    /// open(2) flags.
    OFlags,
    /// Octal mode.
    Mode,
    /// mmap/mprotect protection.
    Prot,
    /// mmap flags.
    MapFlags,
    /// Signal number.
    Sig,
    /// NULL-terminated vector of strings (execve argv/envp).
    Vec,
    /// lseek whence.
    Whence,
    /// clock id.
    Clock,
}

/// How the result is shown.
#[derive(Clone, Copy, PartialEq, Eq)]
enum R {
    Dec,
    Hex,
}

/// Signature of the calls that get more than hex arguments.
fn signature(nr: u64) -> Option<(&'static [A], R)> {
    use A::*;
    let sig: (&'static [A], R) = match nr {
        17 => (&[Out, D], R::Dec),                      // getcwd
        23 => (&[D], R::Dec),                           // dup
        24 => (&[D, D, X], R::Dec),                     // dup3
        25 => (&[D, D, X], R::Dec),                     // fcntl
        29 => (&[D, X, X], R::Dec),                     // ioctl
        34 => (&[Dfd, S, Mode], R::Dec),                // mkdirat
        35 => (&[Dfd, S, X], R::Dec),                   // unlinkat
        36 => (&[S, Dfd, S], R::Dec),                   // symlinkat
        37 => (&[Dfd, S, Dfd, S, X], R::Dec),           // linkat
        38 => (&[Dfd, S, Dfd, S], R::Dec),              // renameat
        43 => (&[S, P], R::Dec),                        // statfs
        44 => (&[D, P], R::Dec),                        // fstatfs
        46 => (&[D, D], R::Dec),                        // ftruncate
        48 => (&[Dfd, S, X], R::Dec),                   // faccessat
        49 => (&[S], R::Dec),                           // chdir
        50 => (&[D], R::Dec),                           // fchdir
        51 => (&[S], R::Dec),                           // chroot
        52 => (&[D, Mode], R::Dec),                     // fchmod
        53 => (&[Dfd, S, Mode], R::Dec),                // fchmodat
        54 => (&[Dfd, S, D, D, X], R::Dec),             // fchownat
        56 => (&[Dfd, S, OFlags, Mode], R::Dec),        // openat
        57 => (&[D], R::Dec),                           // close
        59 => (&[P, OFlags], R::Dec),                   // pipe2
        61 => (&[D, P, D], R::Dec),                     // getdents64
        62 => (&[D, D, Whence], R::Dec),                // lseek
        63 => (&[D, Out, D], R::Dec),                   // read
        64 => (&[D, In(2), D], R::Dec),                 // write
        65 => (&[D, P, D], R::Dec),                     // readv
        66 => (&[D, P, D], R::Dec),                     // writev
        67 => (&[D, Out, D, D], R::Dec),                // pread64
        68 => (&[D, In(2), D, D], R::Dec),              // pwrite64
        78 => (&[Dfd, S, Out, D], R::Dec),              // readlinkat
        79 => (&[Dfd, S, P, X], R::Dec),                // newfstatat
        80 => (&[D, P], R::Dec),                        // fstat
        93 => (&[D], R::Dec),                           // exit
        94 => (&[D], R::Dec),                           // exit_group
        96 => (&[P], R::Dec),                           // set_tid_address
        98 => (&[P, D, D, P, P, D], R::Dec),            // futex
        99 => (&[P, D], R::Dec),                        // set_robust_list
        101 => (&[P, P], R::Dec),                       // nanosleep
        113 => (&[Clock, P], R::Dec),                   // clock_gettime
        115 => (&[Clock, X, P, P], R::Dec),             // clock_nanosleep
        124 => (&[], R::Dec),                           // sched_yield
        129 => (&[D, Sig], R::Dec),                     // kill
        130 => (&[D, Sig], R::Dec),                     // tkill
        131 => (&[D, D, Sig], R::Dec),                  // tgkill
        134 => (&[Sig, P, P, D], R::Dec),               // rt_sigaction
        135 => (&[D, P, P, D], R::Dec),                 // rt_sigprocmask
        139 => (&[], R::Dec),                           // rt_sigreturn
        160 => (&[P], R::Dec),                          // uname
        167 => (&[D, X, X, X, X], R::Dec),              // prctl
        172..=178 => (&[], R::Dec),                     // getpid .. gettid
        198 => (&[D, D, D], R::Dec),                    // socket
        203 => (&[D, P, D], R::Dec),                    // connect
        214 => (&[P], R::Hex),                          // brk
        215 => (&[P, D], R::Dec),                       // munmap
        216 => (&[P, D, D, X, P], R::Hex),              // mremap
        220 => (&[X, P, P, P, P], R::Dec),              // clone
        221 => (&[S, Vec, P], R::Dec),                  // execve
        222 => (&[P, D, Prot, MapFlags, D, X], R::Hex), // mmap
        226 => (&[P, D, Prot], R::Dec),                 // mprotect
        233 => (&[P, D, D], R::Dec),                    // madvise
        260 => (&[D, P, X, P], R::Dec),                 // wait4
        261 => (&[D, D, P, P], R::Dec),                 // prlimit64
        276 => (&[Dfd, S, Dfd, S, X], R::Dec),          // renameat2
        278 => (&[P, D, X], R::Dec),                    // getrandom
        279 => (&[S, X], R::Dec),                       // memfd_create
        281 => (&[Dfd, S, Vec, P, X], R::Dec),          // execveat
        291 => (&[Dfd, S, X, X, P], R::Dec),            // statx
        293 => (&[P, D, X, X], R::Dec),                 // rseq
        435 => (&[P, D], R::Dec),                       // clone3
        437 => (&[Dfd, S, P, D], R::Dec),               // openat2
        439 => (&[Dfd, S, X, X], R::Dec),               // faccessat2
        _ => return None,
    };
    Some(sig)
}

/// Format a call at entry. Returns `None` when tracing is off.
pub fn enter<M: Memory + ?Sized>(pid: u32, nr: u64, args: [u64; 6], mem: &M) -> Option<Pending> {
    if !enabled() {
        return None;
    }
    let deferred = signature(nr).is_some_and(|(sig, _)| sig.iter().any(|a| matches!(a, A::Out)));
    let text = (!deferred).then(|| format_args_list(nr, &args, mem, None));
    let pending = Pending {
        pid,
        nr,
        args,
        text,
    };
    // A call that does not return to the caller is printed right away.
    if matches!(nr, 93 | 94) {
        let mut line = head(&pending, mem, None);
        line.push('\n');
        emit(&line);
    }
    Some(pending)
}

fn head<M: Memory + ?Sized>(pending: &Pending, mem: &M, ret: Option<i64>) -> String {
    let args = match &pending.text {
        Some(text) => text.clone(),
        None => format_args_list(pending.nr, &pending.args, mem, ret),
    };
    format!("{} {}({})", pending.pid, syscall_name(pending.nr), args)
}

/// Print a call with a raw `x0` result (negative errno on failure), as the T0 runner sees it.
pub fn exit_raw<M: Memory + ?Sized>(pending: Option<Pending>, x0: u64, mem: &M) {
    let Some(pending) = pending else { return };
    if matches!(pending.nr, 93 | 94) {
        return;
    }
    let value = x0 as i64;
    if (-4095..0).contains(&value) {
        finish(&pending, mem, Err((-value) as i32));
    } else {
        finish(&pending, mem, Ok(x0));
    }
}

/// Print a call with the shared layer's outcome, as the T1/T2 dispatchers see it.
pub fn exit<M: Memory + ?Sized>(pending: Option<Pending>, outcome: &SyscallOutcome, mem: &M) {
    let Some(pending) = pending else { return };
    match *outcome {
        SyscallOutcome::Value(value) => finish(&pending, mem, Ok(value)),
        SyscallOutcome::Errno(errno) => finish(&pending, mem, Err(errno)),
        SyscallOutcome::ThreadExit(_) | SyscallOutcome::ProcessExit(_) => {
            if !matches!(pending.nr, 93 | 94) {
                let mut line = head(&pending, mem, None);
                line.push('\n');
                emit(&line);
            }
        }
        SyscallOutcome::Blocked => {
            let mut line = head(&pending, mem, None);
            line.push_str(" = ? (blocked)\n");
            emit(&line);
        }
        // The call is retried later and traced again then.
        SyscallOutcome::Retry => {}
    }
}

/// Print a signal delivery, as `--- SIGSEGV {si_signo=SIGSEGV, si_code=1} ---`.
pub fn signal(signo: i32, code: i32) {
    let name = signal_name(signo as u64).map_or_else(|| signo.to_string(), str::to_string);
    emit(&format!(
        "--- {name} {{si_signo={name}, si_code={code}}} ---\n"
    ));
}

/// Print a call that did not complete normally (it blocked, or replaced the process).
pub fn exit_unknown<M: Memory + ?Sized>(pending: Option<Pending>, mem: &M) {
    let Some(pending) = pending else { return };
    if matches!(pending.nr, 93 | 94) {
        return;
    }
    let mut line = head(&pending, mem, None);
    line.push_str(" = ?\n");
    emit(&line);
}

fn finish<M: Memory + ?Sized>(pending: &Pending, mem: &M, result: Result<u64, i32>) {
    let ret = match result {
        Ok(value) => Some(value as i64),
        Err(_) => None,
    };
    let mut line = head(pending, mem, ret);
    match result {
        Ok(value) => {
            let hex = signature(pending.nr).is_some_and(|(_, r)| r == R::Hex);
            if hex {
                let _ = write!(line, " = {value:#x}");
            } else {
                let _ = write!(line, " = {}", value as i64);
            }
        }
        Err(errno) => {
            let _ = write!(line, " = -1 errno={errno} ({})", strerror(errno));
        }
    }
    line.push('\n');
    emit(&line);
}

/// Format the argument list of one call. `ret` is the result for output buffers.
fn format_args_list<M: Memory + ?Sized>(
    nr: u64,
    args: &[u64; 6],
    mem: &M,
    ret: Option<i64>,
) -> String {
    let mut out = String::new();
    match signature(nr) {
        Some((sig, _)) => {
            for (index, kind) in sig.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                format_arg(&mut out, *kind, args, index, mem, ret);
            }
        }
        None => {
            for (index, arg) in args.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                let _ = write!(out, "{arg:#x}");
            }
        }
    }
    out
}

fn format_arg<M: Memory + ?Sized>(
    out: &mut String,
    kind: A,
    args: &[u64; 6],
    index: usize,
    mem: &M,
    ret: Option<i64>,
) {
    let value = args[index];
    match kind {
        A::D => {
            let _ = write!(out, "{}", value as i64);
        }
        A::X => {
            let _ = write!(out, "{value:#x}");
        }
        A::P => pointer(out, value),
        A::Dfd => {
            if value as i32 == -100 {
                out.push_str("AT_FDCWD");
            } else {
                let _ = write!(out, "{}", value as i32);
            }
        }
        A::S => string(out, value, mem),
        A::In(len) => buffer(out, value, args[len] as usize, mem),
        A::Out => match ret {
            Some(n) if n > 0 => buffer(out, value, n as usize, mem),
            _ => pointer(out, value),
        },
        A::OFlags => open_flags(out, value),
        A::Mode => {
            if value == 0 {
                out.push('0');
            } else {
                let _ = write!(out, "0{value:o}");
            }
        }
        A::Prot => prot(out, value),
        A::MapFlags => map_flags(out, value),
        A::Sig => match signal_name(value) {
            Some(name) => out.push_str(name),
            None => {
                let _ = write!(out, "{value}");
            }
        },
        A::Vec => vector(out, value, mem),
        A::Whence => match value {
            0 => out.push_str("SEEK_SET"),
            1 => out.push_str("SEEK_CUR"),
            2 => out.push_str("SEEK_END"),
            3 => out.push_str("SEEK_DATA"),
            4 => out.push_str("SEEK_HOLE"),
            _ => {
                let _ = write!(out, "{value}");
            }
        },
        A::Clock => {
            let name = match value {
                0 => "CLOCK_REALTIME",
                1 => "CLOCK_MONOTONIC",
                2 => "CLOCK_PROCESS_CPUTIME_ID",
                3 => "CLOCK_THREAD_CPUTIME_ID",
                4 => "CLOCK_MONOTONIC_RAW",
                5 => "CLOCK_REALTIME_COARSE",
                6 => "CLOCK_MONOTONIC_COARSE",
                7 => "CLOCK_BOOTTIME",
                _ => "",
            };
            if name.is_empty() {
                let _ = write!(out, "{value}");
            } else {
                out.push_str(name);
            }
        }
    }
}

fn pointer(out: &mut String, value: u64) {
    if value == 0 {
        out.push_str("NULL");
    } else {
        let _ = write!(out, "{value:#x}");
    }
}

/// Read a NUL-terminated string of at most `max` bytes; `None` if the first byte faults.
fn read_cstr<M: Memory + ?Sized>(mem: &M, addr: u64, max: usize) -> Option<(Vec<u8>, bool)> {
    let mut bytes = Vec::new();
    for offset in 0..max as u64 {
        match mem.read_u8(addr.wrapping_add(offset)) {
            Ok(0) => return Some((bytes, true)),
            Ok(byte) => bytes.push(byte),
            Err(_) if offset == 0 => return None,
            Err(_) => return Some((bytes, false)),
        }
    }
    Some((bytes, false))
}

fn escape(out: &mut String, bytes: &[u8]) {
    for &byte in bytes {
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\t' => out.push_str("\\t"),
            b'\r' => out.push_str("\\r"),
            0x20..=0x7e => out.push(byte as char),
            _ => {
                let _ = write!(out, "\\{byte:o}");
            }
        }
    }
}

fn string<M: Memory + ?Sized>(out: &mut String, addr: u64, mem: &M) {
    if addr == 0 {
        out.push_str("NULL");
        return;
    }
    match read_cstr(mem, addr, STR_MAX) {
        Some((bytes, terminated)) => {
            out.push('"');
            escape(out, &bytes);
            out.push('"');
            if !terminated {
                out.push_str("...");
            }
        }
        None => pointer(out, addr),
    }
}

fn buffer<M: Memory + ?Sized>(out: &mut String, addr: u64, len: usize, mem: &M) {
    let shown = len.min(BUF_SHOWN);
    let mut bytes = vec![0u8; shown];
    if addr == 0 || mem.read(addr, &mut bytes).is_err() {
        pointer(out, addr);
        return;
    }
    out.push('"');
    escape(out, &bytes);
    out.push('"');
    if len > shown {
        out.push_str("...");
    }
}

fn vector<M: Memory + ?Sized>(out: &mut String, addr: u64, mem: &M) {
    if addr == 0 {
        out.push_str("NULL");
        return;
    }
    out.push('[');
    for index in 0..=VEC_SHOWN as u64 {
        let Ok(entry) = mem.read_u64(addr.wrapping_add(index * 8)) else {
            break;
        };
        if entry == 0 {
            break;
        }
        if index != 0 {
            out.push(',');
        }
        if index == VEC_SHOWN as u64 {
            out.push_str("...");
            break;
        }
        string(out, entry, mem);
    }
    out.push(']');
}

fn flag_list(out: &mut String, mut value: u64, names: &[(u64, &str)]) {
    let mut first = true;
    for &(bit, name) in names {
        if value & bit == bit && bit != 0 {
            if !first {
                out.push('|');
            }
            out.push_str(name);
            first = false;
            value &= !bit;
        }
    }
    if value != 0 || first {
        if !first {
            out.push('|');
        }
        let _ = write!(out, "{value:#x}");
    }
}

fn open_flags(out: &mut String, value: u64) {
    let access = match value & 3 {
        0 => "O_RDONLY",
        1 => "O_WRONLY",
        2 => "O_RDWR",
        _ => "O_ACCMODE",
    };
    out.push_str(access);
    let rest = value & !3;
    if rest == 0 {
        return;
    }
    out.push('|');
    // arm64 values (asm-generic, with the arm64 O_DIRECTORY/O_NOFOLLOW/O_DIRECT/O_LARGEFILE).
    flag_list(
        out,
        rest,
        &[
            (0o100, "O_CREAT"),
            (0o200, "O_EXCL"),
            (0o400, "O_NOCTTY"),
            (0o1000, "O_TRUNC"),
            (0o2000, "O_APPEND"),
            (0o4000, "O_NONBLOCK"),
            (0o10000, "O_DSYNC"),
            (0o20000, "FASYNC"),
            (0o40000, "O_DIRECTORY"),
            (0o100000, "O_NOFOLLOW"),
            (0o200000, "O_DIRECT"),
            (0o400000, "O_LARGEFILE"),
            (0o1000000, "O_NOATIME"),
            (0o2000000, "O_CLOEXEC"),
            (0o10000000, "O_PATH"),
            (0o20000000, "O_TMPFILE"),
        ],
    );
}

fn prot(out: &mut String, value: u64) {
    if value == 0 {
        out.push_str("PROT_NONE");
        return;
    }
    flag_list(
        out,
        value,
        &[
            (1, "PROT_READ"),
            (2, "PROT_WRITE"),
            (4, "PROT_EXEC"),
            (0x10, "PROT_BTI"),
            (0x20, "PROT_MTE"),
        ],
    );
}

fn map_flags(out: &mut String, value: u64) {
    flag_list(
        out,
        value,
        &[
            (0x01, "MAP_SHARED"),
            (0x02, "MAP_PRIVATE"),
            (0x10, "MAP_FIXED"),
            (0x20, "MAP_ANONYMOUS"),
            (0x100, "MAP_GROWSDOWN"),
            (0x800, "MAP_DENYWRITE"),
            (0x1000, "MAP_EXECUTABLE"),
            (0x2000, "MAP_LOCKED"),
            (0x4000, "MAP_NORESERVE"),
            (0x8000, "MAP_POPULATE"),
            (0x10000, "MAP_NONBLOCK"),
            (0x20000, "MAP_STACK"),
            (0x40000, "MAP_HUGETLB"),
            (0x100000, "MAP_FIXED_NOREPLACE"),
        ],
    );
}

/// The name of a Linux signal number.
pub fn signal_name(signo: u64) -> Option<&'static str> {
    const NAMES: [&str; 32] = [
        "0",
        "SIGHUP",
        "SIGINT",
        "SIGQUIT",
        "SIGILL",
        "SIGTRAP",
        "SIGABRT",
        "SIGBUS",
        "SIGFPE",
        "SIGKILL",
        "SIGUSR1",
        "SIGSEGV",
        "SIGUSR2",
        "SIGPIPE",
        "SIGALRM",
        "SIGTERM",
        "SIGSTKFLT",
        "SIGCHLD",
        "SIGCONT",
        "SIGSTOP",
        "SIGTSTP",
        "SIGTTIN",
        "SIGTTOU",
        "SIGURG",
        "SIGXCPU",
        "SIGXFSZ",
        "SIGVTALRM",
        "SIGPROF",
        "SIGWINCH",
        "SIGIO",
        "SIGPWR",
        "SIGSYS",
    ];
    NAMES.get(signo as usize).copied()
}

/// Message text of an errno, as strerror(3) prints it.
pub fn strerror(errno: i32) -> &'static str {
    match errno {
        1 => "Operation not permitted",
        2 => "No such file or directory",
        3 => "No such process",
        4 => "Interrupted system call",
        5 => "Input/output error",
        6 => "No such device or address",
        7 => "Argument list too long",
        8 => "Exec format error",
        9 => "Bad file descriptor",
        10 => "No child processes",
        11 => "Resource temporarily unavailable",
        12 => "Cannot allocate memory",
        13 => "Permission denied",
        14 => "Bad address",
        16 => "Device or resource busy",
        17 => "File exists",
        18 => "Invalid cross-device link",
        19 => "No such device",
        20 => "Not a directory",
        21 => "Is a directory",
        22 => "Invalid argument",
        23 => "Too many open files in system",
        24 => "Too many open files",
        25 => "Inappropriate ioctl for device",
        26 => "Text file busy",
        27 => "File too large",
        28 => "No space left on device",
        29 => "Illegal seek",
        30 => "Read-only file system",
        31 => "Too many links",
        32 => "Broken pipe",
        33 => "Numerical argument out of domain",
        34 => "Numerical result out of range",
        35 => "Resource deadlock avoided",
        36 => "File name too long",
        38 => "Function not implemented",
        39 => "Directory not empty",
        40 => "Too many levels of symbolic links",
        61 => "No data available",
        62 => "Timer expired",
        75 => "Value too large for defined data type",
        88 => "Socket operation on non-socket",
        95 => "Operation not supported",
        97 => "Address family not supported by protocol",
        98 => "Address already in use",
        104 => "Connection reset by peer",
        110 => "Connection timed out",
        111 => "Connection refused",
        _ => "Unknown error",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat little memory at address 0x1000 for formatter tests.
    struct Flat(Vec<u8>);

    impl Memory for Flat {
        fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), rox_mem::MemError> {
            let start = addr.checked_sub(0x1000).map(|v| v as usize);
            match start {
                Some(start) if start + buf.len() <= self.0.len() => {
                    buf.copy_from_slice(&self.0[start..start + buf.len()]);
                    Ok(())
                }
                _ => Err(rox_mem::MemError {
                    addr,
                    kind: rox_mem::MemErrorKind::Unmapped,
                }),
            }
        }

        fn write(&mut self, addr: u64, _buf: &[u8]) -> Result<(), rox_mem::MemError> {
            Err(rox_mem::MemError {
                addr,
                kind: rox_mem::MemErrorKind::Unmapped,
            })
        }
    }

    fn mem() -> Flat {
        let mut bytes = vec![0u8; 256];
        bytes[..12].copy_from_slice(b"/etc/passwd\0");
        bytes[16..22].copy_from_slice(b"hi\n\x01\"\0");
        Flat(bytes)
    }

    #[test]
    fn openat_decodes_dirfd_path_and_flags() {
        let text = format_args_list(
            56,
            &[(-100i64) as u64, 0x1000, 0o2000000, 0, 0, 0],
            &mem(),
            None,
        );
        assert_eq!(text, "AT_FDCWD,\"/etc/passwd\",O_RDONLY|O_CLOEXEC,0");
    }

    #[test]
    fn write_shows_escaped_buffer_and_mmap_flags() {
        let text = format_args_list(64, &[1, 0x1010, 5, 0, 0, 0], &mem(), None);
        assert_eq!(text, "1,\"hi\\n\\1\\\"\",5");
        let text = format_args_list(222, &[0, 4096, 3, 0x22, (-1i64) as u64, 0], &mem(), None);
        assert_eq!(
            text,
            "NULL,4096,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0x0"
        );
    }

    #[test]
    fn read_buffer_uses_the_result_length_and_unknown_calls_are_hex() {
        let text = format_args_list(63, &[3, 0x1000, 4096, 0, 0, 0], &mem(), Some(4));
        assert_eq!(text, "3,\"/etc\",4096");
        let text = format_args_list(63, &[3, 0x1000, 4096, 0, 0, 0], &mem(), None);
        assert_eq!(text, "3,0x1000,4096");
        let text = format_args_list(9999, &[1, 2, 3, 4, 5, 6], &mem(), None);
        assert_eq!(text, "0x1,0x2,0x3,0x4,0x5,0x6");
    }

    #[test]
    fn errno_and_signal_names() {
        assert_eq!(strerror(2), "No such file or directory");
        assert_eq!(signal_name(11), Some("SIGSEGV"));
    }
}
