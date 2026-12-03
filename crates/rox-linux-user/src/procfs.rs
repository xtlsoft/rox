//! A small emulated procfs.
//!
//! Only the files a Linux user-mode guest commonly reads are generated: maps, stat, status, statm,
//! cmdline, comm, mountinfo and mounts below /proc/self and every tracked /proc/<pid>, plus the
//! exe/cwd/root symlinks, the fd and fdinfo directories, and directory listings for /proc,
//! /proc/<pid> and /proc/<pid>/task. /proc/cpuinfo describes the one emulated CPU from the active
//! persona's HWCAP bits and the same MIDR the sysfs identification register reports, and the
//! mount files describe the guest's own mount table (see [`crate::mounts`]). The content comes
//! from the guest process state and from the guest VMA list, never from the host's /proc: a guest
//! that reads /proc/self/maps must see the emulated address space, not the emulator's, and
//! /proc/cpuinfo must not describe the host's x86 cores.
//!
//! The runner snapshots its process table before a syscall that may inspect /proc. A snapshot
//! carries the identity, argv, VMA summary, rendered maps, live thread ids and descriptor links
//! of one guest process, so /proc/<pid> for a child, a zombie or the synthetic init process is
//! served without reaching back into the scheduler and without exposing any host process. The
//! calling process itself is still generated from live state, which keeps its stat/maps fields
//! exact.
//!
//! Everything else under /proc, including an untracked numeric directory, is "missing" (ENOENT)
//! rather than falling back to the host, so host details cannot leak into the guest through this
//! window.

use rox_mem::{AddressSpace, Memory, PAGE_SIZE, VmaKind};

use crate::host;
use crate::vfs::DirEntry;

/// S_IFREG.
pub const S_IFREG: u16 = 0o100_000;
/// S_IFDIR.
pub const S_IFDIR: u16 = 0o040_000;
/// S_IFSOCK.
pub const S_IFSOCK: u16 = 0o140_000;

/// S_IFLNK, kept private because only the symlink stat needs it.
const S_IFLNK: u16 = 0o120_000;

/// One generated procfs file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProcFileKind {
    /// /proc/self/maps.
    Maps,
    /// /proc/self/stat.
    Stat,
    /// /proc/self/status.
    Status,
    /// /proc/self/statm.
    Statm,
    /// /proc/self/cmdline.
    Cmdline,
    /// /proc/self/comm.
    Comm,
    /// /proc/cpuinfo.
    CpuInfo,
    /// /proc/self/mounts (and the /proc/mounts alias).
    Mounts,
    /// /proc/self/mountinfo.
    MountInfo,
    /// /proc/self/coredump_filter.
    CoredumpFilter,
}

impl ProcFileKind {
    /// The file name inside /proc/self.
    pub const fn name(self) -> &'static str {
        match self {
            ProcFileKind::Maps => "maps",
            ProcFileKind::Stat => "stat",
            ProcFileKind::Status => "status",
            ProcFileKind::Statm => "statm",
            ProcFileKind::Cmdline => "cmdline",
            ProcFileKind::Comm => "comm",
            ProcFileKind::CpuInfo => "cpuinfo",
            ProcFileKind::Mounts => "mounts",
            ProcFileKind::MountInfo => "mountinfo",
            ProcFileKind::CoredumpFilter => "coredump_filter",
        }
    }

    /// A stable fake inode number.
    const fn ino(self) -> u64 {
        match self {
            ProcFileKind::Maps => 3,
            ProcFileKind::Stat => 4,
            ProcFileKind::Status => 5,
            ProcFileKind::Statm => 6,
            ProcFileKind::Cmdline => 7,
            ProcFileKind::Comm => 8,
            ProcFileKind::CpuInfo => 24,
            ProcFileKind::Mounts => 25,
            ProcFileKind::MountInfo => 26,
            ProcFileKind::CoredumpFilter => 27,
        }
    }
}

/// One generated file below /proc/sys/kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SysFileKind {
    /// /proc/sys/kernel/core_pattern.
    CorePattern,
    /// /proc/sys/kernel/pid_max.
    ///
    /// The emulated machine allocates guest pids itself, so the value is a constant rather
    /// than a host sysctl: Linux's `PID_MAX_LIMIT`, which every T0 and T1 pid fits under.
    PidMax,
}

impl SysFileKind {
    /// The file name inside /proc/sys/kernel.
    pub const fn name(self) -> &'static str {
        match self {
            SysFileKind::CorePattern => "core_pattern",
            SysFileKind::PidMax => "pid_max",
        }
    }

    /// A stable fake inode number, distinct from the net and process files.
    const fn ino(self) -> u64 {
        match self {
            SysFileKind::CorePattern => 30,
            SysFileKind::PidMax => 33,
        }
    }
}

/// The largest guest pid the emulator advertises through /proc/sys/kernel/pid_max.
///
/// This is Linux's `PID_MAX_LIMIT`: the T0 process table starts at 4096 and T1/T2 use host
/// pids, so the limit covers every pid either path can hand out. (The host's usual default of
/// 32768 would be smaller than a T1 host pid.)
pub const PID_MAX: u32 = 1 << 22;

/// The RAM budget of the emulated machine, in bytes.
///
/// linux-user mode does not reserve a physically sized guest RAM: pages are allocated as the
/// guest touches them. /proc/meminfo therefore reports this fixed budget and derives free and
/// available memory from the resident guest pages, which is the same 1 GiB figure sysinfo(2)
/// falls back to when the host call is unavailable. It is deliberately not the host's memory
/// size: a guest must see its own machine, not the emulator's host.
pub const EMULATED_RAM_BYTES: u64 = 1 << 30;

/// One of the minimal /proc/net protocol tables the emulator generates from the guest's own
/// sockets. The host's tables would describe the emulator process, not the guest's namespace.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NetFileKind {
    /// /proc/net/tcp.
    Tcp,
    /// /proc/net/udp.
    Udp,
    /// /proc/net/unix.
    Unix,
}

impl NetFileKind {
    /// The file name inside /proc/net.
    pub const fn name(self) -> &'static str {
        match self {
            NetFileKind::Tcp => "tcp",
            NetFileKind::Udp => "udp",
            NetFileKind::Unix => "unix",
        }
    }

    /// A stable fake inode number.
    const fn ino(self) -> u64 {
        match self {
            NetFileKind::Tcp => 21,
            NetFileKind::Udp => 22,
            NetFileKind::Unix => 23,
        }
    }
}

/// One of the procfs symlinks the emulator resolves itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProcLink {
    /// /proc/self/exe.
    Exe,
    /// /proc/self/cwd.
    Cwd,
    /// /proc/self/root.
    Root,
}

/// One process (and optionally one thread) a /proc path names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ProcRef {
    /// Thread-group id, the number in the /proc/<pid> directory.
    pub pid: u32,
    /// Thread id when the path goes through /proc/<pid>/task/<tid>.
    pub tid: Option<u32>,
    /// Whether the caller used the /proc/self or /proc/thread-self alias.
    pub alias: bool,
}

impl ProcRef {
    /// The thread group itself.
    pub const fn process(pid: u32) -> Self {
        ProcRef {
            pid,
            tid: None,
            alias: false,
        }
    }

    /// One thread of the group.
    pub const fn task(pid: u32, tid: u32, alias: bool) -> Self {
        ProcRef {
            pid,
            tid: Some(tid),
            alias,
        }
    }
}

/// What a guest path under /proc names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProcTarget {
    /// /proc itself.
    ProcDir,
    /// /proc/<pid>, /proc/self or /proc/thread-self.
    PidDir(ProcRef),
    /// /proc/<pid>/task.
    PidTaskDir(u32),
    /// /proc/<pid>/task/<tid>.
    PidTaskTidDir(u32, u32),
    /// /proc/<pid>/fd: a directory of the guest descriptor numbers.
    PidFdDir(ProcRef),
    /// /proc/<pid>/fdinfo: a directory of the guest descriptor numbers.
    PidFdInfoDir(ProcRef),
    /// One /proc/<pid>/fd/<fd> symlink.
    PidFdLink(ProcRef, i32),
    /// One /proc/<pid>/fdinfo/<fd> file.
    PidFdInfo(ProcRef, i32),
    /// A generated file below /proc/<pid>.
    PidFile(ProcRef, ProcFileKind),
    /// A symlink below /proc/<pid>.
    PidLink(ProcRef, ProcLink),
    /// /proc/net.
    NetDir,
    /// One generated /proc/net table.
    NetFile(NetFileKind),
    /// /proc/sys.
    SysDir,
    /// /proc/sys/kernel.
    SysKernelDir,
    /// One generated file below /proc/sys/kernel.
    SysKernelFile(SysFileKind),
    /// /proc/meminfo, generated from the emulated machine's RAM budget.
    MemInfo,
    /// A /proc path the emulator deliberately does not provide.
    Missing,
}

impl ProcTarget {
    /// The process (and optional thread) this target names.
    pub const fn proc_ref(self) -> Option<ProcRef> {
        match self {
            ProcTarget::PidDir(reference)
            | ProcTarget::PidFdDir(reference)
            | ProcTarget::PidFdInfoDir(reference)
            | ProcTarget::PidFdLink(reference, _)
            | ProcTarget::PidFdInfo(reference, _)
            | ProcTarget::PidFile(reference, _)
            | ProcTarget::PidLink(reference, _) => Some(reference),
            ProcTarget::PidTaskTidDir(pid, tid) => Some(ProcRef::task(pid, tid, false)),
            _ => None,
        }
    }

    /// The thread-group id this target belongs to.
    pub const fn pid(self) -> Option<u32> {
        match self {
            ProcTarget::PidDir(reference)
            | ProcTarget::PidFdDir(reference)
            | ProcTarget::PidFdInfoDir(reference)
            | ProcTarget::PidFdLink(reference, _)
            | ProcTarget::PidFdInfo(reference, _)
            | ProcTarget::PidFile(reference, _)
            | ProcTarget::PidLink(reference, _) => Some(reference.pid),
            ProcTarget::PidTaskDir(pid) | ProcTarget::PidTaskTidDir(pid, _) => Some(pid),
            _ => None,
        }
    }

    /// The thread id this target names, for a task directory or a task's files.
    pub const fn tid(self) -> Option<u32> {
        match self {
            ProcTarget::PidTaskTidDir(_, tid) => Some(tid),
            ProcTarget::PidDir(reference)
            | ProcTarget::PidFdDir(reference)
            | ProcTarget::PidFdInfoDir(reference)
            | ProcTarget::PidFdLink(reference, _)
            | ProcTarget::PidFdInfo(reference, _)
            | ProcTarget::PidFile(reference, _)
            | ProcTarget::PidLink(reference, _) => reference.tid,
            _ => None,
        }
    }

    /// Whether the target is a directory.
    pub const fn is_directory(self) -> bool {
        matches!(
            self,
            ProcTarget::ProcDir
                | ProcTarget::PidDir(_)
                | ProcTarget::PidTaskDir(_)
                | ProcTarget::PidTaskTidDir(_, _)
                | ProcTarget::PidFdDir(_)
                | ProcTarget::PidFdInfoDir(_)
                | ProcTarget::NetDir
                | ProcTarget::SysDir
                | ProcTarget::SysKernelDir
        )
    }
}

/// Everything generation needs from the calling process.
#[derive(Clone, Copy, Debug)]
pub struct ProcContext<'a> {
    /// Guest pid.
    pub pid: u32,
    /// Thread-group id; equal to pid except when a /proc/<pid>/task/<tid> file is read.
    pub tgid: u32,
    /// Guest parent pid.
    pub ppid: u32,
    /// Process group id.
    pub pgid: u32,
    /// Session id.
    pub sid: u32,
    /// Real user id.
    pub uid: u32,
    /// Real group id.
    pub gid: u32,
    /// PR_SET_NAME / exec name, NUL padded.
    pub comm: &'a [u8; 16],
    /// Kernel process-state letter, as stat and status report it.
    pub state: u8,
    /// Number of live threads.
    pub threads: usize,
    /// Guest path of the running image, if the runner knows it.
    pub exe: Option<&'a [u8]>,
    /// The guest argv.
    pub argv: &'a [Vec<u8>],
    /// Blocked signal mask.
    pub sig_mask: u64,
    /// Ignored signal mask.
    pub sig_ign: u64,
    /// Caught signal mask.
    pub sig_cgt: u64,
    /// Pending signal mask.
    pub sig_pending: u64,
    /// Soft RLIMIT_RSS, reported as the rsslim field of stat.
    pub rsslim: u64,
    /// The effective /proc/sys/kernel/core_pattern, without its newline.
    pub core_pattern: &'a [u8],
    /// The process's /proc/self/coredump_filter.
    pub coredump_filter: u32,
    /// Ticks since boot at which the process started, reported by stat.
    pub starttime: u64,
    /// First byte of the initial argv strings on the guest stack.
    pub arg_start: u64,
    /// First byte past the last initial argv string.
    pub arg_end: u64,
    /// First byte of the initial envp strings on the guest stack.
    pub env_start: u64,
    /// First byte past the last initial envp string.
    pub env_end: u64,
    /// The `AT_HWCAP` bits the active persona advertises, which /proc/cpuinfo lists.
    pub hwcap: u64,
    /// The `AT_HWCAP2` bits the active persona advertises.
    pub hwcap2: u64,
    /// Whether `PR_SET_NO_NEW_PRIVS` is set, as `NoNewPrivs` reports it.
    pub no_new_privs: bool,
    /// The active `SECCOMP_MODE_*`, as `Seccomp` reports it.
    pub seccomp: u8,
    /// The wait status word reported by the exit_code field of stat (zero while live).
    pub exit_code: i32,
    /// The process's emulated credentials under the T0 runner; `None` reads the host's.
    pub creds: Option<&'a crate::syscall::creds::FakeCreds>,
}

impl ProcContext<'_> {
    /// The process name with NUL padding and record-breaking bytes removed.
    fn comm_text(&self) -> Vec<u8> {
        comm_text(self.comm)
    }
}

/// The kernel's long name for a process-state letter.
fn state_description(state: u8) -> &'static str {
    match state {
        b'R' => "running",
        b'S' => "sleeping",
        b'D' => "disk sleep",
        b'T' => "stopped",
        b't' => "tracing stop",
        b'Z' => "zombie",
        _ => "unknown",
    }
}

/// The process name with NUL padding and record-breaking bytes removed.
fn comm_text(comm: &[u8; 16]) -> Vec<u8> {
    let end = comm
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(comm.len());
    let mut out = comm[..end].to_vec();
    for byte in &mut out {
        if *byte == b'\n' || *byte == b')' || *byte == b'(' {
            *byte = b'_';
        }
    }
    out
}

/// Recognise a guest path under /proc.
///
/// Returns None when the path is not under /proc at all (the caller then uses the ordinary
/// host path), and Some(ProcTarget::Missing) for any /proc path this emulator does not
/// implement, including another process's directory, so the host's procfs cannot leak.
///
/// self_pid is the caller; the visible predicate reports whether a numeric pid names a tracked
/// guest process. The synthetic init process is always visible, as is the caller itself, so a
/// caller can inspect /proc/<own pid> without the runner having installed a process view.
pub fn classify(path: &[u8], self_pid: u32, visible: impl Fn(u32) -> bool) -> Option<ProcTarget> {
    if !path.starts_with(b"/proc") {
        return None;
    }
    let mut end = path.len();
    while end > 5 && path[end - 1] == b'/' {
        end -= 1;
    }
    let path = &path[..end];
    let rest = &path[5..];
    if rest.is_empty() {
        return Some(ProcTarget::ProcDir);
    }
    if !rest.starts_with(b"/") {
        return None;
    }
    let rest = &rest[1..];
    // /proc/net is a per-network-namespace view; the emulator generates the three tables a
    // guest most often inspects from its own socket set instead of leaking the host's.
    if rest == b"net" {
        return Some(ProcTarget::NetDir);
    }
    // /proc/cpuinfo describes the emulated CPU, never the host's.
    if rest == b"cpuinfo" {
        return Some(ProcTarget::PidFile(
            ProcRef::process(self_pid),
            ProcFileKind::CpuInfo,
        ));
    }
    // /proc/mounts is the kernel's alias for /proc/self/mounts. It is served as an ordinary
    // file rather than a symlink, because this procfs does not model top-level symlinks.
    if rest == b"mounts" {
        return Some(ProcTarget::PidFile(
            ProcRef::process(self_pid),
            ProcFileKind::Mounts,
        ));
    }
    // /proc/meminfo describes the emulated machine's RAM budget, never the host's memory.
    if rest == b"meminfo" {
        return Some(ProcTarget::MemInfo);
    }
    // /proc/sys/kernel/core_pattern is the one sysctl a core-dumping guest reads. The
    // emulator reports its effective pattern here; every other sysctl stays absent so the
    // host's values cannot leak through /proc.
    if rest == b"sys" {
        return Some(ProcTarget::SysDir);
    }
    if rest == b"sys/kernel" {
        return Some(ProcTarget::SysKernelDir);
    }
    if rest == b"sys/kernel/core_pattern" {
        return Some(ProcTarget::SysKernelFile(SysFileKind::CorePattern));
    }
    if rest == b"sys/kernel/pid_max" {
        return Some(ProcTarget::SysKernelFile(SysFileKind::PidMax));
    }
    if let Some(tail) = rest.strip_prefix(b"net/") {
        return Some(match tail {
            b"tcp" => ProcTarget::NetFile(NetFileKind::Tcp),
            b"udp" => ProcTarget::NetFile(NetFileKind::Udp),
            b"unix" => ProcTarget::NetFile(NetFileKind::Unix),
            _ => ProcTarget::Missing,
        });
    }
    let (head, tail) = split_component(rest);
    let (pid, alias) = if head == b"self" || head == b"thread-self" {
        (self_pid, true)
    } else if let Some(pid) = parse_pid(head) {
        if pid == self_pid || pid == 1 || visible(pid) {
            (pid, false)
        } else {
            // A numeric directory this run does not track is absent, never the host's.
            return Some(ProcTarget::Missing);
        }
    } else {
        // Every other top-level /proc entry is deliberately absent.
        return Some(ProcTarget::Missing);
    };
    Some(classify_proc_path(pid, alias, tail))
}

/// Classify the part of a /proc path after the process id.
fn classify_proc_path(pid: u32, alias: bool, tail: Option<&[u8]>) -> ProcTarget {
    let process = ProcRef {
        pid,
        tid: None,
        alias,
    };
    match tail {
        None | Some(b"") => ProcTarget::PidDir(process),
        Some(b"task") => ProcTarget::PidTaskDir(pid),
        Some(tail) => match tail.strip_prefix(b"task/") {
            Some(rest) => {
                let (head, sub) = split_component(rest);
                let Some(tid) = parse_pid(head) else {
                    return ProcTarget::Missing;
                };
                match sub {
                    None | Some(b"") => ProcTarget::PidTaskTidDir(pid, tid),
                    Some(sub) => classify_proc_sub(ProcRef::task(pid, tid, alias), sub),
                }
            }
            None => classify_proc_sub(process, tail),
        },
    }
}

/// Classify a file, link or descriptor directory inside /proc/<pid>.
fn classify_proc_sub(reference: ProcRef, tail: &[u8]) -> ProcTarget {
    let file = |kind| ProcTarget::PidFile(reference, kind);
    match tail {
        b"maps" => file(ProcFileKind::Maps),
        b"stat" => file(ProcFileKind::Stat),
        b"status" => file(ProcFileKind::Status),
        b"statm" => file(ProcFileKind::Statm),
        b"cmdline" => file(ProcFileKind::Cmdline),
        b"comm" => file(ProcFileKind::Comm),
        b"mounts" => file(ProcFileKind::Mounts),
        b"mountinfo" => file(ProcFileKind::MountInfo),
        b"coredump_filter" => file(ProcFileKind::CoredumpFilter),
        b"exe" => ProcTarget::PidLink(reference, ProcLink::Exe),
        b"cwd" => ProcTarget::PidLink(reference, ProcLink::Cwd),
        b"root" => ProcTarget::PidLink(reference, ProcLink::Root),
        b"fd" => ProcTarget::PidFdDir(reference),
        b"fdinfo" => ProcTarget::PidFdInfoDir(reference),
        _ => match tail.strip_prefix(b"fd/") {
            Some(rest) => match parse_fd(rest) {
                Some(fd) => ProcTarget::PidFdLink(reference, fd),
                None => ProcTarget::Missing,
            },
            None => match tail.strip_prefix(b"fdinfo/") {
                Some(rest) => match parse_fd(rest) {
                    Some(fd) => ProcTarget::PidFdInfo(reference, fd),
                    None => ProcTarget::Missing,
                },
                None => ProcTarget::Missing,
            },
        },
    }
}

/// Split the first path component from the rest.
fn split_component(bytes: &[u8]) -> (&[u8], Option<&[u8]>) {
    match bytes.iter().position(|&byte| byte == b'/') {
        Some(index) => (&bytes[..index], Some(&bytes[index + 1..])),
        None => (bytes, None),
    }
}

/// Parse the numeric tail of /proc/<pid>/fd/<n> or /proc/<pid>/fdinfo/<n>.
fn parse_fd(bytes: &[u8]) -> Option<i32> {
    if bytes.is_empty() || bytes.iter().any(|byte| !byte.is_ascii_digit()) {
        return None;
    }
    let mut value: i32 = 0;
    for &byte in bytes {
        value = value.checked_mul(10)?.checked_add(i32::from(byte - b'0'))?;
    }
    Some(value)
}

fn parse_pid(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || bytes.len() > 10 {
        return None;
    }
    let mut value = 0u32;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
    }
    Some(value)
}

/// The directory contents of one procfs directory.
#[derive(Clone, Copy, Default, Debug)]
pub struct DirLists<'a> {
    /// Tracked guest process ids, including init.
    pub pids: &'a [u32],
    /// Live thread ids of the target process.
    pub tids: &'a [u32],
    /// Open guest descriptor numbers of the target process.
    pub fds: &'a [i32],
}

/// Generate the bytes of a procfs file.
pub fn content(target: ProcTarget, mem: &impl AddressSpace, ctx: &ProcContext) -> Vec<u8> {
    match target {
        ProcTarget::PidFile(_, ProcFileKind::Maps) => maps(mem, ctx),
        ProcTarget::PidFile(_, ProcFileKind::Stat) => stat(mem, ctx),
        ProcTarget::PidFile(_, ProcFileKind::Status) => status(mem, ctx),
        ProcTarget::PidFile(_, ProcFileKind::Statm) => statm(mem),
        ProcTarget::PidFile(_, ProcFileKind::Cmdline) => cmdline(ctx),
        ProcTarget::PidFile(_, ProcFileKind::Comm) => {
            let mut out = ctx.comm_text();
            out.push(b'\n');
            out
        }
        ProcTarget::PidFile(_, ProcFileKind::CpuInfo) => cpuinfo(ctx),
        ProcTarget::PidFile(_, ProcFileKind::Mounts) => crate::mounts::mounts(),
        ProcTarget::PidFile(_, ProcFileKind::MountInfo) => crate::mounts::mountinfo(),
        ProcTarget::PidFile(_, ProcFileKind::CoredumpFilter) => {
            format!("{:08x}\n", ctx.coredump_filter).into_bytes()
        }
        ProcTarget::SysKernelFile(SysFileKind::CorePattern) => {
            let mut out = ctx.core_pattern.to_vec();
            out.push(b'\n');
            out
        }
        ProcTarget::SysKernelFile(SysFileKind::PidMax) => format!("{PID_MAX}\n").into_bytes(),
        ProcTarget::MemInfo => meminfo(mem),
        _ => Vec::new(),
    }
}

/// The standard files of a /proc/<pid> or /proc/<pid>/task/<tid> directory.
fn process_dir_entries() -> Vec<DirEntry> {
    vec![
        DirEntry::file("maps"),
        DirEntry::file("stat"),
        DirEntry::file("status"),
        DirEntry::file("statm"),
        DirEntry::file("cmdline"),
        DirEntry::file("comm"),
        DirEntry::file("mountinfo"),
        DirEntry::file("mounts"),
        DirEntry::file("coredump_filter"),
        DirEntry::dir("fd"),
        DirEntry::dir("fdinfo"),
        DirEntry::link("exe"),
        DirEntry::link("cwd"),
        DirEntry::link("root"),
    ]
}

/// Directory entries for a procfs target, including "." and "..".
///
/// lists carries the ids and descriptors the directory's owner reports: the numeric /proc
/// entries, the live thread ids of the target process and its guest descriptor numbers.
pub fn entries(target: ProcTarget, lists: &DirLists<'_>) -> Option<Vec<DirEntry>> {
    let mut names: Vec<DirEntry> = match target {
        ProcTarget::ProcDir => {
            let mut names = vec![
                DirEntry::dir("self"),
                DirEntry::dir("thread-self"),
                DirEntry::file("cpuinfo"),
                DirEntry::file("mounts"),
                DirEntry::file("meminfo"),
                DirEntry::dir("sys"),
            ];
            for &pid in lists.pids {
                names.push(DirEntry::dir(&pid.to_string()));
            }
            names
        }
        ProcTarget::PidDir(_) => {
            let mut names = process_dir_entries();
            names.push(DirEntry::dir("task"));
            names
        }
        ProcTarget::PidTaskDir(_) => lists
            .tids
            .iter()
            .map(|tid| DirEntry::dir(&tid.to_string()))
            .collect(),
        ProcTarget::PidTaskTidDir(_, _) => process_dir_entries(),
        ProcTarget::PidFdDir(_) => lists
            .fds
            .iter()
            .map(|fd| DirEntry::link(&fd.to_string()))
            .collect(),
        ProcTarget::PidFdInfoDir(_) => lists
            .fds
            .iter()
            .map(|fd| DirEntry::file(&fd.to_string()))
            .collect(),
        ProcTarget::NetDir => vec![
            DirEntry::file("tcp"),
            DirEntry::file("udp"),
            DirEntry::file("unix"),
        ],
        ProcTarget::SysDir => vec![DirEntry::dir("kernel")],
        ProcTarget::SysKernelDir => {
            vec![DirEntry::file("core_pattern"), DirEntry::file("pid_max")]
        }
        _ => return None,
    };
    let mut out = Vec::with_capacity(names.len() + 2);
    out.push(DirEntry::dir("."));
    out.push(DirEntry::dir(".."));
    out.append(&mut names);
    Some(out)
}

/// A stable inode number for a process-directory target.
fn proc_ino(target: ProcTarget) -> u64 {
    let tagged = |reference: ProcRef, slot: u64| {
        (u64::from(reference.pid) << 32) | (u64::from(reference.tid.unwrap_or(0)) << 16) | slot
    };
    match target {
        ProcTarget::ProcDir => 1,
        ProcTarget::PidDir(reference) => tagged(reference, 2),
        ProcTarget::PidTaskDir(pid) => (u64::from(pid) << 32) | 3,
        ProcTarget::PidTaskTidDir(pid, tid) => (u64::from(pid) << 32) | (u64::from(tid) << 16) | 4,
        ProcTarget::PidFdDir(reference) => tagged(reference, 10),
        ProcTarget::PidFdInfoDir(reference) => tagged(reference, 11),
        ProcTarget::PidFdLink(reference, fd) => tagged(reference, 12 + u64::from(fd as u32) * 4),
        ProcTarget::PidFdInfo(reference, fd) => tagged(reference, 13 + u64::from(fd as u32) * 4),
        ProcTarget::PidFile(reference, kind) => tagged(reference, 0x100 + kind.ino()),
        ProcTarget::PidLink(reference, _) => tagged(reference, 0x200),
        ProcTarget::NetDir => 20,
        ProcTarget::NetFile(kind) => kind.ino(),
        ProcTarget::SysDir => 31,
        ProcTarget::SysKernelDir => 32,
        ProcTarget::SysKernelFile(kind) => kind.ino(),
        ProcTarget::MemInfo => 34,
        ProcTarget::Missing => 0,
    }
}

/// Synthesise the statx a procfs target reports.
///
/// uid and gid are the owner of the process directory being inspected, which for another
/// guest process is its own uid/gid rather than the caller's.
pub fn statx(target: ProcTarget, uid: u32, gid: u32) -> Option<host::Statx> {
    let (mode, nlink) = match target {
        ProcTarget::ProcDir
        | ProcTarget::PidDir(_)
        | ProcTarget::PidTaskDir(_)
        | ProcTarget::PidTaskTidDir(_, _)
        | ProcTarget::PidFdDir(_)
        | ProcTarget::PidFdInfoDir(_)
        | ProcTarget::NetDir
        | ProcTarget::SysDir
        | ProcTarget::SysKernelDir => (S_IFDIR | 0o555, 2),
        ProcTarget::PidFdLink(_, _) | ProcTarget::PidLink(_, _) => (S_IFLNK | 0o777, 1),
        // coredump_filter is writable by the process owner, like the kernel's file.
        ProcTarget::PidFile(_, ProcFileKind::CoredumpFilter) => (S_IFREG | 0o644, 1),
        ProcTarget::PidFdInfo(_, _)
        | ProcTarget::PidFile(_, _)
        | ProcTarget::NetFile(_)
        | ProcTarget::SysKernelFile(_)
        | ProcTarget::MemInfo => (S_IFREG | 0o444, 1),
        ProcTarget::Missing => return None,
    };
    Some(synthetic_statx(mode, nlink, proc_ino(target), uid, gid))
}

/// Build the statx an emulated object reports: fixed mode/nlink/inode, size zero (procfs
/// files and anonymous inodes report no size), times taken from the realtime clock.
pub fn synthetic_statx(mode: u16, nlink: u32, ino: u64, uid: u32, gid: u32) -> host::Statx {
    let now = host::clock_gettime_host(host::CLOCK_REALTIME).unwrap_or_default();
    let timestamp = host::StatxTimestamp {
        tv_sec: now.tv_sec,
        tv_nsec: u32::try_from(now.tv_nsec.max(0)).unwrap_or(0),
        reserved: 0,
    };
    let mut stx = host::Statx {
        mask: host::STATX_BASIC_STATS,
        blksize: PAGE_SIZE as u32,
        nlink,
        uid,
        gid,
        mode,
        ..host::Statx::default()
    };
    stx.ino = ino;
    stx.size = 0;
    stx.blocks = 0;
    stx.atime = timestamp;
    stx.mtime = timestamp;
    stx.ctime = timestamp;
    stx.btime = timestamp;
    stx
}

/// The address-space totals used by maps/stat/status.
#[derive(Clone, Copy, Default, Debug)]
pub struct MemoryTotals {
    /// Sum of every VMA length, in bytes.
    pub vsize: u64,
    /// Resident page count.
    pub resident: u64,
    /// Bytes of image segments.
    pub image: u64,
    /// Bytes of the initial stack.
    pub stack: u64,
    /// Bytes of heap and anonymous mappings.
    pub data: u64,
}

/// Walk the VMA list once and accumulate the totals status and stat report.
pub fn memory_totals(mem: &impl AddressSpace) -> MemoryTotals {
    let mut totals = MemoryTotals::default();
    for vma in mem.vmas() {
        if vma.is_empty() {
            continue;
        }
        let len = vma.end - vma.start;
        totals.vsize += len;
        match vma.kind {
            VmaKind::Image => totals.image += len,
            VmaKind::Stack => totals.stack += len,
            VmaKind::Heap | VmaKind::Anonymous => totals.data += len,
        }
        let mut page = vma.start;
        while page < vma.end {
            if mem.is_mapped(page) {
                totals.resident += 1;
            }
            page += PAGE_SIZE;
        }
    }
    totals
}

/// Render /proc/meminfo.
///
/// Resident guest pages are the only memory this user-mode machine has actually committed, so
/// MemFree is the budget minus those pages and MemAvailable equals it (there is no page cache
/// and no reclaimable slab). Every field is in KiB, as procfs documents, and the totals are
/// rounded down so they never overstate the budget.
///
/// The host's own /proc/meminfo is preferred, as qemu-user does: the guest's memory comes
/// from the host, and programs that size caches or worker pools from MemTotal/MemAvailable
/// (or compare it with sysinfo(2), which reports the host) must see the real machine. The
/// emulated rendering is the fallback when the host file cannot be read.
fn meminfo(mem: &impl AddressSpace) -> Vec<u8> {
    if let Ok(host) = std::fs::read("/proc/meminfo")
        && !host.is_empty()
    {
        return host;
    }
    let total_kib = EMULATED_RAM_BYTES / 1024;
    let resident_bytes = (memory_totals(mem).resident as u64).saturating_mul(PAGE_SIZE);
    let used_kib = resident_bytes.min(EMULATED_RAM_BYTES) / 1024;
    let free_kib = total_kib.saturating_sub(used_kib);
    let mut out = String::new();
    let mut line = |name: &str, value: u64| {
        out.push_str(&format!("{name}: {value} kB\n"));
    };
    line("MemTotal", total_kib);
    line("MemFree", free_kib);
    line("MemAvailable", free_kib);
    line("Buffers", 0);
    line("Cached", 0);
    line("SwapCached", 0);
    line("Active", used_kib);
    line("Inactive", 0);
    line("Active(anon)", used_kib);
    line("Inactive(anon)", 0);
    line("Active(file)", 0);
    line("Inactive(file)", 0);
    line("Unevictable", 0);
    line("Mlocked", 0);
    line("SwapTotal", 0);
    line("SwapFree", 0);
    line("Dirty", 0);
    line("Writeback", 0);
    line("AnonPages", used_kib);
    line("Mapped", 0);
    line("Shmem", 0);
    line("Slab", 0);
    line("SReclaimable", 0);
    line("SUnreclaim", 0);
    line("KernelStack", 0);
    line("PageTables", 0);
    line("CommitLimit", total_kib);
    line("Committed_AS", used_kib);
    line("VmallocTotal", 0);
    line("VmallocUsed", 0);
    line("VmallocChunk", 0);
    line("HugePages_Total", 0);
    line("HugePages_Free", 0);
    line("Hugepagesize", 2048);
    out.into_bytes()
}

fn maps(mem: &impl AddressSpace, ctx: &ProcContext) -> Vec<u8> {
    maps_for(mem, ctx.exe)
}

/// Render the guest VMA list the way /proc/<pid>/maps spells it.
///
/// The exe path names the image segments; a process whose image the runner does not know falls
/// back to the generic [exe] label, exactly as the live self path always has.
pub fn maps_for(mem: &impl AddressSpace, exe: Option<&[u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    let exe = exe.unwrap_or(b"[exe]");
    for vma in mem.vmas() {
        if vma.is_empty() {
            continue;
        }
        let perms = vma.perms;
        let r = if perms.can_read() { 'r' } else { '-' };
        let w = if perms.can_write() { 'w' } else { '-' };
        let x = if perms.can_exec() { 'x' } else { '-' };
        let (dev_major, dev_minor, inode, name): (u8, u8, u64, Option<&[u8]>) = match vma.kind {
            VmaKind::Image => (8, 0, 1, Some(exe)),
            VmaKind::Stack => (0, 0, 0, Some(b"[stack]")),
            VmaKind::Heap => (0, 0, 0, Some(b"[heap]")),
            VmaKind::Anonymous => (0, 0, 0, None),
        };
        let line = format!(
            "{:08x}-{:08x} {}{}{}p {:08x} {:02x}:{:02x} {} ",
            vma.start, vma.end, r, w, x, 0, dev_major, dev_minor, inode
        );
        out.extend_from_slice(line.as_bytes());
        if let Some(name) = name {
            out.extend_from_slice(name);
        }
        out.push(b'\n');
    }
    out
}

/// Address bounds that /proc/<pid>/stat reports for the image and the main stack.
#[derive(Clone, Copy, Default, Debug)]
pub struct StatBounds {
    /// Lowest executable image segment.
    pub start_code: u64,
    /// First byte past the highest executable image segment.
    pub end_code: u64,
    /// Lowest writable image segment.
    pub start_data: u64,
    /// First byte past the highest writable image segment.
    pub end_data: u64,
    /// Lowest address of the main stack mapping.
    pub start_stack: u64,
}

/// A process's address-space summary, snapshotted by the runner for another process's /proc
/// files.
#[derive(Clone, Copy, Default, Debug)]
pub struct ProcMemorySnapshot {
    /// The vsize/rss/image/stack/data totals stat and status report.
    pub totals: MemoryTotals,
    /// The code/data/stack bounds stat reports.
    pub bounds: StatBounds,
    /// Current program break, reported as start_brk.
    pub brk_base: u64,
}

impl ProcMemorySnapshot {
    /// Snapshot the address space of one guest process.
    pub fn of(mem: &impl AddressSpace) -> Self {
        ProcMemorySnapshot {
            totals: memory_totals(mem),
            bounds: stat_bounds(mem),
            brk_base: mem.brk_base(),
        }
    }
}

/// Derive start/end code and data from the image VMAs, and the stack start.
///
/// The emulator's VMA kinds do not distinguish text from data, but permissions do: an
/// executable image segment is text and a writable one is initialised data. The kernel reports
/// the lowest and highest of each, plus the lowest address of the main stack, and tools such as
/// ps and gdb use them to locate the image.
fn stat_bounds(mem: &impl AddressSpace) -> StatBounds {
    let mut bounds = StatBounds::default();
    for vma in mem.vmas() {
        if vma.is_empty() {
            continue;
        }
        match vma.kind {
            VmaKind::Image => {
                if vma.perms.can_exec() {
                    if bounds.start_code == 0 || vma.start < bounds.start_code {
                        bounds.start_code = vma.start;
                    }
                    bounds.end_code = bounds.end_code.max(vma.end);
                }
                if vma.perms.can_write() {
                    if bounds.start_data == 0 || vma.start < bounds.start_data {
                        bounds.start_data = vma.start;
                    }
                    bounds.end_data = bounds.end_data.max(vma.end);
                }
            }
            VmaKind::Stack => {
                if bounds.start_stack == 0 || vma.start < bounds.start_stack {
                    bounds.start_stack = vma.start;
                }
            }
            VmaKind::Heap | VmaKind::Anonymous => {}
        }
    }
    bounds
}

fn stat(mem: &impl AddressSpace, ctx: &ProcContext) -> Vec<u8> {
    stat_text(ctx, ProcMemorySnapshot::of(mem))
}

/// Render the 52-field /proc/<pid>/stat record.
fn stat_text(ctx: &ProcContext, mem: ProcMemorySnapshot) -> Vec<u8> {
    let totals = mem.totals;
    let bounds = mem.bounds;
    let comm = ctx.comm_text();
    let threads = ctx.threads.max(1);
    let mut fields: Vec<String> = Vec::with_capacity(52);
    let mut push = |value: String| fields.push(value);
    push(ctx.pid.to_string());
    push(format!("({})", String::from_utf8_lossy(&comm)));
    push(char::from(ctx.state).to_string());
    push(ctx.ppid.to_string());
    push(ctx.pgid.to_string());
    push(ctx.sid.to_string());
    push("0".to_string()); // tty_nr
    push("-1".to_string()); // tpgid
    // flags: the loader's stack and image layout is fixed, so PF_RANDOMIZE stays clear.
    push("0".to_string()); // flags
    for _ in 0..4 {
        push("0".to_string()); // minflt, cminflt, majflt, cmajflt
    }
    for _ in 0..4 {
        push("0".to_string()); // utime, stime, cutime, cstime
    }
    push("20".to_string()); // priority
    push("0".to_string()); // nice
    push(threads.to_string()); // num_threads
    push("0".to_string()); // itrealvalue
    push(ctx.starttime.to_string()); // starttime
    push(totals.vsize.to_string()); // vsize
    push(totals.resident.to_string()); // rss (pages)
    push(ctx.rsslim.to_string()); // rsslim
    push(bounds.start_code.to_string()); // startcode
    push(bounds.end_code.to_string()); // endcode
    push(bounds.start_stack.to_string()); // startstack
    push("0".to_string()); // kstkesp
    push("0".to_string()); // kstkeip
    push(ctx.sig_pending.to_string()); // signal
    push(ctx.sig_mask.to_string()); // blocked
    push(ctx.sig_ign.to_string()); // sigignore
    push(ctx.sig_cgt.to_string()); // sigcatch
    push("0".to_string()); // wchan
    push("0".to_string()); // nswap
    push("0".to_string()); // cnswap
    push("17".to_string()); // exit_signal (SIGCHLD)
    push("0".to_string()); // processor
    push("0".to_string()); // rt_priority
    push("0".to_string()); // policy (SCHED_OTHER)
    push("0".to_string()); // delayacct_blkio_ticks
    push("0".to_string()); // guest_time
    push("0".to_string()); // cguest_time
    push(bounds.start_data.to_string()); // start_data
    push(bounds.end_data.to_string()); // end_data
    push(mem.brk_base.to_string()); // start_brk
    push(ctx.arg_start.to_string()); // arg_start
    push(ctx.arg_end.to_string()); // arg_end
    push(ctx.env_start.to_string()); // env_start
    push(ctx.env_end.to_string()); // env_end
    push(ctx.exit_code.to_string()); // exit_code
    debug_assert_eq!(fields.len(), 52);
    let mut out = fields.join(" ").into_bytes();
    out.push(b'\n');
    out
}

fn statm(mem: &impl AddressSpace) -> Vec<u8> {
    statm_text(memory_totals(mem))
}

/// Render the seven-field /proc/<pid>/statm record.
fn statm_text(totals: MemoryTotals) -> Vec<u8> {
    // size resident shared text lib data dt: there is no file-backed mapping to account as
    // shared, text is the image, data covers heap and stack, and nothing is dirty beyond RSS.
    format!(
        "{} {} 0 {} 0 {} 0\n",
        totals.vsize / PAGE_SIZE,
        totals.resident,
        totals.image / PAGE_SIZE,
        (totals.data + totals.stack) / PAGE_SIZE
    )
    .into_bytes()
}

fn status(mem: &impl AddressSpace, ctx: &ProcContext) -> Vec<u8> {
    status_text(ctx, memory_totals(mem))
}

/// The credential lines of /proc/<pid>/status.
///
/// Guest credentials are the host process's (the `set*id`, `setgroups` and `capset` calls pass
/// through), so the lines are copied from the host's `/proc/thread-self/status`, which keeps
/// the umask, every id, the groups and the capability sets exactly what the guest's own calls
/// report. A host without procfs falls back to the process's recorded ids.
struct HostCreds {
    umask: String,
    ids: String,
    groups: String,
    caps: String,
}

impl HostCreds {
    fn read(ctx: &ProcContext) -> HostCreds {
        let mut creds = HostCreds {
            umask: "Umask:\t0022\n".to_string(),
            ids: format!(
                "Uid:\t{0}\t{0}\t{0}\t{0}\nGid:\t{1}\t{1}\t{1}\t{1}\n",
                ctx.uid, ctx.gid
            ),
            groups: format!("Groups:\t{}\n", ctx.gid),
            caps: "CapInh:\t0000000000000000\nCapPrm:\t0000000000000000\n\
                   CapEff:\t0000000000000000\nCapBnd:\t000001ffffffffff\n\
                   CapAmb:\t0000000000000000\n"
                .to_string(),
        };
        if std::env::var_os("ROX_FAKE_ROOT").is_some_and(|value| value != "0") {
            // Fake root (ProcessState::fake_root, enabled through ROX_FAKE_ROOT): the ids are
            // emulated, and the host's lines would name the real user.
            return creds;
        }
        let Ok(text) = std::fs::read_to_string("/proc/thread-self/status") else {
            return creds;
        };
        let pick = |prefixes: &[&str]| -> Option<String> {
            let mut out = String::new();
            for prefix in prefixes {
                let line = text.lines().find(|line| line.starts_with(prefix))?;
                out.push_str(line);
                out.push('\n');
            }
            Some(out)
        };
        if let Some(umask) = pick(&["Umask:"]) {
            creds.umask = umask;
        }
        if let Some(ids) = pick(&["Uid:", "Gid:"]) {
            creds.ids = ids;
        }
        if let Some(groups) = pick(&["Groups:"]) {
            creds.groups = groups;
        }
        if let Some(caps) = pick(&["CapInh:", "CapPrm:", "CapEff:", "CapBnd:", "CapAmb:"]) {
            creds.caps = caps;
        }
        if let Some(emulated) = ctx.creds {
            // Guest processes share the host process under T0, so their own ids replace the
            // host's lines.
            let (uid, gid) = (emulated.uid, emulated.gid);
            creds.ids = format!(
                "Uid:\t{}\t{}\t{}\t{}\nGid:\t{}\t{}\t{}\t{}\n",
                uid.real,
                uid.effective,
                uid.saved,
                uid.fs,
                gid.real,
                gid.effective,
                gid.saved,
                gid.fs
            );
            let groups: Vec<String> = emulated.groups.iter().map(u32::to_string).collect();
            creds.groups = format!("Groups:\t{}\n", groups.join(" "));
            if let Some(set) = emulated.caps {
                let keep = |prefix: &str| {
                    creds
                        .caps
                        .lines()
                        .find(|line| line.starts_with(prefix))
                        .map_or_else(String::new, |line| format!("{line}\n"))
                };
                creds.caps = format!(
                    "CapInh:\t{:016x}\nCapPrm:\t{:016x}\nCapEff:\t{:016x}\n{}{}",
                    set.inheritable,
                    set.permitted,
                    set.effective,
                    keep("CapBnd:"),
                    keep("CapAmb:")
                );
            }
        }
        creds
    }
}

/// Render /proc/<pid>/status.
fn status_text(ctx: &ProcContext, totals: MemoryTotals) -> Vec<u8> {
    let comm = ctx.comm_text();
    let rss_kb = totals.resident * PAGE_SIZE / 1024;
    let mut out = String::new();
    out.push_str(&format!("Name:\t{}\n", String::from_utf8_lossy(&comm)));
    let creds = HostCreds::read(ctx);
    out.push_str(&creds.umask);
    out.push_str(&format!(
        "State:\t{} ({})\n",
        char::from(ctx.state),
        state_description(ctx.state)
    ));
    out.push_str(&format!("Tgid:\t{}\n", ctx.tgid));
    out.push_str("Ngid:\t0\n");
    out.push_str(&format!("Pid:\t{}\n", ctx.pid));
    out.push_str(&format!("PPid:\t{}\n", ctx.ppid));
    out.push_str("TracerPid:\t0\n");
    out.push_str(&creds.ids);
    out.push_str("FDSize:\t64\n");
    out.push_str(&creds.groups);
    out.push_str(&format!(
        "NStgid:\t{0}\nNSpgid:\t{1}\nNSsid:\t{2}\n",
        ctx.tgid, ctx.pgid, ctx.sid
    ));
    out.push_str(&format!(
        "VmPeak:\t{} kB\nVmSize:\t{} kB\nVmLck:\t0 kB\nVmPin:\t0 kB\n",
        totals.vsize / 1024,
        totals.vsize / 1024
    ));
    out.push_str(&format!(
        "VmHWM:\t{0} kB\nVmRSS:\t{0} kB\nRssAnon:\t{0} kB\nRssFile:\t0 kB\nRssShmem:\t0 kB\n",
        rss_kb
    ));
    out.push_str(&format!(
        "VmData:\t{} kB\nVmStk:\t{} kB\nVmExe:\t{} kB\nVmLib:\t0 kB\nVmPTE:\t0 kB\nVmSwap:\t0 kB\n",
        totals.data / 1024,
        totals.stack / 1024,
        totals.image / 1024
    ));
    out.push_str(&format!("Threads:\t{}\n", ctx.threads.max(1)));
    out.push_str("SigQ:\t0/0\n");
    out.push_str(&format!("SigPnd:\t{:016x}\n", ctx.sig_pending));
    out.push_str("ShdPnd:\t0000000000000000\n");
    out.push_str(&format!("SigBlk:\t{:016x}\n", ctx.sig_mask));
    out.push_str(&format!("SigIgn:\t{:016x}\n", ctx.sig_ign));
    out.push_str(&format!("SigCgt:\t{:016x}\n", ctx.sig_cgt));
    out.push_str(&creds.caps);
    out.push_str(&format!("NoNewPrivs:\t{}\n", u8::from(ctx.no_new_privs)));
    out.push_str(&format!("Seccomp:\t{}\n", ctx.seccomp));
    out.push_str("Cpus_allowed:\t1\n");
    out.push_str("Cpus_allowed_list:\t0\n");
    out.push_str("Mems_allowed:\t1\n");
    out.push_str("Mems_allowed_list:\t0\n");
    out.push_str("voluntary_ctxt_switches:\t0\n");
    out.push_str("nonvoluntary_ctxt_switches:\t0\n");
    out.into_bytes()
}

/// One descriptor of a snapshotted process, as /proc/<pid>/fd and fdinfo describe it.
#[derive(Clone, Debug)]
pub struct ProcFdSnapshot {
    /// Guest descriptor number.
    pub fd: i32,
    /// Host descriptor behind it, when it is not an emulated object.
    pub host_fd: Option<i32>,
    /// readlink target for /proc/<pid>/fd/<fd>.
    pub link: Vec<u8>,
    /// Bytes of /proc/<pid>/fdinfo/<fd>.
    pub info: Vec<u8>,
}

/// A snapshot of one guest process, taken by the runner before a syscall that may inspect the
/// process table.
///
/// Procfs files for the calling process are generated from live state; every other tracked
/// process (a fork child, the synthetic init, or another thread of the group) is described from
/// one of these snapshots. Keeping the snapshot owned means syscall dispatch never reaches back
/// into the scheduler and the host's /proc is never consulted for another guest process.
#[derive(Clone, Debug)]
pub struct ProcSnapshot {
    /// Thread id this snapshot describes, normally equal to tgid.
    pub pid: u32,
    /// Thread-group id.
    pub tgid: u32,
    /// Parent process id.
    pub ppid: u32,
    /// Process group id.
    pub pgid: u32,
    /// Session id.
    pub sid: u32,
    /// Real user id.
    pub uid: u32,
    /// Real group id.
    pub gid: u32,
    /// Process name, NUL padded.
    pub comm: [u8; 16],
    /// Kernel process-state letter.
    pub state: u8,
    /// Live thread count.
    pub threads: usize,
    /// Live thread ids and their names.
    pub tids: Vec<(u32, [u8; 16])>,
    /// Guest path of the running image.
    pub exe: Option<Vec<u8>>,
    /// Current working directory.
    pub cwd: Vec<u8>,
    /// Guest argv.
    pub argv: Vec<Vec<u8>>,
    /// Blocked signal mask.
    pub sig_mask: u64,
    /// Ignored signal mask.
    pub sig_ign: u64,
    /// Caught signal mask.
    pub sig_cgt: u64,
    /// Pending signal mask.
    pub sig_pending: u64,
    /// Soft RLIMIT_RSS.
    pub rsslim: u64,
    /// The effective /proc/sys/kernel/core_pattern, without its newline.
    pub core_pattern: Vec<u8>,
    /// The process's /proc/self/coredump_filter.
    pub coredump_filter: u32,
    /// Ticks since boot at which the process started.
    pub starttime: u64,
    /// First byte of the initial argv strings.
    pub arg_start: u64,
    /// First byte past the last initial argv string.
    pub arg_end: u64,
    /// First byte of the initial envp strings.
    pub env_start: u64,
    /// First byte past the last initial envp string.
    pub env_end: u64,
    /// AT_HWCAP bits.
    pub hwcap: u64,
    /// AT_HWCAP2 bits.
    pub hwcap2: u64,
    /// Whether PR_SET_NO_NEW_PRIVS is set.
    pub no_new_privs: bool,
    /// Active SECCOMP_MODE.
    pub seccomp: u8,
    /// The wait status word reported by stat once the process is a zombie.
    pub exit_code: i32,
    /// Address-space totals and bounds.
    pub memory: ProcMemorySnapshot,
    /// The rendered /proc/<pid>/maps text.
    pub maps: Vec<u8>,
    /// Open descriptors.
    pub fds: Vec<ProcFdSnapshot>,
    /// The process's emulated credentials under the T0 runner.
    pub creds: Option<crate::syscall::creds::FakeCreds>,
}

impl ProcSnapshot {
    /// The context the shared file renderers use.
    pub fn context(&self) -> ProcContext<'_> {
        ProcContext {
            pid: self.pid,
            tgid: self.tgid,
            ppid: self.ppid,
            pgid: self.pgid,
            sid: self.sid,
            uid: self.uid,
            gid: self.gid,
            comm: &self.comm,
            state: self.state,
            threads: self.threads,
            exe: self.exe.as_deref(),
            argv: &self.argv,
            sig_mask: self.sig_mask,
            sig_ign: self.sig_ign,
            sig_cgt: self.sig_cgt,
            sig_pending: self.sig_pending,
            rsslim: self.rsslim,
            core_pattern: &self.core_pattern,
            coredump_filter: self.coredump_filter,
            starttime: self.starttime,
            arg_start: self.arg_start,
            arg_end: self.arg_end,
            env_start: self.env_start,
            env_end: self.env_end,
            hwcap: self.hwcap,
            hwcap2: self.hwcap2,
            no_new_privs: self.no_new_privs,
            seccomp: self.seccomp,
            exit_code: self.exit_code,
            creds: self.creds.as_ref(),
        }
    }

    /// Whether the snapshot's thread group contains tid.
    pub fn has_tid(&self, tid: u32) -> bool {
        self.tids.iter().any(|(thread, _)| *thread == tid)
    }

    /// A task view of one thread, or None when the thread is not tracked.
    pub fn task(&self, tid: u32) -> Option<ProcSnapshot> {
        let (_, comm) = self.tids.iter().find(|(thread, _)| *thread == tid)?;
        let mut task = self.clone();
        task.pid = tid;
        task.comm = *comm;
        Some(task)
    }

    /// Whether a descriptor number is open.
    pub fn has_fd(&self, fd: i32) -> bool {
        self.fds.iter().any(|entry| entry.fd == fd)
    }

    /// The descriptor entry for fd.
    pub fn fd(&self, fd: i32) -> Option<&ProcFdSnapshot> {
        self.fds.iter().find(|entry| entry.fd == fd)
    }
}

/// The synthetic init process every guest can inspect as /proc/1.
///
/// The runner reparents orphans to pid 1 and reports it as their parent, so the directory has to
/// exist and describe a sleeping, root-owned init rather than exposing the host's pid 1.
pub fn init_snapshot() -> ProcSnapshot {
    let mut comm = [0u8; 16];
    comm[..4].copy_from_slice(b"init");
    ProcSnapshot {
        pid: 1,
        tgid: 1,
        ppid: 0,
        pgid: 1,
        sid: 1,
        uid: 0,
        gid: 0,
        comm,
        state: b'S',
        threads: 1,
        tids: vec![(1, comm)],
        exe: Some(b"/sbin/init".to_vec()),
        cwd: b"/".to_vec(),
        argv: vec![b"/sbin/init".to_vec()],
        sig_mask: 0,
        sig_ign: 0,
        sig_cgt: 0,
        sig_pending: 0,
        rsslim: u64::MAX,
        core_pattern: b"core".to_vec(),
        coredump_filter: crate::coredump::DEFAULT_COREDUMP_FILTER,
        starttime: 0,
        arg_start: 0,
        arg_end: 0,
        env_start: 0,
        env_end: 0,
        hwcap: 0,
        hwcap2: 0,
        no_new_privs: false,
        seccomp: 0,
        exit_code: 0,
        memory: ProcMemorySnapshot::default(),
        maps: Vec::new(),
        fds: Vec::new(),
        creds: None,
    }
}

/// The guest process table as procfs sees it.
///
/// The pids vector is always populated so numeric /proc entries can be listed without taking a
/// full memory and descriptor snapshot of every process. Snapshots are added when a syscall may
/// actually open another process's directory or files.
#[derive(Clone, Debug, Default)]
pub struct ProcView {
    pids: Vec<u32>,
    procs: Vec<ProcSnapshot>,
}

impl ProcView {
    /// An empty view.
    pub fn new() -> Self {
        ProcView::default()
    }

    /// Record a tracked pid and keep the listing sorted.
    pub fn add_pid(&mut self, pid: u32) {
        if !self.pids.contains(&pid) {
            self.pids.push(pid);
            self.pids.sort_unstable();
        }
    }

    /// Record a complete process snapshot.
    pub fn add_snapshot(&mut self, snapshot: ProcSnapshot) {
        self.add_pid(snapshot.pid);
        if let Some(existing) = self
            .procs
            .iter_mut()
            .find(|entry| entry.pid == snapshot.pid)
        {
            *existing = snapshot;
        } else {
            self.procs.push(snapshot);
        }
    }

    /// The tracked process ids, sorted.
    pub fn pids(&self) -> &[u32] {
        &self.pids
    }

    /// Whether pid names a tracked process.
    pub fn contains(&self, pid: u32) -> bool {
        self.pids.contains(&pid)
    }

    /// The snapshot of pid, when one was taken.
    pub fn get(&self, pid: u32) -> Option<&ProcSnapshot> {
        self.procs.iter().find(|entry| entry.pid == pid)
    }
}

/// Generate a procfs file for a snapshotted process.
pub fn snapshot_content(target: ProcTarget, snapshot: &ProcSnapshot) -> Vec<u8> {
    let kind = match target {
        ProcTarget::PidFile(_, kind) => kind,
        _ => return Vec::new(),
    };
    let ctx = snapshot.context();
    match kind {
        ProcFileKind::Maps => snapshot.maps.clone(),
        ProcFileKind::Stat => stat_text(&ctx, snapshot.memory),
        ProcFileKind::Status => status_text(&ctx, snapshot.memory.totals),
        ProcFileKind::Statm => statm_text(snapshot.memory.totals),
        ProcFileKind::Cmdline => cmdline(&ctx),
        ProcFileKind::Comm => {
            let mut out = ctx.comm_text();
            out.push(b'\n');
            out
        }
        ProcFileKind::CpuInfo => cpuinfo(&ctx),
        ProcFileKind::Mounts => crate::mounts::mounts(),
        ProcFileKind::MountInfo => crate::mounts::mountinfo(),
        ProcFileKind::CoredumpFilter => format!("{:08x}\n", ctx.coredump_filter).into_bytes(),
    }
}

/// The arm64 HWCAP bit names, in the kernel's `hwcap_str` order.
///
/// The table is indexed by bit, so a feature the kernel has no name for is left empty rather
/// than shifting every later name.
const HWCAP_NAMES: [&str; 64] = [
    "fp",
    "asimd",
    "evtstrm",
    "aes",
    "pmull",
    "sha1",
    "sha2",
    "crc32",
    "atomics",
    "fphp",
    "asimdhp",
    "cpuid",
    "asimdrdm",
    "jscvt",
    "fcma",
    "lrcpc",
    "dcpop",
    "sha3",
    "sm3",
    "sm4",
    "asimddp",
    "sha512",
    "sve",
    "asimdfhm",
    "dit",
    "uscat",
    "ilrcpc",
    "flagm",
    "ssbs",
    "sb",
    "paca",
    "pacg",
    "gcs",
    "cmpbr",
    "fprcvt",
    "f8mm8",
    "f8mm4",
    "svef16mm",
    "sveeltperm",
    "sveaes2",
    "svebfscale",
    "sve2p2",
    "sme2p2",
    "smesbitperm",
    "smeaes",
    "smesfexpa",
    "smestmop",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
    "?",
];

/// The arm64 HWCAP2 bit names, in the kernel's `hwcap2_str` order.
///
/// The table spans all 64 bits so the SME2 group above bit 36 (and the kernel's other
/// upper-half names) appears in `/proc/cpuinfo`, exactly like the lower bits.
const HWCAP2_NAMES: [&str; 64] = [
    "dcpodp",
    "sve2",
    "sveaes",
    "svepmull",
    "svebitperm",
    "svesha3",
    "svesm4",
    "flagm2",
    "frint",
    "svei8mm",
    "svef32mm",
    "svef64mm",
    "svebf16",
    "i8mm",
    "bf16",
    "dgh",
    "rng",
    "bti",
    "mte",
    "ecv",
    "afp",
    "ntl",
    "mte3",
    "sme",
    "sme_i16i64",
    "sme_f64f64",
    "sme_i8i32",
    "sme_f16f32",
    "sme_b16f32",
    "sme_f32f32",
    "sme_fa64",
    "wfxt",
    "ebf16",
    "sve_ebf16",
    "cssc",
    "rprfm",
    "sve2p1",
    "sme2",
    "sme2p1",
    "sme_i16i32",
    "sme_bi32i32",
    "sme_b16b16",
    "sme_f16f16",
    "mops",
    "hbc",
    "sve_b16b16",
    "lrcpc3",
    "lse128",
    "fpmr",
    "",
    "",
    "f8cvt",
    "f8fma",
    "f8dp4",
    "f8dp2",
    "f8e4m3",
    "f8e5m2",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
];

/// Append the space-separated names of every set bit, in bit order.
fn push_feature_names(out: &mut String, bits: u64, names: &[&str]) {
    for (bit, name) in names.iter().enumerate() {
        if bits & (1 << bit) != 0 && !name.is_empty() {
            out.push(' ');
            out.push_str(name);
        }
    }
}

/// Generate /proc/cpuinfo for the single emulated CPU.
///
/// The field names are the arm64 kernel's, which is what `lscpu` and the CPU-detection helpers
/// in guests read: `processor`, `BogoMIPS`, `Features` and the MIDR decomposition
/// (`CPU implementer`/`architecture`/`variant`/`part`/`revision`). The feature list comes from the
/// same HWCAP bits the auxiliary vector carries, so the two never disagree. Two compatibility
/// spellings are added on purpose: `flags` repeats the feature list under the x86 key, and
/// `midr` carries the raw register value, because guest tooling written against either
/// convention reads this file. The sysfs `cpu0/regs/identification/midr_el1` file reports the
/// same MIDR.
fn cpuinfo(ctx: &ProcContext) -> Vec<u8> {
    let mut features = String::new();
    push_feature_names(&mut features, ctx.hwcap, &HWCAP_NAMES);
    push_feature_names(&mut features, ctx.hwcap2, &HWCAP2_NAMES);
    let midr = crate::sysfs::MIDR_EL1;
    let mut out = String::new();
    // One identical block per guest-visible CPU (one, unless guest threads run in parallel).
    for cpu in 0..crate::hostproc::guest_cpus() {
        cpuinfo_block(&mut out, cpu, &features, midr);
    }
    out.into_bytes()
}

fn cpuinfo_block(out: &mut String, cpu: u32, features: &str, midr: u32) {
    out.push_str(&format!("processor\t: {cpu}\n"));
    // There is no BogoMIPS calibration for an emulated CPU. The kernel always prints the field
    // and parsers require it, so report the 1 GHz CNTFRQ-derived 48.00 a comparable in-order
    // core shows.
    out.push_str("BogoMIPS\t: 48.00\n");
    out.push_str(&format!("Features\t:{features}\n"));
    out.push_str(&format!("flags\t\t:{features}\n"));
    out.push_str(&format!(
        "CPU implementer\t: 0x{:02x}\n",
        (midr >> 24) & 0xff
    ));
    out.push_str("CPU architecture: 8\n");
    out.push_str(&format!("CPU variant\t: 0x{:x}\n", (midr >> 20) & 0xf));
    out.push_str(&format!("CPU part\t: 0x{:03x}\n", (midr >> 4) & 0xfff));
    out.push_str(&format!("CPU revision\t: {}\n", midr & 0xf));
    out.push_str(&format!("midr\t\t: 0x{midr:08x}\n"));
    out.push('\n');
}

fn cmdline(ctx: &ProcContext) -> Vec<u8> {
    let mut out = Vec::new();
    for arg in ctx.argv {
        out.extend_from_slice(arg);
        out.push(0);
    }
    out
}

/// Parse the initial argv a loaded image puts on its stack.
///
/// The loader lays out argc at sp followed by argc pointers, exactly as Linux does. A malformed
/// stack yields whatever could be read, which is enough for /proc/self/cmdline.
pub fn initial_argv(mem: &impl Memory, sp: u64) -> Vec<Vec<u8>> {
    let mut argv = Vec::new();
    let Ok(argc) = mem.read_u64(sp) else {
        return argv;
    };
    let count = argc.min(4096);
    for index in 0..count {
        let Ok(pointer) = mem.read_u64(sp + 8 + index * 8) else {
            break;
        };
        if pointer == 0 {
            break;
        }
        argv.push(read_cstr(mem, pointer));
    }
    argv
}

fn read_cstr(mem: &impl Memory, addr: u64) -> Vec<u8> {
    let mut out = Vec::new();
    for index in 0..4096u64 {
        match mem.read_u8(addr + index) {
            Ok(0) | Err(_) => break,
            Ok(byte) => out.push(byte),
        }
    }
    out
}

/// The argv/envp string bounds the initial stack carries.
///
/// /proc/self/stat reports arg_start/arg_end and env_start/env_end as the byte range of the
/// argument and environment strings. The loader places argc, the argv pointers, the NULL
/// terminator, the envp pointers and the auxv below the strings, so the pointers themselves say
/// where each range starts; the range ends just past each string's NUL.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct InitialStackBounds {
    /// First byte of the first argv string.
    pub arg_start: u64,
    /// First byte past the last argv string (including its NUL).
    pub arg_end: u64,
    /// First byte of the first envp string.
    pub env_start: u64,
    /// First byte past the last envp string (including its NUL).
    pub env_end: u64,
}

/// Read the argv/envp string bounds from the initial stack at sp.
pub fn initial_stack_bounds(mem: &impl Memory, sp: u64) -> InitialStackBounds {
    let mut bounds = InitialStackBounds::default();
    let Ok(argc) = mem.read_u64(sp) else {
        return bounds;
    };
    let count = argc.min(4096);
    for index in 0..count {
        let Ok(pointer) = mem.read_u64(sp + 8 + index * 8) else {
            return bounds;
        };
        if pointer == 0 {
            break;
        }
        // The loader pushes the strings in reverse order, so the first argv pointer is the
        // highest address. The kernel's fields describe the whole string region: the lowest
        // start and the highest end.
        if bounds.arg_start == 0 || pointer < bounds.arg_start {
            bounds.arg_start = pointer;
        }
        bounds.arg_end = bounds.arg_end.max(string_end(mem, pointer));
    }
    let envp = sp + 8 + 8 * (argc + 1);
    for index in 0..4096u64 {
        let Some(at) = envp.checked_add(index * 8) else {
            break;
        };
        let Ok(pointer) = mem.read_u64(at) else {
            break;
        };
        if pointer == 0 {
            break;
        }
        if bounds.env_start == 0 || pointer < bounds.env_start {
            bounds.env_start = pointer;
        }
        bounds.env_end = bounds.env_end.max(string_end(mem, pointer));
    }
    // The kernel reports an empty environment as an empty range at the end of the argument
    // strings, not as zero: env_start == env_end == arg_end.
    if bounds.env_end == 0 {
        bounds.env_start = bounds.arg_end;
        bounds.env_end = bounds.arg_end;
    }
    bounds
}

/// One byte past the NUL terminating the string at addr, bounded to one page.
fn string_end(mem: &impl Memory, addr: u64) -> u64 {
    for offset in 0..4096u64 {
        match mem.read_u8(addr + offset) {
            Ok(0) => return addr + offset + 1,
            Ok(_) => {}
            Err(_) => return addr + offset,
        }
    }
    addr + 4096
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::DT_REG;
    use rox_mem::{Memory, Perms, VmSpace};

    /// HWCAP bits the cpuinfo test uses.
    const HWCAP_FP: u64 = 1 << 0;
    const HWCAP_ASIMD: u64 = 1 << 1;
    const HWCAP_CRC32: u64 = 1 << 7;
    const HWCAP_SVE: u64 = 1 << 22;

    fn context<'a>(argv: &'a [Vec<u8>], bounds: InitialStackBounds) -> ProcContext<'a> {
        ProcContext {
            pid: 4096,
            tgid: 4096,
            ppid: 1,
            pgid: 4096,
            sid: 4096,
            uid: 1000,
            gid: 1000,
            comm: b"threaded\0\0\0\0\0\0\0\0",
            state: b'R',
            threads: 3,
            exe: Some(b"/bin/app"),
            argv,
            sig_mask: 0x100,
            sig_ign: 0x2,
            sig_cgt: 0x4,
            sig_pending: 0x8,
            rsslim: u64::MAX,
            core_pattern: b"core",
            coredump_filter: 0x33,
            starttime: 12345,
            arg_start: bounds.arg_start,
            arg_end: bounds.arg_end,
            env_start: bounds.env_start,
            env_end: bounds.env_end,
            hwcap: HWCAP_FP | HWCAP_ASIMD | HWCAP_SVE,
            hwcap2: 0,
            no_new_privs: false,
            seccomp: 0,
            exit_code: 0,
            creds: None,
        }
    }

    /// A small address space: RX image, RW image, and the initial stack.
    fn space() -> (VmSpace, InitialStackBounds) {
        let mut mem = VmSpace::new();
        mem.map_fixed_kind(0x10_0000, 0x1000, Perms::RX, VmaKind::Image)
            .unwrap();
        mem.map_fixed_kind(0x10_1000, 0x1000, Perms::RW, VmaKind::Image)
            .unwrap();
        mem.set_brk_base(0x10_2000).unwrap();
        mem.map_fixed_kind(0x20_0000, 0x2000, Perms::RW, VmaKind::Stack)
            .unwrap();
        let sp = 0x20_1000;
        mem.write_u64(sp, 2).unwrap();
        mem.write_u64(sp + 8, 0x20_1800).unwrap();
        mem.write_u64(sp + 16, 0x20_1810).unwrap();
        mem.write_u64(sp + 24, 0).unwrap();
        mem.write_u64(sp + 32, 0x20_1900).unwrap();
        mem.write_u64(sp + 40, 0).unwrap();
        mem.write(0x20_1800, b"prog\0").unwrap();
        mem.write(0x20_1810, b"-x\0").unwrap();
        mem.write(0x20_1900, b"A=1\0").unwrap();
        let bounds = initial_stack_bounds(&mem, sp);
        (mem, bounds)
    }

    #[test]
    fn stat_has_all_fifty_two_fields_and_the_kernel_ordering() {
        let (mem, bounds) = space();
        assert_eq!(
            bounds,
            InitialStackBounds {
                arg_start: 0x20_1800,
                arg_end: 0x20_1813,
                env_start: 0x20_1900,
                env_end: 0x20_1904,
            }
        );
        let argv = vec![b"prog".to_vec(), b"-x".to_vec()];
        let ctx = context(&argv, bounds);
        let target = ProcTarget::PidFile(ProcRef::process(4096), ProcFileKind::Stat);
        let bytes = content(target, &mem, &ctx);
        let text = String::from_utf8(bytes).unwrap();
        let fields: Vec<&str> = text.trim_end().split(' ').collect();
        assert_eq!(fields.len(), 52, "{text}");
        assert_eq!(fields[0], "4096");
        assert_eq!(fields[1], "(threaded)");
        assert_eq!(fields[2], "R");
        assert_eq!(fields[3], "1");
        assert_eq!(fields[4], "4096");
        assert_eq!(fields[5], "4096");
        assert_eq!(fields[8], "0", "flags");
        assert_eq!(fields[17], "20", "priority");
        assert_eq!(fields[18], "0", "nice");
        assert_eq!(fields[19], "3", "num_threads");
        assert_eq!(fields[21], "12345", "starttime");
        assert_eq!(fields[22], "16384", "vsize");
        assert_eq!(fields[23], "4", "rss pages");
        assert_eq!(fields[24], u64::MAX.to_string(), "rsslim");
        assert_eq!(fields[25], "1048576", "startcode");
        assert_eq!(fields[26], "1052672", "endcode");
        assert_eq!(fields[27], "2097152", "startstack");
        assert_eq!(fields[30], "8", "pending");
        assert_eq!(fields[31], "256", "blocked");
        assert_eq!(fields[32], "2", "sigignore");
        assert_eq!(fields[33], "4", "sigcatch");
        assert_eq!(fields[37], "17", "exit_signal");
        assert_eq!(fields[38], "0", "processor");
        assert_eq!(fields[39], "0", "rt_priority");
        assert_eq!(fields[40], "0", "policy");
        assert_eq!(fields[44], "1052672", "start_data");
        assert_eq!(fields[45], "1056768", "end_data");
        assert_eq!(fields[46], "1056768", "start_brk");
        assert_eq!(fields[47], "2103296", "arg_start");
        assert_eq!(fields[48], "2103315", "arg_end");
        assert_eq!(fields[49], "2103552", "env_start");
        assert_eq!(fields[50], "2103556", "env_end");
        assert_eq!(fields[51], "0", "exit_code");
    }

    #[test]
    fn cpuinfo_reports_the_emulated_cpu_and_its_feature_flags() {
        let (mem, bounds) = space();
        let argv = vec![b"prog".to_vec()];
        let mut ctx = context(&argv, bounds);
        let target = ProcTarget::PidFile(ProcRef::process(4096), ProcFileKind::CpuInfo);
        let bytes = content(target, &mem, &ctx);
        let text = String::from_utf8(bytes).unwrap();
        let field = |key: &str| {
            text.lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    if name.trim_end() == key {
                        Some(value.trim().to_string())
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| panic!("missing {key} in {text}"))
        };
        assert_eq!(field("processor"), "0");
        assert_eq!(field("CPU architecture"), "8");
        assert_eq!(field("CPU implementer"), "0x41");
        assert_eq!(field("CPU variant"), "0x0");
        assert_eq!(field("CPU part"), "0xd0c");
        assert_eq!(field("CPU revision"), "0");
        assert_eq!(field("midr"), "0x410fd0c0");
        assert_eq!(field("BogoMIPS"), "48.00");
        assert_eq!(field("Features"), "fp asimd sve");
        assert_eq!(
            field("flags"),
            field("Features"),
            "the x86 spelling repeats the feature list"
        );
        // The feature list follows the persona bits, in the kernel's order: appending an
        // HWCAP2 bit puts its name after every HWCAP name.
        ctx.hwcap = HWCAP_FP | HWCAP_ASIMD | HWCAP_CRC32;
        ctx.hwcap2 = 1 << 1; // sve2
        let target = ProcTarget::PidFile(ProcRef::process(4096), ProcFileKind::CpuInfo);
        let bytes = content(target, &mem, &ctx);
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("Features\t: fp asimd crc32 sve2\n"), "{text}");
        assert!(text.contains("flags\t\t: fp asimd crc32 sve2\n"), "{text}");

        // The upper HWCAP2 half is named too, so the SME2 group reaches /proc/cpuinfo and
        // agrees with AT_HWCAP2.  SME2P1 is only printed when its bit is set.
        ctx.hwcap2 = (1 << 23) | (1 << 37) | (1 << 42);
        let bytes = content(target, &mem, &ctx);
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("sme sme2 sme_f16f16\n"), "{text}");
        assert!(!text.contains("sme2p1"), "{text}");
        assert_eq!(
            text.matches("sme2 ").count(),
            2,
            "sme2 appears as its own token in Features and flags: {text}"
        );

        // FEAT_SVE2p2 lives in the upper AT_HWCAP half, and FEAT_SVE_B16B16 plus the
        // FP8/FPMR group in the upper HWCAP2 half.  Names are printed at their kernel bit
        // positions; the two unimplemented HWCAP2 gaps (LUT/FAMINMAX) stay unnamed.
        ctx.hwcap = HWCAP_FP | HWCAP_SVE | (1 << 41);
        ctx.hwcap2 = (1 << 45)
            | (1 << 48)
            | (1 << 51)
            | (1 << 52)
            | (1 << 53)
            | (1 << 54)
            | (1 << 55)
            | (1 << 56);
        let bytes = content(target, &mem, &ctx);
        let text = String::from_utf8(bytes).unwrap();
        assert!(
            text.contains(
                "Features\t: fp sve sve2p2 sve_b16b16 fpmr f8cvt f8fma f8dp4 f8dp2 f8e4m3 f8e5m2\n"
            ),
            "{text}"
        );
        assert_eq!(
            text.matches("sve2p2 ").count(),
            2,
            "sve2p2 appears under both Features and flags: {text}"
        );
    }

    #[test]
    fn cpuinfo_is_a_read_only_proc_entry() {
        assert_eq!(
            classify(b"/proc/cpuinfo", 4096, |_| false),
            Some(ProcTarget::PidFile(
                ProcRef::process(4096),
                ProcFileKind::CpuInfo
            ))
        );
        let lists = DirLists {
            pids: &[1, 4096],
            tids: &[],
            fds: &[0],
        };
        let entries = entries(ProcTarget::ProcDir, &lists).unwrap();
        assert!(
            entries
                .iter()
                .any(|entry| entry.name == b"cpuinfo" && entry.dtype == DT_REG)
        );
        let stx = statx(
            ProcTarget::PidFile(ProcRef::process(4096), ProcFileKind::CpuInfo),
            1000,
            1000,
        )
        .unwrap();
        assert_eq!(stx.mode & 0o170000, S_IFREG);
        assert_eq!(stx.mode & 0o777, 0o444);
    }

    #[test]
    fn statm_accounts_text_and_data_pages() {
        let (mem, bounds) = space();
        let argv = vec![b"prog".to_vec()];
        let ctx = context(&argv, bounds);
        let target = ProcTarget::PidFile(ProcRef::process(4096), ProcFileKind::Statm);
        let bytes = content(target, &mem, &ctx);
        assert_eq!(String::from_utf8(bytes).unwrap(), "4 4 0 2 0 2 0\n");
    }

    #[test]
    fn classify_tracks_numeric_pids_self_and_init() {
        assert_eq!(
            classify(b"/proc/1/stat", 4096, |_| false),
            Some(ProcTarget::PidFile(ProcRef::process(1), ProcFileKind::Stat))
        );
        assert_eq!(
            classify(b"/proc/4097/stat", 4096, |pid| pid == 4097),
            Some(ProcTarget::PidFile(
                ProcRef::process(4097),
                ProcFileKind::Stat
            ))
        );
        assert_eq!(
            classify(b"/proc/4098/stat", 4096, |pid| pid == 4097),
            Some(ProcTarget::Missing),
            "an untracked numeric pid must not fall back to the host"
        );
        assert_eq!(
            classify(b"/proc/self", 4096, |_| false),
            Some(ProcTarget::PidDir(ProcRef {
                pid: 4096,
                tid: None,
                alias: true,
            }))
        );
        assert_eq!(
            classify(b"/proc/4096", 4096, |_| false),
            Some(ProcTarget::PidDir(ProcRef::process(4096)))
        );
        assert_eq!(
            classify(b"/proc/self/task/77/status", 4096, |_| false),
            Some(ProcTarget::PidFile(
                ProcRef::task(4096, 77, true),
                ProcFileKind::Status
            ))
        );
        assert_eq!(
            classify(b"/proc/4097/task/77", 4096, |pid| pid == 4097),
            Some(ProcTarget::PidTaskTidDir(4097, 77))
        );
        assert_eq!(
            classify(b"/proc/4097/sys/kernel", 4096, |pid| pid == 4097),
            Some(ProcTarget::Missing)
        );
    }

    #[test]
    fn sys_kernel_exposes_the_core_pattern_and_the_filter() {
        assert_eq!(
            classify(b"/proc/sys", 4096, |_| false),
            Some(ProcTarget::SysDir)
        );
        assert_eq!(
            classify(b"/proc/sys/kernel", 4096, |_| false),
            Some(ProcTarget::SysKernelDir)
        );
        assert_eq!(
            classify(b"/proc/sys/kernel/core_pattern", 4096, |_| false),
            Some(ProcTarget::SysKernelFile(SysFileKind::CorePattern))
        );
        assert_eq!(
            classify(b"/proc/sys/kernel/unknown", 4096, |_| false),
            Some(ProcTarget::Missing)
        );
        assert_eq!(
            classify(b"/proc/self/coredump_filter", 4096, |_| false),
            Some(ProcTarget::PidFile(
                ProcRef {
                    pid: 4096,
                    tid: None,
                    alias: true,
                },
                ProcFileKind::CoredumpFilter
            ))
        );

        let (mem, bounds) = space();
        let argv: Vec<Vec<u8>> = Vec::new();
        let mut ctx = context(&argv, bounds);
        ctx.core_pattern = b"core.%p";
        ctx.coredump_filter = 0x3f;
        assert_eq!(
            content(
                ProcTarget::SysKernelFile(SysFileKind::CorePattern),
                &mem,
                &ctx
            ),
            b"core.%p\n"
        );
        assert_eq!(
            content(
                ProcTarget::PidFile(ProcRef::process(4096), ProcFileKind::CoredumpFilter),
                &mem,
                &ctx
            ),
            b"0000003f\n"
        );
        let lists = DirLists::default();
        let names: Vec<String> = entries(ProcTarget::SysKernelDir, &lists)
            .unwrap()
            .into_iter()
            .map(|entry| String::from_utf8(entry.name).unwrap())
            .collect();
        assert!(names.iter().any(|name| name == "core_pattern"), "{names:?}");
        let root: Vec<String> = entries(ProcTarget::ProcDir, &lists)
            .unwrap()
            .into_iter()
            .map(|entry| String::from_utf8(entry.name).unwrap())
            .collect();
        assert!(root.iter().any(|name| name == "sys"), "{root:?}");
    }

    #[test]
    fn directory_entries_name_processes_tasks_and_descriptors() {
        let lists = DirLists {
            pids: &[1, 4096],
            tids: &[4096, 4097],
            fds: &[0, 3],
        };
        let names = |target| {
            entries(target, &lists)
                .unwrap()
                .into_iter()
                .map(|entry| String::from_utf8(entry.name).unwrap())
                .collect::<Vec<_>>()
        };
        let root = names(ProcTarget::ProcDir);
        assert!(root.iter().any(|name| name == "self"));
        assert!(root.iter().any(|name| name == "thread-self"));
        assert!(root.iter().any(|name| name == "1"));
        assert!(root.iter().any(|name| name == "4096"));
        let process = names(ProcTarget::PidDir(ProcRef::process(4096)));
        assert!(process.iter().any(|name| name == "maps"));
        assert!(process.iter().any(|name| name == "task"));
        let tasks = names(ProcTarget::PidTaskDir(4096));
        assert_eq!(tasks, [".", "..", "4096", "4097"]);
        let descriptors = names(ProcTarget::PidFdDir(ProcRef::process(4096)));
        assert!(descriptors.iter().any(|name| name == "0"));
        assert!(descriptors.iter().any(|name| name == "3"));
    }

    #[test]
    fn the_init_process_reports_a_complete_sleeping_record() {
        let snapshot = init_snapshot();
        assert_eq!(snapshot.pid, 1);
        assert_eq!(snapshot.tgid, 1);
        assert_eq!(snapshot.ppid, 0);
        assert_eq!(snapshot.uid, 0);
        assert_eq!(snapshot.state, b'S');
        assert!(snapshot.has_tid(1));
        assert!(snapshot.task(2).is_none());
        assert!(snapshot.maps.is_empty());

        let target = ProcTarget::PidFile(ProcRef::process(1), ProcFileKind::Stat);
        let stat = String::from_utf8(snapshot_content(target, &snapshot)).unwrap();
        let fields: Vec<&str> = stat.trim_end().split(' ').collect();
        assert_eq!(fields.len(), 52, "{stat}");
        assert_eq!(fields[0], "1");
        assert_eq!(fields[1], "(init)");
        assert_eq!(fields[2], "S");
        assert_eq!(fields[3], "0");

        let target = ProcTarget::PidFile(ProcRef::process(1), ProcFileKind::Status);
        let status = String::from_utf8(snapshot_content(target, &snapshot)).unwrap();
        assert!(status.contains("Name:\tinit\n"), "{status}");
        assert!(status.contains("State:\tS (sleeping)\n"), "{status}");
        assert!(status.contains("Tgid:\t1\n"), "{status}");
        assert!(status.contains("Pid:\t1\n"), "{status}");
        assert!(status.contains("PPid:\t0\n"), "{status}");

        let target = ProcTarget::PidFile(ProcRef::process(1), ProcFileKind::Cmdline);
        let cmdline = snapshot_content(target, &snapshot);
        assert_eq!(cmdline, b"/sbin/init\0");
    }

    #[test]
    fn a_task_view_uses_the_thread_id_and_the_group_id() {
        let snapshot = init_snapshot();
        let task = snapshot.task(1).unwrap();
        assert_eq!(task.pid, 1);
        assert_eq!(task.tgid, 1);
        let target = ProcTarget::PidFile(ProcRef::task(1, 1, false), ProcFileKind::Status);
        let status = String::from_utf8(snapshot_content(target, &task)).unwrap();
        assert!(status.contains("Tgid:\t1\n"), "{status}");
        assert!(status.contains("Pid:\t1\n"), "{status}");
    }

    #[test]
    fn a_process_view_keeps_pids_sorted_and_attaches_snapshots() {
        let mut view = ProcView::new();
        view.add_pid(4097);
        view.add_pid(1);
        view.add_snapshot(init_snapshot());
        assert_eq!(view.pids(), [1, 4097]);
        assert!(view.contains(1));
        assert!(view.contains(4097));
        assert!(!view.contains(4098));
        assert!(view.get(1).is_some());
        assert!(view.get(4097).is_none());
    }

    #[test]
    fn initial_stack_bounds_survive_an_empty_environment() {
        let (mut mem, _) = space();
        let sp = 0x20_1000;
        // argc = 0: only the argv NULL terminator, then an immediately empty envp.
        mem.write_u64(sp, 0).unwrap();
        mem.write_u64(sp + 8, 0).unwrap();
        mem.write_u64(sp + 16, 0).unwrap();
        let bounds = initial_stack_bounds(&mem, sp);
        assert_eq!(bounds.arg_start, 0);
        assert_eq!(bounds.arg_end, 0);
        assert_eq!(bounds.env_start, 0);
        assert_eq!(bounds.env_end, 0);
    }
}
