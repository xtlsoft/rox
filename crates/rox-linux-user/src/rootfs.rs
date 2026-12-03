//! Rootfs mode: proot-like path translation for a whole AArch64 distribution.
//!
//! With `--rootfs DIR` (`ROX_ROOTFS`), every absolute guest path resolves inside `DIR` exactly as
//! if the guest had been `chroot`ed there, except for a short list of *binds* that map a guest
//! subtree onto a host path, and the emulated `/proc` and `/sys` trees, which the syscall layer
//! serves itself.
//!
//! # Semantics
//!
//! * Paths are resolved in the guest namespace, one component at a time: an absolute symlink
//!   target restarts at the guest root (`DIR`), a relative one continues from the link's
//!   directory, and `..` at the root stays at the root. The result is a *canonical guest path*
//!   whose directories are all real (no symlinks), so mapping it to the host is a string
//!   operation: `DIR` + path, or the bind's host path + the rest.
//! * The final component is followed only when the operation follows symlinks
//!   ([`Rootfs::resolve`] with `follow_last`), so `lstat`, `readlink`, `unlink` and `rename` act
//!   on the link itself.
//! * Inside a bind or an emulated tree the walk stops: the rest of the path is appended
//!   lexically and the host kernel (or the procfs/sysfs emulation) resolves it. A bind is a host
//!   directory, so its own symlinks keep their host meaning.
//! * The default binds are `/dev`, `/tmp`, and the host's `/etc/resolv.conf` and `/etc/hosts`
//!   when they exist (name resolution works out of the box). `--bind HOST[:GUEST]` adds more;
//!   `--no-default-binds` drops the defaults. `/proc` and `/sys` are always the emulated trees.
//!
//! # Cost
//!
//! A path whose parent directory was resolved before costs one hash lookup: the resolved
//! parent of every walked path is cached (raw guest directory -> canonical guest directory).
//! Symlinks are read relative to an `O_PATH` descriptor of `DIR` opened once, so the walk never
//! concatenates or re-resolves the host prefix. A following operation probes its final
//! component with one `readlinkat` (or, for `open` and `stat`, retries only when the host
//! reports a symlink). Operations that may turn a directory into something else (`rename`,
//! `unlink`, `rmdir`, `symlink`) drop the cache entries under the path they touched. The cache
//! is per emulator process; a sibling process that replaces a cached directory with a symlink
//! is not noticed (proot has the same window).

use std::collections::HashMap;
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::host;

/// Maximum number of symlinks one resolution follows (the kernel's `MAXSYMLINKS`).
const MAX_LINKS: u32 = 40;
/// Cache entries kept before the cache is simply cleared.
const CACHE_LIMIT: usize = 4096;
/// Guest trees the syscall layer emulates itself; the walk never enters them.
const VIRTUAL_TREES: [&[u8]; 2] = [b"/proc", b"/sys"];

/// One bind: a guest subtree served from a host path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bind {
    /// Absolute, normalised guest path (`/tmp`).
    pub guest: Vec<u8>,
    /// Absolute host path (`/tmp`), canonicalised when it exists.
    pub host: Vec<u8>,
}

impl Bind {
    /// Parse a `--bind` argument: `HOST` or `HOST:GUEST`. `GUEST` defaults to `HOST`.
    pub fn parse(spec: &str) -> Result<Bind, String> {
        let (host_part, guest_part) = match spec.split_once(':') {
            Some((host, guest)) => (host, guest),
            None => (spec, spec),
        };
        if host_part.is_empty() || guest_part.is_empty() {
            return Err(format!("--bind {spec}: expected HOST[:GUEST]"));
        }
        if !guest_part.starts_with('/') {
            return Err(format!("--bind {spec}: the guest path must be absolute"));
        }
        let host_path = Path::new(host_part);
        let host_abs = if host_path.is_absolute() {
            host_path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|error| format!("--bind {spec}: {error}"))?
                .join(host_path)
        };
        Ok(Bind::new(&host_abs, guest_part.as_bytes()))
    }

    /// A bind of `guest` onto `host`; the host path is canonicalised when it exists, so a
    /// descriptor's `/proc/self/fd` link maps back to the guest path.
    pub fn new(host: &Path, guest: &[u8]) -> Bind {
        let host = std::fs::canonicalize(host).unwrap_or_else(|_| host.to_path_buf());
        Bind {
            guest: normalize(guest),
            host: host.as_os_str().as_bytes().to_vec(),
        }
    }
}

/// The default binds: `/dev`, `/tmp`, and the host's resolver configuration.
pub fn default_binds() -> Vec<Bind> {
    let mut binds = vec![
        Bind::new(Path::new("/dev"), b"/dev"),
        Bind::new(Path::new("/tmp"), b"/tmp"),
    ];
    for file in ["/etc/resolv.conf", "/etc/hosts"] {
        if Path::new(file).exists() {
            binds.push(Bind::new(Path::new(file), file.as_bytes()));
        }
    }
    binds
}

/// Encode binds for `ROX_ROOTFS_BINDS`: one `HOST<tab>GUEST` pair per line (neither a tab nor
/// a newline appears in sane paths).
pub fn encode_binds(binds: &[Bind]) -> String {
    binds
        .iter()
        .map(|bind| {
            format!(
                "{}\t{}",
                String::from_utf8_lossy(&bind.host),
                String::from_utf8_lossy(&bind.guest)
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Decode `ROX_ROOTFS_BINDS` (see [`encode_binds`]).
pub fn decode_binds(text: &str) -> Vec<Bind> {
    text.lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(host, guest)| Bind {
            guest: normalize(guest.as_bytes()),
            host: host.as_bytes().to_vec(),
        })
        .collect()
}

/// A rootfs: the guest's `/`, its binds and the resolution cache.
#[derive(Debug)]
pub struct Rootfs {
    /// Host path of the root, canonical, without a trailing slash.
    root: Vec<u8>,
    /// `O_PATH` descriptor of the root; every in-root symlink is read relative to it.
    root_fd: i32,
    /// Binds, longest guest path first.
    binds: Vec<Bind>,
    /// Raw guest directory -> canonical guest directory.
    cache: Mutex<HashMap<Vec<u8>, Vec<u8>>>,
    /// Device numbers (major, minor) of the filesystems behind the host's `/dev` and
    /// `/dev/pts`; an object on one of them is a host device-tree object (see
    /// [`Rootfs::is_host_dev`]).
    host_devs: Vec<(u32, u32)>,
}

impl Drop for Rootfs {
    fn drop(&mut self) {
        let _ = host::close_fd(self.root_fd);
    }
}

/// Where a canonical guest path lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Inside the rootfs directory.
    Root,
    /// Inside the bind with this index.
    Bind(usize),
    /// Inside an emulated tree (`/proc`, `/sys`).
    Virtual,
}

impl Rootfs {
    /// Open a rootfs at `root` with the given binds.
    pub fn new(root: &Path, binds: Vec<Bind>) -> std::io::Result<Rootfs> {
        let canonical = std::fs::canonicalize(root)?;
        if !canonical.is_dir() {
            return Err(std::io::Error::from_raw_os_error(host::ENOTDIR));
        }
        let bytes = canonical.as_os_str().as_bytes().to_vec();
        let root_fd = host::openat_bytes(
            host::AT_FDCWD,
            &bytes,
            host::O_PATH | host::HOST_O_DIRECTORY | host::O_CLOEXEC,
            0,
        )
        .map_err(std::io::Error::from_raw_os_error)?;
        // Keep the descriptor away from the low numbers a guest expects to be free; the
        // emulator's own descriptors live high.
        let root_fd = move_high(root_fd);
        let mut binds = binds;
        binds.sort_by(|a, b| b.guest.len().cmp(&a.guest.len()));
        binds.dedup_by(|a, b| a.guest == b.guest);
        let host_devs = [&b"/dev"[..], b"/dev/pts"]
            .iter()
            .filter_map(|dir| {
                host::statx_at(host::AT_FDCWD, dir, 0, host::STATX_BASIC_STATS)
                    .ok()
                    .map(|stx| (stx.dev_major, stx.dev_minor))
            })
            .collect();
        Ok(Rootfs {
            root: if bytes == b"/" { Vec::new() } else { bytes },
            root_fd,
            binds,
            cache: Mutex::new(HashMap::new()),
            host_devs,
        })
    }

    /// The rootfs selected by `ROX_ROOTFS` and `ROX_ROOTFS_BINDS`, if any.
    pub fn from_env() -> Option<Arc<Rootfs>> {
        let root = std::env::var_os("ROX_ROOTFS")?;
        let binds = std::env::var("ROX_ROOTFS_BINDS")
            .map(|text| decode_binds(&text))
            .unwrap_or_else(|_| default_binds());
        match Rootfs::new(Path::new(&root), binds) {
            Ok(rootfs) => Some(Arc::new(rootfs)),
            Err(error) => {
                eprintln!("rox: --rootfs {}: {error}", Path::new(&root).display());
                None
            }
        }
    }

    /// Whether a host object lives on the host's `/dev` (devtmpfs) or `/dev/pts` filesystem:
    /// a real device node or directory of the host, reached through a bind of `/dev`. A device
    /// node inside the rootfs directory is on the rootfs's own filesystem and is not one.
    pub fn is_host_dev(&self, stx: &host::Statx) -> bool {
        self.host_devs.contains(&(stx.dev_major, stx.dev_minor))
    }

    /// Host path of the root directory.
    pub fn root(&self) -> &Path {
        if self.root.is_empty() {
            Path::new("/")
        } else {
            Path::new(OsStr::from_bytes(&self.root))
        }
    }

    /// The binds, longest guest path first.
    pub fn binds(&self) -> &[Bind] {
        &self.binds
    }

    /// Classify a canonical (or at least normalised) absolute guest path.
    pub fn place(&self, guest: &[u8]) -> Place {
        for tree in VIRTUAL_TREES {
            if under(guest, tree) {
                return Place::Virtual;
            }
        }
        for (index, bind) in self.binds.iter().enumerate() {
            if under(guest, &bind.guest) {
                return Place::Bind(index);
            }
        }
        Place::Root
    }

    /// Map a canonical guest path to the host path that backs it.
    pub fn to_host(&self, guest: &[u8]) -> Vec<u8> {
        match self.place(guest) {
            Place::Virtual => guest.to_vec(),
            Place::Bind(index) => {
                let bind = &self.binds[index];
                let mut out = bind.host.clone();
                out.extend_from_slice(&guest[bind.guest.len()..]);
                out
            }
            Place::Root => {
                let mut out = self.root.clone();
                if guest == b"/" && out.is_empty() {
                    out.push(b'/');
                } else if guest != b"/" {
                    out.extend_from_slice(guest);
                }
                out
            }
        }
    }

    /// Map a host path back to the guest path that names it, or `None` when the host path is
    /// outside the rootfs and every bind. The longest matching host prefix wins.
    pub fn to_guest(&self, host_path: &[u8]) -> Option<Vec<u8>> {
        let mut best: Option<(usize, Vec<u8>)> = None;
        let mut consider = |prefix: &[u8], guest: &[u8]| {
            let matched = if prefix.is_empty() {
                host_path.starts_with(b"/")
            } else {
                under(host_path, prefix)
            };
            if matched && best.as_ref().is_none_or(|(len, _)| prefix.len() > *len) {
                let rest = &host_path[prefix.len()..];
                let mut out = if guest == b"/" {
                    Vec::new()
                } else {
                    guest.to_vec()
                };
                out.extend_from_slice(rest);
                if out.is_empty() {
                    out.push(b'/');
                }
                best = Some((prefix.len(), out));
            }
        };
        for bind in &self.binds {
            consider(&bind.host, &bind.guest);
        }
        consider(&self.root, b"/");
        best.map(|(_, guest)| guest)
    }

    /// Resolve an absolute guest path to its canonical guest path.
    ///
    /// Every directory component is followed; the final component only with `follow_last`. A
    /// missing component ends the walk and the rest of the path is appended lexically, so the
    /// host call that follows reports ENOENT (or creates the entry). ELOOP is the only error.
    pub fn resolve(&self, path: &[u8], follow_last: bool) -> Result<Vec<u8>, i32> {
        let (parent, name) = split_last(path);
        if name.is_empty() || name == b"." || name == b".." {
            return self.walk(path, follow_last).map(|(out, _)| out);
        }
        let cached = self
            .cache
            .lock()
            .ok()
            .and_then(|cache| cache.get(parent).cloned());
        let parent_canon = match cached {
            Some(canon) => canon,
            None => {
                let (canon, complete) = self.walk(parent, true)?;
                if complete && let Ok(mut cache) = self.cache.lock() {
                    if cache.len() >= CACHE_LIMIT {
                        cache.clear();
                    }
                    cache.insert(parent.to_vec(), canon.clone());
                }
                canon
            }
        };
        let candidate = join(&parent_canon, name);
        if !follow_last {
            return Ok(candidate);
        }
        self.follow(candidate)
    }

    /// Follow the final component of a canonical guest path if it is a symlink in the rootfs.
    pub fn follow(&self, canonical: Vec<u8>) -> Result<Vec<u8>, i32> {
        if self.place(&canonical) != Place::Root || canonical == b"/" {
            return Ok(canonical);
        }
        match self.read_link(&canonical) {
            Some(_) => self.walk(&canonical, true).map(|(out, _)| out),
            None => Ok(canonical),
        }
    }

    /// Whether a canonical guest path names a symlink inside the rootfs.
    pub fn is_link(&self, canonical: &[u8]) -> bool {
        self.place(canonical) == Place::Root
            && canonical != b"/"
            && self.read_link(canonical).is_some()
    }

    /// Drop cached resolutions at or below `guest` (a rename, unlink or symlink touched it).
    pub fn invalidate(&self, guest: &[u8]) {
        if let Ok(mut cache) = self.cache.lock() {
            if cache.is_empty() {
                return;
            }
            cache.retain(|key, value| !under(key, guest) && !under(value, guest));
        }
    }

    /// Read a symlink inside the rootfs; `None` when the path is not a symlink.
    fn read_link(&self, canonical: &[u8]) -> Option<Vec<u8>> {
        let relative = &canonical[1..];
        let mut buf = [0u8; 4096];
        let n = host::readlinkat_bytes(self.root_fd, relative, &mut buf).ok()?;
        Some(buf[..n].to_vec())
    }

    /// The component walker. Returns the canonical path and whether every component existed.
    fn walk(&self, path: &[u8], follow_last: bool) -> Result<(Vec<u8>, bool), i32> {
        // Components still to visit, in reverse order so the next one is popped from the end.
        let mut pending: Vec<Vec<u8>> = components(path).rev().map(<[u8]>::to_vec).collect();
        let mut out: Vec<u8> = b"/".to_vec();
        let mut links = 0u32;
        while let Some(name) = pending.pop() {
            if name == b".." {
                pop_last(&mut out);
                continue;
            }
            let candidate = join(&out, &name);
            if self.place(&candidate) != Place::Root {
                // A bind or an emulated tree: the host kernel or the emulation resolves the rest.
                out = candidate;
                while let Some(rest) = pending.pop() {
                    if rest == b".." {
                        pop_last(&mut out);
                    } else {
                        out = join(&out, &rest);
                    }
                }
                return Ok((out, true));
            }
            if pending.is_empty() && !follow_last {
                return Ok((candidate, true));
            }
            let relative = &candidate[1..];
            let mut buf = [0u8; 4096];
            match host::readlinkat_bytes(self.root_fd, relative, &mut buf) {
                Ok(n) => {
                    links += 1;
                    if links > MAX_LINKS {
                        return Err(host::ELOOP);
                    }
                    let target = &buf[..n];
                    if target.starts_with(b"/") {
                        out = b"/".to_vec();
                    }
                    for part in components(target).rev() {
                        pending.push(part.to_vec());
                    }
                }
                Err(errno) if errno == host::EINVAL => out = candidate,
                Err(_) => {
                    // Missing (or unreadable): it cannot be a symlink; keep the rest lexically.
                    out = candidate;
                    while let Some(rest) = pending.pop() {
                        if rest == b".." {
                            pop_last(&mut out);
                        } else {
                            out = join(&out, &rest);
                        }
                    }
                    return Ok((out, false));
                }
            }
        }
        Ok((out, true))
    }
}

/// Move a descriptor to a high number so it never collides with a guest-visible one.
fn move_high(fd: i32) -> i32 {
    match host::fcntl_fd(fd, host::F_DUPFD_CLOEXEC, 900) {
        Ok(high) => {
            let _ = host::close_fd(fd);
            high
        }
        Err(_) => fd,
    }
}

/// Whether `path` is `prefix` or below it (component-wise).
fn under(path: &[u8], prefix: &[u8]) -> bool {
    if prefix == b"/" {
        return path.starts_with(b"/");
    }
    path.starts_with(prefix) && (path.len() == prefix.len() || path[prefix.len()] == b'/')
}

/// The non-empty, non-`.` components of a path.
fn components(path: &[u8]) -> impl DoubleEndedIterator<Item = &[u8]> {
    path.split(|&byte| byte == b'/')
        .filter(|part| !part.is_empty() && *part != b".")
}

/// Append one component to an absolute path.
fn join(base: &[u8], name: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(base.len() + name.len() + 1);
    out.extend_from_slice(base);
    if !out.ends_with(b"/") {
        out.push(b'/');
    }
    out.extend_from_slice(name);
    out
}

/// Remove the last component of an absolute path (`/` stays `/`).
fn pop_last(path: &mut Vec<u8>) {
    match path.iter().rposition(|&byte| byte == b'/') {
        Some(0) => path.truncate(1),
        Some(at) => path.truncate(at),
        None => *path = b"/".to_vec(),
    }
}

/// Split an absolute path into its parent and final component, ignoring trailing slashes.
fn split_last(path: &[u8]) -> (&[u8], &[u8]) {
    let mut end = path.len();
    while end > 1 && path[end - 1] == b'/' {
        end -= 1;
    }
    let trimmed = &path[..end];
    match trimmed.iter().rposition(|&byte| byte == b'/') {
        Some(0) => (b"/", &trimmed[1..]),
        Some(at) => (&trimmed[..at], &trimmed[at + 1..]),
        None => (b"/", trimmed),
    }
}

/// Lexically normalise an absolute guest path.
pub fn normalize(path: &[u8]) -> Vec<u8> {
    let mut out = b"/".to_vec();
    for part in components(path) {
        if part == b".." {
            pop_last(&mut out);
        } else {
            out = join(&out, part);
        }
    }
    out
}

/// Search `PATH` for a bare program name, inside the rootfs when one is given.
///
/// Returns the guest path of the first regular, executable match. A name with a slash is not
/// searched and is returned unchanged.
pub fn search_path(name: &str, path_var: &str, rootfs: Option<&Rootfs>) -> Option<String> {
    use std::os::unix::fs::PermissionsExt;
    if name.contains('/') {
        return Some(name.to_string());
    }
    for dir in path_var.split(':') {
        let dir = if dir.is_empty() { "." } else { dir };
        let guest = format!("{}/{name}", dir.trim_end_matches('/'));
        let host_path: PathBuf = match rootfs {
            Some(rootfs) if guest.starts_with('/') => {
                let Ok(canon) = rootfs.resolve(guest.as_bytes(), true) else {
                    continue;
                };
                PathBuf::from(OsStr::from_bytes(&rootfs.to_host(&canon)))
            }
            _ => PathBuf::from(&guest),
        };
        if let Ok(meta) = std::fs::metadata(&host_path)
            && meta.is_file()
            && meta.permissions().mode() & 0o111 != 0
        {
            return Some(guest);
        }
    }
    None
}

/// Whether an image is a 64-bit little-endian x86-64 ELF.
pub fn is_x86_64_elf(bytes: &[u8]) -> bool {
    bytes.len() >= 20
        && bytes.starts_with(b"\x7fELF")
        && bytes[4] == 2
        && bytes[5] == 1
        && u16::from_le_bytes([bytes[18], bytes[19]]) == 62
}

/// Replace this emulator process with a native host program (an x86-64 binary from a bind).
///
/// `fds` lists the guest descriptors that survive the exec as `(guest fd, host fd)`; each host
/// descriptor is installed at its guest number, so the native program sees the same standard
/// streams and pipes the guest had. The signal mask is cleared and every disposition reset,
/// because the emulator blocks and catches signals for its own purposes. Returns the errno only
/// when the exec itself fails.
pub fn exec_native(path: &Path, argv: &[String], env: &[String], fds: &[(i32, i32)]) -> i32 {
    use std::ffi::CString;
    unsafe extern "C" {
        fn execve(path: *const i8, argv: *const *const i8, envp: *const *const i8) -> i32;
        fn dup3(old: i32, new: i32, flags: i32) -> i32;
        fn sigprocmask(how: i32, set: *const [u64; 16], old: *mut [u64; 16]) -> i32;
        fn signal(signum: i32, handler: usize) -> usize;
        fn __errno_location() -> *mut i32;
    }
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return host::EINVAL;
    };
    let to_c = |items: &[String]| -> Option<Vec<CString>> {
        items
            .iter()
            .map(|item| CString::new(item.as_bytes()).ok())
            .collect()
    };
    let (Some(c_argv), Some(c_env)) = (to_c(argv), to_c(env)) else {
        return host::EINVAL;
    };
    let mut argv_ptrs: Vec<*const i8> = c_argv.iter().map(|arg| arg.as_ptr()).collect();
    argv_ptrs.push(std::ptr::null());
    let mut env_ptrs: Vec<*const i8> = c_env.iter().map(|var| var.as_ptr()).collect();
    env_ptrs.push(std::ptr::null());
    // Move every surviving host descriptor out of the way first, so installing one at its guest
    // number cannot clobber another that is still needed.
    let staged: Vec<(i32, i32)> = fds
        .iter()
        .filter_map(|&(guest, host_fd)| {
            host::fcntl_fd(host_fd, host::F_DUPFD_CLOEXEC, 1024)
                .ok()
                .map(|temp| (guest, temp))
        })
        .collect();
    for &(guest, temp) in &staged {
        // SAFETY: plain descriptor operations on descriptors this process owns.
        unsafe { dup3(temp, guest, 0) };
    }
    let empty = [0u64; 16];
    // SAFETY: sigprocmask reads a 128-byte glibc sigset_t; signal() with SIG_DFL (0) is always
    // valid for catchable signals and fails harmlessly for SIGKILL/SIGSTOP.
    unsafe {
        sigprocmask(2, &empty, std::ptr::null_mut());
        for signum in 1..32 {
            signal(signum, 0);
        }
        execve(c_path.as_ptr(), argv_ptrs.as_ptr(), env_ptrs.as_ptr());
        *__errno_location()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn temp_root(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "rox-rootfs-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        base
    }

    fn setup(tag: &str) -> (PathBuf, Rootfs, PathBuf) {
        let base = temp_root(tag);
        let root = base.join("root");
        let outside = base.join("outside");
        std::fs::create_dir_all(root.join("usr/bin")).unwrap();
        std::fs::create_dir_all(root.join("usr/lib")).unwrap();
        std::fs::create_dir_all(root.join("etc/alternatives")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("hostfile"), b"host").unwrap();
        std::fs::write(root.join("usr/bin/mawk"), b"mawk").unwrap();
        symlink("usr/bin", root.join("bin")).unwrap();
        symlink("usr/lib", root.join("lib")).unwrap();
        // Absolute links resolve inside the root, never on the host.
        symlink("/usr/bin/mawk", root.join("etc/alternatives/awk")).unwrap();
        symlink("/etc/alternatives/awk", root.join("usr/bin/awk")).unwrap();
        // `..` above the root stays at the root.
        symlink("../../../../../../etc", root.join("usr/lib/up")).unwrap();
        symlink("loop2", root.join("loop1")).unwrap();
        symlink("loop1", root.join("loop2")).unwrap();
        let binds = vec![Bind::new(&outside, b"/mnt/host")];
        let rootfs = Rootfs::new(&root, binds).unwrap();
        let canon_root = std::fs::canonicalize(&root).unwrap();
        (base, rootfs, canon_root)
    }

    #[test]
    fn absolute_and_relative_symlinks_resolve_inside_the_root() {
        let (base, rootfs, root) = setup("links");
        assert_eq!(rootfs.resolve(b"/bin/awk", true).unwrap(), b"/usr/bin/mawk");
        assert_eq!(rootfs.resolve(b"/bin/awk", false).unwrap(), b"/usr/bin/awk");
        assert_eq!(
            rootfs.resolve(b"/lib/up/alternatives", true).unwrap(),
            b"/etc/alternatives"
        );
        assert_eq!(
            rootfs.resolve(b"/../../bin/./mawk", true).unwrap(),
            b"/usr/bin/mawk"
        );
        assert_eq!(rootfs.resolve(b"/bin/../etc", true).unwrap(), b"/usr/etc");
        let host = rootfs.to_host(b"/usr/bin/mawk");
        assert_eq!(host, root.join("usr/bin/mawk").as_os_str().as_bytes());
        assert_eq!(rootfs.to_guest(&host).unwrap(), b"/usr/bin/mawk");
        assert_eq!(rootfs.to_guest(root.as_os_str().as_bytes()).unwrap(), b"/");
        assert_eq!(rootfs.resolve(b"/loop1", true), Err(host::ELOOP));
        assert_eq!(rootfs.resolve(b"/loop1", false).unwrap(), b"/loop1");
        // Missing components are kept lexically so the host call reports ENOENT.
        assert_eq!(
            rootfs.resolve(b"/bin/nope/x", true).unwrap(),
            b"/usr/bin/nope/x"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn binds_and_virtual_trees_stop_the_walk() {
        let (base, rootfs, _) = setup("binds");
        let outside = std::fs::canonicalize(base.join("outside")).unwrap();
        assert_eq!(
            rootfs.resolve(b"/mnt/host/hostfile", true).unwrap(),
            b"/mnt/host/hostfile"
        );
        assert_eq!(
            rootfs.to_host(b"/mnt/host/hostfile"),
            outside.join("hostfile").as_os_str().as_bytes()
        );
        assert_eq!(
            rootfs
                .to_guest(outside.join("hostfile").as_os_str().as_bytes())
                .unwrap(),
            b"/mnt/host/hostfile"
        );
        assert_eq!(rootfs.place(b"/proc/self/exe"), Place::Virtual);
        assert_eq!(rootfs.to_host(b"/proc/self/exe"), b"/proc/self/exe");
        assert_eq!(rootfs.place(b"/procfoo"), Place::Root);
        // A symlink into the bind crosses into it.
        symlink("/mnt/host", rootfs.root().join("hostlink")).unwrap();
        assert_eq!(
            rootfs.resolve(b"/hostlink/hostfile", true).unwrap(),
            b"/mnt/host/hostfile"
        );
        assert_eq!(rootfs.to_guest(b"/definitely/not/inside"), None);
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn the_cache_is_invalidated_by_changes() {
        let (base, rootfs, root) = setup("cache");
        std::fs::create_dir_all(root.join("data/dir")).unwrap();
        std::fs::create_dir_all(root.join("other")).unwrap();
        assert_eq!(
            rootfs.resolve(b"/data/dir/f", true).unwrap(),
            b"/data/dir/f"
        );
        // Replace the directory with a symlink behind the cache's back, then invalidate.
        std::fs::remove_dir(root.join("data/dir")).unwrap();
        symlink("/other", root.join("data/dir")).unwrap();
        rootfs.invalidate(b"/data/dir");
        assert_eq!(rootfs.resolve(b"/data/dir/f", true).unwrap(), b"/other/f");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn bind_specs_parse() {
        let bind = Bind::parse("/nonexistent-rox-host:/guest/dir/").unwrap();
        assert_eq!(bind.host, b"/nonexistent-rox-host");
        assert_eq!(bind.guest, b"/guest/dir");
        let same = Bind::parse("/nonexistent-rox-x").unwrap();
        assert_eq!(same.guest, b"/nonexistent-rox-x");
        assert!(Bind::parse("/a:relative").is_err());
        let encoded = encode_binds(&[bind.clone(), same.clone()]);
        assert_eq!(decode_binds(&encoded), vec![bind, same]);
    }

    #[test]
    fn path_search_looks_inside_the_root() {
        use std::os::unix::fs::PermissionsExt;
        let (base, rootfs, root) = setup("search");
        let mut perms = std::fs::metadata(root.join("usr/bin/mawk"))
            .unwrap()
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(root.join("usr/bin/mawk"), perms).unwrap();
        assert_eq!(
            search_path("awk", "/nope:/bin", Some(&rootfs)).as_deref(),
            Some("/bin/awk")
        );
        assert_eq!(search_path("missing", "/bin", Some(&rootfs)), None);
        assert_eq!(
            search_path("./x", "/bin", Some(&rootfs)).as_deref(),
            Some("./x")
        );
        let _ = std::fs::remove_dir_all(base);
    }
}
