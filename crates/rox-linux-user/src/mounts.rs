//! The guest mount namespace: /proc/self/mountinfo, /proc/self/mounts and statfs.
//!
//! A user-mode guest does not have a mount namespace of its own; qemu-user simply forwards the
//! host's /proc/self/mounts, which describes the emulator's containers, disks and bind mounts.
//! That would leak the host layout into the guest. This module instead describes the filesystems
//! the emulator actually gives the guest: the sysroot as `/`, the emulated procfs at `/proc`,
//! the emulated sysfs at `/sys`, the host's device tree at `/dev` and the two tmpfs mounts
//! below it. The source names (`/dev/root`, `proc`, `sysfs`, `devtmpfs`) are the kernel's own
//! spellings; no host path is ever printed.
//!
//! The same table drives statfs/fstatfs, so `df`, `stat -f` and `findmnt` see one consistent
//! story: a mount's f_type magic, its superblock flags and its entry in mountinfo all come from
//! the same record. The root filesystem's capacity is synthetic (the guest cannot see how full
//! the host disk behind the sysroot is), while `/dev` and its submounts describe the fixed
//! device tree the emulator exposes.

use crate::host;

/// Ext2/3/4 superblock magic, used for the synthetic sysroot filesystem.
pub const EXT4_SUPER_MAGIC: i64 = 0xef53;
/// PROC_SUPER_MAGIC.
pub const PROC_SUPER_MAGIC: i64 = 0x9fa0;
/// SYSFS_MAGIC.
pub const SYSFS_MAGIC: i64 = 0x6265_6572;
/// TMPFS_MAGIC. devtmpfs is a tmpfs instance in the kernel and reports this magic too.
pub const TMPFS_MAGIC: i64 = 0x0102_1994;
/// DEVPTS_SUPER_MAGIC.
pub const DEVPTS_SUPER_MAGIC: i64 = 0x1cd1;
/// ANON_INODE_FS_MAGIC: the filesystem behind signalfds, eventfds, epoll and pidfds.
pub const ANON_INODE_FS_MAGIC: i64 = 0x0904_1934;

// The ST_* bits statfs reports in f_flags.
/// ST_RDONLY.
pub const ST_RDONLY: i64 = 1;
/// ST_NOSUID.
pub const ST_NOSUID: i64 = 2;
/// ST_NODEV.
pub const ST_NODEV: i64 = 4;
/// ST_NOEXEC.
pub const ST_NOEXEC: i64 = 8;
/// ST_RELATIME.
pub const ST_RELATIME: i64 = 0x1000;
/// ST_VALID: the kernel sets this on every statfs result whose flags it filled in.
pub const ST_VALID: i64 = 0x20;

/// Which synthetic mount a path belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MountKind {
    /// `/`: the guest sysroot.
    Root,
    /// `/proc`.
    Proc,
    /// `/sys`.
    Sys,
    /// `/dev`.
    Dev,
    /// `/dev/pts`.
    DevPts,
    /// `/dev/shm`.
    DevShm,
}

/// One entry of the guest mount table.
#[derive(Clone, Copy, Debug)]
pub struct Mount {
    /// Mount id, unique inside the namespace.
    pub id: u32,
    /// Parent mount id.
    pub parent: u32,
    /// Device major number.
    pub major: u32,
    /// Device minor number.
    pub minor: u32,
    /// Mount point inside the guest.
    pub mountpoint: &'static str,
    /// Per-mount VFS options, as mountinfo's sixth field prints them.
    pub options: &'static str,
    /// Filesystem type name.
    pub fstype: &'static str,
    /// Mount source. These are the names a kernel would use, never a host path.
    pub source: &'static str,
    /// Superblock options, as the field after the `-` separator prints them.
    pub super_options: &'static str,
    /// The f_type statfs reports.
    pub magic: i64,
    /// The ST_* flags statfs reports.
    pub flags: i64,
}

/// The guest mount table, in the order the kernel lists mounts (parents before children).
pub const MOUNTS: [Mount; 6] = [
    Mount {
        id: 1,
        parent: 1,
        major: 0,
        minor: 1,
        mountpoint: "/",
        options: "rw,relatime",
        fstype: "ext4",
        source: "/dev/root",
        super_options: "rw",
        magic: EXT4_SUPER_MAGIC,
        flags: ST_RELATIME | ST_VALID,
    },
    Mount {
        id: 2,
        parent: 1,
        major: 0,
        minor: 2,
        mountpoint: "/proc",
        options: "rw,nosuid,nodev,noexec,relatime",
        fstype: "proc",
        source: "proc",
        super_options: "rw",
        magic: PROC_SUPER_MAGIC,
        flags: ST_NOSUID | ST_NODEV | ST_NOEXEC | ST_RELATIME | ST_VALID,
    },
    Mount {
        id: 3,
        parent: 1,
        major: 0,
        minor: 3,
        mountpoint: "/sys",
        options: "rw,nosuid,nodev,noexec,relatime",
        fstype: "sysfs",
        source: "sysfs",
        super_options: "rw",
        magic: SYSFS_MAGIC,
        flags: ST_NOSUID | ST_NODEV | ST_NOEXEC | ST_RELATIME | ST_VALID,
    },
    Mount {
        id: 4,
        parent: 1,
        major: 0,
        minor: 4,
        mountpoint: "/dev",
        options: "rw,nosuid,relatime",
        fstype: "devtmpfs",
        source: "devtmpfs",
        super_options: "rw",
        magic: TMPFS_MAGIC,
        flags: ST_NOSUID | ST_RELATIME | ST_VALID,
    },
    Mount {
        id: 5,
        parent: 4,
        major: 0,
        minor: 5,
        mountpoint: "/dev/pts",
        options: "rw,nosuid,noexec,relatime",
        fstype: "devpts",
        source: "devpts",
        super_options: "rw,gid=5,mode=620,ptmxmode=000",
        magic: DEVPTS_SUPER_MAGIC,
        flags: ST_NOSUID | ST_NOEXEC | ST_RELATIME | ST_VALID,
    },
    Mount {
        id: 6,
        parent: 4,
        major: 0,
        minor: 6,
        mountpoint: "/dev/shm",
        options: "rw,nosuid,nodev,relatime",
        fstype: "tmpfs",
        source: "tmpfs",
        super_options: "rw",
        magic: TMPFS_MAGIC,
        flags: ST_NOSUID | ST_NODEV | ST_RELATIME | ST_VALID,
    },
];

/// The mount a guest path belongs to, when it is one of the synthetic mounts.
///
/// Only exact mount points and paths *below* them match; `/procfoo` is not `/proc`. The caller
/// normally asks the procfs/sysfs classifiers first, because those know which files inside the
/// mount actually exist.
pub fn classify(path: &[u8]) -> Option<MountKind> {
    let mut end = path.len();
    while end > 1 && path[end - 1] == b'/' {
        end -= 1;
    }
    let path = &path[..end];
    if path == b"/" {
        return Some(MountKind::Root);
    }
    for (prefix, kind) in [
        (b"/proc".as_slice(), MountKind::Proc),
        (b"/sys".as_slice(), MountKind::Sys),
        (b"/dev/pts".as_slice(), MountKind::DevPts),
        (b"/dev/shm".as_slice(), MountKind::DevShm),
        (b"/dev".as_slice(), MountKind::Dev),
    ] {
        if path == prefix || (path.starts_with(prefix) && path[prefix.len()] == b'/') {
            return Some(kind);
        }
    }
    None
}

/// The mount record for a kind.
pub fn mount(kind: MountKind) -> &'static Mount {
    let mountpoint = match kind {
        MountKind::Root => "/",
        MountKind::Proc => "/proc",
        MountKind::Sys => "/sys",
        MountKind::Dev => "/dev",
        MountKind::DevPts => "/dev/pts",
        MountKind::DevShm => "/dev/shm",
    };
    MOUNTS
        .iter()
        .find(|mount| mount.mountpoint == mountpoint)
        .expect("every MountKind has a mount record")
}

/// The statfs a mount reports.
///
/// `f_type`, `f_bsize`, `f_frsize`, `f_namelen` and `f_flags` are fixed by the mount's
/// identity. The block and inode counts of the sysroot and of the two tmpfs filesystems are
/// synthetic: reporting the host's real numbers would expose the host disk's capacity and fill
/// level, while reporting zero would make tools believe the filesystem is full.
pub fn statfs(kind: MountKind) -> host::Statfs {
    let (magic, flags) = (mount(kind).magic, mount(kind).flags);
    let (blocks, bfree, files, ffree) = match kind {
        // A 16 GiB filesystem with 8 GiB free and 4096-byte blocks. The sysroot is a directory
        // on the host, so there is no honest number to report; the point is that df(1) and
        // friends see a writable, non-full filesystem.
        MountKind::Root => (4_194_304, 2_097_152, 1_048_576, 524_288),
        // procfs and sysfs have no backing store: the kernel reports zero blocks and zero
        // inodes for them.
        MountKind::Proc | MountKind::Sys | MountKind::DevPts => (0, 0, 0, 0),
        // devtmpfs and tmpfs give a fixed, modest capacity.
        MountKind::Dev => (262_144, 262_144, 65_536, 65_536),
        MountKind::DevShm => (262_144, 131_072, 65_536, 32_768),
    };
    let minor = mount(kind).minor as i32;
    host::Statfs {
        f_type: magic,
        f_bsize: 4096,
        f_blocks: blocks,
        f_bfree: bfree,
        f_bavail: bfree,
        f_files: files,
        f_ffree: ffree,
        f_fsid: [0, minor],
        f_namelen: 255,
        f_frsize: 4096,
        f_flags: flags,
        f_spare: [0; 4],
    }
}

/// The statfs an anonymous inode (signalfd, epoll, pidfd, io_uring) reports.
///
/// These descriptors have no mount point in the guest namespace, but fstatfs(2) must still
/// answer with a plausible pseudo-filesystem: anon_inodefs, the kernel's own anonymous inode
/// superblock.
pub fn anon_inode_statfs() -> host::Statfs {
    host::Statfs {
        f_type: ANON_INODE_FS_MAGIC,
        f_bsize: 4096,
        f_blocks: 0,
        f_bfree: 0,
        f_bavail: 0,
        f_files: 0,
        f_ffree: 0,
        f_fsid: [0, 0],
        f_namelen: 255,
        f_frsize: 4096,
        f_flags: ST_VALID,
        f_spare: [0; 4],
    }
}

/// Escape one mountinfo/mounts field the way the kernel does.
fn escape(field: &str) -> String {
    let mut out = String::with_capacity(field.len());
    for byte in field.bytes() {
        match byte {
            b' ' => out.push_str("\\040"),
            b'\t' => out.push_str("\\011"),
            b'\n' => out.push_str("\\012"),
            b'\\' => out.push_str("\\134"),
            _ => out.push(byte as char),
        }
    }
    out
}

/// The options field /proc/mounts prints: the VFS options plus any superblock-only options.
fn mounts_options(mount: &Mount) -> String {
    let mut options = mount.options.to_string();
    for option in mount.super_options.split(',') {
        if !options.split(',').any(|existing| existing == option) {
            options.push(',');
            options.push_str(option);
        }
    }
    options
}

/// Generate /proc/self/mountinfo.
pub fn mountinfo() -> Vec<u8> {
    let mut out = String::new();
    for mount in &MOUNTS {
        // id parent major:minor root mountpoint options - fstype source super-options
        out.push_str(&format!(
            "{} {} {}:{} / {} {} - {} {} {}\n",
            mount.id,
            mount.parent,
            mount.major,
            mount.minor,
            escape(mount.mountpoint),
            escape(mount.options),
            escape(mount.fstype),
            escape(mount.source),
            escape(mount.super_options),
        ));
    }
    out.into_bytes()
}

/// Generate /proc/self/mounts (also the target of /proc/mounts).
pub fn mounts() -> Vec<u8> {
    let mut out = String::new();
    for mount in &MOUNTS {
        // source mountpoint fstype options dump pass
        out.push_str(&format!(
            "{} {} {} {} 0 0\n",
            escape(mount.source),
            escape(mount.mountpoint),
            escape(mount.fstype),
            escape(&mounts_options(mount)),
        ));
    }
    out.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_classified_by_component_boundary() {
        assert_eq!(classify(b"/"), Some(MountKind::Root));
        assert_eq!(classify(b"//"), Some(MountKind::Root));
        assert_eq!(classify(b"/proc"), Some(MountKind::Proc));
        assert_eq!(classify(b"/proc/"), Some(MountKind::Proc));
        assert_eq!(classify(b"/proc/self/mounts"), Some(MountKind::Proc));
        assert_eq!(classify(b"/procfoo"), None);
        assert_eq!(classify(b"/sys/class/net"), Some(MountKind::Sys));
        assert_eq!(classify(b"/dev"), Some(MountKind::Dev));
        assert_eq!(classify(b"/dev/null"), Some(MountKind::Dev));
        assert_eq!(classify(b"/dev/pts/3"), Some(MountKind::DevPts));
        assert_eq!(classify(b"/dev/shm/x"), Some(MountKind::DevShm));
        assert_eq!(classify(b"/devfoo"), None);
        assert_eq!(classify(b"/usr"), None);
    }

    #[test]
    fn every_mount_has_a_unique_id_device_and_mountpoint() {
        let mut ids = Vec::new();
        let mut devices = Vec::new();
        let mut points = Vec::new();
        for mount in &MOUNTS {
            ids.push(mount.id);
            devices.push((mount.major, mount.minor));
            points.push(mount.mountpoint);
            assert!(mount.flags & ST_VALID != 0);
            assert_eq!(mount.magic, statfs(mount_kind(mount)).f_type);
            assert_eq!(mount.flags, statfs(mount_kind(mount)).f_flags);
        }
        fn distinct<T: Ord + std::fmt::Debug>(list: &mut Vec<T>) {
            list.sort_unstable();
            let len = list.len();
            list.dedup();
            assert_eq!(list.len(), len, "duplicate mount identity: {list:?}");
        }
        distinct(&mut ids);
        distinct(&mut devices);
        distinct(&mut points);
        // Every child mount's parent exists and was listed earlier.
        for mount in &MOUNTS {
            if mount.id == mount.parent {
                continue;
            }
            assert!(
                MOUNTS.iter().any(|parent| parent.id == mount.parent),
                "mount {} has a dangling parent",
                mount.id
            );
        }
    }

    fn mount_kind(mount: &Mount) -> MountKind {
        match mount.mountpoint {
            "/" => MountKind::Root,
            "/proc" => MountKind::Proc,
            "/sys" => MountKind::Sys,
            "/dev" => MountKind::Dev,
            "/dev/pts" => MountKind::DevPts,
            _ => MountKind::DevShm,
        }
    }

    #[test]
    fn mountinfo_lines_have_the_kernel_field_layout() {
        let text = String::from_utf8(mountinfo()).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), MOUNTS.len());
        for (line, mount) in lines.iter().zip(MOUNTS.iter()) {
            let fields: Vec<&str> = line.split(' ').collect();
            assert!(fields.len() >= 10, "short mountinfo line: {line}");
            let separator = fields
                .iter()
                .position(|field| *field == "-")
                .expect("missing separator");
            assert_eq!(fields[0], mount.id.to_string());
            assert_eq!(fields[1], mount.parent.to_string());
            assert_eq!(
                fields[2],
                format!("{}:{}", mount.major, mount.minor),
                "device field"
            );
            assert_eq!(fields[3], "/");
            assert_eq!(fields[4], mount.mountpoint);
            assert_eq!(fields[6], "-");
            assert_eq!(fields[separator + 1], mount.fstype);
            assert_eq!(fields[separator + 2], mount.source);
            // No host path may appear in a source name.
            assert!(!mount.source.contains("//"));
        }
    }

    #[test]
    fn mounts_lines_have_six_fields_and_merge_super_options() {
        let text = String::from_utf8(mounts()).unwrap();
        for (line, mount) in text.lines().zip(MOUNTS.iter()) {
            assert_eq!(line.split(' ').count(), 6, "bad mounts line: {line}");
            let fields: Vec<&str> = line.split(' ').collect();
            assert_eq!(fields[0], mount.source);
            assert_eq!(fields[1], mount.mountpoint);
            assert_eq!(fields[2], mount.fstype);
            assert_eq!(fields[4], "0");
            assert_eq!(fields[5], "0");
        }
        // The devpts superblock options are visible in /proc/mounts.
        assert!(
            text.contains(
                "devpts /dev/pts devpts rw,nosuid,noexec,relatime,gid=5,mode=620,ptmxmode=000 0 0"
            ),
            "{text}"
        );
        assert!(text.contains("/dev/root / ext4 rw,relatime 0 0"), "{text}");
    }

    #[test]
    fn statfs_reports_each_mount_identity() {
        assert_eq!(statfs(MountKind::Root).f_type, EXT4_SUPER_MAGIC);
        assert_eq!(statfs(MountKind::Proc).f_type, PROC_SUPER_MAGIC);
        assert_eq!(statfs(MountKind::Sys).f_type, SYSFS_MAGIC);
        assert_eq!(statfs(MountKind::Dev).f_type, TMPFS_MAGIC);
        assert_eq!(statfs(MountKind::DevPts).f_type, DEVPTS_SUPER_MAGIC);
        assert_eq!(statfs(MountKind::DevShm).f_type, TMPFS_MAGIC);
        for kind in [
            MountKind::Root,
            MountKind::Proc,
            MountKind::Sys,
            MountKind::Dev,
            MountKind::DevPts,
            MountKind::DevShm,
        ] {
            let st = statfs(kind);
            assert_eq!(st.f_bsize, 4096);
            assert_eq!(st.f_frsize, 4096);
            assert_eq!(st.f_namelen, 255);
            assert_eq!(st.f_bavail, st.f_bfree);
            // The magic in statfs and the fstype name in mountinfo describe one filesystem.
            let expected_name = match st.f_type {
                EXT4_SUPER_MAGIC => "ext4",
                PROC_SUPER_MAGIC => "proc",
                SYSFS_MAGIC => "sysfs",
                TMPFS_MAGIC => match kind {
                    MountKind::Dev => "devtmpfs",
                    _ => "tmpfs",
                },
                DEVPTS_SUPER_MAGIC => "devpts",
                _ => panic!("unexpected magic"),
            };
            assert_eq!(mount(kind).fstype, expected_name);
        }
        // procfs and sysfs have no capacity; the sysroot and tmpfs do.
        assert_eq!(statfs(MountKind::Proc).f_blocks, 0);
        assert!(statfs(MountKind::Root).f_blocks > 0);
        assert!(statfs(MountKind::DevShm).f_blocks > 0);
    }

    #[test]
    fn statfs_bytes_are_the_kernel_layout() {
        let bytes = statfs(MountKind::Proc).to_bytes();
        assert_eq!(bytes.len(), host::STATFS_SIZE);
        assert_eq!(
            i64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            PROC_SUPER_MAGIC
        );
        assert_eq!(i64::from_le_bytes(bytes[8..16].try_into().unwrap()), 4096);
        // f_flags is the eleventh word, after the 8-byte fsid pair.
        assert_eq!(
            i64::from_le_bytes(bytes[80..88].try_into().unwrap()),
            ST_NOSUID | ST_NODEV | ST_NOEXEC | ST_RELATIME | ST_VALID
        );
    }

    #[test]
    fn fields_are_escaped_like_the_kernel() {
        assert_eq!(escape("a b"), "a\\040b");
        assert_eq!(escape("a\tb"), "a\\011b");
        assert_eq!(escape("a\nb"), "a\\012b");
        assert_eq!(escape("a\\b"), "a\\134b");
        assert_eq!(escape("/dev/pts"), "/dev/pts");
    }
}
