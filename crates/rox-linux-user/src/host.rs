//! Thin wrapper over the host libc entry points used by the Linux user-mode layer.
//!
//! rox does not link the `libc` crate: the standard library already links the C runtime, so the
//! handful of symbols needed here are declared directly. All guest-visible calls go through this
//! module so that the rest of the crate never sees `unsafe`.

#![allow(dead_code)]

use core::ffi::{c_char, c_int, c_long, c_uint, c_void};
use std::os::fd::{FromRawFd, OwnedFd};

pub type CInt = c_int;
pub type UInt = c_uint;
pub type CLong = c_long;
pub type Size = usize;
pub type SSize = isize;
pub type Off = i64;
pub type Mode = u32;
pub type RawFd = c_int;

pub const AT_FDCWD: CInt = -100;
pub const AT_SYMLINK_NOFOLLOW: CInt = 0x100;
pub const AT_EMPTY_PATH: CInt = 0x1000;
pub const AT_EACCESS: CInt = 0x200;
/// AT_SYMLINK_FOLLOW: linkat follows a symbolic link in oldpath.
pub const AT_SYMLINK_FOLLOW: CInt = 0x400;
pub const AT_REMOVEDIR: CInt = 0x200;
pub const STATX_BASIC_STATS: UInt = 0x7ff;

/// Linux sigset_t on 64-bit glibc: 1024 bits, 128 bytes.
#[repr(C)]
struct SigSet {
    bits: [u64; 16],
}

const SIGPIPE: CInt = 13;
const SIG_BLOCK: CInt = 0;

unsafe extern "C" {
    fn pthread_sigmask(how: CInt, set: *const SigSet, old: *mut SigSet) -> CInt;
    fn sigemptyset(set: *mut SigSet) -> CInt;
    fn sigaddset(set: *mut SigSet, signo: CInt) -> CInt;
}

/// Block `SIGPIPE` on the calling host thread, once per process.
///
/// Guest `write(2)` to a pipe with no readers must report `EPIPE` and raise the *guest's*
/// SIGPIPE, not kill the emulator. Blocking the host signal turns the offending host write into
/// the `EPIPE` return the syscall layer needs. The signal is never unblocked, so the pending
/// bit stays set (a standard signal coalesces and has no further effect).
pub fn block_host_sigpipe() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let mut set = SigSet { bits: [0u64; 16] };
        // SAFETY: set is a valid sigset_t-sized value; the calls only initialise it and ask the
        // kernel to update the calling thread's mask. A failure leaves the default disposition,
        // which is still safe: the guest write path only runs inside a Machine, and a host
        // SIGPIPE would then terminate the process exactly as a kernel would before this
        // emulation existed.
        unsafe {
            sigemptyset(&mut set);
            sigaddset(&mut set, SIGPIPE);
            let _ = pthread_sigmask(SIG_BLOCK, &set, core::ptr::null_mut());
        }
    });
}

pub const EPERM: CInt = 1;
pub const ENOENT: CInt = 2;
pub const E2BIG: CInt = 7;
pub const ENOEXEC: CInt = 8;
pub const ESRCH: CInt = 3;
pub const EINTR: CInt = 4;
pub const EIO: CInt = 5;
pub const EBADF: CInt = 9;
pub const ECHILD: CInt = 10;
pub const EAGAIN: CInt = 11;
pub const ENOMEM: CInt = 12;
pub const EDEADLK: CInt = 35;
pub const ETIME: CInt = 62;
pub const ECANCELED: CInt = 125;
pub const EOWNERDEAD: CInt = 130;
pub const ENOTRECOVERABLE: CInt = 131;
pub const EACCES: CInt = 13;
pub const EFAULT: CInt = 14;
pub const EALREADY: CInt = 114;
pub const EINPROGRESS: CInt = 115;
pub const EISCONN: CInt = 106;
pub const EBUSY: CInt = 16;
pub const EEXIST: CInt = 17;
pub const ENXIO: CInt = 6;
pub const ENODEV: CInt = 19;
pub const ENOTDIR: CInt = 20;
pub const EISDIR: CInt = 21;
pub const EINVAL: CInt = 22;
pub const EMFILE: CInt = 24;
pub const ENOSPC: CInt = 28;
pub const ESPIPE: CInt = 29;
pub const EROFS: CInt = 30;
pub const EPIPE: CInt = 32;
pub const ERANGE: CInt = 34;
pub const ENAMETOOLONG: CInt = 36;
pub const ENOSYS: CInt = 38;
pub const ELOOP: CInt = 40;
pub const EOVERFLOW: CInt = 75;
pub const ENOTSUP: CInt = 95;
pub const ENOTSOCK: CInt = 88;
pub const ENOTTY: CInt = 25;
pub const ETIMEDOUT: CInt = 110;

/// Guest aarch64 `O_*` bits that differ from x86-64 Linux.
pub const ARM_O_DIRECTORY: CInt = 0o40000;
pub const ARM_O_NOFOLLOW: CInt = 0o100000;
pub const ARM_O_DIRECT: CInt = 0o200000;
pub const ARM_O_LARGEFILE: CInt = 0o400000;

/// Host x86-64 `O_*` bits.
pub const HOST_O_DIRECTORY: CInt = 0o200000;
pub const HOST_O_NOFOLLOW: CInt = 0o400000;
pub const HOST_O_DIRECT: CInt = 0o40000;
pub const HOST_O_LARGEFILE: CInt = 0o100000;

/// Flags that are the same on both architectures and must be preserved.
pub const O_ACCMODE: CInt = 0o3;
pub const O_RDONLY: CInt = 0o0;
pub const O_WRONLY: CInt = 0o1;
pub const O_RDWR: CInt = 0o2;
pub const O_CREAT: CInt = 0o100;
pub const O_EXCL: CInt = 0o200;
pub const O_TRUNC: CInt = 0o1000;
pub const O_APPEND: CInt = 0o2000;
pub const O_NONBLOCK: CInt = 0o4000;
pub const O_DSYNC: CInt = 0o10000;
pub const O_SYNC: CInt = 0o4010000;
pub const O_NOATIME: CInt = 0o1000000;
pub const O_CLOEXEC: CInt = 0o2000000;
pub const O_PATH: CInt = 0o10000000;

/// Socket address families shared by aarch64 and x86-64 Linux.
pub const AF_UNIX: CInt = 1;
pub const AF_INET: CInt = 2;
pub const AF_INET6: CInt = 10;
/// Socket types and the Linux `SOCK_*` creation flags (which reuse the `O_*` values).
pub const SOCK_STREAM: CInt = 1;
pub const SOCK_DGRAM: CInt = 2;
pub const SOCK_RAW: CInt = 3;
pub const SOCK_SEQPACKET: CInt = 5;
pub const SOCK_NONBLOCK: CInt = O_NONBLOCK;
pub const SOCK_CLOEXEC: CInt = O_CLOEXEC;
/// Socket option levels and the options the dispatcher lets through to the host.
pub const SOL_SOCKET: CInt = 1;
pub const SOL_IP: CInt = 0;
pub const SO_REUSEADDR: CInt = 2;
pub const SO_ERROR: CInt = 4;
pub const SO_BROADCAST: CInt = 6;
pub const SO_SNDBUF: CInt = 7;
pub const SO_RCVBUF: CInt = 8;
pub const SO_KEEPALIVE: CInt = 9;
pub const SO_RCVTIMEO: CInt = 20;
pub const SO_SNDTIMEO: CInt = 21;
pub const SO_REUSEPORT: CInt = 15;
pub const SO_PASSCRED: CInt = 16;
pub const SO_PEERCRED: CInt = 17;
pub const SO_ACCEPTCONN: CInt = 30;
pub const SO_PROTOCOL: CInt = 38;
pub const SO_DOMAIN: CInt = 39;
pub const SO_TYPE: CInt = 3;
/// IPPROTO_TCP, the level for TCP_NODELAY.
pub const IPPROTO_TCP: CInt = 6;
/// TCP_NODELAY.
pub const TCP_NODELAY: CInt = 1;
/// MSG_CMSG_CLOEXEC: install descriptors received through SCM_RIGHTS close-on-exec.
pub const MSG_CMSG_CLOEXEC: CInt = 0x4000_0000;
/// MSG_CTRUNC: the control buffer was too small for the ancillary data.
pub const MSG_CTRUNC: CInt = 0x8;
/// MSG_TRUNC: the data buffer was too small for a datagram.
pub const MSG_TRUNC: CInt = 0x20;
/// MSG_NOSIGNAL: suppress SIGPIPE for this send.
pub const MSG_NOSIGNAL: CInt = 0x4000;
/// MSG_PEEK: leave the received data queued for the next receive.
pub const MSG_PEEK: CInt = 0x2;
/// MSG_DONTWAIT: a single call must not block even on a blocking descriptor.
pub const MSG_DONTWAIT: CInt = 0x40;
/// MSG_WAITALL: wait for the full request (or a short read at EOF/signal).
pub const MSG_WAITALL: CInt = 0x100;
/// MSG_EOR: end of the current record.
pub const MSG_EOR: CInt = 0x80;
/// MSG_ERRQUEUE: read the socket error queue instead of the data queue.
pub const MSG_ERRQUEUE: CInt = 0x2000;
/// MSG_MORE: more data follows, so a sender may delay the packet.
pub const MSG_MORE: CInt = 0x8000;
/// MSG_OOB: send or receive out-of-band data.
pub const MSG_OOB: CInt = 0x1;
/// `shutdown(2)` how values.
pub const SHUT_RD: CInt = 0;
pub const SHUT_WR: CInt = 1;
pub const SHUT_RDWR: CInt = 2;
/// Largest socket address the kernel accepts through the syscall interface.
pub const SOCKADDR_MAX: usize = 128;

/// SPLICE_F_MOVE: try to move pages instead of copying them.
pub const SPLICE_F_MOVE: UInt = 1;
/// SPLICE_F_NONBLOCK: do not block on an empty source or a full destination pipe.
pub const SPLICE_F_NONBLOCK: UInt = 2;
/// SPLICE_F_MORE: more data will follow.
pub const SPLICE_F_MORE: UInt = 4;
/// SPLICE_F_GIFT: pages handed to vmsplice are gifted to the kernel.
pub const SPLICE_F_GIFT: UInt = 8;

/// The file-type field of a guest-visible `st_mode`.
pub const S_IFMT: u16 = 0o170_000;
/// FIFO (pipe) file type in `st_mode`.
pub const S_IFIFO: u16 = 0o010_000;
/// Regular-file type in `st_mode`.
pub const S_IFREG: u16 = 0o100_000;

/// Translate guest aarch64 `openat(2)` flags to host flags.
pub fn open_flags_to_host(flags: CInt) -> CInt {
    let mut out = flags & !(ARM_O_DIRECTORY | ARM_O_NOFOLLOW | ARM_O_DIRECT | ARM_O_LARGEFILE);
    if flags & ARM_O_DIRECTORY != 0 {
        out |= HOST_O_DIRECTORY;
    }
    if flags & ARM_O_NOFOLLOW != 0 {
        out |= HOST_O_NOFOLLOW;
    }
    if flags & ARM_O_DIRECT != 0 {
        out |= HOST_O_DIRECT;
    }
    if flags & ARM_O_LARGEFILE != 0 {
        out |= HOST_O_LARGEFILE;
    }
    out
}

/// Translate host `open(2)` flags back to guest aarch64 flags.
pub fn open_flags_to_guest(flags: CInt) -> CInt {
    let mut out = flags & !(HOST_O_DIRECTORY | HOST_O_NOFOLLOW | HOST_O_DIRECT | HOST_O_LARGEFILE);
    if flags & HOST_O_DIRECTORY != 0 {
        out |= ARM_O_DIRECTORY;
    }
    if flags & HOST_O_NOFOLLOW != 0 {
        out |= ARM_O_NOFOLLOW;
    }
    if flags & HOST_O_DIRECT != 0 {
        out |= ARM_O_DIRECT;
    }
    if flags & HOST_O_LARGEFILE != 0 {
        out |= ARM_O_LARGEFILE;
    }
    out
}

pub const F_DUPFD: CInt = 0;
pub const F_GETFD: CInt = 1;
pub const F_SETFD: CInt = 2;
pub const F_GETLK: CInt = 5;
pub const F_SETLK: CInt = 6;
pub const F_SETLKW: CInt = 7;
pub const F_GETFL: CInt = 3;
pub const F_SETFL: CInt = 4;
pub const F_DUPFD_CLOEXEC: CInt = 1030;
/// Signal-driven I/O ownership (same numbers on arm64 and x86-64).
pub const F_SETOWN: CInt = 8;
pub const F_GETOWN: CInt = 9;
pub const F_SETSIG: CInt = 10;
pub const F_GETSIG: CInt = 11;
pub const F_SETOWN_EX: CInt = 15;
pub const F_GETOWN_EX: CInt = 16;
/// Pipe buffer size.
pub const F_SETPIPE_SZ: CInt = 1031;
pub const F_GETPIPE_SZ: CInt = 1032;
/// O_ASYNC (FASYNC): 0o20000 on both arm64 and x86-64.
pub const O_ASYNC: CInt = 0o20000;
pub const FD_CLOEXEC: CInt = 1;

pub const SEEK_SET: CInt = 0;
pub const SEEK_CUR: CInt = 1;
pub const SEEK_END: CInt = 2;

/// `msync(2)` flags. Linux requires `MS_SYNC` and `MS_ASYNC` to be mutually exclusive and
/// accepts `MS_INVALIDATE` on its own or alongside either one.
pub const MS_ASYNC: CInt = 1;
/// Discard other cached copies of the mapped file so they are re-read.
pub const MS_INVALIDATE: CInt = 2;
/// Write the dirty pages back to the file before returning.
pub const MS_SYNC: CInt = 4;

pub const MAP_SHARED: CInt = 0x01;
pub const MAP_PRIVATE: CInt = 0x02;
pub const MAP_FIXED: CInt = 0x10;
pub const MAP_ANONYMOUS: CInt = 0x20;
/// MAP_LOCKED: lock the mapped pages in memory (mlock the range at map time).
pub const MAP_LOCKED: CInt = 0x2000;
pub const MAP_NORESERVE: CInt = 0x4000;
pub const MAP_STACK: CInt = 0x20000;
pub const MAP_FIXED_NOREPLACE: CInt = 0x100000;

pub const PROT_READ: CInt = 1;
pub const PROT_WRITE: CInt = 2;
pub const PROT_EXEC: CInt = 4;
pub const PROT_BTI: CInt = 0x10;
pub const PROT_MTE: CInt = 0x20;
/// Stack-growth protection bits; a mprotect call may carry them but not both at once.
pub const PROT_GROWSDOWN: CInt = 0x0100_0000;
pub const PROT_GROWSUP: CInt = 0x0200_0000;

/// `madvise(2)` advice values shared by every architecture.
pub const MADV_NORMAL: CInt = 0;
pub const MADV_RANDOM: CInt = 1;
pub const MADV_SEQUENTIAL: CInt = 2;
pub const MADV_WILLNEED: CInt = 3;
pub const MADV_DONTNEED: CInt = 4;
pub const MADV_FREE: CInt = 8;
pub const MADV_REMOVE: CInt = 9;
pub const MADV_DONTFORK: CInt = 10;
pub const MADV_DOFORK: CInt = 11;
pub const MADV_HUGEPAGE: CInt = 14;
pub const MADV_NOHUGEPAGE: CInt = 15;
pub const MADV_WIPEONFORK: CInt = 18;
pub const MADV_COLD: CInt = 20;
pub const MADV_PAGEOUT: CInt = 21;
pub const MADV_POPULATE_READ: CInt = 22;
pub const MADV_POPULATE_WRITE: CInt = 23;
pub const MADV_DONTNEED_LOCKED: CInt = 24;
pub const MADV_COLLAPSE: CInt = 25;
pub const MADV_HWPOISON: CInt = 100;
pub const MADV_SOFT_OFFLINE: CInt = 101;

pub const GRND_NONBLOCK: UInt = 0x1;
pub const GRND_RANDOM: UInt = 0x2;
pub const GRND_INSECURE: UInt = 0x4;

pub const CLOCK_REALTIME: CInt = 0;
pub const CLOCK_MONOTONIC: CInt = 1;

pub const ITIMER_REAL: CInt = 0;
pub const ITIMER_VIRTUAL: CInt = 1;
pub const ITIMER_PROF: CInt = 2;

pub const FUTEX_WAIT: CInt = 0;
pub const FUTEX_WAKE: CInt = 1;
pub const FUTEX_REQUEUE: CInt = 3;
pub const FUTEX_CMP_REQUEUE: CInt = 4;
pub const FUTEX_WAKE_OP: CInt = 5;
pub const FUTEX_LOCK_PI: CInt = 6;
pub const FUTEX_UNLOCK_PI: CInt = 7;
pub const FUTEX_TRYLOCK_PI: CInt = 8;
pub const FUTEX_WAIT_BITSET: CInt = 9;
pub const FUTEX_WAKE_BITSET: CInt = 10;
pub const FUTEX_WAIT_REQUEUE_PI: CInt = 11;
pub const FUTEX_CMP_REQUEUE_PI: CInt = 12;
pub const FUTEX_LOCK_PI2: CInt = 13;
pub const FUTEX_PRIVATE_FLAG: CInt = 128;
pub const FUTEX_CLOCK_REALTIME: CInt = 256;
/// The futex op field, without `FUTEX_PRIVATE_FLAG`/`FUTEX_CLOCK_REALTIME`.
pub const FUTEX_CMD_MASK: CInt = 0x7f;
/// A `FUTEX_WAIT_BITSET`/`FUTEX_WAKE_BITSET` set that matches every waiter.
pub const FUTEX_BITSET_MATCH_ANY: u32 = 0xffff_ffff;
/// Futex word bit: a (non-PI) owner must not clear the word in user space because waiters
/// are queued, so the release has to go through the kernel.
pub const FUTEX_WAITERS: u32 = 0x8000_0000;
/// Futex word bit: the owner of a robust futex died without releasing it.
pub const FUTEX_OWNER_DIED: u32 = 0x4000_0000;
/// Futex word mask for the owner thread id.
pub const FUTEX_TID_MASK: u32 = 0x3fff_ffff;
/// `FUTEX_WAKE_OP` operation field: the second word is shifted by the argument first.
pub const FUTEX_OP_OPARG_SHIFT: u32 = 8;
pub const FUTEX_OP_SET: u32 = 0;
pub const FUTEX_OP_ADD: u32 = 1;
pub const FUTEX_OP_OR: u32 = 2;
pub const FUTEX_OP_ANDN: u32 = 3;
pub const FUTEX_OP_XOR: u32 = 4;
pub const FUTEX_OP_SHL: u32 = 5;
pub const FUTEX_OP_SHR: u32 = 6;
pub const FUTEX_OP_SAR: u32 = 7;
pub const FUTEX_OP_CMP_EQ: u32 = 0;
pub const FUTEX_OP_CMP_NE: u32 = 1;
pub const FUTEX_OP_CMP_LT: u32 = 2;
pub const FUTEX_OP_CMP_LE: u32 = 3;
pub const FUTEX_OP_CMP_GT: u32 = 4;
pub const FUTEX_OP_CMP_GE: u32 = 5;

pub const PR_SET_PDEATHSIG: CInt = 1;
pub const PR_GET_PDEATHSIG: CInt = 2;
pub const PR_GET_DUMPABLE: CInt = 3;
pub const PR_SET_DUMPABLE: CInt = 4;
pub const PR_GET_KEEPCAPS: CInt = 7;
pub const PR_SET_KEEPCAPS: CInt = 8;
pub const PR_CAPBSET_READ: CInt = 23;
pub const PR_GET_TIMERSLACK: CInt = 30;
pub const PR_SET_TIMERSLACK: CInt = 29;
pub const PR_SET_CHILD_SUBREAPER: CInt = 36;
pub const PR_GET_CHILD_SUBREAPER: CInt = 37;
pub const PR_SET_THP_DISABLE: CInt = 41;
pub const PR_GET_THP_DISABLE: CInt = 42;
pub const PR_CAP_AMBIENT: CInt = 47;
pub const PR_SET_NAME: CInt = 15;
pub const PR_GET_NAME: CInt = 16;
/// `PR_GET_SECCOMP`: report the current secure computing mode.
pub const PR_GET_SECCOMP: CInt = 21;
pub const PR_SET_SECCOMP: CInt = 22;
pub const PR_SET_NO_NEW_PRIVS: CInt = 38;
/// `PR_GET_NO_NEW_PRIVS`: report whether the no-new-privileges flag is set.
pub const PR_GET_NO_NEW_PRIVS: CInt = 39;
/// `PR_SVE_SET_VL`: set the thread's SVE vector length.
pub const PR_SVE_SET_VL: CInt = 50;
/// `PR_SVE_GET_VL`: read the thread's SVE vector length and inheritance flag.
pub const PR_SVE_GET_VL: CInt = 51;
/// `PR_SME_SET_VL`: set the thread's SME streaming vector length.
pub const PR_SME_SET_VL: CInt = 63;
/// `PR_SME_GET_VL`: read the thread's SME streaming vector length and inheritance flag.
pub const PR_SME_GET_VL: CInt = 64;
pub const PR_SET_TAGGED_ADDR_CTRL: CInt = 55;
pub const PR_GET_TAGGED_ADDR_CTRL: CInt = 56;

/// Bits of the `PR_SVE_SET_VL`/`PR_SVE_GET_VL` argument that carry the VL in bytes.
pub const PR_SVE_VL_LEN_MASK: u64 = 0xffff;
/// Bits of the `PR_SME_SET_VL`/`PR_SME_GET_VL` argument that carry the SVL in bytes.
///
/// The kernel reuses the SVE length field and flag bits for SME; only the prctl option
/// numbers differ.
pub const PR_SME_VL_LEN_MASK: u64 = 0xffff;
/// `PR_SVE_SET_VL`/`PR_SME_SET_VL` flag: preserve the configured VL across `execve`.
pub const PR_SVE_VL_INHERIT: u64 = 1 << 17;
/// `PR_SVE_SET_VL`/`PR_SME_SET_VL` flag: defer applying the configured VL until the next
/// `execve`.
pub const PR_SVE_SET_VL_ONEXEC: u64 = 1 << 18;

/// `HWCAP2_SME`: AT_HWCAP2 advertises FEAT_SME.
pub const HWCAP2_SME: u64 = 1 << 23;
/// `HWCAP2_FPMR`: AT_HWCAP2 advertises FEAT_FPMR.
pub const HWCAP2_FPMR: u64 = 1 << 48;

/// Linux `struct statx` (architecture independent, 256 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct StatxTimestamp {
    pub tv_sec: i64,
    pub tv_nsec: u32,
    pub reserved: i32,
}

/// Linux `struct statx`, identical on aarch64 and x86-64.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Statx {
    pub mask: u32,
    pub blksize: u32,
    pub attributes: u64,
    pub nlink: u32,
    pub uid: u32,
    pub gid: u32,
    pub mode: u16,
    pub spare0: u16,
    pub ino: u64,
    pub size: u64,
    pub blocks: u64,
    pub attributes_mask: u64,
    pub atime: StatxTimestamp,
    pub btime: StatxTimestamp,
    pub ctime: StatxTimestamp,
    pub mtime: StatxTimestamp,
    pub rdev_major: u32,
    pub rdev_minor: u32,
    pub dev_major: u32,
    pub dev_minor: u32,
    pub mnt_id: u64,
    pub dio_mem_align: u32,
    pub dio_offset_align: u32,
    pub spare3: [u64; 12],
}

impl Statx {
    /// Copy the raw `statx` layout into a byte array.
    pub fn to_bytes(self) -> [u8; 256] {
        debug_assert_eq!(core::mem::size_of::<Statx>(), 256);
        let mut out = [0u8; 256];
        // SAFETY: Statx is repr(C) and composed only of integers and nested repr(C) structs,
        // so every byte is initialized data; the array is exactly 256 bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(
                &self as *const Statx as *const u8,
                out.as_mut_ptr(),
                out.len(),
            );
        }
        out
    }
}

/// Linux `struct statfs`, identical on aarch64 and x86-64.
///
/// Every count is a 64-bit word and the fsid is two 32-bit words, so the layout is the same on
/// both architectures; a guest buffer can be filled with these bytes unmodified.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Statfs {
    pub f_type: i64,
    pub f_bsize: i64,
    pub f_blocks: u64,
    pub f_bfree: u64,
    pub f_bavail: u64,
    pub f_files: u64,
    pub f_ffree: u64,
    pub f_fsid: [i32; 2],
    pub f_namelen: i64,
    pub f_frsize: i64,
    pub f_flags: i64,
    pub f_spare: [i64; 4],
}

/// Size of `struct statfs` in guest memory.
pub const STATFS_SIZE: usize = 120;

impl Statfs {
    /// Copy the raw `statfs` layout into a byte array.
    pub fn to_bytes(self) -> [u8; STATFS_SIZE] {
        debug_assert_eq!(core::mem::size_of::<Statfs>(), STATFS_SIZE);
        let mut out = [0u8; STATFS_SIZE];
        // SAFETY: Statfs is repr(C) and composed only of integers, so every byte is initialized
        // data; the array is exactly the size of the structure.
        unsafe {
            core::ptr::copy_nonoverlapping(
                &self as *const Statfs as *const u8,
                out.as_mut_ptr(),
                out.len(),
            );
        }
        out
    }
}

/// Linux `struct timespec`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

/// `UTIME_NOW`: set this timestamp to the current time.
pub const UTIME_NOW: i64 = (1 << 30) - 1;
/// `UTIME_OMIT`: leave this timestamp unchanged.
pub const UTIME_OMIT: i64 = (1 << 30) - 2;

/// Linux `struct timeval`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Timeval {
    pub tv_sec: i64,
    pub tv_usec: i64,
}

/// Linux `struct iovec`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IoVec {
    pub base: *mut c_void,
    pub len: usize,
}

/// Linux `struct msghdr` on a 64-bit ABI, identical on aarch64 and x86-64.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MsgHdr {
    pub name: *mut c_void,
    pub namelen: UInt,
    pub iov: *mut IoVec,
    pub iovlen: usize,
    pub control: *mut c_void,
    pub controllen: usize,
    pub flags: CInt,
}

unsafe extern "C" {
    fn __errno_location() -> *mut CInt;

    fn openat(dirfd: CInt, path: *const c_char, flags: CInt, mode: Mode) -> CInt;
    fn close(fd: CInt) -> CInt;
    fn read(fd: CInt, buf: *mut c_void, count: Size) -> SSize;
    fn write(fd: CInt, buf: *const c_void, count: Size) -> SSize;
    fn pread(fd: CInt, buf: *mut c_void, count: Size, offset: Off) -> SSize;
    fn pwrite(fd: CInt, buf: *const c_void, count: Size, offset: Off) -> SSize;
    fn lseek(fd: CInt, offset: Off, whence: CInt) -> Off;
    fn ftruncate(fd: CInt, length: Off) -> CInt;
    fn fsync(fd: CInt) -> CInt;
    fn fdatasync(fd: CInt) -> CInt;
    fn fcntl(fd: CInt, cmd: CInt, arg: CLong) -> CInt;
    fn dup(fd: CInt) -> CInt;
    fn dup3(oldfd: CInt, newfd: CInt, flags: CInt) -> CInt;
    fn pipe2(fds: *mut CInt, flags: CInt) -> CInt;

    fn socket(domain: CInt, ty: CInt, protocol: CInt) -> CInt;
    fn socketpair(domain: CInt, ty: CInt, protocol: CInt, sv: *mut CInt) -> CInt;
    fn bind(fd: CInt, addr: *const c_void, len: UInt) -> CInt;
    fn listen(fd: CInt, backlog: CInt) -> CInt;
    fn accept4(fd: CInt, addr: *mut c_void, len: *mut UInt, flags: CInt) -> CInt;
    fn connect(fd: CInt, addr: *const c_void, len: UInt) -> CInt;
    fn getsockname(fd: CInt, addr: *mut c_void, len: *mut UInt) -> CInt;
    fn getpeername(fd: CInt, addr: *mut c_void, len: *mut UInt) -> CInt;
    fn setsockopt(fd: CInt, level: CInt, name: CInt, value: *const c_void, len: UInt) -> CInt;
    fn getsockopt(fd: CInt, level: CInt, name: CInt, value: *mut c_void, len: *mut UInt) -> CInt;
    fn shutdown(fd: CInt, how: CInt) -> CInt;
    fn sendto(
        fd: CInt,
        buf: *const c_void,
        len: Size,
        flags: CInt,
        addr: *const c_void,
        addrlen: UInt,
    ) -> SSize;
    fn recvfrom(
        fd: CInt,
        buf: *mut c_void,
        len: Size,
        flags: CInt,
        addr: *mut c_void,
        addrlen: *mut UInt,
    ) -> SSize;
    fn sendmsg(fd: CInt, msg: *const MsgHdr, flags: CInt) -> SSize;
    fn recvmsg(fd: CInt, msg: *mut MsgHdr, flags: CInt) -> SSize;

    fn statx(
        dirfd: CInt,
        pathname: *const c_char,
        flags: CInt,
        mask: UInt,
        buf: *mut Statx,
    ) -> CInt;

    fn statfs(pathname: *const c_char, buf: *mut Statfs) -> CInt;

    fn fchownat(
        dirfd: CInt,
        pathname: *const c_char,
        owner: UInt,
        group: UInt,
        flags: CInt,
    ) -> CInt;
    fn fchown(fd: CInt, owner: UInt, group: UInt) -> CInt;

    fn fstatfs(fd: CInt, buf: *mut Statfs) -> CInt;

    fn readlinkat(dirfd: CInt, pathname: *const c_char, buf: *mut c_char, bufsiz: Size) -> SSize;

    fn getpid() -> CInt;
    fn getppid() -> CInt;
    fn gettid() -> CInt;
    fn getuid() -> UInt;
    fn geteuid() -> UInt;
    fn getgid() -> UInt;
    fn getegid() -> UInt;

    fn clock_gettime(clockid: CInt, tp: *mut Timespec) -> CInt;
    fn gettimeofday(tv: *mut Timeval, tz: *mut c_void) -> CInt;
    fn clock_getres(clockid: CInt, tp: *mut Timespec) -> CInt;
    fn getrandom(buf: *mut c_void, buflen: Size, flags: UInt) -> SSize;
    fn utimensat(dirfd: CInt, pathname: *const c_char, times: *const Timespec, flags: CInt)
    -> CInt;
    fn futimens(fd: CInt, times: *const Timespec) -> CInt;

    fn prctl(option: CInt, ...) -> CInt;
}

/// Current host errno.
/// The host's `struct utsname`: six 65-byte NUL-terminated fields, the same layout as arm64.
pub fn uname_host() -> Result<[u8; 390], CInt> {
    unsafe extern "C" {
        fn uname(buf: *mut u8) -> CInt;
    }
    let mut buf = [0u8; 390];
    // SAFETY: buf is a writable 390-byte struct utsname for the duration of the call.
    check(unsafe { uname(buf.as_mut_ptr()) })?;
    Ok(buf)
}

/// The host process's supplementary group ids.
pub fn getgroups_host() -> Result<Vec<UInt>, CInt> {
    unsafe extern "C" {
        fn getgroups(size: CInt, list: *mut UInt) -> CInt;
    }
    // SAFETY: a zero size only returns the count and writes nothing.
    let count = check(unsafe { getgroups(0, core::ptr::null_mut()) })?;
    let mut groups = vec![0 as UInt; count as usize];
    // SAFETY: groups has room for `count` entries.
    let got = check(unsafe { getgroups(count, groups.as_mut_ptr()) })?;
    groups.truncate(got as usize);
    Ok(groups)
}

pub fn errno() -> CInt {
    // SAFETY: __errno_location returns a valid thread-local pointer for the whole thread.
    unsafe { *__errno_location() }
}

fn check(ret: CInt) -> Result<CInt, CInt> {
    if ret < 0 { Err(errno()) } else { Ok(ret) }
}

fn check_ssize(ret: SSize) -> Result<usize, CInt> {
    if ret < 0 {
        Err(errno())
    } else {
        Ok(ret as usize)
    }
}

/// `openat(2)` with a NUL-terminated path.
///
/// # Safety
///
/// `path` must point to a valid NUL-terminated C string.
pub unsafe fn openat_raw(
    dirfd: CInt,
    path: *const c_char,
    flags: CInt,
    mode: Mode,
) -> Result<CInt, CInt> {
    // SAFETY: the caller guarantees the path pointer; the remaining arguments are by value.
    unsafe { check(openat(dirfd, path, flags, mode)) }
}

/// `openat(2)` from a byte path.
pub fn openat_bytes(dirfd: CInt, path: &[u8], flags: CInt, mode: Mode) -> Result<CInt, CInt> {
    let mut buf: Vec<u8> = Vec::with_capacity(path.len() + 1);
    buf.extend_from_slice(path);
    buf.push(0);
    // SAFETY: buf is NUL terminated and lives for the call.
    unsafe { openat_raw(dirfd, buf.as_ptr() as *const c_char, flags, mode) }
}

pub fn close_fd(fd: CInt) -> Result<(), CInt> {
    // SAFETY: close only inspects the integer descriptor.
    check(unsafe { close(fd) }).map(|_| ())
}

pub fn read_fd(fd: CInt, buf: &mut [u8]) -> Result<usize, CInt> {
    // SAFETY: buf is a valid writable slice of the given length.
    check_ssize(unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) })
}

pub fn write_fd(fd: CInt, buf: &[u8]) -> Result<usize, CInt> {
    // SAFETY: buf is a valid readable slice of the given length.
    check_ssize(unsafe { write(fd, buf.as_ptr() as *const c_void, buf.len()) })
}

pub fn pread_fd(fd: CInt, buf: &mut [u8], offset: Off) -> Result<usize, CInt> {
    // SAFETY: buf is a valid writable slice of the given length.
    check_ssize(unsafe { pread(fd, buf.as_mut_ptr() as *mut c_void, buf.len(), offset) })
}

pub fn pwrite_fd(fd: CInt, buf: &[u8], offset: Off) -> Result<usize, CInt> {
    // SAFETY: buf is a valid readable slice of the given length.
    check_ssize(unsafe { pwrite(fd, buf.as_ptr() as *const c_void, buf.len(), offset) })
}

pub fn lseek_fd(fd: CInt, offset: Off, whence: CInt) -> Result<Off, CInt> {
    // SAFETY: lseek only inspects the descriptor and values.
    let ret = unsafe { lseek(fd, offset, whence) };
    if ret < 0 { Err(errno()) } else { Ok(ret) }
}

/// Truncate or extend an open file.
pub fn ftruncate_fd(fd: CInt, length: Off) -> Result<(), CInt> {
    // SAFETY: ftruncate only inspects the descriptor and length.
    check(unsafe { ftruncate(fd, length) }).map(|_| ())
}

pub fn fcntl_fd(fd: CInt, cmd: CInt, arg: CLong) -> Result<CInt, CInt> {
    // SAFETY: fcntl only inspects the descriptor, command and scalar argument.
    check(unsafe { fcntl(fd, cmd, arg) })
}

/// Duplicate a descriptor. The copy is close-on-exec on the host: every descriptor the emulator
/// holds for a guest is, because the guest's own FD_CLOEXEC lives in the descriptor table, and
/// a host program the emulator (or a sibling thread of an in-process guest) spawns must not
/// inherit guest pipe ends.
pub fn dup_fd(fd: CInt) -> Result<CInt, CInt> {
    fcntl_fd(fd, F_DUPFD_CLOEXEC, 0)
}

pub fn dup3_fd(oldfd: CInt, newfd: CInt, flags: CInt) -> Result<CInt, CInt> {
    // SAFETY: dup3 only inspects descriptors and flags.
    check(unsafe { dup3(oldfd, newfd, flags) })
}

/// Duplicate a descriptor into an owned descriptor the caller closes on drop.
pub fn dup_owned_fd(fd: CInt) -> Result<OwnedFd, CInt> {
    let dup = dup_fd(fd)?;
    // SAFETY: dup_fd returned a fresh descriptor this process owns, so handing it to OwnedFd
    // gives that single ownership to the caller exactly once.
    Ok(unsafe { OwnedFd::from_raw_fd(dup) })
}

/// Flush one descriptor and its metadata to the host filesystem.
pub fn fsync_fd(fd: CInt) -> Result<(), CInt> {
    // SAFETY: fsync only inspects the descriptor.
    check(unsafe { fsync(fd) }).map(|_| ())
}

/// Flush one descriptor's data (not every metadata update) to the host filesystem.
pub fn fdatasync_fd(fd: CInt) -> Result<(), CInt> {
    // SAFETY: fdatasync only inspects the descriptor.
    check(unsafe { fdatasync(fd) }).map(|_| ())
}

pub fn pipe2_fds(flags: CInt) -> Result<(CInt, CInt), CInt> {
    let mut fds = [-1 as CInt; 2];
    // SAFETY: fds points to two valid integers.
    check(unsafe { pipe2(fds.as_mut_ptr(), flags) })?;
    Ok((fds[0], fds[1]))
}

pub fn socket_host(domain: CInt, ty: CInt, protocol: CInt) -> Result<CInt, CInt> {
    // SAFETY: the arguments are plain integers.
    check(unsafe { socket(domain, ty, protocol) })
}

pub fn socketpair_host(domain: CInt, ty: CInt, protocol: CInt) -> Result<(CInt, CInt), CInt> {
    let mut fds = [-1 as CInt; 2];
    // SAFETY: fds points to two valid integers.
    check(unsafe { socketpair(domain, ty, protocol, fds.as_mut_ptr()) })?;
    Ok((fds[0], fds[1]))
}

pub fn bind_host(fd: CInt, addr: &[u8]) -> Result<(), CInt> {
    // SAFETY: addr is a readable slice for the call.
    check(unsafe { bind(fd, addr.as_ptr() as *const c_void, addr.len() as UInt) }).map(|_| ())
}

pub fn listen_host(fd: CInt, backlog: CInt) -> Result<(), CInt> {
    // SAFETY: the arguments are plain integers.
    check(unsafe { listen(fd, backlog) }).map(|_| ())
}

/// `accept4(2)` with an optional guest address buffer, returning the new host fd and the
/// address length the kernel wrote.
pub fn accept4_host(
    fd: CInt,
    addr: Option<(&mut [u8], UInt)>,
    flags: CInt,
) -> Result<(CInt, UInt), CInt> {
    match addr {
        Some((buf, len)) => {
            let mut written = len;
            // SAFETY: buf is a writable slice and written is a valid in/out length.
            let new_fd = check(unsafe {
                accept4(fd, buf.as_mut_ptr() as *mut c_void, &mut written, flags)
            })?;
            Ok((new_fd, written))
        }
        None => {
            // SAFETY: a null address and null length ask the kernel for the connection only.
            let new_fd =
                check(unsafe { accept4(fd, core::ptr::null_mut(), core::ptr::null_mut(), flags) })?;
            Ok((new_fd, 0))
        }
    }
}

pub fn connect_host(fd: CInt, addr: &[u8]) -> Result<(), CInt> {
    // SAFETY: addr is a readable slice for the call.
    check(unsafe { connect(fd, addr.as_ptr() as *const c_void, addr.len() as UInt) }).map(|_| ())
}

fn sockname(peer: bool, fd: CInt, buf: &mut [u8], len: UInt) -> Result<UInt, CInt> {
    let mut written = len;
    // SAFETY: buf and written are valid for the call; the boolean selects the libc entry point.
    let result = unsafe {
        if peer {
            getpeername(fd, buf.as_mut_ptr() as *mut c_void, &mut written)
        } else {
            getsockname(fd, buf.as_mut_ptr() as *mut c_void, &mut written)
        }
    };
    check(result)?;
    Ok(written)
}

pub fn getsockname_host(fd: CInt, buf: &mut [u8], len: UInt) -> Result<UInt, CInt> {
    sockname(false, fd, buf, len)
}

pub fn getpeername_host(fd: CInt, buf: &mut [u8], len: UInt) -> Result<UInt, CInt> {
    sockname(true, fd, buf, len)
}

pub fn setsockopt_host(fd: CInt, level: CInt, name: CInt, value: &[u8]) -> Result<(), CInt> {
    // SAFETY: value is a readable slice for the call.
    check(unsafe {
        setsockopt(
            fd,
            level,
            name,
            value.as_ptr() as *const c_void,
            value.len() as UInt,
        )
    })
    .map(|_| ())
}

pub fn getsockopt_host(
    fd: CInt,
    level: CInt,
    name: CInt,
    value: &mut [u8],
    len: UInt,
) -> Result<UInt, CInt> {
    let mut written = len;
    // SAFETY: value is writable for its length and written is a valid in/out length.
    check(unsafe {
        getsockopt(
            fd,
            level,
            name,
            value.as_mut_ptr() as *mut c_void,
            &mut written,
        )
    })?;
    Ok(written)
}

pub fn shutdown_host(fd: CInt, how: CInt) -> Result<(), CInt> {
    // SAFETY: the arguments are plain integers.
    check(unsafe { shutdown(fd, how) }).map(|_| ())
}

pub fn sendto_host(fd: CInt, buf: &[u8], flags: CInt, addr: Option<&[u8]>) -> Result<usize, CInt> {
    let (ptr, len) = match addr {
        Some(addr) => (addr.as_ptr() as *const c_void, addr.len() as UInt),
        None => (core::ptr::null(), 0),
    };
    // SAFETY: buf and the optional address are readable for the call.
    check_ssize(unsafe {
        sendto(
            fd,
            buf.as_ptr() as *const c_void,
            buf.len(),
            flags,
            ptr,
            len,
        )
    })
}

pub fn recvfrom_host(
    fd: CInt,
    buf: &mut [u8],
    flags: CInt,
    addr: Option<(&mut [u8], UInt)>,
) -> Result<(usize, UInt), CInt> {
    match addr {
        Some((addr, len)) => {
            let mut written = len;
            // SAFETY: buf and addr are writable and written is a valid in/out length.
            let n = check_ssize(unsafe {
                recvfrom(
                    fd,
                    buf.as_mut_ptr() as *mut c_void,
                    buf.len(),
                    flags,
                    addr.as_mut_ptr() as *mut c_void,
                    &mut written,
                )
            })?;
            Ok((n, written))
        }
        None => {
            // SAFETY: a null address asks the kernel not to report the source.
            let n = check_ssize(unsafe {
                recvfrom(
                    fd,
                    buf.as_mut_ptr() as *mut c_void,
                    buf.len(),
                    flags,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            })?;
            Ok((n, 0))
        }
    }
}

/// The inode of an open descriptor, which identifies a socket across dup(2).
pub fn fd_inode(fd: CInt) -> Result<u64, CInt> {
    Ok(statx_at(fd, b"", AT_EMPTY_PATH, STATX_BASIC_STATS)?.ino)
}

/// The size of an open descriptor's file, read without changing its offset.
pub fn fd_size(fd: CInt) -> Result<u64, CInt> {
    Ok(statx_at(fd, b"", AT_EMPTY_PATH, STATX_BASIC_STATS)?.size)
}

/// What recvmsg(2) reported besides the byte count.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecvMsg {
    /// Bytes received.
    pub bytes: usize,
    /// Name length the kernel wrote.
    pub namelen: UInt,
    /// Control length the kernel wrote.
    pub controllen: usize,
    /// MSG_* output flags (MSG_TRUNC, MSG_CTRUNC and friends).
    pub flags: CInt,
}

/// sendmsg(2) over one flat buffer and an optional destination address.
pub fn sendmsg_host(
    fd: CInt,
    data: &[u8],
    name: Option<&[u8]>,
    control: &[u8],
    flags: CInt,
) -> Result<usize, CInt> {
    let mut iov = IoVec {
        base: data.as_ptr() as *mut c_void,
        len: data.len(),
    };
    let msg = MsgHdr {
        name: name.map_or(core::ptr::null_mut(), |bytes| bytes.as_ptr() as *mut c_void),
        namelen: name.map_or(0, |bytes| bytes.len() as UInt),
        iov: &mut iov,
        iovlen: 1,
        control: if control.is_empty() {
            core::ptr::null_mut()
        } else {
            control.as_ptr() as *mut c_void
        },
        controllen: control.len(),
        flags: 0,
    };
    // SAFETY: the iovec, optional name and optional control buffer are readable for the call and
    // outlive it; the descriptor is the caller's.
    check_ssize(unsafe { sendmsg(fd, &msg, flags) })
}

/// recvmsg(2) over one flat data buffer, an optional address buffer and a control buffer.
pub fn recvmsg_host(
    fd: CInt,
    data: &mut [u8],
    name: Option<(&mut [u8], UInt)>,
    control: &mut [u8],
    flags: CInt,
) -> Result<RecvMsg, CInt> {
    let mut iov = IoVec {
        base: data.as_mut_ptr() as *mut c_void,
        len: data.len(),
    };
    let (name_ptr, namelen) = match name {
        Some((buf, len)) => (buf.as_mut_ptr() as *mut c_void, len),
        None => (core::ptr::null_mut(), 0),
    };
    let mut msg = MsgHdr {
        name: name_ptr,
        namelen,
        iov: &mut iov,
        iovlen: 1,
        control: if control.is_empty() {
            core::ptr::null_mut()
        } else {
            control.as_mut_ptr() as *mut c_void
        },
        controllen: control.len(),
        flags: 0,
    };
    // SAFETY: every pointer refers to a writable buffer of the stated length and lives for the
    // call; msg.flags is written by the kernel.
    let bytes = check_ssize(unsafe { recvmsg(fd, &mut msg, flags) })?;
    Ok(RecvMsg {
        bytes,
        namelen: msg.namelen,
        controllen: msg.controllen,
        flags: msg.flags,
    })
}

pub fn statx_at(dirfd: CInt, path: &[u8], flags: CInt, mask: UInt) -> Result<Statx, CInt> {
    let mut buf: Vec<u8> = Vec::with_capacity(path.len() + 1);
    buf.extend_from_slice(path);
    buf.push(0);
    let mut stx = Statx::default();
    // SAFETY: buf is NUL terminated and stx is a valid writable Statx for the duration.
    check(unsafe { statx(dirfd, buf.as_ptr() as *const c_char, flags, mask, &mut stx) })?;
    Ok(stx)
}

/// `statfs(2)` on a path, returning the host kernel's own numbers.
///
/// The caller only uses this for a path that names the host filesystem the guest is looking at
/// (a real file, a device node); the emulated procfs, sysfs and mount table never reach here.
pub fn statfs_path(path: &[u8]) -> Result<Statfs, CInt> {
    let mut buf: Vec<u8> = Vec::with_capacity(path.len() + 1);
    buf.extend_from_slice(path);
    buf.push(0);
    let mut st = Statfs::default();
    // SAFETY: buf is NUL terminated and st is a valid writable Statfs for the duration.
    check(unsafe { statfs(buf.as_ptr() as *const c_char, &mut st) })?;
    Ok(st)
}

/// `fstatfs(2)` on an open host descriptor.
pub fn fstatfs_fd(fd: CInt) -> Result<Statfs, CInt> {
    let mut st = Statfs::default();
    // SAFETY: fd is an open host descriptor and st is a valid writable Statfs.
    check(unsafe { fstatfs(fd, &mut st) })?;
    Ok(st)
}

pub fn readlinkat_bytes(dirfd: CInt, path: &[u8], buf: &mut [u8]) -> Result<usize, CInt> {
    let mut pathbuf: Vec<u8> = Vec::with_capacity(path.len() + 1);
    pathbuf.extend_from_slice(path);
    pathbuf.push(0);
    // SAFETY: pathbuf is NUL terminated and buf is a valid writable slice.
    check_ssize(unsafe {
        readlinkat(
            dirfd,
            pathbuf.as_ptr() as *const c_char,
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
        )
    })
}

pub fn pid() -> CInt {
    // SAFETY: getpid has no preconditions.
    unsafe { getpid() }
}

pub fn ppid() -> CInt {
    // SAFETY: getppid has no preconditions.
    unsafe { getppid() }
}

pub fn tid() -> CInt {
    // SAFETY: gettid has no preconditions.
    unsafe { gettid() }
}

pub fn uid() -> UInt {
    // SAFETY: getuid has no preconditions.
    unsafe { getuid() }
}

pub fn euid() -> UInt {
    // SAFETY: geteuid has no preconditions.
    unsafe { geteuid() }
}

pub fn gid() -> UInt {
    // SAFETY: getgid has no preconditions.
    unsafe { getgid() }
}

pub fn egid() -> UInt {
    // SAFETY: getegid has no preconditions.
    unsafe { getegid() }
}

pub fn clock_gettime_host(clockid: CInt) -> Result<Timespec, CInt> {
    let mut ts = Timespec::default();
    // SAFETY: ts is a valid writable Timespec.
    check(unsafe { clock_gettime(clockid, &mut ts) })?;
    Ok(ts)
}

pub fn gettimeofday_host() -> Result<Timeval, CInt> {
    let mut tv = Timeval::default();
    // SAFETY: tv is a valid writable Timeval; the timezone argument is null.
    check(unsafe { gettimeofday(&mut tv, core::ptr::null_mut()) })?;
    Ok(tv)
}

pub fn clock_getres_host(clockid: CInt) -> Result<Timespec, CInt> {
    let mut ts = Timespec::default();
    // SAFETY: ts is a valid writable Timespec.
    check(unsafe { clock_getres(clockid, &mut ts) })?;
    Ok(ts)
}

pub fn getrandom_bytes(buf: &mut [u8], flags: UInt) -> Result<usize, CInt> {
    // SAFETY: buf is a valid writable slice.
    check_ssize(unsafe { getrandom(buf.as_mut_ptr() as *mut c_void, buf.len(), flags) })
}

/// `utimensat(2)` from a byte path.
///
/// `times` is either `None` (both timestamps become "now") or the guest's two timestamps,
/// already validated: each `tv_nsec` is in `0..1_000_000_000` or `UTIME_NOW`/`UTIME_OMIT`.
/// An empty path with `AT_EMPTY_PATH` operates on `dirfd` itself. `futimens(3)` is the
/// separate NULL-pathname form handled by [`utimensat_fd_host`].
pub fn utimensat_host(
    dirfd: CInt,
    path: &[u8],
    times: Option<&[Timespec; 2]>,
    flags: CInt,
) -> Result<(), CInt> {
    let buf = path_buffer(path);
    let times = times.map_or(core::ptr::null(), |times| times.as_ptr());
    // SAFETY: buf is NUL terminated and times is null or points to two valid Timespec values
    // for the duration of the call.
    check(unsafe { utimensat(dirfd, buf.as_ptr() as *const c_char, times, flags) }).map(|_| ())
}

/// The `futimens(3)` form of `utimensat(2)`: a NULL pathname and no flags, operating on
/// `fd` itself. The kernel accepts this combination specifically so that `futimens` needs no
/// `AT_EMPTY_PATH`; a non-NULL pathname with `AT_EMPTY_PATH` is the separate descriptor form.
pub fn utimensat_fd_host(fd: CInt, times: Option<&[Timespec; 2]>) -> Result<(), CInt> {
    let times = times.map_or(core::ptr::null(), |times| times.as_ptr());
    // SAFETY: fd is an open descriptor and times is null or points to two valid Timespec
    // values for the duration of the call.
    check(unsafe { futimens(fd, times) }).map(|_| ())
}

pub fn prctl_set_name(name: &[u8; 16]) -> Result<(), CInt> {
    // SAFETY: the PR_SET_NAME option reads a 16-byte NUL-terminated name.
    check(unsafe { prctl(PR_SET_NAME, name.as_ptr() as *const c_void) }).map(|_| ())
}

/// prctl(2) with scalar arguments (the options rox forwards take no guest pointers).
pub fn prctl_args(option: CInt, a1: u64, a2: u64, a3: u64, a4: u64) -> Result<CInt, CInt> {
    // SAFETY: the forwarded options take only scalar arguments, or a pointer the caller owns.
    check(unsafe { prctl(option, a1, a2, a3, a4) })
}

pub fn prctl_simple(option: CInt) -> Result<CInt, CInt> {
    // SAFETY: options used here take no argument.
    check(unsafe { prctl(option) })
}
// ---------------------------------------------------------------- extra host helpers

/// FIONREAD: bytes available to read (pipes, FIFOs, terminals and inotify queues).
pub const FIONREAD: CLong = 0x541B;

/// FIONBIO: set/clear O_NONBLOCK from an int argument (pipes and sockets).
pub const FIONBIO: CLong = 0x5421;
/// FIOASYNC: set/clear O_ASYNC from an int argument.
pub const FIOASYNC: CLong = 0x5452;
pub const TCGETS: CLong = 0x5401;
pub const TCSETS: CLong = 0x5402;
pub const TCSETSW: CLong = 0x5403;
pub const TCSETSF: CLong = 0x5404;
pub const TCGETS2: CLong = 0x802c_542a;
pub const TCSETS2: CLong = 0x402c_542b;
pub const TCSETSW2: CLong = 0x402c_542c;
pub const TCSETSF2: CLong = 0x402c_542d;
pub const TIOCGWINSZ: CLong = 0x5413;
pub const TCSANOW: CInt = 0;
pub const TCSADRAIN: CInt = 1;
pub const TCSAFLUSH: CInt = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Termios {
    pub c_iflag: u32,
    pub c_oflag: u32,
    pub c_cflag: u32,
    pub c_lflag: u32,
    pub c_line: u8,
    pub c_cc: [u8; 32],
    pub c_ispeed: u32,
    pub c_ospeed: u32,
}

impl Default for Termios {
    fn default() -> Self {
        // SAFETY: all-zero is a valid bit pattern for a plain integer struct.
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Flock {
    pub l_type: i16,
    pub l_whence: i16,
    pub l_start: i64,
    pub l_len: i64,
    pub l_pid: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Rlimit {
    pub rlim_cur: u64,
    pub rlim_max: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct WinSize {
    pub ws_row: u16,
    pub ws_col: u16,
    pub ws_xpixel: u16,
    pub ws_ypixel: u16,
}

pub const SYS_GETDENTS64: CLong = 217;
pub const SYS_PRLIMIT64: CLong = 302;
pub const SYS_OPENAT2: CLong = 437;
pub const SYS_FACCESSAT2: CLong = 439;
pub const SYS_FCHMODAT2: CLong = 452;

unsafe extern "C" {
    fn syscall(number: CLong, ...) -> CLong;
    fn tcgetattr(fd: CInt, termios: *mut Termios) -> CInt;
    fn tcsetattr(fd: CInt, action: CInt, termios: *const Termios) -> CInt;
    fn ioctl(fd: CInt, request: CLong, ...) -> CInt;
    fn getcwd(buf: *mut c_char, size: Size) -> *mut c_char;
    fn mkdirat(dirfd: CInt, path: *const c_char, mode: Mode) -> CInt;
    fn symlinkat(target: *const c_char, newdirfd: CInt, linkpath: *const c_char) -> CInt;
    fn unlinkat(dirfd: CInt, path: *const c_char, flags: CInt) -> CInt;
    fn renameat(
        olddirfd: CInt,
        oldpath: *const c_char,
        newdirfd: CInt,
        newpath: *const c_char,
    ) -> CInt;
    fn sysinfo(info: *mut u8) -> CInt;
    fn umask(mask: Mode) -> Mode;
}

fn path_buffer(path: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(path.len() + 1);
    buf.extend_from_slice(path);
    buf.push(0);
    buf
}

pub fn tcgetattr_host(fd: CInt, termios: &mut Termios) -> Result<(), CInt> {
    // SAFETY: termios is a valid writable Termios.
    check(unsafe { tcgetattr(fd, termios) }).map(|_| ())
}

pub fn tcsetattr_host(fd: CInt, action: CInt, termios: &Termios) -> Result<(), CInt> {
    // SAFETY: termios is a valid readable Termios.
    check(unsafe { tcsetattr(fd, action, termios) }).map(|_| ())
}

/// Bytes currently readable through a host descriptor.
///
/// eventfd and timerfd do not implement the ioctl (ENOTTY); the caller then treats a
/// successful read as having consumed the whole readiness.
pub fn fionread(fd: CInt) -> Result<CInt, CInt> {
    let mut value: CInt = 0;
    // SAFETY: value is a valid writable integer for the ioctl.
    check(unsafe { ioctl(fd, FIONREAD, &mut value as *mut CInt) })?;
    Ok(value)
}

pub fn ioctl_ptr(fd: CInt, request: CLong, arg: *mut c_void) -> Result<CInt, CInt> {
    // SAFETY: the caller guarantees that arg matches the request.
    check(unsafe { ioctl(fd, request, arg) })
}

pub fn fcntl_flock(fd: CInt, command: CInt, lock: &mut Flock) -> Result<CInt, CInt> {
    // SAFETY: the lock pointer is only accessed as struct flock by these commands.
    check(unsafe { fcntl(fd, command, lock as *mut Flock as CLong) })
}

pub fn getcwd_host(buf: &mut [u8]) -> Result<usize, CInt> {
    if buf.is_empty() {
        return Err(ERANGE);
    }
    // SAFETY: buf is a valid writable slice of the given length.
    let ret = unsafe { getcwd(buf.as_mut_ptr() as *mut c_char, buf.len()) };
    if ret.is_null() {
        return Err(errno());
    }
    buf.iter().position(|&byte| byte == 0).ok_or(ERANGE)
}

pub fn mkdirat_host(dirfd: CInt, path: &[u8], mode: Mode) -> Result<(), CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated and lives for the call.
    check(unsafe { mkdirat(dirfd, buf.as_ptr() as *const c_char, mode) }).map(|_| ())
}

/// `symlinkat(2)` from byte paths.
///
/// The target is stored verbatim, exactly as the guest passed it; only the link path is
/// resolved through the caller's descriptor. arm64 has no separate `symlink` syscall, so
/// glibc's `symlink(3)` wrapper reaches this entry point with `AT_FDCWD`.
pub fn symlinkat_host(target: &[u8], newdirfd: CInt, linkpath: &[u8]) -> Result<(), CInt> {
    let target = path_buffer(target);
    let linkpath = path_buffer(linkpath);
    // SAFETY: both buffers are NUL terminated and live for the call.
    check(unsafe {
        symlinkat(
            target.as_ptr() as *const c_char,
            newdirfd,
            linkpath.as_ptr() as *const c_char,
        )
    })
    .map(|_| ())
}

pub fn unlinkat_host(dirfd: CInt, path: &[u8], flags: CInt) -> Result<(), CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated and lives for the call.
    check(unsafe { unlinkat(dirfd, buf.as_ptr() as *const c_char, flags) }).map(|_| ())
}

pub fn renameat_host(
    olddirfd: CInt,
    oldpath: &[u8],
    newdirfd: CInt,
    newpath: &[u8],
) -> Result<(), CInt> {
    let old = path_buffer(oldpath);
    let new = path_buffer(newpath);
    // SAFETY: both path buffers are NUL terminated and live for the call.
    check(unsafe {
        renameat(
            olddirfd,
            old.as_ptr() as *const c_char,
            newdirfd,
            new.as_ptr() as *const c_char,
        )
    })
    .map(|_| ())
}

pub fn openat2_host(
    dirfd: CInt,
    path: &[u8],
    flags: u64,
    mode: u64,
    resolve: u64,
) -> Result<CInt, CInt> {
    #[repr(C)]
    struct OpenHow {
        flags: u64,
        mode: u64,
        resolve: u64,
    }
    let how = OpenHow {
        flags,
        mode,
        resolve,
    };
    let buf = path_buffer(path);
    // SAFETY: all pointers refer to live, correctly typed values for the call.
    let ret = unsafe {
        syscall(
            SYS_OPENAT2,
            dirfd as CLong,
            buf.as_ptr() as *const c_char as CLong,
            &how as *const OpenHow as CLong,
            core::mem::size_of::<OpenHow>() as CLong,
        )
    };
    if ret < 0 {
        Err(errno())
    } else {
        Ok(ret as CInt)
    }
}

pub fn faccessat2_host(dirfd: CInt, path: &[u8], mode: CInt, flags: CInt) -> Result<(), CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated and lives for the call.
    let ret = unsafe {
        syscall(
            SYS_FACCESSAT2,
            dirfd as CLong,
            buf.as_ptr() as *const c_char as CLong,
            mode as CLong,
            flags as CLong,
        )
    };
    if ret < 0 { Err(errno()) } else { Ok(()) }
}

/// `fchownat(2)` from a byte path.
///
/// `owner` and `group` are the guest's 32-bit uid/gid values; `-1` is passed through as
/// `u32::MAX`, which the kernel defines as "leave unchanged".
pub fn fchownat_host(
    dirfd: CInt,
    path: &[u8],
    owner: UInt,
    group: UInt,
    flags: CInt,
) -> Result<(), CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated and lives for the call.
    check(unsafe { fchownat(dirfd, buf.as_ptr() as *const c_char, owner, group, flags) })
        .map(|_| ())
}

/// `fchown(2)` on an open host descriptor.
pub fn fchown_host(fd: CInt, owner: UInt, group: UInt) -> Result<(), CInt> {
    // SAFETY: fd is an open host descriptor.
    check(unsafe { fchown(fd, owner, group) }).map(|_| ())
}

pub fn fchmodat2_host(dirfd: CInt, path: &[u8], mode: Mode, flags: CInt) -> Result<(), CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated and lives for the call.
    let ret = unsafe {
        syscall(
            SYS_FCHMODAT2,
            dirfd as CLong,
            buf.as_ptr() as *const c_char as CLong,
            mode as CLong,
            flags as CLong,
        )
    };
    if ret < 0 { Err(errno()) } else { Ok(()) }
}

pub fn getdents64_host(fd: CInt, buf: &mut [u8]) -> Result<usize, CInt> {
    // SAFETY: buf is a valid writable slice for the call.
    let ret = unsafe {
        syscall(
            SYS_GETDENTS64,
            fd as CLong,
            buf.as_mut_ptr() as CLong,
            buf.len() as CLong,
        )
    };
    if ret < 0 {
        Err(errno())
    } else {
        Ok(ret as usize)
    }
}

pub fn prlimit64_host(
    pid: CInt,
    resource: CInt,
    new: Option<&Rlimit>,
    old: Option<&mut Rlimit>,
) -> Result<(), CInt> {
    let new_ptr = new.map_or(0, |limit| limit as *const Rlimit as CLong);
    let old_ptr = old.map_or(0, |limit| limit as *mut Rlimit as CLong);
    // SAFETY: the limit pointers are null or valid for the duration of the call.
    let ret = unsafe {
        syscall(
            SYS_PRLIMIT64,
            pid as CLong,
            resource as CLong,
            new_ptr,
            old_ptr,
        )
    };
    if ret < 0 { Err(errno()) } else { Ok(()) }
}

pub fn sysinfo_host(buf: &mut [u8; 112]) -> Result<(), CInt> {
    // SAFETY: buf is exactly the size of struct sysinfo.
    check(unsafe { sysinfo(buf.as_mut_ptr()) }).map(|_| ())
}

/// umask(2), returning the previous mask.
pub fn umask_host(mask: Mode) -> Mode {
    // SAFETY: umask has no preconditions.
    unsafe { umask(mask) }
}

// ------------------------------------------------------- event, timer and poll objects

/// EFD_SEMAPHORE: a read consumes one from the counter instead of the whole value.
pub const EFD_SEMAPHORE: CInt = 1;
/// EFD_NONBLOCK: equal to O_NONBLOCK on both architectures.
pub const EFD_NONBLOCK: CInt = O_NONBLOCK;
/// EFD_CLOEXEC: equal to O_CLOEXEC on both architectures.
pub const EFD_CLOEXEC: CInt = O_CLOEXEC;

/// TFD_NONBLOCK/TFD_CLOEXEC reuse the O_* numbering, as on Linux.
pub const TFD_NONBLOCK: CInt = O_NONBLOCK;
pub const TFD_CLOEXEC: CInt = O_CLOEXEC;
/// TFD_TIMER_ABSTIME: the it_value is an absolute time on the timer's clock.
pub const TFD_TIMER_ABSTIME: CInt = 1;

/// MFD_CLOEXEC: close the memfd on execve.
pub const MFD_CLOEXEC: UInt = 0x0001;
/// MFD_ALLOW_SEALING: allow F_ADD_SEALS on the memfd.
pub const MFD_ALLOW_SEALING: UInt = 0x0002;
/// MFD_HUGETLB: back the memfd with huge pages (refused: the loader has no huge pages).
pub const MFD_HUGETLB: UInt = 0x0004;
/// MFD_NOEXEC_SEAL: seal against mmap(PROT_EXEC) (accepted, seal not modelled).
pub const MFD_NOEXEC_SEAL: UInt = 0x0008;
/// MFD_EXEC: explicitly allow mmap(PROT_EXEC) (accepted as a hint).
pub const MFD_EXEC: UInt = 0x0010;

/// F_ADD_SEALS: add seals to a memfd.
pub const F_ADD_SEALS: CInt = 1033;
/// F_GET_SEALS: read the seal mask of a memfd.
pub const F_GET_SEALS: CInt = 1034;

/// F_SEAL_SEAL: further seals may not be added.
pub const F_SEAL_SEAL: CInt = 0x0001;
/// F_SEAL_SHRINK: the file may not shrink.
pub const F_SEAL_SHRINK: CInt = 0x0002;
/// F_SEAL_GROW: the file may not grow.
pub const F_SEAL_GROW: CInt = 0x0004;
/// F_SEAL_WRITE: the file may not be written after the seal.
pub const F_SEAL_WRITE: CInt = 0x0008;
/// F_SEAL_FUTURE_WRITE: new writable mappings are refused.
pub const F_SEAL_FUTURE_WRITE: CInt = 0x0010;

/// Linux struct itimerspec (two 64-bit timespec values).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Itimerspec {
    /// Reload value for interval timers.
    pub interval: Timespec,
    /// Time until the next expiration (or an absolute time with TFD_TIMER_ABSTIME).
    pub value: Timespec,
}

/// struct pollfd, identical on aarch64 and x86-64.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct PollFd {
    /// Guest descriptor, or a negative number to skip the entry.
    pub fd: CInt,
    /// Requested events (POLLIN, POLLOUT, ...).
    pub events: i16,
    /// Returned events.
    pub revents: i16,
}

/// POLLIN: data may be read without blocking.
pub const POLLIN: i16 = 0x001;
/// POLLPRI: urgent data is available.
pub const POLLPRI: i16 = 0x002;
/// POLLOUT: data may be written without blocking.
pub const POLLOUT: i16 = 0x004;
/// POLLERR: an error condition exists.
pub const POLLERR: i16 = 0x008;
/// POLLHUP: the peer hung up.
pub const POLLHUP: i16 = 0x010;
/// POLLNVAL: the descriptor is not open.
pub const POLLNVAL: i16 = 0x020;
/// POLLRDNORM: normal data may be read.
pub const POLLRDNORM: i16 = 0x040;
/// POLLWRNORM: normal data may be written.
pub const POLLWRNORM: i16 = 0x100;
/// POLLRDHUP: the peer closed its writing side.
pub const POLLRDHUP: i16 = 0x2000;

/// The event bits that mean "readable" in a poll call.
pub const POLL_READ_BITS: i16 = POLLIN | POLLRDNORM | POLLPRI;
/// The event bits that mean "writable" in a poll call.
pub const POLL_WRITE_BITS: i16 = POLLOUT | POLLWRNORM;

unsafe extern "C" {
    fn eventfd(initval: UInt, flags: CInt) -> CInt;
    fn timerfd_create(clockid: CInt, flags: CInt) -> CInt;
    fn timerfd_settime(
        fd: CInt,
        flags: CInt,
        new_value: *const Itimerspec,
        old_value: *mut Itimerspec,
    ) -> CInt;
    fn timerfd_gettime(fd: CInt, value: *mut Itimerspec) -> CInt;
    fn memfd_create(name: *const c_char, flags: UInt) -> CInt;
    fn fallocate(fd: CInt, mode: CInt, offset: Off, len: Off) -> CInt;
    fn copy_file_range(
        fd_in: CInt,
        off_in: *mut Off,
        fd_out: CInt,
        off_out: *mut Off,
        len: Size,
        flags: UInt,
    ) -> SSize;
    fn sendfile(out_fd: CInt, in_fd: CInt, offset: *mut Off, count: Size) -> SSize;
    fn splice(
        fd_in: CInt,
        off_in: *mut Off,
        fd_out: CInt,
        off_out: *mut Off,
        len: Size,
        flags: UInt,
    ) -> SSize;
    fn tee(fd_in: CInt, fd_out: CInt, len: Size, flags: UInt) -> SSize;
    fn vmsplice(fd: CInt, iov: *const IoVec, nr_segs: usize, flags: UInt) -> SSize;
    fn posix_fadvise(fd: CInt, offset: Off, len: Off, advice: CInt) -> CInt;
    fn readahead(fd: CInt, offset: Off, count: Size) -> SSize;
    fn linkat(
        olddirfd: CInt,
        oldpath: *const c_char,
        newdirfd: CInt,
        newpath: *const c_char,
        flags: CInt,
    ) -> CInt;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: CInt) -> CInt;
    fn ppoll(fds: *mut PollFd, nfds: u64, timeout: *const Timespec, sigmask: *const c_void)
    -> CInt;
    fn inotify_init1(flags: CInt) -> CInt;
    fn inotify_add_watch(fd: CInt, pathname: *const c_char, mask: UInt) -> CInt;
    fn inotify_rm_watch(fd: CInt, wd: CInt) -> CInt;
}

/// Create an eventfd with an initial counter value and EFD_* flags.
pub fn eventfd_host(initval: UInt, flags: CInt) -> Result<CInt, CInt> {
    // SAFETY: the arguments are plain integers.
    check(unsafe { eventfd(initval, flags) })
}

/// Add one to an eventfd's counter without blocking the emulator.
///
/// Legacy AIO completion signals the eventfd from the submitting thread. A full counter must
/// not park the whole emulator, so the descriptor is switched to non-blocking for the write and
/// the kernel's overflow answer (`EAGAIN`) is dropped, which is what the kernel's own
/// `eventfd_signal` does for a non-semaphore eventfd.
pub fn eventfd_signal(fd: CInt) -> Result<(), CInt> {
    let flags = fcntl_fd(fd, F_GETFL, 0)?;
    let toggle = flags & O_NONBLOCK == 0;
    if toggle {
        fcntl_fd(fd, F_SETFL, i64::from(flags | O_NONBLOCK))?;
    }
    let value = 1u64.to_le_bytes();
    let result = write_fd(fd, &value);
    if toggle {
        let _ = fcntl_fd(fd, F_SETFL, i64::from(flags));
    }
    match result {
        Ok(_) | Err(EAGAIN) => Ok(()),
        Err(errno) => Err(errno),
    }
}

/// Create a timerfd for clockid with TFD_* flags.
pub fn timerfd_create_host(clockid: CInt, flags: CInt) -> Result<CInt, CInt> {
    // SAFETY: the arguments are plain integers.
    check(unsafe { timerfd_create(clockid, flags) })
}

/// Arm or disarm a timerfd.
pub fn timerfd_settime_host(
    fd: CInt,
    flags: CInt,
    new_value: &Itimerspec,
    old_value: Option<&mut Itimerspec>,
) -> Result<(), CInt> {
    let old = old_value.map_or(core::ptr::null_mut(), |value| value as *mut Itimerspec);
    // SAFETY: new_value is a valid readable Itimerspec and old is null or valid for the call.
    check(unsafe { timerfd_settime(fd, flags, new_value, old) }).map(|_| ())
}

/// Read the remaining time and interval of a timerfd.
pub fn timerfd_gettime_host(fd: CInt, value: &mut Itimerspec) -> Result<(), CInt> {
    // SAFETY: value is a valid writable Itimerspec for the call.
    check(unsafe { timerfd_gettime(fd, value) }).map(|_| ())
}

/// Create an anonymous memory file.
///
/// The host enforces the sealing model, so a guest's F_ADD_SEALS/F_GET_SEALS observe the
/// same state a kernel would report.
pub fn memfd_create_host(name: &[u8], flags: UInt) -> Result<CInt, CInt> {
    let buf = path_buffer(name);
    // SAFETY: buf is NUL terminated and lives for the call.
    check(unsafe { memfd_create(buf.as_ptr() as *const c_char, flags) })
}

/// Preallocate or punch a range of a file, passing mode through to the host.
pub fn fallocate_host(fd: CInt, mode: CInt, offset: Off, len: Off) -> Result<(), CInt> {
    // SAFETY: the descriptor and scalar arguments are plain values.
    check(unsafe { fallocate(fd, mode, offset, len) }).map(|_| ())
}

/// Copy a byte range between two host files.
///
/// off_in/off_out are Some when the guest passed an explicit offset, which is also updated on
/// return.
pub fn copy_file_range_host(
    fd_in: CInt,
    off_in: Option<&mut Off>,
    fd_out: CInt,
    off_out: Option<&mut Off>,
    len: usize,
    flags: UInt,
) -> Result<usize, CInt> {
    let off_in = off_in.map_or(core::ptr::null_mut(), |off| off as *mut Off);
    let off_out = off_out.map_or(core::ptr::null_mut(), |off| off as *mut Off);
    // SAFETY: the offset pointers are null or valid for the call.
    check_ssize(unsafe { copy_file_range(fd_in, off_in, fd_out, off_out, len, flags) })
}

/// Copy bytes from one host file to another with sendfile(2).
///
/// offset is Some when the guest supplied an explicit input offset, which is also updated on
/// return.
pub fn sendfile_host(
    out_fd: CInt,
    in_fd: CInt,
    offset: Option<&mut Off>,
    count: usize,
) -> Result<usize, CInt> {
    let offset = offset.map_or(core::ptr::null_mut(), |off| off as *mut Off);
    // SAFETY: the offset pointer is null or valid for the call.
    check_ssize(unsafe { sendfile(out_fd, in_fd, offset, count) })
}

/// Move bytes between two host descriptors with splice(2).
///
/// Either offset is Some when the guest supplied it; the kernel then updates the value instead
/// of the descriptor's own offset.
pub fn splice_host(
    fd_in: CInt,
    off_in: Option<&mut Off>,
    fd_out: CInt,
    off_out: Option<&mut Off>,
    len: usize,
    flags: UInt,
) -> Result<usize, CInt> {
    let off_in = off_in.map_or(core::ptr::null_mut(), |off| off as *mut Off);
    let off_out = off_out.map_or(core::ptr::null_mut(), |off| off as *mut Off);
    // SAFETY: the offset pointers are null or valid for the call.
    check_ssize(unsafe { splice(fd_in, off_in, fd_out, off_out, len, flags) })
}

/// Duplicate bytes between two pipes with tee(2), without consuming the source.
pub fn tee_host(fd_in: CInt, fd_out: CInt, len: usize, flags: UInt) -> Result<usize, CInt> {
    // SAFETY: the arguments are descriptors and scalar values.
    check_ssize(unsafe { tee(fd_in, fd_out, len, flags) })
}

/// Write one flat buffer into a pipe with vmsplice(2).
///
/// The emulator owns the bytes, not the guest's pages, so this is a one-segment vmsplice over a
/// host buffer. SPLICE_F_GIFT therefore cannot move the guest's pages, but the data transfer and
/// its return value are the ones the guest observes.
pub fn vmsplice_host(fd: CInt, data: &[u8], flags: UInt) -> Result<usize, CInt> {
    let iov = IoVec {
        base: data.as_ptr() as *mut c_void,
        len: data.len(),
    };
    // SAFETY: iov points at one readable segment that outlives the call.
    check_ssize(unsafe { vmsplice(fd, &iov, 1, flags) })
}

/// posix_fadvise(2), which reports its error number as the return value.
pub fn fadvise_host(fd: CInt, offset: Off, len: Off, advice: CInt) -> Result<(), CInt> {
    // SAFETY: the arguments are plain integers.
    let ret = unsafe { posix_fadvise(fd, offset, len, advice) };
    if ret == 0 { Ok(()) } else { Err(ret) }
}

/// Ask the host to read a file range into the page cache.
pub fn readahead_host(fd: CInt, offset: Off, count: usize) -> Result<usize, CInt> {
    // SAFETY: the arguments are plain integers.
    check_ssize(unsafe { readahead(fd, offset, count) })
}

/// linkat(2) from byte paths.
pub fn linkat_host(
    olddirfd: CInt,
    oldpath: &[u8],
    newdirfd: CInt,
    newpath: &[u8],
    flags: CInt,
) -> Result<(), CInt> {
    let old = path_buffer(oldpath);
    let new = path_buffer(newpath);
    // SAFETY: both path buffers are NUL terminated and live for the call.
    check(unsafe {
        linkat(
            olddirfd,
            old.as_ptr() as *const c_char,
            newdirfd,
            new.as_ptr() as *const c_char,
            flags,
        )
    })
    .map(|_| ())
}

/// Whether a host descriptor names a pipe (FIFO).
pub fn is_pipe(fd: CInt) -> Result<bool, CInt> {
    let stx = statx_at(fd, b"", AT_EMPTY_PATH, STATX_BASIC_STATS)?;
    Ok(stx.mode & S_IFMT == S_IFIFO)
}

/// Create a host inotify instance with IN_NONBLOCK/IN_CLOEXEC flags.
///
/// The guest and host flag values are identical, so the flags pass straight through and the
/// host kernel performs the validation. The events the instance later queues are generated by
/// the host kernel as the emulator performs the guest's own file operations, which is exactly
/// the behaviour qemu-user exposes.
pub fn inotify_init1_host(flags: CInt) -> Result<CInt, CInt> {
    // SAFETY: the argument is a plain integer.
    check(unsafe { inotify_init1(flags) })
}

/// Add or update a watch on a host path.
///
pub fn inotify_add_watch_host(fd: CInt, path: &[u8], mask: UInt) -> Result<CInt, CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated and lives for the call.
    check(unsafe { inotify_add_watch(fd, buf.as_ptr() as *const c_char, mask) })
}

/// Remove a watch by watch descriptor.
pub fn inotify_rm_watch_host(fd: CInt, wd: CInt) -> Result<(), CInt> {
    // SAFETY: the arguments are plain integers.
    check(unsafe { inotify_rm_watch(fd, wd) }).map(|_| ())
}

/// Poll host descriptors with a millisecond timeout (-1 blocks forever).
pub fn poll_host(fds: &mut [PollFd], timeout: CInt) -> Result<usize, CInt> {
    // SAFETY: fds is a valid writable slice of pollfd values for the call.
    check(unsafe { poll(fds.as_mut_ptr(), fds.len() as u64, timeout) }).map(|n| n as usize)
}

/// Poll host descriptors with a nanosecond-precision timeout.
///
/// timeout is None for an infinite wait. The host sigmask is always null: guest signal masks
/// are emulated, never installed on the host thread.
pub fn ppoll_host(fds: &mut [PollFd], timeout: Option<&Timespec>) -> Result<usize, CInt> {
    let timeout = timeout.map_or(core::ptr::null(), |ts| ts as *const Timespec);
    // SAFETY: fds and timeout are valid for the call and the signal mask is null.
    check(unsafe {
        ppoll(
            fds.as_mut_ptr(),
            fds.len() as u64,
            timeout,
            core::ptr::null(),
        )
    })
    .map(|n| n as usize)
}

// ---------------------------------------------------------------------------
// Sync, locking, scheduling, accounting and extended attributes
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn sync();
    fn syncfs(fd: CInt) -> CInt;
    fn flock(fd: CInt, operation: CInt) -> CInt;
    fn fchmod(fd: CInt, mode: Mode) -> CInt;
    fn truncate(path: *const c_char, length: Off) -> CInt;
    fn mknodat(dirfd: CInt, path: *const c_char, mode: Mode, dev: u64) -> CInt;
    fn getrusage(who: CInt, usage: *mut u64) -> CInt;
    fn times(buf: *mut u64) -> CLong;
    fn getpriority(which: CInt, who: UInt) -> CInt;
    fn setpriority(which: CInt, who: UInt, prio: CInt) -> CInt;
    fn sched_getscheduler(pid: CInt) -> CInt;
    fn sched_getparam(pid: CInt, param: *mut CInt) -> CInt;
    fn sched_setscheduler(pid: CInt, policy: CInt, param: *const CInt) -> CInt;
    fn sched_setparam(pid: CInt, param: *const CInt) -> CInt;
    fn sched_get_priority_max(policy: CInt) -> CInt;
    fn sched_get_priority_min(policy: CInt) -> CInt;
    fn sched_rr_get_interval(pid: CInt, ts: *mut i64) -> CInt;
    fn setxattr(p: *const c_char, n: *const c_char, v: *const c_void, s: Size, f: CInt) -> CInt;
    fn lsetxattr(p: *const c_char, n: *const c_char, v: *const c_void, s: Size, f: CInt) -> CInt;
    fn fsetxattr(fd: CInt, n: *const c_char, v: *const c_void, s: Size, f: CInt) -> CInt;
    fn getxattr(p: *const c_char, n: *const c_char, v: *mut c_void, s: Size) -> SSize;
    fn lgetxattr(p: *const c_char, n: *const c_char, v: *mut c_void, s: Size) -> SSize;
    fn fgetxattr(fd: CInt, n: *const c_char, v: *mut c_void, s: Size) -> SSize;
    fn listxattr(p: *const c_char, l: *mut c_char, s: Size) -> SSize;
    fn llistxattr(p: *const c_char, l: *mut c_char, s: Size) -> SSize;
    fn flistxattr(fd: CInt, l: *mut c_char, s: Size) -> SSize;
    fn removexattr(p: *const c_char, n: *const c_char) -> CInt;
    fn lremovexattr(p: *const c_char, n: *const c_char) -> CInt;
    fn fremovexattr(fd: CInt, n: *const c_char) -> CInt;
}

const SYS_SYNC_FILE_RANGE: CLong = 277;
const SYS_RENAMEAT2: CLong = 316;
const SYS_PREADV2: CLong = 327;
const SYS_PWRITEV2: CLong = 328;
const SYS_CAPGET: CLong = 125;
const SYS_CAPSET: CLong = 126;

fn check_long(ret: CLong) -> Result<usize, CInt> {
    if ret < 0 {
        Err(errno())
    } else {
        Ok(ret as usize)
    }
}

/// x86-64 `futex(2)`.
const SYS_FUTEX: CLong = 202;
/// x86-64 `futex_waitv(2)`.
const SYS_FUTEX_WAITV: CLong = 449;
/// `futex_waitv` per-word flag: a 32-bit word.
const FUTEX2_SIZE_U32: u32 = 2;
/// The most words one `futex_waitv(2)` call accepts.
pub const FUTEX_WAITV_MAX: usize = 128;

/// Host `FUTEX_WAKE_BITSET` on a shared (non-private) futex word, returning the number woken.
///
/// Used for guest futexes on `MAP_SHARED` memory in an identity-mapped space: another guest
/// process is a separate host process whose scheduler may be sleeping in the host kernel on
/// the same word. An unmapped address is simply reported as nobody woken.
pub fn futex_wake_shared_host(addr: u64, count: u32, bitset: u32) -> u32 {
    // SAFETY: FUTEX_WAKE only resolves the address to a futex key; it never writes guest
    // memory, and an unmapped or misaligned address fails with EFAULT/EINVAL.
    let ret = unsafe {
        syscall(
            SYS_FUTEX,
            addr,
            FUTEX_WAKE_BITSET as CLong,
            count.min(i32::MAX as u32) as CLong,
            0usize,
            0usize,
            bitset as CLong,
        )
    };
    if ret < 0 { 0 } else { ret as u32 }
}

/// Host `futex_waitv(2)` on shared 32-bit words `(address, expected value)` until one is woken,
/// one no longer holds its value, `timeout_ns` (relative) passes or a signal arrives.
///
/// Returns the index of the woken word; `Err(EAGAIN)` when a word already changed and
/// `Err(ETIMEDOUT)`/`Err(EINTR)` as the kernel reports them. At most [`FUTEX_WAITV_MAX`]
/// words are passed; the rest are ignored (the caller's slice bounds their latency).
pub fn futex_waitv_shared_host(words: &[(u64, u32)], timeout_ns: u128) -> Result<usize, CInt> {
    let mut waiters: Vec<[u64; 3]> = words
        .iter()
        .take(FUTEX_WAITV_MAX)
        .map(|&(addr, value)| [u64::from(value), addr, u64::from(FUTEX2_SIZE_U32)])
        .collect();
    if waiters.is_empty() {
        return Err(EINVAL);
    }
    let now = clock_gettime_host(CLOCK_MONOTONIC)?;
    let deadline = (now.tv_sec as u128) * 1_000_000_000 + now.tv_nsec as u128 + timeout_ns;
    let timeout = Timespec {
        tv_sec: (deadline / 1_000_000_000) as i64,
        tv_nsec: (deadline % 1_000_000_000) as i64,
    };
    // SAFETY: `waiters` is an array of `struct futex_waitv` (u64 val, u64 uaddr, u32 flags,
    // u32 reserved) that outlives the call, and `timeout` is a valid timespec.
    let ret = unsafe {
        syscall(
            SYS_FUTEX_WAITV,
            waiters.as_mut_ptr(),
            waiters.len() as CLong,
            0usize,
            &timeout as *const Timespec,
            CLOCK_MONOTONIC as CLong,
        )
    };
    check_long(ret)
}

pub fn sync_host() {
    // SAFETY: sync takes no arguments.
    unsafe { sync() }
}
pub fn syncfs_fd(fd: CInt) -> Result<(), CInt> {
    // SAFETY: fd is a host descriptor.
    check(unsafe { syncfs(fd) }).map(|_| ())
}
pub fn sync_file_range_host(fd: CInt, offset: Off, nbytes: Off, flags: UInt) -> Result<(), CInt> {
    // SAFETY: only integers are passed.
    check_long(unsafe {
        syscall(
            SYS_SYNC_FILE_RANGE,
            fd as CLong,
            offset as CLong,
            nbytes as CLong,
            flags as CLong,
        )
    })
    .map(|_| ())
}
pub fn flock_fd(fd: CInt, op: CInt) -> Result<(), CInt> {
    // SAFETY: fd is a host descriptor.
    check(unsafe { flock(fd, op) }).map(|_| ())
}
pub fn fchmod_fd(fd: CInt, mode: Mode) -> Result<(), CInt> {
    // SAFETY: fd is a host descriptor.
    check(unsafe { fchmod(fd, mode) }).map(|_| ())
}
pub fn truncate_host(path: &[u8], length: Off) -> Result<(), CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated.
    check(unsafe { truncate(buf.as_ptr() as *const c_char, length) }).map(|_| ())
}
pub fn renameat2_host(
    olddirfd: CInt,
    oldpath: &[u8],
    newdirfd: CInt,
    newpath: &[u8],
    flags: UInt,
) -> Result<(), CInt> {
    let old = path_buffer(oldpath);
    let new = path_buffer(newpath);
    // SAFETY: both buffers are NUL terminated and live for the call.
    check_long(unsafe {
        syscall(
            SYS_RENAMEAT2,
            olddirfd as CLong,
            old.as_ptr() as CLong,
            newdirfd as CLong,
            new.as_ptr() as CLong,
            flags as CLong,
        )
    })
    .map(|_| ())
}
pub fn mknodat_host(dirfd: CInt, path: &[u8], mode: Mode, dev: u64) -> Result<(), CInt> {
    let buf = path_buffer(path);
    // SAFETY: buf is NUL terminated.
    check(unsafe { mknodat(dirfd, buf.as_ptr() as *const c_char, mode, dev) }).map(|_| ())
}

#[repr(C)]
struct HostIovec {
    base: *mut c_void,
    len: usize,
}

/// `preadv2(2)` with a single buffer; `offset == -1` uses the current position.
pub fn preadv2_buf(fd: CInt, buf: &mut [u8], offset: Off, flags: CInt) -> Result<usize, CInt> {
    let iov = HostIovec {
        base: buf.as_mut_ptr() as *mut c_void,
        len: buf.len(),
    };
    // SAFETY: iov points at a live buffer of the stated length.
    check_long(unsafe {
        syscall(
            SYS_PREADV2,
            fd as CLong,
            &iov as *const HostIovec as CLong,
            1 as CLong,
            offset as CLong,
            0 as CLong,
            flags as CLong,
        )
    })
}
/// `pwritev2(2)` with a single buffer; `offset == -1` uses the current position.
pub fn pwritev2_buf(fd: CInt, buf: &[u8], offset: Off, flags: CInt) -> Result<usize, CInt> {
    let iov = HostIovec {
        base: buf.as_ptr() as *mut c_void,
        len: buf.len(),
    };
    // SAFETY: iov points at a live buffer of the stated length.
    check_long(unsafe {
        syscall(
            SYS_PWRITEV2,
            fd as CLong,
            &iov as *const HostIovec as CLong,
            1 as CLong,
            offset as CLong,
            0 as CLong,
            flags as CLong,
        )
    })
}

/// `getrusage(2)`: 144 bytes, identical on aarch64 and x86-64.
pub fn getrusage_host(who: CInt) -> Result<[u64; 18], CInt> {
    let mut out = [0u64; 18];
    // SAFETY: out is large enough for struct rusage.
    check(unsafe { getrusage(who, out.as_mut_ptr()) })?;
    Ok(out)
}
/// `times(2)`: the struct tms (4 longs) and the clock tick count.
pub fn times_host() -> ([u64; 4], u64) {
    let mut out = [0u64; 4];
    // SAFETY: out is large enough for struct tms.
    let ticks = unsafe { times(out.as_mut_ptr()) };
    (out, ticks as u64)
}
/// Raw-syscall semantics: returns `20 - nice`.
pub fn getpriority_host(which: CInt, who: UInt) -> Result<CInt, CInt> {
    // SAFETY: errno is thread-local; getpriority has no pointer arguments.
    let value = unsafe {
        *__errno_location() = 0;
        getpriority(which, who)
    };
    if value == -1 && errno() != 0 {
        return Err(errno());
    }
    Ok(20 - value)
}
pub fn setpriority_host(which: CInt, who: UInt, prio: CInt) -> Result<(), CInt> {
    // SAFETY: only integers are passed.
    check(unsafe { setpriority(which, who, prio) }).map(|_| ())
}
pub fn sched_getscheduler_host(pid: CInt) -> Result<CInt, CInt> {
    // SAFETY: only an integer is passed.
    check(unsafe { sched_getscheduler(pid) })
}
pub fn sched_getparam_host(pid: CInt) -> Result<CInt, CInt> {
    let mut param: CInt = 0;
    // SAFETY: param is a valid sched_param (one int).
    check(unsafe { sched_getparam(pid, &mut param) })?;
    Ok(param)
}
pub fn sched_setscheduler_host(pid: CInt, policy: CInt, priority: CInt) -> Result<(), CInt> {
    // SAFETY: priority is a valid sched_param (one int).
    check(unsafe { sched_setscheduler(pid, policy, &priority) }).map(|_| ())
}
pub fn sched_setparam_host(pid: CInt, priority: CInt) -> Result<(), CInt> {
    // SAFETY: priority is a valid sched_param (one int).
    check(unsafe { sched_setparam(pid, &priority) }).map(|_| ())
}
pub fn sched_priority_max_host(policy: CInt) -> Result<CInt, CInt> {
    // SAFETY: only an integer is passed.
    check(unsafe { sched_get_priority_max(policy) })
}
pub fn sched_priority_min_host(policy: CInt) -> Result<CInt, CInt> {
    // SAFETY: only an integer is passed.
    check(unsafe { sched_get_priority_min(policy) })
}
pub fn sched_rr_get_interval_host(pid: CInt) -> Result<[i64; 2], CInt> {
    let mut ts = [0i64; 2];
    // SAFETY: ts is a valid timespec.
    check(unsafe { sched_rr_get_interval(pid, ts.as_mut_ptr()) })?;
    Ok(ts)
}
/// Raw `capget(2)`; `data` may be empty for a version query.
pub fn capget_host(header: &mut [u8; 8], data: &mut [u8]) -> Result<(), CInt> {
    let data_ptr = if data.is_empty() {
        0
    } else {
        data.as_mut_ptr() as CLong
    };
    // SAFETY: header is 8 bytes and data is sized by the caller for the version.
    check_long(unsafe { syscall(SYS_CAPGET, header.as_mut_ptr() as CLong, data_ptr) }).map(|_| ())
}
/// Raw `capset(2)`.
pub fn capset_host(header: &mut [u8; 8], data: &[u8]) -> Result<(), CInt> {
    // SAFETY: header is 8 bytes and data is sized by the caller for the version.
    check_long(unsafe {
        syscall(
            SYS_CAPSET,
            header.as_mut_ptr() as CLong,
            data.as_ptr() as CLong,
        )
    })
    .map(|_| ())
}

/// The object an extended-attribute call addresses.
pub enum XattrTarget<'a> {
    Path(&'a [u8]),
    Link(&'a [u8]),
    Fd(CInt),
}

pub fn setxattr_host(
    target: XattrTarget,
    name: &[u8],
    value: &[u8],
    flags: CInt,
) -> Result<(), CInt> {
    let name = path_buffer(name);
    let n = name.as_ptr() as *const c_char;
    let v = value.as_ptr() as *const c_void;
    // SAFETY: all buffers are live; names and paths are NUL terminated.
    let ret = match target {
        XattrTarget::Path(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { setxattr(p.as_ptr() as *const c_char, n, v, value.len(), flags) }
        }
        XattrTarget::Link(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { lsetxattr(p.as_ptr() as *const c_char, n, v, value.len(), flags) }
        }
        XattrTarget::Fd(fd) => {
            // SAFETY: arguments are live and NUL terminated.
            unsafe { fsetxattr(fd, n, v, value.len(), flags) }
        }
    };
    check(ret).map(|_| ())
}

/// `getxattr` family; an empty `buf` asks for the value size.
pub fn getxattr_host(target: XattrTarget, name: &[u8], buf: &mut [u8]) -> Result<usize, CInt> {
    let name = path_buffer(name);
    let n = name.as_ptr() as *const c_char;
    let v = buf.as_mut_ptr() as *mut c_void;
    let len = buf.len();
    // SAFETY: buf is live for len bytes; names and paths are NUL terminated.
    let ret = match target {
        XattrTarget::Path(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { getxattr(p.as_ptr() as *const c_char, n, v, len) }
        }
        XattrTarget::Link(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { lgetxattr(p.as_ptr() as *const c_char, n, v, len) }
        }
        XattrTarget::Fd(fd) => {
            // SAFETY: arguments are live and NUL terminated.
            unsafe { fgetxattr(fd, n, v, len) }
        }
    };
    if ret < 0 {
        Err(errno())
    } else {
        Ok(ret as usize)
    }
}

/// `listxattr` family; an empty `buf` asks for the list size.
pub fn listxattr_host(target: XattrTarget, buf: &mut [u8]) -> Result<usize, CInt> {
    let l = buf.as_mut_ptr() as *mut c_char;
    let len = buf.len();
    // SAFETY: buf is live for len bytes; paths are NUL terminated.
    let ret = match target {
        XattrTarget::Path(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { listxattr(p.as_ptr() as *const c_char, l, len) }
        }
        XattrTarget::Link(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { llistxattr(p.as_ptr() as *const c_char, l, len) }
        }
        XattrTarget::Fd(fd) => {
            // SAFETY: arguments are live and NUL terminated.
            unsafe { flistxattr(fd, l, len) }
        }
    };
    if ret < 0 {
        Err(errno())
    } else {
        Ok(ret as usize)
    }
}

pub fn removexattr_host(target: XattrTarget, name: &[u8]) -> Result<(), CInt> {
    let name = path_buffer(name);
    let n = name.as_ptr() as *const c_char;
    // SAFETY: names and paths are NUL terminated.
    let ret = match target {
        XattrTarget::Path(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { removexattr(p.as_ptr() as *const c_char, n) }
        }
        XattrTarget::Link(p) => {
            let p = path_buffer(p);
            // SAFETY: arguments are live and NUL terminated.
            unsafe { lremovexattr(p.as_ptr() as *const c_char, n) }
        }
        XattrTarget::Fd(fd) => {
            // SAFETY: arguments are live and NUL terminated.
            unsafe { fremovexattr(fd, n) }
        }
    };
    check(ret).map(|_| ())
}

/// Make a raw host system call and return the kernel's convention: the result, or the
/// negated errno.
///
/// # Safety
///
/// The caller is responsible for every pointer argument and for the effect of the call on
/// the process, exactly as with the system call itself.
pub unsafe fn raw_syscall(number: i64, args: [u64; 6]) -> i64 {
    // SAFETY: forwarded to the caller.
    let ret = unsafe {
        syscall(
            number as CLong,
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
        )
    };
    if ret == -1 {
        -i64::from(errno())
    } else {
        ret as i64
    }
}
