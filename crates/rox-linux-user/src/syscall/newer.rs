//! Passthrough and modelled syscalls outside the classic table: keys, fanotify, file handles,
//! clock adjustment, `sched_setattr`, `io_pgetevents`, the new mount API, `cachestat`, the
//! futex2 calls, `statmount`/`listmount`, the LSM self-attribute calls, the `*xattrat` family,
//! landlock, `file_getattr`/`file_setattr`, `listns`, the memory-policy stragglers and the
//! administrative calls an unprivileged kernel refuses.
//!
//! Every call forwards to the x86-64 host kernel through [`super::hostcall`] after copying the
//! guest buffers into host memory and translating guest descriptors and paths, so the host
//! kernel makes every permission decision (an unprivileged guest sees the same `EPERM` as on
//! a real arm64 machine). The structures these calls exchange have identical layouts on arm64
//! and x86-64 unless a function says otherwise.

use std::ffi::CString;

use rox_mem::{AddressSpace, PAGE_SIZE};

use super::hostcall::{raw, x86};
use super::{
    RETRY_IO, SyscallError, Syscalls, host, mempolicy, read_bytes, read_bytes_into, read_cstr,
    read_u32, read_u64, write_bytes, write_u32,
};
use crate::host::CInt;

/// Largest guest buffer a passthrough copies in one call.
const MAX_COPY: usize = 1 << 20;

/// futex2 flag bits (`FUTEX2_*`).
mod futex2 {
    pub const SIZE_MASK: u64 = 3;
    pub const SIZE_U32: u64 = 2;
    pub const NUMA: u64 = 4;
    pub const MPOL: u64 = 8;
    pub const PRIVATE: u64 = 128;
}

/// Classic futex operation codes used to express the futex2 calls.
mod futex_op {
    pub const CMP_REQUEUE: u64 = 4;
    pub const WAIT_BITSET: u64 = 9;
    pub const WAKE_BITSET: u64 = 10;
    pub const PRIVATE: u64 = 128;
    pub const CLOCK_REALTIME: u64 = 256;
}

/// A NUL-terminated copy of a guest byte string for a host call.
fn cstring(bytes: Vec<u8>) -> Result<CString, i32> {
    CString::new(bytes).map_err(|_| host::EINVAL)
}

impl Syscalls {
    /// Translate a guest descriptor argument that may also be `AT_FDCWD`.
    fn pt_dirfd(&self, guest: i32) -> Result<u64, i32> {
        Ok(self.host_dirfd(guest)? as i64 as u64)
    }

    /// Translate a guest descriptor that must name a host descriptor.
    fn pt_fd(&self, guest: i32) -> Result<u64, i32> {
        if self.fds.is_virtual(guest) {
            return Err(host::EINVAL);
        }
        Ok(self.fds.get(guest).ok_or(host::EBADF)? as i64 as u64)
    }

    /// Resolve `(dirfd, path)` for a host `*at` call: the sysroot translation and procfs
    /// classification of the ordinary path syscalls apply. A null path stays null.
    fn pt_path(
        &self,
        mem: &impl AddressSpace,
        dirfd: i32,
        path: u64,
    ) -> Result<(u64, Option<CString>), i32> {
        self.pt_path_follow(mem, dirfd, path, true)
    }

    /// [`Syscalls::pt_path`] with an explicit choice of following a final symbolic link (the
    /// calls whose flags ask for no-follow must not have rox resolve the link for them).
    fn pt_path_follow(
        &self,
        mem: &impl AddressSpace,
        dirfd: i32,
        path: u64,
        follow: bool,
    ) -> Result<(u64, Option<CString>), i32> {
        if path == 0 {
            return Ok((self.pt_dirfd(dirfd)?, None));
        }
        let (host_dirfd, bytes) = self.host_path_real(mem, dirfd, path, host::EINVAL, follow)?;
        Ok((host_dirfd as i64 as u64, Some(cstring(bytes)?)))
    }

    /// Install a descriptor the host just returned and give the guest its number.
    fn pt_install(&mut self, host_fd: u64, cloexec: bool) -> Result<u64, i32> {
        let host_fd = host_fd as CInt;
        match self.fds.install_with_flags(host_fd, 0, cloexec) {
            Ok(fd) => Ok(fd as u64),
            Err(errno) => {
                let _ = host::close_fd(host_fd);
                Err(errno)
            }
        }
    }

    /// An optional guest C string as a host argument (0 for a null pointer).
    fn pt_opt_str(mem: &impl AddressSpace, addr: u64) -> Result<Option<CString>, i32> {
        if addr == 0 {
            Ok(None)
        } else {
            Ok(Some(cstring(read_cstr(mem, addr)?)?))
        }
    }

    // ---------------------------------------------------------- tty ioctls

    /// The terminal ioctls the main dispatcher does not model, forwarded to the host: the
    /// pseudo-terminal master controls (`unlockpt`, `ptsname`, `TIOCGPTPEER`), packet mode,
    /// exclusive mode, breaks, flushes, queue sizes and `TIOCSWINSZ`. The generic ioctl numbers
    /// and the argument layouts are the same on arm64 and x86-64. Anything else is `ENOTTY`.
    pub(super) fn ioctl_extra(
        &mut self,
        mem: &mut impl AddressSpace,
        host_fd: CInt,
        request: u64,
        arg: u64,
    ) -> Result<u64, i32> {
        // Argument passed by value (or unused).
        const TCSBRK: u64 = 0x5409;
        const TCXONC: u64 = 0x540A;
        const TCFLSH: u64 = 0x540B;
        const TIOCEXCL: u64 = 0x540C;
        const TIOCNXCL: u64 = 0x540D;
        const TIOCSBRK: u64 = 0x5427;
        const TIOCCBRK: u64 = 0x5428;
        const TCSBRKP: u64 = 0x5425;
        // An int the caller passes in.
        const TIOCPKT: u64 = 0x5420;
        const TIOCSPTLCK: u64 = 0x4004_5431;
        // An int the kernel writes.
        const TIOCOUTQ: u64 = 0x5411;
        const FIONREAD: u64 = 0x541B;
        const TIOCGPTN: u64 = 0x8004_5430;
        const TIOCGPKT: u64 = 0x8004_5438;
        const TIOCGPTLCK: u64 = 0x8004_5439;
        const TIOCGEXCL: u64 = 0x8004_5440;
        // struct winsize in.
        const TIOCSWINSZ: u64 = 0x5414;
        // Open the peer: the argument is open(2) flags and the result a descriptor.
        const TIOCGPTPEER: u64 = 0x5441;
        let fd = host_fd as i64 as u64;
        match request & 0xffff_ffff {
            TCSBRK | TCXONC | TCFLSH | TIOCEXCL | TIOCNXCL | TIOCSBRK | TIOCCBRK | TCSBRKP => {
                raw(x86::IOCTL, [fd, request, arg, 0, 0, 0])
            }
            TIOCPKT | TIOCSPTLCK => {
                let value = read_bytes(mem, arg, 4)?;
                raw(x86::IOCTL, [fd, request, value.as_ptr() as u64, 0, 0, 0])
            }
            TIOCOUTQ | FIONREAD | TIOCGPTN | TIOCGPKT | TIOCGPTLCK | TIOCGEXCL => {
                let mut value = [0u8; 4];
                let ret = raw(
                    x86::IOCTL,
                    [fd, request, value.as_mut_ptr() as u64, 0, 0, 0],
                )?;
                write_bytes(mem, arg, &value)?;
                Ok(ret)
            }
            TIOCSWINSZ => {
                let winsize = read_bytes(mem, arg, 8)?;
                raw(x86::IOCTL, [fd, request, winsize.as_ptr() as u64, 0, 0, 0])
            }
            TIOCGPTPEER => {
                let flags = host::open_flags_to_host(arg as i32);
                let peer = raw(x86::IOCTL, [fd, request, flags as u32 as u64, 0, 0, 0])?;
                self.pt_install(peer, flags & host::O_CLOEXEC != 0)
            }
            _ => Err(host::ENOTTY),
        }
    }

    // ------------------------------------------------------------------ keys

    /// `add_key(2)`.
    pub(super) fn add_key(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let kind = cstring(read_cstr(mem, args[0])?)?;
        let desc = Self::pt_opt_str(mem, args[1])?;
        let len = args[3] as usize;
        if len > MAX_COPY {
            return Err(host::E2BIG);
        }
        let payload = if args[2] == 0 {
            None
        } else {
            Some(read_bytes(mem, args[2], len)?)
        };
        raw(
            x86::ADD_KEY,
            [
                kind.as_ptr() as u64,
                desc.as_ref().map_or(0, |s| s.as_ptr() as u64),
                payload.as_ref().map_or(0, |p| p.as_ptr() as u64),
                args[3],
                args[4],
                0,
            ],
        )
    }

    /// `request_key(2)`.
    pub(super) fn request_key(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let kind = cstring(read_cstr(mem, args[0])?)?;
        let desc = cstring(read_cstr(mem, args[1])?)?;
        let callout = Self::pt_opt_str(mem, args[2])?;
        raw(
            x86::REQUEST_KEY,
            [
                kind.as_ptr() as u64,
                desc.as_ptr() as u64,
                callout.as_ref().map_or(0, |s| s.as_ptr() as u64),
                args[3],
                0,
                0,
            ],
        )
    }

    /// `keyctl(2)`: the pointer-carrying operations copy their buffers; integer-only
    /// operations pass straight through. The public-key and Diffie-Hellman operations, whose
    /// parameter blocks embed further pointers, report `EOPNOTSUPP`.
    pub(super) fn keyctl(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const JOIN_SESSION_KEYRING: u64 = 1;
        const UPDATE: u64 = 2;
        const DESCRIBE: u64 = 6;
        const SEARCH: u64 = 10;
        const READ: u64 = 11;
        const INSTANTIATE: u64 = 12;
        const GET_SECURITY: u64 = 17;
        const INSTANTIATE_IOV: u64 = 20;
        const DH_COMPUTE: u64 = 23;
        const PKEY_VERIFY: u64 = 28;
        const RESTRICT_KEYRING: u64 = 29;
        const CAPABILITIES: u64 = 31;
        const WATCH_KEY: u64 = 32;
        let op = args[0];
        let call = |a: [u64; 5]| raw(x86::KEYCTL, [op, a[0], a[1], a[2], a[3], a[4]]);
        match op {
            JOIN_SESSION_KEYRING => {
                let name = Self::pt_opt_str(mem, args[1])?;
                call([name.as_ref().map_or(0, |s| s.as_ptr() as u64), 0, 0, 0, 0])
            }
            UPDATE | INSTANTIATE => {
                let len = args[3] as usize;
                if len > MAX_COPY {
                    return Err(host::EINVAL);
                }
                let payload = if args[2] == 0 {
                    None
                } else {
                    Some(read_bytes(mem, args[2], len)?)
                };
                call([
                    args[1],
                    payload.as_ref().map_or(0, |p| p.as_ptr() as u64),
                    args[3],
                    args[4],
                    0,
                ])
            }
            INSTANTIATE_IOV => {
                let count = args[3] as usize;
                if count > super::IOV_MAX {
                    return Err(host::EINVAL);
                }
                let mut payload = Vec::new();
                for index in 0..count {
                    let base = read_u64(mem, args[2] + index as u64 * 16)?;
                    let len = read_u64(mem, args[2] + index as u64 * 16 + 8)? as usize;
                    if payload.len() + len > MAX_COPY {
                        return Err(host::EINVAL);
                    }
                    payload.extend_from_slice(&read_bytes(mem, base, len)?);
                }
                // One host iovec covering the gathered payload is equivalent.
                let iov = [payload.as_ptr() as u64, payload.len() as u64];
                let (iov_ptr, iov_count) = if count == 0 {
                    (0, 0)
                } else {
                    (iov.as_ptr() as u64, 1)
                };
                call([args[1], iov_ptr, iov_count, args[4], 0])
            }
            DESCRIBE | READ | GET_SECURITY => {
                let len = (args[3] as usize).min(MAX_COPY);
                let mut buf = vec![0u8; if args[2] == 0 { 0 } else { len }];
                let ptr = if buf.is_empty() {
                    0
                } else {
                    buf.as_mut_ptr() as u64
                };
                let need = call([args[1], ptr, buf.len() as u64, 0, 0])?;
                if !buf.is_empty() {
                    let copied = (need as usize).min(buf.len());
                    write_bytes(mem, args[2], &buf[..copied])?;
                }
                Ok(need)
            }
            CAPABILITIES => {
                let len = (args[2] as usize).min(MAX_COPY);
                let mut buf = vec![0u8; if args[1] == 0 { 0 } else { len }];
                let ptr = if buf.is_empty() {
                    0
                } else {
                    buf.as_mut_ptr() as u64
                };
                let need = call([ptr, buf.len() as u64, 0, 0, 0])?;
                if !buf.is_empty() {
                    let copied = (need as usize).min(buf.len());
                    write_bytes(mem, args[1], &buf[..copied])?;
                }
                Ok(need)
            }
            SEARCH => {
                let kind = cstring(read_cstr(mem, args[2])?)?;
                let desc = cstring(read_cstr(mem, args[3])?)?;
                call([
                    args[1],
                    kind.as_ptr() as u64,
                    desc.as_ptr() as u64,
                    args[4],
                    0,
                ])
            }
            RESTRICT_KEYRING => {
                let kind = Self::pt_opt_str(mem, args[2])?;
                let restriction = Self::pt_opt_str(mem, args[3])?;
                call([
                    args[1],
                    kind.as_ref().map_or(0, |s| s.as_ptr() as u64),
                    restriction.as_ref().map_or(0, |s| s.as_ptr() as u64),
                    0,
                    0,
                ])
            }
            WATCH_KEY => {
                let fd = if args[2] as i32 == -1 {
                    u64::MAX
                } else {
                    self.pt_fd(args[2] as i32)?
                };
                call([args[1], fd, args[3], 0, 0])
            }
            DH_COMPUTE..=PKEY_VERIFY => Err(host::ENOTSUP),
            _ => call([args[1], args[2], args[3], args[4], 0]),
        }
    }

    // -------------------------------------------------------------- fanotify

    /// `fanotify_init(2)`: the event-file flags are open flags and are translated.
    pub(super) fn fanotify_init(&mut self, flags: u64, event_flags: u64) -> Result<u64, i32> {
        const FAN_CLOEXEC: u64 = 1;
        let event_flags = host::open_flags_to_host(event_flags as i32) as u32 as u64;
        let fd = raw(x86::FANOTIFY_INIT, [flags, event_flags, 0, 0, 0, 0])?;
        self.pt_install(fd, flags & FAN_CLOEXEC != 0)
    }

    /// `fanotify_mark(2)`.
    pub(super) fn fanotify_mark(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let fd = self.pt_fd(args[0] as i32)?;
        let (dirfd, path) = self.pt_path_follow(mem, args[3] as i32, args[4], args[1] & 4 == 0)?;
        raw(
            x86::FANOTIFY_MARK,
            [
                fd,
                args[1],
                args[2],
                dirfd,
                path.as_ref().map_or(0, |p| p.as_ptr() as u64),
                0,
            ],
        )
    }

    // ---------------------------------------------------------- file handles

    /// `name_to_handle_at(2)`.
    pub(super) fn name_to_handle_at(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const MAX_HANDLE_SZ: usize = 128;
        const AT_HANDLE_MNT_ID_UNIQUE: u64 = 1;
        let follow = args[4] & host::AT_SYMLINK_FOLLOW as u64 != 0;
        let (dirfd, path) = self.pt_path_follow(mem, args[0] as i32, args[1], follow)?;
        let path = path.ok_or(host::EFAULT)?;
        let handle_bytes = read_u32(mem, args[2])? as usize;
        let mut handle = vec![0u8; 8 + handle_bytes.min(MAX_HANDLE_SZ)];
        handle[..4].copy_from_slice(&(handle_bytes as u32).to_le_bytes());
        let mut mount_id = [0u8; 8];
        let result = raw(
            x86::NAME_TO_HANDLE_AT,
            [
                dirfd,
                path.as_ptr() as u64,
                handle.as_mut_ptr() as u64,
                mount_id.as_mut_ptr() as u64,
                args[4],
                0,
            ],
        );
        match result {
            Ok(value) => {
                let used = 8 + u32::from_le_bytes(handle[..4].try_into().unwrap()) as usize;
                write_bytes(mem, args[2], &handle[..used.min(handle.len())])?;
                let id_len = if args[4] & AT_HANDLE_MNT_ID_UNIQUE != 0 {
                    8
                } else {
                    4
                };
                write_bytes(mem, args[3], &mount_id[..id_len])?;
                Ok(value)
            }
            Err(host::EOVERFLOW) => {
                // The kernel reports the size it needs in handle_bytes.
                write_bytes(mem, args[2], &handle[..4])?;
                Err(host::EOVERFLOW)
            }
            Err(errno) => Err(errno),
        }
    }

    /// `open_by_handle_at(2)`.
    pub(super) fn open_by_handle_at(
        &mut self,
        mem: &mut impl AddressSpace,
        mount_fd: i32,
        handle_addr: u64,
        flags: i32,
    ) -> Result<u64, i32> {
        const MAX_HANDLE_SZ: usize = 128;
        let mount_fd = self.pt_dirfd(mount_fd)?;
        let handle_bytes = read_u32(mem, handle_addr)? as usize;
        if handle_bytes > MAX_HANDLE_SZ || handle_bytes == 0 {
            return Err(host::EINVAL);
        }
        let handle = read_bytes(mem, handle_addr, 8 + handle_bytes)?;
        let host_flags = host::open_flags_to_host(flags) as u32 as u64;
        let fd = raw(
            x86::OPEN_BY_HANDLE_AT,
            [mount_fd, handle.as_ptr() as u64, host_flags, 0, 0, 0],
        )?;
        self.pt_install(fd, flags & host::O_CLOEXEC != 0)
    }

    // ------------------------------------------------------- clock adjustment

    /// `adjtimex(2)` and `clock_adjtime(2)`: a read-only request (no mode bits, or the
    /// `ADJ_OFFSET_SS_READ` query) is answered by the host; any adjustment is refused with
    /// `EPERM`, so a guest can never steer the host clock.
    pub(super) fn adjtime(
        &mut self,
        mem: &mut impl AddressSpace,
        clock: Option<i32>,
        buf: u64,
    ) -> Result<u64, i32> {
        const TIMEX_SIZE: usize = 208;
        const ADJ_OFFSET_SS_READ: u32 = 0xa001;
        let mut timex = [0u8; TIMEX_SIZE];
        read_bytes_into(mem, buf, &mut timex)?;
        let modes = u32::from_le_bytes(timex[..4].try_into().unwrap());
        if modes != 0 && modes != ADJ_OFFSET_SS_READ {
            return Err(host::EPERM);
        }
        let state = match clock {
            None => raw(x86::ADJTIMEX, [timex.as_mut_ptr() as u64, 0, 0, 0, 0, 0])?,
            Some(clock) => {
                let clock = if clock < 0 && clock & 7 == 3 {
                    // A dynamic (posix clock) id encodes a descriptor: ((~fd) << 3) | 3.
                    let host_fd = self.pt_fd(!(clock >> 3))? as i32;
                    ((!host_fd) << 3) | 3
                } else {
                    clock
                };
                raw(
                    x86::CLOCK_ADJTIME,
                    [clock as i64 as u64, timex.as_mut_ptr() as u64, 0, 0, 0, 0],
                )?
            }
        };
        write_bytes(mem, buf, &timex)?;
        Ok(state)
    }

    // ------------------------------------------------------------ scheduling

    /// The host pid for a scheduling target: the caller itself is the host's 0.
    fn pt_sched_pid(&self, pid: i32) -> Result<u64, i32> {
        if pid < 0 {
            return Err(host::EINVAL);
        }
        if pid == 0 || pid as u32 == self.process.pid || pid as u32 == self.process.tid {
            return Ok(0);
        }
        Ok(pid as u64)
    }

    /// `sched_setattr(2)`.
    pub(super) fn sched_setattr(
        &mut self,
        mem: &mut impl AddressSpace,
        pid: i32,
        attr: u64,
        flags: u64,
    ) -> Result<u64, i32> {
        const VER0: usize = 48;
        if attr == 0 {
            return Err(host::EINVAL);
        }
        let pid = self.pt_sched_pid(pid)?;
        let size = read_u32(mem, attr)? as usize;
        let len = if size == 0 {
            VER0
        } else {
            size.clamp(VER0, PAGE_SIZE as usize)
        };
        let mut buf = read_bytes(mem, attr, len)?;
        let result = raw(
            x86::SCHED_SETATTR,
            [pid, buf.as_mut_ptr() as u64, flags, 0, 0, 0],
        );
        if result == Err(host::E2BIG) {
            // The kernel writes the size it supports back into the caller's structure.
            write_bytes(mem, attr, &buf[..4])?;
        }
        result
    }

    /// `sched_getattr(2)`: the guest buffer is copied in first so bytes the kernel does not
    /// write keep their contents.
    pub(super) fn sched_getattr(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const VER0: u64 = 48;
        let pid = self.pt_sched_pid(args[0] as i32)?;
        let size = args[2];
        if args[1] == 0 || !(VER0..=PAGE_SIZE).contains(&size) || args[3] != 0 {
            return Err(host::EINVAL);
        }
        let mut buf = read_bytes(mem, args[1], size as usize)?;
        raw(
            x86::SCHED_GETATTR,
            [pid, buf.as_mut_ptr() as u64, size, args[3], 0, 0],
        )?;
        write_bytes(mem, args[1], &buf)?;
        Ok(0)
    }

    // ------------------------------------------------------------- legacy AIO

    /// `io_pgetevents(2)`: `io_getevents` with a temporary signal mask, like `ppoll`.
    pub(super) fn io_pgetevents(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, SyscallError> {
        let mut mask = None;
        if args[5] != 0 {
            let set = read_u64(mem, args[5])?;
            let size = read_u64(mem, args[5] + 8)?;
            if set != 0 {
                if size != crate::signal::SIGSET_SIZE as u64 {
                    return Err(host::EINVAL.into());
                }
                mask = Some(read_u64(mem, set)?);
            }
        }
        let Some(mask) = mask else {
            return self.io_getevents(
                mem,
                args[0],
                args[1] as i64,
                args[2] as i64,
                args[3],
                args[4],
            );
        };
        let saved = self.mask_wait_base();
        self.process.signals.set_mask(mask);
        let result = self.io_getevents(
            mem,
            args[0],
            args[1] as i64,
            args[2] as i64,
            args[3],
            args[4],
        );
        let as_errno: Result<(), i32> = match &result {
            Ok(_) => Ok(()),
            Err(SyscallError::Errno(errno)) => Err(*errno),
            Err(SyscallError::Retry | SyscallError::Blocked) => Err(RETRY_IO),
            Err(_) => Ok(()),
        };
        self.finish_mask_wait(saved, &as_errno);
        result
    }

    // ------------------------------------------------------------ mount API

    /// `open_tree(2)` and `open_tree_attr(2)` (with a `struct mount_attr`).
    pub(super) fn open_tree(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
        with_attr: bool,
    ) -> Result<u64, i32> {
        const OPEN_TREE_CLOEXEC: u64 = 0o2000000;
        let (dirfd, path) = self.pt_path_follow(
            mem,
            args[0] as i32,
            args[1],
            args[2] & host::AT_SYMLINK_NOFOLLOW as u64 == 0,
        )?;
        let path = path.ok_or(host::EFAULT)?;
        let fd = if with_attr {
            let mut attr = self.pt_mount_attr(mem, args[3], args[4])?;
            raw(
                x86::OPEN_TREE_ATTR,
                [
                    dirfd,
                    path.as_ptr() as u64,
                    args[2],
                    attr.as_mut().map_or(0, |a| a.as_mut_ptr() as u64),
                    args[4],
                    0,
                ],
            )?
        } else {
            raw(
                x86::OPEN_TREE,
                [dirfd, path.as_ptr() as u64, args[2], 0, 0, 0],
            )?
        };
        self.pt_install(fd, args[2] & OPEN_TREE_CLOEXEC != 0)
    }

    /// Copy a guest `struct mount_attr`, translating the idmap user-namespace descriptor.
    fn pt_mount_attr(
        &self,
        mem: &impl AddressSpace,
        addr: u64,
        size: u64,
    ) -> Result<Option<Vec<u8>>, i32> {
        const VER0: u64 = 32;
        const MOUNT_ATTR_IDMAP: u64 = 0x0010_0000;
        if addr == 0 {
            return Ok(None);
        }
        if !(VER0..=PAGE_SIZE).contains(&size) {
            return Err(host::EINVAL);
        }
        let mut attr = read_bytes(mem, addr, size as usize)?;
        let set = u64::from_le_bytes(attr[..8].try_into().unwrap());
        if set & MOUNT_ATTR_IDMAP != 0 {
            let guest = u64::from_le_bytes(attr[24..32].try_into().unwrap());
            let host_fd = self.pt_fd(guest as i32)?;
            attr[24..32].copy_from_slice(&host_fd.to_le_bytes());
        }
        Ok(Some(attr))
    }

    /// `move_mount(2)`.
    pub(super) fn move_mount(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let (from_fd, from) = self.pt_path(mem, args[0] as i32, args[1])?;
        let (to_fd, to) = self.pt_path(mem, args[2] as i32, args[3])?;
        raw(
            x86::MOVE_MOUNT,
            [
                from_fd,
                from.as_ref().map_or(0, |p| p.as_ptr() as u64),
                to_fd,
                to.as_ref().map_or(0, |p| p.as_ptr() as u64),
                args[4],
                0,
            ],
        )
    }

    /// `fsopen(2)`.
    pub(super) fn fsopen(
        &mut self,
        mem: &mut impl AddressSpace,
        name: u64,
        flags: u64,
    ) -> Result<u64, i32> {
        const FSOPEN_CLOEXEC: u64 = 1;
        let name = cstring(read_cstr(mem, name)?)?;
        let fd = raw(x86::FSOPEN, [name.as_ptr() as u64, flags, 0, 0, 0, 0])?;
        self.pt_install(fd, flags & FSOPEN_CLOEXEC != 0)
    }

    /// `fsconfig(2)`: the value argument is a string, a binary blob, a path or a descriptor
    /// depending on the command.
    pub(super) fn fsconfig(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const SET_STRING: u64 = 1;
        const SET_BINARY: u64 = 2;
        const SET_PATH: u64 = 3;
        const SET_PATH_EMPTY: u64 = 4;
        const SET_FD: u64 = 5;
        let fd = self.pt_fd(args[0] as i32)?;
        let cmd = args[1];
        let key = Self::pt_opt_str(mem, args[2])?;
        let key_ptr = key.as_ref().map_or(0, |k| k.as_ptr() as u64);
        let mut value_buf: Vec<u8> = Vec::new();
        let (value, aux) = match cmd {
            SET_STRING => {
                if args[3] != 0 {
                    value_buf = cstring(read_cstr(mem, args[3])?)?.into_bytes_with_nul();
                }
                (value_buf.as_ptr() as u64, args[4])
            }
            SET_BINARY => {
                let len = args[4] as usize;
                if len > MAX_COPY {
                    return Err(host::EINVAL);
                }
                if args[3] != 0 {
                    value_buf = read_bytes(mem, args[3], len)?;
                }
                (value_buf.as_ptr() as u64, args[4])
            }
            SET_PATH | SET_PATH_EMPTY => {
                let (dirfd, path) = self.pt_path(mem, args[4] as i32, args[3])?;
                if let Some(path) = path {
                    value_buf = path.into_bytes_with_nul();
                }
                (value_buf.as_ptr() as u64, dirfd)
            }
            SET_FD => (args[3], self.pt_fd(args[4] as i32)?),
            _ => (args[3], args[4]),
        };
        let value = if value_buf.is_empty()
            && matches!(cmd, SET_STRING | SET_BINARY | SET_PATH | SET_PATH_EMPTY)
        {
            0
        } else {
            value
        };
        raw(x86::FSCONFIG, [fd, cmd, key_ptr, value, aux, 0])
    }

    /// `fsmount(2)`.
    pub(super) fn fsmount(&mut self, fs_fd: i32, flags: u64, attrs: u64) -> Result<u64, i32> {
        const FSMOUNT_CLOEXEC: u64 = 1;
        let fs_fd = self.pt_fd(fs_fd)?;
        let fd = raw(x86::FSMOUNT, [fs_fd, flags, attrs, 0, 0, 0])?;
        self.pt_install(fd, flags & FSMOUNT_CLOEXEC != 0)
    }

    /// `fspick(2)`.
    pub(super) fn fspick(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const FSPICK_CLOEXEC: u64 = 1;
        let (dirfd, path) = self.pt_path(mem, args[0] as i32, args[1])?;
        let path = path.ok_or(host::EFAULT)?;
        let fd = raw(x86::FSPICK, [dirfd, path.as_ptr() as u64, args[2], 0, 0, 0])?;
        self.pt_install(fd, args[2] & FSPICK_CLOEXEC != 0)
    }

    /// `mount_setattr(2)`.
    pub(super) fn mount_setattr(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let (dirfd, path) = self.pt_path_follow(
            mem,
            args[0] as i32,
            args[1],
            args[2] & host::AT_SYMLINK_NOFOLLOW as u64 == 0,
        )?;
        let path = path.ok_or(host::EFAULT)?;
        let mut attr = self.pt_mount_attr(mem, args[3], args[4])?;
        raw(
            x86::MOUNT_SETATTR,
            [
                dirfd,
                path.as_ptr() as u64,
                args[2],
                attr.as_mut().map_or(0, |a| a.as_mut_ptr() as u64),
                args[4],
                0,
            ],
        )
    }

    /// `mount(2)`: source and target are paths (the source only for filesystems that take a
    /// device), and the data block is copied as a page-bounded string.
    pub(super) fn mount(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        // Only an absolute source names a file (a block device or a bind source); "tmpfs",
        // "none" or "server:/export" are passed as they are.
        let source = match Self::pt_opt_str(mem, args[0])? {
            Some(raw) if raw.as_bytes().starts_with(b"/") => {
                self.pt_path(mem, host::AT_FDCWD, args[0])?.1
            }
            other => other,
        };
        let (_, target) = self.pt_path(mem, host::AT_FDCWD, args[1])?;
        let target = target.ok_or(host::EFAULT)?;
        let fstype = Self::pt_opt_str(mem, args[2])?;
        let data = if args[4] == 0 {
            None
        } else {
            let mut page = vec![0u8; PAGE_SIZE as usize];
            // The kernel copies up to a page and tolerates a fault past the string's end.
            for (index, byte) in page.iter_mut().enumerate() {
                match read_bytes(mem, args[4] + index as u64, 1) {
                    Ok(b) => *byte = b[0],
                    Err(_) if index > 0 => break,
                    Err(errno) => return Err(errno),
                }
                if *byte == 0 {
                    break;
                }
            }
            Some(page)
        };
        // SYS_MOUNT on x86-64 is 165.
        raw(
            165,
            [
                source.as_ref().map_or(0, |s| s.as_ptr() as u64),
                target.as_ptr() as u64,
                fstype.as_ref().map_or(0, |s| s.as_ptr() as u64),
                args[3],
                data.as_ref().map_or(0, |d| d.as_ptr() as u64),
                0,
            ],
        )
    }

    /// `umount2(2)`, `swapon(2)`, `swapoff(2)`, `acct(2)` and `pivot_root(2)`: path calls that
    /// the host kernel decides (an unprivileged guest gets `EPERM`).
    pub(super) fn path_admin(
        &mut self,
        mem: &mut impl AddressSpace,
        host_nr: i64,
        args: [u64; 6],
        two_paths: bool,
    ) -> Result<u64, i32> {
        let (_, first) = self.pt_path(mem, host::AT_FDCWD, args[0])?;
        let first_ptr = first.as_ref().map_or(0, |p| p.as_ptr() as u64);
        if two_paths {
            let (_, second) = self.pt_path(mem, host::AT_FDCWD, args[1])?;
            let second = second.ok_or(host::EFAULT)?;
            raw(host_nr, [first_ptr, second.as_ptr() as u64, 0, 0, 0, 0])
        } else {
            raw(host_nr, [first_ptr, args[1], 0, 0, 0, 0])
        }
    }

    /// `settimeofday(2)`: the host decides (an unprivileged guest gets `EPERM`).
    pub(super) fn settimeofday(
        &mut self,
        mem: &mut impl AddressSpace,
        tv: u64,
        tz: u64,
    ) -> Result<u64, i32> {
        let tv_buf = if tv == 0 {
            None
        } else {
            Some(read_bytes(mem, tv, 16)?)
        };
        let tz_buf = if tz == 0 {
            None
        } else {
            Some(read_bytes(mem, tz, 8)?)
        };
        raw(
            x86::SETTIMEOFDAY,
            [
                tv_buf.as_ref().map_or(0, |b| b.as_ptr() as u64),
                tz_buf.as_ref().map_or(0, |b| b.as_ptr() as u64),
                0,
                0,
                0,
                0,
            ],
        )
    }

    // -------------------------------------------------------------- cachestat

    /// `cachestat(2)`.
    pub(super) fn cachestat(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let fd = self.pt_fd(args[0] as i32)?;
        let range = read_bytes(mem, args[1], 16)?;
        let mut out = [0u8; 40];
        raw(
            x86::CACHESTAT,
            [
                fd,
                range.as_ptr() as u64,
                out.as_mut_ptr() as u64,
                args[3],
                0,
                0,
            ],
        )?;
        write_bytes(mem, args[2], &out)?;
        Ok(0)
    }

    // ----------------------------------------------------------------- futex2

    /// Validate futex2 flags and return the classic private-op bit.
    fn futex2_private(flags: u64) -> Result<u64, i32> {
        if flags & !(futex2::SIZE_MASK | futex2::NUMA | futex2::MPOL | futex2::PRIVATE) != 0 {
            return Err(host::EINVAL);
        }
        // Only 32-bit futexes exist, and this single-node machine has no NUMA futexes.
        if flags & futex2::SIZE_MASK != futex2::SIZE_U32
            || flags & (futex2::NUMA | futex2::MPOL) != 0
        {
            return Err(host::EINVAL);
        }
        Ok(if flags & futex2::PRIVATE != 0 {
            futex_op::PRIVATE
        } else {
            0
        })
    }

    /// `futex_wake(2)`: `FUTEX_WAKE_BITSET` on the existing futex machinery.
    pub(super) fn futex_wake(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, SyscallError> {
        let private = Self::futex2_private(args[3])?;
        let mask = args[1] & 0xffff_ffff;
        if args[1] > u64::from(u32::MAX) || mask == 0 {
            return Err(host::EINVAL.into());
        }
        let count = (args[2] as i64).clamp(0, i32::MAX as i64) as u64;
        self.futex(
            mem,
            [args[0], futex_op::WAKE_BITSET | private, count, 0, 0, mask],
        )
    }

    /// `futex_wait(2)`: `FUTEX_WAIT_BITSET` with an absolute timeout on the chosen clock.
    pub(super) fn futex_wait(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, SyscallError> {
        let private = Self::futex2_private(args[3])?;
        let mask = args[2];
        if mask > u64::from(u32::MAX) || mask == 0 || args[1] > u64::from(u32::MAX) {
            return Err(host::EINVAL.into());
        }
        let clock = match args[5] {
            0 => futex_op::CLOCK_REALTIME,
            1 => 0,
            _ if args[4] == 0 => 0,
            _ => return Err(host::EINVAL.into()),
        };
        self.futex(
            mem,
            [
                args[0],
                futex_op::WAIT_BITSET | private | clock,
                args[1],
                args[4],
                0,
                mask,
            ],
        )
    }

    /// `futex_requeue(2)`: `FUTEX_CMP_REQUEUE` between the two `futex_waitv` entries.
    pub(super) fn futex_requeue(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, SyscallError> {
        if args[1] != 0 {
            return Err(host::EINVAL.into());
        }
        let mut waiters = [0u8; 48];
        read_bytes_into(mem, args[0], &mut waiters)?;
        let field =
            |offset: usize| u64::from_le_bytes(waiters[offset..offset + 8].try_into().unwrap());
        let (val, uaddr, flags0) = (field(0), field(8), field(16) & 0xffff_ffff);
        let (uaddr2, flags1) = (field(32), field(40) & 0xffff_ffff);
        if field(16) >> 32 != 0 || field(40) >> 32 != 0 {
            return Err(host::EINVAL.into());
        }
        let private = Self::futex2_private(flags0)?;
        if Self::futex2_private(flags1)? != private {
            return Err(host::EINVAL.into());
        }
        let nr_wake = (args[2] as i32).max(0) as u64;
        let nr_requeue = args[3] as i32;
        if nr_requeue < 0 {
            return Err(host::EINVAL.into());
        }
        self.futex(
            mem,
            [
                uaddr,
                futex_op::CMP_REQUEUE | private,
                nr_wake,
                nr_requeue as u64,
                uaddr2,
                val,
            ],
        )
    }

    // ------------------------------------------------- statmount / listmount

    /// `statmount(2)`: the result buffer stores string offsets relative to itself, so it is
    /// position independent and copied out as is.
    pub(super) fn statmount(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let req = self.pt_sized_struct(mem, args[0], 24)?;
        let len = (args[2] as usize).min(MAX_COPY);
        let mut buf = vec![0u8; len];
        raw(
            x86::STATMOUNT,
            [
                req.as_ptr() as u64,
                buf.as_mut_ptr() as u64,
                len as u64,
                args[3],
                0,
                0,
            ],
        )?;
        // struct statmount begins with the number of bytes the kernel filled in.
        let used = u32::from_le_bytes(buf[..4.min(len)].try_into().unwrap_or([0; 4])) as usize;
        write_bytes(mem, args[1], &buf[..used.clamp(len.min(4), len)])?;
        Ok(0)
    }

    /// `listmount(2)`.
    pub(super) fn listmount(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let req = self.pt_sized_struct(mem, args[0], 24)?;
        let count = (args[2] as usize).min(MAX_COPY / 8);
        let mut ids = vec![0u64; count];
        let n = raw(
            x86::LISTMOUNT,
            [
                req.as_ptr() as u64,
                ids.as_mut_ptr() as u64,
                count as u64,
                args[3],
                0,
                0,
            ],
        )? as usize;
        let bytes: Vec<u8> = ids[..n.min(count)]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        write_bytes(mem, args[1], &bytes)?;
        Ok(n as u64)
    }

    /// `listns(2)`.
    pub(super) fn listns(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let req = self.pt_sized_struct(mem, args[0], 32)?;
        let count = (args[2] as usize).min(MAX_COPY / 8);
        let mut ids = vec![0u64; count];
        let ptr = if args[1] == 0 {
            0
        } else {
            ids.as_mut_ptr() as u64
        };
        let n = raw(
            x86::LISTNS,
            [req.as_ptr() as u64, ptr, count as u64, args[3], 0, 0],
        )? as usize;
        if args[1] != 0 {
            let bytes: Vec<u8> = ids[..n.min(count)]
                .iter()
                .flat_map(|id| id.to_le_bytes())
                .collect();
            write_bytes(mem, args[1], &bytes)?;
        }
        Ok(n as u64)
    }

    /// Copy a request structure whose first `u32` is its own size (at least `min`).
    fn pt_sized_struct(
        &self,
        mem: &impl AddressSpace,
        addr: u64,
        min: usize,
    ) -> Result<Vec<u8>, i32> {
        let size = read_u32(mem, addr)? as usize;
        if size < min || size > PAGE_SIZE as usize {
            return Err(host::EINVAL);
        }
        read_bytes(mem, addr, size)
    }

    // -------------------------------------------------------------- LSM attrs

    /// `lsm_get_self_attr(2)` and `lsm_list_modules(2)`: an output buffer whose size is
    /// passed by reference and updated by the kernel.
    pub(super) fn lsm_get(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
        list: bool,
    ) -> Result<u64, i32> {
        let (buf_addr, size_addr) = if list {
            (args[0], args[1])
        } else {
            (args[1], args[2])
        };
        let size = read_u32(mem, size_addr)? as usize;
        let mut buf = vec![0u8; if buf_addr == 0 { 0 } else { size.min(MAX_COPY) }];
        let mut host_size = (buf.len() as u32).to_le_bytes();
        if buf_addr == 0 {
            host_size = (size as u32).to_le_bytes();
        }
        let buf_ptr = if buf_addr == 0 {
            0
        } else {
            buf.as_mut_ptr() as u64
        };
        let result = if list {
            raw(
                x86::LSM_LIST_MODULES,
                [buf_ptr, host_size.as_mut_ptr() as u64, args[2], 0, 0, 0],
            )
        } else {
            raw(
                x86::LSM_GET_SELF_ATTR,
                [
                    args[0],
                    buf_ptr,
                    host_size.as_mut_ptr() as u64,
                    args[3],
                    0,
                    0,
                ],
            )
        };
        if matches!(result, Ok(_) | Err(host::E2BIG)) {
            write_bytes(mem, size_addr, &host_size)?;
        }
        let value = result?;
        let used = (u32::from_le_bytes(host_size) as usize).min(buf.len());
        if buf_addr != 0 {
            write_bytes(mem, buf_addr, &buf[..used])?;
        }
        Ok(value)
    }

    /// `lsm_set_self_attr(2)`.
    pub(super) fn lsm_set(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let size = (args[2] as usize).min(MAX_COPY);
        let buf = read_bytes(mem, args[1], size)?;
        raw(
            x86::LSM_SET_SELF_ATTR,
            [args[0], buf.as_ptr() as u64, args[2], args[3], 0, 0],
        )
    }

    // ------------------------------------------------------------- xattrat

    /// `setxattrat`/`getxattrat`/`listxattrat`/`removexattrat` (463-466).
    ///
    /// `struct xattr_args` carries a value pointer, which is replaced by a host buffer.
    pub(super) fn xattrat(
        &mut self,
        mem: &mut impl AddressSpace,
        number: u64,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const XATTR_SIZE_MAX: usize = 65536;
        let (dirfd, path) = self.pt_path_follow(
            mem,
            args[0] as i32,
            args[1],
            args[2] & host::AT_SYMLINK_NOFOLLOW as u64 == 0,
        )?;
        let path_ptr = path.as_ref().map_or(0, |p| p.as_ptr() as u64);
        match number {
            super::nr::LISTXATTRAT => {
                let len = (args[4] as usize).min(XATTR_SIZE_MAX);
                let mut buf = vec![0u8; if args[3] == 0 { 0 } else { len }];
                let ptr = if buf.is_empty() {
                    0
                } else {
                    buf.as_mut_ptr() as u64
                };
                let n = raw(
                    x86::LISTXATTRAT,
                    [dirfd, path_ptr, args[2], ptr, buf.len() as u64, 0],
                )? as usize;
                if !buf.is_empty() {
                    write_bytes(mem, args[3], &buf[..n.min(buf.len())])?;
                }
                Ok(n as u64)
            }
            super::nr::REMOVEXATTRAT => {
                let name = cstring(read_cstr(mem, args[3])?)?;
                raw(
                    x86::REMOVEXATTRAT,
                    [dirfd, path_ptr, args[2], name.as_ptr() as u64, 0, 0],
                )
            }
            _ => {
                let name = cstring(read_cstr(mem, args[3])?)?;
                if args[5] < 16 || args[5] > PAGE_SIZE {
                    return Err(host::EINVAL);
                }
                let mut xargs = read_bytes(mem, args[4], args[5] as usize)?;
                let value_addr = u64::from_le_bytes(xargs[..8].try_into().unwrap());
                let size = u32::from_le_bytes(xargs[8..12].try_into().unwrap()) as usize;
                if size > XATTR_SIZE_MAX {
                    return Err(host::E2BIG);
                }
                let get = number == super::nr::GETXATTRAT;
                let mut value = if value_addr == 0 {
                    Vec::new()
                } else if get {
                    vec![0u8; size]
                } else {
                    read_bytes(mem, value_addr, size)?
                };
                let host_value = if value_addr == 0 {
                    0
                } else {
                    value.as_mut_ptr() as u64
                };
                xargs[..8].copy_from_slice(&host_value.to_le_bytes());
                let host_nr = if get {
                    x86::GETXATTRAT
                } else {
                    x86::SETXATTRAT
                };
                let n = raw(
                    host_nr,
                    [
                        dirfd,
                        path_ptr,
                        args[2],
                        name.as_ptr() as u64,
                        xargs.as_mut_ptr() as u64,
                        args[5],
                    ],
                )?;
                if get && value_addr != 0 {
                    write_bytes(mem, value_addr, &value[..(n as usize).min(value.len())])?;
                }
                Ok(n)
            }
        }
    }

    /// `file_getattr(2)` / `file_setattr(2)`: `struct file_attr` is copied both ways.
    pub(super) fn file_attr(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
        set: bool,
    ) -> Result<u64, i32> {
        let (dirfd, path) = self.pt_path_follow(
            mem,
            args[0] as i32,
            args[1],
            args[4] & host::AT_SYMLINK_NOFOLLOW as u64 == 0,
        )?;
        let path_ptr = path.as_ref().map_or(0, |p| p.as_ptr() as u64);
        let size = args[3];
        if size > PAGE_SIZE {
            return Err(host::E2BIG);
        }
        let mut attr = if args[2] == 0 {
            Vec::new()
        } else {
            read_bytes(mem, args[2], size as usize)?
        };
        let attr_ptr = if args[2] == 0 {
            0
        } else {
            attr.as_mut_ptr() as u64
        };
        let host_nr = if set {
            x86::FILE_SETATTR
        } else {
            x86::FILE_GETATTR
        };
        let value = raw(host_nr, [dirfd, path_ptr, attr_ptr, size, args[4], 0])?;
        if !set && args[2] != 0 {
            write_bytes(mem, args[2], &attr)?;
        }
        Ok(value)
    }

    // ------------------------------------------------------------- landlock

    /// `landlock_create_ruleset(2)`.
    pub(super) fn landlock_create_ruleset(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        if args[1] > PAGE_SIZE {
            return Err(host::E2BIG);
        }
        let attr = if args[0] == 0 {
            None
        } else {
            Some(read_bytes(mem, args[0], args[1] as usize)?)
        };
        let value = raw(
            x86::LANDLOCK_CREATE_RULESET,
            [
                attr.as_ref().map_or(0, |a| a.as_ptr() as u64),
                args[1],
                args[2],
                0,
                0,
                0,
            ],
        )?;
        if attr.is_none() || args[2] != 0 {
            // A version or errata query returns a number, not a descriptor.
            return Ok(value);
        }
        // Landlock descriptors are always close-on-exec.
        self.pt_install(value, true)
    }

    /// `landlock_add_rule(2)`: a path-beneath rule names a parent descriptor.
    pub(super) fn landlock_add_rule(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const PATH_BENEATH: u64 = 1;
        const NET_PORT: u64 = 2;
        let ruleset = self.pt_fd(args[0] as i32)?;
        let mut attr = match args[1] {
            PATH_BENEATH => {
                let mut attr = read_bytes(mem, args[2], 12)?;
                let guest = i32::from_le_bytes(attr[8..12].try_into().unwrap());
                let host_fd = self.pt_fd(guest)? as i32;
                attr[8..12].copy_from_slice(&host_fd.to_le_bytes());
                attr
            }
            NET_PORT => read_bytes(mem, args[2], 16)?,
            _ => return Err(host::EINVAL),
        };
        raw(
            x86::LANDLOCK_ADD_RULE,
            [ruleset, args[1], attr.as_mut_ptr() as u64, args[3], 0, 0],
        )
    }

    /// `landlock_restrict_self(2)`.
    pub(super) fn landlock_restrict_self(&mut self, fd: i32, flags: u64) -> Result<u64, i32> {
        let host_fd = if fd == -1 { u64::MAX } else { self.pt_fd(fd)? };
        raw(x86::LANDLOCK_RESTRICT_SELF, [host_fd, flags, 0, 0, 0, 0])
    }

    // ------------------------------------------------------ memory policy

    /// `mbind(2)` on the single-node machine: validated like the kernel, no effect.
    pub(super) fn mbind(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const MF_VALID: u64 = 1 | 2 | 4;
        let (start, len, mode) = (args[0], args[1], args[2] as u32);
        if start & (PAGE_SIZE - 1) != 0 || args[5] & !MF_VALID != 0 {
            return Err(host::EINVAL);
        }
        let flags = u64::from(mode & mempolicy::MODE_FLAGS as u32);
        let bare = (mode & !(mempolicy::MODE_FLAGS as u32)) as i32;
        if bare >= mempolicy::MAX
            || flags & mempolicy::F_NUMA_BALANCING != 0 && bare != mempolicy::BIND
        {
            return Err(host::EINVAL);
        }
        let nodes = self.read_mempolicy_nodes(mem, args[3], args[4])?;
        match bare {
            mempolicy::DEFAULT | mempolicy::LOCAL if nodes != 0 => return Err(host::EINVAL),
            mempolicy::BIND | mempolicy::INTERLEAVE if nodes == 0 => return Err(host::EINVAL),
            _ => {}
        }
        let Some(len) = rox_mem::page_len(len) else {
            return Err(host::EINVAL);
        };
        if len == 0 {
            return Ok(0);
        }
        let end = start.checked_add(len).ok_or(host::EINVAL)?;
        if !Self::range_mapped(mem, start, end) {
            return Err(host::EFAULT);
        }
        Ok(0)
    }

    /// `migrate_pages(2)`: every page already lives on the only node.
    pub(super) fn migrate_pages(&mut self, pid: i32) -> Result<u64, i32> {
        if pid < 0 {
            return Err(host::EINVAL);
        }
        if pid != 0 && pid as u32 != self.process.pid {
            return Err(host::ESRCH);
        }
        Ok(0)
    }

    /// `move_pages(2)`: a query reports node 0 for each mapped page; a move to node 0 is a
    /// no-op and any other node is `-ENODEV` in the status array.
    pub(super) fn move_pages(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const MPOL_MF_MOVE: u64 = 2;
        const MPOL_MF_MOVE_ALL: u64 = 4;
        let pid = args[0] as i32;
        if pid != 0 && pid as u32 != self.process.pid {
            return Err(host::ESRCH);
        }
        if args[5] & !(MPOL_MF_MOVE | MPOL_MF_MOVE_ALL) != 0 {
            return Err(host::EINVAL);
        }
        if args[5] & MPOL_MF_MOVE_ALL != 0 {
            return Err(host::EPERM);
        }
        let count = args[1] as usize;
        if count > MAX_COPY {
            return Err(host::E2BIG);
        }
        for index in 0..count {
            let page = read_u64(mem, args[2] + index as u64 * 8)?;
            let status: i32 = if !mem.is_mapped(page) {
                -host::EFAULT
            } else if args[3] != 0 {
                let node = read_u32(mem, args[3] + index as u64 * 4)? as i32;
                if node == 0 { 0 } else { -host::ENODEV }
            } else {
                0
            };
            write_u32(mem, args[4] + index as u64 * 4, status as u32)?;
        }
        Ok(0)
    }

    /// `set_mempolicy_home_node(2)`: no VMA carries a bind policy here, so a valid request
    /// changes nothing, as the kernel skips VMAs without a policy.
    pub(super) fn set_mempolicy_home_node(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let (start, len, node, flags) = (args[0], args[1], args[2], args[3]);
        if start & (PAGE_SIZE - 1) != 0 || flags != 0 || node >= mempolicy::NR_NODE_IDS {
            return Err(host::EINVAL);
        }
        let Some(len) = rox_mem::page_len(len) else {
            return Err(host::EINVAL);
        };
        let end = start.checked_add(len).ok_or(host::EINVAL)?;
        if len != 0 && !Self::range_mapped(mem, start, end) {
            return Err(host::ENOMEM);
        }
        Ok(0)
    }

    /// `mlock2(2)`: `mlock` with the `MLOCK_ONFAULT` flag.
    pub(super) fn mlock2(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        const MLOCK_ONFAULT: u64 = 1;
        if args[2] & !MLOCK_ONFAULT != 0 {
            return Err(host::EINVAL);
        }
        self.mlock(mem, args[0], args[1], true)
    }

    /// `process_mrelease(2)`: only a process that is already being killed can be reaped
    /// early, and no live pidfd target here is in that state.
    pub(super) fn process_mrelease(&mut self, pidfd: i32, flags: u64) -> Result<u64, i32> {
        if flags != 0 {
            return Err(host::EINVAL);
        }
        match self.fds.object(pidfd) {
            Some(crate::vfs::Object::Pidfd(_)) => Err(host::EINVAL),
            Some(_) => Err(host::EBADF),
            None if self.fds.contains(pidfd) => Err(host::EBADF),
            None => Err(host::EBADF),
        }
    }
}
