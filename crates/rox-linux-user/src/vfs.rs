//! Descriptor objects that are not host files: signalfds, epoll instances and emulated procfs
//! files and directories.
//!
//! A guest descriptor is either a host descriptor (everything opened on the real filesystem,
//! plus eventfds, timerfds and memfds, which the host implements) or one of the objects here.
//! An object carries no host descriptor, so every read, write, getdents, fstat and readiness
//! query has to be served by the syscall layer. This module holds the state plus the small
//! pure operations; syscall.rs does the guest-memory part.

use crate::host;

/// EPOLLIN: data may be read.
pub const EPOLLIN: u32 = 0x001;
/// EPOLLPRI: urgent data is available.
pub const EPOLLPRI: u32 = 0x002;
/// EPOLLOUT: data may be written.
pub const EPOLLOUT: u32 = 0x004;
/// EPOLLERR: an error condition exists.
pub const EPOLLERR: u32 = 0x008;
/// EPOLLHUP: the peer hung up.
pub const EPOLLHUP: u32 = 0x010;
/// EPOLLRDNORM: normal data may be read.
pub const EPOLLRDNORM: u32 = 0x040;
/// EPOLLRDBAND: priority data may be read.
pub const EPOLLRDBAND: u32 = 0x080;
/// EPOLLWRNORM: normal data may be written.
pub const EPOLLWRNORM: u32 = 0x100;
/// EPOLLWRBAND: priority data may be written.
pub const EPOLLWRBAND: u32 = 0x200;
/// EPOLLMSG: a message is available.
pub const EPOLLMSG: u32 = 0x400;
/// EPOLLRDHUP: the peer closed its writing side.
pub const EPOLLRDHUP: u32 = 0x2000;
/// EPOLLEXCLUSIVE: wake only one waiter (accepted and ignored: one guest CPU).
pub const EPOLLEXCLUSIVE: u32 = 0x1000_0000;
/// EPOLLWAKEUP: keep the system awake while ready (ignored).
pub const EPOLLWAKEUP: u32 = 0x2000_0000;
/// EPOLLONESHOT: disable the registration after one report; EPOLL_CTL_MOD rearms it.
pub const EPOLLONESHOT: u32 = 0x4000_0000;
/// EPOLLET: report a transition into readiness instead of every ready poll.
pub const EPOLLET: u32 = 0x8000_0000;

/// EPOLL_CTL_ADD.
pub const EPOLL_CTL_ADD: i32 = 1;
/// EPOLL_CTL_DEL.
pub const EPOLL_CTL_DEL: i32 = 2;
/// EPOLL_CTL_MOD.
pub const EPOLL_CTL_MOD: i32 = 3;

// The inotify(7) event and control bits. The values are the architecture-independent ones the
// kernel ABI defines, and IN_NONBLOCK/IN_CLOEXEC are O_NONBLOCK/O_CLOEXEC, so they pass through
// to the host instance unchanged.
/// IN_ACCESS: a watched file was read.
pub const IN_ACCESS: u32 = 0x0000_0001;
/// IN_MODIFY: a watched file was written.
pub const IN_MODIFY: u32 = 0x0000_0002;
/// IN_ATTRIB: metadata changed.
pub const IN_ATTRIB: u32 = 0x0000_0004;
/// IN_CLOSE_WRITE: a watched file opened for writing was closed.
pub const IN_CLOSE_WRITE: u32 = 0x0000_0008;
/// IN_CLOSE_NOWRITE: a watched file opened read-only was closed.
pub const IN_CLOSE_NOWRITE: u32 = 0x0000_0010;
/// IN_OPEN: a watched file was opened.
pub const IN_OPEN: u32 = 0x0000_0020;
/// IN_MOVED_FROM: a file was moved away from a watched directory.
pub const IN_MOVED_FROM: u32 = 0x0000_0040;
/// IN_MOVED_TO: a file was moved into a watched directory.
pub const IN_MOVED_TO: u32 = 0x0000_0080;
/// IN_CREATE: a file was created in a watched directory.
pub const IN_CREATE: u32 = 0x0000_0100;
/// IN_DELETE: a file was deleted from a watched directory.
pub const IN_DELETE: u32 = 0x0000_0200;
/// IN_DELETE_SELF: the watched object itself was deleted.
pub const IN_DELETE_SELF: u32 = 0x0000_0400;
/// IN_MOVE_SELF: the watched object itself was moved.
pub const IN_MOVE_SELF: u32 = 0x0000_0800;
/// IN_UNMOUNT: the filesystem was unmounted.
pub const IN_UNMOUNT: u32 = 0x0000_2000;
/// IN_Q_OVERFLOW: the event queue overflowed.
pub const IN_Q_OVERFLOW: u32 = 0x0000_4000;
/// IN_IGNORED: the watch was removed.
pub const IN_IGNORED: u32 = 0x0000_8000;
/// IN_ONLYDIR: watch only if the path is a directory.
pub const IN_ONLYDIR: u32 = 0x0100_0000;
/// IN_DONT_FOLLOW: do not dereference a symbolic link.
pub const IN_DONT_FOLLOW: u32 = 0x0200_0000;
/// IN_EXCL_UNLINK: exclude events for unlinked children.
pub const IN_EXCL_UNLINK: u32 = 0x0400_0000;
/// IN_MASK_CREATE: add only if the watch does not exist yet.
pub const IN_MASK_CREATE: u32 = 0x1000_0000;
/// IN_MASK_ADD: add these events to the existing watch.
pub const IN_MASK_ADD: u32 = 0x2000_0000;
/// IN_ISDIR: the event is about a directory.
pub const IN_ISDIR: u32 = 0x4000_0000;
/// IN_ONESHOT: remove the watch after one event.
pub const IN_ONESHOT: u32 = 0x8000_0000;
/// IN_ALL_EVENTS: every event bit.
pub const IN_ALL_EVENTS: u32 = 0x0000_0fff;
/// IN_NONBLOCK: the instance is non-blocking (O_NONBLOCK).
pub const IN_NONBLOCK: i32 = host::O_NONBLOCK;
/// IN_CLOEXEC: the descriptor is close-on-exec (O_CLOEXEC).
pub const IN_CLOEXEC: i32 = host::O_CLOEXEC;

/// Size of struct epoll_event in guest memory.
///
/// Only x86-64 packs the structure. The arm64 UAPI leaves the natural alignment in place, so a
/// 32-bit event mask is followed by four bytes of padding and then the 8-byte data field, 16
/// bytes in total. Getting this wrong shifts the data field of every event the guest reads.
pub const EPOLL_EVENT_SIZE: u64 = 16;
/// Offset of the data field inside the guest struct epoll_event.
pub const EPOLL_EVENT_DATA_OFFSET: usize = 8;

/// Highest file descriptor an emulated epoll instance will track.
///
/// The runner owns its own descriptor numbers, so this only guards against a guest asking for
/// a nonsensical array length.
pub const MAX_EVENTS: i32 = 1 << 20;

/// What kind of object a virtual descriptor names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ObjectKind {
    /// A signalfd: a queue of siginfo records over the thread's pending set.
    Signalfd,
    /// An epoll instance.
    Epoll,
    /// A pidfd naming one guest process.
    Pidfd,
    /// A read-only emulated procfs file.
    ProcFile,
    /// An emulated procfs directory.
    ProcDir,
    /// An io_uring instance.
    IoUring,
}

/// The state behind one virtual descriptor.
#[derive(Clone, Debug)]
pub enum Object {
    /// signalfd4.
    Signalfd(Signalfd),
    /// epoll_create1.
    Epoll(Epoll),
    /// pidfd_open: a handle on one guest process.
    Pidfd(Pidfd),
    /// A snapshotted procfs file such as /proc/self/maps.
    ProcFile(ProcFile),
    /// A procfs directory such as /proc/self.
    ProcDir(ProcDir),
    /// io_uring_setup: the ring, its registrations and its pending work.
    IoUring(crate::io_uring::IoUring),
}

/// Magic prefix of a virtual-descriptor carrier payload, after the transfer token.
pub const VIRTUAL_MAGIC: &[u8; 8] = b"ROXVFD1\0";
/// Largest serialized virtual object accepted from a carrier.
pub const VIRTUAL_MAX_BYTES: usize = 16 * 1024 * 1024;

/// A bounds-checked reader over a serialized virtual object.
struct VirtualReader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> VirtualReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        VirtualReader { data, at: 0 }
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(len)?;
        let bytes = self.data.get(self.at..end)?;
        self.at = end;
        Some(bytes)
    }

    fn u8(&mut self) -> Option<u8> {
        Some(*self.take(1)?.first()?)
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn length(&mut self) -> Option<usize> {
        usize::try_from(self.u64()?).ok()
    }
}

impl Object {
    /// Serialize this object into a carrier payload.
    ///
    /// A guest process that is a real host process (the T1/T2 dispatcher) cannot observe another
    /// process's shared socket table, so the carrier also carries the object itself. T0 uses the
    /// table copy (which keeps the transfer cheap and authoritative); a receiver without a table
    /// entry decodes this payload instead.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Object::Signalfd(signalfd) => {
                out.push(1);
                out.extend_from_slice(&signalfd.mask.to_le_bytes());
            }
            Object::Epoll(epoll) => {
                out.push(2);
                out.extend_from_slice(&epoll.next_order.to_le_bytes());
                let count = epoll.regs.len().min(u32::MAX as usize);
                out.extend_from_slice(&(count as u32).to_le_bytes());
                for reg in &epoll.regs[..count] {
                    out.extend_from_slice(&(reg.fd as u32).to_le_bytes());
                    out.extend_from_slice(&reg.events.to_le_bytes());
                    out.extend_from_slice(&reg.data.to_le_bytes());
                    out.extend_from_slice(&reg.order.to_le_bytes());
                    out.push(u8::from(reg.armed));
                    out.extend_from_slice(&reg.shadow.to_le_bytes());
                }
            }
            Object::Pidfd(pidfd) => {
                out.push(3);
                out.extend_from_slice(&pidfd.pid.to_le_bytes());
            }
            Object::ProcFile(file) => {
                out.push(4);
                out.extend_from_slice(&(file.content.len() as u64).to_le_bytes());
                out.extend_from_slice(&file.content);
                out.extend_from_slice(&(file.pos as u64).to_le_bytes());
                out.extend_from_slice(&file.mode.to_le_bytes());
                out.extend_from_slice(&file.ino.to_le_bytes());
                out.extend_from_slice(&(file.path.len() as u64).to_le_bytes());
                out.extend_from_slice(&file.path);
            }
            Object::IoUring(ring) => {
                out.push(crate::io_uring::SERIAL_TAG);
                out.extend_from_slice(&ring.layout.sq_entries.to_le_bytes());
                out.extend_from_slice(&ring.layout.cq_entries.to_le_bytes());
                out.extend_from_slice(&ring.layout.features.to_le_bytes());
            }
            Object::ProcDir(dir) => {
                out.push(5);
                out.extend_from_slice(&(dir.entries.len() as u32).to_le_bytes());
                for entry in &dir.entries {
                    out.extend_from_slice(&(entry.name.len() as u64).to_le_bytes());
                    out.extend_from_slice(&entry.name);
                    out.push(entry.dtype);
                }
                out.extend_from_slice(&(dir.pos as u64).to_le_bytes());
                out.extend_from_slice(&(dir.path.len() as u64).to_le_bytes());
                out.extend_from_slice(&dir.path);
                out.extend_from_slice(&dir.mode.to_le_bytes());
                out.extend_from_slice(&dir.ino.to_le_bytes());
            }
        }
        out
    }

    /// Decode a serialized object, rejecting any malformed length or tag.
    pub fn decode(bytes: &[u8]) -> Option<Object> {
        if bytes.len() > VIRTUAL_MAX_BYTES {
            return None;
        }
        let mut reader = VirtualReader::new(bytes);
        match reader.u8()? {
            1 => Some(Object::Signalfd(Signalfd {
                mask: reader.u64()?,
            })),
            2 => {
                let next_order = reader.u64()?;
                let count = reader.u32()? as usize;
                if count > crate::vfs::MAX_EVENTS as usize {
                    return None;
                }
                let mut regs = Vec::with_capacity(count);
                for _ in 0..count {
                    regs.push(EpollReg {
                        fd: reader.u32()? as i32,
                        events: reader.u32()?,
                        data: reader.u64()?,
                        order: reader.u64()?,
                        armed: reader.u8()? != 0,
                        shadow: reader.u32()?,
                    });
                }
                Some(Object::Epoll(Epoll { regs, next_order }))
            }
            3 => Some(Object::Pidfd(Pidfd { pid: reader.u32()? })),
            4 => {
                let content_len = reader.length()?;
                if content_len > VIRTUAL_MAX_BYTES {
                    return None;
                }
                let content = reader.take(content_len)?.to_vec();
                let pos = reader.length()?;
                let mode = reader.u16()?;
                let ino = reader.u64()?;
                let path_len = reader.length()?;
                if path_len > VIRTUAL_MAX_BYTES {
                    return None;
                }
                let path = reader.take(path_len)?.to_vec();
                Some(Object::ProcFile(ProcFile {
                    content,
                    pos,
                    mode,
                    ino,
                    path,
                }))
            }
            crate::io_uring::SERIAL_TAG => {
                let entries = reader.u32()?;
                let cq_entries = reader.u32()?;
                let features = reader.u32()?;
                if entries == 0 || entries > crate::io_uring::MAX_ENTRIES {
                    return None;
                }
                Some(Object::IoUring(crate::io_uring::from_serialized(
                    entries, cq_entries, features,
                )))
            }
            5 => {
                let count = reader.u32()? as usize;
                if count > 1 << 20 {
                    return None;
                }
                let mut entries = Vec::with_capacity(count);
                for _ in 0..count {
                    let name_len = reader.length()?;
                    if name_len > VIRTUAL_MAX_BYTES {
                        return None;
                    }
                    let name = reader.take(name_len)?.to_vec();
                    let dtype = reader.u8()?;
                    entries.push(DirEntry { name, dtype });
                }
                let pos = reader.length()?;
                let path_len = reader.length()?;
                if path_len > VIRTUAL_MAX_BYTES {
                    return None;
                }
                let path = reader.take(path_len)?.to_vec();
                let mode = reader.u16()?;
                let ino = reader.u64()?;
                Some(Object::ProcDir(ProcDir {
                    entries,
                    pos,
                    path,
                    mode,
                    ino,
                }))
            }
            _ => None,
        }
    }
}

impl Object {
    /// Which kind this object is.
    pub fn kind(&self) -> ObjectKind {
        match self {
            Object::Signalfd(_) => ObjectKind::Signalfd,
            Object::Epoll(_) => ObjectKind::Epoll,
            Object::Pidfd(_) => ObjectKind::Pidfd,
            Object::ProcFile(_) => ObjectKind::ProcFile,
            Object::ProcDir(_) => ObjectKind::ProcDir,
            Object::IoUring(_) => ObjectKind::IoUring,
        }
    }

    /// The guest-visible file status flags (O_ACCMODE and friends) of this descriptor.
    pub fn status_flags(&self) -> i32 {
        match self {
            // epoll, signalfd and pidfd descriptors are created O_RDWR by the kernel (their
            // F_GETFL reports the access mode, and O_NONBLOCK is OR-ed in when requested);
            // procfs files are read-only for the guest.
            Object::Epoll(_) | Object::Signalfd(_) | Object::Pidfd(_) | Object::IoUring(_) => {
                host::O_RDWR
            }
            Object::ProcFile(_) | Object::ProcDir(_) => host::O_RDONLY,
        }
    }
}

/// A signalfd instance: the set of signals the descriptor may consume.
#[derive(Clone, Copy, Debug)]
pub struct Signalfd {
    /// Signals this descriptor reports (bits 0..=63 for signo 1..=64).
    pub mask: u64,
}

impl Signalfd {
    /// Create a signalfd for mask; SIGKILL and SIGSTOP cannot be selected.
    pub fn new(mask: u64) -> Self {
        Signalfd {
            mask: mask & !crate::signal::UNBLOCKABLE,
        }
    }

    /// Whether a pending signal the descriptor watches exists.
    pub fn ready(&self, pending: u64) -> bool {
        self.mask & pending != 0
    }
}

/// A pidfd: a process handle that can be polled, signalled and used to fetch descriptors.
///
/// Only the calling process is reachable in this model, so a pidfd always names this process
/// and never becomes readable (that would require the process to have exited). The handle is
/// virtual rather than a host pidfd so that pidfd_send_signal routes into the emulated signal
/// queue instead of firing a real signal at the emulator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pidfd {
    /// Guest pid this handle names.
    pub pid: u32,
}

impl Pidfd {
    /// A pidfd for one guest pid.
    pub fn new(pid: u32) -> Self {
        Pidfd { pid }
    }

    /// Whether the target has exited. The only reachable target is the caller, so never.
    pub fn is_readable(&self) -> bool {
        false
    }
}

/// One epoll registration.
#[derive(Clone, Copy, Debug)]
pub struct EpollReg {
    /// Guest descriptor the guest registered.
    pub fd: i32,
    /// Event mask the guest asked for.
    pub events: u32,
    /// Opaque 64-bit value returned with each event.
    pub data: u64,
    /// Registration order, used to make reports deterministic.
    pub order: u64,
    /// Whether the registration may still report an event (cleared by EPOLLONESHOT).
    pub armed: bool,
    /// The ready mask last reported to the guest, used to detect EPOLLET transitions.
    pub shadow: u32,
}

/// An epoll instance: an ordered set of registered guest descriptors.
#[derive(Clone, Debug, Default)]
pub struct Epoll {
    regs: Vec<EpollReg>,
    next_order: u64,
}

impl Epoll {
    /// An empty epoll instance.
    pub fn new() -> Self {
        Epoll::default()
    }

    /// Add a descriptor (EPOLL_CTL_ADD).
    pub fn add(&mut self, fd: i32, events: u32, data: u64) -> Result<(), i32> {
        if self.regs.iter().any(|reg| reg.fd == fd) {
            return Err(host::EEXIST);
        }
        let order = self.next_order;
        self.next_order += 1;
        self.regs.push(EpollReg {
            fd,
            events,
            data,
            order,
            armed: true,
            shadow: 0,
        });
        Ok(())
    }

    /// Change the events/data of a registered descriptor (EPOLL_CTL_MOD).
    ///
    /// A modification re-arms an EPOLLONESHOT registration and forgets the EPOLLET shadow, so a
    /// descriptor that is still ready reports an event immediately, exactly as the kernel does.
    pub fn modify(&mut self, fd: i32, events: u32, data: u64) -> Result<(), i32> {
        match self.regs.iter_mut().find(|reg| reg.fd == fd) {
            Some(reg) => {
                reg.events = events;
                reg.data = data;
                reg.armed = true;
                reg.shadow = 0;
                Ok(())
            }
            None => Err(host::ENOENT),
        }
    }

    /// Record what one wait observed for a registration.
    ///
    /// current is the ready mask after masking with the registered events (always including
    /// EPOLLERR/EPOLLHUP); delivered says whether this wait actually wrote the event to the
    /// guest. An EPOLLET registration keeps the bits it has already reported, so only a new
    /// transition reports again; an EPOLLONESHOT registration disarms once its event is
    /// delivered. A registration whose source is no longer ready forgets its shadow, so the
    /// next readiness is a fresh edge.
    pub fn settle(&mut self, fd: i32, current: u32, delivered: bool) {
        let Some(reg) = self.regs.iter_mut().find(|reg| reg.fd == fd) else {
            return;
        };
        if current == 0 {
            reg.shadow = 0;
            return;
        }
        if !delivered {
            reg.shadow &= current;
            return;
        }
        reg.shadow = current;
        if reg.events & EPOLLONESHOT != 0 {
            reg.armed = false;
            reg.shadow = 0;
        }
    }

    /// Remove a descriptor (EPOLL_CTL_DEL).
    pub fn delete(&mut self, fd: i32) -> Result<(), i32> {
        let index = self
            .regs
            .iter()
            .position(|reg| reg.fd == fd)
            .ok_or(host::ENOENT)?;
        self.regs.remove(index);
        Ok(())
    }

    /// The registered descriptors, in registration order.
    pub fn regs(&self) -> &[EpollReg] {
        &self.regs
    }

    /// Whether any descriptor is registered.
    pub fn is_empty(&self) -> bool {
        self.regs.is_empty()
    }

    /// Forget the data-readiness bits already delivered for the given guest descriptors.
    ///
    /// Called when the guest read a source to empty: draining resets the edge even if no
    /// epoll_wait observed the not-ready interval, so a later refill must report again. The
    /// terminal bits (EPOLLERR/EPOLLHUP/EPOLLRDHUP) stay in the shadow, because a drain does not
    /// re-trigger them; that is also why reading a hung-up pipe does not report EPOLLHUP twice.
    ///
    /// `bits` narrows it to one direction (a reader that saw the source empty says nothing
    /// about room to write); anything but the data-readiness bits is ignored.
    pub fn forget_readiness(&mut self, fds: &[i32], bits: u32) {
        let data = EPOLLIN | EPOLLPRI | EPOLLOUT | EPOLLRDNORM | EPOLLWRNORM;
        for reg in &mut self.regs {
            if fds.contains(&reg.fd) {
                reg.shadow &= !(data & bits);
            }
        }
    }

    /// Forget a descriptor whose guest number is no longer open.
    pub fn prune(&mut self, still_open: impl Fn(i32) -> bool) {
        self.regs.retain(|reg| still_open(reg.fd));
    }
}

/// One read-only emulated procfs file, generated when it was opened.
#[derive(Clone, Debug)]
pub struct ProcFile {
    /// The generated bytes.
    pub content: Vec<u8>,
    /// Read offset.
    pub pos: usize,
    /// st_mode this file reports.
    pub mode: u16,
    /// st_ino this file reports.
    pub ino: u64,
    /// The guest path this file was opened as, reported by /proc/self/fd readlink.
    pub path: Vec<u8>,
}

impl ProcFile {
    /// A file with the given contents, stat identity and originating guest path.
    pub fn new(content: Vec<u8>, mode: u16, ino: u64, path: Vec<u8>) -> Self {
        ProcFile {
            content,
            pos: 0,
            mode,
            ino,
            path,
        }
    }

    /// Copy as much as fits into buf and advance the offset; returns the byte count.
    pub fn read_into(&mut self, buf: &mut [u8]) -> usize {
        let n = (self.content.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.content[self.pos..self.pos + n]);
        self.pos += n;
        n
    }

    /// Reposition the read offset with lseek(2) semantics.
    pub fn seek(&mut self, offset: i64, whence: i32) -> Result<u64, i32> {
        let base = match whence {
            host::SEEK_SET => 0i64,
            host::SEEK_CUR => self.pos as i64,
            host::SEEK_END => self.content.len() as i64,
            _ => return Err(host::EINVAL),
        };
        let next = base.checked_add(offset).ok_or(host::EINVAL)?;
        if next < 0 {
            return Err(host::EINVAL);
        }
        self.pos = (next as usize).min(self.content.len());
        Ok(self.pos as u64)
    }
}

/// One directory entry of an emulated procfs directory.
#[derive(Clone, Debug)]
pub struct DirEntry {
    /// Entry name.
    pub name: Vec<u8>,
    /// d_type value (DT_DIR or DT_REG).
    pub dtype: u8,
}

impl DirEntry {
    /// A subdirectory entry.
    pub fn dir(name: &str) -> Self {
        DirEntry {
            name: name.as_bytes().to_vec(),
            dtype: DT_DIR,
        }
    }

    /// A regular file entry.
    pub fn file(name: &str) -> Self {
        DirEntry {
            name: name.as_bytes().to_vec(),
            dtype: DT_REG,
        }
    }

    /// A symbolic link entry.
    pub fn link(name: &str) -> Self {
        DirEntry {
            name: name.as_bytes().to_vec(),
            dtype: DT_LNK,
        }
    }
}

/// DT_DIR.
pub const DT_DIR: u8 = 4;
/// DT_REG.
pub const DT_REG: u8 = 8;
/// DT_LNK.
pub const DT_LNK: u8 = 10;

/// An emulated procfs directory, read with getdents64.
#[derive(Clone, Debug)]
pub struct ProcDir {
    /// Entries in the order they are reported, already including "." and "..".
    pub entries: Vec<DirEntry>,
    /// Index of the next entry to report.
    pub pos: usize,
    /// The guest path this directory was opened as, for openat-style lookups.
    pub path: Vec<u8>,
    /// st_mode this directory reports.
    pub mode: u16,
    /// st_ino this directory reports.
    pub ino: u64,
}

impl ProcDir {
    /// A directory over entries, opened as path with the given stat identity.
    pub fn new(entries: Vec<DirEntry>, path: Vec<u8>, mode: u16, ino: u64) -> Self {
        ProcDir {
            entries,
            pos: 0,
            path,
            mode,
            ino,
        }
    }

    /// Serialise the remaining entries that fit in buf in linux_dirent64 format.
    ///
    /// Returns the number of bytes written, zero at end of directory, or EINVAL when even one
    /// entry cannot fit (the kernel rejects a getdents64 buffer smaller than one record).
    pub fn getdents(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut out = 0usize;
        while self.pos < self.entries.len() {
            let entry = &self.entries[self.pos];
            let reclen = (19 + entry.name.len() + 1 + 7) & !7;
            if out + reclen > buf.len() {
                if out == 0 {
                    return Err(host::EINVAL);
                }
                break;
            }
            let base = out;
            let d_off = self.pos as u64 + 1;
            buf[base..base + 8].copy_from_slice(&d_off.to_le_bytes());
            buf[base + 8..base + 16].copy_from_slice(&d_off.to_le_bytes());
            buf[base + 16..base + 18].copy_from_slice(&(reclen as u16).to_le_bytes());
            buf[base + 18] = entry.dtype;
            buf[base + 19..base + 19 + entry.name.len()].copy_from_slice(&entry.name);
            // The NUL terminator and the alignment padding are already zero.
            out += reclen;
            self.pos += 1;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_objects_round_trip_through_a_carrier_payload() {
        let signalfd = Object::Signalfd(Signalfd::new(0x10));
        assert!(matches!(
            Object::decode(&signalfd.encode()),
            Some(Object::Signalfd(signalfd)) if signalfd.mask == 0x10
        ));

        let mut epoll = Epoll::new();
        epoll
            .add(4, EPOLLIN | EPOLLET, 0x1122_3344_5566_7788)
            .unwrap();
        epoll.add(5, EPOLLOUT, 9).unwrap();
        let encoded = Object::Epoll(epoll).encode();
        let Some(Object::Epoll(decoded)) = Object::decode(&encoded) else {
            panic!("epoll did not round trip");
        };
        assert_eq!(decoded.regs().len(), 2);
        assert_eq!(decoded.regs()[0].fd, 4);
        assert_eq!(decoded.regs()[0].events, EPOLLIN | EPOLLET);
        assert_eq!(decoded.regs()[0].data, 0x1122_3344_5566_7788);
        assert_eq!(decoded.regs()[1].fd, 5);
        assert_eq!(decoded.regs()[1].data, 9);

        let pidfd = Object::Pidfd(Pidfd::new(77));
        assert!(matches!(
            Object::decode(&pidfd.encode()),
            Some(Object::Pidfd(pidfd)) if pidfd.pid == 77
        ));

        let file = Object::ProcFile(ProcFile::new(
            b"hello".to_vec(),
            0o100444,
            123,
            b"/proc/self/status".to_vec(),
        ));
        let Some(Object::ProcFile(decoded)) = Object::decode(&file.encode()) else {
            panic!("procfs file did not round trip");
        };
        assert_eq!(decoded.content, b"hello");
        assert_eq!(decoded.mode, 0o100444);
        assert_eq!(decoded.ino, 123);
        assert_eq!(decoded.path, b"/proc/self/status");

        let dir = Object::ProcDir(ProcDir::new(
            vec![DirEntry::dir("."), DirEntry::file("status")],
            b"/proc/self".to_vec(),
            0o040555,
            456,
        ));
        let Some(Object::ProcDir(decoded)) = Object::decode(&dir.encode()) else {
            panic!("procfs directory did not round trip");
        };
        assert_eq!(decoded.entries.len(), 2);
        assert_eq!(decoded.entries[1].name, b"status");
        assert_eq!(decoded.mode, 0o040555);
        assert_eq!(decoded.ino, 456);
    }

    #[test]
    fn malformed_carrier_payloads_are_rejected() {
        assert!(Object::decode(&[]).is_none());
        assert!(Object::decode(&[99]).is_none());
        // A truncated procfs length must not panic or allocate from the claimed size.
        assert!(Object::decode(&[4, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]).is_none());
        assert!(Object::decode(&[5, 0xff, 0xff, 0xff, 0x7f]).is_none());
    }
}
