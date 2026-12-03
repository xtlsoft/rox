//! virtio-9p request processing with a confined host-directory backend.
//!
//! The transport registers live in [rox_devices::VirtioMmio]; this module owns the part that
//! needs guest memory and the host filesystem. The virtio-9p transport carries one split
//! virtqueue: every available descriptor chain starts with read-only descriptors holding one
//! 9P request and ends with writable descriptors holding the response buffer (the Linux
//! trans_virtio driver packs req->tc.sdata and then req->rc.sdata). The device parses the
//! request, writes a 9P2000.L response into the writable descriptors and completes the chain
//! with the number of response bytes.
//!
//! The backend is a host directory ([HostShare]) exposed under a mount tag. A fid is a
//! root-relative path plus the QID (host inode) and, once opened, a host File. Walk
//! components are rejected if they are empty, '.', '..', absolute or contain a slash, and
//! every resolved path is lstat'ed and rejected if it is a symlink, so a guest cannot escape
//! the share through '..' or a symlink. The supported operations are enough for a Linux
//! mount -t 9p and normal file I/O: version, attach, walk, lopen, lcreate, read, write,
//! getattr, setattr, readdir, fsync, clunk, readlink, mkdir, symlink, link, renameat,
//! unlinkat, remove and statfs. Unsupported operations complete with Rlerror(EOPNOTSUPP).

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{File, Metadata, OpenOptions};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use rox_devices::VirtioQueueState;

use crate::memory::SystemMemory;

/// Descriptor flag: the next descriptor in the chain is at 'next'.
const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: the device writes this buffer.
const VRING_DESC_F_WRITE: u16 = 2;
/// Descriptor flag: indirect descriptor table (not negotiated).
const VRING_DESC_F_INDIRECT: u16 = 4;

/// Maximum request bytes accepted from one chain, bounding host allocations.
const MAX_REQUEST_BYTES: u64 = 1024 * 1024;
/// Largest 9P message size this server negotiates (Linux's default request is ~128 KiB).
pub(crate) const NINEP_MSIZE: u32 = 128 * 1024;
/// Maximum number of live fids.
const MAX_FIDS: usize = 256;
/// Maximum number of names in one Twalk (P9_MAXWELEM).
const MAX_WALK: u16 = 16;
/// The "no fid" value used by Tattach.
const NOFID: u32 = u32::MAX;
/// The "no tag" value used by Tversion.
const NO_TAG: u16 = u16::MAX;

// 9P message types used by this server.
const P9_RLERROR: u8 = 7;
const P9_TSTATFS: u8 = 8;
const P9_RSTATFS: u8 = 9;
const P9_TLOPEN: u8 = 12;
const P9_RLOPEN: u8 = 13;
const P9_TLCREATE: u8 = 14;
const P9_RLCREATE: u8 = 15;
const P9_TSYMLINK: u8 = 16;
const P9_RSYMLINK: u8 = 17;
const P9_TREADLINK: u8 = 22;
const P9_RREADLINK: u8 = 23;
const P9_TGETATTR: u8 = 24;
const P9_RGETATTR: u8 = 25;
const P9_TSETATTR: u8 = 26;
const P9_RSETATTR: u8 = 27;
const P9_TREADDIR: u8 = 40;
const P9_RREADDIR: u8 = 41;
const P9_TFSYNC: u8 = 50;
const P9_RFSYNC: u8 = 51;
const P9_TLOCK: u8 = 52;
const P9_TGETLOCK: u8 = 54;
const P9_TLINK: u8 = 70;
const P9_RLINK: u8 = 71;
const P9_TMKDIR: u8 = 72;
const P9_RMKDIR: u8 = 73;
const P9_TRENAMEAT: u8 = 74;
const P9_RRENAMEAT: u8 = 75;
const P9_TUNLINKAT: u8 = 76;
const P9_RUNLINKAT: u8 = 77;
const P9_TVERSION: u8 = 100;
const P9_RVERSION: u8 = 101;
const P9_TAUTH: u8 = 102;
const P9_TATTACH: u8 = 104;
const P9_RATTACH: u8 = 105;
const P9_TERROR: u8 = 106;
const P9_TFLUSH: u8 = 108;
const P9_RFLUSH: u8 = 109;
const P9_TWALK: u8 = 110;
const P9_RWALK: u8 = 111;
const P9_TREAD: u8 = 116;
const P9_RREAD: u8 = 117;
const P9_TWRITE: u8 = 118;
const P9_RWRITE: u8 = 119;
const P9_TCLUNK: u8 = 120;
const P9_RCLUNK: u8 = 121;
const P9_TREMOVE: u8 = 122;
const P9_RREMOVE: u8 = 123;

/// QID type: directory.
const P9_QTDIR: u8 = 0x80;
/// QID type: symbolic link.
const P9_QTSYMLINK: u8 = 0x02;

// 9P2000.L open flags (a subset of Linux's O_* values).
const P9_DOTL_ACCESS: u32 = 0o3;
const P9_DOTL_TRUNC: u32 = 0o1000;
const P9_DOTL_APPEND: u32 = 0o2000;
const P9_DOTL_DIRECTORY: u32 = 0o200000;
const P9_DOTL_CREATE: u32 = 0o100;
const P9_DOTL_EXCL: u32 = 0o200;
/// 9P2000.L AT_REMOVEDIR.
const P9_AT_REMOVEDIR: u32 = 0x200;

/// Tsetattr valid bits implemented here.
const P9_SETATTR_MODE: u32 = 0x1;
const P9_SETATTR_SIZE: u32 = 0x8;

// Linux errno values returned in Rlerror.
const ENOENT: u32 = 2;
const EBADF: u32 = 9;
const EACCES: u32 = 13;
const EEXIST: u32 = 17;
const ENOTDIR: u32 = 20;
const EISDIR: u32 = 21;
const EINVAL: u32 = 22;
const EMFILE: u32 = 24;
const ENOSPC: u32 = 28;
const ELOOP: u32 = 40;
const EPROTO: u32 = 71;
const EOPNOTSUPP: u32 = 95;
/// Linux EIO, also the fallback for an unmapped host error.
const EIO_CODE: u32 = 5;

/// A host directory exposed to the guest under a mount tag.
#[derive(Clone, Debug)]
pub(crate) struct HostShare {
    root: PathBuf,
    tag: String,
}

impl HostShare {
    /// Open an existing host directory as a 9P share.
    ///
    /// The root is canonicalized once so later path joins are anchored at a stable, absolute
    /// directory. The tag is the name a guest passes to mount -t 9p -o trans=virtio.
    pub(crate) fn new(root: impl AsRef<Path>, tag: &str) -> io::Result<Self> {
        if tag.is_empty() || tag.len() > rox_devices::NINEP_TAG_MAX || tag.as_bytes().contains(&0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "9P mount tag must be 1..=255 bytes without NUL",
            ));
        }
        let root = std::fs::canonicalize(root)?;
        if !std::fs::metadata(&root)?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "9P share root is not a directory",
            ));
        }
        Ok(HostShare {
            root,
            tag: tag.to_owned(),
        })
    }

    /// The canonical host directory backing the share.
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// The mount tag advertised in the virtio config space.
    pub(crate) fn tag(&self) -> &str {
        &self.tag
    }

    fn full(&self, rel: &Path) -> PathBuf {
        if rel.as_os_str().is_empty() {
            self.root.clone()
        } else {
            self.root.join(rel)
        }
    }

    /// lstat a root-relative path without following symlinks.
    fn lstat(&self, rel: &Path) -> io::Result<Metadata> {
        std::fs::symlink_metadata(self.full(rel))
    }

    /// lstat a path and reject it when it is a symlink.
    ///
    /// Symlinks are only exposed through Treadlink/Tsymlink; every other operation rejects
    /// them, which keeps path resolution anchored below the share root.
    fn checked(&self, rel: &Path) -> io::Result<Metadata> {
        let metadata = self.lstat(rel)?;
        if metadata.file_type().is_symlink() {
            return Err(io::Error::from_raw_os_error(ELOOP as i32));
        }
        Ok(metadata)
    }
}

/// 9P QID: a per-file identity derived from the host inode number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Qid {
    typ: u8,
    version: u32,
    path: u64,
}

impl Qid {
    fn from_metadata(metadata: &Metadata) -> Self {
        let typ = if metadata.is_dir() {
            P9_QTDIR
        } else if metadata.file_type().is_symlink() {
            P9_QTSYMLINK
        } else {
            0
        };
        Qid {
            typ,
            version: 0,
            path: metadata.ino(),
        }
    }
}

/// One opened fid.
#[derive(Debug)]
struct OpenFid {
    file: Option<File>,
    readable: bool,
    writable: bool,
    append: bool,
}

/// One live fid.
#[derive(Debug)]
struct Fid {
    /// Root-relative path (empty for the attach root).
    path: PathBuf,
    qid: Qid,
    open: Option<OpenFid>,
}

impl Fid {
    fn is_dir(&self) -> bool {
        self.qid.typ & P9_QTDIR != 0
    }
}

/// Counters for diagnostics and the throughput measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NinepStats {
    /// Requests completed (including error replies).
    pub requests: u64,
    /// Tread requests served.
    pub reads: u64,
    /// Twrite requests served.
    pub writes: u64,
    /// Bytes copied from the share into guest RAM.
    pub bytes_read: u64,
    /// Bytes copied from the guest into the share.
    pub bytes_written: u64,
    /// Error replies.
    pub errors: u64,
    /// Walk components resolved.
    pub walked: u64,
    /// Directory entries returned.
    pub dir_entries: u64,
}

/// One virtio split-virtqueue descriptor.
#[derive(Clone, Copy, Debug)]
struct Descriptor {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

/// Host-side progress through the 9P request queue and the live fid table.
#[derive(Debug, Default)]
pub(crate) struct Virtio9pQueue {
    last_avail: u16,
    used_idx: u16,
    processed: u64,
    fids: BTreeMap<u32, Fid>,
    msize: u32,
    stats: NinepStats,
}

impl Virtio9pQueue {
    /// Forget queue progress, negotiated state and every fid after a reset.
    pub(crate) fn reset(&mut self) {
        self.last_avail = 0;
        self.used_idx = 0;
        self.processed = 0;
        self.fids.clear();
        self.msize = 0;
        self.stats = NinepStats::default();
    }

    /// Number of requests completed since the last reset.
    pub(crate) const fn processed(&self) -> u64 {
        self.processed
    }

    /// Counters for the attached share.
    pub(crate) const fn stats(&self) -> NinepStats {
        self.stats
    }

    /// Service every request the driver has made available.
    ///
    /// Returns true when at least one used-ring entry was written, so the caller can raise
    /// the used-ring interrupt. share is None only for a detached device; requests then
    /// complete with EIO instead of hanging.
    pub(crate) fn process(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        share: Option<&HostShare>,
    ) -> bool {
        if !queue.ready {
            self.reset();
            return false;
        }
        if queue.num == 0
            || queue.num > 256
            || !queue.num.is_power_of_two()
            || queue.desc == 0
            || queue.driver == 0
            || queue.device == 0
            || !queue.desc.is_multiple_of(16)
            || !queue.driver.is_multiple_of(2)
            || !queue.device.is_multiple_of(4)
        {
            return false;
        }
        let Ok(avail_idx) = read_u16(memory, queue.driver.wrapping_add(2)) else {
            return false;
        };
        let mut completed = false;
        for _ in 0..queue.num {
            if self.last_avail == avail_idx {
                break;
            }
            let slot = u64::from(self.last_avail % queue.num as u16);
            let Ok(head) = read_u16(memory, queue.driver.wrapping_add(4 + slot * 2)) else {
                break;
            };
            let written = self.execute(memory, queue, share, head);
            let used_slot = u64::from(self.used_idx % queue.num as u16);
            let used_entry = queue.device.wrapping_add(4 + used_slot * 8);
            if write_u32(memory, used_entry, u32::from(head)).is_err()
                || write_u32(memory, used_entry + 4, written).is_err()
            {
                break;
            }
            self.used_idx = self.used_idx.wrapping_add(1);
            self.last_avail = self.last_avail.wrapping_add(1);
            self.processed = self.processed.wrapping_add(1);
            completed = true;
        }
        if completed {
            let _ = write_u16(memory, queue.device.wrapping_add(2), self.used_idx);
        }
        completed
    }

    fn execute(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        share: Option<&HostShare>,
        head: u16,
    ) -> u32 {
        let Some(chain) = chain(memory, queue, head) else {
            return 0;
        };
        let mut request = Vec::new();
        let mut writable = Vec::new();
        for descriptor in chain {
            if descriptor.flags & VRING_DESC_F_WRITE != 0 {
                writable.push(descriptor);
            } else {
                let len = usize::try_from(descriptor.len).unwrap_or(0);
                if request.len().saturating_add(len) as u64 > MAX_REQUEST_BYTES {
                    return 0;
                }
                let start = request.len();
                request.resize(start + len, 0);
                if read_ram(memory, descriptor.addr, &mut request[start..]).is_err() {
                    return 0;
                }
            }
        }
        let capacity: usize = writable
            .iter()
            .map(|descriptor| descriptor.len as usize)
            .sum();
        if writable.is_empty() {
            return 0;
        }
        let response = self.handle(&request, share, capacity);
        let mut offset = 0usize;
        for descriptor in writable {
            if offset >= response.len() {
                break;
            }
            let len = usize::try_from(descriptor.len)
                .unwrap_or(0)
                .min(response.len() - offset);
            if write_ram(memory, descriptor.addr, &response[offset..offset + len]).is_err() {
                break;
            }
            offset += len;
        }
        if std::env::var_os("ROX_9P_TRACE").is_some() {
            let kind = request.get(4).copied().unwrap_or(0);
            eprintln!(
                "9P type={kind} req={} resp={} in={capacity} written={offset}",
                request.len(),
                response.len()
            );
        }
        offset as u32
    }

    fn handle(&mut self, request: &[u8], share: Option<&HostShare>, capacity: usize) -> Vec<u8> {
        if request.len() < 7 {
            return lerror(NO_TAG, EPROTO);
        }
        let declared = u32::from_le_bytes(request[0..4].try_into().unwrap()) as usize;
        let kind = request[4];
        let tag = u16::from_le_bytes(request[5..7].try_into().unwrap());
        if declared < 7 || declared > request.len() {
            return lerror(tag, EPROTO);
        }
        let mut reader = Reader::new(&request[7..declared]);
        let Some(share) = share else {
            self.stats.errors = self.stats.errors.wrapping_add(1);
            return lerror(tag, EIO_CODE);
        };
        let reply = match kind {
            P9_TVERSION => self.version(&mut reader, tag, capacity),
            P9_TATTACH => self.attach(share, &mut reader, tag),
            P9_TWALK => self.walk(share, &mut reader, tag),
            P9_TLOPEN => self.lopen(share, &mut reader, tag),
            P9_TLCREATE => self.lcreate(share, &mut reader, tag),
            P9_TREAD => self.read(&mut reader, tag, capacity),
            P9_TWRITE => self.write(&mut reader, tag),
            P9_TGETATTR => self.getattr(share, &mut reader, tag),
            P9_TSETATTR => self.setattr(share, &mut reader, tag),
            P9_TREADDIR => self.readdir(share, &mut reader, tag, capacity),
            P9_TFSYNC => self.fsync(&mut reader, tag),
            P9_TCLUNK => self.clunk(&mut reader, tag),
            P9_TREMOVE => self.remove(share, &mut reader, tag),
            P9_TSTATFS => self.statfs(share, tag),
            P9_TREADLINK => self.readlink(share, &mut reader, tag),
            P9_TSYMLINK => self.symlink(share, &mut reader, tag),
            P9_TLINK => self.link(share, &mut reader, tag),
            P9_TMKDIR => self.mkdir(share, &mut reader, tag),
            P9_TRENAMEAT => self.renameat(share, &mut reader, tag),
            P9_TUNLINKAT => self.unlinkat(share, &mut reader, tag),
            P9_TLOCK | P9_TGETLOCK => lerror(tag, EOPNOTSUPP),
            P9_TAUTH => lerror(tag, EOPNOTSUPP),
            P9_TFLUSH => Encoder::new(P9_RFLUSH, tag).finish(),
            P9_TERROR => lerror(tag, EPROTO),
            _ => lerror(tag, EOPNOTSUPP),
        };
        if reply.len() > capacity {
            self.stats.errors = self.stats.errors.wrapping_add(1);
            return lerror(tag, ENOSPC);
        }
        if reply.get(4).copied() == Some(P9_RLERROR) {
            self.stats.errors = self.stats.errors.wrapping_add(1);
        }
        self.stats.requests = self.stats.requests.wrapping_add(1);
        reply
    }

    fn version(&mut self, reader: &mut Reader<'_>, tag: u16, _capacity: usize) -> Vec<u8> {
        let Some(msize) = reader.u32() else {
            return lerror(tag, EPROTO);
        };
        let Some(version) = reader.string() else {
            return lerror(tag, EPROTO);
        };
        self.fids.clear();
        if version == b"9P2000.L" || version.starts_with(b"9P2000.L") {
            self.msize = msize.clamp(18, NINEP_MSIZE);
            let mut reply = Encoder::new(P9_RVERSION, tag);
            reply.u32(self.msize);
            reply.string(b"9P2000.L");
            reply.finish()
        } else {
            // Force the client to retry with a version this server implements.
            let mut reply = Encoder::new(P9_RVERSION, tag);
            reply.u32(msize);
            reply.string(b"unknown");
            reply.finish()
        }
    }

    fn attach(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(afid), Some(_uname), Some(_aname), Some(_n_uname)) = (
            reader.u32(),
            reader.u32(),
            reader.string(),
            reader.string(),
            reader.u32(),
        ) else {
            return lerror(tag, EPROTO);
        };
        if afid != NOFID {
            return lerror(tag, EACCES);
        }
        if self.fids.contains_key(&fid) {
            return lerror(tag, EINVAL);
        }
        if self.fids.len() >= MAX_FIDS {
            return lerror(tag, EMFILE);
        }
        let Ok(metadata) = share.checked(Path::new("")) else {
            return lerror(tag, EIO_CODE);
        };
        let qid = Qid::from_metadata(&metadata);
        self.fids.insert(
            fid,
            Fid {
                path: PathBuf::new(),
                qid,
                open: None,
            },
        );
        let mut reply = Encoder::new(P9_RATTACH, tag);
        reply.qid(qid);
        reply.finish()
    }

    fn walk(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(newfid), Some(nwname)) = (reader.u32(), reader.u32(), reader.u16())
        else {
            return lerror(tag, EPROTO);
        };
        if nwname > MAX_WALK {
            return lerror(tag, EINVAL);
        }
        let mut names = Vec::with_capacity(usize::from(nwname));
        for _ in 0..nwname {
            let Some(name) = reader.string() else {
                return lerror(tag, EPROTO);
            };
            names.push(name);
        }
        let Some(source) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        if source.open.is_some() {
            return lerror(tag, EBADF);
        }
        let mut path = source.path.clone();
        let source_qid = source.qid;
        if newfid != fid && self.fids.contains_key(&newfid) {
            return lerror(tag, EINVAL);
        }
        let mut qids = Vec::with_capacity(names.len());
        for (index, name) in names.iter().enumerate() {
            match share.lstat(&path) {
                Ok(metadata) if metadata.is_dir() => {}
                Ok(_) => return lerror(tag, ENOTDIR),
                Err(error) => return lerror(tag, errno(&error)),
            }
            let Some(child) = append_name(&path, name) else {
                return lerror(tag, EACCES);
            };
            let metadata = match share.lstat(&child) {
                Ok(metadata) => metadata,
                Err(error) => {
                    if qids.is_empty() {
                        return lerror(tag, errno(&error));
                    }
                    // Partial walk: commit the resolved prefix to newfid and report it.
                    let qid = qids.last().copied().unwrap();
                    if newfid == fid {
                        let target = self.fids.get_mut(&fid).unwrap();
                        target.path = path;
                        target.qid = qid;
                    } else {
                        self.fids.insert(
                            newfid,
                            Fid {
                                path,
                                qid,
                                open: None,
                            },
                        );
                    }
                    self.stats.walked = self.stats.walked.wrapping_add(qids.len() as u64);
                    let mut reply = Encoder::new(P9_RWALK, tag);
                    reply.u16(qids.len() as u16);
                    for qid in qids {
                        reply.qid(qid);
                    }
                    return reply.finish();
                }
            };
            // A symlink may be the final component (so readlink can address it), but walking
            // through one would escape the share's path resolution.
            if metadata.file_type().is_symlink() && index + 1 != names.len() {
                return lerror(tag, ELOOP);
            }
            let qid = Qid::from_metadata(&metadata);
            path = child;
            qids.push(qid);
        }
        if !names.is_empty() && qids.is_empty() {
            return lerror(tag, ENOENT);
        }
        let qid = qids.last().copied().unwrap_or(source_qid);
        if newfid == fid {
            let target = self.fids.get_mut(&fid).unwrap();
            target.path = path;
            target.qid = qid;
        } else {
            self.fids.insert(
                newfid,
                Fid {
                    path,
                    qid,
                    open: None,
                },
            );
        }
        self.stats.walked = self.stats.walked.wrapping_add(qids.len() as u64);
        let mut reply = Encoder::new(P9_RWALK, tag);
        reply.u16(qids.len() as u16);
        for qid in qids {
            reply.qid(qid);
        }
        reply.finish()
    }

    fn lopen(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(flags)) = (reader.u32(), reader.u32()) else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        if entry.open.is_some() {
            return lerror(tag, EBADF);
        }
        let path = entry.path.clone();
        let metadata = match share.checked(&path) {
            Ok(metadata) => metadata,
            Err(error) => return lerror(tag, errno(&error)),
        };
        let access = flags & P9_DOTL_ACCESS;
        let open = if metadata.is_dir() {
            if access != 0 || flags & P9_DOTL_TRUNC != 0 {
                return lerror(tag, EISDIR);
            }
            OpenFid {
                file: None,
                readable: true,
                writable: false,
                append: false,
            }
        } else {
            if flags & P9_DOTL_DIRECTORY != 0 {
                return lerror(tag, ENOTDIR);
            }
            let Some((file, readable, writable)) = open_file(share, &path, flags, false) else {
                return lerror(tag, EINVAL);
            };
            OpenFid {
                file: Some(file),
                readable,
                writable,
                append: flags & P9_DOTL_APPEND != 0,
            }
        };
        let qid = Qid::from_metadata(&metadata);
        let entry = self.fids.get_mut(&fid).unwrap();
        entry.qid = qid;
        entry.open = Some(open);
        let mut reply = Encoder::new(P9_RLOPEN, tag);
        reply.qid(qid);
        reply.u32(0);
        reply.finish()
    }

    fn lcreate(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let Some(fid) = reader.u32() else {
            return lerror(tag, EPROTO);
        };
        let Some(name) = reader.string() else {
            return lerror(tag, EPROTO);
        };
        let (Some(flags), Some(mode), Some(_gid)) = (reader.u32(), reader.u32(), reader.u32())
        else {
            return lerror(tag, EPROTO);
        };
        let Some(dir) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        if dir.open.is_some() {
            return lerror(tag, EBADF);
        }
        if !dir.is_dir() {
            return lerror(tag, ENOTDIR);
        }
        let Some(child) = append_name(&dir.path, &name) else {
            return lerror(tag, EINVAL);
        };
        let full = share.full(&child);
        let existed = match std::fs::symlink_metadata(&full) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return lerror(tag, ELOOP);
                }
                if metadata.is_dir() {
                    return lerror(tag, EISDIR);
                }
                if flags & P9_DOTL_EXCL != 0 {
                    return lerror(tag, EEXIST);
                }
                true
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => false,
            Err(error) => return lerror(tag, errno(&error)),
        };
        let Some((file, readable, writable)) = open_file(share, &child, flags, !existed) else {
            return lerror(tag, EINVAL);
        };
        if !existed {
            let _ = file.set_permissions(std::fs::Permissions::from_mode(mode & 0o7777));
        }
        let Ok(metadata) = std::fs::symlink_metadata(&full) else {
            return lerror(tag, EIO_CODE);
        };
        let qid = Qid::from_metadata(&metadata);
        let entry = self.fids.get_mut(&fid).unwrap();
        entry.path = child;
        entry.qid = qid;
        entry.open = Some(OpenFid {
            file: Some(file),
            readable,
            writable,
            append: flags & P9_DOTL_APPEND != 0,
        });
        let mut reply = Encoder::new(P9_RLCREATE, tag);
        reply.qid(qid);
        reply.u32(0);
        reply.finish()
    }

    fn read(&mut self, reader: &mut Reader<'_>, tag: u16, capacity: usize) -> Vec<u8> {
        let (Some(fid), Some(offset), Some(count)) = (reader.u32(), reader.u64(), reader.u32())
        else {
            return lerror(tag, EPROTO);
        };
        let max_data = capacity.saturating_sub(11);
        let count = usize::try_from(count).unwrap_or(0).min(max_data);
        let Some(entry) = self.fids.get_mut(&fid) else {
            return lerror(tag, ENOENT);
        };
        if entry.is_dir() {
            return lerror(tag, EISDIR);
        }
        let Some(open) = entry.open.as_ref() else {
            return lerror(tag, EBADF);
        };
        if !open.readable {
            return lerror(tag, EBADF);
        }
        let Some(file) = open.file.as_ref() else {
            return lerror(tag, EBADF);
        };
        let mut data = vec![0u8; count];
        let mut filled = 0usize;
        while filled < count {
            match file.read_at(&mut data[filled..], offset + filled as u64) {
                Ok(0) => break,
                Ok(read) => filled += read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return lerror(tag, errno(&error)),
            }
        }
        data.truncate(filled);
        self.stats.reads = self.stats.reads.wrapping_add(1);
        self.stats.bytes_read = self.stats.bytes_read.wrapping_add(filled as u64);
        let mut reply = Encoder::new(P9_RREAD, tag);
        reply.u32(filled as u32);
        reply.bytes(&data);
        reply.finish()
    }

    fn write(&mut self, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(offset), Some(count)) = (reader.u32(), reader.u64(), reader.u32())
        else {
            return lerror(tag, EPROTO);
        };
        let Some(data) = reader.take(count as usize) else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get_mut(&fid) else {
            return lerror(tag, ENOENT);
        };
        if entry.is_dir() {
            return lerror(tag, EISDIR);
        }
        let Some(open) = entry.open.as_mut() else {
            return lerror(tag, EBADF);
        };
        if !open.writable {
            return lerror(tag, EBADF);
        }
        let Some(file) = open.file.as_ref() else {
            return lerror(tag, EBADF);
        };
        let start = if open.append {
            file.metadata().map(|metadata| metadata.len()).unwrap_or(0)
        } else {
            offset
        };
        let mut written = 0usize;
        while written < data.len() {
            match file.write_at(&data[written..], start + written as u64) {
                Ok(0) => return lerror(tag, ENOSPC),
                Ok(count) => written += count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return lerror(tag, errno(&error)),
            }
        }
        self.stats.writes = self.stats.writes.wrapping_add(1);
        self.stats.bytes_written = self.stats.bytes_written.wrapping_add(written as u64);
        let mut reply = Encoder::new(P9_RWRITE, tag);
        reply.u32(written as u32);
        reply.finish()
    }

    fn getattr(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let Some(fid) = reader.u32() else {
            return lerror(tag, EPROTO);
        };
        let Some(_mask) = reader.u64() else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        let Ok(metadata) = share.lstat(&entry.path) else {
            return lerror(tag, ENOENT);
        };
        let qid = Qid::from_metadata(&metadata);
        let mut reply = Encoder::new(P9_RGETATTR, tag);
        reply.u64(0x7ff); // P9_STATS_BASIC
        reply.qid(qid);
        reply.u32(metadata.mode());
        reply.u32(metadata.uid());
        reply.u32(metadata.gid());
        reply.u64(metadata.nlink());
        reply.u64(metadata.rdev());
        reply.u64(metadata.size());
        reply.u64(metadata.blksize());
        reply.u64(metadata.blocks());
        reply.u64(metadata.atime() as u64);
        reply.u64(metadata.atime_nsec() as u64);
        reply.u64(metadata.mtime() as u64);
        reply.u64(metadata.mtime_nsec() as u64);
        reply.u64(metadata.ctime() as u64);
        reply.u64(metadata.ctime_nsec() as u64);
        reply.u64(0); // btime_sec
        reply.u64(0); // btime_nsec
        reply.u64(0); // gen
        reply.u64(0); // data_version
        reply.finish()
    }

    fn setattr(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(valid), Some(mode), Some(_uid), Some(_gid), Some(size)) = (
            reader.u32(),
            reader.u32(),
            reader.u32(),
            reader.u32(),
            reader.u32(),
            reader.u64(),
        ) else {
            return lerror(tag, EPROTO);
        };
        let (Some(_atime_sec), Some(_atime_nsec), Some(_mtime_sec), Some(_mtime_nsec)) =
            (reader.u64(), reader.u64(), reader.u64(), reader.u64())
        else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        let path = entry.path.clone();
        if valid & P9_SETATTR_MODE != 0
            && let Err(error) = std::fs::set_permissions(
                share.full(&path),
                std::fs::Permissions::from_mode(mode & 0o7777),
            )
        {
            return lerror(tag, errno(&error));
        }
        if valid & P9_SETATTR_SIZE != 0 {
            match OpenOptions::new().write(true).open(share.full(&path)) {
                Ok(file) => {
                    if let Err(error) = file.set_len(size) {
                        return lerror(tag, errno(&error));
                    }
                }
                Err(error) => return lerror(tag, errno(&error)),
            }
        }
        Encoder::new(P9_RSETATTR, tag).finish()
    }

    fn readdir(
        &mut self,
        share: &HostShare,
        reader: &mut Reader<'_>,
        tag: u16,
        capacity: usize,
    ) -> Vec<u8> {
        let (Some(fid), Some(offset), Some(count)) = (reader.u32(), reader.u64(), reader.u32())
        else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        if !entry.is_dir() || entry.open.is_none() {
            return lerror(tag, ENOTDIR);
        }
        let path = entry.path.clone();
        let entries = match directory_entries(share, &path) {
            Ok(entries) => entries,
            Err(error) => return lerror(tag, errno(&error)),
        };
        // Linux asks for msize - P9_READDIRHDRSZ and rejects a larger count, so honour the
        // request as well as the response-buffer capacity.
        let max_data = (count as usize).min(capacity.saturating_sub(11));
        let mut data = Vec::new();
        let mut index = usize::try_from(offset).unwrap_or(usize::MAX);
        while index < entries.len() {
            let entry = &entries[index];
            let need = 13 + 8 + 1 + 2 + entry.name.len();
            if data.len() + need > max_data {
                break;
            }
            data.extend_from_slice(&qid_bytes(entry.qid));
            data.extend_from_slice(&((index + 1) as u64).to_le_bytes());
            data.push(entry.dtype);
            data.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
            data.extend_from_slice(&entry.name);
            index += 1;
            self.stats.dir_entries = self.stats.dir_entries.wrapping_add(1);
        }
        let mut reply = Encoder::new(P9_RREADDIR, tag);
        reply.u32(data.len() as u32);
        reply.bytes(&data);
        reply.finish()
    }

    fn fsync(&mut self, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let Some(fid) = reader.u32() else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        if let Some(open) = entry.open.as_ref()
            && let Some(file) = open.file.as_ref()
            && let Err(error) = file.sync_all()
        {
            return lerror(tag, errno(&error));
        }
        Encoder::new(P9_RFSYNC, tag).finish()
    }

    fn clunk(&mut self, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let Some(fid) = reader.u32() else {
            return lerror(tag, EPROTO);
        };
        if self.fids.remove(&fid).is_none() {
            return lerror(tag, EBADF);
        }
        Encoder::new(P9_RCLUNK, tag).finish()
    }

    fn remove(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let Some(fid) = reader.u32() else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.remove(&fid) else {
            return lerror(tag, ENOENT);
        };
        if entry.path.as_os_str().is_empty() {
            self.fids.insert(fid, entry);
            return lerror(tag, EACCES);
        }
        let full = share.full(&entry.path);
        let outcome = if entry.is_dir() {
            std::fs::remove_dir(full)
        } else {
            std::fs::remove_file(full)
        };
        match outcome {
            Ok(()) => Encoder::new(P9_RREMOVE, tag).finish(),
            Err(error) => {
                self.fids.insert(fid, entry);
                lerror(tag, errno(&error))
            }
        }
    }

    fn statfs(&mut self, share: &HostShare, tag: u16) -> Vec<u8> {
        let Ok(metadata) = share.lstat(Path::new("")) else {
            return lerror(tag, EIO_CODE);
        };
        let mut reply = Encoder::new(P9_RSTATFS, tag);
        reply.u32(0x0102_1997); // V9FS_MAGIC
        reply.u32(4096);
        reply.u64(0);
        reply.u64(0);
        reply.u64(0);
        reply.u64(0);
        reply.u64(0);
        reply.u64(metadata.ino());
        reply.u32(255);
        reply.finish()
    }

    fn readlink(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let Some(fid) = reader.u32() else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        let target = match std::fs::read_link(share.full(&entry.path)) {
            Ok(target) => target,
            Err(error) => return lerror(tag, errno(&error)),
        };
        let mut reply = Encoder::new(P9_RREADLINK, tag);
        reply.string(target.as_os_str().as_bytes());
        reply.finish()
    }

    fn symlink(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(name), Some(target), Some(_gid)) =
            (reader.u32(), reader.string(), reader.string(), reader.u32())
        else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        let Some(child) = append_name(&entry.path, &name) else {
            return lerror(tag, EACCES);
        };
        let target = PathBuf::from(OsStr::from_bytes(&target));
        match std::os::unix::fs::symlink(target, share.full(&child)) {
            Ok(()) => Encoder::new(P9_RSYMLINK, tag).finish(),
            Err(error) => lerror(tag, errno(&error)),
        }
    }

    fn link(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(dirfid), Some(fid), Some(name)) = (reader.u32(), reader.u32(), reader.string())
        else {
            return lerror(tag, EPROTO);
        };
        let (Some(dir), Some(target)) = (self.fids.get(&dirfid), self.fids.get(&fid)) else {
            return lerror(tag, ENOENT);
        };
        let Some(child) = append_name(&dir.path, &name) else {
            return lerror(tag, EACCES);
        };
        match std::fs::hard_link(share.full(&target.path), share.full(&child)) {
            Ok(()) => Encoder::new(P9_RLINK, tag).finish(),
            Err(error) => lerror(tag, errno(&error)),
        }
    }

    fn mkdir(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(name), Some(mode), Some(_gid)) =
            (reader.u32(), reader.string(), reader.u32(), reader.u32())
        else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        if !entry.is_dir() {
            return lerror(tag, ENOTDIR);
        }
        let Some(child) = append_name(&entry.path, &name) else {
            return lerror(tag, EACCES);
        };
        let full = share.full(&child);
        if let Err(error) = std::fs::create_dir(&full) {
            return lerror(tag, errno(&error));
        }
        let _ = std::fs::set_permissions(&full, std::fs::Permissions::from_mode(mode & 0o7777));
        let Ok(metadata) = std::fs::symlink_metadata(&full) else {
            return lerror(tag, EIO_CODE);
        };
        let mut reply = Encoder::new(P9_RMKDIR, tag);
        reply.qid(Qid::from_metadata(&metadata));
        reply.finish()
    }

    fn renameat(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(olddir), Some(oldname), Some(newdir), Some(newname)) =
            (reader.u32(), reader.string(), reader.u32(), reader.string())
        else {
            return lerror(tag, EPROTO);
        };
        let (Some(old), Some(new)) = (self.fids.get(&olddir), self.fids.get(&newdir)) else {
            return lerror(tag, ENOENT);
        };
        let (Some(oldchild), Some(newchild)) = (
            append_name(&old.path, &oldname),
            append_name(&new.path, &newname),
        ) else {
            return lerror(tag, EACCES);
        };
        match std::fs::rename(share.full(&oldchild), share.full(&newchild)) {
            Ok(()) => Encoder::new(P9_RRENAMEAT, tag).finish(),
            Err(error) => lerror(tag, errno(&error)),
        }
    }

    fn unlinkat(&mut self, share: &HostShare, reader: &mut Reader<'_>, tag: u16) -> Vec<u8> {
        let (Some(fid), Some(name), Some(flags)) = (reader.u32(), reader.string(), reader.u32())
        else {
            return lerror(tag, EPROTO);
        };
        let Some(entry) = self.fids.get(&fid) else {
            return lerror(tag, ENOENT);
        };
        let Some(child) = append_name(&entry.path, &name) else {
            return lerror(tag, EACCES);
        };
        let full = share.full(&child);
        let outcome = if flags & P9_AT_REMOVEDIR != 0 {
            std::fs::remove_dir(full)
        } else {
            std::fs::remove_file(full)
        };
        match outcome {
            Ok(()) => Encoder::new(P9_RUNLINKAT, tag).finish(),
            Err(error) => lerror(tag, errno(&error)),
        }
    }
}

/// One directory entry returned by Treaddir.
struct DirEntry {
    name: Vec<u8>,
    qid: Qid,
    dtype: u8,
}

fn directory_entries(share: &HostShare, path: &Path) -> io::Result<Vec<DirEntry>> {
    let mut entries = Vec::new();
    let current = share.lstat(path)?;
    entries.push(DirEntry {
        name: b".".to_vec(),
        qid: Qid::from_metadata(&current),
        dtype: 4,
    });
    let parent = path.parent().unwrap_or(Path::new(""));
    let parent_meta = share.lstat(parent).unwrap_or_else(|_| current.clone());
    entries.push(DirEntry {
        name: b"..".to_vec(),
        qid: Qid::from_metadata(&parent_meta),
        dtype: 4,
    });
    let mut children = Vec::new();
    for entry in std::fs::read_dir(share.full(path))? {
        let entry = entry?;
        let metadata = std::fs::symlink_metadata(entry.path())?;
        let name = entry.file_name().as_bytes().to_vec();
        if name.is_empty() || name == b"." || name == b".." || name.contains(&b'/') {
            continue;
        }
        children.push(DirEntry {
            name,
            qid: Qid::from_metadata(&metadata),
            dtype: dtype(&metadata),
        });
    }
    children.sort_by(|left, right| left.name.cmp(&right.name));
    entries.extend(children);
    Ok(entries)
}

fn dtype(metadata: &Metadata) -> u8 {
    let kind = metadata.mode() & 0o170000;
    match kind {
        0o040000 => 4,  // DT_DIR
        0o100000 => 8,  // DT_REG
        0o120000 => 10, // DT_LNK
        0o010000 => 1,  // DT_FIFO
        0o020000 => 2,  // DT_CHR
        0o060000 => 6,  // DT_BLK
        0o140000 => 12, // DT_SOCK
        _ => 0,
    }
}

/// Join a guest-supplied component onto a root-relative path, rejecting escapes.
fn append_name(base: &Path, name: &[u8]) -> Option<PathBuf> {
    if name.is_empty() || name == b"." || name == b".." || name.contains(&b'/') || name.contains(&0)
    {
        return None;
    }
    if name.len() > u16::MAX as usize {
        return None;
    }
    let mut path = base.to_path_buf();
    path.push(OsStr::from_bytes(name));
    Some(path)
}

/// Open a host file for Tlopen/Tlcreate.
///
/// Returns the file plus whether the guest may read/write it. create is true for a new
/// Tcreate target; existing targets are opened without O_CREAT unless the guest set it.
fn open_file(
    share: &HostShare,
    path: &Path,
    flags: u32,
    create: bool,
) -> Option<(File, bool, bool)> {
    let access = flags & P9_DOTL_ACCESS;
    let mut options = OpenOptions::new();
    let (readable, writable) = match access {
        0 => {
            options.read(true);
            (true, false)
        }
        1 => {
            options.write(true);
            (false, true)
        }
        2 => {
            options.read(true).write(true);
            (true, true)
        }
        _ => return None,
    };
    if flags & P9_DOTL_TRUNC != 0 {
        if !writable {
            return None;
        }
        options.truncate(true);
    }
    if flags & P9_DOTL_APPEND != 0 {
        if !writable {
            return None;
        }
        options.append(true);
    }
    if create || flags & P9_DOTL_CREATE != 0 {
        options.create(true);
    }
    if flags & P9_DOTL_EXCL != 0 {
        options.create_new(true);
    }
    let file = options.open(share.full(path)).ok()?;
    Some((file, readable, writable))
}

fn qid_bytes(qid: Qid) -> [u8; 13] {
    let mut bytes = [0u8; 13];
    bytes[0] = qid.typ;
    bytes[1..5].copy_from_slice(&qid.version.to_le_bytes());
    bytes[5..13].copy_from_slice(&qid.path.to_le_bytes());
    bytes
}

fn lerror(tag: u16, ecode: u32) -> Vec<u8> {
    let mut reply = Encoder::new(P9_RLERROR, tag);
    reply.u32(ecode);
    reply.finish()
}

fn errno(error: &io::Error) -> u32 {
    error
        .raw_os_error()
        .filter(|code| *code > 0)
        .map(|code| code as u32)
        .unwrap_or(EIO_CODE)
}

/// A 9P message writer.
struct Encoder {
    buffer: Vec<u8>,
}

impl Encoder {
    fn new(kind: u8, tag: u16) -> Self {
        let mut buffer = vec![0u8; 7];
        buffer[4] = kind;
        buffer[5..7].copy_from_slice(&tag.to_le_bytes());
        Encoder { buffer }
    }

    fn u16(&mut self, value: u16) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    fn string(&mut self, value: &[u8]) {
        self.u16(value.len() as u16);
        self.bytes(value);
    }

    fn bytes(&mut self, value: &[u8]) {
        self.buffer.extend_from_slice(value);
    }

    fn qid(&mut self, qid: Qid) {
        self.bytes(&qid_bytes(qid));
    }

    fn finish(mut self) -> Vec<u8> {
        let len = self.buffer.len() as u32;
        self.buffer[0..4].copy_from_slice(&len.to_le_bytes());
        self.buffer
    }
}

/// A 9P message reader positioned after the 7-byte header.
struct Reader<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader { data, offset: 0 }
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.offset.checked_add(len)?;
        if end > self.data.len() {
            return None;
        }
        let bytes = &self.data[self.offset..end];
        self.offset = end;
        Some(bytes)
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

    fn string(&mut self) -> Option<Vec<u8>> {
        let len = usize::from(self.u16()?);
        Some(self.take(len)?.to_vec())
    }
}

fn chain(memory: &SystemMemory, queue: &VirtioQueueState, head: u16) -> Option<Vec<Descriptor>> {
    if u32::from(head) >= queue.num {
        return None;
    }
    let mut descriptors = Vec::new();
    let mut index = head;
    for _ in 0..queue.num {
        if u32::from(index) >= queue.num {
            return None;
        }
        let addr = queue.desc.wrapping_add(u64::from(index) * 16);
        let mut bytes = [0u8; 16];
        read_ram(memory, addr, &mut bytes).ok()?;
        let descriptor = Descriptor {
            addr: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            len: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            flags: u16::from_le_bytes(bytes[12..14].try_into().unwrap()),
            next: u16::from_le_bytes(bytes[14..16].try_into().unwrap()),
        };
        if descriptor.flags & VRING_DESC_F_INDIRECT != 0 {
            return None;
        }
        descriptors.push(descriptor);
        if descriptor.flags & VRING_DESC_F_NEXT == 0 {
            return Some(descriptors);
        }
        index = descriptor.next;
    }
    None
}

fn read_ram(memory: &SystemMemory, addr: u64, buf: &mut [u8]) -> Result<(), ()> {
    memory.ram().read(addr, buf).map_err(|_| ())
}

fn write_ram(memory: &SystemMemory, addr: u64, buf: &[u8]) -> Result<(), ()> {
    memory.ram().write(addr, buf).map_err(|_| ())
}

fn read_u16(memory: &SystemMemory, addr: u64) -> Result<u16, ()> {
    let mut bytes = [0u8; 2];
    read_ram(memory, addr, &mut bytes)?;
    Ok(u16::from_le_bytes(bytes))
}

fn write_u16(memory: &SystemMemory, addr: u64, value: u16) -> Result<(), ()> {
    write_ram(memory, addr, &value.to_le_bytes())
}

fn write_u32(memory: &SystemMemory, addr: u64, value: u32) -> Result<(), ()> {
    write_ram(memory, addr, &value.to_le_bytes())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_borrow, clippy::needless_borrows_for_generic_args)]
    use super::*;
    use std::os::unix::fs::symlink;

    const RAM: u64 = 0x4000_0000;
    const DESC: u64 = RAM + 0x1_0000;
    const AVAIL: u64 = RAM + 0x1_1000;
    const USED: u64 = RAM + 0x1_2000;
    const REQUEST: u64 = RAM + 0x1_3000;
    const RESPONSE: u64 = RAM + 0x2_0000;
    const RESPONSE_CAP: u32 = 128 * 1024;
    const QUEUE_NUM: u16 = 8;
    const NOFID: u32 = u32::MAX;
    const NOTAG: u16 = u16::MAX;

    struct Fixture {
        root: PathBuf,
        share: HostShare,
        memory: SystemMemory,
        queue: Virtio9pQueue,
        avail: u16,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir().join(format!(
                "rox-9p-{}-{name}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(root.join("hello.txt"), b"hello from the host").unwrap();
            std::fs::create_dir(root.join("sub")).unwrap();
            std::fs::write(root.join("sub/nested.txt"), b"nested").unwrap();
            let share = HostShare::new(&root, "roxshare").unwrap();
            Fixture {
                root,
                share,
                memory: SystemMemory::new(RAM, 0x20_0000),
                queue: Virtio9pQueue::default(),
                avail: 0,
            }
        }

        fn cleanup(self) {
            let _ = std::fs::remove_dir_all(self.root);
        }

        fn queue_state(&self) -> VirtioQueueState {
            VirtioQueueState {
                num: u32::from(QUEUE_NUM),
                ready: true,
                desc: DESC,
                driver: AVAIL,
                device: USED,
                align: 0,
                pfn: 0,
            }
        }

        fn call(&mut self, request: &[u8]) -> Vec<u8> {
            let request = request.to_vec();
            self.memory.ram().write(REQUEST, &request).unwrap();
            let mut descriptor = [0u8; 16];
            descriptor[0..8].copy_from_slice(&REQUEST.to_le_bytes());
            descriptor[8..12].copy_from_slice(&(request.len() as u32).to_le_bytes());
            descriptor[12..14].copy_from_slice(&VRING_DESC_F_NEXT.to_le_bytes());
            descriptor[14..16].copy_from_slice(&1u16.to_le_bytes());
            self.memory.ram().write(DESC, &descriptor).unwrap();
            let mut descriptor = [0u8; 16];
            descriptor[0..8].copy_from_slice(&RESPONSE.to_le_bytes());
            descriptor[8..12].copy_from_slice(&RESPONSE_CAP.to_le_bytes());
            descriptor[12..14].copy_from_slice(&VRING_DESC_F_WRITE.to_le_bytes());
            self.memory.ram().write(DESC + 16, &descriptor).unwrap();
            self.avail = self.avail.wrapping_add(1);
            self.memory
                .ram()
                .write(AVAIL + 2, &self.avail.to_le_bytes())
                .unwrap();
            let slot = u64::from((self.avail - 1) % QUEUE_NUM);
            self.memory
                .ram()
                .write(AVAIL + 4 + slot * 2, &0u16.to_le_bytes())
                .unwrap();
            assert!(
                self.queue
                    .process(&self.memory, &self.queue_state(), Some(&self.share))
            );
            let used_slot = u64::from((self.queue.used_idx - 1) % QUEUE_NUM);
            let mut length = [0u8; 4];
            self.memory
                .ram()
                .read(USED + 4 + used_slot * 8 + 4, &mut length)
                .unwrap();
            let length = u32::from_le_bytes(length) as usize;
            let mut response = vec![0u8; length];
            self.memory.ram().read(RESPONSE, &mut response).unwrap();
            response
        }
    }

    fn message(kind: u8, tag: u16, body: &[u8]) -> Vec<u8> {
        let mut message = Vec::with_capacity(7 + body.len());
        message.extend_from_slice(&((7 + body.len()) as u32).to_le_bytes());
        message.push(kind);
        message.extend_from_slice(&tag.to_le_bytes());
        message.extend_from_slice(body);
        message
    }

    fn string(value: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + value.len());
        out.extend_from_slice(&(value.len() as u16).to_le_bytes());
        out.extend_from_slice(value);
        out
    }

    fn version(msize: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&msize.to_le_bytes());
        body.extend_from_slice(&string(b"9P2000.L"));
        message(P9_TVERSION, NOTAG, &body)
    }

    fn attach(fid: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&NOFID.to_le_bytes());
        body.extend_from_slice(&string(b"root"));
        body.extend_from_slice(&string(b""));
        body.extend_from_slice(&0u32.to_le_bytes());
        message(P9_TATTACH, 1, &body)
    }

    fn walk(fid: u32, newfid: u32, names: &[&[u8]]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&newfid.to_le_bytes());
        body.extend_from_slice(&(names.len() as u16).to_le_bytes());
        for name in names {
            body.extend_from_slice(&string(name));
        }
        message(P9_TWALK, 2, &body)
    }

    fn lopen(fid: u32, flags: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&flags.to_le_bytes());
        message(P9_TLOPEN, 3, &body)
    }

    fn lcreate(fid: u32, name: &[u8], flags: u32, mode: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&string(name));
        body.extend_from_slice(&flags.to_le_bytes());
        body.extend_from_slice(&mode.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        message(P9_TLCREATE, 4, &body)
    }

    fn read(fid: u32, offset: u64, count: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&offset.to_le_bytes());
        body.extend_from_slice(&count.to_le_bytes());
        message(P9_TREAD, 5, &body)
    }

    fn write(fid: u32, offset: u64, data: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&offset.to_le_bytes());
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        message(P9_TWRITE, 6, &body)
    }

    fn clunk(fid: u32) -> Vec<u8> {
        message(P9_TCLUNK, 7, &fid.to_le_bytes())
    }

    fn getattr(fid: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&0x7ffu64.to_le_bytes());
        message(P9_TGETATTR, 8, &body)
    }

    fn readdir(fid: u32, offset: u64, count: u32) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&fid.to_le_bytes());
        body.extend_from_slice(&offset.to_le_bytes());
        body.extend_from_slice(&count.to_le_bytes());
        message(P9_TREADDIR, 9, &body)
    }

    fn rtype(response: impl AsRef<[u8]>) -> u8 {
        response.as_ref()[4]
    }

    fn rerror(response: impl AsRef<[u8]>) -> u32 {
        let response = response.as_ref();
        assert_eq!(rtype(&response), P9_RLERROR);
        u32::from_le_bytes(response[7..11].try_into().unwrap())
    }

    fn u16_at(data: &[u8], offset: usize) -> u16 {
        u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap())
    }

    fn u32_at(data: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
    }

    fn u64_at(data: &[u8], offset: usize) -> u64 {
        u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
    }

    fn assert_dir(response: &[u8]) {
        assert_eq!(rtype(&response), P9_RATTACH, "{response:?}");
        assert_eq!(response[7] & P9_QTDIR, P9_QTDIR);
    }

    fn attach_and_version(fixture: &mut Fixture) {
        let response = fixture.call(&version(64 * 1024));
        assert_eq!(rtype(&response), P9_RVERSION);
        assert_eq!(u32_at(&response, 7), 64 * 1024);
        let response = fixture.call(&attach(0));
        assert_dir(&response);
    }

    #[test]
    fn version_attach_walk_open_read_and_clunk() {
        let mut fixture = Fixture::new("read");
        attach_and_version(&mut fixture);
        let response = fixture.call(&walk(0, 1, &[b"hello.txt"]));
        assert_eq!(rtype(&response), P9_RWALK);
        assert_eq!(u16_at(&response, 7), 1);
        assert_eq!(response[9], 0);
        let response = fixture.call(&lopen(1, 0));
        assert_eq!(rtype(&response), P9_RLOPEN);
        assert_eq!(u32_at(&response, 20), 0);
        let response = fixture.call(&read(1, 0, 64));
        assert_eq!(rtype(&response), P9_RREAD);
        let count = u32_at(&response, 7) as usize;
        assert_eq!(&response[11..11 + count], b"hello from the host");
        let response = fixture.call(&read(1, 6, 4));
        assert_eq!(&response[11..15], b"from");
        assert_eq!(rtype(fixture.call(&clunk(1))), P9_RCLUNK);
        assert_eq!(fixture.queue.stats().bytes_read, 23);
        fixture.cleanup();
    }

    #[test]
    fn write_updates_the_host_file_and_create_makes_a_new_one() {
        let mut fixture = Fixture::new("write");
        attach_and_version(&mut fixture);
        assert_eq!(rtype(fixture.call(&walk(0, 1, &[b"hello.txt"]))), P9_RWALK);
        assert_eq!(rtype(fixture.call(&lopen(1, 1 | 0o1000))), P9_RLOPEN);
        let response = fixture.call(&write(1, 0, b"changed"));
        assert_eq!(rtype(&response), P9_RWRITE);
        assert_eq!(u32_at(&response, 7), 7);
        assert_eq!(rtype(fixture.call(&clunk(1))), P9_RCLUNK);
        assert_eq!(
            std::fs::read(fixture.root.join("hello.txt")).unwrap(),
            b"changed"
        );

        let response = fixture.call(&lcreate(0, b"new.txt", 1 | 0o100 | 0o1000, 0o644));
        assert_eq!(rtype(&response), P9_RLCREATE, "{response:?}");
        assert_eq!(response[7], 0);
        let response = fixture.call(&write(0, 0, b"created"));
        assert_eq!(u32_at(&response, 7), 7);
        assert_eq!(rtype(fixture.call(&clunk(0))), P9_RCLUNK);
        assert_eq!(
            std::fs::read(fixture.root.join("new.txt")).unwrap(),
            b"created"
        );
        assert_eq!(fixture.queue.stats().writes, 2);
        fixture.cleanup();
    }

    #[test]
    fn walk_is_confined_to_the_share_root() {
        let mut fixture = Fixture::new("confine");
        attach_and_version(&mut fixture);
        for name in [
            &b".."[..],
            &b"."[..],
            &b"/etc/passwd"[..],
            &b"a/b"[..],
            &b""[..],
        ] {
            let response = fixture.call(&walk(0, 1, &[name]));
            assert_eq!(
                rtype(&response),
                P9_RLERROR,
                "name {name:?} must be rejected"
            );
            assert_eq!(rerror(&response), EACCES);
        }
        let outside = std::env::temp_dir().join(format!("rox-9p-outside-{}", std::process::id()));
        std::fs::write(&outside, b"secret").unwrap();
        symlink(&outside, fixture.root.join("escape")).unwrap();
        // A symlink may be addressed as the final component (for readlink), but opening it
        // or walking through it must never escape the share.
        let response = fixture.call(&walk(0, 1, &[b"escape"]));
        assert_eq!(rtype(&response), P9_RWALK);
        assert_eq!(response[9] & P9_QTSYMLINK, P9_QTSYMLINK);
        assert_eq!(rerror(fixture.call(&lopen(1, 0))), ELOOP);
        let response = fixture.call(&walk(0, 2, &[b"escape", b"x"]));
        assert_eq!(rerror(&response), ELOOP);
        let response = fixture.call(&walk(0, 3, &[b"sub", b"..", b".."]));
        assert_eq!(rerror(&response), EACCES);
        let _ = std::fs::remove_file(outside);
        fixture.cleanup();
    }

    #[test]
    fn partial_walks_report_the_prefix_and_leave_the_new_fid_usable() {
        let mut fixture = Fixture::new("partial");
        attach_and_version(&mut fixture);
        let response = fixture.call(&walk(0, 1, &[b"sub", b"missing"]));
        assert_eq!(rtype(&response), P9_RWALK);
        assert_eq!(u16_at(&response, 7), 1);
        assert_eq!(rtype(fixture.call(&lopen(1, 0))), P9_RLOPEN);
        assert_eq!(rtype(fixture.call(&clunk(1))), P9_RCLUNK);
        let response = fixture.call(&walk(0, 2, &[b"missing"]));
        assert_eq!(rtype(&response), P9_RLERROR);
        assert_eq!(rerror(&response), ENOENT);
        fixture.cleanup();
    }

    #[test]
    fn getattr_reports_mode_size_and_inode_identity() {
        let mut fixture = Fixture::new("getattr");
        attach_and_version(&mut fixture);
        fixture.call(&walk(0, 1, &[b"hello.txt"]));
        let response = fixture.call(&getattr(1));
        assert_eq!(rtype(&response), P9_RGETATTR);
        assert_eq!(u64_at(&response, 7), 0x7ff);
        assert_eq!(response[15] & P9_QTDIR, 0);
        let mode = u32_at(&response, 28);
        assert_eq!(mode & 0o170000, 0o100000);
        assert_eq!(u64_at(&response, 56), 19);
        assert_eq!(
            u64_at(&response, 20),
            std::fs::metadata(fixture.root.join("hello.txt"))
                .unwrap()
                .ino()
        );
        fixture.cleanup();
    }

    #[test]
    fn readdir_returns_dot_dotdot_children_and_honours_the_cookie() {
        let mut fixture = Fixture::new("readdir");
        attach_and_version(&mut fixture);
        assert_eq!(rtype(fixture.call(&lopen(0, 0))), P9_RLOPEN);
        let response = fixture.call(&readdir(0, 0, 4096));
        assert_eq!(rtype(&response), P9_RREADDIR);
        let count = u32_at(&response, 7) as usize;
        let mut offset = 11;
        let mut names = Vec::new();
        while offset < 11 + count {
            let name_len = u16_at(&response, offset + 22) as usize;
            names.push(response[offset + 24..offset + 24 + name_len].to_vec());
            offset += 24 + name_len;
        }
        assert_eq!(
            names,
            vec![
                b".".to_vec(),
                b"..".to_vec(),
                b"hello.txt".to_vec(),
                b"sub".to_vec()
            ]
        );
        // Offset 2 starts at the first real child.
        let response = fixture.call(&readdir(0, 2, 4096));
        let name_len = u16_at(&response, 11 + 22) as usize;
        assert_eq!(&response[11 + 24..11 + 24 + name_len], b"hello.txt");
        assert_eq!(rtype(fixture.call(&clunk(0))), P9_RCLUNK);
        fixture.cleanup();
    }

    #[test]
    fn mkdir_rename_unlinkat_and_symlink_work_inside_the_share() {
        let mut fixture = Fixture::new("meta");
        attach_and_version(&mut fixture);
        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&string(b"made"));
        body.extend_from_slice(&0o755u32.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        let response = fixture.call(&message(P9_TMKDIR, 10, &body));
        assert_eq!(rtype(&response), P9_RMKDIR);
        assert!(fixture.root.join("made").is_dir());

        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&string(b"made"));
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&string(b"renamed"));
        let response = fixture.call(&message(P9_TRENAMEAT, 11, &body));
        assert_eq!(rtype(&response), P9_RRENAMEAT);
        assert!(fixture.root.join("renamed").is_dir());

        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&string(b"renamed"));
        body.extend_from_slice(&P9_AT_REMOVEDIR.to_le_bytes());
        let response = fixture.call(&message(P9_TUNLINKAT, 12, &body));
        assert_eq!(rtype(&response), P9_RUNLINKAT);
        assert!(!fixture.root.join("renamed").exists());

        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&string(b"link"));
        body.extend_from_slice(&string(b"hello.txt"));
        body.extend_from_slice(&0u32.to_le_bytes());
        let response = fixture.call(&message(P9_TSYMLINK, 13, &body));
        assert_eq!(rtype(&response), P9_RSYMLINK);
        assert_eq!(
            std::fs::read_link(fixture.root.join("link")).unwrap(),
            PathBuf::from("hello.txt")
        );
        let response = fixture.call(&walk(0, 1, &[b"link"]));
        assert_eq!(rtype(&response), P9_RWALK);
        let response = fixture.call(&lopen(1, 0));
        assert_eq!(rerror(&response), ELOOP);
        let body = 1u32.to_le_bytes();
        let response = fixture.call(&message(P9_TREADLINK, 14, &body));
        assert_eq!(rtype(&response), P9_RREADLINK);
        let len = u16_at(&response, 7) as usize;
        assert_eq!(&response[9..9 + len], b"hello.txt");
        fixture.cleanup();
    }

    #[test]
    fn malformed_and_unsupported_requests_complete_without_panicking() {
        let mut fixture = Fixture::new("malformed");
        attach_and_version(&mut fixture);
        let response = fixture.call(&message(P9_TLOCK, 20, &[0u8; 8]));
        assert_eq!(rerror(&response), EOPNOTSUPP);
        let response = fixture.call(&message(200, 21, &[]));
        assert_eq!(rerror(&response), EOPNOTSUPP);
        let response = fixture.call(&[1, 2, 3]);
        assert_eq!(rtype(&response), P9_RLERROR);
        // A truncated request body is rejected after its header parses.
        let mut truncated = message(P9_TGETATTR, 22, &[]);
        truncated[0..4].copy_from_slice(&7u32.to_le_bytes());
        let response = fixture.call(&truncated);
        assert_eq!(rerror(&response), EPROTO);

        let memory = SystemMemory::new(RAM, 0x20_0000);
        let mut other = Virtio9pQueue::default();
        let mut not_ready = fixture.queue_state();
        not_ready.ready = false;
        assert!(!other.process(&memory, &not_ready, None));
        let mut bad_num = fixture.queue_state();
        bad_num.num = 3;
        assert!(!other.process(&memory, &bad_num, None));
        let response = fixture.call(&attach(3));
        assert_eq!(rtype(&response), P9_RATTACH);
        fixture.cleanup();
    }

    #[test]
    fn detached_share_replies_eio() {
        let root = std::env::temp_dir().join(format!("rox-9p-detached-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let share = HostShare::new(&root, "detached").unwrap();
        let memory = SystemMemory::new(RAM, 0x20_0000);
        let request = version(4096);
        memory.ram().write(REQUEST, &request).unwrap();
        let mut descriptor = [0u8; 16];
        descriptor[0..8].copy_from_slice(&REQUEST.to_le_bytes());
        descriptor[8..12].copy_from_slice(&(request.len() as u32).to_le_bytes());
        descriptor[12..14].copy_from_slice(&VRING_DESC_F_NEXT.to_le_bytes());
        descriptor[14..16].copy_from_slice(&1u16.to_le_bytes());
        memory.ram().write(DESC, &descriptor).unwrap();
        let mut descriptor = [0u8; 16];
        descriptor[0..8].copy_from_slice(&RESPONSE.to_le_bytes());
        descriptor[8..12].copy_from_slice(&RESPONSE_CAP.to_le_bytes());
        descriptor[12..14].copy_from_slice(&VRING_DESC_F_WRITE.to_le_bytes());
        memory.ram().write(DESC + 16, &descriptor).unwrap();
        memory.ram().write(AVAIL + 2, &1u16.to_le_bytes()).unwrap();
        memory.ram().write(AVAIL + 4, &0u16.to_le_bytes()).unwrap();
        let mut queue = Virtio9pQueue::default();
        let state = VirtioQueueState {
            num: u32::from(QUEUE_NUM),
            ready: true,
            desc: DESC,
            driver: AVAIL,
            device: USED,
            align: 0,
            pfn: 0,
        };
        assert!(queue.process(&memory, &state, None));
        let mut length = [0u8; 4];
        memory.ram().read(USED + 8, &mut length).unwrap();
        let length = u32::from_le_bytes(length) as usize;
        let mut response = vec![0u8; length];
        memory.ram().read(RESPONSE, &mut response).unwrap();
        assert_eq!(rerror(&response), EIO_CODE);
        drop(share);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn raw_ram_helpers_reject_out_of_range_addresses() {
        let memory = SystemMemory::new(RAM, 0x20_0000);
        let mut bytes = [0u8; 4];
        assert!(read_ram(&memory, RAM + 0x40_0000, &mut bytes).is_err());
        assert!(write_ram(&memory, RAM + 0x40_0000, &bytes).is_err());
    }

    #[test]
    #[ignore = "measurement: prints virtio-9p read/write throughput through the request queue"]
    fn virtio_9p_throughput_measurement() {
        let mut fixture = Fixture::new("throughput");
        attach_and_version(&mut fixture);
        let payload = vec![0x5au8; 128 * 1024];
        std::fs::write(fixture.root.join("bulk.bin"), &payload).unwrap();
        fixture.call(&walk(0, 1, &[b"bulk.bin"]));
        fixture.call(&lopen(1, 2));
        let start = std::time::Instant::now();
        let mut total = 0usize;
        for index in 0..64u64 {
            let response = fixture.call(&read(1, index * 128 * 1024, 128 * 1024));
            assert_eq!(rtype(&response), P9_RREAD);
            total += u32_at(&response, 7) as usize;
        }
        let elapsed = start.elapsed().as_secs_f64().max(f64::MIN_POSITIVE);
        eprintln!(
            "virtio-9p read: {total} bytes in {elapsed:.3}s = {:.1} MiB/s (stats {:?})",
            total as f64 / (1024.0 * 1024.0) / elapsed,
            fixture.queue.stats()
        );
        let start = std::time::Instant::now();
        let mut written = 0usize;
        for index in 0..64u64 {
            let response = fixture.call(&write(1, index * 128 * 1024, &payload));
            assert_eq!(rtype(&response), P9_RWRITE);
            written += u32_at(&response, 7) as usize;
        }
        let elapsed = start.elapsed().as_secs_f64().max(f64::MIN_POSITIVE);
        eprintln!(
            "virtio-9p write: {written} bytes in {elapsed:.3}s = {:.1} MiB/s (stats {:?})",
            written as f64 / (1024.0 * 1024.0) / elapsed,
            fixture.queue.stats()
        );
        fixture.cleanup();
    }
}
