//! Read-only views of whole files, for the ELF loader and the exec paths.
//!
//! `std::fs::read` copies a program into fresh heap pages: every page is a page fault plus a
//! zero fill plus a copy, which made reading busybox and the musl loader (three times) the
//! largest single cost of starting a process. [`FileBytes::read`] maps a regular file
//! `PROT_READ`/`MAP_PRIVATE` instead, so the bytes come straight from the page cache with the
//! kernel's fault-around, and falls back to a heap copy for anything that cannot be mapped
//! (empty files, pipes, `/proc` files, mmap failures).
//!
//! A mapping reflects the file as it is, like the mappings `ld.so` makes: a file truncated
//! while it is mapped would fault on access. Every user only holds the view while it parses
//! and copies an image, which is the same window a native loader has.

use core::ffi::{c_int, c_void};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::path::Path;

const PROT_READ: c_int = 0x1;
const MAP_PRIVATE: c_int = 0x02;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

/// The contents of a file, either mapped from the page cache or copied to the heap.
pub struct FileBytes {
    inner: Inner,
}

enum Inner {
    Mapped {
        ptr: *const u8,
        len: usize,
        /// Kept open so the loader can map the file's pages into the guest (see
        /// [`backing_file`]); only its descriptor is used, through the registry.
        _file: std::fs::File,
    },
    Heap(Vec<u8>),
}

/// The live mappings: (address, length, descriptor).
static LIVE: std::sync::Mutex<Vec<(usize, usize, c_int)>> = std::sync::Mutex::new(Vec::new());

/// The open file behind `data` when `data` lies inside a live [`FileBytes`] mapping, with the
/// file offset of its first byte.
///
/// The ELF loader is handed program bytes as a slice; this is how it learns that they are a
/// file it can map straight into the guest instead of copying them. The descriptor stays
/// valid for as long as the `FileBytes` that `data` borrows from.
pub(crate) fn backing_file(data: &[u8]) -> Option<(c_int, u64)> {
    let start = data.as_ptr() as usize;
    let end = start.checked_add(data.len())?;
    let live = LIVE.lock().unwrap_or_else(|poison| poison.into_inner());
    live.iter()
        .find(|&&(base, len, _)| base <= start && end <= base + len)
        .map(|&(base, _, fd)| (fd, (start - base) as u64))
}

impl FileBytes {
    /// Read the whole file at `path`.
    pub fn read(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        let len = meta.len();
        if meta.is_file() && len > 0 && len <= isize::MAX as u64 {
            let len = len as usize;
            // SAFETY: a fresh private read-only mapping of an open file descriptor; the kernel
            // picks the address, so no existing mapping is touched.
            let ptr = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr != MAP_FAILED {
                LIVE.lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .push((ptr as usize, len, file.as_raw_fd()));
                return Ok(Self {
                    inner: Inner::Mapped {
                        ptr: ptr as *const u8,
                        len,
                        _file: file,
                    },
                });
            }
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(Self::from(bytes))
    }
}

impl From<Vec<u8>> for FileBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self {
            inner: Inner::Heap(bytes),
        }
    }
}

impl core::ops::Deref for FileBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match &self.inner {
            // SAFETY: the mapping is `len` readable bytes and lives until `self` is dropped.
            Inner::Mapped { ptr, len, .. } => unsafe { core::slice::from_raw_parts(*ptr, *len) },
            Inner::Heap(bytes) => bytes,
        }
    }
}

impl AsRef<[u8]> for FileBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl Drop for FileBytes {
    fn drop(&mut self) {
        if let Inner::Mapped { ptr, len, .. } = self.inner {
            LIVE.lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .retain(|&(base, _, _)| base != ptr as usize);
            // SAFETY: the mapping was created by `read` and nothing borrows it any more.
            unsafe {
                munmap(ptr as *mut c_void, len);
            }
        }
    }
}

impl Clone for FileBytes {
    fn clone(&self) -> Self {
        Self::from(self.to_vec())
    }
}

impl core::fmt::Debug for FileBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FileBytes")
            .field("len", &self.len())
            .field("mapped", &matches!(self.inner, Inner::Mapped { .. }))
            .finish()
    }
}

// SAFETY: the mapping is private, read-only and owned by this value alone; sharing `&[u8]`
// views of it across threads is as safe as sharing a `Vec<u8>`.
unsafe impl Send for FileBytes {}
// SAFETY: see `Send`; no interior mutability.
unsafe impl Sync for FileBytes {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_and_fallback_reads_match_std() {
        let dir = std::env::temp_dir().join(format!("rox-filemap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data");
        let data: Vec<u8> = (0..20_000u32).map(|i| (i * 7) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let bytes = FileBytes::read(&path).unwrap();
        assert!(matches!(bytes.inner, Inner::Mapped { .. }));
        assert_eq!(&*bytes, &data[..]);
        let (fd, offset) = backing_file(&bytes[100..200]).unwrap();
        assert!(fd >= 0);
        assert_eq!(offset, 100);
        assert!(backing_file(&data).is_none());
        assert_eq!(&*bytes.clone(), &data[..]);
        let empty = dir.join("empty");
        std::fs::write(&empty, b"").unwrap();
        assert!(FileBytes::read(&empty).unwrap().is_empty());
        // A /proc file reports size 0 but has contents: the fallback reads them.
        assert!(!FileBytes::read("/proc/self/stat").unwrap().is_empty());
        assert!(FileBytes::read(dir.join("missing")).is_err());
        let range = bytes.as_ptr() as usize;
        drop(bytes);
        assert!(
            !LIVE
                .lock()
                .unwrap()
                .iter()
                .any(|&(base, _, _)| base == range)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
