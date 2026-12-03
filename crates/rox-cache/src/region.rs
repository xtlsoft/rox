//! The double-mapped executable region behind [crate::Cache].
//!
//! A single memfd is created, sized with ftruncate, and mapped twice into the address
//! space: a writable view at the cache base, and an executable view at base + capacity.
//! Both mappings are MAP_SHARED, so they alias the same file pages and a store through the
//! writable view is immediately visible through the executable view. The address range is
//! reserved PROT_NONE first, so the fixed-address mappings can never displace another
//! mapping of the process.

use crate::error::CacheError;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::linux;

/// Two views of one executable region.
#[derive(Debug)]
pub(crate) struct DoubleMapped {
    rw: *mut u8,
    rx: *const u8,
    len: usize,
}

// SAFETY: both pointers are plain addresses into a mapping the process owns. Sending the
// handle to another thread is fine; the executable view is designed to be executed by any
// thread and the writable view is only written under the caller's translation lock.
unsafe impl Send for DoubleMapped {}

impl DoubleMapped {
    /// Reserve [base, base + 2 * capacity), then map capacity bytes of an anonymous memfd
    /// read-write at base and read-execute at base + capacity.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn new_at(base: u64, capacity: usize) -> Result<Self, CacheError> {
        let total = capacity.checked_mul(2).ok_or(CacheError::Unsupported)?;
        debug_assert_eq!(base % linux::PAGE_SIZE as u64, 0);
        debug_assert_eq!(capacity % linux::PAGE_SIZE, 0);

        // Reserve both views at once so nothing can land between them. NORESERVE keeps the
        // reservation purely virtual: no commit charge for code we never translate.
        let reserved = linux::mmap(
            base,
            total,
            linux::PROT_NONE,
            linux::MAP_PRIVATE
                | linux::MAP_ANONYMOUS
                | linux::MAP_NORESERVE
                | linux::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
        .map_err(|errno| CacheError::Syscall {
            op: "mmap(reserve code cache)",
            errno,
        })?;
        if reserved != base {
            // MAP_FIXED_NOREPLACE returns a different address only if the kernel ignored
            // the flag; refuse rather than execute code outside the reserved range.
            let _ = linux::munmap(reserved, total);
            return Err(CacheError::Unsupported);
        }

        let fd = match linux::memfd_create(b"rox-code\0", linux::MFD_CLOEXEC) {
            Ok(fd) => fd,
            Err(errno) => {
                let _ = linux::munmap(reserved, total);
                return Err(CacheError::Syscall {
                    op: "memfd_create",
                    errno,
                });
            }
        };

        let setup = (|| -> Result<(u64, u64), CacheError> {
            linux::ftruncate(fd, capacity).map_err(|errno| CacheError::Syscall {
                op: "ftruncate(code memfd)",
                errno,
            })?;
            let rw = linux::mmap(
                base,
                capacity,
                linux::PROT_READ | linux::PROT_WRITE,
                linux::MAP_SHARED | linux::MAP_FIXED,
                fd,
                0,
            )
            .map_err(|errno| CacheError::Syscall {
                op: "mmap(code RW view)",
                errno,
            })?;
            let rx = linux::mmap(
                base + capacity as u64,
                capacity,
                linux::PROT_READ | linux::PROT_EXEC,
                linux::MAP_SHARED | linux::MAP_FIXED,
                fd,
                0,
            )
            .map_err(|errno| CacheError::Syscall {
                op: "mmap(code RX view)",
                errno,
            })?;
            Ok((rw, rx))
        })();

        let _ = linux::close(fd);

        match setup {
            Ok((rw, rx)) => Ok(DoubleMapped {
                rw: rw as *mut u8,
                rx: rx as *const u8,
                len: capacity,
            }),
            Err(error) => {
                let _ = linux::munmap(reserved, total);
                Err(error)
            }
        }
    }

    /// Replace the backing memfd of both views with a fresh, empty one, in place.
    ///
    /// After a host fork the child shares the parent's `MAP_SHARED` memfd, so writing new
    /// code into it would corrupt the parent's blocks. Mapping a new memfd over the same
    /// addresses (`MAP_FIXED` replaces the old mapping atomically) gives the child a private
    /// cache at the same base without ever unmapping the reservation.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn renew(&mut self) -> Result<(), CacheError> {
        let fd = linux::memfd_create(b"rox-code\0", linux::MFD_CLOEXEC).map_err(|errno| {
            CacheError::Syscall {
                op: "memfd_create",
                errno,
            }
        })?;
        let setup = (|| -> Result<(), CacheError> {
            linux::ftruncate(fd, self.len).map_err(|errno| CacheError::Syscall {
                op: "ftruncate(code memfd)",
                errno,
            })?;
            linux::mmap(
                self.rw as u64,
                self.len,
                linux::PROT_READ | linux::PROT_WRITE,
                linux::MAP_SHARED | linux::MAP_FIXED,
                fd,
                0,
            )
            .map_err(|errno| CacheError::Syscall {
                op: "mmap(code RW view)",
                errno,
            })?;
            linux::mmap(
                self.rx as u64,
                self.len,
                linux::PROT_READ | linux::PROT_EXEC,
                linux::MAP_SHARED | linux::MAP_FIXED,
                fd,
                0,
            )
            .map_err(|errno| CacheError::Syscall {
                op: "mmap(code RX view)",
                errno,
            })?;
            Ok(())
        })();
        let _ = linux::close(fd);
        setup
    }

    /// Non-Linux hosts have no code cache in wave 1.
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn renew(&mut self) -> Result<(), CacheError> {
        Err(CacheError::Unsupported)
    }

    /// Non-Linux hosts have no code cache in wave 1.
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn new_at(_base: u64, _capacity: usize) -> Result<Self, CacheError> {
        Err(CacheError::Unsupported)
    }

    #[inline]
    pub(crate) fn rw(&self) -> *mut u8 {
        self.rw
    }

    #[inline]
    pub(crate) fn rx(&self) -> *const u8 {
        self.rx
    }
}

impl Drop for DoubleMapped {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if !self.rw.is_null() {
                let _ = linux::munmap(self.rw as u64, self.len);
            }
            if !self.rx.is_null() {
                let _ = linux::munmap(self.rx as u64, self.len);
            }
        }
    }
}
