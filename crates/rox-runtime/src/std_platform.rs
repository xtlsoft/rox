//! A [Platform] for tests and the command line: Linux raw syscalls plus an in-process
//! counter.
//!
//! This is the only place in the runtime that knows about an operating system. It is
//! compiled for tests and when the std feature is enabled (rox-cli), so the default build
//! of the crate stays freestanding.

use core::sync::atomic::{AtomicU64, Ordering};

use rox_cache::linux;

use crate::platform::{CpuId, Platform, PlatformError, Prot, Region};

const OP_RESERVE: &str = "mmap(reserve)";
const OP_MAP: &str = "mmap(map)";
const OP_PROTECT: &str = "mprotect";
const OP_UNMAP: &str = "munmap";

fn syscall(op: &'static str, errno: i32) -> PlatformError {
    PlatformError::Syscall { op, errno }
}

fn checked_len(region: Region) -> Result<usize, PlatformError> {
    if region.len == 0 {
        return Err(PlatformError::InvalidRegion {
            base: region.base,
            len: region.len,
        });
    }
    if !region.base.is_multiple_of(linux::PAGE_SIZE as u64) {
        return Err(PlatformError::InvalidRegion {
            base: region.base,
            len: region.len,
        });
    }
    Ok(region.len)
}

fn prot_bits(prot: Prot) -> u32 {
    let mut bits = linux::PROT_NONE;
    if prot.can_read() {
        bits |= linux::PROT_READ;
    }
    if prot.can_write() {
        bits |= linux::PROT_WRITE;
    }
    if prot.can_exec() {
        bits |= linux::PROT_EXEC;
    }
    bits
}

/// The host platform used by tests and by the command-line runner.
#[derive(Debug, Default)]
pub struct StdPlatform {
    counter: AtomicU64,
    kicks: AtomicU64,
}

impl StdPlatform {
    /// A fresh platform handle. Handles are cheap and share nothing but the counter and
    /// the kick mask.
    pub const fn new() -> Self {
        StdPlatform {
            counter: AtomicU64::new(0),
            kicks: AtomicU64::new(0),
        }
    }

    /// The bitmask of CPUs kicked so far (bit n for [CpuId] n mod 64).
    pub fn kicks(&self) -> u64 {
        self.kicks.load(Ordering::Acquire)
    }
}

impl Platform for StdPlatform {
    fn reserve(&self, len: usize) -> Result<Region, PlatformError> {
        let len = linux::page_align(len).ok_or(PlatformError::InvalidRegion { base: 0, len })?;
        if len == 0 {
            return Err(PlatformError::InvalidRegion { base: 0, len });
        }
        let base = linux::mmap(
            0,
            len,
            linux::PROT_NONE,
            linux::MAP_PRIVATE | linux::MAP_ANONYMOUS | linux::MAP_NORESERVE,
            -1,
            0,
        )
        .map_err(|errno| syscall(OP_RESERVE, errno))?;
        Ok(Region::new(base, len))
    }

    fn map(&self, region: Region, prot: Prot) -> Result<(), PlatformError> {
        let len = checked_len(region)?;
        let len = linux::page_align(len).ok_or(PlatformError::InvalidRegion {
            base: region.base,
            len,
        })?;
        linux::mmap(
            region.base,
            len,
            prot_bits(prot),
            linux::MAP_PRIVATE | linux::MAP_ANONYMOUS | linux::MAP_FIXED,
            -1,
            0,
        )
        .map_err(|errno| syscall(OP_MAP, errno))?;
        Ok(())
    }

    fn protect(&self, region: Region, prot: Prot) -> Result<(), PlatformError> {
        let len = checked_len(region)?;
        linux::mprotect(region.base, len, prot_bits(prot))
            .map_err(|errno| syscall(OP_PROTECT, errno))
    }

    fn unmap(&self, region: Region) -> Result<(), PlatformError> {
        let len = checked_len(region)?;
        linux::munmap(region.base, len).map_err(|errno| syscall(OP_UNMAP, errno))
    }

    fn now_ns(&self) -> u64 {
        linux::monotonic_ns().unwrap_or(0)
    }

    fn counter(&self) -> u64 {
        // Start at one so that a zero counter unambiguously means "not taken yet".
        self.counter.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn kick(&self, cpu: CpuId) {
        // Only the low 64 CPUs are tracked; the method must not fail or allocate.
        self.kicks.fetch_or(1u64 << (cpu % 64), Ordering::Release);
    }

    fn fatal(&self, message: &str) -> ! {
        std::eprintln!("rox: fatal: {message}");
        std::process::abort()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn reserve_map_write_read_protect_unmap() {
        let platform = StdPlatform::new();
        let region = platform.reserve(64 * 1024).expect("reserve");
        assert_eq!(region.len, 64 * 1024);
        assert_eq!(region.base % linux::PAGE_SIZE as u64, 0);
        assert!(region.contains(region.base));
        assert!(region.contains(region.base + region.len as u64 - 1));
        assert!(!region.contains(region.base + region.len as u64));

        platform.map(region, Prot::READ_WRITE).expect("map");
        // SAFETY: the page was just mapped writable for exactly this region, and the
        // writes stay inside it.
        unsafe {
            let word = region.base as *mut u64;
            word.write_volatile(0x0123_4567_89AB_CDEF);
            assert_eq!(word.read_volatile(), 0x0123_4567_89AB_CDEF);
        }

        platform.protect(region, Prot::READ).expect("protect read");
        platform
            .protect(region, Prot::READ_WRITE)
            .expect("protect read-write");
        // SAFETY: the region is writable again and the store stays inside it.
        unsafe {
            (region.base as *mut u8).add(4096).write_volatile(0x5a);
            assert_eq!((region.base as *const u8).add(4096).read_volatile(), 0x5a);
        }

        platform.unmap(region).expect("unmap");
    }

    #[test]
    fn map_rejects_unaligned_and_empty_regions() {
        let platform = StdPlatform::new();
        assert!(matches!(
            platform.map(Region::new(0x1001, 4096), Prot::READ),
            Err(PlatformError::InvalidRegion { .. })
        ));
        assert!(matches!(
            platform.map(Region::new(0x1000, 0), Prot::READ),
            Err(PlatformError::InvalidRegion { .. })
        ));
        assert!(matches!(
            platform.reserve(0),
            Err(PlatformError::InvalidRegion { .. })
        ));
    }

    #[test]
    fn prot_bits_and_predicates() {
        assert_eq!(Prot::NONE.bits(), 0);
        assert!(Prot::READ_WRITE.can_read() && Prot::READ_WRITE.can_write());
        assert!(!Prot::READ_WRITE.can_exec());
        assert!(Prot::READ_EXEC.contains(Prot::EXEC));
        assert_eq!((Prot::READ | Prot::EXEC).bits(), 5);
        assert_eq!(format!("{:?}", Prot::READ_WRITE), "READ|WRITE");
        assert_eq!(format!("{:?}", Prot::NONE), "NONE");
    }

    #[test]
    fn counter_and_clock_are_monotonic() {
        let platform = StdPlatform::new();
        let first = platform.counter();
        let second = platform.counter();
        assert!(second > first);
        assert_eq!(platform.counter(), 3);

        let a = platform.now_ns();
        let b = platform.now_ns();
        assert!(b >= a);
    }

    #[test]
    fn kicks_are_recorded_per_cpu() {
        let platform = StdPlatform::new();
        platform.kick(0);
        platform.kick(3);
        assert_eq!(platform.kicks(), 0b1001);
        platform.kick(64 + 1);
        assert_eq!(platform.kicks(), 0b1011);
    }
}
