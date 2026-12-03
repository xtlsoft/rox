//! The host services the freestanding runtime needs, and nothing else.
//!
//! The runtime core never learns whether it is inside Linux user mode, softmmu system
//! mode, or ring 0 of a VM. Everything host-specific goes through [Platform]: reserving
//! and mapping guest memory, protecting it, reading time, a monotonic counter for tier-up
//! and scheduling, cross-CPU kicks, and the fatal path.
//!
//! Implementations must be usable from any guest thread. The mapping calls are expected to
//! be the only thing between the runtime and the kernel.

use core::fmt;

/// An integer CPU identifier. Linux user mode uses thread ids; system mode uses vCPU
/// indices.
pub type CpuId = u32;

/// Memory protection bits for a guest mapping.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Prot(u8);

impl Prot {
    /// No access.
    pub const NONE: Prot = Prot(0);
    /// Readable.
    pub const READ: Prot = Prot(1);
    /// Writable.
    pub const WRITE: Prot = Prot(2);
    /// Executable.
    pub const EXEC: Prot = Prot(4);

    /// Readable and writable.
    pub const READ_WRITE: Prot = Prot(3);
    /// Readable and executable.
    pub const READ_EXEC: Prot = Prot(5);
    /// Readable, writable and executable.
    pub const READ_WRITE_EXEC: Prot = Prot(7);

    /// The raw bit pattern.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Build from raw bits, masking off unknown bits.
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Prot(bits & 0b111)
    }

    /// True when no access is allowed.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True when read access is allowed.
    #[inline]
    pub const fn can_read(self) -> bool {
        self.0 & Self::READ.0 != 0
    }

    /// True when write access is allowed.
    #[inline]
    pub const fn can_write(self) -> bool {
        self.0 & Self::WRITE.0 != 0
    }

    /// True when execute access is allowed.
    #[inline]
    pub const fn can_exec(self) -> bool {
        self.0 & Self::EXEC.0 != 0
    }

    /// True when every bit of other is present.
    #[inline]
    pub const fn contains(self, other: Prot) -> bool {
        self.0 & other.0 == other.0
    }
}

impl core::ops::BitOr for Prot {
    type Output = Prot;

    fn bitor(self, rhs: Prot) -> Prot {
        Prot(self.0 | rhs.0)
    }
}

impl fmt::Debug for Prot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for (bit, name) in [
            (Self::READ.0, "READ"),
            (Self::WRITE.0, "WRITE"),
            (Self::EXEC.0, "EXEC"),
        ] {
            if self.0 & bit != 0 {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("NONE")?;
        }
        Ok(())
    }
}

/// A reserved or mapped host region.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Region {
    /// First host address.
    pub base: u64,
    /// Length in bytes.
    pub len: usize,
}

impl Region {
    /// Build a region.
    pub const fn new(base: u64, len: usize) -> Self {
        Region { base, len }
    }

    /// One past the last byte.
    #[inline]
    pub const fn end(&self) -> u64 {
        self.base + self.len as u64
    }

    /// True when len is zero.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True when addr lies in [base, end).
    #[inline]
    pub const fn contains(&self, addr: u64) -> bool {
        addr >= self.base && addr < self.end()
    }
}

/// Why a platform operation failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlatformError {
    /// The host cannot provide the facility (for example memfd on a non-Linux host).
    Unsupported,
    /// A kernel or host call failed.
    Syscall {
        /// The operation, for diagnostics.
        op: &'static str,
        /// Host errno (positive) or an implementation-defined code.
        errno: i32,
    },
    /// The region is empty, unaligned or out of range.
    InvalidRegion {
        /// Base address supplied.
        base: u64,
        /// Length supplied.
        len: usize,
    },
}

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlatformError::Unsupported => f.write_str("operation unsupported on this host"),
            PlatformError::Syscall { op, errno } => write!(f, "{op} failed with errno {errno}"),
            PlatformError::InvalidRegion { base, len } => {
                write!(f, "invalid region {base:#x}+{len:#x}")
            }
        }
    }
}

impl core::error::Error for PlatformError {}

/// Everything the runtime needs from its host.
///
/// All methods take an immutable self so that a Platform handle can live in a
/// per-process shared structure and be used from several guest threads at once.
pub trait Platform {
    /// Reserve len bytes of address space without committing them.
    ///
    /// The result is not accessible until it is passed to [Platform::map]. The address is
    /// chosen by the host and must be page aligned.
    fn reserve(&self, len: usize) -> Result<Region, PlatformError>;

    /// Map memory at a previously reserved address.
    ///
    /// Commits every page in the region with the requested protection. Fails if the
    /// address is unavailable, unaligned or empty. The region must lie inside a reservation
    /// made with [Platform::reserve] so a guest mapping can never displace runtime memory.
    fn map(&self, region: Region, prot: Prot) -> Result<(), PlatformError>;

    /// Change the protection of a mapped region.
    fn protect(&self, region: Region, prot: Prot) -> Result<(), PlatformError>;

    /// Release a reservation or mapping.
    fn unmap(&self, region: Region) -> Result<(), PlatformError>;

    /// A monotonic clock in nanoseconds.
    ///
    /// Must be non-decreasing across calls and should be cheap: the runtime uses it for
    /// time slicing and sampling, not for correctness. Returns 0 if the host has no clock.
    fn now_ns(&self) -> u64;

    /// A cheap, strictly increasing counter.
    ///
    /// Used for tier-up counters and round-robin scheduling decisions where a real clock
    /// would be too expensive. Must be safe to call from several threads and must not
    /// decrease.
    fn counter(&self) -> u64;

    /// Ask another CPU to stop at its next safepoint.
    ///
    /// In user mode this targets a guest thread; in system mode a vCPU. It must be safe to
    /// call from a signal handler and from any thread, and must never block.
    fn kick(&self, cpu: CpuId);

    /// Report an unrecoverable runtime failure. Must not return.
    ///
    /// This is the last resort for broken runtime invariants (a corrupt helper table, a
    /// host stack overflow detected in glue, a failed mapping the runtime cannot recover
    /// from). It must abort the host process rather than unwind, because unwinding through
    /// generated code has no recovery map.
    fn fatal(&self, message: &str) -> !;
}
