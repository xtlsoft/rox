//! Error type shared by the code cache and the shadow dispatch map.

use core::fmt;

/// A failure from [crate::Cache], [crate::ShadowMap] or the mappings behind them.
///
/// Every variant is a caller bug or an environment failure, never a guest fault: guest
/// faults are reported by the runtime, not by the cache.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CacheError {
    /// The host does not support the required facility (for example a non-Linux host
    /// without memfd or a fixed-address mapping).
    Unsupported,
    /// A size of zero was requested; allocations are never empty.
    ZeroSize,
    /// The requested alignment is not a power of two, or it is too large for any mapping.
    BadAlignment(usize),
    /// The region cannot satisfy the request.
    OutOfSpace {
        /// Bytes requested.
        requested: usize,
        /// Bytes still available in the region.
        available: usize,
    },
    /// The offset/length pair is outside the cache, or overlaps a retired block.
    BadRange {
        /// Byte offset into the cache.
        offset: usize,
        /// Length in bytes.
        len: usize,
    },
    /// A guest PC is outside the shadow map or not 4-byte aligned.
    BadPc(u64),
    /// The shadow page for this PC has not been filled yet. Fill it with a miss stub
    /// before publishing targets into it.
    PageAbsent(u64),
    /// A kernel system call failed.
    Syscall {
        /// The operation that failed, for diagnostics.
        op: &'static str,
        /// Raw Linux errno value (positive).
        errno: i32,
    },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::Unsupported => f.write_str("operation unsupported on this host"),
            CacheError::ZeroSize => f.write_str("zero-sized allocation"),
            CacheError::BadAlignment(align) => write!(f, "invalid alignment {align}"),
            CacheError::OutOfSpace {
                requested,
                available,
            } => write!(
                f,
                "code cache out of space: requested {requested} bytes, {available} available"
            ),
            CacheError::BadRange { offset, len } => {
                write!(f, "bad code range offset {offset} len {len}")
            }
            CacheError::BadPc(pc) => write!(f, "bad guest pc {pc:#x} for the shadow map"),
            CacheError::PageAbsent(pc) => {
                write!(f, "shadow map page for pc {pc:#x} has not been filled")
            }
            CacheError::Syscall { op, errno } => write!(f, "{op} failed with errno {errno}"),
        }
    }
}

impl core::error::Error for CacheError {}
