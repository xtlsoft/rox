//! User-mode address-space layout, mirroring docs/design/05 section 1.
//!
//! These ranges are fixed by the design: guest code below 1 GiB (so ADRP results and
//! return addresses fit in 32 bits), the shadow dispatch map in [1 GiB, 2 GiB), the code
//! cache in [2 GiB, 4 GiB) and guest data above 4 GiB. The same values are public
//! constants in rox-mem; they are repeated here so that the code cache does not depend on
//! the loader crate for two numbers, and a test in the runtime suite checks the two
//! definitions agree.

/// End (exclusive) of the low code zone: guest code lives in [64 KiB, 1 GiB).
pub const CODE_END: u64 = 1 << 30;
/// Start of the shadow dispatch map.
pub const SHADOW_BASE: u64 = 1 << 30;
/// End (exclusive) of the shadow dispatch map.
pub const SHADOW_END: u64 = 2 << 30;
/// Start of the code cache.
pub const CACHE_BASE: u64 = 2 << 30;
/// End (exclusive) of the code cache.
pub const CACHE_END: u64 = 4 << 30;
