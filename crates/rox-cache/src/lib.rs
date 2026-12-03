//! Code cache: double-mapped executable memory, chaining, the shadow dispatch map and hashed
//! IBTC, invalidation (IC IVAU, munmap and friends), epoch reclamation, and the persistent
//! on-disk cache format. See docs/design/01.
//!
//! This crate owns two things in wave 1:
//!
//! - [Cache]: a Linux memfd-backed code region mapped twice into the same guest address
//!   space. One view is writable ([Cache::bytes_rw]) and one is executable
//!   ([Cache::bytes_rx]), so W^X holds without mprotect churn. Allocation is a bump
//!   pointer with a first-fit free list, patching is a single aligned atomic store, and
//!   invalidation retires ranges until every registered thread has passed a safepoint.
//! - [ShadowMap]: the [1 GiB, 2 GiB) dispatch table from docs/design/01 section 5.2. One
//!   u32 host code address per 4-byte guest instruction slot of the low code zone.
//!   Unpopulated pages are PROT_NONE; the first fault fills a whole page with miss stubs.
//!
//! The crate is freestanding (no_std) and reaches the kernel only through [linux], a
//! deliberately tiny raw-syscall shim that is also reused by the host Platform
//! implementations.
//!
//! # Safety model
//!
//! Executable memory is inherently unsafe. The invariants this crate maintains:
//!
//! - A mapping is only ever created at an address this process reserved first, so a wild
//!   guest pointer can never alias code.
//! - Both views describe the same pages of the same memfd, so a store through the RW view
//!   is visible through the RX view after a release store plus the usual instruction-cache
//!   story for new code (callers flush when needed).
//! - The shadow map range-checks the guest PC before indexing, and unfilled pages are not
//!   mapped at all, so a stale or wild PC cannot turn into a host jump.

#![no_std]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod cache;
pub mod epoch;
pub mod error;
pub mod layout;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod linux;
mod region;
pub mod shadow;

pub use cache::{Block, Cache};
pub use epoch::{Epoch, EpochClock, Participant};
pub use error::CacheError;
pub use layout::{CACHE_BASE, CACHE_END, CODE_END, SHADOW_BASE, SHADOW_END};
pub use shadow::{CodeAddr, NO_TARGET, ShadowMap};

/// Page granularity of the guest, the host and every mapping in this crate.
pub const PAGE_SIZE: usize = 4096;
