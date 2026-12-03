//! Native host implementations of guest libc string and memory routines.
//!
//! The hot `mem*`/`str*` routines of musl and glibc are short loops that translate to several
//! host instructions per guest byte or word. rox recognises their exact code at a block entry
//! ([recognise]) and the translator emits the routine's host equivalent in front of the block
//! ([emit]): on success it writes the guest's result register and returns to x30 like the
//! guest's `ret`; when it declines (an overlapping `memcpy`, a huge length) it falls into the
//! ordinary translation of the guest code. Docs: docs/design/07-linux-user.md section 4.1.
//!
//! # Exactness
//!
//! * A routine is recognised only by its complete code (see [sig]): another version, a patched
//!   copy or a lookalike is simply translated.
//! * The result register is exactly what the guest code leaves in x0, including the
//!   implementation's own conventions (musl's and glibc's `memcmp` return different values).
//!   The other registers the guest code would clobber (x1..x17, NZCV, the vector registers)
//!   keep their values: AAPCS64 makes them dead at the return, and nothing the guest wrote
//!   there before the call is lost.
//! * A host fault on any guest access abandons the native path with no guest-visible change
//!   (see [x86]) and the guest's own code runs the routine, so faults, their addresses and the
//!   memory a signal handler finds are the guest's. A routine that writes proves its pages
//!   before the first store.
//! * The translated block covers the routine's whole code, so a write to any of it (an
//!   `IC IVAU` on a changed line) drops the native path with the block.
//! * Data races: the host accesses are at least as wide as the guest's and never write a byte
//!   the guest would not write (an atomic same-value page probe aside), so a racing thread sees
//!   nothing the guest code could not have produced.
//!
//! `ROX_THUNKS=0` turns the whole mechanism off (the CLI reads it; this crate does no I/O).

#![no_std]

pub mod sig;
pub mod x86;

pub use sig::recognise;
pub use x86::emit;

/// What a recognised routine computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Routine {
    /// `void *memcpy(void *d, const void *s, size_t n)`.
    Memcpy,
    /// `void *memmove(void *d, const void *s, size_t n)`.
    Memmove,
    /// `void *memset(void *d, int c, size_t n)`.
    Memset,
    /// `int memcmp(const void *a, const void *b, size_t n)`.
    Memcmp,
    /// `size_t strlen(const char *s)`.
    Strlen,
    /// `void *memchr(const void *s, int c, size_t n)`.
    Memchr,
    /// `char *strchr(const char *s, int c)`.
    Strchr,
    /// `char *strchrnul(const char *s, int c)`.
    Strchrnul,
    /// `int strcmp(const char *a, const char *b)`.
    Strcmp,
}

/// Whose result conventions a routine follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Conv {
    /// musl's generic C (and its AArch64 `memcpy`/`memset`).
    Musl,
    /// glibc's AArch64 assembly routines.
    Glibc,
}

/// A recognised routine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Thunk {
    /// What it computes.
    pub routine: Routine,
    /// Its result conventions.
    pub conv: Conv,
    /// Bytes of guest code from the entry that the recognition read: the translated block's
    /// guest range, so that a change anywhere in the routine invalidates it.
    pub span: u32,
    /// The implementation, for diagnostics.
    pub name: &'static str,
}

#[cfg(test)]
mod tests;
