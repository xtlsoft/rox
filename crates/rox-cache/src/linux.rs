//! Minimal raw Linux system-call bindings for x86-64.
//!
//! The code cache needs memfd, mmap, mprotect and munmap before any allocator or libc is
//! available, and the host Platform needs a monotonic clock. Linking libc for that would
//! defeat the freestanding core, so this module performs the system calls directly with
//! inline assembly. It is shared with rox-runtime rather than duplicated.
//!
//! Every function returns the raw positive errno on failure and never panics.

use core::arch::asm;

/// Page size assumed by this crate (the aarch64 guest page size and the x86-64 host page
/// size in every supported configuration).
pub const PAGE_SIZE: usize = 4096;

/// No access.
pub const PROT_NONE: u32 = 0;
/// Readable.
pub const PROT_READ: u32 = 1;
/// Writable.
pub const PROT_WRITE: u32 = 2;
/// Executable.
pub const PROT_EXEC: u32 = 4;

/// Changes are shared with other mappings of the same file.
pub const MAP_SHARED: u32 = 0x01;
/// Changes are private to this mapping.
pub const MAP_PRIVATE: u32 = 0x02;
/// Place the mapping at exactly the requested address, replacing what is there.
pub const MAP_FIXED: u32 = 0x10;
/// Anonymous memory, not backed by a file.
pub const MAP_ANONYMOUS: u32 = 0x20;
/// Do not reserve swap or commit charge for the mapping.
pub const MAP_NORESERVE: u32 = 0x4000;
/// Like MAP_FIXED but fail instead of replacing an existing mapping.
pub const MAP_FIXED_NOREPLACE: u32 = 0x0010_0000;

/// Close-on-exec for memfd_create.
pub const MFD_CLOEXEC: u32 = 0x0001;

/// read(2).
pub const SYS_READ: usize = 0;
/// close(2).
pub const SYS_CLOSE: usize = 3;
/// mmap(2).
pub const SYS_MMAP: usize = 9;
/// mprotect(2).
pub const SYS_MPROTECT: usize = 10;
/// munmap(2).
pub const SYS_MUNMAP: usize = 11;
/// ftruncate(2).
pub const SYS_FTRUNCATE: usize = 77;
/// clock_gettime(2).
pub const SYS_CLOCK_GETTIME: usize = 228;
/// memfd_create(2).
pub const SYS_MEMFD_CREATE: usize = 319;

/// Monotonic clock id.
pub const CLOCK_MONOTONIC: i32 = 1;

/// Raw six-argument system call.
///
/// # Safety
///
/// The caller must pass a valid system call number and arguments that are valid for it. In
/// particular any pointer argument must point to memory the kernel may read or write for
/// the duration of the call.
#[inline]
unsafe fn syscall6(
    nr: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
) -> isize {
    let result: isize;
    // SAFETY: the register constraints match the Linux x86-64 syscall ABI (number in RAX,
    // arguments in RDI, RSI, RDX, R10, R8, R9, result in RAX, RCX and R11 clobbered). No
    // stack memory is referenced by the instruction itself.
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr as isize => result,
            in("rdi") a1,
            in("rsi") a2,
            in("rdx") a3,
            in("r10") a4,
            in("r8") a5,
            in("r9") a6,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    result
}

/// Convert a raw system call result into Ok(value) or Err(errno).
#[inline]
fn result(result: isize) -> Result<usize, i32> {
    if (-4095..0).contains(&result) {
        Err(-result as i32)
    } else {
        Ok(result as usize)
    }
}

/// mmap(addr, len, prot, flags, fd, offset). Returns the mapping address.
pub fn mmap(
    addr: u64,
    len: usize,
    prot: u32,
    flags: u32,
    fd: i32,
    offset: u64,
) -> Result<u64, i32> {
    // SAFETY: mmap only installs a mapping; it does not dereference any caller pointer.
    let raw = unsafe {
        syscall6(
            SYS_MMAP,
            addr as usize,
            len,
            prot as usize,
            flags as usize,
            fd as usize,
            offset as usize,
        )
    };
    result(raw).map(|value| value as u64)
}

/// munmap(addr, len).
pub fn munmap(addr: u64, len: usize) -> Result<(), i32> {
    // SAFETY: munmap only removes a mapping.
    let raw = unsafe { syscall6(SYS_MUNMAP, addr as usize, len, 0, 0, 0, 0) };
    result(raw).map(|_| ())
}

/// mprotect(addr, len, prot).
pub fn mprotect(addr: u64, len: usize, prot: u32) -> Result<(), i32> {
    // SAFETY: mprotect only changes protection bits.
    let raw = unsafe { syscall6(SYS_MPROTECT, addr as usize, len, prot as usize, 0, 0, 0) };
    result(raw).map(|_| ())
}

/// memfd_create(name, flags) where name is NUL-terminated.
pub fn memfd_create(name: &[u8], flags: u32) -> Result<i32, i32> {
    // SAFETY: name is a valid NUL-terminated byte slice borrowed for the duration of the
    // call, and memfd_create only reads it.
    let raw = unsafe {
        syscall6(
            SYS_MEMFD_CREATE,
            name.as_ptr() as usize,
            flags as usize,
            0,
            0,
            0,
            0,
        )
    };
    result(raw).map(|value| value as i32)
}

/// ftruncate(fd, len).
pub fn ftruncate(fd: i32, len: usize) -> Result<(), i32> {
    // SAFETY: ftruncate only operates on the descriptor.
    let raw = unsafe { syscall6(SYS_FTRUNCATE, fd as usize, len, 0, 0, 0, 0) };
    result(raw).map(|_| ())
}

/// close(fd).
pub fn close(fd: i32) -> Result<(), i32> {
    // SAFETY: close only operates on the descriptor.
    let raw = unsafe { syscall6(SYS_CLOSE, fd as usize, 0, 0, 0, 0, 0) };
    result(raw).map(|_| ())
}

/// Read a monotonic clock in nanoseconds.
pub fn monotonic_ns() -> Result<u64, i32> {
    // struct timespec { i64 tv_sec; i64 tv_nsec; }
    let mut timespec = [0i64; 2];
    // SAFETY: timespec is a live, correctly sized and aligned output buffer for
    // clock_gettime, which only writes to it.
    let raw = unsafe {
        syscall6(
            SYS_CLOCK_GETTIME,
            CLOCK_MONOTONIC as usize,
            timespec.as_mut_ptr() as usize,
            0,
            0,
            0,
            0,
        )
    };
    result(raw)?;
    let seconds = timespec[0].max(0) as u64;
    let nanos = timespec[1].max(0) as u64;
    Ok(seconds.saturating_mul(1_000_000_000).saturating_add(nanos))
}

/// Round a size up to a whole number of pages, or None on overflow.
pub const fn page_align(size: usize) -> Option<usize> {
    match size.checked_add(PAGE_SIZE - 1) {
        Some(value) => Some(value & !(PAGE_SIZE - 1)),
        None => None,
    }
}
