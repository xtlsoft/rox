//! Host atomics on identity-mapped guest memory.
//!
//! The T0 fallbacks for the guest's atomic instructions (LSE read-modify-writes, CAS/CASP and
//! the store half of a load/store-exclusive pair) must be atomic with respect to translated
//! code running on other host threads, which uses `lock`-prefixed x86 instructions on the same
//! addresses. These helpers are those same instructions, on a raw host pointer. The caller
//! has already checked that the access is mapped, writable and naturally aligned (see
//! docs/design/PARALLEL-THREADS.md section 4).

use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};

/// Atomically compare the naturally aligned `size`-byte (1, 2, 4 or 8) value at `ptr` with
/// `expected` and, when equal, replace it with `new`. Returns the value that was in memory
/// (zero-extended); the exchange happened exactly when it equals `expected` truncated to
/// `size` bytes. Sequentially consistent, like `lock cmpxchg`.
///
/// # Safety
///
/// `ptr` must be valid for reads and writes of `size` bytes and aligned to `size`; any other
/// thread touching the location must do so atomically or through x86 instructions (which is
/// what translated guest code does).
pub unsafe fn compare_exchange(ptr: *mut u8, size: usize, expected: u64, new: u64) -> u64 {
    let ord = Ordering::SeqCst;
    // SAFETY: the caller guarantees validity and natural alignment for `size` bytes.
    unsafe {
        match size {
            1 => {
                let a = AtomicU8::from_ptr(ptr);
                match a.compare_exchange(expected as u8, new as u8, ord, ord) {
                    Ok(v) | Err(v) => u64::from(v),
                }
            }
            2 => {
                let a = AtomicU16::from_ptr(ptr.cast());
                match a.compare_exchange(expected as u16, new as u16, ord, ord) {
                    Ok(v) | Err(v) => u64::from(v),
                }
            }
            4 => {
                let a = AtomicU32::from_ptr(ptr.cast());
                match a.compare_exchange(expected as u32, new as u32, ord, ord) {
                    Ok(v) | Err(v) => u64::from(v),
                }
            }
            _ => {
                let a = AtomicU64::from_ptr(ptr.cast());
                match a.compare_exchange(expected, new, ord, ord) {
                    Ok(v) | Err(v) => v,
                }
            }
        }
    }
}

/// Atomically load the naturally aligned `size`-byte value at `ptr`, zero-extended.
///
/// # Safety
///
/// As for [`compare_exchange`], for reads.
pub unsafe fn load(ptr: *const u8, size: usize) -> u64 {
    let ord = Ordering::SeqCst;
    // SAFETY: the caller guarantees validity and natural alignment for `size` bytes.
    unsafe {
        match size {
            1 => u64::from(AtomicU8::from_ptr(ptr.cast_mut()).load(ord)),
            2 => u64::from(AtomicU16::from_ptr(ptr.cast_mut().cast()).load(ord)),
            4 => u64::from(AtomicU32::from_ptr(ptr.cast_mut().cast()).load(ord)),
            _ => AtomicU64::from_ptr(ptr.cast_mut().cast()).load(ord),
        }
    }
}

/// Atomically compare the 16-byte value at `ptr` with `expected` and, when equal, replace it
/// with `new` (`lock cmpxchg16b`). Returns the value that was in memory.
///
/// # Safety
///
/// `ptr` must be valid for reads and writes of 16 bytes and 16-byte aligned.
#[cfg(target_arch = "x86_64")]
pub unsafe fn compare_exchange_u128(ptr: *mut u8, expected: u128, new: u128) -> u128 {
    let mut lo = expected as u64;
    let mut hi = (expected >> 64) as u64;
    let new_lo = new as u64;
    let new_hi = (new >> 64) as u64;
    // SAFETY: the caller guarantees a valid, 16-byte aligned location. rbx cannot be named as
    // an asm operand (LLVM reserves it), so the new low half is swapped in and out around the
    // instruction.
    unsafe {
        core::arch::asm!(
            "xchg {nlo}, rbx",
            "lock cmpxchg16b xmmword ptr [{ptr}]",
            "mov rbx, {nlo}",
            ptr = in(reg) ptr,
            nlo = inout(reg) new_lo => _,
            inout("rax") lo,
            inout("rdx") hi,
            in("rcx") new_hi,
            options(nostack),
        );
    }
    u128::from(lo) | (u128::from(hi) << 64)
}

/// Portable fallback: not atomic across threads (non-x86 hosts only run single-threaded).
///
/// # Safety
///
/// `ptr` must be valid for reads and writes of 16 bytes.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe fn compare_exchange_u128(ptr: *mut u8, expected: u128, new: u128) -> u128 {
    // SAFETY: the caller guarantees validity for 16 bytes.
    unsafe {
        let old = core::ptr::read_unaligned(ptr.cast::<u128>());
        if old == expected {
            core::ptr::write_unaligned(ptr.cast::<u128>(), new);
        }
        old
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_exchange_reports_the_old_value_and_swaps_on_match() {
        let mut word = 0x1122_3344_5566_7788u64;
        let p = (&raw mut word).cast::<u8>();
        // SAFETY: `word` is a live, aligned u64.
        unsafe {
            assert_eq!(compare_exchange(p, 8, 1, 2), 0x1122_3344_5566_7788);
            assert_eq!(word, 0x1122_3344_5566_7788);
            assert_eq!(compare_exchange(p, 1, 0x88, 0x99), 0x88);
            assert_eq!(word, 0x1122_3344_5566_7799);
            assert_eq!(compare_exchange(p, 4, 0x5566_7799, 7), 0x5566_7799);
            assert_eq!(word, 0x1122_3344_0000_0007);
            assert_eq!(load(p, 2), 7);
        }
    }

    #[test]
    fn compare_exchange_u128_swaps_both_halves() {
        #[repr(align(16))]
        struct A(u128);
        let mut cell = A(5 | (6u128 << 64));
        let p = (&raw mut cell.0).cast::<u8>();
        // SAFETY: `cell` is a live, 16-byte aligned u128.
        unsafe {
            assert_eq!(compare_exchange_u128(p, 1, 2), 5 | (6u128 << 64));
            assert_eq!(
                compare_exchange_u128(p, 5 | (6u128 << 64), 9),
                5 | (6u128 << 64)
            );
        }
        assert_eq!(cell.0, 9);
    }
}
