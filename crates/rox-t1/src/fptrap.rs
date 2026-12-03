//! Host `MXCSR` plumbing for [`crate::T1Config::fp_trap`] (docs/design/FP-TRAP.md).
//!
//! Generated code runs with [`crate::FP_TRAP_MXCSR`]; Rust code never does. The two meet in
//! [`crate::compiler::call_block`] (entry and every exit) and around each helper call the
//! generated code makes.

/// Bit 0 of a fault site's recorded guest PC: the site is an FP trap site (a host `SIGFPE`
/// resumes on the template's flag-exact path) rather than a guest-memory access.
pub(crate) const SITE_TAG: u64 = 1;

/// `1 - 2^-24` as binary32, the lanes of `CpuState::jit_fp_tiny`: a multiply or divide result
/// times this underflows (and traps) exactly when its magnitude is the smallest normal, the
/// one result for which the host (tininess after rounding) may have missed an underflow the
/// architecture (tininess before rounding) reports. Read as binary64 the same 16 bytes are two
/// lanes of about `2^-7`, which errs on the side of the flag-exact path.
pub(crate) const TINY_FACTOR: u32 = 0x3F7F_FFFF;

/// The calling thread's `MXCSR`.
#[inline]
pub fn mxcsr() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr = 0u32;
        // SAFETY: STMXCSR only stores the 32-bit control/status word to the given location.
        unsafe {
            core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
        }
        csr
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        crate::FP_HOST_MXCSR
    }
}

/// Load the calling thread's `MXCSR`.
///
/// Rust code must not compute with floating point while an exception is unmasked; the only
/// callers load the trapping word immediately before entering generated code and the saved
/// host word immediately after it.
#[inline]
pub fn set_mxcsr(csr: u32) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: LDMXCSR reads the 32-bit word; the callers pass a valid control word (no
    // reserved bit set).
    unsafe {
        core::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack, preserves_flags, readonly));
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = csr;
}
