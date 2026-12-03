//! The minimal system-register file for the S executor.
//!
//! Only the registers a bare-metal EL1 payload needs for basic identity and console setup are
//! modelled. The interpreter already owns NZCV, FPCR, FPSR and TPIDR_EL0 in
//! [`rox_state::CpuState`]; this file covers the system-mode-only registers and takes
//! precedence for them (including `CurrentEL`, which user mode reports as zero).
//!
//! `SCTLR_EL1.M`, `TTBR0/1_EL1`, `TCR_EL1` and `MAIR_EL1` are passed to the stage-1 MMU by
//! the machine loop; the register file itself only stores the architectural values.

use rox_a64::SysReg;

/// `TTBR1_EL1`: not in the decoder's named set, so define it here.
pub const TTBR1_EL1: SysReg = SysReg::new(3, 0, 2, 0, 1);
/// `MAIR_EL1`.
pub const MAIR_EL1: SysReg = SysReg::new(3, 0, 10, 2, 0);
/// `TPIDR_EL1` (per-CPU base on Linux).
pub const TPIDR_EL1: SysReg = SysReg::new(3, 0, 13, 0, 4);
/// `SP_EL0`.
pub const SP_EL0: SysReg = SysReg::new(3, 0, 4, 1, 0);
/// `SPSR_EL1`.
pub const SPSR_EL1: SysReg = SysReg::new(3, 0, 4, 0, 0);
/// `ELR_EL1`.
pub const ELR_EL1: SysReg = SysReg::new(3, 0, 4, 0, 1);
/// `VBAR_EL1`.
pub const VBAR_EL1: SysReg = SysReg::new(3, 0, 12, 0, 0);
/// `CPACR_EL1`.
pub const CPACR_EL1: SysReg = SysReg::new(3, 0, 1, 0, 2);
/// `ESR_EL1`.
pub const ESR_EL1: SysReg = SysReg::new(3, 0, 5, 2, 0);
/// `FAR_EL1`.
pub const FAR_EL1: SysReg = SysReg::new(3, 0, 6, 0, 0);
/// `CNTV_CTL_EL0`.
pub const CNTV_CTL_EL0: SysReg = SysReg::new(3, 3, 14, 3, 1);
/// `CNTV_CVAL_EL0`.
pub const CNTV_CVAL_EL0: SysReg = SysReg::new(3, 3, 14, 3, 2);
/// `CNTV_TVAL_EL0`.
pub const CNTV_TVAL_EL0: SysReg = SysReg::new(3, 3, 14, 3, 0);
/// `CNTP_CTL_EL0`.
pub const CNTP_CTL_EL0: SysReg = SysReg::new(3, 3, 14, 2, 1);
/// `CNTP_CVAL_EL0`.
pub const CNTP_CVAL_EL0: SysReg = SysReg::new(3, 3, 14, 2, 2);
/// `CNTP_TVAL_EL0`.
pub const CNTP_TVAL_EL0: SysReg = SysReg::new(3, 3, 14, 2, 0);
/// `CNTKCTL_EL1`.
pub const CNTKCTL_EL1: SysReg = SysReg::new(3, 0, 14, 1, 0);
/// `ID_AA64PFR0_EL1`.
pub const ID_AA64PFR0_EL1: SysReg = SysReg::new(3, 0, 0, 4, 0);
/// `ID_AA64PFR1_EL1`.
pub const ID_AA64PFR1_EL1: SysReg = SysReg::new(3, 0, 0, 4, 1);
/// `ID_AA64DFR0_EL1`.
pub const ID_AA64DFR0_EL1: SysReg = SysReg::new(3, 0, 0, 5, 0);
/// `ID_AA64ISAR0_EL1`.
pub const ID_AA64ISAR0_EL1: SysReg = SysReg::new(3, 0, 0, 6, 0);
/// `ID_AA64ISAR1_EL1`.
pub const ID_AA64ISAR1_EL1: SysReg = SysReg::new(3, 0, 0, 6, 1);
/// `ID_AA64MMFR0_EL1`.
pub const ID_AA64MMFR0_EL1: SysReg = SysReg::new(3, 0, 0, 7, 0);
/// `ID_AA64MMFR1_EL1`.
pub const ID_AA64MMFR1_EL1: SysReg = SysReg::new(3, 0, 0, 7, 1);
/// `ID_AA64MMFR2_EL1`.
pub const ID_AA64MMFR2_EL1: SysReg = SysReg::new(3, 0, 0, 7, 2);
/// `ID_AA64MMFR3_EL1`.
pub const ID_AA64MMFR3_EL1: SysReg = SysReg::new(3, 0, 0, 7, 3);

/// Architecturally masked bits of DAIF in PSTATE (D=9, A=8, I=7, F=6).
pub const DAIF_MASK: u64 = 0x3c0;

/// Default `CNTFRQ_EL0`: 62.5 MHz, matching the QEMU `virt` generic timer.
pub const DEFAULT_CNTFRQ: u64 = 62_500_000;

/// System registers owned by the system-mode CPU model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysRegFile {
    sctlr_el1: u64,
    ttbr0_el1: u64,
    ttbr1_el1: u64,
    tcr_el1: u64,
    mair_el1: u64,
    midr_el1: u64,
    tpidr_el1: u64,
    sp_el0: u64,
    sp_el1: u64,
    spsr_el1: u64,
    elr_el1: u64,
    vbar_el1: u64,
    cpacr_el1: u64,
    esr_el1: u64,
    far_el1: u64,
    cntv_ctl_el0: u64,
    cntv_cval_el0: u64,
    cntp_ctl_el0: u64,
    cntp_cval_el0: u64,
    cntkctl_el1: u64,
    daif: u64,
    spsel: u64,
    current_el: u8,
    mpidr_el1: u64,
    cntfrq_el0: u64,
    cntvct_el0: u64,
}

impl Default for SysRegFile {
    fn default() -> Self {
        SysRegFile::new(0)
    }
}

impl SysRegFile {
    /// Reset state for vCPU `cpu_id`: EL1, all interrupts masked, MMU off, `CNTFRQ` at the
    /// generic-timer default.
    pub const fn new(cpu_id: u32) -> Self {
        SysRegFile {
            sctlr_el1: 0,
            ttbr0_el1: 0,
            ttbr1_el1: 0,
            tcr_el1: 0,
            mair_el1: 0,
            midr_el1: 0x411f_d070,
            tpidr_el1: 0,
            sp_el0: 0,
            sp_el1: 0,
            spsr_el1: 0,
            elr_el1: 0,
            vbar_el1: 0,
            cpacr_el1: 0,
            esr_el1: 0,
            far_el1: 0,
            cntv_ctl_el0: 0,
            cntv_cval_el0: 0,
            cntp_ctl_el0: 0,
            cntp_cval_el0: 0,
            cntkctl_el1: 0,
            daif: DAIF_MASK,
            spsel: 1,
            current_el: 1,
            mpidr_el1: 0x8000_0000 | (cpu_id as u64 & 0xff),
            cntfrq_el0: DEFAULT_CNTFRQ,
            cntvct_el0: 0,
        }
    }

    /// `SCTLR_EL1`.
    pub const fn sctlr_el1(&self) -> u64 {
        self.sctlr_el1
    }

    /// `TTBR0_EL1`.
    pub const fn ttbr0_el1(&self) -> u64 {
        self.ttbr0_el1
    }

    /// `TTBR1_EL1`.
    pub const fn ttbr1_el1(&self) -> u64 {
        self.ttbr1_el1
    }

    /// `TCR_EL1`.
    pub const fn tcr_el1(&self) -> u64 {
        self.tcr_el1
    }

    /// `MAIR_EL1`.
    pub const fn mair_el1(&self) -> u64 {
        self.mair_el1
    }

    /// `MIDR_EL1` (a Cortex-A57 identity, matching QEMU's `cortex-a57`).
    pub const fn midr_el1(&self) -> u64 {
        self.midr_el1
    }

    /// `TPIDR_EL1`.
    pub const fn tpidr_el1(&self) -> u64 {
        self.tpidr_el1
    }

    /// `SP_EL0`.
    pub const fn sp_el0(&self) -> u64 {
        self.sp_el0
    }

    /// \`SP_EL1\`, the banked EL1 stack pointer.
    pub const fn sp_el1(&self) -> u64 {
        self.sp_el1
    }

    /// Set the banked EL1 stack pointer.
    pub fn set_sp_el1(&mut self, value: u64) {
        self.sp_el1 = value;
    }

    /// Set the current exception level (used by exception entry/ERET).
    pub fn set_current_el(&mut self, el: u8) {
        self.current_el = el & 3;
    }

    /// `SPSR_EL1`.
    pub const fn spsr_el1(&self) -> u64 {
        self.spsr_el1
    }

    /// `ELR_EL1`.
    pub const fn elr_el1(&self) -> u64 {
        self.elr_el1
    }

    /// `VBAR_EL1`.
    pub const fn vbar_el1(&self) -> u64 {
        self.vbar_el1
    }

    /// `CPACR_EL1`.
    pub const fn cpacr_el1(&self) -> u64 {
        self.cpacr_el1
    }

    /// `ESR_EL1`.
    pub const fn esr_el1(&self) -> u64 {
        self.esr_el1
    }

    /// `FAR_EL1`.
    pub const fn far_el1(&self) -> u64 {
        self.far_el1
    }

    /// `CNTV_CTL_EL0`.
    pub const fn cntv_ctl_el0(&self) -> u64 {
        self.cntv_ctl_el0
    }

    /// `CNTV_CVAL_EL0`.
    pub const fn cntv_cval_el0(&self) -> u64 {
        self.cntv_cval_el0
    }

    /// `CNTKCTL_EL1`.
    pub const fn cntkctl_el1(&self) -> u64 {
        self.cntkctl_el1
    }

    /// `CNTP_CTL_EL0`.
    pub const fn cntp_ctl_el0(&self) -> u64 {
        self.cntp_ctl_el0
    }

    /// `CNTP_CVAL_EL0`.
    pub const fn cntp_cval_el0(&self) -> u64 {
        self.cntp_cval_el0
    }

    /// Service both architectural timers, returning (physical, virtual) expiry.
    ///
    /// Linux on `virt` normally uses the non-secure physical timer (PPI 30); the virtual
    /// timer (PPI 27) is serviced as well for kernels that select it.
    /// Whether a timer has already reported ISTATUS (so it need not be re-asserted until
    /// the guest services it). Used by the host-thread executor to keep the GIC lock off the
    /// per-instruction path.
    pub const fn timer_asserted(&self) -> bool {
        (self.cntp_ctl_el0 & 4) != 0 || (self.cntv_ctl_el0 & 4) != 0
    }

    /// Whether [`SysRegFile::service_timers`] has anything to do at the current counter: a
    /// timer is newly due, or an `ISTATUS` bit is set and may have to be cleared (the guest
    /// reprogrammed `CVAL` or masked the timer) or re-asserted.
    ///
    /// `ISTATUS` is sticky across `CTL`/`CVAL` writes until the next service, so a caller that
    /// only serviced unasserted timers never cleared it: the host-thread backend then saw no
    /// armed deadline once every vCPU was idle, and a guest `sleep` never returned.
    pub fn timer_needs_service(&self) -> bool {
        self.timer_asserted() || self.timer_newly_due(self.cntvct_el0)
    }

    /// The counter value at which the next enabled, unmasked generic timer fires, if any.
    ///
    /// The system JIT bounds a chained dispatch by it, so a timer interrupt becomes pending at
    /// exactly the retired-instruction count the interpreter's per-step check sees.
    pub fn next_timer_deadline(&self) -> Option<u64> {
        let armed = |ctl: u64| ctl & 1 != 0 && ctl & 2 == 0;
        let physical = armed(self.cntp_ctl_el0).then_some(self.cntp_cval_el0);
        let virtual_timer = armed(self.cntv_ctl_el0).then_some(self.cntv_cval_el0);
        match (physical, virtual_timer) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The earliest deadline of an armed timer that has not fired yet (`ISTATUS` clear).
    ///
    /// A fired timer's interrupt is already asserted at the GIC, so a parked vCPU waits for
    /// that (or for the guest to re-arm the timer) instead of treating the past deadline as
    /// a reason to wake again and again.
    pub fn next_unfired_timer_deadline(&self) -> Option<u64> {
        let armed = |ctl: u64| ctl & 1 != 0 && ctl & 2 == 0 && ctl & 4 == 0;
        let physical = armed(self.cntp_ctl_el0).then_some(self.cntp_cval_el0);
        let virtual_timer = armed(self.cntv_ctl_el0).then_some(self.cntv_cval_el0);
        match (physical, virtual_timer) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Whether [`SysRegFile::service_timers`] at counter value `now` would raise a timer
    /// interrupt the previous service did not (its `ISTATUS` bit is still clear).
    ///
    /// A vCPU's timers are only serviced while it runs, so on a multi-vCPU cooperative machine
    /// a deadline can pass during a sibling's turn; the next instruction this vCPU retires then
    /// asserts the interrupt.
    pub fn timer_newly_due(&self, now: u64) -> bool {
        let fired = |ctl: u64, cval: u64| ctl & 1 != 0 && ctl & 2 == 0 && now >= cval;
        let physical = fired(self.cntp_ctl_el0, self.cntp_cval_el0);
        let virtual_timer = fired(self.cntv_ctl_el0, self.cntv_cval_el0);
        (physical && self.cntp_ctl_el0 & 4 == 0)
            || (!physical && virtual_timer && self.cntv_ctl_el0 & 4 == 0)
    }

    pub fn service_timers(&mut self) -> (bool, bool) {
        let physical = self.cntp_ctl_el0 & 1 != 0
            && self.cntp_ctl_el0 & 2 == 0
            && self.cntvct_el0 >= self.cntp_cval_el0;
        if physical {
            self.cntp_ctl_el0 |= 4;
        } else {
            self.cntp_ctl_el0 &= !4;
        }
        let virtual_timer = self.cntv_ctl_el0 & 1 != 0
            && self.cntv_ctl_el0 & 2 == 0
            && self.cntvct_el0 >= self.cntv_cval_el0;
        if virtual_timer {
            self.cntv_ctl_el0 |= 4;
        } else {
            self.cntv_ctl_el0 &= !4;
        }
        (physical, virtual_timer)
    }

    /// `DAIF` (PSTATE bits 9..6).
    pub const fn daif(&self) -> u64 {
        self.daif
    }

    /// Whether the guest has enabled stage-1 translation.
    ///
    /// The machine samples this (with TTBR/TCR/MAIR) into [`crate::SystemMemory`] before each
    /// instruction; boot leaves it clear, so the MMU starts off by default.
    pub const fn mmu_enabled(&self) -> bool {
        self.sctlr_el1 & 1 != 0
    }

    /// Exception level (always 1 today).
    pub const fn current_el(&self) -> u8 {
        self.current_el
    }

    /// `SPSel` (1 means SP_EL1, the reset value at EL1).
    pub const fn spsel(&self) -> u64 {
        self.spsel
    }

    /// `MPIDR_EL1`.
    pub const fn mpidr_el1(&self) -> u64 {
        self.mpidr_el1
    }

    /// `CNTFRQ_EL0`.
    pub const fn cntfrq_el0(&self) -> u64 {
        self.cntfrq_el0
    }

    /// `CNTVCT_EL0` as of the last retired instruction.
    pub const fn cntvct_el0(&self) -> u64 {
        self.cntvct_el0
    }

    /// Advance the virtual counter by one tick (one retired instruction).
    pub(crate) fn advance_counter(&mut self) {
        self.cntvct_el0 = self.cntvct_el0.wrapping_add(1);
    }

    /// Overwrite the virtual counter, for deterministic tests.
    pub fn set_cntvct_el0(&mut self, value: u64) {
        self.cntvct_el0 = value;
    }

    /// Whether `reg` is handled by this file rather than the interpreter.
    pub fn owns(reg: SysReg) -> bool {
        reg == SysReg::SCTLR_EL1
            || reg == SysReg::TTBR0_EL1
            || reg == TTBR1_EL1
            || reg == SysReg::TCR_EL1
            || reg == MAIR_EL1
            || reg == SysReg::MIDR_EL1
            || reg == TPIDR_EL1
            || reg == SP_EL0
            || reg == SPSR_EL1
            || reg == ELR_EL1
            || reg == VBAR_EL1
            || reg == CPACR_EL1
            || reg == ESR_EL1
            || reg == FAR_EL1
            || reg == CNTV_CTL_EL0
            || reg == CNTV_CVAL_EL0
            || reg == CNTV_TVAL_EL0
            || reg == CNTP_CTL_EL0
            || reg == CNTP_CVAL_EL0
            || reg == CNTP_TVAL_EL0
            || reg == CNTKCTL_EL1
            || reg == SysReg::CURRENT_EL
            || reg == SysReg::DAIF
            || reg == SysReg::MPIDR_EL1
            || reg == SysReg::CNTFRQ_EL0
            || reg == SysReg::CNTVCT_EL0
            || reg == SysReg::SPSEL
    }

    /// Read an owned system register, or `None` when the interpreter owns it.
    pub fn read(&self, reg: SysReg) -> Option<u64> {
        if reg == SysReg::SCTLR_EL1 {
            Some(self.sctlr_el1)
        } else if reg == SysReg::TTBR0_EL1 {
            Some(self.ttbr0_el1)
        } else if reg == TTBR1_EL1 {
            Some(self.ttbr1_el1)
        } else if reg == SysReg::TCR_EL1 {
            Some(self.tcr_el1)
        } else if reg == MAIR_EL1 {
            Some(self.mair_el1)
        } else if reg == SysReg::MIDR_EL1 {
            Some(self.midr_el1)
        } else if reg == TPIDR_EL1 {
            Some(self.tpidr_el1)
        } else if reg == SP_EL0 {
            Some(self.sp_el0)
        } else if reg == SPSR_EL1 {
            Some(self.spsr_el1)
        } else if reg == ELR_EL1 {
            Some(self.elr_el1)
        } else if reg == VBAR_EL1 {
            Some(self.vbar_el1)
        } else if reg == CPACR_EL1 {
            Some(self.cpacr_el1)
        } else if reg == ESR_EL1 {
            Some(self.esr_el1)
        } else if reg == FAR_EL1 {
            Some(self.far_el1)
        } else if reg == CNTV_CTL_EL0 {
            Some(self.cntv_ctl_el0)
        } else if reg == CNTV_CVAL_EL0 {
            Some(self.cntv_cval_el0)
        } else if reg == CNTV_TVAL_EL0 {
            Some(self.cntv_cval_el0.saturating_sub(self.cntvct_el0))
        } else if reg == CNTP_CTL_EL0 {
            Some(self.cntp_ctl_el0)
        } else if reg == CNTP_CVAL_EL0 {
            Some(self.cntp_cval_el0)
        } else if reg == CNTP_TVAL_EL0 {
            Some(self.cntp_cval_el0.saturating_sub(self.cntvct_el0))
        } else if reg == CNTKCTL_EL1 {
            Some(self.cntkctl_el1)
        } else if reg == SysReg::CURRENT_EL {
            Some((self.current_el as u64) << 2)
        } else if reg == SysReg::DAIF {
            Some(self.daif)
        } else if reg == SysReg::MPIDR_EL1 {
            Some(self.mpidr_el1)
        } else if reg == SysReg::CNTFRQ_EL0 {
            Some(self.cntfrq_el0)
        } else if reg == SysReg::CNTVCT_EL0 {
            Some(self.cntvct_el0)
        } else if reg == SysReg::SPSEL {
            Some(self.spsel)
        } else {
            None
        }
    }

    /// Write an owned system register. Returns `false` when the interpreter owns it.
    ///
    /// Writes to read-only registers (`CurrentEL`, `MPIDR_EL1`, `CNTVCT_EL0`) are accepted and
    /// ignored, as the architecture does not trap them at this privilege level.
    pub fn write(&mut self, reg: SysReg, value: u64) -> bool {
        if reg == SysReg::SCTLR_EL1 {
            self.sctlr_el1 = value;
        } else if reg == SysReg::TTBR0_EL1 {
            self.ttbr0_el1 = value;
        } else if reg == TTBR1_EL1 {
            self.ttbr1_el1 = value;
        } else if reg == SysReg::TCR_EL1 {
            self.tcr_el1 = value;
        } else if reg == MAIR_EL1 {
            self.mair_el1 = value;
        } else if reg == SysReg::MIDR_EL1 {
            // Read-only.
        } else if reg == TPIDR_EL1 {
            self.tpidr_el1 = value;
        } else if reg == SP_EL0 {
            self.sp_el0 = value;
        } else if reg == SPSR_EL1 {
            self.spsr_el1 = value;
        } else if reg == ELR_EL1 {
            self.elr_el1 = value;
        } else if reg == VBAR_EL1 {
            self.vbar_el1 = value;
        } else if reg == CPACR_EL1 {
            self.cpacr_el1 = value;
        } else if reg == ESR_EL1 {
            self.esr_el1 = value;
        } else if reg == FAR_EL1 {
            self.far_el1 = value;
        } else if reg == CNTV_CTL_EL0 {
            self.cntv_ctl_el0 = (value & 0x3) | (self.cntv_ctl_el0 & 0x4);
        } else if reg == CNTV_CVAL_EL0 {
            self.cntv_cval_el0 = value;
        } else if reg == CNTV_TVAL_EL0 {
            self.cntv_cval_el0 = tval_to_cval(self.cntvct_el0, value);
        } else if reg == CNTP_CTL_EL0 {
            self.cntp_ctl_el0 = (value & 0x3) | (self.cntp_ctl_el0 & 0x4);
        } else if reg == CNTP_CVAL_EL0 {
            self.cntp_cval_el0 = value;
        } else if reg == CNTP_TVAL_EL0 {
            self.cntp_cval_el0 = tval_to_cval(self.cntvct_el0, value);
        } else if reg == CNTKCTL_EL1 {
            self.cntkctl_el1 = value;
        } else if reg == SysReg::DAIF {
            self.daif = value & DAIF_MASK;
        } else if reg == SysReg::SPSEL {
            self.spsel = value & 1;
        } else if reg == SysReg::CNTFRQ_EL0 {
            self.cntfrq_el0 = value;
        } else if Self::owns(reg) {
            // CurrentEL, MPIDR_EL1 and CNTVCT_EL0 are read-only.
        } else {
            return false;
        }
        true
    }
}

/// Architecture TVAL is a signed 32-bit delta from the current counter.
fn tval_to_cval(now: u64, value: u64) -> u64 {
    now.wrapping_add_signed((value as u32 as i32) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_values() {
        let regs = SysRegFile::new(3);
        assert_eq!(regs.current_el(), 1);
        assert_eq!(regs.read(SysReg::CURRENT_EL), Some(4));
        assert_eq!(regs.daif(), DAIF_MASK);
        assert!(!regs.mmu_enabled());
        assert_eq!(regs.mpidr_el1(), 0x8000_0003);
        assert_eq!(regs.cntfrq_el0(), DEFAULT_CNTFRQ);
        assert_eq!(regs.spsel(), 1);
        assert_eq!(regs.midr_el1(), 0x411f_d070);
    }

    #[test]
    fn read_write_round_trip_and_ownership() {
        let mut regs = SysRegFile::new(0);
        assert!(regs.write(SysReg::SCTLR_EL1, 0x30d0_0801));
        assert!(regs.mmu_enabled());
        assert_eq!(regs.read(SysReg::SCTLR_EL1), Some(0x30d0_0801));
        assert!(regs.write(SysReg::TTBR0_EL1, 0x4000_0000));
        assert!(regs.write(TTBR1_EL1, 0xffff_0000_0000_0000));
        assert!(regs.write(SysReg::TCR_EL1, 0x0101_0510));
        assert!(regs.write(MAIR_EL1, 0x0000_00ff_0000_0044));
        assert_eq!(regs.ttbr0_el1(), 0x4000_0000);
        assert_eq!(regs.ttbr1_el1(), 0xffff_0000_0000_0000);
        assert_eq!(regs.tcr_el1(), 0x0101_0510);
        assert_eq!(regs.mair_el1(), 0x0000_00ff_0000_0044);
        assert!(regs.write(SysReg::DAIF, u64::MAX));
        assert_eq!(regs.daif(), DAIF_MASK);
        assert!(regs.write(SysReg::SPSEL, 0));
        assert_eq!(regs.spsel(), 0);
        // Read-only registers accept writes but keep their value.
        assert!(regs.write(SysReg::CURRENT_EL, 0));
        assert_eq!(regs.read(SysReg::CURRENT_EL), Some(4));
        assert!(regs.write(SysReg::MPIDR_EL1, 0));
        assert_eq!(regs.read(SysReg::MPIDR_EL1), Some(0x8000_0000));
        // Registers the interpreter owns are not claimed.
        assert!(!SysRegFile::owns(SysReg::NZCV));
        assert!(!regs.write(SysReg::NZCV, 0));
        assert_eq!(regs.read(SysReg::NZCV), None);
    }

    #[test]
    fn timer_registers_and_expiry() {
        let mut regs = SysRegFile::new(0);
        regs.set_cntvct_el0(1000);
        assert!(regs.write(CNTV_TVAL_EL0, 50));
        assert_eq!(regs.read(CNTV_CVAL_EL0), Some(1050));
        assert!(regs.write(CNTV_CTL_EL0, 1));
        assert_eq!(regs.service_timers(), (false, false));
        regs.set_cntvct_el0(1050);
        assert_eq!(regs.service_timers(), (false, true));
        assert_eq!(regs.read(CNTV_CTL_EL0).unwrap() & 4, 4);
        assert!(regs.write(CNTV_CTL_EL0, 0));
        assert_eq!(regs.service_timers(), (false, false));
        assert!(regs.write(CNTV_TVAL_EL0, (-50i32) as u32 as u64));
        assert_eq!(regs.read(CNTV_CVAL_EL0), Some(1000));

        regs.set_cntvct_el0(2000);
        assert!(regs.write(CNTP_TVAL_EL0, 10));
        assert!(regs.write(CNTP_CTL_EL0, 1));
        regs.set_cntvct_el0(2010);
        assert_eq!(regs.service_timers(), (true, false));
    }

    #[test]
    fn counter_advances_and_is_settable() {
        let mut regs = SysRegFile::new(0);
        assert_eq!(regs.cntvct_el0(), 0);
        regs.advance_counter();
        regs.advance_counter();
        assert_eq!(regs.read(SysReg::CNTVCT_EL0), Some(2));
        regs.set_cntvct_el0(0x1234);
        assert_eq!(regs.cntvct_el0(), 0x1234);
    }
}
