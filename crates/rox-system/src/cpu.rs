//! The Arm CPU model for the S executor.
//!
//! This is a thin, honest layer over [`rox_state::CpuState`]: the interpreter owns the
//! general-purpose registers, PC, SP, NZCV and the FP control words, while this module adds
//! the system-mode state (exception level and the [`SysRegFile`]) and implements the handful
//! of system instructions that user-mode T0 deliberately reports as unsupported.
//!
//! Each vCPU is one `ArmCpu`: it starts at EL1 and models EL0/EL1 entry and return, with
//! banked SP_EL0/SP_EL1, SPSR/ELR restoration in `ERET`, and lower-EL SVC/IRQ vector entry.
//! The machine owns one context per vCPU and samples the scheduled vCPU's translation
//! registers and current EL into [`crate::SystemMemory`] before each step (boot starts with
//! the MMU off). `SVC` from EL1 still stops the CPU for the machine loop to inspect; `SVC`
//! from EL0 is vectored by the machine.

use rox_a64::{Op, Persona, SysOp, decode};
use rox_interp::{self, Trap as InterpTrap};
use rox_mem::Memory;
use rox_state::CpuState;

use crate::exclusive::GlobalMonitor;
use crate::gic::{SharedGic, is_icc};
use crate::memory::{CpuMemState, CpuMemory, SystemMemory};
use crate::mmu::{MmuConfig, TlbInvalidate};
use crate::sysreg::SysRegFile;
use crate::trap::SystemTrap;

/// Diagnostic tracing switches, sampled once when the vCPU is created.
///
/// They must not be read from the environment per instruction: std::env is protected by a
/// process-global lock, and two vCPU threads polling it every instruction serialize on that
/// lock (the first host-thread measurements lost about half their throughput to it).
#[derive(Clone, Copy, Debug, Default)]
struct TraceFlags {
    pc: bool,
    delay: bool,
    call: bool,
    elr: bool,
    sp: bool,
    cpu: bool,
    el0: bool,
}

impl TraceFlags {
    fn from_env() -> Self {
        let on = |name: &str| std::env::var_os(name).is_some();
        TraceFlags {
            pc: on("ROX_PC_TRACE"),
            delay: on("ROX_DELAY_TRACE"),
            call: on("ROX_CALL_TRACE"),
            elr: on("ROX_ELR_TRACE"),
            sp: on("ROX_SP_TRACE"),
            cpu: on("ROX_CPU_TRACE"),
            el0: on("ROX_EL0_TRACE"),
        }
    }
}

/// The shared machine state a vCPU needs for one instruction.
///
/// Every field is a shared reference or a Copy stage-1 configuration, so a context can be
/// built per instruction without moving anything out of the machine. It carries the vCPU's
/// own CpuMemState (page tables, exception level and fault slot) and the machine-wide
/// exclusive monitor and GIC, which is exactly what a concurrent vCPU may not share with a
/// sibling through the CPU struct.
pub(crate) struct StepContext<'a> {
    pub memory: &'a SystemMemory,
    pub state: &'a CpuMemState,
    pub monitor: &'a GlobalMonitor,
    pub gic: &'a SharedGic,
}

/// An Arm vCPU: architectural state plus the system-register file.
#[derive(Clone, Copy, Debug)]
pub struct ArmCpu {
    state: CpuState,
    sysregs: SysRegFile,
    /// Index of this vCPU's GIC redistributor and CPU interface.
    gic_cpu: u32,
    el: u8,
    mmu_sync_pending: bool,
    /// A decoded `TLBI` this vCPU executed; the executor applies it once the instruction
    /// retires, so the invalidation is ordered with the guest's DSB/ISB sequence.
    tlb_invalidate: Option<TlbInvalidate>,
    /// A cache-maintenance instruction a translated block executed. The dispatcher runs it
    /// through the code-cache model before the next instruction, which is where a line that
    /// publishes translated code drops the stale blocks.
    cache_maintenance: Option<u32>,
    /// A translated `WFI`/`WFE` retired and the vCPU has to yield to its scheduler, exactly as
    /// the interpreter's [crate::SystemTrap::Wait] path does.
    wait_pending: bool,
    el0_fetch_count: u64,
    delay_trace_count: u64,
    pub(crate) exclusive_pair_high: u64,
    trace: TraceFlags,
}

impl ArmCpu {
    /// Create a vCPU at EL1 with the MMU off and all interrupts masked.
    ///
    /// `cpu_id` is both the MPIDR affinity and the GIC CPU-interface index, which matches the
    /// single-vCPU machine. Machines with a non-zero boot affinity use
    /// [`ArmCpu::with_affinity`].
    pub fn new(cpu_id: u32) -> Self {
        ArmCpu::with_affinity(cpu_id, cpu_id)
    }

    /// Create a vCPU with separate GIC CPU-interface index and MPIDR affinity.
    pub fn with_affinity(gic_cpu: u32, affinity: u32) -> Self {
        ArmCpu {
            state: CpuState::new(),
            sysregs: SysRegFile::new(affinity),
            gic_cpu,
            el: 1,
            mmu_sync_pending: false,
            tlb_invalidate: None,
            cache_maintenance: None,
            wait_pending: false,
            el0_fetch_count: 0,
            delay_trace_count: 0,
            exclusive_pair_high: 0,
            trace: TraceFlags::from_env(),
        }
    }

    /// Reset the vCPU and set the guest entry point and stack pointer.
    ///
    /// `cpu_id` is the MPIDR affinity value. The GIC CPU-interface index is preserved, so a
    /// PSCI CPU_ON can restart a secondary without moving its redistributor.
    pub fn reset(&mut self, cpu_id: u32, entry: u64, sp: u64) {
        self.state = CpuState::new();
        self.state.pc = entry;
        self.state.sp = sp;
        self.sysregs = SysRegFile::new(cpu_id);
        self.sysregs.set_sp_el1(sp);
        self.el = 1;
        self.mmu_sync_pending = false;
        self.tlb_invalidate = None;
        self.cache_maintenance = None;
        self.wait_pending = false;
        self.el0_fetch_count = 0;
        self.delay_trace_count = 0;
        self.exclusive_pair_high = 0;
    }

    /// Index of this vCPU's GIC redistributor/CPU interface.
    pub const fn gic_cpu(&self) -> u32 {
        self.gic_cpu
    }

    /// Set the GIC CPU-interface index (used when the machine builds its vCPU vector).
    pub fn set_gic_cpu(&mut self, cpu: u32) {
        self.gic_cpu = cpu;
    }

    /// MPIDR affinity value.
    pub const fn affinity(&self) -> u64 {
        self.sysregs.mpidr_el1() & 0x00ff_ffff
    }

    /// The guest architectural state consumed by the interpreter.
    pub fn state(&self) -> &CpuState {
        &self.state
    }

    /// Mutable guest architectural state.
    pub fn state_mut(&mut self) -> &mut CpuState {
        &mut self.state
    }

    /// The system-register file.
    pub fn sysregs(&self) -> &SysRegFile {
        &self.sysregs
    }

    /// Mutable system-register file.
    pub fn sysregs_mut(&mut self) -> &mut SysRegFile {
        &mut self.sysregs
    }

    /// Current exception level (0 or 1).
    pub const fn el(&self) -> u8 {
        self.el
    }

    /// Switch exception level and publish the new translation regime.
    pub fn set_el(&mut self, el: u8) {
        self.el = el & 1;
        self.sysregs.set_current_el(self.el);
        self.mmu_sync_pending = true;
    }

    /// Whether an `ISB` has occurred since the last translation sync.
    pub const fn mmu_sync_pending(&self) -> bool {
        self.mmu_sync_pending
    }

    /// Clear the pending translation sync (after the machine applied it).
    pub fn clear_mmu_sync_pending(&mut self) {
        self.mmu_sync_pending = false;
    }

    /// Take a pending TLB-invalidate request (a decoded guest TLBI) from this vCPU.
    pub fn take_tlb_invalidate(&mut self) -> Option<TlbInvalidate> {
        self.tlb_invalidate.take()
    }

    /// Take the cache-maintenance word a translated block executed.
    ///
    /// The executor runs it through the code cache after retirement, which is where a line that
    /// covers translated code drops the stale blocks before the next instruction.
    pub fn take_cache_maintenance(&mut self) -> Option<u32> {
        self.cache_maintenance.take()
    }

    /// Whether a translated `WFI`/`WFE` asked this vCPU to yield to its scheduler.
    pub const fn wait_pending(&self) -> bool {
        self.wait_pending
    }

    /// Clear the pending idle wait after the dispatcher accounted for it.
    pub fn clear_wait_pending(&mut self) {
        self.wait_pending = false;
    }

    /// The stage-1 translation configuration sampled from the system registers.
    ///
    /// The machine loop installs this into `crate::SystemMemory` before each step, so a
    /// guest `MSR` to SCTLR_EL1, TTBR0_EL1, TCR_EL1 or MAIR_EL1 takes effect on the next
    /// instruction.
    pub fn mmu_config(&self) -> MmuConfig {
        MmuConfig::from_sysregs(
            self.sysregs.sctlr_el1(),
            self.sysregs.ttbr0_el1(),
            self.sysregs.ttbr1_el1(),
            self.sysregs.tcr_el1(),
            self.sysregs.mair_el1(),
        )
    }

    /// Whether PSTATE.I masks IRQs.
    pub const fn irq_masked(&self) -> bool {
        self.sysregs.daif() & (1 << 7) != 0
    }

    /// Service the architectural timers, returning the interrupt ID to assert.
    pub fn service_timer(&mut self) -> Option<u32> {
        let (physical, virtual_timer) = self.sysregs.service_timers();
        if physical {
            Some(30)
        } else if virtual_timer {
            Some(27)
        } else {
            None
        }
    }

    /// PSTATE as far as it is modelled: NZCV, DAIF, EL and SPSel.
    pub fn pstate(&self) -> u32 {
        (self.state.nzcv & 0xf000_0000)
            | ((self.sysregs.daif() as u32) & 0x3c0)
            | (((self.el as u32) & 3) << 2)
            | ((self.sysregs.spsel() as u32) & 1)
    }

    /// The architectural state and the machine-owned registers, borrowed disjointly.
    ///
    /// A system-instruction helper call needs both at once: the generated block already holds a
    /// `*mut CpuState`, and the thunk runs against the register file, the pending machine
    /// actions and the translation-sync flag. Destructuring here is what makes both borrows
    /// legal without aliasing.
    pub(crate) fn system_parts(&mut self) -> (&mut CpuState, SysRegParts<'_>) {
        let ArmCpu {
            state,
            sysregs,
            mmu_sync_pending,
            tlb_invalidate,
            cache_maintenance,
            wait_pending,
            gic_cpu,
            ..
        } = self;
        (
            state,
            SysRegParts {
                sysregs,
                mmu_sync: mmu_sync_pending,
                tlb_invalidate,
                cache_maintenance,
                wait_pending,
                gic_cpu: *gic_cpu,
            },
        )
    }

    pub(crate) fn retire(&mut self, pc: u64) {
        self.state.pc = pc.wrapping_add(4);
        self.sysregs.advance_counter();
    }

    /// Fetch, decode and execute one instruction.
    ///
    /// This is [`rox_interp::step`] with its fetch hoisted, because the system shim needs the
    /// decoded word to recognise `MRS`/`MSR`, `SVC` and `HVC`/`SMC` before the interpreter
    /// rejects them. Everything else is handed to [`rox_interp::execute`].
    pub fn step(&mut self, mem: &mut impl Memory) -> Result<(), SystemTrap> {
        self.step_inner(mem, None, None)
    }

    /// Execute one instruction with access to the GIC CPU interface.
    pub fn step_with_gic(
        &mut self,
        mem: &mut impl Memory,
        gic: &SharedGic,
    ) -> Result<(), SystemTrap> {
        self.step_inner(mem, Some(gic), None)
    }

    /// Execute one instruction through this vCPU's own memory view and machine context.
    ///
    /// This is the system-mode entry point: it uses the vCPU's own stage-1 regime for
    /// translation, the machine-wide exclusive monitor for LDXR/STXR and LSE atomics, and the
    /// shared GIC for the ICC_* system registers.
    pub(crate) fn step_system(
        &mut self,
        mem: &mut CpuMemory<'_>,
        ctx: &StepContext<'_>,
    ) -> Result<(), SystemTrap> {
        self.step_inner(mem, Some(ctx.gic), Some(ctx))
    }

    fn step_inner(
        &mut self,
        mem: &mut impl Memory,
        gic: Option<&SharedGic>,
        ctx: Option<&StepContext<'_>>,
    ) -> Result<(), SystemTrap> {
        let pc = self.state.pc;
        if self.trace.pc && (pc == 0xffff_8000_80b6_5414 || pc == 0xffff_8000_8001_1528) {
            let sr = self.sysregs;
            eprintln!(
                "PC {pc:#x} x0={:#x} x1={:#x} x2={:#x} x3={:#x} x30={:#x} sp={:#x} el={} esr={:#x} far={:#x} spsr={:#x}",
                self.state.xr(0),
                self.state.xr(1),
                self.state.xr(2),
                self.state.xr(3),
                self.state.xr(30),
                self.state.sp,
                self.el,
                sr.esr_el1(),
                sr.far_el1(),
                sr.spsr_el1()
            );
        }
        if self.trace.delay
            && (0xffff_8000_80b2_fbf0..=0xffff_8000_80b2_fcc0).contains(&pc)
            && self.delay_trace_count < 512
        {
            self.delay_trace_count += 1;
            eprintln!(
                "DELAY pc={pc:#x} x0={:#x} x30={:#x} sp={:#x} el={} cntvct={:#x}",
                self.state.xr(0),
                self.state.xr(30),
                self.state.sp,
                self.el,
                self.sysregs.cntvct_el0()
            );
        }
        if self.trace.call && (0xffff_8000_812c_2700..=0xffff_8000_812c_2990).contains(&pc) {
            eprintln!(
                "CALL pc={pc:#x} x0={:#x} x19={:#x} x20={:#x} x21={:#x} x22={:#x} x23={:#x} x24={:#x} x25={:#x} x26={:#x} x30={:#x}",
                self.state.xr(0),
                self.state.xr(19),
                self.state.xr(20),
                self.state.xr(21),
                self.state.xr(22),
                self.state.xr(23),
                self.state.xr(24),
                self.state.xr(25),
                self.state.xr(26),
                self.state.xr(30)
            );
        }
        if self.el == 0 && self.el0_fetch_count < 100 && self.trace.elr {
            self.el0_fetch_count += 1;
            eprintln!("EL0 fetch pc={pc:#x}");
        }
        let word = mem.fetch(pc).map_err(|error| {
            if self.el == 0 && self.trace.elr {
                eprintln!("EL0 fetch fault pc={pc:#x} error={error:?}");
            }
            SystemTrap::MemoryFault { pc, error }
        })?;

        // The current decoder's exception mask only recognises SVC (HVC/SMC have a different
        // low opcode), and its hint mask mis-reads WFI/WFE as NOP. Intercept the fixed
        // encodings here until the decoder is fixed; this also gives the system loop the
        // 16-bit exception immediate without depending on a user-mode Trap.
        let exception = word & 0xFFE0_001F;
        let imm = ((word >> 5) & 0xffff) as u16;
        if exception == 0xD400_0001 {
            return Err(SystemTrap::Svc { pc, imm });
        }
        if exception == 0xD400_0002 {
            return Err(SystemTrap::Hvc { pc, imm });
        }
        if exception == 0xD400_0003 {
            return Err(SystemTrap::Smc { pc, imm });
        }
        if word == 0xD503_207F || word == 0xD503_205F {
            return Err(SystemTrap::Wait { pc });
        }
        if let Some(result) = self.exec_exclusive_pair(word, mem, ctx) {
            return result;
        }
        if is_prefetch_noop(word) {
            self.retire(pc);
            return Ok(());
        }
        // Keep the per-instruction cost of the TLBI check to one mask-and-compare, like the
        // cache-maintenance checks below: only a word in the TLBI encoding space reads the
        // operand register.
        if is_tlbi_space(word) {
            let operand = self.state.xr((word & 0x1f) as rox_a64::Reg);
            let invalidation = decode_tlbi(word, operand).unwrap_or(TlbInvalidate::Unsupported);
            // Record the decoded invalidation. The executor applies it as soon as this
            // instruction retires: a whole-TLB form bumps the machine epoch, a fine-grained
            // form is published to the machine journal that every vCPU replays before its
            // next translation. Applying at retirement keeps the TLBI ordered after the
            // page-table stores that preceded it and before the DSB/ISB that follow it.
            self.tlb_invalidate = Some(invalidation);
            self.retire(pc);
            return Ok(());
        }
        if is_cache_maintenance_noop(word) {
            // No data/instruction caches are modelled; the maintenance operation is a no-op.
            // DC ZVA is excluded because the interpreter implements its zeroing semantics.
            self.retire(pc);
            return Ok(());
        }
        if is_daif_immediate(word) {
            // MSR DAIFSet/DAIFClr, #imm4. Interrupt delivery is not modelled, but track the
            // mask so MRS DAIF and ERET see the kernel's state.
            let mask = (((word >> 8) & 0xf) as u64) << 6;
            let current = self.sysregs.daif();
            // DAIFSet encodes bit 5 = 0, DAIFClr bit 5 = 1.
            let value = if word & 0x20 == 0 {
                current | mask
            } else {
                current & !mask
            };
            self.sysregs.write(rox_a64::SysReg::DAIF, value);
            self.retire(pc);
            return Ok(());
        }
        if word == 0xD69F_03E0 {
            // ERET: restore PC/DAIF/NZCV/SPSel from ELR_EL1/SPSR_EL1. Early EFI-stub and
            // kernel boot code uses this before exception vectors are installed.
            // PSTATE.M[3:2] == 1 identifies EL1 (EL1t or EL1h); EL0/EL2/EL3 are not
            // implemented yet.
            let spsr = self.sysregs.spsr_el1();
            let target_el = ((spsr >> 2) & 0x3) as u8;
            if target_el > 1 {
                return Err(SystemTrap::Unimplemented { pc, word });
            }
            let target_spsel = (spsr & 1) as u8;
            if self.trace.sp {
                eprintln!(
                    "ERET target={target_el} spsel={target_spsel} elr={:#x} spsr={:#x} sp_el0={:#x} sp_el1={:#x} state.sp={:#x} ttbr0={:#x} cur_el={}",
                    self.sysregs.elr_el1(),
                    spsr,
                    self.sysregs.sp_el0(),
                    self.sysregs.sp_el1(),
                    self.state.sp,
                    self.sysregs.ttbr0_el1(),
                    self.el
                );
            }
            if target_el == 0 && self.trace.elr {
                eprintln!(
                    "ERET->EL0 elr={:#x} spsr={:#x} sp_el0={:#x}",
                    self.sysregs.elr_el1(),
                    spsr,
                    self.sysregs.sp_el0()
                );
            }
            let current_uses_sp0 = self.el == 0 || self.sysregs.spsel() == 0;
            let target_uses_sp0 = target_el == 0 || target_spsel == 0;
            if current_uses_sp0 != target_uses_sp0 {
                if current_uses_sp0 {
                    self.sysregs.write(crate::sysreg::SP_EL0, self.state.sp);
                    self.state.sp = self.sysregs.sp_el1();
                } else {
                    self.sysregs.set_sp_el1(self.state.sp);
                    self.state.sp = self.sysregs.sp_el0();
                }
            }
            self.state.pc = self.sysregs.elr_el1();
            self.state.nzcv = (self.state.nzcv & !0xf000_0000) | ((spsr as u32) & 0xf000_0000);
            self.sysregs.write(rox_a64::SysReg::DAIF, spsr & 0x3c0);
            self.sysregs
                .write(rox_a64::SysReg::SPSEL, u64::from(target_spsel));
            self.set_el(target_el);
            self.sysregs.advance_counter();
            return Ok(());
        }

        let inst = decode(word, pc, &Persona::baseline());

        if let Some(ctx) = ctx {
            match &inst.op {
                Op::LoadStoreExclusive {
                    rt,
                    rs,
                    rn,
                    size,
                    load,
                    pair: false,
                    vector,
                    ..
                } => {
                    return self.exec_exclusive_single(
                        &inst, mem, ctx, *rt, *rs, *rn, *size, *load, *vector,
                    );
                }
                Op::Atomic {
                    rs,
                    rt,
                    rn,
                    size,
                    op,
                    ..
                } => {
                    return self.exec_atomic_system(&inst, ctx, *rs, *rt, *rn, *size, *op);
                }
                Op::System { op: SysOp::Clrex } => {
                    ctx.monitor.clear(self.gic_cpu() as usize);
                }
                _ => {}
            }
        }

        if let Op::System { op } = inst.op {
            match op {
                SysOp::Mrs { rt, reg } if SysRegFile::owns(reg) => {
                    if rt != 31
                        && let Some(value) = self.sysregs.read(reg)
                    {
                        if self.trace.cpu
                            && (reg == crate::sysreg::TPIDR_EL1
                                || reg == rox_a64::SysReg::MPIDR_EL1)
                        {
                            eprintln!("MRS {reg:?} -> {value:#x} at pc={pc:#x}");
                        }
                        if self.trace.el0
                            && (reg == crate::sysreg::ESR_EL1
                                || reg == crate::sysreg::FAR_EL1
                                || reg == crate::sysreg::SPSR_EL1)
                        {
                            eprintln!("MRS {reg:?} -> {value:#x} at pc={pc:#x}");
                        }
                        self.state.set_xr(rt, value);
                    }
                    self.retire(pc);
                    return Ok(());
                }
                SysOp::Msr { rt, reg } if SysRegFile::owns(reg) => {
                    let value = self.state.xr(rt);
                    if self.trace.cpu {
                        if reg == crate::sysreg::TPIDR_EL1 {
                            eprintln!("MSR TPIDR_EL1 <- {value:#x} at pc={pc:#x}");
                        } else if reg == rox_a64::SysReg::TCR_EL1 {
                            eprintln!("MSR TCR_EL1 <- {value:#x} at pc={pc:#x}");
                        } else if reg == rox_a64::SysReg::TTBR0_EL1 {
                            eprintln!("MSR TTBR0_EL1 <- {value:#x} at pc={pc:#x}");
                        } else if reg == crate::sysreg::TTBR1_EL1 {
                            eprintln!(
                                "MSR TTBR1_EL1 <- {value:#x} at pc={pc:#x} lr={:#x} x0={:#x} x1={:#x} x2={:#x}",
                                self.state.xr(30),
                                self.state.xr(0),
                                self.state.xr(1),
                                self.state.xr(2)
                            );
                        } else if reg == rox_a64::SysReg::SCTLR_EL1 {
                            eprintln!("MSR SCTLR_EL1 <- {value:#x} at pc={pc:#x}");
                        }
                    }
                    if self.trace.sp {
                        if reg == crate::sysreg::SP_EL0 {
                            eprintln!(
                                "MSR SP_EL0 <- {value:#x} at pc={pc:#x} el={} spsel={}",
                                self.el,
                                self.sysregs.spsel()
                            );
                        } else if reg == rox_a64::SysReg::SPSEL {
                            eprintln!("MSR SPSEL <- {value:#x} at pc={pc:#x} el={}", self.el);
                        }
                    }
                    if reg == crate::sysreg::ELR_EL1 && self.trace.elr {
                        eprintln!("MSR ELR_EL1 <- {value:#x} at pc={pc:#x}");
                    }
                    self.sysregs.write(reg, value);
                    self.retire(pc);
                    return Ok(());
                }
                SysOp::Mrs { rt, reg } if is_icc(reg) => {
                    let value = gic.map_or(0, |gic| {
                        gic.lock().unwrap().read_icc_cpu(self.gic_cpu as usize, reg)
                    });
                    if rt != 31 {
                        self.state.set_xr(rt, value);
                    }
                    self.retire(pc);
                    return Ok(());
                }
                SysOp::Msr { rt, reg } if is_icc(reg) => {
                    if let Some(gic) = gic {
                        gic.lock().unwrap().write_icc_cpu(
                            self.gic_cpu as usize,
                            reg,
                            self.state.xr(rt),
                        );
                    }
                    self.retire(pc);
                    return Ok(());
                }
                // For bring-up, registers not modelled by the system file or the interpreter
                // read as zero and writes are ignored. This lets early firmware/kernel code
                // probe feature registers; the real GIC/timer registers are added explicitly
                // as they become needed.
                SysOp::Mrs { rt, reg } if !interp_owns_mrs(reg) => {
                    if rt != 31 {
                        self.state.set_xr(rt, fallback_mrs(reg));
                    }
                    self.retire(pc);
                    return Ok(());
                }
                SysOp::Msr { reg, .. } if !interp_owns_msr(reg) => {
                    self.retire(pc);
                    return Ok(());
                }
                _ => {}
            }
        }

        let is_isb = matches!(inst.op, Op::System { op: SysOp::Isb });
        match rox_interp::execute(&mut self.state, mem, &inst) {
            Ok(()) => {
                if is_isb {
                    self.mmu_sync_pending = true;
                }
                self.sysregs.advance_counter();
                Ok(())
            }
            Err(trap) => Err(map_trap(trap, pc)),
        }
    }
}

/// The parts of a vCPU that a system-register helper call reaches.
///
/// The architectural register file is passed to the helper separately as `*mut CpuState`; this
/// holds exactly the machine-owned fields a translated `MRS`/`MSR` reads or writes. They are
/// disjoint from [CpuState], which is what lets the dispatcher lend both to one block invocation
/// at the same time without aliasing a `&mut ArmCpu`.
pub(crate) struct SysRegParts<'a> {
    /// The vCPU's system-register file.
    pub(crate) sysregs: &'a mut SysRegFile,
    /// Set by a write: the dispatcher must republish this vCPU's stage-1 regime (and re-read its
    /// interrupt mask) before the next instruction, exactly as it does after an `ISB`.
    pub(crate) mmu_sync: &'a mut bool,
    /// Set by `TLBI`: the decoded invalidation the dispatcher applies to the machine's TLB and
    /// translated code once the instruction retires, exactly as the interpreter's step does.
    pub(crate) tlb_invalidate: &'a mut Option<TlbInvalidate>,
    /// Set by cache maintenance: the word the dispatcher runs through the code-cache model
    /// before the next instruction.
    pub(crate) cache_maintenance: &'a mut Option<u32>,
    /// Set by `WFI`/`WFE`: the vCPU has to yield to its scheduler after this block.
    pub(crate) wait_pending: &'a mut bool,
    /// This vCPU's GIC CPU-interface index, which selects the `ICC_*` registers.
    pub(crate) gic_cpu: u32,
}

/// Execute one system instruction (including `MSR DAIFSet`/`DAIFClr`) for a translated block.
///
/// This is the dispatch [`ArmCpu::step_inner`] performs for a system instruction, minus the
/// fetch and the tracing: `MRS`/`MSR`, the barriers, `WFI`/`WFE`, `TLBI` and cache maintenance.
/// The system dispatcher installs it as T1's [rox_t1::SysRegThunk], so a block containing one
/// stays translated instead of being refused whole. `DC ZVA` is the one form that writes guest
/// memory: the dispatcher's memory object owns that write, so its entry point performs it before
/// calling here (see `SystemJit`'s thunk), and a bare `exec_sysreg` reports it unhandled.
///
/// Returns 0 when the access completed (with `state.pc` advanced, exactly like a retired
/// instruction) and 1 for the three registers the reference interpreter itself supplies
/// (`CNTPCT_EL0`, `CTR_EL0`, `DCZID_EL0`) and for a word that is not a register-form system
/// instruction at all; the dispatcher then executes that one instruction itself, exactly as it
/// did before this template existed.
///
/// `CNTVCT_EL0` reads the counter the machine publishes per dispatch. On the one-instruction
/// schedule that is the interpreter's exact per-instruction value; inside a chained block it can
/// lag by the block length, which the architecture permits for a counter that only has to be
/// monotonically non-decreasing (it advances by the whole block at the next dispatch).
pub(crate) fn exec_sysreg(
    state: &mut CpuState,
    parts: &mut SysRegParts<'_>,
    gic: Option<&SharedGic>,
    pc: u64,
    word: u32,
) -> u64 {
    // `MSR DAIFSet/DAIFClr, #imm4` is not an MRS/MSR register encoding (it decodes as
    // unallocated), and it masks rather than replaces DAIF, so it is handled before the decode
    // exactly as the interpreter's step does.
    if is_daif_immediate(word) {
        let mask = (((word >> 8) & 0xf) as u64) << 6;
        let current = parts.sysregs.daif();
        // DAIFSet encodes bit 5 = 0, DAIFClr bit 5 = 1.
        let value = if word & 0x20 == 0 {
            current | mask
        } else {
            current & !mask
        };
        parts.sysregs.write(rox_a64::SysReg::DAIF, value);
        *parts.mmu_sync = true;
        state.pc = pc.wrapping_add(4);
        return 0;
    }
    // `WFI`/`WFE`. The interpreter raises its Wait trap from the raw encoding before decoding
    // (the decoder's hint mask reads them correctly, but the machine's own step intercepts them
    // first), so the translated path does the same: the dispatcher hands the vCPU back to its
    // scheduler after the block without advancing the architectural counter.
    if matches!(word, 0xD503_207F | 0xD503_205F) {
        *parts.wait_pending = true;
        state.pc = pc.wrapping_add(4);
        return 0;
    }
    // `PRFM`: a prefetch is an architectural hint, and no data/instruction caches are modelled,
    // so it retires without touching state. The system executor's own step has the same
    // raw-word check before it decodes; doing it here keeps a translated block and the
    // interpreter on the same instruction stream.
    if is_prefetch_noop(word) {
        state.pc = pc.wrapping_add(4);
        return 0;
    }
    // `TLBI`, in every encoding, including the EL2/EL3/range forms the decoder reports as
    // unallocated. The invalidation is recorded and applied by the dispatcher at retirement, so
    // it stays ordered after the page-table stores that preceded it and before the `DSB`/`ISB`
    // that follow it.
    if is_tlbi_space(word) {
        let operand = state.xr((word & 0x1f) as rox_a64::Reg);
        *parts.tlb_invalidate =
            Some(decode_tlbi(word, operand).unwrap_or(TlbInvalidate::Unsupported));
        state.pc = pc.wrapping_add(4);
        return 0;
    }
    // Cache and AT maintenance: no data/instruction caches are modelled, so the operation is a
    // no-op, but a line that publishes translated code must still drop the stale blocks. The
    // dispatcher runs it through the code-cache model before the next instruction.
    if is_cache_maintenance_noop(word) {
        *parts.cache_maintenance = Some(word);
        state.pc = pc.wrapping_add(4);
        return 0;
    }
    let Op::System { op } = decode(word, pc, &Persona::baseline()).op else {
        return 1;
    };
    match op {
        // The registers the system file owns: the value lives in the machine, and a write can
        // change the translation regime, the interrupt mask or a timer.
        SysOp::Mrs { rt, reg } if SysRegFile::owns(reg) => {
            if rt != 31
                && let Some(value) = parts.sysregs.read(reg)
            {
                state.set_xr(rt, value);
            }
            state.pc = pc.wrapping_add(4);
            0
        }
        SysOp::Msr { rt, reg } if SysRegFile::owns(reg) => {
            parts.sysregs.write(reg, state.xr(rt));
            // Every write may have changed the published regime (SCTLR/TCR/TTBR/MAIR) or the
            // interrupt mask (DAIF): the next instruction must be translated and dispatched
            // under the new configuration, which is what the pending-sync flag asks for.
            *parts.mmu_sync = true;
            state.pc = pc.wrapping_add(4);
            0
        }
        // The GIC CPU interface.
        SysOp::Mrs { rt, reg } if is_icc(reg) => {
            let value = gic.map_or(0, |gic| {
                gic.lock()
                    .unwrap()
                    .read_icc_cpu(parts.gic_cpu as usize, reg)
            });
            if rt != 31 {
                state.set_xr(rt, value);
            }
            state.pc = pc.wrapping_add(4);
            0
        }
        SysOp::Msr { rt, reg } if is_icc(reg) => {
            if let Some(gic) = gic {
                gic.lock()
                    .unwrap()
                    .write_icc_cpu(parts.gic_cpu as usize, reg, state.xr(rt));
            }
            // An SGI, a priority-mask or an end-of-interrupt write changes which interrupt a
            // vCPU has pending; the flag makes the dispatcher drop its memoised answer.
            *parts.mmu_sync = true;
            state.pc = pc.wrapping_add(4);
            0
        }
        // The registers whose architectural value the executor keeps on [CpuState]. The values
        // and the write masks are the interpreter's own.
        SysOp::Mrs { rt, reg } if state_mrs(reg) => {
            let value = if reg == rox_a64::SysReg::NZCV {
                u64::from(state.nzcv)
            } else if reg == rox_a64::SysReg::FPCR {
                u64::from(state.fpcr)
            } else if reg == rox_a64::SysReg::FPSR {
                u64::from(state.fpsr)
            } else {
                state.tpidr_el0
            };
            if rt != 31 {
                state.set_xr(rt, value);
            }
            state.pc = pc.wrapping_add(4);
            0
        }
        SysOp::Msr { rt, reg } if state_msr(reg) => {
            let value = state.xr(rt);
            if reg == rox_a64::SysReg::NZCV {
                state.nzcv = (value as u32) & 0xf000_0000;
            } else if reg == rox_a64::SysReg::FPCR {
                state.fpcr = value as u32;
            } else if reg == rox_a64::SysReg::FPSR {
                state.fpsr = value as u32;
            } else {
                state.tpidr_el0 = value;
            }
            state.pc = pc.wrapping_add(4);
            0
        }
        // Barriers. `DSB`/`DMB` order accesses that this functional model performs in program
        // order already, and `ISB` only has to make the dispatcher republish the translation
        // regime the preceding writes installed (the interpreter sets the same flag).
        SysOp::Isb => {
            *parts.mmu_sync = true;
            state.pc = pc.wrapping_add(4);
            0
        }
        SysOp::Dsb(_) | SysOp::Dmb(_) => {
            state.pc = pc.wrapping_add(4);
            0
        }
        SysOp::Wfi | SysOp::Wfe => {
            *parts.wait_pending = true;
            state.pc = pc.wrapping_add(4);
            0
        }
        // `DC ZVA` writes guest memory, which only the dispatcher's memory object can do; it
        // intercepts this word before calling here. Reporting it unhandled keeps that ownership
        // explicit instead of silently retiring a zeroing operation that did not happen.
        SysOp::Cache {
            op: rox_a64::CacheOp::DcZva,
            ..
        } => 1,
        SysOp::Cache { .. } => {
            *parts.cache_maintenance = Some(word);
            state.pc = pc.wrapping_add(4);
            0
        }
        // `CNTPCT_EL0`, `CTR_EL0` and `DCZID_EL0` are supplied by the reference interpreter
        // itself; let the dispatcher run the instruction so the two stay identical.
        SysOp::Mrs { reg, .. } if interp_owns_mrs(reg) || interp_owns_msr(reg) => 1,
        // Everything else reads as the conservative feature value the interpreter's fallback
        // reports and ignores writes, which is what lets early firmware and kernel code probe
        // feature registers without faulting.
        SysOp::Mrs { rt, reg } => {
            if rt != 31 {
                state.set_xr(rt, fallback_mrs(reg));
            }
            state.pc = pc.wrapping_add(4);
            0
        }
        SysOp::Msr { .. } => {
            state.pc = pc.wrapping_add(4);
            0
        }
        _ => 1,
    }
}

/// The system registers whose value lives on [CpuState] and which an `MRS` reads.
fn state_mrs(reg: rox_a64::SysReg) -> bool {
    matches!(
        reg,
        rox_a64::SysReg::NZCV
            | rox_a64::SysReg::FPCR
            | rox_a64::SysReg::FPSR
            | rox_a64::SysReg::TPIDR_EL0
            | rox_a64::SysReg::TPIDRRO_EL0
    )
}

/// The system registers whose value lives on [CpuState] and which an `MSR` writes.
///
/// `TPIDRRO_EL0` is read-only: a write to it retires without changing anything, which is what
/// the interpreter's fallback does for an unmodelled register.
fn state_msr(reg: rox_a64::SysReg) -> bool {
    matches!(
        reg,
        rox_a64::SysReg::NZCV
            | rox_a64::SysReg::FPCR
            | rox_a64::SysReg::FPSR
            | rox_a64::SysReg::TPIDR_EL0
    )
}

fn is_prefetch_noop(word: u32) -> bool {
    let op = word & 0xFFC0_0000;
    matches!(op, 0xF980_0000 | 0xF880_0000 | 0xF8A0_0000 | 0xD800_0000)
}

fn is_daif_immediate(word: u32) -> bool {
    let masked = word & 0xFFFF_F0FF;
    masked == 0xD503_40FF || masked == 0xD503_40DF
}

/// Conservative feature values for ID registers not otherwise modelled.
///
/// A minimal Armv8.0 EL1-only CPU with 48-bit PA, 16-bit ASIDs, 4 KiB granule, FP/AdvSIMD
/// present and no crypto/atomics/MTE/PAuth/SVE. Early Linux reads these to size TCR and choose
/// code paths; returning zero for all of them makes the kernel assume a 32-bit PA CPU.
fn fallback_mrs(reg: rox_a64::SysReg) -> u64 {
    use crate::sysreg::{ID_AA64MMFR0_EL1, ID_AA64PFR0_EL1};
    // Match QEMU -cpu cortex-a57, both for the boot alternatives and for errata selection.
    if reg == ID_AA64MMFR0_EL1 {
        0x1124
    } else if reg == ID_AA64PFR0_EL1 {
        // EL0/EL1 AArch64+AArch32, and GIC = 1: the GICv3 system-register CPU interface is
        // implemented (UEFI firmware picks its GIC driver from this field).
        0x0100_0022
    } else if reg == crate::sysreg::ID_AA64ISAR0_EL1 {
        0x11120
    } else if reg == crate::sysreg::ID_AA64DFR0_EL1 {
        0x10305106
    } else {
        0
    }
}

/// Registers for which the user-mode interpreter supplies an MRS value.
fn interp_owns_mrs(reg: rox_a64::SysReg) -> bool {
    reg == rox_a64::SysReg::NZCV
        || reg == rox_a64::SysReg::FPCR
        || reg == rox_a64::SysReg::FPSR
        || reg == rox_a64::SysReg::TPIDR_EL0
        || reg == rox_a64::SysReg::TPIDRRO_EL0
        || reg == rox_a64::SysReg::CNTPCT_EL0
        || reg == rox_a64::SysReg::MIDR_EL1
        || reg == rox_a64::SysReg::CTR_EL0
        || reg == rox_a64::SysReg::DCZID_EL0
}

/// Registers for which the user-mode interpreter handles MSR.
fn interp_owns_msr(reg: rox_a64::SysReg) -> bool {
    reg == rox_a64::SysReg::NZCV
        || reg == rox_a64::SysReg::FPCR
        || reg == rox_a64::SysReg::FPSR
        || reg == rox_a64::SysReg::TPIDR_EL0
}

/// Whether `word` is in the `TLBI` encoding space (`SYS #<op1>, C8, C<CRm>, #<op2>`).
///
/// This is the per-instruction fast test; [`decode_tlbi`] does the operand work only for a
/// word that matches.
#[inline]
fn is_tlbi_space(word: u32) -> bool {
    word & 0xFFF8_F000 == 0xD508_8000
}

/// Decode a `TLBI` instruction and its `Xt` operand into a TLB invalidation.
///
/// The supported forms are the EL1 stage-1 ones, whose encodings are `SYS #0, C8, C<CRm>,
/// #<op2>` with `CRm` 3 (inner-shareable `*IS`) or 7 (non-shareable):
///
/// | `op2` | `CRm=3` (IS) | `CRm=7` |
/// |-------|-------------|---------|
/// | 0 | `VMALLE1IS` | `VMALLE1` |
/// | 1 | `VAE1IS` | `VAE1` |
/// | 2 | `ASIDE1IS` | `ASIDE1` |
/// | 3 | `VAAE1IS` | `VAAE1` |
/// | 5 | `VALE1IS` | `VALE1` |
/// | 7 | `VAALE1IS` | `VAALE1` |
///
/// A VA operand packs `ASID` in `Xt[63:48]` and `VA[55:12]` in `Xt[43:0]` (this is how
/// Linux's `__TLBI_VADDR` builds it: `(addr >> 12) | asid << 48`). `VAE1`/`VALE1` use
/// that ASID; `VAAE1`/`VAALE1` ignore it and cover every ASID. `ASIDE1` reads the ASID
/// from `Xt[63:48]` too.
///
/// Any other TLBI encoding -- EL2/EL3 VMID forms (`IPAS2*`, `VMALLS12E1*`, `ALLE2/3*`),
/// FEAT_TLBIRANGE forms (`RV*`, `CRm` 2/6) and the reserved `op2` values -- returns
/// [`TlbInvalidate::Unsupported`], which the executor turns into a global flush.
///
/// Returns `None` when `word` is not in the TLBI encoding space.
pub fn decode_tlbi(word: u32, operand: u64) -> Option<TlbInvalidate> {
    // SYS `<op1>, C8, C<CRm>, <op2>`: bit21 (L) is zero, op0 is 0b01 and CRn is 8.
    if word & 0xFFF8_F000 != 0xD508_8000 {
        return None;
    }
    if (word >> 16) & 0x7 != 0 {
        return Some(TlbInvalidate::Unsupported);
    }
    let crm = (word >> 8) & 0xf;
    if crm != 3 && crm != 7 {
        return Some(TlbInvalidate::Unsupported);
    }
    let va = tlbi_va(operand);
    Some(match (word >> 5) & 0x7 {
        0 => TlbInvalidate::All,
        1 => TlbInvalidate::Va {
            va,
            asid: Some(tlbi_asid(operand)),
            leaf_only: false,
        },
        2 => TlbInvalidate::Asid {
            asid: tlbi_asid(operand),
        },
        3 => TlbInvalidate::Va {
            va,
            asid: None,
            leaf_only: false,
        },
        5 => TlbInvalidate::Va {
            va,
            asid: Some(tlbi_asid(operand)),
            leaf_only: true,
        },
        7 => TlbInvalidate::Va {
            va,
            asid: None,
            leaf_only: true,
        },
        _ => TlbInvalidate::Unsupported,
    })
}

/// The virtual address encoded in a TLBI VA operand: `Xt[43:0]` is `VA[55:12]`.
///
/// The register does not carry `VA[63:56]`; those bits are implied by the regime, and a
/// canonical TTBR1 address has `VA[55]` set, so the value is sign-extended to the full
/// 64-bit form the TLB stores. Bits `[63:48]` also carry the ASID for the ASID-scoped
/// forms, which [`tlbi_asid`] reads.
fn tlbi_va(operand: u64) -> u64 {
    let va = (operand & 0x0000_0fff_ffff_ffff) << 12;
    if va & (1 << 55) != 0 {
        va | 0xff00_0000_0000_0000
    } else {
        va
    }
}

/// The ASID encoded in a TLBI ASID operand: `Xt[63:48]`.
fn tlbi_asid(operand: u64) -> u16 {
    ((operand >> 48) & 0xffff) as u16
}

/// Cache/AT maintenance instructions that are semantically no-ops for this functional
/// model. They still need to retire, because Linux executes them before enabling the MMU.
fn is_cache_maintenance_noop(word: u32) -> bool {
    let space = word & 0xFFFF_F000;
    match space {
        // DC/IC with an Xt operand (CVAC, CVAU, CIVAC, CVAP, CVADP, IVAC, IVAU).
        0xD50B_7000 => {
            // DC ZVA is handled by the interpreter, which zeroes the line.
            (word & 0xFFFF_FFE0) != 0xD50B_7420
        }
        // IC IALLU/IALLUIS, DC IVAC and AT (no PAR_EL1 result modelled).
        0xD508_7000 => true,

        _ => false,
    }
}

fn map_trap(trap: InterpTrap, pc: u64) -> SystemTrap {
    match trap {
        InterpTrap::Syscall { pc, nr } => SystemTrap::Svc { pc, imm: nr as u16 },
        InterpTrap::Breakpoint { pc, imm } => SystemTrap::Breakpoint { pc, imm },
        InterpTrap::Undefined { pc, word } => SystemTrap::Undefined { pc, word },
        InterpTrap::MemoryFault { pc, error } => SystemTrap::MemoryFault { pc, error },
        InterpTrap::Unimplemented { pc, word } => SystemTrap::Unimplemented { pc, word },
        InterpTrap::Halt => SystemTrap::Halt { pc },
        InterpTrap::Wait => SystemTrap::Wait { pc },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_mem::FlatMemory;

    fn memory(words: &[u32]) -> FlatMemory {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        FlatMemory::from_slice(&bytes)
    }

    fn cpu_at() -> ArmCpu {
        let mut cpu = ArmCpu::new(0);
        cpu.state_mut().pc = 0;
        cpu.state_mut().sp = 0x1000;
        cpu
    }

    #[test]
    fn reset_state_is_el1_mmu_off() {
        let cpu = ArmCpu::new(5);
        assert_eq!(cpu.el(), 1);
        assert_eq!(cpu.sysregs().read(rox_a64::SysReg::CURRENT_EL), Some(4));
        assert!(!cpu.sysregs().mmu_enabled());
        assert_eq!(cpu.sysregs().mpidr_el1(), 0x8000_0005);
        assert_eq!(cpu.pstate(), 0x3c5);
    }

    #[test]
    fn shim_handles_currentel_and_sctlr() {
        // mrs x0, currentel ; msr daif, x0 ; mrs x9, sctlr_el1
        let mut mem = memory(&[0xd538_4240, 0xd51b_4220, 0xd538_1009]);
        let mut cpu = cpu_at();
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.state().xr(0), 4);
        assert_eq!(cpu.state().pc, 4);
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.sysregs().daif(), 0);
        assert_eq!(cpu.state().pc, 8);
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.state().xr(9), 0);
        assert_eq!(cpu.state().pc, 12);
        assert_eq!(cpu.sysregs().cntvct_el0(), 3);
    }

    #[test]
    fn shim_stores_ttbr_tcr_and_sctlr() {
        // msr sctlr_el1, x0 ; msr ttbr0_el1, x0 ; msr ttbr1_el1, x0 ; msr tcr_el1, x0
        let mut mem = memory(&[
            0xd518_1000, // msr sctlr_el1, x0
            0xd518_2000, // msr ttbr0_el1, x0
            0xd518_2020, // msr ttbr1_el1, x0
            0xd518_2040, // msr tcr_el1, x0
            0xd518_a200, // msr mair_el1, x0
            0xd538_a209, // mrs x9, mair_el1
        ]);
        let mut cpu = cpu_at();
        cpu.state_mut().set_xr(0, 0x1234_5678_9abc_def0);
        for _ in 0..6 {
            cpu.step(&mut mem).unwrap();
        }
        assert_eq!(cpu.sysregs().sctlr_el1(), 0x1234_5678_9abc_def0);
        assert_eq!(cpu.sysregs().ttbr0_el1(), 0x1234_5678_9abc_def0);
        assert_eq!(cpu.sysregs().ttbr1_el1(), 0x1234_5678_9abc_def0);
        assert_eq!(cpu.sysregs().tcr_el1(), 0x1234_5678_9abc_def0);
        assert_eq!(cpu.sysregs().mair_el1(), 0x1234_5678_9abc_def0);
        assert_eq!(cpu.state().xr(9), 0x1234_5678_9abc_def0);
    }

    #[test]
    fn exception_instructions_report_immediates() {
        let mut mem = memory(&[0xd400_0002, 0xd400_0841, 0xd400_0003]);
        let mut cpu = cpu_at();
        assert_eq!(cpu.step(&mut mem), Err(SystemTrap::Hvc { pc: 0, imm: 0 }));
        cpu.state_mut().pc = 4;
        assert_eq!(
            cpu.step(&mut mem),
            Err(SystemTrap::Svc { pc: 4, imm: 0x42 })
        );
        cpu.state_mut().pc = 8;
        assert_eq!(cpu.step(&mut mem), Err(SystemTrap::Smc { pc: 8, imm: 0 }));
    }

    #[test]
    fn wait_and_fetch_faults_are_traps() {
        let mut mem = memory(&[0xd503_207f]);
        let mut cpu = cpu_at();
        assert_eq!(cpu.step(&mut mem), Err(SystemTrap::Wait { pc: 0 }));

        let mut empty = FlatMemory::default();
        let mut cpu = cpu_at();
        assert!(matches!(
            cpu.step(&mut empty),
            Err(SystemTrap::MemoryFault { pc: 0, .. })
        ));
    }

    #[test]
    fn daif_immediate_set_and_clear() {
        // msr daifset, #0xf ; msr daifclr, #0xf
        let mut mem = memory(&[0xd503_4fdf, 0xd503_4fff]);
        let mut cpu = cpu_at();
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.sysregs().daif(), 0x3c0);
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.sysregs().daif(), 0);
    }

    #[test]
    fn ordinary_instructions_still_use_interp() {
        // mov x0, #1
        let mut mem = memory(&[0xd280_0020]);
        let mut cpu = cpu_at();
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.state().xr(0), 1);
        assert_eq!(cpu.state().pc, 4);
        assert_eq!(cpu.sysregs().cntvct_el0(), 1);
    }

    /// Every decoded EL1 TLBI form, the operand packing and the fallback for the forms this
    /// model does not implement. Encodings were checked with binutils 2.42; the operand
    /// layout is what Linux's __TLBI_VADDR builds and what the kernel Image actually uses.
    #[test]
    fn decodes_tlbi_operand_forms() {
        let va = 0x0000_0000_8000_1000u64;
        let operand = (va >> 12) | (1u64 << 48); // ASID 1
        let va_invalidate = Some(TlbInvalidate::Va {
            va,
            asid: Some(1),
            leaf_only: false,
        });

        // VAE1IS (CRm=3, op2=1) and VAE1 (CRm=7, op2=1) take the operand's ASID.
        assert_eq!(decode_tlbi(0xD508_8320, operand), va_invalidate);
        assert_eq!(decode_tlbi(0xD508_8720, operand), va_invalidate);
        // VMALLE1IS / VMALLE1.
        assert_eq!(decode_tlbi(0xD508_831F, 0), Some(TlbInvalidate::All));
        assert_eq!(decode_tlbi(0xD508_871F, 0), Some(TlbInvalidate::All));
        // VAAE1(IS) ignores the ASID field.
        assert_eq!(
            decode_tlbi(0xD508_8360, operand),
            Some(TlbInvalidate::Va {
                va,
                asid: None,
                leaf_only: false,
            })
        );
        // VALE1(IS) / VAALE1(IS) are last-level-only.
        assert_eq!(
            decode_tlbi(0xD508_83A0, operand),
            Some(TlbInvalidate::Va {
                va,
                asid: Some(1),
                leaf_only: true,
            })
        );
        assert_eq!(
            decode_tlbi(0xD508_83E0, operand),
            Some(TlbInvalidate::Va {
                va,
                asid: None,
                leaf_only: true,
            })
        );
        // ASIDE1(IS) takes the ASID from Xt[63:48].
        assert_eq!(
            decode_tlbi(0xD508_8340, 2u64 << 48),
            Some(TlbInvalidate::Asid { asid: 2 })
        );
        assert_eq!(
            decode_tlbi(0xD508_8740, 0x1234u64 << 48),
            Some(TlbInvalidate::Asid { asid: 0x1234 })
        );
        // The VA field is Xt[43:0]; the RES0 bits [47:44] do not change the address.
        assert_eq!(
            decode_tlbi(0xD508_8320, operand | (0xf << 44)),
            va_invalidate
        );
        // A high (TTBR1) address is sign-extended back to its canonical 64-bit form.
        let high = 0xffff_ffff_8000_1000u64;
        assert_eq!(
            decode_tlbi(
                0xD508_8320,
                ((high >> 12) & 0x0000_0fff_ffff_ffff) | (1u64 << 48)
            ),
            Some(TlbInvalidate::Va {
                va: high,
                asid: Some(1),
                leaf_only: false,
            })
        );

        // Unsupported: EL2 IPAS2E1IS (op1=4), the range form RVAE1IS (CRm=2), reserved
        // op2=4/6.
        assert_eq!(
            decode_tlbi(0xD50C_8020, operand),
            Some(TlbInvalidate::Unsupported)
        );
        assert_eq!(
            decode_tlbi(0xD508_8220, operand),
            Some(TlbInvalidate::Unsupported)
        );
        assert_eq!(
            decode_tlbi(0xD508_839F, 0),
            Some(TlbInvalidate::Unsupported)
        );
        assert_eq!(
            decode_tlbi(0xD508_87DF, 0),
            Some(TlbInvalidate::Unsupported)
        );

        // Not TLBI at all: ISB, DC IVAC, IC IVAU, MRS.
        assert_eq!(decode_tlbi(0xD503_3FDF, 0), None);
        assert_eq!(decode_tlbi(0xD50B_7020, 0), None);
        assert_eq!(decode_tlbi(0xD50B_7520, 0), None);
        assert_eq!(decode_tlbi(0xD538_2000, 0), None);
    }

    /// A TLBI executed by a vCPU retires and becomes a pending invalidation for the executor.
    #[test]
    fn tlbi_retires_with_a_decoded_invalidation() {
        // tlbi vmalle1is
        let mut mem = memory(&[0xD508_831F]);
        let mut cpu = cpu_at();
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.state().pc, 4);
        assert_eq!(cpu.take_tlb_invalidate(), Some(TlbInvalidate::All));
        assert_eq!(cpu.take_tlb_invalidate(), None);

        // tlbi vae1is, x0 with x0 = 0x0000_0000_8000_1000
        let mut mem = memory(&[0xD508_8320, 0xD503_201F]);
        let mut cpu = cpu_at();
        // The operand packs (VA >> 12) | ASID << 48, as Linux's __TLBI_VADDR does.
        cpu.state_mut()
            .set_xr(0, (0x8000_1000u64 >> 12) | (3u64 << 48));
        cpu.sysregs_mut()
            .write(rox_a64::SysReg::TTBR0_EL1, 0x0003_0000_4000_0000);
        cpu.step(&mut mem).unwrap();
        assert_eq!(
            cpu.take_tlb_invalidate(),
            Some(TlbInvalidate::Va {
                va: 0x8000_1000,
                asid: Some(3),
                leaf_only: false,
            })
        );
    }
}
