//! A minimal GICv3 distributor, per-CPU redistributors and CPU interfaces.
//!
//! Only what early Linux needs is modelled: the distributor register window (SPI
//! enable/pending/active/priority state and SPI routing), one redistributor frame per vCPU
//! (SGI/PPI enable/pending/active/priority/config state), one GICv3 CPU interface per vCPU
//! (PMR, IGRPEN, SRE, IAR/EOIR, RPR) and the physical LPI state a GICv3 ITS drives
//! (`GICR_CTLR.EnableLPIs`, `GICR_PROPBASER`/`GICR_PENDBASER`, LPI pending/active bits and
//! `GICD_TYPER.LPIS`). The ITS itself lives in [`crate::its`]. EL2 virtual interfaces and the
//! extended redistributor frames are not implemented.
//!
//! LPI configuration and pending *tables* stay in guest RAM (the ITS programs their base
//! addresses and Linux owns the bytes); this model keeps the architectural pending/active
//! bits in host memory instead of walking the guest pending table on every acknowledgement.
//! The visible effect is the same: an LPI asserted by the ITS becomes pending on the target
//! redistributor and is acknowledged/EOIed through `ICC_IAR1_EL1`/`ICC_EOIR1_EL1`. LPI
//! priority is the architectural default 0xa0 that Linux programs into the property table.
//!
//! The machine owns one shared distributor and one redistributor frame per CPU. SGIs are
//! routed with the architectural `ICC_SGI1R_EL1` target list (and IRM broadcast) into the
//! target CPU's redistributor; each CPU acknowledges and EOIs through its own CPU interface.
//! SPIs live in the shared distributor and are routed with `GICD_IROUTER` (a missing or
//! zero affinity routes to CPU 0, matching the architectural reset value).
//!
//! The timer asserts PPI 30/27 through [`Gic::assert_irq_cpu`]. `Machine::run` asks
//! [`Gic::pending_irq_cpu`] for the scheduled vCPU before each instruction and vectors an
//! IRQ when PSTATE.I is clear; the kernel's handler reads `ICC_IAR1_EL1` and writes
//! `ICC_EOIR1_EL1` as usual.

use core::any::Any;
use core::fmt;
use std::sync::{Arc, Mutex};

use rox_a64::SysReg;
use rox_devices::{AccessSize, MmioDevice, read_register, write_register};

/// Number of interrupt IDs modelled.
const NUM_IRQS: usize = 1024;
const TIMER_PPI: u32 = 30;

/// Size of one GICv3 redistributor frame (RD_base + SGI_base), matching QEMU `virt`.
pub const GICR_FRAME_SIZE: u64 = 0x2_0000;
/// Offset of SGI_base inside a redistributor frame.
const SGI_BASE: u64 = 0x1_0000;
/// Number of SGI/PPI interrupt IDs owned by one redistributor.
const LOCAL_IRQS: u32 = 32;

/// First INTID of the LPI range (fixed by the GICv3 architecture).
pub const LPI_BASE: u32 = 8192;
/// Number of INTIDs in the implemented LPI range (8192..=65535).
///
/// `GICD_TYPER.IDbits` reports 16 bits, so the LPI space matches what Linux's ITS driver
/// derives from the distributor and its property table is the usual 64 KiB.
pub const LPI_COUNT: u32 = 65536 - LPI_BASE;
/// `u64` words needed to hold every LPI pending/active bit for one redistributor.
const LPI_WORDS: usize = (LPI_COUNT as usize).div_ceil(64);
const LPI_SUMMARY_WORDS: usize = LPI_WORDS.div_ceil(64);
/// Priority Linux programs into the LPI property table by default.
const LPI_DEFAULT_PRIORITY: u8 = 0xa0;

/// `GICR_CTLR.EnableLPIs`.
pub const GICR_CTLR_ENABLE_LPIS: u32 = 1 << 0;
/// `GICR_CTLR.RWP` (always zero: the model has no asynchronous redistributor state).
pub const GICR_CTLR_RWP: u32 = 1 << 3;
/// `GICD_TYPER.LPIS`: the distributor supports LPIs.
pub const GICD_TYPER_LPIS: u32 = 1 << 17;
/// `GICD_TYPER` IDbits field: 16 bits of INTID space (bits 19..23, encoded as bits-1).
const GICD_TYPER_IDBITS: u32 = 0xf << 19;
/// `GICR_TYPER.PLPIS`: the redistributor supports physical LPIs (bit 0).
pub const GICR_TYPER_PLPIS: u64 = 1 << 0;

/// `ICC_SRE_EL1`.
pub const ICC_SRE_EL1: SysReg = SysReg::new(3, 0, 12, 12, 5);
/// `ICC_CTLR_EL1`.
pub const ICC_CTLR_EL1: SysReg = SysReg::new(3, 0, 12, 12, 4);
/// `ICC_PMR_EL1`.
pub const ICC_PMR_EL1: SysReg = SysReg::new(3, 0, 4, 6, 0);
/// `ICC_BPR0_EL1`.
pub const ICC_BPR0_EL1: SysReg = SysReg::new(3, 0, 12, 8, 3);
/// `ICC_BPR1_EL1`.
pub const ICC_BPR1_EL1: SysReg = SysReg::new(3, 0, 12, 12, 3);
/// `ICC_IGRPEN0_EL1`.
pub const ICC_IGRPEN0_EL1: SysReg = SysReg::new(3, 0, 12, 12, 6);
/// `ICC_IGRPEN1_EL1`.
pub const ICC_IGRPEN1_EL1: SysReg = SysReg::new(3, 0, 12, 12, 7);
/// `ICC_IAR0_EL1`.
pub const ICC_IAR0_EL1: SysReg = SysReg::new(3, 0, 12, 8, 0);
/// `ICC_EOIR0_EL1`.
pub const ICC_EOIR0_EL1: SysReg = SysReg::new(3, 0, 12, 8, 1);
/// `ICC_HPPIR0_EL1`.
pub const ICC_HPPIR0_EL1: SysReg = SysReg::new(3, 0, 12, 8, 2);
/// `ICC_IAR1_EL1`.
pub const ICC_IAR1_EL1: SysReg = SysReg::new(3, 0, 12, 12, 0);
/// `ICC_EOIR1_EL1`.
pub const ICC_EOIR1_EL1: SysReg = SysReg::new(3, 0, 12, 12, 1);
/// `ICC_HPPIR1_EL1`.
pub const ICC_HPPIR1_EL1: SysReg = SysReg::new(3, 0, 12, 12, 2);
/// `ICC_DIR_EL1`.
pub const ICC_DIR_EL1: SysReg = SysReg::new(3, 0, 12, 11, 1);
/// `ICC_RPR_EL1`.
pub const ICC_RPR_EL1: SysReg = SysReg::new(3, 0, 12, 11, 3);
/// `ICC_SGI1R_EL1`.
pub const ICC_SGI1R_EL1: SysReg = SysReg::new(3, 0, 12, 11, 5);
/// `ICC_ASGI1R_EL1`.
pub const ICC_ASGI1R_EL1: SysReg = SysReg::new(3, 0, 12, 11, 6);
/// `ICC_SGI0R_EL1`.
pub const ICC_SGI0R_EL1: SysReg = SysReg::new(3, 0, 12, 11, 7);

/// Whether `reg` is a GICv3 CPU-interface system register.
pub fn is_icc(reg: SysReg) -> bool {
    matches!(
        reg,
        ICC_SRE_EL1
            | ICC_CTLR_EL1
            | ICC_PMR_EL1
            | ICC_BPR0_EL1
            | ICC_BPR1_EL1
            | ICC_IGRPEN0_EL1
            | ICC_IGRPEN1_EL1
            | ICC_IAR0_EL1
            | ICC_EOIR0_EL1
            | ICC_HPPIR0_EL1
            | ICC_IAR1_EL1
            | ICC_EOIR1_EL1
            | ICC_HPPIR1_EL1
            | ICC_DIR_EL1
            | ICC_RPR_EL1
            | ICC_SGI1R_EL1
            | ICC_ASGI1R_EL1
            | ICC_SGI0R_EL1
    )
}

/// The redistributor, CPU-interface and banked SGI/PPI state of one vCPU.
#[derive(Clone, Debug)]
struct GicCpu {
    red_ctlr: u32,
    waker: u32,
    group: u32,
    grpmod: u32,
    enabled: u32,
    pending: u32,
    active: u32,
    priority: [u8; LOCAL_IRQS as usize],
    config: [u8; LOCAL_IRQS as usize],
    pmr: u8,
    igrpen1: bool,
    igrpen0: bool,
    sre: bool,
    ctlr: u32,
    bpr1: u64,
    last_active: u32,
    /// `GICR_PROPBASER`: LPI property table base and attributes (guest RAM).
    lpi_propbaser: u64,
    /// `GICR_PENDBASER`: LPI pending table base and attributes (guest RAM).
    lpi_pendbaser: u64,
    /// Pending LPIs owned by this redistributor (bit 0 is INTID [`LPI_BASE`]).
    lpi_pending: [u64; LPI_WORDS],
    /// Bit `w` is set exactly when `lpi_pending[w]` is non-zero, so the interrupt query
    /// visits only the words that hold a pending LPI instead of all 896.
    lpi_summary: [u64; LPI_SUMMARY_WORDS],
    /// Active LPIs owned by this redistributor.
    lpi_active: [u64; LPI_WORDS],
}

impl GicCpu {
    fn set_lpi_bit(&mut self, index: usize) {
        self.lpi_pending[index / 64] |= 1u64 << (index % 64);
        self.lpi_summary[index / 4096] |= 1u64 << ((index / 64) % 64);
    }

    fn clear_lpi_bit(&mut self, index: usize) {
        self.lpi_pending[index / 64] &= !(1u64 << (index % 64));
        if self.lpi_pending[index / 64] == 0 {
            self.lpi_summary[index / 4096] &= !(1u64 << ((index / 64) % 64));
        }
    }
}

impl Default for GicCpu {
    fn default() -> Self {
        GicCpu {
            red_ctlr: 0,
            waker: 0,
            group: 0,
            grpmod: 0,
            enabled: 0,
            pending: 0,
            active: 0,
            priority: [0; LOCAL_IRQS as usize],
            config: [0; LOCAL_IRQS as usize],
            pmr: 0xff,
            igrpen1: false,
            igrpen0: false,
            sre: false,
            ctlr: 0,
            bpr1: 0,
            last_active: 1023,
            lpi_propbaser: 0,
            lpi_pendbaser: 0,
            lpi_pending: [0; LPI_WORDS],
            lpi_summary: [0; LPI_SUMMARY_WORDS],
            lpi_active: [0; LPI_WORDS],
        }
    }
}

/// GICv3 state shared by the distributor, redistributors and CPU interfaces.
pub struct Gic {
    dist_ctlr: u32,
    group: [u64; 16],
    grpmod: [u64; 16],
    enabled: [u64; 16],
    pending: [u64; 16],
    active: [u64; 16],
    priority: [u8; NUM_IRQS],
    config: [u8; NUM_IRQS],
    /// `GICD_IROUTER<n>` for SPIs; bit 31 is IRM, bits 0..23 are Aff0..Aff2.
    irouter: [u64; NUM_IRQS],
    /// Redistributor/CPU-interface state, indexed by vCPU.
    cpus: Vec<GicCpu>,
    /// MPIDR affinity value reported by each redistributor's `GICR_TYPER`.
    affinities: Vec<u64>,
    /// Called on every change that can make an interrupt pending or deliverable, while the
    /// GIC lock is held ([Gic::set_wake_hook]): the host-thread backend uses it to wake vCPU
    /// threads parked in `WFI`.
    wake: Option<GicWake>,
}

/// A [Gic] wake-up hook. `Some(cpu)` targets one vCPU; `None` notifies every vCPU.
pub type GicWake = Arc<dyn Fn(Option<usize>) + Send + Sync>;

impl Default for Gic {
    fn default() -> Self {
        Gic::new()
    }
}

impl fmt::Debug for Gic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gic")
            .field("dist_ctlr", &self.dist_ctlr)
            .field("cpus", &self.cpus.len())
            .field("affinities", &self.affinities)
            .field("pending", &self.pending)
            .field("enabled", &self.enabled)
            .field("active", &self.active)
            .finish()
    }
}

impl Gic {
    /// Create a reset GIC with one redistributor and CPU interface (CPU 0).
    pub fn new() -> Self {
        Self::with_cpu_affinities(&[0])
    }

    /// Create a reset GIC with `count` redistributors, affinities `0..count`.
    ///
    /// The count is clamped to at least one CPU. Use [`Gic::with_cpu_affinities`] when the
    /// machine's MPIDR Aff0 values are not zero-based.
    pub fn with_cpus(count: usize) -> Self {
        let count = count.max(1);
        let affinities: Vec<u64> = (0..count as u64).collect();
        Self::with_cpu_affinities_inner(&affinities)
    }

    /// Create a reset GIC with one redistributor per affinity value.
    pub fn with_cpu_affinities(affinities: &[u64]) -> Self {
        if affinities.is_empty() {
            return Self::with_cpus(1);
        }
        Self::with_cpu_affinities_inner(affinities)
    }

    fn with_cpu_affinities_inner(affinities: &[u64]) -> Self {
        let cpus = affinities.len().max(1);
        Gic {
            dist_ctlr: 0,
            group: [0; 16],
            grpmod: [0; 16],
            enabled: [0; 16],
            pending: [0; 16],
            active: [0; 16],
            priority: [0; NUM_IRQS],
            config: [0; NUM_IRQS],
            irouter: [0; NUM_IRQS],
            cpus: vec![GicCpu::default(); cpus],
            affinities: if affinities.is_empty() {
                vec![0]
            } else {
                affinities.to_vec()
            },
            wake: None,
        }
    }

    /// Install (or remove) the hook called whenever an interrupt may have become pending.
    pub fn set_wake_hook(&mut self, hook: Option<GicWake>) {
        self.wake = hook;
    }

    fn notify_cpu(&self, target: Option<usize>) {
        if let Some(wake) = &self.wake {
            wake(target);
        }
    }

    /// Number of redistributors/CPU interfaces.
    pub fn cpu_count(&self) -> usize {
        self.cpus.len()
    }

    /// MPIDR affinity reported by redistributor `cpu`.
    pub fn cpu_affinity(&self, cpu: usize) -> u64 {
        self.affinities.get(cpu).copied().unwrap_or(0)
    }

    /// Reset all state, keeping the number of CPUs and their affinities.
    pub fn reset(&mut self) {
        let affinities = core::mem::take(&mut self.affinities);
        *self = Self::with_cpu_affinities_inner(&affinities);
    }

    /// Reset one vCPU's redistributor and CPU interface (PSCI CPU_ON/CPU_OFF).
    pub fn reset_cpu(&mut self, cpu: usize) {
        if let Some(state) = self.cpus.get_mut(cpu) {
            *state = GicCpu::default();
        }
    }

    /// Make `id` pending for CPU 0 (kept for the single-CPU call sites and tests).
    pub fn assert_irq(&mut self, id: u32) {
        self.assert_irq_cpu(0, id);
    }

    /// Make `id` pending for `cpu`.
    ///
    /// INTIDs 0..31 are the redistributor's private SGIs/PPIs; SPIs (32..) live in the shared
    /// distributor. An out-of-range CPU is ignored.
    pub fn assert_irq_cpu(&mut self, cpu: usize, id: u32) {
        if (LPI_BASE..LPI_BASE + LPI_COUNT).contains(&id) {
            self.set_lpi_pending(cpu, id);
            return;
        }
        if id >= NUM_IRQS as u32 {
            return;
        }
        if (id as usize) < LOCAL_IRQS as usize {
            self.notify_cpu(Some(cpu));
            if let Some(state) = self.cpus.get_mut(cpu) {
                state.pending |= 1 << id;
            }
        } else {
            self.notify_cpu(None);
            set_bit(&mut self.pending, id);
        }
    }

    /// Enable or disable one SPI in the distributor (a typed `GICD_ISENABLER`/`ICENABLER`).
    pub fn set_spi_enabled(&mut self, intid: u32, enabled: bool) {
        self.notify_cpu(None);
        if intid < LOCAL_IRQS || intid >= NUM_IRQS as u32 {
            return;
        }
        let word = intid / 32;
        set_map(
            &mut self.enabled,
            0x100,
            0x100 + u64::from(word) * 4,
            AccessSize::U32,
            u64::from(1u32 << (intid % 32)),
            enabled,
        );
    }

    /// Whether redistributor `cpu` has LPIs enabled (`GICR_CTLR.EnableLPIs`).
    pub fn lpis_enabled_cpu(&self, cpu: usize) -> bool {
        self.cpus
            .get(cpu)
            .is_some_and(|state| state.red_ctlr & GICR_CTLR_ENABLE_LPIS != 0)
    }

    /// Make LPI `intid` pending on `cpu` (the ITS `INT`/doorbell path).
    ///
    /// Returns whether the interrupt was accepted. LPIs are dropped while the target
    /// redistributor has `EnableLPIs` clear or when `intid` is outside the implemented range,
    /// matching the architectural "LPIs are not pending when disabled" rule.
    pub fn set_lpi_pending(&mut self, cpu: usize, intid: u32) -> bool {
        self.notify_cpu(Some(cpu));
        if !(LPI_BASE..LPI_BASE + LPI_COUNT).contains(&intid) {
            return false;
        }
        let Some(state) = self.cpus.get_mut(cpu) else {
            return false;
        };
        if state.red_ctlr & GICR_CTLR_ENABLE_LPIS == 0 {
            return false;
        }
        let index = (intid - LPI_BASE) as usize;
        state.set_lpi_bit(index);
        true
    }

    /// Clear a pending LPI (ITS `CLEAR` or `DISCARD`).
    pub fn clear_lpi_pending(&mut self, cpu: usize, intid: u32) {
        if !(LPI_BASE..LPI_BASE + LPI_COUNT).contains(&intid) {
            return;
        }
        if let Some(state) = self.cpus.get_mut(cpu) {
            let index = (intid - LPI_BASE) as usize;
            state.clear_lpi_bit(index);
        }
    }

    /// Whether LPI `intid` is pending on `cpu` (test and measurement helper).
    pub fn lpi_pending_cpu(&self, cpu: usize, intid: u32) -> bool {
        if !(LPI_BASE..LPI_BASE + LPI_COUNT).contains(&intid) {
            return false;
        }
        self.cpus.get(cpu).is_some_and(|state| {
            let index = (intid - LPI_BASE) as usize;
            state.lpi_pending[index / 64] & (1u64 << (index % 64)) != 0
        })
    }

    /// Drive a level-sensitive interrupt line for CPU 0.
    pub fn set_irq_level(&mut self, id: u32, asserted: bool) {
        self.set_irq_level_cpu(0, id, asserted);
    }

    /// Drive a level-sensitive interrupt line for `cpu`.
    ///
    /// Raising the line sets the pending bit; lowering it clears a still-pending bit (an
    /// active interrupt is left alone).
    pub fn set_irq_level_cpu(&mut self, cpu: usize, id: u32, asserted: bool) {
        if (LPI_BASE..LPI_BASE + LPI_COUNT).contains(&id) {
            // LPIs are edge-triggered: a doorbell sets the pending bit, an explicit clear
            // command removes it. There is no level to lower.
            if asserted {
                self.set_lpi_pending(cpu, id);
            }
            return;
        }
        if id >= NUM_IRQS as u32 {
            return;
        }
        if (id as usize) < LOCAL_IRQS as usize {
            if asserted {
                self.notify_cpu(Some(cpu));
            }
            if let Some(state) = self.cpus.get_mut(cpu) {
                if asserted {
                    state.pending |= 1 << id;
                } else {
                    state.pending &= !(1 << id);
                }
            }
        } else if asserted {
            self.notify_cpu(None);
            set_bit(&mut self.pending, id);
        } else {
            clear_bit(&mut self.pending, id);
        }
    }

    /// Highest-priority pending and enabled interrupt for CPU 0.
    pub fn pending_irq(&self) -> Option<u32> {
        self.pending_irq_cpu(0)
    }

    /// Highest-priority pending and enabled interrupt for `cpu`.
    pub fn pending_irq_cpu(&self, cpu: usize) -> Option<u32> {
        let state = self.cpus.get(cpu)?;
        if !state.igrpen1 || state.pmr == 0 {
            return None;
        }
        // Private SGIs/PPIs first, exactly like the architectural priority order.
        // The 32 local IDs fill the word, in ascending ID order.
        const _: () = assert!(LOCAL_IRQS == 32);
        let mut local = state.pending & state.enabled & !state.active;
        while local != 0 {
            let id = local.trailing_zeros();
            local &= local - 1;
            if state.priority[id as usize] < state.pmr {
                return Some(id);
            }
        }
        // Word-wise: only the bits that are pending, enabled and inactive need the per-IRQ
        // routing and priority checks, in ascending ID order as before.
        for word in 0..NUM_IRQS / 64 {
            let mut candidates = self.pending[word] & self.enabled[word] & !self.active[word];
            if word == 0 {
                candidates &= !((1u64 << LOCAL_IRQS) - 1);
            }
            while candidates != 0 {
                let id = (word * 64) as u32 + candidates.trailing_zeros();
                candidates &= candidates - 1;
                if self.spi_targets(cpu, id) && self.priority[id as usize] < state.pmr {
                    return Some(id);
                }
            }
        }
        // Physical LPIs: group 1, default priority, enabled through GICR_CTLR.EnableLPIs.
        // The property table lives in guest RAM, so the model uses the priority Linux writes
        // into it by default (0xa0) rather than walking guest memory on the interrupt path.
        if state.red_ctlr & GICR_CTLR_ENABLE_LPIS != 0 && LPI_DEFAULT_PRIORITY < state.pmr {
            for (summary_index, summary) in state.lpi_summary.iter().enumerate() {
                let mut words = *summary;
                while words != 0 {
                    let word_index = summary_index * 64 + words.trailing_zeros() as usize;
                    words &= words - 1;
                    let pending = state.lpi_pending[word_index] & !state.lpi_active[word_index];
                    if pending != 0 {
                        let offset = pending.trailing_zeros() as usize;
                        return Some(LPI_BASE + (word_index * 64 + offset) as u32);
                    }
                }
            }
        }
        None
    }

    /// Whether the shared SPI `id` is routed to `cpu`.
    fn spi_targets(&self, cpu: usize, id: u32) -> bool {
        let router = self.irouter[id as usize];
        // IRM (bit 31) routes an SPI to any PE that can take it.
        if router & (1 << 31) != 0 {
            return true;
        }
        let affinity = router & 0x00ff_ffff;
        let affinity3 = (router >> 32) & 0xff;
        affinity3 == 0 && affinity == self.cpu_affinity(cpu)
    }

    fn ack_irq_cpu(&mut self, cpu: usize) -> u32 {
        let Some(id) = self.pending_irq_cpu(cpu) else {
            return 1023;
        };
        if (LPI_BASE..LPI_BASE + LPI_COUNT).contains(&id) {
            if let Some(state) = self.cpus.get_mut(cpu) {
                let index = (id - LPI_BASE) as usize;
                state.clear_lpi_bit(index);
                state.lpi_active[index / 64] |= 1u64 << (index % 64);
                state.last_active = id;
            }
            return id;
        }
        if (id as usize) < LOCAL_IRQS as usize {
            if let Some(state) = self.cpus.get_mut(cpu) {
                state.pending &= !(1 << id);
                state.active |= 1 << id;
                state.last_active = id;
            }
        } else {
            clear_bit(&mut self.pending, id);
            set_bit(&mut self.active, id);
            if let Some(state) = self.cpus.get_mut(cpu) {
                state.last_active = id;
            }
        }
        id
    }

    fn eoi_cpu(&mut self, cpu: usize, id: u32) {
        if (LPI_BASE..LPI_BASE + LPI_COUNT).contains(&id) {
            if let Some(state) = self.cpus.get_mut(cpu) {
                let index = (id - LPI_BASE) as usize;
                state.lpi_active[index / 64] &= !(1u64 << (index % 64));
                state.last_active = 1023;
            }
            return;
        }
        if id >= NUM_IRQS as u32 {
            return;
        }
        if (id as usize) < LOCAL_IRQS as usize {
            if let Some(state) = self.cpus.get_mut(cpu) {
                state.active &= !(1 << id);
                state.last_active = 1023;
            }
        } else {
            clear_bit(&mut self.active, id);
            if let Some(state) = self.cpus.get_mut(cpu) {
                state.last_active = 1023;
            }
        }
    }

    /// Route an `ICC_SGI1R_EL1` write from `cpu` to the target redistributors.
    fn route_sgi(&mut self, cpu: usize, value: u64) {
        let intid = ((value >> 24) & 0xf) as u32;
        let targets: Vec<usize> = if value & (1 << 40) != 0 {
            // IRM: every PE except the requesting one.
            (0..self.cpus.len())
                .filter(|target| *target != cpu)
                .collect()
        } else {
            let aff1 = (value >> 16) & 0xff;
            let aff2 = (value >> 32) & 0xff;
            let aff3 = (value >> 48) & 0xff;
            let list = value & 0xffff;
            (0..self.cpus.len())
                .filter(|target| {
                    if aff1 != 0 || aff2 != 0 || aff3 != 0 {
                        return false;
                    }
                    let aff0 = self.cpu_affinity(*target) & 0xf;
                    list & (1u64 << aff0) != 0
                })
                .collect()
        };
        for target in targets {
            self.assert_irq_cpu(target, intid);
        }
    }

    /// Read a CPU-interface system register for CPU 0.
    pub fn read_icc(&mut self, reg: SysReg) -> u64 {
        self.read_icc_cpu(0, reg)
    }

    /// Read a CPU-interface system register for `cpu`.
    pub fn read_icc_cpu(&mut self, cpu: usize, reg: SysReg) -> u64 {
        let Some(state) = self.cpus.get(cpu) else {
            return 0;
        };
        if reg == ICC_SRE_EL1 {
            u64::from(state.sre)
        } else if reg == ICC_CTLR_EL1 {
            u64::from(state.ctlr)
        } else if reg == ICC_PMR_EL1 {
            u64::from(state.pmr)
        } else if reg == ICC_BPR0_EL1 || reg == ICC_BPR1_EL1 {
            state.bpr1
        } else if reg == ICC_IGRPEN0_EL1 {
            u64::from(state.igrpen0)
        } else if reg == ICC_IGRPEN1_EL1 {
            u64::from(state.igrpen1)
        } else if reg == ICC_IAR1_EL1 {
            u64::from(self.ack_irq_cpu(cpu))
        } else if reg == ICC_HPPIR1_EL1 {
            u64::from(self.pending_irq_cpu(cpu).unwrap_or(1023))
        } else if reg == ICC_IAR0_EL1 || reg == ICC_HPPIR0_EL1 {
            1023
        } else if reg == ICC_RPR_EL1 {
            u64::from(state.last_active)
        } else {
            0
        }
    }

    /// Write a CPU-interface system register for CPU 0.
    pub fn write_icc(&mut self, reg: SysReg, value: u64) {
        self.write_icc_cpu(0, reg, value);
    }

    /// Write a CPU-interface system register for `cpu`.
    pub fn write_icc_cpu(&mut self, cpu: usize, reg: SysReg, value: u64) {
        if reg == ICC_IAR0_EL1
            || reg == ICC_HPPIR0_EL1
            || reg == ICC_IAR1_EL1
            || reg == ICC_HPPIR1_EL1
        {
            // Acknowledgements are read-only.
            return;
        }
        if reg == ICC_EOIR1_EL1 || reg == ICC_DIR_EL1 {
            self.notify_cpu(None);
            self.eoi_cpu(cpu, value as u32);
            return;
        }
        if reg == ICC_SGI1R_EL1 || reg == ICC_ASGI1R_EL1 || reg == ICC_SGI0R_EL1 {
            self.notify_cpu(None);
            self.route_sgi(cpu, value);
            return;
        }
        self.notify_cpu(Some(cpu));
        let Some(state) = self.cpus.get_mut(cpu) else {
            return;
        };
        if reg == ICC_SRE_EL1 {
            state.sre = value & 1 != 0;
        } else if reg == ICC_CTLR_EL1 {
            state.ctlr = value as u32;
        } else if reg == ICC_PMR_EL1 {
            state.pmr = value as u8;
        } else if reg == ICC_BPR0_EL1 || reg == ICC_BPR1_EL1 {
            state.bpr1 = value;
        } else if reg == ICC_IGRPEN0_EL1 {
            state.igrpen0 = value & 1 != 0;
        } else if reg == ICC_IGRPEN1_EL1 {
            state.igrpen1 = value & 1 != 0;
        }
    }

    fn read_dist(&self, offset: u64, size: AccessSize) -> u64 {
        if let Some(id) = gic_id_register(offset, 0x92) {
            return read_register(id, size);
        }
        if (0x6000..0x8000).contains(&offset) {
            // GICD_IROUTER<n> n=0 routes INTID 32 (SPI 0).
            let id = ((offset - 0x6000) / 8) as usize + LOCAL_IRQS as usize;
            return self.irouter.get(id).copied().unwrap_or(0);
        }
        match offset {
            0x0000 => read_register(self.dist_ctlr, size),
            // 32 lines x 32 = 1024 SPIs; LPIs supported and 16 ID bits (the value QEMU
            // reports, and what Linux's ITS driver expects for a 64 KiB property table).
            0x0004 => read_register(GICD_TYPER_VALUE, size),
            0x0008 => read_register(0x0102_043b, size),
            0x0010 => read_register(0, size),
            // The first 32 bits are banked per CPU. GICv3 moves them to the redistributor,
            // but a single-vCPU guest (and this crate's existing tests) may still touch the
            // distributor aliases; route those to CPU 0's SGI/PPI state.
            0x080..=0x083 => read_register(self.cpus[0].group, size),
            0x084..=0x0fc => read_map(&self.group, 0x080, offset, size),
            0x100..=0x103 => read_register(self.cpus[0].enabled, size),
            0x104..=0x17c => read_map(&self.enabled, 0x100, offset, size),
            0x200..=0x203 => read_register(self.cpus[0].pending, size),
            0x204..=0x27c => read_map(&self.pending, 0x200, offset, size),
            0x300..=0x303 => read_register(self.cpus[0].active, size),
            0x304..=0x37c => read_map(&self.active, 0x300, offset, size),
            0x400..=0x41c => read_bytes(&self.cpus[0].priority, 0x400, offset, size),
            0x420..=0x7fc => read_bytes(&self.priority, 0x400, offset, size),
            0xc00..=0xc1c => read_bytes(&self.cpus[0].config, 0xc00, offset, size),
            0xc20..=0xcfc => read_bytes(&self.config, 0xc00, offset, size),
            0xd00..=0xd03 => read_register(self.cpus[0].grpmod, size),
            0xd04..=0xd7c => read_map(&self.grpmod, 0xd00, offset, size),
            _ => 0,
        }
    }

    fn write_dist(&mut self, offset: u64, size: AccessSize, value: u64) {
        self.notify_cpu(None);
        if (0x6000..0x8000).contains(&offset) {
            // GICD_IROUTER<n> n=0 routes INTID 32 (SPI 0).
            let id = ((offset - 0x6000) / 8) as usize + LOCAL_IRQS as usize;
            if let Some(slot) = self.irouter.get_mut(id) {
                *slot = value;
            }
            return;
        }
        match offset {
            0x0000 => {
                write_register(&mut self.dist_ctlr, size, value);
            }
            // Banked SGI/PPI aliases in the distributor window (see read_dist).
            0x080..=0x083 => write_register(&mut self.cpus[0].group, size, value),
            0x084..=0x0fc => write_map(&mut self.group, 0x080, offset, size, value),
            0x100..=0x103 => {
                set_local_map(&mut self.cpus[0].enabled, offset - 0x100, size, value, true)
            }
            0x104..=0x17c => set_map(&mut self.enabled, 0x100, offset, size, value, true),
            0x180..=0x183 => set_local_map(
                &mut self.cpus[0].enabled,
                offset - 0x180,
                size,
                value,
                false,
            ),
            0x184..=0x1fc => set_map(&mut self.enabled, 0x180, offset, size, value, false),
            0x200..=0x203 => {
                set_local_map(&mut self.cpus[0].pending, offset - 0x200, size, value, true)
            }
            0x204..=0x27c => set_map(&mut self.pending, 0x200, offset, size, value, true),
            0x280..=0x283 => set_local_map(
                &mut self.cpus[0].pending,
                offset - 0x280,
                size,
                value,
                false,
            ),
            0x284..=0x2fc => set_map(&mut self.pending, 0x280, offset, size, value, false),
            0x300..=0x303 => {
                set_local_map(&mut self.cpus[0].active, offset - 0x300, size, value, true)
            }
            0x304..=0x37c => set_map(&mut self.active, 0x300, offset, size, value, true),
            0x380..=0x383 => {
                set_local_map(&mut self.cpus[0].active, offset - 0x380, size, value, false)
            }
            0x384..=0x3fc => set_map(&mut self.active, 0x380, offset, size, value, false),
            0x400..=0x41c => write_bytes(&mut self.cpus[0].priority, 0x400, offset, size, value),
            0x420..=0x7fc => write_bytes(&mut self.priority, 0x400, offset, size, value),
            0xc00..=0xc1c => write_bytes(&mut self.cpus[0].config, 0xc00, offset, size, value),
            0xc20..=0xcfc => write_bytes(&mut self.config, 0xc00, offset, size, value),
            0xd00..=0xd03 => write_register(&mut self.cpus[0].grpmod, size, value),
            0xd04..=0xd7c => write_map(&mut self.grpmod, 0xd00, offset, size, value),
            _ => {}
        }
    }

    /// Read a redistributor register from CPU 0 (frame-relative offset).
    pub fn read_redist(&self, offset: u64, size: AccessSize) -> u64 {
        self.read_redist_at(0, offset, size)
    }

    /// Read a redistributor register for `cpu` (frame-relative offset).
    pub fn read_redist_at(&self, cpu: usize, offset: u64, size: AccessSize) -> u64 {
        let Some(state) = self.cpus.get(cpu) else {
            return 0;
        };
        if let Some(id) = gic_id_register(offset, 0x93) {
            return read_register(id, size);
        }
        match offset {
            0x0000 => read_register(state.red_ctlr & !GICR_CTLR_RWP, size),
            0x0004 => read_register(0x0102_043b, size),
            0x0008 => {
                // Affinity_Value[63:32], Processor_Number[23:8], PLPIS[1], Last[4].
                let affinity = self.cpu_affinity(cpu);
                let last = u64::from(cpu + 1 == self.cpus.len()) << 4;
                let value = (affinity << 32) | ((cpu as u64) << 8) | last | GICR_TYPER_PLPIS;
                read_value(value, size)
            }
            0x0010 => 0,
            0x0070..=0x0077 => read_u64_at(state.lpi_propbaser, 0x0070, offset, size),
            0x0078..=0x007f => read_u64_at(state.lpi_pendbaser, 0x0078, offset, size),
            0x0014 => {
                // WAKER: ChildrenAsleep follows ProcessorSleep immediately (the model has no
                // asynchronous quiesce). Linux writes ProcessorSleep=0 for an online CPU and
                // polls ChildrenAsleep=0; a CPU_OFF request sets ProcessorSleep=1 and sees
                // ChildrenAsleep=1 on the next read.
                let children_asleep = state.waker & 0x2 != 0;
                read_register(u32::from(children_asleep) << 2, size)
            }
            SGI_BASE..=0x1001c => read_register(state.group, size),
            0x10400..=0x107fc => read_bytes(&state.priority, 0x10400, offset, size),
            0x10c00..=0x10cfc => read_bytes(&state.config, 0x10c00, offset, size),
            0x10d00..=0x10d1c => read_register(state.grpmod, size),
            _ => {
                if (SGI_BASE + 0x100..=SGI_BASE + 0x11c).contains(&offset) {
                    read_register(state.enabled, size)
                } else if (SGI_BASE + 0x200..=SGI_BASE + 0x21c).contains(&offset) {
                    read_register(state.pending, size)
                } else if (SGI_BASE + 0x300..=SGI_BASE + 0x31c).contains(&offset) {
                    read_register(state.active, size)
                } else {
                    0
                }
            }
        }
    }

    /// Write a redistributor register for CPU 0 (frame-relative offset).
    pub fn write_redist(&mut self, offset: u64, size: AccessSize, value: u64) {
        self.write_redist_at(0, offset, size, value);
    }

    /// Write a redistributor register for `cpu` (frame-relative offset).
    pub fn write_redist_at(&mut self, cpu: usize, offset: u64, size: AccessSize, value: u64) {
        self.notify_cpu(Some(cpu));
        let Some(state) = self.cpus.get_mut(cpu) else {
            return;
        };
        if offset == 0x0000 {
            let mut ctlr = state.red_ctlr;
            write_register(&mut ctlr, size, value);
            ctlr &= !GICR_CTLR_RWP;
            if ctlr & GICR_CTLR_ENABLE_LPIS == 0 {
                // Disabling LPIs discards any pending/active LPI state, matching the
                // architectural rule that an LPI cannot be pending while disabled.
                state.lpi_pending = [0; LPI_WORDS];
                state.lpi_summary = [0; LPI_SUMMARY_WORDS];
                state.lpi_active = [0; LPI_WORDS];
            }
            state.red_ctlr = ctlr;
        } else if offset == 0x0014 {
            state.waker = value as u32 & 0x2;
        } else if (SGI_BASE..=SGI_BASE + 0x1c).contains(&offset) {
            write_register(&mut state.group, size, value);
        } else if (SGI_BASE + 0x100..=SGI_BASE + 0x11c).contains(&offset) {
            set_local_map(
                &mut state.enabled,
                offset - (SGI_BASE + 0x100),
                size,
                value,
                true,
            );
        } else if (SGI_BASE + 0x180..=SGI_BASE + 0x19c).contains(&offset) {
            set_local_map(
                &mut state.enabled,
                offset - (SGI_BASE + 0x180),
                size,
                value,
                false,
            );
        } else if (SGI_BASE + 0x200..=SGI_BASE + 0x21c).contains(&offset) {
            set_local_map(
                &mut state.pending,
                offset - (SGI_BASE + 0x200),
                size,
                value,
                true,
            );
        } else if (SGI_BASE + 0x280..=SGI_BASE + 0x29c).contains(&offset) {
            set_local_map(
                &mut state.pending,
                offset - (SGI_BASE + 0x280),
                size,
                value,
                false,
            );
        } else if (SGI_BASE + 0x300..=SGI_BASE + 0x31c).contains(&offset) {
            set_local_map(
                &mut state.active,
                offset - (SGI_BASE + 0x300),
                size,
                value,
                true,
            );
        } else if (SGI_BASE + 0x380..=SGI_BASE + 0x39c).contains(&offset) {
            set_local_map(
                &mut state.active,
                offset - (SGI_BASE + 0x380),
                size,
                value,
                false,
            );
        } else if (0x10400..=0x107fc).contains(&offset) {
            write_bytes(&mut state.priority, 0x10400, offset, size, value);
        } else if (0x10c00..=0x10cfc).contains(&offset) {
            write_bytes(&mut state.config, 0x10c00, offset, size, value);
        } else if (0x10d00..=0x10d1c).contains(&offset) {
            write_register(&mut state.grpmod, size, value);
        } else if (0x0070..=0x0077).contains(&offset) {
            write_u64_at(&mut state.lpi_propbaser, 0x0070, offset, size, value);
        } else if (0x0078..=0x007f).contains(&offset) {
            write_u64_at(&mut state.lpi_pendbaser, 0x0078, offset, size, value);
        }
    }

    /// Whether the timer PPI is enabled for CPU 0.
    pub fn timer_enabled(&self) -> bool {
        self.timer_enabled_cpu(0)
    }

    /// Whether the timer PPI is enabled for `cpu`.
    pub fn timer_enabled_cpu(&self, cpu: usize) -> bool {
        self.cpus
            .get(cpu)
            .is_some_and(|state| state.enabled & (1 << TIMER_PPI) != 0)
    }
}

/// `GICD_TYPER` value: 1024 SPIs, LPIs, 16 ID bits.
const GICD_TYPER_VALUE: u32 = 0x1f | GICD_TYPER_LPIS | GICD_TYPER_IDBITS;

fn read_value(value: u64, size: AccessSize) -> u64 {
    value & size.mask()
}

/// Extract the bytes of a 64-bit register at `offset` (relative to `base`).
fn read_u64_at(value: u64, base: u64, offset: u64, size: AccessSize) -> u64 {
    let shift = (offset - base) * 8;
    if shift >= 64 {
        return 0;
    }
    (value >> shift) & size.mask()
}

/// Update the bytes of a 64-bit register at `offset` (relative to `base`).
fn write_u64_at(value: &mut u64, base: u64, offset: u64, size: AccessSize, incoming: u64) {
    let shift = (offset - base) * 8;
    if shift >= 64 {
        return;
    }
    let mask = size.mask() << shift;
    *value = (*value & !mask) | ((incoming & size.mask()) << shift);
}

fn gic_id_register(offset: u64, pidr0: u32) -> Option<u32> {
    Some(match offset {
        0xfe0 | 0xffe0 => pidr0,
        0xfe4 | 0xffe4 => 0xb4,
        0xfe8 | 0xffe8 => 0x3b, // GICv3 architecture revision
        0xfec | 0xffec => 0x00,
        0xff0 | 0xfff0 => 0x04,
        0xff4 | 0xff8 | 0xffc | 0xfff4 | 0xfff8 | 0xfffc => 0,
        _ => return None,
    })
}

fn set_bit(map: &mut [u64; 16], id: u32) {
    map[(id / 64) as usize] |= 1u64 << (id % 64);
}

fn clear_bit(map: &mut [u64; 16], id: u32) {
    map[(id / 64) as usize] &= !(1u64 << (id % 64));
}

/// Set/clear a bit in a 32-bit SGI/PPI register word.
fn set_local_map(state: &mut u32, bit_offset: u64, size: AccessSize, value: u64, set: bool) {
    let bits = (value & size.mask()) as u32;
    let mask = if bit_offset == 0 {
        bits
    } else {
        // SGI/PPI registers are 32-bit; only the first word is modelled.
        0
    };
    if set {
        *state |= mask;
    } else {
        *state &= !mask;
    }
}

// The distributor and redistributor expose 32-bit set/clear registers: word n covers
// INTIDs 32n..32n+31. The flat state arrays pack 64 INTIDs per u64, so a register word can
// straddle neither boundary (each 32-bit word sits entirely in one u64) but the word index is
// *not* the u64 index. Translate explicitly so SPI 33 in ISENABLER1 (word 1, bit 1) maps to
// flat bit 33 instead of flat bit 1.
const MAP_BITS_PER_WORD: usize = 32;

fn map_word(map: &[u64; 16], bit_start: usize) -> u32 {
    let shift = bit_start % 64;
    (map[bit_start / 64] >> shift) as u32
}

fn set_map_word(map: &mut [u64; 16], bit_start: usize, value: u32) {
    let shift = bit_start % 64;
    let mask = 0xffff_ffffu64 << shift;
    map[bit_start / 64] = (map[bit_start / 64] & !mask) | ((u64::from(value) << shift) & mask);
}

fn read_map(map: &[u64; 16], base: u64, offset: u64, size: AccessSize) -> u64 {
    let index = ((offset - base) / 4) as usize;
    if index * MAP_BITS_PER_WORD >= map.len() * 64 {
        return 0;
    }
    read_register(map_word(map, index * MAP_BITS_PER_WORD), size)
}

fn write_map(map: &mut [u64; 16], base: u64, offset: u64, size: AccessSize, value: u64) {
    let index = ((offset - base) / 4) as usize;
    if index * MAP_BITS_PER_WORD >= map.len() * 64 {
        return;
    }
    let mut word = map_word(map, index * MAP_BITS_PER_WORD);
    write_register(&mut word, size, value);
    set_map_word(map, index * MAP_BITS_PER_WORD, word);
}

fn set_map(map: &mut [u64; 16], base: u64, offset: u64, size: AccessSize, value: u64, set: bool) {
    let index = ((offset - base) / 4) as usize;
    if index * MAP_BITS_PER_WORD >= map.len() * 64 {
        return;
    }
    let bits = (value & size.mask()) as u32;
    let mut word = map_word(map, index * MAP_BITS_PER_WORD);
    if set {
        word |= bits;
    } else {
        word &= !bits;
    }
    set_map_word(map, index * MAP_BITS_PER_WORD, word);
}

fn read_bytes(bytes: &[u8], base: u64, offset: u64, size: AccessSize) -> u64 {
    let start = (offset - base) as usize;
    let n = (size.bytes() as usize).min(8);
    let mut value = 0u64;
    for i in 0..n {
        if let Some(byte) = bytes.get(start + i) {
            value |= u64::from(*byte) << (8 * i);
        }
    }
    value
}

fn write_bytes(bytes: &mut [u8], base: u64, offset: u64, size: AccessSize, value: u64) {
    let start = (offset - base) as usize;
    let n = (size.bytes() as usize).min(8);
    for i in 0..n {
        if let Some(byte) = bytes.get_mut(start + i) {
            *byte = (value >> (8 * i)) as u8;
        }
    }
}

/// Shared, thread-safe handle to the machine GIC.
///
/// Cooperative mode takes the lock for the duration of one device access or one ICC system
/// register read/write. The experimental host-thread scheduler holds the machine lock while it
/// steps a vCPU, so these locks are uncontended in that mode and remain safe under any future
/// finer-grained executor.
pub type SharedGic = Arc<Mutex<Gic>>;

/// GIC distributor MMIO window.
pub struct GicDistributor {
    gic: SharedGic,
}

impl GicDistributor {
    /// Create a distributor view over shared GIC state.
    pub fn new(gic: SharedGic) -> Self {
        GicDistributor { gic }
    }
}

impl fmt::Debug for GicDistributor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GicDistributor")
    }
}

impl MmioDevice for GicDistributor {
    fn name(&self) -> &'static str {
        "gicd"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        self.gic.lock().unwrap().read_dist(offset, size)
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        self.gic.lock().unwrap().write_dist(offset, size, value);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// GIC redistributor MMIO window (one `GICR_FRAME_SIZE` frame per vCPU).
pub struct GicRedistributor {
    gic: SharedGic,
    frames: usize,
}

impl GicRedistributor {
    /// Create a single-frame redistributor view over shared GIC state.
    pub fn new(gic: SharedGic) -> Self {
        GicRedistributor { gic, frames: 1 }
    }

    /// Create a redistributor view with `frames` consecutive frames.
    pub fn with_frames(gic: SharedGic, frames: usize) -> Self {
        GicRedistributor {
            gic,
            frames: frames.max(1),
        }
    }
}

impl fmt::Debug for GicRedistributor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GicRedistributor({} frames)", self.frames)
    }
}

impl MmioDevice for GicRedistributor {
    fn name(&self) -> &'static str {
        "gicr"
    }

    fn read(&mut self, offset: u64, size: AccessSize) -> u64 {
        let cpu = (offset / GICR_FRAME_SIZE) as usize;
        if cpu >= self.frames {
            return 0;
        }
        self.gic
            .lock()
            .unwrap()
            .read_redist_at(cpu, offset % GICR_FRAME_SIZE, size)
    }

    fn write(&mut self, offset: u64, size: AccessSize, value: u64) {
        let cpu = (offset / GICR_FRAME_SIZE) as usize;
        if cpu >= self.frames {
            return;
        }
        self.gic
            .lock()
            .unwrap()
            .write_redist_at(cpu, offset % GICR_FRAME_SIZE, size, value);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_interface_acknowledges_and_eois() {
        let mut gic = Gic::new();
        gic.write_icc(ICC_SRE_EL1, 1);
        gic.write_icc(ICC_PMR_EL1, 0xff);
        gic.write_icc(ICC_IGRPEN1_EL1, 1);
        gic.assert_irq(TIMER_PPI);
        // Enabled is still clear, so no pending IRQ.
        assert_eq!(gic.pending_irq(), None);
        gic.write_redist(0x10100, AccessSize::U32, 1 << TIMER_PPI);
        assert_eq!(gic.pending_irq(), Some(TIMER_PPI));
        assert_eq!(gic.read_icc(ICC_IAR1_EL1), u64::from(TIMER_PPI));
        assert_eq!(gic.pending_irq(), None);
        gic.write_icc(ICC_EOIR1_EL1, u64::from(TIMER_PPI));
        assert_eq!(gic.read_icc(ICC_RPR_EL1), 1023);
    }

    #[test]
    fn spi_enable_words_map_to_the_flat_interrupt_bitmap() {
        let mut gic = Gic::new();
        gic.write_icc(ICC_PMR_EL1, 0xff);
        gic.write_icc(ICC_IGRPEN1_EL1, 1);
        // PL011 is SPI 1, so INTID 33: ISENABLER1 bit 1 (not ISENABLER0 bit 1).
        gic.assert_irq(33);
        assert_eq!(gic.pending_irq(), None, "the line is not enabled yet");
        gic.write_dist(0x104, AccessSize::U32, 1 << 1);
        assert_eq!(gic.pending_irq(), Some(33));
        assert_eq!(gic.read_dist(0x104, AccessSize::U32), 1 << 1);
        // Disabling through ICENABLER1 clears exactly the same bit.
        gic.write_dist(0x184, AccessSize::U32, 1 << 1);
        assert_eq!(gic.pending_irq(), None);
        assert_eq!(gic.read_dist(0x104, AccessSize::U32), 0);
    }

    #[test]
    fn distributor_and_redistributor_registers() {
        let gic = Arc::new(Mutex::new(Gic::new()));
        let mut dist = GicDistributor::new(gic.clone());
        let mut red = GicRedistributor::new(gic.clone());
        assert_eq!(
            dist.read(0x0004, AccessSize::U32),
            u64::from(GICD_TYPER_VALUE)
        );
        assert_eq!(
            dist.read(0x0004, AccessSize::U32) & u64::from(GICD_TYPER_LPIS),
            u64::from(GICD_TYPER_LPIS)
        );
        assert_eq!(dist.read(0xffe8, AccessSize::U32), 0x3b);
        assert_eq!(red.read(0xffe8, AccessSize::U32), 0x3b);
        dist.write(0x0000, AccessSize::U32, 1);
        red.write(0x10100, AccessSize::U32, 1 << TIMER_PPI);
        assert!(gic.lock().unwrap().timer_enabled());
        red.write(0x10200, AccessSize::U32, 1 << TIMER_PPI);
        assert_eq!(red.read(0x10200, AccessSize::U32), 1 << TIMER_PPI);
        assert_eq!(red.read(0x0008, AccessSize::U32), 0x10 | GICR_TYPER_PLPIS);
    }

    #[test]
    fn lpi_pending_ack_and_eoi_flow_through_the_cpu_interface() {
        let mut gic = Gic::new();
        gic.write_icc(ICC_PMR_EL1, 0xff);
        gic.write_icc(ICC_IGRPEN1_EL1, 1);
        // LPIs are dropped until the redistributor enables them.
        assert!(!gic.set_lpi_pending(0, LPI_BASE + 5));
        gic.write_redist(0x0000, AccessSize::U32, u64::from(GICR_CTLR_ENABLE_LPIS));
        assert!(gic.lpis_enabled_cpu(0));
        assert!(gic.set_lpi_pending(0, LPI_BASE + 5));
        assert!(gic.lpi_pending_cpu(0, LPI_BASE + 5));
        assert_eq!(gic.pending_irq(), Some(LPI_BASE + 5));
        assert_eq!(gic.read_icc(ICC_IAR1_EL1), u64::from(LPI_BASE + 5));
        assert!(!gic.lpi_pending_cpu(0, LPI_BASE + 5));
        // An active LPI is not re-delivered until EOIR.
        assert_eq!(gic.pending_irq(), None);
        gic.write_icc(ICC_EOIR1_EL1, u64::from(LPI_BASE + 5));
        assert_eq!(gic.read_icc(ICC_RPR_EL1), 1023);
        // A low PMR masks the default LPI priority (0xa0).
        gic.write_icc(ICC_PMR_EL1, 0x80);
        assert!(gic.set_lpi_pending(0, LPI_BASE + 6));
        assert_eq!(gic.pending_irq(), None);
        gic.write_icc(ICC_PMR_EL1, 0xff);
        assert_eq!(gic.pending_irq(), Some(LPI_BASE + 6));
        assert_eq!(gic.read_icc(ICC_IAR1_EL1), u64::from(LPI_BASE + 6));
        // Clearing EnableLPIs discards pending LPI state.
        gic.write_redist(0x0000, AccessSize::U32, 0);
        assert!(!gic.lpis_enabled_cpu(0));
        assert!(!gic.lpi_pending_cpu(0, LPI_BASE + 6));
    }

    #[test]
    fn lpi_property_and_pending_baser_registers_round_trip() {
        let mut gic = Gic::new();
        // Address in bits 51:12, attributes above, IDbits in bits 4:0.
        gic.write_redist(0x0070, AccessSize::U64, 0x4100_0000 | 0x7ff | 15);
        gic.write_redist(0x0078, AccessSize::U64, 0x4200_0000);
        assert_eq!(
            gic.read_redist(0x0070, AccessSize::U64),
            0x4100_0000 | 0x7ff | 15
        );
        assert_eq!(gic.read_redist(0x0078, AccessSize::U64), 0x4200_0000);
        // 32-bit halves are independently addressable, like the MMIO register.
        assert_eq!(
            gic.read_redist(0x0074, AccessSize::U32),
            (0x4100_0000u64 >> 32)
        );
        gic.write_redist(0x0078, AccessSize::U32, 0);
        gic.write_redist(0x007c, AccessSize::U32, 0x0000_0042);
        assert_eq!(gic.read_redist(0x0078, AccessSize::U64), 0x42 << 32);
    }

    #[test]
    fn per_cpu_private_interrupts_are_banked() {
        let mut gic = Gic::with_cpus(2);
        for cpu in 0..2 {
            gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
        }
        // Enable SGI 5 and PPI 30 only on CPU 1.
        gic.write_redist_at(1, 0x10100, AccessSize::U32, (1 << 5) | (1 << TIMER_PPI));
        gic.assert_irq_cpu(1, 5);
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(1), Some(5));
        assert_eq!(gic.read_icc_cpu(1, ICC_IAR1_EL1), 5);
        assert_eq!(gic.pending_irq_cpu(1), None);
        gic.assert_irq_cpu(1, TIMER_PPI);
        assert_eq!(gic.pending_irq_cpu(1), Some(TIMER_PPI));
        // CPU 0's private state is untouched.
        assert!(!gic.timer_enabled_cpu(0));
        assert!(gic.timer_enabled_cpu(1));
        // GICR_TYPER reports the affinity and marks the last frame.
        assert_eq!(
            gic.read_redist_at(0, 0x0008, AccessSize::U64),
            GICR_TYPER_PLPIS
        );
        let typer1 = gic.read_redist_at(1, 0x0008, AccessSize::U64);
        assert_eq!(typer1 >> 32, 1);
        assert_ne!(typer1 & (1 << 4), 0);
    }

    #[test]
    fn sgi1r_routes_to_the_target_cpu() {
        let mut gic = Gic::with_cpus(2);
        for cpu in 0..2 {
            gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
            gic.write_redist_at(cpu, 0x10100, AccessSize::U32, (1 << 7) | (1 << 9));
        }
        // TargetList bit 1 selects CPU 1, INTID 7.
        gic.write_icc_cpu(0, ICC_SGI1R_EL1, (1 << 1) | (7 << 24));
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(1), Some(7));
        // IRM broadcasts to every PE except the requester. Clear CPU 1's SGI first.
        assert_eq!(gic.read_icc_cpu(1, ICC_IAR1_EL1), 7);
        gic.write_icc_cpu(1, ICC_EOIR1_EL1, 7);
        gic.write_icc_cpu(1, ICC_SGI1R_EL1, (1 << 40) | (9 << 24));
        assert_eq!(gic.pending_irq_cpu(0), Some(9));
        assert_eq!(gic.pending_irq_cpu(1), None);
    }

    #[test]
    fn four_cpu_sgi_target_list_and_irm_route_per_redistributor() {
        let mut gic = Gic::with_cpus(4);
        for cpu in 0..4 {
            gic.write_icc_cpu(cpu, ICC_SRE_EL1, 1);
            gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
            gic.write_redist_at(cpu, 0x10100, AccessSize::U32, (1 << 7) | (1 << 9));
        }
        // TargetList bits 2 and 3 select CPUs 2 and 3; INTID 7.
        gic.write_icc_cpu(0, ICC_SGI1R_EL1, (1 << 2) | (1 << 3) | (7 << 24));
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(1), None);
        assert_eq!(gic.pending_irq_cpu(2), Some(7));
        assert_eq!(gic.pending_irq_cpu(3), Some(7));
        for cpu in [2, 3] {
            assert_eq!(gic.read_icc_cpu(cpu, ICC_IAR1_EL1), 7);
            gic.write_icc_cpu(cpu, ICC_EOIR1_EL1, 7);
        }
        // An IRM broadcast from CPU 3 reaches every other PE but not itself.
        gic.write_icc_cpu(3, ICC_SGI1R_EL1, (1 << 40) | (9 << 24));
        for cpu in 0..3 {
            assert_eq!(gic.pending_irq_cpu(cpu), Some(9), "CPU {cpu}");
        }
        assert_eq!(gic.pending_irq_cpu(3), None);
        for cpu in 0..3 {
            assert_eq!(gic.read_icc_cpu(cpu, ICC_IAR1_EL1), 9);
            gic.write_icc_cpu(cpu, ICC_EOIR1_EL1, 9);
        }
        // A target in another affinity group must not match the flat Aff0-only CPUs.
        gic.write_icc_cpu(0, ICC_SGI1R_EL1, (1 << 16) | 0xffff | (7 << 24));
        for cpu in 0..4 {
            assert_eq!(gic.pending_irq_cpu(cpu), None, "CPU {cpu}");
        }
    }

    #[test]
    fn sixteen_cpu_sgi_target_list_and_last_frame() {
        let mut gic = Gic::with_cpus(16);
        for cpu in 0..16 {
            gic.write_icc_cpu(cpu, ICC_SRE_EL1, 1);
            gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
            gic.write_redist_at(cpu, 0x10100, AccessSize::U32, (1 << 7) | (1 << 9));
            // GICR_TYPER: affinity Aff0 = cpu, processor number, Last only on frame 15.
            let typer = gic.read_redist_at(cpu, 0x0008, AccessSize::U64);
            assert_eq!(typer >> 32, cpu as u64);
            assert_eq!((typer >> 8) & 0xffff, cpu as u64);
            assert_eq!(typer & (1 << 4) != 0, cpu == 15);
        }
        // The full 16-bit target list: CPUs 5 and 15.
        gic.write_icc_cpu(0, ICC_SGI1R_EL1, (1 << 5) | (1 << 15) | (7 << 24));
        for cpu in 0..16 {
            let want = (cpu == 5 || cpu == 15).then_some(7);
            assert_eq!(gic.pending_irq_cpu(cpu), want, "CPU {cpu}");
        }
        for cpu in [5, 15] {
            assert_eq!(gic.read_icc_cpu(cpu, ICC_IAR1_EL1), 7);
            gic.write_icc_cpu(cpu, ICC_EOIR1_EL1, 7);
        }
        // IRM from CPU 15 reaches the other fifteen.
        gic.write_icc_cpu(15, ICC_SGI1R_EL1, (1 << 40) | (9 << 24));
        for cpu in 0..15 {
            assert_eq!(gic.pending_irq_cpu(cpu), Some(9), "CPU {cpu}");
        }
        assert_eq!(gic.pending_irq_cpu(15), None);
    }

    #[test]
    fn redistributor_affinity_routing_uses_mpidr_not_frame_index() {
        // Non-zero, non-contiguous MPIDR Aff0 values: the frame index and the affinity differ.
        let mut gic = Gic::with_cpu_affinities(&[8, 9, 10, 11]);
        assert_eq!(gic.cpu_count(), 4);
        for cpu in 0..4 {
            assert_eq!(gic.cpu_affinity(cpu), 8 + cpu as u64);
            gic.write_icc_cpu(cpu, ICC_SRE_EL1, 1);
            gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
        }
        // GICR_TYPER carries the affinity and only the fourth frame is Last.
        for cpu in 0..4 {
            let typer = gic.read_redist_at(cpu, 0x0008, AccessSize::U64);
            assert_eq!(typer >> 32, 8 + cpu as u64);
            assert_eq!(typer & (1 << 4) != 0, cpu == 3);
        }
        // SGI target list bit 10 selects the CPU whose Aff0 is 10, not frame 10.
        gic.write_redist_at(2, 0x10100, AccessSize::U32, 1 << 7);
        gic.write_icc_cpu(0, ICC_SGI1R_EL1, (1 << 10) | (7 << 24));
        assert_eq!(gic.pending_irq_cpu(2), Some(7));
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(3), None);
        assert_eq!(gic.read_icc_cpu(2, ICC_IAR1_EL1), 7);
        gic.write_icc_cpu(2, ICC_EOIR1_EL1, 7);
        // GICD_IROUTER affinity 11 routes SPI 1 (INTID 33) to frame 3.
        gic.write_dist(0x104, AccessSize::U32, 1 << 1);
        gic.write_dist(0x6008, AccessSize::U64, 11);
        gic.assert_irq(33);
        for cpu in 0..3 {
            assert_eq!(gic.pending_irq_cpu(cpu), None, "CPU {cpu}");
        }
        assert_eq!(gic.pending_irq_cpu(3), Some(33));
    }

    #[test]
    fn per_cpu_timers_are_isolated_across_four_redistributors() {
        let mut gic = Gic::with_cpus(4);
        for cpu in 0..4 {
            gic.write_icc_cpu(cpu, ICC_SRE_EL1, 1);
            gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
        }
        for cpu in [1, 3] {
            gic.write_redist_at(cpu, 0x10100, AccessSize::U32, 1 << TIMER_PPI);
        }
        assert!(!gic.timer_enabled_cpu(0));
        assert!(gic.timer_enabled_cpu(1));
        assert!(!gic.timer_enabled_cpu(2));
        assert!(gic.timer_enabled_cpu(3));
        gic.assert_irq_cpu(3, TIMER_PPI);
        for cpu in 0..3 {
            assert_eq!(gic.pending_irq_cpu(cpu), None, "CPU {cpu}");
        }
        assert_eq!(gic.pending_irq_cpu(3), Some(TIMER_PPI));
        assert_eq!(gic.read_icc_cpu(3, ICC_IAR1_EL1), u64::from(TIMER_PPI));
        gic.write_icc_cpu(3, ICC_EOIR1_EL1, u64::from(TIMER_PPI));
        assert_eq!(gic.pending_irq_cpu(3), None);
        // A timer asserted on another CPU stays private to its redistributor.
        gic.assert_irq_cpu(1, TIMER_PPI);
        assert_eq!(gic.pending_irq_cpu(1), Some(TIMER_PPI));
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(2), None);
        assert_eq!(gic.pending_irq_cpu(3), None);
    }

    #[test]
    fn spi_router_selects_the_target_cpu() {
        let mut gic = Gic::with_cpus(2);
        for cpu in 0..2 {
            gic.write_icc_cpu(cpu, ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, ICC_IGRPEN1_EL1, 1);
        }
        gic.write_dist(0x104, AccessSize::U32, 1 << 1);
        // INTID 33 is SPI 1: IROUTER1 lives at 0x6008.
        gic.write_dist(0x6008, AccessSize::U64, 1);
        gic.assert_irq(33);
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(1), Some(33));
        gic.write_dist(0x6008, AccessSize::U64, 1 << 31);
        assert_eq!(gic.pending_irq_cpu(0), Some(33));
        assert_eq!(gic.pending_irq_cpu(1), Some(33));
    }

    #[test]
    fn redistributor_frames_route_to_distinct_cpus() {
        let gic = Arc::new(Mutex::new(Gic::with_cpus(2)));
        let mut red = GicRedistributor::with_frames(gic.clone(), 2);
        red.write(GICR_FRAME_SIZE + 0x10100, AccessSize::U32, 1 << 5);
        assert_eq!(
            gic.lock()
                .unwrap()
                .read_redist_at(1, 0x10100, AccessSize::U32),
            1 << 5
        );
        assert_eq!(
            gic.lock()
                .unwrap()
                .read_redist_at(0, 0x10100, AccessSize::U32),
            0
        );
        // A frame beyond the mapped count reads as zero and ignores writes.
        assert_eq!(red.read(2 * GICR_FRAME_SIZE + 0x0008, AccessSize::U64), 0);
    }
}
