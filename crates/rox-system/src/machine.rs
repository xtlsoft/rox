//! The QEMU-virt-like machine and the system-mode execution loop.
//!
//! [`Machine`] owns memory, the vCPU contexts and the run budget. It can load a raw binary at
//! [`crate::memmap::RAM_BASE`], a minimal AArch64 `ET_EXEC` ELF, or an arm64 Linux `Image`
//! (with optional initrd and command line), build a device tree describing the machine, reset
//! the CPU to EL1 with the MMU off, and execute until the guest requests `PSCI
//! SYSTEM_OFF`/`SYSTEM_RESET`, the step budget runs out, or an unhandled trap is reported.
//!
//! The CPU's translation registers are sampled into [`SystemMemory`] before every step, so
//! `MSR SCTLR_EL1`/`TTBR0_EL1`/`TCR_EL1`/`MAIR_EL1` take effect on the next instruction.
//!
//! `HVC`/`SMC` are interpreted as PSCI calls. `BRK` enters the EL1 synchronous vector
//! (so the kernel can print WARN/BUG stacks) and pending GIC IRQs enter the IRQ vector at
//! `VBAR_EL1 + 0x280`. Other traps are returned to the caller.

use alloc::boxed::Box;
use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use rox_devices::{
    MmioBus, MmioError, PciHost, Pl011, Pl031, VirtioInputConfig, VirtioInputKind, VirtioMmio,
    VirtioPci, VirtioTransport,
};
use rox_mem::{MemError, MemErrorKind, Memory, PAGE_SIZE};

use crate::cpu::{ArmCpu, StepContext};
use crate::elf::{self, ElfError};
use crate::exclusive::{GlobalMonitor, SharedExclusiveMonitor};
use crate::fdt;
use crate::gic::{Gic, GicDistributor, GicRedistributor, SharedGic};
use crate::image::{self, ImageError};
use crate::its::{Its, ItsStats};
use crate::jit::{JitFallback, JitStep, SystemJitStats};
use crate::memmap;
use crate::memory::{CpuMemState, CpuMemory, SystemMemory};
use crate::mmu::{FaultKind, MmuConfig, MmuFault};
use crate::shared_ram::SharedRam;
use crate::sysreg::{ELR_EL1, ESR_EL1, FAR_EL1, SPSR_EL1};
use crate::trap::{ExitReason, RunOutcome, SystemTrap};
use crate::virtio_9p::{HostShare, NinepStats, Virtio9pQueue};
use crate::virtio_balloon::{BalloonStats, VirtioBalloon, VirtioBalloonQueue};
use crate::virtio_blk::{BlockDisk, VirtioBlockQueue};
use crate::virtio_console::{ConsoleStats, HostConsole, VirtioConsoleQueue};
use crate::virtio_input::{InputEvent, InputStats, VirtioInput, VirtioInputQueue};
use crate::virtio_net::{HostNetwork, NetConfig, NetStats, VirtioNetQueue};
use crate::virtio_rng::{RngStats, VirtioRng, VirtioRngQueue};

mod firmware;
mod windev;
mod pacer;
/// Exception-path trace switches, read once: the exception entry paths run for every syscall,
/// page fault and interrupt, where a `getenv` per entry showed up in boot profiles.
mod trace_env {
    use std::sync::OnceLock;

    fn flag(cell: &OnceLock<bool>, name: &str) -> bool {
        *cell.get_or_init(|| std::env::var_os(name).is_some())
    }

    /// `ROX_EL0_TRACE`.
    pub(crate) fn el0() -> bool {
        static CELL: OnceLock<bool> = OnceLock::new();
        flag(&CELL, "ROX_EL0_TRACE")
    }

    /// `ROX_IRQ_TRACE`.
    pub(crate) fn irq() -> bool {
        static CELL: OnceLock<bool> = OnceLock::new();
        flag(&CELL, "ROX_IRQ_TRACE")
    }

    /// `ROX_PT_DUMP`.
    pub(crate) fn pt_dump() -> bool {
        static CELL: OnceLock<bool> = OnceLock::new();
        flag(&CELL, "ROX_PT_DUMP")
    }

    /// A device-poll trace switch (`ROX_VIRTIO_TRACE`, `ROX_RNG_TRACE`, ...), read once: the
    /// polls run at every turn start, where a `getenv` each showed up in boot profiles.
    pub(crate) fn device(name: &'static str) -> bool {
        const NAMES: [&str; 5] = [
            "ROX_VIRTIO_TRACE",
            "ROX_NET_TRACE",
            "ROX_9P_TRACE",
            "ROX_CONSOLE_TRACE",
            "ROX_RNG_TRACE",
        ];
        static CELLS: [OnceLock<bool>; 5] = [const { OnceLock::new() }; 5];
        match NAMES.iter().position(|known| *known == name) {
            Some(index) => flag(&CELLS[index], name),
            None => std::env::var_os(name).is_some(),
        }
    }
}

mod parallel;

pub use firmware::{FirmwareConfig, RamfbConfig, dtb_append_root_nodes};

/// Retired instructions between two wall-clock syncs ([`Machine::set_wall_clock`]): about
/// 50-100 us of emulated work, the resolution of the guest clock.
pub const WALL_SYNC_INSNS: u64 = 8192;

/// The wall-clock reference of [`Machine::set_wall_clock`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct WallClock {
    /// Host time at counter value `base`.
    start: std::time::Instant,
    base: u64,
    /// `executed` value of the next sync.
    next_sync: u64,
}

impl WallClock {
    fn new(counter: u64, executed: u64) -> WallClock {
        WallClock {
            start: std::time::Instant::now(),
            base: counter,
            next_sync: executed.wrapping_add(WALL_SYNC_INSNS),
        }
    }

    /// The counter value for host time `now`.
    pub(crate) fn target(&self, now: std::time::Instant) -> u64 {
        let nanos = now.saturating_duration_since(self.start).as_nanos();
        self.base
            .wrapping_add((nanos * u128::from(crate::sysreg::DEFAULT_CNTFRQ) / 1_000_000_000) as u64)
    }

    /// The counter jumped to `to` at `now`: if that is ahead of the clock, continue from it.
    pub(crate) fn follow(&mut self, to: u64, now: std::time::Instant) {
        if to > self.target(now) {
            self.start = now;
            self.base = to;
        }
    }
}

/// Maximum number of vCPUs the GIC redistributor window and scheduler support.
pub const MAX_VCPUS: usize = 16;

/// PSCI power-state encoding used by the machine's atomic power state.
pub(crate) const POWER_OFF: u64 = 0;
/// PSCI CPU_ON accepted but not applied by the target vCPU yet.
pub(crate) const POWER_ON_PENDING: u64 = 1;
/// The vCPU is running.
pub(crate) const POWER_ON: u64 = 2;

// Each vCPU owns a 128 KiB redistributor frame in the GICR window. Keep the two limits in
// lock-step: raising MAX_VCPUS without growing GICR_SIZE would alias frames.
const _: () = assert!(
    MAX_VCPUS as u64 * crate::gic::GICR_FRAME_SIZE <= memmap::GICR_SIZE,
    "GICR window must hold one redistributor frame per vCPU"
);

/// PSCI `VERSION`.
pub const PSCI_VERSION: u32 = 0x8400_0000;
/// PSCI `CPU_SUSPEND`.
pub const PSCI_CPU_SUSPEND: u32 = 0x8400_0001;
/// PSCI `CPU_ON` (32-bit and 64-bit IDs share the low 30 bits).
pub const PSCI_CPU_ON: u32 = 0x8400_0003;
/// PSCI `CPU_OFF`.
pub const PSCI_CPU_OFF: u32 = 0x8400_0002;
/// PSCI `AFFINITY_INFO`.
pub const PSCI_AFFINITY_INFO: u32 = 0x8400_0004;
/// PSCI `MIGRATE_INFO_TYPE`.
pub const PSCI_MIGRATE_INFO_TYPE: u32 = 0x8400_0006;
/// PSCI `MIGRATE_INFO_UP_CPU`.
pub const PSCI_MIGRATE_INFO_UP_CPU: u32 = 0x8400_0007;
/// PSCI `SYSTEM_OFF`.
pub const PSCI_SYSTEM_OFF: u32 = 0x8400_0008;
/// PSCI `SYSTEM_RESET`.
pub const PSCI_SYSTEM_RESET: u32 = 0x8400_0009;
/// PSCI `FEATURES`.
pub const PSCI_FEATURES: u32 = 0x8400_000A;
/// Return value of PSCI `VERSION`: version 1.1.
pub const PSCI_VERSION_1_1: u64 = 0x0001_0001;

/// Default Linux command line used by [`Machine::boot_image`] when the caller passes an empty
/// string.
pub const DEFAULT_IMAGE_CMDLINE: &str =
    "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps";

/// How the machine executes its vCPUs on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SmpExecution {
    /// One host thread schedules every vCPU round-robin, one instruction at a time. This is the
    /// default and the only mode with a deterministic instruction schedule.
    #[default]
    Cooperative,
    /// Experimental host-thread backend: one host thread per vCPU. Every shared resource (guest
    /// RAM, the MMIO bus, the GIC and the machine bookkeeping) is protected by one global machine
    /// lock, so the threads are synchronized but do **not** run guest instructions concurrently.
    /// See the crate docs for why true parallel execution needs a per-vCPU translation regime and
    /// device split first.
    HostThreads,
}

impl SmpExecution {
    /// Whether this mode runs a vCPU on each host thread.
    pub const fn is_host_threaded(self) -> bool {
        matches!(self, SmpExecution::HostThreads)
    }
}

/// Machine configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineConfig {
    /// RAM size in bytes. Must be a multiple of 4 KiB and at least [`memmap::MIN_RAM_SIZE`].
    pub ram_size: u64,
    /// Boot CPU affinity encoded in `MPIDR_EL1` (Aff0). Additional vCPUs use
    /// `cpu_id + 1`, `cpu_id + 2`, ... so a single-CPU machine keeps its old identity.
    pub cpu_id: u32,
    /// Number of vCPUs, 1..=[`MAX_VCPUS`]. The boot vCPU is the first entry of the vector.
    pub cpu_count: u32,
    /// vCPU execution backend. [`SmpExecution::Cooperative`] is the default; the experimental
    /// [`SmpExecution::HostThreads`] mode is also selectable with `ROX_SMP_PARALLEL=1`, which
    /// overrides this field when the machine is created.
    pub execution: SmpExecution,
}

impl Default for MachineConfig {
    fn default() -> Self {
        MachineConfig {
            ram_size: memmap::DEFAULT_RAM_SIZE,
            cpu_id: 0,
            cpu_count: 1,
            execution: SmpExecution::Cooperative,
        }
    }
}

impl MachineConfig {
    /// A configuration with `count` vCPUs, booting CPU 0 in cooperative mode.
    pub const fn with_cpus(count: u32) -> Self {
        MachineConfig {
            ram_size: memmap::DEFAULT_RAM_SIZE,
            cpu_id: 0,
            cpu_count: count,
            execution: SmpExecution::Cooperative,
        }
    }

    /// A configuration with `count` vCPUs in the experimental host-thread backend.
    pub const fn with_cpus_host_threaded(count: u32) -> Self {
        MachineConfig {
            ram_size: memmap::DEFAULT_RAM_SIZE,
            cpu_id: 0,
            cpu_count: count,
            execution: SmpExecution::HostThreads,
        }
    }

    /// The MPIDR Aff0 / GIC affinity of vCPU `index`.
    pub const fn cpu_affinity(&self, index: u32) -> u32 {
        self.cpu_id.wrapping_add(index)
    }

    /// Apply the runtime opt-in: `ROX_SMP_PARALLEL=1` selects the host-thread backend.
    ///
    /// The environment can only *enable* the experimental mode. `ROX_SMP_PARALLEL=0` (or an
    /// absent variable) leaves the explicit configuration untouched, which keeps cooperative
    /// mode the unchallenged default even when a caller built a `MachineConfig` by hand.
    fn with_env_overrides(mut self) -> Self {
        if let Ok(value) = std::env::var("ROX_SMP_PARALLEL")
            && matches!(
                value.trim(),
                "1" | "true" | "TRUE" | "True" | "yes" | "YES" | "Yes"
            )
        {
            self.execution = SmpExecution::HostThreads;
        }
        self
    }
}

/// Why a machine could not be created.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MachineError {
    /// RAM size is below the minimum or not page aligned.
    InvalidRamSize(u64),
    /// The vCPU count is zero, above [`MAX_VCPUS`], or the affinities overflow Aff0.
    InvalidCpuCount(u32),
    /// The device bus rejected a range.
    Mmio(MmioError),
}

impl fmt::Display for MachineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MachineError::InvalidRamSize(size) => {
                write!(f, "invalid RAM size {size:#x}")
            }
            MachineError::InvalidCpuCount(count) => {
                write!(f, "invalid vCPU count {count} (expected 1..={MAX_VCPUS})")
            }
            MachineError::Mmio(error) => write!(f, "device mapping failed: {error}"),
        }
    }
}

impl From<MmioError> for MachineError {
    fn from(error: MmioError) -> Self {
        MachineError::Mmio(error)
    }
}

/// Why an image could not be loaded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoadError {
    /// The image did not fit in RAM.
    DoesNotFit {
        /// Start address.
        addr: u64,
        /// Length in bytes.
        len: u64,
    },
    /// The arm64 `Image` header was invalid.
    Image(ImageError),
    /// The ELF parser rejected the image.
    Elf(ElfError),
    /// The underlying RAM write failed.
    Memory(MemError),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::DoesNotFit { addr, len } => {
                write!(
                    f,
                    "image of {len:#x} bytes at {addr:#x} does not fit in RAM"
                )
            }
            LoadError::Image(error) => write!(f, "Image load failed: {error}"),
            LoadError::Elf(error) => write!(f, "ELF load failed: {error}"),
            LoadError::Memory(error) => write!(f, "load failed: {error}"),
        }
    }
}

impl From<MemError> for LoadError {
    fn from(error: MemError) -> Self {
        LoadError::Memory(error)
    }
}

impl From<ElfError> for LoadError {
    fn from(error: ElfError) -> Self {
        LoadError::Elf(error)
    }
}

impl From<ImageError> for LoadError {
    fn from(error: ImageError) -> Self {
        LoadError::Image(error)
    }
}

/// Information about a completed [`Machine::boot_image`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BootInfo {
    /// Kernel entry point (the first instruction of the loaded Image).
    pub entry: u64,
    /// Device tree address passed in `x0`.
    pub dtb: u64,
    /// Initial ramdisk physical range, when one was supplied.
    pub initrd: Option<(u64, u64)>,
}

/// Why a Linux Image boot could not be prepared.
#[derive(Debug)]
pub enum BootError {
    /// Reading the image or initrd file failed.
    Io(std::io::Error),
    /// The Image header was invalid.
    Image(ImageError),
    /// The kernel/initrd/DTB did not fit in RAM.
    Load(LoadError),
    /// The initrd would overlap the kernel or the DTB.
    InitrdOverlap {
        /// Start of the initrd.
        initrd: u64,
        /// End (exclusive) of the initrd.
        initrd_end: u64,
        /// Conflicting range start.
        other: u64,
        /// Conflicting range end.
        other_end: u64,
    },
}

impl fmt::Display for BootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BootError::Io(error) => write!(f, "I/O error: {error}"),
            BootError::Image(error) => write!(f, "Image error: {error}"),
            BootError::Load(error) => write!(f, "load error: {error}"),
            BootError::InitrdOverlap {
                initrd,
                initrd_end,
                other,
                other_end,
            } => write!(
                f,
                "initrd [{initrd:#x}, {initrd_end:#x}) overlaps [{other:#x}, {other_end:#x})"
            ),
        }
    }
}

impl From<std::io::Error> for BootError {
    fn from(error: std::io::Error) -> Self {
        BootError::Io(error)
    }
}

impl From<ImageError> for BootError {
    fn from(error: ImageError) -> Self {
        BootError::Image(error)
    }
}

impl From<LoadError> for BootError {
    fn from(error: LoadError) -> Self {
        BootError::Load(error)
    }
}

impl From<MemError> for BootError {
    fn from(error: MemError) -> Self {
        BootError::Load(LoadError::Memory(error))
    }
}

enum PsciAction {
    Retire,
    /// The calling vCPU powered itself off; it must not retire or execute again.
    CpuOff,
    Exit(ExitReason),
    Trap(SystemTrap),
}

/// One exception-entry record kept for abort diagnosis (`ROX_ABORT_TRACE`).
#[derive(Clone, Copy, Debug)]
struct AbortRecord {
    index: u64,
    step: u64,
    cpu: u32,
    lower: bool,
    pc: u64,
    far: u64,
    esr: u32,
    el: u8,
    sp: u64,
    sp_el0: u64,
    sp_el1: u64,
    ttbr0: u64,
    ttbr1: u64,
    tcr: u64,
    word: Option<u32>,
    x0: u64,
    x8: u64,
    x30: u64,
}

impl AbortRecord {
    const EMPTY: Self = AbortRecord {
        index: 0,
        step: 0,
        cpu: 0,
        lower: false,
        pc: 0,
        far: 0,
        esr: 0,
        el: 0,
        sp: 0,
        sp_el0: 0,
        sp_el1: 0,
        ttbr0: 0,
        ttbr1: 0,
        tcr: 0,
        word: None,
        x0: 0,
        x8: 0,
        x30: 0,
    };
}

/// Power state of one vCPU, as seen by PSCI `AFFINITY_INFO`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VcpuState {
    /// Reset and not scheduled (PSCI `AFFINITY_INFO` returns OFF).
    Off,
    /// PSCI `CPU_ON` accepted, waiting for the scheduler to enter the requested PC
    /// (`AFFINITY_INFO` returns ON_PENDING).
    OnPending,
    /// Running or idle (PSCI `AFFINITY_INFO` returns ON).
    On,
}

/// One vCPU context: architectural state, MPIDR affinity and power state.
#[derive(Debug)]
pub struct Vcpu {
    cpu: ArmCpu,
    affinity: u64,
    state: VcpuState,
    /// This vCPU's stage-1 regime and fault slot. Per vCPU, so two vCPUs can translate
    /// through different page tables at the same time.
    mem: CpuMemState,
}

impl Vcpu {
    /// The vCPU's architectural and system-register state.
    pub fn cpu(&self) -> &ArmCpu {
        &self.cpu
    }

    /// The vCPU's architectural and system-register state, mutably.
    pub fn cpu_mut(&mut self) -> &mut ArmCpu {
        &mut self.cpu
    }

    /// MPIDR Aff0 value.
    pub const fn affinity(&self) -> u64 {
        self.affinity
    }

    /// Current power state.
    pub const fn state(&self) -> VcpuState {
        self.state
    }

    /// This vCPU's stage-1 state (its own `Mmu` and fault slot).
    pub const fn mem(&self) -> &CpuMemState {
        &self.mem
    }
}

/// An SMP `virt` machine: shared RAM and devices, one context per vCPU.
#[derive(Debug)]
pub struct Machine {
    memory: Arc<SystemMemory>,
    /// Machine-wide exclusive monitor for LDXR/STXR across vCPUs.
    monitor: SharedExclusiveMonitor,
    /// Persistent PSCI power state per vCPU (0 = off, 1 = on-pending, 2 = on). It lives on
    /// the machine rather than inside one run, so a CPU_ON committed at the end of a run is
    /// applied (with its entry/context mailbox) by the next run instead of being lost.
    power: [AtomicU64; MAX_VCPUS],
    /// PSCI CPU_ON entry-point mailbox, per vCPU.
    power_entry: [AtomicU64; MAX_VCPUS],
    /// PSCI CPU_ON context-id mailbox, per vCPU.
    power_context: [AtomicU64; MAX_VCPUS],
    /// vCPU contexts; entry 0 is the boot CPU.
    cpus: Vec<Vcpu>,
    /// Opt-in T1 execution (ROX_SYSTEM_JIT=1 or Machine::enable_system_jit).
    ///
    /// The cooperative backend owns the dispatcher directly. The host-thread backend uses
    /// [crate::jit::ThreadedJit], which carries one execution gate and one code-cache shard
    /// per vCPU instead of a single dispatcher mutex.
    jit: Option<crate::jit::SystemJit>,
    /// The sharded dispatcher when the machine runs the host-thread backend.
    threaded_jit: Option<Arc<crate::jit::ThreadedJit>>,
    /// Index of the last scheduled vCPU.
    current: usize,
    /// Round-robin cursor (index of the next candidate).
    scheduler_cursor: usize,
    /// Bit `i` is set when vCPU `i` is scheduled or waiting to be committed (`On` or
    /// `OnPending`). The round-robin then finds the next runnable vCPU with one shift and one
    /// `trailing_zeros` instead of walking the `Off` entries, which is what a boot pays for
    /// while three secondaries have not been released yet.
    vcpu_mask: u32,
    /// Cooperative scheduler quantum: how many guest instructions the scheduled vCPU retires
    /// before the round-robin moves on (see [`DEFAULT_COOPERATIVE_QUANTUM`]).
    quantum: u64,
    /// The `executed` count at which the current vCPU's turn ends.
    turn_end: u64,
    /// The current vCPU gave up the rest of its turn (`WFI`/`WFE`).
    turn_yield: bool,
    /// Real-time idle pacing ([`Machine::set_realtime_idle`]); `None` keeps the counter purely
    /// instruction-driven and the run deterministic.
    pacer: Option<pacer::Pacer>,
    /// Wall-clock guest counter ([`Machine::set_wall_clock`]); `None` keeps the counter
    /// advancing by one tick per retired instruction.
    wall: Option<WallClock>,
    /// vCPUs parked in `WFI` by the pacer: the round-robin skips them until an interrupt is
    /// pending for them or their timer is due. Always zero without pacing.
    halted: u32,
    /// Whether the current vCPU's last retired instruction redirected control (its next PC is
    /// not the following address): with a quantum above 1, a turn only ends there.
    last_taken: bool,
    /// The `executed` count from which the next turn start polls the devices.
    next_poll: u64,
    /// `ROX_SYSTEM_JIT_FREE_CHAIN=1`: the cooperative JIT ignores the turn bound.
    jit_free_chain: bool,
    /// Bumped whenever the interrupt controller could have changed what
    /// [`Machine::pending_irq`] would answer.
    irq_epoch: u64,
    /// The cached answer of [`Machine::pending_irq`] per vCPU, with the epoch it was taken at.
    irq_cache: [Option<(u64, bool)>; MAX_VCPUS],
    /// Whether a vCPU's stage-1 regime may have changed since it was last published.
    regime_dirty: [bool; MAX_VCPUS],
    /// The regime last published for each vCPU, valid while `regime_dirty` is false.
    regime_now: [(MmuConfig, u8); MAX_VCPUS],
    /// vCPU whose stage-1 regime is currently published into shared memory.
    active_cpu: Option<usize>,
    /// Single system counter shared by the architectural timers.
    counter: u64,
    config: MachineConfig,
    entry: u64,
    dtb_addr: u64,
    executed: u64,
    irq_trace_count: u64,
    el0_fault_far: Option<u64>,
    el0_fault_steps: u64,
    /// Whether `ROX_NO_IRQ` was set at machine creation (kept as a field: reading the
    /// process environment per instruction is a global lock and shows up in profiles).
    no_irq: bool,
    /// Whether `ROX_ABORT_TRACE` was set at boot.
    abort_trace_on: bool,
    /// Total exception entries recorded by `record_abort`.
    abort_count: u64,
    /// Lower-EL abort count.
    el0_abort_count: u64,
    /// Same-EL abort count.
    el1_abort_count: u64,
    /// The last same-EL `(pc, far, esr)` and how many times it has repeated.
    same_abort_key: Option<(u64, u64, u32)>,
    same_abort_repeats: u64,
    /// Ring of the most recent abort records, for the EL0 watchdog.
    abort_ring: [AbortRecord; 16],
    abort_ring_len: usize,
    abort_ring_next: usize,
    /// PC-page histogram sampled every 4096 retired instructions (`ROX_PC_HIST`).
    pc_hist_on: bool,
    pc_hist: BTreeMap<u64, u64>,
    pc_hist_samples: u64,
    /// Optional early stop after this many steps since the last lower-EL abort.
    stall_limit: Option<u64>,
    /// Host input bytes not yet moved into the PL011 RX FIFO.
    console_input: VecDeque<u8>,
    /// Last sampled PL011 interrupt-line level.
    console_line: bool,
    /// Whether the PL011 RX FIFO still held data at the last poll.
    console_rx_queued: bool,
    /// Host file backing virtio-mmio slot 0, when attached.
    block_disk: Option<BlockDisk>,
    /// Host-side progress through the virtio-blk request queue.
    block_queue: VirtioBlockQueue,
    /// Last sampled virtio-mmio slot-0 interrupt-line level.
    virtio_line: bool,
    /// Transport carrying the block device (virtio-mmio slot 0 by default).
    block_bus: VirtioBus,
    /// Host user-mode network backend backing the virtio-net slot, when attached.
    network: Option<HostNetwork>,
    /// Host-side progress through the virtio-net RX/TX queues.
    net_queue: VirtioNetQueue,
    /// Last sampled virtio-net interrupt-line level.
    net_line: bool,
    /// Transport carrying the network device (virtio-mmio slot 1 by default).
    net_bus: VirtioBus,
    /// Countdown to the next network poll (the backend is sampled less often than the bus).
    net_poll_countdown: u32,
    /// Host directory backing the virtio-9p transport, when attached.
    share: Option<HostShare>,
    /// Host-side progress through the 9P request queue and its fid table.
    ninep_queue: Virtio9pQueue,
    /// Last sampled virtio-9p interrupt-line level.
    ninep_line: bool,
    /// Transport carrying the 9P server (virtio-mmio slot 2 by default).
    ninep_bus: VirtioBus,
    /// Host-stdio backend backing the multiport console, when attached.
    console: Option<HostConsole>,
    /// Host-side progress through the console queues and control protocol.
    console_queue: VirtioConsoleQueue,
    /// Last sampled virtio-console interrupt-line level.
    console_virtio_line: bool,
    /// Countdown to the next console poll (host input is not interrupt-driven).
    console_poll_countdown: u32,
    /// Entropy source backing the virtio-rng slot, when attached.
    rng: Option<VirtioRng>,
    /// Host-side progress through the virtio-rng request queue.
    rng_queue: VirtioRngQueue,
    /// Last sampled virtio-rng interrupt-line level.
    rng_line: bool,
    /// virtio-input keyboard (EV_KEY) and its event queue.
    input_keyboard: VirtioInputSlot,
    /// virtio-input pointer/tablet (EV_KEY/EV_REL/EV_ABS) and its event queue.
    input_tablet: VirtioInputSlot,
    /// Host-side virtual memory balloon, when attached.
    balloon: Option<VirtioBalloon>,
    /// Host-side progress through the balloon queues.
    balloon_queue: VirtioBalloonQueue,
    /// Last sampled balloon interrupt-line level.
    balloon_line: bool,
    /// Transport carrying the balloon (virtio-mmio slot 7 by default).
    balloon_bus: VirtioBus,
    gic: SharedGic,
    /// Set by the ITS when the guest posts command-queue entries; polled by the run loop.
    its_kick: Arc<AtomicBool>,
    /// Set by fw_cfg when the guest posts a DMA descriptor (firmware boots only).
    fw_cfg_kick: Option<Arc<AtomicBool>>,
    /// Whether non-virtio PCI functions (NVMe, xHCI) are attached; gates their poll.
    pci_functions: bool,
}

/// Default number of instructions a host-thread vCPU executes between visits to the shared
/// run state (the retired-instruction total, the system counter, the stop flag) and GIC
/// samples; it also caps one JIT dispatch.
///
/// Every quantum boundary touches cache lines all vCPUs write, so a small quantum makes the
/// vCPUs serialise on them: 64 spent a quarter of a 4-vCPU Alpine boot there. 1024 keeps an
/// interrupt within a few microseconds of guest time. Override with `ROX_SMP_PARALLEL_QUANTUM`.
pub const DEFAULT_PARALLEL_QUANTUM: u32 = 1024;

/// Default cooperative scheduler quantum, in guest instructions per vCPU turn.
///
/// The deterministic cooperative backend runs the scheduled vCPU for at least this many
/// retired instructions and then until its next taken branch (or until it executes
/// `WFI`/`WFE`, or powers off) before the round-robin moves to the next runnable vCPU; devices
/// are polled at turn starts. The schedule is a pure function of the retired stream for every
/// value, so the interpreter and the system JIT retire the same instructions in the same order
/// at any quantum. 1024 lets the system JIT chain between scheduling points while keeping a
/// turn (and the device-poll latency) at a few microseconds of guest time; on the 150M Alpine
/// boot 256 measured slower and 4096 no faster. Override with `ROX_SMP_QUANTUM` or
/// [`Machine::set_cooperative_quantum`]; `ROX_SMP_QUANTUM=1` restores the original
/// instruction-by-instruction round-robin with a device poll every 64 instructions.
pub const DEFAULT_COOPERATIVE_QUANTUM: u64 = 1024;

/// Minimum retired instructions between two device polls (taken at cooperative turn starts).
const POLL_INTERVAL: u64 = 64;

fn cooperative_quantum_from_env() -> u64 {
    std::env::var("ROX_SMP_QUANTUM")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|quantum| *quantum > 0)
        .unwrap_or(DEFAULT_COOPERATIVE_QUANTUM)
}

fn parallel_quantum(wall_clock: bool, wall_default: u32) -> u32 {
    std::env::var("ROX_SMP_PARALLEL_QUANTUM")
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|quantum| *quantum > 0)
        .unwrap_or(if wall_clock {
            wall_default
        } else {
            DEFAULT_PARALLEL_QUANTUM
        })
}

// The host-thread backend moves a `&mut Machine` into a scoped thread pool. `Machine` must stay
// `Send`: every non-atomic field is only reachable while the single machine mutex is held, and
// the shared GIC handle is an `Arc<Mutex<_>>`. Keep this assertion close to the type so a new
// field cannot silently make the experimental mode unsound.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Machine>();
};

/// Where the machine exposes a virtio device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtioBus {
    /// A virtio-mmio transport at the given machine address.
    Mmio(u64),
    /// A virtio-pci function at the given index in the PCIe host bridge.
    Pci(usize),
}

impl VirtioBus {
    /// The virtio-mmio slot at `slot`.
    pub const fn mmio_slot(slot: u32) -> Self {
        VirtioBus::Mmio(memmap::VIRTIO_MMIO_BASE + slot as u64 * memmap::VIRTIO_MMIO_STRIDE)
    }

    /// The GIC INTID whose level follows this transport's interrupt line.
    pub const fn intid(self) -> u32 {
        match self {
            VirtioBus::Mmio(base) => {
                memmap::VIRTIO_INTID_BASE
                    + ((base - memmap::VIRTIO_MMIO_BASE) / memmap::VIRTIO_MMIO_STRIDE) as u32
            }
            VirtioBus::Pci(index) => memmap::PCI_INTX_INTID_BASE + (index % 4) as u32,
        }
    }
}

/// Host-side state for one virtio-input device (keyboard or pointer/tablet).
#[derive(Debug)]
pub(crate) struct VirtioInputSlot {
    /// Pending host events, or None when the slot is detached.
    device: Option<VirtioInput>,
    /// Progress through the event and status queues.
    queue: VirtioInputQueue,
    /// Last sampled transport interrupt-line level.
    line: bool,
    /// Transport carrying the device (virtio-mmio by default, virtio-pci on request).
    bus: VirtioBus,
    /// Countdown to the next asynchronous poll (host events have no guest kick).
    poll_countdown: u32,
}

impl Default for VirtioInputSlot {
    fn default() -> Self {
        Self::new(0)
    }
}

impl VirtioInputSlot {
    /// A detached slot at the default virtio-mmio slot `slot`.
    const fn new(slot: u32) -> Self {
        VirtioInputSlot {
            device: None,
            queue: VirtioInputQueue::new(),
            line: false,
            bus: VirtioBus::mmio_slot(slot),
            poll_countdown: 0,
        }
    }

    /// Whether a device is attached.
    pub(crate) const fn attached(&self) -> bool {
        self.device.is_some()
    }

    /// Counters for the attached device.
    pub(crate) fn stats(&self) -> Option<InputStats> {
        self.device.as_ref().map(VirtioInput::stats)
    }

    /// Whether a host event is waiting for a guest buffer.
    fn has_pending(&self) -> bool {
        self.device
            .as_ref()
            .is_some_and(|device| device.pending() != 0)
    }

    /// Reset queue progress and pending host events, keeping the device attached.
    fn reset(&mut self) {
        if let Some(device) = self.device.as_mut() {
            device.reset();
        }
        self.queue.reset();
        self.line = false;
        self.poll_countdown = 0;
    }

    /// Detach the device and restore the slot's default mmio transport.
    fn detach(&mut self, default_slot: u32) {
        self.device = None;
        self.queue.reset();
        self.line = false;
        self.bus = VirtioBus::mmio_slot(default_slot);
        self.poll_countdown = 0;
    }
}

/// Run `f` on the virtio transport at `bus`, if it exists.
fn with_virtio<R>(
    memory: &SystemMemory,
    bus: VirtioBus,
    f: impl FnOnce(&mut dyn VirtioTransport) -> R,
) -> Option<R> {
    let mut guard = memory.bus();
    match bus {
        VirtioBus::Mmio(base) => guard.device_mut::<VirtioMmio>(base).map(|device| f(device)),
        VirtioBus::Pci(index) => guard
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.virtio_mut(index))
            .map(|device| f(device)),
    }
}

/// Sample the transport interrupt line without holding the bus lock.
fn virtio_irq_level(memory: &SystemMemory, bus: VirtioBus) -> bool {
    with_virtio(memory, bus, |device| device.irq_level()).unwrap_or(false)
}

/// Drain the ITS command queue, if the guest posted work.
///
/// Returns whether commands remain queued. Both executors call this: the cooperative loop
/// gates it on the ITS kick flag, while the host-thread device thread polls it directly so a
/// command-queue write is serviced even when CPU 0 is idle.
pub(super) fn poll_its_now(memory: &SystemMemory) -> bool {
    let ram = memory.ram();
    let mut bus = memory.bus();
    let Some(its) = bus.device_mut::<Its>(memmap::GICITS_BASE) else {
        return false;
    };
    if !its.has_pending_commands() {
        return false;
    }
    its.process_commands(ram);
    its.has_pending_commands()
}

/// Deliver one pending MSI-X message from `bus` to its programmed address.
///
/// The address is the GICv3 ITS translation doorbell and the data is the EventID. The
/// requester ID travels in the high 32 bits, which is how the ITS resolves the DeviceID
/// without a PCIe requester attribute on the MMIO bus.
fn deliver_msi(memory: &SystemMemory, bus: VirtioBus) {
    let message = with_virtio(memory, bus, |device| device.take_msi()).flatten();
    if let Some((address, data, devid)) = message {
        let value = (u64::from(devid) << 32) | u64::from(data);
        let _ = memory.physical_write(address, &value.to_le_bytes());
    }
}

/// Poll the PL011 console: move host input into the RX FIFO and forward its IRQ line.
///
/// This is a free function so the cooperative loop, which owns the machine fields, and the
/// host-thread executor, where only one vCPU thread owns them, run exactly the same code.
pub(super) fn poll_console_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    input: &mut VecDeque<u8>,
    line: &mut bool,
    rx_queued: &mut bool,
) {
    let mut level = false;
    let mut queued = false;
    if !input.is_empty() || *line || *rx_queued {
        let pending = core::mem::take(input);
        let mut deferred = VecDeque::with_capacity(pending.len());
        let mut consumed = 0usize;
        if let Some(uart) = memory.bus().device_mut::<Pl011>(memmap::PL011_BASE) {
            if uart.rx_enabled() {
                for (index, byte) in pending.iter().enumerate() {
                    if !uart.push_rx(*byte) {
                        break;
                    }
                    consumed = index + 1;
                }
            }
            level = uart.irq_level();
            queued = uart.rx_len() != 0;
        }
        for byte in pending.iter().skip(consumed) {
            deferred.push_back(*byte);
        }
        *input = deferred;
        *line = level;
        *rx_queued = queued;
    }
    gic.lock()
        .unwrap()
        .set_irq_level(memmap::PL011_INTID, level);
}

/// Service the virtio-mmio slot-0 queue and forward its IRQ line.
pub(super) fn poll_virtio_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    bus: VirtioBus,
    disk: &mut Option<BlockDisk>,
    block_queue: &mut VirtioBlockQueue,
    virtio_line: &mut bool,
    executed: u64,
) {
    let mut queue = None;
    let mut notified = false;
    with_virtio(memory, bus, |device| {
        notified = device.take_notification();
        if notified && device.is_block() && device.driver_ready() && device.queue_state(0).ready {
            queue = Some(device.queue_state(0));
        }
    });
    let trace = trace_env::device("ROX_VIRTIO_TRACE");
    if let Some(queue) = queue {
        let before = block_queue.processed();
        let completed = block_queue.process(memory, &queue, disk.as_mut());
        if trace {
            eprintln!(
                "VIRTIO step={} queue num={} desc={:#x} avail={:#x} used={:#x} processed={} +{}",
                executed,
                queue.num,
                queue.desc,
                queue.driver,
                queue.device,
                block_queue.processed(),
                block_queue.processed() - before
            );
        }
        if completed {
            with_virtio(memory, bus, |device| device.signal_used_queue(0));
        }
    } else if trace && (notified || executed % 50_000_000 < 64) {
        eprintln!(
            "VIRTIO step={} no pending queue (notified={notified}, processed={})",
            executed,
            block_queue.processed()
        );
    }
    deliver_msi(memory, bus);
    let level = virtio_irq_level(memory, bus);
    *virtio_line = level;
    gic.lock().unwrap().set_irq_level(bus.intid(), level);
}

/// Service the virtio-net RX/TX queues and forward its IRQ line.
///
/// The backend is polled even before the guest has configured its queues, so host replies
/// wait in the backend rather than being lost. Each call is bounded (a small batch of
/// non-blocking socket operations), so the cooperative loop and the host-thread device
/// thread can both call it without stalling a vCPU.
pub(super) fn poll_net_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    bus: VirtioBus,
    network: &mut Option<HostNetwork>,
    net_queue: &mut VirtioNetQueue,
    net_line: &mut bool,
    executed: u64,
) {
    let mut rx_queue = None;
    let mut tx_queue = None;
    with_virtio(memory, bus, |device| {
        if device.is_net() && device.driver_ready() {
            let rx = device.queue_state(0);
            if rx.ready {
                rx_queue = Some(rx);
            }
            let tx = device.queue_state(1);
            if tx.ready {
                tx_queue = Some(tx);
            }
        }
    });
    let trace = trace_env::device("ROX_NET_TRACE");
    if let Some(backend) = network.as_mut() {
        let before = (net_queue.rx_frames, net_queue.tx_frames);
        let completed = net_queue.process(memory, rx_queue.as_ref(), tx_queue.as_ref(), backend);
        if completed {
            // Queue 0 is RX and queue 1 is TX; raise each queue's own MSI-X vector. INTx
            // transports ignore the index and raise their single level interrupt.
            with_virtio(memory, bus, |device| {
                device.signal_used_queue(0);
                device.signal_used_queue(1);
            });
        }
        if trace
            && (completed
                || net_queue.rx_frames != before.0
                || net_queue.tx_frames != before.1
                || executed % 50_000_000 < 64)
        {
            eprintln!(
                "NET step={} rx={} tx={} pending={} stats={:?}",
                executed,
                net_queue.rx_frames,
                net_queue.tx_frames,
                backend.pending_rx(),
                backend.stats()
            );
        }
    }
    deliver_msi(memory, bus);
    let level = virtio_irq_level(memory, bus);
    *net_line = level;
    gic.lock().unwrap().set_irq_level(bus.intid(), level);
}

/// Service the virtio-9p request queue and forward its interrupt line.
///
/// The device only produces responses to driver kicks, so unlike the network backend this
/// poller is cheap when idle: it takes the notification bitmask, processes every available
/// chain and raises INT_USED_RING when at least one response was written.
pub(super) fn poll_9p_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    bus: VirtioBus,
    share: &Option<HostShare>,
    ninep_queue: &mut Virtio9pQueue,
    ninep_line: &mut bool,
    executed: u64,
) {
    let mut queue = None;
    let mut notified = false;
    with_virtio(memory, bus, |device| {
        notified = device.take_notification();
        if notified && device.is_9p() && device.driver_ready() && device.queue_state(0).ready {
            queue = Some(device.queue_state(0));
        }
    });
    let trace = trace_env::device("ROX_9P_TRACE");
    if let Some(queue) = queue {
        let before = ninep_queue.processed();
        let completed = ninep_queue.process(memory, &queue, share.as_ref());
        if trace {
            eprintln!(
                "9P step={} queue num={} desc={:#x} avail={:#x} used={:#x} processed={} +{}",
                executed,
                queue.num,
                queue.desc,
                queue.driver,
                queue.device,
                ninep_queue.processed(),
                ninep_queue.processed() - before
            );
        }
        if completed {
            with_virtio(memory, bus, |device| device.signal_used_queue(0));
        }
    } else if trace && (notified || executed % 50_000_000 < 64) {
        eprintln!(
            "9P step={} no pending queue (notified={notified}, processed={})",
            executed,
            ninep_queue.processed()
        );
    }
    deliver_msi(memory, bus);
    let level = virtio_irq_level(memory, bus);
    *ninep_line = level;
    gic.lock().unwrap().set_irq_level(bus.intid(), level);
}

/// Service the multiport console queues, its host byte stream and its interrupt line.
///
/// The guest kicks a queue for transmit and control traffic; host input has no interrupt,
/// so the caller polls at a bounded cadence (or on every device-thread wakeup) and the
/// device completes receive buffers only when host bytes are actually available.
pub(super) fn poll_virtio_console_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    console: &mut Option<HostConsole>,
    console_queue: &mut VirtioConsoleQueue,
    console_line: &mut bool,
    executed: u64,
) {
    let base = memmap::VIRTIO_MMIO_BASE
        + u64::from(memmap::VIRTIO_CONSOLE_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
    let mut queues = None;
    if let Some(device) = memory.bus().device_mut::<VirtioMmio>(base)
        && device.is_console()
        && device.driver_ready()
    {
        // Queue 0 is the port receive queue, 1 transmit, 2 control receive, 3 control
        // transmit. The transport exposes all four once the driver selected each one.
        queues = Some([
            device.queue_state(0),
            device.queue_state(1),
            device.queue_state(2),
            device.queue_state(3),
        ]);
    }
    let trace = trace_env::device("ROX_CONSOLE_TRACE");
    if let (Some(queues), Some(backend)) = (queues, console.as_mut()) {
        backend.poll_host();
        let completed = console_queue.process(memory, &queues, backend);
        if completed && let Some(device) = memory.bus().device_mut::<VirtioMmio>(base) {
            device.signal_used();
        }
        if trace && (completed || backend.input_pending() != 0) {
            eprintln!(
                "CONSOLE step={executed} completed={completed} pending={} stats={:?}",
                backend.input_pending(),
                console_queue.stats()
            );
        }
    }
    let level = memory
        .bus()
        .with_device::<VirtioMmio, _>(base, VirtioMmio::irq_level)
        .unwrap_or(false);
    *console_line = level;
    gic.lock().unwrap().set_irq_level(
        memmap::VIRTIO_INTID_BASE + memmap::VIRTIO_CONSOLE_SLOT,
        level,
    );
}

/// Service the virtio-rng request queue and forward its interrupt line.
///
/// The device only produces bytes in response to a driver kick, so an idle poll costs one
/// notification drain and one bus lookup.
pub(super) fn poll_rng_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    rng: &mut Option<VirtioRng>,
    rng_queue: &mut VirtioRngQueue,
    rng_line: &mut bool,
    executed: u64,
) {
    let base =
        memmap::VIRTIO_MMIO_BASE + u64::from(memmap::VIRTIO_RNG_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
    let mut queue = None;
    let mut notified = false;
    if let Some(device) = memory.bus().device_mut::<VirtioMmio>(base) {
        notified = device.take_notification();
        if notified && device.is_rng() && device.driver_ready() && device.queue_state(0).ready {
            queue = Some(device.queue_state(0));
        }
    }
    let trace = trace_env::device("ROX_RNG_TRACE");
    if let (Some(queue), Some(entropy)) = (queue, rng.as_mut()) {
        let before = rng_queue.processed();
        let completed = rng_queue.process(memory, &queue, entropy);
        if trace {
            eprintln!(
                "RNG step={} queue num={} processed={} +{} stats={:?}",
                executed,
                queue.num,
                rng_queue.processed(),
                rng_queue.processed() - before,
                rng_queue.stats()
            );
        }
        if completed && let Some(device) = memory.bus().device_mut::<VirtioMmio>(base) {
            device.signal_used();
        }
    } else if trace && notified {
        eprintln!("RNG step={executed} notification without a usable queue");
    }
    let level = memory
        .bus()
        .with_device::<VirtioMmio, _>(base, VirtioMmio::irq_level)
        .unwrap_or(false);
    *rng_line = level;
    gic.lock()
        .unwrap()
        .set_irq_level(memmap::VIRTIO_INTID_BASE + memmap::VIRTIO_RNG_SLOT, level);
}

/// Service the virtio-balloon inflate, deflate and statistics queues.
///
/// A status of zero is a device reset: the host-side page model and queue progress start
/// over, while the transport keeps the host's target in its config space. Inflate/deflate
/// buffers are completed with a zero used length; the statistics queue uses the reverse
/// protocol, completing a held buffer only when a fresh sample is wanted.
pub(super) fn poll_balloon_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    bus: VirtioBus,
    balloon: &mut Option<VirtioBalloon>,
    queue: &mut VirtioBalloonQueue,
    line: &mut bool,
    executed: u64,
) {
    let mut queues = None;
    let mut reset = false;
    with_virtio(memory, bus, |device| {
        let _ = device.take_notifications();
        if !device.is_balloon() {
            return;
        }
        if device.status() == 0 {
            reset = true;
            return;
        }
        if device.driver_ready() {
            queues = Some((
                device.queue_state(0),
                device.queue_state(1),
                device.queue_state(2),
            ));
        }
    });
    if reset {
        if let Some(balloon) = balloon.as_mut() {
            balloon.reset();
        }
        queue.reset();
    } else if let (Some(balloon), Some((inflate, deflate, stats))) = (balloon.as_mut(), queues) {
        let completion = queue.process(
            memory,
            Some(&inflate),
            Some(&deflate),
            Some(&stats),
            balloon,
        );
        let actual = balloon.pages_inflated().min(u64::from(u32::MAX)) as u32;
        with_virtio(memory, bus, |device| device.set_balloon_actual(actual));
        if completion.inflate {
            with_virtio(memory, bus, |device| device.signal_used_queue(0));
        }
        if completion.deflate {
            with_virtio(memory, bus, |device| device.signal_used_queue(1));
        }
        if completion.stats {
            with_virtio(memory, bus, |device| device.signal_used_queue(2));
        }
        if std::env::var_os("ROX_BALLOON_TRACE").is_some()
            && (completion != crate::virtio_balloon::BalloonCompletion::default()
                || executed % 50_000_000 < 64)
        {
            eprintln!(
                "BALLOON step={executed} completion={completion:?} stats={:?}",
                balloon.stats()
            );
        }
    }
    deliver_msi(memory, bus);
    let level = virtio_irq_level(memory, bus);
    *line = level;
    gic.lock().unwrap().set_irq_level(bus.intid(), level);
}

/// Service a virtio-input slot's event and status queues and forward its interrupt line.
///
/// Host events arrive asynchronously (a frontend or a test pushes them), so a slot is polled
/// on the same bounded cadence as the console rather than only on a guest kick. Event buffers
/// that were already posted stay available while nothing is pending; as soon as
/// [VirtioInput::push] queues a frame, the next poll writes it into the guest's buffers and
/// raises the used-ring interrupt. Both transports share this path.
pub(super) fn poll_input_now(
    memory: &SystemMemory,
    gic: &SharedGic,
    slot: &mut VirtioInputSlot,
    executed: u64,
) {
    let mut queues = None;
    with_virtio(memory, slot.bus, |device| {
        let _ = device.take_notifications();
        if device.is_input() && device.driver_ready() {
            let events = device.queue_state(0);
            let status = device.queue_state(1);
            queues = Some((events, status));
        }
    });
    let mut delivered_events = false;
    let mut delivered_status = false;
    if let (Some(input), Some((events, status))) = (slot.device.as_mut(), queues) {
        let completion = slot
            .queue
            .process(memory, Some(&events), Some(&status), input);
        delivered_events = completion.events;
        delivered_status = completion.status;
        if std::env::var_os("ROX_INPUT_TRACE").is_some() && (delivered_events || delivered_status) {
            eprintln!(
                "INPUT step={executed} bus={:?} events={} status={} pending={} stats={:?}",
                slot.bus,
                delivered_events,
                delivered_status,
                input.pending(),
                input.stats()
            );
        }
    }
    if delivered_events {
        with_virtio(memory, slot.bus, |device| device.signal_used_queue(0));
    }
    if delivered_status {
        with_virtio(memory, slot.bus, |device| device.signal_used_queue(1));
    }
    deliver_msi(memory, slot.bus);
    let level = virtio_irq_level(memory, slot.bus);
    slot.line = level;
    gic.lock().unwrap().set_irq_level(slot.bus.intid(), level);
}

/// Turn a memory fault plus the vCPU's last translation fault into a Data/Instruction abort.
pub(super) fn resolve_fault(trap: SystemTrap, fault: Option<MmuFault>) -> SystemTrap {
    let SystemTrap::MemoryFault { pc, error } = trap else {
        return trap;
    };
    if let Some(fault) = fault {
        let esr = fault.esr();
        return if fault.instruction {
            SystemTrap::InstructionAbort {
                pc,
                far: fault.far,
                esr,
            }
        } else {
            SystemTrap::DataAbort {
                pc,
                far: fault.far,
                esr,
            }
        };
    }
    // Physical faults outside a translated walk (MMU off) are reported as data aborts.
    let kind = match error.kind {
        MemErrorKind::Permission => FaultKind::Permission,
        MemErrorKind::Unaligned => FaultKind::Alignment,
        _ => FaultKind::Translation,
    };
    let fault = MmuFault {
        far: error.addr,
        kind,
        level: 3,
        instruction: false,
        write: false,
    };
    SystemTrap::DataAbort {
        pc,
        far: fault.far,
        esr: fault.esr(),
    }
}

impl Machine {
    /// Create a machine with RAM and the default device map.
    pub fn new(config: MachineConfig) -> Result<Self, MachineError> {
        let config = config.with_env_overrides();
        if config.ram_size < memmap::MIN_RAM_SIZE
            || !config.ram_size.is_multiple_of(4096)
            || memmap::RAM_BASE.checked_add(config.ram_size).is_none()
            || usize::try_from(config.ram_size).is_err()
        {
            return Err(MachineError::InvalidRamSize(config.ram_size));
        }
        if config.cpu_count == 0
            || config.cpu_count as usize > MAX_VCPUS
            || config.cpu_id.checked_add(config.cpu_count).is_none()
            || config.cpu_id + config.cpu_count > 0x100
        {
            return Err(MachineError::InvalidCpuCount(config.cpu_count));
        }
        let affinities: Vec<u64> = (0..config.cpu_count)
            .map(|index| u64::from(config.cpu_affinity(index)))
            .collect();
        let mut memory = SystemMemory::new(memmap::RAM_BASE, config.ram_size);
        let gic = std::sync::Arc::new(Mutex::new(Gic::with_cpu_affinities(&affinities)));
        let bus = memory.bus_mut();
        bus.register(
            memmap::PL011_BASE,
            memmap::PL011_SIZE,
            Box::new(Pl011::new_console()),
        )?;
        bus.register(
            memmap::PL031_BASE,
            memmap::PL031_SIZE,
            Box::new(Pl031::new()),
        )?;
        bus.register(
            memmap::GICD_BASE,
            memmap::GICD_SIZE,
            Box::new(GicDistributor::new(gic.clone())),
        )?;
        bus.register(
            memmap::GICR_BASE,
            memmap::GICR_SIZE,
            Box::new(GicRedistributor::with_frames(
                gic.clone(),
                config.cpu_count as usize,
            )),
        )?;
        // The ITS turns PCIe MSI/MSI-X messages into LPIs. It shares the GIC's LPI state and
        // raises its kick flag when the guest posts commands; the run loop drains the queue
        // from its bounded device-poll path.
        let its = Its::new(gic.clone());
        let its_kick = its.kick_flag();
        bus.register(memmap::GICITS_BASE, memmap::GICITS_SIZE, Box::new(its))?;
        // Every slot gets a valid virtio-mmio transport header. Slot 0 becomes a block
        // device once Machine::attach_block_file is called; the other slots report DeviceID 0
        // so a guest enumerating the bus sees "no device" instead of a bad magic value.
        for slot in 0..memmap::VIRTIO_MMIO_COUNT {
            let base = memmap::VIRTIO_MMIO_BASE + u64::from(slot) * memmap::VIRTIO_MMIO_STRIDE;
            bus.register(
                base,
                memmap::VIRTIO_MMIO_STRIDE,
                Box::new(VirtioMmio::none()),
            )?;
        }
        // One PCIe host bridge spans the BAR window and the ECAM window. It starts with no
        // functions; attach_block_file_pci/attach_net_with_pci/attach_9p_pci add them. The
        // virtio-mmio map above remains the default for every device.
        bus.register(
            memmap::PCI_MMIO_BASE,
            memmap::PCI_WINDOW_SIZE,
            Box::new(PciHost::new(
                memmap::PCI_MMIO_BASE,
                memmap::PCI_ECAM_BASE - memmap::PCI_MMIO_BASE,
                memmap::PCI_ECAM_SIZE,
            )),
        )?;
        let cpus: Vec<Vcpu> = affinities
            .iter()
            .enumerate()
            .map(|(index, affinity)| Vcpu {
                cpu: ArmCpu::with_affinity(index as u32, *affinity as u32),
                affinity: *affinity,
                state: if index == 0 {
                    VcpuState::On
                } else {
                    VcpuState::Off
                },
                mem: CpuMemState::new(),
            })
            .collect();
        let power = core::array::from_fn(|index| {
            AtomicU64::new(if index == 0 { POWER_ON } else { POWER_OFF })
        });
        let mut machine = Machine {
            memory: Arc::new(memory),
            monitor: Arc::new(GlobalMonitor::new()),
            power,
            power_entry: core::array::from_fn(|_| AtomicU64::new(0)),
            power_context: core::array::from_fn(|_| AtomicU64::new(0)),
            cpus,
            jit: None,
            threaded_jit: None,
            current: 0,
            scheduler_cursor: 0,
            vcpu_mask: 1,
            quantum: cooperative_quantum_from_env(),
            turn_end: 0,
            turn_yield: false,
            pacer: None,
            wall: None,
            halted: 0,
            last_taken: false,
            next_poll: 0,
            jit_free_chain: false,
            irq_epoch: 0,
            irq_cache: [None; MAX_VCPUS],
            regime_dirty: [true; MAX_VCPUS],
            regime_now: [(MmuConfig::default(), 0); MAX_VCPUS],
            active_cpu: None,
            counter: 0,
            config,
            entry: memmap::RAM_BASE,
            dtb_addr: 0,
            executed: 0,
            irq_trace_count: 0,
            el0_fault_far: None,
            el0_fault_steps: 0,
            no_irq: std::env::var_os("ROX_NO_IRQ").is_some(),
            abort_trace_on: false,
            abort_count: 0,
            el0_abort_count: 0,
            el1_abort_count: 0,
            same_abort_key: None,
            same_abort_repeats: 0,
            abort_ring: [AbortRecord::EMPTY; 16],
            abort_ring_len: 0,
            abort_ring_next: 0,
            pc_hist_on: false,
            pc_hist: BTreeMap::new(),
            pc_hist_samples: 0,
            stall_limit: None,
            console_input: VecDeque::new(),
            console_line: false,
            console_rx_queued: false,
            block_disk: None,
            block_queue: VirtioBlockQueue::default(),
            virtio_line: false,
            block_bus: VirtioBus::mmio_slot(0),
            network: None,
            net_queue: VirtioNetQueue::default(),
            net_line: false,
            net_bus: VirtioBus::mmio_slot(memmap::VIRTIO_NET_SLOT),
            net_poll_countdown: 0,
            share: None,
            ninep_queue: Virtio9pQueue::default(),
            ninep_line: false,
            ninep_bus: VirtioBus::mmio_slot(memmap::VIRTIO_9P_SLOT),
            console: None,
            console_queue: VirtioConsoleQueue::default(),
            console_virtio_line: false,
            console_poll_countdown: 0,
            rng: None,
            rng_queue: VirtioRngQueue::default(),
            rng_line: false,
            input_keyboard: VirtioInputSlot::new(memmap::VIRTIO_INPUT_KEYBOARD_SLOT),
            input_tablet: VirtioInputSlot::new(memmap::VIRTIO_INPUT_TABLET_SLOT),
            balloon: None,
            balloon_queue: VirtioBalloonQueue::new(),
            balloon_line: false,
            balloon_bus: VirtioBus::mmio_slot(memmap::VIRTIO_BALLOON_SLOT),
            gic,
            its_kick,
            fw_cfg_kick: None,
            pci_functions: false,
        };
        machine.enable_system_jit_from_env();
        Ok(machine)
    }

    /// Machine configuration.
    pub const fn config(&self) -> MachineConfig {
        self.config
    }

    /// The vCPU execution backend selected for this machine.
    pub const fn execution(&self) -> SmpExecution {
        self.config.execution
    }

    /// Opt in to the experimental system-mode T1 dispatcher.
    ///
    /// Returns whether the JIT is now active. It is supported for both execution backends
    /// with one to [crate::jit::MAX_JIT_CPUS] vCPUs. Each vCPU owns its translation regime,
    /// block map and T1 state. The cooperative backend shares one code cache; the host-thread
    /// backend gives each vCPU its own execution gate and code-cache shard (weighted 4:2:1:1
    /// toward the boot vCPU), so dispatches do not serialise on a machine-wide lock.
    ///
    /// On the deterministic cooperative backend every vCPU count chains, bounded by the
    /// scheduled vCPU's turn (see [`DEFAULT_COOPERATIVE_QUANTUM`]), and retires exactly the
    /// interpreter's instruction stream. At a cooperative quantum of 1
    /// ([`Machine::set_cooperative_quantum`], set it first) a multi-vCPU machine uses
    /// [crate::jit::JitSchedule::Quantum] instead: one dispatch retires one guest instruction,
    /// exactly like the per-instruction round-robin, while one vCPU keeps free chaining.
    /// `ROX_SYSTEM_JIT_FREE_CHAIN=1` restores unbounded chaining for every
    /// vCPU and is the measurement kill switch. The environment form is `ROX_SYSTEM_JIT=1`;
    /// `ROX_SYSTEM_JIT_CACHE_MB` overrides the 128 MiB code cache.
    pub fn enable_system_jit(&mut self) -> bool {
        let cache_bytes = std::env::var("ROX_SYSTEM_JIT_CACHE_MB")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|mb| *mb >= 1)
            .map_or_else(
                || {
                    if self.config.execution == SmpExecution::HostThreads
                        && self.config.cpu_count > 1
                    {
                        (self.config.cpu_count as usize * (64 << 20)).clamp(
                            crate::jit::DEFAULT_CODE_CACHE,
                            2 * crate::jit::DEFAULT_CODE_CACHE,
                        )
                    } else {
                        crate::jit::default_code_cache(self.config.cpu_count)
                    }
                },
                |mb| mb << 20,
            );
        self.enable_system_jit_with_cache(cache_bytes)
    }

    /// [`Machine::enable_system_jit`] with an explicit code-cache size in bytes.
    pub(crate) fn enable_system_jit_with_cache(&mut self, cache_bytes: usize) -> bool {
        if self.jit.is_some() || self.threaded_jit.is_some() {
            return true;
        }
        if self.config.cpu_count == 0 || self.config.cpu_count > crate::jit::MAX_JIT_CPUS {
            return false;
        }
        let schedule = match self.config.execution {
            SmpExecution::Cooperative
                if self.config.cpu_count > 1
                    && self.quantum == 1
                    && !crate::jit::free_chain_from_env() =>
            {
                crate::jit::JitSchedule::Quantum
            }
            _ => crate::jit::JitSchedule::Chained,
        };
        if self.config.execution == SmpExecution::Cooperative {
            self.jit_free_chain = crate::jit::free_chain_from_env();
            match crate::jit::SystemJit::new(cache_bytes, self.config.cpu_count, schedule) {
                Some(mut jit) => {
                    jit.set_frozen_counter(self.wall.is_some());
                    jit.set_wall_chain(self.wall.is_some());
                    self.jit = Some(jit);
                    true
                }
                None => false,
            }
        } else {
            match crate::jit::ThreadedJit::new(cache_bytes, self.config.cpu_count, schedule) {
                Some(jit) => {
                    jit.set_wall_chain(self.wall.is_some());
                    self.threaded_jit = Some(Arc::new(jit));
                    true
                }
                None => false,
            }
        }
    }

    /// Set the cooperative scheduler quantum (guest instructions per vCPU turn, at least 1).
    ///
    /// See [`DEFAULT_COOPERATIVE_QUANTUM`]. Set it before [`Machine::enable_system_jit`]: a
    /// quantum of 1 selects the JIT's single-step dispatch, any larger one its chained
    /// dispatch bounded by the turn. Either pairing stays exact, only slower.
    pub fn set_cooperative_quantum(&mut self, quantum: u64) {
        self.quantum = quantum.max(1);
    }

    /// The cooperative scheduler quantum.
    pub fn cooperative_quantum(&self) -> u64 {
        self.quantum
    }

    /// Whether the system-mode T1 dispatcher is active.
    pub fn system_jit_enabled(&self) -> bool {
        self.jit.is_some() || self.threaded_jit.is_some()
    }

    /// The cooperative dispatcher, when this machine uses it.
    fn cooperative_jit(&self) -> Option<&crate::jit::SystemJit> {
        self.jit.as_ref()
    }

    /// The sharded host-thread dispatcher, when this machine uses it.
    fn host_thread_jit(&self) -> Option<&crate::jit::ThreadedJit> {
        self.threaded_jit.as_deref()
    }

    /// Counters of the system-mode T1 dispatcher, or `None` when it is off.
    pub fn system_jit_stats(&self) -> Option<SystemJitStats> {
        if let Some(jit) = self.cooperative_jit() {
            return Some(jit.stats());
        }
        self.host_thread_jit().map(|jit| jit.stats())
    }

    /// Per-vCPU counters of the system-mode T1 dispatcher, or `None` when it is off.
    pub fn system_jit_per_cpu_stats(&self) -> Option<Vec<SystemJitStats>> {
        if let Some(jit) = self.cooperative_jit() {
            return Some(jit.per_cpu_stats());
        }
        self.host_thread_jit().map(|jit| jit.per_cpu_stats())
    }

    /// Why the most recent JIT attempt handed control to the interpreter.
    pub fn system_jit_last_fallback(&self) -> Option<JitFallback> {
        if let Some(jit) = self.cooperative_jit() {
            return Some(jit.last_fallback());
        }
        self.host_thread_jit().map(|jit| jit.last_fallback())
    }

    /// The maximum guest instructions one JIT dispatch retires.
    pub fn system_jit_dispatch_limit(&self) -> Option<u64> {
        if let Some(jit) = self.cooperative_jit() {
            return Some(jit.dispatch_limit());
        }
        self.host_thread_jit().map(|jit| jit.dispatch_limit())
    }

    /// The scheduler quantum the system JIT is bound to, or `Some(0)` when it always keeps
    /// chaining.
    pub fn system_jit_scheduler_quantum(&self) -> Option<u64> {
        if let Some(jit) = self.cooperative_jit() {
            return Some(jit.scheduler_quantum());
        }
        self.host_thread_jit().map(|jit| jit.scheduler_quantum())
    }

    /// The host-thread dispatcher's invalidation epoch, or `None` on the cooperative backend.
    ///
    /// The epoch is bumped under every vCPU's execution gate when a TLBI, code-hitting cache
    /// maintenance or self-modifying store drops translated code. It is the observable half of
    /// the stop-the-world contract the sharded dispatcher keeps.
    pub fn system_jit_generation(&self) -> Option<u64> {
        self.host_thread_jit().map(|jit| jit.generation())
    }

    /// Translation refusals by operation, when `ROX_SYSTEM_JIT_REFUSALS` is set.
    pub fn system_jit_refusals(&self) -> Option<Vec<(&'static str, u64)>> {
        if let Some(jit) = self.cooperative_jit() {
            return jit.refusal_counts();
        }
        self.host_thread_jit().and_then(|jit| jit.refusal_counts())
    }

    /// Why the dispatcher handed guest instructions to the interpreter, by reason.
    ///
    /// Each entry counts *executions*, not distinct PCs: a refused instruction that runs a
    /// million times reports a million. The reasons are the translator's own refusal names
    /// (`"system instruction"`, `"load/store exclusive"`, ...), so the histogram says which
    /// template to add next.
    pub fn system_jit_fallback_reasons(&self) -> Option<Vec<(&'static str, u64)>> {
        if let Some(jit) = self.cooperative_jit() {
            return Some(jit.interpreter_fallback_counts());
        }
        self.host_thread_jit()
            .map(|jit| jit.interpreter_fallback_counts())
    }

    /// The unallocated encodings behind the interpreter fallback histogram, by raw word,
    /// when `ROX_SYSTEM_JIT_WORDS` is set.
    ///
    /// The reason histogram collapses every `Op::Unallocated` into one entry. This splits it
    /// by encoding and counts executions, so a boot says which instruction family the
    /// translator should cover next. The list is empty when the variable was not set.
    pub fn system_jit_unallocated_words(&self) -> Option<Vec<(u32, u64)>> {
        if let Some(jit) = self.cooperative_jit() {
            return jit.unallocated_words();
        }
        self.host_thread_jit()
            .and_then(|jit| jit.unallocated_words())
    }

    /// Apply `ROX_SYSTEM_JIT=1` at machine creation.
    fn enable_system_jit_from_env(&mut self) {
        let Some(value) = std::env::var_os("ROX_SYSTEM_JIT") else {
            return;
        };
        let value = value.to_string_lossy();
        if matches!(
            value.trim(),
            "1" | "true" | "TRUE" | "True" | "yes" | "YES" | "Yes"
        ) && !self.enable_system_jit()
        {
            eprintln!(
                "ROX_SYSTEM_JIT: the system JIT needs 1..={} vCPUs; keeping the interpreter",
                crate::jit::MAX_JIT_CPUS
            );
        }
    }

    /// Physical memory.
    pub fn memory(&self) -> &SystemMemory {
        &self.memory
    }

    /// Physical memory, mutably.
    pub fn memory_mut(&mut self) -> &mut SystemMemory {
        Arc::get_mut(&mut self.memory).expect("no vCPU memory view outlives a run")
    }

    /// Read the RAM region mutably (loaders; requires no live vCPU memory view).
    pub(crate) fn ram_mut(&mut self) -> &mut SharedRam {
        self.memory_mut().ram_mut()
    }

    /// The MMIO bus mutably (device registration; requires no live vCPU memory view).
    pub(crate) fn bus_mut(&mut self) -> &mut MmioBus {
        self.memory_mut().bus_mut()
    }

    /// Hide MSI-X on every PCIe function, forcing the legacy INTx path.
    ///
    /// This is the guest-visible fallback a kernel uses when no ITS/MSI domain exists; the
    /// Linux INTx gate calls it before boot, and a guest that simply never enables MSI-X
    /// stays on INTx without any host help.
    pub fn disable_pci_msix(&mut self) {
        if let Some(host) = self.bus_mut().device_mut::<PciHost>(memmap::PCI_MMIO_BASE) {
            host.disable_msix();
        }
    }

    /// ACPI platform description matching this machine's GIC, ITS and PCIe windows.
    ///
    /// The ECAM window is read back from the attached [PciHost] instead of copied from
    /// [memmap], so the MCFG entry describes the bridge the guest can actually reach even
    /// if the machine is built with a different configuration window.
    pub fn acpi_platform(&self) -> crate::acpi::AcpiPlatformConfig {
        let (ecam_base, ecam_size) = self
            .memory
            .bus()
            .with_device::<PciHost, _>(memmap::PCI_MMIO_BASE, |host| {
                (host.ecam_base(), host.ecam_size())
            })
            .unwrap_or((memmap::PCI_ECAM_BASE, memmap::PCI_ECAM_SIZE));
        crate::acpi::AcpiPlatformConfig {
            cpu_ids: self.cpus.iter().map(|vcpu| vcpu.affinity()).collect(),
            ecam_base,
            ecam_size,
            ..crate::acpi::AcpiPlatformConfig::default()
        }
    }

    /// ACPI tables describing this machine's PCIe host bridge and interrupt topology.
    ///
    /// This is the legacy two-address form: the MADT and IORT are assumed to live on the two
    /// pages following the MCFG. New callers should use [Machine::acpi_tables_with] with
    /// explicit [crate::acpi::AcpiTableAddresses]. Direct-kernel boot uses the generated
    /// device tree; a UEFI/ACPI boot path can place these blobs and hand the RSDP to the
    /// firmware.
    pub fn acpi_tables(&self, xsdt_address: u64, mcfg_address: u64) -> crate::acpi::PcieAcpiTables {
        self.acpi_tables_with(crate::acpi::AcpiTableAddresses::legacy(
            xsdt_address,
            mcfg_address,
        ))
    }

    /// ACPI tables for this machine placed at explicit addresses.
    ///
    /// The bytes are always built; the boot-facing gate is [Machine::acpi_tables_if_enabled].
    /// The direct-kernel path keeps using the FDT: Linux on arm64 cannot consume these
    /// tables without EFI firmware, as [crate::acpi] explains.
    pub fn acpi_tables_with(
        &self,
        addresses: crate::acpi::AcpiTableAddresses,
    ) -> crate::acpi::PcieAcpiTables {
        crate::acpi::PcieAcpiTables::with_platform(addresses, self.acpi_platform())
    }

    /// Whether the ACPI description was requested with `ROX_ACPI=1`.
    pub fn acpi_enabled(&self) -> bool {
        crate::acpi::acpi_requested()
    }

    /// The ACPI tables when `ROX_ACPI=1`, and `None` otherwise.
    ///
    /// This is the only opt-in accessor. Even when enabled, the tables cannot boot Linux on
    /// rox without EFI firmware ([crate::acpi] documents the exact failure), so
    /// [Machine::boot_image] warns and keeps using the device tree.
    pub fn acpi_tables_if_enabled(
        &self,
        addresses: crate::acpi::AcpiTableAddresses,
    ) -> Option<crate::acpi::PcieAcpiTables> {
        self.acpi_enabled()
            .then(|| self.acpi_tables_with(addresses))
    }

    /// Tell the operator once that an ACPI boot was requested but the FDT is used.
    ///
    /// This is the only place the request surfaces at boot time. It has to be a warning
    /// rather than a boot path: arm64 Linux needs EFI firmware to discover the RSDP and to
    /// map the tables after `acpi_early_init`, and rox has no EFI (`crate::acpi` documents
    /// the exact kernel functions and the probe transcript).
    fn warn_acpi_boot_unsupported(&self) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !self.acpi_enabled() || WARNED.swap(true, Ordering::Relaxed) {
            return;
        }
        eprintln!(
            "ROX_ACPI: the ACPI tables are generated but cannot boot Linux on this machine: \
             an arm64 Image boot has no EFI firmware, and arm64 Linux maps ACPI tables \
             through acpi_os_ioremap(), which requires an EFI memory map. Booting with the \
             device tree instead; see crates/rox-system/src/acpi.rs."
        );
    }

    /// The machine-wide exclusive monitor.
    pub fn monitor(&self) -> &SharedExclusiveMonitor {
        &self.monitor
    }

    /// The GIC state.
    pub fn gic(&self) -> &SharedGic {
        &self.gic
    }

    /// ITS counters (commands, device/collection mappings and MSI doorbells).
    pub fn its_stats(&self) -> ItsStats {
        self.memory
            .bus()
            .with_device::<Its, _>(memmap::GICITS_BASE, Its::stats)
            .unwrap_or_default()
    }

    /// Drain the ITS command queue if the guest posted work.
    fn poll_its(&mut self) {
        if !self.its_kick.load(Ordering::Relaxed) {
            return;
        }
        if !poll_its_now(&self.memory) {
            self.its_kick.store(false, Ordering::Relaxed);
        }
    }

    /// The boot vCPU (CPU 0), preserving the single-vCPU API.
    pub fn cpu(&self) -> &ArmCpu {
        &self.cpus[0].cpu
    }

    /// The boot vCPU (CPU 0), mutably.
    pub fn cpu_mut(&mut self) -> &mut ArmCpu {
        &mut self.cpus[0].cpu
    }

    /// All vCPU contexts, in affinity order. Entry 0 is the boot CPU.
    pub fn cpus(&self) -> &[Vcpu] {
        &self.cpus
    }

    /// Number of vCPUs.
    pub fn cpu_count(&self) -> usize {
        self.cpus.len()
    }

    /// The vCPU at `index`.
    pub fn cpu_at(&self, index: usize) -> Option<&ArmCpu> {
        self.cpus.get(index).map(Vcpu::cpu)
    }

    /// The vCPU at `index`, mutably.
    pub fn cpu_at_mut(&mut self, index: usize) -> Option<&mut ArmCpu> {
        self.cpus.get_mut(index).map(Vcpu::cpu_mut)
    }

    /// Power state of vCPU `index`.
    pub fn vcpu_state(&self, index: usize) -> Option<VcpuState> {
        self.cpus.get(index).map(Vcpu::state)
    }

    /// MPIDR Aff0 of vCPU `index`.
    pub fn cpu_affinity(&self, index: usize) -> Option<u64> {
        self.cpus.get(index).map(Vcpu::affinity)
    }

    /// Number of vCPUs currently on or coming online.
    pub fn online_cpu_count(&self) -> usize {
        self.cpus
            .iter()
            .filter(|vcpu| vcpu.state != VcpuState::Off)
            .count()
    }

    /// Index of the vCPU that most recently executed.
    pub const fn current_cpu_index(&self) -> usize {
        self.current
    }

    /// The vCPU that most recently executed.
    pub fn current_cpu(&self) -> &ArmCpu {
        &self.cpus[self.current].cpu
    }

    /// The vCPU that most recently executed, mutably.
    pub fn current_cpu_mut(&mut self) -> &mut ArmCpu {
        &mut self.cpus[self.current].cpu
    }

    /// The shared architectural timer counter.
    pub const fn system_counter(&self) -> u64 {
        self.counter
    }

    /// Stage-1 translation epoch (bumped on MMU regime changes/invalidations).
    pub fn translation_epoch(&self) -> u64 {
        self.memory.translation_epoch()
    }

    /// TLB hit and miss counts for vCPU index, if it exists.
    pub fn tlb_stats(&self, index: usize) -> Option<(u64, u64)> {
        self.cpus.get(index).map(|vcpu| vcpu.mem.tlb_stats())
    }

    /// Entries dropped by fine-grained `TLBI` invalidations on vCPU index.
    pub fn tlb_invalidated(&self, index: usize) -> Option<u64> {
        self.cpus.get(index).map(|vcpu| vcpu.mem.tlb_invalidated())
    }

    /// ASID reuses (rollovers) observed by vCPU index.
    pub fn asid_reuses(&self, index: usize) -> Option<u64> {
        self.cpus.get(index).map(|vcpu| vcpu.mem.asid_reuses())
    }

    /// Machine-wide guest `TLBI` counters.
    pub fn tlb_invalidation_stats(&self) -> crate::memory::TlbInvalidationStats {
        self.memory.invalidation_stats()
    }

    /// Loaded entry point (set by the loaders or [`Machine::boot`]).
    pub const fn entry(&self) -> u64 {
        self.entry
    }

    /// Address of the device tree written by [`Machine::build_dtb`], or 0 before it is built.
    pub const fn dtb_addr(&self) -> u64 {
        self.dtb_addr
    }

    /// Instructions retired by the current boot.
    pub const fn executed(&self) -> u64 {
        self.executed
    }

    /// Whether the guest enabled stage-1 translation.
    pub fn mmu_enabled(&self) -> bool {
        self.cpus[0].cpu.sysregs().mmu_enabled()
    }

    /// Typed access to the PL011.
    pub fn uart(&mut self) -> Option<&mut Pl011> {
        self.bus_mut().device_mut::<Pl011>(memmap::PL011_BASE)
    }

    /// Typed access to the PL031.
    pub fn rtc(&mut self) -> Option<&mut Pl031> {
        self.bus_mut().device_mut::<Pl031>(memmap::PL031_BASE)
    }

    /// Console bytes transmitted by the PL011 so far.
    pub fn uart_output(&mut self) -> &[u8] {
        match self.uart() {
            Some(uart) => uart.output(),
            None => &[],
        }
    }

    /// Queue host bytes for the guest's PL011 console input.
    ///
    /// This is the interactive input path for tests and frontends. Bytes are held in a
    /// host-side queue and only moved into the PL011 RX FIFO while the guest has enabled
    /// reception (`CR.UARTEN|CR.RXE`), so input pushed before Linux probes the UART or before
    /// a shell opens the tty is not lost. The FIFO is 16 bytes deep; the machine refills it as
    /// the guest drains it, and a push larger than the FIFO is delivered incrementally.
    ///
    /// Both guest receive styles work:
    ///
    /// - **Polled**: a guest that reads DR without enabling `IMSC.RX` still sees every queued
    ///   byte, because the FIFO is filled independently of interrupts.
    /// - **Interrupt driven**: `RIS.RX`/`MIS.RX` are level-like while the FIFO is non-empty,
    ///   and the machine forwards the line to the GIC as SPI 1 (INTID 33). Linux's PL011
    ///   driver gets its RX/RT interrupt as soon as the GIC redistributor/CPU interface is
    ///   enabled; if the GIC is not ready yet the bytes simply wait in the host queue.
    ///
    /// Returns the number of bytes accepted into the host queue (currently always
    /// `bytes.len()`).
    pub fn push_console_input(&mut self, bytes: &[u8]) -> usize {
        self.console_input.extend(bytes.iter().copied());
        bytes.len()
    }

    /// Number of console input bytes still waiting for FIFO space.
    pub fn console_input_pending(&self) -> usize {
        self.console_input.len()
    }

    /// Discard queued console input (for example between two boots of the same machine).
    pub fn clear_console_input(&mut self) {
        self.console_input.clear();
    }

    /// Attach a host file as the virtio-mmio block device in slot 0.
    ///
    /// The file is opened read/write and its length determines the capacity reported in the
    /// virtio config space (in 512-byte sectors). Call this before `boot`/`boot_image`: the
    /// device tree already describes the slot, but the guest enumerates the device ID at boot.
    /// An empty file yields a present block device with capacity 0, so a mount fails cleanly
    /// instead of hanging. Returns the capacity in sectors.
    pub fn attach_block_file(&mut self, path: impl AsRef<Path>) -> std::io::Result<u64> {
        let disk = BlockDisk::open(path.as_ref(), false)?;
        Ok(self.install_block_disk(disk))
    }

    /// Attach a read-only host file as the virtio-mmio block device in slot 0.
    pub fn attach_block_file_read_only(&mut self, path: impl AsRef<Path>) -> std::io::Result<u64> {
        let disk = BlockDisk::open(path.as_ref(), true)?;
        Ok(self.install_block_disk(disk))
    }

    /// Attach a host file as a virtio-pci block function.
    ///
    /// The device is added to the machine's PCIe host bridge; a guest discovers it through
    /// the normal PCI enumeration and drives it with virtio_pci/virtio_blk. This does not
    /// change the virtio-mmio default: callers that want PCI opt in explicitly.
    pub fn attach_block_file_pci(&mut self, path: impl AsRef<Path>) -> std::io::Result<u64> {
        let disk = BlockDisk::open(path.as_ref(), false)?;
        self.install_block_disk_pci(disk)
    }

    /// Attach a read-only host file as a virtio-pci block function.
    pub fn attach_block_file_pci_read_only(
        &mut self,
        path: impl AsRef<Path>,
    ) -> std::io::Result<u64> {
        let disk = BlockDisk::open(path.as_ref(), true)?;
        self.install_block_disk_pci(disk)
    }

    fn install_block_disk(&mut self, disk: BlockDisk) -> u64 {
        let sectors = disk.capacity_sectors();
        let read_only = disk.read_only();
        self.block_disk = Some(disk);
        self.block_queue.reset();
        self.virtio_line = false;
        self.block_bus = VirtioBus::mmio_slot(0);
        if let Some(device) = self
            .bus_mut()
            .device_mut::<VirtioMmio>(memmap::VIRTIO_MMIO_BASE)
        {
            device.configure_block(sectors, read_only);
        }
        sectors
    }

    fn install_block_disk_pci(&mut self, disk: BlockDisk) -> std::io::Result<u64> {
        let sectors = disk.capacity_sectors();
        let read_only = disk.read_only();
        let index = self
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.add_virtio(VirtioPci::block(sectors, read_only)))
            .ok_or_else(|| std::io::Error::other("PCIe host bridge is full"))?;
        self.block_disk = Some(disk);
        self.block_queue.reset();
        self.virtio_line = false;
        self.block_bus = VirtioBus::Pci(index);
        Ok(sectors)
    }

    /// Detach the block device, leaving a valid no-device transport.
    pub fn detach_block(&mut self) {
        self.detach_pci_bus(self.block_bus);
        self.block_disk = None;
        self.block_queue.reset();
        self.virtio_line = false;
        self.block_bus = VirtioBus::mmio_slot(0);
        if let Some(device) = self
            .bus_mut()
            .device_mut::<VirtioMmio>(memmap::VIRTIO_MMIO_BASE)
        {
            device.remove_device();
        }
    }

    /// Detach a PCI function if the device was exposed over PCI.
    fn detach_pci_bus(&mut self, bus: VirtioBus) {
        if let VirtioBus::Pci(index) = bus
            && let Some(host) = self.bus_mut().device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
        {
            host.remove_virtio(index);
        }
    }

    /// Capacity of the attached block device in 512-byte sectors.
    pub fn block_capacity_sectors(&self) -> Option<u64> {
        self.block_disk.as_ref().map(BlockDisk::capacity_sectors)
    }

    /// Number of block requests completed since the last reset (diagnostics and tests).
    pub const fn block_requests_processed(&self) -> u64 {
        self.block_queue.processed()
    }

    /// The transport carrying the attached block device.
    pub const fn block_transport(&self) -> VirtioBus {
        self.block_bus
    }

    /// Attach a virtio-net device in [`memmap::VIRTIO_NET_SLOT`] with the default MAC.
    ///
    /// The backend binds one non-blocking UDP socket to `127.0.0.1:0`; no host interface,
    /// address or route is touched. Call this before `boot`/`boot_image` so the guest
    /// enumerates the device ID and reads the MAC from the config space. Returns the MAC.
    pub fn attach_net(&mut self) -> std::io::Result<[u8; 6]> {
        let config = NetConfig::default();
        self.attach_net_with(config)?;
        Ok(config.mac)
    }

    /// Attach a virtio-net device with an explicit MAC, gateway and guest address.
    pub fn attach_net_with(&mut self, config: NetConfig) -> std::io::Result<()> {
        let backend = HostNetwork::new(config)?;
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_NET_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.network = Some(backend);
        self.net_queue.reset();
        self.net_line = false;
        self.net_poll_countdown = 0;
        self.net_bus = VirtioBus::Mmio(base);
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.configure_net(config.mac);
        }
        Ok(())
    }

    /// Attach a virtio-pci network function with the default MAC.
    pub fn attach_net_pci(&mut self) -> std::io::Result<[u8; 6]> {
        let config = NetConfig::default();
        self.attach_net_with_pci(config)?;
        Ok(config.mac)
    }

    /// Attach a virtio-pci network function with an explicit MAC, gateway and guest address.
    pub fn attach_net_with_pci(&mut self, config: NetConfig) -> std::io::Result<()> {
        let backend = HostNetwork::new(config)?;
        let index = self
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.add_virtio(VirtioPci::net(config.mac)))
            .ok_or_else(|| std::io::Error::other("PCIe host bridge is full"))?;
        self.network = Some(backend);
        self.net_queue.reset();
        self.net_line = false;
        self.net_poll_countdown = 0;
        self.net_bus = VirtioBus::Pci(index);
        Ok(())
    }

    /// Detach the network device, leaving a valid no-device transport in its slot.
    pub fn detach_net(&mut self) {
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_NET_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.detach_pci_bus(self.net_bus);
        self.network = None;
        self.net_queue.reset();
        self.net_line = false;
        self.net_bus = VirtioBus::Mmio(base);
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.remove_device();
        }
    }

    /// Attach a host directory as the virtio-9p file server in
    /// [`memmap::VIRTIO_9P_SLOT`].
    ///
    /// The directory is canonicalized and every later resolution is confined below it: walk
    /// components that are empty, `.`, `..` or contain a slash are rejected, and symlinks
    /// are only visible through readlink/symlink. The tag is advertised in the virtio config
    /// space and in the device tree. Call this before `boot`/`boot_image`.
    pub fn attach_9p(&mut self, root: impl AsRef<Path>, tag: &str) -> std::io::Result<()> {
        let share = HostShare::new(root, tag)?;
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_9P_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.share = Some(share);
        self.ninep_queue.reset();
        self.ninep_line = false;
        self.ninep_bus = VirtioBus::Mmio(base);
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device
                .configure_9p(tag.as_bytes())
                .expect("HostShare validated the tag");
        }
        Ok(())
    }

    /// Attach a host directory as a virtio-pci 9P file server.
    ///
    /// The mount tag is carried in the PCI device-specific configuration space, exactly as
    /// on virtio-mmio; a guest mounts it with -o trans=virtio after virtio_pci probes.
    pub fn attach_9p_pci(&mut self, root: impl AsRef<Path>, tag: &str) -> std::io::Result<()> {
        let share = HostShare::new(root, tag)?;
        let index = self
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.add_virtio(VirtioPci::ninep(tag.as_bytes())?))
            .ok_or_else(|| std::io::Error::other("PCIe host bridge is full"))?;
        self.share = Some(share);
        self.ninep_queue.reset();
        self.ninep_line = false;
        self.ninep_bus = VirtioBus::Pci(index);
        Ok(())
    }

    /// Detach the 9P share, leaving a valid no-device transport in its slot.
    pub fn detach_9p(&mut self) {
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_9P_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.detach_pci_bus(self.ninep_bus);
        self.share = None;
        self.ninep_queue.reset();
        self.ninep_line = false;
        self.ninep_bus = VirtioBus::Mmio(base);
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.remove_device();
        }
    }

    /// Attach a multiport console in [`memmap::VIRTIO_CONSOLE_SLOT`].
    ///
    /// The backend carries the host byte stream: [HostConsole::stdio] wires the process stdin
    /// and stdout, while an in-memory console is useful for tests and embedding. The guest is
    /// expected to negotiate VIRTIO_CONSOLE_F_MULTIPORT; the control protocol then creates one
    /// console port (hvc0 under Linux). Call this before boot.
    pub fn attach_console(&mut self, console: HostConsole) {
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_CONSOLE_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.console = Some(console);
        self.console_queue.reset();
        self.console_virtio_line = false;
        self.console_poll_countdown = 0;
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.configure_console(rox_devices::VirtioConsoleConfig::new());
        }
    }

    /// Attach a console backed by the process stdin and stdout.
    pub fn attach_console_stdio(&mut self) -> std::io::Result<()> {
        let console = HostConsole::stdio()?;
        self.attach_console(console);
        Ok(())
    }

    /// Detach the console, leaving a valid no-device transport in its slot.
    pub fn detach_console(&mut self) {
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_CONSOLE_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.console = None;
        self.console_queue.reset();
        self.console_virtio_line = false;
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.remove_device();
        }
    }

    /// Whether a multiport console is attached.
    pub const fn console_attached(&self) -> bool {
        self.console.is_some()
    }

    /// Counters for the attached console.
    pub fn console_stats(&self) -> Option<ConsoleStats> {
        self.console.as_ref().map(|_| self.console_queue.stats())
    }

    /// The host-side console backend, when one is attached.
    pub fn console(&self) -> Option<&HostConsole> {
        self.console.as_ref()
    }

    /// The host-side console backend, when one is attached.
    pub fn console_mut(&mut self) -> Option<&mut HostConsole> {
        self.console.as_mut()
    }

    /// Attach a virtio entropy device in [`memmap::VIRTIO_RNG_SLOT`].
    ///
    /// The device has one request queue and no config space: a driver posts writable buffers
    /// and receives pseudo-random bytes. The stream is seeded from the host's /dev/urandom
    /// when it is available. Call this before boot; Linux binds it as /dev/hwrng through
    /// virtio_rng.
    pub fn attach_rng(&mut self) {
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_RNG_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.rng = Some(VirtioRng::new());
        self.rng_queue.reset();
        self.rng_line = false;
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.configure_rng();
        }
    }

    /// Attach a virtio entropy device with a pinned seed (deterministic tests).
    pub fn attach_rng_with_seed(&mut self, seed: u64) {
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_RNG_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.rng = Some(VirtioRng::with_seed(seed));
        self.rng_queue.reset();
        self.rng_line = false;
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.configure_rng();
        }
    }

    /// Detach the entropy device, leaving a valid no-device transport in its slot.
    pub fn detach_rng(&mut self) {
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_RNG_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        self.rng = None;
        self.rng_queue.reset();
        self.rng_line = false;
        if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
            device.remove_device();
        }
    }

    /// Whether an entropy device is attached.
    pub const fn rng_attached(&self) -> bool {
        self.rng.is_some()
    }

    /// Counters for the attached entropy device.
    pub fn rng_stats(&self) -> Option<RngStats> {
        self.rng.as_ref().map(|_| self.rng_queue.stats())
    }

    /// Attach a virtio-balloon device in [`memmap::VIRTIO_BALLOON_SLOT`] with target 0.
    ///
    /// The balloon offers inflate, deflate and statistics queues. Inflated pages are zeroed
    /// in guest RAM and tracked as a free-page count; see [`VirtioBalloon`].
    pub fn attach_balloon(&mut self) {
        let bus = VirtioBus::mmio_slot(memmap::VIRTIO_BALLOON_SLOT);
        self.install_balloon(bus, 0);
    }

    /// Attach a virtio-balloon device whose host target starts at `num_pages` 4 KiB pages.
    ///
    /// A non-zero target makes a Linux driver inflate immediately during probe, which is how
    /// the gated guest exercises the inflate queue and the statistics queue.
    pub fn attach_balloon_with_target(&mut self, num_pages: u32) {
        let bus = VirtioBus::mmio_slot(memmap::VIRTIO_BALLOON_SLOT);
        self.install_balloon(bus, num_pages);
    }

    /// Attach the balloon as a virtio-pci function.
    ///
    /// Returns false when the PCIe host bridge has no free function slot.
    pub fn attach_balloon_pci(&mut self) -> bool {
        self.attach_balloon_pci_with_target(0)
    }

    /// Attach the balloon as a virtio-pci function with the given initial host target.
    pub fn attach_balloon_pci_with_target(&mut self, num_pages: u32) -> bool {
        let Some(index) = self
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.add_virtio(VirtioPci::balloon(num_pages)))
        else {
            return false;
        };
        self.install_balloon(VirtioBus::Pci(index), num_pages);
        true
    }

    fn install_balloon(&mut self, bus: VirtioBus, num_pages: u32) {
        if let VirtioBus::Mmio(base) = bus
            && let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base)
        {
            device.configure_balloon(num_pages);
        }
        self.balloon = Some(VirtioBalloon::new(self.memory.ram().len()));
        self.balloon_queue.reset();
        self.balloon_line = false;
        self.balloon_bus = bus;
        self.gic.lock().unwrap().set_irq_level(bus.intid(), false);
    }

    /// Detach the memory balloon, leaving a valid no-device transport in its slot.
    pub fn detach_balloon(&mut self) {
        let bus = self.balloon_bus;
        self.detach_pci_bus(bus);
        self.balloon = None;
        self.balloon_queue.reset();
        self.balloon_line = false;
        self.balloon_bus = VirtioBus::mmio_slot(memmap::VIRTIO_BALLOON_SLOT);
        self.gic.lock().unwrap().set_irq_level(bus.intid(), false);
        if let VirtioBus::Mmio(base) = bus
            && let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base)
        {
            device.remove_device();
        }
    }

    /// Whether a memory balloon is attached.
    pub const fn balloon_attached(&self) -> bool {
        self.balloon.is_some()
    }

    /// The transport carrying the balloon.
    pub const fn balloon_transport(&self) -> VirtioBus {
        self.balloon_bus
    }

    /// Counters and RAM-derived statistics for the attached balloon.
    pub fn balloon_stats(&self) -> Option<BalloonStats> {
        self.balloon.as_ref().map(VirtioBalloon::stats)
    }

    /// Pages currently held by the balloon.
    pub fn balloon_inflated_pages(&self) -> u64 {
        self.balloon
            .as_ref()
            .map_or(0, VirtioBalloon::pages_inflated)
    }

    /// The host target in pages, if a balloon is attached.
    pub fn balloon_target(&self) -> Option<u32> {
        with_virtio(&self.memory, self.balloon_bus, |device| {
            device.balloon_config().map(|config| config.0)
        })
        .flatten()
    }

    /// The guest-reported inflated page count, if a balloon is attached.
    pub fn balloon_actual(&self) -> Option<u32> {
        with_virtio(&self.memory, self.balloon_bus, |device| {
            device.balloon_config().map(|config| config.1)
        })
        .flatten()
    }

    /// Set the host target and raise a configuration-change interrupt.
    ///
    /// A driver with the balloon bound wakes its update workqueue, inflates or deflates to
    /// the new target, and reports the result through the config-space `actual` field.
    pub fn set_balloon_target(&mut self, num_pages: u32) {
        if self.balloon.is_none() {
            return;
        }
        let bus = self.balloon_bus;
        with_virtio(&self.memory, bus, |device| {
            device.set_balloon_target(num_pages);
            device.signal_config_change();
        });
        deliver_msi(&self.memory, bus);
        let level = virtio_irq_level(&self.memory, bus);
        self.balloon_line = level;
        self.gic.lock().unwrap().set_irq_level(bus.intid(), level);
    }

    /// The input slot for a device kind.
    fn input_slot(&self, kind: VirtioInputKind) -> &VirtioInputSlot {
        match kind {
            VirtioInputKind::Keyboard => &self.input_keyboard,
            VirtioInputKind::Tablet => &self.input_tablet,
        }
    }

    /// The mutable input slot for a device kind.
    fn input_slot_mut(&mut self, kind: VirtioInputKind) -> &mut VirtioInputSlot {
        match kind {
            VirtioInputKind::Keyboard => &mut self.input_keyboard,
            VirtioInputKind::Tablet => &mut self.input_tablet,
        }
    }

    /// Install a host backend in the slot for `config` and attach it to `bus`.
    fn install_input(&mut self, bus: VirtioBus, config: VirtioInputConfig) {
        if let VirtioBus::Mmio(base) = bus
            && let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base)
        {
            device.configure_input(config);
        }
        let kind = config.kind();
        let slot = self.input_slot_mut(kind);
        slot.device = Some(VirtioInput::new());
        slot.queue.reset();
        slot.line = false;
        slot.bus = bus;
        slot.poll_countdown = 0;
        self.gic.lock().unwrap().set_irq_level(bus.intid(), false);
    }

    /// Attach a virtio-input keyboard in [`memmap::VIRTIO_INPUT_KEYBOARD_SLOT`].
    ///
    /// The device exposes EV_KEY and EV_SYN over its event queue; [`Machine::push_key`]
    /// queues a key frame. Linux binds it through `virtio_input`, and its evdev node is a
    /// normal `/dev/input/event*` device. Call this before boot.
    pub fn attach_keyboard(&mut self) {
        let bus = VirtioBus::mmio_slot(memmap::VIRTIO_INPUT_KEYBOARD_SLOT);
        self.install_input(bus, VirtioInputConfig::keyboard());
    }

    /// Attach the virtio-input keyboard as a virtio-pci function (for a PCI-only guest).
    ///
    /// Returns false when the PCIe host bridge has no free function slot.
    pub fn attach_keyboard_pci(&mut self) -> bool {
        let Some(index) = self
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.add_virtio(VirtioPci::input(VirtioInputConfig::keyboard())))
        else {
            return false;
        };
        self.install_input(VirtioBus::Pci(index), VirtioInputConfig::keyboard());
        true
    }

    /// Attach a virtio-input pointer/tablet in [`memmap::VIRTIO_INPUT_TABLET_SLOT`].
    ///
    /// The device exposes EV_KEY (buttons), EV_REL (movement), EV_ABS (absolute position and
    /// pressure) and EV_SYN. [`Machine::push_tablet_key`], [`Machine::push_tablet_rel`] and
    /// [`Machine::push_tablet_abs`] each queue one complete event frame.
    pub fn attach_tablet(&mut self) {
        let bus = VirtioBus::mmio_slot(memmap::VIRTIO_INPUT_TABLET_SLOT);
        self.install_input(bus, VirtioInputConfig::tablet());
    }

    /// Attach the virtio-input tablet as a virtio-pci function.
    ///
    /// Returns false when the PCIe host bridge has no free function slot.
    pub fn attach_tablet_pci(&mut self) -> bool {
        let Some(index) = self
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
            .and_then(|host| host.add_virtio(VirtioPci::input(VirtioInputConfig::tablet())))
        else {
            return false;
        };
        self.install_input(VirtioBus::Pci(index), VirtioInputConfig::tablet());
        true
    }

    /// Detach one input device, leaving a valid no-device transport in its mmio slot.
    fn detach_input(&mut self, kind: VirtioInputKind, default_slot: u32) {
        let bus = self.input_slot(kind).bus;
        self.detach_pci_bus(bus);
        let slot = self.input_slot_mut(kind);
        slot.detach(default_slot);
        self.gic.lock().unwrap().set_irq_level(bus.intid(), false);
        if let VirtioBus::Mmio(base) = bus
            && let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base)
        {
            device.remove_device();
        }
    }

    /// Detach the keyboard, leaving a valid no-device transport in its slot.
    pub fn detach_keyboard(&mut self) {
        self.detach_input(
            VirtioInputKind::Keyboard,
            memmap::VIRTIO_INPUT_KEYBOARD_SLOT,
        );
    }

    /// Detach the pointer/tablet, leaving a valid no-device transport in its slot.
    pub fn detach_tablet(&mut self) {
        self.detach_input(VirtioInputKind::Tablet, memmap::VIRTIO_INPUT_TABLET_SLOT);
    }

    /// Whether a virtio-input keyboard is attached.
    pub const fn keyboard_attached(&self) -> bool {
        self.input_keyboard.attached()
    }

    /// Whether a virtio-input pointer/tablet is attached.
    pub const fn tablet_attached(&self) -> bool {
        self.input_tablet.attached()
    }

    /// The transport carrying the keyboard.
    pub const fn keyboard_transport(&self) -> VirtioBus {
        self.input_keyboard.bus
    }

    /// The transport carrying the pointer/tablet.
    pub const fn tablet_transport(&self) -> VirtioBus {
        self.input_tablet.bus
    }

    /// Counters for the attached keyboard.
    pub fn keyboard_stats(&self) -> Option<InputStats> {
        self.input_keyboard.stats()
    }

    /// Counters for the attached pointer/tablet.
    pub fn tablet_stats(&self) -> Option<InputStats> {
        self.input_tablet.stats()
    }

    /// Queue one raw event on the keyboard (EV_SYN is not appended).
    pub fn push_keyboard_event(&mut self, event: InputEvent) -> bool {
        self.input_keyboard
            .device
            .as_mut()
            .is_some_and(|device| device.push(event))
    }

    /// Queue a keyboard key frame: EV_KEY(`code`,`value`) followed by EV_SYN/SYN_REPORT.
    ///
    /// `code` is a Linux KEY_* code and `value` is 1 (press), 0 (release) or 2 (autorepeat).
    pub fn push_key(&mut self, code: u16, value: i32) -> bool {
        let usb = self.usb_key(code, value);
        self.input_keyboard
            .device
            .as_mut()
            .is_some_and(|device| device.push_key(code, value))
            || usb
    }

    /// Queue one raw event on the pointer/tablet (EV_SYN is not appended).
    pub fn push_tablet_event(&mut self, event: InputEvent) -> bool {
        self.input_tablet
            .device
            .as_mut()
            .is_some_and(|device| device.push(event))
    }

    /// Queue a pointer button frame: EV_KEY(`code`,`value`) plus EV_SYN/SYN_REPORT.
    pub fn push_tablet_key(&mut self, code: u16, value: i32) -> bool {
        let usb = self.usb_tablet(0, code, value);
        self.input_tablet
            .device
            .as_mut()
            .is_some_and(|device| device.push_key(code, value))
            || usb
    }

    /// Queue a relative pointer frame: EV_REL(`code`,`value`) plus EV_SYN/SYN_REPORT.
    pub fn push_tablet_rel(&mut self, code: u16, value: i32) -> bool {
        let usb = self.usb_tablet(1, code, value);
        self.input_tablet
            .device
            .as_mut()
            .is_some_and(|device| device.push_rel(code, value))
            || usb
    }

    /// Queue an absolute tablet frame: EV_ABS(`code`,`value`) plus EV_SYN/SYN_REPORT.
    pub fn push_tablet_abs(&mut self, code: u16, value: i32) -> bool {
        let usb = self.usb_tablet(2, code, value);
        self.input_tablet
            .device
            .as_mut()
            .is_some_and(|device| device.push_abs(code, value))
            || usb
    }

    /// The attached 9P mount tag, if any.
    pub fn ninep_tag(&self) -> Option<&str> {
        self.share.as_ref().map(HostShare::tag)
    }

    /// The canonical host directory backing the attached 9P share.
    pub fn ninep_root(&self) -> Option<&Path> {
        self.share.as_ref().map(HostShare::root)
    }

    /// Counters for the attached 9P backend.
    pub fn ninep_stats(&self) -> Option<NinepStats> {
        self.share.as_ref().map(|_| self.ninep_queue.stats())
    }

    /// The attached network device's MAC address, if any.
    pub fn net_mac(&self) -> Option<[u8; 6]> {
        self.network.as_ref().map(|network| network.config().mac)
    }

    /// Counters for the attached network backend.
    pub fn net_stats(&self) -> Option<NetStats> {
        self.network.as_ref().map(HostNetwork::stats)
    }

    /// Register a host loopback TCP listener bridged to a guest listening port.
    ///
    /// The returned port is the host side and, when `guest_port` is zero, also the guest side.
    pub fn net_listen(&mut self, guest_port: u16) -> std::io::Result<u16> {
        match self.network.as_mut() {
            Some(network) => network.listen(guest_port),
            None => Err(std::io::Error::other("no virtio-net device attached")),
        }
    }

    /// Forward host TCP port `host_port` on 127.0.0.1 to `guest_port` in the guest
    /// (qemu's `hostfwd=tcp::HOST-:GUEST`). Port 0 picks a free host port; the bound host port
    /// is returned.
    pub fn net_forward(&mut self, host_port: u16, guest_port: u16) -> std::io::Result<u16> {
        match self.network.as_mut() {
            Some(network) => network.listen_forward(host_port, guest_port),
            None => Err(std::io::Error::other("no virtio-net device attached")),
        }
    }

    /// Load a flat binary at [`memmap::RAM_BASE`] and make it the entry point.
    pub fn load_raw(&mut self, image: &[u8]) -> Result<u64, LoadError> {
        self.load_raw_at(memmap::RAM_BASE, image)
    }

    /// Load a flat binary at `addr` and make it the entry point.
    pub fn load_raw_at(&mut self, addr: u64, image: &[u8]) -> Result<u64, LoadError> {
        let len = image.len() as u64;
        if addr.checked_add(len).is_none() {
            return Err(LoadError::DoesNotFit { addr, len });
        }
        self.ram_mut().write(addr, image)?;
        self.entry = addr;
        Ok(addr)
    }

    /// Load an AArch64 `ET_EXEC` ELF and return its entry point.
    pub fn load_elf(&mut self, image: &[u8]) -> Result<u64, LoadError> {
        let parsed = elf::parse(image)?;
        for segment in &parsed.segments {
            self.ram_mut().write(segment.addr, segment.data)?;
            if segment.zero_len != 0 {
                let bss_start = segment.addr + segment.data.len() as u64;
                self.ram_mut().zero(bss_start, segment.zero_len)?;
            }
        }
        self.entry = parsed.entry;
        Ok(parsed.entry)
    }

    /// Load an arm64 Linux `Image` and return the entry point.
    ///
    /// The image is copied to `RAM_BASE + text_offset` (modern kernels set `text_offset` to
    /// zero and load at `RAM_BASE`), and its first instruction is the entry point.
    pub fn load_image(&mut self, bytes: &[u8]) -> Result<u64, LoadError> {
        let header = image::parse(bytes)?;
        // QEMU's arm64 boot path loads a PE/EFI Image at RAM_BASE + 2 MiB and enters at that
        // base; raw Images use the header text_offset (modern kernels use 0).
        let offset = if image::is_pe_image(bytes) {
            image::PE_LOAD_OFFSET
        } else {
            header.load_offset()
        };
        let addr = memmap::RAM_BASE
            .checked_add(offset)
            .ok_or(LoadError::DoesNotFit {
                addr: memmap::RAM_BASE,
                len: offset,
            })?;
        let size = usize::try_from(header.image_size).map_err(|_| LoadError::DoesNotFit {
            addr,
            len: header.image_size,
        })?;
        self.ram_mut().write(addr, &bytes[..size])?;
        self.entry = addr;
        Ok(addr)
    }

    /// Build the device tree at `addr`, returning its address.
    pub fn build_dtb_at(
        &mut self,
        addr: u64,
        cmdline: &str,
        initrd: Option<(u64, u64)>,
    ) -> Result<u64, LoadError> {
        let cpu_ids: Vec<u32> = (0..self.config.cpu_count)
            .map(|index| self.config.cpu_affinity(index))
            .collect();
        let blob = fdt::virt_dtb_smp_net_9p(
            memmap::RAM_BASE,
            self.config.ram_size,
            &cpu_ids,
            self.config.cpu_id,
            cmdline,
            initrd,
            self.network.as_ref().map(|network| network.config().mac),
            self.share.as_ref().map(HostShare::tag),
        );
        let blob = self.append_windev_nodes(blob);
        let len = blob.len() as u64;
        let end = addr
            .checked_add(len)
            .ok_or(LoadError::DoesNotFit { addr, len })?;
        if end > memmap::ram_end(self.config.ram_size) {
            return Err(LoadError::DoesNotFit { addr, len });
        }
        self.ram_mut().write(addr, &blob)?;
        self.dtb_addr = addr;
        Ok(addr)
    }

    /// Build the device tree and place it in RAM, returning its address.
    pub fn build_dtb(&mut self) -> Result<u64, LoadError> {
        self.build_dtb_at(
            memmap::dtb_address(self.config.ram_size),
            fdt::DEFAULT_CMDLINE,
            None,
        )
    }

    /// Build the DTB, reset the CPU to EL1 and jump to `entry`.
    ///
    /// On return `pc == entry`, `sp == top of RAM` and `x0 == DTB address`.
    pub fn boot(&mut self, entry: u64) -> Result<u64, LoadError> {
        let info = self.boot_with_dtb(
            entry,
            memmap::dtb_address(self.config.ram_size),
            fdt::DEFAULT_CMDLINE,
            None,
        )?;
        Ok(info.dtb)
    }

    fn boot_with_dtb(
        &mut self,
        entry: u64,
        dtb_addr: u64,
        cmdline: &str,
        initrd: Option<(u64, u64)>,
    ) -> Result<BootInfo, LoadError> {
        let dtb = self.build_dtb_at(dtb_addr, cmdline, initrd)?;
        self.entry = entry;
        self.executed = 0;
        self.memory.set_mmu(MmuConfig::disabled());
        self.memory.clear_fault();
        self.irq_trace_count = 0;
        self.el0_fault_far = None;
        self.el0_fault_steps = 0;
        self.abort_trace_on = std::env::var_os("ROX_ABORT_TRACE").is_some();
        self.abort_count = 0;
        self.el0_abort_count = 0;
        self.el1_abort_count = 0;
        self.same_abort_key = None;
        self.same_abort_repeats = 0;
        self.abort_ring = [AbortRecord::EMPTY; 16];
        self.abort_ring_len = 0;
        self.abort_ring_next = 0;
        self.pc_hist.clear();
        self.pc_hist_samples = 0;
        self.pc_hist_on = std::env::var_os("ROX_PC_HIST").is_some();
        self.stall_limit = std::env::var("ROX_STALL_STEPS")
            .ok()
            .and_then(|value| value.parse().ok());
        self.gic.lock().unwrap().reset();
        self.block_queue.reset();
        self.net_queue.reset();
        self.ninep_queue.reset();
        self.console_queue.reset();
        self.rng_queue.reset();
        self.balloon_queue.reset();
        if let Some(balloon) = self.balloon.as_mut() {
            balloon.reset();
        }
        self.input_keyboard.reset();
        self.input_tablet.reset();
        self.console_line = false;
        self.console_rx_queued = false;
        self.virtio_line = false;
        self.net_line = false;
        self.ninep_line = false;
        self.console_virtio_line = false;
        self.rng_line = false;
        self.balloon_line = false;
        self.net_poll_countdown = 0;
        self.console_poll_countdown = 0;
        if let Some(network) = self.network.as_mut() {
            network.reset();
        }
        for slot in 0..memmap::VIRTIO_MMIO_COUNT {
            let base = memmap::VIRTIO_MMIO_BASE + u64::from(slot) * memmap::VIRTIO_MMIO_STRIDE;
            if let Some(device) = self.bus_mut().device_mut::<VirtioMmio>(base) {
                device.reset();
            }
        }
        if let Some(host) = self.bus_mut().device_mut::<PciHost>(memmap::PCI_MMIO_BASE) {
            host.reset_all();
        }
        if let Some(its) = self.bus_mut().device_mut::<Its>(memmap::GICITS_BASE) {
            its.reset();
        }
        self.its_kick.store(false, Ordering::Relaxed);
        let sp = memmap::ram_end(self.config.ram_size);
        // Reset every vCPU. CPU 0 starts at the kernel entry with x0 = DTB; secondaries stay
        // offline (and therefore unscheduled) until PSCI CPU_ON names them.
        for (index, vcpu) in self.cpus.iter_mut().enumerate() {
            let affinity = vcpu.affinity as u32;
            vcpu.cpu
                .reset(affinity, if index == 0 { entry } else { 0 }, sp);
            vcpu.state = if index == 0 {
                VcpuState::On
            } else {
                VcpuState::Off
            };
            // A boot is a PE reset: drop translations and ASID bookkeeping from a previous
            // boot before the fresh regime is installed.
            vcpu.mem.reset_translation();
            vcpu.mem.set_regime(vcpu.cpu.mmu_config(), vcpu.cpu.el());
            self.power[index].store(
                if index == 0 { POWER_ON } else { POWER_OFF },
                Ordering::Release,
            );
            self.power_entry[index].store(0, Ordering::Relaxed);
            self.power_context[index].store(0, Ordering::Relaxed);
        }
        self.cpus[0].cpu.state_mut().set_xr(0, dtb);
        self.current = 0;
        self.scheduler_cursor = 0;
        self.vcpu_mask = 1;
        self.turn_end = 0;
        self.turn_yield = false;
        self.last_taken = false;
        self.next_poll = 0;
        self.active_cpu = None;
        self.counter = 0;
        self.memory.invalidate_translations();
        Ok(BootInfo { entry, dtb, initrd })
    }

    /// Load and boot an arm64 Linux `Image` from `path`.
    ///
    /// `initrd` is optional raw initramfs bytes; when present they are placed below the DTB
    /// and described in `/chosen` with `linux,initrd-start`/`linux,initrd-end`. An empty
    /// `cmdline` selects [`DEFAULT_IMAGE_CMDLINE`] (earlycon on the PL011 plus ttyAMA0).
    ///
    /// The DTB is placed at [`memmap::image_dtb_address`], which is always at or above
    /// `RAM_BASE + 16 MiB`.
    ///
    /// The boot always uses the device tree. `ROX_ACPI=1` only opts the table bytes in
    /// ([Machine::acpi_tables_if_enabled]); arm64 Linux cannot consume them from a direct
    /// boot without EFI firmware ([crate::acpi] has the transcript), so this method warns
    /// once and continues on the FDT path.
    pub fn boot_image(
        &mut self,
        path: impl AsRef<Path>,
        initrd: Option<&[u8]>,
        cmdline: &str,
    ) -> Result<BootInfo, BootError> {
        let bytes = std::fs::read(path)?;
        self.boot_image_bytes(&bytes, initrd, cmdline)
    }

    /// [`Machine::boot_image`] for an `Image` already in memory (for example one that
    /// [`crate::kernel::prepare_kernel`] decompressed).
    pub fn boot_image_bytes(
        &mut self,
        bytes: &[u8],
        initrd: Option<&[u8]>,
        cmdline: &str,
    ) -> Result<BootInfo, BootError> {
        self.warn_acpi_boot_unsupported();
        let header = image::parse(bytes)?;
        let entry = self.load_image(bytes)?;
        let kernel_end =
            entry
                .checked_add(header.image_size)
                .ok_or(BootError::Load(LoadError::DoesNotFit {
                    addr: entry,
                    len: header.image_size,
                }))?;
        let dtb_addr = memmap::image_dtb_address(self.config.ram_size);
        let cmdline = if cmdline.is_empty() {
            DEFAULT_IMAGE_CMDLINE
        } else {
            cmdline
        };

        let initrd_range = match initrd {
            Some(data) if !data.is_empty() => {
                let len = data.len() as u64;
                let aligned = len.checked_add(PAGE_SIZE - 1).ok_or(BootError::Load(
                    LoadError::DoesNotFit {
                        addr: dtb_addr,
                        len,
                    },
                ))? & !(PAGE_SIZE - 1);
                let start = dtb_addr.checked_sub(aligned).ok_or(BootError::Load(
                    LoadError::DoesNotFit {
                        addr: dtb_addr,
                        len: aligned,
                    },
                ))? & !(PAGE_SIZE - 1);
                let end = start + len;
                if start < memmap::RAM_BASE {
                    return Err(BootError::Load(LoadError::DoesNotFit { addr: start, len }));
                }
                if end > dtb_addr {
                    return Err(BootError::InitrdOverlap {
                        initrd: start,
                        initrd_end: end,
                        other: dtb_addr,
                        other_end: dtb_addr,
                    });
                }
                if start < kernel_end && entry < end {
                    return Err(BootError::InitrdOverlap {
                        initrd: start,
                        initrd_end: end,
                        other: entry,
                        other_end: kernel_end,
                    });
                }
                self.ram_mut().write(start, data)?;
                Some((start, end))
            }
            _ => None,
        };

        self.boot_with_dtb(entry, dtb_addr, cmdline, initrd_range)
            .map_err(BootError::Load)
    }

    /// Move queued host input into the PL011 FIFO and sample its interrupt line.
    fn poll_console(&mut self) {
        poll_console_now(
            &self.memory,
            &self.gic,
            &mut self.console_input,
            &mut self.console_line,
            &mut self.console_rx_queued,
        );
    }

    /// Service a pending virtio-blk notification and sample its interrupt line.
    fn poll_virtio(&mut self) {
        poll_virtio_now(
            &self.memory,
            &self.gic,
            self.block_bus,
            &mut self.block_disk,
            &mut self.block_queue,
            &mut self.virtio_line,
            self.executed,
        );
    }

    /// Service the virtio-net queues and sample its interrupt line.
    fn poll_net(&mut self) {
        poll_net_now(
            &self.memory,
            &self.gic,
            self.net_bus,
            &mut self.network,
            &mut self.net_queue,
            &mut self.net_line,
            self.executed,
        );
    }

    /// Service a pending virtio-9p request and sample its interrupt line.
    fn poll_9p(&mut self) {
        poll_9p_now(
            &self.memory,
            &self.gic,
            self.ninep_bus,
            &self.share,
            &mut self.ninep_queue,
            &mut self.ninep_line,
            self.executed,
        );
    }

    /// Service the multiport console and sample its interrupt line.
    fn poll_virtio_console(&mut self) {
        poll_virtio_console_now(
            &self.memory,
            &self.gic,
            &mut self.console,
            &mut self.console_queue,
            &mut self.console_virtio_line,
            self.executed,
        );
    }

    /// Service a pending virtio-rng request and sample its interrupt line.
    fn poll_rng(&mut self) {
        poll_rng_now(
            &self.memory,
            &self.gic,
            &mut self.rng,
            &mut self.rng_queue,
            &mut self.rng_line,
            self.executed,
        );
    }

    /// Service the virtio-balloon queues and sample its interrupt line.
    fn poll_balloon(&mut self) {
        poll_balloon_now(
            &self.memory,
            &self.gic,
            self.balloon_bus,
            &mut self.balloon,
            &mut self.balloon_queue,
            &mut self.balloon_line,
            self.executed,
        );
    }

    /// Service the virtio-input keyboard queues and sample its interrupt line.
    fn poll_keyboard(&mut self) {
        poll_input_now(
            &self.memory,
            &self.gic,
            &mut self.input_keyboard,
            self.executed,
        );
    }

    /// Service the virtio-input tablet queues and sample its interrupt line.
    fn poll_tablet(&mut self) {
        poll_input_now(
            &self.memory,
            &self.gic,
            &mut self.input_tablet,
            self.executed,
        );
    }

    /// Sample slow devices every few instructions so a 3-billion-step boot does not pay a
    /// bus lookup per retired instruction. Console latency and virtio completion are still
    /// far below anything a guest can observe.
    fn poll_devices(&mut self) {
        // A device poll can assert an interrupt line or change a queued event.
        self.irq_changed();
        self.poll_its();
        if self.pci_functions {
            windev::poll_pci_functions_now(&self.memory, &self.gic);
        }
        if !self.console_input.is_empty() || self.console_line || self.console_rx_queued {
            self.poll_console();
        }
        if self.block_disk.is_some() || self.virtio_line {
            self.poll_virtio();
        }
        // 9P is request-driven: a notification is the only work source. Polling when the
        // device is attached is still cheap (one bus lookup plus a notification drain).
        if self.share.is_some() || self.ninep_line {
            self.poll_9p();
        }
        // Entropy requests are also kick-driven; a notification is the only work source.
        if self.rng.is_some() || self.rng_line {
            self.poll_rng();
        }
        // The balloon is kick-driven for inflate/deflate and host-driven for statistics;
        // polling while attached keeps a held stats buffer from waiting on a notification.
        if self.balloon.is_some() || self.balloon_line {
            self.poll_balloon();
        }
        // A virtio-input slot also has no host-side interrupt: a frontend pushes events
        // asynchronously. A line that is already asserted or a pending host event is serviced
        // on the next poll; an idle attached device is sampled once per 4K guest instructions.
        if self.input_keyboard.attached()
            && (self.input_keyboard.line
                || self.input_keyboard.has_pending()
                || self.input_keyboard.poll_countdown == 0)
        {
            self.input_keyboard.poll_countdown = 63;
            self.poll_keyboard();
        } else if self.input_keyboard.attached() {
            self.input_keyboard.poll_countdown -= 1;
        }
        if self.input_tablet.attached()
            && (self.input_tablet.line
                || self.input_tablet.has_pending()
                || self.input_tablet.poll_countdown == 0)
        {
            self.input_tablet.poll_countdown = 63;
            self.poll_tablet();
        } else if self.input_tablet.attached() {
            self.input_tablet.poll_countdown -= 1;
        }
        // The console receive queue has no host-side interrupt: host input arrives from the
        // reader thread asynchronously. Poll it on the same bounded cadence as the network
        // backend so a long Linux boot pays one bus lookup per 4K guest instructions rather
        // than one per 64. A guest kick stays pending in the transport notification bits.
        if self.console.is_some() {
            if self.console_virtio_line || self.console_poll_countdown == 0 {
                self.console_poll_countdown = 63;
                self.poll_virtio_console();
            } else {
                self.console_poll_countdown -= 1;
            }
        }
        // Host sockets are much more expensive than a bus lookup, so the net backend is
        // sampled once per 64 device polls (every 4096 guest instructions at the default
        // poll cadence). A raised IRQ line or a queue kick is still serviced immediately by
        // the next poll, and the bound keeps a 2B-instruction Alpine boot from paying one
        // syscall per 64 instructions.
        if self.network.is_some() {
            if self.net_line || self.net_poll_countdown == 0 {
                self.net_poll_countdown = 63;
                self.poll_net();
            } else {
                self.net_poll_countdown -= 1;
            }
        }
    }

    /// Drive the architectural counter (`CNTVCT_EL0`, the generic timers) from the host wall
    /// clock at `CNTFRQ` instead of from retired instructions, like qemu without `-icount`.
    ///
    /// Off by default: one tick per retired instruction keeps a run deterministic, but makes
    /// guest timing measure instruction count (a guest benchmark reports the same score at any
    /// emulation speed, and a boot's timeouts expire after a fixed amount of guest work). On,
    /// the counter stands still between syncs every [`WALL_SYNC_INSNS`] retired instructions
    /// (and at every `Machine::run`), where it moves to the wall clock and raises the timers
    /// that are due. Idle pacing still works: a warp (boot idle skipping) moves the clock's
    /// reference forward with it, so guest time never stalls after a jump. Both backends
    /// honour it.
    pub fn set_wall_clock(&mut self, on: bool) {
        self.wall = on.then(|| WallClock::new(self.counter, self.executed));
        if let Some(jit) = self.jit.as_mut() {
            jit.set_frozen_counter(on);
            jit.set_wall_chain(on);
        }
        if let Some(jit) = self.threaded_jit.as_ref() {
            jit.set_wall_chain(on);
        }
    }

    /// Whether the counter follows the wall clock ([`Machine::set_wall_clock`]).
    pub fn wall_clock(&self) -> bool {
        self.wall.is_some()
    }

    /// Move the counter to the wall clock if it is behind ([`Machine::set_wall_clock`]).
    #[cold]
    #[inline(never)]
    fn sync_wall_clock(&mut self) {
        let Some(wall) = self.wall.as_mut() else {
            return;
        };
        wall.next_sync = self.executed.wrapping_add(WALL_SYNC_INSNS);
        let target = wall.target(std::time::Instant::now());
        if target > self.counter {
            self.warp_counter(target);
        }
    }

    /// [`Machine::sync_wall_clock`] when the next sync point has been reached.
    #[inline]
    fn maybe_sync_wall_clock(&mut self) {
        if let Some(wall) = &self.wall
            && self.executed >= wall.next_sync
        {
            self.sync_wall_clock();
        }
    }

    /// Pace an idle guest against the wall clock (for interactive front ends).
    ///
    /// Off by default: the counter then advances with retired instructions only and a run is
    /// deterministic. On, a `WFI`/`WFE` that leaves every online vCPU idle with nothing
    /// pending moves the counter to the wall clock (or to the next timer deadline once the
    /// wall clock passed it) instead of spinning, and otherwise ends [`Machine::run`] early
    /// with [`Machine::idle_until`] set so the caller can sleep. See [`pacer`]. Only the
    /// cooperative backend paces.
    pub fn set_realtime_idle(&mut self, on: bool) {
        self.pacer = on.then(|| pacer::Pacer::new(self.counter));
    }

    /// With [`Machine::set_realtime_idle`] on: jump an idle machine's counter straight to its
    /// next timer deadline instead of sleeping for it (`true`), or follow the wall clock
    /// (`false`, the default). Turning warp off rebases the clock at the current counter.
    pub fn set_idle_warp(&mut self, warp: bool) {
        let counter = self.counter;
        if let Some(pacer) = self.pacer.as_mut() {
            if pacer.warp && !warp {
                pacer.rebase(counter);
            }
            pacer.warp = warp;
        }
    }

    /// After a [`Machine::run`] that ended early because the guest is idle: the wall-clock
    /// instant of its next timer deadline (capped at a few milliseconds). The caller may sleep
    /// until then, or until it has console input for the guest.
    pub fn idle_until(&self) -> Option<std::time::Instant> {
        self.pacer.as_ref().and_then(|pacer| pacer.idle_until)
    }

    fn pacer_begin(&mut self) {
        if let Some(pacer) = self.pacer.as_mut() {
            pacer.stop = false;
            pacer.idle_until = None;
        }
    }

    /// The pacing decision after vCPU `index` retired a `WFI`/`WFE` (see [`pacer`]).
    #[cold]
    fn idle_wait(&mut self, index: usize) {
        let executed = self.executed;
        let window = self.quantum.max(64) * 4 * self.cpus.len() as u64;
        let mask = self.vcpu_mask;
        {
            let Some(pacer) = self.pacer.as_mut() else {
                return;
            };
            pacer.note_wait(index, executed);
            let halted = self.halted;
            let busy = (0..self.cpus.len()).any(|cpu| {
                cpu != index
                    && mask & (1 << cpu) != 0
                    && halted & (1 << cpu) == 0
                    && !pacer.waited_recently(cpu, executed, window)
            });
            if busy {
                // A sibling still works: park this vCPU (only for `WFI`; a `WFE` waits for an
                // event such as a lock release, which raises no interrupt) so the round-robin
                // gives its turns to the vCPUs that have work.
                if self.cpus.len() > 1 && self.waited_on_wfi(index) {
                    self.halted |= 1 << index;
                }
                return;
            }
        }
        self.halted = 0;
        // A request the guest kicked just before waiting completes now, not after a sleep.
        self.poll_devices();
        let mut deadline: Option<u64> = None;
        for cpu in 0..self.cpus.len() {
            if mask & (1 << cpu) == 0 {
                continue;
            }
            if self.pending_irq(cpu) {
                return;
            }
            if let Some(d) = self.cpus[cpu].cpu.sysregs().next_unfired_timer_deadline() {
                deadline = Some(deadline.map_or(d, |x| x.min(d)));
            }
        }
        let counter = self.counter;
        let now = std::time::Instant::now();
        let Some((real, warp)) = self
            .pacer
            .as_ref()
            .map(|pacer| (pacer.real_ticks(now), pacer.warp))
        else {
            return;
        };
        if warp {
            match deadline {
                Some(d) if d <= counter => {}
                Some(d) => self.warp_counter(d),
                // Nothing armed: only an external event can wake the guest.
                None => {
                    if let Some(pacer) = self.pacer.as_mut() {
                        pacer.idle_until = Some(now + pacer::MAX_IDLE_SLEEP);
                        pacer.stop = true;
                    }
                }
            }
            return;
        }
        match deadline {
            // Due already: the timer service raises it.
            Some(d) if d <= counter => return,
            Some(d) if real >= d => {
                self.warp_counter(d);
                return;
            }
            _ => {}
        }
        if real > counter {
            self.warp_counter(real);
        }
        let from = self.counter.max(real);
        let sleep = deadline
            .map_or(pacer::MAX_IDLE_SLEEP, |d| {
                pacer::Pacer::ticks_to_duration(d.saturating_sub(from))
            })
            .min(pacer::MAX_IDLE_SLEEP);
        if let Some(pacer) = self.pacer.as_mut() {
            pacer.idle_until = Some(now + sleep);
            pacer.stop = true;
        }
    }

    /// Whether the instruction vCPU `index` just retired (at `pc - 4`) is a `WFI`.
    fn waited_on_wfi(&self, index: usize) -> bool {
        const WFI: u32 = 0xd503_207f;
        let pc = self.cpus[index].cpu.state().pc.wrapping_sub(4);
        CpuMemory::new(&self.memory, &self.cpus[index].mem)
            .fetch(pc)
            .is_ok_and(|word| word == WFI)
    }

    /// The round-robin mask without the parked vCPUs that must stay parked: a parked vCPU
    /// resumes once an interrupt is pending for it or its timer deadline has passed. When every
    /// online vCPU is parked they all resume; the next `WFI` then finds the machine idle.
    #[cold]
    fn runnable_mask(&mut self, mask: u32) -> u32 {
        let counter = self.counter;
        for cpu in 0..self.cpus.len() {
            if self.halted & (1 << cpu) == 0 {
                continue;
            }
            let due = self.cpus[cpu]
                .cpu
                .sysregs()
                .next_unfired_timer_deadline()
                .is_some_and(|d| d <= counter);
            if due || self.pending_irq(cpu) {
                self.halted &= !(1 << cpu);
            }
        }
        let runnable = mask & !self.halted;
        if runnable == 0 {
            self.halted = 0;
            return mask;
        }
        runnable
    }

    /// Move the shared counter forward to `to` and raise any timer that is now due.
    fn warp_counter(&mut self, to: u64) {
        if to <= self.counter {
            return;
        }
        self.counter = to;
        if let Some(wall) = self.wall.as_mut() {
            // A jump ahead of the wall clock (idle skipping) moves the clock with it, so the
            // counter keeps running from there instead of standing still until the wall
            // clock catches up.
            wall.follow(to, std::time::Instant::now());
        }
        for index in 0..self.cpus.len() {
            let cpu = &mut self.cpus[index].cpu;
            cpu.sysregs_mut().set_cntvct_el0(to);
            if let Some(irq) = cpu.service_timer() {
                self.gic.lock().unwrap().assert_irq_cpu(index, irq);
            }
        }
        self.irq_changed();
    }

    /// Run for at most budget instructions across all online vCPUs.
    ///
    /// This dispatches to the configured execution backend. The default
    /// (SmpExecution::Cooperative) is the deterministic round-robin interpreter loop;
    /// SmpExecution::HostThreads is the opt-in experimental host-thread backend.
    pub fn run(&mut self, budget: u64) -> RunOutcome {
        if self.wall.is_some() && self.config.execution == SmpExecution::Cooperative {
            self.sync_wall_clock();
        }
        match self.config.execution {
            SmpExecution::Cooperative => self.run_cooperative(budget),
            SmpExecution::HostThreads => self.run_host_threads(budget),
        }
    }

    /// Run the deterministic cooperative loop.
    ///
    /// vCPUs are scheduled round-robin one instruction at a time, starting from the boot CPU.
    /// The schedule is deterministic: the same image and config retire the same instruction
    /// stream. Before each step the scheduled CPU's stage-1 regime is published into shared
    /// memory, so an MSR to SCTLR_EL1/TTBR0_EL1/TTBR1_EL1/TCR_EL1/MAIR_EL1 takes effect on the
    /// next fetch for that CPU without disturbing the other vCPU's context. Translation
    /// faults become InstructionAbort/DataAbort traps with synthesised FAR_EL1 and ESR_EL1.
    pub fn run_cooperative(&mut self, budget: u64) -> RunOutcome {
        if self.jit.is_some() {
            return self.run_cooperative_jit(budget);
        }
        self.pacer_begin();
        for _ in 0..budget {
            if self.pacer.as_ref().is_some_and(|pacer| pacer.stop) {
                break;
            }
            let Some(index) = self.schedule_next() else {
                self.dump_pc_hist();
                if self.abort_trace_on {
                    self.dump_abort_ring("ALL-CPUS-OFF");
                }
                return RunOutcome::Exit {
                    reason: ExitReason::AllCpusOff,
                    executed: self.executed,
                };
            };
            if let Some(outcome) = self.step_scheduled(index) {
                return outcome;
            }
        }
        self.dump_pc_hist();
        if self.abort_trace_on {
            self.dump_abort_ring("BUDGET");
        }
        RunOutcome::BudgetExhausted {
            executed: self.executed,
        }
    }

    /// The cooperative loop with the opt-in T1 dispatcher.
    ///
    /// One chained dispatch is executed per iteration: the block at the scheduled vCPU's PC
    /// plus every directly chained successor, capped by the generated retired-instruction limit
    /// at `CHAIN_INSNS`. An interrupt, a device poll and the guest timer are therefore
    /// serviced at most that many instructions late, and the round-robin scheduler still hands
    /// the machine to the next vCPU between dispatches. The chain's exact retired count is
    /// charged to the budget; if the remaining budget is smaller than the first block, the
    /// dispatcher does not run it and the interpreter finishes the tail one instruction at a
    /// time, so `run(budget)` still retires exactly `budget` instructions.
    fn run_cooperative_jit(&mut self, budget: u64) -> RunOutcome {
        let mut remaining = budget;
        // A host-side change (a new mapping, a poked sysreg, a device line) may have happened
        // between two `run` calls, so the memoised interrupt answer and every regime start out
        // stale.
        self.irq_changed();
        self.regime_dirty = [true; MAX_VCPUS];
        // The deterministic schedule bounds every dispatch by the scheduled vCPU's turn (device
        // polls and the round-robin both happen at turn starts). The
        // `ROX_SYSTEM_JIT_FREE_CHAIN` kill switch runs one free chain per turn instead, and so
        // does a one-vCPU machine at the default quantum of 1: that keeps its historical
        // chained schedule, where the timer is exact but a device poll lands at the first
        // dispatch boundary at least 64 instructions after the previous one.
        // A one-vCPU wall-clock machine is not deterministic to begin with, and its only schedule
        // points are device polls, which every dispatch start still takes.
        let free = self.jit_free_chain
            || (self.cpus.len() == 1 && (self.quantum == 1 || self.wall.is_some()))
            || (self.wall.is_some() && self.quantum > 1);
        let turn_bound = !free;
        self.pacer_begin();
        while remaining > 0 {
            if self.pacer.as_ref().is_some_and(|pacer| pacer.stop) {
                break;
            }
            let Some(index) = self.schedule_next() else {
                self.dump_pc_hist();
                if self.abort_trace_on {
                    self.dump_abort_ring("ALL-CPUS-OFF");
                }
                return RunOutcome::Exit {
                    reason: ExitReason::AllCpusOff,
                    executed: self.executed,
                };
            };
            // Publish the scheduled vCPU's current stage-1 regime before the first block. An
            // ERET or an exception entry in the previous interpreter step changed EL (and set
            // `mmu_sync_pending`); the JIT's translation and its memory shim must see the new
            // regime before the next fetch.
            // Publishing a vCPU's regime re-reads its system registers and compares the whole
            // translation configuration, which is pure overhead while only translated
            // instructions run: only an interpreter step or a translated `MSR`/`ISB` can change
            // it, and both mark the vCPU dirty (the interpreter step below, the translated
            // system-register thunk through `mmu_sync_pending`).
            if self.regime_dirty[index] {
                self.regime_dirty[index] = false;
                let regime = self.activate_cpu_regime(index);
                self.regime_now[index] = regime;
            }
            // Interrupts and the EL0-fault watchdog are serviced at block boundaries. When
            // either is pending, hand the step to the interpreter, whose preamble performs the
            // exception entry (or reports the stall) exactly as before. The watchdog is a
            // diagnostic: only route through it when it can report (ROX_ABORT_TRACE) or stop
            // the run (a stall limit). Unconditionally, every user page fault interpreted the
            // kernel's whole fault handler, tens of millions of instructions per second in an
            // Alpine userspace.
            let pending_irq =
                !self.no_irq && !self.cpus[index].cpu.irq_masked() && self.pending_irq(index);
            let watchdog =
                self.el0_fault_far.is_some() && (self.abort_trace_on || self.stall_limit.is_some());
            if pending_irq || watchdog {
                // Inline-TLB stores (any vCPU's) do not bump the page generation the
                // interpreter's fetch cache keys on.
                self.cpus[index].mem.invalidate_fetch_cache();
                let before = self.executed;
                if let Some(outcome) = self.step_scheduled_published(index) {
                    return outcome;
                }
                remaining = remaining.saturating_sub(self.executed - before);
                continue;
            }
            // The PC histogram is an opt-in diagnostic; gating the call here keeps its two
            // field loads out of the per-instruction path.
            if self.pc_hist_on {
                self.sample_pc_hist(index);
            }
            let cold_limit;
            let step = {
                let Vcpu { cpu, mem, .. } = &mut self.cpus[index];
                // Borrow the published regime in place: copying the whole `MmuConfig` into the
                // dispatch is eight words of argument traffic per guest instruction.
                let (mmu, el) = &self.regime_now[index];
                // Stop the chain where the next generic-timer deadline falls: the interpreter
                // asserts the timer interrupt right after the instruction that reaches it and
                // takes it before the next one, so a chain may not run past that count.
                let mut limit = remaining;
                // Nor past the end of this vCPU's cooperative turn, where the interpreter's
                // round-robin hands the machine to the next vCPU. With a quantum of 1 that is
                // exactly one instruction. With a larger quantum the turn ends at the first
                // taken branch at or after `turn_end`: a chain stops short of that count, and
                // from there on one block runs per dispatch (a turn cannot end inside a
                // block, whose inner boundaries all fall through), so the scheduler sees each
                // block exit.
                let mut soft = u64::MAX;
                if turn_bound {
                    if self.quantum == 1 {
                        limit = limit.min(1);
                    } else {
                        soft = self
                            .turn_end
                            .saturating_sub(self.executed)
                            .saturating_sub(1);
                    }
                }
                if let Some(deadline) = cpu.sysregs().next_timer_deadline() {
                    // With a wall clock the counter only moves at syncs, so a deadline does
                    // not translate into an instruction count.
                    if self.wall.is_some() {
                        if cpu.sysregs().timer_newly_due(self.counter) {
                            limit = 1;
                        }
                    } else if deadline > self.counter {
                        limit = limit.min(deadline - self.counter);
                    } else if cpu.sysregs().timer_newly_due(self.counter) {
                        // The deadline passed while a sibling held the machine, so this vCPU's
                        // timer has not been asserted yet: the interpreter asserts it right
                        // after this vCPU's next instruction.
                        limit = 1;
                    }
                }
                cold_limit = limit;
                let Some(jit) = self.jit.as_mut() else {
                    unreachable!("the JIT backend was selected")
                };
                jit.run(
                    index,
                    cpu,
                    mem,
                    &self.memory,
                    &self.gic,
                    self.monitor.as_ref(),
                    limit,
                    mmu,
                    *el,
                    self.counter,
                    soft,
                )
            };
            match step {
                JitStep::Ran { insns, taken } => {
                    // The free-chain kill switch never sees block exits, so any dispatch may
                    // end its turn once the quantum is spent.
                    self.last_taken = taken || !turn_bound;
                    self.finish_jit_insns(index, insns);
                    remaining = remaining.saturating_sub(insns);
                    // A translated `MSR` (or an `ISB`) can change the vCPU's translation
                    // configuration or its interrupt mask, which the interpreter's own step
                    // reports through the same flag. Republish before the next instruction.
                    // The same flag covers a GIC CPU-interface write (`ICC_*`: an SGI to a
                    // sibling, a priority-mask or end-of-interrupt write), which can change
                    // what any vCPU's interrupt query answers.
                    if self.cpus[index].cpu.mmu_sync_pending() {
                        self.regime_dirty[index] = true;
                        self.irq_changed();
                    }
                    // A translated `TLBI`/cache-maintenance instruction recorded the machine
                    // action the interpreter's step applies on retirement. Apply it now, before
                    // the next instruction is translated or fetched.
                    self.apply_jit_machine_actions(index);
                }
                JitStep::Wait { insns } => {
                    // The last retired instruction is a `WFI`/`WFE` the helper executed in
                    // place. The interpreter's Wait trap retires it *without* advancing the
                    // architectural counter, then services the timer and hands the vCPU back to
                    // the scheduler; reproduce exactly that.
                    let prefix = insns.saturating_sub(1);
                    if prefix > 0 {
                        self.finish_jit_insns(index, prefix);
                        remaining = remaining.saturating_sub(prefix);
                    }
                    self.apply_jit_machine_actions(index);
                    self.executed = self.executed.wrapping_add(1);
                    remaining = remaining.saturating_sub(1);
                    self.cpus[index].cpu.clear_wait_pending();
                    self.turn_yield = true;
                    if let Some(irq) = self.cpus[index].cpu.service_timer() {
                        self.gic.lock().unwrap().assert_irq_cpu(index, irq);
                    }
                    self.irq_changed();
                    self.regime_dirty[index] = true;
                    if self.pacer.is_some() {
                        self.idle_wait(index);
                    }
                }
                JitStep::Cold | JitStep::Fallback { retired: 0 } if self.jit.as_ref().is_some_and(|jit| jit.last_fallback() == JitFallback::Cold) => {
                    self.cpus[index].mem.invalidate_fetch_cache();
                    let before = self.executed;
                    if let Some(outcome) = self.step_scheduled_published(index) {
                        return outcome;
                    }
                    let retired = self.executed - before;
                    remaining = remaining.saturating_sub(retired);
                    if retired == 1
                        && let Some(outcome) =
                            self.run_cold_line(index, cold_limit.min(remaining + 1), &mut remaining)
                    {
                        return outcome;
                    }
                }
                JitStep::Cold => unreachable!("JitStep::Cold always sets JitFallback::Cold"),
                JitStep::Fallback { retired } => {
                    if retired > 0 {
                        self.finish_jit_insns(index, retired);
                        remaining = remaining.saturating_sub(retired);
                    }
                    // Capture the fallback PC and word before the interpreter can vector an
                    // exception. A cache-maintenance instruction is handled before it executes:
                    // DC ZVA writes code and must be seen by the code cache *before* the write.
                    let pc = self.cpus[index].cpu.state().pc;
                    // Translated stores through the JIT's inline TLB do not bump the page
                    // generation the fetch cache keys on, so re-read the code page.
                    self.cpus[index].mem.invalidate_fetch_cache();
                    let word = {
                        let view = CpuMemory::new(&self.memory, &self.cpus[index].mem);
                        view.fetch(pc).ok()
                    };
                    if let Some(word) = word {
                        let state = self.cpus[index].cpu.state();
                        let mem_state = &self.cpus[index].mem;
                        if let Some(jit) = self.jit.as_mut() {
                            jit.on_cache_maintenance(word, state, mem_state, &self.memory);
                        }
                    }
                    let cold = self
                        .jit
                        .as_ref()
                        .is_some_and(|jit| jit.last_fallback() == JitFallback::Cold);
                    let before = self.executed;
                    if let Some(outcome) = self.step_scheduled_published(index) {
                        return outcome;
                    }
                    let retired = self.executed - before;
                    remaining = remaining.saturating_sub(retired);
                    if cold
                        && retired == 1
                        && let Some(outcome) =
                            self.run_cold_line(index, cold_limit.min(remaining + 1), &mut remaining)
                    {
                        return outcome;
                    }
                }
                JitStep::Fatal(error) => {
                    let pc = self.cpus[index].cpu.state().pc;
                    eprintln!("system JIT: fatal error at pc={pc:#x}: {error}");
                    return RunOutcome::Trap {
                        trap: SystemTrap::Unimplemented { pc, word: 0 },
                        executed: self.executed,
                    };
                }
            }
        }
        self.dump_pc_hist();
        if self.abort_trace_on {
            self.dump_abort_ring("BUDGET");
        }
        RunOutcome::BudgetExhausted {
            executed: self.executed,
        }
    }

    /// Interpret the rest of the straight-line run a [JitFallback::Cold] dispatch started.
    ///
    /// The JIT hands a not-yet-hot user block head to the interpreter. Returning to the
    /// dispatcher after every instruction of the run would cost a regime publish, an interrupt
    /// query and a dispatch probe per instruction, so the run continues here instead, exactly
    /// as far as a translated block would have gone without a dispatch boundary: up to
    /// `limit` instructions in all (the dispatch's timer/turn/budget bound, one of which the
    /// caller already retired), at most one block's worth, and never past a taken branch (the
    /// cooperative turn rule keys on those), an instruction of the system or exception class
    /// (which may change the regime, the interrupt mask or the code cache, and which the
    /// dispatcher's fallback path handles), a translated block, or the kernel half.
    fn run_cold_line(
        &mut self,
        index: usize,
        limit: u64,
        remaining: &mut u64,
    ) -> Option<RunOutcome> {
        const COLD_LINE_INSNS: u64 = 64;
        let mut done = 1;
        while done < limit.min(COLD_LINE_INSNS) && *remaining > 0 && !self.last_taken {
            let cpu = &self.cpus[index].cpu;
            if cpu.mmu_sync_pending() || cpu.wait_pending() || cpu.el() != 0 {
                break;
            }
            let pc = cpu.state().pc;
            if pc >= 1 << 55
                || self
                    .jit
                    .as_ref()
                    .is_some_and(|jit| jit.has_block(index, pc))
            {
                break;
            }
            let word = {
                let view = CpuMemory::new(&self.memory, &self.cpus[index].mem);
                match view.fetch(pc) {
                    Ok(word) => word,
                    Err(_) => break,
                }
            };
            // 0xd4/0xd5: exception generation and system instructions (MSR/MRS, SYS, TLBI, DC/IC,
            // barriers, hints); 0xd6/0xd7: register branches including ERET.
            if word >> 26 == 0b110101 {
                break;
            }
            let before = self.executed;
            if let Some(outcome) = self.step_scheduled_published(index) {
                return Some(outcome);
            }
            let retired = self.executed - before;
            if retired == 0 {
                break;
            }
            *remaining = remaining.saturating_sub(retired);
            done += retired;
        }
        None
    }

    /// Account for `insns` guest instructions a translated block retired.
    ///
    /// Inlined into the dispatch loop: a one-instruction schedule calls it once per guest
    /// instruction, and the two counter updates plus the timer compare are then cheaper than
    /// the call.
    #[inline]
    fn finish_jit_insns(&mut self, index: usize, insns: u64) {
        self.executed = self.executed.wrapping_add(insns);
        if self.wall.is_some() {
            self.maybe_sync_wall_clock();
        } else {
            self.counter = self.counter.wrapping_add(insns);
        }
        let counter = self.counter;
        // One vCPU lookup for the counter store and the timer compare.
        let cpu = &mut self.cpus[index].cpu;
        cpu.sysregs_mut().set_cntvct_el0(counter);
        if let Some(irq) = cpu.service_timer() {
            self.gic.lock().unwrap().assert_irq_cpu(index, irq);
            self.irq_changed();
        }
    }

    /// Apply the machine actions a translated system instruction recorded on its vCPU.
    ///
    /// The interpreter performs these on retirement: a decoded `TLBI` invalidates the machine's
    /// TLB (and the translated blocks that cover the affected address space), and a
    /// cache-maintenance operation goes through the code-cache model, which drops translations
    /// whose bytes the operation publishes. A translated block cannot reach either structure
    /// itself — it runs inside the dispatcher's borrow — so it records the request on the vCPU
    /// and this runs before the next instruction is translated or fetched.
    fn apply_jit_machine_actions(&mut self, index: usize) {
        if let Some(invalidation) = self.cpus[index].cpu.take_tlb_invalidate() {
            self.memory.apply_invalidation(invalidation);
            if let Some(jit) = self.jit.as_mut() {
                jit.on_tlb_invalidate(invalidation);
            }
        }
        if let Some(word) = self.cpus[index].cpu.take_cache_maintenance() {
            let Vcpu { cpu, mem, .. } = &mut self.cpus[index];
            if let Some(jit) = self.jit.as_mut() {
                jit.on_cache_maintenance(word, cpu.state(), mem, &self.memory);
            }
        }
    }

    /// Execute exactly one scheduled instruction (or exception entry) for vCPU index.
    ///
    /// Returns Some when the whole machine must stop, None when the caller should schedule
    /// the next instruction. The caller selects index (the cooperative loop through
    /// schedule_next, the host-thread backend through its own vCPU).
    fn step_scheduled(&mut self, index: usize) -> Option<RunOutcome> {
        self.step_scheduled_inner(index, true)
    }

    /// [Machine::step_scheduled] for a caller that has just published this vCPU's regime.
    ///
    /// The system JIT loop samples and publishes the scheduled vCPU's stage-1 regime before it
    /// dispatches, and a translated system-register *write* ends its block, so no instruction of
    /// the dispatch that reaches this fallback can have changed the regime after that publish
    /// (the write either comes later in the guest stream, at the next dispatch, or it is this
    /// very instruction and the interpreter step itself publishes). Every interpreter fallback
    /// otherwise pays one system-register read of the whole translation configuration, and a
    /// boot takes that path millions of times.
    fn step_scheduled_published(&mut self, index: usize) -> Option<RunOutcome> {
        self.step_scheduled_inner(index, false)
    }

    fn step_scheduled_inner(&mut self, index: usize, publish_regime: bool) -> Option<RunOutcome> {
        // An interrupt entry, an exception, a branch or an exception return all leave the PC
        // somewhere other than the next instruction; the cooperative turn rule keys on that.
        let pc = self.cpus[index].cpu.state().pc;
        let outcome = self.step_scheduled_body(index, publish_regime);
        self.last_taken = self.cpus[index].cpu.state().pc != pc.wrapping_add(4);
        // A `GITS_CWRITER` write queues ITS commands, and the driver then spins on
        // `GITS_CREADR` until they complete. Device MMIO only ever executes here (the JIT hands
        // every MMIO access to this step), so processing the queue right after the write is
        // deterministic and spares the guest a wait for the next turn-start poll.
        if self.its_kick.load(Ordering::Relaxed) {
            self.poll_its();
            self.irq_changed();
        }
        // Likewise a fw_cfg DMA descriptor write: the firmware spins on its control word.
        self.poll_fw_cfg();
        outcome
    }

    fn step_scheduled_body(&mut self, index: usize, publish_regime: bool) -> Option<RunOutcome> {
        // The interpreter step can write a GIC register, change PSTATE.I or take an exception,
        // so any memoised interrupt answer is stale from here on, and so is the vCPU's
        // published stage-1 regime (an `MSR` may have changed it).
        self.irq_changed();
        self.regime_dirty[index] = true;
        if publish_regime {
            self.activate_cpu(index);
        }
        if self.pc_hist_on {
            self.sample_pc_hist(index);
        }
        // The architectural counter is system-wide: every vCPU observes the same value,
        // while CNTV_CTL/CNTV_CVAL and the timer PPIs remain per CPU.
        let counter = self.counter;
        self.cpus[index].cpu.sysregs_mut().set_cntvct_el0(counter);
        if let Some(far) = self.el0_fault_far {
            self.el0_fault_steps = self.el0_fault_steps.wrapping_add(1);
            // A diagnostic for stalled boots, not an error: Linux can spend millions of
            // instructions in the kernel between a user fault and its retry (a large
            // squashfs read, for example), so it only prints under ROX_ABORT_TRACE.
            if self.abort_trace_on
                && (self.el0_fault_steps == 5_000_000 || self.el0_fault_steps == 50_000_000)
            {
                let cpu = &self.cpus[index].cpu;
                let sr = cpu.sysregs();
                eprintln!(
                    "EL0 STUCK cpu={index} steps={} far={far:#x} pc={:#x} el={} sp={:#x} sp_el1={:#x} esr={:#x} elr={:#x} spsr={:#x} ttbr0={:#x} ttbr1={:#x} tcr={:#x} x0={:#x} x1={:#x} x2={:#x} x30={:#x}",
                    self.el0_fault_steps,
                    cpu.state().pc,
                    cpu.el(),
                    cpu.state().sp,
                    sr.sp_el1(),
                    sr.esr_el1(),
                    sr.elr_el1(),
                    sr.spsr_el1(),
                    sr.ttbr0_el1(),
                    sr.ttbr1_el1(),
                    sr.tcr_el1(),
                    cpu.state().xr(0),
                    cpu.state().xr(1),
                    cpu.state().xr(2),
                    cpu.state().xr(30)
                );
                if self.abort_trace_on {
                    self.dump_abort_ring("EL0-STUCK");
                }
            }
            if let Some(limit) = self.stall_limit
                && self.el0_fault_steps >= limit
            {
                eprintln!(
                    "STALL-LIMIT step={} limit={limit} cpu={index} pc={:#x} far={far:#x}",
                    self.el0_fault_steps,
                    self.cpus[index].cpu.state().pc
                );
                if self.abort_trace_on {
                    self.dump_abort_ring("STALL");
                }
                self.dump_pc_hist();
                return Some(RunOutcome::BudgetExhausted {
                    executed: self.executed,
                });
            }
            if self.cpus[index].cpu.el() == 0
                && self.el0_fault_far == Some(self.cpus[index].cpu.state().pc)
                && std::env::var_os("ROX_PT_DUMP").is_some()
            {
                self.log_l3(index, far);
                self.el0_fault_far = None;
                self.el0_fault_steps = 0;
            }
        }
        if !self.no_irq
            && !self.cpus[index].cpu.irq_masked()
            && self.gic.lock().unwrap().pending_irq_cpu(index).is_some()
        {
            self.enter_irq_exception(index);
        }
        let step = {
            let Vcpu { cpu, mem, .. } = &mut self.cpus[index];
            let mut view = CpuMemory::new(&self.memory, mem);
            let ctx = StepContext {
                memory: &self.memory,
                state: mem,
                monitor: &self.monitor,
                gic: &self.gic,
            };
            cpu.step_system(&mut view, &ctx)
        };
        match step {
            Ok(()) => {
                if let Some(invalidation) = self.cpus[index].cpu.take_tlb_invalidate() {
                    // Apply the decoded TLBI at retirement: whole-TLB forms bump the global
                    // epoch, VA/ASID forms publish a record every vCPU replays before its
                    // next translation. The issuing vCPU applies it on its next access too.
                    self.memory.apply_invalidation(invalidation);
                    if let Some(jit) = self.jit.as_mut() {
                        jit.on_tlb_invalidate(invalidation);
                    }
                }
                // Once userspace executes again the fault was recovered; only a fault
                // whose handler never returns to EL0 should reach the watchdog.
                if self.cpus[index].cpu.el() == 0 && self.el0_fault_far.is_some() {
                    self.el0_fault_far = None;
                    self.el0_fault_steps = 0;
                }
                if self.wall.is_none() {
                    self.counter = self.counter.wrapping_add(1);
                }
                if let Some(irq) = self.cpus[index].cpu.service_timer() {
                    self.gic.lock().unwrap().assert_irq_cpu(index, irq);
                }
                self.executed += 1;
                self.maybe_sync_wall_clock();
            }
            Err(trap) => {
                let trap = self.resolve_memory_fault(index, trap);
                if self.cpus[index].cpu.el() == 0
                    && let SystemTrap::Svc { pc, imm } = trap
                {
                    // SVC from lower EL: vector to the kernel's lower-EL synchronous
                    // entry (ESR EC=0x15). The preferred return address for SVC is the
                    // next instruction, so ELR must be pc+4 (Linux does not advance it).
                    self.enter_sync_exception(
                        index,
                        pc.wrapping_add(4),
                        (0x15 << 26) | (1 << 25) | u32::from(imm),
                    );
                    self.executed += 1;
                    return None;
                }
                if let SystemTrap::DataAbort { pc, far, esr }
                | SystemTrap::InstructionAbort { pc, far, esr } = trap
                {
                    self.enter_abort_exception(index, pc, far, esr);
                    self.executed += 1;
                    return None;
                }
                if let SystemTrap::Breakpoint { pc, imm } = trap {
                    // Linux uses BRK for WARN/BUG. Without a vector table model we would
                    // stop here; enter the kernel's synchronous exception vector instead
                    // so its handler can print the warning and return via ERET.
                    self.enter_sync_exception(index, pc, (0x3C << 26) | u32::from(imm));
                    self.executed += 1;
                    return None;
                }
                if let SystemTrap::Wait { pc } = trap {
                    // WFI/WFE in an idle or spin loop: continue past it. An offline CPU
                    // yields to its sibling through the round-robin scheduler.
                    self.cpus[index].cpu.state_mut().pc = pc.wrapping_add(4);
                    if let Some(irq) = self.cpus[index].cpu.service_timer() {
                        self.gic.lock().unwrap().assert_irq_cpu(index, irq);
                    }
                    self.executed += 1;
                    // A waiting vCPU gives up the rest of its cooperative turn.
                    self.turn_yield = true;
                    if self.pacer.is_some() {
                        self.idle_wait(index);
                    }
                    return None;
                }
                match self.handle_psci(index, trap) {
                    PsciAction::Retire => {
                        self.executed += 1;
                    }
                    PsciAction::CpuOff => {
                        self.executed += 1;
                        return None;
                    }
                    PsciAction::Exit(reason) => {
                        self.executed += 1;
                        return Some(RunOutcome::Exit {
                            reason,
                            executed: self.executed,
                        });
                    }
                    PsciAction::Trap(trap) => {
                        return Some(RunOutcome::Trap {
                            trap,
                            executed: self.executed,
                        });
                    }
                }
            }
        }
        None
    }

    /// Experimental host-thread vCPU backend.
    ///
    /// One host thread is spawned per vCPU plus one dedicated device thread. Each vCPU thread
    /// owns its scheduling, its architectural state and its stage-1 TLB; guest RAM is page
    /// locked, the MMIO bus and GIC have their own mutexes, and the exclusive monitor is
    /// sharded. There is no machine-wide lock, so vCPUs genuinely execute concurrently. The
    /// device thread owns the host-side console input and virtio-blk queue and is woken by
    /// guest MMIO writes through [`crate::memory::DeviceWakeup`], so it stays live even if CPU 0 powers off.
    ///
    /// A vCPU that is powered off parks its thread; PSCI CPU_ON is committed by the target
    /// thread when it next observes VcpuState::OnPending. The cooperative backend remains the
    /// default because this one is not deterministic.
    pub fn run_host_threads(&mut self, budget: u64) -> RunOutcome {
        parallel::run(self, budget)
    }

    /// Invalidate the cached interrupt-pending answer.
    ///
    /// Every path that can change what the interrupt controller reports calls this: a device
    /// poll, an interpreter step (which is where a guest GIC write, a mask change and a
    /// synchronous exception all happen) and the timer assert after a translated instruction.
    fn irq_changed(&mut self) {
        self.irq_epoch = self.irq_epoch.wrapping_add(1);
    }

    /// Whether vCPU `index` has a deliverable pending interrupt.
    ///
    /// Asking the interrupt controller takes its mutex, which costs more than everything else
    /// the scheduler does per guest instruction, so the answer is memoised against
    /// [`Machine::irq_epoch`]. In steady state (only translated instructions retiring) nothing
    /// can have changed the controller, so this is one field compare; a device poll, an
    /// interpreter step or a timer assert bumps the epoch and forces a real query.
    fn pending_irq(&mut self, index: usize) -> bool {
        if let Some((epoch, pending)) = self.irq_cache[index]
            && epoch == self.irq_epoch
        {
            return pending;
        }
        let pending = self.gic.lock().unwrap().pending_irq_cpu(index).is_some();
        self.irq_cache[index] = Some((self.irq_epoch, pending));
        pending
    }

    /// Pick the next runnable vCPU round-robin. A pending CPU_ON is committed here, on the
    /// boundary between two guest instructions, so the secondary sees exactly the PC/context
    /// PSCI handed it.
    fn schedule_next(&mut self) -> Option<usize> {
        // The eligible mask holds every vCPU the round-robin may pick. Computing the next
        // candidate in cyclic order is one masked rotate plus one `trailing_zeros`, so a
        // machine whose secondaries are still powered off no longer walks them on every
        // guest instruction. The walk and this rotation produce the same order: it starts at
        // the cursor (inclusive) and wraps.
        let mask = self.vcpu_mask;
        if mask == 0 {
            return None;
        }
        // The current vCPU keeps the machine until it yields (`WFI`/`WFE`), leaves the runnable
        // set, or has retired its quantum. A quantum of 1 makes every turn exactly one
        // instruction long, which is the original per-instruction round-robin. A larger quantum
        // ends the turn at the first taken branch (or exception entry/return) at or after the
        // quantum: the system JIT can then honour every turn end at a translated block's exit
        // instead of interpreting the rest of a block that straddles the count.
        let current = self.current;
        if !self.turn_yield
            && mask & (1 << current) != 0
            && (self.executed < self.turn_end || (self.quantum > 1 && !self.last_taken))
        {
            return Some(current);
        }
        self.turn_yield = false;
        let quantum = if self.wall.is_some() && self.quantum > 1 {
            self.quantum.max(crate::jit::WALL_CHAIN_INSNS)
        } else {
            self.quantum
        };
        self.turn_end = self.executed.wrapping_add(quantum);
        // Devices are sampled at turn starts, at most once per [`POLL_INTERVAL`] retired
        // instructions. Turn starts are the scheduling points every backend sees at the same
        // retired count, so a JIT dispatch can never straddle a poll the interpreter takes in
        // the middle of it (a poll can raise an interrupt or advance a device register a later
        // MMIO read observes). A quantum of 1 makes this the original every-64-instructions
        // cadence.
        if self.executed >= self.next_poll {
            self.poll_devices();
            self.next_poll = self.executed.wrapping_add(POLL_INTERVAL);
        }
        let mask = if self.halted & mask != 0 {
            self.runnable_mask(mask)
        } else {
            mask
        };
        let count = self.cpus.len();
        let start = self.scheduler_cursor;
        let width_mask = if count >= 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };
        let rotated = if start == 0 {
            mask
        } else {
            ((mask >> start) | (mask << (count - start))) & width_mask
        };
        // `rotated` is indexed by rank in the cyclic scan, so a bit at rank `r` names the vCPU
        // at `(start + r) % count`.
        let rank = rotated.trailing_zeros() as usize;
        let index = start + rank;
        let index = if index >= count { index - count } else { index };
        let next = if index + 1 == count { 0 } else { index + 1 };
        self.scheduler_cursor = next;
        self.current = index;
        if self.cpus[index].state == VcpuState::OnPending {
            self.cpus[index].state = VcpuState::On;
            self.active_cpu = None;
            if std::env::var_os("ROX_ONLINE_TRACE").is_some() {
                eprintln!("cpu {index} online at executed={}", self.executed);
            }
        }
        Some(index)
    }

    /// Publish the scheduled vCPU's stage-1 regime into shared memory.
    ///
    /// The shared page tables are the coherence point: both vCPUs read the same RAM, so a
    /// mapping/descriptor written by one CPU is visible to the other. There is no translation
    /// cache to flush; the epoch bump records the invalidation boundary for a future TLB.
    fn activate_cpu(&mut self, index: usize) {
        let _ = self.activate_cpu_regime(index);
    }

    /// [Machine::activate_cpu], also returning the regime it published.
    ///
    /// The scheduler needs the pair anyway, and handing it to the JIT dispatcher lets that
    /// side compare it with the regime its translations were compiled under without reading
    /// the system registers a second time.
    fn activate_cpu_regime(&mut self, index: usize) -> (MmuConfig, u8) {
        let cpu = &self.cpus[index].cpu;
        let config = cpu.mmu_config();
        let el = cpu.el();
        let pending = cpu.mmu_sync_pending();
        let changed = self.cpus[index].mem.set_regime(config, el);
        if changed || pending {
            // Publish the scheduled vCPU's regime for machine-level reads. The vCPU's own
            // view already carries the new regime, so a sibling's translation state is
            // untouched. Per-vCPU TLB invalidation happens in CpuMemState::set_regime;
            // no global epoch bump is needed for a regime switch (entries are tagged by
            // TTBR/ASID and walk-affecting registers clear the local cache).
            self.memory.set_mmu(config);
            self.memory.set_el(el);
            self.active_cpu = Some(index);
            self.cpus[index].cpu.clear_mmu_sync_pending();
        }
        (config, el)
    }

    /// Apply the boot CPU's current translation registers to memory.
    ///
    /// Changes are picked up after an `ISB`; [`Machine::run`] publishes the scheduled CPU's
    /// regime before each instruction. A host/test that pokes system registers directly can
    /// call this explicitly.
    pub fn sync_mmu(&mut self) {
        self.sync_cpu_mmu(0);
    }

    /// Apply vCPU `index`'s translation registers to memory.
    ///
    /// This is the explicit host/test API: it keeps the conservative whole-machine
    /// invalidation, because the caller may have poked the system registers *and* rewritten
    /// page tables by hand. Guest interrupt entry uses [`Self::publish_cpu_regime`]
    /// instead, which only touches the interrupted vCPU.
    pub fn sync_cpu_mmu(&mut self, index: usize) {
        if self.publish_cpu_regime(index) {
            self.memory.invalidate_translations();
        }
    }

    /// Install vCPU `index`'s current translation registers in its own view and in the
    /// published machine regime.
    ///
    /// The vCPU's [`crate::memory::CpuMemState::set_regime`] already drops its own entries
    /// when the walk-affecting registers or the exception level change, and entries are
    /// tagged by the full TTBR, so no other vCPU needs to be disturbed. An interrupt entry
    /// from EL0 to EL1 must publish the new EL before the vector fetch; doing that with a
    /// global epoch bump would flush every sibling's TLB on every timer interrupt, which is
    /// exactly the cross-vCPU interference the per-vCPU TLB exists to avoid.
    fn publish_cpu_regime(&mut self, index: usize) -> bool {
        let Some(vcpu) = self.cpus.get(index) else {
            return false;
        };
        let config = vcpu.cpu.mmu_config();
        let el = vcpu.cpu.el();
        let vcpu = &mut self.cpus[index];
        vcpu.mem.set_regime(config, el);
        vcpu.cpu.clear_mmu_sync_pending();
        self.memory.set_mmu(config);
        self.memory.set_el(el);
        self.active_cpu = Some(index);
        true
    }

    fn enter_irq_exception(&mut self, index: usize) {
        let irq_trace = trace_env::irq();
        let lines = if irq_trace {
            self.uart_output().iter().filter(|&&b| b == b'\n').count()
        } else {
            0
        };
        let cpu = &self.cpus[index].cpu;
        let lower_el = cpu.el() == 0;
        if lower_el && trace_env::el0() {
            eprintln!("EL0 irq cpu={index} elr={:#x}", cpu.state().pc);
        }
        if irq_trace {
            self.irq_trace_count = self.irq_trace_count.wrapping_add(1);
            let sr = cpu.sysregs();
            eprintln!(
                "IRQ#{} cpu={index} pc={:#x} ttbr1={:#x} daif={:#x} pstate={:#x} cntvct={:#x} vctl={:#x} vcval={:#x} pctl={:#x} pcval={:#x} frq={:#x} lines={}",
                self.irq_trace_count,
                cpu.state().pc,
                sr.ttbr1_el1(),
                sr.daif(),
                cpu.pstate(),
                sr.cntvct_el0(),
                sr.cntv_ctl_el0(),
                sr.cntv_cval_el0(),
                sr.cntp_ctl_el0(),
                sr.cntp_cval_el0(),
                sr.cntfrq_el0(),
                lines
            );
        }
        let spsr = cpu.pstate() as u64;
        let elr = cpu.state().pc;
        let vbar = cpu.sysregs().vbar_el1();
        let cpu = &mut self.cpus[index].cpu;
        if lower_el {
            let sp0 = cpu.state().sp;
            let sp1 = cpu.sysregs().sp_el1();
            cpu.sysregs_mut().write(crate::sysreg::SP_EL0, sp0);
            cpu.state_mut().sp = sp1;
            cpu.set_el(1);
            cpu.sysregs_mut().write(rox_a64::SysReg::SPSEL, 1);
        }
        let sysregs = cpu.sysregs_mut();
        sysregs.write(SPSR_EL1, spsr);
        sysregs.write(ELR_EL1, elr);
        sysregs.write(rox_a64::SysReg::DAIF, 0x3c0);
        cpu.state_mut().pc = vbar.wrapping_add(if lower_el { 0x480 } else { 0x280 });
        // The IRQ is injected between steps, so the machine must publish the new EL before the
        // next fetch: the vector lives at EL1 and its PTE is UXN (not EL0-executable). Waiting
        // for the next loop iteration's ISB sync would fetch the vector with EL0 permissions
        // and report a bogus same-EL instruction abort. Only this vCPU's view changes, so no
        // machine-wide invalidation is needed.
        self.publish_cpu_regime(index);
    }

    fn log_l3(&self, index: usize, far: u64) {
        let mask = 0x0000_ffff_ffff_f000u64;
        let sr = self.cpus[index].cpu.sysregs();
        let mut table = sr.ttbr0_el1() & mask;
        let mut shift = 39u32;
        eprintln!("PT retry far={far:#x} ttbr0={:#x}", sr.ttbr0_el1());
        for level in 0..4 {
            let index = (far >> shift) & 0x1ff;
            let mut bytes = [0u8; 8];
            let Ok(()) = self.memory.ram().read(table + index * 8, &mut bytes) else {
                break;
            };
            let desc = u64::from_le_bytes(bytes);
            eprintln!(
                "PT retry L{level} table={table:#x} index={index} desc={desc:#x} type={}",
                desc & 3
            );
            if desc & 3 != 3 {
                break;
            }
            table = desc & mask;
            shift = shift.saturating_sub(9);
        }
    }

    /// Record one synchronous abort entry with enough context to reconstruct the fault.
    fn record_abort(&mut self, cpu_index: usize, lower: bool, pc: u64, far: u64, esr: u32) {
        let index = self.abort_count;
        self.abort_count = index.wrapping_add(1);
        let cpu = &self.cpus[cpu_index].cpu;
        let sr = cpu.sysregs();
        let want_detail = self.abort_trace_on || index < 64;
        let word = if want_detail {
            // Best-effort fetch of the faulting instruction. This walk is side-effect free
            // apart from the architectural AF update; discard any fault it records.
            let word = self.memory.fetch(pc).ok();
            self.memory.clear_fault();
            word
        } else {
            None
        };
        let record = AbortRecord {
            index,
            step: self.executed,
            cpu: cpu_index as u32,
            lower,
            pc,
            far,
            esr,
            el: cpu.el(),
            sp: cpu.state().sp,
            sp_el0: sr.sp_el0(),
            sp_el1: sr.sp_el1(),
            ttbr0: sr.ttbr0_el1(),
            ttbr1: sr.ttbr1_el1(),
            tcr: sr.tcr_el1(),
            word,
            x0: cpu.state().xr(0),
            x8: cpu.state().xr(8),
            x30: cpu.state().xr(30),
        };
        self.abort_ring[self.abort_ring_next] = record;
        self.abort_ring_next = (self.abort_ring_next + 1) % self.abort_ring.len();
        if self.abort_ring_len < self.abort_ring.len() {
            self.abort_ring_len += 1;
        }
        if lower {
            self.el0_abort_count += 1;
        } else {
            self.el1_abort_count += 1;
        }
        if !lower {
            let key = (pc, far, esr);
            if self.same_abort_key == Some(key) {
                self.same_abort_repeats += 1;
                let repeats = self.same_abort_repeats;
                if self.abort_trace_on && (repeats <= 8 || repeats.is_power_of_two()) {
                    eprintln!(
                        "ABORT-REPEAT idx={index} cpu={cpu_index} repeats={repeats} pc={pc:#x} far={far:#x} esr={esr:#010x}"
                    );
                }
            } else {
                self.same_abort_key = Some(key);
                self.same_abort_repeats = 1;
            }
        }
        if self.abort_trace_on && (index < 200 || index.is_multiple_of(100_000)) {
            eprintln!(
                "ABORT#{index} step={} cpu={cpu_index} lower={lower} pc={pc:#x} far={far:#x} esr={esr:#010x} ec={:#x} fsc={:#x} wnr={} el={} sp={:#x} sp_el0={:#x} sp_el1={:#x} ttbr0={:#x} ttbr1={:#x} tcr={:#x} vbar={:#x} word={word:?} x0={:#x} x8={:#x} x30={:#x}",
                self.executed,
                esr >> 26,
                esr & 0x3f,
                (esr >> 6) & 1,
                record.el,
                record.sp,
                record.sp_el0,
                record.sp_el1,
                record.ttbr0,
                record.ttbr1,
                record.tcr,
                sr.vbar_el1(),
                record.x0,
                record.x8,
                record.x30,
            );
        }
    }

    /// Print the abort counters, the repeat counter and the recorded ring.
    fn dump_abort_ring(&self, label: &str) {
        eprintln!(
            "{label} abort_count={} el0={} el1={} same_key={:?} same_repeats={}",
            self.abort_count,
            self.el0_abort_count,
            self.el1_abort_count,
            self.same_abort_key,
            self.same_abort_repeats
        );
        let len = self.abort_ring_len;
        let start = (self.abort_ring_next + self.abort_ring.len() - len) % self.abort_ring.len();
        for offset in 0..len {
            let r = &self.abort_ring[(start + offset) % self.abort_ring.len()];
            eprintln!(
                "  {label}-RING idx={} step={} cpu={} lower={} pc={:#x} far={:#x} esr={:#010x} ec={:#x} fsc={:#x} el={} sp={:#x} sp_el0={:#x} sp_el1={:#x} ttbr0={:#x} ttbr1={:#x} tcr={:#x} word={:?} x0={:#x} x8={:#x} x30={:#x}",
                r.index,
                r.step,
                r.cpu,
                r.lower,
                r.pc,
                r.far,
                r.esr,
                r.esr >> 26,
                r.esr & 0x3f,
                r.el,
                r.sp,
                r.sp_el0,
                r.sp_el1,
                r.ttbr0,
                r.ttbr1,
                r.tcr,
                r.word,
                r.x0,
                r.x8,
                r.x30,
            );
        }
    }

    /// Sample the PC page every 4096 retired instructions (`ROX_PC_HIST`).
    fn sample_pc_hist(&mut self, index: usize) {
        if !self.pc_hist_on || !self.executed.is_multiple_of(4096) {
            return;
        }
        let pc = self.cpus[index].cpu.state().pc >> 12;
        if let Some(count) = self.pc_hist.get_mut(&pc) {
            *count += 1;
        } else if self.pc_hist.len() < 8192 {
            self.pc_hist.insert(pc, 1);
        }
        self.pc_hist_samples += 1;
    }

    /// Print the hottest sampled PC pages.
    fn dump_pc_hist(&self) {
        if !self.pc_hist_on {
            return;
        }
        let mut entries: Vec<(u64, u64)> = self.pc_hist.iter().map(|(pc, n)| (*pc, *n)).collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!(
            "PC-HIST samples={} buckets={}",
            self.pc_hist_samples,
            self.pc_hist.len()
        );
        for (pc, count) in entries.iter().take(30) {
            eprintln!("PC-HIST pc={:#x} samples={count}", pc << 12);
        }
    }

    fn enter_abort_exception(&mut self, index: usize, pc: u64, far: u64, esr: u32) {
        let lower_el = self.cpus[index].cpu.el() == 0;
        self.record_abort(index, lower_el, pc, far, esr);
        if lower_el && trace_env::el0() {
            eprintln!("EL0 abort cpu={index} esr={esr:#x} elr={pc:#x} far={far:#x}");
        }
        if lower_el {
            self.el0_fault_far = Some(far);
            self.el0_fault_steps = 0;
        }
        if lower_el && trace_env::pt_dump() {
            let sr = self.cpus[index].cpu.sysregs();
            let mask = 0x0000_ffff_ffff_f000u64;
            let mut table = sr.ttbr0_el1() & mask;
            let mut shift = 39u32;
            eprintln!(
                "PT cpu={index} far={far:#x} ttbr0={:#x} tcr={:#x} sp_el1={:#x} sp_el0={:#x}",
                sr.ttbr0_el1(),
                sr.tcr_el1(),
                sr.sp_el1(),
                sr.sp_el0()
            );
            for level in 0..4 {
                let index = (far >> shift) & 0x1ff;
                let mut bytes = [0u8; 8];
                let Ok(()) = self.memory.ram().read(table + index * 8, &mut bytes) else {
                    eprintln!("PT L{level} table={table:#x} out of RAM");
                    break;
                };
                let desc = u64::from_le_bytes(bytes);
                eprintln!(
                    "PT L{level} table={table:#x} index={index} desc={desc:#x} type={} addr={:#x}",
                    desc & 3,
                    desc & mask
                );
                if desc & 3 != 3 {
                    break;
                }
                table = desc & mask;
                shift = shift.saturating_sub(9);
            }
        }
        let cpu = &self.cpus[index].cpu;
        let spsr = cpu.pstate() as u64;
        let vbar = cpu.sysregs().vbar_el1();
        let cpu = &mut self.cpus[index].cpu;
        if lower_el {
            let sp0 = cpu.state().sp;
            let sp1 = cpu.sysregs().sp_el1();
            cpu.sysregs_mut().write(crate::sysreg::SP_EL0, sp0);
            cpu.state_mut().sp = sp1;
            cpu.set_el(1);
            cpu.sysregs_mut().write(rox_a64::SysReg::SPSEL, 1);
        }
        let esr = if lower_el {
            // AArch64 uses EC=0x20/0x24 for instruction/data aborts from a lower EL;
            // 0x21/0x25 are the same-EL forms. The MMU synthesizes the same-EL EC.
            match esr >> 26 {
                0x21 => (esr & !(0x3f << 26)) | (0x20 << 26),
                0x25 => (esr & !(0x3f << 26)) | (0x24 << 26),
                _ => esr,
            }
        } else {
            esr
        };
        let sysregs = cpu.sysregs_mut();
        sysregs.write(FAR_EL1, far);
        sysregs.write(ESR_EL1, esr as u64);
        sysregs.write(ELR_EL1, pc);
        sysregs.write(SPSR_EL1, spsr);
        sysregs.write(rox_a64::SysReg::DAIF, 0x3c0);
        cpu.state_mut().pc = vbar.wrapping_add(if lower_el { 0x400 } else { 0x200 });
    }

    fn enter_sync_exception(&mut self, index: usize, pc: u64, esr: u32) {
        let cpu = &self.cpus[index].cpu;
        let lower_el = cpu.el() == 0;
        if lower_el && trace_env::el0() {
            eprintln!("EL0 sync cpu={index} esr={esr:#x} elr={pc:#x}");
        }
        let spsr = cpu.pstate() as u64;
        let vbar = cpu.sysregs().vbar_el1();
        let cpu = &mut self.cpus[index].cpu;
        if lower_el {
            let sp0 = cpu.state().sp;
            let sp1 = cpu.sysregs().sp_el1();
            cpu.sysregs_mut().write(crate::sysreg::SP_EL0, sp0);
            cpu.state_mut().sp = sp1;
            cpu.set_el(1);
            cpu.sysregs_mut().write(rox_a64::SysReg::SPSEL, 1);
        }
        let sysregs = cpu.sysregs_mut();
        sysregs.write(ESR_EL1, esr as u64);
        sysregs.write(ELR_EL1, pc);
        sysregs.write(SPSR_EL1, spsr);
        sysregs.write(rox_a64::SysReg::DAIF, 0x3c0);
        cpu.state_mut().pc = vbar.wrapping_add(if lower_el { 0x400 } else { 0x200 });
    }

    fn resolve_memory_fault(&mut self, index: usize, trap: SystemTrap) -> SystemTrap {
        resolve_fault(trap, self.cpus[index].mem.take_fault())
    }

    fn handle_psci(&mut self, index: usize, trap: SystemTrap) -> PsciAction {
        let pc = match trap {
            SystemTrap::Hvc { pc, .. } | SystemTrap::Smc { pc, .. } => pc,
            _ => return PsciAction::Trap(trap),
        };
        let function = self.cpus[index].cpu.state().xr(0) as u32;
        let id = function & 0x00ff_ffff;
        match id {
            0x0000_0000 => {
                self.psci_result(index, PSCI_VERSION_1_1);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            0x0000_0001 => {
                // CPU_SUSPEND success would enter the kernel's suspend/tramp path, which is
                // not modelled; report not-supported so cpuidle falls back to WFI.
                self.psci_result(index, (-1i64) as u64);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            0x0000_0003 => {
                // CPU_ON(target_cpu, entry_point_address, context_id).
                let target = self.cpus[index].cpu.state().xr(1);
                let entry = self.cpus[index].cpu.state().xr(2);
                let context = self.cpus[index].cpu.state().xr(3);
                let Some(target_index) = self.cpu_index_for_affinity(target) else {
                    self.psci_result(index, (-2i64) as u64); // INVALID_PARAMETERS
                    self.retire_cpu(index, pc);
                    return PsciAction::Retire;
                };
                if target_index == index {
                    self.psci_result(index, (-4i64) as u64); // ALREADY_ON
                    self.retire_cpu(index, pc);
                    return PsciAction::Retire;
                }
                match self.cpus[target_index].state {
                    VcpuState::On => {
                        self.psci_result(index, (-4i64) as u64); // ALREADY_ON
                        self.retire_cpu(index, pc);
                        return PsciAction::Retire;
                    }
                    VcpuState::OnPending => {
                        self.psci_result(index, (-5i64) as u64); // ON_PENDING
                        self.retire_cpu(index, pc);
                        return PsciAction::Retire;
                    }
                    VcpuState::Off => {}
                }
                let ram_end = memmap::ram_end(self.config.ram_size);
                if entry & 3 != 0 || entry < memmap::RAM_BASE || entry >= ram_end {
                    self.psci_result(index, (-9i64) as u64); // INVALID_ADDRESS
                    self.retire_cpu(index, pc);
                    return PsciAction::Retire;
                }
                let affinity = self.cpus[target_index].affinity as u32;
                let sp = memmap::ram_end(self.config.ram_size);
                self.cpus[target_index].cpu.reset(affinity, entry, sp);
                // A CPU_ON resets the PE; drop any translations cached by its previous life.
                self.cpus[target_index].mem.clear_tlb();
                self.cpus[target_index].cpu.state_mut().set_xr(0, context);
                self.cpus[target_index]
                    .cpu
                    .sysregs_mut()
                    .set_cntvct_el0(self.counter);
                // A fresh secondary starts with a quiescent redistributor and CPU interface;
                // Linux programs its GIC CPU interface/PPIs again in secondary_startup.
                self.gic.lock().unwrap().reset_cpu(target_index);
                self.cpus[target_index].state = VcpuState::OnPending;
                self.vcpu_mask |= 1 << target_index;
                self.psci_result(index, 0);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            0x0000_0004 => {
                // AFFINITY_INFO(target_cpu, lowest_affinity_level).
                let target = self.cpus[index].cpu.state().xr(1);
                let affinity = self.cpus[index].cpu.state().xr(2);
                let result = if affinity != 0 {
                    (-2i64) as u64
                } else if let Some(target_index) = self.cpu_index_for_affinity(target) {
                    match self.cpus[target_index].state {
                        VcpuState::Off => 1,
                        VcpuState::OnPending => 2,
                        VcpuState::On => 0,
                    }
                } else {
                    (-2i64) as u64
                };
                self.psci_result(index, result);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            0x0000_0006 => {
                // MIGRATE_INFO_TYPE: no Trusted OS, migration not required.
                self.psci_result(index, 2);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            0x0000_0007 => {
                self.psci_result(index, 0);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            0x0000_0008 => PsciAction::Exit(ExitReason::PsciSystemOff),
            0x0000_0009 => PsciAction::Exit(ExitReason::PsciSystemReset),
            0x0000_000A => {
                self.psci_result(index, u64::MAX);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            0x0000_0002 => {
                // CPU_OFF: the calling vCPU never resumes. The scheduler keeps its sibling
                // running and reports AllCpusOff when the last vCPU powers down.
                self.cpus[index].state = VcpuState::Off;
                self.vcpu_mask &= !(1 << index);
                self.gic.lock().unwrap().reset_cpu(index);
                PsciAction::CpuOff
            }
            // UEFI firmware probes optional SMCCC services (TRNG, SOC_ID, ...); SMCCC
            // requires NOT_SUPPORTED (-1) for unknown functions. Direct boots keep the trap so
            // an unexpected call stays visible.
            _ if self.fw_cfg_kick.is_some() => {
                self.psci_result(index, u64::MAX);
                self.retire_cpu(index, pc);
                PsciAction::Retire
            }
            _ => PsciAction::Trap(SystemTrap::PsciUnsupported { pc, function }),
        }
    }

    fn psci_result(&mut self, index: usize, value: u64) {
        self.cpus[index].cpu.state_mut().set_xr(0, value);
    }

    fn retire_cpu(&mut self, index: usize, pc: u64) {
        self.cpus[index].cpu.state_mut().pc = pc.wrapping_add(4);
    }

    /// Map a PSCI MPIDR affinity value to a vCPU index.
    fn cpu_index_for_affinity(&self, affinity: u64) -> Option<usize> {
        let affinity = affinity & 0x00ff_ffff;
        self.cpus.iter().position(|vcpu| vcpu.affinity == affinity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_mem::{MemErrorKind, Memory};

    fn words(values: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn its_command(words: [u64; 4]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (index, word) in words.iter().enumerate() {
            out[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn new_machine(ram_size: u64) -> Machine {
        Machine::new(MachineConfig {
            ram_size,
            cpu_id: 0,
            cpu_count: 1,
            execution: SmpExecution::Cooperative,
        })
        .unwrap()
    }

    #[test]
    fn default_machine_map() {
        let mut machine = new_machine(8 * 1024 * 1024);
        assert_eq!(machine.config().ram_size, 8 * 1024 * 1024);
        // RAM starts at 0x4000_0000 and the top is unmapped.
        machine
            .memory_mut()
            .write_u32(memmap::RAM_BASE, 0x1234)
            .unwrap();
        assert_eq!(machine.memory().read_u32(memmap::RAM_BASE).unwrap(), 0x1234);
        // The UART and RTC are live devices.
        assert_eq!(
            machine
                .memory()
                .read_u32(memmap::PL011_BASE + 0x18)
                .unwrap()
                & 0x80,
            0x80
        );
        // The GIC distributor starts at zero; the virtio slots expose valid transport
        // headers, and their read-only identification registers ignore writes.
        assert_eq!(machine.memory().read_u32(memmap::GICD_BASE).unwrap(), 0);
        machine
            .memory_mut()
            .write_u32(memmap::VIRTIO_MMIO_BASE, 0xdead)
            .unwrap();
        assert_eq!(
            machine.memory().read_u32(memmap::VIRTIO_MMIO_BASE).unwrap(),
            rox_devices::virtio::MAGIC
        );
        assert_eq!(
            machine
                .memory()
                .read_u32(memmap::VIRTIO_MMIO_BASE + 4)
                .unwrap(),
            rox_devices::virtio::VERSION
        );
        assert_eq!(
            machine
                .memory()
                .read_u32(memmap::VIRTIO_MMIO_BASE + 8)
                .unwrap(),
            rox_devices::virtio::DEVICE_ID_NONE
        );
        // Unmapped physical accesses fault.
        assert_eq!(
            machine.memory().read_u32(0x1000).unwrap_err().kind,
            MemErrorKind::Unmapped
        );
    }

    #[test]
    fn virtio_mmio_slots_have_valid_headers() {
        let machine = new_machine(4 * 1024 * 1024);
        for slot in 0..memmap::VIRTIO_MMIO_COUNT {
            let base = memmap::VIRTIO_MMIO_BASE + u64::from(slot) * memmap::VIRTIO_MMIO_STRIDE;
            assert_eq!(
                machine.memory().read_u32(base).unwrap(),
                rox_devices::virtio::MAGIC,
                "slot {slot} magic"
            );
            assert_eq!(
                machine.memory().read_u32(base + 4).unwrap(),
                rox_devices::virtio::VERSION,
                "slot {slot} version"
            );
            assert_eq!(
                machine.memory().read_u32(base + 8).unwrap(),
                rox_devices::virtio::DEVICE_ID_NONE,
                "slot {slot} device id"
            );
            assert_eq!(
                machine.memory().read_u32(base + 0x0c).unwrap(),
                rox_devices::virtio::VENDOR_ID,
                "slot {slot} vendor"
            );
        }
    }

    #[test]
    fn pcie_host_bridge_exposes_the_virtio_pci_header() {
        let dir = std::env::temp_dir().join(format!("rox-pci-header-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("disk.img");
        std::fs::write(&path, vec![0u8; 4096]).unwrap();
        let mut machine = new_machine(8 * 1024 * 1024);
        assert_eq!(machine.attach_block_file_pci(&path).unwrap(), 8);
        assert_eq!(machine.block_bus, VirtioBus::Pci(0));
        let ecam = memmap::PCI_ECAM_BASE + (1 << 15);
        assert_eq!(
            machine.memory().read_u32(ecam).unwrap(),
            u32::from(rox_devices::PCI_VENDOR_ID)
                | (u32::from(rox_devices::PCI_DEVICE_ID_BASE + 2) << 16)
        );
        assert_eq!(machine.memory().read_u32(ecam + 0x34).unwrap() & 0xff, 0x40);
        // Probe the BAR size, assign it from the advertised memory window and enable
        // memory decoding. The transport is then visible through BAR 0.
        machine
            .memory_mut()
            .write_u32(ecam + 0x10, 0xffff_ffff)
            .unwrap();
        assert_eq!(
            machine.memory().read_u32(ecam + 0x10).unwrap(),
            !(rox_devices::PCI_BAR_SIZE - 1)
        );
        machine
            .memory_mut()
            .write_u32(ecam + 0x10, memmap::PCI_MMIO_BASE as u32)
            .unwrap();
        machine.memory_mut().write_u32(ecam + 0x04, 0x6).unwrap();
        machine
            .memory_mut()
            .write_u32(memmap::PCI_MMIO_BASE, 1)
            .unwrap();
        assert_eq!(
            machine
                .memory()
                .read_u32(memmap::PCI_MMIO_BASE + 4)
                .unwrap(),
            1
        );
        machine.detach_block();
        assert_eq!(machine.memory().read_u32(ecam).unwrap(), 0xffff_ffff);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Program the ITS with a device, a collection for CPU 0 and one EventID mapping.
    ///
    /// Returns the command queue base. The caller posts commands by writing at the returned
    /// address and advancing `GITS_CWRITER` (or uses the helper below).
    fn program_its_for_msix(machine: &mut Machine, devid: u32, intid: u32) -> u64 {
        use crate::its::GITS_CTLR_ENABLE;
        let queue = memmap::RAM_BASE + 0x1000;
        // CBASER: 64 KiB queue at the start of RAM, valid.
        machine
            .memory_mut()
            .write_u64(memmap::GICITS_BASE + 0x0080, queue | 0xf | (1 << 63))
            .unwrap();
        machine
            .memory_mut()
            .write_u64(memmap::GICITS_BASE + 0x0088, 0)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(memmap::GICITS_BASE, GITS_CTLR_ENABLE)
            .unwrap();
        let commands = [
            its_command([
                u64::from(0x08u8) | (u64::from(devid) << 32),
                0,
                (0x4000_0000u64 & 0x000f_ffff_ffff_ff00) | (1 << 63),
                0,
            ]),
            its_command([0x09, 0, 1u64 << 63, 0]),
            its_command([
                0x0a | (u64::from(devid) << 32),
                (u64::from(intid) << 32),
                0,
                0,
            ]),
            its_command([0x05, 0, 0, 0]),
        ];
        let mut cursor = queue;
        for command in commands {
            machine.memory_mut().write(cursor, &command).unwrap();
            cursor += 32;
        }
        machine
            .memory_mut()
            .write_u64(memmap::GICITS_BASE + 0x0088, cursor - queue)
            .unwrap();
        machine.poll_its();
        queue
    }

    fn enable_lpis_on_cpu0(machine: &Machine) {
        let gic = machine.gic();
        let mut gic = gic.lock().unwrap();
        gic.write_icc(crate::gic::ICC_PMR_EL1, 0xff);
        gic.write_icc(crate::gic::ICC_IGRPEN1_EL1, 1);
        gic.write_redist(
            0x0000,
            rox_devices::AccessSize::U32,
            u64::from(crate::gic::GICR_CTLR_ENABLE_LPIS),
        );
    }

    #[test]
    fn pcie_msix_delivers_an_lpi_through_the_its() {
        let dir = std::env::temp_dir().join(format!("rox-pci-msix-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("disk.img");
        std::fs::write(&path, vec![0u8; 4096]).unwrap();
        let mut machine = new_machine(8 * 1024 * 1024);
        assert_eq!(machine.attach_block_file_pci(&path).unwrap(), 8);
        enable_lpis_on_cpu0(&machine);
        program_its_for_msix(&mut machine, 8, crate::gic::LPI_BASE);
        let ecam = memmap::PCI_ECAM_BASE + (1 << 15);
        machine
            .memory_mut()
            .write_u32(ecam + 0x10, 0xffff_ffff)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(ecam + 0x10, memmap::PCI_MMIO_BASE as u32)
            .unwrap();
        machine.memory_mut().write_u32(ecam + 0x04, 0x6).unwrap();
        // MSI-X vector 0: the ITS translation doorbell, EventID 0, unmasked.
        let bar = memmap::PCI_MMIO_BASE;
        machine
            .memory_mut()
            .write_u64(
                bar + u64::from(rox_devices::MSIX_TABLE_OFFSET),
                memmap::GICITS_BASE + crate::its::GITS_TRANSLATER,
            )
            .unwrap();
        machine
            .memory_mut()
            .write_u32(bar + u64::from(rox_devices::MSIX_TABLE_OFFSET) + 8, 0)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(bar + u64::from(rox_devices::MSIX_TABLE_OFFSET) + 12, 0)
            .unwrap();
        // queue 0 uses vector 0; enable MSI-X through the capability.
        machine.memory_mut().write_u16(bar + 0x1a, 0).unwrap();
        machine.memory_mut().write_u16(ecam + 0x92, 0x8000).unwrap();
        assert!(
            machine
                .memory()
                .bus()
                .with_device::<PciHost, _>(memmap::PCI_MMIO_BASE, |host| {
                    host.virtio(0).unwrap().msix_enabled()
                })
                .unwrap()
        );
        // A completed queue raises the message; the next device poll delivers it to the ITS.
        if let Some(host) = machine
            .memory_mut()
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
        {
            host.virtio_mut(0).unwrap().signal_used_queue(0);
        }
        machine.poll_virtio();
        assert_eq!(machine.its_stats().msi, 1, "doorbell must reach the ITS");
        assert_eq!(
            machine.gic().lock().unwrap().pending_irq(),
            Some(crate::gic::LPI_BASE)
        );
        let gic = machine.gic();
        let mut gic = gic.lock().unwrap();
        assert_eq!(
            gic.read_icc(crate::gic::ICC_IAR1_EL1),
            u64::from(crate::gic::LPI_BASE)
        );
        gic.write_icc(crate::gic::ICC_EOIR1_EL1, u64::from(crate::gic::LPI_BASE));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pcie_intx_fallback_raises_the_intx_spi() {
        let dir = std::env::temp_dir().join(format!("rox-pci-intx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("disk.img");
        std::fs::write(&path, vec![0u8; 4096]).unwrap();
        let mut machine = new_machine(8 * 1024 * 1024);
        assert_eq!(machine.attach_block_file_pci(&path).unwrap(), 8);
        machine.disable_pci_msix();
        enable_lpis_on_cpu0(&machine);
        // Enable the INTA SPI (INTID 35) like a Linux PCI interrupt-map consumer would.
        machine
            .gic()
            .lock()
            .unwrap()
            .set_spi_enabled(memmap::PCI_INTX_INTID_BASE, true);
        if let Some(host) = machine
            .memory_mut()
            .bus_mut()
            .device_mut::<PciHost>(memmap::PCI_MMIO_BASE)
        {
            host.virtio_mut(0).unwrap().signal_used_queue(0);
        }
        machine.poll_virtio();
        assert_eq!(machine.its_stats().msi, 0);
        assert_eq!(
            machine.gic().lock().unwrap().pending_irq(),
            Some(memmap::PCI_INTX_INTID_BASE)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pci_block_queue_completes_an_in_request() {
        let dir = std::env::temp_dir().join(format!("rox-pci-blk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("disk.img");
        let mut disk = vec![0u8; 4096];
        disk[..8].copy_from_slice(b"ROXPCI!\n");
        std::fs::write(&path, &disk).unwrap();

        let mut machine = new_machine(8 * 1024 * 1024);
        assert_eq!(machine.attach_block_file_pci(&path).unwrap(), 8);
        let ecam = memmap::PCI_ECAM_BASE + (1 << 15);
        machine
            .memory_mut()
            .write_u32(ecam + 0x10, 0xffff_ffff)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(ecam + 0x10, memmap::PCI_MMIO_BASE as u32)
            .unwrap();
        machine.memory_mut().write_u32(ecam + 0x04, 0x6).unwrap();
        let common = memmap::PCI_MMIO_BASE;
        // Accept VERSION_1 and complete the status handshake.
        machine.memory_mut().write_u32(common, 1).unwrap();
        assert_eq!(machine.memory().read_u32(common + 4).unwrap(), 1);
        machine.memory_mut().write_u32(common + 8, 1).unwrap();
        machine.memory_mut().write_u32(common + 0x0c, 1).unwrap();
        for status in [1u32, 3, 11, 15] {
            machine
                .memory_mut()
                .write(common + 0x14, &[status as u8])
                .unwrap();
        }
        assert_eq!(machine.memory().read_u32(common + 0x14).unwrap() & 0xff, 15);

        let desc = 0x4010_0000u64;
        let avail = 0x4010_1000u64;
        let used = 0x4010_2000u64;
        let header = 0x4010_3000u64;
        let data = 0x4010_4000u64;
        let status = 0x4010_5000u64;
        let mut descriptor = |index: u64, addr: u64, len: u32, flags: u16, next: u16| {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&(addr as u32).to_le_bytes());
            bytes.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(&flags.to_le_bytes());
            bytes.extend_from_slice(&next.to_le_bytes());
            machine
                .memory_mut()
                .write(desc + index * 16, &bytes)
                .unwrap();
        };
        descriptor(0, header, 16, 1, 1);
        descriptor(1, data, 512, 3, 2);
        descriptor(2, status, 1, 2, 0);
        // struct virtio_blk_outhdr: type IN, reserved, sector 0.
        let mut request = Vec::new();
        request.extend_from_slice(&0u32.to_le_bytes());
        request.extend_from_slice(&0u32.to_le_bytes());
        request.extend_from_slice(&0u64.to_le_bytes());
        machine.memory_mut().write(header, &request).unwrap();
        machine.memory_mut().write(status, &[0xff]).unwrap();
        machine
            .memory_mut()
            .write(avail, &[0, 0, 1, 0, 0, 0])
            .unwrap();
        machine.memory_mut().write(used, &[0u8; 16]).unwrap();
        machine.memory_mut().write_u16(common + 0x16, 0).unwrap();
        machine.memory_mut().write_u16(common + 0x18, 8).unwrap();
        machine.memory_mut().write_u64(common + 0x20, desc).unwrap();
        machine
            .memory_mut()
            .write_u64(common + 0x28, avail)
            .unwrap();
        machine.memory_mut().write_u64(common + 0x30, used).unwrap();
        machine.memory_mut().write_u16(common + 0x1c, 1).unwrap();
        machine.memory_mut().write_u16(common + 0x3000, 0).unwrap();
        machine.poll_virtio();
        assert_eq!(machine.memory().read_u16(used + 2).unwrap(), 1);
        let mut byte = [0u8; 1];
        machine.memory().read(status, &mut byte).unwrap();
        assert_eq!(byte[0], 0, "virtio-blk status must be OK");
        let mut payload = [0u8; 8];
        machine.memory().read(data, &mut payload).unwrap();
        assert_eq!(&payload, b"ROXPCI!\n");
        assert!(machine.virtio_line, "the PCI INTx line must be asserted");
        // The ISR byte is read-to-clear and deasserts the line on the next poll.
        assert_eq!(machine.memory().read_u8(common + 0x1000).unwrap(), 1);
        machine.poll_virtio();
        assert!(!machine.virtio_line);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn acpi_mcfg_matches_the_machine_ecam_window() {
        let machine = new_machine(8 * 1024 * 1024);
        let tables = machine.acpi_tables(0x0d00_0000, 0x0d00_1000);
        assert_eq!(tables.ecam_base(), memmap::PCI_ECAM_BASE);
        assert_eq!(tables.start_bus(), 0);
        assert_eq!(tables.end_bus(), 0);
        assert_eq!(&tables.madt[..4], &crate::acpi::MADT_SIGNATURE);
        assert_eq!(&tables.iort[..4], &crate::acpi::IORT_SIGNATURE);
    }

    #[test]
    fn acpi_madt_tracks_the_configured_vcpus() {
        let machine = Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 3,
            cpu_count: 4,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        let tables =
            machine.acpi_tables_with(crate::acpi::AcpiTableAddresses::contiguous(0x0d00_0000));
        assert_eq!(tables.madt.len(), 44 + 24 + 4 * 80 + 16 + 20);
        // The GICC MPIDRs follow the machine's affinity run.
        let mut offset = 44 + 24;
        for index in 0..4 {
            assert_eq!(tables.madt[offset], 0x0b);
            assert_eq!(tables.madt[offset + 1], 80);
            assert_eq!(
                u64::from_le_bytes(tables.madt[offset + 68..offset + 76].try_into().unwrap()),
                3 + index
            );
            offset += 80;
        }
    }

    #[test]
    fn generated_dtb_describes_the_pcie_host_bridge() {
        let mut machine = new_machine(8 * 1024 * 1024);
        let dtb = machine.build_dtb().unwrap();
        let mut header = [0u8; 8];
        machine.memory().read(dtb, &mut header).unwrap();
        let size = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
        let blob = machine.memory().ram().slice(dtb, size).unwrap().to_vec();
        for needle in [
            b"pci-host-ecam-generic".as_slice(),
            b"pcie@c000000".as_slice(),
            b"interrupt-map".as_slice(),
        ] {
            assert!(
                blob.windows(needle.len()).any(|window| window == needle),
                "DTB must describe the PCIe host bridge ({})",
                String::from_utf8_lossy(needle)
            );
        }
    }

    #[test]
    fn attach_block_file_reports_capacity_and_features() {
        let dir = std::env::temp_dir().join(format!("rox-virtio-attach-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("disk.img");
        std::fs::write(&path, vec![0u8; 4096]).unwrap();

        let mut machine = new_machine(8 * 1024 * 1024);
        assert_eq!(machine.block_capacity_sectors(), None);
        assert_eq!(machine.attach_block_file(&path).unwrap(), 8);
        assert_eq!(machine.block_capacity_sectors(), Some(8));
        let base = memmap::VIRTIO_MMIO_BASE;
        assert_eq!(
            machine.memory().read_u32(base + 8).unwrap(),
            rox_devices::virtio::DEVICE_ID_BLOCK
        );
        assert_eq!(machine.memory().read_u64(base + 0x100).unwrap(), 8);
        // `struct virtio_blk_config`: size_max @8, seg_max @12, blk_size @20.
        assert_eq!(
            machine.memory().read_u32(base + 0x108).unwrap(),
            rox_devices::virtio::BLOCK_SIZE_MAX
        );
        assert_eq!(
            machine.memory().read_u32(base + 0x10c).unwrap(),
            rox_devices::virtio::BLOCK_SEG_MAX
        );
        assert_eq!(machine.memory().read_u32(base + 0x114).unwrap(), 512);
        machine.memory_mut().write_u32(base + 0x14, 1).unwrap();
        assert_eq!(machine.memory().read_u32(base + 0x10).unwrap(), 1);
        machine.memory_mut().write_u64(base + 0x100, 99).unwrap();
        assert_eq!(machine.memory().read_u64(base + 0x100).unwrap(), 8);

        // A read-only attachment advertises VIRTIO_BLK_F_RO in the low feature word.
        assert_eq!(machine.attach_block_file_read_only(&path).unwrap(), 8);
        machine.memory_mut().write_u32(base + 0x14, 0).unwrap();
        assert_ne!(
            machine.memory().read_u32(base + 0x10).unwrap() & (1 << 5),
            0
        );
        machine.detach_block();
        assert_eq!(machine.block_capacity_sectors(), None);
        assert_eq!(
            machine.memory().read_u32(base + 8).unwrap(),
            rox_devices::virtio::DEVICE_ID_NONE
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn console_input_asserts_pl011_irq_at_the_gic() {
        let mut machine = new_machine(4 * 1024 * 1024);
        // Written for the per-instruction round-robin (and its 64-instruction poll gap).
        machine.set_cooperative_quantum(1);
        machine.load_raw(&words(&[0x1400_0000])).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        // UARTEN|TXE|RXE, as Linux programs the PL011. IMSC.RX is enabled below, after
        // input is already queued, to prove the machine keeps sampling a non-empty FIFO.
        machine
            .memory_mut()
            .write_u32(memmap::PL011_BASE + 0x30, 0x301)
            .unwrap();
        // Enable SPI 1 (INTID 33) through GICD_ISENABLER1 bit 1.
        machine
            .memory_mut()
            .write_u32(memmap::GICD_BASE + 0x104, 1 << 1)
            .unwrap();
        {
            let mut gic = machine.gic().lock().unwrap();
            gic.write_icc(crate::gic::ICC_PMR_EL1, 0xff);
            gic.write_icc(crate::gic::ICC_IGRPEN1_EL1, 1);
        }
        // Keep the guest's PSTATE.I set so the pending interrupt stays observable.
        machine
            .cpu_mut()
            .sysregs_mut()
            .write(rox_a64::SysReg::DAIF, 0x80);

        assert_eq!(machine.push_console_input(b"x"), 1);
        let _ = machine.run(64);
        assert_eq!(machine.console_input_pending(), 0);
        assert_eq!(
            machine.uart().map(|uart| uart.rx_len()).unwrap_or(0),
            1,
            "the byte must be waiting in the RX FIFO"
        );
        assert_eq!(
            machine.gic().lock().unwrap().pending_irq(),
            None,
            "IMSC.RX is still clear, so the line must stay low"
        );

        // Enabling the mask after the data was queued must still raise the interrupt.
        machine
            .memory_mut()
            .write_u32(memmap::PL011_BASE + 0x38, 0x10)
            .unwrap();
        let _ = machine.run(64);
        let status = machine.uart().map(|uart| uart.raw_status()).unwrap_or(0);
        assert_ne!(status & 0x10, 0, "RIS.RX must be set");
        assert_eq!(
            machine.gic().lock().unwrap().pending_irq(),
            Some(memmap::PL011_INTID),
            "the PL011 RX line must reach the GIC as INTID 33"
        );
    }

    #[test]
    fn console_input_is_read_and_echoed_by_a_polling_guest() {
        // movz x1,#0x0900,lsl 16 ; movz w2,#0x301 ; str w2,[x1,#0x30]
        // movz x3,#3
        // loop: ldr w4,[x1,#0x18] ; tbnz w4,#4,loop ; ldrb w4,[x1] ; strb w4,[x1]
        //       sub x3,x3,#1 ; cbnz x3,loop
        // movz x0,#0x8400,lsl 16 ; movk x0,#8 ; hvc #0
        let image = words(&[
            0xd2a1_2001,
            0x5280_6022,
            0xb900_3022,
            0xd280_0063,
            0xb940_1824,
            0x3727_ffe4,
            0x3940_0024,
            0x3900_0024,
            0xd100_0463,
            0xb5ff_ff63,
            0xd2b0_8000,
            0xf280_0100,
            0xd400_0002,
        ]);
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        assert_eq!(machine.console_input_pending(), 0);
        assert_eq!(machine.push_console_input(b"abc"), 3);
        assert_eq!(machine.console_input_pending(), 3);
        let outcome = machine.run(512);
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "guest should shut down through PSCI, got {outcome:?}"
        );
        assert_eq!(machine.uart_output(), b"abc");
        assert_eq!(machine.console_input_pending(), 0);
    }

    #[test]
    fn raw_binary_shuts_down_via_psci() {
        // movz x0, #0x8400, lsl #16 ; movk x0, #8 ; hvc #0
        let image = words(&[0xd2b0_8000, 0xf280_0100, 0xd400_0002]);
        let mut machine = new_machine(8 * 1024 * 1024);
        assert_eq!(machine.load_raw(&image).unwrap(), memmap::RAM_BASE);
        let dtb = machine.boot(memmap::RAM_BASE).unwrap();
        assert_eq!(machine.cpu().state().pc, memmap::RAM_BASE);
        assert_eq!(
            machine.cpu().state().sp,
            memmap::ram_end(machine.config().ram_size)
        );
        assert_eq!(machine.cpu().state().xr(0), dtb);
        assert_eq!(dtb, memmap::dtb_address(machine.config().ram_size));
        let outcome = machine.run(16);
        assert_eq!(
            outcome,
            RunOutcome::Exit {
                reason: ExitReason::PsciSystemOff,
                executed: 3
            }
        );
        assert!(machine.uart_output().is_empty());
    }

    #[test]
    fn two_vcpu_machine_has_an_offline_secondary() {
        let mut machine = Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 2,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        assert_eq!(machine.cpu_count(), 2);
        assert_eq!(machine.cpu_affinity(0), Some(0));
        assert_eq!(machine.cpu_affinity(1), Some(1));
        assert_eq!(machine.vcpu_state(0), Some(VcpuState::On));
        assert_eq!(machine.vcpu_state(1), Some(VcpuState::Off));
        assert_eq!(machine.online_cpu_count(), 1);
        assert_eq!(
            machine.cpu_at(1).unwrap().sysregs().mpidr_el1(),
            0x8000_0001
        );
        assert_eq!(machine.gic().lock().unwrap().cpu_count(), 2);
        assert_eq!(machine.gic().lock().unwrap().cpu_affinity(1), 1);
        // The DTB describes both CPUs and the boot CPU.
        machine.boot(memmap::RAM_BASE).unwrap();
        let dtb = machine.dtb_addr();
        let mut header = [0u8; 8];
        machine.memory().read(dtb, &mut header).unwrap();
        let size = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
        let blob = machine.memory().ram().slice(dtb, size).unwrap().to_vec();
        assert!(blob.windows(b"cpu@0".len()).any(|w| w == b"cpu@0"));
        assert!(blob.windows(b"cpu@1".len()).any(|w| w == b"cpu@1"));
    }

    #[test]
    fn psci_cpu_on_starts_the_secondary_at_the_requested_entry() {
        // CPU 0: CPU_ON(1, 0x4000_0100, 0x1234); then spin.
        // CPU 1 at 0x4000_0100: store x0 (context) to 0x4000_0208, emit 'S', SYSTEM_OFF.
        let mut image = vec![0u8; 0x130];
        let cpu0 = words(&[
            0xd280_0021, // mov x1, #1
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0x9104_0042, // add x2, x2, #0x100
            0xd282_4683, // movz x3, #0x1234
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        image[..cpu0.len()].copy_from_slice(&cpu0);
        let cpu1 = words(&[
            0xd2a8_0004, // movz x4, #0x4000, lsl 16
            0x9108_2084, // add x4, x4, #0x208
            0xf900_0080, // str x0, [x4]
            0xd2a1_2001, // movz x1, #0x0900, lsl 16
            0x5280_0a62, // mov w2, #0x53 ('S')
            0x3900_0022, // strb w2, [x1]
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0100, // movk x0, #8
            0xd400_0002, // hvc #0
        ]);
        image[0x100..0x100 + cpu1.len()].copy_from_slice(&cpu1);

        let mut machine = Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 2,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        // Written for the per-instruction round-robin (and its 64-instruction poll gap).
        machine.set_cooperative_quantum(1);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();

        // Seven instructions execute the CPU_ON on CPU 0. The secondary is still pending.
        let outcome = machine.run(7);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().state().xr(0), 0, "CPU_ON must succeed");
        assert_eq!(machine.vcpu_state(1), Some(VcpuState::OnPending));
        assert_eq!(
            machine.cpu_at(1).unwrap().state().pc,
            memmap::RAM_BASE + 0x100
        );
        assert_eq!(machine.cpu_at(1).unwrap().state().xr(0), 0x1234);

        let outcome = machine.run(64);
        assert!(matches!(
            outcome,
            RunOutcome::Exit {
                reason: ExitReason::PsciSystemOff,
                ..
            }
        ));
        assert_eq!(
            machine.memory().read_u64(memmap::RAM_BASE + 0x208).unwrap(),
            0x1234,
            "secondary must start with x0 = context_id"
        );
        assert!(machine.uart_output().contains(&b'S'));
        assert_eq!(
            machine.cpu_at(1).unwrap().sysregs().mpidr_el1(),
            0x8000_0001
        );
    }

    #[test]
    fn psci_cpu_on_self_is_already_on_and_affinity_info_reports_states() {
        // CPU 0: AFFINITY_INFO(1, 0) -> store at 0x4000_0210; CPU_ON(1, entry, 0).
        // Then spin. The secondary powers down with CPU_OFF.
        let mut image = vec![0u8; 0x130];
        let cpu0 = words(&[
            0xd2a8_0004, // movz x4, #0x4000, lsl 16
            0x9108_4084, // add x4, x4, #0x210
            0xd280_0021, // mov x1, #1
            0xd280_0002, // mov x2, #0
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0080, // movk x0, #4 (AFFINITY_INFO)
            0xd400_0002, // hvc #0
            0xf900_0080, // str x0, [x4]
            0xd280_0021, // mov x1, #1
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0x9104_0042, // add x2, x2, #0x100
            0xd280_0023, // mov x3, #1
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3 (CPU_ON)
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        image[..cpu0.len()].copy_from_slice(&cpu0);
        let cpu1 = words(&[
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0040, // movk x0, #2 (CPU_OFF)
            0xd400_0002, // hvc #0
            0x1400_0000, // b . (unreachable: CPU_OFF does not return)
        ]);
        image[0x100..0x100 + cpu1.len()].copy_from_slice(&cpu1);

        let mut machine = Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 2,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        // Written for the per-instruction round-robin (and its 64-instruction poll gap).
        machine.set_cooperative_quantum(1);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        // OFF (1) is captured before CPU_ON.
        let outcome = machine.run(400);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(
            machine.memory().read_u64(memmap::RAM_BASE + 0x210).unwrap(),
            1,
            "AFFINITY_INFO must report the offline secondary as OFF"
        );
        assert_eq!(machine.vcpu_state(1), Some(VcpuState::Off));
        assert_eq!(machine.online_cpu_count(), 1);
    }

    #[test]
    fn psci_cpu_on_self_returns_already_on() {
        // CPU 0: CPU_ON(0, 0x4000_0000, 0) -> x0 must be ALREADY_ON (-4).
        let image = words(&[
            0xd280_0001, // mov x1, #0
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0xd280_0003, // mov x3, #0
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        let mut machine = Machine::new(MachineConfig {
            ram_size: 4 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 1,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        let _ = machine.run(6);
        assert_eq!(machine.cpu().state().xr(0), (-4i64) as u64);
    }

    #[test]
    fn psci_cpu_on_invalid_affinity_is_rejected() {
        let image = words(&[
            0xd280_0141, // mov x1, #10
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0xd280_0003, // mov x3, #0
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        let _ = machine.run(6);
        assert_eq!(machine.cpu().state().xr(0), (-2i64) as u64);
    }

    #[test]
    fn guest_sgi_write_routes_ipis_to_secondary_redistributors() {
        // CPU 0 writes ICC_SGI1R_EL1 with INTID 5 and TargetList bits 2 and 3. The write is
        // decoded by the vCPU's MSR path, so this covers the whole guest IPI route rather
        // than only the GIC helper.
        let image = words(&[
            0xd2a0_a000, // movz x0, #0x0500, lsl 16
            0xf280_0180, // movk x0, #0x000c (TargetList bits 2,3)
            0xd518_cba0, // msr ICC_SGI1R_EL1, x0
            0x1400_0000, // b .
        ]);
        let mut machine = Machine::new(MachineConfig {
            ram_size: 4 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 4,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        // Ready every CPU interface and enable SGI 5 on every redistributor, so a delivery to
        // the wrong CPU cannot hide behind a disabled interface.
        {
            let mut gic = machine.gic().lock().unwrap();
            for cpu in 0..4 {
                gic.write_icc_cpu(cpu, crate::gic::ICC_SRE_EL1, 1);
                gic.write_icc_cpu(cpu, crate::gic::ICC_PMR_EL1, 0xff);
                gic.write_icc_cpu(cpu, crate::gic::ICC_IGRPEN1_EL1, 1);
                gic.write_redist_at(cpu, 0x10100, rox_devices::AccessSize::U32, 1 << 5);
            }
        }
        let outcome = machine.run(4);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        let mut gic = machine.gic().lock().unwrap();
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(1), None);
        assert_eq!(gic.pending_irq_cpu(2), Some(5));
        assert_eq!(gic.pending_irq_cpu(3), Some(5));
        // The target CPUs acknowledge their own copy independently.
        assert_eq!(gic.read_icc_cpu(2, crate::gic::ICC_IAR1_EL1), 5);
        assert_eq!(gic.pending_irq_cpu(2), None);
        assert_eq!(gic.pending_irq_cpu(3), Some(5));
    }

    #[test]
    fn per_cpu_timers_expire_independently_on_four_vcpus() {
        // CPU 0 starts CPUs 1 and 2; both idle in a WFI loop. Their timers are then programmed
        // with different compare values and must assert their private PPI only on their own
        // redistributor.
        let cpu0 = words(&[
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3 (CPU_ON)
            0xd280_0021, // mov x1, #1
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0x9104_0042, // add x2, x2, #0x100
            0xd280_0003, // mov x3, #0
            0xd400_0002, // hvc #0
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3 (CPU_ON)
            0xd280_0041, // mov x1, #2
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0x9104_0042, // add x2, x2, #0x100
            0xd280_0003, // mov x3, #0
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        let mut image = vec![0u8; 0x108];
        image[..cpu0.len()].copy_from_slice(&cpu0);
        let idle = words(&[
            0xd503_207f, // wfi
            0x1400_0000, // b .
        ]);
        image[0x100..0x100 + idle.len()].copy_from_slice(&idle);

        let mut machine = Machine::new(MachineConfig {
            ram_size: 4 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 4,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        // Written for the per-instruction round-robin (and its 64-instruction poll gap).
        machine.set_cooperative_quantum(1);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        // Enough round-robin slices for both CPU_ON calls and for the secondaries to enter
        // their idle loops.
        assert!(matches!(
            machine.run(80),
            RunOutcome::BudgetExhausted { .. }
        ));
        assert_eq!(machine.vcpu_state(1), Some(VcpuState::On));
        assert_eq!(machine.vcpu_state(2), Some(VcpuState::On));
        assert_eq!(machine.vcpu_state(3), Some(VcpuState::Off));
        {
            let mut gic = machine.gic().lock().unwrap();
            for cpu in 0..4 {
                gic.write_icc_cpu(cpu, crate::gic::ICC_SRE_EL1, 1);
                gic.write_icc_cpu(cpu, crate::gic::ICC_PMR_EL1, 0xff);
                gic.write_icc_cpu(cpu, crate::gic::ICC_IGRPEN1_EL1, 1);
            }
            // CPU 1 uses the virtual timer (PPI 27), CPU 2 the physical timer (PPI 30).
            gic.write_redist_at(1, 0x10100, rox_devices::AccessSize::U32, 1 << 27);
            gic.write_redist_at(2, 0x10100, rox_devices::AccessSize::U32, 1 << 30);
        }
        let now = machine.system_counter();
        for (cpu, delta, ctl, cval) in [
            (
                1,
                40,
                crate::sysreg::CNTV_CTL_EL0,
                crate::sysreg::CNTV_CVAL_EL0,
            ),
            (
                2,
                120,
                crate::sysreg::CNTP_CTL_EL0,
                crate::sysreg::CNTP_CVAL_EL0,
            ),
        ] {
            let sysregs = machine.cpu_at_mut(cpu).unwrap().sysregs_mut();
            assert!(sysregs.write(ctl, 1));
            assert!(sysregs.write(cval, now + delta));
        }
        // CPU 1's virtual timer expires first; it is a private PPI, so only CPU 1 sees it.
        assert!(matches!(
            machine.run(60),
            RunOutcome::BudgetExhausted { .. }
        ));
        {
            let mut gic = machine.gic().lock().unwrap();
            assert_eq!(gic.pending_irq_cpu(1), Some(27));
            assert_eq!(gic.pending_irq_cpu(0), None);
            assert_eq!(gic.pending_irq_cpu(2), None);
            assert_eq!(gic.pending_irq_cpu(3), None);
            assert_eq!(gic.read_icc_cpu(1, crate::gic::ICC_IAR1_EL1), 27);
            gic.write_icc_cpu(1, crate::gic::ICC_EOIR1_EL1, 27);
        }
        // CPU 2's later physical compare value expires after another slice.
        assert!(matches!(
            machine.run(100),
            RunOutcome::BudgetExhausted { .. }
        ));
        let mut gic = machine.gic().lock().unwrap();
        assert_eq!(gic.pending_irq_cpu(2), Some(30));
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(3), None);
        assert_eq!(gic.read_icc_cpu(2, crate::gic::ICC_IAR1_EL1), 30);
    }

    #[test]
    fn vcpu_counts_one_to_four_build_matching_affinities_and_gic_frames() {
        assert!(
            MAX_VCPUS as u64 * crate::gic::GICR_FRAME_SIZE <= memmap::GICR_SIZE,
            "the GICR window must hold every supported redistributor frame"
        );
        for cpu_id in [0, 3] {
            for count in 1..=MAX_VCPUS as u32 {
                let machine = Machine::new(MachineConfig {
                    ram_size: 4 * 1024 * 1024,
                    cpu_id,
                    cpu_count: count,
                    execution: SmpExecution::Cooperative,
                })
                .unwrap();
                assert_eq!(machine.cpu_count(), count as usize);
                assert_eq!(machine.gic().lock().unwrap().cpu_count(), count as usize);
                for index in 0..count as usize {
                    let affinity = u64::from(cpu_id + index as u32);
                    assert_eq!(machine.cpu_affinity(index), Some(affinity));
                    assert_eq!(machine.gic().lock().unwrap().cpu_affinity(index), affinity);
                    assert_eq!(
                        machine.cpu_at(index).unwrap().sysregs().mpidr_el1(),
                        0x8000_0000 | affinity
                    );
                }
                // The device tree lists exactly this run of CPUs and marks the same boot CPU.
                let mut boot = machine;
                boot.boot(memmap::RAM_BASE).unwrap();
                let dtb = boot.dtb_addr();
                let mut header = [0u8; 8];
                boot.memory().read(dtb, &mut header).unwrap();
                let size = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
                let blob = boot.memory().ram().slice(dtb, size).unwrap().to_vec();
                for index in 0..count {
                    let node = format!("cpu@{}", cpu_id + index);
                    assert!(
                        blob.windows(node.len())
                            .any(|window| window == node.as_bytes()),
                        "DTB is missing {node}"
                    );
                }
            }
        }
        for count in [0, MAX_VCPUS as u32 + 1] {
            assert_eq!(
                Machine::new(MachineConfig {
                    ram_size: 4 * 1024 * 1024,
                    cpu_id: 0,
                    cpu_count: count,
                    execution: SmpExecution::Cooperative,
                })
                .unwrap_err(),
                MachineError::InvalidCpuCount(count)
            );
        }
    }

    #[test]
    fn psci_cpu_off_and_on_cycles_reach_every_secondary() {
        // CPU 0 starts three secondaries, waits until each has written its context id to the
        // flag block, starts CPU 2 a second time with a fresh context, then powers itself off.
        // CPU 2's second life overwrites flag 2 with 0x22 before it powers off, so the final
        // image proves both CPU_ON and the CPU_OFF -> CPU_ON transition worked.
        let mut image = vec![0u8; 0x300];
        let cpu0 = words(&[
            0xd2b0_8000, // 00 movz x0, #0x8400, lsl 16
            0xf280_0060, // 04 movk x0, #3 (CPU_ON)
            0xd280_0021, // 08 mov x1, #1
            0xd2a8_0002, // 0c movz x2, #0x4000, lsl 16
            0x9104_0042, // 10 add x2, x2, #0x100
            0xd280_0023, // 14 mov x3, #1
            0xd400_0002, // 18 hvc #0
            0xd2b0_8000, // 1c movz x0, #0x8400, lsl 16
            0xf280_0060, // 20 movk x0, #3 (CPU_ON)
            0xd280_0041, // 24 mov x1, #2
            0xd2a8_0002, // 28 movz x2, #0x4000, lsl 16
            0x9109_0042, // 2c add x2, x2, #0x240
            0xd280_0043, // 30 mov x3, #2
            0xd400_0002, // 34 hvc #0
            0xd2b0_8000, // 38 movz x0, #0x8400, lsl 16
            0xf280_0060, // 3c movk x0, #3 (CPU_ON)
            0xd280_0061, // 40 mov x1, #3
            0xd2a8_0002, // 44 movz x2, #0x4000, lsl 16
            0x910a_0042, // 48 add x2, x2, #0x280
            0xd280_0063, // 4c mov x3, #3
            0xd400_0002, // 50 hvc #0
            0xd2a8_0007, // 54 movz x7, #0x4000, lsl 16
            0x9140_04e7, // 58 add x7, x7, #0x1000
            0xf940_00e4, // 5c ldr x4, [x7]
            0xf940_04e5, // 60 ldr x5, [x7, #8]
            0xf940_08e6, // 64 ldr x6, [x7, #16]
            0x8b06_00a5, // 68 add x5, x5, x6
            0x8b05_0084, // 6c add x4, x4, x5
            0xf100_189f, // 70 cmp x4, #6
            0x54ff_ff41, // 74 b.ne -6 (back to the first load)
            0xd2b0_8000, // 78 movz x0, #0x8400, lsl 16
            0xf280_0060, // 7c movk x0, #3 (CPU_ON)
            0xd280_0041, // 80 mov x1, #2
            0xd2a8_0002, // 84 movz x2, #0x4000, lsl 16
            0x9109_0042, // 88 add x2, x2, #0x240
            0xd280_0443, // 8c mov x3, #0x22
            0xd400_0002, // 90 hvc #0
            0xd2b0_8000, // 94 movz x0, #0x8400, lsl 16
            0xf280_0040, // 98 movk x0, #2 (CPU_OFF)
            0xd400_0002, // 9c hvc #0
            0x1400_0000, // a0 b .
        ]);
        image[..cpu0.len()].copy_from_slice(&cpu0);
        // Each secondary stores its CPU_ON context id to its own flag, then powers off.
        let secondary = |str_offset: u32| {
            words(&[
                0xd2a8_0001, // movz x1, #0x4000, lsl 16
                0x9140_0421, // add x1, x1, #0x1000
                // STR (immediate) scales the 12-bit field by the access size.
                0xf900_0020 | ((str_offset / 8) << 10), // str x0, [x1, #str_offset]
                0xd2b0_8000,                            // movz x0, #0x8400, lsl 16
                0xf280_0040,                            // movk x0, #2 (CPU_OFF)
                0xd400_0002,                            // hvc #0
                0x1400_0000,                            // b .
            ])
        };
        for (entry, offset) in [(0x100, 0), (0x240, 8), (0x280, 16)] {
            image[entry..entry + secondary(offset).len()].copy_from_slice(&secondary(offset));
        }

        let mut machine = Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 4,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        // Pre-seed CPU 2's CPU interface so the CPU_OFF/CPU_ON resets are observable.
        {
            let mut gic = machine.gic().lock().unwrap();
            gic.write_icc_cpu(2, crate::gic::ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(2, crate::gic::ICC_IGRPEN1_EL1, 1);
            gic.write_icc_cpu(2, crate::gic::ICC_SRE_EL1, 1);
        }
        let outcome = machine.run(100_000);
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::AllCpusOff,
                    ..
                }
            ),
            "expected AllCpusOff, got {outcome:?}"
        );
        assert_eq!(
            machine
                .memory()
                .read_u64(memmap::RAM_BASE + 0x1000)
                .unwrap(),
            1
        );
        assert_eq!(
            machine
                .memory()
                .read_u64(memmap::RAM_BASE + 0x1008)
                .unwrap(),
            0x22,
            "CPU 2 must restart with the second CPU_ON context"
        );
        assert_eq!(
            machine
                .memory()
                .read_u64(memmap::RAM_BASE + 0x1010)
                .unwrap(),
            3
        );
        for index in 0..4 {
            assert_eq!(
                machine.vcpu_state(index),
                Some(VcpuState::Off),
                "vCPU {index} must be off after the cycle"
            );
        }
        assert_eq!(machine.online_cpu_count(), 0);
        // CPU_OFF resets the redistributor and CPU interface of each secondary. PMR resets
        // to 0xff (all priorities pass) while SRE and IGRPEN1 are disabled.
        let mut gic = machine.gic().lock().unwrap();
        for index in 1..4 {
            assert_eq!(gic.read_icc_cpu(index, crate::gic::ICC_SRE_EL1), 0);
            assert_eq!(gic.read_icc_cpu(index, crate::gic::ICC_PMR_EL1), 0xff);
            assert_eq!(gic.read_icc_cpu(index, crate::gic::ICC_IGRPEN1_EL1), 0);
            assert!(!gic.timer_enabled_cpu(index));
        }
    }

    #[test]
    fn psci_version_is_answered_and_execution_continues() {
        // movz x0, #0x8400, lsl #16 ; hvc #0 ; b .
        let image = words(&[0xd2b0_8000, 0xd400_0002, 0x1400_0000]);
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        let outcome = machine.run(4);
        assert_eq!(outcome, RunOutcome::BudgetExhausted { executed: 4 });
        assert_eq!(machine.cpu().state().xr(0), PSCI_VERSION_1_1);
    }

    #[test]
    fn unsupported_psci_and_svc_are_reported_with_pc() {
        // movz x0, #0x8400, lsl #16 ; movk x0, #0x7f ; hvc #0
        let image = words(&[0xd2b0_8000, 0xf280_0fe0, 0xd400_0002]);
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        assert_eq!(
            machine.run(8),
            RunOutcome::Trap {
                trap: SystemTrap::PsciUnsupported {
                    pc: memmap::RAM_BASE + 8,
                    function: 0x8400_007f
                },
                executed: 2
            }
        );

        // svc #0x42
        let image = words(&[0xd400_0841]);
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        assert_eq!(
            machine.run(8),
            RunOutcome::Trap {
                trap: SystemTrap::Svc {
                    pc: memmap::RAM_BASE,
                    imm: 0x42
                },
                executed: 0
            }
        );
    }

    #[test]
    fn budget_is_respected_on_an_infinite_loop() {
        let image = words(&[0x1400_0000]);
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        assert_eq!(
            machine.run(10),
            RunOutcome::BudgetExhausted { executed: 10 }
        );
        assert_eq!(machine.cpu().state().pc, memmap::RAM_BASE);
        assert_eq!(machine.executed(), 10);
    }

    #[test]
    fn dtb_is_placed_in_ram_with_valid_header() {
        let mut machine = new_machine(16 * 1024 * 1024);
        let dtb = machine.boot(memmap::RAM_BASE).unwrap();
        assert_eq!(dtb, memmap::ram_end(16 * 1024 * 1024) - memmap::DTB_RESERVE);
        let expected = fdt::virt_dtb(memmap::RAM_BASE, 16 * 1024 * 1024, 0);
        let mut header = [0u8; 8];
        machine.memory().read(dtb, &mut header).unwrap();
        assert_eq!(
            u32::from_be_bytes(header[0..4].try_into().unwrap()),
            0xd00d_feed
        );
        assert_eq!(
            u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize,
            expected.len()
        );
        let stored = machine
            .memory()
            .ram()
            .slice(dtb, expected.len())
            .unwrap()
            .to_vec();
        assert_eq!(stored, expected);
    }

    #[test]
    fn rejects_bad_ram_sizes() {
        assert_eq!(
            Machine::new(MachineConfig {
                ram_size: 1024,
                cpu_id: 0,
                cpu_count: 1,
                execution: SmpExecution::Cooperative,
            })
            .unwrap_err(),
            MachineError::InvalidRamSize(1024)
        );
        assert_eq!(
            Machine::new(MachineConfig {
                ram_size: memmap::MIN_RAM_SIZE + 1,
                cpu_id: 0,
                cpu_count: 1,
                execution: SmpExecution::Cooperative,
            })
            .unwrap_err(),
            MachineError::InvalidRamSize(memmap::MIN_RAM_SIZE + 1)
        );
    }

    fn synthetic_image(text_offset: u64) -> Vec<u8> {
        let mut bytes = vec![0u8; image::IMAGE_HEADER_SIZE];
        // b +0x40: skip the 64-byte header.
        bytes[0..4].copy_from_slice(&0x1400_0010u32.to_le_bytes());
        bytes[0x08..0x10].copy_from_slice(&text_offset.to_le_bytes());
        let size = (image::IMAGE_HEADER_SIZE + 12) as u64;
        bytes[0x10..0x18].copy_from_slice(&size.to_le_bytes());
        bytes[0x38..0x3c].copy_from_slice(&image::IMAGE_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&words(&[0xd2b0_8000, 0xf280_0100, 0xd400_0002]));
        bytes
    }

    #[test]
    fn pe_image_loads_at_two_mib() {
        let mut image = synthetic_image(0);
        image[0..2].copy_from_slice(b"MZ");
        image[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        image[0x40..0x44].copy_from_slice(b"PE\0\0");
        let mut machine = new_machine(64 * 1024 * 1024);
        let entry = machine.load_image(&image).unwrap();
        assert_eq!(entry, memmap::RAM_BASE + image::PE_LOAD_OFFSET);
        let mut magic = [0u8; 2];
        machine.memory().ram().read(entry, &mut magic).unwrap();
        assert_eq!(&magic, b"MZ");
    }

    #[test]
    fn image_loader_uses_text_offset() {
        let image = synthetic_image(0);
        let mut machine = new_machine(64 * 1024 * 1024);
        assert_eq!(machine.load_image(&image).unwrap(), memmap::RAM_BASE);

        let image = synthetic_image(0x20_0000);
        let mut machine = new_machine(64 * 1024 * 1024);
        assert_eq!(
            machine.load_image(&image).unwrap(),
            memmap::RAM_BASE + 0x20_0000
        );

        let mut bad = synthetic_image(0);
        bad[0x38] = 0;
        let mut machine = new_machine(64 * 1024 * 1024);
        assert_eq!(
            machine.load_image(&bad).unwrap_err(),
            LoadError::Image(ImageError::BadMagic)
        );
    }

    #[test]
    fn boot_image_loads_kernel_dtb_and_initrd() {
        let dir = std::env::temp_dir().join(format!("rox-system-image-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("Image");
        std::fs::write(&path, synthetic_image(0)).unwrap();

        let cmdline = "earlycon=pl011,0x09000000 console=ttyAMA0";
        let initrd = b"this is an initramfs";
        let mut machine = new_machine(64 * 1024 * 1024);
        let info = machine.boot_image(&path, Some(initrd), cmdline).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(info.entry, memmap::RAM_BASE);
        assert!(info.dtb >= memmap::RAM_BASE + memmap::IMAGE_DTB_OFFSET);
        assert_eq!(machine.cpu().state().pc, info.entry);
        assert_eq!(machine.cpu().state().xr(0), info.dtb);
        assert_eq!(
            machine.cpu().state().sp,
            memmap::ram_end(machine.config().ram_size)
        );

        let (start, end) = info.initrd.unwrap();
        assert_eq!(end - start, initrd.len() as u64);
        assert!(end <= info.dtb);
        assert_eq!(
            machine.memory().ram().slice(start, initrd.len()).unwrap(),
            initrd
        );

        // Read the DTB header and enough properties to prove the chosen node and memory node
        // were generated for this boot.
        let mut header = [0u8; 8];
        machine.memory().read(info.dtb, &mut header).unwrap();
        assert_eq!(
            u32::from_be_bytes(header[0..4].try_into().unwrap()),
            0xd00d_feed
        );
        let total = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
        let blob = machine
            .memory()
            .ram()
            .slice(info.dtb, total)
            .unwrap()
            .to_vec();
        assert!(blob.windows(cmdline.len()).any(|w| w == cmdline.as_bytes()));
        assert!(
            blob.windows(b"linux,initrd-start".len())
                .any(|w| w == b"linux,initrd-start")
        );
        assert!(
            blob.windows(b"memory@40000000".len())
                .any(|w| w == b"memory@40000000")
        );

        let outcome = machine.run(16);
        assert_eq!(
            outcome,
            RunOutcome::Exit {
                reason: ExitReason::PsciSystemOff,
                executed: 4
            }
        );
    }

    #[test]
    fn stage1_state_is_per_vcpu_and_ram_is_coherent() {
        const L0_A: u64 = memmap::RAM_BASE + 0x1_0000;
        const L1_A: u64 = memmap::RAM_BASE + 0x1_1000;
        const L2_A: u64 = memmap::RAM_BASE + 0x1_2000;
        const L3_A: u64 = memmap::RAM_BASE + 0x1_3000;
        const L0_B: u64 = memmap::RAM_BASE + 0x2_0000;
        const L1_B: u64 = memmap::RAM_BASE + 0x2_1000;
        const L2_B: u64 = memmap::RAM_BASE + 0x2_2000;
        const L3_B: u64 = memmap::RAM_BASE + 0x2_3000;
        const DATA_A: u64 = memmap::RAM_BASE + 0x3_0000;
        const DATA_B: u64 = memmap::RAM_BASE + 0x4_0000;
        const CODE: u64 = memmap::RAM_BASE + 0x5_0000;
        const AF: u64 = 1 << 10;
        const VA_DATA: u64 = 0x1000;
        const VA_CODE: u64 = 0x2000;

        let mut machine = Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 2,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        let entry = |page: u64| (page & 0x0000_ffff_ffff_f000) | AF | 0b11;
        {
            let ram = machine.memory_mut().ram_mut();
            for (l0, l1, l2, l3) in [(L0_A, L1_A, L2_A, L3_A), (L0_B, L1_B, L2_B, L3_B)] {
                put(ram, l0, l1 | 0b11);
                put(ram, l1, l2 | 0b11);
                put(ram, l2, l3 | 0b11);
            }
            put(ram, L3_A + 8, entry(DATA_A));
            put(ram, L3_A + 16, entry(CODE));
            put(ram, L3_B + 8, entry(DATA_B));
            put(ram, L3_B + 16, entry(CODE));
            ram.write(DATA_A, &0xaaaa_aaaau32.to_le_bytes()).unwrap();
            ram.write(DATA_B, &0xbbbb_bbbbu32.to_le_bytes()).unwrap();
        }
        for (index, l0) in [(0usize, L0_A), (1usize, L0_B)] {
            let cpu = machine.cpu_at_mut(index).unwrap();
            cpu.sysregs_mut().write(rox_a64::SysReg::SCTLR_EL1, 1);
            cpu.sysregs_mut().write(rox_a64::SysReg::TTBR0_EL1, l0);
            cpu.sysregs_mut()
                .write(rox_a64::SysReg::TCR_EL1, 16 | (5u64 << 32));
            cpu.sysregs_mut().write(crate::sysreg::MAIR_EL1, 0xff);
        }

        machine.sync_cpu_mmu(0);
        assert_eq!(machine.memory().read_u32(VA_DATA).unwrap(), 0xaaaa_aaaa);
        let epoch_a = machine.translation_epoch();
        machine.sync_cpu_mmu(1);
        assert_eq!(machine.memory().read_u32(VA_DATA).unwrap(), 0xbbbb_bbbb);
        assert!(machine.translation_epoch() > epoch_a);
        // Switching back restores CPU 0's regime; the shared page tables were not corrupted.
        machine.sync_cpu_mmu(0);
        assert_eq!(machine.memory().read_u32(VA_DATA).unwrap(), 0xaaaa_aaaa);

        // A store through CPU 0's kernel mapping is fetched through CPU 1's mapping.
        machine
            .memory_mut()
            .write_u32(VA_CODE, 0x1400_0000)
            .unwrap();
        machine.sync_cpu_mmu(1);
        assert_eq!(machine.memory().fetch(VA_CODE).unwrap(), 0x1400_0000);
    }

    fn put(ram: &crate::shared_ram::SharedRam, addr: u64, value: u64) {
        ram.write(addr, &value.to_le_bytes()).unwrap();
    }

    #[test]
    fn run_reports_data_abort_on_translation_fault() {
        // ldr x0, [x1] with x1 pointing at an unmapped virtual page.
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&words(&[0xf940_0020])).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        {
            let l0 = memmap::RAM_BASE + 0x1_0000;
            let l1 = memmap::RAM_BASE + 0x1_1000;
            let l2 = memmap::RAM_BASE + 0x1_2000;
            let l3 = memmap::RAM_BASE + 0x1_3000;
            let ram = machine.memory_mut().ram_mut();
            put(ram, l0, l1 | 0b11);
            put(ram, l1, l2 | 0b11); // VA 0x2000: L1 index 0
            put(ram, l1 + 8, l2 | 0b11); // VA 0x4000_0000: L1 index 1
            put(ram, l2, l3 | 0b11);
            put(
                ram,
                l3,
                (memmap::RAM_BASE & 0x0000_ffff_ffff_f000) | (1 << 10) | 0b11,
            );
        }
        {
            let sysregs = machine.cpu_mut().sysregs_mut();
            sysregs.write(rox_a64::SysReg::SCTLR_EL1, 1);
            sysregs.write(rox_a64::SysReg::TTBR0_EL1, memmap::RAM_BASE + 0x1_0000);
            sysregs.write(rox_a64::SysReg::TCR_EL1, 16 | (5u64 << 32));
            sysregs.write(crate::sysreg::MAIR_EL1, 0xff);
        }
        let vector = memmap::RAM_BASE + 0x800;
        machine
            .load_raw_at(vector + 0x200, &words(&[0x1400_0000]))
            .unwrap();
        machine
            .cpu_mut()
            .sysregs_mut()
            .write(crate::sysreg::VBAR_EL1, vector);
        machine.cpu_mut().state_mut().set_xr(1, 0x2000);
        machine.sync_mmu();
        let outcome = machine.run(1);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().state().pc, vector + 0x200);
        assert_eq!(machine.cpu().sysregs().far_el1(), 0x2000);
        assert_eq!(machine.cpu().sysregs().esr_el1() >> 26, 0x25);
        assert_eq!(machine.cpu().sysregs().esr_el1() & 0x3f, 0x07);
    }

    #[test]
    fn run_reports_instruction_abort_on_translation_fault() {
        let mut machine = new_machine(4 * 1024 * 1024);
        machine.load_raw(&words(&[0x1400_0000])).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        // Enable translation with TTBR0/TCR still zero: the first fetch must fault.
        let vector = memmap::RAM_BASE + 0x800;
        machine
            .load_raw_at(vector + 0x200, &words(&[0x1400_0000]))
            .unwrap();
        machine
            .cpu_mut()
            .sysregs_mut()
            .write(rox_a64::SysReg::SCTLR_EL1, 1);
        machine
            .cpu_mut()
            .sysregs_mut()
            .write(crate::sysreg::VBAR_EL1, vector);
        machine.sync_mmu();
        let outcome = machine.run(1);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().state().pc, vector + 0x200);
        assert_eq!(machine.cpu().sysregs().far_el1(), memmap::RAM_BASE);
        assert_eq!(machine.cpu().sysregs().esr_el1() >> 26, 0x21);
    }

    const HELLO_ASM: &str = r#"
    .section .text
    .global _start
_start:
    // CurrentEL must be EL1 (0b0100).
    mrs x5, currentel
    ldr x6, =0x40001000
    str x5, [x6]
    mrs x5, sctlr_el1
    str x5, [x6, #8]
    mrs x5, cntfrq_el0
    str x5, [x6, #16]

    // UARTEN | TXE | RXE.
    ldr x1, =0x09000000
    mov w2, #0x301
    str w2, [x1, #0x30]
    // 8N1, FIFO enabled.
    mov w2, #0x70
    str w2, [x1, #0x2c]

    adr x3, msg
1:
    ldrb w4, [x3], #1
    cbz w4, 2f
    strb w4, [x1]
    b 1b
2:
    // PSCI SYSTEM_OFF.
    movz x0, #0x8400, lsl 16
    movk x0, #0x0008
    hvc #0
3:
    b 3b
msg:
    .asciz "hello from EL1\n"
"#;

    const VIRTIO_SCAN_ASM: &str = r#"
    .section .text
    .global _start
_start:
    ldr x7, =0x09000000
    mov w2, #0x301
    str w2, [x7, #0x30]
    mov w2, #0x70
    str w2, [x7, #0x2c]

    ldr x1, =0x0a000000
    mov x2, #32
    ldr w5, =0x74726976
    ldr w6, =2
1:
    ldr w3, [x1]
    cmp w3, w5
    b.ne 3f
    ldr w3, [x1, #4]
    cmp w3, w6
    b.ne 3f
    add x1, x1, #0x200
    subs x2, x2, #1
    b.ne 1b
    adr x3, ok
    b 4f
3:
    adr x3, bad
4:
    ldrb w4, [x3], #1
    cbz w4, 5f
    strb w4, [x7]
    b 4b
5:
    movz x0, #0x8400, lsl 16
    movk x0, #0x0008
    hvc #0
6:
    b 6b
ok:
    .asciz "VIRTIO_OK\n"
bad:
    .asciz "VIRTIO_BAD\n"
"#;

    const LINKER_SCRIPT: &str = r#"
ENTRY(_start)
SECTIONS {
  . = 0x40000000;
  .text : { *(.text*) }
  .rodata : { *(.rodata*) }
  .data : { *(.data*) }
  .bss : { *(.bss*) *(COMMON) }
}
"#;

    fn push_cpio_hex(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(format!("{value:08X}").as_bytes());
    }

    fn push_cpio_entry(
        out: &mut Vec<u8>,
        ino: u32,
        name: &str,
        mode: u32,
        data: &[u8],
        rdev: (u32, u32),
    ) {
        let namesize = name.len() as u32 + 1;
        out.extend_from_slice(b"070701");
        for value in [
            ino,
            mode,
            0,
            0,
            if mode & 0o170000 == 0o040000 { 2 } else { 1 },
            0,
            data.len() as u32,
            0,
            0,
            rdev.0,
            rdev.1,
            namesize,
            0,
        ] {
            push_cpio_hex(out, value);
        }
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        out.extend_from_slice(data);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }

    /// Build a minimal newc initramfs with dynamic Alpine busybox and a console device node.
    ///
    /// Returns None when the checked-in rootfs is unavailable, so the boot test can skip on a
    /// machine without the fixtures instead of failing.
    fn minimal_initramfs(rootfs: &std::path::Path) -> Option<Vec<u8>> {
        let busybox = std::fs::read(rootfs.join("bin/busybox")).ok()?;
        let loader = std::fs::read(rootfs.join("lib/ld-musl-aarch64.so.1")).ok()?;
        let init = b"#!/bin/sh\nPATH=/bin\necho SYSTEM_SHELL_OK\nexec /bin/sh -i\n";
        let mut archive = Vec::new();
        let mut ino = 1u32;
        let mut entry = |name: &str, mode: u32, data: &[u8], rdev: (u32, u32)| {
            push_cpio_entry(&mut archive, ino, name, mode, data, rdev);
            ino += 1;
        };
        entry(".", 0o040755, b"", (0, 0));
        entry("dev", 0o040755, b"", (0, 0));
        // /dev/console: char 5:1, the kernel opens it as stdin/stdout/stderr for /init.
        entry("dev/console", 0o020600, b"", (5, 1));
        entry("dev/null", 0o020666, b"", (1, 3));
        entry("bin", 0o040755, b"", (0, 0));
        entry("bin/busybox", 0o100755, &busybox, (0, 0));
        entry("bin/sh", 0o120777, b"busybox", (0, 0));
        entry("lib", 0o040755, b"", (0, 0));
        entry("lib/ld-musl-aarch64.so.1", 0o100755, &loader, (0, 0));
        entry("init", 0o100755, init, (0, 0));
        entry("TRAILER!!!", 0, b"", (0, 0));
        Some(archive)
    }

    #[test]
    fn minimal_initramfs_shell_reads_console_input() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
        let image_path = root.join("images/Image");
        let Some(initrd) = minimal_initramfs(&root.join("rootfs")) else {
            eprintln!(
                "skipping minimal_initramfs_shell_reads_console_input: testdata/rootfs missing"
            );
            return;
        };
        if !image_path.is_file() {
            eprintln!(
                "skipping minimal_initramfs_shell_reads_console_input: {} missing",
                image_path.display()
            );
            return;
        }

        let mut machine = new_machine(512 * 1024 * 1024);
        machine
            .boot_image(&image_path, Some(&initrd), DEFAULT_IMAGE_CMDLINE)
            .expect("boot minimal initramfs");
        let budget = std::env::var("ROX_SHELL_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1_500_000_000u64);
        let chunk = std::env::var("ROX_SHELL_CHUNK")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(5_000_000u64);
        let command = b"echo ROX_INPUT_OK\n/bin/busybox poweroff -f\n";
        let mut sent = false;
        let mut next_report = 100_000_000u64;
        let outcome = loop {
            let outcome = machine.run(chunk);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            if std::env::var_os("ROX_SHELL_DIAG").is_some() && machine.executed() >= next_report {
                let (cr, ris, mis, rx) = match machine.uart() {
                    Some(uart) => (
                        uart.cr(),
                        uart.raw_status(),
                        uart.masked_status(),
                        uart.rx_enabled(),
                    ),
                    None => (0, 0, 0, false),
                };
                eprintln!(
                    "shell boot step={} lines={} marker={} sent={} pending={} cr={cr:#x} rx={rx} ris={ris:#x} mis={mis:#x} tail={:?}",
                    machine.executed(),
                    output.lines().count(),
                    output.contains("SYSTEM_SHELL_OK"),
                    sent,
                    machine.console_input_pending(),
                    output.lines().last().unwrap_or("")
                );
                if let Ok(()) = std::fs::write("/tmp/rox-shell-console.log", &output) {
                    // Best-effort diagnostics for the long boot.
                }
                next_report = next_report.saturating_add(100_000_000);
            }
            if !sent && output.contains("SYSTEM_SHELL_OK") {
                eprintln!(
                    "minimal shell marker at step={} cr={:#x} rx={}",
                    machine.executed(),
                    machine.uart().map(|uart| uart.cr()).unwrap_or(0),
                    machine
                        .uart()
                        .map(|uart| uart.rx_enabled())
                        .unwrap_or(false)
                );
                assert_eq!(machine.push_console_input(command), command.len());
                sent = true;
            }
            if outcome.is_exit() {
                break outcome;
            }
            if let Some(trap) = outcome.trap() {
                panic!(
                    "shell boot stopped on {trap:?} after {} steps",
                    machine.executed()
                );
            }
            if machine.executed() >= budget {
                let tail: Vec<&str> = output.lines().rev().take(12).collect();
                panic!(
                    "shell boot did not shut down within {budget} steps (sent={sent}); tail: {:?}",
                    tail.iter().rev().collect::<Vec<_>>()
                );
            }
        };
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        assert!(
            output.contains("SYSTEM_SHELL_OK"),
            "init script did not run; output lines: {}",
            output.lines().count()
        );
        assert!(
            sent,
            "test never observed the init marker to feed console input"
        );
        assert!(
            output.contains("ROX_INPUT_OK"),
            "shell did not execute the injected command; console tail: {:?}",
            output.lines().rev().take(20).collect::<Vec<_>>()
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected busybox poweroff to reach PSCI SYSTEM_OFF, got {outcome:?}"
        );
        eprintln!(
            "console-shell: {} steps, {} lines",
            outcome.executed(),
            output.lines().count()
        );
    }

    #[test]
    fn real_linux_image_earlycon_boot() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image_path = root.join("Image");
        let initrd_path = std::env::var_os("ROX_INITRD")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("initramfs-virt"));
        if !image_path.is_file() || !initrd_path.is_file() {
            eprintln!(
                "skipping real_linux_image_earlycon_boot: {} or {} missing",
                image_path.display(),
                initrd_path.display()
            );
            return;
        }
        let initrd = std::fs::read(&initrd_path).unwrap();
        let mut machine = new_machine(512 * 1024 * 1024);
        let cmdline = std::env::var("ROX_BOOT_CMDLINE").unwrap_or_else(|_| {
            "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps".into()
        });
        let info = machine
            .boot_image(&image_path, Some(&initrd), &cmdline)
            .expect("boot_image");
        eprintln!(
            "real Image: entry={:#x} dtb={:#x} initrd={:?} sp={:#x}",
            info.entry,
            info.dtb,
            info.initrd,
            machine.cpu().state().sp
        );
        // Verify the generated DTB really carries the isolation opt-out before running.
        let mut dtb_header = [0u8; 8];
        machine.memory().read(info.dtb, &mut dtb_header).unwrap();
        let dtb_size = u32::from_be_bytes(dtb_header[4..8].try_into().unwrap()) as usize;
        let dtb_blob = machine
            .memory()
            .ram()
            .slice(info.dtb, dtb_size)
            .unwrap()
            .to_vec();
        let has_kpti_off = dtb_blob
            .windows(b"kpti=off".len())
            .any(|w| w == b"kpti=off");
        eprintln!("real Image DTB bootargs contains kpti=off: {has_kpti_off}");
        assert!(has_kpti_off, "DTB /chosen/bootargs must contain kpti=off");

        // The S executor reaches earlycon, SMP, GICv3/arch_timer and several seconds of
        // driver init with periodic timer IRQs. Keep this as a boot gate: those console
        // milestones must appear, and the stop reason is printed for the next slice.
        let budget = std::env::var("ROX_BOOT_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(150_000_000);
        eprintln!("real Image budget: {budget}");
        let outcome = machine.run(budget);
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        eprintln!(
            "real Image outcome: {outcome:?} lines={}",
            output.lines().count()
        );
        if std::env::var_os("ROX_BOOT_DIAG").is_some() {
            let _ = std::fs::write("/tmp/rox-console.log", &output);
            for line in output
                .lines()
                .rev()
                .take(15)
                .collect::<Vec<_>>()
                .iter()
                .rev()
            {
                eprintln!("TAIL {line}");
            }
        }
        if std::env::var_os("ROX_BOOT_DIAG").is_some() {
            let tcr = machine.cpu().sysregs().tcr_el1();
            eprintln!(
                "DIAG tcr={tcr:#x} t0sz={} t1sz={} tg0={} tg1={} ips={} ttbr1={:#x} tpidr1={:#x} mpidr={:#x}",
                tcr & 0x3f,
                (tcr >> 16) & 0x3f,
                (tcr >> 14) & 3,
                (tcr >> 30) & 3,
                (tcr >> 32) & 7,
                machine.cpu().sysregs().ttbr1_el1(),
                machine.cpu().sysregs().tpidr_el1(),
                machine.cpu().sysregs().mpidr_el1(),
            );
            let mem = machine.memory().mmu_config();
            eprintln!(
                "DIAG mem tcr={:#x} t0sz={} t1sz={} ttbr0={:#x} ttbr1={:#x}",
                mem.tcr,
                mem.tcr & 0x3f,
                (mem.tcr >> 16) & 0x3f,
                mem.ttbr0,
                mem.ttbr1,
            );
            let table = machine.cpu().sysregs().ttbr1_el1() & 0x0000_ffff_ffff_f000;
            let mut entry = [0u8; 8];
            let _ = machine.memory().ram().read(table, &mut entry);
            eprintln!("DIAG L0[0]@{table:#x} = {:#x}", u64::from_le_bytes(entry));
            let _ = machine.memory().ram().read(table + 511 * 8, &mut entry);
            eprintln!(
                "DIAG L0[511]@{:#x} = {:#x}",
                table + 511 * 8,
                u64::from_le_bytes(entry)
            );
            let far = 0xffff_8002_5e35_8240u64;
            let l0_index = (far >> 39) & 0x1ff;
            let _ = machine
                .memory()
                .ram()
                .read(table + l0_index * 8, &mut entry);
            eprintln!(
                "DIAG L0[{l0_index}]@{:#x} = {:#x} for far={far:#x}",
                table + l0_index * 8,
                u64::from_le_bytes(entry)
            );
        }
        for line in output.lines().filter(|line| {
            line.contains("isolation")
                || line.contains("KPTI")
                || line.contains("mitigation")
                || line.contains("Spectre")
        }) {
            eprintln!("BOOT: {line}");
        }
        if std::env::var_os("ROX_BOOT_FULL").is_some() {
            for line in output.lines() {
                eprintln!("FULL {line}");
            }
        }
        for (index, line) in output.lines().take(20).enumerate() {
            eprintln!("console[{}]: {}", index + 1, line);
        }
        assert!(
            output.contains("Booting Linux"),
            "expected Linux earlycon output, got {} bytes",
            output.len()
        );
        assert!(
            output.contains("GICv3:"),
            "expected GICv3 init output, got {} bytes",
            output.len()
        );
        assert!(
            output.contains("arch_timer: cp15 timer"),
            "expected arch_timer init output, got {} bytes",
            output.len()
        );
        assert!(
            output.lines().count() >= 20,
            "expected at least 20 console lines, got {}",
            output.lines().count()
        );
        assert!(
            !output.contains("Wrong magic"),
            "virtio-mmio slots must expose a valid magic value; console tail: {:?}",
            output.lines().rev().take(10).collect::<Vec<_>>()
        );
    }

    /// Boot an SMP-capable arm64 Image with a two-CPU device tree and verify that Linux
    /// brings the secondary online.
    ///
    /// The generated DTB advertises two PSCI CPUs; CPU 1 starts through the machine's
    /// `CPU_ON` path, programs its own GIC redistributor/CPU interface and arch_timer, and
    /// reports back through the shared console. Both vCPUs run without an unhandled trap.
    #[test]
    fn smp_two_vcpus_boot_linux_secondary() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image_path = std::env::var_os("ROX_SMP_IMAGE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("Image"));
        let initrd_path = std::env::var_os("ROX_SMP_INITRD")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("initramfs-virt"));
        if !image_path.is_file() || !initrd_path.is_file() {
            eprintln!(
                "skipping smp_two_vcpus_boot_linux_secondary: {} or {} missing",
                image_path.display(),
                initrd_path.display()
            );
            return;
        }
        let initrd = std::fs::read(&initrd_path).unwrap();
        let mut machine = Machine::new(MachineConfig {
            ram_size: 512 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 2,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        let cmdline = std::env::var("ROX_SMP_CMDLINE").unwrap_or_else(|_| {
            "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps".into()
        });
        let info = machine
            .boot_image(&image_path, Some(&initrd), &cmdline)
            .expect("boot SMP Image");
        eprintln!(
            "SMP Image: entry={:#x} dtb={:#x} cpus={} secondary_pc={:#x}",
            info.entry,
            info.dtb,
            machine.cpu_count(),
            machine.cpu_at(1).unwrap().state().pc
        );
        let budget = std::env::var("ROX_SMP_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(400_000_000u64);
        let chunk = 25_000_000u64;
        let mut seen_secondary = false;
        let mut next_report = 50_000_000u64;
        let outcome = loop {
            let outcome = machine.run(chunk);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            if std::env::var_os("ROX_SMP_DIAG").is_some() && machine.executed() >= next_report {
                eprintln!(
                    "SMP boot step={} lines={} online={} tail={:?}",
                    machine.executed(),
                    output.lines().count(),
                    machine.online_cpu_count(),
                    output.lines().last().unwrap_or("")
                );
                let _ = std::fs::write("/tmp/rox-smp-console.log", &output);
                next_report = next_report.saturating_add(50_000_000);
            }
            if !seen_secondary
                && (output.contains("Brought up 2 CPUs")
                    || output.contains("CPU1: Booted secondary processor")
                    || output.contains("CPU1 booted"))
            {
                seen_secondary = true;
                eprintln!(
                    "secondary online after {} steps, {} lines",
                    machine.executed(),
                    output.lines().count()
                );
                break outcome;
            }
            if outcome.is_exit() {
                break outcome;
            }
            if let Some(trap) = outcome.trap() {
                panic!(
                    "SMP boot stopped on {trap:?} after {} steps; tail: {:?}",
                    machine.executed(),
                    output.lines().rev().take(20).collect::<Vec<_>>()
                );
            }
            if machine.executed() >= budget {
                panic!(
                    "SMP boot did not bring up CPU 1 within {budget} steps; online={} tail: {:?}",
                    machine.online_cpu_count(),
                    output.lines().rev().take(25).collect::<Vec<_>>()
                );
            }
        };
        // Let both vCPUs run through early driver init/idle. Any unhandled trap here would
        // mean the secondary's GIC/timer/MMU context was not independent after all.
        if !outcome.is_exit() {
            let outcome = machine.run(20_000_000);
            if let Some(trap) = outcome.trap() {
                panic!(
                    "SMP idle run stopped on {trap:?} after {} steps",
                    machine.executed()
                );
            }
        }
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        assert!(
            seen_secondary,
            "Linux never reported the secondary CPU; output: {:?}",
            output.lines().rev().take(20).collect::<Vec<_>>()
        );
        assert!(
            output.contains("Brought up 2 CPUs")
                || output.contains("CPU1: Booted secondary processor")
                || output.contains("CPU1 booted"),
            "missing SMP boot evidence"
        );
        assert_eq!(machine.vcpu_state(1), Some(VcpuState::On));
        assert!(matches!(
            outcome,
            RunOutcome::BudgetExhausted { .. } | RunOutcome::Exit { .. }
        ));
        eprintln!(
            "SMP boot OK: {} steps, {} console lines",
            machine.executed(),
            output.lines().count()
        );
    }

    /// Boot an SMP-capable arm64 Image with a four-CPU device tree and require every
    /// secondary to come online.
    ///
    /// This is the scaling half of the two-vCPU test: the DTB lists CPUs 0..=3, the boot
    /// CPU starts CPU 2 and CPU 3 through PSCI `CPU_ON`, and each secondary programs its
    /// own GIC redistributor/CPU interface and arch_timer. The test then lets all four
    /// vCPUs run through early driver init and idle and fails on any unhandled trap.
    #[test]
    fn smp_four_vcpus_boot_linux_secondaries() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image_path = std::env::var_os("ROX_SMP_IMAGE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("Image"));
        let initrd_path = std::env::var_os("ROX_SMP_INITRD")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("initramfs-virt"));
        if !image_path.is_file() || !initrd_path.is_file() {
            eprintln!(
                "skipping smp_four_vcpus_boot_linux_secondaries: {} or {} missing",
                image_path.display(),
                initrd_path.display()
            );
            return;
        }
        let initrd = std::fs::read(&initrd_path).unwrap();
        let mut machine = Machine::new(MachineConfig {
            ram_size: 512 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 4,
            execution: SmpExecution::Cooperative,
        })
        .unwrap();
        let cmdline = std::env::var("ROX_SMP_CMDLINE").unwrap_or_else(|_| {
            "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps".into()
        });
        let info = machine
            .boot_image(&image_path, Some(&initrd), &cmdline)
            .expect("boot 4-vCPU Image");
        eprintln!(
            "SMP4 Image: entry={:#x} dtb={:#x} cpus={} secondary_pcs={:#x},{:#x}",
            info.entry,
            info.dtb,
            machine.cpu_count(),
            machine.cpu_at(2).unwrap().state().pc,
            machine.cpu_at(3).unwrap().state().pc
        );
        let budget = std::env::var("ROX_SMP4_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(800_000_000u64);
        let chunk = 25_000_000u64;
        let mut next_report = 50_000_000u64;
        let outcome = loop {
            let outcome = machine.run(chunk);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            if std::env::var_os("ROX_SMP_DIAG").is_some() && machine.executed() >= next_report {
                eprintln!(
                    "SMP4 boot step={} lines={} online={} tail={:?}",
                    machine.executed(),
                    output.lines().count(),
                    machine.online_cpu_count(),
                    output.lines().last().unwrap_or("")
                );
                let _ = std::fs::write("/tmp/rox-smp4-console.log", &output);
                next_report = next_report.saturating_add(50_000_000);
            }
            let all_online = output.contains("CPU2: Booted secondary processor")
                && output.contains("CPU3: Booted secondary processor")
                && (output.contains("Brought up 1 node, 4 CPUs")
                    || output.contains("Brought up 4 CPUs"));
            if all_online {
                break outcome;
            }
            if outcome.is_exit() {
                break outcome;
            }
            if let Some(trap) = outcome.trap() {
                panic!(
                    "SMP4 boot stopped on {trap:?} after {} steps; tail: {:?}",
                    machine.executed(),
                    output.lines().rev().take(20).collect::<Vec<_>>()
                );
            }
            if machine.executed() >= budget {
                panic!(
                    "SMP4 boot did not bring up all four CPUs within {budget} steps; online={} tail: {:?}",
                    machine.online_cpu_count(),
                    output.lines().rev().take(25).collect::<Vec<_>>()
                );
            }
        };
        // Let all four vCPUs run through early driver init/idle. Any unhandled trap here would
        // mean a secondary's GIC/timer/MMU context was not independent after all.
        if !outcome.is_exit() {
            let outcome = machine.run(30_000_000);
            if let Some(trap) = outcome.trap() {
                panic!(
                    "SMP4 idle run stopped on {trap:?} after {} steps",
                    machine.executed()
                );
            }
        }
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        assert!(
            output.contains("CPU2: Booted secondary processor"),
            "CPU 2 never reported online; tail: {:?}",
            output.lines().rev().take(25).collect::<Vec<_>>()
        );
        assert!(
            output.contains("CPU3: Booted secondary processor"),
            "CPU 3 never reported online; tail: {:?}",
            output.lines().rev().take(25).collect::<Vec<_>>()
        );
        assert!(
            output.contains("Brought up 1 node, 4 CPUs") || output.contains("Brought up 4 CPUs"),
            "missing four-CPU bring-up evidence; tail: {:?}",
            output.lines().rev().take(25).collect::<Vec<_>>()
        );
        assert!(
            output.contains("SMP: Total of 4 processors activated"),
            "kernel did not activate all four processors; tail: {:?}",
            output.lines().rev().take(25).collect::<Vec<_>>()
        );
        for index in 0..4 {
            assert_eq!(
                machine.vcpu_state(index),
                Some(VcpuState::On),
                "vCPU {index} is not online"
            );
        }
        for (needle, what) in [
            ("Internal error", "kernel internal error"),
            ("Unable to handle kernel", "kernel page fault"),
            ("Kernel panic", "kernel panic"),
            ("WARNING:", "kernel warning"),
            ("Call trace", "kernel call trace"),
        ] {
            assert!(
                !output.contains(needle),
                "{what} during SMP4 boot: {:?}",
                output.lines().rev().take(30).collect::<Vec<_>>()
            );
        }
        assert!(matches!(
            outcome,
            RunOutcome::BudgetExhausted { .. } | RunOutcome::Exit { .. }
        ));
        for line in output.lines().filter(|line| {
            line.contains("Booted secondary processor")
                || line.contains("Brought up")
                || line.contains("smp:")
                || line.contains("GICv3:")
                || line.contains("arch_timer:")
        }) {
            eprintln!("SMP4 evidence: {line}");
        }
        if std::env::var_os("ROX_SMP_DIAG").is_some() {
            let _ = std::fs::write("/tmp/rox-smp4-console.log", &output);
        }
        eprintln!(
            "SMP4 boot OK: {} steps, {} console lines",
            machine.executed(),
            output.lines().count()
        );
    }

    /// Full Alpine initramfs + an empty virtio disk: init must reach its emergency shell,
    /// report no virtio magic errors, execute a command typed over the PL011 and power off.
    ///
    /// Ignored by default because a full Alpine boot is about 3 billion interpreted
    /// instructions. Run it with:
    ///   cargo test -p rox-system --lib alpine_initramfs_empty_disk_is_interactive -- --ignored --nocapture
    #[test]
    #[ignore = "long: needs ~3B steps for the full Alpine initramfs"]
    fn alpine_initramfs_empty_disk_is_interactive() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image_path = root.join("Image");
        let initrd_path = std::env::var_os("ROX_INITRD")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("initramfs-virt"));
        if !image_path.is_file() || !initrd_path.is_file() {
            eprintln!(
                "skipping alpine_initramfs_empty_disk_is_interactive: {} or {} missing",
                image_path.display(),
                initrd_path.display()
            );
            return;
        }
        let initrd = std::fs::read(&initrd_path).unwrap();
        let dir = std::env::temp_dir().join(format!("rox-alpine-disk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let disk = dir.join("empty.img");
        std::fs::write(&disk, []).unwrap();

        let mut machine = new_machine(512 * 1024 * 1024);
        if std::env::var_os("ROX_ALPINE_NO_DISK").is_some() {
            assert_eq!(machine.block_capacity_sectors(), None);
        } else {
            assert_eq!(machine.attach_block_file(&disk).unwrap(), 0);
        }
        machine
            .boot_image(&image_path, Some(&initrd), DEFAULT_IMAGE_CMDLINE)
            .expect("boot full Alpine initramfs");
        let budget = std::env::var("ROX_ALPINE_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(4_000_000_000u64);
        let chunk = 50_000_000u64;
        let mut sent = false;
        let mut shell_seen = false;
        let mut next_report = 500_000_000u64;
        let outcome = loop {
            let outcome = machine.run(chunk);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            if std::env::var_os("ROX_ALPINE_DIAG").is_some() && machine.executed() >= next_report {
                eprintln!(
                    "alpine boot step={} lines={} shell_seen={shell_seen} sent={sent} tail={:?}",
                    machine.executed(),
                    output.lines().count(),
                    output.lines().last().unwrap_or("")
                );
                let _ = std::fs::write("/tmp/rox-alpine-console.log", &output);
                next_report = next_report.saturating_add(500_000_000);
            }
            if !shell_seen
                && (output.contains("emergency recovery shell")
                    || output.contains("initramfs emergency recovery shell"))
            {
                shell_seen = true;
                eprintln!(
                    "alpine shell reached after {} steps, {} lines",
                    machine.executed(),
                    output.lines().count()
                );
            }
            if shell_seen && !sent && output.contains("~ #") {
                let command = b"echo FULL_INPUT_OK\n/bin/busybox poweroff -f\n";
                assert_eq!(machine.push_console_input(command), command.len());
                sent = true;
            }
            if outcome.is_exit() {
                break outcome;
            }
            if let Some(trap) = outcome.trap() {
                panic!(
                    "full Alpine boot stopped on {trap:?} after {} steps",
                    machine.executed()
                );
            }
            if machine.executed() >= budget {
                panic!(
                    "full Alpine boot did not reach a poweroff within {budget} steps                      (shell_seen={shell_seen} sent={sent}); tail: {:?}",
                    output.lines().rev().take(25).collect::<Vec<_>>()
                );
            }
        };
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        assert!(shell_seen, "never observed the Alpine emergency shell");
        assert!(sent, "never fed input to the Alpine shell prompt");
        assert!(
            output.contains("FULL_INPUT_OK"),
            "Alpine shell did not execute the injected command; tail: {:?}",
            output.lines().rev().take(25).collect::<Vec<_>>()
        );
        assert!(
            !output.contains("Wrong magic"),
            "virtio-mmio slots must expose a valid magic value"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF after the shell command, got {outcome:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Full Alpine userspace from a real ext4 root filesystem on virtio-mmio slot 0.
    ///
    /// The image is built from `testdata/rootfs` with `mke2fs -d` (see
    /// [`crate::rootfs`] and `tools/system-rootfs.sh`) and attached as `/dev/vda`. The kernel
    /// is Alpine's standard ISO kernel (`vmlinuz-virt`), whose initramfs carries the
    /// `virtio_blk`, `virtio_mmio` and `ext4` modules; the pinned netboot 6.6.134 initramfs
    /// does not carry `ext4`. This fixture keeps a custom `/init` that mounts `/dev/vda`
    /// directly so the ext4 path has a fast gate; the unmodified stock init is covered by
    /// [`tests::alpine_stock_initramfs_boots_ext4_rootfs`], which has to pay for
    /// `nlplug-findfs`'s serialized `mdev` coldplug queue. It boots `init=/bin/sh` from the
    /// mounted root, types commands over the PL011 and asserts that `/etc/alpine-release` and
    /// `/proc/mounts` come from the disk.
    ///
    /// Ignored by default because a full userspace boot is billions of interpreted
    /// instructions. Run it with:
    ///
    /// ```text
    /// ROX_ROOTFS_KERNEL=testdata/images/Image-6.6.121 \
    /// ROX_ROOTFS_INITRD=testdata/images/initramfs-rootfs-6.6.121 \
    ///   cargo test -p rox-system --lib alpine_ext4_rootfs_boots_userspace -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "long: boots a full Alpine rootfs from an ext4 virtio disk"]
    fn alpine_ext4_rootfs_boots_userspace() {
        let testdata = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
        let rootfs = testdata.join("rootfs");
        let kernel_path = std::env::var_os("ROX_ROOTFS_KERNEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| testdata.join("images/Image-6.6.121"));
        let initrd_path = std::env::var_os("ROX_ROOTFS_INITRD")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| testdata.join("images/initramfs-rootfs-6.6.121"));
        if !rootfs.is_dir() || !kernel_path.is_file() || !initrd_path.is_file() {
            eprintln!(
                "skipping alpine_ext4_rootfs_boots_userspace: need {} and {}; run tools/system-rootfs.sh",
                kernel_path.display(),
                initrd_path.display()
            );
            return;
        }

        let temp = std::env::temp_dir().join(format!("rox-rootfs-boot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        std::fs::create_dir_all(&temp).unwrap();
        let requested_image = std::env::var_os("ROX_ROOTFS_IMAGE").map(std::path::PathBuf::from);
        let image_path = requested_image
            .clone()
            .unwrap_or_else(|| temp.join("rootfs.ext4"));
        let rebuild = std::env::var_os("ROX_ROOTFS_REBUILD").is_some();
        let image = if image_path.is_file() && !rebuild {
            crate::rootfs::verify_ext4_image(&image_path).expect("verify ext4 rootfs image")
        } else {
            eprintln!("building ext4 rootfs image at {}", image_path.display());
            crate::rootfs::Ext4ImageSpec::for_rootfs(&rootfs)
                .expect("rootfs image spec")
                .build(&image_path)
                .expect("build ext4 rootfs image")
        };
        assert_eq!(image.block_size, crate::rootfs::EXT4_BLOCK_SIZE);

        let initrd = std::fs::read(&initrd_path).unwrap();
        let mut machine = new_machine(512 * 1024 * 1024);
        assert_eq!(
            machine.attach_block_file(&image_path).unwrap(),
            image.size_bytes / 512,
            "virtio-blk capacity must match the ext4 image"
        );
        let cmdline = std::env::var("ROX_ROOTFS_CMDLINE").unwrap_or_else(|_| {
            "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps root=/dev/vda rw rootfstype=ext4 init=/bin/sh".into()
        });
        let info = machine
            .boot_image(&kernel_path, Some(&initrd), &cmdline)
            .expect("boot Alpine kernel with ext4 rootfs");
        eprintln!(
            "rootfs boot: kernel={} initrd={} entry={:#x} dtb={:#x} disk={} bytes",
            kernel_path.display(),
            initrd_path.display(),
            info.entry,
            info.dtb,
            image.size_bytes
        );

        // The DTB must carry the root= command line, not just the kernel's built-in one.
        let mut dtb_header = [0u8; 8];
        machine.memory().read(info.dtb, &mut dtb_header).unwrap();
        let dtb_size = u32::from_be_bytes(dtb_header[4..8].try_into().unwrap()) as usize;
        let dtb = machine
            .memory()
            .ram()
            .slice(info.dtb, dtb_size)
            .unwrap()
            .to_vec();
        assert!(
            dtb.windows(b"root=/dev/vda".len())
                .any(|window| window == b"root=/dev/vda"),
            "DTB /chosen/bootargs must contain root=/dev/vda"
        );
        assert!(
            dtb.windows(b"rootfstype=ext4".len())
                .any(|window| window == b"rootfstype=ext4"),
            "DTB /chosen/bootargs must contain rootfstype=ext4"
        );

        // Provenance checks that only the real minirootfs can satisfy: the initramfs has no
        // /etc/alpine-release, and /proc/mounts shows the ext4 root mounted from /dev/vda.
        let command = b"echo ROX_ROOTFS_OK; cat /etc/alpine-release; grep ' / ' /proc/mounts; cat /etc/hostname; /bin/busybox poweroff -f\n";
        let budget = std::env::var("ROX_ROOTFS_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(6_000_000_000u64);
        let chunk = std::env::var("ROX_ROOTFS_CHUNK")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(50_000_000u64);
        let mut sent = false;
        let mut next_report = 250_000_000u64;
        let outcome = loop {
            let outcome = machine.run(chunk);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            if std::env::var_os("ROX_ROOTFS_DIAG").is_some() && machine.executed() >= next_report {
                eprintln!(
                    "rootfs boot step={} lines={} sent={sent} tail={:?}",
                    machine.executed(),
                    output.lines().count(),
                    output.lines().last().unwrap_or("")
                );
                let _ = std::fs::write("/tmp/rox-rootfs-console.log", &output);
                next_report = next_report.saturating_add(250_000_000);
            }
            if !sent
                && (output.contains("Mounting root: ok.") || output.contains("ROX_ROOTFS_MOUNTED"))
            {
                eprintln!(
                    "root filesystem mounted after {} steps, {} lines; typing command",
                    machine.executed(),
                    output.lines().count()
                );
                assert_eq!(machine.push_console_input(command), command.len());
                sent = true;
            }
            if outcome.is_exit() {
                break outcome;
            }
            if let Some(trap) = outcome.trap() {
                let tail: Vec<&str> = output.lines().rev().take(20).collect();
                panic!(
                    "rootfs boot stopped on {trap:?} after {} steps; tail: {:?}",
                    machine.executed(),
                    tail.iter().rev().collect::<Vec<_>>()
                );
            }
            if machine.executed() >= budget {
                let tail: Vec<&str> = output.lines().rev().take(25).collect();
                panic!(
                    "rootfs boot did not reach poweroff within {budget} steps (sent={sent}); tail: {:?}",
                    tail.iter().rev().collect::<Vec<_>>()
                );
            }
        };
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        let _ = std::fs::write("/tmp/rox-rootfs-console.log", &output);
        assert!(sent, "never observed the root filesystem being mounted");
        assert!(
            output.contains("ROX_ROOTFS_OK"),
            "rootfs shell did not execute the injected command; tail: {:?}",
            output.lines().rev().take(25).collect::<Vec<_>>()
        );
        assert!(
            output.contains("3.20.9"),
            "/etc/alpine-release was not read from the ext4 rootfs"
        );
        assert!(
            output.contains(" / ext4 "),
            "root is not an ext4 mount; tail: {:?}",
            output.lines().rev().take(25).collect::<Vec<_>>()
        );
        assert!(
            output.contains("/dev/vda") || output.contains("/dev/root"),
            "root mount does not name the virtio block device"
        );
        assert!(
            !output.contains("Wrong magic"),
            "virtio-mmio slots must expose a valid magic value"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF after poweroff, got {outcome:?}"
        );
        eprintln!(
            "rootfs boot OK: {} steps, {} console lines",
            outcome.executed(),
            output.lines().count()
        );
        let _ = std::fs::remove_dir_all(&temp);
    }

    /// The unmodified Alpine ISO initramfs must find the ext4 disk through the stock
    /// `nlplug-findfs` coldplug path and switch to the real root filesystem.
    ///
    /// This is the path that the custom-init fixture in `tools/system-rootfs.sh` bypasses.
    /// The stock init loads only `ext4`, `loop`, `squashfs` and `simpledrm`;
    /// `nlplug-findfs` coldplugs `/sys/bus` and `/sys/class`, autoloads `virtio_mmio` and
    /// `virtio_blk` from the virtio-mmio OF modalias, and then drains its serialized
    /// `mdev` queue before the `vda` add event reaches `searchdev`. On a 512 MiB
    /// single-vCPU machine under the interpreter that queue costs about 2.3 billion
    /// instructions, so this test needs a larger budget than the custom-init fixture; it
    /// is not waiting on a missing uevent.
    ///
    /// Ignored by default because it is a ~20 minute interpreted boot. Run it with:
    ///
    /// ```text
    /// cargo test -p rox-system --lib alpine_stock_initramfs_boots_ext4_rootfs -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "long: stock Alpine initramfs coldplug + ext4 boot is ~2.4B steps"]
    fn alpine_stock_initramfs_boots_ext4_rootfs() {
        let testdata = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
        let rootfs = testdata.join("rootfs");
        let kernel_path = std::env::var_os("ROX_ROOTFS_KERNEL")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| testdata.join("images/Image-6.6.121"));
        let initrd_path = std::env::var_os("ROX_STOCK_INITRD")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| testdata.join("images/initramfs-virt-6.6.121"));
        if !rootfs.is_dir() || !kernel_path.is_file() || !initrd_path.is_file() {
            eprintln!(
                "skipping alpine_stock_initramfs_boots_ext4_rootfs: need {} and {}; run tools/system-rootfs.sh",
                kernel_path.display(),
                initrd_path.display()
            );
            return;
        }

        let temp = std::env::temp_dir().join(format!("rox-stock-rootfs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        std::fs::create_dir_all(&temp).unwrap();
        let requested_image = std::env::var_os("ROX_ROOTFS_IMAGE").map(std::path::PathBuf::from);
        let image_path = requested_image
            .clone()
            .unwrap_or_else(|| temp.join("rootfs.ext4"));
        let rebuild = std::env::var_os("ROX_ROOTFS_REBUILD").is_some();
        let image = if image_path.is_file() && !rebuild {
            crate::rootfs::verify_ext4_image(&image_path).expect("verify ext4 rootfs image")
        } else {
            eprintln!("building ext4 rootfs image at {}", image_path.display());
            crate::rootfs::Ext4ImageSpec::for_rootfs(&rootfs)
                .expect("rootfs image spec")
                .build(&image_path)
                .expect("build ext4 rootfs image")
        };
        assert_eq!(image.block_size, crate::rootfs::EXT4_BLOCK_SIZE);

        let initrd = std::fs::read(&initrd_path).unwrap();
        let mut machine = new_machine(512 * 1024 * 1024);
        assert_eq!(
            machine.attach_block_file(&image_path).unwrap(),
            image.size_bytes / 512,
            "virtio-blk capacity must match the ext4 image"
        );
        let cmdline = std::env::var("ROX_ROOTFS_CMDLINE").unwrap_or_else(|_| {
            "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps root=/dev/vda rw rootfstype=ext4 init=/bin/sh".into()
        });
        let info = machine
            .boot_image(&kernel_path, Some(&initrd), &cmdline)
            .expect("boot Alpine kernel with the stock initramfs");
        eprintln!(
            "stock init boot: kernel={} initrd={} entry={:#x} dtb={:#x} disk={} bytes",
            kernel_path.display(),
            initrd_path.display(),
            info.entry,
            info.dtb,
            image.size_bytes
        );

        // The stock initramfs carries no /etc/alpine-release and knows nothing about the
        // ROX markers; the command below must therefore run on the ext4 disk, after
        // nlplug-findfs autoloaded virtio_mmio/virtio_blk and switch_root ran.
        let command = b"echo ROX_STOCK_ROOTFS_OK; cat /etc/alpine-release; grep ' / ' /proc/mounts; /bin/busybox poweroff -f\n";
        let budget = std::env::var("ROX_STOCK_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(3_500_000_000u64);
        let chunk = std::env::var("ROX_ROOTFS_CHUNK")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(50_000_000u64);
        let mut sent = false;
        let mut init_seen = false;
        let mut next_report = 250_000_000u64;
        let outcome = loop {
            let outcome = machine.run(chunk);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            if !init_seen && output.contains("Alpine Init 3.10.1-r0") {
                init_seen = true;
                eprintln!(
                    "stock Alpine init started after {} steps, {} lines",
                    machine.executed(),
                    output.lines().count()
                );
            }
            if std::env::var_os("ROX_STOCK_DIAG").is_some() && machine.executed() >= next_report {
                eprintln!(
                    "stock init boot step={} lines={} sent={sent} tail={:?}",
                    machine.executed(),
                    output.lines().count(),
                    output.lines().last().unwrap_or("")
                );
                let _ = std::fs::write("/tmp/rox-stock-init-console.log", &output);
                next_report = next_report.saturating_add(250_000_000);
            }
            if !sent && output.contains("Mounting root: ok.") {
                assert!(
                    !output.contains("ROX_INIT_LOADING_MODULES"),
                    "the stock initramfs must not be replaced by the custom /init fixture"
                );
                eprintln!(
                    "stock nlplug-findfs mounted the ext4 root after {} steps, {} lines; typing command",
                    machine.executed(),
                    output.lines().count()
                );
                assert_eq!(machine.push_console_input(command), command.len());
                sent = true;
            }
            if outcome.is_exit() {
                break outcome;
            }
            if let Some(trap) = outcome.trap() {
                let tail: Vec<&str> = output.lines().rev().take(20).collect();
                panic!(
                    "stock init boot stopped on {trap:?} after {} steps; tail: {:?}",
                    machine.executed(),
                    tail.iter().rev().collect::<Vec<_>>()
                );
            }
            if machine.executed() >= budget {
                let tail: Vec<&str> = output.lines().rev().take(30).collect();
                panic!(
                    "stock init boot did not reach poweroff within {budget} steps (sent={sent}); tail: {:?}",
                    tail.iter().rev().collect::<Vec<_>>()
                );
            }
        };
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        let _ = std::fs::write("/tmp/rox-stock-init-console.log", &output);
        assert!(init_seen, "the stock Alpine /init never ran");
        assert!(
            !output.contains("ROX_INIT_LOADING_MODULES"),
            "the custom init script must not be used"
        );
        assert!(
            output.contains("Mounting root: ok."),
            "stock init did not mount the root filesystem; tail: {:?}",
            output.lines().rev().take(30).collect::<Vec<_>>()
        );
        assert!(
            output.contains("virtio_blk virtio0: [vda]"),
            "nlplug-findfs did not autoload virtio_blk; tail: {:?}",
            output.lines().rev().take(30).collect::<Vec<_>>()
        );
        assert!(sent, "never observed the stock init mounting root");
        assert!(
            output.contains("ROX_STOCK_ROOTFS_OK"),
            "the shell on the ext4 root did not execute the injected command; tail: {:?}",
            output.lines().rev().take(30).collect::<Vec<_>>()
        );
        assert!(
            output.contains("3.20.9"),
            "/etc/alpine-release was not read from the ext4 rootfs"
        );
        assert!(
            output.contains(" / ext4 "),
            "root is not an ext4 mount; tail: {:?}",
            output.lines().rev().take(30).collect::<Vec<_>>()
        );
        assert!(
            output.contains("/dev/vda"),
            "root mount does not name the virtio block device"
        );
        assert!(
            !output.contains("Wrong magic"),
            "virtio-mmio slots must expose a valid magic value"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF after poweroff, got {outcome:?}"
        );
        eprintln!(
            "stock init rootfs OK: {} steps, {} console lines",
            outcome.executed(),
            output.lines().count()
        );
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn data_abort_enters_sync_vector() {
        let mut machine = new_machine(4 * 1024 * 1024);
        let vector = memmap::RAM_BASE + 0x800;
        // mov x0,#1 ; movz x1,#0x2000,lsl #16 ; str x0,[x1]
        machine
            .load_raw(&words(&[0xd280_0020, 0xd2a4_0001, 0xf900_0020]))
            .unwrap();
        let resume = memmap::RAM_BASE + 0x100;
        machine.load_raw_at(resume, &words(&[0x1400_0000])).unwrap();
        // Vector handler: set ELR_EL1 to the continuation and ERET back to EL1.
        machine
            .load_raw_at(
                vector + 0x200,
                &words(&[0xd2a8_0000, 0xf280_2000, 0xd518_4020, 0xd69f_03e0]),
            )
            .unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        machine
            .cpu_mut()
            .sysregs_mut()
            .write(crate::sysreg::VBAR_EL1, vector);
        let outcome = machine.run(12);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().state().pc, resume);
        assert_eq!(machine.cpu().sysregs().esr_el1() >> 26, 0x25);
        assert_eq!(machine.cpu().sysregs().far_el1(), 0x2000_0000);
        assert_eq!(machine.cpu().sysregs().elr_el1(), resume);
        assert_eq!(machine.cpu().el(), 1);
    }

    #[test]
    fn irq_entry_publishes_el1_before_vector_fetch() {
        // A vector page that is EL1-executable but not EL0-executable (UXN). The first fetch
        // after an IRQ entry must already use EL1 permissions; otherwise it takes a bogus
        // same-EL instruction abort and, in Linux, ends up in _printk with SP_EL0 still
        // holding the user stack pointer.
        let mut machine = new_machine(4 * 1024 * 1024);
        const PAGE: u64 = 0x0000_ffff_ffff_f000;
        const AF: u64 = 1 << 10;
        const AP_USER: u64 = 1 << 6;
        const UXN: u64 = 1 << 54;
        const USER_CODE: u64 = 0x4000_0000;
        const VECTOR: u64 = 0x4000_1000;
        const L0: u64 = 0x4000_2000;
        const L1: u64 = 0x4000_3000;
        const L2: u64 = 0x4000_4000;
        const L3: u64 = 0x4000_5000;

        {
            let ram = machine.memory_mut().ram_mut();
            put(ram, L0, L1 | 0b11);
            // 0x4000_0000 sits at L1 index 1 (bits 38:30).
            put(ram, L1 + 8, L2 | 0b11);
            put(ram, L2, L3 | 0b11);
            // User code page: EL0 and EL1 executable.
            put(ram, L3, (USER_CODE & PAGE) | AF | AP_USER | 0b11);
            // Vector page: EL1 executable, UXN set, so an EL0-permission fetch must fault.
            put(ram, L3 + 8, (VECTOR & PAGE) | AF | AP_USER | UXN | 0b11);
            ram.write(USER_CODE, &0x1400_0000u32.to_le_bytes()).unwrap(); // b .
            ram.write(VECTOR + 0x480, &0xd280_0020u32.to_le_bytes())
                .unwrap(); // mov x0, #1
            ram.write(VECTOR + 0x484, &0x1400_0000u32.to_le_bytes())
                .unwrap(); // b .
        }

        // Enable and assert PPI 30 through the GIC, then enter EL0 with IRQs unmasked.
        machine
            .memory_mut()
            .write_u32(memmap::GICD_BASE + 0x100, 1 << 30)
            .unwrap();
        {
            let mut gic = machine.gic().lock().unwrap();
            gic.write_icc(crate::gic::ICC_PMR_EL1, 0xff);
            gic.write_icc(crate::gic::ICC_IGRPEN1_EL1, 1);
            gic.assert_irq(30);
        }
        {
            let cpu = machine.cpu_mut();
            cpu.sysregs_mut().write(rox_a64::SysReg::TTBR0_EL1, L0);
            cpu.sysregs_mut()
                .write(rox_a64::SysReg::TCR_EL1, 16 | (5u64 << 32));
            cpu.sysregs_mut().write(crate::sysreg::MAIR_EL1, 0xff);
            cpu.sysregs_mut().write(rox_a64::SysReg::SCTLR_EL1, 1);
            cpu.sysregs_mut().write(crate::sysreg::VBAR_EL1, VECTOR);
            cpu.sysregs_mut().write(rox_a64::SysReg::DAIF, 0);
            cpu.sysregs_mut().write(rox_a64::SysReg::SPSEL, 0);
            cpu.sysregs_mut().set_sp_el1(0x4010_0000);
            cpu.state_mut().sp = 0x4010_0000;
            cpu.state_mut().pc = USER_CODE;
            cpu.set_el(0);
        }
        machine.sync_mmu();

        let outcome = machine.run(1);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().el(), 1);
        assert_eq!(
            machine.cpu().sysregs().elr_el1(),
            USER_CODE,
            "IRQ must resume at the interrupted EL0 PC"
        );
        assert_eq!(
            machine.cpu().state().pc,
            VECTOR + 0x484,
            "the vector instruction must execute at EL1, not fault with EL0 permissions"
        );
        assert_eq!(machine.cpu().state().xr(0), 1);
        assert_eq!(machine.executed(), 1);
    }

    #[test]
    fn lower_el_data_abort_uses_lower_vector_and_sp_el0() {
        let mut machine = new_machine(4 * 1024 * 1024);
        let vector = memmap::RAM_BASE + 0x800;
        let el1_sp = memmap::RAM_BASE + 0x3000;
        let el0_sp = memmap::RAM_BASE + 0x2000;
        machine
            .load_raw(&words(&[0xd280_0020, 0xd2a4_0001, 0xf900_0020]))
            .unwrap();
        machine
            .load_raw_at(vector + 0x400, &words(&[0x1400_0000]))
            .unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        let cpu = machine.cpu_mut();
        cpu.sysregs_mut().write(crate::sysreg::VBAR_EL1, vector);
        cpu.sysregs_mut().set_sp_el1(el1_sp);
        cpu.sysregs_mut().write(crate::sysreg::SP_EL0, el0_sp);
        cpu.state_mut().sp = el0_sp;
        cpu.set_el(0);
        let outcome = machine.run(5);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().state().pc, vector + 0x400);
        assert_eq!(machine.cpu().sysregs().esr_el1() >> 26, 0x24);
        assert_eq!(machine.cpu().el(), 1);
        assert_eq!(machine.cpu().state().sp, el1_sp);
        assert_eq!(machine.cpu().sysregs().sp_el0(), el0_sp);
    }

    #[test]
    fn lower_el_instruction_abort_uses_ec_0x20() {
        let mut machine = new_machine(4 * 1024 * 1024);
        let vector = memmap::RAM_BASE + 0x800;
        machine
            .load_raw_at(vector + 0x400, &words(&[0x1400_0000]))
            .unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        machine
            .cpu_mut()
            .sysregs_mut()
            .write(crate::sysreg::VBAR_EL1, vector);
        machine.cpu_mut().set_el(0);
        machine.cpu_mut().state_mut().pc = 0xffff_f000;
        machine.sync_mmu();
        let outcome = machine.run(1);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().sysregs().esr_el1() >> 26, 0x20);
        assert_eq!(machine.cpu().state().pc, vector + 0x400);
    }

    #[test]
    fn el0_eret_and_svc_enter_lower_el_vector() {
        let mut machine = new_machine(4 * 1024 * 1024);
        let user = memmap::RAM_BASE + 0x100;
        let vector = memmap::RAM_BASE + 0x800;
        let el1_sp = memmap::RAM_BASE + 0x3000;
        let el0_sp = memmap::RAM_BASE + 0x2000;
        machine.load_raw_at(user, &words(&[0xd400_0841])).unwrap(); // svc #0x42
        // Vector table slots: +0x400 is the lower-EL synchronous entry; branch to self.
        machine
            .load_raw_at(vector + 0x400, &words(&[0x1400_0000]))
            .unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        machine
            .load_raw_at(memmap::RAM_BASE, &words(&[0xd69f_03e0]))
            .unwrap(); // eret
        let cpu = machine.cpu_mut();
        cpu.sysregs_mut().write(crate::sysreg::VBAR_EL1, vector);
        cpu.sysregs_mut().write(crate::sysreg::SPSR_EL1, 0); // EL0t
        cpu.sysregs_mut().write(crate::sysreg::ELR_EL1, user);
        cpu.sysregs_mut().write(crate::sysreg::SP_EL0, el0_sp);
        cpu.sysregs_mut().set_sp_el1(el1_sp);
        cpu.state_mut().sp = el1_sp;
        cpu.state_mut().pc = memmap::RAM_BASE;

        let outcome = machine.run(10);
        assert!(matches!(outcome, RunOutcome::BudgetExhausted { .. }));
        assert_eq!(machine.cpu().el(), 1);
        assert_eq!(machine.cpu().state().pc, vector + 0x400);
        assert_eq!(machine.cpu().sysregs().esr_el1() >> 26, 0x15);
        assert_eq!(machine.cpu().sysregs().elr_el1(), user + 4);
        assert_eq!(machine.cpu().sysregs().spsr_el1() & 3, 0);
        assert_eq!(machine.cpu().sysregs().sp_el0(), el0_sp);
        assert_eq!(machine.cpu().state().sp, el1_sp);
    }

    #[test]
    fn bare_metal_hello_writes_uart_and_shuts_down() {
        let gcc = "aarch64-linux-gnu-gcc";
        if std::process::Command::new(gcc)
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping bare_metal_hello_writes_uart_and_shuts_down: {gcc} not found");
            return;
        }

        let dir = std::env::temp_dir().join(format!("rox-system-hello-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("payload.S"), HELLO_ASM).unwrap();
        std::fs::write(dir.join("link.ld"), LINKER_SCRIPT).unwrap();
        let output = std::process::Command::new(gcc)
            .current_dir(&dir)
            .args([
                "-nostdlib",
                "-static",
                "-Wl,--build-id=none",
                "-T",
                "link.ld",
                "-o",
                "payload.elf",
                "payload.S",
            ])
            .output()
            .unwrap();
        if !output.status.success() {
            panic!(
                "aarch64-linux-gnu-gcc failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let elf = std::fs::read(dir.join("payload.elf")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let mut machine = new_machine(16 * 1024 * 1024);
        let entry = machine.load_elf(&elf).unwrap();
        assert_eq!(entry, memmap::RAM_BASE, "linker script entry");
        let _dtb = machine.boot(entry).unwrap();
        let outcome = machine.run(1_000);
        assert_eq!(
            outcome,
            RunOutcome::Exit {
                reason: ExitReason::PsciSystemOff,
                executed: outcome.executed()
            },
            "payload should shut down through PSCI"
        );
        assert_eq!(machine.uart_output(), b"hello from EL1\n");

        // The payload recorded what the system-mode shim reported.
        assert_eq!(
            machine.memory().read_u64(0x4000_1000).unwrap(),
            4,
            "CurrentEL"
        );
        assert_eq!(
            machine.memory().read_u64(0x4000_1008).unwrap(),
            0,
            "SCTLR_EL1.M must be off by default"
        );
        assert_eq!(
            machine.memory().read_u64(0x4000_1010).unwrap(),
            62_500_000,
            "CNTFRQ_EL0"
        );
        assert!(outcome.executed() > 50, "instruction count should advance");
        assert!(!machine.mmu_enabled());
    }

    fn assemble_payload(name: &str, source: &str) -> Option<Vec<u8>> {
        let gcc = "aarch64-linux-gnu-gcc";
        if std::process::Command::new(gcc)
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping {name}: {gcc} not found");
            return None;
        }
        let dir = std::env::temp_dir().join(format!("rox-system-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("payload.S"), source).unwrap();
        std::fs::write(dir.join("link.ld"), LINKER_SCRIPT).unwrap();
        let output = std::process::Command::new(gcc)
            .current_dir(&dir)
            .args([
                "-nostdlib",
                "-static",
                "-Wl,--build-id=none",
                "-T",
                "link.ld",
                "-o",
                "payload.elf",
                "payload.S",
            ])
            .output()
            .unwrap();
        if !output.status.success() {
            panic!(
                "aarch64-linux-gnu-gcc failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let elf = std::fs::read(dir.join("payload.elf")).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        Some(elf)
    }

    #[test]
    fn bare_metal_guest_sees_valid_virtio_mmio_headers() {
        let Some(elf) = assemble_payload("virtio-scan", VIRTIO_SCAN_ASM) else {
            return;
        };
        let mut machine = new_machine(16 * 1024 * 1024);
        let entry = machine.load_elf(&elf).unwrap();
        machine.boot(entry).unwrap();
        let outcome = machine.run(10_000);
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "virtio scan should shut down through PSCI, got {outcome:?}"
        );
        assert_eq!(
            machine.uart_output(),
            b"VIRTIO_OK\n",
            "all 32 virtio-mmio slots must expose magic 0x74726976 and version 2"
        );
    }

    fn host_threaded_machine(ram_size: u64, cpu_count: u32) -> Machine {
        Machine::new(MachineConfig {
            ram_size,
            cpu_id: 0,
            cpu_count,
            execution: SmpExecution::HostThreads,
        })
        .unwrap()
    }

    /// A 2-vCPU guest: CPU 0 starts CPU 1 and CPU 2, both secondaries write a disjoint
    /// shared-RAM flag and raise an SGI at a distinct redistributor, then CPU 0 waits for both
    /// flags and powers the machine off. It exercises PSCI, the shared GIC lock and shared RAM
    /// from three host threads at once.
    fn parallel_sgi_image() -> Vec<u8> {
        let mut image = vec![0u8; 0x400];
        let cpu0 = words(&[
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3 (CPU_ON)
            0xd280_0021, // mov x1, #1
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0x9104_0042, // add x2, x2, #0x100
            0xd280_0003, // mov x3, #0
            0xd400_0002, // hvc #0
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3 (CPU_ON)
            0xd280_0041, // mov x1, #2
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0x9105_0042, // add x2, x2, #0x140
            0xd280_0003, // mov x3, #0
            0xd400_0002, // hvc #0
            0xd2a8_0007, // movz x7, #0x4000, lsl 16
            0x910c_00e7, // add x7, x7, #0x300
            0xf940_00e4, // ldr x4, [x7]
            0xf940_04e5, // ldr x5, [x7, #8]
            0x8b05_0086, // add x6, x4, x5
            0xf100_0cdf, // cmp x6, #3
            0x54ff_ff81, // b.ne -4 (back to the first load)
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0100, // movk x0, #8 (SYSTEM_OFF)
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        image[..cpu0.len()].copy_from_slice(&cpu0);
        let secondary = |offset: u32, value: u32, sgi: u32| {
            words(&[
                0xd2a8_0003,                         // movz x3, #0x4000, lsl 16
                0x910c_4063,                         // add x3, x3, #0x310
                0xf940_0064, // ldr x4, [x3]      (wait for the host's go word)
                0xb4ff_ffe4, // cbz x4, -1
                0xd2a0_a000, // movz x0, #0x0500, lsl 16
                0xf280_0000 | (sgi << 5), // movk x0, #sgi
                0xd518_cba0, // msr ICC_SGI1R_EL1, x0
                0xd2a8_0001, // movz x1, #0x4000, lsl 16
                0x9100_0000 | (offset << 10) | 0x21, // add x1, x1, #offset
                0xd280_0000 | (value << 5) | 2, // mov x2, #value
                0xf900_0022, // str x2, [x1]
                0x1400_0000, // b .
            ])
        };
        for (entry, offset, value, sgi) in [(0x100, 0x300, 1, 4), (0x140, 0x308, 2, 8)] {
            image[entry..entry + 12 * 4].copy_from_slice(&secondary(offset, value, sgi));
        }
        image
    }

    /// Step until every secondary has applied its PSCI CPU_ON, so the host programs the GIC
    /// after the redistributor resets (a CPU_ON resets the target's redistributor).
    fn bring_secondaries_online(machine: &mut Machine) {
        for _ in 0..10_000 {
            let pending = (0..machine.cpu_count())
                .any(|index| machine.vcpu_state(index) == Some(VcpuState::OnPending));
            if !pending {
                return;
            }
            machine.run(64);
        }
        panic!("secondaries never applied their PSCI CPU_ON");
    }

    fn enable_parallel_sgi_targets(machine: &Machine) {
        let mut gic = machine.gic().lock().unwrap();
        for cpu in 0..4 {
            gic.write_icc_cpu(cpu, crate::gic::ICC_SRE_EL1, 1);
            gic.write_icc_cpu(cpu, crate::gic::ICC_PMR_EL1, 0xff);
            gic.write_icc_cpu(cpu, crate::gic::ICC_IGRPEN1_EL1, 1);
            gic.write_redist_at(cpu, 0x10100, rox_devices::AccessSize::U32, 1 << 5);
        }
    }

    #[test]
    fn parallel_host_threads_single_vcpu_matches_cooperative() {
        let image = words(&[
            0xd2a8_0001, // movz x1, #0x4000, lsl 16
            0xd282_4682, // movz x2, #0x1234
            0xf900_0422, // str x2, [x1, #8]
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0100, // movk x0, #8 (SYSTEM_OFF)
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        let mut cooperative = new_machine(4 * 1024 * 1024);
        cooperative.load_raw(&image).unwrap();
        cooperative.boot(memmap::RAM_BASE).unwrap();
        let cooperative_outcome = cooperative.run(100);

        let mut threaded = host_threaded_machine(4 * 1024 * 1024, 1);
        threaded.load_raw(&image).unwrap();
        threaded.boot(memmap::RAM_BASE).unwrap();
        let threaded_outcome = threaded.run(100);

        assert_eq!(threaded.execution(), SmpExecution::HostThreads);
        assert_eq!(threaded_outcome, cooperative_outcome);
        assert_eq!(
            threaded.memory().read_u64(memmap::RAM_BASE + 8).unwrap(),
            0x1234
        );
        assert_eq!(
            threaded.cpu().state().xr(2),
            cooperative.cpu().state().xr(2)
        );
    }

    /// Run the parallel SGI boot, optionally through the system JIT.
    fn parallel_sgi_boot(jit: bool) {
        let image = parallel_sgi_image();
        let mut machine = host_threaded_machine(8 * 1024 * 1024, 4);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        if jit {
            assert!(machine.enable_system_jit(), "host-thread JIT must enable");
        }
        // Phase 1: bring the secondaries online. PSCI CPU_ON resets a redistributor, so the
        // host must program the SGI target state after this phase, then release the go word.
        let phase1 = machine.run(2_000);
        assert!(
            matches!(phase1, RunOutcome::BudgetExhausted { .. }),
            "secondaries did not reach their wait loop: {phase1:?}"
        );
        bring_secondaries_online(&mut machine);
        enable_parallel_sgi_targets(&machine);
        machine
            .memory_mut()
            .write_u32(memmap::RAM_BASE + 0x310, 1)
            .unwrap();
        // Generous budget: host-thread scheduling can interleave the vCPUs differently under
        // load, and the guest still reaches SYSTEM_OFF long before this cap.
        let outcome = machine.run(200_000_000);
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected SYSTEM_OFF from the parallel boot, got {outcome:?} diag={:?}",
            {
                let gic = machine.gic().lock().unwrap();
                (0..machine.cpu_count())
                    .map(|i| {
                        let cpu = machine.cpu_at(i).unwrap();
                        (
                            i,
                            machine.vcpu_state(i),
                            cpu.state().pc,
                            cpu.state().xr(4),
                            cpu.state().xr(5),
                            cpu.state().xr(3),
                            gic.pending_irq_cpu(i),
                            cpu.sysregs().far_el1(),
                            cpu.sysregs().esr_el1(),
                            cpu.sysregs().elr_el1(),
                        )
                    })
                    .collect::<Vec<_>>()
            }
        );
        assert_eq!(
            machine.memory().read_u64(memmap::RAM_BASE + 0x300).unwrap(),
            1,
            "CPU 1 must publish its shared-RAM flag"
        );
        assert_eq!(
            machine.memory().read_u64(memmap::RAM_BASE + 0x308).unwrap(),
            2,
            "CPU 2 must publish its shared-RAM flag"
        );
        assert_eq!(machine.vcpu_state(1), Some(VcpuState::On));
        assert_eq!(machine.vcpu_state(2), Some(VcpuState::On));
        let gic = machine.gic().lock().unwrap();
        assert_eq!(gic.pending_irq_cpu(2), Some(5), "CPU 1's SGI reaches CPU 2");
        assert_eq!(gic.pending_irq_cpu(3), Some(5), "CPU 2's SGI reaches CPU 3");
        assert_eq!(gic.pending_irq_cpu(0), None);
        assert_eq!(gic.pending_irq_cpu(1), None);
        if jit {
            let stats = machine.system_jit_stats().unwrap();
            assert!(stats.blocks_run > 0, "JIT never ran: {stats:?}");
            assert!(
                stats.blocks_translated > 0,
                "JIT translated no block: {stats:?}"
            );
        }
    }

    #[test]
    fn parallel_host_threads_boot_and_serialize_gic_access() {
        parallel_sgi_boot(false);
    }

    /// The same four-vCPU guest through the system JIT on the host-thread backend: each vCPU
    /// has its own translator and block map, while the shared code cache and patch path are
    /// serialised by the dispatcher mutex.
    #[test]
    fn parallel_host_threads_boot_with_system_jit() {
        parallel_sgi_boot(true);
    }

    #[test]
    fn parallel_host_threads_repeated_runs_keep_guest_state() {
        // The machine lock serializes every guest access, so repeated runs may interleave the
        // vCPUs differently but must never lose a shared-RAM write or deliver an SGI to the
        // wrong redistributor. This is the data-race regression test for the chosen model.
        for run in 0..6 {
            let image = parallel_sgi_image();
            let mut machine = host_threaded_machine(8 * 1024 * 1024, 4);
            machine.load_raw(&image).unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            let phase1 = machine.run(2_000);
            assert!(
                matches!(phase1, RunOutcome::BudgetExhausted { .. }),
                "run {run}: secondaries did not reach their wait loop: {phase1:?}"
            );
            bring_secondaries_online(&mut machine);
            enable_parallel_sgi_targets(&machine);
            machine
                .memory_mut()
                .write_u32(memmap::RAM_BASE + 0x310, 1)
                .unwrap();
            // Host scheduling decides how much of the 4-vCPU cleanup runs per call; keep
            // the budget generous so a loaded test runner cannot turn this into a flake (a
            // spinning vCPU 0 runs at full JIT speed while a descheduled sibling catches up).
            let outcome = machine.run(200_000_000);
            assert!(
                matches!(
                    outcome,
                    RunOutcome::Exit {
                        reason: ExitReason::PsciSystemOff,
                        ..
                    }
                ),
                "run {run} did not shut down cleanly: {outcome:?}"
            );
            assert_eq!(
                machine.memory().read_u64(memmap::RAM_BASE + 0x300).unwrap(),
                1,
                "run {run}: CPU 1 flag lost"
            );
            assert_eq!(
                machine.memory().read_u64(memmap::RAM_BASE + 0x308).unwrap(),
                2,
                "run {run}: CPU 2 flag lost"
            );
            let gic = machine.gic().lock().unwrap();
            assert_eq!(gic.pending_irq_cpu(2), Some(5), "run {run}: CPU 2 SGI lost");
            assert_eq!(gic.pending_irq_cpu(3), Some(5), "run {run}: CPU 3 SGI lost");
        }
    }

    fn compute_machine(cpus: u32, mode: SmpExecution) -> Machine {
        Machine::new(MachineConfig {
            ram_size: 8 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: cpus,
            execution: mode,
        })
        .unwrap()
    }

    /// Run a compute payload under both backends and check the guest-visible result. The
    /// host-thread schedule differs every run, so the assertions are on the final memory
    /// contents and on the PSCI exit, never on per-vCPU PCs or instruction interleaving.
    #[test]
    fn compute_guest_reaches_system_off_in_both_backends() {
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            let guest = crate::workload::ComputeGuest::scaling(2, 1_000);
            let mut machine = compute_machine(2, mode);
            machine
                .load_raw(&crate::workload::compute_image(&guest))
                .unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            let outcome = machine.run(5_000_000);
            assert!(
                matches!(
                    outcome,
                    RunOutcome::Exit {
                        reason: ExitReason::PsciSystemOff,
                        ..
                    }
                ),
                "{mode:?}: expected SYSTEM_OFF, got {outcome:?}"
            );
            for index in 0..2 {
                assert_eq!(
                    machine
                        .memory()
                        .read_u64(crate::workload::ComputeGuest::control(index))
                        .unwrap(),
                    1_000,
                    "{mode:?}: CPU {index} counter"
                );
                assert_eq!(
                    machine
                        .memory()
                        .read_u64(crate::workload::ComputeGuest::done(index))
                        .unwrap(),
                    1,
                    "{mode:?}: CPU {index} done flag"
                );
            }
        }
    }

    /// The cross-vCPU exclusive-monitor regression test: both vCPUs increment the *same*
    /// word through LDAXR/STLXR. A per-vCPU monitor (the old model) lets both stores land and
    /// loses updates; the machine-wide monitor with a page-generation check cannot.
    #[test]
    fn exclusive_monitor_is_global_across_vcpus() {
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            for run in 0..3 {
                let guest = crate::workload::ComputeGuest::exclusive_shared(2, 2_000);
                let mut machine = compute_machine(2, mode);
                machine
                    .load_raw(&crate::workload::compute_image(&guest))
                    .unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                let outcome = machine.run(40_000_000);
                assert!(
                    matches!(
                        outcome,
                        RunOutcome::Exit {
                            reason: ExitReason::PsciSystemOff,
                            ..
                        }
                    ),
                    "{mode:?} run {run}: expected SYSTEM_OFF, got {outcome:?}"
                );
                assert_eq!(
                    machine
                        .memory()
                        .read_u64(crate::workload::SHARED_COUNTER)
                        .unwrap(),
                    4_000,
                    "{mode:?} run {run}: lost update through the exclusive monitor"
                );
            }
        }
    }

    /// The same shared-counter stress on four host threads with the system JIT: translated
    /// LDAXR/STLXR loops race real host threads whose other accesses use the inline TLB
    /// (which bypasses the page locks), so a lost update here means the store-exclusive value
    /// check or the compare-and-swap write-back is broken.
    #[test]
    fn exclusive_shared_counter_survives_four_jit_host_threads() {
        for run in 0..3 {
            let guest = crate::workload::ComputeGuest::exclusive_shared(4, 20_000);
            let mut machine = compute_machine(4, SmpExecution::HostThreads);
            machine
                .load_raw(&crate::workload::compute_image(&guest))
                .unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            assert!(machine.enable_system_jit());
            let outcome = machine.run(2_000_000_000);
            assert!(
                matches!(
                    outcome,
                    RunOutcome::Exit {
                        reason: ExitReason::PsciSystemOff,
                        ..
                    }
                ),
                "run {run}: expected SYSTEM_OFF, got {outcome:?}"
            );
            assert_eq!(
                machine
                    .memory()
                    .read_u64(crate::workload::SHARED_COUNTER)
                    .unwrap(),
                80_000,
                "run {run}: lost update"
            );
        }
    }

    /// Private counters with LDAXR/STLXR in both backends: the exclusive monitor must not
    /// wedge when two vCPUs reserve different addresses.
    #[test]
    fn exclusive_monitor_private_counters_are_correct() {
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            let guest = crate::workload::ComputeGuest::exclusive_private(2, 1_500);
            let mut machine = compute_machine(2, mode);
            machine
                .load_raw(&crate::workload::compute_image(&guest))
                .unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            let outcome = machine.run(20_000_000);
            assert!(
                matches!(
                    outcome,
                    RunOutcome::Exit {
                        reason: ExitReason::PsciSystemOff,
                        ..
                    }
                ),
                "{mode:?}: expected SYSTEM_OFF, got {outcome:?}"
            );
            for index in 0..2 {
                assert_eq!(
                    machine
                        .memory()
                        .read_u64(crate::workload::ComputeGuest::control(index))
                        .unwrap(),
                    1_500,
                    "{mode:?}: CPU {index} exclusive counter"
                );
            }
        }
    }

    /// A guest that rewrites its own L3 descriptor must observe the new mapping only after
    /// TLBI. The first two reads prove the cached translation was used; the third proves
    /// the tracked generation bump invalidated it.
    #[test]
    fn guest_tlbi_invalidates_cached_stage1_translation() {
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            for jit in [false, true] {
                let mut machine = compute_machine(1, mode);
                machine.load_raw(&crate::workload::tlb_image()).unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                if jit {
                    assert!(machine.enable_system_jit(), "{mode:?}: JIT");
                }
                let epoch = machine.translation_epoch();
                let outcome = machine.run(200_000);
                assert!(
                    matches!(
                        outcome,
                        RunOutcome::Exit {
                            reason: ExitReason::PsciSystemOff,
                            ..
                        }
                    ),
                    "{mode:?}: expected SYSTEM_OFF, got {outcome:?}"
                );
                let observe = |offset: u64| {
                    machine
                        .memory()
                        .read_u64(memmap::RAM_BASE + offset)
                        .unwrap()
                };
                assert_eq!(observe(0x1000), crate::workload::TLB_VALUE1);
                assert_eq!(
                    observe(0x1008),
                    crate::workload::TLB_VALUE1,
                    "{mode:?}: a table rewrite without TLBI must not bypass the TLB"
                );
                assert_eq!(
                    observe(0x1010),
                    crate::workload::TLB_VALUE2,
                    "{mode:?}: TLBI must invalidate the cached translation"
                );
                assert!(
                    machine.translation_epoch() > epoch,
                    "{mode:?}: TLBI must bump the global translation epoch"
                );
            }
        }
    }

    /// A guest `TLBI VAE1IS` must drop exactly the addressed translation, leave the other two
    /// hot pages cached even after their descriptors changed, and the following global
    /// `TLBI VMALLE1IS` must make them visible. The payload ends with a self-modifying-code
    /// call whose result proves the store + TLBI ordering.
    #[test]
    fn guest_precise_tlbi_is_va_scoped_and_smc_visible() {
        use crate::workload::*;
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            for jit in [false, true] {
                let mut machine = compute_machine(1, mode);
                machine.load_raw(&tlbi_precise_image()).unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                if jit {
                    assert!(machine.enable_system_jit(), "{mode:?}: JIT");
                }
                let outcome = machine.run(200_000);
                assert!(
                    matches!(
                        outcome,
                        RunOutcome::Exit {
                            reason: ExitReason::PsciSystemOff,
                            ..
                        }
                    ),
                    "{mode:?}: expected SYSTEM_OFF, got {outcome:?}"
                );
                let observe = |offset: u64| {
                    machine
                        .memory()
                        .read_u64(memmap::RAM_BASE + offset)
                        .unwrap()
                };
                assert_eq!(observe(TLBI_OBS_WARM1), TLBI_VALUE_OLD1);
                assert_eq!(observe(TLBI_OBS_WARM2), TLBI_VALUE_OLD2);
                assert_eq!(observe(TLBI_OBS_WARM3), TLBI_VALUE_OLD3);
                assert_eq!(
                    observe(TLBI_OBS_VA1),
                    TLBI_VALUE_NEW1,
                    "{mode:?}: the addressed VA must re-walk"
                );
                assert_eq!(
                    observe(TLBI_OBS_VA2),
                    TLBI_VALUE_OLD2,
                    "{mode:?}: a non-addressed VA must stay cached"
                );
                assert_eq!(
                    observe(TLBI_OBS_VA3),
                    TLBI_VALUE_OLD3,
                    "{mode:?}: a non-addressed VA must stay cached"
                );
                assert_eq!(
                    observe(TLBI_OBS_GLOBAL2),
                    TLBI_VALUE_NEW2,
                    "{mode:?}: VMALLE1 must flush every entry"
                );
                assert_eq!(observe(TLBI_OBS_GLOBAL3), TLBI_VALUE_NEW3);
                assert_eq!(
                    observe(TLBI_OBS_SMC),
                    2,
                    "{mode:?}: self-modifying code must observe the patched instruction"
                );
                let stats = machine.tlb_invalidation_stats();
                assert_eq!(stats.va, 2, "{mode:?}: VAE1 for VA1 and for the code VA");
                assert_eq!(stats.global, 1, "{mode:?}: one VMALLE1");
                assert_eq!(stats.unsupported, 0);
                // The 1 GiB identity block can be cached under several distinct VAs (one entry
                // per distinct set it was looked up in), and a VAE1 for an address inside the
                // block drops every copy covering it. So the exact count is an implementation
                // detail; the value assertions above are the precision proof.
                let dropped = machine.tlb_invalidated(0).unwrap();
                assert!(
                    (2..=6).contains(&dropped),
                    "{mode:?}: expected the VA1 and block entries to be dropped, got {dropped}"
                );
            }
        }
    }

    /// `TLBI ASIDE1IS` must drop only the named ASID's entries, and reusing that ASID for a
    /// new table base must flush the dead namespace entries.
    #[test]
    fn guest_asid_tlbi_is_scoped_and_reuse_flushes() {
        use crate::workload::*;
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            let mut machine = compute_machine(1, mode);
            machine.load_raw(&tlbi_asid_image()).unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            let outcome = machine.run(200_000);
            assert!(
                matches!(
                    outcome,
                    RunOutcome::Exit {
                        reason: ExitReason::PsciSystemOff,
                        ..
                    }
                ),
                "{mode:?}: expected SYSTEM_OFF, got {outcome:?}"
            );
            let observe = |index: u64| {
                machine
                    .memory()
                    .read_u64(memmap::RAM_BASE + TLBI_ASID_OBS + index * 8)
                    .unwrap()
            };
            assert_eq!(observe(0), TLBI_VALUE_OLD1, "{mode:?}: ASID 1 warm");
            assert_eq!(observe(1), TLBI_VALUE_OLD2, "{mode:?}: ASID 2 warm");
            assert_eq!(
                observe(2),
                TLBI_VALUE_NEW1,
                "{mode:?}: ASID 1 must re-walk after ASIDE1"
            );
            assert_eq!(
                observe(3),
                TLBI_VALUE_OLD2,
                "{mode:?}: ASID 2 must stay cached after an ASID 1 invalidation"
            );
            assert_eq!(
                observe(4),
                TLBI_VALUE_OLD3,
                "{mode:?}: a reused ASID 1 must translate through its new table"
            );
            assert_eq!(
                observe(5),
                TLBI_VALUE_NEW2,
                "{mode:?}: VMALLE1 must make ASID 2's new mapping visible"
            );
            assert_eq!(machine.asid_reuses(0), Some(1), "{mode:?}");
            let stats = machine.tlb_invalidation_stats();
            assert_eq!(stats.asid, 1, "{mode:?}");
            assert_eq!(stats.global, 1, "{mode:?}");
            let dropped = machine.tlb_invalidated(0).unwrap();
            assert!(
                dropped >= 2,
                "{mode:?}: ASIDE1 and the ASID reuse must drop the stale ASID 1 entries, got {dropped}"
            );
        }
    }

    /// The parallel payload runs every vCPU's own precise TLBI concurrently in both
    /// backends: VA1 re-walks, VA2 stays cached, and each vCPU only drops its own entry.
    #[test]
    fn parallel_precise_tlbi_is_correct_in_both_backends() {
        use crate::workload::*;
        for cpus in [2u32, 4] {
            for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
                let mut machine = compute_machine(cpus, mode);
                machine.load_raw(&tlbi_parallel_image(cpus)).unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                let outcome = machine.run(2_000_000);
                assert!(
                    matches!(
                        outcome,
                        RunOutcome::Exit {
                            reason: ExitReason::PsciSystemOff,
                            ..
                        }
                    ),
                    "{mode:?} {cpus} vCPU: expected SYSTEM_OFF, got {outcome:?}"
                );
                for index in 0..cpus {
                    let observed = TlbiParallelObservation::read(machine.memory().ram(), index);
                    assert_eq!(
                        observed.warm1,
                        tlbi_parallel_old_value(index, false),
                        "{mode:?} {cpus} vCPU: vCPU {index} warm1"
                    );
                    assert_eq!(
                        observed.warm2,
                        tlbi_parallel_old_value(index, true),
                        "{mode:?} {cpus} vCPU: vCPU {index} warm2"
                    );
                    assert_eq!(
                        observed.after1,
                        tlbi_parallel_new_value(index, false),
                        "{mode:?} {cpus} vCPU: vCPU {index} must re-walk its addressed VA"
                    );
                    assert_eq!(
                        observed.after2,
                        tlbi_parallel_old_value(index, true),
                        "{mode:?} {cpus} vCPU: vCPU {index} must keep its other page cached"
                    );
                    assert_eq!(
                        machine.tlb_invalidated(index as usize),
                        Some(1),
                        "{mode:?} {cpus} vCPU: vCPU {index} must drop exactly one entry"
                    );
                }
                assert_eq!(
                    machine
                        .memory()
                        .read_u64(crate::workload::SHARED_COUNTER)
                        .unwrap(),
                    u64::from(cpus),
                    "{mode:?} {cpus} vCPU: completion counter"
                );
            }
        }
    }

    /// Cooperative execution of the precise-TLBI payload stays bit-for-bit repeatable: the
    /// same retired count, per-vCPU observations and invalidation counters every run.
    #[test]
    fn cooperative_precise_tlbi_runs_are_deterministic() {
        use crate::workload::*;
        let run = || {
            let mut machine = compute_machine(4, SmpExecution::Cooperative);
            machine.load_raw(&tlbi_parallel_image(4)).unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            let outcome = machine.run(2_000_000);
            let observations: Vec<_> = (0..4)
                .map(|index| TlbiParallelObservation::read(machine.memory().ram(), index))
                .collect();
            (
                outcome.executed(),
                observations,
                machine.tlb_invalidation_stats(),
                machine.memory().read_u64(SHARED_COUNTER).unwrap(),
            )
        };
        assert_eq!(run(), run());
    }

    /// The MMU-on scaling payload runs to completion on 2 and 4 vCPUs in both backends,
    /// and the per-vCPU TLBs actually cache translations.
    #[test]
    fn mmu_on_compute_guest_is_correct_in_both_backends() {
        for cpus in [2u32, 4] {
            for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
                for jit in [false, true] {
                    let guest = crate::workload::MmuComputeGuest::new(cpus, 500);
                    let mut machine = compute_machine(cpus, mode);
                    machine
                        .load_raw(&crate::workload::mmu_compute_image(&guest))
                        .unwrap();
                    machine.boot(memmap::RAM_BASE).unwrap();
                    if jit {
                        assert!(machine.enable_system_jit(), "{mode:?} {cpus} vCPU JIT");
                    }
                    let outcome = machine.run(200_000_000);
                    assert!(
                        matches!(
                            outcome,
                            RunOutcome::Exit {
                                reason: ExitReason::PsciSystemOff,
                                ..
                            }
                        ),
                        "{mode:?} {cpus} vCPU: expected SYSTEM_OFF, got {outcome:?}"
                    );
                    for index in 0..cpus {
                        assert_eq!(
                            machine
                                .memory()
                                .ram()
                                .read_u64(crate::workload::MmuComputeGuest::data(index))
                                .unwrap(),
                            500,
                            "{mode:?} {cpus} vCPU: counter {index}"
                        );
                        let (hits, misses) = machine.tlb_stats(index as usize).unwrap();
                        assert!(
                            misses >= 1 && hits > 0,
                            "{mode:?} {cpus} vCPU: vCPU {index} TLB hits={hits} misses={misses}"
                        );
                    }
                }
            }
        }
    }
    /// Cooperative mode must stay deterministic with the TLB enabled: two runs of the same
    /// MMU-on guest retire the same instructions and end at the same PCs and counter values.
    #[test]
    fn cooperative_mmu_run_is_deterministic() {
        let guest = crate::workload::MmuComputeGuest::new(2, 250);
        let mut runs = Vec::new();
        for _ in 0..2 {
            let mut machine = compute_machine(2, SmpExecution::Cooperative);
            machine
                .load_raw(&crate::workload::mmu_compute_image(&guest))
                .unwrap();
            machine.boot(memmap::RAM_BASE).unwrap();
            let outcome = machine.run(2_000_000);
            assert!(matches!(outcome, RunOutcome::Exit { .. }), "{outcome:?}");
            let counters: Vec<u64> = (0..2)
                .map(|index| {
                    machine
                        .memory()
                        .ram()
                        .read_u64(crate::workload::MmuComputeGuest::data(index))
                        .unwrap()
                })
                .collect();
            let pcs: Vec<u64> = (0..2)
                .map(|index| machine.cpu_at(index).unwrap().state().pc)
                .collect();
            runs.push((outcome.executed(), counters, pcs));
        }
        assert_eq!(
            runs[0], runs[1],
            "cooperative execution must be reproducible"
        );
    }
    /// Each vCPU installs its own TTBR0 and maps the same VA to a different physical page.
    /// With one shared stage-1 regime both vCPUs would read the same page; the parallel
    /// backend must not.
    #[test]
    fn parallel_backend_keeps_stage1_state_per_vcpu() {
        for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
            for jit in [false, true] {
                let mut machine = compute_machine(2, mode);
                machine.load_raw(&crate::workload::mmu_image()).unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                if jit {
                    assert!(machine.enable_system_jit(), "{mode:?}: JIT");
                }
                let outcome = machine.run(200_000_000);
                assert!(
                    matches!(
                        outcome,
                        RunOutcome::Exit {
                            reason: ExitReason::PsciSystemOff,
                            ..
                        }
                    ),
                    "{mode:?}: expected SYSTEM_OFF, got {outcome:?}"
                );
                let value = |index: u32| {
                    machine
                        .memory()
                        .read_u64(crate::workload::mmu_data(index) + 8)
                        .unwrap()
                };
                assert_eq!(
                    value(0),
                    crate::workload::MMU_VALUE_0,
                    "{mode:?}: vCPU 0 translated its own page"
                );
                assert_eq!(
                    value(1),
                    crate::workload::MMU_VALUE_1,
                    "{mode:?}: vCPU 1 translated its own page"
                );
                assert_eq!(
                    machine
                        .memory()
                        .read_u64(crate::workload::MMU_DONE)
                        .unwrap(),
                    2,
                    "{mode:?}: both vCPUs must complete the exclusive increment"
                );
            }
        }
    }

    /// The dedicated device thread must service console input even when the boot vCPU has
    /// powered itself off. With the old owner-poller model, CPU 0 parked before polling and
    /// the byte sat in the host queue forever.
    #[test]
    fn parallel_device_thread_serves_console_after_cpu0_powers_off() {
        let mut image = vec![0u8; 0x200];
        let boot = words(&[
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0060, // movk x0, #3 (CPU_ON)
            0xd280_0021, // mov x1, #1
            0xd2a8_0002, // movz x2, #0x4000, lsl 16
            0xf280_2002, // movk x2, #0x100
            0xd280_0003, // mov x3, #0
            0xd400_0002, // hvc #0
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0040, // movk x0, #2 (CPU_OFF)
            0xd400_0002, // hvc #0
            0x1400_0000, // b .
        ]);
        image[..boot.len()].copy_from_slice(&boot);
        let secondary = words(&[
            0xd2a1_2001, // movz x1, #0x0900, lsl 16
            0x5280_6022, // movz w2, #0x301
            0xb900_3022, // str w2, [x1, #0x30]
            0xd280_0063, // mov x3, #3
            0xb940_1824, // ldr w4, [x1, #0x18]
            0x3727_ffe4, // tbnz w4, #4, -4
            0x3940_0024, // ldrb w4, [x1]
            0x3900_0024, // strb w4, [x1]
            0xd100_0463, // sub x3, x3, #1
            0xb5ff_ff63, // cbnz x3, -20
            0xd2b0_8000, // movz x0, #0x8400, lsl 16
            0xf280_0100, // movk x0, #8 (SYSTEM_OFF)
            0xd400_0002, // hvc #0
        ]);
        image[0x100..0x100 + secondary.len()].copy_from_slice(&secondary);

        let mut machine = host_threaded_machine(4 * 1024 * 1024, 2);
        machine.load_raw(&image).unwrap();
        machine.boot(memmap::RAM_BASE).unwrap();
        assert_eq!(machine.push_console_input(b"abc"), 3);
        let outcome = machine.run(5_000_000);
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "device thread did not feed the guest: {outcome:?}"
        );
        assert_eq!(machine.uart_output(), b"abc");
        assert_eq!(machine.console_input_pending(), 0);
        assert_eq!(machine.vcpu_state(0), Some(VcpuState::Off));
    }
    /// Gated Linux smoke test for the experimental backend. Enable it explicitly because it
    /// boots the full kernel twice as long as the cooperative gates.
    #[test]
    fn parallel_host_threads_linux_boot_smoke() {
        if std::env::var_os("ROX_SMP_PARALLEL_LINUX").is_none() {
            eprintln!(
                "skipping parallel_host_threads_linux_boot_smoke: set ROX_SMP_PARALLEL_LINUX=1"
            );
            return;
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image_path = std::env::var_os("ROX_SMP_IMAGE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("Image"));
        let initrd_path = std::env::var_os("ROX_SMP_INITRD")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("initramfs-virt"));
        if !image_path.is_file() || !initrd_path.is_file() {
            eprintln!("skipping parallel_host_threads_linux_boot_smoke: images missing");
            return;
        }
        let initrd = std::fs::read(&initrd_path).unwrap();
        let mut machine = host_threaded_machine(512 * 1024 * 1024, 2);
        let cmdline = std::env::var("ROX_SMP_CMDLINE").unwrap_or_else(|_| {
            "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps".into()
        });
        machine
            .boot_image(&image_path, Some(&initrd), &cmdline)
            .expect("boot SMP Image on host threads");
        let budget = std::env::var("ROX_SMP_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(200_000_000u64);
        let mut outcome = RunOutcome::BudgetExhausted { executed: 0 };
        let mut seen = false;
        while machine.executed() < budget {
            outcome = machine.run(5_000_000);
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            eprintln!(
                "parallel boot step={} online={} lines={} tail={:?}",
                machine.executed(),
                machine.online_cpu_count(),
                output.lines().count(),
                output.lines().last().unwrap_or("")
            );
            if output.contains("Brought up 2 CPUs")
                || output.contains("CPU1: Booted secondary processor")
                || output.contains("CPU1 booted")
            {
                seen = true;
                break;
            }
            if outcome.is_exit() || outcome.trap().is_some() {
                break;
            }
        }
        assert!(
            outcome.trap().is_none(),
            "parallel Linux boot trapped: {:?}",
            outcome.trap()
        );
        assert!(
            seen,
            "parallel Linux boot did not bring up CPU 1; online={} tail={:?}",
            machine.online_cpu_count(),
            String::from_utf8_lossy(machine.uart_output())
                .lines()
                .rev()
                .take(20)
                .collect::<Vec<_>>()
        );
    }

    /// Measurement harness behind the precise-TLBI report.
    ///
    /// Prints wall time, retired instructions, TLB hit rate and TLBI counters for the
    /// MMU-on compute guest at 2 and 4 vCPUs and for the Linux boot at 50M and 150M
    /// instructions. Ignored by default:
    ///
    /// cargo test --release -p rox-system --lib tlb_measurement -- --ignored --nocapture
    #[test]
    #[ignore = "measurement: prints TLB hit rates and wall time"]
    fn tlb_measurement() {
        use std::time::Instant;
        for cpus in [2u32, 4] {
            for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
                let guest = crate::MmuComputeGuest::new(cpus, 300_000);
                let mut machine = compute_machine(cpus, mode);
                machine.load_raw(&crate::mmu_compute_image(&guest)).unwrap();
                machine.boot(memmap::RAM_BASE).unwrap();
                let start = Instant::now();
                let outcome = machine.run(1_000_000 + u64::from(cpus) * 300_000 * 8);
                let wall = start.elapsed().as_secs_f64();
                let (mut hits, mut misses) = (0u64, 0u64);
                for index in 0..cpus as usize {
                    let (h, m) = machine.tlb_stats(index).unwrap();
                    hits += h;
                    misses += m;
                }
                let total = hits + misses;
                eprintln!(
                    "mmu cpus={cpus} mode={mode:?} wall={wall:.3}s exec={} hits={hits} misses={misses} rate={:.4}% drops={:?} reuses={:?}",
                    outcome.executed(),
                    100.0 * hits as f64 / total as f64,
                    (0..cpus as usize)
                        .map(|i| machine.tlb_invalidated(i).unwrap())
                        .collect::<Vec<_>>(),
                    (0..cpus as usize)
                        .map(|i| machine.asid_reuses(i).unwrap())
                        .collect::<Vec<_>>(),
                );
            }
        }

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image_path = root.join("Image");
        let initrd_path = root.join("initramfs-virt");
        if !image_path.is_file() || !initrd_path.is_file() {
            eprintln!("skipping Linux measurement: test images missing");
            return;
        }
        let initrd = std::fs::read(&initrd_path).unwrap();
        let cmdline = "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps";
        for budget in [50_000_000u64, 150_000_000] {
            for mode in [SmpExecution::Cooperative, SmpExecution::HostThreads] {
                let mut machine = Machine::new(MachineConfig {
                    ram_size: 512 * 1024 * 1024,
                    cpu_id: 0,
                    cpu_count: 2,
                    execution: mode,
                })
                .unwrap();
                machine
                    .boot_image(&image_path, Some(&initrd), cmdline)
                    .unwrap();
                let start = Instant::now();
                let outcome = machine.run(budget);
                let wall = start.elapsed().as_secs_f64();
                let (mut hits, mut misses) = (0u64, 0u64);
                for index in 0..2 {
                    let (h, m) = machine.tlb_stats(index).unwrap();
                    hits += h;
                    misses += m;
                }
                let total = hits + misses;
                eprintln!(
                    "linux budget={budget} mode={mode:?} wall={wall:.3}s exec={} hits={hits} misses={misses} rate={:.4}% tlbi={:?}",
                    outcome.executed(),
                    100.0 * hits as f64 / total as f64,
                    machine.tlb_invalidation_stats(),
                );
            }
        }
    }

    // --- virtio-net bare-metal exerciser ------------------------------------------------

    /// Freestanding C guest that reads the virtio-net MAC, resolves the gateway with ARP,
    /// exchanges a UDP datagram with a host echo server and completes a TCP connect/echo.
    const NET_GUEST_C: &str = include_str!("virtio_net_guest.c");

    fn compile_net_guest(name: &str, udp_port: u16, tcp_port: u16) -> Option<Vec<u8>> {
        let gcc = "aarch64-linux-gnu-gcc";
        if std::process::Command::new(gcc)
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping {name}: {gcc} not found");
            return None;
        }
        let dir = std::env::temp_dir().join(format!("rox-system-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("payload.c"), NET_GUEST_C).unwrap();
        std::fs::write(dir.join("link.ld"), LINKER_SCRIPT).unwrap();
        let output = std::process::Command::new(gcc)
            .current_dir(&dir)
            .args([
                "-nostdlib",
                "-static",
                "-ffreestanding",
                "-fno-stack-protector",
                "-fno-pic",
                "-mgeneral-regs-only",
                "-O2",
                "-Wl,--build-id=none",
                "-T",
                "link.ld",
                &format!("-DUDP_PORT={udp_port}"),
                &format!("-DTCP_PORT={tcp_port}"),
                "-o",
                "payload.elf",
                "payload.c",
            ])
            .output()
            .unwrap();
        if !output.status.success() {
            panic!(
                "{name} failed to compile: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Some(std::fs::read(dir.join("payload.elf")).unwrap())
    }

    fn spawn_udp_echo(
        socket: std::net::UdpSocket,
        timeout: std::time::Duration,
    ) -> std::thread::JoinHandle<()> {
        socket.set_read_timeout(Some(timeout)).unwrap();
        std::thread::spawn(move || {
            let mut buffer = [0u8; 512];
            if let Ok((len, peer)) = socket.recv_from(&mut buffer) {
                let _ = socket.send_to(&buffer[..len], peer);
            }
        })
    }

    fn spawn_tcp_echo(
        listener: std::net::TcpListener,
        timeout: std::time::Duration,
    ) -> std::thread::JoinHandle<()> {
        use std::io::{Read, Write};
        listener.set_nonblocking(true).unwrap();
        std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + timeout;
            loop {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream
                            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                            .unwrap();
                        let mut buffer = [0u8; 5];
                        if stream.read_exact(&mut buffer).is_ok() {
                            let _ = stream.write_all(b"world");
                        }
                        // Absorb the guest's FIN so the proxy can close cleanly.
                        let _ = stream.read(&mut buffer);
                        return;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        if std::time::Instant::now() > deadline {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(_) => return,
                }
            }
        })
    }

    fn run_virtio_net_guest(execution: SmpExecution) {
        let udp_socket = std::net::UdpSocket::bind(std::net::SocketAddrV4::new(
            std::net::Ipv4Addr::LOCALHOST,
            0,
        ))
        .unwrap();
        let udp_port = udp_socket.local_addr().unwrap().port();
        let tcp_listener = std::net::TcpListener::bind(std::net::SocketAddrV4::new(
            std::net::Ipv4Addr::LOCALHOST,
            0,
        ))
        .unwrap();
        let tcp_port = tcp_listener.local_addr().unwrap().port();
        let label = match execution {
            SmpExecution::Cooperative => "virtio-net-cooperative",
            SmpExecution::HostThreads => "virtio-net-host-threads",
        };
        let Some(elf) = compile_net_guest(label, udp_port, tcp_port) else {
            return;
        };
        let udp_thread = spawn_udp_echo(udp_socket, std::time::Duration::from_secs(10));
        let tcp_thread = spawn_tcp_echo(tcp_listener, std::time::Duration::from_secs(10));

        let mut machine = Machine::new(MachineConfig {
            ram_size: 16 * 1024 * 1024,
            cpu_id: 0,
            cpu_count: 1,
            execution,
        })
        .unwrap();
        assert_eq!(machine.attach_net().unwrap(), memmap::VIRTIO_NET_MAC);
        let entry = machine.load_elf(&elf).unwrap();
        machine.boot(entry).unwrap();
        let mut outcome = machine.run(200_000);
        for _ in 0..200 {
            if outcome.is_exit() || outcome.trap().is_some() {
                break;
            }
            outcome = machine.run(200_000);
        }
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        let stats = machine.net_stats().unwrap();
        eprintln!(
            "virtio-net {execution:?}: {outcome:?} steps={} mac={:?} stats={stats:?}",
            machine.executed(),
            machine.net_mac()
        );
        assert!(
            output.contains("MAC_OK"),
            "guest did not read the config-space MAC; output: {output:?}"
        );
        assert!(
            output.contains("ARP_OK"),
            "guest did not receive the gateway ARP reply; output: {output:?}"
        );
        assert!(
            output.contains("UDP_OK"),
            "guest did not receive the echoed UDP datagram; output: {output:?}"
        );
        assert!(
            output.contains("TCP_OK"),
            "guest did not complete the TCP echo; output: {output:?}"
        );
        assert!(
            output.contains("NET_DONE"),
            "guest stopped early; output: {output:?}"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "network guest must power off through PSCI, got {outcome:?}; output: {output:?}"
        );
        assert!(stats.tx_frames >= 4, "expected guest TX frames: {stats:?}");
        assert!(stats.rx_frames >= 4, "expected guest RX frames: {stats:?}");
        assert_eq!(stats.tcp_connect, 1, "expected one proxied TCP connect");
        udp_thread.join().unwrap();
        tcp_thread.join().unwrap();
    }

    #[test]
    fn bare_metal_virtio_net_udp_and_tcp_cooperative() {
        run_virtio_net_guest(SmpExecution::Cooperative);
    }

    #[test]
    fn bare_metal_virtio_net_udp_and_tcp_host_threads() {
        run_virtio_net_guest(SmpExecution::HostThreads);
    }

    #[test]
    fn attached_net_device_is_visible_in_the_config_space_and_dtb() {
        let mut machine = new_machine(8 * 1024 * 1024);
        assert!(machine.net_mac().is_none());
        let mac = [0x52, 0x54, 0x00, 0xde, 0xad, 0x01];
        machine
            .attach_net_with(NetConfig {
                mac,
                ..NetConfig::default()
            })
            .unwrap();
        assert_eq!(machine.net_mac(), Some(mac));
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_NET_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_NET
        );
        for (index, byte) in mac.iter().enumerate() {
            let mut value = [0u8; 1];
            machine
                .memory()
                .read(base + 0x100 + index as u64, &mut value)
                .unwrap();
            assert_eq!(value[0], *byte);
        }
        let dtb = machine.build_dtb().unwrap();
        let mut header = [0u8; 8];
        machine.memory().read(dtb, &mut header).unwrap();
        let size = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
        let blob = machine.memory().ram().slice(dtb, size).unwrap().to_vec();
        assert!(
            blob.windows(mac.len()).any(|window| window == mac),
            "DTB must carry the attached MAC in local-mac-address"
        );
        machine.detach_net();
        assert!(machine.net_mac().is_none());
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_NONE
        );
    }

    #[test]
    fn attached_ninep_device_is_visible_in_the_config_space_and_dtb() {
        let mut machine = new_machine(8 * 1024 * 1024);
        assert!(machine.ninep_tag().is_none());
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_9P_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_NONE
        );
        let root = std::env::temp_dir().join(format!("rox-9p-attach-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        machine.attach_9p(&root, "roxshare").unwrap();
        assert_eq!(machine.ninep_tag(), Some("roxshare"));
        assert_eq!(
            machine.ninep_root().unwrap(),
            std::fs::canonicalize(&root).unwrap().as_path()
        );
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_9P
        );
        // struct virtio_9p_config: tag_len @0x100, tag bytes @0x102.
        assert_eq!(machine.memory().read_u16(base + 0x100).unwrap(), 8);
        for (index, byte) in b"roxshare".iter().enumerate() {
            let mut value = [0u8; 1];
            machine
                .memory()
                .read(base + 0x102 + index as u64, &mut value)
                .unwrap();
            assert_eq!(value[0], *byte);
        }
        let dtb = machine.build_dtb().unwrap();
        let mut header = [0u8; 8];
        machine.memory().read(dtb, &mut header).unwrap();
        let size = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
        let blob = machine.memory().ram().slice(dtb, size).unwrap().to_vec();
        assert!(
            blob.windows(8).any(|window| window == b"roxshare"),
            "DTB must carry the attached 9P mount tag"
        );
        machine.detach_9p();
        assert!(machine.ninep_tag().is_none());
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_NONE
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn attached_balloon_exposes_id_config_and_three_queues() {
        let mut machine = new_machine(8 * 1024 * 1024);
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_BALLOON_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        assert!(!machine.balloon_attached());
        machine.attach_balloon_with_target(64);
        assert!(machine.balloon_attached());
        assert_eq!(machine.balloon_transport(), VirtioBus::Mmio(base));
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_BALLOON
        );
        // Feature word 0 offers STATS_VQ; word 1 offers VERSION_1.
        assert_eq!(
            machine.memory().read_u32(base + 0x010).unwrap(),
            u32::try_from(rox_devices::VIRTIO_BALLOON_F_STATS_VQ).unwrap()
        );
        machine.memory_mut().write_u32(base + 0x014, 1).unwrap();
        assert_eq!(machine.memory().read_u32(base + 0x010).unwrap(), 1);
        // Queue 2 is the statistics queue and QueueNumMax accepts a modern size.
        machine.memory_mut().write_u32(base + 0x030, 2).unwrap();
        assert_eq!(
            machine.memory().read_u32(base + 0x034).unwrap(),
            rox_devices::virtio::QUEUE_NUM_MAX
        );
        // struct virtio_balloon_config: host target @0x100, guest actual @0x104.
        assert_eq!(machine.memory().read_u32(base + 0x100).unwrap(), 64);
        assert_eq!(machine.memory().read_u32(base + 0x104).unwrap(), 0);
        assert_eq!(machine.balloon_target(), Some(64));
        machine.memory_mut().write_u32(base + 0x104, 32).unwrap();
        assert_eq!(machine.balloon_actual(), Some(32));
        // A host target update raises the transport's config-change interrupt.
        machine.set_balloon_target(128);
        assert_eq!(machine.balloon_target(), Some(128));
        assert_eq!(
            machine.memory().read_u32(base + 0x060).unwrap()
                & rox_devices::virtio::INT_CONFIG_CHANGE,
            rox_devices::virtio::INT_CONFIG_CHANGE
        );
        assert!(machine.balloon_line);
        machine.detach_balloon();
        assert!(!machine.balloon_attached());
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_NONE
        );
    }

    #[test]
    fn balloon_inflate_queue_updates_pages_and_config_actual() {
        let mut machine = new_machine(8 * 1024 * 1024);
        machine.attach_balloon();
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_BALLOON_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        // Negotiate the feature/status handshake.
        machine.memory_mut().write_u32(base + 0x070, 0xf).unwrap();
        // Queue 0: 8 descriptors addressed from guest RAM.
        let (desc, driver, device) = (
            memmap::RAM_BASE + 0x1000,
            memmap::RAM_BASE + 0x2000,
            memmap::RAM_BASE + 0x3000,
        );
        machine.memory_mut().write_u32(base + 0x030, 0).unwrap();
        machine.memory_mut().write_u32(base + 0x038, 8).unwrap();
        machine
            .memory_mut()
            .write_u32(base + 0x080, desc as u32)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(base + 0x084, (desc >> 32) as u32)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(base + 0x090, driver as u32)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(base + 0x094, (driver >> 32) as u32)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(base + 0x0a0, device as u32)
            .unwrap();
        machine
            .memory_mut()
            .write_u32(base + 0x0a4, (device >> 32) as u32)
            .unwrap();
        machine.memory_mut().write_u32(base + 0x044, 1).unwrap();
        // One readable descriptor holding the absolute PFN of a RAM page.
        let page = memmap::RAM_BASE + 0x40_0000;
        machine
            .memory_mut()
            .write_u32(memmap::RAM_BASE + 0x8000, (page >> 12) as u32)
            .unwrap();
        let mut entry = [0u8; 16];
        entry[0..8].copy_from_slice(&(memmap::RAM_BASE + 0x8000).to_le_bytes());
        entry[8..12].copy_from_slice(&4u32.to_le_bytes());
        machine.memory_mut().write(desc, &entry).unwrap();
        machine.memory_mut().write_u16(driver + 2, 1).unwrap();
        machine.memory_mut().write_u16(driver + 4, 0).unwrap();
        machine.memory_mut().write(page, &[0x5au8; 0x1000]).unwrap();
        machine.poll_balloon();
        assert_eq!(machine.balloon_inflated_pages(), 1);
        assert_eq!(machine.balloon_actual(), Some(1));
        assert_eq!(
            machine.memory().read_u16(device + 2).unwrap(),
            1,
            "inflate buffer must be completed"
        );
        let mut used = [0u8; 8];
        machine.memory().read(device + 4, &mut used).unwrap();
        assert_eq!(u32::from_le_bytes(used[0..4].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(used[4..8].try_into().unwrap()), 0);
        assert!(machine.balloon_line, "used-ring interrupt must be raised");
        let mut bytes = [0xffu8; 0x1000];
        machine.memory().read(page, &mut bytes).unwrap();
        assert!(bytes.iter().all(|byte| *byte == 0));
        // A zero status write is a device reset: pages and counters restart.
        machine.memory_mut().write_u32(base + 0x070, 0).unwrap();
        machine.poll_balloon();
        assert_eq!(machine.balloon_inflated_pages(), 0);
        assert_eq!(machine.balloon_stats().unwrap().free_bytes, 8 * 1024 * 1024);
    }

    #[test]
    fn attached_balloon_over_pci_reports_three_queues_and_msix() {
        let mut machine = new_machine(8 * 1024 * 1024);
        assert!(machine.attach_balloon_pci_with_target(7));
        assert_eq!(machine.balloon_transport(), VirtioBus::Pci(0));
        let ecam = memmap::PCI_ECAM_BASE + (1 << 15);
        assert_eq!(machine.memory().read_u32(ecam).unwrap() >> 16, 0x1045);
        // MSI-X Message Control: four vectors (three queues plus config).
        assert_eq!(
            (machine.memory().read_u32(ecam + 0x90).unwrap() >> 16) & 0x7ff,
            3
        );
        assert_eq!(machine.balloon_target(), Some(7));
    }

    /// Where the optional 9P/network Linux fixture lives.
    ///
    /// The checked-in Alpine netboot initramfs does not carry 9p modules, so the Linux tests
    /// are gated on a prepared kernel plus module directory (for example extracted from an
    /// Alpine linux-virt package). Without them the tests print a skip instead of failing.
    fn linux_module_fixture() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
        let testdata =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let kernel = std::env::var_os("ROX_LINUX_KERNEL")
            .or_else(|| std::env::var_os("ROX_9P_KERNEL"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| testdata.join("Image-6.6.142"));
        let modules = std::env::var_os("ROX_LINUX_MODULES")
            .or_else(|| std::env::var_os("ROX_9P_MODULES"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| testdata.join("modules-6.6.142"));
        if !kernel.is_file() || !modules.is_dir() {
            eprintln!(
                "skipping Linux fixture test: {} or {} missing (set ROX_9P_KERNEL/ROX_9P_MODULES)",
                kernel.display(),
                modules.display()
            );
            return None;
        }
        Some((kernel, modules))
    }

    fn module_names(modules: &std::path::Path) -> std::collections::BTreeMap<String, Vec<u8>> {
        let mut found = std::collections::BTreeMap::new();
        let Ok(entries) = std::fs::read_dir(modules) else {
            return found;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) == Some("ko")
                && let (Some(name), Ok(data)) = (
                    path.file_name().and_then(|value| value.to_str()),
                    std::fs::read(&path),
                )
            {
                found.insert(name.to_owned(), data);
            }
        }
        found
    }

    /// Build a newc initramfs with Alpine busybox, kernel modules and a custom /init.
    fn linux_module_initramfs(
        modules: &std::collections::BTreeMap<String, Vec<u8>>,
        init: &[u8],
        extras: &[(&str, &[u8])],
    ) -> Option<Vec<u8>> {
        let testdata = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
        let rootfs = testdata.join("rootfs");
        let busybox = std::fs::read(rootfs.join("bin/busybox")).ok()?;
        let loader = std::fs::read(rootfs.join("lib/ld-musl-aarch64.so.1")).ok()?;
        let mut archive = Vec::new();
        let mut ino = 1u32;
        let mut entry = |name: &str, mode: u32, data: &[u8]| {
            push_cpio_entry(&mut archive, ino, name, mode, data, (0, 0));
            ino += 1;
        };
        entry(".", 0o040755, b"");
        for dir in [
            "dev",
            "proc",
            "sys",
            "mnt",
            "mnt/share",
            "lib",
            "lib/modules",
            "lib/modules/9p",
            "bin",
            "tmp",
        ] {
            entry(dir, 0o040755, b"");
        }
        entry("dev/console", 0o020600, b"");
        entry("dev/null", 0o020666, b"");
        entry("bin/busybox", 0o100755, &busybox);
        entry("bin/sh", 0o120777, b"busybox");
        entry("lib/ld-musl-aarch64.so.1", 0o100755, &loader);
        for (name, data) in modules {
            entry(&format!("lib/modules/9p/{name}"), 0o100644, data);
        }
        for (name, data) in extras {
            entry(name, 0o100755, data);
        }
        entry("init", 0o100755, init);
        entry("TRAILER!!!", 0, b"");
        Some(archive)
    }

    fn run_linux_initramfs(
        machine: &mut Machine,
        kernel: &std::path::Path,
        initrd: &[u8],
        budget: u64,
        label: &str,
    ) -> (RunOutcome, String) {
        run_linux_initramfs_cmdline(
            machine,
            kernel,
            initrd,
            budget,
            label,
            DEFAULT_IMAGE_CMDLINE,
        )
    }

    fn run_linux_initramfs_cmdline(
        machine: &mut Machine,
        kernel: &std::path::Path,
        initrd: &[u8],
        budget: u64,
        label: &str,
        cmdline: &str,
    ) -> (RunOutcome, String) {
        machine
            .boot_image(kernel, Some(initrd), cmdline)
            .expect("boot module initramfs");
        let chunk = 50_000_000u64;
        let mut outcome = machine.run(0);
        while !outcome.is_exit() && outcome.trap().is_none() && machine.executed() < budget {
            outcome = machine.run(chunk);
        }
        let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
        eprintln!(
            "linux {label}: {outcome:?} steps={} lines={}",
            machine.executed(),
            output.lines().count()
        );
        (outcome, output)
    }

    #[test]
    #[ignore = "long: boots a Linux initramfs that mounts and writes the 9P share"]
    fn linux_initramfs_mounts_and_writes_9p_share() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        for required in ["9p.ko", "9pnet.ko", "9pnet_virtio.ko", "virtio_mmio.ko"] {
            if !modules.contains_key(required) {
                eprintln!("skipping Linux 9P test: module {required} missing");
                return;
            }
        }
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
$BB mount -t devtmpfs devtmpfs /dev
$BB insmod /lib/modules/9p/netfs.ko
$BB insmod /lib/modules/9p/fscache.ko
$BB insmod /lib/modules/9p/virtio_mmio.ko
$BB insmod /lib/modules/9p/9pnet.ko
$BB insmod /lib/modules/9p/9pnet_virtio.ko
$BB insmod /lib/modules/9p/9p.ko
echo ROX_9P_MODULES_OK
$BB mount -t 9p -o trans=virtio,version=9p2000.L,msize=131072 roxshare /mnt/share
echo ROX_9P_MOUNT_OK
$BB cat /mnt/share/hello.txt
echo ROX_9P_READ_OK
echo guest-wrote-this > /mnt/share/guest.txt
$BB cat /mnt/share/guest.txt
echo ROX_9P_WRITE_OK
$BB ls /mnt/share
echo ROX_9P_LIST_OK
$BB poweroff -f
"#;
        let initrd = linux_module_initramfs(&modules, init, &[]).expect("build initramfs");
        let share = std::env::temp_dir().join(format!("rox-9p-linux-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&share);
        std::fs::create_dir_all(&share).unwrap();
        std::fs::write(share.join("hello.txt"), b"hello-from-host\n").unwrap();
        let mut machine = new_machine(256 * 1024 * 1024);
        machine.attach_9p(&share, "roxshare").unwrap();
        let budget = std::env::var("ROX_9P_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2_000_000_000u64);
        let (outcome, output) = run_linux_initramfs(&mut machine, &kernel, &initrd, budget, "9p");
        let tail: Vec<&str> = output.lines().rev().take(40).collect();
        eprintln!(
            "Linux 9P console tail: {:?}",
            tail.iter().rev().collect::<Vec<_>>()
        );
        let _ = std::fs::write("/tmp/rox-9p-linux.log", &output);
        for marker in [
            "ROX_9P_MODULES_OK",
            "ROX_9P_MOUNT_OK",
            "ROX_9P_READ_OK",
            "ROX_9P_WRITE_OK",
            "ROX_9P_LIST_OK",
        ] {
            assert!(
                output.contains(marker),
                "Linux 9P test missing {marker}; tail: {:?}",
                tail.iter().rev().collect::<Vec<_>>()
            );
        }
        assert!(output.contains("hello-from-host"));
        assert!(output.contains("guest-wrote-this"));
        assert!(
            !output.contains("Wrong magic"),
            "virtio-mmio slots must expose a valid magic value"
        );
        assert_eq!(
            std::fs::read(share.join("guest.txt")).unwrap(),
            b"guest-wrote-this\n"
        );
        assert_eq!(
            std::fs::read(share.join("hello.txt")).unwrap(),
            b"hello-from-host\n"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
        let stats = machine.ninep_stats().unwrap();
        eprintln!("Linux 9P stats: {stats:?}");
        assert!(stats.requests >= 12, "expected 9P traffic: {stats:?}");
        assert!(stats.bytes_read >= 16);
        assert!(stats.bytes_written >= 17);
        let _ = std::fs::remove_dir_all(&share);
    }

    #[test]
    #[ignore = "long: boots a Linux initramfs that reads and writes a virtio-pci block device"]
    fn linux_guest_uses_virtio_pci_block() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        if !modules.contains_key("virtio_blk.ko") {
            eprintln!("skipping Linux virtio-pci block test: module virtio_blk.ko missing");
            return;
        }
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
$BB mount -t devtmpfs devtmpfs /dev
echo ROX_PCI_INIT_OK
$BB insmod /lib/modules/9p/virtio_blk.ko
echo ROX_PCI_BLK_MODULE_OK
i=0
while [ ! -e /dev/vda ] && [ $i -lt 100 ]; do i=$((i+1)); $BB sleep 0.1; done
if [ ! -e /dev/vda ]; then
    echo ROX_PCI_BLK_NODEV
    $BB ls /sys/bus/pci/devices
    $BB lspci 2>/dev/null
    $BB poweroff -f
    exit 0
fi
echo ROX_PCI_BLK_DEV_OK
$BB dd if=/dev/vda of=/tmp/first bs=512 count=1 2>/dev/null
$BB od -An -tx1 /tmp/first | $BB head -1
echo ROX_PCI_BLK_READ_OK
$BB dd if=/dev/zero of=/tmp/block bs=512 count=1 2>/dev/null
printf 'ROXPCI-WRITE' | $BB dd of=/tmp/block bs=512 conv=notrunc 2>/dev/null
$BB dd if=/tmp/block of=/dev/vda bs=512 seek=2 count=1 conv=notrunc 2>/dev/null
$BB dd if=/dev/vda of=/tmp/check bs=512 skip=2 count=1 2>/dev/null
if $BB cmp -s /tmp/block /tmp/check; then echo ROX_PCI_BLK_WRITE_OK; else echo ROX_PCI_BLK_WRITE_FAIL; fi
echo ROX_PCI_BLK_DONE
$BB poweroff -f
"#;
        let initrd =
            linux_module_initramfs(&modules, init, &[]).expect("build PCI block initramfs");
        let dir = std::env::temp_dir().join(format!("rox-pci-block-linux-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let disk = dir.join("disk.img");
        let mut image = vec![0u8; 1024 * 1024];
        image[..12].copy_from_slice(b"ROXPCI-HOST!");
        std::fs::write(&disk, &image).unwrap();
        let mut machine = new_machine(256 * 1024 * 1024);
        assert_eq!(machine.attach_block_file_pci(&disk).unwrap(), 2048);
        assert_eq!(machine.block_transport(), VirtioBus::Pci(0));
        // This gate keeps the legacy INTx path covered: the MSI-X capability is hidden, so
        // Linux's virtio-pci driver must fall back to the INTx pin described by the FDT
        // interrupt-map. The MSI-X gate below exercises the ITS/LPI path.
        machine.disable_pci_msix();
        let budget = std::env::var("ROX_PCI_BLK_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2_000_000_000u64);
        let (outcome, output) =
            run_linux_initramfs(&mut machine, &kernel, &initrd, budget, "pci-blk");
        let _ = std::fs::write("/tmp/rox-pci-block-linux.log", &output);
        let tail: Vec<&str> = output.lines().rev().take(40).collect();
        for marker in [
            "ROX_PCI_INIT_OK",
            "ROX_PCI_BLK_MODULE_OK",
            "ROX_PCI_BLK_DEV_OK",
            "ROX_PCI_BLK_READ_OK",
            "ROX_PCI_BLK_WRITE_OK",
            "ROX_PCI_BLK_DONE",
        ] {
            assert!(
                output.contains(marker),
                "Linux virtio-pci block test missing {marker}; tail: {:?}",
                tail.iter().rev().collect::<Vec<_>>()
            );
        }
        assert!(
            !output.contains("ROX_PCI_BLK_NODEV"),
            "the guest did not find a virtio-pci block device; tail: {:?}",
            tail.iter().rev().collect::<Vec<_>>()
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
        assert!(
            machine.block_requests_processed() >= 2,
            "expected at least a read and a write request, got {}",
            machine.block_requests_processed()
        );
        assert_eq!(
            machine.its_stats().msi,
            0,
            "the INTx gate must not deliver MSI doorbells"
        );
        let written = std::fs::read(&disk).unwrap();
        assert_eq!(&written[1024..1024 + 12], b"ROXPCI-WRITE");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Inflates the balloon through the Linux driver and checks the statistics queue.
    ///
    /// The host target is set in the config space before boot, so the driver's probe path
    /// inflates during module load exactly as a host-controlled balloon does. Upstream 6.6
    /// does not expose balloon statistics through sysfs; the guest therefore prints its
    /// meminfo view and any stats attribute a kernel does provide, while the host-side
    /// assertions below verify the inflate queue, the config-space actual count and the
    /// MEMFREE/MEMTOTAL samples read from the statistics queue.
    #[test]
    #[ignore = "long: boots a Linux initramfs that inflates the virtio-balloon and reports stats"]
    fn linux_guest_virtio_balloon_inflates_and_reports_stats() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        for required in ["virtio_mmio.ko", "virtio_balloon.ko"] {
            if !modules.contains_key(required) {
                eprintln!("skipping Linux virtio-balloon test: module {required} missing");
                return;
            }
        }
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
$BB mount -t devtmpfs devtmpfs /dev
$BB insmod /lib/modules/9p/virtio_mmio.ko
$BB insmod /lib/modules/9p/virtio_balloon.ko
echo ROX_BALLOON_MODULES_OK
BALLOON=
i=0
while [ -z "$BALLOON" ] && [ $i -lt 100 ]; do
  for d in /sys/bus/virtio/drivers/virtio_balloon/virtio*; do
    if [ -d "$d" ]; then BALLOON="$d"; break; fi
  done
  i=$((i+1))
  $BB sleep 0.1
done
if [ -z "$BALLOON" ]; then
  echo ROX_BALLOON_NODEV
  $BB ls /sys/bus/virtio/devices
  $BB poweroff -f
  exit 0
fi
echo "ROX_BALLOON_DEV=$BALLOON"
$BB sleep 2
$BB cat /proc/meminfo | $BB grep -E 'MemFree|MemTotal'
echo ROX_BALLOON_MEMINFO_OK
FOUND=
for f in "$BALLOON/stats" /sys/kernel/mm/balloon/stats; do
  if [ -r "$f" ]; then
    echo ROX_BALLOON_STATS_BEGIN
    $BB cat "$f"
    echo ROX_BALLOON_STATS_END
    FOUND=1
  fi
done
if [ -z "$FOUND" ]; then echo ROX_BALLOON_STATS_SYSFS_UNAVAILABLE; fi
echo ROX_BALLOON_DONE
$BB poweroff -f
"#;
        let initrd = linux_module_initramfs(&modules, init, &[]).expect("build initramfs");
        let mut machine = new_machine(256 * 1024 * 1024);
        machine.attach_balloon_with_target(128);
        let budget = std::env::var("ROX_BALLOON_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2_000_000_000u64);
        let (outcome, output) =
            run_linux_initramfs(&mut machine, &kernel, &initrd, budget, "balloon");
        let tail: Vec<&str> = output.lines().rev().take(40).collect();
        eprintln!(
            "Linux balloon console tail: {:?}",
            tail.iter().rev().collect::<Vec<_>>()
        );
        let _ = std::fs::write("/tmp/rox-balloon-linux.log", &output);
        for marker in [
            "ROX_BALLOON_MODULES_OK",
            "ROX_BALLOON_DEV=",
            "ROX_BALLOON_MEMINFO_OK",
            "ROX_BALLOON_DONE",
        ] {
            assert!(
                output.contains(marker),
                "Linux balloon test missing {marker}; tail: {:?}",
                tail.iter().rev().collect::<Vec<_>>()
            );
        }
        assert!(
            !output.contains("ROX_BALLOON_NODEV"),
            "the balloon driver did not bind; tail: {:?}",
            tail.iter().rev().collect::<Vec<_>>()
        );
        let stats = machine.balloon_stats().unwrap();
        eprintln!("Linux balloon stats: {stats:?}");
        assert!(
            stats.pages_inflated >= 128,
            "the driver should have inflated the host target: {stats:?}"
        );
        assert_eq!(
            machine.balloon_actual(),
            Some(stats.pages_inflated as u32),
            "the driver-reported actual count must match the tracked pages"
        );
        assert!(
            stats.stats_reports >= 1,
            "the statistics queue must have been read: {stats:?}"
        );
        assert!(
            stats.guest_memtotal.is_some_and(|value| value != 0),
            "MEMTOTAL was not reported: {stats:?}"
        );
        assert!(
            stats.guest_memfree.is_some(),
            "MEMFREE was not reported: {stats:?}"
        );
        assert_eq!(
            stats.free_bytes + stats.pages_inflated * crate::BALLOON_PAGE_SIZE,
            256 * 1024 * 1024,
            "the RAM-derived free count must account for every inflated page"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
    }

    /// Binds the virtio-pci block function with MSI-X enabled and proves the ITS path.
    ///
    /// Measured with Alpine's 6.6.142 virt kernel: 361,125,929 steps (193 console lines,
    /// ~269 s of host wall time), 2 MSI-X vectors in the guest, 13 ITS commands, 1 MAPD,
    /// 1 MAPC, 2 MAPTI and 3 doorbells. The INTx gate next door retires 360,533,904 steps,
    /// so enabling MSI-X costs about 0.16% of boot time in this model.
    #[test]
    #[ignore = "long: boots a Linux initramfs that binds virtio-pci with MSI-X through the GICv3 ITS"]
    fn linux_guest_binds_virtio_pci_with_msix() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        if !modules.contains_key("virtio_blk.ko") {
            eprintln!("skipping Linux virtio-pci MSI-X test: module virtio_blk.ko missing");
            return;
        }
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
$BB mount -t devtmpfs devtmpfs /dev
echo ROX_PCI_INIT_OK
$BB insmod /lib/modules/9p/virtio_blk.ko
echo ROX_PCI_BLK_MODULE_OK
i=0
while [ ! -e /dev/vda ] && [ $i -lt 100 ]; do i=$((i+1)); $BB sleep 0.1; done
if [ ! -e /dev/vda ]; then
    echo ROX_PCI_MSIX_NODEV
    $BB poweroff -f
    exit 0
fi
echo ROX_PCI_BLK_DEV_OK
D=/sys/bus/pci/devices/0000:00:01.0
if [ -d $D/msi_irqs ]; then
    n=$($BB ls $D/msi_irqs | $BB wc -l)
    echo ROX_PCI_MSIX_VECTORS=$n
    if [ "$n" -gt 0 ]; then echo ROX_PCI_MSIX_OK; else echo ROX_PCI_MSIX_NONE; fi
else
    echo ROX_PCI_MSIX_NONE
fi
$BB cat $D/irq
$BB dd if=/dev/vda of=/tmp/first bs=512 count=1 2>/dev/null
$BB od -An -tx1 /tmp/first | $BB head -1
echo ROX_PCI_MSIX_READ_OK
$BB dd if=/dev/vda of=/tmp/second bs=512 skip=1 count=1 2>/dev/null
if $BB cmp -s /tmp/first /tmp/second; then echo ROX_PCI_MSIX_CMP_SAME; else echo ROX_PCI_MSIX_CMP_DIFF; fi
echo ROX_PCI_MSIX_DONE
$BB poweroff -f
"#;
        let initrd =
            linux_module_initramfs(&modules, init, &[]).expect("build PCI MSI-X initramfs");
        let dir = std::env::temp_dir().join(format!("rox-pci-msix-linux-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let disk = dir.join("disk.img");
        let mut image = vec![0u8; 1024 * 1024];
        image[..12].copy_from_slice(b"ROXPCI-HOST!");
        std::fs::write(&disk, &image).unwrap();
        let mut machine = new_machine(256 * 1024 * 1024);
        assert_eq!(machine.attach_block_file_pci(&disk).unwrap(), 2048);
        assert_eq!(machine.block_transport(), VirtioBus::Pci(0));
        let budget = std::env::var("ROX_PCI_MSIX_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2_000_000_000u64);
        let (outcome, output) =
            run_linux_initramfs(&mut machine, &kernel, &initrd, budget, "pci-msix");
        let _ = std::fs::write("/tmp/rox-pci-msix-linux.log", &output);
        let tail: Vec<&str> = output.lines().rev().take(40).collect();
        for marker in [
            "ROX_PCI_INIT_OK",
            "ROX_PCI_BLK_MODULE_OK",
            "ROX_PCI_BLK_DEV_OK",
            "ROX_PCI_MSIX_OK",
            "ROX_PCI_MSIX_READ_OK",
            "ROX_PCI_MSIX_DONE",
        ] {
            assert!(
                output.contains(marker),
                "Linux virtio-pci MSI-X test missing {marker}; tail: {:?}",
                tail.iter().rev().collect::<Vec<_>>()
            );
        }
        assert!(
            !output.contains("ROX_PCI_MSIX_NODEV"),
            "the guest did not find a virtio-pci block device; tail: {:?}",
            tail.iter().rev().collect::<Vec<_>>()
        );
        assert!(
            !output.contains("ROX_PCI_MSIX_NONE"),
            "the guest did not allocate any MSI-X vector; tail: {:?}",
            tail.iter().rev().collect::<Vec<_>>()
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
        // Host-side proof that the ITS actually translated PCIe MSIs: Linux mapped the
        // device (MAPD), mapped an EventID (MAPTI) and the device rang the doorbell.
        let stats = machine.its_stats();
        eprintln!("Linux virtio-pci MSI-X ITS stats: {stats:?}");
        assert!(stats.mapd >= 1, "ITS saw no MAPD: {stats:?}");
        assert!(stats.mapti >= 1, "ITS saw no MAPTI: {stats:?}");
        assert!(
            stats.msi >= 1,
            "the device never rang the ITS doorbell: {stats:?}"
        );
        assert!(
            machine.block_requests_processed() >= 1,
            "expected a block request, got {}",
            machine.block_requests_processed()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Static Linux guest that exercises the virtio-net loopback backend from userspace.
    const LINUX_NET_GUEST_C: &str = r#"
#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock < 0) { printf("NET_SOCKET_FAIL\n"); return 1; }
    struct sockaddr_in peer;
    memset(&peer, 0, sizeof(peer));
    peer.sin_family = AF_INET;
    peer.sin_port = htons((unsigned short)atoi(argv[1]));
    inet_pton(AF_INET, "10.0.2.2", &peer.sin_addr);
    struct timeval timeout = { .tv_sec = 3, .tv_usec = 0 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    if (sendto(sock, "ping", 4, 0, (struct sockaddr *)&peer, sizeof(peer)) != 4) {
        printf("NET_UDP_SEND_FAIL\n");
        return 1;
    }
    char buffer[64];
    int len = recv(sock, buffer, sizeof(buffer), 0);
    if (len == 4 && memcmp(buffer, "ping", 4) == 0) printf("NET_UDP_OK\n");
    else { printf("NET_UDP_FAIL %d\n", len); return 1; }

    int tcp = socket(AF_INET, SOCK_STREAM, 0);
    peer.sin_port = htons((unsigned short)atoi(argv[2]));
    if (connect(tcp, (struct sockaddr *)&peer, sizeof(peer)) != 0) {
        printf("NET_TCP_FAIL connect\n");
        return 1;
    }
    if (write(tcp, "hello", 5) != 5) { printf("NET_TCP_FAIL write\n"); return 1; }
    len = read(tcp, buffer, sizeof(buffer));
    if (len == 5 && memcmp(buffer, "world", 5) == 0) printf("NET_TCP_OK\n");
    else { printf("NET_TCP_FAIL %d\n", len); return 1; }
    close(tcp);
    close(sock);
    return 0;
}
"#;

    fn compile_linux_net_guest(name: &str, _udp_port: u16, _tcp_port: u16) -> Option<Vec<u8>> {
        let gcc = "aarch64-linux-gnu-gcc";
        if std::process::Command::new(gcc)
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping {name}: {gcc} not found");
            return None;
        }
        let dir = std::env::temp_dir().join(format!("rox-linux-net-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("netguest.c"), LINUX_NET_GUEST_C).unwrap();
        let output = std::process::Command::new(gcc)
            .current_dir(&dir)
            .args(["-static", "-O2", "-o", "netguest", "netguest.c"])
            .output()
            .unwrap();
        if !output.status.success() {
            eprintln!(
                "skipping {name}: guest compile failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            return None;
        }
        Some(std::fs::read(dir.join("netguest")).unwrap())
    }

    #[test]
    #[ignore = "long: boots a Linux initramfs that exercises virtio-net loopback"]
    fn linux_guest_virtio_net_loopback_smoke() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        for required in [
            "virtio_mmio.ko",
            "virtio_net.ko",
            "net_failover.ko",
            "failover.ko",
        ] {
            if !modules.contains_key(required) {
                eprintln!("skipping Linux net test: module {required} missing");
                return;
            }
        }
        let udp = std::net::UdpSocket::bind(std::net::SocketAddrV4::new(
            std::net::Ipv4Addr::LOCALHOST,
            0,
        ))
        .unwrap();
        let udp_port = udp.local_addr().unwrap().port();
        let listener = std::net::TcpListener::bind(std::net::SocketAddrV4::new(
            std::net::Ipv4Addr::LOCALHOST,
            0,
        ))
        .unwrap();
        let tcp_port = listener.local_addr().unwrap().port();
        let Some(guest) = compile_linux_net_guest("linux-net", udp_port, tcp_port) else {
            return;
        };
        // A Linux boot under the interpreter takes several minutes of host wall time (the
        // net fixture is ~620M guest steps), so the echo peers must outlive the guest's own
        // 3-second socket timeout by a wide margin. 15 minutes keeps the gate green on a
        // loaded host without changing anything the guest observes.
        let peer_timeout = std::time::Duration::from_secs(900);
        let udp_thread = spawn_udp_echo(udp, peer_timeout);
        let tcp_thread = spawn_tcp_echo(listener, peer_timeout);
        let init = format!(
            "#!/bin/sh\nPATH=/bin\nBB=/bin/busybox\n$BB mount -t proc proc /proc\n$BB mount -t sysfs sysfs /sys\n$BB mount -t devtmpfs devtmpfs /dev\n$BB insmod /lib/modules/9p/failover.ko\n$BB insmod /lib/modules/9p/net_failover.ko\n$BB insmod /lib/modules/9p/virtio_mmio.ko\n$BB insmod /lib/modules/9p/virtio_net.ko\necho ROX_NET_MODULES_OK\ni=0\nwhile [ ! -e /sys/class/net/eth0 ] && [ $i -lt 50 ]; do i=$((i+1)); $BB sleep 0.1; done\n$BB ip link set eth0 up\n$BB ip addr add 10.0.2.15/24 dev eth0\n$BB ip route add default via 10.0.2.2\n$BB ip addr show eth0\n$BB ip route show\naddr=$($BB ip addr show eth0)\ncase \"$addr\" in *10.0.2.15/24*) echo ROX_NET_ADDR_OK;; *) echo \"ROX_NET_ADDR_FAIL=$addr\";; esac\nroute=$($BB ip route show)\ncase \"$route\" in *default*10.0.2.2*) echo ROX_NET_ROUTE_OK;; *) echo \"ROX_NET_ROUTE_FAIL=$route\";; esac\necho ROX_NET_LINK_OK\n/bin/netguest {udp_port} {tcp_port}\necho NET_RC=$?\n$BB ip neigh show\n$BB ip -s link show eth0\necho ROX_NET_DONE\n$BB poweroff -f\n"
        );
        let initrd = linux_module_initramfs(&modules, init.as_bytes(), &[("bin/netguest", &guest)])
            .expect("build net initramfs");
        let mut machine = new_machine(256 * 1024 * 1024);
        machine.attach_net().unwrap();
        let budget = std::env::var("ROX_NET_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2_000_000_000u64);
        let (outcome, output) = run_linux_initramfs(&mut machine, &kernel, &initrd, budget, "net");
        let _ = std::fs::write("/tmp/rox-net-linux.log", &output);
        eprintln!(
            "Linux net stats before assertions: {:?}",
            machine.net_stats()
        );
        let tail: Vec<&str> = output.lines().rev().take(30).collect();
        for marker in [
            "ROX_NET_MODULES_OK",
            "ROX_NET_ADDR_OK",
            "ROX_NET_ROUTE_OK",
            "ROX_NET_LINK_OK",
            "NET_UDP_OK",
            "NET_TCP_OK",
            "ROX_NET_DONE",
        ] {
            assert!(
                output.contains(marker),
                "Linux net test missing {marker}; tail: {:?}",
                tail.iter().rev().collect::<Vec<_>>()
            );
        }
        assert!(
            !output.contains("Wrong magic"),
            "virtio-mmio slots must expose a valid magic value"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
        let stats = machine.net_stats().unwrap();
        eprintln!("Linux net stats: {stats:?}");
        assert_eq!(stats.tcp_connect, 1, "expected one proxied TCP connect");
        udp_thread.join().unwrap();
        tcp_thread.join().unwrap();
    }

    #[test]
    fn attached_console_is_visible_in_the_config_space() {
        let mut machine = new_machine(8 * 1024 * 1024);
        assert!(!machine.console_attached());
        machine.attach_console(HostConsole::new());
        assert!(machine.console_attached());
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_CONSOLE_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_CONSOLE
        );
        // struct virtio_console_config: cols @0, rows @2, max_nr_ports @4.
        assert_eq!(machine.memory().read_u16(base + 0x100).unwrap(), 80);
        assert_eq!(machine.memory().read_u16(base + 0x102).unwrap(), 24);
        assert_eq!(machine.memory().read_u16(base + 0x104).unwrap(), 1);
        for index in 0..rox_devices::CONSOLE_QUEUE_COUNT {
            machine.memory_mut().write_u32(base + 0x030, index).unwrap();
            assert_eq!(
                machine.memory().read_u32(base + 0x034).unwrap(),
                rox_devices::QUEUE_NUM_MAX,
                "console queue {index} must exist"
            );
        }
        assert_eq!(machine.console_stats().unwrap().control_messages, 0);
        machine.detach_console();
        assert!(!machine.console_attached());
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_NONE
        );
    }

    #[test]
    fn attached_rng_is_visible_in_the_config_space() {
        let mut machine = new_machine(8 * 1024 * 1024);
        assert!(!machine.rng_attached());
        machine.attach_rng_with_seed(0x1234);
        assert!(machine.rng_attached());
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_RNG_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_RNG
        );
        assert_eq!(
            machine.memory().read_u32(base + 0x004).unwrap(),
            rox_devices::virtio::VERSION
        );
        assert_eq!(
            machine.memory().read_u32(base + 0x010).unwrap(),
            rox_devices::VIRTIO_F_VERSION_1 as u32
        );
        assert_eq!(
            machine.memory().read_u32(base + 0x034).unwrap(),
            rox_devices::QUEUE_NUM_MAX,
            "the entropy device exposes one request queue"
        );
        machine.memory_mut().write_u32(base + 0x030, 1).unwrap();
        assert_eq!(
            machine.memory().read_u32(base + 0x034).unwrap(),
            0,
            "queue 1 must not exist"
        );
        assert_eq!(machine.rng_stats().unwrap().requests, 0);
        machine.detach_rng();
        assert!(!machine.rng_attached());
        assert_eq!(
            machine.memory().read_u32(base + 0x008).unwrap(),
            rox_devices::DEVICE_ID_NONE
        );
    }

    #[test]
    fn attached_keyboard_and_tablet_are_visible_in_the_config_space() {
        let mut machine = new_machine(8 * 1024 * 1024);
        assert!(!machine.keyboard_attached() && !machine.tablet_attached());
        machine.attach_keyboard();
        machine.attach_tablet();
        assert!(machine.keyboard_attached() && machine.tablet_attached());
        let keyboard = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_INPUT_KEYBOARD_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        let tablet = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_INPUT_TABLET_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        for base in [keyboard, tablet] {
            assert_eq!(
                machine.memory().read_u32(base + 0x008).unwrap(),
                rox_devices::DEVICE_ID_INPUT
            );
            assert_eq!(
                machine.memory().read_u32(base + 0x004).unwrap(),
                rox_devices::virtio::VERSION
            );
            assert_eq!(
                machine.memory().read_u32(base + 0x010).unwrap(),
                rox_devices::VIRTIO_F_VERSION_1 as u32
            );
            // Two queues: events (0) and status (1), and no queue 2.
            for index in 0..rox_devices::INPUT_QUEUE_COUNT {
                machine.memory_mut().write_u32(base + 0x030, index).unwrap();
                assert_eq!(
                    machine.memory().read_u32(base + 0x034).unwrap(),
                    rox_devices::QUEUE_NUM_MAX
                );
            }
            machine
                .memory_mut()
                .write_u32(base + 0x030, rox_devices::INPUT_QUEUE_COUNT)
                .unwrap();
            assert_eq!(machine.memory().read_u32(base + 0x034).unwrap(), 0);
        }

        // The keyboard's ID_NAME and EV_KEY bitmap are readable through select/subsel.
        machine
            .memory_mut()
            .write_u8(keyboard + 0x100, rox_devices::VIRTIO_INPUT_CFG_ID_NAME)
            .unwrap();
        machine.memory_mut().write_u8(keyboard + 0x101, 0).unwrap();
        let name = rox_devices::VirtioInputConfig::keyboard().name();
        assert_eq!(
            machine.memory().read_u8(keyboard + 0x102).unwrap() as usize,
            name.len()
        );
        machine
            .memory_mut()
            .write_u8(keyboard + 0x100, rox_devices::VIRTIO_INPUT_CFG_EV_BITS)
            .unwrap();
        machine
            .memory_mut()
            .write_u8(keyboard + 0x101, rox_devices::EV_KEY)
            .unwrap();
        assert!(machine.memory().read_u8(keyboard + 0x102).unwrap() >= 4);
        // The tablet's ABS_INFO carries min/max for ABS_X.
        machine
            .memory_mut()
            .write_u8(tablet + 0x100, rox_devices::VIRTIO_INPUT_CFG_ABS_INFO)
            .unwrap();
        machine
            .memory_mut()
            .write_u8(tablet + 0x101, rox_devices::ABS_X as u8)
            .unwrap();
        assert_eq!(machine.memory().read_u8(tablet + 0x102).unwrap(), 20);
        assert_eq!(machine.memory().read_u32(tablet + 0x10c).unwrap(), 0x7fff);
        assert_eq!(machine.keyboard_stats().unwrap().events_queued, 0);
        assert_eq!(machine.tablet_stats().unwrap().events_queued, 0);

        machine.detach_keyboard();
        machine.detach_tablet();
        assert!(!machine.keyboard_attached() && !machine.tablet_attached());
        for base in [keyboard, tablet] {
            assert_eq!(
                machine.memory().read_u32(base + 0x008).unwrap(),
                rox_devices::DEVICE_ID_NONE
            );
        }
    }

    #[test]
    fn virtio_input_delivers_a_key_frame_into_posted_buffers() {
        let mut machine = new_machine(8 * 1024 * 1024);
        machine.attach_keyboard();
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_INPUT_KEYBOARD_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        let desc = memmap::RAM_BASE + 0x4000;
        let driver = memmap::RAM_BASE + 0x5000;
        let device = memmap::RAM_BASE + 0x6000;
        let buffer = memmap::RAM_BASE + 0x8000;
        // Program queue 0 exactly as a driver does: size, three addresses, ready.
        let memory = machine.memory_mut();
        memory.write_u32(base + 0x030, 0).unwrap();
        memory.write_u32(base + 0x038, 8).unwrap();
        memory.write_u32(base + 0x080, desc as u32).unwrap();
        memory.write_u32(base + 0x084, (desc >> 32) as u32).unwrap();
        memory.write_u32(base + 0x090, driver as u32).unwrap();
        memory
            .write_u32(base + 0x094, (driver >> 32) as u32)
            .unwrap();
        memory.write_u32(base + 0x0a0, device as u32).unwrap();
        memory
            .write_u32(base + 0x0a4, (device >> 32) as u32)
            .unwrap();
        memory.write_u32(base + 0x044, 1).unwrap();
        // FEATURES_OK | DRIVER_OK makes the transport ready to process the queue.
        memory.write_u32(base + 0x070, 12).unwrap();
        let mut entry = [0u8; 16];
        entry[0..8].copy_from_slice(&buffer.to_le_bytes());
        entry[8..12].copy_from_slice(&8u32.to_le_bytes());
        entry[12..14].copy_from_slice(&2u16.to_le_bytes()); // VRING_DESC_F_WRITE
        memory.write(desc, &entry).unwrap();
        memory.write_u16(driver + 2, 1).unwrap();
        memory.write_u16(driver + 4, 0).unwrap();
        assert!(machine.push_key(crate::KEY_A, 1));
        assert_eq!(machine.keyboard_stats().unwrap().events_queued, 2);
        poll_input_now(
            &machine.memory,
            &machine.gic,
            &mut machine.input_keyboard,
            0,
        );
        let mut event = [0u8; 8];
        machine.memory().read(buffer, &mut event).unwrap();
        assert_eq!(
            InputEvent::from_le_bytes(event),
            InputEvent::new(crate::EV_KEY, crate::KEY_A, 1)
        );
        let mut used = [0u8; 8];
        machine.memory().read(device + 4, &mut used).unwrap();
        assert_eq!(u32::from_le_bytes(used[0..4].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(used[4..8].try_into().unwrap()), 8);
        assert_eq!(machine.memory().read_u16(device + 2).unwrap(), 1);
        assert_eq!(
            machine.memory().read_u32(base + 0x060).unwrap(),
            rox_devices::virtio::INT_USED_RING
        );
        assert!(machine.input_keyboard.line);
        assert_eq!(machine.keyboard_stats().unwrap().events_delivered, 1);
        // The trailing EV_SYN frame is still pending until a second buffer exists.
        assert_eq!(machine.keyboard_stats().unwrap().events_queued, 2);
        assert_eq!(machine.input_keyboard.device.as_ref().unwrap().pending(), 1);
    }

    #[test]
    fn virtio_input_tablet_delivers_abs_and_rel_frames() {
        let mut machine = new_machine(8 * 1024 * 1024);
        machine.attach_tablet();
        assert!(machine.tablet_attached());
        let base = memmap::VIRTIO_MMIO_BASE
            + u64::from(memmap::VIRTIO_INPUT_TABLET_SLOT) * memmap::VIRTIO_MMIO_STRIDE;
        let desc = memmap::RAM_BASE + 0x4000;
        let driver = memmap::RAM_BASE + 0x5000;
        let device = memmap::RAM_BASE + 0x6000;
        let buffers = [memmap::RAM_BASE + 0x8000, memmap::RAM_BASE + 0x8100];
        let memory = machine.memory_mut();
        memory.write_u32(base + 0x030, 0).unwrap();
        memory.write_u32(base + 0x038, 8).unwrap();
        memory.write_u32(base + 0x080, desc as u32).unwrap();
        memory.write_u32(base + 0x084, (desc >> 32) as u32).unwrap();
        memory.write_u32(base + 0x090, driver as u32).unwrap();
        memory
            .write_u32(base + 0x094, (driver >> 32) as u32)
            .unwrap();
        memory.write_u32(base + 0x0a0, device as u32).unwrap();
        memory
            .write_u32(base + 0x0a4, (device >> 32) as u32)
            .unwrap();
        memory.write_u32(base + 0x044, 1).unwrap();
        memory.write_u32(base + 0x070, 12).unwrap();
        for (index, buffer) in buffers.iter().enumerate() {
            let mut entry = [0u8; 16];
            entry[0..8].copy_from_slice(&buffer.to_le_bytes());
            entry[8..12].copy_from_slice(&8u32.to_le_bytes());
            entry[12..14].copy_from_slice(&2u16.to_le_bytes());
            memory.write(desc + index as u64 * 16, &entry).unwrap();
        }
        // Two descriptors posted; avail.idx = 2 names descriptor 0 then 1.
        memory.write_u16(driver + 2, 2).unwrap();
        memory.write_u16(driver + 4, 0).unwrap();
        memory.write_u16(driver + 6, 1).unwrap();

        assert!(machine.push_tablet_abs(crate::ABS_X, 1234));
        poll_input_now(&machine.memory, &machine.gic, &mut machine.input_tablet, 0);
        let mut event = [0u8; 8];
        machine.memory().read(buffers[0], &mut event).unwrap();
        assert_eq!(
            InputEvent::from_le_bytes(event),
            InputEvent::new(crate::EV_ABS, crate::ABS_X, 1234)
        );
        let mut sync = [0u8; 8];
        machine.memory().read(buffers[1], &mut sync).unwrap();
        assert_eq!(
            InputEvent::from_le_bytes(sync),
            InputEvent::new(crate::EV_SYN, crate::SYN_REPORT, 0)
        );
        assert_eq!(machine.tablet_stats().unwrap().events_delivered, 2);

        // A relative frame reuses the same posted buffers after the driver re-posts them.
        machine.memory_mut().write_u16(driver + 2, 4).unwrap();
        machine.memory_mut().write_u16(driver + 8, 0).unwrap();
        machine.memory_mut().write_u16(driver + 10, 1).unwrap();
        assert!(machine.push_tablet_rel(crate::REL_X, -5));
        poll_input_now(&machine.memory, &machine.gic, &mut machine.input_tablet, 0);
        machine.memory().read(buffers[0], &mut event).unwrap();
        assert_eq!(
            InputEvent::from_le_bytes(event),
            InputEvent::new(crate::EV_REL, crate::REL_X, -5)
        );
        assert_eq!(
            machine.tablet_stats().unwrap(),
            crate::InputStats {
                events_queued: 4,
                events_delivered: 4,
                status_events: 0,
                errors: 0,
            }
        );
    }

    #[test]
    #[ignore = "long: boots a Linux initramfs that reads /dev/hwrng from virtio-rng"]
    fn linux_guest_reads_virtio_rng() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        for required in ["virtio_mmio.ko", "rng-core.ko", "virtio_rng.ko"] {
            if !modules.contains_key(required) {
                eprintln!("skipping Linux RNG test: module {required} missing");
                return;
            }
        }
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
$BB mount -t devtmpfs devtmpfs /dev
$BB insmod /lib/modules/9p/virtio_mmio.ko 2>/dev/null
$BB insmod /lib/modules/9p/rng-core.ko
$BB insmod /lib/modules/9p/virtio_rng.ko
echo ROX_RNG_MODULES_OK
i=0
while [ ! -e /dev/hwrng ] && [ $i -lt 50 ]; do i=$((i+1)); $BB sleep 0.1; done
if [ ! -e /dev/hwrng ]; then
    echo ROX_RNG_NODEV
else
    $BB dd if=/dev/hwrng of=/tmp/rng1 bs=16 count=1 2>/dev/null
    $BB dd if=/dev/hwrng of=/tmp/rng2 bs=16 count=1 2>/dev/null
    one=$($BB od -An -tx1 /tmp/rng1 | $BB tr -d "[:space:]")
    echo ROX_RNG_READ_OK
    if [ "$one" = "00000000000000000000000000000000" ]; then
        echo ROX_RNG_ZERO_FAIL
    else
        echo ROX_RNG_NONZERO_OK
    fi
    if $BB cmp -s /tmp/rng1 /tmp/rng2; then
        echo ROX_RNG_REPEAT_FAIL
    else
        echo ROX_RNG_DISTINCT_OK
    fi
fi
$BB poweroff -f
"#;
        let initrd = linux_module_initramfs(&modules, init, &[]).expect("build RNG initramfs");
        let mut machine = new_machine(256 * 1024 * 1024);
        machine.attach_rng_with_seed(0x5eed_1234_abcd_ef01);
        let budget = std::env::var("ROX_RNG_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1_500_000_000u64);
        let (outcome, output) = run_linux_initramfs(&mut machine, &kernel, &initrd, budget, "rng");
        let _ = std::fs::write("/tmp/rox-rng-linux.log", &output);
        let tail: Vec<&str> = output.lines().rev().take(30).collect();
        for marker in [
            "ROX_RNG_MODULES_OK",
            "ROX_RNG_READ_OK",
            "ROX_RNG_NONZERO_OK",
            "ROX_RNG_DISTINCT_OK",
        ] {
            assert!(
                output.contains(marker),
                "Linux RNG test missing {marker}; tail: {:?}",
                tail.iter().rev().collect::<Vec<_>>()
            );
        }
        assert!(
            !output.contains("ROX_RNG_ZERO_FAIL") && !output.contains("ROX_RNG_REPEAT_FAIL"),
            "the entropy device returned a constant stream"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
        let stats = machine.rng_stats().unwrap();
        eprintln!("Linux RNG stats: {stats:?}");
        assert!(
            stats.requests >= 2,
            "expected two /dev/hwrng reads: {stats:?}"
        );
        assert!(stats.bytes >= 32, "expected 32 entropy bytes: {stats:?}");
    }

    const LINUX_INPUT_GUEST_C: &str = r#"
#include <errno.h>
#include <fcntl.h>
#include <linux/input.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    char path[64];
    int fd = -1;
    for (int index = 0; index < 8 && fd < 0; index++) {
        snprintf(path, sizeof(path), "/dev/input/event%d", index);
        fd = open(path, O_RDONLY);
    }
    if (fd < 0) {
        printf("ROX_INPUT_OPEN_FAIL %d", errno);
        putchar(10);
        return 1;
    }
    printf("ROX_INPUT_OPEN_OK %s", path);
    putchar(10);
    fflush(stdout);
    struct input_event event;
    for (int attempts = 0; attempts < 128; attempts++) {
        ssize_t len = read(fd, &event, sizeof(event));
        if (len != (ssize_t)sizeof(event)) {
            printf("ROX_INPUT_READ_FAIL %ld", (long)len);
            putchar(10);
            return 1;
        }
        if (event.type == EV_KEY && event.code == KEY_A && event.value == 1) {
            printf("ROX_INPUT_KEY_OK code=%u value=%d",
                   (unsigned)event.code, event.value);
            putchar(10);
            return 0;
        }
    }
    printf("ROX_INPUT_TIMEOUT");
    putchar(10);
    return 1;
}
"#;

    fn compile_linux_input_guest(name: &str) -> Option<Vec<u8>> {
        let gcc = "aarch64-linux-gnu-gcc";
        if std::process::Command::new(gcc)
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping {name}: {gcc} not found");
            return None;
        }
        let dir = std::env::temp_dir().join(format!("rox-linux-input-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("inputguest.c"), LINUX_INPUT_GUEST_C).unwrap();
        let output = std::process::Command::new(gcc)
            .current_dir(&dir)
            .args(["-static", "-O2", "-o", "inputguest", "inputguest.c"])
            .output()
            .unwrap();
        if !output.status.success() {
            eprintln!(
                "skipping {name}: guest compile failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            return None;
        }
        Some(std::fs::read(dir.join("inputguest")).unwrap())
    }

    #[test]
    #[ignore = "long: boots a Linux initramfs whose evdev client reads a synthetic key"]
    fn linux_guest_reads_virtio_keyboard_event() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        for required in ["virtio_mmio.ko", "virtio_input.ko"] {
            if !modules.contains_key(required) {
                eprintln!("skipping Linux input test: module {required} missing");
                return;
            }
        }
        let Some(guest) = compile_linux_input_guest("linux-input") else {
            return;
        };
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
$BB mount -t devtmpfs devtmpfs /dev
$BB insmod /lib/modules/9p/virtio_mmio.ko 2>/dev/null
if [ -e /lib/modules/9p/evdev.ko ]; then $BB insmod /lib/modules/9p/evdev.ko; fi
$BB insmod /lib/modules/9p/virtio_input.ko
echo ROX_INPUT_MODULES_OK
i=0
while [ ! -e /dev/input/event0 ] && [ $i -lt 80 ]; do i=$((i+1)); $BB sleep 0.1; done
if [ ! -e /dev/input/event0 ]; then
    echo ROX_INPUT_NODEV
    $BB ls -l /dev/input 2>/dev/null
else
    $BB timeout 30 /bin/inputguest
    echo ROX_INPUT_RC=$?
fi
$BB poweroff -f
"#;
        let initrd = linux_module_initramfs(&modules, init, &[("bin/inputguest", &guest)])
            .expect("build input initramfs");
        let mut machine = new_machine(256 * 1024 * 1024);
        machine.attach_keyboard();
        let budget = std::env::var("ROX_INPUT_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1_500_000_000u64);
        machine
            .boot_image(&kernel, Some(&initrd), DEFAULT_IMAGE_CMDLINE)
            .expect("boot input initramfs");
        let mut outcome = machine.run(0);
        let mut output = String::new();
        let mut injected = false;
        while !outcome.is_exit() && outcome.trap().is_none() && machine.executed() < budget {
            outcome = machine.run(2_000_000);
            output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            if !injected && output.contains("ROX_INPUT_OPEN_OK") {
                assert!(
                    machine.push_key(crate::KEY_A, 1),
                    "the keyboard must accept a synthetic key"
                );
                injected = true;
            }
        }
        let _ = std::fs::write("/tmp/rox-input-linux.log", &output);
        eprintln!(
            "linux input: {outcome:?} steps={} injected={injected} stats={:?}",
            machine.executed(),
            machine.keyboard_stats()
        );
        let tail: Vec<&str> = output.lines().rev().take(30).collect();
        for marker in [
            "ROX_INPUT_MODULES_OK",
            "ROX_INPUT_OPEN_OK",
            "ROX_INPUT_KEY_OK code=30 value=1",
            "ROX_INPUT_RC=0",
        ] {
            assert!(
                output.contains(marker),
                "Linux input test missing {marker}; tail: {:?}",
                tail.iter().rev().collect::<Vec<_>>()
            );
        }
        assert!(
            !output.contains("ROX_INPUT_NODEV") && !output.contains("ROX_INPUT_TIMEOUT"),
            "the guest did not see a virtio-input evdev node or event"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
        let stats = machine.keyboard_stats().unwrap();
        assert!(
            stats.events_delivered >= 2,
            "expected the key and SYN frames to reach the guest: {stats:?}"
        );
    }

    #[test]
    #[ignore = "long: boots a Linux initramfs whose console is the multiport hvc0"]
    fn linux_guest_uses_multiport_virtio_console() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        if !modules.contains_key("virtio_mmio.ko") {
            eprintln!("skipping Linux console test: module virtio_mmio.ko missing");
            return;
        }
        // The Alpine linux-virt kernel ships virtio_mmio as a module, so the device
        // (and therefore hvc0) only appears after this init loads it -- later than the
        // kernel tried to open its initial /dev/console. Once hvc0 is registered, emit
        // the markers through printk: that routes them over the multiport console data
        // queues without blocking on a tty open of a console that appeared late.
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
$BB mount -t devtmpfs devtmpfs /dev
$BB insmod /lib/modules/9p/virtio_mmio.ko 2>/dev/null
i=0
while [ ! -e /dev/hvc0 ] && [ $i -lt 30 ]; do i=$((i+1)); $BB sleep 0.1; done
$BB sleep 1
echo "<6>ROX_CONSOLE_INIT_OK" > /dev/kmsg
$BB sleep 1
echo "<6>ROX_CONSOLE_DONE" > /dev/kmsg
$BB poweroff -f
"#;
        let initrd = linux_module_initramfs(&modules, init, &[]).expect("build console initramfs");
        let mut machine = new_machine(256 * 1024 * 1024);
        machine.attach_console(HostConsole::new());
        let cmdline = "earlycon=pl011,0x09000000 console=hvc0 nokaslr kpti=off norandmaps";
        let budget = std::env::var("ROX_CONSOLE_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(1_500_000_000u64);
        let (outcome, output) =
            run_linux_initramfs_cmdline(&mut machine, &kernel, &initrd, budget, "console", cmdline);
        let _ = std::fs::write("/tmp/rox-console-pl011.log", &output);
        let host = machine.console().expect("console backend");
        let guest_output = String::from_utf8_lossy(host.output()).into_owned();
        let _ = std::fs::write("/tmp/rox-console-linux.log", &guest_output);
        eprintln!(
            "Linux console stats: {:?} host_bytes={} pl011_lines={}",
            machine.console_stats(),
            guest_output.len(),
            output.lines().count()
        );
        assert!(
            guest_output.contains("ROX_CONSOLE_INIT_OK"),
            "guest console did not write to hvc0; host tail: {:?}",
            guest_output
                .lines()
                .rev()
                .take(20)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
        );
        assert!(
            guest_output.contains("ROX_CONSOLE_DONE"),
            "guest console did not reach poweroff"
        );
        assert!(
            machine.console_stats().unwrap().bytes_out > 0,
            "console backend moved no bytes"
        );
        assert!(
            machine.console_stats().unwrap().control_messages > 0,
            "multiport control handshake never ran"
        );
        assert!(
            matches!(
                outcome,
                RunOutcome::Exit {
                    reason: ExitReason::PsciSystemOff,
                    ..
                }
            ),
            "expected PSCI SYSTEM_OFF, got {outcome:?}"
        );
    }

    #[test]
    #[ignore = "measurement: Linux boot wall time with and without virtio-9p"]
    fn linux_boot_9p_impact_measurement() {
        let Some((kernel, modules)) = linux_module_fixture() else {
            return;
        };
        let modules = module_names(&modules);
        if !modules.contains_key("9p.ko") {
            eprintln!("skipping 9P boot measurement: module 9p.ko missing");
            return;
        }
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc
$BB mount -t sysfs sysfs /sys
echo ROX_9P_BOOT_MARKER
while true; do $BB sleep 1; done
"#;
        let initrd = linux_module_initramfs(&modules, init, &[]).expect("build initramfs");
        let share = std::env::temp_dir().join(format!("rox-9p-impact-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&share);
        std::fs::create_dir_all(&share).unwrap();
        let budget = std::env::var("ROX_9P_IMPACT_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(150_000_000u64);
        for with_9p in [false, true] {
            let mut machine = new_machine(512 * 1024 * 1024);
            if with_9p {
                machine.attach_9p(&share, "roxshare").unwrap();
            }
            machine
                .boot_image(&kernel, Some(&initrd), DEFAULT_IMAGE_CMDLINE)
                .expect("boot");
            let start = std::time::Instant::now();
            let outcome = machine.run(budget);
            let wall = start.elapsed().as_secs_f64();
            eprintln!(
                "9P boot impact with_9p={with_9p} wall={wall:.3}s exec={} outcome={outcome:?}",
                outcome.executed()
            );
        }
        let _ = std::fs::remove_dir_all(&share);
    }

    #[test]
    #[ignore = "measurement: Linux boot wall time with and without virtio-net"]
    fn linux_boot_net_impact_measurement() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/images");
        let image_path = root.join("Image");
        let initrd_path = root.join("initramfs-virt");
        if !image_path.is_file() || !initrd_path.is_file() {
            eprintln!("skipping linux_boot_net_impact_measurement: images missing");
            return;
        }
        let initrd = std::fs::read(&initrd_path).unwrap();
        let budget = std::env::var("ROX_BOOT_BUDGET")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(150_000_000u64);
        for with_net in [false, true] {
            let mut machine = Machine::new(MachineConfig {
                ram_size: 512 * 1024 * 1024,
                cpu_id: 0,
                cpu_count: 1,
                execution: SmpExecution::Cooperative,
            })
            .unwrap();
            if with_net {
                machine.attach_net().unwrap();
            }
            machine
                .boot_image(&image_path, Some(&initrd), DEFAULT_IMAGE_CMDLINE)
                .unwrap();
            let start = std::time::Instant::now();
            let outcome = machine.run(budget);
            let wall = start.elapsed().as_secs_f64();
            let output = String::from_utf8_lossy(machine.uart_output()).into_owned();
            eprintln!(
                "linux net={with_net} wall={wall:.3}s executed={} lines={} outcome={:?} stats={:?}",
                outcome.executed(),
                output.lines().count(),
                outcome,
                machine.net_stats()
            );
            assert!(output.contains("Booting Linux"), "boot did not start");
            assert!(!output.contains("Wrong magic"), "bad virtio header");
            // The 150M-step slice stops before the driver model probes virtio-mmio on this
            // kernel, so the measurement asserts only that both boots reach the same
            // milestones; the attached device is idle and must not change the trace.
        }
    }

    /// The ACPI MCFG entry must describe the ECAM window of the attached host bridge.
    #[test]
    fn acpi_platform_reads_the_pci_host_ecam_window() {
        let machine = new_machine(8 * 1024 * 1024);
        let (ecam_base, ecam_size) = machine
            .memory()
            .bus()
            .with_device::<PciHost, _>(memmap::PCI_MMIO_BASE, |host| {
                (host.ecam_base(), host.ecam_size())
            })
            .expect("the machine registers a PciHost at the ECAM window base");
        let platform = machine.acpi_platform();
        assert_eq!(
            (platform.ecam_base, platform.ecam_size),
            (ecam_base, ecam_size)
        );
        assert_eq!(ecam_base, memmap::PCI_ECAM_BASE);
        assert_eq!(ecam_size, memmap::PCI_ECAM_SIZE);
        let tables =
            machine.acpi_tables_with(crate::acpi::AcpiTableAddresses::contiguous(0x0d00_0000));
        assert_eq!(tables.ecam_base(), ecam_base);
        assert_eq!(tables.start_bus(), 0);
        assert_eq!(tables.end_bus(), 0);
    }

    /// Boots Linux from the opt-in ACPI tables and pins down why ACPI cannot drive rox.
    ///
    /// The probe places an RSDP/XSDT with the opt-in MADT, IORT and MCFG plus the FADT,
    /// GTDT and DSDT that a firmware-provided platform would also carry, then boots a
    /// busybox initramfs with `acpi=force acpi_rsdp=<addr>`. Linux 6.6 consumes the tables
    /// and adopts PSCI from the FADT, but `acpi_early_init()` reallocates the root table
    /// through `acpi_os_ioremap()`, which on arm64 needs an EFI memory map
    /// (`arch/arm64/kernel/acpi.c`); a direct `Image` boot has none
    /// (`efi: UEFI not found.`), so the namespace load fails with `AE_NO_ACPI_TABLES`.
    /// No ACPI device (PL011 console, PCIe root bridge, ITS) is created: the init reports
    /// through `/dev/kmsg`, which is how the probe sees that userspace ran at all.
    ///
    /// The boot is wall-bounded at 180 s and aborted after 30 s without console progress.
    /// The assertions encode the documented outcome, so a kernel or firmware change that
    /// makes ACPI work fails this probe loudly instead of passing silently. The two
    /// recorded runs are in `tests/system/ACPI-BOOT.md`.
    #[test]
    #[ignore = "long: reproduces the documented ACPI-without-EFI blocker (180 s wall bound)"]
    fn linux_acpi_boot_probe_documents_the_efi_blocker() {
        const WALL: std::time::Duration = std::time::Duration::from_secs(180);
        const STALL: std::time::Duration = std::time::Duration::from_secs(30);
        let Some((kernel, _modules)) = linux_module_fixture() else {
            return;
        };
        let init = br#"#!/bin/sh
PATH=/bin
BB=/bin/busybox
$BB mount -t proc proc /proc 2>/dev/null
$BB mount -t sysfs sysfs /sys 2>/dev/null
$BB mount -t devtmpfs devtmpfs /dev 2>/dev/null
if [ ! -e /dev/kmsg ]; then $BB mknod /dev/kmsg c 1 11; fi
echo ROX_ACPI_INIT_MARKER > /dev/kmsg
echo ROX_ACPI_DEVICES=$($BB ls /sys/bus/acpi/devices 2>/dev/null | $BB wc -l) > /dev/kmsg
echo ROX_ACPI_FIRMWARE=$([ -d /sys/firmware/acpi ] && echo yes || echo no) > /dev/kmsg
"#;
        let initrd = linux_module_initramfs(&std::collections::BTreeMap::new(), init, &[])
            .expect("build the ACPI probe initramfs");
        let mut machine = new_machine(256 * 1024 * 1024);
        assert!(
            machine.enable_system_jit(),
            "the ACPI probe needs the system JIT to fit its 180 s wall bound"
        );
        // Keep the handoff out of the kernel image and the initrd: the image ends around
        // 34 MiB and this machine's DTB/initrd live in the top 1 MiB of RAM.
        let base = memmap::RAM_BASE + 64 * 1024 * 1024;
        let handoff = crate::acpi::boot_probe::handoff(
            base,
            &machine.acpi_tables_with(crate::acpi::AcpiTableAddresses::contiguous(base)),
        );
        for (address, bytes) in &handoff.regions {
            machine.ram_mut().write(*address, bytes).unwrap();
        }
        let cmdline = format!(
            "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr acpi=force acpi_rsdp={:#x}",
            handoff.rsdp
        );
        machine
            .boot_image(&kernel, Some(&initrd), &cmdline)
            .expect("boot the ACPI probe");

        let start = std::time::Instant::now();
        let mut outcome = machine.run(0);
        let mut stopped = "budget";
        let mut seen = 0;
        let mut last_progress = std::time::Instant::now();
        while !outcome.is_exit() && outcome.trap().is_none() {
            if start.elapsed() >= WALL {
                let steps = machine.executed();
                let log = String::from_utf8_lossy(machine.uart_output()).into_owned();
                panic!(
                    "the ACPI probe exceeded its 180 s wall bound at {steps} steps; tail: {:?}",
                    log.lines().rev().take(40).collect::<Vec<_>>()
                );
            }
            outcome = machine.run(5_000_000);
            let output = machine.uart_output();
            if output.len() != seen {
                seen = output.len();
                last_progress = std::time::Instant::now();
            }
            if String::from_utf8_lossy(output).contains("ROX_ACPI_FIRMWARE=") {
                stopped = "userspace";
                break;
            }
            if last_progress.elapsed() >= STALL {
                stopped = "stalled";
                break;
            }
        }
        let steps = machine.executed();
        let log = String::from_utf8_lossy(machine.uart_output()).into_owned();
        let tail: Vec<&str> = log
            .lines()
            .rev()
            .take(60)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        assert_eq!(
            stopped, "userspace",
            "the ACPI probe stopped as {stopped:?} after {steps} steps ({outcome:?}) before the \
             init reported through /dev/kmsg; tail: {tail:?}"
        );

        // The kernel saw and used the handoff: the RSDP and all six tables, plus PSCI
        // from the FADT.
        for marker in [
            "ACPI: RSDP 0x",
            "ACPI: XSDT 0x",
            "ACPI: APIC 0x",
            "ACPI: IORT 0x",
            "ACPI: MCFG 0x",
            "ACPI: FACP 0x",
            "ACPI: GTDT 0x",
            "ACPI: DSDT 0x",
            "psci: probing for conduit method from ACPI",
        ] {
            assert!(
                log.contains(marker),
                "the ACPI probe did not advertise or consume {marker:?}; tail: {tail:?}"
            );
        }

        // The documented blocker: no EFI memory map, so the table remap fails and the
        // namespace never loads. Userspace starts without a console and sees no ACPI
        // devices, which is why there is no ACPI PCIe or MSI-X.
        for marker in [
            "efi: UEFI not found.",
            "arch/arm64/kernel/acpi.c",
            "acpi_os_ioremap",
            "ACPI Error: AE_NO_ACPI_TABLES",
            "Warning: unable to open an initial console",
            "Run /init as init process",
            "ROX_ACPI_INIT_MARKER",
            "ROX_ACPI_DEVICES=0",
            "ROX_ACPI_FIRMWARE=no",
        ] {
            assert!(
                log.contains(marker),
                "the documented ACPI blocker changed: {marker:?} is missing; tail: {tail:?}"
            );
        }
        assert!(
            !log.contains("ACPI: PCI Root Bridge"),
            "an ACPI PCI root bridge exists, so ACPI now enumerates PCIe and this probe must \
             be rewritten to assert the successful path; tail: {tail:?}"
        );
        eprintln!(
            "ACPI probe: {steps} steps, {:.1} s, jit={:?}",
            start.elapsed().as_secs_f64(),
            machine.system_jit_stats().map(|stats| stats.guest_insns)
        );
    }
}
