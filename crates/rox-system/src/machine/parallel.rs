//! Host-thread vCPU executor: true parallel execution of the machine's vCPUs.
//!
//! This module is the opt-in [`SmpExecution::HostThreads`] backend. It is a child of
//! `machine`, so it can drive the private per-vCPU state directly, but it deliberately
//! never takes a machine-wide lock: there is no such lock any more.
//!
//! # What is shared and how
//!
//! | State | Type | Synchronisation |
//! |-------|------|-----------------|
//! | guest RAM | [`crate::shared_ram::SharedRam`] | one mutex per 4 KiB page |
//! | MMIO devices | `Mutex<MmioBus>` in `SystemMemory` | one bus mutex |
//! | GIC | `Arc<Mutex<Gic>>` | already shared |
//! | stage-1 regime and TLB | per vCPU [`CpuMemState`] | owned by the vCPU thread |
//! | exclusive monitor | [`GlobalMonitor`] | one mutex, only on LDXR/STXR/atomics |
//! | system counter, retired count | `AtomicU64` | relaxed, folded once per quantum |
//! | power state, CPU_ON mailboxes | `AtomicU64` per vCPU | release/acquire |
//! | console/virtio host state | a dedicated device thread owns it | DeviceWakeup condvar |
//! | optional system JIT | [`crate::jit::ThreadedJit`] | one execution gate + code-cache shard per vCPU; invalidation stops the world |
//!
//! The JIT row is the sharded replacement for the old single dispatcher mutex: a dispatch
//! takes only its vCPU's gate, while TLBI/SMC/code-hitting cache maintenance acquires every
//! gate, bumps a generation and drops translated code. Chain patches are release stores into
//! the shard's own cache, so they are never observed by another vCPU.
//!
//! # Safety argument
//!
//! There is no `unsafe` in this module. Each worker thread owns a `&mut Vcpu` and a
//! `CpuMemory` view over the shared `SystemMemory`; every piece of shared mutable state is
//! reached through a `Mutex` or an atomic. The scoped threads borrow disjoint fields of the
//! `Machine` (the `cpus` vec is split into one `&mut` per worker), so even Rust's aliasing
//! rules are enforced by the compiler rather than argued for.
//!
//! # Device polling
//!
//! The run spawns one extra scoped thread that owns the host-side console input queue and
//! the virtio-blk progress state. It polls once on entry, then sleeps on
//! [`crate::memory::DeviceWakeup`] and is woken by every guest MMIO write (a UART control
//! write or a virtio queue kick) with a 200 us fallback. No vCPU thread polls devices, so a
//! powered-off or spinning CPU 0 cannot delay the console or virtio completion. The queue
//! state is moved back into the machine when the run ends; cooperative mode never enters
//! this module and keeps its deterministic poll at the loop head.
//!
//! # Determinism
//!
//! This backend is **not deterministic**. Host scheduling decides which vCPU's store lands
//! first, so per-vCPU PCs, cycle counts and even console interleavings differ between runs of
//! the same image (see the measurements in the crate docs). Guests that rely on timing
//! (Linux's delay loop, timer calibration) may boot differently or not at all; use
//! cooperative mode for reproducible boots. The shared retired-instruction counter is folded
//! at quantum boundaries, so a multi-vCPU run can overshoot its budget by at most one quantum
//! per worker; the measurement harness bounds that overshoot instead of pretending the host
//! schedule is exact.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use super::*;

/// Power-state encoding (shared with the machine).
const PWR_OFF: u64 = POWER_OFF;
const PWR_PENDING: u64 = POWER_ON_PENDING;
const PWR_ON: u64 = POWER_ON;

/// The least a JIT dispatch may retire however little is left of the quantum: the longest
/// translated block ([crate::jit] caps blocks at 64 instructions).
const SOFT_QUANTUM_SLACK: u64 = 64;

/// Quantum for wall-clock host-thread runs when `ROX_SMP_PARALLEL_QUANTUM` is not set:
/// 65536 guest instructions (~40 us at 1.5 GIPS), amortising counter/budget/clock syncs.
const WALL_PARALLEL_QUANTUM: u32 = 1 << 16;

/// The smallest wall-clock counter step a vCPU publishes (2 us at the 62.5 MHz CNTFRQ).
const COUNTER_STEP: u64 = crate::sysreg::DEFAULT_CNTFRQ / 500_000;

/// Fallback interval for the device thread when no guest MMIO write wakes it.
///
/// A console input byte queued between machine runs is picked up within this bound even
/// while every vCPU is parked, and a virtio queue kick wakes the thread immediately through
/// [`crate::memory::DeviceWakeup`].
const DEVICE_POLL_TIMEOUT: Duration = Duration::from_micros(200);

/// Read-only per-run context shared by every worker.
struct Shared<'a> {
    memory: &'a SystemMemory,
    monitor: &'a GlobalMonitor,
    gic: &'a SharedGic,
    run: &'a ParallelRun<'a>,
    /// First address past RAM (the secondary stack pointer).
    ram_end: u64,
    /// MPIDR affinities, used by PSCI target lookup.
    affinities: &'a [u64],
    /// Per-vCPU "the GIC changed" hints, set by the GIC wake hook: a vCPU samples the GIC at
    /// its next dispatch instead of locking the GIC mutex on every quantum.
    irq_hints: &'a IrqHints,
    /// The worker threads, for wake-ups: GIC changes, PSCI `CPU_ON`, the end of the run.
    parker: &'a Parker,
    /// A firmware (UEFI) boot: unknown SMCCC calls return NOT_SUPPORTED instead of trapping.
    firmware: bool,
    /// The sharded system JIT, when the machine opted in.
    ///
    /// Each vCPU has its own execution gate and code-cache shard, so dispatches on different
    /// vCPUs run concurrently. Only a whole-machine invalidation (TLBI, SMC, cache
    /// maintenance that hits code) takes every gate and stops the world.
    jit: Option<&'a crate::jit::ThreadedJit>,
    /// Idle pacing, when the front end asked for it ([`Machine::set_realtime_idle`]).
    idle: Option<&'a IdleState>,
    /// The wall-clock counter ([`Machine::set_wall_clock`]): the reference clock and how far
    /// idle warps moved the counter ahead of it.
    wall: Option<(WallClock, &'a AtomicU64)>,
}

impl Shared<'_> {
    /// End the run with `result` and wake every parked worker so it sees the stop at once.
    fn finish(&self, result: RunOutcome) {
        self.run.finish(result);
        for index in 0..MAX_VCPUS {
            self.parker.wake_one(index);
        }
        // The device thread waits on the MMIO sequence; without a kick it would only see the
        // stop at its poll timeout, and every run (a 10 ms front-end slice) paid that.
        self.memory.device_wakeup().notify();
    }

    /// Fold `stepped` retired instructions into the system counter: one tick each, or (with a
    /// wall clock) a move to the wall clock.
    fn advance_counter(&self, stepped: u64) {
        match self.wall {
            Some((clock, ahead)) => {
                let target = clock
                    .target(std::time::Instant::now())
                    .wrapping_add(ahead.load(Ordering::Relaxed));
                // Only write the shared line when this vCPU moves the counter by at least
                // COUNTER_STEP ticks: every vCPU calls this once per quantum, and a
                // compare-and-swap per call on a line all of them write was a tenth of the
                // host CPU time of a 4-vCPU boot.
                if self.run.counter.load(Ordering::Relaxed).saturating_add(COUNTER_STEP) <= target {
                    self.run.counter.fetch_max(target, Ordering::AcqRel);
                }
            }
            None => {
                self.run.counter.fetch_add(stepped, Ordering::Relaxed);
            }
        }
    }

    /// An idle warp moved the counter to `to`: keep the wall clock running from there.
    fn note_warp(&self, to: u64) {
        if let Some((clock, ahead)) = self.wall {
            let now = clock.target(std::time::Instant::now());
            ahead.fetch_max(to.saturating_sub(now), Ordering::AcqRel);
        }
    }
}

/// Which vCPUs are parked in `WFI` and until when, for idle pacing.
///
/// A vCPU that executes `WFI` with no interrupt pending parks its host thread
/// ([std::thread::park_timeout]) instead of spinning through the guest's idle loop. Every
/// GIC change that can make an interrupt pending unparks the parked threads (the
/// [crate::gic::Gic::set_wake_hook] hook, called under the GIC lock, so a wake-up between the
/// sleeper's pending check and its park is never lost), and the park times out at the
/// vCPU's timer deadline (at most [`MAX_IDLE_POLL`]). It resumes when an interrupt is
/// pending for it, when the system counter (advanced by the vCPUs that still run) passes its
/// timer deadline, or when the run stops. When every online
/// vCPU is parked, the counter jumps straight to the earliest deadline, so an idle machine
/// costs no host time; with no deadline armed at all the run ends so the front end can
/// deliver input (the cooperative backend's warp, see [`Machine::set_idle_warp`]).
struct IdleState {
    /// Bit i: vCPU i is parked.
    mask: AtomicU32,
    /// Parked vCPU i's timer deadline (counter value), `u64::MAX` when none is armed.
    deadline: [AtomicU64; MAX_VCPUS],
}

/// See [Shared::irq_hints].
struct IrqHints([PaddedFlag; MAX_VCPUS]);

/// One cache line per hint: every vCPU reads its own hint at each dispatch, so hints sharing
/// a line would make every GIC change (and every clear) bounce it between all the vCPUs.
#[repr(align(64))]
struct PaddedFlag(AtomicBool);

impl core::ops::Deref for PaddedFlag {
    type Target = AtomicBool;
    fn deref(&self) -> &AtomicBool {
        &self.0
    }
}

/// One cache line per shared atomic counter to prevent false sharing between vCPU threads.
#[repr(align(64))]
struct PaddedU64(AtomicU64);

impl core::ops::Deref for PaddedU64 {
    type Target = AtomicU64;
    fn deref(&self) -> &AtomicU64 {
        &self.0
    }
}

impl IrqHints {
    fn raise(&self, target: Option<usize>) {
        if let Some(cpu) = target {
            if let Some(hint) = self.0.get(cpu)
                && !hint.load(Ordering::Relaxed)
            {
                hint.store(true, Ordering::Release);
            }
            return;
        }
        for hint in &self.0 {
            if !hint.load(Ordering::Relaxed) {
                hint.store(true, Ordering::Release);
            }
        }
    }
}

/// The vCPU worker threads a GIC change may have to wake.
struct Parker {
    /// Bit i: vCPU i's thread is parked or about to park.
    sleeping: AtomicU32,
    threads: Mutex<[Option<std::thread::Thread>; MAX_VCPUS]>,
}

impl Parker {
    fn wake_one(&self, index: usize) {
        if let Some(Some(thread)) = self.threads.lock().unwrap().get(index) {
            thread.unpark();
        }
    }

    fn wake(&self, target: Option<usize>) {
        let sleeping = self.sleeping.load(Ordering::SeqCst);
        if sleeping == 0 {
            return;
        }
        if let Some(cpu) = target {
            if sleeping & (1 << cpu) != 0 {
                self.wake_one(cpu);
            }
            return;
        }
        let threads = self.threads.lock().unwrap();
        for (index, thread) in threads.iter().enumerate() {
            if sleeping & (1 << index) != 0
                && let Some(thread) = thread
            {
                thread.unpark();
            }
        }
    }
}

/// How long a wholly idle machine with no timer armed waits for an interrupt before the run
/// ends so the front end can deliver console input.
const IDLE_HANDBACK: Duration = Duration::from_millis(10);

/// Longest single sleep of a parked vCPU between wake-up checks.
const MAX_IDLE_POLL: Duration = Duration::from_millis(1);

/// Mutable per-run bookkeeping (hot atomics padded to separate cache lines).
struct ParallelRun<'a> {
    /// Architectural system counter (CNTVCT base), advanced by retired instructions.
    counter: PaddedU64,
    /// Instructions retired by every vCPU.
    executed: PaddedU64,
    /// Set by the first terminal outcome; every worker stops at its next check.
    stop: PaddedFlag,
    /// Absolute retired-instruction budget for this run.
    target: u64,
    /// First terminal outcome.
    outcome: Mutex<Option<RunOutcome>>,
    /// PSCI power state per vCPU (PWR_*), owned by the machine so it survives a run.
    power: &'a [AtomicU64; MAX_VCPUS],
    /// PSCI CPU_ON entry-point mailbox (machine-owned).
    entry: &'a [AtomicU64; MAX_VCPUS],
    /// PSCI CPU_ON context-id mailbox (machine-owned).
    context: &'a [AtomicU64; MAX_VCPUS],
}

impl<'a> ParallelRun<'a> {
    fn new(
        executed: u64,
        counter: u64,
        target: u64,
        power: &'a [AtomicU64; MAX_VCPUS],
        entry: &'a [AtomicU64; MAX_VCPUS],
        context: &'a [AtomicU64; MAX_VCPUS],
    ) -> Self {
        ParallelRun {
            counter: PaddedU64(AtomicU64::new(counter)),
            executed: PaddedU64(AtomicU64::new(executed)),
            stop: PaddedFlag(AtomicBool::new(false)),
            target,
            outcome: Mutex::new(None),
            power,
            entry,
            context,
        }
    }

    fn finish(&self, result: RunOutcome) {
        let mut slot = self.outcome.lock().unwrap();
        if slot.is_none() {
            *slot = Some(result);
        }
        self.stop.store(true, Ordering::Release);
    }

    fn all_off(&self) -> bool {
        self.power[..MAX_VCPUS]
            .iter()
            .all(|state| state.load(Ordering::Acquire) == PWR_OFF)
    }
}

fn state_code(code: u64) -> VcpuState {
    match code {
        PWR_ON => VcpuState::On,
        PWR_PENDING => VcpuState::OnPending,
        _ => VcpuState::Off,
    }
}

/// Host-side device state owned by the dedicated device thread.
///
/// It is moved out of the machine for the duration of a run, so the poller needs no mutex
/// and no vCPU thread ever touches it. Between runs the machine fields hold it again.
struct HostDevices {
    input: VecDeque<u8>,
    line: bool,
    rx_queued: bool,
    disk: Option<BlockDisk>,
    queue: VirtioBlockQueue,
    virtio_line: bool,
    block_bus: VirtioBus,
    network: Option<HostNetwork>,
    net_queue: VirtioNetQueue,
    net_line: bool,
    net_bus: VirtioBus,
    share: Option<HostShare>,
    ninep_queue: Virtio9pQueue,
    ninep_line: bool,
    ninep_bus: VirtioBus,
    console: Option<HostConsole>,
    console_queue: VirtioConsoleQueue,
    console_virtio_line: bool,
    rng: Option<VirtioRng>,
    rng_queue: VirtioRngQueue,
    rng_line: bool,
    balloon: Option<VirtioBalloon>,
    balloon_queue: VirtioBalloonQueue,
    balloon_line: bool,
    balloon_bus: VirtioBus,
    input_keyboard: VirtioInputSlot,
    input_tablet: VirtioInputSlot,
}

impl HostDevices {
    fn poll(&mut self, shared: &Shared<'_>) {
        // The ITS is command-queue driven and has no host-side interrupt, so the device
        // thread drains it on every poll (MMIO writes wake the thread immediately).
        super::poll_its_now(shared.memory);
        // A fw_cfg DMA descriptor (UEFI firmware boots) is serviced the same way.
        super::firmware::poll_fw_cfg_now(shared.memory);
        // NVMe/xHCI keep their state on the bus; polling them is one bus lookup.
        super::windev::poll_pci_functions_now(shared.memory, shared.gic);
        if !self.input.is_empty() || self.line || self.rx_queued {
            poll_console_now(
                shared.memory,
                shared.gic,
                &mut self.input,
                &mut self.line,
                &mut self.rx_queued,
            );
        }
        if self.disk.is_some() || self.virtio_line {
            poll_virtio_now(
                shared.memory,
                shared.gic,
                self.block_bus,
                &mut self.disk,
                &mut self.queue,
                &mut self.virtio_line,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
        if self.network.is_some() || self.net_line {
            poll_net_now(
                shared.memory,
                shared.gic,
                self.net_bus,
                &mut self.network,
                &mut self.net_queue,
                &mut self.net_line,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
        if self.share.is_some() || self.ninep_line {
            poll_9p_now(
                shared.memory,
                shared.gic,
                self.ninep_bus,
                &self.share,
                &mut self.ninep_queue,
                &mut self.ninep_line,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
        // The device thread wakes on every MMIO write and at least every 200 us, so the
        // console's host-input side is drained without a guest kick.
        if self.console.is_some() || self.console_virtio_line {
            poll_virtio_console_now(
                shared.memory,
                shared.gic,
                &mut self.console,
                &mut self.console_queue,
                &mut self.console_virtio_line,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
        if self.rng.is_some() || self.rng_line {
            poll_rng_now(
                shared.memory,
                shared.gic,
                &mut self.rng,
                &mut self.rng_queue,
                &mut self.rng_line,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
        if self.balloon.is_some() || self.balloon_line {
            poll_balloon_now(
                shared.memory,
                shared.gic,
                self.balloon_bus,
                &mut self.balloon,
                &mut self.balloon_queue,
                &mut self.balloon_line,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
        // Input events are host-driven, like console input; the device thread's 200 us
        // fallback and every guest MMIO write bound delivery latency.
        if self.input_keyboard.attached() || self.input_keyboard.line {
            poll_input_now(
                shared.memory,
                shared.gic,
                &mut self.input_keyboard,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
        if self.input_tablet.attached() || self.input_tablet.line {
            poll_input_now(
                shared.memory,
                shared.gic,
                &mut self.input_tablet,
                shared.run.executed.load(Ordering::Relaxed),
            );
        }
    }
}

/// The dedicated device-polling thread.
///
/// It polls once on entry (so input queued before the run is visible before the first vCPU
/// instruction), then wakes on every guest MMIO write or on the timeout. It never depends on
/// the boot vCPU: if CPU 0 powers off or spins, console input and virtio completion are still
/// serviced.
fn run_devices(shared: &Shared<'_>, mut devices: HostDevices) -> HostDevices {
    let wakeup = shared.memory.device_wakeup();
    loop {
        let seen = wakeup.sequence();
        devices.poll(shared);
        if shared.run.stop.load(Ordering::Acquire) {
            break;
        }
        wakeup.wait_for_change(seen, DEVICE_POLL_TIMEOUT);
        if shared.run.stop.load(Ordering::Acquire) {
            break;
        }
    }
    devices
}

/// Run every vCPU on its own host thread for at most `budget` instructions.
pub(super) fn run(machine: &mut Machine, budget: u64) -> RunOutcome {
    if budget == 0 {
        return RunOutcome::BudgetExhausted {
            executed: machine.executed,
        };
    }
    let target = machine.executed.saturating_add(budget);
    let base_quantum = parallel_quantum(machine.wall.is_some(), WALL_PARALLEL_QUANTUM);
    let quantum = base_quantum.min(budget.min(u64::from(u32::MAX)) as u32).max(1);
    let affinities: Vec<u64> = machine.cpus.iter().map(|vcpu| vcpu.affinity).collect();
    let ram_end = memmap::ram_end(machine.config.ram_size);
    let wall_clock = machine.wall;
    let wall_ahead = AtomicU64::new(0);
    let firmware = machine.fw_cfg_kick.is_some();
    let idle_state = machine.pacer.is_some().then(|| IdleState {
        mask: AtomicU32::new(0),
        deadline: core::array::from_fn(|_| AtomicU64::new(u64::MAX)),
    });
    let parker = std::sync::Arc::new(Parker {
        sleeping: AtomicU32::new(0),
        threads: Mutex::new(core::array::from_fn(|_| None)),
    });
    let irq_hints = std::sync::Arc::new(IrqHints(core::array::from_fn(|_| PaddedFlag(AtomicBool::new(true)))));
    {
        let parker = parker.clone();
        let hints = irq_hints.clone();
        machine
            .gic
            .lock()
            .unwrap()
            .set_wake_hook(Some(std::sync::Arc::new(move |target| {
                hints.raise(target);
                parker.wake(target);
            })));
    }

    let Machine {
        memory,
        monitor,
        gic,
        cpus,
        counter,
        executed,
        power,
        power_entry,
        power_context,
        config: _,
        console_input,
        console_line,
        console_rx_queued,
        block_disk,
        block_queue,
        virtio_line,
        block_bus,
        network,
        net_queue,
        net_line,
        net_bus,
        share,
        ninep_queue,
        ninep_line,
        ninep_bus,
        console,
        console_queue,
        console_virtio_line,
        rng,
        rng_queue,
        rng_line,
        balloon,
        balloon_queue,
        balloon_line,
        balloon_bus,
        input_keyboard,
        input_tablet,
        threaded_jit,
        wall,
        ..
    } = machine;
    let jit = threaded_jit.as_deref();

    let run = ParallelRun::new(
        *executed,
        *counter,
        target,
        power,
        power_entry,
        power_context,
    );
    let memory: &SystemMemory = memory;
    let shared = Shared {
        memory,
        monitor,
        gic,
        run: &run,
        ram_end,
        affinities: &affinities,
        irq_hints: &irq_hints,
        parker: &parker,
        firmware,
        jit,
        idle: idle_state.as_ref(),
        wall: wall_clock.map(|clock| (clock, &wall_ahead)),
    };

    let (boot, secondaries) = cpus.split_first_mut().expect("at least one vCPU");
    let devices = HostDevices {
        input: core::mem::take(console_input),
        line: *console_line,
        rx_queued: *console_rx_queued,
        disk: block_disk.take(),
        queue: core::mem::take(block_queue),
        virtio_line: *virtio_line,
        block_bus: *block_bus,
        network: network.take(),
        net_queue: core::mem::take(net_queue),
        net_line: *net_line,
        net_bus: *net_bus,
        share: share.take(),
        ninep_queue: core::mem::take(ninep_queue),
        ninep_line: *ninep_line,
        ninep_bus: *ninep_bus,
        console: console.take(),
        console_queue: core::mem::take(console_queue),
        console_virtio_line: *console_virtio_line,
        rng: rng.take(),
        rng_queue: core::mem::take(rng_queue),
        rng_line: *rng_line,
        balloon: balloon.take(),
        balloon_queue: core::mem::take(balloon_queue),
        balloon_line: *balloon_line,
        balloon_bus: *balloon_bus,
        input_keyboard: core::mem::take(input_keyboard),
        input_tablet: core::mem::take(input_tablet),
    };

    let shared_ref: &Shared<'_> = &shared;
    let devices = std::thread::scope(|scope| {
        // The device thread is independent of every vCPU thread: it owns the host-side
        // console/virtio state and is woken by MMIO writes (or by its timeout).
        let devices = scope.spawn(move || run_devices(shared_ref, devices));
        scope.spawn(move || run_vcpu(shared_ref, 0, boot, quantum));
        for (offset, vcpu) in secondaries.iter_mut().enumerate() {
            let index = offset + 1;
            scope.spawn(move || run_vcpu(shared_ref, index, vcpu, quantum));
        }
        devices.join().unwrap()
    });
    *console_input = devices.input;
    *console_line = devices.line;
    *console_rx_queued = devices.rx_queued;
    *block_disk = devices.disk;
    *block_queue = devices.queue;
    *virtio_line = devices.virtio_line;
    *block_bus = devices.block_bus;
    *network = devices.network;
    *net_queue = devices.net_queue;
    *net_line = devices.net_line;
    *net_bus = devices.net_bus;
    *share = devices.share;
    *ninep_queue = devices.ninep_queue;
    *ninep_line = devices.ninep_line;
    *ninep_bus = devices.ninep_bus;
    *console = devices.console;
    *console_queue = devices.console_queue;
    *console_virtio_line = devices.console_virtio_line;
    *rng = devices.rng;
    *rng_queue = devices.rng_queue;
    *rng_line = devices.rng_line;
    *balloon = devices.balloon;
    *balloon_queue = devices.balloon_queue;
    *balloon_line = devices.balloon_line;
    *balloon_bus = devices.balloon_bus;
    *input_keyboard = devices.input_keyboard;
    *input_tablet = devices.input_tablet;

    // Publish the final power state back onto the machine: a PSCI CPU_ON that was committed
    // but not yet applied by the target thread stays OnPending across runs, and a vCPU that
    // powered itself off stays Off.
    for (index, vcpu) in cpus.iter_mut().enumerate() {
        vcpu.state = state_code(run.power[index].load(Ordering::Acquire));
    }
    gic.lock().unwrap().set_wake_hook(None);
    *executed = run.executed.load(Ordering::Relaxed);
    *counter = run.counter.load(Ordering::Relaxed);
    if let Some(clock) = wall.as_mut() {
        clock.follow(*counter, std::time::Instant::now());
    }
    let outcome = run.outcome.lock().unwrap().take();
    outcome.unwrap_or(RunOutcome::BudgetExhausted {
        executed: *executed,
    })
}

/// One vCPU's worker loop.
fn run_vcpu(shared: &Shared<'_>, index: usize, vcpu: &mut Vcpu, quantum: u32) {
    shared.parker.threads.lock().unwrap()[index] = Some(std::thread::current());
    let mut backoff = Duration::from_micros(50);
    let affinities = shared.affinities;
    let mut regime_dirty = true;
    let mut regime_now = (vcpu.cpu.mmu_config(), vcpu.cpu.el());
    'outer: loop {
        if shared.run.stop.load(Ordering::Acquire) {
            break;
        }
        match shared.run.power[index].load(Ordering::Acquire) {
            PWR_OFF => {
                if shared.run.all_off() {
                    shared.finish(RunOutcome::Exit {
                        reason: ExitReason::AllCpusOff,
                        executed: shared.run.executed.load(Ordering::Relaxed),
                    });
                    break;
                }
                // Park until a PSCI CPU_ON (or the end of the run) unparks this thread.
                let bit = 1u32 << index;
                shared.parker.sleeping.fetch_or(bit, Ordering::SeqCst);
                if shared.run.power[index].load(Ordering::Acquire) == PWR_OFF
                    && !shared.run.stop.load(Ordering::Acquire)
                {
                    std::thread::park_timeout(backoff);
                }
                shared.parker.sleeping.fetch_and(!bit, Ordering::SeqCst);
                backoff = (backoff * 2).min(Duration::from_millis(10));
                continue;
            }
            PWR_PENDING => {
                // PSCI CPU_ON committed by a sibling: apply it on this vCPU's own thread, so
                // the context reset is not racing this vCPU's execution.
                let entry = shared.run.entry[index].load(Ordering::Relaxed);
                let context = shared.run.context[index].load(Ordering::Relaxed);
                let affinity = affinities.get(index).copied().unwrap_or(0) as u32;
                vcpu.cpu.reset(affinity, entry, shared.ram_end);
                // A CPU_ON resets the PE; drop any translations and ASID bookkeeping
                // cached by its previous life.
                vcpu.mem.reset_translation();
                vcpu.cpu.state_mut().set_xr(0, context);
                vcpu.cpu
                    .sysregs_mut()
                    .set_cntvct_el0(shared.run.counter.load(Ordering::Relaxed));
                let regime = vcpu.cpu.mmu_config();
                let el = vcpu.cpu.el();
                vcpu.mem.set_regime(regime, el);
                regime_now = (regime, el);
                regime_dirty = false;
                shared.gic.lock().unwrap().reset_cpu(index);
                shared.run.power[index].store(PWR_ON, Ordering::Release);
                backoff = Duration::from_micros(50);
                continue;
            }
            _ => {}
        }
        backoff = Duration::from_micros(50);
        vcpu.cpu
            .sysregs_mut()
            .set_cntvct_el0(shared.run.counter.load(Ordering::Relaxed));

        let done_base = shared.run.executed.load(Ordering::Relaxed);
        if done_base >= shared.run.target {
            shared.finish(RunOutcome::BudgetExhausted { executed: done_base });
            break 'outer;
        }
        let budget_left = shared.run.target - done_base;
        let turn_cap = u64::from(quantum).min(budget_left) as u32;
        let mut stepped = 0u32;
        let mut waited = false;
        while stepped < turn_cap {
            if shared.run.stop.load(Ordering::Relaxed) {
                break 'outer;
            }
            if regime_dirty {
                regime_dirty = false;
                let regime = vcpu.cpu.mmu_config();
                let el = vcpu.cpu.el();
                vcpu.mem.set_regime(regime, el);
                regime_now = (regime, el);
            }
            // A JIT dispatch retires up to the remaining part of this vCPU's quantum. It takes
            // only this vCPU's execution gate and code-cache shard, so a sibling dispatches
            // concurrently; translation, chain patching and cache growth are single-writer
            // per shard.
            // The quantum is soft: a block longer than what is left of it still runs whole
            // (so a quantum boundary never makes the interpreter step into the middle of a
            // block, which would translate a new block at every such PC). Only the run's
            // budget is a hard cap.
            let remaining = u64::from(turn_cap - stepped)
                .max(SOFT_QUANTUM_SLACK)
                .min(budget_left - u64::from(stepped));
            match jit_attempt(shared, index, vcpu, regime_now, remaining) {
                JitAttempt::Wait(insns) => {
                    vcpu.cpu.clear_wait_pending();
                    if vcpu.cpu.mmu_sync_pending() {
                        regime_dirty = true;
                    }
                    stepped = stepped.saturating_add(insns.min(u64::from(u32::MAX)) as u32);
                    if !after_wfi(shared, vcpu) {
                        wfe_wait(shared, index, vcpu);
                        // End the quantum: the counter, the GIC sample and the shared
                        // totals are refreshed before the guest re-checks its condition
                        // (a timing loop around `WFE` measurably needs it).
                        break;
                    } else if shared.idle.is_some() {
                        waited = true;
                        break;
                    }
                    if vcpu.cpu.sysregs().timer_needs_service()
                        && let Some(irq) = vcpu.cpu.service_timer()
                    {
                        shared.gic.lock().unwrap().assert_irq_cpu(index, irq);
                    }
                    continue;
                }
                JitAttempt::Ran(insns) if insns > 0 => {
                    if vcpu.cpu.mmu_sync_pending() {
                        regime_dirty = true;
                    }
                    stepped = stepped.saturating_add(insns.min(u64::from(u32::MAX)) as u32);
                    if vcpu.cpu.sysregs().timer_needs_service()
                        && let Some(irq) = vcpu.cpu.service_timer()
                    {
                        shared.gic.lock().unwrap().assert_irq_cpu(index, irq);
                    }
                    continue;
                }
                JitAttempt::Cold => {
                    let cold_limit = u64::from(turn_cap - stepped).min(64);
                    match run_cold_line(shared, index, vcpu, cold_limit, &mut stepped) {
                        Some(outcome) => {
                            let total = done_base + u64::from(stepped);
                            shared.finish(with_executed(outcome, total));
                            break 'outer;
                        }
                        None => {
                            regime_dirty = true;
                            continue;
                        }
                    }
                }
                JitAttempt::Fallback { retired } if retired > 0 => {
                    if vcpu.cpu.mmu_sync_pending() {
                        regime_dirty = true;
                    }
                    stepped = stepped.saturating_add(retired.min(u64::from(u32::MAX)) as u32);
                    if stepped >= turn_cap {
                        break;
                    }
                    // Fall through: the dispatcher already retired the block prefix and the
                    // interpreter executes the one instruction it handed back.
                }
                JitAttempt::Stop(outcome) => {
                    let total = done_base + u64::from(stepped);
                    shared.finish(with_executed(outcome, total));
                    break 'outer;
                }
                JitAttempt::Ran(_) | JitAttempt::Fallback { .. } | JitAttempt::Interp => {}
            }
            regime_dirty = true;
            match step(shared, index, vcpu) {
                StepResult::Continue => stepped += 1,
                StepResult::Wait => {
                    stepped += 1;
                    if !after_wfi(shared, vcpu) {
                        wfe_wait(shared, index, vcpu);
                        // End the quantum: the counter, the GIC sample and the shared
                        // totals are refreshed before the guest re-checks its condition
                        // (a timing loop around `WFE` measurably needs it).
                        break;
                    } else if shared.idle.is_some() {
                        waited = true;
                        break;
                    }
                }
                StepResult::Halted => {
                    if shared.run.all_off() {
                        shared.finish(RunOutcome::Exit {
                            reason: ExitReason::AllCpusOff,
                            executed: done_base + u64::from(stepped),
                        });
                        break 'outer;
                    }
                    break;
                }
                StepResult::Stop(outcome) => {
                    let total = done_base + u64::from(stepped);
                    shared.finish(with_executed(outcome, total));
                    break 'outer;
                }
            }
        }
        shared.advance_counter(u64::from(stepped));
        shared
            .run
            .executed
            .fetch_add(u64::from(stepped), Ordering::Relaxed);

        if waited {
            idle_wait(shared, index, vcpu);
        }
    }
}

/// Interpret a short straight-line cold EL0 run on this vCPU thread.
fn run_cold_line(
    shared: &Shared<'_>,
    index: usize,
    vcpu: &mut Vcpu,
    limit: u64,
    stepped: &mut u32,
) -> Option<RunOutcome> {
    let mut done = 0u64;
    while done < limit {
        let pc = vcpu.cpu.state().pc;
        let word = if done > 0 {
            if vcpu.cpu.el() != 0 || pc >= (1u64 << 55) || vcpu.cpu.mmu_sync_pending() {
                break;
            }
            let view = CpuMemory::new(shared.memory, &vcpu.mem);
            match view.fetch(pc) {
                Ok(w) if w >> 26 != 0b110101 => w,
                _ => break,
            }
        } else {
            0
        };
        let _ = word;
        let before_pc = pc;
        match step(shared, index, vcpu) {
            StepResult::Continue => {
                *stepped += 1;
                done += 1;
                if vcpu.cpu.state().pc != before_pc.wrapping_add(4) {
                    break;
                }
            }
            StepResult::Wait => {
                *stepped += 1;
                break;
            }
            StepResult::Halted => break,
            StepResult::Stop(outcome) => return Some(outcome),
        }
    }
    None
}

/// Lock-free fast-path check for whether `index` has a deliverable IRQ.
///
/// The GIC wake hook raises `irq_hints[index]` under the GIC lock on every mutation that can
/// make an interrupt deliverable to `index`. Clearing the hint *while holding the GIC lock*
/// guarantees no wakeup between the check and the clear can be lost, so the fast path never
/// touches the GIC mutex.
#[inline]
fn has_pending_irq(shared: &Shared<'_>, index: usize, cpu: &ArmCpu) -> bool {
    if cpu.irq_masked() {
        return false;
    }
    let hint = &shared.irq_hints.0[index];
    if !hint.load(Ordering::Acquire) {
        return false;
    }
    let gic = shared.gic.lock().unwrap();
    let pending = gic.pending_irq_cpu(index).is_some();
    if !pending {
        hint.store(false, Ordering::Release);
    }
    pending
}

/// Whether the instruction the vCPU just retired (a wait) was `WFI` rather than `WFE`.
fn after_wfi(shared: &Shared<'_>, vcpu: &Vcpu) -> bool {
    const WFI: u32 = 0xd503_207f;
    let pc = vcpu.cpu.state().pc.wrapping_sub(4);
    CpuMemory::new(shared.memory, &vcpu.mem)
        .fetch(pc)
        .is_ok_and(|word| word == WFI)
}

/// Longest a `WFE` waits for its event: Linux's event stream (`CNTKCTL_EL1.EVNTEN`) wakes
/// a `WFE` every 100 us, so no guest relies on waiting longer.
const WFE_TIMEOUT: Duration = Duration::from_micros(100);

/// Wait for the event a `WFE` vCPU `index` just retired is waiting for.
///
/// The guest pattern is `LDXR` + compare + `WFE` (`smp_cond_load_*`, the queued spinlocks):
/// the event is the global monitor losing the reservation, i.e. another vCPU writing the
/// reserved location. Plain stores of other host threads do not go through the monitor, so
/// the wait polls the reserved bytes (and the reservation) instead, plus the GIC (an
/// interrupt is a wake-up event even when masked) and the run's stop flag, and gives up
/// after [`WFE_TIMEOUT`]. A `WFE` without a reservation (an `SEV`-based protocol: `SEV` is
/// not modelled) just retires. Spinning here instead of ending the quantum keeps the vCPU
/// off the shared run state and out of the guest's spin loop; after a short busy phase the
/// thread yields between polls, so the lock holder gets the host CPU.
fn wfe_wait(shared: &Shared<'_>, index: usize, vcpu: &mut Vcpu) {
    let waited = wfe_poll(shared, index, vcpu);
    if waited {
        // Time passed: a `WFE`-based delay loop (`__delay` with the event stream) reads the
        // counter next, so move it on now rather than at the end of the quantum.
        shared.advance_counter(0);
        vcpu.cpu
            .sysregs_mut()
            .set_cntvct_el0(shared.run.counter.load(Ordering::Relaxed));
    }
}

/// [wfe_wait]'s polling loop; returns whether it waited at all.
fn wfe_poll(shared: &Shared<'_>, index: usize, vcpu: &Vcpu) -> bool {
    let state = vcpu.cpu.state();
    if !state.exclusive_valid {
        core::hint::spin_loop();
        return false;
    }
    let size = usize::from(state.exclusive_size).clamp(1, 16);
    let Ok(translation) =
        vcpu.mem
            .translate(shared.memory, state.exclusive_addr, crate::mmu::Access::Read, size as u64)
    else {
        return false;
    };
    let pa = translation.pa;
    let Some(Some(reserved)) = shared.monitor.peek_value(index, pa, size as u8) else {
        return false;
    };
    let start = std::time::Instant::now();
    let mut polls = 0u32;
    loop {
        if polls < 256 {
            for _ in 0..32 {
                core::hint::spin_loop();
            }
        } else {
            std::thread::yield_now();
        }
        polls += 1;
        let mut now = [0u8; 16];
        if shared.memory.ram().read(pa, &mut now[..size]).is_err() || now[..size] != reserved[..size]
        {
            return true;
        }
        if polls.is_multiple_of(16)
            && (shared.run.stop.load(Ordering::Acquire)
                || start.elapsed() >= WFE_TIMEOUT
                || shared.monitor.peek_value(index, pa, size as u8).is_none()
                || shared.gic.lock().unwrap().pending_irq_cpu(index).is_some())
        {
            return true;
        }
    }
}

/// Park vCPU `index` after a `WFI` until it has something to do ([`IdleState`]).
#[cold]
fn idle_wait(shared: &Shared<'_>, index: usize, vcpu: &mut Vcpu) {
    let Some(idle) = shared.idle else {
        return;
    };
    let deadline = vcpu
        .cpu
        .sysregs()
        .next_unfired_timer_deadline()
        .unwrap_or(u64::MAX);
    let bit = 1u32 << index;
    idle.deadline[index].store(deadline, Ordering::Release);
    idle.mask.fetch_or(bit, Ordering::AcqRel);
    // Announce the park before the pending check below, so a GIC change after the check
    // unparks this thread (or leaves it a token) instead of being missed.
    shared.parker.sleeping.fetch_or(bit, Ordering::SeqCst);
    // When the wholly idle machine started waiting with nothing armed (see below).
    let mut handback: Option<std::time::Instant> = None;
    loop {
        if shared.run.stop.load(Ordering::Acquire)
            || shared.run.counter.load(Ordering::Acquire) >= deadline
            || shared.gic.lock().unwrap().pending_irq_cpu(index).is_some()
        {
            break;
        }
        let online = (0..MAX_VCPUS)
            .filter(|&cpu| shared.run.power[cpu].load(Ordering::Acquire) == PWR_ON)
            .fold(0u32, |mask, cpu| mask | (1 << cpu));
        if idle.mask.load(Ordering::Acquire) & online == online {
            // The whole machine is idle: jump to the earliest armed deadline.
            let earliest = (0..MAX_VCPUS)
                .filter(|&cpu| online & (1 << cpu) != 0)
                .map(|cpu| idle.deadline[cpu].load(Ordering::Acquire))
                .min()
                .unwrap_or(u64::MAX);
            if earliest != u64::MAX {
                shared.run.counter.fetch_max(earliest, Ordering::AcqRel);
                shared.note_warp(earliest);
                // The deadline may be a sibling's: it is parked on a timeout computed before
                // the warp, so wake it now instead of letting it sleep through the jump.
                for cpu in (0..MAX_VCPUS).filter(|&cpu| cpu != index && online & (1 << cpu) != 0) {
                    if idle.deadline[cpu].load(Ordering::Acquire) <= earliest {
                        shared.parker.wake_one(cpu);
                    }
                }
                continue;
            }
            // Nothing armed: only an interrupt (a device completion, which the GIC wake hook
            // delivers by unparking this thread) or external input can wake the guest. Wait
            // for the former for a while, then hand control back to the front end so it can
            // deliver the latter. Ending the run after 1 ms instead respawned every worker
            // thread ~1000 times a second on a mostly idle machine.
            let since = *handback.get_or_insert_with(std::time::Instant::now);
            let waited = since.elapsed();
            if waited < IDLE_HANDBACK {
                std::thread::park_timeout(IDLE_HANDBACK - waited);
                continue;
            }
            shared.finish(RunOutcome::BudgetExhausted {
                executed: shared.run.executed.load(Ordering::Relaxed),
            });
            break;
        }
        // Sleep until the timer deadline (bounded) or a GIC wake-up.
        let now = shared.run.counter.load(Ordering::Acquire);
        let ticks = deadline.saturating_sub(now);
        let nanos = u128::from(ticks) * 1_000_000_000 / u128::from(crate::sysreg::DEFAULT_CNTFRQ);
        let wait = Duration::from_nanos(nanos.min(MAX_IDLE_POLL.as_nanos()) as u64);
        std::thread::park_timeout(wait.max(Duration::from_micros(10)));
        // With the wall clock nobody else may be moving the counter: catch it up.
        shared.advance_counter(0);
    }
    shared.parker.sleeping.fetch_and(!bit, Ordering::SeqCst);
    idle.mask.fetch_and(!bit, Ordering::AcqRel);
    idle.deadline[index].store(u64::MAX, Ordering::Release);
    vcpu.cpu
        .sysregs_mut()
        .set_cntvct_el0(shared.run.counter.load(Ordering::Relaxed));
    if vcpu.cpu.sysregs().timer_needs_service()
        && let Some(irq) = vcpu.cpu.service_timer()
    {
        shared.gic.lock().unwrap().assert_irq_cpu(index, irq);
    }
}

/// Stamp a terminal outcome with the exact retired-instruction count, including steps taken
/// in the current quantum that have not been folded into the shared counter yet.
fn with_executed(outcome: RunOutcome, executed: u64) -> RunOutcome {
    match outcome {
        RunOutcome::Exit { reason, .. } => RunOutcome::Exit { reason, executed },
        RunOutcome::Trap { trap, .. } => RunOutcome::Trap { trap, executed },
        RunOutcome::BudgetExhausted { .. } => RunOutcome::BudgetExhausted { executed },
    }
}

enum StepResult {
    Continue,
    /// The instruction was a `WFI`/`WFE` (retired; the timer was serviced).
    Wait,
    /// The vCPU powered itself off (PSCI CPU_OFF).
    Halted,
    Stop(RunOutcome),
}

/// What one system-JIT attempt did before the worker loop either advances or interprets.
enum JitAttempt {
    /// A translated chain retired this many guest instructions.
    Ran(u64),
    /// Like `Ran`, but the last retired instruction was a `WFI`/`WFE`.
    Wait(u64),
    /// The PC is a cold EL0 block head; interpret a straight-line run.
    Cold,
    /// A translated prefix retired `retired` instructions and the current instruction must be
    /// executed by the interpreter (MMIO, SVC/HLT, unsupported template, SMC, fault).
    Fallback { retired: u64 },
    /// The dispatcher is disabled or an interrupt is pending; run the interpreter step.
    Interp,
    /// A terminal trap that the machine must report.
    Stop(RunOutcome),
}

/// Try one translated dispatch for this vCPU.
///
/// A dispatch runs under this vCPU's execution gate and compiles into this vCPU's own cache
/// shard, so translation, chain patches and cache growth have a single writer and no sibling
/// contends for them. A store that overlaps translated code is refused and reported to the
/// caller through the dispatcher's pending-invalidation flag; the caller stops the world before
/// the interpreter re-executes that store.
fn jit_attempt(
    shared: &Shared<'_>,
    index: usize,
    vcpu: &mut Vcpu,
    (regime, el): (MmuConfig, u8),
    limit: u64,
) -> JitAttempt {
    let Some(jit) = shared.jit else {
        return JitAttempt::Interp;
    };
    let Vcpu { cpu, mem, .. } = vcpu;
    if has_pending_irq(shared, index, cpu) {
        // Let `step` perform the exception entry with the interpreter's exact preamble.
        return JitAttempt::Interp;
    }
    let step = jit.run(
        index,
        cpu,
        mem,
        shared.memory,
        shared.gic,
        shared.monitor,
        limit,
        regime,
        el,
    );
    match step {
        JitStep::Ran { insns, .. } => {
            apply_machine_actions(shared, cpu, mem);
            JitAttempt::Ran(insns)
        }
        JitStep::Wait { insns } => {
            // A `WFI`/`WFE` the translated block executed in place. On this backend the
            // per-vCPU thread already yields at its quantum, and the interpreter's Wait path
            // only services the timer and continues, so the wait retires like an ordinary
            // instruction. The architectural counter is wall-clock driven here, not advanced per
            // instruction, so there is no counter to hold back either.
            apply_machine_actions(shared, cpu, mem);
            JitAttempt::Wait(insns)
        }
        JitStep::Cold => JitAttempt::Cold,
        JitStep::Fallback { retired } => {
            // An SMC store was refused before it wrote. Stop every vCPU and drop the stale
            // translations before the interpreter replays the store.
            if let Some((pa, len)) = jit.take_pending_smc(index) {
                jit.invalidate_physical(pa, len);
            }
            if jit.take_pending_invalidation() {
                jit.invalidate_all();
            }
            // A cache-maintenance instruction must be seen by the code cache before the
            // interpreter executes it (DC ZVA writes code, IC IVAU publishes it).
            let pc = cpu.state().pc;
            let word = {
                let view = CpuMemory::new(shared.memory, mem);
                view.fetch(pc).ok()
            };
            if let Some(word) = word {
                jit.on_cache_maintenance(word, cpu.state(), mem, shared.memory);
            }
            JitAttempt::Fallback { retired }
        }
        JitStep::Fatal(error) => {
            let pc = cpu.state().pc;
            eprintln!("system JIT: fatal error at pc={pc:#x}: {error}");
            JitAttempt::Stop(RunOutcome::Trap {
                trap: SystemTrap::Unimplemented { pc, word: 0 },
                executed: shared.run.executed.load(Ordering::Relaxed),
            })
        }
    }
}

/// Apply the machine actions a translated system instruction recorded on its vCPU.
///
/// The interpreter performs these on retirement (a `TLBI` invalidates the TLB and the
/// translated blocks, a cache-maintenance operation goes through the code-cache model). A
/// translated block records the request on the vCPU instead, and this runs before the next
/// instruction — outside the dispatcher's shard lock, which is what lets the invalidation take
/// every shard's lock safely.
fn apply_machine_actions(shared: &Shared<'_>, cpu: &mut ArmCpu, mem: &CpuMemState) {
    if let Some(invalidation) = cpu.take_tlb_invalidate() {
        shared.memory.apply_invalidation(invalidation);
        if let Some(jit) = shared.jit {
            jit.on_tlb_invalidate(invalidation);
        }
    }
    if let Some(word) = cpu.take_cache_maintenance()
        && let Some(jit) = shared.jit
    {
        jit.on_cache_maintenance(word, cpu.state(), mem, shared.memory);
    }
}

/// Execute one instruction (or take one exception) for a vCPU.
fn step(shared: &Shared<'_>, index: usize, vcpu: &mut Vcpu) -> StepResult {
    let Vcpu { cpu, mem, .. } = vcpu;
    // The per-vCPU TLB tags entries by TTBR/ASID and clears itself when SCTLR/TCR/MAIR/EL
    // change, so publishing the regime does not need a global epoch bump (which would
    // invalidate every sibling's cache on each context switch).
    mem.set_regime(cpu.mmu_config(), cpu.el());
    if has_pending_irq(shared, index, cpu) {
        take_irq(cpu, index);
        mem.set_regime(cpu.mmu_config(), cpu.el());
        return StepResult::Continue;
    }

    let result = {
        let mut view = CpuMemory::new(shared.memory, mem);
        let ctx = StepContext {
            memory: shared.memory,
            state: mem,
            monitor: shared.monitor,
            gic: shared.gic,
        };
        cpu.step_system(&mut view, &ctx)
    };

    match result {
        Ok(()) => {
            if let Some(invalidation) = cpu.take_tlb_invalidate() {
                shared.memory.apply_invalidation(invalidation);
                // A TLBI can change whether a translated page is executable, so the shared
                // dispatcher must drop the affected blocks before this vCPU or a sibling
                // chains into them again.
                if let Some(jit) = shared.jit {
                    jit.on_tlb_invalidate(invalidation);
                }
            }
            if cpu.sysregs().timer_needs_service()
                && let Some(irq) = cpu.service_timer()
            {
                shared.gic.lock().unwrap().assert_irq_cpu(index, irq);
            }
            StepResult::Continue
        }
        Err(trap) => {
            let trap = resolve_fault(trap, mem.take_fault());
            match trap {
                SystemTrap::Svc { pc, imm } if cpu.el() == 0 => {
                    take_sync_trap(
                        cpu,
                        index,
                        pc.wrapping_add(4),
                        (0x15 << 26) | (1 << 25) | u32::from(imm),
                    );
                    StepResult::Continue
                }
                SystemTrap::DataAbort { pc, far, esr }
                | SystemTrap::InstructionAbort { pc, far, esr } => {
                    take_abort_trap(cpu, index, pc, far, esr);
                    mem.set_regime(cpu.mmu_config(), cpu.el());
                    StepResult::Continue
                }
                SystemTrap::Breakpoint { pc, imm } => {
                    take_sync_trap(cpu, index, pc, (0x3C << 26) | u32::from(imm));
                    StepResult::Continue
                }
                SystemTrap::Wait { pc } => {
                    cpu.state_mut().pc = pc.wrapping_add(4);
                    if cpu.sysregs().timer_needs_service()
                        && let Some(irq) = cpu.service_timer()
                    {
                        shared.gic.lock().unwrap().assert_irq_cpu(index, irq);
                    }
                    StepResult::Wait
                }
                other => psci(shared, index, cpu, other),
            }
        }
    }
}

/// PSCI over HVC/SMC for the host-thread backend.
fn psci(shared: &Shared<'_>, index: usize, cpu: &mut ArmCpu, trap: SystemTrap) -> StepResult {
    let pc = match trap {
        SystemTrap::Hvc { pc, .. } | SystemTrap::Smc { pc, .. } => pc,
        _ => {
            return StepResult::Stop(RunOutcome::Trap {
                trap,
                executed: shared.run.executed.load(Ordering::Relaxed),
            });
        }
    };
    let function = cpu.state().xr(0) as u32;
    let id = function & 0x00ff_ffff;
    let retire = |cpu: &mut ArmCpu, value: u64| {
        cpu.state_mut().set_xr(0, value);
        cpu.state_mut().pc = pc.wrapping_add(4);
    };
    match id {
        0x0000_0000 => {
            retire(cpu, PSCI_VERSION_1_1);
            StepResult::Continue
        }
        0x0000_0001 => {
            // CPU_SUSPEND: report not-supported so cpuidle falls back to WFI.
            retire(cpu, (-1i64) as u64);
            StepResult::Continue
        }
        0x0000_0003 => {
            let target = cpu.state().xr(1);
            let entry = cpu.state().xr(2);
            let context = cpu.state().xr(3);
            let Some(target_index) = shared
                .affinities
                .iter()
                .position(|affinity| *affinity & 0x00ff_ffff == target & 0x00ff_ffff)
            else {
                retire(cpu, (-2i64) as u64);
                return StepResult::Continue;
            };
            if target_index == index {
                retire(cpu, (-4i64) as u64);
                return StepResult::Continue;
            }
            let state = shared.run.power[target_index].load(Ordering::Acquire);
            if state == PWR_ON {
                retire(cpu, (-4i64) as u64);
                return StepResult::Continue;
            }
            if state == PWR_PENDING {
                retire(cpu, (-5i64) as u64);
                return StepResult::Continue;
            }
            if entry & 3 != 0 || entry < memmap::RAM_BASE || entry >= shared.ram_end {
                retire(cpu, (-9i64) as u64);
                return StepResult::Continue;
            }
            shared.run.entry[target_index].store(entry, Ordering::Relaxed);
            shared.run.context[target_index].store(context, Ordering::Relaxed);
            // Only one caller may claim an off vCPU; a racing CPU_ON gets ON_PENDING.
            match shared.run.power[target_index].compare_exchange(
                PWR_OFF,
                PWR_PENDING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    shared.parker.wake_one(target_index);
                    retire(cpu, 0)
                }
                Err(PWR_PENDING) => retire(cpu, (-5i64) as u64),
                Err(_) => retire(cpu, (-4i64) as u64),
            }
            StepResult::Continue
        }
        0x0000_0004 => {
            let target = cpu.state().xr(1);
            let affinity = cpu.state().xr(2);
            let result = if affinity != 0 {
                (-2i64) as u64
            } else if let Some(target_index) = shared
                .affinities
                .iter()
                .position(|value| *value & 0x00ff_ffff == target & 0x00ff_ffff)
            {
                match state_code(shared.run.power[target_index].load(Ordering::Acquire)) {
                    VcpuState::Off => 1,
                    VcpuState::OnPending => 2,
                    VcpuState::On => 0,
                }
            } else {
                (-2i64) as u64
            };
            retire(cpu, result);
            StepResult::Continue
        }
        0x0000_0006 => {
            retire(cpu, 2);
            StepResult::Continue
        }
        0x0000_0007 => {
            retire(cpu, 0);
            StepResult::Continue
        }
        0x0000_0008 => StepResult::Stop(RunOutcome::Exit {
            reason: ExitReason::PsciSystemOff,
            executed: shared.run.executed.load(Ordering::Relaxed),
        }),
        0x0000_0009 => StepResult::Stop(RunOutcome::Exit {
            reason: ExitReason::PsciSystemReset,
            executed: shared.run.executed.load(Ordering::Relaxed),
        }),
        0x0000_000A => {
            retire(cpu, u64::MAX);
            StepResult::Continue
        }
        0x0000_0002 => {
            // CPU_OFF: the calling vCPU never resumes.
            shared.run.power[index].store(PWR_OFF, Ordering::Release);
            shared.gic.lock().unwrap().reset_cpu(index);
            shared.monitor.clear(index);
            cpu.state_mut().exclusive_valid = false;
            StepResult::Halted
        }
        // UEFI firmware probes optional SMCCC services (TRNG, SOC_ID, ...); SMCCC requires
        // NOT_SUPPORTED (-1) for unknown functions, as on the cooperative backend. Direct
        // boots keep the trap so an unexpected call stays visible.
        _ if shared.firmware => {
            retire(cpu, u64::MAX);
            StepResult::Continue
        }
        _ => StepResult::Stop(RunOutcome::Trap {
            trap: SystemTrap::PsciUnsupported { pc, function },
            executed: shared.run.executed.load(Ordering::Relaxed),
        }),
    }
}

/// Enter the IRQ vector: `VBAR_EL1 + 0x480` from EL0, `+ 0x280` from EL1.
pub(super) fn take_irq(cpu: &mut ArmCpu, index: usize) {
    let lower_el = cpu.el() == 0;
    if lower_el && super::trace_env::el0() {
        eprintln!("EL0 irq cpu={index} elr={:#x}", cpu.state().pc);
    }
    let spsr = cpu.pstate() as u64;
    let elr = cpu.state().pc;
    let vbar = cpu.sysregs().vbar_el1();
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
}

/// Enter the synchronous vector for SVC/BRK (no FAR update).
pub(super) fn take_sync_trap(cpu: &mut ArmCpu, index: usize, pc: u64, esr: u32) {
    let lower_el = cpu.el() == 0;
    if lower_el && super::trace_env::el0() {
        eprintln!("EL0 sync cpu={index} esr={esr:#x} elr={pc:#x}");
    }
    let spsr = cpu.pstate() as u64;
    let vbar = cpu.sysregs().vbar_el1();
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

/// Enter the synchronous vector for a Data/Instruction abort.
pub(super) fn take_abort_trap(cpu: &mut ArmCpu, index: usize, pc: u64, far: u64, esr: u32) {
    let lower_el = cpu.el() == 0;
    if lower_el && super::trace_env::el0() {
        eprintln!("EL0 abort cpu={index} esr={esr:#x} elr={pc:#x} far={far:#x}");
    }
    let spsr = cpu.pstate() as u64;
    let vbar = cpu.sysregs().vbar_el1();
    if lower_el {
        let sp0 = cpu.state().sp;
        let sp1 = cpu.sysregs().sp_el1();
        cpu.sysregs_mut().write(crate::sysreg::SP_EL0, sp0);
        cpu.state_mut().sp = sp1;
        cpu.set_el(1);
        cpu.sysregs_mut().write(rox_a64::SysReg::SPSEL, 1);
    }
    let esr = if lower_el {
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
