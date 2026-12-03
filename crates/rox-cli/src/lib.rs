//! Library entry points for the rox CLI, including the optional T1 dispatcher and the T2
//! region-compiler path.
//!
//! T1 is selected with ROX_JIT=1. It loads an image into the identity-mapped HostSpace,
//! translates blocks with rox-t1, and falls back to one T0 instruction whenever T1 reports
//! Unsupported. T2 is selected with ROX_T2=1 (which takes precedence over ROX_JIT): it lifts
//! regions with rox-t2, compiles them with the stack-slot x86 backend, caches each compiled
//! region by entry PC, and falls back to T0 per unsupported lift or per refused entry PC.
//! Syscalls go through the same dispatcher on all three paths.
//!
//! T1 and T2 also schedule guest threads. `src/threading.rs` installs the initial thread in
//! [`rox_linux_user::ProcessState`], keeps one [`CpuState`] per thread, and switches at syscall
//! returns and at translated-block/region boundaries (a cooperative quantum, not hardware
//! preemption). Threads share the address space, descriptor table and signal dispositions,
//! exactly as in the T0 runner; each thread has its own stack, `TPIDR_EL0`, signal mask/pending
//! set, clear-child-tid address and tid. The T1 code cache is shared by every thread; T2
//! serializes its region cache across threads and switches to one-block regions once a second
//! thread exists so a guest loop cannot spin inside a compiled body. Blocking host reads, writes
//! and accepts are cooperative when more than one guest thread shares the host process: the
//! syscall layer records the descriptor, the thread parks, and the scheduler polls every parked
//! descriptor until one is ready or a signal ends the wait. Guest processes are separate host
//! processes, so their I/O proceeds independently and the host-fork bridge keeps the shell
//! pipeline path free of interference.
//!
//! Guest *processes* take the host-fork bridge (`src/process.rs`): a fork-like `clone`, `vfork`,
//! `execve`/`execveat`, `wait4`/`waitid`, `SIGCHLD`, the controlling-terminal ioctls and
//! `/dev/tty` are intercepted before the generic syscall dispatcher. An identity-mapped [`HostSpace`] cannot host two address spaces at once,
//! so `fork` really forks the emulator: the host kernel gives the child a private copy-on-write
//! address space, and the guest pid is the host pid. The child drops the inherited T1 code cache
//! (a `MAP_SHARED` memfd the parent may still execute) and builds its own translator and code
//! cache; every T2 process owns its region cache and chaining table. `execve` clears the guest
//! mappings in place and loads the new image into the same space, then rebuilds the translator.
//! A guest `SIGTTIN`/`SIGTTOU` stop is a real stop of the host process, so the parent's
//! `wait4`/`waitid` report the host's `WIFSTOPPED`/`WIFCONTINUED` status with the guest's stop
//! signal, and `SIGCONT` resumes it. The limits are documented in `src/process.rs`: signals to
//! *other* processes use the host `kill` (default action only), a caught handler in the target
//! does not run, and a child that dies from a signal terminates its host process with that
//! signal so `wait4` sees `WIFSIGNALED`.
//!
//! The T1 path also owns the persistent-cache policy (`ROX_AOT_CACHE`/`ROX_AOT_DUMP`, see
//! [`AotOptions`]) and self-modifying-code invalidation ([`CodeGuard`], `src/smc.rs`): the guest
//! identity recorded in a cache is validated against the loader's choice, every imported block's
//! guest words are compared with memory, and `IC IVAU`/`IC IALLU` plus T0-path stores into
//! writable code pages drop the affected T1 blocks. `docs/aot-cache.md` is the contract.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};

use rox_a64::Persona;
use rox_cache::Cache;
use rox_interp::{Trap, step_with};
use rox_linux_user::syscall::{SignalAction, SyscallOutcome};
use rox_linux_user::{FdTable, HostSpace, LoadConfig, ProcessState, Syscalls, thread};
use rox_mem::{AddressSpace, Memory};
use rox_state::CpuState;
use rox_t1::{BlockExit, InvalidationReport, T1, T1Config, TranslatedBlock};

/// CPU persona selectable from the command line or the environment.
///
/// The value names map onto the loader projections: baseline is Persona::baseline, sve is
/// rox_linux_user::loader::sve1_persona (SVE1 only), sve2 is
/// rox_linux_user::loader::sve_persona, sme and sme2 are
/// rox_linux_user::loader::sme_persona (complete FEAT_SME2) and max is Persona::MAX. The
/// CLI resolves an explicit flag first, then ROX_PERSONA (and the legacy ROX_CPU alias),
/// then falls back to baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PersonaChoice {
    /// Baseline Armv8.2-A feature set, no SVE/SVE2/SME and no BF16 advertisement.
    #[default]
    Baseline,
    /// Baseline plus SVE1; HWCAP_SVE is set and HWCAP2_SVE2 stays clear.
    Sve,
    /// Baseline plus SVE and SVE2; HWCAP_SVE and HWCAP2_SVE2 are set.
    Sve2,
    /// SVE2 plus complete FEAT_SME2; the HWCAP2 SME/SME2 groups, the SME ID registers and
    /// the EZT0-enabled SMCR reset are advertised.
    Sme,
    /// Explicit name for the same FEAT_SME2 projection as [`PersonaChoice::Sme`].
    Sme2,
    /// Arm Neoverse N2 (Armv9.0-A) feature set: SVE2, BF16, I8MM, PAuth, BTI, RNG,
    /// SHA3/SHA512/SM3/SM4, LRCPC2, FlagM2, SSBS/DIT/SB.
    NeoverseN2,
    /// Neoverse N2 plus the Armv8.8/9.x user features (CSSC, MOPS, HBC, WFxT, LRCPC3).
    Armv94,
    /// Every feature the decoder knows, including BF16, MTE, PAuth and BTI.
    Max,
}

impl PersonaChoice {
    /// Every selectable persona, in the documented order.
    pub const ALL: [PersonaChoice; 8] = [
        PersonaChoice::Baseline,
        PersonaChoice::Sve,
        PersonaChoice::Sve2,
        PersonaChoice::Sme,
        PersonaChoice::Sme2,
        PersonaChoice::NeoverseN2,
        PersonaChoice::Armv94,
        PersonaChoice::Max,
    ];

    /// The canonical command-line name of this persona.
    pub const fn name(self) -> &'static str {
        match self {
            PersonaChoice::Baseline => "baseline",
            PersonaChoice::Sve => "sve",
            PersonaChoice::Sve2 => "sve2",
            PersonaChoice::Sme => "sme",
            PersonaChoice::Sme2 => "sme2",
            PersonaChoice::NeoverseN2 => "neoverse-n2",
            PersonaChoice::Armv94 => "armv9.4",
            PersonaChoice::Max => "max",
        }
    }

    /// Parse a persona name; surrounding whitespace is ignored.
    pub fn parse(name: &str) -> Result<Self, String> {
        let name = name.trim();
        Self::ALL
            .into_iter()
            .find(|choice| choice.name() == name)
            .ok_or_else(|| {
                format!(
                    "unknown CPU persona {name:?} (expected {})",
                    rox_linux_user::loader::PERSONA_NAMES.join(", ")
                )
            })
    }

    /// The decoder/loader persona this choice projects.
    pub fn persona(self) -> Persona {
        rox_linux_user::loader::persona_named(self.name())
            .expect("every PersonaChoice name has a loader projection")
    }

    /// Read ROX_PERSONA, falling back to the legacy ROX_CPU alias.
    ///
    /// Returns None when neither variable is set (or is empty), so the caller can apply the
    /// baseline default. An unset and an empty variable are the same thing.
    pub fn from_env() -> Result<Option<Self>, String> {
        let (name, value) = if let Some(value) =
            std::env::var_os("ROX_PERSONA").filter(|value| !value.is_empty())
        {
            ("ROX_PERSONA", value)
        } else if let Some(value) = std::env::var_os("ROX_CPU").filter(|value| !value.is_empty()) {
            ("ROX_CPU", value)
        } else {
            return Ok(None);
        };
        Self::parse(&value.to_string_lossy())
            .map(Some)
            .map_err(|error| format!("{name}: {error}"))
    }

    /// Resolve an explicit CLI choice against the environment and the baseline default.
    pub fn resolve(explicit: Option<Self>) -> Result<Self, String> {
        match explicit {
            Some(choice) => Ok(choice),
            None => Ok(Self::from_env()?.unwrap_or_default()),
        }
    }
}

impl std::str::FromStr for PersonaChoice {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::parse(name)
    }
}

impl std::fmt::Display for PersonaChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// T1 configuration used by the CLI: SVE helper calls (including memory) keep SVE blocks in
/// the JIT instead of refusing them whole.
///
/// A persona without SVE or SME cannot observe the Z register file, so the native NEON
/// templates skip the V-to-Z alias store for it.
/// `ROX_STRICT_EXCLUSIVE=1`: exclusives and LSE atomics run in T0 under a reservation-granule
/// monitor, so a store-exclusive fails after any intervening atomic store (no ABA), at the
/// price of a dispatcher exit per atomic. The first call also configures T0.
pub fn strict_exclusive() -> bool {
    static STRICT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STRICT.get_or_init(|| {
        let on = std::env::var("ROX_STRICT_EXCLUSIVE").is_ok_and(|value| value != "0");
        rox_interp::set_strict_exclusive(on);
        on
    })
}

/// `ROX_FP_TRAP=0` turns off trapping exact floating point ([rox_t1::T1Config::fp_trap]).
pub fn fp_trap_enabled() -> bool {
    // `ROX_FP_TRAP_STORM=0` keeps trapping through a trap storm (for tests and measurements).
    FP_TRAP_STORM_GUARD.store(
        std::env::var_os("ROX_FP_TRAP_STORM").is_none_or(|value| value != "0"),
        Ordering::Relaxed,
    );
    cfg!(target_arch = "x86_64")
        && !FP_TRAP_OFF.load(Ordering::Relaxed)
        && std::env::var_os("ROX_FP_TRAP").is_none_or(|value| value != "0")
}

/// `ROX_THUNKS=0` turns off the native libc routines ([rox_t1::T1Config::thunks]).
pub fn thunks_enabled() -> bool {
    std::env::var_os("ROX_THUNKS").is_none_or(|value| value != "0")
}

fn t1_config(persona: Persona) -> T1Config {
    let mut config = T1Config {
        helper_memory: true,
        strict_exclusive: strict_exclusive(),
        neon_z_alias: persona.sve || persona.sme,
        // The guest is identity-mapped like every scalar T1 access, so the SVE fast paths may
        // load and store without the generic templates' page probe.
        sve_fast_memory: true,
        // Opt-in AAPCS64 return rule (no flags survive a return): measured neutral on
        // CoreMark, so it stays a knob rather than an ABI assumption by default.
        abi_return_flags: std::env::var_os("ROX_T1_ABI_RETURN_FLAGS").is_some_and(|v| v != "0"),
        // The call half of the same rule (`ROX_T1_ABI_CALL_FLAGS=1`, the performance profile).
        abi_call_flags: std::env::var_os("ROX_T1_ABI_CALL_FLAGS").is_some_and(|v| v != "0"),
        // Small leaf callees are translated in line at their direct call sites;
        // `ROX_T1_INLINE_CALLS=0` keeps every call a paired host call. Not with an explicit
        // persistent image (`ROX_AOT_CACHE`/`ROX_AOT_DUMP`): an image holds no regions, so
        // every inlining block would be missing from it.
        inline_calls: std::env::var_os("ROX_T1_INLINE_CALLS").is_none_or(|value| value != "0")
            && std::env::var_os("ROX_AOT_CACHE").is_none()
            && std::env::var_os("ROX_AOT_DUMP").is_none(),
        // Guest libc string/memory routines run as native host code (exact; see rox-thunks);
        // `ROX_THUNKS=0` translates their guest code instead.
        thunks: thunks_enabled(),
        // Unsound opt-in floating-point shortcuts (T1Config::fp_no_flags / fp_host_nan): no
        // FPSR exception-flag tracking in translated FP arithmetic, and host NaN results.
        fp_no_flags: std::env::var_os("ROX_FP_NO_FLAGS").is_some_and(|value| value != "0"),
        fp_host_nan: std::env::var_os("ROX_FP_HOST_NAN").is_some_and(|value| value != "0"),
        // Exact FP at near-native speed: generated code runs with the host FP exception traps
        // armed and the fault hook resumes a trap on the flag-exact path (T1Config::fp_trap).
        // `ROX_FP_TRAP=0` keeps the per-operation result checks instead.
        fp_trap: fp_trap_enabled(),
        // The verbose line reports probe hits, which the generated code only counts on request.
        count_indirect_hits: std::env::var_os("ROX_JIT_VERBOSE").is_some(),
        ..T1Config::default()
    };
    // Parallel-threads spike (docs/design/PARALLEL-THREADS.md): ROX_T1_SPIKE_PREEMPT=poll
    // compiles the interrupt poll into every body entry, =backedge only where a guest cycle
    // can close, =count the retired-instruction budget
    // the cooperative scheduler uses with several threads. Measurement only: a single-threaded
    // run with either knob behaves exactly like the default, just slower.
    match std::env::var("ROX_T1_SPIKE_PREEMPT").as_deref() {
        Ok("poll") => config.poll_interrupt = true,
        // M2a: poll only where a cycle can close (back edges, loop heads, indirect exits and
        // returns), keeping loop homes and regions. `ROX_T2_REGION_LIMIT=0` is the matching
        // no-region baseline.
        Ok("backedge") => {
            config.poll_backedges = true;
            if let Ok(mask) = std::env::var("ROX_T1_POLL_MASK") {
                config.poll_mask = mask.parse().unwrap_or(0xff);
            }
        }
        // M2b: `=entry` links backward edges to their target's poll entry, `=indirect` keeps
        // M2a's exit-site polls at direct back edges; both make the indirect probe's table base
        // the indirect poll.
        Ok(mode @ ("entry" | "indirect")) => {
            config.poll_backedges = true;
            config.poll_entry = mode == "entry";
            config.poll_indirect_base = true;
            if let Ok(mask) = std::env::var("ROX_T1_POLL_MASK") {
                config.poll_mask = mask.parse().unwrap_or(0xff);
            }
        }
        // The loop-local homes alone, which both bounded forms turn off.
        Ok("noloop") => config.loop_registers = false,
        Ok("count") => {
            config.count_retired = true;
            config.retired_budget_only = true;
        }
        _ => {}
    }
    // Measurement knob: ROX_T1_LAYOUT_PAD=N shifts every block body by N bytes of nop.
    if let Some(pad) = std::env::var("ROX_T1_LAYOUT_PAD")
        .ok()
        .and_then(|pad| pad.parse().ok())
    {
        config.layout_pad = pad;
    }
    // Experiment knob: ROX_T1_EXTRA_HOMES="5:10,6:11" adds guest-register homes (host register
    // numbers) to the default map.
    if let Some(spec) = std::env::var_os("ROX_T1_EXTRA_HOMES") {
        let base = config.register_map;
        let mut homes: Vec<(u8, rox_asm::Reg)> = if std::env::var_os("ROX_T1_HOMES_ONLY").is_some()
        {
            Vec::new()
        } else {
            base.mapped().collect()
        };
        for pair in spec
            .to_string_lossy()
            .split([',', ';'])
            .filter(|p| !p.is_empty())
        {
            let (g, h) = pair.split_once(':').expect("guest:host");
            let host = rox_t1::HOME_HOSTS
                .iter()
                .copied()
                .find(|r| r.num() == h.parse::<u8>().unwrap())
                .expect("home host");
            homes.push((g.parse().unwrap(), host));
        }
        config.register_map =
            rox_t1::RegisterMap::from_homes(&homes, base.sp_home()).expect("valid map");
    }
    config
}
use rox_t2::backend::{
    BackendConfig, BackendError, CompiledExit, CompiledFunction, CompiledRunner, DispatchTable,
    Exit, ExitReason, compile_function, compile_verified_function,
};
use rox_t2::lifter::{ExitKind, LiftError, LiftedRegion, RegionConfig, lift_region};

pub mod debug;
mod images;
pub mod knobs;
mod lockstat;
mod parallel;
mod process;
mod smc;
mod threading;
pub mod tier;
pub mod xcache;
pub mod world;

use images::ImageTracker;
use process::{ExecRequest, Intercept, ProcessBridge};
pub use smc::{CodeGuard, Flush, ICACHE_LINE, decode_flush};
use threading::{Step, Threading};
use tier::Tier;

/// The guest instruction budget of a `rox run`, shared by the T0, T1 and T2 paths.
///
/// Unlimited by default: a legitimate long-running program must not be killed by an
/// emulator-side counter. `ROX_STEP_BUDGET=<n>` sets a limit (useful to bound a test or a
/// runaway guest); a run that reaches it fails with an "instruction budget" error.
pub fn step_budget() -> u64 {
    std::env::var("ROX_STEP_BUDGET")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(u64::MAX)
}

/// The encoding of `YIELD` (`HINT #1`).
const YIELD_WORD: u32 = 0xd503_203f;

/// T1 blocks a thread may execute before the scheduler offers the CPU to a sibling.
const T1_QUANTUM_BLOCKS: u64 = 64;

/// Guest instructions one chained T1 run may retire before it returns to the dispatcher, once
/// the guest has more than one thread (see `T1Jit::unchain`).
const T1_PREEMPT_INSNS: u64 = 200_000;

/// T2 regions a thread may execute before the scheduler offers the CPU to a sibling.
const T2_QUANTUM_REGIONS: u64 = 64;

/// Counters for one T1 run.
#[derive(Clone, Copy, Debug, Default)]
pub struct JitStats {
    /// Host FP exception traps resumed on a template's flag-exact path
    /// ([rox_t1::T1Config::fp_trap]).
    pub fp_traps: u64,
    /// Host FP exception traps at an unrecorded instruction, single-stepped masked.
    pub fp_trap_steps: u64,
    /// Fallbacks from trapping FP to per-operation checks after a trap storm.
    pub fp_trap_deopts: u64,
    /// Blocks translated.
    pub translated: u64,
    /// Blocks imported from a persistent cache and made executable without translation.
    pub aot_loaded: u64,
    /// Blocks executed.
    pub executed_blocks: u64,
    /// Instructions executed by the T0 fallback.
    pub t0_steps: u64,
    /// Instructions T0 executed for blocks not yet visited often enough to translate.
    pub cold_steps: u64,
    /// Times the start-up profile changed the register homes (0 or 1).
    pub remaps: u64,
    /// Blocks dropped by self-modifying-code invalidation during the run.
    pub invalidated_blocks: u64,
    /// Invalidation events: an `IC IVAU`/`IC IALLU` or a detected guest write to translated code.
    pub invalidations: u64,
    /// Blocks dropped from a loaded image because their guest words had changed.
    pub aot_filtered: u64,
    /// Images published from a loaded cache, eagerly or when their mapping appeared.
    pub aot_images: u64,
    /// Images a loaded cache described that did not match this run and were translated.
    pub aot_image_fallbacks: u64,
    /// Guest threads created during the run, including the initial one.
    pub threads: u64,
    /// Cooperative context switches between those threads.
    pub thread_switches: u64,
    /// Guest processes created by fork-like clones, in this process.
    pub forks: u64,
    /// Successful execve/execveat calls, in this process.
    pub execs: u64,
    /// Regions compiled by the tier-up (`ROX_T2=1`).
    pub regions: u64,
    /// Region candidates the planner or the emitter refused.
    pub regions_refused: u64,
    /// BR/BLR/RET exits that went through the shadow-map probe (`chain_hits + chain_misses`).
    pub indirect_exits: u64,
    /// Probes that jumped straight into a translated block. Only counted under
    /// `ROX_JIT_VERBOSE` (the counter is a read-modify-write on every taken indirect branch).
    pub chain_hits: u64,
    /// Probes that missed and returned the target to the dispatcher.
    pub chain_misses: u64,
    /// Wall time spent translating T1 blocks, in nanoseconds.
    pub translate_ns: u64,
    /// Wall time spent in the tier-up (profile windows, planning and region compilation).
    pub tier_ns: u64,
    /// Profile windows that ended in a promotion pass.
    pub region_windows: u64,
    /// Guest instructions in promoted regions (static).
    pub region_insts: u64,
    /// Blocks translated with a direct leaf call in line (`ROX_T1_INLINE_CALLS`, static).
    pub inlined_calls: u64,
    /// Blocks translated with a native libc routine in front (`ROX_THUNKS`, static).
    pub thunks: u64,
    /// System calls dispatched by this process.
    pub syscalls: u64,
    /// Signals delivered to the guest by this process.
    pub signals: u64,
    /// Whether this process is a guest process forked from the one rox started.
    pub child_process: bool,
    /// Code-cache bytes in use when the run ended (blocks, regions, stubs).
    pub code_bytes: u64,
    /// Code-cache bytes translated over the whole run, flushed generations included.
    pub code_bytes_total: u64,
    /// Size of one view of the code cache (`ROX_CODE_CACHE_SIZE`).
    pub code_capacity: u64,
    /// Full code-cache flushes: the cache filled up and every translation was dropped.
    pub code_flushes: u64,
}

/// System calls dispatched by the T1/T2 dispatchers of this process (for `--stats`).
static SYSCALLS: AtomicU64 = AtomicU64::new(0);

/// Persistent T1 cache options for one run.
///
/// `load` is the [`ROX_AOT_CACHE`] file imported before execution; a missing, corrupt or
/// incompatible file only produces a warning and falls back to translation. `dump` is the
/// [`ROX_AOT_DUMP`] file written after execution, containing every block this run translated
/// or imported.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AotOptions {
    /// Cache file to load before execution.
    pub load: Option<PathBuf>,
    /// Cache file to write after execution.
    pub dump: Option<PathBuf>,
}

impl AotOptions {
    /// Read `ROX_AOT_CACHE` and `ROX_AOT_DUMP` from the process environment.
    pub fn from_env() -> AotOptions {
        AotOptions {
            load: std::env::var_os("ROX_AOT_CACHE")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from),
            dump: std::env::var_os("ROX_AOT_DUMP")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from),
        }
    }
}

/// Counters and fallback breakdown for one T2 run.
///
/// A "region" is one lift_region result. "refused" counts distinct entry PCs whose lifted IR
/// the backend rejected; such a PC is remembered and goes straight to T0 on every later
/// execution. The fallback maps are diagnostics for ROX_T2_VERBOSE: they are keyed by the
/// exact instruction that the lifter refused, or by the region entry PC and the backend's
/// diagnostic when the backend refused a region.
#[derive(Clone, Debug, Default)]
pub struct T2Stats {
    /// Regions lifted successfully.
    pub regs_lifted: u64,
    /// Regions compiled and entered in the cache.
    pub regs_compiled: u64,
    /// Distinct entry PCs remembered as refused by the backend.
    pub refused: u64,
    /// Instructions executed through the T0 fallback.
    pub t0_steps: u64,
    /// Compiled region executions.
    pub runs: u64,
    /// T0 fallbacks caused by a lifter refusal (one per refused instruction execution).
    pub lift_refused: u64,
    /// Every BR/BLR/RET exit whose target the generated code computed, whether it chained
    /// straight into a compiled region or returned that target to the dispatcher.
    pub indirect_exits: u64,
    /// Indirect exits that jumped straight into an already-compiled region body (counted by the
    /// generated probe in the dispatch table).
    pub chain_hits: u64,
    /// Indirect exits that did not chain and returned the computed target to the dispatcher
    /// (a probe miss, or every indirect exit when `ROX_T2_CHAIN=0` disables chaining).
    pub chain_misses: u64,
    /// Dynamic-branch or return exits that had no target at all (`BLR x30`) and were finished by
    /// one T0 step.
    pub no_pc_exits: u64,
    /// Lifter refusals by exact guest instruction PC and word.
    pub lift_fallbacks: BTreeMap<(u64, u32), u64>,
    /// Lifter refusals by instruction family.
    pub lift_reasons: BTreeMap<&'static str, u64>,
    /// Backend refusals by region entry PC.
    pub backend_fallbacks: BTreeMap<u64, u64>,
    /// Backend refusals by diagnostic.
    pub backend_reasons: BTreeMap<String, u64>,
    /// Guest threads created during the run, including the initial one.
    pub threads: u64,
    /// Cooperative context switches between those threads.
    pub thread_switches: u64,
    /// Guest processes created by fork-like clones, in this process.
    pub forks: u64,
    /// Successful execve/execveat calls, in this process.
    pub execs: u64,
}

impl T2Stats {
    /// Renders the counters and the most frequent fallback reasons on one line.
    ///
    /// Used by ROX_T2_VERBOSE; the format is stable enough for the e2e sweep to grep the
    /// counts.
    pub fn report(&self) -> String {
        let mut out = format!(
            "lifted={} compiled={} refused={} runs={} t0_steps={} lift_refused={} no_pc_exits={} indirect_exits={} chain_hits={} chain_misses={} threads={} thread_switches={} forks={} execs={}",
            self.regs_lifted,
            self.regs_compiled,
            self.refused,
            self.runs,
            self.t0_steps,
            self.lift_refused,
            self.no_pc_exits,
            self.indirect_exits,
            self.chain_hits,
            self.chain_misses,
            self.threads,
            self.thread_switches,
            self.forks,
            self.execs
        );
        let lifts = top_entries(&self.lift_fallbacks, 5);
        if !lifts.is_empty() {
            out.push_str(" lift=[");
            for (index, ((pc, word), count)) in lifts.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                out.push_str(&format!("{word:#010x}@{pc:#x}x{count}"));
            }
            out.push(']');
        }
        let reasons = top_entries(&self.lift_reasons, 5);
        if !reasons.is_empty() {
            out.push_str(" lift_kind=[");
            for (index, (reason, count)) in reasons.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                out.push_str(&format!("{reason}x{count}"));
            }
            out.push(']');
        }
        let entries = top_entries(&self.backend_fallbacks, 5);
        if !entries.is_empty() {
            out.push_str(" refused_pc=[");
            for (index, (pc, count)) in entries.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                out.push_str(&format!("{pc:#x}x{count}"));
            }
            out.push(']');
        }
        let backend = top_entries(&self.backend_reasons, 5);
        if !backend.is_empty() {
            out.push_str(" backend=[");
            for (index, (reason, count)) in backend.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                out.push_str(&format!("{reason}x{count}"));
            }
            out.push(']');
        }
        out
    }
}

/// The most frequent entries of a counter map, highest count first.
fn top_entries<K: Ord>(map: &BTreeMap<K, u64>, limit: usize) -> Vec<(&K, u64)> {
    let mut entries: Vec<(&K, u64)> = map.iter().map(|(key, count)| (key, *count)).collect();
    entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    entries.truncate(limit);
    entries
}

/// A loaded program on the identity-mapped address space, plus the sysroot it resolved.
struct HostProgram {
    state: CpuState,
    mem: HostSpace,
    sysroot: Option<PathBuf>,
    /// Who the guest is and where the loader put it, recorded in a persistent cache so a cache
    /// trained for one image at one bias cannot run against another.
    guest: rox_aot::GuestIdentity,
    /// Every image rox's loader mapped before the first instruction: the main executable and,
    /// for a dynamic program, the program interpreter. Guest `mmap`s add the shared libraries
    /// during the run.
    images: Vec<rox_aot::ImageIdentity>,
    /// The auxiliary vector the loader wrote (for the syscall layer and a debugger).
    auxv: Vec<(u64, u64)>,
}

/// Build the cache identity of one ELF file mapped at `bias`.
///
/// The span is the `PT_LOAD` hull shifted by the load bias: a property of the file and the
/// loader's decision, which is what makes it useful in an identity check.
///
/// `hash` is the file's content hash, or 0 for a run that neither loads nor writes a persistent
/// cache: the hash only ever feeds the cache identity check, and hashing a large static binary
/// byte by byte is a visible part of process startup.
fn elf_identity(
    bytes: &[u8],
    bias: u64,
    entry: u64,
    name: String,
    path: Option<String>,
    hash: u64,
) -> Option<rox_aot::ImageIdentity> {
    let elf = rox_aot::ElfImage::parse(bytes)?;
    let (map_start, map_end) = elf.span(bias)?;
    Some(rox_aot::ImageIdentity {
        hash,
        bias,
        entry,
        map_start,
        map_end,
        name,
        path,
    })
}

/// The cache identities of the images rox's loader mapped: the main executable (first) and,
/// for a dynamic program, the program interpreter.
fn loaded_identities(
    path: &Path,
    bytes: &[u8],
    bias: u64,
    entry: u64,
    interp: Option<&rox_linux_user::dynlink::InterpInfo>,
    hashing: images::Hashing,
) -> Vec<rox_aot::ImageIdentity> {
    let hash = hashing.of(path, bytes);
    let path_text = path.to_string_lossy().into_owned();
    // A cache is a cache: an image whose program headers cannot be read is not a reason to fail
    // the run, only a reason for the identity check to reject a cache trained elsewhere.
    let main = elf_identity(
        bytes,
        bias,
        entry,
        "<main>".to_string(),
        Some(path_text.clone()),
        hash,
    )
    .unwrap_or_else(|| {
        let page = 4096u64;
        let start = entry & !(page - 1);
        rox_aot::ImageIdentity {
            // No program headers, no span: such an image is never identified.
            hash: if hashing == images::Hashing::Stat { 0 } else { hash },
            bias,
            entry,
            map_start: start,
            map_end: start + page,
            name: "<main>".to_string(),
            path: Some(path_text),
        }
    });
    let mut images = vec![main];
    // The interpreter is mapped by rox's own loader too, so its identity is known before the
    // guest runs and its cached blocks can be validated eagerly.
    if let Some(interp) = interp
        && let Ok(interp_bytes) = rox_linux_user::FileBytes::read(&interp.host_path)
        && let Some(identity) = elf_identity(
            &interp_bytes,
            interp.base,
            interp.entry,
            interp
                .host_path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| interp.path.clone()),
            Some(interp.host_path.to_string_lossy().into_owned()),
            hashing.of(&interp.host_path, &interp_bytes),
        )
    {
        images.push(identity);
    }
    images
}

/// Reads and loads an image exactly the way the T1 path does.
///
/// Both paths use the same sysroot discovery (ROX_SYSROOT, then rox_linux_user::Sysroot) and the
/// same main_path, so a dynamic image resolves its interpreter and libraries identically under
/// T0, T1 and T2.
fn load_host_program(
    path: &str,
    argv: &[String],
    env: &[String],
    persona: Persona,
    hashing: images::Hashing,
) -> Result<HostProgram, String> {
    let bytes = rox_linux_user::FileBytes::read(path).map_err(|e| format!("{path}: {e}"))?;
    let config = LoadConfig {
        persona,
        sysroot: std::env::var_os("ROX_SYSROOT")
            .map(PathBuf::from)
            .or_else(|| {
                rox_linux_user::Sysroot::discover(None).map(|sysroot| sysroot.root().to_path_buf())
            }),
        main_path: Some(PathBuf::from(path)),
        ..LoadConfig::default()
    };
    let image = rox_linux_user::load_elf_host_config(&bytes, argv, env, &config)
        .map_err(|e| e.to_string())?;
    // The loader chose the bias; rox's user-mode loader maps every `ET_DYN` main image at
    // `DYN_BASE` and every `ET_EXEC` at zero, so this is deterministic across runs. Recording it
    // is what makes a cache safe: a loader that picks another base simply fails the check and the
    // run translates from scratch instead of executing code keyed by somebody else's addresses.
    let images = loaded_identities(
        Path::new(path),
        &bytes,
        image.base,
        image.entry,
        image.interp.as_ref(),
        hashing,
    );
    let main = &images[0];
    let guest = rox_aot::GuestIdentity {
        hash: main.hash,
        bias: main.bias,
        entry: main.entry,
        map_start: main.map_start,
        map_end: main.map_end,
    };
    let auxv = rox_linux_user::coredump::read_auxv(&image.mem, image.auxv);
    Ok(HostProgram {
        state: image.state,
        mem: image.mem,
        sysroot: config.sysroot,
        guest,
        images,
        auxv,
    })
}

/// The environment a guest sees: the host's, minus rox's own control variables.
///
/// Every `ROX_*` variable selects how *rox* runs an image (`ROX_JIT`, `ROX_AOT_CACHE`,
/// `ROX_SYSROOT`, `ROX_PIE_BASE`, ...). Passing them through to the guest would make the guest's
/// own behaviour depend on how it is being cached or profiled, which breaks the two properties the
/// persistent cache promises: a cached run must execute the same code as an uncached one, and a
/// cache trained by `rox aot` must cover the run that loads it. A guest that looks at
/// `environ` therefore cannot tell whether a cache is in use.
pub fn guest_env() -> Vec<String> {
    std::env::vars()
        .filter(|(key, _)| !key.starts_with("ROX_"))
        .map(|(key, value)| format!("{key}={value}"))
        .collect()
}

/// Builds syscall state with the process sysroot the loader used.
///
/// `path` is the program the loader started; /proc/self/exe names it (in rootfs mode the launch
/// environment replaces it with the guest path).
fn syscalls_for(sysroot: Option<PathBuf>, path: &str) -> Syscalls {
    let process = ProcessState {
        sysroot: sysroot.or_else(|| {
            rox_linux_user::Sysroot::discover(None).map(|sysroot| sysroot.root().to_path_buf())
        }),
        ..ProcessState::default()
    };
    let mut process = process;
    process.exe_path = Some(absolute_image_path(path.as_bytes()));
    process.apply_launch_env();
    Syscalls {
        fds: FdTable::new(),
        process,
    }
}

/// Run a static or dynamic ELF through T1 with T0 fallback.
///
/// Returns the guest exit code (128 + signal for fatal traps). Guest stdio uses the host fds,
/// as in the T0 runner. The persistent cache is controlled by [`AotOptions`]; [`run_jit`]
/// reads it from the environment and [`run_jit_with`] takes it explicitly.
pub fn run_jit(path: &str, argv: &[String], env: &[String]) -> Result<(i32, JitStats), String> {
    run_jit_with(path, argv, env, AotOptions::from_env())
}

/// Like run_jit with an explicit CPU persona.
///
/// The persona is used for translation, for the loader's AT_HWCAP/ID-register projection and
/// for any guest execve, so T1 observes exactly what T0 observes for the same choice.
pub fn run_jit_persona(
    path: &str,
    argv: &[String],
    env: &[String],
    persona: PersonaChoice,
) -> Result<(i32, JitStats), String> {
    run_jit_with_persona(path, argv, env, AotOptions::from_env(), persona.persona())
}

/// Rebuilds the translator state a dispatcher owns after a guest fork child or exec.
///
/// A fork child inherits the parent's code cache, which is a `MAP_SHARED` memfd: the child must
/// not patch a block the parent may also execute, so it drops the inherited translator and
/// starts with an empty cache. An exec changes the executable image entirely, so it always
/// rebuilds. The address-space swap itself is the loader's job; this only owns the code cache.
trait JitResetter {
    /// The image is about to be replaced by an `execve`: save the transparent code cache.
    fn save_code_cache(&mut self, _mem: &HostSpace) {}

    /// Drop every translated block and start a fresh code cache.
    fn reset_for_process(&mut self) -> Result<(), String>;

    /// The persona this dispatcher was started with.
    ///
    /// An execve reloads the new image through the same loader projection, so the dispatcher's
    /// persona has to survive the reset.
    fn persona(&self) -> Persona;
}

/// Whether a guest timer that can fire during pure computation is armed: `ITIMER_REAL` or a
/// POSIX timer with a pending expiry.
///
/// Its signal is delivered at a dispatcher safe point, and chained generated code that loops
/// without a syscall never reaches one, so while such a timer is armed the dispatchers bound
/// how long one run of generated code can take (the mode a second guest thread selects). A
/// signal from another process (`kill`, `SIGCHLD`) needs no such mode: it is delivered at the
/// next syscall or dispatcher return, which an ordinary program reaches soon enough, and making
/// every program that merely installs a handler pay the bounded mode cost real applications
/// (busybox sh, lua, sqlite) up to 2x. A loop that never makes a syscall and never leaves its
/// chained blocks therefore sees such a signal late; only timers are guaranteed.
fn timers_armed(syscalls: &Syscalls) -> bool {
    syscalls.process.next_timer_deadline().is_some()
}

/// Dispatcher iterations with no armed timer before a dispatcher leaves the bounded mode, so
/// a guest that re-arms a one-shot timer from its handler does not retranslate every period.
const TIMER_DISARM_HYSTERESIS: u32 = 4096;

/// What [`open_code_cache`] contributed to the run's counters.
struct ImportedCache {
    loaded: u64,
    filtered: u64,
    eager_images: u64,
}

/// The T1 translator and the code cache it is bound to.
struct T1Jit {
    t1: T1,
    cache: Cache,
    blocks: HashMap<u64, TranslatedBlock, PcBuildHasher>,
    guard: CodeGuard,
    /// Persona used for translation and for an execve reload.
    persona: Persona,
    /// Images a loaded persistent cache described that are not mapped yet.
    pending: Vec<rox_aot::PendingImage>,
    /// Guest PCs published from cache images at their recorded offsets.
    published: BTreeSet<u64>,
    /// Entry PCs T1 refused to translate. A stale entry (the code there changed) only costs
    /// speed, since T0 executes any instruction, and every invalidation clears the set.
    refused: HashSet<u64, PcBuildHasher>,
    /// Dispatcher visits of entry PCs that have no translation yet. A block is translated on
    /// its [`T1_COLD_VISITS`]-th visit; the earlier ones run in T0 (see [`run_cold_block`]).
    cold: HashMap<u64, u32, PcBuildHasher>,
    /// The translator counts retired instructions and bounds each chained run, because the
    /// guest has more than one thread or an armed timer (see [timers_armed]).
    unchained: bool,
    /// The translator compiles interrupt polls because the guest has more than one thread and
    /// the cooperative scheduler preempts with its slice timer ([T1Jit::enter_polled]).
    /// Exclusive with `unchained`.
    polled: bool,
    /// Consecutive dispatcher iterations in the bounded mode with one thread and no armed
    /// timer (see [TIMER_DISARM_HYSTERESIS]).
    idle_preempt: u32,
    /// The static register homes: the default map until the entry profile chooses another.
    register_map: rox_t1::RegisterMap,
    /// Region tier-up (`ROX_T2=1`): `None` is plain T1.
    tier: Option<Tier>,
    /// Region tier-up: blocks translated since the last profile window ended. The next
    /// window translates them again so that it counts them.
    recent: Vec<u64>,
    /// Full code-cache flushes so far ([T1Jit::flush_code_cache]).
    flushes: u64,
    /// Code bytes given back by flushes and translator changes (for `--stats`).
    code_bytes_flushed: u64,
    /// The transparent code cache's state for the current generation (`xcache.rs`).
    xcache: xcache::Generation,
}

impl T1Jit {
    /// Retranslate with a retired-instruction budget once the guest has a second thread.
    ///
    /// Guest threads are scheduled at dispatcher returns, and a chained loop (a spin-wait on a
    /// flag another thread sets) never returns, so it would starve the thread it waits for.
    /// With [`T1Config::count_retired`] every chained run stops after [`T1_PREEMPT_INSNS`], which
    /// is the scheduling point, and chaining stays on (an unchained translator returned after
    /// every block, which made a multi-threaded zstd 10x slower). Single-threaded guests keep
    /// the uncounted translator.
    fn unchain(&mut self) -> Result<(), String> {
        if self.unchained {
            return Ok(());
        }
        // The new translator keeps the code cache: a second cache cannot be mapped at the
        // architectural base while this one is. Every old block is dropped, so its bytes are
        // reused from offset zero (nothing references them once the tables are cleared).
        self.discard_code();
        self.t1.reconfigure(T1Config {
            count_retired: true,
            retired_budget_only: true,
            register_map: self.register_map,
            ..t1_config(self.persona)
        });
        self.blocks.clear();
        self.guard.clear();
        self.pending.clear();
        self.published.clear();
        self.refused.clear();
        self.forget_regions();
        self.unchained = true;
        self.idle_preempt = 0;
        Ok(())
    }

    /// Retranslate with interrupt polls once the guest has a second thread (M2c).
    ///
    /// The cooperative scheduler's slice timer stores `CpuState::interrupt`
    /// (`threading.rs`), and the polls on backward edges, loop heads and the indirect table
    /// base bring generated code back to the dispatcher: the same translator shape as the
    /// parallel runtime, minus the `xchg` store-release (one host thread runs all guest
    /// threads). Unlike [T1Jit::unchain] this keeps uncounted chains and regions.
    fn enter_polled(&mut self) {
        if self.polled {
            return;
        }
        self.discard_code();
        self.t1.reconfigure(T1Config {
            poll_backedges: true,
            poll_indirect_base: true,
            register_map: self.register_map,
            ..t1_config(self.persona)
        });
        self.blocks.clear();
        self.guard.clear();
        self.pending.clear();
        self.published.clear();
        self.refused.clear();
        self.forget_regions();
        self.recent.clear();
        self.unchained = false;
        self.polled = true;
        self.idle_preempt = 0;
    }

    /// Go back to the uncounted translator once nothing needs bounded runs any more.
    fn rechain(&mut self) {
        if !self.unchained && !self.polled {
            return;
        }
        self.polled = false;
        self.discard_code();
        self.t1.reconfigure(T1Config {
            register_map: self.register_map,
            ..t1_config(self.persona)
        });
        self.blocks.clear();
        self.guard.clear();
        self.pending.clear();
        self.published.clear();
        self.refused.clear();
        self.forget_regions();
        self.unchained = false;
        self.idle_preempt = 0;
    }

    /// Give the code cache's bytes back before a translator change that drops every block.
    ///
    /// Only valid at a dispatcher safe point (no generated code on any host stack) and only
    /// when the caller then drops every handle and builds a fresh translator
    /// ([T1::reconfigure]), which also clears the chain map, the cold-stub pool and the
    /// indirect dispatch table that point into the old bytes.
    fn discard_code(&mut self) {
        self.code_bytes_flushed += self.cache.used() as u64;
        self.cache.reset();
        self.xcache.restart();
    }

    /// Full code-cache flush, qemu's `tb_flush`: the cache is full, so every translation is
    /// dropped and translation starts again from an empty cache.
    ///
    /// Runs in the dispatcher, outside generated code, which makes it a stop-the-world point:
    /// guest threads are cooperative and only switch at dispatcher returns, so no thread is in
    /// the cache. The host return addresses that BL/RET pairing pushes live only on the host
    /// stack of one `run_block` invocation and are discarded when it returns, so none survives
    /// into the new generation. Everything else that holds a cache address is dropped here:
    /// the T1 blocks and T2 regions with their handles and code watches, the chain map and
    /// cold-stub pool, the indirect dispatch table, the block-entry profile and its counters,
    /// the tier-up's region sets, and deferred persistent-cache images (whose blocks were
    /// placed at fixed offsets). What depends only on guest instruction words (the decode
    /// cache, flag summaries and remembered refusals) survives, as in [T1::reconfigure].
    /// See docs/design/PARALLEL-THREADS.md for the parallel-threads form of this hook.
    fn flush_code_cache(&mut self) {
        self.flush_code_cache_as(*self.t1.config());
    }

    /// A trap storm ([fp_trap_storm]): FP exception traps are eating the run (a workload
    /// that keeps producing subnormal results, for one), so drop every translation and
    /// continue with the per-operation result checks, which need no trap. Same stop-the-world
    /// contract as [T1Jit::flush_code_cache]; the fallback lasts for the rest of the process.
    fn fp_trap_deopt(&mut self) {
        if !FP_TRAP_STORM.swap(false, Ordering::SeqCst) || !self.t1.config().fp_trap {
            return;
        }
        FP_TRAP_DEOPTS.fetch_add(1, Ordering::Relaxed);
        FP_TRAP_OFF.store(true, Ordering::Relaxed);
        let config = T1Config {
            fp_trap: false,
            ..*self.t1.config()
        };
        self.flush_code_cache_as(config);
    }

    /// [T1Jit::flush_code_cache], continuing under `config`.
    fn flush_code_cache_as(&mut self, config: T1Config) {
        self.discard_code();
        self.t1.reconfigure(config);
        self.blocks.clear();
        self.guard.clear();
        self.pending.clear();
        self.published.clear();
        self.refused.clear();
        self.forget_regions();
        self.recent.clear();
        self.flushes += 1;
        // The cache filled up once already: do not start the next generation from the file.
        self.xcache.restart_without_file();
    }

    /// Publish the deferred persistent-cache image that contains `pc`, if there is one: its
    /// mapping exists now, so its identity and every block's guest words can be checked
    /// against `live`, the images mapped at this moment.
    fn publish_pending(
        &mut self,
        pc: u64,
        mem: &HostSpace,
        live: &[rox_aot::ImageIdentity],
        stats: &mut JitStats,
    ) {
        let Some(index) = self.pending.iter().position(|image| image.contains(pc)) else {
            return;
        };
        let mut image = self.pending.remove(index);
        let validated = image.validate(live, &self.published, |pc, count| {
            read_guest_words(mem, pc, count)
        });
        match validated {
            Ok(report) => {
                stats.aot_filtered += report.dropped() as u64;
                if image.blocks.is_empty() {
                    stats.aot_image_fallbacks += 1;
                    self.aot_note(format_args!(
                        "rox aot: image {}: no block survived validation ({} changed, {} unreadable, {} unpaired); translating it",
                        image.identity.name,
                        report.changed,
                        report.unreadable,
                        report.unpaired
                    ));
                } else {
                    match self.t1.publish_cached_blocks(
                        &mut self.cache,
                        &image.blocks,
                        &image.dispatch,
                    ) {
                        Ok(publish) => {
                            for block in &publish.handles {
                                self.guard.watch(block, mem);
                                self.blocks.insert(block.guest_pc, *block);
                                self.published.insert(block.guest_pc);
                            }
                            stats.aot_loaded += publish.published as u64;
                            stats.aot_images += 1;
                            if !publish.dropped.is_empty() {
                                stats.aot_filtered += publish.dropped.len() as u64;
                            }
                            self.aot_note(format_args!(
                                "rox aot: image {}: published {} block(s) from the cache ({} dropped)",
                                image.identity.name,
                                publish.published,
                                report.dropped() + publish.dropped.len()
                            ));
                        }
                        Err(error) => {
                            stats.aot_image_fallbacks += 1;
                            self.aot_note(format_args!(
                                "rox aot: image {}: {error}; falling back to T1 translation for its {} block(s)",
                                image.identity.name,
                                image.block_count()
                            ));
                        }
                    }
                }
            }
            Err(error) => {
                stats.aot_image_fallbacks += 1;
                self.aot_note(format_args!(
                    "rox aot: {error}; falling back to T1 translation for its {} block(s)",
                    image.block_count()
                ));
            }
        }
    }

    /// Report a persistent-cache event of a `rox aot` run.
    fn aot_note(&self, message: std::fmt::Arguments<'_>) {
        eprintln!("{message}");
    }

    /// The dispatcher dropped every block, regions included.
    fn forget_regions(&mut self) {
        if let Some(tier) = &mut self.tier {
            tier.forget_regions();
        }
    }

    /// Act on an expired block-entry profile: choose the static register homes from it, and
    /// retranslate with them when they differ enough from the current ones.
    ///
    /// Retranslation works like [T1Jit::unchain]: a fresh translator over the same cache, and
    /// every block translated again on its next visit. Returns whether the map changed.
    fn finish_entry_profile(
        &mut self,
        mem: &HostSpace,
        stats: &mut JitStats,
    ) -> Result<bool, String> {
        if self.tier.is_some() {
            return self.finish_tier_window(mem, stats).map(|()| false);
        }
        let weights = self.t1.entry_profile_register_weights(mem, self.persona);
        let hot = self.t1.entry_profile_hot_blocks(PROFILE_HOT_DIVISOR);
        self.t1
            .end_entry_profile(&mut self.cache)
            .map_err(|error| format!("T1 profile: {error}"))?;
        if std::env::var_os("ROX_JIT_VERBOSE").is_some() {
            let total: u64 = weights.iter().sum::<u64>().max(1);
            let mut shown: Vec<(usize, u64)> = weights.iter().copied().enumerate().collect();
            shown.sort_by(|a, b| b.1.cmp(&a.1));
            let text: Vec<String> = shown
                .iter()
                .take(14)
                .map(|(reg, w)| format!("x{reg}={}%", w * 100 / total))
                .collect();
            eprintln!("rox t1: register weights {}", text.join(" "));
        }
        let Some(map) = choose_register_map(&weights, self.register_map) else {
            // The map stays. The patched counters are a few `nop`s per block entry, so the
            // blocks that carry most of the entries are translated again without them.
            let report = self
                .t1
                .invalidate_blocks(&self.cache, &hot)
                .map_err(|error| format!("T1 profile: {error}"))?;
            forget_blocks(&report, self, stats);
            return Ok(false);
        };
        if std::env::var_os("ROX_JIT_VERBOSE").is_some() {
            let homes: Vec<String> = map
                .mapped()
                .map(|(guest, host)| format!("x{guest}:{}", host.num()))
                .collect();
            eprintln!("rox t1: profile-chosen homes {}", homes.join(","));
        }
        self.register_map = map;
        self.discard_code();
        self.t1.reconfigure(T1Config {
            register_map: map,
            ..*self.t1.config()
        });
        self.blocks.clear();
        self.guard.clear();
        self.pending.clear();
        self.published.clear();
        self.refused.clear();
        Ok(true)
    }

    /// The tier-up form of [T1Jit::finish_entry_profile] (`ROX_T2=1`): promote the hot loop
    /// heads of the window to regions, keep the static homes, and retranslate the other hot
    /// blocks without their counters.
    ///
    /// Regions are off while the translator is in the preemptible mode (several threads or an
    /// armed timer): a region never returns to the dispatcher on its own.
    fn finish_tier_window(&mut self, mem: &HostSpace, stats: &mut JitStats) -> Result<(), String> {
        let hot = self.t1.entry_profile_hot_blocks(tier::retranslate_divisor());
        let counts = self.t1.entry_profile_counts();
        let total: u64 = counts.iter().map(|&(_, count)| count).sum();
        self.t1
            .end_entry_profile_lingering(&mut self.cache, tier::linger_below(total))
            .map_err(|error| format!("T1 profile: {error}"))?;
        self.promote_counts(mem, stats, &counts, hot, true)
    }

    /// The lingering counters of earlier windows' cold blocks counted a window's worth of
    /// entries: a new phase of the program runs code that was cold when it was profiled.
    /// Promote from those counts as from a window, then end the counters that counted.
    fn finish_lingering(&mut self, mem: &HostSpace, stats: &mut JitStats) -> Result<(), String> {
        let counts = self.t1.lingering_counts();
        let total: u64 = counts.iter().map(|&(_, count)| count).sum();
        let divisor = tier::retranslate_divisor();
        let mut hot: Vec<u64> = counts
            .iter()
            .filter(|&&(_, count)| count.saturating_mul(divisor) >= total.max(1))
            .map(|&(pc, _)| pc)
            .collect();
        hot.sort_unstable();
        hot.dedup();
        if let Some(tier) = self.tier.as_mut() {
            tier.stats.lingering_passes += 1;
        }
        self.promote_counts(mem, stats, &counts, hot, false)?;
        self.t1
            .settle_lingering(&mut self.cache)
            .map_err(|error| format!("T1 profile: {error}"))
    }

    /// Promote the hot loops of a window's `counts`, publish the regions, and retranslate the
    /// `hot` blocks no region took without their counters.
    fn promote_counts(
        &mut self,
        mem: &HostSpace,
        stats: &mut JitStats,
        counts: &[(u64, u64)],
        hot: Vec<u64>,
        record: bool,
    ) -> Result<(), String> {
        let mut heads: Vec<u64> = Vec::new();
        // Callees the new regions embed: retranslating one would drop its callers' regions.
        let mut keep: Vec<u64> = Vec::new();
        // The transparent code cache records a window that produces regions.
        let recorded = if record {
            self.xcache_window_extents(counts)
        } else {
            None
        };
        if let Some(tier) = self.tier.as_mut() {
            if self.unchained {
                tier.skipped_preempt();
            } else {
                let published =
                    tier.promote(&mut self.t1, &mut self.cache, mem, self.persona, counts);
                for region in published {
                    // Handles and watches of the blocks the region displaced: a stale handle
                    // has no fault-site metadata (a guest fault in it would crash the host).
                    for pc in &region.unlinked {
                        self.blocks.remove(pc);
                        self.guard.unwatch(*pc);
                    }
                    let block = region.block;
                    keep.extend(region.calls.iter().copied());
                    heads.push(block.guest_pc);
                    self.blocks.insert(block.guest_pc, block);
                    self.guard.watch_region(&block, &region.ranges, mem);
                }
                self.guard.sync_fresh(&mut self.t1, mem);
            }
            tier.window_ended(stats.translated, heads.len());
        }
        if let Some(extents) = recorded
            && !heads.is_empty()
        {
            self.xcache.record_window(&heads, counts, &extents);
        }
        self.recent.clear();
        let cold: Vec<u64> = hot
            .into_iter()
            .filter(|pc| !heads.contains(pc) && !keep.contains(pc))
            .collect();
        let report = self
            .t1
            .invalidate_blocks(&self.cache, &cold)
            .map_err(|error| format!("T1 profile: {error}"))?;
        forget_blocks(&report, self, stats);
        Ok(())
    }

    /// Open the next profile window of a new program phase: the blocks translated since the
    /// last window are translated again so they carry counters like the ones still to come.
    fn open_rearm_window(&mut self, stats: &mut JitStats) -> Result<(), String> {
        let recent = std::mem::take(&mut self.recent);
        let average_ns = stats.translate_ns / stats.translated.max(1);
        if let Some(tier) = self.tier.as_mut() {
            let blocks = tier.recount(&recent);
            tier.charge_retranslations(blocks.len(), average_ns);
            let report = self
                .t1
                .invalidate_blocks(&self.cache, &blocks)
                .map_err(|error| format!("T1 profile: {error}"))?;
            forget_blocks(&report, self, stats);
        }
        self.t1.enable_entry_profile(TIER_PROFILE_BUDGET);
        Ok(())
    }

    /// Open a profile window for dispatcher-hot `seeds` found in steady state: translate the
    /// blocks around them again so they carry counters.
    fn open_dispatch_window(
        &mut self,
        mem: &HostSpace,
        seeds: &[u64],
        stats: &mut JitStats,
    ) -> Result<(), String> {
        let skip: HashSet<u64> = self.t1.region_pcs().collect();
        let Some(tier) = self.tier.as_ref() else {
            return Ok(());
        };
        let blocks = tier.neighbourhood(mem, self.persona, seeds, &skip);
        let report = self
            .t1
            .invalidate_blocks(&self.cache, &blocks)
            .map_err(|error| format!("T1 profile: {error}"))?;
        forget_blocks(&report, self, stats);
        self.t1.enable_entry_profile(TIER_PROFILE_BUDGET);
        Ok(())
    }

    /// Parallel runtime, right after a translator change: make the block-entry profile safe
    /// for several host threads and, with the tier-up on, open a profile window. Returns
    /// whether a window is open.
    ///
    /// `ROX_PARALLEL_REGIONS=0` keeps the parallel runtime on plain T1 blocks (the
    /// pre-M6 behaviour, for bisecting).
    fn arm_parallel_tier(&mut self) -> bool {
        if std::env::var_os("ROX_PARALLEL_REGIONS").is_some_and(|value| value == "0") {
            self.tier = None;
        }
        self.t1.share_entry_profile();
        self.recent.clear();
        if self.tier.is_none() {
            return false;
        }
        self.t1.enable_entry_profile(TIER_PROFILE_BUDGET);
        true
    }

    /// Parallel runtime, before a translation with no window open: open the next profile
    /// window when a new phase of the program is due one ([Tier::rearm_due]). Returns
    /// whether it did.
    fn parallel_rearm(&mut self, stats: &mut JitStats) -> Result<bool, String> {
        if !self
            .tier
            .as_ref()
            .is_some_and(|tier| tier.rearm_due(stats.translated, stats.tier_ns))
        {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        self.open_rearm_window(stats)?;
        stats.tier_ns += started.elapsed().as_nanos() as u64;
        Ok(true)
    }

    /// `pc` was translated, inside a profile window or not: the bookkeeping for
    /// [T1Jit::open_rearm_window] and the tier-up's phase detection ([Tier::note_translated]).
    fn note_translated(&mut self, pc: u64, window: bool) {
        if let Some(tier) = self.tier.as_mut() {
            tier.note_translated(pc);
            if !window {
                if self.recent.len() >= 1024 {
                    self.recent.drain(..512);
                }
                self.recent.push(pc);
            }
        }
    }

    /// Build the translator and import the persistent cache, when one was requested.
    fn open(
        persona: Persona,
        guest: rox_aot::GuestIdentity,
        mem: &HostSpace,
        live: &[rox_aot::ImageIdentity],
        load: Option<&Path>,
    ) -> Result<(T1Jit, ImportedCache), String> {
        let mut t1 = T1::new(t1_config(persona));
        let LoadedCache {
            cache,
            blocks,
            pending,
            published,
            filtered,
            eager_images,
        } = open_code_cache(&mut t1, persona, guest, mem, load, live)?;
        let mut jit = T1Jit {
            t1,
            cache,
            blocks: HashMap::default(),
            guard: CodeGuard::new(),
            persona,
            pending,
            published,
            refused: HashSet::default(),
            cold: HashMap::default(),
            unchained: false,
            polled: false,
            idle_preempt: 0,
            register_map: t1_config(persona).register_map,
            tier: None,
            recent: Vec::new(),
            flushes: 0,
            code_bytes_flushed: 0,
            xcache: xcache::Generation::disabled(),
        };
        for block in &blocks {
            jit.guard.watch(block, mem);
            jit.blocks.insert(block.guest_pc, *block);
        }
        let imported = ImportedCache {
            loaded: blocks.len() as u64,
            filtered: filtered.dropped() as u64,
            eager_images: eager_images as u64,
        };
        Ok((jit, imported))
    }
}

impl JitResetter for T1Jit {
    fn reset_for_process(&mut self) -> Result<(), String> {
        // The inherited cache is the parent's MAP_SHARED memfd: give this process a private
        // file at the same addresses before translating anything into it.
        self.cache
            .renew()
            .map_err(|error| format!("code cache: {error}"))?;
        self.t1 = T1::new(t1_config(self.persona));
        self.blocks.clear();
        self.guard.clear();
        self.pending.clear();
        self.published.clear();
        self.refused.clear();
        self.forget_regions();
        self.unchained = false;
        self.polled = false;
        self.idle_preempt = 0;
        self.xcache.restart();
        Ok(())
    }

    fn persona(&self) -> Persona {
        self.persona
    }

    fn save_code_cache(&mut self, mem: &HostSpace) {
        self.xcache_save(mem);
    }
}

/// One exec image resolved to a host file, after following any `#!` interpreter.
struct PreparedExec {
    host_path: PathBuf,
    /// Rootfs mode: the guest path of the image, which /proc/self/exe reports.
    guest_path: Option<Vec<u8>>,
    bytes: rox_linux_user::FileBytes,
    argv: Vec<String>,
    env: Vec<String>,
}

/// Parse the first line of a `#!` script.
fn parse_shebang(bytes: &[u8]) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    let line = bytes.get(2..)?;
    let line = &line[..line.len().min(256)];
    let end = line
        .iter()
        .position(|&byte| byte == b'\n')
        .unwrap_or(line.len());
    let line = &line[..end];
    let mut at = 0;
    while at < line.len() && matches!(line[at], b' ' | b'\t') {
        at += 1;
    }
    let start = at;
    while at < line.len() && !matches!(line[at], b' ' | b'\t' | b'\n') {
        at += 1;
    }
    if at == start {
        return None;
    }
    let interp = line[start..at].to_vec();
    while at < line.len() && matches!(line[at], b' ' | b'\t') {
        at += 1;
    }
    let argument = if at < line.len() {
        Some(line[at..].to_vec())
    } else {
        None
    };
    Some((interp, argument))
}

/// Follow a guest-relative path inside the sysroot, resolving symlinks the way a chroot would.
///
/// A distribution ships applets as absolute symlinks (`/bin/cat -> /bin/busybox`). Resolving
/// that link with the host kernel would read the host's `/bin/busybox` (or fail), not the
/// sysroot's; exec must stay inside the sysroot exactly like qemu-user's `-L`.
fn resolve_in_root(root: &Path, guest: &Path) -> Result<PathBuf, i32> {
    use std::collections::VecDeque;
    use std::path::Component;

    fn parts(path: &Path) -> VecDeque<std::ffi::OsString> {
        path.components()
            .filter_map(|component| match component {
                Component::Normal(name) => Some(name.to_os_string()),
                Component::ParentDir => Some(std::ffi::OsString::from("..")),
                _ => None,
            })
            .collect()
    }

    let mut resolved: Vec<std::ffi::OsString> = Vec::new();
    let mut queue = parts(guest);
    let mut hops = 0u32;
    while let Some(name) = queue.pop_front() {
        if name == ".." {
            resolved.pop();
            continue;
        }
        resolved.push(name);
        let mut candidate = root.to_path_buf();
        for part in &resolved {
            candidate.push(part);
        }
        match std::fs::symlink_metadata(&candidate) {
            Ok(meta) if meta.file_type().is_symlink() => {
                hops += 1;
                if hops > 40 {
                    return Err(rox_linux_user::hostproc::errno::ELOOP);
                }
                let target = std::fs::read_link(&candidate).map_err(|error| {
                    error
                        .raw_os_error()
                        .unwrap_or(rox_linux_user::hostproc::errno::EIO)
                })?;
                resolved.pop();
                if target.is_absolute() {
                    resolved.clear();
                }
                let mut inner = parts(&target);
                while let Some(part) = inner.pop_back() {
                    queue.push_front(part);
                }
            }
            Ok(_) => {}
            Err(error) => {
                return Err(error
                    .raw_os_error()
                    .unwrap_or(rox_linux_user::hostproc::errno::ENOENT));
            }
        }
    }
    let mut out = root.to_path_buf();
    for part in resolved {
        out.push(part);
    }
    Ok(out)
}

/// Resolve an exec path through the sysroot, following symlinks inside it.
fn resolve_exec_path(path: &Path, sysroot: Option<&Path>) -> Result<PathBuf, i32> {
    let Some(root) = sysroot else {
        return Ok(path.to_path_buf());
    };
    let Ok(guest) = path.strip_prefix(root) else {
        return Ok(path.to_path_buf());
    };
    resolve_in_root(root, guest)
}

/// Map a guest path to the host file the sysroot overlay would use.
fn guest_path_to_host(path: &[u8], sysroot: Option<&Path>) -> PathBuf {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let path = PathBuf::from(OsStr::from_bytes(path));
    let Some(root) = sysroot else {
        return path;
    };
    if let Ok(relative) = path.strip_prefix("/") {
        let candidate = root.join(relative);
        if candidate.exists() {
            return candidate;
        }
    }
    path
}

/// Resolve and read an exec image, following `#!` interpreters up to the kernel's four levels.
fn prepare_exec(request: ExecRequest, sysroot: Option<&Path>) -> Result<PreparedExec, i32> {
    use rox_linux_user::hostproc::errno;
    let mut script_path = request.path;
    let mut path = resolve_exec_path(&guest_path_to_host(&script_path, sysroot), sysroot)?;
    let mut argv = request.argv;
    for _ in 0..4 {
        let bytes = rox_linux_user::FileBytes::read(&path)
            .map_err(|error| error.raw_os_error().unwrap_or(errno::EIO))?;
        if bytes.starts_with(b"#!") {
            let (interp, argument) = parse_shebang(&bytes).ok_or(errno::ENOEXEC)?;
            let mut next = Vec::with_capacity(argv.len() + 2);
            next.push(String::from_utf8_lossy(&interp).into_owned());
            if let Some(argument) = argument {
                next.push(String::from_utf8_lossy(&argument).into_owned());
            }
            // Match Linux fs/binfmt_script.c: pass the caller's unresolved script pathname (not the
            // symlink target) so multicall scripts such as `addgroup -> adduser` see their invoked name.
            next.push(String::from_utf8_lossy(&script_path).into_owned());
            if argv.len() > 1 {
                next.extend_from_slice(&argv[1..]);
            }
            argv = next;
            script_path = interp;
            path = resolve_exec_path(&guest_path_to_host(&script_path, sysroot), sysroot)?;
            continue;
        }
        return Ok(PreparedExec {
            host_path: path,
            guest_path: None,
            bytes,
            argv,
            env: request.env,
        });
    }
    Err(errno::ELOOP)
}

/// Rootfs mode: resolve and read an exec image, following `#!` interpreters inside the rootfs.
///
/// The request carries the guest path. Each image (and interpreter) is resolved through the
/// rootfs, so an absolute `#!` interpreter names the rootfs's program, and the script argument
/// the interpreter receives is the unresolved guest path (matching Linux `binfmt_script`), never
/// a host path or symlink target.
fn prepare_exec_rootfs(request: ExecRequest, syscalls: &Syscalls) -> Result<PreparedExec, i32> {
    use rox_linux_user::hostproc::errno;
    use std::os::unix::ffi::OsStrExt;
    let resolve = |guest: &[u8]| -> Result<(Vec<u8>, PathBuf), i32> {
        let host = syscalls.rootfs_host_path(guest).ok_or(errno::ENOENT)??;
        let canonical = syscalls
            .process
            .rootfs
            .as_ref()
            .and_then(|rootfs| rootfs.to_guest(&host))
            .unwrap_or_else(|| guest.to_vec());
        Ok((canonical, PathBuf::from(std::ffi::OsStr::from_bytes(&host))))
    };
    let mut script_path = request.path;
    let (mut guest, mut path) = resolve(&script_path)?;
    let mut argv = request.argv;
    for _ in 0..4 {
        let bytes = rox_linux_user::FileBytes::read(&path)
            .map_err(|error| error.raw_os_error().unwrap_or(errno::EIO))?;
        if bytes.starts_with(b"#!") {
            let (interp, argument) = parse_shebang(&bytes).ok_or(errno::ENOEXEC)?;
            let mut next = Vec::with_capacity(argv.len() + 2);
            next.push(String::from_utf8_lossy(&interp).into_owned());
            if let Some(argument) = argument {
                next.push(String::from_utf8_lossy(&argument).into_owned());
            }
            next.push(String::from_utf8_lossy(&script_path).into_owned());
            if argv.len() > 1 {
                next.extend_from_slice(&argv[1..]);
            }
            argv = next;
            script_path = interp;
            (guest, path) = resolve(&script_path)?;
            continue;
        }
        return Ok(PreparedExec {
            host_path: path,
            guest_path: Some(guest),
            bytes,
            argv,
            env: request.env,
        });
    }
    Err(errno::ELOOP)
}

/// The errno an `execve` reports for a loader failure.
fn load_errno(error: &rox_linux_user::UserError) -> i32 {
    use rox_linux_user::UserError as E;
    use rox_linux_user::hostproc::errno;
    match error {
        E::Io { source, .. } => source.raw_os_error().unwrap_or(errno::EIO),
        E::NotElf
        | E::Truncated
        | E::ElfClass(_)
        | E::ElfEndian(_)
        | E::ElfIdent(_)
        | E::ElfMachine(_)
        | E::ElfType(_)
        | E::Malformed(_)
        | E::UnsupportedRelocation(_)
        | E::DynamicUnsupported(_) => errno::ENOEXEC,
        E::MissingSysroot(_) | E::MissingLibrary(_) | E::DynLink(_) => errno::ENOENT,
        E::Memory(_) => errno::ENOMEM,
        E::StackOverflow => errno::E2BIG,
        E::InvalidSveVl(_) => errno::EINVAL,
        E::StepBudget(_) | E::Deadlock => errno::EIO,
    }
}

/// Reject an exec image before the current address space is destroyed.
///
/// The T1/T2 exec path has to clear the old mappings before the new image can be mapped in the
/// same identity-mapped space. A file that is not an AArch64 ELF must therefore be rejected
/// first: `execve` reports ENOEXEC and leaves the process running, which is exactly what a
/// shell relies on when it falls back to interpreting a text file itself.
fn validate_exec_bytes(bytes: &[u8]) -> Result<(), i32> {
    use rox_linux_user::hostproc::errno;
    if bytes.len() < 64 || &bytes[..4] != b"\x7fELF" {
        return Err(errno::ENOEXEC);
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(errno::ENOEXEC);
    }
    let machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if machine != 183 {
        return Err(errno::ENOEXEC);
    }
    let kind = u16::from_le_bytes([bytes[16], bytes[17]]);
    if kind != 2 && kind != 3 {
        return Err(errno::ENOEXEC);
    }
    Ok(())
}

/// Remove every guest mapping from an identity-mapped space.
///
/// The T1/T2 dispatchers cannot create a second [`HostSpace`] in one host process, so `execve`
/// empties the existing one and loads the new image into it. The reserved PROT_NONE chunks stay:
/// they are the space's `mmap` arena, not guest mappings.
fn clear_guest_mappings(mem: &mut HostSpace) {
    let ranges: Vec<(u64, u64)> = mem.vmas().iter().map(|vma| (vma.start, vma.end)).collect();
    for (start, end) in ranges {
        if end > start {
            let _ = mem.unmap(start, end - start);
        }
    }
}

/// Guest path of the image an exec installed, as /proc/self/exe reports it.
fn absolute_image_path(path: &[u8]) -> Vec<u8> {
    // Like the kernel's /proc/self/exe: symlinks and `..` resolved when the file exists.
    // The same rule as the T0 runner: canonical when the file exists, else made absolute.
    use std::os::unix::ffi::OsStrExt;
    let raw = Path::new(std::ffi::OsStr::from_bytes(path));
    std::fs::canonicalize(raw)
        .or_else(|_| std::path::absolute(raw))
        .map(|absolute| absolute.as_os_str().as_bytes().to_vec())
        .unwrap_or_else(|_| path.to_vec())
}

/// Perform an execve whose arguments were already copied out of guest memory.
///
/// The new image is loaded in place, the caller's descriptor table drops FD_CLOEXEC entries and
/// the process identity is reset. Once the old mappings have been cleared a loader failure can
/// no longer be reported to a live process, so the file is read and the new image is validated
/// as far as possible first; a mapping failure after that reports ENOMEM (the process is gone,
/// exactly as the kernel's execve leaves a process with no memory on a late failure).
#[allow(clippy::too_many_arguments)]
fn exec_in_place(
    request: ExecRequest,
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    persona: Persona,
    tracker: Option<&mut ImageTracker>,
) -> Result<(), i32> {
    let prepared = if syscalls.process.rootfs.is_some() {
        prepare_exec_rootfs(request, syscalls)?
    } else {
        prepare_exec(request, syscalls.process.sysroot.as_deref())?
    };
    if syscalls.process.rootfs.is_some() && rox_linux_user::rootfs::is_x86_64_elf(&prepared.bytes) {
        use std::os::unix::ffi::OsStrExt;
        // An x86-64 program runs natively, but only from a bind: the rootfs is an AArch64
        // distribution, and a host binary there would be a confusing accident.
        let host_bytes = prepared.host_path.as_os_str().as_bytes();
        if !syscalls.rootfs_is_bind_host(host_bytes) {
            return Err(rox_linux_user::hostproc::errno::ENOEXEC);
        }
        let fds: Vec<(i32, i32)> = syscalls
            .fds
            .guest_fds()
            .filter(|&fd| syscalls.fds.cloexec(fd) == Some(false))
            .filter_map(|fd| syscalls.fds.get(fd).map(|host| (fd, host)))
            .collect();
        // The profile and knobs travel with it, so a rox it starts through binfmt keeps them.
        let mut env = prepared.env;
        env.extend(knobs::exports());
        return Err(rox_linux_user::rootfs::exec_native(
            &prepared.host_path,
            &prepared.argv,
            &env,
            &fds,
        ));
    }
    validate_exec_bytes(&prepared.bytes)?;
    let config = LoadConfig {
        persona,
        sysroot: syscalls.process.sysroot.clone(),
        mode: rox_linux_user::dynlink::LoadMode::Interpreter,
        main_path: Some(prepared.host_path.clone()),
        sve_vl_bits: None,
    };
    if std::env::var_os("ROX_PROC_TRACE").is_some() {
        eprintln!(
            "rox proc: {} exec {} ({} vmas before, {} bytes)",
            syscalls.process.pid,
            prepared.host_path.display(),
            mem.vmas().len(),
            prepared.bytes.len()
        );
    }
    clear_guest_mappings(mem);
    let loaded = match rox_linux_user::loader::load_elf_host_in_place(
        mem,
        &prepared.bytes,
        &prepared.argv,
        &prepared.env,
        &config,
    ) {
        Ok(loaded) => loaded,
        Err(error) => {
            if std::env::var_os("ROX_PROC_TRACE").is_some() {
                eprintln!(
                    "rox proc: {} exec {} failed: {error}",
                    syscalls.process.pid,
                    prepared.host_path.display()
                );
            }
            return Err(load_errno(&error));
        }
    };
    syscalls.fds.close_cloexec();
    // The image list (and with it every cache identity) describes the old program.
    images::note_exec();
    if let Some(tracker) = tracker {
        let hashing = tracker.hashing();
        let images = if hashing == images::Hashing::Off {
            Vec::new()
        } else {
            loaded_identities(
                &prepared.host_path,
                &prepared.bytes,
                loaded.base,
                loaded.entry,
                loaded.interp.as_ref(),
                hashing,
            )
        };
        tracker.exec_reset(images);
    }
    if std::env::var_os("ROX_PROC_TRACE").is_some() {
        eprintln!(
            "rox proc: {} loaded pc {:#x} sp {:#x} entry {:#x} base {:#x}, {} vmas",
            syscalls.process.pid,
            loaded.state.pc,
            loaded.state.sp,
            loaded.entry,
            loaded.base,
            mem.vmas().len()
        );
    }
    syscalls.process.exec_reset(
        loaded.state,
        &prepared
            .host_path
            .to_string_lossy()
            .into_owned()
            .into_bytes(),
    );
    syscalls.process.exe_path = Some(match &prepared.guest_path {
        Some(guest) => guest.clone(),
        None => absolute_image_path(
            &prepared
                .host_path
                .to_string_lossy()
                .into_owned()
                .into_bytes(),
        ),
    });
    syscalls.process.argv = prepared
        .argv
        .iter()
        .map(|argument| argument.as_bytes().to_vec())
        .collect();
    *state = syscalls.process.threads.current_cpu();
    threading.after_exec();
    bridge.request_reset();
    bridge.after_exec();
    Ok(())
}

/// Intercept the process-level syscalls the T1/T2 dispatchers own.
fn intercept_process(
    nr: u64,
    args: [u64; 6],
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
) -> Result<Option<Intercept>, String> {
    use rox_linux_user::hostproc::errno;
    use rox_linux_user::syscall::nr as number;
    let outcome = match nr {
        number::CLONE => {
            // The low byte is the exit signal, not a flag.
            let flags = args[0] & !0xff;
            if flags & thread::CLONE_VFORK != 0 || flags & thread::CLONE_VM == 0 {
                Some(Intercept::Done(bridge.fork_like(
                    flags, args[1], args[2], args[3], args[4], false, state, mem, syscalls,
                    threading,
                )))
            } else {
                None
            }
        }
        number::CLONE3 => {
            let ptr = args[0];
            let size = args[1];
            if size < 8 {
                return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::EINVAL))));
            }
            const CLONE_ARGS_SIZE: u64 = 88;
            let take = size.min(CLONE_ARGS_SIZE) as usize;
            let mut buf = [0u8; CLONE_ARGS_SIZE as usize];
            if mem.read(ptr, &mut buf[..take]).is_err() {
                return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::EFAULT))));
            }
            if size > CLONE_ARGS_SIZE {
                let mut extra = [0u8; 8];
                if mem.read(ptr + CLONE_ARGS_SIZE, &mut extra).is_err() {
                    return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::EFAULT))));
                }
                if extra.iter().any(|&byte| byte != 0) {
                    return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::E2BIG))));
                }
            }
            let field = |index: usize| -> u64 {
                let at = index * 8;
                if at + 8 <= take {
                    u64::from_le_bytes(buf[at..at + 8].try_into().unwrap())
                } else {
                    0
                }
            };
            let flags = field(0);
            let child_tid = field(2);
            let parent_tid = field(3);
            let exit_signal = field(4);
            let stack = field(5);
            let stack_size = field(6);
            let tls = field(7);
            let fork_like = flags & thread::CLONE_VFORK != 0 || flags & thread::CLONE_VM == 0;
            if !fork_like {
                None
            } else {
                if exit_signal > 0xff {
                    return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::EINVAL))));
                }
                if field(1) != 0 || field(8) != 0 || field(9) != 0 || field(10) != 0 {
                    return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::ENOSYS))));
                }
                if (stack == 0) != (stack_size == 0) {
                    return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::EINVAL))));
                }
                let child_stack = if stack == 0 {
                    0
                } else {
                    match stack.checked_add(stack_size) {
                        Some(value) => value,
                        None => {
                            return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::EINVAL))));
                        }
                    }
                };
                Some(Intercept::Done(bridge.fork_like(
                    flags,
                    child_stack,
                    parent_tid,
                    tls,
                    child_tid,
                    flags & thread::CLONE_VFORK != 0,
                    state,
                    mem,
                    syscalls,
                    threading,
                )))
            }
        }
        number::EXECVE => match bridge.read_exec_args(mem, syscalls, args[0], args[1], args[2]) {
            Ok(request) => Some(Intercept::Exec(request)),
            Err(errno) => return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno)))),
        },
        number::EXECVEAT => {
            const AT_FDCWD: i32 = -100;
            const AT_EMPTY_PATH: i32 = 0x1000;
            if args[0] as i32 != AT_FDCWD || args[4] as i32 & !AT_EMPTY_PATH != 0 {
                return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno::EINVAL))));
            }
            match bridge.read_exec_args(mem, syscalls, args[1], args[2], args[3]) {
                Ok(request) => Some(Intercept::Exec(request)),
                Err(errno) => return Ok(Some(Intercept::Done(SyscallOutcome::Errno(errno)))),
            }
        }
        number::WAIT4 => Some(Intercept::Done(bridge.wait4(
            mem,
            syscalls,
            args[0] as i32,
            args[1],
            args[2] as i32,
            args[3],
        ))),
        number::WAITID => Some(Intercept::Done(bridge.waitid(
            mem,
            syscalls,
            args[0] as i32,
            args[1] as i32,
            args[2],
            args[3] as i32,
            args[4],
        ))),
        number::IOCTL => bridge.tty_ioctl(mem, syscalls, args[0] as i32, args[1], args[2]),
        number::OPENAT => {
            if rox_linux_user::tty::is_dev_tty_path(mem, args[1]) {
                Some(Intercept::Done(
                    bridge.open_dev_tty(syscalls, args[2] as i32),
                ))
            } else {
                None
            }
        }
        number::OPENAT2 => {
            if !rox_linux_user::tty::is_dev_tty_path(mem, args[1]) {
                None
            } else if args[2] == 0 {
                Some(Intercept::Done(SyscallOutcome::Errno(errno::EFAULT)))
            } else {
                let mut buf = [0u8; 8];
                if mem.read(args[2], &mut buf).is_err() {
                    Some(Intercept::Done(SyscallOutcome::Errno(errno::EFAULT)))
                } else {
                    Some(Intercept::Done(bridge.open_dev_tty(
                        syscalls,
                        i32::from_le_bytes(buf[0..4].try_into().unwrap()),
                    )))
                }
            }
        }
        number::KILL => bridge.kill(args[0] as i32, args[1] as i32, syscalls),
        number::SETPGID => Some(bridge.setpgid(args[0] as i32, args[1] as i32, syscalls)),
        number::SETSID => Some(bridge.setsid(syscalls)),
        number::GETPGID => bridge.getpgid(args[0] as i32),
        number::GETSID => bridge.getsid(args[0] as i32),
        _ => None,
    };
    Ok(outcome)
}

/// Like [`run_jit`] with explicit persistent-cache options.
///
/// With `aot.load`, the cache is imported before the dispatcher starts: every block in the
/// image is inserted into the block map, so the run executes imported code and never calls
/// T1::compile for a hit. A guest PC absent from the image is translated normally. With
/// `aot.dump`, every block of the translator (imported and newly compiled) is written after the
/// run, including on a guest error, so a partial run can still populate a cache.
pub fn run_jit_with(
    path: &str,
    argv: &[String],
    env: &[String],
    aot: AotOptions,
) -> Result<(i32, JitStats), String> {
    let persona = PersonaChoice::resolve(None)?.persona();
    run_jit_with_persona(path, argv, env, aot, persona)
}

/// Like run_jit_with with the persona already resolved.
///
/// The CLI resolves the flag/environment once and passes the same Persona to the T0, T1, T2
/// and aot dispatchers. Library callers that do not care about the choice keep using
/// run_jit_with, which reads ROX_PERSONA/ROX_CPU and otherwise stays on baseline.
pub fn run_jit_with_persona(
    path: &str,
    argv: &[String],
    env: &[String],
    aot: AotOptions,
    persona: Persona,
) -> Result<(i32, JitStats), String> {
    run_jit_tiered(path, argv, env, aot, persona, false)
}

/// The new T2 (`ROX_T2=1`): the T1 dispatcher with default-on profile windows and region
/// tier-up of hot loops ([tier]). Same arguments as [run_jit_persona].
pub fn run_t2_tiered_persona(
    path: &str,
    argv: &[String],
    env: &[String],
    persona: PersonaChoice,
) -> Result<(i32, JitStats), String> {
    run_jit_tiered(
        path,
        argv,
        env,
        AotOptions::from_env(),
        persona.persona(),
        true,
    )
}

/// The T1 dispatcher, with region tier-up when `tiered`.
///
/// A run that loads or dumps a persistent cache never tiers up: the image format carries no
/// region ranges or fault sites, so regions must not reach it.
fn run_jit_tiered(
    path: &str,
    argv: &[String],
    env: &[String],
    aot: AotOptions,
    persona: Persona,
    tiered: bool,
) -> Result<(i32, JitStats), String> {
    let tiered = tiered && aot.load.is_none() && aot.dump.is_none();
    let aot_cache = aot.load.is_some() || aot.dump.is_some();
    // The transparent code cache (`xcache.rs`): not with `rox aot`, a debugger or the knobs
    // that change which blocks exist.
    let code_cache = xcache::enabled()
        && !aot_cache
        && !debug::active()
        && std::env::var_os("ROX_T1_BISECT").is_none()
        && std::env::var_os("ROX_T1_REMAP").is_none();
    let hashing = if aot_cache {
        images::Hashing::Content
    } else if code_cache {
        images::Hashing::Stat
    } else {
        images::Hashing::Off
    };
    let program = load_host_program(path, argv, env, persona, hashing)?;
    let guest = program.guest;
    let mut state = program.state;
    let mut mem = program.mem;
    let mut tracker = ImageTracker::new(program.images, hashing);
    // ROX_PIE_BASE pins the bias the persistent cache is allowed to describe. rox's loader maps
    // every ET_DYN main image at DYN_BASE, so a different value can only be honoured by a
    // loader that accepts a base; refusing the cache when it does not match is what keeps
    // generated code from being executed against addresses it was not compiled for.
    let load = if pie_base_matches(guest.bias) {
        aot.load.as_deref()
    } else {
        None
    };
    let (mut jit, imported) = T1Jit::open(persona, guest, &mem, tracker.images(), load)?;
    if code_cache {
        jit.xcache = xcache::Generation::new(tracker.shared());
    }
    // Opt-in JIT symbolisation for `perf`: ROX_T1_PERFMAP=1 records every block and writes
    // /tmp/perf-<pid>.map (plus the block bytes to /tmp/rox-t1-<pid>.bin) when the run ends;
    // ROX_T1_PERFMAP_DIR names another directory.
    let perf_map = std::env::var_os("ROX_T1_PERFMAP").is_some_and(|value| value != "0");
    // ROX_T1_FALLBACKS=1: report the hottest PCs the dispatcher stepped through T0.
    let fallback_log = std::env::var_os("ROX_T1_FALLBACKS").is_some();
    let mut fallbacks: HashMap<(u64, u32), u64> = HashMap::new();
    if perf_map {
        jit.t1.enable_profile();
    }
    let mut syscalls = syscalls_for(program.sysroot, path);
    syscalls.process.sysroot_strict = std::env::var_os("ROX_SYSROOT").is_some();
    if syscalls.process.auxv.is_empty() {
        syscalls.process.auxv = program.auxv;
    }
    // /proc/cpuinfo reports exactly the HWCAP bits the auxiliary vector carries, so the T1
    // process context must see the same persona projection the loader and T0 runner use.
    let (hwcap, hwcap2) = rox_linux_user::hwcap(&persona);
    syscalls.process.hwcap = hwcap;
    syscalls.process.hwcap2 = hwcap2;
    // AT_HWCAP advertised SVE, so the prctl surface must be live at the same vector length the
    // loader installed. This mirrors the T0 runner and keeps PR_SVE_GET_VL/SET_VL consistent.
    if persona.sve {
        syscalls.process.enable_sve();
        syscalls.process.adopt_sve_vl(state.vl_bits());
    }
    let mut threading = Threading::install(&mut syscalls, state);
    // Guest threads on their own host threads (the default; `--threads=coop` opts out;
    // docs/design/PARALLEL-THREADS.md). An AOT cache (`rox aot`), a debugger and the
    // deterministic clock need the cooperative runtime. The transparent code cache
    // (`ROX_CODE_CACHE`) does not.
    let parallel_threads = parallel::requested()
        && aot.load.is_none()
        && aot.dump.is_none()
        && !debug::active()
        && !rox_linux_user::clock::fast_forward();
    threading.set_parallel(parallel_threads);
    if parallel_threads {
        // Guest threads really run in parallel, so the guest may size its pools from the
        // host's CPUs (sched_getaffinity, /proc/cpuinfo, the sysfs CPU lists).
        rox_linux_user::hostproc::set_guest_cpus(rox_linux_user::hostproc::host_cpus());
    }
    // A guest access to an unmapped or protected page is a host fault in generated code; the
    // hook resumes it at the access's recovery stub so T0 raises the precise guest fault.
    rox_linux_user::hostproc::set_fault_hook(Some(t1_fault_hook));
    let mut bridge = ProcessBridge::new_root();
    bridge.adopt_host_terminal(&mut syscalls);
    let mut stats = JitStats {
        aot_loaded: imported.loaded,
        aot_filtered: imported.filtered,
        aot_images: imported.eager_images,
        ..JitStats::default()
    };
    let trace = std::env::var_os("ROX_AOT_TRACE").is_some();
    // A training run translates every block it reaches: the cache it writes is meant to hold
    // the program's code, not only the code that was hot in this run.
    // The start-up profile that chooses the register homes, opt-in with `ROX_T1_REMAP=1`: it
    // gains 7% on interpreter-shaped loops but its counting window and the patched counters
    // cost 1.5-3.5% on programs whose default homes are already right (CoreMark, sqlite,
    // lua). A persistent cache is built for and validated against the default map, so a run
    // with one never remaps.
    let mut entry_profile = tiered
        || (aot.load.is_none()
            && aot.dump.is_none()
            && std::env::var_os("ROX_T1_REMAP").is_some_and(|value| value == "1"));
    let want_stats = std::env::var_os("ROX_JIT_VERBOSE").is_some()
        || std::env::var_os("ROX_T2_STATS").is_some()
        || STATS_REQUESTED.load(Ordering::Relaxed);
    if tiered {
        let planner: tier::Planner = match std::env::var("ROX_T2_PLANNER").as_deref() {
            Ok("naive") => tier::naive_planner,
            _ => tier::default_planner,
        };
        jit.tier = Some(Tier::new(planner, want_stats));
    }
    if entry_profile {
        jit.t1.enable_entry_profile(if tiered {
            TIER_PROFILE_BUDGET
        } else {
            ENTRY_PROFILE_BUDGET
        });
    }
    // Under a debugger every block is translated on its first visit: the cold path runs several
    // instructions in T0 without looking at breakpoints.
    let cold_visits = if aot.dump.is_some() || debug::active() {
        TRANSLATE_AT_ONCE.store(true, Ordering::Relaxed);
        1
    } else {
        cold_visits()
    };

    // Debug knob: ROX_T1_BISECT=<lo>-<hi> (hex guest PCs) translates only blocks whose entry PC
    // lies in [lo, hi); every other block runs in the interpreter. Bisecting the range finds a
    // miscompiled block (ROX_T1_PERFMAP=1 lists the translated entry PCs).
    let bisect_range: Option<(u64, u64)> = std::env::var("ROX_T1_BISECT").ok().and_then(|v| {
        let (lo, hi) = v.split_once('-')?;
        Some((
            u64::from_str_radix(lo, 16).ok()?,
            u64::from_str_radix(hi, 16).ok()?,
        ))
    });
    let result = (|| -> Result<i32, String> {
        let mut steps: u64 = 0;
        let budget = step_budget();
        // The last translation failure flushed the code cache and nothing ran since.
        let mut just_flushed = false;
        while steps < budget {
            // The guest is about to create its first thread in a `--threads=parallel` run:
            // the parallel runtime takes the process over from here to its exit.
            if threading.parallel_pending() {
                return parallel::run(
                    &mut state,
                    &mut mem,
                    &mut syscalls,
                    &mut threading,
                    &mut bridge,
                    &mut jit,
                    &mut tracker,
                    &mut stats,
                    persona,
                );
            }
            // A safe point between translated blocks: a compute-bound thread yields here, and a
            // thread that is still runnable after a syscall gives the others their turn.
            if let Step::Exit(code) = threading.tick(
                &mut mem,
                &mut syscalls,
                &mut state,
T1_QUANTUM_BLOCKS,
                &mut bridge,
            )? {
                return Ok(code);
            }
            // A debugger needs the dispatcher back regularly to notice an interrupt (Ctrl-C).
            let threads = syscalls.process.threads.len() > 1;
            // Several threads: the slice timer and the interrupt polls preempt (M2c). A
            // debugger, a deterministic run and a lone thread with a timer keep the counted
            // translator.
            let polled = threads && !debug::active() && threading::timer_preempt_enabled();
            let preempt = threads || timers_armed(&syscalls) || debug::active();
            if polled {
                jit.idle_preempt = 0;
                if !jit.polled {
                    jit.xcache_save(&mem);
                    jit.enter_polled();
                    threading.set_timed(true);
                    // The solo phase's regions went with its code; profile the threaded phase.
                    if tiered {
                        jit.t1.enable_entry_profile(TIER_PROFILE_BUDGET);
                        entry_profile = true;
                    }
                }
            } else if preempt {
                jit.idle_preempt = 0;
                if jit.polled {
                    jit.xcache_save(&mem);
                    jit.rechain();
                    threading.set_timed(false);
                }
                if !jit.unchained {
                    jit.xcache_save(&mem);
                    jit.unchain()?;
                }
            } else if jit.unchained || jit.polled {
                jit.idle_preempt += 1;
                if jit.idle_preempt >= TIMER_DISARM_HYSTERESIS {
                    jit.xcache_save(&mem);
                    jit.rechain();
                    threading.set_timed(false);
                }
            }
            steps += 1;
            if fp_trap_storm() {
                jit.fp_trap_deopt();
            }
            // A new phase of the program (many fresh translations since the last window)
            // opens the next profile window; it only counts the new blocks.
            if !entry_profile
                && !jit.unchained
                && jit
                    .tier
                    .as_ref()
                    .is_some_and(|tier| tier.rearm_due(stats.translated, stats.tier_ns))
            {
                let started = std::time::Instant::now();
                jit.open_rearm_window(&mut stats)?;
                stats.tier_ns += started.elapsed().as_nanos() as u64;
                entry_profile = true;
                if debug::active() {
                    debug::drop_breakpoint_blocks(&mut jit, &mut stats, None)?;
                }
            }
            // Code that was cold when it was counted turned hot (a new phase that brought no
            // new code): its lingering counters say so. Checked every eighth step at most.
            if !entry_profile
                && !jit.unchained
                && steps & 7 == 0
                && jit
                    .tier
                    .as_mut()
                    .is_some_and(|tier| tier.lingering_due(stats.tier_ns))
                && jit.t1.lingering_entries() >= tier::LINGER_ENTRIES
            {
                let started = std::time::Instant::now();
                jit.finish_lingering(&mem, &mut stats)?;
                if jit
                    .tier
                    .as_mut()
                    .is_some_and(|tier| std::mem::take(&mut tier.cache_full))
                {
                    jit.flush_code_cache();
                }
                stats.tier_ns += started.elapsed().as_nanos() as u64;
                if debug::active() {
                    debug::drop_breakpoint_blocks(&mut jit, &mut stats, None)?;
                }
            }
            if debug::active() {
                match debug::before_dispatch(
                    &mut state,
                    &mut mem,
                    &mut syscalls,
                    &mut threading,
                    &mut bridge,
                    &mut jit,
                    persona,
                    &mut tracker,
                    &mut stats,
                )? {
                    debug::Action::Run => {}
                    debug::Action::Handled => continue,
                    debug::Action::Exit(code) => return Ok(code),
                }
            }
            let pc = state.pc;
            if let Some(tier) = jit.tier.as_mut()
                && !jit.unchained
            {
                tier.note_dispatch(pc);
                if !entry_profile && steps & (tier::DISPATCH_SAMPLE - 1) == 0 {
                    let seeds = tier.take_dispatch_hot();
                    if !seeds.is_empty() {
                        let started = std::time::Instant::now();
                        jit.open_dispatch_window(&mem, &seeds, &mut stats)?;
                        stats.tier_ns += started.elapsed().as_nanos() as u64;
                        if debug::active() {
                            debug::drop_breakpoint_blocks(&mut jit, &mut stats, None)?;
                        }
                        entry_profile = true;
                    }
                }
            }
            if trace {
                eprintln!("rox aot trace: dispatch pc {pc:#x}");
            }
            // A deferred image is published the first time execution reaches it. Its mapping and
            // relocations are complete by then (the loader only transfers control after they
            // are), and the whole image is published at once, so no block of it is ever
            // translated: the hit path below sees the handles in the block map.
            if !jit.pending.is_empty() && !jit.blocks.contains_key(&pc) {
                jit.publish_pending(pc, &mem, tracker.images(), &mut stats);
            }
            let bisect_cold = bisect_range.is_some_and(|(lo, hi)| pc < lo || pc >= hi);
            let missing = !jit.blocks.contains_key(&pc) && !jit.refused.contains(&pc);
            // The transparent code cache (`xcache.rs`) is asked for a missing block on the
            // PC's second visit (a block that runs once is cheaper interpreted than
            // replayed), and right before every translation.
            let mut ask_cache = missing && jit.xcache.active();
            let mut cold_run = false;
            if (cold_visits > 1 || bisect_cold) && missing {
                let visits = jit.cold.entry(pc).or_insert(0);
                *visits += 1;
                if *visits < cold_visits || bisect_cold {
                    cold_run = true;
                    ask_cache &= *visits == xcache::REPLAY_VISIT && !bisect_cold;
                }
                // Otherwise the block is translated now, and a replay is far cheaper whether
                // or not the file was asked before: the visits may predate the generation (a
                // fork child, an `execve` of the same program) or the block was dropped.
            }
            if ask_cache && jit.xcache_lookup(pc, &mem, &mut stats) {
                // A replayed tier-up window filled the code cache, which was flushed.
                entry_profile = false;
                continue;
            }
            if cold_run && !jit.blocks.contains_key(&pc) {
                if let Some(code) = run_cold_block(
                    &mut state,
                    &mut mem,
                    &mut syscalls,
                    &mut threading,
                    &mut bridge,
                    &mut jit,
                    persona,
                    &mut tracker,
                    &mut stats,
                )? {
                    return Ok(code);
                }
                continue;
            }
            let block = match jit.blocks.get(&pc) {
                Some(block) => *block,
                // A PC whose block was refused is remembered: its first instruction has no T1
                // translation, so compiling it again on every visit would only repeat the
                // refusal (the dispatcher takes the one T0 step either way).
                None => match if jit.refused.contains(&pc) {
                    Err(rox_t1::T1Error::Unsupported {
                        pc,
                        word: 0,
                        what: "remembered refusal",
                    })
                } else {
                    let started = std::time::Instant::now();
                    let compiled = jit.t1.compile(&mut jit.cache, &state, &mem, pc, persona);
                    stats.translate_ns += started.elapsed().as_nanos() as u64;
                    compiled
                } {
                    Ok(block) => {
                        stats.translated += 1;
                        just_flushed = false;
                        jit.note_translated(pc, entry_profile);
                        if trace {
                            eprintln!("rox aot trace: translated pc {pc:#x}");
                        }
                        // One compile may also translate eager callees, so the watch set follows
                        // the translator's newly translated blocks rather than just this handle.
                        jit.guard.sync_fresh(&mut jit.t1, &mem);
                        jit.blocks.insert(pc, block);
                        // A block that covers a breakpoint is dropped again and its entry PC
                        // runs in T0, one instruction at a time, up to the breakpoint.
                        if debug::active()
                            && debug::drop_breakpoint_blocks(&mut jit, &mut stats, Some(pc))?
                        {
                            continue;
                        }
                        block
                    }
                    Err(error @ rox_t1::T1Error::Unsupported { .. }) => {
                        stats.t0_steps += 1;
                        jit.refused.insert(pc);
                        if fallback_log {
                            let count = fallbacks
                                .entry((pc, mem.read_u32(pc).unwrap_or(0)))
                                .or_insert(0u64);
                            if *count == 0 {
                                eprintln!("rox t1 refused {pc:#x}: {error}");
                            }
                            *count += 1;
                        }
                        // The fallback executes exactly one instruction, and it is the only path
                        // where rox can see a guest store the T1 templates would have executed
                        // directly. Decode it first: a cache-maintenance instruction is the
                        // architectural flush point, and its line address comes from the state
                        // as it was before the step.
                        let word = mem.read_u32(pc).ok();
                        let flush = word
                            .map_or(Flush::None, |word| decode_flush(word, pc, &state, &persona));
                        if flush == Flush::All {
                            // rox's T0 does not decode IC IALLU/IALLUIS (Linux traps the word at
                            // EL0, and rox-a64 leaves it unallocated), but its only architectural
                            // effect is the instruction-cache flush. Execute it here: skip the
                            // instruction and drop every translation.
                            state.pc = pc.wrapping_add(4);
                        } else if let Step::Exit(code) = fallback_step(
                            &mut state,
                            &mut mem,
                            &mut syscalls,
                            &mut threading,
                            &mut bridge,
                            &mut jit,
                            persona,
                            Some(&mut tracker),
                        )? {
                            return Ok(code);
                        }
                        apply_flush(flush, &mut jit, &mut stats)?;
                        if !word.is_some_and(smc::is_cache_clean) {
                            invalidate_changed(&mut jit, &mem, &mut stats)?;
                        }
                        continue;
                    }
                    // The cache is full: flush it and translate this PC again into the empty
                    // cache. A block that does not fit an empty cache is a real error.
                    Err(rox_t1::T1Error::Cache(rox_cache::CacheError::OutOfSpace { .. }))
                        if !just_flushed =>
                    {
                        just_flushed = true;
                        jit.flush_code_cache();
                        // An open profile window's counters went with the blocks; the
                        // tier-up opens a new one after the next phase of translations.
                        entry_profile = false;
                        if std::env::var_os("ROX_JIT_VERBOSE").is_some() {
                            eprintln!(
                                "rox t1: code cache full at {pc:#x}: flush {} ({} blocks translated so far)",
                                jit.flushes, stats.translated
                            );
                        }
                        continue;
                    }
                    Err(e) => return Err(format!("T1 compile at {pc:#x}: {e}")),
                },
            };
            stats.executed_blocks += 1;
            // With several guest threads the translator counts retired instructions and each
            // chained run stops after a budget, which is the scheduler's preemption point.
            let limit = if jit.unchained {
                T1_PREEMPT_INSNS
            } else {
                u64::MAX
            };
            ACTIVE_T1.store(&raw mut jit.t1, Ordering::Relaxed);
            let exit = jit
                .t1
                .run_block_limited(&block, &mut state, &mut mem, limit);
            ACTIVE_T1.store(std::ptr::null_mut(), Ordering::Relaxed);
            if entry_profile && jit.t1.entry_profile_expired() {
                entry_profile = false;
                let started = std::time::Instant::now();
                if jit.finish_entry_profile(&mem, &mut stats)? {
                    stats.remaps += 1;
                }
                // A region compile that ran out of space left the translator half-updated;
                // flush before any generated code runs again.
                if jit
                    .tier
                    .as_mut()
                    .is_some_and(|tier| std::mem::take(&mut tier.cache_full))
                {
                    jit.flush_code_cache();
                }
                stats.tier_ns += started.elapsed().as_nanos() as u64;
                if debug::active() {
                    debug::drop_breakpoint_blocks(&mut jit, &mut stats, None)?;
                }
            }
            match exit {
                Ok(BlockExit::NextPc(_)) => {
                    // The guest executed `YIELD`: with a sibling thread alive this is a
                    // scheduling point (a spin-wait on another thread's flag).
                    if jit.t1.last_run_yielded()
                        && threading.multi(&syscalls)
                        && let Step::Exit(code) =
                            threading.yield_point(&mut mem, &mut syscalls, &mut state, &mut bridge)?
                    {
                        return Ok(code);
                    }
                }
                Ok(BlockExit::Syscall { pc }) => {
                    // A syscall can write guest memory through a descriptor or change mappings,
                    // so it is a second place where code can be rewritten behind T1's back.
                    let number = state.xr(8);
                    let map_flags = state.xr(3);
                    let map_args = [
                        state.xr(0),
                        state.xr(1),
                        state.xr(2),
                        map_flags,
                        state.xr(4),
                        state.xr(5),
                    ];
                    // With one guest thread nothing but this call can have written guest
                    // memory behind the translator's back since the last check.
                    let alone = syscalls.process.threads.len() == 1;
                    let step = do_syscall(
                        &mut state,
                        &mut mem,
                        &mut syscalls,
                        &mut threading,
                        &mut bridge,
                        &mut jit,
                        pc,
                        Some(&mut tracker),
                    )?;
                    // Code can change from the syscall itself or from the thread the scheduler
                    // switched to, so run the invalidation check before acting on the step.
                    if syscall_may_change_code(number) {
                        jit.guard.refresh_pages(&mem);
                        // Only a call that can turn an existing code page writable needs the
                        // full rescan of translated blocks; brk, munmap and a plain mmap (which
                        // picks a fresh range) cannot, and allocation-heavy guests (sqlite)
                        // issue thousands of them.
                        if syscall_may_make_code_writable(number, map_flags) {
                            sync_code_guard(&mut jit, &mem, number, &map_args);
                        }
                    }
                    if !jit.guard.is_empty() {
                        let written = if alone && syscalls.process.threads.len() == 1 {
                            parallel::syscall_writes(number, &map_args, state.xr(0))
                        } else {
                            None
                        };
                        invalidate_changed_in(
                            &mut jit,
                            &mem,
                            &mut stats,
                            written.as_ref().map(|ranges| &ranges[..]),
                        )?;
                    }
                    if let Step::Exit(code) = step {
                        return Ok(code);
                    }
                }
                Ok(BlockExit::Stop { .. }) => return Ok(0),
                // A helper (SVE/SME) may need the architectural trap path; execute that one
                // instruction in T0 so SIGILL/SIGSEGV reaches the guest instead of aborting rox.
                Err(rox_t1::T1Error::HelperFault { pc: fault_pc, .. }) => {
                    state.pc = fault_pc;
                    stats.t0_steps += 1;
                    if let Step::Exit(code) = fallback_step(
                        &mut state,
                        &mut mem,
                        &mut syscalls,
                        &mut threading,
                        &mut bridge,
                        &mut jit,
                        persona,
                        Some(&mut tracker),
                    )? {
                        return Ok(code);
                    }
                }
                Err(e) => return Err(format!("T1 run at {pc:#x}: {e}")),
            }
        }
        Err(format!(
            "instruction budget of {budget} exhausted at pc {:#x}",
            state.pc
        ))
    })();

    if debug::active() && bridge.is_root() {
        debug::finish(&result);
    }
    // The process is ending (in the parallel runtime the other threads are parked for good).
    if result.is_ok() {
        jit.xcache_save(&mem);
    }
    if let Some(path) = &aot.dump {
        // A forked child or an exec'd image is a different process or a different program; the
        // cache file describes the run the user started and must be written exactly once, by the
        // root process, and only when no exec replaced its image.
        if !bridge.is_root() || bridge.execs() != 0 {
            eprintln!(
                "rox aot: not saving {}: this process forked or exec'd, so its blocks are not the run's cache",
                path.display()
            );
        } else {
            if stats.invalidations != 0 {
                eprintln!(
                    "rox aot: {} invalidation(s) dropped {} block(s) during the run; the cache records the live blocks only",
                    stats.invalidations, stats.invalidated_blocks
                );
            }
            match rox_aot::save_file(path, &jit.t1, &jit.cache, persona, guest, tracker.images()) {
                Ok(report) => eprintln!(
                    "rox aot: saved {} blocks from {} image(s) ({} dispatch entries, {} code bytes, {} file bytes) to {}",
                    report.blocks,
                    report.images,
                    report.dispatch_entries,
                    report.code_bytes,
                    report.file_bytes,
                    path.display()
                ),
                Err(error) => {
                    eprintln!("rox aot: cannot save {}: {error}", path.display());
                    if result.is_ok() {
                        return Err(format!("persistent cache save: {error}"));
                    }
                }
            }
        }
    }
    if perf_map {
        write_perf_map(&jit.t1);
    }
    if fallback_log {
        let mut hot: Vec<_> = fallbacks.into_iter().collect();
        hot.sort_by(|a, b| b.1.cmp(&a.1));
        for ((pc, word), count) in hot.into_iter().take(20) {
            eprintln!("rox t1 fallback: {count:>10} pc={pc:#x} word={word:#010x}");
        }
    }
    stats.threads = threading.spawned();
    stats.thread_switches = threading.switches();
    if std::env::var_os("ROX_JIT_VERBOSE").is_some() && threading.spawned() > 1 {
        eprintln!(
            "rox t1: threads: {} switches, {} by the slice timer",
            threading.switches(),
            threading.preemptions()
        );
    }
    stats.forks = bridge.forks();
    stats.execs = bridge.execs();
    stats.code_bytes = jit.cache.used() as u64;
    stats.code_bytes_total = jit.code_bytes_flushed + stats.code_bytes;
    stats.code_capacity = jit.cache.capacity() as u64;
    stats.code_flushes = jit.flushes;
    let probes = jit.t1.indirect_stats();
    stats.chain_hits = probes.hits;
    stats.chain_misses = probes.misses;
    stats.indirect_exits = probes.hits.saturating_add(probes.misses);
    stats.inlined_calls = jit.t1.stats().inlined_calls;
    stats.thunks = jit.t1.stats().thunks;
    if let Some(tier) = &jit.tier {
        stats.regions = tier.stats.promoted;
        stats.regions_refused = tier.stats.refused.values().sum();
        stats.region_windows = tier.stats.windows;
        stats.region_insts = tier.stats.region_insts;
    }
    stats.syscalls = SYSCALLS.load(Ordering::Relaxed);
    stats.signals = rox_linux_user::signal::DELIVERED.load(Ordering::Relaxed);
    stats.child_process = !bridge.is_root();
    if want_stats
        && !STATS_REQUESTED.load(Ordering::Relaxed)
        && bridge.is_root()
        && let Some(tier) = &jit.tier
    {
        eprintln!("{}", tier.stats.report());
    }
    if TEARDOWN_SKIPPED.load(Ordering::Relaxed) {
        // The process is about to exit: the kernel releases the guest address space, the code
        // cache and the heap in one go, far cheaper than unmapping them piece by piece here.
        // Nothing in them has an effect outside the process when it is dropped.
        core::mem::forget(jit);
        core::mem::forget(mem);
    }
    result.map(|code| (code, stats))
}

/// `rox --stats`: count what the summary needs and leave the reporting to the caller.
static STATS_REQUESTED: AtomicBool = AtomicBool::new(false);

static TEARDOWN_SKIPPED: AtomicBool = AtomicBool::new(false);

/// Tell the T1/T2 dispatchers that the process exits as soon as the guest does, so they leave
/// the guest address space and the translated code to the kernel instead of unmapping them.
/// The `rox` binary calls this; an embedder that runs several guests in one process must not.
pub fn skip_teardown() {
    TEARDOWN_SKIPPED.store(true, Ordering::Relaxed);
}

/// Ask the dispatchers to keep the counters `rox --stats` reports (the tier-up's detailed
/// counters and the indirect-branch probe counts), without their `ROX_*_VERBOSE` exit lines.
pub fn request_stats() {
    STATS_REQUESTED.store(true, Ordering::Relaxed);
}

/// Whether [request_stats] was called.
pub fn stats_requested() -> bool {
    STATS_REQUESTED.load(Ordering::Relaxed)
}

/// The translator whose generated code the dispatcher thread is running, or null.
///
/// Set around every T1 invocation so the host fault hook can map a faulting host instruction
/// to its recovery stub. The dispatcher is the only thread that runs generated code, and the
/// translator is never mutated while that code runs.
static ACTIVE_T1: AtomicPtr<rox_t1::T1> = AtomicPtr::new(std::ptr::null_mut());

/// Byte offset of the saved `RIP` in the x86-64 Linux `ucontext_t`: `uc_flags`, `uc_link` and
/// the 24-byte `uc_stack` precede `uc_mcontext.gregs`, and `REG_RIP` is entry 16.
const UCONTEXT_RIP_OFFSET: usize = 40 + 16 * 8;

/// Byte offset of the saved `EFLAGS` (`REG_EFL`, entry 17 of `gregs`).
const UCONTEXT_EFLAGS_OFFSET: usize = 40 + 17 * 8;
/// Byte offset of `uc_mcontext.fpregs`, the pointer to the saved FXSAVE image (after the 23
/// general registers).
const UCONTEXT_FPREGS_OFFSET: usize = 40 + 23 * 8;
/// Byte offset of `MXCSR` in the FXSAVE image.
const FPSTATE_MXCSR_OFFSET: usize = 24;
/// The `EFLAGS` trap flag: single-step.
const EFLAGS_TF: u64 = 0x100;
/// The `MXCSR` exception mask bits; the flag for mask bit `n` is bit `n - 7`.
const MXCSR_MASKS: u32 = 0x1f80;
/// The `MXCSR` exception flag bits.
const MXCSR_FLAGS: u32 = 0x3f;

/// Host FP exception traps resumed at a recorded site, and traps at any other instruction
/// (single-stepped with the exceptions masked), for `ROX_JIT_VERBOSE`.
static FP_TRAPS: AtomicU64 = AtomicU64::new(0);
static FP_TRAP_STEPS: AtomicU64 = AtomicU64::new(0);
/// Time stamp (TSC) at which the current window of [FP_TRAP_WINDOW] traps began.
static FP_TRAP_WINDOW_START: AtomicU64 = AtomicU64::new(0);
/// A trap storm was detected: the dispatcher drops every translation and retranslates with
/// per-operation checks ([T1Jit::fp_trap_deopt]).
static FP_TRAP_STORM: AtomicBool = AtomicBool::new(false);
/// A trap storm turned trapping FP off for the rest of this process: every translator
/// configuration built from now on ([t1_config]) uses the per-operation checks.
static FP_TRAP_OFF: AtomicBool = AtomicBool::new(false);
/// Whether a trap storm triggers the fallback (`ROX_FP_TRAP_STORM=0` turns it off).
static FP_TRAP_STORM_GUARD: AtomicBool = AtomicBool::new(true);
/// Times the process fell back from trapping FP to the per-operation checks.
static FP_TRAP_DEOPTS: AtomicU64 = AtomicU64::new(0);
/// Time-stamp ticks spent handling traps in the current window.
static FP_TRAP_COST: AtomicU64 = AtomicU64::new(0);
/// Traps per storm-detection window.
const FP_TRAP_WINDOW: u64 = 2048;
/// What the kernel's signal delivery and return cost per trap, in time-stamp ticks, on top
/// of the time the hook itself measures (about a microsecond).
const FP_TRAP_KERNEL_TICKS: u64 = 3000;

/// The time-stamp counter.
fn fp_trap_ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: RDTSC has no preconditions.
    return unsafe { core::arch::x86_64::_rdtsc() };
    #[cfg(not(target_arch = "x86_64"))]
    0
}

/// Count one FP trap that entered the hook at time stamp `entered`, and detect a storm:
/// a window of [FP_TRAP_WINDOW] traps in which trap handling took more than a sixteenth of
/// the time. That is a workload whose results are mostly subnormal, say, which the checked
/// templates run at full speed. Returns whether it just detected one. Async-signal-safe.
fn fp_trap_account(entered: u64) -> bool {
    let now = fp_trap_ticks();
    let cost = now.wrapping_sub(entered).saturating_add(FP_TRAP_KERNEL_TICKS);
    FP_TRAP_COST.fetch_add(cost, Ordering::Relaxed);
    let total = FP_TRAPS.load(Ordering::Relaxed) + FP_TRAP_STEPS.load(Ordering::Relaxed);
    if !total.is_multiple_of(FP_TRAP_WINDOW) {
        return false;
    }
    let start = FP_TRAP_WINDOW_START.swap(now, Ordering::Relaxed);
    let spent = FP_TRAP_COST.swap(0, Ordering::Relaxed);
    if start != 0
        && spent.saturating_mul(16) > now.wrapping_sub(start)
        && FP_TRAP_STORM_GUARD.load(Ordering::Relaxed)
    {
        FP_TRAP_STORM.store(true, Ordering::SeqCst);
        rox_linux_user::hostproc::notify_dispatcher();
        return true;
    }
    false
}

/// Whether a trap storm asked for the fallback to checked FP (the dispatchers poll this).
pub(crate) fn fp_trap_storm() -> bool {
    FP_TRAP_STORM.load(Ordering::Relaxed)
}

/// `(site traps, single-stepped traps)` this process took so far ([rox_t1::T1Config::fp_trap]).
pub fn fp_trap_counts() -> (u64, u64) {
    (
        FP_TRAPS.load(Ordering::Relaxed),
        FP_TRAP_STEPS.load(Ordering::Relaxed),
    )
}

/// `stats` with this process's FP trap counters filled in.
pub fn with_fp_trap_counts(mut stats: JitStats) -> JitStats {
    (stats.fp_traps, stats.fp_trap_steps) = fp_trap_counts();
    stats.fp_trap_deopts = FP_TRAP_DEOPTS.load(Ordering::Relaxed);
    stats
}

/// The SIGFPE/SIGTRAP half of the fault hooks: a host FP exception trap raised under
/// [rox_t1::FP_TRAP_MXCSR] ([rox_t1::T1Config::fp_trap]).
///
/// * SIGFPE with an unmasked SSE exception pending at a recorded trap site (`resume` maps the
///   host PC to the template's flag-exact path and to its exit from the block): continue on
///   the former, or during a trap storm leave through the latter. An unmasked SSE exception
///   is a fault that changes no register, so both see the operands untouched.
/// * SIGFPE at any other instruction (a template that was written for masked exceptions, or
///   host code that was reached with the traps armed): mask the exceptions and single-step
///   it, so it behaves exactly as it does without fp_trap.
/// * SIGTRAP with the trap flag set: that single step finished; arm the traps again.
///
/// Anything else (an integer divide error, a breakpoint) is not ours.
///
/// # Safety
///
/// Called only from the host SIGFPE/SIGTRAP handler with the faulting thread's `ucontext_t`.
unsafe fn fp_trap_hook(
    signo: i32,
    context: *mut std::ffi::c_void,
    resume: impl FnOnce(u64) -> Option<u64>,
    leave: impl FnOnce(u64) -> Option<u64>,
) -> bool {
    if !cfg!(target_arch = "x86_64") || context.is_null() {
        return false;
    }
    let entered = fp_trap_ticks();
    let base = context.cast::<u8>();
    // SAFETY: the kernel's ucontext_t holds the saved general registers at these offsets and
    // the pointer to the saved FXSAVE image after them; it restores all three on return.
    let (rip, eflags, fpregs) = unsafe {
        (
            base.add(UCONTEXT_RIP_OFFSET).cast::<u64>(),
            base.add(UCONTEXT_EFLAGS_OFFSET).cast::<u64>(),
            base.add(UCONTEXT_FPREGS_OFFSET)
                .cast::<*mut u8>()
                .read_unaligned(),
        )
    };
    if fpregs.is_null() {
        return false;
    }
    // SAFETY: as above; MXCSR is a 32-bit field of the FXSAVE image.
    let mxcsr = unsafe { fpregs.add(FPSTATE_MXCSR_OFFSET).cast::<u32>() };
    // SAFETY: as above.
    let (csr, flags) = unsafe { (mxcsr.read_unaligned(), eflags.read_unaligned()) };
    if signo == rox_linux_user::signal::SIGTRAP {
        if flags & EFLAGS_TF == 0 || csr & MXCSR_MASKS != MXCSR_MASKS {
            return false;
        }
        // SAFETY: as above.
        unsafe {
            eflags.write_unaligned(flags & !EFLAGS_TF);
            mxcsr.write_unaligned((csr & !(MXCSR_MASKS | MXCSR_FLAGS)) | rox_t1::FP_TRAP_MXCSR);
        }
        return true;
    }
    let pending = csr & MXCSR_FLAGS & !((csr & MXCSR_MASKS) >> 7);
    if pending == 0 {
        return false;
    }
    // SAFETY: as above.
    let pc = unsafe { rip.read_unaligned() };
    match resume(pc) {
        Some(replay) => {
            FP_TRAPS.fetch_add(1, Ordering::Relaxed);
            // A storm: leave the block instead (the dispatcher then falls back to checked
            // FP), or the chains of a lone thread would keep trapping until they end.
            let path = if fp_trap_account(entered) {
                leave(pc).unwrap_or(replay)
            } else {
                replay
            };
            // SAFETY: as above. The flag-exact path loads its own MXCSR.
            unsafe {
                rip.write_unaligned(path);
                mxcsr.write_unaligned(csr & !MXCSR_FLAGS);
            }
        }
        None => {
            FP_TRAP_STEPS.fetch_add(1, Ordering::Relaxed);
            fp_trap_account(entered);
            // SAFETY: as above.
            unsafe {
                mxcsr.write_unaligned((csr & !MXCSR_FLAGS) | MXCSR_MASKS);
                eflags.write_unaligned(flags | EFLAGS_TF);
            }
        }
    }
    true
}

/// [rox_linux_user::hostproc::FaultHook] for T1: resume a host fault on a guest access in
/// generated code at that access's recovery stub (see [rox_t1::T1::fault_resume]), and a host
/// FP exception trap on the template's flag-exact path ([fp_trap_hook]).
///
/// # Safety
///
/// Called only from the host fault handler with the faulting thread's `ucontext_t`.
unsafe fn t1_fault_hook(signo: i32, context: *mut std::ffi::c_void) -> bool {
    if !cfg!(target_arch = "x86_64") {
        return false;
    }
    if signo == rox_linux_user::signal::SIGFPE || signo == rox_linux_user::signal::SIGTRAP {
        // SAFETY: forwarded; ACTIVE_T1 is read-only here as below.
        return unsafe {
            let t1 = ACTIVE_T1.load(Ordering::Relaxed);
            fp_trap_hook(
                signo,
                context,
                |pc| t1.as_ref().and_then(|t1| t1.fp_trap_resume(pc)),
                |pc| t1.as_ref().and_then(|t1| t1.fp_trap_leave(pc)),
            )
        };
    }
    let t1 = ACTIVE_T1.load(Ordering::Relaxed);
    if t1.is_null() || context.is_null() {
        return false;
    }
    // SAFETY: the kernel's ucontext_t holds the saved general registers at this offset.
    let rip = unsafe { context.cast::<u8>().add(UCONTEXT_RIP_OFFSET).cast::<u64>() };
    // SAFETY: ACTIVE_T1 points at the dispatcher's translator for exactly as long as generated
    // code runs, and a fault in that code interrupts the only thread that could mutate it, so
    // this read-only lookup cannot race with a change.
    let resume = unsafe { (*t1).fault_resume(rip.read_unaligned()) };
    match resume {
        Some(stub) => {
            // SAFETY: as above; the kernel restores RIP from this slot on return.
            unsafe { rip.write_unaligned(stub) };
            true
        }
        None => false,
    }
}

/// What a successful cache load leaves the dispatcher with.
struct LoadedCache {
    /// The code cache: the imported layout, or the default cache on a fallback.
    cache: Cache,
    /// Root handles of the eagerly imported blocks.
    blocks: Vec<TranslatedBlock>,
    /// Images that are not mapped yet, in file order.
    pending: Vec<rox_aot::PendingImage>,
    /// Guest PCs published from cache images at their recorded offsets.
    published: BTreeSet<u64>,
    /// Word/paired filtering of the eager part.
    filtered: rox_aot::FilterReport,
    /// Images imported eagerly.
    eager_images: usize,
}

/// Import a persistent cache file when requested, or create the default code cache.
///
/// A load failure never fails the run: it is reported on stderr and the run translates from
/// scratch, which is the same behaviour as \`ROX_AOT_CACHE\` being unset. Returns the cache, the
/// eagerly imported handles and the images whose mappings do not exist yet.
fn open_code_cache(
    t1: &mut T1,
    persona: Persona,
    guest: rox_aot::GuestIdentity,
    mem: &HostSpace,
    path: Option<&Path>,
    live: &[rox_aot::ImageIdentity],
) -> Result<LoadedCache, String> {
    if let Some(path) = path {
        match rox_aot::load_file(path) {
            Ok(file) => {
                let capacity = usize::try_from(file.cache_capacity)
                    .map_err(|_| format!("cache capacity {} does not fit", file.cache_capacity));
                match capacity.and_then(|capacity| {
                    // The image records the executable view, which is the address generated
                    // code and the dispatch table use. The double mapping places it one
                    // capacity above the writable view, which is what \`Cache::new_at\` takes.
                    let writable_base = file
                        .image
                        .cache_base
                        .checked_sub(file.cache_capacity)
                        .ok_or_else(|| {
                            format!(
                                "cache base {:#x} is below its capacity {:#x}",
                                file.image.cache_base, file.cache_capacity
                            )
                        })?;
                    Cache::new_at(writable_base, capacity)
                        .map_err(|error| format!("map code cache: {error}"))
                }) {
                    Ok(mut cache) => match file.check_compatible(t1, persona, guest, &cache) {
                        Ok(()) => {
                            let plan = match file
                                .plan_load(live, |pc, count| read_guest_words(mem, pc, count))
                            {
                                Ok(plan) => plan,
                                Err(error) => {
                                    warn_aot_load(path, &error);
                                    return default_code_cache().map(default_loaded);
                                }
                            };
                            let mut filtered = rox_aot::FilterReport::default();
                            for image in &plan.images {
                                add_filter(&mut filtered, &image.filter);
                            }
                            add_filter(&mut filtered, &plan.unknown);
                            if filtered.dropped() != 0 {
                                eprintln!(
                                    "rox aot: {}: dropped {} block(s) whose guest code changed ({} changed, {} unreadable, {} unpaired), kept {}",
                                    path.display(),
                                    filtered.dropped(),
                                    filtered.changed,
                                    filtered.unreadable,
                                    filtered.unpaired,
                                    filtered.kept
                                );
                            }
                            for image in &plan.images {
                                if image.deferred {
                                    eprintln!(
                                        "rox aot: image {} at bias {:#x} deferred: {} block(s) wait for its mapping",
                                        image.identity.name, image.identity.bias, image.retained
                                    );
                                }
                            }
                            let mut imported = Vec::new();
                            if plan.has_eager()
                                && let Err(error) = t1
                                    .import_cache(&mut cache, &plan.eager)
                                    .map(|blocks| imported = blocks)
                            {
                                warn_aot_load(path, &error);
                                return default_code_cache().map(default_loaded);
                            }
                            let mut pending = plan.pending;
                            let pending_blocks = plan.deferred_blocks;
                            if let Err(error) =
                                t1.reserve_cached_layout(&mut cache, plan.reserved_end)
                            {
                                warn_aot_load(path, &error);
                                pending.clear();
                            }
                            let blocks = imported;
                            let published: BTreeSet<u64> =
                                blocks.iter().map(|block| block.guest_pc).collect();
                            let eager_images = plan
                                .images
                                .iter()
                                .filter(|image| !image.deferred && image.retained != 0)
                                .count();
                            if blocks.is_empty() && pending.is_empty() {
                                warn_aot_load(path, &"every block was invalidated");
                                return default_code_cache().map(default_loaded);
                            }
                            eprintln!(
                                "rox aot: loaded {} blocks from {} (base {:#x}, bias {:#x}, {} image(s): {} eager, {} deferred with {} block(s))",
                                blocks.len(),
                                path.display(),
                                cache.rx_addr(),
                                guest.bias,
                                plan.images.len(),
                                eager_images,
                                pending.len(),
                                pending_blocks
                            );
                            return Ok(LoadedCache {
                                cache,
                                blocks,
                                pending,
                                published,
                                filtered,
                                eager_images,
                            });
                        }
                        Err(error) => warn_aot_load(path, &error),
                    },
                    Err(error) => warn_aot_load(path, &error),
                }
            }
            Err(error) => warn_aot_load(path, &error),
        }
    }
    default_code_cache().map(default_loaded)
}

/// The fallback: a fresh default cache and nothing imported.
fn default_loaded(cache: Cache) -> LoadedCache {
    LoadedCache {
        cache,
        blocks: Vec::new(),
        pending: Vec::new(),
        published: BTreeSet::new(),
        filtered: rox_aot::FilterReport::default(),
        eager_images: 0,
    }
}

/// Accumulate one filter report into another.
fn add_filter(total: &mut rox_aot::FilterReport, report: &rox_aot::FilterReport) {
    total.kept += report.kept;
    total.changed += report.changed;
    total.unreadable += report.unreadable;
    total.unpaired += report.unpaired;
    total.dispatch_dropped += report.dispatch_dropped;
}

/// Read `count` guest words at `pc`, for the cache's guest-word check.
fn read_guest_words(mem: &HostSpace, pc: u64, count: u32) -> Option<Vec<u32>> {
    let mut bytes = vec![0u8; count as usize * 4];
    mem.read(pc, &mut bytes).ok()?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect(),
    )
}

/// Whether `ROX_PIE_BASE`, when set, names the bias the loader actually used.
///
/// rox's user-mode loader maps every `ET_DYN` main image at [`rox_linux_user::loader::DYN_BASE`]
/// and every `ET_EXEC` at zero, so the bias is deterministic and this is normally a no-op. It
/// exists for two reasons: an explicit `ROX_PIE_BASE` documents which base a cache was trained
/// for, and a loader that honours a different base (future ASLR, an explicit mapping) makes this
/// answer `false` so the persistent cache is ignored instead of executed against wrong addresses.
fn pie_base_matches(bias: u64) -> bool {
    let Some(raw) = std::env::var_os("ROX_PIE_BASE").filter(|value| !value.is_empty()) else {
        return true;
    };
    let text = raw.to_string_lossy();
    let parsed = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .map_or_else(|| text.parse::<u64>(), |hex| u64::from_str_radix(hex, 16));
    match parsed {
        Ok(base) if base == bias => true,
        Ok(base) => {
            eprintln!(
                "rox: ROX_PIE_BASE={base:#x} but the loader mapped the main image at {bias:#x}; not using a persistent cache trained for another bias"
            );
            false
        }
        Err(_) => {
            eprintln!("rox: ROX_PIE_BASE={text:?} is not a valid address; ignoring it");
            true
        }
    }
}

/// Report a cache load failure and continue with translation.
fn warn_aot_load(path: &Path, error: &dyn std::fmt::Display) {
    eprintln!(
        "rox aot: {}: {error}; falling back to T1 translation",
        path.display()
    );
}

/// Default size of one code-cache view: 512 MiB, so the two views fill [2 GiB, 3 GiB).
///
/// The range is only reserved: the memfd behind it is sparse and the mappings are
/// `MAP_NORESERVE`, so a program pays for the pages it translates into and nothing more.
/// When the cache fills up anyway the dispatcher flushes it ([T1Jit::flush_code_cache]).
pub const DEFAULT_CODE_CACHE_SIZE: usize = 512 << 20;

/// Smallest accepted `ROX_CODE_CACHE_SIZE`.
const MIN_CODE_CACHE_SIZE: usize = 64 << 10;

/// Largest accepted `ROX_CODE_CACHE_SIZE`: both views must end below 4 GiB, since generated
/// code and the dispatch tables store code addresses as u32.
const MAX_CODE_CACHE_SIZE: usize = 1 << 30;

/// The code-cache view size: `ROX_CODE_CACHE_SIZE` (bytes, or with a `k`/`m`/`g` suffix),
/// clamped to [64 KiB, 1 GiB], else [DEFAULT_CODE_CACHE_SIZE].
///
/// A tiny cache is a test knob: it forces flushes in small programs.
pub fn code_cache_size() -> usize {
    let Some(raw) = std::env::var_os("ROX_CODE_CACHE_SIZE") else {
        return DEFAULT_CODE_CACHE_SIZE;
    };
    match parse_size(&raw.to_string_lossy()) {
        Some(size) => size.clamp(MIN_CODE_CACHE_SIZE, MAX_CODE_CACHE_SIZE),
        None => {
            eprintln!(
                "rox: ROX_CODE_CACHE_SIZE={raw:?} is not a size; using {} MiB",
                DEFAULT_CODE_CACHE_SIZE >> 20
            );
            DEFAULT_CODE_CACHE_SIZE
        }
    }
}

/// Parse `123`, `64k`, `16M` or `1g` (binary multiples).
fn parse_size(text: &str) -> Option<usize> {
    let text = text.trim();
    let (digits, shift) = match text.as_bytes().last()? {
        b'k' | b'K' => (&text[..text.len() - 1], 10),
        b'm' | b'M' => (&text[..text.len() - 1], 20),
        b'g' | b'G' => (&text[..text.len() - 1], 30),
        _ => (text, 0),
    };
    digits.parse::<usize>().ok()?.checked_mul(1 << shift)
}

/// The default code cache at the architectural base, with the historical fallback base.
fn default_code_cache() -> Result<Cache, String> {
    let size = code_cache_size();
    Cache::new(size)
        .or_else(|_| Cache::new_at(3 << 30, size.min(512 << 20)))
        .map_err(|e| format!("code cache: {e}"))
}

/// Train a persistent cache: run `path` under T1 and write every translated block to `out`.
///
/// This is the `rox aot` driver. It never loads `ROX_AOT_CACHE`, so the file it writes is
/// always a fresh product of this guest and this T1 configuration. Guest output and exit status
/// are unchanged; the cache path is reported on stderr.
pub fn run_aot(
    path: &str,
    argv: &[String],
    env: &[String],
    out: PathBuf,
) -> Result<(i32, JitStats), String> {
    let persona = PersonaChoice::resolve(None)?.persona();
    run_aot_with_persona(path, argv, env, out, persona)
}

/// Like run_aot with an explicit CPU persona.
///
/// The cache identity and the generated blocks therefore describe the same persona the later
/// run will select; a cache trained for another persona is rejected by the normal compatibility
/// check instead of executing blocks that assumed a different feature set.
pub fn run_aot_with_persona(
    path: &str,
    argv: &[String],
    env: &[String],
    out: PathBuf,
    persona: Persona,
) -> Result<(i32, JitStats), String> {
    run_jit_with_persona(
        path,
        argv,
        env,
        AotOptions {
            load: None,
            dump: Some(out),
        },
        persona,
    )
}

/// One compiled guest region and the metadata its dispatcher needs.
///
/// The CompiledFunction itself is not retained: CompiledRunner::new copies the code into
/// executable memory, and only the exit records and the dynamic-exit source PCs are needed at
/// run time. There is no invalidation: the fixture set does not modify its code, so a region
/// stays valid for the life of the run. Self-modifying-code invalidation (guest IC IVAU/ISB and
/// kernel-mediated writes) is future work.
struct CompiledRegion {
    runner: CompiledRunner,
    /// [rox_t2::backend::Exit::region] tag this region's exit encodings carry.
    id: u32,
    exits: Vec<CompiledExit>,
    /// Guest PC of the terminator for exits that have no target at all, keyed by IR block.
    ///
    /// The only such exit is `BLR x30`: the link write overwrites the architectural target, so
    /// the exit cannot compute it. The dispatcher re-executes that single instruction under T0
    /// from this PC after the region has materialised its state, which reproduces the same link
    /// value and jump. Every other BR/BLR/RET exit reports [ExitReason::Indirect] and already
    /// wrote its computed target to "state.pc".
    no_pc_source: HashMap<u32, u64>,
    /// Number of guest instructions in the region, used for the instruction budget.
    instruction_count: u64,
}

impl CompiledRegion {
    /// Wraps a compiled function and derives the dynamic-exit source PCs from the lifted region.
    fn new(
        lifted: &LiftedRegion,
        compiled: CompiledFunction,
        id: u32,
    ) -> Result<Self, BackendError> {
        let runner = CompiledRunner::new(&compiled)?;
        let mut no_pc_source = HashMap::new();
        for exit in &lifted.exits {
            if exit.block.is_some() || exit.pc.is_some() || exit.target_reg.is_some() {
                continue;
            }
            if !matches!(exit.kind, ExitKind::Indirect | ExitKind::Return) {
                continue;
            }
            if let Some(block) = lifted.blocks.iter().find(|block| block.block == exit.from) {
                let last = block.instruction_count.saturating_sub(1) as u64;
                no_pc_source.insert(exit.from.raw(), block.pc.wrapping_add(last * 4));
            }
        }
        // A helper that traps leaves through its block's unbound exit; the instruction to finish
        // in T0 is the helper's own.
        for &(block, pc) in &lifted.helper_traps {
            no_pc_source.insert(block.raw(), pc);
        }
        let instruction_count = lifted
            .blocks
            .iter()
            .map(|block| block.instruction_count as u64)
            .sum();
        Ok(CompiledRegion {
            runner,
            id,
            exits: compiled.exits,
            no_pc_source,
            instruction_count,
        })
    }

    /// The executable address of the region's body entry, as published in the dispatch table.
    fn entry_address(&self) -> u64 {
        self.runner.chain_entry_address() as u64
    }

    /// Runs the region with a null guest base.
    ///
    /// The T2 backend addresses guest memory as guest_base + guest_address. HostSpace maps
    /// guest pages at their guest addresses, so the identity base is zero; a slice cannot cover
    /// the sparse guest address space, and fabricating a non-zero base would break every guest
    /// address. A guest access to an unmapped page is a host fault, exactly as documented for the
    /// backend's lack of recovery maps.
    fn run(&self, state: &mut CpuState) -> Result<Exit, u64> {
        // SAFETY: HostSpace is the process-wide identity mapping and is owned by this run, so
        // "state" is a valid CpuState and guest address A is host address A. The compiled code
        // obeys the backend ABI, touches guest memory only through the null base, and is not
        // called concurrently on this state.
        match unsafe {
            self.runner
                .run_raw_guarded(state as *mut CpuState, std::ptr::null_mut())
        } {
            rox_t2::backend::GuardedExit::Exit(exit) => Ok(exit),
            rox_t2::backend::GuardedExit::DataAbort(_) => Err(state.pc),
        }
    }

    /// Turns a backend exit into an action the dispatcher can perform after the borrow ends.
    fn classify(&self, exit: Exit) -> Result<T2Exit, String> {
        if exit.region != self.id {
            return Err(format!(
                "T2 exit region {} does not match compiled region {}",
                exit.region, self.id
            ));
        }
        let site = self.exits.get(exit.site as usize).ok_or_else(|| {
            format!(
                "T2 exit site {} is outside the {} compiled exits",
                exit.site,
                self.exits.len()
            )
        })?;
        match exit.reason {
            ExitReason::Dispatch => {
                if site.pc.is_some() {
                    // The generated code already wrote the bound PC to state.pc.
                    Ok(T2Exit::Continue)
                } else if let Some(source_pc) = self.no_pc_source.get(&site.block.raw()) {
                    Ok(T2Exit::FallbackPc(*source_pc))
                } else {
                    Err(format!(
                        "T2 dispatch exit at site {} (block {}) has no bound pc and no known dynamic-branch source",
                        exit.site, site.block
                    ))
                }
            }
            ExitReason::Indirect => {
                // The generated code computed the target from the guest state and wrote it to
                // state.pc, so the dispatcher continues there with no T0 step. The site record
                // names the register it came from; a site without one would leave state.pc
                // stale, so it is a backend contract violation rather than a fallback.
                match site.target_reg {
                    Some(_) => Ok(T2Exit::Indirect),
                    None => Err(format!(
                        "T2 indirect exit at site {} (block {}) names no target register",
                        exit.site, site.block
                    )),
                }
            }
            ExitReason::Syscall => site.pc.map(T2Exit::Syscall).ok_or_else(|| {
                format!(
                    "T2 syscall exit at site {} has no bound resume pc",
                    exit.site
                )
            }),
            ExitReason::Halt => Ok(T2Exit::Halt),
        }
    }
}

/// What the dispatcher does after one compiled region returns.
enum T2Exit {
    /// state.pc is already the next guest PC (a statically bound exit); run the dispatcher loop
    /// again.
    Continue,
    /// A BR/BLR/RET exit whose target the generated code computed into state.pc. The loop
    /// continues at that PC, lifting and compiling a new region there if it is not cached yet;
    /// no T0 step is needed for the branch.
    Indirect,
    /// Finish a dynamic branch or return by executing its terminator in T0 at this PC.
    FallbackPc(u64),
    /// Dispatch a syscall and resume at this PC.
    Syscall(u64),
    /// The guest halted; exit 0.
    Halt,
}

/// The T2 region cache and its chaining table.
///
/// Every process owns one: a fork child drops the inherited regions (its executable memory is a
/// private copy after the host fork, but the parent's region ids and chained patches describe
/// code the child must not reuse) and an exec replaces them with a fresh cache.
/// A multiplicative hasher for the dispatcher's integer keys (guest PCs and region tags).
///
/// The keys are trusted (the emulator produces them), so SipHash's flooding resistance buys
/// nothing while its cost dominated the T2 dispatch loop. One multiply by the golden-ratio
/// constant, folded so the high (well-mixed) bits reach the low bits hashbrown indexes with.
#[derive(Default, Clone, Copy)]
struct PcHasher(u64);

impl std::hash::Hasher for PcHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        let mixed = (self.0 ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = mixed ^ (mixed >> 29);
    }
}

type PcBuildHasher = std::hash::BuildHasherDefault<PcHasher>;

struct T2Jit {
    /// Whether chaining was requested for this run.
    chain_enabled: bool,
    /// Persona used for lifting/fallback and for an execve reload.
    persona: Persona,
    /// Entry-PC dispatch table embedded in every compiled region's indirect exits.
    dispatch: Option<DispatchTable>,
    /// Compiled regions keyed by entry PC.
    regions: HashMap<u64, CompiledRegion, PcBuildHasher>,
    /// Region tag -> entry PC, for classifying a chained exit at the region that returned.
    region_ids: HashMap<u32, u64, PcBuildHasher>,
    /// Next region tag.
    next_region_id: u32,
    /// Entry PCs the backend refused, remembered so T0 executes them directly.
    backend_refused: HashSet<u64, PcBuildHasher>,
    /// Entry PCs the lifter refused.
    lift_refused: HashSet<u64, PcBuildHasher>,
    /// Whether the multi-block region cache was replaced by one-block regions after a second
    /// thread appeared.
    single_block_regions: bool,
    /// The one-block regions were selected only because a timer is armed (see
    /// [timers_armed]), so they can be dropped again once it is disarmed.
    single_for_timer: bool,
    /// Consecutive dispatcher iterations with one-block regions selected for a timer that is
    /// no longer armed (see [TIMER_DISARM_HYSTERESIS]).
    idle_preempt: u32,
    /// Whether the backend re-verifies each lifted region (`ROX_T2_VERIFY=1`).
    reverify: bool,
}

impl T2Jit {
    /// A cache bound to a newly allocated dispatch table (or none when chaining is off).
    fn new(chain_enabled: bool, persona: Persona) -> T2Jit {
        T2Jit {
            chain_enabled,
            persona,
            dispatch: chain_enabled.then(DispatchTable::new),
            regions: HashMap::default(),
            region_ids: HashMap::default(),
            next_region_id: 1,
            backend_refused: HashSet::default(),
            lift_refused: HashSet::default(),
            single_block_regions: false,
            single_for_timer: false,
            idle_preempt: 0,
            reverify: std::env::var_os("ROX_T2_VERIFY").is_some_and(|value| value != "0"),
        }
    }
}

impl JitResetter for T2Jit {
    fn reset_for_process(&mut self) -> Result<(), String> {
        // Removing the old bodies before replacing the table is what keeps a stale probe from
        // jumping into freed executable memory.
        self.regions.clear();
        self.region_ids.clear();
        self.dispatch = self.chain_enabled.then(DispatchTable::new);
        self.next_region_id = 1;
        self.backend_refused.clear();
        self.lift_refused.clear();
        self.single_block_regions = false;
        self.single_for_timer = false;
        self.idle_preempt = 0;
        Ok(())
    }

    fn persona(&self) -> Persona {
        self.persona
    }
}

/// Run a static or dynamic ELF through T2 with conservative T0 fallback.
///
/// Regions are lifted with RegionConfig::default (at most 16 blocks), compiled with
/// BackendConfig::from_lifted_region, and cached by entry PC. Unsupported lifts and backend
/// refusals fall back to one T0 instruction; a refused entry PC is remembered so the backend is
/// never retried for it. Syscalls and halts are handled through the same dispatcher as the T0
/// and T1 paths. Returns the guest exit code and the T2 counters.
///
/// # Indirect branches and chaining
///
/// A BR/BLR/RET ends its region, but the exit reports the architectural register that holds the
/// target and the generated code writes it to "state.pc" ([ExitReason::Indirect]). Each region
/// is compiled with a [DispatchTable] base and a unique [rox_t2::backend::Exit::region] tag, and
/// published (entry PC -> body entry) after it is compiled. At an indirect exit the generated
/// code probes that table and, on a full-PC tag hit, jumps straight into the target region's
/// body: no Rust HashMap lookup, no call, no new dispatcher round trip. A miss returns the
/// computed target, the loop lifts and compiles it on first visit, and the retry hits. This is
/// why several regions can execute inside one [CompiledRegion::run]; the exit encoding's region
/// tag names the one that actually returned, and its site indexes that region's exit table.
///
/// `ROX_T2_CHAIN=0` is the kill switch: no table is configured, generated code keeps the plain
/// computed-target exit, and every indirect exit is reported as a chain miss. Only `BLR x30`
/// (whose link write destroys the target) and a target that T2 cannot lift fall back to T0, and
/// the latter falls back for the *target's* instruction, not for the branch. The instruction
/// budget is charged per dispatcher-entered region, so a chained sequence undercounts it (a
/// documented gap; the budget still bounds the dispatcher loop).
///
/// # Cache and fallback policy
///
/// The cache is keyed by entry PC only and is never invalidated. The fixture set does not write
/// to its own code, so self-modifying code (and the IC IVAU/ISB-driven invalidation it needs)
/// is documented future work. The dispatch table inherits that limitation: an entry is a raw
/// host body address, so a cache reset/rebind must clear the table in place (or compile
/// everything against the new table) *before* retiring executable memory, or a probe can jump
/// into freed code. A LiftError::Unsupported or LiftError::Decode is cached by entry PC as well:
/// the refused instruction itself is executed by T0, and the next PC is tried as a new region
/// entry. BackendError::Unsupported never reaches generated code, because the backend rejects it
/// before emission; the entry PC is remembered and T0 executes that instruction. Any other
/// backend error is reported, since it would mean a malformed or unverifiable region rather than
/// a missing feature.
pub fn run_t2(path: &str, argv: &[String], env: &[String]) -> Result<(i32, T2Stats), String> {
    let persona = PersonaChoice::resolve(None)?.persona();
    run_t2_with_persona(path, argv, env, persona)
}

/// Like run_t2 with an explicit CPU persona.
///
/// The loader projection, the region lifter and the T0 fallback all use this persona, as does
/// an execve that reloads the image.
pub fn run_t2_with_persona(
    path: &str,
    argv: &[String],
    env: &[String],
    persona: Persona,
) -> Result<(i32, T2Stats), String> {
    let program = load_host_program(path, argv, env, persona, images::Hashing::Off)?;
    let mut state = program.state;
    let mut mem = program.mem;
    let mut syscalls = syscalls_for(program.sysroot, path);
    syscalls.process.sysroot_strict = std::env::var_os("ROX_SYSROOT").is_some();
    // /proc/cpuinfo follows the same HWCAP projection as AT_HWCAP2 on the T0/T1 paths.
    let (hwcap, hwcap2) = rox_linux_user::hwcap(&persona);
    syscalls.process.hwcap = hwcap;
    syscalls.process.hwcap2 = hwcap2;
    // Keep the prctl surface in step with the auxv projection, as on the T0 and T1 paths.
    if persona.sve {
        syscalls.process.enable_sve();
        syscalls.process.adopt_sve_vl(state.vl_bits());
    }
    let mut threading = Threading::install(&mut syscalls, state);
    let mut bridge = ProcessBridge::new_root();
    bridge.adopt_host_terminal(&mut syscalls);

    // Chaining is on unless ROX_T2_CHAIN=0. The table is allocated once, before any region is
    // compiled, because its base is embedded in every region's indirect exits; it is never moved
    // or dropped while compiled code can reach it.
    let chain_enabled = std::env::var("ROX_T2_CHAIN")
        .map(|value| value != "0")
        .unwrap_or(true);
    let mut jit = T2Jit::new(chain_enabled, persona);
    // One guard over the process address space, outliving every compiled region. It is only
    // consulted by generated probe stubs; the interpreter/T0 paths keep using `mem` directly.
    let guard = rox_t2::MemoryGuard::new(&mut mem);
    let mut stats = T2Stats::default();
    let mut used: u64 = 0;
    let budget = step_budget();
    while used < budget {
        // A region may contain a guest loop, and generated code that spins inside one region
        // never returns to the dispatcher. Threads are the documented trigger; a guest that
        // forked also has to be able to observe child state changes, so the first fork in this
        // process drops the multi-block cache too.
        let structural = syscalls.process.threads.len() > 1 || bridge.forks() > 0;
        let timer = timers_armed(&syscalls);
        if jit.single_block_regions && jit.single_for_timer && !structural {
            if timer {
                jit.idle_preempt = 0;
            } else {
                jit.idle_preempt += 1;
                if jit.idle_preempt >= TIMER_DISARM_HYSTERESIS {
                    // Back to multi-block regions: drop the one-block bodies like the switch
                    // below drops the multi-block ones.
                    jit.single_block_regions = false;
                    jit.single_for_timer = false;
                    jit.idle_preempt = 0;
                    jit.regions.clear();
                    jit.region_ids.clear();
                    jit.dispatch = chain_enabled.then(DispatchTable::new);
                    jit.next_region_id = 1;
                }
            }
        }
        if jit.single_block_regions && structural {
            jit.single_for_timer = false;
        }
        if !jit.single_block_regions && (structural || timer) {
            jit.single_block_regions = true;
            jit.single_for_timer = !structural;
            jit.idle_preempt = 0;
            jit.regions.clear();
            jit.region_ids.clear();
            // The old table pointed at the dropped bodies; remove it before anything can probe it.
            jit.dispatch = chain_enabled.then(DispatchTable::new);
            jit.next_region_id = 1;
        }
        // A safe point between compiled regions. T2 regions are serialized across threads: the
        // generated body only reads and writes the `CpuState` it is handed, so the shared region
        // cache is safe with one thread running at a time.
        if let Step::Exit(code) = threading.tick(
            &mut mem,
            &mut syscalls,
            &mut state,
            T2_QUANTUM_REGIONS,
            &mut bridge,
        )? {
            finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
            return Ok((code, stats));
        }
        let pc = state.pc;

        if let Some(region) = jit.regions.get(&pc) {
            stats.runs += 1;
            used = used.saturating_add(region.instruction_count.max(1));
            let exit = match region.run(&mut state) {
                Ok(exit) => exit,
                Err(_fault_pc) => {
                    // The probe materialised the pre-fault state and wrote the faulting PC;
                    // execute that one instruction in T0 so the architectural abort/signal path
                    // runs instead of a host SIGSEGV.
                    stats.t0_steps += 1;
                    used = used.saturating_add(1);
                    if let Step::Exit(code) = fallback_step(
                        &mut state,
                        &mut mem,
                        &mut syscalls,
                        &mut threading,
                        &mut bridge,
                        &mut jit,
                        persona,
                        None,
                    )? {
                        return Ok((code, stats));
                    }
                    continue;
                }
            };
            // The exit encoding names the region that actually returned: a chain may have entered
            // several other region bodies before the one that finally exited, and each has its
            // own exit table.
            let exit_pc = *jit.region_ids.get(&exit.region).ok_or_else(|| {
                format!(
                    "T2 exit from unknown region {} at pc {:#x}",
                    exit.region, state.pc
                )
            })?;
            let exit_region = jit.regions.get(&exit_pc).ok_or_else(|| {
                format!(
                    "T2 exit from region {} whose entry pc {exit_pc:#x} is not cached",
                    exit.region
                )
            })?;
            match exit_region.classify(exit)? {
                // The branch is part of the region's own instruction count, so a computed-target
                // exit costs no budget of its own: only the region it jumps to does.
                T2Exit::Continue => {
                    // A direct exit returns here only when its chain probe missed. If the target
                    // is cached but lost its slot to a colliding PC, republish it so the next
                    // visit chains again.
                    if !jit.single_block_regions
                        && let Some(table) = jit.dispatch.as_mut()
                        && table.entry(state.pc).is_none()
                        && let Some(target) = jit.regions.get(&state.pc)
                    {
                        table.publish(state.pc, target.entry_address());
                    }
                }
                T2Exit::Indirect => {
                    stats.chain_misses += 1;
                    // The target may be cached yet have lost its slot to a colliding PC. The
                    // probe miss is the only signal we get, so republish the cached body now; the
                    // next visit to this branch then hits instead of missing forever.
                    if let Some(target) = jit.regions.get(&state.pc)
                        && let Some(table) = jit.dispatch.as_mut()
                    {
                        table.publish(state.pc, target.entry_address());
                    }
                }
                T2Exit::Halt => {
                    finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                    return Ok((0, stats));
                }
                T2Exit::Syscall(resume_pc) => {
                    if let Step::Exit(code) = dispatch_syscall(
                        &mut state,
                        &mut mem,
                        &mut syscalls,
                        &mut threading,
                        &mut bridge,
                        &mut jit,
                        resume_pc,
                        None,
                    )? {
                        finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                        return Ok((code, stats));
                    }
                }
                T2Exit::FallbackPc(source_pc) => {
                    state.pc = source_pc;
                    stats.no_pc_exits += 1;
                    stats.t0_steps += 1;
                    used = used.saturating_add(1);
                    if let Step::Exit(code) = fallback_step(
                        &mut state,
                        &mut mem,
                        &mut syscalls,
                        &mut threading,
                        &mut bridge,
                        &mut jit,
                        persona,
                        None,
                    )? {
                        finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                        return Ok((code, stats));
                    }
                }
            }
            continue;
        }

        if jit.backend_refused.contains(&pc) || jit.lift_refused.contains(&pc) {
            stats.t0_steps += 1;
            used = used.saturating_add(1);
            if let Step::Exit(code) = fallback_step(
                &mut state,
                &mut mem,
                &mut syscalls,
                &mut threading,
                &mut bridge,
                &mut jit,
                persona,
                None,
            )? {
                finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                return Ok((code, stats));
            }
            continue;
        }

        // A region on a writable page may be rewritten by the guest. Refuse to compile it so
        // the T0 step sees the new bytes after a store/flush; T0 itself has no code cache.
        if mem.page_perms(pc).is_some_and(|perms| perms.can_write()) {
            stats.t0_steps += 1;
            used = used.saturating_add(1);
            if let Step::Exit(code) = fallback_step(
                &mut state,
                &mut mem,
                &mut syscalls,
                &mut threading,
                &mut bridge,
                &mut jit,
                persona,
                None,
            )? {
                finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                return Ok((code, stats));
            }
            continue;
        }

        let region_config = if jit.single_block_regions {
            RegionConfig::single_block()
        } else {
            RegionConfig {
                max_blocks: 16,
                ..RegionConfig::default()
            }
        };
        let lifted = match lift_region(&mem, pc, persona, region_config) {
            Ok(region) => region,
            Err(error) => {
                match &error {
                    LiftError::Unsupported {
                        pc: bad_pc,
                        word,
                        detail,
                    } => {
                        stats.lift_refused += 1;
                        *stats.lift_fallbacks.entry((*bad_pc, *word)).or_default() += 1;
                        *stats.lift_reasons.entry(*detail).or_default() += 1;
                        jit.lift_refused.insert(pc);
                    }
                    LiftError::Decode { pc: bad_pc, word } => {
                        stats.lift_refused += 1;
                        *stats.lift_fallbacks.entry((*bad_pc, *word)).or_default() += 1;
                        *stats.lift_reasons.entry("undefined").or_default() += 1;
                        jit.lift_refused.insert(pc);
                    }
                    LiftError::Fetch { .. } => {
                        stats.lift_refused += 1;
                        *stats.lift_reasons.entry("fetch").or_default() += 1;
                        jit.lift_refused.insert(pc);
                    }
                    LiftError::IrBuild { .. } | LiftError::Verify { .. } => {
                        return Err(format!("T2 lift at {pc:#x}: {error}"));
                    }
                }
                stats.t0_steps += 1;
                used = used.saturating_add(1);
                if let Step::Exit(code) = fallback_step(
                    &mut state,
                    &mut mem,
                    &mut syscalls,
                    &mut threading,
                    &mut bridge,
                    &mut jit,
                    persona,
                    None,
                )? {
                    finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                    return Ok((code, stats));
                }
                continue;
            }
        };

        stats.regs_lifted += 1;
        // A one-block region whose own branch targets an earlier block (a self-loop, in
        // practice) loops inside generated code and never returns to the dispatcher. Execute
        // that block under T0 instead: T0 steps one instruction at a time, so the dispatcher's
        // quantum can still switch threads. This is the only way to preempt a spin loop without
        // injecting a yield check into every back edge of the backend.
        if jit.single_block_regions && region_has_back_edge(&lifted) {
            jit.backend_refused.insert(pc);
            stats.refused += 1;
            *stats
                .backend_reasons
                .entry("region-loop".to_string())
                .or_default() += 1;
            stats.t0_steps += 1;
            used = used.saturating_add(1);
            if let Step::Exit(code) = fallback_step(
                &mut state,
                &mut mem,
                &mut syscalls,
                &mut threading,
                &mut bridge,
                &mut jit,
                persona,
                None,
            )? {
                finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                return Ok((code, stats));
            }
            continue;
        }
        // Reserve this region's exit tag before compiling: every exit encoding embeds it. Zero is
        // reserved for an untagged single-region compile, so the id space is 1..=u32::MAX.
        if jit.next_region_id == 0 {
            return Err("T2 region-id space exhausted".to_string());
        }
        let region_id = jit.next_region_id;
        jit.next_region_id = jit.next_region_id.wrapping_add(1);
        let mut backend_config =
            BackendConfig::from_lifted_region(&lifted).with_memory_guard(&guard);
        backend_config.set_region_id(region_id);
        // CompiledRegion::run always passes a null guest base (HostSpace is an identity map).
        backend_config.set_identity_base(true);
        // Without SVE or SME nothing can read or write bits 128+ of a Z register.
        backend_config.set_zero_z_upper(persona.sve || persona.sme);
        if let Some(table) = jit.dispatch.as_ref() {
            backend_config.set_chain_table(table);
            // Direct exits chain only while one thread runs: a chain of direct exits can loop
            // without passing a dispatcher safe point, which threaded runs need for preemption.
            backend_config.set_chain_direct(!jit.single_block_regions);
        }
        // lift_region verified the function and nothing has changed it since; ROX_T2_VERIFY=1
        // re-verifies anyway (a debugging aid).
        let compiled = if jit.reverify {
            compile_function(&lifted.function, &backend_config)
        } else {
            compile_verified_function(&lifted.function, &backend_config)
        };
        match compiled {
            Ok(compiled) => {
                let region = CompiledRegion::new(&lifted, compiled, region_id)
                    .map_err(|e| format!("T2 executable memory at {pc:#x}: {e}"))?;
                let entry = region.entry_address();
                stats.regs_compiled += 1;
                jit.regions.insert(pc, region);
                jit.region_ids.insert(region_id, pc);
                // Publish only after the body is in executable memory and in the cache, so a
                // probe can never jump to a region the dispatcher cannot classify.
                if let Some(table) = jit.dispatch.as_mut() {
                    table.publish(pc, entry);
                }
            }
            Err(BackendError::Unsupported(what)) => {
                jit.backend_refused.insert(pc);
                stats.refused += 1;
                *stats.backend_fallbacks.entry(pc).or_default() += 1;
                *stats.backend_reasons.entry(what).or_default() += 1;
                stats.t0_steps += 1;
                used = used.saturating_add(1);
                if let Step::Exit(code) = fallback_step(
                    &mut state,
                    &mut mem,
                    &mut syscalls,
                    &mut threading,
                    &mut bridge,
                    &mut jit,
                    persona,
                    None,
                )? {
                    finish_t2_stats(&mut stats, jit.dispatch.as_ref(), &threading, &bridge);
                    return Ok((code, stats));
                }
            }
            Err(error) => return Err(format!("T2 compile at {pc:#x}: {error}")),
        }
    }
    Err(format!(
        "T2 instruction budget of {budget} exhausted at pc {:#x}",
        state.pc
    ))
}

/// Folds the generated probe counters into the dispatcher's stats.
///
/// `chain_hits` lives in the dispatch table and is written by generated code; every indirect
/// exit that returned to the dispatcher counted as a chain miss. `indirect_exits` is the total,
/// so `chain_hits + chain_misses` always holds.
/// Whether a region's control flow contains an edge back to or before its source block.
///
/// Such an edge is a loop the backend keeps inside one compiled body. For a threaded run that
/// body could spin without returning to the dispatcher, so the caller keeps it in T0 instead.
fn region_has_back_edge(region: &LiftedRegion) -> bool {
    region.blocks.iter().any(|block| {
        region.function.successors(block.block).iter().any(|succ| {
            region
                .blocks
                .iter()
                .any(|candidate| candidate.block == *succ && candidate.pc <= block.pc)
        })
    })
}

fn finish_t2_stats(
    stats: &mut T2Stats,
    dispatch: Option<&DispatchTable>,
    threading: &Threading,
    bridge: &ProcessBridge,
) {
    stats.chain_hits = dispatch.map(DispatchTable::hits).unwrap_or(0);
    stats.indirect_exits = stats.chain_hits.saturating_add(stats.chain_misses);
    stats.threads = threading.spawned();
    stats.thread_switches = threading.switches();
    stats.forks = bridge.forks();
    stats.execs = bridge.execs();
}

/// The dispatcher visit on which an entry PC is translated; earlier visits run in T0.
///
/// Most blocks of a program's startup (dynamic loader, libc and C++ runtime initialisation)
/// execute only a few times, and translating one costs far more than interpreting it (about
/// 8 us against well under 1 us for a short block). `ROX_T1_COLD=N` overrides the visit
/// count; 1 translates every block on its first visit, as a training run (`ROX_AOT_DUMP`)
/// always does.
const T1_COLD_VISITS: u32 = 4;

/// Block entries the start-up profile counts before the register homes are chosen.
///
/// A few milliseconds of execution: long enough for the program's steady-state loops to
/// dominate the counts, short enough that the retranslation is paid early.
const ENTRY_PROFILE_BUDGET: u64 = 2_000_000;

/// Window length of the tier-up profile: enough for loop heads to stand out (a head needs
/// 1000 entries), short so a program without hot loops pays for few counters.
const TIER_PROFILE_BUDGET: u64 = 1_000_000;

/// A profiled block entered at least once per this many profiled entries is retranslated
/// without its (patched-out) counter when the map stays.
const PROFILE_HOT_DIVISOR: u64 = 2_000;

/// The share of the weighted register traffic, in percent, an unhomed register must carry
/// to take a home.
const REMAP_MIN_CANDIDATE_PERCENT: u64 = 8;

/// The largest share, in percent, a homed register may carry and still give its home up.
///
/// A home that is merely lukewarm is not idle: the loop-register and value-cache passes
/// borrow the host registers of homes a block does not touch, so a map that homes many
/// moderately warm registers (callee-saved spills, say) measured slower than the default.
/// Only a home that is essentially unused is traded, and only for a register that is hot
/// across the whole profile.
const REMAP_MAX_VICTIM_PERCENT: u64 = 1;

/// The register map the profile weights call for, when it differs from `current`.
///
/// Each unhomed general register carrying at least [REMAP_MIN_CANDIDATE_PERCENT] of the
/// weighted traffic takes the host register of the coldest home carrying at most
/// [REMAP_MAX_VICTIM_PERCENT], hottest candidate first. The frame pointer and the link
/// register keep their memory homes (the call templates own x30), and SP keeps its home.
fn choose_register_map(
    weights: &[u64; 32],
    current: rox_t1::RegisterMap,
) -> Option<rox_t1::RegisterMap> {
    let total: u64 = weights[..31].iter().sum();
    if total == 0 {
        return None;
    }
    let share = |reg: u8| weights[reg as usize].saturating_mul(100) / total;
    let mut homes: Vec<(u8, rox_asm::Reg)> = current.mapped().collect();
    let mut candidates: Vec<u8> = (0..29)
        .filter(|&reg| current.home(reg).is_none() && share(reg) >= REMAP_MIN_CANDIDATE_PERCENT)
        .collect();
    candidates.sort_by(|&a, &b| {
        weights[b as usize]
            .cmp(&weights[a as usize])
            .then(a.cmp(&b))
    });
    let mut changed = false;
    for candidate in candidates {
        let victim = homes
            .iter()
            .enumerate()
            .filter(|(_, (guest, _))| share(*guest) <= REMAP_MAX_VICTIM_PERCENT)
            .min_by(|(_, (a, _)), (_, (b, _))| {
                weights[*a as usize]
                    .cmp(&weights[*b as usize])
                    .then(a.cmp(b))
            })
            .map(|(index, _)| index);
        let Some(index) = victim else {
            break;
        };
        homes[index].0 = candidate;
        changed = true;
    }
    if !changed {
        return None;
    }
    rox_t1::RegisterMap::from_homes(&homes, current.sp_home())
}

/// This run translates every block on its first visit (a training run, a debugger): the
/// parallel runtime's threads follow the solo dispatcher's choice.
static TRANSLATE_AT_ONCE: AtomicBool = AtomicBool::new(false);

/// [T1_COLD_VISITS], or the `ROX_T1_COLD=N` override.
fn cold_visits() -> u32 {
    static VISITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VISITS.get_or_init(|| {
        std::env::var("ROX_T1_COLD")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(T1_COLD_VISITS)
    })
}

/// The most instructions one cold visit interprets before returning to the dispatcher.
const COLD_BLOCK_INSNS: usize = 64;

/// Interpret one guest block in T0: up to the first instruction that does not fall through,
/// the first syscall, or the first PC with a translation.
///
/// Each instruction takes the T0 fallback path, so the cache-maintenance, syscall and
/// self-modifying-code bookkeeping is the same as for a refused instruction. Returns the exit
/// code when the guest exited.
#[allow(clippy::too_many_arguments)]
fn run_cold_block(
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    jit: &mut T1Jit,
    persona: Persona,
    tracker: &mut ImageTracker,
    stats: &mut JitStats,
) -> Result<Option<i32>, String> {
    for _ in 0..COLD_BLOCK_INSNS {
        let pc = state.pc;
        let word = mem.read_u32(pc).ok();
        let flush = word.map_or(Flush::None, |word| decode_flush(word, pc, state, &persona));
        // SVC #imm: the dispatcher's syscall bookkeeping below needs the request registers as
        // they were before the call.
        let syscall = word.is_some_and(|word| word & 0xffe0_001f == 0xd400_0001);
        let number = state.xr(8);
        let map_flags = state.xr(3);
        stats.cold_steps += 1;
        if flush == Flush::All {
            state.pc = pc.wrapping_add(4);
        } else if let Step::Exit(code) = fallback_step(
            state,
            mem,
            syscalls,
            threading,
            bridge,
            jit,
            persona,
            Some(tracker),
        )? {
            return Ok(Some(code));
        }
        apply_flush(flush, jit, stats)?;
        if syscall {
            if syscall_may_change_code(number) {
                jit.guard.refresh_pages(mem);
                if syscall_may_make_code_writable(number, map_flags) {
                    jit.guard.sync(&jit.t1, mem);
                }
            }
            break;
        }
        if state.pc != pc.wrapping_add(4) || jit.blocks.contains_key(&state.pc) {
            break;
        }
    }
    invalidate_changed(jit, mem, stats)?;
    Ok(None)
}

/// Apply a decoded cache-maintenance request to the translator.
fn apply_flush(flush: Flush, jit: &mut T1Jit, stats: &mut JitStats) -> Result<(), String> {
    match flush {
        Flush::None => Ok(()),
        Flush::Line(line) => {
            let report = jit
                .t1
                .invalidate_range(&jit.cache, line, line + ICACHE_LINE)
                .map_err(|error| format!("T1 invalidation at {line:#x}: {error}"))?;
            forget_blocks(&report, jit, stats);
            Ok(())
        }
        Flush::All => {
            let dropped = jit.t1.guest_blocks().count() as u64;
            jit.t1.invalidate_all();
            jit.blocks.clear();
            jit.guard.clear();
            jit.refused.clear();
            stats.invalidations += 1;
            stats.invalidated_blocks += dropped;
            Ok(())
        }
    }
}

/// Drop the block handles of an invalidation and count it.
fn forget_blocks(report: &InvalidationReport, jit: &mut T1Jit, stats: &mut JitStats) {
    if report.is_empty() {
        return;
    }
    for pc in &report.guest_pcs {
        jit.blocks.remove(pc);
        jit.guard.unwatch(*pc);
    }
    jit.refused.clear();
    stats.invalidations += 1;
    stats.invalidated_blocks += report.len() as u64;
}

/// Compare the watched guest words with the live ones and invalidate what changed.
///
/// This runs after each T0 fallback instruction and after each syscall: the two places where a
/// store can reach guest code without T1 seeing it. When nothing is watched (read-only text, i.e.
/// every normal program) it is one emptiness test.
fn invalidate_changed(
    jit: &mut T1Jit,
    mem: &HostSpace,
    stats: &mut JitStats,
) -> Result<(), String> {
    invalidate_changed_in(jit, mem, stats, None)
}

/// [invalidate_changed] when the caller knows every guest byte written since the last check
/// is inside `written` (`[start, end)` ranges); `None` is "anywhere".
fn invalidate_changed_in(
    jit: &mut T1Jit,
    mem: &HostSpace,
    stats: &mut JitStats,
    written: Option<&[(u64, u64)]>,
) -> Result<(), String> {
    if jit.guard.is_empty() {
        return Ok(());
    }
    let changed = match written {
        Some(ranges) => jit.guard.changed_in(mem, ranges),
        None => jit.guard.changed(mem),
    };
    if changed.is_empty() {
        return Ok(());
    }
    let report = jit
        .t1
        .invalidate_blocks(&jit.cache, &changed)
        .map_err(|error| format!("T1 invalidation: {error}"))?;
    forget_blocks(&report, jit, stats);
    for pc in &changed {
        if !report.guest_pcs.contains(pc) {
            jit.guard.unwatch(*pc);
        }
    }
    Ok(())
}

/// Syscalls that can map, unmap or re-permission guest memory.
///
/// Every syscall is followed by a word check (a `read` into a code buffer writes guest memory
/// too); this set additionally refreshes the per-page writability cache, so a page that becomes a
/// code page after translation starts being watched.
/// Whether a mapping syscall can make a page that already holds translated code writable:
/// `mprotect`, `mremap`, an `mmap` with `MAP_FIXED`/`MAP_FIXED_NOREPLACE` over an existing
/// range, or an `execve` (which resets everything anyway).
fn syscall_may_make_code_writable(number: u64, map_flags: u64) -> bool {
    const MAP_FIXED: u64 = 0x10;
    const MAP_FIXED_NOREPLACE: u64 = 0x10_0000;
    match number {
        222 => map_flags & (MAP_FIXED | MAP_FIXED_NOREPLACE) != 0,
        214 | 215 | 233 => false,
        _ => true,
    }
}

/// After a mapping syscall that [syscall_may_make_code_writable]: start watching the
/// translated blocks whose page became writable.
///
/// An `mprotect` or a fixed `mmap` names the only pages it can have changed, so only the
/// blocks there are looked at; a managed runtime re-protects pages thousands of times with
/// a hundred thousand blocks translated. Everything else rescans every block.
fn sync_code_guard(jit: &mut T1Jit, mem: &HostSpace, number: u64, args: &[u64; 6]) {
    const PROT_GROWS: u64 = 0x0300_0000;
    const SLACK: u64 = 0xffff;
    let ranged = match number {
        226 => args[2] & PROT_GROWS == 0,
        222 => true,
        _ => false,
    };
    match args[0]
        .checked_add(args[1])
        .and_then(|end| end.checked_add(SLACK))
    {
        Some(end) if ranged => {
            jit.guard
                .sync_range(&jit.t1, mem, args[0] & !SLACK, end & !SLACK);
        }
        _ => jit.guard.sync(&jit.t1, mem),
    }
}

fn syscall_may_change_code(number: u64) -> bool {
    matches!(number, 214 | 215 | 216 | 221 | 222 | 226 | 233)
}

#[allow(clippy::too_many_arguments)]
fn fallback_step(
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    jit: &mut dyn JitResetter,
    persona: Persona,
    tracker: Option<&mut ImageTracker>,
) -> Result<Step, String> {
    // `YIELD` is a scheduling hint: T1 and T2 end the block in front of it so the dispatcher runs
    // it here, and with a sibling thread alive the thread gives up the CPU after it retires. The
    // fetch is only made for a multi-threaded guest, so single-thread runs pay nothing.
    let yielding = threading.multi(syscalls) && mem.read_u32(state.pc).ok() == Some(YIELD_WORD);
    let result = step_with(state, mem, &persona);
    if yielding && result.is_ok() {
        return threading.yield_point(mem, syscalls, state, bridge);
    }
    finish_step(
        result, state, mem, syscalls, threading, bridge, jit, tracker,
    )
}

/// Act on the outcome of one T0 step: dispatch its syscall or raise its fault.
#[allow(clippy::too_many_arguments)]
fn finish_step(
    result: rox_interp::ExecResult,
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    jit: &mut dyn JitResetter,
    tracker: Option<&mut ImageTracker>,
) -> Result<Step, String> {
    match result {
        Ok(()) => Ok(Step::Continue),
        Err(Trap::Syscall { pc, .. }) => {
            do_syscall(state, mem, syscalls, threading, bridge, jit, pc, tracker)
        }
        Err(Trap::MemoryFault { error, .. }) => {
            let info = rox_linux_user::signal::fault_info(error);
            Ok(raise_fault(info, state, mem, syscalls, bridge))
        }
        Err(Trap::Undefined { pc, word }) => {
            eprintln!("rox: undefined instruction {word:#010x} at pc={pc:#x}");
            let info = rox_linux_user::signal::SigInfo::fault(
                rox_linux_user::signal::SIGILL,
                rox_linux_user::signal::ILL_ILLOPC,
                pc,
            );
            Ok(raise_fault(info, state, mem, syscalls, bridge))
        }
        Err(Trap::Unimplemented { pc, word }) => {
            eprintln!("rox: unimplemented instruction {word:#010x} at pc={pc:#x}");
            let info = rox_linux_user::signal::SigInfo::fault(
                rox_linux_user::signal::SIGILL,
                rox_linux_user::signal::ILL_ILLOPC,
                pc,
            );
            Ok(raise_fault(info, state, mem, syscalls, bridge))
        }
        Err(Trap::Breakpoint { pc, imm }) => {
            if !debug::active() {
                eprintln!("rox: breakpoint #{imm} at pc={pc:#x}");
            }
            let info = rox_linux_user::signal::SigInfo::fault(
                rox_linux_user::signal::SIGTRAP,
                rox_linux_user::signal::TRAP_BRKPT,
                pc,
            );
            Ok(raise_fault(info, state, mem, syscalls, bridge))
        }
        Err(Trap::Halt) => Ok(Step::Exit(0)),
        Err(Trap::Wait) => {
            // WFE/WFI at EL0 is a hint (the T0 runner treats it the same way): retire it and,
            // when another guest thread exists, make it a scheduling point so a spin loop
            // that waits for a sibling lets the sibling run. A single thread just continues.
            state.pc = state.pc.wrapping_add(4);
            if threading.multi(syscalls) {
                threading.schedule(mem, syscalls, state, bridge)
            } else {
                Ok(Step::Continue)
            }
        }
    }
}

/// Deliver a synchronous fault, letting an attached debugger see (and suppress) it first.
fn raise_fault(
    info: rox_linux_user::signal::SigInfo,
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    bridge: &mut ProcessBridge,
) -> Step {
    if debug::active() && !debug::fault_stop(info.signo, state, mem, syscalls) {
        return Step::Continue;
    }
    signal_result(syscalls.on_fault(mem, state, info), bridge)
}

/// Dispatches a syscall whose guest resumes at resume_pc (the SVC PC plus four).
#[allow(clippy::too_many_arguments)]
fn dispatch_syscall(
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    jit: &mut dyn JitResetter,
    resume_pc: u64,
    mut tracker: Option<&mut ImageTracker>,
) -> Result<Step, String> {
    let nr = state.xr(8);
    let args = [
        state.xr(0),
        state.xr(1),
        state.xr(2),
        state.xr(3),
        state.xr(4),
        state.xr(5),
    ];
    // `--threads=parallel`: the first thread-creating clone is executed by the parallel
    // runtime. Leave the guest at its `svc`; the dispatcher switches runtimes before it runs
    // anything else.
    if threading.wants_parallel() && parallel::creates_thread(nr, &args, mem) {
        state.pc = resume_pc.wrapping_sub(4);
        threading.request_parallel();
        return Ok(Step::Continue);
    }
    SYSCALLS.fetch_add(1, Ordering::Relaxed);
    let traced = rox_linux_user::strace::enter(syscalls.process.pid, nr, args, mem);
    state.pc = resume_pc;
    state.exclusive_valid = false;
    // A dynamic loader maps its libraries with file-backed `mmap`s. The descriptor is resolved
    // before the syscall because the loader usually closes it right after the mapping, and the
    // returned address is turned into an image identity after it succeeds.
    if nr == rox_linux_user::syscall::nr::MMAP
        && let Some(tracker) = tracker.as_mut()
    {
        tracker.before_mmap(&syscalls.fds, args[4] as i64, args[5], args[3] as i32);
    }
    // A retry woken by the scheduler's blocking fallback must be allowed to block this host
    // process: every non-blocking attempt already failed and no guest thread can run. T0 uses
    // the same two-phase rule. Cooperative I/O only makes sense when another guest thread lives
    // in this host process; guest processes are separate host processes and make progress on
    // their own, so a blocking call there is already safe.
    let blocking = syscalls.process.threads.take_blocking_io();
    // The poll family is the exception: Linux interrupts it with EINTR for any handled signal,
    // including the SIGCHLD of an exiting child, which only this process's scheduler turns into
    // a guest signal (GNU make waits for its jobs in pselect with SIGCHLD unblocked). A process
    // with live children therefore parks these waits so the scheduler can harvest exits.
    let cooperative = !blocking
        && (threading.multi(syscalls)
            || (matches!(
                nr,
                rox_linux_user::syscall::nr::PPOLL
                    | rox_linux_user::syscall::nr::PSELECT6
                    | rox_linux_user::syscall::nr::EPOLL_PWAIT
                    | rox_linux_user::syscall::nr::EPOLL_PWAIT2
            ) && bridge.has_live_children()));
    // Refresh the controlling-terminal mirrors before either the bridge or the generic syscall
    // layer looks at them: a parent's TIOCSPGRP, a setsid or a hangup may have happened since
    // the last dispatch, possibly in another host process.
    bridge.sync_tty_state(syscalls);
    // The T1/T2 dispatchers own guest processes, so the process-level syscalls are intercepted
    // before the generic dispatcher. Everything else keeps using the shared syscall layer.
    let outcome = match intercept_process(nr, args, state, mem, syscalls, threading, bridge)? {
        Some(Intercept::Done(outcome)) => outcome,
        Some(Intercept::Exec(request)) => {
            let persona = jit.persona();
            // The old image's blocks are still whole here; after the exec they are gone.
            jit.save_code_cache(mem);
            match exec_in_place(
                request,
                state,
                mem,
                syscalls,
                threading,
                bridge,
                persona,
                tracker.as_deref_mut(),
            ) {
                Ok(()) => SyscallOutcome::Value(0),
                Err(errno) => SyscallOutcome::Errno(errno),
            }
        }
        // The thread-aware entry point distinguishes a blocking futex/sleep, a single thread exit
        // and a whole-group exit; [`Threading::after_syscall`] resolves each of them.
        None => {
            syscalls.process.cooperative_io = cooperative;
            syscalls.dispatch_with_cpu_mut(mem, nr, args, state)
        }
    };
    if traced.is_some() {
        rox_linux_user::strace::exit(traced, &outcome, mem);
    }
    if nr == rox_linux_user::syscall::nr::MMAP
        && let Some(tracker) = tracker.as_mut()
        && let SyscallOutcome::Value(address) = outcome
    {
        tracker.after_mmap(address);
    }
    // A fork child (which inherited the parent's shared code cache) and an exec both have to
    // rebuild the translator before the next translated unit runs.
    if bridge.take_reset() {
        jit.reset_for_process()?;
    }
    threading.after_syscall(mem, syscalls, state, outcome, bridge)
}

fn signal_result(action: SignalAction, bridge: &mut ProcessBridge) -> Step {
    match action {
        SignalAction::Continue => Step::Continue,
        // SignalAction::Terminate carries the signal number. The root process reports
        // 128 + signo, the wait-style encoding the T0 runner's entry point uses for a fatal
        // signal; a forked process instead dies by the signal so its parent sees WIFSIGNALED,
        // exactly like a kernel child.
        SignalAction::Terminate(signo) => {
            if debug::active() {
                debug::note_fatal_signal(signo);
            }
            if !bridge.is_root() {
                // A session leader that dies by a signal never unwinds to `Drop`; hang the
                // terminal up explicitly so its foreground group sees SIGHUP.
                bridge.hangup_session();
                rox_linux_user::hostproc::die_by_signal(signo);
            }
            Step::Exit(128 + signo)
        }
    }
}

/// Dispatches a syscall from a T0 trap, where pc is the SVC PC itself.
#[allow(clippy::too_many_arguments)]
fn do_syscall(
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    threading: &mut Threading,
    bridge: &mut ProcessBridge,
    jit: &mut dyn JitResetter,
    pc: u64,
    tracker: Option<&mut ImageTracker>,
) -> Result<Step, String> {
    dispatch_syscall(
        state,
        mem,
        syscalls,
        threading,
        bridge,
        jit,
        pc.wrapping_add(4),
        tracker,
    )
}

/// Write the `perf` JIT map and a raw dump of every profiled block (see `ROX_T1_PERFMAP`).
///
/// The map has one `addr size name` line per block, named after its guest PC (`t2_` for a
/// live region, `t1_` for everything else). The dump file
/// holds, per block, a little-endian `u64` entry address, a `u64` guest PC, a `u32` length and the bytes, so an
/// offline tool can disassemble exactly the code `perf` sampled.
fn write_perf_map(t1: &T1) {
    use std::fmt::Write as _;
    let pid = std::process::id();
    let mut map = String::new();
    let mut dump = Vec::new();
    // A live region is the newest block recorded under its entry PC.
    let regions: HashSet<u64> = t1.region_pcs().collect();
    let mut newest: HashMap<u64, u64> = HashMap::new();
    for block in t1.profile() {
        if regions.contains(&block.guest_pc) {
            newest.insert(block.guest_pc, u64::from(block.entry));
        }
    }
    for block in t1.profile() {
        let tier = match newest.get(&block.guest_pc) {
            Some(&entry) if entry == u64::from(block.entry) => "t2",
            _ => "t1",
        };
        let _ = writeln!(
            map,
            "{:x} {:x} {tier}_{:x}",
            block.entry, block.host_bytes, block.guest_pc
        );
        // SAFETY: the profile records blocks that live in the executable code cache, which
        // stays mapped (and readable) for the lifetime of the translator.
        let bytes = unsafe {
            std::slice::from_raw_parts(block.entry as usize as *const u8, block.host_bytes as usize)
        };
        dump.extend_from_slice(&u64::from(block.entry).to_le_bytes());
        dump.extend_from_slice(&block.guest_pc.to_le_bytes());
        dump.extend_from_slice(&block.host_bytes.to_le_bytes());
        dump.extend_from_slice(bytes);
    }
    // ROX_T1_PERFMAP_DIR=<directory> writes both files there instead of /tmp (where `perf`
    // looks for the map; an offline tool only needs the pair).
    let dir = std::env::var("ROX_T1_PERFMAP_DIR").unwrap_or_else(|_| "/tmp".to_string());
    let _ = std::fs::write(format!("{dir}/perf-{pid}.map"), map);
    let _ = std::fs::write(format!("{dir}/rox-t1-{pid}.bin"), dump);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// HWCAP bits this test cares about: ASIMD (HWCAP 1), SVE (HWCAP 22), and SVE2 (HWCAP2 1),
    /// I8MM (HWCAP2 13), BF16 (HWCAP2 14), SME (HWCAP2 23).
    fn observed(choice: PersonaChoice) -> (bool, bool, bool, bool, bool, bool) {
        let (cap, cap2) = rox_linux_user::hwcap(&choice.persona());
        (
            cap & (1 << 22) != 0,
            cap2 & (1 << 1) != 0,
            cap2 & (1 << 23) != 0,
            cap & (1 << 1) != 0,
            cap2 & (1 << 13) != 0,
            cap2 & (1 << 14) != 0,
        )
    }

    #[test]
    fn every_persona_name_parses_to_the_documented_projection() {
        assert_eq!(
            observed(PersonaChoice::Baseline),
            (false, false, false, true, true, false)
        );
        assert_eq!(
            observed(PersonaChoice::Sve),
            (true, false, false, true, true, false)
        );
        assert_eq!(
            observed(PersonaChoice::Sve2),
            (true, true, false, true, true, false)
        );
        assert_eq!(
            observed(PersonaChoice::Sme),
            (true, true, true, true, true, false)
        );
        assert_eq!(
            observed(PersonaChoice::Sme2),
            observed(PersonaChoice::Sme),
            "sme2 is the explicit FEAT_SME2 alias"
        );
        assert_eq!(
            observed(PersonaChoice::Max),
            (true, true, true, true, true, true)
        );
    }

    #[test]
    fn parses_names_and_rejects_unknown_ones() {
        for choice in PersonaChoice::ALL {
            assert_eq!(PersonaChoice::parse(choice.name()).unwrap(), choice);
            assert_eq!(choice.name().parse::<PersonaChoice>().unwrap(), choice);
            assert_eq!(choice.to_string(), choice.name());
        }
        assert_eq!(
            PersonaChoice::parse("  sve2  ").unwrap(),
            PersonaChoice::Sve2
        );
        let error = PersonaChoice::parse("neoverse").unwrap_err();
        assert!(error.contains("neoverse"), "{error}");
        for name in ["baseline", "sve", "sve2", "sme", "sme2", "max"] {
            assert!(error.contains(name), "{error} does not mention {name}");
        }
    }

    #[test]
    fn explicit_choice_wins_over_the_environment() {
        assert_eq!(
            PersonaChoice::resolve(Some(PersonaChoice::Sme)).unwrap(),
            PersonaChoice::Sme
        );
    }

    #[test]
    fn a_hot_unhomed_register_takes_an_idle_home() {
        let default = rox_t1::RegisterMap::t1_default();
        let mut weights = [0u64; 32];
        // interp's shape: x5 and x6 carry the loop, x19/x20 are idle.
        for (reg, weight) in [
            (0, 7),
            (3, 26),
            (4, 9),
            (5, 28),
            (6, 10),
            (9, 8),
            (7, 4),
            (1, 1),
        ] {
            weights[reg] = weight;
        }
        let map = super::choose_register_map(&weights, default).expect("a remap");
        for reg in [0, 3, 4, 5, 6, 9] {
            assert!(map.home(reg).is_some(), "x{reg} is not homed");
        }
        assert_eq!(map.home(7), None, "x7 is below the candidate share");
        assert_eq!(map.sp_home(), default.sp_home());
    }

    #[test]
    fn lukewarm_registers_keep_the_default_map() {
        let default = rox_t1::RegisterMap::t1_default();
        let mut weights = [0u64; 32];
        // recurse's shape: many callee-saved registers at 4% each, every home in use.
        for reg in [0, 1, 2, 3, 4, 19, 20] {
            weights[reg] = 10;
        }
        weights[21..26].fill(4);
        assert!(super::choose_register_map(&weights, default).is_none());
    }
}
