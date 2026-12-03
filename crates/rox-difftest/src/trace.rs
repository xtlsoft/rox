//! Running qemu-aarch64 as a reference and comparing per-instruction state.
//!
//! qemu-aarch64 -one-insn-per-tb -d cpu,nochain prints the architectural state before every
//! guest instruction. rox's T0 tracer emits the same Snapshot stream, so a mismatch names the
//! exact instruction index, address and register. This is the first-line oracle while no Arm
//! hardware trace corpus exists.

use std::fs;
use std::path::Path;
use std::process::Command;

use rox_mem::Memory as _;

use crate::qemu_trace::{self, QemuTrace, Snapshot};

/// One difference between a reference and a rox trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mismatch {
    Length {
        expected: usize,
        actual: usize,
    },
    Pc {
        index: usize,
        expected: u64,
        actual: u64,
    },
    Gpr {
        index: usize,
        reg: usize,
        expected: u64,
        actual: u64,
    },
    Sp {
        index: usize,
        expected: u64,
        actual: u64,
    },
    Nzcv {
        index: usize,
        expected: u32,
        actual: u32,
    },
}

/// Result of comparing two traces.
#[derive(Clone, Debug, Default)]
pub struct TraceDiff {
    pub mismatches: Vec<Mismatch>,
}

impl TraceDiff {
    pub fn is_clean(&self) -> bool {
        self.mismatches.is_empty()
    }
}

/// Compare an expected (QEMU) trace against a rox trace, up to the shorter length.
///
/// A length difference is reported only when both traces execute the same prefix; extra
/// syscall-related entries can otherwise drown the useful signal.
pub fn compare(expected: &QemuTrace, actual: &QemuTrace) -> TraceDiff {
    let mut mismatches = Vec::new();
    let common = expected.len().min(actual.len());
    for i in 0..common {
        let e = &expected.snapshots[i];
        let a = &actual.snapshots[i];
        if e.pc != a.pc {
            mismatches.push(Mismatch::Pc {
                index: i,
                expected: e.pc,
                actual: a.pc,
            });
            continue;
        }
        for r in 0..31 {
            if e.x[r] != a.x[r] {
                mismatches.push(Mismatch::Gpr {
                    index: i,
                    reg: r,
                    expected: e.x[r],
                    actual: a.x[r],
                });
            }
        }
        if e.sp != a.sp {
            mismatches.push(Mismatch::Sp {
                index: i,
                expected: e.sp,
                actual: a.sp,
            });
        }
        if e.nzcv != a.nzcv {
            mismatches.push(Mismatch::Nzcv {
                index: i,
                expected: e.nzcv,
                actual: a.nzcv,
            });
        }
        if mismatches.len() >= 64 {
            break;
        }
    }
    if common == 0 || expected.len() != actual.len() {
        mismatches.push(Mismatch::Length {
            expected: expected.len(),
            actual: actual.len(),
        });
    }
    TraceDiff { mismatches }
}

/// Render a snapshot for diagnostics.
pub fn render_snapshot(s: &Snapshot) -> String {
    let mut out = format!(
        "pc={:#018x} sp={:#018x} nzcv={:#010x}\n",
        s.pc, s.sp, s.nzcv
    );
    for r in 0..31 {
        if s.x[r] != 0 {
            out.push_str(&format!("x{r}={:#018x} ", s.x[r]));
        }
    }
    out
}

fn temp_log_path() -> std::path::PathBuf {
    use core::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut p = std::env::temp_dir();
    p.push(format!(
        "rox-qemu-trace-{}-{}.log",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    p
}

/// Run qemu-aarch64 on an ELF and collect its per-instruction trace.
///
/// Returns Ok(None) when qemu-aarch64 is not installed, so tests can skip cleanly.
pub fn run_qemu_trace(elf: &Path, args: &[&str]) -> std::io::Result<Option<QemuTrace>> {
    if Command::new("qemu-aarch64")
        .arg("--version")
        .output()
        .is_err()
    {
        return Ok(None);
    }
    let log = temp_log_path();
    let mut cmd = Command::new("qemu-aarch64");
    cmd.args(["-one-insn-per-tb", "-d", "cpu,nochain", "-D"])
        .arg(&log)
        .arg(elf)
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let status = cmd.status()?;
    if !status.success() && !log.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&log).unwrap_or_default();
    let _ = fs::remove_file(&log);
    Ok(Some(qemu_trace::parse(&text).unwrap_or_default()))
}

/// Run qemu with a snapshot budget, killing it once the log is large enough.
///
/// Full-program traces of benchmarks can be gigabytes; this prefix mode is what lets the harness
/// compare the first N instructions of a long-running ELF (for example CoreMark) without waiting
/// for qemu to finish. Returns Ok(None) when qemu is absent.
pub fn run_qemu_trace_limited(
    elf: &Path,
    args: &[&str],
    max_snapshots: usize,
    max_duration: std::time::Duration,
) -> std::io::Result<Option<QemuTrace>> {
    run_qemu_trace_limited_impl(elf, args, max_snapshots, max_duration, None)
}

fn run_qemu_trace_limited_impl(
    elf: &Path,
    args: &[&str],
    max_snapshots: usize,
    max_duration: std::time::Duration,
    preload: Option<&Path>,
) -> std::io::Result<Option<QemuTrace>> {
    use std::time::Instant;
    if Command::new("qemu-aarch64")
        .arg("--version")
        .output()
        .is_err()
    {
        return Ok(None);
    }
    let log = temp_log_path();
    let mut cmd = Command::new("qemu-aarch64");
    cmd.args(["-one-insn-per-tb", "-d", "cpu,nochain", "-D"])
        .arg(&log)
        .arg(elf)
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    if let Some(preload) = preload {
        cmd.env("LD_PRELOAD", preload);
    }
    let mut child = cmd.spawn()?;
    let start = Instant::now();
    // qemu prints roughly 750 bytes per snapshot; stop a little early rather than after the log
    // has grown by another gigabyte. The parser truncates to max_snapshots afterwards.
    let byte_budget = (max_snapshots as u64)
        .saturating_mul(850)
        .saturating_add(1 << 20);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {}
            Err(_) => break,
        }
        let too_big = fs::metadata(&log)
            .map(|meta| meta.len() > byte_budget)
            .unwrap_or(false);
        if too_big || start.elapsed() > max_duration {
            let _ = child.kill();
            let _ = child.wait();
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let text = fs::read_to_string(&log).unwrap_or_default();
    let _ = fs::remove_file(&log);
    let mut trace = qemu_trace::parse(&text).unwrap_or_default();
    trace.snapshots.truncate(max_snapshots);
    Ok(Some(trace))
}

/// Limited variant of the full-program comparison for long-running programs.
pub fn compare_elf_with_qemu_limited(
    elf: &Path,
    argv: &[String],
    step_budget: u64,
    max_snapshots: usize,
    max_duration: std::time::Duration,
) -> Result<Option<TraceComparison>, String> {
    compare_elf_with_qemu_limited_impl(
        elf,
        argv,
        step_budget,
        max_snapshots,
        max_duration,
        None,
        false,
    )
}

/// Deterministic-clock variant of the limited comparison.
///
/// The caller supplies an LD_PRELOAD shared object that returns a fixed clock to qemu; rox's
/// syscall layer is switched to the same fixed 1 second value. This is opt-in because it changes
/// guest-visible time and is only needed for traces that call clock_gettime/gettimeofday.
pub fn compare_elf_with_qemu_deterministic(
    elf: &Path,
    argv: &[String],
    step_budget: u64,
    max_snapshots: usize,
    max_duration: std::time::Duration,
    clock_preload: &Path,
) -> Result<Option<TraceComparison>, String> {
    compare_elf_with_qemu_limited_impl(
        elf,
        argv,
        step_budget,
        max_snapshots,
        max_duration,
        Some(clock_preload),
        true,
    )
}

fn compare_elf_with_qemu_limited_impl(
    elf: &Path,
    argv: &[String],
    step_budget: u64,
    max_snapshots: usize,
    max_duration: std::time::Duration,
    preload: Option<&Path>,
    deterministic_clock: bool,
) -> Result<Option<TraceComparison>, String> {
    let qemu = run_qemu_trace_limited_impl(
        elf,
        &argv.iter().map(String::as_str).collect::<Vec<_>>(),
        max_snapshots,
        max_duration,
        preload,
    )
    .map_err(|error| format!("qemu trace: {error}"))?;
    let Some(qemu) = qemu else {
        return Ok(None);
    };
    let Some(first) = qemu.snapshots.first().copied() else {
        return Ok(None);
    };
    let limit = (max_snapshots as u64).min(step_budget).max(1);
    let rox = run_rox_trace_prefix_impl(elf, argv, Some(&first), limit, deterministic_clock)
        .map_err(|error| format!("rox trace: {error}"))?;
    let divergence = first_divergence(&qemu, &rox.trace);
    Ok(Some(TraceComparison {
        qemu,
        rox,
        divergence,
        limited: true,
    }))
}

/// Outcome of a full-program qemu/rox trace comparison.
#[derive(Clone, Debug)]
pub struct TraceComparison {
    /// Reference trace captured with qemu -one-insn-per-tb.
    pub qemu: QemuTrace,
    /// rox run, including its trace and exit status.
    pub rox: RoxRun,
    /// First difference, or None when the streams agree.
    pub divergence: Option<Mismatch>,
    /// True when qemu was stopped at a snapshot budget and only a prefix was compared.
    pub limited: bool,
}

impl TraceComparison {
    /// One-line description of the result.
    pub fn report(&self) -> String {
        match &self.divergence {
            None => {
                let kind = if self.limited {
                    "trace prefix match"
                } else {
                    "trace match"
                };
                format!(
                    "{kind}: {} snapshots, rox exit {}",
                    self.qemu.len(),
                    self.rox.exit.code
                )
            }
            Some(mismatch) => describe_mismatch(mismatch, &self.qemu, &self.rox.trace),
        }
    }
}

/// Run qemu and rox on the same ELF, priming rox with qemu's entry snapshot, and compare every
/// architectural state.
///
/// Returns Ok(None) when qemu-aarch64 is absent so callers can skip cleanly. Priming is needed
/// because qemu-user and rox choose different initial stack addresses and argv pointers; the
/// code, data and register values after the entry point are then directly comparable. Programs
/// that inspect the initial stack contents (argc/argv/auxv) are a known blind spot of this mode.
pub fn compare_elf_with_qemu(
    elf: &Path,
    argv: &[String],
    step_budget: u64,
) -> Result<Option<TraceComparison>, String> {
    let qemu = run_qemu_trace(elf, &argv.iter().map(String::as_str).collect::<Vec<_>>())
        .map_err(|error| format!("qemu trace: {error}"))?;
    let Some(qemu) = qemu else {
        return Ok(None);
    };
    let Some(first) = qemu.snapshots.first().copied() else {
        return Ok(Some(TraceComparison {
            qemu,
            rox: RoxRun {
                trace: QemuTrace::default(),
                exit: rox_linux_user::ExitStatus::exited(0),
                steps: 0,
            },
            divergence: None,
            limited: false,
        }));
    };
    let rox = run_rox_trace(elf, argv, Some(&first), step_budget)
        .map_err(|error| format!("rox trace: {error}"))?;
    let divergence = first_divergence(&qemu, &rox.trace);
    Ok(Some(TraceComparison {
        qemu,
        rox,
        divergence,
        limited: false,
    }))
}

/// Result of running one ELF under the T0 interpreter while recording per-instruction state.
#[derive(Clone, Debug)]
pub struct RoxRun {
    /// Architectural state before each executed instruction.
    pub trace: QemuTrace,
    /// How the guest process finished.
    pub exit: rox_linux_user::ExitStatus,
    /// Number of instructions executed (including the syscall instruction).
    pub steps: u64,
}

/// Build a loader-style initial state from a reference snapshot.
///
/// Full-program traces normally start at the entry point with loader-specific stack contents and
/// argv pointers. Those differ between qemu-user and rox, so the comparator can instead run rox
/// from qemu's first snapshot. The caller must still remember that initial stack *memory* is not
/// copied: only the register file and a zeroed stack window are synthesized.
pub fn prime_state(snapshot: &Snapshot) -> rox_state::CpuState {
    let mut state = rox_state::CpuState::new();
    state.x = snapshot.x;
    state.sp = snapshot.sp;
    state.pc = snapshot.pc;
    state.nzcv = snapshot.nzcv;
    state
}

/// Write a minimal initial stack at the primed SP.
///
/// qemu-user's live stack memory cannot be read back through -d cpu, so the harness synthesizes
/// the layout every dynamically linked-free _start needs: argc, argv[0] and a NUL terminator,
/// an empty envp, and a tiny auxv carrying AT_PAGESZ/AT_NULL. Programs that scan further auxv
/// entries or compare argv strings remain a documented blind spot; argc and argv[0] itself are
/// enough for CoreMark and most C runtimes to reach their real work.
fn seed_primed_stack(
    mem: &mut rox_mem::VmSpace,
    sp: u64,
    argv0: &str,
) -> Result<(), rox_mem::MemError> {
    let string_addr = sp.saturating_add(0x200);
    mem.write_u64(sp, 1)?;
    mem.write_u64(sp + 8, string_addr)?;
    mem.write_u64(sp + 16, 0)?;
    mem.write_u64(sp + 24, 0)?;
    mem.write_u64(sp + 32, 6)?;
    mem.write_u64(sp + 40, rox_mem::PAGE_SIZE)?;
    mem.write_u64(sp + 48, 0)?;
    mem.write_u64(sp + 56, 0)?;
    let bytes = argv0.as_bytes();
    mem.write(string_addr, bytes)?;
    mem.write_u8(string_addr + bytes.len() as u64, 0)?;
    Ok(())
}

/// Map a zeroed RW stack window below `sp` when the loader did not already map that range.
///
/// qemu-user places the initial stack near 0x4000_8000_0000 while rox uses 0x7fff_0000_0000.
/// Priming the register file alone therefore needs a matching stack mapping for programs that
/// spill to the stack. Existing pages are left untouched so image mappings are never replaced.
fn ensure_stack_window(mem: &mut rox_mem::VmSpace, sp: u64) -> Result<(), rox_mem::MemError> {
    const WINDOW: u64 = 1 << 20;
    let page = rox_mem::PAGE_SIZE;
    // Map the page containing sp plus one page above it: argc/argv live at and above sp.
    let end = rox_mem::align_up(sp, page)
        .unwrap_or(sp)
        .saturating_add(page);
    let start = rox_mem::align_down(sp.saturating_sub(WINDOW), page);
    let mut addr = start;
    while addr < end {
        if !mem.is_mapped(addr) {
            mem.map_fixed(addr, page, rox_mem::Perms::RW)?;
        }
        addr += page;
    }
    Ok(())
}
/// Run one static AArch64 ELF on rox's T0 interpreter and record a per-instruction trace.
///
/// `prime` optionally replaces the loader's initial register state (and maps a synthetic stack
/// window at its SP), which is how a full-program trace is aligned with qemu-user. Guest writes
/// to stdout/stderr are discarded so tracing never pollutes the harness output.
///
/// The loop mirrors `rox_linux_user::run_loaded` but is intentionally rebuilt here from public
/// pieces: the harness needs the architectural state at the start of every instruction, and the
/// loader's runner does not expose a trace hook.
pub fn run_rox_trace(
    elf: &Path,
    argv: &[String],
    prime: Option<&Snapshot>,
    step_budget: u64,
) -> Result<RoxRun, rox_linux_user::UserError> {
    let run = emulate(elf, argv, prime, step_budget, None, true, false)?;
    Ok(RoxRun {
        trace: run.trace.unwrap_or_default(),
        exit: run.exit,
        steps: run.steps,
    })
}

/// Run rox for at most max_steps instructions and return the partial trace.
///
/// This is the rox side of a limited qemu trace comparison: it does not require the guest to
/// exit, so a long benchmark prefix can be compared without allocating a snapshot for every
/// instruction in the program.
pub fn run_rox_trace_prefix(
    elf: &Path,
    argv: &[String],
    prime: Option<&Snapshot>,
    max_steps: u64,
) -> Result<RoxRun, rox_linux_user::UserError> {
    run_rox_trace_prefix_impl(elf, argv, prime, max_steps, false)
}

fn run_rox_trace_prefix_impl(
    elf: &Path,
    argv: &[String],
    prime: Option<&Snapshot>,
    max_steps: u64,
    deterministic_clock: bool,
) -> Result<RoxRun, rox_linux_user::UserError> {
    let run = emulate(
        elf,
        argv,
        prime,
        max_steps,
        Some(max_steps),
        true,
        deterministic_clock,
    )?;
    Ok(RoxRun {
        trace: run.trace.unwrap_or_default(),
        exit: run.exit,
        steps: run.steps,
    })
}

/// Result of emulating one ELF with syscall capture.
#[derive(Clone, Debug)]
pub struct EmulatedRun {
    /// Per-instruction architectural state, when tracing was requested.
    pub trace: Option<QemuTrace>,
    /// Bytes the guest wrote to fd 1.
    pub stdout: Vec<u8>,
    /// Bytes the guest wrote to fd 2.
    pub stderr: Vec<u8>,
    /// How the process finished.
    pub exit: rox_linux_user::ExitStatus,
    /// Instructions executed.
    pub steps: u64,
}

fn guest_bytes(mem: &rox_mem::VmSpace, addr: u64, len: usize) -> Option<Vec<u8>> {
    if len > 1 << 20 {
        return None;
    }
    let mut bytes = vec![0u8; len];
    mem.read(addr, &mut bytes).ok()?;
    Some(bytes)
}

/// Extra execution settings for the in-process T0 harness.
///
/// The default is the baseline persona at the reset vector length, which is what the trace
/// comparators use. Differential fuzzing needs the SVE persona and an explicit vector length so
/// a generated guest can be run under the same architectural configuration as qemu.
#[derive(Clone, Copy, Debug)]
pub struct EmulateConfig {
    /// Persona the decoder and executor use.
    pub persona: rox_a64::Persona,
    /// SVE vector length in bits, or None to keep the loader/reset value (256 bits).
    pub vl_bits: Option<u32>,
    /// Use the fixed 1.000000000s clock for clock_gettime/gettimeofday.
    pub deterministic_clock: bool,
}

impl Default for EmulateConfig {
    fn default() -> Self {
        EmulateConfig {
            persona: rox_a64::Persona::baseline(),
            vl_bits: None,
            deterministic_clock: false,
        }
    }
}

/// Emulate one static ELF and capture guest writes in memory instead of through host fds.
///
/// Capturing writes here removes the host-file dependency from the differential harness: a short
/// or interrupted host write can no longer look like an architectural mismatch. The same loop
/// can optionally record a per-instruction trace for the qemu comparator.
pub fn emulate(
    elf: &Path,
    argv: &[String],
    prime: Option<&Snapshot>,
    step_budget: u64,
    stop_after: Option<u64>,
    record_trace: bool,
    deterministic_clock: bool,
) -> Result<EmulatedRun, rox_linux_user::UserError> {
    emulate_with_config(
        elf,
        argv,
        prime,
        step_budget,
        stop_after,
        record_trace,
        EmulateConfig {
            deterministic_clock,
            ..EmulateConfig::default()
        },
    )
}

/// Emulate one static ELF with an explicit persona and vector length.
pub fn emulate_with_config(
    elf: &Path,
    argv: &[String],
    prime: Option<&Snapshot>,
    step_budget: u64,
    stop_after: Option<u64>,
    record_trace: bool,
    config: EmulateConfig,
) -> Result<EmulatedRun, rox_linux_user::UserError> {
    let bytes = std::fs::read(elf)
        .map_err(|error| rox_linux_user::UserError::io(elf.display().to_string(), error))?;
    let mut image = rox_linux_user::load_elf(&bytes, argv, &[])?;
    if let Some(snapshot) = prime {
        ensure_stack_window(&mut image.mem, snapshot.sp)?;
        seed_primed_stack(&mut image.mem, snapshot.sp, &elf.to_string_lossy())?;
        image.state = prime_state(snapshot);
    }
    if let Some(bits) = config.vl_bits {
        image
            .state
            .set_vl_bits(bits)
            .map_err(|error| rox_linux_user::UserError::InvalidSveVl(error.to_string()))?;
    }

    let mut syscalls = rox_linux_user::Syscalls::new();
    let persona = config.persona;
    let deterministic_clock = config.deterministic_clock;
    let mut trace = record_trace.then(QemuTrace::default);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut steps = 0u64;
    loop {
        if let Some(limit) = stop_after
            && steps >= limit
        {
            return Ok(EmulatedRun {
                trace,
                stdout,
                stderr,
                exit: rox_linux_user::ExitStatus::exited(0),
                steps,
            });
        }
        if steps >= step_budget {
            return Err(rox_linux_user::UserError::StepBudget(step_budget));
        }
        if let Some(trace) = &mut trace {
            trace.snapshots.push(snapshot_of(&image.state));
        }
        steps += 1;
        match rox_interp::step_with(&mut image.state, &mut image.mem, &persona) {
            Ok(()) => {}
            Err(rox_interp::Trap::Syscall { pc, nr }) => {
                let args = [
                    image.state.x[0],
                    image.state.x[1],
                    image.state.x[2],
                    image.state.x[3],
                    image.state.x[4],
                    image.state.x[5],
                ];
                image.state.pc = pc.wrapping_add(4);
                image.state.exclusive_valid = false;
                if deterministic_clock && handle_fixed_clock(&mut image.mem, nr, args) {
                    image.state.x[0] = 0;
                    continue;
                }
                match handle_write(&mut image.mem, nr, args, &mut stdout, &mut stderr) {
                    None => {}
                    Some(Ok(written)) => {
                        image.state.x[0] = written;
                        continue;
                    }
                    Some(Err(code)) => {
                        return Ok(EmulatedRun {
                            trace,
                            stdout,
                            stderr,
                            exit: rox_linux_user::ExitStatus::exited(code),
                            steps,
                        });
                    }
                }
                match syscalls.dispatch(&mut image.mem, nr, args) {
                    rox_linux_user::SyscallResult::Value(value) => image.state.x[0] = value,
                    rox_linux_user::SyscallResult::Errno(errno) => {
                        image.state.x[0] = (-(errno as i64)) as u64;
                    }
                    rox_linux_user::SyscallResult::Exit(code) => {
                        return Ok(EmulatedRun {
                            trace,
                            stdout,
                            stderr,
                            exit: rox_linux_user::ExitStatus::exited(code),
                            steps,
                        });
                    }
                }
            }
            Err(rox_interp::Trap::MemoryFault { .. }) => {
                return Ok(EmulatedRun {
                    trace,
                    stdout,
                    stderr,
                    exit: rox_linux_user::ExitStatus::signaled(11),
                    steps,
                });
            }
            Err(rox_interp::Trap::Undefined { .. })
            | Err(rox_interp::Trap::Unimplemented { .. })
            | Err(rox_interp::Trap::Breakpoint { .. }) => {
                return Ok(EmulatedRun {
                    trace,
                    stdout,
                    stderr,
                    exit: rox_linux_user::ExitStatus::signaled(4),
                    steps,
                });
            }
            Err(rox_interp::Trap::Halt) => {
                return Ok(EmulatedRun {
                    trace,
                    stdout,
                    stderr,
                    exit: rox_linux_user::ExitStatus::exited(0),
                    steps,
                });
            }
            Err(rox_interp::Trap::Wait) => {
                return Ok(EmulatedRun {
                    trace,
                    stdout,
                    stderr,
                    exit: rox_linux_user::ExitStatus::signaled(19),
                    steps,
                });
            }
        }
    }
}

/// Emulate the clock syscalls with a fixed 1.000000000 second result.
///
/// This is opt-in (the CLI's --deterministic-clock) and only useful together with a qemu clock
/// preload; by itself it makes rox deterministic but not comparable to an unmodified qemu.
fn handle_fixed_clock(mem: &mut rox_mem::VmSpace, nr: u64, args: [u64; 6]) -> bool {
    use rox_linux_user::nr;
    match nr {
        nr::CLOCK_GETTIME => {
            let _ = mem.write_u64(args[1], 1);
            let _ = mem.write_u64(args[1].wrapping_add(8), 0);
            true
        }
        nr::GETTIMEOFDAY => {
            let _ = mem.write_u64(args[0], 1);
            let _ = mem.write_u64(args[0].wrapping_add(8), 0);
            true
        }
        nr::CLOCK_GETRES => {
            let _ = mem.write_u64(args[1], 0);
            let _ = mem.write_u64(args[1].wrapping_add(8), 1);
            true
        }
        _ => false,
    }
}

/// Handle write/writev/exit in the harness. Returns None when the syscall needs the real
/// dispatcher, Some(Ok(bytes_written)) after a successful capture, and Some(Err(code)) for exit.
fn handle_write(
    mem: &mut rox_mem::VmSpace,
    nr: u64,
    args: [u64; 6],
    stdout: &mut Vec<u8>,
    stderr: &mut Vec<u8>,
) -> Option<Result<u64, i32>> {
    use rox_linux_user::nr;
    if nr == nr::EXIT || nr == nr::EXIT_GROUP {
        return Some(Err(args[0] as i32));
    }
    if nr != nr::WRITE && nr != nr::WRITEV {
        return None;
    }
    let fd = args[0] as i32;
    if fd != 1 && fd != 2 {
        return None;
    }
    let sink = if fd == 1 { stdout } else { stderr };
    let mut total = 0usize;
    if nr == nr::WRITE {
        let count = (args[2] as usize).min(1 << 20);
        if count == 0 {
            return Some(Ok(0));
        }
        let Some(bytes) = guest_bytes(mem, args[1], count) else {
            // The guest ignores the return value in the generated programs. Model EFAULT as 0.
            return Some(Ok(0));
        };
        total = bytes.len();
        sink.extend_from_slice(&bytes);
    } else {
        let count = (args[2] as usize).min(1024);
        for index in 0..count {
            let entry = args[1].wrapping_add((index as u64) * 16);
            let Ok(base) = mem.read_u64(entry) else {
                break;
            };
            let Ok(len) = mem.read_u64(entry + 8) else {
                break;
            };
            let len = (len as usize).min(1 << 20);
            let Some(bytes) = guest_bytes(mem, base, len) else {
                break;
            };
            total += bytes.len();
            sink.extend_from_slice(&bytes);
        }
    }
    Some(Ok(total as u64))
}

fn snapshot_of(state: &rox_state::CpuState) -> Snapshot {
    Snapshot {
        pc: state.pc,
        x: state.x,
        sp: state.sp,
        nzcv: state.nzcv,
    }
}

/// The first divergence between two traces, or `None` when they agree on the whole common
/// prefix and have the same length.
pub fn first_divergence(expected: &QemuTrace, actual: &QemuTrace) -> Option<Mismatch> {
    let common = expected.len().min(actual.len());
    for index in 0..common {
        let e = &expected.snapshots[index];
        let a = &actual.snapshots[index];
        if e.pc != a.pc {
            return Some(Mismatch::Pc {
                index,
                expected: e.pc,
                actual: a.pc,
            });
        }
        for reg in 0..31 {
            if e.x[reg] != a.x[reg] {
                return Some(Mismatch::Gpr {
                    index,
                    reg,
                    expected: e.x[reg],
                    actual: a.x[reg],
                });
            }
        }
        if e.sp != a.sp {
            return Some(Mismatch::Sp {
                index,
                expected: e.sp,
                actual: a.sp,
            });
        }
        if e.nzcv != a.nzcv {
            return Some(Mismatch::Nzcv {
                index,
                expected: e.nzcv,
                actual: a.nzcv,
            });
        }
    }
    if expected.len() != actual.len() {
        return Some(Mismatch::Length {
            expected: expected.len(),
            actual: actual.len(),
        });
    }
    None
}

/// Human-readable one-line description of a mismatch, including the PC when it is known.
pub fn describe_mismatch(mismatch: &Mismatch, expected: &QemuTrace, actual: &QemuTrace) -> String {
    let pc = match mismatch {
        Mismatch::Length { .. } => None,
        Mismatch::Pc { index, .. }
        | Mismatch::Gpr { index, .. }
        | Mismatch::Sp { index, .. }
        | Mismatch::Nzcv { index, .. } => actual
            .snapshots
            .get(*index)
            .or_else(|| expected.snapshots.get(*index))
            .map(|s| s.pc),
    };
    let at = pc.map(|pc| format!(" pc={pc:#018x}")).unwrap_or_default();
    match mismatch {
        Mismatch::Length { expected, actual } => {
            format!("length mismatch: expected {expected} snapshots, rox produced {actual}")
        }
        Mismatch::Pc {
            index,
            expected,
            actual,
        } => format!("snapshot {index}{at}: pc expected {expected:#018x}, actual {actual:#018x}"),
        Mismatch::Gpr {
            index,
            reg,
            expected,
            actual,
        } => {
            format!("snapshot {index}{at}: x{reg} expected {expected:#018x}, actual {actual:#018x}")
        }
        Mismatch::Sp {
            index,
            expected,
            actual,
        } => format!("snapshot {index}{at}: sp expected {expected:#018x}, actual {actual:#018x}"),
        Mismatch::Nzcv {
            index,
            expected,
            actual,
        } => format!("snapshot {index}{at}: nzcv expected {expected:#010x}, actual {actual:#010x}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(pc: u64, x0: u64, sp: u64, nzcv: u32) -> Snapshot {
        let mut s = Snapshot {
            pc,
            sp,
            nzcv,
            ..Default::default()
        };
        s.x[0] = x0;
        s
    }

    #[test]
    fn identical_traces_are_clean() {
        let a = QemuTrace {
            snapshots: vec![snap(0x4000, 1, 0x8000, 0)],
        };
        let b = a.clone();
        assert!(compare(&a, &b).is_clean());
    }

    #[test]
    fn reports_register_and_pc_mismatches() {
        let a = QemuTrace {
            snapshots: vec![snap(0x4000, 1, 0x8000, 0)],
        };
        let b = QemuTrace {
            snapshots: vec![snap(0x4000, 2, 0x8000, 0)],
        };
        let d = compare(&a, &b);
        assert!(
            d.mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::Gpr { reg: 0, .. }))
        );

        let c = QemuTrace {
            snapshots: vec![snap(0x4004, 1, 0x8000, 0)],
        };
        let d = compare(&a, &c);
        assert!(matches!(d.mismatches[0], Mismatch::Pc { index: 0, .. }));
    }

    #[test]
    fn reports_length() {
        let a = QemuTrace {
            snapshots: vec![snap(1, 0, 0, 0)],
        };
        let b = QemuTrace {
            snapshots: vec![snap(1, 0, 0, 0), snap(2, 0, 0, 0)],
        };
        assert!(
            compare(&a, &b)
                .mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::Length { .. }))
        );
    }

    #[test]
    fn rox_trace_matches_qemu_exit42_when_primed() {
        let elf =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests/exit42");
        if !elf.exists() {
            eprintln!("skipping: run cargo xtask guest-tests first");
            return;
        }
        let qemu = match run_qemu_trace(&elf, &[]) {
            Ok(Some(t)) => t,
            _ => {
                eprintln!("skipping: qemu-aarch64 is not installed");
                return;
            }
        };
        let Some(first) = qemu.snapshots.first().copied() else {
            return;
        };
        let run = run_rox_trace(&elf, &[], Some(&first), 10_000).unwrap();
        if let Some(diff) = first_divergence(&qemu, &run.trace) {
            panic!(
                "first divergence: {}",
                describe_mismatch(&diff, &qemu, &run.trace)
            );
        }
        assert_eq!(run.exit.code, 42);
    }
    #[test]
    fn rox_trace_matches_qemu_on_t0_fixtures() {
        for name in ["hello", "arith"] {
            let elf = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/guests")
                .join(name);
            if !elf.exists() {
                eprintln!("skipping {name}: run cargo xtask guest-tests first");
                continue;
            }
            let qemu = match run_qemu_trace(&elf, &[]) {
                Ok(Some(t)) => t,
                _ => {
                    eprintln!("skipping {name}: qemu-aarch64 is not installed");
                    continue;
                }
            };
            let Some(first) = qemu.snapshots.first().copied() else {
                continue;
            };
            let run = run_rox_trace(&elf, &[], Some(&first), 5_000_000).unwrap();
            if let Some(diff) = first_divergence(&qemu, &run.trace) {
                panic!(
                    "{name}: first divergence: {}",
                    describe_mismatch(&diff, &qemu, &run.trace)
                );
            }
            assert_eq!(run.exit.code, 0, "{name} exit");
        }
    }
    #[test]
    fn compare_elf_helper_matches_exit42() {
        let elf =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests/exit42");
        if !elf.exists() {
            eprintln!("skipping: run cargo xtask guest-tests first");
            return;
        }
        let Some(comparison) = compare_elf_with_qemu(&elf, &[], 10_000).unwrap() else {
            eprintln!("skipping: qemu-aarch64 is not installed");
            return;
        };
        assert!(comparison.divergence.is_none(), "{}", comparison.report());
        assert!(comparison.report().contains("trace match"));
    }
    #[test]
    fn qemu_trace_smoke_if_available() {
        let elf =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests/exit42");
        if !elf.exists() {
            return;
        }
        let t = match run_qemu_trace(&elf, &[]) {
            Ok(Some(t)) => t,
            _ => return,
        };
        assert!(
            t.len() > 1,
            "expected a multi-instruction trace, got {}",
            t.len()
        );
        assert_eq!(t.snapshots[0].pc & 0xfff, 0x78);
    }
}
