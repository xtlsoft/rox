//! Comparable benchmark groups across rox's execution tiers and qemu-aarch64.
//!
//! 'cargo xtask bench' runs eight groups:
//!
//! * 'coremark' - the vendored CoreMark binary, 20 iterations by default;
//! * 'sve' - a fixed-VL=256-bit SVE integer kernel (tests/guests/bench_sve.s);
//! * 'sme' - an SVL=512-bit SME integer outer-product kernel (bench_sme.s);
//! * 'advsimd' - a NEON integer kernel (bench_advsimd.s);
//! * 'fork' - fork+wait and fork+exec round trips (bench_fork.c, bench_fork_exec.c);
//! * 'io' - blocking pipe ping-pong round trips (bench_io.c);
//! * 'syscall' - fork+exec, pipe and open/read/write syscall loops (tools/bench/syscall_*.c);
//! * 'boot' - the system-mode Alpine Image boot: rox for a fixed 150M-instruction budget at
//!   1/2/4 vCPUs (the T0 row is the S interpreter, the T1 row the system JIT,
//!   `ROX_SYSTEM_JIT=1`), and qemu-system-aarch64 to the same boot marker at 1/2/4 vCPUs.
//!
//! Two derived reports follow the table. The retirement report divides CoreMark's measured
//! guest-instruction count by each tier's median wall time and states whether T1 reaches the P1
//! exit gate of 5M guest insn/s/core. The syscall report prints the syscall group as calls per
//! second rather than Kunit/s. Both reports reuse the medians already measured above.
//!
//! Every user-mode guest runs under T0 (the interpreter), T1 (ROX_JIT=1), T2 (ROX_T2=1) and
//! qemu-aarch64 when it is installed. The boot group adds the system-mode S executor and a
//! qemu-system-aarch64 reference. Results are printed as one fixed-width table with the median
//! and minimum wall time, a normalized throughput, TSC cycles per unit of work and the speedup
//! over qemu. Output that must be identical between engines (the guest checksum) is compared
//! after dropping only the timing lines; a mismatch fails the run.
//!
//! Units are deliberately explicit: a "unit" is one guest instruction for the SVE/SME/AdvSIMD
//! kernels, one CoreMark iteration, one fork/exec round trip, one pipe round trip, or one guest
//! instruction retired by the system-mode executor. The kernels whose unit is an instruction
//! execute a fixed instruction count per iteration, stated in the fixture comment and in
//! 'Bench::units', so the count is exact rather than sampled.
//!
//! TSC cycles are invariant-TSC ticks measured around the whole child process and calibrated
//! against Instant once per run. They are a stable relative measure on x86-64 and are not a
//! substitute for 'perf stat' core cycles. The point is comparing tiers on the same host.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::workspace_root;

/// Execution tiers probed for every user-mode benchmark.
const ENGINES: [Engine; 4] = [Engine::T0, Engine::T1, Engine::T2, Engine::Qemu];

/// Groups in report order.
const GROUPS: [&str; 8] = [
    "coremark", "sve", "sme", "advsimd", "fork", "io", "syscall", "boot",
];

/// P1 exit criterion: at least this many guest instructions per second per core under T1.
const P1_T1_INSN_PER_SEC: f64 = 5_000_000.0;

/// Steady-state syscall loops. The fixtures in tools/bench mirror these counts, and each
/// iteration issues exactly SYSCALL_CALLS_PER_ROUND guest syscalls.
const SYSCALL_FORKEXEC_ROUNDS: u64 = 200;
const SYSCALL_PIPE_ROUNDS: u64 = 4_000;
const SYSCALL_FILE_ROUNDS: u64 = 4_000;
const SYSCALL_CALLS_PER_ROUND: u64 = 4;

/// vCPU counts measured by the system-mode boot series.
const BOOT_CPUS: [u32; 3] = [1, 2, 4];

/// The rox S executor stops after exactly this many retired guest instructions.
const BOOT_BUDGET: u64 = 150_000_000;

/// The kernel command line used for both engines (matching tools/system-boot.sh).
const BOOT_CMDLINE: &str = "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps";

/// Console milestone that both engines reach before the 150M-instruction budget expires. It comes
/// after SMP bring-up and the first driver initialisation, and rox's 150M window reaches it at
/// 1/2/4 vCPUs (the later console-enable line is just past 150M at 2/4 vCPUs).
const BOOT_MARKER: &str = "pinctrl core: initialized pinctrl subsystem";

/// Upper bound for one qemu boot-to-marker run. The marker is reached in well under a second
/// on the dev host; this only exists so a broken qemu invocation cannot hang the harness.
const BOOT_TIMEOUT: Duration = Duration::from_secs(120);

/// Upper bound for the one-instruction-per-TB trace that counts CoreMark's guest instructions.
/// A 20-iteration gate-size run emits about 6M lines and finishes in a few seconds.
const TRACE_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Engine {
    T0,
    T1,
    T2,
    Qemu,
}

impl Engine {
    const fn name(self) -> &'static str {
        match self {
            Engine::T0 => "T0",
            Engine::T1 => "T1",
            Engine::T2 => "T2",
            Engine::Qemu => "qemu",
        }
    }

    const fn is_qemu(self) -> bool {
        matches!(self, Engine::Qemu)
    }
}

/// How a benchmark's unit count is obtained.
#[derive(Clone, Copy, Debug)]
enum Units {
    /// A fixed number of units for the whole run.
    Fixed(u64),
    /// Parse "Iterations : N" from CoreMark's stdout.
    CoremarkIterations,
}

#[derive(Clone, Copy, Debug)]
struct Bench {
    group: &'static str,
    name: &'static str,
    guest: &'static str,
    persona: Option<&'static str>,
    /// Value of qemu-aarch64's -cpu option.
    qemu_cpu: &'static str,
    units: Units,
    /// The unit label printed in the table ("insn", "iter", "op", "round", "call").
    unit: &'static str,
    /// Pass the helper binary path as the last guest argument.
    needs_child: bool,
    timeout: Duration,
}

#[allow(clippy::too_many_arguments)]
const fn guest(
    group: &'static str,
    name: &'static str,
    guest: &'static str,
    persona: Option<&'static str>,
    qemu_cpu: &'static str,
    units: Units,
    unit: &'static str,
    needs_child: bool,
) -> Bench {
    Bench {
        group,
        name,
        guest,
        persona,
        qemu_cpu,
        units,
        unit,
        needs_child,
        timeout: Duration::from_secs(120),
    }
}

const BENCHES: &[Bench] = &[
    guest(
        "coremark",
        "coremark",
        "coremark",
        None,
        "max",
        Units::CoremarkIterations,
        "iter",
        false,
    ),
    guest(
        "sve",
        "sve-integer",
        "bench_sve",
        Some("sve2"),
        "max",
        Units::Fixed(500_000 * 14),
        "insn",
        false,
    ),
    guest(
        "sme",
        "sme-outer",
        "bench_sme",
        Some("sme"),
        "max,sme=on,sme-default-vector-length=64",
        Units::Fixed(50_000 * 10),
        "insn",
        false,
    ),
    guest(
        "advsimd",
        "neon-integer",
        "bench_advsimd",
        None,
        "max",
        Units::Fixed(500_000 * 14),
        "insn",
        false,
    ),
    guest(
        "fork",
        "fork-wait",
        "bench_fork",
        None,
        "max",
        Units::Fixed(300),
        "op",
        false,
    ),
    guest(
        "fork",
        "fork-exec",
        "bench_fork_exec",
        None,
        "max",
        Units::Fixed(100),
        "op",
        true,
    ),
    guest(
        "io",
        "pipe-pingpong",
        "bench_io",
        None,
        "max",
        Units::Fixed(5000),
        "round",
        false,
    ),
    // The syscall group counts steady-state guest syscall entries, not process launches: one
    // fork-exec call is clone + execve + child exit + wait4; one pipe round is two writes and
    // two reads; one file loop is openat + read + close + write. Fixture setup is excluded.
    guest(
        "syscall",
        "fork-exec",
        "bench_syscall_forkexec",
        None,
        "max",
        Units::Fixed(SYSCALL_FORKEXEC_ROUNDS * SYSCALL_CALLS_PER_ROUND),
        "call",
        true,
    ),
    guest(
        "syscall",
        "pipe-pingpong",
        "bench_syscall_pipe",
        None,
        "max",
        Units::Fixed(SYSCALL_PIPE_ROUNDS * SYSCALL_CALLS_PER_ROUND),
        "call",
        false,
    ),
    guest(
        "syscall",
        "open-read-write",
        "bench_syscall_file",
        None,
        "max",
        Units::Fixed(SYSCALL_FILE_ROUNDS * SYSCALL_CALLS_PER_ROUND),
        "call",
        false,
    ),
];

#[derive(Clone, Debug)]
struct Sample {
    elapsed: Duration,
    cycles: u64,
    stdout: String,
    stderr: String,
    code: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Status {
    Ok,
    Skipped(String),
    Failed(String),
}

impl Status {
    fn is_ok(&self) -> bool {
        matches!(self, Status::Ok)
    }

    fn is_failed(&self) -> bool {
        matches!(self, Status::Failed(_))
    }

    fn label(&self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Skipped(_) => "skip",
            Status::Failed(_) => "FAIL",
        }
    }

    fn detail(&self) -> &str {
        match self {
            Status::Ok => "",
            Status::Skipped(reason) | Status::Failed(reason) => reason,
        }
    }
}

#[derive(Clone, Debug)]
struct Row {
    group: &'static str,
    bench: &'static str,
    engine: Engine,
    unit: &'static str,
    units: Option<u64>,
    median: Option<Duration>,
    min: Option<Duration>,
    cycles: Option<u64>,
    status: Status,
}

impl Row {
    fn skipped(
        group: &'static str,
        bench: &'static str,
        engine: Engine,
        unit: &'static str,
        reason: String,
    ) -> Row {
        Row {
            group,
            bench,
            engine,
            unit,
            units: None,
            median: None,
            min: None,
            cycles: None,
            status: Status::Skipped(reason),
        }
    }

    fn failed(
        group: &'static str,
        bench: &'static str,
        engine: Engine,
        unit: &'static str,
        reason: String,
    ) -> Row {
        let mut row = Row::skipped(group, bench, engine, unit, String::new());
        row.status = Status::Failed(reason);
        row
    }

    fn rate(&self) -> Option<f64> {
        self.per_second().map(|value| value / 1e3)
    }

    /// Units per second. The table prints thousands (Kunit/s); the derived reports print the
    /// full per-second value.
    fn per_second(&self) -> Option<f64> {
        let units = self.units?;
        let secs = self.median?.as_secs_f64();
        (secs > 0.0).then(|| units as f64 / secs)
    }

    fn cycles_per_unit(&self) -> Option<f64> {
        let units = self.units?;
        let cycles = self.cycles?;
        (units > 0 && cycles > 0).then(|| cycles as f64 / units as f64)
    }
}

/// A calibrated invariant-TSC clock.
struct Meter {
    hz: f64,
}

impl Meter {
    fn new() -> Meter {
        #[cfg(target_arch = "x86_64")]
        {
            let start = Instant::now();
            let begin = tsc();
            std::thread::sleep(Duration::from_millis(25));
            let end = tsc();
            let secs = start.elapsed().as_secs_f64();
            let hz = (end.wrapping_sub(begin)) as f64 / secs;
            if hz.is_finite() && hz > 1e6 {
                return Meter { hz };
            }
        }
        Meter { hz: 0.0 }
    }

    /// TSC ticks for a duration, used when the direct counter is unavailable.
    fn ticks(&self, elapsed: Duration) -> u64 {
        if self.hz > 0.0 {
            (elapsed.as_secs_f64() * self.hz) as u64
        } else {
            0
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn tsc() -> u64 {
    // SAFETY: RDTSC is unconditionally available on x86-64; it reads the timestamp counter and
    // has no memory-safety preconditions.
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
fn tsc() -> u64 {
    0
}

pub fn run(args: &[String]) -> Result<(), String> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        usage();
        return Ok(());
    }
    if args.iter().any(|arg| arg == "--list") {
        for bench in BENCHES {
            println!(
                "{:<9} {:<15} {:<22} {}",
                bench.group, bench.name, bench.guest, bench.unit
            );
        }
        for cpus in BOOT_CPUS {
            println!(
                "{:<9} {:<15} {:<22} insn",
                "boot",
                boot_name(cpus),
                format!("testdata/images {cpus}cpu")
            );
        }
        return Ok(());
    }

    let runs = option(args, "--runs")
        .map(|value| parse_usize(&value, "--runs"))
        .transpose()?
        .unwrap_or(5)
        .max(1);
    // 200 iterations exceed T0's 50M-step instruction budget, so the default matches the
    // CoreMark gate size; --coremark-iterations still allows a larger T1/T2/qemu run.
    let coremark_iterations = option(args, "--coremark-iterations").unwrap_or_else(|| "20".into());
    let groups = selected(args, "--groups", &GROUPS)?;
    let engines = selected_engines(args)?;

    let root = workspace_root();
    let rox = root.join("target/debug/rox");
    // The boot group drives the rox-system example directly, so qemu-only or boot-only runs do
    // not need the CLI binary; every user-mode group does.
    if groups.iter().any(|group| *group != "boot") && !rox.is_file() {
        return Err("target/debug/rox is missing; run cargo build -p rox-cli".into());
    }
    let qemu = have("qemu-aarch64");
    let meter = Meter::new();
    if meter.hz > 0.0 {
        println!(
            "rox benchmark harness: {} run(s), median/min, TSC {:.2} GHz, {}",
            runs,
            meter.hz / 1e9,
            if qemu {
                "qemu-aarch64 present"
            } else {
                "qemu-aarch64 missing"
            }
        );
    } else {
        println!(
            "rox benchmark harness: {} run(s), median/min, TSC unavailable (cycles/unit omitted)",
            runs
        );
    }
    println!("units: insn = guest instructions in the fixed hot loop, iter = CoreMark iteration,");
    println!("       op = fork/exec operation, round = blocking pipe round trip,");
    println!("       call = one guest syscall entry in a syscall-group loop");
    println!();

    let mut rows: Vec<Row> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    let mut crc_failures = 0usize;

    if groups.contains(&"coremark") {
        crate::coremark::build(&coremark_iterations)?;
    }
    if groups
        .iter()
        .any(|group| *group != "coremark" && *group != "boot")
    {
        ensure_guests(&root)?;
    }
    if groups.contains(&"syscall") {
        ensure_syscall_guests(&root)?;
    }

    for bench in BENCHES {
        if !groups.contains(&bench.group) {
            continue;
        }
        let guest_path = root.join("target/guests").join(bench.guest);
        if !guest_path.is_file() {
            for engine in ENGINES {
                rows.push(Row::skipped(
                    bench.group,
                    bench.name,
                    engine,
                    bench.unit,
                    format!("missing {}", guest_path.display()),
                ));
            }
            failures.push(format!(
                "{}: missing fixture {}",
                bench.name,
                guest_path.display()
            ));
            continue;
        }

        let mut reference: Option<(i32, String)> = None;
        let mut bench_rows: BTreeMap<Engine, Row> = BTreeMap::new();
        for engine in ENGINES {
            if !engines.contains(&engine) {
                continue;
            }
            if engine.is_qemu() && !qemu {
                bench_rows.insert(
                    engine,
                    Row::skipped(
                        bench.group,
                        bench.name,
                        engine,
                        bench.unit,
                        "qemu-aarch64 missing".into(),
                    ),
                );
                continue;
            }
            match measure(bench, engine, &root, &rox, runs, &meter) {
                Ok(samples) => {
                    let units = resolve_units(bench, &samples[0].stdout);
                    let normalized = normalize_output(&samples[0].stdout);
                    let mismatch = reference.as_ref().is_some_and(|(code, text)| {
                        *code != samples[0].code || *text != normalized
                    });
                    match &reference {
                        None => reference = Some((samples[0].code, normalized.clone())),
                        Some((code, text)) if mismatch => {
                            crc_failures += 1;
                            eprintln!(
                                "CRC MISMATCH {} / {} / {}:\n{}",
                                bench.group,
                                bench.name,
                                engine.name(),
                                first_difference(text, &normalized)
                            );
                            bench_rows.insert(
                                engine,
                                Row::failed(
                                    bench.group,
                                    bench.name,
                                    engine,
                                    bench.unit,
                                    format!(
                                        "output differs from the reference (exit {} vs {})",
                                        samples[0].code, code
                                    ),
                                ),
                            );
                            continue;
                        }
                        Some(_) => {}
                    }
                    let mut durations: Vec<Duration> =
                        samples.iter().map(|sample| sample.elapsed).collect();
                    let mut cycles: Vec<u64> = samples.iter().map(|sample| sample.cycles).collect();
                    durations.sort_unstable();
                    cycles.sort_unstable();
                    let median = durations[durations.len() / 2];
                    let min = durations[0];
                    let median_cycles = cycles[cycles.len() / 2];
                    let status = if samples.iter().any(|sample| sample.code != samples[0].code) {
                        Status::Failed("exit status changed between runs".into())
                    } else if samples
                        .iter()
                        .any(|sample| normalize_output(&sample.stdout) != normalized)
                    {
                        Status::Failed("output changed between runs".into())
                    } else {
                        Status::Ok
                    };
                    bench_rows.insert(
                        engine,
                        Row {
                            group: bench.group,
                            bench: bench.name,
                            engine,
                            unit: bench.unit,
                            units,
                            median: Some(median),
                            min: Some(min),
                            cycles: Some(median_cycles),
                            status,
                        },
                    );
                }
                Err(error) => {
                    bench_rows.insert(
                        engine,
                        Row::failed(bench.group, bench.name, engine, bench.unit, error),
                    );
                }
            }
        }

        for engine in ENGINES {
            if let Some(row) = bench_rows.remove(&engine) {
                if row.status.is_failed() {
                    failures.push(format!(
                        "{} / {} / {}: {}",
                        bench.group,
                        bench.name,
                        engine.name(),
                        row.status.detail()
                    ));
                }
                rows.push(row);
            }
        }
    }

    if groups.contains(&"boot") {
        // A rox boot sample is ~15-30 s and a qemu marker run is well under a second, so cap
        // the measured runs per engine even when --runs is larger; the user-mode groups still
        // get the full run count.
        let boot_rows = run_boot(&root, runs.min(3), &engines);
        for row in &boot_rows {
            if row.status.is_failed() {
                failures.push(format!(
                    "boot / {} / {}: {}",
                    row.bench,
                    row.engine.name(),
                    row.status.detail()
                ));
            }
        }
        rows.extend(boot_rows);
    }

    print_table(&rows);
    print_geomeans(&rows);
    print_retirement(&rows, &root, &coremark_iterations, qemu);
    print_syscall_rates(&rows);

    if crc_failures > 0 {
        return Err(format!(
            "{} CRC mismatch(es); the guest checksum differs between engines",
            crc_failures
        ));
    }
    if !failures.is_empty() {
        eprintln!();
        for failure in &failures {
            eprintln!("bench: {failure}");
        }
        return Err(format!("{} benchmark failure(s)", failures.len()));
    }
    Ok(())
}

fn usage() {
    println!(
        "usage: cargo xtask bench [options]\n\
\n\
  --runs N                 measured runs after one warm-up (default 5)\n\
  --groups a,b,c           coremark,sve,sme,advsimd,fork,io,syscall,boot (default all)\n\
  --engines t0,t1,t2,qemu  engines to run (default all)\n\
  --coremark-iterations N  CoreMark workload size (default 20)\n\
  --list                   benchmark names and units\n\
  --help                   this text\n\
\n\
The system-mode boot group needs testdata/images/Image + initramfs-virt and both\n\
qemu-system-aarch64 and qemu-aarch64; it reports SKIP for a missing engine or images. rox runs\n\
the S executor for exactly 150M instructions at 1/2/4 vCPUs. qemu-system-aarch64 runs the same\n\
Image + initramfs at 1/2/4 vCPUs to the boot marker (ROX_BOOT_MARKER, default\n\
\"pinctrl core: initialized pinctrl subsystem\") under ROX_QEMU_BOOT_TIMEOUT seconds (default 120). The\n\
speedup column scales qemu's marker time by 150M / its retired instructions to report the\n\
150M-instruction normalized rox/qemu ratio."
    );
}

fn option(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn parse_usize(value: &str, option: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("{option} needs a number, got {value:?}"))
}

fn selected(
    args: &[String],
    option_name: &str,
    known: &[&'static str],
) -> Result<Vec<&'static str>, String> {
    let Some(value) = option(args, option_name) else {
        return Ok(known.to_vec());
    };
    let mut out = Vec::new();
    for part in value.split(',') {
        let part = part.trim();
        let matched = known
            .iter()
            .find(|candidate| **candidate == part)
            .ok_or_else(|| {
                format!(
                    "{option_name}: unknown value {part:?}; known: {}",
                    known.join(",")
                )
            })?;
        out.push(*matched);
    }
    Ok(out)
}

fn selected_engines(args: &[String]) -> Result<Vec<Engine>, String> {
    let Some(value) = option(args, "--engines") else {
        return Ok(ENGINES.to_vec());
    };
    let mut out = Vec::new();
    for part in value.split(',') {
        let engine = match part.trim().to_ascii_lowercase().as_str() {
            "t0" => Engine::T0,
            "t1" => Engine::T1,
            "t2" => Engine::T2,
            "qemu" => Engine::Qemu,
            other => {
                return Err(format!(
                    "--engines: unknown value {other:?}; known: t0,t1,t2,qemu"
                ));
            }
        };
        out.push(engine);
    }
    Ok(out)
}

fn ensure_guests(root: &std::path::Path) -> Result<(), String> {
    let required = [
        "bench_sve",
        "bench_sme",
        "bench_advsimd",
        "bench_fork",
        "bench_fork_exec",
        "bench_exec_child",
        "bench_io",
    ];
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|name| !root.join("target/guests").join(name).is_file())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    eprintln!(
        "bench: building guest fixtures (missing: {})",
        missing.join(", ")
    );
    crate::guest_tests()
}

/// Build the syscall-rate fixtures that live outside tests/guests so they stay out of the e2e
/// sweep. They use the same freestanding flags as guest-tests: static, no libc, _start entry.
fn ensure_syscall_guests(root: &std::path::Path) -> Result<(), String> {
    const FIXTURES: [(&str, &str); 3] = [
        ("syscall_forkexec.c", "bench_syscall_forkexec"),
        ("syscall_pipe.c", "bench_syscall_pipe"),
        ("syscall_file.c", "bench_syscall_file"),
    ];
    let out_dir = root.join("target/guests");
    std::fs::create_dir_all(&out_dir)
        .map_err(|error| format!("create {}: {error}", out_dir.display()))?;
    for (source, name) in FIXTURES {
        let src = root.join("tools/bench").join(source);
        let out = out_dir.join(name);
        let status = Command::new("aarch64-linux-gnu-gcc")
            .args([
                "-nostdlib",
                "-static",
                "-O2",
                "-fno-builtin",
                "-fno-stack-protector",
                "-Wl,--build-id=none",
                "-o",
            ])
            .arg(&out)
            .arg(&src)
            .status()
            .map_err(|error| format!("spawn cross compiler for {}: {error}", src.display()))?;
        if !status.success() {
            return Err(format!("building {} failed", src.display()));
        }
    }
    Ok(())
}

fn have(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Launch one engine on one guest. One warm-up run is discarded, then 'runs' are measured.
fn measure(
    bench: &Bench,
    engine: Engine,
    root: &std::path::Path,
    rox: &std::path::Path,
    runs: usize,
    meter: &Meter,
) -> Result<Vec<Sample>, String> {
    let guest = root.join("target/guests").join(bench.guest);
    let child = root.join("target/guests/bench_exec_child");
    let mut command = if engine.is_qemu() {
        let mut command = Command::new("qemu-aarch64");
        command.arg("-cpu").arg(bench.qemu_cpu);
        command
    } else {
        let mut command = Command::new(rox);
        command.arg("run");
        if let Some(persona) = bench.persona {
            command.arg(format!("--persona={persona}"));
        }
        command
    };
    command.arg(&guest);
    if bench.needs_child {
        command.arg(&child);
    }
    command.current_dir(root);
    for name in [
        "ROX_JIT",
        "ROX_JIT_VERBOSE",
        "ROX_ENGINE",
        "ROX_T2",
        "ROX_T2_VERBOSE",
        "ROX_AOT_CACHE",
        "ROX_AOT_DUMP",
        "ROX_SVE_VL",
        "ROX_PERSONA",
        "ROX_CPU",
    ] {
        command.env_remove(name);
    }
    // Measure the translator, not the on-disk code cache that rox keeps by default.
    command.env("ROX_CODE_CACHE", "0");
    match engine {
        Engine::Qemu => {}
        Engine::T0 => {
            command.env("ROX_ENGINE", "interp");
        }
        Engine::T1 => {
            command.env("ROX_JIT", "1");
        }
        Engine::T2 => {
            command.env("ROX_T2", "1");
        }
    }

    let warmup = execute(&mut command, bench.timeout)?;
    if warmup.code != 0 {
        return Err(format!(
            "warm-up exited {}: {}",
            warmup.code,
            warmup.stderr.trim()
        ));
    }
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        samples.push(execute(&mut command, bench.timeout)?);
    }
    if samples.iter().all(|sample| sample.cycles == 0) && meter.hz > 0.0 {
        // No direct TSC (non-x86 host): derive ticks from wall time.
        for sample in &mut samples {
            sample.cycles = meter.ticks(sample.elapsed);
        }
    }
    Ok(samples)
}

fn execute(command: &mut Command, timeout: Duration) -> Result<Sample, String> {
    let start = Instant::now();
    let begin = tsc();
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("spawn: {error}"))?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut stderr = child.stderr.take().expect("piped stderr");
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let _ = stdout.read_to_end(&mut out);
        let _ = stderr.read_to_end(&mut err);
        let _ = sender.send((out, err));
    });

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => return Err(format!("wait: {error}")),
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("timed out after {:.0}s", timeout.as_secs_f64()));
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let elapsed = start.elapsed();
    let end = tsc();
    let (out, err) = receiver
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| "reader thread did not finish".to_string())?;
    Ok(Sample {
        elapsed,
        cycles: end.wrapping_sub(begin),
        stdout: String::from_utf8_lossy(&out).into_owned(),
        stderr: String::from_utf8_lossy(&err).into_owned(),
        code: status.code().unwrap_or(-1),
    })
}

/// Drop lines that legitimately vary between an interpreted and a native run.
fn normalize_output(text: &str) -> String {
    let mut kept = String::new();
    for line in text.lines() {
        if line.starts_with("Total ticks")
            || line.starts_with("Total time (secs)")
            || line.starts_with("Iterations/Sec")
        {
            continue;
        }
        kept.push_str(line);
        kept.push('\n');
    }
    kept
}

fn resolve_units(bench: &Bench, stdout: &str) -> Option<u64> {
    match bench.units {
        Units::Fixed(units) => Some(units),
        Units::CoremarkIterations => parse_coremark_iterations(stdout),
    }
}

fn parse_coremark_iterations(stdout: &str) -> Option<u64> {
    stdout.lines().find_map(|line| {
        let line = line.trim();
        let value = line.strip_prefix("Iterations")?;
        let value = value.trim_start_matches(|ch: char| ch == ':' || ch.is_whitespace());
        value.split_whitespace().next()?.parse().ok()
    })
}

fn first_difference(expected: &str, actual: &str) -> String {
    for (index, (left, right)) in expected.lines().zip(actual.lines()).enumerate() {
        if left != right {
            return format!("line {}: expected {:?}, got {:?}", index + 1, left, right);
        }
    }
    format!(
        "expected {} line(s), got {} line(s)",
        expected.lines().count(),
        actual.lines().count()
    )
}

#[derive(Clone, Copy, Debug)]
struct SmpBootSample {
    executed: u64,
    wall: Duration,
    online: u32,
}

#[derive(Clone, Copy, Debug)]
struct QemuBoot {
    wall: Duration,
    instructions: u64,
}

/// Stable table name for a boot vCPU configuration. The name, not just the engine, identifies
/// the series so the ordinary per-benchmark speedup lookup finds the matching qemu row.
fn boot_name(cpus: u32) -> &'static str {
    match cpus {
        1 => "alpine-boot-1",
        2 => "alpine-boot-2",
        4 => "alpine-boot-4",
        _ => "alpine-boot",
    }
}

fn run_boot(root: &std::path::Path, runs: usize, engines: &[Engine]) -> Vec<Row> {
    let selected: Vec<Engine> = [Engine::T0, Engine::T1, Engine::Qemu]
        .into_iter()
        .filter(|engine| engines.contains(engine))
        .collect();
    if selected.is_empty() {
        return Vec::new();
    }
    let image = root.join("testdata/images/Image");
    let initrd = root.join("testdata/images/initramfs-virt");
    if !image.is_file() || !initrd.is_file() {
        return boot_skip_rows(&selected, "testdata/images/Image or initramfs-virt missing");
    }

    let qemu_present = have("qemu-system-aarch64");
    let marker = std::env::var("ROX_BOOT_MARKER").unwrap_or_else(|_| BOOT_MARKER.into());
    let timeout = std::env::var("ROX_QEMU_BOOT_TIMEOUT")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|seconds| *seconds > 0)
        .map(Duration::from_secs)
        .unwrap_or(BOOT_TIMEOUT);
    // qemu reaches the marker in under a second, so it can afford more samples than the
    // 150M-instruction rox runs.
    let qemu_runs = runs.min(3);
    let rox_repeat = runs.min(2);

    let mut qemu_results: BTreeMap<u32, Result<Vec<QemuBoot>, String>> = BTreeMap::new();
    if selected.contains(&Engine::Qemu) && qemu_present {
        for cpus in BOOT_CPUS {
            let mut samples = Vec::with_capacity(qemu_runs);
            let mut failure = None;
            for _ in 0..qemu_runs {
                match measure_qemu_boot(root, &image, &initrd, cpus, &marker, timeout) {
                    Ok(sample) => samples.push(sample),
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            qemu_results.insert(
                cpus,
                match failure {
                    Some(error) => Err(error),
                    None => Ok(samples),
                },
            );
        }
    }

    // T0 is the interpreter; the T1 row is the opt-in system JIT (`ROX_SYSTEM_JIT=1`) on the
    // same cooperative machine and the same 150M budget.
    let mut rox_results: BTreeMap<(Engine, u32), Result<Vec<SmpBootSample>, String>> =
        BTreeMap::new();
    for engine in [Engine::T0, Engine::T1] {
        if !selected.contains(&engine) {
            continue;
        }
        match measure_rox_boot(root, &image, &initrd, rox_repeat, engine == Engine::T1) {
            Ok(samples) => {
                for cpus in BOOT_CPUS {
                    match samples.get(&cpus) {
                        Some(found) if !found.is_empty() => {
                            rox_results.insert((engine, cpus), Ok(found.clone()));
                        }
                        _ => {
                            rox_results.insert(
                                (engine, cpus),
                                Err(format!("smp_bench reported no {cpus}-vCPU row")),
                            );
                        }
                    }
                }
            }
            Err(error) => {
                for cpus in BOOT_CPUS {
                    rox_results.insert((engine, cpus), Err(error.clone()));
                }
            }
        }
    }

    let mut rows = Vec::new();
    for cpus in BOOT_CPUS {
        let bench = boot_name(cpus);
        for engine in [Engine::T0, Engine::T1] {
            if !selected.contains(&engine) {
                continue;
            }
            let row = match rox_results.remove(&(engine, cpus)) {
                Some(Ok(samples)) => rox_boot_row(bench, cpus, engine, &samples),
                Some(Err(error)) => Row::failed("boot", bench, engine, "insn", error),
                None => Row::failed("boot", bench, engine, "insn", "no rox sample".into()),
            };
            rows.push(row);
        }
        if selected.contains(&Engine::Qemu) {
            let row = if !qemu_present {
                Row::skipped(
                    "boot",
                    bench,
                    Engine::Qemu,
                    "insn",
                    "qemu-system-aarch64 missing".into(),
                )
            } else {
                match qemu_results.remove(&cpus) {
                    Some(Ok(samples)) => qemu_boot_row(bench, &samples),
                    Some(Err(error)) => Row::failed("boot", bench, Engine::Qemu, "insn", error),
                    None => {
                        Row::failed("boot", bench, Engine::Qemu, "insn", "no qemu sample".into())
                    }
                }
            };
            rows.push(row);
        }
    }
    rows
}

fn boot_skip_rows(engines: &[Engine], reason: &str) -> Vec<Row> {
    let mut rows = Vec::new();
    for cpus in BOOT_CPUS {
        for engine in engines {
            rows.push(Row::skipped(
                "boot",
                boot_name(cpus),
                *engine,
                "insn",
                reason.into(),
            ));
        }
    }
    rows
}

fn rox_boot_row(bench: &'static str, cpus: u32, engine: Engine, samples: &[SmpBootSample]) -> Row {
    let mut durations: Vec<Duration> = samples.iter().map(|sample| sample.wall).collect();
    durations.sort_unstable();
    let mut executed: Vec<u64> = samples.iter().map(|sample| sample.executed).collect();
    executed.sort_unstable();
    let units = executed[executed.len() / 2];
    let status = if units != BOOT_BUDGET {
        Status::Failed(format!(
            "expected {BOOT_BUDGET} executed instructions, got {units}"
        ))
    } else if samples.iter().any(|sample| sample.online != cpus) {
        Status::Failed(format!(
            "only {} of {cpus} vCPUs came online",
            samples
                .iter()
                .map(|sample| sample.online)
                .min()
                .unwrap_or(0)
        ))
    } else {
        Status::Ok
    };
    Row {
        group: "boot",
        bench,
        engine,
        unit: "insn",
        units: Some(units),
        median: Some(durations[durations.len() / 2]),
        min: Some(durations[0]),
        cycles: None,
        status,
    }
}

fn qemu_boot_row(bench: &'static str, samples: &[QemuBoot]) -> Row {
    let mut durations: Vec<Duration> = samples.iter().map(|sample| sample.wall).collect();
    durations.sort_unstable();
    let mut instructions: Vec<u64> = samples.iter().map(|sample| sample.instructions).collect();
    instructions.sort_unstable();
    let units = instructions[instructions.len() / 2];
    Row {
        group: "boot",
        bench,
        engine: Engine::Qemu,
        unit: "insn",
        units: (units > 0).then_some(units),
        median: Some(durations[durations.len() / 2]),
        min: Some(durations[0]),
        cycles: None,
        status: Status::Ok,
    }
}

/// Run the existing smp_bench example in its Linux workload. It reports the exact executed
/// instruction count and the wall time of Machine::run for each vCPU count, which is the
/// same S-executor work that the old cargo-test boot row measured, without the test harness
/// wall time.
fn measure_rox_boot(
    root: &std::path::Path,
    image: &std::path::Path,
    initrd: &std::path::Path,
    repeat: usize,
    jit: bool,
) -> Result<BTreeMap<u32, Vec<SmpBootSample>>, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(cargo);
    command
        .current_dir(root)
        .args(["run", "-q", "-p", "rox-system", "--example", "smp_bench"])
        .env("ROX_SMP_BENCH_WORKLOAD", "linux")
        .env("ROX_SMP_BENCH_CPUS", "1,2,4")
        .env("ROX_SMP_BENCH_MODES", "cooperative")
        .env("ROX_SMP_BENCH_REPEAT", repeat.max(1).to_string())
        .env("ROX_SMP_BENCH_BUDGET", BOOT_BUDGET.to_string())
        .env("ROX_SMP_BENCH_IMAGE", image)
        .env("ROX_SMP_BENCH_INITRD", initrd)
        .env("ROX_SMP_BENCH_CMDLINE", BOOT_CMDLINE);
    for name in [
        "ROX_SYSTEM_JIT",
        "ROX_SYSTEM_JIT_FREE_CHAIN",
        "ROX_SMP_QUANTUM",
        "ROX_SYSTEM_JIT_NO_NATIVE",
        "ROX_SYSTEM_JIT_CACHE_MB",
        "ROX_SYSTEM_JIT_REFUSALS",
        "ROX_SMP_PARALLEL",
        "ROX_SMP_PARALLEL_QUANTUM",
        "ROX_SMP_PARALLEL_LINUX",
        "ROX_ACPI",
        "ROX_BOOT_DIAG",
        "ROX_BOOT_BUDGET",
    ] {
        command.env_remove(name);
    }
    if jit {
        command.env("ROX_SYSTEM_JIT", "1");
    }
    let sample = execute(&mut command, Duration::from_secs(900))?;
    if sample.code != 0 {
        return Err(format!(
            "smp_bench exited {}: {}",
            sample.code,
            sample.stderr.trim()
        ));
    }
    let parsed = parse_smp_bench_linux(&sample.stdout);
    if parsed.is_empty() {
        return Err(format!(
            "could not parse smp_bench output: {}",
            sample.stdout.trim()
        ));
    }
    Ok(parsed)
}

fn parse_smp_bench_linux(text: &str) -> BTreeMap<u32, Vec<SmpBootSample>> {
    let mut samples: BTreeMap<u32, Vec<SmpBootSample>> = BTreeMap::new();
    for line in text.lines() {
        let columns: Vec<&str> = line.split_whitespace().collect();
        if columns.len() < 10 || columns[1] != "cooperative" {
            continue;
        }
        let Ok(cpus) = columns[0].parse::<u32>() else {
            continue;
        };
        let Ok(executed) = columns[3].parse::<u64>() else {
            continue;
        };
        let Ok(wall) = columns[4].parse::<f64>() else {
            continue;
        };
        let Ok(online) = columns[9].parse::<u32>() else {
            continue;
        };
        if !wall.is_finite() || wall <= 0.0 {
            continue;
        }
        samples.entry(cpus).or_default().push(SmpBootSample {
            executed,
            wall: Duration::from_secs_f64(wall),
            online,
        });
    }
    samples
}

/// Boot qemu-system-aarch64 until the marker appears, under a hard wall-time bound. QEMU is
/// started paused with -icount shift=0,align=off,sleep=off; the measured interval starts at
/// cont, and query-replay supplies the exact retired-instruction count for the interval.
fn measure_qemu_boot(
    root: &std::path::Path,
    image: &std::path::Path,
    initrd: &std::path::Path,
    cpus: u32,
    marker: &str,
    timeout: Duration,
) -> Result<QemuBoot, String> {
    let serial =
        std::env::temp_dir().join(format!("rox-bench-qemu-{}-{cpus}.log", std::process::id()));
    let _ = std::fs::remove_file(&serial);
    let mut child = Command::new("qemu-system-aarch64")
        .arg("-M")
        .arg("virt,gic-version=3")
        .arg("-cpu")
        .arg("max")
        .arg("-smp")
        .arg(cpus.to_string())
        .arg("-m")
        .arg("512M")
        .arg("-kernel")
        .arg(image)
        .arg("-initrd")
        .arg(initrd)
        .arg("-append")
        .arg(BOOT_CMDLINE)
        .args(["-display", "none", "-no-reboot", "-S"])
        .arg("-serial")
        .arg(format!("file:{}", serial.display()))
        .args(["-icount", "shift=0,align=off,sleep=off", "-qmp", "stdio"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("spawn qemu-system-aarch64: {error}"))?;
    let result = qemu_boot_session(&mut child, &serial, marker, timeout);
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(&serial);
    result
}

fn qemu_boot_session(
    child: &mut std::process::Child,
    serial: &std::path::Path,
    marker: &str,
    timeout: Duration,
) -> Result<QemuBoot, String> {
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "qemu stdin unavailable".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "qemu stdout unavailable".to_string())?;
    let mut reader = BufReader::new(stdout);
    qmp_greeting(&mut reader)?;
    qmp_command(&mut stdin, &mut reader, "qmp_capabilities")?;
    // The baseline is zero with -S; querying it also proves query-replay is available before
    // the measured interval starts.
    let _ = qmp_command(&mut stdin, &mut reader, "query-replay");
    let start = Instant::now();
    qmp_command(&mut stdin, &mut reader, "cont")?;
    loop {
        if marker_present(serial, marker) {
            let wall = start.elapsed();
            let instructions = qmp_command(&mut stdin, &mut reader, "query-replay")
                .ok()
                .and_then(|line| parse_qmp_icount(&line))
                .unwrap_or(0);
            return Ok(QemuBoot { wall, instructions });
        }
        if let Some(status) = child
            .try_wait()
            .map_err(|error| format!("qemu wait: {error}"))?
        {
            return Err(format!(
                "qemu exited ({status}) before {marker:?}; console tail: {}",
                serial_tail(serial)
            ));
        }
        if start.elapsed() > timeout {
            return Err(format!(
                "qemu did not reach {marker:?} within {:.0}s; console tail: {}",
                timeout.as_secs_f64(),
                serial_tail(serial)
            ));
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn qmp_greeting(reader: &mut impl BufRead) -> Result<(), String> {
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|error| format!("qemu QMP read: {error}"))?;
        if read == 0 {
            return Err("qemu QMP closed before the greeting".into());
        }
        if line.contains("\"QMP\"") {
            return Ok(());
        }
    }
}

fn qmp_command(
    stdin: &mut impl Write,
    reader: &mut impl BufRead,
    command: &str,
) -> Result<String, String> {
    writeln!(stdin, "{{\"execute\":\"{command}\"}}")
        .and_then(|_| stdin.flush())
        .map_err(|error| format!("qemu QMP write: {error}"))?;
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|error| format!("qemu QMP read: {error}"))?;
        if read == 0 {
            return Err("qemu QMP closed".into());
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.contains("\"error\"") {
            return Err(format!("qemu QMP error: {line}"));
        }
        if line.contains("\"return\"") {
            return Ok(line.to_string());
        }
    }
}

fn parse_qmp_icount(line: &str) -> Option<u64> {
    let start = line.find("\"icount\"")? + "\"icount\"".len();
    let rest = line[start..].trim_start().strip_prefix(':')?.trim_start();
    let digits: String = rest
        .chars()
        .take_while(|character| character.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn marker_present(path: &std::path::Path, marker: &str) -> bool {
    std::fs::read(path)
        .map(|bytes| String::from_utf8_lossy(&bytes).contains(marker))
        .unwrap_or(false)
}

fn serial_tail(path: &std::path::Path) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return "unavailable".into();
    };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().rev().take(8).collect();
    lines.into_iter().rev().collect::<Vec<&str>>().join(" | ")
}

fn print_table(rows: &[Row]) {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<9} {:<15} {:<6} {:<6} {:>10} {:>9} {:>9} {:>9} {:>8} {:<6}",
        "group",
        "benchmark",
        "engine",
        "unit",
        "median ms",
        "min ms",
        "Kunit/s",
        "cyc/unit",
        "speedup",
        "status"
    );
    let mut last_group = "";
    for row in rows {
        if row.group != last_group && !last_group.is_empty() {
            let _ = writeln!(out, "{}", "-".repeat(97));
        }
        last_group = row.group;
        let median = row
            .median
            .map(|value| format!("{:.2}", value.as_secs_f64() * 1e3))
            .unwrap_or_else(|| "-".into());
        let min = row
            .min
            .map(|value| format!("{:.2}", value.as_secs_f64() * 1e3))
            .unwrap_or_else(|| "-".into());
        let rate = row.rate().map(format_metric).unwrap_or_else(|| "-".into());
        let cyc = row
            .cycles_per_unit()
            .map(format_metric)
            .unwrap_or_else(|| "-".into());
        let speedup = speedup(rows, row);
        let status = row.status.label();
        let _ = writeln!(
            out,
            "{:<9} {:<15} {:<6} {:<6} {:>10} {:>9} {:>9} {:>9} {:>8} {:<6}",
            row.group,
            row.bench,
            row.engine.name(),
            row.unit,
            median,
            min,
            rate,
            cyc,
            speedup,
            status
        );
    }
    print!("{out}");
    let mut boot = false;
    for row in rows {
        if !row.status.is_ok() {
            println!(
                "note {} / {} / {}: {}",
                row.group,
                row.bench,
                row.engine.name(),
                row.status.detail()
            );
        }
        if row.group == "boot" {
            boot = true;
            if row.engine == Engine::Qemu && row.status.is_ok() {
                match (row.units, row.median) {
                    (Some(units), Some(median)) => println!(
                        "note boot / {} / qemu: {units} retired instructions to the marker in {:.2} ms",
                        row.bench,
                        median.as_secs_f64() * 1e3
                    ),
                    _ => println!(
                        "note boot / {} / qemu: query-replay did not report an instruction count; the 150M-normalized ratio is unavailable",
                        row.bench
                    ),
                }
            }
        }
    }
    if boot {
        println!(
            "note boot: rox runs exactly {BOOT_BUDGET} retired instructions; qemu runs to {:?}; speedup scales the qemu median by {BOOT_BUDGET}/qemu-instructions",
            std::env::var("ROX_BOOT_MARKER").unwrap_or_else(|_| BOOT_MARKER.into())
        );
    }
}

/// Fixed-width metric formatting: small values keep three decimals, huge cycle counts switch to
/// scientific notation so the table stays aligned.
fn format_metric(value: f64) -> String {
    if value >= 1e6 {
        format!("{value:.3e}")
    } else if value >= 1e4 {
        format!("{value:.0}")
    } else if value >= 1.0 {
        format!("{value:.2}")
    } else {
        format!("{value:.3}")
    }
}

/// The qemu median divided by this row's median. The boot group is special: qemu stops at
/// the boot marker after a different number of instructions, so its time is first scaled to
/// the row's instruction budget (150M for rox) using the qemu icount for that marker run.
fn speedup_ratio(rows: &[Row], row: &Row) -> Option<f64> {
    if !row.status.is_ok() || row.engine == Engine::Qemu {
        return None;
    }
    let reference = rows.iter().find(|candidate| {
        candidate.group == row.group
            && candidate.bench == row.bench
            && candidate.engine == Engine::Qemu
            && candidate.status.is_ok()
    })?;
    let reference_median = reference.median?;
    let median = row.median?;
    if median.is_zero() {
        return None;
    }
    let mut reference_secs = reference_median.as_secs_f64();
    if row.group == "boot" {
        let reference_units = reference.units? as f64;
        let row_units = row.units? as f64;
        if reference_units <= 0.0 || row_units <= 0.0 {
            return None;
        }
        reference_secs *= row_units / reference_units;
    }
    Some(reference_secs / median.as_secs_f64())
}

fn speedup(rows: &[Row], row: &Row) -> String {
    if !row.status.is_ok() {
        return "-".into();
    }
    if row.engine == Engine::Qemu {
        return "1.00x".into();
    }
    let Some(value) = speedup_ratio(rows, row) else {
        return "-".into();
    };
    if value >= 1.0 {
        format!("{value:.2}x")
    } else {
        format!("{value:.3}x")
    }
}

fn print_geomeans(rows: &[Row]) {
    let mut groups: Vec<&str> = rows.iter().map(|row| row.group).collect();
    groups.sort_unstable();
    groups.dedup();
    let mut table = String::new();
    let _ = writeln!(
        table,
        "\n{:<9} {:>10} {:>10} {:>10}",
        "group", "T0/qemu", "T1/qemu", "T2/qemu"
    );
    let mut any = false;
    for group in groups {
        let mut values: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for bench in rows.iter().filter(|row| row.group == group) {
            let Some(value) = speedup_ratio(rows, bench) else {
                continue;
            };
            match bench.engine {
                Engine::T0 => values[0].push(value),
                Engine::T1 => values[1].push(value),
                Engine::T2 => values[2].push(value),
                Engine::Qemu => {}
            }
        }
        if values.iter().all(Vec::is_empty) {
            continue;
        }
        any = true;
        let format = |values: &[f64]| {
            if values.is_empty() {
                "-".to_string()
            } else {
                format!("{:.2}x", geomean(values))
            }
        };
        let _ = writeln!(
            table,
            "{:<9} {:>10} {:>10} {:>10}",
            group,
            format(&values[0]),
            format(&values[1]),
            format(&values[2])
        );
    }
    if any {
        print!("{table}");
    }
}

fn geomean(values: &[f64]) -> f64 {
    let product: f64 = values.iter().map(|value| value.ln()).sum();
    (product / values.len() as f64).exp()
}

/// Format a per-second count with thousands separators. The header of each report names the
/// unit, so the table itself stays narrow.
fn format_count(value: f64) -> String {
    let digits = format!("{:.0}", value.round().max(0.0));
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn insn_per_second(instructions: u64, median: Duration) -> Option<f64> {
    let secs = median.as_secs_f64();
    (secs > 0.0).then(|| instructions as f64 / secs)
}

/// Guest instructions retired by CoreMark, measured once with QEMU in one-instruction-per-TB
/// mode. With one guest instruction per translation block and chaining disabled, QEMU logs one
/// "Trace" line per retired instruction. The tier runs execute the same architectural stream
/// (the CRC gate checks their output), so one count covers all of them.
fn count_coremark_instructions(
    root: &std::path::Path,
    guest: &std::path::Path,
) -> Result<u64, String> {
    let mut child = Command::new("qemu-aarch64")
        .args(["-cpu", "max", "-one-insn-per-tb", "-d", "exec,nochain"])
        .arg(guest)
        .current_dir(root)
        .env_remove("QEMU_LOG")
        .env_remove("QEMU_LOG_FILENAME")
        .env_remove("QEMU_ONE_INSN_PER_TB")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("spawn qemu-aarch64 trace: {error}"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "qemu trace stderr unavailable".to_string())?;
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut line = Vec::new();
        let mut count = 0u64;
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if line.starts_with(b"Trace ") {
                        count += 1;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = sender.send(count);
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => return Err(format!("qemu trace wait: {error}")),
        }
        if start.elapsed() > TRACE_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "qemu trace timed out after {:.0}s",
                TRACE_TIMEOUT.as_secs_f64()
            ));
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let count = receiver
        .recv_timeout(Duration::from_secs(30))
        .map_err(|_| "qemu trace reader did not finish".to_string())?;
    if !status.success() {
        return Err(format!("qemu trace exited {status}"));
    }
    if count == 0 {
        return Err("qemu trace emitted no Trace lines".into());
    }
    Ok(count)
}

/// Print CoreMark's guest retirement rate for each measured tier and the P1 T1 pass/fail.
fn print_retirement(rows: &[Row], root: &std::path::Path, iterations: &str, qemu: bool) {
    let coremark: BTreeMap<Engine, &Row> = rows
        .iter()
        .filter(|row| {
            row.group == "coremark"
                && row.bench == "coremark"
                && row.status.is_ok()
                && row.median.is_some()
        })
        .map(|row| (row.engine, row))
        .collect();
    if ![Engine::T0, Engine::T1, Engine::T2]
        .into_iter()
        .any(|engine| coremark.contains_key(&engine))
    {
        return;
    }
    println!();
    println!("retirement rate (CoreMark, {iterations} iterations)");
    if !qemu {
        println!(
            "note retirement: qemu-aarch64 is missing, so the guest instruction count cannot be measured; insn/s is not reported"
        );
        return;
    }
    let guest = root.join("target/guests/coremark");
    let instructions = match count_coremark_instructions(root, &guest) {
        Ok(count) => count,
        Err(error) => {
            println!("note retirement: guest instruction count unavailable: {error}");
            return;
        }
    };
    println!(
        "guest instructions executed: {} (whole process, measured with qemu-aarch64 -one-insn-per-tb -d exec,nochain; CoreMark is single-threaded, so this is per core)",
        format_count(instructions as f64)
    );
    println!(
        "{:<6} {:>10} {:>18} {:<8}",
        "engine", "median ms", "insn/s/core", "P1 >=5M"
    );
    for engine in [Engine::T0, Engine::T1, Engine::T2, Engine::Qemu] {
        let Some(row) = coremark.get(&engine) else {
            continue;
        };
        let Some(median) = row.median else {
            continue;
        };
        let Some(rate) = insn_per_second(instructions, median) else {
            continue;
        };
        let verdict = match engine {
            Engine::T1 if rate >= P1_T1_INSN_PER_SEC => "PASS",
            Engine::T1 => "FAIL",
            _ => "-",
        };
        println!(
            "{:<6} {:>10.2} {:>18} {:<8}",
            engine.name(),
            median.as_secs_f64() * 1e3,
            format_count(rate),
            verdict
        );
    }
    match coremark.get(&Engine::T1).and_then(|row| row.median) {
        Some(median) => {
            let rate = insn_per_second(instructions, median).unwrap_or(0.0);
            println!(
                "P1 gate T1 guest retirement: {} insn/s/core vs {} insn/s/core: {} ({:.2}x)",
                format_count(rate),
                format_count(P1_T1_INSN_PER_SEC),
                if rate >= P1_T1_INSN_PER_SEC {
                    "PASS"
                } else {
                    "FAIL"
                },
                rate / P1_T1_INSN_PER_SEC
            );
        }
        None => println!("P1 gate T1 guest retirement: NOT MEASURED (no T1 row)"),
    }
}

/// Print the syscall group as calls per second, which is the unit the LTP-style criterion is
/// stated in.
fn print_syscall_rates(rows: &[Row]) {
    let mut benches: Vec<&'static str> = Vec::new();
    for row in rows.iter().filter(|row| row.group == "syscall") {
        if !benches.contains(&row.bench) {
            benches.push(row.bench);
        }
    }
    if benches.is_empty() {
        return;
    }
    println!();
    println!("syscall rate (guest syscall entries per second)");
    println!(
        "{:<18} {:>7} {:>14} {:>14} {:>14} {:>14} {:>9}",
        "benchmark", "calls", "T0", "T1", "T2", "qemu", "T1/qemu"
    );
    for bench in benches {
        let mut by_engine: BTreeMap<Engine, &Row> = BTreeMap::new();
        for row in rows
            .iter()
            .filter(|row| row.group == "syscall" && row.bench == bench)
        {
            by_engine.insert(row.engine, row);
        }
        let calls = by_engine.values().find_map(|row| row.units).unwrap_or(0);
        let rate = |engine: Engine| {
            by_engine
                .get(&engine)
                .filter(|row| row.status.is_ok())
                .and_then(|row| row.per_second())
                .map(format_count)
                .unwrap_or_else(|| "-".into())
        };
        let t1 = by_engine
            .get(&Engine::T1)
            .filter(|row| row.status.is_ok())
            .and_then(|row| row.per_second());
        let reference = by_engine
            .get(&Engine::Qemu)
            .filter(|row| row.status.is_ok())
            .and_then(|row| row.per_second());
        let ratio = match (t1, reference) {
            (Some(t1), Some(reference)) if reference > 0.0 => {
                format!("{:.2}x", t1 / reference)
            }
            _ => "-".into(),
        };
        println!(
            "{:<18} {:>7} {:>14} {:>14} {:>14} {:>14} {:>9}",
            bench,
            calls,
            rate(Engine::T0),
            rate(Engine::T1),
            rate(Engine::T2),
            rate(Engine::Qemu),
            ratio
        );
    }
    println!(
        "note syscall: fork-exec call = clone + execve + child exit_group + wait4; pipe round = two writes and two reads; open-read-write loop = openat + read + close + write"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_min_ignore_order() {
        let mut values = [
            Duration::from_millis(9),
            Duration::from_millis(1),
            Duration::from_millis(5),
            Duration::from_millis(3),
            Duration::from_millis(7),
        ];
        values.sort_unstable();
        assert_eq!(values[0], Duration::from_millis(1));
        assert_eq!(values[values.len() / 2], Duration::from_millis(5));
    }

    #[test]
    fn normalization_drops_only_timing_lines() {
        let text = "CoreMark Size    : 666\nTotal ticks      : 193\nTotal time (secs): 0\n\
[0]crcfinal      : 0x4983\nIterations/Sec   : 10\n";
        let normalized = normalize_output(text);
        assert!(normalized.contains("CoreMark Size"));
        assert!(normalized.contains("0x4983"));
        assert!(!normalized.contains("Total ticks"));
        assert!(!normalized.contains("Total time"));
        assert!(!normalized.contains("Iterations/Sec"));
    }

    #[test]
    fn coremark_iterations_are_parsed() {
        assert_eq!(
            parse_coremark_iterations("Iterations       : 200\n"),
            Some(200)
        );
        assert_eq!(parse_coremark_iterations("no counter here\n"), None);
    }

    #[test]
    fn smp_bench_linux_rows_are_parsed() {
        let text = "smp_bench budget=150000000 repeat=1 image=/x/Image\n\
cpus   mode         run    executed     wall_s    cpu_s       util    MIPS  out_len online  pcs\n\
1      cooperative  1     150000000     26.775   28.620       1.07    5.60     7691      1  [1]\n\
2      cooperative  1     150000000     17.793   19.000       1.07    8.43     7260      2  [1, 2]\n\
4      cooperative  2     150000000     14.774   15.860       1.07   10.15     7051      4  [1, 2, 3, 4]\n";
        let map = parse_smp_bench_linux(text);
        assert_eq!(map.len(), 3);
        assert_eq!(map[&1][0].executed, BOOT_BUDGET);
        assert_eq!(map[&1][0].online, 1);
        assert_eq!(map[&2][0].online, 2);
        assert_eq!(map[&4].len(), 1);
        assert_eq!(map[&4][0].wall, Duration::from_secs_f64(14.774));
    }

    #[test]
    fn qmp_replay_icount_is_parsed() {
        assert_eq!(
            parse_qmp_icount("{\"return\": {\"icount\": 77594558, \"mode\": \"none\"}}"),
            Some(77_594_558)
        );
        assert_eq!(parse_qmp_icount("{\"return\": {}}"), None);
        assert_eq!(parse_qmp_icount("{\"error\": {\"class\": \"x\"}}"), None);
    }

    #[test]
    fn boot_names_identify_the_vcpu_count() {
        assert_eq!(boot_name(1), "alpine-boot-1");
        assert_eq!(boot_name(2), "alpine-boot-2");
        assert_eq!(boot_name(4), "alpine-boot-4");
        assert_ne!(boot_name(1), boot_name(2));
    }

    #[test]
    fn boot_skips_cover_every_cpu_and_engine() {
        let rows = boot_skip_rows(&[Engine::T0, Engine::Qemu], "missing");
        assert_eq!(rows.len(), BOOT_CPUS.len() * 2);
        for row in rows {
            assert_eq!(row.group, "boot");
            assert_eq!(row.status, Status::Skipped("missing".into()));
            assert!(row.median.is_none() && row.units.is_none());
        }
    }

    #[test]
    fn boot_speedup_normalizes_qemu_to_the_rox_budget() {
        let rows = vec![
            Row {
                group: "boot",
                bench: "alpine-boot-1",
                engine: Engine::Qemu,
                unit: "insn",
                units: Some(75_000_000),
                median: Some(Duration::from_secs(1)),
                min: Some(Duration::from_secs(1)),
                cycles: None,
                status: Status::Ok,
            },
            Row {
                group: "boot",
                bench: "alpine-boot-1",
                engine: Engine::T0,
                unit: "insn",
                units: Some(BOOT_BUDGET),
                median: Some(Duration::from_secs(3)),
                min: Some(Duration::from_secs(3)),
                cycles: None,
                status: Status::Ok,
            },
        ];
        // qemu's 1 s for 75M instructions scales to 2 s for 150M, so rox is 3/2 slower.
        let ratio = speedup_ratio(&rows, &rows[1]).unwrap();
        assert!((ratio - 2.0 / 3.0).abs() < 1e-9);
        assert_eq!(speedup(&rows, &rows[1]), "0.667x");
        assert_eq!(speedup(&rows, &rows[0]), "1.00x");
    }

    #[test]
    fn rates_and_cycles_per_unit_are_consistent() {
        let row = Row {
            group: "io",
            bench: "pipe",
            engine: Engine::T0,
            unit: "round",
            units: Some(5000),
            median: Some(Duration::from_millis(50)),
            min: Some(Duration::from_millis(40)),
            cycles: Some(200_000),
            status: Status::Ok,
        };
        assert!((row.rate().unwrap() - 100.0).abs() < 1e-9);
        assert_eq!(row.cycles_per_unit(), Some(40.0));
    }

    #[test]
    fn speedup_is_relative_to_qemu() {
        let rows = vec![
            Row {
                group: "io",
                bench: "pipe",
                engine: Engine::Qemu,
                unit: "round",
                units: Some(5000),
                median: Some(Duration::from_millis(100)),
                min: None,
                cycles: Some(1),
                status: Status::Ok,
            },
            Row {
                group: "io",
                bench: "pipe",
                engine: Engine::T1,
                unit: "round",
                units: Some(5000),
                median: Some(Duration::from_millis(25)),
                min: None,
                cycles: Some(1),
                status: Status::Ok,
            },
        ];
        assert_eq!(speedup(&rows, &rows[1]), "4.00x");
    }

    #[test]
    fn first_difference_reports_the_line() {
        let text = first_difference("a\nb\n", "a\nc\n");
        assert!(text.contains("line 2"));
        assert!(text.contains('b'));
        assert!(text.contains('c'));
    }

    #[test]
    fn engine_and_group_selection_are_validated() {
        let args = ["--engines".to_string(), "t0,qemu".to_string()];
        assert_eq!(
            selected_engines(&args).unwrap(),
            vec![Engine::T0, Engine::Qemu]
        );
        let bad = ["--engines".to_string(), "t9".to_string()];
        assert!(selected_engines(&bad).is_err());
        let groups = ["--groups".to_string(), "sve,io".to_string()];
        assert_eq!(
            selected(&groups, "--groups", &GROUPS).unwrap(),
            vec!["sve", "io"]
        );
        let bad = ["--groups".to_string(), "spec".to_string()];
        assert!(selected(&bad, "--groups", &GROUPS).is_err());
    }

    #[test]
    fn metric_columns_stay_narrow() {
        assert_eq!(format_metric(0.0034), "0.003");
        assert_eq!(format_metric(8.26), "8.26");
        assert_eq!(format_metric(1201636.81), "1.202e6");
        assert!(format_metric(1.2e9).len() <= 9);
    }

    #[test]
    fn geomean_of_equal_values_is_that_value() {
        assert!((geomean(&[2.0, 2.0, 2.0]) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn syscall_group_has_four_calls_per_round() {
        let benches: Vec<&Bench> = BENCHES
            .iter()
            .filter(|bench| bench.group == "syscall")
            .collect();
        assert_eq!(benches.len(), 3);
        for bench in benches {
            let Units::Fixed(units) = bench.units else {
                panic!("syscall benches must use fixed units");
            };
            assert_eq!(units % SYSCALL_CALLS_PER_ROUND, 0);
            assert_eq!(bench.unit, "call");
        }
        assert!(GROUPS.contains(&"syscall"));
    }

    #[test]
    fn counts_are_grouped_and_rates_are_per_second() {
        assert_eq!(format_count(0.0), "0");
        assert_eq!(format_count(999.0), "999");
        assert_eq!(format_count(1_000.0), "1,000");
        assert_eq!(format_count(6_084_218.0), "6,084,218");
        let rate = insn_per_second(6_000_000, Duration::from_millis(2)).unwrap();
        assert!((rate - 3_000_000_000.0).abs() < 1.0);
        assert_eq!(insn_per_second(1, Duration::ZERO), None);
    }

    #[test]
    fn syscall_rate_matches_the_fixture_shape() {
        let row = Row {
            group: "syscall",
            bench: "open-read-write",
            engine: Engine::T1,
            unit: "call",
            units: Some(SYSCALL_FILE_ROUNDS * SYSCALL_CALLS_PER_ROUND),
            median: Some(Duration::from_millis(100)),
            min: None,
            cycles: None,
            status: Status::Ok,
        };
        assert_eq!(row.per_second(), Some(160_000.0));
        assert_eq!(format_count(row.per_second().unwrap()), "160,000");
    }
}
