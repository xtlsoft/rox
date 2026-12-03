//! Measure cooperative vs host-thread vCPU execution.
//!
//! This is the measurement harness behind the system-parallel-SMP round. It runs two kinds
//! of workload under both backends and reports wall time, host CPU time, utilization and
//! retired instructions/second:
//!
//! - compute (default): a bare-metal SMP payload from rox_system::workload. Every vCPU
//!   increments a private counter in its own page with plain loads/stores, so the result is
//!   pure emulation throughput with no device, timer or scheduler noise. The exclusive guest
//!   uses LDAXR/STLXR instead, the shared guest hammers one counter from every vCPU, and the
//!   mmu guest installs a per-vCPU TTBR0.
//! - linux: boots a real arm64 Linux Image for a fixed instruction budget and reports the
//!   console hash and final PCs, then repeats the run to show that threaded boots differ.
//!
//! Usage:
//!
//!     ROX_SMP_BENCH_BUDGET=20000000 cargo run --release -p rox-system --example smp_bench
//!
//! Environment:
//!
//! - `ROX_SMP_BENCH_BUDGET`   instructions per run (default 20,000,000)
//! - `ROX_SMP_BENCH_CPUS`     comma-separated vCPU counts (default `2,4`)
//! - `ROX_SMP_BENCH_MODES`    comma-separated `cooperative`/`parallel` (default both)
//! - `ROX_SMP_BENCH_REPEAT`   runs per configuration (default 2)
//! - `ROX_SMP_BENCH_QUANTUM`  parallel lock quantum (default 64)
//! - `ROX_SMP_BENCH_IMAGE`    Linux Image path (default testdata/images/Image)
//! - `ROX_SMP_BENCH_INITRD`   initramfs path (default testdata/images/initramfs-virt)
//! - `ROX_SMP_BENCH_CMDLINE`  kernel command line
//! - `ROX_SMP_QUANTUM`        cooperative scheduler quantum (machine default 1024)
//!
//! Do not also set `ROX_SMP_PARALLEL`: that runtime opt-in is for the CLI/tests, while this
//! harness selects each backend explicitly so both can be measured in one process.

use std::time::Instant;

use rox_system::{Machine, MachineConfig, RunOutcome, SmpExecution};

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn env_list(name: &str, default: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect()
}

/// CPU time of this process in seconds, from /proc/self/stat fields 14+15.
///
/// Linux reports the fields in USER_HZ ticks; USER_HZ is 100 on every mainstream host build.
/// A missing /proc (non-Linux host) falls back to 0 so wall time is still reported.
fn process_cpu_seconds() -> f64 {
    let Ok(stat) = std::fs::read_to_string("/proc/self/stat") else {
        return 0.0;
    };
    // Skip the parenthesised comm, which may contain spaces and parentheses.
    let Some(close) = stat.rfind(')') else {
        return 0.0;
    };
    let fields: Vec<&str> = stat[close + 1..].split_whitespace().collect();
    let utime = fields.get(11).and_then(|value| value.parse::<u64>().ok());
    let stime = fields.get(12).and_then(|value| value.parse::<u64>().ok());
    match (utime, stime) {
        (Some(utime), Some(stime)) => (utime + stime) as f64 / 100.0,
        _ => 0.0,
    }
}

fn output_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Observation {
    executed: u64,
    outcome: RunOutcome,
    output_hash: u64,
    output_len: usize,
    pcs: Vec<u64>,
    online: usize,
}

fn run_once(
    image: &std::path::Path,
    initrd: &std::path::Path,
    cpus: u32,
    mode: SmpExecution,
    budget: u64,
    cmdline: &str,
) -> (Observation, f64, f64) {
    let initrd_bytes = std::fs::read(initrd).expect("read initramfs");
    let mut machine = Machine::new(MachineConfig {
        ram_size: 512 * 1024 * 1024,
        cpu_id: 0,
        cpu_count: cpus,
        execution: mode,
    })
    .expect("create machine");
    machine
        .boot_image(image, Some(&initrd_bytes), cmdline)
        .expect("boot Image");
    let cpu_before = process_cpu_seconds();
    let start = Instant::now();
    let outcome = machine.run(budget);
    let wall = start.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu_before;
    if std::env::var_os("ROX_SMP_BENCH_JIT_STATS").is_some() {
        eprintln!("jit stats: {:#?}", machine.system_jit_stats());
        eprintln!("fallbacks: {:?}", machine.system_jit_fallback_reasons());
    }
    let output = machine.uart_output();
    let observation = Observation {
        executed: outcome.executed(),
        outcome,
        output_hash: output_hash(output),
        output_len: output.len(),
        pcs: (0..machine.cpu_count())
            .map(|index| machine.cpu_at(index).unwrap().state().pc)
            .collect(),
        online: machine.online_cpu_count(),
    };
    (observation, wall, cpu)
}

/// Run one compute payload and return the observation plus wall/CPU seconds.
fn run_compute_once(
    guest: rox_system::ComputeGuest,
    mode: SmpExecution,
) -> (Observation, f64, f64) {
    let image = rox_system::compute_image(&guest);
    let mut machine = Machine::new(MachineConfig {
        ram_size: 8 * 1024 * 1024,
        cpu_id: 0,
        cpu_count: guest.cpus,
        execution: mode,
    })
    .expect("create machine");
    machine.load_raw(&image).expect("load compute guest");
    machine
        .boot(rox_system::RAM_BASE)
        .expect("boot compute guest");
    // Five or six instructions per iteration plus the start/wait tail; the shared-counter
    // guest may retry its LL/SC loop many times under contention, so it gets a wider budget.
    let per_iteration = if guest.shared { 64 } else { 8 };
    let budget = guest.total_iterations() * per_iteration + 1_000_000;
    let cpu_before = process_cpu_seconds();
    let start = Instant::now();
    let outcome = machine.run(budget);
    let wall = start.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu_before;
    let observation = Observation {
        executed: outcome.executed(),
        outcome,
        output_hash: 0,
        output_len: 0,
        pcs: (0..machine.cpu_count())
            .map(|index| machine.cpu_at(index).unwrap().state().pc)
            .collect(),
        online: machine.online_cpu_count(),
    };
    check_compute(&guest, &machine);
    (observation, wall, cpu)
}

/// Verify that a compute payload produced the expected per-vCPU counters.
fn check_compute(guest: &rox_system::ComputeGuest, machine: &Machine) {
    if !guest.memory {
        return;
    }
    for index in 0..guest.cpus {
        let expected = if guest.shared {
            guest.total_iterations()
        } else {
            u64::from(guest.iterations)
        };
        let address = guest.counter(index);
        let got = machine.memory().ram().read_u64(address).unwrap();
        assert_eq!(
            got, expected,
            "compute guest: vCPU {index} counter at {address:#x}"
        );
    }
}

/// Run the MMU-on per-vCPU payload once.
///
/// The guest maps code through a 1 GiB identity block and its counter through a 4 KiB
/// stage-1 page, so every iteration exercises translation and (once implemented) the TLB.
fn run_mmu_once(cpus: u32, iterations: u32, mode: SmpExecution) -> (Observation, f64, f64) {
    let guest = rox_system::MmuComputeGuest::new(cpus, iterations);
    let mut machine = Machine::new(MachineConfig {
        ram_size: 8 * 1024 * 1024,
        cpu_id: 0,
        cpu_count: cpus,
        execution: mode,
    })
    .expect("create machine");
    machine
        .load_raw(&rox_system::mmu_compute_image(&guest))
        .expect("load mmu guest");
    machine.boot(rox_system::RAM_BASE).expect("boot mmu guest");
    let budget = u64::from(cpus) * u64::from(iterations) * 8 + 1_000_000;
    let cpu_before = process_cpu_seconds();
    let start = Instant::now();
    let outcome = machine.run(budget);
    let wall = start.elapsed().as_secs_f64();
    let cpu = process_cpu_seconds() - cpu_before;
    for index in 0..cpus {
        let got = machine
            .memory()
            .ram()
            .read_u64(rox_system::MmuComputeGuest::data(index))
            .unwrap();
        assert_eq!(got, u64::from(iterations), "mmu guest vCPU {index} counter");
    }
    let observation = Observation {
        executed: outcome.executed(),
        outcome,
        output_hash: 0,
        output_len: 0,
        pcs: (0..machine.cpu_count())
            .map(|index| machine.cpu_at(index).unwrap().state().pc)
            .collect(),
        online: machine.online_cpu_count(),
    };
    (observation, wall, cpu)
}

fn parse_mode(text: &str) -> Option<SmpExecution> {
    match text {
        "cooperative" | "coop" => Some(SmpExecution::Cooperative),
        "parallel" | "threads" | "host-threads" => Some(SmpExecution::HostThreads),
        _ => None,
    }
}

/// Run the compute guests under every requested backend and print wall/CPU scaling.
fn run_compute_bench(iters: u32, repeat: u64, cpu_list: &[String], mode_list: &[String]) {
    let kinds: Vec<String> = std::env::var("ROX_SMP_BENCH_GUEST")
        .unwrap_or_else(|_| "scaling".into())
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect();
    println!("smp_bench workload=compute iters={iters} repeat={repeat}");
    println!(
        "{:<10} {:<4} {:<12} {:<4} {:>10} {:>9} {:>8} {:>7} {:>8}  result",
        "guest", "cpus", "mode", "run", "executed", "wall_s", "cpu_s", "util", "MIPS"
    );
    for kind in &kinds {
        for cpu_text in cpu_list {
            let Ok(cpus) = cpu_text.parse::<u32>() else {
                eprintln!("smp_bench: ignoring bad CPU count {cpu_text:?}");
                continue;
            };
            if kind != "mmu" && cpus < 1 {
                eprintln!("smp_bench: compute guests need at least 2 vCPUs, skipping {cpus}");
                continue;
            }
            let mut walls: Vec<(&str, f64)> = Vec::new();
            for mode_text in mode_list {
                let Some(mode) = parse_mode(mode_text) else {
                    eprintln!("smp_bench: ignoring unknown mode {mode_text:?}");
                    continue;
                };
                let mut best = f64::INFINITY;
                for run in 0..repeat {
                    let (observation, wall, cpu) = match kind.as_str() {
                        "mmu" => run_mmu_once(cpus, iters, mode),
                        _ => {
                            let guest = match kind.as_str() {
                                "exclusive" => {
                                    rox_system::ComputeGuest::exclusive_private(cpus, iters)
                                }
                                "shared" => rox_system::ComputeGuest::exclusive_shared(cpus, iters),
                                "alu" => rox_system::ComputeGuest::alu(cpus, iters),
                                _ => rox_system::ComputeGuest::scaling(cpus, iters),
                            };
                            run_compute_once(guest, mode)
                        }
                    };
                    let util = if wall > 0.0 { cpu / wall } else { 0.0 };
                    let mips = if wall > 0.0 {
                        observation.executed as f64 / wall / 1e6
                    } else {
                        0.0
                    };
                    best = best.min(wall);
                    let ok = matches!(
                        observation.outcome,
                        RunOutcome::Exit {
                            reason: rox_system::ExitReason::PsciSystemOff,
                            ..
                        }
                    );
                    println!(
                        "{:<10} {:<4} {:<12} {:<4} {:>10} {:>9.3} {:>8.3} {:>7.2} {:>8.2}  {}",
                        kind,
                        cpus,
                        mode_text,
                        run + 1,
                        observation.executed,
                        wall,
                        cpu,
                        util,
                        mips,
                        if ok { "SYSTEM_OFF" } else { "INCOMPLETE" }
                    );
                }
                walls.push((mode_text.as_str(), best));
            }
            if walls.len() == 2
                && let (Some(coop), Some(par)) = (
                    walls
                        .iter()
                        .find(|(name, _)| name.starts_with("coop"))
                        .map(|(_, wall)| *wall),
                    walls
                        .iter()
                        .find(|(name, _)| !name.starts_with("coop"))
                        .map(|(_, wall)| *wall),
                )
            {
                println!(
                    "  speedup guest={kind} cpus={cpus}: cooperative {coop:.3}s -> parallel {par:.3}s ({:.2}x)",
                    coop / par
                );
            }
        }
    }
}

fn main() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let image = std::env::var_os("ROX_SMP_BENCH_IMAGE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("testdata/images/Image"));
    let initrd = std::env::var_os("ROX_SMP_BENCH_INITRD")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("testdata/images/initramfs-virt"));
    if !image.is_file() || !initrd.is_file() {
        eprintln!(
            "smp_bench: missing {} or {}; set ROX_SMP_BENCH_IMAGE/ROX_SMP_BENCH_INITRD",
            image.display(),
            initrd.display()
        );
        std::process::exit(2);
    }
    let budget = env_u64("ROX_SMP_BENCH_BUDGET", 20_000_000);
    let repeat = env_u64("ROX_SMP_BENCH_REPEAT", 2).max(1);
    let cpu_list = env_list("ROX_SMP_BENCH_CPUS", "2,4");
    let mode_list = env_list("ROX_SMP_BENCH_MODES", "cooperative,parallel");
    let workload = std::env::var("ROX_SMP_BENCH_WORKLOAD").unwrap_or_else(|_| "compute".into());
    let iters = env_u64("ROX_SMP_BENCH_ITERS", 300_000).max(1) as u32;
    if workload == "compute" || workload == "both" {
        run_compute_bench(iters, repeat, &cpu_list, &mode_list);
    }
    if workload != "linux" && workload != "both" {
        return;
    }
    let cmdline = std::env::var("ROX_SMP_BENCH_CMDLINE").unwrap_or_else(|_| {
        "earlycon=pl011,0x09000000 console=ttyAMA0 nokaslr kpti=off norandmaps".into()
    });
    if let Ok(value) = std::env::var("ROX_SMP_BENCH_QUANTUM") {
        // SAFETY: this example is single-threaded at this point and sets the variable before
        // any vCPU thread starts.
        unsafe { std::env::set_var("ROX_SMP_PARALLEL_QUANTUM", value) };
    }

    println!(
        "smp_bench budget={budget} repeat={repeat} image={}",
        image.display()
    );
    println!(
        "{:<6} {:<12} {:<4} {:>10} {:>10} {:>8} {:>10} {:>7} {:>8} {:>6}  pcs",
        "cpus", "mode", "run", "executed", "wall_s", "cpu_s", "util", "MIPS", "out_len", "online"
    );
    for cpu_text in cpu_list {
        let Ok(cpus) = cpu_text.parse::<u32>() else {
            eprintln!("smp_bench: ignoring bad CPU count {cpu_text:?}");
            continue;
        };
        for mode_text in &mode_list {
            let mode = match mode_text.as_str() {
                "cooperative" | "coop" => SmpExecution::Cooperative,
                "parallel" | "threads" | "host-threads" => SmpExecution::HostThreads,
                other => {
                    eprintln!("smp_bench: ignoring unknown mode {other:?}");
                    continue;
                }
            };
            let mut first: Option<Observation> = None;
            let mut deterministic = true;
            for run in 0..repeat {
                let (observation, wall, cpu) =
                    run_once(&image, &initrd, cpus, mode, budget, &cmdline);
                if let Some(reference) = &first {
                    if *reference != observation {
                        deterministic = false;
                    }
                } else {
                    first = Some(observation.clone());
                }
                let util = if wall > 0.0 { cpu / wall } else { 0.0 };
                let mips = if wall > 0.0 {
                    observation.executed as f64 / wall / 1e6
                } else {
                    0.0
                };
                println!(
                    "{:<6} {:<12} {:<4} {:>10} {:>10.3} {:>8.3} {:>10.2} {:>7.2} {:>8} {:>6}  {:?}",
                    cpus,
                    mode_text,
                    run + 1,
                    observation.executed,
                    wall,
                    cpu,
                    util,
                    mips,
                    observation.output_len,
                    observation.online,
                    observation.pcs
                );
            }
            if repeat > 1 {
                println!(
                    "  determinism cpus={cpus} mode={mode_text}: {}",
                    if deterministic {
                        "identical (executed/outcome/console/PCs)"
                    } else {
                        "DIFFERS across repeats"
                    }
                );
            }
        }
    }
}
