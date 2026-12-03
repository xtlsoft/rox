//! End-to-end tests for T2 regions under `--threads=parallel` (milestone M6 of
//! docs/design/PARALLEL-THREADS.md): hot loops tier up to regions while other host threads
//! run, hold handles to and invalidate the same code.
//!
//! The guests in `guests/par` print only scheduling-independent values. Each runs through
//! the real `rox` binary several times (the interleaving is the host's), on T1 and T2, and
//! the T2 runs must actually have promoted a region, or the test would prove nothing about
//! them. A missing cross compiler skips the tests.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
/// Parallel runs of each guest per engine.
const REPEATS: usize = 6;
/// A run that takes longer than this is a hang (a loop without a poll, a lost wake-up).
const LIMIT: Duration = Duration::from_secs(120);

fn toolchain() -> bool {
    let found = Command::new("sh")
        .args(["-c", &format!("command -v {CROSS_CC} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false);
    if !found {
        eprintln!("skipping parallel region test: {CROSS_CC} is missing");
    }
    found
}

fn compile(name: &str, source: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-parreg-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-pthread", "-static"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Run `image` with `--stats` and return (exit code, stdout, stderr); a run past [LIMIT] is
/// killed and fails.
fn run(
    image: &Path,
    engine: &str,
    args: &[&str],
    env: &[(&str, &str)],
) -> (Option<i32>, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command
        .args(["--engine", engine, "--threads=parallel", "--stats"])
        .arg(image)
        .args(args)
        .env_remove("ROX_THREADS")
        .env_remove("ROX_PARALLEL_REGIONS")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    for (name, value) in env {
        command.env(name, value);
    }
    let mut child = command.spawn().expect("spawn rox");
    let started = Instant::now();
    loop {
        match child.try_wait().expect("wait for rox") {
            Some(_) => break,
            None if started.elapsed() > LIMIT => {
                let _ = child.kill();
                let _ = child.wait();
                panic!(
                    "{engine} --threads=parallel {} {args:?}: no exit after {LIMIT:?}",
                    image.display()
                );
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    let output = child.wait_with_output().expect("collect rox output");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The `T2 regions: N` count of a `--stats` summary.
fn regions(stats: &str) -> u64 {
    stats
        .lines()
        .find_map(|line| line.trim().strip_prefix("T2 regions:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|count| count.parse().ok())
        .unwrap_or(0)
}

/// The guest prints `expected` and exits 0 on T1 and T2, every time, with the default
/// tier-up and with a window per program phase (`ROX_T2_REARM_ALWAYS=1`: more promotions
/// and more retranslation while the threads run); every T2 run promotes at least one region.
fn check(name: &str, source: &str, args: &[&str], expected: &str) {
    if !toolchain() {
        return;
    }
    let image = compile(name, source);
    for (engine, env) in [
        ("t1", &[][..]),
        ("t2", &[][..]),
        ("t2", &[("ROX_T2_REARM_ALWAYS", "1")][..]),
    ] {
        for pass in 0..REPEATS {
            let (code, stdout, stderr) = run(&image, engine, args, env);
            assert_eq!(
                code,
                Some(0),
                "{name} {engine} {env:?} pass {pass} failed: {stderr}"
            );
            assert_eq!(
                stdout, expected,
                "{name} {engine} {env:?} pass {pass} output"
            );
            if engine == "t2" {
                assert!(
                    regions(&stderr) > 0,
                    "{name} {env:?} pass {pass} promoted no region: {stderr}"
                );
            }
        }
    }
}

/// Worker threads call a generated function in a hot loop while another thread rewrites it
/// two hundred times: the function and its callers are regions, and every rewrite drops code
/// the other threads hold handles for.
#[test]
fn threads_call_a_function_another_thread_keeps_rewriting() {
    check(
        "smc_regions",
        include_str!("guests/par/smc_regions.c"),
        &["3", "200"],
        "rounds=200 own=3980 bad=0 busy=1\n",
    );
}

/// Threads spin in a region while the main thread forks (a stop-the-world that every loop
/// must reach a poll for) and takes their table page away (a guest fault inside the region,
/// delivered as a signal and resumed).
#[test]
fn spinning_regions_stop_for_a_fork_and_take_faults() {
    check(
        "stop_regions",
        include_str!("guests/par/stop_regions.c"),
        &["3", "12"],
        "forks=12 faulted=1 own=d451799c9a2f5950 bad=0\n",
    );
}

/// The process exits while its other threads are still inside their regions.
#[test]
fn the_process_exits_under_spinning_regions() {
    check(
        "leave_regions",
        include_str!("guests/par/stop_regions.c"),
        &["3", "4", "leave"],
        "forks=4 faulted=1 own=d451799c9a2f5950 bad=0\n",
    );
}

/// `ROX_PARALLEL_REGIONS=0` keeps the parallel runtime on plain blocks.
#[test]
fn regions_can_be_switched_off() {
    if !toolchain() {
        return;
    }
    let image = compile("off_regions", include_str!("guests/par/stop_regions.c"));
    let (code, stdout, stderr) = run(&image, "t2", &["2", "2"], &[("ROX_PARALLEL_REGIONS", "0")]);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(stdout, "forks=2 faulted=1 own=d451799c9a2f5950 bad=0\n");
    assert_eq!(regions(&stderr), 0, "{stderr}");
}
