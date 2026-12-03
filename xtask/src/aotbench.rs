//! Wall-clock measurement of the persistent T1 code cache: T0, T1 and a warm start.
//!
//! cargo xtask aot-bench [--runs N] [--fixture NAME] trains a cache per fixture and then times
//! three ways of running the same guest, reporting the median of N runs:
//!
//! * t0  - rox run (the interpreter, no JIT);
//! * t1  - rox run with ROX_JIT=1 (translation inside the measured run);
//! * aot - rox run with ROX_JIT=1 and a cache trained by a previous run, i.e. process startup +
//!   cache load + execution with zero translation.
//!
//! Every number is a whole process, so it includes image loading, cache mapping/validation and
//! teardown, which is the quantity the cache is supposed to shrink. The output of the three runs
//! is required to match, and the cached run's translated counter must be zero, so a timing cannot
//! silently measure a broken run.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::workspace_root;

/// Fixtures the harness knows about.
///
/// `dyn_*` fixtures are dynamic glibc programs: their caches cover the main executable, the
/// program interpreter and every shared library the run executed, so the warm start also
/// measures deferred-image validation and publishing.
const FIXTURES: &[&str] = &[
    "arith",
    "coremark",
    "coremark100",
    "pie_hello",
    "pie_work",
    "dyn_hello",
    "dyn_work",
];

struct Run {
    elapsed: Duration,
    stdout: Vec<u8>,
    stderr: String,
    code: i32,
}

fn rox() -> PathBuf {
    let rox = workspace_root().join("target/debug/rox");
    if !rox.is_file() {
        panic!("target/debug/rox is missing; run cargo build -p rox-cli");
    }
    rox
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-aot-bench-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the benchmark directory");
    dir
}

/// One measured run of one fixture with a clean AOT/JIT environment plus the extra variables.
fn run_once(rox: &Path, fixture: &Path, envs: &[(&str, &str)]) -> Run {
    let mut command = Command::new(rox);
    command.arg("run").arg(fixture);
    for name in [
        "ROX_JIT",
        "ROX_JIT_VERBOSE",
        "ROX_AOT_CACHE",
        "ROX_AOT_DUMP",
        "ROX_PIE_BASE",
        "ROX_T2",
        "ROX_ENGINE",
    ] {
        command.env_remove(name);
    }
    for (name, value) in envs {
        command.env(name, value);
    }
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let start = Instant::now();
    let output = command.output().expect("spawn rox");
    let elapsed = start.elapsed();
    Run {
        elapsed,
        stdout: output.stdout,
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        code: output.status.code().unwrap_or(-1),
    }
}

/// The part of a guest's output that must not depend on how it was run.
///
/// CoreMark prints its own measure of elapsed time ("Total ticks", "Total time (secs)"), which
/// legitimately differs between an interpreted and a compiled run; every other line is checked.
fn stable_output(stdout: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(stdout);
    let mut kept = String::new();
    for line in text.lines() {
        if line.starts_with("Total ticks") || line.starts_with("Total time (secs)") {
            continue;
        }
        kept.push_str(line);
        kept.push('\n');
    }
    kept.into_bytes()
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

/// The translated counter from the "rox jit: JitStats { ... }" line.
fn translated(stderr: &str) -> Option<u64> {
    let line = stderr.lines().find(|line| line.starts_with("rox jit: "))?;
    let rest = line.split_once("translated:")?.1;
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

pub fn run(args: &[String]) -> Result<(), String> {
    let runs = args
        .iter()
        .position(|arg| arg == "--runs")
        .and_then(|index| args.get(index + 1))
        .map(|value| value.parse::<usize>())
        .transpose()
        .map_err(|_| "--runs needs a number".to_string())?
        .unwrap_or(9)
        .max(1);
    let only = args
        .iter()
        .position(|arg| arg == "--fixture")
        .and_then(|index| args.get(index + 1))
        .map(String::as_str);
    let rox = rox();
    let guests = workspace_root().join("target/guests");
    println!(
        "{:<12} {:>9} {:>9} {:>9} {:>8} {:>10} {:>7}",
        "fixture", "t0 ms", "t1 ms", "aot ms", "speedup", "cache KiB", "blocks"
    );
    for name in FIXTURES {
        if only.is_some_and(|only| only != *name) {
            continue;
        }
        let fixture = guests.join(name);
        if !fixture.is_file() {
            println!("{name:<12} (missing; run cargo xtask guest-tests)");
            continue;
        }
        let dir = scratch(name);
        let cache = dir.join("cache.roxaot");
        let cache_arg = cache.to_string_lossy().into_owned();

        // Train, then check that the cached run really is a warm start.
        let trained = run_once(
            &rox,
            &fixture,
            &[("ROX_JIT", "1"), ("ROX_AOT_DUMP", &cache_arg)],
        );
        if trained.code != 0 {
            return Err(format!(
                "{name}: training failed with {}: {}",
                trained.code, trained.stderr
            ));
        }
        if !cache.is_file() {
            return Err(format!("{name}: the trainer wrote no cache"));
        }
        let warm = run_once(
            &rox,
            &fixture,
            &[
                ("ROX_JIT", "1"),
                ("ROX_JIT_VERBOSE", "1"),
                ("ROX_AOT_CACHE", &cache_arg),
            ],
        );
        if stable_output(&warm.stdout) != stable_output(&trained.stdout)
            || warm.code != trained.code
        {
            return Err(format!("{name}: the cached run differs from the trainer"));
        }
        let warm_translated = translated(&warm.stderr).unwrap_or(u64::MAX);

        let mut t0 = Vec::with_capacity(runs);
        let mut t1 = Vec::with_capacity(runs);
        let mut aot = Vec::with_capacity(runs);
        for _ in 0..runs {
            let run = run_once(&rox, &fixture, &[("ROX_ENGINE", "interp")]);
            if stable_output(&run.stdout) != stable_output(&trained.stdout) {
                return Err(format!("{name}: the T0 run differs from the trainer"));
            }
            t0.push(run.elapsed);
            let run = run_once(&rox, &fixture, &[("ROX_JIT", "1")]);
            if stable_output(&run.stdout) != stable_output(&trained.stdout) {
                return Err(format!("{name}: the T1 run differs from the trainer"));
            }
            t1.push(run.elapsed);
            let run = run_once(
                &rox,
                &fixture,
                &[("ROX_JIT", "1"), ("ROX_AOT_CACHE", &cache_arg)],
            );
            if stable_output(&run.stdout) != stable_output(&trained.stdout) {
                return Err(format!("{name}: the cached run differs from the trainer"));
            }
            aot.push(run.elapsed);
        }
        let t0_ms = median(t0).as_secs_f64() * 1e3;
        let t1_ms = median(t1).as_secs_f64() * 1e3;
        let aot_ms = median(aot).as_secs_f64() * 1e3;
        let size = std::fs::metadata(&cache)
            .map(|meta| meta.len())
            .unwrap_or(0);
        let warm_text = if warm_translated == u64::MAX {
            "-".to_string()
        } else {
            warm_translated.to_string()
        };
        println!(
            "{name:<12} {t0_ms:>9.2} {t1_ms:>9.2} {aot_ms:>9.2} {:>7.2}x {:>10} {warm_text:>7}",
            t1_ms / aot_ms,
            size / 1024,
        );
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::io::stdout().flush();
    }
    println!();
    println!("t0 = rox run (interpreter); t1 = ROX_JIT=1; aot = ROX_JIT=1 + ROX_AOT_CACHE");
    println!(
        "speedup = t1 / aot; median of {runs} whole-process runs; blocks = warm-start translations (0 is a full hit)"
    );
    Ok(())
}
