//! End-to-end integration tests for the ROX_T2 dispatcher.
//!
//! These spawn the real rox binary so each run gets its own HostSpace (only one identity-mapped
//! space can exist per process) and so the CLI selection logic is exercised too. Fixtures are
//! produced by "cargo xtask guest-tests"; a missing fixture skips its case, matching the other
//! fixture-dependent tests in the workspace.

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests")
}

fn fixture(name: &str) -> Option<PathBuf> {
    let path = fixtures().join(name);
    if path.is_file() {
        Some(path)
    } else {
        eprintln!(
            "skipping: {} is missing; run cargo xtask guest-tests",
            path.display()
        );
        None
    }
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

/// Runs "rox run <path>" with a clean ROX_T2/ROX_JIT environment plus the given variables.
fn run_with(envs: &[(&str, &str)], path: &Path) -> Run {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.arg("run").arg(path);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_T2_VERBOSE",
        "ROX_JIT_VERBOSE",
        "ROX_T2_CHAIN",
        "ROX_T2_LEGACY",
    ] {
        command.env_remove(name);
    }
    // These tests cover the old lifter/backend (the new T2 is T1 plus region tier-up).
    command.env("ROX_T2_LEGACY", "1");
    for (name, value) in envs {
        command.env(name, value);
    }
    let output = command.output().expect("spawn rox");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Reads an integer field such as "compiled=12" from the one-line stats report.
fn stats_field(report: &str, key: &str) -> u64 {
    report
        .split_whitespace()
        .find_map(|token| token.strip_prefix(key))
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

fn t2_report(stderr: &str) -> Option<&str> {
    stderr.lines().find(|line| line.starts_with("rox t2: "))
}

fn stderr_without_t2_report(stderr: &str) -> String {
    stderr
        .lines()
        .filter(|line| !line.starts_with("rox t2: "))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn t2_static_fixtures_match_t0() {
    let mut tested = 0;
    for name in ["hello", "exit42", "arith", "mem", "fp"] {
        let Some(path) = fixture(name) else {
            continue;
        };
        let t0 = run_with(&[("ROX_ENGINE", "interp")], &path);
        let t2 = run_with(&[("ROX_T2", "1"), ("ROX_T2_VERBOSE", "1")], &path);
        assert_eq!(t0.code, t2.code, "{name}: exit status differs");
        assert_eq!(t0.stdout, t2.stdout, "{name}: stdout differs");
        assert_eq!(
            t0.stderr.trim_end(),
            stderr_without_t2_report(&t2.stderr).trim_end(),
            "{name}: stderr differs"
        );
        let report = t2_report(&t2.stderr).unwrap_or_else(|| {
            panic!("{name}: ROX_T2_VERBOSE produced no stats line");
        });
        assert!(
            stats_field(report, "compiled=") > 0,
            "{name}: T2 compiled no regions: {report}"
        );
        tested += 1;
    }
    if tested == 0 {
        eprintln!("skipping: no guest fixtures are built");
    }
}

#[test]
fn t2_takes_precedence_over_jit() {
    let Some(path) = fixture("hello") else {
        return;
    };
    let t0 = run_with(&[("ROX_ENGINE", "interp")], &path);
    let both = run_with(&[("ROX_T2", "1"), ("ROX_JIT", "1")], &path);
    assert_eq!(t0.code, both.code, "exit status differs with both flags");
    assert_eq!(t0.stdout, both.stdout, "stdout differs with both flags");
    assert!(
        both.stderr
            .contains("ROX_T2=1 takes precedence over ROX_JIT=1"),
        "the precedence warning is missing: {}",
        both.stderr
    );
    // The stats line is opt-in.
    assert!(t2_report(&both.stderr).is_none());

    let jit = run_with(&[("ROX_JIT", "1")], &path);
    assert_eq!(t0.code, jit.code, "T1 exit status differs");
    assert_eq!(t0.stdout, jit.stdout, "T1 stdout differs");
    assert!(!jit.stderr.contains("takes precedence"));
}

/// BR/BLR/RET exits compute their target at the region exit, so they cost no T0 step.
///
/// The counters are the observable contract: `indirect_exits` counts every BR/BLR/RET whose
/// target the generated code computed (chained hits plus dispatcher misses), and `no_pc_exits`
/// counts the ones that still needed a T0 step (only `BLR x30` should ever do that). dyn_hello
/// used to report `t0_steps=1083` with
/// `no_pc_exits=854`; with computed targets every one of those branches is an indirect exit and
/// `t0_steps` falls to the remaining lifter refusals.
///
/// The absolute `t0_steps` count is environment-sensitive: the CLI passes the host environment
/// to the guest, and a larger envp makes the dynamic loader execute more unsupported
/// instructions, so this asserts the invariant (no branch costs a T0 step) rather than one
/// machine's exact number.
#[test]
fn t2_indirect_branches_do_not_step_t0() {
    if !Path::new("/usr/aarch64-linux-gnu").is_dir() {
        eprintln!("skipping: the aarch64 sysroot is missing");
        return;
    }
    let Some(path) = fixture("dyn_hello") else {
        return;
    };
    let t2 = run_with(&[("ROX_T2", "1"), ("ROX_T2_VERBOSE", "1")], &path);
    assert_eq!(t2.code, 0, "dyn_hello failed: {}", t2.stderr);
    let report = t2_report(&t2.stderr).expect("ROX_T2_VERBOSE produced no stats line");
    let indirect = stats_field(report, "indirect_exits=");
    let no_pc = stats_field(report, "no_pc_exits=");
    let t0_steps = stats_field(report, "t0_steps=");
    assert!(
        indirect >= 800,
        "dyn_hello has ~850 BR/BLR/RET exits; too few reported a computed target: {report}"
    );
    assert_eq!(
        no_pc, 0,
        "a BR/BLR/RET exit still needed a T0 step; only BLR x30 may: {report}"
    );
    assert!(
        t0_steps < indirect && t0_steps < 1000,
        "branches must not each cost a T0 step (was t0_steps=1083, no_pc_exits=854): {report}"
    );
}

#[test]
fn t2_dynamic_and_pie_fixtures_match_t0() {
    if !Path::new("/usr/aarch64-linux-gnu").is_dir() {
        eprintln!("skipping: the aarch64 sysroot is missing");
        return;
    }
    for (name, label) in [
        ("pie_tls", "static-pie"),
        ("dyn_hello", "dynamic"),
        ("dyn_work", "dynamic"),
    ] {
        let Some(path) = fixture(name) else {
            continue;
        };
        let t0 = run_with(&[("ROX_ENGINE", "interp")], &path);
        let t2 = run_with(&[("ROX_T2", "1"), ("ROX_T2_VERBOSE", "1")], &path);
        assert_eq!(t0.code, t2.code, "{label}/{name}: exit status differs");
        assert_eq!(t0.stdout, t2.stdout, "{label}/{name}: stdout differs");
        assert_eq!(
            t0.stderr.trim_end(),
            stderr_without_t2_report(&t2.stderr).trim_end(),
            "{label}/{name}: stderr differs"
        );
        let report =
            t2_report(&t2.stderr).unwrap_or_else(|| panic!("{label}/{name}: no stats line"));
        assert!(
            stats_field(report, "compiled=") > 0,
            "{label}/{name}: T2 compiled no regions: {report}"
        );
        assert!(
            stats_field(report, "indirect_exits=") > 0,
            "{label}/{name}: expected BR/BLR/RET exits to compute their target: {report}"
        );
    }
}

/// Indirect exits chain directly between compiled regions, and the kill switch turns it off.
///
/// `indirect_exits` is the total (chain hits plus misses); `chain_hits` is the subset that
/// jumped straight into an already-compiled body and therefore never entered the dispatcher.
/// Most BR/BLR/RET exits of these dynamic guests repeat a target that was already compiled, so
/// chaining removes most dispatcher round trips: fewer `runs` for the same guest and the same
/// T0 fallback count. `ROX_T2_CHAIN=0` compiles without a table, so every indirect exit reports a
/// miss and the run is bit-for-bit the pre-chaining behaviour.
#[test]
fn t2_chains_indirect_exits_between_compiled_regions() {
    if !Path::new("/usr/aarch64-linux-gnu").is_dir() {
        eprintln!("skipping: the aarch64 sysroot is missing");
        return;
    }
    let mut tested = 0;
    for name in ["dyn_hello", "dyn_work"] {
        let Some(path) = fixture(name) else {
            continue;
        };
        let chained = run_with(&[("ROX_T2", "1"), ("ROX_T2_VERBOSE", "1")], &path);
        let plain = run_with(
            &[
                ("ROX_T2", "1"),
                ("ROX_T2_VERBOSE", "1"),
                ("ROX_T2_CHAIN", "0"),
            ],
            &path,
        );
        assert_eq!(chained.code, plain.code, "{name}: kill switch exit status");
        assert_eq!(chained.stdout, plain.stdout, "{name}: kill switch stdout");

        let report =
            t2_report(&chained.stderr).unwrap_or_else(|| panic!("{name}: no chained stats line"));
        let plain_report =
            t2_report(&plain.stderr).unwrap_or_else(|| panic!("{name}: no plain stats line"));
        let hits = stats_field(report, "chain_hits=");
        let misses = stats_field(report, "chain_misses=");
        let total = stats_field(report, "indirect_exits=");
        let runs = stats_field(report, "runs=");
        let plain_runs = stats_field(plain_report, "runs=");
        assert_eq!(
            hits + misses,
            total,
            "{name}: indirect_exits must be chain_hits + chain_misses: {report}"
        );
        assert!(
            hits > 0 && hits * 2 > total,
            "{name}: most indirect exits should chain: {report}"
        );
        assert!(
            runs < plain_runs,
            "{name}: chaining must reduce dispatcher runs ({runs} vs {plain_runs}): {report}"
        );
        assert_eq!(
            stats_field(report, "no_pc_exits="),
            0,
            "{name}: chaining must not add T0 fallbacks: {report}"
        );
        assert_eq!(
            stats_field(plain_report, "chain_hits="),
            0,
            "{name}: the kill switch must not chain: {plain_report}"
        );
        assert_eq!(
            stats_field(plain_report, "chain_misses="),
            stats_field(plain_report, "indirect_exits="),
            "{name}: with chaining off every indirect exit is a miss: {plain_report}"
        );
        tested += 1;
    }
    if tested == 0 {
        eprintln!("skipping: no dynamic guest fixtures are built");
    }
}
