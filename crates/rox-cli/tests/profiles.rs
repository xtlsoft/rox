//! Settings profiles and knobs: `--profile`, `--set`, `ROX_PROFILE`, the config file,
//! `rox config`, the `--stats` line, and compiler output running identically under the
//! `performance` profile (whose AAPCS64 flag knobs assume conforming code) and the interpreter.
//!
//! Guests are compiled with the aarch64 cross compiler; those cases are skipped without it.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

/// Calls through pointers (qsort), recursion, flag-heavy comparisons around calls and a
/// self-exec, printing a digest.
const WORK_SOURCE: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
extern char **environ;
static int cmp(const void *a, const void *b) {
    long x = *(const long *)a, y = *(const long *)b;
    return (x > y) - (x < y);
}
__attribute__((noinline)) static long clampsum(long a, long b) {
    long s = a + b;
    return s < 0 ? -s : (s > 1000 ? s - 1000 : s);
}
__attribute__((noinline)) static unsigned long fib(unsigned n) {
    return n < 2 ? n : fib(n - 1) + fib(n - 2);
}
int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "exec") == 0) {
        execl(argv[0], argv[0], (char *)0);
        return 99;
    }
    for (char **e = environ; *e; e++)
        if (strncmp(*e, "ROX", 3) == 0) printf("leak %s\n", *e);
    long v[4000];
    unsigned long seed = 12345, digest = 0;
    for (int i = 0; i < 4000; i++) {
        seed = seed * 6364136223846793005UL + 1442695040888963407UL;
        v[i] = (long)(seed >> 33) - (1L << 30);
    }
    qsort(v, 4000, sizeof v[0], cmp);
    for (int i = 1; i < 4000; i++) {
        if (v[i - 1] > v[i]) { puts("unsorted"); return 1; }
        long c = clampsum(v[i - 1] % 997, v[i] % 991);
        digest = digest * 31 + (unsigned long)c + (c > 500 ? 7 : 3);
    }
    digest ^= fib(22);
    printf("digest %lx\n", digest);
    return 0;
}
"#;

fn scratch() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/profiles-test");
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn work() -> Option<&'static Path> {
    static WORK: OnceLock<Option<PathBuf>> = OnceLock::new();
    WORK.get_or_init(|| {
        let ok = Command::new(CROSS_CC)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        if !ok {
            eprintln!("skipping: {CROSS_CC} is not installed");
            return None;
        }
        let dir = scratch();
        let source = dir.join("work.c");
        std::fs::write(&source, WORK_SOURCE).ok()?;
        let out = dir.join("work");
        let status = Command::new(CROSS_CC)
            .args(["-static", "-O2", "-o"])
            .arg(&out)
            .arg(&source)
            .status()
            .ok()?;
        status.success().then_some(out)
    })
    .as_deref()
}

/// A rox command with no ROX_* variable from the invoking shell and no config file.
fn rox() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command.env("ROX_CONFIG", "none");
    command
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn config(command: &mut Command) -> (String, Output) {
    let output = command.output().expect("run rox config");
    (text(&output.stdout), output)
}

/// The `value source` columns of one knob in `rox config` output.
fn knob<'a>(report: &'a str, name: &str) -> (&'a str, &'a str) {
    let line = report
        .lines()
        .find(|line| line.split_whitespace().next() == Some(name))
        .unwrap_or_else(|| panic!("{name} missing from:\n{report}"));
    let mut words = line.split_whitespace().skip(1);
    (words.next().unwrap(), words.next().unwrap())
}

#[test]
fn compatibility_is_the_default_and_changes_nothing() {
    let (report, output) = config(rox().arg("config"));
    assert!(output.status.success(), "{output:?}");
    assert!(
        report.starts_with("profile: compatibility (default)\n"),
        "{report}"
    );
    assert_eq!(knob(&report, "t1_abi_return_flags"), ("0", "default"));
    assert_eq!(knob(&report, "t1_abi_call_flags"), ("0", "default"));
    assert_eq!(knob(&report, "stlr"), ("lazy", "default"));
}

#[test]
fn the_performance_profile_and_its_aliases() {
    for args in [
        &["--profile", "performance", "config"][..],
        &["--profile", "perf", "config"],
        &["--profile=PERF", "config"],
    ] {
        let (report, output) = config(rox().args(args));
        assert!(output.status.success(), "{args:?}: {output:?}");
        assert!(
            report.starts_with("profile: performance (flag)\n"),
            "{report}"
        );
        assert_eq!(knob(&report, "t1_abi_return_flags"), ("1", "profile"));
        assert_eq!(knob(&report, "t1_abi_call_flags"), ("1", "profile"));
    }
    let (report, _) = config(rox().env("ROX_PROFILE", "compat").arg("config"));
    assert!(
        report.starts_with("profile: compatibility (env)\n"),
        "{report}"
    );
    let output = rox()
        .args(["--profile", "turbo", "config"])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(125),
        "an unknown profile is a usage error"
    );
}

#[test]
fn set_beats_env_beats_file_beats_profile() {
    let file = scratch().join("config.toml");
    std::fs::write(
        &file,
        "# rox settings\nprofile = \"performance\"\n\n[knobs]\nt1_abi_call_flags = 0\nlock_spin_us = 7\nt1_cold = 3\n",
    )
    .unwrap();
    let (report, output) = config(
        rox()
            .env("ROX_CONFIG", &file)
            .env("ROX_T1_COLD", "5")
            .args(["--set", "lock_spin_us=9", "config"]),
    );
    assert!(output.status.success(), "{output:?}");
    assert!(
        report.starts_with("profile: performance (file)\n"),
        "{report}"
    );
    assert!(
        report.contains(&format!("config:  {}", file.display())),
        "{report}"
    );
    assert_eq!(knob(&report, "t1_abi_return_flags"), ("1", "profile"));
    assert_eq!(knob(&report, "t1_abi_call_flags"), ("0", "file"));
    assert_eq!(knob(&report, "t1_cold"), ("5", "env"));
    assert_eq!(knob(&report, "lock_spin_us"), ("9", "flag"));

    std::fs::write(&file, "nonsense = 1\n").unwrap();
    let output = rox()
        .env("ROX_CONFIG", &file)
        .arg("config")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(125));
    assert!(
        text(&output.stderr).contains("unknown knob 'nonsense'"),
        "{output:?}"
    );
}

#[test]
fn bad_knobs_fail_before_the_program_runs() {
    for (set, needle) in [
        ("bogus=1", "unknown knob 'bogus'"),
        ("t1_abi_call_flags=maybe", "expected 1 or 0"),
        ("stlr", "expected NAME=VALUE"),
    ] {
        let output = rox().args(["--set", set, "/nonexistent"]).output().unwrap();
        assert_eq!(output.status.code(), Some(125), "{set}");
        assert!(text(&output.stderr).contains(needle), "{set}: {output:?}");
    }
}

#[test]
fn config_list_names_every_knob_by_class() {
    let (list, output) = config(rox().args(["config", "--list"]));
    assert!(output.status.success());
    for needle in [
        "trade-off:",
        "tunable:",
        "debug:",
        "t1_abi_call_flags (ROX_T1_ABI_CALL_FLAGS, default 0, performance 1)",
        "risk:",
    ] {
        assert!(list.contains(needle), "{needle} missing:\n{list}");
    }
}

#[test]
fn doctor_shows_the_active_profile() {
    let output = rox()
        .env("ROX_PROFILE", "performance")
        .arg("doctor")
        .output()
        .unwrap();
    let report = text(&output.stdout);
    assert!(
        report.contains("active profile: performance (from env)"),
        "{report}"
    );
}

/// Compiler output is AAPCS64-conforming, so the performance profile's flag knobs must not
/// change what it computes, on either JIT engine and in both thread modes. The profile shows in
/// `--stats`, survives the guest's exec in place, and never reaches the guest environment.
#[test]
fn compiler_output_runs_identically_under_both_profiles() {
    let Some(exe) = work() else { return };
    let exe = exe.to_str().unwrap();
    let reference = rox()
        .args(["--no-code-cache", "--engine", "interp", exe])
        .output()
        .unwrap();
    assert!(reference.status.success(), "{reference:?}");
    let expected = text(&reference.stdout);
    assert!(expected.starts_with("digest "), "{expected}");
    for engine in ["t1", "t2"] {
        for threads in ["parallel", "coop"] {
            for profile in ["compatibility", "performance"] {
                let output = rox()
                    .args(["--no-code-cache", "--engine", engine, "--threads", threads])
                    .args(["--profile", profile])
                    .args(["--stats", exe, "exec"])
                    .output()
                    .unwrap();
                let label = format!("{engine} {threads} {profile}");
                assert!(output.status.success(), "{label}: {output:?}");
                assert_eq!(text(&output.stdout), expected, "{label}");
                let stderr = text(&output.stderr);
                assert!(
                    // `--threads coop` shows as an override: `profile: compatibility (threads=coop)`.
                    stderr
                        .lines()
                        .filter_map(|l| l.trim().strip_prefix("profile:"))
                        .any(|value| value.trim().split(' ').next() == Some(profile)),
                    "{label}: {stderr}"
                );
            }
        }
    }
    // A knob that differs from the profile is listed with it.
    let output = rox()
        .args(["--no-code-cache", "--profile", "performance"])
        .args(["--set", "t1_abi_call_flags=0"])
        .args(["--stats", exe])
        .output()
        .unwrap();
    assert_eq!(text(&output.stdout), expected);
    assert!(
        text(&output.stderr).contains("profile:             performance (t1_abi_call_flags=0)"),
        "{output:?}"
    );
}
