//! Guest-visible faults and vector-length reads through every tier, against fixed expectations
//! that match qemu-aarch64.
//!
//! * `sve_segv`: SVE contiguous `LD1D`/`ST1D` loops fault on `PROT_NONE`/`PROT_READ` pages and on
//!   an unmapped page. T1 runs them through the AVX2 fast paths with `sve_fast_memory`, so the
//!   host fault must come back as a precise guest SIGSEGV with the right `si_addr`/`si_code`,
//!   and a handler that repairs the page must be able to resume the loop.
//! * `default_segv`: a hot load faults with no guest handler, so the guest dies by SIGSEGV and
//!   the CLI reports 128 + 11 in every tier, like the T0 runner (T1 used to report 11).
//! * `rdvl_streaming`: RDVL reads the streaming vector length while PSTATE.SM is set.
//!
//! The fixtures are compiled at test time with the cross compiler (skipped when it is missing);
//! when qemu-aarch64 is installed its output is checked against the same expectation, so the
//! expectation itself stays honest.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const SYSROOT: &str = "/usr/aarch64-linux-gnu";

const SVE_SEGV: &str = include_str!("guests/sve_segv.c");
const RDVL_STREAMING: &str = include_str!("guests/rdvl_streaming.c");

const DEFAULT_SEGV: &str = r#"
#include <stdio.h>
#include <sys/mman.h>
__attribute__((noinline)) static long load(volatile long *p) { return *p; }
int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    long *g = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    long sum = 0;
    for (int i = 0; i < 100000; i++) sum += load(g);
    printf("hot %ld\n", sum);
    mprotect(g, 4096, PROT_NONE);
    sum += load(g);
    printf("not reached %ld\n", sum);
    return 0;
}
"#;

const SVE_SEGV_EXPECTED: &str = "\
sve-ld1d: faults=4 code=ACCERR last=+0xe000 match=1
sve-st1d: faults=4 code=ACCERR last=+0xd000 data=1
sve-unmapped: faults=1 code=MAPERR last=+0x8000 done=0
";

/// rox's `sme` persona runs at VL 256 and SVL 512, which qemu reproduces with these lengths.
const RDVL_EXPECTED: &str =
    "rdvl=32 rdsvl=64 sm:rdvl=64 sm:rdsvl=64 sm:addvl=64 rdvl=32 addvl=32 \n";
const RDVL_QEMU_CPU: &str = "max,sve-default-vector-length=32,sme-default-vector-length=64";

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Compile `source` into a static AArch64 executable, or None when the toolchain is missing.
fn build(name: &str, source: &str, flags: &[&str]) -> Option<PathBuf> {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping {name}: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("rox-cli-faults-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).ok()?;
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-static", "-O2"])
        .args(flags)
        .output()
        .ok()?;
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(exe)
}

fn rox(tier: &str, persona: &str, exe: &Path) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command
        .arg("run")
        .arg(format!("--persona={persona}"))
        .arg(exe);
    match tier {
        "T1" => command.env("ROX_JIT", "1").env("ROX_T2", "0"),
        "T2" => command.env("ROX_T2", "1"),
        _ => command.env("ROX_JIT", "0").env("ROX_T2", "0"),
    };
    command.output().expect("run rox")
}

/// qemu-aarch64's stdout for `exe` under `cpu`, when qemu is installed.
fn qemu(cpu: &str, exe: &Path) -> Option<String> {
    if !have("qemu-aarch64") {
        return None;
    }
    let output = Command::new("qemu-aarch64")
        .args(["-cpu", cpu])
        .arg(exe)
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn check_tiers(exe: &Path, persona: &str, expected: &str, code: i32) {
    for tier in ["T0", "T1", "T2"] {
        let output = rox(tier, persona, exe);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_eq!(
            stdout,
            expected,
            "{tier} stdout differs; stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            output.status.code(),
            Some(code),
            "{tier} exit status; stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn sve_segv_is_a_precise_guest_fault_in_every_tier() {
    let Some(exe) = build("sve_segv", SVE_SEGV, &["-march=armv8-a+sve"]) else {
        return;
    };
    if let Some(reference) = qemu("max,sve-default-vector-length=32", &exe) {
        assert_eq!(
            reference, SVE_SEGV_EXPECTED,
            "qemu disagrees with the expectation"
        );
    }
    check_tiers(&exe, "sve", SVE_SEGV_EXPECTED, 0);
}

#[test]
fn default_segv_from_translated_code_kills_the_guest() {
    let Some(exe) = build("default_segv", DEFAULT_SEGV, &[]) else {
        return;
    };
    if let Some(reference) = qemu("max", &exe) {
        assert_eq!(reference, "hot 0\n", "qemu disagrees with the expectation");
    }
    check_tiers(&exe, "baseline", "hot 0\n", 128 + 11);
}

#[test]
fn rdvl_reads_the_streaming_length_in_streaming_mode() {
    let Some(exe) = build(
        "rdvl_streaming",
        RDVL_STREAMING,
        &["-nostdlib", "-fno-builtin", "-fno-stack-protector"],
    ) else {
        return;
    };
    if let Some(reference) = qemu(RDVL_QEMU_CPU, &exe) {
        assert_eq!(
            reference, RDVL_EXPECTED,
            "qemu disagrees with the expectation"
        );
    }
    check_tiers(&exe, "sme", RDVL_EXPECTED, 0);
}
