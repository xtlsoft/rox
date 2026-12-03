//! CLI persona selection: parsing, environment precedence and the guest-visible HWCAP bits.
//!
//! The probe is a small statically linked AArch64 program that reads AT_HWCAP/AT_HWCAP2 with
//! getauxval, reads the SME ID registers with MRS and prints the six bits the personas differ
//! in plus the SME2 advertisement: HWCAP2_SME2 (bit 37), ID_AA64PFR1_EL1.SME,
//! ID_AA64SMFR0_EL1.SMEver, SMCR_EL1.EZT0 and the `sme2` token in /proc/cpuinfo Features.
//! It is compiled at test time with the cross compiler; like the SVE tests, the test is
//! skipped when that toolchain or the aarch64 sysroot is unavailable. The auxv, MRS and
//! /proc/cpuinfo views must agree in all three dispatchers (docs/SME.md section 4).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const SYSROOT: &str = "/usr/aarch64-linux-gnu";

const PROBE_SOURCE: &str = r#"
#include <stdio.h>
#include <string.h>
#include <sys/auxv.h>
// The MRS instructions are hand-encoded so the probe keeps compiling for armv8-a; the
// opcodes are the architectural S3_0_C0_C4_5 / S3_0_C0_C4_1 / S3_0_C1_C2_6 encodings.
static unsigned long mrs_smfr0(void) {
    register unsigned long v asm("x0");
    __asm__ volatile(".inst 0xd53804a0" : "=r"(v));
    return v;
}
static unsigned long mrs_pfr1(void) {
    register unsigned long v asm("x0");
    __asm__ volatile(".inst 0xd5380420" : "=r"(v));
    return v;
}
static unsigned long mrs_smcr1(void) {
    register unsigned long v asm("x0");
    __asm__ volatile(".inst 0xd53812c0" : "=r"(v));
    return v;
}
// Read /proc/cpuinfo exactly as a guest feature parser does: take the Features line and
// match the space-separated token.
static int cpuinfo_has(const char *want) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0;
    char line[4096];
    int found = 0;
    while (!found && fgets(line, sizeof line, f)) {
        char *colon = strchr(line, ':');
        if (!colon || strncmp(line, "Features", 8) != 0) continue;
        if (line[8] != ' ' && line[8] != '\t') continue;
        *colon = 0;
        for (char *tok = strtok(colon + 1, " \t\r\n"); tok; tok = strtok(0, " \t\r\n"))
            if (strcmp(tok, want) == 0) { found = 1; break; }
    }
    fclose(f);
    return found;
}
int main(void) {
    unsigned long h = getauxval(AT_HWCAP);
    unsigned long h2 = getauxval(AT_HWCAP2);
    printf("sve=%d sve2=%d sme=%d asimd=%d i8mm=%d bf16=%d sme2=%d pfr1sme=%d smfr0sme=%d ezt0=%d ci_sme2=%d\n",
        !!(h & (1UL << 22)), !!(h2 & (1UL << 1)), !!(h2 & (1UL << 23)),
        !!(h & (1UL << 1)), !!(h2 & (1UL << 13)), !!(h2 & (1UL << 14)),
        !!(h2 & (1UL << 37)), (int)((mrs_pfr1() >> 24) & 0xf),
        (int)((mrs_smfr0() >> 56) & 0xf), !!(mrs_smcr1() & (1UL << 30)),
        cpuinfo_has("sme2"));
    return 0;
}
"#;

static PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn build_probe() -> Option<PathBuf> {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping persona guest: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("rox-cli-persona-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let source = dir.join("probe.c");
    std::fs::write(&source, PROBE_SOURCE).ok()?;
    let exe = dir.join("probe");
    let output = Command::new(CROSS_CC)
        .arg(&source)
        .arg("-o")
        .arg(&exe)
        .args(["-static", "-O2", "-march=armv8-a"])
        .output()
        .ok()?;
    assert!(
        output.status.success(),
        "cross compiler failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(exe)
}

fn probe() -> Option<&'static Path> {
    PROBE.get_or_init(build_probe).as_deref()
}

fn rox() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    // The test must not inherit a persona choice or a tier switch from the invoking shell.
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command
}

fn run_probe(tier: &str, persona_args: &[&str], env_persona: Option<&str>) -> Output {
    let probe = probe().expect("probe exists when the toolchain is present");
    let mut command = rox();
    command.arg("run");
    command.args(persona_args);
    command.arg(probe);
    match tier {
        "T1" => {
            command.env("ROX_JIT", "1").env("ROX_T2", "0");
        }
        "T2" => {
            command.env("ROX_T2", "1");
        }
        _ => {
            command.env("ROX_JIT", "0").env("ROX_T2", "0");
        }
    }
    if let Some(name) = env_persona {
        command.env("ROX_PERSONA", name);
    }
    command.output().expect("run rox")
}

fn expected(name: &str) -> &'static str {
    // The SME personas advertise HWCAP2_SME2, report PFR1.SME = 2 and SMFR0.SMEver = 1, start
    // with SMCR_EL1.EZT0 set and list sme2 in /proc/cpuinfo. Every other persona keeps the
    // whole group clear. pfr1sme/smfr0sme are the raw ID fields (2 and 1, not booleans).
    match name {
        "baseline" => {
            "sve=0 sve2=0 sme=0 asimd=1 i8mm=1 bf16=0 sme2=0 pfr1sme=0 smfr0sme=0 ezt0=0 ci_sme2=0"
        }
        "sve" => {
            "sve=1 sve2=0 sme=0 asimd=1 i8mm=1 bf16=0 sme2=0 pfr1sme=0 smfr0sme=0 ezt0=0 ci_sme2=0"
        }
        "sve2" => {
            "sve=1 sve2=1 sme=0 asimd=1 i8mm=1 bf16=0 sme2=0 pfr1sme=0 smfr0sme=0 ezt0=0 ci_sme2=0"
        }
        "sme" => {
            "sve=1 sve2=1 sme=1 asimd=1 i8mm=1 bf16=0 sme2=1 pfr1sme=2 smfr0sme=1 ezt0=1 ci_sme2=1"
        }
        "sme2" => {
            "sve=1 sve2=1 sme=1 asimd=1 i8mm=1 bf16=0 sme2=1 pfr1sme=2 smfr0sme=1 ezt0=1 ci_sme2=1"
        }
        "max" => {
            "sve=1 sve2=1 sme=1 asimd=1 i8mm=1 bf16=1 sme2=1 pfr1sme=2 smfr0sme=1 ezt0=1 ci_sme2=1"
        }
        other => panic!("unknown persona {other}"),
    }
}

fn assert_output(output: &Output, name: &str, label: &str) {
    assert!(
        output.status.success(),
        "{label} / {name} failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        expected(name),
        "{label} / {name}: HWCAP mismatch (stderr: {})",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn help_documents_every_persona() {
    let output = rox().arg("--help").output().expect("run rox --help");
    assert!(output.status.success());
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(text.contains("--persona"), "{text}");
    for name in ["baseline", "sve", "sve2", "sme", "sme2", "max"] {
        assert!(text.contains(name), "help does not mention {name}: {text}");
    }
    assert!(
        text.contains("--cpu"),
        "help does not mention the alias: {text}"
    );
    assert!(
        text.contains("ROX_PERSONA"),
        "help does not mention the env var: {text}"
    );
}

#[test]
fn rejects_unknown_persona_values_with_usage_errors() {
    for args in [
        vec!["run", "--persona=neoverse", "/nonexistent"],
        vec!["run", "--cpu=neoverse", "/nonexistent"],
        vec!["--persona=neoverse", "run", "/nonexistent"],
    ] {
        let output = rox().args(&args).output().expect("run rox");
        assert_eq!(output.status.code(), Some(125), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("neoverse"), "{args:?}: {stderr}");
        for name in ["baseline", "sve", "sve2", "sme", "sme2", "max"] {
            assert!(
                stderr.contains(name),
                "{args:?} does not list {name}: {stderr}"
            );
        }
    }
    let output = rox().args(["run", "--persona"]).output().expect("run rox");
    assert_eq!(output.status.code(), Some(125));
    assert!(String::from_utf8_lossy(&output.stderr).contains("a value is required"));
}

#[test]
fn guest_observes_each_persona_in_every_dispatcher() {
    if probe().is_none() {
        return;
    }
    for name in ["baseline", "sve", "sve2", "sme", "sme2", "max"] {
        let flag = format!("--persona={name}");
        for tier in ["T0", "T1", "T2"] {
            let output = run_probe(tier, &[flag.as_str()], None);
            assert_output(&output, name, tier);
        }
    }
    // The --cpu alias selects the same projection.
    for tier in ["T0", "T1", "T2"] {
        let output = run_probe(tier, &["--cpu=sme"], None);
        assert_output(&output, "sme", &format!("{tier} --cpu alias"));
    }
}

#[test]
fn environment_selects_the_persona_and_the_flag_wins() {
    if probe().is_none() {
        return;
    }
    for name in ["baseline", "sve", "sve2", "sme", "sme2", "max"] {
        let output = run_probe("T0", &[], Some(name));
        assert_output(&output, name, "ROX_PERSONA");
        let output = run_probe("T1", &[], Some(name));
        assert_output(&output, name, "ROX_PERSONA T1");
    }
    // ROX_CPU is accepted as the legacy alias. Its sve value now has the same meaning as the
    // CLI flag, so this pins the deliberate split between sve (SVE1) and sve2.
    let mut command = rox();
    command
        .args(["run"])
        .arg(probe().unwrap())
        .env("ROX_ENGINE", "interp")
        .env("ROX_CPU", "sve");
    let output = command.output().expect("run rox");
    assert_output(&output, "sve", "ROX_CPU=sve");

    // An explicit flag overrides ROX_PERSONA.
    let output = run_probe("T0", &["--persona=sme"], Some("baseline"));
    assert_output(&output, "sme", "flag over ROX_PERSONA");
}

#[test]
fn invalid_environment_persona_is_rejected() {
    let mut command = rox();
    command
        .args(["run", "/nonexistent"])
        .env("ROX_PERSONA", "neoverse");
    let output = command.output().expect("run rox");
    assert_eq!(output.status.code(), Some(125));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("ROX_PERSONA"), "{stderr}");
    assert!(stderr.contains("neoverse"), "{stderr}");
}
