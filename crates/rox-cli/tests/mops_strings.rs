//! Differential test for the translated FEAT_MOPS sequences, the SVE byte loads and stores
//! behind a partial predicate, the lazy V/Z alias and the libc string routines the modern CPU
//! personas select (their SVE and MOPS `memcpy`/`memset` variants).
//!
//! The guest (tests/guests/mops_strings.c) runs every case over many sizes, alignments and
//! overlaps, with buffers that end at `PROT_NONE` pages and operations that fault into them,
//! and prints one hash line per group. T1 and T2 must print exactly what the interpreter
//! prints, at the default vector length and at 128 bits (`vl16`, the length the T1 fast paths
//! run over the V register file). The lines whose content the architecture fully defines must
//! also equal qemu-aarch64; the prologue-only and fault lines record the implementation's own
//! (option A, whole operation in the prologue) register forms and are engine-against-engine.
//!
//! Skipped when the cross compiler (or, for the qemu half, qemu-aarch64) is unavailable.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/mops_strings.c");

static GUEST: OnceLock<Option<PathBuf>> = OnceLock::new();

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn guest() -> Option<&'static Path> {
    GUEST
        .get_or_init(|| {
            if !have(CROSS_CC) {
                eprintln!("skipping: {CROSS_CC} is missing");
                return None;
            }
            let dir = std::env::temp_dir().join(format!("rox-mops-strings-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("mops_strings");
            let output = Command::new(CROSS_CC)
                .arg(SOURCE)
                .arg("-o")
                .arg(&exe)
                .args(["-static", "-O2", "-march=armv8.2-a+sve"])
                .output()
                .ok()?;
            if !output.status.success() {
                // An older toolchain without FEAT_MOPS: nothing to compare.
                eprintln!(
                    "skipping: cross compiler rejected the guest: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                return None;
            }
            Some(exe)
        })
        .as_deref()
}

fn rox(engine: &str, persona: &str, args: &[&str]) -> String {
    let exe = guest().unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    let output = command
        .args(["--engine", engine, "--persona", persona])
        .arg(exe)
        .args(args)
        .output()
        .expect("run rox");
    assert!(
        output.status.success(),
        "rox --engine {engine} --persona {persona} {args:?} failed ({}): {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout),
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// The interpreter's output for one configuration, checked for the lines that must be there.
fn reference(persona: &str, args: &[&str], mops: bool) -> String {
    let reference = rox("interp", persona, args);
    for line in ["libc ", "sve alias ", "sve edge ", "sve ldff1b "] {
        assert!(
            reference.contains(line),
            "{persona} {args:?}: no `{line}` line"
        );
    }
    assert_eq!(
        reference.contains("mops disjoint ") && reference.contains("mops fault[4] "),
        mops,
        "{persona} {args:?}: FEAT_MOPS lines\n{reference}"
    );
    for line in reference.lines() {
        // No fault where every active byte is mapped; the byte-loop reference agrees.
        if line.starts_with("libc ") || line.starts_with("sve edge ") {
            assert!(line.ends_with("faults=0"), "{persona} {args:?}: {line}");
        }
        if line.starts_with("sve ldff1b ") {
            assert!(line.ends_with("faults=0"), "{persona} {args:?}: {line}");
        }
        if line.starts_with("mops overlap ") {
            assert!(line.ends_with("bad=0"), "{persona} {args:?}: {line}");
        }
    }
    reference
}

fn engines_match(persona: &str, args: &[&str], mops: bool) {
    if guest().is_none() {
        return;
    }
    let reference = reference(persona, args, mops);
    for engine in ["t1", "t2"] {
        let ours = rox(engine, persona, args);
        assert_eq!(
            ours, reference,
            "engine {engine} differs from the interpreter ({persona} {args:?})"
        );
    }
}

#[test]
fn max_persona_engines_match_the_interpreter() {
    engines_match("max", &[], true);
}

#[test]
fn armv9_4_engines_match_the_interpreter() {
    engines_match("armv9.4", &[], true);
}

#[test]
fn neoverse_n2_engines_match_the_interpreter() {
    engines_match("neoverse-n2", &[], false);
}

#[test]
fn engines_match_the_interpreter_at_128_bits() {
    engines_match("armv9.4", &["vl16"], true);
    engines_match("neoverse-n2", &["vl16"], false);
}

/// Everything except the implementation-defined prologue and fault register forms is what
/// qemu computes: the libc results, the completed MOPS sequences (memory and final
/// registers), and every SVE line including the fault addresses and the first-fault counts.
#[test]
fn architectural_lines_match_qemu() {
    if guest().is_none() {
        return;
    }
    if !have(QEMU) {
        eprintln!("skipping: {QEMU} is missing");
        return;
    }
    let architectural = |text: &str| -> Vec<String> {
        text.lines()
            .filter(|line| !line.starts_with("mops prologue") && !line.starts_with("mops fault"))
            .map(str::to_owned)
            .collect()
    };
    for args in [&[][..], &["vl16"][..]] {
        let qemu = Command::new(QEMU)
            .args(["-cpu", "max,sve-default-vector-length=32"])
            .arg(guest().unwrap())
            .args(args)
            .output()
            .expect("run qemu");
        assert!(qemu.status.success(), "qemu failed: {qemu:?}");
        let qemu = architectural(&String::from_utf8_lossy(&qemu.stdout));
        assert!(qemu.iter().any(|line| line.starts_with("mops overlap ")));
        for engine in ["interp", "t1", "t2"] {
            let ours = architectural(&rox(engine, "max", args));
            assert_eq!(ours, qemu, "engine {engine} {args:?} differs from qemu");
        }
    }
}
