//! Differential test for the SVE forms the original family decoders left unallocated or
//! misdecoded (indexed FMLA/FMLS/FMUL, the unsigned and wide compares, the whole gather /
//! scatter family, CLAST/LAST, CPY, the unpacks, saturating arithmetic and increments, the
//! reversed predicated forms, predicate logic and permutes, LD1R widening, LD1RQ, ADR, INSR,
//! EXT, INCP/DECP, and the LD2/LD3/LD4/LDNT1 scalar forms).
//!
//! The guest (tests/guests/sve_gap.{c,S}) runs every instruction over seeded register files
//! and prints one hash per test; rox must match qemu-aarch64 `-cpu max` at 128, 256 and 512
//! bits under T1 and T2, and at 256 bits under the interpreter. Skipped without the cross
//! compiler or qemu.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const C_SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/sve_gap.c");
const S_SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/sve_gap.S");
/// Tests per rox process: the guest's 500+ large straight-line functions overflow the
/// user-mode T1 code cache in a single run (the user-mode dispatcher does not recycle it).
const CHUNK: usize = 50;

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
            if !have(CROSS_CC) || !have(QEMU) {
                eprintln!("skipping: {CROSS_CC} or {QEMU} is missing");
                return None;
            }
            let dir = std::env::temp_dir().join(format!("rox-sve-gap-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("sve_gap");
            let output = Command::new(CROSS_CC)
                .args([C_SOURCE, S_SOURCE, "-o"])
                .arg(&exe)
                .args(["-static", "-no-pie", "-O1", "-march=armv9-a+sve2"])
                .output()
                .ok()?;
            if !output.status.success() {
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

/// Output lines after the `vl ... tests ...` header.
fn body(text: &str) -> Vec<String> {
    text.lines().skip(1).map(str::to_owned).collect()
}

fn qemu(vl_bytes: u32) -> Vec<String> {
    let output = Command::new(QEMU)
        .args(["-cpu", &format!("max,sve-default-vector-length={vl_bytes}")])
        .arg(guest().unwrap())
        .output()
        .expect("run qemu");
    assert!(output.status.success(), "qemu failed: {output:?}");
    body(&String::from_utf8_lossy(&output.stdout))
}

fn rox(engine: &str, vl_bytes: u32, first: usize, count: usize) -> Vec<String> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    let output = command
        .env("ROX_SVE_VL", (vl_bytes * 8).to_string())
        .args(["--engine", engine, "--persona", "max"])
        .arg(guest().unwrap())
        .args([first.to_string(), count.to_string()])
        .output()
        .expect("run rox");
    assert!(
        output.status.success(),
        "rox --engine {engine} (vl {vl_bytes}) failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    body(&String::from_utf8_lossy(&output.stdout))
}

fn compare(engine: &str, vl_bytes: u32, chunk: usize) {
    let reference = qemu(vl_bytes);
    assert!(reference.len() > 500, "guest ran too few tests");
    let mut ours = Vec::new();
    let mut first = 0;
    while first < reference.len() {
        ours.extend(rox(engine, vl_bytes, first, chunk));
        first += chunk;
    }
    let mismatches: Vec<String> = reference
        .iter()
        .zip(&ours)
        .filter(|(a, b)| a != b)
        .map(|(a, b)| format!("  qemu {a}\n  rox  {b}"))
        .collect();
    assert_eq!(ours.len(), reference.len(), "engine {engine} vl {vl_bytes}");
    assert!(
        mismatches.is_empty(),
        "engine {engine} at {} bits differs from qemu in {} tests:\n{}",
        vl_bytes * 8,
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
fn interp_matches_qemu_at_256_bits() {
    if guest().is_none() {
        return;
    }
    compare("interp", 32, 100_000);
}

#[test]
fn t1_matches_qemu_at_128_256_512_bits() {
    if guest().is_none() {
        return;
    }
    for vl in [16, 32, 64] {
        compare("t1", vl, CHUNK);
    }
}

#[test]
fn t2_matches_qemu_at_128_256_512_bits() {
    if guest().is_none() {
        return;
    }
    for vl in [16, 32, 64] {
        compare("t2", vl, CHUNK);
    }
}

/// glibc libmvec's SVE variants (`_ZGVsMxv_sin`, ...), reached through GCC's OpenMP-SIMD
/// vectorisation: every SVE persona used to SIGILL in them.
#[test]
fn libmvec_sve_variants_match_qemu() {
    if guest().is_none() {
        return;
    }
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/sve_mvec.c");
    let exe = guest().unwrap().with_file_name("sve_mvec");
    let output = Command::new(CROSS_CC)
        .arg(source)
        .arg("-o")
        .arg(&exe)
        .args([
            "-O3",
            "-ffast-math",
            "-fopenmp-simd",
            "-march=armv8.2-a+sve",
            "-static",
            "-lmvec",
            "-lm",
        ])
        .output()
        .expect("run the cross compiler");
    if !output.status.success() {
        eprintln!(
            "skipping: no static libmvec: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    for vl in [16u32, 64] {
        let reference = Command::new(QEMU)
            .args(["-cpu", &format!("max,sve-default-vector-length={vl}")])
            .arg(&exe)
            .output()
            .expect("run qemu");
        assert!(reference.status.success());
        let reference = String::from_utf8_lossy(&reference.stdout).into_owned();
        assert!(reference.lines().count() > 40);
        for engine in ["interp", "t1", "t2"] {
            let ours = Command::new(env!("CARGO_BIN_EXE_rox"))
                .env_remove("ROX_PERSONA")
                .env("ROX_SVE_VL", (vl * 8).to_string())
                .args(["--engine", engine, "--persona", "sve"])
                .arg(&exe)
                .output()
                .expect("run rox");
            assert!(
                ours.status.success(),
                "rox --engine {engine}: {}",
                String::from_utf8_lossy(&ours.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&ours.stdout),
                reference,
                "engine {engine} at {} bits",
                vl * 8
            );
        }
    }
}
