//! Differential test for the Armv8.x/9.x scalar extensions (WS-D): FEAT_CSSC, FlagM/FlagM2,
//! JSCVT, SHA512/SHA3/SM3/SM4, MOPS, LRCPC/LRCPC2, non-hint PAuth, RNG, SSBS/DIT, HBC, SB and
//! DPB. The guest (tests/guests/isa_ext.c) prints deterministic hashes; rox's output under
//! every engine with the max persona must equal qemu-aarch64 `-cpu max`. FEAT_LRCPC3, which
//! qemu does not implement, is checked against known answers.
//!
//! Skipped when the cross compiler (or, for the qemu half, qemu-aarch64) is unavailable.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/isa_ext.c");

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
            let dir = std::env::temp_dir().join(format!("rox-isa-ext-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("isa_ext");
            let output = Command::new(CROSS_CC)
                .arg(SOURCE)
                .arg("-o")
                .arg(&exe)
                .args([
                    "-static",
                    "-O1",
                    "-march=armv9.4-a+cssc+mops+rcpc3+sha3+sm4+rng+flagm2+pauth+sb+ssbs",
                ])
                .output()
                .ok()?;
            if !output.status.success() {
                // An older toolchain without the v9.4 extensions: nothing to compare.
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

fn rox(engine: &str, args: &[&str]) -> String {
    let exe = guest().unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    let output = command
        .args(["--engine", engine, "--persona", "max"])
        .arg(exe)
        .args(args)
        .output()
        .expect("run rox");
    assert!(
        output.status.success(),
        "rox --engine {engine} failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn every_engine_matches_qemu_cpu_max() {
    if guest().is_none() {
        return;
    }
    if !have(QEMU) {
        eprintln!("skipping: {QEMU} is missing");
        return;
    }
    let reference = Command::new(QEMU)
        .args(["-cpu", "max"])
        .arg(guest().unwrap())
        .output()
        .expect("run qemu");
    assert!(reference.status.success(), "qemu failed: {reference:?}");
    let reference = String::from_utf8_lossy(&reference.stdout).into_owned();
    assert!(reference.contains("crypto ") && reference.contains("mops[8]"));
    for engine in ["interp", "t1", "t2"] {
        let ours = rox(engine, &[]);
        assert_eq!(
            ours, reference,
            "engine {engine} differs from qemu -cpu max"
        );
    }
}

#[test]
fn lrcpc3_known_answers() {
    if guest().is_none() {
        return;
    }
    // ldiapp [buf+1] -> 22 33; ldiapp [buf], #16 -> 11 22 (p = buf+2); ldapr [p], #8 -> 33
    // (p = buf+3); stilp 99,aa at [p-16]! (p = buf+1); stlr bb at [p-8]! (p = buf+0);
    // ldap1 v.d[1] <- buf[6] = 77, stl1 v.d[1] -> buf[7].
    let expected = "rcpc3 22 33 11 22 33 0 | bb 99 aa 44 55 66 77 77";
    for engine in ["interp", "t1", "t2"] {
        let ours = rox(engine, &["rcpc3"]);
        let line = ours
            .lines()
            .find(|line| line.starts_with("rcpc3"))
            .unwrap_or("");
        assert_eq!(line, expected, "engine {engine}");
    }
}
