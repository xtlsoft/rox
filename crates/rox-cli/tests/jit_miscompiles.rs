//! Differential regression test for three miscompiles that broke real programs: T1's EON-with-ZR
//! move alias (all ones instead of a complement), T1's flag classification of a shifted MVN
//! (the host shift clobbered live guest flags), and LDPSW zero-extending on every engine.
//!
//! The guest (tests/guests/jit_miscompiles.c) runs each kernel hot so the translators compile it;
//! every engine must print exactly what qemu-aarch64 prints. Skipped without the cross compiler
//! or qemu.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/guests/jit_miscompiles.c"
);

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
            let dir = std::env::temp_dir().join(format!("rox-jit-miscompiles-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("jit_miscompiles");
            let output = Command::new(CROSS_CC)
                .arg(SOURCE)
                .arg("-o")
                .arg(&exe)
                .args(["-static", "-O1"])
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

fn qemu(exe: &Path) -> String {
    let output = Command::new(QEMU).arg(exe).output().expect("run qemu");
    assert!(output.status.success(), "qemu failed: {output:?}");
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn rox(exe: &Path, engine: &str) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    let output = command
        .args(["--engine", engine])
        .arg(exe)
        .output()
        .expect("run rox");
    assert!(output.status.success(), "rox --engine {engine} failed: {output:?}");
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn eon_mvn_and_ldpsw_match_qemu_on_every_engine() {
    let Some(exe) = guest() else { return };
    let reference = qemu(exe);
    for engine in ["interp", "t1", "t2"] {
        assert_eq!(rox(exe, engine), reference, "engine {engine} diverges from qemu");
    }
}
