//! SMOV and vector FABS/FNEG: T1/T2 templates must match qemu (and the interpreter) bit for
//! bit, including NaN payloads, infinities, signed zeros and the zeroed upper half for Q = 0.

use std::path::PathBuf;
use std::process::Command;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/simd_lane_sign.c");

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn build() -> Option<PathBuf> {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} is missing");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("rox-simd-lane-sign-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let exe = dir.join("simd_lane_sign");
    let output = Command::new(CROSS_CC)
        .arg(SOURCE)
        .arg("-o")
        .arg(&exe)
        .args(["-static", "-O1", "-march=armv8.2-a+fp16"])
        .output()
        .expect("run the cross compiler");
    assert!(
        output.status.success(),
        "cross compiler rejected the guest: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(exe)
}

fn stdout(command: &mut Command) -> String {
    let output = command.output().expect("run the guest");
    assert!(output.status.success(), "guest failed: {output:?}");
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

#[test]
fn smov_and_vector_fp_sign_match_qemu_on_every_engine() {
    let Some(exe) = build() else { return };
    let reference = if have(QEMU) {
        stdout(Command::new(QEMU).args(["-cpu", "max"]).arg(&exe))
    } else {
        "0bf1ffeaa1ff0fd0".to_string()
    };
    assert_eq!(reference, "0bf1ffeaa1ff0fd0", "qemu reference changed");
    for engine in ["interp", "t1", "t2"] {
        let got = stdout(
            Command::new(env!("CARGO_BIN_EXE_rox"))
                .args(["run", "--engine", engine])
                .arg(&exe)
                .env("ROX_CODE_CACHE", "0")
                .env_remove("ROX_ENGINE")
                .env_remove("ROX_T2"),
        );
        assert_eq!(got, reference, "engine {engine}");
    }
}
