//! The guest FP environment on every engine, against qemu-aarch64 (tests/guests/fp_env.c):
//! FPCR's trap-enable bits are RES0, and an asynchronous signal handler that touches FPSR,
//! FPCR and the V registers leaves an FP loop that reads FPSR inline exactly as it was.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/fp_env.c");

static GUEST: OnceLock<Option<PathBuf>> = OnceLock::new();

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn guest() -> Option<&'static PathBuf> {
    GUEST
        .get_or_init(|| {
            if !have(CROSS_CC) {
                eprintln!("skipping: {CROSS_CC} is missing");
                return None;
            }
            let dir = std::env::temp_dir().join(format!("rox-fp-env-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("fp_env");
            let output = Command::new(CROSS_CC)
                .arg(SOURCE)
                .arg("-o")
                .arg(&exe)
                .args(["-static", "-O2", "-ffp-contract=off", "-lpthread"])
                .output()
                .expect("run the cross compiler");
            assert!(
                output.status.success(),
                "cross compiler rejected the guest: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            Some(exe)
        })
        .as_ref()
}

fn rox(exe: &Path, case: &str, engine: &str, threads: &str) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.args(["run", "--engine", engine]).arg(exe).arg(case);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_FP_TRAP",
        "ROX_FP_TRAP_STORM",
    ] {
        command.env_remove(name);
    }
    command
        .env("ROX_CODE_CACHE", "0")
        .env("ROX_THREADS", threads);
    let out = command.output().expect("spawn rox");
    assert!(
        out.status.success(),
        "{engine} {case} failed: {:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn qemu(exe: &Path, case: &str) -> Option<String> {
    if !have(QEMU) {
        return None;
    }
    let out = Command::new(QEMU)
        .arg(exe)
        .arg(case)
        .output()
        .expect("run qemu");
    assert!(out.status.success(), "qemu failed on {case}");
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn fpcr_trap_enables_read_back_as_zero() {
    let Some(exe) = guest() else {
        return;
    };
    let reference = rox(exe, "fpcr", "interp", "parallel");
    assert!(reference.contains("fpcr 1f00 -> 0\n"), "{reference}");
    assert!(reference.contains("fpcr 9f00 -> 0\n"), "{reference}");
    assert!(
        reference.contains("fpcr 3c00000 -> 3c00000\n"),
        "{reference}"
    );
    if let Some(qemu) = qemu(exe, "fpcr") {
        assert_eq!(reference, qemu, "the interpreter disagrees with qemu");
    }
    for engine in ["t1", "t2"] {
        assert_eq!(rox(exe, "fpcr", engine, "parallel"), reference, "{engine}");
    }
}

#[test]
fn timer_signals_leave_an_inline_fpsr_loop_alone() {
    let Some(exe) = guest() else {
        return;
    };
    let reference = qemu(exe, "sig").unwrap_or_else(|| rox(exe, "sig", "interp", "parallel"));
    assert!(reference.contains("badcr=0\n"), "{reference}");
    for engine in ["interp", "t1", "t2"] {
        for threads in ["parallel", "coop"] {
            for round in 0..3 {
                let out = rox(exe, "sig", engine, threads);
                assert_eq!(out, reference, "{engine} {threads} round {round}");
            }
        }
    }
}
