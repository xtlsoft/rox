//! Interactive shells on a real pty under every engine (tests/pty/interactive.py).
//!
//! The Python harness starts `rox --rootfs <alpine> /bin/sh -i` as a pty's session leader and
//! types at it: a command, `sleep 10` + Ctrl-Z / `jobs` / `fg` / Ctrl-C, `bg` + `wait`, a
//! TIOCSWINSZ resize seen by `stty size` and by a foreground job's SIGWINCH trap, busybox vi
//! and less, and rox started from a job-control host bash (Ctrl-Z/`fg` of rox itself). The
//! Ubuntu bash cases run too when `ROX_UBUNTU_ROOT` (or ~/.cache/rox-rootfs/ubuntu) exists.
//!
//! Skips when python3 or the Alpine root (`ROX_ALPINE_ROOT`, `target/apps/root-aarch64` from
//! tools/bench/apps.sh, or the main checkout's copy) is missing.

use std::path::{Path, PathBuf};
use std::process::Command;

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

fn alpine_root() -> Option<PathBuf> {
    let candidates = [
        std::env::var_os("ROX_ALPINE_ROOT").map(PathBuf::from),
        Some(workspace().join("target/apps/root-aarch64")),
        Some(PathBuf::from(
            "/home/ubuntu/repos/rox/target/apps/root-aarch64",
        )),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|root| root.join("bin/busybox").is_file())
}

#[test]
fn interactive_shells_do_job_control_on_a_pty() {
    let have_python = Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());
    let Some(alpine) = alpine_root() else {
        eprintln!("skipping pty shell test: no Alpine aarch64 root");
        return;
    };
    if !have_python {
        eprintln!("skipping pty shell test: python3 is missing");
        return;
    }
    let ubuntu = std::env::var_os("ROX_UBUNTU_ROOT")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".cache/rox-rootfs/ubuntu"))
        })
        .filter(|root| root.join("bin/bash").exists());
    let mut command = Command::new("python3");
    command
        .arg(workspace().join("tests/pty/interactive.py"))
        .arg("--rox")
        .arg(env!("CARGO_BIN_EXE_rox"))
        .arg("--engines")
        .arg("interp,t1,t2")
        .arg("--alpine")
        .arg(&alpine);
    match &ubuntu {
        Some(root) => {
            command.arg("--ubuntu").arg(root);
        }
        None => {
            command.arg("--root").arg("alpine");
        }
    }
    let output = command.output().expect("run the pty harness");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "pty harness failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("PASS"),
        "pty harness ran no case:\n{stdout}"
    );
}
