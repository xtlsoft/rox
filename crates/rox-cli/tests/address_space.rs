//! Guest address-space layout and the instruction shapes language runtimes need at startup.
//!
//! `guests/address_space.c` exercises what Go, HotSpot, jemalloc and System V users ask of the
//! address space: PROT_NONE arenas at hint addresses (Go's arm64 runtime), a 12 GiB
//! `MAP_NORESERVE` heap reservation committed piecewise (HotSpot), fixed maps and hints near
//! the top of the 47-bit range, `MADV_DONTNEED` zeroing private anonymous pages (jemalloc's
//! probe), `mincore`/`msync`, a `shmat` at a high fixed address and a large `mremap`.
//! `guests/sp_frames.c` covers `and sp, x9, #imm` frame alignment (rustc) and multi-register
//! `.1d` LD1/ST1 lists (HotSpot), which used to crash both rustup and the JVM.
//!
//! Every guest prints one line per check, so T0 (interp), T1 and T2 must match qemu-aarch64
//! line for line. A missing cross compiler or qemu skips the test.

use std::path::{Path, PathBuf};
use std::process::Command;

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-aspace-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static", "-Wno-unused-result"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Run `command` under a timeout and return (exit code, stdout, stderr).
fn run(program: &str, args: &[&str]) -> (i32, String, String) {
    let mut command = Command::new("timeout");
    command.arg("120").arg(program).args(args);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_SYSROOT",
        "ROX_AOT_CACHE",
        "ROX_PIE_BASE",
    ] {
        command.env_remove(name);
    }
    let output = command.output().expect("spawn");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Compile `source` and require T0, T1, T2 and qemu-aarch64 to print the same lines and exit 0.
fn differential(label: &str, source: &str) {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) || !have("qemu-aarch64") {
        eprintln!("skipping {label}: {CROSS_CC}, qemu-aarch64 or {SYSROOT} is missing");
        return;
    }
    let dir = scratch(label);
    let guest = compile(&dir, label, source);
    let guest = guest.to_str().unwrap();
    let (code, reference, stderr) = run("qemu-aarch64", &[guest]);
    assert_eq!(code, 0, "{label}: qemu failed:\n{reference}{stderr}");
    assert!(!reference.is_empty());
    for engine in ["interp", "t1", "t2"] {
        let (code, out, stderr) = run(env!("CARGO_BIN_EXE_rox"), &["--engine", engine, guest]);
        assert_eq!(
            out, reference,
            "{label}: {engine} differs from qemu-aarch64\nstderr:\n{stderr}"
        );
        assert_eq!(code, 0, "{label} under {engine} exited {code}:\n{stderr}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn runtime_reservations_hints_fixed_maps_and_madvise() {
    differential("address_space", include_str!("guests/address_space.c"));
}

#[test]
fn sp_logical_immediates_and_d_register_lists() {
    differential("sp_frames", include_str!("guests/sp_frames.c"));
}
