//! Differential test for the NEON subset.
//!
//! Builds crates/rox-interp/tests/guests/neon_scan.c with the AArch64 cross compiler, runs it
//! under qemu-aarch64 and under the T0 interpreter (through rox-linux-user's loader and syscall
//! layer), and requires byte-identical stdout and exit status. The fixture covers the classes
//! added for ld.so's strlen (LD1 multiple structures, CMEQ, SHRN), TBL/TBX, SDOT/UDOT,
//! SQDMULH/SQRDMULH, SSHLL/USHLL, CNT/ADDV and MVNI.
//!
//! The test skips (rather than fails) when the cross compiler or qemu is unavailable, because
//! the rest of the suite must run on hosts without them.

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

fn have_tool(program: &str) -> bool {
    Command::new(program)
        .arg("--version")
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

#[test]
fn neon_string_scan_matches_qemu() {
    if !have_tool("aarch64-linux-gnu-gcc") || !have_tool("qemu-aarch64") {
        eprintln!("neon fixture: cross compiler or qemu-aarch64 missing; skipping");
        return;
    }
    let root = repo_root();
    let out_dir = root.join("target/neon-fixture");
    std::fs::create_dir_all(&out_dir).expect("create fixture directory");
    let exe = out_dir.join("neon_scan");
    let source = root.join("crates/rox-interp/tests/guests/neon_scan.c");

    let status = Command::new("aarch64-linux-gnu-gcc")
        .args([
            "-nostdlib",
            "-static",
            "-O2",
            "-fno-builtin",
            "-fno-stack-protector",
            "-Wl,--build-id=none",
            "-march=armv8.2-a+dotprod",
            "-o",
        ])
        .arg(&exe)
        .arg(&source)
        .status()
        .expect("run cross compiler");
    assert!(status.success(), "fixture failed to build");

    let guest_env: [String; 0] = [];
    let expected = Command::new("qemu-aarch64")
        .arg(&exe)
        .env_clear()
        .output()
        .expect("run qemu-aarch64");
    assert!(
        expected.status.success(),
        "qemu fixture failed: {}",
        String::from_utf8_lossy(&expected.stderr)
    );

    let stdout_path = out_dir.join("neon_scan.stdout");
    let stderr_path = out_dir.join("neon_scan.stderr");
    let stdout = std::fs::File::create(&stdout_path).expect("create stdout capture");
    let stderr = std::fs::File::create(&stderr_path).expect("create stderr capture");
    let mut options = rox_linux_user::RunOptions::default();
    options.fds.redirect_file(1, stdout);
    options.fds.redirect_file(2, stderr);

    let exe_text = exe.to_str().expect("utf-8 path").to_string();
    let argv = [exe_text.clone()];
    let got = rox_linux_user::run_static_with(&exe_text, &argv, &guest_env, options)
        .expect("rox-linux-user run");
    let actual = std::fs::read(&stdout_path).expect("read captured stdout");
    let diagnostics = std::fs::read_to_string(&stderr_path).unwrap_or_default();

    assert_eq!(
        String::from_utf8_lossy(&actual),
        String::from_utf8_lossy(&expected.stdout),
        "NEON fixture stdout mismatch; guest stderr: {diagnostics}"
    );
    assert_eq!(
        got.code,
        expected.status.code().expect("qemu exit code"),
        "NEON fixture exit status mismatch; guest stderr: {diagnostics}"
    );
}
