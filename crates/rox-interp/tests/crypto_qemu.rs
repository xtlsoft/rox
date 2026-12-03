//! Differential test for the crypto extensions.
//!
//! Builds crates/rox-interp/tests/guests/crypto_ops.c with the AArch64 cross compiler, runs it
//! under qemu-aarch64 -cpu max and under the T0 interpreter (through rox-linux-user's loader and
//! syscall layer), and requires byte-identical stdout and exit status. The fixture covers
//! AESE/AESD/AESMC/AESIMC (the FIPS-197 AES-128 ciphertext and the round trip back to
//! plaintext), SHA1C/P/M/H/SU0/SU1 and SHA256H/H2/SU0/SU1 (the SHA-1 and SHA-256 known answers
//! for "abc"), all four PMULL/PMULL2 forms on fixed patterns, and a GHASH-style loop that
//! multiplies in GF(2^128) with PMULL, plus one probe per instruction on fixed patterns.
//!
//! The reference output is also pinned to the published vectors, so a broken reference cannot
//! silently bless a broken emulator. The test skips (rather than fails) when the cross compiler
//! or qemu is unavailable, because the rest of the suite must run on hosts without them.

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
fn crypto_ops_match_qemu() {
    if !have_tool("aarch64-linux-gnu-gcc") || !have_tool("qemu-aarch64") {
        eprintln!("crypto fixture: cross compiler or qemu-aarch64 missing; skipping");
        return;
    }
    let root = repo_root();
    let out_dir = root.join("target/crypto-fixture");
    std::fs::create_dir_all(&out_dir).expect("create fixture directory");
    let exe = out_dir.join("crypto_ops");
    let source = root.join("crates/rox-interp/tests/guests/crypto_ops.c");

    let status = Command::new("aarch64-linux-gnu-gcc")
        .args([
            "-nostdlib",
            "-static",
            "-O2",
            "-fno-builtin",
            "-fno-stack-protector",
            "-Wl,--build-id=none",
            "-march=armv8.2-a+crypto",
            "-o",
        ])
        .arg(&exe)
        .arg(&source)
        .status()
        .expect("run cross compiler");
    assert!(status.success(), "fixture failed to build");

    let guest_env: [String; 0] = [];
    let expected = Command::new("qemu-aarch64")
        .arg("-cpu")
        .arg("max")
        .arg(&exe)
        .env_clear()
        .output()
        .expect("run qemu-aarch64");
    assert!(
        expected.status.success(),
        "qemu fixture failed: {}",
        String::from_utf8_lossy(&expected.stderr)
    );

    // Pin the reference to the published vectors before trusting the comparison.
    let reference = String::from_utf8_lossy(&expected.stdout).into_owned();
    assert!(
        reference.contains("aes128_ct 69c4e0d86a7b0430d8cdb78070b4c55a"),
        "qemu AES-128 ciphertext is not the FIPS-197 vector: {reference}"
    );
    assert!(
        reference.contains("aes128_pt 00112233445566778899aabbccddeeff"),
        "qemu AES-128 round trip did not recover the plaintext: {reference}"
    );
    assert!(
        reference.contains("sha1_abc a9993e364706816aba3e25717850c26c9cd0d89d"),
        "qemu SHA-1 digest is not the FIPS 180-4 answer: {reference}"
    );
    assert!(
        reference.contains(
            "sha256_abc ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        ),
        "qemu SHA-256 digest is not the FIPS 180-4 answer: {reference}"
    );
    // PMULL expectations were computed from the polynomial definition and confirmed against
    // qemu; each line is the architectural register in little-endian memory order.
    assert!(
        reference.contains("pmull_d f010c8289878a040b0508868d838e000"),
        "qemu PMULL 1D result is not the carry-less product: {reference}"
    );
    assert!(
        reference.contains("pmull2_d 783df31169035562670471d05458390d"),
        "qemu PMULL2 1D result did not use lane 1: {reference}"
    );
    assert!(
        reference.contains("pmull_h 00001100240035005000410074006500"),
        "qemu PMULL 8H result is not the byte-lane products: {reference}"
    );
    assert!(
        reference.contains("pmull2_h c000d100e400f50090008100b400a500"),
        "qemu PMULL2 8H result did not use the upper bytes: {reference}"
    );
    assert!(
        reference.contains("ghash 2a9ecd93f02a5d932e6a4c31e6d338f9"),
        "qemu GHASH result is not the reference product: {reference}"
    );

    let stdout_path = out_dir.join("crypto_ops.stdout");
    let stderr_path = out_dir.join("crypto_ops.stderr");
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
        reference,
        "crypto fixture stdout mismatch; guest stderr: {diagnostics}"
    );
    assert_eq!(
        got.code,
        expected.status.code().expect("qemu exit code"),
        "crypto fixture exit status mismatch; guest stderr: {diagnostics}"
    );
}
