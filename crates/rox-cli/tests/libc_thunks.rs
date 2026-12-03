//! Differential test for the native libc routines (crates/rox-thunks, `ROX_THUNKS`).
//!
//! The guest (crates/rox-cli/tests/guests/libc_thunks.c) calls memcpy, memmove, memset, memcmp, strlen,
//! strchr, strchrnul, memchr and strcmp over random sizes, alignments and overlaps, next to
//! `PROT_NONE` pages, and with calls that fault into protected pages under a handler that
//! records the fault address and the destination's contents and resumes; it also changes a
//! recognised routine's code. It is built static against glibc and, when the Alpine aarch64
//! root is available, dynamic against Alpine's musl.
//!
//! Every engine and thread mode with the native routines on must print exactly what the
//! guest code prints with them off (`ROX_THUNKS=0`), which must report that it ran natively at
//! all; the lines that do not involve faults must also equal qemu-aarch64. (The fault lines
//! are rox-against-rox: qemu reports a different address for a store that crosses into the
//! protected page, which the architecture allows. The interpreter agrees with T1/T2 on all
//! of them; it is too slow over this guest to run here.) A second run replays the native
//! blocks from the transparent code cache.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/libc_thunks.c");

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .is_ok_and(|status| status.success())
}

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

fn alpine_root() -> Option<PathBuf> {
    [
        std::env::var_os("ROX_ALPINE_ROOT").map(PathBuf::from),
        Some(workspace().join("target/apps/root-aarch64")),
        Some(PathBuf::from(
            "/home/ubuntu/repos/rox/target/apps/root-aarch64",
        )),
    ]
    .into_iter()
    .flatten()
    .find(|root| root.join("lib/ld-musl-aarch64.so.1").is_file())
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-libc-thunks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(out: &Path, args: &[&str]) -> bool {
    let output = Command::new(CROSS_CC)
        .arg(SOURCE)
        .arg("-o")
        .arg(out)
        .args(["-O2", "-fno-builtin"])
        .args(args)
        .output()
        .expect("run the cross compiler");
    if !output.status.success() {
        eprintln!(
            "compile failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    output.status.success()
}

/// (guest, sysroot): the glibc build.
fn glibc_guest() -> Option<&'static Path> {
    static GUEST: OnceLock<Option<PathBuf>> = OnceLock::new();
    GUEST
        .get_or_init(|| {
            if !have(CROSS_CC) {
                eprintln!("skipping: {CROSS_CC} is missing");
                return None;
            }
            let exe = scratch().join("libc_thunks_glibc");
            compile(&exe, &["-static"]).then_some(exe)
        })
        .as_deref()
}

/// The musl build: linked against Alpine's ld-musl with the guest's own `_start`.
fn musl_guest() -> Option<&'static (PathBuf, PathBuf)> {
    static GUEST: OnceLock<Option<(PathBuf, PathBuf)>> = OnceLock::new();
    GUEST
        .get_or_init(|| {
            if !have(CROSS_CC) {
                eprintln!("skipping: {CROSS_CC} is missing");
                return None;
            }
            let Some(root) = alpine_root() else {
                eprintln!("skipping the musl half: no Alpine aarch64 root");
                return None;
            };
            let exe = scratch().join("libc_thunks_musl");
            let musl = root.join("lib/ld-musl-aarch64.so.1");
            let ok = compile(
                &exe,
                &[
                    "-DMUSL_CRT",
                    "-fno-stack-protector",
                    "-U_FORTIFY_SOURCE",
                    "-D_FORTIFY_SOURCE=0",
                    "-fno-pie",
                    "-no-pie",
                    "-nostdlib",
                    "-nostartfiles",
                    musl.to_str().unwrap(),
                    "-Wl,--dynamic-linker=/lib/ld-musl-aarch64.so.1",
                ],
            );
            ok.then_some((exe, root))
        })
        .as_ref()
}

/// Run the guest under rox; returns (stdout, stderr).
fn rox(exe: &Path, sysroot: Option<&Path>, engine: &str, env: &[(&str, &str)]) -> (String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command.env("ROX_CODE_CACHE", "0");
    for (key, value) in env {
        command.env(key, value);
    }
    command.args(["--stats", "--engine", engine]);
    if let Some(root) = sysroot {
        command.arg("-L").arg(root);
    }
    let output = command.arg(exe).output().expect("run rox");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "rox --engine {engine} {env:?} failed ({}): {stderr}\n{stdout}",
        output.status
    );
    (stdout, stderr)
}

fn native_entries(stderr: &str) -> u64 {
    stderr
        .lines()
        .find_map(|line| line.trim().strip_prefix("native libc:"))
        .and_then(|rest| rest.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

fn without_faults(out: &str) -> String {
    out.lines()
        .filter(|line| !line.starts_with("fault"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn check(exe: &Path, sysroot: Option<&Path>) {
    let (reference, stderr) = rox(exe, sysroot, "t2", &[("ROX_THUNKS", "0")]);
    assert_eq!(
        native_entries(&stderr),
        0,
        "ROX_THUNKS=0 still ran native routines"
    );
    for group in [
        "copy ",
        "set ",
        "scan ",
        "compare ",
        "fault memcpy ",
        "fault strlen ",
        "smc ",
    ] {
        assert!(reference.contains(group), "no `{group}` line:\n{reference}");
    }
    // The SMC case: the changed code ran (2000 calls returning 42).
    assert!(reference.contains("smc 47000 84000"), "{reference}");
    for (engine, env) in [
        ("t2", &[][..]),
        ("t1", &[][..]),
        ("t2", &[("ROX_THREADS", "coop")][..]),
        ("t1", &[("ROX_T1_INLINE_CALLS", "0")][..]),
    ] {
        let (out, stderr) = rox(exe, sysroot, engine, env);
        assert!(
            native_entries(&stderr) >= 4,
            "{engine} {env:?}: the native routines did not engage:\n{stderr}"
        );
        assert_eq!(out, reference, "{engine} {env:?} differs from ROX_THUNKS=0");
    }
    // Replayed from the transparent code cache: the native blocks and their fault recovery.
    let cache = scratch().join(format!(
        "cache-{}",
        exe.file_name().unwrap().to_string_lossy()
    ));
    let dir = cache.to_str().unwrap();
    for round in 0..2 {
        let (out, _) = rox(
            exe,
            sysroot,
            "t2",
            &[("ROX_CODE_CACHE", "1"), ("ROX_CODE_CACHE_DIR", dir)],
        );
        assert_eq!(out, reference, "code cache round {round}");
    }
    if have(QEMU) {
        let mut qemu = Command::new(QEMU);
        if let Some(root) = sysroot {
            qemu.arg("-L").arg(root);
        }
        let output = qemu.arg(exe).output().expect("run qemu");
        assert!(output.status.success());
        let expect = String::from_utf8_lossy(&output.stdout);
        assert_eq!(
            without_faults(&reference),
            without_faults(&expect),
            "rox vs qemu"
        );
    }
}

#[test]
fn glibc_routines_match_the_guest_code() {
    if let Some(exe) = glibc_guest() {
        check(exe, None);
    }
}

#[test]
fn musl_routines_match_the_guest_code() {
    if let Some((exe, root)) = musl_guest() {
        check(exe, Some(root));
    }
}
