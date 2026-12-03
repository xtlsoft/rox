//! Differential test for call inlining (`ROX_T1_INLINE_CALLS`, on by default): small leaf
//! callees translated in line with their callers.
//!
//! The guest (tests/guests/inline_calls.c) calls leaves from a hot loop (one of them leaves
//! the inlined code through a side exit), from recursion far deeper than the paired-call
//! limit, with a fault inside the leaf that a handler `longjmp`s out of, and from a writable
//! page whose leaf is rewritten between two runs. Every engine, both thread runtimes and the
//! kill switch must print exactly what the interpreter prints (and what qemu-aarch64 prints,
//! when it is installed). The default runs must really have inlined calls, otherwise the test
//! would pass vacuously. Skipped without the cross compiler.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/inline_calls.c");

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
            let dir = std::env::temp_dir().join(format!("rox-inline-calls-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("inline_calls");
            let output = Command::new(CROSS_CC)
                .arg(SOURCE)
                .arg("-o")
                .arg(&exe)
                .args(["-static", "-O2"])
                .output()
                .ok()?;
            assert!(
                output.status.success(),
                "cross compiler rejected the guest: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            Some(exe)
        })
        .as_deref()
}

/// Run the guest on `engine` with `extra` environment; returns stdout and the
/// `inlined_calls` counter of the `rox jit: JitStats { ... }` line (0 on the interpreter).
fn rox(exe: &Path, engine: &str, extra: &[(&str, &str)]) -> (String, u64) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.args(["run", "--engine", engine]).arg(exe);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_T1_INLINE_CALLS",
        "ROX_AOT_CACHE",
        "ROX_AOT_DUMP",
        "ROX_THREADS",
    ] {
        command.env_remove(name);
    }
    command
        .env("ROX_CODE_CACHE", "0")
        .env("ROX_JIT_VERBOSE", "1");
    for (name, value) in extra {
        command.env(name, value);
    }
    let out = command.output().expect("spawn rox");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "{engine} {extra:?} failed: {:?}\n{stderr}",
        out.status
    );
    let inlined = stderr
        .split("inlined_calls: ")
        .nth(1)
        .and_then(|rest| rest.split([',', ' ']).next())
        .and_then(|number| number.parse().ok())
        .unwrap_or(0);
    (String::from_utf8_lossy(&out.stdout).into_owned(), inlined)
}

#[test]
fn inlined_leaf_calls_match_the_interpreter() {
    let Some(exe) = guest() else {
        return;
    };
    let (reference, _) = rox(exe, "interp", &[]);
    assert!(
        reference.contains("faults=4") && reference.contains("second=5000750000"),
        "{reference}"
    );
    if have(QEMU) {
        let out = Command::new(QEMU).arg(exe).output().expect("run qemu");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            reference,
            "the interpreter disagrees with qemu"
        );
    }
    for engine in ["t1", "t2"] {
        for threads in ["parallel", "coop"] {
            let (out, inlined) = rox(exe, engine, &[("ROX_THREADS", threads)]);
            assert_eq!(out, reference, "{engine} ({threads}) with inlined calls");
            assert!(
                inlined > 0,
                "{engine} ({threads}) inlined no call: the test is vacuous"
            );
        }
        let (out, inlined) = rox(exe, engine, &[("ROX_T1_INLINE_CALLS", "0")]);
        assert_eq!(out, reference, "{engine} with the kill switch");
        assert_eq!(inlined, 0, "the kill switch must turn inlining off");
    }
}
