//! Differential test for the native floating-point arithmetic templates: values, NaN
//! payloads and the FPSR cumulative exception flags.
//!
//! The guest (tests/guests/fp_exact.c) runs scalar and vector FADD/FSUB/FMUL/FDIV/FSQRT (and
//! FABS/FNEG) over boundary-rich random operands and hashes every result bit pattern together
//! with `fetestexcept()`, clearing the flags every eighth round. Every engine and both thread
//! runtimes must print exactly what the interpreter prints (and what qemu-aarch64 prints,
//! when it is installed). The opt-in shortcuts are checked for what they promise:
//! `ROX_FP_NO_FLAGS=1` may only change the flags, never a value. Skipped without the cross
//! compiler.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/fp_exact.c");

static GUEST: OnceLock<Option<(PathBuf, PathBuf)>> = OnceLock::new();

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// The guest as built, and a variant that leaves the flags out of the hash (`-DNO_FLAGS`).
fn guest() -> Option<&'static (PathBuf, PathBuf)> {
    GUEST
        .get_or_init(|| {
            if !have(CROSS_CC) {
                eprintln!("skipping: {CROSS_CC} is missing");
                return None;
            }
            let dir = std::env::temp_dir().join(format!("rox-fp-exact-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let build = |name: &str, define: Option<&str>| {
                let exe = dir.join(name);
                let mut command = Command::new(CROSS_CC);
                command.arg(SOURCE).arg("-o").arg(&exe).args([
                    "-static",
                    "-O2",
                    "-ffp-contract=off",
                ]);
                if let Some(define) = define {
                    command.arg(define);
                }
                let output = command.arg("-lm").output().expect("run the cross compiler");
                assert!(
                    output.status.success(),
                    "cross compiler rejected the guest: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                exe
            };
            Some((
                build("fp_exact", None),
                build("fp_values", Some("-DNO_FLAGS")),
            ))
        })
        .as_ref()
}

fn rox(exe: &Path, engine: &str, extra: &[(&str, &str)]) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.args(["run", "--engine", engine]).arg(exe);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_THREADS",
        "ROX_FP_NO_FLAGS",
        "ROX_FP_HOST_NAN",
    ] {
        command.env_remove(name);
    }
    command.env("ROX_CODE_CACHE", "0");
    for (name, value) in extra {
        command.env(name, value);
    }
    let out = command.output().expect("spawn rox");
    assert!(
        out.status.success(),
        "{engine} {extra:?} failed: {:?}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn fp_arithmetic_values_and_flags_match_the_interpreter() {
    let Some((exact, _)) = guest() else {
        return;
    };
    let reference = rox(exact, "interp", &[]);
    assert!(reference.contains("final "), "{reference}");
    if have(QEMU) {
        let out = Command::new(QEMU).arg(exact).output().expect("run qemu");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            reference,
            "the interpreter disagrees with qemu"
        );
    }
    for engine in ["t1", "t2"] {
        for threads in ["parallel", "coop"] {
            let out = rox(exact, engine, &[("ROX_THREADS", threads)]);
            assert_eq!(out, reference, "{engine} ({threads})");
        }
    }
}

#[test]
fn fp_no_flags_changes_no_value() {
    let Some((_, values)) = guest() else {
        return;
    };
    let reference = rox(values, "interp", &[]);
    assert!(reference.contains("final "), "{reference}");
    for engine in ["t1", "t2"] {
        let out = rox(values, engine, &[("ROX_FP_NO_FLAGS", "1")]);
        assert_eq!(out, reference, "{engine} with ROX_FP_NO_FLAGS=1");
    }
}
