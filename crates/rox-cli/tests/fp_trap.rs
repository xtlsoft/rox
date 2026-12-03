//! Exact floating point through host exception traps (`T1Config::fp_trap`, the CLI default;
//! docs/design/FP-TRAP.md).
//!
//! The guest (tests/guests/fp_trap.c) puts flag-raising operations and the NaN cases the host
//! defines differently at every position translated code has: first in a block, in a hot
//! loop that becomes a region, around call-outs, under every rounding mode and with FZ/DN,
//! with a guest SIGFPE handler installed (and SIGFPE ignored), under a timer signal, and in
//! parallel threads. Every engine, both thread runtimes, and trapping on, off and with the
//! storm fallback disabled must print exactly what the interpreter prints (and qemu-aarch64,
//! when it is installed). Skipped without the cross compiler.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const QEMU: &str = "qemu-aarch64";
const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guests/fp_trap.c");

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
            let dir = std::env::temp_dir().join(format!("rox-fp-trap-{}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let exe = dir.join("fp_trap");
            let output = Command::new(CROSS_CC)
                .arg(SOURCE)
                .arg("-o")
                .arg(&exe)
                .args(["-static", "-O2", "-ffp-contract=off", "-lm", "-lpthread"])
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

/// Run the guest; returns (stdout, stderr).
fn rox(exe: &Path, args: &[&str], engine: &str, extra: &[(&str, &str)]) -> (String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command
        .args(["run", "--engine", engine])
        .arg(exe)
        .args(args);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_THREADS",
        "ROX_FP_NO_FLAGS",
        "ROX_FP_HOST_NAN",
        "ROX_FP_TRAP",
        "ROX_FP_TRAP_STORM",
    ] {
        command.env_remove(name);
    }
    command.env("ROX_CODE_CACHE", "0");
    command.env("ROX_JIT_VERBOSE", "1");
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
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// The value of `name: N` in the `ROX_JIT_VERBOSE` statistics line.
fn stat(stderr: &str, name: &str) -> u64 {
    let key = format!("{name}: ");
    let at = stderr
        .find(&key)
        .unwrap_or_else(|| panic!("no {name} in {stderr}"));
    stderr[at + key.len()..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .expect("a counter")
}

#[test]
fn trapping_fp_matches_the_interpreter_at_every_position() {
    let Some(exe) = guest() else {
        return;
    };
    let (reference, _) = rox(exe, &[], "interp", &[]);
    assert!(reference.contains("final f="), "{reference}");
    if have(QEMU) {
        let out = Command::new(QEMU).arg(exe).output().expect("run qemu");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            reference,
            "the interpreter disagrees with qemu"
        );
    }
    let modes: [&[(&str, &str)]; 3] = [&[("ROX_FP_TRAP_STORM", "0")], &[], &[("ROX_FP_TRAP", "0")]];
    for engine in ["t1", "t2"] {
        for threads in ["parallel", "coop"] {
            for mode in modes {
                let mut env = vec![("ROX_THREADS", threads)];
                env.extend_from_slice(mode);
                let (out, stderr) = rox(exe, &[], engine, &env);
                assert_eq!(out, reference, "{engine} {env:?}");
                let traps = stat(&stderr, "fp_traps");
                let deopts = stat(&stderr, "fp_trap_deopts");
                match mode.first() {
                    // Never falls back: every flag-raising operation is a trap.
                    Some(("ROX_FP_TRAP_STORM", _)) => {
                        assert!(traps > 100_000, "{engine} {env:?}: only {traps} traps");
                        assert_eq!(deopts, 0, "{engine} {env:?}");
                    }
                    Some(_) => assert_eq!(traps, 0, "{engine} {env:?}"),
                    // The guest raises flags all the time: the storm fallback kicks in.
                    None => assert!(deopts >= 1, "{engine} {env:?}"),
                }
            }
        }
    }
}

#[test]
fn a_trap_storm_falls_back_to_checked_fp() {
    let Some(exe) = guest() else {
        return;
    };
    let args = ["storm", "1500000"];
    let (reference, _) = rox(exe, &args, "interp", &[]);
    assert!(reference.starts_with("storm "), "{reference}");
    for engine in ["t1", "t2"] {
        for threads in ["parallel", "coop"] {
            let (out, stderr) = rox(exe, &args, engine, &[("ROX_THREADS", threads)]);
            assert_eq!(out, reference, "{engine} ({threads})");
            // Every iteration produces subnormal results: without the fallback that is
            // three traps per iteration.
            assert!(stat(&stderr, "fp_trap_deopts") >= 1, "{engine} ({threads})");
            let traps = stat(&stderr, "fp_traps") + stat(&stderr, "fp_trap_steps");
            assert!(traps < 200_000, "{engine} ({threads}): {traps} traps");
        }
    }
}
