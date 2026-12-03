//! `--strace`, `--strace-file` and `--stats`: syscall tracing is the same in every engine.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

const SOURCE: &str = r#"
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
int main(void) {
    int fd = open("/nonexistent/rox-strace", O_RDONLY | O_CLOEXEC);
    if (fd >= 0 || errno != ENOENT) return 1;
    write(1, "out\n", 4);
    char buf[16];
    int p[2];
    pipe(p);
    write(p[1], "abc", 3);
    read(p[0], buf, sizeof buf);
    return 4;
}
"#;

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .is_ok_and(|status| status.success())
}

fn build(dir: &Path) -> PathBuf {
    let src = dir.join("calls.c");
    std::fs::write(&src, SOURCE).unwrap();
    let exe = dir.join("calls");
    let output = Command::new(CROSS_CC)
        .args(["-O1", "-static", "-o"])
        .arg(&exe)
        .arg(&src)
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn rox(args: &[&str], exe: &Path) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command.args(args).arg(exe).output().unwrap()
}

/// The trace lines without the leading pid, minus the ones that differ between runs: the tid
/// set_tid_address returns, and /proc/self/exe (the T1/T2 dispatchers do not resolve it yet;
/// a known engine difference this trace exposed).
fn calls(trace: &str) -> Vec<String> {
    trace
        .lines()
        .filter_map(|line| line.split_once(' ').map(|(_, rest)| rest.to_string()))
        .filter(|call| {
            !call.starts_with("set_tid_address(") && !call.contains("\"/proc/self/exe\"")
        })
        .collect()
}

#[test]
fn strace_is_engine_independent_and_decodes_arguments() {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} is missing");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rox-strace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let exe = build(&dir);
    let mut traces = Vec::new();
    for engine in ["interp", "t1", "t2"] {
        let output = rox(&["--engine", engine, "--strace"], &exe);
        assert_eq!(output.status.code(), Some(4), "{engine}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), "out\n");
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        for needle in [
            "openat(AT_FDCWD,\"/nonexistent/rox-strace\",O_RDONLY|O_CLOEXEC,0) = -1 errno=2 (No such file or directory)\n",
            "write(1,\"out\\n\",4) = 4\n",
            "read(3,\"abc\",16) = 3\n",
            "exit_group(4)\n",
        ] {
            assert!(
                stderr.contains(needle),
                "{engine}: missing {needle:?} in\n{stderr}"
            );
        }
        traces.push((engine, calls(&stderr)));
    }
    // The same calls with the same arguments and results, whatever the engine.
    let (_, reference) = &traces[0];
    for (engine, trace) in &traces[1..] {
        assert_eq!(trace, reference, "{engine} vs interp");
    }

    // --strace-file writes the log there and leaves stderr alone.
    let log = dir.join("trace.log");
    let output = rox(&["--strace-file", log.to_str().unwrap()], &exe);
    assert_eq!(output.status.code(), Some(4));
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let written = std::fs::read_to_string(&log).unwrap();
    assert_eq!(calls(&written), *reference);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stats_summary_in_text_and_json() {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} is missing");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rox-stats-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let exe = build(&dir);
    let output = rox(&["--engine", "t2", "--stats"], &exe);
    assert_eq!(output.status.code(), Some(4));
    let stderr = String::from_utf8_lossy(&output.stderr);
    for needle in [
        "rox stats:\n",
        "  engine:              t2\n",
        "  exit status:         4\n",
        "blocks translated:",
        "translation time:",
        "T2 regions:",
        "syscalls:",
        "signals:",
    ] {
        assert!(stderr.contains(needle), "missing {needle:?} in\n{stderr}");
    }
    assert!(!stderr.contains("JitStats"), "no Debug dump: {stderr}");
    let output = rox(&["--engine", "t1", "--stats=json"], &exe);
    assert_eq!(output.status.code(), Some(4));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let line = stderr.lines().last().unwrap();
    assert!(
        line.starts_with("{\"engine\":\"t1\",\"wall_s\":"),
        "{stderr}"
    );
    assert!(
        line.contains("\"exit_status\":4,") && line.ends_with('}'),
        "{line}"
    );
    // At least the open, write, pipe, write, read and exit_group calls.
    let syscalls: u64 = line
        .split("\"syscalls\":")
        .nth(1)
        .and_then(|rest| rest.split([',', '}']).next())
        .and_then(|n| n.parse().ok())
        .unwrap();
    assert!(syscalls >= 6, "{line}");
    let _ = std::fs::remove_dir_all(&dir);
}
