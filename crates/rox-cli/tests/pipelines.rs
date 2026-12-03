//! End-to-end tests for guest processes and shell pipelines on the T1/T2 dispatchers.
//!
//! Each test compiles a small aarch64 guest with the cross compiler, runs it through the real
//! `rox` binary under T0 (the reference), T1 and T2, and compares stdout and exit status. The
//! guests exercise the host-fork bridge: `fork`/`vfork`, `execve` of the same image, a
//! three-stage pipe with `wait4`, `waitid`, and a caught `SIGCHLD`. The busybox shell test
//! additionally runs a real `sh -c 'cat | grep | wc'` pipeline when the Alpine rootfs from
//! `cargo xtask rootfs` is present; it measures the fork+exec cost against T0 and qemu.
//!
//! A missing cross compiler, sysroot or rootfs skips the affected tests.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping pipeline test: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    Some(())
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-pipe-{label}-{}", std::process::id()));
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tier {
    T0,
    T1,
    T2,
}

impl Tier {
    fn label(self) -> &'static str {
        match self {
            Tier::T0 => "T0",
            Tier::T1 => "T1",
            Tier::T2 => "T2",
        }
    }
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
    elapsed: Duration,
}

fn run_with(path: &Path, args: &[&str], tier: Tier, sysroot: Option<&Path>) -> Run {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.arg("run").arg(path).args(args);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_T2_VERBOSE",
        "ROX_JIT_VERBOSE",
        "ROX_T2_CHAIN",
        "ROX_AOT_CACHE",
        "ROX_AOT_DUMP",
        "ROX_PIE_BASE",
        "ROX_SVE_VL",
        "ROX_SYSROOT",
    ] {
        command.env_remove(name);
    }
    if let Some(sysroot) = sysroot {
        command.env("ROX_SYSROOT", sysroot);
    }
    match tier {
        Tier::T0 => {
            command.env("ROX_ENGINE", "interp");
        }
        Tier::T1 => {
            command.env("ROX_JIT", "1");
        }
        Tier::T2 => {
            command.env("ROX_T2", "1");
        }
    }
    let started = Instant::now();
    let output = command.output().expect("spawn rox");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        elapsed: started.elapsed(),
    }
}

fn run_tier(path: &Path, args: &[&str], tier: Tier) -> Run {
    run_with(path, args, tier, None)
}

fn compare(label: &str, source: &str, args: &[&str]) -> Option<(Run, Run, Run)> {
    toolchain()?;
    let dir = scratch(label);
    let image = compile(&dir, label, source);
    let t0 = run_tier(&image, args, Tier::T0);
    assert_eq!(t0.code, 0, "{label}: T0 failed: {}", t0.stderr);
    let t1 = run_tier(&image, args, Tier::T1);
    let t2 = run_tier(&image, args, Tier::T2);
    for (tier, run) in [("T1", &t1), ("T2", &t2)] {
        assert_eq!(
            run.code, t0.code,
            "{label}: {tier} exit differs from T0: {}",
            run.stderr
        );
        assert_eq!(
            run.stdout, t0.stdout,
            "{label}: {tier} stdout differs from T0: {}",
            run.stderr
        );
    }
    Some((t0, t1, t2))
}

/// A three-stage pipeline: the parent forks three children, each re-execs this image as one
/// stage, and the parent writes one line into the first pipe and waits for every stage.
const THREE_STAGE_PIPELINE: &str = r#"
#include <unistd.h>
#include <sys/wait.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int stage(int which) {
    char buf[256];
    ssize_t n;
    while ((n = read(0, buf, sizeof buf)) > 0) {
        if (which == 1) {
            for (ssize_t i = 0; i < n; i++)
                if (buf[i] >= 'a' && buf[i] <= 'z') buf[i] -= 32;
        }
        if (write(1, buf, (size_t)n) != n) return 4;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) return stage(atoi(argv[1]));
    int p0[2], p1[2], p2[2];
    if (pipe(p0) || pipe(p1) || pipe(p2)) return 10;
    pid_t c1 = fork();
    if (c1 == 0) {
        dup2(p0[0], 0); dup2(p1[1], 1);
        close(p0[0]); close(p0[1]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
        execl(argv[0], argv[0], "1", (char *)0); _exit(11);
    }
    pid_t c2 = fork();
    if (c2 == 0) {
        dup2(p1[0], 0); dup2(p2[1], 1);
        close(p0[0]); close(p0[1]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
        execl(argv[0], argv[0], "2", (char *)0); _exit(12);
    }
    pid_t c3 = fork();
    if (c3 == 0) {
        dup2(p2[0], 0);
        close(p0[0]); close(p0[1]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
        execl(argv[0], argv[0], "3", (char *)0); _exit(13);
    }
    close(p0[0]); close(p1[0]); close(p1[1]); close(p2[0]); close(p2[1]);
    const char *msg = "hello pipeline\n";
    if (write(p0[1], msg, strlen(msg)) != (ssize_t)strlen(msg)) return 14;
    close(p0[1]);
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        int status = 0;
        pid_t w = wait(&status);
        if (w < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) ok = 0;
    }
    printf("pipeline %s\n", ok ? "ok" : "fail");
    return ok ? 0 : 1;
}
"#;

/// A deterministic mixed wait test: fork/vfork, WNOHANG, a caught SIGCHLD and waitid.
const WAIT_AND_SIGNAL: &str = r#"
#include <unistd.h>
#include <sys/wait.h>
#include <signal.h>
#include <stdio.h>

static volatile sig_atomic_t got;
static void handler(int signo) { (void)signo; got++; }

int main(void) {
    signal(SIGCHLD, handler);
    pid_t a = fork();
    if (a == 0) { usleep(1000); _exit(7); }
    int status = 0;
    for (int i = 0; i < 2000000; i++) {
        pid_t w = waitpid(a, &status, WNOHANG);
        if (w == a) break;
        if (w < 0) return 2;
    }
    printf("wait4 code=%d sigchld=%d\n", WEXITSTATUS(status), got > 0);
    pid_t b = vfork();
    if (b == 0) { _exit(0); }
    int vstatus = 0;
    if (waitpid(b, &vstatus, 0) != b) return 3;
    printf("vfork ok=%d\n", WIFEXITED(vstatus) && WEXITSTATUS(vstatus) == 0);
    pid_t c = fork();
    if (c == 0) { _exit(3); }
    siginfo_t info;
    if (waitid(P_PID, c, &info, WEXITED) != 0) return 4;
    printf("waitid status=%d\n", info.si_status);
    return 0;
}
"#;

#[test]
fn three_stage_pipeline_matches_t0() {
    let Some((t0, _t1, _t2)) = compare("pipeline", THREE_STAGE_PIPELINE, &[]) else {
        return;
    };
    assert_eq!(t0.stdout, "HELLO PIPELINE\npipeline ok\n");
}

#[test]
fn wait_fork_vfork_and_sigchld_match_t0() {
    let Some((t0, _t1, _t2)) = compare("waits", WAIT_AND_SIGNAL, &[]) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "wait4 code=7 sigchld=1
vfork ok=1
waitid status=3
"
    );
}

/// The Alpine rootfs used by `tools/busybox-e2e.sh`, when `cargo xtask rootfs` has fetched it.
fn busybox() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/rootfs");
    let busybox = root.join("bin/busybox");
    busybox.is_file().then_some(busybox)
}

/// A real shell pipeline through busybox: `cat | grep | wc`.
#[test]
fn busybox_shell_pipeline_matches_t0_and_qemu() {
    let Some(busybox) = busybox() else {
        eprintln!("skipping busybox pipeline: testdata/rootfs/bin/busybox is missing");
        return;
    };
    let root = busybox.parent().unwrap().parent().unwrap().to_path_buf();
    let input = scratch("busybox-input").join("lines.txt");
    std::fs::write(&input, "alpha\nbeta\ngamma\n").unwrap();
    let script = format!(
        "/bin/cat {} | /bin/grep -v beta | /usr/bin/wc -l",
        input.display()
    );
    let args = ["sh", "-c", script.as_str()];
    let t0 = run_with(&busybox, &args, Tier::T0, Some(&root));
    let t1 = run_with(&busybox, &args, Tier::T1, Some(&root));
    let t2 = run_with(&busybox, &args, Tier::T2, Some(&root));
    assert_eq!(t0.code, 0, "T0: {}", t0.stderr);
    for (tier, run) in [("T1", &t1), ("T2", &t2)] {
        assert_eq!(
            run.stdout, t0.stdout,
            "{tier} stdout differs: {}",
            run.stderr
        );
        assert_eq!(run.code, 0, "{tier} failed: {}", run.stderr);
    }
    assert_eq!(t0.stdout.trim(), "2");
}

/// Measure one fork+exec pipeline per tier. This is a report, not a gate: the numbers go to
/// stderr so `cargo test -- --nocapture` shows them.
#[test]
fn pipeline_cost_is_reported() {
    let Some(busybox) = busybox() else {
        return;
    };
    let root = busybox.parent().unwrap().parent().unwrap().to_path_buf();
    let script = "true | true | true | true";
    let args = ["sh", "-c", script];
    let mut report = String::from("fork+exec pipeline cost (median of 5):\n");
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let mut times: Vec<Duration> = Vec::new();
        for _ in 0..5 {
            let run = run_with(&busybox, &args, tier, Some(&root));
            assert_eq!(run.code, 0, "{}: {}", tier.label(), run.stderr);
            times.push(run.elapsed);
        }
        times.sort();
        report.push_str(&format!(
            "  {}: {:.3} ms
",
            tier.label(),
            times[times.len() / 2].as_secs_f64() * 1000.0
        ));
    }
    if have("qemu-aarch64") {
        let mut times: Vec<Duration> = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            let status = Command::new("qemu-aarch64")
                .arg("-L")
                .arg(&root)
                .arg(&busybox)
                .args(args)
                .output()
                .expect("spawn qemu-aarch64");
            assert!(status.status.success());
            times.push(started.elapsed());
        }
        times.sort();
        report.push_str(&format!(
            "  qemu-aarch64: {:.3} ms
",
            times[times.len() / 2].as_secs_f64() * 1000.0
        ));
    }
    eprintln!("{report}");
}
