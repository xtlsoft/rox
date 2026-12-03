//! Cross-process signal delivery under the T1/T2 host-process bridge.
//!
//! LTP's tst_test library installs a SIGUSR1 handler in its main ("library") process and has
//! each forked test child send it a heartbeat with kill(getppid(), SIGUSR1). Under T1/T2 every
//! guest process is a real host process, so the signal is a host kill(2): without a mirrored
//! disposition the host default action terminates the emulator and the guest handler never
//! runs. These tests compile static aarch64 guests and require the same observable result from
//! T1/T2 as from T0 (and, where the timing is kernel-defined, from qemu-aarch64).

use std::os::unix::process::ExitStatusExt;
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

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) || !have("qemu-aarch64") {
        eprintln!("skipping process-signal test: {CROSS_CC}, {SYSROOT} or qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-sig-{label}-{}", std::process::id()));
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
        .args(["-O2", "-static", "-pthread", "-Wno-unused-result"])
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

    fn configure(self, command: &mut Command) {
        match self {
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
    }
}

struct Run {
    code: i32,
    /// The terminating signal, when the process was killed by one instead of exiting.
    signal: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Run {
    /// Whether the run ended because SIGUSR1's default action terminated the process.
    ///
    /// The T0 runner reports a guest signal death as the CLI's 128 + signo exit code; T1/T2
    /// hand a default-action signal to the host kernel, so the shell-visible status is the same
    /// but the process is reported as killed by the signal rather than as exiting 138.
    fn died_by_sigusr1(&self) -> bool {
        self.code == 128 + 10 || self.signal == Some(10)
    }
}

fn base_command(path: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.arg("run").arg(path);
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
    command
}

fn run_tier(path: &Path, tier: Tier) -> Run {
    let mut command = base_command(path);
    tier.configure(&mut command);
    let output = command.output().expect("spawn rox");
    Run {
        code: output.status.code().unwrap_or(-1),
        signal: output.status.signal(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn run_qemu(path: &Path) -> Run {
    let output = Command::new("qemu-aarch64")
        .arg(path)
        .output()
        .expect("spawn qemu-aarch64");
    Run {
        code: output.status.code().unwrap_or(-1),
        signal: output.status.signal(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// The LTP heartbeat shape: signal() installs SA_RESTART, the child sends SIGUSR1 to the parent
/// while the parent is blocked in waitpid, and waitpid must return the child without EINTR.
const HEARTBEAT: &str = r#"
#include <signal.h>
#include <unistd.h>
#include <stdio.h>
#include <errno.h>
#include <sys/wait.h>

static volatile sig_atomic_t hits;
static void handler(int signo) { (void)signo; hits++; }

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    if (signal(SIGUSR1, handler) == SIG_ERR) return 2;
    pid_t me = getpid();
    pid_t pid = fork();
    if (pid < 0) return 3;
    if (pid == 0) {
        kill(me, SIGUSR1);
        usleep(30000);
        _exit(0);
    }
    int status = 0;
    errno = 0;
    pid_t waited = waitpid(pid, &status, 0);
    printf("heartbeat wait=%d status=%d hits=%d eintr=%d\n",
           waited == pid, WIFEXITED(status) && WEXITSTATUS(status) == 0,
           (int)hits, errno == EINTR);
    return (waited == pid && hits == 1 && errno != EINTR) ? 0 : 1;
}
"#;

/// A signal delivered while the guest is compute-bound has to reach the handler without a
/// syscall first. T1/T2 check for a forwarded signal at every translated-unit boundary; T0
/// predates that and only delivers it at the next syscall, so T0 is checked separately.
const COMPUTE_BOUND: &str = r#"
#include <sched.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <stdio.h>
#include <sys/wait.h>

static volatile sig_atomic_t hits;
static void handler(int signo) { (void)signo; hits++; }

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    int go[2];
    if (pipe(go)) return 2;
    struct sigaction sa;
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGUSR1, &sa, 0);
    pid_t me = getpid();
    pid_t pid = fork();
    if (pid < 0) return 3;
    if (pid == 0) {
        close(go[1]);
        char byte;
        if (read(go[0], &byte, 1) != 1) _exit(4);
        kill(me, SIGUSR1);
        _exit(0);
    }
    close(go[0]);
    if (write(go[1], "x", 1) != 1) return 5;
    // Compute until the signal lands (the child may be scheduled late on a loaded machine; a
    // fixed-length loop then finished first and the output flipped). The clock is read only
    // every 2^20 iterations, so the signal almost always arrives in syscall-free code under
    // T1/T2; the sched_yield there lets T0, which runs the child in-process, schedule it.
    volatile unsigned long x = 0;
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (unsigned long i = 0; !hits; i++) {
        x = x * 3 + i;
        if ((i & 0xfffff) == 0xfffff) {
            sched_yield();
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec - start.tv_sec > 20) break;
        }
    }
    int before = hits;
    int status = 0;
    pid_t waited = waitpid(pid, &status, 0);
    printf("compute before=%d hits=%d wait=%d\n", before, (int)hits, waited == pid);
    return (hits == 1 && waited == pid) ? 0 : 1;
}
"#;

/// Dispositions and the pending mask across processes: SIG_IGN drops the signal, a blocked
/// signal stays pending until rt_sigprocmask unblocks it, and SIG_DFL terminates the process.
const DISPOSITIONS: &str = r#"
#include <signal.h>
#include <unistd.h>
#include <stdio.h>
#include <sys/wait.h>

static volatile sig_atomic_t hits;
static void handler(int signo) { (void)signo; hits++; }

static pid_t send_me(int signo) {
    pid_t me = getpid();
    pid_t pid = fork();
    if (pid == 0) {
        kill(me, signo);
        _exit(0);
    }
    return pid;
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    int status = 0;
    pid_t pid;

    signal(SIGUSR1, SIG_IGN);
    pid = send_me(SIGUSR1);
    waitpid(pid, &status, 0);
    printf("ignored hits=%d\n", (int)hits);

    struct sigaction sa;
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGUSR2, &sa, 0);
    sigset_t block;
    sigemptyset(&block);
    sigaddset(&block, SIGUSR2);
    sigprocmask(SIG_BLOCK, &block, 0);
    pid = send_me(SIGUSR2);
    waitpid(pid, &status, 0);
    sigset_t pending;
    sigpending(&pending);
    printf("blocked hits=%d pending=%d\n", (int)hits,
           sigismember(&pending, SIGUSR2) == 1);
    sigprocmask(SIG_UNBLOCK, &block, 0);
    printf("unblocked hits=%d\n", (int)hits);

    signal(SIGUSR1, SIG_DFL);
    pid = send_me(SIGUSR1);
    waitpid(pid, &status, 0);
    printf("should-not-print\n");
    return 0;
}
"#;

/// A process-directed signal from a forked child must wake a guest thread that is blocked on
/// a futex with no deadline. The signal is queued while the scheduler is choosing the next
/// runnable thread, so that is where the host record has to be drained into the guest queue;
/// otherwise the scheduler sees nothing runnable and reports a deadlock.
const BLOCKED_THREAD: &str = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#include <stdio.h>
#include <errno.h>
#include <sys/wait.h>
#include <sys/syscall.h>
#include <linux/futex.h>

static volatile sig_atomic_t hits;
static void handler(int signo) { (void)signo; hits++; }

static int fword;
static int p[2];

static void *idle(void *arg) {
    (void)arg;
    char byte;
    if (read(p[0], &byte, 1) != 1) return (void *)1;
    return 0;
}

int main(void) {
    setvbuf(stdout, 0, _IONBF, 0);
    struct sigaction sa;
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGUSR1, &sa, 0);
    if (pipe(p)) return 2;
    pthread_t thread;
    if (pthread_create(&thread, 0, idle, 0)) return 3;
    usleep(30000);
    pid_t me = getpid();
    pid_t pid = fork();
    if (pid < 0) return 4;
    if (pid == 0) {
        usleep(50000);
        kill(me, SIGUSR1);
        _exit(0);
    }
    errno = 0;
    long result = syscall(SYS_futex, &fword, FUTEX_WAIT, 0, NULL, NULL, 0);
    int interrupted = errno == EINTR;
    printf("thread-futex eintr=%d hits=%d\n", interrupted, (int)hits);
    int status = 0;
    waitpid(pid, &status, 0);
    return (result == -1 && interrupted && hits == 1) ? 0 : 1;
}
"#;

#[test]
fn heartbeat_sigusr1_reaches_the_guest_handler_under_t1_t2() {
    if toolchain().is_none() {
        return;
    }
    let dir = scratch("heartbeat");
    let image = compile(&dir, "heartbeat", HEARTBEAT);
    let t0 = run_tier(&image, Tier::T0);
    assert_eq!(t0.code, 0, "T0 failed: {}", t0.stderr);
    for tier in [Tier::T1, Tier::T2] {
        let run = run_tier(&image, tier);
        assert_eq!(run.code, 0, "{} failed: {}", tier.label(), run.stderr);
        assert_eq!(
            run.stdout,
            t0.stdout,
            "{} stdout differs from T0: {}",
            tier.label(),
            run.stderr
        );
    }
}

#[test]
fn a_signal_reaches_a_compute_bound_guest_under_t1_t2() {
    if toolchain().is_none() {
        return;
    }
    let dir = scratch("compute");
    let image = compile(&dir, "compute", COMPUTE_BOUND);
    // The kernel delivers the signal during the loop; T1/T2 must match qemu there.
    let qemu = run_qemu(&image);
    assert_eq!(qemu.code, 0, "qemu failed: {}", qemu.stderr);
    for tier in [Tier::T1, Tier::T2] {
        let run = run_tier(&image, tier);
        assert_eq!(run.code, 0, "{} failed: {}", tier.label(), run.stderr);
        assert_eq!(
            run.stdout,
            qemu.stdout,
            "{} stdout differs from qemu: {}",
            tier.label(),
            run.stderr
        );
    }
    // T0 does not check the emulated queue mid-block, but the handler still runs at the wait.
    let t0 = run_tier(&image, Tier::T0);
    assert_eq!(t0.code, 0, "T0 failed: {}", t0.stderr);
    assert!(
        t0.stdout.contains("hits=1 wait=1"),
        "T0 lost the forwarded signal: {}",
        t0.stdout
    );
}

#[test]
fn a_forwarded_signal_wakes_a_blocked_guest_thread() {
    if toolchain().is_none() {
        return;
    }
    let dir = scratch("thread");
    let image = compile(&dir, "thread", BLOCKED_THREAD);
    let t0 = run_tier(&image, Tier::T0);
    assert_eq!(t0.code, 0, "T0 failed: {}", t0.stderr);
    assert!(
        t0.stdout.contains("eintr=1 hits=1"),
        "T0 output: {}",
        t0.stdout
    );
    for tier in [Tier::T1, Tier::T2] {
        let run = run_tier(&image, tier);
        assert_eq!(run.code, 0, "{} failed: {}", tier.label(), run.stderr);
        assert_eq!(
            run.stdout,
            t0.stdout,
            "{} stdout differs from T0: {}",
            tier.label(),
            run.stderr
        );
    }
}

#[test]
fn ignored_blocked_and_default_dispositions_survive_a_cross_process_kill() {
    if toolchain().is_none() {
        return;
    }
    let dir = scratch("dispositions");
    let image = compile(&dir, "dispositions", DISPOSITIONS);
    let t0 = run_tier(&image, Tier::T0);
    // The final round installs SIG_DFL and is killed by SIGUSR1.
    assert!(
        t0.died_by_sigusr1(),
        "T0 did not die by SIGUSR1 (code {}, signal {:?}): {}",
        t0.code,
        t0.signal,
        t0.stderr
    );
    assert!(
        t0.stdout.contains("ignored hits=0")
            && t0.stdout.contains("blocked hits=0")
            && t0.stdout.contains("pending=1")
            && t0.stdout.contains("unblocked hits=1")
            && !t0.stdout.contains("should-not-print"),
        "T0 output: {}",
        t0.stdout
    );
    for tier in [Tier::T1, Tier::T2] {
        let run = run_tier(&image, tier);
        assert!(
            run.died_by_sigusr1(),
            "{} did not die by SIGUSR1 (code {}, signal {:?}): {}",
            tier.label(),
            run.code,
            run.signal,
            run.stderr
        );
        assert_eq!(
            run.stdout,
            t0.stdout,
            "{} stdout differs from T0: {}",
            tier.label(),
            run.stderr
        );
    }
}
