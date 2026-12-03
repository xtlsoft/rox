//! Blocking host I/O under the T1/T2 dispatchers.
//!
//! Each test compiles a small aarch64 guest with the cross compiler and compares T1/T2 against
//! T0 (and, for the pipeline, against the real busybox shell). The guests exercise the parking
//! and wakeup path: two guest threads moving data through a pipe in both directions (including
//! pipe-full backpressure), a blocking stdin read on a pipe, a blocking stdin/stdout read and
//! write on a pty, a blocking accept, and a shell pipeline whose producer is slower than its
//! consumer. The last test measures the ping-pong workload under all three tiers and reports the
//! numbers; it is a report, not a gate.
//!
//! A missing cross compiler, sysroot or rootfs skips the affected tests.

use std::ffi::c_char;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::FromRawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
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
        eprintln!("skipping blocking-I/O test: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    Some(())
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-bio-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str, pthread: bool) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let mut command = Command::new(CROSS_CC);
    command
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static", "-Wno-unused-result"]);
    if pthread {
        command.arg("-pthread");
    }
    let output = command.output().expect("run cross compiler");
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
    stdout: String,
    stderr: String,
    elapsed: Duration,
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

fn run_tier(path: &Path, args: &[&str], tier: Tier) -> Run {
    let mut command = base_command(path);
    command.args(args);
    tier.configure(&mut command);
    let started = Instant::now();
    let output = command.output().expect("spawn rox");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        elapsed: started.elapsed(),
    }
}

fn compare(label: &str, source: &str, args: &[&str], pthread: bool) -> Option<(Run, Run, Run)> {
    toolchain()?;
    let dir = scratch(label);
    let image = compile(&dir, label, source, pthread);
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

/// Two guest threads: a reader parks on an empty pipe, then a writer (which slept first) fills
/// it. Only the main thread prints, so the comparison does not depend on thread ordering.
const TWO_THREAD_PIPE: &str = r#"
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>

static int p[2];
static ssize_t got;
static char data[32];

static void *reader(void *arg) {
    got = read(p[0], data, sizeof data);
    return 0;
}

static void *writer(void *arg) {
    usleep(20000);
    ssize_t n = write(p[1], "hello", 5);
    close(p[1]);
    return (void *)(n < 0);
}

int main(void) {
    if (pipe(p)) return 2;
    pthread_t r, w;
    pthread_create(&r, 0, reader, 0);
    pthread_create(&w, 0, writer, 0);
    void *wrc = 0;
    pthread_join(r, 0);
    pthread_join(w, &wrc);
    printf("thread-pipe n=%zd data=%.*s writer-failed=%ld\n",
           got, (int)(got > 0 ? got : 0), data, (long)wrc);
    return wrc == 0 && got == 5 ? 0 : 1;
}
"#;

/// The writer fills more than a pipe capacity, so both threads take turns blocking: the writer
/// on a full pipe and the reader on an empty one. This is the backpressure path and the one that
/// exercises both the POLLIN and POLLOUT registrations.
const LARGE_PIPE: &str = r#"
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>

static int p[2];
static unsigned long total;
static int write_failed;

static void *reader(void *arg) {
    char buf[4096];
    ssize_t n;
    while ((n = read(p[0], buf, sizeof buf)) > 0) total += (unsigned long)n;
    return 0;
}

static void *writer(void *arg) {
    char buf[4096];
    memset(buf, 'x', sizeof buf);
    unsigned long sent = 0;
    while (sent < 262144) {
        size_t want = sizeof buf;
        if (262144 - sent < want) want = 262144 - sent;
        ssize_t n = write(p[1], buf, want);
        if (n <= 0) { write_failed = 1; break; }
        sent += (unsigned long)n;
    }
    close(p[1]);
    return 0;
}

int main(void) {
    if (pipe(p)) return 2;
    pthread_t r, w;
    pthread_create(&r, 0, reader, 0);
    pthread_create(&w, 0, writer, 0);
    pthread_join(r, 0);
    pthread_join(w, 0);
    printf("large-pipe total=%lu failed=%d\n", total, write_failed);
    return total == 262144 && !write_failed ? 0 : 1;
}
"#;

/// EAGAIN only when the guest asked for O_NONBLOCK, EOF on a closed writer, and EPIPE/SIGPIPE
/// with the signal ignored.
const SEMANTICS: &str = r#"
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <fcntl.h>
#include <signal.h>
#include <errno.h>

static int p[2], q[2];
static void *writer(void *arg) {
    usleep(20000);
    write(p[1], "abc", 3);
    close(p[1]);
    return 0;
}

int main(void) {
    if (pipe(p) || pipe(q)) return 2;
    int fl = fcntl(p[0], F_GETFL);
    fcntl(p[0], F_SETFL, fl | O_NONBLOCK);
    char b[16];
    errno = 0;
    ssize_t n = read(p[0], b, sizeof b);
    int eagain = errno == EAGAIN;
    printf("nonblock n=%zd eagain=%d\n", n, eagain);
    if (n != -1 || !eagain) return 3;
    fcntl(p[0], F_SETFL, fl & ~O_NONBLOCK);
    pthread_t w;
    pthread_create(&w, 0, writer, 0);
    n = read(p[0], b, sizeof b);
    printf("data n=%zd bytes=%.*s\n", n, (int)(n > 0 ? n : 0), b);
    n = read(p[0], b, sizeof b);
    printf("eof n=%zd\n", n);
    pthread_join(w, 0);

    signal(SIGPIPE, SIG_IGN);
    close(q[0]);
    errno = 0;
    n = write(q[1], "x", 1);
    printf("epipe n=%zd is-epipe=%d\n", n, errno == EPIPE);
    close(q[1]);
    return n == -1 && errno == EPIPE ? 0 : 4;
}
"#;

/// A handler without SA_RESTART ends a parked read with EINTR on T1/T2. T0 predates this
/// improvement (its cooperative retries never inspect a parked thread's signal queue), so this
/// test runs the two thread dispatchers only.
const EINTR: &str = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <signal.h>
#include <errno.h>

static int p[2];
static volatile sig_atomic_t hits;
static void handler(int signo) { (void)signo; hits++; }
static ssize_t result;

static void *reader(void *arg) {
    char b[8];
    errno = 0;
    result = read(p[0], b, sizeof b);
    return 0;
}

int main(void) {
    struct sigaction sa;
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGUSR1, &sa, 0);
    if (pipe(p)) return 2;
    pthread_t r;
    pthread_create(&r, 0, reader, 0);
    usleep(20000);
    pthread_kill(r, SIGUSR1);
    pthread_join(r, 0);
    printf("eintr n=%zd is-eintr=%d hits=%d\n", result, result == -1, (int)hits);
    return result == -1 && hits == 1 ? 0 : 1;
}
"#;

/// SA_RESTART keeps the read parked; the later write then supplies data and the handler runs
/// without any EINTR. T0 and T1/T2 agree.
const RESTART: &str = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <signal.h>

static int p[2];
static volatile sig_atomic_t hits;
static void handler(int signo) { (void)signo; hits++; }
static ssize_t result;
static char got;

static void *reader(void *arg) {
    result = read(p[0], &got, 1);
    return 0;
}

int main(void) {
    struct sigaction sa;
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, 0);
    if (pipe(p)) return 2;
    pthread_t r;
    pthread_create(&r, 0, reader, 0);
    usleep(20000);
    pthread_kill(r, SIGUSR1);
    usleep(20000);
    write(p[1], "z", 1);
    close(p[1]);
    pthread_join(r, 0);
    printf("restart n=%zd byte=%c hits=%d\n", result, got, (int)hits);
    return result == 1 && got == 'z' ? 0 : 1;
}
"#;

/// A blocking accept in one thread while another thread connects. The guest first proves that
/// a non-blocking listener reports EAGAIN and then clears O_NONBLOCK for the blocking accept.
const ACCEPT_THREADS: &str = r#"
#define _GNU_SOURCE
#include <pthread.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <errno.h>

static const char *path;

static void *client(void *arg) {
    usleep(30000);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return (void *)1;
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, path, sizeof a.sun_path - 1);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) < 0) return (void *)2;
    if (write(fd, "hi", 2) != 2) return (void *)3;
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    path = argv[1];
    unlink(path);
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return 3;
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, path, sizeof a.sun_path - 1);
    if (bind(s, (struct sockaddr *)&a, sizeof a) < 0) return 4;
    if (listen(s, 8) < 0) return 5;

    int fl = fcntl(s, F_GETFL);
    fcntl(s, F_SETFL, fl | O_NONBLOCK);
    errno = 0;
    int eager = accept(s, 0, 0);
    int eagain = errno == EAGAIN;
    fcntl(s, F_SETFL, fl & ~O_NONBLOCK);
    printf("accept-eagain fd=%d eagain=%d\n", eager, eagain);

    pthread_t t;
    pthread_create(&t, 0, client, 0);
    int c = accept(s, 0, 0);
    if (c < 0) return 6;
    char b[8];
    ssize_t n = read(c, b, sizeof b);
    printf("accept n=%zd data=%.*s\n", n, (int)(n > 0 ? n : 0), b);
    close(c);
    close(s);
    unlink(path);
    void *rc = 0;
    pthread_join(t, &rc);
    printf("accept-client rc=%ld\n", (long)rc);
    return (eager == -1 && eagain && n == 2 && rc == 0) ? 0 : 7;
}
"#;

/// The same blocking accept with the connector in a forked guest process. The parent has no
/// runnable thread while it waits, but the child is a separate host process and can connect.
const ACCEPT_FORK: &str = r#"
#define _GNU_SOURCE
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>

static const char *path;

static int client(void) {
    usleep(30000);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return 10;
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, path, sizeof a.sun_path - 1);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) < 0) return 11;
    if (write(fd, "fork", 4) != 4) return 12;
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    path = argv[1];
    unlink(path);
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return 3;
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, path, sizeof a.sun_path - 1);
    if (bind(s, (struct sockaddr *)&a, sizeof a) < 0) return 4;
    if (listen(s, 8) < 0) return 5;
    pid_t child = fork();
    if (child == 0) _exit(client());
    int c = accept(s, 0, 0);
    char b[8];
    ssize_t n = c < 0 ? -1 : read(c, b, sizeof b);
    int status = 0;
    waitpid(child, &status, 0);
    printf("fork-accept n=%zd data=%.*s child=%d\n",
           n, (int)(n > 0 ? n : 0), b, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    if (c >= 0) close(c);
    close(s);
    unlink(path);
    return n == 4 && WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : 6;
}
"#;

/// Two threads ping-pong one byte through two pipes. Every iteration parks the reader and wakes
/// it from the other thread, so the wall time measures the parking/wakeup path.
const PING_PONG: &str = r#"
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>

static int a[2], b[2];

static void *pong(void *arg) {
    char c;
    for (int i = 0; i < 1000; i++) {
        if (read(a[0], &c, 1) != 1) return (void *)1;
        if (write(b[1], &c, 1) != 1) return (void *)1;
    }
    return 0;
}

int main(void) {
    if (pipe(a) || pipe(b)) return 2;
    pthread_t t;
    pthread_create(&t, 0, pong, 0);
    char c = 'x';
    for (int i = 0; i < 1000; i++) {
        if (write(a[1], &c, 1) != 1) return 3;
        if (read(b[0], &c, 1) != 1) return 3;
    }
    void *rc = 0;
    pthread_join(t, &rc);
    printf("pingpong iterations=1000 pong=%ld\n", (long)rc);
    return rc == 0 ? 0 : 4;
}
"#;

/// A pipe between two guest processes: the child sleeps, writes and closes, while the parent
/// blocks on the empty pipe. This is the process-level analogue of the threaded reader/writer.
const PROCESS_PIPE: &str = r#"
#include <unistd.h>
#include <sys/wait.h>
#include <stdio.h>

int main(void) {
    int p[2];
    if (pipe(p)) return 2;
    pid_t child = fork();
    if (child == 0) {
        close(p[0]);
        usleep(30000);
        ssize_t n = write(p[1], "from-child", 10);
        close(p[1]);
        _exit(n == 10 ? 0 : 3);
    }
    close(p[1]);
    char buf[64];
    ssize_t n = read(p[0], buf, sizeof buf);
    ssize_t eof = read(p[0], buf + (n > 0 ? n : 0), sizeof buf - 32);
    close(p[0]);
    int status = 0;
    waitpid(child, &status, 0);
    printf("process-pipe n=%zd eof=%zd data=%.*s child=%d\n",
           n, eof, (int)(n > 0 ? n : 0), buf,
           WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return n == 10 && eof == 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : 4;
}
"#;

const STDIN_READER: &str = r#"
#include <unistd.h>
#include <stdio.h>

int main(void) {
    char buf[64];
    ssize_t n = read(0, buf, sizeof buf);
    printf("stdin n=%zd data=%.*s\n", n, (int)(n > 0 ? n : 0), buf);
    return n > 0 ? 0 : 1;
}
"#;

#[test]
fn two_thread_pipe_reader_writer_match_t0() {
    let Some((t0, _t1, _t2)) = compare("thread-pipe", TWO_THREAD_PIPE, &[], true) else {
        return;
    };
    assert_eq!(t0.stdout, "thread-pipe n=5 data=hello writer-failed=0\n");
}

#[test]
fn pipe_full_backpressure_matches_t0() {
    let Some((t0, _t1, _t2)) = compare("large-pipe", LARGE_PIPE, &[], true) else {
        return;
    };
    assert_eq!(t0.stdout, "large-pipe total=262144 failed=0\n");
}

#[test]
fn nonblocking_eagain_eof_and_sigpipe_match_t0() {
    let Some((t0, _t1, _t2)) = compare("semantics", SEMANTICS, &[], true) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "nonblock n=-1 eagain=1
data n=3 bytes=abc
eof n=0
epipe n=-1 is-epipe=1
"
    );
}

#[test]
fn pipe_between_slow_producer_processes_matches_t0() {
    let Some((t0, _t1, _t2)) = compare("process-pipe", PROCESS_PIPE, &[], false) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "process-pipe n=10 eof=0 data=from-child child=0\n"
    );
}

#[test]
fn signal_interrupts_blocking_read_with_eintr() {
    let Some(()) = toolchain() else { return };
    let dir = scratch("eintr");
    let image = compile(&dir, "eintr", EINTR, true);
    for tier in [Tier::T1, Tier::T2] {
        let run = run_tier(&image, &[], tier);
        assert_eq!(run.code, 0, "{}: {}", tier.label(), run.stderr);
        assert_eq!(
            run.stdout,
            "eintr n=-1 is-eintr=1 hits=1\n",
            "{}: {}",
            tier.label(),
            run.stderr
        );
    }
}

#[test]
fn sa_restart_retries_the_parked_read() {
    let Some((t0, _t1, _t2)) = compare("restart", RESTART, &[], true) else {
        return;
    };
    assert_eq!(t0.stdout, "restart n=1 byte=z hits=1\n");
}

#[test]
fn blocking_accept_between_guest_threads_matches_t0() {
    let Some(()) = toolchain() else { return };
    let dir = scratch("accept-threads");
    let image = compile(&dir, "accept", ACCEPT_THREADS, true);
    let mut baseline: Option<String> = None;
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let path = dir.join(format!("sock-{}", tier.label()));
        let run = run_tier(&image, &[path.to_str().unwrap()], tier);
        assert_eq!(run.code, 0, "{}: {}", tier.label(), run.stderr);
        assert!(
            run.stdout.starts_with("accept-eagain fd=-1 eagain=1\n"),
            "{}: {}",
            tier.label(),
            run.stdout
        );
        assert!(
            run.stdout.contains("accept n=2 data=hi\n"),
            "{}: {}",
            tier.label(),
            run.stdout
        );
        match &baseline {
            None => baseline = Some(run.stdout.clone()),
            Some(expected) => assert_eq!(&run.stdout, expected, "{} differs", tier.label()),
        }
    }
}

#[test]
fn blocking_accept_in_a_forked_process_matches_t0() {
    let Some(()) = toolchain() else { return };
    let dir = scratch("accept-fork");
    let image = compile(&dir, "accept-fork", ACCEPT_FORK, false);
    let mut baseline: Option<String> = None;
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let path = dir.join(format!("sock-{}", tier.label()));
        let run = run_tier(&image, &[path.to_str().unwrap()], tier);
        assert_eq!(run.code, 0, "{}: {}", tier.label(), run.stderr);
        match &baseline {
            None => baseline = Some(run.stdout.clone()),
            Some(expected) => assert_eq!(&run.stdout, expected, "{} differs", tier.label()),
        }
    }
}

/// A blocking stdin read must wait for the host to supply data, under every tier. The input is
/// written only after the child has been running for a while, so an early EOF or an EAGAIN leak
/// would show up as the wrong output.
#[test]
fn blocking_stdin_read_waits_for_late_input() {
    let Some(()) = toolchain() else { return };
    let dir = scratch("stdin");
    let image = compile(&dir, "stdin", STDIN_READER, false);
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let mut command = base_command(&image);
        tier.configure(&mut command);
        command.stdin(Stdio::piped());
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());
        let started = Instant::now();
        let mut child = command.spawn().expect("spawn rox");
        std::thread::sleep(Duration::from_millis(200));
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(b"late\n")
            .expect("write guest stdin");
        drop(child.stdin.take());
        let output = child.wait_with_output().expect("wait for rox");
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(150),
            "{} returned before the input was written: {elapsed:?}",
            tier.label()
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "stdin n=5 data=late\n\n",
            "{}: {}",
            tier.label(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.status.code(), Some(0), "{}", tier.label());
    }
}

// --- pty -----------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Termios {
    iflag: u32,
    oflag: u32,
    cflag: u32,
    lflag: u32,
    line: u8,
    cc: [u8; 32],
    ispeed: u32,
    ospeed: u32,
}

unsafe extern "C" {
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname(fd: i32) -> *mut c_char;
    fn open(path: *const c_char, flags: i32, ...) -> i32;
    fn dup(fd: i32) -> i32;
    fn tcgetattr(fd: i32, termios: *mut Termios) -> i32;
    fn tcsetattr(fd: i32, action: i32, termios: *const Termios) -> i32;
}

const O_RDWR: i32 = 2;
const O_NOCTTY: i32 = 0x100;
const TCSANOW: i32 = 0;
const ECHO: u32 = 0o10;
const OPOST: u32 = 0o1;

/// Open a pty pair, returning (master, slave).
fn open_pty() -> Option<(i32, i32)> {
    // SAFETY: these are the documented libc pty calls; every pointer comes from a successful
    // posix_openpt/ptsname and the returned fds are checked before use.
    unsafe {
        let master = posix_openpt(O_RDWR | O_NOCTTY);
        if master < 0 {
            return None;
        }
        if grantpt(master) != 0 || unlockpt(master) != 0 {
            return None;
        }
        let name = ptsname(master);
        if name.is_null() {
            return None;
        }
        let slave = open(name, O_RDWR | O_NOCTTY);
        if slave < 0 {
            return None;
        }
        // Disable echo and output post-processing so the master sees exactly what the guest
        // writes and the guest sees exactly what the test writes.
        let mut termios = Termios::default();
        if tcgetattr(slave, &mut termios) == 0 {
            termios.lflag &= !ECHO;
            termios.oflag &= !OPOST;
            let _ = tcsetattr(slave, TCSANOW, &termios);
        }
        Some((master, slave))
    }
}

const PTY_GUEST: &str = r#"
#include <unistd.h>
#include <stdio.h>

int main(void) {
    char buf[64];
    ssize_t n = read(0, buf, sizeof buf);
    if (n <= 0) return 1;
    printf("pty:%.*s", (int)n, buf);
    fflush(0);
    return 0;
}
"#;

#[test]
#[allow(clippy::undocumented_unsafe_blocks)]
fn blocking_pty_stdin_and_stdout() {
    let Some(()) = toolchain() else { return };
    let dir = scratch("pty");
    let image = compile(&dir, "pty", PTY_GUEST, false);
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let Some((master, slave)) = open_pty() else {
            eprintln!("skipping pty test: cannot allocate a pty");
            return;
        };
        let mut command = base_command(&image);
        tier.configure(&mut command);
        // Give the child private descriptors for all three standard streams.
        // SAFETY: `slave` and each `dup(slave)` are fresh owned descriptors; each is moved into
        // exactly one Stdio, which closes it when the Command is dropped.
        command.stdin(unsafe { Stdio::from_raw_fd(slave) });
        command.stdout(unsafe { Stdio::from_raw_fd(dup(slave)) });
        command.stderr(unsafe { Stdio::from_raw_fd(dup(slave)) });
        let mut child = command.spawn().expect("spawn rox under a pty");
        // Command owns the Stdio descriptors it duplicated into the child; dropping it closes
        // the parent copies of the slave, so the master reports EOF when the child exits.
        drop(command);
        // SAFETY: both descriptors are owned: `dup(master)` and `master` are distinct and each
        // is moved into its own File.
        let mut writer = unsafe { File::from_raw_fd(dup(master)) };
        let mut reader = unsafe { File::from_raw_fd(master) };
        let collecting = std::thread::spawn(move || {
            let mut out = Vec::new();
            let mut buf = [0u8; 256];
            while let Ok(n) = reader.read(&mut buf) {
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..n]);
            }
            out
        });
        std::thread::sleep(Duration::from_millis(200));
        writer.write_all(b"hello pty\n").expect("write pty master");
        drop(writer);
        let status = child.wait().expect("wait for rox");
        let output = collecting.join().expect("pty reader");
        let text = String::from_utf8_lossy(&output);
        assert_eq!(status.code(), Some(0), "{}: {text}", tier.label());
        assert!(
            text.contains("pty:hello pty"),
            "{}: unexpected pty output {text:?}",
            tier.label()
        );
    }
}

// --- shell pipeline -------------------------------------------------------------------------

fn busybox() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/rootfs");
    let busybox = root.join("bin/busybox");
    busybox.is_file().then_some(busybox)
}

/// A real shell pipeline with a producer that sleeps between lines. The consumer reads a pipe
/// whose writer has not produced its next line yet, which is exactly the blocking-read path.
#[test]
fn busybox_shell_pipeline_with_slow_producer_matches_t0() {
    let Some(busybox) = busybox() else {
        eprintln!("skipping busybox slow pipeline: testdata/rootfs/bin/busybox is missing");
        return;
    };
    let root = busybox.parent().unwrap().parent().unwrap().to_path_buf();
    let script = "for i in 1 2 3; do echo slow-$i; /bin/busybox sleep 0.05; done | /bin/cat";
    let args = ["sh", "-c", script];
    let mut baseline: Option<String> = None;
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let mut command = base_command(&busybox);
        command.args(args);
        command.env("ROX_SYSROOT", &root);
        tier.configure(&mut command);
        let output = command.output().expect("spawn busybox");
        assert_eq!(
            output.status.code(),
            Some(0),
            "{}: {}",
            tier.label(),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        match &baseline {
            None => baseline = Some(stdout),
            Some(expected) => assert_eq!(&stdout, expected, "{} differs", tier.label()),
        }
    }
    assert_eq!(
        baseline.as_deref(),
        Some("slow-1\nslow-2\nslow-3\n"),
        "unexpected pipeline output"
    );
}

// --- timed waits in real time ---------------------------------------------------------------

/// The musl resolver pattern that broke DNS: a worker thread sends a UDP query and waits for
/// the reply in `poll` with a timeout, while the main thread waits for the worker in a timed
/// condition wait. The reply comes from a third thread 50 ms later. The poll must wait for it
/// (the scheduler used to fast-forward the guest clock to the main thread's deadline, so the
/// poll timed out at once), and an idle poll must take its full timeout in host time.
const UDP_POLL_TIMEOUT: &str = r#"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static int server, client;
static struct sockaddr_in addr;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static int done, got_reply, idle_poll, idle_ms;

static long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000L + ts.tv_nsec / 1000000L;
}

static void *responder(void *arg) {
    char buf[64];
    struct sockaddr_in from;
    socklen_t len = sizeof from;
    ssize_t n = recvfrom(server, buf, sizeof buf, 0, (struct sockaddr *)&from, &len);
    usleep(50000);
    if (n > 0) sendto(server, buf, n, 0, (struct sockaddr *)&from, len);
    return 0;
}

static void *resolver(void *arg) {
    sendto(client, "query", 5, 0, (struct sockaddr *)&addr, sizeof addr);
    struct pollfd p = {client, POLLIN, 0};
    if (poll(&p, 1, 2000) == 1) {
        char buf[64];
        got_reply = recv(client, buf, sizeof buf, 0) == 5;
    }
    long start = now_ms();
    idle_poll = poll(&p, 1, 300);
    idle_ms = (int)(now_ms() - start);
    pthread_mutex_lock(&lock);
    done = 1;
    pthread_cond_signal(&cond);
    pthread_mutex_unlock(&lock);
    return 0;
}

int main(void) {
    server = socket(AF_INET, SOCK_DGRAM, 0);
    client = socket(AF_INET, SOCK_DGRAM, 0);
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof addr;
    if (bind(server, (struct sockaddr *)&addr, sizeof addr) ||
        getsockname(server, (struct sockaddr *)&addr, &len))
        return 2;
    pthread_t r, q;
    pthread_create(&r, 0, responder, 0);
    pthread_create(&q, 0, resolver, 0);
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 5;
    pthread_mutex_lock(&lock);
    int rc = 0;
    while (!done && rc == 0) rc = pthread_cond_timedwait(&cond, &lock, &deadline);
    pthread_mutex_unlock(&lock);
    pthread_join(q, 0);
    pthread_join(r, 0);
    printf("udp reply=%d timedout=%d idle_poll=%d idle_ok=%d\n", got_reply, rc != 0, idle_poll,
           idle_ms >= 250);
    return got_reply && rc == 0 ? 0 : 1;
}
"#;

#[test]
fn udp_poll_waits_for_the_reply_and_its_timeout() {
    let Some((t0, t1, t2)) = compare("udp-poll", UDP_POLL_TIMEOUT, &[], true) else {
        return;
    };
    assert_eq!(t0.stdout, "udp reply=1 timedout=0 idle_poll=0 idle_ok=1\n");
    for (tier, run) in [("T0", &t0), ("T1", &t1), ("T2", &t2)] {
        assert!(
            run.elapsed >= Duration::from_millis(300),
            "{tier}: the guest's poll timeouts were not waited for in real time ({:?})",
            run.elapsed
        );
    }
}

/// A guest sleep takes real time, single-threaded and in a thread, and so does a timed
/// condition wait that nobody signals.
const REAL_TIME_SLEEP: &str = r#"
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

static void *sleeper(void *arg) {
    usleep(150000);
    return 0;
}

int main(void) {
    usleep(150000);
    pthread_t t;
    pthread_create(&t, 0, sleeper, 0);
    pthread_join(t, 0);
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t c = PTHREAD_COND_INITIALIZER;
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_nsec += 150000000;
    if (deadline.tv_nsec >= 1000000000) {
        deadline.tv_sec += 1;
        deadline.tv_nsec -= 1000000000;
    }
    pthread_mutex_lock(&m);
    int rc = pthread_cond_timedwait(&c, &m, &deadline);
    pthread_mutex_unlock(&m);
    printf("slept timedwait=%d\n", rc);
    return 0;
}
"#;

#[test]
fn guest_sleeps_take_real_time() {
    let Some((t0, t1, t2)) = compare("real-sleep", REAL_TIME_SLEEP, &[], true) else {
        return;
    };
    assert_eq!(t0.stdout, "slept timedwait=110\n");
    for (tier, run) in [("T0", &t0), ("T1", &t1), ("T2", &t2)] {
        assert!(
            run.elapsed >= Duration::from_millis(430),
            "{tier}: guest sleeps were fast-forwarded ({:?})",
            run.elapsed
        );
    }
}

/// rt_sigsuspend with the classic pattern (block the signal, then suspend with it unblocked):
/// the handler runs, sigsuspend returns EINTR, and the original mask is back afterwards. Then
/// sigwait (rt_sigtimedwait) in a thread receives a signal every thread blocks.
const SIGSUSPEND_SIGWAIT: &str = r#"
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <unistd.h>

static volatile sig_atomic_t handled;
static pthread_t main_thread;
static int waited = -1;

static void on_usr1(int sig) { handled = sig; }

static void *poker(void *arg) {
    usleep(50000);
    pthread_kill(main_thread, SIGUSR1);
    return 0;
}

static void *waiter(void *arg) {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR2);
    int sig = 0;
    if (sigwait(&set, &sig) == 0) waited = sig;
    return 0;
}

int main(void) {
    main_thread = pthread_self();
    signal(SIGUSR1, on_usr1);
    sigset_t block, empty, now;
    sigemptyset(&block);
    sigaddset(&block, SIGUSR1);
    sigaddset(&block, SIGUSR2);
    sigprocmask(SIG_BLOCK, &block, 0);
    pthread_t p, w;
    pthread_create(&p, 0, poker, 0);
    sigemptyset(&empty);
    sigaddset(&empty, SIGUSR2);
    int rc = sigsuspend(&empty);
    int err = errno;
    sigprocmask(SIG_BLOCK, 0, &now);
    pthread_join(p, 0);
    pthread_create(&w, 0, waiter, 0);
    usleep(50000);
    kill(getpid(), SIGUSR2);
    pthread_join(w, 0);
    printf("sigsuspend rc=%d eintr=%d handled=%d usr1_blocked=%d sigwait=%d\n", rc,
           err == EINTR, handled, sigismember(&now, SIGUSR1), waited);
    return 0;
}
"#;

#[test]
fn sigsuspend_and_sigwait_match_t0() {
    let Some((t0, _t1, _t2)) = compare("sigsuspend", SIGSUSPEND_SIGWAIT, &[], true) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "sigsuspend rc=-1 eintr=1 handled=10 usr1_blocked=1 sigwait=12\n"
    );
}

// --- measurement ----------------------------------------------------------------------------

#[test]
fn blocking_io_cost_is_reported() {
    let Some(()) = toolchain() else { return };
    let dir = scratch("pingpong");
    let image = compile(&dir, "pingpong", PING_PONG, true);
    let mut report = String::from("blocking-I/O ping-pong (1000 round trips, median of 5):\n");
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let mut times = Vec::new();
        for _ in 0..5 {
            let run = run_tier(&image, &[], tier);
            assert_eq!(run.code, 0, "{}: {}", tier.label(), run.stderr);
            assert_eq!(run.stdout, "pingpong iterations=1000 pong=0\n");
            times.push(run.elapsed);
        }
        times.sort();
        let median = times[times.len() / 2].as_secs_f64() * 1000.0;
        report.push_str(&format!(
            "  {}: {median:.3} ms ({:.1} us/round trip)\n",
            tier.label(),
            median * 1000.0 / 1000.0
        ));
    }
    eprintln!("{report}");
}
