//! Controlling-terminal and job-control tests for the T1/T2 host-process bridge.
//!
//! Each case compiles a static aarch64 guest, gives it a real pty slave as stdin and runs it
//! through the real `rox` binary under T0 (the reference), T1 and T2. The guests exercise the
//! parts of job control that only exist once a guest process is a separate host process:
//! `TIOCSCTTY`/`TIOCGPGRP`/`TIOCSPGRP`, `/dev/tty`, a background read stopped by `SIGTTIN` and
//! a `TOSTOP` write stopped by `SIGTTOU`, `SIGCONT` resuming both, `wait4`/`waitid` reporting
//! `WUNTRACED`/`WCONTINUED`, and a session leader's exit hanging its foreground group up.
//!
//! Every wait is bounded: guests arm `alarm(3..15)` and the test kills a wedged `rox` after a
//! deadline. A missing cross compiler or sysroot skips the affected test.

use std::fs::File;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

const O_RDWR: i32 = 2;
const O_NOCTTY: i32 = 0o400;
const F_SETFL: i32 = 4;
const O_NONBLOCK: i32 = 0o4000;

unsafe extern "C" {
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname_r(fd: i32, buf: *mut u8, len: usize) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping job-control test: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    Some(())
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-jc-{label}-{}", std::process::id()));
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

/// Allocate a pty pair: the master stays with the test, the slave becomes the guest's stdin.
fn pty_pair() -> (File, File) {
    // SAFETY: the pty functions take integers or a writable buffer owned by the caller.
    let master = unsafe {
        let fd = posix_openpt(O_RDWR | O_NOCTTY);
        assert!(fd >= 0, "posix_openpt failed");
        assert_eq!(grantpt(fd), 0, "grantpt failed");
        assert_eq!(unlockpt(fd), 0, "unlockpt failed");
        File::from_raw_fd(fd)
    };
    let mut name = [0u8; 128];
    // SAFETY: name is a writable buffer of the given length and master is a live pty master.
    let rc = unsafe { ptsname_r(master.as_raw_fd(), name.as_mut_ptr(), name.len()) };
    assert_eq!(rc, 0, "ptsname_r failed");
    let end = name.iter().position(|&byte| byte == 0).unwrap();
    let path = std::str::from_utf8(&name[..end]).unwrap();
    let slave = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open pty slave");
    (master, slave)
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

/// One run's observable results.
struct Run {
    code: i32,
    stdout: String,
    stderr: String,
    master: Vec<u8>,
}

/// Run one guest under one tier with bounded waiting.
fn run_tier(
    image: &Path,
    tier: Tier,
    stdin: Option<&File>,
    no_ctty: bool,
    master: Option<&mut File>,
) -> Run {
    let out_path = image.with_extension(format!("{}.out", tier.label()));
    let err_path = image.with_extension(format!("{}.err", tier.label()));
    let stdout = File::create(&out_path).unwrap();
    let stderr = File::create(&err_path).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.arg("run").arg(image);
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
        "ROX_NO_CTTY",
    ] {
        command.env_remove(name);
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
    if no_ctty {
        command.env("ROX_NO_CTTY", "1");
    }
    match stdin {
        Some(slave) => {
            command.stdin(Stdio::from(slave.try_clone().unwrap()));
        }
        None => {
            command.stdin(Stdio::null());
        }
    }
    command
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr));
    let mut child = command.spawn().expect("spawn rox");
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait for rox") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "{} timed out running {}\nstdout:\n{}\nstderr:\n{}",
                tier.label(),
                image.display(),
                std::fs::read_to_string(&out_path).unwrap_or_default(),
                std::fs::read_to_string(&err_path).unwrap_or_default()
            );
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let text = std::fs::read_to_string(&out_path).unwrap();
    let errors = std::fs::read_to_string(&err_path).unwrap();
    let bytes = match master {
        Some(master) => drain_master(master),
        None => Vec::new(),
    };
    let _ = std::fs::remove_file(&out_path);
    let _ = std::fs::remove_file(&err_path);
    Run {
        code: status.code().unwrap_or(-1),
        stdout: text,
        stderr: errors,
        master: bytes,
    }
}

fn drain_master(master: &mut File) -> Vec<u8> {
    // SAFETY: fcntl only inspects the descriptor and the flag word.
    unsafe {
        fcntl(master.as_raw_fd(), F_SETFL, O_NONBLOCK);
    }
    let mut out = Vec::new();
    let mut buf = [0u8; 64];
    loop {
        match master.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
    }
    out
}

/// Run T0, T1 and T2 and require identical stdout, exit status and pty output.
fn compare(
    image: &Path,
    label: &str,
    no_ctty: bool,
    check_master: bool,
) -> Option<(Run, Run, Run)> {
    let mut results = Vec::new();
    for tier in [Tier::T0, Tier::T1, Tier::T2] {
        let (_master, slave) = pty_pair();
        let mut master = _master;
        let run = run_tier(
            image,
            tier,
            Some(&slave),
            no_ctty,
            check_master.then_some(&mut master),
        );
        assert_eq!(
            run.code,
            0,
            "{label}: {} failed (stdout:\n{}\nstderr:\n{})",
            tier.label(),
            run.stdout,
            run.stderr
        );
        results.push(run);
    }
    let t2 = results.pop().unwrap();
    let t1 = results.pop().unwrap();
    let t0 = results.pop().unwrap();
    for (tier, run) in [("T1", &t1), ("T2", &t2)] {
        assert_eq!(
            run.stdout, t0.stdout,
            "{label}: {tier} stdout differs from T0 (stderr:\n{})",
            run.stderr
        );
        if check_master {
            assert_eq!(run.master, t0.master, "{label}: {tier} pty output differs");
        }
    }
    Some((t0, t1, t2))
}

const BACKGROUND_READ: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    /* The child exits only after the parent saw it continue: a child that exits first is
       reaped by the WCONTINUED wait instead (as on Linux), which flipped the output. */
    int go[2];
    if (pipe(go) != 0) return 2;
    pid_t pid = fork();
    if (pid == 0) {
        close(go[1]);
        setpgid(0, 0);
        char c;
        errno = 0;
        ssize_t n = read(0, &c, 1);
        printf("child_read=%zd errno=%d eintr=%d\n", n, errno, errno == EINTR);
        if (read(go[0], &c, 1) != 1) _exit(3);
        _exit(0);
    }
    close(go[0]);
    setpgid(pid, pid);
    int status = 0;
    pid_t w = waitpid(pid, &status, WUNTRACED);
    int stopped = w == pid && WIFSTOPPED(status);
    printf("stopped=%d sig=%d\n", stopped, stopped ? WSTOPSIG(status) : 0);
    kill(pid, SIGCONT);
    int cont = 0;
    if (waitpid(pid, &cont, WCONTINUED) == pid) cont = WIFCONTINUED(cont);
    if (write(go[1], "g", 1) != 1) return 2;
    w = waitpid(pid, &status, 0);
    printf("cont=%d reaped=%d exited=%d code=%d\n", cont, w == pid, WIFEXITED(status),
           WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

#[test]
fn background_pty_read_stops_with_sigttin_and_cont_resumes() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("ttin");
    let image = compile(&dir, "ttin", BACKGROUND_READ);
    let Some((t0, _t1, _t2)) = compare(&image, "ttin", true, false) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "ctty=0\nstopped=1 sig=21\nchild_read=-1 errno=4 eintr=1\ncont=1 reaped=1 exited=1 code=0\n"
    );
}

const FOREGROUND_PGRP: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    int go[2];
    if (pipe(go) != 0) return 2;
    pid_t pid = fork();
    if (pid == 0) {
        close(go[1]);
        setpgid(0, 0);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(9);
        int fg = -1;
        int r = ioctl(0, TIOCGPGRP, &fg);
        printf("child_gpgrp=%d self=%d\n", r, r == 0 && fg == getpgrp());
        _exit(0);
    }
    close(go[0]);
    setpgid(pid, pid);
    int child_pgrp = pid;
    printf("spgrp=%d\n", ioctl(0, TIOCSPGRP, &child_pgrp));
    int fg = -1;
    int r = ioctl(0, TIOCGPGRP, &fg);
    printf("parent_gpgrp=%d child=%d\n", r, fg == pid);
    char c = 'g';
    if (write(go[1], &c, 1) != 1) return 2;
    int status = 0;
    printf("reaped=%d exited=%d\n", waitpid(pid, &status, 0) == pid, WIFEXITED(status));
    return 0;
}
"##;

#[test]
fn foreground_pgrp_change_is_shared_with_a_forked_child() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("spgrp");
    let image = compile(&dir, "spgrp", FOREGROUND_PGRP);
    let Some((t0, _t1, _t2)) = compare(&image, "spgrp", true, false) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "ctty=0\nspgrp=0\nparent_gpgrp=0 child=1\nchild_gpgrp=0 self=1\nreaped=1 exited=1\n"
    );
}

const TOSTOP_WRITE: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    struct termios t;
    tcgetattr(0, &t);
    t.c_lflag |= TOSTOP;
    printf("tostop=%d\n", tcsetattr(0, TCSANOW, &t));
    /* The child exits only after the parent saw it continue (see BACKGROUND_READ). */
    int go[2];
    if (pipe(go) != 0) return 2;
    pid_t pid = fork();
    if (pid == 0) {
        close(go[1]);
        setpgid(0, 0);
        errno = 0;
        ssize_t n = write(0, "x", 1);
        printf("child_write=%zd errno=%d eintr=%d\n", n, errno, errno == EINTR);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(3);
        _exit(0);
    }
    close(go[0]);
    setpgid(pid, pid);
    int status = 0;
    pid_t w = waitpid(pid, &status, WUNTRACED);
    int stopped = w == pid && WIFSTOPPED(status);
    printf("stopped=%d sig=%d\n", stopped, stopped ? WSTOPSIG(status) : 0);
    kill(pid, SIGCONT);
    int cont = 0;
    if (waitpid(pid, &cont, WCONTINUED) == pid) cont = WIFCONTINUED(cont);
    if (write(go[1], "g", 1) != 1) return 2;
    w = waitpid(pid, &status, 0);
    printf("cont=%d reaped=%d exited=%d\n", cont, w == pid, WIFEXITED(status));
    return 0;
}
"##;

#[test]
fn tostop_background_write_stops_with_sigttou_and_cont_resumes() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("ttou");
    let image = compile(&dir, "ttou", TOSTOP_WRITE);
    let Some((t0, _t1, _t2)) = compare(&image, "ttou", true, true) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "ctty=0\ntostop=0\nstopped=1 sig=22\nchild_write=-1 errno=4 eintr=1\ncont=1 reaped=1 exited=1\n"
    );
    assert!(
        t0.master.is_empty(),
        "a stopped write must not reach the pty"
    );
}

const WAIT_EVENTS: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], go[2];
    if (pipe(ready) != 0 || pipe(go) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        close(go[1]);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(10);
        close(ready[1]);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(11);
        _exit(7);
    }
    close(ready[1]);
    close(go[0]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);

    kill(pid, SIGSTOP);
    int status = 0;
    int wait4_stop = waitpid(pid, &status, WUNTRACED) == pid && WIFSTOPPED(status) &&
                     WSTOPSIG(status) == SIGSTOP;
    kill(pid, SIGCONT);
    int cont_status = 0;
    int wait4_cont = waitpid(pid, &cont_status, WCONTINUED) == pid && WIFCONTINUED(cont_status);

    kill(pid, SIGSTOP);
    siginfo_t si;
    memset(&si, 0, sizeof si);
    int waitid_stop = waitid(P_PID, pid, &si, WSTOPPED | WEXITED) == 0 &&
                      si.si_code == CLD_STOPPED && si.si_status == SIGSTOP && si.si_pid == pid;
    kill(pid, SIGCONT);
    memset(&si, 0, sizeof si);
    int waitid_cont = waitid(P_PID, pid, &si, WCONTINUED | WEXITED) == 0 &&
                      si.si_code == CLD_CONTINUED && si.si_status == SIGCONT && si.si_pid == pid;
    char c = 'g';
    if (write(go[1], &c, 1) != 1) return 2;
    memset(&si, 0, sizeof si);
    int waitid_exit = waitid(P_PID, pid, &si, WEXITED) == 0 && si.si_code == CLD_EXITED &&
                      si.si_status == 7 && si.si_pid == pid;
    printf("wait4_stop=%d wait4_cont=%d waitid_stop=%d waitid_cont=%d waitid_exit=%d\n",
           wait4_stop, wait4_cont, waitid_stop, waitid_cont, waitid_exit);
    return 0;
}
"##;

#[test]
fn wait4_and_waitid_report_stops_and_continues_under_t1_t2() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("waits");
    let image = compile(&dir, "waits", WAIT_EVENTS);
    let Some((t0, _t1, _t2)) = compare(&image, "waits", true, false) else {
        return;
    };
    assert_eq!(
        t0.stdout,
        "wait4_stop=1 wait4_cont=1 waitid_stop=1 waitid_cont=1 waitid_exit=1\n"
    );
}

const ADOPT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int fg = -1;
    int r = ioctl(0, TIOCGPGRP, &fg);
    int t = open("/dev/tty", O_RDWR);
    printf("gpgrp=%d self=%d dev_tty=%d\n", r, r == 0 && fg == getpgrp(), t >= 0);
    if (t >= 0) close(t);
    return 0;
}
"##;

#[test]
fn initial_process_adopts_the_host_terminal_under_t1_t2() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("adopt");
    let image = compile(&dir, "adopt", ADOPT);
    let Some((t0, _t1, _t2)) = compare(&image, "adopt", false, false) else {
        return;
    };
    assert_eq!(t0.stdout, "gpgrp=0 self=1 dev_tty=1\n");
}

const HANGUP: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    /* The read end goes to the grandchild; the root keeps the write end so it can release a
       survivor after checking that the hangup already killed it. */
    int stay[2];
    if (pipe(stay) != 0) return 2;
    pid_t leader = fork();
    if (leader == 0) {
        close(stay[1]);
        if (setsid() < 0) _exit(2);
        if (ioctl(0, TIOCSCTTY, 0) != 0) _exit(3);
        int ready[2];
        if (pipe(ready) != 0) _exit(4);
        pid_t g = fork();
        if (g == 0) {
            close(ready[0]);
            /* The foreground group is hung up when the session leader exits. The default
               SIGHUP kills this child while it waits, so it must never reach the second
               write. */
            write(1, "child_ready\n", 12);
            write(ready[1], "r", 1);
            close(ready[1]);
            char c;
            if (read(stay[0], &c, 1) == 0) write(1, "child_alive\n", 12);
            _exit(0);
        }
        close(ready[1]);
        char r;
        if (read(ready[0], &r, 1) != 1) _exit(5);
        close(ready[0]);
        _exit(0);
    }
    close(stay[0]);
    int status = 0;
    pid_t w = waitpid(leader, &status, 0);
    /* Give a surviving child the chance to report after the write end closes, then let it
       exit. A child killed by the hangup never writes the second line. */
    usleep(50 * 1000);
    close(stay[1]);
    usleep(50 * 1000);
    printf("leader_exit=%d\n", w == leader && WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;
#[test]
fn session_leader_exit_hangs_up_the_foreground_group() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("hangup");
    let image = compile(&dir, "hangup", HANGUP);
    let Some((t0, _t1, _t2)) = compare(&image, "hangup", true, false) else {
        return;
    };
    assert_eq!(t0.stdout, "child_ready\nleader_exit=0\n");
}

const SIGSUSPEND_CHILD: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t got;
static void on_chld(int signo) { (void)signo; got = 1; }

int main(void) {
    setbuf(stdout, NULL);
    alarm(10);
    struct sigaction sa = {0};
    sa.sa_handler = on_chld;
    sigaction(SIGCHLD, &sa, 0);
    sigset_t block, old;
    sigemptyset(&block);
    sigaddset(&block, SIGCHLD);
    sigprocmask(SIG_BLOCK, &block, &old);
    pid_t c = fork();
    if (c == 0) {
        usleep(200 * 1000);
        _exit(3);
    }
    /* The busybox/bash `wait` builtin pattern: sleep in sigsuspend until SIGCHLD. */
    while (!got) sigsuspend(&old);
    int status = 0;
    pid_t w = waitpid(c, &status, 0);
    printf("got=%d reaped=%d code=%d\n", got, w == c, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

/// A SIGCHLD the bridge generates for a child exit must wake `rt_sigsuspend`; it used to stay
/// in the live signal state, unseen by the scheduler, which reported a deadlock.
#[test]
fn sigsuspend_wakes_for_an_exiting_child_under_t1_t2() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("sigsuspend");
    let image = compile(&dir, "sigsuspend", SIGSUSPEND_CHILD);
    let Some((t0, _t1, _t2)) = compare(&image, "sigsuspend", false, false) else {
        return;
    };
    assert_eq!(t0.stdout, "got=1 reaped=1 code=3\n");
}

const TERMINAL_KEYS: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

/* A miniature job-control shell. rox is the pty's session leader (as under a terminal
   emulator) and adopts it. */
int main(void) {
    setbuf(stdout, NULL);
    alarm(15);
    signal(SIGTTOU, SIG_IGN);
    int hold[2];
    if (pipe(hold) != 0) return 2;
    pid_t c1 = fork();
    if (c1 == 0) {
        setpgid(0, 0);
        char b;
        read(hold[0], &b, 1);   /* blocks until a terminal key's signal arrives */
        _exit(9);
    }
    setpgid(c1, c1);
    /* The second pipeline stage joins the first stage's group and makes it the foreground
       job: that group was formed by its sibling, which its own table never saw. */
    pid_t c2 = fork();
    if (c2 == 0) {
        int j = setpgid(0, c1);
        int pg = c1;
        int s = ioctl(0, TIOCSPGRP, &pg);
        _exit(j == 0 && s == 0 && tcgetpgrp(0) == c1 ? 0 : 1);
    }
    setpgid(c2, c1);
    int status = 0;
    waitpid(c2, &status, 0);
    printf("join=%d fg=%d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1, tcgetpgrp(0) == c1);
    /* Ctrl-Z typed on the terminal stops the foreground job. */
    printf("ready-z\n");
    pid_t w = waitpid(c1, &status, WUNTRACED);
    printf("stopped=%d sig=%d\n", w == c1 && WIFSTOPPED(status), WIFSTOPPED(status) ? WSTOPSIG(status) : 0);
    kill(-c1, SIGCONT);
    waitpid(c1, &status, WCONTINUED);
    /* Ctrl-C typed on the terminal kills it. */
    printf("ready-c\n");
    w = waitpid(c1, &status, 0);
    printf("signaled=%d sig=%d\n", w == c1 && WIFSIGNALED(status), WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    int me = getpgrp();
    printf("back=%d\n", ioctl(0, TIOCSPGRP, &me) == 0 && tcgetpgrp(0) == me);
    return 0;
}
"##;

unsafe extern "C" {
    fn setsid() -> i32;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

/// Wait until `path` contains `needle`, or panic after a deadline.
fn wait_for_output(path: &Path, needle: &str, child: &mut std::process::Child, label: &str) {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        if text.contains(needle) {
            return;
        }
        if Instant::now() >= deadline || child.try_wait().ok().flatten().is_some() {
            let _ = child.kill();
            let _ = child.wait();
            panic!("{label}: never printed {needle:?}; stdout so far:\n{text}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Ctrl-Z and Ctrl-C typed on the terminal reach the guest's foreground job under every tier.
///
/// The kernel's line discipline signals the *host* foreground process group. Under T1/T2
/// every guest process is a host process, so the guest's `TIOCSPGRP` is mirrored onto the host
/// terminal; under T0 the emulator catches the signals and routes them to the guest's
/// foreground group. The guest also covers a pipeline stage joining a group its sibling made.
#[test]
fn terminal_keys_signal_the_foreground_job_in_every_tier() {
    use std::io::Write;
    use std::os::unix::process::CommandExt;
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("keys");
    let image = compile(&dir, "keys", TERMINAL_KEYS);
    for (engine, label) in [("interp", "T0"), ("t1", "T1"), ("t2", "T2")] {
        let (mut master, slave) = pty_pair();
        let out_path = dir.join(format!("keys.{label}.out"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
        command
            .args(["--engine", engine, "run"])
            .arg(&image)
            .env_remove("ROX_NO_CTTY")
            .env_remove("ROX_ENGINE")
            .stdin(Stdio::from(slave.try_clone().unwrap()))
            .stdout(Stdio::from(File::create(&out_path).unwrap()))
            .stderr(Stdio::from(slave.try_clone().unwrap()));
        // SAFETY: setsid and ioctl are async-signal-safe and only touch the child.
        unsafe {
            command.pre_exec(|| {
                setsid();
                ioctl(0, 0x540E, 0);
                Ok(())
            });
        }
        let mut child = command.spawn().expect("spawn rox");
        drop(slave);
        wait_for_output(&out_path, "ready-z", &mut child, label);
        std::thread::sleep(Duration::from_millis(100));
        master.write_all(b"\x1a").unwrap();
        wait_for_output(&out_path, "ready-c", &mut child, label);
        std::thread::sleep(Duration::from_millis(100));
        master.write_all(b"\x03").unwrap();
        wait_for_output(&out_path, "back=", &mut child, label);
        let status = child.wait().unwrap();
        let text = std::fs::read_to_string(&out_path).unwrap();
        let _ = drain_master(&mut master);
        assert!(status.success(), "{label}: rox failed: {status:?}\n{text}");
        assert_eq!(
            text, "join=0 fg=1\nready-z\nstopped=1 sig=20\nready-c\nsignaled=1 sig=2\nback=1\n",
            "{label}"
        );
    }
}
