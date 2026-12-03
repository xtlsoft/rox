//! Controlling-terminal tests: TIOCSCTTY, foreground process groups, SIGTTIN/SIGTTOU.
//!
//! Each case compiles a small static aarch64 C guest with aarch64-linux-gnu-gcc and runs it on
//! the T0 process model with a real pty slave as guest stdin. The pty is allocated by the test
//! with posix_openpt, so the guests exercise the same termios and device paths a shell would.
//!
//! The cases cover the session-leader rule for TIOCSCTTY, TIOCGPGRP/TIOCSPGRP, /dev/tty
//! resolution after the acquiring descriptor is closed, a background read stopped by SIGTTIN
//! and resumed by SIGCONT, a TOSTOP write stopped by SIGTTOU, a background write that proceeds
//! when TOSTOP is clear, the EIO results for an ignored signal and for an orphaned process
//! group, and that TIOCSPGRP accepts an orphaned group of the session (as Linux does).

use std::fs::File;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

/// O_RDWR and O_NOCTTY for the host's posix_openpt.
const O_RDWR: i32 = 2;
const O_NOCTTY: i32 = 0o400;
/// F_SETFL from the host's fcntl ABI, used to drain the pty master without blocking.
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
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping tty guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping tty guest: {CROSS_CC} is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-tty-{label}-{}", std::process::id()));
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
        .args([
            "-O2",
            "-static",
            "-Wno-unused-variable",
            "-Wno-unused-function",
        ])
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
    // SAFETY: posix_openpt/grantpt/unlockpt have no pointer arguments; the returned descriptor
    // is owned by the File below.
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

/// Run a compiled guest with the pty slave as fd 0 and a regular file for stdout/stderr.
///
/// Adoption of the host terminal is off unless asked for, so the acquisition tests start from
/// the "session leader with no controlling terminal" state.
fn run_guest(image: &Path, slave: &File, budget: u64) -> (String, i32) {
    run_guest_with(image, slave, budget, false)
}

fn run_guest_with(image: &Path, slave: &File, budget: u64, adopt: bool) -> (String, i32) {
    let out_path = image.with_extension("rox.out");
    let file = File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        sysroot: Some(PathBuf::from(SYSROOT)),
        controlling_terminal: adopt,
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file.try_clone().unwrap());
    options.fds.redirect_file(2, file.try_clone().unwrap());
    // The guest owns its own duplicate of the slave; the test keeps the original for the
    // master-side checks.
    let guest_slave = slave.try_clone().unwrap().into_raw_fd();
    options
        .fds
        .install_at_with_flags(0, guest_slave, false)
        .unwrap();
    let path = image.to_string_lossy().into_owned();
    let argv = vec![path.clone()];
    let status = run_static_with(&path, &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let text = std::fs::read_to_string(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (text, status.code)
}

/// Read whatever the guest wrote to the pty, without ever blocking the test.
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

fn run_case(img: &Path, budget: u64) -> (String, i32) {
    let (_master, slave) = pty_pair();
    run_guest(img, &slave, budget)
}

const CTTY_RULES: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    errno = 0;
    int early = open("/dev/tty", O_RDONLY);
    printf("no_ctty=%d enxio=%d\n", early, early < 0 && errno == ENXIO);
    errno = 0;
    int r = ioctl(0, TIOCSCTTY, 0);
    printf("ctty=%d\n", r);
    int fg = -1;
    r = ioctl(0, TIOCGPGRP, &fg);
    printf("gpgrp=%d self=%d\n", r, fg == getpgrp());
    struct stat st0;
    fstat(0, &st0);
    pid_t pid = fork();
    if (pid == 0) {
        errno = 0;
        int rc = ioctl(0, TIOCSCTTY, 0);
        printf("child_ctty=%d eperm=%d\n", rc, rc < 0 && errno == EPERM);
        _exit(0);
    }
    int status;
    waitpid(pid, &status, 0);
    close(0);
    int t = open("/dev/tty", O_RDWR);
    struct stat stt;
    int same = t >= 0 && fstat(t, &stt) == 0 && stt.st_rdev == st0.st_rdev;
    printf("dev_tty=%d same=%d\n", t >= 0, same);
    if (t >= 0) close(t);
    int dir = open(".", O_RDONLY);
    errno = 0;
    r = ioctl(dir, TIOCSCTTY, 0);
    printf("dir_ctty=%d enotty=%d\n", r, r < 0 && errno == ENOTTY);
    errno = 0;
    int g = -1;
    r = ioctl(dir, TIOCGPGRP, &g);
    printf("dir_gpgrp=%d enotty=%d\n", r, r < 0 && errno == ENOTTY);
    return 0;
}
"##;

#[test]
fn controlling_terminal_rules_and_dev_tty() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("ctty");
    let image = compile(&dir, "ctty", CTTY_RULES);
    let (out, code) = run_case(&image, 2_000_000);
    assert_eq!(
        code, 0,
        "guest failed:
{out}"
    );
    assert_eq!(
        out,
        "no_ctty=-1 enxio=1
ctty=0
gpgrp=0 self=1
child_ctty=-1 eperm=1
dev_tty=1 same=1
dir_ctty=-1 enotty=1
dir_gpgrp=-1 enotty=1
"
    );
}

const TTIN: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        char c;
        errno = 0;
        ssize_t n = read(0, &c, 1);
        printf("child_read=%zd errno=%d eintr=%d\n", n, errno, errno == EINTR);
        _exit(0);
    }
    setpgid(pid, pid);
    int status = 0;
    pid_t w = waitpid(pid, &status, WUNTRACED);
    printf("stopped=%d sig=%d\n", WIFSTOPPED(status), WIFSTOPPED(status) ? WSTOPSIG(status) : 0);
    kill(pid, SIGCONT);
    w = waitpid(pid, &status, WUNTRACED);
    printf("reaped=%d exited=%d code=%d\n", w == pid, WIFEXITED(status), WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

#[test]
fn background_read_stops_with_sigttin_and_cont_resumes() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("ttin");
    let image = compile(&dir, "ttin", TTIN);
    let (out, code) = run_case(&image, 5_000_000);
    assert_eq!(
        code, 0,
        "guest failed:
{out}"
    );
    assert_eq!(
        out,
        "ctty=0
stopped=1 sig=21
child_read=-1 errno=4 eintr=1
reaped=1 exited=1 code=0
"
    );
}

const TTOU: &str = r##"#define _GNU_SOURCE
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
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        errno = 0;
        ssize_t n = write(0, "x", 1);
        printf("child_write=%zd errno=%d eintr=%d\n", n, errno, errno == EINTR);
        _exit(0);
    }
    setpgid(pid, pid);
    int status = 0;
    waitpid(pid, &status, WUNTRACED);
    printf("stopped=%d sig=%d\n", WIFSTOPPED(status), WIFSTOPPED(status) ? WSTOPSIG(status) : 0);
    kill(pid, SIGCONT);
    pid_t w = waitpid(pid, &status, WUNTRACED);
    printf("reaped=%d exited=%d\n", w == pid, WIFEXITED(status));
    return 0;
}
"##;

#[test]
fn tostop_background_write_stops_with_sigttou_and_cont_resumes() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("ttou");
    let image = compile(&dir, "ttou", TTOU);
    let (out, code) = run_case(&image, 5_000_000);
    assert_eq!(
        code, 0,
        "guest failed:
{out}"
    );
    assert_eq!(
        out,
        "ctty=0
tostop=0
stopped=1 sig=22
child_write=-1 errno=4 eintr=1
reaped=1 exited=1
"
    );
}

const TTOU_CLEAR: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        char c = 'x';
        ssize_t n = write(0, &c, 1);
        _exit(n == 1 ? 0 : 1);
    }
    setpgid(pid, pid);
    int status = 0;
    pid_t w = waitpid(pid, &status, WUNTRACED);
    printf("reaped=%d stopped=%d code=%d\n", w == pid, WIFSTOPPED(status), WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

#[test]
fn background_write_without_tostop_proceeds() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("ttooclear");
    let image = compile(&dir, "ttooclear", TTOU_CLEAR);
    let (mut master, slave) = pty_pair();
    let (out, code) = run_guest(&image, &slave, 3_000_000);
    assert_eq!(
        code, 0,
        "guest failed:
{out}"
    );
    assert_eq!(
        out,
        "ctty=0
reaped=1 stopped=0 code=0
"
    );
    assert_eq!(drain_master(&mut master), b"x");
}

const TTIN_IGNORED: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    signal(SIGTTIN, SIG_IGN);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        char c;
        errno = 0;
        ssize_t n = read(0, &c, 1);
        printf("child_eio=%d\n", n < 0 && errno == EIO);
        _exit(0);
    }
    setpgid(pid, pid);
    int status = 0;
    pid_t w = waitpid(pid, &status, WUNTRACED);
    printf("reaped=%d stopped=%d code=%d\n", w == pid, WIFSTOPPED(status), WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

#[test]
fn ignored_sigttin_background_read_is_eio() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("ttinign");
    let image = compile(&dir, "ttinign", TTIN_IGNORED);
    let (out, code) = run_case(&image, 4_000_000);
    assert_eq!(
        code, 0,
        "guest failed:
{out}"
    );
    assert_eq!(
        out,
        "ctty=0
child_eio=1
reaped=1 stopped=0 code=0
"
    );
}

const ORPHAN: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    int report[2], gate[2], go[2];
    if (pipe(report) != 0 || pipe(gate) != 0 || pipe(go) != 0) return 2;
    pid_t c = fork();
    if (c == 0) {
        close(report[0]);
        pid_t d = fork();
        if (d == 0) {
            close(gate[1]);
            setpgid(0, 0);
            char b;
            read(gate[0], &b, 1);   /* wait until the parent has left the session */
            errno = 0;
            ssize_t n = read(0, &b, 1);
            _exit(n < 0 && errno == EIO ? 10 : 11);
        }
        close(gate[0]);
        setpgid(d, d);
        setsid();                    /* the orphan maker: the parent leaves the session */
        write(report[1], &d, sizeof d);
        char g;
        read(go[0], &g, 1);          /* the parent has probed TIOCSPGRP and taken it back */
        write(gate[1], "g", 1);
        int status = 0;
        waitpid(d, &status, 0);
        _exit(WIFEXITED(status) ? WEXITSTATUS(status) : 99);
    }
    close(report[1]);
    close(gate[0]);
    close(gate[1]);
    pid_t d = 0;
    if (read(report[0], &d, sizeof d) != (ssize_t)sizeof d) return 3;
    int pgrp = d;
    errno = 0;
    int r = ioctl(0, TIOCSPGRP, &pgrp);
    /* Linux's tiocspgrp accepts any group of the caller's session, orphaned or not. */
    printf("orphan_spgrp=%d eperm=%d\n", r, r < 0 && errno == EPERM);
    int self = getpgrp();
    signal(SIGTTOU, SIG_IGN);        /* now in the background, like a shell taking it back */
    printf("restore=%d\n", ioctl(0, TIOCSPGRP, &self));
    write(go[1], "g", 1);
    int status = 0;
    pid_t w = waitpid(c, &status, 0);
    printf("c_reaped=%d c_code=%d\n", w == c, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

#[test]
fn orphaned_group_gets_eio_but_can_be_made_foreground() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("orphan");
    let image = compile(&dir, "orphan", ORPHAN);
    let (out, code) = run_case(&image, 6_000_000);
    assert_eq!(
        code, 0,
        "guest failed:
{out}"
    );
    assert_eq!(
        out,
        "ctty=0
orphan_spgrp=0 eperm=0
restore=0
c_reaped=1 c_code=10
"
    );
}

const QEMU_RULES: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    errno = 0;
    int early = open("/dev/tty", O_RDONLY);
    printf("no_ctty=%d enxio=%d\n", early, early < 0 && errno == ENXIO);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    int fg = -1;
    int r = ioctl(0, TIOCGPGRP, &fg);
    printf("gpgrp=%d self=%d\n", r, fg == getpgrp());
    pid_t pid = fork();
    if (pid == 0) {
        errno = 0;
        int rc = ioctl(0, TIOCSCTTY, 0);
        printf("child_ctty=%d eperm=%d\n", rc, rc < 0 && errno == EPERM);
        _exit(0);
    }
    int status;
    waitpid(pid, &status, 0);
    int dir = open(".", O_RDONLY);
    errno = 0;
    r = ioctl(dir, TIOCSCTTY, 0);
    printf("dir_ctty=%d enotty=%d\n", r, r < 0 && errno == ENOTTY);
    int t = open("/dev/tty", O_RDWR);
    int g = -1;
    r = ioctl(t, TIOCGPGRP, &g);
    printf("dev_tty=%d gpgrp=%d self=%d\n", t >= 0, r, g == getpgrp());
    return 0;
}
"##;

unsafe extern "C" {
    fn setsid() -> i32;
}

/// Run the image under qemu-aarch64 with the pty slave as stdin, in a session of its own.
///
/// qemu-user forwards `TIOCSCTTY`/`TIOCGPGRP` to the host, so making the qemu process a
/// session leader (and giving it a pty stdin) lets the guest exercise the same rules. The wait
/// is bounded: a wedged qemu is killed and fails the test instead of hanging it.
fn qemu_guest(image: &Path, slave: &File) -> (String, i32) {
    use std::os::unix::process::CommandExt;
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let out_path = image.with_extension("qemu.out");
    let err_path = image.with_extension("qemu.err");
    let stdout = File::create(&out_path).unwrap();
    let stderr = File::create(&err_path).unwrap();
    let mut command = Command::new("qemu-aarch64");
    command
        .arg("-L")
        .arg(SYSROOT)
        .arg(image)
        .stdin(Stdio::from(slave.try_clone().unwrap()))
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr));
    // SAFETY: the closure only calls setsid, which is async-signal-safe, and runs in the child
    // between fork and exec.
    unsafe {
        command.pre_exec(|| {
            if setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command.spawn().expect("spawn qemu-aarch64");
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("qemu-aarch64 timed out running {}", image.display());
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let text = std::fs::read_to_string(&out_path).unwrap();
    let code = match status.code() {
        Some(code) => code,
        None => 128 + status.signal().unwrap_or(0),
    };
    (text, code)
}

#[test]
fn qemu_differential_controlling_terminal_rules() {
    if toolchain().is_none() || !have("qemu-aarch64") {
        eprintln!("skipping qemu differential: qemu-aarch64 is missing");
        return;
    }
    let dir = workdir("qemu");
    let image = compile(&dir, "qemu", QEMU_RULES);
    let (rox_out, rox_code) = run_case(&image, 3_000_000);
    let (_master, slave) = pty_pair();
    let (qemu_out, qemu_code) = qemu_guest(&image, &slave);
    assert_eq!(
        rox_out, qemu_out,
        "stdout differs from qemu\n  qemu: {qemu_out}\n  rox:  {rox_out}"
    );
    assert_eq!(rox_code, qemu_code, "exit status differs from qemu");
}

const HANGUP: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t got_hup;

static void on_hup(int signo) {
    (void)signo;
    got_hup = 1;
}

int main(void) {
    setbuf(stdout, NULL);
    int report[2], gate[2];
    if (pipe(report) != 0 || pipe(gate) != 0) return 2;
    pid_t leader = fork();
    if (leader == 0) {
        close(report[0]);
        close(gate[0]);
        if (setsid() < 0) _exit(2);
        signal(SIGHUP, on_hup);
        if (ioctl(0, TIOCSCTTY, 0) != 0) _exit(3);
        pid_t g = fork();
        if (g == 0) {
            close(gate[1]);
            char b;
            read(gate[0], &b, 1);
            /* Sleep until the session leader's exit hangs the terminal up. If SIGHUP never
               arrives this loop ends and the test fails, instead of blocking forever. */
            for (int i = 0; i < 1000 && !got_hup; i++) usleep(1000);
            if (got_hup) write(report[1], "H", 1);
            _exit(got_hup ? 0 : 4);
        }
        write(gate[1], "g", 1);
        _exit(0);   /* session leader exit: foreground group is hung up */
    }
    close(report[1]);
    close(gate[1]);
    int flags = fcntl(report[0], F_GETFL, 0);
    fcntl(report[0], F_SETFL, flags | O_NONBLOCK);
    char b = 0;
    ssize_t n = -1;
    for (int i = 0; i < 1000; i++) {
        n = read(report[0], &b, 1);
        if (n == 1) break;
        usleep(1000);
    }
    printf("hup=%d\n", n == 1 && b == 'H');
    int status = 0;
    pid_t w = waitpid(leader, &status, 0);
    printf("leader_exit=%d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

#[test]
fn session_leader_exit_hangs_up_the_foreground_group() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("hangup");
    let image = compile(&dir, "hangup", HANGUP);
    let (out, code) = run_case(&image, 6_000_000);
    assert_eq!(code, 0, "guest failed:\n{out}");
    assert_eq!(out, "hup=1\nleader_exit=0\n");
}

const TTIN_CAUGHT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t got_ttin;

static void on_ttin(int signo) {
    (void)signo;
    got_ttin = 1;
}

int main(void) {
    setbuf(stdout, NULL);
    printf("ctty=%d\n", ioctl(0, TIOCSCTTY, 0));
    signal(SIGTTIN, on_ttin);
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        char c;
        errno = 0;
        ssize_t n = read(0, &c, 1);
        printf("child_read=%zd errno=%d caught=%d\n", n, errno, got_ttin);
        _exit(0);
    }
    setpgid(pid, pid);
    int status = 0;
    waitpid(pid, &status, WUNTRACED);
    printf("reaped=%d stopped=%d code=%d\n", WIFEXITED(status) ? 1 : 0, WIFSTOPPED(status), WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

#[test]
fn caught_sigttin_runs_the_handler_without_stopping() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("ttincaught");
    let image = compile(&dir, "ttincaught", TTIN_CAUGHT);
    let (out, code) = run_case(&image, 4_000_000);
    assert_eq!(code, 0, "guest failed:\n{out}");
    assert_eq!(
        out,
        "ctty=0\nchild_read=-1 errno=4 caught=1\nreaped=1 stopped=0 code=0\n"
    );
}

const ADOPT: &str = r##"#define _GNU_SOURCE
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
    return 0;
}
"##;

#[test]
fn initial_process_adopts_the_host_terminal() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("adopt");
    let image = compile(&dir, "adopt", ADOPT);
    let (_master, slave) = pty_pair();
    let (out, code) = run_guest_with(&image, &slave, 2_000_000, true);
    assert_eq!(code, 0, "guest failed:\n{out}");
    assert_eq!(out, "gpgrp=0 self=1 dev_tty=1\n");

    // The same guest on a terminal it has not adopted: no foreground group, no /dev/tty.
    let (_master, slave) = pty_pair();
    let (out, code) = run_guest_with(&image, &slave, 2_000_000, false);
    assert_eq!(code, 0, "guest failed:\n{out}");
    assert_eq!(out, "gpgrp=-1 self=0 dev_tty=0\n");
}
