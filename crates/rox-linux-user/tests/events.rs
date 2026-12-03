//! C guests for the modern event, timer, signal-fd and procfs syscall families.
//!
//! Every case compiles a small aarch64 C guest, runs it under qemu-aarch64 as the reference
//! and under rox's T0 runner, then compares stdout and the exit status. The guests print only
//! values that are logically identical on both implementations: addresses, pids and host
//! paths are deliberately kept out of the output.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    let _guard = process_lock();
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping event guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping event guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping event guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

/// Serialises everything that spawns a host process or runs a guest.
///
/// rox guests run in this process and own real host descriptors, which are not close-on-exec.
/// A sibling test that forks (the cross compiler, qemu) between `fork` and `exec` holds a copy
/// of a guest's pipe write end, so the guest's `close` no longer hangs up the pipe and the
/// differential output flips under load.
static PROCESS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn process_lock() -> std::sync::MutexGuard<'static, ()> {
    PROCESS_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-events-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile_with(dir: &Path, name: &str, source: &str, base: &[&str], extra: &[&str]) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let _guard = process_lock();
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(base)
        .args(extra)
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

const COMMON_CFLAGS: &[&str] = &[
    "-O2",
    "-Wall",
    "-Wno-unused-variable",
    "-Wno-unused-function",
    "-Wno-unused-result",
];

fn compile(dir: &Path, name: &str, source: &str, extra: &[&str]) -> PathBuf {
    let mut base = Vec::with_capacity(COMMON_CFLAGS.len() + 1);
    base.push("-static");
    base.extend_from_slice(COMMON_CFLAGS);
    compile_with(dir, name, source, &base, extra)
}

fn compile_static_pie(dir: &Path, name: &str, source: &str) -> PathBuf {
    let mut base = Vec::with_capacity(COMMON_CFLAGS.len() + 1);
    base.push("-static-pie");
    base.extend_from_slice(COMMON_CFLAGS);
    compile_with(dir, name, source, &base, &[])
}

/// A path to `path` relative to the current directory, so a fixture can be invoked the way a
/// shell would when the user runs `rox run target/guests/pie_hello`.
fn relative_to_cwd(path: &Path) -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?.canonicalize().ok()?;
    let target = path.canonicalize().ok()?;
    for (up, ancestor) in cwd.ancestors().enumerate() {
        if let Ok(rest) = target.strip_prefix(ancestor) {
            let mut relative = PathBuf::new();
            for _ in 0..up {
                relative.push("..");
            }
            relative.push(rest);
            return Some(relative);
        }
    }
    None
}

/// 128 + signo for a process killed by a host signal, its exit code otherwise.
fn status_code(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    match status.code() {
        Some(code) => code,
        None => 128 + status.signal().unwrap_or(0),
    }
}

fn qemu(image: &Path, args: &[&str]) -> (Vec<u8>, i32) {
    let _guard = process_lock();
    let output = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .arg(image)
        .args(args)
        .output()
        .expect("run qemu-aarch64");
    (output.stdout, status_code(&output.status))
}

fn rox(image: &Path, args: &[&str], budget: u64) -> (Vec<u8>, i32) {
    let _guard = process_lock();
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        sysroot: Some(PathBuf::from(SYSROOT)),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let mut argv = vec![image.to_string_lossy().into_owned()];
    argv.extend(args.iter().map(|arg| (*arg).to_string()));
    let path = image.to_string_lossy().into_owned();
    let status = run_static_with(&path, &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Compile a guest and compare rox's stdout/exit with qemu's.
fn compare_with(label: &str, source: &str, extra: &[&str], budget: u64) -> PathBuf {
    let Some(()) = toolchain() else {
        return PathBuf::new();
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, extra);
    let (want_out, want_code) = qemu(&image, &[]);
    let (got_out, got_code) = rox(&image, &[], budget);
    assert_eq!(
        got_out,
        want_out,
        "{label}: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(
        got_code,
        want_code,
        "{label}: exit status differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    image
}

fn compare(label: &str, source: &str) -> PathBuf {
    compare_with(label, source, &[], 50_000_000)
}

const EVENTFD_EPOLL: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    int flags = fcntl(efd, F_GETFL);
    printf("eventfd=%d nonblock=%d cloexec=%d\n", efd >= 0, (flags & O_NONBLOCK) != 0,
           (fcntl(efd, F_GETFD) & FD_CLOEXEC) != 0);
    uint64_t v = 3;
    ssize_t w = write(efd, &v, 8);
    uint64_t r = 0;
    ssize_t rd = read(efd, &r, 8);
    printf("efd write=%zd read=%zd value=%llu\n", w, rd, (unsigned long long)r);
    errno = 0;
    printf("efd empty eagain=%d\n", read(efd, &r, 8) < 0 && errno == EAGAIN);
    // A short eventfd read is EINVAL, like the kernel.
    errno = 0;
    printf("efd short einval=%d\n", read(efd, &r, 4) < 0 && errno == EINVAL);
    close(efd);

    int ep = epoll_create1(EPOLL_CLOEXEC);
    int p[2];
    int pipe_ok = pipe2(p, O_NONBLOCK | O_CLOEXEC) == 0;
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN;
    ev.data.u64 = 42;
    int add = epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev);
    struct epoll_event out[4];
    int n = epoll_wait(ep, out, 4, 0);
    printf("epoll create=%d pipe=%d add=%d empty=%d\n", ep >= 0, pipe_ok, add, n);
    errno = 0;
    printf("epoll eexist=%d\n", epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev) < 0 && errno == EEXIST);
    errno = 0;
    printf("epoll badfd=%d\n", epoll_ctl(ep, EPOLL_CTL_DEL, 500, &ev) < 0 && errno == EBADF);
    errno = 0;
    printf("epoll badop=%d\n", epoll_ctl(ep, 99, p[0], &ev) < 0 && errno == EINVAL);
    errno = 0;
    printf("epoll enoent=%d\n", epoll_ctl(ep, EPOLL_CTL_MOD, 500, &ev) < 0 && errno == EBADF);
    (void)write(p[1], "x", 1);
    // qemu-user does not round-trip epoll_event.data, so the payload is checked by the unit
    // tests instead and this guest compares the event mask only.
    n = epoll_wait(ep, out, 4, 0);
    printf("epoll ready=%d in=%d\n", n, n > 0 && (out[0].events & EPOLLIN) != 0);
    char c = 0;
    (void)read(p[0], &c, 1);
    close(p[1]);
    n = epoll_wait(ep, out, 4, 0);
    printf("epoll hup=%d\n", n > 0 && (out[0].events & EPOLLHUP) != 0);
    close(ep);
    close(p[0]);

    // Level-triggered EPOLLOUT: a writable pipe is ready every time until the pipe fills.
    int ep2 = epoll_create1(0);
    int q[2];
    (void)pipe(q);
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLOUT;
    ev.data.u64 = 7;
    (void)epoll_ctl(ep2, EPOLL_CTL_ADD, q[1], &ev);
    n = epoll_wait(ep2, out, 4, 0);
    int first = n > 0 && (out[0].events & EPOLLOUT) != 0;
    n = epoll_wait(ep2, out, 4, 0);
    int level = n > 0 && (out[0].events & EPOLLOUT) != 0;
    ev.events = EPOLLIN;
    (void)epoll_ctl(ep2, EPOLL_CTL_MOD, q[1], &ev);
    n = epoll_wait(ep2, out, 4, 0);
    printf("epoll out=%d level=%d mod_quiet=%d\n", first, level, n == 0);
    close(ep2);
    close(q[0]);
    close(q[1]);

    // An eventfd wakes a blocking epoll_wait from another thread.
    int wake[2];
    (void)pipe(wake);
    int efd2 = eventfd(0, EFD_NONBLOCK);
    int ep3 = epoll_create1(0);
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN;
    ev.data.u64 = 9;
    (void)epoll_ctl(ep3, EPOLL_CTL_ADD, efd2, &ev);
    pid_t pid = fork();
    if (pid == 0) {
        char byte;
        (void)read(wake[0], &byte, 1);
        uint64_t one = 1;
        (void)write(efd2, &one, 8);
        _exit(0);
    }
    (void)write(wake[1], "g", 1);
    n = epoll_wait(ep3, out, 4, 2000);
    printf("epoll wake=%d in=%d\n", n, n > 0 && (out[0].events & EPOLLIN) != 0);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    close(ep3);
    close(efd2);
    close(wake[0]);
    close(wake[1]);
    return 0;
}
"##;

const TIMERFD: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/timerfd.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int tfd = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
    printf("timerfd create=%d nonblock=%d\n", tfd >= 0,
           (fcntl(tfd, F_GETFL) & O_NONBLOCK) != 0);
    struct itimerspec its;
    memset(&its, 0, sizeof its);
    its.it_value.tv_nsec = 40 * 1000 * 1000L;
    printf("timerfd set=%d\n", timerfd_settime(tfd, 0, &its, NULL) == 0);
    uint64_t exp = 99;
    errno = 0;
    printf("timerfd early=%d\n", read(tfd, &exp, 8) < 0 && errno == EAGAIN);

    struct pollfd pf = { .fd = tfd, .events = POLLIN };
    int pr = poll(&pf, 1, 2000);
    printf("timerfd poll=%d in=%d\n", pr, (pf.revents & POLLIN) != 0);
    errno = 0;
    ssize_t tr = read(tfd, &exp, 8);
    printf("timerfd read=%zd exp>=1=%d\n", tr, exp >= 1);

    // The reading cleared the expiration, so an immediate second read is EAGAIN.
    errno = 0;
    printf("timerfd cleared=%d\n", read(tfd, &exp, 8) < 0 && errno == EAGAIN);

    // An interval timer keeps firing and each read reports at least one expiration. The guest
    // waits with poll instead of a sleep syscall, which this emulator does not provide.
    memset(&its, 0, sizeof its);
    its.it_value.tv_nsec = 1000 * 1000L;
    its.it_interval.tv_nsec = 1000 * 1000L;
    printf("timerfd interval=%d\n", timerfd_settime(tfd, 0, &its, NULL) == 0);
    pf.revents = 0;
    (void)poll(&pf, 1, 2000);
    exp = 0;
    tr = read(tfd, &exp, 8);
    int first_tick = tr == 8 && exp >= 1;
    pf.revents = 0;
    int second = poll(&pf, 1, 2000);
    exp = 0;
    tr = read(tfd, &exp, 8);
    printf("timerfd ticks=%d again=%d exp>=1=%d\n", first_tick, second == 1,
           tr == 8 && exp >= 1);
    struct itimerspec cur;
    memset(&cur, 0, sizeof cur);
    printf("timerfd get=%d interval_ns=%ld\n", timerfd_gettime(tfd, &cur) == 0,
           (long)cur.it_interval.tv_nsec);

    // Disarming makes the timer unreadable again.
    memset(&its, 0, sizeof its);
    printf("timerfd disarm=%d\n", timerfd_settime(tfd, 0, &its, NULL) == 0);
    pf.revents = 0;
    int quiet = poll(&pf, 1, 50);
    errno = 0;
    printf("timerfd disarmed=%d\n", quiet == 0 && read(tfd, &exp, 8) < 0 && errno == EAGAIN);

    // A timerfd is a normal epoll source.
    int ep = epoll_create1(0);
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN;
    ev.data.u64 = 5;
    (void)epoll_ctl(ep, EPOLL_CTL_ADD, tfd, &ev);
    memset(&its, 0, sizeof its);
    its.it_value.tv_nsec = 20 * 1000 * 1000L;
    (void)timerfd_settime(tfd, 0, &its, NULL);
    struct epoll_event out[2];
    int n = epoll_wait(ep, out, 2, 2000);
    printf("timerfd epoll=%d data=%llu\n", n,
           (unsigned long long)(n > 0 ? out[0].data.u64 : 0));
    printf("timerfd bad clock=%d\n", timerfd_create(12345, 0) < 0 && errno == EINVAL);
    close(ep);
    close(tfd);
    return 0;
}
"##;

const SIGNALFD: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/signalfd.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGUSR1);
    sigaddset(&mask, SIGUSR2);
    sigprocmask(SIG_BLOCK, &mask, NULL);
    int sfd = signalfd(-1, &mask, SFD_NONBLOCK | SFD_CLOEXEC);
    printf("signalfd=%d nonblock=%d cloexec=%d\n", sfd >= 0,
           (fcntl(sfd, F_GETFL) & O_NONBLOCK) != 0,
           (fcntl(sfd, F_GETFD) & FD_CLOEXEC) != 0);

    struct signalfd_siginfo si;
    memset(&si, 0, sizeof si);
    errno = 0;
    printf("signalfd empty=%d\n", read(sfd, &si, sizeof si) < 0 && errno == EAGAIN);

    (void)kill(getpid(), SIGUSR1);
    memset(&si, 0, sizeof si);
    ssize_t n = read(sfd, &si, sizeof si);
    printf("signalfd read=%d signo=%u pidok=%d code_ok=%d\n", n == (ssize_t)sizeof si,
           si.ssi_signo, si.ssi_pid == (unsigned)getpid(), si.ssi_code < 0);

    // A short read on a signalfd is EINVAL: the record is fixed size.
    errno = 0;
    printf("signalfd short=%d\n", read(sfd, &si, 8) < 0 && errno == EINVAL);

    // epoll sees the signalfd as readable once a watched signal is pending.
    int ep = epoll_create1(0);
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN;
    ev.data.u64 = 3;
    (void)epoll_ctl(ep, EPOLL_CTL_ADD, sfd, &ev);
    struct epoll_event out[2];
    int ready = epoll_wait(ep, out, 2, 0);
    printf("signalfd epoll quiet=%d\n", ready == 0);
    (void)kill(getpid(), SIGUSR2);
    ready = epoll_wait(ep, out, 2, 1000);
    printf("signalfd epoll=%d data=%llu\n", ready,
           (unsigned long long)(ready > 0 ? out[0].data.u64 : 0));
    memset(&si, 0, sizeof si);
    printf("signalfd usr2=%d signo=%u\n", read(sfd, &si, sizeof si) == (ssize_t)sizeof si,
           si.ssi_signo);

    // Updating the mask of an existing signalfd returns the same descriptor.
    sigset_t mask2;
    sigemptyset(&mask2);
    sigaddset(&mask2, SIGUSR1);
    printf("signalfd update=%d\n", signalfd(sfd, &mask2, SFD_NONBLOCK) == sfd);
    sigprocmask(SIG_UNBLOCK, &mask, NULL);
    close(ep);
    close(sfd);
    return 0;
}
"##;

const MEMFD: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/memfd.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int fd = memfd_create("rox-test", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    printf("memfd=%d cloexec=%d seals0=%x\n", fd >= 0, (fcntl(fd, F_GETFD) & FD_CLOEXEC) != 0,
           fcntl(fd, F_GET_SEALS));
    printf("memfd truncate=%d\n", ftruncate(fd, 4096) == 0);
    printf("memfd write=%d\n", write(fd, "hello", 5) == 5);
    printf("memfd seek=%d\n", lseek(fd, 0, SEEK_SET) == 0);
    char buf[8];
    memset(buf, 0, sizeof buf);
    ssize_t n = read(fd, buf, 5);
    printf("memfd read=%d data=%s\n", n == 5, buf);
    struct stat st;
    printf("memfd fstat=%d size=%lld reg=%d\n", fstat(fd, &st) == 0, (long long)st.st_size,
           S_ISREG(st.st_mode));

    int add = fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_SHRINK);
    int seals = fcntl(fd, F_GET_SEALS);
    printf("memfd add=%d seals=%x\n", add == 0, seals);
    errno = 0;
    printf("memfd write_sealed=%d eperm=%d\n", write(fd, "x", 1) < 0, errno == EPERM);
    errno = 0;
    printf("memfd shrink_sealed=%d eperm=%d\n", ftruncate(fd, 10) < 0, errno == EPERM);
    // Growing was not sealed.
    printf("memfd grow=%d\n", ftruncate(fd, 8192) == 0);

    // A second seal via F_SEAL_SEAL then rejects further sealing.
    printf("memfd seal_seal=%d\n", fcntl(fd, F_ADD_SEALS, F_SEAL_SEAL) == 0);
    errno = 0;
    printf("memfd seal_locked=%d eperm=%d\n", fcntl(fd, F_ADD_SEALS, F_SEAL_GROW) < 0,
           errno == EPERM);
    close(fd);

    // memfd_create validates flags and rejects huge pages.
    errno = 0;
    printf("memfd huge=%d\n", memfd_create("x", MFD_HUGETLB) < 0 && errno == EINVAL);
    errno = 0;
    printf("memfd badflag=%d\n", memfd_create("x", 0x40000000) < 0 && errno == EINVAL);
    return 0;
}
"##;

const POLL_SELECT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int p[2];
    printf("pipe2=%d nonblock=%d cloexec=%d\n", pipe2(p, O_NONBLOCK | O_CLOEXEC) == 0,
           (fcntl(p[0], F_GETFL) & O_NONBLOCK) != 0,
           (fcntl(p[0], F_GETFD) & FD_CLOEXEC) != 0);
    int d = dup3(p[0], 90, O_CLOEXEC);
    printf("dup3=%d cloexec=%d\n", d == 90, (fcntl(90, F_GETFD) & FD_CLOEXEC) != 0);
    errno = 0;
    printf("dup3 same=%d\n", dup3(90, 90, 0) < 0 && errno == EINVAL);
    errno = 0;
    printf("dup3 badflag=%d\n", dup3(90, 91, O_NONBLOCK) < 0 && errno == EINVAL);
    (void)close(90);

    struct pollfd pfd = { .fd = p[0], .events = POLLIN };
    struct timespec ts = { 0, 30 * 1000 * 1000L };
    printf("ppoll timeout=%d\n", ppoll(&pfd, 1, &ts, NULL) == 0);
    (void)write(p[1], "y", 1);
    pfd.revents = 0;
    printf("ppoll ready=%d in=%d\n", ppoll(&pfd, 1, NULL, NULL) == 1,
           (pfd.revents & POLLIN) != 0);

    fd_set rf;
    FD_ZERO(&rf);
    FD_SET(p[0], &rf);
    struct timespec zero = { 0, 0 };
    int ps = pselect(p[0] + 1, &rf, NULL, NULL, &zero, NULL);
    printf("pselect ready=%d in=%d\n", ps == 1, FD_ISSET(p[0], &rf) != 0);
    FD_ZERO(&rf);
    struct timespec small = { 0, 20 * 1000 * 1000L };
    ps = pselect(p[0] + 1, &rf, NULL, NULL, &small, NULL);
    printf("pselect empty=%d\n", ps == 0);

    // select(0, ..., timeout) is a sleep and reports no descriptors.
    struct timespec nap = { 0, 5 * 1000 * 1000L };
    printf("select sleep=%d\n", pselect(0, NULL, NULL, NULL, &nap, NULL) == 0);
    close(p[0]);
    close(p[1]);
    return 0;
}
"##;

const MAPS: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int in_range(unsigned long addr, unsigned long start, unsigned long end) {
    return addr >= start && addr < end;
}

int main(void) {
    setbuf(stdout, NULL);
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) {
        printf("maps open failed %d\n", errno);
        return 2;
    }
    char line[1024];
    int lines = 0, parse_ok = 1, sorted = 1, overlaps = 0, perms_ok = 1;
    int text_found = 0, text_exec = 0, stack_found = 0, stack_write = 0;
    int heap_found = 0, heap_write = 0, path_seen = 0;
    unsigned long prev_end = 0;
    unsigned long main_addr = (unsigned long)(void *)main;
    char local = 0;
    unsigned long stack_addr = (unsigned long)(void *)&local;
    void *heap = malloc(64 * 1024);
    if (heap) memset(heap, 1, 64 * 1024);
    unsigned long heap_addr = (unsigned long)heap;
    while (fgets(line, sizeof line, f)) {
        unsigned long start = 0, end = 0, offset = 0, inode = 0;
        char perms[8] = {0};
        char dev[16] = {0};
        char rest[512] = {0};
        int n = sscanf(line, "%lx-%lx %7s %lx %15s %lu %511[^\n]", &start, &end, perms,
                       &offset, dev, &inode, rest);
        if (n < 5) parse_ok = 0;
        if (end <= start) parse_ok = 0;
        if (strlen(perms) != 4 || perms[3] != 'p') perms_ok = 0;
        if (perms[0] != 'r' && perms[0] != '-') perms_ok = 0;
        if (perms[1] != 'w' && perms[1] != '-') perms_ok = 0;
        if (perms[2] != 'x' && perms[2] != '-') perms_ok = 0;
        if (start < prev_end) overlaps = 1;
        if (end < start) sorted = 0;
        prev_end = end;
        if (n == 7 && rest[0]) path_seen++;
        if (in_range(main_addr, start, end)) {
            text_found = 1;
            if (perms[2] == 'x') text_exec = 1;
        }
        if (in_range(stack_addr, start, end)) {
            stack_found = 1;
            if (perms[1] == 'w') stack_write = 1;
        }
        if (in_range(heap_addr, start, end)) {
            heap_found = 1;
            if (perms[1] == 'w') heap_write = 1;
        }
        lines++;
    }
    fclose(f);
    printf("maps lines=%d parse=%d sorted=%d perms=%d text=%d%s stack=%d%s heap=%d%s\n",
           lines > 0, parse_ok, !overlaps && sorted, perms_ok, text_found, text_exec ? "/x" : "",
           stack_found, stack_write ? "/w" : "", heap_found, heap_write ? "/w" : "");

    // fstat and stat of a procfs file report a regular file with no size.
    struct stat st;
    memset(&st, 0, sizeof st);
    int ok = stat("/proc/self/maps", &st) == 0;
    printf("maps stat=%d reg=%d size0=%d\n", ok, S_ISREG(st.st_mode), st.st_size == 0);
    int fd = open("/proc/self/maps", O_RDONLY);
    struct stat fst;
    memset(&fst, 0, sizeof fst);
    int fok = fd >= 0 && fstat(fd, &fst) == 0;
    // qemu-user answers this open from a temporary file, so its descriptor size is the real
    // content length while a kernel reports 0; only the regular-file mode is comparable.
    printf("maps open=%d fstat=%d reg=%d\n", fd >= 0, fok, fok && S_ISREG(fst.st_mode));
    if (fd >= 0) {
        char first[64];
        ssize_t n = read(fd, first, 16);
        printf("maps read=%d dash=%d\n", n > 0, n > 0 && memchr(first, '-', n) != NULL);
        printf("maps seek=%d\n", lseek(fd, 0, SEEK_SET) == 0);
        char whole[8192];
        n = read(fd, whole, sizeof whole);
        printf("maps reread=%d\n", n > 0);
        close(fd);
    }
    free(heap);
    return 0;
}
"##;

const PROCINFO: &str = r##"#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int has_line(const char *buf, const char *key) {
    return strstr(buf, key) != NULL;
}

int main(void) {
    setbuf(stdout, NULL);

    DIR *d = opendir("/proc/self");
    if (!d) {
        printf("procself open failed %d\n", errno);
        return 2;
    }
    struct dirent *e;
    int count = 0, dots = 0, maps = 0, statf = 0, statusf = 0, comm = 0, cmdline = 0;
    while ((e = readdir(d))) {
        count++;
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) dots++;
        if (!strcmp(e->d_name, "maps")) maps = 1;
        if (!strcmp(e->d_name, "stat")) statf = 1;
        if (!strcmp(e->d_name, "status")) statusf = 1;
        if (!strcmp(e->d_name, "comm")) comm = 1;
        if (!strcmp(e->d_name, "cmdline")) cmdline = 1;
    }
    closedir(d);
    printf("procself count>5=%d dots=%d maps=%d stat=%d status=%d comm=%d cmdline=%d\n",
           count > 5, dots == 2, maps, statf, statusf, comm, cmdline);

    DIR *root = opendir("/proc");
    int self = 0;
    if (root) {
        while ((e = readdir(root))) {
            if (!strcmp(e->d_name, "self")) self = 1;
        }
        closedir(root);
    }
    printf("proc self_entry=%d\n", self);

    FILE *f = fopen("/proc/self/stat", "r");
    char statbuf[2048];
    size_t n = f ? fread(statbuf, 1, sizeof statbuf - 1, f) : 0;
    if (f) fclose(f);
    statbuf[n] = 0;
    long pid = 0, ppid = 0;
    char commtxt[64] = {0};
    char state = 0;
    int fields = 0;
    if (n > 0) {
        fields = sscanf(statbuf, "%ld (%63[^)]) %c %ld", &pid, commtxt, &state, &ppid);
        int spaces = 0;
        for (size_t i = 0; i < n; i++) if (statbuf[i] == ' ') spaces++;
        fields = spaces + 1;
    }
    printf("stat ok=%d pid>0=%d ppid>0=%d comm_nonempty=%d state_alpha=%d fields>=40=%d\n",
           n > 0, pid > 0, ppid > 0, commtxt[0] != 0,
           state >= 'A' && state <= 'Z', fields >= 40);

    f = fopen("/proc/self/status", "r");
    char status[8192];
    n = f ? fread(status, 1, sizeof status - 1, f) : 0;
    if (f) fclose(f);
    status[n] = 0;
    printf("status ok=%d name=%d vm=%d threads=%d sigblk=%d uid=%d\n", n > 0,
           has_line(status, "Name:\t"), has_line(status, "VmSize:"),
           has_line(status, "Threads:\t"), has_line(status, "SigBlk:\t"),
           has_line(status, "Uid:\t"));

    f = fopen("/proc/self/cmdline", "r");
    char cmd[256];
    n = f ? fread(cmd, 1, sizeof cmd, f) : 0;
    if (f) fclose(f);
    printf("cmdline nonempty=%d\n", n > 0);

    f = fopen("/proc/self/comm", "r");
    char commbuf[64];
    n = f ? fread(commbuf, 1, sizeof commbuf - 1, f) : 0;
    if (f) fclose(f);
    commbuf[n] = 0;
    printf("comm ok=%d newline=%d\n", n > 0, n > 0 && commbuf[n - 1] == '\n');

    char link[512];
    ssize_t ln = readlink("/proc/self", link, sizeof link - 1);
    int self_pid = ln > 0;
    for (ssize_t i = 0; i < ln && self_pid; i++)
        if (link[i] < '0' || link[i] > '9') self_pid = 0;
    printf("readlink self=%d pidlike=%d\n", ln > 0, self_pid);

    ln = readlink("/proc/self/exe", link, sizeof link - 1);
    if (ln > 0) link[ln] = 0;
    printf("readlink exe=%d absolute=%d\n", ln > 0, ln > 0 && link[0] == '/');

    ln = readlink("/proc/self/cwd", link, sizeof link - 1);
    printf("readlink cwd=%d absolute=%d\n", ln > 0, ln > 0 && link[0] == '/');

    ln = readlink("/proc/self/root", link, sizeof link - 1);
    printf("readlink root=%d slash=%d\n", ln > 0, ln == 1 && link[0] == '/');

    struct stat st;
    memset(&st, 0, sizeof st);
    printf("stat maps reg=%d\n",
           stat("/proc/self/stat", &st) == 0 && S_ISREG(st.st_mode));
    return 0;
}
"##;

const MISC: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    unsigned char a[16], b[16];
    memset(a, 0, sizeof a);
    memset(b, 0, sizeof b);
    ssize_t g1 = getrandom(a, sizeof a, 0);
    ssize_t g2 = getrandom(b, sizeof b, 0);
    printf("getrandom=%d differ=%d\n", g1 == 16 && g2 == 16, memcmp(a, b, 16) != 0);
    errno = 0;
    printf("getrandom badflag=%d\n", getrandom(a, 16, 0x10) < 0 && errno == EINVAL);

    unsigned char mask[128];
    memset(mask, 0, sizeof mask);
    int ga = sched_getaffinity(0, sizeof mask, (cpu_set_t *)mask);
    printf("affinity=%d cpu0=%d\n", ga >= 8, ga >= 8 && (mask[0] & 1) != 0);
    memset(mask, 0, sizeof mask);
    mask[0] = 1;
    printf("affinity set=%d\n", sched_setaffinity(0, sizeof mask, (cpu_set_t *)mask) == 0);

    struct rlimit old;
    memset(&old, 0, sizeof old);
    int pr = prlimit(0, RLIMIT_NOFILE, NULL, &old);
    struct rlimit same = old;
    int set = prlimit(0, RLIMIT_NOFILE, &same, NULL);
    struct rlimit again;
    memset(&again, 0, sizeof again);
    int get2 = prlimit(0, RLIMIT_NOFILE, NULL, &again);
    printf("prlimit=%d cur>0=%d roundtrip=%d\n", pr == 0 && set == 0 && get2 == 0,
           old.rlim_cur > 0, again.rlim_cur == old.rlim_cur && again.rlim_max == old.rlim_max);
    struct rlimit bad = { 100, 10 };
    errno = 0;
    printf("prlimit cur>max=%d einval=%d\n", prlimit(0, RLIMIT_NOFILE, &bad, NULL) < 0,
           errno == EINVAL);
    errno = 0;
    printf("prlimit bad resource=%d\n",
           prlimit(0, (enum __rlimit_resource)99, NULL, &old) < 0);

    char path[] = "/tmp/rox-events-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) {
        printf("mkstemp failed %d\n", errno);
        return 2;
    }
    (void)unlink(path);
    int fa = fallocate(fd, 0, 0, 4096);
    struct stat st;
    printf("fallocate=%d size=%lld\n", fa == 0, fa == 0 && fstat(fd, &st) == 0 &&
           (long long)st.st_size == 4096);
    errno = 0;
    printf("fallocate badlen=%d\n", fallocate(fd, 0, 0, 0) < 0 && errno == EINVAL);
    (void)close(fd);

    char src[] = "/tmp/rox-cfr-src-XXXXXX";
    char dst[] = "/tmp/rox-cfr-dst-XXXXXX";
    int in = mkstemp(src);
    int out = mkstemp(dst);
    if (in < 0 || out < 0) return 2;
    (void)unlink(src);
    (void)unlink(dst);
    (void)write(in, "abcdef", 6);
    (void)lseek(in, 0, SEEK_SET);
    (void)lseek(out, 0, SEEK_SET);
    ssize_t copied = copy_file_range(in, NULL, out, NULL, 6, 0);
    (void)lseek(out, 0, SEEK_SET);
    char buf[8];
    memset(buf, 0, sizeof buf);
    ssize_t got = read(out, buf, 6);
    printf("copy_file_range=%d data=%d\n", copied == 6, got == 6 && memcmp(buf, "abcdef", 6) == 0);
    errno = 0;
    printf("copy_file_range flag=%d\n", copy_file_range(in, NULL, out, NULL, 1, 1) < 0 &&
           errno == EINVAL);
    (void)close(in);
    (void)close(out);

    // statx reports the basic fields for a regular file.
    char target[] = "/tmp/rox-statx-XXXXXX";
    int tf = mkstemp(target);
    if (tf < 0) return 2;
    (void)write(tf, "hello", 5);
    struct statx stx;
    memset(&stx, 0, sizeof stx);
    int sx = statx(AT_FDCWD, "/proc/self/stat", 0, STATX_BASIC_STATS, &stx);
    printf("statx proc=%d mask=%d reg=%d size0=%d\n", sx == 0,
           (stx.stx_mask & STATX_BASIC_STATS) == STATX_BASIC_STATS, S_ISREG(stx.stx_mode),
           stx.stx_size == 0);
    memset(&stx, 0, sizeof stx);
    sx = statx(AT_FDCWD, target, 0, STATX_BASIC_STATS, &stx);
    printf("statx file=%d reg=%d size5=%d\n", sx == 0, S_ISREG(stx.stx_mode),
           stx.stx_size == 5);
    (void)unlink(target);
    (void)close(tf);
    return 0;
}
"##;

#[test]
fn eventfd_epoll_and_pipe_flags_match_qemu() {
    compare("eventfd-epoll", EVENTFD_EPOLL);
}

#[test]
fn timerfd_one_shot_interval_and_epoll_match_qemu() {
    compare("timerfd", TIMERFD);
}

#[test]
fn signalfd_siginfo_and_epoll_wakeup_match_qemu() {
    compare("signalfd", SIGNALFD);
}

#[test]
fn memfd_create_and_sealing_match_qemu() {
    compare("memfd", MEMFD);
}

#[test]
fn ppoll_pselect6_dup3_and_pipe2_match_qemu() {
    compare("poll-select", POLL_SELECT);
}

#[test]
fn proc_self_maps_format_and_contents_match_qemu() {
    compare("maps", MAPS);
}

#[test]
fn proc_self_stat_status_and_readdir_match_qemu() {
    compare("procinfo", PROCINFO);
}

#[test]
fn getrandom_affinity_prlimit_fallocate_copy_and_statx_match_qemu() {
    compare("misc", MISC);
}

/// Busybox pipelines through the library, so the runner is exercised with this crate's code
/// even when the rox CLI itself cannot be rebuilt (the CLI depends on the JIT tiers).
#[test]
fn busybox_pipelines_through_the_library_match_qemu() {
    let Some(()) = toolchain() else {
        return;
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/rootfs");
    let busybox = root.join("bin/busybox");
    if !busybox.is_file() {
        eprintln!(
            "skipping busybox pipeline: {} is missing; run cargo xtask rootfs",
            busybox.display()
        );
        return;
    }
    let busybox = std::fs::canonicalize(&busybox).unwrap();
    let b = busybox.to_string_lossy().into_owned();
    let cases = [
        format!("echo hi | {b} wc -l"),
        format!("printf 'b\\na\\n' | {b} sort | {b} wc -l"),
        format!("for i in 1 2 3; do echo x$i | {b} wc -l; done"),
        "echo hi | /bin/cat".to_string(),
        format!("{b} echo nested"),
    ];
    for command in cases {
        let _guard = process_lock();
        let expected = Command::new("qemu-aarch64")
            .arg("-L")
            .arg(&root)
            .arg(&busybox)
            .args(["sh", "-c", &command])
            .env("QEMU_LD_PREFIX", &root)
            .output()
            .expect("run qemu-aarch64");
        let out_path = std::env::temp_dir().join(format!(
            "rox-busybox-{}-{}.out",
            std::process::id(),
            command.len()
        ));
        let file = std::fs::File::create(&out_path).unwrap();
        let mut options = RunOptions {
            sysroot: Some(root.clone()),
            ..RunOptions::default()
        };
        options.fds.redirect_file(1, file);
        let argv = vec![
            busybox.to_string_lossy().into_owned(),
            "sh".to_string(),
            "-c".to_string(),
            command.clone(),
        ];
        let status = run_static_with(&busybox.to_string_lossy(), &argv, &[], options)
            .unwrap_or_else(|error| panic!("rox failed on {command}: {error}"));
        let actual = std::fs::read(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        assert_eq!(
            actual,
            expected.stdout,
            "{command}: stdout differs\n  qemu: {}\n  rox:  {}",
            String::from_utf8_lossy(&expected.stdout),
            String::from_utf8_lossy(&actual)
        );
        assert_eq!(
            status.code,
            status_code(&expected.status),
            "{command}: exit status differs"
        );
    }
}

const RELATIVE_PIE: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    char buf[512];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    int absolute = n > 0 && buf[0] == '/';
    printf("exe read=%d absolute=%d\n", n > 0, absolute);
    return absolute ? 0 : 3;
}
"##;

/// A static-PIE glibc guest calls readlink("/proc/self/exe") from _dl_get_origin, which asserts
/// that the result is an absolute path. Invoking rox with a relative fixture path must therefore
/// still report an absolute /proc/self/exe, exactly as qemu and the kernel do.
#[test]
fn static_pie_exe_path_is_absolute_for_a_relative_invocation() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("relative-pie");
    let image = compile_static_pie(&dir, "relative_pie", RELATIVE_PIE);
    let (want_out, want_code) = qemu(&image, &[]);
    let relative = relative_to_cwd(&image).expect("a relative path to the fixture");
    assert!(
        relative.is_relative(),
        "the fixture path must be relative: {}",
        relative.display()
    );
    let (got_out, got_code) = rox(&relative, &[], 50_000_000);
    assert_eq!(
        got_out,
        want_out,
        "relative invocation: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(
        got_code, want_code,
        "relative invocation: exit status differs"
    );
}

const INOTIFY: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>

static int read_events(int fd, unsigned *mask, int *name_a, int *name_b, int *ignored) {
    char buf[8192];
    int any = 0;
    ssize_t n;
    while ((n = read(fd, buf, sizeof buf)) > 0) {
        any = 1;
        for (ssize_t off = 0; off + (ssize_t)sizeof(struct inotify_event) <= n;) {
            struct inotify_event *ev = (struct inotify_event *)(buf + off);
            *mask |= ev->mask;
            if (ev->mask & IN_IGNORED) *ignored = 1;
            if (ev->len > 0) {
                if (!strcmp(ev->name, "a.txt")) *name_a = 1;
                if (!strcmp(ev->name, "b.txt")) *name_b = 1;
            }
            off += sizeof(struct inotify_event) + ev->len;
        }
    }
    return any;
}

int main(void) {
    setbuf(stdout, NULL);

    char dir[] = "/tmp/rox-ino-XXXXXX";
    if (!mkdtemp(dir)) { printf("ino dir=0\n"); return 2; }
    int fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    int nonblock = fd >= 0 && (fcntl(fd, F_GETFL) & O_NONBLOCK) != 0;
    int cloexec = fd >= 0 && (fcntl(fd, F_GETFD) & FD_CLOEXEC) != 0;
    printf("ino init=%d nonblock=%d cloexec=%d\n", fd >= 0, nonblock, cloexec);
    if (fd < 0) return 2;

    int wd = inotify_add_watch(fd, dir,
                               IN_CREATE | IN_DELETE | IN_MODIFY | IN_CLOSE_WRITE | IN_OPEN);
    printf("ino add=%d\n", wd >= 1);
    char path[256];
    snprintf(path, sizeof path, "%s/a.txt", dir);
    int f = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (f >= 0) { ssize_t w = write(f, "x", 1); (void)w; close(f); }
    struct pollfd pf;
    pf.fd = fd; pf.events = POLLIN; pf.revents = 0;
    int pr = poll(&pf, 1, 2000);
    printf("ino poll=%d in=%d\n", pr, (pf.revents & POLLIN) != 0);
    unsigned mask = 0;
    int name_a = 0, name_b = 0, ignored = 0;
    int any = read_events(fd, &mask, &name_a, &name_b, &ignored);
    printf("ino create any=%d create=%d open=%d close_write=%d modify=%d name=%d\n",
           any, (mask & IN_CREATE) != 0, (mask & IN_OPEN) != 0,
           (mask & IN_CLOSE_WRITE) != 0, (mask & IN_MODIFY) != 0, name_a);

    unlink(path);
    mask = 0;
    any = read_events(fd, &mask, &name_a, &name_b, &ignored);
    printf("ino delete any=%d delete=%d name=%d\n",
           any, (mask & IN_DELETE) != 0, name_a);

    // IN_ONESHOT removes the watch after the first event on a second instance.
    int fd2 = inotify_init1(IN_NONBLOCK);
    char bpath[256];
    snprintf(bpath, sizeof bpath, "%s/b.txt", dir);
    int bf = open(bpath, O_CREAT | O_WRONLY, 0600);
    if (bf >= 0) close(bf);
    int wd2 = inotify_add_watch(fd2, bpath, IN_ATTRIB | IN_ONESHOT);
    errno = 0;
    int chmod_rc = chmod(bpath, 0600);
    int chmod_errno = errno;
    int changed = wd2 >= 1 && chmod_rc == 0;
    pf.fd = fd2; pf.events = POLLIN; pf.revents = 0;
    int pr2 = changed ? poll(&pf, 1, 2000) : 0;
    mask = 0;
    any = read_events(fd2, &mask, &name_a, &name_b, &ignored);
    int attrib = any && (mask & IN_ATTRIB) != 0;
    int one_ignored = ignored;
    (void)chmod(bpath, 0644);
    errno = 0;
    char scratch[256];
    ssize_t again = read(fd2, scratch, sizeof scratch);
    int again_errno = errno;
    printf("ino oneshot add=%d chmod=%d errno=%d poll=%d attrib=%d ignored=%d gone=%d eagain=%d\n",
           wd2 >= 1, chmod_rc, chmod_errno, pr2, attrib, one_ignored, again < 0,
           again_errno == EAGAIN);

    int rm = inotify_rm_watch(fd, wd);
    errno = 0;
    int rm2 = inotify_rm_watch(fd, wd);
    int rm2_errno = errno;
    errno = 0;
    int bad = inotify_add_watch(fd, "/tmp/rox-ino-missing-xyz", IN_ALL_EVENTS);
    int bad_errno = errno;
    printf("ino rm=%d again=%d einval=%d missing=%d enoent=%d\n",
           rm, rm2 < 0, rm2_errno == EINVAL, bad < 0, bad_errno == ENOENT);

    // EPOLLET over an inotify instance: one report per new event, even while the queue is not
    // drained, and a fresh report once it was drained and refilled.
    char etdir[] = "/tmp/rox-ino-et-XXXXXX";
    if (!mkdtemp(etdir)) return 2;
    int fd3 = inotify_init1(IN_NONBLOCK);
    (void)inotify_add_watch(fd3, etdir, IN_CREATE);
    int ep = epoll_create1(0);
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN | EPOLLET;
    ev.data.u64 = 0;
    int add_et = epoll_ctl(ep, EPOLL_CTL_ADD, fd3, &ev);
    char cpath[256], dpath[256];
    snprintf(cpath, sizeof cpath, "%s/c.txt", etdir);
    snprintf(dpath, sizeof dpath, "%s/d.txt", etdir);
    int cf = open(cpath, O_CREAT | O_WRONLY, 0600);
    if (cf >= 0) close(cf);
    struct epoll_event out[2];
    int a = epoll_wait(ep, out, 2, 2000);
    int b = epoll_wait(ep, out, 2, 0);
    mask = 0;
    int drained = read_events(fd3, &mask, &name_a, &name_b, &ignored);
    int df = open(dpath, O_CREAT | O_WRONLY, 0600);
    if (df >= 0) close(df);
    int c = epoll_wait(ep, out, 2, 2000);
    printf("ino et add=%d first=%d second=%d drained=%d again=%d\n",
           add_et, a, b, drained, c);

    // EPOLLONESHOT over an inotify instance: quiet after the first report, re-armed by MOD.
    char osdir[] = "/tmp/rox-ino-os-XXXXXX";
    if (!mkdtemp(osdir)) return 2;
    int fd4 = inotify_init1(IN_NONBLOCK);
    (void)inotify_add_watch(fd4, osdir, IN_CREATE);
    int ep2 = epoll_create1(0);
    ev.events = EPOLLIN | EPOLLONESHOT;
    int add_os = epoll_ctl(ep2, EPOLL_CTL_ADD, fd4, &ev);
    char epath[256];
    snprintf(epath, sizeof epath, "%s/e.txt", osdir);
    int ef = open(epath, O_CREAT | O_WRONLY, 0600);
    if (ef >= 0) close(ef);
    int o1 = epoll_wait(ep2, out, 2, 2000);
    int o2 = epoll_wait(ep2, out, 2, 0);
    int mod = epoll_ctl(ep2, EPOLL_CTL_MOD, fd4, &ev);
    int o3 = epoll_wait(ep2, out, 2, 2000);
    printf("ino oneshot add=%d first=%d second=%d mod=%d rearm=%d\n",
           add_os, o1, o2, mod, o3);

    close(ep2);
    close(fd4);
    close(ep);
    close(fd3);
    close(fd2);
    close(fd);
    return 0;
}
"##;

const EPOLL_ET_ONESHOT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    int ep = epoll_create1(0);
    int efd = eventfd(0, EFD_NONBLOCK);
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN | EPOLLET;
    ev.data.u64 = 1;
    int add = epoll_ctl(ep, EPOLL_CTL_ADD, efd, &ev);
    uint64_t one = 1;
    ssize_t w = write(efd, &one, 8);
    (void)w;
    struct epoll_event out[2];
    int a = epoll_wait(ep, out, 2, 0);
    int in_a = a > 0 && (out[0].events & EPOLLIN) != 0;
    int b = epoll_wait(ep, out, 2, 0);
    uint64_t r = 0;
    ssize_t rd = read(efd, &r, 8);
    (void)rd;
    w = write(efd, &one, 8);
    (void)w;
    int c = epoll_wait(ep, out, 2, 0);
    printf("et add=%d first=%d in=%d second=%d refill=%d\n", add, a, in_a, b, c);

    // A partial read keeps the level ready but is not a new edge; draining and refilling is.
    int p[2];
    (void)pipe2(p, O_NONBLOCK);
    ev.events = EPOLLIN | EPOLLET;
    ev.data.u64 = 2;
    int padd = epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev);
    w = write(p[1], "ab", 2);
    (void)w;
    int d = epoll_wait(ep, out, 2, 0);
    char ch = 0;
    rd = read(p[0], &ch, 1);
    (void)rd;
    int e = epoll_wait(ep, out, 2, 0);
    rd = read(p[0], &ch, 1);
    (void)rd;
    w = write(p[1], "z", 1);
    (void)w;
    int f = epoll_wait(ep, out, 2, 0);
    printf("et pipe add=%d first=%d partial=%d refill=%d\n", padd, d, e, f);

    // The hangup is an edge, reported once and not repeated by draining the pipe.
    close(p[1]);
    int g = epoll_wait(ep, out, 2, 0);
    int hup = g > 0 && (out[0].events & EPOLLHUP) != 0;
    int h = epoll_wait(ep, out, 2, 0);
    rd = read(p[0], &ch, 1);
    (void)rd;
    int i2 = epoll_wait(ep, out, 2, 0);
    printf("et hup=%d quiet=%d drained=%d\n", hup, h, i2);

    // EPOLLONESHOT: one report, quiet afterwards, re-armed by EPOLL_CTL_MOD and reporting a
    // still-ready source immediately.
    int efd2 = eventfd(0, EFD_NONBLOCK);
    ev.events = EPOLLIN | EPOLLONESHOT;
    ev.data.u64 = 3;
    int oadd = epoll_ctl(ep, EPOLL_CTL_ADD, efd2, &ev);
    w = write(efd2, &one, 8);
    (void)w;
    int o1 = epoll_wait(ep, out, 2, 0);
    int o2 = epoll_wait(ep, out, 2, 0);
    int mod = epoll_ctl(ep, EPOLL_CTL_MOD, efd2, &ev);
    int o3 = epoll_wait(ep, out, 2, 0);
    rd = read(efd2, &r, 8);
    (void)rd;
    w = write(efd2, &one, 8);
    (void)w;
    int o4 = epoll_wait(ep, out, 2, 0);
    printf("oneshot add=%d first=%d second=%d mod=%d rearm=%d disarmed=%d\n",
           oadd, o1, o2, mod, o3, o4);

    // EPOLLEXCLUSIVE is ADD-only and cannot be combined with the edge/one-shot modes.
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN | EPOLLEXCLUSIVE | EPOLLONESHOT;
    errno = 0;
    int ex = epoll_ctl(ep, EPOLL_CTL_ADD, efd2, &ev);
    int ex_errno = errno;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN | EPOLLEXCLUSIVE;
    errno = 0;
    int exmod = epoll_ctl(ep, EPOLL_CTL_MOD, efd2, &ev);
    int exmod_errno = errno;
    printf("exclusive oneshot=%d einval=%d mod=%d einval=%d\n",
           ex < 0, ex_errno == EINVAL, exmod < 0, exmod_errno == EINVAL);
    return 0;
}
"##;

const PROC_FD: &str = r##"#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/signalfd.h>
#include <sys/stat.h>
#include <unistd.h>

static int has_entry(DIR *d, const char *want) {
    if (!d) return 0;
    rewinddir(d);
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, want)) return 1;
    }
    return 0;
}

static int entry_type(DIR *d, const char *want) {
    if (!d) return -1;
    rewinddir(d);
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, want)) return e->d_type;
    }
    return -1;
}

int main(void) {
    setbuf(stdout, NULL);

    char path[] = "/tmp/rox-fd-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { printf("fd mkstemp=0\n"); return 2; }
    (void)unlink(path);
    ssize_t w = write(fd, "hello", 5);
    (void)w;
    char num[16];
    snprintf(num, sizeof num, "%d", fd);
    char linkpath[64];
    snprintf(linkpath, sizeof linkpath, "/proc/self/fd/%s", num);
    char link[512];
    ssize_t n = readlink(linkpath, link, sizeof link - 1);
    if (n > 0) link[n] = 0;
    int absolute = n > 0 && link[0] == '/';
    int named = n > 0 && strstr(link, "rox-fd-") != NULL;
    printf("fd readlink=%d absolute=%d named=%d\n", n > 0, absolute, named);

    struct stat st;
    memset(&st, 0, sizeof st);
    int ls = lstat(linkpath, &st);
    printf("fd lstat=%d lnk=%d size64=%d\n", ls == 0, S_ISLNK(st.st_mode),
           ls == 0 && st.st_size == 64);

    int f2 = open(linkpath, O_RDONLY);
    char buf[8];
    memset(buf, 0, sizeof buf);
    ssize_t got = f2 >= 0 ? read(f2, buf, 5) : -1;
    printf("fd reopen=%d data=%d\n", f2 >= 0, got == 5 && memcmp(buf, "hello", 5) == 0);
    if (f2 >= 0) close(f2);

    DIR *d = opendir("/proc/self/fd");
    int has_fd = has_entry(d, num);
    int fd_type = entry_type(d, num);
    int dots = has_entry(d, ".") && has_entry(d, "..");
    char dirnum[16] = {0};
    if (d) snprintf(dirnum, sizeof dirnum, "%d", dirfd(d));
    int lists_dirfd = has_entry(d, dirnum);
    int dfd = d ? dirfd(d) : -1;
    char dl[512];
    ssize_t dn = dfd >= 0 ? readlinkat(dfd, num, dl, sizeof dl - 1) : -1;
    int f3 = dfd >= 0 ? openat(dfd, num, O_RDONLY) : -1;
    char rb[8];
    memset(rb, 0, sizeof rb);
    ssize_t rg = f3 >= 0 ? read(f3, rb, 5) : -1;
    printf("fd dir=%d has_fd=%d link_type=%d dots=%d lists_dirfd=%d readlinkat=%d openat=%d data=%d\n",
           d != NULL, has_fd, fd_type == DT_LNK, dots, lists_dirfd, dn > 0, f3 >= 0,
           rg == 5 && memcmp(rb, "hello", 5) == 0);
    if (f3 >= 0) close(f3);
    if (d) closedir(d);

    // fdinfo reports the live position and the basics.
    (void)lseek(fd, 2, SEEK_SET);
    char info[64];
    snprintf(info, sizeof info, "/proc/self/fdinfo/%s", num);
    FILE *fp = fopen(info, "r");
    char text[512];
    memset(text, 0, sizeof text);
    size_t tn = fp ? fread(text, 1, sizeof text - 1, fp) : 0;
    if (fp) fclose(fp);
    int pos_ok = 0, flags_ok = 0, ino_ok = 0;
    for (char *line = strtok(text, "\n"); line; line = strtok(NULL, "\n")) {
        if (!strncmp(line, "pos:\t", 5)) pos_ok = atoi(line + 5) == 2;
        if (!strncmp(line, "flags:\t", 7)) flags_ok = 1;
        if (!strncmp(line, "ino:\t", 5)) ino_ok = 1;
    }
    printf("fdinfo open=%d pos=%d flags=%d ino=%d\n", tn > 0, pos_ok, flags_ok, ino_ok);

    DIR *di = opendir("/proc/self/fdinfo");
    int info_has = has_entry(di, num);
    int info_type = entry_type(di, num);
    int info_dirfd = 0;
    char infonum[16] = {0};
    if (di) snprintf(infonum, sizeof infonum, "%d", dirfd(di));
    info_dirfd = has_entry(di, infonum);
    printf("fdinfo dir=%d has_fd=%d reg_type=%d lists_dirfd=%d\n",
           di != NULL, info_has, info_type == DT_REG, info_dirfd);
    if (di) closedir(di);

    // Virtual descriptors report the kernel's anon_inode names.
    int ep = epoll_create1(0);
    char eplink[64];
    snprintf(eplink, sizeof eplink, "/proc/self/fd/%d", ep);
    n = readlink(eplink, link, sizeof link - 1);
    if (n > 0) link[n] = 0;
    int epoll_named = n > 0 && !strcmp(link, "anon_inode:[eventpoll]");
    sigset_t smask;
    sigemptyset(&smask);
    sigaddset(&smask, SIGUSR1);
    int sfd = signalfd(-1, &smask, SFD_NONBLOCK | SFD_CLOEXEC);
    char slink[64];
    snprintf(slink, sizeof slink, "/proc/self/fd/%d", sfd);
    n = readlink(slink, link, sizeof link - 1);
    if (n > 0) link[n] = 0;
    int signalfd_named = n > 0 && !strcmp(link, "anon_inode:[signalfd]");
    printf("fd anon epoll=%d signalfd=%d\n", epoll_named, signalfd_named);

    int pp[2];
    (void)pipe(pp);
    char plink[64];
    snprintf(plink, sizeof plink, "/proc/self/fd/%d", pp[0]);
    n = readlink(plink, link, sizeof link - 1);
    if (n > 0) link[n] = 0;
    printf("fd pipe=%d\n", n > 5 && !strncmp(link, "pipe:", 5));

    char epinfo[64];
    snprintf(epinfo, sizeof epinfo, "/proc/self/fdinfo/%d", ep);
    fp = fopen(epinfo, "r");
    memset(text, 0, sizeof text);
    tn = fp ? fread(text, 1, sizeof text - 1, fp) : 0;
    if (fp) fclose(fp);
    printf("fdinfo anon open=%d pos=%d\n", tn > 0, strstr(text, "pos:") != NULL);

    close(pp[0]);
    close(pp[1]);
    close(sfd);
    close(ep);
    close(fd);
    return 0;
}
"##;

const PIDFD: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    long pfd = syscall(SYS_pidfd_open, getpid(), 0);
    int opened = pfd >= 0;
    printf("pidfd open=%d\n", opened);
    struct stat st;
    memset(&st, 0, sizeof st);
    int fs = opened ? fstat((int)pfd, &st) : -1;
    printf("pidfd fstat=%d perm600=%d\n", fs == 0, fs == 0 && (st.st_mode & 0600) == 0600);

    struct pollfd pf;
    pf.fd = (int)pfd; pf.events = POLLIN; pf.revents = 0;
    int pr = poll(&pf, 1, 0);
    printf("pidfd poll=%d revents=%d\n", pr, pf.revents);

    errno = 0;
    char scratch[8];
    ssize_t rd = opened ? read((int)pfd, scratch, sizeof scratch) : -1;
    int rd_errno = errno;
    printf("pidfd read=%d einval=%d\n", rd < 0, rd_errno == EINVAL);

    errno = 0;
    long s0 = syscall(SYS_pidfd_send_signal, pfd, 0, NULL, 0);
    int s0_errno = errno;
    printf("pidfd signal0=%d errno=%d\n", s0 == 0, s0_errno);

    // A blocked signal sent through the pidfd stays pending and cannot kill the guest.
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGUSR1);
    (void)sigprocmask(SIG_BLOCK, &mask, NULL);
    errno = 0;
    long s1 = syscall(SYS_pidfd_send_signal, pfd, SIGUSR1, NULL, 0);
    int s1_errno = errno;
    printf("pidfd signal1=%d errno=%d\n", s1 == 0, s1_errno);

    errno = 0;
    long badflag = syscall(SYS_pidfd_send_signal, pfd, 0, NULL, 0x100);
    int badflag_errno = errno;
    errno = 0;
    long badsig = syscall(SYS_pidfd_send_signal, pfd, 65, NULL, 0);
    int badsig_errno = errno;
    // A non-NULL siginfo is rejected alongside the zero-signal existence check.
    siginfo_t si;
    memset(&si, 0, sizeof si);
    si.si_signo = SIGUSR1;
    si.si_code = SI_ASYNCIO;
    errno = 0;
    long sbadinfo = syscall(SYS_pidfd_send_signal, pfd, 0, &si, 0);
    int sbadinfo_errno = errno;
    printf("pidfd badflag=%d einval=%d badsig=%d einval=%d badinfo=%d einval=%d\n",
           badflag < 0, badflag_errno == EINVAL, badsig < 0, badsig_errno == EINVAL,
           sbadinfo < 0, sbadinfo_errno == EINVAL);

    // pidfd_getfd duplicates one of our descriptors with FD_CLOEXEC and a shared offset.
    char tf[] = "/tmp/rox-pidfd-XXXXXX";
    int f = mkstemp(tf);
    (void)unlink(tf);
    if (f < 0) return 2;
    ssize_t w = write(f, "hello", 5);
    (void)w;
    (void)lseek(f, 0, SEEK_SET);
    errno = 0;
    long gfd = opened ? syscall(SYS_pidfd_getfd, pfd, f, 0) : -1;
    int gfd_errno = errno;
    char a[8], b[8];
    memset(a, 0, sizeof a);
    memset(b, 0, sizeof b);
    ssize_t ra = gfd >= 0 ? read((int)gfd, a, 3) : -1;
    ssize_t rbl = read(f, b, 2);
    int cloexec = gfd >= 0 && (fcntl((int)gfd, F_GETFD) & FD_CLOEXEC) != 0;
    printf("pidfd getfd=%d errno=%d cloexec=%d shared=%d\n",
           gfd >= 0, gfd_errno, cloexec,
           ra == 3 && rbl == 2 && memcmp(a, "hel", 3) == 0 && memcmp(b, "lo", 2) == 0);
    if (gfd >= 0) close((int)gfd);

    errno = 0;
    long gbad = syscall(SYS_pidfd_getfd, pfd, 999, 0);
    int gbad_errno = errno;
    errno = 0;
    long gflag = syscall(SYS_pidfd_getfd, pfd, f, 1);
    int gflag_errno = errno;
    printf("pidfd getfd badfd=%d ebadf=%d badflag=%d einval=%d\n",
           gbad < 0, gbad_errno == EBADF, gflag < 0, gflag_errno == EINVAL);

    errno = 0;
    long badopen = syscall(SYS_pidfd_open, getpid(), 1);
    int badopen_errno = errno;
    errno = 0;
    long negopen = syscall(SYS_pidfd_open, -1, 0);
    int negopen_errno = errno;
    errno = 0;
    long nosuch = syscall(SYS_pidfd_open, 0x7fffffff, 0);
    int nosuch_errno = errno;
    printf("pidfd openflag=%d einval=%d neg=%d einval=%d nosuch=%d esrch=%d\n",
           badopen < 0, badopen_errno == EINVAL, negopen < 0, negopen_errno == EINVAL,
           nosuch < 0, nosuch_errno == ESRCH);

    // A pidfd is a pollable epoll source, and /proc/self/fd names it like the kernel does.
    int ep = epoll_create1(0);
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN;
    int eadd = epoll_ctl(ep, EPOLL_CTL_ADD, (int)pfd, &ev);
    struct epoll_event out[2];
    int ewait = epoll_wait(ep, out, 2, 0);
    char link[64];
    snprintf(link, sizeof link, "/proc/self/fd/%ld", pfd);
    char target[128];
    ssize_t n = readlink(link, target, sizeof target - 1);
    if (n > 0) target[n] = 0;
    printf("pidfd epoll add=%d wait=%d link=%d\n", eadd, ewait,
           n > 0 && !strcmp(target, "anon_inode:[pidfd]"));

    // A non-pidfd descriptor is EBADF for both pidfd operations.
    int efd = eventfd(0, EFD_NONBLOCK);
    errno = 0;
    long esig = syscall(SYS_pidfd_send_signal, efd, 0, NULL, 0);
    int esig_errno = errno;
    errno = 0;
    long eget = syscall(SYS_pidfd_getfd, efd, 1, 0);
    int eget_errno = errno;
    printf("pidfd wrongfd signal=%d ebadf=%d getfd=%d ebadf=%d\n",
           esig < 0, esig_errno == EBADF, eget < 0, eget_errno == EBADF);

    close(efd);
    close(ep);
    close(f);
    if (opened) close((int)pfd);
    return 0;
}
"##;

#[test]
fn inotify_watch_add_rm_and_epoll_edges_match_qemu() {
    compare("inotify", INOTIFY);
}

#[test]
fn epoll_edge_triggered_and_one_shot_match_qemu() {
    compare("epoll-et", EPOLL_ET_ONESHOT);
}

#[test]
fn proc_self_fd_links_and_fdinfo_match_qemu() {
    compare("proc-fd", PROC_FD);
}

#[test]
fn pidfd_open_signal_and_getfd_match_qemu() {
    compare("pidfd", PIDFD);
}
