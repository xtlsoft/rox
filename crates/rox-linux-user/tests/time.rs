//! Guest time and timer guests, compared against qemu-aarch64.
//!
//! Every guest prints only logically identical values (booleans, deltas and errno classes),
//! never raw clock readings, so the same stdout must come out of qemu's real-time sleeps and
//! rox's deterministic scheduler clock. The wall-clock bounds at the bottom prove that rox
//! fast-forwards a dead interval instead of sleeping through it.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use rox_linux_user::{RunOptions, run_static_with};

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
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping time guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping time guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping time guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-time-{label}-{}", std::process::id()));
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
        .args(["-static", "-O2", "-Wall", "-Wno-unused-result"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn status_code(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    match status.code() {
        Some(code) => code,
        None => 128 + status.signal().unwrap_or(0),
    }
}

fn qemu(image: &Path) -> (Vec<u8>, i32) {
    let output = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .arg(image)
        .output()
        .expect("run qemu-aarch64");
    (output.stdout, status_code(&output.status))
}

fn rox(image: &Path, args: &[&str], sysroot: &Path) -> (Vec<u8>, i32, Duration) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: 50_000_000,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        sysroot: Some(sysroot.to_path_buf()),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let mut argv = vec![image.to_string_lossy().into_owned()];
    argv.extend(args.iter().map(|arg| (*arg).to_string()));
    let path = image.to_string_lossy().into_owned();
    let started = Instant::now();
    let status = run_static_with(&path, &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let wall = started.elapsed();
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code, wall)
}

fn compare(label: &str, source: &str) -> PathBuf {
    let Some(()) = toolchain() else {
        return PathBuf::new();
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code, _) = rox(&image, &[], Path::new(SYSROOT));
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

const CLOCK_GUEST: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <time.h>

static long long ns(const struct timespec *t) { return t->tv_sec * 1000000000LL + t->tv_nsec; }

int main(void) {
    setbuf(stdout, NULL);
    struct timespec a, b, req, rem, res;

    clock_gettime(CLOCK_MONOTONIC, &a);
    req.tv_sec = 0; req.tv_nsec = 200000000;
    rem.tv_sec = 0; rem.tv_nsec = 0;
    int r = nanosleep(&req, &rem);
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("nano r=%d ge=%d rem_zero=%d\n", r, ns(&b) - ns(&a) >= 200000000, ns(&rem) == 0);

    req.tv_sec = 0; req.tv_nsec = 100000000;
    rem.tv_sec = 0; rem.tv_nsec = 0;
    clock_gettime(CLOCK_MONOTONIC, &a);
    r = clock_nanosleep(CLOCK_MONOTONIC, 0, &req, &rem);
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("cn_rel r=%d ge=%d rem_zero=%d\n", r, ns(&b) - ns(&a) >= 100000000, ns(&rem) == 0);

    clock_gettime(CLOCK_MONOTONIC, &a);
    struct timespec target = a;
    target.tv_nsec += 150000000;
    if (target.tv_nsec >= 1000000000) { target.tv_nsec -= 1000000000; target.tv_sec++; }
    r = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target, NULL);
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("cn_abs r=%d reached=%d\n", r, ns(&b) >= ns(&target));

    req.tv_sec = 0; req.tv_nsec = 50000000;
    clock_gettime(CLOCK_BOOTTIME, &a);
    r = clock_nanosleep(CLOCK_BOOTTIME, 0, &req, NULL);
    clock_gettime(CLOCK_BOOTTIME, &b);
    printf("cn_boot r=%d ge=%d\n", r, ns(&b) - ns(&a) >= 50000000);

    clock_gettime(CLOCK_MONOTONIC, &target);
    target.tv_sec -= 1;
    printf("cn_past r=%d\n", clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target, NULL));

    r = clock_getres(CLOCK_MONOTONIC, &res);
    printf("res r=%d sec=%lld nsec_ok=%d\n", r, (long long)res.tv_sec,
           res.tv_nsec > 0 && res.tv_nsec <= 1000000000);

    clock_gettime(CLOCK_REALTIME, &res);
    errno = 0;
    r = clock_settime(CLOCK_REALTIME, &res);
    printf("settime r=%d eperm=%d\n", r, errno == EPERM);
    return 0;
}
"##;

const INTERRUPT_GUEST: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

static volatile sig_atomic_t got;
static volatile int code;

static void handler(int signo, siginfo_t *info, void *context) {
    got = signo;
    code = info->si_code;
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGALRM, &sa, NULL);

    struct itimerval it;
    memset(&it, 0, sizeof it);
    it.it_value.tv_usec = 50000;
    setitimer(ITIMER_REAL, &it, NULL);

    struct timespec t0, t1, req = {5, 0}, rem = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    errno = 0;
    int r = nanosleep(&req, &rem);
    int err = errno;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    long long elapsed = (t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec);
    long long left = rem.tv_sec * 1000000000LL + rem.tv_nsec;
    printf("intr r=%d eintr=%d rem_pos=%d rem_lt=%d got=%d kernel=%d elapsed_ge=%d\n",
           r, err == EINTR, left > 0, left < 5000000000LL, got == SIGALRM,
           code == SI_KERNEL, elapsed >= 50000000);

    struct itimerspec cur;
    memset(&cur, 0, sizeof cur);
    printf("getitimer_zero=%d\n", getitimer(ITIMER_REAL, (struct itimerval *)&cur) == 0 &&
           cur.it_value.tv_sec == 0 && cur.it_value.tv_nsec == 0);
    return 0;
}
"##;

const POSIX_TIMER_GUEST: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t hits;
static volatile int seen_code, seen_signo, seen_value;

static void handler(int signo, siginfo_t *info, void *context) {
    hits++;
    seen_signo = signo;
    seen_code = info->si_code;
    seen_value = info->si_value.sival_int;
}

static void sleep_ms(long ms) {
    struct timespec t = { ms / 1000, (ms % 1000) * 1000000L };
    while (nanosleep(&t, &t) == -1 && errno == EINTR) {
    }
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGUSR1, &sa, NULL);

    struct sigevent sev;
    memset(&sev, 0, sizeof sev);
    sev.sigev_notify = SIGEV_SIGNAL;
    sev.sigev_signo = SIGUSR1;
    sev.sigev_value.sival_int = 0x1234;
    timer_t timer;
    int r = timer_create(CLOCK_MONOTONIC, &sev, &timer);
    printf("create=%d\n", r);

    struct itimerspec its;
    memset(&its, 0, sizeof its);
    its.it_value.tv_nsec = 80000000;
    printf("settime=%d\n", timer_settime(timer, 0, &its, NULL));
    for (int i = 0; i < 100 && hits == 0; i++) sleep_ms(20);
    printf("hits=%d signo=%d timer_code=%d value=%x\n", (int)hits, seen_signo,
           seen_code == SI_TIMER, seen_value);

    struct itimerspec cur;
    memset(&cur, 0, sizeof cur);
    r = timer_gettime(timer, &cur);
    printf("gettime=%d rem_zero=%d\n", r,
           cur.it_value.tv_sec == 0 && cur.it_value.tv_nsec == 0);
    printf("overrun=%d\n", timer_getoverrun(timer));
    printf("delete=%d\n", timer_delete(timer));
    errno = 0;
    printf("delete_again=%d einval=%d\n", timer_delete(timer), errno == EINVAL);

    memset(&sev, 0, sizeof sev);
    sev.sigev_notify = SIGEV_NONE;
    timer_t quiet;
    printf("none_create=%d\n", timer_create(CLOCK_MONOTONIC, &sev, &quiet));
    memset(&its, 0, sizeof its);
    its.it_value.tv_nsec = 50000000;
    printf("none_set=%d\n", timer_settime(quiet, 0, &its, NULL));
    sleep_ms(120);
    memset(&cur, 0, sizeof cur);
    timer_gettime(quiet, &cur);
    printf("none_rem_zero=%d hits_after_none=%d\n",
           cur.it_value.tv_sec == 0 && cur.it_value.tv_nsec == 0, (int)hits);
    printf("none_delete=%d\n", timer_delete(quiet));
    return 0;
}
"##;

#[test]
fn nanosleep_and_clock_nanosleep_match_qemu() {
    let image = compare("clock", CLOCK_GUEST);
    if image.as_os_str().is_empty() {
        return;
    }
    // The guest sleeps for 500 ms in total. By default those sleeps take real time, like the
    // kernel and qemu (compare() above already checked the output in that mode).
    let (_, code, wall) = rox(&image, &[], Path::new(SYSROOT));
    assert_eq!(code, 0);
    assert!(
        wall >= Duration::from_millis(450),
        "rox took {wall:?} for 500 ms of guest sleeps; the sleeps were cut short"
    );
    // With the opt-in fast clock rox reaches the same readings by fast-forwarding instead: a
    // wall-clock bound well under the guest's own total proves the deterministic path.
    rox_linux_user::clock::set_fast_forward(Some(true));
    let (_, code, wall) = rox(&image, &[], Path::new(SYSROOT));
    rox_linux_user::clock::set_fast_forward(None);
    assert_eq!(code, 0);
    assert!(
        wall < Duration::from_millis(400),
        "rox took {wall:?} for 500 ms of guest sleeps; the scheduler did not fast-forward"
    );
}

#[test]
fn nanosleep_interrupted_by_a_timer_matches_qemu() {
    let image = compare("interrupt", INTERRUPT_GUEST);
    if image.as_os_str().is_empty() {
        return;
    }
    let (_, code, wall) = rox(&image, &[], Path::new(SYSROOT));
    assert_eq!(code, 0);
    assert!(
        wall < Duration::from_secs(2),
        "rox took {wall:?} to interrupt a 5 s sleep at 50 ms"
    );
}

#[test]
fn posix_timer_expiration_matches_qemu() {
    compare("posixtimer", POSIX_TIMER_GUEST);
}

#[test]
fn busybox_sleep_is_fast_forwarded_within_a_wall_clock_bound() {
    // The guest is busybox's usleep applet: it takes the same nanosleep path as the sleep
    // applet. The sleep applet's duration parser currently reaches an FRECPE that T0's decoder
    // does not implement yet (unrelated to time support), so usleep is the stable probe.
    let Some(()) = toolchain() else {
        return;
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/rootfs");
    let busybox = root.join("bin/busybox");
    if !busybox.is_file() {
        eprintln!(
            "skipping busybox sleep: {} is missing; run cargo xtask rootfs",
            busybox.display()
        );
        return;
    }
    let busybox = std::fs::canonicalize(&busybox).unwrap();
    let expected = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(&root)
        .arg(&busybox)
        .args(["usleep", "1000000"])
        .output()
        .expect("run qemu-aarch64");
    assert!(
        expected.status.success(),
        "qemu busybox sleep failed: {}",
        String::from_utf8_lossy(&expected.stderr)
    );
    let (out, code, wall) = rox(&busybox, &["usleep", "1000000"], &root);
    assert_eq!(code, status_code(&expected.status));
    assert_eq!(out, expected.stdout);
    // A real one-second sleep cannot finish this fast; the scheduler clock jump must.
    assert!(
        wall < Duration::from_millis(700),
        "busybox usleep 1000000 took {wall:?}; expected a deterministic fast-forward"
    );
}
