//! Process and descriptor semantics that real programs depend on, checked on every engine.
//!
//! Each guest is a small static aarch64 program built with the cross compiler; it prints one
//! `name=value` line per check, and the expected text is what Linux (and qemu-aarch64) prints.
//! A missing cross compiler skips the tests.

use std::path::{Path, PathBuf};
use std::process::Command;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have_cc() -> bool {
    Command::new(CROSS_CC)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-procsem-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let out = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static", "-Wno-unused-result"])
        .output()
        .expect("run cross compiler");
    assert!(
        out.status.success(),
        "cross compile {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    exe
}

fn run(exe: &Path, engine: &str, args: &[&str]) -> (i32, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rox"));
    for name in ["ROX_T2", "ROX_JIT", "ROX_ENGINE", "ROX_SYSROOT"] {
        cmd.env_remove(name);
    }
    let out = cmd
        .args(["--engine", engine])
        .arg(exe)
        .args(args)
        .output()
        .expect("spawn rox");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn check_all_engines(label: &str, source: &str, expected: &str) {
    check_all_engines_with(label, source, &[], expected);
}

fn check_all_engines_with(label: &str, source: &str, args: &[&str], expected: &str) {
    if !have_cc() {
        eprintln!("skipping {label}: {CROSS_CC} missing");
        return;
    }
    let dir = scratch(label);
    let exe = compile(&dir, label, source);
    for engine in ["interp", "t1", "t2"] {
        let (code, stdout, stderr) = run(&exe, engine, args);
        assert_eq!(
            (code, stdout.as_str()),
            (0, expected),
            "{label} on {engine}: stderr:\n{stderr}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// New descriptors take the lowest free number, including 0-2 (tar's `-z` child closes stdin
/// and requires `dup(pipe)` to return 0; daemons reopen /dev/null onto 0).
const LOWEST_FD: &str = r#"
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/socket.h>
int main(void) {
    int p[2];
    if (pipe(p)) return 1;
    close(0);
    printf("dup=%d\n", dup(p[0]));
    close(0);
    printf("open=%d\n", open("/dev/null", O_RDONLY));
    close(0);
    int q[2];
    pipe(q);
    printf("pipe=%d\n", q[0]);
    close(0);
    printf("socket=%d\n", socket(AF_UNIX, SOCK_STREAM, 0));
    close(0);
    printf("fcntl_dupfd0=%d\n", fcntl(p[1], F_DUPFD, 0));
    fflush(stdout);
    return 0;
}
"#;

#[test]
fn new_descriptors_take_the_lowest_free_number() {
    check_all_engines(
        "lowest_fd",
        LOWEST_FD,
        "dup=0\nopen=0\npipe=0\nsocket=0\nfcntl_dupfd0=0\n",
    );
}

/// Syscall 58 on arm64 is vhangup (EPERM without CAP_SYS_TTY_CONFIG), not a vfork alias.
const VHANGUP: &str = r#"
#include <errno.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/wait.h>
int main(void) {
    pid_t me = getpid();
    long r = syscall(58);
    int e = errno;
    if (getpid() != me) _exit(0);   /* a forked child must not print */
    printf("vhangup=%ld errno_eperm=%d\n", r, e == EPERM);
    printf("children=%d\n", waitpid(-1, 0, WNOHANG) == -1 && errno == ECHILD ? 0 : 1);
    return 0;
}
"#;

#[test]
fn syscall_58_is_vhangup_not_vfork() {
    check_all_engines("vhangup", VHANGUP, "vhangup=-1 errno_eperm=1\nchildren=0\n");
}

/// /dev/fd/N names the guest's descriptor N, for reading and writing (bash `<(...)` and
/// `>(...)` process substitution).
const DEV_FD: &str = r#"
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
int main(void) {
    int p[2];
    char path[64], buf[16] = {0};
    if (pipe(p)) return 1;
    /* Push the pair well away from the host descriptor numbers rox itself uses. */
    int r = dup2(p[0], 60), w = dup2(p[1], 63);
    close(p[0]); close(p[1]);
    snprintf(path, sizeof path, "/dev/fd/%d", w);
    int wf = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    printf("open_w=%d\n", wf >= 0);
    write(wf, "hey", 3);
    close(wf); close(w);
    snprintf(path, sizeof path, "/dev/fd/%d", r);
    int rf = open(path, O_RDONLY);
    printf("open_r=%d\n", rf >= 0);
    printf("read=%zd %s\n", read(rf, buf, sizeof buf - 1), buf);
    printf("missing=%d\n", open("/dev/fd/250", O_RDONLY));
    return 0;
}
"#;

#[test]
fn dev_fd_names_guest_descriptors() {
    check_all_engines(
        "dev_fd",
        DEV_FD,
        "open_w=1\nopen_r=1\nread=3 hey\nmissing=-1\n",
    );
}

/// GNU make's jobserver waits in pselect with SIGCHLD unblocked only for the wait; a child's
/// exit must end every poll-family wait, sigsuspend and pause with EINTR after the handler,
/// with or without SA_RESTART (Linux never restarts these).
const SIGCHLD_ENDS_WAITS: &str = r#"#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/select.h>
#include <sys/wait.h>
#include <unistd.h>
static volatile int got;
static void h(int s) { got = s; }
static void child(void) { if (fork() == 0) { usleep(100000); _exit(0); } }
int main(int argc, char **argv) { (void)argv;
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = h; if (argc > 1) sa.sa_flags = SA_RESTART;
    sigaction(SIGCHLD, &sa, 0);
    sigset_t blk, empty; sigemptyset(&blk); sigaddset(&blk, SIGCHLD); sigemptyset(&empty);
    sigprocmask(SIG_BLOCK, &blk, 0);
    int p[2]; pipe(p);
    int r, e;
    /* pselect with SIGCHLD unblocked only during the wait (GNU make's jobserver pattern) */
    got = 0; child();
    fd_set rf; FD_ZERO(&rf); FD_SET(p[0], &rf);
    r = pselect(p[0] + 1, &rf, 0, 0, 0, &empty); e = errno;
    printf("pselect r=%d eintr=%d got=%d\n", r, e == EINTR, got); wait(0);
    got = 0; child();
    struct pollfd pf = { p[0], POLLIN, 0 };
    r = ppoll(&pf, 1, 0, &empty); e = errno;
    printf("ppoll r=%d eintr=%d got=%d\n", r, e == EINTR, got); wait(0);
    got = 0; child();
    r = ppoll(0, 0, 0, &empty); e = errno;
    printf("ppoll0 r=%d eintr=%d got=%d\n", r, e == EINTR, got); wait(0);
    got = 0; child();
    int ep = epoll_create1(0); struct epoll_event ev = { EPOLLIN, { 0 } };
    epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev);
    r = epoll_pwait(ep, &ev, 1, -1, &empty); e = errno;
    printf("epoll_pwait r=%d eintr=%d got=%d\n", r, e == EINTR, got); wait(0);
    got = 0; child();
    r = sigsuspend(&empty); e = errno;
    printf("sigsuspend r=%d eintr=%d got=%d\n", r, e == EINTR, got); wait(0);
    sigprocmask(SIG_UNBLOCK, &blk, 0);
    got = 0; child();
    r = pause(); e = errno;
    printf("pause r=%d eintr=%d got=%d\n", r, e == EINTR, got); wait(0);
    return 0;
}
"#;

const SIGCHLD_EXPECTED: &str = "pselect r=-1 eintr=1 got=17\nppoll r=-1 eintr=1 got=17\n\
ppoll0 r=-1 eintr=1 got=17\nepoll_pwait r=-1 eintr=1 got=17\nsigsuspend r=-1 eintr=1 got=17\n\
pause r=-1 eintr=1 got=17\n";

#[test]
fn child_exit_interrupts_poll_family_waits() {
    check_all_engines("sigchld_waits", SIGCHLD_ENDS_WAITS, SIGCHLD_EXPECTED);
}

#[test]
fn child_exit_interrupts_poll_family_waits_with_sa_restart() {
    check_all_engines_with(
        "sigchld_waits_restart",
        SIGCHLD_ENDS_WAITS,
        &["restart"],
        SIGCHLD_EXPECTED,
    );
}

/// A forked process waiting in sigsuspend or pause, with no children and no deadline, is idle
/// rather than deadlocked: its parent's kill(2) wakes it.
const SIGNAL_FROM_PARENT: &str = r#"#include <signal.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>
static volatile int got;
static void h(int s){ got = s; }
int main(void) {
    signal(SIGUSR1, h);
    sigset_t block, old; sigemptyset(&block); sigaddset(&block, SIGUSR1);
    sigprocmask(SIG_BLOCK, &block, &old);
    pid_t c = fork();
    if (c == 0) {
        sigset_t empty; sigemptyset(&empty);
        while (!got) sigsuspend(&empty);
        printf("child got=%d\n", got); fflush(stdout);
        _exit(7);
    }
    usleep(200000);
    kill(c, SIGUSR1);
    int st; waitpid(c, &st, 0);
    printf("parent status=%d\n", WEXITSTATUS(st));
    /* pause() in a grandchild woken by its parent's kill */
    c = fork();
    if (c == 0) { sigprocmask(SIG_SETMASK, &old, 0); pause(); printf("pause got=%d\n", got); fflush(stdout); _exit(3); }
    usleep(200000); kill(c, SIGUSR1); waitpid(c, &st, 0);
    printf("pause status=%d\n", WEXITSTATUS(st));
    return 0;
}
"#;

#[test]
fn a_signal_from_another_process_wakes_sigsuspend_and_pause() {
    check_all_engines(
        "signal_from_parent",
        SIGNAL_FROM_PARENT,
        "child got=10\nparent status=7\npause got=10\nparent status=7\npause status=3\n",
    );
}

/// Stores through a writable MAP_SHARED file mapping reach the file when the mapping is
/// unmapped, and when the process exits with it still mapped (apk installs every file this
/// way; before the write-back an installed binary was all zeros).
const SHARED_FILE_WRITE: &str = r#"#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
/* usage: mshared PATH unmap|exit|check */
#define LEN 1790384
static int check(const char *path) {
    int fd = open(path, O_RDONLY);
    char buf[16];
    if (pread(fd, buf, 16, 1000000) != 16) return 0;
    for (int i = 0; i < 16; i++)
        if (buf[i] != (char)((1000000 + i) * 7 + 1)) return 0;
    close(fd);
    return 1;
}
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *path = argv[1];
    if (!strcmp(argv[2], "check")) { printf("check ok=%d\n", check(path)); return 0; }
    unlink(path);
    /* apk's extraction: O_EXCL create, fallocate, MAP_SHARED, store, munmap, close */
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_TRUNC | O_CLOEXEC, 0644);
    if (fallocate(fd, 0, 0, LEN)) { perror("fallocate"); return 1; }
    char *p = mmap(0, LEN, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); return 1; }
    for (size_t i = 0; i < LEN; i++) p[i] = (char)(i * 7 + 1);
    if (!strcmp(argv[2], "exit")) return 0;   /* exit_group with the mapping still live */
    munmap(p, LEN);
    close(fd);
    printf("unmap ok=%d\n", check(path));
    return 0;
}
"#;

#[test]
fn shared_file_mapping_stores_reach_the_file() {
    if !have_cc() {
        eprintln!("skipping shared_file_mapping_stores_reach_the_file: {CROSS_CC} missing");
        return;
    }
    let dir = scratch("shared_file");
    let exe = compile(&dir, "shared_file", SHARED_FILE_WRITE);
    let data = dir.join("data.bin");
    let data = data.to_str().unwrap();
    for engine in ["interp", "t1", "t2"] {
        let (code, stdout, stderr) = run(&exe, engine, &[data, "unmap"]);
        assert_eq!(
            (code, stdout.as_str()),
            (0, "unmap ok=1\n"),
            "{engine}: {stderr}"
        );
        let _ = std::fs::remove_file(data);
        let (code, _, stderr) = run(&exe, engine, &[data, "exit"]);
        assert_eq!(code, 0, "{engine}: {stderr}");
        let (_, stdout, _) = run(&exe, engine, &[data, "check"]);
        assert_eq!(stdout, "check ok=1\n", "{engine}: exit without munmap");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Scalar FNMUL (`-(a * b)`, one rounding, NaN sign flipped) was undecoded on every engine;
/// postgres' initdb died with SIGILL on it. Expected values are qemu-aarch64's.
const FNMUL: &str = r#"#include <stdio.h>
#include <string.h>
#include <stdint.h>
static double dn(double a, double b) { double r; __asm__ volatile("fnmul %d0, %d1, %d2" : "=w"(r) : "w"(a), "w"(b)); return r; }
static float sn(float a, float b) { float r; __asm__ volatile("fnmul %s0, %s1, %s2" : "=w"(r) : "w"(a), "w"(b)); return r; }
static uint64_t db(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static uint32_t sb(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
int main(void) {
    volatile double inf = 1.0 / 0.0, z = 0.0, nan = 0.0 / 0.0;
    double d[][2] = { {1.5, 2.0}, {-3.0, 0.25}, {0.0, 5.0}, {-0.0, 5.0}, {1e308, 10.0}, {0.0, 0.0} };
    for (unsigned i = 0; i < sizeof d / sizeof d[0]; i++)
        printf("d %016llx\n", (unsigned long long)db(dn(d[i][0], d[i][1])));
    printf("d %016llx\n", (unsigned long long)db(dn(inf, z)));
    printf("d %016llx\n", (unsigned long long)db(dn(nan, 2.0)));
    printf("s %08x\n", sb(sn(1.5f, 2.0f)));
    printf("s %08x\n", sb(sn(3.0f, -1e-30f)));
    printf("s %08x\n", sb(sn((float)nan, 1.0f)));
    return 0;
}
"#;

#[test]
fn scalar_fnmul_matches_qemu() {
    check_all_engines(
        "fnmul",
        FNMUL,
        "d c008000000000000\nd 3fe8000000000000\nd 8000000000000000\nd 0000000000000000\nd fff0000000000000\nd 8000000000000000\nd fff8000000000000\nd fff8000000000000\ns c0400000\ns 0e736390\ns ffc00000\n",
    );
}

/// Scalar FCMEQ/FCMGE/FCMGT (register) were refused by the interpreter's scalar three-same
/// path (postgres' initdb SIGILL after FNMUL). Expected values are qemu-aarch64's.
const SCALAR_FCM: &str = r#"#include <stdio.h>
#include <stdint.h>
#include <string.h>
#define CMP(name, insn, T, R, fmt) static uint64_t name(T a, T b) { T r; __asm__ volatile(insn : "=w"(r) : "w"(a), "w"(b)); R u; memcpy(&u, &r, sizeof u); return u; }
CMP(gtd, "fcmgt %d0, %d1, %d2", double, uint64_t, )
CMP(ged, "fcmge %d0, %d1, %d2", double, uint64_t, )
CMP(eqd, "fcmeq %d0, %d1, %d2", double, uint64_t, )
CMP(gts, "fcmgt %s0, %s1, %s2", float, uint32_t, )
CMP(ges, "fcmge %s0, %s1, %s2", float, uint32_t, )
CMP(eqs, "fcmeq %s0, %s1, %s2", float, uint32_t, )
int main(void) {
    volatile double nan = 0.0 / 0.0;
    double v[][2] = { {2.0, 1.0}, {1.0, 2.0}, {1.0, 1.0}, {0.0, -0.0}, {0.0, 0.0} };
    v[4][0] = nan;
    for (int i = 0; i < 5; i++)
        printf("%llx %llx %llx %llx %llx %llx\n",
               (unsigned long long)gtd(v[i][0], v[i][1]), (unsigned long long)ged(v[i][0], v[i][1]),
               (unsigned long long)eqd(v[i][0], v[i][1]), (unsigned long long)gts(v[i][0], v[i][1]),
               (unsigned long long)ges(v[i][0], v[i][1]), (unsigned long long)eqs(v[i][0], v[i][1]));
    return 0;
}
"#;

#[test]
fn scalar_fp_register_compares_match_qemu() {
    check_all_engines(
        "scalar_fcm",
        SCALAR_FCM,
        "ffffffffffffffff ffffffffffffffff 0 ffffffff ffffffff 0\n0 0 0 0 0 0\n0 ffffffffffffffff ffffffffffffffff 0 ffffffff ffffffff\n0 ffffffffffffffff ffffffffffffffff 0 ffffffff ffffffff\n0 0 0 0 0 0\n",
    );
}

/// With a sysroot (`-L`), a relative program path is resolved against the guest's working
/// directory: `cd /tmp && ./t` used to fail with ENOENT in a `-L /` chroot.
const RELATIVE_EXEC: &str = r#"
#include <libgen.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
int main(int argc, char **argv) {
    if (argc > 1) { printf("child %s\n", argv[1]); return 0; }
    char self[4096];
    strncpy(self, argv[0], sizeof self - 1);
    if (chdir(dirname(self))) { perror("chdir"); return 1; }
    char *args[] = { "relexec", "ran", 0 };
    execv("./relexec", args);
    perror("execv");
    return 1;
}
"#;

#[test]
fn relative_exec_resolves_against_the_guest_cwd_with_a_sysroot() {
    if !have_cc() || !Path::new("/usr/aarch64-linux-gnu").is_dir() {
        eprintln!("skipping relative_exec: cross toolchain missing");
        return;
    }
    let dir = scratch("relexec");
    let exe = compile(&dir, "relexec", RELATIVE_EXEC);
    for engine in ["interp", "t1", "t2"] {
        let out = Command::new(env!("CARGO_BIN_EXE_rox"))
            .env_remove("ROX_ENGINE")
            .env_remove("ROX_SYSROOT")
            .current_dir("/")
            .args(["--engine", engine, "-L", "/usr/aarch64-linux-gnu"])
            .arg(&exe)
            .output()
            .expect("spawn rox");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "child ran\n",
            "{engine}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A childless process blocked in epoll_wait or poll (a host blocking wait) is interrupted by
/// another process's kill: the forwarded signal must reach the guest queue (postgres'
/// children never saw the postmaster's shutdown SIGTERM, so `pg_ctl stop` timed out).
const KILL_ENDS_BLOCKING_WAIT: &str = r#"#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/wait.h>
#include <unistd.h>
static volatile int got;
static void h(int s) { got = s; }
/* A childless process blocked in epoll_wait/poll is interrupted by another process's kill. */
static int waiter(int kind) {
    pid_t c = fork();
    if (c == 0) {
        struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = h;
        sigaction(SIGTERM, &sa, 0);
        int p[2]; pipe(p);
        int r, e;
        if (kind == 0) {
            int ep = epoll_create1(0); struct epoll_event ev = { EPOLLIN, { 0 } };
            epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev);
            r = epoll_wait(ep, &ev, 1, -1);
        } else {
            struct pollfd pf = { p[0], POLLIN, 0 };
            r = poll(&pf, 1, -1);
        }
        e = errno;
        printf("%s r=%d eintr=%d got=%d\n", kind ? "poll" : "epoll", r, e == EINTR, got);
        fflush(stdout);
        _exit(0);
    }
    usleep(300000);
    kill(c, SIGTERM);
    int st; waitpid(c, &st, 0);
    return WEXITSTATUS(st);
}
int main(void) { return waiter(0) | waiter(1); }
"#;

#[test]
fn a_kill_interrupts_a_blocking_epoll_or_poll_wait() {
    check_all_engines(
        "kill_wait",
        KILL_ENDS_BLOCKING_WAIT,
        "epoll r=-1 eintr=1 got=15\npoll r=-1 eintr=1 got=15\n",
    );
}

/// ADC/ADCS/SBC/SBCS after every flag producer polarity, at both widths. T1 used to refuse
/// them, so bignum code (openssl genrsa) ran in the interpreter at ~1/70 speed. T1 and T2 must
/// match the interpreter (and qemu-aarch64 when it is installed).
const ADC_SBC: &str = r#"#include <stdio.h>
#include <stdint.h>
/* Carry chains through every producer polarity (adds/subs/ands/cmn/restored), into
   adc/adcs/sbc/sbcs at both widths; prints results and NZCV. */
#define T(name, setup, op) \
static void name(uint64_t a, uint64_t b, uint64_t c, uint64_t d) { \
    uint64_t r, f; \
    __asm__ volatile(setup "\n\t" op "\n\tmrs %1, nzcv" : "=&r"(r), "=&r"(f) : "r"(a), "r"(b), "r"(c), "r"(d) : "cc"); \
    printf("%-6s %016llx %08llx\n", #name, (unsigned long long)r, (unsigned long long)(f >> 28)); }
T(adds_adc,  "adds xzr, %2, %3", "adc %0, %4, %5")
T(adds_adcs, "adds xzr, %2, %3", "adcs %0, %4, %5")
T(subs_adcs, "subs xzr, %2, %3", "adcs %0, %4, %5")
T(subs_sbcs, "subs xzr, %2, %3", "sbcs %0, %4, %5")
T(adds_sbcs, "adds xzr, %2, %3", "sbcs %0, %4, %5")
T(ands_adcs, "ands xzr, %2, %3", "adcs %0, %4, %5")
T(ands_sbcs, "ands xzr, %2, %3", "sbcs %0, %4, %5")
T(cmn_sbc,   "cmn %2, %3", "sbc %0, %4, %5")
T(w_adcs,    "adds xzr, %2, %3", "adcs %w0, %w4, %w5")
T(w_sbcs,    "subs xzr, %2, %3", "sbcs %w0, %w4, %w5")
T(zr_adc,    "subs xzr, %2, %3", "adc %0, xzr, xzr")
T(chain,     "adds %0, %2, %3\n\tadcs %0, %4, %5\n\tadcs %0, %0, %5", "sbcs %0, %0, %4")
T(keep,      "subs xzr, %2, %3", "adc %0, %4, %5\n\tcset %0, hi")
int main(void) {
    uint64_t v[] = { 0, 1, 2, 0x7fffffffffffffffull, 0x8000000000000000ull, 0xffffffffffffffffull,
                     0x7fffffff, 0x80000000, 0xffffffff, 0x123456789abcdef0ull };
    int n = sizeof v / sizeof v[0];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j += 3) {
        uint64_t a = v[i], b = v[j], c = v[(i + j) % n], d = v[(i * 7 + j) % n];
        adds_adc(a, b, c, d); adds_adcs(a, b, c, d); subs_adcs(a, b, c, d); subs_sbcs(a, b, c, d);
        adds_sbcs(a, b, c, d); ands_adcs(a, b, c, d); ands_sbcs(a, b, c, d); cmn_sbc(a, b, c, d);
        w_adcs(a, b, c, d); w_sbcs(a, b, c, d); zr_adc(a, b, c, d); chain(a, b, c, d); keep(a, b, c, d);
    }
    return 0;
}
"#;

#[test]
fn adc_sbc_carry_chains_match_the_interpreter() {
    if !have_cc() {
        eprintln!("skipping adc_sbc: {CROSS_CC} missing");
        return;
    }
    let dir = scratch("adc_sbc");
    let exe = compile(&dir, "adc_sbc", ADC_SBC);
    let (code, reference, stderr) = run(&exe, "interp", &[]);
    assert_eq!(code, 0, "interp: {stderr}");
    assert_eq!(reference.lines().count(), 520);
    if let Ok(out) = Command::new("qemu-aarch64").arg(&exe).output() {
        assert_eq!(String::from_utf8_lossy(&out.stdout), reference, "interp vs qemu");
    }
    for engine in ["t1", "t2"] {
        let (code, stdout, stderr) = run(&exe, engine, &[]);
        assert_eq!(code, 0, "{engine}: {stderr}");
        assert!(stdout == reference, "{engine} differs from the interpreter");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Process-shared semaphores and futexes on a `MAP_SHARED` page between a parent and a forked
/// child (Python's multiprocessing locks are `sem_open` semaphores used exactly like this). The
/// waiter must actually sleep until the other process posts: under T1/T2 the processes are
/// separate host processes, so the wake has to cross the host kernel; under the interpreter it
/// crosses the runner's process table. A single-threaded waiter used to spin on spurious
/// wake-ups (or, with other threads around, be reported as a deadlock).
const SHARED_SEM: &str = r#"
#include <pthread.h>
#include <semaphore.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
struct shared { sem_t ping, pong, done; int counter; };
static void *idle_thread(void *arg) {
    /* A sibling that sleeps, so the waiting process is multi-threaded. */
    sem_t *done = arg;
    sem_wait(done);
    return NULL;
}
int main(int argc, char **argv) {
    int threaded = argc > 1;
    struct shared *s = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (s == MAP_FAILED) return 1;
    sem_init(&s->ping, 1, 0);
    sem_init(&s->pong, 1, 0);
    sem_init(&s->done, 1, 0);
    pid_t pid = fork();
    if (pid == 0) {
        for (int i = 0; i < 200; i++) {
            sem_wait(&s->ping);
            s->counter++;
            sem_post(&s->pong);
        }
        /* The parent blocks on `done` with nothing to do until this sleep ends. */
        struct timespec ts = {0, 50 * 1000 * 1000};
        nanosleep(&ts, NULL);
        sem_post(&s->done);
        _exit(7);
    }
    pthread_t t;
    sem_t local;
    sem_init(&local, 0, 0);
    if (threaded) pthread_create(&t, NULL, idle_thread, &local);
    for (int i = 0; i < 200; i++) {
        sem_post(&s->ping);
        sem_wait(&s->pong);
    }
    printf("counter=%d\n", s->counter);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    sem_wait(&s->done);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    /* A timed wait nobody posts must time out, not return early. */
    struct timespec abs;
    clock_gettime(CLOCK_REALTIME, &abs);
    abs.tv_nsec += 20 * 1000 * 1000;
    if (abs.tv_nsec >= 1000000000) { abs.tv_sec++; abs.tv_nsec -= 1000000000; }
    int timed = sem_timedwait(&s->done, &abs);
    int status = 0;
    waitpid(pid, &status, 0);
    if (threaded) { sem_post(&local); pthread_join(t, NULL); }
    printf("done=%d timed=%d exit=%d\n", t1.tv_sec > t0.tv_sec || t1.tv_nsec > t0.tv_nsec, timed,
           WEXITSTATUS(status));
    return 0;
}
"#;

#[test]
fn process_shared_semaphores_block_and_wake_across_fork() {
    let expected = "counter=200\ndone=1 timed=-1 exit=7\n";
    check_all_engines("shared_sem", SHARED_SEM, expected);
    check_all_engines_with("shared_sem_mt", SHARED_SEM, &["threaded"], expected);
}

/// select(2) reports a hung-up descriptor as readable, like Linux's fs/select.c: an empty pipe
/// whose writer closed, and a pty master whose slave closed, poll as POLLHUP without POLLIN.
/// rox used to count such a descriptor in the result but leave its read bit clear, and apt's
/// dpkg loop (`select` on the pty master, read only if FD_ISSET) spun forever.
const SELECT_HUP: &str = r#"
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/select.h>
#include <unistd.h>
static void check(const char *name, int fd) {
    fd_set r, w;
    FD_ZERO(&r); FD_ZERO(&w);
    FD_SET(fd, &r);
    struct timeval tv = {1, 0};
    int n = select(fd + 1, &r, &w, NULL, &tv);
    printf("%s n=%d readable=%d\n", name, n, FD_ISSET(fd, &r) ? 1 : 0);
}
int main(void) {
    int p[2];
    if (pipe(p)) return 1;
    close(p[1]);
    check("pipe", p[0]);
    int m = posix_openpt(O_RDWR | O_NOCTTY);
    if (m < 0 || grantpt(m) || unlockpt(m)) return 2;
    int s = open(ptsname(m), O_RDWR | O_NOCTTY);
    if (s < 0) return 3;
    write(s, "x", 1);
    char c;
    struct timeval tv = {1, 0};
    fd_set r; FD_ZERO(&r); FD_SET(m, &r);
    select(m + 1, &r, NULL, NULL, &tv);
    read(m, &c, 1);
    close(s);
    check("pty", m);
    return 0;
}
"#;

#[test]
fn select_reports_hung_up_descriptors_readable() {
    check_all_engines(
        "select_hup",
        SELECT_HUP,
        "pipe n=1 readable=1\npty n=1 readable=1\n",
    );
}

/// A forked process can name itself as a descriptor's SIGIO owner. Under the interpreter every
/// guest process lives in one host process with virtual pids, and passing the guest pid to the
/// host failed with ESRCH, which made nginx's master give up on every worker it spawned.
const SETOWN_CHILD: &str = r#"
#include <fcntl.h>
#include <stdio.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
int main(void) {
    pid_t pid = fork();
    if (pid == 0) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) _exit(1);
        int set = fcntl(sv[0], F_SETOWN, getpid());
        int own = fcntl(sv[0], F_GETOWN);
        printf("setown=%d getown_is_self=%d\n", set, own == getpid());
        fflush(stdout);
        _exit(0);
    }
    int status;
    waitpid(pid, &status, 0);
    return WEXITSTATUS(status);
}
"#;

#[test]
fn a_forked_child_can_own_its_descriptors() {
    check_all_engines("setown_child", SETOWN_CHILD, "setown=0 getown_is_self=1\n");
}

/// A forked reader blocked on stdin, fed by a host pipe one second later, while its parent
/// waits for it. Nothing in the guest has a deadline, so the scheduler must sleep in the host
/// rather than spin: the interpreter used to cycle through read retries at full speed.
const IDLE_READER: &str = r#"
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>
int main(void) {
    pid_t reader = fork();
    if (reader == 0) {
        char c = 0;
        ssize_t n = read(0, &c, 1);
        printf("read=%zd %c\n", n, c);
        fflush(stdout);
        _exit(0);
    }
    int status;
    waitpid(reader, &status, 0);
    return 0;
}
"#;

#[test]
fn a_reader_blocked_on_an_outside_pipe_does_not_spin() {
    if !have_cc() {
        eprintln!("skipping idle_reader: {CROSS_CC} missing");
        return;
    }
    let dir = scratch("idle_reader");
    let exe = compile(&dir, "idle_reader", IDLE_READER);
    for engine in ["interp", "t1", "t2"] {
        // bash's `time` reports the user CPU of the whole pipeline; the writer only sleeps.
        let script = format!(
            "TIMEFORMAT=%U; time ( (sleep 1; echo x) | ROX_ENGINE= '{}' --engine {engine} '{}' )",
            env!("CARGO_BIN_EXE_rox"),
            exe.display()
        );
        let out = Command::new("bash")
            .args(["-c", &script])
            .output()
            .expect("spawn bash");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(stdout, "read=1 x\n", "{engine}: {stderr}");
        let user: f64 = stderr
            .lines()
            .last()
            .and_then(|line| line.trim().parse().ok())
            .unwrap_or_else(|| panic!("{engine}: no time in {stderr}"));
        assert!(user < 0.5, "{engine} burned {user}s of CPU while idle");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Root may signal a child that dropped its uid (kill(2)'s CAP_KILL rule). The interpreter
/// required equal real uids, so `nginx -s stop` (root) got EPERM for its master's workers and
/// a parent's kill/waitpid pair deadlocked. `--fake-root` gives the guest uid 0.
const KILL_PERM: &str = r#"
#include <signal.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>
int main(void) {
    int p[2];
    if (pipe(p)) return 1;
    pid_t pid = fork();
    if (pid == 0) {
        if (setuid(65534)) _exit(2);
        write(p[1], "r", 1);
        for (;;) pause();
    }
    char c;
    read(p[0], &c, 1);
    int r = kill(pid, SIGTERM);
    int status = 0;
    waitpid(pid, &status, 0);
    printf("kill=%d signaled=%d sig=%d\n", r, WIFSIGNALED(status), WTERMSIG(status));
    return 0;
}
"#;

#[test]
fn root_may_signal_a_child_with_another_uid() {
    if !have_cc() {
        eprintln!("skipping kill_perm: {CROSS_CC} missing");
        return;
    }
    let dir = scratch("kill_perm");
    let exe = compile(&dir, "kill_perm", KILL_PERM);
    for engine in ["interp", "t1", "t2"] {
        let out = Command::new(env!("CARGO_BIN_EXE_rox"))
            .env_remove("ROX_ENGINE")
            .args(["--fake-root", "--engine", engine])
            .arg(&exe)
            .output()
            .expect("spawn rox");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "kill=0 signaled=1 sig=15\n",
            "{engine}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
