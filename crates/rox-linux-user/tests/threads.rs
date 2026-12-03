//! Guest thread tests, differentially against qemu-aarch64.
//!
//! Every case compiles a small aarch64 C guest with aarch64-linux-gnu-gcc, runs it under
//! qemu-aarch64 (the reference) and under rox's T0 runner, and compares stdout and the exit
//! status. The guests cover the clone ABI through glibc's pthread_create/pthread_join, a
//! contended mutex around a shared counter, a condition-variable handoff, thread-local storage,
//! per-thread gettid, raw futex timeouts/EAGAIN/wake and a thread that exits while another is
//! still running.
//!
//! The guests print only values that are deterministic under any scheduling, because qemu's
//! thread interleaving differs from rox's round-robin.

use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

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
        eprintln!("skipping thread guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping thread guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping thread guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-thr-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str, extra: &[&str]) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args([
            "-O2",
            "-pthread",
            "-Wno-unused-variable",
            "-Wno-unused-function",
        ])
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

/// 128 + signo for a process killed by a host signal, its exit code otherwise.
fn status_code(status: &std::process::ExitStatus) -> i32 {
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

fn rox(image: &Path, budget: u64) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        sysroot: Some(PathBuf::from(SYSROOT)),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = image.to_string_lossy().into_owned();
    let status = run_static_with(&path, std::slice::from_ref(&path), &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Compile a guest and compare rox's stdout/exit with qemu's.
fn compare(label: &str, source: &str, extra: &[&str], budget: u64) {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, extra);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code) = rox(&image, budget);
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
}

const THREADS: &str = r##"#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/syscall.h>

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int counter;
static int ready;
static int tids[3];
static __thread int tls_value;

static void *incrementer(void *arg) {
    int id = (int)(long)arg;
    tls_value = id * 100;
    tids[id] = (int)syscall(SYS_gettid);
    for (int i = 0; i < 200; i++) {
        pthread_mutex_lock(&m);
        counter++;
        pthread_mutex_unlock(&m);
    }
    return (void *)(long)(tls_value);
}

static void *waiter(void *arg) {
    (void)arg;
    pthread_mutex_lock(&m);
    while (!ready) pthread_cond_wait(&cv, &m);
    int seen = counter;
    pthread_mutex_unlock(&m);
    return (void *)(long)seen;
}

int main(void) {
    setbuf(stdout, NULL);
    pthread_t a, b, w;
    void *ra = 0, *rb = 0, *rw = 0;
    tids[0] = (int)syscall(SYS_gettid);
    if (pthread_create(&a, 0, incrementer, (void *)1) != 0) { printf("create a failed\n"); return 2; }
    if (pthread_create(&b, 0, incrementer, (void *)2) != 0) { printf("create b failed\n"); return 2; }
    pthread_join(a, &ra);
    pthread_join(b, &rb);
    printf("counter=%d ra=%ld rb=%ld\n", counter, (long)ra, (long)rb);
    printf("tids=%d,%d,%d distinct=%d\n", tids[0] != 0, tids[1] != 0, tids[2] != 0,
           tids[0] != tids[1] && tids[1] != tids[2] && tids[0] != tids[2]);
    if (pthread_create(&w, 0, waiter, 0) != 0) { printf("create w failed\n"); return 2; }
    pthread_mutex_lock(&m);
    ready = 1;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&m);
    pthread_join(w, &rw);
    printf("waiter_saw=%ld\n", (long)rw);
    return counter == 400 && ra == (void *)100 && rb == (void *)200 ? 0 : 1;
}
"##;

const FUTEX: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int word;
static int woken;

static int futex(int *uaddr, int op, int val, const struct timespec *timeout) {
    return (int)syscall(SYS_futex, uaddr, op, val, timeout, 0, 0);
}

static void *waiter(void *arg) {
    (void)arg;
    for (;;) {
        if (__atomic_load_n(&word, __ATOMIC_SEQ_CST) != 0) { woken = 1; break; }
        int r = futex(&word, FUTEX_WAIT, 0, 0);
        if (r == 0) { woken = 1; break; }
        if (errno != EAGAIN) break;
    }
    return 0;
}

int main(void) {
    setbuf(stdout, NULL);
    struct timespec ts = {0, 10 * 1000 * 1000};
    errno = 0;
    int r = futex(&word, FUTEX_WAIT, 0, &ts);
    printf("timeout r=%d etimedout=%d\n", r, errno == ETIMEDOUT);
    errno = 0;
    r = futex(&word, FUTEX_WAIT, 1, &ts);
    printf("stale r=%d eagain=%d\n", r, errno == EAGAIN);
    pthread_t t;
    if (pthread_create(&t, 0, waiter, 0) != 0) { printf("create failed\n"); return 2; }
    __atomic_store_n(&word, 1, __ATOMIC_SEQ_CST);
    futex(&word, FUTEX_WAKE, 1, 0);
    pthread_join(t, 0);
    printf("woken=%d\n", woken);
    return 0;
}
"##;

const EXIT_WHILE_RUNNING: &str = r##"#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdatomic.h>

static int flag;
static int started;

static void *short_lived(void *arg) {
    (void)arg;
    return (void *)11;
}

static void *long_lived(void *arg) {
    (void)arg;
    __atomic_store_n(&started, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&flag, __ATOMIC_ACQUIRE)) { }
    return (void *)22;
}

int main(void) {
    setbuf(stdout, NULL);
    pthread_t a, b;
    void *ra = 0, *rb = 0;
    pthread_create(&a, 0, short_lived, 0);
    pthread_create(&b, 0, long_lived, 0);
    pthread_join(a, &ra);
    __atomic_store_n(&flag, 1, __ATOMIC_RELEASE);
    pthread_join(b, &rb);
    printf("ra=%ld rb=%ld started=%d\n", (long)ra, (long)rb, started);
    return ra == (void *)11 && rb == (void *)22 ? 0 : 1;
}
"##;

#[test]
fn mutex_counter_condvar_tls_and_gettid_match_qemu() {
    compare("threads", THREADS, &[], 2_000_000_000);
}

#[test]
fn mutex_counter_condvar_tls_and_gettid_match_qemu_static() {
    compare("threads_static", THREADS, &["-static"], 2_000_000_000);
}

#[test]
fn futex_timeout_eagain_and_wake_match_qemu() {
    compare("futex", FUTEX, &[], 2_000_000_000);
}

#[test]
fn a_thread_may_exit_while_another_runs() {
    compare("exit_while_running", EXIT_WHILE_RUNNING, &[], 2_000_000_000);
}

#[test]
fn clone_reports_enosys_on_the_single_threaded_dispatcher() {
    // The T1/T2 dispatchers drive one CpuState themselves, so a thread table is never
    // installed and clone must fail cleanly instead of creating an unschedulable thread.
    use rox_linux_user::{ProcessState, Syscalls};
    use rox_mem::{Perms, VmSpace};

    let mut mem = VmSpace::new();
    mem.map_fixed(0x10_0000, 0x1_0000, Perms::RW).unwrap();
    let mut syscalls = Syscalls {
        fds: rox_linux_user::FdTable::new(),
        process: ProcessState::default(),
    };
    let flags = 0x0000_0100u64 | 0x0000_0800 | 0x0001_0000 | 0x0008_0000;
    let result = syscalls.dispatch(
        &mut mem,
        220,
        [flags, 0x10_8000, 0x10_0100, 0x10_0200, 0, 0],
    );
    assert_eq!(result, rox_linux_user::SyscallResult::Errno(38));
}
const RAW_CLONE: &str = r##"#define _GNU_SOURCE
#include <linux/futex.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>

#define THREAD_FLAGS (CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | \
                      CLONE_SYSVSEM | CLONE_SETTLS | CLONE_PARENT_SETTID | \
                      CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID)

static char child_stack[16384] __attribute__((aligned(16)));
static int parent_tid;
static int child_tid;
static volatile int child_x0_zero;
static volatile int child_tp_ok;
static volatile int child_ran;
static volatile int child_tid_value;
static unsigned long tls_value;

static inline unsigned long read_tp(void) {
    unsigned long value;
    __asm__ volatile("mrs %0, tpidr_el0" : "=r"(value));
    return value;
}

static inline long raw3(long nr, long a, long b, long c) {
    register long x8 __asm__("x8") = nr;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

int main(void) {
    setbuf(stdout, NULL);
    tls_value = read_tp();
    long parent = raw3(SYS_gettid, 0, 0, 0);
    long stack = (long)child_stack + sizeof child_stack;
    long child = syscall(SYS_clone, THREAD_FLAGS, stack, &parent_tid, tls_value, &child_tid);
    if (child == 0) {
        child_x0_zero = 1;
        child_tp_ok = read_tp() == tls_value;
        child_tid_value = (int)raw3(SYS_gettid, 0, 0, 0);
        child_ran = 1;
        raw3(SYS_exit, 0, 0, 0);
        for (;;) { }
    }
    int value;
    while ((value = __atomic_load_n(&child_tid, __ATOMIC_ACQUIRE)) != 0)
        syscall(SYS_futex, &child_tid, FUTEX_WAIT, value, 0, 0, 0);
    printf("clone=%d ptid=%d ctid=%d child0=%d tp=%d tid=%d\n",
           child > 0, parent_tid == child_tid_value, child_tid == 0 && child_ran,
           child_x0_zero, child_tp_ok, child_tid_value != 0 && child_tid_value != parent);
    return 0;
}
"##;

#[test]
fn raw_clone_abi_matches_the_kernel() {
    compare("raw_clone", RAW_CLONE, &[], 2_000_000_000);
}

const COND_TIMEDWAIT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;

int main(void) {
    setbuf(stdout, NULL);
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    struct timespec deadline = now;
    deadline.tv_nsec += 20 * 1000 * 1000;
    if (deadline.tv_nsec >= 1000000000) {
        deadline.tv_nsec -= 1000000000;
        deadline.tv_sec += 1;
    }
    pthread_mutex_lock(&m);
    int r = pthread_cond_timedwait(&cv, &m, &deadline);
    pthread_mutex_unlock(&m);
    printf("timedwait=%d\n", r);
    return r == ETIMEDOUT ? 0 : 1;
}
"##;

#[test]
fn condvar_timedwait_times_out_on_the_realtime_clock() {
    compare("cond_timedwait", COND_TIMEDWAIT, &[], 2_000_000_000);
}
const THREAD_SIGNAL: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>

static int word;
static volatile int handled;
static volatile int handler_tid;
static volatile int waiter_tid;
static volatile int saw_eintr;
static volatile int stop;

static void handler(int sig) {
    (void)sig;
    handled++;
    handler_tid = (int)syscall(SYS_gettid);
}

static void *waiter(void *arg) {
    (void)arg;
    waiter_tid = (int)syscall(SYS_gettid);
    for (;;) {
        if (__atomic_load_n(&stop, __ATOMIC_ACQUIRE)) break;
        errno = 0;
        int r = (int)syscall(SYS_futex, &word, FUTEX_WAIT, 0, 0, 0, 0);
        if (r == -1 && errno == EINTR) { saw_eintr = 1; break; }
        if (r == 0) break;
    }
    return 0;
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    __builtin_memset(&sa, 0, sizeof sa);
    sa.sa_handler = handler;
    sigaction(SIGUSR1, &sa, 0);
    pthread_t t;
    pthread_create(&t, 0, waiter, 0);
    while (!waiter_tid) { }
    // Retry until a signal lands while the waiter is inside futex_wait.
    for (int i = 0; i < 1000 && !saw_eintr; i++) {
        syscall(SYS_tgkill, (int)syscall(SYS_getpid), waiter_tid, SIGUSR1);
        for (volatile int spin = 0; spin < 20000; spin++) { }
    }
    __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, &word, FUTEX_WAKE, 1, 0, 0, 0);
    pthread_join(t, 0);
    printf("handled=%d eintr=%d per_thread=%d\n", handled > 0, saw_eintr,
           handler_tid == waiter_tid && waiter_tid != 0);
    return 0;
}
"##;

#[test]
fn a_signal_to_a_blocked_thread_interrupts_its_futex_and_runs_its_own_handler() {
    compare("thread_signal", THREAD_SIGNAL, &[], 2_000_000_000);
}
