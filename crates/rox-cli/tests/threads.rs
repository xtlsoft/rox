//! End-to-end tests for guest threads on the T1 and T2 dispatchers.
//!
//! Each test compiles a small aarch64 pthread guest with the cross compiler, runs it through the
//! real `rox` binary under T0 (the reference), T1 and T2, and compares stdout and exit status.
//! The guests print only scheduling-independent values, because the cooperative quantum is not
//! the host kernel's and qemu's interleaving differs anyway.
//!
//! The point of the T1/T2 runs is that each guest thread owns a `CpuState` while the address
//! space, descriptor table, T1 code cache and T2 region cache are shared; `clone`/`clone3`,
//! `futex`, per-thread signals and thread exit all have to go through the CLI scheduler rather
//! than the T0 process table. A missing cross compiler or sysroot skips the tests.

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
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping thread test: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    Some(())
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-thr-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    compile_with(dir, name, source, &[])
}

fn compile_with(dir: &Path, name: &str, source: &str, extra: &[&str]) -> PathBuf {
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

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

#[derive(Clone, Copy)]
enum Tier {
    T0,
    T1,
    T2,
}

fn run_tier(path: &Path, tier: Tier) -> Run {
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
    ] {
        command.env_remove(name);
    }
    command.env("ROX_SYSROOT", SYSROOT);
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
    let output = command.output().expect("spawn rox");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

/// Compare T1 and T2 against T0 and return the two JIT runs for optional stats checks.
fn compare(label: &str, source: &str) -> Option<(Run, Run, Run)> {
    compare_with(label, source, &[])
}

/// [`compare`] with extra compiler flags.
fn compare_with(label: &str, source: &str, extra: &[&str]) -> Option<(Run, Run, Run)> {
    toolchain()?;
    let dir = scratch(label);
    let image = compile_with(&dir, label, source, extra);
    let t0 = run_tier(&image, Tier::T0);
    assert_eq!(t0.code, 0, "{label}: T0 failed: {}", t0.stderr);
    let t1 = run_tier(&image, Tier::T1);
    let t2 = run_tier(&image, Tier::T2);
    assert_eq!(
        t1.code, t0.code,
        "{label}: T1 exit differs from T0: {}",
        t1.stderr
    );
    assert_eq!(
        t2.code, t0.code,
        "{label}: T2 exit differs from T0: {}",
        t2.stderr
    );
    assert_eq!(t1.stdout, t0.stdout, "{label}: T1 stdout differs from T0");
    assert_eq!(t2.stdout, t0.stdout, "{label}: T2 stdout differs from T0");
    Some((t0, t1, t2))
}

fn stats_field(stderr: &str, key: &str) -> Option<u64> {
    let line = stderr
        .lines()
        .find(|line| line.starts_with("rox jit: ") || line.starts_with("rox t2: "))?;
    // The T2 report spells fields `threads=4`; the T1 Debug line spells them `threads: 4`.
    for pattern in [format!("{key}="), format!("{key}: ")] {
        if let Some(start) = line.find(&pattern) {
            let digits: String = line[start + pattern.len()..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(value) = digits.parse() {
                return Some(value);
            }
        }
    }
    None
}

const MUTEX_CONDVAR: &str = r##"#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int counter, ready;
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
    return (void *)(long)tls_value;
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
    if (pthread_create(&a, 0, incrementer, (void *)1) != 0) { puts("create a failed"); return 2; }
    if (pthread_create(&b, 0, incrementer, (void *)2) != 0) { puts("create b failed"); return 2; }
    pthread_join(a, &ra);
    pthread_join(b, &rb);
    printf("counter=%d ra=%ld rb=%ld\n", counter, (long)ra, (long)rb);
    printf("tids=%d,%d,%d distinct=%d\n", tids[0] != 0, tids[1] != 0, tids[2] != 0,
           tids[0] != tids[1] && tids[1] != tids[2] && tids[0] != tids[2]);
    if (pthread_create(&w, 0, waiter, 0) != 0) { puts("create w failed"); return 2; }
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
#include <unistd.h>
#include <time.h>

static int word, woken;
static int futex_wait(int *uaddr, int op, int val, const struct timespec *timeout) {
    return (int)syscall(SYS_futex, uaddr, op, val, timeout, 0, 0);
}
static void *waiter(void *arg) {
    (void)arg;
    for (;;) {
        if (__atomic_load_n(&word, __ATOMIC_SEQ_CST) != 0) { woken = 1; break; }
        int r = futex_wait(&word, FUTEX_WAIT, 0, 0);
        if (r == 0) { woken = 1; break; }
        if (errno != EAGAIN) break;
    }
    return 0;
}
int main(void) {
    setbuf(stdout, NULL);
    struct timespec ts = {0, 10 * 1000 * 1000};
    errno = 0;
    int r = futex_wait(&word, FUTEX_WAIT, 0, &ts);
    printf("timeout r=%d etimedout=%d\n", r, errno == ETIMEDOUT);
    errno = 0;
    r = futex_wait(&word, FUTEX_WAIT, 1, &ts);
    printf("stale r=%d eagain=%d\n", r, errno == EAGAIN);
    pthread_t t;
    if (pthread_create(&t, 0, waiter, 0) != 0) { puts("create failed"); return 2; }
    __atomic_store_n(&word, 1, __ATOMIC_SEQ_CST);
    futex_wait(&word, FUTEX_WAKE, 1, 0);
    pthread_join(t, 0);
    printf("woken=%d\n", woken);
    return 0;
}
"##;

const EXIT_WHILE_RUNNING: &str = r##"#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>

static int flag, started;
static void *short_lived(void *arg) { (void)arg; return (void *)11; }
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

const SIGNAL_INTERRUPTS_FUTEX: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>

static int word;
static volatile int ready, flag, interrupted;
static void handler(int sig) { (void)sig; flag = 1; }

static void *waiter(void *arg) {
    (void)arg;
    __atomic_store_n(&ready, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&flag, __ATOMIC_ACQUIRE)) {
        int r = (int)syscall(SYS_futex, &word, FUTEX_WAIT, 0, 0, 0, 0);
        if (r < 0 && errno == EINTR) __atomic_store_n(&interrupted, 1, __ATOMIC_RELAXED);
    }
    return 0;
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa = {0};
    sa.sa_handler = handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR1, &sa, NULL);
    pthread_t t;
    pthread_create(&t, 0, waiter, 0);
    while (!__atomic_load_n(&ready, __ATOMIC_ACQUIRE)) usleep(1000);
    usleep(10000);
    int k = pthread_kill(t, SIGUSR1);
    pthread_join(t, 0);
    printf("kill=%d handler=%d interrupted=%d flag=%d\n", k, flag != 0, interrupted, flag);
    return (k == 0 && flag && interrupted) ? 0 : 1;
}
"##;

/// Two threads hand a token back and forth through a spin on a shared flag. Each variant waits
/// with a different hint (`yield`, `wfe`, `wfe` + `sev`, a bare `ldaxr` retry loop). The guests
/// are cooperative on one host thread, so the hint (or the preemption backstop) has to let the
/// other thread run. A hang is cut off by `alarm`.
const SPIN_HANDOFF: &str = r##"
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>

#define N 3000
static volatile unsigned turn;
static int mode;
/* the bare retry loop has no hint: it only yields when the scheduler preempts it */
static int rounds(void) { return mode == 3 ? N / 20 : N; }

static inline unsigned load_acq(volatile unsigned *p) {
    unsigned v;
    __asm__ volatile("ldar %w0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}
static inline unsigned load_ex(volatile unsigned *p) {
    unsigned v;
    __asm__ volatile("ldaxr %w0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}
static void wait_for(unsigned want) {
    switch (mode) {
    case 0: while (load_acq(&turn) != want) __asm__ volatile("yield" ::: "memory"); break;
    case 1: while (load_acq(&turn) != want) __asm__ volatile("wfe" ::: "memory"); break;
    case 2: while (load_acq(&turn) != want) __asm__ volatile("wfe\n\tsevl" ::: "memory"); break;
    default: {
        /* exclusive-load retry loop with no hint at all */
        for (;;) {
            if (load_ex(&turn) == want) { __asm__ volatile("clrex"); break; }
        }
    }
    }
}
static void give(unsigned next) {
    __atomic_store_n(&turn, next, __ATOMIC_RELEASE);
    __asm__ volatile("dsb ish\n\tsev" ::: "memory");
}
static void *other(void *arg) {
    (void)arg;
    for (int i = 0; i < rounds(); i++) { wait_for(1); give(0); }
    return 0;
}
int main(void) {
    setbuf(stdout, NULL);
    alarm(60);
    for (mode = 0; mode < 4; mode++) {
        turn = 0;
        pthread_t t;
        pthread_create(&t, 0, other, 0);
        for (int i = 0; i < rounds(); i++) { wait_for(0); give(1); }
        pthread_join(t, 0);
        printf("mode %d done turn=%u\n", mode, turn);
    }
    return 0;
}
"##;

/// Every C11/GCC atomic idiom from four threads: fetch-add/or/and/xor, a CAS max loop, an
/// exchange spinlock with release stores, seq_cst fences and a 16-byte CAS (LDXP/STXP or
/// CASP). Built once for LL/SC (armv8-a) and once for LSE (armv8.1-a); the counts are exact.
const ATOMICS: &str = r##"#include <pthread.h>
#include <stdio.h>
#include <stdint.h>

#define N 20000
static uint64_t add64;
static uint32_t add32, bits;
static uint16_t add16;
static uint8_t add8;
static int64_t max64 = -1000;
static int lock;
static uint64_t guarded;
static unsigned __int128 wide;

static void *worker(void *arg) {
    long id = (long)arg;
    for (int i = 0; i < N; i++) {
        __atomic_fetch_add(&add64, 3, __ATOMIC_RELAXED);
        __atomic_fetch_add(&add32, 1, __ATOMIC_ACQ_REL);
        __atomic_fetch_add(&add16, 1, __ATOMIC_SEQ_CST);
        __atomic_fetch_add(&add8, 1, __ATOMIC_RELAXED);
        __atomic_fetch_xor(&bits, 1u << id, __ATOMIC_RELAXED);
        __atomic_fetch_or(&bits, 0x100u << id, __ATOMIC_RELEASE);
        __atomic_fetch_and(&bits, ~(0x10000u << id), __ATOMIC_ACQUIRE);
        int64_t want = id * N + i, seen = __atomic_load_n(&max64, __ATOMIC_RELAXED);
        while (seen < want &&
               !__atomic_compare_exchange_n(&max64, &seen, want, 1, __ATOMIC_ACQ_REL,
                                            __ATOMIC_RELAXED)) {
        }
        while (__atomic_exchange_n(&lock, 1, __ATOMIC_ACQUIRE)) {
        }
        guarded++;
        __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        unsigned __int128 old = wide, next;
        do {
            next = old + (((unsigned __int128)1 << 64) | 1);
        } while (!__sync_bool_compare_and_swap(&wide, old, next) && ((old = wide), 1));
    }
    return 0;
}

int main(void) {
    pthread_t t[4];
    for (long i = 0; i < 4; i++) pthread_create(&t[i], 0, worker, (void *)i);
    for (int i = 0; i < 4; i++) pthread_join(t[i], 0);
    printf("%llu %u %u %u %x %lld %llu %llu %llu\n", (unsigned long long)add64, add32,
           (unsigned)add16, (unsigned)add8, bits, (long long)max64,
           (unsigned long long)guarded, (unsigned long long)(uint64_t)wide,
           (unsigned long long)(uint64_t)(wide >> 64));
    return 0;
}
"##;

#[test]
fn atomics_match_t0_with_llsc_and_lse() {
    for (label, march) in [
        ("atomics_llsc", "-march=armv8-a"),
        ("atomics_lse", "-march=armv8.1-a"),
    ] {
        if let Some((t0, _, _)) = compare_with(label, ATOMICS, &[march, "-mno-outline-atomics"]) {
            assert_eq!(
                t0.stdout, "240000 80000 14464 128 f00 79999 80000 80000 80000\n",
                "{label}"
            );
        }
    }
}

#[test]
fn pthread_mutex_condvar_join_matches_t0_under_t1_and_t2() {
    compare("pthread", MUTEX_CONDVAR);
}

#[test]
fn futex_timeout_and_wake_match_t0_under_t1_and_t2() {
    compare("futex", FUTEX);
}

#[test]
fn a_thread_may_exit_while_another_spins_under_t1_and_t2() {
    // T2 compiles guest loops into regions; once a second thread exists it has to fall back to
    // one-block regions (or T0 for a self-loop) or the spinner would never yield to the joiner.
    compare("exit_while_running", EXIT_WHILE_RUNNING);
}

#[test]
fn spin_handoff_with_yield_and_wfe_finishes_on_every_engine() {
    let started = std::time::Instant::now();
    compare("spin_handoff", SPIN_HANDOFF);
    assert!(
        started.elapsed().as_secs() < 20,
        "spin handoff took {:?}",
        started.elapsed()
    );
}

/// M2c: a thread that spins on a plain load, with no syscall, `YIELD` or `WFE`, waiting for a
/// flag its sibling sets after some work. Nothing in the spin loop returns to the dispatcher
/// once it is chained (T1) or a region (T2), so only the slice timer and the interrupt polls
/// can give the sibling the CPU. The last phase spins the same way for a `SIGALRM` after the
/// sibling is gone: with one live thread the timer is armed for the guest timer alone.
const SPIN_ON_LOAD: &str = r##"#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <unistd.h>

static volatile int flag;
static volatile uint64_t result;
static uint64_t work;

static void *worker(void *arg) {
    uint64_t s = (uint64_t)arg;
    for (uint64_t i = 0; i < work; i++) s = s * 6364136223846793005ull + i;
    result = s;
    flag = 1;
    return 0;
}

static void on_alarm(int signo) { flag = signo; }

int main(int argc, char **argv) {
    alarm(100);
    work = argc > 1 ? strtoull(argv[1], 0, 0) : 1000000;
    for (int round = 0; round < 3; round++) {
        pthread_t t;
        flag = 0;
        pthread_create(&t, 0, worker, (void *)(long)round);
        uint64_t spins = 0;
        while (!flag) spins++;
        pthread_join(t, 0);
        printf("round %d result %llx spun %d\n", round, (unsigned long long)result, spins > 0);
    }
    flag = 0;
    signal(SIGALRM, on_alarm);
    struct itimerval once = {{0, 0}, {0, 20000}};
    setitimer(ITIMER_REAL, &once, 0);
    while (!flag) {
    }
    printf("alarm %d\n", flag == SIGALRM);
    return 0;
}
"##;

#[test]
fn a_thread_spinning_on_a_load_is_preempted_by_the_slice_timer() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("spin_on_load");
    let image = compile(&dir, "spin_on_load", SPIN_ON_LOAD);
    let parallel = std::env::var("ROX_THREADS").map_or(true, |mode| mode != "coop");
    let run = |engine: &str, work: &str, extra: &[(&str, &str)]| {
        let started = std::time::Instant::now();
        let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
        command
            .arg("run")
            .arg(&image)
            .arg(work)
            .env("ROX_ENGINE", engine)
            .env("ROX_SYSROOT", SYSROOT)
            .env("ROX_JIT_VERBOSE", "1");
        for name in ["ROX_T2", "ROX_JIT", "ROX_COOP_PREEMPT", "ROX_COOP_SLICE_US"] {
            command.env_remove(name);
        }
        for (name, value) in extra {
            command.env(name, value);
        }
        let output = command.output().expect("spawn rox");
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert_eq!(
            output.status.code(),
            Some(0),
            "{engine}: {stdout}\n{stderr}"
        );
        assert!(
            started.elapsed().as_secs() < 30,
            "{engine}: the spinner starved its sibling for {:?}",
            started.elapsed()
        );
        (stdout, stderr)
    };
    let field = |stderr: &str, before: &str, after: &str| -> u64 {
        stderr
            .lines()
            .find_map(|line| {
                let rest = &line[line.find(before)? + before.len()..];
                rest[..rest.find(after)?].trim().parse().ok()
            })
            .unwrap_or(0)
    };
    // The interpreter is two orders of magnitude slower, so it gets less work.
    let (t0, _) = run("interp", "1000000", &[]);
    assert!(t0.ends_with("spun 1\nalarm 1\n"), "interp: {t0}");
    let mut outputs = Vec::new();
    for engine in ["t1", "t2"] {
        let (stdout, stderr) = run(engine, "60000000", &[]);
        assert!(stdout.ends_with("spun 1\nalarm 1\n"), "{engine}: {stdout}");
        if !parallel {
            // The work takes many slices, and the spinner never leaves generated code on its own.
            let preempted = field(&stderr, "switches, ", " by the slice timer");
            assert!(
                preempted >= 3,
                "{engine}: slice timer preemptions: {stderr}"
            );
        }
        if engine == "t2" && !parallel {
            // The profile window opened with the second thread sees the spin loop first (the
            // main thread keeps the CPU after `clone`), so the spinner runs as a region.
            let regions = field(&stderr, " regions: ", ",");
            assert!(regions >= 1, "t2: the spin loop must be a region: {stderr}");
        }
        outputs.push(stdout);
    }
    assert_eq!(outputs[0], outputs[1], "t1 and t2 disagree");
    // The retired-instruction budget stays available (and is what deterministic runs use).
    let (counted, stderr) = run("t2", "60000000", &[("ROX_COOP_PREEMPT", "count")]);
    assert_eq!(counted, outputs[0], "counted mode disagrees");
    assert_eq!(
        field(&stderr, "switches, ", " by the slice timer"),
        0,
        "counted mode must not use the timer: {stderr}"
    );
}

#[test]
fn pthread_kill_interrupts_a_futex_wait_under_t1_and_t2() {
    compare("signal_futex", SIGNAL_INTERRUPTS_FUTEX);
}

const FORK_LIMIT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    pid_t pid = fork();
    if (pid < 0) {
        printf("fork=errno%d\n", errno);
        return 0;
    }
    if (pid == 0) _exit(7);
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return 2;
    printf("child=%d\n", WEXITSTATUS(status));
    return 0;
}
"##;

#[test]
fn fork_works_on_both_dispatchers() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("fork_limit");
    let image = compile(&dir, "fork_limit", FORK_LIMIT);

    // T0 owns a process table and a copy-on-write address space; T1/T2 give the child a real
    // host process (the host-fork bridge), which is also a private address space.
    let t0 = run_tier(&image, Tier::T0);
    assert_eq!(t0.code, 0, "T0 fork failed: {}", t0.stderr);
    assert_eq!(t0.stdout, "child=7\n", "T0 fork output");
    for tier in [Tier::T1, Tier::T2] {
        let run = run_tier(&image, tier);
        let label = match tier {
            Tier::T1 => "T1",
            Tier::T2 => "T2",
            Tier::T0 => unreachable!(),
        };
        assert_eq!(run.code, 0, "{label} fork guest failed: {}", run.stderr);
        assert_eq!(run.stdout, "child=7\n", "{label}: fork+wait4 output");
    }
}

#[test]
fn verbose_stats_report_threads_and_switches() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = scratch("stats");
    let image = compile(&dir, "stats", MUTEX_CONDVAR);
    let parallel = std::env::var("ROX_THREADS").map_or(true, |mode| mode != "coop");

    let mut jit = Command::new(env!("CARGO_BIN_EXE_rox"));
    jit.arg("run")
        .arg(&image)
        .env("ROX_JIT", "1")
        .env("ROX_JIT_VERBOSE", "1")
        .env("ROX_SYSROOT", SYSROOT)
        .env_remove("ROX_T2")
        .env_remove("ROX_T2_VERBOSE");
    let jit = jit.output().expect("spawn rox");
    let jit_err = String::from_utf8_lossy(&jit.stderr);
    assert_eq!(jit.status.code(), Some(0), "T1 stats run failed: {jit_err}");
    assert!(
        stats_field(&jit_err, "threads").unwrap_or(0) >= 4,
        "T1 must report the initial thread and the three pthreads: {jit_err}"
    );
    // Guest threads on their own host threads are switched by the host, not by rox.
    assert!(
        parallel || stats_field(&jit_err, "thread_switches").unwrap_or(0) > 0,
        "T1 must report context switches: {jit_err}"
    );

    let mut t2 = Command::new(env!("CARGO_BIN_EXE_rox"));
    t2.arg("run")
        .arg(&image)
        .env("ROX_T2", "1")
        .env("ROX_T2_LEGACY", "1")
        .env("ROX_T2_VERBOSE", "1")
        .env("ROX_SYSROOT", SYSROOT)
        .env_remove("ROX_JIT")
        .env_remove("ROX_JIT_VERBOSE");
    let t2 = t2.output().expect("spawn rox");
    let t2_err = String::from_utf8_lossy(&t2.stderr);
    assert_eq!(t2.status.code(), Some(0), "T2 stats run failed: {t2_err}");
    assert!(
        stats_field(&t2_err, "threads").unwrap_or(0) >= 4,
        "T2 must report the initial thread and the three pthreads: {t2_err}"
    );
    // Guest threads on their own host threads are switched by the host, not by rox.
    assert!(
        parallel || stats_field(&t2_err, "thread_switches").unwrap_or(0) > 0,
        "T2 must report context switches: {t2_err}"
    );
}
