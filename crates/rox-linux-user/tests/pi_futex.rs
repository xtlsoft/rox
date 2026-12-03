//! PI futexes and robust mutexes, differentially against the host kernel.
//!
//! qemu-user does not implement the PI futex operations (it hangs on a robust PI mutex), so the
//! reference is a native build of the same C guest running on the host kernel. The guest covers
//! the raw LOCK_PI/TRYLOCK_PI/UNLOCK_PI contract, owner handoff with a blocked contender, the
//! FUTEX_WAIT_REQUEUE_PI/FUTEX_CMP_REQUEUE_PI pair (including the plain-wake EINVAL
//! contract), and
//! glibc's robust mutex and PI robust mutex after the owning thread exits while a waiter is
//! queued. It prints only booleans and status words, and every handshake is bounded by a
//! spinning deadline, so a lost wake makes the guest fail instead of hanging the test.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const HOST_CC: &str = "cc";
const STEP_BUDGET: u64 = 300_000_000;

const GUEST: &str = r####"
#define _GNU_SOURCE
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(__aarch64__)
#define NR_GET_ROBUST_LIST 100
#define NR_SET_ROBUST_LIST 99
#else
#define NR_GET_ROBUST_LIST 274
#define NR_SET_ROBUST_LIST 273
#endif

static long fut(uint32_t *u, int op, uint32_t val, unsigned long to, uint32_t *u2, uint32_t v3) {
    return syscall(SYS_futex, u, op, val, (void *)to, u2, v3);
}

static uint32_t lockword(pthread_mutex_t *m) {
    uint32_t word = 0;
    memcpy(&word, m, sizeof word);
    return word;
}

static uint32_t self_tid(void) {
    return (uint32_t)syscall(SYS_gettid);
}

static void raw_lock_ops(void) {
    uint32_t word = 0;
    long lock = fut(&word, FUTEX_LOCK_PI, 0, 0, 0, 0);
    int owned = (word & FUTEX_TID_MASK) == self_tid();
    long relock = fut(&word, FUTEX_LOCK_PI, 0, 0, 0, 0);
    long try_self = fut(&word, FUTEX_TRYLOCK_PI, 0, 0, 0, 0);
    long unlock = fut(&word, FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    long perm = fut(&word, FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    long try_free = fut(&word, FUTEX_TRYLOCK_PI, 0, 0, 0, 0);
    int try_owned = (word & FUTEX_TID_MASK) == self_tid();
    long try_again = fut(&word, FUTEX_TRYLOCK_PI, 0, 0, 0, 0);
    long final_unlock = fut(&word, FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    printf("raw lock=%ld owned=%d relock=%ld tryself=%ld unlock=%ld perm=%ld try=%ld try_owned=%d tryagain=%ld final=%u\n",
           lock, owned, relock, try_self, unlock, perm, try_free, try_owned, try_again, word);

    word = FUTEX_WAITERS;
    long stale_waiters = fut(&word, FUTEX_TRYLOCK_PI, 0, 0, 0, 0);
    int waiters_cleared = (word & FUTEX_WAITERS) == 0;
    int stale_owned = (word & FUTEX_TID_MASK) == self_tid();
    fut(&word, FUTEX_UNLOCK_PI, 0, 0, 0, 0);

    word = FUTEX_OWNER_DIED;
    long stale_died = fut(&word, FUTEX_TRYLOCK_PI, 0, 0, 0, 0);
    int died_kept = (word & FUTEX_OWNER_DIED) != 0;
    int died_owned = (word & FUTEX_TID_MASK) == self_tid();
    fut(&word, FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    printf("stale waiters=%ld cleared=%d owned=%d died=%ld kept=%d owned=%d\n",
           stale_waiters, waiters_cleared, stale_owned, stale_died, died_kept, died_owned);
}

static uint32_t piw;
static volatile int pi_locked;
static volatile int pi_go;
static int pi_acquired;

static void *pi_owner(void *arg) {
    (void)arg;
    long r = fut(&piw, FUTEX_LOCK_PI, 0, 0, 0, 0);
    __atomic_store_n(&pi_locked, r == 0, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&pi_go, __ATOMIC_ACQUIRE)) {
        usleep(1000);
    }
    fut(&piw, FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    return NULL;
}

static void *pi_contender(void *arg) {
    (void)arg;
    while (!__atomic_load_n(&pi_locked, __ATOMIC_ACQUIRE)) {
        usleep(1000);
    }
    long r = fut(&piw, FUTEX_LOCK_PI, 0, 0, 0, 0);
    pi_acquired = (r == 0 && (piw & FUTEX_TID_MASK) == self_tid());
    fut(&piw, FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    return NULL;
}

static void pi_handoff(void) {
    piw = 0;
    pi_locked = 0;
    pi_go = 0;
    pi_acquired = 0;
    pthread_t owner;
    pthread_t contender;
    pthread_create(&owner, NULL, pi_owner, NULL);
    while (!__atomic_load_n(&pi_locked, __ATOMIC_ACQUIRE)) {
        usleep(1000);
    }
    pthread_create(&contender, NULL, pi_contender, NULL);
    int saw_waiters = 0;
    for (int i = 0; i < 500; i++) {
        if (__atomic_load_n(&piw, __ATOMIC_ACQUIRE) & FUTEX_WAITERS) {
            saw_waiters = 1;
            break;
        }
        usleep(1000);
    }
    __atomic_store_n(&pi_go, 1, __ATOMIC_RELEASE);
    pthread_join(owner, NULL);
    pthread_join(contender, NULL);
    printf("handoff waiters=%d acquired=%d final=%u\n", saw_waiters, pi_acquired, piw);
}

static uint32_t rq_src;
static uint32_t rq_tgt;
static volatile int rq_started;
static long rq_rc;
static long rq_err;
static int rq_owned;

static void *rq_waiter(void *arg) {
    (void)arg;
    __atomic_store_n(&rq_started, 1, __ATOMIC_RELEASE);
    errno = 0;
    long r = fut(&rq_src, FUTEX_WAIT_REQUEUE_PI, 0, 0, &rq_tgt, 0);
    rq_err = errno;
    rq_rc = r;
    rq_owned = (rq_tgt & FUTEX_TID_MASK) == self_tid();
    if (r == 0) {
        fut(&rq_tgt, FUTEX_UNLOCK_PI, 0, 0, 0, 0);
    }
    return NULL;
}

static void requeue_pi(void) {
    rq_src = 0;
    rq_tgt = 0;
    rq_started = 0;
    rq_rc = 99;
    rq_err = 0;
    rq_owned = 0;
    pthread_t waiter;
    pthread_create(&waiter, NULL, rq_waiter, NULL);
    while (!__atomic_load_n(&rq_started, __ATOMIC_ACQUIRE)) {
        usleep(1000);
    }
    usleep(20000);
    long moved = 0;
    long move_err = 0;
    for (int i = 0; i < 100; i++) {
        errno = 0;
        moved = fut(&rq_src, FUTEX_CMP_REQUEUE_PI, 1, 1, &rq_tgt, 0);
        move_err = errno;
        if (moved == 1) {
            break;
        }
        usleep(1000);
    }
    pthread_join(waiter, NULL);
    printf("requeue moved=%ld err=%ld rc=%ld werr=%ld owned=%d final=%u\n",
           moved, move_err, rq_rc, rq_err, rq_owned, rq_tgt);

    rq_src = 0;
    rq_tgt = 0;
    rq_started = 0;
    rq_rc = 99;
    rq_err = 0;
    rq_owned = 0;
    pthread_create(&waiter, NULL, rq_waiter, NULL);
    while (!__atomic_load_n(&rq_started, __ATOMIC_ACQUIRE)) {
        usleep(1000);
    }
    usleep(20000);
    errno = 0;
    long woken = fut(&rq_src, FUTEX_WAKE, 1, 0, 0, 0);
    long wake_err = errno;
    int still_queued = (rq_rc == 99);
    long released = 0;
    for (int i = 0; i < 100 && released != 1; i++) {
        released = fut(&rq_src, FUTEX_CMP_REQUEUE_PI, 1, 1, &rq_tgt, 0);
        if (released != 1) {
            usleep(1000);
        }
    }
    pthread_join(waiter, NULL);
    printf("plainwake woken=%ld err=%ld queued=%d released=%ld rc=%ld\n",
           woken, wake_err, still_queued, released, rq_rc);
}

static pthread_mutex_t robust_mutex;
static volatile int holder_locked;
static volatile int holder_die;
static int waiter_rc;
static int waiter_consistent;
static int waiter_unlock;
static int relock_rc;

static void *robust_holder(void *arg) {
    (void)arg;
    pthread_mutex_lock(&robust_mutex);
    __atomic_store_n(&holder_locked, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&holder_die, __ATOMIC_ACQUIRE)) {
        usleep(1000);
    }
    return NULL;
}

static void *robust_waiter(void *arg) {
    (void)arg;
    int rc = pthread_mutex_lock(&robust_mutex);
    waiter_rc = rc;
    if (rc == EOWNERDEAD) {
        waiter_consistent = pthread_mutex_consistent(&robust_mutex) == 0;
    }
    waiter_unlock = pthread_mutex_unlock(&robust_mutex);
    return NULL;
}

static void robust_case(const char *tag, int protocol) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
    pthread_mutexattr_setprotocol(&attr, protocol);
    pthread_mutex_init(&robust_mutex, &attr);
    holder_locked = 0;
    holder_die = 0;
    waiter_rc = 0;
    waiter_consistent = 0;
    waiter_unlock = -1;
    relock_rc = -1;

    pthread_t holder;
    pthread_t waiter;
    pthread_create(&holder, NULL, robust_holder, NULL);
    while (!__atomic_load_n(&holder_locked, __ATOMIC_ACQUIRE)) {
        usleep(1000);
    }
    pthread_create(&waiter, NULL, robust_waiter, NULL);
    int saw_waiters = 0;
    for (int i = 0; i < 500; i++) {
        if (lockword(&robust_mutex) & FUTEX_WAITERS) {
            saw_waiters = 1;
            break;
        }
        usleep(1000);
    }
    usleep(20000);
    __atomic_store_n(&holder_die, 1, __ATOMIC_RELEASE);
    pthread_join(holder, NULL);
    pthread_join(waiter, NULL);
    relock_rc = pthread_mutex_lock(&robust_mutex);
    pthread_mutex_unlock(&robust_mutex);
    printf("robust %s waiters=%d rc=%d eownerdead=%d consistent=%d unlock=%d relock=%d\n",
           tag, saw_waiters, waiter_rc, waiter_rc == EOWNERDEAD,
           waiter_consistent, waiter_unlock, relock_rc);
    pthread_mutex_destroy(&robust_mutex);
}

static void robust_api(void) {
    void *head = NULL;
    size_t len = 0;
    errno = 0;
    long got = syscall(NR_GET_ROBUST_LIST, 0, &head, &len);
    long got_err = errno;
    errno = 0;
    long bad = syscall(NR_SET_ROBUST_LIST, head, 8);
    long bad_err = errno;
    printf("api get=%ld err=%ld len=%zu head=%d bad=%ld bad_err=%ld\n",
           got, got_err, len, head != NULL, bad, bad_err);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    raw_lock_ops();
    pi_handoff();
    requeue_pi();
    robust_case("normal", PTHREAD_PRIO_NONE);
    robust_case("pi", PTHREAD_PRIO_INHERIT);
    robust_api();
    return 0;
}
"####;

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping PI/robust guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping PI/robust guest: {CROSS_CC} is missing");
        return None;
    }
    if !have(HOST_CC) {
        eprintln!("skipping PI/robust guest: {HOST_CC} is missing");
        return None;
    }
    Some(())
}

fn workdir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-pirobust-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(compiler: &str, dir: &Path, name: &str, flags: &[&str]) -> Option<PathBuf> {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, GUEST).unwrap();
    let exe = dir.join(name);
    let output = Command::new(compiler)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(flags)
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "skipping PI/robust guest: {compiler} failed for {name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    Some(exe)
}

fn rox(image: &Path) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: STEP_BUDGET,
        trace: std::env::var_os("ROX_TRACE").is_some(),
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

fn host(image: &Path) -> Option<(Vec<u8>, i32)> {
    let output = Command::new(image).output().ok()?;
    Some((output.stdout, output.status.code().unwrap_or(-1)))
}

#[test]
fn pi_and_robust_futexes_match_the_host_kernel() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir();
    let Some(guest) = compile(CROSS_CC, &dir, "guest", &["-O2", "-static", "-pthread"]) else {
        return;
    };
    let (rox_out, rox_code) = rox(&guest);
    let Some(reference) = compile(HOST_CC, &dir, "host", &["-O2", "-pthread"]) else {
        return;
    };
    let Some((host_out, host_code)) = host(&reference) else {
        eprintln!("skipping PI/robust guest: the host reference did not run");
        return;
    };
    assert_eq!(
        String::from_utf8_lossy(&rox_out),
        String::from_utf8_lossy(&host_out),
        "PI/robust futexes: rox stdout differs from the host kernel"
    );
    assert_eq!(
        rox_code, host_code,
        "PI/robust futexes: rox exit status differs from the host kernel"
    );
    assert_eq!(rox_code, 0, "PI/robust guest failed");
}
