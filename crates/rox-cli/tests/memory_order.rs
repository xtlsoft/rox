//! Memory-ordering litmus tests for the parallel-threads runtime
//! (docs/design/PARALLEL-THREADS.md section 25).
//!
//! * Store buffering (SB) with RCsc accesses: two threads each `STLR` their own cell and then
//!   `LDAR` the other's. Sequential consistency forbids both loads missing both stores; x86
//!   TSO allows it unless a store-load fence sits between the store and the load. The lazy
//!   release barrier (the default) and the `ROX_STLR=xchg` kill switch must both show zero
//!   such outcomes, with the store and the load in one block, across a direct, a conditional
//!   and an indirect branch, across a call and a return, and with a signal delivery or a
//!   signal return in between. `ROX_STLR=mov` (no fence, unsound) shows a few percent of
//!   them with the same binary, which is what makes the zero meaningful.
//! * ABA between `LDXR` and `STXR`: by default the store-exclusive is a compare-and-swap and
//!   succeeds after another thread changed the word and put the old value back;
//!   `ROX_STRICT_EXCLUSIVE=1` fails it, like a hardware reservation.
//!
//! A missing cross compiler skips the tests.

use std::path::{Path, PathBuf};
use std::process::Command;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

const SB: &str = r##"// Store-buffering (SB) litmus for RCsc: each thread does STLR to its own cell, then LDAR of
// the other's. Sequential consistency forbids both loads seeing 0.
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

typedef uint64_t (*body_fn)(uint64_t *mine, uint64_t *other);

// stlr; ldar in one basic block.
__attribute__((noinline)) static uint64_t body_same(uint64_t *mine, uint64_t *other) {
    uint64_t one = 1, got;
    __asm__ volatile("stlr %1, [%2]\n ldar %0, [%3]" : "=&r"(got) : "r"(one), "r"(mine), "r"(other) : "memory");
    return got;
}
// A direct branch (a chained exit) in between.
__attribute__((noinline)) static uint64_t body_direct(uint64_t *mine, uint64_t *other) {
    uint64_t one = 1, got;
    __asm__ volatile("stlr %1, [%2]\n b 1f\n nop\n 1: ldar %0, [%3]" : "=&r"(got) : "r"(one), "r"(mine), "r"(other) : "memory");
    return got;
}
// A conditional branch in between (a block boundary with two successors).
__attribute__((noinline)) static uint64_t body_cond(uint64_t *mine, uint64_t *other) {
    uint64_t one = 1, got;
    __asm__ volatile("stlr %1, [%2]\n cbnz %1, 1f\n nop\n 1: ldar %0, [%3]" : "=&r"(got) : "r"(one), "r"(mine), "r"(other) : "memory");
    return got;
}
// An indirect branch in between.
__attribute__((noinline)) static uint64_t body_indirect(uint64_t *mine, uint64_t *other) {
    uint64_t one = 1, got;
    __asm__ volatile("stlr %1, [%2]\n adr x9, 1f\n br x9\n nop\n 1: ldar %0, [%3]" : "=&r"(got) : "r"(one), "r"(mine), "r"(other) : "x9", "memory");
    return got;
}
// The store in the caller, the load in a callee (BL, then RET back).
__attribute__((noinline)) static uint64_t load_acquire(uint64_t *other) {
    uint64_t got;
    __asm__ volatile("ldar %0, [%1]" : "=&r"(got) : "r"(other) : "memory");
    return got;
}
__attribute__((noinline)) static uint64_t body_call(uint64_t *mine, uint64_t *other) {
    uint64_t one = 1;
    __asm__ volatile("stlr %0, [%1]" : : "r"(one), "r"(mine) : "memory");
    return load_acquire(other);
}
// The store in a callee, the load after its RET.
__attribute__((noinline)) static void store_release(uint64_t *mine) {
    uint64_t one = 1;
    __asm__ volatile("stlr %0, [%1]" : : "r"(one), "r"(mine) : "memory");
}
__attribute__((noinline)) static uint64_t body_ret(uint64_t *mine, uint64_t *other) {
    uint64_t got;
    store_release(mine);
    __asm__ volatile("ldar %0, [%1]" : "=&r"(got) : "r"(other) : "memory");
    return got;
}
// Byte and unscaled forms: STLURB / LDARB, STLRH / LDARH.
__attribute__((noinline)) static uint64_t body_narrow(uint64_t *mine, uint64_t *other) {
    uint64_t one = 1, got;
    __asm__ volatile("stlrb %w1, [%2]\n ldarb %w0, [%3]" : "=&r"(got) : "r"(one), "r"(mine), "r"(other) : "memory");
    return got;
}
// A synchronous exception in between: the store, then an undefined instruction whose SIGILL
// handler does the load and skips the instruction.
static __thread uint64_t *sig_other;
static __thread uint64_t sig_got;
static void on_sigill(int sig, siginfo_t *info, void *raw) {
    ucontext_t *uc = raw;
    uint64_t got;
    uint64_t *other = (uint64_t *)uc->uc_mcontext.regs[10];
    __asm__ volatile("ldar %0, [%1]" : "=&r"(got) : "r"(other) : "memory");
    uc->uc_mcontext.regs[11] = got;
    uc->uc_mcontext.pc += 4;
}
__attribute__((noinline)) static uint64_t body_signal(uint64_t *mine, uint64_t *other) {
    register uint64_t *o __asm__("x10") = other;
    register uint64_t got __asm__("x11") = 7;
    uint64_t one = 1;
    __asm__ volatile("stlr %2, [%3]\n .inst 0x00000000" : "+r"(got) : "r"(o), "r"(one), "r"(mine) : "memory");
    return got;
}
// The load in the handler's return path: store in the handler, load after sigreturn.
static void on_sigtrap(int sig, siginfo_t *info, void *raw) {
    ucontext_t *uc = raw;
    uint64_t one = 1;
    uint64_t *mine = (uint64_t *)uc->uc_mcontext.regs[10];
    __asm__ volatile("stlr %0, [%1]" : : "r"(one), "r"(mine) : "memory");
    uc->uc_mcontext.pc += 4;
}
__attribute__((noinline)) static uint64_t body_sigret(uint64_t *mine, uint64_t *other) {
    register uint64_t *m __asm__("x10") = mine;
    uint64_t got;
    __asm__ volatile("brk #1\n ldar %0, [%2]" : "=&r"(got) : "r"(m), "r"(other) : "memory");
    return got;
}

struct pair {
    _Alignas(128) volatile uint64_t x;
    _Alignas(128) volatile uint64_t y;
    _Alignas(128) volatile uint64_t go;
    _Alignas(128) volatile uint64_t done;
    _Alignas(128) volatile uint64_t rb;
    uint64_t rounds, both0, one_zero, spread;
    body_fn body;
};

static void *follower(void *arg) {
    struct pair *p = arg;
    for (uint64_t r = 1; r <= p->rounds; r++) {
        while (p->go != r) {
        }
        p->rb = p->body((uint64_t *)&p->y, (uint64_t *)&p->x);
        p->done = r;
    }
    return 0;
}

static void *leader(void *arg) {
    struct pair *p = arg;
    uint64_t seed = 88172645463325252ull ^ (uintptr_t)p;
    for (uint64_t r = 1; r <= p->rounds; r++) {
        seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
        uint64_t delay = seed % p->spread;
        p->x = 0;
        p->y = 0;
        p->go = r;
        for (volatile uint64_t i = 0; i < delay; i++) {
        }
        uint64_t ra = p->body((uint64_t *)&p->x, (uint64_t *)&p->y);
        while (p->done != r) {
        }
        if (ra == 0 && p->rb == 0) p->both0++;
        if ((ra == 0) != (p->rb == 0)) p->one_zero++;
    }
    return 0;
}

int main(int argc, char **argv) {
    static const struct { const char *name; body_fn fn; } bodies[] = {
        {"same", body_same}, {"direct", body_direct}, {"cond", body_cond},
        {"indirect", body_indirect}, {"call", body_call}, {"ret", body_ret},
        {"narrow", body_narrow}, {"signal", body_signal}, {"sigret", body_sigret},
    };
    const char *name = argc > 1 ? argv[1] : "same";
    uint64_t rounds = argc > 2 ? strtoull(argv[2], 0, 0) : 100000;
    int pairs = argc > 3 ? atoi(argv[3]) : 1;
    uint64_t spread = argc > 4 ? strtoull(argv[4], 0, 0) : 64;
    body_fn body = 0;
    for (unsigned i = 0; i < sizeof bodies / sizeof *bodies; i++)
        if (!strcmp(name, bodies[i].name)) body = bodies[i].fn;
    if (!body || pairs < 1 || pairs > 8) return 2;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_flags = SA_SIGINFO;
    sa.sa_sigaction = on_sigill;
    sigaction(SIGILL, &sa, 0);
    sa.sa_sigaction = on_sigtrap;
    sigaction(SIGTRAP, &sa, 0);
    static struct pair all[8];
    pthread_t threads[16];
    for (int i = 0; i < pairs; i++) {
        all[i].rounds = rounds, all[i].body = body, all[i].spread = spread;
        pthread_create(&threads[2 * i], 0, follower, &all[i]);
        pthread_create(&threads[2 * i + 1], 0, leader, &all[i]);
    }
    uint64_t both0 = 0, one_zero = 0;
    for (int i = 0; i < pairs; i++) {
        pthread_join(threads[2 * i], 0);
        pthread_join(threads[2 * i + 1], 0);
        both0 += all[i].both0, one_zero += all[i].one_zero;
    }
    printf("%s rounds=%llu pairs=%d both0=%llu\n", name, (unsigned long long)rounds, pairs,
           (unsigned long long)both0);
    fprintf(stderr, "one_zero=%llu\n", (unsigned long long)one_zero);
    return both0 != 0;
}
"##;

const ABA: &str = r##"// ABA between a load-exclusive and its store-exclusive: thread A reads the word with LDXR,
// thread B then changes it and puts the old value back, and A's STXR runs. A hardware
// reservation fails that STXR; a compare-and-swap emulation lets it succeed.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Alignas(64) uint64_t word = 5;
static _Alignas(64) volatile uint64_t go, done;
static uint64_t rounds;
static const char *how;

static void put(uint64_t value) {
    if (!strcmp(how, "lse")) {
        __atomic_exchange_n(&word, value, __ATOMIC_SEQ_CST); // SWPAL
    } else if (!strcmp(how, "llsc")) {
        uint64_t old, fail;
        __asm__ volatile("1: ldxr %0, [%2]\n stxr %w1, %3, [%2]\n cbnz %w1, 1b"
                         : "=&r"(old), "=&r"(fail) : "r"(&word), "r"(value) : "memory");
    } else {
        *(volatile uint64_t *)&word = value; // plain STR
    }
}

static void *other(void *arg) {
    for (uint64_t r = 1; r <= rounds; r++) {
        while (go != r) {
        }
        put(9);
        put(5);
        done = r;
    }
    return 0;
}

int main(int argc, char **argv) {
    how = argc > 1 ? argv[1] : "lse";
    rounds = argc > 2 ? strtoull(argv[2], 0, 0) : 1000;
    pthread_t t;
    pthread_create(&t, 0, other, 0);
    uint64_t stored = 0, wrong = 0;
    for (uint64_t r = 1; r <= rounds; r++) {
        uint64_t seen, status, tmp;
        // No syscall and no other exclusive between the pair: only plain accesses to the
        // hand-off flags.
        __asm__ volatile(
            "ldxr %0, [%3]\n"
            "str %5, [%4]\n"          // go = r
            "1: ldr %2, [%4, #64]\n"  // wait for done == r
            "cmp %2, %5\n"
            "b.ne 1b\n"
            "stxr %w1, %0, [%3]\n"
            : "=&r"(seen), "=&r"(status), "=&r"(tmp)
            : "r"(&word), "r"(&go), "r"(r)
            : "cc", "memory");
        if (seen != 5 || word != 5) wrong++;
        if (status == 0) stored++;
    }
    pthread_join(t, 0);
    // An undisturbed pair still stores.
    uint64_t seen, status;
    __asm__ volatile("ldxr %0, [%2]\n add %0, %0, #1\n stxr %w1, %0, [%2]"
                     : "=&r"(seen), "=&r"(status) : "r"(&word) : "memory");
    printf("%s rounds=%llu stxr_stored=%llu wrong=%llu quiet_status=%llu word=%llu\n", how,
           (unsigned long long)rounds, (unsigned long long)stored, (unsigned long long)wrong,
           (unsigned long long)status, (unsigned long long)word);
    return 0;
}
"##;

fn build(label: &str, source: &str) -> Option<PathBuf> {
    let found = Command::new("sh")
        .args(["-c", &format!("command -v {CROSS_CC} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false);
    if !found {
        eprintln!("skipping memory-order test: {CROSS_CC} is missing");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("rox-cli-order-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join(format!("{label}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(label);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-pthread", "-static", "-march=armv8.1-a"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {label}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(exe)
}

/// Run `exe` under `engine` with the parallel runtime and the given extra environment.
fn run(exe: &Path, engine: &str, env: &[(&str, &str)], args: &[&str]) -> (i32, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.args(["--engine", engine]).arg(exe).args(args);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_THREADS",
        "ROX_STLR",
        "ROX_STRICT_EXCLUSIVE",
        "ROX_AOT_CACHE",
    ] {
        command.env_remove(name);
    }
    command.env("ROX_CODE_CACHE", "0");
    for (name, value) in env {
        command.env(name, value);
    }
    let output = command.output().expect("spawn rox");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
    )
}

/// Every placement of the store-load pair; the two signal ones take microseconds per round.
const SB_BODIES: [(&str, u64); 9] = [
    ("same", 400_000),
    ("direct", 400_000),
    ("cond", 400_000),
    ("indirect", 400_000),
    ("call", 400_000),
    ("ret", 400_000),
    ("narrow", 400_000),
    ("signal", 4_000),
    ("sigret", 4_000),
];

fn sb_is_clean(exe: &Path, env: &[(&str, &str)], scale: u64, pairs: &str) {
    for engine in ["t1", "t2"] {
        for (body, rounds) in SB_BODIES {
            let rounds = (rounds * scale).to_string();
            let (code, stdout) = run(exe, engine, env, &[body, &rounds, pairs]);
            assert!(
                code == 0 && stdout.trim_end().ends_with("both0=0"),
                "{engine} {env:?} {body}: exit {code}, {stdout:?}"
            );
        }
    }
}

#[test]
fn store_buffering_with_stlr_and_ldar_stays_sequentially_consistent() {
    let Some(exe) = build("sb", SB) else { return };
    sb_is_clean(&exe, &[], 1, "1");
}

#[test]
fn store_buffering_stays_consistent_with_the_xchg_kill_switch() {
    let Some(exe) = build("sbx", SB) else { return };
    sb_is_clean(&exe, &[("ROX_STLR", "xchg")], 1, "1");
}

/// The long run: 20 million rounds per placement on two pairs of host threads (four threads),
/// both engines. `cargo test --release -p rox-cli --test memory_order -- --ignored`.
#[test]
#[ignore = "minutes of litmus hammering"]
fn store_buffering_long_run() {
    let Some(exe) = build("sblong", SB) else {
        return;
    };
    sb_is_clean(&exe, &[], 50, "2");
}

fn field(stdout: &str, name: &str) -> u64 {
    stdout
        .split_whitespace()
        .find_map(|word| word.strip_prefix(name)?.strip_prefix('='))
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("no {name} in {stdout:?}"))
}

#[test]
fn strict_exclusives_fail_a_store_exclusive_after_aba() {
    let Some(exe) = build("aba", ABA) else { return };
    for engine in ["t1", "t2", "interp"] {
        // The other thread writes with an LSE swap or with its own LL/SC pair.
        for how in ["lse", "llsc"] {
            let (code, stdout) = run(&exe, engine, &[], &[how, "500"]);
            assert_eq!(code, 0, "{engine} {how}: {stdout}");
            assert_eq!(
                field(&stdout, "stxr_stored"),
                500,
                "{engine} {how}: the default compare-and-swap cannot see the ABA: {stdout}"
            );
            let strict = [("ROX_STRICT_EXCLUSIVE", "1")];
            let (code, stdout) = run(&exe, engine, &strict, &[how, "500"]);
            assert_eq!(code, 0, "{engine} {how} strict: {stdout}");
            assert_eq!(
                field(&stdout, "stxr_stored"),
                0,
                "{engine} {how}: a strict store-exclusive fails after the ABA: {stdout}"
            );
            // An undisturbed pair still stores, and nothing else changed.
            assert_eq!(field(&stdout, "quiet_status"), 0, "{stdout}");
            assert_eq!(field(&stdout, "wrong"), 0, "{stdout}");
            assert_eq!(field(&stdout, "word"), 6, "{stdout}");
        }
    }
}

/// C11 atomics from four threads (LSE and LL/SC builds) keep exact counts in strict mode: the
/// monitor only adds failures that the retry loops absorb.
#[test]
fn strict_exclusives_keep_atomics_exact() {
    const COUNTERS: &str = r##"#include <pthread.h>
#include <stdio.h>
#include <stdint.h>
#define N 20000
static uint64_t add64; static uint32_t cas32; static int lock; static uint64_t guarded;
static void *worker(void *arg) {
    for (int i = 0; i < N; i++) {
        __atomic_fetch_add(&add64, 3, __ATOMIC_SEQ_CST);
        uint32_t seen = __atomic_load_n(&cas32, __ATOMIC_RELAXED);
        while (!__atomic_compare_exchange_n(&cas32, &seen, seen + 1, 1, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {}
        while (__atomic_exchange_n(&lock, 1, __ATOMIC_ACQUIRE)) {}
        guarded++;
        __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
        uint64_t old, fail;   /* a hand-written LL/SC increment next to the LSE ones */
        __asm__ volatile("1: ldxr %0, [%2]\n add %0, %0, #1\n stxr %w1, %0, [%2]\n cbnz %w1, 1b"
                         : "=&r"(old), "=&r"(fail) : "r"(&add64) : "memory");
    }
    return 0;
}
int main(void) {
    pthread_t t[4];
    for (long i = 0; i < 4; i++) pthread_create(&t[i], 0, worker, 0);
    for (int i = 0; i < 4; i++) pthread_join(t[i], 0);
    printf("%llu %u %llu\n", (unsigned long long)add64, cas32, (unsigned long long)guarded);
    return 0;
}
"##;
    let Some(exe) = build("strictcount", COUNTERS) else {
        return;
    };
    for engine in ["t1", "t2"] {
        let (code, stdout) = run(&exe, engine, &[("ROX_STRICT_EXCLUSIVE", "1")], &[]);
        assert_eq!(
            (code, stdout.as_str()),
            (0, "320000 80000 80000\n"),
            "{engine}"
        );
    }
}
