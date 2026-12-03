//! Guest-register homes under faults and signals (the register-allocation workstream).
//!
//! The link register lives in a host register (`rsi`) in every translated block, and a region
//! lends that register and every other free one to the hottest guest registers of a loop. The
//! guests here keep fourteen registers and x30 live in one hand-written loop and then
//!
//! * fault in the middle of it, with a handler that reports the registers of the faulting
//!   instruction from the signal frame (every dirty home must have been written back);
//! * take asynchronous timer signals whose handler *changes* a register of the interrupted
//!   loop in the signal frame (the loop must continue with the value `sigreturn` installs,
//!   not with a stale home);
//! * call through the link register while it is live in its home.
//!
//! Each guest runs on the interpreter (the reference), T1 and T2, in both thread modes.

use std::path::{Path, PathBuf};
use std::process::Command;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn compile(name: &str, source: &str) -> Option<(PathBuf, PathBuf)> {
    if !have(CROSS_CC) {
        eprintln!("skipping {name}: {CROSS_CC} is missing");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("rox-cli-homes-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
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
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some((dir, exe))
}

fn run(exe: &Path, engine: &str, threads: &str) -> (String, String, i32) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.arg("run").arg(exe);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_T2_LEGACY",
        "ROX_JIT_VERBOSE",
        "ROX_T2_FUNC",
    ] {
        command.env_remove(name);
    }
    command
        .env("ROX_ENGINE", engine)
        .env("ROX_THREADS", threads)
        .env("ROX_CODE_CACHE", "0")
        .env("ROX_T2_STATS", "1");
    let out = command.output().expect("spawn rox");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code().unwrap_or(-1),
    )
}

/// Run on the interpreter, T1 and T2 in both thread modes; every run must print what the
/// interpreter prints. Returns that output and whether a T2 run promoted a region.
fn differential(name: &str, source: &str) -> Option<(String, bool)> {
    let (dir, exe) = compile(name, source)?;
    let (reference, _, code) = run(&exe, "interp", "coop");
    assert_eq!(code, 0, "interpreter failed: {reference}");
    let mut promoted = false;
    for engine in ["t1", "t2"] {
        for threads in ["parallel", "coop"] {
            let (out, err, code) = run(&exe, engine, threads);
            assert_eq!(code, 0, "{engine}/{threads} failed; stderr: {err}");
            assert_eq!(
                out, reference,
                "{engine}/{threads} differs from the interpreter; stderr: {err}"
            );
            if engine == "t2" {
                promoted |= err
                    .split("promoted=")
                    .nth(1)
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|n| n.parse::<u64>().ok())
                    .is_some_and(|n| n >= 1);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Some((reference, promoted))
}

/// The loop every guest shares: `wide(p, n, out)` keeps x5..x17 and x30 live across the back
/// edge (more registers than the host has homes for), reads `p[0]` every iteration and leaves
/// when x21 becomes nonzero or the count runs out. The if/else on the counter keeps the body
/// from being one T1 self-loop block, so the profile window counts its iterations and the
/// loop is promoted.
const WIDE: &str = r#"
unsigned long wide(const unsigned long *p, unsigned long n, unsigned long *out);
__asm__(
    ".text\n.global wide\n.type wide,%function\nwide:\n"
    " stp x29,x30,[sp,#-48]!\n stp x21,x22,[sp,#16]\n str x23,[sp,#32]\n"
    " mov x21,#0\n mov x22,#0\n mov x23,#0\n"
    " mov x5,#1\n mov x6,#2\n mov x7,#3\n mov x8,#4\n mov x9,#5\n mov x10,#6\n"
    " mov x11,#7\n mov x12,#8\n mov x13,#9\n mov x14,#10\n mov x15,#11\n mov x16,#12\n"
    " mov x17,#13\n mov x30,#14\n"
    "1: ldr x3,[x0]\n"
    " add x5,x5,x3\n add x6,x6,x5\n eor x7,x7,x6\n add x8,x8,x7\n add x9,x9,x8,lsr #3\n"
    " eor x10,x10,x9\n add x11,x11,x10\n add x12,x12,x11,lsr #5\n eor x13,x13,x12\n"
    " add x14,x14,x13\n add x15,x15,x14,lsr #7\n eor x16,x16,x15\n add x17,x17,x16\n"
    " add x30,x30,x17,lsr #9\n"
    " add x22,x22,#1\n add x23,x23,#3\n"
    " tbz x22,#0,3f\n add x16,x16,#1\n b 4f\n3: eor x16,x16,#6\n4:\n"
    " cbnz x21,2f\n"
    " cmp x22,x1\n b.ne 1b\n"
    "2: stp x5,x6,[x2]\n stp x7,x8,[x2,#16]\n stp x9,x10,[x2,#32]\n stp x11,x12,[x2,#48]\n"
    " stp x13,x14,[x2,#64]\n stp x15,x16,[x2,#80]\n stp x17,x30,[x2,#96]\n"
    " stp x22,x23,[x2,#112]\n str x21,[x2,#128]\n"
    " mov x0,x22\n"
    " ldp x21,x22,[sp,#16]\n ldr x23,[sp,#32]\n ldp x29,x30,[sp],#48\n ret\n");
static unsigned long fold(const unsigned long *v, int n) {
    unsigned long h = 1469598103934665603ul;
    for (int i = 0; i < n; i++) h = (h ^ v[i]) * 1099511628211ul;
    return h;
}
"#;

/// A fault in the middle of the loop, after it became hot: the handler reports x5..x17, x30
/// and the counters of the faulting iteration from the signal frame.
#[test]
fn a_fault_with_many_dirty_homes_reports_the_faulting_iteration() {
    let source = format!(
        r#"
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#include <ucontext.h>
{WIDE}
static sigjmp_buf jb;
static volatile unsigned long seen[31], fault_pc_delta;
static void handler(int s, siginfo_t *info, void *raw) {{
    ucontext_t *uc = raw;
    (void)s;
    for (int i = 0; i < 31; i++) seen[i] = uc->uc_mcontext.regs[i];
    fault_pc_delta = uc->uc_mcontext.pc - (unsigned long)wide;
    (void)info;
    siglongjmp(jb, 1);
}}
int main(void) {{
    unsigned long *good = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    unsigned long out[17] = {{0}};
    good[0] = 3;
    struct sigaction sa = {{0}};
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0);
    unsigned long (*volatile f)(const unsigned long *, unsigned long, unsigned long *) = wide;
    /* Warm up: the loop is promoted long before the faulting call. */
    for (int round = 0; round < 40; round++) f(good, 100000, out);
    printf("warm %lu %lx\n", out[14], fold(out, 17));
    /* The page disappears under the loop: the load at its head faults in iteration 0. */
    mprotect(good, 4096, PROT_NONE);
    if (!sigsetjmp(jb, 1)) {{
        f(good, 100000, out);
        printf("no fault\n");
    }}
    unsigned long live[16];
    for (int i = 0; i < 13; i++) live[i] = seen[5 + i];
    live[13] = seen[30]; live[14] = seen[22]; live[15] = seen[23];
    printf("fault pc+%lu x5=%lu x17=%lu x30=%lu x21=%lu x22=%lu x23=%lu fold=%lx\n",
           fault_pc_delta, seen[5], seen[17], seen[30], seen[21], seen[22], seen[23],
           fold(live, 16));
    return 0;
}}
"#
    );
    if let Some((out, promoted)) = differential("fault", &source) {
        assert!(
            out.contains("x5=1 x17=13 x30=14 x21=0 x22=0 x23=0"),
            "{out}"
        );
        assert!(promoted, "the loop was not promoted to a region");
    }
}

/// A fault many iterations into a hot run of the loop (the pointer walks off its page), so the
/// homes hold values the loop itself computed.
#[test]
fn a_fault_deep_in_a_hot_loop_writes_every_home_back() {
    let source = r#"
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#include <ucontext.h>
unsigned long walk(const unsigned long *p, unsigned long n);
__asm__(
    ".text\n.global walk\n.type walk,%function\nwalk:\n"
    " stp x29,x30,[sp,#-16]!\n"
    " mov x5,#1\n mov x6,#2\n mov x7,#3\n mov x8,#4\n mov x9,#5\n mov x10,#6\n"
    " mov x11,#7\n mov x12,#8\n mov x13,#9\n mov x14,#10\n mov x15,#11\n mov x16,#12\n"
    " mov x17,#13\n mov x30,#14\n"
    "1: ldr x3,[x0],#8\n"
    " add x5,x5,x3\n add x6,x6,x5\n eor x7,x7,x6\n add x8,x8,x7\n add x9,x9,x8,lsr #3\n"
    " eor x10,x10,x9\n add x11,x11,x10\n add x12,x12,x11,lsr #5\n eor x13,x13,x12\n"
    " add x14,x14,x13\n add x15,x15,x14,lsr #7\n eor x16,x16,x15\n add x17,x17,x16\n"
    " add x30,x30,x17,lsr #9\n"
    " tbz x1,#0,3f\n add x16,x16,#1\n b 4f\n3: eor x16,x16,#6\n4:\n"
    " subs x1,x1,#1\n b.ne 1b\n"
    " add x0,x5,x30\n add x0,x0,x17\n"
    " ldp x29,x30,[sp],#16\n ret\n");
static sigjmp_buf jb;
static volatile unsigned long seen[31];
static void handler(int s, siginfo_t *info, void *raw) {
    ucontext_t *uc = raw;
    (void)s;
    (void)info;
    for (int i = 0; i < 31; i++) seen[i] = uc->uc_mcontext.regs[i];
    siglongjmp(jb, 1);
}
int main(void) {
    enum { WORDS = 1 << 16 };
    unsigned long *buf = mmap(0, WORDS * 8 + 4096, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect((char *)buf + WORDS * 8, 4096, PROT_NONE);
    for (unsigned long i = 0; i < WORDS; i++) buf[i] = i * 2654435761ul + 7;
    struct sigaction sa = {0};
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0);
    unsigned long (*volatile f)(const unsigned long *, unsigned long) = walk;
    unsigned long s = 0;
    for (int round = 0; round < 60; round++) s += f(buf, WORDS);
    printf("warm %lx\n", s);
    if (!sigsetjmp(jb, 1)) {
        s += f(buf + 100, WORDS);
        printf("no fault\n");
    }
    unsigned long h = 1469598103934665603ul;
    for (int i = 5; i <= 17; i++) h = (h ^ seen[i]) * 1099511628211ul;
    h = (h ^ seen[30]) * 1099511628211ul;
    printf("fault x0-end=%ld x1=%lu x5=%lx x17=%lx x30=%lx fold=%lx\n",
           (long)(seen[0] - (unsigned long)(buf + WORDS)), seen[1], seen[5], seen[17], seen[30], h);
    return 0;
}
"#;
    if let Some((out, promoted)) = differential("deepfault", source) {
        assert!(out.contains("fault x0-end=0 x1=100 "), "{out}");
        assert!(promoted, "the loop was not promoted to a region");
    }
}

/// Timer signals interrupt the loop; the handler raises x21 in the interrupted frame, which is
/// the loop's exit condition. The loop only ends if the value `sigreturn` installs reaches the
/// register the translated loop reads, and its counters must still be consistent.
#[test]
fn a_signal_that_rewrites_a_register_of_a_hot_loop_is_seen_by_the_loop() {
    let source = format!(
        r#"
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <ucontext.h>
{WIDE}
static volatile unsigned long hits, bad;
static void handler(int s, siginfo_t *info, void *raw) {{
    ucontext_t *uc = raw;
    (void)s;
    (void)info;
    unsigned long pc = uc->uc_mcontext.pc;
    /* Only when the signal landed inside the loop (instructions 20..43 of `wide`). */
    if (pc >= (unsigned long)wide + 20 * 4 && pc < (unsigned long)wide + 44 * 4) {{
        unsigned long x22 = uc->uc_mcontext.regs[22], x23 = uc->uc_mcontext.regs[23];
        /* x23 is 3 * x22 except between the two adds. */
        if (x23 != 3 * x22 && x23 + 3 != 3 * x22) bad++;
        hits++;
        if (hits % 4 == 0) uc->uc_mcontext.regs[21] = hits;
    }}
}}
int main(void) {{
    static unsigned long word = 3;
    unsigned long out[17];
    struct sigaction sa = {{0}};
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGALRM, &sa, 0);
    unsigned long (*volatile f)(const unsigned long *, unsigned long, unsigned long *) = wide;
    /* Warm up without signals, so the loop is a region when they start. */
    for (int round = 0; round < 3; round++) f(&word, 1500000, out);
    struct itimerval it = {{{{0, 500}}, {{0, 500}}}};
    setitimer(ITIMER_REAL, &it, 0);
    int stopped = 0, consistent = 0;
    for (int round = 0; round < 12; round++) {{
        memset(out, 0, sizeof out);
        /* Far more iterations than a run needs: only the handler ends the loop. */
        unsigned long n = f(&word, ~0ul, out);
        stopped += out[16] != 0 && out[16] % 4 == 0;
        consistent += out[15] == 3 * out[14] && n == out[14];
    }}
    memset(&it, 0, sizeof it);
    setitimer(ITIMER_REAL, &it, 0);
    printf("stopped=%d consistent=%d bad=%lu\n", stopped, consistent, bad);
    return 0;
}}
"#
    );
    if let Some((out, promoted)) = differential("sigreg", &source) {
        assert_eq!(out, "stopped=12 consistent=12 bad=0\n");
        assert!(promoted, "the loop was not promoted to a region");
    }
}
