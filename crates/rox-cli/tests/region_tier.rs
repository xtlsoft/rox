//! Region tier-up (`ROX_T2=1`) safety tests: a guest fault inside a promoted loop,
//! self-modifying code written into a non-head range of a promoted region, inlined calls, and
//! function regions (recursion, a return to an unexpected `x30`, a fault, SMC and a `longjmp`
//! past the region).
//!
//! Each guest runs under T0 (the reference) and the new T2; stdout must agree, and the T2 run
//! must have promoted at least one region, otherwise the test would pass vacuously. A missing
//! cross compiler skips the test, like the other cross-compiled CLI tests.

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

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-region-{label}-{}", std::process::id()));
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
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn run(exe: &Path, t2: bool) -> (String, String, i32) {
    run_with(exe, t2, &[])
}

fn run_with(exe: &Path, t2: bool, extra: &[(&str, &str)]) -> (String, String, i32) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    command.arg("run").arg(exe);
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_T2_LEGACY",
        "ROX_T2_STATS",
        "ROX_JIT_VERBOSE",
        "ROX_T2_FUNC",
    ] {
        command.env_remove(name);
    }
    if !t2 {
        command.env("ROX_ENGINE", "interp");
    } else {
        command.env("ROX_T2", "1").env("ROX_T2_STATS", "1");
        for (name, value) in extra {
            command.env(name, value);
        }
    }
    let out = command.output().expect("spawn rox");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code().unwrap_or(-1),
    )
}

/// Compile `source`, run it under T0 and the new T2, and compare. Returns the T2 stdout.
fn differential(name: &str, source: &str) -> Option<String> {
    differential_with(name, source, &[])
}

/// [`differential`] with extra environment for the T2 run.
fn differential_with(name: &str, source: &str, extra: &[(&str, &str)]) -> Option<String> {
    if !have(CROSS_CC) {
        eprintln!("skipping {name}: {CROSS_CC} is missing");
        return None;
    }
    let dir = scratch(name);
    let exe = compile(&dir, name, source);
    let (t0_out, _, t0_code) = run(&exe, false);
    let (t2_out, t2_err, t2_code) = run_with(&exe, true, extra);
    assert_eq!(t0_code, 0, "T0 failed: {t0_out}");
    assert_eq!(t2_code, t0_code, "T2 exit differs; stderr: {t2_err}");
    assert_eq!(
        t2_out, t0_out,
        "T2 output differs from T0; stderr: {t2_err}"
    );
    let promoted: u64 = t2_err
        .split("promoted=")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    assert!(promoted >= 1, "no region was promoted; stderr: {t2_err}");
    let _ = std::fs::remove_dir_all(&dir);
    Some(t2_out)
}

/// [`differential`], and the T2 run must have inlined at least one call into a region.
fn differential_inlined(name: &str, source: &str) -> Option<String> {
    if !have(CROSS_CC) {
        eprintln!("skipping {name}: {CROSS_CC} is missing");
        return None;
    }
    let dir = scratch(&format!("{name}-probe"));
    let exe = compile(&dir, name, source);
    let (_, t2_err, _) = run(&exe, true);
    let inlined: u64 = t2_err
        .split("inlined=")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    assert!(inlined >= 1, "no call was inlined; stderr: {t2_err}");
    let _ = std::fs::remove_dir_all(&dir);
    differential(name, source)
}

/// A hot loop is promoted, then reads a PROT_NONE page: the SIGSEGV handler must see the
/// state of the faulting iteration, exactly as T0 does.
#[test]
fn fault_inside_a_promoted_loop() {
    let source = r#"
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
static sigjmp_buf jb;
static volatile unsigned long progress;
static void handler(int s) { (void)s; siglongjmp(jb, 1); }
int main(void) {
    unsigned long *good = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    unsigned long *bad = mmap(0, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    good[0] = 3;
    struct sigaction sa = {0};
    sa.sa_handler = handler;
    sigaction(SIGSEGV, &sa, 0);
    unsigned long s = 0;
    if (!sigsetjmp(jb, 1)) {
        for (unsigned long i = 0; i < 9000000; i++) {
            const unsigned long *p = i < 6000000 ? good : bad;
            if (i & 1) {
                __asm__ volatile("");
                s += *p + i;
            } else {
                __asm__ volatile("");
                s ^= *p + 3 * i;
            }
            progress = s;
        }
    }
    printf("fault progress=%lu\n", progress);
    return 0;
}
"#;
    if let Some(out) = differential("fault_loop", source) {
        assert!(out.contains("fault progress="), "{out}");
    }
}

/// A promoted loop spanning two non-contiguous ranges of a code page the guest rewrites:
/// the write goes to the range that does not hold the head, then `IC IVAU` flushes it.
#[test]
fn smc_into_a_non_head_range_of_a_region() {
    let source = r#"
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
typedef unsigned long (*fn_t)(unsigned long);
int main(void) {
    /* 0: mov x2,#0  4: add x2,x2,#1  8: b 0x10  c: junk  10: add x2,x2,#2
       14: subs x0,x0,#1  18: b.ne 4  1c: mov x0,x2  20: ret */
    unsigned int code[9] = {0xd2800002, 0x91000442, 0x14000002, 0xd2801bc2, 0x91000842,
                            0xf1000400, 0x54ffff61, 0xaa0203e0, 0xd65f03c0};
    unsigned int *page = mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memcpy(page, code, sizeof code);
    __builtin___clear_cache((char *)page, (char *)page + sizeof code);
    fn_t f = (fn_t)page;
    printf("first=%lu\n", f(3000000));
    page[4] = 0x91001442; /* add x2,x2,#5 in the second block */
    __builtin___clear_cache((char *)page, (char *)page + sizeof code);
    printf("second=%lu\n", f(3000000));
    return 0;
}
"#;
    if let Some(out) = differential("smc_region", source) {
        assert!(
            out.contains("first=9000000") && out.contains("second=18000000"),
            "{out}"
        );
    }
}

/// A hot loop calls a small leaf: the callee is inlined into the region (its `RET` guarded
/// against the call's continuation) and the results must match T0.
#[test]
fn leaf_call_inlined_into_a_loop() {
    let source = r#"
#include <stdio.h>
__attribute__((noinline, noclone)) static unsigned long mix(unsigned long a, unsigned long b) {
    __asm__ volatile("");
    return (a ^ (b << 3)) + (a >> 5);
}
int main(void) {
    unsigned long s = 1, t = 7;
    for (unsigned long i = 0; i < 6000000; i++) {
        s = mix(s, i) + t;
        t ^= s >> 7;
    }
    printf("inline s=%lu t=%lu\n", s, t);
    return 0;
}
"#;
    if let Some(out) = differential_inlined("inline_leaf", source) {
        assert!(out.contains("inline s="), "{out}");
    }
}

/// The inlined callee sometimes returns somewhere else (it rewrites x30): the guard on its
/// `RET` must miss and leave the region through the ordinary return path.
#[test]
fn inlined_callee_returning_elsewhere() {
    let source = r#"
#include <stdio.h>
unsigned long leaf(unsigned long x, unsigned long sel);
__asm__(".text\n.global leaf\n.type leaf,%function\n"
        "leaf:\n add x0, x0, #3\n mov x9, x30\n adr x10, 2f\n cmp x1, #0\n"
        " csel x30, x10, x30, ne\n ret\n"
        "2:\n add x0, x0, #1000\n br x9\n");
int main(void) {
    unsigned long s = 0;
    for (unsigned long i = 0; i < 6000000; i++) {
        s = leaf(s, i > 4000000 && (i & 1023) == 0) ^ (i << 1);
    }
    printf("elsewhere s=%lu\n", s);
    return 0;
}
"#;
    if let Some(out) = differential_inlined("inline_x30", source) {
        assert!(out.contains("elsewhere s="), "{out}");
    }
}

/// A fault inside an inlined callee: the handler must see the state of the faulting call.
#[test]
fn fault_inside_an_inlined_callee() {
    let source = r#"
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
static sigjmp_buf jb;
static volatile unsigned long progress;
static void handler(int s) { (void)s; siglongjmp(jb, 1); }
__attribute__((noinline, noclone)) static unsigned long get(const unsigned long *p, unsigned long i) {
    __asm__ volatile("");
    return *p + (i ^ (i >> 3));
}
int main(void) {
    unsigned long *good = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    unsigned long *bad = mmap(0, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    good[0] = 3;
    struct sigaction sa = {0};
    sa.sa_handler = handler;
    sigaction(SIGSEGV, &sa, 0);
    unsigned long s = 0;
    if (!sigsetjmp(jb, 1)) {
        for (unsigned long i = 0; i < 9000000; i++) {
            const unsigned long *p = i < 6000000 ? good : bad;
            s = s * 3 + get(p, i);
            progress = s;
        }
    }
    printf("inline fault progress=%lu\n", progress);
    return 0;
}
"#;
    if let Some(out) = differential_inlined("inline_fault", source) {
        assert!(out.contains("inline fault progress="), "{out}");
    }
}

/// [`differential`] under `mode` (`ROX_T2_FUNC`: "1" is the default, recursive functions only;
/// "all" seeds every hot block), and the T2 run must have promoted a function region.
fn differential_func(name: &str, source: &str, mode: &str) -> Option<String> {
    if !have(CROSS_CC) {
        eprintln!("skipping {name}: {CROSS_CC} is missing");
        return None;
    }
    let extra = [("ROX_T2_FUNC", mode)];
    let dir = scratch(&format!("{name}-probe"));
    let exe = compile(&dir, name, source);
    let (_, t2_err, _) = run_with(&exe, true, &extra);
    let funcs: u64 = t2_err
        .split("funcs=")
        .nth(1)
        .and_then(|rest| rest.split('/').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    assert!(funcs >= 1, "no function region; stderr: {t2_err}");
    let _ = std::fs::remove_dir_all(&dir);
    differential_with(name, source, &extra)
}

/// A recursive function becomes a function region that calls its own entry: every level is a
/// paired host call of the region's body entry and returns through the paired `RET`.
#[test]
fn recursive_function_region() {
    let source = r#"
#include <stdio.h>
__attribute__((noinline)) static unsigned long fib(unsigned n) {
    return n < 2 ? n : fib(n - 1) + fib(n - 2);
}
int main(void) {
    unsigned long s = 0;
    for (unsigned r = 0; r < 3; r++) s = s * 31 + fib(27 + r);
    printf("fib=%lu\n", s);
    return 0;
}
"#;
    if let Some(out) = differential_func("func_recursion", source, "1") {
        assert!(out.contains("fib="), "{out}");
    }
}

/// A hot function (reached through `BLR`, so no loop region absorbs it) that now and then
/// returns to a different address than its caller's link: the region's paired `RET` must
/// take the slow path with every register it keeps in a region home written back.
#[test]
fn function_region_returning_to_an_unexpected_link() {
    let source = r#"
#include <stdio.h>
unsigned long driver(unsigned long n);
__asm__(
    ".text\n.global driver\n.type driver,%function\ndriver:\n"
    " stp x29,x30,[sp,#-48]!\n stp x19,x20,[sp,#16]\n str x21,[sp,#32]\n"
    " mov x19,x0\n mov x20,#0\n adr x21,hotfn\n"
    "1: mov x0,x19\n blr x21\n"
    "2: add x20,x20,x0\n add x20,x20,x9\n subs x19,x19,#1\n b.ne 1b\n"
    " mov x0,x20\n ldr x21,[sp,#32]\n ldp x19,x20,[sp,#16]\n ldp x29,x30,[sp],#48\n ret\n"
    "3: add x20,x20,#1000\n eor x20,x20,x10\n b 2b\n"
    "hotfn:\n mov x9,x0\n add x10,x9,x9,lsl #1\n eor x11,x10,x9,lsr #3\n add x9,x11,x10\n"
    " add x10,x9,x11\n eor x11,x10,x9\n add x9,x9,x11\n add x10,x10,x9\n and x0,x10,#0xff\n"
    " tst x19,#0x3ff\n b.ne 4f\n adr x30,3b\n4: ret\n");
int main(void) {
    printf("link=%lu\n", driver(4000000));
    return 0;
}
"#;
    if let Some(out) = differential_func("func_link", source, "all") {
        assert!(out.contains("link="), "{out}");
    }
}

/// A hot function is promoted, then faults on a PROT_NONE page: the handler must see the
/// registers the region keeps in homes exactly as T0 has them at the faulting load.
#[test]
fn fault_inside_a_function_region() {
    let source = r#"
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#include <ucontext.h>
static sigjmp_buf jb;
static volatile unsigned long seen[4];
unsigned long hotfn(const unsigned long *p, unsigned long a);
__asm__(
    ".text\n.global hotfn\n.type hotfn,%function\nhotfn:\n"
    " add x9,x1,x1\n add x10,x9,#3\n eor x11,x10,x9\n add x9,x9,x11\n add x10,x10,x9\n"
    " cbz x1,1f\n add x11,x11,#1\n"
    "1: ldr x12,[x0]\n add x11,x11,x12\n add x9,x9,x11\n add x0,x9,x10\n ret\n");
static void handler(int s, siginfo_t *info, void *raw) {
    ucontext_t *uc = raw;
    (void)s;
    (void)info;
    for (int i = 0; i < 4; i++) seen[i] = uc->uc_mcontext.regs[9 + i];
    siglongjmp(jb, 1);
}
int main(void) {
    unsigned long *good = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    unsigned long *bad = mmap(0, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    good[0] = 3;
    struct sigaction sa = {0};
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0);
    unsigned long (*volatile f)(const unsigned long *, unsigned long) = hotfn;
    unsigned long s = 0;
    if (!sigsetjmp(jb, 1)) {
        for (unsigned long i = 0; i < 6000000; i++) s += f(i < 4000000 ? good : bad, i);
    }
    printf("fault sum=%lu x9=%lu x10=%lu x11=%lu\n", s, seen[0], seen[1], seen[2]);
    return 0;
}
"#;
    if let Some(out) = differential_func("func_fault", source, "all") {
        assert!(out.contains("x9=8000003 x10=16000006 x11=4"), "{out}");
    }
}

/// A function region over two blocks of a code page the guest rewrites: the write goes to the
/// block that does not hold the entry.
#[test]
fn smc_into_a_function_region() {
    let source = r#"
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
typedef unsigned long (*fn_t)(unsigned long, unsigned long);
static unsigned long run(fn_t f) {
    fn_t volatile g = f;
    unsigned long s = 0;
    for (unsigned long i = 0; i < 3000000; i++) s += g(i, 1);
    return s;
}
int main(void) {
    /* 0: mov x9,x0  4: add x9,x9,x9  8: add x9,x9,x9  c: add x9,x9,#1  10: cbz x1,0x18
       14: add x9,x9,#2  18: add x9,x9,#3  1c: mov x0,x9  20: ret */
    unsigned int code[9] = {0xaa0003e9, 0x8b090129, 0x8b090129, 0x91000529, 0xb4000041,
                            0x91000929, 0x91000d29, 0xaa0903e0, 0xd65f03c0};
    unsigned int *page = mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memcpy(page, code, sizeof code);
    __builtin___clear_cache((char *)page, (char *)page + sizeof code);
    printf("first=%lu\n", run((fn_t)page));
    page[6] = 0x91001529; /* add x9,x9,#5 in the join block */
    __builtin___clear_cache((char *)page, (char *)page + sizeof code);
    printf("second=%lu\n", run((fn_t)page));
    return 0;
}
"#;
    if let Some(out) = differential_func("func_smc", source, "all") {
        // sum of 4i + 6, then of 4i + 8, over i < 3000000
        assert!(
            out.contains("first=18000012000000") && out.contains("second=18000018000000"),
            "{out}"
        );
    }
}

/// A recursive function region that is left by `longjmp` from several levels down: the host
/// frames of its paired calls are abandoned, over and over.
#[test]
fn longjmp_past_a_function_region() {
    let source = r#"
#include <setjmp.h>
#include <stdio.h>
static jmp_buf jb;
static volatile unsigned long acc;
__attribute__((noinline)) static unsigned long deep(unsigned long n, unsigned long a) {
    unsigned long x = a * 2654435761u + n;
    x ^= x >> 13;
    x *= 5;
    x += n;
    if (n == 0) {
        acc += x;
        longjmp(jb, 1);
    }
    return deep(n - 1, x) + (x ^ n);
}
int main(void) {
    for (unsigned long i = 0; i < 400000; i++) {
        if (!setjmp(jb)) acc ^= deep(6 + (i & 3), i);
    }
    printf("unwound=%lu\n", acc);
    return 0;
}
"#;
    if let Some(out) = differential_func("func_longjmp", source, "all") {
        assert!(out.contains("unwound="), "{out}");
    }
}

/// A program whose hot loop only starts after a first, fruitless window (an
/// interpreter-shaped dispatch phase that no region pays for): a later phase re-arms the
/// profile and its loop is promoted. The loop makes only three trips per entry, but each trip
/// runs a long body, so it is judged by its work per entry, not its trip count.
#[test]
fn a_later_phase_low_trip_loop_is_promoted() {
    let source = r#"
#include <stdio.h>
static volatile unsigned long sink;
__attribute__((noinline)) static unsigned long dispatch(unsigned long n) {
    unsigned long a = 1, op = 0;
    for (unsigned long i = 0; i < n; i++) {
        switch (op) {
        case 0: a += i; op = 3; break;
        case 1: a ^= a >> 3; op = 5; break;
        case 2: a *= 7; op = 1; break;
        case 3: a -= i >> 1; op = 6; break;
        case 4: a += 13; op = 2; break;
        case 5: a ^= i; op = 4; break;
        case 6: a = a * 3 + 1; op = 7; break;
        default: a >>= 1; op = 0; break;
        }
    }
    return a;
}
#define MIX(x, k) x = (x ^ (x >> 7)) * 0x9e3779b97f4a7c15ul + (k); x ^= x << 11; x += x >> 5;
__attribute__((noinline)) static unsigned long kernel(const unsigned long *v, unsigned long n) {
    unsigned long h = n;
    for (unsigned long j = 0; j < n; j++) {
        unsigned long x = v[j];
        MIX(x, 1) MIX(x, 2) MIX(x, 3) MIX(x, 4) MIX(x, 5) MIX(x, 6) MIX(x, 7) MIX(x, 8)
        MIX(x, 9) MIX(x, 10) MIX(x, 11) MIX(x, 12)
        h = (h ^ x) * 31 + j;
    }
    return h;
}
int main(void) {
    sink = dispatch(4000000);
    unsigned long v[3] = {1, 2, 3}, s = 0;
    unsigned long (*volatile k)(const unsigned long *, unsigned long) = kernel;
    for (unsigned long i = 0; i < 400000; i++) {
        v[i % 3] += i;
        s += k(v, 3);
    }
    printf("phase=%lu %lu\n", sink, s);
    return 0;
}
"#;
    if let Some(out) = differential("phase_low_trip", source) {
        assert!(out.contains("phase="), "{out}");
    }
}
