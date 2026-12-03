//! SVE discovery/configuration and signal-frame tests against qemu and the aarch64 sysroot.
//!
//! The guests are dynamically linked, compiled with -march=armv8-a+sve, and report
//! getauxval(AT_HWCAP), PR_SVE_GET_VL, PR_SVE_SET_VL, svcntb(), Z/P/FFR values and the
//! sve_context found in an rt_sigframe. qemu is the reference; rox runs the same image with
//! RunOptions::sve() or an explicit vector length. A baseline test checks that SVE stays hidden
//! from auxv and prctl while T0 still executes the loop (execution is not persona-gated).
//!
//! qemu-aarch64 8.2 quirks this file accounts for:
//! * `-cpu max` includes SME, so qemu always appends a za_context record after sve_context;
//!   the guests walk records by magic and ignore it.
//! * `PR_SVE_SET_VL` accepts 0 and lengths above 256 bytes (clamping them to 16/256), while
//!   the kernel rejects both; rox follows the kernel, so the differential guest only compares
//!   lengths and malformed values on which the two agree.
//! * qemu does not implement PR_SVE_VL_INHERIT or PR_SVE_SET_VL_ONEXEC; those rules are unit
//!   tested against rox's ProcessState contract instead.
//! * `rt_sigreturn` rejects an sve_context.vl that differs from the thread's current VL, so
//!   the VL-changing and nested-handler cases are checked against rox's own contract.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use rox_linux_user::{RunOptions, run_static_with};

/// `ROX_SVE_VL` is process-global, so the tests that read or set it serialise the rox runs.
static ENV_LOCK: Mutex<()> = Mutex::new(());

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
        eprintln!(
            "skipping SVE guest: guest sysroot {SYSROOT} is missing; \
             install gcc-aarch64-linux-gnu and libc6-dev-arm64-cross"
        );
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping SVE guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping SVE guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-sve-{label}-{}", std::process::id()));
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
        .args(["-O2", "-fno-tree-vectorize", "-march=armv8-a+sve"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn qemu(image: &Path) -> (Vec<u8>, i32) {
    qemu_vl(image, 32)
}

/// Run the qemu reference with a default vector length in bytes.
fn qemu_vl(image: &Path, vl_bytes: u32) -> (Vec<u8>, i32) {
    qemu_vl_args(image, vl_bytes, &[])
}

fn qemu_vl_args(image: &Path, vl_bytes: u32, args: &[&str]) -> (Vec<u8>, i32) {
    let output = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .args([
            "-cpu",
            &format!("max,sve=on,sve-default-vector-length={vl_bytes}"),
        ])
        .arg(image)
        .args(args)
        .output()
        .expect("run qemu-aarch64");
    (output.stdout, output.status.code().unwrap_or(-1))
}

fn rox(image: &Path, options: RunOptions) -> (Vec<u8>, i32) {
    let _guard = ENV_LOCK.lock().unwrap();
    rox_unlocked(image, options)
}

fn rox_unlocked(image: &Path, options: RunOptions) -> (Vec<u8>, i32) {
    let mut options = options;
    options.sysroot = Some(PathBuf::from(SYSROOT));
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    options.fds.redirect_file(1, file);
    let status = run_static_with(
        &image.to_string_lossy(),
        &["sve_guest".into()],
        &[],
        options,
    )
    .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

fn rox_args(image: &Path, options: RunOptions, args: &[&str]) -> (Vec<u8>, i32) {
    let _guard = ENV_LOCK.lock().unwrap();
    rox_args_unlocked(image, options, args)
}

fn rox_args_unlocked(image: &Path, options: RunOptions, args: &[&str]) -> (Vec<u8>, i32) {
    let mut options = options;
    options.sysroot = Some(PathBuf::from(SYSROOT));
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    options.fds.redirect_file(1, file);
    let argv = [image.to_string_lossy().into_owned()]
        .into_iter()
        .chain(args.iter().map(|arg| arg.to_string()))
        .collect::<Vec<_>>();
    let status = run_static_with(&image.to_string_lossy(), &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

const SVE_GUEST: &str = r#"
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <errno.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <arm_sve.h>

int main(void) {
    unsigned long hw = getauxval(AT_HWCAP);
    volatile unsigned long hw2 = getauxval(AT_HWCAP2);
    printf("hwcap_sve=%d hwcap2_seen=%d\n",
           !!(hw & (1UL << 22)), hw2 != 0xdeadbeefUL);

    errno = 0;
    long vl = prctl(PR_SVE_GET_VL);
    printf("get=%ld errno=%d\n", vl, vl < 0 ? errno : 0);

    errno = 0;
    long set = prctl(PR_SVE_SET_VL, 32L);
    printf("set32=%ld errno=%d\n", set, set < 0 ? errno : 0);

    errno = 0;
    long vl2 = prctl(PR_SVE_GET_VL);
    printf("get2=%ld errno=%d\n", vl2, vl2 < 0 ? errno : 0);

    errno = 0;
    long bad = prctl(PR_SVE_SET_VL, 33L);
    printf("set33=%ld errno=%d\n", bad, bad < 0 ? errno : 0);

    errno = 0;
    long bad8 = prctl(PR_SVE_SET_VL, 8L);
    printf("set8=%ld errno=%d\n", bad8, bad8 < 0 ? errno : 0);

    errno = 0;
    long vl3 = prctl(PR_SVE_GET_VL);
    printf("get3=%ld errno=%d\n", vl3, vl3 < 0 ? errno : 0);

    int a[64], b[64], c[64];
    for (int i = 0; i < 64; i++) {
        a[i] = i;
        b[i] = 100 + i;
        c[i] = 0;
    }
    for (int i = 0; i < 64; i += 16) {
        svbool_t pg = svwhilelt_b32((uint32_t)i, (uint32_t)64);
        svint32_t va = svld1_s32(pg, a + i);
        svint32_t vb = svld1_s32(pg, b + i);
        svst1_s32(pg, c + i, svadd_s32_x(pg, va, vb));
    }
    int sum = 0;
    for (int i = 0; i < 64; i++) {
        sum += c[i];
    }
    printf("sum=%d cntb=%d\n", sum, (int)svcntb());
    return 0;
}
"#;

const SVE_SIGNAL_GUEST: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <signal.h>
#include <ucontext.h>
#include <sys/prctl.h>
#include <arm_sve.h>
#include <errno.h>
#include <unistd.h>

#ifndef SVE_MAGIC
#define SVE_MAGIC 0x53564501u
#endif
#ifndef EXTRA_MAGIC
#define EXTRA_MAGIC 0x45585401u
#endif
#define MAXB 256

static unsigned char z0_before[MAXB], z1_before[MAXB];
static unsigned char p0_before[32], p1_before[32], ffr_before[32];
static unsigned char z0_after[MAXB], z1_after[MAXB];
static unsigned char p0_after[32], p1_after[32], ffr_after[32];
static int change_vl;
static int use_altstack;
static unsigned char alt_stack[65536] __attribute__((aligned(16)));

static unsigned char pat0[256] __attribute__((aligned(16)));
static unsigned char pat1[256] __attribute__((aligned(16)));
static unsigned char pat2[256] __attribute__((aligned(16)));
static unsigned char pat_aa[256] __attribute__((aligned(16)));
static unsigned char pat_bb[256] __attribute__((aligned(16)));

__asm__(
".text\n"
".global set_sve_a\n"
".type set_sve_a, %function\n"
"set_sve_a:\n"
"  ptrue p0.b\n"
"  ld1b {z0.b}, p0/z, [x0]\n"
"  ld1b {z1.b}, p0/z, [x1]\n"
"  ld1b {z2.b}, p0/z, [x2]\n"
"  ptrue p0.b\n"
"  ptrue p1.b, vl8\n"
"  setffr\n"
"  ret\n"
".global read_z0\n"
".type read_z0, %function\n"
"read_z0:\n"
"  ptrue p0.b\n"
"  st1b {z0.b}, p0, [x0]\n"
"  ret\n"
".global read_z1\n"
".type read_z1, %function\n"
"read_z1:\n"
"  ptrue p0.b\n"
"  st1b {z1.b}, p0, [x0]\n"
"  ret\n"
".global read_p0\n"
".type read_p0, %function\n"
"read_p0:\n"
"  st1b {z2.b}, p0, [x0]\n"
"  ret\n"
".global read_p1\n"
".type read_p1, %function\n"
"read_p1:\n"
"  st1b {z2.b}, p1, [x0]\n"
"  ret\n"
".global read_ffr\n"
".type read_ffr, %function\n"
"read_ffr:\n"
"  rdffr p2.b\n"
"  st1b {z2.b}, p2, [x0]\n"
"  ret\n"
".global clobber_sve\n"
".type clobber_sve, %function\n"
"clobber_sve:\n"
"  ptrue p2.b\n"
"  ld1b {z0.b}, p2/z, [x0]\n"
"  ld1b {z1.b}, p2/z, [x1]\n"
"  pfalse p0.b\n"
"  pfalse p1.b\n"
"  wrffr p0.b\n"
"  ret\n");

extern void set_sve_a(const void *, const void *, const void *);
extern void read_z0(void *);
extern void read_z1(void *);
extern void read_p0(void *);
extern void read_p1(void *);
extern void read_ffr(void *);
extern void clobber_sve(const void *, const void *);

static unsigned char *scan(unsigned char *r, unsigned limit, unsigned *size) {
    unsigned off = 0;
    while (off + 16 <= limit) {
        uint32_t magic = *(uint32_t *)(r + off);
        uint32_t sz = *(uint32_t *)(r + off + 4);
        if (magic == 0) break;
        if (magic == SVE_MAGIC) { *size = sz; return r + off; }
        if (magic == EXTRA_MAGIC) {
            uint64_t dp = *(uint64_t *)(r + off + 8);
            uint32_t es = *(uint32_t *)(r + off + 16);
            unsigned char *found = scan((unsigned char *)(uintptr_t)dp, es, size);
            if (found) return found;
        }
        if (sz < 8) break;
        off += sz;
    }
    return 0;
}

static void capture(unsigned char *z0, unsigned char *z1, unsigned char *p0,
                    unsigned char *p1, unsigned char *ffr) {
    read_p0(p0);
    read_p1(p1);
    read_z0(z0);
    read_z1(z1);
    read_ffr(ffr);
}

static void handler(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = ucv;
    unsigned char *res = (unsigned char *)&uc->uc_mcontext.__reserved[0];
    unsigned size = 0;
    unsigned char *sve = scan(res, 4096, &size);
    if (!sve) { printf("handler no_sve\n"); return; }
    unsigned vl = *(uint16_t *)(sve + 8);
    printf("handler frame size=%u vl=%u flags=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x\n",
           size, vl, *(uint16_t *)(sve + 10), sve[16], sve[16 + vl],
           sve[16 + 32 * vl], sve[16 + 32 * vl + vl / 8], sve[16 + 34 * vl]);
    if (use_altstack) {
        stack_t ss;
        if (sigaltstack(NULL, &ss) == 0)
            printf("handler onstack=%d\n", (ss.ss_flags & SS_ONSTACK) != 0);
    }
    clobber_sve(pat_aa, pat_bb);
    if (change_vl) {
        errno = 0;
        long r = prctl(PR_SVE_SET_VL, 128L);
        printf("handler setvl=%ld errno=%d cntb=%u\n", r, r < 0 ? errno : 0, (unsigned)svcntb());
    }
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    change_vl = argc > 1 && strcmp(argv[1], "vl") == 0;
    use_altstack = argc > 1 && strcmp(argv[1], "altstack") == 0;
    memset(pat0, 0x11, sizeof pat0);
    memset(pat1, 0x22, sizeof pat1);
    memset(pat2, 0x5a, sizeof pat2);
    memset(pat_aa, 0xaa, sizeof pat_aa);
    memset(pat_bb, 0xbb, sizeof pat_bb);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | (use_altstack ? SA_ONSTACK : 0);
    if (sigaction(SIGUSR1, &sa, 0) != 0) { perror("sigaction"); return 2; }
    if (use_altstack) {
        stack_t ss;
        memset(&ss, 0, sizeof ss);
        ss.ss_sp = alt_stack;
        ss.ss_size = sizeof alt_stack;
        if (sigaltstack(&ss, NULL) != 0) { perror("sigaltstack"); return 2; }
    }
    pid_t tid = gettid();
    set_sve_a(pat0, pat1, pat2);
    capture(z0_before, z1_before, p0_before, p1_before, ffr_before);
    printf("before vl=%ld cntb=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x\n",
           (long)prctl(PR_SVE_GET_VL), (unsigned)svcntb(), z0_before[0], z1_before[0],
           p0_before[0], p1_before[0], ffr_before[0]);
    set_sve_a(pat0, pat1, pat2);
    {
        register long x0 __asm__("x0") = getpid();
        register long x1 __asm__("x1") = tid;
        register long x2 __asm__("x2") = SIGUSR1;
        register long x8 __asm__("x8") = 131;
        __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    }
    capture(z0_after, z1_after, p0_after, p1_after, ffr_after);
    int same = !memcmp(z0_before, z0_after, MAXB) && !memcmp(z1_before, z1_after, MAXB) &&
               !memcmp(p0_before, p0_after, 32) && !memcmp(p1_before, p1_after, 32) &&
               !memcmp(ffr_before, ffr_after, 32);
    printf("after vl=%ld cntb=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x same=%d\n",
           (long)prctl(PR_SVE_GET_VL), (unsigned)svcntb(), z0_after[0], z1_after[0],
           p0_after[0], p1_after[0], ffr_after[0], same);
    return same ? 0 : 1;
}
"##;

#[test]
fn sve_auxv_and_prctl_match_qemu() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("diff");
    let image = compile(&dir, "sve_guest", SVE_GUEST);

    let (expected_out, expected_code) = qemu(&image);
    assert_eq!(
        expected_code,
        0,
        "qemu reference failed: {}",
        String::from_utf8_lossy(&expected_out)
    );
    let (actual_out, actual_code) = rox(&image, RunOptions::sve());
    eprintln!(
        "qemu SVE reference:\n{}rox SVE output:\n{}",
        String::from_utf8_lossy(&expected_out),
        String::from_utf8_lossy(&actual_out)
    );

    assert_eq!(
        String::from_utf8_lossy(&actual_out),
        String::from_utf8_lossy(&expected_out),
        "SVE guest output differs from qemu"
    );
    assert_eq!(actual_code, expected_code);

    let text = String::from_utf8_lossy(&actual_out);
    for needle in [
        "hwcap_sve=1 hwcap2_seen=1",
        "get=32",
        "set32=32",
        "get2=32",
        "set33=-1 errno=22",
        "set8=-1 errno=22",
        "get3=32",
        "sum=4960 cntb=32",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn baseline_persona_hides_sve_from_auxv_and_prctl() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("baseline");
    let image = compile(&dir, "sve_guest", SVE_GUEST);

    let (out, code) = rox(&image, RunOptions::default());
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&out));
    let text = String::from_utf8_lossy(&out);
    for needle in [
        "hwcap_sve=0 hwcap2_seen=1",
        "get=-1 errno=22",
        "set32=-1 errno=22",
        "get2=-1 errno=22",
        // Decode/execution of the SVE subset is not persona-gated, so the loop still runs at the
        // one fixed VL that the interpreter implements.
        "sum=4960 cntb=32",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

const SVE_NESTED_GUEST: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <signal.h>
#include <ucontext.h>
#include <sys/prctl.h>
#include <arm_sve.h>
#include <errno.h>
#include <unistd.h>

#ifndef SVE_MAGIC
#define SVE_MAGIC 0x53564501u
#endif
#ifndef EXTRA_MAGIC
#define EXTRA_MAGIC 0x45585401u
#endif
#define MAXB 256

static pid_t my_tid;
static unsigned char pat0[256] __attribute__((aligned(16)));
static unsigned char pat1[256] __attribute__((aligned(16)));
static unsigned char pat2[256] __attribute__((aligned(16)));
static unsigned char pat_aa[256] __attribute__((aligned(16)));
static unsigned char pat_bb[256] __attribute__((aligned(16)));
static unsigned char pat_cc[256] __attribute__((aligned(16)));
static unsigned char pat_dd[256] __attribute__((aligned(16)));

static unsigned char a_z0[MAXB], a_z1[MAXB], a_p0[32], a_p1[32], a_ffr[32];
static unsigned char a2_z0[MAXB], a2_z1[MAXB], a2_p0[32], a2_p1[32], a2_ffr[32];
static unsigned char main_z0[MAXB], main_z1[MAXB], main_p0[32], main_p1[32], main_ffr[32];
static unsigned char final_z0[MAXB], final_z1[MAXB], final_p0[32], final_p1[32], final_ffr[32];

__asm__(
".text\n"
".global set_sve_a\n"
".type set_sve_a, %function\n"
"set_sve_a:\n"
"  ptrue p0.b\n"
"  ld1b {z0.b}, p0/z, [x0]\n"
"  ld1b {z1.b}, p0/z, [x1]\n"
"  ld1b {z2.b}, p0/z, [x2]\n"
"  ptrue p0.b\n"
"  ptrue p1.b, vl8\n"
"  setffr\n"
"  ret\n"
".global read_z0\n"
".type read_z0, %function\n"
"read_z0:\n"
"  ptrue p0.b\n"
"  st1b {z0.b}, p0, [x0]\n"
"  ret\n"
".global read_z1\n"
".type read_z1, %function\n"
"read_z1:\n"
"  ptrue p0.b\n"
"  st1b {z1.b}, p0, [x0]\n"
"  ret\n"
".global read_p0\n"
".type read_p0, %function\n"
"read_p0:\n"
"  st1b {z2.b}, p0, [x0]\n"
"  ret\n"
".global read_p1\n"
".type read_p1, %function\n"
"read_p1:\n"
"  st1b {z2.b}, p1, [x0]\n"
"  ret\n"
".global read_ffr\n"
".type read_ffr, %function\n"
"read_ffr:\n"
"  rdffr p2.b\n"
"  st1b {z2.b}, p2, [x0]\n"
"  ret\n"
".global clobber_sve\n"
".type clobber_sve, %function\n"
"clobber_sve:\n"
"  ptrue p2.b\n"
"  ld1b {z0.b}, p2/z, [x0]\n"
"  ld1b {z1.b}, p2/z, [x1]\n"
"  pfalse p0.b\n"
"  pfalse p1.b\n"
"  wrffr p0.b\n"
"  ret\n");

extern void set_sve_a(const void *, const void *, const void *);
extern void read_z0(void *);
extern void read_z1(void *);
extern void read_p0(void *);
extern void read_p1(void *);
extern void read_ffr(void *);
extern void clobber_sve(const void *, const void *);

static unsigned char *scan(unsigned char *r, unsigned limit, unsigned *size) {
    unsigned off = 0;
    while (off + 16 <= limit) {
        uint32_t magic = *(uint32_t *)(r + off);
        uint32_t sz = *(uint32_t *)(r + off + 4);
        if (magic == 0) break;
        if (magic == SVE_MAGIC) { *size = sz; return r + off; }
        if (magic == EXTRA_MAGIC) {
            uint64_t dp = *(uint64_t *)(r + off + 8);
            uint32_t es = *(uint32_t *)(r + off + 16);
            unsigned char *found = scan((unsigned char *)(uintptr_t)dp, es, size);
            if (found) return found;
        }
        if (sz < 8) break;
        off += sz;
    }
    return 0;
}

static void capture(unsigned char *z0, unsigned char *z1, unsigned char *p0,
                    unsigned char *p1, unsigned char *ffr) {
    read_p0(p0);
    read_p1(p1);
    read_z0(z0);
    read_z1(z1);
    read_ffr(ffr);
}

static void raw_tgkill(int sig) {
    register long x0 __asm__("x0") = getpid();
    register long x1 __asm__("x1") = my_tid;
    register long x2 __asm__("x2") = sig;
    register long x8 __asm__("x8") = 131;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
}

static void nested_handler(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = ucv;
    unsigned char *res = (unsigned char *)&uc->uc_mcontext.__reserved[0];
    unsigned size = 0;
    unsigned char *sve = scan(res, 4096, &size);
    if (!sve) { printf("B no_sve\n"); return; }
    unsigned vl = *(uint16_t *)(sve + 8);
    printf("B frame size=%u vl=%u flags=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x\n",
           size, vl, *(uint16_t *)(sve + 10), sve[16], sve[16 + vl],
           sve[16 + 32 * vl], sve[16 + 32 * vl + vl / 8], sve[16 + 34 * vl]);
    clobber_sve(pat_cc, pat_dd);
    long r = prctl(PR_SVE_SET_VL, 128L);
    printf("B setvl=%ld errno=%d cntb=%u\n", r, r < 0 ? errno : 0, (unsigned)svcntb());
}

static void outer_handler(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = ucv;
    unsigned char *res = (unsigned char *)&uc->uc_mcontext.__reserved[0];
    unsigned size = 0;
    unsigned char *sve = scan(res, 4096, &size);
    if (!sve) { printf("A no_sve\n"); return; }
    unsigned vl = *(uint16_t *)(sve + 8);
    printf("A frame size=%u vl=%u flags=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x\n",
           size, vl, *(uint16_t *)(sve + 10), sve[16], sve[16 + vl],
           sve[16 + 32 * vl], sve[16 + 32 * vl + vl / 8], sve[16 + 34 * vl]);
    clobber_sve(pat_aa, pat_bb);
    capture(a2_z0, a2_z1, a2_p0, a2_p1, a2_ffr);
    clobber_sve(pat_aa, pat_bb);
    raw_tgkill(SIGUSR2);
    capture(a_z0, a_z1, a_p0, a_p1, a_ffr);
    int same = !memcmp(a2_z0, a_z0, MAXB) && !memcmp(a2_z1, a_z1, MAXB) &&
               !memcmp(a2_p0, a_p0, 32) && !memcmp(a2_p1, a_p1, 32) &&
               !memcmp(a2_ffr, a_ffr, 32);
    printf("A nested same=%d vl=%ld cntb=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x\n",
           same, (long)prctl(PR_SVE_GET_VL), (unsigned)svcntb(), a_z0[0], a_z1[0],
           a_p0[0], a_p1[0], a_ffr[0]);
}

int main(void) {
    setbuf(stdout, NULL);
    my_tid = gettid();
    memset(pat0, 0x11, sizeof pat0);
    memset(pat1, 0x22, sizeof pat1);
    memset(pat2, 0x5a, sizeof pat2);
    memset(pat_aa, 0xaa, sizeof pat_aa);
    memset(pat_bb, 0xbb, sizeof pat_bb);
    memset(pat_cc, 0xcc, sizeof pat_cc);
    memset(pat_dd, 0xdd, sizeof pat_dd);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = outer_handler;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGUSR1, &sa, 0) != 0) return 2;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = nested_handler;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGUSR2, &sa, 0) != 0) return 2;
    set_sve_a(pat0, pat1, pat2);
    capture(main_z0, main_z1, main_p0, main_p1, main_ffr);
    printf("main before vl=%ld cntb=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x\n",
           (long)prctl(PR_SVE_GET_VL), (unsigned)svcntb(), main_z0[0], main_z1[0],
           main_p0[0], main_p1[0], main_ffr[0]);
    set_sve_a(pat0, pat1, pat2);
    raw_tgkill(SIGUSR1);
    capture(final_z0, final_z1, final_p0, final_p1, final_ffr);
    int same = !memcmp(main_z0, final_z0, MAXB) && !memcmp(main_z1, final_z1, MAXB) &&
               !memcmp(main_p0, final_p0, 32) && !memcmp(main_p1, final_p1, 32) &&
               !memcmp(main_ffr, final_ffr, 32);
    printf("main after vl=%ld cntb=%u z0=%02x z1=%02x p0=%02x p1=%02x ffr=%02x same=%d\n",
           (long)prctl(PR_SVE_GET_VL), (unsigned)svcntb(), final_z0[0], final_z1[0],
           final_p0[0], final_p1[0], final_ffr[0], same);
    return same ? 0 : 1;
}

"##;

const SVE_VL_RANGE_GUEST: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <errno.h>
#include <sys/prctl.h>
#include <arm_sve.h>

int main(void) {
    setbuf(stdout, NULL);
    printf("initial=%ld cntb=%u\n", (long)prctl(PR_SVE_GET_VL), (unsigned)svcntb());
    for (long r = 16; r <= 256; r += 16) {
        errno = 0;
        long set = prctl(PR_SVE_SET_VL, r);
        errno = 0;
        long get = prctl(PR_SVE_GET_VL);
        printf("set=%ld get=%ld errno=%d cntb=%u\n",
               set, get, set < 0 ? errno : 0, (unsigned)svcntb());
    }
    /* qemu-aarch64 8.2 accepts 0 and lengths above 256 (clamping them), unlike the kernel;
       only compare the malformed lengths on which qemu and the kernel agree. */
    const long bad[] = { 8, 17, 31, 33, 257 };
    for (unsigned i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        errno = 0;
        long set = prctl(PR_SVE_SET_VL, bad[i]);
        if (set >= 0 || errno != 22) printf("unexpected %ld -> %ld errno=%d\n", bad[i], set, errno);
    }
    printf("invalid=ok\n");
    return 0;
}

"##;

#[test]
fn sve_signal_frame_and_restore_match_qemu() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sigframe");
    let image = compile(&dir, "sve_sig", SVE_SIGNAL_GUEST);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code) = rox(&image, RunOptions::sve());
    eprintln!(
        "qemu SVE signal reference:\n{}rox SVE signal output:\n{}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(
        String::from_utf8_lossy(&got_out),
        String::from_utf8_lossy(&want_out),
        "SVE signal frame differs from qemu"
    );
    assert_eq!(got_code, want_code);
    let text = String::from_utf8_lossy(&got_out);
    for needle in [
        "before vl=32 cntb=32 z0=11 z1=22 p0=5a p1=5a ffr=5a",
        "handler frame size=1120 vl=32 flags=0 z0=11 z1=22 p0=ff p1=ff ffr=ff",
        "after vl=32 cntb=32 z0=11 z1=22 p0=5a p1=5a ffr=5a same=1",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sve_signal_frame_at_1024_bits_matches_qemu() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sigframe-1024");
    let image = compile(&dir, "sve_sig_1024", SVE_SIGNAL_GUEST);
    // 1024 bits = 128 bytes: the sve_context no longer fits in __reserved[], so both the
    // kernel and qemu put it behind an extra_context record.
    let (want_out, want_code) = qemu_vl(&image, 128);
    let (got_out, got_code) = rox(&image, RunOptions::sve_with_vl(1024));
    assert_eq!(
        String::from_utf8_lossy(&got_out),
        String::from_utf8_lossy(&want_out),
        "SVE signal frame at 1024 bits differs from qemu"
    );
    assert_eq!(got_code, want_code);
    let text = String::from_utf8_lossy(&got_out);
    for needle in [
        "before vl=128 cntb=128 z0=11 z1=22 p0=5a p1=5a ffr=5a",
        "handler frame size=4384 vl=128 flags=0 z0=11 z1=22 p0=ff p1=ff ffr=ff",
        "after vl=128 cntb=128 z0=11 z1=22 p0=5a p1=5a ffr=5a same=1",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sve_handler_can_change_the_vl_and_sigreturn_restores_it() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sigframe-vl");
    let image = compile(&dir, "sve_sig_vl", SVE_SIGNAL_GUEST);
    let (out, code) = rox_args(&image, RunOptions::sve_with_vl(512), &["vl"]);
    let text = String::from_utf8_lossy(&out);
    // qemu-aarch64 8.2 rejects any sve_context.vl that differs from the thread's current VL at
    // sigreturn, so this rox-only case documents that rox restores the interrupted VL instead.
    for needle in [
        "before vl=64 cntb=64 z0=11 z1=22 p0=5a p1=5a ffr=5a",
        "handler frame size=2208 vl=64 flags=0 z0=11 z1=22 p0=ff p1=ff ffr=ff",
        "handler setvl=128 errno=0 cntb=128",
        "after vl=64 cntb=64 z0=11 z1=22 p0=5a p1=5a ffr=5a same=1",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
    assert_eq!(code, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rox_sve_vl_environment_selects_the_initial_vl() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sigframe-env");
    let image = compile(&dir, "sve_sig_env", SVE_SIGNAL_GUEST);
    let _guard = ENV_LOCK.lock().unwrap();
    for (bits, bytes) in [(512u32, 64u32), (1024, 128)] {
        // SAFETY: every test that loads an image holds ENV_LOCK, so no other thread observes
        // the temporary environment change.
        unsafe { std::env::set_var("ROX_SVE_VL", bits.to_string()) };
        let (out, code) = rox_args_unlocked(&image, RunOptions::sve(), &[]);
        // SAFETY: ENV_LOCK is still held, so no other test can observe the environment.
        unsafe { std::env::remove_var("ROX_SVE_VL") };
        let text = String::from_utf8_lossy(&out);
        assert!(
            text.contains(&format!("before vl={bytes} cntb={bytes} ")),
            "ROX_SVE_VL={bits} did not select {bytes} bytes:\n{text}"
        );
        assert_eq!(code, 0, "{text}");
    }
    // An unset variable keeps the architectural default of 256 bits.
    // SAFETY: ENV_LOCK is still held, so no other test can observe the environment.
    unsafe { std::env::remove_var("ROX_SVE_VL") };
    let (out, code) = rox_args_unlocked(&image, RunOptions::sve(), &[]);
    assert_eq!(code, 0);
    assert!(
        String::from_utf8_lossy(&out).contains("before vl=32 cntb=32 "),
        "the default VL must stay 256 bits"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nested_sve_signals_restore_each_frame_and_its_vl() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("nested");
    let image = compile(&dir, "sve_nested", SVE_NESTED_GUEST);
    // The inner handler changes the VL, which qemu-aarch64 8.2 rejects on sigreturn, so this
    // case is checked against rox's own contract: each rt_sigreturn restores the interrupted
    // Z/P/FFR file and vector length before execution continues in the outer handler.
    let (out, code) = rox(&image, RunOptions::sve_with_vl(512));
    let text = String::from_utf8_lossy(&out);
    for needle in [
        "main before vl=64 cntb=64 z0=11 z1=22 p0=5a p1=5a ffr=5a",
        "A frame size=2208 vl=64 flags=0 z0=11 z1=22 p0=ff p1=ff ffr=ff",
        "B frame size=2208 vl=64 flags=0 z0=aa z1=bb p0=00 p1=00 ffr=00",
        "B setvl=128 errno=0 cntb=128",
        "A nested same=1 vl=64 cntb=64 z0=aa z1=bb p0=00 p1=00 ffr=00",
        "main after vl=64 cntb=64 z0=11 z1=22 p0=5a p1=5a ffr=5a same=1",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
    assert_eq!(code, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prctl_sve_set_vl_covers_every_architectural_length_like_qemu() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("vl-range");
    let image = compile(&dir, "sve_vl_range", SVE_VL_RANGE_GUEST);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code) = rox(&image, RunOptions::sve());
    assert_eq!(
        String::from_utf8_lossy(&got_out),
        String::from_utf8_lossy(&want_out),
        "PR_SVE_SET_VL range differs from qemu"
    );
    assert_eq!(got_code, want_code);
    let text = String::from_utf8_lossy(&got_out);
    // qemu-aarch64 8.2 accepts a length of 0 and clamps it to 16 bytes, while the kernel rejects
    // anything outside 16..256 in 16-byte steps; rox follows the kernel, so the guest only
    // compares the requests where both agree.
    for needle in [
        "initial=32 cntb=32",
        "set=16 get=16 errno=0 cntb=16",
        "set=128 get=128 errno=0 cntb=128",
        "set=256 get=256 errno=0 cntb=256",
        "invalid=ok",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sve_signal_frame_respects_the_alternate_stack_at_1024_bits() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("sigframe-altstack");
    let image = compile(&dir, "sve_sig_altstack", SVE_SIGNAL_GUEST);
    // The 1024-bit frame is 9088 bytes, so it exercises both extra_context and a frame larger
    // than MINSIGSTKSZ while SA_ONSTACK is in effect.
    let (want_out, want_code) = qemu_vl_args(&image, 128, &["altstack"]);
    let (got_out, got_code) = rox_args(&image, RunOptions::sve_with_vl(1024), &["altstack"]);
    assert_eq!(
        String::from_utf8_lossy(&got_out),
        String::from_utf8_lossy(&want_out),
        "alternate-stack SVE signal frame differs from qemu"
    );
    assert_eq!(got_code, want_code);
    let text = String::from_utf8_lossy(&got_out);
    for needle in [
        "before vl=128 cntb=128 z0=11 z1=22 p0=5a p1=5a ffr=5a",
        "handler frame size=4384 vl=128 flags=0 z0=11 z1=22 p0=ff p1=ff ffr=ff",
        "handler onstack=1",
        "after vl=128 cntb=128 z0=11 z1=22 p0=5a p1=5a ffr=5a same=1",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
