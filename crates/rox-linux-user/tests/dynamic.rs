//! End-to-end dynamic-linking tests against a real aarch64 cross toolchain.
//!
//! Each test builds a guest at run time with `aarch64-linux-gnu-gcc`, runs it under
//! `qemu-aarch64` to establish the reference, then runs the same binary on rox and compares
//! stdout and the exit status. When the cross toolchain, the guest sysroot or qemu is missing the
//! test prints a precise skip message and returns successfully.
//!
//! The glibc tests exercise's dynamic loader are additionally gated on a probe of the T0
//! interpreter path (PT_INTERP, AT_BASE, glibc loader, relocations, TLS); the eager tests
//! exercise the built-in loader with a --no-dynamic-linker image and a -static-pie image.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{LoadConfig, RunOptions, load_elf, load_elf_config, run_static_with};
use rox_mem::Memory;

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Whether the toolchain and reference emulator are available; prints why when they are not.
fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!(
            "skipping: guest sysroot {SYSROOT} is missing; \
             install gcc-aarch64-linux-gnu and libc6-dev-arm64-cross"
        );
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} is missing; install gcc-aarch64-linux-gnu");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping: qemu-aarch64 is missing; cannot establish the reference output");
        return None;
    }
    Some(())
}

fn workdir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-dynamic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str, flags: &[&str]) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let mut command = Command::new(CROSS_CC);
    command.arg(&src).arg("-o").arg(&exe);
    for flag in flags {
        command.arg(flag);
    }
    let output = command.output().expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Run a guest under qemu-aarch64, returning (stdout, exit code).
fn qemu(image: &Path) -> (Vec<u8>, i32) {
    let output = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .arg(image)
        .output()
        .expect("run qemu-aarch64");
    (output.stdout, output.status.code().unwrap_or(-1))
}

/// Run a guest under rox, capturing guest stdout and its exit status.
fn rox(image: &Path, label: &str) -> (Vec<u8>, i32) {
    rox_with(image, label, RunOptions::default())
}

fn rox_with(image: &Path, label: &str, mut options: RunOptions) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    options.fds.redirect_file(1, file);
    let argv = vec![label.to_string()];
    let status = run_static_with(&image.to_string_lossy(), &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {label}: {error}"));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

fn compare(image: &Path, label: &str) {
    let (expected_out, expected_code) = qemu(image);
    let (actual_out, actual_code) = rox(image, label);
    assert_eq!(
        String::from_utf8_lossy(&actual_out),
        String::from_utf8_lossy(&expected_out),
        "stdout mismatch for {label}"
    );
    assert_eq!(
        actual_code, expected_code,
        "exit status mismatch for {label}"
    );
}

const LIBDEP_SOURCE: &str = r#"
int dep_value = 41;
int *dep_ptr = &dep_value;
__thread int dep_tls = 11;
int dep_add(int x) { return x + 1; }
int dep_deref(void) { return *dep_ptr; }
int dep_get_tls(void) { return dep_tls; }
"#;

const DYNAMIC_MAIN_SOURCE: &str = r#"
__thread int tls_main = 5;
extern int dep_value;
extern int dep_add(int);
extern int dep_deref(void);
extern int dep_get_tls(void);

static long sys_write(int fd, const void *buf, unsigned long len) {
    register long x8 __asm__("x8") = 64;
    register long x0 __asm__("x0") = fd;
    register long x1 __asm__("x1") = (long)buf;
    register long x2 __asm__("x2") = (long)len;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}
static void sys_exit(int code) {
    register long x8 __asm__("x8") = 94;
    register long x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}
static void put2(char *out, int *n, int v) {
    out[(*n)++] = (char)('0' + v / 10);
    out[(*n)++] = (char)('0' + v % 10);
    out[(*n)++] = ' ';
}
void _start(void) {
    char out[32];
    int n = 0;
    out[n++]='d'; out[n++]='y'; out[n++]='n'; out[n++]=' ';
    put2(out, &n, dep_add(dep_value));
    put2(out, &n, dep_deref());
    put2(out, &n, tls_main + 1);
    put2(out, &n, dep_get_tls());
    out[n-1]='\n';
    sys_write(1, out, n);
    sys_exit(0);
}
"#;

const STATIC_PIE_TLS_SOURCE: &str = r#"
__thread int x = 7;
__thread long y = 9;

static long sys_write(int fd, const void *buf, unsigned long len) {
    register long x8 __asm__("x8") = 64;
    register long x0 __asm__("x0") = fd;
    register long x1 __asm__("x1") = (long)buf;
    register long x2 __asm__("x2") = (long)len;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}
static void sys_exit(int code) {
    register long x8 __asm__("x8") = 94;
    register long x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}
static void put2(char *out, int *n, int v) {
    out[(*n)++] = (char)('0' + v / 10);
    out[(*n)++] = (char)('0' + v % 10);
    out[(*n)++] = ' ';
}
void _start(void) {
    x += 5;
    y *= 3;
    char out[32];
    int n = 0;
    out[n++]='t'; out[n++]='l'; out[n++]='s'; out[n++]=' ';
    put2(out, &n, x);
    put2(out, &n, (int)y);
    out[n-1]='\n';
    sys_write(1, out, n);
    sys_exit(0);
}
"#;

/// A glibc guest that exercises the breadth syscalls added for real binaries: utimensat and
/// futimens (host-backed timestamps), getrandom, statx, faccessat2 and the affinity pair. Its
/// output is fully deterministic, so qemu-aarch64 is a byte-exact oracle.
const BREADTH_SOURCE: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

int main(void) {
    char path[] = "/tmp/rox-breadth-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0)
        return 1;

    struct timespec ts[2] = {{1600000000, 123456789}, {1600000100, 987654321}};
    if (utimensat(AT_FDCWD, path, ts, 0)) { perror("utimensat"); return 2; }
    struct stat st;
    if (stat(path, &st)) return 3;
    printf("path %lld.%09ld %lld.%09ld\n", (long long)st.st_atim.tv_sec, st.st_atim.tv_nsec,
           (long long)st.st_mtim.tv_sec, st.st_mtim.tv_nsec);

    ts[0].tv_nsec = UTIME_OMIT;
    ts[1].tv_sec = 1500000000;
    ts[1].tv_nsec = 42;
    if (utimensat(AT_FDCWD, path, ts, 0)) return 4;
    if (stat(path, &st)) return 5;
    printf("omit %lld.%09ld %lld.%09ld\n", (long long)st.st_atim.tv_sec, st.st_atim.tv_nsec,
           (long long)st.st_mtim.tv_sec, st.st_mtim.tv_nsec);

    if (futimens(fd, ts)) { perror("futimens"); return 6; }
    if (fstat(fd, &st)) return 7;
    printf("fd %lld.%09ld %lld.%09ld\n", (long long)st.st_atim.tv_sec, st.st_atim.tv_nsec,
           (long long)st.st_mtim.tv_sec, st.st_mtim.tv_nsec);

    char random[32] = {0};
    ssize_t n = getrandom(random, sizeof random, 0);
    printf("random %zd %d\n", n, n == (ssize_t)sizeof random);

    struct statx stx;
    if (syscall(SYS_statx, AT_FDCWD, path, 0, STATX_BASIC_STATS, &stx)) {
        perror("statx");
        return 8;
    }
    printf("statx %llu %o %d\n", (unsigned long long)stx.stx_size, stx.stx_mode,
           (unsigned long long)stx.stx_ino != 0);

    if (syscall(SYS_faccessat2, AT_FDCWD, path, R_OK | W_OK, 0)) {
        perror("faccessat2");
        return 9;
    }
    printf("faccessat2 ok\n");
    errno = 0;
    if (syscall(SYS_faccessat2, AT_FDCWD, path, R_OK, 0x8000) != -1 || errno != EINVAL)
        return 10;
    printf("faccessat2 badflag EINVAL\n");

    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set)) { perror("affinity"); return 11; }
    printf("affinity cpu0=%d\n", CPU_ISSET(0, &set));

    close(fd);
    unlink(path);
    return 0;
}
"#;

#[test]
fn dynamic_glibc_breadth_syscalls() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir();
    let image = compile(&dir, "breadth", BREADTH_SOURCE, &["-O1"]);
    compare(&image, "breadth");
}

#[test]
fn dynamic_glibc_hello() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir();
    let image = compile(
        &dir,
        "hello-dyn",
        "#include <stdio.h>\nint main(void) { printf(\"dynamic hello\\n\"); return 0; }\n",
        &["-O1"],
    );
    let bytes = std::fs::read(&image).unwrap();
    let loaded = load_elf(&bytes, &[String::from("hello-dyn")], &[]).unwrap();
    assert!(
        loaded.interp.is_some(),
        "glibc hello must load through PT_INTERP"
    );
    assert_eq!(loaded.state.pc, loaded.interp.as_ref().unwrap().entry);
    compare(&image, "hello-dyn");
}

#[test]
fn dynamic_glibc_uses_library_functions() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir();
    let image = compile(
        &dir,
        "libcalls",
        r#"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

struct point { int x, y; };

static int compare_points(const void *a, const void *b) {
    const struct point *pa = a, *pb = b;
    return (pa->x > pb->x) - (pa->x < pb->x);
}

int main(void) {
    const char *text = "aarch64 dynamic breadth";
    struct point points[4] = {{3, 0}, {1, 1}, {4, 2}, {2, 3}};
    qsort(points, 4, sizeof points[0], compare_points);
    char buffer[64];
    snprintf(buffer, sizeof buffer, "%s %zu %d%d%d%d", text, strlen(text),
             points[0].x, points[1].x, points[2].x, points[3].x);
    puts(buffer);
    return (int)strlen(buffer) & 0x3f;
}
"#,
        &["-O1"],
    );
    compare(&image, "libcalls");
}

#[test]
fn glibc_static_pie_with_tls() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir();
    let image = compile(
        &dir,
        "tls-static-pie",
        r#"
#include <stdio.h>

__thread int x = 7;
__thread long y = 9;

int main(void) {
    x += 5;
    y *= 3;
    printf("tls %d %ld\n", x, y);
    return x & 0x3f;
}
"#,
        &["-O1", "-static-pie"],
    );
    compare(&image, "tls-static-pie");
}

#[test]
fn eager_loader_runs_a_minimal_dynamic_image() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir();
    let dep_source = dir.join("dep.c");
    std::fs::write(&dep_source, LIBDEP_SOURCE).unwrap();
    let lib = dir.join("libdep.so");
    let output = Command::new(CROSS_CC)
        .arg(&dep_source)
        .arg("-o")
        .arg(&lib)
        .args([
            "-O1",
            "-fPIC",
            "-shared",
            "-nostdlib",
            "-ftls-model=initial-exec",
        ])
        .output()
        .expect("build libdep.so");
    assert!(
        output.status.success(),
        "building libdep.so failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let source = dir.join("dyn-main.c");
    std::fs::write(&source, DYNAMIC_MAIN_SOURCE).unwrap();
    let image = dir.join("dyn-main");
    let output = Command::new(CROSS_CC)
        .arg(&source)
        .arg("-o")
        .arg(&image)
        .args([
            "-O1",
            "-fPIC",
            "-nostdlib",
            "-Wl,--no-dynamic-linker",
            "-Wl,-e,_start",
            "-Wl,-rpath,$ORIGIN",
            &format!("-L{}", dir.display()),
            "-ldep",
        ])
        .output()
        .expect("link minimal dynamic image");
    assert!(
        output.status.success(),
        "linking the minimal dynamic image failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let bytes = std::fs::read(&image).unwrap();
    let config = LoadConfig {
        main_path: Some(image.clone()),
        ..LoadConfig::default()
    };
    let loaded = load_elf_config(&bytes, &[String::from("dyn-main")], &[], &config).unwrap();
    assert!(loaded.interp.is_none(), "fixture must not use PT_INTERP");
    assert_eq!(loaded.libraries, vec![String::from("libdep.so")]);
    let tp = loaded
        .tls_tp
        .expect("eager loader must install a thread pointer");
    assert_eq!(loaded.state.tpidr_el0, tp);
    // Both variables are 4-byte aligned and follow the 16-byte TCB: the main image's block
    // first, then the library's.
    assert_eq!(
        loaded.mem.read_u32(tp + 16).unwrap(),
        5,
        "main TLS init image"
    );
    assert_eq!(
        loaded.mem.read_u32(tp + 20).unwrap(),
        11,
        "library TLS init image"
    );

    let (out, code) = rox(&image, "dyn-main");
    assert_eq!(String::from_utf8_lossy(&out), "dyn 42 41 06 11\n");
    assert_eq!(code, 0);
}

#[test]
fn eager_loader_installs_tls_for_static_pie() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir();
    let image = compile(
        &dir,
        "tls-sp",
        STATIC_PIE_TLS_SOURCE,
        &[
            "-O1",
            "-fno-stack-protector",
            "-nostdlib",
            "-static-pie",
            "-Wl,-e,_start",
        ],
    );
    let bytes = std::fs::read(&image).unwrap();
    let loaded = load_elf(&bytes, &[String::from("tls-sp")], &[]).unwrap();
    let tp = loaded
        .tls_tp
        .expect("static-PIE image with PT_TLS must get a thread pointer");
    assert_eq!(loaded.state.tpidr_el0, tp);
    assert_eq!(tp % 4096, 0);
    assert_eq!(loaded.mem.read_u64(tp + 16).unwrap(), 7);
    assert_eq!(loaded.mem.read_u64(tp + 24).unwrap(), 9);

    let (out, code) = rox(&image, "tls-sp");
    assert_eq!(String::from_utf8_lossy(&out), "tls 12 27\n");
    assert_eq!(code, 0);
}
