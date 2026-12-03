//! Modern container-facing syscalls: futex_waitv, pidfd_getfd, process_madvise,
//! sched affinity and NUMA policies.
//!
//! qemu-user does not implement these calls, so the differential reference is the host kernel:
//! one C guest is compiled natively for x86-64 and cross-compiled for aarch64, and the stdout
//! of the two runs is compared. The guest prints booleans and status words only, so the output
//! is scheduling independent, and the calls it makes are all ones the host kernel can answer
//! without extra privilege. mseal(2) only exists in Linux 6.10 and later, and the host's
//! protection-key support depends on the CPU and kernel configuration, so those two calls are
//! checked against a fixed ABI contract instead, using a guest that still goes through the real
//! mmap/mprotect/munmap/advice paths.
//!
//! The test is bounded: no call blocks, the futex_waitv waits all report an immediate error,
//! and the guest never asks for data another process has to produce.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const HOST_CC: &str = "cc";
const STEP_BUDGET: u64 = 50_000_000;

const DIFFERENTIAL_GUEST: &str = r###"// One source for the aarch64 guest under rox and the x86-64 host-kernel reference.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <linux/mempolicy.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__aarch64__)
#define NR_SCHED_GETAFFINITY 123
#define NR_GET_MEMPOLICY 236
#define NR_SET_MEMPOLICY 237
#else
#define NR_SCHED_GETAFFINITY 204
#define NR_GET_MEMPOLICY 239
#define NR_SET_MEMPOLICY 238
#endif
#define NR_PIDFD_OPEN 434
#define NR_PIDFD_GETFD 438
#define NR_PROCESS_MADVISE 440
#define NR_FUTEX_WAITV 449

#define CHECK_E(name, expr, expected) do { \
    errno = 0; long _r = (expr); \
    printf(name "=%d\n", _r < 0 && errno == (expected)); \
} while (0)
#define CHECK_OK(name, expr) do { \
    errno = 0; long _r = (expr); \
    printf(name "=%d\n", _r == 0); \
} while (0)

static unsigned int w1, w2;

static void futex_section(void) {
    struct futex_waitv v, u;
    struct timespec zero = {0, 0};
    struct timespec bad = {0, 1000000000};
    struct timespec negative = {-1, 0};

    w1 = 1;
    w2 = 2;
    memset(&v, 0, sizeof v);
    v.val = 7;
    v.uaddr = (uint64_t)(uintptr_t)&w1;
    v.flags = FUTEX_32;
    CHECK_E("fw_nr0", syscall(NR_FUTEX_WAITV, &v, 0, 0, 0, 0), EINVAL);
    CHECK_E("fw_nr129", syscall(NR_FUTEX_WAITV, &v, 129, 0, 0, 0), EINVAL);
    CHECK_E("fw_flags", syscall(NR_FUTEX_WAITV, &v, 1, 1, 0, 0), EINVAL);
    CHECK_E("fw_null", syscall(NR_FUTEX_WAITV, (struct futex_waitv *)0, 1, 0, 0, 0), EINVAL);
    v.__reserved = 1;
    CHECK_E("fw_reserved", syscall(NR_FUTEX_WAITV, &v, 1, 0, 0, 0), EINVAL);
    v.__reserved = 0;
    v.flags = 0;
    CHECK_E("fw_size0", syscall(NR_FUTEX_WAITV, &v, 1, 0, 0, 0), EINVAL);
    v.flags = FUTEX_32 | 4;
    CHECK_E("fw_flag4", syscall(NR_FUTEX_WAITV, &v, 1, 0, 0, 0), EINVAL);
    v.flags = FUTEX_32;
    v.val = 8;
    CHECK_E("fw_mismatch", syscall(NR_FUTEX_WAITV, &v, 1, 0, 0, 0), EAGAIN);
    v.val = 7;
    CHECK_E("fw_timeout0", syscall(NR_FUTEX_WAITV, &v, 1, 0, &zero, 1), ETIMEDOUT);
    CHECK_E("fw_badnsec", syscall(NR_FUTEX_WAITV, &v, 1, 0, &bad, 1), EINVAL);
    CHECK_E("fw_negsec", syscall(NR_FUTEX_WAITV, &v, 1, 0, &negative, 1), EINVAL);
    CHECK_E("fw_badclock", syscall(NR_FUTEX_WAITV, &v, 1, 0, &zero, 99), EINVAL);
    v.val = 8;
    CHECK_E("fw_badclock_null", syscall(NR_FUTEX_WAITV, &v, 1, 0, (struct timespec *)0, 99), EAGAIN);
    v.val = 7;
    u = v;
    u.uaddr = (uint64_t)(uintptr_t)&w1 + 1;
    CHECK_E("fw_unaligned", syscall(NR_FUTEX_WAITV, &u, 1, 0, 0, 0), EINVAL);
    u.uaddr = 0;
    CHECK_E("fw_nulladdr", syscall(NR_FUTEX_WAITV, &u, 1, 0, 0, 0), EFAULT);
}

static void pidfd_section(void) {
    int pidfd = (int)syscall(NR_PIDFD_OPEN, getpid(), 0);
    printf("pg_open=%d\n", pidfd >= 0);
    if (pidfd < 0)
        return;
    CHECK_E("pg_flags", syscall(NR_PIDFD_GETFD, pidfd, 0, 1), EINVAL);
    CHECK_E("pg_badfd", syscall(NR_PIDFD_GETFD, pidfd, 9999, 0), EBADF);
    CHECK_E("pg_plain", syscall(NR_PIDFD_GETFD, 0, 0, 0), EBADF);
    CHECK_E("pg_badpidfd", syscall(NR_PIDFD_GETFD, 9999, 0, 0), EBADF);
    int ev = eventfd(0, 0);
    CHECK_E("pg_eventfd", syscall(NR_PIDFD_GETFD, ev, 0, 0), EBADF);
    int p[2];
    if (pipe(p) != 0)
        return;
    if (write(p[1], "q", 1) != 1)
        return;
    int d = (int)syscall(NR_PIDFD_GETFD, pidfd, p[0], 0);
    char c = 0;
    printf("pg_dup=%d clo=%d share=%d\n",
           d >= 3 && d != p[0],
           d >= 0 && (fcntl(d, F_GETFD) & FD_CLOEXEC) != 0,
           d >= 0 && read(d, &c, 1) == 1 && c == 'q');
    int d2 = (int)syscall(NR_PIDFD_GETFD, pidfd, p[0], 0);
    printf("pg_second=%d\n", d2 >= 0 && d2 != d);
}

static void process_madvise_section(void) {
    int pidfd = (int)syscall(NR_PIDFD_OPEN, getpid(), 0);
    char *page = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    struct iovec iov = {page, 4096};
    printf("pm_pidfd=%d\n", pidfd >= 0);
    if (pidfd < 0 || page == MAP_FAILED)
        return;
    CHECK_E("pm_flags", syscall(NR_PROCESS_MADVISE, pidfd, &iov, 1, MADV_COLD, 1), EINVAL);
    CHECK_E("pm_vlen", syscall(NR_PROCESS_MADVISE, pidfd, &iov, 1025, MADV_COLD, 0), EINVAL);
    CHECK_E("pm_badvec", syscall(NR_PROCESS_MADVISE, 9999, (void *)0x10, 1, MADV_COLD, 0), EFAULT);
    CHECK_E("pm_badfd", syscall(NR_PROCESS_MADVISE, 9999, &iov, 1, MADV_COLD, 0), EBADF);
    CHECK_E("pm_badadvice", syscall(NR_PROCESS_MADVISE, pidfd, &iov, 1, 9999, 0), EINVAL);
    // Linux 6.13+ lets a process apply destructive advice to itself.
    printf("pm_dontneed=%d\n", syscall(NR_PROCESS_MADVISE, pidfd, &iov, 1, MADV_DONTNEED, 0) == 4096);
}

static void mempolicy_section(void) {
    int mode = -1;
    unsigned long mask[2];
    void *page = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    long r;
    CHECK_OK("mp_set_default", syscall(NR_SET_MEMPOLICY, MPOL_DEFAULT, 0, 0));
    memset(mask, 0, sizeof mask);
    errno = 0;
    r = syscall(NR_GET_MEMPOLICY, &mode, mask, 64, 0, 0);
    printf("mp_get_default=%d mode=%d mask=%d\n", r == 0, mode, (int)mask[0]);
    CHECK_E("mp_badmode", syscall(NR_SET_MEMPOLICY, 99, 0, 0), EINVAL);
    CHECK_E("mp_bind_empty", syscall(NR_SET_MEMPOLICY, MPOL_BIND, 0, 0), EINVAL);
    mask[0] = 1;
    CHECK_OK("mp_set_bind", syscall(NR_SET_MEMPOLICY, MPOL_BIND, mask, 64));
    mode = -1;
    mask[0] = 0;
    errno = 0;
    r = syscall(NR_GET_MEMPOLICY, &mode, mask, 64, 0, 0);
    printf("mp_get_bind=%d mode=%d mask=%d\n", r == 0, mode, (int)(mask[0] & 1));
    mask[0] = 1;
    CHECK_OK("mp_set_many", syscall(NR_SET_MEMPOLICY, MPOL_PREFERRED_MANY, mask, 64));
    mode = -1;
    mask[0] = 0;
    errno = 0;
    r = syscall(NR_GET_MEMPOLICY, &mode, mask, 64, 0, 0);
    printf("mp_many=%d mode=%d mask=%d\n", r == 0, mode, (int)(mask[0] & 1));
    CHECK_E("mp_many_empty", syscall(NR_SET_MEMPOLICY, MPOL_PREFERRED_MANY, 0, 0), EINVAL);
    mask[0] = 1UL << 63;
    CHECK_E("mp_badnode", syscall(NR_SET_MEMPOLICY, MPOL_BIND, mask, 64), EINVAL);
    mask[0] = 1;
    CHECK_E("mp_default_mask", syscall(NR_SET_MEMPOLICY, MPOL_DEFAULT, mask, 64), EINVAL);
    CHECK_OK("mp_pref_empty", syscall(NR_SET_MEMPOLICY, MPOL_PREFERRED, 0, 0));
    mode = -1;
    mask[0] = 0xffff;
    errno = 0;
    r = syscall(NR_GET_MEMPOLICY, &mode, mask, 64, 0, 0);
    printf("mp_local=%d mode=%d mask=%d\n", r == 0, mode, (int)(mask[0] & 1));
    CHECK_E("mp_get_flags", syscall(NR_GET_MEMPOLICY, &mode, mask, 64, 0, 8), EINVAL);
    CHECK_E("mp_get_addr", syscall(NR_GET_MEMPOLICY, &mode, mask, 64, page, 0), EINVAL);
    CHECK_E("mp_get_badaddr", syscall(NR_GET_MEMPOLICY, &mode, mask, 64, (void *)0x10, MPOL_F_ADDR), EFAULT);
    CHECK_E("mp_get_maxnode0", syscall(NR_GET_MEMPOLICY, &mode, mask, 0, 0, 0), EINVAL);
    CHECK_OK("mp_get_nullmask", syscall(NR_GET_MEMPOLICY, &mode, 0, 0, 0, 0));
    mode = -1;
    mask[0] = 0;
    mask[1] = 0;
    errno = 0;
    r = syscall(NR_GET_MEMPOLICY, &mode, mask, 64, 0, MPOL_F_MEMS_ALLOWED);
    printf("mp_allowed=%d bit0=%d\n", r == 0, (int)(mask[0] & 1));
    CHECK_E("mp_allowed_addr",
            syscall(NR_GET_MEMPOLICY, &mode, mask, 64, page, MPOL_F_MEMS_ALLOWED | MPOL_F_ADDR), EINVAL);
    CHECK_E("mp_get_huge", syscall(NR_GET_MEMPOLICY, &mode, mask, 100000, 0, 0), EINVAL);
}

static void affinity_section(void) {
    unsigned char raw[64];
    cpu_set_t original;
    CPU_ZERO(&original);
    int have = sched_getaffinity(0, sizeof original, &original) == 0;
    printf("aff_ga=%d\n", have);
    memset(raw, 0xaa, sizeof raw);
    errno = 0;
    long r = syscall(NR_SCHED_GETAFFINITY, 0, 8, raw);
    printf("aff_ga8=%d\n", r == 8);
    errno = 0;
    r = syscall(NR_SCHED_GETAFFINITY, 0, 0, raw);
    printf("aff_ga0=%d\n", r < 0 && errno == EINVAL);
    errno = 0;
    r = syscall(NR_SCHED_GETAFFINITY, -1, 8, raw);
    printf("aff_ga_neg=%d\n", r < 0 && errno == ESRCH);
    if (have)
        (void)sched_setaffinity(0, sizeof original, &original);
}

int main(void) {
    setbuf(stdout, NULL);
    futex_section();
    pidfd_section();
    process_madvise_section();
    mempolicy_section();
    affinity_section();
    return 0;
}
"###;

const CONTRACT_GUEST: &str = r###"// mseal(2) and protection-key ABI contract, run through rox's T0 runner.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define NR_MSEAL 462
#define NR_PKEY_MPROTECT 288
#define NR_PKEY_ALLOC 289
#define NR_PKEY_FREE 290

int main(void) {
    setbuf(stdout, NULL);
    char *p = mmap(0, 3 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        return 1;
    long seal = syscall(NR_MSEAL, p, 4096, 0);
    long reseal = syscall(NR_MSEAL, p, 4096, 0);
    errno = 0;
    long prot = mprotect(p, 4096, PROT_READ);
    printf("seal=%ld reseal=%ld prot_perm=%d\n", seal, reseal, prot < 0 && errno == EPERM);
    errno = 0;
    long unmap = munmap(p, 4096);
    printf("unmap_perm=%d\n", unmap < 0 && errno == EPERM);
    errno = 0;
    void *fixed = mmap(p, 4096, PROT_READ | PROT_WRITE,
                       MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    printf("fixed_perm=%d\n", fixed == MAP_FAILED && errno == EPERM);
    errno = 0;
    long madv = syscall(SYS_madvise, p, 4096, MADV_DONTNEED);
    printf("madv_rw=%d\n", madv == 0);
    errno = 0;
    long other = mprotect(p + 4096, 4096, PROT_READ);
    printf("prot_other=%d\n", other == 0);
    errno = 0;
    long unaligned = syscall(NR_MSEAL, p + 1, 4096, 0);
    printf("unaligned=%d\n", unaligned < 0 && errno == EINVAL);
    errno = 0;
    long badflags = syscall(NR_MSEAL, p, 4096, 1);
    printf("flags=%d\n", badflags < 0 && errno == EINVAL);
    errno = 0;
    long zero = syscall(NR_MSEAL, p, 0, 0);
    printf("zero=%d\n", zero == 0);
    char *ro = mmap(0, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    long roseal = syscall(NR_MSEAL, ro, 4096, 0);
    errno = 0;
    long romadv = syscall(SYS_madvise, ro, 4096, MADV_DONTNEED);
    printf("ro_seal=%ld ro_madv_perm=%d\n", roseal, romadv < 0 && errno == EPERM);
    char *gap = mmap(0, 3 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    munmap(gap + 4096, 4096);
    errno = 0;
    long gap_seal = syscall(NR_MSEAL, gap, 3 * 4096, 0);
    printf("gap=%d\n", gap_seal < 0 && errno == ENOMEM);
    errno = 0;
    long k1 = syscall(NR_PKEY_ALLOC, 0, 0);
    long k2 = syscall(NR_PKEY_ALLOC, 0, 0);
    printf("pkey_alloc=%ld,%ld\n", k1, k2);
    errno = 0;
    long free1 = syscall(NR_PKEY_FREE, k1);
    errno = 0;
    long again = syscall(NR_PKEY_FREE, k1);
    printf("pkey_free=%ld double=%d\n", free1, again < 0 && errno == EINVAL);
    errno = 0;
    long free0 = syscall(NR_PKEY_FREE, 0);
    printf("pkey_free0=%d\n", free0 < 0 && errno == EINVAL);
    errno = 0;
    long alloc_flags = syscall(NR_PKEY_ALLOC, 1, 0);
    printf("pkey_flags=%d\n", alloc_flags < 0 && errno == EINVAL);
    errno = 0;
    long badval = syscall(NR_PKEY_ALLOC, 0, 4);
    printf("pkey_val=%d\n", badval < 0 && errno == EINVAL);
    long m0 = syscall(NR_PKEY_MPROTECT, p + 8192, 4096, PROT_READ, 0);
    long m1 = syscall(NR_PKEY_MPROTECT, p + 8192, 4096, PROT_READ, k2);
    long mneg = syscall(NR_PKEY_MPROTECT, p + 8192, 4096, PROT_READ, -1);
    printf("pkey_mprot=%ld,%ld,%ld\n", m0, m1, mneg);
    errno = 0;
    long mbad = syscall(NR_PKEY_MPROTECT, p + 8192, 4096, PROT_READ, 99);
    printf("pkey_bad=%d\n", mbad < 0 && errno == EINVAL);
    return 0;
}
"###;

const CONTRACT_EXPECTED: &str = "seal=0 reseal=0 prot_perm=1
unmap_perm=1
fixed_perm=1
madv_rw=1
prot_other=1
unaligned=1
flags=1
zero=1
ro_seal=0 ro_madv_perm=1
gap=1
pkey_alloc=1,2
pkey_free=0 double=1
pkey_free0=1
pkey_flags=1
pkey_val=1
pkey_mprot=0,0,0
pkey_bad=1
";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping modern-syscall guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping modern-syscall guest: {CROSS_CC} is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-modern-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(
    compiler: &str,
    dir: &Path,
    name: &str,
    source: &str,
    flags: &[&str],
) -> Option<PathBuf> {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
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
            "skipping modern-syscall guest: {compiler} failed for {name}: {}",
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
fn modern_syscalls_match_the_host_kernel() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("diff");
    let Some(guest) = compile(
        CROSS_CC,
        &dir,
        "guest",
        DIFFERENTIAL_GUEST,
        &["-O2", "-static"],
    ) else {
        return;
    };
    let (rox_out, rox_code) = rox(&guest);
    let Some(reference) = compile(HOST_CC, &dir, "host", DIFFERENTIAL_GUEST, &["-O2"]) else {
        return;
    };
    let Some((host_out, host_code)) = host(&reference) else {
        eprintln!("skipping modern-syscall guest: the host reference did not run");
        return;
    };
    assert_eq!(
        String::from_utf8_lossy(&rox_out),
        String::from_utf8_lossy(&host_out),
        "modern syscalls: rox stdout differs from the host-kernel contract"
    );
    assert_eq!(
        rox_code, host_code,
        "modern syscalls: rox exit status differs from the host-kernel contract"
    );
    assert_eq!(rox_code, 0, "modern syscalls: the contract guest failed");
}

#[test]
fn mseal_and_pkey_follow_the_bounded_contract() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("contract");
    let Some(guest) = compile(
        CROSS_CC,
        &dir,
        "contract",
        CONTRACT_GUEST,
        &["-O2", "-static"],
    ) else {
        return;
    };
    let (out, code) = rox(&guest);
    assert_eq!(
        String::from_utf8_lossy(&out),
        CONTRACT_EXPECTED,
        "mseal/pkey: contract differs"
    );
    assert_eq!(code, 0, "mseal/pkey: the contract guest failed");
}
