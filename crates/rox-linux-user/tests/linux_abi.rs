//! Scheduler, process-inspection and rseq ABI breadth, differentially against qemu-aarch64.
//!
//! The guest C sources cover `kcmp`, `membarrier`, `getcpu`/`sched_getcpu`, the
//! `sched_getaffinity`/`sched_setaffinity` length rules, `process_vm_readv`/`process_vm_writev`,
//! the full `/proc/self/stat` field set and the `rseq` registration ABI.
//!
//! qemu-user does not implement `process_vm_*` (it returns ENOSYS) and its `sched_setaffinity`
//! only accepts a full `cpu_set_t`, while its rseq syscall is ENOSYS. Those three guests run
//! against the kernel contract directly; the rest run under both qemu and rox and compare
//! stdout plus the exit status. Every printed condition is deterministic under any scheduling,
//! because the guests print booleans rather than host-specific cpu ids or addresses.

use std::path::{Path, PathBuf};
use std::process::Command;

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
        eprintln!("skipping ABI guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping ABI guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping ABI guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-abi-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str, flags: &[&str]) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(flags)
        .args(["-Wno-unused-variable", "-Wno-unused-function"])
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
    use std::os::unix::process::ExitStatusExt;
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

fn rox(image: &Path, env: &[String], budget: u64) -> (Vec<u8>, i32) {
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
    let status = run_static_with(&path, std::slice::from_ref(&path), env, options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Compile a guest and compare rox's stdout/exit with qemu's.
fn compare(label: &str, source: &str) {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, &["-O2", "-static"]);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code) = rox(&image, &[], 50_000_000);
    assert_eq!(
        got_out,
        want_out,
        "{label}: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(got_code, want_code, "{label}: exit status differs");
}

/// Compile a guest qemu cannot serve and compare rox's stdout with the kernel contract.
fn rox_expect(label: &str, source: &str, flags: &[&str], env: &[String], expected: &str) {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, flags);
    let (out, code) = rox(&image, env, 50_000_000);
    assert_eq!(
        String::from_utf8_lossy(&out),
        expected,
        "{label}: stdout differs"
    );
    assert_eq!(code, 0, "{label}: exit status");
}
const DIFF_ABI: &str = r##"// Differential guest for the scheduler/memory ABI breadth added in this change.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/membarrier.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef SYS_kcmp
#define SYS_kcmp 272
#endif
#ifndef SYS_getcpu
#define SYS_getcpu 168
#endif
#ifndef MEMBARRIER_CMD_GET_CPU_ID
#define MEMBARRIER_CMD_GET_CPU_ID (1 << 9)
#endif

#define KCMP_FILE 0
#define KCMP_VM 1
#define KCMP_FILES 2
#define KCMP_FS 3
#define KCMP_SIGHAND 4
#define KCMP_IO 5
#define KCMP_SYSVSEM 6
#define KCMP_EPOLL_TFD 7

struct kcmp_epoll_slot {
    uint32_t efd;
    uint32_t tfd;
    uint64_t toff;
};

static long mb(int cmd, unsigned flags, int cpu) {
    errno = 0;
    return syscall(SYS_membarrier, cmd, flags, cpu);
}

static void kcmp_section(void) {
    pid_t me = getpid();
    int dup0 = dup(0);
    int nullfd = open("/dev/null", O_RDONLY);
    printf("kcmp vm=%d files=%d fs=%d sighand=%d io=%d sysvsem=%d\n",
           syscall(SYS_kcmp, me, me, KCMP_VM, 0, 0) == 0,
           syscall(SYS_kcmp, me, me, KCMP_FILES, 0, 0) == 0,
           syscall(SYS_kcmp, me, me, KCMP_FS, 0, 0) == 0,
           syscall(SYS_kcmp, me, me, KCMP_SIGHAND, 0, 0) == 0,
           syscall(SYS_kcmp, me, me, KCMP_IO, 0, 0) == 0,
           syscall(SYS_kcmp, me, me, KCMP_SYSVSEM, 0, 0) == 0);
    printf("kcmp file same=%d dup=%d diff=%d\n",
           syscall(SYS_kcmp, me, me, KCMP_FILE, 0, 0) == 0,
           syscall(SYS_kcmp, me, me, KCMP_FILE, 0, dup0) == 0,
           syscall(SYS_kcmp, me, me, KCMP_FILE, dup0, nullfd) != 0);
    errno = 0;
    long badtype = syscall(SYS_kcmp, me, me, 8, 0, 0);
    printf("kcmp badtype=%d\n", badtype < 0 && errno == EINVAL);
    errno = 0;
    long badpid = syscall(SYS_kcmp, me, 999999, KCMP_VM, 0, 0);
    printf("kcmp badpid=%d\n", badpid < 0 && errno == ESRCH);
    errno = 0;
    long badfd = syscall(SYS_kcmp, me, me, KCMP_FILE, 0, 999999);
    printf("kcmp badfd=%d\n", badfd < 0 && errno == EBADF);
    int ep = epoll_create1(0);
    int pp[2];
    int pipe_rc = pipe(pp);
    (void)pipe_rc;
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN;
    ev.data.fd = pp[0];
    (void)epoll_ctl(ep, EPOLL_CTL_ADD, pp[0], &ev);
    struct kcmp_epoll_slot slot;
    memset(&slot, 0, sizeof slot);
    slot.efd = ep;
    slot.tfd = pp[0];
    printf("kcmp epoll same=%d nullslot=%d badeffd=%d\n",
           syscall(SYS_kcmp, me, me, KCMP_EPOLL_TFD, pp[0], &slot) == 0,
           ({ errno = 0; syscall(SYS_kcmp, me, me, KCMP_EPOLL_TFD, pp[0], 0) < 0 && errno == EFAULT; }),
           ({ errno = 0; slot.efd = 999999; long x = syscall(SYS_kcmp, me, me, KCMP_EPOLL_TFD, pp[0], &slot); x < 0 && errno == EBADF; }));
}

static void membarrier_section(void) {
    long mask = mb(MEMBARRIER_CMD_QUERY, 0, 0);
    printf("mb query=%d global=%d expedited=%d\n", mask > 0,
           (mask & MEMBARRIER_CMD_GLOBAL) != 0,
           (mask & MEMBARRIER_CMD_GLOBAL_EXPEDITED) != 0);
    errno = 0;
    printf("mb query_flags=%d\n", mb(MEMBARRIER_CMD_QUERY, 1, 0) < 0 && errno == EINVAL);
    printf("mb global=%d global_exp=%d\n", mb(MEMBARRIER_CMD_GLOBAL, 0, 0) == 0,
           mb(MEMBARRIER_CMD_GLOBAL_EXPEDITED, 0, 0) == 0);
    errno = 0;
    printf("mb global_flags=%d\n", mb(MEMBARRIER_CMD_GLOBAL, 1, 0) < 0 && errno == EINVAL);
    errno = 0;
    printf("mb unknown=%d\n", mb(9999, 0, 0) < 0 && errno == EINVAL);
    errno = 0;
    printf("mb priv_unregistered=%d\n",
           mb(MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0) < 0 && errno == EPERM);
    printf("mb register=%d again=%d priv=%d\n",
           mb(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, 0) == 0,
           mb(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, 0) == 0,
           mb(MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0) == 0);
    printf("mb sync=%d sync_cmd=%d\n",
           mb(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE, 0, 0) == 0,
           mb(MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE, 0, 0) == 0);
    printf("mb getcpu_bit=%d getcpu=%d\n",
           (mask & MEMBARRIER_CMD_GET_CPU_ID) != 0,
           mb(MEMBARRIER_CMD_GET_CPU_ID, 0, 0) >= 0);
}

static void affinity_section(void) {
    cpu_set_t orig;
    CPU_ZERO(&orig);
    int have = sched_getaffinity(0, sizeof orig, &orig) == 0;
    printf("ga orig=%d\n", have);
    unsigned char m[64];
    memset(m, 0xee, sizeof m);
    errno = 0;
    long r = syscall(SYS_sched_getaffinity, 0, 7, m);
    printf("ga7=%d\n", r < 0 && errno == EINVAL);
    errno = 0;
    r = syscall(SYS_sched_getaffinity, 0, 9, m);
    printf("ga9=%d\n", r < 0 && errno == EINVAL);
    memset(m, 0xee, sizeof m);
    r = syscall(SYS_sched_getaffinity, 0, 16, m);
    printf("ga16=%d ret8=%d tail=%d\n", r == 8, m[8] == 0xee, m[9] == 0xee);
    errno = 0;
    r = syscall(SYS_sched_getaffinity, 0, 8, (void *)0x10);
    printf("ga badptr=%d\n", r < 0 && errno == EFAULT);
    unsigned char one[8];
    memset(one, 0, sizeof one);
    one[0] = 1;
    errno = 0;
    r = syscall(SYS_sched_setaffinity, 0, 0, one);
    printf("sa0=%d\n", r < 0 && errno == EINVAL);
    memset(one, 0, sizeof one);
    errno = 0;
    r = syscall(SYS_sched_setaffinity, 0, 8, one);
    printf("sa empty=%d\n", r < 0 && errno == EINVAL);
    errno = 0;
    r = syscall(SYS_sched_setaffinity, 0, 8, (void *)0x10);
    printf("sa badptr=%d\n", r < 0 && errno == EFAULT);
    errno = 0;
    r = syscall(SYS_sched_setaffinity, 999999, 8, one);
    printf("sa badpid=%d\n", r < 0 && errno == ESRCH);
    // Restore the original mask so the CPU identity checks see the whole machine.
    if (have) (void)sched_setaffinity(0, sizeof orig, &orig);
}

static void cpu_section(void) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(0, &one);
    (void)sched_setaffinity(0, sizeof one, &one);
    unsigned gc = 999, node = 999;
    errno = 0;
    long r = syscall(SYS_getcpu, &gc, &node, 0);
    int cpu = sched_getcpu();
    printf("cpu getcpu=%d node0=%d valid=%d match=%d\n", r == 0, node == 0,
           cpu >= 0 && cpu < 1024, r == 0 && (int)gc == cpu);
}

static void stat_section(void) {
    FILE *f = fopen("/proc/self/stat", "r");
    char buf[4096];
    size_t n = f ? fread(buf, 1, sizeof buf - 1, f) : 0;
    if (f) fclose(f);
    buf[n] = 0;
    long v[64];
    memset(v, 0, sizeof v);
    char *p = strchr(buf, ')');
    int fields = 0;
    if (p) {
        v[0] = strtol(buf, NULL, 10);
        p++;
        int field = 3;
        while (*p && field <= 52) {
            while (*p == ' ') p++;
            if (!*p || *p == '\n') break;
            if (field == 3) {
                v[2] = (unsigned char)*p;
                p++;
            } else {
                v[field - 1] = strtol(p, &p, 10);
            }
            field++;
        }
        fields = field - 1;
    }
    printf("stat fields=%d pid=%d ppid=%d state=%d\n",
           fields >= 44, v[0] > 0, v[3] > 0, v[2] == 'R');
    printf("stat sched nice=%d policy=%d rt=%d\n",
           v[18] == 0, v[40] == 0, v[39] == 0);
}

int main(void) {
    setbuf(stdout, NULL);
    kcmp_section();
    membarrier_section();
    affinity_section();
    cpu_section();
    stat_section();
    return 0;
}"##;

const PROCESS_VM: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#ifndef SYS_process_vm_readv
#define SYS_process_vm_readv 270
#define SYS_process_vm_writev 271
#endif

static void section(void) {
    char src[16] = "abcdefghijklmno";
    char dst[16];
    memset(dst, 0, sizeof dst);
    struct iovec l = { dst, 8 }, r = { src, 8 };
    ssize_t n = syscall(SYS_process_vm_readv, getpid(), &l, 1, &r, 1, 0);
    printf("pvr=%d data=%d\n", n == 8, memcmp(dst, src, 8) == 0);
    char w[8] = "12345678";
    char target[8];
    memset(target, 0, sizeof target);
    struct iovec wl = { w, 8 }, wr = { target, 8 };
    n = syscall(SYS_process_vm_writev, getpid(), &wl, 1, &wr, 1, 0);
    printf("pvw=%d data=%d\n", n == 8, memcmp(target, w, 8) == 0);
    errno = 0;
    n = syscall(SYS_process_vm_readv, getpid(), &l, 1, &r, 1, 1);
    printf("pvr flags=%d\n", n < 0 && errno == EINVAL);
    errno = 0;
    n = syscall(SYS_process_vm_readv, 0, &l, 1, &r, 1, 0);
    printf("pvr pid0=%d\n", n < 0 && errno == ESRCH);
    errno = 0;
    n = syscall(SYS_process_vm_readv, getpid(), &l, 0, &r, 1, 0);
    printf("pvr liovcnt0=%d\n", n == 0);
    struct iovec many[1025];
    for (int i = 0; i < 1025; i++) { many[i].iov_base = dst; many[i].iov_len = 0; }
    errno = 0;
    n = syscall(SYS_process_vm_readv, getpid(), &l, 1, many, 1025, 0);
    printf("pvr iovcnt1025=%d\n", n < 0 && errno == EINVAL);
    struct iovec bad = { (void *)0x10, 8 };
    errno = 0;
    n = syscall(SYS_process_vm_readv, getpid(), &l, 1, &bad, 1, 0);
    printf("pvr badremote=%d\n", n < 0 && errno == EFAULT);
    // A PROT_NONE page stops the transfer and the bytes already copied are returned.
    char *pages = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(pages, 'B', 4096);
    mprotect(pages + 4096, 4096, PROT_NONE);
    char out[16];
    memset(out, 0, sizeof out);
    struct iovec pl = { out, 16 }, pr = { pages + 4088, 16 };
    n = syscall(SYS_process_vm_readv, getpid(), &pl, 1, &pr, 1, 0);
    printf("pvr partial=%ld data=%d\n", (long)n, n == 8 && memcmp(out, "BBBBBBBB", 8) == 0);
    // An empty remote side returns 0 before the pid is even looked at.
    struct iovec empty = { pages, 0 };
    n = syscall(SYS_process_vm_readv, 999999, &pl, 1, &empty, 1, 0);
    printf("pvr empty_remote_badpid=%d\n", n == 0);
}

static void short_affinity(void) {
    unsigned char one[8];
    memset(one, 0, sizeof one);
    one[0] = 1;
    printf("sa len7=%d len1=%d\n",
           syscall(SYS_sched_setaffinity, 0, 7, one) == 0,
           syscall(SYS_sched_setaffinity, 0, 1, one) == 0);
}

int main(void) {
    setbuf(stdout, NULL);
    section();
    short_affinity();
    return 0;
}"##;

const PROCESS_VM_EXPECTED: &str = "pvr=1 data=1\npvw=1 data=1\npvr flags=1\npvr pid0=1\npvr liovcnt0=1\npvr iovcnt1025=1\npvr badremote=1\npvr partial=8 data=1\npvr empty_remote_badpid=1\nsa len7=1 len1=1\n";

const STAT_FIELDS: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void handler(int signo) { (void)signo; }

static int parse_stat(long *v, int cap) {
    FILE *f = fopen("/proc/self/stat", "r");
    char buf[4096];
    size_t n = f ? fread(buf, 1, sizeof buf - 1, f) : 0;
    if (f) fclose(f);
    buf[n] = 0;
    char *p = strchr(buf, ')');
    if (!p) return 0;
    v[0] = strtol(buf, NULL, 10);
    p++;
    int field = 3;
    while (*p && field <= cap) {
        while (*p == ' ') p++;
        if (!*p || *p == '\n') break;
        if (field == 3) {
            v[2] = (unsigned char)*p;
            p++;
        } else {
            v[field - 1] = strtol(p, &p, 10);
        }
        field++;
    }
    return field - 1;
}

int main(void) {
    setbuf(stdout, NULL);
    signal(SIGUSR1, handler);
    signal(SIGUSR2, SIG_IGN);
    sigset_t blocked;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGUSR1);
    sigprocmask(SIG_BLOCK, &blocked, NULL);
    long v[64];
    memset(v, 0, sizeof v);
    int fields = parse_stat(v, 64);
    printf("stat fields=%d count=%d pid=%d ppid=%d state=%d\n",
           fields == 52, fields, v[0] > 0, v[3] >= 0, v[2] == 'R');
    printf("stat text=%d stack=%d\n", v[25] > 0 && v[26] > v[25], v[27] > 0);
    printf("stat data=%d brk=%d\n", v[44] > 0 && v[45] > v[44], v[46] > 0);
    printf("stat args=%d env=%d\n",
           v[47] > 0 && v[48] > v[47] && v[49] >= v[48],
           v[49] > 0 && v[50] >= v[49]);
    printf("stat ids=%d threads=%d start=%d\n",
           v[37] == 17 && v[38] == 0 && v[39] == 0 && v[40] == 0 &&
               v[17] == 20 && v[18] == 0,
           v[19] >= 1, v[21] > 0);
    printf("stat size=%d rss=%d rsslim=%d exit=%d\n",
           v[22] > 0, v[23] > 0, v[24] > 0, v[51] == 0);
    printf("stat masks blocked=%d ign=%d cgt=%d\n",
           (v[31] & (1L << (SIGUSR1 - 1))) != 0,
           (v[32] & (1L << (SIGUSR2 - 1))) != 0,
           (v[33] & (1L << (SIGUSR1 - 1))) != 0);
    FILE *sf = fopen("/proc/self/statm", "r");
    long pages[8];
    memset(pages, 0, sizeof pages);
    int count = sf ? fscanf(sf, "%ld %ld %ld %ld %ld %ld %ld", &pages[0], &pages[1],
                            &pages[2], &pages[3], &pages[4], &pages[5], &pages[6]) : 0;
    if (sf) fclose(sf);
    printf("statm count=%d size=%d resident=%d shared=%d text=%d data=%d\n",
           count == 7, pages[0] > 0, pages[1] > 0, pages[2] == 0, pages[3] > 0, pages[5] > 0);
    return 0;
}"##;

const STAT_FIELDS_EXPECTED: &str = "stat fields=1 count=52 pid=1 ppid=1 state=1\nstat text=1 stack=1\nstat data=1 brk=1\nstat args=1 env=1\nstat ids=1 threads=1 start=1\nstat size=1 rss=1 rsslim=1 exit=1\nstat masks blocked=1 ign=1 cgt=1\nstatm count=1 size=1 resident=1 shared=1 text=1 data=1\n";

const RSEQ_ABI: &str = r##"
typedef unsigned int u32;
typedef unsigned long u64;

#define SYS_write 64
#define SYS_exit_group 94
#define SYS_rseq 293

static long err;
static long sc(long n, long a, long b, long c, long d, long e, long f) {
    register long x8 asm("x8") = n;
    register long x0 asm("x0") = a;
    register long x1 asm("x1") = b;
    register long x2 asm("x2") = c;
    register long x3 asm("x3") = d;
    register long x4 asm("x4") = e;
    register long x5 asm("x5") = f;
    asm volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5) : "memory", "cc");
    long r = x0;
    if (r < 0 && r > -4096) { err = -r; return -1; }
    return r;
}
static int slen(const char *s) { int n = 0; while (s[n]) n++; return n; }
static void put(const char *s) { sc(SYS_write, 1, (long)s, slen(s), 0, 0, 0); }
static void putn(long v) {
    char b[32]; int i = 31; b[i] = 0; int neg = v < 0; unsigned long u = neg ? -v : v;
    do { b[--i] = '0' + (u % 10); u /= 10; } while (u);
    if (neg) b[--i] = '-';
    put(b + i);
}
typedef struct { u32 a, b; u64 c; u32 d, e, f; } __attribute__((aligned(32))) rq;

static void line(const char *name, long value) { put(name); put("="); putn(value); put("\n"); }

void _start(void) {
    rq r; for (unsigned i = 0; i < sizeof r; i++) ((char *)&r)[i] = 0;
    long x;
    err = 0;
    x = sc(SYS_rseq, (long)&r, 32, 0, 0x53053053, 0, 0);
    put("reg="); putn(x); put(" errno="); putn(err);
    put(" init="); putn(r.a == r.b && r.a < 1024);
    put(" cs="); putn(r.c == 0); put(" flags="); putn(r.d == 0); put("\n");
    err = 0;
    x = sc(SYS_rseq, (long)&r, 32, 0, 0x53053053, 0, 0);
    put("rereg_same="); putn(x < 0); put(" ebusy="); putn(err == 16); put(" einval="); putn(err == 22); put("\n");
    rq r2; for (unsigned i = 0; i < sizeof r2; i++) ((char *)&r2)[i] = 0;
    err = 0;
    x = sc(SYS_rseq, (long)&r2, 32, 0, 0x53053053, 0, 0);
    put("rereg_diff_err="); putn(err); put("\n");
    err = 0;
    x = sc(SYS_rseq, (long)&r, 32, 0, 0x11111111, 0, 0);
    put("sigchange_err="); putn(err); put("\n");
    err = 0;
    x = sc(SYS_rseq, (long)&r, 31, 0, 0x53053053, 0, 0);
    put("short_err="); putn(err); put("\n");
    err = 0;
    x = sc(SYS_rseq, ((long)&r) + 1, 32, 0, 0x53053053, 0, 0);
    put("misalign_err="); putn(err); put("\n");
    err = 0;
    x = sc(SYS_rseq, 0, 0, 1, 0, 0, 0);
    put("unreg_null_err="); putn(err); put("\n");
    err = 0;
    x = sc(SYS_rseq, (long)&r, 32, 1, 0x53053053, 0, 0);
    put("unreg="); putn(x); put(" err="); putn(err);
    put(" reset="); putn(r.a == 0 && r.b == 0xffffffffu); put("\n");
    err = 0;
    x = sc(SYS_rseq, (long)&r, 32, 1, 0x53053053, 0, 0);
    put("unreg_again_err="); putn(err); put("\n");
    err = 0;
    x = sc(SYS_rseq, (long)&r, 32, 0, 0x53053053, 0, 0);
    put("rereg_after_unreg="); putn(x == 0); put("\n");
    sc(SYS_exit_group, 0, 0, 0, 0, 0, 0);
    for (;;) {}
}"##;

const RSEQ_ABI_EXPECTED: &str = "reg=0 errno=0 init=1 cs=1 flags=1\nrereg_same=1 ebusy=1 einval=0\nrereg_diff_err=22\nsigchange_err=1\nshort_err=22\nmisalign_err=22\nunreg_null_err=22\nunreg=0 err=0 reset=1\nunreg_again_err=22\nrereg_after_unreg=1\n";

#[test]
fn kcmp_membarrier_affinity_and_cpu_identity_match_qemu() {
    compare("sched-abi", DIFF_ABI);
}

#[test]
fn process_vm_copies_and_short_affinity_follow_the_kernel() {
    // qemu-user reports ENOSYS for process_vm_* and rejects a sub-cpu_set_t mask from
    // sched_setaffinity. rox follows the kernel, whose behaviour was probed on the host.
    rox_expect(
        "process-vm",
        PROCESS_VM,
        &["-O2", "-static"],
        &[],
        PROCESS_VM_EXPECTED,
    );
}

#[test]
fn proc_self_stat_reports_the_full_kernel_field_set() {
    // qemu synthesises a 44-field /proc/self/stat, so the 52-field layout is checked against
    // rox directly. An environment variable makes the env_start/env_end range observable.
    let env = vec!["ROX_ABI_TEST=1".to_string()];
    rox_expect(
        "stat-fields",
        STAT_FIELDS,
        &["-O2", "-static"],
        &env,
        STAT_FIELDS_EXPECTED,
    );
}

#[test]
fn rseq_registration_abi_is_emulated() {
    // qemu-user returns ENOSYS for rseq, so the raw ABI is checked against the kernel
    // contract: registration, EBUSY/EPERM/EINVAL edges and the unregister reset.
    rox_expect(
        "rseq-abi",
        RSEQ_ABI,
        &["-O2", "-nostdlib", "-static", "-fno-builtin"],
        &[],
        RSEQ_ABI_EXPECTED,
    );
}
