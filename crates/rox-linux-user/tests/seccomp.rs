//! Seccomp host-kernel contract.
//!
//! The same C guest is compiled natively for x86-64 and cross-compiled for aarch64. It runs on
//! the host kernel and under rox's T0 runner, and the two stdout streams and exit statuses are
//! compared. Every printed value is a boolean, a fixed structure size or a wait status, so the
//! output is deterministic.
//!
//! The guest covers strict mode (a disallowed syscall dies with SIGKILL, while write and _exit
//! still run), the no-new-privileges requirement for filter mode, classic-BPF validation
//! (empty, oversized, misaligned and out-of-bounds loads, unsupported opcodes, bad jumps, null
//! program pointers), GET_ACTION_AVAIL and GET_NOTIF_SIZES, the install flags, and the actions
//! ALLOW/ERRNO/LOG/TRACE/TRAP/KILL_THREAD/KILL_PROCESS. Errno clamping to MAX_ERRNO, the
//! zero-errno case, filter stacking and the SIGSYS wait status are checked directly.
//!
//! The test is bounded: every child is reaped by the guest's own waitpid and no run needs more
//! than the fixed step budget. It skips when either C compiler is unavailable or the host kernel
//! has no seccomp support.
//!
//! qemu-user is not used as the reference because it does not implement guest seccomp filters;
//! the kernel contract itself is the reference, exactly as for the legacy-AIO test.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const HOST_CC: &str = "cc";
const STEP_BUDGET: u64 = 50_000_000;

const GUEST: &str = r###"// Seccomp contract guest: one source for the aarch64 guest under rox and for the x86-64
// host-kernel reference. Raw syscalls only, so both builds issue the same requests; the
// system call numbers come from the target's own <sys/syscall.h>.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static void put(const char *key, long value) { printf("%s=%ld\n", key, value); }
static void putb(const char *key, int value) { printf("%s=%d\n", key, value ? 1 : 0); }

static int install(struct sock_filter *filter, unsigned len, unsigned flags) {
    struct sock_fprog prog = { .len = (unsigned short)len, .filter = filter };
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, flags, &prog);
}

static int action_avail(uint32_t action) {
    uint32_t value = action;
    return (int)syscall(SYS_seccomp, SECCOMP_GET_ACTION_AVAIL, 0, &value);
}

// LD nr; JEQ target -> RET action; RET ALLOW
static void match_nr(struct sock_filter *filter, uint32_t target, uint32_t action) {
    filter[0].code = BPF_LD | BPF_W | BPF_ABS;
    filter[0].jt = 0;
    filter[0].jf = 0;
    filter[0].k = (uint32_t)offsetof(struct seccomp_data, nr);
    filter[1].code = BPF_JMP | BPF_JEQ | BPF_K;
    filter[1].jt = 0;
    filter[1].jf = 1;
    filter[1].k = target;
    filter[2].code = BPF_RET | BPF_K;
    filter[2].jt = 0;
    filter[2].jf = 0;
    filter[2].k = action;
    filter[3].code = BPF_RET | BPF_K;
    filter[3].jt = 0;
    filter[3].jf = 0;
    filter[3].k = SECCOMP_RET_ALLOW;
}

static void report_wait(const char *label, pid_t pid) {
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) {
        printf("%s=wait-failed\n", label);
        return;
    }
    printf("%s signaled=%d sig=%d exit=%d\n", label, WIFSIGNALED(status),
           WIFSIGNALED(status) ? WTERMSIG(status) : 0,
           WIFEXITED(status) ? WEXITSTATUS(status) : 0);
}

static volatile sig_atomic_t trapped;
static void on_sigsys(int signo, siginfo_t *info, void *context) {
    (void)info;
    (void)context;
    trapped = signo;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);

    struct sock_filter allow_all[] = { BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW) };

    /* Strict mode: the fixed whitelist kills a disallowed syscall with SIGKILL. */
    pid_t pid = fork();
    if (pid == 0) {
        if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT, 0, 0, 0) != 0) syscall(SYS_exit, 30);
        syscall(SYS_getpid);
        syscall(SYS_exit, 31);
    }
    report_wait("strict_prctl_kill", pid);

    pid = fork();
    if (pid == 0) {
        if (syscall(SYS_seccomp, SECCOMP_SET_MODE_STRICT, 0, 0) != 0) syscall(SYS_exit, 40);
        syscall(SYS_write, 1, (long)"strict-write\n", 13);
        syscall(SYS_exit, 0);
    }
    report_wait("strict_write", pid);

    put("get_seccomp_disabled", prctl(PR_GET_SECCOMP));

    /* Filter mode requires no_new_privs unless the caller is privileged. */
    if (geteuid() != 0) {
        pid = fork();
        if (pid == 0) {
            struct sock_fprog prog = { .len = 1, .filter = allow_all };
            errno = 0;
            long r = syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &prog);
            syscall(SYS_exit, r == -1 && errno == EACCES ? 0 : 1);
        }
        report_wait("no_nnp_eacces", pid);
    }

    errno = 0;
    putb("nnp_extra_einval", prctl(PR_SET_NO_NEW_PRIVS, 1, 1, 0, 0) == -1 && errno == EINVAL);
    putb("nnp", prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0);
    put("get_nnp", prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0));

    /* Invalid programs must be rejected without changing the chain. */
    struct sock_filter bad[2];
    struct sock_fprog bad_prog = { .len = 2, .filter = bad };
    memset(bad, 0, sizeof bad);
    bad[0].code = BPF_LD | BPF_W | BPF_ABS;
    bad[0].k = 0;
    bad[1].code = BPF_LD | BPF_IMM; /* last instruction is not a return */
    errno = 0;
    putb("bad_last_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &bad_prog) == -1 && errno == EINVAL);
    bad[1].code = BPF_RET | BPF_K;
    bad[1].k = SECCOMP_RET_ALLOW;
    bad[0].k = 3;
    errno = 0;
    putb("bad_align_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &bad_prog) == -1 && errno == EINVAL);
    bad[0].k = 64;
    errno = 0;
    putb("bad_oob_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &bad_prog) == -1 && errno == EINVAL);
    bad[0].code = BPF_LDX | BPF_W | BPF_ABS;
    bad[0].k = 0;
    errno = 0;
    putb("bad_ldx_abs_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &bad_prog) == -1 && errno == EINVAL);
    bad[0].code = BPF_ST;
    bad[0].k = 16;
    errno = 0;
    putb("bad_scratch_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &bad_prog) == -1 && errno == EINVAL);
    bad[0].code = BPF_ALU | BPF_MOD | BPF_K;
    bad[0].k = 1;
    errno = 0;
    putb("bad_mod_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &bad_prog) == -1 && errno == EINVAL);
    bad[0].code = BPF_JMP | BPF_JEQ | BPF_K;
    bad[0].jt = 5;
    bad[0].jf = 0;
    bad[0].k = 1;
    errno = 0;
    putb("bad_jump_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &bad_prog) == -1 && errno == EINVAL);
    struct sock_fprog empty = { .len = 0, .filter = bad };
    errno = 0;
    putb("bad_empty_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &empty) == -1 && errno == EINVAL);
    struct sock_fprog null_filter = { .len = 1, .filter = NULL };
    errno = 0;
    putb("bad_null_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0, &null_filter) == -1 && errno == EINVAL);
    errno = 0;
    putb("bad_op_einval", syscall(SYS_seccomp, 9, 0, 0) == -1 && errno == EINVAL);
    errno = 0;
    putb("strict_flags_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_STRICT, 1, 0) == -1 && errno == EINVAL);
    errno = 0;
    putb("prctl_mode0_einval", prctl(PR_SET_SECCOMP, 0, 0, 0, 0) == -1 && errno == EINVAL);
    errno = 0;
    putb("prctl_mode3_einval", prctl(PR_SET_SECCOMP, 3, 0, 0, 0) == -1 && errno == EINVAL);

    /* Action availability and notification sizes. */
    putb("av_kill_process", action_avail(SECCOMP_RET_KILL_PROCESS) == 0);
    putb("av_kill_thread", action_avail(SECCOMP_RET_KILL_THREAD) == 0);
    putb("av_trap", action_avail(SECCOMP_RET_TRAP) == 0);
    putb("av_errno", action_avail(SECCOMP_RET_ERRNO) == 0);
    putb("av_trace", action_avail(SECCOMP_RET_TRACE) == 0);
    putb("av_log", action_avail(SECCOMP_RET_LOG) == 0);
    putb("av_allow", action_avail(SECCOMP_RET_ALLOW) == 0);
    putb("av_data_unsupported", action_avail(SECCOMP_RET_ERRNO | 5) == -1);
    putb("av_unknown_unsupported", action_avail(0x12340000u) == -1);
    errno = 0;
    putb("av_flags_einval", syscall(SYS_seccomp, SECCOMP_GET_ACTION_AVAIL, 1, &bad) == -1 && errno == EINVAL);
    errno = 0;
    putb("av_null_efault", syscall(SYS_seccomp, SECCOMP_GET_ACTION_AVAIL, 0, NULL) == -1 && errno == EFAULT);
    struct seccomp_notif_sizes sizes;
    memset(&sizes, 0, sizeof sizes);
    putb("notif_sizes", syscall(SYS_seccomp, SECCOMP_GET_NOTIF_SIZES, 0, &sizes) == 0);
    put("notif_size", sizes.seccomp_notif);
    put("notif_resp_size", sizes.seccomp_notif_resp);
    put("notif_data_size", sizes.seccomp_data);
    errno = 0;
    putb("notif_flags_einval", syscall(SYS_seccomp, SECCOMP_GET_NOTIF_SIZES, 1, &sizes) == -1 && errno == EINVAL);
    errno = 0;
    putb("notif_null_efault", syscall(SYS_seccomp, SECCOMP_GET_NOTIF_SIZES, 0, NULL) == -1 && errno == EFAULT);

    /* Filter-installation flags. */
    errno = 0;
    putb("flag_tsync", install(allow_all, 1, SECCOMP_FILTER_FLAG_TSYNC) == 0);
    errno = 0;
    putb("flag_log", install(allow_all, 1, SECCOMP_FILTER_FLAG_LOG) == 0);
    errno = 0;
    putb("flag_spec_allow", install(allow_all, 1, SECCOMP_FILTER_FLAG_SPEC_ALLOW) == 0);
    errno = 0;
    putb("flag_tsync_esrch", install(allow_all, 1, SECCOMP_FILTER_FLAG_TSYNC_ESRCH) == 0);
    errno = 0;
    putb("flag_unknown_einval", install(allow_all, 1, 1u << 6) == -1 && errno == EINVAL);
    errno = 0;
    putb("flag_waitkill_einval", install(allow_all, 1, SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV) == -1 && errno == EINVAL);

    /* Kill actions end a child with SIGSYS; KILL_PROCESS is uncatchable. */
    pid = fork();
    if (pid == 0) {
        struct sock_filter kill[4];
        match_nr(kill, SYS_getpid, SECCOMP_RET_KILL_THREAD);
        if (install(kill, 4, 0) != 0) syscall(SYS_exit, 50);
        syscall(SYS_getpid);
        syscall(SYS_exit, 51);
    }
    report_wait("kill_thread", pid);

    pid = fork();
    if (pid == 0) {
        struct sigaction action;
        memset(&action, 0, sizeof action);
        action.sa_sigaction = on_sigsys;
        action.sa_flags = SA_SIGINFO;
        sigaction(SIGSYS, &action, NULL);
        struct sock_filter kill[4];
        match_nr(kill, SYS_getpid, SECCOMP_RET_KILL_PROCESS);
        if (install(kill, 4, 0) != 0) syscall(SYS_exit, 60);
        syscall(SYS_getpid);
        syscall(SYS_exit, 61);
    }
    report_wait("kill_process", pid);

    /* ERRNO, and its clamp to MAX_ERRNO. */
    struct sock_filter filter[4];
    match_nr(filter, SYS_getpid, SECCOMP_RET_ERRNO | 77);
    errno = 0;
    putb("errno_install", install(filter, 4, 0) == 0);
    errno = 0;
    putb("errno_getpid", syscall(SYS_getpid) == -1 && errno == 77);
    putb("allow_getppid", syscall(SYS_getppid) > 0);
    put("get_seccomp_filter", prctl(PR_GET_SECCOMP));
    errno = 0;
    putb("strict_after_filter_einval", syscall(SYS_seccomp, SECCOMP_SET_MODE_STRICT, 0, 0) == -1 && errno == EINVAL);

    match_nr(filter, SYS_getuid, SECCOMP_RET_ERRNO);
    errno = 0;
    putb("errno_zero_install", install(filter, 4, 0) == 0);
    errno = 0;
    putb("errno_zero", syscall(SYS_getuid) == 0 && errno == 0);

    match_nr(filter, SYS_geteuid, SECCOMP_RET_ERRNO | 0xffff);
    errno = 0;
    putb("errno_clamp_install", install(filter, 4, 0) == 0);
    errno = 0;
    putb("errno_clamp", syscall(SYS_geteuid) == -1 && errno == 4095);

    match_nr(filter, SYS_getgid, SECCOMP_RET_LOG);
    errno = 0;
    putb("log_install", install(filter, 4, 0) == 0);
    errno = 0;
    putb("log_allows", syscall(SYS_getgid) >= 0 && errno == 0);

    match_nr(filter, SYS_gettid, SECCOMP_RET_TRACE);
    errno = 0;
    putb("trace_install", install(filter, 4, 0) == 0);
    errno = 0;
    putb("trace_enosys", syscall(SYS_gettid) == -1 && errno == ENOSYS);

    /* TRAP delivers a forced SIGSYS and does not run the syscall. */
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_sigaction = on_sigsys;
    action.sa_flags = SA_SIGINFO;
    sigaction(SIGSYS, &action, NULL);
    match_nr(filter, SYS_getegid, SECCOMP_RET_TRAP);
    errno = 0;
    putb("trap_install", install(filter, 4, 0) == 0);
    errno = 0;
    trapped = 0;
    syscall(SYS_getegid);
    putb("trap_sigsys", trapped == SIGSYS);

    /* prctl(PR_SET_SECCOMP) installs another filter and reports mode 2. */
    struct sock_fprog prctl_prog = { .len = 1, .filter = allow_all };
    errno = 0;
    putb("prctl_filter", prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prctl_prog, 0, 0) == 0);
    put("get_seccomp_prctl", prctl(PR_GET_SECCOMP));

    return 0;
}"###;

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping seccomp guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping seccomp guest: {CROSS_CC} is missing");
        return None;
    }
    if !have(HOST_CC) {
        eprintln!("skipping seccomp guest: no host C compiler for the kernel reference");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-seccomp-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(compiler: &str, dir: &Path, name: &str, extra: &[&str]) -> Option<PathBuf> {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, GUEST).unwrap();
    let exe = dir.join(name);
    let output = Command::new(compiler)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(extra)
        .output()
        .ok()?;
    if !output.status.success() {
        eprintln!(
            "skipping seccomp guest: {compiler} failed for {name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    Some(exe)
}

/// Run the cross-compiled guest under rox's T0 runner, capturing stdout and the exit code.
fn rox(image: &Path) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: STEP_BUDGET,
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

/// Run the native reference binary.
fn host(image: &Path) -> Option<(Vec<u8>, i32)> {
    let output = Command::new(image).output().ok()?;
    Some((output.stdout, output.status.code().unwrap_or(-1)))
}

#[test]
fn seccomp_contract_matches_the_host_kernel() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("contract");
    let Some(guest) = compile(CROSS_CC, &dir, "guest", &["-O2", "-static"]) else {
        return;
    };
    let (rox_out, rox_code) = rox(&guest);
    let Some(reference) = compile(HOST_CC, &dir, "host", &["-O2"]) else {
        return;
    };
    let Some((host_out, host_code)) = host(&reference) else {
        eprintln!("skipping seccomp guest: the host reference did not run");
        return;
    };
    let host_text = String::from_utf8_lossy(&host_out).into_owned();
    if !host_text.contains("get_seccomp_disabled=0") {
        eprintln!("skipping seccomp guest: the host kernel has no CONFIG_SECCOMP");
        return;
    }
    let rox_text = String::from_utf8_lossy(&rox_out).into_owned();
    assert_eq!(
        rox_text, host_text,
        "seccomp: rox stdout differs from the host-kernel contract"
    );
    assert_eq!(
        rox_code, host_code,
        "seccomp: rox exit status differs from the host-kernel contract"
    );
    assert_eq!(rox_code, 0, "seccomp: the contract guest failed");
}
