//! The tracked guest process table as /proc/<pid> exposes it.
//!
//! A guest forks a child, gives it a name and a pipe descriptor, then inspects /proc from the
//! parent while the child is alive. The guest prints only booleans, so the test asserts the
//! contract without depending on host pids or scheduler interleaving. qemu-user passes most of
//! /proc through to the host, which makes these paths non-deterministic there; the deterministic
//! /proc/self surface is compared against qemu by the existing events tests instead.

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
        eprintln!("skipping proc process guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping proc process guest: {CROSS_CC} is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-proc-{label}-{}", std::process::id()));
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
        .args(["-O2", "-static", "-Wall", "-Wno-unused-result"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

fn rox(image: &Path) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: 50_000_000,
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

const PROCTABLE: &str = r##"#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

static int slurp(const char *path, char *buf, size_t size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, buf, size - 1);
    close(fd);
    if (n < 0) return -1;
    buf[n] = 0;
    return (int)n;
}

static int link_target(const char *path, char *buf, size_t size) {
    ssize_t n = readlink(path, buf, size - 1);
    if (n < 0) return -1;
    buf[n] = 0;
    return (int)n;
}

static int dir_names(const char *path, char names[][64], int max) {
    DIR *dir = opendir(path);
    if (!dir) return -1;
    struct dirent *entry;
    int count = 0;
    while ((entry = readdir(dir))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        if (count < max) {
            snprintf(names[count], 64, "%s", entry->d_name);
            count++;
        }
    }
    closedir(dir);
    return count;
}

static int has_name(char names[][64], int count, const char *name) {
    for (int i = 0; i < count; i++)
        if (!strcmp(names[i], name)) return 1;
    return 0;
}

static int collect_numeric(const char *path, long *out, int max) {
    char names[256][64];
    int count = dir_names(path, names, 256);
    int found = 0;
    for (int i = 0; i < count; i++) {
        char *end = NULL;
        long value = strtol(names[i], &end, 10);
        if (end && *end == 0 && value > 0 && found < max) out[found++] = value;
    }
    return found;
}

static int contains(const char *buf, const char *needle) {
    return strstr(buf, needle) != NULL;
}

int main(void) {
    setbuf(stdout, NULL);
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        printf("pipe=0\n");
        return 2;
    }
    pid_t child = fork();
    if (child < 0) {
        printf("fork=0\n");
        return 2;
    }
    if (child == 0) {
        prctl(PR_SET_NAME, "roxchild", 0, 0, 0);
        char byte;
        while (read(pipefd[0], &byte, 1) < 0 && errno == EINTR) {
        }
        _exit(0);
    }
    pid_t self = getpid();
    char path[256];
    char buf[16384];
    char target[4096];
    char names[256][64];
    char needle[128];

    long pids[64];
    int npids = collect_numeric("/proc", pids, 64);
    int has_init = 0, has_self = 0, has_child = 0, only_tracked = 1;
    for (int i = 0; i < npids; i++) {
        if (pids[i] == 1) has_init = 1;
        if (pids[i] == self) has_self = 1;
        if (pids[i] == child) has_child = 1;
        if (pids[i] != 1 && pids[i] != self && pids[i] != child) only_tracked = 0;
    }
    printf("proc_list=%d init_entry=%d self_entry=%d child_entry=%d no_host_pids=%d\n",
           npids >= 3, has_init, has_self, has_child, only_tracked);

    // A live PR_SET_NAME must be visible through the caller's task entry too.
    prctl(PR_SET_NAME, "roxparent", 0, 0, 0);
    long self_tid = syscall(SYS_gettid);
    snprintf(path, sizeof path, "/proc/self/task/%ld/comm", self_tid);
    int self_n = slurp(path, buf, sizeof buf);
    printf("self_task_comm=%d name=%d\n", self_n > 0, !strcmp(buf, "roxparent\n"));

    snprintf(path, sizeof path, "/proc/%d/stat", (int)child);
    int n = slurp(path, buf, sizeof buf);
    long pid = 0, ppid = 0;
    char comm[64] = {0};
    char state = 0;
    if (n > 0) sscanf(buf, "%ld (%63[^)]) %c %ld", &pid, comm, &state, &ppid);
    int spaces = 0;
    for (int i = 0; i < n; i++)
        if (buf[i] == ' ') spaces++;
    printf("child_stat=%d pid=%d comm=%d state=%d ppid=%d fields=%d\n", n > 0, pid == child,
           !strcmp(comm, "roxchild"), state >= 'A' && state <= 'Z', ppid == self,
           spaces + 1 >= 50);

    snprintf(path, sizeof path, "/proc/%d/status", (int)child);
    n = slurp(path, buf, sizeof buf);
    snprintf(needle, sizeof needle, "\nTgid:\t%d\n", (int)child);
    int tgid_ok = contains(buf, needle);
    snprintf(needle, sizeof needle, "\nPPid:\t%d\n", (int)self);
    printf("child_status=%d name=%d tgid=%d ppid=%d\n", n > 0,
           contains(buf, "Name:\troxchild\n"), tgid_ok, contains(buf, needle));

    snprintf(path, sizeof path, "/proc/%d/comm", (int)child);
    n = slurp(path, buf, sizeof buf);
    printf("child_comm=%d\n", n > 0 && !strcmp(buf, "roxchild\n"));

    snprintf(path, sizeof path, "/proc/%d/cmdline", (int)child);
    n = slurp(path, buf, sizeof buf);
    printf("child_cmdline=%d\n", n > 0 && buf[0] == '/');

    snprintf(path, sizeof path, "/proc/%d/maps", (int)child);
    n = slurp(path, buf, sizeof buf);
    printf("child_maps=%d stack=%d\n", n > 0 && contains(buf, "-"), contains(buf, "[stack]"));

    snprintf(path, sizeof path, "/proc/%d/cwd", (int)child);
    int link = link_target(path, target, sizeof target);
    printf("child_cwd=%d absolute=%d\n", link > 0, link > 0 && target[0] == '/');
    snprintf(path, sizeof path, "/proc/%d/exe", (int)child);
    link = link_target(path, target, sizeof target);
    printf("child_exe=%d absolute=%d\n", link > 0, link > 0 && target[0] == '/');

    snprintf(path, sizeof path, "/proc/%d/fd", (int)child);
    int nfds = dir_names(path, names, 256);
    snprintf(needle, sizeof needle, "%d", pipefd[0]);
    printf("child_fd_dir=%d pipe_fd=%d\n", nfds > 0, has_name(names, nfds, needle));
    snprintf(path, sizeof path, "/proc/%d/fd/%d", (int)child, pipefd[0]);
    link = link_target(path, target, sizeof target);
    printf("child_fd_link=%d pipe=%d\n", link > 0, link > 0 && contains(target, "pipe:"));
    snprintf(path, sizeof path, "/proc/%d/fdinfo/%d", (int)child, pipefd[0]);
    n = slurp(path, buf, sizeof buf);
    printf("child_fdinfo=%d pos=%d\n", n > 0, contains(buf, "pos:"));

    snprintf(path, sizeof path, "/proc/%d/task", (int)child);
    int ntids = dir_names(path, names, 256);
    snprintf(needle, sizeof needle, "%d", (int)child);
    printf("child_task_dir=%d leader=%d\n", ntids > 0, has_name(names, ntids, needle));
    snprintf(path, sizeof path, "/proc/%d/task/%d/stat", (int)child, (int)child);
    n = slurp(path, buf, sizeof buf);
    pid = 0;
    if (n > 0) sscanf(buf, "%ld", &pid);
    printf("child_task_stat=%d tid=%d\n", n > 0, pid == child);
    snprintf(path, sizeof path, "/proc/%d/task/%d/status", (int)child, (int)child);
    n = slurp(path, buf, sizeof buf);
    snprintf(needle, sizeof needle, "\nTgid:\t%d\n", (int)child);
    printf("child_task_status=%d tgid=%d\n", n > 0, contains(buf, needle));
    snprintf(path, sizeof path, "/proc/%d/task/%d/comm", (int)child, (int)child);
    n = slurp(path, buf, sizeof buf);
    printf("child_task_comm=%d name=%d\n", n > 0, !strcmp(buf, "roxchild\n"));

    n = slurp("/proc/1/stat", buf, sizeof buf);
    pid = 0;
    comm[0] = 0;
    if (n > 0) sscanf(buf, "%ld (%63[^)])", &pid, comm);
    printf("init_stat=%d pid=%d comm=%d\n", n > 0, pid == 1, !strcmp(comm, "init"));
    n = slurp("/proc/1/status", buf, sizeof buf);
    printf("init_status=%d tgid=%d\n", n > 0, contains(buf, "\nTgid:\t1\n"));
    n = slurp("/proc/1/cmdline", buf, sizeof buf);
    printf("init_cmdline=%d\n", n > 0);
    link = link_target("/proc/1/cwd", target, sizeof target);
    printf("init_cwd=%d root=%d\n", link > 0, link > 0 && !strcmp(target, "/"));
    link = link_target("/proc/1/exe", target, sizeof target);
    printf("init_exe=%d\n", link > 0 && !strcmp(target, "/sbin/init"));
    n = slurp("/proc/1/maps", buf, sizeof buf);
    printf("init_maps=%d empty=%d\n", n >= 0, n == 0);
    n = slurp("/proc/1/task/1/stat", buf, sizeof buf);
    pid = 0;
    if (n > 0) sscanf(buf, "%ld", &pid);
    printf("init_task=%d tid=%d\n", n > 0, pid == 1);
    printf("init_fd_dir=%d\n", dir_names("/proc/1/fd", names, 256) >= 0);

    struct stat st;
    snprintf(path, sizeof path, "/proc/%d/stat", (int)child + 10000);
    errno = 0;
    printf("unknown_pid=%d\n", stat(path, &st) < 0 && errno == ENOENT);
    snprintf(path, sizeof path, "/proc/%d/fd/9999", (int)child);
    errno = 0;
    printf("unknown_fd=%d\n", readlink(path, target, sizeof target) < 0 && errno == ENOENT);

    (void)write(pipefd[1], "x", 1);
    // WNOWAIT observes the exit without reaping it, so the process table still holds the
    // zombie while the parent inspects /proc.
    siginfo_t info;
    memset(&info, 0, sizeof info);
    int waited = waitid(P_PID, (id_t)child, &info, WEXITED | WNOWAIT);
    printf("zombie_wait=%d\n", waited == 0 && info.si_pid == child);
    snprintf(path, sizeof path, "/proc/%d/stat", (int)child);
    n = slurp(path, buf, sizeof buf);
    state = 0;
    if (n > 0) {
        char *close = strrchr(buf, ')');
        if (close && close[1] == ' ') state = close[2];
    }
    printf("zombie_stat=%d state=%d\n", n > 0, state == 'Z');
    snprintf(path, sizeof path, "/proc/%d/maps", (int)child);
    n = slurp(path, buf, sizeof buf);
    printf("zombie_maps_empty=%d\n", n == 0);
    int status = 0;
    (void)waitpid(child, &status, 0);
    snprintf(path, sizeof path, "/proc/%d", (int)child);
    errno = 0;
    printf("after_wait_gone=%d\n", stat(path, &st) < 0 && errno == ENOENT);
    return 0;
}
"##;

fn rootfs() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/rootfs");
    let busybox = root.join("bin/busybox");
    busybox.is_file().then_some(root)
}

/// A ps-style applet must enumerate the guest process table and nothing else.
#[test]
fn busybox_ps_lists_only_guest_processes() {
    let Some(rootfs) = rootfs() else {
        eprintln!("skipping busybox ps: testdata/rootfs is missing");
        return;
    };
    let busybox = rootfs.join("bin/busybox");
    let out_path = std::env::temp_dir().join(format!("rox-ps-{}.out", std::process::id()));
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: 50_000_000,
        sysroot: Some(rootfs),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = busybox.to_string_lossy().into_owned();
    let status = run_static_with(&path, &[path.clone(), "ps".to_string()], &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run busybox ps: {error}"));
    let text = String::from_utf8(std::fs::read(&out_path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&out_path);
    assert_eq!(status.code, 0, "{text}");
    let rows: Vec<&str> = text
        .lines()
        .filter(|line| {
            line.split_whitespace()
                .next()
                .is_some_and(|pid| !pid.is_empty() && pid.bytes().all(|byte| byte.is_ascii_digit()))
        })
        .collect();
    assert_eq!(rows.len(), 2, "expected init and self only:\n{text}");
    assert!(rows.iter().any(|row| row.contains("/sbin/init")), "{text}");
    assert!(rows.iter().any(|row| row.contains("busybox ps")), "{text}");
}

#[test]
fn guest_proc_table_exposes_only_tracked_processes() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("table");
    let image = compile(&dir, "proctable", PROCTABLE);
    let (out, code) = rox(&image);
    let text = String::from_utf8_lossy(&out).into_owned();
    assert_eq!(code, 0, "guest failed:\n{text}");
    for key in [
        "proc_list",
        "init_entry",
        "self_entry",
        "child_entry",
        "no_host_pids",
        "self_task_comm",
        "child_stat",
        "child_status",
        "child_comm",
        "child_cmdline",
        "child_maps",
        "child_cwd",
        "child_exe",
        "child_fd_dir",
        "child_fd_link",
        "child_fdinfo",
        "child_task_dir",
        "child_task_stat",
        "child_task_status",
        "child_task_comm",
        "init_stat",
        "init_status",
        "init_cmdline",
        "init_cwd",
        "init_exe",
        "init_maps",
        "init_task",
        "init_fd_dir",
        "unknown_pid",
        "unknown_fd",
        "zombie_wait",
        "zombie_stat",
        "zombie_maps_empty",
        "after_wait_gone",
    ] {
        assert!(
            text.contains(&format!("{key}=")),
            "missing {key} in:\n{text}"
        );
    }
    for token in text.split_whitespace() {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        assert_eq!(value, "1", "{key} reported {value} in:\n{text}");
    }
}
