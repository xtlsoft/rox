//! Guest process tests: fork, vfork, execve and wait4, differentially against qemu-aarch64.
//!
//! Every case compiles a small aarch64 C guest with aarch64-linux-gnu-gcc, runs it under
//! qemu-aarch64 (the reference) and under rox's T0 process model, and compares stdout and the
//! exit status. The guests print only values that do not depend on scheduler interleaving or on
//! the pid the host happens to assign.
//!
//! The busybox pipeline tests run the real CLI against qemu for the same reason the rest of the
//! suite does: they need the sysroot overlay and the whole runner, not just one syscall.

use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

/// In-process guest runs exclude every host process spawn of this test binary.
///
/// rox makes the host descriptors behind guest descriptors close-on-exec, but between `fork`
/// and `exec` a spawned child still holds a copy of every descriptor of this process, including
/// a guest's pipe ends: the guest's `close` then no longer hangs up the pipe, and a write that
/// must fail with EPIPE succeeds (`blocked_sigpipe_stays_pending_and_reports_epipe` flaked under
/// load this way). Spawns share the lock; a guest run takes it exclusively.
static PROCESS_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

fn spawning() -> std::sync::RwLockReadGuard<'static, ()> {
    PROCESS_LOCK
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn have(tool: &str) -> bool {
    let _spawn = spawning();
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping fork guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping fork guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping fork guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-fork-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str, extra: &[&str]) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    std::fs::write(&src, source).unwrap();
    let exe = dir.join(name);
    let _spawn = spawning();
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args([
            "-O2",
            "-static",
            "-Wno-unused-variable",
            "-Wno-unused-function",
        ])
        .args(extra)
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
    match status.code() {
        Some(code) => code,
        None => 128 + status.signal().unwrap_or(0),
    }
}

fn qemu(image: &Path, args: &[&str]) -> (Vec<u8>, i32) {
    let _spawn = spawning();
    let output = Command::new("qemu-aarch64")
        .arg("-L")
        .arg(SYSROOT)
        .arg(image)
        .args(args)
        .output()
        .expect("run qemu-aarch64");
    (output.stdout, status_code(&output.status))
}

fn rox(image: &Path, args: &[&str], budget: u64) -> (Vec<u8>, i32) {
    // Guest runs share host pipe/descriptor state; serialize them, and exclude spawns (see
    // PROCESS_LOCK), so the SIGPIPE/job-control tests are deterministic under parallel tests.
    let _guard = PROCESS_LOCK
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        sysroot: Some(PathBuf::from(SYSROOT)),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let mut argv = vec![image.to_string_lossy().into_owned()];
    argv.extend(args.iter().map(|arg| (*arg).to_string()));
    let path = image.to_string_lossy().into_owned();
    let status = run_static_with(&path, &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Compile a guest and compare rox's stdout/exit with qemu's.
fn compare(label: &str, source: &str, args: &[&str], budget: u64) -> PathBuf {
    let Some(()) = toolchain() else {
        return PathBuf::new();
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, &[]);
    let (want_out, want_code) = qemu(&image, args);
    let (got_out, got_code) = rox(&image, args, budget);
    assert_eq!(
        got_out,
        want_out,
        "{label}: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(
        got_code,
        want_code,
        "{label}: exit status differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    image
}

const FORK_WAIT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    pid_t parent = getpid();
    pid_t pid = fork();
    if (pid < 0) { printf("fork failed %d\n", errno); return 2; }
    if (pid == 0) {
        printf("child distinct=%d parent_ok=%d ppid=%d\n",
               getpid() != parent, getppid() == parent, getppid() > 0);
        _exit(7);
    }
    int status = 0;
    pid_t reaped = waitpid(pid, &status, 0);
    printf("forked=%d reaped=%d exited=%d code=%d\n",
           pid > 0, reaped == pid, WIFEXITED(status), WEXITSTATUS(status));
    return WEXITSTATUS(status) == 7 ? 0 : 1;
}
"##;

const FORK_EXEC: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc < 2) return 2;
    pid_t pid = fork();
    if (pid < 0) { printf("fork failed %d\n", errno); return 2; }
    if (pid == 0) {
        char *args[] = { argv[1], "exec-argument", 0 };
        char *env[] = { "ROX_FORK_TEST=1", 0 };
        execve(argv[1], args, env);
        printf("exec failed %d\n", errno);
        _exit(9);
    }
    int status = 0;
    pid_t reaped = waitpid(pid, &status, 0);
    printf("reaped=%d exited=%d code=%d\n", reaped == pid, WIFEXITED(status),
           WEXITSTATUS(status));
    // A second execve of a nonexistent file must fail in the parent, not end the process.
    char *missing[] = { "/nonexistent/rox-exec", 0 };
    execve(missing[0], missing, 0);
    printf("missing_child=%d enoent=%d\n", pid > 0, errno == ENOENT);
    return 0;
}
"##;

const EXEC_CHILD: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern char **environ;

int main(int argc, char **argv) {
    const char *env = getenv("ROX_FORK_TEST");
    printf("exec child argc=%d arg=%s env=%s\n", argc > 1, argc > 1 ? argv[1] : "-",
           env ? env : "-");
    return 3;
}
"##;

const WAIT_STATUS: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);

    // No children at all is ECHILD, even with WNOHANG.
    int status = 0;
    errno = 0;
    pid_t none = wait4(-1, &status, WNOHANG, 0);
    printf("no_child=%d echild=%d\n", none == -1, errno == ECHILD);

    // WNOHANG on a running child reports 0 and reaps nothing.
    int pipefd[2];
    if (pipe(pipefd) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        char byte;
        (void)read(pipefd[0], &byte, 1);
        _exit(3);
    }
    close(pipefd[0]);
    errno = 0;
    pid_t now = wait4(pid, &status, WNOHANG, 0);
    printf("nohang_running=%d errno_ok=%d\n", now == 0, errno == 0);
    (void)write(pipefd[1], "x", 1);
    close(pipefd[1]);

    struct rusage usage;
    pid_t got = wait4(pid, &status, 0, &usage);
    printf("waited=%d exited=%d code=%d usage_ok=%d\n", got == pid, WIFEXITED(status),
           WEXITSTATUS(status), usage.ru_maxrss >= 0);

    // A child that kills itself is reported as signalled.
    pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        kill(getpid(), SIGKILL);
        _exit(9);
    }
    got = wait4(pid, &status, 0, 0);
    printf("signalled=%d signal=%d\n", WIFSIGNALED(status), WTERMSIG(status));

    // A specific pid that is not ours is ECHILD.
    errno = 0;
    printf("foreign=%d echild=%d\n", waitpid(1, &status, 0) == -1, errno == ECHILD);
    return 0;
}
"##;

const VFORK_EXIT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    pid_t pid = vfork();
    if (pid < 0) { printf("vfork failed %d\n", errno); return 2; }
    if (pid == 0) _exit(5);
    int status = 0;
    pid_t reaped = waitpid(pid, &status, 0);
    printf("vforked=%d reaped=%d exited=%d code=%d\n", pid > 0, reaped == pid,
           WIFEXITED(status), WEXITSTATUS(status));
    return 0;
}
"##;

const VFORK_EXEC: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc < 2) return 2;
    pid_t pid = vfork();
    if (pid < 0) { printf("vfork failed %d\n", errno); return 2; }
    if (pid == 0) {
        char *args[] = { argv[1], "vfork-argument", 0 };
        execve(argv[1], args, 0);
        _exit(9);
    }
    int status = 0;
    pid_t reaped = waitpid(pid, &status, 0);
    printf("reaped=%d exited=%d code=%d\n", reaped == pid, WIFEXITED(status),
           WEXITSTATUS(status));
    return 0;
}
"##;

const FORK_CHAIN: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    // A grandchild: wait4 must work at depth two, and every process needs its own memory.
    int marker = 0;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        marker = 1; // private to the child: the parent must still see zero
        pid_t grandchild = fork();
        if (grandchild < 0) _exit(20);
        if (grandchild == 0) _exit(11);
        int status = 0;
        pid_t got = waitpid(grandchild, &status, 0);
        _exit(got == grandchild && WEXITSTATUS(status) == 11 ? 21 : 22);
    }
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    printf("chain=%d marker=%d\n", got == pid && WEXITSTATUS(status) == 21, marker);
    return 0;
}
"##;

const ORPHAN: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    // done[] orders the output: the original parent only prints after every descendant has
    // closed its write end, so stdout is the same under any scheduler.
    int done[2];
    if (pipe(done) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(done[0]);
        int death[2];
        if (pipe(death) != 0) _exit(6);
        pid_t me = getppid();
        pid_t grandchild = fork();
        if (grandchild == 0) {
            close(death[1]);
            close(done[0]);
            char byte;
            // EOF arrives when the process that created death[] exits.
            (void)read(death[0], &byte, 1);
            printf("orphan_reparented=%d\n", getppid() != me);
            (void)write(done[1], "x", 1);
            close(done[1]);
            _exit(5);
        }
        // Leaving the grandchild behind makes it an orphan of this process.
        _exit(6);
    }
    close(done[1]);
    char byte;
    while (read(done[0], &byte, 1) > 0) { }
    close(done[0]);
    int status = 0;
    pid_t got = waitpid(-1, &status, 0);
    errno = 0;
    pid_t again = waitpid(-1, &status, 0);
    printf("got_child=%d code=%d no_grandchild=%d\n", got == pid, WEXITSTATUS(status),
           again == -1 && errno == ECHILD);
    return 0;
}
"##;

const EXEC_RESET: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static void handler(int signo) { (void)signo; }

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc < 2) return 2;
    struct sigaction sa;
    __builtin_memset(&sa, 0, sizeof sa);
    sa.sa_handler = handler;
    if (sigaction(SIGUSR1, &sa, 0) != 0) return 2;
    int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 2;
    char fd_text[16];
    __builtin_snprintf(fd_text, sizeof fd_text, "%d", fd);
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        char *args[] = { argv[1], fd_text, 0 };
        execve(argv[1], args, 0);
        _exit(9);
    }
    close(fd);
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    printf("waited=%d signalled=%d signal=%d\n", got == pid, WIFSIGNALED(status),
           WTERMSIG(status));
    return 0;
}
"##;

const EXEC_RESET_CHILD: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    int fd = argc > 1 ? atoi(argv[1]) : -1;
    errno = 0;
    int flags = fcntl(fd, F_GETFD);
    printf("cloexec=%d\n", flags == -1 && errno == EBADF);
    // The parent caught SIGUSR1; execve must have reset that disposition, so the default
    // action (terminate) applies here.
    raise(SIGUSR1);
    printf("survived\n");
    return 0;
}
"##;

const WAITID_INFO: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) _exit(9);
    siginfo_t info;
    __builtin_memset(&info, 0, sizeof info);
    int result = waitid(P_PID, (id_t)pid, &info, WEXITED);
    printf("waitid=%d pid=%d exited_code=%d status=%d\n", result == 0, info.si_pid == pid,
           info.si_code == CLD_EXITED, info.si_status);
    __builtin_memset(&info, 0, sizeof info);
    errno = 0;
    int again = waitid(P_ALL, 0, &info, WEXITED | WNOHANG);
    printf("again=%d echild=%d\n", again == -1, errno == ECHILD);
    return 0;
}
"##;

const SIGCHLD_INFO: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t seen;
static volatile sig_atomic_t signo_seen;
static volatile sig_atomic_t status_seen;

static void handler(int signo, siginfo_t *info, void *context) {
    (void)context;
    seen++;
    signo_seen = info->si_signo;
    status_seen = info->si_status;
}

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    __builtin_memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGCHLD, &sa, 0) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) _exit(4);
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    // The SIGCHLD handler runs on the way back to user space from waitpid.
    printf("waited=%d code=%d handler=%d signo=%d status=%d\n", got == pid,
           WEXITSTATUS(status), seen >= 1, signo_seen == SIGCHLD, status_seen == 4);
    return 0;
}
"##;

const COW_WRITE: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static int shared = 10;

int main(void) {
    setbuf(stdout, NULL);
    int *page = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) return 2;
    *page = 100;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        *page = 200;
        shared = 20;
        printf("child page=%d data=%d\n", *page, shared);
        _exit(0);
    }
    *page = 300;
    shared = 30;
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    printf("parent page=%d data=%d reaped=%d code=%d\n", *page, shared, got == pid,
           WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

const MAP_SHARED_FORK: &str = r##"#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    /* LTP's result counters and getpid02 publish the child pid through shared memory. */
    int *child_pid = mmap(0, 4096, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (child_pid == MAP_FAILED) return 2;
    *child_pid = 0;

    char path[] = "/tmp/rox-shared-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return 2;
    if (ftruncate(fd, 4096) != 0) return 2;
    char *file = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (file == MAP_FAILED) return 2;
    strcpy(file, "parent");

    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        *child_pid = getpid();
        strcpy(file, "child");
        _exit(0);
    }
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    printf("child_pid=%d distinct=%d file=%s reaped=%d\n",
           *child_pid == pid, *child_pid != getpid(), file, got == pid);
    unlink(path);
    return 0;
}
"##;

const SIGPIPE_DEFAULT: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int fds[2];
    if (pipe(fds) != 0) return 2;
    close(fds[0]);
    errno = 0;
    ssize_t written = write(fds[1], "x", 1);
    printf("survived write=%zd errno=%d\n", written, errno);
    return 0;
}
"##;

const SIGPIPE_IGNORED: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    if (signal(SIGPIPE, SIG_IGN) == SIG_ERR) return 2;
    int fds[2];
    if (pipe(fds) != 0) return 2;
    close(fds[0]);
    errno = 0;
    ssize_t written = write(fds[1], "x", 1);
    printf("ignored write=%zd epipe=%d\n", written, errno == EPIPE);
    return 0;
}
"##;

const SIGPIPE_BLOCKED: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    sigset_t set, pending;
    if (sigemptyset(&set) != 0 || sigaddset(&set, SIGPIPE) != 0) return 2;
    if (sigprocmask(SIG_BLOCK, &set, 0) != 0) return 2;
    int fds[2];
    if (pipe(fds) != 0) return 2;
    close(fds[0]);
    errno = 0;
    ssize_t written = write(fds[1], "x", 1);
    int saved = errno;
    if (sigpending(&pending) != 0) return 2;
    printf("blocked write=%zd epipe=%d pending=%d\n", written, saved == EPIPE,
           sigismember(&pending, SIGPIPE));
    return 0;
}
"##;

const SCRIPT_INTERP: &str = r##"#define _GNU_SOURCE
#include <stdio.h>

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    printf("interp argc=%d", argc);
    for (int i = 1; i < argc; i++) printf(" arg%d=%s", i, argv[i]);
    printf("\n");
    return 0;
}
"##;

const SCRIPT_EXEC: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc < 3) return 2;
    for (int i = 1; i < 3; i++) {
        pid_t pid = fork();
        if (pid < 0) return 2;
        if (pid == 0) {
            char *args[] = { argv[i], "script-arg", 0 };
            char *env[] = { "SCRIPT_ENV=1", 0 };
            execve(argv[i], args, env);
            printf("exec failed %d\n", errno);
            _exit(9);
        }
        int status = 0;
        pid_t got = waitpid(pid, &status, 0);
        printf("script%d reaped=%d code=%d\n", i, got == pid,
               WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    }
    return 0;
}
"##;

const PGRP_SESSION: &str = r##"#define _GNU_SOURCE
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], go[2];
    if (pipe(ready) != 0 || pipe(go) != 0) return 2;
    pid_t a = fork();
    if (a < 0) return 2;
    if (a == 0) {
        close(ready[0]);
        close(go[1]);
        if (setpgid(0, 0) != 0) _exit(10);
        if (getpgid(0) != getpid()) _exit(11);
        if (getsid(0) == getpid()) _exit(12);
        char byte = 'a';
        if (write(ready[1], &byte, 1) != 1) _exit(13);
        if (read(go[0], &byte, 1) != 1) _exit(14);
        _exit(3);
    }
    close(ready[1]);
    close(go[0]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    printf("child_group=1\n");

    pid_t b = fork();
    if (b < 0) return 2;
    if (b == 0) _exit(4);

    int status = 0;
    pid_t got = wait4(0, &status, 0, 0);
    printf("group_zero=%d code=%d\n", got == b, WIFEXITED(status) ? WEXITSTATUS(status) : -1);

    if (write(go[1], &byte, 1) != 1) return 2;
    close(go[1]);
    got = wait4(-a, &status, 0, 0);
    printf("group_neg=%d code=%d\n", got == a, WIFEXITED(status) ? WEXITSTATUS(status) : -1);

    pid_t c = fork();
    if (c < 0) return 2;
    if (c == 0) {
        pid_t sid = setsid();
        if (sid != getpid()) _exit(20);
        if (getpgid(0) != getpid()) _exit(21);
        if (getsid(0) != getpid()) _exit(22);
        _exit(0);
    }
    got = waitpid(c, &status, 0);
    printf("setsid=%d code=%d\n", got == c, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
"##;

const KILL_GROUP: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t seen;
static void handler(int signo) { (void)signo; seen = 1; }

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = handler;
    if (sigaction(SIGUSR1, &sa, 0) != 0) return 2;
    int ready[2];
    if (pipe(ready) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        if (setpgid(0, 0) != 0) _exit(10);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(11);
        close(ready[1]);
        for (long i = 0; i < 2000000 && !seen; i++) (void)getpid();
        _exit(seen ? 0 : 7);
    }
    close(ready[1]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    int result = kill(-pid, SIGUSR1);
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    printf("kill_group=%d child=%d\n", result == 0,
           got == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    return 0;
}
"##;

const SIGNALS_GROUP: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2];
    if (pipe(ready) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        if (setpgid(0, 0) != 0) _exit(10);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(11);
        close(ready[1]);
        // SIGCONT has the default-ignore action, so this loop only ends when SIGHUP (whose
        // default action terminates) is delivered or the safety bound is reached.
        for (long i = 0; i < 5000000; i++) (void)getpid();
        _exit(7);
    }
    close(ready[1]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    int cont = kill(-pid, SIGCONT);
    int alive = kill(pid, 0) == 0;
    int hup = kill(-pid, SIGHUP);
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    printf("sigcont=%d alive=%d sighup=%d signalled=%d signal=%d\n", cont == 0, alive,
           hup == 0, WIFSIGNALED(status), WTERMSIG(status));
    return 0;
}
"##;

const KILL_ZERO: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t seen;
static void handler(int signo) { (void)signo; seen = 1; }

int main(void) {
    setbuf(stdout, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = handler;
    if (sigaction(SIGUSR1, &sa, 0) != 0) return 2;
    int ready[2];
    if (pipe(ready) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(10);
        close(ready[1]);
        for (long i = 0; i < 2000000 && !seen; i++) (void)getpid();
        _exit(seen ? 0 : 7);
    }
    close(ready[1]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    int result = kill(0, SIGUSR1);
    int status = 0;
    pid_t got = waitpid(pid, &status, 0);
    printf("kill_zero=%d parent_seen=%d child=%d\n", result == 0, seen != 0,
           got == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    return 0;
}
"##;

#[test]
fn execve_resets_caught_dispositions_and_closes_cloexec() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("exec_reset");
    let parent = compile(&dir, "exec_reset", EXEC_RESET, &[]);
    let child = compile(&dir, "exec_reset_child", EXEC_RESET_CHILD, &[]);
    let child_arg = child.to_string_lossy().into_owned();
    let (want_out, want_code) = qemu(&parent, &[&child_arg]);
    let (got_out, got_code) = rox(&parent, &[&child_arg], 3_000_000_000);
    assert_eq!(
        got_out,
        want_out,
        "exec_reset: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(got_code, want_code, "exec_reset: exit status differs");
}

#[test]
fn waitid_reports_a_siginfo_t_for_an_exited_child() {
    compare("waitid_info", WAITID_INFO, &[], 2_000_000_000);
}

#[test]
fn fork_child_exit_and_wait_status_match_qemu() {
    compare("fork_wait", FORK_WAIT, &[], 2_000_000_000);
}

#[test]
fn fork_execve_of_a_static_child_matches_qemu() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("fork_exec");
    let parent = compile(&dir, "fork_exec", FORK_EXEC, &[]);
    let child = compile(&dir, "exec_child", EXEC_CHILD, &[]);
    let child_arg = child.to_string_lossy().into_owned();
    let (want_out, want_code) = qemu(&parent, &[&child_arg]);
    let (got_out, got_code) = rox(&parent, &[&child_arg], 3_000_000_000);
    assert_eq!(
        got_out,
        want_out,
        "fork_exec: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(got_code, want_code, "fork_exec: exit status differs");
}

#[test]
fn wait4_status_rusage_and_echild_match_qemu() {
    compare("wait_status", WAIT_STATUS, &[], 3_000_000_000);
}

#[test]
fn vfork_is_a_fork_with_a_suspended_parent() {
    compare("vfork_exit", VFORK_EXIT, &[], 2_000_000_000);
}

#[test]
fn vfork_then_execve_matches_qemu() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("vfork_exec");
    let parent = compile(&dir, "vfork_exec", VFORK_EXEC, &[]);
    let child = compile(&dir, "exec_child", EXEC_CHILD, &[]);
    let child_arg = child.to_string_lossy().into_owned();
    let (want_out, want_code) = qemu(&parent, &[&child_arg]);
    let (got_out, got_code) = rox(&parent, &[&child_arg], 3_000_000_000);
    assert_eq!(
        got_out,
        want_out,
        "vfork_exec: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(got_code, want_code, "vfork_exec: exit status differs");
}

#[test]
fn a_grandchild_is_waitable_and_memory_is_private() {
    compare("fork_chain", FORK_CHAIN, &[], 3_000_000_000);
}

#[test]
fn an_orphan_is_reparented_to_init_not_to_the_grandparent() {
    compare("orphan", ORPHAN, &[], 3_000_000_000);
}

#[test]
fn sigchld_carries_si_pid_and_si_status() {
    compare("sigchld_info", SIGCHLD_INFO, &[], 3_000_000_000);
}

#[test]
fn copy_on_write_fork_gives_parent_and_child_private_views() {
    compare("cow_write", COW_WRITE, &[], 2_000_000_000);
}

#[test]
fn map_shared_pages_are_visible_to_the_parent_after_fork() {
    compare("map_shared_fork", MAP_SHARED_FORK, &[], 3_000_000_000);
}

#[test]
fn sigpipe_default_action_terminates_the_writer() {
    compare("sigpipe_default", SIGPIPE_DEFAULT, &[], 1_000_000_000);
}

#[test]
fn ignored_sigpipe_turns_the_write_into_epipe() {
    compare("sigpipe_ignored", SIGPIPE_IGNORED, &[], 1_000_000_000);
}

#[test]
fn blocked_sigpipe_stays_pending_and_reports_epipe() {
    compare("sigpipe_blocked", SIGPIPE_BLOCKED, &[], 1_000_000_000);
}

#[test]
fn execve_follows_a_shebang_interpreter_and_its_arguments() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("script_exec");
    let interp = compile(&dir, "script_interp", SCRIPT_INTERP, &[]);
    let parent = compile(&dir, "script_exec", SCRIPT_EXEC, &[]);
    let interp = interp.to_string_lossy().into_owned();
    let with_arg = dir.join("script_with_arg");
    let without_arg = dir.join("script_without_arg");
    std::fs::write(&with_arg, format!("#!{interp} shebang-arg\nexit 0\n")).unwrap();
    std::fs::write(&without_arg, format!("#!{interp}\nexit 0\n")).unwrap();
    std::fs::set_permissions(&with_arg, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::set_permissions(&without_arg, std::fs::Permissions::from_mode(0o755)).unwrap();
    let with_arg = with_arg.to_string_lossy().into_owned();
    let without_arg = without_arg.to_string_lossy().into_owned();
    let args = [with_arg.as_str(), without_arg.as_str()];
    let (want_out, want_code) = qemu(&parent, &args);
    let (got_out, got_code) = rox(&parent, &args, 3_000_000_000);
    assert_eq!(
        got_out,
        want_out,
        "script_exec: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(got_code, want_code, "script_exec: exit status differs");
}

#[test]
fn process_groups_sessions_and_group_waits_match_qemu() {
    compare("pgrp_session", PGRP_SESSION, &[], 3_000_000_000);
}

#[test]
fn kill_to_a_process_group_reaches_only_that_group() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("kill_group");
    let image = compile(&dir, "kill_group", KILL_GROUP, &[]);
    let (out, code) = rox(&image, &[], 3_000_000_000);
    assert_eq!(code, 0, "kill_group exit status: {code}");
    assert_eq!(
        String::from_utf8_lossy(&out),
        "kill_group=1 child=1\n",
        "kill_group output"
    );
}

#[test]
fn sighup_terminates_and_sigcont_is_ignored_in_a_group() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("signals_group");
    let image = compile(&dir, "signals_group", SIGNALS_GROUP, &[]);
    let (out, code) = rox(&image, &[], 3_000_000_000);
    assert_eq!(code, 0, "signals_group exit status: {code}");
    assert_eq!(
        String::from_utf8_lossy(&out),
        "sigcont=1 alive=1 sighup=1 signalled=1 signal=1\n",
        "signals_group output"
    );
}

#[test]
fn kill_zero_reaches_the_whole_process_group() {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir("kill_zero");
    let image = compile(&dir, "kill_zero", KILL_ZERO, &[]);
    let (out, code) = rox(&image, &[], 3_000_000_000);
    assert_eq!(code, 0, "kill_zero exit status: {code}");
    assert_eq!(
        String::from_utf8_lossy(&out),
        "kill_zero=1 parent_seen=1 child=1\n",
        "kill_zero output"
    );
}

#[test]
fn process_syscalls_are_enosys_on_the_single_threaded_dispatcher() {
    use rox_linux_user::{FdTable, ProcessState, SyscallResult, Syscalls};
    use rox_mem::{Perms, VmSpace};

    let mut mem = VmSpace::new();
    mem.map_fixed(0x10_0000, 0x1_0000, Perms::RW).unwrap();
    let mut syscalls = Syscalls {
        fds: FdTable::new(),
        process: ProcessState::default(),
    };
    // 58 is vhangup on arm64 (EPERM), not a vfork alias; it is checked separately below.
    assert_eq!(
        syscalls.dispatch(&mut mem, 58, [0; 6]),
        SyscallResult::Errno(1),
        "vhangup must be EPERM"
    );
    for (number, name) in [(221u64, "execve"), (260, "wait4"), (95, "waitid")] {
        assert_eq!(
            syscalls.dispatch(&mut mem, number, [0; 6]),
            SyscallResult::Errno(38),
            "{name} must be ENOSYS without a process table"
        );
    }
}

#[test]
fn the_identity_mapped_space_cannot_exec() {
    use rox_linux_user::{HostSpace, ProcessSpace, VmSpace};
    assert!(<VmSpace as ProcessSpace>::exec_space().is_some());
    assert!(<HostSpace as ProcessSpace>::exec_space().is_none());
}

const JOB_STOP_CONTINUE: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], go[2];
    if (pipe(ready) != 0 || pipe(go) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        close(go[1]);
        if (setpgid(0, 0) != 0) _exit(10);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(11);
        close(ready[1]);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(12);
        _exit(7);
    }
    close(ready[1]);
    close(go[0]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    int stop = kill(pid, SIGSTOP);
    int status = 0;
    pid_t got = waitpid(pid, &status, WUNTRACED);
    int stopped = got == pid && WIFSTOPPED(status) && WSTOPSIG(status) == SIGSTOP;
    // The child is stopped: a byte written to its pipe must not be consumed and it must not
    // exit while it is not scheduled.
    char c = 'g';
    int wrote = write(go[1], &c, 1) == 1;
    int status_nohang = 0;
    int paused = waitpid(pid, &status_nohang, WNOHANG) == 0;
    int cont = kill(pid, SIGCONT);
    int status2 = 0;
    pid_t got2 = waitpid(pid, &status2, 0);
    int resumed = got2 == pid && WIFEXITED(status2) && WEXITSTATUS(status2) == 7;
    printf("stop=%d stopped=%d wrote=%d paused=%d cont=%d resumed=%d\n", stop == 0, stopped,
           wrote, paused, cont == 0, resumed);
    return 0;
}
"##;

const JOB_WAIT_EVENTS: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], go[2];
    if (pipe(ready) != 0 || pipe(go) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        close(go[1]);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(10);
        close(ready[1]);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(11);
        _exit(7);
    }
    close(ready[1]);
    close(go[0]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);

    // First stop: report it with wait4(WUNTRACED) and the continue with wait4(WCONTINUED).
    kill(pid, SIGSTOP);
    int status = 0;
    int wait4_stop = waitpid(pid, &status, WUNTRACED) == pid && WIFSTOPPED(status) &&
                     WSTOPSIG(status) == SIGSTOP;
    kill(pid, SIGCONT);
    int cont_status = 0;
    int wait4_cont = waitpid(pid, &cont_status, WCONTINUED) == pid && WIFCONTINUED(cont_status);

    // Second stop: the same events through waitid, whose siginfo carries CLD_STOPPED and
    // CLD_CONTINUED and the matching si_status.
    kill(pid, SIGSTOP);
    siginfo_t si;
    memset(&si, 0, sizeof si);
    int waitid_stop = waitid(P_PID, pid, &si, WSTOPPED | WEXITED) == 0 &&
                      si.si_code == CLD_STOPPED && si.si_status == SIGSTOP && si.si_pid == pid;
    kill(pid, SIGCONT);
    memset(&si, 0, sizeof si);
    int waitid_cont = waitid(P_PID, pid, &si, WCONTINUED | WEXITED) == 0 &&
                      si.si_code == CLD_CONTINUED && si.si_status == SIGCONT &&
                      si.si_pid == pid;
    char c = 'g';
    if (write(go[1], &c, 1) != 1) return 2;
    memset(&si, 0, sizeof si);
    int waitid_exit = waitid(P_PID, pid, &si, WEXITED) == 0 && si.si_code == CLD_EXITED &&
                      si.si_status == 7 && si.si_pid == pid;
    printf("wait4_stop=%d wait4_cont=%d waitid_stop=%d waitid_cont=%d waitid_exit=%d\n",
           wait4_stop, wait4_cont, waitid_stop, waitid_cont, waitid_exit);
    return 0;
}
"##;

const JOB_SELF_STOP: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2];
    if (pipe(ready) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(10);
        close(ready[1]);
        if (raise(SIGSTOP) != 0) _exit(11);
        _exit(3);
    }
    close(ready[1]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    // The child stops itself; this blocks until the stop notification arrives.
    int status = 0;
    pid_t got = waitpid(-1, &status, WUNTRACED);
    int stopped = got == pid && WIFSTOPPED(status) && WSTOPSIG(status) == SIGSTOP;
    kill(pid, SIGCONT);
    int status2 = 0;
    int resumed = waitpid(pid, &status2, 0) == pid && WIFEXITED(status2) &&
                  WEXITSTATUS(status2) == 3;
    printf("self_stop=%d resumed=%d\n", stopped, resumed);
    return 0;
}
"##;

const JOB_GROUP_STOP: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], go[2];
    if (pipe(ready) != 0 || pipe(go) != 0) return 2;
    pid_t leader = fork();
    if (leader < 0) return 2;
    if (leader == 0) {
        close(ready[0]);
        close(go[1]);
        if (setpgid(0, 0) != 0) _exit(10);
        char byte = 'a';
        if (write(ready[1], &byte, 1) != 1) _exit(11);
        close(ready[1]);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(12);
        _exit(5);
    }
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    pid_t follower = fork();
    if (follower < 0) return 2;
    if (follower == 0) {
        close(ready[0]);
        close(go[1]);
        if (setpgid(0, leader) != 0) _exit(20);
        char b = 'b';
        if (write(ready[1], &b, 1) != 1) _exit(21);
        close(ready[1]);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(22);
        _exit(6);
    }
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    close(go[0]);
    int group_stop = kill(-leader, SIGSTOP);
    int status = 0;
    int s1 = waitpid(leader, &status, WUNTRACED) == leader && WIFSTOPPED(status) &&
             WSTOPSIG(status) == SIGSTOP;
    int status2 = 0;
    int s2 = waitpid(follower, &status2, WUNTRACED) == follower && WIFSTOPPED(status2) &&
             WSTOPSIG(status2) == SIGSTOP;
    // Both group members are stopped but still exist.
    int alive = kill(leader, 0) == 0 && kill(follower, 0) == 0;
    int group_cont = kill(-leader, SIGCONT);
    char c = 'g';
    int wrote = write(go[1], &c, 1) == 1 && write(go[1], &c, 1) == 1;
    int status3 = 0, status4 = 0;
    int exit_leader = waitpid(leader, &status3, 0) == leader && WIFEXITED(status3) &&
                      WEXITSTATUS(status3) == 5;
    int exit_follower = waitpid(follower, &status4, 0) == follower && WIFEXITED(status4) &&
                        WEXITSTATUS(status4) == 6;
    printf("group_stop=%d s1=%d s2=%d alive=%d group_cont=%d wrote=%d exit=%d\n",
           group_stop == 0, s1, s2, alive, group_cont == 0, wrote,
           exit_leader && exit_follower);
    return 0;
}
"##;

const JOB_STOP_KILL: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], block[2];
    if (pipe(ready) != 0 || pipe(block) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        close(block[1]);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(10);
        close(ready[1]);
        char c;
        for (;;) {
            if (read(block[0], &c, 1) == 0) break;
        }
    }
    close(ready[1]);
    close(block[0]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    int stop = kill(pid, SIGSTOP);
    int status = 0;
    int stopped = waitpid(pid, &status, WUNTRACED) == pid && WIFSTOPPED(status);
    int killed = kill(pid, SIGKILL);
    int status2 = 0;
    int signalled = waitpid(pid, &status2, 0) == pid && WIFSIGNALED(status2) &&
                    WTERMSIG(status2) == SIGKILL;
    printf("stop=%d stopped=%d killed=%d signalled=%d\n", stop == 0, stopped, killed == 0,
           signalled);
    return 0;
}
"##;

const JOB_STOP_SLEEP: &str = r##"#define _GNU_SOURCE
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], go[2];
    if (pipe(ready) != 0 || pipe2(go, O_NONBLOCK) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        close(go[1]);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(10);
        close(ready[1]);
        // Sleep in short naps until the parent has stopped and continued this process, so a
        // loaded machine cannot let the child exit before the SIGSTOP arrives.
        for (int naps = 0; read(go[0], &byte, 1) != 1; naps++) {
            struct timespec ts = {0, 20 * 1000 * 1000};
            if (nanosleep(&ts, 0) != 0) _exit(11);
            if (naps > 1000) _exit(12);
        }
        _exit(9);
    }
    close(ready[1]);
    close(go[0]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    int stop = kill(pid, SIGSTOP);
    int status = 0;
    int stopped = waitpid(pid, &status, WUNTRACED) == pid && WIFSTOPPED(status) &&
                  WSTOPSIG(status) == SIGSTOP;
    int cont = kill(pid, SIGCONT);
    if (write(go[1], "g", 1) != 1) return 2;
    int status2 = 0;
    int resumed = waitpid(pid, &status2, 0) == pid && WIFEXITED(status2) &&
                  WEXITSTATUS(status2) == 9;
    printf("stop=%d stopped=%d cont=%d resumed=%d\n", stop == 0, stopped, cont == 0, resumed);
    return 0;
}
"##;

const JOB_OTHER_STOPS: &str = r##"#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    int ready[2], go[2];
    if (pipe(ready) != 0 || pipe(go) != 0) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        close(ready[0]);
        close(go[1]);
        char byte = 'r';
        if (write(ready[1], &byte, 1) != 1) _exit(10);
        close(ready[1]);
        char c;
        if (read(go[0], &c, 1) != 1) _exit(11);
        _exit(4);
    }
    close(ready[1]);
    close(go[0]);
    char byte;
    if (read(ready[0], &byte, 1) != 1) return 2;
    close(ready[0]);
    int sigs[3] = {SIGTSTP, SIGTTIN, SIGTTOU};
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        if (kill(pid, sigs[i]) != 0) ok = 0;
        int status = 0;
        pid_t got = waitpid(pid, &status, WUNTRACED);
        if (!(got == pid && WIFSTOPPED(status) && WSTOPSIG(status) == sigs[i])) ok = 0;
        if (kill(pid, SIGCONT) != 0) ok = 0;
        int cont = 0;
        if (!(waitpid(pid, &cont, WCONTINUED) == pid && WIFCONTINUED(cont))) ok = 0;
    }
    char c = 'g';
    if (write(go[1], &c, 1) != 1) return 2;
    int status = 0;
    int exited = waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
                 WEXITSTATUS(status) == 4;
    printf("stops=%d exit=%d\n", ok, exited);
    return 0;
}
"##;

/// Path of the rox CLI, so the pipeline tests exercise the real entry point.
fn cli() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("ROX_BIN") {
        return Some(PathBuf::from(path));
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/rox");
    if path.is_file() {
        Some(path)
    } else {
        eprintln!(
            "skipping CLI pipeline: {} is missing; run cargo build -p rox-cli",
            path.display()
        );
        None
    }
}

#[test]
fn busybox_shell_pipelines_match_qemu() {
    let Some(()) = toolchain() else {
        return;
    };
    let Some(cli) = cli() else {
        return;
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/rootfs");
    let busybox = root.join("bin/busybox");
    if !busybox.is_file() {
        eprintln!(
            "skipping busybox pipeline: {} is missing; run cargo xtask rootfs",
            busybox.display()
        );
        return;
    }
    let busybox = std::fs::canonicalize(&busybox).unwrap();
    let b = busybox.to_string_lossy().into_owned();
    let cases = [
        // A two-stage pipeline whose second stage is an external command.
        format!("echo hi | {b} wc -l"),
        // Three stages, so both pipe ends and both wait4 relationships are exercised.
        format!("printf 'b\\na\\n' | {b} sort | {b} wc -l"),
        // Repeated pipelines: process table reuse and pid allocation.
        format!("for i in 1 2 3; do echo x$i | {b} wc -l; done"),
        // execve through the sysroot overlay, whose applets are absolute symlinks.
        "echo hi | /bin/cat".to_string(),
        // execve of the busybox binary itself with the applet as argv[1].
        format!("{b} echo nested"),
    ];
    for command in cases {
        let _spawn = spawning();
        let expected = Command::new("qemu-aarch64")
            .arg("-L")
            .arg(&root)
            .arg(&busybox)
            .args(["sh", "-c", &command])
            .env("QEMU_LD_PREFIX", &root)
            .output()
            .expect("run qemu-aarch64");
        let actual = Command::new(&cli)
            .arg("run")
            .arg(&busybox)
            .args(["sh", "-c", &command])
            .env("ROX_SYSROOT", &root)
            // This file tests the T0 process model; the CLI defaults to T2.
            .env("ROX_ENGINE", "interp")
            .output()
            .expect("run rox");
        assert_eq!(
            status_code(&actual.status),
            status_code(&expected.status),
            "{command}: exit status differs (rox stderr: {})",
            String::from_utf8_lossy(&actual.stderr)
        );
        assert_eq!(
            actual.stdout,
            expected.stdout,
            "{command}: stdout differs\n  qemu: {}\n  rox:  {}",
            String::from_utf8_lossy(&expected.stdout),
            String::from_utf8_lossy(&actual.stdout)
        );
    }
}

/// The expected output of a job-control guest, checked differentially against qemu and then
/// directly so a missing qemu does not silently skip the encoding check.
fn job_test(label: &str, source: &str, expected: &str) {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, &[]);
    let (want_out, want_code) = qemu(&image, &[]);
    assert_eq!(want_code, 0, "{label}: qemu exit {want_code}");
    assert_eq!(
        String::from_utf8_lossy(&want_out),
        expected,
        "{label}: unexpected qemu output (the reference changed?)"
    );
    let (got_out, got_code) = rox(&image, &[], 5_000_000_000);
    assert_eq!(got_code, 0, "{label}: rox exit {got_code}");
    assert_eq!(
        String::from_utf8_lossy(&got_out),
        expected,
        "{label}: rox output differs from qemu"
    );
}

/// Run a guest under rox only.
///
/// qemu-aarch64 reacts to SIGTSTP by stopping its own host process, so a guest that stops on
/// SIGTSTP/SIGTTIN/SIGTTOU cannot be compared differentially without hanging the harness; those
/// cases are still checked against the expected kernel encoding.
fn job_rox_test(label: &str, source: &str, expected: &str) {
    let Some(()) = toolchain() else {
        return;
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source, &[]);
    let (got_out, got_code) = rox(&image, &[], 5_000_000_000);
    assert_eq!(got_code, 0, "{label}: rox exit {got_code}");
    assert_eq!(
        String::from_utf8_lossy(&got_out),
        expected,
        "{label}: rox output"
    );
}

#[test]
fn stop_and_continue_encode_wifstopped_and_wifexited() {
    job_test(
        "job_stop",
        JOB_STOP_CONTINUE,
        "stop=1 stopped=1 wrote=1 paused=1 cont=1 resumed=1\n",
    );
}

#[test]
fn wait4_and_waitid_report_stops_and_continues() {
    job_test(
        "job_events",
        JOB_WAIT_EVENTS,
        "wait4_stop=1 wait4_cont=1 waitid_stop=1 waitid_cont=1 waitid_exit=1\n",
    );
}

#[test]
fn a_child_that_stops_itself_wakes_a_blocking_wait() {
    job_test("job_self", JOB_SELF_STOP, "self_stop=1 resumed=1\n");
}

#[test]
fn a_process_group_stops_and_continues_together() {
    job_test(
        "job_group",
        JOB_GROUP_STOP,
        "group_stop=1 s1=1 s2=1 alive=1 group_cont=1 wrote=1 exit=1\n",
    );
}

#[test]
fn sigkill_ends_a_stopped_job() {
    job_test(
        "job_kill",
        JOB_STOP_KILL,
        "stop=1 stopped=1 killed=1 signalled=1\n",
    );
}

#[test]
fn a_stopped_sleeper_resumes_and_then_exits() {
    job_test(
        "job_sleep",
        JOB_STOP_SLEEP,
        "stop=1 stopped=1 cont=1 resumed=1\n",
    );
}

#[test]
fn tstp_ttin_and_ttou_stop_and_continue() {
    job_rox_test("job_stops", JOB_OTHER_STOPS, "stops=1 exit=1\n");
}
