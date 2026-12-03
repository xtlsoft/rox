//! Guest ptrace tests: a C tracer process forks and execs a child, single-steps it, reads and
//! writes its registers and memory, traces a syscall and detaches, plus an attach/detach pair.
//!
//! qemu-user does not implement ptrace (a TRACEME child never reaches its parent's wait), so the
//! guest checks the kernel contract itself: the wait status must decode through WIFSTOPPED /
//! WSTOPSIG, syscall stops must use SIGTRAP|0x80, PEEKDATA must copy the word through the data
//! pointer (the arm64 generic_ptrace_peekdata ABI glibc's wrapper expects), and PTRACE_GETREGSET
//! must use the UAPI user_pt_regs and user_fpsimd_state sizes. The harness only sees PASS/FAIL
//! and the guest's own exit status.

use std::io::Write as _;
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
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping ptrace guest: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-ptrace-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, source: &str) -> PathBuf {
    let src = dir.join(format!("{name}.c"));
    let mut file = std::fs::File::create(&src).unwrap();
    file.write_all(source.as_bytes()).unwrap();
    let exe = dir.join(name);
    let output = Command::new(CROSS_CC)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .args(["-O2", "-static", "-no-pie", "-w"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Run one guest image with stdout redirected to a file and return its output and exit code.
fn rox(image: &Path, budget: u64) -> (String, i32) {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // Recover from a poisoning test so one failure does not fail every later guest.
    let _guard = SERIAL.lock().unwrap_or_else(|poison| poison.into_inner());
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        trace: std::env::var_os("ROX_TRACE").is_some(),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = image.to_string_lossy().into_owned();
    let status = run_static_with(&path, std::slice::from_ref(&path), &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let text = std::fs::read_to_string(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (text, status.code)
}

const TRACER_GUEST: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <elf.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>
#include <asm/ptrace.h>

#ifndef PTRACE_GETREGS
#define PTRACE_GETREGS 12
#define PTRACE_SETREGS 13
#endif
#ifndef PTRACE_SETOPTIONS
#define PTRACE_SETOPTIONS 0x4200
#endif
#ifndef PTRACE_O_TRACESYSGOOD
#define PTRACE_O_TRACESYSGOOD 1
#endif

static volatile uint64_t marker = 0x1122334455667788ull;
static const uint64_t POKED = 0xaabbccddeeff0011ull;
static int failures;

static void say(const char *s) { ssize_t r = write(1, s, strlen(s)); (void)r; }
static void line(const char *tag, long value) {
    char buf[128];
    int n = snprintf(buf, sizeof buf, "%s=%ld\n", tag, value);
    ssize_t r = write(1, buf, (size_t)n); (void)r;
}

static long xp(int req, pid_t pid, void *addr, void *data) {
    errno = 0;
    return ptrace((enum __ptrace_request)req, pid, addr, data);
}

static int wait_stop(pid_t pid, int *status, const char *tag) {
    if (waitpid(pid, status, 0) != pid) { line("wait-failed", errno); failures++; return 0; }
    if (!WIFSTOPPED(*status)) { line(tag, *status); failures++; return 0; }
    return 1;
}

static int child(void) {
    say("child-start\n");
    if (marker == POKED) { say("memok\n"); } else { say("membad\n"); failures++; }
    if (getpid() <= 0) failures++;
    say("child-done\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "child") == 0) return child();
    pid_t pid = fork();
    if (pid == 0) {
        if (xp(PTRACE_TRACEME, 0, 0, 0) != 0) _exit(2);
        execl(argv[0], argv[0], "child", (char *)0);
        _exit(3);
    }
    int st = 0;
    if (!wait_stop(pid, &st, "exec-stop-raw")) return 1;
    line("exec-stop", WSTOPSIG(st));
    if (WSTOPSIG(st) != SIGTRAP) failures++;
    // Without PTRACE_O_TRACESYSGOOD a syscall stop is a plain SIGTRAP; gdb (and the syscall
    // loop below) selects the 0x80 marker explicitly.
    if (xp(PTRACE_SETOPTIONS, pid, 0, (void *)(long)PTRACE_O_TRACESYSGOOD) != 0) {
        line("setoptions-failed", errno); failures++;
    }

    struct user_pt_regs regs;
    memset(&regs, 0, sizeof regs);
    struct iovec iov = { &regs, sizeof regs };
    if (xp(PTRACE_GETREGSET, pid, (void *)NT_PRSTATUS, &iov) != 0 || iov.iov_len != sizeof regs) {
        line("prstatus-failed", errno); failures++;
    } else {
        say("prstatus-ok\n");
        line("prstatus-len", (long)iov.iov_len);
    }

    struct user_fpsimd_state fp;
    memset(&fp, 0, sizeof fp);
    struct iovec fiov = { &fp, sizeof fp };
    if (xp(PTRACE_GETREGSET, pid, (void *)NT_PRFPREG, &fiov) != 0 || fiov.iov_len != sizeof fp) {
        line("fpsimd-failed", errno); failures++;
    } else {
        fp.vregs[3] = ((__uint128_t)0x0123456789abcdefull << 64) | 0xfedcba9876543210ull;
        fp.fpsr = 0x08000000;
        fp.fpcr = 0x03000000;
        struct iovec wiov = { &fp, sizeof fp };
        if (xp(PTRACE_SETREGSET, pid, (void *)NT_PRFPREG, &wiov) != 0) {
            line("fpsimd-set-failed", errno); failures++;
        } else {
            struct user_fpsimd_state back;
            memset(&back, 0, sizeof back);
            struct iovec biov = { &back, sizeof back };
            if (xp(PTRACE_GETREGSET, pid, (void *)NT_PRFPREG, &biov) != 0 ||
                back.vregs[3] != fp.vregs[3] || back.fpsr != fp.fpsr) {
                say("fpsimd-bad\n"); failures++;
            } else {
                say("fpsimd-ok\n");
            }
        }
    }

    struct user_pt_regs gregs;
    memset(&gregs, 0, sizeof gregs);
    if (xp(PTRACE_GETREGS, pid, &gregs, 0) != 0) {
        line("getregs-failed", errno); failures++;
    } else {
        uint64_t saved19 = gregs.regs[19];
        gregs.regs[19] = 0x123456789abcdef0ull;
        if (xp(PTRACE_SETREGS, pid, &gregs, 0) != 0) {
            line("setregs-failed", errno); failures++;
        } else {
            struct user_pt_regs again;
            memset(&again, 0, sizeof again);
            if (xp(PTRACE_GETREGS, pid, &again, 0) != 0 ||
                again.regs[19] != 0x123456789abcdef0ull) {
                say("regs-bad\n"); failures++;
            } else {
                say("regs-ok\n");
            }
            gregs.regs[19] = saved19;
            xp(PTRACE_SETREGS, pid, &gregs, 0);
        }
    }

    long pr = xp(PTRACE_PEEKDATA, pid, (void *)&marker, 0);
    if (pr != (long)marker) { line("peek-bad", pr); failures++; }
    else say("peek-ok\n");
    if (xp(PTRACE_POKEDATA, pid, (void *)&marker, (void *)POKED) != 0) {
        line("poke-failed", errno); failures++;
    } else {
        say("poke-ok\n");
    }

    if (xp(PTRACE_SINGLESTEP, pid, 0, 0) != 0) { line("step-failed", errno); failures++; }
    if (wait_stop(pid, &st, "step-raw")) {
        line("step-stop", WSTOPSIG(st));
        if (WSTOPSIG(st) != SIGTRAP) failures++;
    }

    int entry = 1, saw_entry = 0, saw_exit = 0;
    unsigned long write_len = 0;
    for (int i = 0; i < 200 && !saw_exit; i++) {
        if (xp(PTRACE_SYSCALL, pid, 0, 0) != 0) { line("syscall-failed", errno); failures++; break; }
        if (!wait_stop(pid, &st, "syscall-raw")) break;
        if (WSTOPSIG(st) != (SIGTRAP | 0x80)) { line("syscall-sig", WSTOPSIG(st)); failures++; break; }
        struct user_pt_regs r;
        memset(&r, 0, sizeof r);
        if (xp(PTRACE_GETREGS, pid, &r, 0) != 0) { say("syscall-regs-failed\n"); failures++; break; }
        if (entry) {
            if (r.regs[8] == 64 && r.regs[0] == 1) {
                saw_entry = 1;
                write_len = (unsigned long)r.regs[2];
                say("write-entry\n");
            }
        } else if (saw_entry) {
            line("write-exit", (long)r.regs[0]);
            if ((unsigned long)r.regs[0] != write_len) failures++;
            saw_exit = 1;
        }
        entry = !entry;
    }
    if (!saw_entry || !saw_exit) { say("write-not-found\n"); failures++; }

    if (saw_entry && saw_exit) {
        if (xp(PTRACE_DETACH, pid, 0, 0) != 0) { line("detach-failed", errno); failures++; }
        else say("detached\n");
    } else {
        xp(PTRACE_CONT, pid, 0, 0);
    }
    if (waitpid(pid, &st, 0) == pid && WIFEXITED(st)) {
        line("child-exit", WEXITSTATUS(st));
        if (WEXITSTATUS(st) != 0) failures++;
    } else {
        line("child-end-raw", st); failures++;
    }
    line("failures", failures);
    return failures == 0 ? 0 : 1;
}
"#;

const ATTACH_GUEST: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <unistd.h>

static int failures;
static void line(const char *tag, long value) {
    char buf[96];
    int n = snprintf(buf, sizeof buf, "%s=%ld\n", tag, value);
    ssize_t r = write(1, buf, (size_t)n); (void)r;
}

int main(void) {
    int fds[2];
    if (pipe(fds) != 0) return 1;
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[1]);
        char c;
        ssize_t r = read(fds[0], &c, 1); (void)r;
        _exit(0);
    }
    close(fds[0]);
    if (ptrace(PTRACE_ATTACH, pid, 0, 0) != 0) { line("attach-failed", errno); return 1; }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid || !WIFSTOPPED(st)) { line("attach-wait", st); return 1; }
    line("attach-stop", WSTOPSIG(st));
    if (WSTOPSIG(st) != SIGSTOP) failures++;
    if (ptrace(PTRACE_DETACH, pid, 0, 0) != 0) { line("detach-failed", errno); return 1; }
    if (write(fds[1], "x", 1) != 1) failures++;
    if (waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        line("child-wait", st); failures++;
    } else {
        line("child-exit", WEXITSTATUS(st));
    }
    line("failures", failures);
    return failures == 0 ? 0 : 1;
}
"#;

const GDB_GUEST: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <asm/ptrace.h>

#ifndef PTRACE_SETOPTIONS
#define PTRACE_SETOPTIONS 0x4200
#endif
#ifndef PTRACE_GETOPTIONS
#define PTRACE_GETOPTIONS 0x420d
#endif
#ifndef PTRACE_GETREGS
#define PTRACE_GETREGS 12
#endif
#ifndef PTRACE_O_TRACESYSGOOD
#define PTRACE_O_TRACESYSGOOD 1
#endif
#ifndef PTRACE_O_TRACEEXEC
#define PTRACE_O_TRACEEXEC 0x10
#endif
#ifndef PTRACE_EVENT_EXEC
#define PTRACE_EVENT_EXEC 4
#endif

#define OPTION_WORD (PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACEEXEC)

static int failures;
static int ctrl_r = -1, ctrl_w = -1, note_r = -1, note_w = -1;
static const char *self_path;

static void say(const char *s) { ssize_t r = write(1, s, strlen(s)); (void)r; }
static void line(const char *tag, long value) {
    char buf[128];
    int n = snprintf(buf, sizeof buf, "%s=%ld\n", tag, value);
    ssize_t r = write(1, buf, (size_t)n); (void)r;
}

static long xp(int req, pid_t pid, void *addr, void *data) {
    errno = 0;
    return ptrace((enum __ptrace_request)req, pid, addr, data);
}

static int wait_stop(pid_t pid, int *status, const char *tag) {
    if (waitpid(pid, status, 0) != pid) { line("wait-failed", errno); failures++; return 0; }
    if (!WIFSTOPPED(*status)) { line(tag, *status); failures++; return 0; }
    return 1;
}

static void on_usr1(int signo) {
    (void)signo;
    char c = 's';
    ssize_t r = write(note_w, &c, 1); (void)r;
}

static int child_loop(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_usr1;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGUSR1, &sa, 0) != 0) _exit(4);
    char ready = 'R';
    if (write(note_w, &ready, 1) != 1) _exit(5);
    for (;;) {
        char cmd = 0;
        ssize_t n = read(ctrl_r, &cmd, 1);
        if (n == 1 && cmd == 'e') {
            execl(self_path, "gdbguest", "exec-child", (char *)0);
            _exit(6);
        }
        syscall(SYS_getpid);
    }
}

int main(int argc, char **argv) {
    self_path = argv[0];
    if (argc > 1 && strcmp(argv[1], "exec-child") == 0) { say("exec-child\n"); return 0; }
    if (argc > 1 && strcmp(argv[1], "child") == 0) return child_loop();

    int ctrl[2], note[2];
    if (pipe(ctrl) != 0 || pipe(note) != 0) return 1;
    ctrl_r = ctrl[0]; ctrl_w = ctrl[1];
    note_r = note[0]; note_w = note[1];

    pid_t pid = fork();
    if (pid == 0) {
        close(ctrl_w); close(note_r);
        ctrl_w = -1; note_r = -1;
        child_loop();
        _exit(7);
    }
    close(ctrl_r); close(note_w);
    ctrl_r = -1; note_w = -1;

    char ready = 0;
    if (read(note_r, &ready, 1) != 1 || ready != 'R') { say("ready-failed\n"); return 1; }
    if (xp(PTRACE_ATTACH, pid, 0, 0) != 0) { line("attach-failed", errno); return 1; }
    int st = 0;
    if (!wait_stop(pid, &st, "attach-raw")) return 1;
    line("attach-stop", WSTOPSIG(st));
    if (WSTOPSIG(st) != SIGSTOP) failures++;

    siginfo_t probe;
    memset(&probe, 0, sizeof probe);
    errno = 0;
    if (xp(PTRACE_GETSIGINFO, pid, &probe, 0) == 0 || errno != EINVAL) {
        say("siginfo-not-einval\n"); failures++;
    }
    unsigned long evprobe = 0;
    errno = 0;
    if (xp(PTRACE_GETEVENTMSG, pid, 0, &evprobe) == 0 || errno != EINVAL) {
        say("eventmsg-not-einval\n"); failures++;
    }

    if (xp(PTRACE_SETOPTIONS, pid, 0, (void *)(long)OPTION_WORD) != 0) {
        line("setoptions-failed", errno); failures++;
    }
    unsigned int got = 0;
    if (xp(PTRACE_GETOPTIONS, pid, 0, &got) != 0 || got != OPTION_WORD) {
        line("getoptions-bad", (long)got); failures++;
    } else {
        say("options-ok\n");
    }
    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("cont-failed", errno); failures++; }

    if (kill(pid, SIGUSR1) != 0) { line("kill-failed", errno); failures++; }
    if (wait_stop(pid, &st, "sig-raw")) {
        line("sig-stop", WSTOPSIG(st));
        if (WSTOPSIG(st) != SIGUSR1) failures++;
        siginfo_t si;
        memset(&si, 0, sizeof si);
        if (xp(PTRACE_GETSIGINFO, pid, &si, 0) != 0) {
            line("getsiginfo-failed", errno); failures++;
        } else {
            line("sig-signo", si.si_signo);
            line("sig-code", si.si_code);
            if (si.si_signo != SIGUSR1) failures++;
            si.si_pid = 0x4242;
            if (xp(PTRACE_SETSIGINFO, pid, &si, 0) != 0) {
                line("setsiginfo-failed", errno); failures++;
            } else {
                memset(&si, 0, sizeof si);
                if (xp(PTRACE_GETSIGINFO, pid, &si, 0) != 0 || si.si_pid != 0x4242) {
                    say("setsiginfo-bad\n"); failures++;
                } else {
                    say("siginfo-ok\n");
                }
            }
        }
        if (xp(PTRACE_CONT, pid, 0, (void *)(long)SIGUSR1) != 0) {
            line("inject-failed", errno); failures++;
        }
        char note = 0;
        if (read(note_r, &note, 1) != 1 || note != 's') { say("handler-missing\n"); failures++; }
        else say("handler-ok\n");
    }

    int flags = fcntl(note_r, F_GETFL, 0);
    if (flags < 0) flags = 0;
    fcntl(note_r, F_SETFL, flags | O_NONBLOCK);
    int suppressed = 0;
    if (kill(pid, SIGUSR1) == 0 && wait_stop(pid, &st, "sig2-raw")) {
        if (WSTOPSIG(st) != SIGUSR1) failures++;
        // Resuming with signal zero suppresses the queued signal; PTRACE_SYSCALL also starts
        // syscall tracing from this stop.
        if (xp(PTRACE_SYSCALL, pid, 0, 0) != 0) {
            line("suppress-cont-failed", errno); failures++;
        } else {
            suppressed = 1;
        }
    }

    int saw_read_entry = 0, saw_read_exit = 0, checked_suppress = 0;
    for (int i = 0; i < 96 && !saw_read_exit; i++) {
        if (!wait_stop(pid, &st, "syscall-raw")) break;
        if (suppressed && !checked_suppress) {
            checked_suppress = 1;
            char note = 0;
            errno = 0;
            if (read(note_r, &note, 1) != -1 || errno != EAGAIN) {
                say("suppress-leaked\n"); failures++;
            } else {
                say("suppress-ok\n");
            }
        }
        if (WSTOPSIG(st) != (SIGTRAP | 0x80)) { line("syscall-sig", WSTOPSIG(st)); failures++; break; }
        struct user_pt_regs regs;
        memset(&regs, 0, sizeof regs);
        if (xp(PTRACE_GETREGS, pid, &regs, 0) != 0) {
            say("syscall-regs-failed\n"); failures++; break;
        }
        if (regs.regs[8] == SYS_read) {
            if (!saw_read_entry) {
                saw_read_entry = 1;
                say("read-entry\n");
                if (write(ctrl_w, "g", 1) != 1) failures++;
            } else {
                line("read-exit", (long)regs.regs[0]);
                if (regs.regs[0] != 1) failures++;
                saw_read_exit = 1;
            }
        }
        if (!saw_read_exit && xp(PTRACE_SYSCALL, pid, 0, 0) != 0) {
            line("syscall-failed", errno); failures++; break;
        }
    }
    fcntl(note_r, F_SETFL, flags);
    if (!saw_read_entry || !saw_read_exit) { say("read-exit-missing\n"); failures++; }

    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("exec-cont-failed", errno); failures++; }
    if (write(ctrl_w, "e", 1) != 1) failures++;
    if (wait_stop(pid, &st, "exec-raw")) {
        line("exec-event", st >> 8);
        if ((st >> 8) != (SIGTRAP | (PTRACE_EVENT_EXEC << 8))) failures++;
        unsigned long msg = 0;
        if (xp(PTRACE_GETEVENTMSG, pid, 0, &msg) != 0 || msg != (unsigned long)pid) {
            line("exec-msg", (long)msg); failures++;
        } else {
            say("eventmsg-ok\n");
        }
        if (xp(PTRACE_SINGLESTEP, pid, 0, 0) != 0) {
            line("exec-step-failed", errno); failures++;
        }
        if (wait_stop(pid, &st, "exec-step-raw")) {
            line("exec-step", WSTOPSIG(st));
            if (WSTOPSIG(st) != SIGTRAP) failures++;
            if (xp(PTRACE_CONT, pid, 0, 0) != 0) {
                line("exec-finish-failed", errno); failures++;
            }
        }
    }
    if (waitpid(pid, &st, 0) == pid && WIFEXITED(st)) {
        line("child-exit", WEXITSTATUS(st));
        if (WEXITSTATUS(st) != 0) failures++;
    } else {
        line("child-end-raw", st); failures++;
    }
    line("failures", failures);
    return failures == 0 ? 0 : 1;
}
"#;

const FORK_EVENT_GUEST: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PTRACE_SETOPTIONS
#define PTRACE_SETOPTIONS 0x4200
#endif
#ifndef PTRACE_GETEVENTMSG
#define PTRACE_GETEVENTMSG 0x4201
#endif
#ifndef PTRACE_O_TRACEFORK
#define PTRACE_O_TRACEFORK 2
#endif
#ifndef PTRACE_EVENT_FORK
#define PTRACE_EVENT_FORK 1
#endif

static int failures;
static void say(const char *s) { ssize_t r = write(1, s, strlen(s)); (void)r; }
static void line(const char *tag, long value) {
    char buf[96];
    int n = snprintf(buf, sizeof buf, "%s=%ld\n", tag, value);
    ssize_t r = write(1, buf, (size_t)n); (void)r;
}
static long xp(int req, pid_t pid, void *addr, void *data) {
    errno = 0;
    return ptrace((enum __ptrace_request)req, pid, addr, data);
}

int main(void) {
    pid_t pid = fork();
    if (pid == 0) {
        if (ptrace(PTRACE_TRACEME, 0, 0, 0) != 0) _exit(2);
        raise(SIGSTOP);
        pid_t grandchild = fork();
        if (grandchild == 0) _exit(7);
        if (grandchild < 0) _exit(3);
        _exit(0);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid || !WIFSTOPPED(st)) { say("traceme-stop-missing\n"); return 1; }
    line("traceme-stop", WSTOPSIG(st));
    if (xp(PTRACE_SETOPTIONS, pid, 0, (void *)(long)PTRACE_O_TRACEFORK) != 0) {
        line("setoptions-failed", errno); return 1;
    }
    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("cont-failed", errno); return 1; }
    if (waitpid(pid, &st, 0) != pid || !WIFSTOPPED(st)) { line("fork-stop-raw", st); return 1; }
    line("fork-event", st >> 8);
    if ((st >> 8) != (SIGTRAP | (PTRACE_EVENT_FORK << 8))) failures++;
    unsigned long message = 0;
    if (xp(PTRACE_GETEVENTMSG, pid, 0, &message) != 0 || message == 0) {
        line("fork-msg-failed", errno); failures++;
    } else {
        line("fork-child", (long)message);
    }
    pid_t grandchild = (pid_t)message;
    int gst = 0;
    if (grandchild > 0 && waitpid(grandchild, &gst, 0) == grandchild && WIFSTOPPED(gst)) {
        line("grandchild-stop", WSTOPSIG(gst));
        if (WSTOPSIG(gst) != SIGSTOP) failures++;
        // Detach the automatically attached child. It is not the tracer's child, so after a
        // detach it is no longer waitable here; the tracee continues and the grandchild exits
        // on its own.
        if (xp(PTRACE_DETACH, grandchild, 0, 0) != 0) { line("grandchild-detach", errno); failures++; }
    } else {
        say("grandchild-missing\n"); failures++;
    }
    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("parent-cont-failed", errno); failures++; }
    if (waitpid(pid, &st, 0) == pid && WIFEXITED(st)) {
        line("tracee-exit", WEXITSTATUS(st));
        if (WEXITSTATUS(st) != 0) failures++;
    } else {
        line("tracee-end-raw", st); failures++;
    }
    line("failures", failures);
    return failures == 0 ? 0 : 1;
}
"#;

const VFORK_EVENT_GUEST: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PTRACE_SETOPTIONS
#define PTRACE_SETOPTIONS 0x4200
#endif
#ifndef PTRACE_GETEVENTMSG
#define PTRACE_GETEVENTMSG 0x4201
#endif
#ifndef PTRACE_O_TRACEVFORK
#define PTRACE_O_TRACEVFORK 4
#endif
#ifndef PTRACE_EVENT_VFORK
#define PTRACE_EVENT_VFORK 2
#endif

static int failures;
static void say(const char *s) { ssize_t r = write(1, s, strlen(s)); (void)r; }
static void line(const char *tag, long value) {
    char buf[96];
    int n = snprintf(buf, sizeof buf, "%s=%ld\n", tag, value);
    ssize_t r = write(1, buf, (size_t)n); (void)r;
}
static long xp(int req, pid_t pid, void *addr, void *data) {
    errno = 0;
    return ptrace((enum __ptrace_request)req, pid, addr, data);
}

int main(void) {
    pid_t pid = fork();
    if (pid == 0) {
        if (ptrace(PTRACE_TRACEME, 0, 0, 0) != 0) _exit(2);
        raise(SIGSTOP);
        pid_t child = vfork();
        if (child == 0) _exit(7);
        if (child < 0) _exit(3);
        _exit(0);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid || !WIFSTOPPED(st)) { say("traceme-stop-missing\n"); return 1; }
    line("traceme-stop", WSTOPSIG(st));
    if (xp(PTRACE_SETOPTIONS, pid, 0, (void *)(long)PTRACE_O_TRACEVFORK) != 0) {
        line("setoptions-failed", errno); return 1;
    }
    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("cont-failed", errno); return 1; }
    if (waitpid(pid, &st, 0) != pid || !WIFSTOPPED(st)) { line("vfork-stop-raw", st); return 1; }
    line("vfork-event", st >> 8);
    if ((st >> 8) != (SIGTRAP | (PTRACE_EVENT_VFORK << 8))) failures++;
    unsigned long message = 0;
    if (xp(PTRACE_GETEVENTMSG, pid, 0, &message) != 0 || message == 0) {
        line("vfork-msg-failed", errno); failures++;
    } else {
        line("vfork-child", (long)message);
    }
    // The parent stays parked in the vfork wait; resume it so the child's exit can wake it.
    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("parent-cont-failed", errno); failures++; }
    pid_t child = (pid_t)message;
    int cst = 0;
    if (child > 0 && waitpid(child, &cst, 0) == child && WIFSTOPPED(cst)) {
        line("vfork-child-stop", WSTOPSIG(cst));
        if (WSTOPSIG(cst) != SIGSTOP) failures++;
        if (xp(PTRACE_CONT, child, 0, 0) != 0) { line("child-cont-failed", errno); failures++; }
    } else {
        say("vfork-child-missing\n"); failures++;
    }
    if (waitpid(pid, &st, 0) == pid && WIFEXITED(st)) {
        line("tracee-exit", WEXITSTATUS(st));
        if (WEXITSTATUS(st) != 0) failures++;
    } else {
        line("tracee-end-raw", st); failures++;
    }
    line("failures", failures);
    return failures == 0 ? 0 : 1;
}
"#;

const HWDEBUG_GUEST: &str = r#"
#define _GNU_SOURCE
#include <elf.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>
#include <asm/ptrace.h>

#ifndef TRAP_HWBKPT
#define TRAP_HWBKPT 4
#endif
#ifndef NT_ARM_HW_BREAK
#define NT_ARM_HW_BREAK 0x402
#define NT_ARM_HW_WATCH 0x403
#endif
#ifndef PTRACE_GETREGS
#define PTRACE_GETREGS 12
#endif
#ifndef PTRACE_GETREGSET
#define PTRACE_GETREGSET 0x4204
#define PTRACE_SETREGSET 0x4205
#endif

#define DBG_E        1u
#define DBG_EL0      (2u << 1)
#define DBG_TYPE(t)  ((uint32_t)(t) << 3)
#define DBG_LEN_4    (0xfu << 5)
#define DBG_LEN_8    (0xffu << 5)
#define BP_SLOT      0
#define WP_SLOT      0
#define MAX_BRPS     4
#define MAX_WRPS     2

static int failures;
static int ctrl_r = -1, ctrl_w = -1;
static volatile uint64_t watched = 0x1111222233334444ull;

static void say(const char *s) { ssize_t r = write(1, s, strlen(s)); (void)r; }
static void line(const char *tag, long value) {
    char buf[128];
    int n = snprintf(buf, sizeof buf, "%s=%ld\n", tag, value);
    ssize_t r = write(1, buf, (size_t)n); (void)r;
}

static long xp(int req, pid_t pid, void *addr, void *data) {
    errno = 0;
    return ptrace((enum __ptrace_request)req, pid, addr, data);
}

static int wait_stop(pid_t pid, int *status, const char *tag) {
    if (waitpid(pid, status, 0) != pid) { line("wait-failed", errno); failures++; return 0; }
    if (!WIFSTOPPED(*status)) { line(tag, *status); failures++; return 0; }
    return 1;
}

static uint32_t ctrl_word(uint32_t access, uint32_t len) {
    return DBG_E | DBG_EL0 | DBG_TYPE(access) | len;
}

static int hw_get(pid_t pid, int note, struct user_hwdebug_state *state) {
    memset(state, 0, sizeof *state);
    struct iovec iov = { state, sizeof *state };
    return (int)xp(PTRACE_GETREGSET, pid, (void *)(long)note, &iov);
}

static int hw_set(pid_t pid, int note, struct user_hwdebug_state *state) {
    struct iovec iov = { state, sizeof *state };
    return (int)xp(PTRACE_SETREGSET, pid, (void *)(long)note, &iov);
}

static int get_pc(pid_t pid, uint64_t *pc) {
    struct user_pt_regs regs;
    memset(&regs, 0, sizeof regs);
    if (xp(PTRACE_GETREGS, pid, &regs, 0) != 0) return -1;
    *pc = regs.pc;
    return 0;
}

static int get_trap(pid_t pid, uint64_t *addr) {
    siginfo_t info;
    memset(&info, 0, sizeof info);
    if (xp(PTRACE_GETSIGINFO, pid, &info, 0) != 0) return -1;
    line("trap-signo", info.si_signo);
    line("trap-code", info.si_code);
    line("trap-addr", (long)info.si_addr);
    if (info.si_signo != SIGTRAP || info.si_code != TRAP_HWBKPT) return -2;
    *addr = (uint64_t)(uintptr_t)info.si_addr;
    return 0;
}

__attribute__((noinline)) static void hit_one(void) { __asm__ __volatile__("" ::: "memory"); }
__attribute__((noinline)) static void hit_two(void) { __asm__ __volatile__("" ::: "memory"); }

static int child_loop(void) {
    if (xp(PTRACE_TRACEME, 0, 0, 0) != 0) _exit(2);
    if (raise(SIGSTOP) != 0) _exit(3);
    for (;;) {
        char cmd = 0;
        ssize_t n = read(ctrl_r, &cmd, 1);
        if (n != 1) _exit(4);
        if (cmd == '1') {
            hit_one();
        } else if (cmd == '2') {
            hit_two();
        } else if (cmd == '3') {
            watched = 0xaabbccddeeff0011ull;
            if (watched == 0xaabbccddeeff0011ull) say("stored-ok\n");
            else { say("stored-bad\n"); _exit(7); }
        } else if (cmd == 'q') {
            _exit(0);
        } else {
            _exit(5);
        }
    }
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "child") == 0) return child_loop();

    int ctrl[2];
    if (pipe(ctrl) != 0) return 1;
    ctrl_r = ctrl[0];
    ctrl_w = ctrl[1];
    pid_t pid = fork();
    if (pid == 0) {
        close(ctrl_w);
        ctrl_w = -1;
        child_loop();
        _exit(6);
    }
    close(ctrl_r);
    ctrl_r = -1;

    int st = 0;
    if (!wait_stop(pid, &st, "traceme-raw")) return 1;
    line("traceme-stop", WSTOPSIG(st));
    if (WSTOPSIG(st) != SIGSTOP) failures++;

    struct user_hwdebug_state state;
    memset(&state, 0, sizeof state);
    if (hw_get(pid, NT_ARM_HW_BREAK, &state) != 0) {
        line("brp-get", errno); failures++;
    } else {
        line("brp-info", (long)(state.dbg_info & 0xff));
        line("brp-arch", (long)(state.dbg_info >> 8));
        if ((state.dbg_info & 0xff) != MAX_BRPS) failures++;
        if ((state.dbg_info >> 8) != 6) failures++;
        line("brp-size", (long)sizeof state);
    }
    if (hw_get(pid, NT_ARM_HW_WATCH, &state) != 0) {
        line("wrp-get", errno); failures++;
    } else {
        line("wrp-info", (long)(state.dbg_info & 0xff));
        line("wrp-arch", (long)(state.dbg_info >> 8));
        if ((state.dbg_info & 0xff) != MAX_WRPS) failures++;
        if ((state.dbg_info >> 8) != 6) failures++;
    }

    // The note advertises four breakpoints and two watchpoints, so enabling the fifth or
    // third slot must fail instead of silently doing nothing, and a control word of the wrong
    // kind must be refused.
    memset(&state, 0, sizeof state);
    state.dbg_regs[MAX_BRPS].addr = (uint64_t)(uintptr_t)hit_one;
    state.dbg_regs[MAX_BRPS].ctrl = ctrl_word(0, DBG_LEN_4);
    if (hw_set(pid, NT_ARM_HW_BREAK, &state) == 0 || errno != ENOSPC) {
        line("brp-overflow", errno); failures++;
    } else {
        say("brp-overflow-ok\n");
    }
    memset(&state, 0, sizeof state);
    state.dbg_regs[MAX_WRPS].addr = (uint64_t)(uintptr_t)&watched;
    state.dbg_regs[MAX_WRPS].ctrl = ctrl_word(2, DBG_LEN_8);
    if (hw_set(pid, NT_ARM_HW_WATCH, &state) == 0 || errno != ENOSPC) {
        line("wrp-overflow", errno); failures++;
    } else {
        say("wrp-overflow-ok\n");
    }
    memset(&state, 0, sizeof state);
    state.dbg_regs[BP_SLOT].addr = (uint64_t)(uintptr_t)hit_one;
    state.dbg_regs[BP_SLOT].ctrl = ctrl_word(2, DBG_LEN_4);
    if (hw_set(pid, NT_ARM_HW_BREAK, &state) == 0 || errno != EINVAL) {
        line("brp-bad-type", errno); failures++;
    } else {
        say("brp-bad-type-ok\n");
    }
    memset(&state, 0, sizeof state);
    state.dbg_regs[WP_SLOT].addr = (uint64_t)(uintptr_t)&watched;
    state.dbg_regs[WP_SLOT].ctrl = ctrl_word(0, DBG_LEN_4);
    if (hw_set(pid, NT_ARM_HW_WATCH, &state) == 0 || errno != EINVAL) {
        line("wrp-bad-type", errno); failures++;
    } else {
        say("wrp-bad-type-ok\n");
    }

    // A gdb-style 'hbreak hit_one': slot 0 is DBGBVR/DBGBCR, execute at EL0, four bytes.
    if (hw_get(pid, NT_ARM_HW_BREAK, &state) != 0) {
        line("brp-get2", errno); failures++;
    }
    state.dbg_regs[BP_SLOT].addr = (uint64_t)(uintptr_t)hit_one;
    state.dbg_regs[BP_SLOT].ctrl = ctrl_word(0, DBG_LEN_4);
    if (hw_set(pid, NT_ARM_HW_BREAK, &state) != 0) {
        line("brp-set", errno); failures++;
    } else {
        struct user_hwdebug_state back;
        if (hw_get(pid, NT_ARM_HW_BREAK, &back) != 0) {
            line("brp-readback", errno); failures++;
        } else if (back.dbg_regs[BP_SLOT].addr != (uint64_t)(uintptr_t)hit_one
                   || (back.dbg_regs[BP_SLOT].ctrl & DBG_E) == 0) {
            line("brp-back-addr", (long)back.dbg_regs[BP_SLOT].addr);
            line("brp-back-ctrl", (long)back.dbg_regs[BP_SLOT].ctrl);
            failures++;
        } else {
            say("bp-set\n");
        }
    }

    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("bp1-cont", errno); failures++; }
    if (write(ctrl_w, "1", 1) != 1) failures++;
    if (wait_stop(pid, &st, "bp1-raw")) {
        line("bp1-stop", WSTOPSIG(st));
        if (WSTOPSIG(st) != SIGTRAP) failures++;
        uint64_t pc = 0;
        if (get_pc(pid, &pc) != 0) {
            line("bp1-regs", errno); failures++;
        } else {
            line("bp1-pc", (long)pc);
            if (pc == (uint64_t)(uintptr_t)hit_one) say("bp1-pc-ok\n");
            else failures++;
            uint64_t addr = 0;
            if (get_trap(pid, &addr) != 0) {
                failures++;
            } else if (addr != pc) {
                line("bp1-far", (long)addr); failures++;
            } else {
                say("bp1-trap-ok\n");
            }
        }
    }

    // Move the same hardware breakpoint to hit_two, as gdb does when a breakpoint is changed.
    if (hw_get(pid, NT_ARM_HW_BREAK, &state) != 0) {
        line("brp-get3", errno); failures++;
    }
    state.dbg_regs[BP_SLOT].addr = (uint64_t)(uintptr_t)hit_two;
    state.dbg_regs[BP_SLOT].ctrl = ctrl_word(0, DBG_LEN_4);
    if (hw_set(pid, NT_ARM_HW_BREAK, &state) != 0) {
        line("brp-change", errno); failures++;
    } else {
        say("bp-change-ok\n");
    }
    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("bp2-cont", errno); failures++; }
    if (write(ctrl_w, "2", 1) != 1) failures++;
    if (wait_stop(pid, &st, "bp2-raw")) {
        line("bp2-stop", WSTOPSIG(st));
        if (WSTOPSIG(st) != SIGTRAP) failures++;
        uint64_t pc = 0;
        if (get_pc(pid, &pc) != 0) {
            line("bp2-regs", errno); failures++;
        } else {
            line("bp2-pc", (long)pc);
            if (pc == (uint64_t)(uintptr_t)hit_two) say("bp2-pc-ok\n");
            else failures++;
            uint64_t addr = 0;
            if (get_trap(pid, &addr) != 0) {
                failures++;
            } else if (addr != pc) {
                line("bp2-far", (long)addr); failures++;
            } else {
                say("bp2-trap-ok\n");
            }
        }
    }

    // PTRACE_SINGLESTEP disables the breakpoint for one instruction, so stepping from a
    // breakpoint stop leaves the function entry instead of reporting the same breakpoint.
    if (xp(PTRACE_SINGLESTEP, pid, 0, 0) != 0) { line("step-request", errno); failures++; }
    if (wait_stop(pid, &st, "step-raw")) {
        line("step-stop", WSTOPSIG(st));
        if (WSTOPSIG(st) != SIGTRAP) failures++;
        uint64_t pc = 0;
        if (get_pc(pid, &pc) != 0) {
            line("step-regs", errno); failures++;
        } else {
            line("step-pc", (long)pc);
            // The first instruction of this leaf is RET, so one step returns to the caller.
            // The point is that it left the breakpoint address instead of reporting it again.
            if (pc != (uint64_t)(uintptr_t)hit_two) say("step-pc-ok\n");
            else failures++;
        }
    }

    // Remove the execute breakpoint and install a store watchpoint on the global.
    if (hw_get(pid, NT_ARM_HW_BREAK, &state) != 0) {
        line("brp-get4", errno); failures++;
    }
    state.dbg_regs[BP_SLOT].addr = 0;
    state.dbg_regs[BP_SLOT].ctrl = 0;
    if (hw_set(pid, NT_ARM_HW_BREAK, &state) != 0) {
        line("brp-clear", errno); failures++;
    }
    if (hw_get(pid, NT_ARM_HW_WATCH, &state) != 0) {
        line("wrp-get2", errno); failures++;
    }
    state.dbg_regs[WP_SLOT].addr = (uint64_t)(uintptr_t)&watched;
    state.dbg_regs[WP_SLOT].ctrl = ctrl_word(2, DBG_LEN_8);
    if (hw_set(pid, NT_ARM_HW_WATCH, &state) != 0) {
        line("wrp-set", errno); failures++;
    } else {
        say("wp-set\n");
    }

    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("wp-cont", errno); failures++; }
    if (write(ctrl_w, "3", 1) != 1) failures++;
    if (wait_stop(pid, &st, "wp-raw")) {
        line("wp-stop", WSTOPSIG(st));
        if (WSTOPSIG(st) != SIGTRAP) failures++;
        uint64_t addr = 0;
        if (get_trap(pid, &addr) != 0) {
            failures++;
        } else if (addr != (uint64_t)(uintptr_t)&watched) {
            line("wp-far", (long)addr); failures++;
        } else {
            say("wp-addr-ok\n");
        }
    }

    if (xp(PTRACE_CONT, pid, 0, 0) != 0) { line("finish-cont", errno); failures++; }
    if (write(ctrl_w, "q", 1) != 1) failures++;
    if (waitpid(pid, &st, 0) == pid && WIFEXITED(st)) {
        line("child-exit", WEXITSTATUS(st));
        if (WEXITSTATUS(st) != 0) failures++;
    } else {
        line("child-end-raw", st); failures++;
    }
    line("failures", failures);
    return failures == 0 ? 0 : 1;
}
"#;

fn assert_lines(output: &str, expected: &[&str]) {
    for line in expected {
        assert!(
            output.lines().any(|actual| actual == *line),
            "missing guest line {line:?} in:\n{output}"
        );
    }
}

#[test]
fn guest_tracer_single_steps_reads_registers_and_memory_and_traces_a_syscall() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("tracer");
    let image = compile(&dir, "tracer", TRACER_GUEST);
    let (output, code) = rox(&image, 20_000_000);
    assert_eq!(code, 0, "guest tracer failed:\n{output}");
    assert_lines(
        &output,
        &[
            "exec-stop=5",
            "prstatus-ok",
            "prstatus-len=272",
            "fpsimd-ok",
            "regs-ok",
            "peek-ok",
            "poke-ok",
            "step-stop=5",
            "write-entry",
            "detached",
            "memok",
            "child-exit=0",
            "failures=0",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn guest_attach_and_detach_models_the_kernel_stop() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("attach");
    let image = compile(&dir, "attach", ATTACH_GUEST);
    let (output, code) = rox(&image, 20_000_000);
    assert_eq!(code, 0, "guest attach test failed:\n{output}");
    assert_lines(&output, &["attach-stop=19", "child-exit=0", "failures=0"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn guest_gdb_style_attach_options_exec_event_and_signal_injection() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("gdb");
    let image = compile(&dir, "gdb", GDB_GUEST);
    let (output, code) = rox(&image, 40_000_000);
    assert_eq!(code, 0, "guest gdb-style test failed:\n{output}");
    assert_lines(
        &output,
        &[
            "attach-stop=19",
            "options-ok",
            "sig-stop=10",
            "sig-signo=10",
            "siginfo-ok",
            "handler-ok",
            "suppress-ok",
            "read-entry",
            "read-exit=1",
            "exec-event=1029",
            "eventmsg-ok",
            "exec-step=5",
            "child-exit=0",
            "failures=0",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn guest_tracefork_reports_the_event_and_auto_attaches_the_child() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("fork-event");
    let image = compile(&dir, "fork_event", FORK_EVENT_GUEST);
    let (output, code) = rox(&image, 20_000_000);
    assert_eq!(code, 0, "guest tracefork test failed:\n{output}");
    assert_lines(
        &output,
        &[
            "traceme-stop=19",
            "fork-event=261",
            "grandchild-stop=19",
            "tracee-exit=0",
            "failures=0",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn guest_hardware_breakpoints_watchpoints_and_single_step() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("hwdebug");
    let image = compile(&dir, "hwdebug", HWDEBUG_GUEST);
    let (output, code) = rox(&image, 40_000_000);
    assert_eq!(code, 0, "guest hwdebug test failed:\n{output}");
    assert_lines(
        &output,
        &[
            "traceme-stop=19",
            "brp-info=4",
            "brp-arch=6",
            "wrp-info=2",
            "wrp-arch=6",
            "brp-overflow-ok",
            "wrp-overflow-ok",
            "brp-bad-type-ok",
            "wrp-bad-type-ok",
            "bp-set",
            "bp1-stop=5",
            "bp1-pc-ok",
            "trap-code=4",
            "bp1-trap-ok",
            "bp-change-ok",
            "bp2-stop=5",
            "bp2-pc-ok",
            "bp2-trap-ok",
            "step-stop=5",
            "step-pc-ok",
            "wp-set",
            "wp-stop=5",
            "trap-code=4",
            "wp-addr-ok",
            "stored-ok",
            "child-exit=0",
            "failures=0",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn guest_tracevfork_reports_the_event_and_auto_attaches_the_child() {
    if toolchain().is_none() {
        return;
    }
    let dir = workdir("vfork-event");
    let image = compile(&dir, "vfork_event", VFORK_EVENT_GUEST);
    let (output, code) = rox(&image, 20_000_000);
    assert_eq!(code, 0, "guest tracevfork test failed:\n{output}");
    assert_lines(
        &output,
        &[
            "traceme-stop=19",
            "vfork-event=517",
            "vfork-child-stop=19",
            "tracee-exit=0",
            "failures=0",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
}
