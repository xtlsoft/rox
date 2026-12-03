//! Differential tests for the syscall families added by the coverage work (WS-B): System V
//! shared memory, message queues and semaphores, POSIX message queues, real credentials and
//! the newer calls (keys, fanotify, file handles, clock adjustment, `sched_*attr`,
//! `io_pgetevents`, the mount API, `cachestat`, futex2, `statmount`/`listmount`, the LSM
//! calls, the `*xattrat` family, `file_getattr`, `listns`, landlock and the refused
//! administrative calls).
//!
//! Each guest is one C source compiled twice: statically for aarch64 (run under the T0
//! interpreter and the T2 engine) and natively for x86-64. The native run is the reference,
//! because every one of these calls is answered by the host kernel and qemu-user does not
//! implement many of them; where qemu-aarch64 implements a whole family it is checked too.
//! The guests print booleans and errno names only, so the output does not depend on ids,
//! addresses or timing. A missing cross compiler skips the test.

use std::path::{Path, PathBuf};
use std::process::Command;

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-cli-sysfam-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(compiler: &str, src: &Path, exe: &Path, extra: &[&str]) {
    let output = Command::new(compiler)
        .arg(src)
        .arg("-o")
        .arg(exe)
        .args(["-O2", "-Wno-unused-result"])
        .args(extra)
        .output()
        .expect("run compiler");
    assert!(
        output.status.success(),
        "{compiler} failed for {}: {}",
        src.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Run a command under a timeout and return (exit code, stdout).
fn run(mut command: Command) -> (i32, String) {
    for name in [
        "ROX_T2",
        "ROX_JIT",
        "ROX_ENGINE",
        "ROX_SYSROOT",
        "ROX_AOT_CACHE",
    ] {
        command.env_remove(name);
    }
    let output = command.output().expect("spawn");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
    )
}

fn timed(program: &str) -> Command {
    let mut command = Command::new("timeout");
    command.arg("120").arg(program);
    command
}

/// Compile `source`, run it natively, under rox T0 and T2 (and qemu when `qemu` is set) with
/// `args`, and require identical output.
fn differential(label: &str, source: &str, args: &[&str], qemu: bool) {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) || !have("cc") {
        eprintln!("skipping {label}: {CROSS_CC}, cc or {SYSROOT} is missing");
        return;
    }
    let dir = scratch(label);
    let src = dir.join(format!("{label}.c"));
    std::fs::write(&src, source).unwrap();
    let guest = dir.join(label);
    let native = dir.join(format!("{label}-native"));
    compile(CROSS_CC, &src, &guest, &["-static"]);
    compile("cc", &src, &native, &["-lrt"]);
    let dir_arg = dir.to_str().unwrap().to_string();
    let args: Vec<String> = args
        .iter()
        .map(|arg| arg.replace("{dir}", &dir_arg))
        .collect();

    let mut command = timed(native.to_str().unwrap());
    command.args(&args);
    let (code, reference) = run(command);
    assert_eq!(code, 0, "{label}: native reference failed:\n{reference}");
    assert!(!reference.is_empty());

    for engine in ["interp", "t2"] {
        let mut command = timed(env!("CARGO_BIN_EXE_rox"));
        command.arg("--engine").arg(engine).arg(&guest).args(&args);
        let (code, out) = run(command);
        assert_eq!(code, 0, "{label} under {engine} exited {code}:\n{out}");
        assert_eq!(
            out, reference,
            "{label}: {engine} differs from the host kernel"
        );
    }
    if qemu && have("qemu-aarch64") {
        let mut command = timed("qemu-aarch64");
        command.arg(&guest).args(&args);
        let (code, out) = run(command);
        assert_eq!(code, 0, "{label} under qemu exited {code}:\n{out}");
        assert_eq!(
            out, reference,
            "{label}: qemu-aarch64 differs from the host kernel"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sysv_shared_memory_postgres_style() {
    differential("sysv_shm", include_str!("guests/sysv_shm.c"), &[], true);
}

#[test]
fn sysv_messages_and_semaphores() {
    differential(
        "sysv_msgsem",
        include_str!("guests/sysv_msgsem.c"),
        &[],
        true,
    );
}

#[test]
fn posix_message_queues() {
    // qemu-aarch64 10.2 rejects mq_notify(SIGEV_NONE), so only the host kernel is compared.
    differential("posix_mq", include_str!("guests/posix_mq.c"), &[], false);
}

#[test]
fn real_credentials() {
    differential("creds", include_str!("guests/creds.c"), &[], true);
}

#[test]
fn credentials_are_per_process() {
    // As root this drops privileges in forked children and checks the parent keeps its own;
    // unprivileged it checks the same calls fail identically on every engine.
    differential("creds_fork", include_str!("guests/creds_fork.c"), &[], true);
}

#[test]
fn nonblocking_sockets_report_eagain_next_to_a_runnable_process() {
    differential(
        "nonblock_sock",
        include_str!("guests/nonblock_sock.c"),
        &[],
        true,
    );
}

/// An `EPOLLET` registration reports the data that arrives after the guest saw the source
/// empty (a short `recv`/`read`/`readv`/`recvmsg`, `EAGAIN`, an `accept`) or full, even when
/// no `epoll_wait` ran in between. The lost edge was the intermittent `nginx-localhost`
/// reset: the blank line of a request arriving between nginx's `recv` and its `epoll_wait`.
#[test]
fn an_epollet_edge_follows_a_short_receive() {
    differential(
        "epoll_edges",
        include_str!("guests/epoll_edges.c"),
        &[],
        true,
    );
}

#[test]
fn short_sleeps_never_look_like_a_deadlock_on_a_loaded_host() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping sleepers: {CROSS_CC} or {SYSROOT} is missing");
        return;
    }
    let dir = scratch("sleepers");
    let src = dir.join("sleepers.c");
    std::fs::write(&src, include_str!("guests/sleepers.c")).unwrap();
    let guest = dir.join("sleepers");
    compile(CROSS_CC, &src, &guest, &["-static", "-pthread"]);
    // Keep every core busy so the host clock moves on while the scheduler is deciding what to
    // run, which is what used to make an expiring sleep look like "nothing can run".
    let stop = Arc::new(AtomicBool::new(false));
    let spinners: Vec<_> = (0..std::thread::available_parallelism().map_or(4, |n| n.get()))
        .map(|_| {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
            })
        })
        .collect();
    let mut failures = Vec::new();
    for engine in ["interp", "interp", "interp", "t2"] {
        let mut command = timed(env!("CARGO_BIN_EXE_rox"));
        command.arg("--engine").arg(engine).arg(&guest);
        let (code, out) = run(command);
        if code != 0 || out != "slept=2400\n" {
            failures.push(format!("{engine}: exit {code}, stdout {out:?}"));
        }
    }
    stop.store(true, Ordering::Relaxed);
    for spinner in spinners {
        spinner.join().unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn newer_syscalls_match_the_host_kernel() {
    // qemu-aarch64 reports ENOSYS for most of these calls.
    differential(
        "newer_syscalls",
        include_str!("guests/newer_syscalls.c"),
        &["{dir}"],
        false,
    );
}

#[test]
fn ignored_sigchld_reaps_children_automatically() {
    // qemu-aarch64 10.2 ignores SA_NOCLDWAIT, so only the host kernel is compared.
    differential("autoreap", include_str!("guests/autoreap.c"), &[], false);
}

#[test]
fn pty_master_ioctls_reach_the_host() {
    // qemu-aarch64 10.2 does not implement TIOCGPTLCK or TIOCGPKT.
    differential(
        "pty_master",
        include_str!("guests/pty_master.c"),
        &[],
        false,
    );
}

#[test]
fn fake_root_credentials_follow_the_kernel_rules() {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping fake_root: {CROSS_CC} or {SYSROOT} is missing");
        return;
    }
    let dir = scratch("fake_root");
    let src = dir.join("fake_root.c");
    std::fs::write(&src, include_str!("guests/fake_root.c")).unwrap();
    let guest = dir.join("fake_root");
    compile(CROSS_CC, &src, &guest, &["-static"]);
    let expected = "start uid=0,0,0 gid=0,0,0 groups=1:0\n\
                    getuid=0 geteuid=0\n\
                    setgroups=0\n\
                    setresgid=0\n\
                    setresuid=0\n\
                    dropped uid=42,42,42 gid=65534,65534,65534 groups=1:65534\n\
                    setfsuid_old=42\n\
                    regain=-1 eperm=1\n\
                    setgroups_again=-1 eperm=1\n\
                    setuid_self=0\n\
                    child uid=42,42,42 gid=65534,65534,65534 groups=1:65534\n";
    for engine in ["interp", "t2"] {
        let mut command = timed(env!("CARGO_BIN_EXE_rox"));
        command
            .env("ROX_FAKE_ROOT", "1")
            .arg("--engine")
            .arg(engine)
            .arg(&guest);
        let (code, out) = run(command);
        assert_eq!(code, 0, "fake_root under {engine} exited {code}:\n{out}");
        assert_eq!(out, expected, "fake_root under {engine}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
