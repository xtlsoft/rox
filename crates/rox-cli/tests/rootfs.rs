//! Rootfs mode (`--rootfs`) end to end: a synthetic root filesystem with a static AArch64 probe.
//!
//! The probe exercises the path syscalls a distribution depends on: absolute symlinks that must
//! resolve inside the root, `..` at the root, descriptor-relative lookups, openat2 scoping,
//! /proc/self links, AF_UNIX paths, execve of AArch64 programs and `#!` scripts, and native
//! x86-64 programs from a bind.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

const PROBE_SOURCE: &str = r#"
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>
#include <linux/openat2.h>

static void show_file(const char *label, int fd) {
    char buf[128] = {0};
    if (fd < 0) { printf("%s: error\n", label); return; }
    ssize_t n = read(fd, buf, sizeof buf - 1);
    if (n > 0 && buf[n - 1] == '\n') buf[n - 1] = 0;
    printf("%s: %s\n", label, buf);
    close(fd);
}

static void show_link(const char *label, const char *path) {
    char buf[256] = {0};
    ssize_t n = readlink(path, buf, sizeof buf - 1);
    printf("%s: %s\n", label, n < 0 ? "error" : buf);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "args") == 0) {
        for (int i = 0; i < argc; i++) printf("argv[%d]=%s\n", i, argv[i]);
        show_link("exe", "/proc/self/exe");
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "exec") == 0) {
        char *args[] = {argv[2], "args", NULL};
        execv(argv[2], args);
        perror("execv");
        return 3;
    }
    if (argc > 1 && strcmp(argv[1], "native") == 0) {
        char *args[] = {argv[2], "native-ok", NULL};
        execv(argv[2], args);
        printf("native: refused\n");
        return 0;
    }
    show_file("abs", open("/etc/marker", O_RDONLY));
    show_file("abslink", open("/abslink", O_RDONLY));
    show_file("dotdot", open("/../../../etc/marker", O_RDONLY));
    int root = open("/", O_RDONLY | O_DIRECTORY);
    show_file("dirfd-dotdot", openat(root, "../../etc/marker", O_RDONLY));
    show_file("dirfd-link", openat(root, "abslink", O_RDONLY));
    int data = open("/data", O_RDONLY | O_DIRECTORY);
    struct open_how how = {.flags = O_RDONLY, .resolve = RESOLVE_IN_ROOT};
    show_file("in-root", syscall(SYS_openat2, data, "/inner", &how, sizeof how));
    how.resolve = RESOLVE_BENEATH;
    long beneath = syscall(SYS_openat2, data, "../etc/marker", &how, sizeof how);
    printf("beneath-escape: %s\n", beneath < 0 ? "refused" : "opened");
    struct stat st;
    printf("lstat-link: %s\n", lstat("/abslink", &st) == 0 && S_ISLNK(st.st_mode) ? "link" : "error");
    printf("stat-link: %ld\n", stat("/abslink", &st) == 0 ? (long)st.st_size : -1L);
    int fd = open("/etc/marker", O_RDONLY);
    char fdpath[64];
    snprintf(fdpath, sizeof fdpath, "/proc/self/fd/%d", fd);
    show_link("fdlink", fdpath);
    show_link("exe", "/proc/self/exe");
    char cwd[256];
    chdir("/data/sub");
    printf("cwd: %s\n", getcwd(cwd, sizeof cwd));
    show_link("proc-cwd", "/proc/self/cwd");
    show_file("relative", open("../inner", O_RDONLY));
    chdir("../../../..");
    printf("cwd-top: %s\n", getcwd(cwd, sizeof cwd));
    chdir("/dirlink");
    printf("cwd-link: %s\n", getcwd(cwd, sizeof cwd));
    show_file("bind", open("/mnt/host/file", O_RDONLY));
    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    strcpy(addr.sun_path, "/run/probe.sock");
    printf("unix-bind: %s\n", bind(sock, (struct sockaddr *)&addr, sizeof addr) == 0 ? "ok" : "error");
    struct sockaddr_un back;
    socklen_t len = sizeof back;
    getsockname(sock, (struct sockaddr *)&back, &len);
    printf("unix-name: %s\n", back.sun_path);
    printf("mkdir: %s\n", mkdir("/data/newdir", 0755) == 0 ? "ok" : "error");
    printf("symlink: %s\n", symlink("/etc", "/data/newlink") == 0 ? "ok" : "error");
    show_file("new-link", open("/data/newlink/marker", O_RDONLY));
    printf("rename: %s\n", rename("/data/newlink", "/data/renamed") == 0 ? "ok" : "error");
    show_file("renamed", open("/data/renamed/marker", O_RDONLY));
    printf("unlink: %s\n", unlink("/data/renamed") == 0 ? "ok" : "error");
    printf("access-gone: %s\n", access("/data/renamed/marker", F_OK) == 0 ? "exists" : "gone");
    fflush(stdout);
    return 0;
}
"#;

fn scratch() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/rootfs-test");
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn probe() -> Option<&'static Path> {
    static PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();
    PROBE
        .get_or_init(|| {
            let ok = Command::new(CROSS_CC)
                .arg("--version")
                .output()
                .is_ok_and(|out| out.status.success());
            if !ok {
                eprintln!("skipping: {CROSS_CC} is not installed");
                return None;
            }
            let dir = scratch();
            let source = dir.join("rootfs-probe.c");
            std::fs::write(&source, PROBE_SOURCE).ok()?;
            let out = dir.join("rootfs-probe");
            let status = Command::new(CROSS_CC)
                .args(["-static", "-O1", "-o"])
                .arg(&out)
                .arg(&source)
                .status()
                .ok()?;
            status.success().then_some(out)
        })
        .as_deref()
}

/// Build a fresh synthetic rootfs for one test.
fn make_root(tag: &str, probe: &Path) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::symlink;
    let base = scratch().join(tag);
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("root");
    let host = base.join("host");
    for dir in [
        "usr/bin", "etc", "data/sub", "run", "mnt/host", "tmp", "dev",
    ] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
    }
    std::fs::create_dir_all(&host).unwrap();
    std::fs::write(root.join("etc/marker"), "inside\n").unwrap();
    std::fs::write(root.join("data/inner"), "data-inner\n").unwrap();
    std::fs::write(host.join("file"), "from-bind\n").unwrap();
    std::fs::copy(probe, root.join("usr/bin/probe")).unwrap();
    symlink("usr/bin", root.join("bin")).unwrap();
    // Absolute links: on the host these would name the host's /etc and /usr.
    symlink("/etc/marker", root.join("abslink")).unwrap();
    symlink("/data/sub", root.join("dirlink")).unwrap();
    symlink("/bin/probe", root.join("usr/bin/probe-link")).unwrap();
    std::fs::write(root.join("script.sh"), "#!/bin/probe args\n").unwrap();
    let mut perms = std::fs::metadata(root.join("script.sh"))
        .unwrap()
        .permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, 0o755);
    std::fs::set_permissions(root.join("script.sh"), perms).unwrap();
    (root, host)
}

fn rox(root: &Path, host: &Path, engine: &str, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command
        .arg("--engine")
        .arg(engine)
        .arg("--rootfs")
        .arg(root)
        .arg("--bind")
        .arg(format!("{}:/mnt/host", host.display()))
        .args(args)
        .output()
        .expect("run rox")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn path_syscalls_resolve_inside_the_rootfs() {
    let Some(probe) = probe() else {
        return;
    };
    for engine in ["interp", "t2"] {
        let (root, host) = make_root(&format!("paths-{engine}"), probe);
        let output = rox(&root, &host, engine, &["/bin/probe"]);
        let stdout = text(&output.stdout);
        assert!(
            output.status.success(),
            "{engine}: {stdout}{}",
            text(&output.stderr)
        );
        let expected = [
            "abs: inside",
            "abslink: inside",
            "dotdot: inside",
            "dirfd-dotdot: inside",
            "dirfd-link: inside",
            "in-root: data-inner",
            "beneath-escape: refused",
            "lstat-link: link",
            "stat-link: 7",
            "fdlink: /etc/marker",
            "exe: /usr/bin/probe",
            "cwd: /data/sub",
            "proc-cwd: /data/sub",
            "relative: data-inner",
            "cwd-top: /",
            "cwd-link: /data/sub",
            "bind: from-bind",
            "unix-bind: ok",
            "unix-name: /run/probe.sock",
            "mkdir: ok",
            "symlink: ok",
            "new-link: inside",
            "rename: ok",
            "renamed: inside",
            "unlink: ok",
            "access-gone: gone",
        ];
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(lines, expected, "{engine}");
        // The socket and the new directory were created inside the root, not on the host.
        assert!(root.join("run/probe.sock").exists(), "{engine}");
        assert!(root.join("data/newdir").is_dir(), "{engine}");
    }
}

#[test]
fn exec_and_scripts_stay_in_the_rootfs() {
    let Some(probe) = probe() else {
        return;
    };
    for engine in ["interp", "t2"] {
        let (root, host) = make_root(&format!("exec-{engine}"), probe);
        // execve through an absolute symlink; /proc/self/exe is the resolved guest path.
        let output = rox(
            &root,
            &host,
            engine,
            &["/bin/probe", "exec", "/usr/bin/probe-link"],
        );
        let stdout = text(&output.stdout);
        assert!(
            output.status.success(),
            "{engine}: {stdout}{}",
            text(&output.stderr)
        );
        assert_eq!(
            stdout.lines().collect::<Vec<_>>(),
            [
                "argv[0]=/usr/bin/probe-link",
                "argv[1]=args",
                "exe: /usr/bin/probe"
            ],
            "{engine}"
        );
        // A #! script exec'd by the guest: the interpreter is the rootfs's /bin/probe.
        let output = rox(&root, &host, engine, &["/bin/probe", "exec", "/script.sh"]);
        let stdout = text(&output.stdout);
        assert_eq!(
            stdout.lines().collect::<Vec<_>>(),
            [
                "argv[0]=/bin/probe",
                "argv[1]=args",
                "argv[2]=/script.sh",
                "argv[3]=args",
                "exe: /usr/bin/probe"
            ],
            "{engine}: {}",
            text(&output.stderr)
        );
        // A #! script as the top-level program, and a bare name found in the rootfs PATH.
        let output = rox(&root, &host, engine, &["/script.sh", "x"]);
        assert_eq!(
            text(&output.stdout).lines().collect::<Vec<_>>(),
            [
                "argv[0]=/bin/probe",
                "argv[1]=args",
                "argv[2]=/script.sh",
                "argv[3]=x",
                "exe: /usr/bin/probe"
            ],
            "{engine}: {}",
            text(&output.stderr)
        );
        let output = rox(
            &root,
            &host,
            engine,
            &["-E", "PATH=/nope:/bin", "probe", "args"],
        );
        assert_eq!(
            text(&output.stdout).lines().next(),
            Some("argv[0]=probe"),
            "{engine}: {}",
            text(&output.stderr)
        );
    }
}

#[test]
fn x86_programs_run_natively_only_from_a_bind() {
    let Some(probe) = probe() else {
        return;
    };
    if !cfg!(target_arch = "x86_64") {
        return;
    }
    let echo = Path::new("/bin/echo");
    if !echo.exists() {
        return;
    }
    let (root, host) = make_root("native", probe);
    std::fs::copy(echo, host.join("echo")).unwrap();
    std::fs::copy(echo, root.join("usr/bin/x86echo")).unwrap();
    let output = rox(
        &root,
        &host,
        "t2",
        &["/bin/probe", "native", "/mnt/host/echo"],
    );
    assert_eq!(
        text(&output.stdout).trim(),
        "native-ok",
        "{}",
        text(&output.stderr)
    );
    let output = rox(
        &root,
        &host,
        "t2",
        &["/bin/probe", "native", "/usr/bin/x86echo"],
    );
    assert_eq!(text(&output.stdout).trim(), "native: refused");
}

#[test]
fn shell_without_a_directory_explains_itself() {
    let output = Command::new(env!("CARGO_BIN_EXE_rox"))
        .arg("shell")
        .env_remove("ROX_ROOTFS")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(125));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("no root filesystem given"), "{stderr}");
    assert!(stderr.contains("hint: rox shell DIR"), "{stderr}");
}

#[test]
fn shell_starts_the_rootfs_login_shell() {
    let Some(probe) = probe() else {
        return;
    };
    let (root, _host) = make_root("shell", probe);
    // The probe stands in for /bin/sh: it prints the argv it was given.
    std::fs::copy(probe, root.join("usr/bin/sh")).unwrap();
    std::fs::create_dir_all(root.join("root")).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_rox"))
        .args(["shell", "--engine", "interp"])
        .arg(&root)
        .arg("args")
        .env("SECRET_HOST_VAR", "1")
        .output()
        .unwrap();
    let stdout = text(&output.stdout);
    assert!(
        stdout.starts_with("argv[0]=-sh\nargv[1]=args\n"),
        "{stdout}{}",
        text(&output.stderr)
    );
}

/// /proc/self/exe names the program on every engine, with and without a rootfs (the T1/T2
/// dispatchers used to report ENOENT until the first execve).
#[test]
fn proc_self_exe_names_the_program_on_every_engine() {
    let Some(probe) = probe() else {
        return;
    };
    let (root, host) = make_root("exe", probe);
    let plain = std::fs::canonicalize(root.join("usr/bin/probe")).unwrap();
    for engine in ["interp", "t1", "t2"] {
        let output = Command::new(env!("CARGO_BIN_EXE_rox"))
            .args(["--engine", engine])
            .arg(root.join("usr/bin/probe"))
            .arg("args")
            .env_remove("ROX_ROOTFS")
            .output()
            .unwrap();
        let stdout = text(&output.stdout);
        assert!(
            stdout.contains(&format!("exe: {}\n", plain.display())),
            "{engine}: {stdout}{}",
            text(&output.stderr)
        );
        let output = rox(&root, &host, engine, &["/bin/probe", "args"]);
        let stdout = text(&output.stdout);
        assert!(
            stdout.contains("exe: /usr/bin/probe\n"),
            "{engine} rootfs: {stdout}"
        );
    }
}
