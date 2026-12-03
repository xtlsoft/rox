//! Guests must not reach host objects they do not own.
//!
//! Path syscalls through descriptor magic links (`/proc/self/fd/N`, `/proc/<pid>/fd/N`,
//! `/dev/fd/N`, `/dev/stdin`) must reach the guest descriptor's own file, never the emulator's
//! host descriptor with the same number.
//!
//! The regression: glibc chmods through an `O_PATH` descriptor with
//! `fchmodat(AT_FDCWD, "/proc/self/fd/5", mode)`, and rox passed the path to the host literally.
//! Guest descriptor 5 is not host descriptor 5, so tar extracting a directory chmodded whatever
//! the emulator had open as fd 5 (an inherited host `/dev/null` in the compat harness, as root).
//!
//! Every test plants a *canary* file on host descriptors 0 and 3..=12 of the rox process and
//! checks that no operation the guest makes through a magic link touches it. The guest dup2s its
//! own target onto many descriptor numbers, so whichever host descriptor a guest number maps to,
//! the guest and host numbers differ for most of them.

use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

const PROBE_SOURCE: &str = r#"
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

static char path[64];
static const char *fdp(const char *fmt, int fd) { snprintf(path, sizeof path, fmt, fd); return path; }

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "fexec") == 0) { printf("fexec-ok\n"); return 0; }
    if (argc > 1 && strcmp(argv[1], "devguard") == 0) {
        struct stat st;
        printf("chmod: %d\n", chmod("/dev/null", 0755));
        printf("chown: %d\n", chown("/dev/null", 0, 0));
        int nfd = open("/dev/null", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        printf("open-trunc: %s\n", nfd >= 0 ? "ok" : strerror(errno));
        printf("fchmod: %d\n", fchmod(nfd, 0700));
        printf("utimes: %d\n", utimensat(AT_FDCWD, "/dev/null", NULL, 0));
        printf("unlink: %s\n", unlink("/dev/null") == 0 ? "removed" : strerror(errno));
        printf("rename: %s\n", rename("/dev/zero", "/dev/zero2") == 0 ? "renamed" : strerror(errno));
        printf("mkdir: %s\n", mkdir("/dev/rox-guard-test", 0755) == 0 ? "created" : strerror(errno));
        int c = open("/dev/rox-guard-test", O_WRONLY | O_CREAT, 0644);
        printf("create: %s\n", c >= 0 ? "created" : strerror(errno));
        printf("symlink: %s\n", symlink("/x", "/dev/rox-guard-test") == 0 ? "created" : strerror(errno));
        printf("mode: %o\n", stat("/dev/null", &st) == 0 ? st.st_mode & 07777 : 0);
        return 0;
    }
    const char *dir = argv[1];
    char file[512], dirpath[512], linkname[512];
    snprintf(file, sizeof file, "%s/target", dir);
    snprintf(dirpath, sizeof dirpath, "%s/tdir", dir);
    snprintf(linkname, sizeof linkname, "%s/hardlink", dir);
    int target = open(file, O_RDWR | O_CREAT | O_TRUNC, 0666);
    if (target < 0) { perror("open target"); return 2; }
    if (write(target, "0123456789", 10) != 10) return 2;
    mkdir(dirpath, 0777);
    int dirfd = open(dirpath, O_PATH | O_DIRECTORY);
    if (dirfd < 0) { perror("open dir"); return 2; }
    int moved_file = fcntl(target, F_DUPFD, 40);
    int moved_dir = fcntl(dirfd, F_DUPFD, 60);
    close(target);
    close(dirfd);
    int bad = 0;
    struct stat st, ref;
    fstat(moved_file, &ref);
    // Many guest numbers, each the target's file or directory in turn.
    for (int fd = 3; fd <= 12; fd++) {
        if (dup2(moved_dir, fd) != fd) { printf("dup2 %d failed\n", fd); return 2; }
        if (chmod(fdp("/proc/self/fd/%d", fd), 0700 + fd % 8) != 0) { printf("chmod-dir %d: %s\n", fd, strerror(errno)); bad++; }
        if (stat(dirpath, &st) != 0 || (st.st_mode & 07777) != (unsigned)(0700 + fd % 8)) { printf("dir mode %d: %o\n", fd, st.st_mode & 07777); bad++; }
        if (fchownat(AT_FDCWD, fdp("/proc/self/fd/%d", fd), getuid(), getgid(), 0) != 0) { printf("chown-dir %d: %s\n", fd, strerror(errno)); bad++; }
        if (dup2(moved_file, fd) != fd) return 2;
        if (fchmodat(AT_FDCWD, fdp("/dev/fd/%d", fd), 0600 + fd % 8, 0) != 0) { printf("chmod-file %d: %s\n", fd, strerror(errno)); bad++; }
        if (stat(file, &st) != 0 || (st.st_mode & 07777) != (unsigned)(0600 + fd % 8)) { printf("file mode %d: %o\n", fd, st.st_mode & 07777); bad++; }
        struct timespec times[2] = {{1000000 + fd, 0}, {2000000 + fd, 0}};
        if (utimensat(AT_FDCWD, fdp("/proc/self/fd/%d", fd), times, 0) != 0) { printf("utimensat %d: %s\n", fd, strerror(errno)); bad++; }
        if (stat(file, &st) != 0 || st.st_mtime != 2000000 + fd) { printf("mtime %d: %ld\n", fd, (long)st.st_mtime); bad++; }
        if (truncate(fdp("/proc/self/fd/%d", fd), 10 - fd % 4) != 0) { printf("truncate %d: %s\n", fd, strerror(errno)); bad++; }
        if (stat(file, &st) != 0 || st.st_size != 10 - fd % 4) { printf("size %d: %ld\n", fd, (long)st.st_size); bad++; }
        if (stat(fdp("/proc/self/fd/%d", fd), &st) != 0 || st.st_ino != ref.st_ino) { printf("stat %d\n", fd); bad++; }
        char pidpath[64];
        snprintf(pidpath, sizeof pidpath, "/proc/%d/fd/%d", getpid(), fd);
        if (lchown(pidpath, getuid(), getgid()) != 0 && errno != EPERM) { printf("lchown-pid %d: %s\n", fd, strerror(errno)); bad++; }
        if (chmod(pidpath, 0644) != 0) { printf("chmod-pid %d: %s\n", fd, strerror(errno)); bad++; }
        int w = open(fdp("/dev/fd/%d", fd), O_WRONLY | O_APPEND);
        if (w < 0 || write(w, "x", 1) != 1) { printf("reopen %d: %s\n", fd, strerror(errno)); bad++; }
        if (w >= 0) close(w);
    }
    // O_TMPFILE-style naming: link the descriptor's file through its magic link.
    if (linkat(AT_FDCWD, fdp("/proc/self/fd/%d", 7), AT_FDCWD, linkname, AT_SYMLINK_FOLLOW) != 0) { printf("linkat: %s\n", strerror(errno)); bad++; }
    if (stat(linkname, &st) != 0 || st.st_ino != ref.st_ino) { printf("linkat ino\n"); bad++; }
    // A descriptor the guest does not have is ENOENT, as on Linux, never the host's.
    for (int fd = 3; fd <= 12; fd++) close(fd);
    for (int fd = 3; fd <= 12; fd++) {
        errno = 0;
        if (chmod(fdp("/proc/self/fd/%d", fd), 0700) == 0 || errno != ENOENT) { printf("closed chmod %d: %s\n", fd, strerror(errno)); bad++; }
        errno = 0;
        if (truncate(fdp("/dev/fd/%d", fd), 0) == 0 || errno != ENOENT) { printf("closed truncate %d: %s\n", fd, strerror(errno)); bad++; }
        errno = 0;
        struct timespec times[2] = {{1, 0}, {1, 0}};
        if (utimensat(AT_FDCWD, fdp("/proc/self/fd/%d", fd), times, 0) == 0 || errno != ENOENT) { printf("closed utimensat %d: %s\n", fd, strerror(errno)); bad++; }
    }
    // stdin is the canary: /dev/stdin names guest descriptor 0, which is the guest's own copy.
    if (dup2(moved_file, 0) != 0) return 2;
    if (chmod("/dev/stdin", 0640) != 0) { printf("chmod stdin: %s\n", strerror(errno)); bad++; }
    if (stat(file, &st) != 0 || (st.st_mode & 07777) != 0640) { printf("stdin mode: %o\n", st.st_mode & 07777); bad++; }
    // fexecve: execve through /proc/self/fd runs the guest descriptor's program.
    int self = open("/proc/self/exe", O_RDONLY);
    int exe = fcntl(self, F_DUPFD, 9);
    dup2(exe, 5);
    printf("done bad=%d\n", bad);
    fflush(stdout);
    char *args[] = {"probe", "fexec", NULL};
    execv(fdp("/proc/self/fd/%d", 5), args);
    printf("fexec: %s\n", strerror(errno));
    return 1;
}
"#;

fn scratch() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/host-safety-test");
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
            let source = dir.join("host-safety-probe.c");
            std::fs::write(&source, PROBE_SOURCE).ok()?;
            let out = dir.join("host-safety-probe");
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

/// A fresh directory with a canary file of mode 0666.
fn setup(tag: &str) -> (PathBuf, PathBuf) {
    let base = scratch().join(tag);
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let canary = base.join("canary");
    std::fs::write(&canary, "canary-data\n").unwrap();
    std::fs::set_permissions(&canary, std::fs::Permissions::from_mode(0o666)).unwrap();
    (base, canary)
}

/// Run rox with the canary on host descriptors 0 and 3..=12.
fn run(canary: &Path, args: &[&str]) -> Output {
    let file = std::fs::File::open(canary).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command
        .args(args)
        .stdin(Stdio::from(file))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: only async-signal-safe dup2 calls between fork and exec.
    unsafe {
        command.pre_exec(|| {
            for fd in 3..=12 {
                if libc_dup2(0, fd) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    command.output().expect("run rox")
}

unsafe extern "C" {
    #[link_name = "dup2"]
    fn libc_dup2(old: i32, new: i32) -> i32;
    fn geteuid() -> u32;
}

fn check(tag: &str, base: &Path, canary: &Path, output: &Output) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let meta = std::fs::metadata(canary).unwrap();
    assert_eq!(
        meta.mode() & 0o7777,
        0o666,
        "{tag}: the canary's mode changed\n{stdout}{stderr}"
    );
    assert_eq!(
        std::fs::read(canary).unwrap(),
        b"canary-data\n",
        "{tag}: the canary's data changed"
    );
    assert!(
        meta.mtime() > 3_000_000,
        "{tag}: the canary's mtime changed"
    );
    assert!(
        stdout.contains("done bad=0\nfexec-ok\n"),
        "{tag}: {stdout}{stderr}"
    );
    assert!(output.status.success(), "{tag}: {stdout}{stderr}");
    let target = std::fs::metadata(base.join("target")).unwrap();
    assert_eq!(target.mode() & 0o7777, 0o640, "{tag}: target mode");
}

/// The default rootfs binds include the host's /dev. A (fake) root guest may not change it: a
/// metadata change is accepted and dropped, a namespace change is EPERM. Never run as real root.
#[test]
fn rootfs_root_guest_cannot_change_the_host_dev() {
    let Some(probe) = probe() else {
        return;
    };
    // SAFETY: geteuid has no preconditions.
    if unsafe { geteuid() } == 0 {
        eprintln!("skipping: never exercised as real root against the host /dev");
        return;
    }
    let before = std::fs::metadata("/dev/null").unwrap().mode();
    for engine in ["interp", "t2"] {
        let tag = format!("devguard-{engine}");
        let (base, canary) = setup(&tag);
        let root = base.join("root");
        for sub in ["usr/bin", "dev"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::copy(probe, root.join("usr/bin/probe")).unwrap();
        // The default binds (no --no-default-binds), which include the host /dev.
        let output = run(
            &canary,
            &[
                "--engine",
                engine,
                "--fake-root",
                "--rootfs",
                root.to_str().unwrap(),
                "/usr/bin/probe",
                "devguard",
            ],
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let expected = [
            "chmod: 0",
            "chown: 0",
            "open-trunc: ok",
            "fchmod: 0",
            "utimes: 0",
            "unlink: Operation not permitted",
            "rename: Operation not permitted",
            "mkdir: Operation not permitted",
            "create: Operation not permitted",
            "symlink: Operation not permitted",
            "mode: 666",
        ];
        assert_eq!(
            stdout.lines().collect::<Vec<_>>(),
            expected,
            "{engine}: {stderr}"
        );
        assert!(
            stderr.contains("not applying chmod to the host device tree"),
            "{engine}: {stderr}"
        );
        assert!(!Path::new("/dev/rox-guard-test").exists());
        assert_eq!(std::fs::metadata("/dev/null").unwrap().mode(), before);
    }
}

#[test]
fn magic_fd_links_reach_the_guest_descriptor_on_every_engine() {
    let Some(probe) = probe() else {
        return;
    };
    for engine in ["interp", "t1", "t2"] {
        let tag = format!("plain-{engine}");
        let (base, canary) = setup(&tag);
        let dir = base.to_str().unwrap();
        let output = run(&canary, &["--engine", engine, probe.to_str().unwrap(), dir]);
        check(&tag, &base, &canary, &output);
    }
}

#[test]
fn magic_fd_links_reach_the_guest_descriptor_in_rootfs_mode() {
    let Some(probe) = probe() else {
        return;
    };
    for engine in ["interp", "t1", "t2"] {
        let tag = format!("rootfs-{engine}");
        let (base, canary) = setup(&tag);
        let root = base.join("root");
        let work = base.join("work");
        for sub in ["usr/bin", "proc", "dev", "work"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::create_dir_all(&work).unwrap();
        std::fs::copy(probe, root.join("usr/bin/probe")).unwrap();
        // The host /dev bind is what made /dev/fd reach the emulator's descriptors.
        let output = run(
            &canary,
            &[
                "--engine",
                engine,
                "--rootfs",
                root.to_str().unwrap(),
                "--no-default-binds",
                "--bind",
                "/dev:/dev",
                "--bind",
                &format!("{}:/work", work.display()),
                "/usr/bin/probe",
                "/work",
            ],
        );
        check(&tag, &work, &canary, &output);
    }
}
