//! Bounded differential guests for the LTP-subset follow-up: msync, symlinkat/readlinkat,
//! epoll's bad-epfd errno and dup/close/exec descriptor cleanup.
//!
//! Each guest is compiled once for aarch64, run under qemu-aarch64 as the reference and under
//! rox's T0 runner, and the two stdout streams plus exit statuses must match. The guest prints
//! only values that are identical on both implementations (errno numbers and booleans), never
//! pids or paths.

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

fn toolchain() -> bool {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping follow-up guest: guest sysroot {SYSROOT} is missing");
        return false;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping follow-up guest: {CROSS_CC} is missing");
        return false;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping follow-up guest: qemu-aarch64 is missing");
        return false;
    }
    true
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-ltp-followup-{label}-{}", std::process::id()));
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
        .args(["-static", "-O2", "-Wall", "-Wno-unused-result"])
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "cross compiler failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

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

fn rox(image: &Path, budget: u64) -> (Vec<u8>, i32) {
    let out_path = image.with_extension("rox.out");
    let file = std::fs::File::create(&out_path).unwrap();
    let mut options = RunOptions {
        step_budget: budget,
        sysroot: Some(PathBuf::from(SYSROOT)),
        ..RunOptions::default()
    };
    options.fds.redirect_file(1, file);
    let path = image.to_string_lossy().into_owned();
    let argv = vec![path.clone()];
    let status = run_static_with(&path, &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

const FOLLOWUP_GUEST: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int errno_of(long rc) { return rc == -1 ? errno : 0; }

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc > 2 && strcmp(argv[1], "child") == 0) {
        int fd = atoi(argv[2]);
        errno = 0;
        int flags = fcntl(fd, F_GETFD);
        printf("exec_child_closed=%d\n", flags == -1 && errno == EBADF);
        return 0;
    }

    char dir[96];
    snprintf(dir, sizeof dir, "/tmp/rox-ltp-followup-%d", (int)getpid());
    if (mkdir(dir, 0755) != 0) return 2;
    if (chdir(dir) != 0) return 2;

    int fd = open("file", O_RDWR | O_CREAT | O_TRUNC, 0644);
    static char zeros[8192];
    if (fd < 0 || write(fd, zeros, sizeof zeros) != (ssize_t)sizeof zeros) return 2;

    char *map = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) return 2;
    memcpy(map, "HELLO", 5);
    memcpy(map + 100, "world", 5);
    map[8192 - 1] = 'Q';
    printf("msync_sync=%d\n", errno_of(msync(map, 4096, MS_SYNC)));
    char head[8] = {0};
    if (pread(fd, head, 5, 0) != 5) return 2;
    printf("file_head=%.5s\n", head);
    printf("msync_async=%d\n", errno_of(msync(map + 4096, 4096, MS_ASYNC)));
    char tail = 0;
    if (pread(fd, &tail, 1, 8191) != 1) return 2;
    printf("async_tail=%c\n", tail);

    memcpy(map + 300, "old!", 4);
    if (pwrite(fd, "SYNC", 4, 300) != 4) return 2;
    printf("msync_invalidate=%d\n", errno_of(msync(map, 8192, MS_INVALIDATE)));
    printf("invalidate_sees=%d\n", memcmp(map + 300, "SYNC", 4) == 0);
    printf("err_bits=%d err_unaligned=%d err_both=%d\n",
           errno_of(msync(map, 4096, 8)),
           errno_of(msync(map + 1, 4096, MS_SYNC)),
           errno_of(msync(map, 4096, MS_SYNC | MS_ASYNC)));

    if (munmap(map + 4096, 4096) != 0) return 2;
    printf("err_hole=%d\n", errno_of(msync(map + 4096, 4096, MS_SYNC)));

    char *locked = mmap(map, 4096, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_LOCKED | MAP_FIXED, fd, 0);
    printf("msync_locked=%d\n",
           locked == MAP_FAILED ? -1 : errno_of(msync(locked, 4096, MS_INVALIDATE)));

    printf("symlinkat=%d\n", errno_of(symlinkat("file", AT_FDCWD, "link")));
    char linkbuf[64] = {0};
    ssize_t n = readlinkat(AT_FDCWD, "link", linkbuf, sizeof linkbuf - 1);
    printf("readlinkat=%zd target=%s\n", n, linkbuf);
    struct stat st;
    printf("lstat_link=%d\n", lstat("link", &st) == 0 && S_ISLNK(st.st_mode));
    int lfd = open("link", O_PATH | O_NOFOLLOW);
    memset(linkbuf, 0, sizeof linkbuf);
    n = readlinkat(lfd, "", linkbuf, sizeof linkbuf - 1);
    printf("readlink_empty=%zd target=%s\n", n, linkbuf);
    close(lfd);
    int dfd = open(".", O_RDONLY | O_DIRECTORY);
    int made = symlinkat("file", dfd, "link2");
    memset(linkbuf, 0, sizeof linkbuf);
    n = readlinkat(dfd, "link2", linkbuf, sizeof linkbuf - 1);
    printf("symlink_dirfd=%d readlink_dirfd=%zd target=%s\n", made, n, linkbuf);
    close(dfd);
    printf("symlink_empty=%d\n", errno_of(symlinkat("", AT_FDCWD, "link3")));
    printf("readlink_file=%d\n", errno_of(readlinkat(AT_FDCWD, "file", linkbuf, sizeof linkbuf)));

    int p[2];
    if (pipe(p) != 0) return 2;
    int ep = epoll_create1(0);
    struct epoll_event ev;
    memset(&ev, 0, sizeof ev);
    ev.events = EPOLLIN;
    ev.data.fd = p[0];
    printf("epoll_bad=%d epoll_kind=%d epoll_wait_bad=%d epoll_pwait_bad=%d\n",
           errno_of(epoll_ctl(-1, EPOLL_CTL_ADD, p[0], &ev)),
           errno_of(epoll_ctl(p[0], EPOLL_CTL_ADD, p[0], &ev)),
           errno_of(epoll_wait(-1, &ev, 1, 0)),
           errno_of(epoll_pwait(-1, &ev, 1, 0, NULL)));
    printf("epoll_add=%d\n", errno_of(epoll_ctl(ep, EPOLL_CTL_ADD, p[0], &ev)));
    close(p[0]);
    printf("epoll_after_close=%d\n", errno_of(epoll_wait(ep, &ev, 1, 0)));
    close(ep);
    printf("epoll_closed=%d\n", errno_of(epoll_wait(ep, &ev, 1, 0)));

    int dup_fd = dup(0);
    printf("dup=%d close_bad=%d\n", dup_fd >= 0, errno_of(close(-1)));
    printf("dup2_high=%d\n", errno_of(dup2(0, 1048576)));
    int cf = open("file", O_RDONLY | O_CLOEXEC);
    dup2(cf, cf);
    printf("dup2_same_cloexec=%d\n", (fcntl(cf, F_GETFD) & FD_CLOEXEC) != 0);

    pid_t pid = fork();
    if (pid == 0) {
        char number[16];
        snprintf(number, sizeof number, "%d", cf);
        char *args[] = { argv[0], "child", number, NULL };
        execv(argv[0], args);
        _exit(9);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    printf("exec_child=%d\n", WIFEXITED(status) && WEXITSTATUS(status) == 0);

    munmap(locked, 4096);
    close(cf);
    close(dup_fd);
    close(p[1]);
    close(fd);
    unlink("link");
    unlink("link2");
    unlink("file");
    chdir("..");
    rmdir(dir);
    return 0;
}
"##;

#[test]
fn ltp_followup_syscalls_match_qemu() {
    if !toolchain() {
        return;
    }
    let dir = workdir("syscalls");
    let image = compile(&dir, "ltp_followup", FOLLOWUP_GUEST);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code) = rox(&image, 100_000_000);
    assert_eq!(
        got_out,
        want_out,
        "ltp_followup: stdout differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    assert_eq!(
        got_code,
        want_code,
        "ltp_followup: exit status differs\n  qemu: {}\n  rox:  {}",
        String::from_utf8_lossy(&want_out),
        String::from_utf8_lossy(&got_out)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
