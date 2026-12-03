//! C guests for the file-to-file and pipe-splice syscall families.
//!
//! Each case compiles a small aarch64 C guest, runs it under qemu-aarch64 as the reference and
//! under rox's T0 runner, then compares stdout and the exit status. The guests print only
//! values that are logically identical on both implementations: addresses, pids and host paths
//! are deliberately kept out of the output.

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
        eprintln!("skipping file-io guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping file-io guest: {CROSS_CC} is missing");
        return None;
    }
    if !have("qemu-aarch64") {
        eprintln!("skipping file-io guest: qemu-aarch64 is missing");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-fileio-{label}-{}", std::process::id()));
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
        .args([
            "-O2",
            "-static",
            "-Wall",
            "-Wno-unused-variable",
            "-Wno-unused-function",
            "-Wno-unused-result",
        ])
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

fn rox(image: &Path, budget: u64) -> (Vec<u8>, i32) {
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
    let argv = vec![path.clone()];
    let status = run_static_with(&path, &argv, &[], options)
        .unwrap_or_else(|error| panic!("rox failed to run {}: {error}", image.display()));
    let bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    (bytes, status.code)
}

/// Compile a guest and compare rox's stdout/exit with qemu's.
fn compare(label: &str, source: &str) -> PathBuf {
    let Some(()) = toolchain() else {
        return PathBuf::new();
    };
    let dir = workdir(label);
    let image = compile(&dir, label, source);
    let (want_out, want_code) = qemu(&image);
    let (got_out, got_code) = rox(&image, 50_000_000);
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

const COPY_BACKEND: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    char dir[] = "/tmp/rox-fio-XXXXXX";
    if (mkdtemp(dir) == NULL) {
        printf("mkdtemp failed\n");
        return 2;
    }
    char p[3][160];
    int f[3];
    for (int i = 0; i < 3; i++) {
        snprintf(p[i], sizeof p[i], "%s/f%d", dir, i);
        f[i] = open(p[i], O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (f[i] < 0) {
            printf("open failed %d\n", i);
            return 2;
        }
    }
    char b[32];

    // copy_file_range: explicit offsets are read and written back.
    if (write(f[0], "abcdef", 6) != 6) return 2;
    off_t i1 = 1, i2 = 0;
    ssize_t n = copy_file_range(f[0], &i1, f[1], &i2, 3, 0);
    memset(b, 0, sizeof b);
    ssize_t r = pread(f[1], b, 3, 0);
    printf("cfr=%d i1=%d i2=%d data=%d\n", n == 3, i1 == 4, i2 == 3,
           r == 3 && memcmp(b, "bcd", 3) == 0);
    // A request past EOF is a short copy.
    i1 = 4;
    i2 = 0;
    n = copy_file_range(f[0], &i1, f[1], &i2, 100, 0);
    printf("cfr-eof=%d i1=%d i2=%d\n", n == 2, i1 == 6, i2 == 2);
    // Zero length does nothing, and invalid flags/fds are rejected.
    n = copy_file_range(f[0], NULL, f[1], NULL, 0, 0);
    printf("cfr-len0=%d\n", n == 0);
    errno = 0;
    n = copy_file_range(f[0], NULL, f[1], NULL, 1, 1);
    int e = errno;
    printf("cfr-flag=%d errno=%d\n", n < 0 && e == EINVAL, e);
    errno = 0;
    n = copy_file_range(-1, NULL, f[1], NULL, 1, 0);
    e = errno;
    printf("cfr-badfd=%d errno=%d\n", n < 0 && e == EBADF, e);
    // With NULL offsets the descriptors' own offsets move.
    if (lseek(f[0], 0, SEEK_SET) != 0 || lseek(f[1], 0, SEEK_SET) != 0) return 2;
    n = copy_file_range(f[0], NULL, f[1], NULL, 2, 0);
    printf("cfr-fd=%d in=%d out=%d\n", n == 2, lseek(f[0], 0, SEEK_CUR) == 2,
           lseek(f[1], 0, SEEK_CUR) == 2);

    // fallocate modes: keep-size growth, hole punching, zero range and validation.
    int fa = f[2];
    if (write(fa, "0123456789", 10) != 10) return 2;
    struct stat st;
    n = fallocate(fa, FALLOC_FL_KEEP_SIZE, 0, 100);
    (void)fstat(fa, &st);
    printf("fa-keep=%d size=%d\n", n == 0, st.st_size == 10);
    n = fallocate(fa, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 2, 4);
    memset(b, 0x5a, sizeof b);
    (void)pread(fa, b, 10, 0);
    (void)fstat(fa, &st);
    printf("fa-punch=%d holes=%d edge=%d keep=%d\n", n == 0, b[2] == 0 && b[5] == 0,
           b[1] == '1' && b[6] == '6', st.st_size == 10);
    n = fallocate(fa, 0, 0, 4096);
    (void)fstat(fa, &st);
    printf("fa-grow=%d size=%d\n", n == 0, st.st_size == 4096);
    n = fallocate(fa, FALLOC_FL_ZERO_RANGE, 0, 4);
    memset(b, 0x5a, sizeof b);
    (void)pread(fa, b, 4, 0);
    printf("fa-zero=%d zero=%d\n", n == 0, b[0] == 0 && b[3] == 0);
    errno = 0;
    n = fallocate(fa, 0, 0, 0);
    e = errno;
    printf("fa-len0=%d errno=%d\n", n < 0 && e == EINVAL, e);
    errno = 0;
    n = fallocate(fa, 0, -1, 4);
    e = errno;
    printf("fa-offneg=%d errno=%d\n", n < 0 && e == EINVAL, e);
    errno = 0;
    n = fallocate(fa, 0, 0, -4);
    e = errno;
    printf("fa-lenneg=%d errno=%d\n", n < 0 && e == EINVAL, e);
    errno = 0;
    n = fallocate(fa, 0x80, 0, 4096);
    e = errno;
    printf("fa-mode=%d errno=%d\n", n < 0 && e == EOPNOTSUPP, e);
    errno = 0;
    n = fallocate(fa, FALLOC_FL_COLLAPSE_RANGE, 0, 2);
    e = errno;
    printf("fa-collapse=%d errno=%d\n", n < 0 && e == EINVAL, e);
    errno = 0;
    n = fallocate(fa, FALLOC_FL_INSERT_RANGE, 0, 2);
    e = errno;
    printf("fa-insert=%d errno=%d\n", n < 0 && e == EINVAL, e);
    // The descriptor is resolved before the range is validated.
    errno = 0;
    n = fallocate(-1, 0, 0, 0);
    e = errno;
    printf("fa-badfd=%d errno=%d\n", n < 0 && e == EBADF, e);
    errno = 0;
    n = ftruncate(-1, -1);
    e = errno;
    printf("ftruncate-badfd=%d errno=%d\n", n < 0 && e == EBADF, e);
    errno = 0;
    n = ftruncate(fa, -1);
    e = errno;
    printf("ftruncate-neg=%d errno=%d\n", n < 0 && e == EINVAL, e);

    // fadvise64 and readahead.
    printf("adv-seq=%d\n", posix_fadvise(fa, 0, 0, POSIX_FADV_SEQUENTIAL) == 0);
    printf("adv-will=%d\n", posix_fadvise(fa, 0, 0, POSIX_FADV_WILLNEED) == 0);
    printf("adv-bad=%d\n", posix_fadvise(fa, 0, 0, 99) == EINVAL);
    printf("adv-badfd=%d\n", posix_fadvise(-1, 0, 0, POSIX_FADV_NORMAL) == EBADF);
    printf("adv-negoff=%d\n", posix_fadvise(fa, -1, 0, POSIX_FADV_NORMAL) == 0);
    printf("ra=%d\n", readahead(fa, 0, 4096) == 0);
    printf("ra-len0=%d\n", readahead(fa, 0, 0) == 0);
    errno = 0;
    n = readahead(-1, 0, 10);
    e = errno;
    printf("ra-badfd=%d errno=%d\n", n < 0 && e == EBADF, e);
    return 0;
}
"##;

const SPLICE_PIPE: &str = r##"#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sendfile.h>
#include <sys/uio.h>
#include <unistd.h>

int main(void) {
    setbuf(stdout, NULL);
    char dir[] = "/tmp/rox-fio-XXXXXX";
    if (mkdtemp(dir) == NULL) {
        printf("mkdtemp failed\n");
        return 2;
    }
    char in_path[160], out_path[160];
    snprintf(in_path, sizeof in_path, "%s/in", dir);
    snprintf(out_path, sizeof out_path, "%s/out", dir);
    int in = open(in_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    int out = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (in < 0 || out < 0) {
        printf("open failed\n");
        return 2;
    }
    if (write(in, "abcdefghij", 10) != 10) return 2;
    char b[64];
    ssize_t n, r;
    int e;

    // sendfile with an explicit offset and with the descriptor's own offset.
    off_t off = 2;
    n = sendfile(out, in, &off, 3);
    struct stat st;
    (void)fstat(out, &st);
    printf("sf=%d off=%d size=%d\n", n == 3, off == 5, st.st_size == 3);
    (void)lseek(in, 0, SEEK_SET);
    n = sendfile(out, in, NULL, 4);
    printf("sf-fd=%d inpos=%d outend=%d\n", n == 4, lseek(in, 0, SEEK_CUR) == 4,
           lseek(out, 0, SEEK_END) == 7);
    n = sendfile(out, in, NULL, 0);
    printf("sf-len0=%d\n", n == 0);
    errno = 0;
    n = sendfile(-1, in, NULL, 1);
    e = errno;
    printf("sf-badout=%d errno=%d\n", n < 0 && e == EBADF, e);
    errno = 0;
    n = sendfile(out, -1, NULL, 1);
    e = errno;
    printf("sf-badin=%d errno=%d\n", n < 0 && e == EBADF, e);

    int pp[2], tp[2];
    if (pipe2(pp, O_NONBLOCK) != 0 || pipe2(tp, O_NONBLOCK) != 0) return 2;

    // sendfile into a pipe: the output only has to support splice_write.
    (void)lseek(in, 0, SEEK_SET);
    n = sendfile(pp[1], in, NULL, 5);
    memset(b, 0, sizeof b);
    r = read(pp[0], b, sizeof b);
    printf("sf-pipe=%d data=%d\n", n == 5 && r == 5, memcmp(b, "abcde", 5) == 0);

    // splice file -> pipe, then pipe -> file with an explicit output offset.
    (void)lseek(in, 0, SEEK_SET);
    n = splice(in, NULL, pp[1], NULL, 6, 0);
    memset(b, 0, sizeof b);
    r = read(pp[0], b, sizeof b);
    printf("sp-fp=%d data=%d\n", n == 6 && r == 6, memcmp(b, "abcdef", 6) == 0);
    if (write(pp[1], "XY", 2) != 2) return 2;
    off_t oout = 0;
    n = splice(pp[0], NULL, out, &oout, 10, 0);
    memset(b, 0, sizeof b);
    (void)pread(out, b, 2, 0);
    printf("sp-pf=%d oout=%d data=%d\n", n == 2 && oout == 2, oout == 2,
           memcmp(b, "XY", 2) == 0);

    // Empty pipe on a non-blocking call is EAGAIN; an offset on a pipe is ESPIPE.
    errno = 0;
    n = splice(pp[0], NULL, out, NULL, 10, SPLICE_F_NONBLOCK);
    e = errno;
    printf("sp-empty=%d errno=%d\n", n < 0 && e == EAGAIN, e);
    off_t po = 0;
    errno = 0;
    n = splice(pp[0], &po, out, NULL, 1, 0);
    e = errno;
    printf("sp-pipeoff=%d errno=%d\n", n < 0 && e == ESPIPE, e);
    errno = 0;
    n = splice(pp[0], NULL, out, NULL, 1, 0x100);
    e = errno;
    printf("sp-badflag=%d errno=%d\n", n < 0 && e == EINVAL, e);
    errno = 0;
    n = splice(in, NULL, out, NULL, 1, 0);
    e = errno;
    printf("sp-filefile=%d errno=%d\n", n < 0 && e == EINVAL, e);

    // splice between two pipes moves the bytes out of the source.
    if (write(pp[1], "12345", 5) != 5) return 2;
    n = splice(pp[0], NULL, tp[1], NULL, 100, 0);
    memset(b, 0, sizeof b);
    r = read(tp[0], b, sizeof b);
    printf("sp-pp=%d data=%d\n", n == 5 && r == 5, memcmp(b, "12345", 5) == 0);

    // tee duplicates without consuming the source.
    if (write(pp[1], "12345", 5) != 5) return 2;
    n = tee(pp[0], tp[1], 100, 0);
    memset(b, 0, sizeof b);
    r = read(tp[0], b, sizeof b);
    ssize_t r2 = read(pp[0], b + 16, 5);
    printf("tee=%d dst=%d src=%d\n", n == 5, r == 5 && memcmp(b, "12345", 5) == 0,
           r2 == 5 && memcmp(b + 16, "12345", 5) == 0);
    errno = 0;
    n = tee(pp[0], tp[1], 1, 0);
    e = errno;
    printf("tee-empty=%d errno=%d\n", n < 0 && e == EAGAIN, e);
    errno = 0;
    n = tee(out, tp[1], 1, 0);
    e = errno;
    printf("tee-nonpipe=%d errno=%d\n", n < 0 && e == EINVAL, e);

    // vmsplice writes iovecs into a pipe.
    struct iovec iov[2];
    iov[0].iov_base = (void *)"hello ";
    iov[0].iov_len = 6;
    iov[1].iov_base = (void *)"world";
    iov[1].iov_len = 5;
    n = vmsplice(pp[1], iov, 2, SPLICE_F_GIFT);
    memset(b, 0, sizeof b);
    r = read(pp[0], b, sizeof b);
    printf("vms=%d data=%d\n", n == 11 && r == 11, memcmp(b, "hello world", 11) == 0);
    errno = 0;
    n = vmsplice(out, iov, 1, 0);
    e = errno;
    printf("vms-nonpipe=%d errno=%d\n", n < 0 && e == EBADF, e);
    errno = 0;
    n = vmsplice(pp[1], iov, 1, 0x100);
    e = errno;
    printf("vms-badflag=%d errno=%d\n", n < 0 && e == EINVAL, e);
    n = vmsplice(pp[1], iov, 0, 0);
    printf("vms-zero=%d\n", n == 0);

    // O_TMPFILE plus linkat through /proc/self/fd gives the unnamed file a name.
    int tf = open(dir, O_TMPFILE | O_RDWR, 0600);
    printf("tmpfile=%d\n", tf >= 0);
    if (tf >= 0) {
        if (write(tf, "tmp", 3) != 3) return 2;
        char link[200], dst[220], dup[220];
        snprintf(link, sizeof link, "/proc/self/fd/%d", tf);
        snprintf(dst, sizeof dst, "%s/linked", dir);
        snprintf(dup, sizeof dup, "%s/dup", dir);
        errno = 0;
        int lr = linkat(AT_FDCWD, link, AT_FDCWD, dst, AT_SYMLINK_FOLLOW);
        e = errno;
        printf("linkat=%d errno=%d\n", lr == 0, e);
        int lf = open(dst, O_RDONLY);
        memset(b, 0, sizeof b);
        r = lf < 0 ? -1 : read(lf, b, 3);
        printf("link-read=%d\n", r == 3 && memcmp(b, "tmp", 3) == 0);
        errno = 0;
        lr = linkat(AT_FDCWD, link, AT_FDCWD, dst, AT_SYMLINK_FOLLOW);
        e = errno;
        printf("link-exist=%d errno=%d\n", lr < 0 && e == EEXIST, e);
        errno = 0;
        lr = linkat(AT_FDCWD, "/nonexistent-rox-file", AT_FDCWD, dup, 0);
        e = errno;
        printf("link-missing=%d errno=%d\n", lr < 0 && e == ENOENT, e);
        (void)close(lf);
    }
    return 0;
}
"##;

#[test]
fn copy_file_range_sendfile_fallocate_and_fadvise_match_qemu() {
    compare("copy-file-range", COPY_BACKEND);
}

#[test]
fn splice_tee_vmsplice_and_tmpfile_linkat_match_qemu() {
    compare("splice-pipe", SPLICE_PIPE);
}
