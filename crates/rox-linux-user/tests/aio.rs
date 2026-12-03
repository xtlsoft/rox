//! Legacy POSIX AIO host-kernel contract.
//!
//! qemu-user reports `ENOSYS` for every `io_setup`/`io_submit`/`io_getevents` call (the aio
//! iocb carries guest pointers, which it cannot relocate), so the differential reference is the
//! host kernel itself: the same C guest is compiled natively for x86-64 and cross-compiled for
//! aarch64, run under the host kernel and under rox's T0 runner, and the two stdout streams and
//! exit statuses are compared. The guest prints only booleans, counts and status words, so the
//! output is deterministic under any scheduling.
//!
//! The guest covers the argument rules of all five calls (a zero, null, non-zero or oversized
//! `io_setup`; a stale context; negative counts; `min_nr` greater than `nr`; unreadable pointer
//! arrays), the per-iocb rejections (unknown opcode, bad descriptor, wrong access mode, negative
//! offset, a flush with fields set, a non-eventfd `aio_resfd`, an out-of-range priority), the
//! completion event's `data`/`obj`/`res`/`res2` fields, partial submission, EOF and zero-length
//! transfers, and `IOCB_FLAG_RESFD` notification through a real eventfd.
//!
//! The test is bounded: every wait either has its completion queued at submission time or uses a
//! short timeout, so no run needs more than the fixed step budget and the host reference sleeps
//! for at most the explicit 50 ms. It skips when the aarch64 toolchain or a host kernel with AIO
//! is unavailable.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const HOST_CC: &str = "cc";
const STEP_BUDGET: u64 = 50_000_000;

const GUEST: &str = r###"// Legacy-AIO contract guest: one source for the aarch64 guest under rox and for the
// x86-64 host-kernel reference. Raw syscalls only, so both builds exercise the same requests.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifndef SYS_io_setup
#define SYS_io_setup 206
#define SYS_io_destroy 207
#define SYS_io_submit 208
#define SYS_io_cancel 209
#define SYS_io_getevents 210
#endif

static long io_setup_(unsigned n, aio_context_t *c) { return syscall(SYS_io_setup, n, c); }
static long io_destroy_(aio_context_t c) { return syscall(SYS_io_destroy, c); }
static long io_submit_(aio_context_t c, long nr, struct iocb **p) { return syscall(SYS_io_submit, c, nr, p); }
static long io_cancel_(aio_context_t c, struct iocb *i, struct io_event *e) { return syscall(SYS_io_cancel, c, i, e); }
static long io_getevents_(aio_context_t c, long mn, long nr, struct io_event *e, struct timespec *t) {
    return syscall(SYS_io_getevents, c, mn, nr, e, t);
}

static void put(const char *key, int value) { printf("%s=%d\n", key, value); }

#define EXPECT_ERRNO(label, expr, expected) do { \
    errno = 0; \
    long _value = (long)(expr); \
    put(label, _value == -1 && errno == (expected)); \
} while (0)

#define EXPECT_OK(label, expr) do { \
    errno = 0; \
    long _value = (long)(expr); \
    put(label, _value >= 0); \
} while (0)

static void prep(struct iocb *cb, int opcode, int fd, void *buf, unsigned long nbytes, long long offset) {
    memset(cb, 0, sizeof *cb);
    cb->aio_lio_opcode = (unsigned short)opcode;
    cb->aio_fildes = fd;
    cb->aio_buf = (uint64_t)(uintptr_t)buf;
    cb->aio_nbytes = nbytes;
    cb->aio_offset = offset;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    aio_context_t ctx = 0;
    long r;

    /* io_setup / io_destroy argument rules. */
    EXPECT_ERRNO("setup_zero", io_setup_(0, &ctx), EINVAL);
    EXPECT_ERRNO("setup_null", io_setup_(1, NULL), EFAULT);
    ctx = 0x1234;
    EXPECT_ERRNO("setup_nonzero", io_setup_(1, &ctx), EINVAL);
    ctx = 0;
    errno = 0;
    put("setup_huge_refused", io_setup_(70000, &ctx) == -1);
    errno = 0;
    put("destroy_bad", io_destroy_(0) == -1 && errno == EINVAL);

    ctx = 0;
    errno = 0;
    r = io_setup_(8, &ctx);
    put("setup_ok", r == 0 && ctx != 0);

    EXPECT_ERRNO("getevents_bad", io_getevents_(0, 0, 1, NULL, NULL), EINVAL);
    EXPECT_ERRNO("submit_bad", io_submit_(0, 1, NULL), EINVAL);
    EXPECT_ERRNO("submit_neg", io_submit_(ctx, -1, NULL), EINVAL);
    EXPECT_OK("submit_zero", io_submit_(ctx, 0, NULL));

    struct io_event ev[8];
    struct timespec zero = {0, 0};
    struct timespec short_to = {0, 50000000};
    EXPECT_OK("getevents_nr0", io_getevents_(ctx, 0, 0, ev, NULL));
    EXPECT_ERRNO("getevents_mnr_gt_nr", io_getevents_(ctx, 2, 1, ev, &zero), EINVAL);
    EXPECT_ERRNO("getevents_mnr_neg", io_getevents_(ctx, -1, 1, ev, &zero), EINVAL);
    EXPECT_ERRNO("getevents_nr_neg", io_getevents_(ctx, 0, -1, ev, &zero), EINVAL);
    EXPECT_OK("getevents_empty", io_getevents_(ctx, 0, 1, ev, &zero));
    /* min_nr with a zero timeout does not wait and reports what is queued (nothing). */
    EXPECT_OK("getevents_wait_zero", io_getevents_(ctx, 1, 1, ev, &zero));
    /* A timeout that expires reports zero events, not an error. */
    errno = 0;
    put("getevents_timeout", io_getevents_(ctx, 1, 1, ev, &short_to) == 0);

    char path[64];
    snprintf(path, sizeof path, "/tmp/rox-aio-%d", (int)getpid());
    unlink(path);
    int f = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    put("file_open", f >= 0);
    if (f < 0) return 0;
    if (write(f, "hello-world", 11) != 11) return 0;
    char buf[64];
    memset(buf, 0, sizeof buf);
    struct iocb cb, cb2;
    struct iocb *pcb = &cb;
    struct iocb *pcb2 = &cb2;
    struct iocb *ios[2] = {&cb, &cb2};

    /* Per-iocb argument rejection happens at submit time, not through an event. */
    prep(&cb, 99, f, buf, 5, 0);
    EXPECT_ERRNO("submit_badop", io_submit_(ctx, 1, &pcb), EINVAL);
    prep(&cb, IOCB_CMD_PREAD, 9999, buf, 5, 0);
    EXPECT_ERRNO("submit_badfd", io_submit_(ctx, 1, &pcb), EBADF);
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, -1);
    EXPECT_ERRNO("submit_neg_off", io_submit_(ctx, 1, &pcb), EINVAL);
    prep(&cb, IOCB_CMD_FSYNC, f, buf, 0, 0);
    EXPECT_ERRNO("submit_fsync_buf", io_submit_(ctx, 1, &pcb), EINVAL);
    int ro = open(path, O_RDONLY);
    int wo = open(path, O_WRONLY);
    prep(&cb, IOCB_CMD_PWRITE, ro, (void *)"XY", 2, 0);
    EXPECT_ERRNO("submit_pwrite_ro", io_submit_(ctx, 1, &pcb), EBADF);
    prep(&cb, IOCB_CMD_PREAD, wo, buf, 2, 0);
    EXPECT_ERRNO("submit_pread_wo", io_submit_(ctx, 1, &pcb), EBADF);
    prep(&cb, IOCB_CMD_PREAD, f, buf, 1, 0);
    cb.aio_flags = IOCB_FLAG_IOPRIO;
    cb.aio_reqprio = 9;
    EXPECT_ERRNO("submit_ioprio_bad", io_submit_(ctx, 1, &pcb), EINVAL);
    EXPECT_ERRNO("submit_nullpp", io_submit_(ctx, 1, NULL), EFAULT);
    struct iocb *nullp = NULL;
    EXPECT_ERRNO("submit_nullicb", io_submit_(ctx, 1, &nullp), EFAULT);

    /* A read completes with the bytes moved, the caller's data and the iocb address. */
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, 0);
    cb.aio_data = 0x11;
    errno = 0;
    put("pread_submit", io_submit_(ctx, 1, &pcb) == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 1, ev, &short_to);
    put("pread_reap", r == 1);
    put("pread_res", ev[0].res == 5);
    put("pread_res2", ev[0].res2 == 0);
    put("pread_data", ev[0].data == 0x11);
    put("pread_obj", ev[0].obj == (uint64_t)(uintptr_t)&cb);
    put("pread_buf", memcmp(buf, "hello", 5) == 0);

    /* A write at an explicit offset, then a read back that sees it. */
    prep(&cb, IOCB_CMD_PWRITE, f, (void *)"WORLD", 5, 6);
    cb.aio_data = 0x22;
    errno = 0;
    put("pwrite_submit", io_submit_(ctx, 1, &pcb) == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 1, ev, &short_to);
    put("pwrite_reap", r == 1);
    put("pwrite_res", ev[0].res == 5);
    memset(buf, 0, sizeof buf);
    put("pwrite_file", pread(f, buf, sizeof buf, 0) == 11 && memcmp(buf, "hello-WORLD", 11) == 0);

    /* fsync and fdatasync complete with zero. */
    prep(&cb, IOCB_CMD_FSYNC, f, NULL, 0, 0);
    errno = 0;
    put("fsync_submit", io_submit_(ctx, 1, &pcb) == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 1, ev, &short_to);
    put("fsync_res", r == 1 && ev[0].res == 0);
    prep(&cb, IOCB_CMD_FDSYNC, f, NULL, 0, 0);
    errno = 0;
    put("fdsync_submit", io_submit_(ctx, 1, &pcb) == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 1, ev, &short_to);
    put("fdsync_res", r == 1 && ev[0].res == 0);

    /* EOF and a zero-length request both complete with zero. */
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, 1000);
    errno = 0;
    put("eof_submit", io_submit_(ctx, 1, &pcb) == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 1, ev, &short_to);
    put("eof_res", r == 1 && ev[0].res == 0);
    prep(&cb, IOCB_CMD_PREAD, f, buf, 0, 0);
    errno = 0;
    put("zero_len_submit", io_submit_(ctx, 1, &pcb) == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 1, ev, &short_to);
    put("zero_len_res", r == 1 && ev[0].res == 0);

    /* Partial submission: a good request followed by a bad one returns one, and only the good
       one produced an event. */
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, 0);
    cb.aio_data = 0x31;
    prep(&cb2, IOCB_CMD_PREAD, 9999, buf, 5, 0);
    cb2.aio_data = 0x32;
    errno = 0;
    r = io_submit_(ctx, 2, ios);
    put("mixed_submit", r == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 2, ev, &short_to);
    put("mixed_reap", r == 1);
    put("mixed_data", r == 1 && ev[0].data == 0x31);
    /* A first-request failure returns the error and queues nothing. */
    prep(&cb, IOCB_CMD_PREAD, 9999, buf, 5, 0);
    prep(&cb2, IOCB_CMD_PREAD, f, buf, 5, 0);
    errno = 0;
    r = io_submit_(ctx, 2, ios);
    put("mixed2_err", r == -1 && errno == EBADF);
    EXPECT_OK("mixed2_empty", io_getevents_(ctx, 0, 8, ev, &zero));

    /* An eventfd notified per completion, once and then for two requests. */
    int efd = eventfd(0, EFD_NONBLOCK);
    put("eventfd_open", efd >= 0);
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, 0);
    cb.aio_flags = IOCB_FLAG_RESFD;
    cb.aio_resfd = (unsigned)efd;
    cb.aio_data = 0x41;
    errno = 0;
    put("resfd_submit", io_submit_(ctx, 1, &pcb) == 1);
    errno = 0;
    r = io_getevents_(ctx, 1, 1, ev, &short_to);
    put("resfd_reap", r == 1);
    uint64_t counter = 0;
    errno = 0;
    put("resfd_read", read(efd, &counter, 8) == 8);
    put("resfd_counter", counter == 1);
    prep(&cb, IOCB_CMD_PREAD, f, buf, 1, 0);
    cb.aio_flags = IOCB_FLAG_RESFD;
    cb.aio_resfd = (unsigned)efd;
    prep(&cb2, IOCB_CMD_PREAD, f, buf, 1, 1);
    cb2.aio_flags = IOCB_FLAG_RESFD;
    cb2.aio_resfd = (unsigned)efd;
    errno = 0;
    put("resfd2_submit", io_submit_(ctx, 2, ios) == 2);
    errno = 0;
    r = io_getevents_(ctx, 2, 2, ev, &short_to);
    put("resfd2_reap", r == 2);
    counter = 0;
    errno = 0;
    put("resfd2_read", read(efd, &counter, 8) == 8);
    put("resfd2_counter", counter == 2);
    /* A descriptor that is not an eventfd is rejected at submit time. */
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, 0);
    cb.aio_flags = IOCB_FLAG_RESFD;
    cb.aio_resfd = (unsigned)f;
    EXPECT_ERRNO("resfd_bad", io_submit_(ctx, 1, &pcb), EINVAL);
    /* Unknown aio_flags bits are ignored, as the kernel ignores them. */
    prep(&cb, IOCB_CMD_PREAD, f, buf, 1, 0);
    cb.aio_flags = 0x80;
    errno = 0;
    put("flags_unknown_submit", io_submit_(ctx, 1, &pcb) == 1);
    EXPECT_OK("flags_unknown_reap", io_getevents_(ctx, 1, 1, ev, &short_to));

    /* io_cancel: the iocb copy happens before the context lookup, and no request is
       outstanding by the time a completed one is cancelled. */
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, 0);
    errno = 0;
    put("cancel_target_submit", io_submit_(ctx, 1, &pcb) == 1);
    EXPECT_OK("cancel_target_reap", io_getevents_(ctx, 1, 1, ev, &short_to));
    EXPECT_ERRNO("cancel_done", io_cancel_(ctx, &cb, ev), EINVAL);
    prep(&cb2, IOCB_CMD_PREAD, f, buf, 5, 0);
    EXPECT_ERRNO("cancel_unknown", io_cancel_(ctx, &cb2, ev), EINVAL);
    EXPECT_ERRNO("cancel_badctx", io_cancel_(0, &cb2, ev), EINVAL);
    EXPECT_ERRNO("cancel_null", io_cancel_(0, NULL, NULL), EFAULT);

    /* A queued event cannot be copied to a null array, and stays queued for the retry. */
    prep(&cb, IOCB_CMD_PREAD, f, buf, 5, 0);
    errno = 0;
    put("null_ev_submit", io_submit_(ctx, 1, &pcb) == 1);
    EXPECT_ERRNO("getevents_null_ev", io_getevents_(ctx, 1, 1, NULL, &short_to), EFAULT);
    errno = 0;
    put("null_ev_retry", io_getevents_(ctx, 1, 1, ev, &short_to) == 1);

    /* destroy releases the context; a second destroy is EINVAL. */
    EXPECT_OK("destroy", io_destroy_(ctx));
    EXPECT_ERRNO("destroy_again", io_destroy_(ctx), EINVAL);

    close(ro);
    close(wo);
    close(efd);
    close(f);
    unlink(path);
    return 0;
}
"###;

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn toolchain() -> Option<()> {
    if !Path::new(SYSROOT).is_dir() {
        eprintln!("skipping aio guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping aio guest: {CROSS_CC} is missing");
        return None;
    }
    if !have(HOST_CC) {
        eprintln!("skipping aio guest: no host C compiler for the kernel reference");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-aio-{label}-{}", std::process::id()));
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
            "skipping aio guest: {compiler} failed for {name}: {}",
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
fn legacy_aio_contract_matches_the_host_kernel() {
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
        eprintln!("skipping aio guest: the host reference did not run");
        return;
    };
    if String::from_utf8_lossy(&host_out).starts_with("setup_ok=0") {
        eprintln!("skipping aio guest: the host kernel refused io_setup");
        return;
    }
    let rox_text = String::from_utf8_lossy(&rox_out).into_owned();
    let host_text = String::from_utf8_lossy(&host_out).into_owned();
    assert_eq!(
        rox_text, host_text,
        "legacy AIO: rox stdout differs from the host-kernel contract"
    );
    assert_eq!(
        rox_code, host_code,
        "legacy AIO: rox exit status differs from the host-kernel contract"
    );
    assert_eq!(rox_code, 0, "legacy AIO: the contract guest failed");
}
