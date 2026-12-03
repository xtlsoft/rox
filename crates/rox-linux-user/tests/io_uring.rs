//! io_uring host-kernel contract and ring behaviour.
//!
//! qemu-user does not implement io_uring, so the differential reference is the host kernel
//! itself: one C guest is compiled natively for x86-64 and cross-compiled for aarch64, run
//! under rox's T0 runner, and the two stdout streams and exit statuses are compared. The guest
//! prints only booleans, counts and status words, so the output is deterministic under any
//! scheduling.
//!
//! The guest covers the setup geometry (SQ/CQ ring and SQE mappings and the header fields the
//! kernel publishes), enter submission and GETEVENTS, the return value when to_submit exceeds
//! the published tail, NOP, READ/WRITE with an explicit offset and with off == -1, FSYNC,
//! one-shot POLL_ADD, RWF_NOWAIT EAGAIN, the fast-poll path for a non-blocking descriptor, the
//! fixed-file table (including a registration that outlives close and a sparse slot), and the
//! argument errors (bad descriptor, unknown enter flag, unknown opcode, zero entries).
//!
//! The test is bounded: the guest's waits are all satisfied by an operation that was queued or
//! by a write the guest itself performs, so no run needs more than the fixed step budget. It
//! skips when the aarch64 toolchain or a host kernel with io_uring is unavailable.

use std::path::{Path, PathBuf};
use std::process::Command;

use rox_linux_user::{RunOptions, run_static_with};

const SYSROOT: &str = "/usr/aarch64-linux-gnu";
const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const HOST_CC: &str = "cc";
const STEP_BUDGET: u64 = 50_000_000;

const GUEST: &str = r###"// io_uring contract guest: one source for the aarch64 guest under rox and for the
// x86-64 host kernel reference. Only syscall numbers 425/426/427 and plain libc file
// operations are used, so both builds exercise the same logic.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef SYS_io_uring_setup
#define SYS_io_uring_setup 425
#define SYS_io_uring_enter 426
#define SYS_io_uring_register 427
#endif
#ifndef RWF_NOWAIT
#define RWF_NOWAIT 0x8
#endif

struct iou_ring {
    int fd;
    struct io_uring_params p;
    unsigned char *sq;
    unsigned char *cq;
    struct io_uring_sqe *sqes;
    unsigned sq_tail;
    unsigned cq_head;
};

static unsigned *sq_head(struct iou_ring *r) { return (unsigned *)(r->sq + r->p.sq_off.head); }
static unsigned *sq_tailp(struct iou_ring *r) { return (unsigned *)(r->sq + r->p.sq_off.tail); }
static unsigned *sq_mask(struct iou_ring *r) { return (unsigned *)(r->sq + r->p.sq_off.ring_mask); }
static unsigned *sq_entriesp(struct iou_ring *r) { return (unsigned *)(r->sq + r->p.sq_off.ring_entries); }
static unsigned *sq_array(struct iou_ring *r) { return (unsigned *)(r->sq + r->p.sq_off.array); }
static unsigned *cq_headp(struct iou_ring *r) { return (unsigned *)(r->cq + r->p.cq_off.head); }
static unsigned *cq_tailp(struct iou_ring *r) { return (unsigned *)(r->cq + r->p.cq_off.tail); }
static unsigned *cq_mask(struct iou_ring *r) { return (unsigned *)(r->cq + r->p.cq_off.ring_mask); }
static unsigned *cq_entriesp(struct iou_ring *r) { return (unsigned *)(r->cq + r->p.cq_off.ring_entries); }
static struct io_uring_cqe *cqes(struct iou_ring *r) { return (struct io_uring_cqe *)(r->cq + r->p.cq_off.cqes); }

static int ring_init(struct iou_ring *r, unsigned entries) {
    memset(r, 0, sizeof *r);
    r->fd = (int)syscall(SYS_io_uring_setup, entries, &r->p);
    if (r->fd < 0) {
        return -1;
    }
    size_t sq_sz = r->p.sq_off.array + r->p.sq_entries * sizeof(unsigned);
    size_t cq_sz = r->p.cq_off.cqes + r->p.cq_entries * sizeof(struct io_uring_cqe);
    size_t sqes_sz = r->p.sq_entries * sizeof(struct io_uring_sqe);
    r->sq = mmap(0, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQ_RING);
    if (r->sq == MAP_FAILED) return -2;
    r->cq = mmap(0, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_CQ_RING);
    if (r->cq == MAP_FAILED) return -2;
    r->sqes = mmap(0, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) return -2;
    return 0;
}

static struct io_uring_sqe *next_sqe(struct iou_ring *r) {
    unsigned idx = r->sq_tail & *sq_mask(r);
    struct io_uring_sqe *sqe = &r->sqes[idx];
    memset(sqe, 0, sizeof *sqe);
    sq_array(r)[idx] = idx;
    r->sq_tail++;
    *sq_tailp(r) = r->sq_tail;
    return sqe;
}

static int enter(struct iou_ring *r, unsigned submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(SYS_io_uring_enter, r->fd, submit, min_complete, flags, NULL, 0);
}

static int submit(struct iou_ring *r) {
    return enter(r, r->sq_tail - *sq_head(r), 0, 0);
}

static int peek(struct iou_ring *r, struct io_uring_cqe *out) {
    if (*cq_headp(r) == *cq_tailp(r)) return 0;
    *out = cqes(r)[*cq_headp(r) & *cq_mask(r)];
    *cq_headp(r) = *cq_headp(r) + 1;
    return 1;
}

/* Wait until at least one completion is queued, then return it. */
static int wait_one(struct iou_ring *r, struct io_uring_cqe *out) {
    if (peek(r, out)) return 1;
    for (int i = 0; i < 100; i++) {
        int ret = enter(r, 0, 1, IORING_ENTER_GETEVENTS);
        if (ret < 0) return -1;
        if (peek(r, out)) return 1;
    }
    return 0;
}

static int register_files(struct iou_ring *r, const int *fds, unsigned n) {
    return (int)syscall(SYS_io_uring_register, r->fd, IORING_REGISTER_FILES, fds, n);
}
static int unregister_files(struct iou_ring *r) {
    return (int)syscall(SYS_io_uring_register, r->fd, IORING_UNREGISTER_FILES, NULL, 0);
}

static void put(const char *key, int value) { printf("%s=%d\n", key, value); }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    struct iou_ring r;
    if (ring_init(&r, 8) != 0) {
        printf("setup=0\n");
        return 0;
    }
    put("setup", 1);
    put("entries", r.p.sq_entries == 8 && r.p.cq_entries == 16);
    put("maps", 1);
    put("masks", *sq_mask(&r) == 7 && *cq_mask(&r) == 15);
    put("ring_entries", *sq_entriesp(&r) == 8 && *cq_entriesp(&r) == 16);

    struct io_uring_cqe cqe;
    struct io_uring_sqe *sqe;

    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_NOP;
    sqe->user_data = 0x1111;
    put("nop_submit", submit(&r) == 1);
    put("nop_wait", wait_one(&r, &cqe) == 1);
    put("nop_res", cqe.res == 0);
    put("nop_flags", cqe.flags == 0);
    put("nop_data", cqe.user_data == 0x1111);

    /* NOP does not resolve its descriptor, like the kernel. */
    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_NOP;
    sqe->flags = IOSQE_FIXED_FILE;
    sqe->fd = 0;
    sqe->user_data = 0x1112;
    put("nop_fixed_submit", submit(&r) == 1);
    put("nop_fixed_wait", wait_one(&r, &cqe) == 1);
    put("nop_fixed_res", cqe.res == 0);

    /* More submissions than are published consume only the published ones. */
    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_NOP;
    sqe->user_data = 0x1113;
    put("oversubmit", enter(&r, 4, 0, 0) == 1);
    put("oversubmit_wait", wait_one(&r, &cqe) == 1);

    char path[64];
    snprintf(path, sizeof path, "/tmp/rox-iou-%d", (int)getpid());
    unlink(path);
    int file = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    put("file_open", file >= 0);
    if (file >= 0) {
        const char *hello = "hello-io_uring";
        put("file_seed", write(file, hello, strlen(hello)) == (ssize_t)strlen(hello));
        int fds[2] = {file, -1};
        put("register", register_files(&r, fds, 2) == 0);

        char buf[32];
        memset(buf, 0, sizeof buf);
        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_READ;
        sqe->fd = file;
        sqe->addr = (uint64_t)buf;
        sqe->len = 5;
        sqe->off = 0;
        sqe->user_data = 0x2222;
        put("read_submit", submit(&r) == 1);
        put("read_wait", wait_one(&r, &cqe) == 1);
        put("read_res", cqe.res == 5);
        put("read_data", memcmp(buf, "hello", 5) == 0);

        put("lseek", lseek(file, 0, SEEK_SET) == 0);
        memset(buf, 0, sizeof buf);
        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_READ;
        sqe->fd = file;
        sqe->addr = (uint64_t)buf;
        sqe->len = 5;
        sqe->off = (uint64_t)-1;
        sqe->user_data = 0x2223;
        put("read_cur_submit", submit(&r) == 1);
        put("read_cur_wait", wait_one(&r, &cqe) == 1);
        put("read_cur_res", cqe.res == 5);
        put("read_cur_data", memcmp(buf, "hello", 5) == 0);

        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_WRITE;
        sqe->fd = file;
        sqe->addr = (uint64_t)"WORLD";
        sqe->len = 5;
        sqe->off = 6;
        sqe->user_data = 0x2224;
        put("write_submit", submit(&r) == 1);
        put("write_wait", wait_one(&r, &cqe) == 1);
        put("write_res", cqe.res == 5);

        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_FSYNC;
        sqe->fd = file;
        sqe->user_data = 0x2225;
        put("fsync_submit", submit(&r) == 1);
        put("fsync_wait", wait_one(&r, &cqe) == 1);
        put("fsync_res", cqe.res == 0);

        memset(buf, 0, sizeof buf);
        put("file_back", pread(file, buf, sizeof buf, 0) == 14);
        put("file_content", memcmp(buf, "hello-WORLDing", 14) == 0);

        /* The registration keeps the file alive after the guest closes it. */
        close(file);
        file = -1;
        memset(buf, 0, sizeof buf);
        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_READ;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = 0;
        sqe->addr = (uint64_t)buf;
        sqe->len = 5;
        sqe->off = 0;
        sqe->user_data = 0x2226;
        put("fixed_submit", submit(&r) == 1);
        put("fixed_wait", wait_one(&r, &cqe) == 1);
        put("fixed_res", cqe.res == 5);
        put("fixed_data", memcmp(buf, "hello", 5) == 0);

        /* A sparse slot and an index past the table report EBADF in the CQE. */
        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_NOP;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = 1;
        sqe->user_data = 0x2227;
        put("fixed_hole_submit", submit(&r) == 1);
        put("fixed_hole_wait", wait_one(&r, &cqe) == 1);
        put("fixed_hole_res", cqe.res == 0);
        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_READ;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = 1;
        sqe->addr = (uint64_t)buf;
        sqe->len = 1;
        sqe->off = 0;
        sqe->user_data = 0x2228;
        put("fixed_hole_read_submit", submit(&r) == 1);
        put("fixed_hole_read_wait", wait_one(&r, &cqe) == 1);
        put("fixed_hole_read_res", cqe.res == -EBADF);
        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_READ;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = 9;
        sqe->addr = (uint64_t)buf;
        sqe->len = 1;
        sqe->off = 0;
        sqe->user_data = 0x2229;
        put("fixed_oob_submit", submit(&r) == 1);
        put("fixed_oob_wait", wait_one(&r, &cqe) == 1);
        put("fixed_oob_res", cqe.res == -EBADF);

        put("unregister", unregister_files(&r) == 0);
        sqe = next_sqe(&r);
        sqe->opcode = IORING_OP_READ;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = 0;
        sqe->addr = (uint64_t)buf;
        sqe->len = 1;
        sqe->off = 0;
        sqe->user_data = 0x2230;
        put("fixed_gone_submit", submit(&r) == 1);
        put("fixed_gone_wait", wait_one(&r, &cqe) == 1);
        put("fixed_gone_res", cqe.res == -EBADF);
        put("unregister_again", unregister_files(&r) == -1 && errno == ENXIO);
        unlink(path);
    }

    int nb[2];
    put("pipe_nb", pipe2(nb, O_NONBLOCK) == 0);
    char rbuf[8];
    memset(rbuf, 0, sizeof rbuf);
    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_READ;
    sqe->fd = nb[0];
    sqe->addr = (uint64_t)rbuf;
    sqe->len = 4;
    sqe->off = (uint64_t)-1;
    sqe->rw_flags = RWF_NOWAIT;
    sqe->user_data = 0x3333;
    put("nowait_submit", submit(&r) == 1);
    put("nowait_wait", wait_one(&r, &cqe) == 1);
    put("nowait_res", cqe.res == -EAGAIN);
    put("nowait_data", cqe.user_data == 0x3333);

    /* A non-blocking descriptor is still internally polled by the ring. */
    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_READ;
    sqe->fd = nb[0];
    sqe->addr = (uint64_t)rbuf;
    sqe->len = 4;
    sqe->off = (uint64_t)-1;
    sqe->user_data = 0x3334;
    put("polled_submit", submit(&r) == 1);
    put("polled_empty", enter(&r, 0, 0, IORING_ENTER_GETEVENTS) == 0 && peek(&r, &cqe) == 0);
    put("polled_write", write(nb[1], "abcd", 4) == 4);
    put("polled_wait", wait_one(&r, &cqe) == 1);
    put("polled_res", cqe.res == 4);
    put("polled_data", memcmp(rbuf, "abcd", 4) == 0);

    int bp[2];
    put("pipe_block", pipe(bp) == 0);
    memset(rbuf, 0, sizeof rbuf);
    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_READ;
    sqe->fd = bp[0];
    sqe->addr = (uint64_t)rbuf;
    sqe->len = 4;
    sqe->off = 0;
    sqe->user_data = 0x4444;
    put("block_submit", submit(&r) == 1);
    put("block_write", write(bp[1], "ping", 4) == 4);
    put("block_wait", wait_one(&r, &cqe) == 1);
    put("block_res", cqe.res == 4);
    put("block_data", memcmp(rbuf, "ping", 4) == 0);

    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_POLL_ADD;
    sqe->fd = bp[0];
    sqe->poll32_events = EPOLLIN;
    sqe->user_data = 0x5555;
    put("poll_submit", submit(&r) == 1);
    put("poll_empty", enter(&r, 0, 0, IORING_ENTER_GETEVENTS) == 0 && peek(&r, &cqe) == 0);
    put("poll_write", write(bp[1], "x", 1) == 1);
    put("poll_wait", wait_one(&r, &cqe) == 1);
    put("poll_in", (cqe.res & EPOLLIN) != 0);
    put("poll_data", cqe.user_data == 0x5555);

    sqe = next_sqe(&r);
    sqe->opcode = IORING_OP_POLL_ADD;
    sqe->fd = bp[1];
    sqe->poll32_events = EPOLLOUT;
    sqe->user_data = 0x5556;
    put("poll_out_submit", submit(&r) == 1);
    put("poll_out_wait", wait_one(&r, &cqe) == 1);
    put("poll_out", (cqe.res & EPOLLOUT) != 0);

    /* A malformed SQE is reported in the CQE, not by the enter call. */
    sqe = next_sqe(&r);
    sqe->opcode = 200;
    sqe->user_data = 0x6666;
    put("badop_submit", submit(&r) == 1);
    put("badop_wait", wait_one(&r, &cqe) == 1);
    put("badop_res", cqe.res == -EINVAL);

    /* Enter and register argument validation. */
    put("enter_zero_ok", enter(&r, 0, 0, 0) == 0);
    struct iou_ring bad;
    memset(&bad, 0, sizeof bad);
    bad.fd = 9999;
    put("enter_ebadf", enter(&bad, 0, 0, 0) == -1 && errno == EBADF);
    put("enter_badflag", enter(&r, 0, 0, 0x100) == -1 && errno == EINVAL);
    put("register_ebadf", (int)syscall(SYS_io_uring_register, 9999, IORING_REGISTER_FILES, nb, 2) == -1 && errno == EBADF);

    struct io_uring_params zero;
    memset(&zero, 0, sizeof zero);
    errno = 0;
    put("setup_zero", (int)syscall(SYS_io_uring_setup, 0, &zero) == -1 && errno == EINVAL);

    close(nb[0]);
    close(nb[1]);
    close(bp[0]);
    close(bp[1]);
    close(r.fd);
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
        eprintln!("skipping io_uring guest: guest sysroot {SYSROOT} is missing");
        return None;
    }
    if !have(CROSS_CC) {
        eprintln!("skipping io_uring guest: {CROSS_CC} is missing");
        return None;
    }
    if !have(HOST_CC) {
        eprintln!("skipping io_uring guest: no host C compiler for the kernel reference");
        return None;
    }
    Some(())
}

fn workdir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rox-iouring-{label}-{}", std::process::id()));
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
            "skipping io_uring guest: {compiler} failed for {name}: {}",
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
fn io_uring_contract_matches_the_host_kernel() {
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
        eprintln!("skipping io_uring guest: the host reference did not run");
        return;
    };
    if String::from_utf8_lossy(&host_out).starts_with("setup=0") {
        eprintln!("skipping io_uring guest: the host kernel refused io_uring_setup");
        return;
    }
    assert_eq!(
        String::from_utf8_lossy(&rox_out),
        String::from_utf8_lossy(&host_out),
        "io_uring: rox stdout differs from the host-kernel contract"
    );
    assert_eq!(
        rox_code, host_code,
        "io_uring: rox exit status differs from the host-kernel contract"
    );
    assert_eq!(rox_code, 0, "io_uring: the contract guest failed");
}
