/* Newer and administrative syscalls: rox must answer exactly like the host kernel. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <linux/futex.h>
#include <linux/keyctl.h>
#include <linux/landlock.h>
#include <linux/lsm.h>
#include <linux/mount.h>
#include <linux/sched/types.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/fanotify.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/timex.h>
#include <sys/xattr.h>
#include <sched.h>
struct rox_xattr_args { uint64_t value; uint32_t size, flags; };
#include <time.h>
#include <unistd.h>

#ifndef SYS_futex_wake
#define SYS_futex_wake 454
#define SYS_futex_wait 455
#define SYS_futex_requeue 456
#endif
#ifndef FUTEX2_SIZE_U32
#define FUTEX2_SIZE_U32 0x02
#endif
#ifndef FUTEX2_PRIVATE
#define FUTEX2_PRIVATE 128
#endif

#define RES(name, expr) do { errno = 0; long _r = (long)(expr); \
    printf("%s=%s\n", name, _r >= 0 ? "ok" : strerrorname_np(errno)); } while (0)

static uint32_t fw = 5, fw2 = 6;

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    char path[512];
    snprintf(path, sizeof path, "%s/rox-newer-%d", dir, getpid());
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    write(fd, "abcdefgh", 8);

    /* keys */
    long key = syscall(SYS_add_key, "user", "rox-test", "payload", 7, KEY_SPEC_PROCESS_KEYRING);
    printf("add_key=%s\n", key > 0 ? "ok" : strerrorname_np(errno));
    if (key > 0) {
        char buf[32] = {0};
        long n = syscall(SYS_keyctl, KEYCTL_READ, key, buf, sizeof buf);
        printf("keyctl_read=%ld %s\n", n, buf);
        char desc[128] = {0};
        n = syscall(SYS_keyctl, KEYCTL_DESCRIBE, key, desc, sizeof desc);
        printf("describe=%d %s\n", n > 0, strstr(desc, "rox-test") ? "named" : "?");
        long found = syscall(SYS_request_key, "user", "rox-test", NULL, KEY_SPEC_PROCESS_KEYRING);
        printf("request_key=%d\n", found == key);
        long s = syscall(SYS_keyctl, KEYCTL_SEARCH, KEY_SPEC_PROCESS_KEYRING, "user", "rox-test", 0);
        printf("search=%d\n", s == key);
        RES("revoke", syscall(SYS_keyctl, KEYCTL_REVOKE, key));
        RES("read_revoked", syscall(SYS_keyctl, KEYCTL_READ, key, buf, sizeof buf));
    }
    RES("request_missing", syscall(SYS_request_key, "user", "rox-missing", NULL, 0));

    /* fanotify */
    int fan = fanotify_init(FAN_CLASS_NOTIF | FAN_REPORT_FID, O_RDONLY);
    printf("fanotify_init=%s\n", fan >= 0 ? "ok" : strerrorname_np(errno));
    if (fan >= 0) {
        RES("fanotify_mark", fanotify_mark(fan, FAN_MARK_ADD, FAN_CLOSE_WRITE, AT_FDCWD, dir));
        close(fan);
    }

    /* file handles */
    struct file_handle *fh = malloc(sizeof *fh + 128);
    fh->handle_bytes = 0;
    int mount_id;
    RES("handle_small", name_to_handle_at(AT_FDCWD, path, fh, &mount_id, 0));
    printf("handle_size=%d\n", fh->handle_bytes > 0);
    fh->handle_bytes = 128;
    RES("handle", name_to_handle_at(AT_FDCWD, path, fh, &mount_id, 0));
    RES("open_by_handle", open_by_handle_at(AT_FDCWD, fh, O_RDONLY));

    /* clock adjustment */
    struct timex tx = {0};
    RES("adjtimex_query", adjtimex(&tx));
    tx.modes = ADJ_OFFSET;
    RES("adjtimex_set", adjtimex(&tx));
    memset(&tx, 0, sizeof tx);
    RES("clock_adjtime_query", clock_adjtime(CLOCK_REALTIME, &tx));
    tx.modes = ADJ_FREQUENCY;
    RES("clock_adjtime_set", clock_adjtime(CLOCK_REALTIME, &tx));

    /* sched_attr */
    struct sched_attr sa;
    memset(&sa, 0xff, sizeof sa);
    RES("sched_getattr", syscall(SYS_sched_getattr, 0, &sa, sizeof sa, 0));
    printf("attr size=%u policy=%u nice=%d\n", sa.size, sa.sched_policy, sa.sched_nice);
    RES("sched_setattr", syscall(SYS_sched_setattr, 0, &sa, 0));
    sa.sched_policy = SCHED_FIFO;
    sa.sched_priority = 10;
    RES("sched_setattr_fifo", syscall(SYS_sched_setattr, 0, &sa, 0));
    sa.size = 8;
    RES("sched_setattr_small", syscall(SYS_sched_setattr, 0, &sa, 0));
    printf("e2big_size=%u\n", sa.size);

    /* io_pgetevents */
    aio_context_t ctx = 0;
    RES("io_setup", syscall(SYS_io_setup, 4, &ctx));
    struct io_event ev[2];
    struct timespec zero = {0, 0};
    sigset_t mask;
    sigemptyset(&mask);
    struct { const sigset_t *set; size_t size; } usig = {&mask, 8};
    long got = syscall(SYS_io_pgetevents, ctx, 0, 2, ev, &zero, &usig);
    printf("io_pgetevents=%ld\n", got);
    syscall(SYS_io_destroy, ctx);

    /* mount API */
    int tree = syscall(SYS_open_tree, AT_FDCWD, dir, OPEN_TREE_CLOEXEC);
    printf("open_tree=%s\n", tree >= 0 ? "ok" : strerrorname_np(errno));
    if (tree >= 0) {
        printf("tree_cloexec=%d\n", (fcntl(tree, F_GETFD) & FD_CLOEXEC) != 0);
        close(tree);
    }
    RES("open_tree_clone", syscall(SYS_open_tree, AT_FDCWD, dir, OPEN_TREE_CLONE));
    RES("fsopen", syscall(SYS_fsopen, "tmpfs", 0));
    RES("fspick", syscall(SYS_fspick, AT_FDCWD, "/", 0));
    RES("move_mount", syscall(SYS_move_mount, AT_FDCWD, dir, AT_FDCWD, dir, 0));
    struct mount_attr ma = {.attr_set = MOUNT_ATTR_RDONLY};
    RES("mount_setattr", syscall(SYS_mount_setattr, AT_FDCWD, dir, 0, &ma, sizeof ma));
    RES("open_tree_attr", syscall(467, AT_FDCWD, dir, OPEN_TREE_CLONE, &ma, sizeof ma));
    RES("mount", syscall(SYS_mount, "none", dir, "tmpfs", 0, "size=1m"));
    RES("umount2", syscall(SYS_umount2, dir, 0));

    /* cachestat */
    struct { uint64_t off, len; } range = {0, 0};
    uint64_t cs[5];
    RES("cachestat", syscall(451, fd, &range, cs, 0));
    printf("cached=%d\n", cs[0] >= 1);

    /* futex2 */
    RES("futex_wake", syscall(SYS_futex_wake, &fw, ~0u, 1, FUTEX2_SIZE_U32 | FUTEX2_PRIVATE));
    RES("futex_wake_badsize", syscall(SYS_futex_wake, &fw, ~0u, 1, 3));
    RES("futex_wait_mismatch", syscall(SYS_futex_wait, &fw, 4, ~0u, FUTEX2_SIZE_U32 | FUTEX2_PRIVATE, NULL, CLOCK_MONOTONIC));
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    now.tv_nsec += 2000000;
    if (now.tv_nsec >= 1000000000) { now.tv_sec++; now.tv_nsec -= 1000000000; }
    RES("futex_wait_timeout", syscall(SYS_futex_wait, &fw, 5, ~0u, FUTEX2_SIZE_U32 | FUTEX2_PRIVATE, &now, CLOCK_MONOTONIC));
    struct futex_waitv req[2] = {
        {.val = 5, .uaddr = (uintptr_t)&fw, .flags = FUTEX2_SIZE_U32 | FUTEX2_PRIVATE},
        {.val = 0, .uaddr = (uintptr_t)&fw2, .flags = FUTEX2_SIZE_U32 | FUTEX2_PRIVATE},
    };
    RES("futex_requeue", syscall(SYS_futex_requeue, req, 0, 1, 1));
    req[0].val = 9;
    RES("futex_requeue_mismatch", syscall(SYS_futex_requeue, req, 0, 1, 1));

    /* statmount / listmount */
    struct mnt_id_req mreq = {.size = MNT_ID_REQ_SIZE_VER0, .mnt_id = LSMT_ROOT};
    uint64_t ids[64];
    long nm = syscall(458, &mreq, ids, 64, 0);
    printf("listmount=%s\n", nm > 0 ? "ok" : strerrorname_np(errno));
    if (nm > 0) {
        char buf[4096];
        struct mnt_id_req sreq = {.size = MNT_ID_REQ_SIZE_VER0, .mnt_id = ids[0], .param = STATMOUNT_MNT_BASIC | STATMOUNT_FS_TYPE};
        long r = syscall(457, &sreq, buf, sizeof buf, 0);
        struct statmount *sm = (struct statmount *)buf;
        printf("statmount=%s fstype=%d\n", r == 0 ? "ok" : strerrorname_np(errno), r == 0 && sm->str[sm->fs_type] != 0);
    }

    /* LSM */
    uint64_t lsms[16];
    uint32_t lsize = sizeof lsms;
    long nl = syscall(461, lsms, &lsize, 0);
    printf("lsm_list_modules=%s size_ok=%d\n", nl >= 0 ? "ok" : strerrorname_np(errno), nl < 0 || lsize == nl * 8);
    char lbuf[512];
    uint32_t lsz = sizeof lbuf;
    long ga = syscall(459, LSM_ATTR_CURRENT, lbuf, &lsz, 0);
    printf("lsm_get_self_attr=%s\n", ga >= 0 ? "ok" : strerrorname_np(errno));

    /* xattrat */
    struct rox_xattr_args xa = {.value = (uintptr_t)"v1", .size = 2};
    RES("setxattrat", syscall(463, AT_FDCWD, path, 0, "user.rox", &xa, sizeof xa));
    char val[16] = {0};
    struct rox_xattr_args xg = {.value = (uintptr_t)val, .size = sizeof val};
    long gx = syscall(464, AT_FDCWD, path, 0, "user.rox", &xg, sizeof xg);
    printf("getxattrat=%ld %s\n", gx, gx > 0 ? val : "");
    char list[64];
    RES("listxattrat", syscall(465, AT_FDCWD, path, 0, list, sizeof list));
    RES("removexattrat", syscall(466, AT_FDCWD, path, 0, "user.rox"));
    RES("getxattr_gone", getxattr(path, "user.rox", val, sizeof val));

    /* file_getattr / listns */
    uint64_t fattr[4] = {0};
    RES("file_getattr", syscall(468, AT_FDCWD, path, fattr, 24, 0));
    struct { uint32_t size, spare; uint64_t ns_id; uint32_t ns_type, spare2; uint64_t user_ns_id; } nreq = {32, 0, 0, 0, 0, 0};
    uint64_t nsids[32];
    RES("listns", syscall(470, &nreq, nsids, 32, 0));

    /* landlock: version query only (restricting would sandbox the test). */
    long abi = syscall(SYS_landlock_create_ruleset, NULL, 0, LANDLOCK_CREATE_RULESET_VERSION);
    printf("landlock_abi=%d\n", abi > 0);
    struct landlock_ruleset_attr la = {.handled_access_fs = LANDLOCK_ACCESS_FS_READ_FILE};
    int rs = syscall(SYS_landlock_create_ruleset, &la, sizeof la, 0);
    printf("landlock_ruleset=%s\n", rs >= 0 ? "ok" : strerrorname_np(errno));
    if (rs >= 0) {
        struct landlock_path_beneath_attr pb = {.allowed_access = LANDLOCK_ACCESS_FS_READ_FILE, .parent_fd = open(dir, O_PATH)};
        RES("landlock_add_rule", syscall(SYS_landlock_add_rule, rs, LANDLOCK_RULE_PATH_BENEATH, &pb, 0));
    }

    /* memory policy and mlock2 */
    void *page = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ((char *)page)[0] = 1;
    RES("mbind", syscall(SYS_mbind, page, 8192, 0, NULL, 0, 0));
    void *pages[1] = {page};
    int status[1] = {-1};
    RES("move_pages", syscall(SYS_move_pages, 0, 1, pages, NULL, status, 0));
    printf("move_pages_status=%d\n", status[0]);
    RES("mlock2", syscall(SYS_mlock2, page, 4096, 1));
    RES("mlock2_bad", syscall(SYS_mlock2, page, 4096, 2));

    /* administrative calls an unprivileged caller is refused */
    RES("settimeofday", settimeofday(&(struct timeval){0, 0}, NULL));
    RES("acct", acct(path));
    RES("reboot", syscall(SYS_reboot, 0, 0, 0, NULL));
    RES("swapoff", syscall(SYS_swapoff, path));
    RES("init_module", syscall(SYS_init_module, NULL, 0, ""));

    close(fd);
    unlink(path);
    return 0;
}
