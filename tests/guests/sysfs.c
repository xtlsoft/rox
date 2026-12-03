// Freestanding C fixture: the /sys device classes, the mount files and statfs must have the
// same shape under qemu-aarch64 and rox. The values are structural (a class directory exists,
// the loopback entry is a symlink into devices/virtual, /proc/self/mountinfo has the kernel's
// "-" separator, each pseudo-filesystem reports its own magic), so they hold on the host's
// sysfs that qemu forwards and on rox's emulated tree alike. Exact device values differ by
// machine and are checked by the Rust guest tests, not by this differential sweep.
typedef unsigned long u64;
typedef long i64;
typedef unsigned int u32;

static i64 sys_call4(i64 nr, i64 a, i64 b, i64 c, i64 d) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    register i64 x3 __asm__("x3") = d;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3) : "memory");
    return x0;
}

static i64 sys_call3(i64 nr, i64 a, i64 b, i64 c) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

static void sys_exit(i64 code) {
    register i64 x8 __asm__("x8") = 93;
    register i64 x0 __asm__("x0") = code;
    __asm__ volatile("svc #0" : : "r"(x8), "r"(x0) : "memory");
    __builtin_unreachable();
}

static u64 guest_strlen(const char *s) {
    u64 n = 0;
    while (s[n]) n++;
    return n;
}

static void guest_puts(const char *s) {
    sys_call3(64, 1, (i64)s, (i64)guest_strlen(s));
}

static void put_u64(u64 v) {
    char buf[32];
    int i = 31;
    buf[i] = 0;
    if (v == 0) buf[--i] = '0';
    while (v) {
        buf[--i] = (char)('0' + (v % 10));
        v /= 10;
    }
    guest_puts(&buf[i]);
}

static int starts_with(const char *s, const char *prefix) {
    while (*prefix) {
        if (*s++ != *prefix++) return 0;
    }
    return 1;
}

static int contains(const char *hay, u64 len, const char *needle) {
    u64 n = guest_strlen(needle);
    for (u64 i = 0; i + n <= len; i++) {
        if (starts_with(hay + i, needle)) return 1;
    }
    return 0;
}

#define AT_FDCWD (-100)
#define AT_SYMLINK_NOFOLLOW 0x100
#define O_RDONLY 0
#define O_DIRECTORY 040000

#define NR_STATFS 43
#define NR_FSTATFS 44
#define NR_OPENAT 56
#define NR_CLOSE 57
#define NR_GETDENTS64 61
#define NR_READ 63
#define NR_READLINKAT 78
#define NR_NEWFSTATAT 79

static char scratch[4096];
static char statbuf[256];
static char statfsbuf[160];

static long open_path(const char *path, i64 flags) {
    return sys_call4(NR_OPENAT, AT_FDCWD, (i64)path, flags, 0);
}

static int readable_dir(const char *path) {
    i64 fd = open_path(path, O_DIRECTORY | O_RDONLY);
    if (fd < 0) return 0;
    sys_call3(NR_CLOSE, fd, 0, 0);
    return 1;
}

static int readable_file(const char *path) {
    i64 fd = open_path(path, O_RDONLY);
    if (fd < 0) return 0;
    i64 n = sys_call3(NR_READ, fd, (i64)scratch, 512);
    sys_call3(NR_CLOSE, fd, 0, 0);
    return n > 0;
}

static int dir_has(const char *path, const char *name) {
    i64 fd = open_path(path, O_DIRECTORY | O_RDONLY);
    if (fd < 0) return 0;
    i64 n = sys_call3(NR_GETDENTS64, fd, (i64)scratch, sizeof scratch);
    sys_call3(NR_CLOSE, fd, 0, 0);
    if (n <= 0) return 0;
    i64 at = 0;
    while (at < n) {
        u32 reclen = *(u32 *)(scratch + at + 16) & 0xffff;
        if (reclen < 19 || at + reclen > n) break;
        if (starts_with(scratch + at + 19, name)) return 1;
        at += reclen;
    }
    return 0;
}

static long statfs_magic(const char *path) {
    if (sys_call3(NR_STATFS, (i64)path, (i64)statfsbuf, 0) < 0) return -1;
    return *(long *)statfsbuf;
}

static long fstatfs_magic(void) {
    i64 fd = open_path("/sys/class/net/lo/address", O_RDONLY);
    if (fd < 0) return -1;
    long magic = -1;
    if (sys_call3(NR_FSTATFS, fd, (i64)statfsbuf, 0) >= 0) magic = *(long *)statfsbuf;
    sys_call3(NR_CLOSE, fd, 0, 0);
    return magic;
}

static long readlink_into(const char *path, char *out, u64 cap) {
    return sys_call4(NR_READLINKAT, AT_FDCWD, (i64)path, (i64)out, (i64)cap);
}

#define PROC_SUPER_MAGIC 0x9fa0
#define SYSFS_MAGIC 0x62656572
#define DEVPTS_SUPER_MAGIC 0x1cd1

static int run(void) {
    u64 failures = 0;
    u64 bit = 1;

    if (!readable_dir("/sys/class/net")) failures |= bit;
    bit <<= 1;
    if (!readable_file("/sys/class/net/lo/address")) failures |= bit;
    bit <<= 1;
    i64 n = readlink_into("/sys/class/net/lo", scratch, 256);
    if (n <= 0 || !contains(scratch, (u64)n, "devices/virtual/net/lo")) failures |= bit;
    bit <<= 1;
    if (sys_call4(NR_NEWFSTATAT, AT_FDCWD, (i64)"/sys/class/net/lo", (i64)statbuf,
                  AT_SYMLINK_NOFOLLOW) < 0 ||
        (*(u32 *)(statbuf + 16) & 0170000) != 0120000)
        failures |= bit;
    bit <<= 1;
    if (!readable_dir("/sys/block") || !dir_has("/sys/block", ".")) failures |= bit;
    bit <<= 1;
    if (!readable_dir("/sys/devices/virtual")) failures |= bit;
    bit <<= 1;
    if (!readable_dir("/sys/class/misc")) failures |= bit;
    bit <<= 1;
    {
        i64 fd = open_path("/proc/self/mountinfo", O_RDONLY);
        i64 got = fd < 0 ? -1 : sys_call3(NR_READ, fd, (i64)scratch, sizeof scratch);
        if (fd >= 0) sys_call3(NR_CLOSE, fd, 0, 0);
        if (got <= 0 || !contains(scratch, (u64)got, " - ")) failures |= bit;
    }
    bit <<= 1;
    if (!readable_file("/proc/self/mounts")) failures |= bit;
    bit <<= 1;
    if (statfs_magic("/proc") != PROC_SUPER_MAGIC) failures |= bit;
    bit <<= 1;
    if (statfs_magic("/sys") != SYSFS_MAGIC) failures |= bit;
    bit <<= 1;
    if (fstatfs_magic() != SYSFS_MAGIC) failures |= bit;
    bit <<= 1;
    if (statfs_magic("/dev/pts") != DEVPTS_SUPER_MAGIC) failures |= bit;
    bit <<= 1;
    if (statfs_magic("/") < 0) failures |= bit;
    bit <<= 1;
    if (!dir_has("/sys/class/net", "lo")) failures |= bit;
    bit <<= 1;
    if (statfs_magic("/dev") < 0) failures |= bit;

    guest_puts("sysfs ");
    if (failures) {
        guest_puts("fail ");
        put_u64(failures);
    } else {
        guest_puts("ok");
    }
    guest_puts("\n");
    return failures ? 1 : 0;
}

void _start(void) {
    sys_exit(run());
}
