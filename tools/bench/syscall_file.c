// Runnable syscall-rate fixture (not part of the qemu e2e sweep): open/read/close plus write.
//
// Each of SYSCALL_FILE_ROUNDS iterations issues exactly four guest syscalls: openat("/dev/zero"),
// read 64 bytes, close, and write 64 bytes to a /dev/null descriptor opened once at startup.
// The setup openat and the final close are excluded. Output: "file ok <16 hex digits>\n".
typedef long i64;
typedef unsigned long u64;

static i64 sys6(i64 nr, i64 a, i64 b, i64 c, i64 d, i64 e) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    register i64 x3 __asm__("x3") = d;
    register i64 x4 __asm__("x4") = e;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4) : "memory");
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
    sys6(64, 1, (i64)s, (i64)guest_strlen(s), 0, 0);
}

static void put_hex(u64 v, const char *prefix, int prefix_len) {
    char buf[64];
    for (int i = 0; i < prefix_len; i++) buf[i] = prefix[i];
    for (int i = 0; i < 16; i++) {
        buf[prefix_len + i] = "0123456789abcdef"[(v >> (60 - 4 * i)) & 15];
    }
    buf[prefix_len + 16] = '\n';
    sys6(64, 1, (i64)buf, (i64)(prefix_len + 17), 0, 0);
}

#define SYSCALL_FILE_ROUNDS 4000
#define AT_FDCWD (-100)
#define O_RDONLY 0
#define O_WRONLY 1
#define NR_OPENAT 56
#define NR_CLOSE 57
#define NR_READ 63
#define NR_WRITE 64

static const char zero_path[] = "/dev/zero";
static const char null_path[] = "/dev/null";

void _start(void) {
    i64 nullfd = sys6(NR_OPENAT, AT_FDCWD, (i64)null_path, O_WRONLY, 0, 0);
    if (nullfd < 0) {
        guest_puts("open /dev/null failed\n");
        sys_exit(1);
    }
    u64 sum = 0;
    unsigned char buf[64];
    for (int i = 0; i < SYSCALL_FILE_ROUNDS; i++) {
        i64 fd = sys6(NR_OPENAT, AT_FDCWD, (i64)zero_path, O_RDONLY, 0, 0);
        if (fd < 0) {
            guest_puts("open /dev/zero failed\n");
            sys_exit(2);
        }
        if (sys6(NR_READ, fd, (i64)buf, 64, 0, 0) != 64) {
            guest_puts("read failed\n");
            sys_exit(3);
        }
        if (sys6(NR_CLOSE, fd, 0, 0, 0, 0) != 0) {
            guest_puts("close failed\n");
            sys_exit(4);
        }
        if (sys6(NR_WRITE, nullfd, (i64)buf, 64, 0, 0) != 64) {
            guest_puts("write failed\n");
            sys_exit(5);
        }
        sum += (u64)(i & 0xff);
    }
    sys6(NR_CLOSE, nullfd, 0, 0, 0, 0);
    put_hex(sum, "file ok ", 8);
    sys_exit(0);
}
