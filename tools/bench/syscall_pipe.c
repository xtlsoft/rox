// Runnable syscall-rate fixture (not part of the qemu e2e sweep): blocking pipe round trips.
//
// The parent and child ping-pong one byte over two pipes, so each of SYSCALL_PIPE_ROUNDS rounds
// issues exactly four guest syscalls: parent write, child read, child write, parent read. Pipe
// setup, clone, the final wait4 and both exit_group calls are excluded. Output:
// "pipe ok <16 hex digits>\n", deterministic because the protocol strictly alternates.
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

#define SYSCALL_PIPE_ROUNDS 4000
#define CLONE_SIGCHLD 17
#define NR_CLONE 220
#define NR_PIPE2 59
#define NR_READ 63
#define NR_WRITE 64
#define NR_WAIT4 260

void _start(void) {
    int to_child[2];
    int to_parent[2];
    if (sys6(NR_PIPE2, (i64)to_child, 0, 0, 0, 0) < 0 ||
        sys6(NR_PIPE2, (i64)to_parent, 0, 0, 0, 0) < 0) {
        guest_puts("pipe failed\n");
        sys_exit(1);
    }
    i64 pid = sys6(NR_CLONE, CLONE_SIGCHLD, 0, 0, 0, 0);
    if (pid == 0) {
        for (int i = 0; i < SYSCALL_PIPE_ROUNDS; i++) {
            unsigned char c;
            if (sys6(NR_READ, to_child[0], (i64)&c, 1, 0, 0) != 1) sys_exit(2);
            c = (unsigned char)(c + 1);
            if (sys6(NR_WRITE, to_parent[1], (i64)&c, 1, 0, 0) != 1) sys_exit(3);
        }
        sys_exit(0);
    }
    if (pid < 0) {
        guest_puts("fork failed\n");
        sys_exit(4);
    }
    u64 sum = 0;
    for (int i = 0; i < SYSCALL_PIPE_ROUNDS; i++) {
        unsigned char c = (unsigned char)i;
        if (sys6(NR_WRITE, to_child[1], (i64)&c, 1, 0, 0) != 1) {
            guest_puts("write failed\n");
            sys_exit(5);
        }
        if (sys6(NR_READ, to_parent[0], (i64)&c, 1, 0, 0) != 1) {
            guest_puts("read failed\n");
            sys_exit(6);
        }
        sum += c;
    }
    int status = 0;
    if (sys6(NR_WAIT4, pid, (i64)&status, 0, 0, 0) != pid || status != 0) {
        guest_puts("bad child status\n");
        sys_exit(7);
    }
    put_hex(sum, "pipe ok ", 8);
    sys_exit(0);
}
