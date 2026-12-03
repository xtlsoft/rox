// Runnable benchmark fixture (not part of the qemu e2e sweep): fork + execve + wait4 round trips.
//
// argv[1] names the helper binary (tests/guests/bench_exec_child.c, built as
// target/guests/bench_exec_child); cargo xtask bench passes its absolute path. Each iteration
// clones a child that execs the helper and exits 42, then reaps it.
// Output: "exec ok <16 hex digits>\n" with the sum of the wait statuses. Deterministic.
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

#define EXEC_ROUNDS 100
#define CLONE_SIGCHLD 17
#define NR_CLONE 220
#define NR_EXECVE 221
#define NR_WAIT4 260

// The entry stub must capture the incoming SP before the compiler emits a frame, because the
// kernel places argc/argv at the initial stack pointer. A file-scope asm stub branches straight
// into guest_main with SP in x0.
__asm__(
    ".global _start\n"
    ".type _start, %function\n"
    "_start:\n"
    "mov x0, sp\n"
    "b guest_main\n"
);

__attribute__((noreturn)) void guest_main(long *sp) {
    i64 argc = sp[0];
    char **argv = (char **)&sp[1];
    if (argc < 2) {
        guest_puts("usage: bench_fork_exec <child>\n");
        sys_exit(1);
    }
    char **envp = argv + argc + 1;
    u64 sum = 0;
    for (int i = 0; i < EXEC_ROUNDS; i++) {
        i64 pid = sys6(NR_CLONE, CLONE_SIGCHLD, 0, 0, 0, 0);
        if (pid == 0) {
            char *child_argv[2];
            child_argv[0] = argv[1];
            child_argv[1] = 0;
            sys6(NR_EXECVE, (i64)child_argv[0], (i64)child_argv, (i64)envp, 0, 0);
            sys_exit(9);
        }
        if (pid < 0) {
            guest_puts("fork failed\n");
            sys_exit(2);
        }
        int status = 0;
        if (sys6(NR_WAIT4, pid, (i64)&status, 0, 0, 0) != pid) {
            guest_puts("wait failed\n");
            sys_exit(3);
        }
        if (status != (42 << 8)) {
            guest_puts("bad child status\n");
            sys_exit(4);
        }
        sum += (u64)status;
    }
    put_hex(sum, "exec ok ", 8);
    sys_exit(0);
    __builtin_unreachable();
}
