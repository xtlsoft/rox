// Freestanding C fixture: exercises integer ALU, branches, calls, loops, memory and syscalls.
// Expected output: "arith ok 8494\n" on stdout, exit code 0.
typedef unsigned long u64;
typedef long i64;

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

__attribute__((noinline)) static u64 fib(u64 n) {
    if (n < 2) return n;
    return fib(n - 1) + fib(n - 2);
}

static int run(void) {
    u64 acc = 0;
    for (u64 i = 1; i <= 100; i++) {
        acc += i * i;
    }
    // 1^2 + ... + 100^2 = 338350, so acc % 10000 = 8350; fib(12) = 144.
    u64 value = (acc % 10000) + fib(12);
    guest_puts("arith ok ");
    put_u64(value);
    guest_puts("\n");
    return value == 8494 ? 0 : 1;
}

void _start(void) {
    sys_exit(run());
}
