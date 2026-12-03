// Freestanding fixture: the IC IALLU form of the self-modifying-code contract.
// Expected output: "smc iallu 21 24\n", exit code 0.
//
// Kept apart from smc.c because IC IALLU is the one cache-maintenance instruction rox's T0 does
// not decode: the T1 dispatcher executes it itself (it has no architectural effect beyond the
// flush) and drops every translation. A T0-only run of this fixture traps on the word, which is a
// pre-existing T0 gap, so the test drives it through the T1 tiers only.
typedef unsigned long u64;
typedef long i64;

static i64 sys_call6(i64 nr, i64 a, i64 b, i64 c, i64 d, i64 e, i64 f) {
    register i64 x8 __asm__("x8") = nr;
    register i64 x0 __asm__("x0") = a;
    register i64 x1 __asm__("x1") = b;
    register i64 x2 __asm__("x2") = c;
    register i64 x3 __asm__("x3") = d;
    register i64 x4 __asm__("x4") = e;
    register i64 x5 __asm__("x5") = f;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5) : "memory");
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
    sys_call6(64, 1, (i64)s, (i64)guest_strlen(s), 0, 0, 0);
}

static void put_i64(i64 v) {
    char buf[24];
    int i = 23;
    buf[i] = 0;
    u64 value = (u64)v;
    if (value == 0) buf[--i] = '0';
    while (value) {
        buf[--i] = (char)('0' + (value % 10));
        value /= 10;
    }
    guest_puts(&buf[i]);
}

// add x0, x0, #N ; ret
static const unsigned FUNC_ADD1[2] = {0x91000400u, 0xd65f03c0u};
static const unsigned FUNC_ADD4[2] = {0x91001000u, 0xd65f03c0u};

__attribute__((noinline)) static void patch(volatile unsigned *dst, unsigned a, unsigned b) {
    dst[0] = a;
    dst[1] = b;
}

static int run(void) {
    i64 page = sys_call6(222, 0, 4096, 7, 0x22, -1, 0);
    if (page < 0) {
        guest_puts("smc iallu mmap failed\n");
        return 1;
    }
    volatile unsigned *code = (volatile unsigned *)page;
    code[0] = FUNC_ADD1[0];
    code[1] = FUNC_ADD1[1];

    typedef i64 (*fn)(i64);
    volatile fn target = (fn)page;
    i64 first = target(20);

    patch(code, FUNC_ADD4[0], FUNC_ADD4[1]);
    // IC IALLU; DSB ISH; ISB -- written as raw words because the assembler spelling is optional.
    __asm__ volatile(".word 0xd508751f" : : : "memory");
    __asm__ volatile("dsb ish" : : : "memory");
    __asm__ volatile("isb" : : : "memory");
    i64 second = target(20);

    guest_puts("smc iallu ");
    put_i64(first);
    guest_puts(" ");
    put_i64(second);
    guest_puts("\n");
    return (first == 21 && second == 24) ? 0 : 1;
}

void _start(void) {
    sys_exit(run());
}
