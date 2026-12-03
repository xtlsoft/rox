// Freestanding fixture: self-modifying code whose earlier translations must be dropped.
// Expected output: "smc 11 12 13\n", exit code 0.
//
// A guest JIT maps an RWX page, fills it with "add x0, x0, #N; ret", calls it, rewrites it and
// calls it again. There are two different rewrite paths, because they exercise two different
// invalidation triggers:
//
//   * patch_t0 contains an ISB, which T1 does not translate, so the store runs on the T0 fallback
//     path. The dispatcher's word check sees the change and drops the block immediately: the
//     guest does not even have to flush, which is stronger than AArch64 requires.
//   * patch_t1 is a pair of plain stores that T1 translates, so T1 cannot see the write. The
//     guest then executes IC IVAU (the architectural flush) and the dispatcher invalidates the
//     line it names.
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
    int negative = v < 0;
    u64 value = negative ? (u64)(-v) : (u64)v;
    if (value == 0) buf[--i] = '0';
    while (value) {
        buf[--i] = (char)('0' + (value % 10));
        value /= 10;
    }
    if (negative) buf[--i] = '-';
    guest_puts(&buf[i]);
}

// add x0, x0, #N ; ret
static const unsigned FUNC_ADD1[2] = {0x91000400u, 0xd65f03c0u};
static const unsigned FUNC_ADD2[2] = {0x91000800u, 0xd65f03c0u};
static const unsigned FUNC_ADD3[2] = {0x91000c00u, 0xd65f03c0u};

// Rewrite two words through a block T1 refuses (the ISB; DMB is translated natively since
// M1 of docs/design/PARALLEL-THREADS.md), so the store runs in T0.
__attribute__((noinline)) static void patch_t0(unsigned *dst, unsigned a, unsigned b) {
    __asm__ volatile("isb\n\tstr %w1, [%0]\n\tstr %w2, [%0, #4]\n\tisb"
                     :
                     : "r"(dst), "r"(a), "r"(b)
                     : "memory");
}

// Rewrite two words with stores T1 translates.
__attribute__((noinline)) static void patch_t1(volatile unsigned *dst, unsigned a, unsigned b) {
    dst[0] = a;
    dst[1] = b;
}

// IC IVAU over [start, end) plus DSB/ISB: the architectural flush after writing code.
__attribute__((noinline)) static void clear_cache(void *start, void *end) {
    char *p = (char *)start;
    while (p < (char *)end) {
        __asm__ volatile("ic ivau, %0" : : "r"(p) : "memory");
        p += 64;
    }
    __asm__ volatile("dsb ish" : : : "memory");
    __asm__ volatile("isb" : : : "memory");
}

static int run(void) {
    // PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS, fd -1.
    i64 page = sys_call6(222, 0, 4096, 7, 0x22, -1, 0);
    if (page < 0) {
        guest_puts("smc mmap failed\n");
        return 1;
    }
    volatile unsigned *code = (volatile unsigned *)page;
    code[0] = FUNC_ADD1[0];
    code[1] = FUNC_ADD1[1];

    typedef i64 (*fn)(i64);
    volatile fn target = (fn)page;

    i64 first = target(10);

    patch_t0((unsigned *)page, FUNC_ADD2[0], FUNC_ADD2[1]);
    i64 second = target(10);

    patch_t1(code, FUNC_ADD3[0], FUNC_ADD3[1]);
    clear_cache((void *)page, (void *)(page + 8));
    i64 third = target(10);

    guest_puts("smc ");
    put_i64(first);
    guest_puts(" ");
    put_i64(second);
    guest_puts(" ");
    put_i64(third);
    guest_puts("\n");
    return (first == 11 && second == 12 && third == 13) ? 0 : 1;
}

void _start(void) {
    sys_exit(run());
}
