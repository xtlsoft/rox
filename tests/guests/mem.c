// Memory fixture: all load/store widths, signed extension, unaligned accesses, pair traffic.
typedef unsigned long u64;
typedef long i64;
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

static i64 sys3(i64 nr, i64 a, i64 b, i64 c) {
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

static void put_hex(u64 v) {
    char buf[17];
    for (int i = 15; i >= 0; i--) {
        buf[i] = "0123456789abcdef"[v & 15];
        v >>= 4;
    }
    buf[16] = '\n';
    sys3(64, 1, (i64)buf, 17);
}

static void put_str(const char *s, u64 n) {
    sys3(64, 1, (i64)s, (i64)n);
}

struct pair {
    u64 a;
    u64 b;
};

static int run(void) {
    u8 bytes[64];
    for (int i = 0; i < 64; i++) bytes[i] = (u8)(i * 7 + 3);

    // Unaligned accesses of every width.
    u8 *p = bytes + 3;
    *(volatile u16 *)(p + 0) = 0xbeef;
    *(volatile u32 *)(p + 2) = 0x12345678;
    *(volatile u64 *)(p + 6) = 0x0123456789abcdefull;

    u64 sum = *(volatile u16 *)(p + 0);
    sum += *(volatile u32 *)(p + 2);
    sum += *(volatile u64 *)(p + 6);

    // Signed and zero extension.
    volatile signed char sc = (signed char)0x80;
    volatile signed short ss = (signed short)0x8001;
    volatile u8 uc = 0xfe;
    sum += (u64)(i64)sc;        // sign-extended
    sum += (u64)(i64)ss;
    sum += uc;                 // zero-extended

    // Pair traffic through a struct copy.
    struct pair src = {0x1111222233334444ull, 0x5555666677778888ull};
    struct pair dst = src;
    sum ^= dst.a + dst.b;

    // Byte loop with pre/post indexing patterns.
    u64 acc = 0;
    for (int i = 0; i < 64; i++) acc = (acc << 1) ^ bytes[i];
    sum ^= acc;

    put_str("mem ok ", 7);
    put_hex(sum);
    return 0;
}

void _start(void) {
    sys_exit(run());
}
