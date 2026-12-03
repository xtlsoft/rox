// Scalar FP fixture: double/float arithmetic, conversions, comparisons and bit patterns.
// Built freestanding; prints a hex checksum so qemu and rox can be compared byte-for-byte.
typedef unsigned long u64;
typedef long i64;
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

static u64 dbits(double d) {
    union { double d; u64 u; } x;
    x.d = d;
    return x.u;
}

static u64 fbits(float f) {
    union { float f; u32 u; } x;
    x.f = f;
    return x.u;
}

static int run(void) {
    volatile double a = 1.5;
    volatile double b = 2.25;
    volatile double c = a * b + 0.125;          // 3.5
    volatile double d = c / a - b;              // 0.0833333...
    volatile float f = 1.0f / 3.0f;
    volatile int i = (int)c;                    // 3
    volatile u64 u = (u64)(f * 3000000000.0f);
    volatile int neg = (int)(-c);               // -3

    u64 checksum = 0x9e3779b97f4a7c15ull;
    checksum ^= dbits(c);
    checksum = (checksum << 7) | (checksum >> 57);
    checksum ^= dbits(d);
    checksum = (checksum << 11) | (checksum >> 53);
    checksum ^= fbits(f);
    checksum ^= (u64)(i & 0xffff);
    checksum ^= (u64)(neg & 0xffff);
    checksum ^= u;

    // Comparisons exercise FCMP + conditional branches.
    if (!(c == 3.5)) checksum ^= 0x1111;
    if (!(d < c)) checksum ^= 0x2222;
    if (!(f > 0.25f)) checksum ^= 0x4444;
    if (i != 3 || neg != -3) checksum ^= 0x8888;

    put_str("fp ok ", 6);
    put_hex(checksum);
    return (i == 3 && neg == -3) ? 0 : 1;
}

void _start(void) {
    sys_exit(run());
}
