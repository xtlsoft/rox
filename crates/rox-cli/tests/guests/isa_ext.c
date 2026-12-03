// Differential guest for the Armv8.x/9.x scalar extensions (tests/isa_ext.rs).
//
// Built with -march=armv9.4-a+cssc+mops+rcpc3+sha3+sm4+rng+... and run under qemu-aarch64
// -cpu max and under rox (every engine, max persona); the printed lines must be identical.
// Everything printed is deterministic (RNDR prints only its flags).
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/auxv.h>

static uint64_t rng_state = 0x0123456789abcdefull;
static uint64_t rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static uint64_t hash = 0xcbf29ce484222325ull;
static void mix(uint64_t v) {
    for (int i = 0; i < 8; i++) {
        hash ^= (v >> (8 * i)) & 0xff;
        hash *= 0x100000001b3ull;
    }
}
static void mixv(uint64x2_t v) {
    mix(vgetq_lane_u64(v, 0));
    mix(vgetq_lane_u64(v, 1));
}
static uint64x2_t rndv(void) { return vcombine_u64(vcreate_u64(rnd()), vcreate_u64(rnd())); }

static const uint64_t edge[] = {0, 1, 2, 0x7f, 0x80, 0xff, 0x7fffffff, 0x80000000, 0xffffffff,
                                0x100000000ull, 0x7fffffffffffffffull, 0x8000000000000000ull,
                                0xffffffffffffffffull, 0x8000000000000001ull, 0xfffffffe};

static uint64_t operand(int i) { return i < 15 ? edge[i] : rnd(); }

static void cssc(void) {
    for (int i = 0; i < 64; i++) {
        uint64_t a = operand(i % 15 == 0 ? 15 : i % 16), b = operand((i * 7) % 17);
        uint64_t r[16];
        uint32_t w[8];
        asm("abs %0, %1" : "=r"(r[0]) : "r"(a));
        asm("cnt %0, %1" : "=r"(r[1]) : "r"(a));
        asm("ctz %0, %1" : "=r"(r[2]) : "r"(a));
        asm("smax %0, %1, %2" : "=r"(r[3]) : "r"(a), "r"(b));
        asm("smin %0, %1, %2" : "=r"(r[4]) : "r"(a), "r"(b));
        asm("umax %0, %1, %2" : "=r"(r[5]) : "r"(a), "r"(b));
        asm("umin %0, %1, %2" : "=r"(r[6]) : "r"(a), "r"(b));
        asm("smax %0, %1, #-100" : "=r"(r[7]) : "r"(a));
        asm("smin %0, %1, #42" : "=r"(r[8]) : "r"(a));
        asm("umax %0, %1, #200" : "=r"(r[9]) : "r"(a));
        asm("umin %0, %1, #7" : "=r"(r[10]) : "r"(a));
        asm("abs %w0, %w1" : "=r"(w[0]) : "r"(a));
        asm("cnt %w0, %w1" : "=r"(w[1]) : "r"(a));
        asm("ctz %w0, %w1" : "=r"(w[2]) : "r"(a));
        asm("smax %w0, %w1, %w2" : "=r"(w[3]) : "r"(a), "r"(b));
        asm("umin %w0, %w1, %w2" : "=r"(w[4]) : "r"(a), "r"(b));
        asm("smin %w0, %w1, #-128" : "=r"(w[5]) : "r"(a));
        asm("umax %w0, %w1, #255" : "=r"(w[6]) : "r"(a));
        for (int k = 0; k < 11; k++) mix(r[k]);
        for (int k = 0; k < 7; k++) mix(w[k]);
    }
    printf("cssc %016llx\n", (unsigned long long)hash);
}

static uint64_t nzcv_after(uint64_t in, int which, uint64_t x) {
    uint64_t out;
    asm volatile("msr nzcv, %1\n" : : "r"(0ull), "r"(in));
    switch (which) {
    case 0: asm volatile("msr nzcv, %1\n cfinv\n mrs %0, nzcv" : "=r"(out) : "r"(in)); break;
    case 1: asm volatile("msr nzcv, %1\n axflag\n mrs %0, nzcv" : "=r"(out) : "r"(in)); break;
    case 2: asm volatile("msr nzcv, %1\n xaflag\n mrs %0, nzcv" : "=r"(out) : "r"(in)); break;
    case 3: asm volatile("msr nzcv, %1\n rmif %2, #5, #0xb\n mrs %0, nzcv" : "=r"(out) : "r"(in), "r"(x)); break;
    case 4: asm volatile("msr nzcv, %1\n rmif %2, #63, #0x6\n mrs %0, nzcv" : "=r"(out) : "r"(in), "r"(x)); break;
    case 5: asm volatile("msr nzcv, %1\n setf8 %w2\n mrs %0, nzcv" : "=r"(out) : "r"(in), "r"(x)); break;
    default: asm volatile("msr nzcv, %1\n setf16 %w2\n mrs %0, nzcv" : "=r"(out) : "r"(in), "r"(x)); break;
    }
    return out;
}

static void flagm(void) {
    hash = 0xcbf29ce484222325ull;
    for (uint64_t f = 0; f < 16; f++)
        for (int which = 0; which < 7; which++)
            for (int i = 0; i < 16; i++) mix(nzcv_after(f << 28, which, operand(i) ^ (i * 0x101)));
    printf("flagm %016llx\n", (unsigned long long)hash);
}

static void jscvt(void) {
    static const double v[] = {0.0, -0.0, 1.5, -1.5, 2147483647.0, 2147483648.0, -2147483648.0,
                               -2147483649.0, 4294967296.0 + 5, 1e20, -1e20, 1e300, 5e-324,
                               -5e-324, 3.0, -7.0, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0,
                               9007199254740993.0, 123456789012.75, 0.999999};
    hash = 0xcbf29ce484222325ull;
    for (unsigned i = 0; i < sizeof v / sizeof v[0]; i++) {
        uint32_t r;
        uint64_t nz, fpsr;
        asm volatile("msr fpsr, xzr\n fjcvtzs %w0, %d3\n mrs %1, nzcv\n mrs %2, fpsr"
                     : "=r"(r), "=r"(nz), "=r"(fpsr)
                     : "w"(v[i]));
        printf("fjcvtzs[%u] %08x %llx %llx\n", i, r, (unsigned long long)nz, (unsigned long long)fpsr);
    }
}

static void crypto(void) {
    hash = 0xcbf29ce484222325ull;
    for (int i = 0; i < 200; i++) {
        uint64x2_t a = rndv(), b = rndv(), c = rndv();
        mixv(vsha512hq_u64(a, b, c));
        mixv(vsha512h2q_u64(a, b, c));
        mixv(vsha512su0q_u64(a, b));
        mixv(vsha512su1q_u64(a, b, c));
        mixv(vrax1q_u64(a, b));
        mixv(vxarq_u64(a, b, 13));
        mixv(vxarq_u64(a, b, 0));
        mixv(veor3q_u64(a, b, c));
        mixv(vbcaxq_u64(a, b, c));
        uint32x4_t x = vreinterpretq_u32_u64(a), y = vreinterpretq_u32_u64(b),
                   z = vreinterpretq_u32_u64(c);
        mixv(vreinterpretq_u64_u32(vsm3ss1q_u32(x, y, z)));
        mixv(vreinterpretq_u64_u32(vsm3tt1aq_u32(x, y, z, 0)));
        mixv(vreinterpretq_u64_u32(vsm3tt1bq_u32(x, y, z, 1)));
        mixv(vreinterpretq_u64_u32(vsm3tt2aq_u32(x, y, z, 2)));
        mixv(vreinterpretq_u64_u32(vsm3tt2bq_u32(x, y, z, 3)));
        mixv(vreinterpretq_u64_u32(vsm3partw1q_u32(x, y, z)));
        mixv(vreinterpretq_u64_u32(vsm3partw2q_u32(x, y, z)));
        mixv(vreinterpretq_u64_u32(vsm4eq_u32(x, y)));
        mixv(vreinterpretq_u64_u32(vsm4ekeyq_u32(x, y)));
    }
    printf("crypto %016llx\n", (unsigned long long)hash);
}

static unsigned char src_buf[3 * 4096 + 64], dst_buf[3 * 4096 + 64];

static void fill(void) {
    for (unsigned i = 0; i < sizeof src_buf; i++) {
        src_buf[i] = (unsigned char)(i * 7 + 3);
        dst_buf[i] = (unsigned char)(i * 13 + 1);
    }
}

static void mops(void) {
    static const unsigned sizes[] = {0, 1, 7, 64, 100, 4095, 4096, 4097, 9000};
    hash = 0xcbf29ce484222325ull;
    for (unsigned s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        uint64_t n = sizes[s];
        for (int kind = 0; kind < 5; kind++) {
            fill();
            unsigned char *d = dst_buf + 5, *sp = src_buf + 3;
            uint64_t nz;
            if (kind == 0) {
                asm volatile("cpyfp [%0]!, [%1]!, %2!\n cpyfm [%0]!, [%1]!, %2!\n cpyfe [%0]!, [%1]!, %2!\n mrs %3, nzcv"
                             : "+r"(d), "+r"(sp), "+r"(n), "=r"(nz) : : "memory");
            } else if (kind == 1) {
                // memmove forward overlap: dst below src in the same buffer.
                d = src_buf + 1;
                sp = src_buf + 40;
                asm volatile("cpyp [%0]!, [%1]!, %2!\n cpym [%0]!, [%1]!, %2!\n cpye [%0]!, [%1]!, %2!\n mrs %3, nzcv"
                             : "+r"(d), "+r"(sp), "+r"(n), "=r"(nz) : : "memory");
            } else if (kind == 2) {
                // memmove backward overlap: dst above src.
                d = src_buf + 40;
                sp = src_buf + 1;
                asm volatile("cpyp [%0]!, [%1]!, %2!\n cpym [%0]!, [%1]!, %2!\n cpye [%0]!, [%1]!, %2!\n mrs %3, nzcv"
                             : "+r"(d), "+r"(sp), "+r"(n), "=r"(nz) : : "memory");
            } else if (kind == 3) {
                uint64_t v = 0x1a5;
                asm volatile("setp [%0]!, %1!, %3\n setm [%0]!, %1!, %3\n sete [%0]!, %1!, %3\n mrs %2, nzcv"
                             : "+r"(d), "+r"(n), "=r"(nz) : "r"(v) : "memory");
            } else {
                asm volatile("cpypwn [%0]!, [%1]!, %2!\n cpymwn [%0]!, [%1]!, %2!\n cpyewn [%0]!, [%1]!, %2!\n mrs %3, nzcv"
                             : "+r"(d), "+r"(sp), "+r"(n), "=r"(nz) : : "memory");
            }
            mix((uint64_t)(d - dst_buf) ^ ((uint64_t)(sp - src_buf) << 20));
            mix((uint64_t)(d - src_buf));
            mix(n);
            mix(nz);
            for (unsigned i = 0; i < sizeof src_buf; i += 8) {
                uint64_t a, b;
                memcpy(&a, src_buf + i, 8);
                memcpy(&b, dst_buf + i, 8);
                mix(a ^ (b << 1));
            }
            n = sizes[s];
        }
        printf("mops[%u] %016llx\n", s, (unsigned long long)hash);
    }
}

static void rcpc(void) {
    uint64_t buf[8] = {0x1111111111111111ull, 0x2222222222222222ull, 0x8384858687888980ull,
                       0x4444444444444444ull, 0, 0, 0, 0};
    uint64_t r[8];
    asm volatile("ldapr %0, [%1]" : "=r"(r[0]) : "r"(buf + 1));
    asm volatile("ldapr %w0, [%1]" : "=r"(r[1]) : "r"(buf + 2));
    asm volatile("ldaprb %w0, [%1]" : "=r"(r[2]) : "r"(buf + 2));
    asm volatile("ldaprh %w0, [%1]" : "=r"(r[3]) : "r"(buf + 2));
    asm volatile("ldapur %0, [%1, #-8]" : "=r"(r[4]) : "r"(buf + 3));
    asm volatile("ldapursw %0, [%1, #4]" : "=r"(r[5]) : "r"(buf + 2));
    asm volatile("ldapursb %w0, [%1, #1]" : "=r"(r[6]) : "r"(buf + 2));
    asm volatile("ldapursh %0, [%1, #6]" : "=r"(r[7]) : "r"(buf + 2));
    asm volatile("stlur %1, [%0, #8]" : : "r"(buf + 3), "r"(0x5555ull) : "memory");
    asm volatile("stlurh %w1, [%0, #2]" : : "r"(buf + 5), "r"(0xabcd) : "memory");
    hash = 0xcbf29ce484222325ull;
    for (int i = 0; i < 8; i++) mix(r[i]);
    for (int i = 0; i < 8; i++) mix(buf[i]);
    printf("rcpc %016llx\n", (unsigned long long)hash);
}

// FEAT_LRCPC3 (qemu 10.2 does not implement it): printed as raw values, checked by the test.
static void rcpc3(void) {
    uint64_t buf[8] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    uint64_t r[6];
    uint64_t *p = buf;
    asm volatile("ldiapp %0, %1, [%2]" : "=&r"(r[0]), "=&r"(r[1]) : "r"(buf + 1));
    asm volatile("ldiapp %0, %1, [%2], #16" : "=&r"(r[2]), "=&r"(r[3]), "+r"(p));
    asm volatile("ldapr %0, [%1], #8" : "=&r"(r[4]), "+r"(p));
    asm volatile("stilp %1, %2, [%0, #-16]!" : "+r"(p) : "r"(0x99ull), "r"(0xaaull) : "memory");
    asm volatile("stlr %1, [%0, #-8]!" : "+r"(p) : "r"(0xbbull) : "memory");
    uint64x2_t v = vdupq_n_u64(0);
    asm volatile("ldap1 {%0.d}[1], [%1]" : "+w"(v) : "r"(buf + 6));
    asm volatile("stl1 {%1.d}[1], [%0]" : : "r"(buf + 7), "w"(v) : "memory");
    r[5] = (uint64_t)(p - buf);
    printf("rcpc3 %llx %llx %llx %llx %llx %llx |", (unsigned long long)r[0],
           (unsigned long long)r[1], (unsigned long long)r[2], (unsigned long long)r[3],
           (unsigned long long)r[4], (unsigned long long)r[5]);
    for (int i = 0; i < 8; i++) printf(" %llx", (unsigned long long)buf[i]);
    printf("\n");
}

static uint64_t target_hit;
static void __attribute__((noinline)) leaf(void) { target_hit++; }

static void pauth(void) {
    uint64_t x = 0x0000aaaabbbbcccc, m = 0x1234, g1, g2;
    uint64_t y = x;
    asm volatile("pacia %0, %1\n autia %0, %1\n pacdb %0, %1\n autdb %0, %1\n xpaci %0\n xpacd %0"
                 : "+r"(y) : "r"(m));
    asm volatile("pacga %0, %1, %2" : "=r"(g1) : "r"(x), "r"(m));
    asm volatile("pacga %0, %1, %2" : "=r"(g2) : "r"(x), "r"(m));
    void (*fn)(void) = leaf;
    asm volatile("paciza %0" : "+r"(fn));
    asm volatile("blraaz %0" : : "r"(fn) : "x30", "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7",
                 "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "memory");
    uint64_t slot[2] = {0x42, 0x43}, r1, r2;
    uint64_t *q = slot;
    // LDRAA/LDRAB authenticate with the DA/DB key and a zero modifier, so sign first (qemu
    // implements real PAC with FPAC; rox's identity PAC leaves the pointer alone).
    uint64_t *sa = slot;
    asm volatile("pacdza %0" : "+r"(sa));
    asm volatile("ldraa %0, [%1]" : "=r"(r1) : "r"(sa));
    asm volatile("pacdzb %0" : "+r"(q));
    asm volatile("ldrab %0, [%1, #8]!" : "=r"(r2), "+r"(q));
    printf("pauth same=%d low=%llx g=%d hit=%llu ld=%llx,%llx wb=%d\n", y == x,
           (unsigned long long)(g1 & 0xffffffff), g1 == g2, (unsigned long long)target_hit,
           (unsigned long long)r1, (unsigned long long)r2, (int)(q - slot));
}

static void misc(void) {
    uint64_t v, nz, ssbs, dit;
    asm volatile("mrs %0, rndr\n mrs %1, nzcv" : "=r"(v), "=r"(nz));
    printf("rndr nzcv=%llx\n", (unsigned long long)nz);
    asm volatile("mrs %0, rndrrs\n mrs %1, nzcv" : "=r"(v), "=r"(nz));
    printf("rndrrs nzcv=%llx\n", (unsigned long long)nz);
    asm volatile("msr ssbs, #1\n mrs %0, ssbs" : "=r"(ssbs));
    asm volatile("msr dit, #1\n mrs %0, dit\n msr dit, #0" : "=r"(dit));
    printf("ssbs=%llx dit=%llx\n", (unsigned long long)ssbs, (unsigned long long)dit);
    int taken = 0;
    asm volatile("cmp %1, #3\n bc.eq 1f\n mov %w0, #1\n b 2f\n 1: mov %w0, #2\n 2: sb\n dc cvap, %2\n dc cvadp, %2"
                 : "=r"(taken) : "r"(3ull), "r"(&taken) : "cc", "memory");
    printf("bc=%d\n", taken);
    uint64_t x = 0x1122334455667788;
    asm volatile("abs %0, %0\n smax %0, %0, #-1" : "+r"(x));
    printf("x=%llx\n", (unsigned long long)x);
}

int main(int argc, char **argv) {
    setvbuf(stdout, 0, _IOLBF, 0);
    cssc();
    flagm();
    jscvt();
    crypto();
    mops();
    rcpc();
    pauth();
    misc();
    if (argc > 1 && strcmp(argv[1], "rcpc3") == 0) rcpc3();
    return 0;
}
