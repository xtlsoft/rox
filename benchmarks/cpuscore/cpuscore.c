/*
 * cpuscore v1 -- a freestanding, single-threaded CPU benchmark for x86-64 and AArch64.
 *
 * No libc, no libgcc runtime, no vDSO: the binary talks to the kernel with raw write,
 * uname, clock_gettime(CLOCK_MONOTONIC) and exit_group syscalls only, so it runs the same
 * way natively, under qemu-user, under every rox engine and inside a guest kernel.
 *
 * Every kernel is deterministic and integer/IEEE-exact: its checksum is identical on both
 * architectures and is checked against a constant baked in below. Every timed repetition
 * must reproduce that checksum (this also catches a JIT that miscompiles after warm-up).
 *
 * Rules that keep results bit-identical across ISAs: fixed-width types (no plain char),
 * unsigned arithmetic wherever it can wrap, no out-of-range float->int conversions, IEEE
 * + - * / sqrt only, compiled with -ffp-contract=off and without fast-math.
 */
#include <stdint.h>
#include <stddef.h>

#if defined(__x86_64__)
#include "arch_x86_64.h"
#elif defined(__aarch64__)
#include "arch_aarch64.h"
#else
#error "cpuscore supports x86_64 and aarch64"
#endif

#define NOINLINE __attribute__((noinline, noipa))
#define ALIGN16 __attribute__((aligned(16)))
#define ALIGN64 __attribute__((aligned(64)))

typedef uint8_t u8x16 __attribute__((vector_size(16)));
typedef int8_t i8x16 __attribute__((vector_size(16)));
typedef int16_t i16x8 __attribute__((vector_size(16)));
typedef int16_t i16x4 __attribute__((vector_size(8)));
typedef uint16_t u16x8 __attribute__((vector_size(16)));
typedef int32_t i32x4 __attribute__((vector_size(16)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef float f32x4 __attribute__((vector_size(16)));

/* ------------------------------------------------------------------------------------ */
/* Freestanding runtime: the compiler may emit calls to these.                          */

void *memcpy(void *restrict d, const void *restrict s, size_t n)
{
    uint8_t *dp = d;
    const uint8_t *sp = s;
    while (n--)
        *dp++ = *sp++;
    return d;
}

void *memmove(void *d, const void *s, size_t n)
{
    uint8_t *dp = d;
    const uint8_t *sp = s;
    if (dp < sp) {
        while (n--)
            *dp++ = *sp++;
    } else {
        while (n--)
            dp[n] = sp[n];
    }
    return d;
}

void *memset(void *d, int c, size_t n)
{
    uint8_t *dp = d;
    while (n--)
        *dp++ = (uint8_t)c;
    return d;
}

int memcmp(const void *a, const void *b, size_t n)
{
    const uint8_t *x = a, *y = b;
    for (; n; n--, x++, y++)
        if (*x != *y)
            return *x < *y ? -1 : 1;
    return 0;
}

/* ------------------------------------------------------------------------------------ */
/* Syscalls and output.                                                                 */

struct ts {
    long sec, nsec;
};

static uint64_t now_ns(void)
{
    struct ts t;
    sys3(SYS_CLOCK_GETTIME, 1 /* CLOCK_MONOTONIC */, (long)&t, 0);
    return (uint64_t)t.sec * 1000000000ull + (uint64_t)t.nsec;
}

static char obuf[8192];
static size_t olen;

static void flush(void)
{
    size_t off = 0;
    while (off < olen) {
        long r = sys3(SYS_WRITE, 1, (long)(obuf + off), (long)(olen - off));
        if (r <= 0)
            break;
        off += (size_t)r;
    }
    olen = 0;
}

static void putch(char c)
{
    if (olen == sizeof obuf)
        flush();
    obuf[olen++] = c;
}

static size_t slen(const char *s)
{
    size_t n = 0;
    while (s[n])
        n++;
    return n;
}

static void puts_(const char *s)
{
    while (*s)
        putch(*s++);
}

static void pad(size_t have, int width)
{
    while ((int)have < width) {
        putch(' ');
        have++;
    }
}

/* Left-aligned string in a field of `width`. */
static void put_sl(const char *s, int width)
{
    puts_(s);
    pad(slen(s), width);
}

static size_t fmt_u64(char *b, uint64_t v)
{
    char t[24];
    size_t n = 0, i;
    do {
        t[n++] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    for (i = 0; i < n; i++)
        b[i] = t[n - 1 - i];
    b[n] = 0;
    return n;
}

/* Fixed-point decimal; v >= 0. */
static size_t fmt_fix(char *b, double v, int dec)
{
    uint64_t scale = 1;
    int i;
    for (i = 0; i < dec; i++)
        scale *= 10;
    if (!(v >= 0) || v > 1e15)
        v = 0;
    uint64_t x = (uint64_t)(v * (double)scale + 0.5);
    size_t n = fmt_u64(b, x / scale);
    if (dec) {
        uint64_t f = x % scale;
        b[n++] = '.';
        for (i = dec - 1; i >= 0; i--) {
            b[n + (size_t)i] = (char)('0' + f % 10);
            f /= 10;
        }
        n += (size_t)dec;
        b[n] = 0;
    }
    return n;
}

static void put_u(uint64_t v, int width) /* right-aligned */
{
    char b[24];
    size_t n = fmt_u64(b, v);
    pad(n, width);
    puts_(b);
}

static void put_f(double v, int dec, int width) /* right-aligned */
{
    char b[40];
    size_t n = fmt_fix(b, v, dec);
    pad(n, width);
    puts_(b);
}

static void put_hex(uint64_t v, int digits)
{
    int i;
    for (i = digits - 1; i >= 0; i--)
        putch("0123456789abcdef"[(v >> (i * 4)) & 15]);
}

static int streq(const char *a, const char *b)
{
    while (*a && *a == *b) {
        a++;
        b++;
    }
    return *a == *b;
}

/* ------------------------------------------------------------------------------------ */
/* Small math helpers (only used for scoring, never inside kernels' checksums).         */

static double ln_(double x) /* x > 0 */
{
    union {
        double d;
        uint64_t u;
    } v = {x};
    int e = (int)((v.u >> 52) & 0x7ff) - 1023;
    v.u = (v.u & 0x000fffffffffffffull) | 0x3ff0000000000000ull; /* m in [1,2) */
    double m = v.d;
    if (m > 1.41421356237309505) {
        m *= 0.5;
        e++;
    }
    double s = (m - 1) / (m + 1), s2 = s * s, term = s, sum = 0;
    int k;
    for (k = 1; k < 40; k += 2) {
        sum += term / k;
        term *= s2;
    }
    return 2 * sum + e * 0.69314718055994530942;
}

static double exp_(double x)
{
    int k = (int)(x / 0.69314718055994530942 + (x >= 0 ? 0.5 : -0.5));
    double r = x - k * 0.69314718055994530942, term = 1, sum = 1;
    int i;
    for (i = 1; i < 30; i++) {
        term *= r / i;
        sum += term;
    }
    while (k > 0) {
        sum *= 2;
        k--;
    }
    while (k < 0) {
        sum *= 0.5;
        k++;
    }
    return sum;
}

/* ------------------------------------------------------------------------------------ */
/* Kernel helpers.                                                                       */

static inline uint64_t mix(uint64_t h, uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdull;
    return h ^ (h >> 33);
}

static inline uint64_t xs64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

static inline uint32_t xs32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *s = x;
}

static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

static inline uint32_t f2u(float f)
{
    union {
        float f;
        uint32_t u;
    } v = {f};
    return v.u;
}

static inline uint64_t d2u(double d)
{
    union {
        double d;
        uint64_t u;
    } v = {d};
    return v.u;
}

/* ==================================================================================== */
/* LOGIC                                                                                 */

static inline int popc64(uint64_t x)
{
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0full;
    return (int)((x * 0x0101010101010101ull) >> 56);
}

static inline int clz64(uint64_t x) /* branchy binary search, portable */
{
    int n = 0;
    if (!x)
        return 64;
    if (!(x >> 32)) { n += 32; x <<= 32; }
    if (!(x >> 48)) { n += 16; x <<= 16; }
    if (!(x >> 56)) { n += 8; x <<= 8; }
    if (!(x >> 60)) { n += 4; x <<= 4; }
    if (!(x >> 62)) { n += 2; x <<= 2; }
    if (!(x >> 63)) { n += 1; }
    return n;
}

static inline uint64_t bitrev64(uint64_t x)
{
    x = ((x >> 1) & 0x5555555555555555ull) | ((x & 0x5555555555555555ull) << 1);
    x = ((x >> 2) & 0x3333333333333333ull) | ((x & 0x3333333333333333ull) << 2);
    x = ((x >> 4) & 0x0f0f0f0f0f0f0f0full) | ((x & 0x0f0f0f0f0f0f0f0full) << 4);
    x = ((x >> 8) & 0x00ff00ff00ff00ffull) | ((x & 0x00ff00ff00ff00ffull) << 8);
    x = ((x >> 16) & 0x0000ffff0000ffffull) | ((x & 0x0000ffff0000ffffull) << 16);
    return (x >> 32) | (x << 32);
}

static NOINLINE uint64_t k_bitops(uint64_t seed)
{
    uint64_t s = seed | 1, h = 0;
    uint32_t i;
    for (i = 0; i < 20000; i++) {
        uint64_t x = xs64(&s);
        uint64_t y = x >> (x & 63); /* vary magnitude so clz takes many paths */
        int pc = popc64(x), lz = clz64(y);
        int tz = y ? 63 - clz64(y & (0 - y)) : 64;
        uint64_t r = bitrev64(x);
        uint64_t par = (uint64_t)(popc64(x & r) & 1);
        uint64_t m = (x & (x - 1)) ^ (x | (x + 1)) ^ (~x & (x + 1));
        h = mix(h, (uint64_t)pc | ((uint64_t)lz << 8) | ((uint64_t)tz << 16) | (par << 24));
        h ^= r ^ rotl64(m, pc & 63);
    }
    return h;
}

#define LEX_N 32768
static uint8_t lex_buf[LEX_N];

static void setup_lexer(void)
{
    static const uint8_t alpha[] = "abcdefghijklmnopqrstuvwxyz_ABCDEFG0123456789     \n\t+-*/=<>!(){};,.\"#";
    uint32_t s = 0x1234567u, i;
    for (i = 0; i < LEX_N; i++)
        lex_buf[i] = alpha[xs32(&s) % (sizeof alpha - 1)];
}

/* Branchy hand-written tokenizer: a state machine over character classes. */
static NOINLINE uint64_t k_lexer(uint64_t seed)
{
    enum { S_WS, S_ID, S_NUM, S_STR, S_COMMENT, S_OP };
    uint32_t ids = 0, nums = 0, strs = 0, ops = 0, lines = (uint32_t)(seed & 0), comments = 0;
    uint64_t h = 0, tok = 0;
    int st = S_WS;
    uint32_t i;
    for (i = 0; i < LEX_N; i++) {
        uint32_t c = lex_buf[i];
        int isal = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        int isdig = c >= '0' && c <= '9';
        switch (st) {
        case S_ID:
            if (isal || isdig) {
                tok = tok * 31 + c;
                continue;
            }
            ids++;
            h = mix(h, tok);
            break;
        case S_NUM:
            if (isdig) {
                tok = tok * 10 + (c - '0');
                continue;
            }
            if (isal) { /* "12ab" -> treat as identifier */
                st = S_ID;
                continue;
            }
            nums++;
            h ^= tok;
            break;
        case S_STR:
            if (c == '"') {
                strs++;
                h = mix(h, tok);
                st = S_WS;
            } else if (c == '\n') {
                lines++;
                st = S_WS;
            } else
                tok += c;
            continue;
        case S_COMMENT:
            if (c == '\n') {
                comments++;
                lines++;
                st = S_WS;
            }
            continue;
        default:
            break;
        }
        st = S_WS;
        tok = 0;
        if (isal) {
            st = S_ID;
            tok = c;
        } else if (isdig) {
            st = S_NUM;
            tok = c - '0';
        } else if (c == '"') {
            st = S_STR;
        } else if (c == '#') {
            st = S_COMMENT;
        } else if (c == '\n') {
            lines++;
        } else if (c == ' ' || c == '\t') {
            /* skip */
        } else {
            ops++;
            if ((c == '<' || c == '>' || c == '!' || c == '=') && i + 1 < LEX_N && lex_buf[i + 1] == '=')
                i++, ops += 0x10000;
            h += c * 0x9e3779b1u;
        }
    }
    return mix(h, ((uint64_t)ids << 40) ^ ((uint64_t)nums << 28) ^ ((uint64_t)strs << 16) ^
                      ((uint64_t)ops << 4) ^ lines ^ ((uint64_t)comments << 52));
}

static uint32_t nq_solve(uint32_t all, uint32_t cols, uint32_t d1, uint32_t d2)
{
    if (cols == all)
        return 1;
    uint32_t n = 0, avail = all & ~(cols | d1 | d2);
    while (avail) {
        uint32_t bit = avail & (0u - avail);
        avail ^= bit;
        n += nq_solve(all, cols | bit, ((d1 | bit) << 1) & all, (d2 | bit) >> 1);
    }
    return n;
}

static NOINLINE uint64_t k_nqueens(uint64_t seed)
{
    uint32_t n = 10 + (uint32_t)(seed & 0);
    uint64_t h = 0;
    uint32_t k;
    for (k = 6; k <= n; k++)
        h = mix(h, nq_solve((1u << k) - 1, 0, 0, 0));
    return h;
}

/* Conway's life on a 64x64 torus, one uint64 per row, using bit-parallel adders. */
static NOINLINE uint64_t k_life(uint64_t seed)
{
    uint64_t g[64], n[64], s = seed | 1;
    int i, gen;
    for (i = 0; i < 64; i++)
        g[i] = xs64(&s) & xs64(&s);
    for (gen = 0; gen < 400; gen++) {
        for (i = 0; i < 64; i++) {
            uint64_t up = g[(i + 63) & 63], dn = g[(i + 1) & 63], md = g[i];
            uint64_t a[8] = {rotl64(up, 1), up, rotl64(up, 63), rotl64(md, 1),
                             rotl64(md, 63), rotl64(dn, 1), dn, rotl64(dn, 63)};
            /* count neighbours into a 3-bit counter (s2 s1 s0), saturating at >= 4 via s2 */
            uint64_t s0 = 0, s1 = 0, s2 = 0;
            int j;
            for (j = 0; j < 8; j++) {
                uint64_t c0 = s0 & a[j];
                s0 ^= a[j];
                uint64_t c1 = s1 & c0;
                s1 ^= c0;
                s2 |= c1;
            }
            n[i] = ~s2 & s1 & (s0 | md); /* exactly 3, or 2 and alive */
        }
        for (i = 0; i < 64; i++)
            g[i] = n[i];
        if ((gen & 63) == 63) /* reseed a band so the board never dies out */
            g[gen & 31] ^= xs64(&s);
    }
    uint64_t h = 0;
    for (i = 0; i < 64; i++)
        h = mix(h, g[i]);
    return h;
}

/* ==================================================================================== */
/* INT                                                                                   */

#define BUF_N 65536
static uint8_t data_buf[BUF_N] ALIGN64;
static uint32_t crc_tab[256];

static void setup_data(void)
{
    uint64_t s = 0xdeadbeefcafef00dull;
    uint32_t i;
    for (i = 0; i < BUF_N; i += 8) {
        uint64_t v = xs64(&s);
        int j;
        for (j = 0; j < 8; j++)
            data_buf[i + (uint32_t)j] = (uint8_t)(v >> (8 * j));
    }
}

static void setup_crc(void)
{
    uint32_t i;
    setup_data();
    for (i = 0; i < 256; i++) {
        uint32_t c = i;
        int k;
        for (k = 0; k < 8; k++)
            c = (c & 1) ? (c >> 1) ^ 0xedb88320u : c >> 1;
        crc_tab[i] = c;
    }
}

static inline uint64_t ld64(const uint8_t *p)
{
    return (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16 | (uint64_t)p[3] << 24 |
           (uint64_t)p[4] << 32 | (uint64_t)p[5] << 40 | (uint64_t)p[6] << 48 | (uint64_t)p[7] << 56;
}

static NOINLINE uint64_t k_hash(uint64_t seed)
{
    const uint64_t P1 = 0x9e3779b185ebca87ull, P2 = 0xc2b2ae3d27d4eb4full;
    uint64_t fnv = 0xcbf29ce484222325ull ^ seed;
    uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
    uint32_t i;
    for (i = 0; i < BUF_N; i++) { /* FNV-1a, byte serial */
        fnv ^= data_buf[i];
        fnv *= 0x100000001b3ull;
    }
    for (i = 0; i < BUF_N; i += 32) { /* xxh64-style 4-lane mixing */
        v1 = rotl64(v1 + ld64(data_buf + i) * P2, 31) * P1;
        v2 = rotl64(v2 + ld64(data_buf + i + 8) * P2, 31) * P1;
        v3 = rotl64(v3 + ld64(data_buf + i + 16) * P2, 31) * P1;
        v4 = rotl64(v4 + ld64(data_buf + i + 24) * P2, 31) * P1;
    }
    uint64_t h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    return mix(h, fnv);
}

static NOINLINE uint64_t k_crc32(uint64_t seed)
{
    uint32_t c = ~(uint32_t)(seed & 0), i;
    int pass;
    for (pass = 0; pass < 2; pass++)
        for (i = 0; i < BUF_N; i++)
            c = crc_tab[(c ^ data_buf[i]) & 0xff] ^ (c >> 8);
    return ~c;
}

static NOINLINE uint64_t k_muldiv(uint64_t seed)
{
    uint64_t s = seed | 1, h = 0;
    uint32_t i;
    for (i = 0; i < 20000; i++) {
        uint64_t a = xs64(&s), b = xs64(&s);
        uint64_t d = (b >> (b & 31)) | 1;
        uint64_t q = a / d, r = a % d;
        uint32_t a32 = (uint32_t)a, d32 = (uint32_t)(b >> 40) | 1;
        uint32_t q32 = a32 / d32, r32 = a32 % d32;
        int64_t sa = (int64_t)(a >> 1) - (int64_t)(b >> 2); /* no INT64_MIN / -1 */
        int64_t sd = (int64_t)((b & 0xffff) | 1) * ((b & 0x10000) ? -1 : 1);
        int64_t sq = sa / sd, sr = sa % sd;
        /* short Euclid chain */
        uint64_t x = (a | 1) >> 20, y = (b | 1) >> 30;
        int k;
        for (k = 0; k < 4 && y; k++) {
            uint64_t t = x % y;
            x = y;
            y = t;
        }
        h = mix(h, q ^ (r << 7) ^ ((uint64_t)q32 << 32) ^ r32);
        h += (uint64_t)sq * 3 + (uint64_t)sr + x * 0x2545f4914f6cdd1dull;
    }
    return h;
}

#define SORT_N 16384
static uint32_t sort_a[SORT_N];

static void isort(uint32_t *a, int n)
{
    int i, j;
    for (i = 1; i < n; i++) {
        uint32_t v = a[i];
        for (j = i; j > 0 && a[j - 1] > v; j--)
            a[j] = a[j - 1];
        a[j] = v;
    }
}

static void qsort_u32(uint32_t *a, int n)
{
    while (n > 16) {
        uint32_t x = a[0], y = a[n / 2], z = a[n - 1], p;
        p = x < y ? (y < z ? y : (x < z ? z : x)) : (x < z ? x : (y < z ? z : y));
        int i = 0, j = n - 1;
        for (;;) {
            while (a[i] < p)
                i++;
            while (a[j] > p)
                j--;
            if (i >= j)
                break;
            uint32_t t = a[i];
            a[i] = a[j];
            a[j] = t;
            i++;
            j--;
        }
        /* recurse on the smaller half, loop on the larger */
        if (j + 1 < n - j - 1) {
            qsort_u32(a, j + 1);
            a += j + 1;
            n -= j + 1;
        } else {
            qsort_u32(a + j + 1, n - j - 1);
            n = j + 1;
        }
    }
    isort(a, n);
}

static NOINLINE uint64_t k_sort(uint64_t seed)
{
    uint32_t s = (uint32_t)seed | 1, i;
    for (i = 0; i < SORT_N; i++)
        sort_a[i] = xs32(&s) >> (i & 7); /* skewed keys, some duplicates */
    qsort_u32(sort_a, SORT_N);
    uint64_t h = 0;
    for (i = 0; i < SORT_N; i++) {
        if (i && sort_a[i - 1] > sort_a[i])
            return 0xbad;
        h += (uint64_t)sort_a[i] * (i + 1);
    }
    return h;
}

/* ==================================================================================== */
/* FP                                                                                    */

static NOINLINE uint64_t k_poly(uint64_t seed)
{
    /* Horner-evaluated Taylor series for sin, cos and exp, plus a rational atan form. */
    double acc_s = 0, acc_c = 0, acc_e = 0, acc_a = 0;
    double x0 = -3.0 + (double)(seed & 0);
    int i;
    for (i = 0; i < 20000; i++) {
        double x = x0 + i * (6.0 / 20000), x2 = x * x;
        double s = x * (1 + x2 * (-1.0 / 6 + x2 * (1.0 / 120 + x2 * (-1.0 / 5040 + x2 * (1.0 / 362880 + x2 * (-1.0 / 39916800 + x2 * (1.0 / 6227020800.0)))))));
        double c = 1 + x2 * (-0.5 + x2 * (1.0 / 24 + x2 * (-1.0 / 720 + x2 * (1.0 / 40320 + x2 * (-1.0 / 3628800 + x2 * (1.0 / 479001600.0))))));
        double e = 1 + x * (1 + x * (0.5 + x * (1.0 / 6 + x * (1.0 / 24 + x * (1.0 / 120 + x * (1.0 / 720 + x * (1.0 / 5040 + x * (1.0 / 40320))))))));
        double a = x * (15 + 4 * x2) / (15 + 9 * x2);
        acc_s += s;
        acc_c += c * s;
        acc_e += e / (1 + x2);
        acc_a += a;
    }
    return mix(mix(d2u(acc_s), d2u(acc_c)), d2u(acc_e) ^ d2u(acc_a));
}

struct body {
    double x, y, z, vx, vy, vz, m;
};

static NOINLINE uint64_t k_nbody(uint64_t seed)
{
    const double PI = 3.141592653589793, SM = 4 * PI * PI, DPY = 365.24;
    struct body b[5] = {
        {0, 0, 0, 0, 0, 0, SM},
        {4.84143144246472090e+00, -1.16032004402742839e+00, -1.03622044471123109e-01,
         1.66007664274403694e-03 * DPY, 7.69901118419740425e-03 * DPY, -6.90460016972063023e-05 * DPY,
         9.54791938424326609e-04 * SM},
        {8.34336671824457987e+00, 4.12479856412430479e+00, -4.03523417114321381e-01,
         -2.76742510726862411e-03 * DPY, 4.99852801234917238e-03 * DPY, 2.30417297573763929e-05 * DPY,
         2.85885980666130812e-04 * SM},
        {1.28943695621391310e+01, -1.51111514016986312e+01, -2.23307578892655734e-01,
         2.96460137564761618e-03 * DPY, 2.37847173959480950e-03 * DPY, -2.96589568540237556e-05 * DPY,
         4.36624404335156298e-05 * SM},
        {1.53796971148509165e+01, -2.59193146099879641e+01, 1.79258772950371181e-01,
         2.68067772490389322e-03 * DPY, 1.62824170038242295e-03 * DPY, -9.51592254519715870e-05 * DPY,
         5.15138902046611451e-05 * SM},
    };
    double dt = 0.01 + (double)(seed & 0);
    int step, i, j;
    for (step = 0; step < 10000; step++) {
        for (i = 0; i < 5; i++)
            for (j = i + 1; j < 5; j++) {
                double dx = b[i].x - b[j].x, dy = b[i].y - b[j].y, dz = b[i].z - b[j].z;
                double d2 = dx * dx + dy * dy + dz * dz;
                double mag = dt / (d2 * __builtin_sqrt(d2));
                b[i].vx -= dx * b[j].m * mag;
                b[i].vy -= dy * b[j].m * mag;
                b[i].vz -= dz * b[j].m * mag;
                b[j].vx += dx * b[i].m * mag;
                b[j].vy += dy * b[i].m * mag;
                b[j].vz += dz * b[i].m * mag;
            }
        for (i = 0; i < 5; i++) {
            b[i].x += dt * b[i].vx;
            b[i].y += dt * b[i].vy;
            b[i].z += dt * b[i].vz;
        }
    }
    double e = 0;
    for (i = 0; i < 5; i++) {
        e += 0.5 * b[i].m * (b[i].vx * b[i].vx + b[i].vy * b[i].vy + b[i].vz * b[i].vz);
        for (j = i + 1; j < 5; j++) {
            double dx = b[i].x - b[j].x, dy = b[i].y - b[j].y, dz = b[i].z - b[j].z;
            e -= b[i].m * b[j].m / __builtin_sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    return d2u(e) ^ d2u(b[1].x);
}

static NOINLINE uint64_t k_mandel(uint64_t seed)
{
    const int W = 160, H = 120, MAXIT = 200;
    uint64_t total = 0, h = 0;
    double cx0 = -2.2 + (double)(seed & 0);
    int px, py;
    for (py = 0; py < H; py++) {
        double ci = -1.2 + py * (2.4 / H);
        for (px = 0; px < W; px++) {
            double cr = cx0 + px * (3.2 / W), zr = 0, zi = 0;
            int it = 0;
            while (it < MAXIT) {
                double zr2 = zr * zr, zi2 = zi * zi;
                if (zr2 + zi2 > 4.0)
                    break;
                zi = 2 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it++;
            }
            total += (uint64_t)it;
            h = h * 31 + (uint64_t)it;
        }
    }
    return mix(total, h);
}

static float fp_a[4096], fp_b[4096];

static void setup_fp(void)
{
    uint32_t s = 0xabcdef1u, i;
    for (i = 0; i < 4096; i++) {
        fp_a[i] = (float)(xs32(&s) >> 8) * (1.0f / 16777216.0f) * 100.0f + 0.5f;
        fp_b[i] = (float)(xs32(&s) >> 8) * (1.0f / 16777216.0f) * 50.0f - 25.0f;
    }
}

/* Single precision, divide and sqrt bound: vector norms, Newton rsqrt, harmonic means. */
static NOINLINE uint64_t k_sqrtdiv(uint64_t seed)
{
    float acc0 = (float)(seed & 0), acc1 = 0, acc2 = 0;
    int pass, i;
    for (pass = 0; pass < 4; pass++)
        for (i = 0; i < 4096; i++) {
            float a = fp_a[i], b = fp_b[i] + (float)pass;
            float n = __builtin_sqrtf(a * a + b * b);
            float r = 1.0f / n; /* Newton refinement of 1/sqrt(n) from 1/n */
            float y = r * 3.0f;
            y = y * (1.5f - 0.5f * n * y * y);
            y = y * (1.5f - 0.5f * n * y * y);
            acc0 += a / n;
            acc1 += y;
            acc2 += 2.0f * a * (b < 0 ? -b : b) / (a + (b < 0 ? -b : b) + 1.0f);
        }
    return ((uint64_t)f2u(acc0) << 32 | f2u(acc1)) ^ ((uint64_t)f2u(acc2) << 16);
}

/* ==================================================================================== */
/* VECTOR (GCC vector extensions: SSE2 on x86-64, NEON on AArch64)                       */

#define VN 1024
static u8x16 vb_a[VN], vb_b[VN];
static i16x8 vw_x[VN], vw_w[VN];
static f32x4 vf_x[VN], vf_y[VN];

static void setup_vec(void)
{
    uint32_t s = 0x5eed1234u, i;
    int j;
    for (i = 0; i < VN; i++) {
        for (j = 0; j < 16; j++) {
            vb_a[i][j] = (uint8_t)xs32(&s);
            vb_b[i][j] = (uint8_t)xs32(&s);
        }
        for (j = 0; j < 8; j++) {
            vw_x[i][j] = (int16_t)(xs32(&s) & 0x3ff) - 512;
            vw_w[i][j] = (int16_t)(xs32(&s) & 0xff) - 128;
        }
        for (j = 0; j < 4; j++) {
            vf_x[i][j] = (float)(int32_t)(xs32(&s) & 0xffff) * (1.0f / 32768.0f) - 1.0f;
            vf_y[i][j] = (float)(int32_t)(xs32(&s) & 0xffff) * (1.0f / 32768.0f) - 1.0f;
        }
    }
}

static inline uint64_t fold_u8(u8x16 v)
{
    u32x4 w = (u32x4)v;
    return ((uint64_t)w[0] << 32 | w[1]) ^ ((uint64_t)w[2] << 16 | w[3]);
}

/* Byte image ops: saturating add/sub, rounding average, min/max via compare masks. */
static NOINLINE uint64_t k_vbytes(uint64_t seed)
{
    u8x16 acc = (u8x16){0} + (uint8_t)(seed & 0), one = (u8x16){0} + 1;
    int pass, i;
    for (pass = 0; pass < 24; pass++) {
        u8x16 bias = (u8x16){0} + (uint8_t)(pass * 7);
        for (i = 0; i < VN; i++) {
            u8x16 a = vb_a[i] ^ bias, b = vb_b[i];
            u8x16 s = a + b;
            s |= (u8x16)(s < a);                 /* saturating add */
            u8x16 d = (a - b) & (u8x16)(a >= b); /* saturating sub */
            u8x16 avg = (a >> 1) + (b >> 1) + ((a | b) & one);
            u8x16 mx = a ^ ((a ^ b) & (u8x16)(b > a));
            u8x16 mn = a ^ mx ^ b;
            acc += (s ^ d) + (avg ^ mn) + (mx >> 3);
            acc = (acc << 1) | (acc >> 7);
        }
    }
    return fold_u8(acc);
}

/* int16 lanes: wrapping multiply-accumulate and widening dot products into int32. */
static NOINLINE uint64_t k_vdot(uint64_t seed)
{
    i32x4 acc = (i32x4){0} + (int32_t)(seed & 0);
    i16x8 acc16 = (i16x8){0};
    int pass, i;
    for (pass = 0; pass < 16; pass++) {
        i16x8 off = (i16x8){0} + (int16_t)pass;
        for (i = 0; i < VN; i++) {
            i16x8 x = vw_x[i] + off, w = vw_w[i];
            i16x8 p = x * w;
            acc16 += p ^ (acc16 >> 3);
            i32x4 lo = __builtin_convertvector(__builtin_shufflevector(p, p, 0, 1, 2, 3), i32x4);
            i32x4 hi = __builtin_convertvector(__builtin_shufflevector(p, p, 4, 5, 6, 7), i32x4);
            acc += lo + hi;
        }
    }
    u32x4 a = (u32x4)acc, b = (u32x4)acc16;
    return mix(((uint64_t)a[0] << 32 | a[1]) ^ ((uint64_t)a[2] << 16 | a[3]),
               ((uint64_t)b[0] << 32 | b[1]) ^ ((uint64_t)b[2] << 16 | b[3]));
}

/* float32x4: SAXPY-style updates and a dot product with lane-fixed accumulation order. */
static NOINLINE uint64_t k_vsaxpy(uint64_t seed)
{
    f32x4 y[VN] ALIGN16;
    f32x4 a = (f32x4){0.5f, 0.25f, 0.75f, 0.125f}, c = (f32x4){0.5f, 0.75f, 0.25f, 0.875f};
    f32x4 dot = (f32x4){0} + (float)(seed & 0);
    int pass, i;
    for (i = 0; i < VN; i++)
        y[i] = vf_y[i];
    for (pass = 0; pass < 24; pass++) {
        for (i = 0; i < VN; i++)
            y[i] = a * vf_x[i] + c * y[i];
        for (i = 0; i < VN; i++)
            dot += y[i] * vf_x[i];
    }
    return ((uint64_t)f2u(dot[0]) << 32 | f2u(dot[1])) ^ ((uint64_t)f2u(dot[2]) << 16 | f2u(dot[3]));
}

/* Shuffles and 32-bit lane math: 4x4 transposes, byte permutes, lane-parallel hashing. */
static NOINLINE uint64_t k_vshuffle(uint64_t seed)
{
    u32x4 r0 = (u32x4){1, 2, 3, 4} + (uint32_t)(seed & 0), r1 = (u32x4){5, 6, 7, 8};
    u32x4 r2 = (u32x4){9, 10, 11, 12}, r3 = (u32x4){13, 14, 15, 16};
    const u32x4 K = (u32x4){0x9e3779b1u, 0x85ebca77u, 0xc2b2ae3du, 0x27d4eb2fu};
    /* Only permutes with a native SSE2 form (pshufd/pshuflw/pshufhw/punpck*) and a NEON
     * form (rev/zip/ext/tbl), so neither ISA falls back to scalar byte moves. */
    const u16x8 wrev = (u16x8){3, 2, 1, 0, 7, 6, 5, 4};
    const u8x16 zipl = (u8x16){0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23};
    int i;
    for (i = 0; i < 40000; i++) {
        /* transpose */
        u32x4 t0 = __builtin_shuffle(r0, r1, (u32x4){0, 4, 1, 5});
        u32x4 t1 = __builtin_shuffle(r0, r1, (u32x4){2, 6, 3, 7});
        u32x4 t2 = __builtin_shuffle(r2, r3, (u32x4){0, 4, 1, 5});
        u32x4 t3 = __builtin_shuffle(r2, r3, (u32x4){2, 6, 3, 7});
        r0 = __builtin_shuffle(t0, t2, (u32x4){0, 1, 4, 5});
        r1 = __builtin_shuffle(t0, t2, (u32x4){2, 3, 6, 7});
        r2 = __builtin_shuffle(t1, t3, (u32x4){0, 1, 4, 5});
        r3 = __builtin_shuffle(t1, t3, (u32x4){2, 3, 6, 7});
        /* lane hashing */
        r0 = (r0 ^ (r0 >> 15)) * K;
        r1 = (r1 + r0) ^ (r1 << 7);
        r2 = (u32x4)__builtin_shuffle((u16x8)(r2 ^ r1), wrev);
        r3 = (u32x4)__builtin_shuffle((u8x16)(r3 + r2), (u8x16)r1, zipl) * (u32x4){3, 5, 7, 9};
    }
    u32x4 f = r0 ^ r1 ^ (r2 + r3);
    return ((uint64_t)f[0] << 32 | f[1]) ^ ((uint64_t)f[2] << 16 | f[3]);
}

/* ==================================================================================== */
/* MATRIX                                                                                */

#define MN 128
#define MB 32
static float sm_a[MN][MN] ALIGN64, sm_b[MN][MN] ALIGN64, sm_c[MN][MN] ALIGN64;
static double dm_a[MN][MN] ALIGN64, dm_b[MN][MN] ALIGN64, dm_c[MN][MN] ALIGN64;
static int32_t im_a[MN][MN] ALIGN64, im_b[MN][MN] ALIGN64, im_c[MN][MN] ALIGN64;

static void setup_mat(void)
{
    uint32_t s = 0x13572468u;
    int i, j;
    for (i = 0; i < MN; i++)
        for (j = 0; j < MN; j++) {
            uint32_t r1 = xs32(&s), r2 = xs32(&s);
            sm_a[i][j] = (float)(int32_t)(r1 & 0xfff) * (1.0f / 2048.0f) - 1.0f;
            sm_b[i][j] = (float)(int32_t)(r2 & 0xfff) * (1.0f / 2048.0f) - 1.0f;
            dm_a[i][j] = (double)(int32_t)(r1 >> 12) * (1.0 / 524288.0) - 1.0;
            dm_b[i][j] = (double)(int32_t)(r2 >> 12) * (1.0 / 524288.0) - 1.0;
            im_a[i][j] = (int32_t)(r1 % 2001) - 1000;
            im_b[i][j] = (int32_t)(r2 % 2001) - 1000;
        }
}

/* Blocked i-k-j GEMM. For every C[i][j] the k terms are added in increasing k order,
 * whatever the blocking or vectorisation, so results are bit-identical everywhere. */
#define GEMM_BODY(T, A, B, C)                                                                \
    int ii, kk, jj, i, k, j;                                                                 \
    for (i = 0; i < MN; i++)                                                                 \
        for (j = 0; j < MN; j++)                                                             \
            C[i][j] = 0;                                                                     \
    for (kk = 0; kk < MN; kk += MB)                                                          \
        for (ii = 0; ii < MN; ii += MB)                                                      \
            for (jj = 0; jj < MN; jj += MB)                                                  \
                for (i = ii; i < ii + MB; i++)                                               \
                    for (k = kk; k < kk + MB; k++) {                                         \
                        T aik = A[i][k];                                                     \
                        for (j = jj; j < jj + MB; j++)                                       \
                            C[i][j] += aik * B[k][j];                                        \
                    }

static NOINLINE uint64_t k_sgemm(uint64_t seed)
{
    GEMM_BODY(float, sm_a, sm_b, sm_c)
    uint64_t h = seed & 0;
    for (i = 0; i < MN; i++)
        for (j = 0; j < MN; j++)
            h = h * 0x100000001b3ull + f2u(sm_c[i][j]);
    return h;
}

static NOINLINE uint64_t k_dgemm(uint64_t seed)
{
    GEMM_BODY(double, dm_a, dm_b, dm_c)
    uint64_t h = seed & 0;
    for (i = 0; i < MN; i++)
        for (j = 0; j < MN; j++)
            h = h * 0x100000001b3ull + d2u(dm_c[i][j]);
    return h;
}

static NOINLINE uint64_t k_igemm(uint64_t seed)
{
    GEMM_BODY(int32_t, im_a, im_b, im_c)
    uint64_t h = seed & 0;
    for (i = 0; i < MN; i++)
        for (j = 0; j < MN; j++)
            h = h * 0x100000001b3ull + (uint32_t)im_c[i][j];
    return h;
}

/* ==================================================================================== */
/* MEMORY                                                                                */

#define COPY_BYTES (8u << 20)
static u8x16 cp_src[COPY_BYTES / 16], cp_dst[COPY_BYTES / 16];
#define CHASE_L1 (16u << 10 >> 2)  /* 16 KiB of uint32 links */
#define CHASE_L2 (256u << 10 >> 2) /* 256 KiB */
#define CHASE_RAM (32u << 20 >> 2) /* 32 MiB */
static uint32_t ch_l1[CHASE_L1], ch_l2[CHASE_L2], ch_ram[CHASE_RAM];

static void setup_copy(void)
{
    uint32_t s = 0xc0ffee11u, i;
    for (i = 0; i < COPY_BYTES / 16; i++)
        cp_src[i] = (u8x16)((u32x4){xs32(&s), i, i * 3, i ^ 0x55aa});
}

/* Sattolo's algorithm: a single random cycle through all n slots. */
static void make_cycle(uint32_t *a, uint32_t n, uint32_t s)
{
    uint32_t i;
    for (i = 0; i < n; i++)
        a[i] = i;
    for (i = n - 1; i > 0; i--) {
        uint32_t j = xs32(&s) % i, t = a[i];
        a[i] = a[j];
        a[j] = t;
    }
}

static void setup_l1(void) { make_cycle(ch_l1, CHASE_L1, 0x1111u); }
static void setup_l2(void) { make_cycle(ch_l2, CHASE_L2, 0x2222u); }
static void setup_ram(void) { make_cycle(ch_ram, CHASE_RAM, 0x3333u); }

static NOINLINE uint64_t k_copy(uint64_t seed)
{
    uint32_t i, n = COPY_BYTES / 16;
    for (i = 0; i < n; i += 4) {
        cp_dst[i] = cp_src[i];
        cp_dst[i + 1] = cp_src[i + 1];
        cp_dst[i + 2] = cp_src[i + 2];
        cp_dst[i + 3] = cp_src[i + 3];
    }
    uint64_t h = seed & 0;
    for (i = 0; i < n; i += 4099)
        h = mix(h, fold_u8(cp_dst[i]));
    return h;
}

static inline uint64_t chase(const uint32_t *a, uint32_t steps)
{
    uint32_t p = 0, i;
    uint64_t h = 0;
    for (i = 0; i < steps; i++) {
        p = a[p];
        h += p;
    }
    return h ^ ((uint64_t)p << 40);
}

static NOINLINE uint64_t k_chase_l1(uint64_t seed) { return chase(ch_l1, 400000 + (uint32_t)(seed & 0)); }
static NOINLINE uint64_t k_chase_l2(uint64_t seed) { return chase(ch_l2, 400000 + (uint32_t)(seed & 0)); }
static NOINLINE uint64_t k_chase_ram(uint64_t seed) { return chase(ch_ram, 100000 + (uint32_t)(seed & 0)); }

/* ==================================================================================== */
/* Registry, reference values, scoring.                                                  */

enum { C_LOGIC, C_INT, C_FP, C_VECTOR, C_MATRIX, C_MEMORY, NCAT };
static const char *const cat_name[NCAT] = {"logic", "int", "fp", "vector", "matrix", "memory"};
/* Final-score weights in percent (weighted geometric mean). */
static const int cat_weight[NCAT] = {15, 25, 20, 15, 15, 10};

struct kernel {
    int cat;
    const char *name;
    void (*setup)(void);
    uint64_t (*run)(uint64_t);
    uint32_t reps;   /* repetitions in the default mode */
    uint64_t expect; /* checksum of one repetition, identical on every ISA */
    double ref_ns;   /* reference ns per repetition (score 1000) */
};

#include "reference.h"

static struct kernel kernels[] = {
    {C_LOGIC, "bitops", 0, k_bitops, 0, 0, 0},
    {C_LOGIC, "lexer", setup_lexer, k_lexer, 0, 0, 0},
    {C_LOGIC, "nqueens", 0, k_nqueens, 0, 0, 0},
    {C_LOGIC, "life", 0, k_life, 0, 0, 0},
    {C_INT, "hash", setup_data, k_hash, 0, 0, 0},
    {C_INT, "crc32", setup_crc, k_crc32, 0, 0, 0},
    {C_INT, "muldiv", 0, k_muldiv, 0, 0, 0},
    {C_INT, "sort", 0, k_sort, 0, 0, 0},
    {C_FP, "poly", 0, k_poly, 0, 0, 0},
    {C_FP, "nbody", 0, k_nbody, 0, 0, 0},
    {C_FP, "mandel", 0, k_mandel, 0, 0, 0},
    {C_FP, "sqrtdiv", setup_fp, k_sqrtdiv, 0, 0, 0},
    {C_VECTOR, "bytes", setup_vec, k_vbytes, 0, 0, 0},
    {C_VECTOR, "dot16", setup_vec, k_vdot, 0, 0, 0},
    {C_VECTOR, "saxpy", setup_vec, k_vsaxpy, 0, 0, 0},
    {C_VECTOR, "shuffle", 0, k_vshuffle, 0, 0, 0},
    {C_MATRIX, "sgemm", setup_mat, k_sgemm, 0, 0, 0},
    {C_MATRIX, "dgemm", setup_mat, k_dgemm, 0, 0, 0},
    {C_MATRIX, "igemm", setup_mat, k_igemm, 0, 0, 0},
    {C_MEMORY, "copy", setup_copy, k_copy, 0, 0, 0},
    {C_MEMORY, "chase16k", setup_l1, k_chase_l1, 0, 0, 0},
    {C_MEMORY, "chase256k", setup_l2, k_chase_l2, 0, 0, 0},
    {C_MEMORY, "chase32m", setup_ram, k_chase_ram, 0, 0, 0},
};
#define NKERN ((int)(sizeof kernels / sizeof kernels[0]))

static void load_reference(void)
{
    int i, j;
    for (i = 0; i < NKERN; i++)
        for (j = 0; j < (int)(sizeof ref_table / sizeof ref_table[0]); j++)
            if (streq(kernels[i].name, ref_table[j].name)) {
                kernels[i].reps = ref_table[j].reps;
                kernels[i].expect = ref_table[j].expect;
                kernels[i].ref_ns = ref_table[j].ref_ns;
            }
}

struct utsname_ {
    char sysname[65], nodename[65], release[65], version[65], machine[65], domain[65];
};

static void usage(void)
{
    puts_("usage: cpuscore [--tiny | --quick | --long] [--best-of N] [--only CAT[,CAT...]] [--list] [--help]\n"
          "\n"
          "Freestanding single-threaded CPU benchmark (no libc, raw syscalls, same source for\n"
          "x86-64 and AArch64). Scores are relative to a fixed reference: 1000 = the reference\n"
          "machine running the native x86-64 build. Higher is better.\n"
          "\n"
          "  --tiny        ~1/64 of the default work (for slow emulators/interpreters)\n"
          "  --quick       ~1/8 of the default work (about 0.1 s per category natively)\n"
          "  --long        4x the default work (about 2-3 s per category natively)\n"
          "  --best-of N   time every kernel N times and keep the fastest (default 1)\n"
          "  --only LIST   run only these categories: logic,int,fp,vector,matrix,memory\n"
          "  --list        list categories and kernels\n"
          "\n"
          "Final score = weighted geometric mean of category scores:\n"
          "  int 25%, fp 20%, logic 15%, vector 15%, matrix 15%, memory 10%.\n"
          "Every repetition's checksum is verified; any mismatch marks the run INVALID and the\n"
          "exit status is 1. Last line: CPUSCORE v1 arch=... final=... (machine-readable).\n");
}

static int parse_uint(const char *s, uint32_t *out)
{
    uint32_t v = 0;
    if (!*s)
        return 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9' || v > 100000000)
            return 0;
        v = v * 10 + (uint32_t)(*s - '0');
    }
    *out = v;
    return 1;
}

/* Parse "int,fp" into a category bitmask; 0 on error. */
static unsigned parse_cats(const char *s)
{
    unsigned mask = 0;
    char word[16];
    while (*s) {
        size_t n = 0;
        int c, found = 0;
        while (*s && *s != ',' && n < sizeof word - 1)
            word[n++] = *s++;
        word[n] = 0;
        if (*s == ',')
            s++;
        for (c = 0; c < NCAT; c++)
            if (streq(word, cat_name[c])) {
                mask |= 1u << c;
                found = 1;
            }
        if (!found)
            return 0;
    }
    return mask;
}

int cpuscore_main(long *sp)
{
    int argc = (int)sp[0];
    char **argv = (char **)(sp + 1);
    uint32_t num = 1, den = 1, best_of = 1;
    unsigned mask = (1u << NCAT) - 1;
    int gen = 0, i, c;
    const char *mode = "default";

    load_reference();
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (streq(a, "--tiny")) {
            num = 1, den = 64, mode = "tiny";
        } else if (streq(a, "--quick")) {
            num = 1, den = 8, mode = "quick";
        } else if (streq(a, "--long")) {
            num = 4, den = 1, mode = "long";
        } else if (streq(a, "--best-of") && i + 1 < argc) {
            if (!parse_uint(argv[++i], &best_of) || best_of == 0)
                goto bad;
        } else if (streq(a, "--only") && i + 1 < argc) {
            if (!(mask = parse_cats(argv[++i])))
                goto bad;
        } else if (streq(a, "--gen-reference")) {
            gen = 1;
        } else if (streq(a, "--list")) {
            for (c = 0; c < NCAT; c++) {
                int k;
                put_sl(cat_name[c], 8);
                put_u((uint64_t)cat_weight[c], 3);
                puts_("%  ");
                for (k = 0; k < NKERN; k++)
                    if (kernels[k].cat == c) {
                        puts_(kernels[k].name);
                        putch(' ');
                    }
                putch('\n');
            }
            flush();
            return 0;
        } else if (streq(a, "--help") || streq(a, "-h")) {
            usage();
            flush();
            return 0;
        } else {
        bad:
            puts_("cpuscore: bad argument: ");
            puts_(a);
            puts_("\n\n");
            usage();
            flush();
            return 2;
        }
    }

    struct utsname_ u;
    for (i = 0; i < (int)sizeof u; i++)
        ((char *)&u)[i] = 0;
    sys3(SYS_UNAME, (long)&u, 0, 0);

    puts_("cpuscore v1  build=" CPUSCORE_ARCH "  mode=");
    puts_(mode);
    if (best_of > 1) {
        puts_("  best-of=");
        put_u(best_of, 0);
    }
    puts_("  kernel=");
    puts_(u.sysname);
    putch(' ');
    puts_(u.release);
    putch(' ');
    puts_(u.machine);
    puts_("\n(1000 = reference machine, native x86-64 build; higher is better)\n\n");
    puts_("category  kernel       reps   time ms      us/rep    score  check\n");
    puts_("--------  ----------  -----  --------  ----------  -------  -----\n");
    flush();

    double cat_score[NCAT];
    int cat_ok[NCAT], cat_n[NCAT], all_ok = 1;
    double cat_ms[NCAT];
    for (c = 0; c < NCAT; c++) {
        double logsum = 0;
        int k;
        cat_score[c] = 0;
        cat_ok[c] = 1;
        cat_n[c] = 0;
        cat_ms[c] = 0;
        if (!(mask & (1u << c)))
            continue;
        int shown = 0;
        for (k = 0; k < NKERN; k++) {
            struct kernel *kn = &kernels[k];
            if (kn->cat != c)
                continue;
            uint32_t reps = (kn->reps ? kn->reps : 10) * num / den;
            if (reps == 0)
                reps = 1;
            if (kn->setup)
                kn->setup();
            uint64_t first = 0, best = ~0ull;
            int ok = 1;
            uint32_t b, r;
            for (b = 0; b < best_of; b++) {
                uint64_t t0 = now_ns();
                for (r = 0; r < reps; r++) {
                    uint64_t seed = 0x5eedull;
                    __asm__ volatile("" : "+r"(seed));
                    uint64_t cs = kn->run(seed);
                    if (b == 0 && r == 0)
                        first = cs;
                    else if (cs != first)
                        ok = 0;
                }
                uint64_t dt = now_ns() - t0;
                if (dt < best)
                    best = dt;
                cat_ms[c] += (double)dt / 1e6;
            }
            if (!gen && first != kn->expect)
                ok = 0;
            if (best == 0)
                best = 1;
            double per = (double)best / reps;
            double score = kn->ref_ns > 0 ? kn->ref_ns / per * 1000.0 : 1000.0;
            logsum += ln_(score);
            cat_n[c]++;
            if (!ok)
                cat_ok[c] = 0;
            if (gen) {
                /* aim for ~0.15 s of work per kernel in the default mode */
                uint64_t want = (uint64_t)(150e6 / per), mag = 1;
                while (want >= 100 * mag)
                    mag *= 10;
                want = (want + mag / 2) / mag * mag; /* two significant digits */
                if (want < 1)
                    want = 1;
                puts_("    {\"");
                puts_(kn->name);
                puts_("\", ");
                put_u(want, 0);
                puts_(", 0x");
                put_hex(first, 16);
                puts_("ull, ");
                put_f(per, 1, 0);
                puts_("},\n");
                flush();
                continue;
            }
            put_sl(shown++ ? "" : cat_name[c], 10);
            put_sl(kn->name, 10);
            put_u(reps, 7);
            put_f((double)best / 1e6, 1, 10);
            put_f(per / 1e3, 1, 12);
            put_u((uint64_t)(score + 0.5), 9);
            puts_(ok ? "  PASS\n" : "  FAIL\n");
            if (!ok) {
                puts_("          ^ checksum ");
                put_hex(first, 16);
                puts_(", expected ");
                put_hex(kn->expect, 16);
                puts_("\n");
            }
            flush();
        }
        if (cat_n[c])
            cat_score[c] = exp_(logsum / cat_n[c]);
        if (!cat_ok[c])
            all_ok = 0;
    }
    if (gen)
        return 0;

    puts_("\ncategory  weight    score  check\n");
    puts_("--------  ------  -------  -----\n");
    double wlog = 0, wsum = 0;
    int full = 1;
    for (c = 0; c < NCAT; c++) {
        if (!cat_n[c]) {
            full = 0;
            continue;
        }
        put_sl(cat_name[c], 8);
        put_u((uint64_t)cat_weight[c], 7);
        putch('%');
        put_u((uint64_t)(cat_score[c] + 0.5), 8);
        puts_(cat_ok[c] ? "  PASS\n" : "  FAIL\n");
        wlog += cat_weight[c] * ln_(cat_score[c]);
        wsum += cat_weight[c];
    }
    double final = wsum > 0 ? exp_(wlog / wsum) : 0;
    puts_("\nFINAL SCORE: ");
    if (!all_ok)
        puts_("INVALID (checksum failure)");
    else {
        put_u((uint64_t)(final + 0.5), 0);
        if (!full)
            puts_("  (partial: only the selected categories)");
    }
    puts_("\n\nCPUSCORE v1 arch=" CPUSCORE_ARCH " mode=");
    puts_(mode);
    puts_(" final=");
    if (all_ok)
        put_u((uint64_t)(final + 0.5), 0);
    else
        puts_("INVALID");
    for (c = 0; c < NCAT; c++) {
        putch(' ');
        puts_(cat_name[c]);
        putch('=');
        if (cat_n[c])
            put_u((uint64_t)(cat_score[c] + 0.5), 0);
        else
            putch('-');
    }
    puts_(all_ok ? " valid=1\n" : " valid=0\n");
    flush();
    return all_ok ? 0 : 1;
}
