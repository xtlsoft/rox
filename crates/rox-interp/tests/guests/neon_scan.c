// Freestanding NEON string-scan / dot-product fixture for the T0 differential test.
//
// Built with -nostdlib like the other e2e guests, so it exercises only rox-interp: there is no
// glibc startup. It deliberately covers the instruction classes added for ld.so's strlen and for
// ML-style code: LD1 multiple structures (including post-index and four-register forms), CMEQ
// (register and zero), SHRN, TBL/TBX, SDOT/UDOT, SQDMULH/SQRDMULH, SSHLL/USHLL, CNT/ADDV, MVNI
// and ST1. Output is deterministic hex; the differential test requires byte-identical output
// under qemu-aarch64.
#include <arm_neon.h>
#include <stdint.h>

typedef long i64;
typedef unsigned long u64;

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

// Initialized data keeps the ELF's RW LOAD segment non-empty (the loader rejects a zero-size
// segment whose file offset is past EOF).
static volatile u64 sink = 0x5a5a5a5a;
static char out[1024];
static unsigned out_len;

static void emit_char(char c) {
    if (out_len < sizeof(out)) out[out_len++] = c;
}

static void emit_text(const char *s) {
    while (*s) emit_char(*s++);
}

static void emit_hex(u64 value, unsigned digits) {
    static const char hex[] = "0123456789abcdef";
    for (unsigned i = 0; i < digits; i++) {
        unsigned shift = (digits - 1 - i) * 4;
        emit_char(hex[(value >> shift) & 0xf]);
    }
}

static void emit_dec(unsigned value) {
    char digits[12];
    unsigned n = 0;
    do {
        digits[n++] = (char)('0' + value % 10);
        value /= 10;
    } while (value);
    while (n) emit_char(digits[--n]);
}

static void emit_line(const char *label, u64 value, unsigned digits) {
    emit_text(label);
    emit_char(' ');
    emit_hex(value, digits);
    emit_char('\n');
}

static void flush_and_exit(void) {
    sys_call3(64, 1, (i64)out, (i64)out_len);
    sys_exit(0);
}

static const uint8_t text[] = {
    't','h','e',' ','q','u','i','c','k',' ','b','r','o','w','n',0,
    'f','o','x',' ','j','u','m','p','s',' ','o','v','e','r',0,
    'l','a','z','y',' ','d','o','g','s',' ','a','n','d',' ','r','u','n','s',
    ' ','o','n',' ','a','n','d',' ','o','n',' ','a','n','d',' ','o','n','.',
};
static const int8_t signed_a[16] = {1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16};
static const int8_t signed_b[16] = {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10, -11, 12, -13, 14, -15, 16};
static const uint8_t unsigned_a[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
static const uint8_t unsigned_b[16] = {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
static const int16_t half_a[8] = {1000, -2000, 3000, -4000, 5000, -6000, 7000, -8000};
static const int16_t half_b[8] = {-32768, 32767, 1234, -1234, 30000, -30000, 7, -7};

// strlen-style zero scan: LD1, CMEQ, SHRN, DUP.
static u64 scan_zero(const uint8_t *p, unsigned n) {
    u64 acc = 0;
    for (unsigned i = 0; i + 16 <= n; i += 16) {
        uint8x16_t d = vld1q_u8(p + i);
        uint8x16_t m = vceqq_u8(d, vdupq_n_u8(0));
        uint16x8_t m16 = vreinterpretq_u16_u8(m);
        uint8x8_t m8 = vshrn_n_u16(m16, 4);
        acc += vget_lane_u64(vreinterpret_u64_u8(m8), 0);
    }
    return acc;
}

// Explicit post-index LD1 (the form ld.so emits).
static uint8x16_t ld1_post(const uint8_t **pp) {
    uint8x16_t v;
    const uint8_t *p = *pp;
    __asm__ volatile("ld1 {%0.16b}, [%1], #16" : "=w"(v), "+r"(p) :: "memory");
    *pp = p;
    return v;
}

static unsigned dot_signed(void) {
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, vld1q_s8(signed_a), vld1q_s8(signed_b));
    return (unsigned)vaddvq_s32(acc);
}

static unsigned dot_unsigned(void) {
    uint32x4_t acc = vdupq_n_u32(0);
    acc = vdotq_u32(acc, vld1q_u8(unsigned_a), vld1q_u8(unsigned_b));
    return vaddvq_u32(acc);
}

static u64 tbl_lookup(void) {
    uint8x16_t idx = vld1q_u8(text);
    uint8x16x2_t table = {{vdupq_n_u8(0x11), vdupq_n_u8(0x22)}};
    uint8x16_t r = vqtbl2q_u8(table, idx);
    uint8x16_t back = vqtbx2q_u8(vdupq_n_u8(0x33), table, idx);
    return vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(r)), 0)
         ^ vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(back)), 0);
}

static int qrdmulh_sum(void) {
    int16x8_t r = vqrdmulhq_s16(vld1q_s16(half_a), vld1q_s16(half_b));
    int lo = vaddvq_s32(vmovl_s16(vget_low_s16(r)));
    int hi = vaddvq_s32(vmovl_s16(vget_high_s16(r)));
    return lo + hi;
}

static int qdmulh_sum(void) {
    int16x8_t r = vqdmulhq_s16(vld1q_s16(half_a), vld1q_s16(half_b));
    int lo = vaddvq_s32(vmovl_s16(vget_low_s16(r)));
    int hi = vaddvq_s32(vmovl_s16(vget_high_s16(r)));
    return lo + hi;
}

static unsigned mvni_value(void) {
    uint32x4_t v;
    __asm__ volatile("mvni %0.4s, #0x12, lsl #8" : "=w"(v));
    return vgetq_lane_u32(v, 0);
}

static int widen_sum(void) {
    int16x8_t s = vshll_n_s8(vld1_s8(signed_a), 3);
    uint16x8_t u = vshll_n_u8(vld1_u8(unsigned_a), 5);
    return vaddvq_s16(s) + (int)vaddvq_u16(u);
}

static unsigned cnt_addv(void) {
    uint8x16_t d = vld1q_u8(text);
    return vaddvq_u8(vcntq_u8(d));
}

// Four-register LD1 followed by an ST1 round trip.
static unsigned structure_roundtrip(void) {
    uint8x16x4_t q = vld1q_u8_x4(text);
    uint8_t scratch[64];
    vst1q_u8(scratch, q.val[0]);
    vst1q_u8(scratch + 16, q.val[1]);
    vst1q_u8(scratch + 32, q.val[2]);
    vst1q_u8(scratch + 48, q.val[3]);
    return vaddvq_u8(vld1q_u8(scratch));
}

void _start(void) {
    const uint8_t *p = text;
    uint8x16_t post = ld1_post(&p);
    emit_line("scan", scan_zero(text, sizeof(text)) >> 32, 8);
    emit_line("post", vaddvq_u8(post), 8);
    emit_text("dot ");
    emit_dec(dot_signed());
    emit_char(' ');
    emit_dec(dot_unsigned());
    emit_char('\n');
    emit_line("tbl", tbl_lookup(), 16);
    emit_text("mul ");
    emit_dec((unsigned)qrdmulh_sum());
    emit_char(' ');
    emit_dec((unsigned)qdmulh_sum());
    emit_char('\n');
    emit_line("mvni", mvni_value(), 8);
    emit_text("widen ");
    emit_dec((unsigned)widen_sum());
    emit_char('\n');
    emit_line("cnt", cnt_addv(), 8);
    emit_line("struct", structure_roundtrip(), 8);
    sink = ~sink;
    flush_and_exit();
}
