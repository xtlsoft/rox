// Advanced SIMD integer and optional-feature differential fixture.
//
// Every encoding of the T0 integer slice that the earlier fixtures did not cover: the
// saturating and halving three-same families, the two-register miscellaneous group, the
// widening and narrowing long forms, shifts by immediate, across lanes, vector x indexed
// element, DUP/MOV from lane, the floating-point by-element and reduction forms, plus the
// FEAT_FCMA, FEAT_FRINTTS and FEAT_BF16 additions. qemu-aarch64 is the reference; the e2e
// sweep compares both runs byte for byte. Each case prints the destination vector plus FPSR,
// so FPSR.QC saturation and the FP exceptions are compared as well.
//
// The words were produced by aarch64-linux-gnu-as 2.42 from the mnemonic beside them. X1 is
// preloaded with a constant so the DUP (general) forms are deterministic.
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

static void put_hex(u64 v, int digits) {
    char buf[17];
    for (int i = digits - 1; i >= 0; i--) {
        buf[i] = "0123456789abcdef"[v & 15];
        v >>= 4;
    }
    sys3(64, 1, (i64)buf, digits);
}

struct vec { u64 lo, hi; };
const u64 g1_value = 0xdeadbeeffeedf00dULL;
static u32 exec(u32 word, struct vec *v0, struct vec *v1, struct vec *v2, const u64 *g1) {
    u32 fpsr = 0;
    switch (word) {
    case 0x4e220c20u: /* sqadd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e220c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e620c20u: /* sqadd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e620c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea20c20u: /* sqadd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea20c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e220c20u: /* uqadd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e220c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e620c20u: /* uqadd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e620c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea20c20u: /* uqadd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea20c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e222c20u: /* sqsub v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e222c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e622c20u: /* sqsub v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e622c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea22c20u: /* sqsub v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea22c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e222c20u: /* uqsub v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e222c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e622c20u: /* uqsub v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e622c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea22c20u: /* uqsub v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea22c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e220420u: /* shadd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e220420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e620420u: /* shadd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e620420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea20420u: /* shadd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea20420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e220420u: /* uhadd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e220420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e620420u: /* uhadd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e620420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea20420u: /* uhadd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea20420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e222420u: /* shsub v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e222420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e622420u: /* shsub v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e622420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea22420u: /* shsub v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea22420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e222420u: /* uhsub v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e222420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e622420u: /* uhsub v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e622420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea22420u: /* uhsub v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea22420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e221420u: /* srhadd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e221420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e621420u: /* srhadd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e621420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea21420u: /* srhadd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea21420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e221420u: /* urhadd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e221420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e621420u: /* urhadd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e621420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea21420u: /* urhadd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea21420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e226420u: /* smax v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e226420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e626420u: /* smax v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e626420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea26420u: /* smax v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea26420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e226420u: /* umax v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e226420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e626420u: /* umax v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e626420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea26420u: /* umax v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea26420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e226c20u: /* smin v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e226c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e626c20u: /* smin v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e626c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea26c20u: /* smin v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea26c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e226c20u: /* umin v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e226c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e626c20u: /* umin v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e626c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea26c20u: /* umin v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea26c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e227420u: /* sabd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e227420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e627420u: /* sabd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e627420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea27420u: /* sabd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea27420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e227420u: /* uabd v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e227420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e627420u: /* uabd v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e627420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea27420u: /* uabd v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea27420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e227c20u: /* saba v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e227c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e627c20u: /* saba v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e627c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea27c20u: /* saba v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea27c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e227c20u: /* uaba v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e227c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e627c20u: /* uaba v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e627c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea27c20u: /* uaba v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea27c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f097420u: /* sqshl v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f097420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e224c20u: /* sqshl v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e224c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f117420u: /* sqshl v0.8h, v1.8h, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f117420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e624c20u: /* sqshl v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e624c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f217420u: /* sqshl v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f217420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea24c20u: /* sqshl v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea24c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f097420u: /* uqshl v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f097420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e224c20u: /* uqshl v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e224c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f117420u: /* uqshl v0.8h, v1.8h, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f117420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e624c20u: /* uqshl v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e624c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f217420u: /* uqshl v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f217420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea24c20u: /* uqshl v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea24c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e225420u: /* srshl v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e225420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e625420u: /* srshl v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e625420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea25420u: /* srshl v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea25420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e225420u: /* urshl v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e225420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e625420u: /* urshl v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e625420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea25420u: /* urshl v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea25420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e225c20u: /* sqrshl v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e225c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e625c20u: /* sqrshl v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e625c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea25c20u: /* sqrshl v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea25c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e225c20u: /* uqrshl v0.16b, v1.16b, v2.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e225c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e625c20u: /* uqrshl v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e625c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea25c20u: /* uqrshl v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea25c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ee20c20u: /* sqadd d0, d1, d2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ee20c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ee22c20u: /* sqsub d0, d1, d2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ee22c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7ee20c20u: /* uqadd d0, d1, d2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7ee20c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7ee22c20u: /* uqsub d0, d1, d2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7ee22c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5f417420u: /* sqshl d0, d1, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5f417420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ee07820u: /* sqabs d0, d1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ee07820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7ee07820u: /* sqneg d0, d1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7ee07820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ee0b820u: /* abs d0, d1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ee0b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7ee0b820u: /* neg d0, d1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7ee0b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ee03820u: /* suqadd d0, d1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ee03820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7ee03820u: /* usqadd d0, d1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7ee03820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e20b820u: /* abs v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e20b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e60b820u: /* abs v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e60b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea0b820u: /* abs v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea0b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ee0b820u: /* abs v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ee0b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e20b820u: /* neg v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e20b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e60b820u: /* neg v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e60b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea0b820u: /* neg v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea0b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ee0b820u: /* neg v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ee0b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e205820u: /* mvn v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e205820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e605820u: /* rbit v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e605820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e201820u: /* rev16 v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e201820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e200820u: /* rev32 v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e200820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e600820u: /* rev32 v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e600820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e200820u: /* rev64 v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e200820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e600820u: /* rev64 v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e600820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea00820u: /* rev64 v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea00820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e204820u: /* clz v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e204820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e604820u: /* clz v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e604820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea04820u: /* clz v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea04820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e204820u: /* cls v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e204820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e604820u: /* cls v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e604820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea04820u: /* cls v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea04820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e207820u: /* sqabs v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e207820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e607820u: /* sqabs v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e607820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea07820u: /* sqabs v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea07820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ee07820u: /* sqabs v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ee07820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e207820u: /* sqneg v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e207820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e607820u: /* sqneg v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e607820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea07820u: /* sqneg v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea07820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ee07820u: /* sqneg v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ee07820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e203820u: /* suqadd v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e203820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e603820u: /* suqadd v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e603820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea03820u: /* suqadd v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea03820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ee03820u: /* suqadd v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ee03820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e203820u: /* usqadd v0.16b, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e203820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e603820u: /* usqadd v0.8h, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e603820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ea03820u: /* usqadd v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ea03820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ee03820u: /* usqadd v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ee03820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e212820u: /* xtn v0.8b, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e212820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e612820u: /* xtn v0.4h, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e612820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0ea12820u: /* xtn v0.2s, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0ea12820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e214820u: /* sqxtn v0.8b, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e214820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e614820u: /* sqxtn v0.4h, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e614820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0ea14820u: /* sqxtn v0.2s, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0ea14820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e214820u: /* uqxtn v0.8b, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e214820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e614820u: /* uqxtn v0.4h, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e614820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2ea14820u: /* uqxtn v0.2s, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2ea14820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e212820u: /* sqxtun v0.8b, v1.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e212820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e612820u: /* sqxtun v0.4h, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e612820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2ea12820u: /* sqxtun v0.2s, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2ea12820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e621020u: /* saddw v0.4s, v1.4s, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e621020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e621020u: /* uaddw v0.4s, v1.4s, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e621020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e623020u: /* ssubw v0.4s, v1.4s, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e623020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e623020u: /* usubw v0.4s, v1.4s, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e623020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e627020u: /* sabdl v0.4s, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e627020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e627020u: /* uabdl v0.4s, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e627020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e62d020u: /* sqdmull v0.4s, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e62d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f42b020u: /* sqdmull v0.4s, v1.4h, v2.h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f42b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f72b020u: /* sqdmull v0.4s, v1.4h, v2.h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f72b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f72b820u: /* sqdmull v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f72b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f82b020u: /* sqdmull2 v0.2d, v1.4s, v2.s[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f82b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa2b020u: /* sqdmull2 v0.2d, v1.4s, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa2b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa2b820u: /* sqdmull2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa2b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f42b020u: /* sqdmull2 v0.4s, v1.8h, v2.h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f42b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f72b020u: /* sqdmull2 v0.4s, v1.8h, v2.h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f72b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f72b820u: /* sqdmull2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f72b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e629020u: /* sqdmlal v0.4s, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e629020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f423020u: /* sqdmlal v0.4s, v1.4h, v2.h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f423020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f723020u: /* sqdmlal v0.4s, v1.4h, v2.h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f723020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f723820u: /* sqdmlal v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f723820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f823020u: /* sqdmlal2 v0.2d, v1.4s, v2.s[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f823020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa23020u: /* sqdmlal2 v0.2d, v1.4s, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa23020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa23820u: /* sqdmlal2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa23820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f423020u: /* sqdmlal2 v0.4s, v1.8h, v2.h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f423020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f723020u: /* sqdmlal2 v0.4s, v1.8h, v2.h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f723020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f723820u: /* sqdmlal2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f723820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e62b020u: /* sqdmlsl v0.4s, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e62b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f427020u: /* sqdmlsl v0.4s, v1.4h, v2.h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f427020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f727020u: /* sqdmlsl v0.4s, v1.4h, v2.h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f727020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f727820u: /* sqdmlsl v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f727820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f827020u: /* sqdmlsl2 v0.2d, v1.4s, v2.s[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f827020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa27020u: /* sqdmlsl2 v0.2d, v1.4s, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa27020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa27820u: /* sqdmlsl2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa27820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f427020u: /* sqdmlsl2 v0.4s, v1.8h, v2.h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f427020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f727020u: /* sqdmlsl2 v0.4s, v1.8h, v2.h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f727020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f727820u: /* sqdmlsl2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f727820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e624020u: /* addhn v0.4h, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e624020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e624020u: /* raddhn v0.4h, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e624020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e626020u: /* subhn v0.4h, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e626020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e626020u: /* rsubhn v0.4h, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e626020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ea29020u: /* sqdmlal d0, s1, s2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ea29020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5fa13020u: /* sqdmlal d0, s1, v1.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5fa13020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ea2d020u: /* sqdmull d0, s1, s2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ea2d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5fa1b020u: /* sqdmull d0, s1, v1.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5fa1b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ea2b020u: /* sqdmlsl d0, s1, s2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ea2b020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5fa17020u: /* sqdmlsl d0, s1, v1.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5fa17020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e22e020u: /* pmull v0.8h, v1.8b, v2.8b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e22e020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f0f1420u: /* ssra v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f0f1420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f3f1420u: /* ssra v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f3f1420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f0f1420u: /* usra v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f0f1420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f3f1420u: /* usra v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f3f1420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f0f2420u: /* srshr v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f0f2420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f3f2420u: /* srshr v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f3f2420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f0f2420u: /* urshr v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f0f2420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f3f2420u: /* urshr v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f3f2420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f0f3420u: /* srsra v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f0f3420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f3f3420u: /* srsra v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f3f3420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f0f3420u: /* ursra v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f0f3420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f3f3420u: /* ursra v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f3f3420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f096420u: /* sqshlu v0.16b, v1.16b, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f096420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f216420u: /* sqshlu v0.4s, v1.4s, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f216420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5f7f1420u: /* ssra d0, d1, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5f7f1420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7f416420u: /* sqshlu d0, d1, #1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7f416420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e30a820u: /* smaxv b0, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e30a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4eb0a820u: /* smaxv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4eb0a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e30a820u: /* umaxv b0, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e30a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6eb0a820u: /* umaxv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6eb0a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e31a820u: /* sminv b0, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e31a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4eb1a820u: /* sminv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4eb1a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e31a820u: /* uminv b0, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e31a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6eb1a820u: /* uminv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6eb1a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e303820u: /* saddlv h0, v1.16b */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e303820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6eb03820u: /* uaddlv d0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6eb03820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5ef1b820u: /* addp d0, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5ef1b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f728820u: /* mul v0.8h, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f728820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa28820u: /* mul v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa28820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f720820u: /* mla v0.8h, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f720820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6fa20820u: /* mla v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6fa20820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f724820u: /* mls v0.8h, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f724820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6fa24820u: /* mls v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6fa24820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f72c820u: /* sqdmulh v0.8h, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f72c820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa2c820u: /* sqdmulh v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa2c820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f72d820u: /* sqrdmulh v0.8h, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f72d820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa2d820u: /* sqrdmulh v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa2d820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f72a820u: /* smull v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f72a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f72a820u: /* smull2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f72a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0fa2a820u: /* smull v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0fa2a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa2a820u: /* smull2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa2a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f72a820u: /* umull v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f72a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f72a820u: /* umull2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f72a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2fa2a820u: /* umull v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2fa2a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6fa2a820u: /* umull2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6fa2a820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f722820u: /* smlal v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f722820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f722820u: /* smlal2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f722820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0fa22820u: /* smlal v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0fa22820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa22820u: /* smlal2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa22820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f722820u: /* umlal v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f722820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f722820u: /* umlal2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f722820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2fa22820u: /* umlal v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2fa22820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6fa22820u: /* umlal2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6fa22820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f726820u: /* smlsl v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f726820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f726820u: /* smlsl2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f726820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0fa26820u: /* smlsl v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0fa26820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa26820u: /* smlsl2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa26820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f726820u: /* umlsl v0.4s, v1.4h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f726820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f726820u: /* umlsl2 v0.4s, v1.8h, v2.h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f726820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2fa26820u: /* umlsl v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2fa26820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6fa26820u: /* umlsl2 v0.2d, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6fa26820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0fa2b820u: /* sqdmull v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0fa2b820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0fa23820u: /* sqdmlal v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0fa23820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0fa27820u: /* sqdmlsl v0.2d, v1.2s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0fa27820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5fa2c020u: /* sqdmulh s0, s1, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5fa2c020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e010420u: /* dup v0.16b, v1.16b[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e010420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e1f0420u: /* dup v0.16b, v1.16b[15] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e1f0420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e010c20u: /* dup v0.16b, w1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e010c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e020420u: /* dup v0.8h, v1.8h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e020420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e1e0420u: /* dup v0.8h, v1.8h[7] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e1e0420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e020c20u: /* dup v0.8h, w1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e020c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e040420u: /* dup v0.4s, v1.4s[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e040420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e1c0420u: /* dup v0.4s, v1.4s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e1c0420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e040c20u: /* dup v0.4s, w1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e040c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e080420u: /* dup v0.2d, v1.2d[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e080420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e180420u: /* dup v0.2d, v1.2d[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e180420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e080c20u: /* dup v0.2d, x1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e080c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5e030420u: /* mov b0, v1.b[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5e030420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5e060420u: /* mov h0, v1.h[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5e060420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5e0c0420u: /* mov s0, v1.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5e0c0420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x5e180420u: /* mov d0, v1.d[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x5e180420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa21820u: /* fmla v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa21820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fc21820u: /* fmla v0.2d, v1.2d, v2.d[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fc21820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa25820u: /* fmls v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa25820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fc25820u: /* fmls v0.2d, v1.2d, v2.d[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fc25820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4fa29820u: /* fmul v0.4s, v1.4s, v2.s[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4fa29820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e30c820u: /* fmaxnmv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e30c820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6eb0c820u: /* fminnmv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6eb0c820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e30f820u: /* fmaxv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e30f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6eb0f820u: /* fminv s0, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6eb0f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e82c420u: /* fcmla v0.4s, v1.4s, v2.4s, #0 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e82c420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e82cc20u: /* fcmla v0.4s, v1.4s, v2.4s, #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e82cc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e82d420u: /* fcmla v0.4s, v1.4s, v2.4s, #180 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e82d420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e82dc20u: /* fcmla v0.4s, v1.4s, v2.4s, #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e82dc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e82e420u: /* fcadd v0.4s, v1.4s, v2.4s, #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e82e420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e82f420u: /* fcadd v0.4s, v1.4s, v2.4s, #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e82f420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ec2c420u: /* fcmla v0.2d, v1.2d, v2.2d, #0 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ec2c420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ec2d420u: /* fcmla v0.2d, v1.2d, v2.2d, #180 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ec2d420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ec2e420u: /* fcadd v0.2d, v1.2d, v2.2d, #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ec2e420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6ec2f420u: /* fcadd v0.2d, v1.2d, v2.2d, #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6ec2f420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f827020u: /* fcmla v0.4s, v1.4s, v2.s[0], #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f827020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f827820u: /* fcmla v0.4s, v1.4s, v2.s[1], #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f827820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e21e820u: /* frint32z v0.2s, v1.2s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e21e820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e21e820u: /* frint32x v0.2s, v1.2s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e21e820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0e21f820u: /* frint64z v0.2s, v1.2s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0e21f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e21f820u: /* frint64x v0.2s, v1.2s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e21f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e21e820u: /* frint32z v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e21e820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e21e820u: /* frint32x v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e21e820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e21f820u: /* frint64z v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e21f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e21f820u: /* frint64x v0.4s, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e21f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4e61e820u: /* frint32z v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4e61e820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e61f820u: /* frint64x v0.2d, v1.2d */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e61f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x1e634020u: /* bfcvt h0, s1 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x1e634020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0ea16820u: /* bfcvtn v0.4h, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0ea16820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4ea16820u: /* bfcvtn2 v0.8h, v1.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4ea16820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42fc20u: /* bfdot v0.4s, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42fc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e42fc20u: /* bfdot v0.2s, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e42fc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f42f020u: /* bfdot v0.4s, v1.8h, v2.2h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f42f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f62f020u: /* bfdot v0.4s, v1.8h, v2.2h[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f62f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f42f820u: /* bfdot v0.4s, v1.8h, v2.2h[2] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f42f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x4f62f820u: /* bfdot v0.4s, v1.8h, v2.2h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x4f62f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f42f020u: /* bfdot v0.2s, v1.4h, v2.2h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f42f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f62f020u: /* bfdot v0.2s, v1.4h, v2.2h[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f62f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f42f820u: /* bfdot v0.2s, v1.4h, v2.2h[2] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f42f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x0f62f820u: /* bfdot v0.2s, v1.4h, v2.2h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x0f62f820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42ec20u: /* bfmmla v0.4s, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42ec20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e428420u: /* sqrdmlah v0.4h, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e428420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e428420u: /* sqrdmlah v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e428420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e828420u: /* sqrdmlah v0.2s, v1.2s, v2.2s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e828420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e828420u: /* sqrdmlah v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e828420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e428c20u: /* sqrdmlsh v0.4h, v1.4h, v2.4h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e428c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e428c20u: /* sqrdmlsh v0.8h, v1.8h, v2.8h */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e428c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e828c20u: /* sqrdmlsh v0.2s, v1.2s, v2.2s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e828c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e828c20u: /* sqrdmlsh v0.4s, v1.4s, v2.4s */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e828c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7e428420u: /* sqrdmlah h0, h1, h2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7e428420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7e828420u: /* sqrdmlah s0, s1, s2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7e828420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7e428c20u: /* sqrdmlsh h0, h1, h2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7e428c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7e828c20u: /* sqrdmlsh s0, s1, s2 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7e828c20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f42d020u: /* sqrdmlah v0.4h, v1.4h, v2.h[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f42d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f72d020u: /* sqrdmlah v0.8h, v1.8h, v2.h[3] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f72d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2fa2d020u: /* sqrdmlah v0.2s, v1.2s, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2fa2d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f82d020u: /* sqrdmlah v0.4s, v1.4s, v2.s[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f82d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f52f020u: /* sqrdmlsh v0.4h, v1.4h, v2.h[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f52f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f62f020u: /* sqrdmlsh v0.8h, v1.8h, v2.h[2] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f62f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f82f020u: /* sqrdmlsh v0.2s, v1.2s, v2.s[0] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f82f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6fa2f020u: /* sqrdmlsh v0.4s, v1.4s, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6fa2f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7f52d020u: /* sqrdmlah h0, h1, v2.h[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7f52d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7fa2d020u: /* sqrdmlah s0, s1, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7fa2d020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7f52f020u: /* sqrdmlsh h0, h1, v2.h[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7f52f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x7fa2f020u: /* sqrdmlsh s0, s1, v2.s[1] */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x7fa2f020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e42c420u: /* fcmla v0.4h, v1.4h, v2.4h, #0 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e42c420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e42cc20u: /* fcmla v0.4h, v1.4h, v2.4h, #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e42cc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e42d420u: /* fcmla v0.4h, v1.4h, v2.4h, #180 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e42d420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e42dc20u: /* fcmla v0.4h, v1.4h, v2.4h, #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e42dc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42c420u: /* fcmla v0.8h, v1.8h, v2.8h, #0 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42c420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42cc20u: /* fcmla v0.8h, v1.8h, v2.8h, #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42cc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42d420u: /* fcmla v0.8h, v1.8h, v2.8h, #180 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42d420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42dc20u: /* fcmla v0.8h, v1.8h, v2.8h, #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42dc20\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e42e420u: /* fcadd v0.4h, v1.4h, v2.4h, #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e42e420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2e42f420u: /* fcadd v0.4h, v1.4h, v2.4h, #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2e42f420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42e420u: /* fcadd v0.8h, v1.8h, v2.8h, #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42e420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6e42f420u: /* fcadd v0.8h, v1.8h, v2.8h, #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6e42f420\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f421020u: /* fcmla v0.4h, v1.4h, v2.h[0], #0 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f421020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f623020u: /* fcmla v0.4h, v1.4h, v2.h[1], #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f623020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f425020u: /* fcmla v0.4h, v1.4h, v2.h[0], #180 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f425020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x2f627020u: /* fcmla v0.4h, v1.4h, v2.h[1], #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x2f627020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f421020u: /* fcmla v0.8h, v1.8h, v2.h[0], #0 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f421020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f623020u: /* fcmla v0.8h, v1.8h, v2.h[1], #90 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f623020\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f425820u: /* fcmla v0.8h, v1.8h, v2.h[2], #180 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f425820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    case 0x6f627820u: /* fcmla v0.8h, v1.8h, v2.h[3], #270 */
        __asm__ volatile("msr fpsr, xzr\n ldr q0,[%[p0]]\n ldr q1,[%[p1]]\n ldr q2,[%[p2]]\n ldr x1,[%[p3]]\n .inst 0x6f627820\n str q0,[%[p0]]\n mrs %[s], fpsr"
            : [s] "=r"(fpsr)
            : [p0] "r"(v0), [p1] "r"(v1), [p2] "r"(v2), [p3] "r"(g1)
            : "memory", "v0", "v1", "v2", "x1");
        break;
    default:
        break;
    }
    return fpsr;
}

struct Case { u32 word; u64 v0lo, v0hi, v1lo, v1hi, v2lo, v2hi; };

static const struct Case cases[] = {
    { 0x4e220c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqadd v0.16b, v1.16b, v2.16b */
    { 0x4e220c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqadd v0.16b, v1.16b, v2.16b */
    { 0x4e220c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqadd v0.16b, v1.16b, v2.16b */
    { 0x4e620c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqadd v0.8h, v1.8h, v2.8h */
    { 0x4e620c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqadd v0.8h, v1.8h, v2.8h */
    { 0x4e620c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqadd v0.8h, v1.8h, v2.8h */
    { 0x4ea20c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqadd v0.4s, v1.4s, v2.4s */
    { 0x4ea20c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqadd v0.4s, v1.4s, v2.4s */
    { 0x4ea20c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqadd v0.4s, v1.4s, v2.4s */
    { 0x6e220c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqadd v0.16b, v1.16b, v2.16b */
    { 0x6e220c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqadd v0.16b, v1.16b, v2.16b */
    { 0x6e220c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqadd v0.16b, v1.16b, v2.16b */
    { 0x6e620c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqadd v0.8h, v1.8h, v2.8h */
    { 0x6e620c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqadd v0.8h, v1.8h, v2.8h */
    { 0x6e620c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqadd v0.8h, v1.8h, v2.8h */
    { 0x6ea20c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqadd v0.4s, v1.4s, v2.4s */
    { 0x6ea20c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqadd v0.4s, v1.4s, v2.4s */
    { 0x6ea20c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqadd v0.4s, v1.4s, v2.4s */
    { 0x4e222c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqsub v0.16b, v1.16b, v2.16b */
    { 0x4e222c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqsub v0.16b, v1.16b, v2.16b */
    { 0x4e222c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqsub v0.16b, v1.16b, v2.16b */
    { 0x4e622c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqsub v0.8h, v1.8h, v2.8h */
    { 0x4e622c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqsub v0.8h, v1.8h, v2.8h */
    { 0x4e622c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqsub v0.8h, v1.8h, v2.8h */
    { 0x4ea22c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqsub v0.4s, v1.4s, v2.4s */
    { 0x4ea22c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqsub v0.4s, v1.4s, v2.4s */
    { 0x4ea22c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqsub v0.4s, v1.4s, v2.4s */
    { 0x6e222c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqsub v0.16b, v1.16b, v2.16b */
    { 0x6e222c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqsub v0.16b, v1.16b, v2.16b */
    { 0x6e222c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqsub v0.16b, v1.16b, v2.16b */
    { 0x6e622c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqsub v0.8h, v1.8h, v2.8h */
    { 0x6e622c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqsub v0.8h, v1.8h, v2.8h */
    { 0x6e622c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqsub v0.8h, v1.8h, v2.8h */
    { 0x6ea22c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqsub v0.4s, v1.4s, v2.4s */
    { 0x6ea22c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqsub v0.4s, v1.4s, v2.4s */
    { 0x6ea22c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqsub v0.4s, v1.4s, v2.4s */
    { 0x4e220420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* shadd v0.16b, v1.16b, v2.16b */
    { 0x4e220420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* shadd v0.16b, v1.16b, v2.16b */
    { 0x4e220420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* shadd v0.16b, v1.16b, v2.16b */
    { 0x4e620420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* shadd v0.8h, v1.8h, v2.8h */
    { 0x4e620420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* shadd v0.8h, v1.8h, v2.8h */
    { 0x4e620420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* shadd v0.8h, v1.8h, v2.8h */
    { 0x4ea20420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* shadd v0.4s, v1.4s, v2.4s */
    { 0x4ea20420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* shadd v0.4s, v1.4s, v2.4s */
    { 0x4ea20420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* shadd v0.4s, v1.4s, v2.4s */
    { 0x6e220420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uhadd v0.16b, v1.16b, v2.16b */
    { 0x6e220420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uhadd v0.16b, v1.16b, v2.16b */
    { 0x6e220420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uhadd v0.16b, v1.16b, v2.16b */
    { 0x6e620420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uhadd v0.8h, v1.8h, v2.8h */
    { 0x6e620420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uhadd v0.8h, v1.8h, v2.8h */
    { 0x6e620420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uhadd v0.8h, v1.8h, v2.8h */
    { 0x6ea20420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uhadd v0.4s, v1.4s, v2.4s */
    { 0x6ea20420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uhadd v0.4s, v1.4s, v2.4s */
    { 0x6ea20420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uhadd v0.4s, v1.4s, v2.4s */
    { 0x4e222420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* shsub v0.16b, v1.16b, v2.16b */
    { 0x4e222420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* shsub v0.16b, v1.16b, v2.16b */
    { 0x4e222420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* shsub v0.16b, v1.16b, v2.16b */
    { 0x4e622420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* shsub v0.8h, v1.8h, v2.8h */
    { 0x4e622420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* shsub v0.8h, v1.8h, v2.8h */
    { 0x4e622420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* shsub v0.8h, v1.8h, v2.8h */
    { 0x4ea22420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* shsub v0.4s, v1.4s, v2.4s */
    { 0x4ea22420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* shsub v0.4s, v1.4s, v2.4s */
    { 0x4ea22420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* shsub v0.4s, v1.4s, v2.4s */
    { 0x6e222420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uhsub v0.16b, v1.16b, v2.16b */
    { 0x6e222420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uhsub v0.16b, v1.16b, v2.16b */
    { 0x6e222420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uhsub v0.16b, v1.16b, v2.16b */
    { 0x6e622420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uhsub v0.8h, v1.8h, v2.8h */
    { 0x6e622420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uhsub v0.8h, v1.8h, v2.8h */
    { 0x6e622420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uhsub v0.8h, v1.8h, v2.8h */
    { 0x6ea22420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uhsub v0.4s, v1.4s, v2.4s */
    { 0x6ea22420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uhsub v0.4s, v1.4s, v2.4s */
    { 0x6ea22420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uhsub v0.4s, v1.4s, v2.4s */
    { 0x4e221420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srhadd v0.16b, v1.16b, v2.16b */
    { 0x4e221420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srhadd v0.16b, v1.16b, v2.16b */
    { 0x4e221420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srhadd v0.16b, v1.16b, v2.16b */
    { 0x4e621420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srhadd v0.8h, v1.8h, v2.8h */
    { 0x4e621420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srhadd v0.8h, v1.8h, v2.8h */
    { 0x4e621420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srhadd v0.8h, v1.8h, v2.8h */
    { 0x4ea21420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srhadd v0.4s, v1.4s, v2.4s */
    { 0x4ea21420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srhadd v0.4s, v1.4s, v2.4s */
    { 0x4ea21420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srhadd v0.4s, v1.4s, v2.4s */
    { 0x6e221420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urhadd v0.16b, v1.16b, v2.16b */
    { 0x6e221420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urhadd v0.16b, v1.16b, v2.16b */
    { 0x6e221420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urhadd v0.16b, v1.16b, v2.16b */
    { 0x6e621420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urhadd v0.8h, v1.8h, v2.8h */
    { 0x6e621420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urhadd v0.8h, v1.8h, v2.8h */
    { 0x6e621420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urhadd v0.8h, v1.8h, v2.8h */
    { 0x6ea21420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urhadd v0.4s, v1.4s, v2.4s */
    { 0x6ea21420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urhadd v0.4s, v1.4s, v2.4s */
    { 0x6ea21420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urhadd v0.4s, v1.4s, v2.4s */
    { 0x4e226420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smax v0.16b, v1.16b, v2.16b */
    { 0x4e226420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smax v0.16b, v1.16b, v2.16b */
    { 0x4e226420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smax v0.16b, v1.16b, v2.16b */
    { 0x4e626420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smax v0.8h, v1.8h, v2.8h */
    { 0x4e626420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smax v0.8h, v1.8h, v2.8h */
    { 0x4e626420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smax v0.8h, v1.8h, v2.8h */
    { 0x4ea26420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smax v0.4s, v1.4s, v2.4s */
    { 0x4ea26420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smax v0.4s, v1.4s, v2.4s */
    { 0x4ea26420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smax v0.4s, v1.4s, v2.4s */
    { 0x6e226420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umax v0.16b, v1.16b, v2.16b */
    { 0x6e226420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umax v0.16b, v1.16b, v2.16b */
    { 0x6e226420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umax v0.16b, v1.16b, v2.16b */
    { 0x6e626420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umax v0.8h, v1.8h, v2.8h */
    { 0x6e626420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umax v0.8h, v1.8h, v2.8h */
    { 0x6e626420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umax v0.8h, v1.8h, v2.8h */
    { 0x6ea26420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umax v0.4s, v1.4s, v2.4s */
    { 0x6ea26420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umax v0.4s, v1.4s, v2.4s */
    { 0x6ea26420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umax v0.4s, v1.4s, v2.4s */
    { 0x4e226c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smin v0.16b, v1.16b, v2.16b */
    { 0x4e226c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smin v0.16b, v1.16b, v2.16b */
    { 0x4e226c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smin v0.16b, v1.16b, v2.16b */
    { 0x4e626c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smin v0.8h, v1.8h, v2.8h */
    { 0x4e626c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smin v0.8h, v1.8h, v2.8h */
    { 0x4e626c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smin v0.8h, v1.8h, v2.8h */
    { 0x4ea26c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smin v0.4s, v1.4s, v2.4s */
    { 0x4ea26c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smin v0.4s, v1.4s, v2.4s */
    { 0x4ea26c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smin v0.4s, v1.4s, v2.4s */
    { 0x6e226c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umin v0.16b, v1.16b, v2.16b */
    { 0x6e226c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umin v0.16b, v1.16b, v2.16b */
    { 0x6e226c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umin v0.16b, v1.16b, v2.16b */
    { 0x6e626c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umin v0.8h, v1.8h, v2.8h */
    { 0x6e626c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umin v0.8h, v1.8h, v2.8h */
    { 0x6e626c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umin v0.8h, v1.8h, v2.8h */
    { 0x6ea26c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umin v0.4s, v1.4s, v2.4s */
    { 0x6ea26c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umin v0.4s, v1.4s, v2.4s */
    { 0x6ea26c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umin v0.4s, v1.4s, v2.4s */
    { 0x4e227420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sabd v0.16b, v1.16b, v2.16b */
    { 0x4e227420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sabd v0.16b, v1.16b, v2.16b */
    { 0x4e227420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sabd v0.16b, v1.16b, v2.16b */
    { 0x4e627420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sabd v0.8h, v1.8h, v2.8h */
    { 0x4e627420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sabd v0.8h, v1.8h, v2.8h */
    { 0x4e627420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sabd v0.8h, v1.8h, v2.8h */
    { 0x4ea27420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sabd v0.4s, v1.4s, v2.4s */
    { 0x4ea27420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sabd v0.4s, v1.4s, v2.4s */
    { 0x4ea27420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sabd v0.4s, v1.4s, v2.4s */
    { 0x6e227420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uabd v0.16b, v1.16b, v2.16b */
    { 0x6e227420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uabd v0.16b, v1.16b, v2.16b */
    { 0x6e227420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uabd v0.16b, v1.16b, v2.16b */
    { 0x6e627420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uabd v0.8h, v1.8h, v2.8h */
    { 0x6e627420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uabd v0.8h, v1.8h, v2.8h */
    { 0x6e627420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uabd v0.8h, v1.8h, v2.8h */
    { 0x6ea27420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uabd v0.4s, v1.4s, v2.4s */
    { 0x6ea27420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uabd v0.4s, v1.4s, v2.4s */
    { 0x6ea27420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uabd v0.4s, v1.4s, v2.4s */
    { 0x4e227c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* saba v0.16b, v1.16b, v2.16b */
    { 0x4e227c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* saba v0.16b, v1.16b, v2.16b */
    { 0x4e227c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* saba v0.16b, v1.16b, v2.16b */
    { 0x4e627c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* saba v0.8h, v1.8h, v2.8h */
    { 0x4e627c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* saba v0.8h, v1.8h, v2.8h */
    { 0x4e627c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* saba v0.8h, v1.8h, v2.8h */
    { 0x4ea27c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* saba v0.4s, v1.4s, v2.4s */
    { 0x4ea27c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* saba v0.4s, v1.4s, v2.4s */
    { 0x4ea27c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* saba v0.4s, v1.4s, v2.4s */
    { 0x6e227c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uaba v0.16b, v1.16b, v2.16b */
    { 0x6e227c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uaba v0.16b, v1.16b, v2.16b */
    { 0x6e227c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uaba v0.16b, v1.16b, v2.16b */
    { 0x6e627c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uaba v0.8h, v1.8h, v2.8h */
    { 0x6e627c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uaba v0.8h, v1.8h, v2.8h */
    { 0x6e627c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uaba v0.8h, v1.8h, v2.8h */
    { 0x6ea27c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uaba v0.4s, v1.4s, v2.4s */
    { 0x6ea27c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uaba v0.4s, v1.4s, v2.4s */
    { 0x6ea27c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uaba v0.4s, v1.4s, v2.4s */
    { 0x4f097420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshl v0.16b, v1.16b, #1 */
    { 0x4f097420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshl v0.16b, v1.16b, #1 */
    { 0x4f097420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshl v0.16b, v1.16b, #1 */
    { 0x4e224c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshl v0.16b, v1.16b, v2.16b */
    { 0x4e224c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshl v0.16b, v1.16b, v2.16b */
    { 0x4e224c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshl v0.16b, v1.16b, v2.16b */
    { 0x4f117420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshl v0.8h, v1.8h, #1 */
    { 0x4f117420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshl v0.8h, v1.8h, #1 */
    { 0x4f117420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshl v0.8h, v1.8h, #1 */
    { 0x4e624c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshl v0.8h, v1.8h, v2.8h */
    { 0x4e624c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshl v0.8h, v1.8h, v2.8h */
    { 0x4e624c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshl v0.8h, v1.8h, v2.8h */
    { 0x4f217420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshl v0.4s, v1.4s, #1 */
    { 0x4f217420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshl v0.4s, v1.4s, #1 */
    { 0x4f217420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshl v0.4s, v1.4s, #1 */
    { 0x4ea24c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshl v0.4s, v1.4s, v2.4s */
    { 0x4ea24c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshl v0.4s, v1.4s, v2.4s */
    { 0x4ea24c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshl v0.4s, v1.4s, v2.4s */
    { 0x6f097420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqshl v0.16b, v1.16b, #1 */
    { 0x6f097420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqshl v0.16b, v1.16b, #1 */
    { 0x6f097420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqshl v0.16b, v1.16b, #1 */
    { 0x6e224c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqshl v0.16b, v1.16b, v2.16b */
    { 0x6e224c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqshl v0.16b, v1.16b, v2.16b */
    { 0x6e224c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqshl v0.16b, v1.16b, v2.16b */
    { 0x6f117420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqshl v0.8h, v1.8h, #1 */
    { 0x6f117420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqshl v0.8h, v1.8h, #1 */
    { 0x6f117420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqshl v0.8h, v1.8h, #1 */
    { 0x6e624c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqshl v0.8h, v1.8h, v2.8h */
    { 0x6e624c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqshl v0.8h, v1.8h, v2.8h */
    { 0x6e624c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqshl v0.8h, v1.8h, v2.8h */
    { 0x6f217420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqshl v0.4s, v1.4s, #1 */
    { 0x6f217420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqshl v0.4s, v1.4s, #1 */
    { 0x6f217420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqshl v0.4s, v1.4s, #1 */
    { 0x6ea24c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqshl v0.4s, v1.4s, v2.4s */
    { 0x6ea24c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqshl v0.4s, v1.4s, v2.4s */
    { 0x6ea24c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqshl v0.4s, v1.4s, v2.4s */
    { 0x4e225420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srshl v0.16b, v1.16b, v2.16b */
    { 0x4e225420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srshl v0.16b, v1.16b, v2.16b */
    { 0x4e225420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srshl v0.16b, v1.16b, v2.16b */
    { 0x4e625420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srshl v0.8h, v1.8h, v2.8h */
    { 0x4e625420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srshl v0.8h, v1.8h, v2.8h */
    { 0x4e625420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srshl v0.8h, v1.8h, v2.8h */
    { 0x4ea25420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srshl v0.4s, v1.4s, v2.4s */
    { 0x4ea25420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srshl v0.4s, v1.4s, v2.4s */
    { 0x4ea25420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srshl v0.4s, v1.4s, v2.4s */
    { 0x6e225420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urshl v0.16b, v1.16b, v2.16b */
    { 0x6e225420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urshl v0.16b, v1.16b, v2.16b */
    { 0x6e225420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urshl v0.16b, v1.16b, v2.16b */
    { 0x6e625420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urshl v0.8h, v1.8h, v2.8h */
    { 0x6e625420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urshl v0.8h, v1.8h, v2.8h */
    { 0x6e625420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urshl v0.8h, v1.8h, v2.8h */
    { 0x6ea25420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urshl v0.4s, v1.4s, v2.4s */
    { 0x6ea25420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urshl v0.4s, v1.4s, v2.4s */
    { 0x6ea25420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urshl v0.4s, v1.4s, v2.4s */
    { 0x4e225c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrshl v0.16b, v1.16b, v2.16b */
    { 0x4e225c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrshl v0.16b, v1.16b, v2.16b */
    { 0x4e225c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrshl v0.16b, v1.16b, v2.16b */
    { 0x4e625c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrshl v0.8h, v1.8h, v2.8h */
    { 0x4e625c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrshl v0.8h, v1.8h, v2.8h */
    { 0x4e625c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrshl v0.8h, v1.8h, v2.8h */
    { 0x4ea25c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrshl v0.4s, v1.4s, v2.4s */
    { 0x4ea25c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrshl v0.4s, v1.4s, v2.4s */
    { 0x4ea25c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrshl v0.4s, v1.4s, v2.4s */
    { 0x6e225c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqrshl v0.16b, v1.16b, v2.16b */
    { 0x6e225c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqrshl v0.16b, v1.16b, v2.16b */
    { 0x6e225c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqrshl v0.16b, v1.16b, v2.16b */
    { 0x6e625c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqrshl v0.8h, v1.8h, v2.8h */
    { 0x6e625c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqrshl v0.8h, v1.8h, v2.8h */
    { 0x6e625c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqrshl v0.8h, v1.8h, v2.8h */
    { 0x6ea25c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqrshl v0.4s, v1.4s, v2.4s */
    { 0x6ea25c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqrshl v0.4s, v1.4s, v2.4s */
    { 0x6ea25c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqrshl v0.4s, v1.4s, v2.4s */
    { 0x5ee20c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqadd d0, d1, d2 */
    { 0x5ee20c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqadd d0, d1, d2 */
    { 0x5ee20c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqadd d0, d1, d2 */
    { 0x5ee22c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqsub d0, d1, d2 */
    { 0x5ee22c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqsub d0, d1, d2 */
    { 0x5ee22c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqsub d0, d1, d2 */
    { 0x7ee20c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqadd d0, d1, d2 */
    { 0x7ee20c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqadd d0, d1, d2 */
    { 0x7ee20c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqadd d0, d1, d2 */
    { 0x7ee22c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqsub d0, d1, d2 */
    { 0x7ee22c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqsub d0, d1, d2 */
    { 0x7ee22c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqsub d0, d1, d2 */
    { 0x5f417420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshl d0, d1, #1 */
    { 0x5f417420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshl d0, d1, #1 */
    { 0x5f417420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshl d0, d1, #1 */
    { 0x5ee07820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqabs d0, d1 */
    { 0x5ee07820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqabs d0, d1 */
    { 0x5ee07820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqabs d0, d1 */
    { 0x7ee07820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqneg d0, d1 */
    { 0x7ee07820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqneg d0, d1 */
    { 0x7ee07820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqneg d0, d1 */
    { 0x5ee0b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* abs d0, d1 */
    { 0x5ee0b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* abs d0, d1 */
    { 0x5ee0b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* abs d0, d1 */
    { 0x7ee0b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* neg d0, d1 */
    { 0x7ee0b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* neg d0, d1 */
    { 0x7ee0b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* neg d0, d1 */
    { 0x5ee03820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* suqadd d0, d1 */
    { 0x5ee03820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* suqadd d0, d1 */
    { 0x5ee03820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* suqadd d0, d1 */
    { 0x7ee03820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usqadd d0, d1 */
    { 0x7ee03820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usqadd d0, d1 */
    { 0x7ee03820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usqadd d0, d1 */
    { 0x4e20b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* abs v0.16b, v1.16b */
    { 0x4e20b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* abs v0.16b, v1.16b */
    { 0x4e20b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* abs v0.16b, v1.16b */
    { 0x4e60b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* abs v0.8h, v1.8h */
    { 0x4e60b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* abs v0.8h, v1.8h */
    { 0x4e60b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* abs v0.8h, v1.8h */
    { 0x4ea0b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* abs v0.4s, v1.4s */
    { 0x4ea0b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* abs v0.4s, v1.4s */
    { 0x4ea0b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* abs v0.4s, v1.4s */
    { 0x4ee0b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* abs v0.2d, v1.2d */
    { 0x4ee0b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* abs v0.2d, v1.2d */
    { 0x4ee0b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* abs v0.2d, v1.2d */
    { 0x6e20b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* neg v0.16b, v1.16b */
    { 0x6e20b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* neg v0.16b, v1.16b */
    { 0x6e20b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* neg v0.16b, v1.16b */
    { 0x6e60b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* neg v0.8h, v1.8h */
    { 0x6e60b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* neg v0.8h, v1.8h */
    { 0x6e60b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* neg v0.8h, v1.8h */
    { 0x6ea0b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* neg v0.4s, v1.4s */
    { 0x6ea0b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* neg v0.4s, v1.4s */
    { 0x6ea0b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* neg v0.4s, v1.4s */
    { 0x6ee0b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* neg v0.2d, v1.2d */
    { 0x6ee0b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* neg v0.2d, v1.2d */
    { 0x6ee0b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* neg v0.2d, v1.2d */
    { 0x6e205820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mvn v0.16b, v1.16b */
    { 0x6e205820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mvn v0.16b, v1.16b */
    { 0x6e205820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mvn v0.16b, v1.16b */
    { 0x6e605820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rbit v0.16b, v1.16b */
    { 0x6e605820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rbit v0.16b, v1.16b */
    { 0x6e605820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rbit v0.16b, v1.16b */
    { 0x4e201820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rev16 v0.16b, v1.16b */
    { 0x4e201820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rev16 v0.16b, v1.16b */
    { 0x4e201820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rev16 v0.16b, v1.16b */
    { 0x6e200820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rev32 v0.16b, v1.16b */
    { 0x6e200820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rev32 v0.16b, v1.16b */
    { 0x6e200820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rev32 v0.16b, v1.16b */
    { 0x6e600820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rev32 v0.8h, v1.8h */
    { 0x6e600820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rev32 v0.8h, v1.8h */
    { 0x6e600820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rev32 v0.8h, v1.8h */
    { 0x4e200820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rev64 v0.16b, v1.16b */
    { 0x4e200820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rev64 v0.16b, v1.16b */
    { 0x4e200820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rev64 v0.16b, v1.16b */
    { 0x4e600820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rev64 v0.8h, v1.8h */
    { 0x4e600820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rev64 v0.8h, v1.8h */
    { 0x4e600820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rev64 v0.8h, v1.8h */
    { 0x4ea00820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rev64 v0.4s, v1.4s */
    { 0x4ea00820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rev64 v0.4s, v1.4s */
    { 0x4ea00820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rev64 v0.4s, v1.4s */
    { 0x6e204820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* clz v0.16b, v1.16b */
    { 0x6e204820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* clz v0.16b, v1.16b */
    { 0x6e204820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* clz v0.16b, v1.16b */
    { 0x6e604820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* clz v0.8h, v1.8h */
    { 0x6e604820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* clz v0.8h, v1.8h */
    { 0x6e604820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* clz v0.8h, v1.8h */
    { 0x6ea04820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* clz v0.4s, v1.4s */
    { 0x6ea04820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* clz v0.4s, v1.4s */
    { 0x6ea04820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* clz v0.4s, v1.4s */
    { 0x4e204820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* cls v0.16b, v1.16b */
    { 0x4e204820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* cls v0.16b, v1.16b */
    { 0x4e204820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* cls v0.16b, v1.16b */
    { 0x4e604820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* cls v0.8h, v1.8h */
    { 0x4e604820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* cls v0.8h, v1.8h */
    { 0x4e604820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* cls v0.8h, v1.8h */
    { 0x4ea04820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* cls v0.4s, v1.4s */
    { 0x4ea04820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* cls v0.4s, v1.4s */
    { 0x4ea04820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* cls v0.4s, v1.4s */
    { 0x4e207820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqabs v0.16b, v1.16b */
    { 0x4e207820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqabs v0.16b, v1.16b */
    { 0x4e207820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqabs v0.16b, v1.16b */
    { 0x4e607820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqabs v0.8h, v1.8h */
    { 0x4e607820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqabs v0.8h, v1.8h */
    { 0x4e607820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqabs v0.8h, v1.8h */
    { 0x4ea07820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqabs v0.4s, v1.4s */
    { 0x4ea07820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqabs v0.4s, v1.4s */
    { 0x4ea07820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqabs v0.4s, v1.4s */
    { 0x4ee07820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqabs v0.2d, v1.2d */
    { 0x4ee07820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqabs v0.2d, v1.2d */
    { 0x4ee07820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqabs v0.2d, v1.2d */
    { 0x6e207820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqneg v0.16b, v1.16b */
    { 0x6e207820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqneg v0.16b, v1.16b */
    { 0x6e207820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqneg v0.16b, v1.16b */
    { 0x6e607820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqneg v0.8h, v1.8h */
    { 0x6e607820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqneg v0.8h, v1.8h */
    { 0x6e607820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqneg v0.8h, v1.8h */
    { 0x6ea07820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqneg v0.4s, v1.4s */
    { 0x6ea07820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqneg v0.4s, v1.4s */
    { 0x6ea07820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqneg v0.4s, v1.4s */
    { 0x6ee07820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqneg v0.2d, v1.2d */
    { 0x6ee07820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqneg v0.2d, v1.2d */
    { 0x6ee07820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqneg v0.2d, v1.2d */
    { 0x4e203820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* suqadd v0.16b, v1.16b */
    { 0x4e203820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* suqadd v0.16b, v1.16b */
    { 0x4e203820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* suqadd v0.16b, v1.16b */
    { 0x4e603820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* suqadd v0.8h, v1.8h */
    { 0x4e603820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* suqadd v0.8h, v1.8h */
    { 0x4e603820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* suqadd v0.8h, v1.8h */
    { 0x4ea03820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* suqadd v0.4s, v1.4s */
    { 0x4ea03820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* suqadd v0.4s, v1.4s */
    { 0x4ea03820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* suqadd v0.4s, v1.4s */
    { 0x4ee03820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* suqadd v0.2d, v1.2d */
    { 0x4ee03820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* suqadd v0.2d, v1.2d */
    { 0x4ee03820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* suqadd v0.2d, v1.2d */
    { 0x6e203820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usqadd v0.16b, v1.16b */
    { 0x6e203820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usqadd v0.16b, v1.16b */
    { 0x6e203820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usqadd v0.16b, v1.16b */
    { 0x6e603820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usqadd v0.8h, v1.8h */
    { 0x6e603820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usqadd v0.8h, v1.8h */
    { 0x6e603820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usqadd v0.8h, v1.8h */
    { 0x6ea03820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usqadd v0.4s, v1.4s */
    { 0x6ea03820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usqadd v0.4s, v1.4s */
    { 0x6ea03820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usqadd v0.4s, v1.4s */
    { 0x6ee03820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usqadd v0.2d, v1.2d */
    { 0x6ee03820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usqadd v0.2d, v1.2d */
    { 0x6ee03820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usqadd v0.2d, v1.2d */
    { 0x0e212820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* xtn v0.8b, v1.8h */
    { 0x0e212820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* xtn v0.8b, v1.8h */
    { 0x0e212820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* xtn v0.8b, v1.8h */
    { 0x0e612820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* xtn v0.4h, v1.4s */
    { 0x0e612820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* xtn v0.4h, v1.4s */
    { 0x0e612820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* xtn v0.4h, v1.4s */
    { 0x0ea12820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* xtn v0.2s, v1.2d */
    { 0x0ea12820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* xtn v0.2s, v1.2d */
    { 0x0ea12820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* xtn v0.2s, v1.2d */
    { 0x0e214820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqxtn v0.8b, v1.8h */
    { 0x0e214820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqxtn v0.8b, v1.8h */
    { 0x0e214820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqxtn v0.8b, v1.8h */
    { 0x0e614820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqxtn v0.4h, v1.4s */
    { 0x0e614820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqxtn v0.4h, v1.4s */
    { 0x0e614820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqxtn v0.4h, v1.4s */
    { 0x0ea14820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqxtn v0.2s, v1.2d */
    { 0x0ea14820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqxtn v0.2s, v1.2d */
    { 0x0ea14820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqxtn v0.2s, v1.2d */
    { 0x2e214820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqxtn v0.8b, v1.8h */
    { 0x2e214820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqxtn v0.8b, v1.8h */
    { 0x2e214820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqxtn v0.8b, v1.8h */
    { 0x2e614820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqxtn v0.4h, v1.4s */
    { 0x2e614820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqxtn v0.4h, v1.4s */
    { 0x2e614820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqxtn v0.4h, v1.4s */
    { 0x2ea14820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uqxtn v0.2s, v1.2d */
    { 0x2ea14820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uqxtn v0.2s, v1.2d */
    { 0x2ea14820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uqxtn v0.2s, v1.2d */
    { 0x2e212820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqxtun v0.8b, v1.8h */
    { 0x2e212820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqxtun v0.8b, v1.8h */
    { 0x2e212820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqxtun v0.8b, v1.8h */
    { 0x2e612820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqxtun v0.4h, v1.4s */
    { 0x2e612820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqxtun v0.4h, v1.4s */
    { 0x2e612820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqxtun v0.4h, v1.4s */
    { 0x2ea12820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqxtun v0.2s, v1.2d */
    { 0x2ea12820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqxtun v0.2s, v1.2d */
    { 0x2ea12820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqxtun v0.2s, v1.2d */
    { 0x0e621020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* saddw v0.4s, v1.4s, v2.4h */
    { 0x0e621020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* saddw v0.4s, v1.4s, v2.4h */
    { 0x0e621020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* saddw v0.4s, v1.4s, v2.4h */
    { 0x2e621020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uaddw v0.4s, v1.4s, v2.4h */
    { 0x2e621020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uaddw v0.4s, v1.4s, v2.4h */
    { 0x2e621020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uaddw v0.4s, v1.4s, v2.4h */
    { 0x0e623020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* ssubw v0.4s, v1.4s, v2.4h */
    { 0x0e623020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* ssubw v0.4s, v1.4s, v2.4h */
    { 0x0e623020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* ssubw v0.4s, v1.4s, v2.4h */
    { 0x2e623020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usubw v0.4s, v1.4s, v2.4h */
    { 0x2e623020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usubw v0.4s, v1.4s, v2.4h */
    { 0x2e623020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usubw v0.4s, v1.4s, v2.4h */
    { 0x0e627020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sabdl v0.4s, v1.4h, v2.4h */
    { 0x0e627020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sabdl v0.4s, v1.4h, v2.4h */
    { 0x0e627020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sabdl v0.4s, v1.4h, v2.4h */
    { 0x2e627020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uabdl v0.4s, v1.4h, v2.4h */
    { 0x2e627020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uabdl v0.4s, v1.4h, v2.4h */
    { 0x2e627020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uabdl v0.4s, v1.4h, v2.4h */
    { 0x0e62d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull v0.4s, v1.4h, v2.4h */
    { 0x0e62d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull v0.4s, v1.4h, v2.4h */
    { 0x0e62d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull v0.4s, v1.4h, v2.4h */
    { 0x0f42b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull v0.4s, v1.4h, v2.h[0] */
    { 0x0f42b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull v0.4s, v1.4h, v2.h[0] */
    { 0x0f42b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull v0.4s, v1.4h, v2.h[0] */
    { 0x0f72b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull v0.4s, v1.4h, v2.h[3] */
    { 0x0f72b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull v0.4s, v1.4h, v2.h[3] */
    { 0x0f72b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull v0.4s, v1.4h, v2.h[3] */
    { 0x0f72b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull v0.4s, v1.4h, v2.h[7] */
    { 0x0f72b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull v0.4s, v1.4h, v2.h[7] */
    { 0x0f72b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull v0.4s, v1.4h, v2.h[7] */
    { 0x4f82b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[0] */
    { 0x4f82b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[0] */
    { 0x4f82b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[0] */
    { 0x4fa2b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa2b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa2b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa2b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa2b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa2b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull2 v0.2d, v1.4s, v2.s[3] */
    { 0x4f42b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f42b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f42b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f72b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f72b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f72b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f72b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f72b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f72b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull2 v0.4s, v1.8h, v2.h[7] */
    { 0x0e629020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal v0.4s, v1.4h, v2.4h */
    { 0x0e629020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal v0.4s, v1.4h, v2.4h */
    { 0x0e629020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal v0.4s, v1.4h, v2.4h */
    { 0x0f423020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal v0.4s, v1.4h, v2.h[0] */
    { 0x0f423020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal v0.4s, v1.4h, v2.h[0] */
    { 0x0f423020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal v0.4s, v1.4h, v2.h[0] */
    { 0x0f723020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal v0.4s, v1.4h, v2.h[3] */
    { 0x0f723020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal v0.4s, v1.4h, v2.h[3] */
    { 0x0f723020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal v0.4s, v1.4h, v2.h[3] */
    { 0x0f723820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal v0.4s, v1.4h, v2.h[7] */
    { 0x0f723820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal v0.4s, v1.4h, v2.h[7] */
    { 0x0f723820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal v0.4s, v1.4h, v2.h[7] */
    { 0x4f823020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[0] */
    { 0x4f823020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[0] */
    { 0x4f823020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[0] */
    { 0x4fa23020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa23020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa23020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa23820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa23820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa23820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x4f423020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f423020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f423020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f723020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f723020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f723020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f723820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f723820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f723820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x0e62b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl v0.4s, v1.4h, v2.4h */
    { 0x0e62b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl v0.4s, v1.4h, v2.4h */
    { 0x0e62b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl v0.4s, v1.4h, v2.4h */
    { 0x0f427020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[0] */
    { 0x0f427020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[0] */
    { 0x0f427020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[0] */
    { 0x0f727020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[3] */
    { 0x0f727020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[3] */
    { 0x0f727020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[3] */
    { 0x0f727820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[7] */
    { 0x0f727820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[7] */
    { 0x0f727820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl v0.4s, v1.4h, v2.h[7] */
    { 0x4f827020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[0] */
    { 0x4f827020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[0] */
    { 0x4f827020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[0] */
    { 0x4fa27020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa27020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa27020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[1] */
    { 0x4fa27820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa27820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa27820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x4f427020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f427020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f427020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[0] */
    { 0x4f727020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f727020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f727020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[3] */
    { 0x4f727820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f727820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f727820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x0e624020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* addhn v0.4h, v1.4s, v2.4s */
    { 0x0e624020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* addhn v0.4h, v1.4s, v2.4s */
    { 0x0e624020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* addhn v0.4h, v1.4s, v2.4s */
    { 0x2e624020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* raddhn v0.4h, v1.4s, v2.4s */
    { 0x2e624020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* raddhn v0.4h, v1.4s, v2.4s */
    { 0x2e624020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* raddhn v0.4h, v1.4s, v2.4s */
    { 0x0e626020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* subhn v0.4h, v1.4s, v2.4s */
    { 0x0e626020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* subhn v0.4h, v1.4s, v2.4s */
    { 0x0e626020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* subhn v0.4h, v1.4s, v2.4s */
    { 0x2e626020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* rsubhn v0.4h, v1.4s, v2.4s */
    { 0x2e626020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* rsubhn v0.4h, v1.4s, v2.4s */
    { 0x2e626020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* rsubhn v0.4h, v1.4s, v2.4s */
    { 0x5ea29020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal d0, s1, s2 */
    { 0x5ea29020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal d0, s1, s2 */
    { 0x5ea29020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal d0, s1, s2 */
    { 0x5fa13020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal d0, s1, v1.s[1] */
    { 0x5fa13020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal d0, s1, v1.s[1] */
    { 0x5fa13020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal d0, s1, v1.s[1] */
    { 0x5ea2d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull d0, s1, s2 */
    { 0x5ea2d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull d0, s1, s2 */
    { 0x5ea2d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull d0, s1, s2 */
    { 0x5fa1b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull d0, s1, v1.s[1] */
    { 0x5fa1b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull d0, s1, v1.s[1] */
    { 0x5fa1b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull d0, s1, v1.s[1] */
    { 0x5ea2b020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl d0, s1, s2 */
    { 0x5ea2b020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl d0, s1, s2 */
    { 0x5ea2b020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl d0, s1, s2 */
    { 0x5fa17020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl d0, s1, v1.s[1] */
    { 0x5fa17020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl d0, s1, v1.s[1] */
    { 0x5fa17020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl d0, s1, v1.s[1] */
    { 0x0e22e020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* pmull v0.8h, v1.8b, v2.8b */
    { 0x0e22e020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* pmull v0.8h, v1.8b, v2.8b */
    { 0x0e22e020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* pmull v0.8h, v1.8b, v2.8b */
    { 0x4f0f1420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* ssra v0.16b, v1.16b, #1 */
    { 0x4f0f1420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* ssra v0.16b, v1.16b, #1 */
    { 0x4f0f1420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* ssra v0.16b, v1.16b, #1 */
    { 0x4f3f1420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* ssra v0.4s, v1.4s, #1 */
    { 0x4f3f1420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* ssra v0.4s, v1.4s, #1 */
    { 0x4f3f1420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* ssra v0.4s, v1.4s, #1 */
    { 0x6f0f1420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usra v0.16b, v1.16b, #1 */
    { 0x6f0f1420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usra v0.16b, v1.16b, #1 */
    { 0x6f0f1420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usra v0.16b, v1.16b, #1 */
    { 0x6f3f1420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* usra v0.4s, v1.4s, #1 */
    { 0x6f3f1420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* usra v0.4s, v1.4s, #1 */
    { 0x6f3f1420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* usra v0.4s, v1.4s, #1 */
    { 0x4f0f2420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srshr v0.16b, v1.16b, #1 */
    { 0x4f0f2420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srshr v0.16b, v1.16b, #1 */
    { 0x4f0f2420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srshr v0.16b, v1.16b, #1 */
    { 0x4f3f2420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srshr v0.4s, v1.4s, #1 */
    { 0x4f3f2420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srshr v0.4s, v1.4s, #1 */
    { 0x4f3f2420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srshr v0.4s, v1.4s, #1 */
    { 0x6f0f2420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urshr v0.16b, v1.16b, #1 */
    { 0x6f0f2420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urshr v0.16b, v1.16b, #1 */
    { 0x6f0f2420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urshr v0.16b, v1.16b, #1 */
    { 0x6f3f2420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* urshr v0.4s, v1.4s, #1 */
    { 0x6f3f2420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* urshr v0.4s, v1.4s, #1 */
    { 0x6f3f2420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* urshr v0.4s, v1.4s, #1 */
    { 0x4f0f3420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srsra v0.16b, v1.16b, #1 */
    { 0x4f0f3420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srsra v0.16b, v1.16b, #1 */
    { 0x4f0f3420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srsra v0.16b, v1.16b, #1 */
    { 0x4f3f3420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* srsra v0.4s, v1.4s, #1 */
    { 0x4f3f3420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* srsra v0.4s, v1.4s, #1 */
    { 0x4f3f3420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* srsra v0.4s, v1.4s, #1 */
    { 0x6f0f3420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* ursra v0.16b, v1.16b, #1 */
    { 0x6f0f3420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* ursra v0.16b, v1.16b, #1 */
    { 0x6f0f3420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* ursra v0.16b, v1.16b, #1 */
    { 0x6f3f3420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* ursra v0.4s, v1.4s, #1 */
    { 0x6f3f3420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* ursra v0.4s, v1.4s, #1 */
    { 0x6f3f3420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* ursra v0.4s, v1.4s, #1 */
    { 0x6f096420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshlu v0.16b, v1.16b, #1 */
    { 0x6f096420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshlu v0.16b, v1.16b, #1 */
    { 0x6f096420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshlu v0.16b, v1.16b, #1 */
    { 0x6f216420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshlu v0.4s, v1.4s, #1 */
    { 0x6f216420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshlu v0.4s, v1.4s, #1 */
    { 0x6f216420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshlu v0.4s, v1.4s, #1 */
    { 0x5f7f1420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* ssra d0, d1, #1 */
    { 0x5f7f1420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* ssra d0, d1, #1 */
    { 0x5f7f1420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* ssra d0, d1, #1 */
    { 0x7f416420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqshlu d0, d1, #1 */
    { 0x7f416420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqshlu d0, d1, #1 */
    { 0x7f416420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqshlu d0, d1, #1 */
    { 0x4e30a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smaxv b0, v1.16b */
    { 0x4e30a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smaxv b0, v1.16b */
    { 0x4e30a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smaxv b0, v1.16b */
    { 0x4eb0a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smaxv s0, v1.4s */
    { 0x4eb0a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smaxv s0, v1.4s */
    { 0x4eb0a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smaxv s0, v1.4s */
    { 0x6e30a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umaxv b0, v1.16b */
    { 0x6e30a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umaxv b0, v1.16b */
    { 0x6e30a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umaxv b0, v1.16b */
    { 0x6eb0a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umaxv s0, v1.4s */
    { 0x6eb0a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umaxv s0, v1.4s */
    { 0x6eb0a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umaxv s0, v1.4s */
    { 0x4e31a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sminv b0, v1.16b */
    { 0x4e31a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sminv b0, v1.16b */
    { 0x4e31a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sminv b0, v1.16b */
    { 0x4eb1a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sminv s0, v1.4s */
    { 0x4eb1a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sminv s0, v1.4s */
    { 0x4eb1a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sminv s0, v1.4s */
    { 0x6e31a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uminv b0, v1.16b */
    { 0x6e31a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uminv b0, v1.16b */
    { 0x6e31a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uminv b0, v1.16b */
    { 0x6eb1a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uminv s0, v1.4s */
    { 0x6eb1a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uminv s0, v1.4s */
    { 0x6eb1a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uminv s0, v1.4s */
    { 0x4e303820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* saddlv h0, v1.16b */
    { 0x4e303820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* saddlv h0, v1.16b */
    { 0x4e303820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* saddlv h0, v1.16b */
    { 0x6eb03820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* uaddlv d0, v1.4s */
    { 0x6eb03820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* uaddlv d0, v1.4s */
    { 0x6eb03820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* uaddlv d0, v1.4s */
    { 0x5ef1b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* addp d0, v1.2d */
    { 0x5ef1b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* addp d0, v1.2d */
    { 0x5ef1b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* addp d0, v1.2d */
    { 0x4f728820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mul v0.8h, v1.8h, v2.h[7] */
    { 0x4f728820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mul v0.8h, v1.8h, v2.h[7] */
    { 0x4f728820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mul v0.8h, v1.8h, v2.h[7] */
    { 0x4fa28820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mul v0.4s, v1.4s, v2.s[3] */
    { 0x4fa28820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mul v0.4s, v1.4s, v2.s[3] */
    { 0x4fa28820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mul v0.4s, v1.4s, v2.s[3] */
    { 0x6f720820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mla v0.8h, v1.8h, v2.h[7] */
    { 0x6f720820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mla v0.8h, v1.8h, v2.h[7] */
    { 0x6f720820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mla v0.8h, v1.8h, v2.h[7] */
    { 0x6fa20820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mla v0.4s, v1.4s, v2.s[3] */
    { 0x6fa20820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mla v0.4s, v1.4s, v2.s[3] */
    { 0x6fa20820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mla v0.4s, v1.4s, v2.s[3] */
    { 0x6f724820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mls v0.8h, v1.8h, v2.h[7] */
    { 0x6f724820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mls v0.8h, v1.8h, v2.h[7] */
    { 0x6f724820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mls v0.8h, v1.8h, v2.h[7] */
    { 0x6fa24820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mls v0.4s, v1.4s, v2.s[3] */
    { 0x6fa24820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mls v0.4s, v1.4s, v2.s[3] */
    { 0x6fa24820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mls v0.4s, v1.4s, v2.s[3] */
    { 0x4f72c820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmulh v0.8h, v1.8h, v2.h[7] */
    { 0x4f72c820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmulh v0.8h, v1.8h, v2.h[7] */
    { 0x4f72c820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmulh v0.8h, v1.8h, v2.h[7] */
    { 0x4fa2c820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmulh v0.4s, v1.4s, v2.s[3] */
    { 0x4fa2c820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmulh v0.4s, v1.4s, v2.s[3] */
    { 0x4fa2c820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmulh v0.4s, v1.4s, v2.s[3] */
    { 0x4f72d820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmulh v0.8h, v1.8h, v2.h[7] */
    { 0x4f72d820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmulh v0.8h, v1.8h, v2.h[7] */
    { 0x4f72d820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmulh v0.8h, v1.8h, v2.h[7] */
    { 0x4fa2d820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmulh v0.4s, v1.4s, v2.s[3] */
    { 0x4fa2d820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmulh v0.4s, v1.4s, v2.s[3] */
    { 0x4fa2d820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmulh v0.4s, v1.4s, v2.s[3] */
    { 0x0f72a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smull v0.4s, v1.4h, v2.h[7] */
    { 0x0f72a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smull v0.4s, v1.4h, v2.h[7] */
    { 0x0f72a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smull v0.4s, v1.4h, v2.h[7] */
    { 0x4f72a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smull2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f72a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smull2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f72a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smull2 v0.4s, v1.8h, v2.h[7] */
    { 0x0fa2a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smull v0.2d, v1.2s, v2.s[3] */
    { 0x0fa2a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smull v0.2d, v1.2s, v2.s[3] */
    { 0x0fa2a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smull v0.2d, v1.2s, v2.s[3] */
    { 0x4fa2a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smull2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa2a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smull2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa2a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smull2 v0.2d, v1.4s, v2.s[3] */
    { 0x2f72a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umull v0.4s, v1.4h, v2.h[7] */
    { 0x2f72a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umull v0.4s, v1.4h, v2.h[7] */
    { 0x2f72a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umull v0.4s, v1.4h, v2.h[7] */
    { 0x6f72a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umull2 v0.4s, v1.8h, v2.h[7] */
    { 0x6f72a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umull2 v0.4s, v1.8h, v2.h[7] */
    { 0x6f72a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umull2 v0.4s, v1.8h, v2.h[7] */
    { 0x2fa2a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umull v0.2d, v1.2s, v2.s[3] */
    { 0x2fa2a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umull v0.2d, v1.2s, v2.s[3] */
    { 0x2fa2a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umull v0.2d, v1.2s, v2.s[3] */
    { 0x6fa2a820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umull2 v0.2d, v1.4s, v2.s[3] */
    { 0x6fa2a820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umull2 v0.2d, v1.4s, v2.s[3] */
    { 0x6fa2a820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umull2 v0.2d, v1.4s, v2.s[3] */
    { 0x0f722820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlal v0.4s, v1.4h, v2.h[7] */
    { 0x0f722820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlal v0.4s, v1.4h, v2.h[7] */
    { 0x0f722820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlal v0.4s, v1.4h, v2.h[7] */
    { 0x4f722820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f722820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f722820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x0fa22820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlal v0.2d, v1.2s, v2.s[3] */
    { 0x0fa22820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlal v0.2d, v1.2s, v2.s[3] */
    { 0x0fa22820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlal v0.2d, v1.2s, v2.s[3] */
    { 0x4fa22820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa22820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa22820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x2f722820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlal v0.4s, v1.4h, v2.h[7] */
    { 0x2f722820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlal v0.4s, v1.4h, v2.h[7] */
    { 0x2f722820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlal v0.4s, v1.4h, v2.h[7] */
    { 0x6f722820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x6f722820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x6f722820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlal2 v0.4s, v1.8h, v2.h[7] */
    { 0x2fa22820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlal v0.2d, v1.2s, v2.s[3] */
    { 0x2fa22820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlal v0.2d, v1.2s, v2.s[3] */
    { 0x2fa22820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlal v0.2d, v1.2s, v2.s[3] */
    { 0x6fa22820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x6fa22820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x6fa22820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlal2 v0.2d, v1.4s, v2.s[3] */
    { 0x0f726820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlsl v0.4s, v1.4h, v2.h[7] */
    { 0x0f726820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlsl v0.4s, v1.4h, v2.h[7] */
    { 0x0f726820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlsl v0.4s, v1.4h, v2.h[7] */
    { 0x4f726820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f726820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x4f726820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x0fa26820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlsl v0.2d, v1.2s, v2.s[3] */
    { 0x0fa26820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlsl v0.2d, v1.2s, v2.s[3] */
    { 0x0fa26820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlsl v0.2d, v1.2s, v2.s[3] */
    { 0x4fa26820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* smlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa26820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* smlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x4fa26820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* smlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x2f726820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlsl v0.4s, v1.4h, v2.h[7] */
    { 0x2f726820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlsl v0.4s, v1.4h, v2.h[7] */
    { 0x2f726820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlsl v0.4s, v1.4h, v2.h[7] */
    { 0x6f726820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x6f726820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x6f726820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlsl2 v0.4s, v1.8h, v2.h[7] */
    { 0x2fa26820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlsl v0.2d, v1.2s, v2.s[3] */
    { 0x2fa26820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlsl v0.2d, v1.2s, v2.s[3] */
    { 0x2fa26820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlsl v0.2d, v1.2s, v2.s[3] */
    { 0x6fa26820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* umlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x6fa26820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* umlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x6fa26820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* umlsl2 v0.2d, v1.4s, v2.s[3] */
    { 0x0fa2b820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmull v0.2d, v1.2s, v2.s[3] */
    { 0x0fa2b820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmull v0.2d, v1.2s, v2.s[3] */
    { 0x0fa2b820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmull v0.2d, v1.2s, v2.s[3] */
    { 0x0fa23820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlal v0.2d, v1.2s, v2.s[3] */
    { 0x0fa23820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlal v0.2d, v1.2s, v2.s[3] */
    { 0x0fa23820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlal v0.2d, v1.2s, v2.s[3] */
    { 0x0fa27820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmlsl v0.2d, v1.2s, v2.s[3] */
    { 0x0fa27820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmlsl v0.2d, v1.2s, v2.s[3] */
    { 0x0fa27820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmlsl v0.2d, v1.2s, v2.s[3] */
    { 0x5fa2c020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqdmulh s0, s1, v2.s[1] */
    { 0x5fa2c020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqdmulh s0, s1, v2.s[1] */
    { 0x5fa2c020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqdmulh s0, s1, v2.s[1] */
    { 0x4e010420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.16b, v1.16b[0] */
    { 0x4e010420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.16b, v1.16b[0] */
    { 0x4e010420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.16b, v1.16b[0] */
    { 0x4e1f0420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.16b, v1.16b[15] */
    { 0x4e1f0420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.16b, v1.16b[15] */
    { 0x4e1f0420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.16b, v1.16b[15] */
    { 0x4e010c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.16b, w1 */
    { 0x4e010c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.16b, w1 */
    { 0x4e010c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.16b, w1 */
    { 0x4e020420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.8h, v1.8h[0] */
    { 0x4e020420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.8h, v1.8h[0] */
    { 0x4e020420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.8h, v1.8h[0] */
    { 0x4e1e0420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.8h, v1.8h[7] */
    { 0x4e1e0420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.8h, v1.8h[7] */
    { 0x4e1e0420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.8h, v1.8h[7] */
    { 0x4e020c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.8h, w1 */
    { 0x4e020c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.8h, w1 */
    { 0x4e020c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.8h, w1 */
    { 0x4e040420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.4s, v1.4s[0] */
    { 0x4e040420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.4s, v1.4s[0] */
    { 0x4e040420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.4s, v1.4s[0] */
    { 0x4e1c0420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.4s, v1.4s[3] */
    { 0x4e1c0420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.4s, v1.4s[3] */
    { 0x4e1c0420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.4s, v1.4s[3] */
    { 0x4e040c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.4s, w1 */
    { 0x4e040c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.4s, w1 */
    { 0x4e040c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.4s, w1 */
    { 0x4e080420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.2d, v1.2d[0] */
    { 0x4e080420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.2d, v1.2d[0] */
    { 0x4e080420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.2d, v1.2d[0] */
    { 0x4e180420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.2d, v1.2d[1] */
    { 0x4e180420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.2d, v1.2d[1] */
    { 0x4e180420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.2d, v1.2d[1] */
    { 0x4e080c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* dup v0.2d, x1 */
    { 0x4e080c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* dup v0.2d, x1 */
    { 0x4e080c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* dup v0.2d, x1 */
    { 0x5e030420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mov b0, v1.b[1] */
    { 0x5e030420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mov b0, v1.b[1] */
    { 0x5e030420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mov b0, v1.b[1] */
    { 0x5e060420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mov h0, v1.h[1] */
    { 0x5e060420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mov h0, v1.h[1] */
    { 0x5e060420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mov h0, v1.h[1] */
    { 0x5e0c0420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mov s0, v1.s[1] */
    { 0x5e0c0420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mov s0, v1.s[1] */
    { 0x5e0c0420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mov s0, v1.s[1] */
    { 0x5e180420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* mov d0, v1.d[1] */
    { 0x5e180420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* mov d0, v1.d[1] */
    { 0x5e180420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* mov d0, v1.d[1] */
    { 0x4fa21820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fmla v0.4s, v1.4s, v2.s[3] */
    { 0x4fa21820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fmla v0.4s, v1.4s, v2.s[3] */
    { 0x4fa21820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fmla v0.4s, v1.4s, v2.s[3] */
    { 0x4fc21820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fmla v0.2d, v1.2d, v2.d[1] */
    { 0x4fc21820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fmla v0.2d, v1.2d, v2.d[1] */
    { 0x4fc21820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fmla v0.2d, v1.2d, v2.d[1] */
    { 0x4fa25820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fmls v0.4s, v1.4s, v2.s[3] */
    { 0x4fa25820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fmls v0.4s, v1.4s, v2.s[3] */
    { 0x4fa25820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fmls v0.4s, v1.4s, v2.s[3] */
    { 0x4fc25820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fmls v0.2d, v1.2d, v2.d[1] */
    { 0x4fc25820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fmls v0.2d, v1.2d, v2.d[1] */
    { 0x4fc25820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fmls v0.2d, v1.2d, v2.d[1] */
    { 0x4fa29820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fmul v0.4s, v1.4s, v2.s[3] */
    { 0x4fa29820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fmul v0.4s, v1.4s, v2.s[3] */
    { 0x4fa29820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fmul v0.4s, v1.4s, v2.s[3] */
    { 0x6e30c820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fmaxnmv s0, v1.4s */
    { 0x6e30c820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fmaxnmv s0, v1.4s */
    { 0x6e30c820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fmaxnmv s0, v1.4s */
    { 0x6eb0c820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fminnmv s0, v1.4s */
    { 0x6eb0c820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fminnmv s0, v1.4s */
    { 0x6eb0c820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fminnmv s0, v1.4s */
    { 0x6e30f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fmaxv s0, v1.4s */
    { 0x6e30f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fmaxv s0, v1.4s */
    { 0x6e30f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fmaxv s0, v1.4s */
    { 0x6eb0f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fminv s0, v1.4s */
    { 0x6eb0f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fminv s0, v1.4s */
    { 0x6eb0f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fminv s0, v1.4s */
    { 0x6e82c420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4s, v1.4s, v2.4s, #0 */
    { 0x6e82c420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4s, v1.4s, v2.4s, #0 */
    { 0x6e82c420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4s, v1.4s, v2.4s, #0 */
    { 0x6e82cc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4s, v1.4s, v2.4s, #90 */
    { 0x6e82cc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4s, v1.4s, v2.4s, #90 */
    { 0x6e82cc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4s, v1.4s, v2.4s, #90 */
    { 0x6e82d420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4s, v1.4s, v2.4s, #180 */
    { 0x6e82d420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4s, v1.4s, v2.4s, #180 */
    { 0x6e82d420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4s, v1.4s, v2.4s, #180 */
    { 0x6e82dc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4s, v1.4s, v2.4s, #270 */
    { 0x6e82dc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4s, v1.4s, v2.4s, #270 */
    { 0x6e82dc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4s, v1.4s, v2.4s, #270 */
    { 0x6e82e420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.4s, v1.4s, v2.4s, #90 */
    { 0x6e82e420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.4s, v1.4s, v2.4s, #90 */
    { 0x6e82e420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.4s, v1.4s, v2.4s, #90 */
    { 0x6e82f420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.4s, v1.4s, v2.4s, #270 */
    { 0x6e82f420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.4s, v1.4s, v2.4s, #270 */
    { 0x6e82f420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.4s, v1.4s, v2.4s, #270 */
    { 0x6ec2c420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.2d, v1.2d, v2.2d, #0 */
    { 0x6ec2c420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.2d, v1.2d, v2.2d, #0 */
    { 0x6ec2c420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.2d, v1.2d, v2.2d, #0 */
    { 0x6ec2d420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.2d, v1.2d, v2.2d, #180 */
    { 0x6ec2d420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.2d, v1.2d, v2.2d, #180 */
    { 0x6ec2d420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.2d, v1.2d, v2.2d, #180 */
    { 0x6ec2e420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.2d, v1.2d, v2.2d, #90 */
    { 0x6ec2e420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.2d, v1.2d, v2.2d, #90 */
    { 0x6ec2e420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.2d, v1.2d, v2.2d, #90 */
    { 0x6ec2f420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.2d, v1.2d, v2.2d, #270 */
    { 0x6ec2f420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.2d, v1.2d, v2.2d, #270 */
    { 0x6ec2f420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.2d, v1.2d, v2.2d, #270 */
    { 0x6f827020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4s, v1.4s, v2.s[0], #270 */
    { 0x6f827020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4s, v1.4s, v2.s[0], #270 */
    { 0x6f827020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4s, v1.4s, v2.s[0], #270 */
    { 0x6f827820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4s, v1.4s, v2.s[1], #270 */
    { 0x6f827820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4s, v1.4s, v2.s[1], #270 */
    { 0x6f827820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4s, v1.4s, v2.s[1], #270 */
    { 0x0e21e820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint32z v0.2s, v1.2s */
    { 0x0e21e820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint32z v0.2s, v1.2s */
    { 0x0e21e820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint32z v0.2s, v1.2s */
    { 0x2e21e820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint32x v0.2s, v1.2s */
    { 0x2e21e820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint32x v0.2s, v1.2s */
    { 0x2e21e820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint32x v0.2s, v1.2s */
    { 0x0e21f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint64z v0.2s, v1.2s */
    { 0x0e21f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint64z v0.2s, v1.2s */
    { 0x0e21f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint64z v0.2s, v1.2s */
    { 0x2e21f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint64x v0.2s, v1.2s */
    { 0x2e21f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint64x v0.2s, v1.2s */
    { 0x2e21f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint64x v0.2s, v1.2s */
    { 0x4e21e820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint32z v0.4s, v1.4s */
    { 0x4e21e820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint32z v0.4s, v1.4s */
    { 0x4e21e820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint32z v0.4s, v1.4s */
    { 0x6e21e820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint32x v0.4s, v1.4s */
    { 0x6e21e820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint32x v0.4s, v1.4s */
    { 0x6e21e820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint32x v0.4s, v1.4s */
    { 0x4e21f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint64z v0.4s, v1.4s */
    { 0x4e21f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint64z v0.4s, v1.4s */
    { 0x4e21f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint64z v0.4s, v1.4s */
    { 0x6e21f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint64x v0.4s, v1.4s */
    { 0x6e21f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint64x v0.4s, v1.4s */
    { 0x6e21f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint64x v0.4s, v1.4s */
    { 0x4e61e820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint32z v0.2d, v1.2d */
    { 0x4e61e820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint32z v0.2d, v1.2d */
    { 0x4e61e820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint32z v0.2d, v1.2d */
    { 0x6e61f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* frint64x v0.2d, v1.2d */
    { 0x6e61f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* frint64x v0.2d, v1.2d */
    { 0x6e61f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* frint64x v0.2d, v1.2d */
    { 0x1e634020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfcvt h0, s1 */
    { 0x1e634020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfcvt h0, s1 */
    { 0x1e634020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfcvt h0, s1 */
    { 0x0ea16820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfcvtn v0.4h, v1.4s */
    { 0x0ea16820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfcvtn v0.4h, v1.4s */
    { 0x0ea16820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfcvtn v0.4h, v1.4s */
    { 0x4ea16820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfcvtn2 v0.8h, v1.4s */
    { 0x4ea16820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfcvtn2 v0.8h, v1.4s */
    { 0x4ea16820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfcvtn2 v0.8h, v1.4s */
    { 0x6e42fc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.4s, v1.8h, v2.8h */
    { 0x6e42fc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.4s, v1.8h, v2.8h */
    { 0x6e42fc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.4s, v1.8h, v2.8h */
    { 0x2e42fc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.2s, v1.4h, v2.4h */
    { 0x2e42fc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.2s, v1.4h, v2.4h */
    { 0x2e42fc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.2s, v1.4h, v2.4h */
    { 0x4f42f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.4s, v1.8h, v2.2h[0] */
    { 0x4f42f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.4s, v1.8h, v2.2h[0] */
    { 0x4f42f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.4s, v1.8h, v2.2h[0] */
    { 0x4f62f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.4s, v1.8h, v2.2h[1] */
    { 0x4f62f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.4s, v1.8h, v2.2h[1] */
    { 0x4f62f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.4s, v1.8h, v2.2h[1] */
    { 0x4f42f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.4s, v1.8h, v2.2h[2] */
    { 0x4f42f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.4s, v1.8h, v2.2h[2] */
    { 0x4f42f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.4s, v1.8h, v2.2h[2] */
    { 0x4f62f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.4s, v1.8h, v2.2h[3] */
    { 0x4f62f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.4s, v1.8h, v2.2h[3] */
    { 0x4f62f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.4s, v1.8h, v2.2h[3] */
    { 0x0f42f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.2s, v1.4h, v2.2h[0] */
    { 0x0f42f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.2s, v1.4h, v2.2h[0] */
    { 0x0f42f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.2s, v1.4h, v2.2h[0] */
    { 0x0f62f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.2s, v1.4h, v2.2h[1] */
    { 0x0f62f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.2s, v1.4h, v2.2h[1] */
    { 0x0f62f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.2s, v1.4h, v2.2h[1] */
    { 0x0f42f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.2s, v1.4h, v2.2h[2] */
    { 0x0f42f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.2s, v1.4h, v2.2h[2] */
    { 0x0f42f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.2s, v1.4h, v2.2h[2] */
    { 0x0f62f820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfdot v0.2s, v1.4h, v2.2h[3] */
    { 0x0f62f820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfdot v0.2s, v1.4h, v2.2h[3] */
    { 0x0f62f820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfdot v0.2s, v1.4h, v2.2h[3] */
    { 0x6e42ec20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* bfmmla v0.4s, v1.8h, v2.8h */
    { 0x6e42ec20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* bfmmla v0.4s, v1.8h, v2.8h */
    { 0x6e42ec20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* bfmmla v0.4s, v1.8h, v2.8h */
    { 0x2e428420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.4h, v1.4h, v2.4h */
    { 0x2e428420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.4h, v1.4h, v2.4h */
    { 0x2e428420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.4h, v1.4h, v2.4h */
    { 0x6e428420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.8h, v1.8h, v2.8h */
    { 0x6e428420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.8h, v1.8h, v2.8h */
    { 0x6e428420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.8h, v1.8h, v2.8h */
    { 0x2e828420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.2s, v1.2s, v2.2s */
    { 0x2e828420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.2s, v1.2s, v2.2s */
    { 0x2e828420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.2s, v1.2s, v2.2s */
    { 0x6e828420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.4s, v1.4s, v2.4s */
    { 0x6e828420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.4s, v1.4s, v2.4s */
    { 0x6e828420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.4s, v1.4s, v2.4s */
    { 0x2e428c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.4h, v1.4h, v2.4h */
    { 0x2e428c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.4h, v1.4h, v2.4h */
    { 0x2e428c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.4h, v1.4h, v2.4h */
    { 0x6e428c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.8h, v1.8h, v2.8h */
    { 0x6e428c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.8h, v1.8h, v2.8h */
    { 0x6e428c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.8h, v1.8h, v2.8h */
    { 0x2e828c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.2s, v1.2s, v2.2s */
    { 0x2e828c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.2s, v1.2s, v2.2s */
    { 0x2e828c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.2s, v1.2s, v2.2s */
    { 0x6e828c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.4s, v1.4s, v2.4s */
    { 0x6e828c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.4s, v1.4s, v2.4s */
    { 0x6e828c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.4s, v1.4s, v2.4s */
    { 0x7e428420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah h0, h1, h2 */
    { 0x7e428420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah h0, h1, h2 */
    { 0x7e428420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah h0, h1, h2 */
    { 0x7e828420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah s0, s1, s2 */
    { 0x7e828420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah s0, s1, s2 */
    { 0x7e828420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah s0, s1, s2 */
    { 0x7e428c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh h0, h1, h2 */
    { 0x7e428c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh h0, h1, h2 */
    { 0x7e428c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh h0, h1, h2 */
    { 0x7e828c20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh s0, s1, s2 */
    { 0x7e828c20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh s0, s1, s2 */
    { 0x7e828c20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh s0, s1, s2 */
    { 0x2f42d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.4h, v1.4h, v2.h[0] */
    { 0x2f42d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.4h, v1.4h, v2.h[0] */
    { 0x2f42d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.4h, v1.4h, v2.h[0] */
    { 0x6f72d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.8h, v1.8h, v2.h[3] */
    { 0x6f72d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.8h, v1.8h, v2.h[3] */
    { 0x6f72d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.8h, v1.8h, v2.h[3] */
    { 0x2fa2d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.2s, v1.2s, v2.s[1] */
    { 0x2fa2d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.2s, v1.2s, v2.s[1] */
    { 0x2fa2d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.2s, v1.2s, v2.s[1] */
    { 0x6f82d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah v0.4s, v1.4s, v2.s[0] */
    { 0x6f82d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah v0.4s, v1.4s, v2.s[0] */
    { 0x6f82d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah v0.4s, v1.4s, v2.s[0] */
    { 0x2f52f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.4h, v1.4h, v2.h[1] */
    { 0x2f52f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.4h, v1.4h, v2.h[1] */
    { 0x2f52f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.4h, v1.4h, v2.h[1] */
    { 0x6f62f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.8h, v1.8h, v2.h[2] */
    { 0x6f62f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.8h, v1.8h, v2.h[2] */
    { 0x6f62f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.8h, v1.8h, v2.h[2] */
    { 0x2f82f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.2s, v1.2s, v2.s[0] */
    { 0x2f82f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.2s, v1.2s, v2.s[0] */
    { 0x2f82f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.2s, v1.2s, v2.s[0] */
    { 0x6fa2f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh v0.4s, v1.4s, v2.s[1] */
    { 0x6fa2f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh v0.4s, v1.4s, v2.s[1] */
    { 0x6fa2f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh v0.4s, v1.4s, v2.s[1] */
    { 0x7f52d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah h0, h1, v2.h[1] */
    { 0x7f52d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah h0, h1, v2.h[1] */
    { 0x7f52d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah h0, h1, v2.h[1] */
    { 0x7fa2d020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlah s0, s1, v2.s[1] */
    { 0x7fa2d020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlah s0, s1, v2.s[1] */
    { 0x7fa2d020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlah s0, s1, v2.s[1] */
    { 0x7f52f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh h0, h1, v2.h[1] */
    { 0x7f52f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh h0, h1, v2.h[1] */
    { 0x7f52f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh h0, h1, v2.h[1] */
    { 0x7fa2f020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* sqrdmlsh s0, s1, v2.s[1] */
    { 0x7fa2f020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* sqrdmlsh s0, s1, v2.s[1] */
    { 0x7fa2f020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* sqrdmlsh s0, s1, v2.s[1] */
    { 0x2e42c420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.4h, #0 */
    { 0x2e42c420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.4h, #0 */
    { 0x2e42c420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.4h, #0 */
    { 0x2e42cc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.4h, #90 */
    { 0x2e42cc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.4h, #90 */
    { 0x2e42cc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.4h, #90 */
    { 0x2e42d420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.4h, #180 */
    { 0x2e42d420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.4h, #180 */
    { 0x2e42d420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.4h, #180 */
    { 0x2e42dc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.4h, #270 */
    { 0x2e42dc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.4h, #270 */
    { 0x2e42dc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.4h, #270 */
    { 0x6e42c420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.8h, #0 */
    { 0x6e42c420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.8h, #0 */
    { 0x6e42c420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.8h, #0 */
    { 0x6e42cc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.8h, #90 */
    { 0x6e42cc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.8h, #90 */
    { 0x6e42cc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.8h, #90 */
    { 0x6e42d420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.8h, #180 */
    { 0x6e42d420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.8h, #180 */
    { 0x6e42d420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.8h, #180 */
    { 0x6e42dc20U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.8h, #270 */
    { 0x6e42dc20U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.8h, #270 */
    { 0x6e42dc20U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.8h, #270 */
    { 0x2e42e420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.4h, v1.4h, v2.4h, #90 */
    { 0x2e42e420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.4h, v1.4h, v2.4h, #90 */
    { 0x2e42e420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.4h, v1.4h, v2.4h, #90 */
    { 0x2e42f420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.4h, v1.4h, v2.4h, #270 */
    { 0x2e42f420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.4h, v1.4h, v2.4h, #270 */
    { 0x2e42f420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.4h, v1.4h, v2.4h, #270 */
    { 0x6e42e420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.8h, v1.8h, v2.8h, #90 */
    { 0x6e42e420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.8h, v1.8h, v2.8h, #90 */
    { 0x6e42e420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.8h, v1.8h, v2.8h, #90 */
    { 0x6e42f420U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcadd v0.8h, v1.8h, v2.8h, #270 */
    { 0x6e42f420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd v0.8h, v1.8h, v2.8h, #270 */
    { 0x6e42f420U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcadd v0.8h, v1.8h, v2.8h, #270 */
    { 0x2f421020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.h[0], #0 */
    { 0x2f421020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.h[0], #0 */
    { 0x2f421020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.h[0], #0 */
    { 0x2f623020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.h[1], #90 */
    { 0x2f623020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.h[1], #90 */
    { 0x2f623020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.h[1], #90 */
    { 0x2f425020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.h[0], #180 */
    { 0x2f425020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.h[0], #180 */
    { 0x2f425020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.h[0], #180 */
    { 0x2f627020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.4h, v1.4h, v2.h[1], #270 */
    { 0x2f627020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.4h, v1.4h, v2.h[1], #270 */
    { 0x2f627020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.4h, v1.4h, v2.h[1], #270 */
    { 0x6f421020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.h[0], #0 */
    { 0x6f421020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.h[0], #0 */
    { 0x6f421020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.h[0], #0 */
    { 0x6f623020U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.h[1], #90 */
    { 0x6f623020U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.h[1], #90 */
    { 0x6f623020U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.h[1], #90 */
    { 0x6f425820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.h[2], #180 */
    { 0x6f425820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.h[2], #180 */
    { 0x6f425820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.h[2], #180 */
    { 0x6f627820U, 0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL, 0x0f0e0d0c0b0a0908ULL, 0x0706050403020100ULL, 0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL }, /* fcmla v0.8h, v1.8h, v2.h[3], #270 */
    { 0x6f627820U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla v0.8h, v1.8h, v2.h[3], #270 */
    { 0x6f627820U, 0x3f80000040000000ULL, 0xbf8000003e800000ULL, 0x3f00000040000000ULL, 0xc00000003f800000ULL, 0x3fc000003f000000ULL, 0xbf00000040400000ULL }, /* fcmla v0.8h, v1.8h, v2.h[3], #270 */
    { 0x6e42fc20U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7f7f7f7f7f7f7f7fULL, 0x7f7f7f7f7f7f7f7fULL, 0x7f7f7f7f7f7f7f7fULL, 0x7f7f7f7f7f7f7f7fULL }, /* bfdot overflow */
    { 0x6e42fc20U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x30803f8030803f80ULL, 0x30803f8030803f80ULL, 0x3f803f803f803f80ULL, 0x3f803f803f803f80ULL }, /* bfdot round to odd */
    { 0x6e42fc20U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fc07fc07fc07fc0ULL, 0x7fc07fc07fc07fc0ULL, 0x0000000000000000ULL, 0x0000000000000000ULL }, /* bfdot nan times zero */
    { 0x6e42ec20U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000000003f800000ULL, 0x3f80000000000000ULL, 0x3f8040803f804000ULL, 0x40c0408040804040ULL }, /* bfmmla column layout */
    { 0x6e42ec20U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7f7f7f7f7f7f7f7fULL, 0x7f7f7f7f7f7f7f7fULL, 0x7f7f7f7f7f7f7f7fULL, 0x7f7f7f7f7f7f7f7fULL }, /* bfmmla overflow */
    { 0x6e428420U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fff7fff7fff7fffULL, 0x7fff7fff7fff7fffULL, 0x7fff7fff7fff7fffULL, 0x7fff7fff7fff7fffULL }, /* sqrdmlah h saturate */
    { 0x6e828420U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x7fffffff7fffffffULL, 0x7fffffff7fffffffULL, 0x7fffffff7fffffffULL, 0x7fffffff7fffffffULL }, /* sqrdmlah s saturate */
    { 0x6e428c20U, 0x8000800080008000ULL, 0x8000800080008000ULL, 0x8000800080008000ULL, 0x8000800080008000ULL, 0x8000800080008000ULL, 0x8000800080008000ULL }, /* sqrdmlsh h saturate */
    { 0x6e428420U, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x000100017fff7fffULL, 0x000100017fff7fffULL, 0x000100017fff7fffULL, 0x000100017fff7fffULL }, /* sqrdmlah h rounding */
    { 0x2e42c420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcmla 4h nan corner */
    { 0x2e42e420U, 0x80007fff00ff8001ULL, 0xffff800000007fffULL, 0x7fff8000ffff7fffULL, 0x80000000ffff0000ULL, 0xfffe80017fff0000ULL, 0xffff800000007fffULL }, /* fcadd 4h nan corner */
};

static int run(void) {
    unsigned total = sizeof cases / sizeof cases[0];
    for (unsigned i = 0; i < total; i++) {
        struct vec v0 = { cases[i].v0lo, cases[i].v0hi };
        struct vec v1 = { cases[i].v1lo, cases[i].v1hi };
        struct vec v2 = { cases[i].v2lo, cases[i].v2hi };
        u32 fpsr = exec(cases[i].word, &v0, &v1, &v2, &g1_value);
        put_hex(i, 4);
        put_hex(cases[i].word, 8);
        put_hex(v0.lo, 16);
        put_hex(v0.hi, 16);
        put_hex(fpsr, 8);
        { static const char nl = 10; sys3(64, 1, (i64)&nl, 1); }
    }
    return 0;
}

void _start(void) {
    sys_exit(run());
}
